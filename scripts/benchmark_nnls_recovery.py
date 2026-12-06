"""
QECRL — Support-Recovery, High-Coherence Deconvolution & Scalability Benchmark
=============================================================================
1. Compares unregularized NNLS, L1-NNLS, Elastic-Net NNLS, and NN-SBL across:
     - Simultaneous fault counts k in {1, 2, 3, 4, 6}
     - Distances d in {3, 5, 7} (with exact dictionary coherence mu)
     - Telemetry windows W in {100, 250, 500}
     - Data-only AND mixed space-time (data + ancilla) faults
2. Benchmarks outer-loop latency at d in {3, 5, 7, 9}:
     - Existing global-context LinUCBBanditAgent vs Upgraded LocalQuadraticBanditAgent
3. Benchmarks asynchronous update-lag staleness (lag = 1, 2, 3, 5 windows).
"""

from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import pymatching

from qecrl.utils.stim_circuits import get_surface_code_layout, build_per_qubit_surface_code
from qecrl.decoders.graph_updater import DynamicDEMUpdater
from qecrl.features.syndrome_features import SyndromeFeatureExtractor
from qecrl.agents.linucb_bandit import LinUCBBanditAgent, LocalQuadraticBanditAgent
from qecrl.noise.noise_engine import NonStationaryNoiseEngine

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "results"


def benchmark_support_recovery(n_trials: int = 20):
    print("\n[A] Running Sparse Support-Recovery & Coherence Benchmark...")
    solvers = ("nnls", "l1_nnls", "elastic_net", "nn_sbl")
    results = {"coherence": {}, "by_k_d5_W250": {}, "by_W_d5_k3": {}, "by_d_k2_W250": {}, "spacetime_mixed_d5": {}}

    # Pre-build base updaters at d=3, 5, 7 and clone per solver (instantaneous)
    updaters = {}
    for d in (3, 5, 7):
        q, _, dq, aq = get_surface_code_layout(d)
        nom_c = build_per_qubit_surface_code(d, d, np.full(len(q), 0.001))
        base_u = DynamicDEMUpdater(
            d, nom_c, p0=0.001, w_min=2.85,
            solver="nnls", l1_lambda=0.018, l2_lambda=0.006, space_time=True
        )
        updaters[d] = {s: base_u.clone(solver=s) for s in solvers}
        results["coherence"][str(d)] = base_u.mutual_coherence

    def eval_batch(d: int, k: int, W: int, p_fault: float = 0.040, mixed_st: bool = False):
        rng = np.random.default_rng(1000 + d * 100 + k * 10 + W + (1 if mixed_st else 0))
        u0 = updaters[d]["nnls"]
        data_idx = np.where(u0.data_mask > 0.5)[0]
        anc_idx = np.where(u0.ancilla_mask > 0.5)[0]
        metrics = {s: {"prec": [], "rec": [], "f1": [], "rmse": [], "ms": []} for s in solvers}

        for _ in range(n_trials):
            p_true = np.full(u0.num_qubits, 0.001, dtype=np.float64)
            if mixed_st:
                k_d = max(1, k // 2)
                k_a = k - k_d
                chosen = np.concatenate([
                    rng.choice(data_idx, size=min(k_d, len(data_idx)), replace=False),
                    rng.choice(anc_idx, size=min(k_a, len(anc_idx)), replace=False),
                ])
            else:
                chosen = rng.choice(data_idx, size=min(k, len(data_idx)), replace=False)
            p_true[chosen] = p_fault
            true_support = np.zeros(u0.num_qubits, dtype=bool)
            true_support[chosen] = True

            c_true = build_per_qubit_surface_code(d, d, p_true)
            syn, _ = c_true.compile_detector_sampler(seed=int(rng.integers(1, 1_000_000))).sample(
                shots=W, separate_observables=True
            )
            rates = np.mean(syn, axis=0)

            for s in solvers:
                upd = updaters[d][s]
                upd.reset()
                t0 = time.perf_counter()
                p_hat, alpha_est, _ = upd.deconvolve_defect_probabilities(rates, advance_filter=False, window_size=W)
                dt_ms = (time.perf_counter() - t0) * 1e3
                pred_support = alpha_est > upd.alpha_threshold
                tp = int(np.sum(pred_support & true_support))
                fp = int(np.sum(pred_support & ~true_support))
                fn = int(np.sum(~pred_support & true_support))
                prec = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
                rec = tp / max(tp + fn, 1)
                f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                rmse = float(np.sqrt(np.mean((p_hat - p_true) ** 2)))
                metrics[s]["prec"].append(prec)
                metrics[s]["rec"].append(rec)
                metrics[s]["f1"].append(f1)
                metrics[s]["rmse"].append(rmse)
                metrics[s]["ms"].append(dt_ms)

        return {
            s: {
                "precision": float(np.mean(metrics[s]["prec"])),
                "recall": float(np.mean(metrics[s]["rec"])),
                "f1": float(np.mean(metrics[s]["f1"])),
                "rmse": float(np.mean(metrics[s]["rmse"])),
                "solve_ms": float(np.mean(metrics[s]["ms"])),
            }
            for s in solvers
        }

    # 1. Sweep k in {1, 2, 3, 4, 6} at d=5, W=250
    for k in (1, 2, 3, 4, 6):
        res_k = eval_batch(d=5, k=k, W=250, mixed_st=False)
        results["by_k_d5_W250"][str(k)] = res_k
        print(f"  d=5, W=250, k={k}: " + " | ".join(f"{s}: F1={res_k[s]['f1']:.3f} (P={res_k[s]['precision']:.2f}, R={res_k[s]['recall']:.2f})" for s in solvers))

    # 2. Sweep W in {100, 250, 500} at d=5, k=3
    for W in (100, 250, 500):
        res_w = eval_batch(d=5, k=3, W=W, mixed_st=False)
        results["by_W_d5_k3"][str(W)] = res_w

    # 3. Sweep d in {3, 5, 7} at k=2, W=250
    for d in (3, 5, 7):
        res_d = eval_batch(d=d, k=2, W=250, mixed_st=False)
        results["by_d_k2_W250"][str(d)] = res_d

    # 4. Mixed space-time (data + ancilla faults) at d=5, k=4, W=250
    results["spacetime_mixed_d5"] = eval_batch(d=5, k=4, W=250, mixed_st=True)
    print("  Mixed Space-Time (d=5, k=4, W=250): " + " | ".join(
        f"{s}: F1={results['spacetime_mixed_d5'][s]['f1']:.3f}" for s in solvers
    ))
    return results


def benchmark_scalability(n_trials: int = 50):
    print("\n[B] Running Outer-Loop Scalability Benchmark (d in {3, 5, 7, 9})...")
    out = {}
    for d in (3, 5, 7, 9):
        q, _, _, _ = get_surface_code_layout(d)
        num_q = len(q)
        nom_c = build_per_qubit_surface_code(d, d, np.full(num_q, 0.001))
        dets_tmp = np.random.default_rng(42).binomial(1, 0.02, size=(250, nom_c.num_detectors)).astype(np.uint8)
        rates_tmp = np.mean(dets_tmp, axis=0)

        upd_old = DynamicDEMUpdater(d, nom_c, p0=0.001, w_min=2.85)
        upd_new = upd_old.clone(
            solver="elastic_net", l1_lambda=0.018, l2_lambda=0.006,
            space_time=True, two_sided=True, filter_mode="cusum"
        )
        d_ctx_old = 2 * upd_old.num_detectors + len([(u, v) for u, v, _ in upd_old.raw_edges if v is not None])
        leg_trials = n_trials if d <= 5 else (5 if d == 7 else 2)

        try:
            fe_old = SyndromeFeatureExtractor(upd_old.num_detectors, [(u, v) for u, v, _ in upd_old.raw_edges])
            bandit_old = LinUCBBanditAgent(fe_old.feature_dim, num_q, alpha=0.35, ridge_lambda=10.0)

            t0 = time.perf_counter()
            for _ in range(leg_trials):
                c_old = fe_old.extract(dets_tmp)
            t_fe_old = (time.perf_counter() - t0) / leg_trials * 1e3

            t0 = time.perf_counter()
            for _ in range(leg_trials):
                _, rw_old, _ = upd_old.step_window(dets_tmp, np.zeros(num_q))
            t_upd_old = (time.perf_counter() - t0) / leg_trials * 1e3

            t0 = time.perf_counter()
            for _ in range(leg_trials):
                a_old = bandit_old.predict(c_old)
                bandit_old.update(c_old, a_old, rw_old)
            t_bnd_old = (time.perf_counter() - t0) / leg_trials * 1e3
            del bandit_old, fe_old
        except MemoryError:
            t_fe_old, t_upd_old, t_bnd_old = float("nan"), float("nan"), float("nan")
        del upd_old

        bandit_new = LocalQuadraticBanditAgent(local_dim=10, qubit_roles=upd_new.qubit_roles, seed=42)

        # Warm up JIT/BLAS caches before timing
        for _ in range(5):
            p_hat, a_est, _ = upd_new.deconvolve_defect_probabilities(rates_tmp, advance_filter=True)
            ctx_loc = upd_new.extract_local_contexts(dets_tmp, p_hat, a_est)
            amask = np.abs(a_est) > upd_new.alpha_threshold
            act = bandit_new.predict(ctx_loc, active_mask=amask)
            m_new = upd_new.update_graph(act, detector_firing_rates=rates_tmp, advance_filter=False, syndromes=dets_tmp, precomputed_deconv=(p_hat, a_est))
            rw_loc = upd_new.compute_local_rewards(rates_tmp, act, a_est)
            bandit_new.update(ctx_loc, act, rw_loc, active_mask=amask)

        total_trials_ms = []
        for _ in range(n_trials):
            t_s = time.perf_counter()
            p_hat, a_est, _ = upd_new.deconvolve_defect_probabilities(rates_tmp, advance_filter=True)
            ctx_loc = upd_new.extract_local_contexts(dets_tmp, p_hat, a_est)
            amask = np.abs(a_est) > upd_new.alpha_threshold
            act = bandit_new.predict(ctx_loc, active_mask=amask)
            m_new = upd_new.update_graph(act, detector_firing_rates=rates_tmp, advance_filter=False, syndromes=dets_tmp, precomputed_deconv=(p_hat, a_est))
            rw_loc = upd_new.compute_local_rewards(rates_tmp, act, a_est)
            bandit_new.update(ctx_loc, act, rw_loc, active_mask=amask)
            total_trials_ms.append((time.perf_counter() - t_s) * 1e3)
        t_total_new = float(np.mean(total_trials_ms))
        t_total_med_ms = float(np.median(total_trials_ms))
        t_total_p95_ms = float(np.percentile(total_trials_ms, 95))

        t0 = time.perf_counter()
        for _ in range(n_trials):
            p_hat, a_est, _ = upd_new.deconvolve_defect_probabilities(rates_tmp, advance_filter=True)
            ctx_loc = upd_new.extract_local_contexts(dets_tmp, p_hat, a_est)
        t_ctx_new = (time.perf_counter() - t0) / n_trials * 1e3

        t0 = time.perf_counter()
        for _ in range(n_trials):
            m_new = upd_new.update_graph(act, detector_firing_rates=rates_tmp, advance_filter=False, syndromes=dets_tmp, precomputed_deconv=(p_hat, a_est))
        t_upd_new = (time.perf_counter() - t0) / n_trials * 1e3

        t0 = time.perf_counter()
        for _ in range(n_trials):
            act = bandit_new.predict(ctx_loc, active_mask=amask)
            rw_loc = upd_new.compute_local_rewards(rates_tmp, act, a_est)
            bandit_new.update(ctx_loc, act, rw_loc, active_mask=amask)
        t_bnd_new = (time.perf_counter() - t0) / n_trials * 1e3

        t_total_old = t_fe_old + t_upd_old + t_bnd_old
        speedup = t_total_old / max(t_total_new, 1e-6) if not np.isnan(t_total_old) else float("nan")
        out[str(d)] = {
            "num_qubits": num_q,
            "num_detectors": upd_new.num_detectors,
            "num_edges": upd_new.num_edges,
            "legacy_global_d_ctx": d_ctx_old,
            "legacy_mem_mb": float(num_q * (d_ctx_old ** 2) * 8 / (1024 ** 2)),
            "legacy_fe_ms": t_fe_old,
            "legacy_updater_ms": t_upd_old,
            "legacy_bandit_ms": t_bnd_old,
            "legacy_total_ms": t_total_old,
            "upgraded_local_dim": 10,
            "upgraded_mem_mb": float(3 * (10 ** 2) * 8 / (1024 ** 2)),
            "upgraded_deconv_ctx_ms": t_ctx_new,
            "upgraded_graph_rebuild_ms": t_upd_new,
            "upgraded_bandit_ms": t_bnd_new,
            "upgraded_total_ms": t_total_new,
            "upgraded_total_median_ms": t_total_med_ms,
            "upgraded_total_p95_ms": t_total_p95_ms,
            "speedup_x": speedup,
        }
        print(f"  d={d} (Nq={num_q}, |V|={upd_new.num_detectors}): Legacy={t_total_old:.2f} ms ({out[str(d)]['legacy_mem_mb']:.1f} MB) -> Upgraded={t_total_new:.2f} ms (med={t_total_med_ms:.2f}, p95={t_total_p95_ms:.2f}, {speedup:.1f}x faster; Bandit={t_bnd_new:.3f} ms)")
    return out


def benchmark_staleness(seeds=tuple(range(42, 52)), n_win: int = 40, W: int = 250, n_eval: int = 2500):
    print("\n[C] Running Asynchronous Update-Cadence / Staleness Benchmark (d=5,7)...")
    lags = (1, 2, 3, 5)
    out = {}
    for d in (5, 7):
        q, _, _, _ = get_surface_code_layout(d)
        num_q = len(q)
        nom_c = build_per_qubit_surface_code(d, d, np.full(num_q, 0.001))
        static_m = pymatching.Matching.from_detector_error_model(nom_c.detector_error_model())
        n_ev = n_eval if d <= 5 else 4000
        nw = n_win if d <= 5 else 25

        base_upd = DynamicDEMUpdater(
            d, nom_c, p0=0.001, w_min=2.85,
            solver="elastic_net", l1_lambda=0.018, l2_lambda=0.006,
            space_time=True, two_sided=True, filter_mode="cusum"
        )
        stat_list, ora_list = [], []
        lag_lists = {L: [] for L in lags}
        for seed in seeds:
            engine = NonStationaryNoiseEngine(distance=d, regime="tls", p0=0.001, seed=seed)
            upd = base_upd.clone()
            queues = {L: [static_m] * L for L in lags}
            ws, wo = [], []
            wl = {L: [] for L in lags}
            for _ in range(nw):
                p_vec = engine.step()
                c_true = build_per_qubit_surface_code(d, d, p_vec)
                o_m = pymatching.Matching.from_detector_error_model(c_true.detector_error_model())
                smp = c_true.compile_detector_sampler()
                dets_tel, _ = smp.sample(shots=W, separate_observables=True)
                dets_ev, obs_ev = smp.sample(shots=n_ev, separate_observables=True)

                ws.append(float(np.mean(np.any(static_m.decode_batch(dets_ev) != obs_ev, axis=1))))
                wo.append(float(np.mean(np.any(o_m.decode_batch(dets_ev) != obs_ev, axis=1))))
                for L in lags:
                    active_m = queues[L].pop(0)
                    wl[L].append(float(np.mean(np.any(active_m.decode_batch(dets_ev) != obs_ev, axis=1))))
                new_m, _, _ = upd.step_window(dets_tel, np.zeros(num_q))
                for L in lags:
                    queues[L].append(new_m)

            stat_list.append(float(np.mean(ws)))
            ora_list.append(float(np.mean(wo)))
            for L in lags:
                lag_lists[L].append(float(np.mean(wl[L])))

        ms, mo = float(np.mean(stat_list)), float(np.mean(ora_list))
        denom = max(ms - mo, 1e-7)
        out[str(d)] = {
            "static_ler": ms,
            "oracle_ler": mo,
            "lags": {
                str(L): {
                    "mean_ler": float(np.mean(lag_lists[L])),
                    "sem_ler": float(np.std(lag_lists[L], ddof=1) / np.sqrt(len(seeds))),
                    "eta_adapt_percent": float((ms - np.mean(lag_lists[L])) / denom * 100.0),
                }
                for L in lags
            },
        }
        print(f"  d={d} Staleness: " + " | ".join(f"lag={L}: {out[str(d)]['lags'][str(L)]['eta_adapt_percent']:.1f}%" for L in lags))
    return out


def benchmark_theoretical_bounds(n_samples: int = 30):
    print("\n[D] Computing Exact Conic RSV & LocalQuad Curvature Bounds across d in {3,5,7,9}...")
    out = {"conic_rsv": {}, "kappa_exact": {}}
    rng = np.random.default_rng(2026)
    for d in (3, 5, 7, 9):
        q, _, _, _ = get_surface_code_layout(d)
        num_q = len(q)
        nom_c = build_per_qubit_surface_code(d, d, np.full(num_q, 0.001))
        upd = DynamicDEMUpdater(
            d, nom_c, p0=0.001, w_min=2.85,
            solver="elastic_net", l1_lambda=0.018, l2_lambda=0.006,
            space_time=True, two_sided=True, filter_mode="cusum",
        )
        kap = upd.compute_local_curvature(np.ones(num_q, dtype=np.float64))
        out["kappa_exact"][str(d)] = {
            "min": float(np.min(kap)),
            "median": float(np.median(kap)),
            "max": float(np.max(kap)),
        }
        if d <= 7:
            data_idx = np.where(upd.data_mask > 0.5)[0]
            all_idx = np.arange(num_q)
            rsv_k = {}
            for k in (1, 2, 3, 4):
                vals = []
                for s_i in range(n_samples):
                    chosen = rng.choice(data_idx, size=k, replace=False)
                    mask = np.zeros(num_q, dtype=bool)
                    mask[chosen] = True
                    vals.append(upd.compute_conic_rsv(mask, n_dirs=10, seed=100 + s_i))
                rsv_k[f"k={k}_data"] = {
                    "min": float(np.min(vals)),
                    "median": float(np.median(vals)),
                    "mean": float(np.mean(vals)),
                }
            # Also mixed k=4 ST
            st_vals = []
            for s_i in range(n_samples):
                chosen = rng.choice(all_idx, size=4, replace=False)
                mask = np.zeros(num_q, dtype=bool)
                mask[chosen] = True
                st_vals.append(upd.compute_conic_rsv(mask, n_dirs=10, seed=500 + s_i))
            rsv_k["k=4_st"] = {
                "min": float(np.min(st_vals)),
                "median": float(np.median(st_vals)),
                "mean": float(np.mean(st_vals)),
            }
            out["conic_rsv"][str(d)] = rsv_k
            print(f"  d={d}: kappa(alpha=1)=[{out['kappa_exact'][str(d)]['min']:.2f}, med={out['kappa_exact'][str(d)]['median']:.2f}, max={out['kappa_exact'][str(d)]['max']:.2f}] | Conic RSV k=2 med={rsv_k['k=2_data']['median']:.4f}, k=4_st med={rsv_k['k=4_st']['median']:.4f}")
        else:
            print(f"  d={d}: kappa(alpha=1)=[{out['kappa_exact'][str(d)]['min']:.2f}, med={out['kappa_exact'][str(d)]['median']:.2f}, max={out['kappa_exact'][str(d)]['max']:.2f}]")
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    res = {
        "support_recovery": benchmark_support_recovery(),
        "scalability": benchmark_scalability(),
        "staleness": benchmark_staleness(),
        "theoretical_bounds": benchmark_theoretical_bounds(),
    }
    (OUT_DIR / "nnls_recovery_and_scalability.json").write_text(json.dumps(res, indent=2))
    print(f"\n[DONE] Saved nnls_recovery_and_scalability.json in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
