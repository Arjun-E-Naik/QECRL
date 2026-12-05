"""
QECRL — Revision Benchmark Suite (Per-Distance Tuning, N=60 Seeds, d=9, Holm-Bonferroni)
========================================================================================
  1. Per-distance held-out baseline tuning (d in {3, 5, 7, 9}, validation seeds 1000..1011)
  2. Multi-distance TLS benchmark (d in {3, 5, 7}, N=60 test seeds 42..101)
     with strict t-1 -> t causality, isolated state, and Holm-Bonferroni correction
  3. N=30 Regime C Correlated Crosstalk + controls
  4. N=20 Two-Sided Thermal OU Drift
  5. N=15 Ancilla-Readout Drift (Spatial vs Space-Time D_ST)
  6. N=60 Component Ablation (d=3, d=5, Innovation-EMA vs True CUSUM)
  7. d=9 Causal TLS Scaling LER Benchmark (N=20 test seeds 42..61)
"""

from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import scipy.stats as stats
import pymatching
import stim

from qecrl.utils.stim_circuits import get_surface_code_layout, build_per_qubit_surface_code
from qecrl.noise.noise_engine import NonStationaryNoiseEngine, ThermalDriftGenerator
from qecrl.features.syndrome_features import SyndromeFeatureExtractor
from qecrl.decoders.graph_updater import DynamicDEMUpdater
from qecrl.decoders.classical_adaptive import (
    SpitzCorrMWPM,
    EMAHeuristicMWPM,
    DGRReweightMWPM,
    RecMWPMDecoder,
)
from qecrl.agents.linucb_bandit import LinUCBBanditAgent, LocalQuadraticBanditAgent

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "results"


def eval_ler(matcher: pymatching.Matching, dets: np.ndarray, obs: np.ndarray) -> Tuple[float, float]:
    t0 = time.perf_counter()
    preds = matcher.decode_batch(dets)
    dt_us = (time.perf_counter() - t0) / max(len(dets), 1) * 1e6
    ler = float(np.mean(np.any(preds != obs, axis=1)))
    return ler, dt_us


def paired_stats(base_arr: np.ndarray, test_arr: np.ndarray, stat_mean: float, ora_mean: float, rng_seed: int = 123) -> Dict:
    denom = max(1e-7, stat_mean - ora_mean)
    diffs = base_arr - test_arr  # positive => test_arr has lower LER
    t_stat, p_t = stats.ttest_rel(base_arr, test_arr)
    if np.allclose(diffs, 0.0):
        w_stat, p_w = 0.0, 1.0
    else:
        w_stat, p_w = stats.wilcoxon(base_arr, test_arr)
    eta_diff = (stat_mean - test_arr) / denom * 100.0 - (stat_mean - base_arr) / denom * 100.0
    rng = np.random.default_rng(rng_seed)
    boots = [float(np.mean(eta_diff[rng.integers(0, len(eta_diff), size=len(eta_diff))])) for _ in range(10000)]
    return {
        "mean_ler_diff": float(np.mean(diffs)),
        "sem_ler_diff": float(np.std(diffs, ddof=1) / np.sqrt(len(diffs))),
        "eta_diff_pct": float(np.mean(eta_diff)),
        "t_stat": float(t_stat) if not np.isnan(t_stat) else 0.0,
        "p_ttest": float(p_t) if not np.isnan(p_t) else 1.0,
        "wilcoxon_w": float(w_stat),
        "p_wilcoxon": float(p_w),
        "bootstrap_95_ci_eta_pct": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
    }


def holm_bonferroni(p_vals: List[float]) -> List[float]:
    """Adjust a family of raw p-values using the Holm-Bonferroni step-down procedure."""
    m = len(p_vals)
    if m == 0:
        return []
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_vals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def run_baseline_tuning(val_seeds=tuple(range(1000, 1012)), W: int = 250):
    print(f"\n[1/7] Running Per-Distance Held-Out Baseline Tuning (d in {{3,5,7,9}}, seeds 1000..1011, N={len(val_seeds)})...")
    dgr_grid = [0.03, 0.05, 0.10, 0.15, 0.20, 0.35, 0.50]
    ema_grid = [(0.15, 1.0), (0.15, 2.0), (0.30, 1.5), (0.30, 2.5)]
    spitz_grid = [(1e-4, 0.25), (5e-4, 0.15), (1e-3, 0.10)]

    per_dist = {}
    for d in (3, 5, 7, 9):
        n_win = 30 if d <= 5 else 20
        n_eval = 2500 if d <= 5 else (4000 if d == 7 else 6000)
        q, _, _, _ = get_surface_code_layout(d)
        num_q = len(q)
        nom_c = build_per_qubit_surface_code(d, d, np.full(num_q, 0.001))

        streams = []
        for seed in val_seeds:
            eng = NonStationaryNoiseEngine(distance=d, regime="tls", p0=0.001, seed=seed)
            win_data = []
            for _ in range(n_win):
                pv = eng.step()
                ct = build_per_qubit_surface_code(d, d, pv)
                smp = ct.compile_detector_sampler(seed=seed * 100 + len(win_data))
                dt, _ = smp.sample(shots=W, separate_observables=True)
                de, oe = smp.sample(shots=n_eval, separate_observables=True)
                win_data.append((dt, de, oe))
            streams.append(win_data)

        dgr_res = {}
        for a in dgr_grid:
            s_vals = []
            for win_data in streams:
                dec = DGRReweightMWPM(nom_c, alpha=a)
                m_cur = dec.current_matcher
                wl = []
                for dt, de, oe in win_data:
                    wl.append(eval_ler(m_cur, de, oe)[0])
                    m_cur = dec.reweight(dt)
                s_vals.append(float(np.mean(wl)))
            dgr_res[str(a)] = float(np.mean(s_vals))

        ema_res = {}
        for a, b in ema_grid:
            s_vals = []
            for win_data in streams:
                dec = EMAHeuristicMWPM(nom_c, nominal_p=0.001, alpha=a, beta=b)
                m_cur = dec.base_matcher
                wl = []
                for dt, de, oe in win_data:
                    wl.append(eval_ler(m_cur, de, oe)[0])
                    m_cur = dec.reweight(dt)
                s_vals.append(float(np.mean(wl)))
            ema_res[f"{a}_{b}"] = float(np.mean(s_vals))

        spitz_res = {}
        for pmin, pmax in spitz_grid:
            s_vals = []
            for win_data in streams:
                dec = SpitzCorrMWPM(nom_c, p_min=pmin, p_max=pmax)
                m_cur = dec.base_matcher
                wl = []
                for dt, de, oe in win_data:
                    wl.append(eval_ler(m_cur, de, oe)[0])
                    m_cur = dec.reweight(dt)
                s_vals.append(float(np.mean(wl)))
            spitz_res[f"{pmin}_{pmax}"] = float(np.mean(s_vals))

        best_dgr = float(min(dgr_res, key=dgr_res.get))
        best_ema_key = min(ema_res, key=ema_res.get)
        best_ema = [float(x) for x in best_ema_key.split("_")]
        best_spitz_key = min(spitz_res, key=spitz_res.get)
        best_spitz = [float(x) for x in best_spitz_key.split("_")]
        per_dist[str(d)] = {
            "dgr_sweep": dgr_res,
            "best_dgr_alpha": best_dgr,
            "ema_sweep": ema_res,
            "best_ema_alpha_beta": best_ema,
            "spitz_sweep": spitz_res,
            "best_spitz_pmin_pmax": best_spitz,
        }
        print(f"  d={d}: Tuned DGR alpha={best_dgr} (LER={dgr_res[str(best_dgr)]:.5f}) | EMA={best_ema} | Spitz={best_spitz}")

    out = {
        "validation_seeds": list(val_seeds),
        "per_distance": per_dist,
        # Backward-compatible d=5 top-level aliases
        "best_dgr_alpha": per_dist["5"]["best_dgr_alpha"],
        "best_ema_alpha_beta": per_dist["5"]["best_ema_alpha_beta"],
        "best_spitz_pmin_pmax": per_dist["5"]["best_spitz_pmin_pmax"],
    }
    (OUT_DIR / "baseline_tuning_per_distance.json").write_text(json.dumps(out, indent=2))
    return out


def run_master_n30(tuning: Dict, seeds=tuple(range(42, 72))):
    print(f"\n[2/7] Running N={len(seeds)} Causal Multi-Distance TLS Benchmark (d in {{3, 5, 7}}, Per-Distance Tuned Baselines)...")
    per_dist = tuning.get("per_distance", {})
    models = [
        "Static-MWPM",
        "recMWPM",
        "DGR (Tuned)",
        "Spitz-Corr (Tuned)",
        "EMA-Heuristic (Tuned)",
        "Prior-Only (No RL)",
        "RL-MWPM (LocalQuad)",
        "Oracle-MWPM",
    ]
    records = []
    raw_p_dgr, raw_p_stat, raw_p_prior = [], [], []
    per_d_records = {}

    for d in (3, 5, 7):
        dtune = per_dist.get(str(d), tuning)
        best_dgr_a = dtune["best_dgr_alpha"]
        ema_a, ema_b = dtune["best_ema_alpha_beta"]
        sp_min, sp_max = dtune["best_spitz_pmin_pmax"]

        n_win = 40 if d <= 5 else 25
        n_eval = 2500 if d <= 5 else 5000
        W = 250
        q, _, _, _ = get_surface_code_layout(d)
        num_q = len(q)
        nom_c = build_per_qubit_surface_code(d, d, np.full(num_q, 0.001))
        static_m = pymatching.Matching.from_detector_error_model(nom_c.detector_error_model())

        base_upd = DynamicDEMUpdater(d, nom_c, p0=0.001, w_min=2.85)
        seed_lers = {m: [] for m in models}
        seed_in_us = {m: [] for m in models}
        seed_out_ms = {m: [] for m in models}

        for seed in seeds:
            eng = NonStationaryNoiseEngine(distance=d, regime="tls", p0=0.001, seed=seed)
            dgr = DGRReweightMWPM(nom_c, alpha=best_dgr_a)
            rec = RecMWPMDecoder(base_matcher=static_m)
            spitz = SpitzCorrMWPM(nom_c, p_min=sp_min, p_max=sp_max)
            ema = EMAHeuristicMWPM(nom_c, nominal_p=0.001, alpha=ema_a, beta=ema_b)

            upd_prior = base_upd.clone(solver="elastic_net", l1_lambda=0.018, l2_lambda=0.006, space_time=True, two_sided=True, filter_mode="cusum")
            upd_new = base_upd.clone(solver="elastic_net", l1_lambda=0.018, l2_lambda=0.006, space_time=True, two_sided=True, filter_mode="cusum")
            b_new = LocalQuadraticBanditAgent(local_dim=10, qubit_roles=upd_new.qubit_roles, alpha=0.20, kappa=1.5, ridge_lambda=15.0, seed=seed)

            cur_m = {m: static_m for m in models}
            w_lers = {m: [] for m in models}
            w_in = {m: [] for m in models}
            w_out = {m: [] for m in models}

            for w_idx in range(n_win):
                pv = eng.step()
                c_true = build_per_qubit_surface_code(d, d, pv)
                o_m = pymatching.Matching.from_detector_error_model(c_true.detector_error_model())
                smp = c_true.compile_detector_sampler(seed=seed * 1000 + w_idx)
                dets_tel, _ = smp.sample(shots=W, separate_observables=True)
                dets_ev, obs_ev = smp.sample(shots=n_eval, separate_observables=True)

                ls, ts = eval_ler(static_m, dets_ev, obs_ev)
                lo, to = eval_ler(o_m, dets_ev, obs_ev)
                w_lers["Static-MWPM"].append(ls); w_in["Static-MWPM"].append(ts)
                w_lers["Oracle-MWPM"].append(lo); w_in["Oracle-MWPM"].append(to)

                n_rec = n_eval if d <= 3 else 250
                p_rec = rec.decode_batch(dets_ev[:n_rec])
                w_lers["recMWPM"].append(float(np.mean(np.any(p_rec != obs_ev[:n_rec], axis=1))))
                w_in["recMWPM"].append(float(getattr(rec, "last_pure_match_us", 0.0)))

                for mname in ("DGR (Tuned)", "Spitz-Corr (Tuned)", "EMA-Heuristic (Tuned)",
                              "Prior-Only (No RL)", "RL-MWPM (LocalQuad)"):
                    l_v, t_v = eval_ler(cur_m[mname], dets_ev, obs_ev)
                    w_lers[mname].append(l_v)
                    w_in[mname].append(t_v)

                t0 = time.perf_counter(); cur_m["DGR (Tuned)"] = dgr.reweight(dets_tel); w_out["DGR (Tuned)"].append((time.perf_counter() - t0) * 1e3)
                t0 = time.perf_counter(); cur_m["Spitz-Corr (Tuned)"] = spitz.reweight(dets_tel); w_out["Spitz-Corr (Tuned)"].append((time.perf_counter() - t0) * 1e3)
                t0 = time.perf_counter(); cur_m["EMA-Heuristic (Tuned)"] = ema.reweight(dets_tel); w_out["EMA-Heuristic (Tuned)"].append((time.perf_counter() - t0) * 1e3)

                t0 = time.perf_counter()
                m_pr_next, _, _ = upd_prior.step_window(dets_tel, np.zeros(num_q))
                w_out["Prior-Only (No RL)"].append((time.perf_counter() - t0) * 1e3)
                cur_m["Prior-Only (No RL)"] = m_pr_next

                t0 = time.perf_counter()
                rates_tel = np.mean(dets_tel, axis=0)
                obs_diff = rates_tel - upd_new.r0
                if float(np.linalg.norm(obs_diff)) < upd_new.epsilon_floor:
                    upd_new.hold_count += 1
                    upd_new._update_temporal_filter(rates_tel, window_size=W)
                    m_new_next = upd_new.nominal_matcher
                else:
                    p_hat_n, a_est_n, _ = upd_new.deconvolve_defect_probabilities(rates_tel, advance_filter=True, window_size=W)
                    ctx_loc = upd_new.extract_local_contexts(dets_tel, p_hat_n, a_est_n)
                    amask_n = np.abs(getattr(upd_new, "_last_alpha_signed", a_est_n)) > upd_new.alpha_threshold
                    act_n = b_new.predict(ctx_loc, active_mask=amask_n, deterministic=False)
                    m_new_next = upd_new.update_graph(act_n, detector_firing_rates=rates_tel, advance_filter=False, syndromes=dets_tel, precomputed_deconv=(p_hat_n, a_est_n))
                    rew_glob = upd_new.compute_self_supervised_reward(rates_tel, act_n, precomputed_deconv=(p_hat_n, a_est_n))
                    if rew_glob < upd_new.rollback_reward_floor:
                        upd_new.rollback_count += 1
                        upd_new.reset()
                        m_new_next = upd_new.nominal_matcher
                    else:
                        rew_loc = upd_new.compute_local_rewards(rates_tel, act_n, a_est_n)
                        b_new.update(ctx_loc, act_n, rew_loc, active_mask=amask_n)
                w_out["RL-MWPM (LocalQuad)"].append((time.perf_counter() - t0) * 1e3)
                cur_m["RL-MWPM (LocalQuad)"] = m_new_next

            del b_new
            for m in models:
                seed_lers[m].append(float(np.mean(w_lers[m])))
                seed_in_us[m].append(float(np.mean(w_in[m])))
                if w_out[m]:
                    seed_out_ms[m].append(float(np.mean(w_out[m])))

        l_stat_m = float(np.mean(seed_lers["Static-MWPM"]))
        l_ora_m = float(np.mean(seed_lers["Oracle-MWPM"]))
        denom = max(1e-7, l_stat_m - l_ora_m)

        print(f"  --- d={d} Causal Summary (N={len(seeds)}, DGR alpha={best_dgr_a}) ---")
        per_d_records[d] = {}
        for m in models:
            arr = np.array(seed_lers[m], dtype=np.float64)
            mean_v = float(np.mean(arr))
            std_v = float(np.std(arr, ddof=1))
            sem_v = std_v / np.sqrt(len(arr))
            eta = 0.0 if m == "Static-MWPM" else (100.0 if m == "Oracle-MWPM" else float((l_stat_m - mean_v) / denom * 100.0))
            in_us = float(np.mean(seed_in_us[m]))
            out_ms = float(np.mean(seed_out_ms[m])) if seed_out_ms[m] else 0.0
            rec_item = {
                "distance": d,
                "model": m,
                "mean_ler": mean_v,
                "std_ler": std_v,
                "sem_ler": sem_v,
                "eta_adapt_percent": eta,
                "inner_shot_us": in_us,
                "inner_round_us": in_us / d,
                "outer_python_ms": out_ms,
                "tuned_dgr_alpha": best_dgr_a,
                "seed_lers": [float(x) for x in arr],
            }
            if m in ("Prior-Only (No RL)", "RL-MWPM (LocalQuad)"):
                rec_item["vs_static_stats"] = paired_stats(np.array(seed_lers["Static-MWPM"]), arr, l_stat_m, l_ora_m)
                rec_item["vs_dgr_stats"] = paired_stats(np.array(seed_lers["DGR (Tuned)"]), arr, l_stat_m, l_ora_m)
                if m == "RL-MWPM (LocalQuad)":
                    rec_item["vs_prior_stats"] = paired_stats(np.array(seed_lers["Prior-Only (No RL)"]), arr, l_stat_m, l_ora_m)
            records.append(rec_item)
            per_d_records[d][m] = rec_item
            print(f"    {m:<24s}: {mean_v:.5f} +/- {sem_v:.5f} | eta={eta:6.1f}% | in={in_us/d:.3f} us/rnd | out={out_ms:.2f} ms")

        rl_rec = per_d_records[d]["RL-MWPM (LocalQuad)"]
        raw_p_stat.append(rl_rec["vs_static_stats"]["p_ttest"])
        raw_p_dgr.append(rl_rec["vs_dgr_stats"]["p_ttest"])
        raw_p_prior.append(rl_rec["vs_prior_stats"]["p_ttest"])

    # Apply Holm-Bonferroni correction across the predeclared d in {3, 5, 7} family
    adj_stat = holm_bonferroni(raw_p_stat)
    adj_dgr = holm_bonferroni(raw_p_dgr)
    adj_prior = holm_bonferroni(raw_p_prior)
    for idx, d in enumerate((3, 5, 7)):
        rl_rec = per_d_records[d]["RL-MWPM (LocalQuad)"]
        rl_rec["vs_static_stats"]["p_holm"] = adj_stat[idx]
        rl_rec["vs_dgr_stats"]["p_holm"] = adj_dgr[idx]
        rl_rec["vs_prior_stats"]["p_holm"] = adj_prior[idx]
        print(f"  [Holm d={d}] RL vs Static p_holm={adj_stat[idx]:.4e} | vs DGR p_holm={adj_dgr[idx]:.4f} | vs Prior p_holm={adj_prior[idx]:.4f}")

    (OUT_DIR / "master_benchmark_n30.json").write_text(json.dumps(records, indent=2))
    return records


def run_regime_c_and_controls_n30(tuning: Dict, seeds=tuple(range(42, 72)), n_win: int = 40, W: int = 250, n_eval: int = 2500):
    print(f"\n[3/6] Running N={len(seeds)} Regime C Correlated Crosstalk & Bandit Controls (d=5)...")
    d = 5
    q, coords, data_q, _ = get_surface_code_layout(d)
    num_q = len(q)
    nom_c = build_per_qubit_surface_code(d, d, np.full(num_q, 0.001), p2q_vec=np.full(num_q, 0.002))
    static_m = pymatching.Matching.from_detector_error_model(nom_c.detector_error_model())
    base_upd = DynamicDEMUpdater(d, nom_c, p0=0.001, w_min=2.85)
    fe_old = SyndromeFeatureExtractor(base_upd.num_detectors, [(u, v) for u, v, _ in base_upd.raw_edges])

    models = [
        "Static-MWPM",
        "DGR (Tuned)",
        "Existing v2 (NNLS+GlobalLinUCB)",
        "Upgraded Prior-Only (No RL)",
        "Ctrl: Fixed Gain (g=1.15)",
        "Ctrl: Random Action",
        "Ctrl: Inverted Local Reward",
        "Upgraded RL-MWPM (LocalQuad)",
        "Oracle-MWPM",
    ]
    seed_lers = {m: [] for m in models}
    scatter_rt, scatter_dler = [], []

    for seed in seeds:
        eng = NonStationaryNoiseEngine(distance=d, regime="crosstalk", p0=0.001, seed=seed)
        dgr = DGRReweightMWPM(nom_c, alpha=tuning["best_dgr_alpha"])

        upd_old = base_upd.clone(solver="nnls", space_time=False, two_sided=False, filter_mode="innovation_ema")
        upd_prior = base_upd.clone(solver="elastic_net", l1_lambda=0.018, l2_lambda=0.006, space_time=True, two_sided=True, filter_mode="cusum")
        upd_fix = upd_prior.clone()
        upd_rnd = upd_prior.clone()
        upd_inv = upd_prior.clone()
        upd_new = upd_prior.clone()
        fe_old.reset()

        b_old = LinUCBBanditAgent(fe_old.feature_dim, num_q, alpha=0.35, ridge_lambda=10.0)
        b_inv = LocalQuadraticBanditAgent(local_dim=10, qubit_roles=upd_inv.qubit_roles, alpha=0.20, kappa=1.5, ridge_lambda=15.0, seed=seed + 1)
        b_new = LocalQuadraticBanditAgent(local_dim=10, qubit_roles=upd_new.qubit_roles, alpha=0.20, kappa=1.5, ridge_lambda=15.0, seed=seed)
        rng_rnd = np.random.default_rng(seed + 777)

        cur_m = {m: static_m for m in models}
        win_lers = {m: [] for m in models}

        for w_idx in range(n_win):
            p1q = eng.step()
            p2q = eng.get_p2q_vec()
            ct = build_per_qubit_surface_code(d, d, p1q, p2q_vec=p2q)
            om = pymatching.Matching.from_detector_error_model(ct.detector_error_model())
            smp = ct.compile_detector_sampler(seed=seed * 1000 + w_idx)
            dt, _ = smp.sample(shots=W, separate_observables=True)
            de, oe = smp.sample(shots=n_eval, separate_observables=True)

            ls = eval_ler(static_m, de, oe)[0]
            win_lers["Static-MWPM"].append(ls)
            win_lers["Oracle-MWPM"].append(eval_ler(om, de, oe)[0])
            for m in models:
                if m not in ("Static-MWPM", "Oracle-MWPM"):
                    win_lers[m].append(eval_ler(cur_m[m], de, oe)[0])

            # Causal updates for next window
            rates = np.mean(dt, axis=0)
            cur_m["DGR (Tuned)"] = dgr.reweight(dt)

            # Existing v2
            c_old = fe_old.extract(dt)
            a_old = b_old.predict(c_old, deterministic=False)
            m_o, rw_o, st_o = upd_old.step_window(dt, a_old)
            _, ao_est, _ = upd_old.deconvolve_defect_probabilities(rates, advance_filter=False)
            if st_o == "updated":
                b_old.update(c_old, a_old, rw_o, active_mask=(ao_est > upd_old.alpha_threshold) & (upd_old.data_mask > 0.5))
            cur_m["Existing v2 (NNLS+GlobalLinUCB)"] = m_o

            # Prior-Only
            cur_m["Upgraded Prior-Only (No RL)"], _, _ = upd_prior.step_window(dt, np.zeros(num_q))
            # Fixed Gain 1.15 -> action = +0.333
            cur_m["Ctrl: Fixed Gain (g=1.15)"], _, _ = upd_fix.step_window(dt, np.full(num_q, 1.0 / 3.0))
            # Random Action
            cur_m["Ctrl: Random Action"], _, _ = upd_rnd.step_window(dt, rng_rnd.uniform(-1.0, 1.0, size=num_q))

            # Inverted Reward Local Bandit
            if float(np.linalg.norm(rates - upd_inv.r0)) >= upd_inv.epsilon_floor:
                ph_i, ae_i, _ = upd_inv.deconvolve_defect_probabilities(rates, advance_filter=True, window_size=W)
                zl_i = upd_inv.extract_local_contexts(dt, ph_i, ae_i)
                am_i = np.abs(getattr(upd_inv, "_last_alpha_signed", ae_i)) > upd_inv.alpha_threshold
                ac_i = b_inv.predict(zl_i, active_mask=am_i, deterministic=False)
                cur_m["Ctrl: Inverted Local Reward"] = upd_inv.update_graph(ac_i, detector_firing_rates=rates, advance_filter=False, syndromes=dt, precomputed_deconv=(ph_i, ae_i))
                rl_i = -upd_inv.compute_local_rewards(rates, ac_i, ae_i)
                b_inv.update(zl_i, ac_i, rl_i, active_mask=am_i)
            else:
                upd_inv._update_temporal_filter(rates, window_size=W)
                cur_m["Ctrl: Inverted Local Reward"] = upd_inv.nominal_matcher

            # Upgraded RL-MWPM (LocalQuad)
            if float(np.linalg.norm(rates - upd_new.r0)) >= upd_new.epsilon_floor:
                ph_n, ae_n, _ = upd_new.deconvolve_defect_probabilities(rates, advance_filter=True, window_size=W)
                zl_n = upd_new.extract_local_contexts(dt, ph_n, ae_n)
                am_n = np.abs(getattr(upd_new, "_last_alpha_signed", ae_n)) > upd_new.alpha_threshold
                ac_n = b_new.predict(zl_n, active_mask=am_n, deterministic=False)
                cur_m["Upgraded RL-MWPM (LocalQuad)"] = upd_new.update_graph(ac_n, detector_firing_rates=rates, advance_filter=False, syndromes=dt, precomputed_deconv=(ph_n, ae_n))
                rg_n = upd_new.compute_self_supervised_reward(rates, ac_n, precomputed_deconv=(ph_n, ae_n))
                rl_n = upd_new.compute_local_rewards(rates, ac_n, ae_n)
                b_new.update(zl_n, ac_n, rl_n, active_mask=am_n)
                if rg_n > 0.0:
                    scatter_rt.append(float(rg_n))
                    scatter_dler.append(float(ls - win_lers["Upgraded RL-MWPM (LocalQuad)"][-1]))
            else:
                upd_new._update_temporal_filter(rates, window_size=W)
                cur_m["Upgraded RL-MWPM (LocalQuad)"] = upd_new.nominal_matcher

        for m in models:
            seed_lers[m].append(float(np.mean(win_lers[m])))

    ls_m = float(np.mean(seed_lers["Static-MWPM"]))
    lo_m = float(np.mean(seed_lers["Oracle-MWPM"]))
    denom = max(1e-7, ls_m - lo_m)

    summary = []
    for m in models:
        arr = np.array(seed_lers[m])
        mv, sv = float(np.mean(arr)), float(np.std(arr, ddof=1))
        eta = 0.0 if m == "Static-MWPM" else (100.0 if m == "Oracle-MWPM" else float((ls_m - mv) / denom * 100.0))
        summary.append({
            "model": m, "mean_ler": mv, "std_ler": sv, "sem_ler": sv / np.sqrt(len(arr)),
            "eta_adapt_percent": eta, "seed_lers": [float(x) for x in arr]
        })
        print(f"  {m:<34s}: {mv:.5f} +/- {sv/np.sqrt(len(arr)):.5f} | eta={eta:5.1f}%")

    pr, pp = stats.pearsonr(scatter_rt, scatter_dler) if len(scatter_rt) > 5 else (0.0, 1.0)
    sr, sp = stats.spearmanr(scatter_rt, scatter_dler) if len(scatter_rt) > 5 else (0.0, 1.0)
    out = {
        "summary": summary,
        "paired_new_vs_prior": paired_stats(np.array(seed_lers["Upgraded Prior-Only (No RL)"]), np.array(seed_lers["Upgraded RL-MWPM (LocalQuad)"]), ls_m, lo_m),
        "paired_new_vs_existing": paired_stats(np.array(seed_lers["Existing v2 (NNLS+GlobalLinUCB)"]), np.array(seed_lers["Upgraded RL-MWPM (LocalQuad)"]), ls_m, lo_m),
        "paired_new_vs_inverted": paired_stats(np.array(seed_lers["Ctrl: Inverted Local Reward"]), np.array(seed_lers["Upgraded RL-MWPM (LocalQuad)"]), ls_m, lo_m),
        "proxy_scatter": {"pearson_r": float(pr), "pearson_p": float(pp), "spearman_rho": float(sr), "spearman_p": float(sp), "n": len(scatter_rt)},
    }
    print(f"  [Crosstalk Paired] LocalQuad vs Prior: eta={out['paired_new_vs_prior']['eta_diff_pct']:+.2f}% (p_t={out['paired_new_vs_prior']['p_ttest']:.4f}, CI={out['paired_new_vs_prior']['bootstrap_95_ci_eta_pct']})")
    (OUT_DIR / "regime_c_n30.json").write_text(json.dumps(out, indent=2))
    return out


def run_two_sided_and_inhomogeneous(seeds=tuple(range(42, 62)), n_win: int = 40, W: int = 250, n_eval: int = 2500):
    print(f"\n[4/6] Running N={len(seeds)} Two-Sided Thermal OU Drift + TLS Comparison (d=3, p0=0.003)...")
    d = 3
    q, coords, data_q, anc_q = get_surface_code_layout(d)
    num_q = len(q)
    p0_nom = 0.003
    nom_c = build_per_qubit_surface_code(d, d, np.full(num_q, p0_nom))
    static_m = pymatching.Matching.from_detector_error_model(nom_c.detector_error_model())

    base_upd = DynamicDEMUpdater(d, nom_c, p0=p0_nom, p_cal=0.040, p_min=0.0003, w_min=2.85, alpha_threshold=0.14)
    models = ["Static-MWPM", "One-Sided (Existing)", "Two-Sided Prior (Upgraded)", "Two-Sided RL (LocalQuad)", "Oracle-MWPM"]
    seed_lers = {m: [] for m in models}
    rmse_1s, rmse_2s = [], []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        ou = ThermalDriftGenerator(num_q, p0=0.0018, p_min=0.0003, p_max=0.012, ou_theta=0.08, ou_sigma=0.12, rng=rng)
        upd_1s = base_upd.clone(solver="nnls", space_time=False, two_sided=False, filter_mode="innovation_ema")
        upd_2p = base_upd.clone(solver="elastic_net", l1_lambda=0.018, l2_lambda=0.006, space_time=True, two_sided=True, filter_mode="cusum")
        upd_2r = upd_2p.clone()
        b_2r = LocalQuadraticBanditAgent(local_dim=10, qubit_roles=upd_2r.qubit_roles, alpha=0.20, kappa=1.5, ridge_lambda=15.0, seed=seed)

        cur_m = {m: static_m for m in models}
        wl = {m: [] for m in models}
        for w_idx in range(n_win):
            pv = ou.step()
            if w_idx < 20:
                # Cool phase below nominal p0_nom = 0.003
                pv = np.clip(pv * 0.45, 0.0003, 0.0020)
            else:
                # Warm phase + boundary TLS defect
                pv = np.clip(pv * 1.2, 0.001, 0.012)
                pv[0:2] = 0.040
            ct = build_per_qubit_surface_code(d, d, pv)
            om = pymatching.Matching.from_detector_error_model(ct.detector_error_model())
            smp = ct.compile_detector_sampler(seed=seed * 500 + w_idx)
            dt, _ = smp.sample(shots=W, separate_observables=True)
            de, oe = smp.sample(shots=n_eval, separate_observables=True)

            wl["Static-MWPM"].append(eval_ler(static_m, de, oe)[0])
            wl["Oracle-MWPM"].append(eval_ler(om, de, oe)[0])
            for m in ("One-Sided (Existing)", "Two-Sided Prior (Upgraded)", "Two-Sided RL (LocalQuad)"):
                wl[m].append(eval_ler(cur_m[m], de, oe)[0])

            rates = np.mean(dt, axis=0)
            cur_m["One-Sided (Existing)"], _, _ = upd_1s.step_window(dt, np.zeros(num_q))
            ph1, _, _ = upd_1s.deconvolve_defect_probabilities(rates, advance_filter=False)
            rmse_1s.append(float(np.sqrt(np.mean((ph1 - pv) ** 2))))

            cur_m["Two-Sided Prior (Upgraded)"], _, _ = upd_2p.step_window(dt, np.zeros(num_q))
            ph2, _, _ = upd_2p.deconvolve_defect_probabilities(rates, advance_filter=False)
            rmse_2s.append(float(np.sqrt(np.mean((ph2 - pv) ** 2))))

            ph, ae, _ = upd_2r.deconvolve_defect_probabilities(rates, advance_filter=True, window_size=W)
            zl = upd_2r.extract_local_contexts(dt, ph, ae)
            am = np.abs(getattr(upd_2r, "_last_alpha_signed", ae)) > upd_2r.alpha_threshold
            ac = b_2r.predict(zl, active_mask=am, deterministic=False)
            cur_m["Two-Sided RL (LocalQuad)"] = upd_2r.update_graph(ac, detector_firing_rates=rates, advance_filter=False, syndromes=dt, precomputed_deconv=(ph, ae))
            b_2r.update(zl, ac, upd_2r.compute_local_rewards(rates, ac, ae), active_mask=am)

        for m in models:
            seed_lers[m].append(float(np.mean(wl[m])))

    ls_m = float(np.mean(seed_lers["Static-MWPM"]))
    lo_m = float(np.mean(seed_lers["Oracle-MWPM"]))
    denom = max(1e-7, ls_m - lo_m)
    out = {
        "p0_nominal": p0_nom,
        "mean_phat_rmse_onesided": float(np.mean(rmse_1s)),
        "mean_phat_rmse_twosided": float(np.mean(rmse_2s)),
        "summary": [
            {
                "model": m,
                "mean_ler": float(np.mean(seed_lers[m])),
                "sem_ler": float(np.std(seed_lers[m], ddof=1) / np.sqrt(len(seeds))),
                "eta_adapt_percent": 0.0 if m == "Static-MWPM" else (100.0 if m == "Oracle-MWPM" else float((ls_m - np.mean(seed_lers[m])) / denom * 100.0)),
                "seed_lers": seed_lers[m],
            }
            for m in models
        ],
        "paired_twosided_vs_onesided": paired_stats(np.array(seed_lers["One-Sided (Existing)"]), np.array(seed_lers["Two-Sided RL (LocalQuad)"]), ls_m, lo_m),
    }
    for s in out["summary"]:
        print(f"  {s['model']:<30s}: {s['mean_ler']:.5f} +/- {s['sem_ler']:.5f} | eta={s['eta_adapt_percent']:5.1f}%")
    print(f"  p_hat RMSE: One-Sided={out['mean_phat_rmse_onesided']:.5f} -> Two-Sided={out['mean_phat_rmse_twosided']:.5f}")
    (OUT_DIR / "two_sided_and_inhomogeneous_n20.json").write_text(json.dumps(out, indent=2))
    return out


def run_ancilla_drift_n15(seeds=tuple(range(42, 57)), n_win: int = 30, W: int = 250, n_eval: int = 2500):
    print(f"\n[5/6] Running N={len(seeds)} Ancilla-Readout Drift Comparison: Spatial-Only vs Space-Time D_ST (d=5)...")
    d = 5
    q, _, data_q, anc_q = get_surface_code_layout(d)
    num_q = len(q)
    q2idx = {qb: i for i, qb in enumerate(q)}
    nom_p = np.full(num_q, 0.001)
    for aq in anc_q:
        nom_p[q2idx[aq]] = 0.005
    nom_c = build_per_qubit_surface_code(d, d, nom_p)
    static_m = pymatching.Matching.from_detector_error_model(nom_c.detector_error_model())
    base_upd_st = DynamicDEMUpdater(d, nom_c, p0=0.001, p0_vec=nom_p, w_min=2.85, l1_lambda=0.025, l2_lambda=0.006)

    models = ["Static-MWPM", "Spatial-Only (True r0)", "Space-Time Prior (Upgraded)", "Space-Time RL (LocalQuad)", "Oracle-MWPM"]
    seed_lers = {m: [] for m in models}
    leakage_old, leakage_new = [], []

    for seed in seeds:
        upd_old = base_upd_st.clone(solver="nnls", space_time=False, two_sided=False, filter_mode="innovation_ema")
        upd_st_p = base_upd_st.clone(solver="l1_nnls", l1_lambda=0.025, space_time=True, two_sided=True, filter_mode="cusum")
        upd_st_r = upd_st_p.clone()
        b_st = LocalQuadraticBanditAgent(local_dim=10, qubit_roles=upd_st_r.qubit_roles, alpha=0.20, kappa=1.5, ridge_lambda=15.0, seed=seed)

        cur_m = {m: static_m for m in models}
        wl = {m: [] for m in models}
        for w in range(n_win):
            pv = nom_p.copy()
            if 5 <= w < 25:
                for aq in anc_q[:6]:
                    pv[q2idx[aq]] = 0.040
            ct = build_per_qubit_surface_code(d, d, pv)
            om = pymatching.Matching.from_detector_error_model(ct.detector_error_model())
            smp = ct.compile_detector_sampler(seed=seed * 700 + w)
            dt, _ = smp.sample(shots=W, separate_observables=True)
            de, oe = smp.sample(shots=n_eval, separate_observables=True)

            wl["Static-MWPM"].append(eval_ler(static_m, de, oe)[0])
            wl["Oracle-MWPM"].append(eval_ler(om, de, oe)[0])
            for m in ("Spatial-Only (True r0)", "Space-Time Prior (Upgraded)", "Space-Time RL (LocalQuad)"):
                wl[m].append(eval_ler(cur_m[m], de, oe)[0])

            rates = np.mean(dt, axis=0)
            cur_m["Spatial-Only (True r0)"], _, _ = upd_old.step_window(dt, np.zeros(num_q))
            _, a_old, _ = upd_old.deconvolve_defect_probabilities(rates, advance_filter=False)
            if 5 <= w < 25:
                leakage_old.append(float(np.max(a_old[upd_old.data_mask > 0.5])))

            cur_m["Space-Time Prior (Upgraded)"], _, _ = upd_st_p.step_window(dt, np.zeros(num_q))

            ph, ae, _ = upd_st_r.deconvolve_defect_probabilities(rates, advance_filter=True, window_size=W)
            if 5 <= w < 25:
                leakage_new.append(float(np.max(ae[upd_st_r.data_mask > 0.5])))
            zl = upd_st_r.extract_local_contexts(dt, ph, ae)
            am = np.abs(getattr(upd_st_r, "_last_alpha_signed", ae)) > upd_st_r.alpha_threshold
            ac = b_st.predict(zl, active_mask=am, deterministic=False)
            cur_m["Space-Time RL (LocalQuad)"] = upd_st_r.update_graph(ac, detector_firing_rates=rates, advance_filter=False, syndromes=dt, precomputed_deconv=(ph, ae))
            b_st.update(zl, ac, upd_st_r.compute_local_rewards(rates, ac, ae), active_mask=am)

        for m in models:
            seed_lers[m].append(float(np.mean(wl[m])))

    ls_m = float(np.mean(seed_lers["Static-MWPM"]))
    lo_m = float(np.mean(seed_lers["Oracle-MWPM"]))
    denom = max(1e-7, ls_m - lo_m)
    out = {
        "summary": [
            {
                "model": m,
                "mean_ler": float(np.mean(seed_lers[m])),
                "sem_ler": float(np.std(seed_lers[m], ddof=1) / np.sqrt(len(seeds))),
                "eta_adapt_percent": 0.0 if m == "Static-MWPM" else (100.0 if m == "Oracle-MWPM" else float((ls_m - np.mean(seed_lers[m])) / denom * 100.0)),
                "seed_lers": seed_lers[m],
            }
            for m in models
        ],
        "median_max_data_leakage_spatial": float(np.median(leakage_old)),
        "median_max_data_leakage_spacetime": float(np.median(leakage_new)),
        "paired_spacetime_vs_spatial": paired_stats(np.array(seed_lers["Spatial-Only (True r0)"]), np.array(seed_lers["Space-Time RL (LocalQuad)"]), ls_m, lo_m),
    }
    for s in out["summary"]:
        print(f"  {s['model']:<32s}: {s['mean_ler']:.5f} +/- {s['sem_ler']:.5f} | eta={s['eta_adapt_percent']:6.1f}%")
    print(f"  Median false data-qubit alpha leakage: Spatial-Only={out['median_max_data_leakage_spatial']:.3f} -> Space-Time={out['median_max_data_leakage_spacetime']:.3f}")
    (OUT_DIR / "ancilla_drift_n15.json").write_text(json.dumps(out, indent=2))
    return out


def run_ablation_and_cusum_comparison(seeds=tuple(range(42, 102)), n_win: int = 40, W: int = 250, n_eval: int = 2500):
    print(f"\n[6/7] Running N={len(seeds)} Progressive Ablation (d=3, d=5, Innovation-EMA vs True CUSUM)...")
    records = []
    for d in (3, 5):
        q, _, _, _ = get_surface_code_layout(d)
        num_q = len(q)
        nom_c = build_per_qubit_surface_code(d, d, np.full(num_q, 0.001))
        static_m = pymatching.Matching.from_detector_error_model(nom_c.detector_error_model())
        base_upd = DynamicDEMUpdater(d, nom_c, p0=0.001, w_min=2.85)
        pi_bin = (base_upd.projection_matrix > 0.015).astype(np.float64)

        configs = [
            "1. Static-MWPM (Baseline)",
            "2. Innovation-EMA + Binary Pi (No NNLS)",
            "3. Unreg NNLS + Pi_cont + Innovation-EMA",
            "4. Elastic-Net ST-NNLS + Pi_cont + Innovation-EMA (No RL)",
            "5. Elastic-Net ST-NNLS + Pi_cont + True CUSUM (No RL)",
            "6. RL-MWPM (Elastic-Net ST + CUSUM + LocalQuad)",
            "Oracle-MWPM",
        ]
        seed_lers = {c: [] for c in configs}

        for seed in seeds:
            eng = NonStationaryNoiseEngine(distance=d, regime="tls", p0=0.001, seed=seed)
            u2 = base_upd.clone(solver="nnls", space_time=False, two_sided=False, filter_mode="innovation_ema")
            u3 = base_upd.clone(solver="nnls", space_time=False, two_sided=False, filter_mode="innovation_ema")
            u4 = base_upd.clone(solver="elastic_net", l1_lambda=0.018, l2_lambda=0.006, space_time=True, two_sided=True, filter_mode="innovation_ema")
            u5 = base_upd.clone(solver="elastic_net", l1_lambda=0.018, l2_lambda=0.006, space_time=True, two_sided=True, filter_mode="cusum")
            u6 = u5.clone()
            b6 = LocalQuadraticBanditAgent(local_dim=10, qubit_roles=u6.qubit_roles, alpha=0.20, kappa=1.5, ridge_lambda=15.0, seed=seed)

            cur_m = {c: static_m for c in configs}
            wl = {c: [] for c in configs}
            for w_idx in range(n_win):
                pv = eng.step()
                ct = build_per_qubit_surface_code(d, d, pv)
                om = pymatching.Matching.from_detector_error_model(ct.detector_error_model())
                smp = ct.compile_detector_sampler(seed=seed * 1000 + w_idx)
                dt, _ = smp.sample(shots=W, separate_observables=True)
                de, oe = smp.sample(shots=n_eval, separate_observables=True)

                wl["1. Static-MWPM (Baseline)"].append(eval_ler(static_m, de, oe)[0])
                wl["Oracle-MWPM"].append(eval_ler(om, de, oe)[0])
                for c in configs[1:-1]:
                    wl[c].append(eval_ler(cur_m[c], de, oe)[0])

                rates = np.mean(dt, axis=0)
                r2 = u2._update_temporal_filter(rates, window_size=W)
                sc2 = (u2.sig_norm @ np.maximum(0.0, r2 - u2.r0)) * u2.data_mask
                dw2 = 3.6 * np.clip(pi_bin @ ((sc2 > u2.score_threshold) & (u2.data_mask > 0.5)).astype(np.float64), 0.0, 1.0)
                w2 = np.clip(u2.nominal_weights - dw2, 2.85, 14.0)
                m2 = pymatching.Matching()
                for idx, (u, v, data) in enumerate(u2.raw_edges):
                    if v is None: m2.add_boundary_edge(u, weight=float(w2[idx]), fault_ids=data["fault_ids"])
                    else: m2.add_edge(u, v, weight=float(w2[idx]), fault_ids=data["fault_ids"])
                cur_m["2. Innovation-EMA + Binary Pi (No NNLS)"] = m2

                cur_m["3. Unreg NNLS + Pi_cont + Innovation-EMA"], _, _ = u3.step_window(dt, np.zeros(num_q))
                cur_m["4. Elastic-Net ST-NNLS + Pi_cont + Innovation-EMA (No RL)"], _, _ = u4.step_window(dt, np.zeros(num_q))
                cur_m["5. Elastic-Net ST-NNLS + Pi_cont + True CUSUM (No RL)"], _, _ = u5.step_window(dt, np.zeros(num_q))

                if float(np.linalg.norm(rates - u6.r0)) >= u6.epsilon_floor:
                    ph6, ae6, _ = u6.deconvolve_defect_probabilities(rates, advance_filter=True, window_size=W)
                    zl6 = u6.extract_local_contexts(dt, ph6, ae6)
                    am6 = np.abs(getattr(u6, "_last_alpha_signed", ae6)) > u6.alpha_threshold
                    ac6 = b6.predict(zl6, active_mask=am6, deterministic=False)
                    cur_m["6. RL-MWPM (Elastic-Net ST + CUSUM + LocalQuad)"] = u6.update_graph(ac6, detector_firing_rates=rates, advance_filter=False, syndromes=dt, precomputed_deconv=(ph6, ae6))
                    b6.update(zl6, ac6, u6.compute_local_rewards(rates, ac6, ae6), active_mask=am6)
                else:
                    u6._update_temporal_filter(rates, window_size=W)
                    cur_m["6. RL-MWPM (Elastic-Net ST + CUSUM + LocalQuad)"] = u6.nominal_matcher

            for c in configs:
                seed_lers[c].append(float(np.mean(wl[c])))

        ls_m = float(np.mean(seed_lers["1. Static-MWPM (Baseline)"]))
        lo_m = float(np.mean(seed_lers["Oracle-MWPM"]))
        denom = max(1e-7, ls_m - lo_m)
        print(f"  --- Ablation d={d} (N={len(seeds)}) ---")
        for c in configs:
            arr = np.array(seed_lers[c])
            mv, sv = float(np.mean(arr)), float(np.std(arr, ddof=1))
            eta = 0.0 if "Static" in c else (100.0 if "Oracle" in c else float((ls_m - mv) / denom * 100.0))
            records.append({
                "distance": d, "configuration": c, "mean_ler": mv, "std_ler": sv,
                "sem_ler": sv / np.sqrt(len(arr)), "eta_adapt_percent": eta, "seed_lers": [float(x) for x in arr]
            })
            print(f"    {c:<58s}: {mv:.5f} +/- {sv/np.sqrt(len(arr)):.5f} | eta={eta:5.1f}%")

    (OUT_DIR / "ablation_n60.json").write_text(json.dumps(records, indent=2))
    return records


def run_d9_tls_benchmark(tuning: Dict, seeds=tuple(range(42, 62)), n_win: int = 25, W: int = 250, n_eval: int = 10000):
    print(f"\n[7/7] Running d=9 Strict-Causal TLS LER Scaling Benchmark (N={len(seeds)} seeds, {n_eval} eval shots/win)...")
    d = 9
    dtune = tuning.get("per_distance", {}).get("9", tuning)
    best_dgr_a = dtune["best_dgr_alpha"]
    ema_a, ema_b = dtune["best_ema_alpha_beta"]
    sp_min, sp_max = dtune["best_spitz_pmin_pmax"]

    q, _, _, _ = get_surface_code_layout(d)
    num_q = len(q)
    nom_c = build_per_qubit_surface_code(d, d, np.full(num_q, 0.001))
    static_m = pymatching.Matching.from_detector_error_model(nom_c.detector_error_model())
    base_upd = DynamicDEMUpdater(d, nom_c, p0=0.001, w_min=2.85)

    models = [
        "Static-MWPM",
        "DGR (Tuned)",
        "Spitz-Corr (Tuned)",
        "EMA-Heuristic (Tuned)",
        "Prior-Only (No RL)",
        "RL-MWPM (LocalQuad)",
        "Oracle-MWPM",
    ]
    seed_lers = {m: [] for m in models}
    err_counts = {m: 0 for m in models}
    seed_in_us = {m: [] for m in models}
    seed_out_ms = {m: [] for m in models}
    total_shots = len(seeds) * n_win * n_eval

    for seed in seeds:
        eng = NonStationaryNoiseEngine(distance=d, regime="tls", p0=0.001, seed=seed)
        dgr = DGRReweightMWPM(nom_c, alpha=best_dgr_a)
        spitz = SpitzCorrMWPM(nom_c, p_min=sp_min, p_max=sp_max)
        ema = EMAHeuristicMWPM(nom_c, nominal_p=0.001, alpha=ema_a, beta=ema_b)
        upd_prior = base_upd.clone(solver="elastic_net", l1_lambda=0.018, l2_lambda=0.006, space_time=True, two_sided=True, filter_mode="cusum")
        upd_new = base_upd.clone(solver="elastic_net", l1_lambda=0.018, l2_lambda=0.006, space_time=True, two_sided=True, filter_mode="cusum")
        b_new = LocalQuadraticBanditAgent(local_dim=10, qubit_roles=upd_new.qubit_roles, alpha=0.20, kappa=1.5, ridge_lambda=15.0, seed=seed)

        cur_m = {m: static_m for m in models}
        wl = {m: [] for m in models}
        wi = {m: [] for m in models}
        wo = {m: [] for m in models}

        for w_idx in range(n_win):
            pv = eng.step()
            c_true = build_per_qubit_surface_code(d, d, pv)
            o_m = pymatching.Matching.from_detector_error_model(c_true.detector_error_model())
            smp = c_true.compile_detector_sampler(seed=seed * 1000 + w_idx)
            dt, _ = smp.sample(shots=W, separate_observables=True)
            de, oe = smp.sample(shots=n_eval, separate_observables=True)

            cur_m["Static-MWPM"] = static_m
            cur_m["Oracle-MWPM"] = o_m
            for m in models:
                t0 = time.perf_counter()
                preds = cur_m[m].decode_batch(de)
                dt_us = (time.perf_counter() - t0) / n_eval * 1e6
                fails = np.any(preds != oe, axis=1)
                err_counts[m] += int(np.sum(fails))
                wl[m].append(float(np.mean(fails)))
                wi[m].append(dt_us)

            rates = np.mean(dt, axis=0)
            t0 = time.perf_counter(); cur_m["DGR (Tuned)"] = dgr.reweight(dt); wo["DGR (Tuned)"].append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter(); cur_m["Spitz-Corr (Tuned)"] = spitz.reweight(dt); wo["Spitz-Corr (Tuned)"].append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter(); cur_m["EMA-Heuristic (Tuned)"] = ema.reweight(dt); wo["EMA-Heuristic (Tuned)"].append((time.perf_counter() - t0) * 1e3)

            t0 = time.perf_counter()
            cur_m["Prior-Only (No RL)"], _, _ = upd_prior.step_window(dt, np.zeros(num_q))
            wo["Prior-Only (No RL)"].append((time.perf_counter() - t0) * 1e3)

            t0 = time.perf_counter()
            if float(np.linalg.norm(rates - upd_new.r0)) < upd_new.epsilon_floor:
                upd_new.hold_count += 1
                upd_new._update_temporal_filter(rates, window_size=W)
                cur_m["RL-MWPM (LocalQuad)"] = upd_new.nominal_matcher
            else:
                ph, ae, _ = upd_new.deconvolve_defect_probabilities(rates, advance_filter=True, window_size=W)
                zl = upd_new.extract_local_contexts(dt, ph, ae)
                am = np.abs(getattr(upd_new, "_last_alpha_signed", ae)) > upd_new.alpha_threshold
                ac = b_new.predict(zl, active_mask=am, deterministic=False)
                cur_m["RL-MWPM (LocalQuad)"] = upd_new.update_graph(ac, detector_firing_rates=rates, advance_filter=False, syndromes=dt, precomputed_deconv=(ph, ae))
                rw_g = upd_new.compute_self_supervised_reward(rates, ac, precomputed_deconv=(ph, ae))
                if rw_g < upd_new.rollback_reward_floor:
                    upd_new.rollback_count += 1
                    upd_new.reset()
                    cur_m["RL-MWPM (LocalQuad)"] = upd_new.nominal_matcher
                else:
                    b_new.update(zl, ac, upd_new.compute_local_rewards(rates, ac, ae), active_mask=am)
            wo["RL-MWPM (LocalQuad)"].append((time.perf_counter() - t0) * 1e3)

        del b_new
        for m in models:
            seed_lers[m].append(float(np.mean(wl[m])))
            seed_in_us[m].append(float(np.mean(wi[m])))
            if wo[m]:
                seed_out_ms[m].append(float(np.mean(wo[m])))

    ls_m = float(np.mean(seed_lers["Static-MWPM"]))
    lo_m = float(np.mean(seed_lers["Oracle-MWPM"]))
    denom = max(1e-7, ls_m - lo_m)
    rows = []
    for m in models:
        arr = np.array(seed_lers[m], dtype=np.float64)
        mv = float(np.mean(arr))
        sem_v = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
        w_lo, w_hi = wilson_ci(err_counts[m], total_shots)
        eta = 0.0 if m == "Static-MWPM" else (100.0 if m == "Oracle-MWPM" else float((ls_m - mv) / denom * 100.0))
        row = {
            "distance": d,
            "model": m,
            "total_shots": total_shots,
            "logical_errors": err_counts[m],
            "mean_ler": mv,
            "sem_ler": sem_v,
            "wilson_95_ci": [w_lo, w_hi],
            "eta_adapt_percent": eta,
            "inner_round_us": float(np.mean(seed_in_us[m]) / d),
            "outer_python_ms": float(np.mean(seed_out_ms[m])) if seed_out_ms[m] else 0.0,
            "tuned_dgr_alpha": best_dgr_a,
            "seed_lers": [float(x) for x in arr],
        }
        if m in ("Prior-Only (No RL)", "RL-MWPM (LocalQuad)"):
            row["vs_static_stats"] = paired_stats(np.array(seed_lers["Static-MWPM"]), arr, l_stat_m=ls_m, l_ora_m=lo_m) if False else paired_stats(np.array(seed_lers["Static-MWPM"]), arr, ls_m, lo_m)
            row["vs_dgr_stats"] = paired_stats(np.array(seed_lers["DGR (Tuned)"]), arr, ls_m, lo_m)
            if m == "RL-MWPM (LocalQuad)":
                row["vs_prior_stats"] = paired_stats(np.array(seed_lers["Prior-Only (No RL)"]), arr, ls_m, lo_m)
        rows.append(row)
        print(f"    {m:<24s}: err={err_counts[m]:5d}/{total_shots} | LER={mv:.6f} +/- {sem_v:.6f} | in={row['inner_round_us']:.3f} us/rnd | out={row['outer_python_ms']:.2f} ms")

    (OUT_DIR / "master_d9_n20.json").write_text(json.dumps(rows, indent=2))
    return rows


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=str, default=None, help="Comma-separated stage indices (1..7)")
    args = parser.parse_args()
    only = set(int(x.strip()) for x in args.only.split(",")) if args.only else {1, 2, 6, 7}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    tuning_path = OUT_DIR / "baseline_tuning_per_distance.json"
    tuning = json.loads(tuning_path.read_text()) if (1 not in only and tuning_path.is_file()) else run_baseline_tuning()
    if 2 in only: run_master_n30(tuning)
    if 3 in only: run_regime_c_and_controls_n30(tuning)
    if 4 in only: run_two_sided_and_inhomogeneous()
    if 5 in only: run_ancilla_drift_n15()
    if 6 in only: run_ablation_and_cusum_comparison()
    if 7 in only: run_d9_tls_benchmark(tuning)
    print(f"\n[REVISION BENCHMARKS COMPLETE in {time.perf_counter() - t0:.1f}s]")


if __name__ == "__main__":
    main()
