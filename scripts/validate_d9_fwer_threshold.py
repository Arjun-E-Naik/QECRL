"""
Validate Extreme-Value Multiple-Testing-Adjusted CUSUM Thresholds at d=9
=========================================================================
Compares the baseline unadjusted thresholds (cusum_h=4.5, z_jump_thresh=3.2)
against analytical family-wise error-rate (FWER) scaled thresholds across
|V|=720 detectors at d=9:
  1. Nominal p0=0.001 false-reset replay (400 windows, W=250).
  2. Exact N=20 d=9 TLS benchmark (seeds 42..61, 25 windows/seed, 10k shots/win,
     5,000,000 total shots) with frozen hyperparameters matching Table 2.
"""

from __future__ import annotations
import json
import math
import time
from pathlib import Path
import numpy as np
import pymatching
import scipy.stats as stats

from qecrl.utils.stim_circuits import get_surface_code_layout, build_per_qubit_surface_code
from qecrl.noise.noise_engine import NonStationaryNoiseEngine
from qecrl.decoders.graph_updater import DynamicDEMUpdater
from qecrl.agents.linucb_bandit import LocalQuadraticBanditAgent

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "results"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def paired_stats(base_arr: np.ndarray, test_arr: np.ndarray, stat_mean: float, ora_mean: float, rng_seed: int = 123):
    denom = max(1e-7, stat_mean - ora_mean)
    diffs = base_arr - test_arr
    t_stat, p_t = stats.ttest_rel(base_arr, test_arr)
    w_stat, p_w = (0.0, 1.0) if np.allclose(diffs, 0.0) else stats.wilcoxon(base_arr, test_arr)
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


def eval_nominal_false_reset(base_upd: DynamicDEMUpdater, cusum_h: float, z_thresh: float, n_win: int = 400, W: int = 250) -> float:
    upd = base_upd.clone(
        solver="elastic_net",
        l1_lambda=0.018,
        l2_lambda=0.006,
        space_time=True,
        two_sided=True,
        filter_mode="cusum",
        cusum_k=0.8,
        cusum_h=cusum_h,
        z_jump_thresh=z_thresh,
    )
    smp = upd.nominal_circuit.compile_detector_sampler(seed=9001)
    triggers = 0
    for _ in range(n_win):
        dets, _ = smp.sample(shots=W, separate_observables=True)
        rates = np.mean(dets, axis=0)
        if not upd.ema_initialized:
            upd._update_temporal_filter(rates, window_size=W)
            continue
        sigma = np.maximum(np.sqrt(np.maximum(upd.ema_rates * (1.0 - upd.ema_rates), 1e-4) / W), 0.006)
        z_vec = (rates - upd.ema_rates) / sigma
        z_jump = float(np.max(np.abs(z_vec)))
        c_pos = np.maximum(0.0, upd.cusum_pos + z_vec - upd.cusum_k)
        c_neg = np.maximum(0.0, upd.cusum_neg - z_vec - upd.cusum_k)
        c_max = float(max(np.max(c_pos), np.max(c_neg)))
        max_inst_excess = float(np.max(rates - upd.r0))
        max_ema_excess = float(np.max(upd.ema_rates - upd.r0))
        if not (max_inst_excess < 0.012 and max_ema_excess > 0.020) and (c_max > cusum_h or z_jump > z_thresh):
            triggers += 1
        upd._update_temporal_filter(rates, window_size=W)
    return float(triggers / max(n_win - 1, 1))


def main():
    t0 = time.perf_counter()
    d = 9
    seeds = tuple(range(42, 62))
    n_win = 25
    n_eval = 10000
    W = 250
    total_shots = len(seeds) * n_win * n_eval

    q, _, _, _ = get_surface_code_layout(d)
    num_q = len(q)
    nom_c = build_per_qubit_surface_code(d, d, np.full(num_q, 0.001))
    base_upd = DynamicDEMUpdater(d, nom_c, p0=0.001, w_min=2.85)
    V = base_upd.num_detectors  # 720

    # Analytical extreme-value + Siegmund CUSUM scaling anchored to d=3 (|V_3|=24):
    z_fwer_05 = math.sqrt(2.0 * math.log(2.0 * V / 0.05))   # ~4.532
    h_fwer_05 = 4.5 + math.log(V / 24.0) / (2.0 * 0.8)       # ~6.626
    z_fwer_01 = math.sqrt(2.0 * math.log(2.0 * V / 0.01))   # ~4.873
    h_fwer_01 = h_fwer_05 + math.log(5.0) / (2.0 * 0.8)      # ~7.632

    configs = [
        ("Unadjusted (h=4.5, z=3.2)", 4.5, 3.2),
        ("FWER_alpha0.05", round(h_fwer_05, 3), round(z_fwer_05, 3)),
        ("FWER_alpha0.01", round(h_fwer_01, 3), round(z_fwer_01, 3)),
    ]

    nom_rates = {}
    print(f"[d=9, |V|={V}] Checking 400-window nominal p0=0.001 false-reset rates:")
    for label, hc, zt in configs:
        fr = eval_nominal_false_reset(base_upd, hc, zt)
        nom_rates[label] = {"cusum_h": hc, "z_jump_thresh": zt, "nominal_false_reset_rate": fr}
        print(f"  {label:<28s}: h_c={hc:.3f}, z_thresh={zt:.3f} -> false_reset={fr*100:.1f}%")

    # Load verified Static, DGR, and Oracle seed_lers on identical N=20 d=9 trajectories
    master_d9 = json.loads((OUT_DIR / "master_d9_n20.json").read_text())
    by_model = {r["model"]: r for r in master_d9}
    static_arr = np.array(by_model["Static-MWPM"]["seed_lers"], dtype=np.float64)
    dgr_arr = np.array(by_model["DGR (Tuned)"]["seed_lers"], dtype=np.float64)
    ls_m = float(by_model["Static-MWPM"]["mean_ler"])
    lo_m = float(by_model["Oracle-MWPM"]["mean_ler"])
    denom = max(1e-7, ls_m - lo_m)

    # Evaluate FWER_alpha0.05 and FWER_alpha0.01 on the EXACT N=20 d=9 TLS shot streams
    eval_configs = configs[1:]
    seed_lers = {f"{lbl}_{arm}": [] for lbl, _, _ in eval_configs for arm in ("Prior-Only", "RL-MWPM")}
    err_counts = {f"{lbl}_{arm}": 0 for lbl, _, _ in eval_configs for arm in ("Prior-Only", "RL-MWPM")}

    for seed in seeds:
        eng = NonStationaryNoiseEngine(distance=d, regime="tls", p0=0.001, seed=seed)
        state = {}
        for lbl, hc, zt in eval_configs:
            up_p = base_upd.clone(solver="elastic_net", l1_lambda=0.018, l2_lambda=0.006, space_time=True, two_sided=True, filter_mode="cusum", cusum_k=0.8, cusum_h=hc, z_jump_thresh=zt)
            up_r = base_upd.clone(solver="elastic_net", l1_lambda=0.018, l2_lambda=0.006, space_time=True, two_sided=True, filter_mode="cusum", cusum_k=0.8, cusum_h=hc, z_jump_thresh=zt)
            b_r = LocalQuadraticBanditAgent(local_dim=10, qubit_roles=up_r.qubit_roles, alpha=0.20, kappa=1.5, ridge_lambda=15.0, seed=seed)
            state[lbl] = (up_p, up_r, b_r, base_upd.nominal_matcher, base_upd.nominal_matcher)

        wl = {k: [] for k in seed_lers}
        for w_idx in range(n_win):
            pv = eng.step()
            c_true = build_per_qubit_surface_code(d, d, pv)
            smp = c_true.compile_detector_sampler(seed=seed * 1000 + w_idx)
            dt, _ = smp.sample(shots=W, separate_observables=True)
            de, oe = smp.sample(shots=n_eval, separate_observables=True)
            rates = np.mean(dt, axis=0)

            for lbl, _, _ in eval_configs:
                up_p, up_r, b_r, m_p, m_r = state[lbl]
                for arm_key, m_cur in ((f"{lbl}_Prior-Only", m_p), (f"{lbl}_RL-MWPM", m_r)):
                    preds = m_cur.decode_batch(de)
                    fails = np.any(preds != oe, axis=1)
                    err_counts[arm_key] += int(np.sum(fails))
                    wl[arm_key].append(float(np.mean(fails)))

                next_p, _, _ = up_p.step_window(dt, np.zeros(num_q))
                if float(np.linalg.norm(rates - up_r.r0)) < up_r.epsilon_floor:
                    up_r.hold_count += 1
                    up_r._update_temporal_filter(rates, window_size=W)
                    next_r = up_r.nominal_matcher
                else:
                    ph, ae, _ = up_r.deconvolve_defect_probabilities(rates, advance_filter=True, window_size=W)
                    zl = up_r.extract_local_contexts(dt, ph, ae)
                    am = np.abs(getattr(up_r, "_last_alpha_signed", ae)) > up_r.alpha_threshold
                    ac = b_r.predict(zl, active_mask=am, deterministic=False)
                    next_r = up_r.update_graph(ac, detector_firing_rates=rates, advance_filter=False, syndromes=dt, precomputed_deconv=(ph, ae))
                    rw_g = up_r.compute_self_supervised_reward(rates, ac, precomputed_deconv=(ph, ae))
                    if rw_g < up_r.rollback_reward_floor:
                        up_r.rollback_count += 1
                        up_r.reset()
                        next_r = up_r.nominal_matcher
                    else:
                        b_r.update(zl, ac, up_r.compute_local_rewards(rates, ac, ae), active_mask=am)
                state[lbl] = (up_p, up_r, b_r, next_p, next_r)

        for k in seed_lers:
            seed_lers[k].append(float(np.mean(wl[k])))
        print(f"  completed seed {seed} ({len(seed_lers[f'{eval_configs[0][0]}_RL-MWPM'])}/{len(seeds)})")

    results = {}
    for lbl, hc, zt in eval_configs:
        for arm in ("Prior-Only", "RL-MWPM"):
            k = f"{lbl}_{arm}"
            arr = np.array(seed_lers[k], dtype=np.float64)
            mv = float(np.mean(arr))
            sem_v = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
            med_v = float(np.median(arr))
            results[k] = {
                "config": lbl,
                "arm": arm,
                "cusum_h": hc,
                "z_jump_thresh": zt,
                "nominal_false_reset_rate": nom_rates[lbl]["nominal_false_reset_rate"],
                "total_shots": total_shots,
                "logical_errors": err_counts[k],
                "mean_ler": mv,
                "sem_ler": sem_v,
                "median_ler": med_v,
                "wilson_95_ci": wilson_ci(err_counts[k], total_shots),
                "eta_adapt_percent": float((ls_m - mv) / denom * 100.0),
                "vs_static_stats": paired_stats(static_arr, arr, ls_m, lo_m),
                "vs_dgr_stats": paired_stats(dgr_arr, arr, ls_m, lo_m),
                "seed_lers": [float(x) for x in arr],
            }
            print(f"  {k:<32s}: err={err_counts[k]:4d}/{total_shots} | LER={mv:.6f} +/- {sem_v:.6f} | med={med_v:.6f} | p_stat={results[k]['vs_static_stats']['p_ttest']:.4g} | p_dgr_W={results[k]['vs_dgr_stats']['p_wilcoxon']:.4g}")

    payload = {
        "distance": d,
        "num_detectors": V,
        "seeds": list(seeds),
        "total_shots": total_shots,
        "nominal_false_resets": nom_rates,
        "baseline_unadjusted": {
            "Prior-Only": {
                "logical_errors": by_model["Prior-Only (No RL)"]["logical_errors"],
                "mean_ler": by_model["Prior-Only (No RL)"]["mean_ler"],
                "sem_ler": by_model["Prior-Only (No RL)"]["sem_ler"],
                "nominal_false_reset_rate": nom_rates["Unadjusted (h=4.5, z=3.2)"]["nominal_false_reset_rate"],
            },
            "RL-MWPM": {
                "logical_errors": by_model["RL-MWPM (LocalQuad)"]["logical_errors"],
                "mean_ler": by_model["RL-MWPM (LocalQuad)"]["mean_ler"],
                "sem_ler": by_model["RL-MWPM (LocalQuad)"]["sem_ler"],
                "nominal_false_reset_rate": nom_rates["Unadjusted (h=4.5, z=3.2)"]["nominal_false_reset_rate"],
            },
            "Static-MWPM": {
                "logical_errors": by_model["Static-MWPM"]["logical_errors"],
                "mean_ler": by_model["Static-MWPM"]["mean_ler"],
            },
            "DGR (Tuned)": {
                "logical_errors": by_model["DGR (Tuned)"]["logical_errors"],
                "mean_ler": by_model["DGR (Tuned)"]["mean_ler"],
            },
        },
        "fwer_results": results,
    }
    (OUT_DIR / "d9_fwer_threshold_ablation.json").write_text(json.dumps(payload, indent=2))
    print(f"[DONE] Saved results/d9_fwer_threshold_ablation.json in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
