"""
QECRL — Frozen Option B Experiment: Covariance-Aware LocalQuad-Cov vs. Prior-Only (N=30 Seeds)
==============================================================================================
Tests whether augmenting the 1st-order firing-rate local reward with 2nd-order pairwise edge
covariance-excess reduction (reward_mode="cov_hybrid") produces a statistically significant
improvement over Prior-Only (No RL) and 1st-order LocalQuad in regimes where 1st-order priors
leave residual error:
  1. Regime C: Correlated 2x2 crosstalk (d=5, p2q -> 0.020)
  2. Inhomogeneous Uncalibrated Baseline (true p0(q) varies 8x while decoder uses p0=0.001)
  3. Combined Correlated 2x2 Crosstalk + Inhomogeneous Uncalibrated Mismatch

Hyperparameters (alpha=0.20, kappa=1.5, ridge_lambda=15.0) are frozen on held-out seeds
before touching test seeds 42..86. All results are reported verbatim regardless of p-value.
"""

from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
import scipy.stats as stats
import pymatching

from qecrl.utils.stim_circuits import get_surface_code_layout, build_per_qubit_surface_code
from qecrl.noise.noise_engine import NonStationaryNoiseEngine
from qecrl.decoders.graph_updater import DynamicDEMUpdater
from qecrl.agents.linucb_bandit import LocalQuadraticBanditAgent

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "results"


def eval_ler(matcher: pymatching.Matching, dets: np.ndarray, obs: np.ndarray) -> float:
    preds = matcher.decode_batch(dets)
    return float(np.mean(np.any(preds != obs, axis=1)))


def holm_bonferroni(p_vals: List[float]) -> List[float]:
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=np.float64)
    rmax = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_vals[idx]) * (m - rank))
        rmax = max(rmax, val)
        adj[idx] = rmax
    return [float(x) for x in adj]


def paired_seed_stats(base_arr: np.ndarray, test_arr: np.ndarray, rng_seed: int = 99) -> Dict:
    diffs = base_arr - test_arr  # positive => test_arr has lower LER
    t_s, p_t = stats.ttest_rel(base_arr, test_arr)
    w_s, p_w = (0.0, 1.0) if np.allclose(diffs, 0.0) else stats.wilcoxon(base_arr, test_arr)
    rng = np.random.default_rng(rng_seed)
    boots = [float(np.mean(diffs[rng.integers(0, len(diffs), size=len(diffs))])) for _ in range(10000)]
    return {
        "mean_ler_diff": float(np.mean(diffs)),
        "sem_ler_diff": float(np.std(diffs, ddof=1) / np.sqrt(len(diffs))),
        "t_stat": float(t_s) if not np.isnan(t_s) else 0.0,
        "p_ttest": float(p_t) if not np.isnan(p_t) else 1.0,
        "wilcoxon_w": float(w_s),
        "p_wilcoxon": float(p_w),
        "bootstrap_95_ci_diff": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
    }


def run_regime(
    regime_key: str,
    title: str,
    seeds=tuple(range(42, 72)),
    n_win: int = 35,
    W: int = 250,
    n_eval: int = 2500,
) -> Dict:
    print(f"\n[Option B - {title}] Running N={len(seeds)} disjoint paired seeds...")
    d = 5
    q, coords, data_q, anc_q = get_surface_code_layout(d)
    num_q = len(q)
    nom_p_assumed = np.full(num_q, 0.001, dtype=np.float64)
    p2q_assumed = 0.002 if "crosstalk" in regime_key else 0.0
    nom_c = (
        build_per_qubit_surface_code(d, d, nom_p_assumed, p2q_vec=np.full(num_q, p2q_assumed))
        if p2q_assumed > 0
        else build_per_qubit_surface_code(d, d, nom_p_assumed)
    )
    static_m = pymatching.Matching.from_detector_error_model(nom_c.detector_error_model())
    base_upd = DynamicDEMUpdater(
        d, nom_c, p0=0.001, w_min=2.85,
        solver="elastic_net", l1_lambda=0.018, l2_lambda=0.006,
        space_time=True, two_sided=True, filter_mode="cusum",
    )

    models = [
        "Static-MWPM",
        "Prior-Only (No RL)",
        "RL-MWPM (LocalQuad, 1st-Order)",
        "RL-MWPM (LocalQuad-Cov, 2nd-Order)",
        "Oracle-MWPM",
    ]
    seed_lers = {m: [] for m in models}

    for seed in seeds:
        rng_m = np.random.default_rng(seed + 4000)
        if "inhomog" in regime_key:
            base_p0 = np.exp(rng_m.uniform(np.log(0.0005), np.log(0.004), size=num_q))
        else:
            base_p0 = np.full(num_q, 0.001, dtype=np.float64)

        eng_mode = "crosstalk" if "crosstalk" in regime_key else "tls"
        eng = NonStationaryNoiseEngine(distance=d, regime=eng_mode, p0=0.001, seed=seed)

        upd_pr = base_upd.clone()
        upd_1 = base_upd.clone()
        upd_cov = base_upd.clone()
        b_1 = LocalQuadraticBanditAgent(local_dim=10, qubit_roles=upd_1.qubit_roles, alpha=0.20, kappa=1.5, ridge_lambda=15.0, seed=seed)
        b_cov = LocalQuadraticBanditAgent(local_dim=10, qubit_roles=upd_cov.qubit_roles, alpha=0.20, kappa=1.5, ridge_lambda=15.0, seed=seed)

        cur_m = {m: static_m for m in models}
        wl = {m: [] for m in models}

        for w_idx in range(n_win):
            pv = eng.step().copy()
            if "inhomog" in regime_key:
                pv = np.clip(pv + (base_p0 - 0.001), 0.0003, 0.060)
            if "crosstalk" in regime_key:
                p2q = eng.get_p2q_vec()
                ct = build_per_qubit_surface_code(d, d, pv, p2q_vec=p2q)
            else:
                ct = build_per_qubit_surface_code(d, d, pv)
            om = pymatching.Matching.from_detector_error_model(ct.detector_error_model())
            smp = ct.compile_detector_sampler(seed=seed * 1200 + w_idx)
            dt, _ = smp.sample(shots=W, separate_observables=True)
            de, oe = smp.sample(shots=n_eval, separate_observables=True)

            wl["Static-MWPM"].append(eval_ler(static_m, de, oe))
            wl["Oracle-MWPM"].append(eval_ler(om, de, oe))
            for m in ("Prior-Only (No RL)", "RL-MWPM (LocalQuad, 1st-Order)", "RL-MWPM (LocalQuad-Cov, 2nd-Order)"):
                wl[m].append(eval_ler(cur_m[m], de, oe))

            rates = np.mean(dt, axis=0)
            cur_m["Prior-Only (No RL)"], _, _ = upd_pr.step_window(dt, np.zeros(num_q))

            # 1st-Order LocalQuad
            if float(np.linalg.norm(rates - upd_1.r0)) >= upd_1.epsilon_floor:
                ph1, ae1, _ = upd_1.deconvolve_defect_probabilities(rates, advance_filter=True, window_size=W)
                zl1 = upd_1.extract_local_contexts(dt, ph1, ae1)
                am1 = np.abs(getattr(upd_1, "_last_alpha_signed", ae1)) > upd_1.alpha_threshold
                ac1 = b_1.predict(zl1, active_mask=am1, deterministic=False)
                cur_m["RL-MWPM (LocalQuad, 1st-Order)"] = upd_1.update_graph(
                    ac1, detector_firing_rates=rates, advance_filter=False, syndromes=dt, precomputed_deconv=(ph1, ae1)
                )
                rw1 = upd_1.compute_local_rewards(rates, ac1, ae1, reward_mode="first_order")
                b_1.update(zl1, ac1, rw1, active_mask=am1)
            else:
                upd_1._update_temporal_filter(rates, window_size=W)
                cur_m["RL-MWPM (LocalQuad, 1st-Order)"] = upd_1.nominal_matcher

            # 2nd-Order LocalQuad-Cov
            if float(np.linalg.norm(rates - upd_cov.r0)) >= upd_cov.epsilon_floor:
                phc, aec, _ = upd_cov.deconvolve_defect_probabilities(rates, advance_filter=True, window_size=W)
                zlc = upd_cov.extract_local_contexts(dt, phc, aec)
                amc = np.abs(getattr(upd_cov, "_last_alpha_signed", aec)) > upd_cov.alpha_threshold
                acc = b_cov.predict(zlc, active_mask=amc, deterministic=False)
                cur_m["RL-MWPM (LocalQuad-Cov, 2nd-Order)"] = upd_cov.update_graph(
                    acc, detector_firing_rates=rates, advance_filter=False, syndromes=dt, precomputed_deconv=(phc, aec)
                )
                rwc = upd_cov.compute_local_rewards(
                    rates, acc, aec, reward_mode="cov_hybrid", syndromes=dt, p_hat=phc
                )
                b_cov.update(zlc, acc, rwc, active_mask=amc)
            else:
                upd_cov._update_temporal_filter(rates, window_size=W)
                cur_m["RL-MWPM (LocalQuad-Cov, 2nd-Order)"] = upd_cov.nominal_matcher

        for m in models:
            seed_lers[m].append(float(np.mean(wl[m])))

    ls_m = float(np.mean(seed_lers["Static-MWPM"]))
    lo_m = float(np.mean(seed_lers["Oracle-MWPM"]))
    denom = max(1e-7, ls_m - lo_m)

    summary = {}
    for m in models:
        arr = np.array(seed_lers[m], dtype=np.float64)
        mv = float(np.mean(arr))
        sv = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
        eta = 0.0 if m == "Static-MWPM" else (100.0 if m == "Oracle-MWPM" else float((ls_m - mv) / denom * 100.0))
        summary[m] = {"mean_ler": mv, "sem_ler": sv, "eta_adapt_percent": eta, "seed_lers": [float(x) for x in arr]}
        print(f"  {m:<36s}: {mv:.5f} +/- {sv:.5f} | eta={eta:6.1f}%")

    p_cov_vs_prior = paired_seed_stats(np.array(seed_lers["Prior-Only (No RL)"]), np.array(seed_lers["RL-MWPM (LocalQuad-Cov, 2nd-Order)"]))
    p_cov_vs_1st = paired_seed_stats(np.array(seed_lers["RL-MWPM (LocalQuad, 1st-Order)"]), np.array(seed_lers["RL-MWPM (LocalQuad-Cov, 2nd-Order)"]))
    print(f"  [Paired] LocalQuad-Cov vs Prior-Only : dLER={p_cov_vs_prior['mean_ler_diff']:+.6f} (p_t={p_cov_vs_prior['p_ttest']:.4f}, p_w={p_cov_vs_prior['p_wilcoxon']:.4f})")
    print(f"  [Paired] LocalQuad-Cov vs 1st-Order  : dLER={p_cov_vs_1st['mean_ler_diff']:+.6f} (p_t={p_cov_vs_1st['p_ttest']:.4f}, p_w={p_cov_vs_1st['p_wilcoxon']:.4f})")

    return {
        "regime": regime_key,
        "title": title,
        "n_seeds": len(seeds),
        "summary": summary,
        "paired_cov_vs_prior": p_cov_vs_prior,
        "paired_cov_vs_1st_order": p_cov_vs_1st,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    regimes = [
        ("crosstalk_2x2", "Regime C: Correlated 2x2 Crosstalk"),
        ("inhomog_tls", "Uncalibrated Inhomogeneous p0 + TLS"),
        ("crosstalk_inhomog", "Combined 2x2 Crosstalk + Inhomogeneous p0"),
    ]
    results = [run_regime(k, t) for k, t in regimes]
    p_pr_adj = holm_bonferroni([r["paired_cov_vs_prior"]["p_ttest"] for r in results])
    p_1s_adj = holm_bonferroni([r["paired_cov_vs_1st_order"]["p_ttest"] for r in results])
    for idx, r in enumerate(results):
        r["paired_cov_vs_prior"]["p_holm"] = p_pr_adj[idx]
        r["paired_cov_vs_1st_order"]["p_holm"] = p_1s_adj[idx]
        print(f"  [Holm {r['regime']}] Cov vs Prior p_holm={p_pr_adj[idx]:.4f} | Cov vs 1st-Order p_holm={p_1s_adj[idx]:.4f}")

    (OUT_DIR / "option_b_localquad_cov_n30.json").write_text(json.dumps({"experiments": results}, indent=2))
    print(f"\n[DONE] Saved option_b_localquad_cov_n30.json in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
