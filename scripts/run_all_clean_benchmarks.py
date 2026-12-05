"""
QECRL — Unified Clean Benchmark & Ablation Runner
=================================================
Executes all simulation benchmarks cleanly on identical syndrome streams
with zero hardcoded results, zero synthetic scatter points, and zero label leaks.
Outputs verified JSONs to QECRL/results/.
"""

from __future__ import annotations
import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import json
import time
from typing import Tuple
import numpy as np
import scipy.stats as stats
import pymatching
import stim

from qecrl.utils.stim_circuits import get_surface_code_layout, build_per_qubit_surface_code
from qecrl.noise.noise_engine import NonStationaryNoiseEngine
from qecrl.features.syndrome_features import SyndromeFeatureExtractor
from qecrl.decoders.graph_updater import DynamicDEMUpdater
from qecrl.decoders.classical_adaptive import (
    SpitzCorrMWPM,
    EMAHeuristicMWPM,
    DGRReweightMWPM,
    RecMWPMDecoder,
)
from qecrl.agents.linucb_bandit import LinUCBBanditAgent


class PureRLShotDecoder:
    """Two-layer MLP trained via SGD on supervised syndromes -> observable flip."""

    def __init__(self, num_detectors: int, hidden: int = 64, lr: float = 0.05, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0.0, np.sqrt(2.0 / max(num_detectors, 1)), (num_detectors, hidden)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.w2 = rng.normal(0.0, np.sqrt(1.0 / hidden), (hidden, 1)).astype(np.float32)
        self.b2 = np.zeros(1, dtype=np.float32)
        self.lr = lr

    def train_step(self, syndromes: np.ndarray, obs: np.ndarray, epochs: int = 5):
        X = syndromes.astype(np.float32)
        y = obs[:, :1].astype(np.float32)
        n = max(len(X), 1)
        for _ in range(epochs):
            z1 = X @ self.w1 + self.b1
            h = np.maximum(0.0, z1)
            logits = np.clip(h @ self.w2 + self.b2, -15.0, 15.0)
            p = 1.0 / (1.0 + np.exp(-logits))
            dz2 = (p - y) / n
            dw2 = h.T @ dz2
            db2 = np.sum(dz2, axis=0)
            dh = dz2 @ self.w2.T
            dz1 = dh * (z1 > 0)
            dw1 = X.T @ dz1
            db1 = np.sum(dz1, axis=0)
            self.w2 -= self.lr * dw2
            self.b2 -= self.lr * db2
            self.w1 -= self.lr * dw1
            self.b1 -= self.lr * db1

    def decode_batch(self, syndromes: np.ndarray) -> np.ndarray:
        X = syndromes.astype(np.float32)
        h = np.maximum(0.0, X @ self.w1 + self.b1)
        logits = h @ self.w2 + self.b2
        return (logits > 0.0).astype(np.uint8)


class DiscretizedLinUCBAgent:
    """Discretized K-arm LinUCB baseline."""

    def __init__(self, context_dim: int, action_dim: int, K: int = 5, alpha: float = 1.2):
        self.K = K
        self.action_dim = action_dim
        self.alpha = alpha
        self.arms = np.linspace(-1.0, 1.0, K)
        self.agents = [LinUCBBanditAgent(context_dim=context_dim, action_dim=action_dim, alpha=alpha) for _ in range(K)]

    def predict(self, context: np.ndarray) -> np.ndarray:
        x_raw = context.astype(np.float64)
        x = x_raw / max(np.linalg.norm(x_raw), 1e-4)
        scores = np.zeros((self.K, self.action_dim), dtype=np.float64)
        for k, ag in enumerate(self.agents):
            theta = np.einsum("qij,qj->qi", ag.A_inv, ag.b)
            v = np.einsum("qij,j->qi", ag.A_inv, x)
            var = np.einsum("qi,i->q", v, x)
            scores[k] = (theta @ x) + self.alpha * np.sqrt(np.maximum(var, 1e-6))
        best_k = np.argmax(scores, axis=0)
        return self.arms[best_k]

    def update(self, context: np.ndarray, action: np.ndarray, reward: float):
        for k in range(self.K):
            mask = np.abs(action - self.arms[k]) < 1e-6
            if np.any(mask):
                self.agents[k].update(context, action, reward, active_mask=mask)


def eval_ler(matcher: pymatching.Matching, dets: np.ndarray, obs: np.ndarray) -> Tuple[float, float]:
    t0 = time.perf_counter()
    preds = matcher.decode_batch(dets)
    dt_us = (time.perf_counter() - t0) / max(len(dets), 1) * 1e6
    ler = float(np.mean(np.any(preds != obs, axis=1)))
    return ler, dt_us


def run_fig1_static_vs_oracle(out_dir: Path, seed: int = 42, num_windows: int = 50, W: int = 250, n_eval: int = 2500):
    print("\n[1/9] Running Fig. 1: Static vs. Oracle (W=250, d in {3, 5})...")
    res = {"distances": [3, 5], "num_windows": num_windows, "W": W, "n_eval": n_eval, "seed": seed, "trajectories": {}, "metrics": {}}
    for d in (3, 5):
        engine = NonStationaryNoiseEngine(distance=d, regime="tls", p0=0.001, seed=seed)
        num_qubits = engine.num_qubits
        nom_c = build_per_qubit_surface_code(d, d, np.full(num_qubits, 0.001))
        static_m = pymatching.Matching.from_detector_error_model(nom_c.detector_error_model())

        p_means, p_maxs, s_lers, o_lers = [], [], [], []
        for _ in range(num_windows):
            p_vec = engine.step()
            p_means.append(float(np.mean(p_vec)))
            p_maxs.append(float(np.max(p_vec)))
            c_true = build_per_qubit_surface_code(d, d, p_vec)
            o_m = pymatching.Matching.from_detector_error_model(c_true.detector_error_model())
            dets, obs = c_true.compile_detector_sampler().sample(shots=n_eval, separate_observables=True)
            s_lers.append(eval_ler(static_m, dets, obs)[0])
            o_lers.append(eval_ler(o_m, dets, obs)[0])

        s_arr = np.array(s_lers)
        o_arr = np.array(o_lers)
        # Only compute peak ratio over active/non-zero oracle windows
        valid = o_arr > 0
        peak_ratio = float(np.max(s_arr[valid] / o_arr[valid])) if np.any(valid) else 1.0
        res["trajectories"][str(d)] = {"p_mean": p_means, "p_max": p_maxs, "static_ler": s_lers, "oracle_ler": o_lers}
        res["metrics"][str(d)] = {
            "mean_static_ler": float(np.mean(s_arr)),
            "mean_oracle_ler": float(np.mean(o_arr)),
            "peak_static_to_oracle_ratio": peak_ratio,
        }
        print(f"  d={d}: Static={np.mean(s_arr):.5f}, Oracle={np.mean(o_arr):.5f}, Peak Ratio={peak_ratio:.2f}x")
    (out_dir / "fig1_static_vs_oracle_clean.json").write_text(json.dumps(res, indent=2))
    return res


def run_spitz_breakdown(out_dir: Path, seeds=tuple(range(42, 47)), num_windows: int = 40, n_eval: int = 2500):
    print("\n[2/9] Running Fig. 2: Spitz Window Size Breakdown (d=3)...")
    d = 3
    W_list = [50, 100, 250, 500, 1000]
    num_qubits = len(get_surface_code_layout(d)[0])
    nom_c = build_per_qubit_surface_code(d, d, np.full(num_qubits, 0.001))
    static_m = pymatching.Matching.from_detector_error_model(nom_c.detector_error_model())
    updater = DynamicDEMUpdater(d, nom_c, p0=0.001, w_min=2.85)
    fe = SyndromeFeatureExtractor(updater.num_detectors, [(u, v) for u, v, _ in updater.raw_edges])

    out = {"W_values": W_list, "models": {}}
    for W in W_list:
        seed_vals = {m: [] for m in ("Static-MWPM", "Spitz-Corr-MWPM", "EMA-Heuristic-MWPM", "RL-MWPM", "Oracle-MWPM")}
        for seed in seeds:
            engine = NonStationaryNoiseEngine(distance=d, regime="tls", p0=0.001, seed=seed)
            spitz = SpitzCorrMWPM(nom_c)
            ema = EMAHeuristicMWPM(nom_c, nominal_p=0.001)
            bandit = LinUCBBanditAgent(fe.feature_dim, num_qubits, alpha=0.35, ridge_lambda=10.0)
            updater.reset()
            fe.reset()
            w_vals = {m: [] for m in seed_vals}
            for _ in range(num_windows):
                p_vec = engine.step()
                c_true = build_per_qubit_surface_code(d, d, p_vec)
                o_m = pymatching.Matching.from_detector_error_model(c_true.detector_error_model())
                smp = c_true.compile_detector_sampler()
                dets_tel, _ = smp.sample(shots=W, separate_observables=True)
                dets_ev, obs_ev = smp.sample(shots=n_eval, separate_observables=True)

                w_vals["Static-MWPM"].append(eval_ler(static_m, dets_ev, obs_ev)[0])
                w_vals["Oracle-MWPM"].append(eval_ler(o_m, dets_ev, obs_ev)[0])
                w_vals["Spitz-Corr-MWPM"].append(eval_ler(spitz.reweight(dets_tel), dets_ev, obs_ev)[0])
                w_vals["EMA-Heuristic-MWPM"].append(eval_ler(ema.reweight(dets_tel), dets_ev, obs_ev)[0])

                ctx = fe.extract(dets_tel)
                act = bandit.predict(ctx)
                m_rl, rew, _ = updater.step_window(dets_tel, act)
                w_vals["RL-MWPM"].append(eval_ler(m_rl, dets_ev, obs_ev)[0])
                _, a_est, _ = updater.deconvolve_defect_probabilities(np.mean(dets_tel, axis=0), advance_filter=False)
                amask = (a_est > updater.alpha_threshold) & (updater.data_mask > 0.5)
                bandit.update(ctx, act, rew, active_mask=amask)

            for m in seed_vals:
                seed_vals[m].append(float(np.mean(w_vals[m])))
        out["models"][str(W)] = {
            m: {
                "mean_ler": float(np.mean(v)),
                "std_ler": float(np.std(v, ddof=1)),
                "sem_ler": float(np.std(v, ddof=1) / np.sqrt(len(seeds))),
            }
            for m, v in seed_vals.items()
        }
        print(f"  W={W:4d}: Static={out['models'][str(W)]['Static-MWPM']['mean_ler']:.5f} | Spitz={out['models'][str(W)]['Spitz-Corr-MWPM']['mean_ler']:.5f} | RL={out['models'][str(W)]['RL-MWPM']['mean_ler']:.5f}")
    (out_dir / "spitz_breakdown_clean.json").write_text(json.dumps(out, indent=2))
    return out


def run_master_and_ablations(out_dir: Path, seeds=tuple(range(42, 52))):
    print(f"\n[3/9] Running Master Benchmark & 5-Stage Ablation (N={len(seeds)} seeds across d in {{3,5,7}})...")
    records = []
    ablation_records = []
    latency_records = {}

    for d in (3, 5, 7):
        n_win = 40 if d <= 5 else 25
        n_eval = 2500 if d <= 5 else 5000
        W = 250
        qubits, _, _, _ = get_surface_code_layout(d)
        num_qubits = len(qubits)
        nom_c = build_per_qubit_surface_code(d, d, np.full(num_qubits, 0.001))
        static_m = pymatching.Matching.from_detector_error_model(nom_c.detector_error_model())
        updater = DynamicDEMUpdater(d, nom_c, p0=0.001, w_min=2.85)
        fe = SyndromeFeatureExtractor(updater.num_detectors, [(u, v) for u, v, _ in updater.raw_edges])
        pi_bin = (updater.projection_matrix > 0.015).astype(np.float64)

        models = [
            "Static-MWPM",
            "recMWPM",
            "DGR (Wang et al., 2024)",
            "Spitz-Corr-MWPM",
            "EMA-Heuristic-MWPM",
            "Pure-RL-Shot (MLP)",
            "RL-MWPM (Proxy Reward, Ours)",
            "RL-MWPM (Sparse Binary-LER)",
            "Oracle-MWPM",
        ]
        abl_names = [
            "1. Static-MWPM (Baseline)",
            "2. CUSUM-EMA + Binary Pi (No NNLS)",
            "3. NNLS + Binary Pi + CUSUM-EMA",
            "4. NNLS + Pi_cont + Bayesian Prior (No RL)",
            "DGR (Wang et al., 2024)",
            "5. RL-MWPM (Proxy Reward, Ours)",
            "6. RL-MWPM (Sparse Binary-LER)",
            "Oracle-MWPM",
        ]

        seed_lers = {m: [] for m in models}
        seed_in_us = {m: [] for m in models}
        seed_out_ms = {m: [] for m in models}
        seed_abl = {a: [] for a in abl_names} if d in (3, 5) else None

        b_proxy = LinUCBBanditAgent(fe.feature_dim, num_qubits, alpha=0.35, ridge_lambda=10.0)
        b_sup = LinUCBBanditAgent(fe.feature_dim, num_qubits, alpha=0.35, ridge_lambda=10.0)

        for seed in seeds:
            engine = NonStationaryNoiseEngine(distance=d, regime="tls", p0=0.001, seed=seed)
            dgr = DGRReweightMWPM(nom_c, alpha=0.20)
            rec = RecMWPMDecoder(base_matcher=static_m)
            spitz = SpitzCorrMWPM(nom_c)
            ema = EMAHeuristicMWPM(nom_c, nominal_p=0.001)
            mlp = PureRLShotDecoder(updater.num_detectors, seed=seed) if d <= 5 else None
            b_proxy.reset()
            b_sup.reset()
            updater.reset()
            fe.reset()

            w_lers = {m: [] for m in models}
            w_in = {m: [] for m in models}
            w_out = {m: [] for m in models}
            w_abl = {a: [] for a in abl_names} if d in (3, 5) else None

            for w_idx in range(n_win):
                p_vec = engine.step()
                c_true = build_per_qubit_surface_code(d, d, p_vec)
                o_m = pymatching.Matching.from_detector_error_model(c_true.detector_error_model())
                smp = c_true.compile_detector_sampler()
                dets_tel, obs_tel = smp.sample(shots=W, separate_observables=True)
                dets_ev, obs_ev = smp.sample(shots=n_eval, separate_observables=True)
                r_inst = np.mean(dets_tel, axis=0)

                l_s, t_s = eval_ler(static_m, dets_ev, obs_ev)
                l_o, t_o = eval_ler(o_m, dets_ev, obs_ev)
                w_lers["Static-MWPM"].append(l_s); w_in["Static-MWPM"].append(t_s)
                w_lers["Oracle-MWPM"].append(l_o); w_in["Oracle-MWPM"].append(t_o)

                # recMWPM (subsample 400 shots at d>=5 for runtime, measure pure C++ match latency)
                n_rec = n_eval if d <= 3 else 400
                p_rec = rec.decode_batch(dets_ev[:n_rec])
                t_rec = float(getattr(rec, "last_pure_match_us", 0.0))
                l_rec = float(np.mean(np.any(p_rec != obs_ev[:n_rec], axis=1)))
                w_lers["recMWPM"].append(l_rec); w_in["recMWPM"].append(t_rec)

                # DGR
                t0 = time.perf_counter()
                m_dgr = dgr.reweight(dets_tel)
                w_out["DGR (Wang et al., 2024)"].append((time.perf_counter() - t0) * 1e3)
                l_dgr, t_dgr = eval_ler(m_dgr, dets_ev, obs_ev)
                w_lers["DGR (Wang et al., 2024)"].append(l_dgr); w_in["DGR (Wang et al., 2024)"].append(t_dgr)

                # Spitz & EMA
                t0 = time.perf_counter()
                m_sp = spitz.reweight(dets_tel)
                w_out["Spitz-Corr-MWPM"].append((time.perf_counter() - t0) * 1e3)
                l_sp, t_sp = eval_ler(m_sp, dets_ev, obs_ev)
                w_lers["Spitz-Corr-MWPM"].append(l_sp); w_in["Spitz-Corr-MWPM"].append(t_sp)

                t0 = time.perf_counter()
                m_em = ema.reweight(dets_tel)
                w_out["EMA-Heuristic-MWPM"].append((time.perf_counter() - t0) * 1e3)
                l_em, t_em = eval_ler(m_em, dets_ev, obs_ev)
                w_lers["EMA-Heuristic-MWPM"].append(l_em); w_in["EMA-Heuristic-MWPM"].append(t_em)

                # Pure-RL-Shot MLP
                if mlp is not None:
                    mlp.train_step(dets_tel, obs_tel, epochs=3)
                    t0 = time.perf_counter()
                    p_mlp = mlp.decode_batch(dets_ev)
                    t_mlp = (time.perf_counter() - t0) / len(dets_ev) * 1e6
                    l_mlp = float(np.mean(np.any(p_mlp != obs_ev, axis=1)))
                else:
                    l_mlp, t_mlp = float("nan"), float("nan")
                w_lers["Pure-RL-Shot (MLP)"].append(l_mlp); w_in["Pure-RL-Shot (MLP)"].append(t_mlp)

                # RL-MWPM (Proxy Reward, Ours)
                t0 = time.perf_counter()
                ctx = fe.extract(dets_tel)
                act_p = b_proxy.predict(ctx, deterministic=False)
                m_rl, rew_p, st_p = updater.step_window(dets_tel, act_p)
                w_out["RL-MWPM (Proxy Reward, Ours)"].append((time.perf_counter() - t0) * 1e3)
                l_rl, t_rl = eval_ler(m_rl, dets_ev, obs_ev)
                w_lers["RL-MWPM (Proxy Reward, Ours)"].append(l_rl); w_in["RL-MWPM (Proxy Reward, Ours)"].append(t_rl)
                _, a_est_p, _ = updater.deconvolve_defect_probabilities(r_inst, advance_filter=False)
                amask_p = (a_est_p > updater.alpha_threshold) & (updater.data_mask > 0.5)
                if st_p == "updated":
                    b_proxy.update(ctx, act_p, rew_p, active_mask=amask_p)

                # RL-MWPM (Sparse Binary-LER)
                t0 = time.perf_counter()
                act_s = b_sup.predict(ctx, deterministic=False)
                m_sup = updater.update_graph(act_s, detector_firing_rates=r_inst, advance_filter=False, syndromes=dets_tel)
                w_out["RL-MWPM (Sparse Binary-LER)"].append((time.perf_counter() - t0) * 1e3)
                l_sup, t_sup = eval_ler(m_sup, dets_ev, obs_ev)
                w_lers["RL-MWPM (Sparse Binary-LER)"].append(l_sup); w_in["RL-MWPM (Sparse Binary-LER)"].append(t_sup)
                if st_p == "updated":
                    b_sup.update(ctx, act_s, (l_s - l_sup) * 100.0, active_mask=amask_p)

                if d in (3, 5):
                    w_abl["1. Static-MWPM (Baseline)"].append(l_s)
                    w_abl["DGR (Wang et al., 2024)"].append(l_dgr)
                    w_abl["5. RL-MWPM (Proxy Reward, Ours)"].append(l_rl)
                    w_abl["6. RL-MWPM (Sparse Binary-LER)"].append(l_sup)
                    w_abl["Oracle-MWPM"].append(l_o)

                    # Config 2: CUSUM-EMA + Binary Pi (No NNLS)
                    r_ema2 = updater.ema_rates if updater.ema_initialized else r_inst
                    obs_diff = np.maximum(0.0, r_ema2 - updater.r0)
                    scores2 = (updater.sig_norm @ obs_diff) * updater.data_mask
                    gate2 = (scores2 > updater.score_threshold) & (updater.data_mask > 0.5)
                    dw2 = 3.6 * np.clip(pi_bin @ gate2.astype(np.float64), 0.0, 1.0)
                    up_w2 = np.clip(updater.nominal_weights - dw2, 2.85, 14.0)
                    m2 = pymatching.Matching()
                    for idx, (u, v, data) in enumerate(updater.raw_edges):
                        if v is None: m2.add_boundary_edge(u, weight=float(up_w2[idx]), fault_ids=data["fault_ids"])
                        else: m2.add_edge(u, v, weight=float(up_w2[idx]), fault_ids=data["fault_ids"])
                    w_abl["2. CUSUM-EMA + Binary Pi (No NNLS)"].append(eval_ler(m2, dets_ev, obs_ev)[0])

                    # Config 3: NNLS + Binary Pi + CUSUM-EMA
                    _, alpha3, _ = updater.deconvolve_defect_probabilities(r_inst, advance_filter=False)
                    gate3 = (alpha3 > updater.alpha_threshold) & (updater.data_mask > 0.5)
                    dw3 = 3.6 * np.clip(pi_bin @ gate3.astype(np.float64), 0.0, 1.0)
                    up_w3 = np.clip(updater.nominal_weights - dw3, 2.85, 14.0)
                    m3 = pymatching.Matching()
                    for idx, (u, v, data) in enumerate(updater.raw_edges):
                        if v is None: m3.add_boundary_edge(u, weight=float(up_w3[idx]), fault_ids=data["fault_ids"])
                        else: m3.add_edge(u, v, weight=float(up_w3[idx]), fault_ids=data["fault_ids"])
                    w_abl["3. NNLS + Binary Pi + CUSUM-EMA"].append(eval_ler(m3, dets_ev, obs_ev)[0])

                    # Config 4: NNLS + Pi_cont + Bayesian Prior (No RL)
                    m4 = updater.update_graph(np.zeros(num_qubits), detector_firing_rates=r_inst, advance_filter=False, syndromes=dets_tel)
                    w_abl["4. NNLS + Pi_cont + Bayesian Prior (No RL)"].append(eval_ler(m4, dets_ev, obs_ev)[0])

            for m in models:
                seed_lers[m].append(float(np.mean(w_lers[m])))
                seed_in_us[m].append(float(np.mean(w_in[m])))
                if w_out[m]:
                    seed_out_ms[m].append(float(np.mean(w_out[m])))
            if d in (3, 5):
                for a in abl_names:
                    seed_abl[a].append(float(np.mean(w_abl[a])))

        l_stat_m = float(np.mean(seed_lers["Static-MWPM"]))
        l_ora_m = float(np.mean(seed_lers["Oracle-MWPM"]))
        denom = max(1e-7, l_stat_m - l_ora_m)

        print(f"  --- d={d} Summary ---")
        for m in models:
            arr = np.array(seed_lers[m], dtype=np.float64)
            valid = arr[~np.isnan(arr)]
            mean_v = float(np.mean(valid)) if len(valid) else float("nan")
            std_v = float(np.std(valid, ddof=1)) if len(valid) > 1 else float("nan")
            sem_v = std_v / np.sqrt(len(valid)) if len(valid) > 1 else float("nan")
            eta = 0.0 if m == "Static-MWPM" else (100.0 if m == "Oracle-MWPM" else (0.0 if np.isnan(mean_v) else float((l_stat_m - mean_v) / denom * 100.0)))
            in_us = float(np.nanmean(seed_in_us[m]))
            out_ms = float(np.mean(seed_out_ms[m])) if seed_out_ms[m] else 0.0
            records.append({
                "distance": d,
                "model": m,
                "mean_ler": mean_v,
                "std_ler": std_v,
                "sem_ler": sem_v,
                "eta_adapt_percent": eta,
                "inner_shot_us": in_us,
                "inner_round_us": in_us / d,
                "outer_python_ms": out_ms,
                "seed_lers": [float(x) for x in arr],
            })
            print(f"    {m:<30s}: {mean_v:.5f} +/- {std_v:.5f} (SEM {sem_v:.5f}) | eta={eta:6.1f}% | {in_us/d:.3f} us/round | py_out={out_ms:.2f} ms")

        if d in (3, 5):
            for a in abl_names:
                arr = np.array(seed_abl[a], dtype=np.float64)
                mean_v = float(np.mean(arr))
                std_v = float(np.std(arr, ddof=1))
                sem_v = std_v / np.sqrt(len(arr))
                eta = 0.0 if "Static" in a else (100.0 if "Oracle" in a else float((l_stat_m - mean_v) / denom * 100.0))
                ablation_records.append({
                    "distance": d,
                    "configuration": a,
                    "mean_ler": mean_v,
                    "std_ler": std_v,
                    "sem_ler": sem_v,
                    "eta_adapt_percent": eta,
                })

        # Free large bandit arrays before microbenchmarking
        del b_proxy, b_sup
        import gc; gc.collect()

        # Exact Python outer-loop latency disaggregation
        dets_tmp = np.random.default_rng(42).binomial(1, 0.02, size=(250, updater.num_detectors)).astype(np.uint8)
        r_tmp = np.mean(dets_tmp, axis=0)
        b_tmp = LinUCBBanditAgent(fe.feature_dim, num_qubits, alpha=0.35, ridge_lambda=10.0)
        N_T = 100
        t0 = time.perf_counter()
        for _ in range(N_T): c_tmp = fe.extract(dets_tmp)
        t_fe = (time.perf_counter() - t0) / N_T * 1e3
        t0 = time.perf_counter()
        for _ in range(N_T): m_tmp, rw_tmp, _ = updater.step_window(dets_tmp, np.zeros(num_qubits))
        t_upd = (time.perf_counter() - t0) / N_T * 1e3
        t0 = time.perf_counter()
        for _ in range(N_T):
            a_tmp = b_tmp.predict(c_tmp)
            b_tmp.update(c_tmp, a_tmp, rw_tmp)
        t_bnd = (time.perf_counter() - t0) / N_T * 1e3
        latency_records[str(d)] = {
            "num_detectors": updater.num_detectors,
            "num_edges": updater.num_edges,
            "feature_dim": fe.feature_dim,
            "t_fe_ms": t_fe,
            "t_updater_incl_py_rebuild_ms": t_upd,
            "t_bandit_ms": t_bnd,
            "total_python_outer_ms": t_fe + t_upd + t_bnd,
        }

    (out_dir / "master_benchmark_clean.json").write_text(json.dumps(records, indent=2))
    (out_dir / "ablation_clean.json").write_text(json.dumps(ablation_records, indent=2))
    (out_dir / "latency_disaggregation_clean.json").write_text(json.dumps(latency_records, indent=2))
    return records, ablation_records


def run_regime_c_crosstalk(out_dir: Path, seeds=tuple(range(42, 52)), num_windows: int = 40, W: int = 250, n_eval: int = 2500):
    print(f"\n[4/9] Running Regime C Correlated Crosstalk Ablation (d=5, N={len(seeds)} seeds)...")
    d = 5
    qubits, coords, data_q, _ = get_surface_code_layout(d)
    num_qubits = len(qubits)
    nom_c = build_per_qubit_surface_code(d, d, np.full(num_qubits, 0.001), p2q_vec=np.full(num_qubits, 0.002))
    static_m = pymatching.Matching.from_detector_error_model(nom_c.detector_error_model())
    updater = DynamicDEMUpdater(d, nom_c, p0=0.001, w_min=2.85)
    fe = SyndromeFeatureExtractor(updater.num_detectors, [(u, v) for u, v, _ in updater.raw_edges])
    rec = RecMWPMDecoder(base_matcher=static_m)

    adjacent_pairs = []
    for i, q1 in enumerate(data_q):
        for j, q2 in enumerate(data_q):
            if i < j and np.hypot(coords[q1][0] - coords[q2][0], coords[q1][1] - coords[q2][1]) <= 2.1:
                adjacent_pairs.append((updater.q2idx[q1], updater.q2idx[q2]))

    models = [
        "Static-MWPM",
        "Neg-Ctrl: Inverted (-Rt)",
        "Neg-Ctrl: Random",
        "Config 4 (Single Prior, No RL)",
        "Config 4b (Pairwise Prior, No RL)",
        "DGR (Wang et al., 2024)",
        "Config 5-Disc (Discretized K-arm)",
        "Config 5 (RL-MWPM Proxy, Ours)",
        "RL-MWPM + recMWPM Combo",
        "Oracle-MWPM",
    ]
    seed_lers = {m: [] for m in models}
    scatter_rt, scatter_dler = [], []

    for seed in seeds:
        engine = NonStationaryNoiseEngine(distance=d, regime="crosstalk", p0=0.001, seed=seed)
        dgr = DGRReweightMWPM(nom_c, alpha=0.20)
        b_cont = LinUCBBanditAgent(fe.feature_dim, num_qubits, alpha=0.35, ridge_lambda=10.0)
        b_disc = DiscretizedLinUCBAgent(fe.feature_dim, num_qubits, K=5, alpha=0.35)
        b_inv = LinUCBBanditAgent(fe.feature_dim, num_qubits, alpha=0.35, ridge_lambda=10.0)
        b_rnd = LinUCBBanditAgent(fe.feature_dim, num_qubits, alpha=0.35, ridge_lambda=10.0)
        rng_rnd = np.random.default_rng(seed + 999)
        updater.reset()
        fe.reset()

        win_lers = {m: [] for m in models}
        for _ in range(num_windows):
            p1q = engine.step()
            p2q = engine.get_p2q_vec()
            c_true = build_per_qubit_surface_code(d, d, p1q, p2q_vec=p2q)
            o_m = pymatching.Matching.from_detector_error_model(c_true.detector_error_model())
            smp = c_true.compile_detector_sampler()
            dets_tel, _ = smp.sample(shots=W, separate_observables=True)
            dets_ev, obs_ev = smp.sample(shots=n_eval, separate_observables=True)
            r_inst = np.mean(dets_tel, axis=0)
            ctx = fe.extract(dets_tel)

            l_s = eval_ler(static_m, dets_ev, obs_ev)[0]
            l_o = eval_ler(o_m, dets_ev, obs_ev)[0]
            win_lers["Static-MWPM"].append(l_s)
            win_lers["Oracle-MWPM"].append(l_o)

            m_dgr = dgr.reweight(dets_tel)
            win_lers["DGR (Wang et al., 2024)"].append(eval_ler(m_dgr, dets_ev, obs_ev)[0])

            # Config 4 (Single prior, no RL)
            m4 = updater.update_graph(np.zeros(num_qubits), detector_firing_rates=r_inst, advance_filter=False, syndromes=dets_tel)
            win_lers["Config 4 (Single Prior, No RL)"].append(eval_ler(m4, dets_ev, obs_ev)[0])

            # Config 4b (Pairwise prior, no RL)
            p_hat, alpha_est, _ = updater.deconvolve_defect_probabilities(r_inst, advance_filter=False)
            active_g = (alpha_est > updater.alpha_threshold) & (updater.data_mask > 0.5)
            w_nom_q = np.log((1.0 - 0.001) / 0.001)
            w_hat_q = np.log((1.0 - p_hat) / p_hat)
            b_del = np.maximum(0.0, w_nom_q - w_hat_q)
            q_sh = np.where(active_g, b_del, 0.0)
            pw_boost = np.zeros(num_qubits)
            for i1, i2 in adjacent_pairs:
                if active_g[i1] and active_g[i2]:
                    pu = np.clip(p_hat[i1] + p_hat[i2] - p_hat[i1] * p_hat[i2], 0.001, 0.08)
                    du = max(0.0, w_nom_q - np.log((1.0 - pu) / pu))
                    pw_boost[i1] = max(pw_boost[i1], du - b_del[i1])
                    pw_boost[i2] = max(pw_boost[i2], du - b_del[i2])
            tot_sh = q_sh + 0.5 * pw_boost
            max_sh = float(np.max(tot_sh)) if np.any(active_g) else 0.0
            e_sh = np.minimum(updater.projection_matrix @ tot_sh, max_sh)
            up_w = np.clip(updater.nominal_weights - e_sh, updater.w_min, updater.w_max)
            m4b = pymatching.Matching()
            for idx_e, (u, v, data) in enumerate(updater.raw_edges):
                if v is None: m4b.add_boundary_edge(u, weight=float(up_w[idx_e]), fault_ids=data["fault_ids"])
                else: m4b.add_edge(u, v, weight=float(up_w[idx_e]), fault_ids=data["fault_ids"])
            win_lers["Config 4b (Pairwise Prior, No RL)"].append(eval_ler(m4b, dets_ev, obs_ev)[0])

            # Config 5 (RL-MWPM Proxy)
            act_c = b_cont.predict(ctx, deterministic=False)
            m5, rew_c, status_c = updater.step_window(dets_tel, act_c)
            l5 = eval_ler(m5, dets_ev, obs_ev)[0]
            win_lers["Config 5 (RL-MWPM Proxy, Ours)"].append(l5)
            _, a_est_c, _ = updater.deconvolve_defect_probabilities(r_inst, advance_filter=False)
            amask_c = (a_est_c > updater.alpha_threshold) & (updater.data_mask > 0.5)
            b_cont.update(ctx, act_c, rew_c, active_mask=amask_c)
            if status_c == "updated" and rew_c > 0.0:
                scatter_rt.append(float(rew_c))
                scatter_dler.append(float(l_s - l5))

            # Real 2-pass RL-MWPM + recMWPM Combo (400 shots/window)
            p_combo = rec.decode_batch(dets_ev[:400], base_matcher=m5)
            l_combo = float(np.mean(np.any(p_combo != obs_ev[:400], axis=1)))
            win_lers["RL-MWPM + recMWPM Combo"].append(l_combo)

            # Discretized K-arm
            act_d = b_disc.predict(ctx)
            md = updater.update_graph(act_d, detector_firing_rates=r_inst, advance_filter=False, syndromes=dets_tel)
            win_lers["Config 5-Disc (Discretized K-arm)"].append(eval_ler(md, dets_ev, obs_ev)[0])
            b_disc.update(ctx, act_d, updater.compute_self_supervised_reward(r_inst, act_d))

            # Neg-Ctrl Inverted
            act_i = b_inv.predict(ctx, deterministic=False)
            mi = updater.update_graph(act_i, detector_firing_rates=r_inst, advance_filter=False, syndromes=dets_tel)
            win_lers["Neg-Ctrl: Inverted (-Rt)"].append(eval_ler(mi, dets_ev, obs_ev)[0])
            b_inv.update(ctx, act_i, -updater.compute_self_supervised_reward(r_inst, act_i))

            # Neg-Ctrl Random
            act_r = b_rnd.predict(ctx, deterministic=False)
            mr = updater.update_graph(act_r, detector_firing_rates=r_inst, advance_filter=False, syndromes=dets_tel)
            win_lers["Neg-Ctrl: Random"].append(eval_ler(mr, dets_ev, obs_ev)[0])
            b_rnd.update(ctx, act_r, float(rng_rnd.normal(0.0, 1.0)))

        for m in models:
            seed_lers[m].append(float(np.mean(win_lers[m])))

    l_stat = float(np.mean(seed_lers["Static-MWPM"]))
    l_ora = float(np.mean(seed_lers["Oracle-MWPM"]))
    denom = max(1e-7, l_stat - l_ora)

    summary = []
    for m in models:
        arr = np.array(seed_lers[m], dtype=np.float64)
        mean_v = float(np.mean(arr))
        std_v = float(np.std(arr, ddof=1))
        sem_v = std_v / np.sqrt(len(arr))
        eta = 0.0 if m == "Static-MWPM" else (100.0 if m == "Oracle-MWPM" else float((l_stat - mean_v) / denom * 100.0))
        summary.append({
            "model": m,
            "mean_ler": mean_v,
            "std_ler": std_v,
            "sem_ler": sem_v,
            "eta_adapt_percent": eta,
            "seed_lers": [float(x) for x in arr],
        })
        print(f"  {m:<34s}: {mean_v:.5f} +/- {std_v:.5f} (SEM {sem_v:.5f}) | eta={eta:5.1f}%")

    c4_arr = np.array(seed_lers["Config 4 (Single Prior, No RL)"])
    c4b_arr = np.array(seed_lers["Config 4b (Pairwise Prior, No RL)"])
    c5_arr = np.array(seed_lers["Config 5 (RL-MWPM Proxy, Ours)"])
    diffs = c4_arr - c5_arr
    t_stat, p_t = stats.ttest_rel(c4_arr, c5_arr)
    w_stat, p_w = stats.wilcoxon(c4_arr, c5_arr)

    # Block bootstrap 95% CI on recovery gap
    rng_boot = np.random.default_rng(123)
    gap_boots = []
    eta_c4_arr = (l_stat - c4_arr) / denom * 100.0
    eta_c5_arr = (l_stat - c5_arr) / denom * 100.0
    eta_diffs = eta_c5_arr - eta_c4_arr
    for _ in range(2000):
        idx = rng_boot.integers(0, len(eta_diffs), size=len(eta_diffs))
        gap_boots.append(float(np.mean(eta_diffs[idx])))
    ci_low, ci_high = float(np.percentile(gap_boots, 2.5)), float(np.percentile(gap_boots, 97.5))

    pr, pp = stats.pearsonr(scatter_rt, scatter_dler) if len(scatter_rt) > 5 else (0.0, 1.0)
    sr, sp = stats.spearmanr(scatter_rt, scatter_dler) if len(scatter_rt) > 5 else (0.0, 1.0)

    out = {
        "summary": summary,
        "paired_analysis_c4_vs_c5": {
            "mean_diff_ler": float(np.mean(diffs)),
            "sem_diff_ler": float(np.std(diffs, ddof=1) / np.sqrt(len(diffs))),
            "recovery_gap_vs_c4_pct": float(np.mean(eta_diffs)),
            "recovery_gap_vs_c4b_pct": float(np.mean((l_stat - c5_arr) / denom * 100.0 - (l_stat - c4b_arr) / denom * 100.0)),
            "t_statistic": float(t_stat),
            "p_value_ttest": float(p_t),
            "wilcoxon_statistic": float(w_stat),
            "p_value_wilcoxon": float(p_w),
            "bootstrap_ci_95_pct": [ci_low, ci_high],
        },
        "proxy_scatter": {
            "rewards": scatter_rt,
            "ler_reductions": scatter_dler,
            "pearson_r": float(pr),
            "pearson_p": float(pp),
            "spearman_rho": float(sr),
            "spearman_p": float(sp),
        },
    }
    print(f"  Paired t={t_stat:.2f} (p={p_t:.4f}), Wilcoxon W={w_stat:.1f} (p={p_w:.4f}), CI=[{ci_low:.1f}%, {ci_high:.1f}%]")
    print(f"  Active Proxy Scatter: Pearson r={pr:.3f} (p={pp:.2e}), Spearman rho={sr:.3f} (p={sp:.2e}), n={len(scatter_rt)}")
    (out_dir / "regime_c_clean.json").write_text(json.dumps(out, indent=2))
    return out


def run_per_regime_correlations(out_dir: Path, seeds=(42, 43, 44, 45), n_win: int = 30, W: int = 250, n_eval: int = 2500):
    print("\n[5/9] Running Per-Regime Proxy Reward Correlations...")
    d = 5
    num_qubits = len(get_surface_code_layout(d)[0])
    nom_c = build_per_qubit_surface_code(d, d, np.full(num_qubits, 0.001))
    static_m = pymatching.Matching.from_detector_error_model(nom_c.detector_error_model())
    updater = DynamicDEMUpdater(d, nom_c, p0=0.001, w_min=2.85)
    fe = SyndromeFeatureExtractor(updater.num_detectors, [(u, v) for u, v, _ in updater.raw_edges])

    out = {}
    for reg in ("thermal", "tls", "crosstalk"):
        rews, drops = [], []
        for seed in seeds:
            engine = NonStationaryNoiseEngine(distance=d, regime=reg, p0=0.001, seed=seed)
            bandit = LinUCBBanditAgent(fe.feature_dim, num_qubits, alpha=0.35, ridge_lambda=10.0)
            updater.reset()
            fe.reset()
            for _ in range(n_win):
                p1q = engine.step()
                p2q = engine.get_p2q_vec()
                c_true = build_per_qubit_surface_code(d, d, p1q, p2q_vec=p2q)
                smp = c_true.compile_detector_sampler()
                dets_tel, _ = smp.sample(shots=W, separate_observables=True)
                dets_ev, obs_ev = smp.sample(shots=n_eval, separate_observables=True)
                ctx = fe.extract(dets_tel)
                act = bandit.predict(ctx)
                m_rl, rew, _ = updater.step_window(dets_tel, act)
                l_s = eval_ler(static_m, dets_ev, obs_ev)[0]
                l_r = eval_ler(m_rl, dets_ev, obs_ev)[0]
                _, a_est, _ = updater.deconvolve_defect_probabilities(np.mean(dets_tel, axis=0), advance_filter=False)
                amask = (a_est > updater.alpha_threshold) & (updater.data_mask > 0.5)
                bandit.update(ctx, act, rew, active_mask=amask)
                rews.append(rew)
                drops.append(l_s - l_r)
        if np.std(rews) < 1e-9 or np.std(drops) < 1e-9:
            out[reg] = {"pearson_r": 0.0, "pearson_p": 1.0, "spearman_rho": 0.0, "spearman_p": 1.0, "n": len(rews), "note": "constant/below threshold"}
        else:
            pr, pp = stats.pearsonr(rews, drops)
            sr, sp = stats.spearmanr(rews, drops)
            out[reg] = {"pearson_r": float(pr), "pearson_p": float(pp), "spearman_rho": float(sr), "spearman_p": float(sp), "n": len(rews)}
        print(f"  Regime {reg:<10s}: r={out[reg]['pearson_r']:.3f} (p={out[reg]['pearson_p']:.2e}), rho={out[reg]['spearman_rho']:.3f} (p={out[reg]['spearman_p']:.2e})")
    (out_dir / "proxy_correlations_clean.json").write_text(json.dumps(out, indent=2))
    return out


def run_hyperparameter_sweeps(out_dir: Path, seeds=(42, 43, 44, 45, 46), n_win: int = 30, n_eval: int = 2000):
    print("\n[6/9] Running Hyperparameter Sensitivity Sweeps (d=5)...")
    d = 5
    num_qubits = len(get_surface_code_layout(d)[0])
    nom_c = build_per_qubit_surface_code(d, d, np.full(num_qubits, 0.001))

    def eval_config(W=250, z_thr=2.8, theta_alpha=0.14, c_exp=0.35):
        # Update class temporarily via updater attribute
        updater = DynamicDEMUpdater(d, nom_c, p0=0.001, w_min=2.85, alpha_threshold=theta_alpha)
        fe = SyndromeFeatureExtractor(updater.num_detectors, [(u, v) for u, v, _ in updater.raw_edges])
        s_lers = []
        for seed in seeds:
            engine = NonStationaryNoiseEngine(distance=d, regime="tls", p0=0.001, seed=seed)
            bandit = LinUCBBanditAgent(fe.feature_dim, num_qubits, alpha=c_exp, ridge_lambda=10.0)
            updater.reset()
            fe.reset()
            w_l = []
            for _ in range(n_win):
                p_vec = engine.step()
                c_true = build_per_qubit_surface_code(d, d, p_vec)
                smp = c_true.compile_detector_sampler()
                dets_tel, _ = smp.sample(shots=W, separate_observables=True)
                dets_ev, obs_ev = smp.sample(shots=n_eval, separate_observables=True)
                r_inst = np.mean(dets_tel, axis=0)
                # Variance-normalized change-point test with threshold z_thr
                if updater.ema_initialized:
                    sigma = np.sqrt(np.maximum(updater.ema_rates * (1.0 - updater.ema_rates), 1e-4) / max(W, 1))
                    zj = float(np.max(np.abs(r_inst - updater.ema_rates) / np.maximum(sigma, 0.006)))
                    max_i = float(np.max(r_inst - updater.r0))
                    max_e = float(np.max(updater.ema_rates - updater.r0))
                    if max_i < 0.012 and max_e > 0.020:
                        updater.ema_rates = 0.85 * r_inst + 0.15 * updater.r0
                    elif zj > z_thr:
                        updater.ema_rates = 0.80 * r_inst + 0.20 * updater.ema_rates
                    else:
                        updater.ema_rates = 0.30 * r_inst + 0.70 * updater.ema_rates
                else:
                    updater.ema_rates = r_inst.copy()
                    updater.ema_initialized = True
                ctx = fe.extract(dets_tel)
                act = bandit.predict(ctx)
                m_rl = updater.update_graph(act, detector_firing_rates=r_inst, advance_filter=False, syndromes=dets_tel)
                w_l.append(eval_ler(m_rl, dets_ev, obs_ev)[0])
                rew = updater.compute_self_supervised_reward(r_inst, act)
                _, a_est, _ = updater.deconvolve_defect_probabilities(r_inst, advance_filter=False)
                amask = (a_est > updater.alpha_threshold) & (updater.data_mask > 0.5)
                bandit.update(ctx, act, rew, active_mask=amask)
            s_lers.append(float(np.mean(w_l)))
        arr = np.array(s_lers)
        return {"mean_ler": float(np.mean(arr)), "sem_ler": float(np.std(arr, ddof=1) / np.sqrt(len(arr)))}

    sweeps = {
        "W": {str(v): eval_config(W=v) for v in (50, 100, 250, 500, 1000)},
        "z_jump": {str(v): eval_config(z_thr=v) for v in (1.5, 2.0, 2.8, 3.5, 4.5, 6.0)},
        "theta_alpha": {str(v): eval_config(theta_alpha=v) for v in (0.05, 0.10, 0.14, 0.18, 0.22, 0.26, 0.30)},
        "c": {str(v): eval_config(c_exp=v) for v in (0.1, 0.2, 0.35, 0.5, 0.8, 1.2, 2.0)},
    }
    (out_dir / "hyperparameter_sweeps_clean.json").write_text(json.dumps(sweeps, indent=2))
    print("  Saved hyperparameter sweeps.")
    return sweeps


def run_drift_replay(out_dir: Path, seed: int = 101, num_windows: int = 40, W: int = 250, n_eval: int = 2500):
    print("\n[7/9] Running Fig. 7: Transmon Noise Drift Replay (d=5, OU + TLS)...")
    d = 5
    engine = NonStationaryNoiseEngine(distance=d, regime="all", p0=0.001, p_max=0.045, seed=seed)
    num_qubits = engine.num_qubits
    nom_c = build_per_qubit_surface_code(d, d, np.full(num_qubits, 0.001))
    static_m = pymatching.Matching.from_detector_error_model(nom_c.detector_error_model())
    updater = DynamicDEMUpdater(d, nom_c, p0=0.001, w_min=2.85)
    fe = SyndromeFeatureExtractor(updater.num_detectors, [(u, v) for u, v, _ in updater.raw_edges])
    bandit = LinUCBBanditAgent(fe.feature_dim, num_qubits, alpha=0.35, ridge_lambda=10.0)

    p_maxs, s_lers, r_lers, o_lers = [], [], [], []
    for _ in range(num_windows):
        p_vec = engine.step()
        p_maxs.append(float(np.max(p_vec)))
        c_true = build_per_qubit_surface_code(d, d, p_vec)
        o_m = pymatching.Matching.from_detector_error_model(c_true.detector_error_model())
        smp = c_true.compile_detector_sampler()
        dets_tel, _ = smp.sample(shots=W, separate_observables=True)
        dets_ev, obs_ev = smp.sample(shots=n_eval, separate_observables=True)

        s_lers.append(eval_ler(static_m, dets_ev, obs_ev)[0])
        o_lers.append(eval_ler(o_m, dets_ev, obs_ev)[0])
        ctx = fe.extract(dets_tel)
        act = bandit.predict(ctx)
        m_rl, rew, _ = updater.step_window(dets_tel, act)
        r_lers.append(eval_ler(m_rl, dets_ev, obs_ev)[0])
        _, a_est, _ = updater.deconvolve_defect_probabilities(np.mean(dets_tel, axis=0), advance_filter=False)
        amask = (a_est > updater.alpha_threshold) & (updater.data_mask > 0.5)
        bandit.update(ctx, act, rew, active_mask=amask)

    ms, mr, mo = float(np.mean(s_lers)), float(np.mean(r_lers)), float(np.mean(o_lers))
    eta = (ms - mr) / max(ms - mo, 1e-7) * 100.0
    out = {
        "p_max": p_maxs,
        "static_ler": s_lers,
        "rl_ler": r_lers,
        "oracle_ler": o_lers,
        "mean_static_ler": ms,
        "mean_rl_ler": mr,
        "mean_oracle_ler": mo,
        "eta_adapt_percent": eta,
    }
    print(f"  Static={ms:.5f}, RL={mr:.5f}, Oracle={mo:.5f} | Recovery={eta:.1f}%")
    (out_dir / "drift_replay_clean.json").write_text(json.dumps(out, indent=2))
    return out


def run_ancilla_drift_experiment(out_dir: Path, seeds=(42, 43, 44, 45, 46), num_windows: int = 30, W: int = 250, n_eval: int = 2500):
    print("\n[8/9] Running Targeted Ancilla Measurement Drift Experiment (d=5, p_m: 0.005 -> 0.040)...")
    d = 5
    qubits, _, data_q, anc_q = get_surface_code_layout(d)
    num_qubits = len(qubits)
    q2idx = {q: i for i, q in enumerate(qubits)}
    nom_p = np.full(num_qubits, 0.001)
    for aq in anc_q:
        nom_p[q2idx[aq]] = 0.005
    nom_c = build_per_qubit_surface_code(d, d, nom_p)
    static_m = pymatching.Matching.from_detector_error_model(nom_c.detector_error_model())
    updater = DynamicDEMUpdater(d, nom_c, p0=0.001, w_min=2.85)
    fe = SyndromeFeatureExtractor(updater.num_detectors, [(u, v) for u, v, _ in updater.raw_edges])

    s_list, r_list, o_list, max_data_alpha = [], [], [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        bandit = LinUCBBanditAgent(fe.feature_dim, num_qubits, alpha=0.35, ridge_lambda=10.0)
        updater.reset()
        fe.reset()
        ws, wr, wo = [], [], []
        for w in range(num_windows):
            p_vec = nom_p.copy()
            # Ancilla cluster readout jump to 0.040 for windows 5..25
            if 5 <= w < 25:
                for aq in anc_q[:6]:
                    p_vec[q2idx[aq]] = 0.040
            c_true = build_per_qubit_surface_code(d, d, p_vec)
            o_m = pymatching.Matching.from_detector_error_model(c_true.detector_error_model())
            smp = c_true.compile_detector_sampler()
            dets_tel, _ = smp.sample(shots=W, separate_observables=True)
            dets_ev, obs_ev = smp.sample(shots=n_eval, separate_observables=True)
            r_inst = np.mean(dets_tel, axis=0)

            ws.append(eval_ler(static_m, dets_ev, obs_ev)[0])
            wo.append(eval_ler(o_m, dets_ev, obs_ev)[0])
            ctx = fe.extract(dets_tel)
            act = bandit.predict(ctx)
            m_rl, rew, _ = updater.step_window(dets_tel, act)
            wr.append(eval_ler(m_rl, dets_ev, obs_ev)[0])
            _, alpha_est, _ = updater.deconvolve_defect_probabilities(r_inst, advance_filter=False)
            amask = (alpha_est > updater.alpha_threshold) & (updater.data_mask > 0.5)
            bandit.update(ctx, act, rew, active_mask=amask)
            max_data_alpha.append(float(np.max(alpha_est[updater.data_mask > 0.5])))
        s_list.append(float(np.mean(ws)))
        r_list.append(float(np.mean(wr)))
        o_list.append(float(np.mean(wo)))

    ms, mr, mo = float(np.mean(s_list)), float(np.mean(r_list)), float(np.mean(o_list))
    eta = (ms - mr) / max(ms - mo, 1e-7) * 100.0
    out = {
        "mean_static_ler": ms,
        "mean_rl_ler": mr,
        "mean_oracle_ler": mo,
        "eta_adapt_percent": eta,
        "median_max_data_alpha": float(np.median(max_data_alpha)),
    }
    print(f"  Ancilla Drift: Static={ms:.5f}, RL={mr:.5f}, Oracle={mo:.5f} | Recovery={eta:.1f}% | Median max data alpha={out['median_max_data_alpha']:.4f}")
    (out_dir / "ancilla_drift_clean.json").write_text(json.dumps(out, indent=2))
    return out


def run_multifault_and_coherence(out_dir: Path):
    print("\n[9/9] Running Multi-Fault Nonlinearity & Exact Coherence Analysis...")
    mu_by_d = {}
    for d in (3, 5, 7):
        q = get_surface_code_layout(d)[0]
        c = build_per_qubit_surface_code(d, d, np.full(len(q), 0.001))
        u = DynamicDEMUpdater(d, c, p0=0.001)
        mu_by_d[str(d)] = u.mutual_coherence

    d = 5
    qubits, coords, data_qubits, _ = get_surface_code_layout(d)
    num_qubits = len(qubits)
    p0, p_cal = 0.001, 0.040
    nom_c = build_per_qubit_surface_code(d, d, np.full(num_qubits, p0))
    updater = DynamicDEMUpdater(d, nom_c, p0=p0, p_cal=p_cal)
    raw_edges = updater.raw_edges
    nom_w = updater.nominal_weights
    Pi = updater.projection_matrix
    delta_w_bayes = np.log((1.0 - p0) / p0) - np.log((1.0 - p_cal) / p_cal)

    # Single-defect continuous MAE across p in [0.005, 0.010, 0.020, 0.030, 0.040, 0.050]
    single_maes = []
    for q in data_qubits[:5]:
        for p_test in (0.005, 0.010, 0.020, 0.030, 0.040, 0.050):
            p_vec = np.full(num_qubits, p0)
            p_vec[updater.q2idx[q]] = p_test
            m_true = pymatching.Matching.from_detector_error_model(
                build_per_qubit_surface_code(d, d, p_vec).detector_error_model()
            )
            true_w = np.array([
                m_true.get_boundary_edge_data(u)["weight"] if v is None and m_true.has_boundary_edge(u)
                else (m_true.get_edge_data(u, v)["weight"] if v is not None and m_true.has_edge(u, v) else data["weight"])
                for u, v, data in raw_edges
            ])
            dw_q = np.log((1.0 - p0) / p0) - np.log((1.0 - p_test) / p_test)
            dv = np.zeros(num_qubits); dv[updater.q2idx[q]] = dw_q
            pred_w = np.clip(nom_w - Pi @ dv, updater.w_min, updater.w_max)
            single_maes.append(float(np.mean(np.abs(true_w - pred_w))))

    # Adjacent pairs
    data_pairs = []
    for i, q1 in enumerate(data_qubits):
        for j, q2 in enumerate(data_qubits):
            if i < j and np.hypot(coords[q1][0] - coords[q2][0], coords[q1][1] - coords[q2][1]) <= 2.1:
                data_pairs.append((q1, q2))

    pair_maes, pair_under = [], []
    for q1, q2 in data_pairs:
        p_vec = np.full(num_qubits, p0)
        p_vec[updater.q2idx[q1]] = p_cal
        p_vec[updater.q2idx[q2]] = p_cal
        m_true = pymatching.Matching.from_detector_error_model(
            build_per_qubit_surface_code(d, d, p_vec).detector_error_model()
        )
        true_w = np.array([
            m_true.get_boundary_edge_data(u)["weight"] if v is None and m_true.has_boundary_edge(u)
            else (m_true.get_edge_data(u, v)["weight"] if v is not None and m_true.has_edge(u, v) else data["weight"])
            for u, v, data in raw_edges
        ])
        dv = np.zeros(num_qubits)
        dv[updater.q2idx[q1]] = delta_w_bayes
        dv[updater.q2idx[q2]] = delta_w_bayes
        pred_w = np.clip(nom_w - np.minimum(Pi @ dv, delta_w_bayes), updater.w_min, updater.w_max)
        pair_maes.append(float(np.mean(np.abs(true_w - pred_w))))
        pair_under.append(float(np.max(np.maximum(0.0, pred_w - true_w))))

    out = {
        "mutual_coherence_by_distance": mu_by_d,
        "single_defect_continuous_mae": float(np.mean(single_maes)),
        "pair_mae_capped": float(np.mean(pair_maes)),
        "pair_max_undercorrection": float(np.max(pair_under)),
        "rl_max_compensation_units": float(0.45 * delta_w_bayes),
        "coverage_ratio": float((0.45 * delta_w_bayes) / max(np.max(pair_under), 1e-6)),
    }
    print(f"  Coherence mu={mu_by_d} | Single MAE={out['single_defect_continuous_mae']:.4f} | Pair max under={out['pair_max_undercorrection']:.4f} | RL comp={out['rl_max_compensation_units']:.4f}")
    (out_dir / "multifault_clean.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    out_dir = ROOT_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    run_fig1_static_vs_oracle(out_dir)
    run_spitz_breakdown(out_dir)
    run_master_and_ablations(out_dir)
    run_regime_c_crosstalk(out_dir)
    run_per_regime_correlations(out_dir)
    run_hyperparameter_sweeps(out_dir)
    run_drift_replay(out_dir)
    run_ancilla_drift_experiment(out_dir)
    run_multifault_and_coherence(out_dir)

    print(f"\n[ALL 9 BENCHMARKS COMPLETE in {time.perf_counter() - t_start:.1f}s]")


if __name__ == "__main__":
    main()
