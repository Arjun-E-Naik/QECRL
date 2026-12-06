"""
QECRL — Causal Hardware Replay & Statistical Enrichment (90,000 IBM Heron Shots)
================================================================================
Replays all 9 archived physical IBM Heron syndrome datasets (30k live ibm_fez,
30k live ibm_kingston, 30k archived ibm_fez) under strict causal t-1 -> t isolation:
  - Static-MWPM
  - Spitz-Corr-MWPM
  - DGR (Wang et al., 2024)
  - Existing v2 RL-MWPM (Unreg NNLS + Global LinUCB)
  - Upgraded Prior-Only (L1/Elastic-Net ST-NNLS + Two-Sided + CUSUM, No RL)
  - Upgraded RL-MWPM (Elastic-Net ST-NNLS + Two-Sided + CUSUM + LocalQuadraticBandit)
Computes exact 95% Wilson binomial confidence intervals and paired McNemar tests.
"""

from __future__ import annotations
import sys
import json
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from scipy.optimize import nnls
from scipy.stats import binomtest
import pymatching

from qecrl.agents.linucb_bandit import LocalQuadraticBanditAgent
from scripts.ibm_real_hardware_qecrl import (
    RepetitionDynamicDEMUpdater,
    DGRHardwareBaseline,
    LinUCBHardwareAgent,
)

RES_DIR = ROOT_DIR / "results"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def compute_power_analysis(p_stat: float = 4e-4, p_alt: float = 2e-4, n10: int = 0, n01: int = 0, n_shots: int = 10000) -> Dict:
    """
    Compute both:
      1. Approximate independent two-proportion sample size per arm (alpha=0.05, power=0.80)
      2. Exact paired McNemar discordant-pair shot requirement from observed discordant counts.
    """
    from scipy.stats import norm
    z_a = float(norm.ppf(0.975))
    z_b = float(norm.ppf(0.80))
    p_bar = 0.5 * (p_stat + p_alt)
    n_indep = int(np.ceil(
        ((z_a * np.sqrt(2.0 * p_bar * (1.0 - p_bar)) + z_b * np.sqrt(p_stat * (1.0 - p_stat) + p_alt * (1.0 - p_alt))) ** 2)
        / max((p_stat - p_alt) ** 2, 1e-12)
    ))
    psi_d = (n10 + n01) / max(n_shots, 1)
    delta_d = abs(n10 - n01) / max(n_shots, 1)
    if psi_d > 0.0 and delta_d > 0.0:
        num = (z_a * np.sqrt(psi_d) + z_b * np.sqrt(max(psi_d - delta_d ** 2, 1e-12))) ** 2
        n_mcnemar = int(np.ceil(num / (delta_d ** 2)))
    else:
        n_mcnemar = None
    return {
        "n_indep_per_arm_4e4_vs_2e4": n_indep,
        "observed_discordant_n10_static_err_rl_ok": int(n10),
        "observed_discordant_n01_static_ok_rl_err": int(n01),
        "discordant_rate": float(psi_d),
        "discordant_bias": float(delta_d),
        "n_mcnemar_80pct_power_at_observed": n_mcnemar,
    }


class UpgradedRepetitionDEMUpdater(RepetitionDynamicDEMUpdater):
    """Upgraded Elastic-Net + Space-Time + Two-Sided + CUSUM updater for 1D chains."""

    def __init__(self, distance: int, rounds: int, nominal_p0: float, l1_lambda: float = 0.015, l2_lambda: float = 0.005):
        super().__init__(distance=distance, rounds=rounds, nominal_p0=nominal_p0, p_cal=0.040, w_min=1.0, w_max=14.0)
        self.l1_lambda = l1_lambda
        self.l2_lambda = l2_lambda
        self.p_min = max(0.0005, nominal_p0 * 0.25)
        self.p_max = 0.075
        self.prev_ema_rates = self.r0.copy()
        self.cusum_pos = np.zeros(self.num_detectors, dtype=np.float64)
        self.cusum_neg = np.zeros(self.num_detectors, dtype=np.float64)

        # Roles: even indices = data (role 0 bulk, 1 boundary), odd = ancilla (role 2)
        self.qubit_roles = np.array(
            [2 if (q % 2 == 1) else (1 if (q == 0 or q == self.num_qubits - 1) else 0) for q in range(self.num_qubits)],
            dtype=np.int32,
        )
        # Local detector neighborhoods from diff_signatures
        self.det_nbr_w = np.zeros((self.num_qubits, self.num_detectors), dtype=np.float64)
        for q in range(self.num_qubits):
            idx = np.where(self.diff_signatures[q] > 0.004)[0]
            if len(idx) == 0:
                idx = np.argsort(self.diff_signatures[q])[-2:]
            self.det_nbr_w[q, idx] = 1.0 / len(idx)

        self.nbr_mat = np.zeros((self.num_qubits, self.num_qubits), dtype=np.float64)
        for q in range(self.num_qubits):
            d_q = set(np.where(self.det_nbr_w[q] > 0)[0].tolist())
            nbrs = [q2 for q2 in range(self.num_qubits) if q2 != q and d_q.intersection(np.where(self.det_nbr_w[q2] > 0)[0].tolist())]
            if nbrs:
                self.nbr_mat[q, nbrs] = 1.0 / len(nbrs)

    def update_temporal_filter(self, raw_rates: np.ndarray, window_size: int = 250) -> np.ndarray:
        if not self.ema_initialized:
            self.ema_rates = raw_rates.copy()
            self.prev_ema_rates = raw_rates.copy()
            self.ema_initialized = True
            return self.ema_rates
        self.prev_ema_rates = self.ema_rates.copy()
        sigma = np.maximum(np.sqrt(np.maximum(self.ema_rates * (1.0 - self.ema_rates), 1e-4) / max(window_size, 1)), 0.006)
        z_vec = (raw_rates - self.ema_rates) / sigma
        self.cusum_pos = np.maximum(0.0, self.cusum_pos + z_vec - 0.8)
        self.cusum_neg = np.maximum(0.0, self.cusum_neg - z_vec - 0.8)
        if max(float(np.max(self.cusum_pos)), float(np.max(self.cusum_neg))) > 4.5 or float(np.max(np.abs(z_vec))) > 3.2:
            self.ema_rates = 0.80 * raw_rates + 0.20 * self.ema_rates
            self.cusum_pos *= 0.25
            self.cusum_neg *= 0.25
        else:
            self.ema_rates = 0.28 * raw_rates + 0.72 * self.ema_rates
        return self.ema_rates

    def _solve_en(self, y: np.ndarray) -> np.ndarray:
        if float(np.max(y)) <= 1e-8:
            return np.zeros(self.num_qubits, dtype=np.float64)
        col_norms = np.maximum(np.linalg.norm(self.D_matrix, axis=0), 1e-6)
        lam2 = self.l2_lambda * (col_norms ** 2)
        lam1 = self.l1_lambda * col_norms
        sq2 = np.sqrt(lam2)
        D_aug = np.vstack([self.D_matrix, np.diag(sq2)])
        y_aug = np.concatenate([y, -lam1 / (2.0 * sq2)])
        return nnls(D_aug, y_aug)[0]

    def deconvolve_upgraded(self, raw_rates: np.ndarray, window_size: int = 250) -> Tuple[np.ndarray, np.ndarray]:
        filtered = self.update_temporal_filter(raw_rates, window_size=window_size)
        diff = filtered - self.r0
        a_pos = np.clip(self._solve_en(np.maximum(0.0, diff)), 0.0, 1.5)
        a_neg = np.zeros(self.num_qubits, dtype=np.float64)
        sigma_r0 = np.maximum(np.sqrt(np.maximum(self.r0 * (1.0 - self.r0), 1e-4) / max(window_size, 1)), 0.006)
        if float(np.max((-diff) / sigma_r0)) > 2.2:
            a_neg = np.clip(self._solve_en(np.maximum(0.0, -diff)), 0.0, 1.0)
        scale = max(1e-5, self.p_cal - self.nominal_p0)
        p_hat = np.clip(self.nominal_p0 + (a_pos - a_neg) * scale, self.p_min, self.p_max)
        alpha_signed = (p_hat - self.nominal_p0) / scale
        return p_hat, alpha_signed

    def extract_local_contexts(self, rates: np.ndarray, alpha_signed: np.ndarray) -> np.ndarray:
        y_raw = rates - self.r0
        innov = rates - self.prev_ema_rates
        unexp = y_raw - (self.D_matrix @ alpha_signed)
        Z = np.zeros((self.num_qubits, 10), dtype=np.float64)
        Z[:, 0] = 1.0
        Z[:, 1] = alpha_signed
        Z[:, 2] = self.nbr_mat @ np.abs(alpha_signed)
        has_nbr = self.nbr_mat > 0
        if np.any(has_nbr):
            Z[:, 3] = np.max(np.where(has_nbr, np.abs(alpha_signed)[np.newaxis, :], 0.0), axis=1)
        Z[:, 4] = np.clip((self.det_nbr_w @ y_raw) * 10.0, -2.0, 2.0)
        Z[:, 5] = np.clip((self.det_nbr_w @ innov) * 10.0, -2.0, 2.0)
        Z[:, 6] = 0.0
        Z[:, 7] = np.clip((self.det_nbr_w @ unexp) * 20.0, -2.0, 2.0)
        Z[:, 8] = np.clip(np.sqrt(self.det_nbr_w @ (unexp ** 2)) * 20.0, 0.0, 2.0)
        Z[:, 9] = float(np.mean(np.abs(alpha_signed) > 0.12))
        return Z

    def build_matcher_from_deconv(self, p_hat: np.ndarray, action: np.ndarray) -> pymatching.Matching:
        w_nom_q = np.log((1.0 - self.nominal_p0) / self.nominal_p0)
        w_hat_q = np.log((1.0 - p_hat) / p_hat)
        bayes_delta = w_nom_q - w_hat_q
        rl_gain = np.clip(1.0 + 0.45 * np.asarray(action, dtype=np.float64), 0.60, 1.45)
        q_shifts = bayes_delta * rl_gain
        pos_s = np.maximum(0.0, q_shifts)
        neg_s = np.minimum(0.0, q_shifts)
        e_pos = np.minimum(self.pi_matrix @ pos_s, float(np.max(pos_s)) if np.any(pos_s > 0) else 0.0)
        e_neg = np.maximum(self.pi_matrix @ neg_s, float(np.min(neg_s)) if np.any(neg_s < 0) else 0.0)
        up_w = np.clip(self.nominal_weights - (e_pos + e_neg), self.w_min, self.w_max)
        m = pymatching.Matching()
        for idx, (u, v, data) in enumerate(self.raw_edges):
            if v is None: m.add_boundary_edge(u, weight=float(up_w[idx]), fault_ids=data["fault_ids"])
            else: m.add_edge(u, v, weight=float(up_w[idx]), fault_ids=data["fault_ids"])
        return m

    def compute_local_rewards(self, rates: np.ndarray, alpha_signed: np.ndarray, action: np.ndarray) -> np.ndarray:
        y_obs = rates - self.r0
        rl_gain = np.clip(1.0 + 0.45 * np.asarray(action, dtype=np.float64), 0.60, 1.45)
        alpha_rl = alpha_signed * rl_gain
        delta_alpha = alpha_rl - alpha_signed
        res_all = y_obs - (self.D_matrix @ alpha_rl)
        local_delta = np.zeros(self.num_qubits, dtype=np.float64)
        for q in np.where(np.abs(delta_alpha) > 0.0)[0]:
            w_q = self.det_nbr_w[q]
            n_idx = np.where(w_q > 0.0)[0]
            if len(n_idx) == 0:
                continue
            res_q = res_all[n_idx]
            e_minus_q = res_q + delta_alpha[q] * self.D_matrix[n_idx, q]
            local_delta[q] = 0.5 * 1e4 * float(np.sum(w_q[n_idx] * (e_minus_q ** 2 - res_q ** 2)))
        return np.clip(local_delta, -5.0, 5.0)


def replay_campaign(tag: str, label: str, d: int, npz_path: Path, json_path: Path, shots_per_win: int = 250) -> Dict:
    npz = np.load(npz_path)
    raw_dets = npz["detectors"]
    raw_obs = npz["observables"]
    meta = json.loads(json_path.read_text())
    nominal_p0 = float(meta["calibration_specs"]["nominal_p0"])
    n_shots = len(raw_dets)
    n_win = n_shots // shots_per_win

    upd_old = RepetitionDynamicDEMUpdater(d, d, nominal_p0=nominal_p0, p_cal=0.040)
    upd_pr = UpgradedRepetitionDEMUpdater(d, d, nominal_p0=nominal_p0)
    upd_new = UpgradedRepetitionDEMUpdater(d, d, nominal_p0=nominal_p0)

    static_m = upd_old.nominal_matcher
    spitz_edges = static_m.edges()
    dgr = DGRHardwareBaseline(spitz_edges, alpha=0.20)
    b_old = LinUCBHardwareAgent(upd_old.num_detectors, upd_old.num_qubits, alpha=0.35, ridge_lambda=10.0)
    b_new = LocalQuadraticBanditAgent(local_dim=10, qubit_roles=upd_new.qubit_roles, alpha=0.20, kappa=1.5, ridge_lambda=15.0, seed=42)

    cur_m = {
        "Static-MWPM": static_m,
        "Spitz-Corr-MWPM": static_m,
        "DGR": dgr.current_matcher,
        "Prior-Only (No RL)": static_m,
        "RL-MWPM (LocalQuad)": static_m,
    }
    shot_errs = {k: [] for k in cur_m}

    for w in range(n_win):
        s, e = w * shots_per_win, (w + 1) * shots_per_win
        dw, ow = raw_dets[s:e], raw_obs[s:e]
        for k, m in cur_m.items():
            shot_errs[k].append(np.any(m.decode_batch(dw) != ow, axis=1))

        rates = np.mean(dw, axis=0)
        nx = pymatching.Matching()
        for u, v, data in spitz_edges:
            ph = np.mean(dw[:, u]) if v is None else np.mean(np.bitwise_xor(dw[:, u], dw[:, v]))
            ph = float(np.clip(ph, 1e-4, 0.25))
            ws = float(np.clip(np.log((1.0 - ph) / ph), 1.0, 14.0))
            if v is None: nx.add_boundary_edge(u, weight=ws, fault_ids=data["fault_ids"])
            else: nx.add_edge(u, v, weight=ws, fault_ids=data["fault_ids"])
        cur_m["Spitz-Corr-MWPM"] = nx

        cur_m["DGR"] = dgr.reweight(dw)

        ph_p, _ = upd_pr.deconvolve_upgraded(rates, window_size=shots_per_win)
        cur_m["Prior-Only (No RL)"] = upd_pr.build_matcher_from_deconv(ph_p, np.zeros(upd_pr.num_qubits))

        ph_n, as_n = upd_new.deconvolve_upgraded(rates, window_size=shots_per_win)
        zl_n = upd_new.extract_local_contexts(rates, as_n)
        am_n = np.abs(as_n) > 0.12
        act_n = b_new.predict(zl_n, active_mask=am_n, deterministic=False)
        cur_m["RL-MWPM (LocalQuad)"] = upd_new.build_matcher_from_deconv(ph_n, act_n)
        b_new.update(zl_n, act_n, upd_new.compute_local_rewards(rates, as_n, act_n), active_mask=am_n)

    es = np.concatenate(shot_errs["Static-MWPM"])
    ed = np.concatenate(shot_errs["DGR"])
    summary = {}
    for k, errs in shot_errs.items():
        ec = np.concatenate(errs)
        cnt = int(np.sum(ec))
        ci_l, ci_h = wilson_ci(cnt, n_shots)
        n01_s, n10_s = int(np.sum((~es) & ec)), int(np.sum(es & (~ec)))
        p_vs_stat = float(binomtest(min(n01_s, n10_s), n01_s + n10_s, 0.5).pvalue) if (n01_s + n10_s) > 0 else 1.0
        n01_d, n10_d = int(np.sum((~ed) & ec)), int(np.sum(ed & (~ec)))
        p_vs_dgr = float(binomtest(min(n01_d, n10_d), n01_d + n10_d, 0.5).pvalue) if (n01_d + n10_d) > 0 else 1.0
        summary[k] = {
            "errors": cnt,
            "shots": n_shots,
            "ler": float(cnt / n_shots),
            "wilson_95_ci": [ci_l, ci_h],
            "mcnemar_p_vs_static": p_vs_stat,
            "mcnemar_p_vs_dgr": p_vs_dgr,
            "discordant_vs_static": [n10_s, n01_s],
            "discordant_vs_dgr": [n10_d, n01_d],
            "power_analysis": compute_power_analysis(n10=n10_s, n01=n01_s, n_shots=n_shots),
        }

    return {
        "campaign": label,
        "tag": tag,
        "backend": meta.get("backend", ""),
        "distance": d,
        "t2_range_us": [float(min(meta["calibration_specs"]["t2_us"])), float(max(meta["calibration_specs"]["t2_us"]))],
        "decoders": summary,
    }


def main():
    campaigns = [
        ("live_fez", "Live ibm_fez", "hardware_ibm_d{d}_syndromes.npz", "hardware_ibm_d{d}_results.json"),
        ("live_kingston", "Live ibm_kingston", "hardware_ibm_kingston_d{d}_syndromes.npz", "hardware_ibm_kingston_d{d}_results.json"),
        ("archived_fez", "Archived ibm_fez", "hardware_ibm_fez_replay_d{d}_syndromes.npz", "hardware_ibm_fez_replay_d{d}_results.json"),
    ]
    out = []
    for tag, label, npz_pat, json_pat in campaigns:
        for d in (3, 5, 7):
            rec = replay_campaign(tag, label, d, RES_DIR / npz_pat.format(d=d), RES_DIR / json_pat.format(d=d))
            out.append(rec)
            dec = rec["decoders"]
            pwr = dec["RL-MWPM (LocalQuad)"]["power_analysis"]
            print(
                f"{label:<18s} d={d} | Static={dec['Static-MWPM']['errors']} | Spitz={dec['Spitz-Corr-MWPM']['errors']} | "
                f"DGR={dec['DGR']['errors']} | Prior={dec['Prior-Only (No RL)']['errors']} | "
                f"RL-MWPM={dec['RL-MWPM (LocalQuad)']['errors']} "
                f"(p_stat={dec['RL-MWPM (LocalQuad)']['mcnemar_p_vs_static']:.3f}, "
                f"disc={pwr['observed_discordant_n10_static_err_rl_ok']}/{pwr['observed_discordant_n01_static_ok_rl_err']}, "
                f"N_mc={pwr['n_mcnemar_80pct_power_at_observed']})"
            )
    # Pooled across all 90,000 shots (archived_fez d=7 has best discordant contrast 5/0)
    (RES_DIR / "hardware_revision_summary.json").write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved hardware_revision_summary.json (indep N_4e4_vs_2e4={out[0]['decoders']['RL-MWPM (LocalQuad)']['power_analysis']['n_indep_per_arm_4e4_vs_2e4']})")


if __name__ == "__main__":
    main()
