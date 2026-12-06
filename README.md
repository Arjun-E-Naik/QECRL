# RL-MWPM: Adaptive Space-Time Surface Code Decoding

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![Manuscript](https://img.shields.io/badge/Paper-PDF-red.svg)](paper/manuscript.pdf)

Official implementation and strict-causal benchmark suite for **"Adaptive Space-Time Detector-Error-Model Reweighting for Non-Stationary Surface Code Decoding"** (IOP *Quantum Science and Technology* preprint, 2026).

---

## Overview

**RL-MWPM** decouples real-time surface-code decoding across two timescales without runtime logical labels:

1. **Inner Loop (`C++` PyMatching v2):** Executes amortized software-measured per-shot matching in **`0.133–0.228 µs/round`** across $d \in \{3,5,7\}$ and **`0.402 µs/round`** ($p_{95} \le 0.479\ \mu\mathrm{s}/\mathrm{round}$) at $d=9$, inside a $1.0\ \mu\mathrm{s}$ reference round budget (distinct from closed-loop 2D hardware round cycles).
2. **Outer Loop (Asynchronous Space-Time Controller):** Processes compact **$W = 250$-shot** telemetry windows via:
   - **Two-Sided CUSUM Change-Point Filter** ($k_c=0.8, h_c=4.5$);
   - **Regularized Parity-Linearized Space-Time Deconvolution** (small-ridge-stabilized $\ell_1$ / Elastic-Net NNLS via exact augmented least-squares reduction with $10^{-6}$ column-norm floor in a single `scipy.optimize.nnls` call over joint data + ancilla dictionary $\mathbf{D}_{\mathrm{ST}}$) with **two-sided signed deviation estimation**;
   - **Continuous Stim Sensitivity Projection** ($\mathbf{\Pi}_{\mathrm{cont}}$) and **separately bounded positive/negative weight updates**;
   - **Local-Receptive-Field Quadratic Bandit (`LocalQuad` and 2nd-order `LocalQuad-Cov`)** using a constant $d_{\mathrm{loc}}=10$ predominantly local feature vector across 3 structural role groups (`O(N_q d_loc^2) = O(d^2)` for the bandit step, while full outer estimation scales super-quadratically vs. `O(N_q d_ctx^2) = O(d^8)` unpooled global LinUCB, `0.0023 MiB` state, counterfactual leave-one-out linear rate surrogate, symmetric zero-mean Thompson exploration with $\alpha_{\mathrm{ucb}}=0.20, \lambda=15.0, \kappa=1.5, \gamma_d=0.98$, $\mathbf{A}_g^{(0)} = \lambda\mathbf{I}_{10}, \mathbf{b}_g^{(0)} = \mathbf{0}_{10}$).

---

## Key Verified Results (`N=30` Strict-Causal Seeds, Per-Distance Tuned Baselines)

- **Multi-Distance TLS (`results/master_benchmark_n30.json` & `results/master_d9_n20.json`):**
  - **$d=3$ (`N=30`):** `RL-MWPM` `0.01373` vs `Static-MWPM` `0.01642` (`p_Holm = 2.96e-5`), `Tuned DGR` `0.01607` (`p_raw = 0.0388`, `p_Holm = 0.1163`), `Prior-Only (No RL)` `0.01371` (`p_Holm = 0.788`), `Oracle-MWPM` `0.01130`.
  - **$d=5$ (`N=30`):** `RL-MWPM` `0.00271` vs `Static-MWPM` `0.00381` (`p_Holm = 1.86e-6`), `Tuned DGR` `0.00256` (`p_Holm = 0.1163`), `Prior-Only (No RL)` `0.00270` (`p_Holm = 0.203`), `Oracle-MWPM` `0.00211`.
  - **$d=7$ (`N=30`):** `RL-MWPM` `0.00040` vs `Static-MWPM` `0.00059` (`p_Holm = 2.23e-4`), `Tuned DGR` `0.00034` (`p_Holm = 0.1163`), `Prior-Only (No RL)` `0.00040` (`p_Holm = 0.619`), `Oracle-MWPM` `0.00025`.
  - **$d=9$ (`N=20`, 5M shots/decoder):** `Static-MWPM` `916/5M` (`0.000183`), `Tuned DGR` `592/5M` (`0.000118`), `Prior-Only (No RL)` `942/5M` (`0.000188`), `RL-MWPM` `943/5M` (`0.000189`), `Oracle-MWPM` `421/5M` (`0.000084`), identifying the $|V|/W$ scaling boundary at fixed $W=250$ (`55.6%` / `54.9%` empirical nominal false-reset rate); per-window detector-wise FWER-inspired extreme-value scaling (`results/d9_fwer_threshold_ablation.json`) reduces nominal null false resets to `5.5%` ($\alpha_{\mathrm{win}}=0.05$) and `2.3%` ($\alpha_{\mathrm{win}}=0.01$) and lowers median LER to `0.000102` (`938/5M` RL-MWPM, `932/5M` Prior-Only, med `0.000100`) while mean LER stays at `0.000186–0.000189` at fixed $W=250$.
- **Outer-Loop Scalability (`results/nnls_recovery_and_scalability.json` & `results/fair_timing_summary.json`):** Isolated active-window component microbenchmarks (Table 5): `0.63 ms` ($d=3$), `0.92 ms` ($d=5$), `2.72 ms` ($d=7$), `8.34 ms` ($d=9$, $p_{95} = 9.60\ \mathrm{ms}$), with $\le 0.20\ \mathrm{ms}$ bandit update and `0.0023 MiB` binary state (`4,299.95 MiB` global LinUCB at $d=9$). Full randomized-order controller means (Table 3, shared single-deconvolution pipeline): `RL-MWPM` `1.07 ms` ($d=3$), `1.59 ms` ($d=5$), `3.10 ms` ($d=7$), `9.59 ms` ($d=9$, $p_{95} = 10.91\ \mathrm{ms}$, exceeding a $10\ \mathrm{ms}$ reference window interval at $p_{95}$) vs `Prior-Only` (`0.72 / 1.07 / 2.15 / 7.40 ms`; latency-sensitive $d \le 7$ deployments can deploy `Prior-Only` standalone at equivalent LER).
- **Controlled Option B `LocalQuad-Cov` (`results/option_b_localquad_cov_n30.json`):** `LocalQuad-Cov` shows no statistically significant difference vs `Prior-Only (No RL)` or 1st-order `LocalQuad` across Regime C crosstalk (`0.00020` vs `0.00021`, `p_Holm = 0.249`), uncalibrated inhomogeneous $p_0(q)$ (`0.00312` vs `0.00311`, `p_Holm = 0.249`), and combined mismatch (`0.00026` vs `0.00026`, `p_Holm = 0.787`).
- **Ancilla-Readout Drift & Two-Sided Drift (`ancilla_drift_n15.json`, `two_sided_and_inhomogeneous_n20.json`):** Joint $\mathbf{D}_{\mathrm{ST}}$ lowers ancilla-drift LER from `0.00143` (`Spatial-Only`) to `0.00132` (`Prior-Only` and `RL-MWPM`, `p = 2.64e-4`), suppressing peak data-qubit leakage (`1.350 -> 0.469`); two-sided estimation reduces $\hat{p}_q$ RMSE (`0.00991 -> 0.00323`).
- **IBM Heron 1D Repetition-Code Causal Replay (`results/hardware_revision_summary.json`):** Causal streaming stability (not 2D surface-code validation) across 90,000 shots within 95% Wilson intervals (`p in [0.062, 1.000]` vs `Static-MWPM`), reporting exact `(n_10, n_01)` discordant pairs for both `Static-MWPM` vs. `RL-MWPM` (`(0,0)` / `(1,1)` up to `(5,0)`, $N_{\mathrm{McNemar}} = 15,696\text{--}78,487$ across the five nonzero-bias runs; $N_{\mathrm{indep}} = 117,697$ per arm) and `DGR` vs. `RL-MWPM` (`(0,0)` up to `(0,9)`, `p_DGR = 0.004` on archived `ibm_fez` `d=5`).

---

## Reproducing All Manuscript Tables & Figures

```bash
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .
python -m unittest discover -s tests -v

# Table 2, Table 5, Fig. 5 (Support recovery, Conic RSV, kappa bounds, scalability, staleness)
python scripts/benchmark_nnls_recovery.py

# Tables 3 & 6, Figs. 3, 4, 6, 7, 8 (Per-distance tuning, N=30 TLS + Holm, d=9 LER, ablations, ancilla, two-sided)
python scripts/run_revision_benchmarks.py --only 1,2,3,4,5,6,7

# Table 4 (d=9 per-window detector-wise FWER-inspired threshold validation)
python scripts/validate_d9_fwer_threshold.py

# Table 7 (Controlled Option B: 1st-order LocalQuad vs 2nd-order LocalQuad-Cov vs Prior-Only)
python scripts/run_option_b_localquad_cov.py

# Table 8 & Fig. 9 (90,000-shot IBM Heron causal replay + Stat & DGR paired McNemar power)
python scripts/replay_hardware_revision.py

# Regenerate Figures 1-9, build synchronized manuscript & PDF, and run consistency verification
python scripts/generate_camera_ready_figures.py
python scripts/build_clean_paper.py
tectonic paper/main.tex
python scripts/verify_paper_consistency.py
```

---

## Authors & Citation

- **Arjun E Naik** (Student Researcher) — Indian Institute of Information Technology, Nagpur (`bt24csd005@iiitn.ac.in`, [ORCID: 0009-0001-0681-5396](https://orcid.org/0009-0001-0681-5396))
- **Jitendra Tembhurne** (Faculty Mentor) — Indian Institute of Information Technology, Nagpur (`jtembhurne@iiitn.ac.in`)

See [`CITATION.cff`](CITATION.cff) and [`paper/manuscript.pdf`](paper/manuscript.pdf). Licensed under the [MIT License](LICENSE).
