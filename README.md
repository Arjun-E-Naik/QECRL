# RL-MWPM: Adaptive Space-Time Surface Code Decoding

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![Manuscript](https://img.shields.io/badge/Paper-PDF-red.svg)](paper/manuscript.pdf)

Official implementation and strict-causal benchmark suite for **"Adaptive Space-Time Detector-Error-Model Reweighting for Non-Stationary Surface Code Decoding"** (IOP *Quantum Science and Technology* preprint, 2026).

---

## Overview

**RL-MWPM** decouples real-time surface-code decoding across two timescales without runtime logical labels:

1. **Inner Loop (`C++` PyMatching v2):** Executes per-shot matching in **`0.118–0.333 µs/round`** across $d \in \{3,5,7\}$ and **`0.567 µs/round`** at $d=9$, inside a $1.0\ \mu\mathrm{s}$ reference round budget.
2. **Outer Loop (Asynchronous Space-Time Controller):** Processes compact **$W = 250$-shot** telemetry windows via:
   - **Two-Sided CUSUM Change-Point Filter** ($k_c=0.8, h_c=4.5$);
   - **Regularized Parity-Linearized Space-Time Deconvolution** ($\ell_1$ / Elastic-Net NNLS over joint data + ancilla dictionary $\mathbf{D}_{\mathrm{ST}}$) with **two-sided signed deviation estimation**;
   - **Continuous Stim Sensitivity Projection** ($\mathbf{\Pi}_{\mathrm{cont}}$) and **separately bounded positive/negative weight updates**;
   - **Local-Receptive-Field Quadratic Bandit (`LocalQuad` and 2nd-order `LocalQuad-Cov`)** using a constant $d_{\mathrm{loc}}=10$ feature vector across 3 structural role groups (`O(N_q)` scaling, `0.0023 MB` state, exact action-dependent discounted ridge update, symmetric zero-mean Thompson exploration).

---

## Key Verified Results (`N=30` Strict-Causal Seeds, Per-Distance Tuned Baselines)

- **Multi-Distance TLS (`results/master_benchmark_n30.json` & `results/master_d9_n20.json`):**
  - **$d=3$ (`N=30`):** `RL-MWPM` `0.01373` vs `Static-MWPM` `0.01642` (`p_Holm = 2.83e-5`), `Tuned DGR` `0.01607` (`p_raw = 0.0385`, `p_Holm = 0.1155`), `Prior-Only (No RL)` `0.01371` (`p_Holm = 0.840`), `Oracle-MWPM` `0.01130`.
  - **$d=5$ (`N=30`):** `RL-MWPM` `0.00271` vs `Static-MWPM` `0.00381` (`p_Holm = 1.89e-6`), `Tuned DGR` `0.00256` (`p_Holm = 0.1155`), `Prior-Only (No RL)` `0.00270` (`p_Holm = 0.163`), `Oracle-MWPM` `0.00211`.
  - **$d=7$ (`N=30`):** `RL-MWPM` `0.00040` vs `Static-MWPM` `0.00059` (`p_Holm = 2.07e-4`), `Tuned DGR` `0.00034` (`p_Holm = 0.1155`), `Prior-Only (No RL)` `0.00040` (`p_Holm = 0.339`), `Oracle-MWPM` `0.00025`.
  - **$d=9$ (`N=20`, 5M shots/decoder):** `Static-MWPM` `916/5M` (`0.000183`), `Tuned DGR` `592/5M` (`0.000118`), `RL-MWPM` `945/5M` (`0.000189`), `Oracle-MWPM` `421/5M` (`0.000084`), identifying the $|V|/W$ scaling boundary at fixed $W=250$ (`55.6%` empirical nominal false-reset rate; `62.8%` i.i.d. Gaussian approximation).
- **Outer-Loop Scalability (`results/nnls_recovery_and_scalability.json`):** Isolated active-window microbenchmark `0.80 ms` ($d=3$), `1.17 ms` ($d=5$), `4.50 ms` ($d=7$), `10.79 ms` ($d=9$; `14.64 ms` inline in Table 2), with `<0.28 ms` bandit update and `0.0023 MB` state.
- **Controlled Option B `LocalQuad-Cov` (`results/option_b_localquad_cov_n30.json`):** `LocalQuad-Cov` matches `Prior-Only (No RL)` statistically across Regime C crosstalk (`0.00020` vs `0.00021`, `p_Holm = 0.249`), uncalibrated inhomogeneous $p_0(q)$ (`0.00312` vs `0.00311`, `p_Holm = 0.944`), and combined mismatch (`0.00026` vs `0.00026`, `p_Holm = 1.000`).
- **Ancilla-Readout Drift & Two-Sided Drift (`ancilla_drift_n15.json`, `two_sided_and_inhomogeneous_n20.json`):** Joint $\mathbf{D}_{\mathrm{ST}}$ lowers ancilla-drift LER from `0.00143` (`Spatial-Only`) to `0.00132` (`Prior-Only`) and `0.00133` (`RL-MWPM`, `p = 3.11e-4`), cutting leakage `2.88x`; two-sided estimation reduces $\hat{p}_q$ RMSE `3.07x` (`0.00991 -> 0.00323`).
- **IBM Heron 1D Repetition-Code Causal Replay (`results/hardware_revision_summary.json`):** Streaming stability across 90,000 shots within 95% Wilson intervals (`p in [0.062, 1.000]` vs `Static-MWPM`), paired McNemar discordant power (`N_mc >= 15,696`), and independent rate power (`N_indep = 117,697`).

---

## Reproducing All Manuscript Tables & Figures

```bash
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .
python -m unittest discover -s tests -v

# Table 1, Table 3, Fig. 5 (Support recovery, Conic RSV, kappa bounds, scalability, staleness)
python scripts/benchmark_nnls_recovery.py

# Tables 2 & 4, Figs. 3, 4, 6, 7, 8 (Per-distance tuning, N=30 TLS + Holm, d=9 LER, ablations, ancilla, two-sided)
python scripts/run_revision_benchmarks.py --only 1,2,3,4,5,6,7

# Table 5 (Controlled Option B: 1st-order LocalQuad vs 2nd-order LocalQuad-Cov vs Prior-Only)
python scripts/run_option_b_localquad_cov.py

# Table 6 & Fig. 9 (90,000-shot IBM Heron causal replay + paired McNemar power)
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
