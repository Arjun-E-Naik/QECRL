"""
QECRL — DGR Benchmark on Regime C (Correlated Crosstalk)
=======================================================
Evaluates DGR on distance d=5 under Regime C (2x2 data qubit cluster with
correlated crosstalk & gate depolarization) across seeds 42-46.
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

import json
import numpy as np
import stim
import pymatching

from qecrl.utils.stim_circuits import get_surface_code_layout, build_per_qubit_surface_code
from qecrl.decoders.classical_adaptive import DGRReweightMWPM

def run_regime_c_dgr(distance=5, seeds=(42, 43, 44, 45, 46), num_windows=40, W=250, n_eval=2500):
    print("=" * 80)
    print("  QECRL — DGR BENCHMARK ON REGIME C (CORRELATED CROSSTALK)")
    print("=" * 80)

    qubits, coords, data_qubits, _ = get_surface_code_layout(distance)
    num_qubits = len(qubits)
    rounds = distance

    # Define 2x2 cluster on center data qubits
    center_data = sorted(data_qubits, key=lambda q: (coords[q][0]-distance)**2 + (coords[q][1]-distance)**2)[:4]
    print(f"Regime C 2x2 defect cluster qubits: {center_data}")

    results = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        nominal_circuit = build_per_qubit_surface_code(distance, rounds, np.full(num_qubits, 0.001))
        dgr = DGRReweightMWPM(nominal_circuit, alpha=0.20)

        window_lers = []

        for w in range(num_windows):
            # Baseline 0.001, defect cluster elevated to 0.035
            p_vec = np.full(num_qubits, 0.001, dtype=np.float64)
            # Stochastic activation of crosstalk burst
            if rng.uniform(0, 1) < 0.60:
                for q in center_data:
                    p_vec[qubits.index(q)] = 0.035 + rng.normal(0, 0.003)

            c_true = build_per_qubit_surface_code(distance, rounds, np.clip(p_vec, 0.0005, 0.060))
            sampler = c_true.compile_detector_sampler()

            dets_tel, _ = sampler.sample(shots=W, separate_observables=True)
            matcher = dgr.reweight(dets_tel)

            dets_eval, obs_eval = sampler.sample(shots=n_eval, separate_observables=True)
            pred = matcher.decode_batch(dets_eval)
            ler = float(np.mean(np.any(pred != obs_eval, axis=1)))
            window_lers.append(ler)

        seed_ler = float(np.mean(window_lers))
        results.append(seed_ler)
        print(f"  [Seed {seed}] DGR Regime C Mean LER: {seed_ler:.5f}")

    mean_ler = float(np.mean(results))
    std_ler = float(np.std(results))
    sem_ler = std_ler / np.sqrt(len(seeds))

    # Compare to Static (0.00285) and Oracle (0.00101) from regime_c_crosstalk_ablation.json
    ler_static = 0.00285
    ler_oracle = 0.00101
    eta_adapt = (ler_static - mean_ler) / (ler_static - ler_oracle) * 100.0

    summary = {
        "model": "DGR (Wang et al., 2023)",
        "mean_ler": mean_ler,
        "std_ler": std_ler,
        "sem_ler": sem_ler,
        "eta_adapt_percent": eta_adapt,
    }

    out_file = root_dir / "results" / "dgr_regime_c_results.json"
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 80)
    print(f"DGR Regime C LER: {mean_ler:.5f} +/- {std_ler:.5f} (SEM: {sem_ler:.5f}) | Recovery: {eta_adapt:.1f}%")
    print(f"[Saved] Results saved to {out_file}\n")

if __name__ == "__main__":
    run_regime_c_dgr()
