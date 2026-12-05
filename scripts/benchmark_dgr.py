"""
QECRL — DGR (Decoding Graph Re-weighting; Wang et al., 2023) Benchmark
======================================================================
Evaluates DGR across distances d in {3, 5, 7} under identical multi-seed
non-stationary TLS noise trajectories (seeds 42, 43, 44, 45, 46).
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

import time
import json
import numpy as np
import stim
import pymatching

from qecrl.utils.stim_circuits import get_surface_code_layout, build_per_qubit_surface_code
from qecrl.noise.noise_engine import NonStationaryNoiseEngine
from qecrl.decoders.classical_adaptive import DGRReweightMWPM

def run_dgr_benchmark(distances=(3, 5, 7), seeds=(42, 43, 44, 45, 46), num_windows=40, W=250):
    print("=" * 80)
    print("  QECRL — DGR (WANG ET AL., 2023) MULTI-SEED BENCHMARK")
    print(f"  Distances: {distances} | Seeds: {seeds} | Windows: {num_windows} | W: {W}")
    print("=" * 80)

    results = {}

    for d in distances:
        results[d] = {"seed_lers": [], "seed_times_us": []}
        rounds = d
        qubits, _, data_qubits, _ = get_surface_code_layout(d)
        num_qubits = len(qubits)
        nominal_p = np.full(num_qubits, 0.001, dtype=np.float64)
        nominal_circuit = build_per_qubit_surface_code(d, rounds, nominal_p)

        n_eval = 2500 if d <= 5 else 10000

        for seed in seeds:
            dgr = DGRReweightMWPM(nominal_circuit, alpha=0.20)
            engine = NonStationaryNoiseEngine(distance=d, regime="tls", p0=0.001, seed=seed)

            window_lers = []
            window_times = []

            for w in range(num_windows):
                p_vec = engine.step()
                true_circuit = build_per_qubit_surface_code(distance=d, rounds=rounds, p_vec=p_vec)
                sampler = true_circuit.compile_detector_sampler()

                # Telemetry shots (W = 250) for DGR online reweighting
                dets_tel, _ = sampler.sample(shots=W, separate_observables=True)

                # DGR reweight step
                t0 = time.perf_counter()
                matcher = dgr.reweight(dets_tel)
                t_reweight = (time.perf_counter() - t0)

                # Evaluation batch
                dets_eval, obs_eval = sampler.sample(shots=n_eval, separate_observables=True)
                t0 = time.perf_counter()
                pred = matcher.decode_batch(dets_eval)
                t_decode = (time.perf_counter() - t0) / n_eval * 1e6

                ler = float(np.mean(np.any(pred != obs_eval, axis=1)))
                window_lers.append(ler)
                window_times.append(t_decode)

            seed_ler = float(np.mean(window_lers))
            seed_time = float(np.mean(window_times))
            results[d]["seed_lers"].append(seed_ler)
            results[d]["seed_times_us"].append(seed_time)
            print(f"  [d={d}, seed={seed}] DGR Mean LER: {seed_ler:.5f} | Inner Decode: {seed_time:.2f} us/shot")

        mean_ler = float(np.mean(results[d]["seed_lers"]))
        std_ler = float(np.std(results[d]["seed_lers"]))
        sem_ler = std_ler / np.sqrt(len(seeds))
        mean_time = float(np.mean(results[d]["seed_times_us"]))
        results[d]["summary"] = {
            "mean_ler": mean_ler,
            "std_ler": std_ler,
            "sem_ler": sem_ler,
            "inner_shot_us": mean_time,
            "inner_round_us": mean_time / d,
        }
        print(f"--> [d={d} Summary] DGR LER: {mean_ler:.5f} +/- {std_ler:.5f} (SEM: {sem_ler:.5f}) | {mean_time/d:.3f} us/round\n")

    out_file = root_dir / "results" / "dgr_benchmark_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Done] Saved DGR benchmark results to {out_file}")

if __name__ == "__main__":
    run_dgr_benchmark()
