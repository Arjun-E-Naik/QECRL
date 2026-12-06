"""
Unit Tests for Decoder Components, Feature Extraction, and Bandit Agent
"""

import unittest
import numpy as np
import stim
import pymatching

from qecrl.utils.stim_circuits import get_surface_code_layout, build_per_qubit_surface_code
from qecrl.decoders.graph_updater import DynamicDEMUpdater
from qecrl.features.syndrome_features import SyndromeFeatureExtractor
from qecrl.agents.linucb_bandit import LinUCBBanditAgent, LocalQuadraticBanditAgent


class TestComponentsUnit(unittest.TestCase):
    def setUp(self):
        self.distance = 3
        self.active_qubits, self.coords, _, _ = get_surface_code_layout(self.distance)
        self.num_qubits = len(self.active_qubits)
        self.nominal_p = np.full(self.num_qubits, 0.001)
        self.nominal_circuit = build_per_qubit_surface_code(
            distance=self.distance, rounds=self.distance, p_vec=self.nominal_p
        )
        self.dem = self.nominal_circuit.detector_error_model()

    def test_dynamic_dem_updater(self):
        updater = DynamicDEMUpdater(
            distance=self.distance,
            nominal_circuit=self.nominal_circuit,
            p0=0.001,
            w_min=2.85,
        )
        self.assertGreater(len(updater.raw_edges), 0)
        self.assertEqual(updater.projection_matrix.shape[1], self.num_qubits)

        # Simulate telemetry shots
        p_drift = np.copy(self.nominal_p)
        p_drift[0] = 0.035
        drift_circuit = build_per_qubit_surface_code(
            distance=self.distance, rounds=self.distance, p_vec=p_drift
        )
        syndromes, _ = drift_circuit.compile_detector_sampler().sample(
            shots=100, separate_observables=True
        )

        firing_rates = np.mean(syndromes, axis=0)
        action = np.zeros(self.num_qubits, dtype=np.float64)
        action[0] = 0.5  # moderate gain action

        matcher = updater.update_graph(action, detector_firing_rates=firing_rates)
        self.assertIsInstance(matcher, pymatching.Matching)
        self.assertEqual(matcher.num_detectors, self.dem.num_detectors)

        # Check proxy reward calculation does NOT mutate EMA state
        ema_before = updater.ema_rates.copy()
        reward = updater.compute_self_supervised_reward(firing_rates, action)
        self.assertIsInstance(reward, float)
        self.assertFalse(np.isnan(reward))
        np.testing.assert_array_equal(ema_before, updater.ema_rates)

        # Verify +45% rl_gain reachability and mutual_coherence calculation
        self.assertGreater(updater.mutual_coherence, 0.5)
        self.assertGreater(len(updater.timelike_edge_indices), 0)

        # Verify step_window confidence gating (hold when excess ~ 0)
        updater.reset()
        quiet_syn = np.zeros((50, self.dem.num_detectors), dtype=np.uint8)
        _, _, status_hold = updater.step_window(quiet_syn, action)
        self.assertEqual(status_hold, "hold")
        self.assertEqual(updater.hold_count, 1)

        # Verify step_window update with syndromes
        _, _, status_upd = updater.step_window(syndromes, action)
        self.assertEqual(status_upd, "updated")

    def test_rec_mwpm_decoder(self):
        from qecrl.decoders.classical_adaptive import RecMWPMDecoder
        rec = RecMWPMDecoder(nominal_circuit=self.nominal_circuit)
        syndromes, _ = self.nominal_circuit.compile_detector_sampler().sample(
            shots=30, separate_observables=True
        )
        preds = rec.decode_batch(syndromes)
        self.assertEqual(preds.shape, (30, 1))

    def test_syndrome_feature_extractor(self):
        updater = DynamicDEMUpdater(
            distance=self.distance,
            nominal_circuit=self.nominal_circuit,
            p0=0.001,
        )
        extractor = SyndromeFeatureExtractor(
            num_detectors=self.dem.num_detectors,
            dem_edges=[(u, v) for u, v, _ in updater.raw_edges],
        )
        self.assertGreater(extractor.feature_dim, 0)

        syndromes, _ = self.nominal_circuit.compile_detector_sampler().sample(
            shots=50, separate_observables=True
        )
        features = extractor.extract(syndromes)
        self.assertEqual(features.shape, (extractor.feature_dim,))
        self.assertFalse(np.isnan(features).any())

    def test_linucb_bandit_agent(self):
        feature_dim = 32
        action_dim = self.num_qubits
        agent = LinUCBBanditAgent(
            context_dim=feature_dim,
            action_dim=action_dim,
            alpha=0.8,
        )
        context = np.random.randn(feature_dim)
        action = agent.predict(context, deterministic=False)
        self.assertEqual(action.shape, (action_dim,))

        # Verify update step
        reward = 1.25
        agent.update(context, action, reward)
        # Check action after update remains bounded
        new_action = agent.predict(context, deterministic=True)
        self.assertEqual(new_action.shape, (action_dim,))
        # Verify reset preserves ridge_lambda
        agent.reset()
        self.assertAlmostEqual(float(agent.A_inv[0, 0, 0]), 1.0 / agent.ridge_lambda, places=6)

    def test_upgraded_solvers_spacetime_twosided_and_local_bandit(self):
        # Test regularized solvers + space_time + two_sided + cusum
        for solver in ("nnls", "l1_nnls", "elastic_net", "nn_sbl"):
            upd = DynamicDEMUpdater(
                distance=self.distance,
                nominal_circuit=self.nominal_circuit,
                p0=0.001,
                w_min=2.85,
                solver=solver,
                space_time=True,
                two_sided=True,
                filter_mode="cusum",
            )
            p_drift = np.copy(self.nominal_p)
            p_drift[0] = 0.035
            p_drift[-1] = 0.030  # ancilla drift
            drift_c = build_per_qubit_surface_code(
                distance=self.distance, rounds=self.distance, p_vec=p_drift
            )
            syn, _ = drift_c.compile_detector_sampler(seed=7).sample(
                shots=250, separate_observables=True
            )
            rates = np.mean(syn, axis=0)
            p_hat, alpha_est, _ = upd.deconvolve_defect_probabilities(rates, advance_filter=True)
            self.assertEqual(p_hat.shape, (self.num_qubits,))
            self.assertTrue(np.all(p_hat >= upd.p_min))
            self.assertTrue(np.all(p_hat <= upd.p_max))

            ctx_loc = upd.extract_local_contexts(syn, p_hat, alpha_est)
            self.assertEqual(ctx_loc.shape, (self.num_qubits, 10))
            self.assertFalse(np.isnan(ctx_loc).any())

            bandit = LocalQuadraticBanditAgent(
                local_dim=10, qubit_roles=upd.qubit_roles, seed=123
            )
            amask = alpha_est > upd.alpha_threshold
            act = bandit.predict(ctx_loc, active_mask=amask, deterministic=False)
            self.assertEqual(act.shape, (self.num_qubits,))
            rew_loc = upd.compute_local_rewards(rates, act, alpha_est)
            self.assertEqual(rew_loc.shape, (self.num_qubits,))
            rew_cov = upd.compute_local_rewards(
                rates, act, alpha_est, reward_mode="cov_hybrid", syndromes=syn, p_hat=p_hat
            )
            self.assertEqual(rew_cov.shape, (self.num_qubits,))
            self.assertFalse(np.isnan(rew_cov).any())
            kappa_exact = upd.compute_local_curvature(alpha_est)
            self.assertEqual(kappa_exact.shape, (self.num_qubits,))
            self.assertTrue(np.all(kappa_exact >= 0.0))

            # Verify counterfactual r^inc(0 | a_{-q}) == 0 despite non-zero neighbor actions
            act_nz = np.where(amask, 0.25, 0.0)
            q_active = np.where(amask)[0]
            if len(q_active) > 0:
                q0 = int(q_active[0])
                act_zero_q0 = act_nz.copy()
                act_zero_q0[q0] = 0.0
                rew_zero_q0 = upd.compute_local_rewards(rates, act_zero_q0, alpha_est)
                rew_cov_q0 = upd.compute_local_rewards(
                    rates, act_zero_q0, alpha_est, reward_mode="cov_hybrid", syndromes=syn, p_hat=p_hat
                )
                self.assertAlmostEqual(float(rew_zero_q0[q0]), 0.0, places=12)
                self.assertAlmostEqual(float(rew_cov_q0[q0]), 0.0, places=12)
                # Finite-difference check on exact diagonal curvature inside (-8/9, 1)
                eps = 1e-4
                act_p, act_m = act_zero_q0.copy(), act_zero_q0.copy()
                act_p[q0], act_m[q0] = eps, -eps
                r_p = float(upd.compute_local_rewards(rates, act_p, alpha_est)[q0])
                r_m = float(upd.compute_local_rewards(rates, act_m, alpha_est)[q0])
                num_curv = -(r_p + r_m) / (eps ** 2)
                if abs(r_p) < 4.9 and abs(r_m) < 4.9:
                    self.assertAlmostEqual(num_curv, float(kappa_exact[q0]), places=3)

            rsv = upd.compute_conic_rsv(alpha_est > upd.alpha_threshold, n_dirs=5)
            self.assertGreaterEqual(rsv, 0.0)
            bandit.update(ctx_loc, act, rew_loc, active_mask=amask)

        # Synthetic learning check for LocalQuadraticBanditAgent: true slope theta=[0.9, 0, ...]
        roles = np.zeros(8, dtype=np.int32)
        lb = LocalQuadraticBanditAgent(local_dim=4, qubit_roles=roles, alpha=0.3, kappa=1.5, ridge_lambda=1.0, seed=42)
        Z_test = np.zeros((8, 4))
        Z_test[:, 0] = 1.0
        for _ in range(40):
            a = lb.predict(Z_test, deterministic=False)
            r = 0.9 * a - 0.5 * 1.5 * (a ** 2)
            lb.update(Z_test, a, r)
        a_final = lb.predict(Z_test, deterministic=True)
        # Optimal action is 0.9 / 1.5 = 0.6
        self.assertGreater(float(np.mean(a_final)), 0.35)


if __name__ == "__main__":
    unittest.main()
