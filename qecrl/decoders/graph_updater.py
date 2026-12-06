"""
QECRL — Dynamic Detector Error Model Graph Updater (v3 Upgraded Architecture)
=============================================================================
Supports both legacy v2 mode (for direct baseline comparison) and upgraded v3 mode:
  1. Exact Stim DEM Sensitivity Projection Matrix (Pi_cont) across data + ancilla qubits
  2. Temporal Filtering:
       - Variance-Normalized Innovation-Gated EMA ('innovation_ema')
       - True Two-Sided Cumulative Sum Change-Point Filter ('cusum')
  3. Regularized Parity-Linearized Sparse Deconvolution:
       - 'nnls'        : Unregularized NNLS
       - 'l1_nnls'     : Scale-invariant L1-regularized NNLS
       - 'elastic_net' : Scale-invariant Elastic-Net (L1 + L2) NNLS
       - 'nn_sbl'      : Non-Negative Sparse Bayesian Learning (iterative reweighted L1)
  4. Joint Space-Time Dictionary D_ST (separating data-qubit vs ancilla-readout faults)
  5. Two-Sided Signed Adaptation (supports p_q < p0 as well as p_q > p0)
  6. Local Receptive-Field Contexts & Local Neighborhood Proxy Rewards
"""

from __future__ import annotations
from typing import Dict, List, Tuple, Optional
import numpy as np
from scipy.optimize import nnls
import pymatching
import stim

from ..utils.stim_circuits import get_surface_code_layout, build_per_qubit_surface_code


class DynamicDEMUpdater:
    """
    Bridges adaptive estimation / contextual bandit modulation and PyMatching C++
    matching graphs via parity-linearized spatio-temporal syndrome deconvolution.
    """

    def __init__(
        self,
        distance: int,
        nominal_circuit: stim.Circuit,
        beta: float = 3.6,
        w_min: float = 2.85,
        w_max: float = 14.0,
        score_threshold: Optional[float] = None,
        alpha_threshold: Optional[float] = None,
        p0: float = 0.001,
        p0_vec: Optional[np.ndarray] = None,
        p_cal: float = 0.040,
        p_min: float = 0.0002,
        p_max: float = 0.065,
        epsilon_floor: float = 0.005,
        rollback_reward_floor: float = -2.0,
        solver: str = "nnls",
        l1_lambda: float = 0.015,
        l2_lambda: float = 0.005,
        space_time: bool = False,
        two_sided: bool = False,
        filter_mode: str = "innovation_ema",
        cusum_k: float = 0.8,
        cusum_h: float = 4.5,
        z_jump_thresh: float = 3.2,
    ):
        self.distance = distance
        self.beta = beta
        self.w_min = w_min
        self.w_max = w_max
        self.p0 = p0
        self.p_cal = p_cal
        self.p_min = p_min
        self.p_max = p_max
        self.rounds = distance
        self.epsilon_floor = epsilon_floor
        self.rollback_reward_floor = rollback_reward_floor

        self.solver = solver
        self.l1_lambda = l1_lambda
        self.l2_lambda = l2_lambda
        self.space_time = space_time
        self.two_sided = two_sided
        self.filter_mode = filter_mode
        self.cusum_k = cusum_k
        self.cusum_h = cusum_h
        self.z_jump_thresh = float(z_jump_thresh)

        if alpha_threshold is None or alpha_threshold == 0.20:
            self.alpha_threshold = 0.12 if distance <= 3 else 0.14
        else:
            self.alpha_threshold = alpha_threshold

        if score_threshold is None:
            self.score_threshold = 0.10 if distance <= 3 else 0.15
        else:
            self.score_threshold = score_threshold

        # 1. Layout and physical qubit categorization
        self.active_qubits, self.qubit_coords, self.data_qubits, self.ancilla_qubits = (
            get_surface_code_layout(distance)
        )
        self.num_qubits = len(self.active_qubits)
        self.p0_vec = (
            np.asarray(p0_vec, dtype=np.float64)
            if p0_vec is not None
            else np.full(self.num_qubits, p0, dtype=np.float64)
        )
        self.nominal_circuit = nominal_circuit
        self.q2idx = {q: i for i, q in enumerate(self.active_qubits)}
        self.data_mask = np.array(
            [1.0 if q in self.data_qubits else 0.0 for q in self.active_qubits],
            dtype=np.float64,
        )
        self.ancilla_mask = 1.0 - self.data_mask
        self.active_col_mask = (
            np.ones(self.num_qubits, dtype=np.float64)
            if self.space_time
            else self.data_mask
        )

        # Qubit structural role: 0 = bulk data, 1 = boundary data, 2 = ancilla
        xs = [self.qubit_coords[q][0] for q in self.data_qubits]
        ys = [self.qubit_coords[q][1] for q in self.data_qubits]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        self.qubit_roles = np.zeros(self.num_qubits, dtype=np.int32)
        for i, q in enumerate(self.active_qubits):
            if q not in self.data_qubits:
                self.qubit_roles[i] = 2
            else:
                qx, qy = self.qubit_coords[q]
                if qx in (min_x, max_x) or qy in (min_y, max_y):
                    self.qubit_roles[i] = 1
                else:
                    self.qubit_roles[i] = 0

        # 2. Extract nominal DEM and baseline Matching graph
        self.dem = nominal_circuit.detector_error_model()
        self.nominal_matcher = pymatching.Matching.from_detector_error_model(self.dem)
        self.det_coords = nominal_circuit.get_detector_coordinates()
        self.raw_edges = self.nominal_matcher.edges()
        self.num_edges = len(self.raw_edges)
        self.num_detectors = self.dem.num_detectors
        self.nominal_weights = np.array(
            [data["weight"] for _, _, data in self.raw_edges], dtype=np.float64
        )
        self.edge_u = np.array([u for u, _, _ in self.raw_edges], dtype=np.int32)
        self.edge_v = np.array(
            [v if v is not None else -1 for _, v, _ in self.raw_edges], dtype=np.int32
        )
        self.internal_edge_mask = self.edge_v >= 0

        # 3. Build Exact Stim DEM Sensitivity Matrix Pi
        self.projection_matrix = self._build_exact_sensitivity_matrix()

        # 4. Precompute Calibrated Space-Time Signatures for Deconvolution
        self.r0, self.diff_signatures, self.sig_norms, self.sig_norm = (
            self._build_spatial_signatures()
        )
        # Compute nominal baseline internal-edge covariances from cached calibration shots
        self.cov_r0 = np.zeros(int(np.sum(self.internal_edge_mask)), dtype=np.float64)
        if np.any(self.internal_edge_mask) and hasattr(self, "_last_s0"):
            s0_f = self._last_s0.astype(np.float64)
            iu = self.edge_u[self.internal_edge_mask]
            iv = self.edge_v[self.internal_edge_mask]
            self.cov_r0 = np.mean(s0_f[:, iu] * s0_f[:, iv], axis=0) - self.r0[iu] * self.r0[iv]
            del self._last_s0
        self.D_data = (self.diff_signatures * self.data_mask[:, np.newaxis]).T
        self.D_st = self.diff_signatures.T

        # Parity-linearized transform phi(r) = -0.5 * ln(clip(1 - 2r, 1e-4, 1.0))
        r_cal = np.clip(self.r0[np.newaxis, :] + self.diff_signatures, 0.0, 0.4999)
        self._phi_r0 = self._phi(self.r0)
        diff_lin = np.maximum(0.0, self._phi(r_cal) - self._phi_r0[np.newaxis, :])
        self.D_lin = (diff_lin * self.data_mask[:, np.newaxis]).T
        self.D_lin_st = diff_lin.T

        # Exact column norms for scale-invariant regularization
        D_active = self.D_lin_st if self.space_time else self.D_lin
        self._col_norms = np.maximum(np.linalg.norm(D_active, axis=0), 1e-6)

        # Compute exact dictionary mutual coherence across data-qubit columns
        D_cols = self.D_data[:, self.data_mask > 0.5]
        col_norms = np.linalg.norm(D_cols, axis=0, keepdims=True)
        D_normed = D_cols / np.maximum(col_norms, 1e-12)
        gram = np.abs(D_normed.T @ D_normed)
        np.fill_diagonal(gram, 0.0)
        self.mutual_coherence = float(np.max(gram)) if gram.size > 0 else 0.0

        # Identify timelike (vertical) edges connecting consecutive rounds on same ancilla
        self.timelike_edge_indices: List[int] = []
        self.timelike_pairs: List[Tuple[int, int]] = []
        for idx, (u, v, _) in enumerate(self.raw_edges):
            if v is not None and u in self.det_coords and v in self.det_coords:
                cu, cv = self.det_coords[u], self.det_coords[v]
                if len(cu) >= 3 and len(cv) >= 3:
                    if (
                        abs(cu[0] - cv[0]) < 1e-6
                        and abs(cu[1] - cv[1]) < 1e-6
                        and abs(abs(cu[2] - cv[2]) - 1.0) < 1e-6
                    ):
                        self.timelike_edge_indices.append(idx)
                        self.timelike_pairs.append((u, v))

        # Precompute local receptive-field neighborhoods per physical qubit
        self._build_local_neighborhoods()

        # 5. Change-Point Adaptive Temporal State & Guardrails
        self.ema_rates = self.r0.copy()
        self.prev_ema_rates = self.r0.copy()
        self.ema_initialized = False
        self.cusum_pos = np.zeros(self.num_detectors, dtype=np.float64)
        self.cusum_neg = np.zeros(self.num_detectors, dtype=np.float64)
        self.timelike_cov_ema = np.zeros(len(self.timelike_edge_indices), dtype=np.float64)
        self.timelike_initialized = False
        self.current_matcher = self.nominal_matcher
        self.hold_count = 0
        self.rollback_count = 0
        self.last_solver_iters = 1

    def clone(
        self,
        solver: Optional[str] = None,
        l1_lambda: Optional[float] = None,
        l2_lambda: Optional[float] = None,
        space_time: Optional[bool] = None,
        two_sided: Optional[bool] = None,
        filter_mode: Optional[str] = None,
        cusum_k: Optional[float] = None,
        cusum_h: Optional[float] = None,
        z_jump_thresh: Optional[float] = None,
    ) -> "DynamicDEMUpdater":
        """
        Return an independent updater sharing immutable Stim calibration matrices
        with isolated mutable temporal filter / guardrail state.
        """
        import copy
        obj = copy.copy(self)
        if solver is not None:
            obj.solver = solver
        if l1_lambda is not None:
            obj.l1_lambda = l1_lambda
        if l2_lambda is not None:
            obj.l2_lambda = l2_lambda
        if space_time is not None:
            obj.space_time = space_time
            obj.active_col_mask = (
                np.ones(obj.num_qubits, dtype=np.float64)
                if obj.space_time
                else obj.data_mask
            )
            D_act = obj.D_lin_st if obj.space_time else obj.D_lin
            obj._col_norms = np.maximum(np.linalg.norm(D_act, axis=0), 1e-6)
        if two_sided is not None:
            obj.two_sided = two_sided
        if filter_mode is not None:
            obj.filter_mode = filter_mode
        if cusum_k is not None:
            obj.cusum_k = float(cusum_k)
        if cusum_h is not None:
            obj.cusum_h = float(cusum_h)
        if z_jump_thresh is not None:
            obj.z_jump_thresh = float(z_jump_thresh)
        obj.ema_rates = obj.r0.copy()
        obj.prev_ema_rates = obj.r0.copy()
        obj.ema_initialized = False
        obj.cusum_pos = np.zeros(obj.num_detectors, dtype=np.float64)
        obj.cusum_neg = np.zeros(obj.num_detectors, dtype=np.float64)
        obj.timelike_cov_ema = np.zeros(len(obj.timelike_edge_indices), dtype=np.float64)
        obj.timelike_initialized = False
        obj.current_matcher = obj.nominal_matcher
        obj.hold_count = 0
        obj.rollback_count = 0
        obj.last_solver_iters = 1
        return obj

    def _build_local_neighborhoods(self):
        """Precompute local detector, neighbor-qubit, and DEM edge receptive fields per qubit."""
        self.qubit_det_neighbors: List[np.ndarray] = []
        self.qubit_edge_neighbors: List[np.ndarray] = []
        self.qubit_neighbors: List[np.ndarray] = []

        det_support = self.diff_signatures > 0.004
        for q in range(self.num_qubits):
            d_idx = np.where(det_support[q])[0]
            if len(d_idx) == 0:
                d_idx = np.argsort(self.diff_signatures[q])[-4:]
            self.qubit_det_neighbors.append(d_idx.astype(np.int32))

            e_idx = np.where(self.projection_matrix[:, q] > 0.01)[0]
            self.qubit_edge_neighbors.append(e_idx.astype(np.int32))

        for q in range(self.num_qubits):
            d_set = set(self.qubit_det_neighbors[q].tolist())
            nbrs = []
            for q2 in range(self.num_qubits):
                if q2 != q and bool(d_set.intersection(self.qubit_det_neighbors[q2].tolist())):
                    nbrs.append(q2)
            self.qubit_neighbors.append(np.array(nbrs, dtype=np.int32))

        # Sparse boolean detector-neighborhood matrix (num_qubits, num_detectors)
        self.det_neighbor_weights = np.zeros((self.num_qubits, self.num_detectors), dtype=np.float64)
        self.nbr_mean_weights = np.zeros((self.num_qubits, self.num_qubits), dtype=np.float64)
        self.edge_nbr_weights = np.zeros((self.num_qubits, self.num_edges), dtype=np.float64)
        for q in range(self.num_qubits):
            d_idx = self.qubit_det_neighbors[q]
            if len(d_idx) > 0:
                self.det_neighbor_weights[q, d_idx] = 1.0 / len(d_idx)
            q_nbrs = self.qubit_neighbors[q]
            if len(q_nbrs) > 0:
                self.nbr_mean_weights[q, q_nbrs] = 1.0 / len(q_nbrs)
            e_nbrs = self.qubit_edge_neighbors[q]
            if len(e_nbrs) > 0:
                self.edge_nbr_weights[q, e_nbrs] = 1.0 / len(e_nbrs)

    def _build_exact_sensitivity_matrix(self) -> np.ndarray:
        """
        Precompute exact continuous DEM edge sensitivity matrix Pi in [0, 1]^(num_edges x num_qubits)
        by probing Stim's detector error model compiler per physical qubit.
        """
        pi = np.zeros((self.num_edges, self.num_qubits), dtype=np.float64)
        for q_idx in range(self.num_qubits):
            p0_q = float(self.p0_vec[q_idx])
            w_ref = max(
                1e-6,
                np.log((1.0 - p0_q) / p0_q) - np.log((1.0 - self.p_cal) / self.p_cal),
            )
            p_probe = self.p0_vec.copy()
            p_probe[q_idx] = self.p_cal
            c_probe = build_per_qubit_surface_code(self.distance, self.rounds, p_probe)
            m_probe = pymatching.Matching.from_detector_error_model(
                c_probe.detector_error_model()
            )
            for e_idx, (u, v, data) in enumerate(self.raw_edges):
                w_nom = data["weight"]
                if v is None:
                    w_probe = (
                        m_probe.get_boundary_edge_data(u)["weight"]
                        if m_probe.has_boundary_edge(u)
                        else w_nom
                    )
                else:
                    w_probe = (
                        m_probe.get_edge_data(u, v)["weight"]
                        if m_probe.has_edge(u, v)
                        else w_nom
                    )
                delta_w = max(0.0, w_nom - w_probe)
                if delta_w > 0.01:
                    pi[e_idx, q_idx] = delta_w / w_ref

        return pi

    def _build_spatial_signatures(
        self, n_cal_shots: int = 2500
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Precompute baseline detector firing vector r0 and per-qubit differential
        firing signatures D_sig at p_cal = 0.040.
        """
        rng = np.random.default_rng(12345)
        s0 = self.nominal_circuit.compile_detector_sampler(
            seed=int(rng.integers(1, 100000))
        ).sample(shots=n_cal_shots, separate_observables=True)[0]
        self._last_s0 = s0
        r0 = np.mean(s0, axis=0).astype(np.float64)

        signatures = np.zeros((self.num_qubits, self.num_detectors), dtype=np.float64)
        for q_idx in range(self.num_qubits):
            p_probe = self.p0_vec.copy()
            p_probe[q_idx] = self.p_cal
            c_probe = build_per_qubit_surface_code(self.distance, self.rounds, p_probe)
            s_q = c_probe.compile_detector_sampler(
                seed=int(rng.integers(1, 100000))
            ).sample(shots=n_cal_shots, separate_observables=True)[0]
            signatures[q_idx] = np.mean(s_q, axis=0)

        diff_sig = np.maximum(0.0, signatures - r0)
        norms = np.linalg.norm(diff_sig, axis=1)
        sig_norm = diff_sig / np.maximum(norms[:, np.newaxis], 1e-6)
        return r0, diff_sig, norms, sig_norm

    @staticmethod
    def _phi(r: np.ndarray) -> np.ndarray:
        """Parity-linearizing XOR-to-sum transform: phi(r) = -0.5 * ln(1 - 2r)."""
        return -0.5 * np.log(np.clip(1.0 - 2.0 * r, 1e-4, 1.0))

    def _update_temporal_filter(
        self, raw_rates: np.ndarray, window_size: int = 250
    ) -> np.ndarray:
        """
        Change-Point Adaptive Temporal Filter supporting:
          - 'innovation_ema': Variance-normalized L-inf innovation gate
          - 'cusum': True two-sided cumulative sum (CUSUM) with Page-Hinkley reset
        """
        if not self.ema_initialized:
            self.ema_rates = raw_rates.copy()
            self.prev_ema_rates = raw_rates.copy()
            self.ema_initialized = True
            self.cusum_pos.fill(0.0)
            self.cusum_neg.fill(0.0)
            return self.ema_rates

        self.prev_ema_rates = self.ema_rates.copy()
        sigma = np.maximum(
            np.sqrt(
                np.maximum(self.ema_rates * (1.0 - self.ema_rates), 1e-4)
                / max(window_size, 1)
            ),
            0.006,
        )
        z_vec = (raw_rates - self.ema_rates) / sigma
        z_jump = float(np.max(np.abs(z_vec)))

        max_inst_excess = float(np.max(raw_rates - self.r0))
        max_ema_excess = float(np.max(self.ema_rates - self.r0))

        if self.filter_mode == "cusum":
            # Two-sided cumulative sum statistic per detector
            self.cusum_pos = np.maximum(0.0, self.cusum_pos + z_vec - self.cusum_k)
            self.cusum_neg = np.maximum(0.0, self.cusum_neg - z_vec - self.cusum_k)
            cusum_max = float(max(np.max(self.cusum_pos), np.max(self.cusum_neg)))
            if max_inst_excess < 0.012 and max_ema_excess > 0.020:
                self.ema_rates = 0.85 * raw_rates + 0.15 * self.r0
                self.cusum_pos.fill(0.0)
                self.cusum_neg.fill(0.0)
            elif cusum_max > self.cusum_h or z_jump > self.z_jump_thresh:
                self.ema_rates = 0.80 * raw_rates + 0.20 * self.ema_rates
                self.cusum_pos *= 0.25
                self.cusum_neg *= 0.25
            else:
                self.ema_rates = 0.28 * raw_rates + 0.72 * self.ema_rates
        else:
            if max_inst_excess < 0.012 and max_ema_excess > 0.020:
                self.ema_rates = 0.85 * raw_rates + 0.15 * self.r0
            elif z_jump > 2.8:
                self.ema_rates = 0.80 * raw_rates + 0.20 * self.ema_rates
            else:
                self.ema_rates = 0.30 * raw_rates + 0.70 * self.ema_rates

        return self.ema_rates

    def _solve_nonnegative(
        self, D: np.ndarray, y: np.ndarray, solver: Optional[str] = None
    ) -> np.ndarray:
        """
        Solve non-negative sparse deconvolution under configurable regularization:
          - 'nnls': min_{a>=0} ||Da - y||_2^2
          - 'l1_nnls': min_{a>=0} ||Da - y||_2^2 + sum_q lam1_q a_q
          - 'elastic_net': min_{a>=0} ||Da - y||_2^2 + sum_q lam1_q a_q + sum_q lam2_q a_q^2
          - 'nn_sbl': Iterative reweighted L1-NNLS (Sparse Bayesian ARD surrogate)
        """
        mode = self.solver if solver is None else solver
        if np.max(y) <= 1e-10:
            self.last_solver_iters = 1
            return np.zeros(D.shape[1], dtype=np.float64)

        if mode == "nnls":
            self.last_solver_iters = 1
            return nnls(D, y)[0]

        n_q = D.shape[1]
        col_norms = np.maximum(np.linalg.norm(D, axis=0), 1e-6)
        active_cols = self.active_col_mask > 0.5

        if mode == "l1_nnls":
            lam2_eff = 1e-4 * (col_norms ** 2)
            lam1_eff = np.where(active_cols, self.l1_lambda * col_norms, 1e6)
            sq_l2 = np.sqrt(lam2_eff)
            D_aug = np.vstack([D, np.diag(sq_l2)])
            y_aug = np.concatenate([y, -lam1_eff / (2.0 * sq_l2)])
            self.last_solver_iters = 1
            return nnls(D_aug, y_aug)[0]

        if mode == "elastic_net":
            lam2_eff = np.maximum(self.l2_lambda, 1e-4) * (col_norms ** 2)
            lam1_eff = np.where(active_cols, self.l1_lambda * col_norms, 1e6)
            sq_l2 = np.sqrt(lam2_eff)
            D_aug = np.vstack([D, np.diag(sq_l2)])
            y_aug = np.concatenate([y, -lam1_eff / (2.0 * sq_l2)])
            self.last_solver_iters = 1
            return nnls(D_aug, y_aug)[0]

        if mode == "nn_sbl":
            tau = 0.08
            lam2_eff = np.maximum(self.l2_lambda * 0.5, 1e-4) * (col_norms ** 2)
            sq_l2 = np.sqrt(lam2_eff)
            D_aug = np.vstack([D, np.diag(sq_l2)])
            weights = np.where(active_cols, 1.0, 1e6)
            alpha = np.zeros(n_q, dtype=np.float64)
            n_iters = 4
            for _ in range(n_iters):
                lam1_eff = self.l1_lambda * col_norms * weights
                y_aug = np.concatenate([y, -lam1_eff / (2.0 * sq_l2)])
                alpha = nnls(D_aug, y_aug)[0]
                weights = np.where(active_cols, tau / (alpha + tau), 1e6)
            self.last_solver_iters = n_iters
            return alpha

        raise ValueError(f"Unknown solver mode: {mode}")

    def compute_matched_filter_scores(self, detector_firing_rates: np.ndarray) -> np.ndarray:
        """Compute raw matched-filter projection scores."""
        obs_diff = np.maximum(0.0, detector_firing_rates - self.r0)
        return (self.sig_norm @ obs_diff).astype(np.float64)

    def deconvolve_defect_probabilities(
        self,
        detector_firing_rates: np.ndarray,
        advance_filter: bool = True,
        window_size: int = 250,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Parity-Linearized Sparse Syndrome Deconvolution:
        Solves in log-parity space using configured dictionary (D_lin or D_lin_st)
        and solver ('nnls', 'l1_nnls', 'elastic_net', 'nn_sbl').
        When two_sided=True, also estimates downward error deviations (p_q < p0).
        """
        if advance_filter:
            filtered_rates = self._update_temporal_filter(
                detector_firing_rates, window_size=window_size
            )
        else:
            filtered_rates = (
                self.ema_rates if self.ema_initialized else detector_firing_rates
            )

        D_dict = self.D_lin_st if self.space_time else self.D_lin
        phi_diff = self._phi(filtered_rates) - self._phi_r0
        res_lin_pos = np.maximum(0.0, phi_diff)

        alpha_raw = self._solve_nonnegative(D_dict, res_lin_pos)
        alpha_est = np.zeros(self.num_qubits, dtype=np.float64)
        mask = self.active_col_mask > 0.5
        alpha_est[mask] = np.clip(alpha_raw[mask], 0.0, 1.35)

        if self.two_sided:
            res_lin_neg = np.maximum(0.0, -phi_diff)
            sigma_r0 = np.maximum(
                np.sqrt(np.maximum(self.r0 * (1.0 - self.r0), 1e-4) / max(window_size, 1)),
                0.005,
            )
            z_neg_max = float(np.max(np.maximum(0.0, self.r0 - filtered_rates) / sigma_r0))
            if z_neg_max > 2.0 and float(np.max(res_lin_neg)) > 0.006:
                alpha_neg_raw = self._solve_nonnegative(D_dict, res_lin_neg)
                alpha_neg = np.zeros(self.num_qubits, dtype=np.float64)
                alpha_neg[mask] = np.clip(alpha_neg_raw[mask], 0.0, 1.0)
                # Downward shift scaled from nominal p0_vec toward p_min
                dp_neg = alpha_neg * (self.p_cal - self.p0_vec)
                p_hat = self.p0_vec + alpha_est * (self.p_cal - self.p0_vec) - dp_neg
                p_hat = np.clip(p_hat, self.p_min, self.p_max)
                alpha_signed = (p_hat - self.p0_vec) / np.maximum(self.p_cal - self.p0_vec, 1e-6)
                self._last_alpha_signed = alpha_signed
            else:
                p_hat = np.clip(
                    self.p0_vec + alpha_est * (self.p_cal - self.p0_vec), self.p_min, self.p_max
                )
                self._last_alpha_signed = alpha_est.copy()
        else:
            p_hat = np.clip(
                self.p0_vec + alpha_est * (self.p_cal - self.p0_vec), self.p0_vec, self.p_max
            )
            self._last_alpha_signed = alpha_est.copy()

        residual = np.maximum(0.0, filtered_rates - self.r0)
        scores = (self.sig_norm @ residual) * self.active_col_mask
        return p_hat, alpha_est, scores

    def extract_local_contexts(
        self,
        syndromes: np.ndarray,
        p_hat: np.ndarray,
        alpha_est: np.ndarray,
    ) -> np.ndarray:
        """
        Build O(1)-dimensional per-qubit local syndrome contexts Z_t in R^(N_q x 10),
        making bandit complexity O(N_q) instead of O(N_q * d_ctx^2).
        """
        syn_f = syndromes.astype(np.float64)
        rates = np.mean(syn_f, axis=0)
        y_raw = rates - self.r0
        innov = rates - self.prev_ema_rates

        D_active = self.D_st if self.space_time else self.D_data
        alpha_signed = getattr(self, "_last_alpha_signed", alpha_est)
        recon = D_active @ alpha_signed
        unexplained = y_raw - recon

        # Pairwise internal DEM edge covariances
        if np.any(self.internal_edge_mask):
            iu = self.edge_u[self.internal_edge_mask]
            iv = self.edge_v[self.internal_edge_mask]
            co = np.mean(syn_f[:, iu] * syn_f[:, iv], axis=0)
            cov_int = co - rates[iu] * rates[iv]
            edge_cov = np.zeros(self.num_edges, dtype=np.float64)
            edge_cov[self.internal_edge_mask] = cov_int
        else:
            edge_cov = np.zeros(self.num_edges, dtype=np.float64)

        local_y_mean = self.det_neighbor_weights @ y_raw
        local_innov_mean = self.det_neighbor_weights @ innov
        local_unexp_mean = self.det_neighbor_weights @ unexplained
        local_unexp_norm = np.sqrt(self.det_neighbor_weights @ (unexplained ** 2))
        global_active_frac = float(np.mean(alpha_est > self.alpha_threshold))

        Z = np.zeros((self.num_qubits, 10), dtype=np.float64)
        Z[:, 0] = 1.0
        Z[:, 1] = alpha_signed
        Z[:, 2] = self.nbr_mean_weights @ alpha_est
        # Max neighbor amplitude vectorized via masked max
        has_nbr = self.nbr_mean_weights > 0
        if np.any(has_nbr):
            Z[:, 3] = np.max(np.where(has_nbr, alpha_est[np.newaxis, :], 0.0), axis=1)
        Z[:, 4] = np.clip(local_y_mean * 10.0, -2.0, 2.0)
        Z[:, 5] = np.clip(local_innov_mean * 10.0, -2.0, 2.0)
        Z[:, 6] = np.clip((self.edge_nbr_weights @ edge_cov) * 50.0, -2.0, 2.0)
        Z[:, 7] = np.clip(local_unexp_mean * 20.0, -2.0, 2.0)
        Z[:, 8] = np.clip(local_unexp_norm * 20.0, 0.0, 2.0)
        Z[:, 9] = global_active_frac

        return Z

    def compute_local_curvature(self, alpha_est: np.ndarray) -> np.ndarray:
        """
        Exact diagonal curvature kappa_q of the unclipped counterfactual 1st-order local reward
        r^inc_{t,q}(a_{t,q} | a_{t,-q}) on the rate-excess residual:
          kappa_q = (1e4 / |N(q)|) * (0.45)^2 * alpha_q^2 * ||[D_active]_{N(q), q}||_2^2.
        """
        D_active = self.D_st if self.space_time else self.D_data
        kappa = np.zeros(self.num_qubits, dtype=np.float64)
        for q in range(self.num_qubits):
            n_idx = self.qubit_det_neighbors[q]
            if len(n_idx) == 0:
                continue
            col_sq = float(np.sum(D_active[n_idx, q] ** 2))
            kappa[q] = (1e4 / len(n_idx)) * (0.45 ** 2) * (float(alpha_est[q]) ** 2) * col_sq
        return kappa

    def compute_conic_rsv(
        self, support_mask: np.ndarray, n_dirs: int = 20, seed: int = 7
    ) -> float:
        """
        Compute the Non-Negative Cone Restricted Singular Value margin on support S:
          min_{u_S >= 0, ||u_S||_2=1; v_{S^c} >= 0} ||D_S u_S - D_{S^c} v_{S^c}||_2.
        Strictly positive values certify that non-negative off-support columns cannot
        linearly reproduce the active fault cone on S.
        """
        D_active = self.D_lin_st if self.space_time else self.D_lin
        S = np.asarray(support_mask, dtype=bool)
        if not np.any(S) or np.all(S):
            return 0.0
        D_S = D_active[:, S]
        D_Sc = D_active[:, ~S]
        rng = np.random.default_rng(seed)
        k = int(np.sum(S))
        # Test axis vertices plus random non-negative unit directions on S
        dirs = [np.eye(k)[i] for i in range(k)]
        for _ in range(max(n_dirs, 1)):
            v = np.abs(rng.normal(size=k)) + 0.05
            dirs.append(v / np.linalg.norm(v))
        min_res = float("inf")
        for u_s in dirs:
            target = D_S @ u_s
            _, res = nnls(D_Sc, target)
            if float(res) < min_res:
                min_res = float(res)
        return float(min_res)

    def _active_gate_mask(self, alpha_signed: np.ndarray, alpha_est: np.ndarray) -> np.ndarray:
        """Return boolean mask of active qubits modulated during graph reweighting."""
        if self.two_sided:
            neg_thresh = self.alpha_threshold * 0.4
            pos_gate = (alpha_signed > self.alpha_threshold) & (self.active_col_mask > 0.5)
            neg_gate = (alpha_signed < -neg_thresh) & (self.active_col_mask > 0.5)
            return pos_gate | neg_gate
        return (alpha_est > self.alpha_threshold) & (self.active_col_mask > 0.5)

    def _map_gain_to_edge_weights(
        self, p_hat: np.ndarray, active_gate: np.ndarray, rl_gain: np.ndarray
    ) -> np.ndarray:
        """Map per-qubit Bayesian log-odds shifts modulated by rl_gain to edge weights."""
        w_nom_q = np.log((1.0 - self.p0_vec) / self.p0_vec)
        w_hat_q = np.log((1.0 - p_hat) / p_hat)
        bayes_delta_q = (w_nom_q - w_hat_q) if self.two_sided else np.maximum(0.0, w_nom_q - w_hat_q)
        qubit_weight_shifts = np.where(active_gate, bayes_delta_q * rl_gain, 0.0)

        pos_shifts = np.maximum(0.0, qubit_weight_shifts)
        max_pos = float(np.max(pos_shifts)) if np.any(pos_shifts > 0) else 0.0
        edge_pos = np.minimum(self.projection_matrix @ pos_shifts, max_pos)

        if self.two_sided:
            neg_shifts = np.minimum(0.0, qubit_weight_shifts)
            min_neg = float(np.min(neg_shifts)) if np.any(neg_shifts < 0) else 0.0
            edge_neg = np.maximum(self.projection_matrix @ neg_shifts, min_neg)
            edge_shifts = edge_pos + edge_neg
        else:
            edge_shifts = edge_pos

        return np.clip(self.nominal_weights - edge_shifts, self.w_min, self.w_max)

    def compute_local_rewards(
        self,
        detector_firing_rates: np.ndarray,
        action: np.ndarray,
        alpha_est: np.ndarray,
        reward_mode: str = "first_order",
        syndromes: Optional[np.ndarray] = None,
        p_hat: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Counterfactual leave-one-out local reward r^inc_{t,q}(a_{t,q} | a_{t,-q}) with
        K_q = 1e4 / (2 * |N(q)|), ensuring r^inc_{t,q}(0 | a_{t,-q}) == 0 by construction:
          - 'first_order': marginal 1st-order firing-rate residual reduction on N(q)
          - 'cov_hybrid' : 50% marginal 1st-order + 50% marginal 2nd-order pairwise edge
                           covariance excess reduction over E(q)
        """
        y_obs = detector_firing_rates - self.r0
        D_active = self.D_st if self.space_time else self.D_data
        alpha_signed = getattr(self, "_last_alpha_signed", alpha_est)

        active_gate = (np.abs(alpha_signed) > self.alpha_threshold) & (self.active_col_mask > 0.5)
        if not np.any(active_gate):
            return np.zeros(self.num_qubits, dtype=np.float64)

        rl_gain = np.clip(1.0 + 0.45 * np.asarray(action, dtype=np.float64), 0.60, 1.45)
        alpha_prior = np.where(active_gate, alpha_signed, 0.0)
        alpha_rl = np.where(active_gate, alpha_signed * rl_gain, 0.0)
        delta_alpha = alpha_rl - alpha_prior

        res_all = y_obs - (D_active @ alpha_rl)
        active_moving = np.where(active_gate & (np.abs(delta_alpha) > 0.0))[0]

        local_delta = np.zeros(self.num_qubits, dtype=np.float64)
        for q in active_moving:
            n_idx = self.qubit_det_neighbors[q]
            if len(n_idx) == 0:
                continue
            res_q = res_all[n_idx]
            e_minus_q = res_q + delta_alpha[q] * D_active[n_idx, q]
            diff_sq = float(np.sum(e_minus_q ** 2) - np.sum(res_q ** 2))
            local_delta[q] = (0.5 * 1e4 / len(n_idx)) * diff_sq

        if reward_mode == "cov_hybrid" and syndromes is not None and np.any(self.internal_edge_mask):
            syn_f = syndromes.astype(np.float64)
            iu = self.edge_u[self.internal_edge_mask]
            iv = self.edge_v[self.internal_edge_mask]
            cov_obs = np.mean(syn_f[:, iu] * syn_f[:, iv], axis=0) - (
                detector_firing_rates[iu] * detector_firing_rates[iv]
            )
            cov_excess = cov_obs - self.cov_r0
            if p_hat is None:
                p_hat = np.clip(
                    self.p0_vec + alpha_signed * (self.p_cal - self.p0_vec),
                    self.p_min,
                    self.p_max,
                )
            w_rl = self._map_gain_to_edge_weights(p_hat, active_gate, rl_gain)
            int_mask = self.internal_edge_mask
            p_nom_int = 1.0 / (1.0 + np.exp(self.nominal_weights[int_mask]))
            p_rl_int = 1.0 / (1.0 + np.exp(w_rl[int_mask]))
            cov_rl_sq = (cov_excess - (p_rl_int - p_nom_int)) ** 2

            cov_delta = np.zeros(self.num_qubits, dtype=np.float64)
            for q in active_moving:
                w_e_q = self.edge_nbr_weights[q, int_mask]
                if not np.any(w_e_q > 0.0):
                    continue
                gain_mq = rl_gain.copy()
                gain_mq[q] = 1.0
                w_mq = self._map_gain_to_edge_weights(p_hat, active_gate, gain_mq)
                p_mq_int = 1.0 / (1.0 + np.exp(w_mq[int_mask]))
                cov_mq_sq = (cov_excess - (p_mq_int - p_nom_int)) ** 2
                cov_delta[q] = 0.5 * 2.5e4 * float(np.dot(w_e_q, cov_mq_sq - cov_rl_sq))
            local_delta = 0.5 * local_delta + 0.5 * cov_delta

        return np.clip(local_delta, -5.0, 5.0)

    def update_graph(
        self,
        action: np.ndarray,
        detector_firing_rates: Optional[np.ndarray] = None,
        advance_filter: bool = True,
        syndromes: Optional[np.ndarray] = None,
        precomputed_deconv: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        **kwargs,
    ) -> pymatching.Matching:
        """
        Reweight PyMatching graph using sparse-deconvolved Bayesian log-odds
        priors modulated by the RL agent's continuous action vector, plus
        optional lag-1 temporal autocovariance for timelike ancilla measurement drift.
        """
        action = np.asarray(action, dtype=np.float64)

        if detector_firing_rates is not None:
            win_sz = len(syndromes) if syndromes is not None else 250
            if precomputed_deconv is not None:
                p_hat, alpha_est = precomputed_deconv
            else:
                p_hat, alpha_est, _ = self.deconvolve_defect_probabilities(
                    detector_firing_rates, advance_filter=advance_filter, window_size=win_sz
                )
            self._last_deconv = (p_hat, alpha_est)
            alpha_signed = getattr(self, "_last_alpha_signed", alpha_est)

            active_gate = self._active_gate_mask(alpha_signed, alpha_est)
            rl_gain = np.clip(1.0 + 0.45 * action, 0.60, 1.45)
            updated_weights = self._map_gain_to_edge_weights(p_hat, active_gate, rl_gain)

            # Residual-gated lag-1 autocovariance backup for unmodeled timelike drift
            if syndromes is not None and len(self.timelike_edge_indices) > 0:
                syn_f = syndromes.astype(np.float64)
                rates = np.mean(syn_f, axis=0)
                if advance_filter:
                    u_idx = np.array([p[0] for p in self.timelike_pairs], dtype=np.int32)
                    v_idx = np.array([p[1] for p in self.timelike_pairs], dtype=np.int32)
                    cov_inst = np.maximum(
                        0.0,
                        np.mean(syn_f[:, u_idx] * syn_f[:, v_idx], axis=0)
                        - rates[u_idx] * rates[v_idx],
                    )
                    if not self.timelike_initialized:
                        self.timelike_cov_ema = cov_inst.copy()
                        self.timelike_initialized = True
                    else:
                        jump_tl = float(np.max(np.abs(cov_inst - self.timelike_cov_ema)))
                        gamma_tl = 0.80 if jump_tl > 0.012 else 0.38
                        self.timelike_cov_ema = (
                            gamma_tl * cov_inst + (1.0 - gamma_tl) * self.timelike_cov_ema
                        )

                if self.timelike_initialized:
                    D_active = self.D_st if self.space_time else self.D_data
                    data_recon = D_active @ np.where(active_gate, alpha_signed, 0.0)
                    unexplained_rate = np.maximum(0.0, (rates - self.r0) - data_recon)
                    p_tl = np.clip(self.timelike_cov_ema, self.p0, self.p_max)
                    w_tl = np.clip(np.log((1.0 - p_tl) / p_tl), self.w_min, self.w_max)
                    tl_gate = max(self.p0 + 0.014, 4.0 / max(len(syndromes), 1))
                    for local_i, edge_idx in enumerate(self.timelike_edge_indices):
                        u_det, v_det = self.timelike_pairs[local_i]
                        if (
                            p_tl[local_i] > tl_gate
                            and min(unexplained_rate[u_det], unexplained_rate[v_det]) > 0.010
                        ):
                            updated_weights[edge_idx] = min(
                                updated_weights[edge_idx], float(w_tl[local_i])
                            )
        else:
            edge_act = np.clip(self.projection_matrix @ np.maximum(0.0, action), 0.0, 1.0)
            delta_w = self.beta * edge_act
            updated_weights = np.clip(self.nominal_weights - delta_w, self.w_min, self.w_max)

        reweighted_matcher = pymatching.Matching()
        for idx, (u, v, data) in enumerate(self.raw_edges):
            w = float(updated_weights[idx])
            f = data["fault_ids"]
            if v is None:
                reweighted_matcher.add_boundary_edge(u, weight=w, fault_ids=f)
            else:
                reweighted_matcher.add_edge(u, v, weight=w, fault_ids=f)

        return reweighted_matcher

    def compute_self_supervised_reward(
        self,
        detector_firing_rates: np.ndarray,
        action: np.ndarray,
        precomputed_deconv: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> float:
        """
        Hardware-Native Label-Free Proxy Reward:
        Measures how accurately the modulated DEM error model explains the
        observed syndrome firing excess without requiring ground-truth logical flips.
        """
        obs_excess = (
            detector_firing_rates - self.r0
            if self.two_sided
            else np.maximum(0.0, detector_firing_rates - self.r0)
        )
        if precomputed_deconv is not None:
            p_hat, alpha_est = precomputed_deconv
        else:
            p_hat, alpha_est, _ = self.deconvolve_defect_probabilities(
                detector_firing_rates, advance_filter=False
            )
        alpha_signed = getattr(self, "_last_alpha_signed", alpha_est)
        active_gate = (np.abs(alpha_signed) > self.alpha_threshold) & (self.active_col_mask > 0.5)

        if not np.any(active_gate):
            return 0.0

        rl_gain = np.clip(1.0 + 0.45 * np.asarray(action, dtype=np.float64), 0.60, 1.45)
        alpha_vec = np.where(
            active_gate,
            ((p_hat - self.p0) / (self.p_cal - self.p0)) * rl_gain,
            0.0,
        )
        D_active = self.D_st if self.space_time else self.D_data
        reconstructed_excess = D_active @ alpha_vec
        unexplained_error = np.linalg.norm(obs_excess - reconstructed_excess)
        baseline_error = np.linalg.norm(obs_excess) + 1e-6

        explained_ratio = 1.0 - (unexplained_error / baseline_error)
        return float(np.clip(explained_ratio * 10.0, -5.0, 10.0))

    def step_window(
        self,
        syndromes: np.ndarray,
        action: np.ndarray,
    ) -> Tuple[pymatching.Matching, float, str]:
        """
        Stateful window update enforcing Confidence Gating and Rollback Watchdog.
        Returns (matcher, proxy_reward, status) where status in {'updated', 'hold', 'rollback'}.
        """
        rates = np.mean(syndromes, axis=0)
        obs_diff = (
            rates - self.r0 if self.two_sided else np.maximum(0.0, rates - self.r0)
        )

        # Operational Safeguard 1: Confidence Gating
        if float(np.linalg.norm(obs_diff)) < self.epsilon_floor:
            self.hold_count += 1
            self._update_temporal_filter(rates, window_size=len(syndromes))
            self.current_matcher = self.nominal_matcher
            return self.nominal_matcher, 0.0, "hold"

        self._last_deconv = None
        candidate_matcher = self.update_graph(
            action, detector_firing_rates=rates, advance_filter=True, syndromes=syndromes
        )
        reward = self.compute_self_supervised_reward(
            rates, action, precomputed_deconv=self._last_deconv
        )

        # Operational Safeguard 2: Rollback Watchdog
        if reward < self.rollback_reward_floor:
            self.rollback_count += 1
            self.ema_rates = self.r0.copy()
            self.prev_ema_rates = self.r0.copy()
            self.ema_initialized = False
            self.cusum_pos.fill(0.0)
            self.cusum_neg.fill(0.0)
            self.current_matcher = self.nominal_matcher
            return self.nominal_matcher, reward, "rollback"

        self.current_matcher = candidate_matcher
        return candidate_matcher, reward, "updated"

    def reset(self):
        """Reset temporal tracker and guardrails between independent runs."""
        self.ema_rates = self.r0.copy()
        self.prev_ema_rates = self.r0.copy()
        self.ema_initialized = False
        self.cusum_pos.fill(0.0)
        self.cusum_neg.fill(0.0)
        self.timelike_cov_ema.fill(0.0)
        self.timelike_initialized = False
        self.current_matcher = self.nominal_matcher
        self.hold_count = 0
        self.rollback_count = 0
        self.last_solver_iters = 1
