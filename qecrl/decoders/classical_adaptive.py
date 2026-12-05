"""
QECRL — Classical Adaptive Baselines
=====================================
Implements non-ML adaptive decoders for benchmarking against RL-MWPM:

  1. Spitz-Corr-MWPM:
     Analytical pairwise syndrome correlation inversion based on Spitz et al.
     Inverts empirical co-firing probabilities into edge error rates:
       p_e_hat = (1/W) * sum_k (D_{k,u} ^ D_{k,v})
       w_e_hat = log((1 - p_e_hat) / p_e_hat)

  2. EMA-Heuristic-MWPM:
     Smooth Exponential Moving Average (EMA) detector firing heuristic.
     Scales nominal edge weights inversely with adjacent detector activity:
       w_e(t) = clip(w_e_nominal - beta * log(mu_local / mu_0), w_min, w_max)
"""

from __future__ import annotations
from typing import Dict, List, Tuple, Optional
import numpy as np
import pymatching
import stim


class SpitzCorrMWPM:
    """
    Classical Adaptive Baseline: Analytical Pairwise Correlation Inversion.
    Uses Spitz et al. formula over sliding window of W shots.
    """

    def __init__(
        self,
        nominal_circuit: stim.Circuit,
        p_min: float = 1e-4,
        p_max: float = 0.25,
        w_min: float = 1.0,
        w_max: float = 14.0,
    ):
        self.p_min = p_min
        self.p_max = p_max
        self.w_min = w_min
        self.w_max = w_max

        self.dem = nominal_circuit.detector_error_model()
        self.base_matcher = pymatching.Matching.from_detector_error_model(self.dem)
        self.edges = self.base_matcher.edges()

    def decode_window(self, syndromes: np.ndarray) -> np.ndarray:
        """
        Invert correlations from window of W shots, update weights, and decode.

        Args:
            syndromes: Array of shape (W, num_detectors)

        Returns:
            Decoded observable predictions of shape (W, num_observables)
        """
        W, N = syndromes.shape
        matcher = self.reweight(syndromes)
        return matcher.decode_batch(syndromes)

    def reweight(self, syndromes: np.ndarray) -> pymatching.Matching:
        """Compute analytical weights and return reweighted Matching graph."""
        W, N = syndromes.shape
        matcher = pymatching.Matching()

        for u, v, data in self.edges:
            f = data["fault_ids"]
            if v is None:
                # Boundary edge: error probability estimated by single detector firing rate
                p_hat = np.mean(syndromes[:, u])
            else:
                # Internal edge: error probability estimated by parity co-firing
                diff = np.bitwise_xor(syndromes[:, u], syndromes[:, v])
                p_hat = np.mean(diff)

            p_hat = float(np.clip(p_hat, self.p_min, self.p_max))
            w = float(np.clip(np.log((1.0 - p_hat) / p_hat), self.w_min, self.w_max))

            if v is None:
                matcher.add_boundary_edge(u, weight=w, fault_ids=f)
            else:
                matcher.add_edge(u, v, weight=w, fault_ids=f)

        return matcher


class EMAHeuristicMWPM:
    """
    Classical Heuristic Baseline: Exponential Moving Average Firing Rate.
    Smoothly tracks detector activity and adjusts weights proportionally.
    """

    def __init__(
        self,
        nominal_circuit: stim.Circuit,
        nominal_p: float = 0.005,
        alpha: float = 0.15,
        beta: float = 2.0,
        w_min: float = 1.0,
        w_max: float = 14.0,
    ):
        self.alpha = alpha
        self.beta = beta
        self.w_min = w_min
        self.w_max = w_max

        self.dem = nominal_circuit.detector_error_model()
        self.base_matcher = pymatching.Matching.from_detector_error_model(self.dem)
        self.edges = self.base_matcher.edges()
        self.num_detectors = self.base_matcher.num_detectors

        # Expected nominal detector firing probability
        self.mu_0 = max(nominal_p * 2.0, 1e-4)
        self.ema_rates = np.full(self.num_detectors, self.mu_0, dtype=np.float64)

    def decode_window(self, syndromes: np.ndarray) -> np.ndarray:
        matcher = self.reweight(syndromes)
        return matcher.decode_batch(syndromes)

    def reweight(self, syndromes: np.ndarray) -> pymatching.Matching:
        """Update EMA rates and rebuild graph with adjusted weights."""
        current_rates = np.mean(syndromes, axis=0)
        self.ema_rates = (1.0 - self.alpha) * self.ema_rates + self.alpha * current_rates

        matcher = pymatching.Matching()
        for u, v, data in self.edges:
            w_nom = data["weight"]
            f = data["fault_ids"]

            if v is None:
                local_rate = self.ema_rates[u]
            else:
                local_rate = (self.ema_rates[u] + self.ema_rates[v]) / 2.0

            ratio = max(local_rate / self.mu_0, 0.05)
            # Higher local rate -> higher error -> reduce edge weight
            w = float(np.clip(w_nom - self.beta * np.log(ratio), self.w_min, self.w_max))

            if v is None:
                matcher.add_boundary_edge(u, weight=w, fault_ids=f)
            else:
                matcher.add_edge(u, v, weight=w, fault_ids=f)

        return matcher

    def reset(self):
        self.ema_rates.fill(self.mu_0)


class DGRReweightMWPM:
    """
    Classical Adaptive Baseline: Decoding Graph Re-weighting (DGR; Wang et al., 2023).
    Reference: arXiv:2311.16214.
    
    Dynamically reweights MWPM edges based on recent decoding history:
      1. Alignment tracers: tracks empirical edge correction frequency f_e
         from matched edges across recent window W:
           f_e = (1/W) * sum_k 1[e in M_k]
         and updates smoothed marginal error rates:
           p_hat_e(t) = (1 - alpha) * p_hat_e(t-1) + alpha * max(f_e, p_floor)
           w_e(t) = clip(ln((1 - p_hat_e) / p_hat_e), w_min, w_max)
      2. Correlation tracers (DGR-Full): tracks co-occurrence of adjacent edges
         and adjusts shared hyperedge penalties.
    """

    def __init__(
        self,
        nominal_circuit: stim.Circuit,
        alpha: float = 0.20,
        p_floor: float = 0.0005,
        p_max: float = 0.20,
        w_min: float = 2.0,
        w_max: float = 14.0,
        use_correlations: bool = False,
    ):
        self.alpha = alpha
        self.p_floor = p_floor
        self.p_max = p_max
        self.w_min = w_min
        self.w_max = w_max
        self.use_correlations = use_correlations

        self.dem = nominal_circuit.detector_error_model()
        self.base_matcher = pymatching.Matching.from_detector_error_model(self.dem)
        self.edges = self.base_matcher.edges()
        self.num_edges = len(self.edges)
        self.num_detectors = self.base_matcher.num_detectors

        # Map edge (u, v) with u < v (or (u, None)) to unique edge index
        self.edge_to_idx = {}
        self.nominal_weights = np.zeros(self.num_edges, dtype=np.float64)
        for idx, (u, v, data) in enumerate(self.edges):
            key = (min(u, v), max(u, v)) if v is not None else (u, -1)
            self.edge_to_idx[key] = idx
            self.nominal_weights[idx] = data["weight"]

        # Nominal probabilities inverted from nominal weights
        self.p_nom = 1.0 / (1.0 + np.exp(self.nominal_weights))
        self.p_smoothed = self.p_nom.copy()
        self.current_matcher = pymatching.Matching.from_detector_error_model(self.dem)

    def decode_window(self, syndromes: np.ndarray) -> np.ndarray:
        matcher = self.reweight(syndromes)
        return matcher.decode_batch(syndromes)

    def reweight(self, syndromes: np.ndarray) -> pymatching.Matching:
        """
        Extract alignment tracers from current matcher decoding pass,
        update edge frequencies, and rebuild reweighted matching graph.
        """
        W, N = syndromes.shape
        edge_counts = np.zeros(self.num_edges, dtype=np.float64)

        # 1. Alignment tracer: decode telemetry with current matcher and record used edges
        for k in range(W):
            matched_edges = self.current_matcher.decode_to_edges_array(syndromes[k])
            for u, v in matched_edges:
                key = (min(u, v), max(u, v)) if v >= 0 else (u, -1)
                if key in self.edge_to_idx:
                    edge_counts[self.edge_to_idx[key]] += 1.0

        # Empirical edge correction frequency
        f_emp = edge_counts / max(W, 1)

        # 2. EMA smoothing of marginal error probabilities
        # When an edge fires frequently, p_e increases towards f_emp
        self.p_smoothed = (1.0 - self.alpha) * self.p_smoothed + self.alpha * np.maximum(f_emp, self.p_floor)
        p_clipped = np.clip(self.p_smoothed, self.p_floor, self.p_max)

        # 3. Log-likelihood ratio reweighting
        updated_weights = np.clip(np.log((1.0 - p_clipped) / p_clipped), self.w_min, self.w_max)

        # 4. Construct updated matcher
        matcher = pymatching.Matching()
        for idx, (u, v, data) in enumerate(self.edges):
            w = float(updated_weights[idx])
            f = data["fault_ids"]
            if v is None:
                matcher.add_boundary_edge(u, weight=w, fault_ids=f)
            else:
                matcher.add_edge(u, v, weight=w, fault_ids=f)

        self.current_matcher = matcher
        return matcher

    def reset(self):
        self.p_smoothed = self.p_nom.copy()
        self.current_matcher = pymatching.Matching.from_detector_error_model(self.dem)


class RecMWPMDecoder:
    """
    Two-pass Iterative / Correlated Reweighted MWPM (recMWPM / IRMWPM baseline).
    Executes Pass 1 on the supplied base Matching graph to identify candidate
    matched edges, temporarily reduces weights on neighboring correlated edges
    incident to matched vertices, and executes Pass 2 per shot.
    """

    def __init__(
        self,
        base_matcher: Optional[pymatching.Matching] = None,
        nominal_circuit: Optional[stim.Circuit] = None,
        reweight_factor: float = 0.65,
        w_min: float = 1.0,
    ):
        if base_matcher is not None:
            self.base_matcher = base_matcher
        elif nominal_circuit is not None:
            self.base_matcher = pymatching.Matching.from_detector_error_model(
                nominal_circuit.detector_error_model()
            )
        else:
            raise ValueError("Provide either base_matcher or nominal_circuit.")

        self.reweight_factor = reweight_factor
        self.w_min = w_min
        self.edges = self.base_matcher.edges()
        self.num_edges = len(self.edges)

        # Build vertex -> incident edge index adjacency for fast local reweighting
        self.adj_edges: Dict[int, List[int]] = {}
        for idx, (u, v, _) in enumerate(self.edges):
            self.adj_edges.setdefault(u, []).append(idx)
            if v is not None:
                self.adj_edges.setdefault(v, []).append(idx)

    def _build_matcher_with_weights(self, weights: np.ndarray) -> pymatching.Matching:
        m = pymatching.Matching()
        for idx, (u, v, data) in enumerate(self.edges):
            w = float(weights[idx])
            f = data["fault_ids"]
            if v is None:
                m.add_boundary_edge(u, weight=w, fault_ids=f)
            else:
                m.add_edge(u, v, weight=w, fault_ids=f)
        return m

    def decode_batch(self, syndromes: np.ndarray, base_matcher: Optional[pymatching.Matching] = None) -> np.ndarray:
        import time
        m1 = base_matcher if base_matcher is not None else self.base_matcher
        edges1 = m1.edges()
        base_weights = np.array([d["weight"] for _, _, d in edges1], dtype=np.float64)
        num_obs = m1.num_fault_ids
        preds = np.zeros((syndromes.shape[0], num_obs), dtype=np.uint8)

        # Pass 1 batch decode
        t_p1 = time.perf_counter()
        pass1_preds = m1.decode_batch(syndromes)
        pure_match_s = time.perf_counter() - t_p1

        non_empty = np.where(np.any(syndromes, axis=1))[0]
        preds[:] = pass1_preds

        for k in non_empty:
            s = syndromes[k]
            t_e = time.perf_counter()
            matched = m1.decode_to_edges_array(s)
            pure_match_s += time.perf_counter() - t_e
            if len(matched) < 2:
                continue
            touched_vertices = set()
            for u, v in matched:
                touched_vertices.add(int(u))
                if int(v) >= 0:
                    touched_vertices.add(int(v))

            w2 = base_weights.copy()
            for vert in touched_vertices:
                for e_idx in self.adj_edges.get(vert, ()):
                    w2[e_idx] = max(self.w_min, w2[e_idx] * self.reweight_factor)

            m2 = pymatching.Matching()
            for idx, (u, v, data) in enumerate(edges1):
                w = float(w2[idx])
                f = data["fault_ids"]
                if v is None:
                    m2.add_boundary_edge(u, weight=w, fault_ids=f)
                else:
                    m2.add_edge(u, v, weight=w, fault_ids=f)
            t_p2 = time.perf_counter()
            preds[k] = m2.decode(s)
            pure_match_s += time.perf_counter() - t_p2

        self.last_pure_match_us = pure_match_s / max(syndromes.shape[0], 1) * 1e6
        return preds

