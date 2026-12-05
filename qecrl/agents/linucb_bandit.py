"""
QECRL — Contextual Bandit Meta-Controller (Fast LinUCB)
========================================================
High-performance LinUCB using Sherman-Morrison rank-1 updates to maintain
A_inv in O(d^2) time, eliminating matrix inversions during inference and training.
"""

from __future__ import annotations
from typing import Optional
import numpy as np


class LinUCBBanditAgent:
    """
    Optimized LinUCB Contextual Bandit with O(d^2) Sherman-Morrison updates.
    """

    def __init__(
        self,
        context_dim: int,
        action_dim: int,
        alpha: float = 0.35,
        ridge_lambda: float = 10.0,
        decay: float = 0.98,
    ):
        self.context_dim = context_dim
        self.action_dim = action_dim
        self.alpha = alpha
        self.ridge_lambda = ridge_lambda
        self.decay = decay

        # Maintain A_inv directly for each action dimension
        # Initial A = lambda * I -> A_inv = (1 / lambda) * I
        init_inv = np.eye(context_dim, dtype=np.float64) / ridge_lambda
        self.A_inv = np.array([init_inv.copy() for _ in range(action_dim)])
        self.b = np.zeros((action_dim, context_dim), dtype=np.float64)

    def reset(self, ridge_lambda: Optional[float] = None):
        lam = self.ridge_lambda if ridge_lambda is None else float(ridge_lambda)
        init_inv = np.eye(self.context_dim, dtype=np.float64) / lam
        self.A_inv[:] = init_inv[None, :, :]
        self.b.fill(0.0)

    def predict(self, context: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """
        Fast vectorized O(d^2) prediction for all action dimensions.
        """
        x_raw = context.astype(np.float64)
        norm = np.linalg.norm(x_raw)
        x = x_raw / max(norm, 1e-4)

        # Batched theta = A_inv @ b for all qubits: shape (action_dim, context_dim)
        theta = np.einsum('qij,qj->qi', self.A_inv, self.b)
        mean_pred = theta @ x  # shape (action_dim,)

        if not deterministic:
            # v = A_inv @ x: shape (action_dim, context_dim)
            v = np.einsum('qij,j->qi', self.A_inv, x)
            var = np.einsum('qi,i->q', v, x)
            ucb = self.alpha * np.sqrt(np.maximum(var, 1e-6))
            pred = mean_pred + ucb
        else:
            pred = mean_pred

        actions = np.tanh(pred).astype(np.float32)
        return np.clip(actions, -1.0, 1.0)

    def update(
        self,
        context: np.ndarray,
        action: np.ndarray,
        reward: float,
        active_mask: Optional[np.ndarray] = None,
    ):
        """
        Fast vectorized Sherman-Morrison rank-1 update of A_inv across all action dimensions:
          (gamma * A + x x^T)^(-1) = (1/gamma) * [ A_inv - (A_inv x x^T A_inv) / (gamma + x^T A_inv x) ]
        """
        x_raw = context.astype(np.float64)
        norm = np.linalg.norm(x_raw)
        x = x_raw / max(norm, 1e-4)
        gamma = self.decay
        action_f = np.asarray(action, dtype=np.float64)

        # Memory-safe in-place rank-1 update (avoids O(action_dim * d_x^2) temporary allocations)
        inv_gamma = 1.0 / gamma
        for q in range(self.action_dim):
            if active_mask is not None and not active_mask[q]:
                continue
            A_q = self.A_inv[q]
            v_q = A_q @ x
            denom_q = gamma + float(np.dot(x, v_q))
            A_q -= np.outer(v_q, v_q) / denom_q
            A_q *= inv_gamma
            self.b[q] = gamma * self.b[q] + (reward * action_f[q] * x)

    def save(self, filepath: str):
        np.savez(filepath, A_inv=self.A_inv, b=self.b)

    def load(self, filepath: str):
        data = np.load(filepath)
        self.A_inv = data["A_inv"]
        self.b = data["b"]


class LocalQuadraticBanditAgent:
    """
    Scalable O(N_q * d_loc^2) Local-Receptive-Field Contextual Quadratic Bandit.

    Models per-qubit local neighborhood reward as concave quadratic in action a in [-1, 1]:
      E[r_{t,q} | z_{t,q}, a] = (theta_{g(q)}^T z_{t,q}) * a - 0.5 * kappa * a^2
    where g(q) in {0: bulk_data, 1: boundary_data, 2: ancilla} pools experience across
    structurally equivalent qubits while retaining individualized per-qubit contexts z_{t,q}.
    """

    def __init__(
        self,
        local_dim: int = 10,
        qubit_roles: Optional[np.ndarray] = None,
        num_groups: int = 3,
        alpha: float = 0.25,
        kappa: float = 1.5,
        ridge_lambda: float = 15.0,
        decay: float = 0.98,
        seed: Optional[int] = None,
    ):
        self.local_dim = local_dim
        self.num_groups = num_groups
        self.qubit_roles = (
            np.asarray(qubit_roles, dtype=np.int32)
            if qubit_roles is not None
            else None
        )
        self.alpha = alpha
        self.kappa = kappa
        self.ridge_lambda = ridge_lambda
        self.decay = decay
        self.rng = np.random.default_rng(seed)

        init_inv = np.eye(local_dim, dtype=np.float64) / ridge_lambda
        self.A_inv = np.array([init_inv.copy() for _ in range(num_groups)])
        self.b = np.zeros((num_groups, local_dim), dtype=np.float64)

    def reset(self, ridge_lambda: Optional[float] = None, seed: Optional[int] = None):
        lam = self.ridge_lambda if ridge_lambda is None else float(ridge_lambda)
        init_inv = np.eye(self.local_dim, dtype=np.float64) / lam
        self.A_inv[:] = init_inv[None, :, :]
        self.b.fill(0.0)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def predict(
        self,
        local_contexts: np.ndarray,
        active_mask: Optional[np.ndarray] = None,
        deterministic: bool = False,
    ) -> np.ndarray:
        """
        Compute continuous per-qubit gain actions a_{t,q} in [-1, 1] in O(N_q * d_loc^2).
        Uses zero-mean symmetric Thompson exploration around theta^T z / kappa.
        """
        Z = np.asarray(local_contexts, dtype=np.float64)
        n_q = Z.shape[0]
        norms = np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-4)
        Z_norm = Z / norms

        roles = (
            self.qubit_roles
            if self.qubit_roles is not None
            else np.zeros(n_q, dtype=np.int32)
        )

        # Compute group weights theta_g = A_inv[g] @ b[g]
        theta_groups = np.einsum("gij,gj->gi", self.A_inv, self.b)  # (num_groups, d_loc)
        theta_q = theta_groups[roles]  # (n_q, d_loc)
        slope = np.einsum("qi,qi->q", theta_q, Z_norm)

        if not deterministic and self.alpha > 0.0:
            A_q = self.A_inv[roles]  # (n_q, d_loc, d_loc)
            v = np.einsum("qij,qj->qi", A_q, Z_norm)
            std = np.sqrt(np.maximum(np.einsum("qi,qi->q", v, Z_norm), 1e-6))
            xi = self.rng.normal(0.0, 1.0, size=n_q)
            slope = slope + self.alpha * xi * std

        actions = np.clip(slope / max(self.kappa, 1e-3), -1.0, 1.0)
        if active_mask is not None:
            actions = np.where(active_mask, actions, 0.0)
        return actions.astype(np.float32)

    def update(
        self,
        local_contexts: np.ndarray,
        action: np.ndarray,
        local_rewards: np.ndarray,
        active_mask: Optional[np.ndarray] = None,
    ):
        """
        Exact discounted Sherman-Morrison update for action-dependent quadratic ridge regression:
          A_g <- gamma * A_g + sum_{q in g} psi_{t,q} psi_{t,q}^T
          b_g <- gamma * b_g + sum_{q in g} y_{t,q} psi_{t,q}
        where psi_{t,q} = a_{t,q} z_{t,q} and y_{t,q} = r_{t,q} + 0.5 * kappa * a_{t,q}^2.
        """
        Z = np.asarray(local_contexts, dtype=np.float64)
        n_q = Z.shape[0]
        norms = np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-4)
        Z_norm = Z / norms
        act = np.asarray(action, dtype=np.float64)
        rew = np.asarray(local_rewards, dtype=np.float64)
        roles = (
            self.qubit_roles
            if self.qubit_roles is not None
            else np.zeros(n_q, dtype=np.int32)
        )

        # Apply forgetting factor once per group that has active non-zero actions
        for g in range(self.num_groups):
            in_g = (roles == g) & (np.abs(act) > 1e-4)
            if active_mask is not None:
                in_g = in_g & active_mask
            q_indices = np.where(in_g)[0]
            if len(q_indices) == 0:
                continue

            self.A_inv[g] /= self.decay
            self.b[g] *= self.decay
            A_inv_g = self.A_inv[g]

            for q in q_indices:
                a_q = act[q]
                psi = a_q * Z_norm[q]
                y_q = rew[q] + 0.5 * self.kappa * (a_q ** 2)
                v = A_inv_g @ psi
                denom = 1.0 + float(np.dot(psi, v))
                A_inv_g -= np.outer(v, v) / denom
                self.b[g] += y_q * psi

