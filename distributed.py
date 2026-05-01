"""
distributed.py  –  Distributed composite CS-QRNN (DCSCQRNN)
=============================================================
Implements Algorithm 2 adapted for the composite quantile loss.

The surrogate loss and gradient-corrected warm-restart are identical
in structure to the single-quantile case; only the model (CSCQRNN)
changes.
"""

import numpy as np
from scipy.optimize import minimize
from typing import List
from model import CSCQRNN


# ─────────────────────────────────────────────────────────────────────────────
# Worker
# ─────────────────────────────────────────────────────────────────────────────

class Worker:
    """One distributed machine: holds a local data shard."""
    def __init__(self, model: CSCQRNN, X, y):
        self.model = model
        self.X     = X
        self.y     = y
        self.N_k   = len(y)

    def gradient(self, theta: np.ndarray) -> np.ndarray:
        return self.model.gradient(theta, self.X, self.y)


def agg_grad(workers: List[Worker], theta: np.ndarray) -> np.ndarray:
    """∇L_N(θ) = (1/N) Σ_k N_k · ∇L_k(θ)."""
    N = sum(w.N_k for w in workers)
    return sum(w.N_k * w.gradient(theta) for w in workers) / N


# ─────────────────────────────────────────────────────────────────────────────
# Gradient-corrected warm-restart  (Algorithm 2)
# ─────────────────────────────────────────────────────────────────────────────

def surrogate_step(model: CSCQRNN,
                   Xp: np.ndarray, yp: np.ndarray,
                   theta: np.ndarray,
                   gN: np.ndarray,
                   step_scale: float = 0.05) -> np.ndarray:
    """
    One surrogate-update round.

    1. Compute normalised gradient step toward the full-data basin.
    2. Re-optimise pilot loss from the warm-start point.
    """
    gN_norm = np.linalg.norm(gN)
    if gN_norm < 1e-12:
        return theta

    alpha      = step_scale / gN_norm
    theta_warm = theta - alpha * gN

    res = minimize(
        fun=lambda t: model.loss(t, Xp, yp),
        jac=lambda t: model.gradient(t, Xp, yp),
        x0=theta_warm,
        method='L-BFGS-B',
        options={'maxiter': 200, 'ftol': 1e-12, 'gtol': 1e-7}
    )
    return res.x


# ─────────────────────────────────────────────────────────────────────────────
# Master node  –  Algorithm 2
# ─────────────────────────────────────────────────────────────────────────────

class Master:
    """
    Distributed CSCQRNN master node.

    Parameters
    ----------
    model       : shared CSCQRNN definition
    pilot_ratio : n/N  (0.01, 0.05, 0.10 in the paper)
    T           : surrogate rounds (T=1 achieves √N rate)
    seed        : controls pilot sampling
    """

    def __init__(self, model: CSCQRNN,
                 pilot_ratio: float = 0.05,
                 T: int = 1,
                 seed: int = 0):
        self.model       = model
        self.pilot_ratio = pilot_ratio
        self.T           = T
        self.seed        = seed
        self.theta_      = None

    def _sample_pilot(self, X, y):
        N   = len(y)
        rng = np.random.default_rng(self.seed + 100_003)
        mask = rng.uniform(size=N) < self.pilot_ratio
        if mask.sum() < 10:
            idx  = rng.choice(N, max(10, int(self.pilot_ratio * N)),
                               replace=False)
            mask = np.zeros(N, bool);  mask[idx] = True
        return X[mask], y[mask]

    def _fit_pilot(self, Xp, yp, theta0):
        res = minimize(
            fun=lambda t: self.model.loss(t, Xp, yp),
            jac=lambda t: self.model.gradient(t, Xp, yp),
            x0=theta0, method='L-BFGS-B',
            options={'maxiter': 1000, 'ftol': 1e-12, 'gtol': 1e-7}
        )
        return res.x

    def fit(self, workers: List[Worker],
            X_all: np.ndarray, y_all: np.ndarray,
            theta0: np.ndarray) -> 'Master':
        """
        Parameters
        ----------
        workers     : one Worker per distributed machine
        X_all, y_all: full dataset (used only for pilot sampling)
        theta0      : shared initial parameter vector
        """
        Xp, yp    = self._sample_pilot(X_all, y_all)
        theta_cur = self._fit_pilot(Xp, yp, theta0.copy())

        for _ in range(self.T):
            gN        = agg_grad(workers, theta_cur)
            theta_cur = surrogate_step(self.model, Xp, yp, theta_cur, gN)

        self.theta_ = theta_cur
        self.Xp_    = Xp
        self.yp_    = yp
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns (n, K) predicted quantiles."""
        assert self.theta_ is not None, "Call fit() first."
        return self.model.net.forward(X, self.theta_)


# ─────────────────────────────────────────────────────────────────────────────
# Helper: partition data across K_w workers
# ─────────────────────────────────────────────────────────────────────────────

def make_workers(model: CSCQRNN, X, y, K_w: int,
                 strategy: str = 'sorted',
                 seed: int = 0) -> List[Worker]:
    """
    Partition (X, y) across K_w workers.

    Parameters
    ----------
    K_w      : number of workers (distinct from K = number of quantile levels)
    strategy : 'random' IID, 'sorted' by X[:,0], 'sum_sorted' by Σ_j X_j,
               'block' sequential
    """
    N   = len(y)
    rng = np.random.default_rng(seed)
    if   strategy == 'random':     perm = rng.permutation(N)
    elif strategy == 'sorted':     perm = np.argsort(X[:, 0])
    elif strategy == 'sum_sorted': perm = np.argsort(X.sum(axis=1))
    elif strategy == 'block':      perm = np.arange(N)
    else: raise ValueError(strategy)
    return [Worker(model, X[idx], y[idx])
            for idx in np.array_split(perm, K_w)]
