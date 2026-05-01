"""
distributed_gpu.py  –  GPU-accelerated Distributed CS-CQRNN
=============================================================
Drop-in replacement for distributed.py using PyTorch tensors on GPU.
"""

import torch
import numpy as np
from typing import List
from model_gpu import CSCQRNN, DEVICE, DTYPE
from baselines_gpu import fit_cscqrnn


# ─────────────────────────────────────────────────────────────────────────────
# Worker
# ─────────────────────────────────────────────────────────────────────────────

class Worker:
    """One distributed machine: holds a local data shard on GPU."""
    def __init__(self, model: CSCQRNN, X: torch.Tensor, y: torch.Tensor):
        self.model = model
        self.X     = X       # already on GPU
        self.y     = y       # already on GPU
        self.N_k   = len(y)

    def gradient(self, theta: torch.Tensor) -> torch.Tensor:
        t = theta.detach().clone().requires_grad_(True)
        g = self.model.gradient(t, self.X, self.y)
        return g


def agg_grad(workers: List[Worker], theta: torch.Tensor) -> torch.Tensor:
    """∇L_N(θ) = (1/N) Σ_k N_k · ∇L_k(θ)."""
    N = sum(w.N_k for w in workers)
    total = torch.zeros_like(theta)
    for w in workers:
        total += w.N_k * w.gradient(theta)
    return total / N


# ─────────────────────────────────────────────────────────────────────────────
# Gradient-corrected warm-restart
# ─────────────────────────────────────────────────────────────────────────────

def surrogate_step(model: CSCQRNN,
                   Xp: torch.Tensor, yp: torch.Tensor,
                   theta: torch.Tensor,
                   gN: torch.Tensor,
                   step_scale: float = 0.05) -> torch.Tensor:
    gN_norm = gN.norm().item()
    if gN_norm < 1e-12:
        return theta

    alpha      = step_scale / gN_norm
    theta_warm = theta.detach() - alpha * gN

    return fit_cscqrnn(model, Xp, yp, theta_warm, maxiter=200)


# ─────────────────────────────────────────────────────────────────────────────
# Master node
# ─────────────────────────────────────────────────────────────────────────────

class Master:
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
        # mask is on CPU, indexing with boolean works on GPU tensors
        mask_t = torch.tensor(mask, device=DEVICE)
        return X[mask_t], y[mask_t]

    def _fit_pilot(self, Xp, yp, theta0):
        return fit_cscqrnn(self.model, Xp, yp, theta0, maxiter=1000)

    def fit(self, workers: List[Worker],
            X_all: torch.Tensor, y_all: torch.Tensor,
            theta0: torch.Tensor) -> 'Master':
        Xp, yp    = self._sample_pilot(X_all, y_all)
        theta_cur = self._fit_pilot(Xp, yp, theta0.detach().clone())

        for _ in range(self.T):
            gN        = agg_grad(workers, theta_cur)
            theta_cur = surrogate_step(self.model, Xp, yp, theta_cur, gN)

        self.theta_ = theta_cur
        return self

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        """Returns (N, K) predicted quantiles."""
        assert self.theta_ is not None, "Call fit() first."
        return self.model.forward(X, self.theta_)


# ─────────────────────────────────────────────────────────────────────────────
# Helper: partition data across M workers
# ─────────────────────────────────────────────────────────────────────────────

def make_workers(model: CSCQRNN, X: torch.Tensor, y: torch.Tensor,
                 K_w: int, strategy: str = 'sorted',
                 seed: int = 0) -> List[Worker]:
    """
    Partition (X, y) across K_w workers.  Data stays on GPU.

    strategy : 'random', 'sorted' (by X[:,0]), 'sum_sorted' (by Σ X_j)
    """
    N   = len(y)
    rng = np.random.default_rng(seed)

    # Compute permutation on CPU (argsort is fast on CPU for 1D)
    if strategy == 'random':
        perm = rng.permutation(N)
    elif strategy == 'sorted':
        perm = X[:, 0].cpu().numpy().argsort()
    elif strategy == 'sum_sorted':
        perm = X.sum(dim=1).cpu().numpy().argsort()
    else:
        raise ValueError(strategy)

    perm_t = torch.tensor(perm, device=DEVICE, dtype=torch.long)
    splits = torch.tensor_split(perm_t, K_w)

    return [Worker(model, X[idx], y[idx]) for idx in splits]
