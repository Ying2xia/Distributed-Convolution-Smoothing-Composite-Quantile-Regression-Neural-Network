"""
baselines_gpu.py  –  GPU-accelerated fitting routines
======================================================
  fit_cscqrnn : full-data CS-CQRNN via torch.optim.LBFGS
  fit_csl     : communication-efficient surrogate likelihood
"""

import torch
import numpy as np
from model_gpu import CSCQRNN, DEVICE, DTYPE


# ─────────────────────────────────────────────────────────────────────────────
# L-BFGS fitting on GPU
# ─────────────────────────────────────────────────────────────────────────────

def fit_cscqrnn(model: CSCQRNN, X, y, theta0,
                maxiter: int = 2000, tol: float = 1e-7) -> torch.Tensor:
    """
    Minimise the regularised composite CS-CQRNN loss on the full dataset.

    Uses PyTorch L-BFGS with strong Wolfe line search.
    All computation stays on GPU; no CPU round-trips per iteration.
    """
    theta = theta0.detach().clone().requires_grad_(True)

    optimizer = torch.optim.LBFGS(
        [theta],
        max_iter=1,              # we control the outer loop
        history_size=20,
        line_search_fn='strong_wolfe',
        tolerance_grad=tol,
        tolerance_change=1e-12,
    )

    prev_loss = float('inf')
    for step in range(maxiter):
        def closure():
            optimizer.zero_grad()
            loss = model.loss(theta, X, y)
            loss.backward()
            return loss

        loss = optimizer.step(closure)
        loss_val = loss.item()

        # Convergence check
        if theta.grad is not None:
            grad_norm = theta.grad.norm().item()
            if grad_norm < tol:
                break
        if abs(prev_loss - loss_val) < 1e-12:
            break
        prev_loss = loss_val

    return theta.detach()


# ─────────────────────────────────────────────────────────────────────────────
# CSL  –  Communication-efficient Surrogate Likelihood (Jordan et al. 2019)
# ─────────────────────────────────────────────────────────────────────────────

def fit_csl(model: CSCQRNN,
            workers,
            theta0: torch.Tensor,
            maxiter: int = 2000) -> torch.Tensor:
    """
    CSL estimator: fit on worker 1, then one-step Newton with global gradient.

    GPU-accelerated Hessian computation via torch.autograd.functional.hessian.
    """
    w1 = workers[0]

    # Step 1: fit on first worker's local data
    theta1 = fit_cscqrnn(model, w1.X, w1.y, theta0, maxiter=maxiter)

    # Step 2: local Hessian at θ̂₁ via autograd
    theta1_h = theta1.detach().clone().requires_grad_(True)
    H1 = model.hessian(theta1_h, w1.X, w1.y)

    # Step 3: aggregated global gradient at θ̂₁
    N_total = sum(w.N_k for w in workers)
    theta1_g = theta1.detach().clone().requires_grad_(True)
    grad_global = torch.zeros_like(theta1_g)
    for w in workers:
        g = model.gradient(theta1_g, w.X, w.y)
        grad_global += (w.N_k / N_total) * g
        if theta1_g.grad is not None:
            theta1_g.grad.zero_()

    # Step 4: Tikhonov-regularised Newton step
    d = len(theta1)
    mu = 0.01 * torch.trace(H1).item() / d
    mu = max(mu, 1e-8)
    H1_damped = H1 + mu * torch.eye(d, dtype=DTYPE, device=DEVICE)

    delta = torch.linalg.solve(H1_damped, grad_global)
    theta_csl = theta1.detach() - delta

    return theta_csl
