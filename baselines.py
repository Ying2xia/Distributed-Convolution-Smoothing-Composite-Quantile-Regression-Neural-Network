"""
baselines.py  –  Full-data and baseline fitting routines
=========================================================
  fit_cscqrnn : full-data composite CS-QRNN fitting
  fit_csl     : communication-efficient surrogate likelihood (CSL)
"""

import numpy as np
from scipy.optimize import minimize
from model import CSCQRNN


# ─────────────────────────────────────────────────────────────────────────────
# CS-CQRNN full data
# ─────────────────────────────────────────────────────────────────────────────

def fit_cscqrnn(model: CSCQRNN, X, y, theta0, maxiter=2000):
    """Minimise the regularised composite CS-CQRNN loss on the full dataset."""
    res = minimize(
        fun=lambda t: model.loss(t, X, y),
        jac=lambda t: model.gradient(t, X, y),
        x0=theta0, method='L-BFGS-B',
        options={'maxiter': maxiter, 'ftol': 1e-12, 'gtol': 1e-7})
    return res.x


# ─────────────────────────────────────────────────────────────────────────────
# CSL  –  Communication-efficient Surrogate Likelihood (Jordan et al. 2019)
# ─────────────────────────────────────────────────────────────────────────────

def fit_csl(model: CSCQRNN,
            workers,
            theta0: np.ndarray,
            maxiter: int = 2000) -> np.ndarray:
    """
    Communication-efficient surrogate likelihood estimator (Jordan et al. 2019).

    Unlike DCS-CQRNN, which uses a randomly selected pilot sample for the
    higher-order terms, CSL uses the first worker's local data.  This makes
    CSL sensitive to non-random data partitioning because the local Hessian
    may differ substantially from the global Hessian.

    Algorithm  (one-step Newton with Tikhonov damping)
    --------------------------------------------------
    1. Fit theta_1 on the first worker's local data.
    2. Compute  H_1 = Hessian_L1(theta_1)    (local Hessian on worker 1).
    3. Compute  g_N = grad_LN(theta_1)        (aggregated global gradient).
    4. Update   theta_CSL = theta_1 - (H_1 + mu*I)^{-1} g_N

    Damping mu = 0.01 * tr(H_1)/d ensures numerical stability without
    over-regularising.  Under random storage the local Hessian
    approximates the global curvature and the correction is small;
    under non-random storage the biased Hessian degrades performance.

    Parameters
    ----------
    model   : CSCQRNN model instance
    workers : list of Worker objects (from distributed.py)
    theta0  : initial parameter vector for the local fit
    maxiter : maximum iterations for L-BFGS-B (local fit step)

    Returns
    -------
    theta_csl : estimated parameter vector
    """
    w1 = workers[0]

    # Step 1: fit on first worker's local data
    res_local = minimize(
        fun=lambda t: model.loss(t, w1.X, w1.y),
        jac=lambda t: model.gradient(t, w1.X, w1.y),
        x0=theta0.copy(), method='L-BFGS-B',
        options={'maxiter': maxiter, 'ftol': 1e-12, 'gtol': 1e-7})
    theta1 = res_local.x

    # Step 2: local Hessian at theta_1
    H1 = model.hessian(theta1, w1.X, w1.y)

    # Step 3: aggregated global gradient at theta_1
    N_total = sum(w.N_k for w in workers)
    grad_global = sum(w.N_k * w.gradient(theta1) for w in workers) / N_total

    # Step 4: Tikhonov-regularised Newton step
    d = len(theta1)
    mu = 0.01 * np.trace(H1) / d
    mu = max(mu, 1e-8)                       # safeguard
    H1_damped = H1 + mu * np.eye(d)

    try:
        delta = np.linalg.solve(H1_damped, grad_global)
    except np.linalg.LinAlgError:
        delta = np.linalg.lstsq(H1_damped, grad_global, rcond=None)[0]

    theta_csl = theta1 - delta
    return theta_csl
