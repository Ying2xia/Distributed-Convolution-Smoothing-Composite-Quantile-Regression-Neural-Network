"""
dgp.py  –  Data-generating processes for composite quantile regression
======================================================================
Three simulation examples, each paired with three error distributions.

    Example 1 (ex21) : Non-monotone univariate model  (p=1, heteroscedastic)
    Example 2 (ex22) : Additive nonlinear model       (p=2)
    Example 3 (ex23) : Complex nonlinear model         (p=2)

Each function returns (X, y, Q_true) where:
    X      : (N, p)  covariates
    y      : (N,)    response
    Q_true : (N, K)  oracle conditional quantiles for τ_k = k/(K+1)
"""

import numpy as np
from scipy.stats import norm as _norm, t as _t, chi2 as _chi2


# ─────────────────────────────────────────────────────────────────────────────
# Error distribution helpers
# ─────────────────────────────────────────────────────────────────────────────

def _q(tau: float, dist: str) -> float:
    """τ-th quantile of the error distribution."""
    if   dist == 'N01':    return float(_norm.ppf(tau))
    elif dist == 't3':     return float(_t.ppf(tau, df=3))
    elif dist == 'chi2_2': return float(_chi2.ppf(tau, df=2))
    raise ValueError(f"Unknown dist '{dist}'. Use 'N01', 't3', or 'chi2_2'.")


def _q_array(taus: np.ndarray, dist: str) -> np.ndarray:
    """Quantiles of the error distribution for an array of τ values."""
    return np.array([_q(float(t), dist) for t in taus])


def _draw(N: int, dist: str, rng: np.random.Generator) -> np.ndarray:
    """Draw N i.i.d. samples from the error distribution."""
    if   dist == 'N01':    return rng.standard_normal(N)
    elif dist == 't3':     return rng.standard_t(df=3, size=N)
    elif dist == 'chi2_2': return rng.chisquare(df=2, size=N)
    raise ValueError(f"Unknown dist '{dist}'.")


# ─────────────────────────────────────────────────────────────────────────────
# Example 1: submission equation (58), sigma(x)=(1+0.2*x)/5.
# ─────────────────────────────────────────────────────────────────────────────

def gen_ex21(N: int, taus: np.ndarray, dist: str,
             rng: np.random.Generator):
    """
    Example 1: non-monotone univariate, p=1 (heteroscedastic).

        Y = (1 - X + 2X²)·exp(-X²) + sigma(X)*ε
        X ~ U(-4, 4)

    Q_{τ_k}(Y|X) = m(X) + sigma(X)*Q_{τ_k}(ε)
    """
    x   = rng.uniform(-4.0, 4.0, N)
    m   = (1.0 - x + 2.0 * x ** 2) * np.exp(-x ** 2)
    eps = _draw(N, dist, rng)
    sigma = (1.0 + 0.2*x)/5.0
    y   = m + sigma*eps
    q_eps = _q_array(taus, dist)                    # (K,)
    Q   = m[:, None] + sigma[:, None]*q_eps[None, :] # (N, K)
    return x[:, None], y, Q                         # X: (N, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Example 2  –  Additive nonlinear model  (p = 2)
# ─────────────────────────────────────────────────────────────────────────────

def gen_ex22(N: int, taus: np.ndarray, dist: str,
             rng: np.random.Generator):
    """
    Example 2 – additive nonlinear, p=2.

        Y = sin(π X₁) + sin(π X₂) + ε
        X₁, X₂ ~ U(0, 1) i.i.d.

    Q_{τ_k}(Y|X) = sin(π X₁) + sin(π X₂) + Q_{τ_k}(ε)
    """
    X1  = rng.uniform(0.0, 1.0, N)
    X2  = rng.uniform(0.0, 1.0, N)
    X   = np.stack([X1, X2], axis=1)               # (N, 2)
    m   = np.sin(np.pi * X1) + np.sin(np.pi * X2)
    eps = _draw(N, dist, rng)
    y   = m + eps
    q_eps = _q_array(taus, dist)                    # (K,)
    Q   = m[:, None] + q_eps[None, :]               # (N, K)
    return X, y, Q


# ─────────────────────────────────────────────────────────────────────────────
# Example 3  –  Complex nonlinear model  (p = 2)
# ─────────────────────────────────────────────────────────────────────────────

def gen_ex23(N: int, taus: np.ndarray, dist: str,
             rng: np.random.Generator):
    """
    Example 3 – complex nonlinear, p=2.

        Y = 40·exp{-8[(X₁-0.5)²+(X₂-0.7)²]}
              × exp{-8[(X₁-0.2)²+(X₂-0.5)²]}
              + exp{-8[(X₁-0.7)²+(X₂-0.2)²]} + ε
        X₁, X₂ ~ U(0, 1) i.i.d.

    Q_{τ_k}(Y|X) = m(X) + Q_{τ_k}(ε)
    """
    X1  = rng.uniform(0.0, 1.0, N)
    X2  = rng.uniform(0.0, 1.0, N)
    X   = np.stack([X1, X2], axis=1)               # (N, 2)

    def _g(a1, a2):
        return np.exp(-8.0 * ((X1 - a1) ** 2 + (X2 - a2) ** 2))

    m   = 40.0 * _g(0.5, 0.7) * _g(0.2, 0.5) + _g(0.7, 0.2)
    eps = _draw(N, dist, rng)
    y   = m + eps
    q_eps = _q_array(taus, dist)                    # (K,)
    Q   = m[:, None] + q_eps[None, :]               # (N, K)
    return X, y, Q


# ─────────────────────────────────────────────────────────────────────────────
# Registry  –  name → (generator_fn, p)
# ─────────────────────────────────────────────────────────────────────────────

GEN = {
    'ex21': (gen_ex21, 1),   # Example 1: non-monotone univariate, p=1
    'ex22': (gen_ex22, 2),   # Example 2: additive nonlinear,      p=2
    'ex23': (gen_ex23, 2),   # Example 3: complex nonlinear,       p=2
}

