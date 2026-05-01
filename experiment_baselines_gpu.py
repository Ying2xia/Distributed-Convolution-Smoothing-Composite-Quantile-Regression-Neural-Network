"""
experiment_baselines_gpu.py  –  Missing baselines for Chapter 4 tables
=======================================================================
Runs centralized (full-data) methods that are STRATEGY-INDEPENDENT:

  CS-CQRNN_3   :  composite CS-QRNN, K=3, τ = {0.25, 0.50, 0.75}
  CS-CQRNN_5   :  composite CS-QRNN, K=5, τ = {1/6, …, 5/6}
  CS-QRNN      :  single-quantile Gaussian-smoothed QRNN, τ = 0.1, 0.5, 0.9
  QRNN         :  single-quantile Huber-smoothed QRNN,    τ = 0.1, 0.5, 0.9

These fill the remaining columns in Tables 1–3 of the paper.
Since they are centralized, results are identical across strategies
and only need to be computed once per (scenario, dist, rep).

Metrics:
  Composite (K=3,5):  MAE/RMSE averaged over K quantile levels
  Single-quantile:    MAE/RMSE at each individual τ

CSV output: one file per scenario, e.g. ex21_baselines.csv

Usage
-----
  python experiment_baselines_gpu.py                          # everything
  python experiment_baselines_gpu.py --scenario ex21 --dist N01
  python experiment_baselines_gpu.py --reps 1000 --N 200000
"""

import sys, time, argparse, csv, os
import numpy as np
import torch

from model_gpu        import CSCQRNN, DEVICE, DTYPE, to_gpu
from model_single_gpu import SingleQRNN, fit_single
from baselines_gpu    import fit_cscqrnn
from dgp              import GEN


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

K_COMPOSITE  = [3, 5]                     # CS-CQRNN_{K}
TAUS_SINGLE  = [0.1, 0.5, 0.9]           # CS-QRNN and QRNN
ALL_DIST     = ['N01', 't3', 'chi2_2']
DNAME        = {'N01': 'N(0,1)', 't3': 't(3)', 'chi2_2': 'chi2(2)'}
SNAME        = {
    'ex21': 'Example 1 (p=1, non-monotone)',
    'ex22': 'Example 2 (p=2, additive)',
    'ex23': 'Example 3 (p=2, complex)',
}


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def composite_mae(Q_true, Y_pred):
    """Q_true, Y_pred: (N, K) on GPU."""
    K = Q_true.shape[1]
    return float(torch.mean(torch.stack(
        [torch.mean(torch.abs(Q_true[:, k] - Y_pred[:, k]))
         for k in range(K)])).item())

def composite_rmse(Q_true, Y_pred):
    K = Q_true.shape[1]
    return float(torch.mean(torch.stack(
        [torch.sqrt(torch.mean((Q_true[:, k] - Y_pred[:, k]) ** 2))
         for k in range(K)])).item())

def single_mae(q_true, y_pred):
    """q_true, y_pred: (N,) on GPU."""
    return float(torch.mean(torch.abs(q_true - y_pred)).item())

def single_rmse(q_true, y_pred):
    return float(torch.sqrt(torch.mean((q_true - y_pred) ** 2)).item())


# ─────────────────────────────────────────────────────────────────────────────
# Progress bar
# ─────────────────────────────────────────────────────────────────────────────

class ProgressBar:
    def __init__(self, total, width=45):
        self.total, self.width, self.current = total, width, 0
        self.t_start = time.time()

    def update(self, n=1, suffix=""):
        self.current = min(self.current + n, self.total)
        frac    = self.current / max(self.total, 1)
        filled  = int(self.width * frac)
        bar     = "█" * filled + "░" * (self.width - filled)
        elapsed = time.time() - self.t_start
        eta     = (elapsed / frac - elapsed) if frac > 0 else 0
        import shutil
        cols = shutil.get_terminal_size((120, 24)).columns
        line = (f"\r  [{bar}] {frac*100:5.1f}%  "
                f"{self.current}/{self.total}  "
                f"{_fmt(elapsed)} / {_fmt(eta)}  {suffix}")
        print(line[:cols], end="", flush=True)
        if self.current >= self.total:
            print()

def _fmt(s):
    s = int(s)
    if s < 60:   return f"{s}s"
    if s < 3600: return f"{s//60}m{s%60:02d}s"
    return f"{s//3600}h{(s%3600)//60:02d}m"


# ─────────────────────────────────────────────────────────────────────────────
# One replicate: fit 8 models, return all metrics
# ─────────────────────────────────────────────────────────────────────────────

def run_one_rep(scenario, dist, N, N_test, J, h, lam, seed):
    """
    Fit CS-CQRNN_3, CS-CQRNN_5, CS-QRNN×3, QRNN×3 for one replicate.

    Training data (X, y) are generated once and reused across all models,
    since the DGP produces identical X, y for any taus (oracle Q differs).
    """
    gen_fn, p = GEN[scenario]
    out = {}

    # ── Generate train / test data ONCE ───────────────────────────────────
    # Use any taus for data generation; X, y are taus-independent.
    dummy_taus = np.array([0.5])
    X_tr_np, y_tr_np, _ = gen_fn(N,      dummy_taus, dist, np.random.default_rng(seed))
    X_te_np, _,       _ = gen_fn(N_test, dummy_taus, dist, np.random.default_rng(seed + 1_000_000))

    X_tr = to_gpu(X_tr_np)
    y_tr = to_gpu(y_tr_np)
    X_te = to_gpu(X_te_np)

    # ── CS-CQRNN at K=3 and K=5 ──────────────────────────────────────────
    for K_q in K_COMPOSITE:
        taus_np = np.array([k / (K_q + 1) for k in range(1, K_q + 1)])

        # Oracle quantiles for this K (test set only, cheap)
        _, _, Q_np = gen_fn(N_test, taus_np, dist,
                            np.random.default_rng(seed + 1_000_000))
        Q = to_gpu(Q_np)

        model  = CSCQRNN(p, J, K_q, h, lam)
        theta0 = model.init_theta(seed + 2_000_000)
        th     = fit_cscqrnn(model, X_tr, y_tr, theta0)
        Y_pred = model.forward(X_te, th)

        out[f'mae_k{K_q}']  = composite_mae(Q, Y_pred)
        out[f'rmse_k{K_q}'] = composite_rmse(Q, Y_pred)

        del Q, Y_pred, th, theta0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── Single-quantile models at each τ ──────────────────────────────────
    for tau in TAUS_SINGLE:
        taus_np = np.array([tau])

        _, _, Q_np = gen_fn(N_test, taus_np, dist,
                            np.random.default_rng(seed + 1_000_000))
        q_true = to_gpu(Q_np[:, 0])

        tau_tag = str(tau).replace('.', '')

        for kernel, label in [('gaussian', 'cs'), ('huber', 'qrnn')]:
            model  = SingleQRNN(p, J, tau=tau, h=h, lam=lam, kernel=kernel)
            theta0 = model.init_theta(seed + 3_000_000)
            th     = fit_single(model, X_tr, y_tr, theta0)
            y_pred = model.forward(X_te, th)

            out[f'mae_{label}_{tau_tag}']  = single_mae(q_true, y_pred)
            out[f'rmse_{label}_{tau_tag}'] = single_rmse(q_true, y_pred)

            del th, theta0, y_pred

        del q_true
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Free main data tensors
    del X_tr, y_tr, X_te
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return out


# ─────────────────────────────────────────────────────────────────────────────
# Column keys for CSV / accumulation
# ─────────────────────────────────────────────────────────────────────────────

def _all_keys():
    keys = []
    for K_q in K_COMPOSITE:
        keys += [f'mae_k{K_q}', f'rmse_k{K_q}']
    for tau in TAUS_SINGLE:
        tag = str(tau).replace('.', '')
        for lbl in ['cs', 'qrnn']:
            keys += [f'mae_{lbl}_{tag}', f'rmse_{lbl}_{tag}']
    return keys

ALL_KEYS = _all_keys()


# ─────────────────────────────────────────────────────────────────────────────
# Full experiment runner
# ─────────────────────────────────────────────────────────────────────────────

def run_all(scenarios=None, dists=None,
            n_reps=10, N=200_000, N_test=2_000,
            J=10, h=0.1, lam=0.01, out_dir='.'):

    scenarios = scenarios or list(GEN.keys())
    dists     = dists     or ALL_DIST
    os.makedirs(out_dir, exist_ok=True)

    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("  ⚠ No CUDA GPU — running on CPU")

    total = len(scenarios) * len(dists) * n_reps
    bar   = ProgressBar(total=total)

    for sc in scenarios:
        _, p = GEN[sc]
        print(f"\n{'═'*70}")
        print(f"  {SNAME[sc]} (p={p}) | N={N}  J={J}  h={h}  λ={lam}  reps={n_reps}")
        print(f"  Models: CS-CQRNN({','.join(str(k) for k in K_COMPOSITE)})"
              f"  CS-QRNN({','.join(str(t) for t in TAUS_SINGLE)})"
              f"  QRNN({','.join(str(t) for t in TAUS_SINGLE)})")
        print(f"{'═'*70}")

        sc_raw_rows = []
        accum = {k: [] for k in ALL_KEYS}

        for dist in dists:
            print(f"\n  ▶ {DNAME[dist]}", flush=True)

            for rep in range(n_reps):
                bar.update(0, suffix=f"{sc} {DNAME[dist]} rep {rep+1}/{n_reps}")

                row = run_one_rep(sc, dist, N, N_test, J, h, lam, seed=rep)
                row['dist'] = dist
                row['rep']  = rep + 1
                sc_raw_rows.append(row)

                for k in ALL_KEYS:
                    accum[k].append(row[k])

                bar.update(1, suffix=f"{sc} {DNAME[dist]} rep {rep+1}/{n_reps}")

            # Print summary for this dist
            print(f"\n    {'Model':<20}  {'MAE':>10}  {'RMSE':>10}")
            print(f"    {'─'*44}")
            for K_q in K_COMPOSITE:
                print(f"    CS-CQRNN_{K_q:<13}  "
                      f"{np.mean(accum[f'mae_k{K_q}']):10.4f}  "
                      f"{np.mean(accum[f'rmse_k{K_q}']):10.4f}")
            for tau in TAUS_SINGLE:
                tag = str(tau).replace('.', '')
                print(f"    CS-QRNN  τ={tau:<9}  "
                      f"{np.mean(accum[f'mae_cs_{tag}']):10.4f}  "
                      f"{np.mean(accum[f'rmse_cs_{tag}']):10.4f}")
                print(f"    QRNN     τ={tau:<9}  "
                      f"{np.mean(accum[f'mae_qrnn_{tag}']):10.4f}  "
                      f"{np.mean(accum[f'rmse_qrnn_{tag}']):10.4f}")

        # Save CSV
        fieldnames = ['dist', 'rep'] + ALL_KEYS
        csv_path = os.path.join(out_dir, f"{sc}_baselines.csv")
        with open(csv_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            w.writeheader()
            for row in sc_raw_rows:
                w.writerow({k: (round(v, 6) if isinstance(v, float) else v)
                            for k, v in row.items()})
        print(f"\n  Saved → {csv_path}  ({len(sc_raw_rows)} rows)")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    ap = argparse.ArgumentParser(
        description='GPU baseline experiments: CS-CQRNN(K=3,5), CS-QRNN, QRNN')
    ap.add_argument('--scenario', choices=['ex21', 'ex22', 'ex23'], default=None)
    ap.add_argument('--dist',     choices=['N01', 't3', 'chi2_2'], default=None)
    ap.add_argument('--reps', type=int, default=10)
    ap.add_argument('--N',    type=int, default=200_000)
    ap.add_argument('--J',    type=int, default=10)
    ap.add_argument('--out',  default='.', help='Output directory for CSV')
    args = ap.parse_args()

    run_all(
        scenarios = [args.scenario] if args.scenario else None,
        dists     = [args.dist]     if args.dist     else None,
        n_reps=args.reps, N=args.N, N_test=2_000,
        J=args.J, h=0.1, lam=0.01,
        out_dir=args.out,
    )
