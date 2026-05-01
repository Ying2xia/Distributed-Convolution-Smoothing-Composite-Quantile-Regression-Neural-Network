"""
experiment_gpu.py  –  GPU-accelerated experiments for CS-CQRNN / DCS-CQRNN / CSL
==================================================================================
Drop-in replacement for experiment.py, running on a single NVIDIA GPU.

Key differences from the CPU version:
  1. All tensor ops on GPU via PyTorch (loss+grad: ~20ms vs ~1000ms)
  2. Sequential execution (single GPU, no multiprocessing)
  3. CS-CQRNN fit computed once per (scenario, dist, rep), reused across strategies
  4. Autograd replaces hand-coded gradients (less code, same correctness)

Estimated wall time for the full paper experiment:
  CPU (8 cores, NumPy):    ~58 days
  GPU (RTX 4090, PyTorch): ~5-9 days

Usage
-----
  python experiment_gpu.py                         # all scenarios, all dists
  python experiment_gpu.py --scenario ex21 --dist N01
  python experiment_gpu.py --scenario ex21 --strategy S1
  python experiment_gpu.py --reps 1000 --N 200000
"""

import sys, time, argparse, csv, os
import numpy as np
import torch

from model_gpu       import CSCQRNN, DEVICE, DTYPE, to_gpu, to_cpu
from dgp             import GEN
from distributed_gpu import Master, make_workers
from baselines_gpu   import fit_cscqrnn, fit_csl


# ─────────────────────────────────────────────────────────────────────────────
# Strategy mapping
# ─────────────────────────────────────────────────────────────────────────────

STRATEGIES = {
    'S1': 'random',
    'S2': 'sum_sorted',
    'S3': 'sorted',
}
STRAT_NAME = {
    'S1': 'Strategy 1 (random)',
    'S2': 'Strategy 2 (sum-sorted)',
    'S3': 'Strategy 3 (X₁-sorted)',
}


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def composite_mae(Q_true, Y_pred):
    """Q_true, Y_pred: (N, K) tensors on GPU."""
    K = Q_true.shape[1]
    return float(torch.mean(torch.stack(
        [torch.mean(torch.abs(Q_true[:, k] - Y_pred[:, k]))
         for k in range(K)])).item())

def composite_rmse(Q_true, Y_pred):
    K = Q_true.shape[1]
    return float(torch.mean(torch.stack(
        [torch.sqrt(torch.mean((Q_true[:, k] - Y_pred[:, k]) ** 2))
         for k in range(K)])).item())


# ─────────────────────────────────────────────────────────────────────────────
# Progress bar
# ─────────────────────────────────────────────────────────────────────────────

class ProgressBar:
    def __init__(self, total: int, width: int = 45):
        self.total, self.width = total, width
        self.current = 0
        self.t_start = time.time()

    def update(self, n=1, suffix=""):
        self.current = min(self.current + n, self.total)
        frac    = self.current / max(self.total, 1)
        filled  = int(self.width * frac)
        bar     = "█" * filled + "░" * (self.width - filled)
        elapsed = time.time() - self.t_start
        eta_s   = (elapsed / frac - elapsed) if frac > 0 else 0
        import shutil
        cols = shutil.get_terminal_size((120, 24)).columns
        line = (f"\r  [{bar}] {frac*100:5.1f}%"
                f"  {self.current}/{self.total}"
                f"  {_fmt(elapsed)} / {_fmt(eta_s)}"
                f"  {suffix}")
        print(line[:cols], end="", flush=True)
        if self.current >= self.total:
            print()

def _fmt(s):
    s = int(s)
    if s < 60:   return f"{s}s"
    if s < 3600: return f"{s//60}m{s%60:02d}s"
    return f"{s//3600}h{(s%3600)//60:02d}m"


# ─────────────────────────────────────────────────────────────────────────────
# Generate data and move to GPU
# ─────────────────────────────────────────────────────────────────────────────

def gen_data_gpu(scenario, dist, N, K_q, seed):
    """Generate data on CPU (NumPy RNG), transfer to GPU once."""
    gen_fn, p = GEN[scenario]
    taus = np.array([k / (K_q + 1) for k in range(1, K_q + 1)])
    X_np, y_np, Q_np = gen_fn(N, taus, dist, np.random.default_rng(seed))
    return to_gpu(X_np), to_gpu(y_np), to_gpu(Q_np), p


# ─────────────────────────────────────────────────────────────────────────────
# Single replicate for one (scenario, dist)
# ─────────────────────────────────────────────────────────────────────────────

PILOTS = [0.01, 0.05, 0.10]
COLS   = [int(p * 100) for p in PILOTS]


def run_one_rep(scenario, dist, strategies, N, N_test, K_q, K_w,
                J, h, lam, T, seed):
    """
    Run one replicate.  CS-CQRNN is fitted once (strategy-independent)
    and reused across strategies.  Returns dict keyed by strategy.
    """
    gen_fn, p = GEN[scenario]
    taus_np = np.array([k / (K_q + 1) for k in range(1, K_q + 1)])

    # Generate data on CPU, transfer to GPU
    X_tr, y_tr, _, _ = gen_data_gpu(scenario, dist, N,      K_q, seed)
    X_te, _,   Q, _  = gen_data_gpu(scenario, dist, N_test, K_q, seed + 1_000_000)

    model  = CSCQRNN(p, J, K_q, h, lam)
    theta0 = model.init_theta(seed + 2_000_000)

    # ── Centralized CS-CQRNN (once, shared across strategies) ──
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t0 = time.perf_counter()
    th_full = fit_cscqrnn(model, X_tr, y_tr, theta0)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t_full = time.perf_counter() - t0

    Y_full = model.forward(X_te, th_full)
    mae_cs  = composite_mae(Q, Y_full)
    rmse_cs = composite_rmse(Q, Y_full)

    results = {}
    for strat_key in strategies:
        strategy_code = STRATEGIES[strat_key]
        workers = make_workers(model, X_tr, y_tr, K_w,
                               strategy=strategy_code, seed=seed)

        row = dict(mae_cs=mae_cs, rmse_cs=rmse_cs)

        # ── DCS-CQRNN at each pilot ratio ──
        for pr in PILOTS:
            tag = int(pr * 100)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            t0 = time.perf_counter()
            master = Master(model, pilot_ratio=pr, T=T, seed=seed)
            master.fit(workers, X_tr, y_tr, theta0.detach().clone())
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            t_dcs = time.perf_counter() - t0

            Y_dcs = master.predict(X_te)
            row[f'mae_dcs_{tag}']  = composite_mae(Q, Y_dcs)
            row[f'rmse_dcs_{tag}'] = composite_rmse(Q, Y_dcs)
            row[f'ract_{tag}']     = t_full / max(t_dcs, 1e-9)

        # ── CSL ──
        th_csl = fit_csl(model, workers, theta0.detach().clone())
        Y_csl  = model.forward(X_te, th_csl)
        row['mae_csl']  = composite_mae(Q, Y_csl)
        row['rmse_csl'] = composite_rmse(Q, Y_csl)

        results[strat_key] = row

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Multi-replicate runner
# ─────────────────────────────────────────────────────────────────────────────

def _rep_keys():
    keys = ['mae_cs', 'rmse_cs']
    for c in COLS:
        keys += [f'mae_dcs_{c}', f'rmse_dcs_{c}', f'ract_{c}']
    keys += ['mae_csl', 'rmse_csl']
    return keys

REP_KEYS = _rep_keys()

ALL_DIST  = ['N01', 't3', 'chi2_2']
ALL_STRAT = ['S1', 'S2', 'S3']
DNAME     = {'N01': 'N(0,1)', 't3': 't(3)', 'chi2_2': 'chi2(2)'}
SNAME     = {
    'ex21': 'Example 1 (p=1, non-monotone)',
    'ex22': 'Example 2 (p=2, additive)',
    'ex23': 'Example 3 (p=2, complex)',
}


def run_all(scenarios=None, dists=None, strategies=None,
            n_reps=10, N=200_000, N_test=2_000,
            K_q=9, K_w=10, J=10, h=0.1, lam=0.01, T=1,
            out_dir='.'):
    scenarios  = scenarios  or list(GEN.keys())
    dists      = dists      or ALL_DIST
    strategies = strategies or ALL_STRAT
    os.makedirs(out_dir, exist_ok=True)

    # Print GPU info
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  GPU memory: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    else:
        print("  ⚠ No CUDA GPU detected — running on CPU (slow)")

    total = len(scenarios) * len(dists) * n_reps
    bar   = ProgressBar(total=total)

    for sc in scenarios:
        _, p = GEN[sc]
        print(f"\n{'═'*70}")
        print(f"  {SNAME[sc]} (p={p}) | N={N}  K_q={K_q}  K_w={K_w}  J={J}"
              f"  h={h}  λ={lam}  T={T}  reps={n_reps}")
        print(f"  Strategies: {', '.join(STRAT_NAME[s] for s in strategies)}")
        print(f"{'═'*70}")

        sc_raw_rows = []
        # accum[strat_key] = {metric: [values]}
        accum = {sk: {k: [] for k in REP_KEYS} for sk in strategies}

        for dist in dists:
            for rep in range(n_reps):
                bar.update(0, suffix=f"{sc} {DNAME[dist]} rep {rep+1}/{n_reps}")

                results = run_one_rep(
                    sc, dist, strategies, N, N_test, K_q, K_w,
                    J, h, lam, T, seed=rep)

                for sk in strategies:
                    row = {'dist': dist, 'strategy': sk, 'rep': rep + 1,
                           **results[sk]}
                    sc_raw_rows.append(row)
                    for k in REP_KEYS:
                        accum[sk][k].append(results[sk][k])

                bar.update(1, suffix=f"{sc} {DNAME[dist]} rep {rep+1}/{n_reps}")

            # Print summary after all reps for this dist
            for sk in strategies:
                a = accum[sk]
                print(f"\n  {DNAME[dist]} | {STRAT_NAME[sk]}")
                print(f"    CS-CQRNN₉  MAE={np.mean(a['mae_cs']):.4f}  "
                      f"RMSE={np.mean(a['rmse_cs']):.4f}")
                for c in COLS:
                    print(f"    DCS({c}%)    MAE={np.mean(a[f'mae_dcs_{c}']):.4f}  "
                          f"RMSE={np.mean(a[f'rmse_dcs_{c}']):.4f}  "
                          f"RACT={np.mean(a[f'ract_{c}']):.2f}")
                print(f"    CSL         MAE={np.mean(a['mae_csl']):.4f}  "
                      f"RMSE={np.mean(a['rmse_csl']):.4f}")

        # Save CSV
        _save_csv(sc_raw_rows, os.path.join(out_dir, f"{sc}.csv"))


# ─────────────────────────────────────────────────────────────────────────────
# CSV export
# ─────────────────────────────────────────────────────────────────────────────

def _csv_fieldnames():
    fields = ['dist', 'strategy', 'rep', 'mae_cs', 'rmse_cs']
    for c in COLS:
        fields += [f'mae_dcs_{c}', f'rmse_dcs_{c}', f'ract_{c}']
    fields += ['mae_csl', 'rmse_csl']
    return fields


def _save_csv(rows, path):
    if not rows: return
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=_csv_fieldnames(), extrasaction='ignore')
        w.writeheader()
        for row in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v)
                        for k, v in row.items()})
    print(f"  Saved → {path}  ({len(rows)} rows)")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    ap = argparse.ArgumentParser(
        description='GPU-accelerated CS-CQRNN / DCS-CQRNN / CSL experiments')
    ap.add_argument('--scenario', choices=['ex21', 'ex22', 'ex23'], default=None)
    ap.add_argument('--dist',     choices=['N01', 't3', 'chi2_2'])
    ap.add_argument('--strategy', choices=['S1', 'S2', 'S3'], default=None)
    ap.add_argument('--reps',     type=int, default=50)
    ap.add_argument('--N',        type=int, default=200_000)
    ap.add_argument('--K_q',      type=int, default=9)
    ap.add_argument('--K_w',      type=int, default=10)
    ap.add_argument('--J',        type=int, default=10)
    ap.add_argument('--T',        type=int, default=2)
    ap.add_argument('--out',      default='.', help='Output dir for CSV')
    args = ap.parse_args()

    run_all(
        scenarios  = [args.scenario]  if args.scenario  else None,
        dists      = [args.dist]      if args.dist      else None,
        strategies = [args.strategy]  if args.strategy   else None,
        n_reps=args.reps, N=args.N, N_test=2_000,
        K_q=args.K_q, K_w=args.K_w, J=args.J,
        h=0.1, lam=0.01, T=args.T,
        out_dir=args.out,
    )
