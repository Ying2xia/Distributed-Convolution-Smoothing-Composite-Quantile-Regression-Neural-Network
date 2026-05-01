"""
boxplot.py  –  Box plots for the CS-CQRNN / DCS-CQRNN / CSL paper
====================================================================
Generates one figure per (scenario, strategy, dist, metric) showing
11 boxes grouped as:

  [Centralized composite]  [Distributed + CSL]  [Single-quantile]
   CS-CQRNN₃  ₅  ₉      │ DCS(1%) (5%) (10%) CSL │ CS-QRNN QRNN
                          │                        │ τ=.1 τ=.9

Data sources
------------
  {scenario}.csv           : CS-CQRNN₉, DCS-CQRNN₉, CSL   (from experiment_gpu.py)
  {scenario}_baselines.csv : CS-CQRNN₃,₅, CS-QRNN, QRNN   (from experiment_baselines_gpu.py)

Output
------
  fig/{scenario}_{strategy}_{dist}_{metric}.png

Usage
-----
  python boxplot.py                                  # all combinations
  python boxplot.py --scenario ex21 --dist N01
  python boxplot.py --strategy S3                    # non-random only
  python boxplot.py --figdir myfigs --datadir results/
"""

import csv, os, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# =============================================================================
# CSV loaders
# =============================================================================

def _load_col(csv_path, col, dist=None, strategy=None):
    """
    Load one column from a CSV, filtered by dist and/or strategy.
    Returns a 1-D numpy array of per-replicate values.
    """
    values = []
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if dist is not None and row.get('dist') != dist:
                continue
            if strategy is not None and row.get('strategy') != strategy:
                continue
            if col not in row:
                raise KeyError(f"Column '{col}' not found in {csv_path}. "
                               f"Available: {list(row.keys())}")
            values.append(float(row[col]))
    if not values:
        extra = []
        if dist:     extra.append(f"dist={dist}")
        if strategy: extra.append(f"strategy={strategy}")
        raise ValueError(
            f"No rows in '{csv_path}' for {', '.join(extra)}, col='{col}'")
    return np.array(values)


# =============================================================================
# Box styling
# =============================================================================

# 11 boxes
COLORS = [
    '#4E79A7',  # CS-CQRNN₃
    '#76B7B2',  # CS-CQRNN₅
    '#59A14F',  # CS-CQRNN₉
    '#A0CBE8',  # DCS 1%
    '#F28E2B',  # DCS 5%
    '#FFBE7D',  # DCS 10%
    '#E15759',  # CSL
    '#B07AA1',  # CS-QRNN τ=0.1
    '#D4A6C8',  # CS-QRNN τ=0.9
    '#FF9D9A',  # QRNN τ=0.1
    '#EDC948',  # QRNN τ=0.9
]


def _style_box(box, colors):
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
    for median in box['medians']:
        median.set(color='black', linewidth=1.5)
    for whisker in box['whiskers']:
        whisker.set(color='black', linewidth=1.0)
    for cap in box['caps']:
        cap.set(color='black', linewidth=1.0)


# =============================================================================
# Name maps
# =============================================================================

DNAME = {'N01': r'$N(0,1)$', 't3': r'$t(3)$', 'chi2_2': r'$\chi^2(2)$'}
SNAME = {
    'ex21': 'Example 1',
    'ex22': 'Example 2',
    'ex23': 'Example 3',
}
STRAT_NAME = {
    'S1': 'Strategy 1 (random)',
    'S2': 'Strategy 2 (sum-sorted)',
    'S3': r'Strategy 3 ($X_1$-sorted)',
}
METRIC_NAME = {'mae': 'MAE', 'rmse': 'RMSE'}


# =============================================================================
# Main plotting function
# =============================================================================

def make_boxplot(scenario, strategy, dist, metric,
                 data_dir='.', fig_dir='fig'):
    """
    Generate one boxplot figure for a (scenario, strategy, dist, metric) cell.

    Loads per-replicate values from two CSV files and plots 11 boxes:
      3 centralized composite  +  4 distributed/CSL  +  4 single-quantile
    """
    csv_main     = os.path.join(data_dir, f'{scenario}.csv')
    csv_baseline = os.path.join(data_dir, f'{scenario}_baselines.csv')

    mk = metric  # 'mae' or 'rmse'

    # ── Centralized composite (strategy-independent) ─────────────────────
    data_k3 = _load_col(csv_baseline, f'{mk}_k3',    dist=dist)
    data_k5 = _load_col(csv_baseline, f'{mk}_k5',    dist=dist)
    data_k9 = _load_col(csv_main,     f'{mk}_cs',    dist=dist, strategy=strategy)

    # ── Distributed + CSL (strategy-dependent) ───────────────────────────
    data_dcs1  = _load_col(csv_main, f'{mk}_dcs_1',  dist=dist, strategy=strategy)
    data_dcs5  = _load_col(csv_main, f'{mk}_dcs_5',  dist=dist, strategy=strategy)
    data_dcs10 = _load_col(csv_main, f'{mk}_dcs_10', dist=dist, strategy=strategy)
    data_csl   = _load_col(csv_main, f'{mk}_csl',    dist=dist, strategy=strategy)

    # ── Single-quantile baselines (strategy-independent) ─────────────────
    data_csq01 = _load_col(csv_baseline, f'{mk}_cs_01',   dist=dist)
    data_csq09 = _load_col(csv_baseline, f'{mk}_cs_09',   dist=dist)
    data_qr01  = _load_col(csv_baseline, f'{mk}_qrnn_01', dist=dist)
    data_qr09  = _load_col(csv_baseline, f'{mk}_qrnn_09', dist=dist)

    all_data = [
        data_k3, data_k5, data_k9,
        data_dcs1, data_dcs5, data_dcs10, data_csl,
        data_csq01, data_csq09,
        data_qr01, data_qr09,
    ]
    all_labels = [
        'CS-CQRNN$_3$',
        'CS-CQRNN$_5$',
        'CS-CQRNN$_9$',
        'DCS-CQRNN$_9$\n($r$=1%)',
        'DCS-CQRNN$_9$\n($r$=5%)',
        'DCS-CQRNN$_9$\n($r$=10%)',
        'CSL',
        'CS-QRNN\n($\\tau$=0.1)',
        'CS-QRNN\n($\\tau$=0.9)',
        'QRNN\n($\\tau$=0.1)',
        'QRNN\n($\\tau$=0.9)',
    ]

    # ── Determine y-axis range ─────────────────────────────────────────
    # If CSL is catastrophically worse than everything else (common under
    # non-random storage), cap the y-axis so the other 10 boxes remain
    # readable, and annotate the truncated CSL box with its actual median.
    CSL_IDX = 6                              # 0-indexed position of CSL

    non_csl_data  = all_data[:CSL_IDX] + all_data[CSL_IDX + 1:]
    q75_others    = np.percentile(np.concatenate(non_csl_data), 97)
    csl_median    = float(np.median(data_csl))
    csl_is_outlier = csl_median > 3 * q75_others and q75_others > 0

    if csl_is_outlier:
        # Set cap at 1.6× the 97th percentile of the other methods
        y_cap = 1.6 * q75_others
    else:
        y_cap = None

    # ── Draw ─────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 4.5))
    box = ax.boxplot(
        all_data, tick_labels=all_labels,
        showfliers=not csl_is_outlier,       # hide fliers when capped
        widths=0.6, patch_artist=True,
    )
    _style_box(box, COLORS)

    ax.set_ylim(bottom=0)
    if y_cap is not None:
        ax.set_ylim(top=y_cap)

        # Draw a jagged "break" indicator on the CSL box
        csl_x = CSL_IDX + 1                  # 1-indexed in matplotlib
        ax.annotate(
            f'median = {csl_median:.2f}',
            xy=(csl_x, y_cap * 0.92),
            ha='center', va='top', fontsize=8, fontweight='bold',
            color='#E15759',
            bbox=dict(boxstyle='round,pad=0.3', fc='#FFF0F0',
                      ec='#E15759', lw=0.8),
        )
        # Upward arrow indicating the box extends beyond the frame
        ax.annotate(
            '', xy=(csl_x, y_cap), xytext=(csl_x, y_cap * 0.96),
            arrowprops=dict(arrowstyle='->', color='#E15759', lw=1.5),
        )

    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.set_ylabel(METRIC_NAME[metric], fontsize=12)
    ax.tick_params(axis='x', labelsize=8, rotation=15)

    # Title with scenario, distribution, and strategy
    title = (f"{SNAME[scenario]}  —  {DNAME[dist]}  —  "
             f"{STRAT_NAME[strategy]}")
    ax.set_title(title, fontsize=11, pad=10)

    # Vertical separator lines between method groups
    for x in [3.5, 7.5, 9.5]:
        ax.axvline(x, color='grey', linewidth=0.6, linestyle=':', alpha=0.6)

    plt.tight_layout()

    os.makedirs(fig_dir, exist_ok=True)
    fname = f'{scenario}_{strategy}_{dist}_{metric}.png'
    fpath = os.path.join(fig_dir, fname)
    plt.savefig(fpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved → {fpath}")


# =============================================================================
# CLI
# =============================================================================

ALL_SCENARIOS = ['ex21', 'ex22', 'ex23']
ALL_DISTS     = ['N01', 't3', 'chi2_2']
ALL_STRATS    = ['S1', 'S2', 'S3']
ALL_METRICS   = ['mae', 'rmse']

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Box plots for CS-CQRNN paper')
    ap.add_argument('--scenario', choices=ALL_SCENARIOS, default=None,
                    help='Single scenario (default: all three)')
    ap.add_argument('--strategy', choices=ALL_STRATS, default=None,
                    help='Single strategy (default: all three)')
    ap.add_argument('--dist',     choices=ALL_DISTS, default=None,
                    help='Single error dist (default: all three)')
    ap.add_argument('--metric',   choices=ALL_METRICS, default=None,
                    help='Single metric (default: MAE + RMSE)')
    ap.add_argument('--datadir',  default='.',
                    help='Directory containing CSV files (default: .)')
    ap.add_argument('--figdir',   default='../CSCQRNN/fig',
                    help='Output directory for figures (default: ../paper/fig)')
    args = ap.parse_args()

    scenarios  = [args.scenario]  if args.scenario  else ALL_SCENARIOS
    strategies = [args.strategy]  if args.strategy   else ALL_STRATS
    dists      = [args.dist]      if args.dist       else ALL_DISTS
    metrics    = [args.metric]    if args.metric     else ALL_METRICS

    total = len(scenarios) * len(strategies) * len(dists) * len(metrics)
    print(f"Generating {total} boxplot figure(s) …\n")

    for sc in scenarios:
        for strat in strategies:
            for dist in dists:
                for metric in metrics:
                    try:
                        make_boxplot(sc, strat, dist, metric,
                                     data_dir=args.datadir,
                                     fig_dir=args.figdir)
                    except (FileNotFoundError, ValueError, KeyError) as e:
                        print(f"  SKIP  {sc} {strat} {dist} {metric}: {e}")
