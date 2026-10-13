"""
Figure 3: scalability of the permutation test
=============================================

Generate Figure 3 (two panels) of the SoftwareX paper. The data are taken from
``fig3_scaling_data.csv``, produced by ``benchmark_scaling.py``.

  (a) Cost of a single permutation as a function of the number of points N
      (log-log). The reference implementation is O(N^2) (full recomputation per
      permutation) and the accelerated implementation is O(nnz) = O(N k̄).
      The bandwidth for each N is chosen by bisection so as to hold
      k̄ ≈ 150, which separates "algorithmic gain" from "data growth" -- with
      a fixed bandwidth, nnz itself grows quadratically with N and the
      algorithmic improvement cannot be seen.
  (b) Speed-up as a function of N.
  (c) Neighbourhood build time and memory footprint (one-off cost).

This script **reads only the saved CSV** and does not rerun the benchmark, so
the figure can be adjusted without recomputation.

Output
------
    figures/fig3_performance.png / .pdf

Run
---
    python make_fig3_performance.py

Author: ASW-STCLQ SoftwareX project
Date: 2026-09
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

warnings.filterwarnings('ignore')

HERE = Path(__file__).parent
FIG = HERE.parent / 'figures'
CSV = FIG / 'fig3_scaling_data.csv'

C_BASE = '#4a5c68'
C_LABEL = '#c0392b'
C_ATTR = '#e08a3c'
C_BUILD = '#5b8db8'


def _style_N_axis(ax, N):
    """Set up the x-axis: tick only at the measured data points, using compact
    ``k`` units.

    The x-axis of this figure spans less than one order of magnitude
    ($2\\times10^4 \\sim 1.4\\times10^5$). With the default log-axis ticks,
    matplotlib would cram 5-6 mathtext labels of the form
    ``$n\\times10^{4}$`` into this interval, which necessarily overlap at the
    width of a single subplot. Here the major ticks are fixed to the data
    points and the labels abbreviated to short forms such as ``20k``, so that
    the ticks both align with the data points and no longer overlap.
    """
    ticks = sorted({float(v) for v in np.asarray(N)})
    ax.set_xscale('log')
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f'{round(v / 1000)}k'))
    ax.xaxis.set_minor_formatter(NullFormatter())


def main():
    df = pd.read_csv(CSV, encoding='utf-8-sig').sort_values('n_points')
    N = df['n_points'].to_numpy(float)

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1))

    # =======================================================================
    # (a) Cost of a single permutation vs N
    # =======================================================================
    ax = axes[0]
    ax.plot(N, df['baseline_per_perm_s'] * 1e3, 'o-', color=C_BASE, ms=5,
            lw=2.0, label='reference, recomputed per permutation  $O(N^2)$')
    ax.plot(N, df['label_per_perm_s'] * 1e3, 's-', color=C_LABEL, ms=5,
            lw=2.0, label='asw_stclq, label permutation  $O(\\mathrm{nnz})$')
    ax.plot(N, df['attr_per_perm_s'] * 1e3, '^-', color=C_ATTR, ms=5,
            lw=2.0, label='asw_stclq, attribute-conditional permutation')

    # O(N^2) reference slope of the reference implementation
    x0, y0 = N[0], df['baseline_per_perm_s'].to_numpy()[0] * 1e3
    xr = np.array([N[0], N[-1] * 1.02])
    ax.plot(xr, y0 * (xr / x0) ** 2, ':', color=C_BASE, lw=1.2, alpha=0.75)
    ax.annotate('slope 2', xy=(xr[1] * 0.93, y0 * (xr[1] / x0) ** 2 * 0.30),
                fontsize=7.5, color=C_BASE, ha='right')

    # Data-point annotation
    for _, r in df.iterrows():
        ax.annotate(f"$\\bar{{k}}$={r['kbar']:.0f}", (r['n_points'],
                    r['label_per_perm_s'] * 1e3), fontsize=6.3,
                    color=C_LABEL, xytext=(2, -9), textcoords='offset points')

    _style_N_axis(ax, N)
    ax.set_yscale('log')
    ax.set_xlabel('number of points  $N$', fontsize=9)
    ax.set_ylabel('time per permutation (ms)', fontsize=9)
    ax.set_title('(a) permutation cost', fontsize=9.5, pad=7)
    ax.grid(alpha=0.28, which='both', lw=0.5)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=6.9, loc='upper left', framealpha=0.95)

    # =======================================================================
    # (b) Speed-up vs N
    # =======================================================================
    ax = axes[1]
    ax.plot(N, df['speedup_label'], 's-', color=C_LABEL, ms=5, lw=2.0,
            label='label permutation')
    ax.plot(N, df['speedup_attr'], '^-', color=C_ATTR, ms=5, lw=2.0,
            label='attribute-conditional permutation')
    ax.axhline(1, color='#9aa7b0', lw=1.0, ls='--')
    ax.text(N[-1] * 1.05, 1.9, 'no speed-up', fontsize=7, color='#9aa7b0',
            ha='right')

    for _, r in df.iterrows():
        ax.annotate(f"{r['speedup_label']:.0f}x", (r['n_points'],
                    r['speedup_label']), fontsize=6.6, color=C_LABEL,
                    xytext=(0, 9), textcoords='offset points', ha='center')

    _style_N_axis(ax, N)
    ax.set_xlabel('number of points  $N$', fontsize=9)
    ax.set_ylabel('speed-up over reference', fontsize=9)
    ax.set_title('(b) speed-up', fontsize=9.5, pad=7)
    ax.grid(alpha=0.28, which='both', lw=0.5)
    ax.tick_params(labelsize=8)
    ax.set_ylim(0, df['speedup_label'].max() * 1.30)
    ax.legend(fontsize=7.4, loc='upper left', framealpha=0.95)

    # =======================================================================
    # (c) One-off cost: build time and memory
    # =======================================================================
    ax = axes[2]
    ax.plot(N, df['build_s'], 'o-', color=C_BUILD, ms=5, lw=2.0,
            label='neighbourhood build (one-off)')
    x0, y0 = N[0], df['build_s'].to_numpy()[0]
    ax.plot(xr, y0 * (xr / x0), ':', color=C_BUILD, lw=1.2, alpha=0.75)
    ax.annotate('slope 1', xy=(xr[1] * 0.93, y0 * (xr[1] / x0) * 0.55),
                fontsize=7.5, color=C_BUILD, ha='right')

    _style_N_axis(ax, N)
    ax.set_yscale('log')
    ax.set_xlabel('number of points  $N$', fontsize=9)
    ax.set_ylabel('build time (s)', fontsize=9)
    ax.set_title('(c) one-off cost', fontsize=9.5, pad=7)
    ax.grid(alpha=0.28, which='both', lw=0.5)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7.4, loc='upper left', framealpha=0.95)

    # Secondary axis: memory
    ax2 = ax.twinx()
    ax2.plot(N, df['rss_gb'], 's--', color='#8a6d3b', ms=4, lw=1.4,
             label='peak RSS')
    ax2.set_ylabel('peak memory (GB)', fontsize=8.5, color='#8a6d3b',
                   labelpad=3)
    ax2.tick_params(labelsize=7.5, colors='#8a6d3b', pad=1.5)
    ax2.legend(fontsize=7.4, loc='lower right', framealpha=0.95)

    # Note below the figure: definitions
    n_last = df.iloc[-1]
    fig.text(0.5, -0.045,
             'Bandwidths are chosen per $N$ to hold $\\bar{k}\\approx150$ '
             '(so that $\\mathrm{nnz}=N\\bar{k}$ grows linearly with $N$); '
             f'the full $N$={int(n_last["n_points"]):,} case uses '
             f'{n_last["bandwidth_m"]:.0f} m. Solid curves = the statistic, '
             'dotted = reference slope.',
             ha='center', fontsize=7.2, color='#5a6b78')

    fig.tight_layout(rect=(0, 0.035, 0.965, 1))
    for ext in ('png', 'pdf'):
        p = FIG / f'fig3_performance.{ext}'
        fig.savefig(p, dpi=300, bbox_inches='tight', facecolor='white')
        print('saved', p)
    plt.close(fig)


if __name__ == '__main__':
    main()
