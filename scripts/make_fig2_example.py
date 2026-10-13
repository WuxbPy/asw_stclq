"""
Figure 2: example results - global matrix and bandwidth-scale diagnostic
========================================================================

Generate Figure 2 (three panels) of the SoftwareX paper:

  (a) City of London Police, b = 500 m -- the neighbourhood fraction is out of
      bounds and the toolkit raises a warning; the matrix is close to 1
      throughout, so the "no co-location" appearance is determined by the
      bandwidth scale rather than by the data.
  (b) Avon and Somerset, b = 100 m -- rho is compliant and the matrix retains
      discernible structure (for comparison).
  (c) The rho(b) curves of the two datasets (logarithmic x-axis) together with
      the rho = 0.01 criterion line.

Notes on definitions
--------------------
* The global matrices are computed with **attribute weighting switched off**
  (equivalent to the GTWCLQ spatiotemporal definition with time removed), in
  order to isolate the single factor of "bandwidth scale"; this is consistent
  with the definition used in Table 9 of the methods paper.
* rho = k-bar(b)/N uses the **anisotropic** distance (consistent with the model
  kernel) and is computed by :func:`asw_stclq.neighbourhood_fraction`, with
  4,000 source points sampled.

Output
------
    figures/fig2_example.png / .pdf
    figures/fig2_example_data.csv   (all values shown in the figure)

Run
---
    python make_fig2_example.py

Author: ASW-STCLQ SoftwareX project
Date: 2026-09
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

warnings.filterwarnings('ignore')

HERE = Path(__file__).parent
PKG = HERE.parent / 'src'
DATA = HERE.parent / 'data'
OUT = HERE.parent / 'figures'
OUT.mkdir(exist_ok=True)

sys.path.insert(0, str(PKG))
from asw_stclq import (ASW_STCLQ, AttributeSpec, AttributeType,      # noqa: E402
                   neighbourhood_fraction, check_bandwidth_scale)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CASES = {
    'city': dict(stem='City_of_London_Police', n_periods=6, bandwidth=500.0,
                 title='City of London Police', n_label='7,902 points'),
    'avon': dict(stem='Avon_and_Somerset_Constabulary', n_periods=12,
                 bandwidth=100.0, title='Avon and Somerset',
                 n_label='139,001 points'),
}
#: Bandwidth grid for the rho(b) curves. Avon has 17.6 times as many points as
#: City, and sampled evaluation becomes too costly at very large bandwidths
#: (the candidate neighbourhood of each sample point approaches the full set),
#: so its curve stops at 2,000 m -- where rho is still well below the criterion
#: line, which is enough to express "the scale difference between the two datasets".
RHO_GRID = {
    'city': np.array([60, 100, 150, 200, 300, 500, 800, 1200, 2000, 3000, 5000],
                     dtype=float),
    'avon': np.array([60, 100, 150, 200, 300, 500, 800, 1200, 2000],
                     dtype=float),
}
RHO_MAX = 0.01

TYPE_NAMES = {1: 'Burglary', 2: 'Robbery', 3: 'Theft', 4: 'Vehicle crime'}


def load(key):
    cfg = CASES[key]
    d = np.load(DATA / f"{cfg['stem']}_asw_stclq_data.npz")
    mask = d['time_periods'] <= cfg['n_periods']
    coords = d['coords'][mask]
    types = d['types'][mask]
    attrs = d['attributes'][mask].astype(np.float64)
    return coords, types, attrs, cfg


def rho_at(coords, b, exact=False):
    """Compute rho(b).

    ``exact=True`` uses **full enumeration** (no sampling error) and is used for
    the key values quoted in the figure; otherwise the mean over three seeds of
    4,000 points each is used, which reduces the standard error from roughly
    10% for a single sample to roughly 4% -- invisible in the figure, but enough
    to avoid jitter in the curves.

    The fluctuation of a single sample must not be ignored: measured on Avon at
    b=100 m, a single estimate with sample=800 swings between 133 and 171, while
    the full true value is 142.5. Locating the bandwidth from a single small
    sample would introduce an error of more than ten percent.
    """
    if exact:
        return neighbourhood_fraction(coords, b, sample=0)
    vals = [neighbourhood_fraction(coords, b, sample=4000, seed=s)
            for s in (0, 1, 2)]
    return float(np.mean(vals))


def main():
    # Two-row GridSpec: the top row holds the three panels, the bottom row holds
    # the diagnostic boxes in its first two cells (each on its own axis).
    #
    # The diagnostic boxes are deliberately not hung below the matrix panels via
    # `ax.text(y=-0.5)`: that positions them in axis coordinates, whereas the
    # actual depth reached by the rotated tick labels depends on the font size
    # and the axis height, and the two overlap as soon as they fall out of step
    # (as happened in the first two versions of this project). With separate
    # axes, the depth of the tick labels is determined by the panel itself and
    # the height of the diagnostic box by its own axis, so the two are
    # physically separated.
    fig = plt.figure(figsize=(13.6, 5.3))
    gs = fig.add_gridspec(2, 3, height_ratios=[3.0, 1.0],
                          left=0.058, right=0.978, top=0.905, bottom=0.055,
                          wspace=0.44, hspace=0.36)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[:, 2])
    ax_da, ax_db = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    for a in (ax_da, ax_db):
        a.axis('off')
    panel_ax = {'city': ax_a, 'avon': ax_b}
    diag_ax = {'city': ax_da, 'avon': ax_db}

    records = []
    results = {}

    for key in ('city', 'avon'):
        coords, types, attrs, cfg = load(key)
        b = cfg['bandwidth']

        # --- Global matrix (attribute weighting off, isolating the scale) ---
        specs = [AttributeSpec('severity', AttributeType.CONTINUOUS, bandwidth=1.0),
                 AttributeSpec('time_of_day', AttributeType.CATEGORICAL),
                 AttributeSpec('area_type', AttributeType.CATEGORICAL)]
        model = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=False,
                      diagnostics=False, verbose=False)
        res = model.single_period_global_asw_stclq(coords, types, attrs, b)
        g = res['mc_gclq']

        # Key values: exact rho from full enumeration (Avon takes about 30 s in
        # full, and only this once)
        diag = check_bandwidth_scale(coords, b, rho_max=RHO_MAX, sample=0)
        results[key] = dict(coords=coords, g=g, diag=diag, cfg=cfg)
        print(f'{key:5s} n={len(coords):7d}  b={b:5.0f}m  '
              f'rho={diag.value:.5f}  mean={g.mean():.4f}  std={g.std():.4f}  '
              f'{"WARN" if diag.is_problem else "ok"}')

        records.append(dict(dataset=cfg['title'], n_points=len(coords),
                            bandwidth_m=b, rho=diag.value,
                            kbar=diag.details['kbar_within_b'],
                            matrix_mean=float(g.mean()),
                            matrix_std=float(g.std()),
                            severity=diag.severity))

    # =======================================================================
    # Panels (a)(b): global matrix heat maps
    # =======================================================================
    for key in ('city', 'avon'):
        ax = panel_ax[key]
        r = results[key]
        g, diag, cfg = r['g'], r['diag'], r['cfg']

        lim = max(abs(g - 1.0).max(), 0.05)
        norm = TwoSlopeNorm(vmin=1 - lim, vcenter=1.0, vmax=1 + lim)
        im = ax.imshow(g, cmap='RdBu_r', norm=norm)

        k = g.shape[0]
        labs = [TYPE_NAMES.get(i + 1, str(i + 1)) for i in range(k)]
        ax.set_xticks(range(k)); ax.set_xticklabels(labs, rotation=30,
                                                    ha='right', fontsize=7.6)
        ax.set_yticks(range(k)); ax.set_yticklabels(labs, fontsize=8)

        # Cell values
        for i in range(k):
            for j in range(k):
                rel = (g[i, j] - 1.0) / lim if lim > 0 else 0.0
                ax.text(j, i, f'{g[i, j]:.2f}', ha='center', va='center',
                        fontsize=8, color='white' if abs(rel) > 0.55 else '#22303a')

        ax.set_title(f"({chr(97 + list(CASES).index(key))}) {cfg['title']}\n"
                     f"b = {cfg['bandwidth']:.0f} m · {cfg['n_label']}",
                     fontsize=9.5, pad=7)

        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=7.5)
        cb.set_label('quotient', fontsize=8)

        # Diagnostic annotation
        if diag.is_problem:
            txt = (f"diagnostic triggered\n"
                   f"$\\rho$ = {diag.value:.3f} > {RHO_MAX:g}\n"
                   f"$\\bar{{k}}$ = {diag.details['kbar_within_b']:,.0f} neighbours in b\n"
                   f"matrix std = {g.std():.3f}")
            fc, ec, tc = '#fdecec', '#c0392b', '#a5281b'
        else:
            txt = (f"$\\rho$ = {diag.value:.4f} $\\leq$ {RHO_MAX:g} — OK\n"
                   f"$\\bar{{k}}$ = {diag.details['kbar_within_b']:,.0f} neighbours in b\n"
                   f"matrix std = {g.std():.3f}")
            fc, ec, tc = '#eaf6ea', '#2e7d32', '#1f5c24'
        dax = diag_ax[key]
        dax.text(0.0, 1.0, txt, transform=dax.transAxes, fontsize=7.7,
                 color=tc, va='top', ha='left', linespacing=1.6,
                 bbox=dict(boxstyle='round,pad=0.5', facecolor=fc,
                           edgecolor=ec, linewidth=1.1))

    # =======================================================================
    # Panel (c): rho(b) curves
    # =======================================================================
    ax = ax_c
    colors = {'city': '#c0392b', 'avon': '#2e7d32'}
    labels = {'city': 'City of London (7,902)',
              'avon': 'Avon and Somerset (139,001)'}

    for key in ('city', 'avon'):
        coords, _, _, cfg = load(key)
        grid = RHO_GRID[key]
        rhos = np.array([rho_at(coords, float(b)) for b in grid])
        ax.plot(grid, rhos, marker='o', ms=4.2, lw=1.8,
                color=colors[key], label=labels[key])
        for b, r in zip(grid, rhos):
            records.append(dict(dataset=labels[key], bandwidth_m=float(b),
                                rho=float(r), kbar=float(r * len(coords)),
                                matrix_mean=np.nan, matrix_std=np.nan,
                                severity=''))
        # Mark the bandwidths used in the examples (exact values)
        b0 = cfg['bandwidth']
        r0 = rho_at(coords, float(b0), exact=True)
        ax.plot([b0], [r0], marker='*', ms=13, color=colors[key],
                markeredgecolor='white', markeredgewidth=0.9, zorder=5,
                label='bandwidths used in (a) and (b)' if key == 'city' else None)

    ax.axhline(RHO_MAX, color='#4a5c68', ls='--', lw=1.4)
    ax.text(62, RHO_MAX * 1.22, r'recommended limit $\rho = 0.01$',
            fontsize=7.8, color='#4a5c68')
    ax.axhspan(1e-5, RHO_MAX, color='#dff0d8', alpha=0.55, zorder=0)

    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('spatial bandwidth $b$ (m)', fontsize=9)
    ax.set_ylabel(r'neighbourhood fraction  $\rho = \bar{k}(b)/N$', fontsize=9)
    ax.set_title('(c) bandwidth-scale diagnostic', fontsize=9.5, pad=7)
    ax.grid(alpha=0.28, which='both', lw=0.5)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7.0, loc='lower right', framealpha=0.95,
              handlelength=1.6, borderpad=0.55)

    # The layout is given explicitly by the GridSpec, so tight_layout is not
    # called (combined with the rect argument it compresses the axis height,
    # which makes the tick labels relatively larger and pushes them into the
    # diagnostic boxes again).
    for ext in ('png', 'pdf'):
        p = OUT / f'fig2_example.{ext}'
        fig.savefig(p, dpi=300, bbox_inches='tight', facecolor='white')
        print('saved', p)
    plt.close(fig)

    pd.DataFrame(records).to_csv(OUT / 'fig2_example_data.csv',
                                 index=False, encoding='utf-8-sig')
    print('saved', OUT / 'fig2_example_data.csv')


if __name__ == '__main__':
    main()
