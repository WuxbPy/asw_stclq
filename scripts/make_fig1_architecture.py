"""
Figure 1: software architecture
===============================

Generate the architecture figure (Figure 1) for the SoftwareX paper:
a single computation kernel + interface layers + data flow.

Design points (aligned with Section 2.1 of the manuscript)
----------------------------------------------------------
* Top layer: the interface (Python API, command line, Streamlit GUI), all of which
  call the same kernel functions and reimplement no estimator
* Middle layer: the eight modules of asw_stclq-core, laid out in two rows —
  four that carry the methodology (core / fast / conditional / fuzzy) and four
  that carry support (diagnostics / io / results / gtwclq)
* Bottom layer: data input and result output
* Footer: built-in diagnostics (the differentiating capability of the toolkit)

Output
------
    figures/fig1_architecture.png   (300 dpi)
    figures/fig1_architecture.pdf   (vector, for typesetting)

Run
---
    python make_fig1_architecture.py

Author: ASW-STCLQ SoftwareX project
Date: 2026-10
"""

import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

warnings.filterwarnings('ignore')

HERE = Path(__file__).parent
OUT = HERE.parent / 'figures'
OUT.mkdir(exist_ok=True)

# Colour palette (low saturation, print-friendly)
C_IFACE, C_IFACE_E = '#dce9f5', '#5b8db8'
C_CORE, C_CORE_SP, C_CORE_E = '#e8f0e4', '#cfe0c6', '#6b9a5a'
C_DATA, C_DATA_E = '#f5ece0', '#c29a63'
C_TXT = '#22303a'


def box(ax, x, y, w, h, face, edge, fs=9.5, ls='-', lw=1.4, radius=0.02):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f'round,pad=0.006,rounding_size={radius}',
        facecolor=face, edgecolor=edge, linewidth=lw, linestyle=ls,
        mutation_aspect=2.0, zorder=2))


def arrow(ax, x0, y0, x1, y1, label=None, fs=7.6, color='#5a6b78'):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=11,
        color=color, linewidth=1.3, zorder=1, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x0 + x1) / 2 + 0.014, (y0 + y1) / 2, label,
                ha='left', va='center', fontsize=fs, color=color,
                style='italic', zorder=3)


fig, ax = plt.subplots(figsize=(9.6, 5.6))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.axis('off')

# ===========================================================================
# 1) Interface layer   y: 0.868-0.973
# ===========================================================================
ax.text(0.012, 0.985, 'Interface', fontsize=9, color='#7a8b98',
        fontweight='bold', va='bottom', ha='left')

iface_y, iface_h = 0.868, 0.105
iw = 0.470
iface_x = (1.0 - iw) / 2
box(ax, iface_x, iface_y, iw, iface_h, C_IFACE, C_IFACE_E)
ax.text(iface_x + iw / 2, iface_y + iface_h * 0.685,
        'Python API  ·  command line  ·  Streamlit GUI', ha='center',
        va='center', fontsize=10, fontweight='bold', color=C_TXT, zorder=3)
ax.text(iface_x + iw / 2, iface_y + iface_h * 0.265,
        'from asw_stclq import ASW_STCLQ  ·  45 public symbols\n'
        'no estimator is reimplemented on top of the kernel',
        ha='center', va='center', fontsize=7.4, color='#4a5c68', zorder=3,
        linespacing=1.45)

# ===========================================================================
# 2) Kernel   y: 0.455-0.832  (two rows of four modules)
# ===========================================================================
ax.add_patch(FancyBboxPatch(
    (0.012, 0.455), 0.976, 0.377,
    boxstyle='round,pad=0.006,rounding_size=0.02',
    facecolor='#f4f8f1', edgecolor=C_CORE_E, linewidth=1.6,
    linestyle=(0, (5, 3)), zorder=1))
ax.text(0.030, 0.818, 'asw_stclq-core', fontsize=9.6, color='#4f7a42',
        fontweight='bold', va='center', ha='left', zorder=3)
ax.text(0.150, 0.818, '(single computation kernel — one code path per statistic)',
        fontsize=7.6, color='#6d8f62', va='center', ha='left', zorder=3,
        style='italic')
ax.text(0.972, 0.818, 'eight modules, no circular dependencies', fontsize=7.0,
        color='#8aa383', ha='right', va='center', style='italic', zorder=3)

cw, cgap = 0.2234, 0.0195
row_a_y, row_b_y, ch = 0.662, 0.470, 0.135

row_a = [
    ('core.py', 'estimators\n4 attribute kernels\n4 analysis modes\nbandwidth · correction',
     C_CORE),
    ('fast.py', 'sparse neighbourhood\ncache + fused kernel\n+ permutation pool\n(int32 indices)',
     C_CORE_SP),
    ('conditional.py', 'calibrated attribute-\nconditional permutation\n(Type I 0.145–0.175\n→ 0.015–0.050 [1])',
     C_CORE),
    ('fuzzy.py', 'fuzzy membership w_f\nFGWCLQ rule of thumb\n(bounded support)',
     C_CORE_SP),
]
row_b = [
    ('diagnostics.py', 'rho · collinearity\ngroup size · inert\nparameters · scale & memory',
     C_CORE_SP),
    ('io.py', 'CSV / TSV / Parquet\nGeoJSON / NPZ · arrays\n(no hard-coded names)',
     C_CORE),
    ('results.py', 'classify: attract /\nrepel / random\nDataFrame views',
     C_CORE_SP),
    ('gtwclq.py', 'independent\nGTWCLQ port for\ncross-implementation checks',
     C_CORE),
]

for row_y, specs in ((row_a_y, row_a), (row_b_y, row_b)):
    for i, (t, sub, fc) in enumerate(specs):
        x = 0.026 + i * (cw + cgap)
        box(ax, x, row_y, cw, ch, fc, C_CORE_E)
        ax.text(x + cw / 2, row_y + ch * 0.855, t, ha='center', va='center',
                fontsize=8.2, fontweight='bold', color=C_TXT, zorder=3,
                family='monospace')
        ax.text(x + cw / 2, row_y + ch * 0.350, sub, ha='center', va='center',
                fontsize=6.4, color='#46584f', zorder=3, linespacing=1.44)

# ===========================================================================
# 3) Data layer   y: 0.245-0.395
# ===========================================================================
data_y, data_h = 0.245, 0.150
dw = 0.470
box(ax, 0.022, data_y, dw, data_h, C_DATA, C_DATA_E)
ax.text(0.022 + dw / 2, data_y + data_h * 0.795, 'Input', ha='center',
        va='center', fontsize=9.4, fontweight='bold', color=C_TXT, zorder=3)
ax.text(0.022 + dw / 2, data_y + data_h * 0.345,
        'CSV / TSV / Parquet / GeoJSON / NumPy\n'
        'categorical type labels  ·  optional attributes\n'
        'time periods  ·  CRS stated explicitly',
        ha='center', va='center', fontsize=7.0, color='#6b5636',
        zorder=3, linespacing=1.55)

box(ax, 0.508, data_y, dw, data_h, C_DATA, C_DATA_E)
ax.text(0.508 + dw / 2, data_y + data_h * 0.795, 'Output', ha='center',
        va='center', fontsize=9.4, fontweight='bold', color=C_TXT, zorder=3)
ax.text(0.508 + dw / 2, data_y + data_h * 0.345,
        'global quotient matrix\n'
        'per-point local statistics + p-values\n'
        'diagnostics and parameters  →  CSV / GeoJSON',
        ha='center', va='center', fontsize=7.0, color='#6b5636',
        zorder=3, linespacing=1.55)

# ===========================================================================
# 4) Arrows
# ===========================================================================
arrow(ax, 0.50, 0.862, 0.50, 0.836)
arrow(ax, 0.50, 0.450, 0.50, 0.400, 'one code path per statistic')

# ===========================================================================
# 5) Footer: built-in diagnostics
# ===========================================================================
ax.add_patch(FancyBboxPatch(
    (0.012, 0.045), 0.976, 0.175,
    boxstyle='round,pad=0.006,rounding_size=0.02',
    facecolor='#fdf6e3', edgecolor='#dcc48a', linewidth=1.3, zorder=2))
ax.text(0.032, 0.180, 'Built-in diagnostics — the toolkit flags these instead '
        'of silently returning a plausible-looking matrix:',
        fontsize=7.8, color='#8a6d3b', fontweight='bold', va='center',
        ha='left', zorder=3)

# The 4th item differs from the first three: it does not affect numerical
# correctness and only flags parameters that cancel, so it is shown at info level
diag_items = [
    (r'$\rho>0.01$', 'neighbourhood fraction\nout of range', True),
    ('collinearity', 'attributes replicate\nthe type labels', True),
    ('small groups', 'too few points for a\nreliable permutation test', True),
    ('inert parameters', 'constants that cancel\nin a ratio statistic', False),
]
dgap = 0.024
dwb = (0.952 - 3 * dgap) / 4
for i, (t, sub, is_warn) in enumerate(diag_items):
    x = 0.024 + i * (dwb + dgap)
    fc = '#fdecec' if is_warn else '#f2f2ee'
    ec = '#dfa39a' if is_warn else '#cfcfc6'
    tc = '#a5281b' if is_warn else '#6b7c88'
    ax.add_patch(FancyBboxPatch(
        (x, 0.062), dwb, 0.090,
        boxstyle='round,pad=0.004,rounding_size=0.015',
        facecolor=fc, edgecolor=ec, linewidth=1.0, zorder=2))
    ax.text(x + 0.010, 0.141, 'warns' if is_warn else 'notes',
            fontsize=5.9, color=tc, style='italic', va='center', ha='left',
            zorder=3)
    ax.text(x + 0.010, 0.118, t, fontsize=7.8, color=tc,
            fontweight='bold', va='center', ha='left', zorder=3)
    ax.text(x + 0.010, 0.083, sub, fontsize=6.8, color='#8b7355' if is_warn
            else '#7d8f85', va='center', ha='left', zorder=3, linespacing=1.42)

fig.tight_layout(pad=0.25)
for ext in ('png', 'pdf'):
    p = OUT / f'fig1_architecture.{ext}'
    fig.savefig(p, dpi=300, bbox_inches='tight', facecolor='white')
    print('saved', p)
plt.close(fig)
