#!/usr/bin/env python3
"""Regenerate manuscript figures 1 and 4 with matplotlib (no GUI editor needed).

Outputs (into ../figures/ relative to the repository root):
    fig1_architecture.png / .pdf   revised architecture diagram; the stale
                                   "Type I 0.30 -> 0.02" label is replaced by
                                   the published [1] figures.
    fig4_chicago.png / .pdf        observed-attribute demonstration (Chicago).

Run:
    python scripts/make_figures.py

All numbers in Fig. 4 come from `scripts/chicago_permutations.py`
(20,000-record subset, b=500 m, 1,999 permutations, seed 2026; record in
`docs/chicago_delta.json`).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1] / 'figures'
ROOT.mkdir(parents=True, exist_ok=True)

# ---- palette (matches the original hand-drawn figure) -----------------------
BLUE_E, BLUE_F = '#4A7FB5', '#E8F0FA'
GREEN_E, GREEN_F = '#5C8C4A', '#F0F7EC'
GREEN_D = '#4A7A3A'
ORANGE_E, ORANGE_F = '#C68B3C', '#FDF4E8'
YELLOW_E, YELLOW_F = '#D4A843', '#FFF9E8'
RED_E, RED_F = '#C96A6A', '#FCECEC'
GRAY_E, GRAY_F = '#8896A0', '#F0F4F6'
DARK = '#2C3E50'
MUTED = '#6A7B8C'


def add_box(ax, x, y, w, h, edge, face, lw=1.2, radius=1.4, dashed=False):
    style = f'round,pad=0,rounding_size={radius}'
    p = FancyBboxPatch((x, y), w, h, boxstyle=style, edgecolor=edge,
                       facecolor=face, linewidth=lw,
                       linestyle=(0, (4, 3)) if dashed else '-')
    ax.add_patch(p)
    return p


def fig1():
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 66.67)
    ax.axis('off')

    ax.text(1.5, 64.7, 'Interface', fontsize=11.6, color=MUTED, va='center')

    # Interface ribbon
    add_box(ax, 27, 55, 46, 8, BLUE_E, BLUE_F, radius=2.0)
    ax.text(50, 60.4, 'Python API · command line · Streamlit GUI',
            ha='center', va='center', fontsize=12.2, weight='bold', color=DARK)
    ax.text(50, 58.2, 'from asw_stclq import ASW_STCLQ · 45 public symbols',
            ha='center', va='center', fontsize=9.0, color=DARK)
    ax.text(50, 56.4, 'no estimator is reimplemented on top of the kernel',
            ha='center', va='center', fontsize=9.0, color=DARK)
    ax.annotate('', xy=(50, 54.4), xytext=(50, 55.0),
                arrowprops=dict(arrowstyle='-|>', color=GREEN_D, lw=1.2))

    # Kernel boundary
    add_box(ax, 1.2, 28.6, 97.6, 25.4, GREEN_E, 'none', lw=1.4,
            radius=1.6, dashed=True)
    ax.text(2.2, 52.6, 'asw_stclq-core (single computation kernel — one code path per statistic)',
            ha='left', va='center', fontsize=8.5, style='italic', color=GREEN_D)
    ax.text(97.8, 52.6, 'eight modules, no circular dependencies',
            ha='right', va='center', fontsize=8.2, style='italic', color=GREEN_D)

    colx = [2.5, 26.0, 49.5, 73.0]
    cw = 22.5
    row1 = [
        ('core.py', ['estimators', '4 attribute kernels', '4 analysis modes',
                     'bandwidth · correction']),
        ('fast.py', ['sparse neighbourhood', 'cache + fused kernel',
                     '+ permutation pool', '(int32 indices)']),
        ('conditional.py', ['calibrated attribute-', 'conditional permutation',
                            '(Type I 0.145–0.175', '→ 0.015–0.050 [1])']),
        ('fuzzy.py', [r'fuzzy membership $w_f$', 'FGWCLQ rule of thumb',
                      '(bounded support)']),
    ]
    row2 = [
        ('diagnostics.py', ['ρ · collinearity', 'group size · inert',
                            'parameters · scale & memory']),
        ('io.py', ['CSV / TSV / Parquet', 'GeoJSON / NPZ · arrays',
                   '(no hard-coded names)']),
        ('results.py', ['classify: attract /', 'repel / random',
                        'DataFrame views']),
        ('gtwclq.py', ['independent', 'GTWCLQ port for',
                       'cross-implementation checks']),
    ]
    for y0, row in ((42.0, row1), (30.0, row2)):
        for x0, (name, lines) in zip(colx, row):
            add_box(ax, x0, y0, cw, 10.0, GREEN_E, GREEN_F)
            ax.text(x0 + cw / 2, y0 + 8.3, name, ha='center', va='center',
                    fontsize=10.5, weight='bold', color=DARK)
            for i, line in enumerate(lines):
                ax.text(x0 + cw / 2, y0 + 6.5 - i * 1.8, line,
                        ha='center', va='center', fontsize=8.3, color=DARK)

    ax.annotate('', xy=(50, 25.2), xytext=(50, 28.6),
                arrowprops=dict(arrowstyle='-|>', color=GREEN_D, lw=1.4))
    ax.text(51.5, 26.8, 'one code path per statistic', ha='left', va='center',
            fontsize=8.2, style='italic', color=GREEN_D)

    # Input / Output
    add_box(ax, 1.5, 16.0, 46.5, 8.5, ORANGE_E, ORANGE_F)
    ax.text(24.75, 22.3, 'Input', ha='center', va='center',
            fontsize=11.6, weight='bold', color=DARK)
    for i, line in enumerate(['CSV / TSV / Parquet / GeoJSON / NumPy',
                              'categorical type labels · optional attributes',
                              'time periods · CRS stated explicitly']):
        ax.text(24.75, 20.4 - i * 1.8, line, ha='center', va='center',
                fontsize=8.5, color=DARK)
    add_box(ax, 52.0, 16.0, 46.5, 8.5, ORANGE_E, ORANGE_F)
    ax.text(75.25, 22.3, 'Output', ha='center', va='center',
            fontsize=11.6, weight='bold', color=DARK)
    for i, line in enumerate(['global quotient matrix',
                              'per-point local statistics + p-values',
                              'diagnostics and parameters → CSV / GeoJSON']):
        ax.text(75.25, 20.4 - i * 1.8, line, ha='center', va='center',
                fontsize=8.5, color=DARK)

    # Diagnostics footer
    add_box(ax, 1.5, 1.6, 97.0, 12.4, YELLOW_E, YELLOW_F, radius=2.0)
    ax.text(2.5, 12.2,
            'Built-in diagnostics — the toolkit flags these instead of silently returning a plausible-looking matrix:',
            ha='left', va='center', fontsize=9.8, weight='bold', color='#8A6520')
    notes = [
        ('warns', RED_E, RED_F,
         ['ρ > 0.01', 'neighbourhood fraction', 'out of range']),
        ('warns', RED_E, RED_F,
         ['collinearity', 'attributes replicate', 'the type labels']),
        ('warns', RED_E, RED_F,
         ['small groups', 'too few points for a', 'reliable permutation test']),
        ('notes', GRAY_E, GRAY_F,
         ['inert parameters', 'constants that cancel', 'in a ratio statistic']),
    ]
    for x0, (tag, edge, face, lines) in zip(colx, notes):
        add_box(ax, x0, 2.6, cw, 8.0, edge, face, radius=1.2)
        ax.text(x0 + 1.0, 9.6, tag, ha='left', va='center', fontsize=8.5,
                weight='bold', color=edge)
        for i, line in enumerate(lines):
            ax.text(x0 + 1.0, 7.9 - i * 1.8, line, ha='left', va='center',
                    fontsize=8.1, color=DARK)

    fig.savefig(ROOT / 'fig1_architecture.png', dpi=300, bbox_inches='tight',
                facecolor='white')
    fig.savefig(ROOT / 'fig1_architecture.pdf', bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print('wrote fig1_architecture.png / .pdf')


def fig4():
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    labels = ['Weighting\nOFF', 'Weighting\nON']
    values = [0.2058, 0.3143]
    colors = ['#F0DCC0', '#CFE8C2']
    edges = [ORANGE_E, GREEN_E]
    bars = ax.bar(labels, values, width=0.55, color=colors,
                  edgecolor=edges, linewidth=1.4)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.008,
                f'Δ = {value:+.3f}', ha='center', va='bottom',
                fontsize=11, weight='bold', color=DARK)
    ax.set_ylabel('Local contrast  Δ  (CLQ inside − outside)', fontsize=10)
    ax.set_ylim(0, 0.40)
    ax.set_title('Theft → burglary under the residential condition\n'
                 'Chicago crime data, observed attributes',
                 fontsize=11, weight='bold', pad=12)
    ax.text(0.5, -0.18,
            '20,000-record subset · b = 500 m · 1,999 permutations · seed 2026 · p < 0.001 (both)',
            transform=ax.transAxes, ha='center', va='top',
            fontsize=8.2, color='#555555')
    ax.text(0.5, 0.90,
            'Attribute weighting raises the contrast by 0.109 (+53%) at the same '
            'data, bandwidth and seed.',
            transform=ax.transAxes, ha='center', va='center', fontsize=8.6,
            color=GREEN_D,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#F0F7EC',
                      edgecolor=GREEN_E, linewidth=1.0))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle=':', alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(ROOT / 'fig4_chicago.png', dpi=300, bbox_inches='tight',
                facecolor='white')
    fig.savefig(ROOT / 'fig4_chicago.pdf', bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print('wrote fig4_chicago.png / .pdf')


if __name__ == '__main__':
    fig1()
    fig4()
