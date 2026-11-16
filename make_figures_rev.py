#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
投稿修订版图件生成（make_figures_rev.py）
========================================

仅从 ``revision_results/`` 中已保存的结果 CSV 绘图，不重跑模拟。

    图 1 <- revision_results/revA_size_power.csv       四口径全局检出功效
    图 2 <- revision_results/revD_local_profile.csv    按属性分箱的局部份额剖面
    图 5 <- revision_results/chicago_per_period.csv    逐季度 Theft -> Burglary

（图 3 芝加哥局部热点地图、图 4 带宽尺度压缩沿用既有图件。）

输出：``revision_results/fig_*.png``
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RES_DIR = HERE / 'revision_results'
ALPHA = 0.05
COND_INTERVAL = (7.0, 10.0)

VARIANT_STYLE = {
    'clq_full':   dict(label='Full-sample standard CLQ', color='#7f8c8d',
                       marker='^', ls='--'),
    'clq_coarse': dict(label='Coarse stratified CLQ (tertiles)', color='#e08a1e',
                       marker='D', ls='-.'),
    'clq_oracle': dict(label='Oracle subgroup CLQ', color='#2c5f8f',
                       marker='s', ls=':'),
    'asw_stclq':      dict(label='ASW-STCLQ (attribute-weighted)', color='#c0392b',
                       marker='o', ls='-'),
}
VARIANT_ORDER = ['clq_full', 'clq_coarse', 'clq_oracle', 'asw_stclq']

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif'],
    'mathtext.fontset': 'dejavuserif',
    'axes.linewidth': 0.8,
})


def plot_power():
    df = pd.read_csv(RES_DIR / 'revA_size_power.csv')
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.axhline(ALPHA, color='k', ls='--', lw=1.0, alpha=0.7,
               label=r'Nominal level $\alpha = 0.05$')
    for v in VARIANT_ORDER:
        sub = df[df.variant == v].sort_values('theta')
        if sub.empty:
            continue
        st = VARIANT_STYLE[v]
        ax.plot(sub.theta, sub.reject_rate, ls=st['ls'], marker=st['marker'],
                color=st['color'], lw=1.9, ms=6, label=st['label'])
    ax.set_xlabel(r'Conditional co-location strength  $\theta$', fontsize=10.5)
    ax.set_ylabel('Rejection rate (power)', fontsize=10.5)
    ax.set_ylim(-0.02, 1.02)
    ax.tick_params(labelsize=9.5)
    ax.grid(True, ls=':', lw=0.6, alpha=0.55)
    ax.legend(fontsize=8.6, frameon=False, loc='upper left')
    fig.tight_layout()
    out = RES_DIR / 'fig1_power.png'
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'图 1 -> {out}')


def plot_local_profile():
    df = pd.read_csv(RES_DIR / 'revD_local_profile.csv').sort_values('z_mid')
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))

    ax = axes[0]
    ax.axvspan(*COND_INTERVAL, color='#f2c14e', alpha=0.25, lw=0, zorder=0)
    ax.axhline(1.0, color='k', ls='--', lw=1.0, alpha=0.7)
    ax.plot(df.z_mid, df.mean_attr, 'o-', color='#c0392b', lw=1.9, ms=5.5,
            label='ASW-STCLQ (attribute-weighted)')
    ax.plot(df.z_mid, df.mean_noattr, 's--', color='#2c5f8f', lw=1.9, ms=5.5,
            label='CLQ (no attribute weighting)')
    ax.set_xlabel('Attribute  $z$', fontsize=10.5)
    ax.set_ylabel('Mean local share', fontsize=10.5)
    ax.set_ylim(0.3, 2.0)
    ax.tick_params(labelsize=9.5)
    ax.grid(True, ls=':', lw=0.6, alpha=0.55)
    ax.legend(fontsize=8.6, frameon=False, loc='upper left')
    ax.set_title('(a) Mean local share', fontsize=10)

    ax = axes[1]
    ax.axvspan(*COND_INTERVAL, color='#f2c14e', alpha=0.25, lw=0, zorder=0)
    ax.plot(df.z_mid, df.frac_gt1_attr, 'o-', color='#c0392b', lw=1.9, ms=5.5,
            label='ASW-STCLQ (attribute-weighted)')
    ax.set_xlabel('Attribute  $z$', fontsize=10.5)
    ax.set_ylabel(r'Proportion of $A$ points with value $> 1$', fontsize=10.5)
    ax.set_ylim(-0.03, 1.03)
    ax.tick_params(labelsize=9.5)
    ax.grid(True, ls=':', lw=0.6, alpha=0.55)
    ax.legend(fontsize=8.6, frameon=False, loc='upper left')
    ax.set_title(r'(b) Proportion exceeding 1', fontsize=10)

    fig.tight_layout()
    out = RES_DIR / 'fig2_local_profile.png'
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'图 2 -> {out}')


def plot_temporal():
    df = pd.read_csv(RES_DIR / 'chicago_per_period.csv')
    x = np.arange(len(df))
    y = df['theft_to_burglary'].values

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    # COVID 窗口（2020Q2–2021Q2 -> period 22–26）
    ax.axvspan(21.5, 25.5, color='#9ecae1', alpha=0.30, lw=0,
               label='COVID-19 window (2020Q2–2021Q2)')
    ax.axhline(1.0, color='k', ls='--', lw=1.0, alpha=0.7)
    ax.plot(x, y, 'o-', color='#c0392b', lw=1.7, ms=4.6,
            label=r'Theft $\rightarrow$ Burglary (quarterly)')
    ax.plot([0, 19], [0.5526, 0.5526], color='#2c5f8f', lw=1.6, ls='-',
            label='Pre-2020 mean = 0.553')
    ax.plot([20, 31], [0.7739, 0.7739], color='#2f8f5b', lw=1.6, ls='-',
            label='Post-2020 mean = 0.774')

    ax.set_xticks(np.arange(0, len(df), 4))
    ax.set_xticklabels([f'{int(y0)}' for y0 in df['year'].values[::4]], fontsize=9.5)
    ax.set_xlabel('Quarter (2015Q1–2022Q4)', fontsize=10.5)
    ax.set_ylabel(r'Local co-location quotient (Theft $\rightarrow$ Burglary)',
                  fontsize=10.5)
    ax.set_ylim(0.3, 1.30)
    ax.tick_params(labelsize=9.5)
    ax.grid(True, ls=':', lw=0.6, alpha=0.55)
    ax.legend(fontsize=8.4, frameon=False, loc='upper left')
    fig.tight_layout()
    out = RES_DIR / 'fig5_temporal.png'
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'图 5 -> {out}')


if __name__ == '__main__':
    plot_power()
    plot_local_profile()
    plot_temporal()
