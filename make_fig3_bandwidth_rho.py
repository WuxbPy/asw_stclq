#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""重绘图 3：芝加哥犯罪数据下协同区位熵的带宽尺度压缩效应（论文 4.5 节）。
读取 chicago_results/table9_bandwidth_scale.csv，输出 figures/fig_bandwidth_rho.png。
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
CSV = HERE / 'chicago_results' / 'table9_bandwidth_scale.csv'
OUT = HERE / 'figures' / 'fig_bandwidth_rho.png'
RHO_THRESHOLD = 0.01

df = pd.read_csv(CSV)
df = df.dropna(subset=['std'])

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
                     'mathtext.fontset': 'dejavuserif', 'axes.linewidth': 0.8})
fig, ax = plt.subplots(figsize=(6.2, 4.4))

xmin = df.rho.min() * 0.7
ax.axvspan(xmin, RHO_THRESHOLD, color='#7fbf7f', alpha=0.22, lw=0, zorder=0,
           label=r'Recommended $\rho \lesssim 0.01$')
ax.plot(df.rho, df['std'], 'o-', color='#c0392b', lw=1.9, ms=6, label='Matrix SD')
ax.plot(df.rho, df['mean'], 's--', color='#2c5f8f', lw=1.9, ms=6, label='Matrix mean')

ax.set_xscale('log')
ax.set_xlim(xmin, df.rho.max() * 1.3)
ax.set_ylim(0.0, 1.15)
ax.set_xlabel(r'Neighbourhood capture fraction $\rho = \bar{k}(b_{s})/N$', fontsize=10.5)
ax.set_ylabel('Global matrix statistic', fontsize=10.5)
ax.tick_params(labelsize=9.5)
ax.grid(True, which='major', ls=':', lw=0.6, alpha=0.55)
ax.grid(True, which='minor', ls=':', lw=0.35, alpha=0.3)
ax.legend(fontsize=9, frameon=False, loc='center left')

ax2 = ax.twiny()
ax2.set_xscale('log')
ax2.set_xlim(ax.get_xlim())
ax2.set_xticks(df.rho.values)
ax2.set_xticklabels([f'{int(b)}' for b in df.bandwidth_m], fontsize=8.5)
ax2.set_xlabel(r'Spatial bandwidth $b_{s}$ (m)', fontsize=10)
ax2.tick_params(axis='x', which='both', length=0)
for s in ('top', 'bottom', 'left', 'right'):
    ax2.spines[s].set_visible(False)

fig.tight_layout()
fig.savefig(OUT, dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print('图 3 ->', OUT)
