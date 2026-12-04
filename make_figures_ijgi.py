"""
ASW-STCLQ 论文图件生成脚本（Figure 2 / Figure 3）
================================================

注意：本脚本生成的是 IJGI 论文（Wu et al., 2026, 12(12):544）的 Figure 2 / Figure 3，
      与 SoftwareX 稿件无关。SoftwareX 的 Figure 1–4 由 scripts/make_figures.py 生成。

本脚本只从已保存的结果 CSV 绘图，不重跑任何模拟，因此可在秒级完成、
且与论文正文表格数值严格一致。

对应关系
--------
    Figure 2 <- revision2_results/S1_bandwidth_rules.csv   全局检出功效（200 次重复）
    Figure 3 <- revision_results/revD_local_profile.csv     按属性分箱的局部份额剖面

    注意：simulation_results/exp1_summary.csv（100 次重复）与
    simulation_results/exp4_local_profile.csv 是早期版本的结果文件，
    已被上面两个文件取代，论文的 Table 4 与 Table 9 均取自已取代后的版本。
    这里只读取取代后的文件，保证图、表、正文三者数值一致。

    （Figure 1 由 revision2/make_fig1_framework.py 生成；
      Figure 4 由 revision2/fig4_chicago_maps.py 生成；
      Figure 5 / 6 由 bandwidth_scale_study.py 与时间序列脚本生成。）

运行
----
    python make_figures_ijgi.py

输出
----
    figures/fig_power.png           (Figure 2)
    figures/fig_local_profile.png   (Figure 3)

Author: ASW-STCLQ Methodology
Date: 2026-11
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# =============================================================================
# 路径与样式
# =============================================================================

HERE = Path(__file__).parent
REV2_DIR = HERE / 'revision2_results'
REV_DIR = HERE / 'revision_results'
FIG_DIR = HERE / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
DPI = 400

# 四种口径的显示名与配色（与论文正文表述一致；旧稿的 "MC-CLQ" 已弃用）
COL = {
    'asw':    dict(label='ASW-STCLQ', color='#c0392b', marker='o', ls='-', lw=2.0),
    'full':   dict(label='CLQ (full sample)', color='#7f8c8d', marker='^', ls='--'),
    'coarse': dict(label='CLQ (coarse stratification)', color='#d68910',
                   marker='D', ls='-.'),
    'oracle': dict(label='CLQ (oracle subset)', color='#2c5f8f', marker='s', ls=':'),
}

# 属性条件区间（式 (14) 的生成机制：z in [7, 10]）
COND_INTERVAL = (7.0, 10.0)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif'],
    'mathtext.fontset': 'dejavuserif',
    'axes.linewidth': 0.8,
})


# =============================================================================
# Figure 2：全局检出功效
# =============================================================================

def plot_power():
    """Figure 2：四种口径的全局检出功效随条件协同强度 theta 的变化。

    数据源为 200 次重复的带宽规则实验（S1），与论文 Table 4 同源，
    因此图中每个标记点都能在 Table 4 中找到对应单元格。
    """
    df = pd.read_csv(REV2_DIR / 'S1_bandwidth_rules.csv').sort_values('theta')

    fig, ax = plt.subplots(figsize=(6.4, 4.75))

    ax.axhline(ALPHA, color='k', ls=(0, (4, 3)), lw=1.0, alpha=0.75,
               label=r'Nominal level $\alpha = 0.05$')

    series = [
        ('asw',    'rej_oracle_bw'),
        ('full',   'rej_clq_full'),
        ('coarse', 'rej_clq_coarse'),
        ('oracle', 'rej_clq_oracle'),
    ]
    for key, col in series:
        st = COL[key]
        ax.plot(df.theta, df[col], ls=st['ls'], marker=st['marker'],
                color=st['color'], lw=st.get('lw', 1.9), ms=6, label=st['label'])

    ax.set_xlabel(r'Conditional co-location strength $\theta$', fontsize=11)
    ax.set_ylabel('Rejection rate (power)', fontsize=11)
    ax.set_xlim(-0.08, 2.08)
    ax.set_ylim(-0.02, 1.04)
    ax.tick_params(labelsize=10)
    ax.grid(True, ls=':', lw=0.6, alpha=0.55)
    ax.legend(fontsize=9.4, frameon=False, loc='upper center',
              bbox_to_anchor=(0.5, -0.20), ncol=2, columnspacing=1.4)

    fig.tight_layout()
    out = FIG_DIR / 'fig_power.png'
    fig.savefig(out, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Figure 2 -> {out}')


# =============================================================================
# Figure 3：局部份额剖面
# =============================================================================

def plot_local_profile():
    """Figure 3：按属性 z 分箱的局部份额剖面（双面板）。

    数值与论文 Table 9 逐行一致（revision_results/revD_local_profile.csv）。
    """
    df = pd.read_csv(REV_DIR / 'revD_local_profile.csv').sort_values('z_mid')

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.25))

    # ---- (a) 局部份额均值 ----
    ax = axes[0]
    ax.axvspan(*COND_INTERVAL, color='#f2c14e', alpha=0.25, lw=0, zorder=0)
    ax.axhline(1.0, color='k', ls=(0, (4, 3)), lw=1.0, alpha=0.75)
    ax.plot(df.z_mid, df.mean_attr, 'o-', color=COL['asw']['color'], lw=2.0,
            ms=5.0, label=COL['asw']['label'])
    ax.plot(df.z_mid, df.mean_noattr, 's--', color=COL['oracle']['color'], lw=1.9,
            ms=5.0, label='CLQ (weight off)')
    ax.set_xlabel(r'Attribute $z$', fontsize=12)
    ax.set_ylabel('Mean local share', fontsize=12)
    ax.set_xlim(0, 10)
    ax.set_ylim(0.4, 1.95)
    ax.tick_params(labelsize=11)
    ax.grid(True, ls=':', lw=0.6, alpha=0.55)
    ax.legend(fontsize=10.2, frameon=False, loc='upper left')
    ax.set_title('(a) Mean local share', fontsize=11.5)

    # ---- (b) 局部份额大于 1 的 A 点比例 ----
    ax = axes[1]
    ax.axvspan(*COND_INTERVAL, color='#f2c14e', alpha=0.25, lw=0, zorder=0)
    ax.plot(df.z_mid, df.frac_gt1_attr, 'o-', color=COL['asw']['color'], lw=2.0,
            ms=5.0, label=COL['asw']['label'])
    ax.set_xlabel(r'Attribute $z$', fontsize=12)
    ax.set_ylabel(r'Share of $A$ points $>1$', fontsize=12)
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.03, 1.06)
    ax.tick_params(labelsize=11)
    ax.grid(True, ls=':', lw=0.6, alpha=0.55)
    ax.legend(fontsize=10.2, frameon=False, loc='upper left')
    ax.set_title(r'(b) Proportion exceeding 1', fontsize=11.5)

    fig.tight_layout()
    out = FIG_DIR / 'fig_local_profile.png'
    fig.savefig(out, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Figure 3 -> {out}')


# =============================================================================
# 入口
# =============================================================================

def main():
    print('=' * 74)
    print('ASW-STCLQ 图件生成（Figure 2 / Figure 3）')
    print('=' * 74)
    plot_power()
    plot_local_profile()

    # 打印关键数值，便于与 Table 4 / Table 9 核对
    s = pd.read_csv(REV2_DIR / 'S1_bandwidth_rules.csv').set_index('theta')
    print('\n核对（Table 4 的 ASW-STCLQ 列）：')
    for th in (0.0, 0.5, 1.0, 2.0):
        print(f'  theta = {th:<4} rej_oracle_bw = {s.loc[th, "rej_oracle_bw"]:.3f}  '
              f'(Table 4: {round(s.loc[th, "rej_oracle_bw"], 2):.2f})')
    p = pd.read_csv(REV_DIR / 'revD_local_profile.csv')
    hi = p[p.z_mid >= 7.0]
    print(f'\n核对（Table 9，条件区间内 ASW-STCLQ 局部均值）：'
          f'{hi.mean_attr.min():.3f} - {hi.mean_attr.max():.3f}'
          f'（正文 1.77-1.85）')


if __name__ == '__main__':
    main()
