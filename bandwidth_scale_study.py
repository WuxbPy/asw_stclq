"""
ASW-STCLQ 带宽尺度效应研究（论文 4.5 节 / 表 9 / 图 3）
====================================================

复现论文"带宽尺度约束"：当邻域捕获比例 rho 不可忽略时，
协同区位熵矩阵会被机械地压缩至 1 附近，产生虚假的"无协同"结论。

定义（2026-09 修订）
-------------------
    rho = kbar(b) / N

即"一个典型邻域平均捕获了全部点中的多大比例"；kbar(b) 为带宽 b 内的平均
邻居数，N 为样本量。

该口径等价于面积形式 rho = pi*b^2 / A_eff（A_eff = N/d_hat 为点密度有效面积），
但无需界定"研究区"、对离群点稳健，且恒在 [0,1] 内。

> 原脚本采用"全体点包围盒面积"口径。在点高度聚集时该面积会被少数离群点放大，
> 致使 rho 被严重低估（本数据实测低估 30 倍以上），从而失去预警作用。
> 修订依据见 `../../../IJGI/rho口径修订说明.md`；为便于对照，输出中同时保留
> 旧口径列 `rho_bbox_legacy`。

运行
----
    python bandwidth_scale_study.py

输出
----
    simulation_results/table9_bandwidth_scale.csv   表 9 原始数据
    figures/fig_bandwidth_rho.png                   图 3

依赖：ASW_STCLQ.py、asw_stclq_exported_data/City_of_London_Police_asw_stclq_data.npz

Author: ASW-STCLQ Methodology
Date: 2026-09
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

from ASW_STCLQ import ASW_STCLQ, AttributeSpec, AttributeType  # noqa: E402

# =============================================================================
# 参数
# =============================================================================

HERE = Path(__file__).parent
DATA_DIR = HERE / 'asw_stclq_exported_data'
OUT_DIR = HERE / 'simulation_results'
FIG_DIR = HERE / 'figures'
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

REGION = 'City_of_London_Police'
N_PERIODS_USED = 6            # 与 realdata_rerun.py 一致：仅使用前 6 期（7,902 条）
BANDWIDTHS = [150, 300, 500, 800, 1200, 2000, 3000, 5000]   # 米
CUTOFF_FACTOR = 3.0           # 高斯核截断系数（见 ASW_STCLQ.spatial_cutoff_factor）
RHO_THRESHOLD = 0.01          # 论文建议的 rho 上限

METERS_PER_DEG_LAT = 111000.0
TYPE_NAMES = {1: 'Burglary', 2: 'Robbery', 3: 'Theft', 4: 'Vehicle Crime'}
# 论文表 9 末列：盗窃 -> 入室盗窃
SOURCE_TYPE, TARGET_TYPE = 3, 1


# =============================================================================
# 工具函数
# =============================================================================

def load_region(name=REGION, n_periods=N_PERIODS_USED):
    """加载犯罪点数据并裁剪到前 n_periods 期。"""
    d = np.load(DATA_DIR / f'{name}_asw_stclq_data.npz')
    coords, types, attrs, periods = (d['coords'], d['types'],
                                     d['attributes'], d['time_periods'])
    mask = periods <= n_periods
    return coords[mask], types[mask].astype(np.int64), attrs[mask], periods[mask]


def study_area_m2(coords):
    """
    研究区面积（m^2），采用与核距离度量一致的局部平面近似。

    经度方向尺度用平均纬度的 cos 缩放，保证 rho 与核的实际覆盖范围一致。
    """
    mean_lat = float(np.mean(coords[:, 1]))
    scale_lon = METERS_PER_DEG_LAT * np.cos(np.radians(mean_lat))
    scale_lat = METERS_PER_DEG_LAT
    width = (coords[:, 0].max() - coords[:, 0].min()) * scale_lon
    height = (coords[:, 1].max() - coords[:, 1].min()) * scale_lat
    return float(width * height)


def mean_neighbors_within(tree, coords, radius_m, scale_lon, scale_lat,
                          sample=4000, seed=1):
    """
    带宽内平均邻居数（不含自身）—— rho 的实测口径。

    **必须按与核函数同一的各向异性距离计数**：
    :math:`d^{2} = (\\Delta\\text{lon}\\cdot s_{\\text{lon}})^{2}
    + (\\Delta\\text{lat}\\cdot s_{\\text{lat}})^{2} \\le b^{2}`。

    改用"以两个方向缩放的较小者为半径的圆"（``radius_m / min(s_lon, s_lat)``）
    近似代替会在纬度方向把搜索半径放大约 :math:`1/\\cos\\varphi` 倍——本文
    案例纬度约 51.5°，即 1.61 倍——使 :math:`\\bar{k}` 与 :math:`\\rho`
    系统性偏高 27%–41%（150–500 m 区间实测）。本函数先用保守圆取候选
    （各向异性椭圆的超集），再精确过滤，故无重复计数、无遗漏。
    """
    n = len(coords)
    # sample=0（或为负）表示全量枚举：点数不多时应优先使用，以消除抽样噪声
    # （单次 4,000 点抽样的相对标准误约 10%，足以让定位出的带宽偏移十几个百分点）。
    if sample and 0 < sample < n:
        idx = np.random.default_rng(seed).choice(n, size=sample, replace=False)
    else:
        idx = np.arange(n)
    smin = min(scale_lon, scale_lat)

    candidates = tree.query_ball_point(coords[idx], radius_m / smin)
    r2 = radius_m * radius_m
    total = 0
    for i, cand in zip(idx, candidates):
        if len(cand) == 0:
            continue
        cand = np.asarray(cand, dtype=np.int64)
        dx = (coords[cand, 0] - coords[i, 0]) * scale_lon
        dy = (coords[cand, 1] - coords[i, 1]) * scale_lat
        total += int(np.count_nonzero(dx * dx + dy * dy <= r2)) - 1
    return total / len(idx)


def rho_mass(kbar, n_points):
    """邻域捕获比例 rho = kbar(b)/N（论文 2.4.1 节口径）。"""
    return float(kbar / n_points)


def rho_bbox(bandwidth, area_m2):
    """旧口径（全体点包围盒面积比），仅作对照，不建议使用。"""
    return float(np.pi * bandwidth ** 2 / area_m2)


# =============================================================================
# 主流程
# =============================================================================

def main():
    print('=' * 74)
    print('ASW-STCLQ 带宽尺度效应研究（表 9 / 图 3）')
    print('=' * 74)

    coords, types, attrs, _ = load_region()
    area = study_area_m2(coords)
    n_pts = len(coords)
    tree = cKDTree(coords)
    mean_lat = float(coords[:, 1].mean())
    scale_lon = METERS_PER_DEG_LAT * np.cos(np.radians(mean_lat))
    scale_lat = METERS_PER_DEG_LAT

    print(f'数据：{REGION}，前 {N_PERIODS_USED} 期，N = {n_pts}')
    print(f'全包围盒面积 A = {area / 1e6:.2f} km^2（旧口径用；新口径不使用）')

    # 关闭属性加权口径（论文表 9 的口径）
    specs = [
        AttributeSpec('severity', AttributeType.CONTINUOUS, bandwidth=1.0),
        AttributeSpec('time_of_day', AttributeType.CATEGORICAL),
        AttributeSpec('area_type', AttributeType.CATEGORICAL),
    ]
    model = ASW_STCLQ(attribute_specs=specs,
                  use_attribute_weights=False,
                  spatial_cutoff_factor=CUTOFF_FACTOR,
                  verbose=False)

    rows = []
    for b in BANDWIDTHS:
        # 全量枚举：n = 7,902 时八个带宽合计仅约数秒，可换取完全确定的结果
        kbar = mean_neighbors_within(tree, coords, float(b), scale_lon,
                                     scale_lat, sample=0)
        res = model.single_period_global_asw_stclq(coords, types, attrs, float(b))
        m = res['mc_gclq']
        rows.append({
            'bandwidth_m': b,
            'kbar': kbar,
            'rho': rho_mass(kbar, n_pts),
            'rho_bbox_legacy': rho_bbox(b, area),
            'mean': float(np.mean(m)),
            'std': float(np.std(m)),
            'max': float(np.max(m)),
            'min': float(np.min(m)),
            'theft_to_burglary': float(m[SOURCE_TYPE - 1, TARGET_TYPE - 1]),
        })
        print(f'  b = {b:>5.0f} m | kbar = {rows[-1]["kbar"]:>7.0f} | '
              f'rho = {rows[-1]["rho"]*100:>6.2f}% | '
              f'mean = {rows[-1]["mean"]:.4f} | std = {rows[-1]["std"]:.4f} | '
              f'盗窃→入室 = {rows[-1]["theft_to_burglary"]:.3f}')

    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / 'table9_bandwidth_scale.csv'
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f'\n表 9 原始数据 -> {csv_path}')
    # 论文表格目录下的副本（README 的"表 ↔ 脚本"对照表指向此处）
    tbl_dir = HERE / 'tables'
    tbl_dir.mkdir(exist_ok=True)
    df.to_csv(tbl_dir / 'table9_bandwidth_scale.csv', index=False,
              encoding='utf-8-sig')
    print(f'表 9 副本     -> {tbl_dir / "table9_bandwidth_scale.csv"}')

    # -------------------------------------------------------------------------
    # 图 3
    # -------------------------------------------------------------------------
    _plot_bandwidth_rho(df)

    # 记录关键结论，便于核对正文数值
    summary = {
        'region': REGION,
        'n_points': int(n_pts),
        'bbox_area_km2': round(area / 1e6, 3),
        'rho_definition': 'kbar(b) / N  (equivalent to pi*b^2 / A_eff)',
        'cutoff_factor': CUTOFF_FACTOR,
        'kbar_at_150m': round(float(df.loc[df.bandwidth_m == 150, 'kbar'].iloc[0]), 1),
        'kbar_at_5000m': round(float(df.loc[df.bandwidth_m == 5000, 'kbar'].iloc[0]), 1),
        'rho_at_150m': round(float(df.loc[df.bandwidth_m == 150, 'rho'].iloc[0]), 5),
        'rho_at_5000m': round(float(df.loc[df.bandwidth_m == 5000, 'rho'].iloc[0]), 5),
        'rho_threshold_satisfied_by_any_bandwidth': bool((df.rho <= RHO_THRESHOLD).any()),
        'std_at_150m': round(float(df.loc[df.bandwidth_m == 150, 'std'].iloc[0]), 4),
        'std_at_5000m': round(float(df.loc[df.bandwidth_m == 5000, 'std'].iloc[0]), 4),
        'mean_at_150m': round(float(df.loc[df.bandwidth_m == 150, 'mean'].iloc[0]), 4),
        'mean_at_5000m': round(float(df.loc[df.bandwidth_m == 5000, 'mean'].iloc[0]), 4),
    }
    with open(OUT_DIR / 'table9_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'摘要 -> {OUT_DIR / "table9_summary.json"}')
    print('\n结论：rho 由 %.2f%% 增至 %.2f%% 时，矩阵标准差由 %.4f 降至 %.4f，'
          '均值由 %.4f 升至 %.4f。'
          % (summary['rho_at_150m'] * 100, summary['rho_at_5000m'] * 100,
             summary['std_at_150m'], summary['std_at_5000m'],
             summary['mean_at_150m'], summary['mean_at_5000m']))


def _plot_bandwidth_rho(df):
    """图 3：协同区位熵随带宽尺度的压缩效应。"""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['DejaVu Serif'],
        'mathtext.fontset': 'dejavuserif',
        'axes.linewidth': 0.8,
    })

    fig, ax = plt.subplots(figsize=(6.2, 4.4))

    # 建议区间 rho <= 0.01（本数据所有带宽均落在其右侧）
    ax.axvspan(0.005, RHO_THRESHOLD, color='#7fbf7f',
               alpha=0.22, lw=0, zorder=0,
               label=r'Recommended $\rho \lesssim 0.01$')

    ax.plot(df.rho, df['std'], 'o-', color='#c0392b', lw=1.9, ms=6,
            label='Matrix SD')
    ax.plot(df.rho, df['mean'], 's--', color='#2c5f8f', lw=1.9, ms=6,
            label='Matrix mean')

    ax.set_xscale('log')
    ax.set_xlim(0.005, df.rho.max() * 1.3)
    ax.set_xlabel(r'Neighbourhood capture fraction  $\rho = \bar{k}(b)/N$',
                  fontsize=10.5)
    ax.set_ylabel('Global matrix statistic', fontsize=10.5)
    ax.set_ylim(0.0, 1.05)
    ax.tick_params(labelsize=9.5)
    ax.grid(True, which='major', ls=':', lw=0.6, alpha=0.55)
    ax.grid(True, which='minor', ls=':', lw=0.35, alpha=0.3)
    ax.legend(fontsize=9, frameon=False, loc='center left')

    # 顶部标出带宽刻度
    ax2 = ax.twiny()
    ax2.set_xscale('log')
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(df.rho.values)
    ax2.set_xticklabels([f'{int(b)}' for b in df.bandwidth_m], fontsize=8.5)
    ax2.set_xlabel('Spatial bandwidth $b$ (m)', fontsize=10)
    ax2.tick_params(axis='x', which='both', length=0)
    for s in ('top', 'bottom', 'left', 'right'):
        ax2.spines[s].set_visible(False)

    fig.tight_layout()
    out = FIG_DIR / 'fig_bandwidth_rho.png'
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'图 3 -> {out}')


if __name__ == '__main__':
    main()
