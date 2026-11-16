"""
表 A2 跨实现一致性验证：ASW-STCLQ（关闭属性加权）vs GTWCLQ MATLAB 移植版
=======================================================================

目的
----
验证论文 2.4.2 节的论断：**在统一分析口径后，ASW-STCLQ（关闭属性加权）与传统
GTWCLQ 属同一估计量**，数值应当一致；若口径不统一，差异会显著放大。

两个口径的定义
--------------
统一口径
    单期全点对 + 标准高斯核（分子与分母均含 0.5 系数）。
    实现方式：向 ``fun_gclqt`` 传入**单个**数据集（而非按期拆分），此时
    ``fixed_or_adaptive=1`` 分支退化为"最后一期与自身比较（排除自身）"，
    恰好等价于 ASW-STCLQ 的单期全点对统计；并以
    ``GTWCLQMatlabPort(use_standard_gaussian=True)`` 统一核函数。

未统一口径
    多期 SDPOT（按期拆分数据、以前若干期对末期构造点对）+ MATLAB 原版
    非对称核（分子 exp(-d²/b²)、分母 exp(-0.5d²/b²)）。

    注意：该口径下时间权重方案、核函数约定与带宽取值均可再变，属**未受控**
    的自由度，不同组合会得到相近但不等同的结果（参考运行约为 7e-2）。
    因此论文表 A2 第二行只报告量级（~7e-2，约 18 倍）而不主张精确位数；
    本脚本为该行打印的精确数值仅供诊断对照，不宜逐位引用。第一行（统一
    口径）则完全受控，可精确复现。

两个口径下 ASW-STCLQ 一侧均为"关闭属性加权、单期全点对、标准高斯核"。

带宽
----
论文表 A2 使用 **3000 m**（该带宽下两实现矩阵均值分别为 0.9942 与 0.9946）。
可通过命令行覆盖：``python consistency_matched.py 500 3000``

残余差异的来源
--------------
统一口径下仍有约 4e-3 的最大绝对差，来自两处：
  1. 距离度量：ASW-STCLQ 用以平均纬度为准的局部平面近似（经度按 111·cos φ̄、
     纬度按 111 km/度），移植版使用精确 Haversine 大圆距离。案例数据纬度
     跨度约 0.08°，cos φ 变化约 0.15%，经高斯核放大后即形成该量级偏差。
  2. 全局期望的自身排除：移植版对 p_B 的对角元做 ``count(B)-1``、分母用
     ``n-1``（即移除自身），ASW-STCLQ 使用 ``count(B)/n``。n = 7902 时二者
     相对差约 1e-4，属次级效应。

运行
----
    python consistency_matched.py            # 论文表 A2 口径（3000 m）
    python consistency_matched.py 500 3000   # 附加 500 m 作为稳健性参照

输出
----
    realdata_results/consistency_matched.csv
    tables/tableA2_consistency.csv

依赖：ASW_STCLQ.py、gtwclq_matlab_port.py、asw_stclq_exported_data/…

Author: ASW-STCLQ Methodology
Date: 2026-09
"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

from ASW_STCLQ import ASW_STCLQ, AttributeSpec, AttributeType          # noqa: E402
from gtwclq_matlab_port import GTWCLQMatlabPort                # noqa: E402

# =============================================================================
# 参数
# =============================================================================

HERE = Path(__file__).parent
DATA_DIR = HERE / 'asw_stclq_exported_data'
OUT_DIR = HERE / 'realdata_results'
TAB_DIR = HERE / 'tables'
OUT_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

REGION = 'City_of_London_Police'
N_PERIODS_USED = 6                 # 与 realdata_rerun.py 一致 -> 7,902 条
CONSISTENCY_BANDWIDTH = 3000.0     # 论文表 A2 使用的带宽（亦供 realdata_rerun.py 调用）
DEFAULT_BANDWIDTHS = [CONSISTENCY_BANDWIDTH]
CUTOFF_FACTOR = 3.0
N_TYPES = 4
DENSITY_TYPE = 2                   # 2 = Gaussian


# =============================================================================
# 数据
# =============================================================================

def load_points(name=REGION, n_periods=N_PERIODS_USED):
    """加载并裁剪到前 n_periods 期。"""
    d = np.load(DATA_DIR / f'{name}_asw_stclq_data.npz')
    coords, types, attrs, periods = (d['coords'], d['types'].astype(np.int64),
                                     d['attributes'], d['time_periods'])
    mask = periods <= n_periods
    return coords[mask], types[mask], attrs[mask], periods[mask]


def make_model():
    """ASW-STCLQ：关闭属性加权（论文表 A2 的口径）。"""
    specs = [
        AttributeSpec('severity', AttributeType.CONTINUOUS, bandwidth=1.0),
        AttributeSpec('time_of_day', AttributeType.CATEGORICAL),
        AttributeSpec('area_type', AttributeType.CATEGORICAL),
    ]
    return ASW_STCLQ(attribute_specs=specs,
                 use_attribute_weights=False,
                 spatial_cutoff_factor=CUTOFF_FACTOR,
                 verbose=False)


def as_datas(coords, types, periods=None):
    """
    打包为移植版要求的 (n, 3) 数组 [lon, lat, type] 列表。

    periods 为 None 时返回单个数据集（单期口径）；否则按期拆分（SDPOT 口径）。
    """
    if periods is None:
        return [np.column_stack([coords[:, 0], coords[:, 1], types.astype(float)])]
    return [np.column_stack([coords[periods == k, 0],
                             coords[periods == k, 1],
                             types[periods == k].astype(float)])
            for k in sorted(np.unique(periods))]


def compare(mat_mc, mat_gt):
    """比较两个 CLQ 矩阵。"""
    diff = np.abs(mat_mc - mat_gt)
    return {
        'asw_stclq_mean': float(mat_mc.mean()),
        'gtwclq_mean': float(mat_gt.mean()),
        'max_abs_diff': float(diff.max()),
        'mean_abs_diff': float(diff.mean()),
        'correlation': float(np.corrcoef(mat_mc.ravel(), mat_gt.ravel())[0, 1]),
    }


# =============================================================================
# 两种口径
# =============================================================================

def scenario_matched(coords, types, attrs, bandwidth):
    """
    统一口径：单期全点对 + 标准高斯核（分子分母均含 0.5）。
    """
    mc = make_model().single_period_global_asw_stclq(
        coords, types, attrs, bandwidth)['mc_gclq']

    port = GTWCLQMatlabPort(use_standard_gaussian=True)
    datas = as_datas(coords, types)                 # 单个数据集 => 单期全点对
    dists = port.distance_all_data_to_data(datas)
    gt = port.fun_gclqt(datas, dists, None, None,
                        density_type=DENSITY_TYPE, fixed_or_adaptive=1,
                        bandwidth=bandwidth, k_near=10,
                        crime_type_n=N_TYPES, no_time=1)
    return mc, gt, 'single-period all-pairs + standard Gaussian'


def scenario_unmatched(coords, types, attrs, periods, bandwidth):
    """
    未统一口径：多期 SDPOT + MATLAB 原版非对称核。
    """
    mc = make_model().single_period_global_asw_stclq(
        coords, types, attrs, bandwidth)['mc_gclq']

    port = GTWCLQMatlabPort(use_standard_gaussian=False)   # 原版非对称核
    datas = as_datas(coords, types, periods)               # 按期拆分 => SDPOT
    dists = port.distance_all_data_to_data(datas)
    gt = port.fun_gclqt(datas, dists, None, None,
                        density_type=DENSITY_TYPE, fixed_or_adaptive=1,
                        bandwidth=bandwidth, k_near=10,
                        crime_type_n=N_TYPES, no_time=1)
    return mc, gt, 'multi-period SDPOT + MATLAB asymmetric kernel'


# =============================================================================
# 主流程
# =============================================================================

def main(bandwidths):
    print('=' * 78)
    print('表 A2  跨实现一致性：ASW-STCLQ（关闭属性加权） vs GTWCLQ MATLAB 移植版')
    print('=' * 78)

    coords, types, attrs, periods = load_points()
    print(f'数据：{REGION}，前 {N_PERIODS_USED} 期，N = {len(coords)}')
    print(f'类型分布：{dict(zip(*np.unique(types, return_counts=True)))}')
    print()

    records = []
    for bw in bandwidths:
        print(f'--- 空间带宽 {bw:.0f} m ---')
        for name, fn in (('统一口径', scenario_matched),
                         ('未统一口径', scenario_unmatched)):
            t0 = time.perf_counter()
            if name == '统一口径':
                mc, gt, cfg = fn(coords, types, attrs, bw)
            else:
                mc, gt, cfg = fn(coords, types, attrs, periods, bw)
            res = compare(mc, gt)
            res.update({'scenario': name, 'bandwidth_m': bw, 'configuration': cfg})
            records.append(res)
            print(f'  {name:<6} MC均值={res["asw_stclq_mean"]:.4f} '
                  f'GT均值={res["gtwclq_mean"]:.4f} | '
                  f'max|Δ|={res["max_abs_diff"]:.3e} '
                  f'mean|Δ|={res["mean_abs_diff"]:.3e} '
                  f'r={res["correlation"]:.4f}  ({time.perf_counter()-t0:.0f}s)')
        print()

    cols = ['scenario', 'bandwidth_m', 'asw_stclq_mean', 'gtwclq_mean',
            'max_abs_diff', 'mean_abs_diff', 'correlation', 'configuration']
    df = pd.DataFrame(records)[cols]

    # 报告约定：统一口径的配置完全受控，论文按精确值报告；未统一口径含未受控
    # 自由度（时间权重方案、核约定、带宽），论文只报量级（~7e-2，约 18 倍），
    # 本表中的精确数值仅供诊断对照，不宜逐位引用。
    df['reporting_note'] = [
        'exact - configuration fully specified'
        if s == '统一口径'
        else 'diagnostic only - paper reports magnitude (~7e-2, ~18x)'
        for s in df['scenario']
    ]

    out_csv = OUT_DIR / 'consistency_matched.csv'
    df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    tab_csv = TAB_DIR / 'tableA2_consistency.csv'
    df.to_csv(tab_csv, index=False, encoding='utf-8-sig')
    print(f'结果 -> {out_csv}\n     -> {tab_csv}')

    # 结论
    print()
    for bw in bandwidths:
        sub = df[df.bandwidth_m == bw].set_index('scenario')
        if {'统一口径', '未统一口径'} <= set(sub.index):
            m, u = sub.loc['统一口径'], sub.loc['未统一口径']
            print(f'带宽 {bw:.0f} m：口径统一后 max|Δ| 由 {u["max_abs_diff"]:.2e} '
                  f'降至 {m["max_abs_diff"]:.2e}（约 '
                  f'{u["max_abs_diff"] / m["max_abs_diff"]:.0f} 倍），'
                  f'相关系数由 {u["correlation"]:.4f} 升至 {m["correlation"]:.4f}。')
    print('结论：统一口径后两实现高度一致，ASW-STCLQ（关闭属性加权）与 GTWCLQ '
          '确为同一估计量；未统一口径下的差异主要源于配置而非方法。')


if __name__ == '__main__':
    bw_args = [float(a) for a in sys.argv[1:]] or DEFAULT_BANDWIDTHS
    main(bw_args)
