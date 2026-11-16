#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ASW-STCLQ 受控模拟实验（v2）
=========================

数据生成机制
------------
研究区 3 km × 3 km，含三类点：
- A（源类型，type 1）、C（对照类型，type 3）：齐次泊松背景点；
- B（目标类型，type 2）：背景泊松点 + **条件聚集点**。

每个点携带连续属性 $z\\sim U(0,10)$。仅当 A 点的 $z\\in[z_1,z_2]=[7,10]$
时，在该 A 点 150 m 内按 $\\mathrm{Poisson}(\\theta)$ 追加 B 点，且这些 B 点的
属性与母点接近（$z_B=\\mathrm{clip}(z_A+\\varepsilon,0,10)$，
$\\varepsilon\\sim\\mathcal N(0,0.3^2)$）。因此 A–B 的额外聚集**只存在于
$z\\in[7,10]$ 这一属性分层内**。

三种对比口径
------------
1. ``asw_stclq``      ：ASW-STCLQ（启用属性加权）——本文方法
2. ``clq_full``   ：标准 CLQ（关闭属性加权）在全样本上运行——现有方法
3. ``clq_oracle`` ：**已知条件区间**，仅在 $z\\in[7,10]$ 子集上运行标准 CLQ
                    ——"若事先知道条件"时的最强基线，用于界定 ASW-STCLQ 的增量价值

实验内容
--------
- 实验一：size（$\\theta=0$）与 power（$\\theta>0$），三种口径
- 实验二：条件定位检验——**校准的条件置换** vs 朴素标签置换 vs oracle
- 实验三：稳健性——属性带宽误设、空间带宽误设、类型占比不均衡
- 实验四：示例算例剖面

输出：``simulation_results_v2/``

Author: ASW-STCLQ Methodology
Date: 2026-09
"""

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

from ASW_STCLQ import ASW_STCLQ, AttributeSpec, AttributeType  # noqa: E402
from asw_stclq_conditional_test import (conditional_localization_test,   # noqa: E402
                                    oracle_subgroup_analysis)

# =============================================================================
# 全局参数
# =============================================================================

REGION_M = 3000.0
LAT_BASE = 51.50
METERS_PER_DEG_LAT = 111000.0

N_A = 200
N_C = 200
N_B0 = 120
BANDWIDTH = 300.0                 # 真值空间带宽
CLUSTER_RADIUS = 150.0
Z_RANGE = (0.0, 10.0)
Z_COND = (7.0, 10.0)
Z_NOISE = 0.3
ATTR_BW = 1.5                     # 真值属性带宽

N_PERM = 199                      # 主实验置换次数
N_PERM_ROBUST = 99                # 稳健性实验置换次数
N_PERM_LOC = 499                  # 定位检验置换次数
ALPHA = 0.05
SRC, TGT = 1, 2                   # A→B

OUT_DIR = Path(__file__).parent / 'simulation_results'
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 数据生成
# =============================================================================

def _meters_to_deg(meters, lat=LAT_BASE):
    return (meters / (METERS_PER_DEG_LAT * np.cos(np.radians(lat))),
            meters / METERS_PER_DEG_LAT)


def _uniform_disk(rng, n, radius):
    r = radius * np.sqrt(rng.uniform(0, 1, n))
    th = rng.uniform(0, 2 * np.pi, n)
    return r * np.cos(th), r * np.sin(th)


def generate_conditional_data(theta, n_a=N_A, n_c=N_C, n_b0=N_B0,
                              seed=None, z_cond=Z_COND, z_noise=Z_NOISE):
    """生成带"属性条件协同"的模拟数据。返回 coords, types, attrs, meta。"""
    rng = np.random.default_rng(seed)
    dlon, dlat = _meters_to_deg(REGION_M)
    lon0, lat0 = -dlon / 2.0, LAT_BASE - dlat / 2.0

    def uniform(n):
        return np.column_stack([lon0 + rng.uniform(0, dlon, n),
                                lat0 + rng.uniform(0, dlat, n)])

    coords_a, z_a = uniform(n_a), rng.uniform(*Z_RANGE, n_a)
    coords_c, z_c = uniform(n_c), rng.uniform(*Z_RANGE, n_c)

    coords_b = [uniform(n_b0)]
    z_b = [rng.uniform(*Z_RANGE, n_b0)]

    cond = (z_a >= z_cond[0]) & (z_a <= z_cond[1])
    extra_c, extra_z = [], []
    for idx in np.where(cond)[0]:
        m = rng.poisson(theta)
        if m <= 0:
            continue
        ox, oy = _uniform_disk(rng, m, CLUSTER_RADIUS)
        extra_c.append(np.column_stack([coords_a[idx, 0] + ox / (METERS_PER_DEG_LAT
                                                                * np.cos(np.radians(LAT_BASE))),
                                        coords_a[idx, 1] + oy / METERS_PER_DEG_LAT]))
        extra_z.append(np.clip(z_a[idx] + rng.normal(0, z_noise, m), *Z_RANGE))

    n_extra = int(sum(len(e) for e in extra_c))
    if n_extra > 0:
        coords_b.append(np.vstack(extra_c))
        z_b.append(np.concatenate(extra_z))

    coords = np.vstack([coords_a, np.vstack(coords_b), coords_c])
    types = np.concatenate([np.ones(n_a, dtype=np.int64),
                            np.full(len(np.vstack(coords_b)), 2, dtype=np.int64),
                            np.full(n_c, 3, dtype=np.int64)])
    attrs = np.concatenate([z_a, np.concatenate(z_b), z_c]).reshape(-1, 1)
    return coords, types, attrs, {'n_cond_a': int(cond.sum()), 'n_extra_b': n_extra,
                                  'n_total': len(coords)}


def make_model(use_attr=True, attr_bw=ATTR_BW):
    specs = [AttributeSpec(name='z', type=AttributeType.CONTINUOUS, bandwidth=attr_bw)]
    return ASW_STCLQ(attribute_specs=specs, use_attribute_weights=use_attr,
                 spatial_cutoff_factor=3.0, verbose=False)


# =============================================================================
# 实验一：size 与 power（三种口径）
# =============================================================================

def run_size_power(theta_grid, n_rep=100, n_perm=N_PERM, verbose=True):
    rows = []
    t0 = time.time()
    for theta in theta_grid:
        for rep in range(n_rep):
            seed = 1000 + rep
            coords, types, attrs, _ = generate_conditional_data(theta, seed=seed)

            # --- 口径 1：ASW-STCLQ（属性加权）---
            m1 = make_model(True)
            r1 = m1.monte_carlo_test_global(coords, types, attrs, BANDWIDTH,
                                            n_permutations=n_perm)
            # --- 口径 2：标准 CLQ（全样本，关闭属性）---
            m2 = make_model(False)
            r2 = m2.monte_carlo_test_global(coords, types, attrs, BANDWIDTH,
                                            n_permutations=n_perm)
            # --- 口径 3：oracle（已知条件区间，仅用子集）---
            r3 = oracle_subgroup_analysis(m1.attribute_specs, coords, types, attrs,
                                          BANDWIDTH, SRC, TGT, 0, Z_COND,
                                          n_permutations=n_perm)

            a, b = SRC - 1, TGT - 1
            rows.append({'theta': theta, 'rep': rep, 'variant': 'asw_stclq',
                         'value': float(r1['observed_gclq'][a, b]),
                         'p': float(r1['p_attract'][a, b]),
                         'sig': bool(r1['p_attract'][a, b] < ALPHA)})
            rows.append({'theta': theta, 'rep': rep, 'variant': 'clq_full',
                         'value': float(r2['observed_gclq'][a, b]),
                         'p': float(r2['p_attract'][a, b]),
                         'sig': bool(r2['p_attract'][a, b] < ALPHA)})
            rows.append({'theta': theta, 'rep': rep, 'variant': 'clq_oracle',
                         'value': r3['mc_clq'], 'p': r3['p_value'],
                         'sig': bool(r3['significant'])})
        if verbose:
            print(f"  theta={theta}: done ({time.time()-t0:.0f}s)")

    df = pd.DataFrame(rows)
    summ = (df.groupby(['theta', 'variant'])
              .agg(n_rep=('sig', 'size'),
                   reject_rate=('sig', 'mean'),
                   mean_value=('value', 'mean'),
                   sd_value=('value', 'std'))
              .reset_index())
    df.to_csv(OUT_DIR / 'exp1_size_power.csv', index=False, encoding='utf-8-sig')
    summ.to_csv(OUT_DIR / 'exp1_summary.csv', index=False, encoding='utf-8-sig')
    return df, summ


# =============================================================================
# 实验二：条件定位（校准 vs 朴素）
# =============================================================================

def run_localization(theta_grid, n_rep=50, n_perm=N_PERM_LOC, verbose=True):
    rows = []
    t0 = time.time()
    for theta in theta_grid:
        for rep in range(n_rep):
            seed = 5000 + rep
            coords, types, attrs, meta = generate_conditional_data(theta, seed=seed)
            m = make_model(True)

            # (a) 校准：属性条件置换
            rc = conditional_localization_test(
                m, coords, types, attrs, BANDWIDTH, SRC, TGT, 0, Z_COND,
                n_permutations=n_perm, permute='attribute', seed=seed)
            # (b) 朴素：标签置换（未校准）
            rn = conditional_localization_test(
                m, coords, types, attrs, BANDWIDTH, SRC, TGT, 0, Z_COND,
                n_permutations=n_perm, permute='label', seed=seed)
            # (c) 关闭属性加权（对照）
            m0 = make_model(False)
            r0 = conditional_localization_test(
                m0, coords, types, attrs, BANDWIDTH, SRC, TGT, 0, Z_COND,
                n_permutations=n_perm, permute='label', seed=seed)

            rows.append({'theta': theta, 'rep': rep, 'variant': 'asw_stclq_calibrated',
                         'mean_in': rc['mean_in'], 'mean_out': rc['mean_out'],
                         'diff': rc['diff_obs'], 'p': rc['p_value'],
                         'sig': bool(rc['p_value'] < ALPHA) if np.isfinite(rc['p_value']) else False})
            rows.append({'theta': theta, 'rep': rep, 'variant': 'asw_stclq_naive',
                         'mean_in': rn['mean_in'], 'mean_out': rn['mean_out'],
                         'diff': rn['diff_obs'], 'p': rn['p_value'],
                         'sig': bool(rn['p_value'] < ALPHA) if np.isfinite(rn['p_value']) else False})
            rows.append({'theta': theta, 'rep': rep, 'variant': 'clq_noattr',
                         'mean_in': r0['mean_in'], 'mean_out': r0['mean_out'],
                         'diff': r0['diff_obs'], 'p': r0['p_value'],
                         'sig': bool(r0['p_value'] < ALPHA) if np.isfinite(r0['p_value']) else False})
        if verbose:
            print(f"  localization theta={theta}: done ({time.time()-t0:.0f}s)")

    df = pd.DataFrame(rows)
    summ = (df.groupby(['theta', 'variant'])
              .agg(n_rep=('sig', 'size'), reject_rate=('sig', 'mean'),
                   mean_diff=('diff', 'mean'), sd_diff=('diff', 'std'),
                   mean_in=('mean_in', 'mean'), mean_out=('mean_out', 'mean'))
              .reset_index())
    df.to_csv(OUT_DIR / 'exp2_localization.csv', index=False, encoding='utf-8-sig')
    summ.to_csv(OUT_DIR / 'exp2_summary.csv', index=False, encoding='utf-8-sig')
    return df, summ


# =============================================================================
# 实验三：稳健性
# =============================================================================

def _scenario_power(theta, seed, coords, types, attrs, bandwidth, attr_bw, n_perm):
    """在给定数据与参数下，返回三种口径的拒绝与否。"""
    m1 = make_model(True, attr_bw)
    r1 = m1.monte_carlo_test_global(coords, types, attrs, bandwidth,
                                    n_permutations=n_perm)
    m2 = make_model(False, attr_bw)
    r2 = m2.monte_carlo_test_global(coords, types, attrs, bandwidth,
                                    n_permutations=n_perm)
    r3 = oracle_subgroup_analysis(m1.attribute_specs, coords, types, attrs,
                                  bandwidth, SRC, TGT, 0, Z_COND,
                                  n_permutations=n_perm)
    a, b = SRC - 1, TGT - 1
    return {
        'asw_stclq': bool(r1['p_attract'][a, b] < ALPHA),
        'clq_full': bool(r2['p_attract'][a, b] < ALPHA),
        'clq_oracle': bool(r3['significant']),
    }


def run_robustness(n_rep=50, theta=1.5, n_perm=N_PERM_ROBUST, verbose=True):
    """
    三个稳健性情景（S2/S3 固定主配置 b_m = 0.3）：
      S1 属性带宽误设：b_m ∈ {0.3, 1.5, 5.0}
      S2 空间带宽误设：BANDWIDTH ∈ {150, 300, 600}（b_m = 0.3）
      S3 类型占比不均衡：N_B0 ∈ {120, 600}（b_m = 0.3）
    """
    rows = []

    scenarios = []
    for ab in (0.3, ATTR_BW, 5.0):
        scenarios.append({'scenario': 'S1_attr_bandwidth', 'level': f'{ab}', 'attr_bw': ab,
                          'bandwidth': BANDWIDTH, 'n_b0': N_B0})
    for bw in (150.0, BANDWIDTH, 600.0):
        scenarios.append({'scenario': 'S2_spatial_bandwidth', 'level': f'{bw:.0f}',
                          'attr_bw': 0.3, 'bandwidth': bw, 'n_b0': N_B0})
    for nb in (N_B0, 600):
        scenarios.append({'scenario': 'S3_type_imbalance', 'level': f'n_b0={nb}',
                          'attr_bw': 0.3, 'bandwidth': BANDWIDTH, 'n_b0': nb})

    t0 = time.time()
    for sc in scenarios:
        for rep in range(n_rep):
            seed = 3000 + rep
            coords, types, attrs, _ = generate_conditional_data(
                theta, seed=seed, n_b0=sc['n_b0'])
            res = _scenario_power(theta, seed, coords, types, attrs,
                                  sc['bandwidth'], sc['attr_bw'], n_perm)
            for variant, ok in res.items():
                rows.append({'scenario': sc['scenario'], 'level': sc['level'],
                             'theta': theta, 'rep': rep, 'variant': variant,
                             'sig': ok})
        if verbose:
            print(f"  {sc['scenario']} / {sc['level']}: done ({time.time()-t0:.0f}s)")

    df = pd.DataFrame(rows)
    summ = (df.groupby(['scenario', 'level', 'variant'])
              .agg(n_rep=('sig', 'size'), reject_rate=('sig', 'mean'))
              .reset_index())
    df.to_csv(OUT_DIR / 'exp3_robustness.csv', index=False, encoding='utf-8-sig')
    summ.to_csv(OUT_DIR / 'exp3_summary.csv', index=False, encoding='utf-8-sig')
    return df, summ


# =============================================================================
# 实验四：示例算例
# =============================================================================

def run_demo(seed=2026, theta=2.0):
    coords, types, attrs, meta = generate_conditional_data(theta, seed=seed)
    m = make_model(True)

    g_attr = m.single_period_global_asw_stclq(coords, types, attrs, BANDWIDTH)['mc_gclq']
    m0 = make_model(False)
    g_no = m0.single_period_global_asw_stclq(coords, types, attrs, BANDWIDTH)['mc_gclq']
    mc = m.monte_carlo_test_global(coords, types, attrs, BANDWIDTH, n_permutations=999)
    orc = oracle_subgroup_analysis(m.attribute_specs, coords, types, attrs,
                                   BANDWIDTH, SRC, TGT, 0, Z_COND, n_permutations=999)

    loc = m.single_period_local_asw_stclq(coords, types, attrs, BANDWIDTH)['mc_lclq']
    loc0 = m0.single_period_local_asw_stclq(coords, types, attrs, BANDWIDTH)['mc_lclq']
    n_a = meta['n_cond_a']
    src_mask = types == SRC
    z_src = attrs[src_mask, 0]
    v_attr = loc[src_mask, SRC - 1, TGT - 1]
    v_no = loc0[src_mask, SRC - 1, TGT - 1]

    bins = np.linspace(0, 10, 11)
    prof = []
    for k in range(10):
        mm = (z_src >= bins[k]) & (z_src < bins[k + 1])
        if mm.sum() > 0:
            prof.append({'z_bin': f'[{bins[k]:.0f},{bins[k+1]:.0f})',
                         'z_mid': float((bins[k] + bins[k + 1]) / 2),
                         'n_A': int(mm.sum()),
                         'mean_attr': float(v_attr[mm].mean()),
                         'mean_noattr': float(v_no[mm].mean()),
                         'frac_gt1_attr': float((v_attr[mm] > 1).mean())})
    pd.DataFrame(prof).to_csv(OUT_DIR / 'exp4_local_profile.csv',
                              index=False, encoding='utf-8-sig')

    rec = []
    for tag, g in (('attr', g_attr), ('noattr', g_no)):
        for a in range(g.shape[0]):
            for b in range(g.shape[1]):
                rec.append({'variant': tag, 'source': a + 1, 'target': b + 1,
                            'value': float(g[a, b])})
    pd.DataFrame(rec).to_csv(OUT_DIR / 'exp4_matrices.csv',
                             index=False, encoding='utf-8-sig')

    return {
        'n_total': len(coords), 'n_A': int((types == 1).sum()),
        'n_B': int((types == 2).sum()), 'n_C': int((types == 3).sum()),
        'n_cond_A': int(meta['n_cond_a']), 'n_extra_B': int(meta['n_extra_b']),
        'global_AB_attr': float(g_attr[SRC - 1, TGT - 1]),
        'global_AB_noattr': float(g_no[SRC - 1, TGT - 1]),
        'p_AB_attr': float(mc['p_attract'][SRC - 1, TGT - 1]),
        'oracle': orc,
        'local_mean_cond_attr': float(v_attr[(z_src >= Z_COND[0]) & (z_src <= Z_COND[1])].mean()),
        'local_mean_other_attr': float(v_attr[(z_src < Z_COND[0]) | (z_src > Z_COND[1])].mean()),
        'local_mean_cond_noattr': float(v_no[(z_src >= Z_COND[0]) & (z_src <= Z_COND[1])].mean()),
        'local_mean_other_noattr': float(v_no[(z_src < Z_COND[0]) | (z_src > Z_COND[1])].mean()),
    }


# =============================================================================
# 主程序
# =============================================================================

def main():
    t0 = time.time()
    print('=' * 70)
    print('ASW-STCLQ Controlled Simulation Study (v2)')
    print('=' * 70)

    print('\n[1/4] Size & power (asw_stclq / clq_full / clq_oracle) ...')
    theta_grid = [0.0, 0.5, 1.0, 2.0]
    _, s1 = run_size_power(theta_grid, n_rep=100)
    print(s1.to_string(index=False))

    print('\n[2/4] Conditional localization (calibrated vs naive vs noattr) ...')
    _, s2 = run_localization([0.0, 2.0], n_rep=50)
    print(s2.to_string(index=False))

    print('\n[3/4] Robustness scenarios ...')
    _, s3 = run_robustness(n_rep=50)
    print(s3.to_string(index=False))

    print('\n[4/4] Demo case ...')
    demo = run_demo()
    print(json.dumps(demo, indent=2, ensure_ascii=False))

    summary = {
        'config': {'region_m': REGION_M, 'true_bandwidth_m': BANDWIDTH,
                   'true_attr_bandwidth': ATTR_BW, 'cluster_radius_m': CLUSTER_RADIUS,
                   'z_cond': list(Z_COND), 'z_noise': Z_NOISE,
                   'n_perm': N_PERM, 'n_perm_robust': N_PERM_ROBUST,
                   'n_perm_localization': N_PERM_LOC, 'alpha': ALPHA},
        'exp1_size_power': s1.to_dict(orient='records'),
        'exp2_localization': s2.to_dict(orient='records'),
        'exp3_robustness': s3.to_dict(orient='records'),
        'exp4_demo': demo,
        'elapsed_sec': round(time.time() - t0, 1),
    }
    with open(OUT_DIR / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'\nAll results -> {OUT_DIR}   ({time.time()-t0:.0f}s)')


if __name__ == '__main__':
    main()
