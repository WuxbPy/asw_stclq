#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
真实数据重跑（修正版代码）
==========================

在修复后的 ASW_STCLQ 实现上重跑论文第 4 章所需结果：

1. 数据描述（City of London Police，前 6 期合并）
2. 全局矩阵（含属性加权 / 不含属性）及蒙特卡洛显著性（含 FDR）
3. 条件局部 ASW-STCLQ 均值（含随机化检验与 FDR）
4. 计算性能（ASW-STCLQ 在 7,902 / 139,001 条记录上的耗时；
   GTWCLQ MATLAB 移植版在 7,902 条上的耗时）
5. 口径一致性验证：ASW-STCLQ(无属性) vs GTWCLQ 移植版

注意
----
数据中的三个"属性"（severity / time_of_day / area_type）为构造变量
（见 ``英国犯罪数据合并与导出.py``）：severity 由犯罪类型派生、time_of_day
为模拟抽样、area_type 为径向环带。因此条件分析结果**不具备犯罪学解释效力**，
仅用于演示计算流程。

Outputs
-------
``realdata_results/`` 目录下：descriptive.json / global_matrices.csv /
global_tests.csv / conditional_local.csv / performance.csv / consistency.json

Author: ASW-STCLQ Real-data Rerun
Date: 2026-09
"""

import io
import json
import time
import contextlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

from ASW_STCLQ import (ASW_STCLQ, AttributeSpec, AttributeType,           # noqa: E402
                   AttributeBandwidthSelector, benjamini_hochberg_fdr)

DATA_DIR = Path(__file__).parent / 'asw_stclq_exported_data'
OUT_DIR = Path(__file__).parent / 'realdata_results'
OUT_DIR.mkdir(parents=True, exist_ok=True)

BANDWIDTH = 500.0         # 空间带宽（米）：须使核邻域面积远小于研究区面积
N_PERM = 999              # 置换次数
ALPHA = 0.05
N_PERIODS_USED = 6        # 仅使用前 6 期（后期记录超出研究区范围）

TYPE_NAMES = {1: 'Burglary', 2: 'Robbery', 3: 'Theft', 4: 'Vehicle Crime'}


# =============================================================================
# 数据加载
# =============================================================================

def load_region(name, n_periods=N_PERIODS_USED):
    """加载并裁剪到前 n_periods 期。"""
    d = np.load(DATA_DIR / f'{name}_asw_stclq_data.npz')
    coords, types, attrs, periods = d['coords'], d['types'], d['attributes'], d['time_periods']
    mask = periods <= n_periods
    return coords[mask], types[mask].astype(np.int64), attrs[mask], periods[mask]


def make_specs(attrs, use_silverman=True):
    """构建属性规格；连续属性带宽由 Silverman 规则确定。"""
    bw = None
    if use_silverman:
        bw = AttributeBandwidthSelector.silverman_rule(attrs[:, 0])
    return [
        AttributeSpec(name='severity', type=AttributeType.CONTINUOUS, bandwidth=bw),
        AttributeSpec(name='time_of_day', type=AttributeType.CATEGORICAL),
        AttributeSpec(name='area_type', type=AttributeType.CATEGORICAL),
    ], bw


def make_model(specs, use_attr):
    return ASW_STCLQ(attribute_specs=specs, use_attribute_weights=use_attr,
                 spatial_cutoff_factor=3.0, verbose=False)


# =============================================================================
# 条件局部分析
# =============================================================================

def conditional_local_analysis(model, coords, types, attrs, bandwidth,
                               src_type, tgt_type, conditions, n_perm=999, seed=42):
    """
    对源类型的点，按属性条件分组，比较组内局部 ASW-STCLQ 均值与其余点。

    同时给出两种检验：朴素标签置换（``p_naive``）与**校准的属性条件置换**
    （``p_calibrated``）。后者通过在全部点上重排属性列构造零分布，
    是 ASW-STCLQ 下有效的定位检验（见 ``asw_stclq_conditional_test`` 模块说明）。

    另给出 oracle 基线：若已知道该条件组合，直接在该子集上运行标准 CLQ。
    """
    with contextlib.redirect_stdout(io.StringIO()):
        res = model.single_period_local_asw_stclq(coords, types, attrs, bandwidth)
    loc = res['mc_lclq'][:, src_type - 1, tgt_type - 1]

    src_mask = types == src_type
    src_vals = loc[src_mask]
    src_attrs = attrs[src_mask]
    n_src = len(src_vals)

    # 预先排序多次属性置换的数据（校准检验共用）
    rng = np.random.default_rng(seed)
    perm_attrs_list = []
    for _ in range(max(49, n_perm // 4)):
        ap = attrs.copy()
        ap[:, 0] = rng.permutation(attrs[:, 0])
        perm_attrs_list.append(ap)

    rows = []
    for cond in conditions:
        m = np.ones(n_src, dtype=bool)
        for attr_idx, val in cond['filter'].items():
            m &= (src_attrs[:, attr_idx] == val)
        n_g = int(m.sum())

        if n_g < 5 or (~m).sum() < 5:
            rows.append({'condition': cond['name'], 'n_group': n_g,
                         'mean_group': np.nan, 'mean_rest': np.nan, 'diff': np.nan,
                         'p_naive': np.nan, 'p_calibrated': np.nan,
                         'oracle_clq': np.nan, 'oracle_p': np.nan})
            continue

        g, r = src_vals[m], src_vals[~m]
        diff = float(g.mean() - r.mean())

        # --- 朴素标签置换 ---
        rng2 = np.random.default_rng(seed + 1)
        cnt = 0
        for _ in range(n_perm):
            perm = rng2.permutation(n_src)
            if (src_vals[perm[:n_g]].mean() - src_vals[perm[n_g:]].mean()) >= diff:
                cnt += 1
        p_naive = (cnt + 1) / (n_perm + 1)

        # --- 校准的属性条件置换 ---
        # 若模型未启用属性加权，属性置换为零分布的退化情形（每次结果相同），
        # 此时标签置换即为有效检验，直接复用其结果以避免无谓计算。
        if not model.use_attribute_weights:
            rows.append({
                'condition': cond['name'], 'n_group': n_g,
                'n_subset': int(sub_mask_for(attrs, cond).sum()),
                'mean_group': float(g.mean()), 'mean_rest': float(r.mean()),
                'diff': diff, 'p_naive': float(p_naive),
                'p_calibrated': float(p_naive),
                'oracle_clq': np.nan, 'oracle_p': np.nan,
                'frac_gt1': float((g > 1).mean()),
            })
            continue

        cnt_c, n_valid = 0, 0
        for ap in perm_attrs_list:
            lp = _local_for_perm(model, coords, types, ap, bandwidth, src_type, tgt_type)
            vp = lp[src_mask]
            zp = ap[src_mask]
            ok = np.ones(len(vp), dtype=bool)
            for attr_idx, val in cond['filter'].items():
                ok &= (zp[:, attr_idx] == val)
            if ok.sum() < 5 or (~ok).sum() < 5:
                continue
            n_valid += 1
            if (vp[ok].mean() - vp[~ok].mean()) >= diff:
                cnt_c += 1
        p_cal = (cnt_c + 1) / (n_valid + 1) if n_valid > 0 else np.nan

        # --- oracle：已知条件组合，直接在子集上运行标准 CLQ ---
        sub = np.ones(len(types), dtype=bool)
        for attr_idx, val in cond['filter'].items():
            sub &= (attrs[:, attr_idx] == val)
        oracle_val, oracle_p = np.nan, np.nan
        if sub.sum() >= 30 and len(np.unique(types[sub])) >= 2:
            m0 = ASW_STCLQ(attribute_specs=model.attribute_specs,
                       use_attribute_weights=False, verbose=False)
            with contextlib.redirect_stdout(io.StringIO()):
                ro = m0.monte_carlo_test_global(coords[sub], types[sub], attrs[sub],
                                                bandwidth, n_permutations=199)
            if ro['observed_gclq'].shape[0] > src_type - 1:
                oracle_val = float(ro['observed_gclq'][src_type - 1, tgt_type - 1])
                oracle_p = float(ro['p_attract'][src_type - 1, tgt_type - 1])

        rows.append({
            'condition': cond['name'], 'n_group': n_g,
            'n_subset': int(sub.sum()),
            'mean_group': float(g.mean()), 'mean_rest': float(r.mean()),
            'diff': diff, 'p_naive': float(p_naive), 'p_calibrated': float(p_cal),
            'oracle_clq': oracle_val, 'oracle_p': oracle_p,
            'frac_gt1': float((g > 1).mean()),
        })

    df = pd.DataFrame(rows)
    for col, out in (('p_naive', 'p_naive_fdr'), ('p_calibrated', 'p_cal_fdr')):
        if col in df and df[col].notna().any():
            df[out] = benjamini_hochberg_fdr(df[col].fillna(1.0).values)
    return df


def _local_for_perm(model, coords, types, attrs_perm, bandwidth, src_type, tgt_type):
    """计算一次属性置换下的局部 ASW-STCLQ（内部使用）。"""
    with contextlib.redirect_stdout(io.StringIO()):
        res = model.single_period_local_asw_stclq(coords, types, attrs_perm, bandwidth)
    return res['mc_lclq'][:, src_type - 1, tgt_type - 1]


def sub_mask_for(attrs, cond):
    """返回满足条件组合的全体点掩码（all types）。"""
    m = np.ones(len(attrs), dtype=bool)
    for attr_idx, val in cond['filter'].items():
        m &= (attrs[:, attr_idx] == val)
    return m


# =============================================================================
# 主流程
# =============================================================================

def main():
    t_all = time.time()
    report = {}

    # ---------------- 1. 数据描述 ----------------
    print('[1/5] Descriptive statistics ...')
    coords, types, attrs, periods = load_region('City_of_London_Police')
    n = len(coords)
    counts = np.bincount(types, minlength=5)[1:5]
    desc = {
        'region': 'City of London Police',
        'n_periods_used': N_PERIODS_USED,
        'n_points': int(n),
        'lon_range': [float(coords[:, 0].min()), float(coords[:, 0].max())],
        'lat_range': [float(coords[:, 1].min()), float(coords[:, 1].max())],
        'type_counts': {TYPE_NAMES[i + 1]: int(counts[i]) for i in range(4)},
        'type_pct': {TYPE_NAMES[i + 1]: round(100.0 * counts[i] / n, 2) for i in range(4)},
        'attribute_desc': {
            'severity': {'mean': float(attrs[:, 0].mean()), 'std': float(attrs[:, 0].std()),
                         'min': float(attrs[:, 0].min()), 'max': float(attrs[:, 0].max())},
            'time_of_day': {'pct_night': round(100.0 * float((attrs[:, 1] == 1).mean()), 2)},
            'area_type': {f'ring_{k}': round(100.0 * float((attrs[:, 2] == k).mean()), 2)
                          for k in range(3)},
        },
    }
    report['descriptive'] = desc
    print(json.dumps(desc, indent=2, ensure_ascii=False)[:800])

    specs, sev_bw = make_specs(attrs)
    print(f'   severity bandwidth (Silverman) = {sev_bw:.4f}')
    report['severity_bandwidth_silverman'] = float(sev_bw)

    # ---------------- 2. 全局矩阵 ----------------
    print('\n[2/5] Global matrices ...')
    g_attr, g_noattr = {}, {}
    for use_attr in (True, False):
        model = make_model(specs, use_attr)
        with contextlib.redirect_stdout(io.StringIO()):
            g = model.single_period_global_asw_stclq(coords, types, attrs, BANDWIDTH)['mc_gclq']
        (g_attr if use_attr else g_noattr).update({'mat': g, 'model': model})

    rec = []
    for tag, g in (('attr', g_attr['mat']), ('noattr', g_noattr['mat'])):
        for a in range(4):
            for b in range(4):
                rec.append({'variant': tag, 'source': TYPE_NAMES[a + 1],
                            'target': TYPE_NAMES[b + 1], 'MC_CLQ': float(g[a, b])})
    pd.DataFrame(rec).to_csv(OUT_DIR / 'global_matrices.csv',
                             index=False, encoding='utf-8-sig')

    # ---------------- 3. 全局显著性（含 FDR） ----------------
    print('\n[3/5] Monte Carlo significance (global, 999 permutations) ...')
    test_rec = []
    for tag, key in (('attr', g_attr), ('noattr', g_noattr)):
        model = key['model']
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            res = model.monte_carlo_test_global(coords, types, attrs, BANDWIDTH,
                                                n_permutations=N_PERM)
        dt = time.perf_counter() - t0
        print(f'   {tag}: {dt:.1f} s')
        for a in range(4):
            for b in range(4):
                test_rec.append({
                    'variant': tag,
                    'source': TYPE_NAMES[a + 1], 'target': TYPE_NAMES[b + 1],
                    'MC_CLQ': float(res['observed_gclq'][a, b]),
                    'p_attract': float(res['p_attract'][a, b]),
                    'p_attract_fdr': float(res['p_attract_fdr'][a, b]),
                    'p_attract_bonferroni': float(res['p_attract_bonferroni'][a, b]),
                    'sig_raw': bool(res['p_attract'][a, b] < ALPHA),
                    'sig_fdr': bool(res['p_attract_fdr'][a, b] < ALPHA),
                })
        report.setdefault('mc_runtime_s', {})[tag] = round(dt, 2)

    tdf = pd.DataFrame(test_rec)
    tdf.to_csv(OUT_DIR / 'global_tests.csv', index=False, encoding='utf-8-sig')
    print(tdf[tdf.variant == 'noattr'].to_string(index=False))

    # ---------------- 4. 条件局部分析 ----------------
    print('\n[4/5] Conditional local analysis (Theft -> Burglary) ...')
    conditions = [
        {'name': 'night+ring0', 'filter': {1: 1, 2: 0}},
        {'name': 'night+ring1', 'filter': {1: 1, 2: 1}},
        {'name': 'night+ring2', 'filter': {1: 1, 2: 2}},
        {'name': 'day+ring0', 'filter': {1: 0, 2: 0}},
        {'name': 'day+ring1', 'filter': {1: 0, 2: 1}},
        {'name': 'day+ring2', 'filter': {1: 0, 2: 2}},
    ]
    cond_frames = []
    for use_attr in (True, False):
        model = make_model(specs, use_attr)
        df = conditional_local_analysis(model, coords, types, attrs, BANDWIDTH,
                                        src_type=3, tgt_type=1, conditions=conditions)
        df['variant'] = 'attr' if use_attr else 'noattr'
        cond_frames.append(df)
    cdf = pd.concat(cond_frames, ignore_index=True)
    cdf.to_csv(OUT_DIR / 'conditional_local.csv', index=False, encoding='utf-8-sig')
    print(cdf.to_string(index=False))

    # ---------------- 5. 性能与口径一致性 ----------------
    print('\n[5/5] Performance & cross-implementation consistency ...')
    perf = []

    for region in ('City_of_London_Police', 'Avon_and_Somerset_Constabulary'):
        c, t, a, _ = load_region(region, n_periods=12 if 'Avon' in region else N_PERIODS_USED)
        model = make_model(specs, True)
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            model.single_period_global_asw_stclq(c, t, a, BANDWIDTH)
        tg = time.perf_counter() - t0
        perf.append({'model': 'ASW-STCLQ (global, JIT+parallel)', 'region': region,
                     'n_points': int(len(c)), 'seconds': round(tg, 3),
                     'throughput_pts_per_s': round(len(c) / tg, 1)})

        t0 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            model.single_period_local_asw_stclq(c, t, a, BANDWIDTH)
        tl = time.perf_counter() - t0
        perf.append({'model': 'ASW-STCLQ (local, JIT+parallel)', 'region': region,
                     'n_points': int(len(c)), 'seconds': round(tl, 3),
                     'throughput_pts_per_s': round(len(c) / tl, 1)})
        print(f'   {region}: N={len(c)} global={tg:.2f}s local={tl:.2f}s')

    # GTWCLQ MATLAB 移植版（仅中等规模，且需 O(N^2) 内存）
    try:
        from gtwclq_matlab_port import GTWCLQMatlabPort
        c, t, a, p = load_region('City_of_London_Police')
        datas = [np.column_stack([c[p == k, 0], c[p == k, 1], t[p == k]])
                 for k in sorted(np.unique(p))]
        port = GTWCLQMatlabPort()
        t0 = time.perf_counter()
        dists = port.distance_all_data_to_data(datas)
        sort_dists, sort_indexs = [], []
        for dist in dists:
            si = np.argsort(dist, axis=1)
            sort_dists.append(np.take_along_axis(dist, si, axis=1))
            sort_indexs.append(si)
        gt = port.fun_gclqt(datas, dists, sort_dists, sort_indexs,
                            density_type=2, fixed_or_adaptive=1, bandwidth=BANDWIDTH,
                            k_near=10, crime_type_n=4, no_time=1)
        tg = time.perf_counter() - t0
        perf.append({'model': 'GTWCLQ (MATLAB port)', 'region': 'City_of_London_Police',
                     'n_points': int(len(c)), 'seconds': round(tg, 3),
                     'throughput_pts_per_s': round(len(c) / tg, 1)})
        print(f'   GTWCLQ port: N={len(c)} {tg:.2f}s')

        # 口径一致性（论文表 A2）：调用 consistency_matched 的**统一口径**实现
        # 注意：此处不再就地与 SDPOT 口径的 gt 相减——那是"未统一口径"，
        # 其数值受配置差异支配，不能作为实现一致性的证据（详见 consistency_matched.py）。
        from consistency_matched import (scenario_matched, compare,
                                         CONSISTENCY_BANDWIDTH)
        mc_m, gt_m, cfg = scenario_matched(c, t, a, CONSISTENCY_BANDWIDTH)
        res = compare(mc_m, gt_m)
        res['configuration'] = cfg
        res['bandwidth_m'] = CONSISTENCY_BANDWIDTH
        report['consistency_asw_stclq_noattr_vs_gtwclq'] = res
    except Exception as exc:                                    # noqa: BLE001
        print(f'   [warn] GTWCLQ port failed: {exc}')
        report['consistency_asw_stclq_noattr_vs_gtwclq'] = {'error': str(exc)}

    pdf = pd.DataFrame(perf)
    pdf.to_csv(OUT_DIR / 'performance.csv', index=False, encoding='utf-8-sig')
    print(pdf.to_string(index=False))

    report['performance'] = perf
    report['elapsed_sec'] = round(time.time() - t_all, 1)
    with open(OUT_DIR / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f'\nDone in {report["elapsed_sec"]}s. Results -> {OUT_DIR}')


if __name__ == '__main__':
    main()
