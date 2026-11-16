#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
芝加哥犯罪数据真实案例研究（ASW-STCLQ）
Chicago Crime Real-data Case Study
==================================

用芝加哥真实犯罪点数据（2015-2022，826,073 条，9 类，真实属性）替换原
City of London 的"合成属性 + 空结果"案例，产出论文第 4 章所需结果。

计算策略（关键）
----------------
全量 826,073 点的单次全局 ASW-STCLQ 约 217 s，故全量蒙特卡洛置换（数百次）
不可行。本脚本据此分层：
  * 全局矩阵与显著性检验 -> 随机子集 n_case（默认 100,000）；
  * 条件局部定位        -> 随机子集 n_cond（默认 50,000）；
  * 带宽尺度研究        -> 小样本 n_bw（默认 10,000，均匀抽样下 rho 不变）；
  * 计算性能            -> 全量 826,073 与规模梯度。

输出（chicago_results/）
------------------------
  descriptive.json / table6-7_global_{noattr,attr}.csv /
  table8_conditional_local.csv / table9_bandwidth_scale.csv /
  table10_performance.csv / summary.json

依赖：ASW_STCLQ.py（同目录）、numpy / pandas / scipy / numba

Author: ASW-STCLQ Team
Date: 2026-09
"""

import argparse
import contextlib
import io
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

warnings.filterwarnings('ignore')

from ASW_STCLQ import (ASW_STCLQ, AttributeSpec, AttributeType,          # noqa: E402
                   AttributeBandwidthSelector, benjamini_hochberg_fdr)

# ---------------------------------------------------------------------------
# 路径与常量
# ---------------------------------------------------------------------------
HERE = Path(__file__).parent
DATA_NPZ = HERE / 'chicago_asw_stclq_data' / 'chicago_asw_stclq.npz'
OUT_DIR = HERE / 'chicago_results'
OUT_DIR.mkdir(parents=True, exist_ok=True)

TYPE_NAMES = {1: 'Homicide', 2: 'Criminal Sexual Assault', 3: 'Robbery',
              4: 'Aggravated Assault', 5: 'Aggravated Battery', 6: 'Burglary',
              7: 'Theft', 8: 'Motor Vehicle Theft', 9: 'Arson'}
LOC_NAMES = {0: 'residence', 1: 'street', 2: 'parking', 3: 'school',
             4: 'commercial', 5: 'transit', 6: 'other'}

BANDWIDTH_DEFAULT = 500.0
CUTOFF_FACTOR = 3.0
BANDWIDTHS = [150, 300, 500, 800, 1200, 2000, 3000, 5000, 8000]  # m
RHO_THRESHOLD = 0.01
METERS_PER_DEG_LAT = 111000.0

SRC_TYPE, TGT_TYPE = 7, 6     # Theft -> Burglary
CONDITIONS = [
    {'name': 'street',     'filter': {1: 1}},
    {'name': 'residence',  'filter': {1: 0}},
    {'name': 'commercial', 'filter': {1: 4}},
    {'name': 'parking',    'filter': {1: 2}},
    {'name': 'arrested',   'filter': {2: 1}},
    {'name': 'domestic',   'filter': {3: 1}},
]


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# 数据与工具
# ---------------------------------------------------------------------------
def load_data():
    d = np.load(DATA_NPZ)
    return (d['coords'], d['types'].astype(np.int64),
            d['attributes'], d['time_periods'])


def make_specs(attrs):
    bw = float(AttributeBandwidthSelector.silverman_rule(attrs[:, 0]))
    specs = [
        AttributeSpec('hour', AttributeType.CONTINUOUS, bandwidth=bw),
        AttributeSpec('location_type', AttributeType.CATEGORICAL),
        AttributeSpec('arrest', AttributeType.BINARY),
        AttributeSpec('domestic', AttributeType.BINARY),
    ]
    return specs, bw


def make_model(specs, use_attr):
    return ASW_STCLQ(attribute_specs=specs, use_attribute_weights=use_attr,
                 spatial_cutoff_factor=CUTOFF_FACTOR, verbose=False)


def anisotropic_xy(coords):
    mean_lat = float(np.mean(coords[:, 1]))
    slon = METERS_PER_DEG_LAT * np.cos(np.radians(mean_lat))
    slat = METERS_PER_DEG_LAT
    return np.column_stack([coords[:, 0] * slon, coords[:, 1] * slat])


def kbar_and_rho(coords, radius_m):
    xy = anisotropic_xy(coords)
    tree = cKDTree(xy)
    n = len(coords)
    cnt = tree.count_neighbors(tree, radius_m, cumulative=False)
    kbar = cnt / n - 1.0
    return kbar, kbar / n


def sample(coords, types, attrs, n, seed):
    idx = np.sort(np.random.default_rng(seed).choice(len(coords), size=min(n, len(coords)),
                                                     replace=False))
    return coords[idx], types[idx], attrs[idx], idx


# ---------------------------------------------------------------------------
# 条件局部分析
# ---------------------------------------------------------------------------
def _local_pair(model, coords, types, attributes, bandwidth, src, tgt):
    with contextlib.redirect_stdout(io.StringIO()):
        res = model.single_period_local_asw_stclq(coords, types, attributes, bandwidth)
    return res['mc_lclq'][:, src - 1, tgt - 1]


def conditional_local_analysis(model, coords, types, attrs, bandwidth,
                               src, tgt, conditions, n_perm, seed=42):
    loc = _local_pair(model, coords, types, attrs, bandwidth, src, tgt)
    src_mask = types == src
    src_vals = loc[src_mask]
    src_attrs = attrs[src_mask]
    n_src = len(src_vals)

    # 仅在启用属性加权时才有必要构造属性置换（否则零分布退化）
    use_attr = bool(getattr(model, 'use_attribute_weights', True))
    perm_list = []
    if use_attr:
        rng = np.random.default_rng(seed)
        for _ in range(n_perm):
            ap = attrs.copy()
            ap[:, 0] = rng.permutation(attrs[:, 0])
            perm_list.append(ap)

    rows = []
    for cond in conditions:
        m = np.ones(n_src, dtype=bool)
        for k, v in cond['filter'].items():
            m &= (src_attrs[:, k] == v)
        n_g = int(m.sum())
        if n_g < 5 or (~m).sum() < 5:
            rows.append({'condition': cond['name'], 'n_group': n_g,
                         'mean_group': np.nan, 'mean_rest': np.nan,
                         'diff': np.nan, 'p_naive': np.nan, 'p_calibrated': np.nan,
                         'oracle_clq': np.nan, 'oracle_p': np.nan})
            continue

        g, r = src_vals[m], src_vals[~m]
        diff = float(g.mean() - r.mean())

        rng2 = np.random.default_rng(seed + 1)
        cnt = 0
        for _ in range(n_perm):
            perm = rng2.permutation(n_src)
            if (src_vals[perm[:n_g]].mean() - src_vals[perm[n_g:]].mean()) >= diff:
                cnt += 1
        p_naive = (cnt + 1) / (n_perm + 1)

        if not use_attr:
            p_cal = p_naive          # 关闭属性加权时，标签置换即为有效检验
            n_valid = n_perm
        else:
            cnt_c, n_valid = 0, 0
            for ap in perm_list:
                lp = _local_pair(model, coords, types, ap, bandwidth, src, tgt)
                vp = lp[src_mask]
                zp = ap[src_mask]
                ok = np.ones(len(vp), dtype=bool)
                for k, v in cond['filter'].items():
                    ok &= (zp[:, k] == v)
                if ok.sum() < 5 or (~ok).sum() < 5:
                    continue
                n_valid += 1
                if (vp[ok].mean() - vp[~ok].mean()) >= diff:
                    cnt_c += 1
            p_cal = (cnt_c + 1) / (n_valid + 1) if n_valid > 0 else np.nan

        sub = np.ones(len(types), dtype=bool)
        for k, v in cond['filter'].items():
            sub &= (attrs[:, k] == v)
        oracle_val, oracle_p = np.nan, np.nan
        if sub.sum() >= 30 and len(np.unique(types[sub])) >= 2:
            m0 = ASW_STCLQ(attribute_specs=model.attribute_specs,
                       use_attribute_weights=False, verbose=False)
            with contextlib.redirect_stdout(io.StringIO()):
                ro = m0.monte_carlo_test_global(coords[sub], types[sub], attrs[sub],
                                               bandwidth, n_permutations=199)
            a_i, b_i = src - 1, tgt - 1
            if ro['observed_gclq'].shape[0] > a_i:
                oracle_val = float(ro['observed_gclq'][a_i, b_i])
                oracle_p = float(ro['p_attract'][a_i, b_i])

        rows.append({'condition': cond['name'], 'n_group': n_g,
                     'mean_group': float(g.mean()), 'mean_rest': float(r.mean()),
                     'diff': diff, 'p_naive': float(p_naive),
                     'p_calibrated': float(p_cal), 'n_valid_perm': int(n_valid),
                     'oracle_clq': oracle_val, 'oracle_p': oracle_p})

    df = pd.DataFrame(rows)
    for col, out in (('p_naive', 'p_naive_fdr'), ('p_calibrated', 'p_cal_fdr')):
        if col in df and df[col].notna().any():
            df[out] = benjamini_hochberg_fdr(df[col].fillna(1.0).values)
    return df


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description='芝加哥 ASW-STCLQ 案例研究')
    ap.add_argument('--n-case', type=int, default=100000, help='全局检验子集大小')
    ap.add_argument('--n-cond', type=int, default=50000, help='条件定位子集大小')
    ap.add_argument('--n-bw', type=int, default=10000, help='带宽尺度子集大小')
    ap.add_argument('--n-perm-global', type=int, default=199)
    ap.add_argument('--n-perm-cond', type=int, default=99)
    ap.add_argument('--bandwidth', type=float, default=BANDWIDTH_DEFAULT)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--skip-full', action='store_true')
    args = ap.parse_args()

    t_all = time.time()
    report = {}

    coords, types, attrs, periods = load_data()
    N = len(coords)
    log('=' * 74)
    log(f'芝加哥犯罪数据案例研究：全量 N = {N:,}')
    log('=' * 74)

    specs, hour_bw = make_specs(attrs)
    report['hour_bandwidth_silverman'] = hour_bw
    log(f'hour 属性带宽 (Silverman) = {hour_bw:.4f}')

    kbar_f, rho_f = kbar_and_rho(coords, args.bandwidth)
    log(f'全量 {args.bandwidth:.0f}m: kbar={kbar_f:.0f}, rho={rho_f*100:.3f}%')
    report['rho_full'] = {'bandwidth': args.bandwidth, 'kbar': kbar_f, 'rho': rho_f}

    # ---------------- 1. 描述性统计（全量子集口径） ----------------
    log('\n[1/7] 描述性统计 ...')
    cc, tt, aa, _ = sample(coords, types, attrs, args.n_case, args.seed)
    counts = np.bincount(tt, minlength=10)[1:10]
    desc = {
        'n_full': int(N), 'n_case': int(len(cc)),
        'type_counts': {TYPE_NAMES[i + 1]: int(counts[i]) for i in range(9)},
        'type_pct': {TYPE_NAMES[i + 1]: round(100.0 * counts[i] / len(cc), 3) for i in range(9)},
        'location_type_pct': {LOC_NAMES[k]: round(100.0 * float((aa[:, 1] == k).mean()), 2)
                              for k in range(7)},
        'arrest_pct': round(100.0 * float((aa[:, 2] == 1).mean()), 2),
        'domestic_pct': round(100.0 * float((aa[:, 3] == 1).mean()), 2),
        'hour_mean': round(float(aa[:, 0].mean()), 3),
    }
    report['descriptive'] = desc
    (OUT_DIR / 'descriptive.json').write_text(
        json.dumps(desc, indent=2, ensure_ascii=False), encoding='utf-8')

    # ---------------- 2. 全局矩阵 + 显著性 ----------------
    log('\n[2/7] 全局矩阵与蒙特卡洛显著性 (n_perm=%d) ...' % args.n_perm_global)
    for tag, use_attr in (('noattr', False), ('attr', True)):
        model = make_model(specs, use_attr)
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            res = model.monte_carlo_test_global(cc, tt, aa, args.bandwidth,
                                               n_permutations=args.n_perm_global)
        dt = time.time() - t0
        log(f'  {tag}: {dt:.1f}s')
        report.setdefault('mc_runtime_s', {})[tag] = round(dt, 2)
        rows = []
        for i in range(9):
            for j in range(9):
                rows.append({'source': TYPE_NAMES[i + 1], 'target': TYPE_NAMES[j + 1],
                             'MC_CLQ': round(float(res['observed_gclq'][i, j]), 4),
                             'p_attract': round(float(res['p_attract'][i, j]), 4),
                             'p_fdr': round(float(res['p_attract_fdr'][i, j]), 4),
                             'sig_fdr': bool(res['p_attract_fdr'][i, j] < 0.05)})
        pd.DataFrame(rows).to_csv(OUT_DIR / f'table6-7_global_{tag}.csv',
                                  index=False, encoding='utf-8-sig')
        # 打印矩阵便于核对
        mat = np.array(res['observed_gclq'])
        log('  矩阵(行=源,列=目标):')
        hdr = '          ' + ' '.join(f'{TYPE_NAMES[j+1][:6]:>7s}' for j in range(9))
        log(hdr)
        for i in range(9):
            log(f'  {TYPE_NAMES[i+1][:8]:>8s} ' +
                ' '.join(f'{mat[i, j]:7.3f}' for j in range(9)))

    # ---------------- 3. 条件局部结果 ----------------
    log('\n[3/7] 条件局部结果（Theft -> Burglary, n_cond=%d）...' % args.n_cond)
    c2, t2, a2, _ = sample(coords, types, attrs, args.n_cond, args.seed + 7)
    cond_frames = []
    for tag, use_attr in (('attr', True), ('noattr', False)):
        model = make_model(specs, use_attr)
        df = conditional_local_analysis(model, c2, t2, a2, args.bandwidth,
                                        SRC_TYPE, TGT_TYPE, CONDITIONS,
                                        n_perm=args.n_perm_cond, seed=args.seed)
        df['variant'] = tag
        cond_frames.append(df)
        log(f'  {tag} done')
    cdf = pd.concat(cond_frames, ignore_index=True)
    cdf.to_csv(OUT_DIR / 'table8_conditional_local.csv', index=False, encoding='utf-8-sig')
    log(cdf.to_string(index=False))

    # ---------------- 4. 带宽尺度效应 ----------------
    log('\n[4/7] 带宽尺度效应 (n_bw=%d) ...' % args.n_bw)
    b3, tb, ab, _ = sample(coords, types, attrs, args.n_bw, args.seed + 13)
    model_na = make_model(specs, False)
    rows = []
    for b in BANDWIDTHS:
        kb, rho = kbar_and_rho(b3, float(b))
        row = {'bandwidth_m': b, 'kbar': round(kb, 1), 'rho': rho}
        if rho <= 0.9:
            with contextlib.redirect_stdout(io.StringIO()):
                m = model_na.single_period_global_asw_stclq(b3, tb, ab, float(b))['mc_gclq']
            row.update({'mean': round(float(np.mean(m)), 4), 'std': round(float(np.std(m)), 4),
                        'max': round(float(np.max(m)), 4), 'min': round(float(np.min(m)), 4),
                        'theft_to_burglary': round(float(m[SRC_TYPE - 1, TGT_TYPE - 1]), 4)})
        rows.append(row)
        log('  b=%5.0f m | kbar=%8.1f | rho=%7.3f%% | std=%s' %
            (b, kb, rho * 100, row.get('std', 'NA')))
    pd.DataFrame(rows).to_csv(OUT_DIR / 'table9_bandwidth_scale.csv',
                              index=False, encoding='utf-8-sig')
    report['rho_within_threshold_upto_m'] = max(
        [r['bandwidth_m'] for r in rows if r['rho'] <= RHO_THRESHOLD], default=None)

    # ---------------- 5. 全量性能基准 ----------------
    log('\n[5/7] 计算性能 ...')
    perf = []
    mfull = make_model(specs, False)
    if not args.skip_full:
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            mfull.single_period_global_asw_stclq(coords, types, attrs, args.bandwidth)
        tg = time.time() - t0
        perf.append({'model': 'ASW-STCLQ global (JIT+parallel)', 'n_points': N,
                     'seconds': round(tg, 2), 'throughput': round(N / tg, 1)})
        log(f'  full global: {tg:.1f}s')
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            mfull.single_period_local_asw_stclq(coords, types, attrs, args.bandwidth)
        tl = time.time() - t0
        perf.append({'model': 'ASW-STCLQ local (JIT+parallel)', 'n_points': N,
                     'seconds': round(tl, 2), 'throughput': round(N / tl, 1)})
        log(f'  full local: {tl:.1f}s')
    for m in [100000, 300000, 600000]:
        if m > N:
            continue
        j = np.sort(np.random.default_rng(1).choice(N, size=m, replace=False))
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            mfull.single_period_global_asw_stclq(coords[j], types[j], attrs[j], args.bandwidth)
        dt = time.time() - t0
        perf.append({'model': 'ASW-STCLQ global (JIT+parallel)', 'n_points': m,
                     'seconds': round(dt, 2), 'throughput': round(m / dt, 1)})
        log(f'  sub n={m}: {dt:.1f}s')
    pd.DataFrame(perf).to_csv(OUT_DIR / 'table10_performance.csv',
                              index=False, encoding='utf-8-sig')
    report['performance'] = perf

    # ---------------- 6. 汇总 ----------------
    report['elapsed_sec'] = round(time.time() - t_all, 1)
    (OUT_DIR / 'summary.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    log(f'\n[7/7] 完成，耗时 {report["elapsed_sec"]:.0f}s -> {OUT_DIR}')


if __name__ == '__main__':
    main()
