#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
投稿修订补充实验（芝加哥案例，revision_chicago.py）
==================================================

围绕审稿意见补充四组分析：

1. ``diag``        —— 属性变量与空间核的混淆诊断：
                      location_type 各水平在"到市中心距离"上的分布（分位箱），
                      用于说明属性变量在类型内部仍有变异、且其空间结构可分辨。
2. ``hour``        —— ``hour`` 属性带宽敏感性：Silverman 带宽（0.391）在 0–23
                      线性刻度上等价于"精确同小时"筛选，本组实验在
                      b_hour ∈ {0.4, 1, 2, 4} 下重算属性加权全局矩阵与
                      "住宅"条件的定位结果，检验结论稳健性。
3. ``multiperiod`` —— 时空维度实证：32 个季度周期下的
                      (a) 逐期全局矩阵（时间序列）、(b) 多期时间加权全局矩阵
                      对时间核与带宽 τ 的敏感性、(c) 相邻期矩阵的时序相关。
4. ``perm999``     —— 将全局置换检验次数由 199 提升至 999，
                      突破 p 值地板（1/(B+1)）。

输出：``revision_results/chicago_*.csv`` / ``chicago_rev_summary.json``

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

from ASW_STCLQ import ASW_STCLQ, AttributeSpec, AttributeType, benjamini_hochberg_fdr  # noqa: E402

HERE = Path(__file__).parent
OUT_DIR = HERE / 'revision_results'
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_NPZ = HERE / 'chicago_asw_stclq_data' / 'chicago_asw_stclq.npz'

TYPE_NAMES = {1: 'Homicide', 2: 'Criminal Sexual Assault', 3: 'Robbery',
              4: 'Aggravated Assault', 5: 'Aggravated Battery', 6: 'Burglary',
              7: 'Theft', 8: 'Motor Vehicle Theft', 9: 'Arson'}
LOC_NAMES = {0: 'residence', 1: 'street', 2: 'parking', 3: 'school',
             4: 'commercial', 5: 'transit', 6: 'other'}
SHORT = {'Homicide': 'Hom', 'Criminal Sexual Assault': 'CSA', 'Robbery': 'Rob',
         'Aggravated Assault': 'Asl', 'Aggravated Battery': 'Bat', 'Burglary': 'Bur',
         'Theft': 'The', 'Motor Vehicle Theft': 'MVT', 'Arson': 'Ars'}

BANDWIDTH = 500.0
CUTOFF = 3.0
SRC, TGT = 7, 6                      # Theft -> Burglary
METERS_PER_DEG_LAT = 111000.0


def log(msg):
    print(msg, flush=True)


def load_data():
    d = np.load(DATA_NPZ)
    return (d['coords'], d['types'].astype(np.int64), d['attributes'],
            d['time_periods'].astype(np.int64))


def sample_idx(n_total, n, seed):
    return np.sort(np.random.default_rng(seed).choice(n_total, size=min(n, n_total),
                                                      replace=False))


def make_specs(hour_bw):
    return [AttributeSpec('hour', AttributeType.CONTINUOUS, bandwidth=hour_bw),
            AttributeSpec('location_type', AttributeType.CATEGORICAL),
            AttributeSpec('arrest', AttributeType.BINARY),
            AttributeSpec('domestic', AttributeType.BINARY)]


def make_model(specs, use_attr, temporal=None, tau=None, n_jobs=-1):
    kw = dict(attribute_specs=specs, use_attribute_weights=use_attr,
              spatial_cutoff_factor=CUTOFF, verbose=False, n_jobs=n_jobs)
    if temporal is not None:
        kw['temporal_weight_type'] = temporal
        if tau is not None:
            kw['temporal_bandwidth'] = tau
    return ASW_STCLQ(**kw)


def anisotropic_xy(coords):
    mean_lat = float(np.mean(coords[:, 1]))
    return np.column_stack([coords[:, 0] * METERS_PER_DEG_LAT * np.cos(np.radians(mean_lat)),
                            coords[:, 1] * METERS_PER_DEG_LAT])


def kbar_and_rho(coords, radius_m):
    xy = anisotropic_xy(coords)
    tree = cKDTree(xy)
    n = len(coords)
    cnt = tree.count_neighbors(tree, radius_m, cumulative=False)
    kbar = cnt / n - 1.0
    return kbar, kbar / n


def global_matrix(model, coords, types, attrs, bandwidth):
    with contextlib.redirect_stdout(io.StringIO()):
        return np.asarray(model.single_period_global_asw_stclq(coords, types, attrs,
                                                           bandwidth)['mc_gclq'])


# ===========================================================================
# 1. 属性—空间混淆诊断
# ===========================================================================
def task_diag(n=100000, seed=42):
    coords, types, attrs, _ = load_data()
    idx = sample_idx(len(coords), n, seed)
    c, t, a = coords[idx], types[idx], attrs[idx]

    xy = anisotropic_xy(c)
    ctr = xy.mean(axis=0)
    dist_km = np.linalg.norm(xy - ctr, axis=1) / 1000.0
    edges = np.quantile(dist_km, np.linspace(0, 1, 11))
    edges[0], edges[-1] = -np.inf, np.inf

    rows = []
    for k in range(10):
        m = (dist_km > edges[k]) & (dist_km <= edges[k + 1])
        r = {'dist_decile': k + 1, 'n': int(m.sum()),
             'dist_lo_km': round(float(dist_km[m].min()), 2) if m.sum() else np.nan,
             'dist_hi_km': round(float(dist_km[m].max()), 2) if m.sum() else np.nan}
        for lev, nm in LOC_NAMES.items():
            r[nm] = round(100.0 * float((a[m, 1] == lev).mean()), 1) if m.sum() else np.nan
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / 'chicago_dist_location_share.csv', index=False,
              encoding='utf-8-sig')

    # 邻域内 空间权重 与 属性权重 的相关性
    b = BANDWIDTH
    tree = cKDTree(xy)
    rng = np.random.default_rng(seed)
    src = rng.choice(len(c), size=min(4000, len(c)), replace=False)
    neighbor_lists = tree.query_ball_point(xy[src], CUTOFF * b)
    rng_sample = np.random.default_rng(seed + 1)
    ws_list, wa_list = [], []
    for si, lst in zip(src, neighbor_lists):
        if len(lst) < 5:
            continue
        nb = np.array([j for j in lst if j != si], dtype=int)
        if len(nb) == 0:
            continue
        if len(nb) > 40:
            nb = rng_sample.choice(nb, size=40, replace=False)
        ws = np.exp(-(np.linalg.norm(xy[nb] - xy[si], axis=1) ** 2) / (2 * b ** 2))
        wa = np.array([float(np.mean([1.0 if a[si, 1] == a[j, 1] else 0.0,
                                      1.0 if a[si, 2] == a[j, 2] else 0.0,
                                      1.0 if a[si, 3] == a[j, 3] else 0.0])) for j in nb])
        ws_list.append(ws)
        wa_list.append(wa)
    ws_all = np.concatenate(ws_list)
    wa_all = np.concatenate(wa_list)
    corr = float(np.corrcoef(ws_all, wa_all)[0, 1])

    out = {'n_pairs': int(len(ws_all)),
           'corr_w_s_w_a': round(corr, 4),
           'corr_w_s_w_a_spearman': round(float(pd.Series(ws_all).corr(
               pd.Series(wa_all), method='spearman')), 4),
           'mean_w_a': round(float(wa_all.mean()), 4)}
    (OUT_DIR / 'chicago_diag.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    log(json.dumps(out, indent=2, ensure_ascii=False))
    return out


# ===========================================================================
# 2. hour 属性带宽敏感性
# ===========================================================================
def task_hour(n_case=100000, n_cond=50000, seed=42, n_perm_cond=99,
              bws=(0.1, 0.391, 1.0, 2.0, 4.0, 8.0)):
    coords, types, attrs, _ = load_data()
    ic = sample_idx(len(coords), n_case, seed)
    cc, tt, aa = coords[ic], types[ic], attrs[ic]
    ic2 = sample_idx(len(coords), n_cond, seed + 7)
    c2, t2, a2 = coords[ic2], types[ic2], attrs[ic2]

    rows = []
    for hb in bws:
        specs = make_specs(hb)
        m = make_model(specs, True)
        g = global_matrix(m, cc, tt, aa, BANDWIDTH)
        diag = np.diag(g)
        row = {'hour_bandwidth': hb,
               'theft_to_burglary': round(float(g[SRC - 1, TGT - 1]), 4),
               'hom_self': round(float(diag[0]), 4),
               'bur_self': round(float(diag[5]), 4),
               'mvt_self': round(float(diag[7]), 4),
               'matrix_std': round(float(np.std(g)), 4),
               'mean_offdiag': round(float((g.sum() - np.trace(g)) / (81 - 9)), 4)}

        # "住宅"条件下的定位（Theft -> Burglary）
        m0 = make_model(specs, False)
        loc = None
        with contextlib.redirect_stdout(io.StringIO()):
            loc = m.single_period_local_asw_stclq(c2, t2, a2, BANDWIDTH)['mc_lclq']
        v = loc[:, SRC - 1, TGT - 1]
        sm = t2 == SRC
        sv, sa = v[sm], a2[sm]
        mask = sa[:, 1] == 0                      # residence
        diff = float(sv[mask].mean() - sv[~mask].mean())

        # 条件置换（仅 hour 列），取与主分析一致的实现
        rng = np.random.default_rng(seed)
        cnt, nvl = 0, 0
        for _ in range(n_perm_cond):
            ap = a2.copy()
            ap[:, 0] = rng.permutation(a2[:, 0])
            with contextlib.redirect_stdout(io.StringIO()):
                lp = m.single_period_local_asw_stclq(c2, t2, ap, BANDWIDTH)['mc_lclq']
            vp = lp[sm, SRC - 1, TGT - 1]
            zp = ap[sm]
            ok = zp[:, 1] == 0
            if ok.sum() < 5 or (~ok).sum() < 5:
                continue
            nvl += 1
            if (vp[ok].mean() - vp[~ok].mean()) >= diff:
                cnt += 1
        row['residence_diff'] = round(diff, 4)
        row['residence_p_cal'] = round((cnt + 1) / (nvl + 1), 4) if nvl else np.nan
        rows.append(row)
        log(f'  hour bw={hb}: {row}')

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / 'chicago_hour_bandwidth.csv', index=False, encoding='utf-8-sig')
    return df


# ===========================================================================
# 3. 时空维度实证
# ===========================================================================
def task_multiperiod(n=100000, seed=42, taus=(1.0, 4.0, 16.0)):
    coords, types, attrs, tp = load_data()
    idx = sample_idx(len(coords), n, seed)
    c, t, a, tt = coords[idx], types[idx], attrs[idx], tp[idx]
    periods = np.unique(tt)
    specs = make_specs(0.391)

    # (a) 逐期全局矩阵（关闭属性加权，口径稳定，便于时序比较）
    m_na = make_model(specs, False)
    per_rows = []
    mats = {}
    for p in periods:
        msk = tt == p
        if msk.sum() < 200:
            continue
        g = global_matrix(m_na, c[msk], t[msk], a[msk], BANDWIDTH)
        mats[int(p)] = g
        per_rows.append({'period': int(p), 'year': 2015 + (int(p) - 1) // 4,
                         'quarter': (int(p) - 1) % 4 + 1, 'n': int(msk.sum()),
                         'theft_to_burglary': round(float(g[SRC - 1, TGT - 1]), 4),
                         'theft_self': round(float(g[6, 6]), 4),
                         'burglary_self': round(float(g[5, 5]), 4),
                         'matrix_std': round(float(np.std(g)), 4)})
    per_df = pd.DataFrame(per_rows)
    per_df.to_csv(OUT_DIR / 'chicago_per_period.csv', index=False, encoding='utf-8-sig')

    # (b) 多期时间加权全局矩阵
    mp_rows = []
    pooled = global_matrix(m_na, c, t, a, BANDWIDTH)       # 单期口径（忽略时间）
    mp_rows.append({'config': 'single_period(ignoring time)', 'tau': np.nan,
                    'theft_to_burglary': round(float(pooled[SRC - 1, TGT - 1]), 4),
                    'hom_self': round(float(pooled[0, 0]), 4),
                    'matrix_std': round(float(np.std(pooled)), 4),
                    'matrix_mean': round(float(np.mean(pooled)), 4)})
    for tw, tau in (('inverse_dt', None),) + tuple(('exponential', x) for x in taus):
        m = make_model(specs, False, temporal=tw, tau=tau)
        with contextlib.redirect_stdout(io.StringIO()):
            g = np.asarray(m.multi_period_global_asw_stclq(c, t, a, tt, BANDWIDTH)['mc_gclq'])
        mp_rows.append({'config': tw, 'tau': tau if tau is not None else np.nan,
                        'theft_to_burglary': round(float(g[SRC - 1, TGT - 1]), 4),
                        'hom_self': round(float(g[0, 0]), 4),
                        'matrix_std': round(float(np.std(g)), 4),
                        'matrix_mean': round(float(np.mean(g)), 4)})
        log(f'  multi-period {tw} tau={tau}: Theft->Burglary='
            f'{g[SRC - 1, TGT - 1]:.4f}')
    mp_df = pd.DataFrame(mp_rows)
    mp_df.to_csv(OUT_DIR / 'chicago_multiperiod.csv', index=False, encoding='utf-8-sig')

    # (c) 相邻期矩阵的时序相关（矩阵展平后的 Pearson 相关）
    keys = sorted(mats)
    corrs = []
    for k in range(len(keys) - 1):
        v1, v2 = mats[keys[k]].ravel(), mats[keys[k + 1]].ravel()
        corrs.append({'period_pair': f'{keys[k]}-{keys[k+1]}',
                      'corr': round(float(np.corrcoef(v1, v2)[0, 1]), 4)})
    cdf = pd.DataFrame(corrs)
    cdf.to_csv(OUT_DIR / 'chicago_period_corr.csv', index=False, encoding='utf-8-sig')
    mean_corr = float(np.mean([x['corr'] for x in corrs])) if corrs else np.nan

    # 疫情前后（2020Q1 前 / 后）Theft->Burglary 均值对比
    pre = per_df[per_df['period'] <= 20]['theft_to_burglary']
    post = per_df[per_df['period'] >= 21]['theft_to_burglary']
    covid = {'pre_2020Q2_mean': round(float(pre.mean()), 4),
             'post_2020Q2_mean': round(float(post.mean()), 4),
             'pre_sd': round(float(pre.std()), 4), 'post_sd': round(float(post.std()), 4)}

    out = {'n_periods': len(keys),
           'per_period': per_df.to_dict(orient='records'),
           'multi_period': mp_df.to_dict(orient='records'),
           'mean_adjacent_corr': round(mean_corr, 4),
           'adjacent_corr': [x['corr'] for x in corrs],
           'covid_contrast': covid}
    (OUT_DIR / 'chicago_multiperiod.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    log(f'  相邻期矩阵平均相关 = {mean_corr:.4f}')
    return out


# ===========================================================================
# 4. 全局置换 999 次
# ===========================================================================
def task_perm999(n_case=100000, seed=42, n_perm=999, n_jobs=-1):
    coords, types, attrs, _ = load_data()
    idx = sample_idx(len(coords), n_case, seed)
    c, t, a = coords[idx], types[idx], attrs[idx]
    specs = make_specs(0.391)

    report = {}
    for tag, use_attr in (('noattr', False), ('attr', True)):
        m = make_model(specs, use_attr, n_jobs=n_jobs)
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            res = m.monte_carlo_test_global(c, t, a, BANDWIDTH, n_permutations=n_perm)
        dt = time.time() - t0
        rows = []
        for i in range(9):
            for j in range(9):
                rows.append({'source': TYPE_NAMES[i + 1], 'target': TYPE_NAMES[j + 1],
                             'MC_CLQ': round(float(res['observed_gclq'][i, j]), 4),
                             'p_attract': round(float(res['p_attract'][i, j]), 4),
                             'p_fdr': round(float(res['p_attract_fdr'][i, j]), 4),
                             'sig_fdr': bool(res['p_attract_fdr'][i, j] < 0.05)})
        df = pd.DataFrame(rows)
        df.to_csv(OUT_DIR / f'chicago_global_{tag}_perm{n_perm}.csv', index=False,
                  encoding='utf-8-sig')
        report[tag] = {'seconds': round(dt, 1),
                       'n_sig_fdr': int(df['sig_fdr'].sum()),
                       'min_p': float(df['p_attract'].min()),
                       'min_p_fdr': float(df['p_fdr'].min()),
                       'n_at_floor': int((df['p_attract'] <= df['p_attract'].min() + 1e-9).sum())}
        log(f'  {tag}: {dt:.0f}s, 显著格={report[tag]["n_sig_fdr"]}, '
            f'min p={report[tag]["min_p"]}, FDR 后 min={report[tag]["min_p_fdr"]}')
    (OUT_DIR / f'chicago_perm{n_perm}_summary.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return report


TASKS = {'diag': task_diag, 'hour': task_hour,
         'multiperiod': task_multiperiod, 'perm999': task_perm999}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='all',
                    choices=['all', 'diag', 'hour', 'multiperiod', 'perm999'])
    ap.add_argument('--n-case', type=int, default=100000)
    ap.add_argument('--n-cond', type=int, default=50000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--n-jobs', type=int, default=-1)
    args = ap.parse_args()

    t0 = time.time()
    if args.task == 'all':
        log('\n[1/4] 属性—空间混淆诊断 ...')
        task_diag(args.n_case, args.seed)
        log('\n[2/4] hour 属性带宽敏感性 ...')
        task_hour(args.n_case, args.n_cond, args.seed)
        log('\n[3/4] 时空维度实证 ...')
        task_multiperiod(args.n_case, args.seed)
        log('\n[4/4] 全局置换 999 次 ...')
        task_perm999(args.n_case, args.seed, n_jobs=args.n_jobs)
    else:
        if args.task == 'perm999':
            TASKS[args.task](args.n_case, args.seed, n_jobs=args.n_jobs)
        elif args.task == 'hour':
            TASKS[args.task](args.n_case, args.n_cond, args.seed)
        else:
            TASKS[args.task](args.n_case, args.seed)
    log(f'\n完成，耗时 {time.time()-t0:.0f}s -> {OUT_DIR}')


if __name__ == '__main__':
    main()
