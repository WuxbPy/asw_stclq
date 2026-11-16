#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
投稿修订补充模拟实验（revision_sim.py）
======================================

围绕审稿意见补充四组实验，用于替换/补充原稿第 3 章的相应表格：

A. 主规格属性带宽 b_m = 0.3（与式 (12) 生成机制的条件尺度一致）下的
   size / power，并新增"粗粒度分层"中间基线 ``clq_coarse``：
   不使用属性相似性权重，仅按属性 z 的边际三分位粗切子集后运行标准 CLQ。
   这回答了"属性加权相比粗暴子集化是否仍有优势"。

B. 条件定位检验的"置换单位"敏感性：
   - ``attribute``     ：在**全部点**上重排属性列 z（本文采用，零假设更强）
   - ``attribute_src`` ：仅在**源类型点**内重排属性列 z（敏感性对照）
   并给出朴素标签置换与关闭属性加权两种对照。

C. 校准曲线：θ = 0（原假设成立）下 200 次重复的拒绝率与 Wilson 95% 置信区间，
   同时给出 θ = 2 的功效，验证"校准不损失功效"。

D. 示例算例（b_m = 0.3）的属性分箱剖面。

输出目录：``revision_results/``

Author: ASW-STCLQ Team
Date: 2026-09
"""

import contextlib
import io
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

import simulation_study as ss                                     # noqa: E402
from ASW_STCLQ import ASW_STCLQ, AttributeSpec, AttributeType             # noqa: E402

OUT_DIR = Path(__file__).parent / 'revision_results'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 主规格：属性带宽取与生成机制一致的条件尺度
# ---------------------------------------------------------------------------
ATTR_BW_MAIN = 0.3        # 与式 (12) 中 ε ~ N(0, 0.3²) 的尺度一致
ATTR_BW_MIS = 1.5         # 原稿主实验取值（过平滑），保留作对照

ss.ATTR_BW = ATTR_BW_MAIN


def log(msg):
    print(msg, flush=True)


def _wilson(k, n, z=1.96):
    """Wilson 置信区间。"""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z ** 2 / n
    c = p + z ** 2 / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2))
    return ((c - h) / d, (c + h) / d)


# ---------------------------------------------------------------------------
# 粗粒度分层基线（无属性相似性权重，仅按 z 的边际分位数切分）
# ---------------------------------------------------------------------------
def coarse_stratified_analysis(attribute_specs, coords, types, attrs, bandwidth,
                               src_type, tgt_type, n_quantiles=3,
                               n_permutations=199, seed=0):
    """按 z 的边际分位数将样本粗切为若干层，在每层内运行标准 CLQ。

    返回
    ----
    dict
        ``p_adj``  ：对层数做 Bonferroni 校正后的最小 p 值（用于判定"是否
                     存在条件协同"，即粗粒度基线的拒绝判据）
        ``max_clq``：各层 CLQ 的最大值
        ``argmax_stratum``：达到最大 CLQ 的层序号（0 起）
        ``loc_hit``：该层是否即为最上层（等价于"能否粗定位到条件区间"）
        ``n_subset``：各层样本量
    """
    z = attrs[:, 0]
    qs = np.quantile(z, np.linspace(0.0, 1.0, n_quantiles + 1)[1:-1])
    edges = np.concatenate([[-np.inf], qs, [np.inf]])

    specs = [s if s.type != AttributeType.CONTINUOUS
             else AttributeSpec(s.name, s.type, bandwidth=1.0) for s in attribute_specs]
    model = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=False, verbose=False)

    a_i, b_i = src_type - 1, tgt_type - 1
    ps, vals, ns = [], [], []
    for k in range(n_quantiles):
        lo, hi = edges[k], edges[k + 1]
        mask = (z > lo) & (z <= hi) if k < n_quantiles - 1 else (z > lo)
        n_sub = int(mask.sum())
        ns.append(n_sub)
        if n_sub < 30 or len(np.unique(types[mask])) < max(src_type, tgt_type):
            ps.append(1.0)
            vals.append(np.nan)
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            res = model.monte_carlo_test_global(coords[mask], types[mask].astype(np.int64),
                                                attrs[mask], bandwidth,
                                                n_permutations=n_permutations)
        ps.append(float(res['p_attract'][a_i, b_i]))
        vals.append(float(res['observed_gclq'][a_i, b_i]))

    vals_arr = np.asarray(vals, dtype=float)
    best = int(np.nanargmax(vals_arr)) if np.isfinite(vals_arr).any() else -1
    return {
        'p_min_raw': float(min(ps)),
        'p_adj': float(min(1.0, min(ps) * n_quantiles)),
        'max_clq': float(vals_arr[best]) if best >= 0 else np.nan,
        'argmax_stratum': best,
        'loc_hit': bool(best == n_quantiles - 1),
        'n_subset': ns,
    }


# ---------------------------------------------------------------------------
# A. size / power（四种口径）
# ---------------------------------------------------------------------------
def run_size_power(theta_grid, attr_bw=ATTR_BW_MAIN, n_rep=100, n_perm=199,
                   verbose=True):
    rows = []
    t0 = time.time()
    for theta in theta_grid:
        for rep in range(n_rep):
            seed = 1000 + rep
            coords, types, attrs, _ = ss.generate_conditional_data(theta, seed=seed)

            m1 = ss.make_model(True, attr_bw)
            r1 = m1.monte_carlo_test_global(coords, types, attrs, ss.BANDWIDTH,
                                            n_permutations=n_perm)
            m2 = ss.make_model(False, attr_bw)
            r2 = m2.monte_carlo_test_global(coords, types, attrs, ss.BANDWIDTH,
                                            n_permutations=n_perm)
            r3 = ss.oracle_subgroup_analysis(m1.attribute_specs, coords, types, attrs,
                                             ss.BANDWIDTH, ss.SRC, ss.TGT, 0, ss.Z_COND,
                                             n_permutations=n_perm)
            r4 = coarse_stratified_analysis(m1.attribute_specs, coords, types, attrs,
                                            ss.BANDWIDTH, ss.SRC, ss.TGT,
                                            n_quantiles=3, n_permutations=n_perm)

            a, b = ss.SRC - 1, ss.TGT - 1
            rows.append({'theta': theta, 'rep': rep, 'variant': 'asw_stclq',
                         'value': float(r1['observed_gclq'][a, b]),
                         'p': float(r1['p_attract'][a, b]),
                         'sig': bool(r1['p_attract'][a, b] < ss.ALPHA)})
            rows.append({'theta': theta, 'rep': rep, 'variant': 'clq_full',
                         'value': float(r2['observed_gclq'][a, b]),
                         'p': float(r2['p_attract'][a, b]),
                         'sig': bool(r2['p_attract'][a, b] < ss.ALPHA)})
            rows.append({'theta': theta, 'rep': rep, 'variant': 'clq_oracle',
                         'value': r3['mc_clq'], 'p': r3['p_value'],
                         'sig': bool(r3['significant'])})
            rows.append({'theta': theta, 'rep': rep, 'variant': 'clq_coarse',
                         'value': r4['max_clq'], 'p': r4['p_adj'],
                         'sig': bool(r4['p_adj'] < ss.ALPHA),
                         'loc_hit': r4['loc_hit']})
        if verbose:
            log(f'  [A] theta={theta}: done ({time.time()-t0:.0f}s)')

    df = pd.DataFrame(rows)
    summ = (df.groupby(['theta', 'variant'])
              .agg(n_rep=('sig', 'size'), reject_rate=('sig', 'mean'),
                   mean_value=('value', 'mean'), sd_value=('value', 'std'))
              .reset_index())
    hit = (df[df['variant'] == 'clq_coarse']
           .groupby('theta')['loc_hit'].mean().rename('loc_hit_rate').reset_index())
    summ = summ.merge(hit, on='theta', how='left')
    df.to_csv(OUT_DIR / 'revA_size_power_raw.csv', index=False, encoding='utf-8-sig')
    summ.to_csv(OUT_DIR / 'revA_size_power.csv', index=False, encoding='utf-8-sig')
    return df, summ


# ---------------------------------------------------------------------------
# B. 条件定位：置换单位敏感性
# ---------------------------------------------------------------------------
def run_localization(theta_grid, attr_bw=ATTR_BW_MAIN, n_rep=50, n_perm=499,
                     verbose=True):
    rows = []
    t0 = time.time()
    for theta in theta_grid:
        for rep in range(n_rep):
            seed = 5000 + rep
            coords, types, attrs, _ = ss.generate_conditional_data(theta, seed=seed)
            m = ss.make_model(True, attr_bw)
            m0 = ss.make_model(False, attr_bw)

            rc = ss.conditional_localization_test(
                m, coords, types, attrs, ss.BANDWIDTH, ss.SRC, ss.TGT, 0, ss.Z_COND,
                n_permutations=n_perm, permute='attribute', seed=seed)
            rs = ss.conditional_localization_test(
                m, coords, types, attrs, ss.BANDWIDTH, ss.SRC, ss.TGT, 0, ss.Z_COND,
                n_permutations=n_perm, permute='attribute_src', seed=seed)
            rn = ss.conditional_localization_test(
                m, coords, types, attrs, ss.BANDWIDTH, ss.SRC, ss.TGT, 0, ss.Z_COND,
                n_permutations=n_perm, permute='label', seed=seed)
            r0 = ss.conditional_localization_test(
                m0, coords, types, attrs, ss.BANDWIDTH, ss.SRC, ss.TGT, 0, ss.Z_COND,
                n_permutations=n_perm, permute='label', seed=seed)

            for tag, r in (('asw_stclq_calibrated', rc), ('asw_stclq_calibrated_src', rs),
                           ('asw_stclq_naive', rn), ('clq_noattr', r0)):
                rows.append({'theta': theta, 'rep': rep, 'variant': tag,
                             'mean_in': r['mean_in'], 'mean_out': r['mean_out'],
                             'diff': r['diff_obs'], 'p': r['p_value'],
                             'sig': bool(r['p_value'] < ss.ALPHA)
                             if np.isfinite(r['p_value']) else False})
        if verbose:
            log(f'  [B] localization theta={theta}: done ({time.time()-t0:.0f}s)')

    df = pd.DataFrame(rows)
    summ = (df.groupby(['theta', 'variant'])
              .agg(n_rep=('sig', 'size'), reject_rate=('sig', 'mean'),
                   mean_diff=('diff', 'mean'), sd_diff=('diff', 'std'),
                   mean_in=('mean_in', 'mean'), mean_out=('mean_out', 'mean'))
              .reset_index())
    df.to_csv(OUT_DIR / 'revB_localization_raw.csv', index=False, encoding='utf-8-sig')
    summ.to_csv(OUT_DIR / 'revB_localization.csv', index=False, encoding='utf-8-sig')
    return df, summ


# ---------------------------------------------------------------------------
# C. 校准曲线（θ=0 的 size 与 θ=2 的 power）
# ---------------------------------------------------------------------------
def run_calibration(n_rep=200, n_perm=499, verbose=True):
    rows = []
    t0 = time.time()
    for attr_bw, tag_bw in ((ATTR_BW_MAIN, 'b_m=0.3'), (ATTR_BW_MIS, 'b_m=1.5')):
        for theta in (0.0, 2.0):
            n_naive = n_cal = n_src = 0
            for rep in range(n_rep):
                seed = 7000 + rep
                coords, types, attrs, _ = ss.generate_conditional_data(theta, seed=seed)
                m = ss.make_model(True, attr_bw)
                rc = ss.conditional_localization_test(
                    m, coords, types, attrs, ss.BANDWIDTH, ss.SRC, ss.TGT, 0, ss.Z_COND,
                    n_permutations=n_perm, permute='attribute', seed=seed)
                rs = ss.conditional_localization_test(
                    m, coords, types, attrs, ss.BANDWIDTH, ss.SRC, ss.TGT, 0, ss.Z_COND,
                    n_permutations=n_perm, permute='attribute_src', seed=seed)
                rn = ss.conditional_localization_test(
                    m, coords, types, attrs, ss.BANDWIDTH, ss.SRC, ss.TGT, 0, ss.Z_COND,
                    n_permutations=n_perm, permute='label', seed=seed)
                n_cal += int(rc['p_value'] < ss.ALPHA)
                n_src += int(rs['p_value'] < ss.ALPHA)
                n_naive += int(rn['p_value'] < ss.ALPHA)
            for tag, k in (('calibrated_all', n_cal), ('calibrated_src', n_src),
                           ('naive_label', n_naive)):
                lo, hi = _wilson(k, n_rep)
                rows.append({'attr_bandwidth': tag_bw, 'theta': theta, 'test': tag,
                             'n_rep': n_rep, 'n_reject': k, 'reject_rate': k / n_rep,
                             'ci_low': lo, 'ci_high': hi})
            if verbose:
                log(f'  [C] {tag_bw} theta={theta}: cal={n_cal}/{n_rep} '
                    f'src={n_src}/{n_rep} naive={n_naive}/{n_rep} ({time.time()-t0:.0f}s)')
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / 'revC_calibration.csv', index=False, encoding='utf-8-sig')
    return df


# ---------------------------------------------------------------------------
# D. 示例算例（b_m = 0.3）
# ---------------------------------------------------------------------------
def run_demo(seed=2026, theta=2.0, attr_bw=ATTR_BW_MAIN):
    coords, types, attrs, meta = ss.generate_conditional_data(theta, seed=seed)
    m = ss.make_model(True, attr_bw)
    m0 = ss.make_model(False, attr_bw)

    g_attr = m.single_period_global_asw_stclq(coords, types, attrs, ss.BANDWIDTH)['mc_gclq']
    g_no = m0.single_period_global_asw_stclq(coords, types, attrs, ss.BANDWIDTH)['mc_gclq']
    mc = m.monte_carlo_test_global(coords, types, attrs, ss.BANDWIDTH, n_permutations=999)
    orc = ss.oracle_subgroup_analysis(m.attribute_specs, coords, types, attrs,
                                      ss.BANDWIDTH, ss.SRC, ss.TGT, 0, ss.Z_COND,
                                      n_permutations=999)
    coarse = coarse_stratified_analysis(m.attribute_specs, coords, types, attrs,
                                        ss.BANDWIDTH, ss.SRC, ss.TGT,
                                        n_quantiles=3, n_permutations=999)

    loc = m.single_period_local_asw_stclq(coords, types, attrs, ss.BANDWIDTH)['mc_lclq']
    loc0 = m0.single_period_local_asw_stclq(coords, types, attrs, ss.BANDWIDTH)['mc_lclq']
    src_mask = types == ss.SRC
    z_src = attrs[src_mask, 0]
    v_attr = loc[src_mask, ss.SRC - 1, ss.TGT - 1]
    v_no = loc0[src_mask, ss.SRC - 1, ss.TGT - 1]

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
    pd.DataFrame(prof).to_csv(OUT_DIR / 'revD_local_profile.csv',
                              index=False, encoding='utf-8-sig')

    return {
        'attr_bandwidth': attr_bw,
        'n_total': len(coords), 'n_A': int((types == 1).sum()),
        'n_B': int((types == 2).sum()), 'n_C': int((types == 3).sum()),
        'n_cond_A': int(meta['n_cond_a']), 'n_extra_B': int(meta['n_extra_b']),
        'global_AB_attr': float(g_attr[ss.SRC - 1, ss.TGT - 1]),
        'global_AB_noattr': float(g_no[ss.SRC - 1, ss.TGT - 1]),
        'p_AB_attr': float(mc['p_attract'][ss.SRC - 1, ss.TGT - 1]),
        'oracle': orc,
        'coarse': coarse,
        'local_mean_cond_attr': float(v_attr[(z_src >= ss.Z_COND[0]) &
                                             (z_src <= ss.Z_COND[1])].mean()),
        'local_mean_other_attr': float(v_attr[(z_src < ss.Z_COND[0]) |
                                              (z_src > ss.Z_COND[1])].mean()),
        'local_mean_cond_noattr': float(v_no[(z_src >= ss.Z_COND[0]) &
                                             (z_src <= ss.Z_COND[1])].mean()),
        'local_mean_other_noattr': float(v_no[(z_src < ss.Z_COND[0]) |
                                              (z_src > ss.Z_COND[1])].mean()),
    }


def main():
    t0 = time.time()
    out = {}
    log('=' * 70)
    log('投稿修订补充模拟实验（主规格 b_m = %.1f）' % ATTR_BW_MAIN)
    log('=' * 70)

    log('\n[A] size / power（四口径：asw_stclq / clq_full / clq_oracle / clq_coarse）...')
    _, sA = run_size_power([0.0, 0.5, 1.0, 2.0], n_rep=100, n_perm=199)
    log(sA.to_string(index=False))
    out['A_size_power'] = sA.to_dict(orient='records')

    log('\n[B] 条件定位（置换单位敏感性）...')
    _, sB = run_localization([0.0, 2.0], n_rep=50, n_perm=499)
    log(sB.to_string(index=False))
    out['B_localization'] = sB.to_dict(orient='records')

    log('\n[C] 校准曲线（n_rep=200）...')
    sC = run_calibration(n_rep=200, n_perm=499)
    log(sC.to_string(index=False))
    out['C_calibration'] = sC.to_dict(orient='records')

    log('\n[D] 示例算例（b_m=0.3）...')
    demo = run_demo()
    log(json.dumps(demo, indent=2, ensure_ascii=False))
    out['D_demo'] = demo

    out['elapsed_sec'] = round(time.time() - t0, 1)
    (OUT_DIR / 'revision_summary.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    log(f'\n完成，耗时 {out["elapsed_sec"]:.0f}s -> {OUT_DIR}')


if __name__ == '__main__':
    main()
