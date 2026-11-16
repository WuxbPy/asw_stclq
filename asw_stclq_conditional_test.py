#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ASW-STCLQ 条件化分析的两项补充工具
=================================

本模块解决 ASW-STCLQ 方法学评估中的两个关键问题：

1. **校准的条件定位检验**（``conditional_localization_test``）

   朴素做法是在源类型点内部随机重排"是否属于条件组"的标签
   （``permute='label'``）。该做法在 ASW-STCLQ 下是**无效**的：局部 ASW-STCLQ
   的取值本身依赖于属性权重 $w_a(z_i, z_j)$，因此不同 $z$ 的点的局部值
   在原假设下并不可交换，导致第一类错误率严重膨胀。

   正确做法是**条件置换**（``permute='attribute'``）：在全部点上重排属性列
   $z$，从而保持属性的边缘分布、保留属性权重的几何结构，但打破"属性与
   空间聚集结构之间的关联"——这正是原假设。置换后重新计算局部 ASW-STCLQ 与
   组间差值，得到有效的零分布。

2. **oracle 子集基线**（``oracle_subgroup_analysis``）

   若研究者**事先已知**条件变量与条件区间，最直接的做法是只在满足条件的
   子集上运行标准 CLQ（关闭属性加权）。该"oracle"基线是评估 ASW-STCLQ
   增量价值所必需的对照：ASW-STCLQ 的真正优势应体现为**无需预先知道条件区间**。

Author: ASW-STCLQ Methodology
Date: 2026-09
"""

import contextlib
import io
import warnings

import numpy as np

warnings.filterwarnings('ignore')

from ASW_STCLQ import ASW_STCLQ, AttributeSpec, AttributeType  # noqa: E402


# =============================================================================
# 1. 校准的条件定位检验
# =============================================================================

def _local_values(model, coords, types, attributes, bandwidth, src_type, tgt_type):
    """计算并返回指定类型对的局部 ASW-STCLQ（长度 n）。"""
    with contextlib.redirect_stdout(io.StringIO()):
        res = model.single_period_local_asw_stclq(coords, types, attributes, bandwidth)
    return res['mc_lclq'][:, src_type - 1, tgt_type - 1]


def conditional_localization_test(model, coords, types, attributes, bandwidth,
                                  src_type, tgt_type, z_index=0, z_range=(7.0, 10.0),
                                  n_permutations=499, permute='attribute', seed=0):
    """
    检验"源类型点的局部 ASW-STCLQ 是否在指定属性区间内系统性升高"。

    Parameters
    ----------
    permute : {'attribute', 'attribute_src', 'label'}
        - ``'attribute'``（推荐，校准）：在**全部点**上重排属性列 ``z_index``，
          置换后重新计算局部 ASW-STCLQ。这同时打破源点与邻点的属性关联，
          对应"属性与空间聚集结构独立"这一较强的零假设。
        - ``'attribute_src'``（敏感性对照）：仅在**源类型点**内部重排属性列
          ``z_index``，邻点属性保持不变。对应"源点属性与协同结构独立"这一
          较弱的零假设，用于检验主结论对置换单位的稳健性。
        - ``'label'``（朴素，未校准）：仅在源类型点内部重排组标签。
          会低估零分布方差，导致第一类错误膨胀，仅用于对照演示。
    z_range : tuple
        条件区间 $(z_1, z_2)$。

    Returns
    -------
    dict
        含 ``diff_obs``、``p_value``、``mean_in``、``mean_out``、``n_in``、
        ``n_out``、``permute``、``n_permutations``。
    """
    src_mask = types == src_type
    loc = _local_values(model, coords, types, attributes, bandwidth, src_type, tgt_type)
    vals = loc[src_mask]
    z_src = attributes[src_mask, z_index]

    in_grp = (z_src >= z_range[0]) & (z_src <= z_range[1])
    if in_grp.sum() < 5 or (~in_grp).sum() < 5:
        return {'diff_obs': np.nan, 'p_value': np.nan,
                'mean_in': np.nan, 'mean_out': np.nan,
                'n_in': int(in_grp.sum()), 'n_out': int((~in_grp).sum()),
                'permute': permute, 'n_permutations': n_permutations}

    diff_obs = float(vals[in_grp].mean() - vals[~in_grp].mean())

    rng = np.random.default_rng(seed)
    n_exceed = 0
    n_valid = 0

    if permute == 'attribute':
        # 条件置换：重排全部点的属性列，保持属性边缘分布与权重几何，
        # 但破坏"属性—空间聚集"的关联（即原假设）
        for _ in range(n_permutations):
            attrs_p = attributes.copy()
            attrs_p[:, z_index] = rng.permutation(attributes[:, z_index])
            loc_p = _local_values(model, coords, types, attrs_p, bandwidth,
                                  src_type, tgt_type)
            vp = loc_p[src_mask]
            zp = attrs_p[src_mask, z_index]
            mi = (zp >= z_range[0]) & (zp <= z_range[1])
            if mi.sum() < 5 or (~mi).sum() < 5:
                continue
            n_valid += 1
            if (vp[mi].mean() - vp[~mi].mean()) >= diff_obs:
                n_exceed += 1
        denom = n_valid if n_valid > 0 else 1

    elif permute == 'attribute_src':
        # 敏感性对照：仅在源类型点内部重排属性列，邻点属性保持不变
        src_idx = np.where(src_mask)[0]
        for _ in range(n_permutations):
            attrs_p = attributes.copy()
            attrs_p[src_idx, z_index] = rng.permutation(attributes[src_idx, z_index])
            loc_p = _local_values(model, coords, types, attrs_p, bandwidth,
                                  src_type, tgt_type)
            vp = loc_p[src_mask]
            zp = attrs_p[src_mask, z_index]
            mi = (zp >= z_range[0]) & (zp <= z_range[1])
            if mi.sum() < 5 or (~mi).sum() < 5:
                continue
            n_valid += 1
            if (vp[mi].mean() - vp[~mi].mean()) >= diff_obs:
                n_exceed += 1
        denom = n_valid if n_valid > 0 else 1

    elif permute == 'label':
        # 朴素做法：仅重排源类型点内部的组标签（未校准，仅供对照）
        n_src = len(vals)
        n_in = int(in_grp.sum())
        for _ in range(n_permutations):
            perm = rng.permutation(n_src)
            if (vals[perm[:n_in]].mean() - vals[perm[n_in:]].mean()) >= diff_obs:
                n_exceed += 1
        denom = n_permutations

    else:
        raise ValueError(f"Unknown permute mode: {permute}")

    return {
        'diff_obs': diff_obs,
        'p_value': float((n_exceed + 1) / (denom + 1)),
        'mean_in': float(vals[in_grp].mean()),
        'mean_out': float(vals[~in_grp].mean()),
        'n_in': int(in_grp.sum()),
        'n_out': int((~in_grp).sum()),
        'permute': permute,
        'n_permutations': int(denom),
    }


# =============================================================================
# 2. oracle 子集基线
# =============================================================================

def oracle_subgroup_analysis(attribute_specs, coords, types, attributes, bandwidth,
                             src_type, tgt_type, z_index=0, z_range=(7.0, 10.0),
                             n_permutations=199, seed=0):
    """
    在**已知条件区间**的前提下，仅保留满足条件的点子集并运行标准 CLQ。

    这代表"若研究者事先知道条件变量与阈值"时可采用的最强基线。

    Returns
    -------
    dict
        ``n_subset``、``mc_clq``、``p_value``、``significant``、
        ``n_types_in_subset``。
    """
    z = attributes[:, z_index]
    mask = (z >= z_range[0]) & (z <= z_range[1])
    n_sub = int(mask.sum())

    c2 = coords[mask]
    t2 = types[mask].astype(np.int64)
    a2 = attributes[mask]

    n_present = len(np.unique(t2))
    if n_sub < 20 or n_present < max(src_type, tgt_type):
        return {'n_subset': n_sub, 'mc_clq': np.nan, 'p_value': np.nan,
                'significant': False, 'n_types_in_subset': n_present}

    specs = [s if s.type != AttributeType.CONTINUOUS
             else AttributeSpec(s.name, s.type, bandwidth=1.0)
             for s in attribute_specs]
    model = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=False, verbose=False)

    with contextlib.redirect_stdout(io.StringIO()):
        res = model.monte_carlo_test_global(c2, t2, a2, bandwidth,
                                            n_permutations=n_permutations)

    a_i, b_i = src_type - 1, tgt_type - 1
    if a_i >= res['observed_gclq'].shape[0] or b_i >= res['observed_gclq'].shape[1]:
        return {'n_subset': n_sub, 'mc_clq': np.nan, 'p_value': np.nan,
                'significant': False, 'n_types_in_subset': n_present}

    p = float(res['p_attract'][a_i, b_i])
    return {
        'n_subset': n_sub,
        'mc_clq': float(res['observed_gclq'][a_i, b_i]),
        'p_value': p,
        'significant': bool(p < 0.05),
        'n_types_in_subset': n_present,
    }
