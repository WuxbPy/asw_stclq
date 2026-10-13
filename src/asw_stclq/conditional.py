#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Two supplementary tools for ASW-STCLQ conditional analysis
==========================================================

This module addresses two key issues in the methodological evaluation of ASW-STCLQ:

1. **Calibrated conditional localization test** (``conditional_localization_test``)

   The naive approach is to randomly reshuffle, within the source-type points, the label of
   "whether a point belongs to the conditioning group" (``permute='label'``). Under ASW-STCLQ
   this approach is **invalid**: the value of the local ASW-STCLQ itself depends on the attribute
   weights $w_a(z_i, z_j)$, so the local values of points with different $z$ are not exchangeable
   under the null hypothesis, which leads to a severe inflation of the Type I error rate.

   The correct approach is **attribute-conditional permutation** (``permute='attribute'``):
   reshuffle the attribute column $z$ over all points, thereby preserving the marginal
   distribution of the attribute and retaining the geometric structure of the attribute weights,
   while breaking "the association between the attribute and the spatial clustering structure" —
   which is exactly the null hypothesis. After permutation, the local ASW-STCLQ and the
   between-group difference are recomputed to obtain a valid null distribution.

2. **Oracle subgroup baseline** (``oracle_subgroup_analysis``)

   If the researcher **already knows in advance** the conditioning variable and the conditioning
   interval, the most direct approach is to run the standard CLQ (with attribute weighting turned
   off) on the subset satisfying the condition only. This "oracle" baseline is the comparison
   needed to assess the incremental value of ASW-STCLQ: the real advantage of ASW-STCLQ should be
   that it **does not require knowing the conditioning interval in advance**.

Author: ASW-STCLQ Methodology
Date: 2026-09
"""

import contextlib
import io

import numpy as np

from .core import ASW_STCLQ, AttributeSpec, AttributeType  # noqa: E402


# =============================================================================
# 1. Calibrated conditional localization test
# =============================================================================

def _local_values(model, coords, types, attributes, bandwidth, src_type, tgt_type):
    """Compute and return the local ASW-STCLQ of the specified type pair (length n)."""
    with contextlib.redirect_stdout(io.StringIO()):
        res = model.single_period_local_asw_stclq(coords, types, attributes, bandwidth)
    return res['mc_lclq'][:, src_type - 1, tgt_type - 1]


def conditional_localization_test(model, coords, types, attributes, bandwidth,
                                  src_type, tgt_type, z_index=0, z_range=(7.0, 10.0),
                                  n_permutations=499, permute='attribute', seed=0):
    """
    Test whether "the local ASW-STCLQ of the source-type points is systematically elevated within
    the specified attribute interval".

    Parameters
    --------------
    permute : {'attribute', 'label'}
        - ``'attribute'`` (recommended, calibrated): reshuffle the attribute column ``z_index``
          over all points and recompute the local ASW-STCLQ after permutation. This is a valid
          conditional permutation test.
        - ``'label'`` (naive, uncalibrated): reshuffle the group labels within the source-type
          points only. This will understate the variance of the null distribution, leading to
          inflation of the Type I error, and is for comparison only.
    z_range : tuple
        The conditioning interval $(z_1, z_2)$.

    Returns
    -----------
    dict
        Contains ``diff_obs``, ``p_value``, ``mean_in``, ``mean_out``, ``n_in``,
        ``n_out``, ``permute``, ``n_permutations``.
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
        # attribute-conditional permutation: reshuffle the attribute column over all points,
        # preserving the attribute's marginal distribution and the geometric structure of the
        # weights, but breaking the "attribute—spatial clustering" association (the null hypothesis)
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

    elif permute == 'label':
        # naive approach: reshuffle the group labels within the source-type points only
        # (uncalibrated, for comparison only)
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
# 2. Oracle subgroup baseline
# =============================================================================

def oracle_subgroup_analysis(attribute_specs, coords, types, attributes, bandwidth,
                             src_type, tgt_type, z_index=0, z_range=(7.0, 10.0),
                             n_permutations=199, seed=0):
    """
    Given **a known conditioning interval**, retain only the points satisfying the condition and
    run the standard CLQ.

    This represents the strongest baseline available when "the researcher knows the conditioning
    variable and the threshold in advance".

    Returns
    -----------
    dict
        ``n_subset``, ``mc_clq``, ``p_value``, ``significant``,
        ``n_types_in_subset``.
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
