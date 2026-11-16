#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rev2_utils.py -- Shared utilities for the second-round revision experiments.
============================================================================

Two building blocks are provided.

1. A *label-independent weight representation*.  In ASW-STCLQ the pairwise
   weight w_ij depends only on (coords_i, coords_j, z_i, z_j) and never on the
   type labels.  A type-label permutation therefore only re-assigns labels on a
   fixed list of weighted pairs, so the whole global statistic can be
   accumulated as

       S[a, b] = sum_{(i,j) in P} w_ij * 1[lab_i = a] * 1[lab_j = b]

   and GCLQ[a, b] = S[a, b] / (sum_c S[a, c]) / p_b.

   This is numerically identical to the reference implementation
   (``ASW_STCLQ._numba_global_asw_stclq``) but costs O(|P|) per permutation
   instead of O(N^2), which makes B = 9,999 or 99,999 permutations feasible.

2. Alternative attribute-aggregation schemes (arithmetic mean / weighted mean /
   geometric mean / minimum), so that the sensitivity of the results to the
   "equal importance, mutually compensable" assumption of Eq. (3) can be
   quantified (Reviewer 2, point 2).

All functions are deterministic given a seed.

Author: ASW-STCLQ team
"""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from numba import njit, prange
from scipy.spatial import cKDTree

# ---------------------------------------------------------------------------
# attribute kernels
# ---------------------------------------------------------------------------
CONT, CAT, ORD, BIN = 0, 1, 2, 3


@njit(cache=False, inline="always")
def _single_attr_weight(zi, zj, kind, bw, rng_):
    if kind == CONT:
        d = (zi - zj) / bw
        return np.exp(-0.5 * d * d)
    if kind == CAT:
        return 1.0 if zi == zj else 0.0
    if kind == ORD:
        d = (zi - zj) / rng_
        return 1.0 - abs(d) if abs(d) < 1.0 else 0.0
    # BIN
    return 1.0 if zi == zj else 0.0


@njit(cache=False, inline="always")
def _aggregate(vals, mode, wts, m):
    """mode: 0 arithmetic mean, 1 weighted mean, 2 geometric mean, 3 minimum."""
    if mode == 0:
        s = 0.0
        for k in range(m):
            s += vals[k]
        return s / m
    if mode == 1:
        s = 0.0
        tw = 0.0
        for k in range(m):
            s += wts[k] * vals[k]
            tw += wts[k]
        return s / tw
    if mode == 2:
        s = 1.0
        for k in range(m):
            s *= max(vals[k], 1e-12)
        return s ** (1.0 / m)
    # minimum (non-compensable conjunctive semantics)
    s = 1e18
    for k in range(m):
        if vals[k] < s:
            s = vals[k]
    return s


@njit(cache=False)
def _build_pairs_kernel(x, y, z, bw, cutoff, kinds, bws, ranges,
                        agg_mode, agg_wts, use_attr, indptr, indices):
    """Fill row-wise neighbour arrays (CSR-like) and their weights."""
    n = x.shape[0]
    rows = np.zeros(indptr[-1], dtype=np.int32)
    cols = np.zeros(indptr[-1], dtype=np.int32)
    wts = np.zeros(indptr[-1], dtype=np.float64)
    m = z.shape[1]
    vals = np.empty(m, dtype=np.float64)
    for i in range(n):
        k = indptr[i]
        for p in range(indptr[i], indptr[i + 1]):
            j = indices[p]
            if j == i:
                continue
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            d = np.sqrt(dx * dx + dy * dy)
            if d > cutoff:
                continue
            w_s = np.exp(-0.5 * (d / bw) ** 2)
            if w_s <= 1e-10:
                continue
            if use_attr:
                for t in range(m):
                    vals[t] = _single_attr_weight(z[i, t], z[j, t], kinds[t],
                                                  bws[t], ranges[t])
                w_a = _aggregate(vals, agg_mode, agg_wts, m)
                total = w_s * w_a
            else:
                total = w_s
            rows[k] = i
            cols[k] = j
            wts[k] = total
            k += 1
    # Slots left empty inside a row keep w = 0, so they are numerically inert
    # in both the global accumulation and the per-point local normalisation.
    return rows, cols, wts


@njit(cache=False, parallel=True)
def _null_chunk(rows, cols, wts, labs, K, B):
    """Accumulate S for B permuted label vectors (labs has shape (B, n))."""
    P = rows.shape[0]
    out = np.zeros((B, K, K))
    for b in prange(B):
        lab = labs[b]
        acc = np.zeros((K, K))
        for p in range(P):
            acc[lab[rows[p]], lab[cols[p]]] += wts[p]
        out[b] = acc
    return out


@njit(cache=False, parallel=True)
def _obs_chunk(rows, cols, wts, lab, K):
    P = rows.shape[0]
    res = np.zeros((K, K))
    acc = np.zeros((K, K))
    for p in range(P):
        acc[lab[rows[p]], lab[cols[p]]] += wts[p]
    for a in range(K):
        for b in range(K):
            res[a, b] = acc[a, b]
    return res


@njit(cache=False, parallel=True)
def _local_chunk(rows, cols, wts, indptr, lab, K):
    """Per-point local ASW-STCLQ (n, K, K); only the source row is filled."""
    n = indptr.shape[0] - 1
    out = np.zeros((n, K, K))
    for i in prange(n):
        tw = 0.0
        for p in range(indptr[i], indptr[i + 1]):
            tw += wts[p]
        if tw <= 1e-10:
            continue
        a = lab[i]
        for p in range(indptr[i], indptr[i + 1]):
            out[i, a, lab[cols[p]]] += wts[p]
        for b in range(K):
            out[i, a, b] /= tw
    return out


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
class PairSet:
    """Weighted neighbour pairs on a fixed point set."""

    def __init__(self, x, y, z, indptr, indices):
        self.x, self.y, self.z = x, y, z
        self.indptr = indptr
        self.indices = indices

    def weights(self, bw, cutoff, kinds, bws, ranges, agg_mode=0,
                agg_wts=None, use_attr=True):
        m = self.z.shape[1]
        if agg_wts is None:
            agg_wts = np.ones(m)
        rows, cols, w = _build_pairs_kernel(
            self.x, self.y, self.z, bw, cutoff, np.asarray(kinds, np.int64),
            np.asarray(bws, np.float64), np.asarray(ranges, np.float64),
            int(agg_mode), np.asarray(agg_wts, np.float64), bool(use_attr),
            self.indptr, self.indices)
        return rows, cols, w


def project(coords, cutoff):
    """Project lon/lat to metres (matching the reference implementation) and
    build a KD-tree with a row-wise neighbour list truncated at ``cutoff``."""
    lat0 = float(np.mean(coords[:, 1]))
    sx, sy = 111000.0 * np.cos(np.radians(lat0)), 111000.0
    x = coords[:, 0] * sx
    y = coords[:, 1] * sy
    tree = cKDTree(np.column_stack([x, y]))
    lists = tree.query_ball_point(np.column_stack([x, y]), r=cutoff, workers=-1)
    indptr = np.zeros(len(lists) + 1, dtype=np.int64)
    for i, L in enumerate(lists):
        indptr[i + 1] = indptr[i] + len(L)
    indices = np.concatenate([np.asarray(sorted(L), dtype=np.int32) for L in lists])
    return x, y, PairSet(x, y, None, indptr, indices)


def attach_attrs(ps, z):
    ps.z = np.atleast_2d(z)
    if ps.z.shape[0] != ps.indptr.shape[0] - 1:
        ps.z = ps.z.reshape(-1, 1)
    return ps


def gclq_from_S(S, labels, K):
    n = labels.shape[0]
    p = np.bincount(labels, minlength=K) / n
    den = S.sum(axis=1)
    out = np.full((K, K), np.nan)
    for a in range(K):
        for b in range(K):
            if den[a] > 1e-12 and p[b] > 1e-12:
                out[a, b] = S[a, b] / den[a] / p[b]
    return out


def _normalise(S, labels, K):
    """Turn an array of weight-sum matrices (B, K, K) into quotients."""
    n = labels.shape[0]
    p = np.bincount(labels, minlength=K) / n
    den = S.sum(axis=2, keepdims=True)                     # (B, K, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        G = S / den / p[None, None, :]
    G[~np.isfinite(G)] = np.nan
    return G


def global_test(ps, labels, K, bw, cutoff, kinds, bws, ranges,
                n_perm=999, seed=0, agg_mode=0, agg_wts=None, use_attr=True,
                n_jobs=8):
    """Observed global matrix plus a Monte-Carlo label-permutation null.

    Returns (obs, G_perm, p_attract), where G_perm holds the permuted
    *quotients* of shape (n_perm, K, K)."""
    labels = np.asarray(labels, np.int64)
    rows, cols, w = ps.weights(bw, cutoff, kinds, bws, ranges, agg_mode,
                               agg_wts, use_attr)
    S_obs = _obs_chunk(rows, cols, w, labels, K)
    obs = gclq_from_S(S_obs, labels, K)

    n = labels.shape[0]
    per = max(1, n_perm // n_jobs)
    chunks = [min(per, n_perm - i * per) for i in range(n_jobs)]
    chunks = [c for c in chunks if c > 0]
    # bound the memory of the (B, n) label block inside each worker
    sub = max(1, int(2.0e7 // max(n, 1)))

    def work(ci, B):
        rng = np.random.default_rng(seed + 1000 * ci)
        out = []
        left = B
        while left > 0:
            b = min(sub, left)
            labs = np.empty((b, n), dtype=np.int64)
            for t in range(b):
                labs[t] = rng.permutation(labels)
            out.append(_null_chunk(rows, cols, w, labs, K, b))
            left -= b
        return np.concatenate(out, axis=0)

    S_perm = np.concatenate(Parallel(n_jobs=n_jobs)(
        delayed(work)(ci, B) for ci, B in enumerate(chunks)), axis=0)

    # The permutation preserves the multiset of labels (so p_b is invariant)
    # but not the per-source total weight, so the null has to be formed on the
    # normalised quotient, not on the raw weight sums.
    G_perm = _normalise(S_perm, labels, K)

    p = np.zeros((K, K))
    for a in range(K):
        for b in range(K):
            p[a, b] = (np.sum(G_perm[:, a, b] >= obs[a, b]) + 1) / (n_perm + 1)
    return obs, G_perm, p


def observed_only(ps, labels, K, bw, cutoff, kinds, bws, ranges,
                  agg_mode=0, agg_wts=None, use_attr=True):
    labels = np.asarray(labels, np.int64)
    rows, cols, w = ps.weights(bw, cutoff, kinds, bws, ranges, agg_mode,
                               agg_wts, use_attr)
    S = _obs_chunk(rows, cols, w, labels, K)
    return gclq_from_S(S, labels, K), S


def local_ab(ps, labels, K, src, tgt, bw, cutoff, kinds, bws, ranges,
             agg_mode=0, agg_wts=None, use_attr=True):
    """Local ASW-STCLQ_{src->tgt} at every source-type point."""
    labels = np.asarray(labels, np.int64)
    rows, cols, w = ps.weights(bw, cutoff, kinds, bws, ranges, agg_mode,
                               agg_wts, use_attr)
    loc = _local_chunk(rows, cols, w, ps.indptr, labels, K)
    p_tgt = np.bincount(labels, minlength=K)[tgt] / labels.shape[0]
    v = loc[:, src, tgt] / p_tgt
    return v[labels == src]


# ---------------------------------------------------------------------------
# conditional-localisation test with an arbitrary aggregation scheme
# ---------------------------------------------------------------------------
def conditional_localisation(ps, labels, K, src, tgt, attr_col, cond_lo,
                             cond_hi, bw, cutoff, kinds, bws, ranges,
                             n_perm=499, seed=0, agg_mode=0, agg_wts=None):
    """Calibrated attribute-conditional permutation test (Eqs. 8-9).

    The attribute column is permuted over all points; local statistics and the
    condition membership are recomputed from the permuted attribute."""
    labels = np.asarray(labels, np.int64)
    z = ps.z.copy()
    zcol = z[:, attr_col].copy()

    def delta_for(zvec):
        ps.z = z.copy()
        ps.z[:, attr_col] = zvec
        v = local_ab(ps, labels, K, src, tgt, bw, cutoff, kinds, bws, ranges,
                     agg_mode, agg_wts)
        inz = zvec[labels == src]
        ing = (inz >= cond_lo) & (inz <= cond_hi)
        if ing.sum() < 5 or (~ing).sum() < 5:
            return np.nan
        return float(v[ing].mean() - v[~ing].mean())

    obs = delta_for(zcol)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        d = delta_for(rng.permutation(zcol))
        if np.isfinite(d):
            null.append(d)
    null = np.asarray(null)
    p = (np.sum(null >= obs) + 1) / (len(null) + 1)
    return obs, p, null


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


# ---------------------------------------------------------------------------
# baseline generator (verbatim copy of simulation_study.generate_conditional_data,
# kept here so that the revision scripts do not have to import the numba-cached
# reference module; the random stream is identical)
# ---------------------------------------------------------------------------
REGION_M = 3000.0
LAT_BASE = 51.50
MPD = 111000.0


def generate_conditional_data(theta, n_a=200, n_c=200, n_b0=120, seed=None,
                              z_cond=(7.0, 10.0), z_noise=0.3):
    rng = np.random.default_rng(seed)
    dlon, dlat = REGION_M / (MPD * np.cos(np.radians(LAT_BASE))), REGION_M / MPD
    lon0, lat0 = -dlon / 2.0, LAT_BASE - dlat / 2.0

    def uniform(n):
        return np.column_stack([lon0 + rng.uniform(0, dlon, n),
                                lat0 + rng.uniform(0, dlat, n)])

    coords_a, z_a = uniform(n_a), rng.uniform(0, 10, n_a)
    coords_c, z_c = uniform(n_c), rng.uniform(0, 10, n_c)
    coords_b = [uniform(n_b0)]
    z_b = [rng.uniform(0, 10, n_b0)]

    cond = (z_a >= z_cond[0]) & (z_a <= z_cond[1])
    extra_c, extra_z = [], []
    for idx in np.where(cond)[0]:
        m = rng.poisson(theta)
        if m <= 0:
            continue
        r = 150.0 * np.sqrt(rng.uniform(0, 1, m))
        th = rng.uniform(0, 2 * np.pi, m)
        ox, oy = r * np.cos(th), r * np.sin(th)
        extra_c.append(np.column_stack([
            coords_a[idx, 0] + ox / (MPD * np.cos(np.radians(LAT_BASE))),
            coords_a[idx, 1] + oy / MPD]))
        extra_z.append(np.clip(z_a[idx] + rng.normal(0, z_noise, m), 0, 10))

    if extra_c:
        coords_b.append(np.vstack(extra_c))
        z_b.append(np.concatenate(extra_z))

    coords = np.vstack([coords_a, np.vstack(coords_b), coords_c])
    types = np.concatenate([np.ones(n_a, dtype=np.int64),
                            np.full(len(np.vstack(coords_b)), 2, dtype=np.int64),
                            np.full(n_c, 3, dtype=np.int64)])
    attrs = np.concatenate([z_a, np.concatenate(z_b), z_c]).reshape(-1, 1)
    return coords, types, attrs, {"n_cond_a": int(cond.sum()),
                                  "n_extra_b": int(sum(len(e) for e in extra_c)),
                                  "n_total": len(coords)}
