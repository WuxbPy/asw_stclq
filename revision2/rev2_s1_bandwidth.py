#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rev2_s1_bandwidth.py -- "Naive analyst" benchmark for the attribute bandwidth.
=============================================================================

Reviewer 2 (point 3) and Reviewer 4 (F2) both object that the headline power
advantage of ASW-STCLQ is obtained with the attribute bandwidth b_m *matched to
the unknown condition scale*, so the "conditioning-free advantage" is circular.

This script quantifies how much of the advantage survives when b_m is set by a
rule that can actually be applied without knowing the ground truth:

    silverman   Silverman's rule of thumb on the marginal of z
    scott       Scott's rule
    loo_cv      leave-one-out likelihood cross-validation of the attribute density
    knn         adaptive rule: median distance in attribute space to the k-th
                nearest neighbour (k = 20 by default)
    oracle_bw   b_m = sigma of the condition noise (the truth) -- upper reference
    clq_full    standard CLQ, no attribute weight
    clq_oracle  hard subset z in [z1, z2] (knows the condition interval)
    clq_coarse  tertile-stratified CLQ with Bonferroni over strata

The same grid is evaluated for size (theta = 0) and power (theta > 0), with the
same generating mechanism as the paper (Section 3.1.1).

Output: revision2_results/S1_bandwidth_rules.csv
"""

import os
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import rev2_utils as U                 # noqa: E402

OUT = HERE.parent / "revision2_results"
OUT.mkdir(exist_ok=True)

SRC, TGT, K = 0, 1, 3
BW_S = 300.0
CUT = 3.0 * BW_S
Z_COND = (7.0, 10.0)
SIGMA_NOISE = 0.3
KINDS = [U.CONT]
RANGES = [10.0]


# ---------------------------------------------------------------------------
# data-driven bandwidth rules (nothing but the marginal of z is used)
# ---------------------------------------------------------------------------
def silverman(z):
    n = len(z)
    sd = np.std(z, ddof=1)
    iqr = np.subtract(*np.percentile(z, [75, 25]))
    a = min(sd, iqr / 1.34) if iqr > 0 else sd
    return 0.9 * a * n ** (-0.2)


def scott(z):
    return 1.06 * np.std(z, ddof=1) * len(z) ** (-0.2)


def loo_cv(z, grid=None):
    """Likelihood cross-validation for a Gaussian kernel density."""
    z = np.sort(z)
    n = len(z)
    if grid is None:
        grid = np.geomspace(0.05, 8.0, 80)
    best, best_bw = -np.inf, grid[0]
    for h in grid:
        d = (z[:, None] - z[None, :]) / h
        kern = np.exp(-0.5 * d * d).sum(axis=1) - 1.0     # drop self
        f = kern / ((n - 1) * h * np.sqrt(2 * np.pi))
        f = np.clip(f, 1e-300, None)
        ll = np.mean(np.log(f))
        if ll > best:
            best, best_bw = ll, h
    return float(best_bw)


def knn_bw(z, k=20):
    """Median distance in attribute space to the k-th nearest neighbour."""
    zs = np.sort(z)
    n = len(zs)
    k = min(k, n - 1)
    # for a sorted 1-D sample the k-th neighbour distance is the min of the
    # k-th left and k-th right gap
    left = np.full(n, np.inf)
    right = np.full(n, np.inf)
    left[k:] = zs[k:] - zs[:-k]
    right[:-k] = zs[k:] - zs[:-k]
    return float(np.median(np.minimum(left, right)))


RULES = {
    "silverman": silverman,
    "scott": scott,
    "loo_cv": loo_cv,
    "knn20": lambda z: knn_bw(z, 20),
    "knn5": lambda z: knn_bw(z, 5),
}


# ---------------------------------------------------------------------------
# baselines
# ---------------------------------------------------------------------------
def run_asw(coords, types, attrs, b_m, n_perm, seed):
    x, y, ps = U.project(coords, CUT)
    ps.z = attrs
    obs, _, p = U.global_test(ps, types, K, BW_S, CUT, KINDS, [b_m], RANGES,
                              n_perm=n_perm, seed=seed, n_jobs=1)
    return p[SRC, TGT], obs[SRC, TGT]


def run_clq_subset(coords, types, attrs, mask, n_perm, seed):
    """Standard CLQ on a hard subset (attribute weighting switched off)."""
    if mask.sum() < 40 or len(np.unique(types[mask])) < 2:
        return np.nan, np.nan
    cs, ts = coords[mask], types[mask]
    x, y, ps = U.project(cs, CUT)
    ps.z = attrs[mask]
    kk = len(np.unique(ts))
    if kk < K:
        return np.nan, np.nan
    obs, _, p = U.global_test(ps, ts, K, BW_S, CUT, KINDS, [1.0],
                              RANGES, n_perm=n_perm, seed=seed,
                              use_attr=False, n_jobs=1)
    return p[SRC, TGT], obs[SRC, TGT]


def run_clq_coarse(coords, types, attrs, n_perm, seed, n_strata=3):
    z = attrs[:, 0]
    qs = np.quantile(z, np.linspace(0, 1, n_strata + 1)[1:-1])
    edges = np.concatenate([[-np.inf], qs, [np.inf]])
    ps, vals = [], []
    for k in range(n_strata):
        if k < n_strata - 1:
            m = (z > edges[k]) & (z <= edges[k + 1])
        else:
            m = z > edges[k]
        p, v = run_clq_subset(coords, types, attrs, m, n_perm, seed + k)
        ps.append(1.0 if not np.isfinite(p) else p)
        vals.append(v)
    hit = int(np.nanargmax(np.asarray(vals)) == n_strata - 1) if np.isfinite(vals).any() else 0
    return min(1.0, min(ps) * n_strata), hit


# ---------------------------------------------------------------------------
# one replicate
# ---------------------------------------------------------------------------
def one_rep(theta, rep, n_perm, base_seed):
    seed = base_seed + 1000 * int(theta * 10) + rep
    coords, types, attrs, meta = U.generate_conditional_data(theta=theta, seed=seed)
    types = types - 1
    z = attrs[:, 0]

    row = {"theta": theta, "rep": rep, "n_total": meta["n_total"],
           "n_cond": meta["n_cond_a"],
           "prevalence": meta["n_cond_a"] / 200.0}

    for name, fn in RULES.items():
        b = float(fn(z))
        row[f"bw_{name}"] = b
        p, _ = run_asw(coords, types, attrs, b, n_perm, seed)
        row[f"rej_{name}"] = int(p <= 0.05)

    p, _ = run_asw(coords, types, attrs, SIGMA_NOISE, n_perm, seed)
    row["rej_oracle_bw"] = int(p <= 0.05)
    row["bw_oracle_bw"] = SIGMA_NOISE

    # hard-subset oracle: knows the condition interval
    m = (z >= Z_COND[0]) & (z <= Z_COND[1])
    p, _ = run_clq_subset(coords, types, attrs, m, n_perm, seed)
    row["rej_clq_oracle"] = int(np.isfinite(p) and p <= 0.05)
    row["n_oracle_subset"] = int(m.sum())

    # full-sample CLQ
    p, _ = run_clq_subset(coords, types, attrs, np.ones(len(z), bool), n_perm, seed)
    row["rej_clq_full"] = int(np.isfinite(p) and p <= 0.05)

    p, hit = run_clq_coarse(coords, types, attrs, n_perm, seed)
    row["rej_clq_coarse"] = int(p <= 0.05)
    row["coarse_hit"] = hit
    return row


def main(n_rep=200, n_perm=199, n_jobs=20):
    thetas = [0.0, 0.5, 1.0, 1.5, 2.0]
    t0 = time.time()
    rows = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(one_rep)(th, r, n_perm, 20261111) for th in thetas for r in range(n_rep))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "S1_bandwidth_rules_raw.csv", index=False)

    rej_cols = [c for c in df.columns if c.startswith("rej_")]
    agg = df.groupby("theta")[rej_cols].mean().reset_index()
    bw = df.groupby("theta")[[c for c in df.columns if c.startswith("bw_")]].mean().reset_index()
    agg = agg.merge(bw, on="theta")
    agg["coarse_hit"] = df.groupby("theta")["coarse_hit"].mean().values
    agg.to_csv(OUT / "S1_bandwidth_rules.csv", index=False)
    print(agg.round(3).to_string(index=False))
    print(f"elapsed {time.time()-t0:.0f}s")
    return agg


if __name__ == "__main__":
    main()
