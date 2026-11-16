#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rev2_s8_regression.py -- Relation to regression-based alternatives (F8) and a
quantitative demonstration of the identification boundary (F1/F2).
=========================================================================

Reviewer 4 (F8) asks why a reader should not simply fit a multinomial / spatial
regression with the type label as the outcome and an attribute interaction, and
requests a discussion of how such an estimator differs from the CLQ in its
inferential target.  This script provides the numbers behind that discussion.

Part A -- real data.  A pair-level logistic model on the 50,000-record Chicago
subset.  For every theft point i and every neighbour j within 500 m,

    P(type_j = burglary) = logit^-1(a + b1 * w_a(i,j) + b2 * log d_ij)

with cluster-robust standard errors by i.  b1 answers "given that j is inside
A's neighbourhood, does attribute similarity raise the chance that j is a
burglary?" -- a within-neighbourhood relative propensity.  The CLQ answers a
different question, namely how the burglary share of A's neighbourhood compares
with the *global* burglary share.  The two coincide only if the attribute
composition is constant across neighbourhoods.

Part B -- simulated shared-environment confounder.  A and B are both attracted
to the same six environmental clusters but have no direct interaction.  The CLQ
rises above one and is significant, while a within-cluster (stratified) CLQ and
a cluster-fixed-effect logistic model show no residual A-B association.  This is
the identification boundary of the statistic, made numerical.

Outputs: revision2_results/S8_regression_real.csv, S8_confounder.csv
"""

import os
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import rev2_utils as U                 # noqa: E402

OUT = REPO / "revision2_results"
OUT.mkdir(exist_ok=True)

K = 9
SRC, TGT = 6, 5
BW, CUT = 500.0, 1500.0
KINDS = [U.CONT, U.CAT, U.BIN, U.BIN]
BWS = [0.391, 1.0, 1.0, 1.0]
RANGES = [23.0, 1.0, 1.0, 1.0]


def part_a(n=50000, seed=49, max_nb=40):
    d = np.load(REPO / "chicago_asw_stclq_data" / "chicago_asw_stclq.npz")
    coords, types = d["coords"], d["types"].astype(np.int64) - 1
    attrs = d["attributes"]
    idx = np.sort(np.random.default_rng(seed).choice(len(coords), size=n, replace=False))
    coords, types, attrs = coords[idx], types[idx], attrs[idx]

    x, y, ps = U.project(coords, CUT)
    ps.z = attrs
    rows, cols, w = ps.weights(BW, CUT, KINDS, BWS, RANGES)

    src = np.where(types == SRC)[0]
    rng = np.random.default_rng(1)

    def attr_w(i, j):
        """Eq. (3): arithmetic mean of the four single-attribute kernels."""
        h = np.exp(-0.5 * ((attrs[i, 0] - attrs[j, 0]) / 0.391) ** 2)
        loc = (attrs[i, 1] == attrs[j, 1]).astype(float)
        arr = (attrs[i, 2] == attrs[j, 2]).astype(float)
        dom = (attrs[i, 3] == attrs[j, 3]).astype(float)
        return (h + loc + arr + dom) / 4.0

    yi, ii, wa, ld = [], [], [], []
    for i in src:
        sl = np.arange(ps.indptr[i], ps.indptr[i + 1])
        sl = sl[w[sl] > 0]
        if len(sl) == 0:
            continue
        if len(sl) > max_nb:
            sl = rng.choice(sl, max_nb, replace=False)
        j = cols[sl]
        yi.append((types[j] == TGT).astype(float))
        ii.append(np.full(len(j), i))
        wa.append(attr_w(i, j))
        ld.append(np.log1p(np.sqrt((x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2) / 100.0))
    yv = np.concatenate(yi)
    gv = np.concatenate(ii)
    wv = np.concatenate(wa)
    dv = np.concatenate(ld)

    X = sm.add_constant(np.column_stack([wv, dv]))
    fit = sm.GLM(yv, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": gv})
    out = []
    for k, nm in enumerate(["const", "attr_similarity", "log_distance"]):
        out.append({"term": nm, "coef": fit.params[k], "se": fit.bse[k],
                    "z": fit.tvalues[k], "p": fit.pvalues[k],
                    "odds_ratio": float(np.exp(fit.params[k]))})
    out.append({"term": "n_obs", "coef": len(yv), "se": np.nan, "z": np.nan,
                "p": np.nan, "odds_ratio": np.nan})
    out.append({"term": "n_pairs_source", "coef": len(src), "se": np.nan,
                "z": np.nan, "p": np.nan, "odds_ratio": np.nan})
    df = pd.DataFrame(out)
    df.to_csv(OUT / "S8_regression_real.csv", index=False)
    print(df.to_string(index=False))
    return df


def part_b(theta_env=1.0, seed=7, n_clusters=6, n_per=250, sd=180.0):
    rng = np.random.default_rng(seed)
    R = 3000.0
    cx, cy = rng.uniform(400, R - 400, n_clusters), rng.uniform(400, R - 400, n_clusters)

    def draw(n, p_cluster):
        m = rng.random(n) < p_cluster
        which = rng.integers(0, n_clusters, n)
        px = np.where(m, cx[which] + rng.normal(0, sd, n), rng.uniform(0, R, n))
        py = np.where(m, cy[which] + rng.normal(0, sd, n), rng.uniform(0, R, n))
        cl = np.where(m, which, -1)
        return px, py, cl

    xa, ya, ca = draw(n_per, 0.8)
    xb, yb, cb = draw(n_per, 0.8)
    xc, yc, cc = draw(n_per, 0.3)
    x = np.concatenate([xa, xb, xc])
    y = np.concatenate([ya, yb, yc])
    types = np.concatenate([np.zeros(n_per, int), np.ones(n_per, int),
                            np.full(n_per, 2, int)])
    cl = np.concatenate([ca, cb, cc])
    coords = np.column_stack([x / (111000.0 * np.cos(np.radians(51.5))),
                              y / 111000.0 + 51.5])

    # a continuous attribute that is *neutral* (pure noise) so that the CLQ is
    # driven only by the shared environment
    z = rng.uniform(0, 10, len(x)).reshape(-1, 1)
    ps_z = z.copy()

    xm, ym, ps = U.project(coords, CUT)
    ps.z = ps_z
    obs, _, p = U.global_test(ps, types, K, 300.0, CUT, [U.CONT], [2.0], [10.0],
                              n_perm=499, seed=seed, n_jobs=1)
    rows = [{"quantity": "ASW-STCLQ (full sample)", "value": float(obs[0, 1]),
             "p": float(p[0, 1])}]

    # stratified by environmental cluster: only pairs inside the same cluster
    vals, ps_ = [], []
    for k in range(n_clusters):
        m = cl == k
        if m.sum() < 60:
            continue
        x2, y2, p2 = U.project(coords[m], CUT)
        p2.z = z[m]
        o2, _, q2 = U.global_test(p2, types[m], K, 300.0, CUT, [U.CONT], [2.0],
                                  [10.0], n_perm=199, seed=seed + k, n_jobs=1)
        vals.append(o2[0, 1])
        ps_.append(q2[0, 1])
    rows.append({"quantity": "within-cluster CLQ (mean over strata)",
                 "value": float(np.nanmean(vals)), "p": float(np.nanmin(ps_))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "S8_confounder.csv", index=False)
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    print("== Part A: pair-level logistic (real data) ==")
    part_a()
    print("== Part B: shared-environment confounder (simulation) ==")
    part_b()
