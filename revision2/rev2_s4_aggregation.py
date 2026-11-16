#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rev2_s4_aggregation.py -- Alternative attribute-aggregation schemes.
====================================================================

Reviewer 2 (point 2) asks for evidence on how alternative weighting schemes
affect the results, "particularly when combining continuous and categorical
attributes".  Eq. (3) of the manuscript aggregates the M single-attribute
kernels with an arithmetic mean, which implies equal importance and full
compensation; the manuscript notes the issue but does not quantify it.

Two attribute sets are simulated, both with M = 4 attributes of which three are
binary and one is continuous (the configuration of the Chicago case):

    single       only the continuous attribute z carries the condition
    conjunctive  the condition requires b1 = 1 AND z in [7, 10]

and four aggregation rules are compared:

    mean         arithmetic mean (Eq. 3, the manuscript default)
    geo          geometric mean (conjunctive semantics, multiplicative)
    min          minimum (hard, non-compensable conjunction)
    mean_reduced arithmetic mean over the *relevant* attributes only, i.e. the
                 analyst drops the attributes that are not part of the
                 hypothesised condition

Output: revision2_results/S4_aggregation.csv
"""

import os
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rev2_utils as U                 # noqa: E402

OUT = HERE.parent / "revision2_results"
OUT.mkdir(exist_ok=True)

SRC, TGT, K = 0, 1, 3
BW_S, CUT = 300.0, 900.0
N_A, N_C, N_B0 = 200, 200, 120
REGION, LAT = 3000.0, 51.5
MPDX = 111000.0 * np.cos(np.radians(LAT))
MPDY = 111000.0


def gen(scenario, theta, seed):
    rng = np.random.default_rng(seed)
    xa, ya = rng.uniform(0, REGION, N_A), rng.uniform(0, REGION, N_A)
    xb, yb = rng.uniform(0, REGION, N_B0), rng.uniform(0, REGION, N_B0)
    xc, yc = rng.uniform(0, REGION, N_C), rng.uniform(0, REGION, N_C)

    b1 = rng.integers(0, 2, N_A + N_B0 + N_C).astype(float)
    b2 = rng.integers(0, 2, N_A + N_B0 + N_C).astype(float)
    b3 = rng.integers(0, 2, N_A + N_B0 + N_C).astype(float)
    z = rng.uniform(0, 10, N_A + N_B0 + N_C)

    b1a, b1b, b1c = b1[:N_A], b1[N_A:N_A + N_B0], b1[N_A + N_B0:]
    b2a, b2b, b2c = b2[:N_A], b2[N_A:N_A + N_B0], b2[N_A + N_B0:]
    b3a, b3b, b3c = b3[:N_A], b3[N_A:N_A + N_B0], b3[N_A + N_B0:]
    za, zb, zc = z[:N_A], z[N_A:N_A + N_B0], z[N_A + N_B0:]

    if scenario == "single":
        cond = za >= 7.0
    else:
        cond = (b1a == 1) & (za >= 7.0)

    ex, ey, ez, eb1, eb2, eb3 = [], [], [], [], [], []
    for k in np.where(cond)[0]:
        m = rng.poisson(theta)
        if m == 0:
            continue
        r = 150.0 * np.sqrt(rng.uniform(0, 1, m))
        t = rng.uniform(0, 2 * np.pi, m)
        ex.append(xa[k] + r * np.cos(t))
        ey.append(ya[k] + r * np.sin(t))
        ez.append(np.clip(za[k] + rng.normal(0, 0.3, m), 0, 10))
        eb1.append(np.full(m, b1a[k]))
        eb2.append(rng.integers(0, 2, m).astype(float))
        eb3.append(rng.integers(0, 2, m).astype(float))
    if ex:
        xb = np.concatenate([xb] + ex)
        yb = np.concatenate([yb] + ey)
        zb = np.concatenate([zb] + ez)
        b1b = np.concatenate([b1b] + eb1)
        b2b = np.concatenate([b2b] + eb2)
        b3b = np.concatenate([b3b] + eb3)

    x = np.concatenate([xa, xb, xc])
    y = np.concatenate([ya, yb, yc])
    types = np.concatenate([np.zeros(N_A, int), np.ones(len(xb), int),
                            np.full(N_C, 2, int)])
    attrs = np.column_stack([np.concatenate([b1a, b1b, b1c]),
                             np.concatenate([b2a, b2b, b2c]),
                             np.concatenate([b3a, b3b, b3c]),
                             np.concatenate([za, zb, zc])])
    coords = np.column_stack([x / MPDX, y / MPDY + LAT])
    return coords, types, attrs


SCHEMES = [
    ("mean_all", [0, 1, 2, 3], 0),
    ("geo_all", [0, 1, 2, 3], 2),
    ("min_all", [0, 1, 2, 3], 3),
    ("mean_reduced", None, 0),      # resolved by scenario
    ("geo_reduced", None, 2),
    ("min_reduced", None, 3),
]


def one(scenario, theta, rep, n_perm, seed0):
    seed = seed0 + (0 if scenario == "single" else 500000) + int(theta * 10) * 1000 + rep
    coords, types, attrs = gen(scenario, theta, seed)
    x, y, ps = U.project(coords, CUT)
    kinds_all = [U.CAT, U.CAT, U.CAT, U.CONT]
    row = {"scenario": scenario, "theta": theta, "rep": rep}

    cols_red = [3] if scenario == "single" else [0, 3]
    for name, cols, mode in SCHEMES:
        cols = cols if cols is not None else cols_red
        ps.z = attrs[:, cols]
        kinds = [kinds_all[c] for c in cols]
        bws = [0.3 if kinds_all[c] == U.CONT else 1.0 for c in cols]
        rngs = [10.0] * len(cols)
        _, _, p = U.global_test(ps, types, K, BW_S, CUT, kinds, bws, rngs,
                                n_perm=n_perm, seed=seed, agg_mode=mode, n_jobs=1)
        row[f"rej_{name}"] = int(p[SRC, TGT] <= 0.05)
        row[f"gclq_{name}"] = float(U.observed_only(ps, types, K, BW_S, CUT, kinds,
                                                    bws, rngs, agg_mode=mode)[0][SRC, TGT])
    return row


def main(n_rep=200, n_perm=199, n_jobs=20):
    rows = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(one)(sc, th, r, n_perm, 20261111)
        for sc in ["single", "conjunctive"] for th in [1.0, 2.0]
        for r in range(n_rep))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "S4_aggregation_raw.csv", index=False)
    rej = [c for c in df.columns if c.startswith("rej_")]
    gq = [c for c in df.columns if c.startswith("gclq_")]
    agg = df.groupby(["scenario", "theta"])[rej + gq].mean().reset_index()
    agg.to_csv(OUT / "S4_aggregation.csv", index=False)
    print(agg.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
