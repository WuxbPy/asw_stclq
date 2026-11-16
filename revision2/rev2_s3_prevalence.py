#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rev2_s3_prevalence.py -- Condition prevalence sweep (Reviewer 4, F4).
=====================================================================

The claim "soft attribute weighting is not an approximate compromise relative to
a hard subset, but may be a better choice" was established with a condition
interval that contains ~30% of the source points.  When the condition is rarer
the oracle subset loses more of the sample; when it is commoner it loses less.
This script repeats the soft-vs-hard comparison at prevalence
pi = 0.10, 0.30, 0.50, 0.70, 0.90 (condition interval = top pi of the z range,
noise scale held at 0.3, b_m = 0.3).

Output: revision2_results/S3_prevalence.csv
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


def one(pi, theta, rep, n_perm, seed0):
    lo = 10.0 * (1.0 - pi)
    seed = seed0 + int(pi * 100) * 7919 + int(theta * 10) * 1000 + rep
    coords, types, attrs, meta = U.generate_conditional_data(
        theta=theta, seed=seed, z_cond=(lo, 10.0))
    types = types - 1
    z = attrs[:, 0]
    row = {"pi": pi, "theta": theta, "rep": rep,
           "n_total": meta["n_total"], "n_cond": meta["n_cond_a"]}

    x, y, ps = U.project(coords, CUT)
    ps.z = attrs
    _, _, p = U.global_test(ps, types, K, BW_S, CUT, [U.CONT], [0.3], [10.0],
                            n_perm=n_perm, seed=seed, n_jobs=1)
    row["rej_asw"] = int(p[SRC, TGT] <= 0.05)

    m = (z >= lo) & (z <= 10.0)
    row["n_oracle"] = int(m.sum())
    row["oracle_share"] = float(m.mean())
    if m.sum() > 40 and len(np.unique(types[m])) >= 3:
        x2, y2, ps2 = U.project(coords[m], CUT)
        ps2.z = attrs[m]
        _, _, p2 = U.global_test(ps2, types[m], K, BW_S, CUT, [U.CONT], [1.0],
                                 [10.0], n_perm=n_perm, seed=seed,
                                 use_attr=False, n_jobs=1)
        row["rej_oracle"] = int(p2[SRC, TGT] <= 0.05)
    else:
        row["rej_oracle"] = np.nan

    _, _, p3 = U.global_test(ps, types, K, BW_S, CUT, [U.CONT], [0.3], [10.0],
                             n_perm=n_perm, seed=seed, use_attr=False, n_jobs=1)
    row["rej_clq_full"] = int(p3[SRC, TGT] <= 0.05)
    return row


def main(n_rep=200, n_perm=199, n_jobs=20):
    pis = [0.10, 0.30, 0.50, 0.70, 0.90]
    thetas = [1.0, 2.0]
    rows = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(one)(pi, th, r, n_perm, 20261111)
        for pi in pis for th in thetas for r in range(n_rep))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "S3_prevalence_raw.csv", index=False)
    agg = df.groupby(["pi", "theta"])[
        ["rej_asw", "rej_oracle", "rej_clq_full"]].mean().reset_index()
    agg["oracle_share"] = df.groupby(["pi", "theta"])["oracle_share"].mean().values
    agg["asw_over_oracle"] = agg["rej_asw"] / agg["rej_oracle"]
    agg.to_csv(OUT / "S3_prevalence.csv", index=False)
    print(agg.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
