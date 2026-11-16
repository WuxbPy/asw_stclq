#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rev2_s7_chicago_replication.py -- Replication of the conditional finding.
=========================================================================

Two jobs.

(1) Consistency fix of the calibrated test in the multi-attribute case.
    Eq. (9) of the manuscript permutes "the attribute z" on which the condition
    is defined.  The original ``chicago_case_study.py`` permuted only column 0
    (hour) for every condition, so for conditions defined on location_type /
    arrest / domestic the condition membership was in fact held fixed and only
    the hour component of the weight was re-drawn.  Here the permutation is
    applied to the conditioning attribute itself, which is what Eq. (9) states
    and what makes the null ("the conditioning attribute is independent of the
    spatial clustering structure") interpretable.

(2) Independent replication of the residential conditional finding, which the
    published manuscript reports at calibrated p = 0.01 but q = 0.06 after FDR
    (Reviewer 4, F5).  Three independent splits are used:
        random halves      two disjoint 25,000-record subsets
        temporal halves    2015-2018 vs 2019-2022
        spatial halves     north vs south of the median latitude

Outputs (revision2_results/):
    S7_table8_recomputed.csv
    S7_replication.csv
"""

import os
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import rev2_utils as U                 # noqa: E402

OUT = REPO / "revision2_results"
OUT.mkdir(exist_ok=True)

K = 9
SRC, TGT = 6, 5          # theft -> burglary (0-based)
BW, CUT = 500.0, 1500.0
KINDS = [U.CONT, U.CAT, U.BIN, U.BIN]
HOUR_BW = 0.391
BWS = [HOUR_BW, 1.0, 1.0, 1.0]
RANGES = [23.0, 1.0, 1.0, 1.0]

CONDITIONS = [
    ("street", 1, 1),
    ("residence", 1, 0),
    ("commercial", 1, 4),
    ("parking", 1, 2),
    ("arrested", 2, 1),
    ("domestic", 3, 1),
]


def bh(p):
    p = np.asarray(p, float)
    n = p.size
    o = np.argsort(p)
    r = p[o] * n / (np.arange(n) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    q = np.empty(n)
    q[o] = np.clip(r, 0, 1)
    return q


def load(n=50000, seed=49):
    d = np.load(REPO / "chicago_asw_stclq_data" / "chicago_asw_stclq.npz")
    coords, types = d["coords"], d["types"].astype(np.int64) - 1
    attrs, per = d["attributes"], d["time_periods"]
    idx = np.sort(np.random.default_rng(seed).choice(len(coords), size=n, replace=False))
    return coords[idx], types[idx], attrs[idx], per[idx]


def analyse(coords, types, attrs, conds, n_perm=99, seed=0, tag=""):
    x, y, ps = U.project(coords, CUT)
    ps.z = attrs.copy()
    src_mask = types == SRC
    z_src = attrs[src_mask]
    rows = []

    # observed local statistic once (weights from the observed attributes)
    loc = U.local_ab(ps, types, K, SRC, TGT, BW, CUT, KINDS, BWS, RANGES)

    for name, col, val in conds:
        ing = z_src[:, col] == val
        n_g = int(ing.sum())
        if n_g < 30 or (~ing).sum() < 30:
            rows.append(dict(tag=tag, condition=name, n_group=n_g))
            continue
        diff = float(loc[ing].mean() - loc[~ing].mean())

        # naive test: permute the group label within source points
        rng = np.random.default_rng(seed + 11)
        cnt = 0
        for _ in range(n_perm):
            g = rng.permutation(ing)
            cnt += (loc[g].mean() - loc[~g].mean()) >= diff
        p_naive = (cnt + 1) / (n_perm + 1)

        # calibrated test: permute the conditioning attribute over all points
        rng = np.random.default_rng(seed + 23)
        cnt_c, n_valid = 0, 0
        for _ in range(n_perm):
            ap = attrs.copy()
            ap[:, col] = rng.permutation(attrs[:, col])
            ps.z = ap
            lp = U.local_ab(ps, types, K, SRC, TGT, BW, CUT, KINDS, BWS, RANGES)
            ok = ap[src_mask][:, col] == val
            if ok.sum() < 30 or (~ok).sum() < 30:
                continue
            n_valid += 1
            cnt_c += (lp[ok].mean() - lp[~ok].mean()) >= diff
        p_cal = (cnt_c + 1) / (n_valid + 1) if n_valid else np.nan

        # oracle: standard CLQ on the hard subset
        sub = attrs[:, col] == val
        oracle_val = oracle_p = np.nan
        if sub.sum() >= 30:
            x2, y2, ps2 = U.project(coords[sub], CUT)
            ps2.z = attrs[sub]
            obs2, _, p2 = U.global_test(ps2, types[sub], K, BW, CUT, KINDS,
                                        BWS, RANGES, n_perm=199, seed=seed,
                                        use_attr=False, n_jobs=1)
            oracle_val, oracle_p = float(obs2[SRC, TGT]), float(p2[SRC, TGT])

        rows.append(dict(tag=tag, condition=name, n_group=n_g,
                         mean_group=float(loc[ing].mean()),
                         mean_rest=float(loc[~ing].mean()), diff=diff,
                         p_naive=p_naive, p_calibrated=p_cal, n_valid=n_valid,
                         oracle_clq=oracle_val, oracle_p=oracle_p,
                         n_subset=int(sub.sum())))
        print(f"  {tag:14s} {name:11s} n={n_g:6d} D={diff:+.3f} "
              f"p_naive={p_naive:.3f} p_cal={p_cal:.3f}", flush=True)

    df = pd.DataFrame(rows)
    if "p_calibrated" in df:
        df["q_calibrated"] = bh(df["p_calibrated"].fillna(1.0).values)
    return df


def main():
    coords, types, attrs, per = load()

    print("== (1) Table 8 recomputed on the 50,000-record subset ==", flush=True)
    t8 = analyse(coords, types, attrs, CONDITIONS, n_perm=99, seed=42, tag="full50k")
    t8.to_csv(OUT / "S7_table8_recomputed.csv", index=False)
    print(t8.round(3).to_string(index=False))

    print("== (2) independent replication of the residential condition ==", flush=True)
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(coords))
    halves = np.array_split(perm, 2)
    splits = []
    for k, h in enumerate(halves):
        splits.append((f"random_half_{k+1}",
                       coords[h], types[h], attrs[h]))
    med_lat = np.median(coords[:, 1])
    for name, m in (("north_half", coords[:, 1] >= med_lat),
                    ("south_half", coords[:, 1] < med_lat)):
        splits.append((name, coords[m], types[m], attrs[m]))
    for name, m in (("period_2015_2018", per <= 16), ("period_2019_2022", per >= 17)):
        splits.append((name, coords[m], types[m], attrs[m]))

    conds = [("residence", 1, 0), ("street", 1, 1)]
    out = [t8]
    for name, c, t, a in splits:
        out.append(analyse(c, t, a, conds, n_perm=99, seed=42, tag=name))
    df = pd.concat(out, ignore_index=True)
    df.to_csv(OUT / "S7_replication.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
