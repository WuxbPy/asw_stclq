#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rev2_s6_compression.py -- Continuous compression diagnostic (Reviewer 4, F7).
=============================================================================

Reviewer 4 (F7) accepts the rho <= 0.01 rule as an empirical heuristic but asks
that this be stated explicitly, that density dependence be flagged, and that a
continuous diagnostic -- "the compression ratio relative to the rho -> 0 limit"
-- be reported alongside the binary criterion.

This script recomputes the bandwidth spectrum on the 10,000-record Chicago
subset, with a denser bandwidth grid than Table 10, and reports for every
bandwidth:

    kbar, rho
    sd, mean, p05, p95 of the off-diagonal quotients
    atten   = 1 - sd(rho) / sd(rho_min)          (observed attenuation)
    mix     = 1 - (1 - rho)                       (mixture-approximation prediction)
    kappa   = sd(rho) / ((1 - rho) * sd(rho_min)) (excess compression factor)

and solves for the bandwidth at which the observed attenuation reaches 1%, 5%
and 10%, so that the position of the conventional 1% rule can be read off the
curve instead of being asserted.

Outputs: revision2_results/S6_compression.csv, S6_compression_thresholds.csv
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

BWS = [100, 150, 200, 300, 400, 500, 600, 700, 800, 1000, 1200, 1500,
       2000, 3000, 4000, 6000, 8000]
K = 9


def main(n=10000, seed=55):
    d = np.load(REPO / "chicago_asw_stclq_data" / "chicago_asw_stclq.npz")
    coords, types, attrs = d["coords"], d["types"].astype(np.int64) - 1, d["attributes"]
    idx = np.sort(np.random.default_rng(seed).choice(len(coords), size=n, replace=False))
    coords, types, attrs = coords[idx], types[idx], attrs[idx]

    x, y, ps = U.project(coords, 3.0 * max(BWS))
    ps.z = attrs
    from scipy.spatial import cKDTree
    tree = cKDTree(np.column_stack([x, y]))
    rows = []
    for bw in BWS:
        kbar = tree.count_neighbors(tree, float(bw), cumulative=False) / n - 1.0
        rho = kbar / n
        obs, _ = U.observed_only(ps, types, K, float(bw), 3.0 * max(BWS),
                                 [U.CONT], [1.0], [23.0], use_attr=False)
        off = obs[~np.eye(K, dtype=bool)]
        rows.append({
            "bandwidth_m": bw, "kbar": kbar, "rho": rho,
            "sd": float(np.nanstd(off)), "mean": float(np.nanmean(off)),
            "p05": float(np.nanpercentile(off, 5)),
            "p95": float(np.nanpercentile(off, 95)),
            "max": float(np.nanmax(off)), "min": float(np.nanmin(off)),
            "theft_to_burglary": float(obs[6, 5]),
        })
        print(rows[-1], flush=True)

    df = pd.DataFrame(rows)
    # reference: the stable segment 300-800 m (the small-bandwidth levels below
    # 300 m are dominated by small-sample noise, kbar < 15)
    plateau = float(df.loc[df["bandwidth_m"].between(300, 800), "sd"].mean())
    df["sd_plateau"] = plateau
    df["atten"] = 1.0 - df["sd"] / plateau     # attenuation relative to the plateau
    df["mix"] = df["rho"]                      # 1 - (1 - rho) = rho
    df["kappa"] = df["sd"] / ((1.0 - df["rho"]) * plateau)
    df["iqr"] = (df["p95"] - df["p05"]).abs()
    df.to_csv(OUT / "S6_compression.csv", index=False)

    thr = []
    for t in (0.01, 0.05, 0.10):
        hit = df[df["atten"] >= t]
        thr.append({"attenuation": t,
                    "rho_first_exceeding": float(hit["rho"].iloc[0]) if len(hit) else np.nan,
                    "bandwidth_first_exceeding_m": int(hit["bandwidth_m"].iloc[0]) if len(hit) else -1})
    # linear fit of sd on rho over the small-rho range
    m = df["rho"] <= 0.05
    b, a = np.polyfit(df.loc[m, "rho"], df.loc[m, "sd"], 1)
    thr.append({"attenuation": "slope_of_sd_vs_rho", "rho_first_exceeding": b,
                "bandwidth_first_exceeding_m": a})
    pd.DataFrame(thr).to_csv(OUT / "S6_compression_thresholds.csv", index=False)
    print(df.round(4).to_string(index=False))
    print(pd.DataFrame(thr).to_string(index=False))


if __name__ == "__main__":
    main()
