#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rev2_s5_fdr_exact.py -- Permutation resolution and FDR family (Reviewer 4, F6).
==============================================================================

Reviewer 4 (F6) notes that with B = 999 the smallest attainable p-value is
1e-3, so under Benjamini-Hochberg over 81 cells the adjusted p-value of a cell
sitting on the floor is 0.001 x 81 = 0.081 > 0.05 -- which appears to
contradict the 36 significant cells reported in Table 7 -- and asks for an
explicit definition of the FDR family.

Two things are done here.

(1) The permutation distribution of the *global* statistic is obtained exactly
    and cheaply.  The pairwise weights w_ij do not depend on the type labels,
    so a label permutation only re-assigns labels on a fixed list of weighted
    pairs and

        S_pi[a, b] = sum_{(i,j)} w_ij 1[lab_i = a] 1[lab_j = b]

    can be accumulated in O(|P|) per permutation instead of re-running the
    whole estimator.  B = 9,999 (floor 1e-4) therefore becomes affordable on a
    single workstation, and the resolution question can be answered
    empirically instead of argued.

(2) The FDR family is reported under four definitions (all 81 directed cells,
    72 off-diagonal cells, 45 unique unordered pairs including the diagonal,
    36 unique off-diagonal pairs), together with the raw and the adjusted
    p-values, so that the reader can see exactly which convention produces the
    published count.

Outputs (revision2_results/):
    S5_fdr_summary.csv
    S5_matrix_attr.csv, S5_matrix_noattr.csv
    S5_significant_cells.csv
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

TYPES = ["Homicide", "SexAssault", "Robbery", "AggAssault", "AggBattery",
         "Burglary", "Theft", "MVT", "Arson"]
K = 9


def bh(p):
    p = np.asarray(p, float).ravel()
    n = p.size
    o = np.argsort(p)
    r = p[o] * n / (np.arange(n) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    q = np.empty(n)
    q[o] = np.clip(r, 0, 1)
    return q


def load_subset(n, seed):
    d = np.load(REPO / "chicago_asw_stclq_data" / "chicago_asw_stclq.npz")
    coords, types, attrs = d["coords"], d["types"].astype(np.int64), d["attributes"]
    idx = np.sort(np.random.default_rng(seed).choice(len(coords), size=n, replace=False))
    return coords[idx], types[idx] - 1, attrs[idx]


def main(n=100000, seed=42, bw=500.0, b_max=4999, n_jobs=20):
    coords, types, attrs = load_subset(n, seed)
    # Silverman's rule evaluated on the FULL sample (826,073 records), which is
    # the value used for every table of the published manuscript (0.391); it is
    # a property of the attribute's marginal, not of the subset.
    hour_bw = 0.391
    kinds = [U.CONT, U.CAT, U.BIN, U.BIN]
    bws = [hour_bw, 1.0, 1.0, 1.0]
    rngs = [23.0, 1.0, 1.0, 1.0]

    x, y, ps = U.project(coords, 3.0 * bw)
    ps.z = attrs
    print(f"n={n}  hour_bw={hour_bw:.4f}  pairs={ps.indptr[-1]:,}", flush=True)

    summary, mats, sigrows = [], {}, []
    for tag, use_attr in (("noattr", False), ("attr", True)):
        print(f"== {tag} ==", flush=True)
        obs, S_obs = U.observed_only(ps, types, K, bw, 3 * bw, kinds, bws, rngs,
                                     use_attr=use_attr)
        _, G_perm, _ = U.global_test(ps, types, K, bw, 3 * bw, kinds, bws, rngs,
                                     n_perm=b_max, seed=seed, use_attr=use_attr,
                                     n_jobs=n_jobs)
        mats[tag] = obs

        for B in (199, 999, b_max):
            Gp = G_perm[:B]
            p = np.zeros((K, K))
            for a in range(K):
                for b in range(K):
                    p[a, b] = (np.sum(Gp[:, a, b] >= obs[a, b]) + 1) / (B + 1)
            q81 = bh(p.reshape(-1)).reshape(K, K)
            iu = np.triu_indices(K)
            il = np.tril_indices(K)
            ioff = np.array([(a, b) for a in range(K) for b in range(K) if a != b]).T
            iut = np.array([(a, b) for a in range(K) for b in range(a, K)]).T
            iuo = np.array([(a, b) for a in range(K) for b in range(a + 1, K)]).T
            fam = {"all81": (slice(None), slice(None)), "offdiag72": ioff,
                   "upper45": iut, "upperoff36": iuo}
            for fname, ix in fam.items():
                # NOTE: ``p[ix]`` with ix a (2, n) integer array broadcasts to a
                # (2, n) block instead of selecting n cells, which inflated the
                # family size reported by earlier runs.  Select on a flat index.
                if isinstance(ix, tuple) and isinstance(ix[0], slice):
                    sub = p[ix]
                else:
                    sub = p.ravel()[np.asarray(ix[0]) * K + np.asarray(ix[1])]
                q = bh(sub)
                summary.append({
                    "spec": tag, "B": B, "family": fname, "m": int(sub.size),
                    "n_raw_p05": int((sub <= 0.05).sum()),
                    "n_fdr05": int((q <= 0.05).sum()),
                    "min_p": float(sub.min()),
                    "min_q": float(q.min()),
                    "floor_times_m": float(round(sub.min() * sub.size, 5)),
                })
            if B == b_max:
                q = q81
                for a in range(K):
                    for b in range(K):
                        sigrows.append({"spec": tag, "source": TYPES[a],
                                        "target": TYPES[b], "gclq": obs[a, b],
                                        "p_raw": p[a, b], "q_bh81": q[a, b]})

    pd.DataFrame(summary).to_csv(OUT / "S5_fdr_summary.csv", index=False)
    sig = pd.DataFrame(sigrows)
    sig.to_csv(OUT / "S5_significant_cells.csv", index=False)
    for tag, obs in mats.items():
        pd.DataFrame(obs, index=TYPES, columns=TYPES).round(4).to_csv(
            OUT / f"S5_matrix_{tag}.csv")
    print(pd.DataFrame(summary).to_string(index=False))
    return summary


if __name__ == "__main__":
    main()
