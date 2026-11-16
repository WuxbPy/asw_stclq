#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rev2_s5b_families.py -- the four Benjamini-Hochberg family definitions, computed
from the per-cell permutation p-values already stored by ``rev2_s5_fdr_exact.py``.
=============================================================================

Why a separate script: ``rev2_s5_fdr_exact.py`` built the narrower families with
``sub = p[ix]`` where ``ix`` is a (2, n) integer array.  NumPy broadcasts that to
an array of shape (2, n) rather than selecting n cells, so the reported family
sizes (and therefore the counts) were wrong for every family except ``all81``,
which used a slice.  Re-running the permutations is unnecessary: the cell-level
p-values at B = 4,999 are stored in ``S5_significant_cells.csv``, and a family
only re-groups them.  Here the selection is written as an explicit flat index,
which cannot broadcast.

Output: revision2_results/S5_families_b4999.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "revision2_results"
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


FAMILIES = {
    "all81":       [(a, b) for a in range(K) for b in range(K)],
    "offdiag72":   [(a, b) for a in range(K) for b in range(K) if a != b],
    "upper45":     [(a, b) for a in range(K) for b in range(a, K)],
    "upperoff36":  [(a, b) for a in range(K) for b in range(a + 1, K)],
}


def main():
    df = pd.read_csv(OUT / "S5_significant_cells.csv")
    rows = []
    for spec, g in df.groupby("spec"):
        g = g.reset_index(drop=True)
        p = g["p_raw"].to_numpy(float).reshape(K, K)
        for name, cells in FAMILIES.items():
            flat = np.array([a * K + b for a, b in cells])      # explicit flat index
            sub = p.ravel()[flat]
            assert sub.size == len(cells), (name, sub.size, len(cells))
            q = bh(sub)
            rows.append({
                "spec": spec, "B": 4999, "family": name, "m": int(sub.size),
                "n_raw_p05": int((sub <= 0.05).sum()),
                "n_fdr05": int((q <= 0.05).sum()),
                "min_p": float(sub.min()), "min_q": float(q.min()),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "S5_families_b4999.csv", index=False)
    print(out.to_string(index=False))
    # cross-check against the published Table 8/9 counts at B = 999
    print("\nreference (S5_fdr_summary.csv, family=all81, B=999):")
    ref = pd.read_csv(OUT / "S5_fdr_summary.csv")
    print(ref[ref.family == "all81"][["spec", "B", "m", "n_fdr05", "min_q"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
