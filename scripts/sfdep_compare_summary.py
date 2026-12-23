#!/usr/bin/env python3
"""Summarise the identical-weight LCLQ comparison against sfdep (reviewer R2-2/R2-3).

Reads docs/sfdep_compare/{edges.csv, types.csv, asw_pair_*.csv, sfdep_same.csv,
sfdep_diff.csv} written by scripts/sfdep_identical_weights.py + sfdep_local_compare.R,
and reports, cell by cell:
  * the current asw_stclq LCLQ (p_B = N_B / N) against sfdep's value;
  * the LCLQ implied by the finite-N convention
        p_{B|A} = (N_B - 1[A = B]) / (N - 1)
    against sfdep's value using the same neighbour list and weights.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs' / 'sfdep_compare'


def main() -> None:
    types = pd.read_csv(OUT / 'types.csv')['type'].to_numpy(int)
    n = len(types)
    K = int(types.max())
    counts = np.bincount(types, minlength=K + 1)[1:]
    same = pd.read_csv(OUT / 'sfdep_same.csv').to_numpy(float)
    diff = pd.read_csv(OUT / 'sfdep_diff.csv').to_numpy(float)

    rows = []
    for a in range(1, K + 1):
        asw = np.loadtxt(OUT / f'asw_pair_{a}.csv', delimiter=',')
        mask = types == a
        for b in range(1, K + 1):
            ref = (same[mask, b - 1] if a == b else diff[mask, b - 1])
            old = asw[mask, b - 1]
            ok = np.isfinite(ref) & (ref > 0) & np.isfinite(old)
            if not ok.any():
                continue
            p_old = counts[b - 1] / n
            p_new = (counts[b - 1] - (1 if a == b else 0)) / (n - 1)
            prop = old[ok] * p_old
            new = prop / p_new
            rows.append({
                'A': a, 'B': b, 'n_points': int(ok.sum()),
                'N_B': int(counts[b - 1]),
                'max_abs_diff_old_vs_sfdep': float(np.max(np.abs(old[ok] - ref[ok]))),
                'max_rel_diff_old_vs_sfdep': float(np.max(np.abs(old[ok] / ref[ok] - 1))),
                'max_abs_diff_new_vs_sfdep': float(np.max(np.abs(new - ref[ok]))),
                'max_rel_diff_new_vs_sfdep': float(np.max(np.abs(new / ref[ok] - 1))),
                'mean_ref': float(np.mean(ref[ok])),
            })

    summary = {
        'n': n, 'K': K, 'counts': counts.tolist(),
        'max_abs_diff_old_vs_sfdep': max(r['max_abs_diff_old_vs_sfdep'] for r in rows),
        'max_rel_diff_old_vs_sfdep': max(r['max_rel_diff_old_vs_sfdep'] for r in rows),
        'max_abs_diff_new_vs_sfdep': max(r['max_abs_diff_new_vs_sfdep'] for r in rows),
        'max_rel_diff_new_vs_sfdep': max(r['max_rel_diff_new_vs_sfdep'] for r in rows),
        'cells': rows,
    }
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('N =', n, 'counts =', counts.tolist())
    print('current (p_B = N_B/N)   vs sfdep: max abs %.3e, max rel %.3e'
          % (summary['max_abs_diff_old_vs_sfdep'], summary['max_rel_diff_old_vs_sfdep']))
    print('finite-N convention     vs sfdep: max abs %.3e, max rel %.3e'
          % (summary['max_abs_diff_new_vs_sfdep'], summary['max_rel_diff_new_vs_sfdep']))
    for r in rows:
        print(f"A={r['A']} B={r['B']} n={r['n_points']:4d}  old_rel={r['max_rel_diff_old_vs_sfdep']:.2e}"
              f"  new_rel={r['max_rel_diff_new_vs_sfdep']:.2e}")


if __name__ == '__main__':
    main()
