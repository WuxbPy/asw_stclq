#!/usr/bin/env python3
"""Identical-weight LCLQ comparison against sfdep (reviewer R2-2).

Exports the spatial weight matrix that asw_stclq itself uses (sparse cache: row i ->
neighbours j with Gaussian weight w_ij, 3b cutoff, self excluded) to an edge list, runs
`sfdep::local_colocation()` in R on exactly that neighbour/weight list, and compares the
point-level LCLQ values with asw_stclq's local routine on the same points and weights.

The two routines should agree pointwise given identical weights and the same
finite-sample convention for the marginal share `p_{B|A}`; set the `RSCRIPT`
environment variable if `Rscript` is not on the PATH.

Run:
    PYTHONPATH=src python scripts/sfdep_identical_weights.py --n 2000 --bandwidth 300 --nsim 99
Outputs under docs/sfdep_compare/ (edges, types, R outputs, summary JSON).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from asw_stclq import ASW_STCLQ

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'Avon_and_Somerset_Constabulary_asw_stclq_data.npz'
RSCRIPT = Path(os.environ.get('RSCRIPT', 'Rscript'))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--bandwidth', type=float, default=300.0)
    ap.add_argument('--nsim', type=int, default=9,
                    help='sfdep simulated-p replicates (LCLQ values do not depend on it)')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--outdir', type=Path, default=ROOT / 'docs' / 'sfdep_compare')
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    z = np.load(DATA)
    rng = np.random.default_rng(args.seed)
    idx = np.sort(rng.choice(len(z['coords']), args.n, replace=False))
    coords = np.ascontiguousarray(z['coords'][idx], dtype=np.float64)
    types = z['types'][idx].astype(np.int64)
    attrs = np.zeros((len(coords), 0), dtype=np.float64)

    model = ASW_STCLQ(attribute_specs=[], use_attribute_weights=False,
                      diagnostics=False, verbose=False, spatial_cutoff_factor=3.0)
    engine = model._build_fast_engine(coords, attrs, args.bandwidth)
    indptr, indices, w = engine.indptr, engine.indices, np.asarray(engine.ws_sp, dtype=float)
    assert not np.any(indices == np.repeat(np.arange(len(coords)), np.diff(indptr))), 'self-loops present'

    rows = np.repeat(np.arange(len(coords)), np.diff(indptr))
    edges = pd.DataFrame({'i': rows + 1, 'j': indices.astype(np.int64) + 1, 'w': w})
    edges.to_csv(args.outdir / 'edges.csv', index=False)
    pd.DataFrame({'id': np.arange(1, len(types) + 1), 'type': types}).to_csv(
        args.outdir / 'types.csv', index=False)

    res = model.single_period_local_asw_stclq(coords, types, attrs, args.bandwidth)
    lclq = np.asarray(res['mc_lclq'], dtype=float)            # (n, K, K)
    K = lclq.shape[1]
    for a in range(K):
        np.savetxt(args.outdir / f'asw_pair_{a + 1}.csv', lclq[:, a, :], delimiter=',')

    meta = {'n': len(coords), 'bandwidth_m': args.bandwidth, 'seed': args.seed,
            'kinds': [int(t) for t in types], 'n_edges': int(len(edges)),
            'nnz_per_point': float(len(edges) / len(coords)),
            'nsim': args.nsim}
    (args.outdir / 'meta.json').write_text(json.dumps(meta, indent=2))

    cmd = [str(RSCRIPT), str(ROOT / 'scripts' / 'sfdep_local_compare.R'),
           str(args.outdir / 'edges.csv'), str(args.outdir / 'types.csv'),
           str(args.outdir), str(args.nsim)]
    print('running:', ' '.join(cmd))
    subprocess.run(cmd, check=True)
    print(f'wrote {args.outdir}')


if __name__ == '__main__':
    main()
