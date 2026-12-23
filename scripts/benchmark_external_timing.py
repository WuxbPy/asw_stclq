#!/usr/bin/env python3
"""Matched-configuration timing of asw_stclq for the Table 4 cross-implementation row.

This mirrors ``pySTCLQ/benchmark_for_softwarex.py``: same shipped Avon and Somerset
file (139,001 points), same bandwidth (100 m), same Gaussian kernel with a 3b cutoff,
same number of label permutations (199), same worker count passed explicitly, and the
same convention that the reported total includes the neighbour-cache construction
because the permutation driver rebuilds it internally. The pySTCLQ p-value convention
is not used or compared here; only wall-clock time of the permutation test is recorded.

Run (OMP_NUM_THREADS=1 is required on this host to avoid the post-fork OpenMP deadlock;
each worker calls the serial kernel, so no row-level threading is involved):

    OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/benchmark_external_timing.py --jobs 20
    OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/benchmark_external_timing.py --jobs 1

Output: a JSON record next to this script (docs/external_timing.json by default).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from asw_stclq import ASW_STCLQ, AttributeSpec, AttributeType

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'Avon_and_Somerset_Constabulary_asw_stclq_data.npz'


def run(bandwidth: float, n_perm: int, n_jobs: int, seed: int) -> dict:
    z = np.load(DATA)
    coords = z['coords']
    types = z['types'].astype(np.int64)
    attrs = z['attributes']
    specs = [
        AttributeSpec('severity', AttributeType.CONTINUOUS, bandwidth=0.17),
        AttributeSpec('time_of_day', AttributeType.CATEGORICAL),
        AttributeSpec('area_type', AttributeType.CATEGORICAL),
    ]
    model = ASW_STCLQ(attribute_specs=specs, spatial_kernel='gaussian',
                      spatial_cutoff_factor=3.0, use_attribute_weights=False,
                      diagnostics=False, verbose=False, n_jobs=n_jobs)

    t0 = time.perf_counter()
    model.single_period_global_asw_stclq(coords, types, attrs, bandwidth)
    t_global = time.perf_counter() - t0

    t0 = time.perf_counter()
    model.monte_carlo_test_global(coords, types, attrs, bandwidth,
                                  n_permutations=n_perm, seed=seed,
                                  backend='fast', n_jobs=n_jobs)
    t_perm = time.perf_counter() - t0

    return {
        'implementation': 'asw_stclq (local working copy)',
        'dataset': 'Avon and Somerset (shipped with asw_stclq)',
        'n_points': int(len(coords)),
        'bandwidth_m': bandwidth,
        'kernel': 'gaussian (cutoff 3b)',
        'permutations': n_perm,
        'n_jobs': n_jobs,
        'seed': seed,
        't_global_with_cache_s': round(t_global, 3),
        't_perm_total_s': round(t_perm, 3),
        't_perm_per_s': round(t_perm / n_perm, 4),
        'note': ('monte_carlo_test_global rebuilds the neighbour cache internally, '
                 'so t_perm_total includes cache construction, matching the convention '
                 'used for the pySTCLQ row; label permutation only, attribute weights off.'),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument('--bandwidth', type=float, default=100.0)
    ap.add_argument('--permutations', type=int, default=199)
    ap.add_argument('--jobs', type=int, default=20)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', type=Path, default=ROOT / 'docs' / 'external_timing.json')
    args = ap.parse_args()
    rec = run(args.bandwidth, args.permutations, args.jobs, args.seed)
    print(json.dumps(rec, indent=2))
    if args.out.exists():
        store = json.loads(args.out.read_text())
        if not isinstance(store, list):
            store = [store]
    else:
        store = []
    store = [r for r in store if r.get('n_jobs') != rec['n_jobs']] + [rec]
    args.out.write_text(json.dumps(store, indent=2))
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
