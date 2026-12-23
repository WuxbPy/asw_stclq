#!/usr/bin/env python3
"""Chicago observed-attribute example with a larger permutation budget (review R2-4).

Runs the same comparison as examples/06_real_attributes_chicago.py (theft -> burglary
local contrast under the residential condition, attribute weighting OFF vs ON) but with
a configurable number of permutations, and writes mean_in / mean_out / n_in / n_out /
Delta / p for each setting so that the figure caption and the text can quote a p-value
that is not at the 1/(B+1) resolution limit.

Run:
    PYTHONPATH=src python scripts/chicago_permutations.py --perms 1999 --sample 20000 \
        --out docs/chicago_delta.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from asw_stclq import (ASW_STCLQ, AttributeSpec, AttributeType,
                       conditional_localization_test)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'chicago' / 'chicago_subset.csv'
BANDWIDTH = 500.0
SEED = 2026


def load(n_sample: int):
    df = pd.read_csv(DATA)
    if n_sample and len(df) > n_sample:
        df = df.iloc[np.random.default_rng(SEED).choice(len(df), n_sample, replace=False)].reset_index(drop=True)
    coords = df[['longitude', 'latitude']].to_numpy(float)
    types = df['type'].to_numpy(int)
    attrs = df[['hour', 'arrest', 'domestic']].to_numpy(float)
    loc_codes = pd.Categorical(df['location_type']).codes.astype(float)
    attrs = np.column_stack([attrs, loc_codes])
    return df, coords, types, attrs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument('--perms', type=int, default=1999)
    ap.add_argument('--sample', type=int, default=20_000)
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--out', type=Path, default=ROOT / 'docs' / 'chicago_delta.json')
    args = ap.parse_args()

    df, coords, types, attrs = load(args.sample)
    specs = [
        AttributeSpec('hour', AttributeType.CONTINUOUS, bandwidth=3.0),
        AttributeSpec('arrest', AttributeType.CATEGORICAL),
        AttributeSpec('domestic', AttributeType.CATEGORICAL),
        AttributeSpec('location_type', AttributeType.CATEGORICAL),
    ]
    src_type, tgt_type = 5, 8          # 06 theft -> 08B burglary
    z_index = 3                        # location_type
    resids = {v: k for k, v in enumerate(sorted(df['location_type'].unique()))}
    residence_code = float(resids.get('residence', 0))
    z_range = (residence_code - 0.1, residence_code + 0.1)

    record = {
        'dataset': 'Chicago crime, 2015-2022, fixed-seed 100k subset',
        'n_points': int(len(df)),
        'sample': f'{args.sample:,} interactive subset' if args.sample else 'full shipped 100k subset',
        'bandwidth_m': BANDWIDTH,
        'seed': args.seed,
        'n_permutations': args.perms,
        'condition': "location_type = 'residence'",
        'pair': 'theft -> burglary',
        'delta_definition': ('mean local theft->burglary CLQ of theft points inside the '
                             'condition minus the mean for theft points outside it'),
        'results': {},
    }
    results = {}
    for label, use_w in (('off', False), ('on', True)):
        model = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=use_w,
                          diagnostics=False, verbose=False)
        r = conditional_localization_test(
            model=model, coords=coords, types=types, attributes=attrs,
            bandwidth=BANDWIDTH, src_type=src_type, tgt_type=tgt_type,
            z_index=z_index, z_range=z_range,
            n_permutations=args.perms, permute='attribute', seed=args.seed)
        results[label] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                          for k, v in r.items()}
        print(f"weighting {label}: Delta={r['diff_obs']:+.4f} p={r['p_value']:.5f} "
              f"mean_in={r['mean_in']:.4f} mean_out={r['mean_out']:.4f} "
              f"n_in={r['n_in']} n_out={r['n_out']} perms={r['n_permutations']}")
    record['results'] = results
    args.out.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
