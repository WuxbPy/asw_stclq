#!/usr/bin/env python3
"""Example 6: an end-to-end run with OBSERVED attributes (reviewer R1-6/R2-2).

Uses `data/chicago/chicago_subset.csv`, a 100,000-record fixed-seed subset of
the public Chicago crime data derived by `scripts/make_chicago_subset.py`.
Unlike Examples A and B in the manuscript, all four attributes here are
observed fields, not constructed ones:

  * location_type (7 merged classes of Location Description);
  * hour (0-23);
  * arrest (binary);
  * domestic (binary).

The demonstration is a controlled comparison of the SAME data at the SAME
bandwidth, with attribute weighting OFF and ON, for the theft -> burglary pair
under the residential condition. Preprocessing, bandwidths and permutation
settings are printed at the head of the run so the example is self-documenting.

Run:
    PYTHONPATH=src python examples/06_real_attributes_chicago.py
    PYTHONPATH=src python examples/06_real_attributes_chicago.py --perms 1999
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from asw_stclq import (ASW_STCLQ, AttributeSpec, AttributeType,
                       conditional_localization_test)

DATA = Path(__file__).resolve().parents[1] / 'data' / 'chicago' / 'chicago_subset.csv'
BANDWIDTH = 500.0                 # metres; main bandwidth in [1] §3.2
N_PERMUTATIONS = 1999             # matches the manuscript; override with --perms
N_SAMPLE = 20_000                 # interactive subset of the 100k shipped file
SEED = 2026


def load():
    df = pd.read_csv(DATA)
    if N_SAMPLE and len(df) > N_SAMPLE:
        df = df.iloc[np.random.default_rng(SEED).choice(len(df), N_SAMPLE, replace=False)]
    coords = df[['longitude', 'latitude']].to_numpy(float)
    types = df['type'].to_numpy(int)
    attrs = df[['hour', 'arrest', 'domestic']].to_numpy(float)
    # location_type is categorical; encode it as an integer column
    loc_codes = pd.Categorical(df['location_type']).codes.astype(float)
    attrs = np.column_stack([attrs, loc_codes])
    return df, coords, types, attrs


def main():
    global N_PERMUTATIONS
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--perms', type=int, default=N_PERMUTATIONS,
                    help='attribute-conditional permutations (default 1999, the manuscript value)')
    args = ap.parse_args()
    N_PERMUTATIONS = args.perms

    df, coords, types, attrs = load()
    specs = [
        AttributeSpec('hour', AttributeType.CONTINUOUS, bandwidth=3.0),
        AttributeSpec('arrest', AttributeType.CATEGORICAL),
        AttributeSpec('domestic', AttributeType.CATEGORICAL),
        AttributeSpec('location_type', AttributeType.CATEGORICAL),
    ]
    print(f"Chicago observed-attribute example: n={len(df):,} (interactive subset), bandwidth={BANDWIDTH:.0f} m")
    print("preprocessing: years 2015-2022, nine FBI classes, non-null coordinates/location;")
    print("attributes: hour (Gaussian b=3), arrest/domestic/location_type (indicator)")
    print(f"permutations={N_PERMUTATIONS}, seed={SEED}")
    print("Δ = mean local theft→burglary quotient over theft points with "
          "location_type=residence minus the mean over the other theft points; "
          "one-sided upper-tail attribute-conditional test p=(1+#{Δ_perm≥Δ_obs})/(B+1)\n")

    # FBI codes sorted lexicographically -> '06' (theft) = 5, '08B' (burglary) = 8
    src_type, tgt_type = 5, 8
    z_index = 3  # location_type column
    resids = {v: k for k, v in enumerate(sorted(df['location_type'].unique()))}
    residence_code = float(resids.get('residence', 0))
    z_range = (residence_code - 0.1, residence_code + 0.1)

    for label, use_w in (('attribute weighting OFF', False), ('attribute weighting ON', True)):
        model = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=use_w,
                          diagnostics=False, verbose=False)
        r = conditional_localization_test(
            model=model, coords=coords, types=types, attributes=attrs,
            bandwidth=BANDWIDTH, src_type=src_type, tgt_type=tgt_type,
            z_index=z_index, z_range=z_range,
            n_permutations=N_PERMUTATIONS, permute='attribute', seed=SEED)
        print(f"{label:<26} Δ={r['diff_obs']:+.4f}  p={r['p_value']:.3f}  "
              f"n_in={r['n_in']:,}  n_out={r['n_out']:,}")

    print("\nInterpretation: with attribute weighting the conditional contrast uses "
          "attribute-similar neighbourhoods; with it off, the same conditioning "
          "interval is applied to an unweighted neighbourhood. See Fig. 4 and "
          "[1] §3.2 for the full 826,073-record result and the temporal/spatial split.")


if __name__ == '__main__':
    main()
