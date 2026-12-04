#!/usr/bin/env python3
"""Build a small, fixed-seed Chicago crime subset from the public CSV (R1-6/R2-2).

Source: Chicago Data Portal, Crimes — 2001 to Present, local snapshot
`Crimes_-_2001_to_2023.csv`. The derivation follows the real-data protocol of
Wu et al. (2026), IJGI 15(12):544, Section 3.2:

  * years 2015-2022 inclusive;
  * nine FBI-code classes;
  * drop rows without coordinates or Location Description;
  * observed attributes: location_type (7 merged classes), hour (0-23),
    arrest (binary), domestic (binary);
  * fixed-seed subsample of N rows for the shipped example.

Writes a compact CSV plus a JSON record of the derivation (counts, seed,
source file size/mtime). Run with:
    python scripts/make_chicago_subset.py --source /path/to/Crimes_-_2001_to_2023.csv
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

FBI_CLASSES = ['03', '04A', '04B', '05', '06', '07', '08A', '08B', '11']
# seven merged location types, following the companion paper's coding
LOCATION_GROUPS = {
    'residence': ['RESIDENCE', 'APARTMENT'],
    'street': ['STREET', 'SIDEWALK'],
    'commercial': ['SMALL RETAIL STORE', 'RESTAURANT', 'DEPARTMENT STORE',
                   'GROCERY FOOD STORE', 'COMMERCIAL / BUSINESS OFFICE'],
    'parking': ['PARKING LOT/GARAGE(NON.RESID.)',
                'PARKING LOT / GARAGE (NON RESIDENTIAL)'],
    'alley': ['ALLEY'],
    'other_residential': ['RESIDENTIAL YARD (FRONT/BACK)', 'RESIDENCE PORCH/HALLWAY',
                          'RESIDENCE-GARAGE'],
    'other': [],
}
TYPE2GROUP = {v: k for k, vals in LOCATION_GROUPS.items() for v in vals}


def run(args):
    t0 = time.time()
    cols = ['Date', 'Primary Type', 'FBI Code', 'Location Description',
            'Arrest', 'Domestic', 'Latitude', 'Longitude']
    reader = pd.read_csv(args.source, usecols=cols, chunksize=250_000, low_memory=False)
    kept = []
    scanned = 0
    for chunk in reader:
        scanned += len(chunk)
        chunk = chunk[chunk['FBI Code'].isin(FBI_CLASSES)]
        chunk = chunk[chunk['Latitude'].notna() & chunk['Longitude'].notna()]
        chunk = chunk[chunk['Location Description'].notna()]
        # parse date once; keep 2015-2022
        dt = pd.to_datetime(chunk['Date'], format='%m/%d/%Y %I:%M:%S %p', errors='coerce')
        chunk = chunk[dt.dt.year.between(2015, 2022)]
        if len(chunk) == 0:
            continue
        dt = dt.loc[chunk.index]
        loc = chunk['Location Description'].str.strip().str.upper().map(TYPE2GROUP).fillna('other')
        out = pd.DataFrame({
            'longitude': chunk['Longitude'].to_numpy(),
            'latitude': chunk['Latitude'].to_numpy(),
            'type': pd.Categorical(chunk['FBI Code'], categories=FBI_CLASSES).codes + 1,
            'primary_type': chunk['Primary Type'].to_numpy(),
            'location_type': loc.to_numpy(),
            'hour': dt.dt.hour.to_numpy(),
            'arrest': chunk['Arrest'].astype(str).str.lower().eq('true').astype(int).to_numpy(),
            'domestic': chunk['Domestic'].astype(str).str.lower().eq('true').astype(int).to_numpy(),
        })
        kept.append(out)
    df = pd.concat(kept, ignore_index=True)
    n_all = len(df)

    if args.n and n_all > args.n:
        idx = np.random.default_rng(args.seed).choice(n_all, args.n, replace=False)
        df = df.iloc[np.sort(idx)].reset_index(drop=True)

    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / 'chicago_subset.csv', index=False)
    record = dict(
        source=os.path.abspath(args.source),
        source_bytes=os.path.getsize(args.source),
        source_mtime=time.strftime('%Y-%m-%d', time.gmtime(os.path.getmtime(args.source))),
        script='scripts/make_chicago_subset.py',
        generated=time.strftime('%Y-%m-%dT%H:%M:%S'),
        filter='years 2015-2022; nine FBI codes; non-null coordinates and location description',
        attribute_coding='location_type: 7 merged classes; hour: 0-23; arrest/domestic: binary',
        rows_scanned=scanned,
        rows_after_filter=n_all,
        rows_exported=len(df),
        subsample_seed=args.seed if args.n and n_all > args.n else None,
        elapsed_sec=round(time.time() - t0, 1),
    )
    with open(outdir / 'chicago_subset_provenance.json', 'w') as f:
        json.dump(record, f, indent=2)
    print(f"scanned={scanned:,} kept={n_all:,} exported={len(df):,} in {record['elapsed_sec']}s")
    print(df.head(3).to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True)
    ap.add_argument('--n', type=int, default=100_000)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--output', default='data/chicago')
    a = ap.parse_args()
    run(a)
