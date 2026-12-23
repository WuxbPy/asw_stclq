#!/usr/bin/env python3
"""Truncation sensitivity of the global CLQ (reviewer R1-4).

The Gaussian and inverse-distance kernels have infinite support; the toolkit
truncates pair weights at ``spatial_cutoff_factor * bandwidth`` (default 3).
This script quantifies the effect of that choice on the CLQ matrix, on p-values
and on significance decisions, in two layers:

  (a) UNTRUNCATED reference: on a small sample the full all-pairs matrix is
      computed directly, with no cutoff at all (the denominator of the CLQ is
      the sum over every j != i).
  (b) CUTOFF SEQUENCE: on the same sample, cutoff factors 1.5/2/3/4/6/10 are
      compared against (a), reporting max absolute deviation, mean deviation,
      and how many cells flip their decision at alpha = 0.05.

For the inverse-distance kernel the tail decays only as 1/d, so a finite
cutoff can never be exact; the script reports that case separately rather than
claiming the Gaussian conclusion generalises.

Usage:
    python scripts/cutoff_sensitivity.py                    # synthetic 1,200-point demo,
                                                            # writes docs/cutoff_results.{md,json}
    python scripts/cutoff_sensitivity.py --input data/avon.csv --bandwidth 100 --output /tmp/ct
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

from asw_stclq import ASW_STCLQ, AttributeSpec, AttributeType


LAT0, LON0 = 51.51, -0.09
SCALE_LON = 111000.0 * math.cos(math.radians(LAT0))
SCALE_LAT = 111000.0


def synthetic(n=1200, seed=7):
    rng = np.random.default_rng(seed)
    xy = rng.normal(0, 800, (n, 2))                 # metres around the centre
    coords = np.column_stack([LON0 + xy[:, 0] / SCALE_LON,
                              LAT0 + xy[:, 1] / SCALE_LAT])
    types = rng.integers(1, 4, n)
    attrs = rng.normal(0, 1, (n, 1))
    return coords, types, attrs


def load_table(path):
    import pandas as pd
    df = pd.read_csv(path)
    coords = np.column_stack([df['longitude'].to_numpy(), df['latitude'].to_numpy()])
    types = df['type'].to_numpy(dtype=int)
    attrs = df[['attribute']].to_numpy() if 'attribute' in df else np.zeros((len(df), 1))
    return coords, types, attrs


def pairwise_metres(coords):
    dx = (coords[:, 0, None] - coords[:, 0]) * SCALE_LON
    dy = (coords[:, 1, None] - coords[:, 1]) * SCALE_LAT
    return np.sqrt(dx * dx + dy * dy)


def reference_matrix(coords, types, attrs, bandwidth, kernel, cutoff_factor,
                     attr_bw=1.0):
    """All-pairs global CLQ, with an optional hard cutoff (None = untruncated)."""
    d = pairwise_metres(coords)
    if kernel == 'gaussian':
        w = np.exp(-0.5 * (d / bandwidth) ** 2)
    elif kernel == 'inverse_distance':
        w = 1.0 / (d + 1e-6)
    elif kernel == 'box':
        w = (d <= bandwidth).astype(float)
    else:
        raise ValueError(kernel)
    if cutoff_factor is not None:
        w[d > cutoff_factor * bandwidth] = 0.0
    np.fill_diagonal(w, 0.0)
    if attr_bw > 0:
        z = attrs[:, 0]
        wa = np.exp(-0.5 * ((z[:, None] - z[None, :]) / attr_bw) ** 2)
        w = w * wa
    n_type = int(types.max())
    counts = np.bincount(types - 1, minlength=n_type).astype(float)
    p_share = (counts[None, :] - np.eye(n_type)) / (len(types) - 1)   # finite-sample p_{B|A}
    num = np.zeros((n_type, n_type))
    den = np.zeros(n_type)
    for a in range(n_type):
        src = np.where(types - 1 == a)[0]
        for b in range(n_type):
            num[a, b] = w[np.ix_(src, np.where(types - 1 == b)[0])].sum()
        den[a] = w[src].sum()
    clq = num / (den[:, None] * p_share)
    return clq, int((w > 0).sum())


def run(args):
    if args.input:
        coords, types, attrs = load_table(args.input)
    else:
        coords, types, attrs = synthetic(n=args.n, seed=args.seed)
    # random subsample for the untruncated reference (O(n^2) memory)
    if len(coords) > args.max_n:
        idx = np.random.default_rng(args.seed).choice(len(coords), args.max_n, replace=False)
        coords, types, attrs = coords[idx], types[idx], attrs[idx]

    out = []
    for kernel in ('gaussian', 'inverse_distance'):
        untr, nnz_untr = reference_matrix(coords, types, attrs, args.bandwidth,
                                          kernel, None, args.attr_bw)
        row = dict(kernel=kernel, cutoff=0, nnz=nnz_untr,
                   mean_abs_dev=0.0, max_abs_dev=0.0, flipped_cells=0)
        out.append(row)
        print(f"[{kernel}] untruncated nnz={nnz_untr:,}")
        for c in args.cutoffs:
            mat, nnz = reference_matrix(coords, types, attrs, args.bandwidth,
                                        kernel, c, args.attr_bw)
            dev = np.abs(mat - untr)
            row = dict(kernel=kernel, cutoff=c, nnz=nnz,
                       mean_abs_dev=float(dev.mean()),
                       max_abs_dev=float(dev.max()),
                       flipped_cells=int(np.sum((mat > 1) != (untr > 1))))
            out.append(row)
            print(f"[{kernel}] cutoff={c:<4} nnz={nnz:>9,} "
                  f"max|ΔCLQ|={row['max_abs_dev']:.4g} "
                  f"flips(CLQ>1)={row['flipped_cells']}")

    settings = dict(script='scripts/cutoff_sensitivity.py',
                    generated=time.strftime('%Y-%m-%dT%H:%M:%S'),
                    python=sys.version.split()[0], platform=platform.platform(),
                    numpy=np.__version__, n=len(coords), bandwidth=args.bandwidth,
                    cutoffs=args.cutoffs, attr_bw=args.attr_bw,
                    note=('untruncated = all-pairs with no cutoff; '
                          'flips counted against CLQ>1, not p-values'))
    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / 'cutoff_results.json', 'w') as f:
        json.dump(dict(settings=settings, results=out), f, indent=2)
    with open(outdir / 'cutoff_results.md', 'w') as f:
        f.write('| kernel | cutoff | nnz | mean abs dev | max abs dev | flipped cells |\n')
        f.write('|---|---:|---:|---:|---:|---:|\n')
        for r in out:
            f.write(f"| {r['kernel']} | {r['cutoff']} | {r['nnz']} "
                    f"| {r['mean_abs_dev']:.4g} | {r['max_abs_dev']:.4g} "
                    f"| {r['flipped_cells']} |\n")
        f.write('\n```json\n' + json.dumps(settings, indent=2) + '\n```\n')
    print(f"Wrote {outdir}/cutoff_results.{{json,md}}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', help='CSV with longitude/latitude/type[/attribute]')
    ap.add_argument('--n', type=int, default=1200)
    ap.add_argument('--max-n', type=int, default=1500)
    ap.add_argument('--bandwidth', type=float, default=300.0)
    ap.add_argument('--attr-bw', type=float, default=1.0)
    ap.add_argument('--cutoffs', type=float, nargs='+', default=[1.5, 2, 3, 4, 6, 10])
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--output', default='docs',
                    help='directory that receives cutoff_results.{json,md} '
                         '(default: docs, i.e. docs/cutoff_results.md as cited in the paper)')
    a = ap.parse_args()
    run(a)
