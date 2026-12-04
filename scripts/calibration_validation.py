#!/usr/bin/env python3
"""Calibration & power validation of the shipped conditional permutation test.

Reproduces the controlled design of Wu et al. (2026), IJGI 15(12):544, Section 3.1.1:
  - 3 km x 3 km study area centred on (51.51 N, -0.09 E), planar metres -> lon/lat;
  - A=200, C=200 homogeneous Poisson; B = 120 background + clustered around
    conditional A points (z in [7,10]) within 150 m by Poisson(theta);
  - all attributes z ~ U(0,10); clustered B attributes z_B = clip(z_A + N(0,0.3^2),0,10);
  - spatial bandwidth b_s = 300 m; attribute bandwidth b_m in {0.3, 1.5};
  - null theta=0, alternative theta in {0.5,1,2}; R replications, B permutations.

Two schemes are measured with the SHIPPED implementation:
  * label  : permute='label'  (naive group-label permutation, within source type only)
  * attribute : permute='attribute' (calibrated full-point attribute-conditional)

Outputs a rejection-rate table with Wilson 95% CIs and a machine-readable settings
record, so that every number can be traced to a seed and a code version.

Usage:
    python scripts/calibration_validation.py --quick      # R=20, B=99  (smoke)
    python scripts/calibration_validation.py              # R=200, B=499 (paper setting)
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

from asw_stclq import (ASW_STCLQ, AttributeSpec, AttributeType,
                       conditional_localization_test)

# ---- study area: 3 km x 3 km in planar metres, centred on 51.51 N, -0.09 E ----
LAT0, LON0 = 51.51, -0.09
M_PER_DEG_LAT = 110540.0
M_PER_DEG_LON = 111320.0 * math.cos(math.radians(LAT0))
N_A, N_C, N_B_BG = 200, 200, 120
Z_LO, Z_HI = 7.0, 10.0
SPATIAL_BW = 300.0
CLUSTER_RADIUS = 150.0
EPS_SIGMA = 0.3


def make_dataset(theta: float, seed: int, b_m: float):
    """Build one IJGI-style dataset. Returns (coords, types, attributes)."""
    rng = np.random.default_rng(seed)

    # homogeneous background A, C and B
    n_bg = N_A + N_C + N_B_BG
    xy = rng.uniform(-1500.0, 1500.0, size=(n_bg, 2))
    z_bg = rng.uniform(0.0, 10.0, size=n_bg)
    types_bg = np.concatenate([np.ones(N_A, int), np.full(N_B_BG, 2), np.full(N_C, 3)])

    coords_m = [xy]
    zs = [z_bg]
    ts = [types_bg]

    # conditional B cluster around high-z A points (A are the first N_A background rows)
    a_hi = np.where(z_bg[:N_A] >= Z_LO)[0]
    if theta > 0 and a_hi.size:
        centres = xy[a_hi]
        k = rng.poisson(theta, size=a_hi.size)
        sel = np.repeat(np.arange(a_hi.size), k)
        n_extra = int(sel.size)
        if n_extra:
            offset = rng.normal(0.0, CLUSTER_RADIUS / 2.0, size=(n_extra, 2))
            extra_xy = centres[sel] + offset
            parent_z = z_bg[a_hi[sel]]
            extra_z = np.clip(parent_z + rng.normal(0.0, EPS_SIGMA, n_extra), 0.0, 10.0)
            coords_m.append(extra_xy)
            zs.append(extra_z)
            ts.append(np.full(n_extra, 2))

    coords_m = np.vstack(coords_m)
    zs = np.concatenate(zs)
    ts = np.concatenate(ts)
    # shuffle coordinates, types and attributes jointly so that type and attribute
    # are independent under the null and appended clusters are not systematically last
    perm = rng.permutation(len(ts))
    zs, ts, coords_m = zs[perm], ts[perm], coords_m[perm]

    lon = LON0 + coords_m[:, 0] / M_PER_DEG_LON
    lat = LAT0 + coords_m[:, 1] / M_PER_DEG_LAT
    coords = np.column_stack([lon, lat])
    return coords, ts, zs[:, None]


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def run(args):
    rng_global = np.random.default_rng(args.seed)
    specs = [AttributeSpec('z', AttributeType.CONTINUOUS, bandwidth=args.b_m[0])]
    model = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=True,
                      diagnostics=False, verbose=False)

    results = []
    t0 = time.time()
    thetas = [0.0] if args.null_only else [0.0, 0.5, 1.0, 2.0]

    for theta in thetas:
        for b_m in args.b_m:
            specs[0].bandwidth = b_m
            model = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=True,
                              diagnostics=False, verbose=False)
            for scheme in ('label', 'attribute'):
                rejects = 0
                n_valid = 0
                for r in range(args.replications):
                    seed = int(rng_global.integers(0, 2**31 - 1))
                    coords, types, attrs = make_dataset(theta, seed, b_m)
                    res = conditional_localization_test(
                        model=model, coords=coords, types=types, attributes=attrs,
                        bandwidth=SPATIAL_BW, src_type=1, tgt_type=2,
                        z_index=0, z_range=(Z_LO, Z_HI),
                        n_permutations=args.permutations, permute=scheme, seed=seed + 1)
                    p = res['p_value']
                    if not np.isfinite(p):
                        continue
                    n_valid += 1
                    if p <= args.alpha:
                        rejects += 1
                lo, hi = wilson(rejects, n_valid)
                rate = rejects / n_valid if n_valid else float('nan')
                row = dict(theta=theta, b_m=b_m, scheme=scheme,
                           replications=n_valid, rejections=rejects,
                           rate=rate, ci_low=lo, ci_high=hi)
                results.append(row)
                print(f"theta={theta:<4} b_m={b_m:<4} {scheme:<10} "
                      f"rejection={rate:.3f} [{lo:.3f}, {hi:.3f}]  "
                      f"({rejects}/{n_valid})", flush=True)

    settings = dict(
        script='scripts/calibration_validation.py',
        generated=time.strftime('%Y-%m-%dT%H:%M:%S'),
        python=sys.version.split()[0],
        platform=platform.platform(),
        numpy=np.__version__,
        seed=args.seed,
        replications=args.replications,
        permutations=args.permutations,
        alpha=args.alpha,
        b_m=args.b_m,
        b_s=SPATIAL_BW,
        cutoff_factor=3.0,
        theta_grid=thetas,
        spatial_pattern='3km x 3km uniform, A=200 C=200 B_bg=120',
        conditional_mechanism='z in [7,10], 150m radius, Poisson(theta), sigma_eps=0.3',
        schemes=['label (naive, within source type)', 'attribute (full-point)'],
        elapsed_sec=round(time.time() - t0, 1),
    )

    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / 'calibration_results.json', 'w') as f:
        json.dump(dict(settings=settings, results=results), f, indent=2)
    with open(outdir / 'calibration_results.md', 'w') as f:
        f.write('| theta | b_m | scheme | replications | rejections | rate | Wilson 95% CI |\n')
        f.write('|---:|---:|---|---:|---:|---:|---|\n')
        for r in results:
            f.write(f"| {r['theta']} | {r['b_m']} | {r['scheme']} | {r['replications']} "
                    f"| {r['rejections']} | {r['rate']:.3f} "
                    f"| [{r['ci_low']:.3f}, {r['ci_high']:.3f}] |\n")
        f.write('\n```json\n' + json.dumps(settings, indent=2) + '\n```\n')
    print(f"\nWrote {outdir}/calibration_results.{{json,md}} in {settings['elapsed_sec']}s")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='R=20, B=99 smoke run')
    ap.add_argument('--replications', type=int, default=200)
    ap.add_argument('--permutations', type=int, default=499)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--b-m', type=float, nargs='+', default=[0.3, 1.5])
    ap.add_argument('--null-only', action='store_true')
    ap.add_argument('--output', default='docs/calibration')
    a = ap.parse_args()
    if a.quick:
        a.replications, a.permutations = 20, 99
    run(a)
