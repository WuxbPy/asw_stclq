"""
Scaling benchmark: permutation-test cost as a function of N
===========================================================

Collect data for Figure 3 of the paper. Design points:

* **Fixed neighbourhood size**: for every N, bisection selects the bandwidth
  that gives :math:`\\bar k(b)\\approx150`, so that :math:`\\mathrm{nnz}=N\\bar k`
  is proportional to N, the cost of the accelerated algorithm should be
  **linear** in N, and the reference implementation that recomputes everything
  per permutation should be **quadratic** in N. With a fixed bandwidth, nnz
  grows quadratically with N and "algorithmic gain" cannot be separated from
  "data growth".
* **Baseline taken from the packaged implementation**: the reference
  implementation uses the O(N^2) global entry point of ``asw_stclq.ASW_STCLQ``
  (i.e. the non-accelerated path shipped with the package), not a copy of the
  development prototype -- so that a reviewer can reproduce it from within the
  package.
* **N is obtained by random sampling without replacement**, avoiding the spatial
  bias introduced by taking the first N records.

Output
------
    figures/fig3_scaling_data.csv

Run
---
    python benchmark_scaling.py                       # all
    python benchmark_scaling.py quick                 # small scale only (self-check)
    python benchmark_scaling.py --points 139001 --repeats 5 --json-out repeat.json

Author: ASW-STCLQ SoftwareX project
Date: 2026-09
"""

import argparse
import json
import os
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

HERE = Path(__file__).parent
PKG = HERE.parent / 'src'
DATA = HERE.parent / 'data'
OUT = HERE.parent / 'figures'
OUT.mkdir(exist_ok=True)

sys.path.insert(0, str(PKG))
from asw_stclq import (ASW_STCLQ, AttributeSpec, AttributeType,       # noqa: E402
                   FastCLQv2, neighbourhood_fraction)

N_GRID = [20_000, 40_000, 70_000, 100_000, 139_001]
TARGET_KBAR = 150.0
#: The full case (N = 139,001) is forced to 100 m, consistent with the example
#: configuration of Figure 2(b) in the paper, so that the bandwidth of the same
#: case quoted in the two figures is fully aligned.
BANDWIDTH_OVERRIDE = {139_001: 100.0}
ATTR_BW = 0.17
CUTOFF = 3.0
N_BASE = 3          # number of permutations for the reference implementation (O(N²), cannot be many)
N_FAST = 50         # number of permutations for the accelerated implementation


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def kbar_at(coords, b, sample=4000, n_seeds=3):
    """Multi-seed average estimate of kbar(b).

    The noise of a single sample must not be ignored: measured on Avon at
    b=100 m, a single estimate with sample=800 swings between 133 and 171 (the
    full true value is 142.5). Locating the bandwidth from a single small sample
    would introduce an error of more than ten percent and thereby break the
    uniformity of kbar across the different N.
    """
    vals = [neighbourhood_fraction(coords, b, sample=sample, seed=s) * len(coords)
            for s in range(n_seeds)]
    return float(np.mean(vals))


def find_bandwidth(coords, target_kbar, lo=30.0, hi=800.0, iters=16):
    """Bisect in **log space** to select the bandwidth that gives
    kbar(b) ≈ target.

    Bisection in log space converges much faster than in linear space (kbar is
    approximately a power law in this range) and avoids costly evaluations at
    large bandwidths, where the candidate neighbourhood of each sample point
    approaches the full set.
    """
    for _ in range(iters):
        mid = float(np.sqrt(lo * hi))
        if kbar_at(coords, mid) < target_kbar:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def specs():
    return [AttributeSpec('severity', AttributeType.CONTINUOUS, bandwidth=ATTR_BW),
            AttributeSpec('time_of_day', AttributeType.CATEGORICAL),
            AttributeSpec('area_type', AttributeType.CATEGORICAL)]


def summarize(samples):
    """Median/min/max/sample-SD from repeated timings (milliseconds)."""
    a = np.asarray(samples, dtype=float)
    return {'median': float(np.median(a)), 'min': float(a.min()),
            'max': float(a.max()),
            'sd': float(a.std(ddof=1)) if len(a) > 1 else 0.0}


def main(quick=False, repeats=1, points=None, json_out=None):
    d = np.load(DATA / 'Avon_and_Somerset_Constabulary_asw_stclq_data.npz')
    coords_all = d['coords']
    types_all = d['types'].astype(np.int64)
    attrs_all = d['attributes'].astype(np.float64)

    grid = N_GRID[:2] if quick else N_GRID
    if points:
        unknown = sorted(set(points) - set(N_GRID))
        if unknown:
            raise SystemExit(f'--points must be a subset of {N_GRID}; got {unknown}')
        grid = points
    rng = np.random.default_rng(20260923)
    print(f'repeats={repeats}  OMP_NUM_THREADS={os.environ.get("OMP_NUM_THREADS", "(unset)")}')

    ref = ASW_STCLQ(attribute_specs=specs(), use_attribute_weights=True,
                diagnostics=False, verbose=False)

    # ------------------------------------------------------------------
    # JIT warm-up
    # ------------------------------------------------------------------
    # The compilation cost of the first Numba call can reach several seconds,
    # and if it is not excluded it contaminates the timing: without warm-up the
    # "baseline" at N=20,000 measures 2,587 ms, which is larger than the 387 ms
    # at N=40,000 -- purely an artefact of compilation time. Here the three
    # kernel paths are each run once on a small sample first.
    wc, wt, wa = coords_all[:3000], types_all[:3000], attrs_all[:3000]
    print('warming up JIT kernels ...')
    ref.single_period_global_asw_stclq(wc, wt, wa, 500.0)
    v2w = FastCLQv2(wc, wa, [0, 1, 1], [ATTR_BW, 1.0, 1.0], [1.0, 1.0, 1.0],
                    500.0, cutoff_factor=CUTOFF)
    v2w.test_label_permutation(wt, 2, seed=0)
    v2w.test_attribute_permutation_fused(wt, 2, seed=0)
    del v2w
    print('warm-up done\n')

    records = []
    print('=' * 78)
    for n in grid:
        if n < len(coords_all):
            idx = rng.choice(len(coords_all), n, replace=False)
            coords, types, attrs = coords_all[idx], types_all[idx], attrs_all[idx]
        else:
            coords, types, attrs = coords_all, types_all, attrs_all
            n = len(coords)

        b = BANDWIDTH_OVERRIDE.get(n, find_bandwidth(coords, TARGET_KBAR))
        kbar = kbar_at(coords, b, sample=0) if n <= 20_000 else kbar_at(coords, b)
        rho = kbar / n

        print(f'N={n:7d}  b*={b:6.1f} m   kbar={kbar:6.1f}   rho={rho:.5f}')

        # ---------------- Reference implementation: full recomputation per
        # ---------------- permutation (O(N²)) ----------------------------
        perm_types = [np.random.default_rng(100 + i).permutation(types)
                      for i in range(N_BASE)]
        # The blocking and memory layout at this N may trigger a new specialised
        # compilation; discard one run first
        ref.single_period_global_asw_stclq(coords, perm_types[0], attrs, b)

        obs_ref = ref.single_period_global_asw_stclq(
            coords, types, attrs, b)['mc_gclq']

        # ---------------- Accelerated implementation ----------------
        t0 = time.perf_counter()
        v2 = FastCLQv2(coords, attrs, [0, 1, 1], [ATTR_BW, 1.0, 1.0],
                       [1.0, 1.0, 1.0], b, cutoff_factor=CUTOFF)
        t_build = time.perf_counter() - t0

        # Seeds stay fixed across repeats: dispersion measures timing noise,
        # not a change of workload. Cache construction is one-off, outside the loop.
        base_s, lab_s, att_s = [], [], []
        for _ in range(repeats):
            t0 = time.perf_counter()
            for tp in perm_types:
                ref.single_period_global_asw_stclq(coords, tp, attrs, b)
            base_s.append((time.perf_counter() - t0) / N_BASE * 1e3)
            lab_s.append(v2.test_label_permutation(
                types, N_FAST, seed=1)['per_perm'] * 1e3)
            att_s.append(v2.test_attribute_permutation_fused(
                types, N_FAST, seed=2)['per_perm'] * 1e3)

        st_base, st_lab, st_att = (summarize(x) for x in (base_s, lab_s, att_s))
        t_base = st_base['median'] / 1e3
        lab_ms, att_ms = st_lab['median'], st_att['median']

        # Numerical agreement
        diff = float(np.max(np.abs(obs_ref - FastCLQv2.gclq(v2._W, types,
                                                            int(types.max())))))

        spd_lab = t_base / (lab_ms / 1e3)
        spd_att = t_base / (att_ms / 1e3)

        print(f'          baseline={st_base["median"]:9.1f} ms | '
              f'label={lab_ms:7.2f} ms ({spd_lab:5.1f}x) | '
              f'attr={att_ms:7.2f} ms ({spd_att:5.1f}x)')
        if repeats > 1:
            print(f'          SD (ms)  baseline={st_base["sd"]:7.2f}  '
                  f'label={st_lab["sd"]:6.2f}  attr={st_att["sd"]:6.2f}  '
                  f'[min–max label {st_lab["min"]:.2f}–{st_lab["max"]:.2f}]')
        print(f'          build={t_build:5.2f} s  nnz={v2.nnz:,}  rss={rss_gb():.1f} GB  '
              f'|ref-fast|={diff:.1e}')

        row = dict(
            n_points=int(n), bandwidth_m=float(b), kbar=float(kbar), rho=float(rho),
            nnz=int(v2.nnz),
            baseline_per_perm_s=float(t_base),
            label_per_perm_s=float(lab_ms / 1e3),
            attr_per_perm_s=float(att_ms / 1e3),
            build_s=float(t_build),
            speedup_label=float(spd_lab), speedup_attr=float(spd_att),
            max_abs_diff_vs_reference=diff,
            rss_gb=float(rss_gb()),
            n_perm_baseline=N_BASE, n_perm_fast=N_FAST, repeats=repeats,
        )
        for tag, st in (('baseline', st_base), ('label', st_lab), ('attr', st_att)):
            for k in ('min', 'max', 'sd'):
                row[f'{tag}_{k}_ms'] = st[k]
        records.append(row)
    print('=' * 78)

    df = pd.DataFrame(records)
    # Never overwrite the figure's source data with repeated-measurement runs.
    p = OUT / ('fig3_scaling_repeats.csv' if repeats > 1 else 'fig3_scaling_data.csv')
    df.to_csv(p, index=False, encoding='utf-8-sig')
    print('saved', p)
    print(df[['n_points', 'bandwidth_m', 'kbar', 'baseline_per_perm_s',
              'label_per_perm_s', 'attr_per_perm_s', 'build_s',
              'speedup_label', 'speedup_attr']].to_string(index=False))
    if json_out:
        meta = {'python': sys.version.split()[0],
                'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'),
                'repeats': repeats, 'n_perm_baseline': N_BASE,
                'n_perm_fast': N_FAST, 'records': records}
        Path(json_out).write_text(json.dumps(meta, indent=2) + '\n',
                                  encoding='utf-8')
        print('saved', json_out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Scaling benchmark (Fig. 3 data)')
    ap.add_argument('mode', nargs='?', default='full', choices=('quick', 'full'),
                    help='quick = first two N values (legacy positional form)')
    ap.add_argument('--repeats', type=int, default=1,
                    help='independent timing repeats per design point (default 1)')
    ap.add_argument('--points', type=int, nargs='*', default=None,
                    help='subset of N values from %s' % (N_GRID,))
    ap.add_argument('--json-out', type=str, default=None,
                    help='write machine-readable repeat statistics here')
    args = ap.parse_args()
    if args.repeats < 1:
        ap.error('--repeats must be >= 1')
    main(quick=(args.mode == 'quick'), repeats=args.repeats,
         points=args.points, json_out=args.json_out)
