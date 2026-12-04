"""
Parallelism verification on the paper's largest case
====================================================

Reports, for one dataset and bandwidth:

* the per-permutation cost of the label and attribute-conditional permutation loops under
  several worker configurations;
* whether the parallel runs are **bit-identical** to the serial one (they must be);
* the size of the sparse cache, so the memory claim and the timing claim come with the same
  configuration;
* the effect of the index dtype, whose compulsory memory traffic sets the floor on the runtime.

The point of writing this down is that the two levels of parallelism do **not** multiply. The
shipped loop already parallelises across CSR rows inside each permutation; the ``n_jobs`` workers
run that inner kernel serially, one permutation per worker. So the honest comparisons are:

    vs. the shipped default (row-parallel, all cores)   -> a modest further gain
    vs. a single-threaded run                            -> a much larger gain

Both are reported. Quoting only the second one would be misleading.

Run
---
    python scripts/verify_parallelism.py                 # the bundled Avon case
    python scripts/verify_parallelism.py --synthetic     # no data files needed
    python scripts/verify_parallelism.py --bandwidth 150 --permutations 30 --quick
    python scripts/verify_parallelism.py --repeats 5 --json-out docs/parallelism_repeats.json

Output is a Markdown table on stdout (and, with ``--out``, a file).

Author: ASW-STCLQ SoftwareX project
Date: 2026-10
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))

from asw_stclq import FastCLQv2                                    # noqa: E402
from asw_stclq.fast import _FORK_AVAILABLE, _resolve_n_jobs        # noqa: E402

try:
    from numba import get_num_threads, set_num_threads
    HAVE_NUMBA = True
except ImportError:                                                # pragma: no cover
    HAVE_NUMBA = False

    def set_num_threads(n):                                        # noqa: D103
        pass

    def get_num_threads():                                         # noqa: D103
        return 1


DATA = HERE.parent / 'data' / 'Avon_and_Somerset_Constabulary_asw_stclq_data.npz'


def load_case(synthetic: bool, n: int, bandwidth: float, seed: int = 4):
    """Return (coords, types, attributes, bandwidth, label)."""
    if synthetic or not DATA.exists():
        rng = np.random.default_rng(seed)
        n_core = int(n * 0.95)
        coords = np.vstack([
            np.column_stack([-0.09 + rng.normal(0, 0.004, n_core),
                             51.51 + rng.normal(0, 0.004, n_core)]),
            np.column_stack([-0.09 + rng.normal(0, 0.03, n - n_core),
                             51.51 + rng.normal(0, 0.03, n - n_core)]),
        ])
        types = rng.integers(1, 5, n).astype(np.int64)
        attributes = np.column_stack([rng.normal(5, 1.5, n), rng.integers(0, 4, n),
                                      rng.integers(0, 3, n)]).astype(float)
        return coords, types, attributes, bandwidth, 'synthetic (clustered)'
    z = np.load(DATA)
    return (z['coords'], z['types'].astype(np.int64), z['attributes'], bandwidth,
            f"Avon and Somerset (N = {z['coords'].shape[0]:,})")


def summarize(samples):
    """Median/min/max/sample-SD of repeated per-permutation timings (ms)."""
    a = np.asarray(samples, dtype=float)
    return {'ms': float(np.median(a)), 'min': float(a.min()),
            'max': float(a.max()),
            'sd': float(a.std(ddof=1)) if len(a) > 1 else 0.0}


def measure(engine, types, path, configs, n_perm, threads_default, repeats=1):
    """Run one permutation path under every configuration, ``repeats`` times each.

    The permutation seed is fixed across repeats, so dispersion reflects timing
    noise only; bit-identity is checked against the first configuration's matrix.
    """
    rows = []
    reference = None
    for name, n_jobs, threads in configs:
        if HAVE_NUMBA:
            set_num_threads(threads)
        fn = (engine.test_label_permutation if path == 'label'
              else engine.test_attribute_permutation_fused)
        samples = []
        for _ in range(repeats):
            res = fn(types, n_perm, seed=1988, n_jobs=n_jobs)
            samples.append(res['per_perm'] * 1e3)
            if reference is None:
                reference = res['permutations']
        identical = bool(np.array_equal(reference, res['permutations']))
        row = {'config': name, 'identical': identical,
               'threads': threads, 'n_jobs': n_jobs}
        row.update(summarize(samples))
        rows.append(row)
    if HAVE_NUMBA:
        set_num_threads(threads_default)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument('--bandwidth', type=float, default=100.0,
                    help='spatial bandwidth in metres (default 100, the paper case)')
    ap.add_argument('--permutations', type=int, default=60,
                    help='permutations per measurement (default 60)')
    ap.add_argument('--n', type=int, default=80_000,
                    help='point count for --synthetic (default 80000)')
    ap.add_argument('--synthetic', action='store_true',
                    help='ignore the bundled datasets and use a synthetic clustered pattern')
    ap.add_argument('--workers', type=int, nargs='*', default=[4, 8, 16],
                    help='worker counts to test (default 4 8 16)')
    ap.add_argument('--quick', action='store_true',
                    help='fewer permutations, fewer configurations')
    ap.add_argument('--repeats', type=int, default=1,
                    help='independent timing repeats per configuration; '
                         'report median/min/max/SD (default 1)')
    ap.add_argument('--out', type=str, default=None, help='also write the report here')
    ap.add_argument('--json-out', type=str, default=None,
                    help='write machine-readable timing statistics here')
    args = ap.parse_args()
    if args.repeats < 1:
        ap.error('--repeats must be >= 1')

    if args.quick:
        args.permutations = min(args.permutations, 20)
        args.workers = args.workers[:1]

    coords, types, attributes, bandwidth, label = load_case(
        args.synthetic, args.n, args.bandwidth)

    lines = []
    lines.append('# Parallelism verification')
    lines.append('')
    lines.append(f'Dataset        : {label}')
    lines.append(f'Bandwidth      : {bandwidth:g} m')
    lines.append(f'Permutations   : {args.permutations} per measurement')
    lines.append(f'Repeats        : {args.repeats} (fixed seed; dispersion = timing noise)')
    lines.append(f'CPU count      : {_resolve_n_jobs(-1)}')
    lines.append(f'Numba threads  : {get_num_threads() if HAVE_NUMBA else "n/a"}')
    lines.append(f'OMP_NUM_THREADS: {os.environ.get("OMP_NUM_THREADS", "(unset)")}')
    lines.append(f'fork available : {_FORK_AVAILABLE}')
    lines.append('')

    engine = FastCLQv2(coords, attributes, [0, 1, 1], [0.17, 1.0, 1.0], [1.0, 1.0, 1.0],
                       bandwidth, verbose=False)
    mem = engine.cache_memory_bytes()
    lines.append('## Sparse cache')
    lines.append('')
    lines.append(f'- n = {engine.n:,}, nnz = {engine.nnz:,}, '
                 f'cached neighbours per point = {engine.nnz / engine.n:.1f}')
    lines.append(f'- index dtype = int{np.dtype(engine.index_dtype).itemsize * 8} '
                 f'({mem["index_bytes_per_nnz"]} B/nnz for indptr+indices)')
    lines.append(f'- indices {mem["indices"] / 1e6:.0f} MB, weights '
                 f'{mem["weights_cached"] / 1e6:.0f} MB, full weights '
                 f'{mem["full_weights"] / 1e6:.0f} MB, **total {mem["total"] / 1e6:.0f} MB**')
    lines.append(f'- compulsory traffic per permutation ≈ '
                 f'{(mem["indices"] + mem["weights_cached"]) / 1e6:.0f} MB')
    lines.append('')

    default_threads = get_num_threads() if HAVE_NUMBA else 1
    configs = ([('shipped default (row-parallel, all cores)', 1, default_threads)]
               + [('single-threaded baseline', 1, 1)]
               + [(f'{w} worker processes', w, 1) for w in args.workers])

    all_rows = {}
    for path in ('label', 'attribute'):
        t0 = time.perf_counter()
        rows = measure(engine, types, path, configs, args.permutations,
                       default_threads, args.repeats)
        all_rows[path] = rows
        lines.append(f'## {"Group-label" if path == "label" else "Attribute-conditional"} '
                     f'permutation  ({time.perf_counter() - t0:.1f} s to measure)')
        lines.append('')
        lines.append('| configuration | median ms / permutation | min–max | SD | '
                     'vs. single-threaded | vs. shipped default | bit-identical |')
        lines.append('|---|---:|---:|---:|---:|---:|:--:|')
        baseline = rows[1]['ms']
        shipped = rows[0]['ms']
        for r in rows:
            lines.append(
                f'| {r["config"]} (numba threads={r["threads"]}, n_jobs={r["n_jobs"]}) '
                f'| {r["ms"]:.2f} | {r["min"]:.2f}–{r["max"]:.2f} | {r["sd"]:.2f} '
                f'| {baseline / r["ms"]:.2f}x | {shipped / r["ms"]:.2f}x '
                f'| {"yes" if r["identical"] else "NO"} |')
        lines.append('')

    lines.append('## Notes')
    lines.append('')
    lines.append('- "bit-identical" compares the permutation matrices against the first row of '
                 'the same table; a single "NO" means the seeding contract is broken.')
    lines.append('- The gain over the shipped default is modest on a many-core machine, because '
                 'that default already saturates the memory bandwidth available to one process. '
                 'The gain over a single-threaded run is large, and is what a machine with a '
                 'restricted thread layer actually experiences.')
    if args.repeats == 1:
        lines.append('- Timings are single-sample; treat differences below ~15% as noise.')
    else:
        lines.append(f'- Timings are medians over {args.repeats} repeats with a fixed '
                     'permutation seed; min–max and sample SD describe run-to-run noise '
                     'only, not cross-host variation.')
        if os.environ.get('OMP_NUM_THREADS') == '1':
            lines.append('- `OMP_NUM_THREADS=1` is set to avoid the fork/OpenMP deadlock on '
                         'this host; the row-parallel Numba kernel still uses the thread '
                         'count shown above. These are measurements from this host, not '
                         'the submitted-host Table 3 figures, and must not replace them.')

    report = '\n'.join(lines)
    print(report)
    if args.out:
        Path(args.out).write_text(report + '\n', encoding='utf-8')
        print(f'\nwritten to {args.out}', file=sys.stderr)
    if args.json_out:
        payload = {'dataset': label, 'bandwidth_m': bandwidth,
                   'permutations_per_measurement': args.permutations,
                   'repeats': args.repeats,
                   'numba_threads_at_start': default_threads,
                   'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'),
                   'python': sys.version.split()[0],
                   'cache_bytes': mem, 'results': all_rows}
        Path(args.json_out).write_text(json.dumps(payload, indent=2) + '\n',
                                       encoding='utf-8')
        print(f'written to {args.json_out}', file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
