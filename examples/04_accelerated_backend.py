"""
Example 4: accelerated backend -- sparse neighbourhood cache and fused kernel
=============================================================================

Speed-up principle
------------------
The reference implementation re-traverses all point pairs for every permutation; but a large amount is **invariant** during permutation:

    ┌────────────────────────┬────────────────────┬────────────────────┐
    │ quantity               │ label permutation  │ attribute-column   │
    │                        │                    │ permutation        │
    ├────────────────────────┼────────────────────┼────────────────────┤
    │ KD-Tree neighbourhood  │ invariant          │ invariant          │
    │ spatial kernel w_s     │ invariant          │ invariant          │
    │ attribute kernel w_a   │ invariant          │ changed            │
    └────────────────────────┴────────────────────┴────────────────────┘

`FastCLQv2` caches these invariants as a CSR sparse structure and **fuses** 'attribute-kernel evaluation + sparse matrix multiply'
**into a single pass**, so that:
  - label permutation: each permutation reduces to one row-wise accumulation
  - attribute permutation: the attribute kernel is computed and accumulated on the fly, saving the write and read-back of intermediate arrays

The same engine is what `ASW_STCLQ.monte_carlo_test_global(..., backend='auto')` uses by default, so
the speed-up is reachable without touching this class at all - this example only shows the levels
separately.

Two further knobs, both about the memory budget rather than the clock (nnz = rho*N^2, so every
cached per-pair array is 8 B/nnz):
  - `n_jobs`: fan the permutations out over forked worker processes, bit-identical to the serial
    loop. Useful when the row-parallel kernel is bandwidth-bound; see
    `scripts/verify_parallelism.py` for measured numbers on your machine.
  - `cache_weights=False`: keep only the point-pair structure and recompute the spatial kernel
    during each attribute-conditioned traversal, halving the attribute-path cache.

Measured speed-up on this project's hardware is reported by `scripts/benchmark_scaling.py` (cost
vs. N) and `scripts/verify_parallelism.py` (parallelism), not hard-coded here.

Run:
    python examples/04_accelerated_backend.py
"""

import time

import numpy as np

from asw_stclq import ASW_STCLQ, AttributeSpec, AttributeType, FastCLQv2


def make_data(n=8000, seed=4):
    rng = np.random.default_rng(seed)
    # generate a "strong clustering + a few outliers" pattern, close to real point-data characteristics
    n_core = int(n * 0.95)
    coords = np.column_stack([
        -0.09 + rng.normal(0, 0.004, n_core),
        51.51 + rng.normal(0, 0.004, n_core),
    ])
    out = np.column_stack([
        -0.09 + rng.normal(0, 0.03, n - n_core),
        51.51 + rng.normal(0, 0.03, n - n_core),
    ])
    coords = np.vstack([coords, out])
    types = rng.integers(1, 4, n)
    attributes = np.column_stack([
        rng.normal(5.0, 1.5, n),
        rng.integers(0, 2, n).astype(float),
    ])
    return coords, types, attributes


def main():
    coords, types, attributes = make_data()
    bandwidth = 300.0
    n_perm = 50

    specs = [
        AttributeSpec("severity", AttributeType.CONTINUOUS, bandwidth=1.2),
        AttributeSpec("time_of_day", AttributeType.CATEGORICAL),
    ]

    # --- reference implementation ---
    ref = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=True, verbose=False)
    ref.single_period_global_asw_stclq(coords, types, attributes, bandwidth)  # warm up JIT

    rng = np.random.default_rng(0)
    perms = [rng.permutation(types) for _ in range(5)]
    t0 = time.perf_counter()
    for tp in perms:
        ref.single_period_global_asw_stclq(coords, tp, attributes, bandwidth)
    t_ref = (time.perf_counter() - t0) / len(perms)

    # --- accelerated engine ---
    fc = FastCLQv2(coords, attributes, [0, 1], [1.2, 1.0], [1.0, 1.0],
                   bandwidth, cutoff_factor=3.0, verbose=False)

    lab = fc.test_label_permutation(types, n_perm, seed=1)["per_perm"]
    att = fc.test_attribute_permutation_fused(types, n_perm, seed=2)["per_perm"]

    # --- numerical consistency ---
    obs_ref = ref.single_period_global_asw_stclq(
        coords, types, attributes, bandwidth)["mc_gclq"]
    obs_fast = FastCLQv2.gclq(fc._W, types, int(types.max()))
    diff = float(np.max(np.abs(obs_ref - obs_fast)))

    print(f"Data n = {len(coords):,}   bandwidth = {bandwidth:.0f} m")
    print(f"sparse structure nnz = {fc.nnz:,} (mean neighbours {fc.nnz / fc.n:.0f})")
    print(f"neighbourhood build time = {fc.build_time:.2f} s")

    mem = fc.cache_memory_bytes()
    print(f"cache: index dtype int{np.dtype(fc.index_dtype).itemsize * 8}, "
          f"indices {mem['indices'] / 1e6:.0f} MB, weights {mem['weights_cached'] / 1e6:.0f} MB, "
          f"total {mem['total'] / 1e6:.0f} MB")
    print(f"compulsory memory traffic per permutation = "
          f"{(mem['indices'] + mem['weights_cached']) / 1e6:.0f} MB")
    print("(that traffic, not the arithmetic, is what bounds the label path)\n")

    print(f"{'scheme':<28}{'per permutation':>12}{'relative to baseline':>12}")
    print("-" * 52)
    print(f"{'reference implementation (full recompute)':<28}{t_ref * 1e3:>10.1f} ms{'1.0×':>12}")
    print(f"{'accelerated - label permutation':<28}{lab * 1e3:>10.1f} ms{t_ref / lab:>11.1f}×")
    print(f"{'accelerated - attribute-conditional permutation':<28}{att * 1e3:>10.1f} ms{t_ref / att:>11.1f}×")
    print("-" * 52)
    print(f"\nNumerical consistency: max absolute difference = {diff:.2e}")
    print(f"Estimated time for 999 permutations: baseline {t_ref * 999 / 60:.1f} min -> "
          f"label {lab * 999 / 60:.2f} min, attribute {att * 999 / 60:.2f} min")
    print("\nNote: building the sparse structure is a one-off cost, worthwhile only when permuting many times."
          "\n      For a single computation the reference implementation is actually faster.")


if __name__ == "__main__":
    main()
