# Performance: what was measured, on what, and how to reproduce it

Two different axes of parallelism live in this toolkit and they are **not additive**. This
page records both, with the baselines spelled out, because a single "N× faster" figure is
ambiguous as soon as more than one strategy is involved.

Everything here is produced by scripts in the repository. Nothing is quoted from another
project.

## 0. How to reproduce

```bash
python scripts/verify_parallelism.py --permutations 60 --out report.md
python scripts/benchmark_scaling.py          # the N-scaling curve behind Fig. 3
asw-stclq --selftest                          # environment check, ~1 s, 2000 points
```

`verify_parallelism.py` also runs against synthetic data with `--synthetic --n 200000` if
the bundled datasets are not present, and `--quick` reduces the permutation count.

**Case used throughout §1–§4.** Avon & Somerset (bundled), $N=139{,}001$, $b=100$ m,
Gaussian kernel, cutoff factor 3 → $\mathrm{nnz}=71{,}244{,}986$ (512.6 neighbours per
point, i.e. $\rho=0.00103$ measured at $b$ but 512.6 pairs cached out to $3b$ — see
[feasibility.md](feasibility.md) §3).

**Verification host.** 20 hardware cores, Linux, Python 3.13.12, NumPy 2.5.3, SciPy
1.18.1, Numba 0.68.0, `fork` available, 60 permutations per measurement. This is *not* the
host on which the numbers in the paper's Table 3 were measured; that distinction is kept
explicit below.

---

## 1. The two axes

| Axis | Where the parallelism sits | How it is switched on | Available on |
|---|---|---|---|
| **Row parallelism** (default) | inside one permutation: `prange` over CSR rows | always on when Numba is present, thread count from `NUMBA_NUM_THREADS` | every platform |
| **Permutation parallelism** | across permutations, one process per chunk; workers run serial kernel twins | `n_jobs > 1` (or `n_jobs=-1`) | platforms with `fork` (Linux, macOS) |

`n_jobs` is **not** a multiplier on top of the first axis. When `n_jobs > 1` the workers
call the serial kernels, so the two mechanisms never stack. Two reasons, both deliberate:
a `parallel=True` Numba kernel inside a forked child is not safe on every threading layer,
and running $P$ processes × $T$ threads would oversubscribe the machine.

## 2. Measured: permutation tests at 139,001 points

Group-label permutation (60 permutations per row, 33.2 s to measure):

| configuration | ms / permutation | vs. single-threaded | vs. shipped default | bit-identical |
|---|---:|---:|---:|:--:|
| shipped default (row-parallel, all cores; threads = 20, `n_jobs` = 1) | **73.81** | 2.66× | 1.00× | yes |
| single-threaded baseline (threads = 1, `n_jobs` = 1) | 196.02 | 1.00× | 0.38× | yes |
| 4 worker processes (threads = 1, `n_jobs` = 4) | 110.33 | 1.78× | 0.67× | yes |
| 8 worker processes (threads = 1, `n_jobs` = 8) | 84.91 | 2.31× | 0.87× | yes |
| 16 worker processes (threads = 1, `n_jobs` = 16) | 74.47 | 2.63× | 0.99× | yes |

Attribute-conditional permutation (129.8 s to measure):

| configuration | ms / permutation | vs. single-threaded | vs. shipped default | bit-identical |
|---|---:|---:|---:|:--:|
| shipped default (row-parallel, all cores; threads = 20, `n_jobs` = 1) | **188.16** | 5.98× | 1.00× | yes |
| single-threaded baseline (threads = 1, `n_jobs` = 1) | 1,125.60 | 1.00× | 0.17× | yes |
| 4 worker processes (threads = 1, `n_jobs` = 4) | 307.19 | 3.66× | 0.61× | yes |
| 8 worker processes (threads = 1, `n_jobs` = 8) | 232.66 | 4.84× | 0.81× | yes |
| 16 worker processes (threads = 1, `n_jobs` = 16) | 242.17 | 4.65× | 0.78× | yes |

Timings are single-sample; treat differences below ~15% as noise. The 8-vs-16 worker
difference on the attribute path is inside that band.

### What this actually shows

**The honest headline is the middle column.** Permutation-level parallelism buys **2.6×**
on the label path and **4.7×** on the attribute path *relative to a run whose JIT thread
layer is restricted to one thread*. That is the situation of a constrained cluster
allocation, a machine without a working OpenMP layer, or a call nested inside another
parallel region — and it is where `n_jobs` earns its keep.

**Against the shipped default it is a wash** (0.99× label, 0.78× attribute). This is not a
bug and not an implementation failure: by the time 20 threads are streaming the CSR cache
the permutation cost is dominated by streaming, not arithmetic, and a second process has
the same stream to share. Per permutation the fused loop must read the index column and
the weight column — **855 MB of compulsory traffic** — which is ≈11.6 GB/s at 73.8 ms. A
machine that many cores can already deliver that stream on its own.

So the design goal of `n_jobs` is **not** a higher peak throughput on a big workstation.
It is:

1. **Reproducibility independent of the execution shape.** Per-permutation seeds are drawn
   once in the parent and distributed by index, so the p-values are **bit-identical**
   across serial and parallel runs, across worker counts and across chunk boundaries — the
   "bit-identical" column above is the assertion. A result does not change because the
   machine had a different core count.
2. **Full speed where the thread layer is restricted**, which is precisely where the
   default cannot help itself.
3. **A correctness-preserving fallback.** Where `fork` does not exist the loop stays
   serial and the *numbers are unchanged*; only the wall time differs (see
   [limitations.md](limitations.md) §2).

If your goal is maximum throughput on a many-core workstation, leave `n_jobs=1` — you are
already at the ceiling. If you want the run to be reproducible bit-for-bit on any node, or
you are confined to a small core count, pass `n_jobs=-1`.

### Relationship to the figure in the paper

The paper's Table 3 reports 96.1 ms per label permutation on a 24-thread machine
(AMD Ryzen 9 5900X), which is the **shipped default** configuration — i.e. it already
includes row-level threading, and the 38.0× speed-up over the $O(N^2)$ reference is a
speed-up of that threaded configuration. On the 20-core verification host the same case
now measures **73.8 ms**: partly a different host, partly the narrower index cache (§3),
which removed 285 MB from the compulsory traffic of every permutation.

---

## 3. Sparse cache footprint

At $N=139{,}001$ and $b=100$ m the accelerated backend holds:

| array | int64 indices | int32 indices (default below $2^{31}$) |
|---|---:|---:|
| `indices` | 570 MB | **285 MB** |
| `indptr` | 1.2 MB | **0.6 MB** |
| cached $w_s$ | 570 MB | 570 MB |
| full weight $w_s \odot w_a$ | 570 MB | 570 MB |
| **total** | 1,711 MB | **1,425 MB** |

and the compulsory traffic per permutation falls from **1,140 MB to 855 MB**. The index
dtype is therefore a memory *and* a running-time item, not a micro-optimisation: at
$\mathrm{nnz}=10^9$ it is the difference between 4 GB and 2 GB of index alone.

`FastCLQv2.cache_memory_bytes()` returns these numbers for any case, and
`scale_diagnostics(coords, bandwidth)` returns them before anything is built.

### Memory or time: `cache_weights`

| mode | bytes / nnz | holds | price |
|---|---:|---|---|
| `cache_weights=True` (default) | 16 | index + $w_s$ + $w_s\odot w_a$ | — |
| `cache_weights=False` | 8 | index + $w_s\odot w_a$ only | the spatial kernel is recomputed from the coordinates on every traversal |

On the Avon case the index-only mode saves **570 MB (40 % of the cache)**. It is cheap for
the bounded-support kernels (`box`, `epanechnikov`), where the kernel is a constant inside
$b$ and zero outside, and expensive for the Gaussian, where every cached edge needs an
`exp`. Since the binding constraint of this method is memory rather than time
($\mathrm{nnz}=\rho N^2$), the switch exists to make that trade-off explicit instead of
silently choosing for the user.

Numerically the two modes agree to machine precision: `max|diff| = 1.1e-16` on the global
matrix of a synthetic case, and the same holds for the int32/int64 index choice — both far
inside the `atol = 1e-10` asserted by the test suite (`tests/test_fast_consistency.py`,
`tests/test_fallback.py`).

---

## 4. Costs you pay once

| item | value |
|---|---|
| neighbourhood build ($N=139{,}001$, $b=100$ m) | ≈4–5 s, one-off per `FastCLQv2` instance |
| amortisation | it pays off over *many* permutations; for a single global computation the reference implementation is faster, and `backend='reference'` is there for exactly that comparison |

---

## 5. Scaling with N

`scripts/benchmark_scaling.py` produces the $O(N^2)$-versus-$O(\mathrm{nnz})$ curve behind
the paper's Fig. 3, selecting the bandwidth at each $N$ by bisection so that
$\bar k \approx 150$. That design holds the neighbourhood size constant, which is what
makes the two complexities comparable — but it also means the curve is close to a straight
line by construction. A fixed-bandwidth sweep, where $\bar k$ grows with $N$, is the
stronger evidence for the $O(N\bar k)$ claim, and is the recommended reading of the same
script.

As a sanity check that the method, not the code, is the limit: cost tracks
$\mathrm{nnz} = N\bar k$, not $N$. A small dataset analysed with an enormous bandwidth can
therefore cost more than a much larger dataset analysed with a sensible one — the same
$\rho$ criterion that makes a large bandwidth uninterpretable also makes it slow.

---

## 6. Repeated measurements (five repeats, fixed seed)

Both benchmark scripts now accept `--repeats N`. The permutation seed is held fixed across
repeats, so the reported min–max and sample SD describe **run-to-run timing noise only**,
not cross-host variation. Machine-readable results are `docs/parallelism_repeats.json` and
`docs/scaling_repeats.json`; the full report is `docs/parallelism_repeats.md`.

Reproduce on this host:

```bash
OMP_NUM_THREADS=1 python scripts/verify_parallelism.py --permutations 30 --repeats 5 \
  --workers 2 4 8 --out docs/parallelism_repeats.md --json-out docs/parallelism_repeats.json
OMP_NUM_THREADS=1 python scripts/benchmark_scaling.py --points 139001 --repeats 5 \
  --json-out docs/scaling_repeats.json
```

**Host.** AMD EPYC 7R13, 96 logical CPUs, Linux, Python 3.14.9, NumPy 2.4.6, SciPy 1.18.1,
Numba 0.65.1. `OMP_NUM_THREADS=1` is required here because the default OpenMP runtime
deadlocks after `fork`; the row-parallel Numba kernel still uses the 96 threads reported
below. This is a third host, distinct both from the submitted host of Table 3 (24 threads)
and from the verification host of §2 (20 cores).

### 6.1 Parallel configurations (139,001 points, b = 100 m, 30 permutations × 5 repeats)

| path | configuration | median ms/permutation | min–max | SD | bit-identical |
|---|---|---:|---:|---:|:--:|
| label | shipped default (96 row threads, `n_jobs=1`) | **52.52** | 52.22–53.14 | 0.36 | yes |
| label | single-threaded baseline | 322.40 | 320.61–327.67 | 2.75 | yes |
| label | 8 worker processes (`n_jobs=8`) | 58.40 | 55.74–62.01 | 2.67 | yes |
| attribute | shipped default (96 row threads, `n_jobs=1`) | **58.42** | 57.71–58.78 | 0.43 | yes |
| attribute | single-threaded baseline | 1,733.72 | 1,706.36–1,770.19 | 24.95 | yes |
| attribute | 8 worker processes (`n_jobs=8`) | 253.73 | 252.42–268.82 | 7.30 | yes |

Across the five repeats the default path varies by <1% (label SD 0.36 ms, attribute SD
0.43 ms); every parallel run reproduces the serial permutation matrix bit-for-bit.

### 6.2 Scaling design point (139,001 points, b = 100 m, 5 repeats)

| item | median | SD | min–max |
|---|---:|---:|---:|
| `reference` backend, label permutation | 1,206.9 ms | 29.14 ms | — |
| `asw_stclq`, label permutation | 54.78 ms | 0.89 ms | 54.25–56.58 ms |
| `asw_stclq`, attribute-conditional permutation | 56.51 ms | 0.89 ms | — |
| max abs. difference vs `reference` | 6.4×10⁻¹⁴ | — | — |

**These numbers do not replace Table 3.** Absolute timings are host- and thread-count
dependent (96 vs 24 JIT threads, Python 3.14 vs 3.10), and Table 3 remains a single
measurement on the submitted host. What the repeats add is a stability statement for this
host and a machine-readable record of the dispersion behind the reported speed-ups.
