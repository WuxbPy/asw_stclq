# Parallelism verification

Dataset        : Avon and Somerset (N = 139,001)
Bandwidth      : 100 m
Permutations   : 30 per measurement
Repeats        : 5 (fixed seed; dispersion = timing noise)
CPU count      : 96
Numba threads  : 96
OMP_NUM_THREADS: 1
fork available : True

## Sparse cache

- n = 139,001, nnz = 71,244,986, cached neighbours per point = 512.6
- index dtype = int32 (8 B/nnz for indptr+indices)
- indices 285 MB, weights 570 MB, full weights 570 MB, **total 1425 MB**
- compulsory traffic per permutation ≈ 855 MB

## Group-label permutation  (115.7 s to measure)

| configuration | median ms / permutation | min–max | SD | vs. single-threaded | vs. shipped default | bit-identical |
|---|---:|---:|---:|---:|---:|:--:|
| shipped default (row-parallel, all cores) (numba threads=96, n_jobs=1) | 52.52 | 52.22–53.14 | 0.36 | 6.14x | 1.00x | yes |
| single-threaded baseline (numba threads=1, n_jobs=1) | 322.40 | 320.61–327.67 | 2.75 | 1.00x | 0.16x | yes |
| 2 worker processes (numba threads=1, n_jobs=2) | 191.67 | 180.61–193.73 | 6.28 | 1.68x | 0.27x | yes |
| 4 worker processes (numba threads=1, n_jobs=4) | 101.95 | 99.60–106.65 | 2.78 | 3.16x | 0.52x | yes |
| 8 worker processes (numba threads=1, n_jobs=8) | 58.40 | 55.74–62.01 | 2.67 | 5.52x | 0.90x | yes |

## Attribute-conditional permutation  (549.9 s to measure)

| configuration | median ms / permutation | min–max | SD | vs. single-threaded | vs. shipped default | bit-identical |
|---|---:|---:|---:|---:|---:|:--:|
| shipped default (row-parallel, all cores) (numba threads=96, n_jobs=1) | 58.42 | 57.71–58.78 | 0.43 | 29.67x | 1.00x | yes |
| single-threaded baseline (numba threads=1, n_jobs=1) | 1733.72 | 1706.36–1770.19 | 24.95 | 1.00x | 0.03x | yes |
| 2 worker processes (numba threads=1, n_jobs=2) | 929.86 | 905.07–947.91 | 15.52 | 1.86x | 0.06x | yes |
| 4 worker processes (numba threads=1, n_jobs=4) | 492.05 | 482.26–502.50 | 8.39 | 3.52x | 0.12x | yes |
| 8 worker processes (numba threads=1, n_jobs=8) | 253.73 | 252.42–268.82 | 7.30 | 6.83x | 0.23x | yes |

## Notes

- "bit-identical" compares the permutation matrices against the first row of the same table; a single "NO" means the seeding contract is broken.
- The gain over the shipped default is modest on a many-core machine, because that default already saturates the memory bandwidth available to one process. The gain over a single-threaded run is large, and is what a machine with a restricted thread layer actually experiences.
- Timings are medians over 5 repeats with a fixed permutation seed; min–max and sample SD describe run-to-run noise only, not cross-host variation.
- `OMP_NUM_THREADS=1` is set to avoid the fork/OpenMP deadlock on this host; the row-parallel Numba kernel still uses the thread count shown above. These are measurements from this host, not the submitted-host Table 3 figures, and must not replace them.
