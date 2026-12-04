# Environment resolution (revision host, 2026-12-02)

The submitted manuscript reports timings from an AMD Ryzen 9 5900X host
(12C/24T, Python 3.10.21, NumPy 2.2.6, SciPy 1.15.3, Numba 0.67.0). The
revision is being prepared on a different machine. This file records the
resolution and what may — and may not — be compared across the two.

## Installed stack on the revision host

| Component | Value |
|---|---|
| Python | 3.14.9 (conda base, `/home/wuxb/miniconda3/bin/python`) |
| NumPy | 2.4.6 |
| SciPy | 1.18.1 |
| pandas | 3.1.2 (installed during the revision; `core.py` imports it unconditionally) |
| Numba | 0.65.1 |
| pytest | 9.1.1 |
| joblib | 1.6.0 |
| CPU | 96 logical cores |
| Threads for all new measurements | `NUMBA_NUM_THREADS=24`, matching the submitted host |

## Test results

`PYTHONPATH=src pytest tests/` excluding `test_cli.py`,
`test_parallel_consistency.py` and `test_gui_smoke.py`: **197 passed**, plus
the 4 new tests in `test_reference_definitions.py` (part of that 197),
0 failed.

**Known host-specific blocker.** On Python 3.14.9, any call that takes the
`n_jobs > 1` fork path deadlocks: `n_jobs=1` finishes a 19-permutation check in
0.7 s, while `n_jobs=2` does not return within 90 s. This is a
CPython-3.14 × Numba-JIT fork interaction on this machine, not a change in the
package: the submitted tests were all green on Python 3.10.21. Consequently:

- `test_cli.py::test_selftest_passes` / `test_selftest_subcommand` (which call
  `_consistency_check()` with `n_jobs=2`) cannot complete here;
- `test_parallel_consistency.py` (which exercises `n_jobs=2/4/32`) cannot
  complete here;
- `test_gui_smoke.py` constructs a model with `n_jobs=-1` and is likewise
  affected.

The manuscript's claim of bit-identical serial/parallel p-values therefore
rests on the submitted-host run and is **not** re-asserted from this host.
No package code was changed to work around the deadlock, because doing so
would invalidate the parallelism claim rather than test it.

## What the new numbers on this host may be used for

- **Calibration / power** (`scripts/calibration_validation.py`): counting-type
  statistics, reproducible under a fixed seed. Used as an independent
  re-estimate with Wilson CIs, not as a bit-for-bit reproduction of [1].
- **Cut-off sensitivity** (`scripts/cutoff_sensitivity.py`): deterministic
  given the seed; safe to report.
- **Hand-computed definitions** (`tests/test_reference_definitions.py`):
  deterministic; safe to report.
- **Performance numbers in Table 3, Fig. 3**: **not re-measured on this host**.
  They remain the submitted-host measurements; changing the host would also
  require rewriting Section 3.3 (Hardware) and the hardware-dependent
  thread-count statements. Any new timing reported here is labelled as a
  separate cross-host replication.

## Reproducing the passing subset

```bash
export NUMBA_NUM_THREADS=4
PYTHONPATH=src python -m pytest tests/ -q \
  --ignore=tests/test_cli.py \
  --ignore=tests/test_parallel_consistency.py \
  --ignore=tests/test_gui_smoke.py
```
