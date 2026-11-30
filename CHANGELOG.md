# Changelog

All notable changes to `asw_stclq` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Versions correspond to git tags on
<https://github.com/WuxbPy/asw_stclq>, which is the permanent, citable location of
the code; `CITATION.cff` records the preferred citation.

---

## [1.0.0] — 2026-11-30

Release of record for the journal article:

> Wu, X.; Wang, X.; Wu, J.; Wang, C.; Liu, X.; Guo, Y.; Yao, T.; Gong, J.; Shen, C.; Yan, M.;
> Zou, X.; Wang, Y. Attribute-Similarity-Weighted Spatiotemporal Co-Location Quotient (ASW-STCLQ):
> Measurement, Test Calibration, and Delineating the Incremental Value of Attribute Similarity
> Weighting. *ISPRS Int. J. Geo-Inf.* **2026**, in press.

The tag exists so that the version named in the paper's Data Availability Statement resolves to a
fixed snapshot. It is the first release that contains the whole tree:

### Added

- **Toolkit package** `src/asw_stclq/`, with the pure-Python, Numba and sparse backends, the
  calibrated attribute-conditional permutation test, and the GLQ family including the fuzzy
  (FGWCLQ) variant; `TOOLKIT.md`, `docs/`, `examples/`, `tests/` and the Streamlit app under `app/`.
- **Replication package** for the paper: `revision2/` (14 scripts plus their run logs),
  `revision2_results/`, `tables/`, `figures/`, `chicago_results/`, `chicago_asw_stclq_data/`.
- **`supplementary/`**: Supplementary Tables S1–S8 as CSV plus the workbook
  `Supplementary_Tables_S1-S8.xlsx`.
- **`requirements.txt`**: the pinned environment named in the paper (Python 3.10.21, numpy 2.2.6,
  scipy 1.15.3, pandas 2.3.3, numba 0.67.0, joblib 1.6.0, matplotlib 3.10.9, scikit-learn 1.7.2).

### Fixed

- **Supplementary Table S8 was missing** from the earlier package. It is now in `supplementary/`
  (`S8_power_aggregation.csv` and the `S8` sheet of the workbook). Note that the `S8_*` files in
  `revision2_results/` are the revision-round internal numbering (regression and confounder
  checks) and have nothing to do with Table S8.

### Notes

- `CITATION.cff` now carries the article as `preferred-citation`; the DOI is added when the article
  is published.
- Commits after this tag touch documentation only, or belong to later development; `main` may run
  ahead of the paper.

## [0.1.1] — 2026-10-13

Consolidation release: the accelerated backend becomes the default path of the public
inference API, gains a second level of parallelism and deterministic seeding, and the
"first mile" (install → check environment → read a file → read a result) is filled in.

### Added

- **Permutation-level parallelism** (`n_jobs`) for the accelerated backend. Permutations
  are fanned out over a `fork` process pool whose children share the read-only CSR cache
  by copy-on-write; the workers call *serial* kernel twins
  (`_fused_matmul_serial_nb`, `_fused_attr_matmul_serial_nb`) so that process- and
  thread-level parallelism never stack. Falls back to the serial loop where `fork` is
  unavailable (Windows) and can be forced serial with `ASW_STCLQ_NO_FORK=1`.
- **Deterministic seeding.** `seed=` on `monte_carlo_test_global` /
  `monte_carlo_test_local`. Per-permutation seeds are drawn once in the parent
  (`SeedSequence.generate_state(n_permutations)`) and handed out by index, so serial and
  parallel runs are **bit-identical** and the p-values do not depend on the worker count.
- **`int32` neighbourhood indices** below `2**31` points (`default_index_dtype`),
  halving the index cache (Avon & Somerset: 570 MB → 285 MB).
- **`FastCLQv2(cache_weights=False)`** — index-only cache, for the memory-bound end of
  the trade-off; the spatial weights are recomputed from the coordinates during each
  traversal.
- **Pure-NumPy fallbacks** for `_attr_weight_csr_nb`, `_fused_matmul_nb` and
  `_fused_attr_matmul_nb`; without Numba the accelerated path stays usable instead of
  degrading to a Python double loop.
- **`asw_stclq.io`** — `load_table` (CSV / TSV / TXT / Parquet / GeoJSON, with column
  mapping, row filters and chunked reads), `load_npz`, `save_npz`, `from_arrays`,
  `infer_attribute_specs`, and zero-dependency GeoJSON output (`to_geojson`,
  `save_geojson`, `read_geojson_points`).
- **`asw_stclq.results`** — `classify` (attraction / repulsion / random from
  `p_attract` / `p_repel`), `global_to_dataframe`, `local_to_dataframe`.
- **Command line interface** `asw-stclq` (`python -m asw_stclq`): `--version`,
  `--selftest` (dependency check plus a small end-to-end run against the reference
  implementation), `doctor FILE` (scale/ρ/memory pre-flight on real data) and `gui`.
- **Scale observability** — `diagnostics.mean_neighbours`, `diagnostics.scale_diagnostics`
  and `diagnostics.cache_memory_bytes` / `FastCLQv2.cache_memory_bytes()`.
- **Documentation** — `docs/feasibility.md` (size limits, the ρ-at-`b` versus
  memory-at-`3b` distinction), `docs/performance.md` (measured parallelism and cache
  figures) and `docs/limitations.md` (platform and scale limits).
- **Continuous integration** — `.github/workflows/ci.yml`: pytest on Python 3.9–3.13,
  a Numba-free "minimal" job, a Windows job, a lint job, and a dedicated job asserting
  backend/reference agreement at `atol = 1e-10`.
- **`scripts/verify_parallelism.py`** — the script that produces the parallelism table in
  `docs/performance.md`, so the numbers shipped in the paper are reproducible.
- New tests: `test_parallel_consistency.py`, `test_fallback.py`, `test_io.py`,
  `test_results.py`, `test_cli.py`.

### Changed

- **`monte_carlo_test_global` / `monte_carlo_test_local` now use the accelerated backend
  by default** (`backend='auto'`). Previously `FastCLQv2` was reachable only from the
  examples and the benchmark script, so the speed-ups quoted in the documentation were
  not what a user got from the public API. `backend='reference'` restores the historical
  O(N²) path exactly; `backend='fast'` requires the accelerated engine and raises when it
  is not applicable (multi-period input).
- `monte_carlo_test_local` accepts `seed` (reference path).
- `export_results_to_csv` accepts both the `mc_gclq` and `observed_gclq` result keys;
  `export_results_to_geojson` added (local results only).
- The GUI inference page exposes `seed`, and the sidebar `n_jobs` control now documents
  its real scope (permutation loop only, p-values identical to serial, ignored on Windows).
- ρ estimation accepts `n_seeds=`, and `neighbourhood_fraction` no longer lets sampling
  noise decide whether a ρ warning fires near the threshold.
- Examples no longer quote hard-coded speed-ups; they point at
  `scripts/benchmark_scaling.py` and `scripts/verify_parallelism.py` and print the cache
  footprint of the case they run.
- Optional extra `io` (pyarrow) added for Parquet; `[all]` includes it.
- **Project title realigned with the SoftwareX submission title**
  ("asw_stclq: an open-source toolkit for the co-location quotient family with calibrated
  inference and scalable computation"), consistently across the README heading, the package
  description in `pyproject.toml`, `CITATION.cff` and the package docstring. No code, API
  or numerical behaviour changed.
- **Author metadata realigned with the manuscript.** The submitted manuscript is authored
  by Junqiang Wu, Xibo Wu, Dongping Liu and Sheng Li; this repository credits the two
  developers of the code, **Xibo Wu** and **Junqiang Wu**, in `pyproject.toml` and
  `CITATION.cff`, and the same two names are used in the MIT copyright line of `LICENSE`
  and `Licence.txt`. No code, API or numerical behaviour changed.

### Fixed

- **`n_jobs` was a dead parameter.** It was stored on the model and passed to
  `ASW_STCLQ(...)` by the GUI, but no code path consumed it — the "Parallel jobs" slider
  in the sidebar had no effect and users were told they were running in parallel while
  the permutation loop ran on a single core.
- The reference path of `monte_carlo_test_global` drew from the global NumPy RNG
  (`np.random.permutation`), so a "fixed seed" example was reproducible only by accident
  of the process starting fresh.

### Notes

- The default parallelism model is deliberately **not** additive: the accelerated engine
  keeps `prange` row parallelism inside a single permutation for the serial path, and
  swaps to process level parallelism only when `n_jobs > 1`. See
  `docs/performance.md` for the measured ratio under both baselines.
- No change to any estimator, to the p-value convention `(sum + 1) / (n + 1)`
  (Phipson–Smyth) or to the separation of `p_attract` / `p_repel`.

---

## [0.1.0] — 2026-09-23

Initial release.

### Added

- The co-location quotient family on one composable weight engine
  (`w_s · w_t · w_a · w_f`): GCLQ, LCLQ, GTWCLQ, FGWCLQ and the attribute-conditioned
  ASW-STCLQ, in single- and multi-period, global and local form.
- Four spatial kernels (`gaussian`, `box`, `inverse_distance`, `epanechnikov`), three
  temporal weight forms, four attribute kernels (continuous, categorical, ordinal, binary)
  and the fuzzy-membership component of Li et al. (2025).
- Calibrated **attribute-conditional permutation** inference, one- and two-tailed
  p-values, Bonferroni and Benjamini–Hochberg FDR correction, pseudo-confidence intervals.
- Proactive diagnostics: neighbourhood fraction ρ, attribute/type collinearity,
  minimum group size, and inert-parameter notes.
- Bandwidth selection: Silverman, Scott, cross-validation, maximum likelihood and kNN
  adaptive (`AttributeBandwidthSelector`, `optimize_spatial_bandwidth`,
  `optimize_attribute_bandwidths`).
- Accelerated backend `FastCLQv2` (KD-tree neighbourhood, CSR sparse cache, fused Numba
  kernel) and the independent GTWCLQ MATLAB port `GTWCLQMatlabPort`.
- scikit-learn interface (`fit` / `transform` / `fit_transform` / `predict` / `score`).
- Streamlit graphical front end (`app/`, five pages).
- Five runnable examples with a fixed seed and no external data; two bundled UK Police
  open datasets.

[1.0.0]: https://github.com/WuxbPy/asw_stclq/releases/tag/v1.0.0
[0.1.1]: https://github.com/WuxbPy/asw_stclq/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/WuxbPy/asw_stclq/releases/tag/v0.1.0
