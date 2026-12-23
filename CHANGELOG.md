# Changelog

All notable changes to `asw_stclq` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Versions correspond to git tags on
<https://github.com/WuxbPy/asw_stclq>, which is the permanent, citable location of
the code; `CITATION.cff` records the preferred citation.

---

## [1.0.2] — 2026-12-23

Revision release accompanying the second-revision manuscript (SOFTX-D-26-01444, revision
R2). The estimator's marginal-share convention is tightened to the finite-sample form
used by the reference implementations; point estimates move by at most 0.18 % (fourth
decimal and beyond) and every permutation p-value is numerically unchanged. The
observed-attribute example now uses the manuscript's 1,999 permutations by default, and
the new comparison scripts/results accompany the response to the reviewers.

### Changed

- **Finite-sample marginal shares `p_{B|A}`.** The denominator now uses
  `p_{B|A} = (N_B − 1[A = B])/(N − 1)` in `core.py` and `fast.py` (the same convention as
  Leslie and Kronenfeld, `sfdep` and ArcGIS Pro), replacing `p_B = N_B/N`. With unit
  weights over all `j ≠ i` the quotient equals 1 in every cell, so setting any weight
  component to 1 now degenerates *exactly* to the corresponding family member, and
  `Σ_B CLQ_AB p_{B|A} = 1` holds for any non-negative weight matrix. The large-sample
  form `p_B = N_B/N` of the companion paper [1, Eq. (10)] differs by
  `N/(N−1)` off the diagonal and by at most 1.5×10⁻⁴ relative on the Avon same-type
  cells; reported values are unchanged at the reported precision and permutation
  p-values are identical because `p_{B|A}` is fixed under both permutation schemes.
- **Tests and worked example** updated to the finite-sample convention
  (`tests/test_reference_definitions.py`, `tests/test_core.py`, `tests/test_fuzzy.py`,
  `tests/test_spatial_kernels.py`, `docs/worked_example.md`); the hand-checkable
  example now uses the 3×3 share matrix and the normalization identity is checked as
  `Σ_B CLQ_AB p_{B|A}`.
- **`examples/06_real_attributes_chicago.py`** accepts `--perms` and defaults to 1,999
  permutations (the manuscript value; previously 49); it prints the definition of Δ.
  Fig. 4 (`scripts/make_figures.py`) is regenerated with the 1,999-permutation label
  (`p < 0.001`). `examples/01` and `05` print the normalization identity with `p_{B|A}`.
- **`scripts/cutoff_sensitivity.py`** uses the finite-sample share in its reference
  matrix.

### Added

- **Matched cross-implementation timing** (`scripts/benchmark_external_timing.py`,
  `docs/external_timing.json`): `asw_stclq` and `pySTCLQ` measured on the same
  96-vCPU host and configuration for the Table 4 permutation-test row.
- **Identical-weight `sfdep` comparison** (`scripts/sfdep_identical_weights.py`,
  `scripts/sfdep_local_compare.R`, `scripts/sfdep_compare_summary.py`,
  `docs/sfdep_compare/`): with the toolkit's own neighbour list and weights exported to
  `sfdep::local_colocation()`, the two packages agree pointwise to a maximum relative
  difference of 5.9×10⁻¹⁵ across all 16 ordered type pairs under `p_{B|A}`.
- **Chicago permutation record** (`scripts/chicago_permutations.py`,
  `docs/chicago_delta.json`): 1,999 attribute-conditional permutations, Δ = +0.2058
  (weighting off) and +0.3143 (on), 0 of 1,999 exceeding the observed contrast
  (`p < 0.001`, floor 0.0005).

---

## [1.0.1] — 2026-12-04

Revision release accompanying the revised manuscript (SOFTX-D-26-01444, revision R1). No
estimator changes: every number reported in the paper is produced by the same kernels as the
previous release. What is new is the **evidence** behind the numbers — calibration, kernel
truncation, repeated measurement and an example on genuinely observed attributes — plus
corrections to two claims in the documentation that the review showed to be wrong.

> **Version numbering.** The repository already carries a `v1.0.0` tag (2026-11-30), the
> release of record for the IJGI paper, whose reproduction material lived on `main` before
> this revision. This release continues that tag lineage as `v1.0.1` rather than opening a
> `0.1.x` tag that would sort *below* `v1.0.0` on the releases page. The package metadata
> (`pyproject.toml`, `CITATION.cff`, `__version__`), the manuscript metadata table and the
> research-data statement all read `1.0.1`, so the tag, the installed version and the paper
> agree.

### Added

- **`docs/calibration.md`** and **`docs/calibration/calibration_results.{md,json}`** — the
  Type I / power study behind the calibration claim: 200 replications × 499 permutations
  with Wilson intervals, comparing group-label permutation against attribute-conditional
  permutation under attribute weighting.
- **`docs/cutoff_results.{md,json}`** — kernel-truncation sensitivity: how far the
  neighbourhood can be cut before kappa-bar and the CLQ estimates stop being stable.
- **`docs/worked_example.md`** — one CLQ followed through the arithmetic by hand, so a
  reader can check a single value without running the code.
- **`docs/parallelism_repeats.{md,json}`** and **`docs/scaling_repeats.json`** — repeated
  timings, so the speed-up figures carry a dispersion rather than a single run.
- **`examples/06_real_attributes_chicago.py`** — the toolkit on observed attributes
  (Chicago crime, 20,000-record subset) rather than synthetic ones.
- **`data/chicago/`** — the fixed-seed 100,000-record subset, its provenance record and
  `scripts/make_chicago_subset.py` (public-domain source, no redistribution restriction).
- **`figures/fig4_chicago.{png,pdf}`** — the figure for the observed-attribute example,
  and `scripts/make_figures.py` to redraw it.
- **`scripts/calibration_validation.py`**, **`scripts/cutoff_sensitivity.py`** — the
  scripts that regenerate the calibration and truncation reports.
- **`tests/test_reference_definitions.py`**, **`tests/test_gtwclq_against_published.py`** —
  reference values checked against the definitions and against the published GTWCLQ
  worked example.

### Changed

- **Type I error figures corrected.** The README claimed the conventional test reaches
  0.30 and calibration restores it to 0.02. The published study [1] reports **0.145–0.175 →
  0.015–0.050** (200 replications, 499 permutations, nominal 0.05); the self-test in this
  repository measures 0.225/0.215 → 0.060/0.055 on its smaller design, consistent with [1]
  within Monte Carlo uncertainty. The 0.30/0.02 pair is withdrawn.
- **`sfdep` capability description corrected.** 0.2.5 already provides
  `global_colocation()`, `pairwise_colocation()` and `local_colocation()` with simulated
  p-values; what it does not provide is temporal, fuzzy or attribute-similarity weights,
  directional tails, or correction across the K² cells of a pairwise matrix. Earlier
  text saying it offered "only the classical global CLQ" was wrong.
- **Timing claims restated on two axes.** 18.8× is the single-run wall-clock ratio; 38.0×
  is the ratio against a single-threaded inner loop. The previously quoted 29.6× is
  withdrawn. `docs/performance.md` §6, `docs/parallelism_repeats.md` and Table 4 of the
  paper now report both axes, and cells with no measurement say "not measured".
- **Documentation map** now points at the calibration, truncation, worked-example and
  repeated-timing documents, and at `examples/06`.

### Fixed

- `conditional_localization_test` is exported from the public API (`asw_stclq.__all__`).

---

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

[1.0.2]: https://github.com/WuxbPy/asw_stclq/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/WuxbPy/asw_stclq/compare/v1.0.0...v1.0.1
[0.1.1]: https://github.com/WuxbPy/asw_stclq/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/WuxbPy/asw_stclq/releases/tag/v0.1.0
