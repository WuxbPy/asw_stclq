# API contract notes for the GUI

Cheat sheet of every public entry point the Streamlit app touches. Kept next to the app so a
maintainer can re-check the contract quickly instead of re-reading `core.py`.

## Quick start

```
pip install -e ".[gui]"
streamlit run app/streamlit_app.py
```

## Session-state contract

The pages communicate **only** through `st.session_state`. Keys owned by this app:

| Key | Type | Written by | Meaning |
|---|---|---|---|
| `df` | `pd.DataFrame` | 1 Data | raw table as loaded |
| `dataset_label` | `str` | 1 Data | provenance string shown in headers/exports |
| `mapping` | `dict` | 1 Data | `lon`/`lat`/`type`/`time`/`attrs` column names |
| `attr_specs_cfg` | `list[dict]` | 1 Data | `{name, type, bandwidth}` per attribute column |
| `prepared` | `dict` | 1 Data | `coords`, `types`, `attributes`, `time_periods`, `type_names` |
| `model_cfg` | `dict` | sidebar on every page | kernel / cutoff / temporal / fuzzy / bandwidth / n_jobs |
| `result_global` | `dict` | 3 Analysis | return value of a global analysis |
| `result_local` | `dict` | 3 Analysis | return value of a local analysis |
| `inference` | `dict` | 4 Inference | Monte Carlo / conditional test output |
| `diagnostics` | `list[DiagnosticResult]` | 3/5 | diagnostics of the last run |

## `ASW_STCLQ.__init__`

```python
ASW_STCLQ(attribute_specs, spatial_kernel='gaussian', temporal_weight_type='inverse_dt',
          temporal_bandwidth=1.0, spatial_cutoff_factor=3.0, fuzzy_outer_bandwidth=None,
          n_jobs=-1, use_attribute_weights=True, chunk_size=10000, max_memory_gb=2.0,
          verbose=True, diagnostics=True, rho_max=0.01)
```
* `spatial_kernel` accepts a `str` **or** a `KernelType`; anything else raises `ValueError`.
* `fuzzy_outer_bandwidth=None` (default) is bit-for-bit identical to the non-fuzzy engine.
* The GUI always constructs models with `verbose=False` so the console stays clean.

## Data preparation

```python
coords, types, attributes[, time_periods] = prepare_asw_stclq_data(
    df, lon_col, lat_col, type_col, attr_cols, time_col=None)
```
* `types` are re-labelled to **1-based consecutive integers**; non-integer labels are mapped in
  sorted order. The GUI therefore cannot recover the original labels from `types` alone and
  keeps its own `type_names` list.
* `time_periods` is returned **only** when `time_col` is given.

```python
specs = create_attribute_specs_from_df(df, attr_cols, attr_types)   # attr_types: list[str]
ASW_STCLQ(attribute_specs=specs, ...)
```
* `AttributeSpec(name, type, bandwidth=None, categories=None, ordinal_range=None)`
* `AttributeType`: `CONTINUOUS | CATEGORICAL | ORDINAL | BINARY`

## Analysis entry points

All take `(coords, types, attributes, ..., bandwidth)` and return a plain `dict`.

| Method | Extra positional arg | Result keys |
|---|---|---|
| `single_period_global_asw_stclq` | — | `mc_gclq (K,K)`, `type_names`, `n_points`, `n_types`, `bandwidth` |
| `single_period_local_asw_stclq` | — | `mc_lclq (n,K,K)`, `coords`, `types`, `attributes`, `bandwidth` |
| `multi_period_global_asw_stclq` | `time_periods` **before** `bandwidth` | `mc_gclq (K,K)`, `type_names`, `period_names`, `n_points`, `n_types`, `n_periods`, `bandwidth` |
| `multi_period_local_asw_stclq` | `time_periods` **before** `bandwidth` | `mc_lclq (n,K,K)`, `coords`, `types`, `attributes`, `time_periods`, `bandwidth`, `n_periods` |

> Note the argument order: for the multi-period methods it is
> `(coords, types, attributes, time_periods, bandwidth)` — **not** `(..., bandwidth, time_periods)`.

`mc_lclq[i, source_type, target_type]` is the local quotient of point `i` of type
`source_type` towards `target_type` (both **0-based** internal indices).

## Inference

```python
monte_carlo_test_global(coords, types, attributes, bandwidth,
                        n_permutations=999, time_periods=None, alpha=0.05)
monte_carlo_test_local (coords, types, attributes, bandwidth,
                        n_permutations=99,  time_periods=None, alpha=0.05)
```
Both return: `observed_gclq`/`observed_lclq`, `p_values` (= one-tailed attract, uncorrected),
`significant`, `p_attract`, `p_repel`, `p_two_sided`, `p_attract_bonferroni`, `p_attract_fdr`,
(`p_two_sided_fdr` for the global variant), `significant_bonferroni`, `significant_fdr`,
`n_tests`, `alpha`, `n_permutations`, and — global only — `pseudo_ci_lower`, `pseudo_ci_upper`.

```python
conditional_localization_test(model, coords, types, attributes, bandwidth,
                              src_type, tgt_type, z_index=0, z_range=(7.0, 10.0),
                              n_permutations=499, permute='attribute', seed=0)
```
Returns `diff_obs`, `p_value`, `mean_in`, `mean_out`, `n_in`, `n_out`, `permute`, `n_permutations`.
`permute='attribute'` is the calibrated test; `'label'` is the naive comparison. Returns all-NaN
with `p_value=np.nan` when either side of the split has fewer than 5 points.

```python
oracle_subgroup_analysis(attribute_specs, coords, types, attributes, bandwidth,
                         src_type, tgt_type, z_index=0, z_range=(7.0, 10.0),
                         n_permutations=199, seed=0)
```

## Diagnostics

```python
run_diagnostics(coords, types, attributes=None, attribute_specs=None, bandwidth=None,
                use_attribute_weights=True, temporal_weight_type='inverse_dt',
                spatial_cutoff_factor=3.0, spatial_kernel='gaussian',
                fuzzy_outer_bandwidth=None, rho_max=DEFAULT_RHO_MAX,
                min_group_size=30, sample=..., seed=0) -> list[DiagnosticResult]
format_report(results, only_problems=True) -> str
```
* `DiagnosticResult(name, severity, message, value, threshold, details)` with
  `severity in {'info','warning','error'}` and a convenient `.is_problem`.
* With `fuzzy_outer_bandwidth` set, ρ is evaluated at `d2` (the bounded support), not at the
  core bandwidth.
* `run_diagnostics` itself never warns; the analysis entry points turn problems into
  `warnings.warn`. The GUI calls `run_diagnostics` directly and renders the table.

`bandwidth_scale_curve(coords, bandwidths, sample=..., seed=0) -> np.ndarray` —
**not** re-exported from the package root; import it from `asw_stclq.diagnostics`.

Also re-exported: `neighbourhood_fraction`, `check_bandwidth_scale`, `check_attribute_collinearity`,
`check_group_sizes`, `check_inert_parameters`, `check_fuzzy_bandwidth`, `fuzzy_membership`,
`fuzzy_bandwidth_rule_of_thumb`, `DEFAULT_RHO_MAX`.

## Bandwidth selection

```python
AttributeBandwidthSelector.silverman_rule(data) -> float
AttributeBandwidthSelector.scott_rule(data) -> float
AttributeBandwidthSelector.cross_validation(data, ...) -> float
AttributeBandwidthSelector.maximum_likelihood(data, ...) -> float
AttributeBandwidthSelector.adaptive_bandwidth(data, ...) -> float
AttributeBandwidthSelector.select_bandwidth(data, attr_type, method='auto', return_details=False)
model.optimize_spatial_bandwidth(coords, types, attributes, method='auto',
                                 min_bw=1000, max_bw=500000, n_candidates=20)
    -> {'optimal_bandwidth', 'method', 'mean_nnd'}
model.optimize_attribute_bandwidths(attributes, method='auto', return_details=False)
```

## Export

```python
model.export_results_to_csv(results, output_path, analysis_type='global'|'local')
model.summary_report(results, analysis_type='global') -> str
```
`export_results_to_csv` **prints** to stdout and returns `None`; the GUI reads the file back for
the download button instead of relying on the return value.

## Coordinate plots

The app draws **basemap-free** longitude/latitude scatters with matplotlib: no tile service, no
third-party map SDK and no national-border geometry is bundled or fetched. Adding a real basemap
would require a compliant provider (Tencent Maps / AMap / Baidu Maps / NASG Tianditu); do not
wire in Google Maps, Apple Maps, Bing (overseas), Mapbox or OpenStreetMap tiles.
