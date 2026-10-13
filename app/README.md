# asw_stclq GUI

A Streamlit front end for the `asw_stclq` toolkit, aimed at social scientists who want to run a
calibrated spatio-temporal co-location analysis without writing Python. It is a thin presentation
layer: **every number comes from the library's public API**, and no estimator is reimplemented
here.

## Install and run

```bash
# from the repository root
pip install -e ".[gui]"
streamlit run app/streamlit_app.py
```

Streamlit prints a local URL (by default <http://localhost:8501>). Nothing is uploaded anywhere:
the app runs entirely in your process, on your machine.

If the package is not pip-installed, `app/common.py` inserts `../src` on `sys.path`, so
`streamlit run app/streamlit_app.py` also works straight from a clone.

## Pages

| Page | Purpose |
|---|---|
| **Home** | What the toolkit does, the bundled datasets, and the workflow. |
| **1 Data** | Bundled UK Police datasets or your own CSV; column mapping; per-attribute type and bandwidth; data-quality checks. |
| **2 Explore** | Point geometry, per-type counts, attribute distributions, the ρ–bandwidth curve, and attribute–type collinearity — *before* trusting a quotient. |
| **3 Analysis** | Single/multi-period × global/local; quotient matrix with heat map; point-level local quotients on a coordinate plot; CSV/PNG export. |
| **4 Inference** | Monte Carlo permutation p-values (attraction / repulsion / two-tailed), pseudo-confidence intervals, FDR or Bonferroni correction, and the calibrated conditional localisation test. |
| **5 Diagnostics & Export** | The full diagnostic report, spatial and attribute bandwidth selection, and export of matrices, point-level results, the prepared arrays (NPZ), run settings (JSON) and a run log (TXT). |

Model settings — bandwidth, spatial kernel, cutoff factor, temporal weight, the fuzzy shell, the
ρ ceiling, attribute weighting and parallelism — live in the **sidebar on every page**, so a
change made on one page applies everywhere. They are mirrored into `st.session_state["model_cfg"]`.

## Design notes

- **Guard-rails stay on.** `ASW_STCLQ` is constructed with `diagnostics=True` and
  `verbose=False`; diagnostics surface as a coloured banner on the Analysis page and as a full
  table on the Diagnostics page. Suppressing them would let a bandwidth that compresses the whole
  matrix towards 1 pass as "no co-location".
- **Diagnostics are rendered, not swallowed.** The analysis entry points emit `UserWarning`s,
  which Streamlit would send to the server console. `common.capture_warnings` collects them and
  the Analysis page shows them inline.
- **Multi-period argument order.** The library signature is
  `(coords, types, attributes, time_periods, bandwidth)` — the time periods come *before* the
  bandwidth. `common.run_analysis` encapsulates this so the pages cannot get it wrong.
- **Type labels.** `prepare_asw_stclq_data` re-labels types to 1-based consecutive integers, so
  the app keeps its own `type_labels` mapping and shows the original category names everywhere.
- **Caching.** Dataset loading is memoised with `st.cache_data`; analyses are **not** cached, so a
  parameter change is always recomputed.

## Coordinate plots

The maps are **basemap-free** longitude/latitude scatters drawn with matplotlib: plain decimal
degree axes, no tile service, no third-party map SDK and no national-border geometry. If a real
basemap is ever needed, use a compliant provider (Tencent Maps, AMap, Baidu Maps or the NASG
Tianditu service) — do not wire in Google Maps, Apple Maps, Bing (overseas), Mapbox or
OpenStreetMap tiles.

## Caveat on the bundled data

Neither bundled UK Police dataset supplies genuine attribute fields, so `severity`, `time_of_day`
and `area_type` are **constructed**. Results computed on them demonstrate the workflow,
diagnostics and performance only, and are **not** substantive empirical findings. The app says so
on the landing page.

## Extending

`_api_notes.md` next to this file records the exact signatures and return keys of every public
entry point the GUI touches. Update it whenever the library API changes — it is the contract
between `src/` and `app/`.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: asw_stclq` | Run `streamlit run app/streamlit_app.py` from the repository root, or `pip install -e .`. |
| `ModuleNotFoundError: streamlit` | `pip install -e ".[gui]"`. |
| First run is slow | Numba compiles the kernels on first use (`cache=True`); later runs reuse the cache. |
| A page shows "No dataset prepared yet" | Session state is per browser session; prepare the dataset on the **Data** page after a restart. |
