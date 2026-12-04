# Example datasets

These are the two real datasets used in the illustrative examples (Section 3 of the
accompanying paper).

## Source and licence

Both datasets are derived from **UK Police open data** (<https://data.police.uk/>),
published under the Open Government Licence v3.0. They are redistributed here in a
processed form purely to make the examples and figures reproducible.

| Region                         | Records (all periods) | Periods | Points used in the paper         |
| ------------------------------ | --------------------- | ------- | -------------------------------- |
| City of London Police          | 15,776                | 12      | 7,902 (first six periods merged) |
| Avon and Somerset Constabulary | 139,001               | 12      | 139,001                          |

The `type_id` field is the crime category. Four categories are used:

| `type_id` | Category      |
| --------- | ------------- |
| 1         | Burglary      |
| 2         | Robbery       |
| 3         | Theft         |
| 4         | Vehicle Crime |

## Files

For each region `<region>` in
`{City_of_London_Police, Avon_and_Somerset_Constabulary}`:

| File                          | Contents                                                     |
| ----------------------------- | ------------------------------------------------------------ |
| `<region>_asw_stclq_data.csv` | Processed point records: `longitude`, `latitude`, `type_id`, `severity`, `time_of_day`, `area_type`, `period_id` |
| `<region>_asw_stclq_data.npz` | The same arrays in NumPy `.npz` form, for fast loading       |
| `<region>_type_mapping.csv`   | `type_id` -> category name and count                         |
| `<region>_metadata.json`      | Provenance, bounding box, period/type/attribute counts       |

## Important caveat on the attribute variables

Neither UK Police dataset supplies genuine attribute fields, so the `severity`,
`time_of_day` and `area_type` columns are **constructed**. Results computed on these
datasets therefore demonstrate the **workflow, diagnostics and performance only, and are
not substantive empirical inferences**. End-to-end validation on real attribute data is
left to future work.

## Reproducing the figures

From the repository root:

```bash
pip install -e ".[dev,plot]"

python scripts/make_fig1_architecture.py     # Figure 1
python scripts/make_fig2_example.py          # Figure 2 + figures/fig2_example_data.csv
python scripts/benchmark_scaling.py          # figures/fig3_scaling_data.csv (slow)
python scripts/make_fig3_performance.py      # Figure 3
python scripts/make_figures.py               # Figure 4 (Chicago), plus a redrawn Figure 1
```

`scripts/make_figures.py` draws Figure 4 from the local-contrast numbers reported by
`examples/06_real_attributes_chicago.py` (20,000-record subset, b = 500 m, 49
permutations, seed 2026); re-run that example first if you change the subset or
the seed, and update the two constants in `fig4()` accordingly.

All figures are written to `figures/`. `make_fig3_performance.py` reads only the saved
`figures/fig3_scaling_data.csv`, so the figure can be restyled without re-running the
benchmark.
