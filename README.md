# asw_stclq: an open-source toolkit for the co-location quotient family with calibrated inference and scalable computation

A unified open-source implementation of the co-location quotient (CLQ) family, with an
attribute-conditioned extension and **calibrated statistical inference**, plus an
accelerated backend built on a sparse neighbourhood cache and a fused Numba kernel.
The toolkit is named **ASW-STCLQ** (Attribute-Similarity-Weighted Spatiotemporal
Co-location Quotient) and is designed for socio-spatial analysis in the social
sciences (crime geography, public health, housing and urban renewal, economic
geography); its computational core is domain-independent.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## What problem does this toolkit solve?

The co-location quotient measures the **strength of spatial association between point
events of different types**; it is widely used in crime geography, ecology, economic
geography and the geosciences. Existing implementations leave three gaps:

| Gap | Status quo | This toolkit |
|---|---|---|
| **Incomplete coverage** | `sfdep` (R) covers the spatial members — global CLQ, pairwise CLQs, and the local indicator with simulated p-values — but not temporal, fuzzy or attribute-similarity weights; the MATLAB original is closed-source and needs $O(N^2)$ memory | **The CLQ family**: GCLQ / LCLQ / GTWCLQ / FGWCLQ / ASW-STCLQ on one composable weight engine |
| **Inference does not reach the family** | `sfdep` and ArcGIS Pro do permute for their global and local quotients, but neither can test attribute-conditioned members; `sfdep` reports the smaller tail and applies no correction across the $K^2$ cells of a pairwise matrix | One-tailed permutation tests + Bonferroni + **FDR** across the whole matrix |
| **Invalid tests** | Under attribute weighting, the customary "group-label permutation" reaches a Type I error rate of **0.145–0.175** at the nominal 0.05 level | **Calibrated attribute-conditional permutation**, restoring it to **0.015–0.050** with no loss of power |

---

## Installation

```bash
# Minimal installation (core estimators and statistical inference)
pip install asw_stclq

# With the accelerated backend (strongly recommended for permutation tests;
# see docs/performance.md for the measured figures and the two parallelism axes)
pip install "asw_stclq[fast]"

# Parquet input, on top of the CSV / TSV / GeoJSON / NPZ support that needs nothing extra
pip install "asw_stclq[io]"

# With the interactive GUI (Streamlit)
pip install "asw_stclq[gui]"

# Everything commonly needed in one go
pip install "asw_stclq[all]"
```

From source:

```bash
git clone https://github.com/WuxbPy/asw_stclq
cd asw_stclq
pip install -e ".[dev]"
pytest

# launch the GUI from the repository root
pip install -e ".[gui]"
streamlit run app/streamlit_app.py
```

### Check the environment first

After installing, one command tells you whether the accelerated backend, the GUI and the
optional extras are actually usable on your machine, and runs a small end-to-end case
against the reference implementation:

```bash
asw-stclq --selftest          # or: python -m asw_stclq --selftest
asw-stclq --version
asw-stclq doctor data.npz     # ρ, k̄, memory and warning pre-flight on your own file
asw-stclq gui                 # same as streamlit run app/streamlit_app.py
```

`doctor` reports the ρ criterion, the mean neighbourhood size and the cache footprint
*before* anything large is allocated — the numbers explained in
[`docs/feasibility.md`](docs/feasibility.md).

---

## Graphical interface (no Python required)

For users who would rather not write code, the repository ships a **Streamlit** front end in
[`app/`](app/). It is a thin presentation layer over the same public API — no estimator is
reimplemented — and it keeps the diagnostic guard-rails on by default.

```bash
pip install -e ".[gui]"
streamlit run app/streamlit_app.py
```

| Page | Purpose |
|---|---|
| **Data** | Bundled UK Police datasets or your own CSV; longitude / latitude / type / attribute / time column mapping; per-attribute type and bandwidth; data-quality checks. |
| **Explore** | Point geometry, per-type counts, attribute distributions, the ρ–bandwidth curve, and attribute–type collinearity — the checks to run *before* trusting a quotient. |
| **Analysis** | Single/multi-period × global/local; the quotient matrix with a divergence-centred heat map; point-level local quotients on a coordinate plot; CSV and PNG export. |
| **Inference** | Monte Carlo permutation p-values (attraction / repulsion / two-tailed), pseudo-confidence intervals, FDR or Bonferroni correction, and the calibrated conditional localisation test. |
| **Diagnostics & Export** | The full diagnostic report, automatic spatial and attribute bandwidth selection, and export of matrices, point-level results, the prepared arrays (NPZ), run settings (JSON) and a run log (TXT). |

Model settings (bandwidth, spatial kernel, cutoff factor, temporal weight, fuzzy shell, ρ
ceiling, attribute weighting, parallelism) live in the sidebar on **every** page, so a change
made on one page applies throughout. See [`app/README.md`](app/README.md) for design notes, the
coordinate-plot policy (basemap-free; no third-party tile service) and troubleshooting.

---

## Thirty-second quick start

```python
import numpy as np
from asw_stclq import ASW_STCLQ, AttributeSpec, AttributeType

specs = [
    AttributeSpec("severity",    AttributeType.CONTINUOUS, bandwidth=0.17),
    AttributeSpec("time_of_day", AttributeType.CATEGORICAL),
    AttributeSpec("area_type",   AttributeType.CATEGORICAL),
]

model = ASW_STCLQ(attribute_specs=specs,
              spatial_kernel="gaussian",    # or "box" / "inverse_distance" / "epanechnikov"
              spatial_cutoff_factor=3.0,    # cutoff factor (Gaussian and inverse-distance only)
              n_jobs=-1)

res = model.single_period_global_asw_stclq(coords, types, attributes,
                                       bandwidth=500.0)      # metres
print(res["mc_gclq"])                 # the K x K CLQ matrix
print(model.summary_report(res, "global"))
```

---

## Scale, memory and parallelism

**Memory, not running time, is the binding constraint of this method.** The methodology
requires the neighbourhood fraction $\rho=\bar k(b)/N \lesssim 0.01$, and the accelerated
backend caches one entry per neighbouring pair, so

$$\mathrm{nnz} = N\bar k = \rho N^{2}.$$

Holding $\rho$ fixed makes the pair count grow *quadratically* with $N$, which is why a
larger dataset also needs a smaller bandwidth:

| $N$ | $\rho$ | $\bar k$ | nnz | verdict |
|---|---|---|---|---|
| $10^5$ | $10^{-4}$ | 10 | $10^6$ | good |
| $10^6$ | $10^{-4}$ | 100 | $10^8$ | good |
| $10^7$ | $10^{-4}$ | 1,000 | $10^{10}$ | needs streaming (not implemented) |

> **The trap that costs a factor of several.** $\rho$ counts pairs within the bandwidth
> $b$, but the cache allocates every pair out to the **truncation radius**
> `spatial_cutoff_factor * b` (default $3b$). Measured on the bundled Avon & Somerset data
> at $b=100$ m: $\bar k(b)=142.6$ but $\bar k(3b)=512.6$ — the cache is **3.6× larger than
> ρ suggests**. The full derivation, a byte-per-nnz table and worked examples are in
> [`docs/feasibility.md`](docs/feasibility.md).

Find your own numbers before allocating anything:

```python
from asw_stclq import scale_diagnostics

d = scale_diagnostics(coords, bandwidth=100.0)
print(d["rho"], d["nnz"], d["bytes_total"] / 1e9, "GB")
# run this first: it is O(N k̄), not O(N²)
```

**Two parallelism axes, and they do not stack.** By default the accelerated backend
parallelises *inside* one permutation (`prange` over CSR rows). Passing `n_jobs > 1` moves
the parallelism *across* permutations using forked worker processes that share the
read-only cache by copy-on-write; the workers then run serial kernels, so the two
mechanisms never stack. Measured on 139k points: process parallelism reaches 2.6× (label)
and 4.7× (attribute) over a single-threaded run, but is **level with the default** on a
many-core machine, which already saturates the stream. Its real value is that the p-values
are **bit-identical** whatever the worker count — plus full speed on constrained
allocations. Full tables, both baselines and the interpretation:
[`docs/performance.md`](docs/performance.md).

```python
# Reproducible, and independent of n_jobs and of the machine's core count
sig = model.monte_carlo_test_global(coords, types, attrs, bandwidth=500.0,
                                    n_permutations=999, seed=2026, n_jobs=-1)

from asw_stclq import classify
print(classify(sig["mc_gclq"], sig["p_attract"], sig["p_repel"]))   # -> a labelled matrix
```

`FastCLQv2(cache_weights=False)` keeps only the index cache and recomputes the spatial
weights during each traversal — 8 instead of 16 bytes per non-zero. Use it when memory
bites harder than time.

---

## Documentation map

| What you want to do | Where to look |
|---|---|
| Get a global analysis running quickly | [`examples/01_quickstart.py`](examples/01_quickstart.py) |
| Run significance tests and multiple-testing correction | [`examples/02_permutation_test.py`](examples/02_permutation_test.py) |
| Test "under which attribute conditions co-location occurs" | [`examples/03_calibrated_conditional_test.py`](examples/03_calibrated_conditional_test.py) |
| Accelerate permutation tests on large data | [`examples/04_accelerated_backend.py`](examples/04_accelerated_backend.py) |
| Fuzzy neighbourhoods and the FGWCLQ variant | [`examples/05_fgwclq_fuzzy.py`](examples/05_fgwclq_fuzzy.py) |
| Run the toolkit on genuinely observed attributes | [`examples/06_real_attributes_chicago.py`](examples/06_real_attributes_chicago.py) |
| Run everything without writing Python | [`app/`](app/) (Streamlit GUI) |
| Check whether your data fits, and what it will cost | [`docs/feasibility.md`](docs/feasibility.md) |
| See how much the conventional test over-rejects, and what calibration restores | [`docs/calibration.md`](docs/calibration.md), [`docs/calibration/calibration_results.md`](docs/calibration/calibration_results.md) |
| Decide how far to truncate the kernel, and what that costs in $\bar\kappa$ | [`docs/cutoff_results.md`](docs/cutoff_results.md) |
| Follow one number through the arithmetic by hand | [`docs/worked_example.md`](docs/worked_example.md) |
| Understand the measured speed-ups and both baselines | [`docs/performance.md`](docs/performance.md), [`docs/parallelism_repeats.md`](docs/parallelism_repeats.md) |
| Check the matched-host timings behind the comparison table | [`docs/external_timing.json`](docs/external_timing.json) |
| Compare the local quotient with `sfdep` under identical weights | [`docs/sfdep_compare/summary.json`](docs/sfdep_compare/summary.json), [`scripts/sfdep_identical_weights.py`](scripts/sfdep_identical_weights.py), [`scripts/sfdep_local_compare.R`](scripts/sfdep_local_compare.R) |
| Reproduce the observed-attribute contrast Δ and its permutation p-value | [`docs/chicago_delta.json`](docs/chicago_delta.json), [`scripts/chicago_permutations.py`](scripts/chicago_permutations.py) |
| Know what the tool deliberately does not do | [`docs/limitations.md`](docs/limitations.md) |
| See what changed between releases | [`CHANGELOG.md`](CHANGELOG.md) |
| Read CSV / Parquet / GeoJSON / NPZ without writing a parser | [`src/asw_stclq/io.py`](src/asw_stclq/io.py) |
| Example datasets (provenance, licence, fields) | [`data/README.md`](data/README.md) |
| Regenerate the paper's figures | [`scripts/`](scripts/) |

---

## Repository layout

```
asw_stclq_en/
├── src/asw_stclq/     # the package: core, fast, conditional, diagnostics, fuzzy, gtwclq
├── app/               # Streamlit GUI (five pages + shared helpers)
├── tests/             # test suite (kernel + spatial kernels, fuzzy, inference, diagnostics, backend, public API, GUI smoke)
├── examples/          # six runnable examples (fixed seed; 06 uses the bundled Chicago subset)
├── data/              # the two example datasets (see data/README.md)
├── figures/           # paper figures (png/pdf) and the data behind them (csv)
└── scripts/           # figure generation and the scaling benchmark
```

---

## Supported statistics

All family members share a single engine; they differ only in which weight components
are enabled — setting a component to 1 degenerates to the corresponding member. The
marginal share in the denominator is taken over the $N-1$ other points,
$p_{B\mid A} = (N_B - \mathbf{1}[A=B])/(N-1)$ (the finite-sample convention of Leslie
and Kronenfeld, `sfdep` and ArcGIS Pro), so the identity
$\sum_B \mathrm{CLQ}_{AB}\,p_{B\mid A} = 1$ and the degeneration hold exactly; see
[`docs/worked_example.md`](docs/worked_example.md).

| Statistic | Spatial | Temporal | Attribute similarity | Fuzzy membership |
|---|:--:|:--:|:--:|:--:|
| **GCLQ** (global) | ✓ | | | |
| **LCLQ** (local) | ✓ | | | |
| **GTWCLQ** | ✓ | ✓ | | |
| **FGWCLQ** | ✓ | | | ✓ |
| **ASW-STCLQ** | ✓ | ✓ | ✓ | |

> **FGWCLQ** (Fuzzy Geographically Weighted Colocation Quotient) is a re-implementation on
> the same engine of the method of Li et al. (2025), *ISPRS Int. J. Geo-Inf.* 14(8), 296
> ([doi:10.3390/ijgi14080296](https://doi.org/10.3390/ijgi14080296)). The fuzzy component
> $w_f$ replaces the hard distance cutoff with a piecewise-linear membership on the soft
> interval $[d_1,d_2]$, so that the pair weight is the fuzzy geographically weighted
> $\mathrm{FGW}=U(d)\,W(d)$; FGWCLQ is therefore the `w_s * w_f` member of this engine. Enable
> it with `ASW_STCLQ(..., fuzzy_outer_bandwidth=d2)`, where the core bandwidth $d_1$ is the
> `bandwidth` argument of the analysis call. Left at the default `None`, the engine is
> bit-for-bit the non-fuzzy one. See [`examples/05_fgwclq_fuzzy.py`](examples/05_fgwclq_fuzzy.py).
>
> Note that $U(d)\,W(d)$ differs from $W(d)$ only where the base kernel still carries weight
> beyond $d_1$. With the Gaussian or inverse-distance kernel the membership carves a soft
> boundary out of the tail, so FGWCLQ is a genuine extension; with the **box or Epanechnikov**
> kernel, which is *already* exactly zero beyond $d_1$, the membership is inert and the fuzzy
> and crisp matrices coincide for every $d_2 > d_1$. That follows from the definition, not
> from an implementation choice.

### Spatial kernels

`spatial_kernel` selects the kernel of the core region and is honoured by **every**
computation path (reference, Numba-accelerated and sparse-cache backends):

| Kernel | Weight for $d \le b$ | Support | Truncation radius |
|---|---|---|---|
| `gaussian` (default) | $\exp(-\tfrac{1}{2}(d/b)^2)$ | unbounded | `spatial_cutoff_factor * b` |
| `box` | $1$ | bounded at $b$ | $b$ (exact) |
| `inverse_distance` | $1/(d+\epsilon)$ | unbounded | `spatial_cutoff_factor * b` |
| `epanechnikov` | $\tfrac{3}{4}(1-(d/b)^2)$ | bounded at $b$ | $b$ (exact) |

The two bounded-support kernels are exactly zero beyond the bandwidth, so their truncation
radius is the bandwidth itself and `spatial_cutoff_factor` is not read — the diagnostics
report this as an inert parameter. An unrecognised kernel name raises `ValueError` rather
than silently falling back to the Gaussian kernel.

---

## Before you start: two caveats that can change your conclusions

### (1) Always report the neighbourhood fraction ρ alongside your results

$$\rho = \frac{\bar{k}(b_s)}{N}$$

that is, "the share of all points that a typical neighbourhood captures on average".
When ρ is non-negligible, the co-location quotient is **mechanically compressed towards
1**, producing a spurious "no co-location" conclusion — regardless of whether structure
actually exists in the data.

This toolkit recommends $\rho \lesssim 0.01$. When that criterion is unattainable
(small scale, strong clustering, or coordinates snapped to streets), report ρ honestly
and **restrict the conclusion to a descriptive one**, rather than working backwards to a
bandwidth that "satisfies" the criterion.

> Do not estimate ρ from the area of the study-region bounding box: with clustered points
> or outlier coordinates that area is inflated, which severely understates ρ.
> `examples/01_quickstart.py` demonstrates the correct algorithm.

### (2) What "conditional" means here

The "conditioning" in ASW-STCLQ is **attribute-similarity weighting**: the attribute
weight enters both the numerator and the denominator. It is **not** a conditional
distribution in the statistical sense ("co-location given the attributes").

The attribute weight acts on **both ends of a point pair**, so a pair receives a high
weight only when the source and target attributes are both similar. If the research goal
is "estimate co-location strength within a given attribute stratum", use a stratified
(subset) analysis instead.

---

## Scope and limitations

The full list is in [`docs/limitations.md`](docs/limitations.md); the headlines:

- **Pure CPU implementation**; no GPU backend is provided, and none is planned — at the
  sizes this method supports the label path is limited by streaming the cached arrays, not
  by arithmetic.
- The sparse structure of the accelerated backend `FastCLQv2` is a **one-off build
  cost** (≈4–5 s at 139k points), and only pays off across many permutations; for a
  single computation the reference implementation is actually faster, and
  `backend='reference'` gives you exactly that path (see
  `examples/04_accelerated_backend.py`).
- The sparse structure has size $\text{nnz} = \rho N^2$ and is constrained by the ρ
  criterion; large datasets must also reduce the bandwidth. Out-of-core streaming is not
  implemented, so the ceiling is methodological rather than algorithmic.
- **Permutation-level parallelism needs `fork`** (Linux, macOS). On Windows the loop falls
  back to serial and `n_jobs` is ignored — the p-values are bit-identical either way, only
  the wall time differs.
- Inference is still permutation-based: there is no analytic null distribution, so 999
  permutations remain the route to a p-value.
- Attribute kernels are aggregated by **arithmetic mean only**; the fuzzy transition zone
  must be supplied by the analyst rather than selected automatically.
- The GUI is a **single-user, local** Streamlit application; it is not a hosted service and
  performs no computation off your machine.
- Not implemented in the current release: an analytic null distribution (fast
  approximate inference), out-of-core streaming, and a QGIS plugin.

---

## Citation

If you use this software, please cite both the software itself and the methodology paper
(see [`CITATION.cff`](CITATION.cff)).

**Methodology paper (companion IJGI article):**

> Wu, Xibo, Xiangyu Wang, Junqiang Wu, Changjian Wang, Xiangjie Liu, Yuanyou Guo,
> Tianci Yao, Jiahao Gong, Chuhong Shen, Miao Yan, Xiaohua Zou, and Yixiao Wang. 2026.
> "Attribute-Similarity-Weighted Spatiotemporal Co-Location Quotient (ASW-STCLQ):
> Measurement, Test Calibration, and Delineating the Incremental Value of Attribute
> Similarity Weighting." *ISPRS International Journal of Geo-Information* 15, no. 12:
> 544. <https://doi.org/10.3390/ijgi15120544>.

The methodology paper describes the estimator, the calibrated attribute-conditional
permutation test, and the bandwidth-scale constraint.

### Related software

The GTWCLQ statistic implemented here follows Li et al. (2022); the FGWCLQ component
follows Li et al. (2025). An **independent Python implementation of the GTWCLQ statistic
with its own acceleration layer** is maintained as `pySTCLQ` (STCLQ-Plus)
(<https://github.com/WuxbPy/pySTCLQ>). The permutation-level parallelism described in this
README follows the same "build the neighbourhood once, reuse it across permutations"
pattern; the implementations differ in *where* the parallel split is placed, because only
this package has to cope with weights that change under each permutation (the
attribute-conditional scheme). Cite it alongside this package if you build on that
comparison.

---

## Related material

The replication material for the companion paper in *IJGI* — the simulation study, the
revision experiments and the exported data — is kept in this repository at
[`REPLICATION_IJGI.md`](REPLICATION_IJGI.md) and is pinned by the `v1.0.0` tag. This README
describes the software release that accompanies the *SoftwareX* paper (`v1.0.2`).

---

## Licence

MIT License, see [`LICENSE`](LICENSE). The same licence text is also provided as
[`Licence.txt`](Licence.txt).
