# Limitations

What the toolkit does not do, and where the boundaries are. Grouped by cause: some limits
follow from the **method**, some from the **implementation**, and some from the
**platform**.

---

## 1. Scale is bounded by the method, not by the code

The sparse cache holds one entry per neighbouring pair, so

$$\mathrm{nnz} = N\bar{k}(b) = \rho N^{2}, \qquad \rho = \frac{\bar{k}(b)}{N}.$$

The methodology requires $\rho \lesssim 0.01$ for the quotient to remain interpretable.
Holding $\rho$ fixed therefore makes the pair count grow **quadratically** in $N$, and
growing the dataset further forces the bandwidth down. Nothing in the implementation
removes this ceiling: the accelerated backend turns an $O(N^2)$ *time* into an
$O(\mathrm{nnz})$ time, but the memory still has to hold $\mathrm{nnz}$ entries.

* **Not implemented:** out-of-core / streaming traversal. Above roughly $10^{8}$ non-zeros
  the cache is the binding constraint and the run is memory-bound.
* `docs/feasibility.md` works the arithmetic out for concrete sizes, and
  `scale_diagnostics(coords, bandwidth)` returns the numbers for your own data *before*
  anything is allocated.
* When the ρ criterion cannot be met at any bandwidth (very strong clustering, or
  coordinates snapped to a street grid) the correct response is a **descriptive**
  conclusion, not a search for a bandwidth that satisfies the criterion.

## 2. Cross-platform behaviour of the parallel permutation loop

Permutation-level parallelism needs `fork`, so that worker processes inherit the
read-only neighbourhood cache by copy-on-write instead of re-reading or pickling it.

| Platform | Behaviour |
|---|---|
| Linux | `fork` available — `n_jobs > 1` parallelises the permutation loop |
| macOS | `fork` available; Python still offers it. If a host framework objects, set `ASW_STCLQ_NO_FORK=1` |
| Windows | **No `fork`** — the loop silently falls back to serial; `n_jobs` is ignored |
| Any | `ASW_STCLQ_NO_FORK=1` forces the serial loop |

The fallback is **numerically invisible**: the parallel and serial paths are bit-identical
(per-permutation seeds are drawn once in the parent and distributed by index), so a
Windows user and a Linux user with the same seed obtain the same p-values — only the wall
time differs. This is asserted by `tests/test_parallel_consistency.py`.

Two further consequences of the design:

* The two levels of parallelism are **not additive by construction**. A single permutation
  is row-parallel (`prange` over CSR rows) in the serial path; with `n_jobs > 1` the
  workers deliberately call serial kernel variants, because a `parallel=True` Numba kernel
  inside a forked child is not safe on every platform and mixing the two levels would
  oversubscribe the machine. Expect the gain from `n_jobs` to be *smaller* than the
  single-thread baseline ratio suggests — see `docs/performance.md` for both baselines.
* Inside a **daemonic** process (e.g. some multiprocessing workers) a pool cannot be
  created at all; the engine falls back to the serial loop rather than failing.

## 3. Inference is still permutation-based

There is no analytic null distribution. p-values come from Monte Carlo permutation, so
999 permutations remain the practical route to a p-value, and the cost scales with the
number of permutations on top of the per-permutation cost. p-values follow the
Phipson–Smyth convention $(s+1)/(n+1)$ and are reported **separately for attraction and
repulsion** (`p_attract`, `p_repel`); the two-tailed value is not a doubled one-tailed
value. An approximate analytic null is future work.

## 4. Modelling choices that are deliberately narrow

* **Attribute aggregation is arithmetic mean only.** Kernel values of several attributes
  are combined into $w_a$ by arithmetic mean; geometric or weighted means are not
  supported. With many attributes the mean washes differences out, which is one reason
  the toolkit warns when attributes are highly collinear with the type labels.
* **The fuzzy transition zone is supplied, not selected.** FGWCLQ needs the pair
  $(d_1, d_2)$; the toolkit offers the published rule of thumb and otherwise leaves the
  choice to the analyst. Only the piecewise-linear membership is provided. Note that with
  the `box` or `epanechnikov` kernel the membership is *inert* — those kernels are already
  exactly zero at $d_1$ — so the fuzzy and crisp matrices coincide for every $d_2 > d_1$.
* **Pure CPU.** No GPU backend, and none planned for the sizes this method supports: the
  label path is limited by memory bandwidth, not by arithmetic.
* **CRS and projection.** Distances are computed on the coordinates as supplied, after the
  documented local-scaling adjustment. Supply a projected CRS (metres) or a distance-like
  space; longitude/latitude degrees will give distances in degrees.

## 5. The graphical front end

The Streamlit application is a **single-user, local** interface. It runs in the analyst's
own process, computes nothing off the machine, has no hosted deployment, no multi-user
workspace and no authentication. It is a convenience layer over the same public API — no
estimator is reimplemented — so anything reachable in the GUI is reachable from Python,
and vice versa, except the scikit-learn interface, which is Python-only.

## 6. Interpretation caveats that are not bugs

* **"Conditional" means attribute-similarity weighting**, not a conditional distribution.
  The attribute weight acts on both ends of a pair; for "co-location within a given
  attribute stratum" use a stratified subset analysis instead.
* **Always report ρ alongside the quotient.** When ρ is non-negligible the quotient is
  mechanically compressed towards 1, which looks like "no co-location" regardless of the
  data. Do not estimate ρ from the area of the bounding box — clustered points or outliers
  inflate that area and severely understate ρ.
* **Example attributes in the paper are constructed.** The bundled UK Police datasets carry
  no genuine attribute fields, so example results demonstrate the *workflow, diagnostics
  and performance* only, never a substantive empirical conclusion.
