# Feasibility: what size of problem fits, and why

**The binding constraint of this method is memory, not running time.** The methodology requires the
neighbourhood fraction to stay small, and that fixes how many point pairs exist; every cached
per-pair array is then bytes times that pair count. This page works the arithmetic out once, so you
can decide whether a dataset is feasible *before* allocating anything.

`asw_stclq.scale_diagnostics()` returns all of these numbers for your own data.

## 1. The neighbourhood fraction pins the pair count

The methodology recommends

$$\rho=\frac{\bar k(b)}{N}\lesssim0.01,\qquad \bar k(b)=\pi b^2 d = \rho N$$

where $d$ is the point density. The accelerated backend caches one entry per neighbouring pair, so

$$\mathrm{nnz} = N\bar k = \rho N^2 .$$

**Holding $\rho$ fixed, the pair count grows quadratically in $N$:**

| $N$ | $\bar k$ at $\rho=0.01$ | nnz | feasible? |
|---|---|---|---|
| $10^4$ | 100 | $10^6$ | yes |
| $10^5$ | 1,000 | $10^8$ | borderline |
| $10^6$ | 10,000 | $10^{10}$ | no |

So **large datasets must also use a smaller $\rho$** — which in practice means a smaller bandwidth,
because $\rho\propto b^2$ at a fixed density:

| $N$ | $\rho$ | $\bar k$ | nnz | verdict |
|---|---|---|---|---|
| $10^4$ | $10^{-4}$ | 1 | $10^4$ | too sparse to interpret |
| $10^5$ | $10^{-4}$ | 10 | $10^6$ | good |
| $10^6$ | $10^{-4}$ | 100 | $10^8$ | good |
| $10^7$ | $10^{-4}$ | 1,000 | $10^{10}$ | needs streaming (not implemented) |

This is worth stating plainly in any write-up: the ceiling is set by the *methodological* criterion
on $\rho$, not by how cleverly the implementation is written.

## 2. What one cached pair costs

Below $2^{31}$ points the index arrays are `int32`, so the accelerated backend holds

| array | bytes / nnz | needed by |
|---|---|---|
| `indptr` + `indices` | 8 | every path |
| cached spatial weight $w_s$ | 8 | label and attribute paths (`cache_weights=True`) |
| full weight $w_s\odot w_a$ | 8 | label path (reused across all permutations) |

which is **16 B/nnz** for the attribute-conditioned path and **24 B/nnz** for the label path. With
`cache_weights=False` the attribute path drops the cached $w_s$ and recomputes it from the
coordinates during each traversal, keeping only the 8 B/nnz index cache.

## 3. The trap: $\rho$ is measured at $b$, memory is allocated at the truncation radius

This is the single most common way a feasibility estimate goes wrong by a factor of several.

* $\rho=\bar k(b)/N$ counts pairs **within the bandwidth** $b$;
* the backend caches every pair out to the **truncation radius** — `spatial_cutoff_factor * b`
  (default $3b$) for the Gaussian and inverse-distance kernels, exactly $b$ for the bounded-support
  kernels (box, Epanechnikov), and $d_2$ for the fuzzy kernel.

Measured on the bundled Avon & Somerset data at $b=100$ m with the default cutoff factor:

| quantity | value |
|---|---|
| $\bar k$ within $b=100$ m (exact count) | 142.6 |
| $\rho$ | 0.00103 |
| $\bar k$ within the truncation radius $3b=300$ m | 512.6 |
| nnz actually allocated | 71,244,986 |

The cached structure is **3.6x larger** than $\rho$ suggests. (It is not 9x, the $3^2$ you would get
from uniform density, because crime points are strongly clustered: the neighbourhood is already
partly captured inside $b$.) Use `spatial_cutoff_factor` to trade memory against truncation error —
at the default the Gaussian tail beyond $3b$ carries weight $\exp(-4.5)\approx0.011$.

## 4. Worked example: the paper's largest case

Avon & Somerset, $N=139{,}001$, $b=100$ m, cutoff factor 3, Gaussian kernel:

| item | size |
|---|---|
| nnz | 71,244,986 |
| `indices` (int32) | 285 MB |
| `indptr` (int32) | 0.6 MB |
| cached $w_s$ | 570 MB |
| full weight array | 570 MB |
| **total held** | **1,426 MB** |
| build time | 4.1 s |
| cost per permutation (label) | 71–95 ms |
| cost per permutation (attribute) | 168–202 ms |

Per permutation the fused loop must read the index column and the weight column — 855 MB of
compulsory traffic — which is why the loop is memory-bandwidth-bound and why adding cores stops
helping well before the core count is exhausted. 999 permutations take roughly 70–100 s for the
label test at this size.

> Before the index arrays were narrowed to `int32` the same case read 1,140 MB per permutation
> instead of 855 MB. The feasibility estimate in the original design notes assumed 12 B/nnz, which
> is only true with `int32` indices; the code was in fact moving 16 B/nnz. That is the reason the
> index dtype is a correctness *and* a memory item, not a micro-optimisation.

## 5. Target sizes

| $N$ | $\bar k$ | nnz | global run | 999 permutations | peak memory |
|---|---|---|---|---|---|
| $10^4$ | 1–100 | $10^4$–$10^6$ | < 0.05 s | < 2 s | < 50 MB |
| $10^5$ | 10–100 | $10^6$–$10^7$ | < 0.5 s | < 10 s | < 500 MB |
| $10^6$ | 100 | $10^8$ | < 5 s | < 2 min | < 4 GB |
| $10^7$ | 1,000 | $10^{10}$ | minutes | needs streaming | needs blocking |

For reference, re-traversing every point pair for every permutation — what the reference
implementation does — needs about 30 hours for 999 permutations at $N=10^6$. The sparse cache is
what turns that into minutes; see [performance.md](performance.md) for the measured numbers.
