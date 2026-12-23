# A hand-checkable CLQ example (reviewer R1-3)

This example fixes every quantity in the finite-sample definition of Section 2.2
of the manuscript to a value a reader can recompute with a calculator. It is
asserted by `tests/test_reference_definitions.py`.

## Setup

Eight points on a single meridian (so that metre distance equals latitude
offset × 111,000); longitude is fixed at −0.09°. Coordinates are given as the
northward offset in metres from 51.51°N:

| Point | Offset (m) | Type |
|---:|---:|:--:|
| 1 | 0 | A (1) |
| 2 | 100 | B (2) |
| 3 | 250 | B (2) |
| 4 | 420 | A (1) |
| 5 | 700 | C (3) |
| 6 | 900 | B (2) |
| 7 | 1150 | A (1) |
| 8 | 1500 | C (3) |

Gaussian spatial kernel, bandwidth `b = 300 m`, default truncation `3b = 900 m`,
attribute weighting off. Weights `w_ij = exp[−½(d_ij/b)²]` for `d_ij ≤ 900 m`,
zero for `d_ij > 900 m` and for `i = j` (self-pairs excluded; same-type pairs
with `j ≠ i` are retained).

## Marginal shares

`p_{B|A} = (N_B − 1[A = B])/(N − 1)`: with N_A = 3, N_B = 3 and N_C = 2 over
N − 1 = 7 other points,

| source | →A | →B | →C |
|:--:|---:|---:|---:|
| A | 2/7 = 0.2857 | 3/7 = 0.4286 | 2/7 = 0.2857 |
| B | 3/7 = 0.4286 | 2/7 = 0.2857 | 2/7 = 0.2857 |
| C | 3/7 = 0.4286 | 3/7 = 0.4286 | 1/7 = 0.1429 |

Each row sums to 1. This is the finite-sample convention of Leslie and
Kronenfeld [2], `sfdep` [7] and ArcGIS Pro [28]; the companion paper [1]
states the large-sample form `p_B = N_B/N` in Eq. (10), which differs by a
factor of N/(N − 1) (7/6 here).

## Weighted neighbour totals

Row sums of W (weighted neighbours of each source type, self-pairs removed):

| Source type | Σ_j w_ij |
|:--:|---:|
| A | 6.4752 |
| B | 7.4868 |
| C | 2.9968 |

These three totals are unequal, so the example exercises the unequal-neighbourhood
case rather than a uniform ring.

## Numerator matrix and quotient

`N_AB = Σ_{i∈A} Σ_{j≠i} w_ij·1(type_j=B)`:

|  | →A | →B | →C |
|---:|---:|---:|---:|
| A→ | 0.8542 | 4.0773 | 1.5436 |
| B→ | 4.0773 | 2.0134 | 1.3961 |
| C→ | 1.5436 | 1.3961 | 0.0571 |

Dividing each row by (row total × p_{B|A}) gives the global quotient:

|  | →A | →B | →C |
|---:|---:|---:|---:|
| A→ | 0.4617 | **1.4693** | 0.8344 |
| B→ | 1.2707 | 0.9412 | 0.6526 |
| C→ | 1.2019 | 1.0870 | 0.1334 |

## Invariants asserted by the test

- `(CLQ · p_{B|A}).sum(axis=1) = (1.0000, 1.0000, 1.0000)` for any non-negative W.
- Self-pairs excluded (`diag(W) = 0`) but same-type pairs retained (`N_AA > 0`, `N_BB > 0`).
- The shipped estimator reproduces the matrix above to 2×10⁻³; the residual is
  the lon/lat-to-metre conversion rounding (points are placed at 111,000 m per
  degree while the class converts the mean latitude with `cos`).
