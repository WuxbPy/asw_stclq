# A hand-checkable CLQ example (reviewer R1-3)

This example fixes every quantity in Eq. (10) of the companion paper [1] to a
value a reader can recompute with a calculator. It is asserted by
`tests/test_reference_definitions.py`.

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

`p_B = N_B/N`: p_A = 3/8 = 0.375, p_B = 3/8 = 0.375, p_C = 2/8 = 0.250.
(The denominator is N, not N−1, following [1], Eq. (10).)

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

Dividing each row by (row total × p_B) gives the global quotient:

|  | →A | →B | →C |
|---:|---:|---:|---:|
| A→ | 0.3518 | **1.6792** | 0.9536 |
| B→ | 1.4523 | 0.7171 | 0.7459 |
| C→ | 1.3736 | 1.2423 | 0.0763 |

## Invariants asserted by the test

- `(CLQ · p_B).sum(axis=1) = (1.0000, 1.0000, 1.0000)` for any non-negative W.
- Self-pairs excluded (`diag(W) = 0`) but same-type pairs retained (`N_AA > 0`, `N_BB > 0`).
- The shipped estimator reproduces the matrix above to 2×10⁻³; the residual is
  the lon/lat-to-metre conversion rounding (points are placed at 111,000 m per
  degree while the class converts the mean latitude with `cos`).
