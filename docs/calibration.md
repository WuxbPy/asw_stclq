# Calibration and power of the shipped implementation

This page records a **new measurement made with the code as shipped**, not a
restatement of the companion paper [1]. It exists to answer the reviewers who
asked for Type I error and power obtained with *this* implementation, together
with the simulation settings and replicate counts.

## Protocol

`scripts/calibration_validation.py` reproduces the controlled design of [1],
Section 3.1.1: a 3 km × 3 km area centred on 51.51°N; A = 200 and C = 200
homogeneous background points, B = 120 background points plus points clustered
within 150 m of A points whose attribute lies in [7,10], the number of extra
points being Poisson(θ) and their attributes `z_B = clip(z_A + N(0,0.3²), 0, 10)`;
all attributes `z ~ U(0,10)`. Spatial bandwidth 300 m, Gaussian kernel, default
cutoff factor 3, attribute bandwidths 0.3 and 1.5, nominal α = 0.05.

Two schemes are measured with the shipped `conditional_localization_test`:

- **label**: the naive group-label permutation (condition group labels shuffled
  within the source type only);
- **attribute**: the calibrated attribute-conditional permutation (attribute
  column shuffled over *all* points, i.e. full-point permutation).

**Settings for the numbers below:** 200 replications × 499 permutations,
seed 2026, Python 3.14.9, NumPy 2.4.6, SciPy 1.18.1, Numba 0.65.1,
`NUMBA_NUM_THREADS=24`, 96 logical cores, 513 s wall time. The machine-readable
record is `calibration_results.json`; the same table is in
`calibration_results.md`. Run `python scripts/calibration_validation.py --quick`
for a 20 × 99 smoke test.

## Results

| θ | b_m | naive (label) | calibrated (attribute) | naive power | calibrated power |
|---:|---:|---|---|---|---|
| 0 | 0.3 | **0.225** [0.173, 0.288] | **0.060** [0.035, 0.102] | – | – |
| 0 | 1.5 | **0.215** [0.164, 0.277] | **0.055** [0.031, 0.096] | – | – |
| 0.5 | 0.3 | – | – | 1.000 | 0.985 |
| 0.5 | 1.5 | – | – | 1.000 | 0.955 |
| 1.0 | 0.3 | – | – | 1.000 | 1.000 |
| 1.0 | 1.5 | – | – | 1.000 | 1.000 |
| 2.0 | 0.3 | – | – | 1.000 | 1.000 |
| 2.0 | 1.5 | – | – | 1.000 | 1.000 |

Brackets are Wilson 95% confidence intervals; rejections are counted with
p ≤ 0.05.

## Reading the numbers

1. Under the null (θ = 0) the naive test rejects at 0.215–0.225, 4.3–4.5 times
   the nominal level; its Wilson intervals exclude 0.05. The calibrated test
   rejects at 0.055–0.060, statistically indistinguishable from nominal.
2. Calibration costs no power: at θ = 0.5 the calibrated test already rejects
   in 95.5–98.5% of replications, and from θ = 1.0 upward both schemes reject in
   every replication.
3. These figures are **consistent with, but not identical to**, [1] Table 5
   (naive 0.145–0.175, calibrated 0.015–0.050 at θ = 0, power 1.000 at θ = 2).
   Both are Monte Carlo estimates from distinct random streams on different
   hosts; the qualitative conclusion and the ordering of the schemes agree.
   The manuscript therefore reports the two sets side by side and never claims
   an exact reproduction.
4. Only full-point attribute permutation is measured here. [1] also reports a
   source-point-only variant (0.030–0.050); it is not implemented in the shipped
   API and is not claimed as a capability of this package.

## Reproduction

```bash
export NUMBA_NUM_THREADS=24
PYTHONPATH=src python scripts/calibration_validation.py --output docs/calibration
```
