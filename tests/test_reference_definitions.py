"""Hand-checkable definition tests for the CLQ normalisation identity (reviewer R1-3).

An eight-point example with deliberately unequal neighbourhood weights is computed
twice: once by hand from the finite-sample definition and once by the shipped
estimator.  The point of the test is not numerical sophistication but that every
quantity in the definition (p_{B|A}, self-pair exclusion, row normalisation, the
local/global relationship) can be checked by a reader with a calculator.
"""
import numpy as np

from asw_stclq import ASW_STCLQ


# Eight points on a line, types 1/2/3, with unequal weighted-neighbourhood totals.
X_M = np.array([0.0, 100.0, 250.0, 420.0, 700.0, 900.0, 1150.0, 1500.0])
TYPES = np.array([1, 2, 2, 1, 3, 2, 1, 3])
BANDWIDTH = 300.0
LAT0, LON0 = 51.51, -0.09
SCALE_LAT = 111000.0
COORDS = np.column_stack([
    np.full(len(X_M), LON0),                    # vary latitude only, so that
    LAT0 + X_M / 111000.0,                      # the metre distance equals |X_i - X_j|
])


def _manual_matrix(bandwidth=BANDWIDTH):
    """Compute the global CLQ matrix directly from the finite-sample definition of Section 2.2."""
    n = len(TYPES)
    d = np.abs(X_M[:, None] - X_M[None, :])   # X_M is already in metres
    w = np.exp(-0.5 * (d / bandwidth) ** 2)           # default Gaussian kernel
    w[d > 3.0 * bandwidth] = 0.0                     # estimator's default 3b cutoff
    np.fill_diagonal(w, 0.0)                         # self-pairs excluded
    w[w <= 1e-10] = 0.0                              # estimator's small-weight cutoff
    counts = np.bincount(TYPES - 1, minlength=3).astype(float)
    p_hat = (counts[None, :] - np.eye(3)) / (n - 1)   # p_{B|A} = (N_B - 1[A=B])/(N - 1)
    num = np.zeros((3, 3))
    den = np.zeros((3, 3))
    for a in range(3):
        src = np.where(TYPES - 1 == a)[0]
        for b in range(3):
            tgt = (TYPES - 1 == b)[None, :]
            num[a, b] = (w[src] * tgt).sum()
        den[a, :] = w[src].sum()
    clq = num / (den * p_hat)
    return clq, w, p_hat, num, den


def test_hand_computed_unequal_neighbourhoods():
    clq, w, p_hat, num, den = _manual_matrix()
    sizes = w.sum(axis=1)
    assert sizes.min() != sizes.max()                 # unequal neighbourhood weights
    # N_A = 3, N_B = 3, N_C = 2; row A gives [2/7, 3/7, 2/7], row C gives [3/7, 3/7, 1/7]
    np.testing.assert_allclose(p_hat[0], [2 / 7, 3 / 7, 2 / 7])
    np.testing.assert_allclose(p_hat[2], [3 / 7, 3 / 7, 1 / 7])
    assert np.all(np.diag(w) == 0.0)                   # self-pairs excluded
    assert num[0, 0] > 0                               # same-type pairs retained


def test_estimator_matches_hand_computation():
    model = ASW_STCLQ(attribute_specs=[], use_attribute_weights=False,
                      diagnostics=False, verbose=False)
    res = model.single_period_global_asw_stclq(
        COORDS, TYPES, np.zeros((len(TYPES), 1)), BANDWIDTH)
    expected, _, _, _, _ = _manual_matrix()
    np.testing.assert_allclose(res['mc_gclq'], expected, atol=2e-3)  # coordinate conversion rounding


def test_normalisation_identity():
    clq, _, p_hat, _, _ = _manual_matrix()
    np.testing.assert_allclose((clq * p_hat).sum(axis=1), 1.0, atol=1e-12)


def test_identity_holds_for_the_shipped_estimator():
    model = ASW_STCLQ(attribute_specs=[], use_attribute_weights=False,
                      diagnostics=False, verbose=False)
    res = model.single_period_global_asw_stclq(
        COORDS, TYPES, np.zeros((len(TYPES), 1)), BANDWIDTH)
    counts = np.bincount(TYPES - 1, minlength=3).astype(float)
    p_hat = (counts[None, :] - np.eye(3)) / (len(TYPES) - 1)
    np.testing.assert_allclose((res['mc_gclq'] * p_hat).sum(axis=1), 1.0, atol=1e-10)
