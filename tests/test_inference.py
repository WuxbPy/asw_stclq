"""Statistical inference component tests: multiple correction and the calibrated conditional permutation test."""

import numpy as np
import pytest

from asw_stclq import benjamini_hochberg_fdr, bonferroni_correction


# ---------------------------------------------------------------------------
# Multiple-testing correction
# ---------------------------------------------------------------------------

def test_bonferroni_basic():
    p = np.array([0.001, 0.02, 0.3, 0.9])
    q = bonferroni_correction(p, n_tests=4)
    np.testing.assert_allclose(q, np.minimum(p * 4, 1.0))


def test_bonferroni_caps_at_one():
    q = bonferroni_correction(np.array([0.5, 0.9]), n_tests=100)
    assert np.all(q <= 1.0)


def test_fdr_monotone_example():
    """
    Monotonization of the BH procedure: p = [0.005, 0.04, 0.045]
    q_raw = [0.015, 0.060, 0.045] -> after monotonization should be [0.015, 0.045, 0.045]
    """
    p = np.array([0.005, 0.04, 0.045])
    q = benjamini_hochberg_fdr(p)
    np.testing.assert_allclose(q, [0.015, 0.045, 0.045], atol=1e-12)


def test_fdr_is_monotone_in_p():
    """The q-values should be monotonically non-decreasing in the p-values."""
    rng = np.random.default_rng(0)
    p = np.sort(rng.uniform(0, 1, 200))
    q = benjamini_hochberg_fdr(p)
    assert np.all(np.diff(q) >= -1e-12)
    assert np.all(q >= -1e-12) and np.all(q <= 1 + 1e-12)


def test_fdr_shape_preserved():
    """The q-value array should preserve the input shape."""
    p = np.array([[0.01, 0.2], [0.3, 0.9]])
    q = benjamini_hochberg_fdr(p)
    assert q.shape == p.shape


def test_fdr_controls_error_rate():
    """
    FDR control under the global null: when all p-values are uniformly distributed,
    the rejected proportion should not significantly exceed the nominal level.
    """
    rng = np.random.default_rng(42)
    p = rng.uniform(0, 1, 1000)          # all under the null
    q = benjamini_hochberg_fdr(p)
    # at nominal level 0.05, the expected rejected proportion under all-null is <= 0.05
    assert (q <= 0.05).mean() <= 0.08


# ---------------------------------------------------------------------------
# Calibrated conditional permutation test
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fitted(synth, synth_attrs):
    from asw_stclq import ASW_STCLQ
    return ASW_STCLQ(attribute_specs=synth_attrs, use_attribute_weights=True,
                 verbose=False)


def test_conditional_test_returns_valid_structure(fitted, synth):
    from asw_stclq import conditional_localization_test

    z = synth["attributes"][:, 0]
    lo, hi = np.percentile(z, [60, 90])

    res = conditional_localization_test(
        fitted, synth["coords"], synth["types"], synth["attributes"],
        bandwidth=800.0, src_type=1, tgt_type=2,
        z_index=0, z_range=(float(lo), float(hi)),
        n_permutations=19, permute="attribute", seed=1,
    )

    assert set(res) >= {"diff_obs", "p_value", "mean_in", "mean_out",
                        "n_in", "n_out", "permute", "n_permutations"}
    if np.isfinite(res["p_value"]):
        assert 0.0 <= res["p_value"] <= 1.0


def test_calibrated_and_naive_permutations_both_run(fitted, synth):
    """
    Both permutation schemes should run and (on this synthetic dataset) give their respective p-values.

    One of the core claims of the paper is that the naive group-label permutation is **invalid** under attribute weighting
    (Type I error inflation). Here we only verify that the interface works; effect-size validation is in Section 3.4 of the paper.
    """
    from asw_stclq import conditional_localization_test

    z = synth["attributes"][:, 0]
    lo, hi = np.percentile(z, [60, 90])
    common = dict(model=fitted, coords=synth["coords"], types=synth["types"],
                  attributes=synth["attributes"], bandwidth=800.0,
                  src_type=1, tgt_type=2, z_index=0,
                  z_range=(float(lo), float(hi)),
                  n_permutations=19, seed=2)

    a = conditional_localization_test(**common, permute="attribute")
    b = conditional_localization_test(**common, permute="label")

    assert a["permute"] == "attribute"
    assert b["permute"] == "label"
    for r in (a, b):
        assert np.isfinite(r["diff_obs"])
