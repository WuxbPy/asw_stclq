"""Numerical-property tests of the core estimators."""

import numpy as np
import pytest

from asw_stclq import ASW_STCLQ

BANDWIDTH = 800.0


@pytest.fixture(scope="module")
def model_factory():
    from asw_stclq import AttributeSpec, AttributeType

    def _make(specs=None, use_attr=True, cutoff=3.0):
        if specs is None:
            specs = [
                AttributeSpec("severity", AttributeType.CONTINUOUS, bandwidth=1.2),
                AttributeSpec("time_of_day", AttributeType.CATEGORICAL),
            ]
        return ASW_STCLQ(attribute_specs=specs,
                     use_attribute_weights=use_attr,
                     spatial_cutoff_factor=cutoff,
                     verbose=False)
    return _make


def test_global_matrix_shape(model_factory, synth):
    m = model_factory()
    res = m.single_period_global_asw_stclq(
        synth["coords"], synth["types"], synth["attributes"], BANDWIDTH)
    mat = res["mc_gclq"]
    n_types = int(synth["types"].max())
    assert mat.shape == (n_types, n_types)
    assert np.all(np.isfinite(mat))


def test_normalization_identity(model_factory, synth):
    """
    The normalization identity of Table A1: for each row a, sum_b CLQ_ab * p_{b|a} = 1.

    This identity is the criterion for race-free parallel accumulation; a violation means the accumulation logic is wrong.
    """
    types = synth["types"]
    mat = model_factory().single_period_global_asw_stclq(
        synth["coords"], types, synth["attributes"], BANDWIDTH)["mc_gclq"]

    n = len(types)
    K = int(types.max())
    counts = np.array([np.sum(types == (b + 1)) for b in range(K)], dtype=float)
    p_hat = (counts[None, :] - np.eye(K)) / (n - 1)     # p_{b|a}, finite-sample convention

    lhs = (mat * p_hat).sum(axis=1)
    np.testing.assert_allclose(lhs, np.ones(K), rtol=0, atol=1e-8)


def test_local_output_shape(model_factory, synth):
    m = model_factory()
    res = m.single_period_local_asw_stclq(
        synth["coords"], synth["types"], synth["attributes"], BANDWIDTH)
    local = res["mc_lclq"]
    K = int(synth["types"].max())
    assert local.shape == (synth["n"], K, K)


def test_attribute_weights_change_result(model_factory, synth):
    """Enabling and disabling attribute weighting should give different results (otherwise the attribute kernel is not in effect)."""
    kw = dict(coords=synth["coords"], types=synth["types"],
              attributes=synth["attributes"], bandwidth=BANDWIDTH)
    with_attr = model_factory(use_attr=True).single_period_global_asw_stclq(**kw)["mc_gclq"]
    no_attr = model_factory(use_attr=False).single_period_global_asw_stclq(**kw)["mc_gclq"]
    assert not np.allclose(with_attr, no_attr), "attribute weighting is not in effect"


def test_attribute_bandwidth_effect(synth):
    """
    When the attribute bandwidth -> infinity the attribute kernel degenerates to 1, so the result should approach the case with attribute weighting disabled.
    """
    from asw_stclq import AttributeSpec, AttributeType

    kw = dict(coords=synth["coords"], types=synth["types"],
              attributes=synth["attributes"], bandwidth=BANDWIDTH)

    huge = [AttributeSpec("severity", AttributeType.CONTINUOUS, bandwidth=1e6),
            AttributeSpec("time_of_day", AttributeType.CATEGORICAL)]
    m_huge = ASW_STCLQ(attribute_specs=huge, use_attribute_weights=True, verbose=False)
    huge_mat = m_huge.single_period_global_asw_stclq(**kw)["mc_gclq"]

    m_off = ASW_STCLQ(attribute_specs=huge, use_attribute_weights=False, verbose=False)
    off_mat = m_off.single_period_global_asw_stclq(**kw)["mc_gclq"]

    # A very large continuous-attribute bandwidth -> kernel ~ 1; the categorical attribute is still an indicator kernel, so full equality is not required,
    # only that the influence of the continuous-attribute dimension is substantially weakened.
    assert np.max(np.abs(huge_mat - off_mat)) < 0.5


def test_cutoff_factor_is_configurable(synth):
    """The cutoff factor should be configurable; 3.0 and 1.5 give different results (the latter truncates too strongly)."""
    from asw_stclq import AttributeSpec, AttributeType
    specs = [AttributeSpec("severity", AttributeType.CONTINUOUS, bandwidth=1.2),
             AttributeSpec("time_of_day", AttributeType.CATEGORICAL)]
    kw = dict(coords=synth["coords"], types=synth["types"],
              attributes=synth["attributes"], bandwidth=BANDWIDTH)

    m3 = ASW_STCLQ(attribute_specs=specs, spatial_cutoff_factor=3.0, verbose=False)
    m15 = ASW_STCLQ(attribute_specs=specs, spatial_cutoff_factor=1.5, verbose=False)
    a = m3.single_period_global_asw_stclq(**kw)["mc_gclq"]
    b = m15.single_period_global_asw_stclq(**kw)["mc_gclq"]
    assert not np.allclose(a, b)
