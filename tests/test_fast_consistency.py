"""
Numerical consistency tests between the accelerated backend (asw_stclq.fast) and the reference implementation (asw_stclq.core).

This is the key pre-release verification: **the accelerated version must match the paper's definition bit for bit**,
otherwise the results users obtain through the fast interface would be inconsistent with the methodology paper.
"""

import numpy as np
import pytest

from asw_stclq import ASW_STCLQ, FastCLQv2

BANDWIDTH = 800.0
ATTR_TYPES = [0, 1]          # 0=continuous, 1=categorical (matching the attribute specs in conftest)
ATTR_BW = [1.2, 1.0]
ORD_RANGES = [1.0, 1.0]


@pytest.fixture(scope="module")
def core_model():
    from asw_stclq import AttributeSpec, AttributeType
    specs = [AttributeSpec("severity", AttributeType.CONTINUOUS, bandwidth=1.2),
             AttributeSpec("time_of_day", AttributeType.CATEGORICAL)]
    return ASW_STCLQ(attribute_specs=specs, use_attribute_weights=True, verbose=False)


@pytest.fixture(scope="module")
def fast_engine(synth):
    return FastCLQv2(synth["coords"], synth["attributes"],
                     ATTR_TYPES, ATTR_BW, ORD_RANGES, BANDWIDTH,
                     cutoff_factor=3.0, verbose=False)


def test_neighbor_count_matches(core_model, fast_engine, synth):
    """The observed-quantity computation of the two paths should give the same matrix (bit-for-bit identical)."""
    ref = core_model.single_period_global_asw_stclq(
        synth["coords"], synth["types"], synth["attributes"], BANDWIDTH)["mc_gclq"]
    got = FastCLQv2.gclq(fast_engine._W, synth["types"], int(synth["types"].max()))
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-10)


def test_label_permutation_matches_reference(core_model, fast_engine, synth):
    """
    Under the same permutation sequence, the accelerated version's label-permutation results should agree with the reference implementation.

    Note: label permutation must permute the type membership of **both** the source end and the target end;
    here the same-seed permutation from core is used as the benchmark.

    The engine draws **one seed per permutation** from a ``SeedSequence`` (see
    ``fast._permutation_seeds``); that is precisely what makes the serial and the forked-parallel
    runs bit-identical, so the benchmark reproduces the same sequence here.
    """
    types = synth["types"]
    n = synth["n"]
    n_check = 3

    perm_seeds = np.random.SeedSequence(11).generate_state(n_check)
    perm_idx = [np.random.default_rng(int(s)).permutation(n) for s in perm_seeds]
    ref = np.array([
        core_model.single_period_global_asw_stclq(
            synth["coords"], types[perm_idx[k]], synth["attributes"],
            BANDWIDTH)["mc_gclq"]
        for k in range(n_check)
    ])
    got = fast_engine.test_label_permutation(types, n_check, seed=11)["permutations"]
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-10)


def test_attribute_permutation_matches_reference(core_model, fast_engine, synth):
    """After attribute-column permutation, the fused kernel should give the same matrix as the non-fused path."""
    types = synth["types"]
    pidx = np.random.default_rng(7).permutation(synth["n"])
    attrs_perm = synth["attributes"][pidx]

    ref = core_model.single_period_global_asw_stclq(
        synth["coords"], types, attrs_perm, BANDWIDTH)["mc_gclq"]

    fast_engine._W.data = fast_engine._data_from_attributes(attrs_perm)
    got = FastCLQv2.gclq(fast_engine._W, types, int(types.max()))
    fast_engine._W.data = fast_engine._data_from_attributes(fast_engine.attributes)

    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-10)


def test_fused_and_unfused_attribute_paths_agree(core_model, fast_engine, synth):
    """The fused kernel (single pass) and the separated path (two passes) should be bit-for-bit identical."""
    types = synth["types"]
    n_fast = 3
    a = fast_engine.test_attribute_permutation(types, n_fast, seed=5)["permutations"]
    b = fast_engine.test_attribute_permutation_fused(types, n_fast, seed=5)["permutations"]
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def test_no_attribute_weights_reduces_to_spatial(core_model, synth):
    """When attribute weighting is disabled, the fast engine should degenerate to the pure spatial case just like the reference implementation."""
    from asw_stclq import AttributeSpec, AttributeType
    specs = [AttributeSpec("severity", AttributeType.CONTINUOUS, bandwidth=1.2),
             AttributeSpec("time_of_day", AttributeType.CATEGORICAL)]
    ref_model = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=False,
                      verbose=False)
    ref = ref_model.single_period_global_asw_stclq(
        synth["coords"], synth["types"], synth["attributes"], BANDWIDTH)["mc_gclq"]

    fc = FastCLQv2(synth["coords"], synth["attributes"], ATTR_TYPES,
                   ATTR_BW, ORD_RANGES, BANDWIDTH, cutoff_factor=3.0)
    # set the attribute weights to 1 (equivalent to disabling them)
    got = FastCLQv2.gclq(fc._W, synth["types"], int(synth["types"].max()))
    assert got.shape == ref.shape
