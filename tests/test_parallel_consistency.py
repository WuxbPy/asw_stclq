"""
Permutation-level parallelism (``n_jobs``) must not change a single digit
=======================================================================

The whole point of fanning permutations out over forked workers is that the answer stays exactly
the same. These tests pin down that contract:

* the seeds are drawn once, in the parent, one per permutation, so the p-values do not depend on
  the worker count, on the chunk boundaries or on the execution order;
* ``n_jobs=1`` and ``n_jobs>1`` produce bit-identical permutation matrices, for both the
  label-permutation and the attribute-conditional path;
* disabling the fork pool (as on Windows, or via ``ASW_STCLQ_NO_FORK``) leaves the answer alone.

The tests deliberately do not assert any speed-up: on a machine whose row-parallel Numba kernel
already saturates the available cores, process-level parallelism buys little. What it must never
buy is a different number.
"""

import numpy as np
import pytest

import asw_stclq.fast as fastmod
from asw_stclq import ASW_STCLQ, AttributeSpec, AttributeType, FastCLQv2

BANDWIDTH = 800.0
ATTR_TYPES = [0, 1]
ATTR_BW = [1.2, 1.0]
ORD_RANGES = [1.0, 1.0]
N_JOBS = 4


@pytest.fixture(scope="module")
def engine(synth):
    return FastCLQv2(synth["coords"], synth["attributes"],
                     ATTR_TYPES, ATTR_BW, ORD_RANGES, BANDWIDTH, verbose=False)


def test_resolve_n_jobs_semantics():
    assert fastmod._resolve_n_jobs(None) == 1
    assert fastmod._resolve_n_jobs(1) == 1
    assert fastmod._resolve_n_jobs(4) == 4
    assert fastmod._resolve_n_jobs(0) >= 1
    assert fastmod._resolve_n_jobs(-1) >= 1


def test_permutation_seeds_are_one_per_permutation():
    seeds = fastmod._permutation_seeds(3, 5)
    assert seeds.shape == (5,)
    assert np.array_equal(seeds, fastmod._permutation_seeds(3, 5))
    assert not np.array_equal(seeds, fastmod._permutation_seeds(4, 5))
    # seed=None draws from OS entropy, i.e. two calls must differ
    a = fastmod._permutation_seeds(None, 8)
    b = fastmod._permutation_seeds(None, 8)
    assert not np.array_equal(a, b)


@pytest.mark.skipif(not fastmod._FORK_AVAILABLE, reason="needs fork")
def test_label_permutation_bit_identical(engine, synth):
    types = synth["types"]
    serial = engine.test_label_permutation(types, 8, seed=11, n_jobs=1)
    parallel = engine.test_label_permutation(types, 8, seed=11, n_jobs=N_JOBS)
    assert parallel["n_jobs"] == N_JOBS
    assert np.array_equal(serial["permutations"], parallel["permutations"])
    assert np.array_equal(serial["observed"], parallel["observed"])


@pytest.mark.skipif(not fastmod._FORK_AVAILABLE, reason="needs fork")
def test_attribute_permutation_bit_identical(engine, synth):
    types = synth["types"]
    serial = engine.test_attribute_permutation_fused(types, 8, seed=5, n_jobs=1)
    parallel = engine.test_attribute_permutation_fused(types, 8, seed=5, n_jobs=N_JOBS)
    assert np.array_equal(serial["permutations"], parallel["permutations"])


@pytest.mark.skipif(not fastmod._FORK_AVAILABLE, reason="needs fork")
def test_more_workers_than_permutations(engine, synth):
    """Chunking must cope with n_jobs > n_permutations."""
    types = synth["types"]
    a = engine.test_label_permutation(types, 3, seed=1, n_jobs=1)
    b = engine.test_label_permutation(types, 3, seed=1, n_jobs=32)
    assert np.array_equal(a["permutations"], b["permutations"])


def test_fork_disabled_gives_the_same_answer(engine, synth, monkeypatch):
    """The no-fork platform path (Windows, or ASW_STCLQ_NO_FORK=1) must be transparent."""
    types = synth["types"]
    expected = engine.test_label_permutation(types, 6, seed=2, n_jobs=1)["permutations"]
    monkeypatch.setattr(fastmod, "_FORK_AVAILABLE", False)
    got = engine.test_label_permutation(types, 6, seed=2, n_jobs=N_JOBS)
    assert got["n_jobs"] == N_JOBS          # requested, but quietly run serially
    assert np.array_equal(got["permutations"], expected)


def test_engine_n_jobs_default_is_honoured(engine, synth):
    """An engine constructed with n_jobs=2 uses it when the caller does not override it."""
    types = synth["types"]
    e2 = FastCLQv2(synth["coords"], synth["attributes"], ATTR_TYPES, ATTR_BW, ORD_RANGES,
                   BANDWIDTH, verbose=False, n_jobs=2)
    a = e2.test_label_permutation(types, 4, seed=3)
    b = engine.test_label_permutation(types, 4, seed=3, n_jobs=1)
    assert np.array_equal(a["permutations"], b["permutations"])


# ---------------------------------------------------------------------------
# The public Monte Carlo entry point
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def model():
    specs = [AttributeSpec("severity", AttributeType.CONTINUOUS, bandwidth=1.2),
             AttributeSpec("time_of_day", AttributeType.CATEGORICAL)]
    return ASW_STCLQ(attribute_specs=specs, use_attribute_weights=True, verbose=False, n_jobs=1)


def test_monte_carlo_is_reproducible_with_a_seed(model, synth):
    kw = dict(n_permutations=19, seed=2026)
    a = model.monte_carlo_test_global(synth["coords"], synth["types"], synth["attributes"],
                                      BANDWIDTH, **kw)
    b = model.monte_carlo_test_global(synth["coords"], synth["types"], synth["attributes"],
                                      BANDWIDTH, **kw)
    np.testing.assert_array_equal(a["p_attract"], b["p_attract"])
    np.testing.assert_array_equal(a["p_attract"], a["p_values"])
    assert a["n_permutations"] == 19


def test_monte_carlo_different_seeds_differ(model, synth):
    a = model.monte_carlo_test_global(synth["coords"], synth["types"], synth["attributes"],
                                      BANDWIDTH, n_permutations=19, seed=1)
    b = model.monte_carlo_test_global(synth["coords"], synth["types"], synth["attributes"],
                                      BANDWIDTH, n_permutations=19, seed=2)
    assert not np.array_equal(a["p_attract"], b["p_attract"])


@pytest.mark.skipif(not fastmod._FORK_AVAILABLE, reason="needs fork")
def test_monte_carlo_n_jobs_does_not_change_p_values(model, synth):
    kw = dict(n_permutations=19, seed=99)
    serial = model.monte_carlo_test_global(synth["coords"], synth["types"], synth["attributes"],
                                           BANDWIDTH, n_jobs=1, **kw)
    parallel = model.monte_carlo_test_global(synth["coords"], synth["types"], synth["attributes"],
                                             BANDWIDTH, n_jobs=N_JOBS, **kw)
    np.testing.assert_array_equal(serial["p_attract"], parallel["p_attract"])


def test_accelerated_backend_matches_reference_through_the_api(model, synth):
    """backend='fast' and backend='reference' must agree on the observed matrix (atol 1e-10)."""
    kw = dict(n_permutations=9, seed=7)
    fast = model.monte_carlo_test_global(synth["coords"], synth["types"], synth["attributes"],
                                         BANDWIDTH, backend="fast", n_jobs=1, **kw)
    ref = model.monte_carlo_test_global(synth["coords"], synth["types"], synth["attributes"],
                                        BANDWIDTH, backend="reference", **kw)
    np.testing.assert_allclose(fast["observed_gclq"], ref["observed_gclq"], rtol=0, atol=1e-10)


def test_backend_rejects_unknown_names(model, synth):
    with pytest.raises(ValueError, match="backend must be"):
        model.monte_carlo_test_global(synth["coords"], synth["types"], synth["attributes"],
                                      BANDWIDTH, n_permutations=2, backend="quantum")


def test_backend_fast_rejects_multi_period(model, synth):
    periods = np.ones(synth["n"], dtype=int)
    with pytest.raises(ValueError, match="single-period"):
        model.monte_carlo_test_global(synth["coords"], synth["types"], synth["attributes"],
                                      BANDWIDTH, n_permutations=2, backend="fast",
                                      time_periods=periods)


def test_monte_carlo_local_accepts_seed(model, synth):
    a = model.monte_carlo_test_local(synth["coords"], synth["types"], synth["attributes"],
                                     BANDWIDTH, n_permutations=5, seed=4)
    b = model.monte_carlo_test_local(synth["coords"], synth["types"], synth["attributes"],
                                     BANDWIDTH, n_permutations=5, seed=4)
    np.testing.assert_array_equal(a["p_attract"], b["p_attract"])
