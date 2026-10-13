"""
The package must still work without Numba
=========================================

``pip install asw_stclq`` (the minimal install) pulls in numpy, pandas and scipy and nothing else.
The README nevertheless recommends the ``[fast]`` extra, which only makes sense if the core stays
usable - and correct - without it. Historically three of the four hot kernels degraded to a Python
double loop when Numba was missing, which is unusable at nnz scale; they now fall back to
vectorised NumPy.

These tests force ``NUMBA_AVAILABLE = False`` and compare against the Numba path, so the fallback
cannot silently drift away from the reference numbers.
"""

import numpy as np
import pytest

import asw_stclq.core as coremod
import asw_stclq.fast as fastmod
from asw_stclq import ASW_STCLQ, AttributeSpec, AttributeType, FastCLQv2

BANDWIDTH = 800.0
ATTR_TYPES = [0, 1]
ATTR_BW = [1.2, 1.0]
ORD_RANGES = [1.0, 1.0]


@pytest.fixture
def no_numba(monkeypatch):
    monkeypatch.setattr(fastmod, "NUMBA_AVAILABLE", False, raising=False)
    monkeypatch.setattr(coremod, "NUMBA_AVAILABLE", False, raising=False)
    yield


@pytest.fixture(scope="module")
def n_engine(synth):
    return FastCLQv2(synth["coords"], synth["attributes"],
                     ATTR_TYPES, ATTR_BW, ORD_RANGES, BANDWIDTH, verbose=False)


def _make(**kw):
    return FastCLQv2(kw.pop("coords"), kw.pop("attributes"),
                     ATTR_TYPES, ATTR_BW, ORD_RANGES, BANDWIDTH, verbose=False, **kw)


def test_neighbourhood_structure_matches(synth, n_engine, no_numba):
    np_engine = _make(coords=synth["coords"], attributes=synth["attributes"])
    assert np_engine.nnz == n_engine.nnz
    np.testing.assert_array_equal(np_engine.indptr, n_engine.indptr)
    np.testing.assert_array_equal(np_engine.indices, n_engine.indices)
    np.testing.assert_allclose(np_engine.ws_sp, n_engine.ws_sp, rtol=0, atol=1e-12)


def test_attribute_weight_array_matches(synth, n_engine, no_numba):
    np_engine = _make(coords=synth["coords"], attributes=synth["attributes"])
    np.testing.assert_allclose(np_engine.w_full, n_engine.w_full, rtol=0, atol=1e-12)


def test_observed_matrix_matches(synth, n_engine, no_numba):
    np_engine = _make(coords=synth["coords"], attributes=synth["attributes"])
    K = int(synth["types"].max())
    got = FastCLQv2.gclq(np_engine._W, synth["types"], K)
    ref = FastCLQv2.gclq(n_engine._W, synth["types"], K)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-10)


def test_label_permutation_matches(synth, n_engine, no_numba):
    np_engine = _make(coords=synth["coords"], attributes=synth["attributes"])
    got = np_engine.test_label_permutation(synth["types"], 4, seed=6, n_jobs=1)
    ref = n_engine.test_label_permutation(synth["types"], 4, seed=6, n_jobs=1)
    np.testing.assert_allclose(got["observed"], ref["observed"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(got["permutations"], ref["permutations"], rtol=0, atol=1e-10)


def test_attribute_permutation_matches(synth, n_engine, no_numba):
    np_engine = _make(coords=synth["coords"], attributes=synth["attributes"])
    got = np_engine.test_attribute_permutation_fused(synth["types"], 4, seed=6, n_jobs=1)
    ref = n_engine.test_attribute_permutation_fused(synth["types"], 4, seed=6, n_jobs=1)
    np.testing.assert_allclose(got["permutations"], ref["permutations"], rtol=0, atol=1e-10)


def test_index_only_cache_matches_without_numba(synth, no_numba):
    a = _make(coords=synth["coords"], attributes=synth["attributes"], cache_weights=False)
    b = _make(coords=synth["coords"], attributes=synth["attributes"], cache_weights=True)
    K = int(synth["types"].max())
    np.testing.assert_allclose(FastCLQv2.gclq(a._W, synth["types"], K),
                               FastCLQv2.gclq(b._W, synth["types"], K), rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        a.test_attribute_permutation_fused(synth["types"], 3, seed=2)["permutations"],
        b.test_attribute_permutation_fused(synth["types"], 3, seed=2)["permutations"],
        rtol=0, atol=1e-10)


def test_reference_path_without_numba(synth, no_numba):
    """``single_period_global_asw_stclq`` must work through its pure-Python branch too."""
    specs = [AttributeSpec("severity", AttributeType.CONTINUOUS, bandwidth=1.2),
             AttributeSpec("time_of_day", AttributeType.CATEGORICAL)]
    kw = dict(coords=synth["coords"], types=synth["types"], attributes=synth["attributes"],
              bandwidth=BANDWIDTH)
    py = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=True, verbose=False
                   ).single_period_global_asw_stclq(**kw)["mc_gclq"]
    K = int(synth["types"].max())
    np_engine = _make(coords=synth["coords"], attributes=synth["attributes"])
    np.testing.assert_allclose(py, FastCLQv2.gclq(np_engine._W, synth["types"], K),
                               rtol=0, atol=1e-10)


def test_monte_carlo_falls_back_to_reference(synth, no_numba):
    specs = [AttributeSpec("severity", AttributeType.CONTINUOUS, bandwidth=1.2),
             AttributeSpec("time_of_day", AttributeType.CATEGORICAL)]
    model = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=True, verbose=False, n_jobs=1)
    res = model.monte_carlo_test_global(synth["coords"], synth["types"], synth["attributes"],
                                        BANDWIDTH, n_permutations=5, seed=3)
    assert res["observed_gclq"].shape == (int(synth["types"].max()),) * 2
    assert np.all((res["p_attract"] > 0) & (res["p_attract"] <= 1))
