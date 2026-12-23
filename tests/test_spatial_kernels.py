"""Spatial kernels: all four must reach every computation path.

The manuscript's Section 2.2 advertises four spatial kernels (Gaussian, box, inverse-distance
and Epanechnikov). Only the Gaussian kernel used to be honoured by every path: the Numba
hot loops and the sparse-cache backend hardcoded ``exp(-0.5*(d/b)^2)``, so selecting ``box``
or ``inverse_distance`` silently returned Gaussian numbers, and ``epanechnikov`` was not
dispatched at all in either path. These tests pin down:

* the analytic form of each kernel, including its value exactly at the bandwidth;
* the reference path, the Numba path and the vectorised sparse-cache path agree per kernel;
* choosing a kernel actually changes the result (the regression that motivated the tests);
* the truncation radius is exact for the bounded-support kernels.
"""

import numpy as np
import pytest

from asw_stclq import (
    ASW_STCLQ,
    AttributeSpec,
    AttributeType,
    FastCLQv2,
    KernelType,
)
from asw_stclq.core import (
    _BOUNDED_SUPPORT_KERNELS,
    _SPATIAL_KERNEL_CODES,
    _block_partition,
    _build_attr_parameter_arrays,
    _spatial_weight_nb,
    spatial_kernel_values,
)

BANDWIDTH = 350.0
D2 = 700.0
EPS = 1e-10
ALL_KERNELS = ["gaussian", "box", "inverse_distance", "epanechnikov"]


# =============================================================================
# Fixtures and helpers
# =============================================================================

@pytest.fixture(scope="module")
def small(rng):
    """A small pattern, so that the O(N^2) brute-force reference stays cheap."""
    n = 240
    coords = np.column_stack([
        -0.09 + rng.normal(0, 0.004, n),
        51.51 + rng.normal(0, 0.004, n),
    ])
    types = rng.integers(1, 4, n)
    attributes = np.column_stack([
        rng.normal(5.0, 1.5, n),
        rng.integers(0, 2, n).astype(float),
    ])
    return {"coords": coords, "types": types, "attributes": attributes, "n": n}


@pytest.fixture(scope="module")
def specs():
    return [
        AttributeSpec("severity", AttributeType.CONTINUOUS, bandwidth=1.2),
        AttributeSpec("time_of_day", AttributeType.CATEGORICAL),
    ]


def _model(specs, kernel="gaussian", d2=None, **kw):
    """Spatial-kernel-only model (attribute weights off) so the kernel is isolated."""
    return ASW_STCLQ(attribute_specs=specs, spatial_kernel=kernel,
                     use_attribute_weights=False, fuzzy_outer_bandwidth=d2,
                     diagnostics=False, verbose=False, **kw)


KERNEL_FUNCS = {
    "gaussian": lambda d, b: np.exp(-0.5 * (d / b) ** 2),
    "box": lambda d, b: (d <= b).astype(float),
    "inverse_distance": lambda d, b: 1.0 / (d + EPS),
    "epanechnikov": lambda d, b: np.where(d <= b, 0.75 * (1.0 - (d / b) ** 2), 0.0),
}


def _cutoff(bandwidth, kernel, d2=None, factor=3.0):
    if d2 is not None:
        return float(d2)
    if kernel in _BOUNDED_SUPPORT_KERNELS:
        return float(bandwidth)
    return float(bandwidth) * factor


def _reduce_weight_matrix(w, types):
    """Reduce a weighted N x N pair matrix to the K x K co-location quotient matrix."""
    n = len(types)
    k = int(types.max())
    onehot = np.zeros((n, k))
    onehot[np.arange(n), types - 1] = 1.0
    pnw = onehot.T @ w @ onehot
    pn_den = onehot.T @ w.sum(axis=1)
    counts = onehot.sum(axis=0)
    p_share = (counts[None, :] - np.eye(k)) / (n - 1)     # finite-sample p_{b|a}
    denom = pn_den[:, None] * p_share
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom > 0, pnw / denom, np.nan)


def _pair_distances(coords):
    scale_lon = 111000.0 * np.cos(np.radians(float(np.mean(coords[:, 1]))))
    scale_lat = 111000.0
    dx = (coords[:, 0][:, None] - coords[:, 0][None, :]) * scale_lon
    dy = (coords[:, 1][:, None] - coords[:, 1][None, :]) * scale_lat
    return np.sqrt(dx * dx + dy * dy)


def _hard_cutoff_matrix(coords, types, bandwidth, kernel):
    """Crisp kernel truncated *exactly* at the bandwidth (no cutoff factor)."""
    dist = _pair_distances(coords)
    w = KERNEL_FUNCS[kernel](dist, bandwidth)
    w = np.where(dist <= bandwidth, w, 0.0)
    np.fill_diagonal(w, 0.0)
    return _reduce_weight_matrix(w, types)


def _brute_force_global(coords, types, bandwidth, kernel="gaussian", d2=None):
    """Independent O(N^2) evaluation of the definition, in plain NumPy."""
    dist = _pair_distances(coords)
    w = KERNEL_FUNCS[kernel](dist, bandwidth)
    w = np.where(dist <= _cutoff(bandwidth, kernel, d2), w, 0.0)
    if d2 is not None:
        membership = np.where(dist <= bandwidth, 1.0,
                              np.clip(1.0 - (dist - bandwidth) / (d2 - bandwidth), 0.0, 1.0))
        membership = np.where(dist > d2, 0.0, membership)
        w = w * membership
    np.fill_diagonal(w, 0.0)
    return _reduce_weight_matrix(w, types)


# =============================================================================
# 1. Analytic form of each kernel (reference implementation)
# =============================================================================

def test_gaussian_reference_values(specs):
    m = _model(specs, "gaussian")
    assert m.spatial_weight(0.0, BANDWIDTH) == pytest.approx(1.0)
    assert m.spatial_weight(BANDWIDTH, BANDWIDTH) == pytest.approx(np.exp(-0.5))
    assert m.spatial_weight(2 * BANDWIDTH, BANDWIDTH) == pytest.approx(np.exp(-2.0))
    # infinite support: still positive far outside the bandwidth
    assert m.spatial_weight(10 * BANDWIDTH, BANDWIDTH) > 0.0


def test_box_reference_values(specs):
    m = _model(specs, "box")
    assert m.spatial_weight(0.0, BANDWIDTH) == 1.0
    assert m.spatial_weight(0.5 * BANDWIDTH, BANDWIDTH) == 1.0
    assert m.spatial_weight(BANDWIDTH, BANDWIDTH) == 1.0          # inclusive at the boundary
    assert m.spatial_weight(BANDWIDTH + 1e-6, BANDWIDTH) == 0.0


def test_inverse_distance_reference_values(specs):
    m = _model(specs, "inverse_distance")
    assert m.spatial_weight(0.0, BANDWIDTH) == pytest.approx(1.0 / EPS)
    assert m.spatial_weight(BANDWIDTH, BANDWIDTH) == pytest.approx(1.0 / (BANDWIDTH + EPS))
    # the bandwidth does not scale the weight - only the truncation radius uses it
    assert m.spatial_weight(BANDWIDTH, BANDWIDTH) == m.spatial_weight(BANDWIDTH, 10 * BANDWIDTH)
    # 1/d decay: four times the distance, a quarter of the weight
    assert m.spatial_weight(4 * BANDWIDTH, BANDWIDTH) == pytest.approx(
        m.spatial_weight(BANDWIDTH, BANDWIDTH) / 4.0, rel=1e-6)


def test_epanechnikov_reference_values(specs):
    m = _model(specs, "epanechnikov")
    assert m.spatial_weight(0.0, BANDWIDTH) == pytest.approx(0.75)
    assert m.spatial_weight(0.5 * BANDWIDTH, BANDWIDTH) == pytest.approx(0.75 * (1 - 0.25))
    # exactly at and beyond the bandwidth the kernel is zero (compact support)
    assert m.spatial_weight(BANDWIDTH, BANDWIDTH) == pytest.approx(0.0)
    assert m.spatial_weight(2 * BANDWIDTH, BANDWIDTH) == 0.0


@pytest.mark.parametrize("kernel", ALL_KERNELS)
def test_kernel_is_non_negative_and_finite(specs, kernel):
    m = _model(specs, kernel)
    for d in np.linspace(0.0, 3.0 * BANDWIDTH, 60):
        w = m.spatial_weight(float(d), BANDWIDTH)
        assert np.isfinite(w)
        assert w >= 0.0


def test_unknown_kernel_raises_in_asw_stclq(specs):
    with pytest.raises(ValueError, match="spatial_kernel must be one of"):
        ASW_STCLQ(attribute_specs=specs, spatial_kernel="triangular",
                  verbose=False, diagnostics=False)


def test_unknown_kernel_raises_in_fast_backend(small):
    with pytest.raises(ValueError, match="spatial_kernel must be one of"):
        FastCLQv2(small["coords"], small["attributes"], [0, 1], [1.2, 1.0], [1.0, 1.0],
                  BANDWIDTH, spatial_kernel="triangular")


@pytest.mark.parametrize("member", list(KernelType))
def test_kerneltype_enum_is_accepted(specs, member):
    m = _model(specs, member)
    assert m.spatial_kernel == member.value
    assert m._spatial_kernel_code() == _SPATIAL_KERNEL_CODES[member.value]


# =============================================================================
# 2. Scalar / vectorised / Numba kernels agree
# =============================================================================

@pytest.mark.parametrize("kernel", ALL_KERNELS)
def test_vectorised_kernel_matches_the_scalar_reference(specs, kernel):
    m = _model(specs, kernel)
    code = m._spatial_kernel_code()
    dist = np.linspace(0.0, 3.0 * BANDWIDTH, 400)
    vec = spatial_kernel_values(dist, BANDWIDTH, code, EPS)
    ref = np.array([m.spatial_weight(float(d), BANDWIDTH) for d in dist])
    np.testing.assert_allclose(vec, ref, rtol=0, atol=1e-14)


@pytest.mark.parametrize("kernel", ALL_KERNELS)
def test_numba_kernel_matches_the_scalar_reference(kernel):
    code = _SPATIAL_KERNEL_CODES[kernel]
    for d in np.linspace(0.0, 3.0 * BANDWIDTH, 200):
        got = _spatial_weight_nb(float(d), BANDWIDTH, code, EPS)
        want = KERNEL_FUNCS[kernel](np.array([d]), BANDWIDTH)[0]
        if kernel == "inverse_distance":
            want = 1.0 / (d + EPS)
        assert got == pytest.approx(want, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("kernel", ALL_KERNELS)
def test_numba_global_matrix_matches_the_reference(small, specs, kernel):
    model = _model(specs, kernel)
    coords, types, attributes = small["coords"], small["types"], small["attributes"]
    attr_types, attr_bws, attr_ords = _build_attr_parameter_arrays(
        model.attribute_specs, attributes.shape[1])
    block_ptrs, n_blocks = _block_partition(len(coords))

    accelerated = model._numba_global_asw_stclq(
        coords, types, attributes, BANDWIDTH, model._cutoff_dist(BANDWIDTH),
        model._fuzzy_d2_numba(), model._spatial_kernel_code(), model.eps,
        int(types.max()), model.use_attribute_weights,
        attr_types, attr_bws, attr_ords, block_ptrs, n_blocks)
    reference = model._python_global_asw_stclq(coords, types, attributes, BANDWIDTH,
                                              int(types.max()))
    np.testing.assert_allclose(accelerated, reference, rtol=0, atol=1e-10)


@pytest.mark.parametrize("kernel", ALL_KERNELS)
def test_numba_local_matrix_matches_the_reference(small, specs, kernel):
    model = _model(specs, kernel)
    coords, types, attributes = small["coords"], small["types"], small["attributes"]
    attr_types, attr_bws, attr_ords = _build_attr_parameter_arrays(
        model.attribute_specs, attributes.shape[1])

    accelerated = model._numba_local_asw_stclq(
        coords, types, attributes, BANDWIDTH, model._cutoff_dist(BANDWIDTH),
        model._fuzzy_d2_numba(), model._spatial_kernel_code(), model.eps,
        int(types.max()), model.use_attribute_weights,
        attr_types, attr_bws, attr_ords)
    reference = model._python_local_asw_stclq(coords, types, attributes, BANDWIDTH,
                                             int(types.max()))
    np.testing.assert_allclose(accelerated, reference, rtol=0, atol=1e-10)


@pytest.mark.parametrize("kernel", ALL_KERNELS)
def test_numba_multiperiod_global_matches_the_reference(small, specs, kernel):
    model = _model(specs, kernel)
    coords, types, attributes = small["coords"], small["types"], small["attributes"]
    periods = np.tile(np.arange(1, 5), int(np.ceil(len(coords) / 4)))[:len(coords)]
    n_periods = int(periods.max())
    attr_types, attr_bws, attr_ords = _build_attr_parameter_arrays(
        model.attribute_specs, attributes.shape[1])
    block_ptrs, n_blocks = _block_partition(len(coords))

    accelerated = model._numba_multiperiod_global_asw_stclq(
        coords, types, attributes, periods, BANDWIDTH,
        model._cutoff_dist(BANDWIDTH), model._fuzzy_d2_numba(),
        model._spatial_kernel_code(), model.eps,
        int(types.max()), n_periods, model.use_attribute_weights,
        model._temporal_type_code(), model.temporal_bandwidth,
        attr_types, attr_bws, attr_ords, block_ptrs, n_blocks)
    reference = model._python_multiperiod_global_asw_stclq(
        coords, types, attributes, periods, BANDWIDTH, int(types.max()), n_periods)
    np.testing.assert_allclose(accelerated, reference, rtol=0, atol=1e-10)


@pytest.mark.parametrize("kernel", ALL_KERNELS)
def test_public_api_matches_the_brute_force_definition(small, specs, kernel):
    """The public entry point, which routes to the accelerated path, matches the definition."""
    model = _model(specs, kernel)
    coords, types, attributes = small["coords"], small["types"], small["attributes"]
    got = model.single_period_global_asw_stclq(coords, types, attributes,
                                               BANDWIDTH)["mc_gclq"]
    want = _brute_force_global(coords, types, BANDWIDTH, kernel)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)


@pytest.mark.parametrize("kernel", ALL_KERNELS)
def test_fast_backend_matches_the_brute_force_definition(small, kernel):
    """The sparse/fused backend must honour the kernel too (it used to hardcode Gaussian)."""
    coords, types, attributes = small["coords"], small["types"], small["attributes"]
    engine = FastCLQv2(coords, attributes, [0, 1], [1.2, 1.0], [1.0, 1.0], BANDWIDTH,
                       cutoff_factor=3.0, spatial_kernel=kernel)
    matrices = engine._W.copy()
    matrices.data = engine.ws_sp.copy()
    got = FastCLQv2.gclq(matrices, types, int(types.max()))
    np.testing.assert_allclose(got, _brute_force_global(coords, types, BANDWIDTH, kernel),
                               rtol=0, atol=1e-9)


@pytest.mark.parametrize("kernel", ALL_KERNELS)
def test_fast_backend_matches_core_engine(small, specs, kernel):
    """Cross-path check: sparse backend vs core estimator, same kernel."""
    coords, types, attributes = small["coords"], small["types"], small["attributes"]
    model = _model(specs, kernel)
    core_mat = model.single_period_global_asw_stclq(coords, types, attributes,
                                                    BANDWIDTH)["mc_gclq"]
    engine = FastCLQv2(coords, attributes, [0, 1], [1.2, 1.0], [1.0, 1.0], BANDWIDTH,
                       cutoff_factor=3.0, spatial_kernel=kernel)
    matrices = engine._W.copy()
    matrices.data = engine.ws_sp.copy()
    fast_mat = FastCLQv2.gclq(matrices, types, int(types.max()))
    np.testing.assert_allclose(fast_mat, core_mat, rtol=0, atol=1e-9)


# =============================================================================
# 3. The regression these tests exist for: the kernel must change the result
# =============================================================================

def test_kernel_choice_changes_the_result(small, specs):
    coords, types, attributes = small["coords"], small["types"], small["attributes"]
    matrices = {k: _model(specs, k).single_period_global_asw_stclq(
        coords, types, attributes, BANDWIDTH)["mc_gclq"] for k in ALL_KERNELS}

    for k, mat in matrices.items():
        assert np.isfinite(mat).all(), f"{k} produced non-finite entries"

    for other in ALL_KERNELS[1:]:
        diff = float(np.nanmax(np.abs(matrices["gaussian"] - matrices[other])))
        assert diff > 1e-3, (
            f"kernel '{other}' is indistinguishable from 'gaussian' "
            f"(max abs difference {diff:.3e}) - it is being ignored somewhere"
        )


def test_bounded_support_kernels_are_zero_beyond_the_bandwidth(small, specs):
    """box/Epanechnikov contribute nothing beyond the bandwidth, so the cutoff factor
    must not change the result - that is the exactness claim of the bounded support."""
    coords, types, attributes = small["coords"], small["types"], small["attributes"]
    for kernel in sorted(_BOUNDED_SUPPORT_KERNELS):
        a = _model(specs, kernel, spatial_cutoff_factor=1.0).single_period_global_asw_stclq(
            coords, types, attributes, BANDWIDTH)["mc_gclq"]
        b = _model(specs, kernel, spatial_cutoff_factor=9.0).single_period_global_asw_stclq(
            coords, types, attributes, BANDWIDTH)["mc_gclq"]
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


@pytest.mark.parametrize("kernel", ALL_KERNELS)
def test_cutoff_dist_follows_the_kernel(specs, kernel):
    m = _model(specs, kernel, spatial_cutoff_factor=4.0)
    if kernel in _BOUNDED_SUPPORT_KERNELS:
        assert m._cutoff_dist(BANDWIDTH) == BANDWIDTH
    else:
        assert m._cutoff_dist(BANDWIDTH) == 4.0 * BANDWIDTH
    # fuzzy weighting always wins: the membership itself bounds the support at d2
    mf = _model(specs, kernel, d2=D2, spatial_cutoff_factor=4.0)
    assert mf._cutoff_dist(BANDWIDTH) == D2


def test_fast_backend_cutoff_follows_the_kernel(small):
    coords, attributes = small["coords"], small["attributes"]
    for kernel in ALL_KERNELS:
        fc = FastCLQv2(coords, attributes, [0, 1], [1.2, 1.0], [1.0, 1.0], BANDWIDTH,
                       cutoff_factor=3.0, spatial_kernel=kernel)
        if kernel in _BOUNDED_SUPPORT_KERNELS:
            assert fc.cutoff_dist == BANDWIDTH
        else:
            assert fc.cutoff_dist == 3.0 * BANDWIDTH


# =============================================================================
# 4. Interaction with the fuzzy-membership component
# =============================================================================

@pytest.mark.parametrize("kernel", ALL_KERNELS)
def test_fuzzy_membership_multiplies_each_kernel(small, specs, kernel):
    """FGWCLQ generalises to every spatial kernel: w_s(kernel) * U(d)."""
    coords, types, attributes = small["coords"], small["types"], small["attributes"]
    got = _model(specs, kernel, d2=D2).single_period_global_asw_stclq(
        coords, types, attributes, BANDWIDTH)["mc_gclq"]
    want = _brute_force_global(coords, types, BANDWIDTH, kernel, d2=D2)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)


@pytest.mark.parametrize("kernel", ALL_KERNELS)
def test_a_vanishing_transition_zone_recovers_the_hard_cutoff(small, specs, kernel):
    """The ``d2 -> d1+`` degeneracy, kernel by kernel: the fuzzy boundary sharpens into
    the crisp kernel truncated exactly at the bandwidth (no cutoff factor involved)."""
    coords, types, attributes = small["coords"], small["types"], small["attributes"]
    d2 = BANDWIDTH * (1 + 1e-9)
    got = _model(specs, kernel, d2=d2).single_period_global_asw_stclq(
        coords, types, attributes, BANDWIDTH)["mc_gclq"]
    want = _hard_cutoff_matrix(coords, types, BANDWIDTH, kernel)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-7)


@pytest.mark.parametrize("kernel", ALL_KERNELS)
def test_fuzzy_membership_interaction_follows_the_support_of_the_kernel(small, specs, kernel):
    """``U(d) * W(d)`` only differs from ``W(d)`` when the base kernel reaches beyond ``d1``.

    For the Gaussian and inverse-distance kernels the membership carves a soft boundary out
    of an unbounded kernel, so the fuzzy result differs from the crisp one. For box and
    Epanechnikov the kernel is already zero beyond ``d1``, so ``U(d) * W(d) == W(d)`` for
    every ``d2 > d1``: **the fuzzy component is inert on a compactly supported base kernel**.
    This is a property of the definition, not a defect - and it is exactly the kind of thing
    a reader of Section 2.2 will check, so it is pinned down here.
    """
    coords, types, attributes = small["coords"], small["types"], small["attributes"]
    off = _model(specs, kernel).single_period_global_asw_stclq(
        coords, types, attributes, BANDWIDTH)["mc_gclq"]
    on = _model(specs, kernel, d2=4 * BANDWIDTH).single_period_global_asw_stclq(
        coords, types, attributes, BANDWIDTH)["mc_gclq"]

    assert np.isfinite(off).all()
    if kernel in _BOUNDED_SUPPORT_KERNELS:
        np.testing.assert_allclose(off, on, rtol=0, atol=1e-12)
    else:
        assert not np.allclose(off, on, rtol=0, atol=1e-6), (
            f"the fuzzy membership is having no effect on the '{kernel}' kernel"
        )


# =============================================================================
# 5. Diagnostics
# =============================================================================

def test_diagnostics_flag_an_inert_cutoff_factor_for_bounded_kernels(rng):
    from asw_stclq import run_diagnostics
    n = 200
    coords = np.column_stack([-0.09 + rng.normal(0, 0.004, n),
                              51.51 + rng.normal(0, 0.004, n)])
    types = rng.integers(1, 4, n)
    res = run_diagnostics(coords, types, bandwidth=300.0, spatial_kernel="box",
                          spatial_cutoff_factor=7.0)
    hits = [r for r in res if r.name == "inert_spatial_cutoff_factor"]
    assert len(hits) == 1
    assert hits[0].severity == "info"
    assert not hits[0].is_problem


def test_diagnostics_do_not_flag_a_default_cutoff_factor(rng):
    from asw_stclq import run_diagnostics
    n = 200
    coords = np.column_stack([-0.09 + rng.normal(0, 0.004, n),
                              51.51 + rng.normal(0, 0.004, n)])
    types = rng.integers(1, 4, n)
    res = run_diagnostics(coords, types, bandwidth=300.0, spatial_kernel="gaussian",
                          spatial_cutoff_factor=3.0)
    assert not [r for r in res if r.name == "inert_spatial_cutoff_factor"]


def test_diagnostics_explain_the_inverse_distance_bandwidth(rng):
    from asw_stclq import run_diagnostics
    n = 200
    coords = np.column_stack([-0.09 + rng.normal(0, 0.004, n),
                              51.51 + rng.normal(0, 0.004, n)])
    types = rng.integers(1, 4, n)
    res = run_diagnostics(coords, types, bandwidth=300.0,
                          spatial_kernel="inverse_distance")
    hits = [r for r in res if r.name == "bandwidth_only_truncates"]
    assert len(hits) == 1
    assert hits[0].severity == "info"
    assert not hits[0].is_problem


def test_analysis_entry_point_passes_the_kernel_to_diagnostics(small, specs):
    """The estimator must forward its own kernel to the diagnostics, so that an inert
    cutoff factor is reported for box/Epanechnikov instead of the Gaussian default."""
    import warnings
    coords, types, attributes = small["coords"], small["types"], small["attributes"]
    model = ASW_STCLQ(attribute_specs=specs, spatial_kernel="box",
                      use_attribute_weights=False, diagnostics=True, verbose=False,
                      spatial_cutoff_factor=5.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.single_period_global_asw_stclq(coords, types, attributes, BANDWIDTH)
    names = [d.name for d in model.last_diagnostics_]
    assert "inert_spatial_cutoff_factor" in names
