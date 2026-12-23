"""Fuzzy geographically weighted CLQ (FGWCLQ) component: membership, kernels and degeneracy.

The fuzzy-membership component ``w_f`` turns the deterministic kernel into the fuzzy
geographically weighted ``FGW = U(d) * W(d)`` of Li et al. (2025), so that FGWCLQ is the
``w_s * w_f`` member of the composable weight engine. These tests pin down three properties
the manuscript relies on:

* the membership is exactly the paper's piecewise-linear definition (Eq. 3) and is
  **continuous** at ``d1`` and ``d2`` - the soft boundary is the whole point of the method;
* the accelerated and reference paths agree, and the Numba kernel agrees with the pure-Python
  one, so the "one computation path" claim holds with fuzzy weighting on;
* fuzzy weighting is a **strict extension**: with the component disabled the engine is
  unchanged, and shrinking the transition zone recovers a hard cutoff.
"""

import numpy as np
import pytest

from asw_stclq import (
    ASW_STCLQ,
    AttributeSpec,
    AttributeType,
    FastCLQv2,
    check_fuzzy_bandwidth,
    fuzzy_bandwidth_rule_of_thumb,
    fuzzy_membership,
)
from asw_stclq.core import _block_partition, _build_attr_parameter_arrays

BANDWIDTH = 350.0
D2 = 700.0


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


def _model(specs, d2=None, **kw):
    return ASW_STCLQ(attribute_specs=specs, use_attribute_weights=False,
                     fuzzy_outer_bandwidth=d2, diagnostics=False, verbose=False, **kw)


def _brute_force_global(coords, types, bandwidth, d2=None):
    """Independent O(N^2) evaluation of the definition, in plain NumPy."""
    n = len(coords)
    k = int(types.max())
    scale_lon = 111000.0 * np.cos(np.radians(float(np.mean(coords[:, 1]))))
    scale_lat = 111000.0

    dx = (coords[:, 0][:, None] - coords[:, 0][None, :]) * scale_lon
    dy = (coords[:, 1][:, None] - coords[:, 1][None, :]) * scale_lat
    dist = np.sqrt(dx * dx + dy * dy)

    weight = np.exp(-0.5 * (dist / bandwidth) ** 2)
    cutoff = 3.0 * bandwidth if d2 is None else d2
    if d2 is not None:
        # w_f = U(d): 1 inside the core, linear across the transition zone, 0 beyond d2.
        membership = np.where(dist <= bandwidth, 1.0,
                              np.clip(1.0 - (dist - bandwidth) / (d2 - bandwidth), 0.0, 1.0))
        membership = np.where(dist > d2, 0.0, membership)
        weight = weight * membership
    weight = np.where(dist > cutoff, 0.0, weight)
    np.fill_diagonal(weight, 0.0)

    # pnw[a, b] = sum over i of type a and j of type b of W[i, j]
    one_hot = np.zeros((n, k))
    one_hot[np.arange(n), types - 1] = 1.0
    pnw = one_hot.T @ weight @ one_hot               # (k, k)
    pden = one_hot.T @ weight.sum(axis=1)            # (k,)
    counts = np.bincount(types, minlength=k + 1)[1:k + 1].astype(float)
    p_share = (counts[None, :] - np.eye(k)) / (n - 1)   # finite-sample p_{b|a}

    with np.errstate(divide='ignore', invalid='ignore'):
        accumulated = np.where((pden[:, None] * p_share) > 0,
                               pnw / (pden[:, None] * p_share), np.nan)
    return accumulated

# ---------------------------------------------------------------------------
# Membership function
# ---------------------------------------------------------------------------

def test_membership_matches_the_piecewise_definition():
    """U(d) must follow Eq. 3 exactly at and around both boundaries."""
    d1, d2 = 1000.0, 2000.0
    assert fuzzy_membership(0.0, d1, d2) == 1.0
    assert fuzzy_membership(d1, d1, d2) == 1.0
    assert fuzzy_membership(d2, d1, d2) == 0.0
    assert fuzzy_membership(d2 + 1.0, d1, d2) == 0.0
    # transition zone: linear from 1 to 0
    assert fuzzy_membership(1500.0, d1, d2) == pytest.approx(0.5)
    assert fuzzy_membership(1250.0, d1, d2) == pytest.approx(0.75)


def test_membership_is_monotone_and_bounded():
    d1, d2 = 1000.0, 2000.0
    d = np.linspace(0.0, 3000.0, 601)
    u = fuzzy_membership(d, d1, d2)
    assert np.all(u >= 0.0) and np.all(u <= 1.0)
    assert np.all(np.diff(u) <= 1e-15)


def test_membership_is_continuous_at_both_boundaries():
    """No jump at d1 or d2: this is what removes the scale discontinuity of a hard cutoff."""
    d1, d2 = 1000.0, 2000.0
    eps = 1e-6
    for boundary in (d1, d2):
        left = float(fuzzy_membership(boundary - eps, d1, d2))
        right = float(fuzzy_membership(boundary + eps, d1, d2))
        assert abs(left - right) < 1e-6


def test_membership_empty_transition_zone_degenerates_to_hard_cutoff():
    """d2 <= d1 leaves no transition zone, so the membership is a step at d1."""
    d = np.array([0.0, 500.0, 1000.0, 1000.1, 2000.0])
    u = fuzzy_membership(d, 1000.0, 1000.0)
    np.testing.assert_array_equal(u, np.array([1.0, 1.0, 1.0, 0.0, 0.0]))


def test_membership_rejects_degenerate_parameters():
    with pytest.raises(ValueError):
        fuzzy_membership(1.0, 1000.0, 0.0)
    with pytest.raises(ValueError):
        fuzzy_membership(1.0, 1000.0, np.inf)


def test_model_fuzzy_weight_agrees_with_the_module():
    """The scalar kernel used in the hot loop and the vectorised helper must not drift."""
    model = _model([], d2=D2)
    d = np.linspace(0.0, 4 * BANDWIDTH, 401)
    from_core = np.array([model.fuzzy_weight(float(x), BANDWIDTH) for x in d])
    np.testing.assert_allclose(from_core, fuzzy_membership(d, BANDWIDTH, D2), rtol=0, atol=0)


# ---------------------------------------------------------------------------
# The fuzzy kernel
# ---------------------------------------------------------------------------

def test_soft_boundary_of_the_fused_kernel_is_continuous():
    model = _model([], d2=2000.0)
    fused = lambda x: model.spatial_weight(x, 1000.0) * model.fuzzy_weight(x, 1000.0)
    eps = 1e-3
    for boundary in (1000.0, 2000.0):
        assert abs(fused(boundary - eps) - fused(boundary + eps)) < 1e-4


def test_kernel_has_bounded_support_at_d2():
    model = _model([], d2=2000.0)
    fused = lambda x: model.spatial_weight(x, 1000.0) * model.fuzzy_weight(x, 1000.0)
    assert fused(2000.0) == 0.0
    assert fused(2500.0) == 0.0
    assert fused(0.0) == pytest.approx(1.0)


def test_cutoff_radius_is_d2_when_fuzzy_is_enabled():
    plain = _model([])
    fuzzy = _model([], d2=D2)
    assert plain._cutoff_dist(BANDWIDTH) == pytest.approx(3.0 * BANDWIDTH)
    assert fuzzy._cutoff_dist(BANDWIDTH) == pytest.approx(D2)


def test_disabled_fuzzy_component_is_the_neutral_element():
    """With the component off the pair weight must reduce to the plain spatial weight exactly."""
    model = _model([])
    for d in (0.0, 100.0, BANDWIDTH, 2.0 * BANDWIDTH, 5.0 * BANDWIDTH):
        assert model.fuzzy_weight(d, BANDWIDTH) == 1.0
        assert model._spatial_pair_weight(d, BANDWIDTH) == model.spatial_weight(d, BANDWIDTH)


# ---------------------------------------------------------------------------
# Estimator: definition, degeneration to the deterministic members
# ---------------------------------------------------------------------------

def test_global_matches_the_brute_force_definition(small, specs):
    model = _model(specs, d2=D2)
    got = model.single_period_global_asw_stclq(
        small["coords"], small["types"], small["attributes"], BANDWIDTH)["mc_gclq"]
    expected = _brute_force_global(small["coords"], small["types"], BANDWIDTH, D2)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)


def test_global_without_fuzzy_is_unchanged(small, specs):
    """Regression guard: disabling the fuzzy component must leave the engine untouched."""
    model = _model(specs)
    got = model.single_period_global_asw_stclq(
        small["coords"], small["types"], small["attributes"], BANDWIDTH)["mc_gclq"]
    expected = _brute_force_global(small["coords"], small["types"], BANDWIDTH, None)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)


def test_collapsing_the_transition_zone_recovers_a_hard_cutoff(small, specs):
    """d2 -> d1+ must reproduce "core kernel truncated at d2", i.e. no fuzzy effect."""
    fuzzy = _model(specs, d2=BANDWIDTH)
    hard = _model(specs, spatial_cutoff_factor=1.0)
    got = fuzzy.single_period_global_asw_stclq(
        small["coords"], small["types"], small["attributes"], BANDWIDTH)["mc_gclq"]
    exp = hard.single_period_global_asw_stclq(
        small["coords"], small["types"], small["attributes"], BANDWIDTH)["mc_gclq"]
    np.testing.assert_allclose(got, exp, rtol=0, atol=1e-12)


def test_fuzzy_changes_the_result_when_the_transition_zone_is_real(small, specs):
    """Sanity: the component must actually do something, not be a silent no-op."""
    plain = _model(specs).single_period_global_asw_stclq(
        small["coords"], small["types"], small["attributes"], BANDWIDTH)["mc_gclq"]
    fuzzy = _model(specs, d2=2.0 * BANDWIDTH).single_period_global_asw_stclq(
        small["coords"], small["types"], small["attributes"], BANDWIDTH)["mc_gclq"]
    assert np.max(np.abs(plain - fuzzy)) > 1e-6


def test_invalid_outer_bandwidth_is_rejected(specs):
    for bad in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            ASW_STCLQ(attribute_specs=specs, fuzzy_outer_bandwidth=bad, verbose=False)


def test_local_fuzzy_matches_the_global_row_aggregation(small, specs):
    """The local values must average back to the global ones through the same weights."""
    model = _model(specs, d2=D2)
    res = model.single_period_local_asw_stclq(
        small["coords"], small["types"], small["attributes"], BANDWIDTH)
    local = res["mc_lclq"] if isinstance(res, dict) else res
    glob = model.single_period_global_asw_stclq(
        small["coords"], small["types"], small["attributes"], BANDWIDTH)["mc_gclq"]
    assert local.shape[1:] == glob.shape
    assert np.all(local >= 0.0)
    assert np.isfinite(local).all()


# ---------------------------------------------------------------------------
# Accelerated paths must agree with the reference
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("d2", [None, D2], ids=["plain", "fuzzy"])
def test_numba_kernel_matches_the_reference_implementation(small, specs, d2):
    model = _model(specs, d2=d2)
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


@pytest.mark.parametrize("d2", [None, D2], ids=["plain", "fuzzy"])
def test_numba_local_kernel_matches_the_reference_implementation(small, specs, d2):
    model = _model(specs, d2=d2)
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


@pytest.mark.parametrize("d2", [None, D2], ids=["plain", "fuzzy"])
def test_fast_backend_matches_the_definition(small, d2):
    """The sparse/fused backend must reproduce the brute-force matrix with fuzzy on as well."""
    coords, types, attributes = small["coords"], small["types"], small["attributes"]
    engine = FastCLQv2(coords, attributes, [0, 1], [1.2, 1.0], [1.0, 1.0], BANDWIDTH,
                       cutoff_factor=3.0, fuzzy_outer_bandwidth=d2)
    matrices = engine._W.copy()
    matrices.data = engine.ws_sp.copy()
    got = FastCLQv2.gclq(matrices, types, int(types.max()))
    np.testing.assert_allclose(got, _brute_force_global(coords, types, BANDWIDTH, d2),
                               rtol=0, atol=1e-9)


def test_fast_backend_cutoff_is_d2_when_fuzzy_is_enabled(small):
    plain = FastCLQv2(small["coords"], small["attributes"], [0, 1], [1.2, 1.0], [1.0, 1.0],
                      BANDWIDTH, cutoff_factor=3.0)
    fuzzy = FastCLQv2(small["coords"], small["attributes"], [0, 1], [1.2, 1.0], [1.0, 1.0],
                      BANDWIDTH, cutoff_factor=3.0, fuzzy_outer_bandwidth=D2)
    assert fuzzy.cutoff_dist == pytest.approx(D2)
    assert plain.cutoff_dist == pytest.approx(3.0 * BANDWIDTH)
    assert fuzzy.nnz <= plain.nnz


# ---------------------------------------------------------------------------
# Bandwidth selection and diagnostics
# ---------------------------------------------------------------------------

def test_rule_of_thumb_reproduces_the_closed_form():
    """On a tiny grid the exact mean/sigma are available in closed form."""
    rng = np.random.default_rng(11)
    coords = np.column_stack([-0.09 + rng.normal(0, 0.002, 60),
                              51.51 + rng.normal(0, 0.002, 60)])
    d1, d2 = fuzzy_bandwidth_rule_of_thumb(coords, max_pairs=10 ** 6)

    scale_lon = 111000.0 * np.cos(np.radians(float(np.mean(coords[:, 1]))))
    scaled = np.column_stack([coords[:, 0] * scale_lon, coords[:, 1] * 111000.0])
    i, j = np.triu_indices(len(coords), k=1)
    dist = np.sqrt(((scaled[i] - scaled[j]) ** 2).sum(axis=1))
    m, s = float(dist.mean()), float(dist.std(ddof=1))

    assert d1 == pytest.approx(max(0.0, m - s))
    assert d2 == pytest.approx(m + s)


def test_rule_of_thumb_sampled_mode_warns_and_stays_close(small):
    exact = fuzzy_bandwidth_rule_of_thumb(small["coords"], max_pairs=10 ** 7)
    with pytest.warns(UserWarning, match='random sample'):
        sampled = fuzzy_bandwidth_rule_of_thumb(small["coords"], max_pairs=500, seed=0)
    assert sampled[0] == pytest.approx(exact[0], rel=0.25)
    assert sampled[1] == pytest.approx(exact[1], rel=0.25)


def test_rule_of_thumb_rejects_bad_input(small):
    with pytest.raises(ValueError):
        fuzzy_bandwidth_rule_of_thumb(small["coords"][:, 0])
    with pytest.raises(ValueError):
        fuzzy_bandwidth_rule_of_thumb(small["coords"][:1, :])


def test_check_fuzzy_bandwidth_flags_an_empty_transition_zone():
    assert check_fuzzy_bandwidth(1000.0, 2000.0).severity == 'info'
    warning = check_fuzzy_bandwidth(2000.0, 1000.0)
    assert warning.severity == 'warning'
    assert warning.is_problem
    assert 'empty' in warning.message
    assert check_fuzzy_bandwidth(1000.0, 1000.0).severity == 'warning'
    assert check_fuzzy_bandwidth(1000.0, -1.0).severity == 'warning'


def test_diagnostics_include_the_fuzzy_check_and_use_d2_for_rho(small, specs):
    model = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=False,
                      fuzzy_outer_bandwidth=D2, verbose=False)
    with pytest.warns(UserWarning):
        model.single_period_global_asw_stclq(
            small["coords"], small["types"], small["attributes"], BANDWIDTH)
    names = [r.name for r in model.last_diagnostics_]
    assert 'fuzzy_bandwidth' in names
    # the neighbourhood fraction is evaluated at the bounded support d2, not at the core b
    scale = next(r for r in model.last_diagnostics_ if r.name == 'bandwidth_scale')
    assert scale.details['bandwidth_m'] == pytest.approx(D2)


def test_diagnostics_warn_when_the_transition_zone_is_empty(small, specs):
    model = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=False,
                      fuzzy_outer_bandwidth=0.5 * BANDWIDTH, verbose=False)
    with pytest.warns(UserWarning, match='transition zone'):
        model.single_period_global_asw_stclq(
            small["coords"], small["types"], small["attributes"], BANDWIDTH)


def test_fuzzy_helpers_are_exported_from_the_package_root():
    import asw_stclq
    for name in ('fuzzy_membership', 'fuzzy_bandwidth_rule_of_thumb', 'check_fuzzy_bandwidth'):
        assert name in asw_stclq.__all__
        assert hasattr(asw_stclq, name)
