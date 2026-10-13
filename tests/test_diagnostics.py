"""
Diagnostics module tests
========================

Covers the four checks of ``asw_stclq.diagnostics`` and their integration with :class:`~asw_stclq.core.ASW_STCLQ`
(whether the analysis entry point really emits a ``UserWarning``).

Author: ASW-STCLQ SoftwareX project
Date: 2026-09
"""

import warnings

import numpy as np
import pytest

from asw_stclq import (ASW_STCLQ, AttributeSpec, AttributeType, DiagnosticResult,
                   neighbourhood_fraction, check_bandwidth_scale,
                   check_attribute_collinearity, check_group_sizes,
                   check_inert_parameters, run_diagnostics, format_report,
                   DEFAULT_RHO_MAX)


# =============================================================================
# Test data
# =============================================================================

def _dense_cluster(n=1500, seed=0):
    """Extremely dense point cloud: all points packed within about 40 m across -- a small bandwidth already goes out of range."""
    rng = np.random.default_rng(seed)
    coords = np.column_stack([-0.09 + rng.normal(0, 2e-4, n),
                              51.51 + rng.normal(0, 2e-4, n)])
    return coords


def _sparse_town(n=1500, seed=0):
    """Sparse point cloud: spread over about 20 km -- rho is very low at a small bandwidth."""
    rng = np.random.default_rng(seed)
    coords = np.column_stack([-3.0 + rng.uniform(0, 0.25, n),
                              51.4 + rng.uniform(0, 0.15, n)])
    return coords


# =============================================================================
# neighbourhood_fraction
# =============================================================================

def test_rho_within_unit_interval():
    """rho must fall within [0, 1)."""
    coords = _dense_cluster()
    for b in (10.0, 100.0, 1000.0, 1e6):
        rho = neighbourhood_fraction(coords, b, sample=500)
        assert 0.0 <= rho < 1.0


def test_rho_monotone_in_bandwidth():
    """rho is monotonically non-decreasing with the bandwidth."""
    coords = _dense_cluster()
    vals = [neighbourhood_fraction(coords, b, sample=500)
            for b in (20.0, 50.0, 100.0, 300.0)]
    assert all(a <= b + 1e-12 for a, b in zip(vals, vals[1:])), vals


def test_rho_matches_full_enumeration():
    """The sampling estimate should be close to full enumeration (relative error < 15%)."""
    coords = _sparse_town(n=800)
    exact = neighbourhood_fraction(coords, 300.0, sample=0)
    approx = neighbourhood_fraction(coords, 300.0, sample=400, seed=0)
    assert exact > 0
    assert abs(approx - exact) / exact < 0.15


def test_rho_degenerate_inputs():
    """Return 0 when there are too few points or the bandwidth is non-positive, rather than raising an exception."""
    assert neighbourhood_fraction(np.array([[0.0, 0.0]]), 100.0) == 0.0
    assert neighbourhood_fraction(_sparse_town(50), 0.0) == 0.0
    assert neighbourhood_fraction(_sparse_town(50), -1.0) == 0.0


# =============================================================================
# 1. Bandwidth scale
# =============================================================================

def test_bandwidth_scale_warns_on_dense_cluster():
    """A dense point cloud triggers the warning already at a small bandwidth."""
    r = check_bandwidth_scale(_dense_cluster(), 200.0, sample=500)
    assert r.severity == 'warning'
    assert r.is_problem
    assert r.value > DEFAULT_RHO_MAX
    assert 'kbar_within_b' in r.details


def test_bandwidth_scale_ok_on_sparse():
    """A sparse point cloud does not trigger the warning at a small bandwidth."""
    r = check_bandwidth_scale(_sparse_town(), 100.0, sample=500)
    assert r.severity == 'info'
    assert not r.is_problem


# =============================================================================
# 2. Attribute collinearity
# =============================================================================

def test_collinearity_detects_attribute_equal_to_type():
    """When the attribute is the type label itself, it must be judged collinear."""
    rng = np.random.default_rng(0)
    types = rng.integers(1, 4, 600)
    attrs = types.astype(float).reshape(-1, 1)      # exact copy
    r = check_attribute_collinearity(attrs, types)
    assert r.severity == 'warning'
    assert r.value > 0.9


def test_collinearity_passes_for_independent_attribute():
    """An attribute independent of the type should not be judged collinear."""
    rng = np.random.default_rng(1)
    types = rng.integers(1, 4, 600)
    attrs = rng.normal(0, 1, (600, 1))
    r = check_attribute_collinearity(attrs, types)
    assert r.severity == 'info'
    assert r.value < 0.9


# =============================================================================
# 3. Group sample sizes
# =============================================================================

def test_group_sizes_warns_on_small_group():
    types = np.array([1] * 500 + [2] * 400 + [3] * 5)
    r = check_group_sizes(types, min_count=30)
    assert r.severity == 'warning'
    assert r.details['counts'][3] == 5


def test_group_sizes_ok_when_balanced():
    types = np.array([1] * 200 + [2] * 200)
    r = check_group_sizes(types, min_count=30)
    assert r.severity == 'info'


# =============================================================================
# 4. Inert parameters
# =============================================================================

def test_inert_attribute_weights_is_informational():
    """Attribute weighting disabled yet attributes configured -- this is info-level (the numbers are still correct)."""
    rs = check_inert_parameters(use_attribute_weights=False, n_attributes=3)
    names = {r.name: r for r in rs}
    assert 'inert_attribute_weights' in names
    assert names['inert_attribute_weights'].severity == 'info'


def test_inert_categorical_attribute_bandwidth():
    """The bandwidth of a categorical attribute is ignored by the indicator kernel -- a note should be given."""
    specs = [AttributeSpec('cat', AttributeType.CATEGORICAL, bandwidth=5.0)]
    rs = check_inert_parameters(attribute_specs=specs, n_attributes=1)
    assert any(r.name == 'inert_attribute_bandwidth' for r in rs)


def test_inert_temporal_weight_on_single_period():
    rs = check_inert_parameters(n_periods=1,
                                temporal_weight_type='inverse_dt')
    assert any(r.name == 'inert_temporal_weight' for r in rs)
    # no note should be given for multi-period
    rs2 = check_inert_parameters(n_periods=12,
                                 temporal_weight_type='inverse_dt')
    assert not any(r.name == 'inert_temporal_weight' for r in rs2)


def test_no_inert_parameters_reports_info():
    rs = check_inert_parameters(use_attribute_weights=True, n_attributes=2,
                                n_periods=12)
    assert len(rs) == 1 and rs[0].name == 'inert_parameters'
    assert rs[0].severity == 'info'


# =============================================================================
# Integration: ASW_STCLQ analysis entry point
# =============================================================================

def _model(**kw):
    specs = [AttributeSpec('severity', AttributeType.CONTINUOUS, bandwidth=1.0),
             AttributeSpec('time_of_day', AttributeType.CATEGORICAL)]
    kw.setdefault('use_attribute_weights', True)
    kw.setdefault('verbose', False)
    return ASW_STCLQ(attribute_specs=specs, **kw)


def _tiny_data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    coords = _dense_cluster(n, seed)
    types = rng.integers(1, 4, n).astype(np.int64)
    attrs = np.column_stack([rng.normal(5, 1.5, n), rng.integers(0, 2, n)])
    return coords, types, attrs.astype(np.float64)


def test_model_emits_warning_on_bad_bandwidth():
    """The analysis entry point should emit a UserWarning when the bandwidth is out of range and fill last_diagnostics_."""
    coords, types, attrs = _tiny_data()
    m = _model()
    with pytest.warns(UserWarning, match='bandwidth_scale'):
        m.single_period_global_asw_stclq(coords, types, attrs, 500.0)
    names = [r.name for r in m.last_diagnostics_]
    assert 'bandwidth_scale' in names


def test_model_silent_when_diagnostics_disabled():
    """No warning must be emitted when diagnostics=False."""
    coords, types, attrs = _tiny_data()
    m = _model(diagnostics=False)
    with warnings.catch_warnings():
        warnings.simplefilter('error')          # any warning becomes an exception
        m.single_period_global_asw_stclq(coords, types, attrs, 500.0)
    assert m.last_diagnostics_ == []


def test_rho_max_threshold_is_configurable():
    """After relaxing the threshold, the same bandwidth no longer raises a warning.

    Note: for a dense point cloud at b=300 m rho is already close to (n-1)/n, so the threshold must be set to 1.0
    (rho is clipped within [0,1], so rho <= 1.0 always holds) to guarantee it does not trigger.
    """
    coords, types, attrs = _tiny_data()
    m = _model(rho_max=1.0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        m.single_period_global_asw_stclq(coords, types, attrs, 300.0)
    assert not any('bandwidth_scale' in str(x.message) for x in w)
    # also confirm the diagnostics themselves still run (they are merely judged compliant)
    scale = [r for r in m.last_diagnostics_ if r.name == 'bandwidth_scale']
    assert scale and scale[0].severity == 'info'


def test_diagnostics_recorded_for_all_analysis_modes():
    """All four analysis modes should run the diagnostics."""
    coords, types, attrs = _tiny_data(n=400)
    periods = np.repeat([1, 2, 3, 4], 100)
    m = _model(use_attribute_weights=False, rho_max=0.99)
    for fn, extra in ((m.single_period_global_asw_stclq, ()),
                      (m.single_period_local_asw_stclq, ()),
                      (m.multi_period_global_asw_stclq, (periods,)),
                      (m.multi_period_local_asw_stclq, (periods,))):
        m.last_diagnostics_ = []
        fn(coords, types, attrs, *extra, 200.0) if extra else \
            fn(coords, types, attrs, 200.0)
        assert len(m.last_diagnostics_) > 0, fn.__name__


# =============================================================================
# Summary and formatting
# =============================================================================

def test_run_diagnostics_returns_all_checks():
    coords, types, attrs = _tiny_data()
    specs = [AttributeSpec('severity', AttributeType.CONTINUOUS, bandwidth=1.0)]
    rs = run_diagnostics(coords, types, attrs, specs, bandwidth=500.0,
                         sample=500)
    names = {r.name for r in rs}
    for expected in ('bandwidth_scale', 'attribute_collinearity',
                     'group_sizes'):
        assert expected in names


def test_format_report_lists_only_problems_by_default():
    coords, types, attrs = _tiny_data()
    specs = [AttributeSpec('severity', AttributeType.CONTINUOUS, bandwidth=1.0)]
    rs = run_diagnostics(coords, types, attrs, specs, bandwidth=500.0,
                         sample=500)
    rep = format_report(rs)
    assert 'bandwidth_scale' in rep
    # info-level items are not listed by default
    assert 'inert_attribute_weights' not in rep


def test_format_report_clean_message():
    rs = [DiagnosticResult('x', 'info', 'fine')]
    assert 'no problems detected' in format_report(rs)
