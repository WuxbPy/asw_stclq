"""Golden-value tests for the GTWCLQ MATLAB port (reviewer R2-2).

The module `gtwclq.py` is a line-by-line port of the published MATLAB functions
(funGCLQT.m / funLCLQT.m). This test fixes its numerical output on a small,
fully specified dataset, so a regression in the port is caught without a
MATLAB licence. It deliberately does NOT claim a head-to-head run against
MATLAB output: no MATLAB installation was available for this revision, and the
manuscript says so explicitly.
"""
import numpy as np

from asw_stclq import GTWCLQMatlabPort


LAT0, LON0 = 51.51, -0.09


def _dataset():
    """Nine points across two periods, three types, on one meridian."""
    lat_offset_m = np.array([0.0, 60.0, 120.0, 180.0, 240.0, 300.0, 360.0, 420.0, 480.0])
    lon = np.full(9, LON0)
    lat = LAT0 + lat_offset_m / 111000.0
    t1 = np.column_stack([lon[:5], lat[:5], np.array([1, 2, 3, 1, 2])])
    t2 = np.column_stack([lon[4:], lat[4:], np.array([2, 3, 1, 2, 3])])
    return [t1, t2]


def _distances(datas):
    port = GTWCLQMatlabPort(use_standard_gaussian=True)
    return [port.distance_haversine(d, d) for d in datas]


def test_haversine_distance_fixed_values():
    """The port's haversine distances are fixed to a known metre value."""
    port = GTWCLQMatlabPort(use_standard_gaussian=True)
    d = port.distance_haversine(
        np.array([[LON0, LAT0]]), np.array([[LON0, LAT0 + 1000 / 111000.0]]))
    assert abs(d[0, 0] - 1000.0) < 25.0        # 1 degree latitude ~ 111 km


def test_fun_gclqt_golden_matrix_no_temporal():
    """A fixed nine-point case reproduces the port's golden matrix.

    Golden values are the output of gtwclq.py at the revision commit; they fix
    the MATLAB port against regressions. They are not MATLAB output: no MATLAB
    licence was available for this revision, and the manuscript says so.
    """
    datas = _dataset()
    dists = _distances(datas)
    sort_dists = [np.sort(d, axis=0) for d in dists]
    sort_indexs = [np.argsort(d, axis=0) for d in dists]
    port = GTWCLQMatlabPort(use_standard_gaussian=True)
    got = port.fun_gclqt(datas, dists, sort_dists, sort_indexs,
                         density_type=2, fixed_or_adaptive=1,
                         bandwidth=500.0, k_near=0,
                         crime_type_n=3, no_time=1)
    golden = np.array([
        [0.99798091, 0.99798091, 1.00403818],
        [1.00822124, 0.98808130, 1.00369746],
        [1.00369746, 1.00010868, 0.99423645],
    ])
    assert got.shape == (3, 3)
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, golden, atol=1e-8)


def test_matlab_gaussian_convention_retained():
    """The default port keeps MATLAB's no-half Gaussian, unlike the main kernel."""
    port_default = GTWCLQMatlabPort()
    port_standard = GTWCLQMatlabPort(use_standard_gaussian=True)
    assert port_default.use_standard_gaussian is False
    assert port_standard.use_standard_gaussian is True
