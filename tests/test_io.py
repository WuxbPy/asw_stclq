"""
Input/output helpers: file readers, array validation and dependency-free GeoJSON
=================================================================================

The point of these tests is the *contract*, not the parsing: no column name is hard-wired, the
invariants every estimator relies on are checked once and loudly, and exporting a result does not
drag in geopandas.
"""

import json

import numpy as np
import pandas as pd
import pytest

from asw_stclq import (AttributeSpec, AttributeType, from_arrays, infer_attribute_specs,
                       load_npz, load_table, read_geojson_points, save_geojson, save_npz,
                       to_geojson)


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    n = 40
    return pd.DataFrame({
        "X": -0.09 + rng.normal(0, 0.01, n),          # deliberately non-standard column names
        "Y": 51.51 + rng.normal(0, 0.01, n),
        "offence": rng.integers(1, 4, n),
        "severity": rng.normal(5, 1.5, n).round(3),
        "hour": rng.integers(0, 24, n),
        "night": rng.integers(0, 2, n),
        "month": rng.integers(1, 13, n),
        "region": rng.choice(["avon", "kent"], n),
    })


# ---------------------------------------------------------------------------
# load_table
# ---------------------------------------------------------------------------

def test_load_table_csv_keeps_only_requested_columns(tmp_path, table):
    path = tmp_path / "points.csv"
    table.to_csv(path, index=False)
    df = load_table(str(path), lon_col="X", lat_col="Y", type_col="offence",
                    attr_cols=["severity", "night"], time_col="month")
    assert list(df.columns) == ["X", "Y", "offence", "severity", "night", "month"]
    assert len(df) == len(table)


def test_load_table_tsv(tmp_path, table):
    path = tmp_path / "points.tsv"
    table.to_csv(path, index=False, sep="\t")
    df = load_table(str(path), lon_col="X", lat_col="Y", type_col="offence")
    assert len(df) == len(table)


def test_load_table_filter(tmp_path, table):
    path = tmp_path / "points.csv"
    table.to_csv(path, index=False)
    df = load_table(str(path), lon_col="X", lat_col="Y", type_col="offence",
                    filter_col="region", filter_values="avon")
    expected = table.loc[table["region"] == "avon", "X"].to_numpy()
    assert len(df) == len(expected)
    # pandas' CSV writer does not guarantee a bit-exact float round-trip, so compare numerically
    np.testing.assert_allclose(np.sort(df["X"].to_numpy()), np.sort(expected), rtol=0, atol=1e-12)


def test_load_table_missing_column_is_loud(tmp_path, table):
    path = tmp_path / "points.csv"
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="not found"):
        load_table(str(path), lon_col="longitude", lat_col="Y", type_col="offence")


def test_load_table_missing_file():
    with pytest.raises(FileNotFoundError):
        load_table("/nonexistent/nope.csv", lon_col="a", lat_col="b", type_col="c")


def test_load_table_points_npz_to_the_array_reader(tmp_path):
    path = tmp_path / "bundle.npz"
    np.savez(path, coords=np.zeros((2, 2)), types=np.array([1, 2]))
    with pytest.raises(ValueError, match="load_npz"):
        load_table(str(path), lon_col="a", lat_col="b", type_col="c")


def test_parquet_without_engine_gives_actionable_error(tmp_path, table):
    """Parquet needs the [io] extra; if no engine is installed the message must say so."""
    try:
        import pyarrow      # noqa: F401
        have_engine = True
    except ImportError:
        have_engine = False
    try:
        import fastparquet  # noqa: F401
        have_engine = True
    except ImportError:
        pass

    path = tmp_path / "points.parquet"
    if not have_engine:
        path.write_bytes(b"PAR1\nnot really parquet")
        with pytest.raises(ImportError, match=r"asw_stclq\[io\]"):
            load_table(str(path), lon_col="X", lat_col="Y", type_col="offence")
    else:                                          # pragma: no cover - depends on the environment
        table.to_parquet(path)
        df = load_table(str(path), lon_col="X", lat_col="Y", type_col="offence")
        assert len(df) == len(table)


# ---------------------------------------------------------------------------
# GeoJSON
# ---------------------------------------------------------------------------

def test_geojson_round_trip(tmp_path):
    coords = np.array([[-0.09, 51.51], [-0.10, 51.52]])
    props = [{"type_id": 1, "severity": 4.5}, {"type_id": 2, "severity": 7.0}]
    path = tmp_path / "points.geojson"
    save_geojson(str(path), coords, properties=props, values=np.array([1.5, np.nan]),
                 value_name="clq")

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["type"] == "FeatureCollection"
    assert len(payload["features"]) == 2
    assert payload["features"][0]["geometry"]["coordinates"] == [-0.09, 51.51]
    assert payload["features"][1]["properties"]["clq"] is None      # NaN becomes null

    df = read_geojson_points(path)
    np.testing.assert_allclose(df[["longitude", "latitude"]].to_numpy(), coords)
    assert list(df["type_id"]) == [1, 2]


def test_geojson_multipoint_is_exploded(tmp_path):
    payload = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "geometry": {"type": "MultiPoint", "coordinates": [[0.0, 0.0], [1.0, 1.0]]},
            "properties": {"type_id": 7},
        }],
    }
    p = tmp_path / "mp.geojson"
    p.write_text(json.dumps(payload), encoding="utf-8")
    df = read_geojson_points(p)
    assert len(df) == 2
    assert list(df["type_id"]) == [7, 7]


def test_geojson_rejects_polygons(tmp_path):
    payload = {"type": "FeatureCollection", "features": [
        {"type": "Feature",
         "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1]]]},
         "properties": {}}]}
    p = tmp_path / "poly.geojson"
    p.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Point and MultiPoint"):
        read_geojson_points(p)


def test_to_geojson_length_checks():
    coords = np.zeros((3, 2))
    with pytest.raises(ValueError, match="properties has 2 entries"):
        to_geojson(coords, properties=[{}, {}])
    with pytest.raises(ValueError, match="values has 1 entries"):
        to_geojson(coords, values=np.zeros(1))
    with pytest.raises(ValueError, match=r"shape \(n, 2\)"):
        to_geojson(np.zeros(3))


# ---------------------------------------------------------------------------
# Array bundle
# ---------------------------------------------------------------------------

def test_npz_round_trip(tmp_path):
    coords = np.array([[-0.09, 51.51], [-0.10, 51.52], [-0.08, 51.50]])
    types = np.array([1, 2, 1])
    attrs = np.array([[1.0, 0.0], [2.0, 1.0], [3.0, 0.0]])
    path = tmp_path / "b.npz"
    save_npz(str(path), coords, types, attrs)
    got = load_npz(str(path))
    np.testing.assert_allclose(got["coords"], coords)
    np.testing.assert_array_equal(got["types"], types)
    np.testing.assert_allclose(got["attributes"], attrs)


def test_load_npz_reports_missing_keys(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, coords=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="types"):
        load_npz(str(path))


# ---------------------------------------------------------------------------
# from_arrays validation
# ---------------------------------------------------------------------------

def test_from_arrays_accepts_valid_input():
    coords = np.array([[0.0, 0.0], [1.0, 1.0]])
    c, t, a, p = from_arrays(coords, np.array([1, 2]))
    assert c.dtype == np.float64 and t.dtype == np.int64
    assert a is None and p is None


def test_from_arrays_rejects_zero_indexed_labels():
    with pytest.raises(ValueError, match="1-indexed"):
        from_arrays(np.zeros((2, 2)), np.array([0, 1]))


def test_from_arrays_rejects_gaps():
    with pytest.raises(ValueError, match="contiguous"):
        from_arrays(np.zeros((3, 2)), np.array([1, 2, 4]))


def test_from_arrays_rejects_length_mismatch():
    with pytest.raises(ValueError, match="disagree on n"):
        from_arrays(np.zeros((3, 2)), np.array([1, 2]))
    with pytest.raises(ValueError, match="disagree on n"):
        from_arrays(np.zeros((3, 2)), np.array([1, 2, 1]), np.zeros((2, 1)))


def test_from_arrays_rejects_non_finite_attributes():
    with pytest.raises(ValueError, match="NaN"):
        from_arrays(np.zeros((2, 2)), np.array([1, 2]), np.array([[1.0], [np.nan]]))


# ---------------------------------------------------------------------------
# Attribute type inference
# ---------------------------------------------------------------------------

def test_infer_attribute_specs(table):
    specs = infer_attribute_specs(table, ["severity", "hour", "night", "region"])
    by_name = {s.name: s for s in specs}
    assert by_name["severity"].type is AttributeType.CONTINUOUS
    assert by_name["night"].type is AttributeType.BINARY
    assert by_name["region"].type is AttributeType.CATEGORICAL    # non-numeric text
    # 24 levels is past the documented categorical cut-off (10), so an hour-of-day column is
    # treated as continuous. That is a guess the caller is expected to check and override.
    assert by_name["hour"].type is AttributeType.CONTINUOUS
    assert isinstance(specs[0], AttributeSpec)
    assert by_name["severity"].bandwidth and by_name["severity"].bandwidth > 0
    assert by_name["hour"].bandwidth == pytest.approx(3.1976941803440715)


def test_infer_attribute_specs_respects_bandwidth_override(table):
    specs = infer_attribute_specs(table, ["severity"], bandwidths={"severity": 0.17})
    assert specs[0].bandwidth == pytest.approx(0.17)


def test_infer_attribute_specs_rejects_unknown_column(table):
    with pytest.raises(ValueError, match="not in the table"):
        infer_attribute_specs(table, ["nope"])
