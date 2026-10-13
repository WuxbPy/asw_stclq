"""
Result conveniences: direction labels and tidy tables
======================================================

The direction rule is the part worth testing: reading the clustering direction off a two-tailed
p-value is a real and common error, and it is silent.
"""

import numpy as np
import pandas as pd
import pytest

from asw_stclq import (ASW_STCLQ, ATTRACTION, RANDOM, REPULSION, AttributeSpec, AttributeType,
                       classify, global_to_dataframe, local_to_dataframe)


def test_classify_scalars():
    assert classify(2.0, 0.01, 0.60) == ATTRACTION
    assert classify(0.2, 0.70, 0.01) == REPULSION
    assert classify(1.0, 0.40, 0.50) == RANDOM


def test_classify_without_repulsion_degrades_to_two_way():
    assert classify(2.0, 0.01) == ATTRACTION
    assert classify(2.0, 0.30) == RANDOM


def test_classify_both_tails_picks_the_smaller_p():
    assert classify(2.0, 0.01, 0.02) == ATTRACTION
    assert classify(2.0, 0.03, 0.001) == REPULSION


def test_classify_vectorised():
    clq = np.array([[2.0, 0.2], [1.0, 3.0]])
    pa = np.array([[0.01, 0.7], [0.4, 0.02]])
    pr = np.array([[0.6, 0.01], [0.5, 0.8]])
    got = classify(clq, pa, pr)
    assert got.shape == (2, 2)
    assert got[0, 0] == ATTRACTION
    assert got[0, 1] == REPULSION
    assert got[1, 0] == RANDOM
    assert got[1, 1] == ATTRACTION


def test_classify_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="disagree on shape"):
        classify(np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((3, 3)))


# ---------------------------------------------------------------------------

K = 3


def _mat(seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.5, 2.0, (K, K))


def test_global_to_dataframe_shape_and_labels():
    g = _mat()
    pa = np.full((K, K), 0.4)
    pa[0, 0] = 0.001
    df = global_to_dataframe(g, p_attract=pa, p_repel=np.full((K, K), 0.5),
                             type_names={1: "Burglary", 2: "Robbery", 3: "Theft"})
    assert len(df) == K * K
    assert list(df.columns[:5]) == ["source_type", "target_type", "source_name",
                                    "target_name", "clq"]
    assert df.loc[0, "source_name"] == "Burglary"
    assert df.loc[0, "direction"] == ATTRACTION
    assert bool(df.loc[0, "significant"]) is True
    assert df.loc[1, "direction"] == RANDOM


def test_global_to_dataframe_default_names_and_extra():
    df = global_to_dataframe(_mat(), p_attract=np.full((K, K), 0.5),
                             extra={"p_attract_bonferroni": np.full((K, K), 0.7)})
    assert df.loc[0, "source_name"] == "Type_1"
    assert "p_attract_bonferroni" in df.columns
    assert "direction" in df.columns


def test_global_to_dataframe_rejects_bad_shapes():
    with pytest.raises(ValueError, match="square"):
        global_to_dataframe(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="p_attract has shape"):
        global_to_dataframe(np.zeros((2, 2)), p_attract=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="type_names has 2 entries"):
        global_to_dataframe(np.zeros((3, 3)), type_names=["a", "b"])


def test_local_to_dataframe_layout():
    n = 5
    rng = np.random.default_rng(2)
    lclq = rng.uniform(0.5, 1.5, (n, K, K))
    coords = np.column_stack([-0.09 + rng.normal(0, 0.01, n), 51.51 + rng.normal(0, 0.01, n)])
    types = np.array([1, 2, 3, 1, 2])
    pa = np.full((n, K, K), 0.5)
    pr = np.full((n, K, K), 0.5)
    df = local_to_dataframe(lclq, coords, types, p_attract=pa, p_repel=pr,
                            type_names=["A", "B", "C"], point_ids=list("abcde"))
    assert len(df) == n * K                       # one row per point x target type
    first = df.iloc[0]
    assert first["point_id"] == "a"
    assert first["source_type"] == 1 and first["source_name"] == "A"
    assert first["lclq"] == pytest.approx(lclq[0, 0, 0])
    np.testing.assert_allclose(df["longitude"].to_numpy()[:K], coords[0, 0])


def test_local_to_dataframe_uses_each_points_own_source_row():
    n = 2
    lclq = np.zeros((n, K, K))
    lclq[1, 1, 0] = 9.0                            # point 2 is type 2 -> row index 1
    coords = np.zeros((n, 2))
    df = local_to_dataframe(lclq, coords, np.array([1, 2]))
    assert df.iloc[K]["lclq"] == pytest.approx(9.0)


def test_local_to_dataframe_validates():
    with pytest.raises(ValueError, match=r"shape \(n, K, K\)"):
        local_to_dataframe(np.zeros((2, 3)), np.zeros((2, 2)), np.array([1, 2]))
    with pytest.raises(ValueError, match="coords has 3 rows"):
        local_to_dataframe(np.zeros((2, 2, 2)), np.zeros((3, 2)), np.array([1, 2]))
    with pytest.raises(ValueError, match="outside 1..2"):
        local_to_dataframe(np.zeros((2, 2, 2)), np.zeros((2, 2)), np.array([1, 5]))


# ---------------------------------------------------------------------------
# Integration with the export methods
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def model():
    specs = [AttributeSpec("severity", AttributeType.CONTINUOUS, bandwidth=1.2),
             AttributeSpec("time_of_day", AttributeType.CATEGORICAL)]
    return ASW_STCLQ(attribute_specs=specs, use_attribute_weights=True, verbose=False, n_jobs=1)


def test_export_csv_global(tmp_path, model, synth):
    res = model.monte_carlo_test_global(synth["coords"], synth["types"], synth["attributes"],
                                        800.0, n_permutations=9, seed=1)
    out = tmp_path / "global.csv"
    model.export_results_to_csv(res, str(out), analysis_type="global")
    df = pd.read_csv(out)
    assert len(df) == int(synth["types"].max()) ** 2
    assert {"source_type", "target_type", "clq", "p_attract", "direction"} <= set(df.columns)


def test_export_geojson_local(tmp_path, model, synth):
    res = model.single_period_local_asw_stclq(synth["coords"], synth["types"],
                                              synth["attributes"], 800.0)
    out = tmp_path / "local.geojson"
    model.export_results_to_geojson(res, str(out))
    from asw_stclq import read_geojson_points
    df = read_geojson_points(out)
    assert len(df) == synth["n"] * int(synth["types"].max())
    assert {"point_id", "source_type", "target_type", "lclq"} <= set(df.columns)


def test_export_geojson_refuses_global(tmp_path, model, synth):
    res = model.single_period_global_asw_stclq(synth["coords"], synth["types"],
                                               synth["attributes"], 800.0)
    with pytest.raises(ValueError, match="no geometry"):
        model.export_results_to_geojson(res, str(tmp_path / "x.geojson"))


def test_export_csv_rejects_unknown_analysis_type(tmp_path, model, synth):
    res = model.single_period_global_asw_stclq(synth["coords"], synth["types"],
                                               synth["attributes"], 800.0)
    with pytest.raises(ValueError, match="analysis_type must be"):
        model.export_results_to_csv(res, str(tmp_path / "x.csv"), analysis_type="sideways")
