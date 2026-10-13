"""Headless smoke tests for the Streamlit GUI.

These drive the real multipage app through ``streamlit.testing.v1.AppTest`` — no browser is
needed and no HTTP server is started. They exist to catch the failure modes that are easy to
introduce and hard to notice: a page that raises during an ordinary render, a cross-page link
that only works under one entry point, and a page whose configuration cannot actually be pushed
through the estimator.

Navigation always goes through ``app/streamlit_app.py`` (the real entry point) followed by
``AppTest.switch_page``; running a page file as a standalone script would not register the
``pages/`` directory and would test something the user never runs.

Requires the ``gui`` extra: ``pip install -e ".[gui]"``. Skipped automatically when Streamlit is
not installed, so the core test suite still runs in a minimal environment.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit", reason="GUI extra not installed")

from streamlit.testing.v1 import AppTest  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
APP_DIR = REPO / "app"
ENTRY = APP_DIR / "streamlit_app.py"
DATA = REPO / "data"
REGION = "City_of_London_Police"
N_POINTS = 600          # keep Numba compile + permutations quick
TIMEOUT = 900


@pytest.fixture(scope="module", autouse=True)
def _import_paths():
    """Make ``common`` and a non-installed ``src/`` layout importable."""
    for p in (str(APP_DIR), str(REPO / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)
    yield


@pytest.fixture(scope="module")
def prepared() -> dict:
    """A small but real prepared dataset, built through the app's own helper."""
    import common

    df = pd.read_csv(DATA / f"{REGION}_asw_stclq_data.csv").head(N_POINTS)
    mapping = {"lon": "longitude", "lat": "latitude", "type": "type_id",
               "time": "period_id", "attrs": ["severity", "time_of_day", "area_type"]}
    out = common.prepare_dataset(df, mapping, [
        {"name": "severity", "type": "continuous", "bandwidth": None},
        {"name": "time_of_day", "type": "categorical", "bandwidth": None},
        {"name": "area_type", "type": "categorical", "bandwidth": None},
    ])
    out["region"] = REGION
    return out


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    return pd.read_csv(DATA / f"{REGION}_asw_stclq_data.csv").head(N_POINTS)


def _app(state: dict | None = None) -> AppTest:
    at = AppTest.from_file(str(ENTRY), default_timeout=TIMEOUT)
    at.run()
    for k, v in (state or {}).items():
        at.session_state[k] = v
    return at


def _goto(page: str, state: dict | None = None) -> AppTest:
    at = _app(state)
    at.switch_page(f"pages/{page}")
    at.run()
    return at


def _fail(at: AppTest) -> str:
    return "\n".join(str(e.value) for e in at.exception) if at.exception else ""


def _texts(at: AppTest) -> str:
    """All visible text of a page, regardless of which element produced it."""
    parts = [str(e.value) for attr in ("title", "header", "subheader", "markdown",
                                       "caption", "text", "code", "info", "warning",
                                       "success", "error")
             for e in getattr(at, attr, [])]
    return "\n".join(parts)


def _click(at: AppTest, fragment: str) -> AppTest:
    """Click the first button whose label contains ``fragment``."""
    for b in at.button:
        if fragment.lower() in str(b.label).lower():
            return b.click().run()
    labels = [str(b.label) for b in at.button]
    raise AssertionError(f"No button matching {fragment!r}; buttons present: {labels}")


# ======================================================================================
# Landing page
# ======================================================================================
def test_landing_page_renders():
    at = _app()
    assert not at.exception, _fail(at)
    assert "asw_stclq" in _texts(at)


def test_landing_page_lists_bundled_datasets():
    at = _app()
    assert REGION in _texts(at), "the bundled dataset is not advertised on the landing page"


# ======================================================================================
# Every page renders
# ======================================================================================
@pytest.mark.parametrize("page", [
    "1_Data.py", "2_Explore.py", "3_Analysis.py", "4_Inference.py",
    "5_Diagnostics_and_Export.py",
])
def test_page_renders_without_data(page: str):
    """Without a dataset the pages must warn and stop, not crash."""
    at = _goto(page)
    assert not at.exception, f"{page}:\n{_fail(at)}"


@pytest.mark.parametrize("page", [
    "2_Explore.py", "3_Analysis.py", "4_Inference.py", "5_Diagnostics_and_Export.py",
])
def test_page_renders_with_prepared_data(page: str, prepared: dict, raw_df: pd.DataFrame):
    at = _goto(page, {"prepared": prepared, "df": raw_df,
                      "dataset_label": f"{REGION} (bundled UK Police example)"})
    assert not at.exception, f"{page}:\n{_fail(at)}"


def test_pages_without_data_point_the_user_at_the_data_page():
    at = _goto("3_Analysis.py")
    assert "Data" in _texts(at)


# ======================================================================================
# Data page: full prepare flow
# ======================================================================================
def test_data_page_prepares_a_dataset():
    at = _goto("1_Data.py", {"prepared": None})
    assert at.session_state["prepared"] is None, "prepared state must start empty"
    at = _click(at, "Prepare dataset")
    assert not at.exception, _fail(at)
    got = at.session_state["prepared"]
    assert got is not None, "pressing Prepare did not populate the session state"
    assert got["n_points"] > 0
    assert got["coords"].shape[1] == 2
    assert got["attributes"].shape[1] == 3
    assert len(got["type_names"]) == int(np.max(got["types"]))


def test_data_page_publishes_the_mapping_it_used():
    at = _click(_goto("1_Data.py", {"prepared": None}), "Prepare dataset")
    mapping = at.session_state["mapping"]
    assert mapping["lon"] == "longitude" and mapping["lat"] == "latitude"
    assert mapping["type"] == "type_id"
    assert mapping["time"] == "period_id"
    assert len(mapping["attrs"]) == 3


# ======================================================================================
# End-to-end: run the estimator from the Analysis page
# ======================================================================================
def test_analysis_page_runs_a_global_quotient(prepared: dict, raw_df: pd.DataFrame):
    at = _goto("3_Analysis.py", {"prepared": prepared, "df": raw_df,
                                 "dataset_label": "smoke test"})
    at = _click(at, "Run analysis")
    assert not at.exception, _fail(at)
    res = at.session_state["result_global"]
    assert res is not None, "Run analysis did not store a global result"
    matrix = np.asarray(res["mc_gclq"])
    assert matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1]
    assert np.isfinite(matrix).all()


#: Fully explicit configuration, injected into the session so the reference model below is
#: determined without relying on any of the app's own defaults (Silverman bandwidths, and so on).
EXPLICIT_SPECS = [
    {"name": "severity", "type": "continuous", "bandwidth": 0.17},
    {"name": "time_of_day", "type": "categorical", "bandwidth": None},
    {"name": "area_type", "type": "categorical", "bandwidth": None},
]


def _explicit_state(prepared: dict, raw_df: pd.DataFrame) -> dict:
    import common

    return {"prepared": prepared, "df": raw_df, "dataset_label": "smoke test",
            "attr_specs_cfg": [dict(s) for s in EXPLICIT_SPECS],
            "model_cfg": common.default_model_cfg()}


def test_analysis_page_result_matches_the_library(prepared: dict, raw_df: pd.DataFrame):
    """The GUI must not reimplement anything: same inputs, same numbers as the API."""
    from asw_stclq import ASW_STCLQ, AttributeSpec, AttributeType

    specs = [
        AttributeSpec("severity", AttributeType.CONTINUOUS, bandwidth=0.17),
        AttributeSpec("time_of_day", AttributeType.CATEGORICAL),
        AttributeSpec("area_type", AttributeType.CATEGORICAL),
    ]
    model = ASW_STCLQ(attribute_specs=specs, spatial_kernel="gaussian",
                      spatial_cutoff_factor=3.0, temporal_weight_type="inverse_dt",
                      temporal_bandwidth=1.0, use_attribute_weights=True,
                      n_jobs=-1, verbose=False, diagnostics=False)
    ref = model.single_period_global_asw_stclq(
        prepared["coords"], prepared["types"], prepared["attributes"], 500.0)

    at = _goto("3_Analysis.py", _explicit_state(prepared, raw_df))
    at = _click(at, "Run analysis")
    assert not at.exception, _fail(at)
    got = np.asarray(at.session_state["result_global"]["mc_gclq"])
    np.testing.assert_allclose(got, np.asarray(ref["mc_gclq"]), atol=1e-10)


def test_analysis_page_records_the_diagnostics(prepared: dict, raw_df: pd.DataFrame):
    at = _click(_goto("3_Analysis.py", {"prepared": prepared, "df": raw_df,
                                        "dataset_label": "smoke test"}), "Run analysis")
    assert not at.exception, _fail(at)
    diags = at.session_state["diagnostics"]
    assert diags, "the analysis did not store its diagnostics"


# ======================================================================================
# Diagnostics page
# ======================================================================================
def test_diagnostics_page_runs_the_full_report(prepared: dict, raw_df: pd.DataFrame):
    at = _goto("5_Diagnostics_and_Export.py",
               {"prepared": prepared, "df": raw_df, "dataset_label": "smoke test"})
    at = _click(at, "Run diagnostics")
    assert not at.exception, _fail(at)
    diags = at.session_state["diagnostics"]
    assert diags, "the diagnostics page returned no results"
    assert {"bandwidth_scale", "group_sizes"} <= {d.name for d in diags}


def test_diagnostics_page_offers_bandwidth_estimation(prepared: dict, raw_df: pd.DataFrame):
    at = _click(_goto("5_Diagnostics_and_Export.py",
                      {"prepared": prepared, "df": raw_df, "dataset_label": "smoke test"}),
                "Estimate attribute bandwidths")
    assert not at.exception, _fail(at)
    tbl = at.session_state["attr_bw_table"]
    assert tbl is not None and len(tbl) >= 1
    assert "bandwidth" in tbl.columns


# ======================================================================================
# Library contracts the GUI depends on
# ======================================================================================
def test_unknown_kernel_is_rejected_by_the_library():
    """The GUI relies on this validation; guard it so a silent fallback cannot creep back."""
    from asw_stclq import ASW_STCLQ, AttributeSpec, AttributeType

    with pytest.raises(ValueError):
        ASW_STCLQ(attribute_specs=[AttributeSpec("z", AttributeType.CONTINUOUS)],
                  spatial_kernel="not-a-kernel", verbose=False)


def test_run_analysis_rejects_multi_period_without_a_time_column(prepared: dict):
    import common

    no_time = dict(prepared)
    no_time["time_periods"] = None
    with pytest.raises(ValueError):
        common.run_analysis(model=None, prepared=no_time, mode="multi", kind="global",
                            bandwidth=500.0)


def test_attribute_specs_survive_a_missing_dataframe():
    """Pages may render without the raw table in session state; specs must still build."""
    import common

    specs = common.build_attribute_specs(None, ["a", "b"],
                                         [{"name": "a", "type": "continuous",
                                           "bandwidth": None},
                                          {"name": "b", "type": "categorical",
                                           "bandwidth": None}])
    assert [s.name for s in specs] == ["a", "b"]
    assert specs[0].bandwidth is None
    assert specs[1].categories is None
