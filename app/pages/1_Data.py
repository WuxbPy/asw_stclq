"""Page 1 — dataset loading and column mapping."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from common import (
    ATTRIBUTE_TYPES,
    available_datasets,
    goto,
    init_state,
    load_dataset,
    load_metadata,
    load_type_mapping,
    model_sidebar,
    prepare_dataset,
    show_df,
    show_editor,
)

st.set_page_config(page_title="Data · asw_stclq", page_icon=":material/database:", layout="wide")
init_state()
model_sidebar()

st.title("Data")
st.caption("Load a dataset, tell the app which column is which, and prepare the analysis arrays.")


# ======================================================================================
# 1. Source
# ======================================================================================
st.subheader("1 · Dataset")

regions = available_datasets()
source = st.radio(
    "Source", ["Bundled example dataset", "Upload a CSV"],
    horizontal=True, label_visibility="collapsed",
)

df: pd.DataFrame | None = None
region: str | None = None
default_map: dict = {}

if source == "Bundled example dataset":
    if not regions:
        st.error("No bundled datasets found under `data/`.")
    else:
        region = st.selectbox("Region", regions)
        df = load_dataset(region)
        meta = load_metadata(region)
        if meta:
            c = st.columns(4)
            c[0].metric("Points", f"{meta.get('n_points', 0):,}")
            c[1].metric("Types", meta.get("n_types", "–"))
            c[2].metric("Periods", meta.get("n_periods", "–"))
            c[3].metric("Attributes", meta.get("n_attributes", "–"))
        default_map = {
            "lon": "longitude", "lat": "latitude", "type": "type_id",
            "time": "period_id" if df is not None and "period_id" in df.columns else None,
            "attrs": [c for c in ("severity", "time_of_day", "area_type") if c in df.columns],
        }
        if df is not None:
            st.caption(f"Source: {meta.get('source', 'UK Police open data')} · "
                       f"region: {meta.get('region_name', region)} · "
                       f"licence: Open Government Licence v3.0")
else:
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        try:
            df = pd.read_csv(up)
        except Exception as exc:  # pragma: no cover - user-facing guard
            st.error(f"Could not read the CSV: {exc}")

if df is None:
    st.info("Choose a dataset above to continue.")
    st.stop()

show_df(df.head(50), width="stretch", height=260)
st.caption(f"{len(df):,} rows × {df.shape[1]} columns. Showing the first 50 rows.")


# ======================================================================================
# 2. Column mapping
# ======================================================================================
st.subheader("2 · Column mapping")

cols = list(df.columns)


def _index(options: list, value) -> int:
    return options.index(value) if value in options else 0


c1, c2, c3 = st.columns(3)
with c1:
    lon_col = st.selectbox("Longitude column", cols, index=_index(cols, default_map.get("lon")))
with c2:
    lat_col = st.selectbox("Latitude column", cols, index=_index(cols, default_map.get("lat")))
with c3:
    type_col = st.selectbox("Type (category) column", cols,
                            index=_index(cols, default_map.get("type")))

c4, c5 = st.columns([1, 2])
with c4:
    time_col = st.selectbox("Time-period column (optional)", ["— none —"] + cols,
                            index=_index(["— none —"] + cols, default_map.get("time")))
with c5:
    numeric_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    default_attrs = [a for a in default_map.get("attrs", []) if a in cols]
    attr_cols = st.multiselect(
        "Attribute columns", numeric_cols, default=default_attrs or numeric_cols[:3],
        help="Columns describing each point beyond its type. Must be numeric.",
    )

mapping_ok = bool(attr_cols) and len({lon_col, lat_col, type_col}) == 3
if not attr_cols:
    st.warning("Select at least one attribute column — the estimator weights neighbours by attribute similarity.")
if len({lon_col, lat_col, type_col}) < 3:
    st.error("Longitude, latitude and type must be three different columns.")


# ======================================================================================
# 3. Attribute configuration
# ======================================================================================
st.subheader("3 · Attribute specification")

st.markdown(
    "The kernel depends on the **declared type** of each attribute. A continuous column "
    "handled as categorical, or vice versa, silently changes the weights."
)

existing = {c["name"]: c for c in st.session_state["attr_specs_cfg"]}
rows = []
for col in attr_cols:
    prev = existing.get(col)
    nuniq = int(df[col].nunique(dropna=True))
    guess = "categorical" if nuniq <= 12 else "continuous"
    if prev and prev.get("type") in ATTRIBUTE_TYPES:
        guess = prev["type"]
    rows.append({
        "attribute": col,
        "type": guess,
        "bandwidth": (prev or {}).get("bandwidth") or 0.0,
        "distinct": nuniq,
        "note": "left blank / 0 → Silverman rule" if guess in ("continuous", "ordinal") else "not used",
    })

edited = show_editor(
    pd.DataFrame(rows),
    width="stretch",
    hide_index=True,
    disabled=["attribute", "distinct", "note"],
    column_config={
        "attribute": st.column_config.TextColumn("attribute", width="medium"),
        "type": st.column_config.SelectboxColumn(
            "type", options=ATTRIBUTE_TYPES, required=True, width="small"),
        "bandwidth": st.column_config.NumberColumn(
            "bandwidth", min_value=0.0, step=0.01, format="%.4f", width="small"),
        "distinct": st.column_config.NumberColumn("distinct", width="small"),
        "note": st.column_config.TextColumn("note", width="medium"),
    },
    key="attr_editor",
)

attr_specs_cfg = [
    {"name": r["attribute"], "type": r["type"],
     "bandwidth": float(r["bandwidth"]) if r["bandwidth"] else None}
    for _, r in edited.iterrows()
]
st.session_state["attr_specs_cfg"] = attr_specs_cfg


# ======================================================================================
# 4. Prepare
# ======================================================================================
st.subheader("4 · Prepare")

with st.expander("Data quality checks", expanded=True):
    checks = []
    n_missing = int(df[[lon_col, lat_col, type_col] + attr_cols].isna().sum().sum())
    checks.append(("Missing values in mapped columns", n_missing,
                   "ok" if n_missing == 0 else "warning"))
    lon = pd.to_numeric(df[lon_col], errors="coerce")
    lat = pd.to_numeric(df[lat_col], errors="coerce")
    in_range = bool((lon.between(-180, 180) & lat.between(-90, 90)).all())
    checks.append(("Coordinates inside valid lon/lat ranges", "yes" if in_range else "no",
                   "ok" if in_range else "error"))
    counts = df[type_col].value_counts()
    smallest = int(counts.min()) if len(counts) else 0
    checks.append(("Smallest type group", smallest,
                   "ok" if smallest >= 30 else "warning"))
    for label, value, status in checks:
        icon = {"ok": ":material/check_circle:", "warning": ":material/warning:",
                "error": ":material/error:"}[status]
        st.markdown(f"{icon} **{label}:** {value}")
    st.caption("Small groups make the permutation test unreliable; the engine flags groups "
               "below 30 points.")

if st.button("Prepare dataset", type="primary", disabled=not mapping_ok):
    time_value = None if time_col.startswith("—") else time_col
    mapping = {"lon": lon_col, "lat": lat_col, "type": type_col,
               "time": time_value, "attrs": attr_cols}
    try:
        prepared = prepare_dataset(df, mapping, attr_specs_cfg)
    except Exception as exc:
        st.error(f"Preparation failed: {exc}")
    else:
        prepared["region"] = region
        st.session_state["prepared"] = prepared
        st.session_state["df"] = df
        st.session_state["mapping"] = mapping
        st.session_state["region"] = region
        st.session_state["dataset_label"] = (
            f"{region} (bundled UK Police example)" if region else "uploaded CSV")
        # invalidate stale results from a previous dataset
        st.session_state["result_global"] = None
        st.session_state["result_local"] = None
        st.session_state["inference"] = None
        st.success("Dataset prepared. Continue to **Explore** or jump straight to **Analysis**.")

prepared = st.session_state.get("prepared")
if prepared is not None:
    st.divider()
    st.subheader("Prepared arrays")
    m = st.columns(5)
    m[0].metric("Points", f"{prepared['n_points']:,}")
    m[1].metric("Types", len(prepared["type_names"]))
    m[2].metric("Attributes", len(prepared["attr_cols"]))
    m[3].metric("Periods", 0 if prepared["time_periods"] is None
                else len(np.unique(prepared["time_periods"])))
    m[4].metric("Bandwidth (m)", f"{st.session_state['model_cfg']['bandwidth']:,.0f}")

    st.markdown("**Type labels**")
    show_df(
        pd.DataFrame({"internal": range(1, len(prepared["type_names"]) + 1),
                      "label": prepared["type_names"]}),
        hide_index=True, width="stretch",
    )
    if prepared.get("region"):
        tm = load_type_mapping(prepared["region"])
        if tm is not None:
            with st.expander("Original type mapping from the data bundle"):
                show_df(tm, hide_index=True, width="stretch")

    goto("pages/2_Explore.py", "Next: Explore the data", ":material/arrow_forward:")
