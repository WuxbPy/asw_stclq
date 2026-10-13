"""Page 3 — run an analysis and inspect the quotients."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from common import (
    build_attribute_specs,
    build_model,
    dataframe_to_csv_bytes,
    diagnostics_banner,
    figure_to_png_bytes,
    find_local_type_index,
    goto,
    heatmap_figure,
    init_state,
    local_to_frame,
    matrix_to_frame,
    model_sidebar,
    require_data,
    run_analysis,
    scatter_figure,
    show_df,
    show_fig,
)

st.set_page_config(page_title="Analysis · asw_stclq", page_icon=":material/play_circle:", layout="wide")
init_state()
cfg = model_sidebar()

st.title("Analysis")
st.caption("Single- or multi-period, global or local. The settings in the sidebar apply to this run.")

if not require_data():
    st.stop()

prepared = st.session_state["prepared"]
df = st.session_state["df"]
type_names = prepared["type_names"]
labels = prepared["type_labels"]
bandwidth = float(cfg["bandwidth"])
has_time = prepared["time_periods"] is not None


# ======================================================================================
# Controls
# ======================================================================================
st.subheader("Run configuration")
c1, c2, c3 = st.columns(3)
with c1:
    kind = st.radio("Output", ["global", "local"], horizontal=True,
                    help="Global compares type pairs overall; local produces one quotient per "
                         "point and per target type.")
with c2:
    mode_options = ["single"] + (["multi"] if has_time else [])
    mode = st.radio("Period structure", mode_options, horizontal=True,
                    help="Multi-period applies the temporal weight between observations in "
                         "different periods." if has_time
                         else "No time column was mapped on the Data page.")
with c3:
    st.metric("Bandwidth b", f"{bandwidth:,.0f} m")
    st.caption(f"Kernel **{cfg['spatial_kernel']}**, "
               f"{'with' if cfg['use_fuzzy'] else 'without'} fuzzy shell, "
               f"attribute weights {'on' if cfg['use_attribute_weights'] else 'off'}.")

if mode == "multi" and not has_time:
    st.error("Multi-period mode requires a time column.")
    st.stop()

run = st.button("Run analysis", type="primary")
if run:
    specs = build_attribute_specs(df, prepared["attr_cols"], st.session_state["attr_specs_cfg"])
    model = build_model(specs, cfg)
    with st.spinner(f"Running {mode}-period {kind} analysis…"):
        try:
            res, warns = run_analysis(model, prepared, mode, kind, bandwidth)
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            st.stop()
    res["_mode"] = mode
    res["_kind"] = kind
    res["_kernel"] = cfg["spatial_kernel"]
    res["_fuzzy"] = cfg["use_fuzzy"]
    res["_cutoff_factor"] = cfg["spatial_cutoff_factor"]
    res["_warnings"] = warns
    st.session_state[f"result_{kind}"] = res
    st.session_state["result_kind"] = kind
    st.session_state["result_model"] = model
    st.session_state[f"result_{'local' if kind == 'global' else 'global'}"] = None
    st.session_state["inference"] = None

res = st.session_state.get(f"result_{kind}")
if res is None:
    st.info("Press **Run analysis** to compute the quotients.")
    st.stop()

# The result may belong to the other kind if the radio was just switched.
if res.get("_kind") != kind:
    st.info(f"A **{res.get('_kind')}** result is stored. Press **Run analysis** to compute the "
            f"{kind} variant as well.")
    st.stop()


# ======================================================================================
# Diagnostics
# ======================================================================================
st.divider()
diagnostics_banner(st.session_state.get("diagnostics") or [])
for w in res.get("_warnings", []):
    with st.expander("Engine warning"):
        st.text(w)


# ======================================================================================
# Global results
# ======================================================================================
if kind == "global":
    matrix = np.asarray(res["mc_gclq"], dtype=np.float64)
    names = list(type_names)[: matrix.shape[0]]

    st.divider()
    st.subheader("Global quotient matrix")
    st.markdown(
        "`CLQ[a, b]` is how much more (or less) often a point of type *a* has a type-*b* "
        "neighbour than type *b*'s overall share would predict. **1.0 = no co-location.** "
        "Values above 1 indicate attraction, below 1 indicate avoidance."
    )

    c1, c2 = st.columns([3, 2])
    with c1:
        fig = heatmap_figure(matrix, names, "Global ASW-STCLQ")
        show_fig(fig)
    with c2:
        show_df(matrix_to_frame(matrix, names), width="stretch")
        if mode == "multi":
            st.caption("Multi-period: quotients use the temporal weight "
                       f"`{cfg['temporal_weight_type']}` between periods.")
        st.download_button(
            "Download matrix (CSV)",
            data=dataframe_to_csv_bytes(
                matrix_to_frame(matrix, names).reset_index().rename(
                    columns={"source \\ target": "source_type"})),
            file_name="asw_stclq_global_matrix.csv", mime="text/csv",
        )
        st.download_button(
            "Download heat map (PNG)",
            data=figure_to_png_bytes(fig),
            file_name="asw_stclq_global_heatmap.png", mime="image/png",
        )

    with st.expander("Engine summary report"):
        try:
            model = st.session_state.get("result_model")
            st.code(model.summary_report(res, "global") if model else "(model unavailable)",
                    language="text")
        except Exception as exc:  # pragma: no cover - defensive
            st.text(f"summary_report unavailable: {exc}")


# ======================================================================================
# Local results
# ======================================================================================
else:
    lclq = np.asarray(res["mc_lclq"], dtype=np.float64)
    types = np.asarray(res["types"])

    st.divider()
    st.subheader("Local quotients")

    target_options = ["own type"] + [f"{labels.get(i + 1, i + 1)}"
                                     for i in range(lclq.shape[1])]
    choice = st.selectbox("Target type", target_options,
                          help="'own type' plots each point's quotient towards its own category.")
    target_is_own = choice == "own type"
    target_idx = None
    if not target_is_own:
        target_idx = find_local_type_index(target_options, choice, labels)

    frame = local_to_frame(res, prepared, None if target_is_own else target_idx)
    values = frame["local_clq"].to_numpy()

    m = st.columns(4)
    m[0].metric("Points", f"{len(frame):,}")
    m[1].metric("Median", f"{np.nanmedian(values):.3f}")
    m[2].metric("Above 1", f"{np.nanmean(values > 1):.1%}")
    m[3].metric("Max", f"{np.nanmax(values):.3f}" if np.isfinite(values).any() else "–")

    c1, c2 = st.columns([2, 3])
    with c1:
        fig = scatter_figure(frame["lon"], frame["lat"], values,
                             f"Local CLQ towards {choice}", "local CLQ")
        show_fig(fig)
        st.caption("Basemap-free longitude/latitude scatter — no tile service is used.")
    with c2:
        top_n = st.slider("Show top / bottom N points", 5, 100, 20)
        ordered = frame.sort_values("local_clq", ascending=False)
        st.markdown(f"**Top {top_n}**")
        show_df(ordered.head(top_n), hide_index=True, width="stretch", height=240)
        st.markdown(f"**Bottom {top_n}**")
        show_df(ordered.tail(top_n).iloc[::-1], hide_index=True,
                     width="stretch", height=240)

    st.download_button(
        "Download point-level results (CSV)",
        data=dataframe_to_csv_bytes(frame),
        file_name="asw_stclq_local_results.csv", mime="text/csv",
    )
    st.caption(f"Local analysis produces one quotient per point; significance requires the "
               f"permutation test on the **Inference** page "
               f"({len(types) * lclq.shape[1] ** 2:,} tests — multiple-testing correction is "
               "applied there).")

st.divider()
goto("pages/4_Inference.py", "Next: test significance", ":material/arrow_forward:")
