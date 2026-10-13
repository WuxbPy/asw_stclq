"""Page 2 — descriptive exploration and pre-analysis diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from common import (
    bar_figure,
    build_attribute_specs,
    check_attribute_collinearity,
    check_group_sizes,
    diagnostics_table,
    hist_figure,
    init_state,
    line_figure,
    model_sidebar,
    require_data,
    scatter_figure,
    show_df,
    show_fig,
)
from asw_stclq.diagnostics import bandwidth_scale_curve

st.set_page_config(page_title="Explore · asw_stclq", page_icon=":material/scatter_plot:", layout="wide")
init_state()
cfg = model_sidebar()

st.title("Explore")
st.caption("Look at the geometry, the group sizes and the bandwidth scale before trusting any "
           "quotient — most spurious co-location findings come from a bandwidth that is too large.")

if not require_data():
    st.stop()

prepared = st.session_state["prepared"]
df = st.session_state["df"]
coords = prepared["coords"]
types = prepared["types"]
attributes = prepared["attributes"]
labels = prepared["type_labels"]
type_names = prepared["type_names"]
bandwidth = float(cfg["bandwidth"])

st.caption(f"Dataset: **{st.session_state['dataset_label']}** · "
           f"{prepared['n_points']:,} points · {len(type_names)} types · "
           f"{len(prepared['attr_cols'])} attributes · "
           f"bandwidth b = {bandwidth:,.0f} m")


tab_map, tab_groups, tab_attrs, tab_scale = st.tabs(
    ["Geometry", "Group sizes", "Attributes", "Bandwidth scale"]
)


# ======================================================================================
# Geometry
# ======================================================================================
with tab_map:
    st.subheader("Point geometry")
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = scatter_figure(coords[:, 0], coords[:, 1], None,
                             f"All {prepared['n_points']:,} points")
        show_fig(fig)
        st.caption("Basemap-free longitude/latitude scatter: axes are plain decimal degrees, "
                   "no tile service or third-party map SDK is used.")
    with c2:
        counts = pd.Series(types).value_counts().sort_index()
        names = [labels.get(int(t), str(t)) for t in counts.index]
        fig = bar_figure(names, counts.values.tolist(),
                         "Points per type", ylabel="points")
        show_fig(fig)
        show_df(
            pd.DataFrame({"type": names, "points": counts.values,
                          "share": [f"{v / len(types):.1%}" for v in counts.values]}),
            hide_index=True, width="stretch",
        )
    if prepared["time_periods"] is not None:
        st.markdown("**Points per period**")
        pc = pd.Series(prepared["time_periods"]).value_counts().sort_index()
        st.bar_chart(pc, height=220)


# ======================================================================================
# Group sizes
# ======================================================================================
with tab_groups:
    st.subheader("Group sizes")
    res = check_group_sizes(types, min_count=30,
                            n_tests=int(len(types) * len(np.unique(types)) ** 2))
    if res.severity in ("warning", "error"):
        st.warning(" ".join(str(res.message).split()))
    else:
        st.success(" ".join(str(res.message).split()))
    show_df(
        pd.DataFrame({
            "type": [labels.get(int(k), str(k)) for k in res.details.get("counts", {})],
            "points": list(res.details.get("counts", {}).values()),
        }),
        hide_index=True, width="stretch",
    )
    st.caption(f"A local analysis plans {len(types):,} × {len(np.unique(types))}² = "
               f"{len(types) * len(np.unique(types)) ** 2:,} hypothesis tests. Multiple-testing "
               "correction is applied on the Inference page; small groups cannot be rescued by "
               "raising the permutation count.")


# ======================================================================================
# Attributes
# ======================================================================================
with tab_attrs:
    st.subheader("Attribute distributions")
    attr_cols = prepared["attr_cols"]
    if attr_cols:
        ncol = 3
        for start in range(0, len(attr_cols), ncol):
            row = st.columns(ncol)
            for j, col in enumerate(attr_cols[start:start + ncol]):
                with row[j]:
                    vals = attributes[:, start + j]
                    fig = hist_figure(vals, col, xlabel=col)
                    show_fig(fig)
                    st.caption(f"min {np.nanmin(vals):.3g} · median {np.nanmedian(vals):.3g} · "
                               f"max {np.nanmax(vals):.3g}")

    st.divider()
    st.subheader("Attribute–type collinearity")
    specs = build_attribute_specs(df, attr_cols, st.session_state["attr_specs_cfg"])
    col_res = check_attribute_collinearity(attributes, types, specs)
    (st.warning if col_res.severity in ("warning", "error") else st.info)(
        " ".join(str(col_res.message).split()))
    scores = col_res.details.get("scores", {})
    if scores:
        show_df(
            pd.DataFrame({
                "attribute": list(scores.keys()),
                "association with type": [f"{v:.3f}" for v in scores.values()],
            }).sort_values("association with type", ascending=False),
            hide_index=True, width="stretch",
        )
        st.caption("η² for continuous attributes, Cramér's V for categorical ones. Above 0.90 the "
                   "attribute similarity weights degenerate into a recoding of the type labels, "
                   "and the conditional analysis adds nothing beyond them.")


# ======================================================================================
# Bandwidth scale
# ======================================================================================
with tab_scale:
    st.subheader("Neighbourhood fraction ρ(b)")
    st.markdown(
        "ρ = mean number of neighbours within the bandwidth ÷ N. When ρ is not small, the global "
        "quotient is mechanically compressed towards 1 and an apparent absence of co-location "
        "reflects the bandwidth rather than the data (ρ scales roughly as b²)."
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        bw_min = st.number_input("Smallest b (m)", min_value=1.0, value=max(50.0, bandwidth / 10),
                                 step=50.0)
    with c2:
        bw_max = st.number_input("Largest b (m)", min_value=bw_min * 1.1,
                                 value=max(bw_min * 10, bandwidth * 3), step=50.0)
    with c3:
        n_bw = st.slider("Number of bandwidths", 5, 40, 15)

    if bw_max <= bw_min:
        st.error("The largest bandwidth must exceed the smallest.")
    else:
        grid = np.linspace(bw_min, bw_max, int(n_bw))
        with st.spinner("Computing ρ over the bandwidth grid…"):
            rho = bandwidth_scale_curve(coords, grid)
        fig = line_figure(grid, rho, "Neighbourhood fraction vs bandwidth",
                          xlabel="bandwidth b (metres)", ylabel="ρ = mean neighbours / N",
                          hline=float(cfg["rho_max"]),
                          hline_label=f"rho_max = {cfg['rho_max']:.3f}")
        show_fig(fig)

        rho_now = float(bandwidth_scale_curve(coords, [bandwidth])[0])
        m = st.columns(3)
        m[0].metric("ρ at the current b", f"{rho_now:.5f}")
        m[1].metric("Mean neighbours at the current b", f"{rho_now * len(types):,.1f}")
        m[2].metric("Verdict", "ok" if rho_now <= cfg["rho_max"] else "too large")

        if rho_now > cfg["rho_max"]:
            ok = grid[rho <= cfg["rho_max"]]
            suggestion = f"≈ {ok.max():,.0f} m" if ok.size else "below the smallest tested bandwidth"
            st.warning(
                f"ρ = {rho_now:.4f} exceeds rho_max = {cfg['rho_max']:.3f}: each point has on "
                f"average {rho_now * len(types):,.0f} neighbours, which compresses the quotient "
                f"matrix towards 1. Reduce the bandwidth (largest safe value here: {suggestion}) "
                f"or report the results as descriptive only."
            )
        else:
            st.success("ρ is within the recommended range at the current bandwidth.")

        show_df(
            pd.DataFrame({"bandwidth (m)": np.round(grid, 1),
                          "rho": np.round(rho, 6),
                          "mean neighbours": np.round(rho * len(types), 1)}),
            hide_index=True, width="stretch", height=260,
        )
