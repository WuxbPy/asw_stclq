"""Page 5 — full diagnostics, bandwidth selection and export."""

from __future__ import annotations

import contextlib
import io
import json

import numpy as np
import pandas as pd
import streamlit as st

from common import (
    ATTRIBUTE_TYPES,
    AttributeBandwidthSelector,
    AttributeType,
    build_attribute_specs,
    build_model,
    dataframe_to_csv_bytes,
    diagnostics_banner,
    diagnostics_table,
    format_report,
    init_state,
    local_to_frame,
    matrix_to_frame,
    model_sidebar,
    require_data,
    run_diagnostics,
    show_df,
)
from asw_stclq.diagnostics import bandwidth_scale_curve

st.set_page_config(page_title="Diagnostics & Export · asw_stclq",
                   page_icon=":material/fact_check:", layout="wide")
init_state()
cfg = model_sidebar()

st.title("Diagnostics & Export")
st.caption("Run every guard-rail check, pick bandwidths automatically, and export the results.")

if not require_data():
    st.stop()

prepared = st.session_state["prepared"]
df = st.session_state["df"]
bandwidth = float(cfg["bandwidth"])
specs = build_attribute_specs(df, prepared["attr_cols"], st.session_state["attr_specs_cfg"])
spec_type = {s.name: s.type.value for s in specs}


# ======================================================================================
# Export helpers (defined before the tabs, since Streamlit runs the module top to bottom)
# ======================================================================================
def npz_bytes(prepped: dict) -> bytes:
    buf = io.BytesIO()
    payload = {"coords": prepped["coords"], "types": prepped["types"],
               "attributes": prepped["attributes"]}
    if prepped["time_periods"] is not None:
        payload["time_periods"] = prepped["time_periods"]
    np.savez_compressed(buf, **payload)
    return buf.getvalue()


def run_log(prepped: dict, conf: dict, bw: float, stamp: str) -> str:
    n_periods = (0 if prepped["time_periods"] is None
                 else len(np.unique(prepped["time_periods"])))
    lines = [
        "asw_stclq — session run log",
        "=" * 64,
        f"Exported at:        {stamp}",
        f"Dataset:            {st.session_state.get('dataset_label')}",
        f"Points:             {prepped['n_points']:,}",
        f"Types:              {', '.join(map(str, prepped['type_names']))}",
        f"Attributes:         {', '.join(prepped['attr_cols'])}",
        f"Periods:            {n_periods}",
        "",
        "Model settings",
        "-" * 64,
        f"Spatial bandwidth:  {bw:,.1f} m",
        f"Spatial kernel:     {conf['spatial_kernel']}",
        f"Cutoff factor:      {conf['spatial_cutoff_factor']}",
        f"Temporal weight:    {conf['temporal_weight_type']} (tau = {conf['temporal_bandwidth']})",
        f"Attribute weights:  {conf['use_attribute_weights']}",
        f"Fuzzy outer d2:     {conf['fuzzy_outer_bandwidth'] if conf['use_fuzzy'] else 'disabled'}",
        f"rho_max:            {conf['rho_max']}",
        "",
        "Attribute specification",
        "-" * 64,
    ]
    for s in specs:
        lines.append(f"  {s.name}: type={s.type.value}, bandwidth={s.bandwidth}")
    lines += ["", "Diagnostics", "-" * 64]
    diags = st.session_state.get("diagnostics") or []
    for d in diags:
        lines.append(f"[{d.severity.upper():7s}] {d.name}: {' '.join(str(d.message).split())}")
    if not diags:
        lines.append("(not run in this session)")
    return "\n".join(lines) + "\n"


tab_diag, tab_bw, tab_export = st.tabs(["Full diagnostic report", "Bandwidth selection", "Export"])


# ======================================================================================
# Diagnostics
# ======================================================================================
with tab_diag:
    st.markdown(
        "Diagnostics are the part of the toolkit that stops a plausible-looking but "
        "uninterpretable result from being reported. They run automatically at every analysis "
        "entry point; here you can run the whole set explicitly."
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        min_group = st.number_input("Minimum group size", min_value=5, max_value=500,
                                    value=30, step=5)
    with c2:
        sample_n = st.number_input("Sampling size for rho", min_value=200, max_value=200000,
                                   value=5000, step=500)
    with c3:
        seed = st.number_input("Random seed", min_value=0, max_value=99999, value=0, step=1)

    if st.button("Run diagnostics", type="primary"):
        with st.spinner("Running diagnostics…"):
            res = run_diagnostics(
                coords=prepared["coords"], types=prepared["types"],
                attributes=prepared["attributes"], attribute_specs=specs,
                bandwidth=bandwidth,
                use_attribute_weights=bool(cfg["use_attribute_weights"]),
                temporal_weight_type=cfg["temporal_weight_type"],
                spatial_cutoff_factor=float(cfg["spatial_cutoff_factor"]),
                spatial_kernel=cfg["spatial_kernel"],
                fuzzy_outer_bandwidth=(cfg["fuzzy_outer_bandwidth"] if cfg["use_fuzzy"] else None),
                rho_max=float(cfg["rho_max"]),
                min_group_size=int(min_group), sample=int(sample_n), seed=int(seed),
            )
        st.session_state["diagnostics"] = list(res)
        st.session_state["diag_report"] = format_report(res, only_problems=False)

    diags = st.session_state.get("diagnostics")
    if not diags:
        st.info("Press **Run diagnostics** to evaluate the current configuration.")
    else:
        diagnostics_banner(diags)
        show_df(diagnostics_table(diags), hide_index=True, width="stretch")

        report_text = st.session_state.get("diag_report", format_report(diags, only_problems=False))
        st.markdown("**Full report**")
        st.code(report_text, language="text")
        st.download_button(
            "Download diagnostic report (TXT)", data=report_text.encode("utf-8"),
            file_name="asw_stclq_diagnostics.txt", mime="text/plain",
        )
        with st.expander("Raw diagnostic objects (JSON)"):
            st.json([{
                "name": d.name, "severity": d.severity,
                "value": None if d.value is None else float(d.value),
                "threshold": None if d.threshold is None else float(d.threshold),
                "message": " ".join(str(d.message).split()),
                "details": {k: (v if not isinstance(v, np.ndarray) else v.tolist())
                            for k, v in (d.details or {}).items()},
            } for d in diags])


# ======================================================================================
# Bandwidth selection
# ======================================================================================
with tab_bw:
    st.markdown(
        "The bandwidth is the single most consequential choice. Two things must hold at once: "
        "rho must stay small (see the Explore page), and the attribute bandwidths must match the "
        "scale of each attribute."
    )

    st.subheader("Spatial bandwidth")
    c1, c2, c3 = st.columns(3)
    with c1:
        method = st.selectbox("Method", ["auto", "knn", "crossval", "variogram"])
    with c2:
        min_bw = st.number_input("Minimum (m)", min_value=10.0, value=500.0, step=100.0)
    with c3:
        max_bw = st.number_input("Maximum (m)", min_value=min_bw * 2, value=50000.0, step=500.0)

    if st.button("Optimise spatial bandwidth"):
        model = build_model(specs, cfg)
        with st.spinner("Searching over candidate bandwidths…"):
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    out = model.optimize_spatial_bandwidth(
                        prepared["coords"], prepared["types"], prepared["attributes"],
                        method=method, min_bw=float(min_bw), max_bw=float(max_bw),
                        n_candidates=20)
            except Exception as exc:
                st.error(f"Bandwidth optimisation failed: {exc}")
            else:
                st.session_state["bw_suggestion"] = out
                st.success(f"Suggested bandwidth: **{out['optimal_bandwidth']:,.0f} m** "
                           f"(method: {out['method']})")

    sug = st.session_state.get("bw_suggestion")
    if sug:
        rho_at = float(bandwidth_scale_curve(prepared["coords"],
                                             [sug["optimal_bandwidth"]])[0])
        m = st.columns(3)
        m[0].metric("Suggested b", f"{sug['optimal_bandwidth']:,.0f} m")
        m[1].metric("rho at the suggestion", f"{rho_at:.5f}")
        m[2].metric("Mean nearest-neighbour distance", f"{sug['mean_nnd']:,.0f} m")
        if rho_at > cfg["rho_max"]:
            st.warning(f"rho = {rho_at:.4f} at the suggested bandwidth exceeds rho_max = "
                       f"{cfg['rho_max']:.3f}. Prefer the largest bandwidth that keeps rho within "
                       "the threshold, and report the choice as a sensitivity decision.")
        else:
            st.success("The suggested bandwidth satisfies the rho constraint.")
        st.caption("Set the sidebar bandwidth to this value to apply it.")

    st.divider()
    st.subheader("Attribute bandwidths")
    st.markdown("Continuous and ordinal attributes need a bandwidth on their own scale. "
                "Silverman's rule is the cheap default; cross-validation and maximum likelihood "
                "are more accurate and slower.")
    c4, c5 = st.columns(2)
    with c4:
        method_a = st.selectbox("Estimator",
                                ["silverman", "scott", "std", "adaptive", "cv",
                                 "maximum_likelihood"], key="attr_bw_method")
    with c5:
        cols_to_estimate = st.multiselect(
            "Columns", prepared["attr_cols"],
            default=[c for c in prepared["attr_cols"]
                     if spec_type.get(c) in ("continuous", "ordinal")] or prepared["attr_cols"])

    if st.button("Estimate attribute bandwidths", disabled=not cols_to_estimate):
        rows = []
        for col in cols_to_estimate:
            j = prepared["attr_cols"].index(col)
            col_data = np.asarray(prepared["attributes"], dtype=np.float64)[:, j]
            atype = spec_type.get(col, "continuous")
            row = {"attribute": col, "declared type": atype,
                   "min": float(np.nanmin(col_data)), "max": float(np.nanmax(col_data))}
            if atype not in ("continuous", "ordinal"):
                row["bandwidth"] = None
                row["note"] = "not used by categorical / binary kernels"
                rows.append(row)
                continue
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    bw = AttributeBandwidthSelector.select_bandwidth(
                        col_data, AttributeType(atype), method=method_a, return_details=False)
                row["bandwidth"] = round(float(bw), 6)
                row["note"] = method_a
            except Exception as exc:
                row["bandwidth"] = None
                row["note"] = f"failed: {exc}"
            rows.append(row)
        st.session_state["attr_bw_table"] = pd.DataFrame(rows)

    tbl = st.session_state.get("attr_bw_table")
    if tbl is not None:
        show_df(tbl, hide_index=True, width="stretch")
        st.caption("Enter these values in the bandwidth column of the attribute table on the "
                   "**Data** page.")


# ======================================================================================
# Export
# ======================================================================================
with tab_export:
    st.markdown("Everything this session produced, in a form you can drop into an appendix.")

    stamp = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    settings = {
        "dataset": st.session_state.get("dataset_label"),
        "n_points": prepared["n_points"],
        "n_types": len(prepared["type_names"]),
        "attributes": prepared["attr_cols"],
        "attribute_types": spec_type,
        "bandwidth_m": bandwidth,
        "spatial_kernel": cfg["spatial_kernel"],
        "spatial_cutoff_factor": (None if cfg["spatial_kernel"] in ("box", "epanechnikov")
                                  else cfg["spatial_cutoff_factor"]),
        "temporal_weight_type": cfg["temporal_weight_type"],
        "temporal_bandwidth": cfg["temporal_bandwidth"],
        "use_attribute_weights": cfg["use_attribute_weights"],
        "fuzzy_outer_bandwidth_m": cfg["fuzzy_outer_bandwidth"] if cfg["use_fuzzy"] else None,
        "rho_max": cfg["rho_max"],
        "exported_at": stamp,
    }
    st.subheader("Run settings")
    st.json(settings)
    st.download_button(
        "Download run settings (JSON)",
        data=json.dumps(settings, indent=2).encode("utf-8"),
        file_name="asw_stclq_run_settings.json", mime="application/json",
    )

    st.divider()
    st.subheader("Results")
    c1, c2 = st.columns(2)
    with c1:
        res_g = st.session_state.get("result_global")
        if res_g is not None:
            mat = matrix_to_frame(np.asarray(res_g["mc_gclq"]), prepared["type_names"])
            st.download_button(
                "Global matrix (CSV)",
                data=dataframe_to_csv_bytes(mat.reset_index().rename(
                    columns={"source \\ target": "source_type"})),
                file_name="asw_stclq_global_matrix.csv", mime="text/csv",
            )
        else:
            st.button("Global matrix (CSV)", disabled=True,
                      help="Run a global analysis on the Analysis page first.")
    with c2:
        res_l = st.session_state.get("result_local")
        if res_l is not None:
            st.download_button(
                "Local point-level results (CSV)",
                data=dataframe_to_csv_bytes(local_to_frame(res_l, prepared, None)),
                file_name="asw_stclq_local_results.csv", mime="text/csv",
            )
        else:
            st.button("Local point-level results (CSV)", disabled=True,
                      help="Run a local analysis on the Analysis page first.")

    st.divider()
    st.subheader("Prepared data and run log")
    c3, c4 = st.columns(2)
    with c3:
        st.download_button(
            "Prepared arrays (NPZ)", data=npz_bytes(prepared),
            file_name="asw_stclq_prepared_arrays.npz", mime="application/octet-stream",
        )
        st.caption("Contains `coords`, `types`, `attributes` and (when mapped) `time_periods` — "
                   "exactly what the Python API consumes.")
    with c4:
        st.download_button(
            "Run log (TXT)", data=run_log(prepared, cfg, bandwidth, stamp).encode("utf-8"),
            file_name="asw_stclq_run_log.txt", mime="text/plain",
        )
        st.caption("Settings, attribute specification and every diagnostic message, for an "
                   "appendix or a methods paragraph.")
