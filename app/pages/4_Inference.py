"""Page 4 — permutation inference and the calibrated conditional test."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from common import (
    bar_figure,
    build_attribute_specs,
    build_model,
    dataframe_to_csv_bytes,
    diagnostics_banner,
    goto,
    heatmap_figure,
    init_state,
    matrix_to_frame,
    model_sidebar,
    require_data,
    show_df,
    show_fig,
)

st.set_page_config(page_title="Inference · asw_stclq", page_icon=":material/functions:", layout="wide")
init_state()
cfg = model_sidebar()

st.title("Inference")
st.caption("Permutation p-values, multiple-testing correction and the calibrated conditional "
           "localisation test.")

if not require_data():
    st.stop()

prepared = st.session_state["prepared"]
df = st.session_state["df"]
type_names = prepared["type_names"]
labels = prepared["type_labels"]
bandwidth = float(cfg["bandwidth"])
has_time = prepared["time_periods"] is not None

tab_mc, tab_cond = st.tabs(["Monte Carlo permutation test", "Conditional localisation"])


# ======================================================================================
# Tab 1 — Monte Carlo
# ======================================================================================
with tab_mc:
    st.markdown(
        "The null hypothesis is **no co-location**: type labels are permuted over the fixed point "
        "locations. Observed values are compared against the permutation distribution to obtain "
        "one-tailed *attraction*, one-tailed *repulsion*, and two-tailed p-values."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        level = st.radio("Level", ["global", "local"], horizontal=True)
    with c2:
        n_perm = st.number_input("Permutations", min_value=19, max_value=20000,
                                 value=999 if level == "global" else 99, step=10,
                                 help="Local tests are far more expensive; use a small count "
                                      "there and raise it only if needed.")
    with c3:
        alpha = st.number_input("Significance level alpha", min_value=0.001, max_value=0.5,
                                value=0.05, step=0.005, format="%.3f")
    with c4:
        use_seed = st.checkbox("Reproducible seed", value=True,
                               help="Fixes the permutation seed so the same settings give the "
                                    "same p-values; the seed is shown with the results.")
        seed = st.number_input("Seed", min_value=0, max_value=2**31 - 1, value=2026, step=1,
                               disabled=not use_seed) if use_seed else None

    use_multi = st.checkbox("Include time periods (multi-period permutation)",
                            value=False, disabled=not has_time)
    correction = st.radio(
        "Multiple-testing correction", ["FDR (Benjamini–Hochberg)", "Bonferroni", "None"],
        horizontal=True,
        help="A local analysis runs N x K x K tests, so an uncorrected 0.05 threshold produces "
             "false positives by construction.",
    )

    if st.button("Run permutation test", type="primary"):
        specs = build_attribute_specs(df, prepared["attr_cols"], st.session_state["attr_specs_cfg"])
        model = build_model(specs, cfg)
        periods = prepared["time_periods"] if use_multi else None
        with st.spinner(f"Running {n_perm} permutations at the {level} level…"):
            try:
                if level == "global":
                    out = model.monte_carlo_test_global(
                        prepared["coords"], prepared["types"], prepared["attributes"],
                        bandwidth, n_permutations=int(n_perm), time_periods=periods,
                        alpha=float(alpha), seed=(int(seed) if seed is not None else None))
                else:
                    out = model.monte_carlo_test_local(
                        prepared["coords"], prepared["types"], prepared["attributes"],
                        bandwidth, n_permutations=int(n_perm), time_periods=periods,
                        alpha=float(alpha), seed=(int(seed) if seed is not None else None))
            except Exception as exc:
                st.error(f"Permutation test failed: {exc}")
                st.stop()
        st.session_state["inference"] = {
            "level": level, "result": out, "alpha": float(alpha),
            "n_permutations": int(n_perm), "correction": correction,
            "seed": (int(seed) if seed is not None else None),
        }
        st.success(f"Completed {n_perm} permutations."
                   + (f" Seed {int(seed)}." if seed is not None else " Seed: none (random)."))

    inf = st.session_state.get("inference")
    if inf is None:
        st.info("Configure the test above and press **Run permutation test**.")
    elif inf["level"] != level:
        st.info(f"A **{inf['level']}** test is stored. Press **Run permutation test** to compute "
                f"the {level} variant as well.")
    else:
        out = inf["result"]
        obs = np.asarray(out.get("observed_gclq", out.get("observed_lclq")))
        names = list(type_names)[: obs.shape[-1]]

        st.divider()
        if level == "global":
            st.subheader("Global p-values")
            if correction.startswith("FDR"):
                pmat, sig_key = out["p_attract_fdr"], "significant_fdr"
            elif correction.startswith("Bonferroni"):
                pmat, sig_key = out["p_attract_bonferroni"], "significant_bonferroni"
            else:
                pmat, sig_key = out["p_attract"], "significant"

            c1, c2 = st.columns([3, 2])
            with c1:
                fig = heatmap_figure(np.asarray(pmat, dtype=np.float64), names,
                                     f"Attraction p-values ({correction})", vcenter=0.5)
                show_fig(fig)
            with c2:
                show_df(matrix_to_frame(np.asarray(pmat), names, "source \\ target"),
                             width="stretch")
                n_sig = int(np.sum(np.asarray(out[sig_key])))
                st.metric(f"Significant pairs (alpha = {inf['alpha']:.3f})",
                          f"{n_sig} / {obs.shape[0] ** 2}")
                st.caption(f"{out['n_tests']:,} tests. Pseudo-confidence interval from the "
                           f"permutation distribution:")
                ci = pd.DataFrame({
                    "lower": np.asarray(out["pseudo_ci_lower"]),
                    "observed": obs,
                    "upper": np.asarray(out["pseudo_ci_upper"]),
                }, index=names)
                show_df(ci.round(4), width="stretch")

            st.markdown("**Pseudo-confidence intervals** — a pair whose interval excludes 1.0 "
                        "shows evidence of non-random co-location.")
            ci_long = pd.DataFrame({
                "source": np.repeat(names, len(names)),
                "target": np.tile(names, len(names)),
                "lower": np.asarray(out["pseudo_ci_lower"]).ravel(),
                "observed": obs.ravel(),
                "upper": np.asarray(out["pseudo_ci_upper"]).ravel(),
            })
            ci_long["excludes 1"] = (ci_long["lower"] > 1) | (ci_long["upper"] < 1)
            show_df(ci_long.round(4), hide_index=True, width="stretch", height=280)
            st.download_button(
                "Download global inference (CSV)",
                data=dataframe_to_csv_bytes(pd.DataFrame({
                    "source": np.repeat(names, len(names)),
                    "target": np.tile(names, len(names)),
                    "observed": obs.ravel(),
                    "p_attract": np.asarray(out["p_attract"]).ravel(),
                    "p_repel": np.asarray(out["p_repel"]).ravel(),
                    "p_two_sided": np.asarray(out["p_two_sided"]).ravel(),
                    "p_attract_fdr": np.asarray(out["p_attract_fdr"]).ravel(),
                    "p_attract_bonferroni": np.asarray(out["p_attract_bonferroni"]).ravel(),
                    "pseudo_ci_lower": np.asarray(out["pseudo_ci_lower"]).ravel(),
                    "pseudo_ci_upper": np.asarray(out["pseudo_ci_upper"]).ravel(),
                })),
                file_name="asw_stclq_global_inference.csv", mime="text/csv",
            )

        else:
            st.subheader("Local significance")
            types = np.asarray(prepared["types"])
            lclq = np.asarray(out["observed_lclq"])
            src_idx = types.astype(int) - 1
            pkey = ("p_attract_fdr" if correction.startswith("FDR")
                    else "p_attract_bonferroni" if correction.startswith("Bonferroni")
                    else "p_attract")
            pval = np.asarray(out[pkey])
            own = lclq[np.arange(len(types)), src_idx, src_idx]
            own_p = pval[np.arange(len(types)), src_idx, src_idx]

            frame = pd.DataFrame({
                "point_id": np.arange(1, len(types) + 1),
                "lon": np.asarray(prepared["coords"])[:, 0],
                "lat": np.asarray(prepared["coords"])[:, 1],
                "source_type": [labels.get(int(t), str(t)) for t in types],
                "local_clq": own,
                "p_value": own_p,
                "significant": own_p < inf["alpha"],
            })
            m = st.columns(4)
            m[0].metric("Tests", f"{out['n_tests']:,}")
            m[1].metric(f"Significant (alpha={inf['alpha']:.3f})",
                        f"{int(frame['significant'].sum()):,} / {len(frame):,}")
            m[2].metric("Median p", f"{np.nanmedian(own_p):.4f}")
            m[3].metric("Correction", correction)

            show_df(frame.sort_values("p_value").head(300),
                         hide_index=True, width="stretch", height=340)
            st.caption("Showing the 300 most significant points (own-type quotients). "
                       "The full table is in the download.")
            sig_counts = frame.groupby("source_type")["significant"].sum().sort_values(
                ascending=False)
            fig = bar_figure(sig_counts.index.tolist(), sig_counts.values.tolist(),
                             "Significant points per source type", ylabel="points")
            show_fig(fig)

            st.download_button(
                "Download point-level inference (CSV)",
                data=dataframe_to_csv_bytes(frame),
                file_name="asw_stclq_local_inference.csv", mime="text/csv",
            )


# ======================================================================================
# Tab 2 — conditional localisation
# ======================================================================================
with tab_cond:
    st.markdown(
        "**Why this test exists.** Under attribute weighting, permuting the *group labels* is not "
        "a valid null: it destroys the attribute structure too, so the null distribution is too "
        "narrow and the Type I error inflates. Permuting the *attribute column* instead keeps the "
        "marginal distribution of the attribute and the geometry of the weights while breaking "
        "the attribute–spatial association — that is the calibrated test."
    )

    n_types = len(type_names)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        src_choice = st.selectbox("Source type", [labels.get(i + 1, i + 1)
                                                  for i in range(n_types)])
    with c2:
        tgt_choice = st.selectbox("Target type", [labels.get(i + 1, i + 1)
                                                  for i in range(n_types)])
    with c3:
        z_attr = st.selectbox("Conditioning attribute", prepared["attr_cols"])
    with c4:
        n_perm_c = st.number_input("Permutations", min_value=19, max_value=5000, value=499, step=10)

    z_idx = prepared["attr_cols"].index(z_attr)
    z_vals = np.asarray(prepared["attributes"])[:, z_idx]
    lo, hi = float(np.nanmin(z_vals)), float(np.nanmax(z_vals))
    z_range = st.slider(f"Conditioning interval on '{z_attr}' (0-based index {z_idx})",
                        min_value=lo, max_value=hi,
                        value=(float(np.nanpercentile(z_vals, 25)),
                               float(np.nanpercentile(z_vals, 75))))

    c5, c6 = st.columns(2)
    with c5:
        do_calibrated = st.checkbox("Run calibrated test (permute attributes)", value=True)
    with c6:
        do_naive = st.checkbox("Also run the naive comparison (permute labels)", value=False,
                               help="Uncalibrated; included only to show the difference.")

    n_in = int(np.sum((z_vals >= z_range[0]) & (z_vals <= z_range[1])))
    if n_in < 5 or (len(z_vals) - n_in) < 5:
        st.warning(f"Only {n_in} points fall inside the interval; the test needs at least 5 on "
                   "each side.")

    if st.button("Run conditional test", type="primary"):
        specs = build_attribute_specs(df, prepared["attr_cols"], st.session_state["attr_specs_cfg"])
        model = build_model(specs, cfg)
        from asw_stclq import conditional_localization_test, oracle_subgroup_analysis

        src_id = [labels.get(i + 1, i + 1) for i in range(n_types)].index(src_choice) + 1
        tgt_id = [labels.get(i + 1, i + 1) for i in range(n_types)].index(tgt_choice) + 1

        results = {}
        with st.spinner("Running conditional permutations…"):
            try:
                if do_calibrated:
                    results["attribute (calibrated)"] = conditional_localization_test(
                        model, prepared["coords"], prepared["types"], prepared["attributes"],
                        bandwidth, src_id, tgt_id, z_index=z_idx, z_range=tuple(z_range),
                        n_permutations=int(n_perm_c), permute="attribute")
                if do_naive:
                    results["label (naive, uncalibrated)"] = conditional_localization_test(
                        model, prepared["coords"], prepared["types"], prepared["attributes"],
                        bandwidth, src_id, tgt_id, z_index=z_idx, z_range=tuple(z_range),
                        n_permutations=int(n_perm_c), permute="label")
                results["oracle subgroup baseline"] = oracle_subgroup_analysis(
                    specs, prepared["coords"], prepared["types"], prepared["attributes"],
                    bandwidth, src_id, tgt_id, z_index=z_idx, z_range=tuple(z_range),
                    n_permutations=min(int(n_perm_c), 199))
            except Exception as exc:
                st.error(f"Conditional test failed: {exc}")
                st.stop()
        st.session_state["conditional"] = results

    cond = st.session_state.get("conditional")
    if cond:
        st.divider()
        rows = []
        for name, r in cond.items():
            if "diff_obs" in r:
                rows.append({
                    "test": name,
                    "mean inside": round(float(r["mean_in"]), 4),
                    "mean outside": round(float(r["mean_out"]), 4),
                    "difference": round(float(r["diff_obs"]), 4),
                    "p-value": round(float(r["p_value"]), 4),
                    "n inside": r["n_in"], "n outside": r["n_out"],
                })
            else:
                rows.append({
                    "test": name, "mean inside": "–", "mean outside": "–",
                    "difference": (None if not np.isfinite(r["mc_clq"]) else round(r["mc_clq"], 4)),
                    "p-value": (None if not np.isfinite(r["p_value"]) else round(r["p_value"], 4)),
                    "n inside": r["n_subset"], "n outside": len(prepared["types"]) - r["n_subset"],
                })
        show_df(pd.DataFrame(rows), hide_index=True, width="stretch")

        cal = cond.get("attribute (calibrated)")
        nai = cond.get("label (naive, uncalibrated)")
        if cal and nai and np.isfinite(cal["p_value"]) and np.isfinite(nai["p_value"]):
            if nai["p_value"] < cal["p_value"]:
                st.info(
                    f"The naive label permutation gives p = {nai['p_value']:.4f} against the "
                    f"calibrated p = {cal['p_value']:.4f}. The gap is the Type I inflation the "
                    "calibrated test removes — quote the calibrated value."
                )
        if cal:
            st.metric("Calibrated p-value", f"{cal['p_value']:.4f}",
                      delta=("significant" if cal["p_value"] < 0.05 else "not significant"),
                      delta_color="off")

st.divider()
goto("pages/5_Diagnostics_and_Export.py", "Next: diagnostics and export",
     ":material/arrow_forward:")
