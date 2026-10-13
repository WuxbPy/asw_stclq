"""asw_stclq — interactive GUI.

Run from the repository root:

    pip install -e ".[gui]"
    streamlit run app/streamlit_app.py

Pages are discovered from ``app/pages/``; this file is the landing page.
"""

from __future__ import annotations

import streamlit as st

from common import REPO_DIR, available_datasets, goto, init_state

st.set_page_config(
    page_title="asw_stclq",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_state()

st.title("asw_stclq")
st.caption("Attribute-Similarity-Weighted Spatiotemporal Co-location Quotient — "
           "interactive toolkit for calibrated spatio-temporal co-location analysis "
           "in the social sciences.")

left, right = st.columns([3, 2], gap="large")

with left:
    st.markdown(
        """
### What this app does

It puts the whole estimator family behind a point-and-click interface, so a study can be
set up, checked and exported without writing Python:

- **One weight engine.** Every family member is a product of the same four components —
  spatial, temporal, attribute and fuzzy — combined as
  `w = w_s · w_t · w_a · w_f`. Turning a component off degenerates cleanly to the
  corresponding simpler estimator (GCLQ / LCLQ / GTWCLQ / FGWCLQ).
- **Guard-rails are on by default.** Diagnostics run automatically and flag a bandwidth
  whose neighbourhood fraction ρ collapses the quotient towards 1, attributes that are
  collinear with the type labels, and parameters that are silently inert.
- **Calibrated inference.** Traditional group-label permutation is invalid under attribute
  weighting; the Inference page runs the attribute-conditional permutation test instead.

### Workflow

| Step | Page | What you do |
|---|---|---|
| 1 | **Data** | Load a bundled dataset or upload a CSV; map the longitude / latitude / type / attribute / time columns and set each attribute's type. |
| 2 | **Explore** | Inspect group sizes, the ρ–bandwidth curve and attribute–type collinearity *before* trusting any quotient. |
| 3 | **Analysis** | Pick single/multi-period × global/local, choose the spatial kernel and bandwidth, run, and read the quotient matrix and the point-level map. |
| 4 | **Inference** | Monte Carlo permutation p-values, pseudo-confidence intervals, multiple-testing correction, and the calibrated conditional localisation test. |
| 5 | **Diagnostics & Export** | Full diagnostic report, automatic bandwidth selection, and CSV / report export. |

Model settings (bandwidth, kernel, temporal weight, fuzzy shell, parallelism) live in the
**sidebar on every page**, so a change made on one page is visible everywhere.
        """
    )

with right:
    st.markdown("### Bundled example data")
    regions = available_datasets()
    if regions:
        st.markdown(
            "Both datasets are processed **UK Police open data** (Open Government Licence v3.0), "
            "redistributed so the paper's examples and figures are reproducible.\n\n"
            + "\n".join(f"- `{r}`" for r in regions)
        )
    else:
        st.info("No bundled datasets found under `data/`; upload a CSV on the Data page instead.")

    st.warning(
        "**Caveat.** Neither UK Police dataset supplies genuine attribute fields, so "
        "`severity`, `time_of_day` and `area_type` are *constructed*. Results on these data "
        "demonstrate the workflow, diagnostics and performance only — they are **not** "
        "substantive empirical findings."
    )

    with st.expander("Repository layout"):
        st.code(
            "asw_stclq/\n"
            "├── src/asw_stclq/     library (core, fast, fuzzy, diagnostics, conditional)\n"
            "├── app/               this Streamlit GUI\n"
            "├── data/              bundled example datasets\n"
            "├── examples/          runnable Python scripts\n"
            "├── figures/           paper figures\n"
            "├── scripts/           plotting and benchmark scripts\n"
            "└── tests/             test suite",
            language="text",
        )

st.divider()

st.subheader("Start here")
c1, c2, c3 = st.columns(3)
with c1:
    goto("pages/1_Data.py", "1 · Load data", ":material/database:")
    st.caption("Bundled dataset or your own CSV, plus column mapping.")
with c2:
    goto("pages/2_Explore.py", "2 · Explore", ":material/scatter_plot:")
    st.caption("Group sizes, ρ–bandwidth curve, attribute–type collinearity.")
with c3:
    goto("pages/3_Analysis.py", "3 · Run analysis", ":material/play_circle:")
    st.caption("Global and local quotients with a chosen kernel and bandwidth.")

st.caption(f"Repository root: `{REPO_DIR}`")
