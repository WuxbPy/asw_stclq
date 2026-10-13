"""Shared helpers for the asw_stclq Streamlit GUI.

Every page imports from this module and communicates through ``st.session_state``.
The session-state contract is documented in ``_api_notes.md``.
"""

from __future__ import annotations

import io
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------------------
# Import path: make ``src/`` importable when the package has not been pip-installed.
# --------------------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
REPO_DIR = APP_DIR.parent
DATA_DIR = REPO_DIR / "data"
FIG_DIR = REPO_DIR / "figures"
_SRC = REPO_DIR / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from asw_stclq import (  # noqa: E402
    ASW_STCLQ,
    AttributeBandwidthSelector,
    AttributeSpec,
    AttributeType,
    DEFAULT_RHO_MAX,
    DiagnosticResult,
    KernelType,
    TemporalWeightType,
    benjamini_hochberg_fdr,
    bonferroni_correction,
    check_attribute_collinearity,
    check_group_sizes,
    conditional_localization_test,
    create_attribute_specs_from_df,
    format_report,
    fuzzy_bandwidth_rule_of_thumb,
    neighbourhood_fraction,
    oracle_subgroup_analysis,
    prepare_asw_stclq_data,
    run_diagnostics,
)
from asw_stclq.diagnostics import bandwidth_scale_curve  # noqa: E402  (not re-exported)

__all__ = [
    "APP_DIR", "REPO_DIR", "DATA_DIR", "FIG_DIR",
    "available_datasets", "load_dataset", "load_type_mapping", "load_metadata",
    "init_state", "require_data", "require_result", "goto",
    "model_sidebar", "build_model", "build_attribute_specs",
    "run_analysis", "prepare_dataset",
    "capture_warnings",
    "heatmap_figure", "scatter_figure", "bar_figure", "line_figure", "hist_figure",
    "diagnostics_table", "diagnostics_banner", "matrix_to_frame", "local_to_frame",
    "find_local_type_index", "categorical_values",
    "dataframe_to_csv_bytes", "figure_to_png_bytes", "default_model_cfg",
    "show_fig", "show_df", "show_editor",
    "ATTRIBUTE_TYPES", "SPATIAL_KERNELS", "TEMPORAL_WEIGHTS", "KERNEL_NOTES",
]

ATTRIBUTE_TYPES = ["continuous", "categorical", "ordinal", "binary"]
SPATIAL_KERNELS = ["gaussian", "box", "inverse_distance", "epanechnikov"]
TEMPORAL_WEIGHTS = ["inverse_dt", "exponential", "none", "inverse_n", "inverse_n_squared"]

KERNEL_NOTES = {
    "gaussian": "exp(-0.5 (d/b)^2) — infinite support, truncated at cutoff_factor x b",
    "box": "1 if d <= b else 0 — bounded support; 'cutoff factor' is never read",
    "inverse_distance": "1/(d+eps), truncated at cutoff_factor x b — b only sets the truncation",
    "epanechnikov": "0.75 (1-(d/b)^2) if d <= b else 0 — bounded support; 'cutoff factor' is never read",
}
BOUNDED_SUPPORT_KERNELS = {"box", "epanechnikov"}


# ======================================================================================
# Dataset loading
# ======================================================================================
def available_datasets() -> List[str]:
    """Region prefixes of the bundled example datasets."""
    if not DATA_DIR.is_dir():
        return []
    return sorted(p.name.replace("_asw_stclq_data.csv", "")
                  for p in DATA_DIR.glob("*_asw_stclq_data.csv"))


@st.cache_data(show_spinner=False)
def load_dataset(region: str) -> pd.DataFrame:
    """Load one of the bundled UK Police example datasets."""
    path = DATA_DIR / f"{region}_asw_stclq_data.csv"
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_type_mapping(region: str) -> Optional[pd.DataFrame]:
    path = DATA_DIR / f"{region}_type_mapping.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_data(show_spinner=False)
def load_metadata(region: str) -> Dict[str, Any]:
    import json

    path = DATA_DIR / f"{region}_metadata.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


# ======================================================================================
# Session state
# ======================================================================================
_STATE_DEFAULTS: Dict[str, Any] = {
    "df": None,
    "dataset_label": None,
    "region": None,
    "mapping": None,
    "attr_specs_cfg": [],
    "prepared": None,
    "model_cfg": None,
    "result_global": None,
    "result_local": None,
    "result_kind": None,
    "inference": None,
    "diagnostics": None,
}


def init_state() -> None:
    """Create the session-state keys once, with sane defaults."""
    for k, v in _STATE_DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v
    if st.session_state["model_cfg"] is None:
        st.session_state["model_cfg"] = default_model_cfg()


def default_model_cfg() -> Dict[str, Any]:
    return {
        "bandwidth": 500.0,
        "spatial_kernel": "gaussian",
        "spatial_cutoff_factor": 3.0,
        "temporal_weight_type": "inverse_dt",
        "temporal_bandwidth": 1.0,
        "use_fuzzy": False,
        "fuzzy_outer_bandwidth": None,
        "use_attribute_weights": True,
        "n_jobs": -1,
        "rho_max": DEFAULT_RHO_MAX,
    }


def goto(path: str, label: str, icon: Optional[str] = None, **kwargs) -> None:
    """Render a cross-page link, tolerating entry points without a page registry.

    ``st.page_link`` raises ``StreamlitPageNotFoundError`` when the running script was not
    launched as the multipage entry point — for example during development, when a single
    page file is started with ``streamlit run app/pages/3_Analysis.py``. A convenience link
    must never take a page down, so the failure degrades to a plain caption.
    """
    try:
        st.page_link(path, label=label, icon=icon, **kwargs)
    except Exception:
        st.caption(f"{label} — `{path}`")


def require_data() -> bool:
    """Guard for pages that need prepared data. Renders guidance when missing."""
    if st.session_state.get("prepared") is None:
        st.warning("No dataset prepared yet. Go to **Data** and load one first.")
        goto("pages/1_Data.py", "Go to Data", ":material/database:")
        return False
    return True


def require_result(kind: str = "global") -> bool:
    """Guard for pages that need a completed analysis."""
    if st.session_state.get(f"result_{kind}") is None:
        st.warning(f"No {kind} result yet. Run an analysis first.")
        goto("pages/3_Analysis.py", "Go to Analysis", ":material/play_circle:")
        return False
    return True


# ======================================================================================
# Model construction
# ======================================================================================
def categorical_values(df: pd.DataFrame, col: str, max_levels: int = 60) -> bool:
    """Heuristic: treat a column as categorical when it has few distinct values."""
    try:
        return df[col].nunique(dropna=True) <= max_levels
    except Exception:  # pragma: no cover - defensive
        return False


def build_attribute_specs(df: Optional[pd.DataFrame],
                          attr_cols: Sequence[str],
                          attr_specs_cfg: Sequence[Dict[str, Any]]) -> List[AttributeSpec]:
    """Turn the GUI's per-column configuration into ``AttributeSpec`` objects.

    A bandwidth left empty is filled from Silverman's rule for continuous / ordinal
    columns, so the user never has to invent a number. ``df`` may be ``None`` when the
    raw table is no longer in the session; the bandwidth and the category list are then
    left unset and the engine decides.
    """
    by_name = {c["name"]: c for c in attr_specs_cfg}
    specs: List[AttributeSpec] = []
    for col in attr_cols:
        cfg = by_name.get(col, {"type": "continuous", "bandwidth": None})
        atype = AttributeType(cfg.get("type", "continuous"))
        bw = cfg.get("bandwidth")
        has_col = df is not None and col in df.columns
        if bw in (None, "", 0) and has_col:
            if atype in (AttributeType.CONTINUOUS, AttributeType.ORDINAL):
                try:
                    bw = float(AttributeBandwidthSelector.silverman_rule(
                        np.asarray(df[col], dtype=np.float64)))
                except Exception:
                    bw = None
        specs.append(AttributeSpec(
            name=col,
            type=atype,
            bandwidth=float(bw) if bw not in (None, "") else None,
            categories=(sorted(pd.unique(df[col].dropna()).tolist())
                        if has_col and atype in (AttributeType.CATEGORICAL,
                                                 AttributeType.BINARY)
                        else None),
        ))
    return specs


def build_model(attribute_specs: List[AttributeSpec],
                cfg: Dict[str, Any]) -> ASW_STCLQ:
    """Construct an ``ASW_STCLQ`` from the shared sidebar configuration."""
    fuzzy_d2 = cfg.get("fuzzy_outer_bandwidth") if cfg.get("use_fuzzy") else None
    return ASW_STCLQ(
        attribute_specs=attribute_specs,
        spatial_kernel=cfg.get("spatial_kernel", "gaussian"),
        temporal_weight_type=cfg.get("temporal_weight_type", "inverse_dt"),
        temporal_bandwidth=float(cfg.get("temporal_bandwidth", 1.0)),
        spatial_cutoff_factor=float(cfg.get("spatial_cutoff_factor", 3.0)),
        fuzzy_outer_bandwidth=(float(fuzzy_d2) if fuzzy_d2 else None),
        n_jobs=int(cfg.get("n_jobs", -1)),
        use_attribute_weights=bool(cfg.get("use_attribute_weights", True)),
        verbose=False,          # the GUI renders results; keep the console clean
        diagnostics=True,
        rho_max=float(cfg.get("rho_max", DEFAULT_RHO_MAX)),
    )


def model_sidebar() -> Dict[str, Any]:
    """Render the shared configuration controls and return the resulting config.

    Kept identical on every page so a setting changed on one page is visible on the
    others; the dictionary is mirrored into ``st.session_state['model_cfg']``.
    """
    cfg = dict(st.session_state.get("model_cfg") or default_model_cfg())

    with st.sidebar:
        st.header("Model settings")

        cfg["bandwidth"] = st.number_input(
            "Spatial bandwidth b (metres)",
            min_value=1.0, value=float(cfg["bandwidth"]), step=50.0, format="%.1f",
            help="Core bandwidth d1. Distances are metric; the search radius is "
                 "cutoff_factor x b (or b itself for bounded-support kernels).",
        )

        cfg["spatial_kernel"] = st.selectbox(
            "Spatial kernel", SPATIAL_KERNELS,
            index=SPATIAL_KERNELS.index(cfg.get("spatial_kernel", "gaussian")),
        )
        st.caption(KERNEL_NOTES[cfg["spatial_kernel"]])

        bounded = cfg["spatial_kernel"] in BOUNDED_SUPPORT_KERNELS
        cfg["spatial_cutoff_factor"] = st.number_input(
            "Spatial cutoff factor", min_value=1.0, max_value=10.0,
            value=float(cfg["spatial_cutoff_factor"]), step=0.5,
            disabled=bounded,
            help=("Not read by the box / Epanechnikov kernels, which vanish exactly at b."
                  if bounded else
                  "Truncation radius = factor x b. Raise it only if the kernel has not "
                  "decayed to ~0 at that distance."),
        )

        cfg["temporal_weight_type"] = st.selectbox(
            "Temporal weight", TEMPORAL_WEIGHTS,
            index=TEMPORAL_WEIGHTS.index(cfg.get("temporal_weight_type", "inverse_dt")),
            help="Only used by the multi-period modes.",
        )
        if cfg["temporal_weight_type"] == "exponential":
            cfg["temporal_bandwidth"] = st.number_input(
                "Temporal bandwidth tau", min_value=0.01,
                value=float(cfg["temporal_bandwidth"]), step=0.5, format="%.2f",
            )

        st.divider()
        cfg["use_attribute_weights"] = st.checkbox(
            "Use attribute weights", value=bool(cfg.get("use_attribute_weights", True)),
            help="Off => the estimator collapses to the purely spatial GTWCLQ.",
        )

        cfg["use_fuzzy"] = st.checkbox(
            "Fuzzy neighbourhood (FGWCLQ)", value=bool(cfg.get("use_fuzzy", False)),
            help="Adds the piecewise-linear membership U(d) on the shell [d1, d2]. "
                 "Off is bit-for-bit identical to the plain engine.",
        )
        if cfg["use_fuzzy"]:
            prepared = st.session_state.get("prepared")
            default_d2 = float(cfg.get("fuzzy_outer_bandwidth") or 0.0)
            if default_d2 <= cfg["bandwidth"]:
                default_d2 = float(cfg["bandwidth"]) * 2.0
                if prepared is not None:
                    try:
                        default_d2 = float(fuzzy_bandwidth_rule_of_thumb(prepared["coords"]))
                    except Exception:
                        pass
            cfg["fuzzy_outer_bandwidth"] = st.number_input(
                "Outer bandwidth d2 (metres)", min_value=float(cfg["bandwidth"]) + 1.0,
                value=max(default_d2, float(cfg["bandwidth"]) + 1.0), step=50.0,
                format="%.1f",
                help="Must exceed d1. Also replaces cutoff_factor x b as the truncation radius.",
            )
            if cfg["fuzzy_outer_bandwidth"] <= cfg["bandwidth"]:
                st.error("d2 must be greater than d1.")
        else:
            cfg["fuzzy_outer_bandwidth"] = None

        st.divider()
        cfg["n_jobs"] = st.number_input(
            "Parallel jobs (-1 = all cores)", min_value=-1, max_value=256,
            value=int(cfg.get("n_jobs", -1)), step=1,
            help="Worker processes for the permutation tests on the Inference page "
                 "(-1 = all cores, 1 = serial). The permutation seeds are drawn once and "
                 "handed out by index, so serial and parallel give identical p-values. "
                 "Single runs (Analysis page) are unaffected: those are already threaded "
                 "inside the kernel. Set 1 if you are already running something else in "
                 "parallel. On platforms without fork (Windows) this is ignored.",
        )
        cfg["rho_max"] = st.number_input(
            "Max neighbourhood fraction rho", min_value=0.001, max_value=1.0,
            value=float(cfg.get("rho_max", DEFAULT_RHO_MAX)), step=0.005, format="%.3f",
            help="Diagnostics warn when rho = mean neighbours / N exceeds this.",
        )

    st.session_state["model_cfg"] = cfg
    return cfg


# ======================================================================================
# Running an analysis
# ======================================================================================
class capture_warnings:
    """Context manager collecting ``warnings`` raised inside the block.

    The analysis entry points turn diagnostics into ``UserWarning``; Streamlit would
    otherwise print them to the server console where the user never sees them.
    """

    def __enter__(self):
        self._cm = warnings.catch_warnings(record=True)
        self.records = self._cm.__enter__()
        warnings.simplefilter("always")
        return self

    def __exit__(self, *exc):
        self._cm.__exit__(*exc)
        return False

    @property
    def messages(self) -> List[str]:
        return [str(r.message) for r in self.records]


def run_analysis(model: ASW_STCLQ,
                 prepared: Dict[str, Any],
                 mode: str,
                 kind: str,
                 bandwidth: float) -> Tuple[Dict[str, Any], List[str]]:
    """Dispatch to the right entry point and return ``(result, warning_messages)``.

    ``mode`` is ``'single'`` or ``'multi'``; ``kind`` is ``'global'`` or ``'local'``.
    Note the argument order of the multi-period methods:
    ``(coords, types, attributes, time_periods, bandwidth)``.
    """
    coords = prepared["coords"]
    types = prepared["types"]
    attributes = prepared["attributes"]
    periods = prepared.get("time_periods")

    if mode == "multi" and periods is None:
        raise ValueError("Multi-period mode needs a time column; none was mapped on the Data page.")

    with capture_warnings() as cw:
        if mode == "single" and kind == "global":
            res = model.single_period_global_asw_stclq(coords, types, attributes, bandwidth)
        elif mode == "single" and kind == "local":
            res = model.single_period_local_asw_stclq(coords, types, attributes, bandwidth)
        elif mode == "multi" and kind == "global":
            res = model.multi_period_global_asw_stclq(coords, types, attributes, periods, bandwidth)
        elif mode == "multi" and kind == "local":
            res = model.multi_period_local_asw_stclq(coords, types, attributes, periods, bandwidth)
        else:  # pragma: no cover - guarded by the UI
            raise ValueError(f"Unknown mode/kind combination: {mode}/{kind}")

    st.session_state["diagnostics"] = list(getattr(model, "last_diagnostics_", []) or [])
    return res, cw.messages


def prepare_dataset(df: pd.DataFrame,
                    mapping: Dict[str, Any],
                    attr_specs_cfg: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Run ``prepare_asw_stclq_data`` and attach the human-readable type names."""
    attr_cols = list(mapping["attrs"])
    out = prepare_asw_stclq_data(
        df,
        lon_col=mapping["lon"], lat_col=mapping["lat"], type_col=mapping["type"],
        attr_cols=attr_cols, time_col=mapping.get("time") or None,
    )
    if mapping.get("time"):
        coords, types, attributes, periods = out
    else:
        coords, types, attributes = out
        periods = None

    # Recover readable labels: prepare_* re-labels types to 1-based integers in sorted order.
    raw = df[mapping["type"]]
    if pd.api.types.is_numeric_dtype(raw) and raw.min() >= 1:
        labels = {int(t): str(t) for t in sorted(pd.unique(raw.dropna()))}
    else:
        labels = {i + 1: str(t) for i, t in enumerate(sorted(pd.unique(raw.dropna())))}

    return {
        "coords": np.asarray(coords, dtype=np.float64),
        "types": np.asarray(types),
        "attributes": np.asarray(attributes, dtype=np.float64),
        "time_periods": None if periods is None else np.asarray(periods),
        "type_labels": labels,
        "type_names": [labels.get(i + 1, f"Type_{i + 1}")
                       for i in range(int(np.max(types)))],
        "attr_cols": attr_cols,
        "mapping": dict(mapping),
        "n_points": int(len(coords)),
    }


# ======================================================================================
# Result formatting
# ======================================================================================
def matrix_to_frame(matrix: np.ndarray, names: Sequence[str],
                    index_name: str = "source \\ target") -> pd.DataFrame:
    """CLQ matrix -> tidy DataFrame with readable row/column labels."""
    m = np.atleast_2d(np.asarray(matrix, dtype=np.float64))
    names = list(names)[: m.shape[0]]
    df = pd.DataFrame(m, index=names, columns=names)
    df.index.name = index_name
    return df


def local_to_frame(result: Dict[str, Any], prepared: Dict[str, Any],
                   target_type: Optional[int] = None) -> pd.DataFrame:
    """Point-level local quotients for one target type (default: own-type)."""
    lclq = np.asarray(result["mc_lclq"])
    coords = np.asarray(result["coords"])
    types = np.asarray(result["types"])
    labels = prepared["type_labels"]
    src_idx = types.astype(int) - 1
    n_types = lclq.shape[1]
    if target_type is None:
        values = lclq[np.arange(len(types)), src_idx, src_idx]
        tgt_label = "own type"
    else:
        values = lclq[np.arange(len(types)), src_idx, int(target_type)]
        tgt_label = labels.get(int(target_type) + 1, f"Type_{target_type + 1}")
    return pd.DataFrame({
        "point_id": np.arange(1, len(types) + 1),
        "lon": coords[:, 0],
        "lat": coords[:, 1],
        "source_type": [labels.get(int(t), str(t)) for t in types],
        "target_type": tgt_label,
        "local_clq": values,
    })


def find_local_type_index(target_options: Sequence[str], choice: str,
                          labels: Dict[int, str]) -> int:
    """Map a display label in the local-result selector back to the 0-based internal index.

    ``target_options`` is ``['own type'] + [label for each internal type]``, so the offset
    of one accounts for the leading sentinel entry.
    """
    return int(list(target_options).index(choice)) - 1


def diagnostics_table(results: Sequence[DiagnosticResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append({
            "severity": r.severity,
            "check": r.name,
            "value": "" if r.value is None else f"{float(r.value):.6g}",
            "threshold": "" if r.threshold is None else f"{float(r.threshold):.6g}",
            "message": " ".join(str(r.message).split()),
        })
    return pd.DataFrame(rows)


def diagnostics_banner(results: Sequence[DiagnosticResult]) -> None:
    """Render diagnostics as a coloured banner. Silent when everything is clean."""
    if not results:
        st.success("Diagnostics: clean (no checks returned a result).")
        return
    problems = [r for r in results if r.is_problem]
    errors = [r for r in problems if r.severity == "error"]
    warns = [r for r in problems if r.severity == "warning"]
    if errors:
        st.error(f"{len(errors)} diagnostic error(s) — results may not be interpretable. "
                 "See the Diagnostics page.")
    elif warns:
        st.warning(f"{len(warns)} diagnostic warning(s) — see the Diagnostics page.")
    else:
        st.success("Diagnostics: no problems detected.")
    if problems:
        with st.expander("Show diagnostic messages", expanded=False):
            for r in problems:
                st.markdown(f"**[{r.severity.upper()}] {r.name}** — "
                            f"{' '.join(str(r.message).split())}")


# ======================================================================================
# Figures (matplotlib, basemap-free)
# ======================================================================================
def heatmap_figure(matrix: np.ndarray, names: Sequence[str], title: str,
                   vcenter: float = 1.0) -> Any:
    """Diverging heat map of a CLQ matrix, centred at 1.0 (no co-location)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    m = np.atleast_2d(np.asarray(matrix, dtype=np.float64))
    n = m.shape[0]
    fig, ax = plt.subplots(figsize=(0.95 * n + 3.0, 0.80 * n + 2.4), dpi=130)

    finite = m[np.isfinite(m)]
    if finite.size == 0:
        ax.text(0.5, 0.5, "no finite values", ha="center", va="center")
        ax.axis("off")
        return fig
    lo, hi = float(finite.min()), float(finite.max())
    if not (lo < vcenter < hi):
        pad = max(abs(hi - vcenter), abs(vcenter - lo), 1e-3) * 0.5
        lo, hi = min(lo, vcenter - pad), max(hi, vcenter + pad)
    norm = TwoSlopeNorm(vmin=lo, vcenter=vcenter, vmax=hi)

    im = ax.imshow(m, cmap="RdBu_r", norm=norm)
    ax.set_xticks(range(n), [str(s) for s in names[:n]], rotation=30, ha="right")
    ax.set_yticks(range(n), [str(s) for s in names[:n]])
    ax.set_xlabel("target type")
    ax.set_ylabel("source type")
    ax.set_title(title, fontsize=11)
    for i in range(n):
        for j in range(n):
            v = m[i, j]
            txt = "–" if not np.isfinite(v) else f"{v:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.85, label="CLQ (1.0 = no co-location)")
    fig.tight_layout()
    return fig


def scatter_figure(lon: np.ndarray, lat: np.ndarray, values: Optional[np.ndarray],
                   title: str, cbar_label: str = "local CLQ") -> Any:
    """Basemap-free longitude/latitude scatter.

    Deliberately draws no tiles, no third-party map SDK and no national-border geometry;
    the axes are plain decimal degrees.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.6, 6.0), dpi=130)
    if values is None:
        ax.scatter(lon, lat, s=4, alpha=0.55, linewidths=0)
    else:
        sc = ax.scatter(lon, lat, c=values, s=5, alpha=0.75, linewidths=0, cmap="viridis")
        fig.colorbar(sc, ax=ax, shrink=0.85, label=cbar_label)
    ax.set_xlabel("longitude (degrees)")
    ax.set_ylabel("latitude (degrees)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.25, linewidth=0.4)
    fig.tight_layout()
    return fig


def bar_figure(labels: Sequence[str], values: Sequence[float], title: str,
               ylabel: str = "", horizontal: bool = True,
               color: str = "#3d6fb4") -> Any:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(labels) + 2.0), dpi=130)
    labels = [str(s) for s in labels]
    if horizontal:
        ax.barh(labels, values, color=color)
        ax.set_xlabel(ylabel)
        ax.invert_yaxis()
    else:
        ax.bar(labels, values, color=color)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=25)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="x" if horizontal else "y", alpha=0.25, linewidth=0.4)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def line_figure(x: Sequence[float], y: Sequence[float], title: str,
                xlabel: str = "", ylabel: str = "",
                hline: Optional[float] = None,
                hline_label: str = "") -> Any:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=130)
    ax.plot(x, y, marker="o", markersize=4, color="#3d6fb4", linewidth=1.6)
    if hline is not None:
        ax.axhline(hline, color="#b4433d", linestyle="--", linewidth=1.2,
                   label=hline_label or f"threshold = {hline:g}")
        ax.legend(frameon=False, fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.25, linewidth=0.4)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def hist_figure(values: Sequence[float], title: str, xlabel: str = "",
                bins: int = 40) -> Any:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=130)
    ax.hist(np.asarray(values, dtype=np.float64), bins=bins, color="#3d6fb4", alpha=0.85)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", alpha=0.25, linewidth=0.4)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


# ======================================================================================
# Streamlit version shims
# ======================================================================================
# Recent Streamlit releases replaced ``use_container_width=True`` with ``width="stretch"``
# on these elements; older releases only know the former. The GUI declares
# ``streamlit>=1.31``, so probe at call time rather than pinning one spelling.
_WIDTH_KWARGS: Tuple[Dict[str, Any], ...] = (
    {"width": "stretch"},
    {"use_container_width": True},
    {},
)


def _call_with_width(fn, *args, **kwargs):
    for kw in _WIDTH_KWARGS:
        try:
            return fn(*args, **{**kw, **kwargs})
        except TypeError:
            continue
    raise TypeError("no supported width keyword")  # pragma: no cover - defensive


def show_fig(fig, **kwargs) -> None:
    """``st.pyplot`` that works on both sides of the width-API change."""
    _call_with_width(st.pyplot, fig, **kwargs)


def show_df(df: pd.DataFrame, **kwargs) -> None:
    """``st.dataframe`` that works on both sides of the width-API change."""
    _call_with_width(st.dataframe, df, **kwargs)


def show_editor(df: pd.DataFrame, **kwargs):
    """``st.data_editor`` that works on both sides of the width-API change."""
    return _call_with_width(st.data_editor, df, **kwargs)


def figure_to_png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    return buf.getvalue()
