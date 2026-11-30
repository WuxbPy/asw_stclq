"""

asw_stclq — Attribute-Similarity-Weighted Spatiotemporal Co-location Quotient toolkit
=====================================================================================

A unified implementation of the co-location quotient (CLQ) family, including an
attribute-conditional extension and calibrated statistical inference. It is designed
for socio-spatial analysis in the social sciences, while its computational core is
domain-independent.

Quick start
-----------

    from asw_stclq import ASW_STCLQ, AttributeSpec, AttributeType
    
    specs = [
        AttributeSpec('severity',    AttributeType.CONTINUOUS, bandwidth=0.17),
        AttributeSpec('time_of_day', AttributeType.CATEGORICAL),
        AttributeSpec('area_type',   AttributeType.CATEGORICAL),
    ]
    model = ASW_STCLQ(attribute_specs=specs, spatial_cutoff_factor=3.0, n_jobs=-1)
    
    res = model.single_period_global_asw_stclq(coords, types, attributes, bandwidth=500.0)
    print(model.summary_report(res, 'global'))

Modules
-------

core        estimators, the four attribute kernels, the four analysis modes, bandwidth selection, multiple-testing correction
fast        acceleration backend with a sparse neighbourhood cache + Numba fused kernel (30–40× for permutation tests)
conditional the calibrated **attribute-conditional permutation** test (traditional group-label permutation fails under attribute weighting)
gtwclq      a MATLAB port of GTWCLQ, used as a cross-implementation comparison
diagnostics proactive warnings when a result is not interpretable, plus the scale and memory budget
io          file readers (CSV/TSV/Parquet/GeoJSON/NPZ), array validation, dependency-free GeoJSON output
results     direction labels (:func:`classify`) and tidy frames (:func:`global_to_dataframe`, :func:`local_to_dataframe`)
fuzzy       the piecewise-linear membership of the FGWCLQ variant
__main__    the ``asw-stclq`` command line entry point (``--selftest``, ``doctor``, ``gui``)

Command line
------------

    python -m asw_stclq --selftest     # check the installation and the accelerated backend
    python -m asw_stclq doctor FILE    # is this dataset usable, and at which bandwidth?

Scope and limitations
---------------------

* This package is a **pure CPU implementation** and does not provide a GPU backend.
* "Conditionality" is realised through attribute-similarity weighting and is **not** a
  conditional distribution in the statistical sense.
* When reporting results, the neighbourhood fraction ρ = k̄(b)/N must be given alongside them;
  when ρ is non-negligible, the co-location quotient is mechanically compressed towards 1
  (see Sections 2.4.1 and 4.5 of the methodology paper).
  """

from .core import (
    ASW_STCLQ,
    AttributeSpec,
    AttributeType,
    KernelType,
    TemporalWeightType,
    AttributeKernelCalculator,
    AttributeBandwidthSelector,
    benjamini_hochberg_fdr,
    bonferroni_correction,
    create_attribute_specs_from_df,
    prepare_asw_stclq_data,
)
from .conditional import (
    conditional_localization_test,
    oracle_subgroup_analysis,
)
from .diagnostics import (
    DiagnosticResult,
    neighbourhood_fraction,
    mean_neighbours,
    check_bandwidth_scale,
    check_attribute_collinearity,
    check_group_sizes,
    check_inert_parameters,
    check_fuzzy_bandwidth,
    run_diagnostics,
    format_report,
    scale_diagnostics,
    cache_memory_bytes,
    DEFAULT_RHO_MAX,
)
from .fuzzy import (
    fuzzy_membership,
    fuzzy_bandwidth_rule_of_thumb,
)
from .results import (
    classify,
    global_to_dataframe,
    local_to_dataframe,
    ATTRACTION,
    REPULSION,
    RANDOM,
)
from .io import (
    load_table,
    load_npz,
    save_npz,
    from_arrays,
    infer_attribute_specs,
    to_geojson,
    save_geojson,
    read_geojson_points,
)
from .fast import FastCLQv2
from .gtwclq import GTWCLQMatlabPort

__version__ = "1.0.0"

__all__ = [
    "ASW_STCLQ",
    "AttributeSpec",
    "AttributeType",
    "KernelType",
    "TemporalWeightType",
    "AttributeKernelCalculator",
    "AttributeBandwidthSelector",
    "benjamini_hochberg_fdr",
    "bonferroni_correction",
    "create_attribute_specs_from_df",
    "prepare_asw_stclq_data",
    "conditional_localization_test",
    "oracle_subgroup_analysis",
    "DiagnosticResult",
    "neighbourhood_fraction",
    "mean_neighbours",
    "check_bandwidth_scale",
    "check_attribute_collinearity",
    "check_group_sizes",
    "check_inert_parameters",
    "check_fuzzy_bandwidth",
    "run_diagnostics",
    "format_report",
    "scale_diagnostics",
    "cache_memory_bytes",
    "DEFAULT_RHO_MAX",
    "fuzzy_membership",
    "fuzzy_bandwidth_rule_of_thumb",
    "classify",
    "global_to_dataframe",
    "local_to_dataframe",
    "ATTRACTION",
    "REPULSION",
    "RANDOM",
    "load_table",
    "load_npz",
    "save_npz",
    "from_arrays",
    "infer_attribute_specs",
    "to_geojson",
    "save_geojson",
    "read_geojson_points",
    "FastCLQv2",
    "GTWCLQMatlabPort",
    "__version__",
]
