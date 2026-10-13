"""
Diagnostics module: proactive warnings when the results of this method are not interpretable
============================================================================================

The co-location quotient is a **ratio-type** statistic and, in several situations, returns a
matrix that "looks plausible but cannot be interpreted". The most common case is: when the
neighbourhood fraction of the spatial bandwidth relative to the scale of the point pattern is
too high, all $CLQ_{AB}$ are mechanically compressed towards 1, which at first glance looks like
"no co-location" but is in fact an artefact of an over-large bandwidth.

This module turns these situations into **diagnostics detectable at run time**, which are
executed automatically at the analysis entry point by default and reported through
:func:`warnings.warn` — rather than being returned silently.

Four diagnostics
----------------
1. :func:`check_bandwidth_scale` — whether the neighbourhood fraction :math:`\\rho=\\bar k(b)/N` is out of bounds.
2. :func:`check_attribute_collinearity` — whether an attribute almost replicates the type labels,
   in which case attribute weighting degenerates into a measure of "type homogeneity" and the
   conditional analysis loses its meaning.
3. :func:`check_group_sizes` — whether the group size of each type is sufficient to support a
   permutation test.
4. :func:`check_inert_parameters` — whether the specified parameters are constant factors in the
   ratio-type statistic (i.e. they cancel out and have no effect on the result).

Usage
-----
Normally not called directly; :class:`~asw_stclq.core.ASW_STCLQ` runs it automatically at the
analysis entry point.

    >>> from asw_stclq.diagnostics import run_diagnostics
    >>> for d in run_diagnostics(coords, types, attrs, attribute_specs, bandwidth):
    ...     print(d.severity, d.name, d.message)

It can also be used on its own:

    >>> from asw_stclq.diagnostics import neighbourhood_fraction
    >>> neighbourhood_fraction(coords, 500.0)      # doctest: +SKIP

References
----------
The derivation of the neighbourhood fraction :math:`\\rho` and the "no co-location" artefact are
given in the methodology paper (ASW-STCLQ, 2026), Sections 2.4.1 and 4.5: when :math:`\\rho` is
non-negligible, the standard deviation of the global matrix decays monotonically to 0 and its
mean tends monotonically to 1.

Author: ASW-STCLQ SoftwareX project
Date: 2026-09
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

try:  # SciPy is a hard dependency; this is only to give a clear message if the import fails
    from scipy.spatial import cKDTree
    _SCIPY = True
except ImportError:  # pragma: no cover
    _SCIPY = False

__all__ = [
    'DiagnosticResult',
    'neighbourhood_fraction',
    'mean_neighbours',
    'check_bandwidth_scale',
    'check_attribute_collinearity',
    'check_group_sizes',
    'check_inert_parameters',
    'run_diagnostics',
    'format_report',
    'scale_diagnostics',
    'cache_memory_bytes',
    'DEFAULT_RHO_MAX',
    'METERS_PER_DEG_LAT',
]

#: Recommended upper bound for the neighbourhood fraction. Above this value the global matrix
#: is mechanically compressed towards 1.
DEFAULT_RHO_MAX: float = 0.01

#: Metres per degree of latitude (kept consistent with :mod:`asw_stclq.core`).
METERS_PER_DEG_LAT: float = 111_000.0

#: Default number of source points for the sampled computation (counting neighbours over the
#: full set is too costly, and sampling is already sufficiently stable).
_DEFAULT_SAMPLE: int = 4000


# =============================================================================
# Diagnostic result container
# =============================================================================

@dataclass
class DiagnosticResult:
    """The result of a single diagnostic.

    Attributes
    --------------
    name : str
        Name of the diagnostic (e.g. ``'bandwidth_scale'``).
    severity : str
        Severity, one of ``'info'`` / ``'warning'`` / ``'error'``.
        Only ``'warning'`` and ``'error'`` trigger :func:`warnings.warn`.
    message : str
        The user-facing message.
    value : float, optional
        The measured value (if applicable).
    threshold : float, optional
        The threshold for the criterion (if applicable).
    details : dict
        Additional quantitative information, for programmatic use.
    """

    name: str
    severity: str
    message: str
    value: Optional[float] = None
    threshold: Optional[float] = None
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_problem(self) -> bool:
        """Whether this diagnostic indicates an issue the user must address."""
        return self.severity in ('warning', 'error')

    def __str__(self) -> str:  # pragma: no cover - for interactive use only
        return f'[{self.severity.upper()}] {self.name}: {self.message}'


# =============================================================================
# 1. Neighbourhood fraction
# =============================================================================

def _anisotropic_scale(coords: np.ndarray) -> tuple:
    """Return (scale_lon, scale_lat), consistent with the kernel's spatial metric."""
    mean_lat = float(np.mean(coords[:, 1]))
    scale_lat = METERS_PER_DEG_LAT
    scale_lon = METERS_PER_DEG_LAT * max(np.cos(np.radians(mean_lat)), 1e-6)
    return scale_lon, scale_lat


def mean_neighbours(coords: np.ndarray,
                    radius: float,
                    sample: int = _DEFAULT_SAMPLE,
                    seed: int = 0,
                    n_seeds: int = 1) -> float:
    r"""Mean number of **other** points within ``radius`` metres of a random point.

    Same anisotropic metric and same sampled estimator as :func:`neighbourhood_fraction`, exposed
    separately because the two radii that matter are different: the bandwidth :math:`b` defines
    :math:`\rho`, while the accelerated backend stores pairs out to the truncation radius
    (``cutoff_factor * b`` for the unbounded kernels) and *that* is what sets the memory. Reporting
    :math:`\bar k` at the bandwidth as if it were the cache size understates the footprint, on the
    bundled dataset by a factor of 3.6.

    ``n_seeds > 1`` averages independent samples (seeds ``0..n_seeds-1``), which removes the
    few-per-cent sampling noise that a single 4000-point sample carries.
    """
    coords = np.asarray(coords, dtype=np.float64)
    n = coords.shape[0]
    if n < 2 or radius <= 0:
        return 0.0
    n_seeds = max(1, int(n_seeds))
    if n_seeds == 1:
        return _mean_neighbours_single(coords, float(radius), sample, int(seed))
    values = [_mean_neighbours_single(coords, float(radius), sample, s)
              for s in range(n_seeds)]
    return float(np.mean(values))


def _mean_neighbours_single(coords: np.ndarray, radius: float,
                            sample: int, seed: int) -> float:
    """One-sample estimate of the mean neighbour count within ``radius``."""
    n = coords.shape[0]
    scale_lon, scale_lat = _anisotropic_scale(coords)
    smin = min(scale_lon, scale_lat)
    r_deg = radius / smin
    tree = cKDTree(coords)

    if sample and 0 < sample < n:
        idx = np.random.default_rng(seed).choice(n, sample, replace=False)
    else:
        idx = np.arange(n)

    total = 0.0
    r2 = radius * radius
    for i in idx:
        cand = tree.query_ball_point(coords[i], r_deg)
        if not cand:
            continue
        cand = np.asarray(cand, dtype=np.int64)
        dx = (coords[cand, 0] - coords[i, 0]) * scale_lon
        dy = (coords[cand, 1] - coords[i, 1]) * scale_lat
        d2 = dx * dx + dy * dy
        # subtract the point itself (the points with d2 == 0 include i itself)
        total += float(np.count_nonzero(d2 <= r2) - 1)
    return float(total / len(idx))


def neighbourhood_fraction(coords: np.ndarray,
                           bandwidth: float,
                           sample: int = _DEFAULT_SAMPLE,
                           seed: int = 0,
                           n_seeds: int = 1) -> float:
    r"""Compute the neighbourhood fraction :math:`\rho=\bar k(b)/N`.

    Here :math:`\bar k(b)` is the mean number of **other** points within radius :math:`b` of any
    random point, and :math:`N` is the total number of points. Distances use the same
    **anisotropic** metric as the kernel (longitude scaled by :math:`111\cos\bar\varphi` and
    latitude by 111 km/degree), so the :math:`\rho` returned by this function matches the
    neighbourhood actually used by the model.

    Parameters
    --------------
    coords : np.ndarray, shape (n, 2)
        Coordinates ``[lon, lat]`` (degrees).
    bandwidth : float
        Spatial bandwidth, in metres.
    sample : int, default 4000
        Number of source points used for the estimate. Counting neighbours over the full set is
        :math:`O(N^2)`, and sampling is already sufficiently stable.
        Set to ``0`` or a negative value to use all points.
    seed : int, default 0
        Random seed for the sampling (the first seed when ``n_seeds > 1``).
    n_seeds : int, default 1
        Average the estimate over this many independent samples. A single 4000-point sample
        carries a few per cent of sampling noise - measured on the bundled Avon dataset at
        b = 100 m the single-sample estimate swings over 133-171 against a true value of 142.5.
        That is enough to flip the :math:`\rho`-based warning right at the boundary, so pass
        ``n_seeds=5`` (or ``sample=0`` for the exact count, which is only :math:`O(N\bar k)`) when
        the warning decides whether a result may be interpreted.

    Returns
    -----------
    float
        :math:`\rho`, in the range :math:`[0, 1)`.

    Notes
    ---------
    This function does **not** use a :math:`3b` cutoff; the count is strictly confined to within
    the bandwidth :math:`b`.
    """
    coords = np.asarray(coords, dtype=np.float64)
    n = coords.shape[0]
    if n < 2 or bandwidth <= 0:
        return 0.0
    kbar = mean_neighbours(coords, float(bandwidth), sample=sample, seed=seed,
                           n_seeds=n_seeds)
    return float(min(max(kbar / n, 0.0), 1.0))


def check_bandwidth_scale(coords: np.ndarray,
                          bandwidth: float,
                          rho_max: float = DEFAULT_RHO_MAX,
                          sample: int = _DEFAULT_SAMPLE,
                          seed: int = 0,
                          n_seeds: int = 1) -> DiagnosticResult:
    r"""Check whether the spatial bandwidth is too large relative to the scale of the point pattern.

    When :math:`\rho` is non-negligible, all elements of the global matrix are mechanically
    compressed towards 1 and their "no co-location" appearance is determined entirely by the
    bandwidth scale rather than by the data themselves (see Section 4.5 of the methodology
    paper), so the conclusion cannot be interpreted.

    Parameters
    --------------
    coords : np.ndarray, shape (n, 2)
        Coordinates ``[lon, lat]``.
    bandwidth : float
        Spatial bandwidth, in metres.
    rho_max : float, default 0.01
        Recommended upper bound.
    sample, seed :
        Passed through to :func:`neighbourhood_fraction`.

    Returns
    -----------
    DiagnosticResult
        ``severity='warning'`` means out of bounds; ``severity='info'`` means compliant.
    """
    rho = neighbourhood_fraction(coords, bandwidth, sample=sample, seed=seed, n_seeds=n_seeds)
    n = int(np.asarray(coords).shape[0])
    kbar = rho * n

    base = {
        'rho': rho,
        'kbar_within_b': kbar,
        'n_points': n,
        'bandwidth_m': float(bandwidth),
    }

    if rho > rho_max:
        ratio = rho / rho_max if rho_max > 0 else float('inf')
        return DiagnosticResult(
            name='bandwidth_scale',
            severity='warning',
            value=rho,
            threshold=rho_max,
            message=(
                f'Neighbourhood fraction rho = {rho:.4f} exceeds the recommended '
                f'limit of {rho_max:g}. At this bandwidth each point has on average '
                f'{kbar:,.0f} neighbours within b, so the global quotient matrix is '
                f'mechanically compressed towards 1 and the appearance of '
                f'"no co-location" reflects bandwidth scale rather than the data. '
                f'Reduce the bandwidth (rho scales roughly as b^2) or report the '
                f'results as descriptive only.'
            ),
            details={**base, 'over_by': ratio},
        )

    return DiagnosticResult(
        name='bandwidth_scale',
        severity='info',
        value=rho,
        threshold=rho_max,
        message=(
            f'Neighbourhood fraction rho = {rho:.4f} is within the recommended '
            f'limit of {rho_max:g} (average {kbar:,.0f} neighbours within b).'
        ),
        details=base,
    )


def check_fuzzy_bandwidth(d1: float, d2: float) -> DiagnosticResult:
    r"""Check the fuzzy-neighbourhood parameters ``d1`` (core) and ``d2`` (outer).

    Fuzzy weighting replaces the hard distance cutoff of the deterministic kernel with a
    piecewise-linear membership on the soft interval :math:`[d_1, d_2]`. The transition zone
    only exists when :math:`d_2 > d_1`; if ``d2`` does not exceed ``d1`` the membership
    degenerates into a hard cutoff at ``d1`` and the fuzzy component has no effect at all,
    so the result is silently identical to the non-fuzzy engine.

    Parameters
    --------------
    d1 : float
        Core bandwidth ``d1``, in metres (the ``bandwidth`` argument of the analysis call).
    d2 : float
        Outer fuzzy bandwidth ``d2``, in metres.

    Returns
    -----------
    DiagnosticResult
        ``severity='warning'`` when the transition zone is empty; ``severity='info'`` otherwise.
    """
    d1 = float(d1)
    d2 = float(d2)

    base = {
        'd1_core_m': d1,
        'd2_outer_m': d2,
        'transition_width_m': d2 - d1,
    }

    if not np.isfinite(d2) or d2 <= 0:
        return DiagnosticResult(
            name='fuzzy_bandwidth',
            severity='warning',
            value=d2,
            threshold=d1,
            message=(
                f'The outer fuzzy bandwidth d2 = {d2:g} m is not a positive finite distance, '
                f'so the fuzzy membership is undefined. Provide a d2 larger than the core '
                f'bandwidth d1 = {d1:,.0f} m.'
            ),
            details=base,
        )

    if d2 <= d1:
        return DiagnosticResult(
            name='fuzzy_bandwidth',
            severity='warning',
            value=d2,
            threshold=d1,
            message=(
                f'The outer fuzzy bandwidth d2 = {d2:,.0f} m does not exceed the core bandwidth '
                f'd1 = {d1:,.0f} m, so the transition zone [d1, d2] is empty. The membership '
                f'degenerates into a hard cutoff at d1 and the fuzzy component has no effect: '
                f'the result is identical to the non-fuzzy engine. Set d2 > d1 to obtain a soft '
                f'boundary.'
            ),
            details=base,
        )

    return DiagnosticResult(
        name='fuzzy_bandwidth',
        severity='info',
        value=d2,
        threshold=d1,
        message=(
            f'Fuzzy neighbourhood d1 = {d1:,.0f} m, d2 = {d2:,.0f} m '
            f'(transition zone {d2 - d1:,.0f} m wide). Membership decays linearly across the '
            f'transition zone and weights vanish exactly at d2.'
        ),
        details=base,
    )


def bandwidth_scale_curve(coords: np.ndarray,
                          bandwidths: Sequence[float],
                          sample: int = _DEFAULT_SAMPLE,
                          seed: int = 0) -> np.ndarray:
    """Compute :math:`\\rho` in batch for a set of bandwidths, for sensitivity analysis or plotting."""
    return np.array([neighbourhood_fraction(coords, float(b), sample=sample,
                                            seed=seed)
                     for b in bandwidths], dtype=np.float64)


# =============================================================================
# 2. Attribute–type collinearity
# =============================================================================

def _correlation_ratio(values: np.ndarray, groups: np.ndarray) -> float:
    r"""Correlation ratio :math:`\eta^2` for a continuous attribute (between-group variance / total variance)."""
    values = np.asarray(values, dtype=np.float64)
    total_var = float(np.var(values))
    if total_var <= 0:
        return 0.0
    grand = float(np.mean(values))
    ss_between = 0.0
    for g in np.unique(groups):
        v = values[groups == g]
        ss_between += v.size * (float(np.mean(v)) - grand) ** 2
    return float(min(max(ss_between / (total_var * values.size), 0.0), 1.0))


def _cramers_v(values: np.ndarray, groups: np.ndarray) -> float:
    """Cramér's V for a categorical attribute."""
    values = np.asarray(values)
    groups = np.asarray(groups)
    cats_v = np.unique(values)
    cats_g = np.unique(groups)
    r, c = len(cats_v), len(cats_g)
    if r < 2 or c < 2:
        return 0.0
    table = np.zeros((r, c), dtype=np.float64)
    for a, va in enumerate(cats_v):
        for b, gb in enumerate(cats_g):
            table[a, b] = np.count_nonzero((values == va) & (groups == gb))
    n = table.sum()
    if n <= 0:
        return 0.0
    expected = table.sum(axis=1, keepdims=True) @ table.sum(axis=0, keepdims=True) / n
    with np.errstate(divide='ignore', invalid='ignore'):
        chi2 = np.nansum(np.where(expected > 0,
                                  (table - expected) ** 2 / expected, 0.0))
    phi2 = chi2 / n
    # Bergsma correction, to avoid overestimation in small samples
    phi2corr = max(0.0, phi2 - (c - 1) * (r - 1) / max(n - 1, 1))
    rcorr = r - (r - 1) ** 2 / max(n - 1, 1)
    ccorr = c - (c - 1) ** 2 / max(n - 1, 1)
    denom = min(rcorr - 1, ccorr - 1)
    if denom <= 0:
        return 0.0
    return float(min(np.sqrt(phi2corr / denom), 1.0))


def check_attribute_collinearity(attributes: np.ndarray,
                                 types: np.ndarray,
                                 attribute_specs: Optional[Sequence[Any]] = None,
                                 threshold: float = 0.90) -> DiagnosticResult:
    r"""Check whether an attribute almost replicates the type labels.

    If an attribute is strongly associated with the type labels (correlation ratio :math:`\eta^2`
    or Cramér's V close to 1), then the attribute similarity weights degenerate into a recoding of
    "type homogeneity" and the conditional analysis no longer provides information beyond the type
    labels — in which case the question "under what attribute conditions does co-location appear"
    has not really been answered.

    Parameters
    --------------
    attributes : np.ndarray, shape (n, k)
        Attribute matrix.
    types : np.ndarray, shape (n,)
        Type labels (1-indexed).
    attribute_specs : sequence, optional
        Attribute specs, used to obtain attribute names; defaults to ``attr_0``, etc.
    threshold : float, default 0.90
        Association-strength threshold above which collinearity is declared.

    Returns
    -----------
    DiagnosticResult
        The strongest association among all attributes is used as the criterion.
    """
    attributes = np.atleast_2d(np.asarray(attributes, dtype=np.float64))
    if attributes.ndim == 1:
        attributes = attributes.reshape(-1, 1)
    types = np.asarray(types)

    names: List[str] = []
    if attribute_specs is not None:
        names = [str(getattr(s, 'name', f'attr_{i}'))
                 for i, s in enumerate(attribute_specs)]
    while len(names) < attributes.shape[1]:
        names.append(f'attr_{len(names)}')

    scores: Dict[str, float] = {}
    for j in range(attributes.shape[1]):
        col = attributes[:, j]
        n_unique = len(np.unique(col))
        # few unique values and integer-valued → treat as categorical; otherwise treat as continuous
        is_cat = n_unique <= 20 and np.allclose(col, np.round(col))
        scores[names[j]] = (_cramers_v(col, types) if is_cat
                            else _correlation_ratio(col, types))

    if not scores:
        return DiagnosticResult(
            name='attribute_collinearity', severity='info',
            message='No attributes supplied; collinearity check skipped.',
            details={})

    worst = max(scores, key=scores.get)
    worst_val = float(scores[worst])

    if worst_val > threshold:
        return DiagnosticResult(
            name='attribute_collinearity',
            severity='warning',
            value=worst_val,
            threshold=threshold,
            message=(
                f'Attribute "{worst}" is almost a deterministic function of the '
                f'type labels (association = {worst_val:.3f} > {threshold:g}). '
                f'Attribute weighting then reduces to type homogeneity and the '
                f'conditional analysis adds no information beyond the type labels.'
            ),
            details={'scores': scores, 'worst': worst},
        )

    return DiagnosticResult(
        name='attribute_collinearity',
        severity='info',
        value=worst_val,
        threshold=threshold,
        message=(
            f'Strongest attribute-type association is {worst_val:.3f} '
            f'("{worst}"), below the {threshold:g} threshold.'
        ),
        details={'scores': scores, 'worst': worst},
    )


# =============================================================================
# 3. Group sizes
# =============================================================================

def check_group_sizes(types: np.ndarray,
                      min_count: int = 30,
                      n_tests: Optional[int] = None) -> DiagnosticResult:
    """Check whether the group size of each type (and of the local-test groups) is sufficient to
    support a permutation test.

    Parameters
    --------------
    types : np.ndarray, shape (n,)
        Type labels.
    min_count : int, default 30
        The empirical lower bound for a reliable permutation test.
    n_tests : int, optional
        The planned number of hypothesis tests (e.g. ``N x K x K`` for a local analysis), used to
        indicate the additional requirement imposed by multiple-testing correction.

    Returns
    -----------
    DiagnosticResult
    """
    types = np.asarray(types)
    labels, counts = np.unique(types, return_counts=True)
    small = {int(l): int(c) for l, c in zip(labels, counts) if c < min_count}
    details: Dict[str, Any] = {
        'counts': {int(l): int(c) for l, c in zip(labels, counts)},
        'min_count': int(counts.min()) if counts.size else 0,
    }
    if n_tests:
        details['n_tests'] = int(n_tests)

    if small:
        listing = ', '.join(f'type {k}: {v}' for k, v in small.items())
        return DiagnosticResult(
            name='group_sizes',
            severity='warning',
            value=float(min(small.values())),
            threshold=float(min_count),
            message=(
                f'Some type groups are too small for a reliable permutation test '
                f'(< {min_count} points): {listing}. Their p-values are unstable '
                f'and cannot be recovered by increasing the permutation count.'
            ),
            details=details,
        )

    return DiagnosticResult(
        name='group_sizes',
        severity='info',
        value=float(counts.min()) if counts.size else 0.0,
        threshold=float(min_count),
        message=(f'All {len(labels)} type groups have at least {min_count} points '
                 f'(smallest: {int(counts.min()) if counts.size else 0}).'),
        details=details,
    )


# =============================================================================
# 4. Inert parameters
# =============================================================================

def check_inert_parameters(attribute_specs: Optional[Sequence[Any]] = None,
                           use_attribute_weights: bool = True,
                           n_attributes: int = 0,
                           n_periods: int = 1,
                           temporal_weight_type: str = 'inverse_dt',
                           spatial_cutoff_factor: float = 3.0,
                           spatial_kernel: str = 'gaussian') -> List[DiagnosticResult]:
    """Check whether the specified parameters cancel out in the ratio-type statistic (i.e. have no
    effect on the result).

    The co-location quotient is a ratio of the numerator and denominator summed with the same
    weights, so **any constant that multiplies every point pair uniformly disappears in the
    cancellation**. The following settings therefore do not change the result:

    * An attribute bandwidth set for a **categorical or binary** attribute — such attributes use an
      indicator kernel and the bandwidth is ignored;
    * Temporal weighting enabled while the data contain only **a single period** — all time
      differences are 0, so the weight is a constant factor;
    * ``use_attribute_weights=False`` while attributes are configured — the attributes do not
      enter the computation at all;
    * ``spatial_cutoff_factor`` with the **box or Epanechnikov** kernel — both are exactly zero
      beyond the bandwidth, so the truncation radius is the bandwidth itself and the factor is
      never read.

    A related, easily misread case: with the **inverse-distance** kernel the bandwidth does not
    appear in the weight at all (``w = 1/(d + eps)`` for every retained pair); it only sets the
    truncation radius, i.e. which pairs are counted.

    These settings **do not produce wrong numbers**; they only lead the user to believe that some
    parameter is having an effect. They are therefore all at the ``info`` level and do not trigger
    :func:`warnings.warn` — this distinguishes them from the ``warning``-level diagnostics of
    "uninterpretable result" such as :func:`check_bandwidth_scale`, avoiding false positives
    drowning out the warnings that genuinely matter.

    Returns
    -----------
    list of DiagnosticResult
        One entry per inert parameter; a single 'info' entry when there is no issue.
    """
    out: List[DiagnosticResult] = []

    if not use_attribute_weights and n_attributes > 0:
        out.append(DiagnosticResult(
            name='inert_attribute_weights',
            severity='info',
            message=(
                f'{n_attributes} attribute(s) are configured but '
                f'use_attribute_weights=False, so they do not enter the '
                f'computation. The result is equivalent to GTWCLQ.'
            ),
            details={'n_attributes': n_attributes},
        ))

    if attribute_specs is not None and use_attribute_weights:
        inert = []
        for spec in attribute_specs:
            tname = str(getattr(getattr(spec, 'type', None), 'value', '')).lower()
            if tname in ('categorical', 'binary'):
                bw = getattr(spec, 'bandwidth', None)
                if bw is not None and bw != 1.0:
                    inert.append(str(getattr(spec, 'name', '?')))
        if inert:
            out.append(DiagnosticResult(
                name='inert_attribute_bandwidth',
                severity='info',
                message=(
                    f'Attribute bandwidth is ignored for categorical/binary '
                    f'attributes (they use an indicator kernel), but was set for: '
                    f'{", ".join(inert)}. Changing it will not change the result.'
                ),
                details={'attributes': inert},
            ))

    if n_periods <= 1 and temporal_weight_type not in ('none', None):
        out.append(DiagnosticResult(
            name='inert_temporal_weight',
            severity='info',
            message=(
                f"temporal_weight_type='{temporal_weight_type}' has no effect "
                f'because the data contain a single period: all time differences '
                f'are zero and the weight is a constant factor that cancels in '
                f'the ratio.'
            ),
            details={'n_periods': int(n_periods),
                     'temporal_weight_type': str(temporal_weight_type)},
        ))

    if spatial_kernel in ('box', 'epanechnikov'):
        if float(spatial_cutoff_factor) != 3.0:
            out.append(DiagnosticResult(
                name='inert_spatial_cutoff_factor',
                severity='info',
                message=(
                    f"spatial_cutoff_factor={spatial_cutoff_factor} is ignored with "
                    f"spatial_kernel='{spatial_kernel}': this kernel is exactly zero "
                    f'beyond the bandwidth, so the truncation radius is the bandwidth '
                    f'itself. Changing the factor will not change the result.'
                ),
                details={'spatial_kernel': str(spatial_kernel),
                         'spatial_cutoff_factor': float(spatial_cutoff_factor)},
            ))
    elif spatial_kernel == 'inverse_distance':
        out.append(DiagnosticResult(
            name='bandwidth_only_truncates',
            severity='info',
            message=(
                "spatial_kernel='inverse_distance' uses w = 1/(d + eps) for every "
                'retained pair, so the bandwidth does not scale the weights: it only '
                'sets the truncation radius (which pairs are counted). The result is '
                'therefore more sensitive to the bandwidth than with the Gaussian kernel.'
            ),
            details={'spatial_kernel': 'inverse_distance'},
        ))

    if not out:
        out.append(DiagnosticResult(
            name='inert_parameters', severity='info',
            message='No inert parameters detected.', details={}))
    return out


# =============================================================================
# Scale and memory budget
# =============================================================================

def scale_diagnostics(coords: np.ndarray,
                      bandwidth: float,
                      spatial_kernel: str = 'gaussian',
                      spatial_cutoff_factor: float = 3.0,
                      fuzzy_outer_bandwidth: Optional[float] = None,
                      sample: int = _DEFAULT_SAMPLE,
                      n_seeds: int = 3) -> Dict[str, Any]:
    r"""One-shot scale report: the neighbourhood fraction, the pair count and the memory budget.

    The method's practical limit is set by its memory, not by its running time: the sparse
    structure holds :math:`\mathrm{nnz}=\bar k N` pairs, so every cached per-pair array costs
    bytes times :math:`\bar k N`. Two different radii are involved and conflating them is the
    usual source of a wrong feasibility estimate:

    * :math:`\rho=\bar k(b)/N` counts pairs **within the bandwidth** :math:`b`, and is what the
      methodological criterion :math:`\rho \lesssim 0.01` constrains;
    * the accelerated backend caches pairs out to the **truncation radius** (``cutoff_factor * b``
      for the unbounded kernels, :math:`b` itself for the bounded ones, :math:`d_2` for the fuzzy
      kernel), and *that* is what the arrays below are sized from.

    Returns
    -------
    dict
        ``n_points``, ``bandwidth_m``, ``truncation_radius_m``, ``rho``, ``kbar_within_b``,
        ``mean_neighbours_cached``, ``nnz``, ``pair_reduction`` (:math:`N/\bar k`, i.e. how many
        times fewer operations the sparse backend performs than an all-pairs loop),
        ``index_bytes_per_nnz``, and the byte counts ``indices_bytes``, ``weights_bytes``,
        ``full_weights_bytes``, ``total_cached_bytes``, ``total_index_only_bytes``.
    """
    coords = np.asarray(coords, dtype=np.float64)
    n = int(coords.shape[0])
    bandwidth = float(bandwidth)

    if fuzzy_outer_bandwidth is not None:
        radius = float(fuzzy_outer_bandwidth)
    elif spatial_kernel in ('box', 'epanechnikov'):
        radius = bandwidth
    else:
        radius = bandwidth * float(spatial_cutoff_factor)

    kbar_b = mean_neighbours(coords, bandwidth, sample=sample, n_seeds=n_seeds)
    kbar_cached = (kbar_b if radius == bandwidth
                   else mean_neighbours(coords, radius, sample=sample, n_seeds=n_seeds))
    nnz = int(round(kbar_cached * n))
    idx_bytes = 4 if n < 2 ** 31 else 8

    return {
        'n_points': n,
        'bandwidth_m': bandwidth,
        'truncation_radius_m': float(radius),
        'rho': float(min(max(kbar_b / n if n else 0.0, 0.0), 1.0)),
        'kbar_within_b': float(kbar_b),
        'mean_neighbours_cached': float(kbar_cached),
        'nnz': nnz,
        'pair_reduction': float(n / kbar_b) if kbar_b > 0 else float('inf'),
        'index_bytes_per_nnz': 2 * idx_bytes,
        'indices_bytes': 2 * idx_bytes * nnz,
        'weights_bytes': 8 * nnz,
        'full_weights_bytes': 8 * nnz,
        'total_cached_bytes': (2 * idx_bytes + 16) * nnz,
        'total_index_only_bytes': (2 * idx_bytes + 8) * nnz,
        'n_seeds': int(max(1, n_seeds)),
        'sample': int(sample),
    }


def cache_memory_bytes(engine: Any) -> Dict[str, int]:
    """Exact size of the arrays a :class:`~asw_stclq.fast.FastCLQv2` engine keeps alive.

    Thin wrapper around ``engine.cache_memory_bytes()``, provided so that the memory budget can be
    inspected without importing the backend by name.
    """
    if not hasattr(engine, 'cache_memory_bytes'):
        raise TypeError(
            'cache_memory_bytes() expects a FastCLQv2 engine (the sparse accelerated backend)')
    return engine.cache_memory_bytes()


# =============================================================================
# Top-level entry point
# =============================================================================

def run_diagnostics(coords: np.ndarray,
                    types: np.ndarray,
                    attributes: Optional[np.ndarray] = None,
                    attribute_specs: Optional[Sequence[Any]] = None,
                    bandwidth: Optional[float] = None,
                    use_attribute_weights: bool = True,
                    temporal_weight_type: str = 'inverse_dt',
                    spatial_cutoff_factor: float = 3.0,
                    spatial_kernel: str = 'gaussian',
                    fuzzy_outer_bandwidth: Optional[float] = None,
                    rho_max: float = DEFAULT_RHO_MAX,
                    min_group_size: int = 30,
                    sample: int = _DEFAULT_SAMPLE,
                    seed: int = 0,
                    n_seeds: int = 1) -> List[DiagnosticResult]:
    """Run all diagnostics and return the results (no warnings are raised, for programmatic use).

    The analysis entry point of :class:`~asw_stclq.core.ASW_STCLQ` calls this function and, when a
    ``warning`` / ``error`` is present, reports it through :func:`warnings.warn`.

    When ``fuzzy_outer_bandwidth`` is given, fuzzy weighting is active: the neighbourhood fraction
    is then evaluated at the outer bandwidth ``d2`` (the bounded support of the fuzzy kernel)
    instead of the core bandwidth, and :func:`check_fuzzy_bandwidth` validates the pair.

    ``spatial_kernel`` only affects :func:`check_inert_parameters`: with the box or Epanechnikov
    kernel ``spatial_cutoff_factor`` is never read, and with the inverse-distance kernel the
    bandwidth only sets the truncation radius.
    """
    results: List[DiagnosticResult] = []
    coords = np.asarray(coords)
    types = np.asarray(types)

    if bandwidth is not None:
        # The fuzzy kernel has bounded support at d2, so the effective neighbourhood radius,
        # and hence rho, is governed by d2 rather than by cutoff_factor * core bandwidth.
        radius = (float(fuzzy_outer_bandwidth)
                  if fuzzy_outer_bandwidth is not None else float(bandwidth))
        results.append(check_bandwidth_scale(coords, radius,
                                             rho_max=rho_max,
                                             sample=sample, seed=seed, n_seeds=n_seeds))
        if fuzzy_outer_bandwidth is not None:
            results.append(check_fuzzy_bandwidth(float(bandwidth),
                                                 float(fuzzy_outer_bandwidth)))

    if attributes is not None:
        results.append(check_attribute_collinearity(attributes, types,
                                                    attribute_specs))

    results.append(check_group_sizes(types, min_count=min_group_size,
                                     n_tests=len(np.unique(types)) ** 2 * coords.shape[0]))

    n_periods = 1
    results.extend(check_inert_parameters(
        attribute_specs=attribute_specs,
        use_attribute_weights=use_attribute_weights,
        n_attributes=(np.atleast_2d(attributes).shape[1]
                      if attributes is not None else 0),
        n_periods=n_periods,
        temporal_weight_type=temporal_weight_type,
        spatial_cutoff_factor=spatial_cutoff_factor,
        spatial_kernel=spatial_kernel,
    ))
    return results


def format_report(results: Sequence[DiagnosticResult],
                  only_problems: bool = True) -> str:
    """Format the diagnostics as a printable text block."""
    shown = [r for r in results if r.is_problem] if only_problems else list(results)
    if not shown:
        return 'asw_stclq diagnostics: no problems detected.'

    icon = {'warning': '!', 'error': 'X', 'info': 'i'}
    lines = ['-' * 70,
             'asw_stclq diagnostics — the result below may not be interpretable:',
             '-' * 70]
    for r in shown:
        lines.append(f'  [{icon.get(r.severity, "?")}] {r.name}')
        for chunk in _wrap(r.message, 62):
            lines.append(f'      {chunk}')
    lines.append('-' * 70)
    return '\n'.join(lines)


def _wrap(text: str, width: int) -> List[str]:
    """Wrap by width (textwrap is not imported, to avoid extra import overhead)."""
    words, lines, cur = text.split(), [], ''
    for w in words:
        if len(cur) + len(w) + 1 > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = f'{cur} {w}'.strip()
    if cur:
        lines.append(cur)
    return lines
