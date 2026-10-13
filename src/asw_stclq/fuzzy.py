#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fuzzy neighbourhood weights (FGWCLQ support)
============================================

Implements the fuzzy-membership component ``w_f`` of the Fuzzy Geographically Weighted
Colocation Quotient (FGWCLQ) proposed by

    Li L, Duan L, Li M, Mai X. Exploring the spatial association between spatial categorical
    data using a fuzzy geographically weighted colocation quotient method.
    ISPRS International Journal of Geo-Information 2025;14(8):296.
    https://doi.org/10.3390/ijgi14080296

Relation to the composable weight engine
----------------------------------------
FGWCLQ replaces the hard distance cutoff of the deterministic kernel by a **continuous
membership** on a soft interval ``[d1, d2]``. The fuzzy geographically weighted value is the
product of an ordinary kernel and the membership,

    FGW(oi, oj) = U(d(oi, oj)) * W(d(oi, oj)),

so in the ``CLQ_AB = f(w_s w_t w_a w_f)`` form used throughout this package it is simply the
existing spatial kernel ``w_s`` (evaluated at the core bandwidth ``d1``) times the fuzzy
membership ``w_f``. Setting the other components to their neutral value 1 therefore yields
FGWCLQ on the same computation path as the rest of the family.

Notes on fidelity to the original implementation
------------------------------------------------
Two details of the released MATLAB package differ from the published equations; this module
follows **the paper**:

* the transition-zone kernel uses ``exp(-0.5 * d**2 / d1**2)`` (the paper's Eq. 5, and the
  behaviour of the original ``stepOneDist.m``), whereas the adaptive branch of the original
  ``funLCLQT.m`` divides by ``d2**2`` instead;
* the global function ``funGCLQTv4.m`` of the released package applies no transition zone at
  all, which contradicts the global definition in the paper's Eq. 9.

The membership is defined for a single period; temporal weights are an independent component
of the engine and combine multiplicatively as usual.

Interaction with the choice of base kernel
------------------------------------------
``U(d) * W(d)`` differs from ``W(d)`` only where the base kernel still carries weight beyond
``d1``. With the Gaussian or inverse-distance kernel (both unbounded) the membership carves
a soft boundary out of the tail, so FGWCLQ is a genuine extension. With the **box or
Epanechnikov** kernel the base kernel is *already* exactly zero beyond ``d1``, so

    U(d) * W(d) == W(d)   for every d2 > d1,

and the fuzzy component is inert. This follows from the definition rather than from an
implementation choice; the toolkit accepts either kernel and reports the same matrix, which
``tests/test_spatial_kernels.py`` pins down.

Author: ASW-STCLQ SoftwareX project
"""

import warnings

import numpy as np

__all__ = [
    'fuzzy_membership',
    'fuzzy_bandwidth_rule_of_thumb',
]

METERS_PER_DEG_LAT = 111000.0


def fuzzy_membership(distance, d1, d2):
    r"""Fuzzy-membership degree ``U(d)`` of the fuzzy neighbourhood.

    The piecewise-linear membership of the paper's Eq. 3:

    .. math::
        U(d) = \begin{cases}
            1, & d \le d_1 \\
            1 - \dfrac{d - d_1}{d_2 - d_1}, & d_1 < d \le d_2 \\
            0, & d > d_2
        \end{cases}

    The function is continuous at both ``d1`` and ``d2``, which is precisely what removes the
    abrupt weight change of a hard distance cutoff. Weights vanish exactly at ``d2``, so the
    fuzzy kernel has **bounded support** and no truncation approximation is needed.

    Parameters
    --------------
    distance : float or np.ndarray
        Distance(s), in the same unit as ``d1`` and ``d2``.
    d1 : float
        Core bandwidth: full membership inside this radius.
    d2 : float
        Outer bandwidth: membership reaches zero here. Values ``d2 <= d1`` leave the
        transition zone empty, so the membership degenerates into a hard cutoff at ``d1``.

    Returns
    ----------------
    float or np.ndarray
        Membership degree(s) in ``[0, 1]``.
    """
    d1 = float(d1)
    d2 = float(d2)
    d = np.asarray(distance, dtype=np.float64)

    if not np.isfinite(d1) or not np.isfinite(d2):
        raise ValueError(f'd1 and d2 must be finite, got d1={d1!r}, d2={d2!r}')
    if d2 <= 0:
        raise ValueError(f'd2 (outer bandwidth) must be positive, got {d2!r}')

    if d2 <= d1:
        # Empty transition zone: the membership degenerates into a hard cutoff at d1.
        u = (d <= d1).astype(np.float64)
    else:
        u = np.clip(1.0 - (d - d1) / (d2 - d1), 0.0, 1.0)

    if u.ndim == 0:
        return float(u)
    return u


def fuzzy_bandwidth_rule_of_thumb(coords: np.ndarray,
                                  max_pairs: int = 2_000_000,
                                  seed: int = 0) -> tuple:
    """Data-driven fuzzy bandwidths after the paper's rule of thumb (Eq. 7-8).

    The original paper proposes

        ``d1 = max(0, m - sigma)`` and ``d2 = m + sigma``,

    where ``m`` and ``sigma`` are the mean and the standard deviation of the distances between
    all pairs of points. Distances use the same anisotropic metric as the estimator: longitude
    is scaled by ``cos(mean latitude)`` and latitude by 111 km per degree.

    The exact mean and standard deviation require all ``n(n-1)/2`` pairwise distances, which is
    ``O(n**2)`` and infeasible for large point patterns. When the number of pairs exceeds
    ``max_pairs`` the statistics are therefore estimated from a uniform random sample of pairs,
    and the returned values are approximations.

    Parameters
    --------------
    coords : np.ndarray, shape (n, 2)
        Coordinates ``[lon, lat]``.
    max_pairs : int, default 2_000_000
        Above this many pairs, sample instead of enumerating.
    seed : int, default 0
        Seed of the random-pair sampler (ignored when enumerating exactly).

    Returns
    ----------------
    (float, float)
        The pair ``(d1, d2)`` in metres.

    Warns
    ---------
    UserWarning
        When ``m <= sigma`` the rule of thumb yields ``d1 = 0``, which is not a usable kernel
        bandwidth; a positive core bandwidth must then be supplied explicitly.
    """
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f'coords must have shape (n, 2), got {coords.shape}')
    if max_pairs < 1:
        raise ValueError(f'max_pairs must be >= 1, got {max_pairs!r}')

    n = coords.shape[0]
    if n < 2:
        raise ValueError(f'at least 2 points are required, got {n}')

    mean_lat = float(np.mean(coords[:, 1]))
    scale_lon = METERS_PER_DEG_LAT * np.cos(np.radians(mean_lat))
    scale_lat = METERS_PER_DEG_LAT
    scaled = np.column_stack([coords[:, 0] * scale_lon, coords[:, 1] * scale_lat])

    total_pairs = n * (n - 1) // 2
    if total_pairs <= max_pairs:
        from scipy.spatial.distance import pdist
        dist = pdist(scaled)
        sampled = False
    else:
        rng = np.random.default_rng(seed)
        i = rng.integers(0, n, size=int(max_pairs))
        j = rng.integers(0, n, size=int(max_pairs))
        keep = i != j
        i, j = i[keep], j[keep]
        diff = scaled[i] - scaled[j]
        dist = np.sqrt(np.einsum('ij,ij->i', diff, diff))
        sampled = True

    m = float(np.mean(dist))
    sigma = float(np.std(dist, ddof=1)) if dist.size > 1 else 0.0
    d1 = max(0.0, m - sigma)
    d2 = m + sigma

    if d1 <= 0.0:
        warnings.warn(
            f'The rule of thumb gives d1 = max(0, m - sigma) = 0 because the mean pairwise '
            f'distance m = {m:,.0f} m does not exceed one standard deviation '
            f'(sigma = {sigma:,.0f} m). A zero core bandwidth is not a usable kernel, so '
            f'supply the core bandwidth explicitly instead of using this rule.',
            UserWarning,
            stacklevel=2,
        )

    if sampled:
        warnings.warn(
            f'The exact mean and standard deviation of {total_pairs:,} pairwise distances '
            f'were estimated from a random sample of {dist.size:,} pairs (max_pairs='
            f'{max_pairs:,}). The returned bandwidths are therefore approximations.',
            UserWarning,
            stacklevel=2,
        )

    return d1, d2
