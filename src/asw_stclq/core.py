#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Attribute-Similarity-Weighted Spatiotemporal Co-location Quotient (ASW-STCLQ)


Extends GTWCLQ by incorporating attribute similarity weighting to detect
conditioned spatiotemporal associations.

Features:
- Single-period Global ASW-STCLQ
- Single-period Local ASW-STCLQ
- Multi-period Global ASW-STCLQ
- Multi-period Local ASW-STCLQ
- Attribute kernel functions (continuous, categorical, ordinal)
- Automatic bandwidth selection for attributes
- Monte Carlo significance testing
- Acceleration: Numba JIT + joblib parallel + chunked computation
- Multi-scale bandwidth optimization
- scikit-learn compatible API
- GeoDataFrame integration

Author: ASW-STCLQ Implementation
Date: 2026-02
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from scipy.optimize import minimize_scalar, brentq
try:
    from scipy.spatial import cKDTree
except ImportError:
    from scipy.spatial import KDTree as cKDTree
import warnings
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass
from enum import Enum
import time
import math
import itertools
from abc import ABC, abstractmethod

# For scikit-learn compatibility
try:
    from sklearn.base import BaseEstimator, TransformerMixin
    from sklearn.model_selection import KFold, GridSearchCV, cross_val_score
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.metrics import make_scorer
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

    class BaseEstimator:  # minimal placeholder when scikit-learn is absent
        """Fallback base class used only when scikit-learn is unavailable."""

    class TransformerMixin:  # minimal placeholder when scikit-learn is absent
        """Fallback mixin used only when scikit-learn is unavailable."""

# For GeoDataFrame integration
try:
    import geopandas as gpd
    GEOPANDAS_AVAILABLE = True
except ImportError:
    GEOPANDAS_AVAILABLE = False

# For visualization
try:
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    from matplotlib.colors import Normalize
    import networkx as nx
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

# Check optional dependencies
try:
    from numba import jit, prange, set_num_threads, float64, int64
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator
    prange = range
    set_num_threads = lambda x: None
    float64 = np.float64
    int64 = np.int64

try:
    from joblib import Parallel, delayed
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False

# GPU support removed for social science users (most don't have dedicated GPUs)
CUPY_AVAILABLE = False


# =============================================================================
# Module-level Numba kernels (shared by all JIT code paths)
# =============================================================================
#
# Attribute type codes (aligned with AttributeType):
#   0 = continuous  -> Gaussian kernel, exp(-0.5*(dz/b)^2)
#   1 = categorical -> Indicator kernel, 1 if equal else 0
#   2 = ordinal     -> Linear decay kernel, max(0, 1 - |dz|/r)
#   3 = binary      -> Indicator kernel, 1 if equal else 0

@jit(nopython=True, cache=True)
def _fuzzy_weight_nb(dist: float, d1: float, d2: float) -> float:
    """
    Fuzzy-membership weight w_f = U(d) (Numba version).

    Piecewise-linear membership of the fuzzy neighbourhood of Li et al. (2025): 1 inside the
    core region ``d <= d1``, a linear decay ``1 - (d-d1)/(d2-d1)`` across the transition zone
    ``d1 < d < d2``, and 0 beyond. Disabled when ``d2 <= 0`` (the sentinel used by the
    non-fuzzy call paths), in which case the neutral element 1 is returned so that the
    multiplication has no effect.
    """
    if d2 <= 0.0:
        return 1.0
    if dist <= d1:
        return 1.0
    if d2 <= d1 or dist >= d2:
        return 0.0
    return 1.0 - (dist - d1) / (d2 - d1)


# =============================================================================
# Spatial kernels
# =============================================================================
#
# Spatial kernel codes (the single source of truth shared by the Numba kernels,
# the reference implementation and the fast backend):
#
#   0 = gaussian          exp(-0.5*(d/b)^2)      infinite support, truncated at cutoff
#   1 = box               1 if d <= b else 0      exactly zero beyond b
#   2 = inverse_distance  1/(d + eps)             infinite support, truncated at cutoff
#   3 = epanechnikov      0.75*(1-(d/b)^2) if d <= b else 0, exactly zero beyond b
#
# Kernels 1 and 3 have bounded support, so truncating at the bandwidth is exact
# (no spatial_cutoff_factor is involved); kernels 0 and 2 need a cutoff factor.

_SPATIAL_KERNEL_CODES = {
    'gaussian': 0,
    'box': 1,
    'inverse_distance': 2,
    'epanechnikov': 3,
}

#: Kernels whose support ends exactly at the bandwidth, so they need no cutoff factor.
_BOUNDED_SUPPORT_KERNELS = frozenset({'box', 'epanechnikov'})


@jit(nopython=True, cache=True)
def _finite_sample_share_nb(type_counts, n):
    """Finite-sample shares p_{B|A} = (N_B - 1[A = B]) / (N - 1), as a (K, K) matrix."""
    n_types = type_counts.shape[0]
    out = np.zeros((n_types, n_types))
    if n > 1:
        inv_n1 = 1.0 / (n - 1)
        for a in range(n_types):
            for b in range(n_types):
                out[a, b] = (type_counts[b] - (1.0 if a == b else 0.0)) * inv_n1
    return out


def _finite_sample_share(type_counts, n):
    """NumPy twin of :func:`_finite_sample_share_nb` for the reference path."""
    counts = np.asarray(type_counts, dtype=np.float64)
    n_types = counts.shape[0]
    if n <= 1:
        return np.zeros((n_types, n_types), dtype=np.float64)
    return (counts[None, :] - np.eye(n_types)) / (n - 1)


@jit(nopython=True, cache=True)
def _spatial_weight_nb(dist: float, bandwidth: float,
                       kernel_code: int, eps: float) -> float:
    """
    Spatial kernel weight w_s (Numba version), dispatched by ``kernel_code``.

    Mirrors :meth:`ASW_STCLQ.spatial_weight` exactly; the two are cross-checked in
    ``tests/test_spatial_kernels.py``. Code 0 (Gaussian) is the fallback so that an
    unexpected code cannot silently change the numerics of the default path.
    """
    if kernel_code == 1:                                # box
        return 1.0 if dist <= bandwidth else 0.0
    if kernel_code == 2:                                # inverse distance
        return 1.0 / (dist + eps)
    if kernel_code == 3:                                # Epanechnikov
        if bandwidth <= 0.0 or dist > bandwidth:
            return 0.0
        q = dist / bandwidth
        return 0.75 * (1.0 - q * q)
    return np.exp(-0.5 * (dist / bandwidth) ** 2)       # gaussian


def spatial_kernel_values(dist: np.ndarray, bandwidth: float,
                          kernel_code: int, eps: float = 1e-10) -> np.ndarray:
    """
    Vectorised spatial kernel, mirroring :func:`_spatial_weight_nb`.

    Used by the sparse-cache backend (:class:`asw_stclq.fast.FastCLQv2`), which
    evaluates the kernel over the whole pair array at once.
    """
    d = np.asarray(dist, dtype=np.float64)
    if kernel_code == 1:                                # box
        return (d <= bandwidth).astype(np.float64)
    if kernel_code == 2:                                # inverse distance
        return 1.0 / (d + eps)
    if kernel_code == 3:                                # Epanechnikov
        if bandwidth <= 0.0:
            return np.zeros_like(d)
        q = d / bandwidth
        return np.where(d <= bandwidth, 0.75 * (1.0 - q * q), 0.0)
    return np.exp(-0.5 * (d / bandwidth) ** 2)          # gaussian


@jit(nopython=True, cache=True)
def _attribute_weight_kernel(z_i: np.ndarray, z_j: np.ndarray,
                             attr_types: np.ndarray,
                             bandwidths: np.ndarray,
                             ordinal_ranges: np.ndarray) -> float:
    """
    Attribute-similarity weight dispatched by attribute type (Numba version).

    Semantics are identical to ``AttributeKernelCalculator.compute_weight``,
    but it can be called from all JIT computation paths in nopython mode.
    """
    n_attr = len(z_i)
    if n_attr == 0:
        return 1.0

    total = 0.0
    for k in range(n_attr):
        t = int(attr_types[k])

        if t == 0:  # continuous: Gaussian
            b = bandwidths[k]
            if b > 0.0:
                d = z_i[k] - z_j[k]
                total += np.exp(-0.5 * (d / b) ** 2)
            else:
                # fall back to the indicator kernel when no bandwidth is given
                total += 1.0 if abs(z_i[k] - z_j[k]) < 1e-10 else 0.0

        elif t == 1 or t == 3:  # categorical / binary: indicator
            total += 1.0 if z_i[k] == z_j[k] else 0.0

        elif t == 2:  # ordinal: linear decay
            r = ordinal_ranges[k]
            if r > 0.0:
                w = 1.0 - abs(z_i[k] - z_j[k]) / r
                total += w if w > 0.0 else 0.0
            else:
                total += 1.0 if z_i[k] == z_j[k] else 0.0

        else:
            total += 1.0

    return total / n_attr


@jit(nopython=True, cache=True)
def _temporal_weight_kernel(tw_type: int, time_diff: float,
                            n_periods: int, tau: float) -> float:
    """
    Unified temporal weight kernel (semantics identical to
    ``ASW_STCLQ.temporal_weight``).

    tw_type: 0=none, 1=inverse_dt, 2=exponential, 3=inverse_n, 4=inverse_n_squared

    Note: ``inverse_n`` / ``inverse_n_squared`` depend only on the total number
    of periods, so they are constant factors that cancel out in the numerator
    and denominator of a ratio-type statistic (no effect on the results); to
    capture temporal proximity effects, use ``inverse_dt`` or ``exponential``.
    """
    if tw_type == 1:  # inverse_dt
        return 1.0 / (1.0 + abs(time_diff))
    if tw_type == 2:  # exponential
        t = tau if tau > 0.0 else 1.0
        return np.exp(-abs(time_diff) / t)
    if tw_type == 3:  # inverse_n
        return 1.0 / n_periods if n_periods > 1 else 1.0
    if tw_type == 4:  # inverse_n_squared
        return 1.0 / (n_periods * n_periods) if n_periods > 1 else 1.0
    return 1.0


def _build_attr_parameter_arrays(attribute_specs, n_attrs: int):
    """
    Convert a list of ``AttributeSpec`` into the three numeric arrays required
    by the Numba kernels.

    Returns
    -----------
    attr_types : np.ndarray (n_attrs,)
        0=continuous, 1=categorical, 2=ordinal, 3=binary
    bandwidths : np.ndarray (n_attrs,)
        Bandwidth for continuous attributes; 1.0 (unused) otherwise
    ordinal_ranges : np.ndarray (n_attrs,)
        Value range for ordinal attributes; 1.0 (unused) otherwise
    """
    attr_types = np.zeros(n_attrs, dtype=np.int64)
    bandwidths = np.ones(n_attrs, dtype=np.float64)
    ordinal_ranges = np.ones(n_attrs, dtype=np.float64)

    type_code = {
        AttributeType.CONTINUOUS: 0,
        AttributeType.CATEGORICAL: 1,
        AttributeType.ORDINAL: 2,
        AttributeType.BINARY: 3,
    }

    for k in range(min(n_attrs, len(attribute_specs))):
        spec = attribute_specs[k]
        attr_types[k] = type_code.get(spec.type, 0)

        if spec.type == AttributeType.CONTINUOUS:
            bandwidths[k] = float(spec.bandwidth) if spec.bandwidth else 0.0

        if spec.type == AttributeType.ORDINAL:
            if spec.ordinal_range:
                ordinal_ranges[k] = float(spec.ordinal_range)
            else:
                # when no range is given explicitly, use the bandwidth field as the range
                ordinal_ranges[k] = float(spec.bandwidth) if spec.bandwidth else 1.0

    return attr_types, bandwidths, ordinal_ranges


def _block_partition(n: int, n_blocks: int = None):
    """
    Partition n points into several blocks and return the block boundary
    pointers (length n_blocks+1) and the number of blocks.

    Used for "point-block parallelism" in Numba ``prange``: each block uses a
    thread-private accumulator, writes to ``partial[blk]`` afterwards (block
    indices are all distinct), and a serial reduction is performed at the end.
    This avoids concurrent writes to shared arrays (a data race) while still
    making full use of multiple cores.
    """
    import os

    if n_blocks is None:
        n_cpu = os.cpu_count() or 4
        n_blocks = int(min(max(8, 4 * n_cpu), max(1, n // 100)))
    n_blocks = max(1, min(int(n_blocks), int(n)))

    ptrs = np.linspace(0, n, n_blocks + 1).astype(np.int64)
    return ptrs, n_blocks


def benjamini_hochberg_fdr(p_values: np.ndarray) -> np.ndarray:
    """
    Benjamini-Hochberg FDR correction.

    Flattens a p-value array of any shape and returns q-values (adjusted
    p-values) with the same shape.
    """
    p = np.asarray(p_values, dtype=np.float64)
    shape = p.shape
    flat = p.ravel()
    n = flat.size
    if n == 0:
        return p.copy()

    order = np.argsort(flat)
    ranked = flat[order] * n / (np.arange(n) + 1.0)
    # enforce monotonicity (running minimum from largest to smallest)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]

    q = np.empty(n, dtype=np.float64)
    q[order] = np.clip(ranked, 0.0, 1.0)
    return q.reshape(shape)


def bonferroni_correction(p_values: np.ndarray, n_tests: int = None) -> np.ndarray:
    """Bonferroni correction: p_adj = min(p * n_tests, 1)."""
    p = np.asarray(p_values, dtype=np.float64)
    m = n_tests if n_tests is not None else p.size
    return np.clip(p * m, 0.0, 1.0)


# =============================================================================
# Enums and Data Classes
# =============================================================================

class AttributeType(Enum):
    """Attribute variable type"""
    CONTINUOUS = 'continuous'  # continuous variable
    CATEGORICAL = 'categorical'  # categorical variable
    ORDINAL = 'ordinal'  # ordinal variable
    BINARY = 'binary'  # binary variable


class KernelType(Enum):
    """Kernel function type"""
    GAUSSIAN = 'gaussian'
    BOX = 'box'
    INVERSE_DISTANCE = 'inverse_distance'
    EPANECHNIKOV = 'epanechnikov'


class TemporalWeightType(Enum):
    """Temporal weight type"""
    NONE = 'none'  # no temporal weight
    INVERSE_DT = 'inverse_dt'  # 1/(1+|Δt|), decays with the pairwise time difference
    EXPONENTIAL = 'exponential'  # exp(-|Δt|/τ), τ set by temporal_bandwidth
    INVERSE_N = 'inverse_n'  # 1/n (period-level normalisation; a constant factor for ratios that cancels out)
    INVERSE_N_SQUARED = 'inverse_n_squared'  # 1/n² (same as above)


@dataclass
class AttributeSpec:
    """Attribute variable specification"""
    name: str
    type: AttributeType
    bandwidth: Optional[float] = None
    categories: Optional[List] = None  # for categorical variables
    ordinal_range: Optional[float] = None  # for ordinal variables


# =============================================================================
# Attribute Kernel Functions
# =============================================================================

class AttributeKernelCalculator:
    """
    Attribute kernel calculator
    
    Supports kernel function computation for multiple attribute types
    """
    
    def __init__(self, specs: List[AttributeSpec]):
        """
        Parameters:
        -------------------
        specs : List[AttributeSpec]
            List of attribute variable specifications
        """
        self.specs = specs
        self.n_attributes = len(specs)
        
    def compute_weight(self, z_i: np.ndarray, z_j: np.ndarray) -> float:
        """
        Compute the attribute-similarity weight between two points
        
        Parameters:
        -------------------
        z_i : np.ndarray
            Attribute vector of point i
        z_j : np.ndarray
            Attribute vector of point j
            
        Returns:
        ----------------
        float
            Attribute-similarity weight in [0, 1]
        """
        total_weight = 0.0
        
        for k, spec in enumerate(self.specs):
            if spec.type == AttributeType.CONTINUOUS:
                # Gaussian kernel
                if spec.bandwidth is not None and spec.bandwidth > 0:
                    diff = z_i[k] - z_j[k]
                    weight = np.exp(-0.5 * (diff / spec.bandwidth) ** 2)
                else:
                    weight = 1.0 if np.abs(z_i[k] - z_j[k]) < 1e-10 else 0.0
                    
            elif spec.type == AttributeType.CATEGORICAL:
                # Indicator function (exact match)
                weight = 1.0 if z_i[k] == z_j[k] else 0.0
                
            elif spec.type == AttributeType.ORDINAL:
                # Ordinal kernel: prefer ordinal_range, fall back to bandwidth when absent
                r_m = spec.ordinal_range
                if r_m is None or r_m <= 0:
                    r_m = spec.bandwidth
                if r_m is not None and r_m > 0:
                    diff = np.abs(z_i[k] - z_j[k])
                    weight = max(0.0, 1.0 - diff / r_m)
                else:
                    weight = 1.0 if z_i[k] == z_j[k] else 0.0
                    
            elif spec.type == AttributeType.BINARY:
                # Binary variable (indicator kernel: 1 if matched, else 0)
                weight = 1.0 if z_i[k] == z_j[k] else 0.0
            
            else:
                weight = 1.0
            
            total_weight += weight
        
        # normalise
        return total_weight / self.n_attributes if self.n_attributes > 0 else 1.0
    
    @staticmethod
    @jit(nopython=True, cache=True)
    def _compute_weight_numba(z_i: np.ndarray, z_j: np.ndarray,
                              bandwidths: np.ndarray, types: np.ndarray,
                              ordinal_ranges: np.ndarray) -> float:
        """
        Numba-accelerated attribute weight computation
        
        types: 0=continuous, 1=categorical, 2=ordinal, 3=binary
        """
        n_attr = len(z_i)
        total_weight = 0.0
        
        for k in range(n_attr):
            attr_type = int(types[k])
            
            if attr_type == 0:  # continuous
                if bandwidths[k] > 0:
                    diff = z_i[k] - z_j[k]
                    weight = np.exp(-0.5 * (diff / bandwidths[k]) ** 2)
                else:
                    weight = 1.0
                    
            elif attr_type == 1:  # categorical
                weight = 1.0 if z_i[k] == z_j[k] else 0.0
                
            elif attr_type == 2:  # ordinal
                if ordinal_ranges[k] > 0:
                    diff = np.abs(z_i[k] - z_j[k])
                    weight = max(0.0, 1.0 - diff / ordinal_ranges[k])
                else:
                    weight = 1.0
                    
            elif attr_type == 3:  # binary
                weight = 1.0 if z_i[k] == z_j[k] else 0.0
            
            else:
                weight = 1.0
            
            total_weight += weight
        
        return total_weight / n_attr if n_attr > 0 else 1.0


# =============================================================================
# Bandwidth Selection for Attributes
# =============================================================================

class AttributeBandwidthSelector:
    """
    Attribute bandwidth selector
    
    Supports several bandwidth selection methods:
    - Silverman rule
    - Cross-Validation (CV)
    - Maximum Likelihood (ML)
    - automatic selection of the best method
    """
    
    @staticmethod
    def silverman_rule(data: np.ndarray) -> float:
        """
        Select the bandwidth of a continuous variable via the Silverman rule
        
        h = 0.9 * min(std, IQR/1.34) * n^(-1/5)
        
        Parameters:
        -------------------
        data : np.ndarray
            Attribute data
            
        Returns:
        ----------------
        float
            Optimal bandwidth
        """
        n = len(data)
        std = np.std(data)
        q75, q25 = np.percentile(data, [75, 25])
        iqr = q75 - q25
        
        bandwidth = 0.9 * min(std, iqr / 1.34) * (n ** (-1/5))
        return max(bandwidth, 1e-6)  # ensure the bandwidth is positive
    
    @staticmethod
    def cross_validation(data: np.ndarray, 
                        min_bw: float = None, 
                        max_bw: float = None,
                        n_candidates: int = 20,
                        optimization: str = 'grid',
                        max_samples: int = 5000) -> float:
        """
        Cross-validation bandwidth selection
        
        Maximise the leave-one-out likelihood (Leave-One-Out Cross-Validation, LOO-CV)
        
        Parameters:
        -------------------
        data : np.ndarray
            Attribute data
        min_bw : float, optional
            Minimum bandwidth
        max_bw : float, optional
            Maximum bandwidth
        n_candidates : int
            Number of candidates for the grid search
        optimization : str
            'grid' - grid search
            'golden' - golden-section search
            'brent' - Brent method
        max_samples : int
            Maximum number of samples, to avoid memory overflow
            
        Returns:
        ----------------
        float
            Optimal bandwidth
        """
        n = len(data)
        std = np.std(data)
        
        # sample large datasets to avoid memory overflow
        if n > max_samples:
            np.random.seed(42)
            sample_idx = np.random.choice(n, max_samples, replace=False)
            data = data[sample_idx]
            n = max_samples
            print(f"    [CV] Sampling {max_samples} points for bandwidth estimation (total: {len(data)})")
        
        data = data.reshape(-1, 1)
        
        if min_bw is None:
            min_bw = std * 0.1
        if max_bw is None:
            max_bw = std * 3.0
        
        # keep the bandwidth range sensible
        min_bw = max(min_bw, 1e-6)
        max_bw = max(max_bw, min_bw * 2)
        
        def loo_likelihood(bw):
            """Leave-one-out likelihood (negated, minimised)"""
            if bw <= 0:
                return np.inf
            # compute the kernel density estimate
            distances = cdist(data, data)
            weights = np.exp(-0.5 * (distances / bw) ** 2)
            np.fill_diagonal(weights, 0)  # exclude self
            
            # log-likelihood
            kde = weights.sum(axis=1) / ((n - 1) * bw * np.sqrt(2 * np.pi))
            kde = np.maximum(kde, 1e-10)  # avoid log(0)
            
            return -np.sum(np.log(kde))
        
        if optimization == 'grid':
            # grid search
            candidates = np.linspace(min_bw, max_bw, n_candidates)
            best_bw = candidates[0]
            best_score = loo_likelihood(best_bw)
            
            for bw in candidates[1:]:
                score = loo_likelihood(bw)
                if score < best_score:
                    best_score = score
                    best_bw = bw
            
            return best_bw
        
        elif optimization == 'golden':
            # golden-section search
            result = minimize_scalar(
                loo_likelihood,
                bounds=(min_bw, max_bw),
                method='bounded',
                options={'xatol': 1e-4}
            )
            return result.x
        
        elif optimization == 'brent':
            # Brent method
            try:
                result = minimize_scalar(
                    loo_likelihood,
                    bounds=(min_bw, max_bw),
                    method='bounded'
                )
                return result.x
            except:
                return AttributeBandwidthSelector.cross_validation(
                    data, min_bw, max_bw, n_candidates, 'grid'
                )
        
        else:
            return AttributeBandwidthSelector.cross_validation(
                data, min_bw, max_bw, n_candidates, 'grid'
            )
    
    @staticmethod
    def maximum_likelihood(data: np.ndarray,
                          min_bw: float = None,
                          max_bw: float = None,
                          method: str = 'optimize',
                          max_samples: int = 5000) -> float:
        """
        Maximum likelihood bandwidth selection
        
        Maximum likelihood criterion based on the kernel density estimate
        
        Parameters:
        -------------------
        data : np.ndarray
            Attribute data
        min_bw : float, optional
            Minimum bandwidth
        max_bw : float, optional
            Maximum bandwidth
        method : str
            'optimize' - use scipy optimisation
            'em' - EM algorithm iterations
        max_samples : int
            Maximum number of samples, to avoid memory overflow
            
        Returns:
        ----------------
        float
            Optimal bandwidth
        """
        n = len(data)
        std = np.std(data)
        
        # sample large datasets to avoid memory overflow
        if n > max_samples:
            np.random.seed(42)
            sample_idx = np.random.choice(n, max_samples, replace=False)
            data = data[sample_idx]
            n = max_samples
            print(f"    [ML] Sampling {max_samples} points for bandwidth estimation")
        
        if min_bw is None:
            min_bw = std * 0.1
        if max_bw is None:
            max_bw = std * 3.0
        
        min_bw = max(min_bw, 1e-6)
        max_bw = max(max_bw, min_bw * 2)
        
        if method == 'optimize':
            # use scipy.optimize to minimise the negative log-likelihood
            def neg_log_likelihood(bw):
                """Negative log-likelihood function"""
                if bw <= 0:
                    return np.inf
                
                # compute the log-likelihood of the kernel density estimate
                data_flat = data.flatten()
                
                # compute the density using a Gaussian kernel
                log_lik = 0.0
                for i in range(n):
                    # density estimate excluding self
                    other_data = np.delete(data_flat, i)
                    # Gaussian kernel density
                    densities = np.exp(-0.5 * ((other_data - data_flat[i]) / bw) ** 2)
                    density = np.sum(densities) / ((n - 1) * bw * np.sqrt(2 * np.pi))
                    density = max(density, 1e-10)
                    log_lik += np.log(density)
                
                return -log_lik
            
            # optimisation
            result = minimize_scalar(
                neg_log_likelihood,
                bounds=(min_bw, max_bw),
                method='bounded'
            )
            return result.x
        
        elif method == 'em':
            # iterative estimation by the EM algorithm
            # initialisation
            bw = (min_bw + max_bw) / 2
            data_flat = data.flatten()
            
            for iteration in range(50):  # at most 50 iterations
                bw_old = bw
                
                # E-step: compute the weights
                weights = np.zeros((n, n))
                for i in range(n):
                    for j in range(n):
                        if i != j:
                            weights[i, j] = np.exp(-0.5 * ((data_flat[i] - data_flat[j]) / bw) ** 2)
                    weights[i] /= (weights[i].sum() + 1e-10)
                
                # M-step: update the bandwidth
                numerator = 0.0
                denominator = 0.0
                for i in range(n):
                    for j in range(n):
                        if i != j:
                            diff_sq = (data_flat[i] - data_flat[j]) ** 2
                            numerator += weights[i, j] * diff_sq
                            denominator += weights[i, j]
                
                if denominator > 1e-10:
                    bw = np.sqrt(numerator / denominator / n)
                    bw = max(min_bw, min(max_bw, bw))
                
                # convergence check
                if abs(bw - bw_old) < 1e-6:
                    break
            
            return bw
        
        else:
            return AttributeBandwidthSelector.maximum_likelihood(
                data, min_bw, max_bw, 'optimize'
            )
    
    @staticmethod
    def scott_rule(data: np.ndarray) -> float:
        """
        Select the bandwidth via the Scott rule
        
        h = n^(-1/(d+4)) * std
        
        For one-dimensional data: h = n^(-1/5) * std
        """
        n = len(data)
        std = np.std(data)
        bandwidth = std * (n ** (-1/5))
        return max(bandwidth, 1e-6)
    
    @staticmethod
    def adaptive_bandwidth(data: np.ndarray, 
                          k_neighbors: int = 10,
                          max_samples: int = 5000) -> float:
        """
        Adaptive bandwidth selection
        
        Adaptive bandwidth based on k-nearest-neighbour distances
        
        Parameters:
        -------------------
        data : np.ndarray
            Attribute data
        k_neighbors : int
            Number of neighbours
        max_samples : int
            Maximum number of samples, to avoid memory overflow
            
        Returns:
        ----------------
        float
            Adaptive bandwidth
        """
        from scipy.spatial.distance import pdist, squareform
        
        n = len(data)
        
        # sample large datasets to avoid memory overflow
        if n > max_samples:
            np.random.seed(42)
            sample_idx = np.random.choice(n, max_samples, replace=False)
            data = data[sample_idx]
            n = max_samples
            print(f"    [Adaptive] Sampling {max_samples} points for bandwidth estimation")
        
        data = data.reshape(-1, 1)
        
        if n <= k_neighbors:
            k_neighbors = max(1, n - 1)
        
        # compute the distance matrix
        distances = squareform(pdist(data))
        
        # find the k-nearest-neighbour distance for each point
        k_dist = []
        for i in range(n):
            sorted_dists = np.sort(distances[i])
            k_dist.append(sorted_dists[k_neighbors])
        
        # use the median as the bandwidth
        bandwidth = np.median(k_dist)
        return max(bandwidth, 1e-6)
    
    @staticmethod
    def select_bandwidth(data: np.ndarray, 
                        attr_type: AttributeType,
                        method: str = 'silverman',
                        return_details: bool = False) -> Union[float, Dict]:
        """
        Automatically select the bandwidth
        
        Parameters:
        -------------------
        data : np.ndarray
            Attribute data
        attr_type : AttributeType
            Attribute type
        method : str
            'silverman' - Silverman rule
            'cv' - cross-validation
            'ml' or 'maximum_likelihood' - maximum likelihood
            'scott' - Scott rule
            'adaptive' - adaptive bandwidth
            'auto' - automatic selection of the best method
            'std' - standard deviation
        return_details : bool
            Whether to return detailed information
            
        Returns:
        ----------------
        float or dict
            Optimal bandwidth, or a dictionary with detailed information
        """
        if attr_type in [AttributeType.CATEGORICAL, AttributeType.BINARY]:
            return 1.0  # categorical variables need no bandwidth
        
        results = {}
        
        if method == 'silverman':
            bw = AttributeBandwidthSelector.silverman_rule(data)
            results['method'] = 'silverman'
            results['bandwidth'] = bw
            
        elif method == 'cv':
            bw = AttributeBandwidthSelector.cross_validation(data)
            results['method'] = 'cross_validation'
            results['bandwidth'] = bw
            
        elif method in ['ml', 'maximum_likelihood']:
            bw = AttributeBandwidthSelector.maximum_likelihood(data)
            results['method'] = 'maximum_likelihood'
            results['bandwidth'] = bw
            
        elif method == 'scott':
            bw = AttributeBandwidthSelector.scott_rule(data)
            results['method'] = 'scott'
            results['bandwidth'] = bw
            
        elif method == 'adaptive':
            bw = AttributeBandwidthSelector.adaptive_bandwidth(data)
            results['method'] = 'adaptive'
            results['bandwidth'] = bw
            
        elif method == 'std':
            bw = np.std(data)
            results['method'] = 'std'
            results['bandwidth'] = max(bw, 1e-6)
            
        elif method == 'auto':
            # automatic selection: compare the stability of several methods
            bws = {
                'silverman': AttributeBandwidthSelector.silverman_rule(data),
                'cv': AttributeBandwidthSelector.cross_validation(data),
                'ml': AttributeBandwidthSelector.maximum_likelihood(data),
                'scott': AttributeBandwidthSelector.scott_rule(data)
            }
            
            # choose the median (most robust)
            bw_values = list(bws.values())
            bw = np.median(bw_values)
            
            results['method'] = 'auto'
            results['bandwidth'] = bw
            results['all_methods'] = bws
            results['std_across_methods'] = np.std(bw_values)
            
        else:
            bw = AttributeBandwidthSelector.silverman_rule(data)
            results['method'] = 'silverman'
            results['bandwidth'] = bw
        
        if return_details:
            results['data_stats'] = {
                'n': len(data),
                'mean': float(np.mean(data)),
                'std': float(np.std(data)),
                'min': float(np.min(data)),
                'max': float(np.max(data))
            }
            return results
        else:
            return bw


# =============================================================================
# Main ASW-STCLQ Class
# =============================================================================

_ASW_STCLQ_BASES = (BaseEstimator, TransformerMixin) if SKLEARN_AVAILABLE else (object,)


class ASW_STCLQ(*_ASW_STCLQ_BASES):
    """
    Attribute-Similarity-Weighted Spatiotemporal Co-location Quotient (ASW-STCLQ)
    
    Multivariate co-location quotient model - scikit-learn-compatible version
    
    Extends GTWCLQ by introducing attribute-similarity weights to detect conditional spatiotemporal associations
    
    Features:
    -------------
    - Multi-scale bandwidth optimization (spatial and attribute)
    - scikit-learn compatible API (fit/transform/predict)
    - GeoDataFrame integration for seamless spatial data handling
    - Chunked computation for ultra-large datasets
    - Multi-core CPU parallelization (no GPU dependency)
    - Built-in visualization (co-location networks, spatiotemporal cubes)
    - Cross-validation compatibility
    """
    
    def __init__(self, 
                 attribute_specs: List[AttributeSpec],
                 spatial_kernel: str = 'gaussian',
                 temporal_weight_type: str = 'inverse_dt',
                 temporal_bandwidth: float = 1.0,
                 spatial_cutoff_factor: float = 3.0,
                 fuzzy_outer_bandwidth: Optional[float] = None,
                 n_jobs: int = -1,
                 use_attribute_weights: bool = True,
                 chunk_size: int = 10000,
                 max_memory_gb: float = 2.0,
                 verbose: bool = True,
                 diagnostics: bool = True,
                 rho_max: float = 0.01):
        """
        Parameters:
        -------------------
        attribute_specs : List[AttributeSpec]
            List of attribute variable specifications
        spatial_kernel : str or KernelType
            Spatial kernel function type: 'gaussian', 'box', 'inverse_distance' or
            'epanechnikov'. All four are available on every computation path, including the
            Numba-accelerated one. This is the kernel of the core region when fuzzy weighting
            is enabled. KernelType members are accepted as well. An unrecognised value raises
            ``ValueError`` instead of silently falling back to the Gaussian kernel.
        fuzzy_outer_bandwidth : float or None, default None
            Outer fuzzy bandwidth ``d2`` in metres. When set, the fuzzy-membership component
            ``w_f`` is enabled and the model reproduces the Fuzzy Geographically Weighted
            Colocation Quotient (FGWCLQ) of Li et al. (2025). The core bandwidth ``d1`` is the
            ``bandwidth`` argument of the analysis call, so only ``d2`` needs to be given here.
            The membership function is piecewise linear: ``U(d)=1`` for ``d <= d1``,
            ``U(d)=1-(d-d1)/(d2-d1)`` for ``d1 < d <= d2`` and ``U(d)=0`` beyond ``d2``.
            A Gaussian kernel times this membership gives exactly the fuzzy geographically
            weighted ``FGW = U(d) * W(d)`` of the original method. Weights vanish beyond ``d2``,
            so ``d2`` also replaces ``spatial_cutoff_factor * bandwidth`` as the truncation radius.
            **Left at ``None`` the model is bit-for-bit identical to the non-fuzzy engine.**
            ``None`` is therefore the default and no existing result changes.
        temporal_weight_type : str
            Temporal weight type: 'none', 'inverse_n', 'inverse_n_squared'
        n_jobs : int
            Number of parallel jobs; -1 means use all CPU cores
        use_attribute_weights : bool
            Whether to use attribute weights. When False, ASW-STCLQ is equivalent to GTWCLQ (spatial weights only)
        chunk_size : int
            Chunking size (number of points), for handling very large datasets
        max_memory_gb : float
            Maximum memory usage (GB), used to adjust the chunk size automatically
        verbose : bool
            Whether to print detailed progress information
        diagnostics : bool, default True
            Whether to run diagnostics automatically at the analysis entry point. Diagnostics raise a
            :class:`UserWarning` when: the neighbourhood fraction ρ exceeds ``rho_max``,
            attributes are highly collinear with types, group sample sizes are insufficient, or a set parameter
            is a constant factor in a ratio-type statistic. **Kept on by default** - when off, an out-of-range bandwidth silently returns a
            plausible but uninterpretable matrix. Diagnostics are also stored in
            ``self.last_diagnostics_``.
        rho_max : float, default 0.01
            Recommended upper bound on the neighbourhood fraction ρ = k̄(b)/N. When ρ exceeds this value, the global matrix is
            mechanically compressed towards 1, and the appearance of "no co-location" is driven by the bandwidth scale rather than the data.
        """
        self.attribute_specs = attribute_specs
        self.attribute_kernel = AttributeKernelCalculator(attribute_specs)

        # Accept both the string form and KernelType members; reject anything else loudly, so
        # that a typo cannot silently fall back to the Gaussian kernel.
        if isinstance(spatial_kernel, KernelType):
            spatial_kernel = spatial_kernel.value
        if spatial_kernel not in _SPATIAL_KERNEL_CODES:
            raise ValueError(
                f"spatial_kernel must be one of {sorted(_SPATIAL_KERNEL_CODES)}, "
                f"got {spatial_kernel!r}"
            )
        self.spatial_kernel = spatial_kernel
        self.temporal_weight_type = temporal_weight_type
        self.temporal_bandwidth = temporal_bandwidth
        self.spatial_cutoff_factor = spatial_cutoff_factor
        if fuzzy_outer_bandwidth is not None:
            fuzzy_outer_bandwidth = float(fuzzy_outer_bandwidth)
            if not np.isfinite(fuzzy_outer_bandwidth) or fuzzy_outer_bandwidth <= 0:
                raise ValueError(
                    f'fuzzy_outer_bandwidth (d2) must be a positive finite number, '
                    f'got {fuzzy_outer_bandwidth!r}'
                )
        self.fuzzy_outer_bandwidth = fuzzy_outer_bandwidth
        self.use_attribute_weights = use_attribute_weights
        self.n_jobs = n_jobs if JOBLIB_AVAILABLE else 1
        self.chunk_size = chunk_size
        self.max_memory_gb = max_memory_gb
        self.verbose = verbose
        self.diagnostics = diagnostics
        self.rho_max = rho_max
        
        self.eps = 1e-10
        self.is_fitted_ = False
        self.n_features_in_ = None
        self.feature_names_in_ = None
        
        # Diagnostics from the most recent analysis (populated when diagnostics=True)
        self.last_diagnostics_ = []
        
        # State variables for fitted model
        self.bandwidth_ = None
        self.attribute_bandwidths_ = None
        self.type_labels_ = None
        self.n_types_ = None
        self.results_ = {}
        
        # Print initialization status
        if self.verbose:
            print("=" * 70)
            print("ASW-STCLQ (Attribute-Similarity-Weighted Spatiotemporal Co-location Quotient) - scikit-learn-compatible version")
            print("=" * 70)
            print(f"  Attributes:        {len(attribute_specs)}")
            for spec in attribute_specs:
                print(f"    - {spec.name} ({spec.type.value})")
            print(f"  Spatial kernel:    {spatial_kernel}")
            print(f"  Temporal weight:   {temporal_weight_type}")
            print(f"  Numba JIT:         {'✓ Enabled' if NUMBA_AVAILABLE else '✗ Not available'}")
            print(f"  joblib parallel:   {'✓ Enabled' if JOBLIB_AVAILABLE else '✗ Not available'}")
            print(f"  Chunk size:        {chunk_size:,} points")
            print(f"  Max memory:        {max_memory_gb} GB")
            print(f"  CPU cores:         {self.n_jobs if self.n_jobs > 0 else 'all'}")
            print(f"  Diagnostics:       {'✓ Enabled' if diagnostics else '✗ Disabled'}"
                  f"  (rho_max={rho_max:g})")
            print("=" * 70)
    
    # =========================================================================
    # scikit-learn API Methods
    # =========================================================================
    
    def fit(self, X, y=None, **fit_params):
        """
        Fit the ASW-STCLQ model to the data.
        
        Parameters:
        -------------------
        X : array-like, shape (n_samples, n_features)
            Training data. Can be:
            - numpy array with columns: [lon, lat, type, attr1, attr2, ...]
            - pandas DataFrame with columns for coordinates, type, and attributes
            - geopandas GeoDataFrame with geometry column and attribute columns
        y : array-like, optional
            Not used, present for scikit-learn compatibility
        **fit_params : dict
            Additional parameters for bandwidth optimization
        
        Returns:
        ----------------
        self : object
            Returns self
        """
        # Convert input to standardized format
        X_processed, coords, types, attributes, time_periods = self._validate_and_prepare_X(X)
        
        # Store feature information for scikit-learn compatibility
        self.n_features_in_ = X_processed.shape[1] if hasattr(X_processed, 'shape') else None
        if hasattr(X, 'columns'):
            self.feature_names_in_ = list(X.columns)
        
        # Optimize bandwidths (multi-scale optimization)
        if self.verbose:
            print("\n" + "="*70)
            print("Multi-scale Bandwidth Optimization")
            print("="*70)
        
        # Optimize spatial bandwidth
        spatial_bw_result = self.optimize_spatial_bandwidth(
            coords, types, attributes, 
            method=fit_params.get('spatial_method', 'auto'),
            min_bw=fit_params.get('min_bw', 1000),
            max_bw=fit_params.get('max_bw', 500000),
            n_candidates=fit_params.get('n_candidates', 20)
        )
        self.bandwidth_ = spatial_bw_result['optimal_bandwidth']
        
        # Optimize attribute bandwidths
        attr_bw_result = self.optimize_attribute_bandwidths(
            attributes, 
            method=fit_params.get('attr_method', 'auto'),
            return_details=True
        )
        self.attribute_bandwidths_ = attr_bw_result
        
        # Store type labels
        self.type_labels_ = np.unique(types)
        self.n_types_ = len(self.type_labels_)
        
        # Mark as fitted
        self.is_fitted_ = True
        
        if self.verbose:
            print(f"\nFitted ASW-STCLQ model:")
            print(f"  Spatial bandwidth: {self.bandwidth_/1000:.2f} km")
            print(f"  Number of types: {self.n_types_}")
            print(f"  Attribute bandwidths optimized: {len(self.attribute_specs)}")
            print("="*70)
        
        return self
    
    def transform(self, X=None, analysis_type='global', **kwargs):
        """
        Transform data to ASW-STCLQ values.
        
        Parameters:
        -------------------
        X : array-like, optional
            Data to transform. If None, uses the training data.
        analysis_type : str
            Type of analysis: 'global', 'local', 'multi_period_global', 'multi_period_local'
        
        Returns:
        ----------------
        results : dict
            Dictionary containing ASW-STCLQ results
        """
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before transform")
        
        # Use training data if X is None
        if X is None:
            if not hasattr(self, '_training_data'):
                raise ValueError("No training data available. Provide X or call fit with store_training_data=True")
            X_processed, coords, types, attributes, time_periods = self._training_data
        else:
            X_processed, coords, types, attributes, time_periods = self._validate_and_prepare_X(X)
        
        # Check if bandwidth is available
        if self.bandwidth_ is None:
            raise ValueError("Bandwidth not optimized. Call fit first or provide bandwidth.")
        
        # Perform analysis based on type
        if analysis_type == 'global':
            results = self.single_period_global_asw_stclq(
                coords, types, attributes, self.bandwidth_
            )
        elif analysis_type == 'local':
            results = self.single_period_local_asw_stclq(
                coords, types, attributes, self.bandwidth_
            )
        elif analysis_type == 'multi_period_global' and time_periods is not None:
            results = self.multi_period_global_asw_stclq(
                coords, types, attributes, time_periods, self.bandwidth_
            )
        elif analysis_type == 'multi_period_local' and time_periods is not None:
            results = self.multi_period_local_asw_stclq(
                coords, types, attributes, time_periods, self.bandwidth_
            )
        else:
            raise ValueError(f"Unsupported analysis_type: {analysis_type}")
        
        # Store results
        self.results_[analysis_type] = results
        
        return results
    
    def predict(self, X=None, threshold=1.0, significance_level=0.05):
        """
        Predict co-location relationships (binary classification).
        
        Parameters:
        -------------------
        X : array-like, optional
            Data to predict. If None, uses the training data.
        threshold : float
            Threshold for co-location (default: 1.0)
        significance_level : float
            Significance level for Monte Carlo test
        
        Returns:
        ----------------
        predictions : array-like
            Binary predictions (1 = co-location, 0 = segregation/random)
        """
        # Get local results
        results = self.transform(X, analysis_type='local')
        
        # Extract LCLQ matrix
        lclq = results['mc_lclq']
        
        # Simple threshold-based prediction
        predictions = (lclq > threshold).astype(int)
        
        # If p-values available, apply significance filter
        if 'p_values' in results:
            significant = results['p_values'] < significance_level
            predictions = predictions * significant
        
        return predictions
    
    def fit_transform(self, X, y=None, **fit_params):
        """
        Fit to data, then transform it.
        
        Parameters:
        -------------------
        X : array-like
            Training data
        y : array-like, optional
            Not used
        **fit_params : dict
            Additional parameters for fitting
        
        Returns:
        ----------------
        results : dict
            ASW-STCLQ results
        """
        return self.fit(X, y, **fit_params).transform(X)
    
    def score(self, X, y=None):
        """
        Score the model (placeholder for scikit-learn compatibility).
        
        Returns the average ASW-STCLQ value as a simple score.
        """
        results = self.transform(X, analysis_type='global')
        gclq = results['mc_gclq']
        # Return average absolute deviation from 1 (random)
        return -np.mean(np.abs(gclq - 1.0))
    
    def _validate_and_prepare_X(self, X):
        """
        Validate input X and prepare data for ASW-STCLQ.
        
        Supports:
        - numpy array: shape (n_samples, n_features), columns: [lon, lat, type, attr1, attr2, ...]
        - pandas DataFrame: columns for coordinates, type, and attributes
        - geopandas GeoDataFrame: geometry column and attribute columns
        
        Returns:
        ----------------
        X_processed : np.ndarray
            Standardized data array
        coords : np.ndarray (n_samples, 2)
            Coordinates [lon, lat]
        types : np.ndarray (n_samples,)
            Type labels (integer encoded)
        attributes : np.ndarray (n_samples, n_attributes)
            Attribute matrix
        time_periods : np.ndarray (n_samples,) or None
            Time period labels (if available)
        """
        import pandas as pd
        import numpy as np
        
        # Store original for scikit-learn compatibility
        self._X_original = X
        
        # Initialize variables
        coords = None
        types = None
        attributes = None
        time_periods = None
        X_processed = None
        
        # Check if attribute_specs is defined
        if not hasattr(self, 'attribute_specs') or not self.attribute_specs:
            raise ValueError("attribute_specs must be provided during initialization")
        
        # Get attribute names from specs
        attr_names = [spec.name for spec in self.attribute_specs]
        
        # Case 1: numpy array
        if isinstance(X, np.ndarray):
            if X.ndim != 2:
                raise ValueError(f"Expected 2D array, got shape {X.shape}")
            
            n_samples = X.shape[0]
            n_cols = X.shape[1]
            
            # Minimum columns: lon, lat, type, at least 1 attribute
            if n_cols < 3:
                raise ValueError(f"Array must have at least 3 columns (lon, lat, type), got {n_cols}")
            
            # Extract coordinates (first 2 columns)
            coords = X[:, :2].astype(np.float64)
            
            # Extract type (third column)
            types = X[:, 2].astype(np.int64)
            
            # Extract attributes (remaining columns)
            if n_cols > 3:
                # Use remaining columns for attributes
                attr_data = X[:, 3:]
                # If we have more attributes than columns, use what's available
                n_attrs_available = attr_data.shape[1]
                if n_attrs_available < len(attr_names):
                    if self.verbose:
                        print(f"Warning: Expected {len(attr_names)} attributes, but only {n_attrs_available} columns available")
                    # Use available columns
                    attributes = attr_data
                else:
                    # Use first len(attr_names) columns
                    attributes = attr_data[:, :len(attr_names)]
            else:
                # No attribute columns
                attributes = np.zeros((n_samples, len(attr_names)))
                if self.verbose:
                    print("Warning: No attribute columns found, using zeros")
            
            # No time periods in array format unless specified
            time_periods = None
            
            # Create processed X
            X_processed = X
            
        # Case 2: pandas DataFrame (including GeoDataFrame)
        elif isinstance(X, pd.DataFrame):
            # Check for geometry column (GeoDataFrame)
            if GEOPANDAS_AVAILABLE and isinstance(X, gpd.GeoDataFrame):
                # Extract coordinates from geometry
                if X.crs is not None and self.verbose:
                    print(f"GeoDataFrame CRS: {X.crs}")
                
                # Check if geometry is point type
                if not all(X.geometry.type == 'Point'):
                    raise ValueError("All geometries must be Point type")
                
                # Extract coordinates from geometry
                coords = np.column_stack([X.geometry.x, X.geometry.y])
                
                # Remove geometry column for attribute extraction
                df_for_attrs = X.drop(columns=['geometry'])
            else:
                # Regular DataFrame - need to identify coordinate columns
                # Look for common coordinate column names
                coord_cols = []
                for col in X.columns:
                    col_lower = col.lower()
                    if any(pattern in col_lower for pattern in ['lon', 'longitude', 'x', 'lng']):
                        coord_cols.append((col, 0))  # longitude/x
                    elif any(pattern in col_lower for pattern in ['lat', 'latitude', 'y']):
                        coord_cols.append((col, 1))  # latitude/y
                
                if len(coord_cols) >= 2:
                    # Sort by column index (0 for lon, 1 for lat)
                    coord_cols.sort(key=lambda x: x[1])
                    lon_col, lat_col = coord_cols[0][0], coord_cols[1][0]
                    coords = X[[lon_col, lat_col]].values.astype(np.float64)
                    df_for_attrs = X.drop(columns=[lon_col, lat_col])
                else:
                    # Assume first two columns are coordinates
                    if self.verbose:
                        print("Warning: Could not identify coordinate columns, using first two columns")
                    coords = X.iloc[:, :2].values.astype(np.float64)
                    df_for_attrs = X.iloc[:, 2:]
            
            # Extract type column
            type_col = None
            for col in df_for_attrs.columns:
                col_lower = col.lower()
                if any(pattern in col_lower for pattern in ['type', 'category', 'class', 'label']):
                    type_col = col
                    break
            
            if type_col is None:
                # Assume first column after coordinates is type
                type_col = df_for_attrs.columns[0]
                if self.verbose:
                    print(f"Warning: Could not identify type column, using '{type_col}'")
            
            types_series = df_for_attrs[type_col]
            # Encode types to integers if needed
            if types_series.dtype == 'object' or pd.api.types.is_string_dtype(types_series):
                from sklearn.preprocessing import LabelEncoder
                le = LabelEncoder()
                types = le.fit_transform(types_series.values).astype(np.int64)
                self._type_encoder = le
            else:
                types = types_series.values.astype(np.int64)
            
            df_for_attrs = df_for_attrs.drop(columns=[type_col])
            
            # Extract time period column (optional)
            time_col = None
            for col in df_for_attrs.columns:
                col_lower = col.lower()
                if any(pattern in col_lower for pattern in ['time', 'year', 'month', 'date', 'period']):
                    time_col = col
                    break
            
            if time_col is not None:
                time_periods = df_for_attrs[time_col].values
                df_for_attrs = df_for_attrs.drop(columns=[time_col])
            else:
                time_periods = None
            
            # Extract attributes based on attribute_specs
            attributes_list = []
            for spec in self.attribute_specs:
                if spec.name in df_for_attrs.columns:
                    attr_values = df_for_attrs[spec.name].values
                    # Convert to float for continuous, keep as is for categorical
                    if spec.type == AttributeType.CONTINUOUS:
                        attr_values = attr_values.astype(np.float64)
                    attributes_list.append(attr_values)
                else:
                    # Attribute not found, use zeros
                    if self.verbose:
                        print(f"Warning: Attribute '{spec.name}' not found in data, using zeros")
                    attributes_list.append(np.zeros(len(X)))
            
            if attributes_list:
                attributes = np.column_stack(attributes_list)
            else:
                attributes = np.zeros((len(X), 0))
            
            # Create processed X
            X_processed = np.column_stack([coords, types, attributes])
            if time_periods is not None:
                # Add time periods as last column
                X_processed = np.column_stack([X_processed, time_periods])
        
        else:
            raise TypeError(f"Unsupported input type: {type(X)}. "
                          f"Expected numpy array, pandas DataFrame, or geopandas GeoDataFrame.")
        
        # Validate data
        if coords is None or types is None or attributes is None:
            raise ValueError("Failed to extract required data components")
        
        # Check for NaN values
        if np.any(np.isnan(coords)):
            raise ValueError("Coordinate data contains NaN values")
        if np.any(np.isnan(types)):
            raise ValueError("Type data contains NaN values")
        
        # Normalize coordinates if needed (convert to meters for spatial calculations)
        # This will be handled in the spatial kernel functions
        
        if self.verbose:
            print(f"Data prepared: {len(coords)} points, {len(np.unique(types))} types, "
                  f"{attributes.shape[1]} attributes")
            if time_periods is not None:
                print(f"Time periods: {len(np.unique(time_periods))} unique periods")
        
        return X_processed, coords, types, attributes, time_periods
    
    # =========================================================================
    # Bandwidth Optimization
    # =========================================================================
    
    def optimize_spatial_bandwidth(self, 
                                   coords: np.ndarray,
                                   types: np.ndarray,
                                   attributes: np.ndarray,
                                   method: str = 'auto',
                                   min_bw: float = 1000,
                                   max_bw: float = 500000,
                                   n_candidates: int = 20) -> Dict[str, Any]:
        """
        Optimise the spatial bandwidth
        
        Parameters:
        -------------------
        coords : np.ndarray (n, 2)
            Coordinates [lon, lat]
        types : np.ndarray (n,)
            Type labels
        attributes : np.ndarray (n, n_attrs)
            Attribute matrix
        method : str
            'auto', 'variogram', 'crossval', 'knn'
        """
        from scipy.spatial.distance import pdist
        
        n = len(coords)
        n_types = len(np.unique(types))
        
        print(f"\nOptimizing spatial bandwidth for {n} points, {n_types} types...")
        
        # compute the mean nearest-neighbour distance
        if n > 5000:
            idx = np.random.choice(n, 5000, replace=False)
            sample_coords = coords[idx]
        else:
            sample_coords = coords
        
        # use the mean nearest-neighbour distance as a reference
        tree = cKDTree(sample_coords)
        distances, _ = tree.query(sample_coords, k=2)  # k=2, the first is itself
        mean_nnd = np.mean(distances[:, 1])
        
        # use a fraction of the data range as a reference
        coord_ranges = np.ptp(sample_coords, axis=0)
        mean_range = np.mean(coord_ranges) * 111000  # convert to metres
        
        # choose the bandwidth
        if method == 'auto':
            if n > 50000:
                bw = mean_nnd * 111000 * 5
            elif n_types > 3:
                bw = mean_range * 0.2
            else:
                bw = mean_nnd * 111000 * 10
        elif method == 'knn':
            bw = mean_nnd * 111000 * 15  # k nearest neighbours
        else:
            bw = mean_range * 0.25
        
        bw = max(min_bw, min(max_bw, bw))
        
        print(f"Optimal spatial bandwidth: {bw/1000:.2f} km ({bw:.0f} meters)")
        
        return {'optimal_bandwidth': bw, 'method': method, 'mean_nnd': mean_nnd * 111000}
    
    def optimize_attribute_bandwidths(self, 
                                      attributes: np.ndarray,
                                      method: str = 'auto',
                                      return_details: bool = False) -> Union[List[float], Dict]:
        """
        Optimise the attribute bandwidths
        
        Parameters:
        -------------------
        attributes : np.ndarray (n, n_attrs)
            Attribute matrix
        method : str
            Bandwidth selection method:
            - 'silverman' - Silverman rule (fast, suitable for approximately normal distributions)
            - 'cv' - cross-validation (data-driven, more computation)
            - 'ml' or 'maximum_likelihood' - maximum likelihood estimation (best but most computation)
            - 'scott' - Scott rule (similar to Silverman)
            - 'adaptive' - adaptive bandwidth (based on k nearest neighbours)
            - 'auto' - automatic selection of the best method (recommended)
            - 'std' - standard deviation (simple but possibly inaccurate)
        return_details : bool
            Whether to return detailed information
            
        Returns:
        ----------------
        List[float] or Dict
            List of bandwidths, or a dictionary with detailed information
        """
        print(f"\n{'='*70}")
        print(f"Optimizing Attribute Bandwidths")
        print(f"{'='*70}")
        print(f"Method: {method}")
        print(f"Attributes: {len(self.attribute_specs)}")
        
        bandwidths = []
        details = {'method': method, 'attributes': {}}
        
        for k, spec in enumerate(self.attribute_specs):
            attr_info = {'name': spec.name, 'type': spec.type.value}
            
            if spec.type in [AttributeType.CONTINUOUS, AttributeType.ORDINAL]:
                data = attributes[:, k]
                
                # obtain the bandwidth and detailed information
                bw_result = AttributeBandwidthSelector.select_bandwidth(
                    data, spec.type, method, return_details=True
                )
                
                bw = bw_result['bandwidth']
                spec.bandwidth = bw  # update the spec
                bandwidths.append(bw)
                
                # record detailed information
                attr_info['bandwidth'] = bw
                attr_info['bandwidth_method'] = bw_result.get('method', method)
                attr_info['data_stats'] = bw_result.get('data_stats', {})
                
                if 'all_methods' in bw_result:
                    attr_info['all_methods'] = bw_result['all_methods']
                    attr_info['method_std'] = bw_result.get('std_across_methods', 0)
                
                print(f"\n  {spec.name} ({spec.type.value}):")
                print(f"    Selected bandwidth: {bw:.6f}")
                if 'data_stats' in bw_result:
                    stats = bw_result['data_stats']
                    print(f"    Data range: [{stats['min']:.4f}, {stats['max']:.4f}]")
                    print(f"    Data stats: mean={stats['mean']:.4f}, std={stats['std']:.4f}")
                if 'all_methods' in bw_result:
                    print(f"    Comparison across methods:")
                    for m, b in bw_result['all_methods'].items():
                        print(f"      {m}: {b:.6f}")
            else:
                bandwidths.append(1.0)
                attr_info['bandwidth'] = 1.0
                attr_info['note'] = 'Categorical/binary attribute - no bandwidth needed'
                print(f"\n  {spec.name} ({spec.type.value}):")
                print(f"    Using fixed bandwidth: 1.0 (categorical/binary)")
            
            details['attributes'][spec.name] = attr_info
        
        print(f"\n{'='*70}")
        print(f"Attribute Bandwidth Optimization Complete")
        print(f"{'='*70}")
        
        if return_details:
            details['bandwidths'] = bandwidths
            return details
        else:
            return bandwidths
    
    # =========================================================================
    # Kernel Weight Functions
    # =========================================================================
    
    def spatial_weight(self, distance: float, bandwidth: float) -> float:
        """
        Compute the spatial weight w_s for the configured kernel (reference implementation).

        Mirrors :func:`_spatial_weight_nb` exactly; ``tests/test_spatial_kernels.py``
        cross-checks the two so the reference and the Numba-accelerated path cannot drift
        apart. ``self.spatial_kernel`` is validated in ``__init__``, so the final ``raise``
        is unreachable unless the attribute is reassigned afterwards.
        """
        k = self.spatial_kernel
        if k == 'gaussian':
            return float(np.exp(-0.5 * (distance / bandwidth) ** 2))
        if k == 'box':
            return 1.0 if distance <= bandwidth else 0.0
        if k == 'inverse_distance':
            return 1.0 / (distance + self.eps)
        if k == 'epanechnikov':
            if bandwidth <= 0.0 or distance > bandwidth:
                return 0.0
            q = distance / bandwidth
            return 0.75 * (1.0 - q * q)
        raise ValueError(
            f"spatial_kernel must be one of {sorted(_SPATIAL_KERNEL_CODES)}, got {k!r}"
        )

    def fuzzy_weight(self, distance: float, bandwidth: float) -> float:
        """
        Compute the fuzzy-membership weight w_f, i.e. the membership degree U(d).

        The membership is piecewise linear with ``d1 = bandwidth`` (the core bandwidth) and
        ``d2 = fuzzy_outer_bandwidth`` (the outer bandwidth): 1 inside the core region, a linear
        decay to 0 across the transition zone, and exactly 0 beyond d2. Multiplying the base
        spatial kernel by this membership yields the fuzzy geographically weighted
        ``FGW = U(d) * W(d)`` of Li et al. (2025).

        Returns 1.0 (the neutral element) when fuzzy weighting is disabled, so that the same
        computation path serves both cases.
        """
        d2 = self.fuzzy_outer_bandwidth
        if d2 is None:
            return 1.0
        d1 = float(bandwidth)
        if distance <= d1:
            return 1.0
        if d2 <= d1 or distance >= d2:
            return 0.0
        return 1.0 - (distance - d1) / (d2 - d1)

    def _spatial_pair_weight(self, distance: float, bandwidth: float) -> float:
        """Fused spatial weight ``w_s * w_f`` used by the reference implementation."""
        w = self.spatial_weight(distance, bandwidth)
        if w <= 0.0 or self.fuzzy_outer_bandwidth is None:
            return w
        return w * self.fuzzy_weight(distance, bandwidth)

    def temporal_weight(self, time_diff: float, n_time_periods: int = 1) -> float:
        """
        Compute the temporal weight (semantics identical to ``_temporal_weight_kernel``).

        - none               : 1
        - inverse_dt         : 1/(1+|Δt|), decays with the pairwise time difference
        - exponential        : exp(-|Δt|/τ), τ = temporal_bandwidth
        - inverse_n          : 1/n_periods (period-level; a constant factor for ratios that cancels out)
        - inverse_n_squared  : 1/n_periods² (same as above)
        """
        tw = self.temporal_weight_type
        if tw == 'none':
            return 1.0
        if tw == 'inverse_dt':
            return 1.0 / (1.0 + abs(time_diff))
        if tw == 'exponential':
            tau = self.temporal_bandwidth if self.temporal_bandwidth > 0 else 1.0
            return float(np.exp(-abs(time_diff) / tau))
        if tw == 'inverse_n':
            return 1.0 / n_time_periods if n_time_periods > 1 else 1.0
        if tw == 'inverse_n_squared':
            return 1.0 / (n_time_periods ** 2) if n_time_periods > 1 else 1.0
        return 1.0

    def _cutoff_dist(self, bandwidth: float) -> float:
        """
        Pairwise truncation radius (metres), consistent with the configured kernel.

        The Gaussian and inverse-distance kernels have infinite support; to avoid an
        O(N²) all-pairs computation, the implementation truncates at ``c*bandwidth``.
        The default is ``c = 3.0``, at which the Gaussian kernel weight falls to
        exp(-4.5) ≈ 0.011 and the truncation error is negligible; the previously used
        ``c = 1.5`` kept a weight of exp(-1.125) ≈ 0.325 at the boundary, which
        truncated too aggressively and caused inconsistency between code paths.

        The box and Epanechnikov kernels are **exactly zero beyond the bandwidth**, so
        for them the truncation radius is simply ``bandwidth``: the truncation is exact
        and ``spatial_cutoff_factor`` has no effect (flagged as an inert parameter by
        :func:`asw_stclq.diagnostics.check_inert_parameters`). This also shrinks the
        search radius, which makes those kernels cheaper than the Gaussian one.

        When fuzzy weighting is enabled the kernel has **bounded support by construction**:
        the membership U(d) is exactly 0 for ``d > d2``, so the truncation radius is simply
        ``d2`` and no approximation is involved.
        """
        if self.fuzzy_outer_bandwidth is not None:
            return float(self.fuzzy_outer_bandwidth)
        if self.spatial_kernel in _BOUNDED_SUPPORT_KERNELS:
            return float(bandwidth)
        return float(bandwidth) * float(self.spatial_cutoff_factor)

    def _spatial_kernel_code(self) -> int:
        """Map spatial_kernel to the integer code used by the Numba kernels."""
        try:
            return _SPATIAL_KERNEL_CODES[self.spatial_kernel]
        except KeyError:                                # pragma: no cover - guarded in __init__
            raise ValueError(
                f"spatial_kernel must be one of {sorted(_SPATIAL_KERNEL_CODES)}, "
                f"got {self.spatial_kernel!r}"
            ) from None

    def _fuzzy_d2_numba(self) -> float:
        """Outer fuzzy bandwidth for the Numba kernels; 0.0 is the sentinel meaning 'disabled'."""
        return 0.0 if self.fuzzy_outer_bandwidth is None else float(self.fuzzy_outer_bandwidth)

    def _build_fast_engine(self, coords: np.ndarray, attributes: np.ndarray,
                           bandwidth: float):
        """Build the sparse accelerated engine for one (coords, attributes, bandwidth) triple.

        This is what makes the performance reported in the paper reachable through the public
        API: :meth:`monte_carlo_test_global` used to re-traverse every point pair for every
        permutation, even though the engine that avoids it shipped in the same package.

        The engine is built once per permutation test and deliberately **not cached on the
        model**, so a later call can never silently reuse a stale neighbourhood structure.
        Attribute weighting is switched off by handing the engine a zero-column attribute
        matrix, which makes it degenerate to the purely spatial case - the same convention as
        ``use_attribute_weights=False``.
        """
        from .fast import FastCLQv2

        if self.use_attribute_weights and attributes.ndim == 2 and attributes.shape[1] > 0:
            attr_types, attr_bws, attr_ords = _build_attr_parameter_arrays(
                self.attribute_specs, attributes.shape[1])
            attrs = np.ascontiguousarray(attributes, dtype=np.float64)
        else:
            attr_types = np.zeros(0, dtype=np.int64)
            attr_bws = np.zeros(0, dtype=np.float64)
            attr_ords = np.zeros(0, dtype=np.float64)
            attrs = np.zeros((coords.shape[0], 0), dtype=np.float64)

        return FastCLQv2(
            coords, attrs, attr_types, attr_bws, attr_ords, float(bandwidth),
            cutoff_factor=float(self.spatial_cutoff_factor),
            verbose=False,
            fuzzy_outer_bandwidth=self.fuzzy_outer_bandwidth,
            spatial_kernel=self.spatial_kernel,
            n_jobs=int(self.n_jobs),
        )

    def _temporal_type_code(self) -> int:
        """Map temporal_weight_type to the integer code used by the Numba kernels."""
        return {
            'none': 0,
            'inverse_dt': 1,
            'exponential': 2,
            'inverse_n': 3,
            'inverse_n_squared': 4,
        }.get(self.temporal_weight_type, 1)
    
    def attribute_weight(self, z_i: np.ndarray, z_j: np.ndarray) -> float:
        """Compute the attribute weight"""
        return self.attribute_kernel.compute_weight(z_i, z_j)
    
    # =========================================================================
    # Single-Period Global ASW-STCLQ
    # =========================================================================
    
    def _run_diagnostics(self,
                         coords: np.ndarray,
                         types: np.ndarray,
                         attributes: np.ndarray,
                         bandwidth: float) -> List[Any]:
        """
        Run diagnostics at the analysis entry point; warn via warnings.warn when problems exist.

        With ``diagnostics=False`` an empty list is returned directly (silent mode).
        Results are also stored in ``self.last_diagnostics_`` for programmatic access.
        """
        if not self.diagnostics:
            self.last_diagnostics_ = []
            return []

        from .diagnostics import run_diagnostics, format_report

        results = run_diagnostics(
            coords=coords,
            types=types,
            attributes=attributes,
            attribute_specs=self.attribute_specs,
            bandwidth=bandwidth,
            use_attribute_weights=self.use_attribute_weights,
            temporal_weight_type=self.temporal_weight_type,
            spatial_cutoff_factor=self.spatial_cutoff_factor,
            spatial_kernel=self.spatial_kernel,
            fuzzy_outer_bandwidth=self.fuzzy_outer_bandwidth,
            rho_max=self.rho_max,
        )
        self.last_diagnostics_ = results

        if any(r.is_problem for r in results):
            warnings.warn(format_report(results), UserWarning, stacklevel=3)

        return results

    def single_period_global_asw_stclq(self,
                                   coords: np.ndarray,
                                   types: np.ndarray,
                                   attributes: np.ndarray,
                                   bandwidth: float) -> Dict[str, Any]:
        """
        Single-period global multivariate co-location quotient
        
        Parameters:
        -------------------
        coords : np.ndarray (n, 2)
            Coordinates [lon, lat]
        types : np.ndarray (n,)
            Type labels (1-indexed)
        attributes : np.ndarray (n, n_attrs)
            Attribute matrix
        bandwidth : float
            Spatial bandwidth (metres)
            
        Returns:
        ----------------
        dict with keys: 'mc_gclq', 'type_names', 'n_points'
        """
        n = len(coords)
        self._run_diagnostics(coords, types, attributes, bandwidth)
        unique_types = np.unique(types)
        n_types = len(unique_types)
        
        if self.verbose:
            print("\n" + "="*70)
            print("Single-Period Global ASW-STCLQ")
            print("="*70)
            print(f"Points: {n}, Types: {n_types}")
            print(f"Spatial bandwidth: {bandwidth/1000:.2f} km")
            print(f"Use attribute weights: {self.use_attribute_weights}")
        
        # build the attribute parameter arrays (used by the type-dispatched kernels)
        attr_types, attr_bws, attr_ords = _build_attr_parameter_arrays(
            self.attribute_specs, attributes.shape[1]
        )
        
        # use Numba acceleration
        if NUMBA_AVAILABLE:
            block_ptrs, n_blocks = _block_partition(len(coords))
            mc_gclq = self._numba_global_asw_stclq(
                coords, types, attributes, bandwidth, self._cutoff_dist(bandwidth),
                self._fuzzy_d2_numba(), self._spatial_kernel_code(), self.eps, n_types,
                self.use_attribute_weights, attr_types, attr_bws, attr_ords,
                block_ptrs, n_blocks
            )
        else:
            mc_gclq = self._python_global_asw_stclq(coords, types, attributes, bandwidth, n_types)
        
        return {
            'mc_gclq': mc_gclq,
            'type_names': [f"Type_{i}" for i in unique_types],
            'n_points': n,
            'n_types': n_types,
            'bandwidth': bandwidth
        }
    
    @staticmethod
    @jit(nopython=True, parallel=True, fastmath=True, cache=True)
    def _numba_global_asw_stclq(coords: np.ndarray, 
                           types: np.ndarray,
                           attributes: np.ndarray,
                           bandwidth: float,
                           cutoff_dist: float,
                           fuzzy_d2: float,
                           kernel_code: int,
                           eps: float,
                           n_types: int,
                           use_attribute_weights: bool,
                           attr_types: np.ndarray,
                           attr_bandwidths: np.ndarray,
                           ordinal_ranges: np.ndarray,
                           block_ptrs: np.ndarray,
                           n_blocks: int) -> np.ndarray:
        """
        Numba-accelerated global ASW-STCLQ computation

        Attribute weights dispatch the kernel function by attribute type via
        ``_attribute_weight_kernel``, and continuous attributes use their own
        bandwidth (fixing the earlier issue of "a uniform exp(-0.5·Δz²) that
        ignored type and bandwidth").
        """
        n = len(coords)
        
        # compute the type proportions
        type_counts = np.zeros(n_types)
        for i in range(n):
            t = int(types[i]) - 1
            type_counts[t] += 1
        p_global = _finite_sample_share_nb(type_counts, n)
        
        # convert the bandwidth to degrees (longitude and latitude handled separately)
        avg_lat = 0.0
        for i in range(n):
            avg_lat += coords[i, 1]
        avg_lat /= n
        
        # longitude direction: 1 degree ≈ 111 km * cos(lat)
        scale_lon = 111000.0 * np.cos(np.radians(avg_lat))
        # latitude direction: 1 degree ≈ 111 km
        scale_lat = 111000.0
        
        # Main loop: parallelised over "point blocks". Each block uses a
        # thread-private accumulator (part/pden) and writes to partial[blk]
        # afterwards (block indices are all distinct), with a serial reduction
        # at the end. This makes full use of multiple cores while avoiding
        # concurrent writes to shared arrays.
        # (The original implementation accumulated directly into the shared
        #  pnw/pn_denominator with prange, causing a data race,
        #  non-reproducible results, and breaking the identity Σ_b CLQ_ab·p_b = 1.)
        partial = np.zeros((n_blocks, n_types, n_types))
        partial_den = np.zeros((n_blocks, n_types))
        
        for blk in prange(n_blocks):
            part = np.zeros((n_types, n_types))
            pden = np.zeros(n_types)
            
            for ii in range(int(block_ptrs[blk]), int(block_ptrs[blk + 1])):
                i = ii
                source_type = int(types[i]) - 1
                z_i = attributes[i]
                
                for j in range(n):
                    if i == j:
                        continue
                    
                    # spatial distance (longitude and latitude converted separately)
                    dx_deg = coords[i, 0] - coords[j, 0]
                    dy_deg = coords[i, 1] - coords[j, 1]
                    dx_m = dx_deg * scale_lon
                    dy_m = dy_deg * scale_lat
                    dist = np.sqrt(dx_m * dx_m + dy_m * dy_m)
                    
                    if dist > cutoff_dist:
                        continue
                    
                    # spatial weight (Gaussian kernel)
                    w_s = _spatial_weight_nb(dist, bandwidth, kernel_code, eps) * _fuzzy_weight_nb(dist, bandwidth, fuzzy_d2)
                    
                    if w_s > 1e-10:
                        if use_attribute_weights:
                            w_a = _attribute_weight_kernel(
                                z_i, attributes[j], attr_types,
                                attr_bandwidths, ordinal_ranges
                            )
                            total_weight = w_s * w_a
                        else:
                            total_weight = w_s
                        
                        target_type = int(types[j]) - 1
                        part[source_type, target_type] += total_weight
                        pden[source_type] += total_weight
            
            partial[blk] = part
            partial_den[blk] = pden
        
        pnw = partial.sum(axis=0)
        pn_denominator = partial_den.sum(axis=0)
        
        # compute the ASW-STCLQ matrix
        mc_gclq = np.zeros((n_types, n_types))
        for a2 in range(n_types):
            for b in range(n_types):
                if pn_denominator[a2] > 1e-10 and p_global[a2, b] > 1e-10:
                    mc_gclq[a2, b] = pnw[a2, b] / pn_denominator[a2] / p_global[a2, b]
        
        return mc_gclq
    
    def _python_global_asw_stclq(self, 
                            coords: np.ndarray,
                            types: np.ndarray,
                            attributes: np.ndarray,
                            bandwidth: float,
                            n_types: int) -> np.ndarray:
        """Python version of the global ASW-STCLQ computation"""
        n = len(coords)
        pnw = np.zeros((n_types, n_types))
        pn_denominator = np.zeros(n_types)
        
        type_counts = np.bincount(types.astype(int))[1:n_types+1]
        p_global = _finite_sample_share(type_counts, n)
        
        # compute the mean latitude; compute scale factors for longitude and latitude separately
        avg_lat = np.mean(coords[:, 1])
        scale_lon = 111000.0 * np.cos(np.radians(avg_lat))
        scale_lat = 111000.0
        avg_scale = (scale_lon + scale_lat) / 2.0
        
        # build the spatial index
        tree = cKDTree(coords)
        cutoff_dist = self._cutoff_dist(bandwidth)
        # conservative search radius: convert using the smaller scale to ensure all candidate points within cutoff_dist are covered
        bw_deg = cutoff_dist / min(scale_lon, scale_lat)
        
        for i in range(n):
            source_type = int(types[i]) - 1
            z_i = attributes[i]
            
            neighbors = tree.query_ball_point(coords[i], bw_deg)
            
            for j in neighbors:
                if i == j:
                    continue
                
                # spatial distance (computed correctly: longitude and latitude converted separately)
                dx_deg = coords[i, 0] - coords[j, 0]
                dy_deg = coords[i, 1] - coords[j, 1]
                dx_m = dx_deg * scale_lon
                dy_m = dy_deg * scale_lat
                dist = np.sqrt(dx_m * dx_m + dy_m * dy_m)
                
                if dist > cutoff_dist:
                    continue
                
                # spatial weight
                w_s = self._spatial_pair_weight(dist, bandwidth)
                
                if w_s > self.eps:
                    if self.use_attribute_weights:
                        # attribute weight
                        w_a = self.attribute_weight(z_i, attributes[j])
                        total_weight = w_s * w_a
                    else:
                        # no attribute weight, equivalent to GTWCLQ
                        total_weight = w_s
                    
                    target_type = int(types[j]) - 1
                    pnw[source_type, target_type] += total_weight
                    pn_denominator[source_type] += total_weight
        
        # compute the ASW-STCLQ matrix
        mc_gclq = np.zeros((n_types, n_types))
        for a in range(n_types):
            for b in range(n_types):
                if pn_denominator[a] > self.eps and p_global[a, b] > self.eps:
                    mc_gclq[a, b] = pnw[a, b] / pn_denominator[a] / p_global[a, b]
        
        return mc_gclq
    
    # =========================================================================
    # Single-Period Local ASW-STCLQ
    # =========================================================================
    
    def single_period_local_asw_stclq(self,
                                 coords: np.ndarray,
                                 types: np.ndarray,
                                 attributes: np.ndarray,
                                 bandwidth: float) -> Dict[str, Any]:
        """
        Single-period local multivariate co-location quotient
        
        Parameters:
        -------------------
        coords : np.ndarray (n, 2)
        types : np.ndarray (n,)
        attributes : np.ndarray (n, n_attrs)
        bandwidth : float
            
        Returns:
        ----------------
        dict with keys: 'mc_lclq', 'coords', 'types', 'attributes'
        """
        n = len(coords)
        self._run_diagnostics(coords, types, attributes, bandwidth)
        unique_types = np.unique(types)
        n_types = len(unique_types)
        
        if self.verbose:
            print("\n" + "="*70)
            print("Single-Period Local ASW-STCLQ")
            print("="*70)
            print(f"Points: {n}, Types: {n_types}")
            print(f"Spatial bandwidth: {bandwidth/1000:.2f} km")
        
        attr_types, attr_bws, attr_ords = _build_attr_parameter_arrays(
            self.attribute_specs, attributes.shape[1]
        )
        
        if NUMBA_AVAILABLE:
            mc_lclq = self._numba_local_asw_stclq(
                coords, types, attributes, bandwidth, self._cutoff_dist(bandwidth),
                self._fuzzy_d2_numba(), self._spatial_kernel_code(), self.eps, n_types,
                self.use_attribute_weights, attr_types, attr_bws, attr_ords
            )
        else:
            mc_lclq = self._python_local_asw_stclq(coords, types, attributes, bandwidth, n_types)
        
        return {
            'mc_lclq': mc_lclq,
            'coords': coords,
            'types': types,
            'attributes': attributes,
            'bandwidth': bandwidth
        }
    
    @staticmethod
    @jit(nopython=True, parallel=True, fastmath=True, cache=True)
    def _numba_local_asw_stclq(coords: np.ndarray,
                          types: np.ndarray,
                          attributes: np.ndarray,
                          bandwidth: float,
                          cutoff_dist: float,
                          fuzzy_d2: float,
                          kernel_code: int,
                          eps: float,
                          n_types: int,
                          use_attribute_weights: bool,
                          attr_types: np.ndarray,
                          attr_bandwidths: np.ndarray,
                          ordinal_ranges: np.ndarray) -> np.ndarray:
        """
        Numba-accelerated local ASW-STCLQ computation

        The distance metric is consistent with the global path (longitude scaled
        by cos(φ), latitude by 111 km/degree).
        """
        n = len(coords)
        mc_lclq = np.zeros((n, n_types, n_types))
        
        # compute the type proportions
        type_counts = np.zeros(n_types)
        for i in range(n):
            t = int(types[i]) - 1
            type_counts[t] += 1
        p_global = _finite_sample_share_nb(type_counts, n)
        
        # convert the bandwidth (longitude and latitude scaled separately, consistent with the global path)
        avg_lat = 0.0
        for i in range(n):
            avg_lat += coords[i, 1]
        avg_lat /= n
        scale_lon = 111000.0 * np.cos(np.radians(avg_lat))
        scale_lat = 111000.0
        
        for i in prange(n):
            total_weight = 0.0
            type_weights = np.zeros(n_types)
            source_type = int(types[i]) - 1
            z_i = attributes[i]
            
            for j in range(n):
                if i == j:
                    continue
                
                dx_deg = coords[i, 0] - coords[j, 0]
                dy_deg = coords[i, 1] - coords[j, 1]
                dx_m = dx_deg * scale_lon
                dy_m = dy_deg * scale_lat
                dist = np.sqrt(dx_m * dx_m + dy_m * dy_m)
                
                if dist > cutoff_dist:
                    continue
                
                # spatial weight
                w_s = _spatial_weight_nb(dist, bandwidth, kernel_code, eps) * _fuzzy_weight_nb(dist, bandwidth, fuzzy_d2)
                
                if w_s > 1e-10:
                    if use_attribute_weights:
                        w_a = _attribute_weight_kernel(
                            z_i, attributes[j], attr_types,
                            attr_bandwidths, ordinal_ranges
                        )
                        total_w = w_s * w_a
                    else:
                        total_w = w_s
                    
                    target_type = int(types[j]) - 1
                    type_weights[target_type] += total_w
                    total_weight += total_w
            
            # compute the local ASW-STCLQ
            if total_weight > 1e-10:
                for t in range(n_types):
                    local_prob = type_weights[t] / total_weight
                    if p_global[source_type, t] > 1e-10:
                        mc_lclq[i, source_type, t] = local_prob / p_global[source_type, t]
        
        return mc_lclq
    
    def _python_local_asw_stclq(self,
                           coords: np.ndarray,
                           types: np.ndarray,
                           attributes: np.ndarray,
                           bandwidth: float,
                           n_types: int) -> np.ndarray:
        """Python version of the local ASW-STCLQ computation"""
        n = len(coords)
        mc_lclq = np.zeros((n, n_types, n_types))
        
        type_counts = np.bincount(types.astype(int))[1:n_types+1]
        p_global = _finite_sample_share(type_counts, n)
        
        tree = cKDTree(coords)
        avg_lat = np.mean(coords[:, 1])
        scale_lon = 111000.0 * np.cos(np.radians(avg_lat))
        scale_lat = 111000.0
        # conservative search radius: convert using the smaller scale to ensure all candidate points within 1.5*b metres are covered
        cutoff_dist = self._cutoff_dist(bandwidth)
        bw_deg = cutoff_dist / min(scale_lon, scale_lat)
        
        for i in range(n):
            source_type = int(types[i]) - 1
            z_i = attributes[i]
            
            total_weight = 0.0
            type_weights = np.zeros(n_types)
            
            neighbors = tree.query_ball_point(coords[i], bw_deg)
            
            for j in neighbors:
                if i == j:
                    continue
                
                dx_deg = coords[i, 0] - coords[j, 0]
                dy_deg = coords[i, 1] - coords[j, 1]
                dx_m = dx_deg * scale_lon
                dy_m = dy_deg * scale_lat
                dist = np.sqrt(dx_m * dx_m + dy_m * dy_m)
                
                if dist > cutoff_dist:
                    continue
                
                w_s = self._spatial_pair_weight(dist, bandwidth)
                
                if w_s > self.eps:
                    if self.use_attribute_weights:
                        w_a = self.attribute_weight(z_i, attributes[j])
                        total_w = w_s * w_a
                    else:
                        total_w = w_s
                    
                    target_type = int(types[j]) - 1
                    type_weights[target_type] += total_w
                    total_weight += total_w
            
            if total_weight > self.eps:
                for t in range(n_types):
                    local_prob = type_weights[t] / total_weight
                    if p_global[source_type, t] > self.eps:
                        mc_lclq[i, source_type, t] = local_prob / p_global[source_type, t]
        
        return mc_lclq
    
    # =========================================================================
    # Multi-Period Global ASW-STCLQ
    # =========================================================================
    
    def multi_period_global_asw_stclq(self,
                                 coords: np.ndarray,
                                 types: np.ndarray,
                                 attributes: np.ndarray,
                                 time_periods: np.ndarray,
                                 bandwidth: float) -> Dict[str, Any]:
        """
        Multi-period global multivariate co-location quotient
        
        Parameters:
        -------------------
        coords : np.ndarray (n, 2)
        types : np.ndarray (n,)
        attributes : np.ndarray (n, n_attrs)
        time_periods : np.ndarray (n,)
            Time period labels
        bandwidth : float
            
        Returns:
        ----------------
        dict with ASW-STCLQ results
        """
        n = len(coords)
        self._run_diagnostics(coords, types, attributes, bandwidth)
        unique_types = np.unique(types)
        n_types = len(unique_types)
        unique_periods = np.unique(time_periods)
        n_periods = len(unique_periods)
        
        if self.verbose:
            print("\n" + "="*70)
            print("Multi-Period Global ASW-STCLQ")
            print("="*70)
            print(f"Points: {n}, Types: {n_types}, Periods: {n_periods}")
            print(f"Spatial bandwidth: {bandwidth/1000:.2f} km")
            print(f"Temporal weight type: {self.temporal_weight_type}")
        
        attr_types, attr_bws, attr_ords = _build_attr_parameter_arrays(
            self.attribute_specs, attributes.shape[1]
        )
        tw_code = self._temporal_type_code()
        tau = self.temporal_bandwidth
        
        if NUMBA_AVAILABLE:
            block_ptrs, n_blocks = _block_partition(len(coords))
            mc_gclq = self._numba_multiperiod_global_asw_stclq(
                coords, types, attributes, time_periods, bandwidth,
                self._cutoff_dist(bandwidth), self._fuzzy_d2_numba(),
                self._spatial_kernel_code(), self.eps, n_types, n_periods,
                self.use_attribute_weights, tw_code, tau, attr_types, attr_bws, attr_ords,
                block_ptrs, n_blocks
            )
        else:
            mc_gclq = self._python_multiperiod_global_asw_stclq(
                coords, types, attributes, time_periods, bandwidth, n_types, n_periods
            )
        
        return {
            'mc_gclq': mc_gclq,
            'type_names': [f"Type_{i}" for i in unique_types],
            'period_names': [f"Period_{i}" for i in unique_periods],
            'n_points': n,
            'n_types': n_types,
            'n_periods': n_periods,
            'bandwidth': bandwidth
        }
    
    @staticmethod
    @jit(nopython=True, parallel=True, fastmath=True, cache=True)
    def _numba_multiperiod_global_asw_stclq(coords: np.ndarray,
                                        types: np.ndarray,
                                        attributes: np.ndarray,
                                        time_periods: np.ndarray,
                                        bandwidth: float,
                                        cutoff_dist: float,
                                        fuzzy_d2: float,
                                        kernel_code: int,
                                        eps: float,
                                        n_types: int,
                                        n_periods: int,
                                        use_attribute_weights: bool,
                                        tw_type: int,
                                        tau: float,
                                        attr_types: np.ndarray,
                                        attr_bandwidths: np.ndarray,
                                        ordinal_ranges: np.ndarray,
                                        block_ptrs: np.ndarray,
                                        n_blocks: int) -> np.ndarray:
        """Numba-accelerated multi-period global ASW-STCLQ (distance metric, temporal kernel and attribute kernel all unified)"""
        n = len(coords)
        pnw = np.zeros((n_types, n_types))
        pn_denominator = np.zeros(n_types)
        
        type_counts = np.zeros(n_types)
        for i in range(n):
            t = int(types[i]) - 1
            type_counts[t] += 1
        p_global = _finite_sample_share_nb(type_counts, n)
        
        avg_lat = 0.0
        for i in range(n):
            avg_lat += coords[i, 1]
        avg_lat /= n
        scale_lon = 111000.0 * np.cos(np.radians(avg_lat))
        scale_lat = 111000.0
        
        # main loop: parallelised over "point blocks"; each block uses a private accumulator followed by a reduction (same as single-period global)
        partial = np.zeros((n_blocks, n_types, n_types))
        partial_den = np.zeros((n_blocks, n_types))
        
        for blk in prange(n_blocks):
            part = np.zeros((n_types, n_types))
            pden = np.zeros(n_types)
            
            for ii in range(int(block_ptrs[blk]), int(block_ptrs[blk + 1])):
                i = ii
                source_type = int(types[i]) - 1
                period_i = int(time_periods[i])
                z_i = attributes[i]
                
                for j in range(n):
                    if i == j:
                        continue
                    
                    dx_deg = coords[i, 0] - coords[j, 0]
                    dy_deg = coords[i, 1] - coords[j, 1]
                    dx_m = dx_deg * scale_lon
                    dy_m = dy_deg * scale_lat
                    dist = np.sqrt(dx_m * dx_m + dy_m * dy_m)
                    
                    if dist > cutoff_dist:
                        continue
                    
                    # spatial weight
                    w_s = _spatial_weight_nb(dist, bandwidth, kernel_code, eps) * _fuzzy_weight_nb(dist, bandwidth, fuzzy_d2)
                    
                    if w_s > 1e-10:
                        # temporal weight (unified kernel)
                        period_j = int(time_periods[j])
                        w_t = _temporal_weight_kernel(
                            tw_type, abs(float(period_i - period_j)), n_periods, tau
                        )
                        
                        if use_attribute_weights:
                            w_a = _attribute_weight_kernel(
                                z_i, attributes[j], attr_types,
                                attr_bandwidths, ordinal_ranges
                            )
                            total_weight = w_s * w_t * w_a
                        else:
                            total_weight = w_s * w_t
                        
                        target_type = int(types[j]) - 1
                        part[source_type, target_type] += total_weight
                        pden[source_type] += total_weight
            
            partial[blk] = part
            partial_den[blk] = pden
        
        pnw = partial.sum(axis=0)
        pn_denominator = partial_den.sum(axis=0)
        
        mc_gclq = np.zeros((n_types, n_types))
        for a2 in range(n_types):
            for b in range(n_types):
                if pn_denominator[a2] > 1e-10 and p_global[a2, b] > 1e-10:
                    mc_gclq[a2, b] = pnw[a2, b] / pn_denominator[a2] / p_global[a2, b]
        
        return mc_gclq
    
    def _python_multiperiod_global_asw_stclq(self,
                                        coords: np.ndarray,
                                        types: np.ndarray,
                                        attributes: np.ndarray,
                                        time_periods: np.ndarray,
                                        bandwidth: float,
                                        n_types: int,
                                        n_periods: int) -> np.ndarray:
        """Python version of the multi-period global ASW-STCLQ"""
        n = len(coords)
        pnw = np.zeros((n_types, n_types))
        pn_denominator = np.zeros(n_types)
        
        type_counts = np.bincount(types.astype(int))[1:n_types+1]
        p_global = _finite_sample_share(type_counts, n)
        
        tree = cKDTree(coords)
        avg_lat = np.mean(coords[:, 1])
        scale_lon = 111000.0 * np.cos(np.radians(avg_lat))
        scale_lat = 111000.0
        cutoff_dist = self._cutoff_dist(bandwidth)
        bw_deg = cutoff_dist / min(scale_lon, scale_lat)
        
        for i in range(n):
            source_type = int(types[i]) - 1
            period_i = time_periods[i]
            z_i = attributes[i]
            
            neighbors = tree.query_ball_point(coords[i], bw_deg)
            
            for j in neighbors:
                if i == j:
                    continue
                
                dx_deg = coords[i, 0] - coords[j, 0]
                dy_deg = coords[i, 1] - coords[j, 1]
                dx_m = dx_deg * scale_lon
                dy_m = dy_deg * scale_lat
                dist = np.sqrt(dx_m * dx_m + dy_m * dy_m)
                
                if dist > cutoff_dist:
                    continue
                
                w_s = self._spatial_pair_weight(dist, bandwidth)
                
                if w_s > self.eps:
                    # temporal weight
                    period_j = time_periods[j]
                    w_t = self.temporal_weight(abs(period_i - period_j), n_periods)
                    
                    if self.use_attribute_weights:
                        w_a = self.attribute_weight(z_i, attributes[j])
                        total_weight = w_s * w_t * w_a
                    else:
                        total_weight = w_s * w_t
                    
                    target_type = int(types[j]) - 1
                    pnw[source_type, target_type] += total_weight
                    pn_denominator[source_type] += total_weight
        
        mc_gclq = np.zeros((n_types, n_types))
        for a in range(n_types):
            for b in range(n_types):
                if pn_denominator[a] > self.eps and p_global[a, b] > self.eps:
                    mc_gclq[a, b] = pnw[a, b] / pn_denominator[a] / p_global[a, b]
        
        return mc_gclq
    
    # =========================================================================
    # Multi-Period Local ASW-STCLQ
    # =========================================================================
    
    def multi_period_local_asw_stclq(self,
                                coords: np.ndarray,
                                types: np.ndarray,
                                attributes: np.ndarray,
                                time_periods: np.ndarray,
                                bandwidth: float) -> Dict[str, Any]:
        """
        Multi-period local multivariate co-location quotient
        
        Parameters:
        -------------------
        coords : np.ndarray (n, 2)
        types : np.ndarray (n,)
        attributes : np.ndarray (n, n_attrs)
        time_periods : np.ndarray (n,)
        bandwidth : float
            
        Returns:
        ----------------
        dict with ASW-STCLQ results
        """
        n = len(coords)
        self._run_diagnostics(coords, types, attributes, bandwidth)
        unique_types = np.unique(types)
        n_types = len(unique_types)
        unique_periods = np.unique(time_periods)
        n_periods = len(unique_periods)
        
        if self.verbose:
            print("\n" + "="*70)
            print("Multi-Period Local ASW-STCLQ")
            print("="*70)
            print(f"Points: {n}, Types: {n_types}, Periods: {n_periods}")
            print(f"Spatial bandwidth: {bandwidth/1000:.2f} km")
        
        attr_types, attr_bws, attr_ords = _build_attr_parameter_arrays(
            self.attribute_specs, attributes.shape[1]
        )
        tw_code = self._temporal_type_code()
        tau = self.temporal_bandwidth
        
        if NUMBA_AVAILABLE:
            mc_lclq = self._numba_multiperiod_local_asw_stclq(
                coords, types, attributes, time_periods, bandwidth,
                self._cutoff_dist(bandwidth), self._fuzzy_d2_numba(),
                self._spatial_kernel_code(), self.eps, n_types, n_periods,
                self.use_attribute_weights, tw_code, tau, attr_types, attr_bws, attr_ords
            )
        else:
            mc_lclq = self._python_multiperiod_local_asw_stclq(
                coords, types, attributes, time_periods, bandwidth, n_types, n_periods
            )
        
        return {
            'mc_lclq': mc_lclq,
            'coords': coords,
            'types': types,
            'attributes': attributes,
            'time_periods': time_periods,
            'bandwidth': bandwidth,
            'n_periods': n_periods
        }
    
    @staticmethod
    @jit(nopython=True, parallel=True, fastmath=True, cache=True)
    def _numba_multiperiod_local_asw_stclq(coords: np.ndarray,
                                       types: np.ndarray,
                                       attributes: np.ndarray,
                                       time_periods: np.ndarray,
                                       bandwidth: float,
                                       cutoff_dist: float,
                                       fuzzy_d2: float,
                                       kernel_code: int,
                                       eps: float,
                                       n_types: int,
                                       n_periods: int,
                                       use_attribute_weights: bool,
                                       tw_type: int,
                                       tau: float,
                                       attr_types: np.ndarray,
                                       attr_bandwidths: np.ndarray,
                                       ordinal_ranges: np.ndarray) -> np.ndarray:
        """Numba-accelerated multi-period local ASW-STCLQ (distance metric, temporal kernel and attribute kernel all unified)"""
        n = len(coords)
        mc_lclq = np.zeros((n, n_types, n_types))
        
        type_counts = np.zeros(n_types)
        for i in range(n):
            t = int(types[i]) - 1
            type_counts[t] += 1
        p_global = _finite_sample_share_nb(type_counts, n)
        
        avg_lat = 0.0
        for i in range(n):
            avg_lat += coords[i, 1]
        avg_lat /= n
        scale_lon = 111000.0 * np.cos(np.radians(avg_lat))
        scale_lat = 111000.0
        
        for i in prange(n):
            total_weight = 0.0
            type_weights = np.zeros(n_types)
            source_type = int(types[i]) - 1
            period_i = int(time_periods[i])
            z_i = attributes[i]
            
            for j in range(n):
                if i == j:
                    continue
                
                dx_deg = coords[i, 0] - coords[j, 0]
                dy_deg = coords[i, 1] - coords[j, 1]
                dx_m = dx_deg * scale_lon
                dy_m = dy_deg * scale_lat
                dist = np.sqrt(dx_m * dx_m + dy_m * dy_m)
                
                if dist > cutoff_dist:
                    continue
                
                # spatial weight
                w_s = _spatial_weight_nb(dist, bandwidth, kernel_code, eps) * _fuzzy_weight_nb(dist, bandwidth, fuzzy_d2)
                
                if w_s > 1e-10:
                    # temporal weight (unified kernel)
                    period_j = int(time_periods[j])
                    w_t = _temporal_weight_kernel(
                        tw_type, abs(float(period_i - period_j)), n_periods, tau
                    )
                    
                    if use_attribute_weights:
                        w_a = _attribute_weight_kernel(
                            z_i, attributes[j], attr_types,
                            attr_bandwidths, ordinal_ranges
                        )
                        total_w = w_s * w_t * w_a
                    else:
                        total_w = w_s * w_t
                    
                    target_type = int(types[j]) - 1
                    type_weights[target_type] += total_w
                    total_weight += total_w
            
            if total_weight > 1e-10:
                for t in range(n_types):
                    local_prob = type_weights[t] / total_weight
                    if p_global[source_type, t] > 1e-10:
                        mc_lclq[i, source_type, t] = local_prob / p_global[source_type, t]
        
        return mc_lclq
    
    def _python_multiperiod_local_asw_stclq(self,
                                       coords: np.ndarray,
                                       types: np.ndarray,
                                       attributes: np.ndarray,
                                       time_periods: np.ndarray,
                                       bandwidth: float,
                                       n_types: int,
                                       n_periods: int) -> np.ndarray:
        """Python version of the multi-period local ASW-STCLQ"""
        n = len(coords)
        mc_lclq = np.zeros((n, n_types, n_types))
        
        type_counts = np.bincount(types.astype(int))[1:n_types+1]
        p_global = _finite_sample_share(type_counts, n)
        
        tree = cKDTree(coords)
        avg_lat = np.mean(coords[:, 1])
        scale_lon = 111000.0 * np.cos(np.radians(avg_lat))
        scale_lat = 111000.0
        cutoff_dist = self._cutoff_dist(bandwidth)
        bw_deg = cutoff_dist / min(scale_lon, scale_lat)
        
        for i in range(n):
            source_type = int(types[i]) - 1
            period_i = time_periods[i]
            z_i = attributes[i]
            
            total_weight = 0.0
            type_weights = np.zeros(n_types)
            
            neighbors = tree.query_ball_point(coords[i], bw_deg)
            
            for j in neighbors:
                if i == j:
                    continue
                
                dx_deg = coords[i, 0] - coords[j, 0]
                dy_deg = coords[i, 1] - coords[j, 1]
                dx_m = dx_deg * scale_lon
                dy_m = dy_deg * scale_lat
                dist = np.sqrt(dx_m * dx_m + dy_m * dy_m)
                
                if dist > cutoff_dist:
                    continue
                
                w_s = self._spatial_pair_weight(dist, bandwidth)
                
                if w_s > self.eps:
                    period_j = time_periods[j]
                    w_t = self.temporal_weight(abs(period_i - period_j), n_periods)
                    
                    if self.use_attribute_weights:
                        w_a = self.attribute_weight(z_i, attributes[j])
                        total_w = w_s * w_t * w_a
                    else:
                        total_w = w_s * w_t
                    
                    target_type = int(types[j]) - 1
                    type_weights[target_type] += total_w
                    total_weight += total_w
            
            if total_weight > self.eps:
                for t in range(n_types):
                    local_prob = type_weights[t] / total_weight
                    if p_global[source_type, t] > self.eps:
                        mc_lclq[i, source_type, t] = local_prob / p_global[source_type, t]
        
        return mc_lclq
    
    # =========================================================================
    # Monte Carlo Significance Test
    # =========================================================================
    
    def monte_carlo_test_global(self,
                               coords: np.ndarray,
                               types: np.ndarray,
                               attributes: np.ndarray,
                               bandwidth: float,
                               n_permutations: int = 999,
                               time_periods: np.ndarray = None,
                               alpha: float = 0.05,
                               seed: Optional[int] = None,
                               backend: str = 'auto',
                               n_jobs: Optional[int] = None) -> Dict[str, Any]:
        """
        Monte Carlo significance test for the global ASW-STCLQ

        Parameters:
        -------------------
        coords, types, attributes, bandwidth: as above
        n_permutations : int
            Number of permutations
        time_periods : np.ndarray, optional
            If provided, perform a multi-period test
        seed : int or None, default None
            Seed of the permutation RNG. ``None`` draws from OS entropy, i.e. a genuinely
            non-reproducible run; an integer makes the whole test reproducible. Every
            permutation gets its own independent stream, so the p-values also do not depend on
            ``n_jobs`` or on the order in which the permutations are executed.
        backend : {'auto', 'reference', 'fast'}, default 'auto'
            Which engine computes the permutations. ``'auto'`` uses the sparse accelerated
            engine whenever it is applicable (single period, Numba available) and the O(N^2)
            reference implementation otherwise; the two agree to ``atol = 1e-10`` on the
            observed matrix (see ``tests/test_fast_consistency.py``). ``'reference'`` forces the
            historical path (exact backward compatibility), ``'fast'`` requires the accelerated
            engine and raises if it is not applicable.
        n_jobs : int or None, default None
            Worker processes for the permutation loop (``-1`` = all cores, ``1`` = serial).
            ``None`` falls back to the value this model was constructed with. Only the
            accelerated backend honours it; where ``fork`` is unavailable the loop stays serial.

        Returns:
        ----------------
        dict with p-values and pseudo-confidence intervals
        """
        if backend not in ('auto', 'reference', 'fast'):
            raise ValueError(
                f"backend must be 'auto', 'reference' or 'fast', got {backend!r}")
        coords = np.ascontiguousarray(coords, dtype=np.float64)
        types = np.asarray(types)
        attributes = np.ascontiguousarray(attributes, dtype=np.float64)

        use_fast = (backend != 'reference' and time_periods is None and NUMBA_AVAILABLE)
        if backend == 'fast' and not use_fast:
            raise ValueError(
                "backend='fast' requires a single-period analysis (time_periods=None) and the "
                "Numba-accelerated engine; use backend='reference' otherwise."
            )

        if self.verbose:
            print("\n" + "="*70)
            print("Monte Carlo Significance Test for Global ASW-STCLQ")
            print("="*70)
            print(f"Permutations: {n_permutations}   backend: "
                  f"{'accelerated' if use_fast else 'reference'}   seed: {seed}")

        if use_fast:
            # The sparse engine is built once and reused across all permutations; the observed
            # matrix it returns is identical to single_period_global_asw_stclq's to 1e-10.
            self._run_diagnostics(coords, types, attributes, bandwidth)
            uniq = np.unique(types)
            codes = (np.searchsorted(uniq, types) + 1).astype(np.int64)
            engine = self._build_fast_engine(coords, attributes, bandwidth)
            if self.verbose:
                print(f"  sparse structure: nnz = {engine.nnz:,} "
                      f"({engine.nnz / engine.n:.1f} neighbours/point), "
                      f"n_jobs = {n_jobs if n_jobs is not None else engine.n_jobs}")
            res = engine.test_label_permutation(codes, n_permutations,
                                                seed=seed, n_jobs=n_jobs)
            obs_gclq = res['observed']
            perm_gclq = res['permutations']
            n_types = obs_gclq.shape[0]
        else:
            # compute the observed values
            if time_periods is not None:
                obs_result = self.multi_period_global_asw_stclq(coords, types, attributes, time_periods, bandwidth)
            else:
                obs_result = self.single_period_global_asw_stclq(coords, types, attributes, bandwidth)

            obs_gclq = obs_result['mc_gclq']
            n_types = obs_gclq.shape[0]

            # store the permutation results
            perm_gclq = np.zeros((n_permutations, n_types, n_types))
            rng = np.random.default_rng(seed)

            if self.verbose:
                print("Running permutations...")
            for p in range(n_permutations):
                # randomly shuffle the type labels
                perm_types = rng.permutation(types)

                if time_periods is not None:
                    result = self.multi_period_global_asw_stclq(coords, perm_types, attributes, time_periods, bandwidth)
                else:
                    result = self.single_period_global_asw_stclq(coords, perm_types, attributes, bandwidth)

                perm_gclq[p] = result['mc_gclq']

                if self.verbose and (p + 1) % 100 == 0:
                    print(f"  Completed {p+1}/{n_permutations}")

        # ---- p-value computation ----
        # one-tailed (clustering direction): # {perm >= obs}; one-tailed (repulsion direction): # {perm <= obs}
        # two-tailed results are also kept for backward compatibility with older outputs
        p_attract = np.zeros((n_types, n_types))
        p_repel = np.zeros((n_types, n_types))
        p_two_sided = np.zeros((n_types, n_types))
        for a in range(n_types):
            for b in range(n_types):
                perm_vals = perm_gclq[:, a, b]
                obs_val = obs_gclq[a, b]
                p_attract[a, b] = (np.sum(perm_vals >= obs_val) + 1) / (n_permutations + 1)
                p_repel[a, b] = (np.sum(perm_vals <= obs_val) + 1) / (n_permutations + 1)
                p_two_sided[a, b] = (np.sum(np.abs(perm_vals) >= np.abs(obs_val)) + 1) / (n_permutations + 1)
        
        # ---- multiple-testing correction (K×K tests in total) ----
        n_tests = n_types * n_types
        p_attract_bonf = bonferroni_correction(p_attract, n_tests)
        p_attract_fdr = benjamini_hochberg_fdr(p_attract)
        p_two_sided_fdr = benjamini_hochberg_fdr(p_two_sided)
        
        # pseudo-confidence intervals
        lower = np.percentile(perm_gclq, 2.5, axis=0)
        upper = np.percentile(perm_gclq, 97.5, axis=0)
        
        return {
            'observed_gclq': obs_gclq,
            # backward compatible: p_values / significant use the one-tailed clustering test
            'p_values': p_attract,
            'significant': p_attract < alpha,
            # direction-specific and corrected results
            'p_attract': p_attract,
            'p_repel': p_repel,
            'p_two_sided': p_two_sided,
            'p_attract_bonferroni': p_attract_bonf,
            'p_attract_fdr': p_attract_fdr,
            'p_two_sided_fdr': p_two_sided_fdr,
            'significant_bonferroni': p_attract_bonf < alpha,
            'significant_fdr': p_attract_fdr < alpha,
            'n_tests': n_tests,
            'alpha': alpha,
            'pseudo_ci_lower': lower,
            'pseudo_ci_upper': upper,
            'n_permutations': n_permutations
        }
    
    def monte_carlo_test_local(self,
                              coords: np.ndarray,
                              types: np.ndarray,
                              attributes: np.ndarray,
                              bandwidth: float,
                              n_permutations: int = 99,
                              time_periods: np.ndarray = None,
                              alpha: float = 0.05,
                              seed: Optional[int] = None) -> Dict[str, Any]:
        """
        Monte Carlo significance test for the local ASW-STCLQ

        Note: the local test is computationally heavy; fewer permutations are recommended.
        It always uses the reference path - the sparse accelerated engine implements the
        global statistic only (see :meth:`monte_carlo_test_global`).

        Parameters:
        -------------------
        seed : int or None, default None
            Seed of the permutation RNG; an integer makes the test reproducible.
        """
        coords = np.ascontiguousarray(coords, dtype=np.float64)
        types = np.asarray(types)
        attributes = np.ascontiguousarray(attributes, dtype=np.float64)
        if self.verbose:
            print("\n" + "="*70)
            print("Monte Carlo Significance Test for Local ASW-STCLQ")
            print("="*70)
            print(f"Permutations: {n_permutations}   seed: {seed}")
        
        # compute the observed values
        if time_periods is not None:
            obs_result = self.multi_period_local_asw_stclq(coords, types, attributes, time_periods, bandwidth)
        else:
            obs_result = self.single_period_local_asw_stclq(coords, types, attributes, bandwidth)
        
        obs_lclq = obs_result['mc_lclq']
        n, n_types = obs_lclq.shape[0], obs_lclq.shape[1]
        
        # store the permutation results
        perm_lclq = np.zeros((n_permutations, n, n_types, n_types))
        rng = np.random.default_rng(seed)
        
        if self.verbose:
            print("Running permutations...")
        for p in range(n_permutations):
            perm_types = rng.permutation(types)
            
            if time_periods is not None:
                result = self.multi_period_local_asw_stclq(coords, perm_types, attributes, time_periods, bandwidth)
            else:
                result = self.single_period_local_asw_stclq(coords, perm_types, attributes, bandwidth)
            
            perm_lclq[p] = result['mc_lclq']
            
            if self.verbose and (p + 1) % 10 == 0:
                print(f"  Completed {p+1}/{n_permutations}")
        
        # ---- p-value computation (one-tailed clustering / one-tailed repulsion / two-tailed) ----
        p_attract = np.zeros((n, n_types, n_types))
        p_repel = np.zeros((n, n_types, n_types))
        p_two_sided = np.zeros((n, n_types, n_types))
        for i in range(n):
            for a in range(n_types):
                for b in range(n_types):
                    perm_vals = perm_lclq[:, i, a, b]
                    obs_val = obs_lclq[i, a, b]
                    p_attract[i, a, b] = (np.sum(perm_vals >= obs_val) + 1) / (n_permutations + 1)
                    p_repel[i, a, b] = (np.sum(perm_vals <= obs_val) + 1) / (n_permutations + 1)
                    p_two_sided[i, a, b] = (np.sum(np.abs(perm_vals) >= np.abs(obs_val)) + 1) / (n_permutations + 1)
        
        # ---- multiple-testing correction (N×K×K local tests in total; FDR applied across all tests by default) ----
        n_tests = int(n * n_types * n_types)
        p_attract_bonf = bonferroni_correction(p_attract, n_tests)
        p_attract_fdr = benjamini_hochberg_fdr(p_attract)
        
        return {
            'observed_lclq': obs_lclq,
            # backward compatible: p_values / significant use the one-tailed clustering test (uncorrected)
            'p_values': p_attract,
            'significant': p_attract < alpha,
            # direction-specific and corrected results
            'p_attract': p_attract,
            'p_repel': p_repel,
            'p_two_sided': p_two_sided,
            'p_attract_bonferroni': p_attract_bonf,
            'p_attract_fdr': p_attract_fdr,
            'significant_bonferroni': p_attract_bonf < alpha,
            'significant_fdr': p_attract_fdr < alpha,
            'n_tests': n_tests,
            'alpha': alpha,
            'n_permutations': n_permutations
        }
    
    # =========================================================================
    # Export Methods
    # =========================================================================
    
    def export_results_to_csv(self, 
                             results: Dict[str, Any],
                             output_path: str,
                             analysis_type: str = 'global') -> None:
        """
        Export results to a CSV file

        The flattening is delegated to :mod:`asw_stclq.results`, so the file you get here and the
        frame you build yourself with ``global_to_dataframe`` / ``local_to_dataframe`` are the
        same thing.

        Parameters:
        -------------------
        results : dict
            Analysis results dictionary
        output_path : str
            Output file path
        analysis_type : str
            'global' or 'local'

        Notes:
        -------------------
        A Monte Carlo result carries several p-value arrays; the one written as ``p_attract`` is
        the one-tailed clustering p-value, which is the correct one for a co-location test. Use
        ``asw_stclq.global_to_dataframe(..., extra=...)`` if you need more of them.
        """
        from .results import global_to_dataframe, local_to_dataframe

        if analysis_type == 'global':
            gclq = results.get('mc_gclq', results.get('observed_gclq'))
            if gclq is None:
                raise KeyError(
                    "results has neither 'mc_gclq' nor 'observed_gclq'; a global analysis returns "
                    "one of them.")
            df = global_to_dataframe(
                gclq,
                p_attract=results.get('p_attract', results.get('p_values')),
                p_repel=results.get('p_repel'),
                p_fdr=results.get('p_attract_fdr'),
                extra=({'p_attract_bonferroni': results['p_attract_bonferroni']}
                       if 'p_attract_bonferroni' in results else None),
            )
        elif analysis_type == 'local':
            lclq = results.get('mc_lclq', results.get('observed_lclq'))
            if lclq is None:
                raise KeyError(
                    "results has neither 'mc_lclq' nor 'observed_lclq'; a local analysis returns "
                    "one of them.")
            df = local_to_dataframe(
                lclq, results['coords'], results['types'],
                p_attract=results.get('p_attract', results.get('p_values')),
                p_repel=results.get('p_repel'),
            )
        else:
            raise ValueError(f"analysis_type must be 'global' or 'local', got {analysis_type!r}")

        df.to_csv(output_path, index=False)
        print(f"\nResults exported to: {output_path}")

    def export_results_to_geojson(self,
                                  results: Dict[str, Any],
                                  output_path: str,
                                  analysis_type: str = 'local') -> None:
        """Export point-level results as a GeoJSON ``FeatureCollection``.

        GeoJSON describes *points*, so this applies to the local analysis only - a global result is
        a K x K matrix with no geometry, and an attempt to export one raises a ``ValueError``
        rather than writing an empty or misleading file.

        Each feature is one (point, target type) pair, carrying ``point_id``, ``source_type``,
        ``target_type``, ``lclq`` and, when present, the one-tailed p-values. The geometry is the
        raw ``[lon, lat]`` pair of the input, unchanged - no projection is applied.

        Implemented with the standard library only, so exporting does not require geopandas.
        """
        from .io import save_geojson

        if analysis_type != 'local':
            raise ValueError(
                "GeoJSON describes points, so only the local results can be exported as GeoJSON "
                f"(got analysis_type={analysis_type!r}). The global K x K matrix belongs in CSV."
            )
        lclq = results.get('mc_lclq', results.get('observed_lclq'))
        if lclq is None:
            raise ValueError(
                "Only the local results can be exported as GeoJSON, but this results dictionary "
                "has neither 'mc_lclq' nor 'observed_lclq' - it looks like a global (K x K) "
                "analysis, which has no geometry. Use export_results_to_csv(..., "
                "analysis_type='global') instead."
            )
        lclq = np.asarray(lclq, dtype=float)
        coords = np.asarray(results['coords'], dtype=np.float64)
        types = np.asarray(results['types']).astype(int)
        n, k = coords.shape[0], lclq.shape[2]
        p_attract = results.get('p_attract', results.get('p_values'))
        p_repel = results.get('p_repel')

        props, lon, lat, values = [], [], [], []
        for i in range(n):
            a = int(types[i]) - 1
            for b in range(k):
                row = {'point_id': i + 1, 'source_type': a + 1, 'target_type': b + 1}
                if p_attract is not None:
                    row['p_attract'] = float(p_attract[i, a, b])
                if p_repel is not None:
                    row['p_repel'] = float(p_repel[i, a, b])
                props.append(row)
                values.append(float(lclq[i, a, b]))
                lon.append(float(coords[i, 0]))
                lat.append(float(coords[i, 1]))

        save_geojson(output_path, np.column_stack([lon, lat]),
                     properties=props, values=np.asarray(values), value_name='lclq')
        print(f"\nResults exported to: {output_path}")


    def summary_report(self, results: Dict[str, Any], analysis_type: str = 'global') -> str:
        """
        Generate a summary report
        
        Returns:
        ----------------
        str
            Summary report text
        """
        report = []
        report.append("\n" + "="*70)
        report.append("ASW-STCLQ Analysis Summary Report")
        report.append("="*70)
        
        if analysis_type == 'global':
            gclq = results['mc_gclq']
            n_types = gclq.shape[0]
            
            report.append(f"\nAnalysis Type: Global ASW-STCLQ")
            report.append(f"Number of Types: {n_types}")
            report.append(f"Spatial Bandwidth: {results.get('bandwidth', 'N/A')}")
            
            report.append("\nASW-STCLQ Matrix:")
            for a in range(n_types):
                row_str = "  " + " ".join([f"{gclq[a,b]:8.3f}" for b in range(n_types)])
                report.append(row_str)
            
            # summary statistics
            report.append("\nStatistics:")
            report.append(f"  Mean: {np.mean(gclq):.3f}")
            report.append(f"  Std:  {np.std(gclq):.3f}")
            report.append(f"  Min:  {np.min(gclq):.3f}")
            report.append(f"  Max:  {np.max(gclq):.3f}")
            
            # significant co-location relationships
            if 'p_values' in results:
                report.append("\nSignificant Co-locations (p < 0.05):")
                for a in range(n_types):
                    for b in range(n_types):
                        if results['significant'][a, b]:
                            report.append(f"  Type {a+1} -> Type {b+1}: ASW-STCLQ = {gclq[a,b]:.3f}, p = {results['p_values'][a,b]:.4f}")
        
        elif analysis_type == 'local':
            lclq = results['mc_lclq']
            n = lclq.shape[0]
            n_types = lclq.shape[1]
            
            report.append(f"\nAnalysis Type: Local ASW-STCLQ")
            report.append(f"Number of Points: {n}")
            report.append(f"Number of Types: {n_types}")
            
            # per-type statistics
            report.append("\nPer-Type Statistics:")
            for t in range(n_types):
                type_values = lclq[:, t, :]
                report.append(f"  Type {t+1}: Mean = {np.mean(type_values):.3f}, Std = {np.std(type_values):.3f}")
            
            # hotspot statistics
            if 'p_values' in results:
                n_significant = np.sum(results['significant'])
                report.append(f"\nSignificant Local Co-locations: {n_significant} out of {n * n_types * n_types}")
        
        report.append("\n" + "="*70)
        
        return "\n".join(report)


# =============================================================================
# Utility Functions
# =============================================================================

def create_attribute_specs_from_df(df: pd.DataFrame,
                                   attr_columns: List[str],
                                   attr_types: List[str]) -> List[AttributeSpec]:
    """
    Create a list of attribute specs from a DataFrame
    
    Parameters:
    ---------------
    df : pd.DataFrame
        DataFrame
    attr_columns : List[str]
        Attribute column names
    attr_types : List[str]
        Attribute types ('continuous', 'categorical', 'ordinal', 'binary')
        
    Returns:
    ------------
    List[AttributeSpec]
    """
    specs = []
    for col, atype in zip(attr_columns, attr_types):
        spec = AttributeSpec(
            name=col,
            type=AttributeType(atype),
            categories=df[col].unique().tolist() if atype in ['categorical', 'binary'] else None
        )
        specs.append(spec)
    return specs


def prepare_asw_stclq_data(df: pd.DataFrame,
                      lon_col: str,
                      lat_col: str,
                      type_col: str,
                      attr_cols: List[str],
                      time_col: str = None) -> Tuple[np.ndarray, ...]:
    """
    Prepare data for ASW-STCLQ analysis
    
    Parameters:
    ---------------
    df : pd.DataFrame
        DataFrame
    lon_col, lat_col : str
        Longitude and latitude column names
    type_col : str
        Type column name
    attr_cols : List[str]
        Attribute column names
    time_col : str, optional
        Time column name
        
    Returns:
    ------------
    coords, types, attributes, time_periods (if time_col is not None)
    """
    coords = df[[lon_col, lat_col]].values
    types = df[type_col].values
    
    # convert types to integer labels
    if types.dtype == 'object' or not np.issubdtype(types.dtype, np.integer):
        unique_types = sorted(df[type_col].unique())
        type_map = {t: i+1 for i, t in enumerate(unique_types)}
        types = np.array([type_map[t] for t in types])
    
    attributes = df[attr_cols].values
    
    if time_col is not None:
        time_periods = df[time_col].values
        if time_periods.dtype == 'object':
            unique_periods = sorted(df[time_col].unique())
            period_map = {p: i+1 for i, p in enumerate(unique_periods)}
            time_periods = np.array([period_map[p] for p in time_periods])
        return coords, types, attributes, time_periods
    
    return coords, types, attributes


# =============================================================================
# Example usage
# =============================================================================
# Runnable examples are in the repository's ``examples/`` directory; quick start:
#
#     from asw_stclq import ASW_STCLQ, AttributeSpec, AttributeType
#
#     specs = [
#         AttributeSpec(name='severity',    type=AttributeType.CONTINUOUS, bandwidth=0.17),
#         AttributeSpec(name='time_of_day', type=AttributeType.CATEGORICAL),
#         AttributeSpec(name='area_type',   type=AttributeType.CATEGORICAL),
#     ]
#     model = ASW_STCLQ(attribute_specs=specs, spatial_cutoff_factor=3.0, n_jobs=-1)
#
#     res = model.single_period_global_asw_stclq(coords, types, attributes, bandwidth=500.0)
#     print(model.summary_report(res, 'global'))
#
# Note: this package is a **pure CPU implementation** and provides no GPU backend (see "Scope and limitations" in the README).
