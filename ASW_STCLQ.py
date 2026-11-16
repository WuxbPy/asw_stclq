#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multivariate Co-location Quotient (ASW-STCLQ)
多变量协同区位熵模型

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
# 属性类型编码（与 AttributeType 对应）:
#   0 = continuous  -> Gaussian kernel, exp(-0.5*(dz/b)^2)
#   1 = categorical -> Indicator kernel, 1 if equal else 0
#   2 = ordinal     -> Linear decay kernel, max(0, 1 - |dz|/r)
#   3 = binary      -> Indicator kernel, 1 if equal else 0

@jit(nopython=True, cache=True)
def _attribute_weight_kernel(z_i: np.ndarray, z_j: np.ndarray,
                             attr_types: np.ndarray,
                             bandwidths: np.ndarray,
                             ordinal_ranges: np.ndarray) -> float:
    """
    按属性类型分派的属性相似性权重（Numba 版本）。

    与 ``AttributeKernelCalculator.compute_weight`` 保持完全一致的语义，
    但可在 nopython 模式下被各 JIT 计算路径调用。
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
                # 无带宽时退化为指示核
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
    统一的时间权重内核（与 ``ASW_STCLQ.temporal_weight`` 语义完全一致）。

    tw_type: 0=none, 1=inverse_dt, 2=exponential, 3=inverse_n, 4=inverse_n_squared

    注意：``inverse_n`` / ``inverse_n_squared`` 仅依赖周期总数，属常数因子，
    在比例式的分子分母中会被约去（对结果无影响）；若需刻画时间近邻效应，
    应使用 ``inverse_dt`` 或 ``exponential``。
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
    将 ``AttributeSpec`` 列表转换为 Numba 内核需要的三个数值数组。

    Returns
    -------
    attr_types : np.ndarray (n_attrs,)
        0=continuous, 1=categorical, 2=ordinal, 3=binary
    bandwidths : np.ndarray (n_attrs,)
        连续属性带宽；其余为 1.0（未使用）
    ordinal_ranges : np.ndarray (n_attrs,)
        有序属性取值范围；其余为 1.0（未使用）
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
                # 未显式给出范围时，用带宽字段作为范围
                ordinal_ranges[k] = float(spec.bandwidth) if spec.bandwidth else 1.0

    return attr_types, bandwidths, ordinal_ranges


def _block_partition(n: int, n_blocks: int = None):
    """
    把 n 个点划分为若干块，返回块边界指针（长度 n_blocks+1）与块数。

    用于 Numba ``prange`` 中"按点块并行"：每个块使用线程私有的累加器，
    结束后写入 ``partial[blk]``（各块索引互不相同），最后串行归约。
    这样既避免了对共享数组的并发写（数据竞争），又能充分利用多核。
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
    Benjamini-Hochberg FDR 校正。

    对任意形状的 p 值数组进行展平处理，返回同形状的 q 值（调整后 p 值）。
    """
    p = np.asarray(p_values, dtype=np.float64)
    shape = p.shape
    flat = p.ravel()
    n = flat.size
    if n == 0:
        return p.copy()

    order = np.argsort(flat)
    ranked = flat[order] * n / (np.arange(n) + 1.0)
    # 单调化（从大到小取累计最小值）
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]

    q = np.empty(n, dtype=np.float64)
    q[order] = np.clip(ranked, 0.0, 1.0)
    return q.reshape(shape)


def bonferroni_correction(p_values: np.ndarray, n_tests: int = None) -> np.ndarray:
    """Bonferroni 校正：p_adj = min(p * n_tests, 1)。"""
    p = np.asarray(p_values, dtype=np.float64)
    m = n_tests if n_tests is not None else p.size
    return np.clip(p * m, 0.0, 1.0)


# =============================================================================
# Enums and Data Classes
# =============================================================================

class AttributeType(Enum):
    """属性变量类型"""
    CONTINUOUS = 'continuous'  # 连续变量
    CATEGORICAL = 'categorical'  # 分类变量
    ORDINAL = 'ordinal'  # 有序变量
    BINARY = 'binary'  # 二元变量


class KernelType(Enum):
    """核函数类型"""
    GAUSSIAN = 'gaussian'
    BOX = 'box'
    INVERSE_DISTANCE = 'inverse_distance'
    EPANECHNIKOV = 'epanechnikov'


class TemporalWeightType(Enum):
    """时间权重类型"""
    NONE = 'none'  # 无时间权重
    INVERSE_DT = 'inverse_dt'  # 1/(1+|Δt|)，随点对时间差衰减
    EXPONENTIAL = 'exponential'  # exp(-|Δt|/τ)，τ 由 temporal_bandwidth 指定
    INVERSE_N = 'inverse_n'  # 1/n（周期级归一化，对商值为常数因子，约去后无影响）
    INVERSE_N_SQUARED = 'inverse_n_squared'  # 1/n²（同上）


@dataclass
class AttributeSpec:
    """属性变量规格"""
    name: str
    type: AttributeType
    bandwidth: Optional[float] = None
    categories: Optional[List] = None  # 对于分类变量
    ordinal_range: Optional[float] = None  # 对于有序变量


# =============================================================================
# Attribute Kernel Functions
# =============================================================================

class AttributeKernelCalculator:
    """
    属性核函数计算器
    
    支持多种属性类型的核函数计算
    """
    
    def __init__(self, specs: List[AttributeSpec]):
        """
        Parameters:
        -----------
        specs : List[AttributeSpec]
            属性变量规格列表
        """
        self.specs = specs
        self.n_attributes = len(specs)
        
    def compute_weight(self, z_i: np.ndarray, z_j: np.ndarray) -> float:
        """
        计算两点之间的属性相似性权重
        
        Parameters:
        -----------
        z_i : np.ndarray
            点i的属性向量
        z_j : np.ndarray
            点j的属性向量
            
        Returns:
        --------
        float
            属性相似性权重 [0, 1]
        """
        total_weight = 0.0
        
        for k, spec in enumerate(self.specs):
            if spec.type == AttributeType.CONTINUOUS:
                # 高斯核
                if spec.bandwidth is not None and spec.bandwidth > 0:
                    diff = z_i[k] - z_j[k]
                    weight = np.exp(-0.5 * (diff / spec.bandwidth) ** 2)
                else:
                    weight = 1.0 if np.abs(z_i[k] - z_j[k]) < 1e-10 else 0.0
                    
            elif spec.type == AttributeType.CATEGORICAL:
                # 指示函数 (完全匹配)
                weight = 1.0 if z_i[k] == z_j[k] else 0.0
                
            elif spec.type == AttributeType.ORDINAL:
                # 有序核函数：优先使用 ordinal_range，缺省时回退到 bandwidth
                r_m = spec.ordinal_range
                if r_m is None or r_m <= 0:
                    r_m = spec.bandwidth
                if r_m is not None and r_m > 0:
                    diff = np.abs(z_i[k] - z_j[k])
                    weight = max(0.0, 1.0 - diff / r_m)
                else:
                    weight = 1.0 if z_i[k] == z_j[k] else 0.0
                    
            elif spec.type == AttributeType.BINARY:
                # 二元变量 (指示核：匹配为1，否则为0)
                weight = 1.0 if z_i[k] == z_j[k] else 0.0
            
            else:
                weight = 1.0
            
            total_weight += weight
        
        # 归一化
        return total_weight / self.n_attributes if self.n_attributes > 0 else 1.0
    
    @staticmethod
    @jit(nopython=True, cache=True)
    def _compute_weight_numba(z_i: np.ndarray, z_j: np.ndarray,
                              bandwidths: np.ndarray, types: np.ndarray,
                              ordinal_ranges: np.ndarray) -> float:
        """
        Numba加速的属性权重计算
        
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
    属性带宽选择器
    
    支持多种带宽选择方法：
    - Silverman规则
    - 交叉验证（Cross-Validation, CV）
    - 最大似然估计（Maximum Likelihood, ML）
    - 自动选择最优方法
    """
    
    @staticmethod
    def silverman_rule(data: np.ndarray) -> float:
        """
        Silverman规则选择连续变量带宽
        
        h = 0.9 * min(std, IQR/1.34) * n^(-1/5)
        
        Parameters:
        -----------
        data : np.ndarray
            属性数据
            
        Returns:
        --------
        float
            最优带宽
        """
        n = len(data)
        std = np.std(data)
        q75, q25 = np.percentile(data, [75, 25])
        iqr = q75 - q25
        
        bandwidth = 0.9 * min(std, iqr / 1.34) * (n ** (-1/5))
        return max(bandwidth, 1e-6)  # 确保带宽为正
    
    @staticmethod
    def cross_validation(data: np.ndarray, 
                        min_bw: float = None, 
                        max_bw: float = None,
                        n_candidates: int = 20,
                        optimization: str = 'grid',
                        max_samples: int = 5000) -> float:
        """
        交叉验证选择带宽
        
        最大化留一似然函数（Leave-One-Out Cross-Validation, LOO-CV）
        
        Parameters:
        -----------
        data : np.ndarray
            属性数据
        min_bw : float, optional
            最小带宽
        max_bw : float, optional
            最大带宽
        n_candidates : int
            网格搜索的候选数量
        optimization : str
            'grid' - 网格搜索
            'golden' - 黄金分割搜索
            'brent' - Brent方法
        max_samples : int
            最大采样数，防止内存溢出
            
        Returns:
        --------
        float
            最优带宽
        """
        n = len(data)
        std = np.std(data)
        
        # 大数据集采样以避免内存溢出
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
        
        # 确保带宽范围合理
        min_bw = max(min_bw, 1e-6)
        max_bw = max(max_bw, min_bw * 2)
        
        def loo_likelihood(bw):
            """留一似然函数（负值，最小化）"""
            if bw <= 0:
                return np.inf
            # 计算核密度估计
            distances = cdist(data, data)
            weights = np.exp(-0.5 * (distances / bw) ** 2)
            np.fill_diagonal(weights, 0)  # 排除自身
            
            # 对数似然
            kde = weights.sum(axis=1) / ((n - 1) * bw * np.sqrt(2 * np.pi))
            kde = np.maximum(kde, 1e-10)  # 避免log(0)
            
            return -np.sum(np.log(kde))
        
        if optimization == 'grid':
            # 网格搜索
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
            # 黄金分割搜索
            result = minimize_scalar(
                loo_likelihood,
                bounds=(min_bw, max_bw),
                method='bounded',
                options={'xatol': 1e-4}
            )
            return result.x
        
        elif optimization == 'brent':
            # Brent方法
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
        最大似然估计选择带宽
        
        基于核密度估计的最大似然准则
        
        Parameters:
        -----------
        data : np.ndarray
            属性数据
        min_bw : float, optional
            最小带宽
        max_bw : float, optional
            最大带宽
        method : str
            'optimize' - 使用scipy优化
            'em' - EM算法迭代
        max_samples : int
            最大采样数，防止内存溢出
            
        Returns:
        --------
        float
            最优带宽
        """
        n = len(data)
        std = np.std(data)
        
        # 大数据集采样以避免内存溢出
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
            # 使用scipy.optimize最小化负对数似然
            def neg_log_likelihood(bw):
                """负对数似然函数"""
                if bw <= 0:
                    return np.inf
                
                # 计算核密度估计的对数似然
                data_flat = data.flatten()
                
                # 使用高斯核计算密度
                log_lik = 0.0
                for i in range(n):
                    # 排除自身的密度估计
                    other_data = np.delete(data_flat, i)
                    # 高斯核密度
                    densities = np.exp(-0.5 * ((other_data - data_flat[i]) / bw) ** 2)
                    density = np.sum(densities) / ((n - 1) * bw * np.sqrt(2 * np.pi))
                    density = max(density, 1e-10)
                    log_lik += np.log(density)
                
                return -log_lik
            
            # 优化
            result = minimize_scalar(
                neg_log_likelihood,
                bounds=(min_bw, max_bw),
                method='bounded'
            )
            return result.x
        
        elif method == 'em':
            # EM算法迭代估计
            # 初始化
            bw = (min_bw + max_bw) / 2
            data_flat = data.flatten()
            
            for iteration in range(50):  # 最多50次迭代
                bw_old = bw
                
                # E步：计算权重
                weights = np.zeros((n, n))
                for i in range(n):
                    for j in range(n):
                        if i != j:
                            weights[i, j] = np.exp(-0.5 * ((data_flat[i] - data_flat[j]) / bw) ** 2)
                    weights[i] /= (weights[i].sum() + 1e-10)
                
                # M步：更新带宽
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
                
                # 收敛检查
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
        Scott规则选择带宽
        
        h = n^(-1/(d+4)) * std
        
        对于一维数据：h = n^(-1/5) * std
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
        自适应带宽选择
        
        基于k近邻距离的自适应带宽
        
        Parameters:
        -----------
        data : np.ndarray
            属性数据
        k_neighbors : int
            近邻数量
        max_samples : int
            最大采样数，防止内存溢出
            
        Returns:
        --------
        float
            自适应带宽
        """
        from scipy.spatial.distance import pdist, squareform
        
        n = len(data)
        
        # 大数据集采样以避免内存溢出
        if n > max_samples:
            np.random.seed(42)
            sample_idx = np.random.choice(n, max_samples, replace=False)
            data = data[sample_idx]
            n = max_samples
            print(f"    [Adaptive] Sampling {max_samples} points for bandwidth estimation")
        
        data = data.reshape(-1, 1)
        
        if n <= k_neighbors:
            k_neighbors = max(1, n - 1)
        
        # 计算距离矩阵
        distances = squareform(pdist(data))
        
        # 对每个点找k近邻距离
        k_dist = []
        for i in range(n):
            sorted_dists = np.sort(distances[i])
            k_dist.append(sorted_dists[k_neighbors])
        
        # 使用中位数作为带宽
        bandwidth = np.median(k_dist)
        return max(bandwidth, 1e-6)
    
    @staticmethod
    def select_bandwidth(data: np.ndarray, 
                        attr_type: AttributeType,
                        method: str = 'silverman',
                        return_details: bool = False) -> Union[float, Dict]:
        """
        自动选择带宽
        
        Parameters:
        -----------
        data : np.ndarray
            属性数据
        attr_type : AttributeType
            属性类型
        method : str
            'silverman' - Silverman规则
            'cv' - 交叉验证
            'ml' 或 'maximum_likelihood' - 最大似然
            'scott' - Scott规则
            'adaptive' - 自适应带宽
            'auto' - 自动选择最优方法
            'std' - 标准差
        return_details : bool
            是否返回详细信息
            
        Returns:
        --------
        float or dict
            最优带宽，或包含详细信息的字典
        """
        if attr_type in [AttributeType.CATEGORICAL, AttributeType.BINARY]:
            return 1.0  # 分类变量无需带宽
        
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
            # 自动选择：比较多种方法的稳定性
            bws = {
                'silverman': AttributeBandwidthSelector.silverman_rule(data),
                'cv': AttributeBandwidthSelector.cross_validation(data),
                'ml': AttributeBandwidthSelector.maximum_likelihood(data),
                'scott': AttributeBandwidthSelector.scott_rule(data)
            }
            
            # 选择中位数（最稳健）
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
    Multivariate Co-location Quotient (ASW-STCLQ)
    
    多变量协同区位熵模型 - scikit-learn兼容版本
    
    扩展GTWCLQ，引入属性相似性权重，发现条件时空协同关系
    
    Features:
    ---------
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
                 n_jobs: int = -1,
                 use_attribute_weights: bool = True,
                 chunk_size: int = 10000,
                 max_memory_gb: float = 2.0,
                 verbose: bool = True):
        """
        Parameters:
        -----------
        attribute_specs : List[AttributeSpec]
            属性变量规格列表
        spatial_kernel : str
            空间核函数类型: 'gaussian', 'box', 'inverse_distance', 'epanechnikov'
        temporal_weight_type : str
            时间权重类型: 'none', 'inverse_n', 'inverse_n_squared'
        n_jobs : int
            并行工作数，-1表示使用所有CPU核心
        use_attribute_weights : bool
            是否使用属性权重。设为False时，ASW-STCLQ等同于GTWCLQ（仅空间权重）
        chunk_size : int
            分块计算的大小（点数），用于处理超大规模数据集
        max_memory_gb : float
            最大内存使用量（GB），用于自动调整分块大小
        verbose : bool
            是否打印详细进度信息
        """
        self.attribute_specs = attribute_specs
        self.attribute_kernel = AttributeKernelCalculator(attribute_specs)
        
        self.spatial_kernel = spatial_kernel
        self.temporal_weight_type = temporal_weight_type
        self.temporal_bandwidth = temporal_bandwidth
        self.spatial_cutoff_factor = spatial_cutoff_factor
        self.use_attribute_weights = use_attribute_weights
        self.n_jobs = n_jobs if JOBLIB_AVAILABLE else 1
        self.chunk_size = chunk_size
        self.max_memory_gb = max_memory_gb
        self.verbose = verbose
        
        self.eps = 1e-10
        self.is_fitted_ = False
        self.n_features_in_ = None
        self.feature_names_in_ = None
        
        # State variables for fitted model
        self.bandwidth_ = None
        self.attribute_bandwidths_ = None
        self.type_labels_ = None
        self.n_types_ = None
        self.results_ = {}
        
        # Print initialization status
        if self.verbose:
            print("=" * 70)
            print("ASW-STCLQ (Multivariate Co-location Quotient) - scikit-learn兼容版本")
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
            print("=" * 70)
    
    # =========================================================================
    # scikit-learn API Methods
    # =========================================================================
    
    def fit(self, X, y=None, **fit_params):
        """
        Fit the ASW-STCLQ model to the data.
        
        Parameters:
        -----------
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
        --------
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
        -----------
        X : array-like, optional
            Data to transform. If None, uses the training data.
        analysis_type : str
            Type of analysis: 'global', 'local', 'multi_period_global', 'multi_period_local'
        
        Returns:
        --------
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
        -----------
        X : array-like, optional
            Data to predict. If None, uses the training data.
        threshold : float
            Threshold for co-location (default: 1.0)
        significance_level : float
            Significance level for Monte Carlo test
        
        Returns:
        --------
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
        -----------
        X : array-like
            Training data
        y : array-like, optional
            Not used
        **fit_params : dict
            Additional parameters for fitting
        
        Returns:
        --------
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
        --------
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
                    if any(pattern in col_lower for pattern in ['lon', 'longitude', 'x', '经度', 'lng']):
                        coord_cols.append((col, 0))  # longitude/x
                    elif any(pattern in col_lower for pattern in ['lat', 'latitude', 'y', '纬度']):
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
                if any(pattern in col_lower for pattern in ['type', 'category', 'class', 'label', '类型']):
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
                if any(pattern in col_lower for pattern in ['time', 'year', 'month', 'date', 'period', '时间', '年份']):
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
        优化空间带宽
        
        Parameters:
        -----------
        coords : np.ndarray (n, 2)
            坐标 [lon, lat]
        types : np.ndarray (n,)
            类型标签
        attributes : np.ndarray (n, n_attrs)
            属性矩阵
        method : str
            'auto', 'variogram', 'crossval', 'knn'
        """
        from scipy.spatial.distance import pdist
        
        n = len(coords)
        n_types = len(np.unique(types))
        
        print(f"\nOptimizing spatial bandwidth for {n} points, {n_types} types...")
        
        # 计算平均最近邻距离
        if n > 5000:
            idx = np.random.choice(n, 5000, replace=False)
            sample_coords = coords[idx]
        else:
            sample_coords = coords
        
        # 使用平均最近邻距离作为参考
        tree = cKDTree(sample_coords)
        distances, _ = tree.query(sample_coords, k=2)  # k=2, 第一个是自己
        mean_nnd = np.mean(distances[:, 1])
        
        # 使用数据范围的分数作为参考
        coord_ranges = np.ptp(sample_coords, axis=0)
        mean_range = np.mean(coord_ranges) * 111000  # 转换为米
        
        # 选择带宽
        if method == 'auto':
            if n > 50000:
                bw = mean_nnd * 111000 * 5
            elif n_types > 3:
                bw = mean_range * 0.2
            else:
                bw = mean_nnd * 111000 * 10
        elif method == 'knn':
            bw = mean_nnd * 111000 * 15  # k近邻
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
        优化属性带宽
        
        Parameters:
        -----------
        attributes : np.ndarray (n, n_attrs)
            属性矩阵
        method : str
            带宽选择方法：
            - 'silverman' - Silverman规则（快速，适用于近似正态分布）
            - 'cv' - 交叉验证（数据驱动，计算量较大）
            - 'ml' 或 'maximum_likelihood' - 最大似然估计（最优但计算量最大）
            - 'scott' - Scott规则（与Silverman类似）
            - 'adaptive' - 自适应带宽（基于k近邻）
            - 'auto' - 自动选择最优方法（推荐）
            - 'std' - 标准差（简单但可能不准确）
        return_details : bool
            是否返回详细信息
            
        Returns:
        --------
        List[float] or Dict
            带宽列表，或包含详细信息的字典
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
                
                # 获取带宽和详细信息
                bw_result = AttributeBandwidthSelector.select_bandwidth(
                    data, spec.type, method, return_details=True
                )
                
                bw = bw_result['bandwidth']
                spec.bandwidth = bw  # 更新规格
                bandwidths.append(bw)
                
                # 记录详细信息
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
        """计算空间权重"""
        if self.spatial_kernel == 'gaussian':
            return np.exp(-0.5 * (distance / bandwidth) ** 2)
        elif self.spatial_kernel == 'box':
            return 1.0 if distance <= bandwidth else 0.0
        elif self.spatial_kernel == 'inverse_distance':
            return 1.0 / (distance + self.eps)
        else:
            return np.exp(-0.5 * (distance / bandwidth) ** 2)
    
    def temporal_weight(self, time_diff: float, n_time_periods: int = 1) -> float:
        """
        计算时间权重（与 ``_temporal_weight_kernel`` 语义完全一致）。

        - none               : 1
        - inverse_dt         : 1/(1+|Δt|)，随点对时间差衰减
        - exponential        : exp(-|Δt|/τ)，τ = temporal_bandwidth
        - inverse_n          : 1/n_periods（周期级，对商值为常数因子，约去后无影响）
        - inverse_n_squared  : 1/n_periods²（同上）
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
        高斯核的截断距离（米）。

        高斯核为无限支撑，为避免 O(N²) 的全点对计算，实现中在 ``c*bandwidth``
        处截断。默认 ``c = 3.0``，此时核权重降至 exp(-4.5) ≈ 0.011，截断误差
        可忽略；此前使用的 ``c = 1.5`` 会在边界保留 exp(-1.125) ≈ 0.325 的权重，
        截断过强且会造成路径间不一致。
        """
        return float(bandwidth) * float(self.spatial_cutoff_factor)

    def _temporal_type_code(self) -> int:
        """将 temporal_weight_type 映射为 Numba 内核使用的整数编码。"""
        return {
            'none': 0,
            'inverse_dt': 1,
            'exponential': 2,
            'inverse_n': 3,
            'inverse_n_squared': 4,
        }.get(self.temporal_weight_type, 1)
    
    def attribute_weight(self, z_i: np.ndarray, z_j: np.ndarray) -> float:
        """计算属性权重"""
        return self.attribute_kernel.compute_weight(z_i, z_j)
    
    # =========================================================================
    # Single-Period Global ASW-STCLQ
    # =========================================================================
    
    def single_period_global_asw_stclq(self,
                                   coords: np.ndarray,
                                   types: np.ndarray,
                                   attributes: np.ndarray,
                                   bandwidth: float) -> Dict[str, Any]:
        """
        单期全局多变量协同区位熵
        
        Parameters:
        -----------
        coords : np.ndarray (n, 2)
            坐标 [lon, lat]
        types : np.ndarray (n,)
            类型标签 (1-indexed)
        attributes : np.ndarray (n, n_attrs)
            属性矩阵
        bandwidth : float
            空间带宽 (米)
            
        Returns:
        --------
        dict with keys: 'mc_gclq', 'type_names', 'n_points'
        """
        n = len(coords)
        unique_types = np.unique(types)
        n_types = len(unique_types)
        
        if self.verbose:
            print("\n" + "="*70)
            print("Single-Period Global ASW-STCLQ")
            print("="*70)
            print(f"Points: {n}, Types: {n_types}")
            print(f"Spatial bandwidth: {bandwidth/1000:.2f} km")
            print(f"Use attribute weights: {self.use_attribute_weights}")
        
        # 构建属性参数数组（供按类型分派的核函数使用）
        attr_types, attr_bws, attr_ords = _build_attr_parameter_arrays(
            self.attribute_specs, attributes.shape[1]
        )
        
        # 使用Numba加速
        if NUMBA_AVAILABLE:
            block_ptrs, n_blocks = _block_partition(len(coords))
            mc_gclq = self._numba_global_asw_stclq(
                coords, types, attributes, bandwidth, self._cutoff_dist(bandwidth), n_types,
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
                           n_types: int,
                           use_attribute_weights: bool,
                           attr_types: np.ndarray,
                           attr_bandwidths: np.ndarray,
                           ordinal_ranges: np.ndarray,
                           block_ptrs: np.ndarray,
                           n_blocks: int) -> np.ndarray:
        """
        Numba加速的全局ASW-STCLQ计算

        属性权重通过 ``_attribute_weight_kernel`` 按属性类型分派核函数，
        连续属性使用各自带宽（修正此前"统一 exp(-0.5·Δz²)、忽略类型与带宽"的问题）。
        """
        n = len(coords)
        
        # 计算类型比例
        type_counts = np.zeros(n_types)
        for i in range(n):
            t = int(types[i]) - 1
            type_counts[t] += 1
        p_global = type_counts / n
        
        # 转换带宽到度（分别计算经度和纬度方向）
        avg_lat = 0.0
        for i in range(n):
            avg_lat += coords[i, 1]
        avg_lat /= n
        
        # 经度方向：1度 ≈ 111km * cos(lat)
        scale_lon = 111000.0 * np.cos(np.radians(avg_lat))
        # 纬度方向：1度 ≈ 111km
        scale_lat = 111000.0
        
        # 主循环：按"点块"并行。每个块使用线程私有的累加器（part/pden），
        # 结束后写入 partial[blk]（各块索引互不相同），最后串行归约。
        # 这样既充分利用多核，又避免了对共享数组的并发写。
        # （原实现以 prange 直接累加到共享 pnw/pn_denominator，存在数据竞争，
        #   结果不可复现，且破坏 Σ_b CLQ_ab·p_b = 1 的恒等式。）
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
                    
                    # 空间距离（经纬度分别转换）
                    dx_deg = coords[i, 0] - coords[j, 0]
                    dy_deg = coords[i, 1] - coords[j, 1]
                    dx_m = dx_deg * scale_lon
                    dy_m = dy_deg * scale_lat
                    dist = np.sqrt(dx_m * dx_m + dy_m * dy_m)
                    
                    if dist > cutoff_dist:
                        continue
                    
                    # 空间权重 (高斯核)
                    w_s = np.exp(-0.5 * (dist / bandwidth) ** 2)
                    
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
        
        # 计算ASW-STCLQ矩阵
        mc_gclq = np.zeros((n_types, n_types))
        for a2 in range(n_types):
            for b in range(n_types):
                if pn_denominator[a2] > 1e-10 and p_global[b] > 1e-10:
                    mc_gclq[a2, b] = pnw[a2, b] / pn_denominator[a2] / p_global[b]
        
        return mc_gclq
    
    def _python_global_asw_stclq(self, 
                            coords: np.ndarray,
                            types: np.ndarray,
                            attributes: np.ndarray,
                            bandwidth: float,
                            n_types: int) -> np.ndarray:
        """Python版本的全局ASW-STCLQ计算"""
        n = len(coords)
        pnw = np.zeros((n_types, n_types))
        pn_denominator = np.zeros(n_types)
        
        type_counts = np.bincount(types.astype(int))[1:n_types+1]
        p_global = type_counts / n
        
        # 计算平均纬度，分别计算经纬度方向的缩放因子
        avg_lat = np.mean(coords[:, 1])
        scale_lon = 111000.0 * np.cos(np.radians(avg_lat))
        scale_lat = 111000.0
        avg_scale = (scale_lon + scale_lat) / 2.0
        
        # 构建空间索引
        tree = cKDTree(coords)
        cutoff_dist = self._cutoff_dist(bandwidth)
        # 保守搜索半径：按较小尺度换算，确保覆盖 cutoff_dist 内的候选点
        bw_deg = cutoff_dist / min(scale_lon, scale_lat)
        
        for i in range(n):
            source_type = int(types[i]) - 1
            z_i = attributes[i]
            
            neighbors = tree.query_ball_point(coords[i], bw_deg)
            
            for j in neighbors:
                if i == j:
                    continue
                
                # 空间距离（正确计算：经纬度分别转换）
                dx_deg = coords[i, 0] - coords[j, 0]
                dy_deg = coords[i, 1] - coords[j, 1]
                dx_m = dx_deg * scale_lon
                dy_m = dy_deg * scale_lat
                dist = np.sqrt(dx_m * dx_m + dy_m * dy_m)
                
                if dist > cutoff_dist:
                    continue
                
                # 空间权重
                w_s = self.spatial_weight(dist, bandwidth)
                
                if w_s > self.eps:
                    if self.use_attribute_weights:
                        # 属性权重
                        w_a = self.attribute_weight(z_i, attributes[j])
                        total_weight = w_s * w_a
                    else:
                        # 无属性权重，等同于GTWCLQ
                        total_weight = w_s
                    
                    target_type = int(types[j]) - 1
                    pnw[source_type, target_type] += total_weight
                    pn_denominator[source_type] += total_weight
        
        # 计算ASW-STCLQ矩阵
        mc_gclq = np.zeros((n_types, n_types))
        for a in range(n_types):
            for b in range(n_types):
                if pn_denominator[a] > self.eps and p_global[b] > self.eps:
                    mc_gclq[a, b] = pnw[a, b] / pn_denominator[a] / p_global[b]
        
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
        单期局部分量变量协同区位熵
        
        Parameters:
        -----------
        coords : np.ndarray (n, 2)
        types : np.ndarray (n,)
        attributes : np.ndarray (n, n_attrs)
        bandwidth : float
            
        Returns:
        --------
        dict with keys: 'mc_lclq', 'coords', 'types', 'attributes'
        """
        n = len(coords)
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
                coords, types, attributes, bandwidth, self._cutoff_dist(bandwidth), n_types,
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
                          n_types: int,
                          use_attribute_weights: bool,
                          attr_types: np.ndarray,
                          attr_bandwidths: np.ndarray,
                          ordinal_ranges: np.ndarray) -> np.ndarray:
        """
        Numba加速的局部ASW-STCLQ计算

        距离度量与全局路径保持一致（经度按 cos(φ) 缩放、纬度按 111 km/度）。
        """
        n = len(coords)
        mc_lclq = np.zeros((n, n_types, n_types))
        
        # 计算类型比例
        type_counts = np.zeros(n_types)
        for i in range(n):
            t = int(types[i]) - 1
            type_counts[t] += 1
        p_global = type_counts / n
        
        # 转换带宽（经度、纬度分别缩放，与全局一致）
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
                
                # 空间权重
                w_s = np.exp(-0.5 * (dist / bandwidth) ** 2)
                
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
            
            # 计算局部ASW-STCLQ
            if total_weight > 1e-10:
                for t in range(n_types):
                    local_prob = type_weights[t] / total_weight
                    if p_global[t] > 1e-10:
                        mc_lclq[i, source_type, t] = local_prob / p_global[t]
        
        return mc_lclq
    
    def _python_local_asw_stclq(self,
                           coords: np.ndarray,
                           types: np.ndarray,
                           attributes: np.ndarray,
                           bandwidth: float,
                           n_types: int) -> np.ndarray:
        """Python版本的局部ASW-STCLQ计算"""
        n = len(coords)
        mc_lclq = np.zeros((n, n_types, n_types))
        
        type_counts = np.bincount(types.astype(int))[1:n_types+1]
        p_global = type_counts / n
        
        tree = cKDTree(coords)
        avg_lat = np.mean(coords[:, 1])
        scale_lon = 111000.0 * np.cos(np.radians(avg_lat))
        scale_lat = 111000.0
        # 保守的搜索半径：按较小尺度换算，确保覆盖 1.5*b 米范围内的所有候选点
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
                
                w_s = self.spatial_weight(dist, bandwidth)
                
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
                    if p_global[t] > self.eps:
                        mc_lclq[i, source_type, t] = local_prob / p_global[t]
        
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
        多期全局多变量协同区位熵
        
        Parameters:
        -----------
        coords : np.ndarray (n, 2)
        types : np.ndarray (n,)
        attributes : np.ndarray (n, n_attrs)
        time_periods : np.ndarray (n,)
            时间周期标签
        bandwidth : float
            
        Returns:
        --------
        dict with ASW-STCLQ results
        """
        n = len(coords)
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
                self._cutoff_dist(bandwidth), n_types, n_periods,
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
        """Numba加速的多期全局ASW-STCLQ（距离度量、时间核与属性核均已统一）"""
        n = len(coords)
        pnw = np.zeros((n_types, n_types))
        pn_denominator = np.zeros(n_types)
        
        type_counts = np.zeros(n_types)
        for i in range(n):
            t = int(types[i]) - 1
            type_counts[t] += 1
        p_global = type_counts / n
        
        avg_lat = 0.0
        for i in range(n):
            avg_lat += coords[i, 1]
        avg_lat /= n
        scale_lon = 111000.0 * np.cos(np.radians(avg_lat))
        scale_lat = 111000.0
        
        # 主循环：按"点块"并行，各块使用私有累加器后归约（同单期全局）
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
                    
                    # 空间权重
                    w_s = np.exp(-0.5 * (dist / bandwidth) ** 2)
                    
                    if w_s > 1e-10:
                        # 时间权重（统一内核）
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
                if pn_denominator[a2] > 1e-10 and p_global[b] > 1e-10:
                    mc_gclq[a2, b] = pnw[a2, b] / pn_denominator[a2] / p_global[b]
        
        return mc_gclq
    
    def _python_multiperiod_global_asw_stclq(self,
                                        coords: np.ndarray,
                                        types: np.ndarray,
                                        attributes: np.ndarray,
                                        time_periods: np.ndarray,
                                        bandwidth: float,
                                        n_types: int,
                                        n_periods: int) -> np.ndarray:
        """Python版本的多期全局ASW-STCLQ"""
        n = len(coords)
        pnw = np.zeros((n_types, n_types))
        pn_denominator = np.zeros(n_types)
        
        type_counts = np.bincount(types.astype(int))[1:n_types+1]
        p_global = type_counts / n
        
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
                
                w_s = self.spatial_weight(dist, bandwidth)
                
                if w_s > self.eps:
                    # 时间权重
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
                if pn_denominator[a] > self.eps and p_global[b] > self.eps:
                    mc_gclq[a, b] = pnw[a, b] / pn_denominator[a] / p_global[b]
        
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
        多期局部分量变量协同区位熵
        
        Parameters:
        -----------
        coords : np.ndarray (n, 2)
        types : np.ndarray (n,)
        attributes : np.ndarray (n, n_attrs)
        time_periods : np.ndarray (n,)
        bandwidth : float
            
        Returns:
        --------
        dict with ASW-STCLQ results
        """
        n = len(coords)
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
                self._cutoff_dist(bandwidth), n_types, n_periods,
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
                                       n_types: int,
                                       n_periods: int,
                                       use_attribute_weights: bool,
                                       tw_type: int,
                                       tau: float,
                                       attr_types: np.ndarray,
                                       attr_bandwidths: np.ndarray,
                                       ordinal_ranges: np.ndarray) -> np.ndarray:
        """Numba加速的多期局部ASW-STCLQ（距离度量、时间核与属性核均已统一）"""
        n = len(coords)
        mc_lclq = np.zeros((n, n_types, n_types))
        
        type_counts = np.zeros(n_types)
        for i in range(n):
            t = int(types[i]) - 1
            type_counts[t] += 1
        p_global = type_counts / n
        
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
                
                # 空间权重
                w_s = np.exp(-0.5 * (dist / bandwidth) ** 2)
                
                if w_s > 1e-10:
                    # 时间权重（统一内核）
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
                    if p_global[t] > 1e-10:
                        mc_lclq[i, source_type, t] = local_prob / p_global[t]
        
        return mc_lclq
    
    def _python_multiperiod_local_asw_stclq(self,
                                       coords: np.ndarray,
                                       types: np.ndarray,
                                       attributes: np.ndarray,
                                       time_periods: np.ndarray,
                                       bandwidth: float,
                                       n_types: int,
                                       n_periods: int) -> np.ndarray:
        """Python版本的多期局部ASW-STCLQ"""
        n = len(coords)
        mc_lclq = np.zeros((n, n_types, n_types))
        
        type_counts = np.bincount(types.astype(int))[1:n_types+1]
        p_global = type_counts / n
        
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
                
                w_s = self.spatial_weight(dist, bandwidth)
                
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
                    if p_global[t] > self.eps:
                        mc_lclq[i, source_type, t] = local_prob / p_global[t]
        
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
                               alpha: float = 0.05) -> Dict[str, Any]:
        """
        全局ASW-STCLQ的蒙特卡洛显著性检验
        
        Parameters:
        -----------
        coords, types, attributes, bandwidth: 同上
        n_permutations : int
            置换次数
        time_periods : np.ndarray, optional
            如果提供，进行多期检验
            
        Returns:
        --------
        dict with p-values and pseudo-confidence intervals
        """
        if self.verbose:
            print("\n" + "="*70)
            print("Monte Carlo Significance Test for Global ASW-STCLQ")
            print("="*70)
            print(f"Permutations: {n_permutations}")
        
        # 计算观测值
        if time_periods is not None:
            obs_result = self.multi_period_global_asw_stclq(coords, types, attributes, time_periods, bandwidth)
        else:
            obs_result = self.single_period_global_asw_stclq(coords, types, attributes, bandwidth)
        
        obs_gclq = obs_result['mc_gclq']
        n_types = obs_gclq.shape[0]
        
        # 存储置换结果
        perm_gclq = np.zeros((n_permutations, n_types, n_types))
        
        if self.verbose:
            print("Running permutations...")
        for p in range(n_permutations):
            # 随机打乱类型标签
            perm_types = np.random.permutation(types)
            
            if time_periods is not None:
                result = self.multi_period_global_asw_stclq(coords, perm_types, attributes, time_periods, bandwidth)
            else:
                result = self.single_period_global_asw_stclq(coords, perm_types, attributes, bandwidth)
            
            perm_gclq[p] = result['mc_gclq']
            
            if self.verbose and (p + 1) % 100 == 0:
                print(f"  Completed {p+1}/{n_permutations}")
        
        # ---- p 值计算 ----
        # 单尾（聚集方向）: # {perm >= obs}；单尾（排斥方向）: # {perm <= obs}
        # 同时保留双尾结果以兼容旧版本输出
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
        
        # ---- 多重假设校正（共 K×K 个检验）----
        n_tests = n_types * n_types
        p_attract_bonf = bonferroni_correction(p_attract, n_tests)
        p_attract_fdr = benjamini_hochberg_fdr(p_attract)
        p_two_sided_fdr = benjamini_hochberg_fdr(p_two_sided)
        
        # 伪置信区间
        lower = np.percentile(perm_gclq, 2.5, axis=0)
        upper = np.percentile(perm_gclq, 97.5, axis=0)
        
        return {
            'observed_gclq': obs_gclq,
            # 向后兼容：p_values / significant 采用单尾聚集检验
            'p_values': p_attract,
            'significant': p_attract < alpha,
            # 分方向与校正后的结果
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
                              alpha: float = 0.05) -> Dict[str, Any]:
        """
        局部ASW-STCLQ的蒙特卡洛显著性检验
        
        注意：局部检验计算量大，建议使用较少的置换次数
        """
        if self.verbose:
            print("\n" + "="*70)
            print("Monte Carlo Significance Test for Local ASW-STCLQ")
            print("="*70)
            print(f"Permutations: {n_permutations}")
        
        # 计算观测值
        if time_periods is not None:
            obs_result = self.multi_period_local_asw_stclq(coords, types, attributes, time_periods, bandwidth)
        else:
            obs_result = self.single_period_local_asw_stclq(coords, types, attributes, bandwidth)
        
        obs_lclq = obs_result['mc_lclq']
        n, n_types = obs_lclq.shape[0], obs_lclq.shape[1]
        
        # 存储置换结果
        perm_lclq = np.zeros((n_permutations, n, n_types, n_types))
        
        if self.verbose:
            print("Running permutations...")
        for p in range(n_permutations):
            perm_types = np.random.permutation(types)
            
            if time_periods is not None:
                result = self.multi_period_local_asw_stclq(coords, perm_types, attributes, time_periods, bandwidth)
            else:
                result = self.single_period_local_asw_stclq(coords, perm_types, attributes, bandwidth)
            
            perm_lclq[p] = result['mc_lclq']
            
            if self.verbose and (p + 1) % 10 == 0:
                print(f"  Completed {p+1}/{n_permutations}")
        
        # ---- p 值计算（单尾聚集 / 单尾排斥 / 双尾）----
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
        
        # ---- 多重假设校正（共 N×K×K 个局部检验，默认跨全部检验做 FDR）----
        n_tests = int(n * n_types * n_types)
        p_attract_bonf = bonferroni_correction(p_attract, n_tests)
        p_attract_fdr = benjamini_hochberg_fdr(p_attract)
        
        return {
            'observed_lclq': obs_lclq,
            # 向后兼容：p_values / significant 采用单尾聚集检验（未校正）
            'p_values': p_attract,
            'significant': p_attract < alpha,
            # 分方向与校正后的结果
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
        导出结果到CSV文件
        
        Parameters:
        -----------
        results : dict
            分析结果字典
        output_path : str
            输出文件路径
        analysis_type : str
            'global' 或 'local'
        """
        if analysis_type == 'global':
            # 导出全局矩阵
            gclq = results['mc_gclq']
            n_types = gclq.shape[0]
            
            df_data = []
            for a in range(n_types):
                for b in range(n_types):
                    df_data.append({
                        'Source_Type': a + 1,
                        'Target_Type': b + 1,
                        'MC_CLQ': gclq[a, b]
                    })
            
            if 'p_values' in results:
                for i, row in enumerate(df_data):
                    row['p_value'] = results['p_values'][row['Source_Type']-1, row['Target_Type']-1]
                    row['significant'] = results['significant'][row['Source_Type']-1, row['Target_Type']-1]
            
            df = pd.DataFrame(df_data)
            df.to_csv(output_path, index=False)
            
        elif analysis_type == 'local':
            # 导出局部结果
            lclq = results['mc_lclq']
            coords = results['coords']
            types = results['types']
            n, n_types = lclq.shape[0], lclq.shape[1]
            
            df_data = []
            for i in range(n):
                source_type = int(types[i]) - 1
                for b in range(n_types):
                    row = {
                        'Point_ID': i + 1,
                        'Lon': coords[i, 0],
                        'Lat': coords[i, 1],
                        'Source_Type': source_type + 1,
                        'Target_Type': b + 1,
                        'MC_CLQ': lclq[i, source_type, b]
                    }
                    
                    if 'p_values' in results:
                        row['p_value'] = results['p_values'][i, source_type, b]
                        row['significant'] = results['significant'][i, source_type, b]
                    
                    df_data.append(row)
            
            df = pd.DataFrame(df_data)
            df.to_csv(output_path, index=False)
        
        print(f"\nResults exported to: {output_path}")
    
    def summary_report(self, results: Dict[str, Any], analysis_type: str = 'global') -> str:
        """
        生成摘要报告
        
        Returns:
        --------
        str
            摘要报告文本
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
            
            # 统计摘要
            report.append("\nStatistics:")
            report.append(f"  Mean: {np.mean(gclq):.3f}")
            report.append(f"  Std:  {np.std(gclq):.3f}")
            report.append(f"  Min:  {np.min(gclq):.3f}")
            report.append(f"  Max:  {np.max(gclq):.3f}")
            
            # 显著协同关系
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
            
            # 每种类型的统计
            report.append("\nPer-Type Statistics:")
            for t in range(n_types):
                type_values = lclq[:, t, :]
                report.append(f"  Type {t+1}: Mean = {np.mean(type_values):.3f}, Std = {np.std(type_values):.3f}")
            
            # 热点统计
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
    从DataFrame创建属性规格列表
    
    Parameters:
    -----------
    df : pd.DataFrame
        数据框
    attr_columns : List[str]
        属性列名
    attr_types : List[str]
        属性类型 ('continuous', 'categorical', 'ordinal', 'binary')
        
    Returns:
    --------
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
    准备ASW-STCLQ分析数据
    
    Parameters:
    -----------
    df : pd.DataFrame
        数据框
    lon_col, lat_col : str
        经纬度列名
    type_col : str
        类型列名
    attr_cols : List[str]
        属性列名
    time_col : str, optional
        时间列名
        
    Returns:
    --------
    coords, types, attributes, time_periods (if time_col is not None)
    """
    coords = df[[lon_col, lat_col]].values
    types = df[type_col].values
    
    # 转换类型为整数标签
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
# Example Usage
# =============================================================================

if __name__ == "__main__":
    print("ASW-STCLQ (Multivariate Co-location Quotient) Module")
    print("=" * 70)
    print("\nUsage Example:")
    print("""
# 1. 定义属性规格
from ASW_STCLQ import AttributeSpec, AttributeType, ASW_STCLQ

specs = [
    AttributeSpec(name='severity', type=AttributeType.CONTINUOUS),
    AttributeSpec(name='time_of_day', type=AttributeType.CATEGORICAL),
    AttributeSpec(name='age_group', type=AttributeType.ORDINAL)
]

# 2. 初始化ASW-STCLQ
asw_stclq = ASW_STCLQ(
    attribute_specs=specs,
    spatial_kernel='gaussian',
    temporal_weight_type='none',
    use_gpu=False,
    n_jobs=-1
)

# 3. 准备数据
coords = np.array([[lon1, lat1], [lon2, lat2], ...])  # 坐标
types = np.array([1, 2, 1, 3, ...])  # 类型标签 (1-indexed)
attributes = np.array([[val1, cat1, ord1], ...])  # 属性矩阵

# 4. 优化带宽
bw_result = asw_stclq.optimize_spatial_bandwidth(coords, types, attributes)
bandwidth = bw_result['optimal_bandwidth']

# 5. 运行单期全局分析
result = asw_stclq.single_period_global_asw_stclq(coords, types, attributes, bandwidth)

# 6. 蒙特卡洛检验
mc_result = asw_stclq.monte_carlo_test_global(coords, types, attributes, bandwidth, n_permutations=999)

# 7. 导出结果
asw_stclq.export_results_to_csv(mc_result, 'asw_stclq_global_results.csv', 'global')
print(asw_stclq.summary_report(mc_result, 'global'))
    """)
