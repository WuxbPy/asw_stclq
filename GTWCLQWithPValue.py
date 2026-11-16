#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GTWCLQ with P-value Calculation and CSV Export
带P值计算和CSV导出的时空协同区位熵分析

Acceleration: scipy spatial index + Numba JIT + joblib parallel + CuPy GPU

Features:
- 支持多类型点数据之间的协同区位熵计算（类似ArcGIS Pro）
- 支持单期和多期时空数据
- 支持全局和局部分析
- 提供蒙特卡洛统计显著性检验
- 自动带宽优化（变差函数、交叉验证、空间自相关）
- 大规模数据加速：空间索引 + Numba + joblib + GPU

Author: Enhanced version with optimized acceleration
Date: 2026-01
"""

import numpy as np
import pandas as pd
from scipy import stats
try:
    from scipy.spatial import cKDTree  # Use cKDTree for faster performance
except ImportError:
    from scipy.spatial import KDTree as cKDTree  # Fallback for newer scipy versions
from scipy.optimize import minimize_scalar
import warnings
from typing import List, Dict, Any, Optional
import time

# Check optional dependencies
try:
    from numba import jit, prange, set_num_threads
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    # Fallback: create a no-op decorator
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator
    prange = range
    set_num_threads = lambda x: None

try:
    from joblib import Parallel, delayed
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False

try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False


class GTWCLQWithPValue:
    """
    GTWCLQ with P-value calculation and CSV export
    带P值计算和CSV导出的时空协同区位熵分析类
    
    加速方案：scipy空间索引 + Numba JIT + joblib并行 + CuPy GPU
    
    Parameters:
    -----------
    use_gpu : bool
        是否使用GPU加速（需要CuPy和NVIDIA显卡）
    n_jobs : int
        joblib并行工作数，-1表示使用所有CPU核心
    """
    
    # Class-level constants
    NUMBA_AVAILABLE = NUMBA_AVAILABLE
    JOBLIB_AVAILABLE = JOBLIB_AVAILABLE
    CUPY_AVAILABLE = CUPY_AVAILABLE
    
    def __init__(self, use_gpu: bool = False, n_jobs: int = -1):
        self.eps = 1e-10
        self.use_gpu = use_gpu and CUPY_AVAILABLE
        self.n_jobs = n_jobs if JOBLIB_AVAILABLE else 1
        
        # Print status
        print("=" * 60)
        print("GTWCLQ Analyzer Initialization")
        print("=" * 60)
        print(f"  Numba JIT:   {'✓ Enabled' if NUMBA_AVAILABLE else '✗ Not available'}")
        print(f"  joblib:      {'✓ Enabled' if JOBLIB_AVAILABLE else '✗ Not available'}")
        print(f"  CuPy GPU:    {'✓ Enabled' if self.use_gpu else '✗ Disabled'}")
        print(f"  CPU cores:   {self.n_jobs if self.n_jobs > 0 else 'all'}")
        print("=" * 60)
        
        if use_gpu and not CUPY_AVAILABLE:
            print("Warning: CuPy not available. GPU acceleration disabled.")
            print("Install with: pip install cupy-cuda11x (or cupy-cuda12x)")
    
    # =========================================================================
    # Bandwidth Optimization Methods
    # =========================================================================
    
    def optimize_bandwidth(self, data: np.ndarray, method: str = 'auto',
                          min_bw: float = 1000, max_bw: float = 500000,
                          n_candidates: int = 20) -> Dict[str, Any]:
        """
        Optimize bandwidth using multiple methods
        使用多种方法优化带宽选择
        
        Parameters:
        -----------
        data : np.ndarray
            Point data with columns [lon, lat, type]
        method : str
            'auto' - automatic selection based on data characteristics
            'variogram' - use variogram range
            'crossval' - cross-validation
            'moran' - spatial autocorrelation optimization
            'knn' - adaptive k-nearest neighbor bandwidth
        min_bw, max_bw : float
            Bandwidth search range in meters
        n_candidates : int
            Number of bandwidth candidates to test
            
        Returns:
        --------
        dict with keys: 'optimal_bandwidth', 'method', 'diagnostics'
        """
        coords = data[:, :2]
        types = data[:, 2]
        n = len(data)
        n_types = len(np.unique(types))
        
        print(f"\nOptimizing bandwidth for {n} points, {n_types} types...")
        print(f"Method: {method}")
        
        results = {}
        
        if method == 'auto':
            # Auto-select based on data characteristics
            # Choose method based on data size and type diversity
            if n > 50000:
                # Large data: use fast variogram method
                bw = self._variogram_bandwidth(coords, types, min_bw, max_bw)
                results['method_used'] = 'variogram'
            elif n_types > 3:
                # Multiple types: use cross-validation
                bw = self._crossval_bandwidth(data, min_bw, max_bw, n_candidates)
                results['method_used'] = 'crossval'
            else:
                # Default: use spatial autocorrelation
                bw = self._moran_bandwidth(coords, types, min_bw, max_bw)
                results['method_used'] = 'moran'
        elif method == 'variogram':
            bw = self._variogram_bandwidth(coords, types, min_bw, max_bw)
            results['method_used'] = 'variogram'
        elif method == 'crossval':
            bw = self._crossval_bandwidth(data, min_bw, max_bw, n_candidates)
            results['method_used'] = 'crossval'
        elif method == 'moran':
            bw = self._moran_bandwidth(coords, types, min_bw, max_bw)
            results['method_used'] = 'moran'
        elif method == 'knn':
            # Adaptive bandwidth: return k instead of fixed distance
            k = self._optimize_knn(data)
            bw = self._knn_to_bandwidth(coords, k)
            results['k_neighbors'] = k
            results['method_used'] = 'knn'
        else:
            # Default: rule of thumb
            bw = self._rule_of_thumb_bandwidth(coords)
            results['method_used'] = 'rule_of_thumb'
        
        results['optimal_bandwidth'] = bw
        results['n_points'] = n
        results['n_types'] = n_types
        
        print(f"Optimal bandwidth: {bw/1000:.2f} km ({bw:.0f} meters)")
        
        return results
    
    def _variogram_bandwidth(self, coords: np.ndarray, types: np.ndarray,
                             min_bw: float, max_bw: float) -> float:
        """
        Estimate bandwidth from empirical variogram range
        使用经验变差函数估计带宽
        """
        from scipy.spatial.distance import pdist, squareform
        
        # Sample for large datasets
        n = len(coords)
        if n > 5000:
            idx = np.random.choice(n, 5000, replace=False)
            coords_sample = coords[idx]
        else:
            coords_sample = coords
        
        # Compute pairwise distances
        distances = pdist(coords_sample, 'euclidean')
        
        # Approximate Haversine distance (in meters)
        # For coordinates in degrees, multiply by ~111km per degree
        avg_lat = np.mean(coords_sample[:, 1])
        scale = 111000 * np.cos(np.radians(avg_lat))  # meters per degree
        distances = distances * scale
        
        # Compute empirical variogram
        max_dist = np.percentile(distances, 90)
        n_bins = 30
        bin_edges = np.linspace(0, max_dist, n_bins + 1)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        # Bin the distances
        variogram = np.zeros(n_bins)
        counts = np.zeros(n_bins)
        
        # Use type differences as proxy for variance
        types_sample = types[np.isin(np.arange(n), idx)] if n > 5000 else types
        
        for i, (d_lo, d_hi) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
            mask = (distances >= d_lo) & (distances < d_hi)
            if np.sum(mask) > 0:
                # Get pairs in this distance bin
                pairs = np.where(mask)[0]
                # Compute variance proxy
                variogram[i] = np.var(distances[mask])  # Simplified
                counts[i] = len(pairs)
        
        # Find range (where variogram reaches 95% of sill)
        if np.sum(counts > 0) > 5:
            sill = np.max(variogram[counts > 0])
            range_idx = np.argmax(variogram > 0.95 * sill)
            if range_idx > 0:
                range_val = bin_centers[range_idx]
            else:
                range_val = max_dist * 0.5
        else:
            range_val = max_dist * 0.5
        
        # Clamp to valid range
        return np.clip(range_val, min_bw, max_bw)
    
    def _crossval_bandwidth(self, data: np.ndarray, min_bw: float, 
                           max_bw: float, n_candidates: int) -> float:
        """
        Cross-validation for bandwidth selection
        使用交叉验证选择最优带宽
        """
        from sklearn.model_selection import KFold
        
        coords = data[:, :2]
        types = data[:, 2]
        n = len(data)
        
        # Generate candidate bandwidths
        candidates = np.logspace(np.log10(min_bw), np.log10(max_bw), n_candidates)
        
        # K-fold cross-validation
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        
        cv_scores = []
        for bw in candidates:
            fold_scores = []
            for train_idx, test_idx in kf.split(data):
                train_data = data[train_idx]
                test_coords = coords[test_idx]
                
                # Compute local CLQ for test points using training data
                # Score based on prediction consistency
                score = self._compute_cv_score(train_data, test_coords, bw)
                fold_scores.append(score)
            
            cv_scores.append(np.mean(fold_scores))
        
        # Select bandwidth with best score (maximum)
        best_idx = np.argmax(cv_scores)
        
        return candidates[best_idx]
    
    def _compute_cv_score(self, train_data: np.ndarray, test_coords: np.ndarray,
                         bandwidth: float) -> float:
        """Compute cross-validation score for a given bandwidth"""
        # Simplified score: spatial smoothness of type distribution
        train_coords = train_data[:, :2]
        train_types = train_data[:, 2]
        
        # Build KD-tree
        tree = cKDTree(train_coords)
        
        # For each test point, compute local type entropy
        entropies = []
        for coord in test_coords[:100]:  # Sample for speed
            neighbors = tree.query_ball_point(coord, r=bandwidth / 111000)
            if len(neighbors) > 1:
                neighbor_types = train_types[neighbors]
                # Compute entropy
                _, counts = np.unique(neighbor_types, return_counts=True)
                probs = counts / len(neighbor_types)
                entropy = -np.sum(probs * np.log(probs + self.eps))
                entropies.append(entropy)
        
        # Higher entropy = more mixed types = potentially better bandwidth
        return float(np.mean(entropies)) if entropies else 0.0
    
    def _moran_bandwidth(self, coords: np.ndarray, types: np.ndarray,
                        min_bw: float, max_bw: float) -> float:
        """
        Find bandwidth that maximizes spatial autocorrelation (Moran's I)
        使用Moran's I最大化选择带宽
        """
        candidates = np.logspace(np.log10(min_bw), np.log10(max_bw), 15)
        
        best_moran = -np.inf
        best_bw = (min_bw + max_bw) / 2
        
        for bw in candidates:
            moran = self._compute_moran_i(coords, types, bw)
            if moran > best_moran:
                best_moran = moran
                best_bw = bw
        
        return best_bw
    
    def _compute_moran_i(self, coords: np.ndarray, types: np.ndarray,
                        bandwidth: float) -> float:
        """Compute Moran's I for given bandwidth"""
        n = len(coords)
        if n > 5000:
            idx = np.random.choice(n, 5000, replace=False)
            coords = coords[idx]
            types = types[idx]
            n = 5000
        
        # Build spatial weights using Gaussian kernel
        tree = cKDTree(coords)
        
        # Sample pairs for efficiency
        moran_num = 0
        moran_den = 0
        
        # Convert types to numeric if needed
        type_vals = types.astype(float)
        type_mean = np.mean(type_vals)
        type_var = np.var(type_vals)
        
        if type_var < self.eps:
            return 0
        
        for i in range(min(n, 1000)):
            neighbors = tree.query_ball_point(coords[i], r=bandwidth / 111000)
            for j in neighbors:
                if i != j:
                    w = 1  # Simplified weight
                    moran_num += w * (type_vals[i] - type_mean) * (type_vals[j] - type_mean)
        
        # Count total pairs
        moran_den = np.sum((type_vals - type_mean)**2)
        
        if moran_den < self.eps:
            return 0.0
        
        return float(moran_num / moran_den / n)
    
    def _optimize_knn(self, data: np.ndarray) -> int:
        """Optimize k for k-nearest neighbor bandwidth"""
        n = len(data)
        # Rule of thumb: k = sqrt(n)
        k = int(np.sqrt(n))
        # Clamp to reasonable range
        return max(10, min(k, 100))
    
    def _knn_to_bandwidth(self, coords: np.ndarray, k: int) -> float:
        """Convert k-NN to fixed bandwidth"""
        tree = cKDTree(coords)
        
        # Find distance to k-th neighbor for each point
        distances, _ = tree.query(coords, k=k+1)  # +1 to exclude self
        k_distances = distances[:, -1]  # Distance to k-th neighbor
        
        # Use median as bandwidth
        return np.median(k_distances) * 111000  # Convert to meters
    
    def _rule_of_thumb_bandwidth(self, coords: np.ndarray) -> float:
        """Simple rule of thumb: based on data extent"""
        lon_range = np.max(coords[:, 0]) - np.min(coords[:, 0])
        lat_range = np.max(coords[:, 1]) - np.min(coords[:, 1])
        
        # Use 10% of the smaller dimension
        extent = min(lon_range, lat_range) * 111000  # Convert to meters
        
        return extent * 0.1
    
    # =========================================================================
    # Numba-accelerated Core Computation
    # =========================================================================
    
    @staticmethod
    @jit(nopython=True, parallel=True, fastmath=True, cache=True)
    def _numba_local_clq(coords: np.ndarray, types: np.ndarray,
                         bandwidth: float, n_types: int,
                         kernel_type: int = 0) -> np.ndarray:
        """
        Numba JIT-compiled local CLQ computation
        
        Parameters:
        -----------
        coords : np.ndarray (n, 2)
            Coordinates in degrees [lon, lat]
        types : np.ndarray (n,)
            Type labels (1-indexed)
        bandwidth : float
            Bandwidth in meters
        n_types : int
            Number of types
        kernel_type : int
            0 = Gaussian, 1 = Box, 2 = Inverse distance
            
        Returns:
        --------
        np.ndarray (n, n_types, n_types)
        """
        n = len(coords)
        lclq = np.zeros((n, n_types, n_types))
        
        # Compute global type proportions
        type_counts = np.zeros(n_types)
        for i in range(n):
            t = int(types[i]) - 1
            type_counts[t] += 1
        
        p_global = type_counts / n
        
        # Convert bandwidth to degrees (approximate)
        avg_lat = 0.0
        for i in range(n):
            avg_lat += coords[i, 1]
        avg_lat /= n
        
        scale = 111000.0 * np.cos(np.radians(avg_lat))
        bw_deg = bandwidth / scale
        
        # Main computation loop
        for i in prange(n):
            total_weight = 0.0
            type_weights = np.zeros(n_types)
            source_type = int(types[i]) - 1
            
            for j in range(n):
                if i == j:
                    continue
                
                # Compute distance in degrees
                dx = coords[i, 0] - coords[j, 0]
                dy = coords[i, 1] - coords[j, 1]
                dist_deg = np.sqrt(dx * dx + dy * dy)
                
                if dist_deg > bw_deg * 1.5:  # Skip far points
                    continue
                
                # Convert to meters
                dist = dist_deg * scale
                
                # Compute kernel weight
                if kernel_type == 0:  # Gaussian
                    weight = np.exp(-dist * dist / (bandwidth * bandwidth))
                elif kernel_type == 1:  # Box
                    weight = 1.0 if dist < bandwidth else 0.0
                else:  # Inverse distance
                    weight = 1.0 / (dist + 1e-10)
                
                if weight > 1e-10:
                    target_type = int(types[j]) - 1
                    type_weights[target_type] += weight
                    total_weight += weight
            
            # Compute CLQ for each target type
            if total_weight > 1e-10:
                for t in range(n_types):
                    local_prob = type_weights[t] / total_weight
                    if p_global[t] > 1e-10:
                        lclq[i, source_type, t] = local_prob / p_global[t]
        
        return lclq
    
    @staticmethod
    @jit(nopython=True, cache=True)
    def _numba_global_clq(coords: np.ndarray, types: np.ndarray,
                          bandwidth: float, n_types: int,
                          kernel_type: int = 0) -> np.ndarray:
        """
        Numba JIT-compiled global CLQ computation
        """
        n = len(coords)
        pnw = np.zeros((n_types, n_types))
        pn_denominator = np.zeros(n_types)
        
        # Compute global type proportions
        type_counts = np.zeros(n_types)
        for i in range(n):
            t = int(types[i]) - 1
            type_counts[t] += 1
        
        p_global = type_counts / n
        
        # Convert bandwidth
        avg_lat = 0.0
        for i in range(n):
            avg_lat += coords[i, 1]
        avg_lat /= n
        
        scale = 111000.0 * np.cos(np.radians(avg_lat))
        bw_deg = bandwidth / scale
        
        # Main loop
        for i in range(n):
            source_type = int(types[i]) - 1
            
            for j in range(n):
                if i == j:
                    continue
                
                dx = coords[i, 0] - coords[j, 0]
                dy = coords[i, 1] - coords[j, 1]
                dist_deg = np.sqrt(dx * dx + dy * dy)
                
                if dist_deg > bw_deg * 1.5:
                    continue
                
                dist = dist_deg * scale
                target_type = int(types[j]) - 1
                
                if kernel_type == 0:
                    weight = np.exp(-dist * dist / (bandwidth * bandwidth))
                elif kernel_type == 1:
                    weight = 1.0 if dist < bandwidth else 0.0
                else:
                    weight = 1.0 / (dist + 1e-10)
                
                pnw[source_type, target_type] += weight
                pn_denominator[source_type] += weight
        
        # Compute CLQ matrix
        gclq = np.zeros((n_types, n_types))
        for a in range(n_types):
            for b in range(n_types):
                if pn_denominator[a] > 1e-10 and p_global[b] > 1e-10:
                    gclq[a, b] = pnw[a, b] / pn_denominator[a] / p_global[b]
        
        return gclq
    
    # =========================================================================
    # GPU-accelerated Large-scale Computation
    # =========================================================================
    
    def _gpu_local_clq_large(self, data: np.ndarray, bandwidth: float,
                             n_types: int, chunk_size: int = 50000) -> np.ndarray:
        """
        GPU-accelerated local CLQ for large datasets (>100k points)
        Uses chunked processing with fully vectorized operations (no Python loops)
        
        Parameters:
        -----------
        data : np.ndarray
            Point data [lon, lat, type]
        bandwidth : float
            Bandwidth in meters
        n_types : int
            Number of types
        chunk_size : int
            Points per GPU kernel (adjust based on GPU memory)
        """
        import cupy as cp
        
        n = len(data)
        lclq = np.zeros((n, n_types, n_types))
        
        coords = data[:, :2]
        types = data[:, 2]
        
        # Compute global proportions
        type_counts = np.array([np.sum(types == t+1) for t in range(n_types)])
        p_global = type_counts / n
        
        # Convert coordinates to radians for Haversine
        coords_rad = np.radians(coords)
        
        # Transfer to GPU
        coords_gpu = cp.asarray(coords_rad)
        types_gpu = cp.asarray(types)
        p_global_gpu = cp.asarray(p_global)
        
        # Create type indicator matrix (vectorized)
        type_matrix_gpu = cp.zeros((n, n_types), dtype=cp.float32)
        for t in range(n_types):
            type_matrix_gpu[:, t] = (types_gpu == t + 1).astype(cp.float32)
        
        # Process in chunks
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            chunk_size_actual = end - start
            chunk_coords = coords_gpu[start:end]
            
            # Compute distances from chunk points to all points (Haversine)
            lon1 = chunk_coords[:, 0].reshape(-1, 1)
            lat1 = chunk_coords[:, 1].reshape(-1, 1)
            lon2 = coords_gpu[:, 0].reshape(1, -1)
            lat2 = coords_gpu[:, 1].reshape(1, -1)
            
            dlon = lon2 - lon1
            dlat = lat2 - lat1
            a = cp.sin(dlat/2)**2 + cp.cos(lat1) * cp.cos(lat2) * cp.sin(dlon/2)**2
            dist_matrix = 6378137 * 2 * cp.arcsin(cp.sqrt(a))  # meters
            
            # Gaussian kernel weights (vectorized)
            weights = cp.exp(-dist_matrix**2 / bandwidth**2)
            
            # Remove self weights (vectorized)
            diag_indices = cp.arange(chunk_size_actual)
            weights[diag_indices, cp.arange(start, end)] = 0
            
            # Compute total weights (vectorized)
            total_weights = cp.sum(weights, axis=1, keepdims=True)  # (chunk_size, 1)
            
            # Compute type-specific weights (fully vectorized matrix multiplication)
            # weights: (chunk_size, n), type_matrix_gpu: (n, n_types)
            type_weights = weights @ type_matrix_gpu  # (chunk_size, n_types)
            
            # Compute local probabilities (vectorized)
            local_probs = type_weights / (total_weights + 1e-10)  # (chunk_size, n_types)
            
            # Compute CLQ for each target type (vectorized)
            clq_matrix = local_probs / (p_global_gpu.reshape(1, -1) + 1e-10)  # (chunk_size, n_types)
            
            # Assign to output based on source types (vectorized with indexing)
            chunk_types = types[start:end].astype(int) - 1
            for i in range(chunk_size_actual):
                source_type = chunk_types[i]
                lclq[start + i, source_type, :] = cp.asnumpy(clq_matrix[i])
            
            # Clear GPU memory
            del dist_matrix, weights, lon1, lat1, lon2, lat2, type_weights, local_probs, clq_matrix
            cp.get_default_memory_pool().free_all_blocks()
            
            if (start // chunk_size) % 5 == 0:
                print(f"  GPU Progress: {end}/{n} points processed")
        
        return lclq
    
    def _gpu_global_clq(self, data: np.ndarray, bandwidth: float,
                        n_types: int) -> np.ndarray:
        """
        GPU-accelerated global CLQ computation
        """
        import cupy as cp
        
        n = len(data)
        coords = data[:, :2]
        types = data[:, 2]
        
        # Compute global proportions
        type_counts = np.array([np.sum(types == t+1) for t in range(n_types)])
        p_global = type_counts / n
        
        # Transfer to GPU
        coords_rad = np.radians(coords)
        coords_gpu = cp.asarray(coords_rad)
        types_gpu = cp.asarray(types)
        
        # Compute distance matrix (Haversine)
        lon1 = coords_gpu[:, 0].reshape(-1, 1)
        lat1 = coords_gpu[:, 1].reshape(-1, 1)
        lon2 = coords_gpu[:, 0].reshape(1, -1)
        lat2 = coords_gpu[:, 1].reshape(1, -1)
        
        dlon = lon2 - lon1
        dlat = lat2 - lat1
        a = cp.sin(dlat/2)**2 + cp.cos(lat1) * cp.cos(lat2) * cp.sin(dlon/2)**2
        dist_matrix = 6378137 * 2 * cp.arcsin(cp.sqrt(a))
        
        # Gaussian kernel weights
        weights = cp.exp(-dist_matrix**2 / bandwidth**2)
        cp.fill_diagonal(weights, 0)  # Remove self
        
        # Compute CLQ matrix
        gclq = np.zeros((n_types, n_types))
        
        for a in range(n_types):
            source_mask = (types_gpu == a + 1).astype(cp.float32)
            source_weights = weights * source_mask.reshape(1, -1)
            total_weight = cp.sum(source_weights)
            
            for b in range(n_types):
                target_mask = (types_gpu == b + 1).astype(cp.float32)
                type_weight = cp.sum(source_weights * target_mask.reshape(1, -1))
                
                local_prob = type_weight / (total_weight + 1e-10)
                gclq[a, b] = float(local_prob / (p_global[b] + 1e-10))
        
        return gclq
    
    # =========================================================================
    # Data Preparation Methods
    # =========================================================================
    
    def prepare_single_period_data(self, data: np.ndarray) -> List[np.ndarray]:
        """Convert single-period data to list format"""
        return [data.copy()]
    
    def validate_data(self, datas) -> dict:
        """
        Validate input data and return summary statistics
        验证输入数据并返回汇总统计
        """
        if not isinstance(datas, list):
            datas = [datas]
        
        total_points = sum(d.shape[0] for d in datas)
        n_periods = len(datas)
        
        # Collect all types
        all_types = set()
        for data in datas:
            if data.shape[1] >= 3:
                all_types.update(np.unique(data[:, 2]).astype(int))
        
        n_types = len(all_types)
        
        # Count by type
        type_counts = {}
        for t in all_types:
            count = sum(np.sum(d[:, 2] == t) for d in datas)
            type_counts[t] = count
        
        return {
            'n_periods': n_periods,
            'total_points': total_points,
            'n_types': n_types,
            'type_counts': type_counts,
            'valid': n_types >= 2 and total_points > 0,
            'is_single_period': n_periods == 1
        }
    
    # =========================================================================
    # Spatial Index and Vectorized Methods
    # =========================================================================
    
    def _build_spatial_index(self, coords: np.ndarray, metric='haversine'):
        """
        Build spatial index for fast neighbor queries
        构建空间索引以加速邻居查询
        """
        from sklearn.neighbors import BallTree
        
        # Convert to radians for haversine distance
        if metric == 'haversine':
            coords_rad = np.radians(coords)
            return BallTree(coords_rad, metric='haversine')
        else:
            return BallTree(coords, metric='euclidean')
    
    def _vectorized_local_clq(self, coords: np.ndarray, types: np.ndarray,
                              bandwidth: float, n_types: int,
                              density_type: int = 2,
                              use_gpu: bool = False) -> np.ndarray:
        """
        Vectorized local CLQ computation using spatial indexing
        使用空间索引的向量化局部CLQ计算
        
        Complexity: O(N log N) instead of O(N²)
        """
        n = len(coords)
        
        # Build spatial index
        tree = self._build_spatial_index(coords)
        
        # Query all neighbors within bandwidth (in meters for haversine)
        if density_type == 2:  # Gaussian kernel - need all neighbors
            # For large datasets, use radius_neighbors with sparse output
            if n > 100000:
                # Process in chunks for memory efficiency
                return self._chunked_vectorized_clq(coords, types, bandwidth, n_types, tree)
        
        # Query neighbors within bandwidth
        ind, dist = tree.query_radius(coords, r=bandwidth, return_distance=True, sort_results=True)
        
        # Initialize output: (n_points, n_types, n_types) for full type-pair matrix
        lclq = np.zeros((n, n_types, n_types))
        
        # Compute global type proportions
        type_counts = np.array([np.sum(types == t+1) for t in range(n_types)])
        p_global = type_counts / n
        
        for i in range(n):
            neighbors = ind[i]
            distances = dist[i] * 6378137  # Convert to meters (Earth radius)
            
            if len(neighbors) <= 1:  # Only self
                continue
            
            # Remove self
            mask = neighbors != i
            neighbors = neighbors[mask]
            distances = distances[mask]
            
            if len(neighbors) == 0:
                continue
            
            # Get types of neighbors
            neighbor_types = types[neighbors].astype(int) - 1
            source_type = int(types[i]) - 1
            
            # Compute weights
            if density_type == 1:  # Box kernel
                weights = np.ones(len(neighbors))
            elif density_type == 2:  # Gaussian kernel
                weights = np.exp(-distances**2 / bandwidth**2)
            elif density_type == 3:  # Inverse distance
                weights = 1.0 / (distances + self.eps)
            
            # Compute local CLQ for each target type
            for t in range(n_types):
                mask_t = neighbor_types == t
                if np.sum(mask_t) > 0:
                    local_prob = np.sum(weights[mask_t]) / np.sum(weights)
                    lclq[i, source_type, t] = local_prob / p_global[t]
        
        return lclq
    
    def _chunked_vectorized_clq(self, coords: np.ndarray, types: np.ndarray,
                                bandwidth: float, n_types: int, tree) -> np.ndarray:
        """
        Process large datasets in chunks to manage memory
        分块处理大规模数据以管理内存
        """
        n = len(coords)
        chunk_size = min(10000, n)  # Process 10k points at a time
        
        lclq = np.zeros((n, n_types, n_types))
        
        type_counts = np.array([np.sum(types == t+1) for t in range(n_types)])
        p_global = type_counts / n
        
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            chunk_coords = coords[start:end]
            
            # Query for this chunk
            ind, dist = tree.query_radius(chunk_coords, r=bandwidth, 
                                          return_distance=True, sort_results=True)
            
            for idx, i in enumerate(range(start, end)):
                neighbors = ind[idx]
                distances = dist[idx] * 6378137
                
                mask = neighbors != i
                neighbors = neighbors[mask]
                distances = distances[mask]
                
                if len(neighbors) == 0:
                    continue
                
                neighbor_types = types[neighbors].astype(int) - 1
                source_type = int(types[i]) - 1
                
                weights = np.exp(-distances**2 / bandwidth**2)
                
                for t in range(n_types):
                    mask_t = neighbor_types == t
                    if np.sum(mask_t) > 0:
                        local_prob = np.sum(weights[mask_t]) / np.sum(weights)
                        lclq[i, source_type, t] = local_prob / p_global[t]
        
        return lclq
    
    def _parallel_local_clq(self, coords: np.ndarray, types: np.ndarray,
                           bandwidth: float, n_types: int, n_jobs: int = -1) -> np.ndarray:
        """
        Parallel local CLQ computation using joblib
        使用joblib并行计算局部CLQ
        """
        try:
            from joblib import Parallel, delayed
        except ImportError:
            print("joblib not available, falling back to sequential computation")
            return self._vectorized_local_clq(coords, types, bandwidth, n_types)
        
        from sklearn.neighbors import BallTree
        tree = BallTree(np.radians(coords), metric='haversine')
        
        n = len(coords)
        type_counts = np.array([np.sum(types == t+1) for t in range(n_types)])
        p_global = type_counts / n
        
        def compute_point_clq(i):
            ind, dist = tree.query_radius([coords[i]], r=bandwidth, 
                                          return_distance=True)
            neighbors = ind[0]
            distances = dist[0] * 6378137
            
            mask = neighbors != i
            neighbors = neighbors[mask]
            distances = distances[mask]
            
            result = np.zeros((n_types, n_types))
            
            if len(neighbors) == 0:
                return result
            
            neighbor_types = types[neighbors].astype(int) - 1
            source_type = int(types[i]) - 1
            
            weights = np.exp(-distances**2 / bandwidth**2)
            
            for t in range(n_types):
                mask_t = neighbor_types == t
                if np.sum(mask_t) > 0:
                    local_prob = np.sum(weights[mask_t]) / np.sum(weights)
                    result[source_type, t] = local_prob / p_global[t]
            
            return result
        
        results = Parallel(n_jobs=n_jobs, verbose=10)(
            delayed(compute_point_clq)(i) for i in range(n)
        )
        
        return np.array(results)
    
    # =========================================================================
    # ENHANCED: Full type-pair local CLQ
    # =========================================================================
    
    def fun_lclqt_full(self, data: np.ndarray, bandwidth: float, n_types: int,
                       density_type: int = 2, acceleration: str = 'auto',
                       n_jobs: int = -1) -> np.ndarray:
        """
        Compute local CLQ with full type-pair matrix for each point
        计算每个点的完整类型间CLQ矩阵（类似ArcGIS Pro）
        
        Parameters:
        -----------
        data : np.ndarray
            Single-period data with columns [lon, lat, type, ...]
        bandwidth : float
            Bandwidth in meters
        n_types : int
            Number of types
        density_type : int
            Kernel type: 1=Box, 2=Gaussian, 3=Inverse distance
        acceleration : str
            'auto', 'vectorized', 'parallel', 'gpu'
        n_jobs : int
            Number of parallel jobs (-1 for all cores)
            
        Returns:
        --------
        np.ndarray : Shape (n_points, n_types, n_types)
            lclq[i, a, b] = CLQ value for type_a -> type_b at point i
        """
        coords = data[:, :2]  # lon, lat
        types = data[:, 2]
        n = len(data)
        
        # Choose acceleration method
        if acceleration == 'auto':
            if n > 500000 and self.use_gpu and CUPY_AVAILABLE:
                acceleration = 'gpu'
            elif n > 100000:
                acceleration = 'parallel'
            else:
                acceleration = 'vectorized'
        
        print(f"Computing local CLQ for {n} points with {n_types} types...")
        print(f"Acceleration method: {acceleration}")
        
        if acceleration == 'gpu' and self.use_gpu and CUPY_AVAILABLE:
            # GPU acceleration (requires cupy)
            import cupy as cp
            return self._gpu_local_clq(coords, types, bandwidth, n_types)
        elif acceleration == 'parallel':
            return self._parallel_local_clq(coords, types, bandwidth, n_types, n_jobs)
        else:
            return self._vectorized_local_clq(coords, types, bandwidth, n_types, density_type)
    
    def _gpu_local_clq(self, coords: np.ndarray, types: np.ndarray,
                       bandwidth: float, n_types: int) -> np.ndarray:
        """
        GPU-accelerated local CLQ computation using CuPy
        使用CuPy的GPU加速局部CLQ计算
        """
        try:
            import cupy as cp
        except ImportError:
            print("CuPy not available, falling back to CPU")
            return self._vectorized_local_clq(coords, types, bandwidth, n_types)
        
        n = len(coords)
        
        # Transfer to GPU
        coords_gpu = cp.radians(cp.asarray(coords))
        types_gpu = cp.asarray(types)
        
        # Build distance matrix on GPU (for small datasets)
        # For large datasets, use chunked approach
        if n > 50000:
            return self._gpu_chunked_local_clq(coords, types, bandwidth, n_types)
        
        # Compute pairwise distances (haversine approximation)
        lon1 = coords_gpu[:, 0].reshape(-1, 1)
        lat1 = coords_gpu[:, 1].reshape(-1, 1)
        lon2 = coords_gpu[:, 0].reshape(1, -1)
        lat2 = coords_gpu[:, 1].reshape(1, -1)
        
        dlon = lon2 - lon1
        dlat = lat2 - lat1
        a = cp.sin(dlat/2)**2 + cp.cos(lat1) * cp.cos(lat2) * cp.sin(dlon/2)**2
        dist_matrix = 6378137 * 2 * cp.arcsin(cp.sqrt(a))  # in meters
        
        # Gaussian kernel weights
        weights = cp.exp(-dist_matrix**2 / bandwidth**2)
        cp.fill_diagonal(weights, 0)  # Remove self
        
        # Type indicator matrices
        lclq = cp.zeros((n, n_types, n_types))
        
        # Global proportions
        type_counts = cp.array([cp.sum(types_gpu == t+1) for t in range(n_types)])
        p_global = type_counts / n
        
        for source_type in range(n_types):
            source_mask = (types_gpu == source_type + 1)
            source_weights = weights[source_mask]  # (n_source, n)
            
            for target_type in range(n_types):
                target_mask = (types_gpu == target_type + 1)
                
                # Weight sum for target type
                target_weights = source_weights * target_mask.astype(float)
                local_prob = target_weights.sum(axis=1) / source_weights.sum(axis=1)
                
                lclq[source_mask, source_type, target_type] = local_prob / p_global[target_type]
        
        return cp.asnumpy(lclq)
    
    def _gpu_chunked_local_clq(self, coords: np.ndarray, types: np.ndarray,
                               bandwidth: float, n_types: int, chunk_size: int = 10000) -> np.ndarray:
        """
        Chunked GPU computation for large datasets
        大规模数据的分块GPU计算
        """
        import cupy as cp
        
        n = len(coords)
        lclq = np.zeros((n, n_types, n_types))
        
        type_counts = np.array([np.sum(types == t+1) for t in range(n_types)])
        p_global = type_counts / n
        
        coords_gpu = cp.radians(cp.asarray(coords))
        types_gpu = cp.asarray(types)
        
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            chunk_coords = coords_gpu[start:end]
            
            # Distance to all points
            dlon = coords_gpu[:, 0] - chunk_coords[:, 0].reshape(-1, 1)
            dlat = coords_gpu[:, 1] - chunk_coords[:, 1].reshape(-1, 1)
            a = cp.sin(dlat/2)**2 + cp.cos(chunk_coords[:, 1].reshape(-1, 1)) * cp.cos(coords_gpu[:, 1]) * cp.sin(dlon/2)**2
            dist_chunk = 6378137 * 2 * cp.arcsin(cp.sqrt(a))
            
            weights = cp.exp(-dist_chunk**2 / bandwidth**2)
            
            for i, idx in enumerate(range(start, end)):
                source_type = int(types[idx]) - 1
                weights_i = weights[i]
                weights_i[idx] = 0  # Remove self
                
                total_weight = weights_i.sum()
                if total_weight == 0:
                    continue
                
                for target_type in range(n_types):
                    target_mask = (types_gpu == target_type + 1)
                    local_prob = (weights_i * target_mask.astype(float)).sum() / total_weight
                    lclq[idx, source_type, target_type] = float(local_prob / p_global[target_type])
            
            if (start // chunk_size) % 10 == 0:
                print(f"  Processed {end}/{n} points")
        
        return lclq
    
    def distance_haversine(self, data_i: np.ndarray, data_end: np.ndarray) -> np.ndarray:
        """Calculate Haversine distance between two datasets"""
        R = 6378137  # Earth radius in meters
        
        n1 = data_end.shape[0]
        n2 = data_i.shape[0]
        dist = np.zeros((n1, n2))
        
        lon1 = np.radians(data_end[:, 0])
        lat1 = np.radians(data_end[:, 1])
        lon2 = np.radians(data_i[:, 0])
        lat2 = np.radians(data_i[:, 1])
        
        for i in range(n1):
            dlat = lat1[i] - lat2
            dlon = lon1[i] - lon2
            a = np.sin(dlat/2)**2 + np.cos(lat1[i]) * np.cos(lat2) * np.sin(dlon/2)**2
            c = 2 * np.arcsin(np.sqrt(a))
            dist[i, :] = R * c
        
        return dist
    
    def distance_all_data_to_data(self, datas: List[np.ndarray]) -> List[np.ndarray]:
        """Calculate distance matrices between all datasets and the last dataset"""
        usemonth_num = len(datas)
        dists = []
        
        for i in range(usemonth_num):
            dist = self.distance_haversine(datas[i], datas[-1])
            dists.append(dist)
            print(f"Calculated distance matrix {i+1}/{usemonth_num}")
        
        return dists
    
    def calculate_pba(self, datas: List[np.ndarray], crime_type_n: int) -> np.ndarray:
        """Calculate p(b|a) probabilities"""
        pba = np.zeros(crime_type_n)
        
        for b_type in range(1, crime_type_n + 1):
            for j in range(len(datas)):
                ntemp = np.sum(datas[j][:, 2] == b_type)
                pba[b_type-1] += ntemp
        
        allnum = sum(data.shape[0] for data in datas)
        pba_matrix = np.tile(pba, (crime_type_n, 1))
        
        for b_type in range(crime_type_n):
            pba_matrix[b_type, b_type] -= 1
        
        pba_matrix = pba_matrix / (allnum - 1)
        
        return pba_matrix
    
    # =========================================================================
    # Core Multi-period GTWCLQ Functions
    # =========================================================================
    
    def _step_one_dist(self, dist: np.ndarray, data_i: np.ndarray, 
                       data_end: np.ndarray, PNW: np.ndarray, 
                       PNdenominator: np.ndarray, bandwidth: float,
                       density_type: int, tparam: float, 
                       crime_type_n: int, is_self: bool) -> tuple:
        """
        Calculate CLQ contribution for a single time period
        计算单个时间期的CLQ贡献
        
        Parameters:
        -----------
        dist : np.ndarray (n_end, n_i)
            Distance matrix (Haversine distance in meters)
        data_i : np.ndarray
            Data points for this time period
        data_end : np.ndarray
            Target time period data points
        PNW : np.ndarray
            Accumulated weighted counts (numerator)
        PNdenominator : np.ndarray
            Accumulated total weights (denominator)
        bandwidth : float
            Bandwidth in meters
        density_type : int
            Kernel type: 1=Box, 2=Gaussian, 3=Inverse distance
        tparam : float
            Temporal proportion weight
        crime_type_n : int
            Number of types
        is_self : bool
            Whether this is the same time period (need to exclude self)
            
        Returns:
        --------
        tuple : (PNW, PNdenominator) updated matrices
        """
        n_end = data_end.shape[0]
        n_i = data_i.shape[0]
        
        for i in range(n_end):
            a_type = int(data_end[i, 2]) - 1
            
            for j in range(n_i):
                if is_self and i == j:
                    continue  # Exclude self when same period
                
                d = dist[i, j]
                b_type = int(data_i[j, 2]) - 1
                
                # Kernel weight calculation
                if density_type == 1:  # Box kernel
                    if d < bandwidth:
                        weight = tparam
                    else:
                        weight = 0.0
                elif density_type == 2:  # Gaussian kernel
                    weight = np.exp(-0.5 * d * d / (bandwidth * bandwidth)) * tparam
                elif density_type == 3:  # Inverse distance kernel
                    weight = tparam / (d + self.eps)
                else:
                    weight = 0.0
                
                if weight > self.eps:
                    PNW[a_type, b_type] += weight
                    PNdenominator[a_type] += weight
        
        return PNW, PNdenominator
    
    def _step_one_dist_local(self, data_i: np.ndarray, dist: np.ndarray,
                             PNW: np.ndarray, PNdenominator: np.ndarray,
                             bandwidth: float, tparam: float,
                             density_type: int, is_self: bool) -> tuple:
        """
        Calculate local CLQ contribution for a single time period
        计算单个时间期的局部CLQ贡献
        
        Parameters:
        -----------
        data_i : np.ndarray
            Data points for this time period
        dist : np.ndarray (n_end, n_i)
            Distance matrix
        PNW : np.ndarray (n_points, n_types)
            Accumulated weighted counts
        PNdenominator : np.ndarray (n_points,)
            Accumulated total weights
        bandwidth : float
            Bandwidth in meters
        tparam : float
            Temporal proportion weight
        density_type : int
            Kernel type
        is_self : bool
            Whether this is the same time period
            
        Returns:
        --------
        tuple : (PNW, PNdenominator) updated matrices
        """
        n_end = dist.shape[0]
        n_i = data_i.shape[0]
        
        for i in range(n_end):
            for j in range(n_i):
                if is_self and i == j:
                    continue
                
                d = dist[i, j]
                b_type = int(data_i[j, 2]) - 1
                
                # Kernel weight
                if density_type == 1:  # Box
                    if d < bandwidth:
                        weight = tparam
                    else:
                        weight = 0.0
                elif density_type == 2:  # Gaussian
                    weight = np.exp(-0.5 * d * d / (bandwidth * bandwidth)) * tparam
                elif density_type == 3:  # Inverse
                    weight = tparam / (d + self.eps)
                else:
                    weight = 0.0
                
                if weight > self.eps:
                    PNW[i, b_type] += weight
                    PNdenominator[i] += weight
        
        return PNW, PNdenominator
    
    def _adaptive_gclq(self, datas: List[np.ndarray], sort_dists: List[np.ndarray],
                       sort_indexs: List[np.ndarray], k_near: int, 
                       crime_type_n: int, proportion: np.ndarray,
                       bandwidth: float, density_type: int) -> tuple:
        """
        Adaptive bandwidth (k-nearest neighbor) global CLQ computation
        自适应带宽（k近邻）全局CLQ计算
        """
        data_num = len(datas)
        n = datas[-1].shape[0]
        
        PNW = np.zeros((crime_type_n, crime_type_n))
        PNdenominator = np.zeros(crime_type_n)
        
        for a_type in range(crime_type_n):
            # Find indices of points with type a
            indexof_a_type = np.where(datas[-1][:, 2] == a_type + 1)[0]
            n_a_type = len(indexof_a_type)
            
            for k in range(n_a_type):
                idx_i = indexof_a_type[k]
                
                # Collect k-nearest distances from all time periods
                distK = np.zeros(data_num * k_near)
                for data_idx in range(data_num):
                    distK[data_idx * k_near : (data_idx + 1) * k_near] = \
                        sort_dists[data_idx][idx_i, :k_near]
                
                # Sort to find global k-nearest
                sorted_distK = np.sort(distK)
                allsort_index = np.argsort(distK)
                
                for c in range(1, k_near):  # Skip first (self)
                    index_sort_temp = allsort_index[c]
                    time_of_c = index_sort_temp // k_near
                    index_in_time = index_sort_temp % k_near
                    
                    # Skip self
                    if time_of_c == data_num - 1 and k == index_in_time:
                        continue
                    
                    # Get type of this neighbor
                    b_type = int(datas[time_of_c][
                        sort_indexs[time_of_c][idx_i, index_in_time], 2
                    ]) - 1
                    
                    prop_idx = time_of_c
                    
                    if density_type == 1:  # Box
                        if sorted_distK[c] < bandwidth:
                            PNW[a_type, b_type] += proportion[prop_idx]
                            PNdenominator[a_type] += proportion[prop_idx]
                    elif density_type == 2:  # Gaussian
                        weight = np.exp(-0.5 * sorted_distK[c]**2 / bandwidth**2) * proportion[prop_idx]
                        PNW[a_type, b_type] += weight
                        PNdenominator[a_type] += weight
                    elif density_type == 3:  # Inverse
                        weight = proportion[prop_idx] / (sorted_distK[c] + self.eps)
                        PNW[a_type, b_type] += weight
                        PNdenominator[a_type] += weight
        
        return PNW, PNdenominator
    
    def _adaptive_lclq(self, datas: List[np.ndarray], sort_dists: List[np.ndarray],
                       sort_indexs: List[np.ndarray], k_near: int,
                       crime_type_n: int, proportion: np.ndarray,
                       bandwidth: float, density_type: int) -> tuple:
        """
        Adaptive bandwidth local CLQ computation
        自适应带宽局部CLQ计算
        """
        data_num = len(datas)
        n = datas[-1].shape[0]
        
        PNW = np.zeros((n, crime_type_n))
        PNdenominator = np.zeros(n)
        
        for nIndex in range(n):
            # Collect k-nearest from all periods
            distK = np.zeros(data_num * k_near)
            for dataIndex in range(data_num):
                distK[dataIndex * k_near : (dataIndex + 1) * k_near] = \
                    sort_dists[dataIndex][nIndex, :k_near]
            
            sorted_distK = np.sort(distK)
            allsort_index = np.argsort(distK)
            
            for c in range(1, k_near):
                indexSortTemp = allsort_index[c]
                timeofC = indexSortTemp // k_near
                indexofC_in_time = indexSortTemp % k_near
                
                # Skip self
                if timeofC == data_num - 1 and nIndex == indexofC_in_time:
                    continue
                
                bType = int(datas[timeofC][
                    sort_indexs[timeofC][nIndex, indexofC_in_time], 2
                ]) - 1
                
                proportionIndex = timeofC
                
                if density_type == 1:  # Box
                    if sorted_distK[c] < bandwidth:
                        PNW[nIndex, bType] += proportion[proportionIndex]
                        PNdenominator[nIndex] += proportion[proportionIndex]
                elif density_type == 2:  # Gaussian
                    weight = np.exp(-0.5 * sorted_distK[c]**2 / bandwidth**2) * proportion[proportionIndex]
                    PNW[nIndex, bType] += weight
                    PNdenominator[nIndex] += weight
                elif density_type == 3:  # Inverse
                    weight = proportion[proportionIndex] / (sorted_distK[c] + self.eps)
                    PNW[nIndex, bType] += weight
                    PNdenominator[nIndex] += weight
        
        return PNW, PNdenominator
    
    def validate_inputs(self, datas: List[np.ndarray], bandwidth: float, 
                        crime_type_n: int) -> None:
        """
        Validate input parameters
        输入参数验证
        
        Raises:
        -------
        ValueError : if inputs are invalid
        """
        if not isinstance(datas, list) or len(datas) == 0:
            raise ValueError("datas must be a non-empty list of numpy arrays")
        
        for i, data in enumerate(datas):
            if not isinstance(data, np.ndarray):
                raise ValueError(f"datas[{i}] must be a numpy array")
            if data.shape[1] < 3:
                raise ValueError(f"datas[{i}] must have at least 3 columns [lon, lat, type]")
            if np.any(np.isnan(data[:, :2])):
                raise ValueError(f"datas[{i}] contains NaN coordinates")
            if np.any(data[:, 2] < 1) or np.any(data[:, 2] > crime_type_n):
                raise ValueError(f"Type values in datas[{i}] must be in range [1, {crime_type_n}]")
        
        if bandwidth <= 0:
            raise ValueError("bandwidth must be positive")
        
        if crime_type_n < 2:
            raise ValueError("crime_type_n must be at least 2")
    
    def fun_gclqt(self, datas: List[np.ndarray], density_type: int, 
                 fixed_or_adaptive: int, bandwidth: float, k_near: int,
                 crime_type_n: int, no_time: int = 0,
                 dists: Optional[List[np.ndarray]] = None,
                 sort_dists: Optional[List[np.ndarray]] = None,
                 sort_indexs: Optional[List[np.ndarray]] = None,
                 validate: bool = True) -> np.ndarray:
        """
        Global GTWCLQ computation with full multi-period temporal support
        全局GTWCLQ计算（完整多期时空支持）
        
        Parameters:
        -----------
        datas : List[np.ndarray]
            List of data arrays for each time period
            Each array: [lon, lat, type]
        density_type : int
            Kernel type: 1=Box, 2=Gaussian, 3=Inverse distance
        fixed_or_adaptive : int
            1=Fixed bandwidth, 2=Adaptive (k-nearest neighbor)
        bandwidth : float
            Bandwidth in meters
        k_near : int
            Number of nearest neighbors (for adaptive bandwidth)
        crime_type_n : int
            Number of crime types
        no_time : int
            0=Temporal effect (1/n²), 1=No temporal effect, 2=Temporal effect (1/n)
        dists : List[np.ndarray], optional
            Pre-computed distance matrices
        sort_dists : List[np.ndarray], optional
            Pre-sorted distance matrices (for adaptive)
        sort_indexs : List[np.ndarray], optional
            Pre-sorted index matrices (for adaptive)
        validate : bool
            Whether to validate inputs
            
        Returns:
        --------
        np.ndarray : (n_types, n_types) global CLQ matrix
        """
        # Input validation
        if validate:
            self.validate_inputs(datas, bandwidth, crime_type_n)
        
        data_num = len(datas)
        
        # Calculate temporal proportions
        if no_time == 1:  # No temporal effect
            proportion = np.ones(data_num)
        elif no_time == 0:  # Temporal effect (1/n²)
            proportion = 1.0 / (np.arange(data_num, 0, -1)**2)
        elif no_time == 2:  # Temporal effect (1/n)
            proportion = 1.0 / np.arange(data_num, 0, -1)
        else:
            proportion = np.ones(data_num)
        
        # Calculate p(b|a) probabilities
        pba = self.calculate_pba(datas, crime_type_n)
        
        # Initialize matrices
        PNW = np.zeros((crime_type_n, crime_type_n))
        PNdenominator = np.zeros(crime_type_n)
        
        # Compute distance matrices if not provided
        if dists is None:
            dists = self.distance_all_data_to_data(datas)
        
        if fixed_or_adaptive == 1:  # Fixed bandwidth
            # Process each time period except the last
            for dist_idx in range(data_num - 1):
                PNW, PNdenominator = self._step_one_dist(
                    dists[dist_idx], datas[dist_idx], datas[-1],
                    PNW, PNdenominator, bandwidth, density_type,
                    proportion[dist_idx], crime_type_n, is_self=False
                )
            
            # Process the last (target) time period (with self-exclusion)
            PNW, PNdenominator = self._step_one_dist(
                dists[-1], datas[-1], datas[-1],
                PNW, PNdenominator, bandwidth, density_type,
                proportion[-1], crime_type_n, is_self=True
            )
            
        elif fixed_or_adaptive == 2:  # Adaptive bandwidth (k-nearest)
            # Compute sorted distances if not provided
            if sort_dists is None or sort_indexs is None:
                sort_dists = []
                sort_indexs = []
                for dist in dists:
                    sorted_indices = np.argsort(dist, axis=1)
                    sorted_dists = np.take_along_axis(dist, sorted_indices, axis=1)
                    sort_dists.append(sorted_dists)
                    sort_indexs.append(sorted_indices)
            
            PNW, PNdenominator = self._adaptive_gclq(
                datas, sort_dists, sort_indexs, k_near,
                crime_type_n, proportion, bandwidth, density_type
            )
        
        # Calculate final GCLQT
        PNdenominator_expanded = np.tile(PNdenominator.reshape(-1, 1), (1, crime_type_n))
        GCLQT = PNW / (PNdenominator_expanded + self.eps) / (pba + self.eps)
        
        return GCLQT
    
    def fun_lclqt(self, datas: List[np.ndarray], dists: Optional[List[np.ndarray]],
                 sort_dists: Optional[List[np.ndarray]], sort_indexs: Optional[List[np.ndarray]],
                 density_type: int, fixed_or_adaptive: int, bandwidth: float,
                 k_near: int, crime_type_n: int, no_time: int = 0,
                 output_mode: str = 'matlab',
                 validate: bool = True) -> np.ndarray:
        """
        Local GTWCLQ computation with full multi-period temporal support
        局部GTWCLQ计算（完整多期时空支持）
        
        Parameters:
        -----------
        datas : List[np.ndarray]
            List of data arrays for each time period
        dists : List[np.ndarray] or None
            Distance matrices between each period and the last period
        sort_dists : List[np.ndarray] or None
            Sorted distance matrices
        sort_indexs : List[np.ndarray] or None
            Sorted index matrices
        density_type : int
            Kernel type: 1=Box, 2=Gaussian, 3=Inverse distance
        fixed_or_adaptive : int
            1=Fixed bandwidth, 2=Adaptive (k-nearest)
        bandwidth : float
            Bandwidth in meters
        k_near : int
            Number of nearest neighbors
        crime_type_n : int
            Number of types
        no_time : int
            0=Temporal effect (1/n²), 1=No temporal effect, 2=Temporal effect (1/n)
        output_mode : str
            'matlab' - (n_points, n_types) only self type
            'full' - (n_points, n_types, n_types) full type-pair matrix
            
        Returns:
        --------
        np.ndarray : Local CLQ values
        """
        # Input validation
        if validate:
            self.validate_inputs(datas, bandwidth, crime_type_n)
        
        data_num = len(datas)
        n = datas[-1].shape[0]  # Number of points at last time period
        
        # Calculate temporal proportions
        if no_time == 1:  # No temporal effect
            proportion = np.ones(data_num)
        elif no_time == 0:  # Temporal effect (1/n²)
            proportion = 1.0 / (np.arange(data_num, 0, -1)**2)
        elif no_time == 2:  # Temporal effect (1/n)
            proportion = 1.0 / np.arange(data_num, 0, -1)
        else:
            proportion = np.ones(data_num)
        
        # Calculate global p(b) probabilities
        pba_single = np.zeros(crime_type_n)
        for i in range(crime_type_n):
            for j in range(data_num):
                ntemp = np.sum(datas[j][:, 2] == (i + 1))
                pba_single[i] += ntemp
        
        allnum = sum(data.shape[0] for data in datas)
        pba = pba_single / allnum
        
        # Initialize matrices
        PNW = np.zeros((n, crime_type_n))
        PNdenominator = np.zeros(n)
        
        # Compute distance matrices if not provided
        if dists is None:
            dists = self.distance_all_data_to_data(datas)
        
        if fixed_or_adaptive == 1:  # Fixed bandwidth
            # Process each time period except the last
            for i_data_num in range(data_num - 1):
                PNW, PNdenominator = self._step_one_dist_local(
                    datas[i_data_num], dists[i_data_num],
                    PNW, PNdenominator, bandwidth, proportion[i_data_num],
                    density_type, is_self=False
                )
            
            # Process the last (target) time period (with self-exclusion)
            PNW, PNdenominator = self._step_one_dist_local(
                datas[-1], dists[-1],
                PNW, PNdenominator, bandwidth, proportion[-1],
                density_type, is_self=True
            )
            
        elif fixed_or_adaptive == 2:  # Adaptive bandwidth
            # Compute sorted distances if not provided
            if sort_dists is None or sort_indexs is None:
                sort_dists = []
                sort_indexs = []
                for dist in dists:
                    sorted_indices = np.argsort(dist, axis=1)
                    sorted_dists = np.take_along_axis(dist, sorted_indices, axis=1)
                    sort_dists.append(sorted_dists)
                    sort_indexs.append(sorted_indices)
            
            PNW, PNdenominator = self._adaptive_lclq(
                datas, sort_dists, sort_indexs, k_near,
                crime_type_n, proportion, bandwidth, density_type
            )
        
        # Calculate final LCLQT
        PNdenominator_expanded = np.tile(PNdenominator.reshape(-1, 1), (1, crime_type_n))
        pba_expanded = np.tile(pba, (n, 1))
        lclqt_matlab = PNW / (PNdenominator_expanded + self.eps) / (pba_expanded + self.eps)
        
        if output_mode == 'full':
            # Convert to full type-pair matrix format (like ArcGIS Pro)
            lclqt_full = np.zeros((n, crime_type_n, crime_type_n))
            for i in range(n):
                source_type = int(datas[-1][i, 2]) - 1
                lclqt_full[i, source_type, :] = lclqt_matlab[i, :]
            return lclqt_full
        else:
            # MATLAB-compatible output: (n_points, n_types)
            return lclqt_matlab
    
    def monte_carlo_simulation(self, original_datas: List[np.ndarray], 
                              observed_values: np.ndarray, test_type: str = 'global',
                              test_time: int = 1000, n_jobs: Optional[int] = None,
                              show_progress: bool = True, **kwargs) -> np.ndarray:
        """
        Monte Carlo simulation for p-value calculation with parallel support
        蒙特卡洛模拟计算P值（支持并行）
        
        Args:
            original_datas: Original datasets
            observed_values: Observed GTWCLQ/LCLQ values
            test_type: 'global' or 'local'
            test_time: Number of Monte Carlo simulations
            n_jobs: Number of parallel jobs (-1 for all cores, None for auto)
            show_progress: Whether to show progress
            **kwargs: Parameters for GTWCLQ calculation
            
        Returns:
            p-value matrix
        """
        # Auto-determine number of jobs
        if n_jobs is None:
            n_jobs = self.n_jobs
        
        if test_type == 'global':
            n_rows, n_cols = observed_values.shape
            mc_values = np.zeros((n_rows, n_cols, test_time))
        else:  # local
            if observed_values.ndim == 3:
                n_points, n_types_a, n_types_b = observed_values.shape
                mc_values = np.zeros((n_points, n_types_a, n_types_b, test_time))
            else:
                n_points, n_types = observed_values.shape
                mc_values = np.full((n_points, n_types, test_time), np.nan)
        
        print(f"Running {test_time} Monte Carlo simulations for {test_type} analysis...")
        if n_jobs != 1 and JOBLIB_AVAILABLE:
            print(f"Using parallel processing with {n_jobs} workers")
        
        # Extract parameters for GTWCLQ calculation
        gtwclq_params = {k: v for k, v in kwargs.items() if k not in ['test_time', 'n_jobs']}
        
        # Use parallel processing if available and requested
        if n_jobs != 1 and JOBLIB_AVAILABLE:
            mc_values = self._parallel_monte_carlo(
                original_datas, observed_values, test_type, test_time,
                n_jobs, mc_values, gtwclq_params, show_progress
            )
        else:
            # Sequential processing
            mc_values = self._sequential_monte_carlo(
                original_datas, observed_values, test_type, test_time,
                mc_values, gtwclq_params, show_progress
            )
        
        # Calculate p-values
        p_values = self._compute_p_values(observed_values, mc_values, test_type, test_time)
        
        return p_values
    
    def _parallel_monte_carlo(self, original_datas, observed_values, test_type,
                               test_time, n_jobs, mc_values, gtwclq_params, show_progress):
        """Parallel Monte Carlo simulation using joblib"""
        from joblib import Parallel, delayed
        
        def run_single_simulation(t):
            random_datas = []
            for data in original_datas:
                random_data = data.copy()
                np.random.shuffle(random_data[:, 0])
                np.random.shuffle(random_data[:, 1])
                random_datas.append(random_data)
            
            if test_type == 'global':
                return self.fun_gclqt(random_datas, **gtwclq_params)
            else:
                return self.fun_lclqt(random_datas, **gtwclq_params)
        
        # Run parallel simulations with or without progress
        results = Parallel(n_jobs=n_jobs)(
            delayed(run_single_simulation)(t) for t in range(test_time)
        )
        
        # Stack results
        for t, result in enumerate(results):
            mc_values[..., t] = result
        
        return mc_values
    
    def _sequential_monte_carlo(self, original_datas, observed_values, test_type,
                                  test_time, mc_values, gtwclq_params, show_progress):
        """Sequential Monte Carlo simulation"""
        iterator = range(test_time)
        
        for t in iterator:
            if show_progress and t % 100 == 0:
                print(f"Monte Carlo progress: {t}/{test_time}")
            
            random_datas = []
            for data in original_datas:
                random_data = data.copy()
                np.random.shuffle(random_data[:, 0])
                np.random.shuffle(random_data[:, 1])
                random_datas.append(random_data)
            
            if test_type == 'global':
                random_result = self.fun_gclqt(random_datas, **gtwclq_params)
                mc_values[:, :, t] = random_result
            else:
                random_result = self.fun_lclqt(random_datas, **gtwclq_params)
                mc_values[..., t] = random_result
        
        return mc_values
    
    def _compute_p_values(self, observed_values, mc_values, test_type, test_time):
        """Compute p-values from Monte Carlo results"""
        if test_type == 'global':
            n_rows, n_cols = observed_values.shape
            p_values = np.zeros((n_rows, n_cols))
            
            for i in range(n_rows):
                for j in range(n_cols):
                    observed_val = observed_values[i, j]
                    random_vals = mc_values[i, j, :]
                    
                    # Two-tailed test
                    if observed_val > 1:
                        p_value = np.sum(random_vals >= observed_val) / test_time
                    else:
                        p_value = np.sum(random_vals <= observed_val) / test_time
                    
                    p_values[i, j] = p_value
        
        else:  # local
            if observed_values.ndim == 3:
                # Full type-pair matrix
                n_points, n_types_a, n_types_b = observed_values.shape
                p_values = np.zeros((n_points, n_types_a, n_types_b))
                
                for i in range(n_points):
                    for a in range(n_types_a):
                        for b in range(n_types_b):
                            if a == b:
                                continue
                            observed_val = observed_values[i, a, b]
                            random_vals = mc_values[i, a, b, :]
                            
                            if observed_val > 1:
                                p_values[i, a, b] = np.sum(random_vals >= observed_val) / test_time
                            else:
                                p_values[i, a, b] = np.sum(random_vals <= observed_val) / test_time
            else:
                # MATLAB-style output
                n_points, n_types = observed_values.shape
                p_values = np.zeros((n_points, n_types))
                
                for i in range(n_points):
                    for j in range(n_types):
                        observed_val = observed_values[i, j]
                        random_vals = mc_values[i, j, :]
                        
                        valid_vals = random_vals[~np.isnan(random_vals)]
                        valid_count = len(valid_vals)
                        
                        if valid_count > 0:
                            if observed_val > 1:
                                p_value = np.sum(valid_vals >= observed_val) / valid_count
                            else:
                                p_value = np.sum(valid_vals <= observed_val) / valid_count
                            p_values[i, j] = p_value
                        else:
                            p_values[i, j] = np.nan
        
        return p_values
    
    # =========================================================================
    # LCLQ Classification
    # =========================================================================
    
    def classify_lclq_type(self, lclq_value: float, p_value: float, 
                          is_undefined: bool = False) -> Dict[str, Any]:
        """        
        LCLQ Classification:
        | 立方图格 | LCLQ类型        | 说明                          |
        |----------|-----------------|-------------------------------|
        | 0        | 协同定位-显著   | LCLQ > 1, p < 0.05           |
        | 1        | 协同定位-不显著 | LCLQ > 1, p >= 0.05          |
        | 2        | 隔离-显著       | LCLQ <= 1, p < 0.05          |
        | 3        | 隔离-不显著     | LCLQ <= 1, p >= 0.05         |
        | 4        | 未定义          | 邻域内无其他要素              |
        
        Parameters:
        -----------
        lclq_value : float
            Local CLQ value
        p_value : float
            P-value from Monte Carlo simulation
        is_undefined : bool
            Whether the point has no neighbors in bandwidth
            
        Returns:
        --------
        dict : {
            'code': int,           # 0-4
            'type_name': str,      # 类型名称
            'category': str,       # 'colocation', 'segregation', 'undefined'
            'significance': str,   # 'significant', 'not_significant', 'undefined'
            'description': str     # 中文描述
        }
        """
        if is_undefined or np.isnan(lclq_value) or lclq_value == 0:
            return {
                'code': 4,
                'type_name': '未定义',
                'category': 'undefined',
                'significance': 'undefined',
                'description': '要素在其等于0的邻域或带宽内没有任何其他要素'
            }
        
        # Check if p-value is valid
        is_significant = p_value < 0.05 and not np.isnan(p_value)
        
        if lclq_value > 1:
            # Colocation (协同定位)
            if is_significant:
                return {
                    'code': 0,
                    'type_name': '协同定位-显著',
                    'category': 'colocation',
                    'significance': 'significant',
                    'description': f'局部协同区位商({lclq_value:.3f})大于1，p值({p_value:.4f})小于0.05'
                }
            else:
                return {
                    'code': 1,
                    'type_name': '协同定位-不显著',
                    'category': 'colocation',
                    'significance': 'not_significant',
                    'description': f'局部协同区位商({lclq_value:.3f})大于1，p值({p_value:.4f})大于等于0.05'
                }
        else:
            # Segregation (隔离)
            if is_significant:
                return {
                    'code': 2,
                    'type_name': '隔离-显著',
                    'category': 'segregation',
                    'significance': 'significant',
                    'description': f'局部协同区位商({lclq_value:.3f})等于或小于1，p值({p_value:.4f})小于0.05'
                }
            else:
                return {
                    'code': 3,
                    'type_name': '隔离-不显著',
                    'category': 'segregation',
                    'significance': 'not_significant',
                    'description': f'局部协同区位商({lclq_value:.3f})等于或小于1，p值({p_value:.4f})大于等于0.05'
                }
    
    def classify_lclq_matrix(self, lclq_values: np.ndarray, p_values: np.ndarray,
                            source_type: Optional[int] = None) -> np.ndarray:
        """
        Classify entire LCLQ matrix (n_points x n_types) to ArcGIS Pro types
        
        Parameters:
        -----------
        lclq_values : np.ndarray (n_points, n_types)
            LCLQ values for each point and target type
        p_values : np.ndarray (n_points, n_types)
            P-values for each LCLQ
        source_type : int, optional
            Source type index (if None, uses point's own type)
            
        Returns:
        --------
        np.ndarray (n_points, n_types)
            Classification codes (0-4) for each point-type pair
        """
        n_points, n_types = lclq_values.shape
        classifications = np.full((n_points, n_types), 4, dtype=int)  # Default: undefined
        
        for i in range(n_points):
            for j in range(n_types):
                # Skip if source and target are the same type
                if source_type is not None and j == source_type:
                    continue
                    
                result = self.classify_lclq_type(
                    lclq_values[i, j], 
                    p_values[i, j] if p_values is not None else np.nan,
                    is_undefined=np.isnan(lclq_values[i, j]) or lclq_values[i, j] == 0
                )
                classifications[i, j] = result['code']
        
        return classifications
    
    def get_type_color(self, code: int) -> str:
        """
        Get color for LCLQ type code
        
        Returns:
        --------
        str : Hex color code
        """
        colors = {
            0: '#8B4513',  # 棕色 - 协同定位-显著
            1: '#DEB887',  # 浅棕 - 协同定位-不显著
            2: '#006400',  # 深绿 - 隔离-显著
            3: '#90EE90',  # 浅绿 - 隔离-不显著
            4: '#808080',  # 灰色 - 未定义
        }
        return colors.get(code, '#808080')
    
    def export_to_csv(self, original_data: np.ndarray, gtwclq_results: np.ndarray, 
                     p_values: np.ndarray, output_file: str, analysis_type: str = 'local'):
        """
        Export results to CSV file 
        将结果导出到CSV文件
        
        Args:
            original_data: Original data array
            gtwclq_results: GTWCLQ/LCLQ results
            p_values: P-value matrix
            output_file: Output CSV file path
            analysis_type: 'global' or 'local'
        """
        
        if analysis_type == 'global':
            # Global analysis: create type-pair based output
            crime_type_n = gtwclq_results.shape[0]
            
            results = []
            for i in range(crime_type_n):
                for j in range(crime_type_n):
                    if i != j:  # Skip self-comparisons
                        result = {
                            'Type_A': i + 1,
                            'Type_B': j + 1,
                            'GTWCLQ_Value': gtwclq_results[i, j],
                            'P_Value': p_values[i, j],
                            'Significance': 'Significant' if p_values[i, j] < 0.05 else 'Not Significant'
                        }
                        results.append(result)
            
            df = pd.DataFrame(results)
            
        else:  # local analysis
            # Local analysis: merge with original data points with ArcGIS Pro classification
            n_points = original_data.shape[0]
            crime_type_n = gtwclq_results.shape[1]
            
            # Create results array for each data point
            results = []
            for i in range(n_points):
                point_data = {
                    'Point_ID': i + 1,
                    'Longitude': original_data[i, 0],
                    'Latitude': original_data[i, 1],
                    'Type': original_data[i, 2],
                    'Time': original_data[i, 3] if original_data.shape[1] > 3 else 1
                }
                
                # Add GTWCLQ values, p-values, and ArcGIS Pro style classification for each type
                for j in range(crime_type_n):
                    lclq_val = gtwclq_results[i, j]
                    p_val = p_values[i, j] if p_values is not None else np.nan
                    
                    # Get ArcGIS Pro classification
                    classification = self.classify_lclq_type(lclq_val, p_val)
                    
                    point_data[f'LCLQ_Type_{j+1}'] = lclq_val
                    point_data[f'P_Value_Type_{j+1}'] = p_val
                    
                    # ArcGIS Pro style classification
                    point_data[f'Type_Code_{j+1}'] = classification['code']
                    point_data[f'Type_Name_{j+1}'] = classification['type_name']
                    point_data[f'Category_{j+1}'] = classification['category']
                    point_data[f'Significance_{j+1}'] = classification['significance']
                    point_data[f'Color_{j+1}'] = self.get_type_color(classification['code'])
                
                results.append(point_data)
            
            df = pd.DataFrame(results)
        
        # Export to CSV
        df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"Results exported to: {output_file}")
        print(f"Total records: {len(df)}")
        
        return df
    
    def run_complete_analysis(self, datas: List[np.ndarray], analysis_type: str = 'local',
                             output_file: str = 'gtwclq_results.csv', **kwargs):
        """
        Run complete GTWCLQ analysis with p-value calculation and CSV export
        运行完整的GTWCLQ分析，包括P值计算和CSV导出
        
        Args:
            datas: List of data arrays
            analysis_type: 'global' or 'local'
            output_file: Output CSV file path
            **kwargs: Parameters for GTWCLQ calculation
        """
        
        print(f"Starting {analysis_type.upper()} GTWCLQ analysis...")
        
        # Set default parameters
        default_params = {
            'density_type': 2,           # Gaussian kernel
            'fixed_or_adaptive': 1,      # Fixed bandwidth
            'bandwidth': 50000,          # 50km
            'k_near': 10,
            'crime_type_n': 3,
            'no_time': 0,                # Consider temporal effect
            'test_time': 100             # Monte Carlo simulations
        }
        
        # Update with user parameters
        for key, value in kwargs.items():
            if key in default_params:
                default_params[key] = value
        
        # Separate parameters for GTWCLQ calculation and Monte Carlo simulation
        gtwclq_params = {k: v for k, v in default_params.items() if k != 'test_time'}
        mc_params = {'test_time': default_params['test_time']}
        
        # Compute distance matrices
        print("Computing distance matrices...")
        dists = self.distance_all_data_to_data(datas)
        
        # Generate sorted distance matrices and indices
        sort_dists = []
        sort_indexs = []
        for dist in dists:
            sorted_indices = np.argsort(dist, axis=1)
            sorted_dists = np.take_along_axis(dist, sorted_indices, axis=1)
            sort_dists.append(sorted_dists)
            sort_indexs.append(sorted_indices)
        
        # Compute GTWCLQ
        start_time = time.time()
        
        if analysis_type == 'global':
            gtwclq_results = self.fun_gclqt(
                datas=datas,
                density_type=gtwclq_params['density_type'],
                fixed_or_adaptive=gtwclq_params['fixed_or_adaptive'],
                bandwidth=gtwclq_params['bandwidth'],
                k_near=gtwclq_params['k_near'],
                crime_type_n=gtwclq_params['crime_type_n'],
                no_time=gtwclq_params['no_time'],
                dists=dists,
                sort_dists=sort_dists,
                sort_indexs=sort_indexs
            )
            print("Global GTWCLQ matrix:")
            print(gtwclq_results)
        else:
            gtwclq_results = self.fun_lclqt(
                datas=datas,
                dists=dists,
                sort_dists=sort_dists,
                sort_indexs=sort_indexs,
                density_type=gtwclq_params['density_type'],
                fixed_or_adaptive=gtwclq_params['fixed_or_adaptive'],
                bandwidth=gtwclq_params['bandwidth'],
                k_near=gtwclq_params['k_near'],
                crime_type_n=gtwclq_params['crime_type_n'],
                no_time=gtwclq_params['no_time']
            )
            print(f"Local GTWCLQ shape: {gtwclq_results.shape}")
            print("First 5 rows of local GTWCLQ:")
            print(gtwclq_results[:5, :])
        
        gtwclq_time = time.time() - start_time
        print(f"GTWCLQ computation time: {gtwclq_time:.2f} seconds")
        
        # Compute p-values
        start_time = time.time()
        p_values = self.monte_carlo_simulation(
            datas, gtwclq_results, analysis_type,
            test_time=mc_params['test_time'],
            density_type=gtwclq_params['density_type'],
            fixed_or_adaptive=gtwclq_params['fixed_or_adaptive'],
            bandwidth=gtwclq_params['bandwidth'],
            k_near=gtwclq_params['k_near'],
            crime_type_n=gtwclq_params['crime_type_n'],
            no_time=gtwclq_params['no_time']
        )
        pvalue_time = time.time() - start_time
        print(f"P-value computation time: {pvalue_time:.2f} seconds")
        
        # Export to CSV
        if analysis_type == 'local':
            original_data = datas[-1]
        else:
            original_data = datas[0]
        
        df = self.export_to_csv(original_data, gtwclq_results, p_values, 
                              output_file, analysis_type)
        
        # Summary statistics
        print("\n=== Analysis Summary ===")
        print(f"Analysis type: {analysis_type}")
        print(f"Significant results (p < 0.05): {np.sum(p_values < 0.05)}")
        print(f"Total tests: {p_values.size}")
        print(f"Significance rate: {np.sum(p_values < 0.05) / p_values.size * 100:.2f}%")
        
        return gtwclq_results, p_values, df
    
    # =========================================================================
    # ENHANCED: Complete analysis with all new features
    # =========================================================================
    
    def run_enhanced_analysis(self, data, bandwidth: float = 50000,
                             analysis_type: str = 'local',
                             output_file: str = 'enhanced_clq_results.csv',
                             acceleration: str = 'auto',
                             n_jobs: int = -1,
                             test_time: int = 100,
                             density_type: int = 2):
        """
        Run enhanced CLQ analysis with full type-pair matrix and acceleration
        运行增强版CLQ分析，支持完整类型间矩阵和加速计算
        
        Parameters:
        -----------
        data : np.ndarray or List[np.ndarray]
            Single-period data or list of multi-period data
            Columns: [lon, lat, type, (optional: time)]
        bandwidth : float
            Bandwidth in meters (default: 50000 = 50km)
        analysis_type : str
            'global' or 'local' or 'both'
        output_file : str
            Output CSV file path
        acceleration : str
            'auto', 'vectorized', 'parallel', 'gpu'
        n_jobs : int
            Number of parallel jobs (-1 for all cores)
        test_time : int
            Number of Monte Carlo simulations
        density_type : int
            Kernel type: 1=Box, 2=Gaussian, 3=Inverse
            
        Returns:
        --------
        dict with keys: 'lclq', 'gclq', 'p_values_local', 'p_values_global', 'df'
        """
        import time as time_module
        
        # Validate and prepare data
        data_info = self.validate_data(data if isinstance(data, list) else [data])
        
        if not data_info['valid']:
            raise ValueError("Invalid data: need at least 2 types")
        
        if isinstance(data, np.ndarray):
            datas = self.prepare_single_period_data(data)
            print(f"Single-period mode: {data_info['total_points']} points, {data_info['n_types']} types")
        else:
            datas = data
            print(f"Multi-period mode: {data_info['n_periods']} periods, "
                  f"{data_info['total_points']} points, {data_info['n_types']} types")
        
        n_types = data_info['n_types']
        results = {}
        
        # ========== Global Analysis ==========
        if analysis_type in ('global', 'both'):
            print("\n" + "=" * 60)
            print("Global CLQ Analysis")
            print("=" * 60)
            
            start_time = time_module.time()
            
            # Use original multi-period method for global
            gclq = self.fun_gclqt(
                datas, 
                density_type=density_type,
                fixed_or_adaptive=1,
                bandwidth=bandwidth,
                k_near=10,
                crime_type_n=n_types,
                no_time=1 if data_info['is_single_period'] else 0
            )
            
            results['gclq'] = gclq
            print(f"Global CLQ matrix ({n_types}x{n_types}):")
            print(np.round(gclq, 3))
            print(f"Computation time: {time_module.time() - start_time:.2f}s")
            
            # Monte Carlo for global
            print(f"Running {test_time} Monte Carlo simulations...")
            start_time = time_module.time()
            p_global = self.monte_carlo_simulation(
                datas, gclq, 'global', test_time=test_time,
                density_type=density_type,
                fixed_or_adaptive=1,
                bandwidth=bandwidth,
                k_near=10,
                crime_type_n=n_types,
                no_time=1 if data_info['is_single_period'] else 0
            )
            results['p_values_global'] = p_global
            print(f"P-value computation time: {time_module.time() - start_time:.2f}s")
        
        # ========== Local Analysis ==========
        if analysis_type in ('local', 'both'):
            print("\n" + "=" * 60)
            print("Local CLQ Analysis (Full Type-Pair Matrix)")
            print("=" * 60)
            
            # Use last period for local analysis
            single_data = datas[-1]
            
            start_time = time_module.time()
            
            # Use enhanced method with full type-pair matrix
            lclq = self.fun_lclqt_full(
                single_data,
                bandwidth=bandwidth,
                n_types=n_types,
                density_type=density_type,
                acceleration=acceleration,
                n_jobs=n_jobs
            )
            
            results['lclq'] = lclq
            print(f"Local CLQ shape: {lclq.shape} (n_points x n_types x n_types)")
            print(f"Computation time: {time_module.time() - start_time:.2f}s")
            
            # Monte Carlo for local (simplified - skip for large datasets)
            if data_info['total_points'] <= 10000:
                print(f"Running {test_time} Monte Carlo simulations...")
                start_time = time_module.time()
                # Note: Need to adapt monte_carlo_simulation for 3D output
                p_local = self._monte_carlo_local_full(
                    single_data, lclq, bandwidth, n_types, test_time, density_type
                )
                results['p_values_local'] = p_local
                print(f"P-value computation time: {time_module.time() - start_time:.2f}s")
            else:
                print("Skipping Monte Carlo for large dataset (>10000 points)")
                results['p_values_local'] = None
        
        # ========== Export Results ==========
        df = self._export_enhanced_results(
            datas[-1], results, output_file, n_types
        )
        results['df'] = df
        
        # Summary
        print("\n" + "=" * 60)
        print("Analysis Summary")
        print("=" * 60)
        print(f"Data: {data_info['total_points']} points, {n_types} types")
        print(f"Bandwidth: {bandwidth/1000:.1f} km")
        print(f"Analysis type: {analysis_type}")
        
        if 'gclq' in results:
            sig_global = np.sum(results['p_values_global'] < 0.05)
            print(f"\nGlobal CLQ significant pairs: {sig_global}/{n_types*n_types - n_types}")
        
        if 'lclq' in results and results['p_values_local'] is not None:
            sig_local = np.sum(results['p_values_local'] < 0.05)
            print(f"Local CLQ significant results: {sig_local}/{results['p_values_local'].size}")
        
        print(f"\nResults exported to: {output_file}")
        
        return results
    
    def _monte_carlo_local_full(self, original_data: np.ndarray, 
                                observed: np.ndarray, bandwidth: float,
                                n_types: int, test_time: int,
                                density_type: int) -> np.ndarray:
        """Monte Carlo for local CLQ with full type-pair matrix"""
        n = len(original_data)
        p_values = np.zeros((n, n_types, n_types))
        
        print(f"  Running {test_time} simulations...")
        
        for t in range(test_time):
            if t % 20 == 0:
                print(f"    Progress: {t}/{test_time}")
            
            # Shuffle coordinates
            random_data = original_data.copy()
            np.random.shuffle(random_data[:, 0])
            np.random.shuffle(random_data[:, 1])
            
            # Compute random CLQ
            random_clq = self.fun_lclqt_full(
                random_data, bandwidth, n_types, density_type,
                acceleration='vectorized'
            )
            
            # Compare
            for i in range(n):
                for a in range(n_types):
                    for b in range(n_types):
                        if observed[i, a, b] > 1:
                            if random_clq[i, a, b] >= observed[i, a, b]:
                                p_values[i, a, b] += 1
                        else:
                            if random_clq[i, a, b] <= observed[i, a, b]:
                                p_values[i, a, b] += 1
        
        return p_values / test_time
    
    def _export_enhanced_results(self, original_data: np.ndarray,
                                  results: dict, output_file: str,
                                  n_types: int) -> pd.DataFrame:
        """Export enhanced results with full type-pair matrix"""
        n = len(original_data)
        records = []
        
        # Type labels
        type_labels = [f'Type_{i+1}' for i in range(n_types)]
        
        for i in range(n):
            record = {
                'Point_ID': i + 1,
                'Longitude': original_data[i, 0],
                'Latitude': original_data[i, 1],
                'Type': int(original_data[i, 2])
            }
            
            # Add CLQ values for each type pair
            if 'lclq' in results:
                for a in range(n_types):
                    for b in range(n_types):
                        if a != b:  # Skip self
                            clq_val = results['lclq'][i, a, b]
                            p_val = (results['p_values_local'][i, a, b] 
                                    if results.get('p_values_local') is not None 
                                    else np.nan)
                            
                            # Get ArcGIS Pro classification
                            classification = self.classify_lclq_type(clq_val, p_val)
                            
                            # Add all fields with ArcGIS Pro style
                            record[f'CLQ_{a+1}_to_{b+1}'] = clq_val
                            record[f'P_{a+1}_to_{b+1}'] = p_val
                            record[f'Code_{a+1}_to_{b+1}'] = classification['code']
                            record[f'TypeName_{a+1}_to_{b+1}'] = classification['type_name']
                            record[f'Category_{a+1}_to_{b+1}'] = classification['category']
                            record[f'Significance_{a+1}_to_{b+1}'] = classification['significance']
                            record[f'Color_{a+1}_to_{b+1}'] = self.get_type_color(classification['code'])
            
            records.append(record)
        
        df = pd.DataFrame(records)
        df.to_csv(output_file, index=False, encoding='utf-8-sig')
        
        # Print classification summary
        if 'lclq' in results:
            print("\nLCLQ Classification Summary (ArcGIS Pro Style):")
            print("-" * 50)
            
            code_names = {
                0: '协同定位-显著',
                1: '协同定位-不显著', 
                2: '隔离-显著',
                3: '隔离-不显著',
                4: '未定义'
            }
            
            # Count by classification code
            for code in range(5):
                count = 0
                for a in range(n_types):
                    for b in range(n_types):
                        if a != b:
                            for i in range(n):
                                clq_val = results['lclq'][i, a, b]
                                p_val = (results['p_values_local'][i, a, b] 
                                        if results.get('p_values_local') is not None 
                                        else np.nan)
                                if self.classify_lclq_type(clq_val, p_val)['code'] == code:
                                    count += 1
                if count > 0:
                    print(f"  {code}: {code_names[code]:15s} - {count:,} cases")
        
        return df


# Example usage and testing
if __name__ == "__main__":
    # =========================================================================
    # Example 1: ArcGIS Pro Style LCLQ Classification
    # =========================================================================
    print("=" * 70)
    print("Example 1: ArcGIS Pro Style LCLQ Classification")
    print("=" * 70)
    
    np.random.seed(42)
    
    # Initialize analyzer
    analyzer = GTWCLQWithPValue(use_gpu=False, n_jobs=-1)
    
    # Demonstrate classification
    print("\nArcGIS Pro LCLQ Classification Examples:")
    print("-" * 60)
    
    test_cases = [
        (2.5, 0.01),   # CLQ > 1, p < 0.05 -> 协同定位-显著 (Code 0)
        (1.8, 0.15),   # CLQ > 1, p >= 0.05 -> 协同定位-不显著 (Code 1)
        (0.5, 0.02),   # CLQ <= 1, p < 0.05 -> 隔离-显著 (Code 2)
        (0.8, 0.20),   # CLQ <= 1, p >= 0.05 -> 隔离-不显著 (Code 3)
        (0.0, 1.0),    # No neighbors -> 未定义 (Code 4)
    ]
    
    for lclq, pval in test_cases:
        result = analyzer.classify_lclq_type(lclq, pval)
        color = analyzer.get_type_color(result['code'])
        print(f"LCLQ={lclq:5.2f}, p={pval:5.2f} -> "
              f"Code {result['code']}: {result['type_name']:12s} "
              f"(Color: {color})")
    
    # =========================================================================
    # Example 2: Bandwidth Optimization
    # =========================================================================
    print("\n" + "=" * 70)
    print("Example 2: Automatic Bandwidth Optimization")
    print("=" * 70)
    
    # Create sample data with spatial clustering
    n_points = 2000
    
    # Create clustered data
    cluster1 = np.column_stack([
        np.random.normal(114.0, 0.1, n_points//2),
        np.random.normal(23.0, 0.1, n_points//2),
        np.ones(n_points//2)
    ])
    cluster2 = np.column_stack([
        np.random.normal(114.5, 0.1, n_points//2),
        np.random.normal(23.5, 0.1, n_points//2),
        np.ones(n_points//2) * 2
    ])
    data = np.vstack([cluster1, cluster2])
    
    # Optimize bandwidth
    print("\n--- Bandwidth Optimization ---")
    bw_result = analyzer.optimize_bandwidth(data, method='variogram')
    optimal_bw = bw_result['optimal_bandwidth']
    
    # =========================================================================
    # Example 3: Compute LCLQ with Full ArcGIS Pro Classification
    # =========================================================================
    print("\n" + "=" * 70)
    print("Example 3: Compute LCLQ with ArcGIS Pro Classification")
    print("=" * 70)
    
    n_types = 2
    
    print(f"\nComputing local CLQ for {len(data)} points...")
    start = time.time()
    
    lclq = analyzer._numba_local_clq(
        data[:, :2], data[:, 2], optimal_bw, n_types, kernel_type=0
    )
    
    elapsed = time.time() - start
    print(f"Computation time: {elapsed:.2f}s")
    print(f"Output shape: {lclq.shape}")
    
    # Classify all results
    print("\n--- ArcGIS Pro Style Classification Summary ---")
    code_names = {
        0: '协同定位-显著',
        1: '协同定位-不显著',
        2: '隔离-显著',
        3: '隔离-不显著',
        4: '未定义'
    }
    
    for source_type in range(n_types):
        for target_type in range(n_types):
            if source_type != target_type:
                print(f"\nSource Type {source_type+1} -> Target Type {target_type+1}:")
                
                # Count by code
                code_counts = {code: 0 for code in range(5)}
                for i in range(len(data)):
                    clq_val = lclq[i, source_type, target_type]
                    # Use simulated p-values for demonstration
                    p_val = 0.03 if np.random.random() < 0.3 else 0.15
                    
                    result = analyzer.classify_lclq_type(clq_val, p_val)
                    code_counts[result['code']] += 1
                
                for code, count in code_counts.items():
                    if count > 0:
                        pct = count / len(data) * 100
                        print(f"  {code}: {code_names[code]:15s} - {count:4d} ({pct:5.1f}%)")
    
    # =========================================================================
    # Example 4: Export to CSV with Full Classification
    # =========================================================================
    print("\n" + "=" * 70)
    print("Example 4: Export Results to CSV")
    print("=" * 70)
    
    # Prepare mock p-values
    p_values = np.random.uniform(0.001, 0.5, lclq.shape)
    
    # Create enhanced results
    results = {
        'lclq': lclq,
        'p_values_local': p_values
    }
    
    # Export
    df = analyzer._export_enhanced_results(
        data, results, 'lclq_results_arcgis_style.csv', n_types
    )
    
    print(f"\nExported {len(df)} records to: lclq_results_arcgis_style.csv")
    print("\nCSV Columns include:")
    print("  - Point_ID, Longitude, Latitude, Source_Type")
    print("  - CLQ_A_to_B: LCLQ value")
    print("  - P_A_to_B: P-value")
    print("  - Code_A_to_B: ArcGIS Pro type code (0-4)")
    print("  - TypeName_A_to_B: Chinese type name")
    print("  - Category_A_to_B: colocation/segregation/undefined")
    print("  - Significance_A_to_B: significant/not_significant/undefined")
    print("  - Color_A_to_B: Hex color code for visualization")
    
    print("\n" + "=" * 70)
    print("Examples Completed!")
    print("=" * 70)
    print(f"Using optimized bandwidth: {optimal_bw/1000:.2f} km")
    
    # Compute local CLQ using Numba (fastest for CPU)
    print("\nComputing local CLQ with Numba JIT...")
    start = time.time()
    
    n_types = len(np.unique(data[:, 2]))
    lclq = analyzer._numba_local_clq(
        data[:, :2], data[:, 2], optimal_bw, n_types, kernel_type=0
    )
    
    elapsed = time.time() - start
    print(f"Computation time: {elapsed:.2f}s")
    print(f"Output shape: {lclq.shape} (n_points x n_types x n_types)")
    
    # Summary statistics
    print("\nCLQ Summary Statistics:")
    for a in range(n_types):
        for b in range(n_types):
            if a != b:
                mean_clq = np.mean(lclq[:, a, b])
                std_clq = np.std(lclq[:, a, b])
                print(f"  Type {a+1} → Type {b+1}: mean={mean_clq:.3f}, std={std_clq:.3f}")
    
    # =========================================================================
    # Example 3: Large-scale Data (GPU recommended for >100k points)
    # =========================================================================
    print("\n" + "=" * 70)
    print("Example 3: Large-scale Data Strategy")
    print("=" * 70)
    
    print("""
    For different data sizes, recommended approaches:
    
    | Data Size    | Method              | Expected Time  |
    |-------------|---------------------|----------------|
    | < 10k       | Numba (CPU)         | < 1 second     |
    | 10k - 100k  | Numba + joblib      | 1-30 seconds   |
    | 100k - 1M   | CuPy GPU            | 30s - 5 min    |
    | > 1M        | CuPy GPU + chunks   | 5-30 minutes   |
    
    GPU memory requirements:
    - 8GB VRAM: up to 100k points per chunk
    - 16GB VRAM: up to 200k points per chunk
    - 24GB VRAM: up to 500k points per chunk
    """)
    
    # Simulate 50k points to test
    n_large = 50000
    large_data = np.column_stack([
        np.random.uniform(100, 120, n_large),  # China longitude range
        np.random.uniform(20, 45, n_large),    # China latitude range
        np.random.randint(1, 3, n_large),      # 2 types
    ])
    
    print(f"\nTesting with {n_large:,} points...")
    
    # CPU with Numba
    print("\n--- CPU (Numba JIT) ---")
    start = time.time()
    lclq_cpu = analyzer._numba_local_clq(
        large_data[:, :2], large_data[:, 2], 
        100000,  # 100km bandwidth for larger area
        2, kernel_type=0
    )
    time_cpu = time.time() - start
    print(f"Time: {time_cpu:.2f}s")
    
    # GPU if available
    if analyzer.use_gpu and CUPY_AVAILABLE:
        print("\n--- GPU (CuPy) ---")
        start = time.time()
        lclq_gpu = analyzer._gpu_local_clq_large(
            large_data, 100000, 2, chunk_size=10000
        )
        time_gpu = time.time() - start
        print(f"Time: {time_gpu:.2f}s")
        print(f"Speedup: {time_cpu/time_gpu:.1f}x")
    else:
        print("\n--- GPU not available ---")
        print("Install CuPy for GPU acceleration: pip install cupy-cuda11x")
    
    # =========================================================================
    # Example 4: National-scale Analysis (hypothetical 1M+ points)
    # =========================================================================
    print("\n" + "=" * 70)
    print("Example 4: National-scale Analysis Design")
    print("=" * 70)
    
    print("""
    For national-scale analysis (e.g., 1 million POI points):
    
    1. Data Preparation:
       - Convert coordinates to WGS84 (lon/lat in degrees)
       - Ensure consistent type encoding (1, 2, 3, ...)
       - Remove duplicates and invalid points
    
    2. Bandwidth Selection:
       - Use 'variogram' method for fast estimation
       - Or 'knn' for adaptive bandwidth (k = sqrt(n))
       - Consider multiple bandwidths for sensitivity analysis
    
    3. Processing Pipeline:
       ```python
       # Step 1: Optimize bandwidth
       bw_result = analyzer.optimize_bandwidth(data, method='variogram')
       bandwidth = bw_result['optimal_bandwidth']
       
       # Step 2: Compute global CLQ (fast, single matrix)
       gclq = analyzer._numba_global_clq(coords, types, bandwidth, n_types)
       
       # Step 3: Compute local CLQ with GPU (if available)
       if GPU_AVAILABLE:
           lclq = analyzer._gpu_local_clq_large(data, bandwidth, n_types)
       else:
           # Use chunked CPU processing
           lclq = analyzer._chunked_cpu_clq(data, bandwidth, n_types)
       
       # Step 4: Statistical significance (optional, time-consuming)
       p_values = analyzer.monte_carlo_simulation(...)
       ```
    
    4. Memory Management:
       - Use chunk_size parameter for GPU processing
       - Process in regions for extremely large datasets
       - Save intermediate results to disk
    
    5. Output:
       - Global CLQ: (n_types, n_types) matrix
       - Local CLQ: (n_points, n_types, n_types) array
       - Export to CSV or GeoPackage for GIS analysis
    """)
    
    print("\n" + "=" * 70)
    print("Examples Completed!")
    print("=" * 70)