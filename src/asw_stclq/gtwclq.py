#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GTWCLQ MATLAB Port - Python version faithful to the original MATLAB implementation
Geographically and Temporally Weighted Co-Location Quotient

This is a direct port of the MATLAB implementation from:
- funGCLQT.m
- funLCLQT.m
- stepOneDist.m
- stepOneDistLocal.m

Reference: "Geographically and temporally weighted co-location quotient: 
an analysis of spatiotemporal crime patterns in greater Manchester"

Author: Ported from MATLAB
Date: 2026-02
"""

import numpy as np
from typing import List, Tuple, Optional
import warnings


class GTWCLQMatlabPort:
    """
    GTWCLQ MATLAB implementation port
    
    An implementation faithful to the original MATLAB code, used for verification and comparison
    """
    
    def __init__(self, use_standard_gaussian: bool = False):
        """
        Parameters:
        -------------------
        use_standard_gaussian : bool
            Whether to use the standard Gaussian kernel (consistent with ASW-STCLQ)
            - False (default): preserve the original MATLAB behaviour (no 0.5 factor in the numerator)
            - True: use the standard Gaussian kernel (0.5 factor in both numerator and denominator)
        """
        self.eps = np.finfo(float).eps
        self.use_standard_gaussian = use_standard_gaussian
    
    # =========================================================================
    # Distance Calculation (Haversine)
    # =========================================================================
    
    def distance_haversine(self, data_i: np.ndarray, data_end: np.ndarray) -> np.ndarray:
        """
        Compute the Haversine distance matrix between two sets of points
        
        Parameters:
        -------------------
        data_i : np.ndarray (n_i, 2+)
            Source data points [lon, lat, ...]
        data_end : np.ndarray (n_end, 2+)
            Target data points [lon, lat, ...]
            
        Returns:
        ----------------
        np.ndarray (n_end, n_i)
            Distance matrix, in metres
        """
        R = 6378137  # Earth radius (metres)
        
        n_end = data_end.shape[0]
        n_i = data_i.shape[0]
        dist = np.zeros((n_end, n_i))
        
        lon1 = np.radians(data_end[:, 0])
        lat1 = np.radians(data_end[:, 1])
        lon2 = np.radians(data_i[:, 0])
        lat2 = np.radians(data_i[:, 1])
        
        for i in range(n_end):
            dlat = lat1[i] - lat2
            dlon = lon1[i] - lon2
            a = np.sin(dlat/2)**2 + np.cos(lat1[i]) * np.cos(lat2) * np.sin(dlon/2)**2
            c = 2 * np.arcsin(np.sqrt(a))
            dist[i, :] = R * c
        
        return dist
    
    def distance_all_data_to_data(self, datas: List[np.ndarray]) -> List[np.ndarray]:
        """
        Compute the distance matrices from every dataset to the last dataset
        
        Parameters:
        -------------------
        datas : List[np.ndarray]
            List of multi-period data
            
        Returns:
        ----------------
        List[np.ndarray]
            List of distance matrices
        """
        usemonth_num = len(datas)
        dists = []
        
        for i in range(usemonth_num):
            dist = self.distance_haversine(datas[i], datas[-1])
            dists.append(dist)
            print(f"Calculated distance matrix {i+1}/{usemonth_num}")
        
        return dists
    
    # =========================================================================
    # Helper Functions (stepOneDist, stepOneDistLocal)
    # =========================================================================
    
    def step_one_dist(self, dist: np.ndarray, data_i: np.ndarray, 
                      data_end: np.ndarray, PNW: np.ndarray, 
                      PNdenominator: np.ndarray, bandwidth: float,
                      density_type: int, tparam: float, 
                      crime_type_n: int, is_self: bool) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute the global CLQ contribution of a single period
        Directly ported from stepOneDist.m
        
        IMPORTANT NOTE: the Gaussian kernel in the original MATLAB code is computed inconsistently!
        
        In stepOneDist.m, lines 20-22:
        - PNW (numerator): exp(-d^2/b^2)      <- no 0.5 factor
        - PNdenominator (denominator): exp(-0.5*d^2/b^2) <- with 0.5 factor
        
        This may be either:
        1. a bug in the MATLAB code (the formulas ought to be identical)
        2. an intentional design choice in the paper
        
        This port faithfully reproduces the original MATLAB code and preserves that inconsistency
        
        Parameters:
        -------------------
        dist : np.ndarray (n_end, n_i)
            Distance matrix
        data_i : np.ndarray
            Data for the current period
        data_end : np.ndarray
            Target-period data (the last period)
        PNW : np.ndarray (n_types, n_types)
            Weighted count accumulation matrix
        PNdenominator : np.ndarray (n_types,)
            Total weight accumulation vector
        bandwidth : float
            Bandwidth (metres)
        density_type : int
            Kernel function type: 1=Box, 2=Gaussian, 3=Inverse distance
        tparam : float
            Temporal weight
        crime_type_n : int
            Number of types
        is_self : bool
            Whether it is the same period (self must be excluded)
            
        Returns:
        ----------------
        tuple : (PNW, PNdenominator)
        """
        n_end = data_end.shape[0]
        n_i = data_i.shape[0]
        
        for a_type in range(1, crime_type_n + 1):
            # find points in the target data whose type is a_type
            index = np.where(data_end[:, 2] == a_type)[0]
            index_n = len(index)
            
            for k in range(index_n):
                index_i = index[k]
                dist_k = dist[index_i, :]
                
                for other_id in range(n_i):
                    if is_self and other_id == index_i:
                        continue
                    
                    d = dist_k[other_id]
                    
                    # fixed bandwidth mode: the distance must be less than the bandwidth (required by the box kernel)
                    if density_type == 1:  # Box kernel
                        if d < bandwidth:
                            b_type = int(data_i[other_id, 2])
                            PNW[a_type-1, b_type-1] += 1 * tparam
                            PNdenominator[a_type-1] += 1 * tparam
                            
                    elif density_type == 2:  # Gaussian kernel
                        b_type = int(data_i[other_id, 2])
                        if self.use_standard_gaussian:
                            # standard Gaussian kernel (consistent with ASW-STCLQ): 0.5 factor in both numerator and denominator
                            weight = np.exp(-0.5 * d * d / bandwidth / bandwidth) * tparam
                            PNW[a_type-1, b_type-1] += weight
                            PNdenominator[a_type-1] += weight
                        else:
                            # the original MATLAB code is inconsistent:
                            # numerator: exp(-d^2/b^2) - no 0.5 factor
                            # denominator: exp(-0.5*d^2/b^2) - with 0.5 factor
                            PNW[a_type-1, b_type-1] += np.exp(-d*d/bandwidth/bandwidth) * tparam
                            PNdenominator[a_type-1] += np.exp(-0.5*d*d/bandwidth/bandwidth) * tparam
                            
                    elif density_type == 3:  # Inverse distance
                        b_type = int(data_i[other_id, 2])
                        PNW[a_type-1, b_type-1] += 1/(d + self.eps)
                        PNdenominator[a_type-1] += 1/(d + self.eps)
        
        return PNW, PNdenominator
    
    def step_one_dist_local(self, data_i: np.ndarray, dist: np.ndarray,
                            PNW: np.ndarray, PNdenominator: np.ndarray,
                            bandwidth: float, tparam: float,
                            density_type: int, is_self: bool) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute the local CLQ contribution of a single period
        Directly ported from stepOneDistLocal.m
        
        Parameters:
        -------------------
        data_i : np.ndarray
            Data for the current period
        dist : np.ndarray (n_points, n_i)
            Distance matrix
        PNW : np.ndarray (n_points, n_types)
            Weighted count accumulation matrix
        PNdenominator : np.ndarray (n_points,)
            Total weight accumulation vector
        bandwidth : float
            Bandwidth (metres)
        tparam : float
            Temporal weight
        density_type : int
            Kernel function type
        is_self : bool
            Whether it is the same period
            
        Returns:
        ----------------
        tuple : (PNW, PNdenominator)
        """
        n, m = dist.shape
        
        for a_type in range(n):
            dist_k = dist[a_type, :]
            
            for c in range(m):
                # check whether self needs to be excluded
                if is_self and c == a_type:
                    continue
                
                d = dist_k[c]
                
                if d < bandwidth:
                    b_type = int(data_i[c, 2]) - 1  # convert to 0-indexed
                    
                    if density_type == 1:  # Box kernel
                        PNW[a_type, b_type] += 1 * tparam
                        PNdenominator[a_type] += 1 * tparam
                        
                    elif density_type == 2:  # Gaussian kernel
                        temp = np.exp(-d*d/bandwidth/bandwidth) * tparam
                        PNW[a_type, b_type] += temp
                        PNdenominator[a_type] += temp
                        
                    elif density_type == 3:  # Inverse distance
                        temp = 1/(d + self.eps) * tparam
                        PNW[a_type, b_type] += temp
                        PNdenominator[a_type] += temp
        
        return PNW, PNdenominator
    
    # =========================================================================
    # Main CLQ Functions
    # =========================================================================
    
    def fun_gclqt(self, datas: List[np.ndarray], dists: List[np.ndarray],
                  sort_dists: List[np.ndarray], sort_indexs: List[np.ndarray],
                  density_type: int, fixed_or_adaptive: int, 
                  bandwidth: float, k_near: int,
                  crime_type_n: int, no_time: int) -> np.ndarray:
        """
        Global CLQ computation - directly ported from funGCLQT.m
        
        Parameters:
        -------------------
        datas : List[np.ndarray]
            List of multi-period data, each element an (n_points, 3) array [lon, lat, type]
        dists : List[np.ndarray]
            List of distance matrices
        sort_dists : List[np.ndarray]
            List of sorted distance matrices (for adaptive bandwidth)
        sort_indexs : List[np.ndarray]
            List of sorted index matrices (for adaptive bandwidth)
        density_type : int
            Kernel function type: 1=Box, 2=Gaussian, 3=Inverse distance
        fixed_or_adaptive : int
            Bandwidth type: 1=fixed bandwidth, 2=adaptive bandwidth
        bandwidth : float
            Bandwidth (metres)
        k_near : int
            Number of k nearest neighbours (for adaptive bandwidth)
        crime_type_n : int
            Number of types
        no_time : int
            Temporal effect: 0 = 1/n², 1 = none, 2 = 1/n
            
        Returns:
        ----------------
        np.ndarray (n_types, n_types)
            Global CLQ matrix
        """
        data_num = len(datas)
        
        # temporal weight computation
        if no_time == 1:  # no temporal effect
            proportion = np.ones(data_num)
        elif no_time == 0:  # 1/n²
            proportion = 1.0 / (np.arange(data_num, 0, -1) ** 2)
        elif no_time == 2:  # 1/n
            proportion = 1.0 / np.arange(data_num, 0, -1)
        else:
            proportion = np.ones(data_num)
        
        # compute p(b|a) - global type probability
        pba = np.zeros(crime_type_n)
        for b_type in range(1, crime_type_n + 1):
            for j in range(data_num):
                ntemp = np.sum(datas[j][:, 2] == b_type)
                pba[b_type-1] += ntemp
        
        all_num = sum(data.shape[0] for data in datas)
        
        # replicate pba in matrix form
        pba_matrix = np.tile(pba, (crime_type_n, 1))
        for b_type in range(crime_type_n):
            pba_matrix[b_type, b_type] -= 1
        
        pba_matrix = pba_matrix / (all_num - 1)
        
        # initialise the accumulation matrices
        PNW = np.zeros((crime_type_n, crime_type_n))
        PNdenominator = np.zeros(crime_type_n)
        
        if fixed_or_adaptive == 1:  # fixed bandwidth
            # process the first n-1 periods
            for dist_index in range(data_num - 1):
                PNW, PNdenominator = self.step_one_dist(
                    dists[dist_index], datas[dist_index], datas[data_num-1],
                    PNW, PNdenominator, bandwidth, density_type,
                    proportion[dist_index], crime_type_n, False
                )
            
            # process the last period (self must be excluded)
            PNW, PNdenominator = self.step_one_dist(
                dists[data_num-1], datas[data_num-1], datas[data_num-1],
                PNW, PNdenominator, bandwidth, density_type,
                proportion[data_num-1], crime_type_n, True
            )
            
        elif fixed_or_adaptive == 2:  # adaptive bandwidth
            for a_type in range(1, crime_type_n + 1):
                # find points in the last period whose type is a_type
                indexof_a_type = np.where(datas[data_num-1][:, 2] == a_type)[0]
                index_num_of_a_type = len(indexof_a_type)
                
                for k in range(index_num_of_a_type):
                    index_i = indexof_a_type[k]
                    
                    # collect the k nearest neighbour distances of this point across all periods
                    dist_of_k_point = np.zeros(data_num * k_near)
                    for data_index in range(data_num):
                        dist_of_k_point[data_index*k_near:(data_index+1)*k_near] = \
                            sort_dists[data_index][index_i, :k_near]
                    
                    # sort
                    sorted_dist_of_k_point = np.sort(dist_of_k_point)
                    all_sort_index = np.argsort(dist_of_k_point)
                    
                    # take the first k nearest neighbours
                    for c in range(1, k_near):  # start from the 2nd (skip self)
                        index_sort_temp = all_sort_index[c]
                        time_of_c_point = index_sort_temp // k_near + 1  # period index
                        index_of_c_point = index_sort_temp - (time_of_c_point - 1) * k_near + 1
                        
                        # check whether it is self
                        if time_of_c_point == data_num and k == index_of_c_point:
                            continue
                        
                        # get the target point type
                        b_type = int(datas[time_of_c_point-1][
                            sort_indexs[time_of_c_point-1][index_i, index_of_c_point-1], 2
                        ])
                        proportion_index = time_of_c_point - 1
                        
                        if density_type == 1:  # Box
                            if sorted_dist_of_k_point[c] < bandwidth:
                                PNW[a_type-1, b_type-1] += 1 * proportion[proportion_index]
                            PNdenominator[a_type-1] += 1 * proportion[proportion_index]
                            
                        elif density_type == 2:  # Gaussian
                            temp = np.exp(-0.5 * sorted_dist_of_k_point[c]**2 / bandwidth**2) * proportion[proportion_index]
                            PNW[a_type-1, b_type-1] += temp
                            PNdenominator[a_type-1] += temp
                            
                        elif density_type == 3:  # Inverse
                            temp = 1/(sorted_dist_of_k_point[c] + self.eps)
                            PNW[a_type-1, b_type-1] += temp
                            PNdenominator[a_type-1] += temp
        
        # compute the final CLQ
        PNdenominator = np.tile(PNdenominator.reshape(-1, 1), (1, crime_type_n))
        GCLQT = PNW / PNdenominator / pba_matrix
        
        return GCLQT
    
    def fun_lclqt(self, datas: List[np.ndarray], dists: List[np.ndarray],
                  sort_dists: List[np.ndarray], sort_indexs: List[np.ndarray],
                  density_type: int, fixed_or_adaptive: int,
                  bandwidth: float, k_near: int,
                  crime_type_n: int, no_time: int) -> np.ndarray:
        """
        Local CLQ computation - directly ported from funLCLQT.m
        
        Parameters:
        -------------------
        same as fun_gclqt
        
        Returns:
        ----------------
        np.ndarray (n_points, n_types)
            Local CLQ matrix (MATLAB-style output)
        """
        data_num = len(datas)
        
        # temporal weight computation
        if no_time == 1:  # no temporal effect
            proportion = np.ones(data_num)
        elif no_time == 0:  # 1/n²
            proportion = 1.0 / (np.arange(data_num, 0, -1) ** 2)
        elif no_time == 2:  # 1/n
            proportion = 1.0 / np.arange(data_num, 0, -1)
        else:
            proportion = np.ones(data_num)
        
        # compute p(b|a)
        pba = np.zeros(crime_type_n)
        for b_type in range(1, crime_type_n + 1):
            for j in range(data_num):
                ntemp = np.sum(datas[j][:, 2] == b_type)
                pba[b_type-1] += ntemp
        
        all_num = sum(data.shape[0] for data in datas)
        pba = pba / all_num
        
        # initialise
        n = datas[data_num-1].shape[0]  # number of points in the last period
        PNW = np.zeros((n, crime_type_n))
        PNdenominator = np.zeros(n)
        
        if fixed_or_adaptive == 1:  # fixed bandwidth
            for i_data_num in range(data_num - 1):
                PNW, PNdenominator = self.step_one_dist_local(
                    datas[i_data_num], dists[i_data_num],
                    PNW, PNdenominator, bandwidth,
                    proportion[i_data_num], density_type, False
                )
            
            # last period
            PNW, PNdenominator = self.step_one_dist_local(
                datas[data_num-1], dists[data_num-1],
                PNW, PNdenominator, bandwidth,
                proportion[data_num-1], density_type, True
            )
            
        elif fixed_or_adaptive == 2:  # adaptive bandwidth
            dist_k = np.zeros(data_num * k_near)
            
            for n_index in range(n):
                for index_dist_num in range(data_num):
                    dist_k[index_dist_num*k_near:(index_dist_num+1)*k_near] = \
                        sort_dists[index_dist_num][n_index, :k_near]
                
                sorted_dist_k, all_sort_index = np.sort(dist_k), np.argsort(dist_k)
                
                for c in range(k_near):
                    index_sort_temp = all_sort_index[c]
                    index_data = index_sort_temp // k_near + 1
                    data_index = index_sort_temp - (index_data - 1) * k_near + 1
                    
                    if index_data == data_num and n_index == data_index:
                        continue
                    
                    b_type = int(datas[index_data-1][
                        sort_indexs[index_data-1][n_index, data_index-1], 2
                    ])
                    proportion_index = index_data - 1
                    
                    if density_type == 1:  # Box
                        temp = 1 * proportion[proportion_index]
                        PNW[n_index, b_type-1] += temp
                        PNdenominator[n_index] += temp
                        
                    elif density_type == 2:  # Gaussian
                        temp = np.exp(-0.5 * sorted_dist_k[c]**2 / bandwidth**2) * proportion[proportion_index]
                        PNW[n_index, b_type-1] += temp
                        PNdenominator[n_index] += temp
                        
                    elif density_type == 3:  # Inverse
                        temp = 1/(sorted_dist_k[c] + self.eps)
                        PNW[n_index, b_type-1] += temp
                        PNdenominator[n_index] += temp
        
        # compute the final CLQ
        PNdenominator = np.tile(PNdenominator.reshape(-1, 1), (1, crime_type_n))
        pba = np.tile(pba.reshape(1, -1), (n, 1))
        LCLQT = PNW / PNdenominator / pba
        
        return LCLQT


# =============================================================================
# Comparison Test Functions
# =============================================================================

def generate_test_data(n_points: int = 500, n_types: int = 3, 
                       n_periods: int = 1, seed: int = 42) -> List[np.ndarray]:
    """
    Generate test data
    
    Parameters:
    ---------------
    n_points : int
        Number of points per period
    n_types : int
        Number of types
    n_periods : int
        Number of periods
    seed : int
        Random seed
        
    Returns:
    ------------
    List[np.ndarray]
        List of multi-period data
    """
    np.random.seed(seed)
    datas = []
    
    for period in range(n_periods):
        # generate coordinates (simulate a geographic coordinate range)
        lon = 113.0 + np.random.rand(n_points) * 0.5  # a range of about 50 km
        lat = 23.0 + np.random.rand(n_points) * 0.3
        types = np.random.randint(1, n_types + 1, n_points)
        
        data = np.column_stack([lon, lat, types])
        datas.append(data)
    
    return datas

# ---------------------------------------------------------------------------
# Note
# ---------------------------------------------------------------------------
# The original compare_implementations() demo depended on a module not distributed with this package
# (GTWCLQWithPValue); it has been removed to keep the dependency set closed.
# For cross-implementation consistency checks see examples/ and tests/:
# This module provides GTWCLQMatlabPort (the MATLAB port) and generate_test_data.
