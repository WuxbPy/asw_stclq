#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GTWCLQ MATLAB Port - 忠实于MATLAB原始实现的Python版本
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
    GTWCLQ MATLAB实现移植版
    
    忠实于原始MATLAB代码的实现，用于验证和对比
    """
    
    def __init__(self, use_standard_gaussian: bool = False):
        """
        Parameters:
        -----------
        use_standard_gaussian : bool
            是否使用标准高斯核（与ASW-STCLQ一致）
            - False (默认): 保持MATLAB原始行为（分子无0.5系数）
            - True: 使用标准高斯核（分子分母都有0.5系数）
        """
        self.eps = np.finfo(float).eps
        self.use_standard_gaussian = use_standard_gaussian
    
    # =========================================================================
    # Distance Calculation (Haversine)
    # =========================================================================
    
    def distance_haversine(self, data_i: np.ndarray, data_end: np.ndarray) -> np.ndarray:
        """
        计算两组点之间的Haversine距离矩阵
        
        Parameters:
        -----------
        data_i : np.ndarray (n_i, 2+)
            源数据点 [lon, lat, ...]
        data_end : np.ndarray (n_end, 2+)
            目标数据点 [lon, lat, ...]
            
        Returns:
        --------
        np.ndarray (n_end, n_i)
            距离矩阵，单位为米
        """
        R = 6378137  # 地球半径（米）
        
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
        计算所有数据集到最后一个数据集的距离矩阵
        
        Parameters:
        -----------
        datas : List[np.ndarray]
            多期数据列表
            
        Returns:
        --------
        List[np.ndarray]
            距离矩阵列表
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
        计算单个时间期的全局CLQ贡献
        直接移植自 stepOneDist.m
        
        ⚠️ 重要说明: MATLAB原始代码中Gaussian核的计算存在不一致！
        
        在stepOneDist.m第20-22行:
        - PNW (分子): exp(-d²/b²)      ← 没有0.5系数
        - PNdenominator (分母): exp(-0.5*d²/b²) ← 有0.5系数
        
        这可能是：
        1. MATLAB代码的bug（应该是相同的公式）
        2. 或者是论文中有意为之的特殊设计
        
        本移植版忠实于MATLAB原始代码，保留这种不一致性
        
        Parameters:
        -----------
        dist : np.ndarray (n_end, n_i)
            距离矩阵
        data_i : np.ndarray
            当前期数据
        data_end : np.ndarray
            目标期数据（最后一期）
        PNW : np.ndarray (n_types, n_types)
            加权计数累积矩阵
        PNdenominator : np.ndarray (n_types,)
            总权重累积向量
        bandwidth : float
            带宽（米）
        density_type : int
            核函数类型: 1=Box, 2=Gaussian, 3=Inverse distance
        tparam : float
            时间权重
        crime_type_n : int
            类型数量
        is_self : bool
            是否为同一期（需要排除自身）
            
        Returns:
        --------
        tuple : (PNW, PNdenominator)
        """
        n_end = data_end.shape[0]
        n_i = data_i.shape[0]
        
        for a_type in range(1, crime_type_n + 1):
            # 找到目标数据中类型为a_type的点
            index = np.where(data_end[:, 2] == a_type)[0]
            index_n = len(index)
            
            for k in range(index_n):
                index_i = index[k]
                dist_k = dist[index_i, :]
                
                for other_id in range(n_i):
                    if is_self and other_id == index_i:
                        continue
                    
                    d = dist_k[other_id]
                    
                    # 固定带宽模式：距离必须小于带宽（Box核需要）
                    if density_type == 1:  # Box kernel
                        if d < bandwidth:
                            b_type = int(data_i[other_id, 2])
                            PNW[a_type-1, b_type-1] += 1 * tparam
                            PNdenominator[a_type-1] += 1 * tparam
                            
                    elif density_type == 2:  # Gaussian kernel
                        b_type = int(data_i[other_id, 2])
                        if self.use_standard_gaussian:
                            # 标准高斯核（与ASW-STCLQ一致）：分子分母都使用0.5系数
                            weight = np.exp(-0.5 * d * d / bandwidth / bandwidth) * tparam
                            PNW[a_type-1, b_type-1] += weight
                            PNdenominator[a_type-1] += weight
                        else:
                            # MATLAB原始代码不一致：
                            # 分子: exp(-d²/b²) - 无0.5系数
                            # 分母: exp(-0.5*d²/b²) - 有0.5系数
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
        计算单个时间期的局部CLQ贡献
        直接移植自 stepOneDistLocal.m
        
        Parameters:
        -----------
        data_i : np.ndarray
            当前期数据
        dist : np.ndarray (n_points, n_i)
            距离矩阵
        PNW : np.ndarray (n_points, n_types)
            加权计数累积矩阵
        PNdenominator : np.ndarray (n_points,)
            总权重累积向量
        bandwidth : float
            带宽（米）
        tparam : float
            时间权重
        density_type : int
            核函数类型
        is_self : bool
            是否为同一期
            
        Returns:
        --------
        tuple : (PNW, PNdenominator)
        """
        n, m = dist.shape
        
        for a_type in range(n):
            dist_k = dist[a_type, :]
            
            for c in range(m):
                # 检查是否需要排除自身
                if is_self and c == a_type:
                    continue
                
                d = dist_k[c]
                
                if d < bandwidth:
                    b_type = int(data_i[c, 2]) - 1  # 转换为0-indexed
                    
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
        全局CLQ计算 - 直接移植自 funGCLQT.m
        
        Parameters:
        -----------
        datas : List[np.ndarray]
            多期数据列表，每个元素为 (n_points, 3) 数组 [lon, lat, type]
        dists : List[np.ndarray]
            距离矩阵列表
        sort_dists : List[np.ndarray]
            排序后的距离矩阵列表（自适应带宽用）
        sort_indexs : List[np.ndarray]
            排序后的索引矩阵列表（自适应带宽用）
        density_type : int
            核函数类型: 1=Box, 2=Gaussian, 3=Inverse distance
        fixed_or_adaptive : int
            带宽类型: 1=固定带宽, 2=自适应带宽
        bandwidth : float
            带宽（米）
        k_near : int
            k近邻数（自适应带宽用）
        crime_type_n : int
            类型数量
        no_time : int
            时间效应: 0=1/n², 1=无效应, 2=1/n
            
        Returns:
        --------
        np.ndarray (n_types, n_types)
            全局CLQ矩阵
        """
        data_num = len(datas)
        
        # 时间权重计算
        if no_time == 1:  # 无时间效应
            proportion = np.ones(data_num)
        elif no_time == 0:  # 1/n²
            proportion = 1.0 / (np.arange(data_num, 0, -1) ** 2)
        elif no_time == 2:  # 1/n
            proportion = 1.0 / np.arange(data_num, 0, -1)
        else:
            proportion = np.ones(data_num)
        
        # 计算 p(b|a) - 全局类型概率
        pba = np.zeros(crime_type_n)
        for b_type in range(1, crime_type_n + 1):
            for j in range(data_num):
                ntemp = np.sum(datas[j][:, 2] == b_type)
                pba[b_type-1] += ntemp
        
        all_num = sum(data.shape[0] for data in datas)
        
        # 复制pba为矩阵形式
        pba_matrix = np.tile(pba, (crime_type_n, 1))
        for b_type in range(crime_type_n):
            pba_matrix[b_type, b_type] -= 1
        
        pba_matrix = pba_matrix / (all_num - 1)
        
        # 初始化累积矩阵
        PNW = np.zeros((crime_type_n, crime_type_n))
        PNdenominator = np.zeros(crime_type_n)
        
        if fixed_or_adaptive == 1:  # 固定带宽
            # 处理前n-1期
            for dist_index in range(data_num - 1):
                PNW, PNdenominator = self.step_one_dist(
                    dists[dist_index], datas[dist_index], datas[data_num-1],
                    PNW, PNdenominator, bandwidth, density_type,
                    proportion[dist_index], crime_type_n, False
                )
            
            # 处理最后一期（需要排除自身）
            PNW, PNdenominator = self.step_one_dist(
                dists[data_num-1], datas[data_num-1], datas[data_num-1],
                PNW, PNdenominator, bandwidth, density_type,
                proportion[data_num-1], crime_type_n, True
            )
            
        elif fixed_or_adaptive == 2:  # 自适应带宽
            for a_type in range(1, crime_type_n + 1):
                # 找到最后一期中类型为a_type的点
                indexof_a_type = np.where(datas[data_num-1][:, 2] == a_type)[0]
                index_num_of_a_type = len(indexof_a_type)
                
                for k in range(index_num_of_a_type):
                    index_i = indexof_a_type[k]
                    
                    # 收集所有期中该点的k近邻距离
                    dist_of_k_point = np.zeros(data_num * k_near)
                    for data_index in range(data_num):
                        dist_of_k_point[data_index*k_near:(data_index+1)*k_near] = \
                            sort_dists[data_index][index_i, :k_near]
                    
                    # 排序
                    sorted_dist_of_k_point = np.sort(dist_of_k_point)
                    all_sort_index = np.argsort(dist_of_k_point)
                    
                    # 取前k近邻
                    for c in range(1, k_near):  # 从第2个开始（跳过自身）
                        index_sort_temp = all_sort_index[c]
                        time_of_c_point = index_sort_temp // k_near + 1  # 所属期数
                        index_of_c_point = index_sort_temp - (time_of_c_point - 1) * k_near + 1
                        
                        # 检查是否为自身
                        if time_of_c_point == data_num and k == index_of_c_point:
                            continue
                        
                        # 获取目标点类型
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
        
        # 计算最终CLQ
        PNdenominator = np.tile(PNdenominator.reshape(-1, 1), (1, crime_type_n))
        GCLQT = PNW / PNdenominator / pba_matrix
        
        return GCLQT
    
    def fun_lclqt(self, datas: List[np.ndarray], dists: List[np.ndarray],
                  sort_dists: List[np.ndarray], sort_indexs: List[np.ndarray],
                  density_type: int, fixed_or_adaptive: int,
                  bandwidth: float, k_near: int,
                  crime_type_n: int, no_time: int) -> np.ndarray:
        """
        局部CLQ计算 - 直接移植自 funLCLQT.m
        
        Parameters:
        -----------
        同 fun_gclqt
        
        Returns:
        --------
        np.ndarray (n_points, n_types)
            局部CLQ矩阵（MATLAB风格输出）
        """
        data_num = len(datas)
        
        # 时间权重计算
        if no_time == 1:  # 无时间效应
            proportion = np.ones(data_num)
        elif no_time == 0:  # 1/n²
            proportion = 1.0 / (np.arange(data_num, 0, -1) ** 2)
        elif no_time == 2:  # 1/n
            proportion = 1.0 / np.arange(data_num, 0, -1)
        else:
            proportion = np.ones(data_num)
        
        # 计算 p(b|a)
        pba = np.zeros(crime_type_n)
        for b_type in range(1, crime_type_n + 1):
            for j in range(data_num):
                ntemp = np.sum(datas[j][:, 2] == b_type)
                pba[b_type-1] += ntemp
        
        all_num = sum(data.shape[0] for data in datas)
        pba = pba / all_num
        
        # 初始化
        n = datas[data_num-1].shape[0]  # 最后一期的点数
        PNW = np.zeros((n, crime_type_n))
        PNdenominator = np.zeros(n)
        
        if fixed_or_adaptive == 1:  # 固定带宽
            for i_data_num in range(data_num - 1):
                PNW, PNdenominator = self.step_one_dist_local(
                    datas[i_data_num], dists[i_data_num],
                    PNW, PNdenominator, bandwidth,
                    proportion[i_data_num], density_type, False
                )
            
            # 最后一期
            PNW, PNdenominator = self.step_one_dist_local(
                datas[data_num-1], dists[data_num-1],
                PNW, PNdenominator, bandwidth,
                proportion[data_num-1], density_type, True
            )
            
        elif fixed_or_adaptive == 2:  # 自适应带宽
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
        
        # 计算最终CLQ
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
    生成测试数据
    
    Parameters:
    -----------
    n_points : int
        每期点数
    n_types : int
        类型数量
    n_periods : int
        期数
    seed : int
        随机种子
        
    Returns:
    --------
    List[np.ndarray]
        多期数据列表
    """
    np.random.seed(seed)
    datas = []
    
    for period in range(n_periods):
        # 生成坐标（模拟地理坐标范围）
        lon = 113.0 + np.random.rand(n_points) * 0.5  # 约50km范围
        lat = 23.0 + np.random.rand(n_points) * 0.3
        types = np.random.randint(1, n_types + 1, n_points)
        
        data = np.column_stack([lon, lat, types])
        datas.append(data)
    
    return datas


def compare_implementations():
    """
    对比MATLAB移植版和现有Python实现
    """
    print("=" * 70)
    print("GTWCLQ Implementation Comparison Test")
    print("MATLAB Port vs Existing Python Implementation")
    print("=" * 70)
    
    # 导入现有实现
    try:
        from GTWCLQWithPValue import GTWCLQWithPValue
        existing_available = True
    except ImportError as e:
        print(f"Warning: Could not import GTWCLQWithPValue: {e}")
        existing_available = False
        return
    
    # 测试参数
    test_cases = [
        {"name": "单期-小数据-固定带宽-Gaussian", 
         "n_points": 200, "n_types": 3, "n_periods": 1,
         "bandwidth": 30000, "density_type": 2, "fixed_or_adaptive": 1, "no_time": 1},
        
        {"name": "单期-小数据-固定带宽-Box", 
         "n_points": 200, "n_types": 3, "n_periods": 1,
         "bandwidth": 30000, "density_type": 1, "fixed_or_adaptive": 1, "no_time": 1},
        
        {"name": "多期-小数据-固定带宽-Gaussian-无时间效应", 
         "n_points": 150, "n_types": 3, "n_periods": 3,
         "bandwidth": 30000, "density_type": 2, "fixed_or_adaptive": 1, "no_time": 1},
        
        {"name": "多期-小数据-固定带宽-Gaussian-时间权重1/n²", 
         "n_points": 150, "n_types": 3, "n_periods": 3,
         "bandwidth": 30000, "density_type": 2, "fixed_or_adaptive": 1, "no_time": 0},
        
        {"name": "多期-小数据-固定带宽-Gaussian-时间权重1/n", 
         "n_points": 150, "n_types": 3, "n_periods": 3,
         "bandwidth": 30000, "density_type": 2, "fixed_or_adaptive": 1, "no_time": 2},
    ]
    
    matlab_port = GTWCLQMatlabPort()
    existing_impl = GTWCLQWithPValue(use_gpu=False, n_jobs=1)
    
    results = []
    
    for i, tc in enumerate(test_cases):
        print(f"\n{'='*70}")
        print(f"Test Case {i+1}: {tc['name']}")
        print(f"{'='*70}")
        
        # 生成测试数据
        datas = generate_test_data(
            n_points=tc["n_points"], 
            n_types=tc["n_types"],
            n_periods=tc["n_periods"],
            seed=42
        )
        
        # 计算距离矩阵
        print("Computing distance matrices...")
        dists = matlab_port.distance_all_data_to_data(datas)
        
        # 计算排序距离矩阵（自适应带宽需要）
        sort_dists = []
        sort_indexs = []
        for dist in dists:
            sorted_indices = np.argsort(dist, axis=1)
            sorted_dists = np.take_along_axis(dist, sorted_indices, axis=1)
            sort_dists.append(sorted_dists)
            sort_indexs.append(sorted_indices)
        
        # =========================================================================
        # MATLAB移植版计算
        # =========================================================================
        print("\n[1] MATLAB Port - Computing GCLQ...")
        
        gclq_matlab = matlab_port.fun_gclqt(
            datas, dists, sort_dists, sort_indexs,
            density_type=tc["density_type"],
            fixed_or_adaptive=tc["fixed_or_adaptive"],
            bandwidth=tc["bandwidth"],
            k_near=10,
            crime_type_n=tc["n_types"],
            no_time=tc["no_time"]
        )
        
        print(f"    GCLQ Matrix Shape: {gclq_matlab.shape}")
        print(f"    GCLQ Sample:\n{gclq_matlab}")
        
        print("\n[2] MATLAB Port - Computing LCLQ...")
        
        lclq_matlab = matlab_port.fun_lclqt(
            datas, dists, sort_dists, sort_indexs,
            density_type=tc["density_type"],
            fixed_or_adaptive=tc["fixed_or_adaptive"],
            bandwidth=tc["bandwidth"],
            k_near=10,
            crime_type_n=tc["n_types"],
            no_time=tc["no_time"]
        )
        
        print(f"    LCLQ Matrix Shape: {lclq_matlab.shape}")
        print(f"    LCLQ Mean per type: {np.mean(lclq_matlab, axis=0)}")
        
        # =========================================================================
        # 现有Python实现计算
        # =========================================================================
        print("\n[3] Existing Implementation - Computing GCLQ...")
        
        try:
            # 转换no_time参数（MATLAB: 0=1/n², 1=无效应, 2=1/n）
            # Python实现: no_time参数含义相同
            gclq_existing = existing_impl.fun_gclqt(
                datas, 
                density_type=tc["density_type"],
                fixed_or_adaptive=tc["fixed_or_adaptive"],
                bandwidth=tc["bandwidth"],
                k_near=10,
                n_types=tc["n_types"],
                no_time=tc["no_time"],
                dists=dists,
                sort_dists=sort_dists,
                sort_indexs=sort_indexs
            )
            
            print(f"    GCLQ Matrix Shape: {gclq_existing.shape}")
            print(f"    GCLQ Sample:\n{gclq_existing}")
            
        except Exception as e:
            print(f"    Error: {e}")
            import traceback
            traceback.print_exc()
            gclq_existing = None
        
        print("\n[4] Existing Implementation - Computing LCLQ...")
        
        try:
            lclq_existing = existing_impl.fun_lclqt(
                datas, dists, sort_dists, sort_indexs,
                density_type=tc["density_type"],
                fixed_or_adaptive=tc["fixed_or_adaptive"],
                bandwidth=tc["bandwidth"],
                k_near=10,
                n_types=tc["n_types"],
                no_time=tc["no_time"],
                output_mode='matlab'  # MATLAB兼容输出格式
            )
            
            print(f"    LCLQ Matrix Shape: {lclq_existing.shape}")
            print(f"    LCLQ Mean per type: {np.mean(lclq_existing, axis=0)}")
            
        except Exception as e:
            print(f"    Error: {e}")
            import traceback
            traceback.print_exc()
            lclq_existing = None
        
        # =========================================================================
        # 对比结果
        # =========================================================================
        print(f"\n{'='*70}")
        print("Comparison Results:")
        print(f"{'='*70}")
        
        if gclq_existing is not None:
            gclq_diff = np.abs(gclq_matlab - gclq_existing)
            gclq_max_diff = np.max(gclq_diff)
            gclq_mean_diff = np.mean(gclq_diff)
            gclq_rel_diff = np.max(gclq_diff / (np.abs(gclq_matlab) + 1e-10))
            
            print(f"\nGCLQ Comparison:")
            print(f"  Max Absolute Difference: {gclq_max_diff:.6e}")
            print(f"  Mean Absolute Difference: {gclq_mean_diff:.6e}")
            print(f"  Max Relative Difference: {gclq_rel_diff:.6e}")
            print(f"  Match (< 1e-6): {'PASS' if gclq_max_diff < 1e-6 else 'FAIL'}")
            
            results.append({
                'test': tc['name'],
                'metric': 'GCLQ',
                'max_diff': gclq_max_diff,
                'mean_diff': gclq_mean_diff,
                'rel_diff': gclq_rel_diff,
                'pass': gclq_max_diff < 1e-6
            })
        
        if lclq_existing is not None:
            lclq_diff = np.abs(lclq_matlab - lclq_existing)
            lclq_max_diff = np.max(lclq_diff)
            lclq_mean_diff = np.mean(lclq_diff)
            lclq_rel_diff = np.max(lclq_diff / (np.abs(lclq_matlab) + 1e-10))
            
            print(f"\nLCLQ Comparison:")
            print(f"  Max Absolute Difference: {lclq_max_diff:.6e}")
            print(f"  Mean Absolute Difference: {lclq_mean_diff:.6e}")
            print(f"  Max Relative Difference: {lclq_rel_diff:.6e}")
            print(f"  Match (< 1e-6): {'PASS' if lclq_max_diff < 1e-6 else 'FAIL'}")
            
            results.append({
                'test': tc['name'],
                'metric': 'LCLQ',
                'max_diff': lclq_max_diff,
                'mean_diff': lclq_mean_diff,
                'rel_diff': lclq_rel_diff,
                'pass': lclq_max_diff < 1e-6
            })
    
    # =========================================================================
    # 汇总结果
    # =========================================================================
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    
    passed = sum(1 for r in results if r['pass'])
    total = len(results)
    
    print(f"\nTotal Tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    
    if passed == total:
        print("\n✓ All tests passed! MATLAB port matches existing implementation.")
    else:
        print("\n✗ Some tests failed. Differences detected.")
        print("\nFailed Tests:")
        for r in results:
            if not r['pass']:
                print(f"  - {r['test']} ({r['metric']}): max_diff={r['max_diff']:.6e}")
    
    return results


if __name__ == "__main__":
    results = compare_implementations()
