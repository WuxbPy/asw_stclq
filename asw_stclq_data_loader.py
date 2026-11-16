#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ASW-STCLQ 数据加载模块
Data loading and preprocessing for ASW-STCLQ

Author: ASW-STCLQ Implementation
Date: 2026-02
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def load_asw_stclq_data(npz_file: Path) -> Dict[str, np.ndarray]:
    """
    加载导出的ASW-STCLQ数据
    
    Parameters:
    -----------
    npz_file : Path
        NPZ文件路径
    
    Returns:
    --------
    dict: 包含 coords, types, attributes, time_periods 的字典
    
    Example:
    --------
    >>> data = load_asw_stclq_data('City_of_London_Police_asw_stclq_data.npz')
    >>> coords = data['coords']
    >>> types = data['types']
    >>> attributes = data['attributes']
    >>> time_periods = data['time_periods']
    """
    print(f"\nLoading ASW-STCLQ data from: {npz_file}")
    
    data = np.load(npz_file)
    
    result = {
        'coords': data['coords'],
        'types': data['types'],
        'attributes': data['attributes'],
        'time_periods': data['time_periods']
    }
    
    print(f"  Loaded {len(result['coords'])} points")
    print(f"  Types: {len(np.unique(result['types']))}")
    print(f"  Periods: {len(np.unique(result['time_periods']))}")
    
    return result


def prepare_gtwclq_format(df: pd.DataFrame, sample_size: Optional[int] = None) -> List[np.ndarray]:
    """
    准备GTWCLQ需要的格式（按时期分组）
    
    Parameters:
    -----------
    df : pd.DataFrame
        包含 Longitude, Latitude, type_id, period_id 的数据框
    sample_size : int, optional
        采样大小
    
    Returns:
    --------
    List[np.ndarray]
        多期数据列表，每个元素为 (n_points, 3) [lon, lat, type]
    """
    # 如果数据量太大，进行采样
    if sample_size is not None and len(df) > sample_size:
        print(f"Sampling {sample_size} records for GTWCLQ...")
        df = df.sample(n=sample_size, random_state=42)
    
    # 按时期分组
    datas = []
    unique_periods = sorted(df['period_id'].unique())
    
    for period in unique_periods:
        df_period = df[df['period_id'] == period]
        data_period = df_period[['Longitude', 'Latitude', 'type_id']].values
        datas.append(data_period)
    
    return datas


def filter_data_by_mode(coords: np.ndarray, 
                        types: np.ndarray, 
                        attributes: np.ndarray, 
                        time_periods: np.ndarray,
                        analysis_mode: str = 'single_period',
                        n_periods: Optional[int] = None,
                        target_period: Optional[int] = None) -> Tuple[np.ndarray, ...]:
    """
    根据分析模式筛选数据
    
    Parameters:
    -----------
    coords : np.ndarray
        坐标数组
    types : np.ndarray
        类型数组
    attributes : np.ndarray
        属性数组
    time_periods : np.ndarray
        时间周期数组
    analysis_mode : str
        分析模式：'single_period' 或 'multi_period'
    n_periods : int, optional
        多期分析时使用的期数
    target_period : int, optional
        单期分析时指定的期数
    
    Returns:
    --------
    tuple: (coords, types, attributes, time_periods) 筛选后的数据
    """
    if analysis_mode == 'multi_period' and n_periods is not None:
        # 多期分析：选取前n_periods个时期
        unique_periods = sorted(np.unique(time_periods))[:n_periods]
        mask = np.isin(time_periods, unique_periods)
        coords = coords[mask]
        types = types[mask]
        attributes = attributes[mask]
        time_periods = time_periods[mask]
        print(f"Multi-period mode: using {n_periods} periods ({len(coords)} points)")
        
    elif analysis_mode == 'single_period' and target_period is not None:
        # 单期分析：选取指定期数的数据
        mask = time_periods == target_period
        coords = coords[mask]
        types = types[mask]
        attributes = attributes[mask]
        time_periods = time_periods[mask]
        print(f"Single-period mode: period {target_period} ({len(coords)} points)")
    
    return coords, types, attributes, time_periods


def sample_data(coords: np.ndarray, 
                types: np.ndarray, 
                attributes: np.ndarray, 
                time_periods: np.ndarray,
                sample_size: int,
                seed: int = 42) -> Tuple[np.ndarray, ...]:
    """
    对数据进行随机采样
    
    Parameters:
    -----------
    coords : np.ndarray
        坐标数组
    types : np.ndarray
        类型数组
    attributes : np.ndarray
        属性数组
    time_periods : np.ndarray
        时间周期数组
    sample_size : int
        采样大小
    seed : int
        随机种子
    
    Returns:
    --------
    tuple: (coords, types, attributes, time_periods) 采样后的数据
    """
    n = len(coords)
    if sample_size is not None and n > sample_size:
        print(f"Sampling {sample_size:,} points...")
        np.random.seed(seed)
        sample_idx = np.random.choice(n, sample_size, replace=False)
        coords = coords[sample_idx]
        types = types[sample_idx]
        attributes = attributes[sample_idx]
        time_periods = time_periods[sample_idx]
    
    return coords, types, attributes, time_periods


def validate_coordinates(coords: np.ndarray, 
                         lon_range: Tuple[float, float] = (-10, 5),
                         lat_range: Tuple[float, float] = (48, 65)) -> np.ndarray:
    """
    验证坐标范围并返回有效掩码
    
    Parameters:
    -----------
    coords : np.ndarray
        坐标数组 [lon, lat]
    lon_range : tuple
        有效经度范围 (min, max)
    lat_range : tuple
        有效纬度范围 (min, max)
    
    Returns:
    --------
    np.ndarray: 布尔掩码数组
    """
    valid_mask = (coords[:, 0] > lon_range[0]) & (coords[:, 0] < lon_range[1]) & \
                 (coords[:, 1] > lat_range[0]) & (coords[:, 1] < lat_range[1])
    
    n_invalid = len(coords) - np.sum(valid_mask)
    if n_invalid > 0:
        print(f"  WARNING: Found {n_invalid} out-of-range coordinates")
    
    return valid_mask


if __name__ == "__main__":
    # 测试数据加载
    test_file = Path(__file__).parent / "asw_stclq_exported_data" / "City_of_London_Police_asw_stclq_data.npz"
    if test_file.exists():
        data = load_asw_stclq_data(test_file)
        print(f"\nTest passed: Loaded {len(data['coords'])} points")
    else:
        print(f"Test file not found: {test_file}")
