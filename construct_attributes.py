#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
真实犯罪数据处理与ASW-STCLQ vs GTWCLQ对比测试
Real Crime Data Processing and Comparison Test

数据来源: UK Police Data
地区: Avon and Somerset, City of London
时间: 2023-2025 (36个月)

Author: ASW-STCLQ Real Data Test
Date: 2026-02
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
import warnings
import zlib
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt
import matplotlib

# 设置全局字体为黑体
matplotlib.rcParams['font.family'] = 'SimHei'  # 或者 'sans-serif', 'serif' 等
matplotlib.rcParams['axes.unicode_minus'] = False  # 正确显示负号


def _region_seed(region_name: str, base: int) -> int:
    """
    由地区名生成确定性随机种子。

    注意：不可使用 Python 内置 ``hash()``——字符串哈希受 PYTHONHASHSEED 控制，
    在进程间随机化，会导致构造属性（severity / time_of_day）不可复现。
    此处改用 ``zlib.crc32``，跨进程、跨平台稳定。
    """
    return base + zlib.crc32(region_name.encode('utf-8')) % 1000


# =============================================================================
# 1. 数据加载和预处理
# =============================================================================

def load_region_data(region_path: Path, region_name: str):
    """
    加载一个地区的所有月份数据
    
    Parameters:
    -----------
    region_path : Path
        地区数据文件夹路径
    region_name : str
        地区名称
        
    Returns:
    --------
    pd.DataFrame
        合并后的数据框
    """
    print(f"\n{'='*70}")
    print(f"Loading data for: {region_name}")
    print(f"{'='*70}")
    
    all_data = []
    month_folders = sorted([d for d in region_path.iterdir() if d.is_dir()])
    
    for month_folder in month_folders:
        month_name = month_folder.name
        print(f"region_name:{region_name}")
        # 查找street.csv文件
        street_files = list(month_folder.glob("*-street.csv"))
        
        if street_files:
            street_file = street_files[0]
            try:
                df = pd.read_csv(street_file, low_memory=False)
                df['Region'] = region_name
                all_data.append(df)
                print(f"  {month_name}: {len(df)} records")
            except Exception as e:
                print(f"  {month_name}: Error - {e}")
    
    if all_data:
        df_all = pd.concat(all_data, ignore_index=True)
        print(f"\nTotal for {region_name}: {len(df_all)} records")
        return df_all
    else:
        return None


def preprocess_crime_data(df: pd.DataFrame, region_name: str):
    """
    预处理犯罪数据
    
    Parameters:
    -----------
    df : pd.DataFrame
        原始数据
    region_name : str
        地区名称
        
    Returns:
    --------
    pd.DataFrame
        处理后的数据
    """
    print(f"\n{'='*70}")
    print(f"Preprocessing {region_name}")
    print(f"{'='*70}")
    
    print(f"Original: {len(df)} records")
    
    # 1. 基础清洗
    df = df.dropna(subset=['Longitude', 'Latitude'])
    print(f"After removing missing coords: {len(df)}")
    
    # 1.5 坐标范围过滤 - 移除异常坐标
    # 英国本土经度范围约为 -8° 到 2°，纬度范围约为 49° 到 62°
    # 注意：City of London 地区经度接近0°，属于正常范围
    lon_min, lon_max = -8, 2
    lat_min, lat_max = 49, 62
    
    n_before_filter = len(df)
    
    # 英国范围过滤（不排除经度接近0°的点）
    valid_mask = (df['Longitude'] >= lon_min) & (df['Longitude'] <= lon_max) & \
                 (df['Latitude'] >= lat_min) & (df['Latitude'] <= lat_max)
    
    df = df[valid_mask]
    n_removed = n_before_filter - len(df)
    
    if n_removed > 0:
        print(f"After removing out-of-range coordinates: {len(df)} (-{n_removed})")
    else:
        print(f"After coordinate filtering: {len(df)}")
    
    # 2. 过滤主要犯罪类型
    main_types = [
        'Robbery',
        'Burglary',
        'Theft from the person',
        'Other theft',
        'Shoplifting',
        'Vehicle crime',
        'Bicycle theft'
    ]
    
    df = df[df['Crime type'].isin(main_types)]
    print(f"After filtering types: {len(df)}")
    
    # 3. 简化类型名称
    type_mapping = {
        'Robbery': 'Robbery',
        'Burglary': 'Burglary',
        'Theft from the person': 'Theft',
        'Other theft': 'Theft',
        'Shoplifting': 'Theft',
        'Vehicle crime': 'Vehicle Crime',
        'Bicycle theft': 'Vehicle Crime'
    }
    
    df['crime_type_simple'] = df['Crime type'].map(type_mapping)
    
    # 4. 添加严重程度
    severity_map = {
        'Robbery': 9.0,
        'Burglary': 7.0,
        'Theft': 5.5,
        'Vehicle Crime': 6.5
    }
    
    df['severity'] = df['crime_type_simple'].map(severity_map)
    
    # 添加随机扰动
    np.random.seed(_region_seed(region_name, 42))
    noise = np.random.normal(0, 1.0, len(df))
    df['severity'] = np.clip(df['severity'] + noise, 1, 10)

    # 5. 添加作案时段（简化推断）
    np.random.seed(_region_seed(region_name, 123))
    time_probs = {
        'Robbery': [0.3, 0.7],
        'Burglary': [0.7, 0.3],
        'Theft': [0.6, 0.4],
        'Vehicle Crime': [0.5, 0.5]
    }
    
    def assign_time(row):
        probs = time_probs.get(row['crime_type_simple'], [0.5, 0.5])
        return np.random.choice([0, 1], p=probs)
    
    df['time_of_day'] = df.apply(assign_time, axis=1)
    
    # 6. 添加区域类型（基于坐标推断）
    center_lon = df['Longitude'].mean()
    center_lat = df['Latitude'].mean()
    
    dist = np.sqrt(
        (df['Longitude'] - center_lon)**2 + 
        (df['Latitude'] - center_lat)**2
    )
    
    df['area_type'] = pd.cut(
        dist,
        bins=[0, np.percentile(dist, 33), np.percentile(dist, 67), np.inf],
        labels=[0, 1, 2]
    ).astype(int)
    
    # 7. 处理时间
    df['Month'] = pd.to_datetime(df['Month'])
    df['year'] = df['Month'].dt.year
    df['quarter'] = df['Month'].dt.quarter
    df['period_id'] = (df['year'] - 2023) * 4 + df['quarter']
    
    # 8. 类型ID
    unique_types = sorted(df['crime_type_simple'].unique())
    type_id_map = {t: i+1 for i, t in enumerate(unique_types)}
    df['type_id'] = df['crime_type_simple'].map(type_id_map)
    
    print(f"Final: {len(df)} records")
    print(f"\nCrime type distribution:")
    print(df['crime_type_simple'].value_counts())
    
    return df


def prepare_asw_stclq_format(df: pd.DataFrame):
    """
    准备ASW-STCLQ需要的格式
    
    Returns:
    --------
    coords, types, attributes, time_periods
    """
    coords = df[['Longitude', 'Latitude']].values
    types = df['type_id'].values
    attributes = df[['severity', 'time_of_day', 'area_type']].values
    time_periods = df['period_id'].values
    
    return coords, types, attributes, time_periods


def export_asw_stclq_data(coords: np.ndarray, 
                      types: np.ndarray, 
                      attributes: np.ndarray,
                      time_periods: np.ndarray,
                      region_name: str,
                      output_dir: Path,
                      metadata: dict = None):
    """
    导出ASW-STCLQ格式的数据到文件
    
    Parameters:
    -----------
    coords : np.ndarray (n, 2)
        坐标 [lon, lat]
    types : np.ndarray (n,)
        类型标签 (1-indexed)
    attributes : np.ndarray (n, n_attrs)
        属性矩阵
    time_periods : np.ndarray (n,)
        时间周期标签
    region_name : str
        地区名称
    output_dir : Path
        输出目录
    metadata : dict, optional
        元数据（类型映射、属性规格等）
    
    Returns:
    --------
    dict: 导出的文件路径
    """
    print(f"\n{'='*70}")
    print(f"Exporting ASW-STCLQ Data: {region_name}")
    print(f"{'='*70}")
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 生成安全的文件名
    safe_name = region_name.replace(' ', '_').replace('(', '').replace(')', '')
    
    # 准备元数据
    if metadata is None:
        metadata = {}
    
    # 添加基本统计信息
    metadata.update({
        'region_name': region_name,
        'n_points': len(coords),
        'n_types': len(np.unique(types)),
        'n_periods': len(np.unique(time_periods)),
        'n_attributes': attributes.shape[1] if len(attributes) > 0 else 0,
        'attribute_names': ['severity', 'time_of_day', 'area_type'],
        'attribute_types': ['continuous', 'categorical', 'categorical'],
        'export_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
        'coord_bounds': {
            'lon_min': float(coords[:, 0].min()),
            'lon_max': float(coords[:, 0].max()),
            'lat_min': float(coords[:, 1].min()),
            'lat_max': float(coords[:, 1].max())
        }
    })
    
    # 1. 导出NPZ格式（NumPy压缩格式，可直接加载）
    npz_file = output_dir / f"{safe_name}_asw_stclq_data.npz"
    np.savez_compressed(
        npz_file,
        coords=coords.astype(np.float64),
        types=types.astype(np.int32),
        attributes=attributes.astype(np.float64),
        time_periods=time_periods.astype(np.int32)
    )
    print(f"  NPZ file: {npz_file}")
    print(f"    - Points: {len(coords)}")
    print(f"    - Types: {len(np.unique(types))}")
    print(f"    - Periods: {len(np.unique(time_periods))}")
    
    # 2. 导出CSV格式（便于查看和后续处理）
    csv_file = output_dir / f"{safe_name}_asw_stclq_data.csv"
    df_export = pd.DataFrame({
        'longitude': coords[:, 0],
        'latitude': coords[:, 1],
        'type_id': types,
        'severity': attributes[:, 0],
        'time_of_day': attributes[:, 1].astype(int),
        'area_type': attributes[:, 2].astype(int),
        'period_id': time_periods
    })
    df_export.to_csv(csv_file, index=False)
    print(f"  CSV file: {csv_file}")
    
    # 3. 导出元数据JSON
    import json
    json_file = output_dir / f"{safe_name}_metadata.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"  Metadata: {json_file}")
    
    # 4. 导出类型映射
    type_map_file = output_dir / f"{safe_name}_type_mapping.csv"
    type_counts = pd.Series(types).value_counts().sort_index()
    type_map_df = pd.DataFrame({
        'type_id': type_counts.index,
        'type_name': [metadata.get('type_names', {}).get(i, f'Type_{i}') 
                     for i in type_counts.index],
        'count': type_counts.values
    })
    type_map_df.to_csv(type_map_file, index=False)
    print(f"  Type mapping: {type_map_file}")
    
    return {
        'npz_file': npz_file,
        'csv_file': csv_file,
        'json_file': json_file,
        'type_map_file': type_map_file,
        'n_points': len(coords)
    }


def main():
    """
    主函数：处理两个地区的数据并对比测试
    """
    print("=" * 70)
    print("ASW-STCLQ vs GTWCLQ Real Data Comparison Test")
    print("Using UK Police Data (2023-2025)")
    print("=" * 70)
    
    # 数据路径
    download_path = Path(__file__).parent / "download"
    
    if not download_path.exists():
        print(f"\nError: Download folder not found: {download_path}")
        return
    
    # 输出目录
    output_dir = Path(__file__).parent / "asw_stclq_exported_data"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载两个地区的数据
    regions = [
        ("City of London Police", download_path / "City of London Police"),
        ("Avon and Somerset Constabulary", download_path / "Avon and Somerset Constabulary")
    ]
    
    results = {}
    all_processed_data = {}  # 存储所有处理后的数据
    
    for region_name, region_path in regions:
        if not region_path.exists():
            print(f"\nWarning: {region_name} data not found, skipping...")
            continue
        
        # 加载数据
        df_raw = load_region_data(region_path, region_name)
        
        if df_raw is None:
            continue
        
        # 预处理
        df_clean = preprocess_crime_data(df_raw, region_name)
        
        # 准备ASW-STCLQ格式
        coords, types, attributes, time_periods = prepare_asw_stclq_format(df_clean)
        
        # ========== 新增：导出ASW-STCLQ格式数据 ==========
        # 准备元数据
        type_names = {i+1: name for i, name in enumerate(sorted(df_clean['crime_type_simple'].unique()))}
        metadata = {
            'type_names': type_names,
            'source': 'UK Police Data',
            'region': region_name
        }
        
        export_result = export_asw_stclq_data(
            coords, types, attributes, time_periods,
            region_name, output_dir, metadata
        )
        print(f"  Exported {export_result['n_points']} points")
        
        # 保存处理后的数据用于合并
        all_processed_data[region_name] = {
            'df': df_clean,
            'coords': coords,
            'types': types,
            'attributes': attributes,
            'time_periods': time_periods,
            'export_result': export_result
        }


if __name__ == "__main__":
    main()