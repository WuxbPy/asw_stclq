#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
芝加哥犯罪数据 → ASW-STCLQ 输入格式转换脚本
Chicago Crime Data -> ASW-STCLQ Input Converter

功能:
  原始逐条 CSV  ->  清洗 / 归并  ->  ASW-STCLQ 输入四元组 (coords, types, attributes, time_periods)
  并输出描述性统计（JSON + Markdown），可直接用于论文数据与结果章节写作。

输入:
  chicago-crime-data/Crimes_-_2001_to_2023.csv  (22 列, 约 784 万条)

清洗与归并:
  1. 去除缺失 / 异常 / 超出芝加哥范围的坐标;
  2. 按 FBI Code 归并为 9 类标准犯罪 (Homicide ... Arson);
  3. 按 Location Description 归并为地点类型 (residence/street/parking/school/commercial/transit/other);
  4. 从 Date 解析真实案发小时 hour (0-23);
  5. 时间周期支持 year / quarter / month。

输出 (默认写入 chicago_asw_stclq_data/):
  - chicago_asw_stclq.npz                : coords / types / attributes / time_periods (需 numpy)
  - chicago_asw_stclq.csv                : 表格形式 (含 community_area 以便关联社区)
  - chicago_asw_stclq_metadata.json      : 元数据 (类型映射 / 属性规格 / 过滤统计)
  - chicago_asw_stclq_type_mapping.csv   : 类型编号 <-> 名称 <-> 计数
  - chicago_asw_stclq_stats.json         : 描述性统计 (机器可读)
  - chicago_asw_stclq_stats.md           : 描述性统计 (写作可用, 含类型内属性变异)

依赖:
  - 仅标准库即可完成「清洗 + CSV 输出 + 统计」;
  - 若安装 numpy 则额外输出 NPZ (ASW-STCLQ 分析所需)。缺失时脚本仍可运行并提示。

用法:
  python convert_chicago_to_asw_stclq.py
  python convert_chicago_to_asw_stclq.py --start-year 2015 --end-year 2022 --period quarter
  python convert_chicago_to_asw_stclq.py --out-dir my_data --no-npz

Author: ASW-STCLQ Team
Date: 2026-09
"""

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    np = None
    NUMPY_AVAILABLE = False

# ---------------------------------------------------------------------------
# 常量与映射
# ---------------------------------------------------------------------------
DEFAULT_INPUT = "chicago-crime-data/Crimes_-_2001_to_2023.csv"

# FBI Code -> 9 类标准犯罪（与仓库 src/assign_crime_categories.py 一致）
FBI_TO_TYPE = {
    "01A": "Homicide",
    "02": "Criminal Sexual Assault",
    "03": "Robbery",
    "04A": "Aggravated Assault",
    "04B": "Aggravated Battery",
    "05": "Burglary",
    "06": "Theft",
    "07": "Motor Vehicle Theft",
    "09": "Arson",
}
# 固定类型顺序（type_id 从 1 开始）
TYPE_ORDER = list(FBI_TO_TYPE.values())
TYPE_NAME_TO_ID = {name: i + 1 for i, name in enumerate(TYPE_ORDER)}

# Location Description -> 地点类型（关键字规则，按顺序优先匹配；
# residence 先于 parking 以正确处理 'RESIDENCE-GARAGE'）
LOC_RULES = [
    ("residence", ("RESIDENCE", "APARTMENT", "PORCH", "HALLWAY", "YARD")),
    ("street", ("STREET", "SIDEWALK", "ALLEY", "HIGHWAY", "EXPRESSWAY")),
    ("parking", ("PARKING", "GARAGE", "VEHICLE", "DRIVEWAY")),
    ("school", ("SCHOOL", "COLLEGE", "UNIVERSITY")),
    ("commercial", ("STORE", "SHOP", "COMMERCIAL", "RESTAURANT", "GAS STATION",
                    "BANK", "OFFICE", "RETAIL", "HOTEL", "BAR", "TAVERN", "CURRENCY")),
    ("transit", ("CTA", "TRAIN", "BUS", "TRANSIT", "PLATFORM")),
]
LOC_CLASSES = ["residence", "street", "parking", "school", "commercial", "transit", "other"]
LOC_NAME_TO_CODE = {name: i for i, name in enumerate(LOC_CLASSES)}

# 芝加哥粗略范围（用于剔除极少数离群坐标）
LON_RANGE = (-88.0, -87.5)
LAT_RANGE = (41.6, 42.1)

ATTRIBUTE_NAMES = ["hour", "location_type", "arrest", "domestic"]
ATTRIBUTE_TYPES = ["continuous", "categorical", "binary", "binary"]


def log(msg):
    print(msg, flush=True)


def classify_location(desc):
    """把 Location Description 归并为 7 类之一。"""
    d = (desc or "").upper()
    for name, kws in LOC_RULES:
        if any(k in d for k in kws):
            return name
    return "other"


def parse_date_parts(datestr):
    """解析 'MM/DD/YYYY hh:mm:ss AM/PM'，返回 (hour, month, year)，失败返回 (None, None, None)。"""
    s = (datestr or "").strip()
    if not s:
        return None, None, None
    for fmt in ("%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y"):
        try:
            dt = datetime.strptime(s, fmt)
            return dt.hour, dt.month, dt.year
        except ValueError:
            continue
    return None, None, None


def period_id_of(year, month, min_year, granularity):
    """根据时间粒度计算 period_id（1-indexed）。"""
    if year is None:
        return None
    if granularity == "year":
        return year - min_year + 1
    if granularity == "quarter":
        q = (month - 1) // 3 + 1 if month else 1
        return (year - min_year) * 4 + q
    if granularity == "month":
        return (year - min_year) * 12 + (month or 1)
    raise ValueError(granularity)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="芝加哥犯罪数据 -> ASW-STCLQ 输入格式转换")
    parser.add_argument("--input", type=Path, default=Path(DEFAULT_INPUT), help="原始 CSV 路径")
    parser.add_argument("--out-dir", type=Path, default=Path("chicago_asw_stclq_data"), help="输出目录")
    parser.add_argument("--start-year", type=int, default=2001, help="起始年份（含）")
    parser.add_argument("--end-year", type=int, default=2023, help="结束年份（含）")
    parser.add_argument("--period", choices=["year", "quarter", "month"], default="year",
                        help="时间周期粒度")
    parser.add_argument("--no-npz", action="store_true", help="不输出 NPZ")
    parser.add_argument("--sample-sizes", type=str, default="",
                        help="额外输出抽样规模，如 100000,500000,1000000")
    args = parser.parse_args()

    if not args.input.exists():
        log(f"[错误] 输入文件不存在: {args.input}")
        sys.exit(1)
    if not NUMPY_AVAILABLE:
        log("[警告] 未检测到 numpy，将只输出 CSV 与统计（不输出 NPZ）。")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # --- 累加器 ---
    coords, types, attrs, periods = [], [], [], []
    community_out, year_out, case_out = [], [], []
    n_total = 0
    # 过滤原因计数
    drop = Counter()
    # 统计
    type_counter = Counter()
    loc_counter = Counter()
    arrest_counter = Counter()
    domestic_counter = Counter()
    hour_hist = Counter()
    year_counter = Counter()
    coord_set = set()
    # 类型 × 地点 交叉表（验证类型内属性变异）
    type_loc = defaultdict(Counter)
    type_arrest = defaultdict(Counter)
    type_domestic = defaultdict(Counter)
    lat_min = lat_max = lon_min = lon_max = None

    log("=" * 70)
    log("开始读取并转换: " + str(args.input))
    log("=" * 70)

    with open(args.input, encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n_total += 1
            if n_total % 1000000 == 0:
                log(f"  ...已处理 {n_total:,} 行，保留 {len(types):,} 条")

            # 1) 坐标
            lat = (row.get("Latitude") or "").strip()
            lon = (row.get("Longitude") or "").strip()
            if not lat or not lon:
                drop["missing_coord"] += 1
                continue
            try:
                latf, lonf = float(lat), float(lon)
            except ValueError:
                drop["bad_coord"] += 1
                continue
            if not (LAT_RANGE[0] <= latf <= LAT_RANGE[1] and LON_RANGE[0] <= lonf <= LON_RANGE[1]):
                drop["out_of_range"] += 1
                continue

            # 2) 年份过滤
            year = int(row["Year"]) if (row.get("Year") or "").strip().isdigit() else None
            if year is None or year < args.start_year or year > args.end_year:
                drop["year_filtered"] += 1
                continue

            # 3) 类型过滤与归并
            fbi = (row.get("FBI Code") or "").strip()
            tname = FBI_TO_TYPE.get(fbi)
            if tname is None:
                drop["type_filtered"] += 1
                continue
            tid = TYPE_NAME_TO_ID[tname]

            # 4) 属性
            hour, month, _ = parse_date_parts(row.get("Date"))
            loc_name = classify_location(row.get("Location Description"))
            loc_code = LOC_NAME_TO_CODE[loc_name]
            arrest = 1 if (row.get("Arrest") or "").strip().lower() == "true" else 0
            domestic = 1 if (row.get("Domestic") or "").strip().lower() == "true" else 0
            hour_val = hour if hour is not None else -1

            # 5) 时间周期
            pid = period_id_of(year, month, args.start_year, args.period)

            # 收集
            coords.append((lonf, latf))
            types.append(tid)
            attrs.append((hour_val, loc_code, arrest, domestic))
            periods.append(pid)
            community_out.append((row.get("Community Area") or "").strip())
            year_out.append(year)
            case_out.append((row.get("Case Number") or "").strip())

            # 统计
            type_counter[tname] += 1
            loc_counter[loc_name] += 1
            arrest_counter[arrest] += 1
            domestic_counter[domestic] += 1
            hour_hist[hour_val] += 1
            year_counter[year] += 1
            coord_set.add((lat, lon))
            type_loc[tname][loc_name] += 1
            type_arrest[tname][arrest] += 1
            type_domestic[tname][domestic] += 1
            lat_min = latf if lat_min is None else min(lat_min, latf)
            lat_max = latf if lat_max is None else max(lat_max, latf)
            lon_min = lonf if lon_min is None else min(lon_min, lonf)
            lon_max = lonf if lon_max is None else max(lon_max, lonf)

    n_kept = len(types)
    log("=" * 70)
    log(f"读取完成：原始 {n_total:,} 条 -> 保留 {n_kept:,} 条 (耗时 {time.time()-t0:.0f}s)")
    log(f"过滤明细：{dict(drop)}")
    log("=" * 70)

    if n_kept == 0:
        log("[错误] 无有效记录，请检查过滤条件。")
        sys.exit(1)

    # --- 组装 numpy 数组并输出 NPZ ---
    coords_arr = None
    if NUMPY_AVAILABLE:
        coords_arr = np.asarray(coords, dtype=np.float64)
        types_arr = np.asarray(types, dtype=np.int32)
        attrs_arr = np.asarray(attrs, dtype=np.float64)
        periods_arr = np.asarray(periods, dtype=np.int32)
        if not args.no_npz:
            npz_path = args.out_dir / "chicago_asw_stclq.npz"
            np.savez_compressed(
                npz_path,
                coords=coords_arr, types=types_arr,
                attributes=attrs_arr, time_periods=periods_arr,
            )
            log(f"NPZ 已写出: {npz_path}")

    # --- 输出 CSV ---
    csv_path = args.out_dir / "chicago_asw_stclq.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["longitude", "latitude", "type_id", "hour", "location_type",
                    "arrest", "domestic", "period_id", "community_area", "year", "case_number"])
        for i in range(n_kept):
            w.writerow([
                f"{coords[i][0]:.8f}", f"{coords[i][1]:.8f}", types[i],
                attrs[i][0], attrs[i][1], attrs[i][2], attrs[i][3],
                periods[i], community_out[i], year_out[i], case_out[i],
            ])
    log(f"CSV 已写出: {csv_path}")

    # --- 类型映射 ---
    type_map_path = args.out_dir / "chicago_asw_stclq_type_mapping.csv"
    with open(type_map_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["type_id", "type_name", "count", "share"])
        for name in TYPE_ORDER:
            c = type_counter.get(name, 0)
            w.writerow([TYPE_NAME_TO_ID[name], name, c, f"{100*c/n_kept:.4f}"])
    log(f"类型映射已写出: {type_map_path}")

    # --- 元数据 ---
    meta = {
        "source_file": str(args.input),
        "generated_at": datetime.now().isoformat(),
        "n_records_raw": n_total,
        "n_points": n_kept,
        "filter_drop": dict(drop),
        "n_types": len(TYPE_ORDER),
        "type_names": {str(TYPE_NAME_TO_ID[n]): n for n in TYPE_ORDER},
        "n_attributes": len(ATTRIBUTE_NAMES),
        "attribute_names": ATTRIBUTE_NAMES,
        "attribute_types": ATTRIBUTE_TYPES,
        "location_classes": {str(i): c for i, c in enumerate(LOC_CLASSES)},
        "period_granularity": args.period,
        "n_periods": int(max(periods)),
        "year_range": [args.start_year, args.end_year],
        "coord_bounds": {
            "lon_min": lon_min, "lon_max": lon_max,
            "lat_min": lat_min, "lat_max": lat_max,
        },
        "n_unique_coords": len(coord_set),
        "unique_coord_ratio": round(len(coord_set) / n_kept, 6),
        "note_hour": "hour 为真实案发小时(0-23)，-1 表示解析失败；"
                     "注意芝加哥数据中大量记录的 00:00 表示时间未知，解读 hour 属性时须谨慎。",
    }
    meta_path = args.out_dir / "chicago_asw_stclq_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"元数据已写出: {meta_path}")

    # --- 描述性统计 ---
    stats = build_stats(
        n_total, n_kept, drop, type_counter, loc_counter, arrest_counter,
        domestic_counter, hour_hist, year_counter, coord_set,
        type_loc, type_arrest, type_domestic,
        (lon_min, lon_max, lat_min, lat_max), args,
    )
    stats_json = args.out_dir / "chicago_asw_stclq_stats.json"
    stats_json.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"统计(JSON)已写出: {stats_json}")

    md = render_stats_markdown(stats)
    stats_md = args.out_dir / "chicago_asw_stclq_stats.md"
    stats_md.write_text(md, encoding="utf-8")
    log(f"统计(Markdown)已写出: {stats_md}")

    # --- 可选抽样 ---
    if args.sample_sizes:
        sizes = [int(s.strip()) for s in args.sample_sizes.split(",") if s.strip()]
        sample_dir = args.out_dir / "samples"
        sample_dir.mkdir(parents=True, exist_ok=True)
        import random
        random.seed(42)
        idx = list(range(n_kept))
        for size in sorted(sizes):
            if size > n_kept:
                log(f"[跳过] 抽样规模 {size} 超过总量 {n_kept}")
                continue
            sel = random.sample(idx, size)
            sel.sort()
            out = sample_dir / f"chicago_asw_stclq_{size}.csv"
            with open(out, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["longitude", "latitude", "type_id", "hour", "location_type",
                            "arrest", "domestic", "period_id"])
                for i in sel:
                    w.writerow([f"{coords[i][0]:.8f}", f"{coords[i][1]:.8f}", types[i],
                                attrs[i][0], attrs[i][1], attrs[i][2], attrs[i][3], periods[i]])
            log(f"抽样已写出: {out} ({size} 条)")

    log("=" * 70)
    log(f"全部完成，总耗时 {time.time()-t0:.0f}s。输出目录: {args.out_dir}")
    log("=" * 70)


# ---------------------------------------------------------------------------
# 描述性统计
# ---------------------------------------------------------------------------
def build_stats(n_total, n_kept, drop, type_counter, loc_counter, arrest_counter,
                domestic_counter, hour_hist, year_counter, coord_set,
                type_loc, type_arrest, type_domestic, bounds, args):
    lon_min, lon_max, lat_min, lat_max = bounds

    def dist(counter, total, top=None):
        items = counter.most_common(top) if top else counter.most_common()
        return {str(k): {"count": int(v), "share": round(v / total, 6)} for k, v in items}

    counts = [type_counter.get(n, 0) for n in TYPE_ORDER]
    max_c, min_c = max(counts), min(counts) if counts else 0
    # 类型不均衡指标
    imbalance = {
        "max_type": TYPE_ORDER[counts.index(max_c)],
        "min_type_nonzero": min((c for c in counts if c > 0), default=0),
        "max_over_min_ratio": round(max_c / min_c, 1) if min_c else None,
        "theil_index": _theil(counts),
    }

    stats = {
        "flow": {
            "n_records_raw": n_total,
            "n_points_kept": n_kept,
            "retention": round(n_kept / n_total, 6),
            "drop_detail": dict(drop),
        },
        "types": {
            "n_types": len(TYPE_ORDER),
            "distribution": {n: {"count": int(type_counter.get(n, 0)),
                                 "share": round(type_counter.get(n, 0) / n_kept, 6)}
                             for n in TYPE_ORDER},
            "imbalance": imbalance,
        },
        "attributes": {
            "hour_distribution": {str(h): int(hour_hist[h]) for h in sorted(hour_hist)},
            "n_unknown_hour": int(hour_hist.get(-1, 0)),
            "location_type_distribution": dist(loc_counter, n_kept),
            "arrest_distribution": {str(k): int(v) for k, v in arrest_counter.items()},
            "domestic_distribution": {str(k): int(v) for k, v in domestic_counter.items()},
            # 类型内属性变异（回应审稿"属性是否独立于类型"）
            "location_by_type": {
                t: dist(type_loc[t], sum(type_loc[t].values()))
                for t in TYPE_ORDER if sum(type_loc[t].values()) > 0
            },
            "arrest_rate_by_type": {
                t: round(type_arrest[t].get(1, 0) / sum(type_arrest[t].values()), 6)
                for t in TYPE_ORDER if sum(type_arrest[t].values()) > 0
            },
            "domestic_rate_by_type": {
                t: round(type_domestic[t].get(1, 0) / sum(type_domestic[t].values()), 6)
                for t in TYPE_ORDER if sum(type_domestic[t].values()) > 0
            },
        },
        "space": {
            "n_unique_coords": len(coord_set),
            "unique_coord_ratio": round(len(coord_set) / n_kept, 6),
            "avg_records_per_coord": round(n_kept / len(coord_set), 2),
            "coord_bounds": {"lon_min": lon_min, "lon_max": lon_max,
                             "lat_min": lat_min, "lat_max": lat_max},
        },
        "time": {
            "year_distribution": {str(k): int(v) for k, v in sorted(year_counter.items())},
            "period_granularity": args.period,
            "n_periods": int(max(periods_max(year_counter, args))),
        },
    }
    return stats


def periods_max(year_counter, args):
    if not year_counter:
        return {1}
    if args.period == "year":
        return {y - args.start_year + 1 for y in year_counter}
    if args.period == "quarter":
        return {(y - args.start_year) * 4 + 4 for y in year_counter}
    return {(y - args.start_year) * 12 + 12 for y in year_counter}


def _theil(counts):
    import math
    n = len(counts)
    s = sum(counts)
    if s == 0:
        return None
    mu = s / n
    val = 0.0
    for c in counts:
        if c > 0:
            val += c * math.log(c / mu)
    return round(val / s, 6)


def render_stats_markdown(stats):
    L = []
    L.append("# 芝加哥犯罪数据 ASW-STCLQ 输入集 描述性统计\n")
    f = stats["flow"]
    L.append("## 1. 样本流转\n")
    L.append(f"- 原始记录数：{f['n_records_raw']:,}")
    L.append(f"- 清洗后保留：{f['n_points_kept']:,}（保留率 {100*f['retention']:.2f}%）")
    L.append(f"- 过滤明细：{f['drop_detail']}\n")

    L.append("## 2. 犯罪类型分布（9 类，FBI 标准）\n")
    L.append("| type_id | 类型 | 计数 | 占比 |")
    L.append("|---|---|---|---|")
    for i, (t, d) in enumerate(stats["types"]["distribution"].items(), start=1):
        L.append(f"| {i} | {t} | {d['count']:,} | {100*d['share']:.2f}% |")
    imb = stats["types"]["imbalance"]
    L.append(f"\n类型不均衡：最大类 `{imb['max_type']}`，最大/最小类比 ≈ {imb['max_over_min_ratio']}，"
             f"Theil 指数 = {imb['theil_index']}。\n")

    L.append("## 3. 属性分布\n")
    a = stats["attributes"]
    L.append(f"- 未知小时(-1)记录数：{a['n_unknown_hour']:,}")
    L.append("\n**地点类型分布**\n")
    L.append("| 地点类型 | 计数 | 占比 |")
    L.append("|---|---|---|")
    for k, d in a["location_type_distribution"].items():
        L.append(f"| {k} | {d['count']:,} | {100*d['share']:.2f}% |")
    ard = a["arrest_distribution"]
    dmd = a["domestic_distribution"]
    tot = sum(ard.values())
    L.append(f"\nArrest：true = {ard.get('1', 0):,}（{100*ard.get('1',0)/tot:.2f}%）；"
             f"Domestic：true = {dmd.get('1', 0):,}（{100*dmd.get('1',0)/sum(dmd.values()):.2f}%）\n")

    L.append("## 4. 类型内属性变异（验证属性独立于类型）\n")
    L.append("各类型的案发地点分布（Top5），用于说明属性在同类型内部仍有显著变异：\n")
    for t, d in a["location_by_type"].items():
        top5 = list(d.items())[:5]
        s = "、".join(f"{k} {100*v['share']:.0f}%" for k, v in top5)
        L.append(f"- **{t}**：{s}")
    L.append("\n**各类型 Arrest 率**：" +
             "；".join(f"{t} {100*r:.1f}%" for t, r in a["arrest_rate_by_type"].items()))
    L.append("\n**各类型 Domestic 率**：" +
             "；".join(f"{t} {100*r:.1f}%" for t, r in a["domestic_rate_by_type"].items()) + "\n")

    L.append("## 5. 空间特征\n")
    sp = stats["space"]
    L.append(f"- 唯一坐标数：{sp['n_unique_coords']:,}（唯一坐标率 {100*sp['unique_coord_ratio']:.2f}%）")
    L.append(f"- 平均每坐标承载记录：{sp['avg_records_per_coord']}")
    cb = sp["coord_bounds"]
    L.append(f"- 坐标范围：经度 [{cb['lon_min']:.4f}, {cb['lon_max']:.4f}]，"
             f"纬度 [{cb['lat_min']:.4f}, {cb['lat_max']:.4f}]\n")

    L.append("## 6. 时间特征\n")
    L.append(f"- 周期粒度：{stats['time']['period_granularity']}，期数：{stats['time']['n_periods']}")
    L.append("\n| 年份 | 记录数 |")
    L.append("|---|---|")
    for y, c in stats["time"]["year_distribution"].items():
        L.append(f"| {y} | {c:,} |")
    L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
