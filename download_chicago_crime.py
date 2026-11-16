#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
芝加哥犯罪数据下载脚本（2001 年至今）
Chicago Crime Data Downloader (2001 - present)

数据源: Chicago Data Portal - Crimes - 2001 to Present
Socrata Dataset ID: ijzp-q8t2
官网: https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-Present/ijzp-q8t2

设计目标:
  1. 下载 2001 年至今全量数据（约 700 万+ 条，满足 ASW-STCLQ 百万级性能测试需求）;
  2. 保留完整字段，为后续充分测试 ASW-STCLQ 的各种特性（类型不均衡、坐标吸附、
     多属性加权、条件定位、带宽尺度约束等）提供真实属性基础;
  3. 断点续传 + 重试退避，可反复运行直至完整下载;
  4. 下载后输出数据质量摘要（类型分布 / 唯一坐标率 / 属性分布 / 年份分布）。

依赖说明:
  - 下载功能仅依赖 Python 标准库（urllib），无需安装任何第三方包即可运行;
  - 合并 / 摘要 / 抽样功能依赖 pandas（可选）。若未安装 pandas，仍可完成下载，
    仅跳过合并与摘要（原始按年 CSV 照常写入）。

用法示例:
  # 下载 2001 至今全量（默认输出到 ./chicago_crime_data）
  python download_chicago_crime.py

  # 指定年份范围，并生成性能测试子集（10万/50万/100万）
  python download_chicago_crime.py --start-year 2010 --end-year 2025 \
      --sample-sizes 100000,500000,1000000

  # 使用免费 App Token（强烈建议，可显著提高限速）
  export SOCRATA_APP_TOKEN=你的token
  python download_chicago_crime.py

  # 只下载、不合并
  python download_chicago_crime.py --no-merge

说明:
  - Socrata 免费 App Token 注册:
    https://support.socrata.com/hc/en-us/articles/210138558
  - 无 token 也能下载，但受速率限制（约 1000 请求/小时），全量下载会较慢。
  - 数据字段说明:
    https://data.cityofchicago.org/api/views/ijzp-q8t2/columns.json

Author: ASW-STCLQ Team
Date: 2026-09
"""

import argparse
import csv
import json
import logging
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:  # pragma: no cover
    pd = None
    PANDAS_AVAILABLE = False

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
DATASET_ID = "ijzp-q8t2"
BASE_URL = f"https://data.cityofchicago.org/resource/{DATASET_ID}.json"

# 需要保留的字段（显式 $select，排除 GeoJSON `location` 与 `:@computed_region_*`
# 等冗余字段，可大幅减小下载量）
FIELDS = [
    "id", "case_number", "date", "block", "iucr",
    "primary_type", "description", "location_description",
    "arrest", "domestic", "beat", "district", "ward",
    "community_area", "fbi_code",
    "x_coordinate", "y_coordinate",
    "year", "updated_on", "latitude", "longitude",
]
FIELDS_SELECT = ",".join(FIELDS)

# 数值 / 布尔字段的类型转换（仅在有 pandas 时执行）
NUMERIC_FIELDS = ["latitude", "longitude", "x_coordinate", "y_coordinate"]
BOOL_FIELDS = ["arrest", "domestic"]

USER_AGENT = "ASW_STCLQ-research/1.0 (academic research; contact: author)"
REQUEST_TIMEOUT = 180

logger = logging.getLogger("chicago_crime")


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def _to_bool(series):
    if pd.api.types.is_bool_dtype(series):
        return series
    return (
        series.astype(str).str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
        .astype("boolean")
    )


def convert_types(df):
    """把 Socrata JSON 返回的字符串字段转为正确类型（需 pandas）。"""
    for col in NUMERIC_FIELDS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in BOOL_FIELDS:
        if col in df.columns:
            df[col] = _to_bool(df[col])
    if "year" in df.columns:
        df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def save_rows_to_csv(rows, path):
    """
    把 list[dict] 保存为 CSV。
    - 有 pandas：做类型转换后写入;
    - 无 pandas：用标准库 csv 按原始字符串写入（FIELDS 作为表头）。
    """
    if PANDAS_AVAILABLE:
        df = pd.DataFrame(rows)
        df = convert_types(df)
        df.to_csv(path, index=False)
    else:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)


def fetch_page(year, limit, offset, token, retries=6):
    """
    请求一页数据。返回 list[dict]，失败返回 None。

    $order=id 保证分页稳定（避免 offset 分页时的重复/遗漏）。
    """
    params = {
        "$select": FIELDS_SELECT,
        "$where": f"year='{year}'",
        "$limit": limit,
        "$offset": offset,
        "$order": "id",
    }
    if token:
        params["$$app_token"] = token
    url = BASE_URL + "?" + urllib.parse.urlencode(params)

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                wait = min(60, 5 * (2 ** attempt))
                logger.warning("速率限制(429)，休眠 %ds 后重试", wait)
                time.sleep(wait)
                continue
            logger.warning("HTTP %d (year=%s offset=%d)，2s 后重试", exc.code, year, offset)
            time.sleep(2)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.warning("请求异常: %s (第 %d 次重试)", exc, attempt)
            time.sleep(2 * attempt)
    logger.error("year=%s offset=%d 连续 %d 次失败，放弃", year, offset, retries)
    return None


def download_year(year, out_dir, limit, token):
    """
    下载某一年全部数据，写入 out_dir/chicago_crime_<year>.csv。
    采用「临时文件 + 完成后重命名」实现安全的断点续传。
    返回 (csv_path_or_None, n_records)。
    """
    out_file = out_dir / f"chicago_crime_{year}.csv"
    if out_file.exists():
        logger.info("年份 %s 已存在，跳过（%s）", year, out_file.name)
        return out_file, None

    tmp_file = out_dir / f".chicago_crime_{year}.tmp.csv"
    rows = []
    offset = 0
    page_idx = 0
    while True:
        page = fetch_page(year, limit, offset, token)
        if page is None:
            raise RuntimeError(
                f"year={year} offset={offset} 下载失败，请重试（本轮已取 {len(rows)} 条，未写入）"
            )
        page_idx += 1
        n_this = len(page)
        rows.extend(page)
        offset += limit
        logger.info("  年份 %s 第 %d 页：+%d 条（累计 %d）", year, page_idx, n_this, len(rows))
        if n_this < limit:
            break
        time.sleep(0.25)

    if not rows:
        logger.info("年份 %s：0 条记录", year)
        return None, 0

    save_rows_to_csv(rows, tmp_file)
    tmp_file.rename(out_file)
    logger.info("年份 %s 完成：%d 条 -> %s", year, len(rows), out_file.name)
    return out_file, len(rows)


def summarize(df):
    """生成数据质量摘要，服务于后续 ASW-STCLQ 特性测试。"""
    n = len(df)
    summary = {
        "n_records": int(n),
        "n_years": int(df["year"].nunique()) if "year" in df.columns else None,
        "year_range": [int(df["year"].min()), int(df["year"].max())]
        if "year" in df.columns else None,
        "n_unique_coords": None,
        "unique_coord_ratio": None,
        "coord_bounds": None,
        "n_missing_coords": None,
    }
    if "latitude" in df.columns and "longitude" in df.columns:
        valid = df[["latitude", "longitude"]].dropna()
        summary["n_missing_coords"] = int(n - len(valid))
        summary["coord_bounds"] = {
            "lon_min": float(valid["longitude"].min()),
            "lon_max": float(valid["longitude"].max()),
            "lat_min": float(valid["latitude"].min()),
            "lat_max": float(valid["latitude"].max()),
        }
        uniq = int(df.drop_duplicates(subset=["latitude", "longitude"]).shape[0])
        summary["n_unique_coords"] = uniq
        summary["unique_coord_ratio"] = round(uniq / n, 6) if n else None

    if "primary_type" in df.columns:
        vc = df["primary_type"].value_counts(dropna=False)
        summary["n_types"] = int(df["primary_type"].nunique())
        summary["type_distribution"] = {str(k): int(v) for k, v in vc.head(30).items()}
    if "location_description" in df.columns:
        vc = df["location_description"].value_counts(dropna=False)
        summary["location_description_distribution"] = {
            str(k): int(v) for k, v in vc.head(20).items()
        }
    for bf in BOOL_FIELDS:
        if bf in df.columns:
            vc = df[bf].value_counts(dropna=False)
            summary[f"{bf}_distribution"] = {str(k): int(v) for k, v in vc.items()}
    if "community_area" in df.columns:
        summary["n_community_areas"] = int(df["community_area"].nunique())
    return summary


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="下载芝加哥犯罪数据（2001 至今）")
    parser.add_argument("--start-year", type=int, default=2001, help="起始年份（含）")
    parser.add_argument("--end-year", type=int, default=None, help="结束年份（含，默认当前年）")
    parser.add_argument("--out-dir", type=Path, default=Path("chicago_crime_data"),
                        help="输出目录")
    parser.add_argument("--limit", type=int, default=50000, help="每页条数（Socrata 上限 50000）")
    parser.add_argument("--token", type=str, default=None,
                        help="Socrata App Token（也可用环境变量 SOCRATA_APP_TOKEN）")
    parser.add_argument("--no-merge", action="store_true", help="不合并为单个 CSV")
    parser.add_argument("--sample-sizes", type=str, default="",
                        help="逗号分隔的性能测试子集规模，如 100000,500000,1000000（空则跳过）")
    args = parser.parse_args()

    import os
    token = args.token or os.environ.get("SOCRATA_APP_TOKEN", "")
    if not token:
        logger.warning("未提供 App Token，将受速率限制。建议注册免费 token 后通过 "
                       "`--token` 或环境变量 SOCRATA_APP_TOKEN 传入。")
    if not PANDAS_AVAILABLE:
        logger.warning("未检测到 pandas：将仅完成按年下载（不合并、不生成摘要/子集）。"
                       "如需合并与摘要，请先 `pip install pandas`。")

    end_year = args.end_year or datetime.now().year
    if args.start_year > end_year:
        logger.error("start-year(%s) 不能大于 end-year(%s)", args.start_year, end_year)
        sys.exit(1)

    raw_dir = args.out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("开始下载芝加哥犯罪数据 %d-%d（Dataset: %s）", args.start_year, end_year, DATASET_ID)

    downloaded = []
    total = 0
    for year in range(args.start_year, end_year + 1):
        logger.info("=" * 60)
        logger.info("处理年份 %s", year)
        try:
            path, n = download_year(year, raw_dir, args.limit, token)
        except RuntimeError as exc:
            logger.error(str(exc))
            logger.info("可重新运行本脚本续传（已完成的年份会自动跳过）。")
            sys.exit(1)
        if path is not None:
            downloaded.append(path)
        if n:
            total += n

    logger.info("=" * 60)
    logger.info("原始数据下载完成：共 %d 个年份文件，累计 %d 条", len(downloaded), total)

    if not PANDAS_AVAILABLE:
        logger.info("pandas 不可用，跳过合并/摘要。原始按年 CSV 已就绪。")
        return

    # ---- 合并 ----
    all_csv = args.out_dir / "chicago_crime_all.csv"
    if args.no_merge:
        logger.info("已指定 --no-merge，跳过合并。")
    elif all_csv.exists():
        logger.info("合并文件已存在，跳过合并：%s", all_csv.name)
    elif downloaded:
        logger.info("合并 %d 个年份文件 ...", len(downloaded))
        frames = [pd.read_csv(p, low_memory=False) for p in sorted(downloaded)]
        df_all = pd.concat(frames, ignore_index=True)
        df_all.to_csv(all_csv, index=False)
        logger.info("合并完成：%d 条 -> %s", len(df_all), all_csv.name)
    else:
        logger.warning("无任何年份数据可合并")

    # ---- 摘要统计 ----
    if all_csv.exists():
        logger.info("生成数据质量摘要 ...")
        df_all = pd.read_csv(all_csv, low_memory=False)
        meta = summarize(df_all)
        meta["downloaded_at"] = datetime.now().isoformat()
        meta["source"] = (
            "https://data.cityofchicago.org/Public-Safety/"
            "Crimes-2001-to-Present/ijzp-q8t2"
        )
        meta["dataset_id"] = DATASET_ID
        meta_file = args.out_dir / "metadata.json"
        meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("摘要已写入 %s", meta_file.name)
        logger.info("  总记录数: %s", meta["n_records"])
        logger.info("  唯一坐标率: %s", meta.get("unique_coord_ratio"))
        logger.info("  类型数: %s", meta.get("n_types"))
    else:
        logger.warning("未找到合并文件，跳过摘要统计")

    # ---- 性能测试子集 ----
    if args.sample_sizes and all_csv.exists():
        sample_dir = args.out_dir / "samples"
        sample_dir.mkdir(parents=True, exist_ok=True)
        sizes = [int(s.strip()) for s in args.sample_sizes.split(",") if s.strip()]
        df_all = pd.read_csv(all_csv, low_memory=False)
        for size in sizes:
            if size > len(df_all):
                logger.warning("抽样规模 %d 超过总量 %d，跳过", size, len(df_all))
                continue
            sample = df_all.sample(n=size, random_state=42).reset_index(drop=True)
            out = sample_dir / f"chicago_crime_{size}.csv"
            sample.to_csv(out, index=False)
            logger.info("性能测试子集已生成：%d 条 -> %s", size, out.name)

    logger.info("全部完成。")


if __name__ == "__main__":
    setup_logging()
    main()
