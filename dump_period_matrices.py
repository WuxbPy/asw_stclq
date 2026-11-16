#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
导出逐期（32 个季度）完整 9x9 全局共位矩阵（供补充材料 S5 / S7 使用）
======================================================================

背景
----
``revision_chicago.py::task_multiperiod`` 的循环体内已经算出并保存了每期的完整
9x9 矩阵（``mats[int(p)] = g``），但只用于计算相邻期相关性，
**从未落盘**——落盘的 ``chicago_per_period.csv`` 只有 4 个标量。

本脚本以**完全相同的口径**复算这 32 个矩阵并落盘：

- 抽样：``n=100000, seed=42``（与 task_multiperiod 一致）
- 模型：``make_specs(0.391)`` + ``use_attribute_weights=False``
        + ``spatial_cutoff_factor=3.0``（与逐期口径一致）
- 带宽：``BANDWIDTH = 500`` m
- 期数门限：``msk.sum() < 200`` 的期跳过（与 task_multiperiod 一致）

产物
----
- ``revision_results/chicago_per_period_matrices.csv``
      长表： period, year, quarter, source, target, mc_clq
- ``revision_results/chicago_per_period_matrices.npz``
      三维数组 mats[p] = 9x9，键 ``periods`` 给出期号顺序

Author: ASW-STCLQ Team
Date: 2026-10
"""

import contextlib
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd

import revision_chicago as R


def main():
    t0 = time.time()
    coords, types, attrs, tp = R.load_data()
    idx = R.sample_idx(len(coords), 100000, 42)
    c, t, a, tt = coords[idx], types[idx], attrs[idx], tp[idx]

    periods = np.unique(tt)
    specs = R.make_specs(0.391)
    model = R.make_model(specs, False)

    names = [R.TYPE_NAMES[i] for i in range(1, 10)]
    mats, kept = {}, []
    rows = []
    for p in periods:
        msk = tt == p
        if msk.sum() < 200:
            continue
        g = R.global_matrix(model, c[msk], t[msk], a[msk], R.BANDWIDTH)
        mats[int(p)] = g
        kept.append(int(p))
        for i in range(9):
            for j in range(9):
                rows.append({
                    'period': int(p),
                    'year': 2015 + (int(p) - 1) // 4,
                    'quarter': (int(p) - 1) % 4 + 1,
                    'n': int(msk.sum()),
                    'source': names[i],
                    'target': names[j],
                    'mc_clq': round(float(g[i, j]), 4),
                })
        R.log(f'  period {int(p):2d}  n={int(msk.sum()):5d}  '
              f'theft->burglary={g[R.SRC - 1, R.TGT - 1]:.4f}')

    df = pd.DataFrame(rows)
    out_csv = R.OUT_DIR / 'chicago_per_period_matrices.csv'
    df.to_csv(out_csv, index=False, encoding='utf-8-sig')

    arr = np.stack([mats[k] for k in kept])
    np.savez_compressed(R.OUT_DIR / 'chicago_per_period_matrices.npz',
                        periods=np.array(kept), mats=arr,
                        type_names=np.array(names))

    R.log(f'\n写出 {out_csv}  ({len(df)} 行 = {len(kept)} 期 x 81)')
    R.log(f'写出 chicago_per_period_matrices.npz  形状 {arr.shape}')
    R.log(f'总耗时 {time.time() - t0:.1f} s')

    # ---- 自检：与已落盘的标量口径逐期比对
    ref = pd.read_csv(R.OUT_DIR / 'chicago_per_period.csv', encoding='utf-8-sig')
    ok = True
    for _, r in ref.iterrows():
        p = int(r['period'])
        if p not in mats:
            continue
        g = mats[p]
        checks = [('theft_to_burglary', g[R.SRC - 1, R.TGT - 1]),
                  ('theft_self', g[6, 6]),
                  ('burglary_self', g[5, 5]),
                  ('matrix_std', float(np.std(g)))]
        for cname, val in checks:
            if abs(round(float(val), 4) - round(float(r[cname]), 4)) > 1e-9:
                R.log(f'  !! 期 {p} {cname} 不一致: {val:.4f} vs {r[cname]}')
                ok = False
    R.log('自检：与 chicago_per_period.csv 逐期逐指标比对 ' + ('全部一致 ✓' if ok else '存在不一致 ✗'))


if __name__ == '__main__':
    main()
