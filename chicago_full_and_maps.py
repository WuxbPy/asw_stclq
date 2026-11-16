#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
芝加哥案例补充：全量 826k 全局矩阵 + 局部 ASW-STCLQ 热点地图
========================================================
1. 用全量 826,073 条重算全局矩阵（关闭 / 启用属性加权），作为"全量矩阵"；
2. 用全量数据计算局部 ASW-STCLQ，绘制若干类型对的局部热点地图。

输出：
  chicago_results/full_global_{noattr,attr}.csv   全量矩阵（无显著性，仅点位值）
  chicago_results/full_gclq_{noattr,attr}.npy     全量矩阵数组
  chicago_results/full_summary.json               关键单元格汇总
  figures/fig_chicago_maps.png                    局部热点地图（2x2）
"""
import contextlib
import io
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

from ASW_STCLQ import (ASW_STCLQ, AttributeSpec, AttributeType,          # noqa: E402
                   AttributeBandwidthSelector)

HERE = Path(__file__).parent
DATA = HERE / 'chicago_asw_stclq_data' / 'chicago_asw_stclq.npz'
OUT = HERE / 'chicago_results'
OUT.mkdir(exist_ok=True)
FIG = HERE / 'figures' / 'fig_chicago_maps.png'
BW = 500.0

TYPE_NAMES = {1: 'Homicide', 2: 'Criminal Sexual Assault', 3: 'Robbery',
              4: 'Aggravated Assault', 5: 'Aggravated Battery', 6: 'Burglary',
              7: 'Theft', 8: 'Motor Vehicle Theft', 9: 'Arson'}
SHORT = {1: 'Homicide', 2: 'Sex. Assault', 3: 'Robbery', 4: 'Agg. Assault',
         5: 'Agg. Battery', 6: 'Burglary', 7: 'Theft', 8: 'MV Theft', 9: 'Arson'}


def log(m):
    print(m, flush=True)


def make_model(specs, use_attr):
    return ASW_STCLQ(attribute_specs=specs, use_attribute_weights=use_attr,
                 spatial_cutoff_factor=3.0, verbose=False)


def main():
    t_all = time.time()
    d = np.load(DATA)
    coords, types, attrs = d['coords'], d['types'].astype(np.int64), d['attributes']
    N = len(coords)
    log(f'N = {N:,}')

    bw = float(AttributeBandwidthSelector.silverman_rule(attrs[:, 0]))
    specs = [
        AttributeSpec('hour', AttributeType.CONTINUOUS, bandwidth=bw),
        AttributeSpec('location_type', AttributeType.CATEGORICAL),
        AttributeSpec('arrest', AttributeType.BINARY),
        AttributeSpec('domestic', AttributeType.BINARY),
    ]

    # ---- 1. 全量全局矩阵 ----
    gstore = {}
    for tag, ua in (('noattr', False), ('attr', True)):
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            g = make_model(specs, ua).single_period_global_asw_stclq(coords, types, attrs, BW)['mc_gclq']
        gstore[tag] = g
        np.save(OUT / f'full_gclq_{tag}.npy', g)
        rows = [{'source': TYPE_NAMES[i + 1], 'target': TYPE_NAMES[j + 1],
                 'MC_CLQ': round(float(g[i, j]), 4)} for i in range(9) for j in range(9)]
        pd.DataFrame(rows).to_csv(OUT / f'full_global_{tag}.csv', index=False,
                                  encoding='utf-8-sig')
        log(f'  full global {tag}: {time.time()-t0:.1f}s | diag=' +
            ', '.join(f'{SHORT[i+1]} {g[i, i]:.3f}' for i in range(9)))

    # ---- 2. 全量局部 CLQ ----
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        res = make_model(specs, True).single_period_local_asw_stclq(coords, types, attrs, BW)
    lclq = res['mc_lclq']
    log(f'  full local (attr): {time.time()-t0:.1f}s, shape={lclq.shape}')

    # ---- 3. 热点地图 ----
    pairs = [(1, 1), (3, 3), (7, 7), (7, 6)]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 10.5))
    for ax, (s, t) in zip(axes.ravel(), pairs):
        m = types == s
        vals = lclq[m, s - 1, t - 1]
        x, y = coords[m, 0], coords[m, 1]
        sc = ax.scatter(x, y, c=vals, cmap='RdBu_r', vmin=0.4, vmax=1.6,
                        s=3 if m.sum() > 50000 else 8, alpha=0.55, linewidths=0)
        ax.set_title(f'{SHORT[s]} points: local ASW-STCLQ  {SHORT[s]} $\\rightarrow$ {SHORT[t]}'
                     f'   (n = {int(m.sum()):,})', fontsize=11)
        ax.set_aspect('equal')
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ('top', 'right', 'bottom', 'left'):
            ax.spines[sp].set_visible(False)
        cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
        cb.set_label('local ASW-STCLQ', fontsize=9)
        cb.ax.tick_params(labelsize=8)
    fig.suptitle('Local ASW-STCLQ hotspots, Chicago crime (2015\u20132022, attribute-weighted, 500 m)',
                 fontsize=13, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(FIG, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    log(f'  map -> {FIG}')

    # ---- 4. 汇总 ----
    g_na, g_a = gstore['noattr'], gstore['attr']
    summary = {
        'n_points': int(N),
        'bandwidth': BW,
        'full_matrix_diag_noattr': {SHORT[i + 1]: round(float(g_na[i, i]), 4) for i in range(9)},
        'full_matrix_diag_attr': {SHORT[i + 1]: round(float(g_a[i, i]), 4) for i in range(9)},
        'full_homicide_row_noattr': [round(float(g_na[0, j]), 4) for j in range(9)],
        'full_theft_row_noattr': [round(float(g_na[6, j]), 4) for j in range(9)],
        'full_burglary_self_noattr': round(float(g_na[5, 5]), 4),
        'full_burglary_self_attr': round(float(g_a[5, 5]), 4),
        'elapsed_sec': round(time.time() - t_all, 1),
    }
    (OUT / 'full_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    log(f'完成，耗时 {summary["elapsed_sec"]}s')


if __name__ == '__main__':
    main()
