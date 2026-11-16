#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Redraw Figure 4 (local ASW-STCLQ hotspot maps) with panel labels (a)-(d).

Addresses reviewer comments R3-1 (figures lacking subfigure labels) and R2-6
(over-detailed figure titles).  The suptitle is dropped because the caption in
the manuscript already states the dataset, weighting and bandwidth; panel titles
are reduced to one short line so that they no longer collide.

Run from the repository root:  python revision2/fig4_chicago_maps.py
"""
import contextlib
import io
import sys
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from ASW_STCLQ import (ASW_STCLQ, AttributeSpec, AttributeType,   # noqa: E402
                       AttributeBandwidthSelector)

DATA = HERE / "chicago_asw_stclq_data" / "chicago_asw_stclq.npz"
FIG = HERE / "figures" / "fig_chicago_maps.png"
BW = 500.0

SHORT = {1: "Homicide", 2: "Sex. assault", 3: "Robbery", 4: "Agg. assault",
         5: "Agg. battery", 6: "Burglary", 7: "Theft", 8: "MV theft",
         9: "Arson"}

PAIRS = [(1, 1), (3, 3), (7, 7), (7, 6)]
TAGS = "abcd"


def main():
    d = np.load(DATA)
    coords, types, attrs = d["coords"], d["types"].astype(np.int64), d["attributes"]
    print(f"N = {len(coords):,}", flush=True)

    bw = float(AttributeBandwidthSelector.silverman_rule(attrs[:, 0]))
    specs = [
        AttributeSpec("hour", AttributeType.CONTINUOUS, bandwidth=bw),
        AttributeSpec("location_type", AttributeType.CATEGORICAL),
        AttributeSpec("arrest", AttributeType.BINARY),
        AttributeSpec("domestic", AttributeType.BINARY),
    ]
    model = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=True,
                      spatial_cutoff_factor=3.0, verbose=False)
    with contextlib.redirect_stdout(io.StringIO()):
        res = model.single_period_local_asw_stclq(coords, types, attrs, BW)
    lclq = res["mc_lclq"]
    print(f"local array {lclq.shape}", flush=True)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 10,
        "axes.linewidth": 0.6,
    })

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 9.4))
    for tag, ax, (s, t) in zip(TAGS, axes.ravel(), PAIRS):
        m = types == s
        vals = lclq[m, s - 1, t - 1]
        x, y = coords[m, 0], coords[m, 1]
        sc = ax.scatter(x, y, c=vals, cmap="RdBu_r", vmin=0.4, vmax=1.6,
                        s=1.6 if m.sum() > 50000 else 5.0,
                        alpha=0.55, linewidths=0, rasterized=True)
        ax.set_title(f"({tag}) {SHORT[s]} $\\rightarrow$ {SHORT[t]}   "
                     f"(n = {int(m.sum()):,})", fontsize=10.5, pad=6)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_visible(False)
        cb = fig.colorbar(sc, ax=ax, fraction=0.043, pad=0.015,
                          ticks=[0.4, 0.8, 1.0, 1.2, 1.6])
        cb.set_label("local ASW-STCLQ", fontsize=9)
        cb.ax.tick_params(labelsize=8)

    fig.tight_layout(h_pad=1.0, w_pad=0.6)
    fig.savefig(FIG, dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", FIG, flush=True)


if __name__ == "__main__":
    main()
