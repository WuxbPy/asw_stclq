#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_fig1_framework.py -- Figure 1 (research framework / workflow diagram).

Reviewer 3 (point 4) asks for an overarching visual aid -- a research framework,
methodological flowchart, or analytical workflow.  This script draws it as a
four-stage pipeline (input -> weights -> statistics -> inference) with a
validation track underneath (simulation / real-data case / scale diagnostic).

Revision of November 2026
-------------------------
* Mathematical notation is set in mathtext, never with ASCII underscores:
  w_s -> $w_{s}$, ASW-STCLQ_AB -> ASW-STCLQ$_{\\mathrm{AB}}$, p_B -> $p_{B}$.
* Orthogonal connector routing computed from the box geometry; every arrow stops
  GAP units short of a frame and no connector starts in empty space.
* Every line is its own Text object, and the script searches for the largest
  body size that keeps every line inside its frame -- horizontally and
  vertically -- then reports the size that actually reaches the page.  Nothing
  is silently clipped.

Output: figures/fig1_framework.png (400 dpi) and .pdf (vector)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "figures"
OUT.mkdir(exist_ok=True)

# Math in the same sans-serif family as the running text, italic variables.
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["mathtext.default"] = "it"

# --------------------------------------------------------------------------
# Canvas: 1 data unit = 0.1 inch in both directions, so a square in data
# coordinates is a square on paper and the rounded corners are circular.
# The canvas is placed at 17.5 cm (full journal width).
# --------------------------------------------------------------------------
W, H = 7.2, 8.3
XMAX, YMAX = 72.0, 83.0
PT_PER_UNIT = 7.2

GREY = "#f4f4f4"
EDGE = "#4a4a4a"
DARK = "#111111"
ACC = "#dbe4ee"

LS = 1.26                 # line spacing
TITLE_DY = 1.9            # box top -> title
BODY_DY = 3.9             # box top -> first body line
GAP = 0.45                # connector clearance from a frame
PAD_L, PAD_R = 1.4, 1.0   # text padding inside a frame

fig, ax = plt.subplots(figsize=(W, H))

# --------------------------------------------------------------------------
# Content: (x, y, w, h, title, lines, face colour)
# --------------------------------------------------------------------------
BOXES = [
    (1.2, 74.2, 69.6, 7.8,
     "①  Input: categorical point pattern with non-spatial attributes",
     [r"$N$ points  $\{(x_{i},y_{i}),\ t_{i},\ \mathrm{type}_{i}\in\{A,B,\ldots\},"
      r"\ z_{i}=(z_{i1},\ldots,z_{iM})\}$",
      r"$z$ continuous / categorical / ordinal / binary   ·   4 kernel types"],
     GREY),

    (1.2, 55.0, 33.0, 15.6, "②  Threefold weight  (Eq. 1)",
     [r"$w_{ij}=w_{s}(d_{ij})\cdot w_{t}(\Delta t_{ij})\cdot w_{a}(z_{i},z_{j})$",
      "",
      r"$w_{s}$  Gaussian kernel, cut at $3b_{s}$",
      r"$w_{t}$  none / inverse-Δt / exp(τ)",
      r"$w_{a}$  mean of $M$ attribute kernels",
      r"      inside the $s$-neighbourhood"],
     GREY),

    (37.2, 55.0, 33.6, 15.6, "③  Statistics",
     [r"Global  ASW-STCLQ$_{\mathrm{AB}}$ → $K\times K$ (4)",
      r"Local  ASW-STLCLQ$_{i}$ → $N\times K\times K$ (5)",
      r"Multi-period → $K\times K\times T$ (6)",
      "",
      r"Identity  $\Sigma_{B}\;\mathrm{GCLQ}_{\mathrm{AB}}\;p_{B}=1$",
      r"             (implementation check)"],
     GREY),

    (1.2, 35.55, 33.0, 15.6, "④a  Inference: global association",
     ["Monte-Carlo label permutation (7)",
      r"one-tailed $p$, attraction direction",
      r"BH-FDR over declared $K^{2}$ families",
      "",
      r"Resolution $p\geq 1/(B+1)$: $B$ must",
      "exceed the FDR floor (Sec. 2.3.2)"],
     GREY),

    (37.2, 35.55, 33.6, 15.6, "④b  Inference: conditional localisation",
     ["Naive group-label test: invalid",
      "under weighting (Type I 0.145–0.175)",
      "",
      "Attribute-conditional permutation",
      "  (Eqs. 8–9)",
      r"permute $z$, rebuild weights+groups",
      r"→ calibrated $p$, power preserved"],
     GREY),

    (1.2, 14.075, 22.4, 17.6, "⑤  Validation",
     ["Controlled simulation",
      "· size and power",
      "· 3 baselines",
      "· bandwidth rules",
      "· other mechanisms",
      "· prevalence sweep",
      "· aggregation"],
     GREY),

    (24.8, 14.075, 22.4, 17.6, "⑥  Real-data case",
     ["Chicago case study",
      "· 826,073 records",
      "· 9 types, 4 attributes",
      "· matrix + FDR",
      "· conditional test",
      "· 32 quarters",
      "· full vs subset",
      "· split-sample"],
     GREY),

    (48.4, 14.075, 22.4, 17.6, "⑦  Scale diagnostic",
     [r"Capture  $\rho=\bar{k}(b_{s})/N$",
      r"· $\rho>1\%$: compression",
      r"· report $\rho$, $\bar{k}$ each time",
      "· attenuation curve",
      "· 1% is a convention,",
      "   not a derived bound"],
     GREY),

    (1.2, 0.6, 69.6, 9.6,
     "⑧  Output: attribute-stratified co-location profile, calibrated inference",
     ["Scope: enrichment within attribute-similar neighbourhoods—not net co-location",
      "after controlling for attributes. Shared-environment clustering cannot be",
      "separated by the statistic alone."],
     ACC),
]

CHECKS = []      # (text object, x_left, x_right, y_top, y_bottom, source)
GEOM = {}


def build(fs):
    """Redraw everything at body size `fs`."""
    ax.clear()
    ax.set_xlim(0, XMAX)
    ax.set_ylim(0, YMAX)
    ax.axis("off")
    CHECKS.clear()
    GEOM.clear()

    tfs = fs * 1.065
    line = fs * LS / PT_PER_UNIT
    text_h = fs * 1.18 / PT_PER_UNIT

    for i, (x, y, w, h, title, lines, fc) in enumerate(BOXES):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4",
            linewidth=0.8, edgecolor=EDGE, facecolor=fc,
            mutation_aspect=1.0, clip_on=False))
        ax.text(x + PAD_L, y + h - TITLE_DY, title, fontsize=tfs,
                fontweight="bold", color=DARK, va="top", ha="left")
        for j, ln in enumerate(lines):
            if not ln:
                continue
            yt = y + h - BODY_DY - j * line
            t = ax.text(x + PAD_L, yt, ln, fontsize=fs, color=DARK,
                        va="top", ha="left")
            CHECKS.append((t, x + PAD_L, x + w - PAD_R, yt, yt - text_h, ln))
        GEOM[i] = dict(x=x, y=y, w=w, h=h, cx=x + w / 2.0, cy=y + h / 2.0)

    b1, b2, b3, b4a, b4b, b5, b6, b7, b8 = (GEOM[i] for i in range(9))

    def seg(x1, y1, x2, y2):
        ax.plot([x1, x2], [y1, y2], color=EDGE, linewidth=0.9,
                solid_capstyle="projecting", zorder=1)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=8, linewidth=0.9,
                                     color=EDGE, shrinkA=0, shrinkB=0, zorder=2))

    mid12 = (b1["y"] + b2["y"] + b2["h"]) / 2.0
    seg(b1["cx"], b1["y"], b1["cx"], mid12)
    seg(b2["cx"], mid12, b3["cx"], mid12)
    arrow(b2["cx"], mid12, b2["cx"], b2["y"] + b2["h"] + GAP)
    arrow(b3["cx"], mid12, b3["cx"], b3["y"] + b3["h"] + GAP)

    arrow(b2["cx"], b2["y"], b2["cx"], b4a["y"] + b4a["h"] + GAP)
    arrow(b3["cx"], b3["y"], b3["cx"], b4b["y"] + b4b["h"] + GAP)

    arrow(b4a["x"] + b4a["w"] + GAP, b4a["cy"], b4b["x"] - GAP, b4b["cy"])

    bus_a = (b4a["y"] + b5["y"] + b5["h"]) / 2.0
    seg(b4a["cx"], b4a["y"], b4a["cx"], bus_a)
    seg(b4b["cx"], b4b["y"], b4b["cx"], bus_a)
    seg(b5["cx"], bus_a, b7["cx"], bus_a)
    for b in (b5, b6, b7):
        arrow(b["cx"], bus_a, b["cx"], b["y"] + b["h"] + GAP)

    bus_b = (b5["y"] + b8["y"] + b8["h"]) / 2.0
    for b in (b5, b6, b7):
        seg(b["cx"], b["y"], b["cx"], bus_b)
    seg(b5["cx"], bus_b, b7["cx"], bus_b)
    arrow(b6["cx"], bus_b, b6["cx"], b8["y"] + b8["h"] + GAP)


def audit(fs, verbose=False):
    """Count horizontal and vertical overflow at body size `fs`."""
    build(fs)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    bad_h = 0
    worst = 1e9
    for t, x0, x1, yt, yb, src in CHECKS:
        bb = t.get_window_extent(r)
        p0 = inv.transform((bb.x0, bb.y0))
        p1 = inv.transform((bb.x1, bb.y1))
        slack = x1 - (x0 + (p1[0] - p0[0]))
        worst = min(worst, slack)
        if slack < 0:
            bad_h += 1
            if verbose:
                print(f"  H-overflow {-slack:5.2f} u :: {src[:70]}")

    line = fs * LS / PT_PER_UNIT
    text_h = fs * 1.18 / PT_PER_UNIT
    bad_v = 0
    for i, (x, y, w, h, title, lines, fc) in enumerate(BOXES):
        n = len([ln for ln in lines if ln])
        y_last = y + h - BODY_DY - (n - 1) * line - text_h
        if y_last < y + 0.35:
            bad_v += 1
            if verbose:
                print(f"  V-overflow box {i+1}: {y_last:.2f} < {y + 0.35:.2f}")
    return bad_h, bad_v, worst


print("body size scan")
chosen = None
for fs in (10.4, 10.2, 10.0, 9.8, 9.6, 9.4, 9.2, 9.0, 8.8):
    bad_h, bad_v, worst = audit(fs)
    ok = (bad_h == 0 and bad_v == 0)
    print(f"  fs={fs:4.1f} pt  H={bad_h:2d}  V={bad_v}  "
          f"min slack={worst:5.2f} u  {'OK' if ok else '--'}")
    if ok:
        chosen = fs
        break

assert chosen is not None, "no candidate size fits"
print(f"\nchosen: body {chosen} pt, title {chosen * 1.065:.1f} pt")
audit(chosen, verbose=True)
print(f"effective on the page at 17.5 cm: {chosen * 17.5 / (2.54 * W):.2f} pt")

fig.subplots_adjust(0, 0, 1, 1)
fig.savefig(OUT / "fig1_framework.png", dpi=400, facecolor="white",
            bbox_inches="tight", pad_inches=0.04)
fig.savefig(OUT / "fig1_framework.pdf", facecolor="white",
            bbox_inches="tight", pad_inches=0.04)
print("written", OUT / "fig1_framework.png")
