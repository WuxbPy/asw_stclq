#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rev2_s7_fast.py -- Fast replacement for rev2_s7_chicago_replication.py
=======================================================================

Same two jobs as ``rev2_s7_chicago_replication.py`` but built on a
geometry-only pair list so that a permutation draw costs one O(|P|) numba
pass instead of a full rebuild of the sparse weight matrix.

(1) Table 13 (formerly Table 8) recomputed with the *correct* calibrated null.
    The reference ``chicago_case_study.py`` permuted column 0 (hour) for every
    condition; Eq. (9) requires the conditioning attribute itself to be
    permuted.  Both variants are reported side by side so that the size of the
    correction is visible.

(2) Independent replication of the residential condition on six disjoint
    partitions (random halves, north/south, 2015-2018 / 2019-2022).

Outputs: revision2_results/S7_table13_corrected.csv
         revision2_results/S7_replication.csv
"""

import os
os.environ.setdefault("NUMBA_NUM_THREADS", "24")

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import rev2_utils as U                 # noqa: E402

OUT = REPO / "revision2_results"
OUT.mkdir(exist_ok=True)

K = 9
SRC, TGT = 6, 5
BW, CUT = 500.0, 1500.0
KINDS = np.array([U.CONT, U.CAT, U.BIN, U.BIN], np.int64)
BWS = np.array([0.391, 1.0, 1.0, 1.0], np.float64)
RANGES = np.array([23.0, 1.0, 1.0, 1.0], np.float64)
M_ATTR = 4

CONDITIONS = [
    ("street", 1, 1),
    ("residence", 1, 0),
    ("commercial", 1, 4),
    ("parking", 1, 2),
    ("arrested", 2, 1),
    ("domestic", 3, 1),
]


# ---------------------------------------------------------------------------
# geometry-only pair list
# ---------------------------------------------------------------------------
@njit(cache=False)
def _geo_kernel(x, y, bw, cutoff, indptr, indices):
    P = indptr[-1]
    rows = np.zeros(P, np.int32)
    cols = np.zeros(P, np.int32)
    ws = np.zeros(P, np.float64)
    for i in range(x.shape[0]):
        k = indptr[i]
        for p in range(indptr[i], indptr[i + 1]):
            j = indices[p]
            if j == i:
                k += 1
                continue
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            d = np.sqrt(dx * dx + dy * dy)
            if d > cutoff:
                k += 1
                continue
            w = np.exp(-0.5 * (d / bw) ** 2)
            if w <= 1e-10:
                k += 1
                continue
            rows[k] = i
            cols[k] = j
            ws[k] = w
            k += 1
    return rows, cols, ws


@njit(cache=False, parallel=True)
def _fill_w(rows, cols, base, ws, zc, kind, bw, rng_, out):
    for p in prange(rows.shape[0]):
        if ws[p] <= 0.0:
            out[p] = 0.0
            continue
        zi = zc[rows[p]]
        zj = zc[cols[p]]
        if kind == 0:
            d = (zi - zj) / bw
            k = np.exp(-0.5 * d * d)
        elif kind == 1 or kind == 3:
            k = 1.0 if zi == zj else 0.0
        else:
            d = (zi - zj) / rng_
            ad = abs(d)
            k = 1.0 - ad if ad < 1.0 else 0.0
        out[p] = base[p] + ws[p] * k / M_ATTR


class Geo:
    """Geometry-only pair list with the attribute kernels of 3 columns fixed."""

    def __init__(self, coords, attrs, cut=CUT):
        x, y, ps = U.project(coords, cut)
        self.x, self.y = x, y
        rows, cols, ws = _geo_kernel(x, y, BW, cut, ps.indptr, ps.indices)
        self.rows, self.cols, self.ws = rows, cols, ws
        self.indptr = ps.indptr
        self.z = attrs.astype(np.float64)
        self.base = [self._base_without(c) for c in range(M_ATTR)]
        self.out = np.empty(rows.shape[0], np.float64)

    def _kernel(self, col):
        zi = self.z[self.rows, col]
        zj = self.z[self.cols, col]
        kind = KINDS[col]
        if kind == U.CONT:
            d = (zi - zj) / BWS[col]
            k = np.exp(-0.5 * d * d)
        elif kind in (U.CAT, U.BIN):
            k = (zi == zj).astype(np.float64)
        else:
            d = np.abs((zi - zj) / RANGES[col])
            k = np.maximum(0.0, 1.0 - d)
        return k

    def _base_without(self, skip):
        acc = np.zeros(self.rows.shape[0], np.float64)
        for c in range(M_ATTR):
            if c == skip:
                continue
            acc += self._kernel(c)
        return self.ws * acc / M_ATTR

    def local(self, col, zc):
        _fill_w(self.rows, self.cols, self.base[col], self.ws, zc,
                KINDS[col], BWS[col], RANGES[col], self.out)
        loc = U._local_chunk(self.rows, self.cols, self.out, self.indptr,
                             self.labels, K)
        v = loc[:, SRC, TGT] / self.p_tgt
        return v[self.labels == SRC]

    def set_labels(self, labels):
        self.labels = np.asarray(labels, np.int64)
        self.p_tgt = np.bincount(self.labels, minlength=K)[TGT] / self.labels.shape[0]


def bh(p):
    p = np.asarray(p, float)
    n = p.size
    o = np.argsort(p)
    r = p[o] * n / (np.arange(n) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    q = np.empty(n)
    q[o] = np.clip(r, 0, 1)
    return q


def analyse(geo, labels, attrs, conds, n_perm=99, seed=42, tag="", naive=True):
    geo.set_labels(labels)
    zcol = geo.z
    src_mask = labels == SRC
    rows = []

    obs = {}
    for name, col, val in conds:
        v = geo.local(col, zcol[:, col])
        obs[name] = v

    for name, col, val in conds:
        v = obs[name]
        zs = attrs[src_mask]
        m = zs[:, col] == val
        n_g = int(m.sum())
        if n_g < 5 or (~m).sum() < 5:
            rows.append(dict(tag=tag, condition=name, n_group=n_g))
            continue
        diff = float(v[m].mean() - v[~m].mean())

        # naive group-label permutation (as in the reference script)
        p_naive = np.nan
        if naive:
            rng = np.random.default_rng(seed + 1)
            cnt, n_src = 0, v.shape[0]
            for _ in range(n_perm):
                pm = rng.permutation(n_src)
                if (v[pm[:n_g]].mean() - v[pm[n_g:]].mean()) >= diff:
                    cnt += 1
            p_naive = (cnt + 1) / (n_perm + 1)

        # calibrated test: permute the *conditioning* column, Eq. (9)
        rng = np.random.default_rng(seed + 23)
        cnt_c, n_valid = 0, 0
        for _ in range(n_perm):
            zp = rng.permutation(zcol[:, col])
            lp = geo.local(col, zp)
            ok = zp[src_mask] == val
            if ok.sum() < 5 or (~ok).sum() < 5:
                continue
            n_valid += 1
            cnt_c += (lp[ok].mean() - lp[~ok].mean()) >= diff
        p_cal = (cnt_c + 1) / (n_valid + 1) if n_valid else np.nan

        rows.append(dict(tag=tag, condition=name, n_group=n_g,
                         mean_group=float(v[m].mean()),
                         mean_rest=float(v[~m].mean()), diff=diff,
                         p_naive=p_naive, p_calibrated=p_cal,
                         n_valid=n_valid))
        print(f"    {tag:16s} {name:11s} n={n_g:5d} D={diff:+.3f} "
              f"p_naive={p_naive:.3f} p_cal={p_cal:.3f}", flush=True)

    df = pd.DataFrame(rows)
    if "p_calibrated" in df:
        df["q_calibrated"] = bh(df["p_calibrated"].fillna(1.0).values)
        if naive:
            df["q_naive"] = bh(df["p_naive"].fillna(1.0).values)
    return df


def load(n=50000, seed=49):
    d = np.load(REPO / "chicago_asw_stclq_data" / "chicago_asw_stclq.npz")
    coords, types = d["coords"], d["types"].astype(np.int64) - 1
    attrs, per = d["attributes"], d["time_periods"]
    idx = np.sort(np.random.default_rng(seed).choice(len(coords), size=n, replace=False))
    return coords[idx], types[idx], attrs[idx], per[idx]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="both", choices=["1", "2", "3", "both"])
    args = ap.parse_args()
    t0 = time.time()
    coords, types, attrs, per = load()

    geo = Geo(coords, attrs)
    print(f"n={len(coords)}  pairs={geo.rows.shape[0]:,}  "
          f"setup={time.time()-t0:.1f}s", flush=True)

    # ---- validation against the reference implementation ----
    _, _, ps = U.project(coords, CUT)
    ps.z = attrs.copy()
    ref = U.local_ab(ps, types, K, SRC, TGT, BW, CUT, list(KINDS), list(BWS), list(RANGES))
    geo.set_labels(types)
    fast = geo.local(1, attrs[:, 1].astype(np.float64))
    print(f"validation: max|diff| = {np.max(np.abs(ref - fast)):.3e}", flush=True)
    del ps, ref

    # ---- (1) corrected Table 13 ----
    if args.part in ("1", "both"):
        print("== (1) Table 13 recomputed with the corrected null ==", flush=True)
        t1 = time.time()
        df = analyse(geo, types, attrs, CONDITIONS, n_perm=99, seed=42, tag="full50k")
        df.to_csv(OUT / "S7_table13_corrected.csv", index=False)
        print(f"  elapsed {time.time()-t1:.0f}s", flush=True)
        print(df.round(4).to_string(index=False), flush=True)

    # ---- (2) replication ----
    if args.part in ("2", "both"):
        print("== (2) replication of the residential condition ==", flush=True)
        rng = np.random.default_rng(2026)
        perm = rng.permutation(len(coords))
        halves = np.array_split(perm, 2)
        med_lat = np.median(coords[:, 1])
        splits = []
        for k, h in enumerate(halves):
            splits.append((f"random_half_{k+1}", h))
        splits.append(("north_half", np.where(coords[:, 1] >= med_lat)[0]))
        splits.append(("south_half", np.where(coords[:, 1] < med_lat)[0]))
        splits.append(("period_2015_2018", np.where(per <= 16)[0]))
        splits.append(("period_2019_2022", np.where(per >= 17)[0]))
        splits.append(("pooled_2015_2022", np.arange(len(coords))))

        conds = [("residence", 1, 0), ("street", 1, 1)]
        out = []
        for name, m in splits:
            t2 = time.time()
            g = Geo(coords[m], attrs[m])
            d = analyse(g, types[m], attrs[m], conds, n_perm=99, seed=42,
                        tag=name, naive=False)
            d["n"] = int(m.size)
            out.append(d)
            print(f"  {name:16s} n={m.size:6d} ({time.time()-t2:.0f}s)", flush=True)
            pd.concat(out, ignore_index=True).to_csv(
                OUT / "S7_replication.csv", index=False)
            del g
        dfr = pd.concat(out, ignore_index=True)
        dfr.to_csv(OUT / "S7_replication.csv", index=False)
        print(dfr.round(3).to_string(index=False), flush=True)
    # ---- (3) fine resolution for the two non-null conditions ----
    if args.part in ("3", "both"):
        print("== (3) B = 999 for the two non-null conditions ==", flush=True)
        sub = [c for c in CONDITIONS if c[0] in ("residence", "domestic")]
        t3 = time.time()
        dff = analyse(geo, types, attrs, sub, n_perm=999, seed=42, tag="full50k_b999")
        dff.to_csv(OUT / "S7_table13_fine.csv", index=False)
        print(f"  elapsed {time.time()-t3:.0f}s", flush=True)
        print(dff.round(4).to_string(index=False), flush=True)

    print(f"total {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
