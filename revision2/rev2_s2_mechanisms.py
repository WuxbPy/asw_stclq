#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rev2_s2_mechanisms.py -- Additional data-generating mechanisms.
==============================================================

Reviewer 4 (F3) objects that the simulation exercises a single mechanism
(attribute-interval-triggered clustering over a homogeneous Poisson
background), so the "incremental value" claim is specific to that scenario.
Reviewer 2 (point 4) additionally asks how the permutation procedure behaves
when attributes are spatially clustered or strongly tied to the type label.

Three further mechanisms are implemented here.

S2a  Categorical condition.  Only A points whose categorical attribute equals
     "residential" attract B points; the attribute kernel is an indicator kernel
     and no attribute bandwidth has to be chosen.  This exercises the indicator
     path and the dimensional asymmetry of Eq. (3).

S2b  Clustered background.  All types are drawn from a common inhomogeneous
     (log-Gaussian-Cox-like) intensity, so the background itself is clustered
     while remaining type-neutral.  Tests whether size and power survive.

S2c  Spatially clustered attribute.  The conditioning attribute is a smooth
     random field, so the condition interval occupies contiguous sub-regions
     (attributes are spatially autocorrelated, and correlated with location).
     Tests the calibration of the naive vs the attribute-conditional
     localisation test under that dependence.

Outputs (revision2_results/):
    S2a_categorical_condition.csv
    S2b_clustered_background.csv
    S2c_spatial_attribute.csv
"""

import os
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import rev2_utils as U                 # noqa: E402

OUT = HERE.parent / "revision2_results"
OUT.mkdir(exist_ok=True)

REGION_M = 3000.0
LAT = 51.5
MPD_LAT = 111000.0
MPD_LON = 111000.0 * np.cos(np.radians(LAT))
BANDWIDTH = 300.0
CUT = 3.0 * BANDWIDTH
CLUSTER_R = 150.0
SRC, TGT, K = 0, 1, 3

N_A, N_C, N_B0 = 200, 200, 120


def _xy(rng, n):
    return rng.uniform(0, REGION_M, n), rng.uniform(0, REGION_M, n)


def _to_lonlat(x, y):
    return np.column_stack([x / MPD_LON, y / MPD_LAT + LAT])


# ---------------------------------------------------------------------------
# S2a: categorical condition
# ---------------------------------------------------------------------------
def gen_categorical(theta, seed, p_cat=(0.37, 0.28, 0.35), cond_cat=1):
    rng = np.random.default_rng(seed)
    xa, ya = _xy(rng, N_A)
    xb, yb = _xy(rng, N_B0)
    xc, yc = _xy(rng, N_C)
    ca = rng.choice(3, N_A, p=p_cat)
    cb = rng.choice(3, N_B0, p=p_cat)
    cc = rng.choice(3, N_C, p=p_cat)

    cond = ca == cond_cat
    ex, ey, ec = [], [], []
    for k in np.where(cond)[0]:
        m = rng.poisson(theta)
        if m == 0:
            continue
        r = CLUSTER_R * np.sqrt(rng.uniform(0, 1, m))
        t = rng.uniform(0, 2 * np.pi, m)
        ex.append(xa[k] + r * np.cos(t))
        ey.append(ya[k] + r * np.sin(t))
        ec.append(np.full(m, cond_cat))

    if ex:
        xb = np.concatenate([xb] + ex)
        yb = np.concatenate([yb] + ey)
        cb = np.concatenate([cb] + ec)

    x = np.concatenate([xa, xb, xc])
    y = np.concatenate([ya, yb, yc])
    types = np.concatenate([np.zeros(N_A, int), np.ones(len(xb), int),
                            np.full(N_C, 2, int)])
    z = np.concatenate([ca, cb, cc]).astype(float).reshape(-1, 1)
    return _to_lonlat(x, y), types, z, {"n_cond": int(cond.sum())}


def rep_categorical(theta, rep, n_perm, seed0):
    seed = seed0 + int(theta * 10) * 1000 + rep
    coords, types, z, meta = gen_categorical(theta, seed)
    out = {"theta": theta, "rep": rep, "n_cond": meta["n_cond"],
           "n_subset": int((z[:, 0] == 1).sum())}

    x, y, ps = U.project(coords, CUT)
    ps.z = z
    _, _, p = U.global_test(ps, types, K, BANDWIDTH, CUT, [U.CAT], [1.0], [1.0],
                            n_perm=n_perm, seed=seed, n_jobs=1)
    out["rej_asw"] = int(p[SRC, TGT] <= 0.05)

    # standard CLQ, full sample
    _, _, p0 = U.global_test(ps, types, K, BANDWIDTH, CUT, [U.CAT], [1.0], [1.0],
                             n_perm=n_perm, seed=seed, use_attr=False, n_jobs=1)
    out["rej_clq_full"] = int(p0[SRC, TGT] <= 0.05)

    # oracle hard subset: only residential (category 1) points
    m = z[:, 0] == 1
    cs, ts, zs = coords[m], types[m], z[m]
    x2, y2, ps2 = U.project(cs, CUT)
    ps2.z = zs
    _, _, p2 = U.global_test(ps2, ts, K, BANDWIDTH, CUT, [U.CAT], [1.0], [1.0],
                             n_perm=n_perm, seed=seed, use_attr=False, n_jobs=1)
    out["rej_clq_oracle"] = int(p2[SRC, TGT] <= 0.05)
    return out


def rep_categorical_local(theta, rep, n_perm, seed0):
    """Conditional localisation under a categorical condition.

    The global statistic pools the three location categories, of which only one
    carries the signal, so the global test is expected to be weak; the local
    statistic keeps the categories apart and should retain power."""
    seed = seed0 + int(theta * 10) * 1000 + rep
    coords, types, z, meta = gen_categorical(theta, seed)
    x, y, ps = U.project(coords, CUT)
    ps.z = z
    loc = U.local_ab(ps, types, K, SRC, TGT, BANDWIDTH, CUT, [U.CAT], [1.0], [1.0])
    ing = z[types == SRC, 0] == 1
    row = {"theta": theta, "rep": rep, "n_cond": meta["n_cond"]}
    if ing.sum() < 5 or (~ing).sum() < 5:
        row.update(delta=np.nan, p_naive=np.nan, p_cal=np.nan)
        return row
    delta = float(loc[ing].mean() - loc[~ing].mean())
    row["delta"] = delta

    rng = np.random.default_rng(seed + 5)
    cnt = 0
    for _ in range(n_perm):
        g = rng.permutation(ing)
        cnt += (loc[g].mean() - loc[~g].mean()) >= delta
    row["p_naive"] = (cnt + 1) / (n_perm + 1)

    rng = np.random.default_rng(seed + 6)
    cnt_c, n_valid = 0, 0
    for _ in range(n_perm):
        ap = z.copy()
        ap[:, 0] = rng.permutation(z[:, 0])
        ps.z = ap
        lp = U.local_ab(ps, types, K, SRC, TGT, BANDWIDTH, CUT, [U.CAT], [1.0], [1.0])
        ok = ap[types == SRC, 0] == 1
        if ok.sum() < 5 or (~ok).sum() < 5:
            continue
        n_valid += 1
        cnt_c += (lp[ok].mean() - lp[~ok].mean()) >= delta
    row["p_cal"] = (cnt_c + 1) / (n_valid + 1) if n_valid else np.nan
    return row


# ---------------------------------------------------------------------------
# S2b: clustered (inhomogeneous) background
# ---------------------------------------------------------------------------
def _lgcp_field(rng, n_modes=12, nu=1.5):
    """Smooth positive intensity field on [0,1]^2 (sum of random Gaussians)."""
    cx, cy = rng.uniform(0, 1, n_modes), rng.uniform(0, 1, n_modes)
    amp = rng.uniform(0.5, 1.0, n_modes) * rng.choice([-1, 1], n_modes)
    sig = rng.uniform(0.08, 0.22, n_modes)

    def f(u, v):
        s = np.zeros(len(u))
        for k in range(n_modes):
            s += amp[k] * np.exp(-((u - cx[k]) ** 2 + (v - cy[k]) ** 2) / (2 * sig[k] ** 2))
        return np.exp(nu * s)

    return f


def _sample_inhom(rng, n, f):
    """Rejection sampling from an unnormalised intensity on the unit square."""
    out_x, out_y = [], []
    got = 0
    while got < n:
        m = int((n - got) * 4 + 200)
        u, v = rng.uniform(0, 1, m), rng.uniform(0, 1, m)
        w = f(u, v)
        acc = rng.uniform(0, 1, m) < w / (w.max() + 1e-12)
        out_x.append(u[acc])
        out_y.append(v[acc])
        got += acc.sum()
    return np.concatenate(out_x)[:n] * REGION_M, np.concatenate(out_y)[:n] * REGION_M


def gen_clustered_background(theta, seed, field_seed=None):
    rng = np.random.default_rng(seed)
    f = _lgcp_field(np.random.default_rng(seed + 7 if field_seed is None else field_seed))
    xa, ya = _sample_inhom(rng, N_A, f)
    xb, yb = _sample_inhom(rng, N_B0, f)
    xc, yc = _sample_inhom(rng, N_C, f)
    za = rng.uniform(0, 10, N_A)
    zb = rng.uniform(0, 10, N_B0)
    zc = rng.uniform(0, 10, N_C)

    cond = (za >= 7) & (za <= 10)
    ex, ey, ez = [], [], []
    for k in np.where(cond)[0]:
        m = rng.poisson(theta)
        if m == 0:
            continue
        r = CLUSTER_R * np.sqrt(rng.uniform(0, 1, m))
        t = rng.uniform(0, 2 * np.pi, m)
        ex.append(xa[k] + r * np.cos(t))
        ey.append(ya[k] + r * np.sin(t))
        ez.append(np.clip(za[k] + rng.normal(0, 0.3, m), 0, 10))
    if ex:
        xb = np.concatenate([xb] + ex)
        yb = np.concatenate([yb] + ey)
        zb = np.concatenate([zb] + ez)

    x = np.concatenate([xa, xb, xc])
    y = np.concatenate([ya, yb, yc])
    types = np.concatenate([np.zeros(N_A, int), np.ones(len(xb), int),
                            np.full(N_C, 2, int)])
    z = np.concatenate([za, zb, zc]).reshape(-1, 1)
    return _to_lonlat(x, y), types, z, {"n_cond": int(cond.sum())}


def rep_clustered(theta, rep, n_perm, seed0):
    seed = seed0 + int(theta * 10) * 1000 + rep
    coords, types, z, meta = gen_clustered_background(theta, seed)
    out = {"theta": theta, "rep": rep, "n_cond": meta["n_cond"]}
    x, y, ps = U.project(coords, CUT)
    ps.z = z
    _, _, p = U.global_test(ps, types, K, BANDWIDTH, CUT, [U.CONT], [0.3], [10.0],
                            n_perm=n_perm, seed=seed, n_jobs=1)
    out["rej_asw"] = int(p[SRC, TGT] <= 0.05)
    _, _, p0 = U.global_test(ps, types, K, BANDWIDTH, CUT, [U.CONT], [0.3], [10.0],
                             n_perm=n_perm, seed=seed, use_attr=False, n_jobs=1)
    out["rej_clq_full"] = int(p0[SRC, TGT] <= 0.05)
    # illustrative statistic: does the clustered background inflate the null?
    obs, _, _ = U.global_test(ps, types, K, BANDWIDTH, CUT, [U.CONT], [0.3], [10.0],
                              n_perm=9, seed=seed, n_jobs=1)
    out["gclq_AB"] = float(obs[SRC, TGT])
    return out


# ---------------------------------------------------------------------------
# S2c: spatially clustered attribute
# ---------------------------------------------------------------------------
def _smooth_z(rng, x, y, n_modes=10):
    cx, cy = rng.uniform(0, 3000, n_modes), rng.uniform(0, 3000, n_modes)
    sig = rng.uniform(300, 900, n_modes)
    s = np.zeros(len(x))
    for k in range(n_modes):
        s += rng.uniform(-1, 1) * np.exp(-((x - cx[k]) ** 2 + (y - cy[k]) ** 2) / (2 * sig[k] ** 2))
    r = pd.Series(s).rank(method="average").to_numpy() / (len(s) + 1)
    return 10.0 * r


def gen_spatial_attr(theta, seed):
    rng = np.random.default_rng(seed)
    xa, ya = _xy(rng, N_A)
    xb, yb = _xy(rng, N_B0)
    xc, yc = _xy(rng, N_C)
    x = np.concatenate([xa, xb, xc])
    y = np.concatenate([ya, yb, yc])
    z = _smooth_z(rng, x, y)
    types = np.concatenate([np.zeros(N_A, int), np.ones(N_B0, int),
                            np.full(N_C, 2, int)])

    # conditional clustering: A points in the top 30% of z attract B
    thr = np.quantile(z[:N_A], 0.7)
    cond = z[:N_A] >= thr
    ex, ey, ez = [], [], []
    for k in np.where(cond)[0]:
        m = rng.poisson(theta)
        if m == 0:
            continue
        r = CLUSTER_R * np.sqrt(rng.uniform(0, 1, m))
        t = rng.uniform(0, 2 * np.pi, m)
        ex.append(xa[k] + r * np.cos(t))
        ey.append(ya[k] + r * np.sin(t))
        ez.append(z[k] + rng.normal(0, 0.3, m))
    if ex:
        xb = np.concatenate([xb] + ex)
        yb = np.concatenate([yb] + ey)
        z = np.concatenate([z, np.concatenate(ez)])
        types = np.concatenate([types, np.ones(len(xb) - N_B0, int)])
        x = np.concatenate([x, np.concatenate(ex)])
        y = np.concatenate([y, np.concatenate(ey)])
    return _to_lonlat(x, y), types, z.reshape(-1, 1), {"thr": float(thr)}


def _naive_cond_test(ps, types, z, n_perm, seed, lo, hi):
    v = U.local_ab(ps, types, K, SRC, TGT, BANDWIDTH, CUT, [U.CONT], [0.3], [10.0])
    inz = z[types == SRC, 0]
    ing = (inz >= lo) & (inz <= hi)
    if ing.sum() < 5 or (~ing).sum() < 5:
        return np.nan, np.nan
    obs = v[ing].mean() - v[~ing].mean()
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        g = rng.permutation(ing)
        d = v[g].mean() - v[~g].mean()
        cnt += d >= obs
    return obs, (cnt + 1) / (n_perm + 1)


def rep_spatial_attr(theta, rep, n_perm, seed0):
    seed = seed0 + 1000 * rep
    coords, types, z, meta = gen_spatial_attr(theta, seed)
    thr = meta["thr"]
    out = {"theta": theta, "rep": rep, "thr": thr}
    x, y, ps = U.project(coords, CUT)
    ps.z = z
    _, _, p = U.global_test(ps, types, K, BANDWIDTH, CUT, [U.CONT], [0.3], [10.0],
                            n_perm=n_perm, seed=seed, n_jobs=1)
    out["rej_asw_global"] = int(p[SRC, TGT] <= 0.05)

    obs_n, p_n = _naive_cond_test(ps, types, z, n_perm, seed, thr, 10.0)
    out["naive_delta"] = obs_n
    out["rej_naive"] = int(np.isfinite(p_n) and p_n <= 0.05)
    obs_c, p_c, _ = U.conditional_localisation(
        ps, types, K, SRC, TGT, 0, thr, 10.0, BANDWIDTH, CUT,
        [U.CONT], [0.3], [10.0], n_perm=n_perm, seed=seed)
    out["cal_delta"] = obs_c
    out["rej_cal"] = int(np.isfinite(p_c) and p_c <= 0.05)
    return out


# ---------------------------------------------------------------------------
def main(n_rep=200, n_perm=199, n_jobs=20):
    print("== S2a categorical condition ==")
    rows = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(rep_categorical)(th, r, n_perm, 770000)
        for th in [0.0, 1.0, 2.0] for r in range(n_rep))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "S2a_categorical_condition_raw.csv", index=False)
    agg = df.groupby("theta")[["rej_asw", "rej_clq_full", "rej_clq_oracle"]].mean().reset_index()
    agg.to_csv(OUT / "S2a_categorical_condition.csv", index=False)
    print(agg.round(3).to_string(index=False))

    print("== S2a (local) categorical condition, conditional localisation ==")
    rows = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(rep_categorical_local)(th, r, n_perm, 770000)
        for th in [0.0, 2.0] for r in range(n_rep))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "S2a_categorical_localisation_raw.csv", index=False)
    agg = df.groupby("theta")[["p_naive", "p_cal"]].apply(
        lambda d: (d <= 0.05).mean()).reset_index()
    agg["delta"] = df.groupby("theta")["delta"].mean().values
    agg.to_csv(OUT / "S2a_categorical_localisation.csv", index=False)
    print(agg.round(3).to_string(index=False))

    print("== S2b clustered background ==")
    rows = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(rep_clustered)(th, r, n_perm, 880000)
        for th in [0.0, 1.0, 2.0] for r in range(n_rep))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "S2b_clustered_background_raw.csv", index=False)
    agg = df.groupby("theta")[["rej_asw", "rej_clq_full"]].mean().reset_index()
    agg["gclq_AB"] = df.groupby("theta")["gclq_AB"].mean().values
    agg.to_csv(OUT / "S2b_clustered_background.csv", index=False)
    print(agg.round(3).to_string(index=False))

    print("== S2c spatially clustered attribute ==")
    rows = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(rep_spatial_attr)(th, r, n_perm, 990000)
        for th in [0.0, 2.0] for r in range(n_rep))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "S2c_spatial_attribute_raw.csv", index=False)
    agg = df.groupby("theta")[["rej_asw_global", "rej_naive", "rej_cal"]].mean().reset_index()
    agg["naive_delta"] = df.groupby("theta")["naive_delta"].mean().values
    agg["cal_delta"] = df.groupby("theta")["cal_delta"].mean().values
    agg.to_csv(OUT / "S2c_spatial_attribute.csv", index=False)
    print(agg.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
