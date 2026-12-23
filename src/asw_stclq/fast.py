"""
M2 fast engine v2: parallelised build + reworked attribute permutation
======================================================================

Five improvements over `fastperm.py` (the M1 version)
-----------------------------------------------------
1. **CSR build switched to scipy counting sort**
   M1 built the CSR with `np.argsort(src, kind='stable')`, measured at **51%**
   of total build time (Avon @100 m: 3.93 s / 7.72 s). Switched to
   `scipy.sparse.csr_matrix((data,(row,col)))`, which internally performs an
   O(nnz) counting sort.

2. **Distance filtering switched to a parallel Numba kernel**
   M1 used multiple passes of numpy temporary arrays (1.65 s, 21%); replaced by
   a single-pass `prange` fused computation.

3. **Attribute kernel switched to a fused Numba edge loop (row-wise CSR traversal)**
   M1 used fully vectorised numpy, producing a nnz-level temporary array per
   attribute and requiring a random gather of target-point attributes; the
   measured attribute permutation was only 0.1-1.4x. v2 uses a fused kernel with
   row-wise CSR traversal, loading the row-leading attribute only once and
   producing no large temporary arrays. **It also avoids materialising the src
   array.**

4. **Row sum switched to the "all-ones extra-column" trick**
   M1 called `np.bincount` on every permutation (nnz-level); v2 folds an
   all-ones column into the one-hot matrix Y_ext = [Y, 1] so that a single
   sparse matrix multiplication yields both PNW and rowsum, removing the
   bincount.

Statistic form (all quantities in one sparse matrix multiplication)
-------------------------------------------------------------------
    Y_ext  = [Y, 1]          (n x (K+1))
    Z_ext  = W @ Y_ext       (n x (K+1))   last column is rowsum
    PNW    = Y^T Z[:, :K]    (K x K)
    PN_den = Y^T Z[:, K]     (K,)

Numerically identical to `fastperm.py` and `asw_stclq_reference.py`.

M3 additions (same numerics, lower memory and an extra level of parallelism)
----------------------------------------------------------------------------
5. **Permutation-level parallelism across processes** (``n_jobs``)
   The M2 engine parallelised the *build* and the *inside* of a single
   permutation (``prange`` over CSR rows) but ran the permutations themselves in
   a serial Python loop. ``n_jobs > 1`` now fans the permutations out over a
   ``fork`` process pool, where the children share the read-only CSR cache by
   copy-on-write. The inner kernels used by the workers are the *serial*
   variants (``_fused_matmul_serial_nb`` / ``_fused_attr_matmul_serial_nb``):
   running a ``parallel=True`` Numba kernel inside a forked child is not safe on
   every platform, and mixing process- and thread-level parallelism would
   oversubscribe the machine. Serial and parallel runs are **bit-identical**,
   because the per-permutation seeds are drawn once in the parent and handed out
   by index - the result no longer depends on the worker count or on the order in
   which permutations are executed.
   Platforms without ``fork`` (Windows) fall back to the serial loop; see
   ``docs/limitations`` in the documentation bundle.

6. **int32 neighbourhood indices** (``default_index_dtype``)
   ``indptr`` / ``indices`` used to be forced to int64, doubling the index
   footprint for no reason below ``2**31`` points. At N = 139,001 and b = 100 m
   (nnz = 7.1e7) this halves the index cache from 570 MB to 285 MB.

7. **Pure-NumPy fallbacks**
   Without Numba, ``_filter_dist_nb`` already had a vectorised fallback but
   ``_attr_weight_csr_nb`` / ``_fused_matmul_nb`` / ``_fused_attr_matmul_nb``
   degraded to a Python double loop, which is unusable at nnz scale. They now
   fall back to vectorised NumPy with the same numerical semantics.

8. **Optional index-only cache** (``cache_weights=False``)
   Storing the spatial weight of every edge costs 8 bytes/nnz on top of the
   index; the weights can instead be recomputed from the coordinates during each
   permutation (cheap for the box/Epanechnikov kernels, expensive for the
   Gaussian one). This makes the memory-time trade-off explicit, which matters
   because the memory footprint, not the running time, is the binding constraint
   of the method (nnz = rho*N^2).

Author: ASW-STCLQ SoftwareX project
Date: 2026-09
"""

import os
import time
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

from .core import (KernelType, _BOUNDED_SUPPORT_KERNELS, _SPATIAL_KERNEL_CODES,
                   spatial_kernel_values, _spatial_weight_nb)
from .fuzzy import fuzzy_membership

try:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except ImportError:                                   # pragma: no cover
    NUMBA_AVAILABLE = False

    def njit(*a, **k):
        def deco(f):
            return f
        return deco if not (len(a) == 1 and callable(a[0])) else a[0]

    prange = range

METERS_PER_DEG_LAT = 111000.0
CONTINUOUS, CATEGORICAL, ORDINAL, BINARY = 0, 1, 2, 3

#: ``multiprocessing`` start methods available on this platform. ``fork`` is what makes the
#: copy-on-write sharing of the CSR cache possible, so permutation-level parallelism is only
#: offered where it exists (POSIX); Windows falls back to the serial loop. Set the environment
#: variable ``ASW_STCLQ_NO_FORK=1`` to force the serial loop everywhere.
_FORK_AVAILABLE = ('fork' in mp.get_all_start_methods()
                   and os.environ.get('ASW_STCLQ_NO_FORK', '').lower() not in ('1', 'true', 'yes'))


def default_index_dtype(n: int):
    """Smallest signed integer dtype that can index ``n`` points.

    Below ``2**31`` this is int32, which halves the ``indptr`` / ``indices`` cache relative to
    the int64 arrays scipy would otherwise hand over. The dtype is used consistently for both
    index arrays so that the Numba kernels see a single, unambiguous signature.
    """
    return np.int32 if int(n) < 2 ** 31 else np.int64


_INDEX_DTYPE = default_index_dtype


# =============================================================================
# Numba kernels
# =============================================================================

@njit(parallel=True, cache=True)
def _filter_dist_nb(coords, src, dst, scale_lon, scale_lat, cutoff):
    """
    Single-pass parallel computation of the true metric distance and the keep
    mask (anisotropic local planar approximation, consistent with the reference
    implementation).

    The coordinate gather is done inside the parallel kernel, avoiding the
    materialisation of 4 nnz-level temporary arrays at the numpy layer (before
    M2 this step accounted for 24% of the build time).

    Note: fastmath is not used - the distance boundary decision must be bitwise
    identical to the reference implementation, otherwise point pairs near the
    cutoff are kept or dropped differently and the edge set changes.
    """
    m = src.shape[0]
    dist = np.empty(m, dtype=np.float64)
    keep = np.empty(m, dtype=np.bool_)
    for e in prange(m):
        i = src[e]
        j = dst[e]
        a = (coords[i, 0] - coords[j, 0]) * scale_lon
        b = (coords[i, 1] - coords[j, 1]) * scale_lat
        d = np.sqrt(a * a + b * b)
        dist[e] = d
        keep[e] = d <= cutoff
    return dist, keep


@njit(parallel=True, cache=True, fastmath=True)
def _attr_weight_csr_nb(indptr, indices, ws, A, attr_types, bws, ords, out):
    """
    Fused attribute-kernel kernel with row-wise CSR traversal.

    The row-leading (source point) attribute is loaded only once; the src array
    is not materialised; no nnz-level temporary array is produced. The semantics
    are fully consistent with `asw_stclq_reference._attribute_weight_kernel`:
    the arithmetic mean of the per-attribute kernels.
    """
    n = indptr.shape[0] - 1
    M = A.shape[1]
    if M == 0:
        for e in range(out.shape[0]):
            out[e] = ws[e]
        return out

    invM = 1.0 / M
    for i in prange(n):
        start = indptr[i]
        end = indptr[i + 1]
        for e in range(start, end):
            j = indices[e]
            tot = 0.0
            for k in range(M):
                t = attr_types[k]
                dz = A[i, k] - A[j, k]
                if t == 0:                      # continuous: Gaussian kernel
                    b = bws[k]
                    if b > 0.0:
                        q = dz / b
                        tot += np.exp(-0.5 * q * q)
                    else:
                        if abs(dz) < 1e-10:
                            tot += 1.0
                elif t == 1 or t == 3:          # categorical / binary: indicator kernel
                    if dz == 0.0:
                        tot += 1.0
                elif t == 2:                    # ordinal: linear decay
                    r = ords[k]
                    if r > 0.0:
                        w = 1.0 - abs(dz) / r
                        if w > 0.0:
                            tot += w
                    else:
                        if dz == 0.0:
                            tot += 1.0
                else:
                    tot += 1.0
            out[e] = ws[e] * tot * invM
    return out


@njit(parallel=True, cache=True, fastmath=True)
def _fused_matmul_nb(indptr, indices, data, Y, Z):
    """
    Fused kernel (fixed weights): the sparse matrix multiplication in one pass.

    Used for **group-label permutation** - here the attributes are unchanged, so
    the weights $w_s\\odot w_a$ are fully fixed and there is no need to recompute
    the attribute kernel, only to accumulate row by row. The parallel dimension
    is the CSR row; there is no data race between rows.
    """
    n = indptr.shape[0] - 1
    ncol = Y.shape[1]
    for i in prange(n):
        acc = np.zeros(ncol)
        for e in range(indptr[i], indptr[i + 1]):
            j = indices[e]
            w = data[e]
            for b in range(ncol):
                acc[b] += w * Y[j, b]
        for b in range(ncol):
            Z[i, b] = acc[b]
    return Z


@njit(parallel=True, cache=True, fastmath=True)
def _fused_attr_matmul_nb(indptr, indices, ws_sp, A, attr_types, bws, ords, Y, Z):
    """
    Fused kernel: "attribute-kernel evaluation + sparse matrix multiplication"
    in a single pass.

    In the permutation test the attribute kernel and the matrix multiplication
    were originally two nnz-level traversals (and the CSR data array had to be
    written back in between, producing an extra nnz x 8 bytes of read/write).
    This kernel performs the weighted accumulation directly during the row-wise
    traversal, merging the two passes into one, with the parallel dimension being
    the CSR row.

    In-row accumulation writes only to Z[i,:]; there is no data race between rows.
    """
    n = indptr.shape[0] - 1
    M = A.shape[1]
    ncol = Y.shape[1]
    invM = 1.0 / M if M > 0 else 1.0

    for i in prange(n):
        acc = np.zeros(ncol)
        start = indptr[i]
        end = indptr[i + 1]
        for e in range(start, end):
            j = indices[e]
            tot = 0.0
            for k in range(M):
                t = attr_types[k]
                dz = A[i, k] - A[j, k]
                if t == 0:                       # continuous: Gaussian kernel
                    b = bws[k]
                    if b > 0.0:
                        q = dz / b
                        tot += np.exp(-0.5 * q * q)
                    else:
                        if abs(dz) < 1e-10:
                            tot += 1.0
                elif t == 1 or t == 3:           # categorical / binary
                    if dz == 0.0:
                        tot += 1.0
                elif t == 2:                     # ordinal
                    r = ords[k]
                    if r > 0.0:
                        wv = 1.0 - abs(dz) / r
                        if wv > 0.0:
                            tot += wv
                    else:
                        if dz == 0.0:
                            tot += 1.0
                else:
                    tot += 1.0
            w = ws_sp[e] * tot * invM
            for b in range(ncol):
                acc[b] += w * Y[j, b]
        for b in range(ncol):
            Z[i, b] = acc[b]
    return Z


# =============================================================================
# Serial twins of the fused kernels, for use inside forked workers
# =============================================================================
#
# A Numba ``parallel=True`` kernel starts the process' threading layer (OpenMP on most
# builds). Forking a process that has already initialised it is unsafe on several platforms,
# and running T threads in each of P forked children would oversubscribe the machine anyway.
# The pool workers therefore call the serial twins below, which perform the same arithmetic in
# the same order as the parallel versions (the parallel dimension is the independent CSR row),
# so that a serial and a parallel run are bit-identical.

@njit(cache=True, fastmath=True)
def _fused_matmul_serial_nb(indptr, indices, data, Y, Z):
    """Serial twin of :func:`_fused_matmul_nb` (see the note above)."""
    n = indptr.shape[0] - 1
    ncol = Y.shape[1]
    for i in range(n):
        acc = np.zeros(ncol)
        for e in range(indptr[i], indptr[i + 1]):
            j = indices[e]
            w = data[e]
            for b in range(ncol):
                acc[b] += w * Y[j, b]
        for b in range(ncol):
            Z[i, b] = acc[b]
    return Z


@njit(cache=True, fastmath=True)
def _fused_attr_matmul_serial_nb(indptr, indices, ws_sp, A, attr_types, bws, ords, Y, Z):
    """Serial twin of :func:`_fused_attr_matmul_nb` (see the note above)."""
    n = indptr.shape[0] - 1
    M = A.shape[1]
    ncol = Y.shape[1]
    invM = 1.0 / M if M > 0 else 1.0

    for i in range(n):
        acc = np.zeros(ncol)
        start = indptr[i]
        end = indptr[i + 1]
        for e in range(start, end):
            j = indices[e]
            tot = 0.0
            for k in range(M):
                t = attr_types[k]
                dz = A[i, k] - A[j, k]
                if t == 0:
                    b = bws[k]
                    if b > 0.0:
                        q = dz / b
                        tot += np.exp(-0.5 * q * q)
                    else:
                        if abs(dz) < 1e-10:
                            tot += 1.0
                elif t == 1 or t == 3:
                    if dz == 0.0:
                        tot += 1.0
                elif t == 2:
                    r = ords[k]
                    if r > 0.0:
                        wv = 1.0 - abs(dz) / r
                        if wv > 0.0:
                            tot += wv
                    else:
                        if dz == 0.0:
                            tot += 1.0
                else:
                    tot += 1.0
            w = ws_sp[e] * tot * invM
            for b in range(ncol):
                acc[b] += w * Y[j, b]
        for b in range(ncol):
            Z[i, b] = acc[b]
    return Z


# =============================================================================
# Index-only cache: recompute the spatial weight during the traversal
# =============================================================================

@njit(cache=True, fastmath=True)
def _fused_recompute_serial_nb(indptr, indices, coords, scale_lon, scale_lat,
                               bandwidth, kernel_code, eps, fuzzy_d2,
                               A, attr_types, bws, ords, Y, Z):
    """Serial fused kernel for ``cache_weights=False``: the spatial weight of an edge is
    recomputed from the coordinates instead of being read from a cached array.

    The point-pair *structure* (``indptr`` / ``indices``) is still cached, so this keeps the
    O(nnz) index footprint but drops the 8 bytes/nnz weight cache. The trade-off is one
    anisotropic distance + one kernel evaluation per edge per permutation.
    """
    n = indptr.shape[0] - 1
    M = A.shape[1]
    ncol = Y.shape[1]
    invM = 1.0 / M if M > 0 else 1.0

    for i in range(n):
        ci0 = coords[i, 0]
        ci1 = coords[i, 1]
        acc = np.zeros(ncol)
        for e in range(indptr[i], indptr[i + 1]):
            j = indices[e]
            a = (ci0 - coords[j, 0]) * scale_lon
            b2 = (ci1 - coords[j, 1]) * scale_lat
            d = np.sqrt(a * a + b2 * b2)
            ws = _spatial_weight_nb(d, bandwidth, kernel_code, eps)
            if fuzzy_d2 > 0.0:
                if d <= bandwidth:
                    wf = 1.0
                elif d >= fuzzy_d2:
                    wf = 0.0
                else:
                    wf = 1.0 - (d - bandwidth) / (fuzzy_d2 - bandwidth)
                ws = ws * wf
            tot = 0.0
            for k in range(M):
                t = attr_types[k]
                dz = A[i, k] - A[j, k]
                if t == 0:
                    bw = bws[k]
                    if bw > 0.0:
                        q = dz / bw
                        tot += np.exp(-0.5 * q * q)
                    else:
                        if abs(dz) < 1e-10:
                            tot += 1.0
                elif t == 1 or t == 3:
                    if dz == 0.0:
                        tot += 1.0
                elif t == 2:
                    r = ords[k]
                    if r > 0.0:
                        wv = 1.0 - abs(dz) / r
                        if wv > 0.0:
                            tot += wv
                    else:
                        if dz == 0.0:
                            tot += 1.0
                else:
                    tot += 1.0
            w = ws * tot * invM
            for b in range(ncol):
                acc[b] += w * Y[j, b]
        for b in range(ncol):
            Z[i, b] = acc[b]
    return Z


# =============================================================================
# Vectorised NumPy fallbacks (used only when Numba is unavailable)
# =============================================================================

def _edge_rows(indptr):
    """Row index of every CSR edge, as an int array (``np.repeat`` of the row counts)."""
    n = indptr.shape[0] - 1
    counts = np.diff(indptr.astype(np.int64))
    return np.repeat(np.arange(n, dtype=np.int64), counts)


def _numpy_attr_multiplier(A, indices, rows, attr_types, bws, ords):
    """Per-edge attribute-kernel multiplier ``w_a`` (arithmetic mean over attributes).

    Vectorised mirror of the inner attribute loop of :func:`_fused_attr_matmul_nb`.
    """
    m = indices.shape[0]
    M = A.shape[1]
    if M == 0:
        return np.ones(m, dtype=np.float64)
    dz_all = A[rows] - A[indices]                       # (m, M)
    tot = np.zeros(m, dtype=np.float64)
    for k in range(M):
        dk = dz_all[:, k]
        t = int(attr_types[k])
        if t == 0:
            b = float(bws[k])
            if b > 0.0:
                q = dk / b
                tot += np.exp(-0.5 * q * q)
            else:
                tot += (np.abs(dk) < 1e-10).astype(np.float64)
        elif t in (1, 3):
            tot += (dk == 0.0).astype(np.float64)
        elif t == 2:
            r = float(ords[k])
            if r > 0.0:
                w = 1.0 - np.abs(dk) / r
                tot += np.where(w > 0.0, w, 0.0)
            else:
                tot += (dk == 0.0).astype(np.float64)
        else:
            tot += 1.0
    return tot * (1.0 / M)


def _numpy_fused_matmul(indptr, indices, data, Y, Z):
    """Vectorised fallback for :func:`_fused_matmul_nb` (no Numba available)."""
    n = indptr.shape[0] - 1
    ncol = Y.shape[1]
    rows = _edge_rows(indptr)
    for b in range(ncol):
        Z[:, b] = np.bincount(rows, weights=data * Y[indices, b], minlength=n)
    return Z


def _numpy_fused_attr_matmul(indptr, indices, ws_sp, A, attr_types, bws, ords, Y, Z):
    """Vectorised fallback for :func:`_fused_attr_matmul_nb` (no Numba available)."""
    n = indptr.shape[0] - 1
    ncol = Y.shape[1]
    rows = _edge_rows(indptr)
    w = ws_sp * _numpy_attr_multiplier(A, indices, rows, attr_types, bws, ords)
    for b in range(ncol):
        Z[:, b] = np.bincount(rows, weights=w * Y[indices, b], minlength=n)
    return Z


def _numpy_attr_weight_csr(indptr, indices, ws, A, attr_types, bws, ords):
    """Vectorised fallback for :func:`_attr_weight_csr_nb` (no Numba available)."""
    rows = _edge_rows(indptr)
    return ws * _numpy_attr_multiplier(A, indices, rows, attr_types, bws, ords)


def _numpy_recompute_weights(indptr, indices, coords, scale_lon, scale_lat, bandwidth,
                             kernel_code, eps, fuzzy_d2):
    """Per-edge spatial weight recomputed from the coordinates (index-only cache, NumPy path)."""
    rows = _edge_rows(indptr)
    dx = (coords[rows, 0] - coords[indices, 0]) * scale_lon
    dy = (coords[rows, 1] - coords[indices, 1]) * scale_lat
    d = np.sqrt(dx * dx + dy * dy)
    ws = spatial_kernel_values(d, bandwidth, kernel_code, eps)
    if fuzzy_d2 > 0.0:
        wf = np.where(d <= bandwidth, 1.0,
                      np.where(d >= fuzzy_d2, 0.0,
                               1.0 - (d - bandwidth) / (fuzzy_d2 - bandwidth)))
        ws = ws * wf
    return ws


# =============================================================================
# Fork worker plumbing for permutation-level parallelism
# =============================================================================
#
# ``multiprocessing`` pickles every task, so the CSR cache is *not* passed as an argument. It is
# parked in the module-level ``_WORKER_STATE`` before the pool is created; ``fork`` gives every
# child a copy-on-write view of the same pages, and the tasks themselves are tiny index ranges.
# The per-permutation seeds are drawn once, in the parent, so the p-values do not depend on the
# worker count or on the order in which the permutations happen to run.


def _permutation_seeds(seed, n_permutations):
    """Draw the per-permutation seeds once, in the parent process.

    Every permutation then has its own independent RNG stream, which makes the result
    (a) identical whether the loop runs serially or in P forked workers, and
    (b) independent of the chunk boundaries and of the order of execution.

    ``seed=None`` draws from OS entropy, i.e. a genuinely non-reproducible run.
    """
    n_permutations = int(n_permutations)
    if n_permutations <= 0:
        return np.empty(0, dtype=np.uint32)
    if seed is None:
        base = np.random.SeedSequence()
    else:
        base = np.random.SeedSequence(int(seed))
    return base.generate_state(n_permutations)


def _resolve_n_jobs(n_jobs):
    """Normalise ``n_jobs``: ``None``/``1`` -> serial, ``<= 0`` -> all cores."""
    if n_jobs is None:
        return 1
    n_jobs = int(n_jobs)
    if n_jobs < 1:
        return os.cpu_count() or 1
    return n_jobs


_WORKER_STATE = {}


def _pool_initializer():
    """Run in each child: pin Numba to a single thread.

    Every worker is already a separate process, so thread-level parallelism inside a worker can
    only oversubscribe the machine. Pinning it also means a stray ``parallel=True`` kernel
    cannot reach the (post-fork) threading runtime.
    """
    try:
        from numba import set_num_threads
        set_num_threads(1)
    except Exception:                                    # pragma: no cover
        pass
    os.environ.setdefault('OMP_NUM_THREADS', '1')


def _label_perm_chunk(task):
    """Compute one contiguous block of label permutations in a worker process."""
    first, last = task
    st = _WORKER_STATE
    indptr, indices, data = st['indptr'], st['indices'], st['data']
    Y, Yt0, p_share, seeds = st['Y'], st['Yt0'], st['p_share'], st['seeds']
    n, K = st['n'], st['K']
    out = np.empty((last - first, K, K))
    Z = np.empty_like(Y)
    for t in range(last - first):
        pidx = np.random.default_rng(int(seeds[first + t])).permutation(n)
        _fused_matmul_serial_nb(indptr, indices, data, Y[pidx], Z)
        out[t] = FastCLQv2._reduce_fast(Yt0[:, pidx], Z, p_share)
    return first, out


def _attr_perm_chunk(task):
    """Compute one contiguous block of attribute permutations in a worker process."""
    first, last = task
    st = _WORKER_STATE
    indptr, indices = st['indptr'], st['indices']
    attrs, attr_types, bws, ords = st['attributes'], st['attr_types'], st['bws'], st['ords']
    Y, Yt, p_share, seeds = st['Y'], st['Yt'], st['p_share'], st['seeds']
    n, K = st['n'], st['K']
    cached = st.get('cache_weights', True)
    ws_sp = st['ws_sp'] if cached else None
    geo = st.get('geo')
    out = np.empty((last - first, K, K))
    Z = np.empty_like(Y)
    for t in range(last - first):
        pidx = np.random.default_rng(int(seeds[first + t])).permutation(n)
        A_perm = np.ascontiguousarray(attrs[pidx])
        if cached:
            _fused_attr_matmul_serial_nb(indptr, indices, ws_sp, A_perm,
                                         attr_types, bws, ords, Y, Z)
        else:
            coords, slon, slat = geo
            _fused_recompute_serial_nb(indptr, indices, coords, slon, slat,
                                       st['bandwidth'], st['kernel_code'], st['eps'],
                                       st['fuzzy_d2'], A_perm, attr_types, bws, ords, Y, Z)
        out[t] = FastCLQv2._reduce_fast(Yt, Z, p_share)
    return first, out


def _run_chunks(chunk_fn, n_tasks, n_jobs):
    """Map ``chunk_fn`` over contiguous task blocks using a forked pool.

    Returns the results concatenated in permutation order. Falls back to a serial loop when the
    platform has no ``fork`` (e.g. Windows), when ``n_jobs`` is 1, or when a pool cannot be
    created at all (a daemonic parent process cannot have children).
    """
    if n_tasks <= 0:
        return np.empty((0,))
    n_jobs = _resolve_n_jobs(n_jobs)
    if n_jobs <= 1 or not _FORK_AVAILABLE:
        return np.concatenate([chunk_fn((i, i + 1))[1] for i in range(n_tasks)])
    n_proc = int(min(n_jobs, n_tasks))
    bounds = np.linspace(0, n_tasks, n_proc + 1).astype(int)
    tasks = [(int(bounds[i]), int(bounds[i + 1]))
             for i in range(n_proc) if bounds[i + 1] > bounds[i]]
    try:
        ctx = mp.get_context('fork')
        pool = ctx.Pool(processes=len(tasks), initializer=_pool_initializer)
    except (OSError, ValueError):                        # pragma: no cover - platform guard
        return np.concatenate([chunk_fn((i, i + 1))[1] for i in range(n_tasks)])
    try:
        parts = pool.map(chunk_fn, tasks)
    finally:
        pool.close()
        pool.join()
    parts.sort(key=lambda r: r[0])
    return np.concatenate([r[1] for r in parts])


# =============================================================================
# Main class
# =============================================================================

class FastCLQv2:
    """M2 fast engine: parallel build + fused attribute kernel."""

    def __init__(self, coords, attributes, attr_types, attr_bandwidths,
                 ordinal_ranges, bandwidth, cutoff_factor=3.0, verbose=False,
                 fuzzy_outer_bandwidth=None, spatial_kernel='gaussian',
                 n_jobs=1, cache_weights=True):
        """
        Parameters
        ----------
        n_jobs : int, default 1
            Worker processes used by the permutation loops (``-1`` means all cores). The
            observed statistic is always computed in-process; only the permutations are fanned
            out. Serial and parallel runs are bit-identical. Where ``fork`` is unavailable
            (Windows) the value is ignored and the loop stays serial.
        cache_weights : bool, default True
            ``True`` keeps the spatial weight of every edge (8 bytes/nnz) so that each
            permutation is a pure accumulation - fastest, and required by the label-permutation
            path. ``False`` keeps only the point-pair structure (4 bytes/nnz) and recomputes the
            kernel from the coordinates during the attribute-conditioned traversal; the memory
            saving is 2x for the attribute cache, at the cost of one kernel evaluation per edge
            per permutation. This matters because the footprint (nnz = rho*N^2), not the time,
            is the binding constraint of the method.
        """
        self.coords = np.ascontiguousarray(coords, dtype=np.float64)
        self.attributes = np.ascontiguousarray(attributes, dtype=np.float64)
        self.attr_types = np.asarray(attr_types, dtype=np.int64)
        self.attr_bandwidths = np.asarray(attr_bandwidths, dtype=np.float64)
        self.ordinal_ranges = np.asarray(ordinal_ranges, dtype=np.float64)
        self.bandwidth = float(bandwidth)
        self.cutoff_factor = float(cutoff_factor)
        self.verbose = verbose
        self.n_jobs = int(n_jobs)
        self.cache_weights = bool(cache_weights)
        # Spatial kernel, shared with core.ASW_STCLQ so that the fast backend can no longer
        # silently ignore a non-Gaussian kernel (it used to hardcode exp(-0.5*(d/b)^2)).
        if isinstance(spatial_kernel, KernelType):
            spatial_kernel = spatial_kernel.value
        if spatial_kernel not in _SPATIAL_KERNEL_CODES:
            raise ValueError(
                f"spatial_kernel must be one of {sorted(_SPATIAL_KERNEL_CODES)}, "
                f"got {spatial_kernel!r}"
            )
        self.spatial_kernel = spatial_kernel
        self.kernel_code = _SPATIAL_KERNEL_CODES[spatial_kernel]
        self.eps = 1e-10
        # Outer fuzzy bandwidth d2 (metres). None disables fuzzy weighting, leaving the
        # engine bit-for-bit identical to the non-fuzzy version.
        self.fuzzy_outer_bandwidth = (None if fuzzy_outer_bandwidth is None
                                      else float(fuzzy_outer_bandwidth))

        self.n = self.coords.shape[0]
        self.n_attrs = self.attributes.shape[1] if self.attributes.ndim > 1 else 0

        mean_lat = float(np.mean(self.coords[:, 1]))
        self.scale_lon = METERS_PER_DEG_LAT * np.cos(np.radians(mean_lat))
        self.scale_lat = METERS_PER_DEG_LAT
        # The fuzzy kernel has bounded support at d2, so no truncation factor is involved.
        # The box and Epanechnikov kernels are exactly zero beyond the bandwidth, so for
        # them the bandwidth itself is the exact truncation radius.
        if self.fuzzy_outer_bandwidth is not None:
            self.cutoff_dist = self.fuzzy_outer_bandwidth
        elif spatial_kernel in _BOUNDED_SUPPORT_KERNELS:
            self.cutoff_dist = self.bandwidth
        else:
            self.cutoff_dist = self.bandwidth * self.cutoff_factor

        self.stage_times = {}
        self._build_neighbors()

    # -------------------------------------------------------------------------
    def _build_neighbors(self):
        n = self.n
        t_all = time.perf_counter()

        r_deg = self.cutoff_dist / min(self.scale_lon, self.scale_lat)

        t0 = time.perf_counter()
        tree = cKDTree(self.coords)
        pairs = tree.query_pairs(r_deg, output_type='ndarray')
        self.stage_times['query_pairs'] = time.perf_counter() - t0

        t0 = time.perf_counter()
        # preallocate int32, avoiding an int64 intermediate array (9% before M2)
        m = pairs.shape[0]
        src = np.empty(2 * m, dtype=np.int32)
        dst = np.empty(2 * m, dtype=np.int32)
        src[:m] = pairs[:, 0]
        src[m:] = pairs[:, 1]
        dst[:m] = pairs[:, 1]
        dst[m:] = pairs[:, 0]
        del pairs
        self.stage_times['expand'] = time.perf_counter() - t0

        t0 = time.perf_counter()
        if NUMBA_AVAILABLE:
            dist, keep = _filter_dist_nb(self.coords, src, dst,
                                         self.scale_lon, self.scale_lat,
                                         self.cutoff_dist)
        else:
            ax = (self.coords[src, 0] - self.coords[dst, 0]) * self.scale_lon
            ay = (self.coords[src, 1] - self.coords[dst, 1]) * self.scale_lat
            dist = np.sqrt(ax * ax + ay * ay)
            keep = dist <= self.cutoff_dist
        src, dst, dist = src[keep], dst[keep], dist[keep]
        self.stage_times['filter'] = time.perf_counter() - t0

        t0 = time.perf_counter()
        ws = spatial_kernel_values(dist, self.bandwidth, self.kernel_code, self.eps)
        if self.fuzzy_outer_bandwidth is not None:
            # Fold the fuzzy membership w_f into the cached spatial weight. The membership is a
            # function of distance alone, so it is invariant under label/attribute permutation
            # and survives the rebuild of the CSR data in _data_from_attributes unchanged -
            # the sparse-matrix machinery downstream needs no modification at all.
            ws = ws * fuzzy_membership(dist, self.bandwidth, self.fuzzy_outer_bandwidth)
        # scipy internally performs an O(nnz) counting sort (replacing M1's argsort)
        W = csr_matrix((ws, (src, dst)), shape=(n, n))
        self.stage_times['csr'] = time.perf_counter() - t0
        del src, dst, dist, ws

        # int32 index arrays below 2**31 points: scipy hands over int32 already, and the explicit
        # int64 upcast used to double the index cache for no benefit (570 MB -> 285 MB at
        # N = 139,001, b = 100 m).
        self.index_dtype = default_index_dtype(n)
        self.indptr = np.ascontiguousarray(W.indptr, dtype=self.index_dtype)
        self.indices = np.ascontiguousarray(W.indices, dtype=self.index_dtype)
        self.ws_sp = W.data                     # pure spatial weight w_s (permutation-invariant)
        self.nnz = self.ws_sp.size

        # initial data = w_s (element-wise) w_a (consistent with the reference implementation)
        self.w_full = self._data_from_attributes(self.attributes)
        W.data = self.w_full
        self._W = W

        if not self.cache_weights:
            # Index-only mode: the label path still needs w_full (one array, reused across all
            # permutations), but the per-edge spatial weight is dropped and recomputed on the
            # fly by the attribute-conditioned kernel.
            self.ws_sp = None

        self.build_time = time.perf_counter() - t_all
        if self.verbose:
            print(f'[v2] n={n} nnz={self.nnz} mean_neighbours={self.nnz / n:.1f} '
                  f'build={self.build_time:.2f}s  {self._stage_str()}')

    def _stage_str(self):
        return '  '.join(f'{k}={v:.2f}' for k, v in self.stage_times.items())

    # -------------------------------------------------------------------------
    def _data_from_attributes(self, attributes):
        """Recompute the CSR data = w_s (element-wise) w_a from a given attribute matrix.

        Uses the parallel fused kernel when Numba is available and a vectorised NumPy mirror
        otherwise (without which this degraded to a Python double loop at nnz scale).
        """
        if self.ws_sp is None:
            raise RuntimeError(
                'This engine was built with cache_weights=False, which keeps only the '
                'point-pair structure; the explicit attribute-weight array is not available. '
                'Use test_attribute_permutation_fused(), which recomputes the kernel on the fly.'
            )
        A = np.ascontiguousarray(attributes, dtype=np.float64)
        if self.n_attrs == 0:
            return self.ws_sp.copy()
        if NUMBA_AVAILABLE:
            out = np.empty(self.nnz, dtype=np.float64)
            return _attr_weight_csr_nb(self.indptr, self.indices, self.ws_sp, A,
                                       self.attr_types, self.attr_bandwidths,
                                       self.ordinal_ranges, out)
        return _numpy_attr_weight_csr(self.indptr, self.indices, self.ws_sp, A,
                                      self.attr_types, self.attr_bandwidths,
                                      self.ordinal_ranges)

    # -------------------------------------------------------------------------
    @staticmethod
    def gclq(W, types, K):
        """All quantities from one sparse matrix multiplication (including the rowsum extra-column trick)."""
        n = types.size
        Y = np.zeros((n, K + 1), dtype=np.float64)
        Y[np.arange(n), types - 1] = 1.0
        Y[:, K] = 1.0
        return FastCLQv2._reduce(W @ Y, types, K)

    @staticmethod
    def _share_matrix(counts, n):
        """Finite-sample marginal shares p_{B|A} = (N_B - 1[A = B]) / (N - 1).

        Rows index the source type A and columns the target type B, so the
        same-type cell uses (N_A - 1)/(N - 1) and every off-diagonal cell uses
        N_B/(N - 1).  This is the convention of Leslie and Kronenfeld (2011),
        sfdep and ArcGIS Pro; with unit weights over all j != i it makes every
        component-to-one setting reduce exactly to the corresponding member.
        """
        counts = np.asarray(counts, dtype=np.float64)
        K = counts.size
        if n <= 1:
            return np.zeros((K, K), dtype=np.float64)
        return (counts[None, :] - np.eye(K)) / (n - 1)

    @staticmethod
    def _reduce(Z, types, K):
        """Reduce from Z (n x (K+1), last column is rowsum) to the K x K CLQ matrix."""
        n = types.size
        Yt = np.zeros((K, n), dtype=np.float64)
        Yt[types - 1, np.arange(n)] = 1.0
        pnw = Yt @ Z[:, :K]
        pn_den = Yt @ Z[:, K]
        p_share = FastCLQv2._share_matrix(Yt.sum(axis=1), n)
        denom = pn_den[:, None] * p_share
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(denom > 0, pnw / denom, np.nan)

    # -------------------------------------------------------------------------
    def cache_memory_bytes(self):
        """Exact size of the arrays this engine keeps alive, by role (bytes).

        Useful because the footprint, not the running time, is what limits the method:
        ``nnz = rho*N^2`` and every cached weight costs 8 bytes/nnz.
        """
        idx = np.dtype(self.index_dtype).itemsize
        out = {
            'indptr': int(self.indptr.size) * idx,
            'indices': int(self.indices.size) * idx,
            'weights_cached': int(self.ws_sp.size) * 8 if self.ws_sp is not None else 0,
            'full_weights': int(self.w_full.size) * 8,
            'index_bytes_per_nnz': 2 * idx,
            'total': int(self.indptr.size) * idx + int(self.indices.size) * idx
                     + (int(self.ws_sp.size) * 8 if self.ws_sp is not None else 0)
                     + int(self.w_full.size) * 8,
        }
        return out

    # -------------------------------------------------------------------------
    def test_label_permutation(self, types, n_permutations=999, seed=0, n_jobs=None):
        """
        Group-label permutation (fused version): the weight elements are fully
        unchanged, so each permutation only performs one pass of row-wise
        accumulation.

        Permuting the type labels = changing the type of point i to types[p[i]],
        so **both the source-side and target-side memberships must use the
        permuted one-hot** (Yp).

        Implementation note: `Yp = Y[p]` (row permutation); the source-side
        matrix is ``Ytp = Y_new[:, :K].T = Yt0[:, p]`` (column permutation),
        with no need to rebuild the K x n matrix.

        Parameters
        ----------
        n_jobs : int or None
            Worker processes for the permutation loop; ``None`` uses the engine default, ``-1``
            means all cores. ``n_jobs > 1`` requires ``fork`` and is bit-identical to
            ``n_jobs = 1`` (see :func:`_permutation_seeds`).
        """
        K = int(types.max())
        n = self.n
        seeds = _permutation_seeds(seed, n_permutations)

        Y = np.zeros((n, K + 1), dtype=np.float64)
        Y[np.arange(n), types - 1] = 1.0
        Y[:, K] = 1.0
        Z = np.empty_like(Y)

        Yt0 = np.ascontiguousarray(Y[:, :K].T)      # K x n
        p_share = self._share_matrix(Yt0.sum(axis=1), n)   # permutation-invariant

        self._pass(self.w_full, Y, Z)
        obs = self._reduce_fast(Yt0, Z, p_share)

        n_jobs = _resolve_n_jobs(self.n_jobs if n_jobs is None else n_jobs)
        t0 = time.perf_counter()
        if n_jobs <= 1 or not _FORK_AVAILABLE:
            perm = np.empty((n_permutations, K, K))
            for p in range(n_permutations):
                pidx = np.random.default_rng(int(seeds[p])).permutation(n)
                self._pass(self.w_full, Y[pidx], Z)
                perm[p] = self._reduce_fast(Yt0[:, pidx], Z, p_share)
        else:
            _WORKER_STATE.clear()
            _WORKER_STATE.update(indptr=self.indptr, indices=self.indices,
                                 data=self.w_full, Y=Y, Yt0=Yt0, p_share=p_share,
                                 K=K, n=n, seeds=seeds)
            try:
                perm = _run_chunks(_label_perm_chunk, n_permutations, n_jobs)
            finally:
                _WORKER_STATE.clear()
        dt = time.perf_counter() - t0
        return {'observed': obs, 'elapsed': dt, 'per_perm': dt / n_permutations,
                'n_permutations': n_permutations, 'permutations': perm,
                'n_jobs': n_jobs}

    def _pass(self, data, Y, Z):
        """One fused sparse pass ``Z = W(data) @ Y`` (vectorised NumPy when Numba is absent)."""
        if NUMBA_AVAILABLE:
            return _fused_matmul_nb(self.indptr, self.indices, data, Y, Z)
        return _numpy_fused_matmul(self.indptr, self.indices, data, Y, Z)

    @staticmethod
    def _reduce_fast(Yt, Z, p_share):
        """Fast reduction after precomputing Yt and the finite-sample p_{B|A} matrix."""
        pnw = Yt @ Z[:, :-1]
        pn_den = Yt @ Z[:, -1]
        denom = pn_den[:, None] * p_share
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(denom > 0, pnw / denom, np.nan)

    def test_attribute_permutation(self, types, n_permutations=999, seed=0):
        """Attribute-conditional permutation: the structure is unchanged, and the CSR data is
        recomputed with the fused kernel.

        Requires the weight cache (``cache_weights=True``); for the index-only mode use
        :meth:`test_attribute_permutation_fused`, which recomputes the spatial kernel on the fly.
        """
        K = int(types.max())
        seeds = _permutation_seeds(seed, n_permutations)
        W = self._W
        obs = self.gclq(W, types, K)

        t0 = time.perf_counter()
        perm = np.empty((n_permutations, K, K))
        for p in range(n_permutations):
            pidx = np.random.default_rng(int(seeds[p])).permutation(self.n)
            A_perm = np.ascontiguousarray(self.attributes[pidx])
            W.data = self._data_from_attributes(A_perm)
            perm[p] = self.gclq(W, types, K)
        dt = time.perf_counter() - t0
        W.data = self._data_from_attributes(self.attributes)     # restore
        return {'observed': obs, 'elapsed': dt, 'per_perm': dt / n_permutations,
                'n_permutations': n_permutations, 'permutations': perm}

    def _fused_attr_pass(self, A, Y, Z):
        """One fused "attribute kernel + sparse multiply" pass, in this engine's caching mode."""
        if self.ws_sp is not None:
            if NUMBA_AVAILABLE:
                return _fused_attr_matmul_nb(self.indptr, self.indices, self.ws_sp, A,
                                             self.attr_types, self.attr_bandwidths,
                                             self.ordinal_ranges, Y, Z)
            return _numpy_fused_attr_matmul(self.indptr, self.indices, self.ws_sp, A,
                                            self.attr_types, self.attr_bandwidths,
                                            self.ordinal_ranges, Y, Z)
        # index-only mode: the spatial weight of every edge is recomputed from the coordinates
        if NUMBA_AVAILABLE:
            return _fused_recompute_serial_nb(
                self.indptr, self.indices, self.coords, self.scale_lon, self.scale_lat,
                self.bandwidth, self.kernel_code, self.eps,
                (self.fuzzy_outer_bandwidth or 0.0),
                A, self.attr_types, self.attr_bandwidths, self.ordinal_ranges, Y, Z)
        ws = _numpy_recompute_weights(self.indptr, self.indices, self.coords,
                                      self.scale_lon, self.scale_lat, self.bandwidth,
                                      self.kernel_code, self.eps,
                                      (self.fuzzy_outer_bandwidth or 0.0))
        return _numpy_fused_attr_matmul(self.indptr, self.indices, ws, A,
                                        self.attr_types, self.attr_bandwidths,
                                        self.ordinal_ranges, Y, Z)

    def test_attribute_permutation_fused(self, types, n_permutations=999, seed=0, n_jobs=None):
        """
        Attribute-conditional permutation (fused version): merges
        "attribute-kernel evaluation" and "sparse matrix multiplication" into a
        **single traversal**.

        Compared with `test_attribute_permutation`, it removes one write-back and
        one read-back of the CSR data array (nnz x 8 bytes x 2 of memory traffic).
        With ``cache_weights=False`` the spatial weight is recomputed during the
        traversal, so the per-edge weight array is not held at all.

        Parameters
        ----------
        n_jobs : int or None
            Worker processes for the permutation loop; ``None`` uses the engine default, ``-1``
            means all cores. Requires ``fork``; bit-identical to ``n_jobs = 1``.
        """
        K = int(types.max())
        n = self.n
        seeds = _permutation_seeds(seed, n_permutations)

        Y = np.zeros((n, K + 1), dtype=np.float64)
        Y[np.arange(n), types - 1] = 1.0
        Y[:, K] = 1.0
        Z = np.empty_like(Y)

        Yt = np.zeros((K, n), dtype=np.float64)
        Yt[types - 1, np.arange(n)] = 1.0
        p_share = self._share_matrix(Yt.sum(axis=1), n)

        self._fused_attr_pass(self.attributes, Y, Z)
        obs = self._reduce_fast(Yt, Z, p_share)

        n_jobs = _resolve_n_jobs(self.n_jobs if n_jobs is None else n_jobs)
        t0 = time.perf_counter()
        if n_jobs <= 1 or not _FORK_AVAILABLE:
            perm = np.empty((n_permutations, K, K))
            for p in range(n_permutations):
                A_perm = np.ascontiguousarray(
                    self.attributes[np.random.default_rng(int(seeds[p])).permutation(n)])
                self._fused_attr_pass(A_perm, Y, Z)
                perm[p] = self._reduce_fast(Yt, Z, p_share)
        else:
            _WORKER_STATE.clear()
            _WORKER_STATE.update(
                indptr=self.indptr, indices=self.indices, ws_sp=self.ws_sp,
                attributes=self.attributes, attr_types=self.attr_types,
                bws=self.attr_bandwidths, ords=self.ordinal_ranges,
                Y=Y, Yt=Yt, p_share=p_share, K=K, n=n, seeds=seeds,
                cache_weights=self.cache_weights,
                bandwidth=self.bandwidth, kernel_code=self.kernel_code, eps=self.eps,
                fuzzy_d2=(self.fuzzy_outer_bandwidth or 0.0),
                geo=(self.coords, self.scale_lon, self.scale_lat))
            try:
                perm = _run_chunks(_attr_perm_chunk, n_permutations, n_jobs)
            finally:
                _WORKER_STATE.clear()
        dt = time.perf_counter() - t0
        return {'observed': obs, 'elapsed': dt, 'per_perm': dt / n_permutations,
                'n_permutations': n_permutations, 'permutations': perm,
                'n_jobs': n_jobs}


# =============================================================================
# Self-check
# =============================================================================

def _self_test():
    """Numerical consistency self-check against the in-package reference implementation (``asw_stclq.core``)."""
    from .core import ASW_STCLQ, AttributeSpec, AttributeType

    rng = np.random.default_rng(7)
    n = 2000
    coords = np.column_stack([-0.09 + rng.normal(0, 0.01, n),
                              51.51 + rng.normal(0, 0.01, n)])
    types = rng.integers(1, 4, n)
    attributes = np.column_stack([rng.normal(5, 1.5, n),
                                  rng.integers(0, 2, n),
                                  rng.integers(0, 3, n)]).astype(float)
    bw = 1500.0
    specs = [AttributeSpec('s', AttributeType.CONTINUOUS, bandwidth=1.2),
             AttributeSpec('t', AttributeType.CATEGORICAL),
             AttributeSpec('a', AttributeType.CATEGORICAL)]

    ref = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=True, verbose=False)
    ref_m = ref.single_period_global_asw_stclq(coords, types, attributes, bw)['mc_gclq']

    fc = FastCLQv2(coords, attributes, [0, 1, 1], [1.2, 1.0, 1.0],
                   [1.0, 1.0, 1.0], bw)

    d1 = float(np.max(np.abs(ref_m - FastCLQv2.gclq(fc._W, types, 3))))

    # attribute-permutation path: compare against the reference implementation under the same permutation
    pidx = np.random.default_rng(123).permutation(fc.n)
    A_perm = attributes[pidx]
    ref_perm = ref.single_period_global_asw_stclq(coords, types, A_perm, bw)['mc_gclq']
    fc._W.data = fc._data_from_attributes(A_perm)
    m2 = FastCLQv2.gclq(fc._W, types, 3)
    fc._W.data = fc._data_from_attributes(fc.attributes)
    d2 = float(np.max(np.abs(ref_perm - m2)))

    print('=== asw_stclq.fast self-check ===')
    print('observed statistic       vs reference implementation  maximum absolute difference = %.3e' % d1)
    print('attribute-permuted matrix vs reference implementation  maximum absolute difference = %.3e' % d2)
    print('nnz = %d  mean neighbours = %.1f' % (fc.nnz, fc.nnz / fc.n))
    print('build = %.3f s  (%s)' % (fc.build_time, fc._stage_str()))
    return d1, d2
