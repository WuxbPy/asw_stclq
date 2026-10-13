"""
Result conveniences: direction labels and tidy tables
=====================================================

Two things every user needs and neither was in the package:

1. **A direction label.** A Monte Carlo run returns eight p-value arrays (attraction, repulsion,
   two-tailed, Bonferroni, FDR). Deciding which one answers "is there co-location here, and in
   which direction?" is a three-line rule that everybody re-derives and some get wrong - the
   clustering direction must be read from the *one-tailed* ``p_attract``, never from a two-tailed
   p-value, which counts strong repulsion as evidence *against* co-location and quietly destroys
   the power of the test. :func:`classify` encodes the rule once.

2. **A table.** :func:`global_to_dataframe` and :func:`local_to_dataframe` turn the arrays into
   tidy frames with readable type names, ready to print, filter, or write to CSV/LaTeX.

Neither function invents a number: they only relabel and reshape what the estimators returned.

Author: ASW-STCLQ SoftwareX project
Date: 2026-10
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

__all__ = [
    'classify',
    'global_to_dataframe',
    'local_to_dataframe',
    'ATTRACTION',
    'REPULSION',
    'RANDOM',
]

ATTRACTION = 'attraction'
REPULSION = 'repulsion'
RANDOM = 'random'


def _type_names(type_names: Optional[Union[Sequence[str], Mapping[int, str]]],
                k: int) -> list:
    """Normalise the ``type_names`` argument into a list of length ``k``."""
    if type_names is None:
        return ['Type_%d' % (i + 1) for i in range(k)]
    if isinstance(type_names, Mapping):
        out = []
        for i in range(k):
            out.append(str(type_names.get(i + 1, type_names.get(str(i + 1), 'Type_%d' % (i + 1)))))
        return out
    names = [str(x) for x in type_names]
    if len(names) != k:
        raise ValueError(f'type_names has {len(names)} entries but the matrix has {k} types')
    return names


def classify(clq: Union[float, np.ndarray],
             p_attract: Union[float, np.ndarray],
             p_repel: Optional[Union[float, np.ndarray]] = None,
             alpha: float = 0.05):
    """Label each quotient as attraction, repulsion or random.

    The rule is deliberately the simple one the methodology paper specifies:

    * ``p_attract < alpha``  -> attraction (clustering);
    * otherwise ``p_repel < alpha`` -> repulsion (avoidance);
    * otherwise -> ``'random'`` (no evidence of spatial association beyond chance).

    If both one-tailed p-values fall below ``alpha`` - possible when the permutation count is
    small and the observed value sits in a tail of a very discrete null - the direction with the
    **smaller** p-value wins, because that is the direction the data actually point at.

    Parameters
    ----------
    clq : float or ndarray
        Observed quotient(s). Only used for the output shape (and for symmetry with
        :func:`classify`'s statistical role).
    p_attract, p_repel : float or ndarray
        The **one-tailed** p-values. ``p_repel=None`` degrades to a two-way
        ``attraction`` / ``random`` decision, which is what a clustering-only test supports.
    alpha : float, default 0.05
        Significance level.

    Returns
    -------
    str or ndarray of str
        A plain string when the input is scalar, otherwise an array of the same shape.
    """
    pa = np.asarray(p_attract, dtype=float)
    shape = pa.shape
    if p_repel is None:
        out = np.where(pa < alpha, ATTRACTION, RANDOM)
    else:
        pr = np.asarray(p_repel, dtype=float)
        if pr.shape != shape:
            raise ValueError(
                f'p_attract and p_repel disagree on shape: {shape} vs {pr.shape}')
        both = (pa < alpha) & (pr < alpha)
        out = np.where(pa < alpha, ATTRACTION, np.where(pr < alpha, REPULSION, RANDOM))
        out = np.where(both, np.where(pa <= pr, ATTRACTION, REPULSION), out)
    out = np.asarray(out, dtype=object)
    if shape == ():
        return str(out.item())
    return out


def _as_matrix(x, name: str, expect_shape) -> Optional[np.ndarray]:
    if x is None:
        return None
    arr = np.asarray(x, dtype=float)
    if arr.shape != expect_shape:
        raise ValueError(f'{name} has shape {arr.shape}, expected {expect_shape}')
    return arr


def global_to_dataframe(gclq: np.ndarray,
                        p_attract: Optional[np.ndarray] = None,
                        p_repel: Optional[np.ndarray] = None,
                        p_fdr: Optional[np.ndarray] = None,
                        type_names: Optional[Union[Sequence[str], Mapping[int, str]]] = None,
                        alpha: float = 0.05,
                        extra: Optional[Mapping[str, np.ndarray]] = None) -> pd.DataFrame:
    """Flatten the K x K global quotient matrix into a tidy frame.

    Parameters
    ----------
    gclq : ndarray, shape (K, K)
        The observed quotient matrix, ``gclq[a, b]`` being the source-type ``a`` / target-type
        ``b`` cell (types are 1-indexed in the library, so the frame labels them ``a + 1``).
    p_attract, p_repel, p_fdr : ndarray, shape (K, K), optional
        One-tailed p-values and their FDR-adjusted version.
    type_names : sequence of str or mapping {1: name}, optional
        Readable labels; defaults to ``Type_1`` ... ``Type_K``.
    alpha : float, default 0.05
        Used for the ``direction`` column.
    extra : mapping, optional
        Any further (K, K) array to attach, e.g. ``{'p_attract_bonferroni': result[...]}``.

    Returns
    -------
    pandas.DataFrame
        One row per cell, with ``source_type`` / ``target_type`` (1-indexed), the readable names,
        ``clq``, the p-values supplied, and ``direction``.
    """
    gclq = np.asarray(gclq, dtype=float)
    if gclq.ndim != 2 or gclq.shape[0] != gclq.shape[1]:
        raise ValueError(f'gclq must be a square K x K matrix, got shape {gclq.shape}')
    k = gclq.shape[0]
    names = _type_names(type_names, k)

    pa = _as_matrix(p_attract, 'p_attract', (k, k))
    pr = _as_matrix(p_repel, 'p_repel', (k, k))
    pf = _as_matrix(p_fdr, 'p_fdr', (k, k))
    extras = {key: _as_matrix(val, key, (k, k)) for key, val in dict(extra or {}).items()}

    rows = []
    for a in range(k):
        for b in range(k):
            row: Dict[str, Any] = {
                'source_type': a + 1,
                'target_type': b + 1,
                'source_name': names[a],
                'target_name': names[b],
                'clq': float(gclq[a, b]),
            }
            if pa is not None:
                row['p_attract'] = float(pa[a, b])
            if pr is not None:
                row['p_repel'] = float(pr[a, b])
            if pf is not None:
                row['p_fdr'] = float(pf[a, b])
            for key, val in extras.items():
                row[key] = float(val[a, b])
            if pa is not None:
                row['direction'] = classify(gclq[a, b], pa[a, b],
                                            None if pr is None else pr[a, b], alpha=alpha)
                row['significant'] = bool(pa[a, b] < alpha
                                          or (pr is not None and pr[a, b] < alpha))
            rows.append(row)
    return pd.DataFrame(rows)


def local_to_dataframe(lclq: np.ndarray,
                       coords: np.ndarray,
                       types: np.ndarray,
                       p_attract: Optional[np.ndarray] = None,
                       p_repel: Optional[np.ndarray] = None,
                       type_names: Optional[Union[Sequence[str], Mapping[int, str]]] = None,
                       point_ids: Optional[Sequence[Any]] = None,
                       alpha: float = 0.05) -> pd.DataFrame:
    """Flatten the local quotients into a tidy frame, one row per point x target type.

    For every point only the row belonging to **its own** source type is emitted (that is the row
    the local statistic is defined for), which is the same convention as
    :meth:`asw_stclq.core.ASW_STCLQ.export_results_to_csv` and keeps the table at ``N x K`` rows
    instead of the full ``N x K x K`` cube.

    Parameters
    ----------
    lclq : ndarray, shape (n, K, K)
        ``lclq[i, a, b]`` is the local quotient of point ``i`` for source type ``a + 1`` and
        target type ``b + 1``.
    coords : ndarray, shape (n, 2)
    types : ndarray, shape (n,)
        1-indexed type of each point.
    p_attract, p_repel : ndarray, shape (n, K, K), optional
    type_names : sequence or mapping, optional
    point_ids : sequence, optional
        Identifiers for the rows; defaults to 1..n.
    alpha : float, default 0.05
    """
    lclq = np.asarray(lclq, dtype=float)
    if lclq.ndim != 3 or lclq.shape[1] != lclq.shape[2]:
        raise ValueError(f'lclq must have shape (n, K, K), got {lclq.shape}')
    n, k = lclq.shape[0], lclq.shape[1]
    coords = np.asarray(coords, dtype=float)
    types = np.asarray(types)

    if coords.shape[0] != n:
        raise ValueError(f'coords has {coords.shape[0]} rows but lclq has {n} points')
    if types.shape[0] != n:
        raise ValueError(f'types has {types.shape[0]} entries but lclq has {n} points')

    names = _type_names(type_names, k)
    pa = _as_matrix(p_attract, 'p_attract', (n, k, k))
    pr = _as_matrix(p_repel, 'p_repel', (n, k, k))
    ids = list(range(1, n + 1)) if point_ids is None else list(point_ids)
    if len(ids) != n:
        raise ValueError(f'point_ids has {len(ids)} entries but there are {n} points')

    rows = []
    for i in range(n):
        a = int(types[i]) - 1
        if not 0 <= a < k:
            raise ValueError(
                f'point {i} has type {types[i]} which is outside 1..{k}')
        for b in range(k):
            row: Dict[str, Any] = {
                'point_id': ids[i],
                'longitude': float(coords[i, 0]),
                'latitude': float(coords[i, 1]),
                'source_type': a + 1,
                'source_name': names[a],
                'target_type': b + 1,
                'target_name': names[b],
                'lclq': float(lclq[i, a, b]),
            }
            if pa is not None:
                row['p_attract'] = float(pa[i, a, b])
            if pr is not None:
                row['p_repel'] = float(pr[i, a, b])
            if pa is not None:
                row['direction'] = classify(lclq[i, a, b], pa[i, a, b],
                                            None if pr is None else pr[i, a, b], alpha=alpha)
            rows.append(row)
    return pd.DataFrame(rows)
