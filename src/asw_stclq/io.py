"""
File and array input/output helpers
===================================

Everything in this module is deliberately **thin**: the tables are ordinary
:class:`pandas.DataFrame` objects, the coordinates are ordinary NumPy arrays, and no column name is
hard-wired. Hard-coded column names are the single most common reason a spatial toolkit is
unusable on someone else's data, so the caller always names the columns
(``lon_col="X"``, ``type_col="crime"``, ...).

Formats
-------
==============================  ==========================  ============================
Reader                          Backing library             Notes
==============================  ==========================  ============================
``load_table('*.csv')``         pandas (hard dependency)    delimiter auto-detected
``load_table('*.tsv')``         pandas (hard dependency)
``load_table('*.parquet')``     pyarrow or fastparquet      needs the ``[io]`` extra
``load_table('*.geojson')``     ``json`` (standard lib)     Point / MultiPoint features
``load_npz('*.npz')``           NumPy                       coords/types/attributes bundle
==============================  ==========================  ============================

Writing a GeoJSON ``FeatureCollection`` is implemented here from scratch (a handful of dict
literals), so exporting results does **not** require geopandas.

Author: ASW-STCLQ SoftwareX project
Date: 2026-10
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = [
    'load_table',
    'load_npz',
    'save_npz',
    'from_arrays',
    'infer_attribute_specs',
    'to_geojson',
    'save_geojson',
    'read_geojson_points',
    'PARQUET_ENGINES',
]

#: Optional engines that can read Parquet, in order of preference.
PARQUET_ENGINES = ('pyarrow', 'fastparquet')


# =============================================================================
# Reading
# =============================================================================

def _read_parquet(path: Path, **kwargs) -> pd.DataFrame:
    """Read Parquet through whichever optional engine is installed.

    Parquet was advertised as a supported input before it existed. Rather than pull a 50 MB
    dependency into the core install (the whole point of this package is that the estimators need
    only numpy/pandas/scipy), it lives behind the ``asw_stclq[io]`` extra and is reported clearly
    when missing.
    """
    last_error: Optional[Exception] = None
    for engine in PARQUET_ENGINES:
        try:
            return pd.read_parquet(path, engine=engine, **kwargs)
        except ImportError as exc:                       # pragma: no cover - depends on env
            last_error = exc
            continue
    raise ImportError(
        f"Reading '{path.name}' needs a Parquet engine. Install the optional extra with "
        f"`pip install \"asw_stclq[io]\"` (or `pip install pyarrow`) and retry. "
        f"CSV, TSV, GeoJSON and NPZ need no extra dependency."
    ) from last_error


def read_geojson_points(path: Path) -> pd.DataFrame:
    """Read a GeoJSON file of Point / MultiPoint features into a flat table.

    Coordinates become the ``longitude`` / ``latitude`` columns and every remaining feature
    property becomes a column of its own, so the result plugs straight into
    :func:`~asw_stclq.core.prepare_asw_stclq_data`. MultiPoint features are exploded, one row per
    coordinate.
    """
    with open(path, 'r', encoding='utf-8') as fh:
        payload = json.load(fh)

    if payload.get('type') == 'FeatureCollection':
        features = payload.get('features', [])
    elif payload.get('type') == 'Feature':
        features = [payload]
    else:
        raise ValueError(
            f"'{path.name}' is not a GeoJSON FeatureCollection or Feature "
            f"(got type={payload.get('type')!r})."
        )

    rows: List[Dict[str, Any]] = []
    for feat in features:
        geom = (feat or {}).get('geometry') or {}
        props = dict((feat or {}).get('properties') or {})
        gtype = geom.get('type')
        coords = geom.get('coordinates')
        if gtype == 'Point' and coords is not None:
            points = [coords]
        elif gtype == 'MultiPoint' and coords is not None:
            points = list(coords)
        else:
            raise ValueError(
                "Only Point and MultiPoint geometries can be mapped to point data; "
                f"got {gtype!r}. Convert polygons to centroids first."
            )
        for pt in points:
            rows.append({'longitude': float(pt[0]), 'latitude': float(pt[1]), **props})

    return pd.DataFrame(rows)


def load_table(path: str,
               lon_col: str,
               lat_col: str,
               type_col: str,
               attr_cols: Optional[Sequence[str]] = None,
               time_col: Optional[str] = None,
               filter_col: Optional[str] = None,
               filter_values: Optional[Any] = None,
               chunksize: Optional[int] = None,
               **read_kwargs) -> pd.DataFrame:
    """Read a point-event table from disk, with the column roles given explicitly.

    Parameters
    ----------
    path : str
        ``.csv`` / ``.tsv`` / ``.txt`` / ``.parquet`` / ``.geojson`` / ``.json``. The format is
        chosen by extension.
    lon_col, lat_col, type_col : str
        Names of the coordinate and type columns. For GeoJSON these are always
        ``'longitude'`` / ``'latitude'``, so pass those unless your features carry their own
        coordinate properties.
    attr_cols : sequence of str, optional
        Attribute columns to keep, in the given order.
    time_col : str, optional
        Period column, kept for the multi-period modes.
    filter_col, filter_values : str / scalar or sequence, optional
        Keep only the rows whose ``filter_col`` is in ``filter_values`` (e.g. one region, or a
        subset of periods). Applied after reading, so large files are still read whole; combine
        with ``chunksize`` on CSV if that matters.
    chunksize : int, optional
        Passed to the CSV reader, for tables too large to hold twice. Not supported for Parquet
        or GeoJSON.
    **read_kwargs
        Forwarded to the underlying reader (``sep``, ``encoding``, ...).

    Returns
    -------
    pandas.DataFrame
        With exactly ``lon_col``, ``lat_col``, ``type_col``, the requested attribute columns and
        ``time_col`` if given; index reset.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No such file: {path}")
    suffix = path.suffix.lower()

    if suffix == '.parquet':
        if chunksize:
            raise ValueError("chunksize is not supported for Parquet in this reader")
        df = _read_parquet(path, **read_kwargs)
    elif suffix in ('.geojson', '.json'):
        df = read_geojson_points(path)
    elif suffix == '.npz':
        raise ValueError(
            "load_table() reads tabular files; use load_npz() for the '.npz' array bundle."
        )
    else:
        sep = read_kwargs.pop('sep', '\t' if suffix == '.tsv' else ',')
        if chunksize:
            parts = list(pd.read_csv(path, sep=sep, chunksize=int(chunksize), **read_kwargs))
            df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        else:
            df = pd.read_csv(path, sep=sep, **read_kwargs)

    if filter_col is not None:
        if filter_col not in df.columns:
            raise ValueError(
                f"filter column '{filter_col}' not found in {path.name}; available columns are "
                f"{list(df.columns)}")
        df = df.loc[df[filter_col].isin(np.atleast_1d(filter_values))]

    needed = [lon_col, lat_col, type_col]
    if attr_cols:
        needed += list(attr_cols)
    if time_col:
        needed.append(time_col)

    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(
            f"column(s) {missing} not found in {path.name}; available columns are "
            f"{list(df.columns)}"
        )

    return df[needed].reset_index(drop=True)


def load_npz(path: str) -> Dict[str, np.ndarray]:
    """Load the ``coords`` / ``types`` / ``attributes`` (optional ``time_periods``) bundle.

    This is the format :func:`save_npz` writes and the one the packaged example datasets use.
    """
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: np.asarray(z[k]) for k in z.files}
    for key in ('coords', 'types'):
        if key not in arrays:
            raise ValueError(
                f"'{Path(path).name}' does not contain '{key}'; found {sorted(arrays)}. "
                f"Expected at least 'coords' (n,2) and 'types' (n,)."
            )
    if arrays['coords'].ndim != 2 or arrays['coords'].shape[1] != 2:
        raise ValueError(f"'coords' must have shape (n, 2), got {arrays['coords'].shape}")
    arrays['types'] = arrays['types'].astype(np.int64)
    return arrays


def save_npz(path: str,
             coords: np.ndarray,
             types: np.ndarray,
             attributes: Optional[np.ndarray] = None,
             time_periods: Optional[np.ndarray] = None) -> None:
    """Write the input arrays to a compressed ``.npz`` bundle (the reader's counterpart)."""
    coords, types, attributes, time_periods = from_arrays(coords, types, attributes, time_periods)
    payload = {'coords': coords, 'types': types}
    if attributes is not None:
        payload['attributes'] = attributes
    if time_periods is not None:
        payload['time_periods'] = time_periods
    np.savez_compressed(path, **payload)


# =============================================================================
# Validating bare arrays
# =============================================================================

def from_arrays(coords: np.ndarray,
                types: np.ndarray,
                attributes: Optional[np.ndarray] = None,
                time_periods: Optional[np.ndarray] = None
                ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Validate bare arrays and return the canonical ``(coords, types, attributes, periods)``.

    Every analysis entry point of this package assumes the same three invariants, and violating
    any of them produces a plausible-looking but wrong matrix rather than an error. They are
    checked here in one place:

    * ``coords`` is ``(n, 2)`` float64 in ``[lon, lat]`` degrees;
    * ``types`` has length ``n`` and **every type occurs at least once** (a type label of ``0`` or
      a gap in the 1..K sequence silently shifts the rows of the K x K matrix);
    * ``attributes``, if given, is ``(n, m)`` and numeric.
    """
    coords = np.ascontiguousarray(coords, dtype=np.float64)
    types = np.asarray(types)

    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"coords must have shape (n, 2), got {coords.shape}")
    n = coords.shape[0]

    if types.ndim != 1:
        raise ValueError(f"types must be one-dimensional, got shape {types.shape}")
    if types.shape[0] != n:
        raise ValueError(
            f"coords and types disagree on n: {coords.shape[0]} vs {types.shape[0]}")

    unique = np.unique(types)
    if unique.size == 0:
        raise ValueError('types contains no observations')
    if unique.min() < 1:
        raise ValueError(
            f"type labels are 1-indexed; found {unique.min()}. Shift them with "
            f"`types = types - types.min() + 1`.")
    if unique.size != unique.max():
        missing = sorted(set(range(1, int(unique.max()) + 1)) - set(unique.tolist()))
        raise ValueError(
            f"type labels must be contiguous 1..K, but {missing} never occur. Drop the empty "
            f"labels (`np.unique(types, return_inverse=True)`) before analysing.")
    types = types.astype(np.int64)

    if attributes is not None:
        attributes = np.ascontiguousarray(attributes, dtype=np.float64)
        if attributes.ndim != 2:
            raise ValueError(f"attributes must be two-dimensional, got shape {attributes.shape}")
        if attributes.shape[0] != n:
            raise ValueError(
                f"coords and attributes disagree on n: {coords.shape[0]} vs {attributes.shape[0]}")
        if not np.isfinite(attributes).all():
            raise ValueError('attributes contain NaN or infinity')

    if time_periods is not None:
        time_periods = np.asarray(time_periods)
        if time_periods.shape[0] != n:
            raise ValueError(
                f"coords and time_periods disagree on n: {coords.shape[0]} vs {time_periods.shape[0]}")

    return coords, types, attributes, time_periods


# =============================================================================
# Attribute type inference
# =============================================================================

def infer_attribute_specs(df: pd.DataFrame,
                          attr_cols: Sequence[str],
                          bandwidths: Optional[Dict[str, float]] = None):
    """Guess an :class:`~asw_stclq.core.AttributeSpec` list from a table.

    Rules (deliberately simple and explainable, because the user has to be able to disagree):

    * integer-valued with 2 distinct values -> ``BINARY``;
    * integer-valued with at most 10 distinct values -> ``CATEGORICAL``;
    * anything else -> ``CONTINUOUS`` with a Silverman bandwidth, unless the caller supplies one.

    The attribute *type* is what decides the kernel, so a wrong guess changes the statistic, not
    merely its speed. Always print the result and check it.
    """
    from .core import AttributeBandwidthSelector, AttributeSpec, AttributeType

    bandwidths = dict(bandwidths or {})
    specs: List[Any] = []
    for col in attr_cols:
        if col not in df.columns:
            raise ValueError(f"attribute column '{col}' is not in the table")
        series = df[col]
        values = pd.to_numeric(series, errors='coerce')
        numeric = values.notna().all()
        n_unique = int(pd.unique(series.dropna()).size) if hasattr(pd, 'unique') else int(series.nunique())

        if not numeric:
            specs.append(AttributeSpec(col, AttributeType.CATEGORICAL))
            continue

        is_integer = bool(np.allclose(values.to_numpy(dtype=float), np.round(values.to_numpy(dtype=float))))
        if is_integer and n_unique <= 2:
            specs.append(AttributeSpec(col, AttributeType.BINARY))
        elif is_integer and n_unique <= 10:
            specs.append(AttributeSpec(col, AttributeType.CATEGORICAL))
        else:
            bw = bandwidths.get(col)
            if bw is None:
                arr = values.to_numpy(dtype=float)
                bw = AttributeBandwidthSelector.silverman_rule(arr)
            specs.append(AttributeSpec(col, AttributeType.CONTINUOUS, bandwidth=float(bw)))
    return specs


# =============================================================================
# GeoJSON output (no optional dependency)
# =============================================================================

def to_geojson(coords: np.ndarray,
               properties: Optional[Sequence[Dict[str, Any]]] = None,
               values: Optional[np.ndarray] = None,
               value_name: str = 'value') -> Dict[str, Any]:
    """Build a GeoJSON ``FeatureCollection`` of Points, as plain dictionaries.

    Implemented without geopandas on purpose: exporting a result should not turn a three-package
    install into a twenty-package one. ``values`` (one per point) is folded into the properties
    under ``value_name``, which is what the local quotients need.
    """
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"coords must have shape (n, 2), got {coords.shape}")
    n = coords.shape[0]

    if properties is None:
        properties = [{} for _ in range(n)]
    if len(properties) != n:
        raise ValueError(
            f"properties has {len(properties)} entries but coords has {n} points")
    if values is not None:
        values = np.asarray(values).ravel()
        if values.shape[0] != n:
            raise ValueError(
                f"values has {values.shape[0]} entries but coords has {n} points")

    feats: List[Dict[str, Any]] = []
    for i in range(n):
        props = dict(properties[i])
        if values is not None:
            v = values[i]
            props[value_name] = (None if (isinstance(v, float) and not np.isfinite(v))
                                 else float(v))
        feats.append({
            'type': 'Feature',
            'geometry': {'type': 'Point',
                         'coordinates': [float(coords[i, 0]), float(coords[i, 1])]},
            'properties': props,
        })
    return {'type': 'FeatureCollection', 'features': feats}


def save_geojson(path: str,
                 coords: np.ndarray,
                 properties: Optional[Sequence[Dict[str, Any]]] = None,
                 values: Optional[np.ndarray] = None,
                 value_name: str = 'value') -> None:
    """Write :func:`to_geojson` output to disk as UTF-8 JSON."""
    payload = to_geojson(coords, properties=properties, values=values, value_name=value_name)
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, ensure_ascii=False)
