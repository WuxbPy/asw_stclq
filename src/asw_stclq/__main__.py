"""
Command line entry point
========================

``pip install asw_stclq`` used to leave the PATH completely empty - there was no console script
and no ``__main__``, so the only documented way to launch anything was
``streamlit run app/streamlit_app.py`` from a cloned repository. This module supplies the missing
first kilometre:

    python -m asw_stclq --version      # what is installed
    python -m asw_stclq --selftest     # is this environment actually working?
    python -m asw_stclq doctor FILE     # is this dataset usable, and at which bandwidth?
    python -m asw_stclq gui             # launch the browser GUI (needs the [gui] extra)

``--selftest`` is the one to run first when something looks wrong: it reports the optional
dependencies it found and then checks the accelerated backend against the reference
implementation on a small synthetic pattern, so "the numbers look odd" can be separated from
"the installation is broken".

Author: ASW-STCLQ SoftwareX project
Date: 2026-10
"""

from __future__ import annotations

import argparse
import platform
import sys
from typing import List, Optional

__all__ = ['main']

#: Tolerance of the backend-versus-reference check, matching the paper's Fig. 1 caption.
ATOL = 1e-10


def _version() -> str:
    from . import __version__
    return __version__


def _print_environment() -> None:
    import numpy as np
    import scipy
    import pandas as pd

    print('asw_stclq %s' % _version())
    print('  python      %s (%s)' % (platform.python_version(), platform.platform(terse=True)))
    print('  numpy       %s' % np.__version__)
    print('  scipy       %s' % scipy.__version__)
    print('  pandas      %s' % pd.__version__)

    try:
        import numba
        print('  numba       %s' % numba.__version__)
    except ImportError:
        print('  numba       NOT INSTALLED  (the accelerated backend will use the NumPy fallback)')
        return

    try:
        from numba import threading_layer, get_num_threads
        from .fast import _FORK_AVAILABLE
        try:
            layer = threading_layer()
        except ValueError:
            layer = 'not initialised yet'
        print('  threading   %s, %d thread(s)' % (layer, get_num_threads()))
        print('  fork pool   %s' % ('available' if _FORK_AVAILABLE else
                                    'unavailable (permutation parallelism disabled)'))
    except Exception:                                    # pragma: no cover - cosmetic only
        pass

    for name in ('joblib', 'matplotlib', 'networkx', 'sklearn', 'geopandas', 'streamlit'):
        try:
            mod = __import__(name)
            print('  %-11s %s' % (name, getattr(mod, '__version__', 'installed')))
        except ImportError:
            pass


def _consistency_check(n: int = 2000, seed: int = 7, verbose: bool = False):
    """Compare the accelerated backend with the reference implementation on a small pattern.

    Returns ``(max_abs_difference, engine)``.
    """
    import numpy as np
    from .core import ASW_STCLQ, AttributeSpec, AttributeType
    from .fast import FastCLQv2

    rng = np.random.default_rng(seed)
    coords = np.column_stack([-0.09 + rng.normal(0, 0.01, n),
                              51.51 + rng.normal(0, 0.01, n)])
    types = rng.integers(1, 4, n)
    attributes = np.column_stack([rng.normal(5, 1.5, n),
                                  rng.integers(0, 2, n),
                                  rng.integers(0, 3, n)]).astype(float)
    bandwidth = 1500.0

    specs = [AttributeSpec('s', AttributeType.CONTINUOUS, bandwidth=1.2),
             AttributeSpec('t', AttributeType.CATEGORICAL),
             AttributeSpec('a', AttributeType.CATEGORICAL)]
    ref = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=True, verbose=False)
    max_diff = float(np.max(np.abs(
        ref.single_period_global_asw_stclq(coords, types, attributes, bandwidth)['mc_gclq']
        - FastCLQv2.gclq(FastCLQv2(coords, attributes, [0, 1, 1], [1.2, 1.0, 1.0],
                                   [1.0, 1.0, 1.0], bandwidth)._W, types, 3))))

    # reproducibility: the same seed twice, and serially vs. in parallel
    model = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=True, verbose=False, n_jobs=1)
    a = model.monte_carlo_test_global(coords, types, attributes, bandwidth,
                                      n_permutations=19, seed=123)
    b = model.monte_carlo_test_global(coords, types, attributes, bandwidth,
                                      n_permutations=19, seed=123)
    c = model.monte_carlo_test_global(coords, types, attributes, bandwidth,
                                      n_permutations=19, seed=123, n_jobs=2)
    same_seed = bool(np.array_equal(a['p_attract'], b['p_attract']))
    same_parallel = bool(np.array_equal(a['p_attract'], c['p_attract']))
    return max_diff, same_seed, same_parallel


def cmd_selftest(args) -> int:
    print('=' * 72)
    print('asw_stclq environment self-test')
    print('=' * 72)
    _print_environment()

    print('\nconsistency of the accelerated backend against the reference implementation ...')
    try:
        max_diff, same_seed, same_parallel = _consistency_check()
    except Exception as exc:                             # pragma: no cover - diagnostic path
        print('  FAILED to run the check: %s: %s' % (type(exc).__name__, exc))
        return 1

    ok = True
    status = 'OK  ' if max_diff <= ATOL else 'FAIL'
    print('  [%s] max |fast - reference| = %.3e  (tolerance %.0e)' % (status, max_diff, ATOL))
    ok &= max_diff <= ATOL

    status = 'OK  ' if same_seed else 'FAIL'
    print('  [%s] same seed reproduces the p-values' % status)
    ok &= same_seed

    status = 'OK  ' if same_parallel else 'FAIL'
    print('  [%s] n_jobs=1 and n_jobs=2 give identical p-values' % status)
    ok &= same_parallel

    print('\n%s' % ('ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'))
    return 0 if ok else 1


def cmd_doctor(args) -> int:
    """Report whether a dataset is usable, and at which bandwidth, before any analysis."""
    import numpy as np
    from pathlib import Path

    from .core import ASW_STCLQ, AttributeSpec, AttributeType, prepare_asw_stclq_data
    from .diagnostics import (DEFAULT_RHO_MAX, format_report, neighbourhood_fraction,
                              run_diagnostics)
    from .io import from_arrays, infer_attribute_specs, load_npz, load_table

    path = Path(args.path)
    if not path.exists():
        print('error: no such file: %s' % path, file=sys.stderr)
        return 2

    if path.suffix.lower() == '.npz':
        bundle = load_npz(str(path))
        coords, types, attributes, periods = from_arrays(
            bundle['coords'], bundle['types'], bundle.get('attributes'),
            bundle.get('time_periods'))
        specs = [AttributeSpec('attr_%d' % i, AttributeType.CONTINUOUS)
                 for i in range(attributes.shape[1])] if attributes is not None else []
    else:
        import pandas as pd
        df = load_table(str(path), lon_col=args.lon, lat_col=args.lat,
                        type_col=args.type_col, attr_cols=args.attr or None)
        coords, types, attributes = prepare_asw_stclq_data(
            df, args.lon, args.lat, args.type_col, list(args.attr or []))
        specs = infer_attribute_specs(df, list(args.attr or [])) if args.attr else []

    print('dataset : %s' % path.name)
    print('  points   %d' % coords.shape[0])
    print('  types    %s' % ', '.join('%d (%d points)' % (t, c)
                                      for t, c in zip(*np.unique(types, return_counts=True))))
    if attributes is not None:
        print('  attributes %s' % ', '.join('%s [%s]' % (getattr(s, 'name', '?'),
                                                         getattr(getattr(s, 'type', None), 'value', '?'))
                                            for s in specs))

    bandwidth = float(args.bandwidth)
    rho = neighbourhood_fraction(coords, bandwidth)
    kbar = rho * coords.shape[0]
    print('\nbandwidth %.0f m' % bandwidth)
    print('  rho = %.5f   (limit %.3f)   average neighbours within b = %.0f'
          % (rho, DEFAULT_RHO_MAX, kbar))
    print('  NOTE: rho counts pairs within the bandwidth b, but the accelerated backend caches')
    print('        pairs out to the truncation radius (cutoff_factor x b for the Gaussian')
    print('        kernel). Memory therefore follows the LARGER pair count, not rho: on the')
    print('        bundled Avon dataset (b = 100 m, cutoff factor 3) rho implies kbar = 143')
    print('        while the cached structure holds 513 neighbours per point - 3.6x more.')
    print('        Use cutoff_factor to trade memory against truncation error.')

    model = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=bool(specs), verbose=False)
    print()
    print(format_report(run_diagnostics(coords, types, attributes, specs, bandwidth),
                        only_problems=False))
    return 0


def cmd_gui(args) -> int:
    import subprocess
    from pathlib import Path

    entry = Path(__file__).resolve().parent.parent.parent / 'app' / 'streamlit_app.py'
    if not entry.exists():
        print('error: the Streamlit app is not bundled with the installed package.', file=sys.stderr)
        print('       Clone the repository and run `streamlit run app/streamlit_app.py`,', file=sys.stderr)
        print('       or install from a checkout so that app/ is present.', file=sys.stderr)
        return 2
    return subprocess.call([sys.executable, '-m', 'streamlit', 'run', str(entry)])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='asw-stclq',
        description='Attribute-Similarity-Weighted Spatiotemporal Co-location Quotient toolkit.',
    )
    parser.add_argument('--version', action='version', version='asw_stclq %s' % _version())
    parser.add_argument('--selftest', action='store_true',
                        help='check the installation and the accelerated backend')
    sub = parser.add_subparsers(dest='command')

    doc = sub.add_parser('doctor', help='inspect a dataset before analysing it')
    doc.add_argument('path')
    doc.add_argument('--bandwidth', type=float, default=500.0,
                     help='bandwidth in metres to evaluate (default 500)')
    doc.add_argument('--lon', default='longitude')
    doc.add_argument('--lat', default='latitude')
    doc.add_argument('--type-col', dest='type_col', default='type_id')
    doc.add_argument('--attr', nargs='*', default=None,
                     help='attribute column names')
    doc.set_defaults(func=cmd_doctor)

    gui = sub.add_parser('gui', help='launch the Streamlit GUI (needs the [gui] extra)')
    gui.set_defaults(func=cmd_gui)

    test = sub.add_parser('selftest', help='same as --selftest')
    test.set_defaults(func=cmd_selftest)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, 'selftest', False):
        return cmd_selftest(args)
    if getattr(args, 'command', None) is None:
        parser.print_help()
        return 0
    return int(args.func(args) or 0)


if __name__ == '__main__':                               # pragma: no cover
    raise SystemExit(main())
