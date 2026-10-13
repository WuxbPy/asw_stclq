"""
Command line entry point
========================

``pip install asw_stclq`` used to leave the PATH empty: no console script, no ``__main__``. These
tests cover the first kilometre - version, environment self-test, and the dataset doctor.
"""

import numpy as np
import pytest

from asw_stclq.__main__ import main


def test_version_flag_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "asw_stclq" in capsys.readouterr().out


def test_no_arguments_prints_help(capsys):
    assert main([]) == 0
    assert "doctor" in capsys.readouterr().out


def test_selftest_passes(capsys):
    code = main(["--selftest"])
    out = capsys.readouterr().out
    assert "ALL CHECKS PASSED" in out, out
    assert code == 0


def test_selftest_subcommand(capsys):
    assert main(["selftest"]) == 0
    assert "ALL CHECKS PASSED" in capsys.readouterr().out


def test_doctor_on_npz(tmp_path, capsys):
    n = 300
    rng = np.random.default_rng(0)
    path = tmp_path / "points.npz"
    np.savez(path,
             coords=np.column_stack([-0.09 + rng.normal(0, 0.01, n),
                                     51.51 + rng.normal(0, 0.01, n)]),
             types=rng.integers(1, 4, n),
             attributes=np.column_stack([rng.normal(5, 1.5, n), rng.integers(0, 2, n)]))
    code = main(["doctor", str(path), "--bandwidth", "800"])
    out = capsys.readouterr().out
    assert code == 0
    assert "rho" in out and "points" in out
    # the memory caveat about the truncation radius must be printed, not left implicit
    assert "truncation radius" in out


def test_doctor_on_csv(tmp_path, capsys):
    import pandas as pd
    n = 300
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "lon": -0.09 + rng.normal(0, 0.01, n),
        "lat": 51.51 + rng.normal(0, 0.01, n),
        "kind": rng.integers(1, 4, n),
        "severity": rng.normal(5, 1.5, n),
    })
    path = tmp_path / "points.csv"
    df.to_csv(path, index=False)
    code = main(["doctor", str(path), "--lon", "lon", "--lat", "lat",
                 "--type-col", "kind", "--attr", "severity", "--bandwidth", "800"])
    out = capsys.readouterr().out
    assert code == 0
    assert "severity" in out


def test_doctor_missing_file():
    assert main(["doctor", "/nonexistent/file.csv"]) == 2
