"""Public API and package structure tests."""

import importlib

import pytest


def test_version():
    import asw_stclq
    assert isinstance(asw_stclq.__version__, str)
    assert asw_stclq.__version__.count(".") >= 1


def test_all_names_are_importable():
    import asw_stclq
    for name in asw_stclq.__all__:
        assert hasattr(asw_stclq, name), f"{name} in __all__ cannot be imported from the package root"


def test_core_symbols():
    from asw_stclq import (ASW_STCLQ, AttributeSpec, AttributeType, KernelType,
                       TemporalWeightType, AttributeKernelCalculator,
                       AttributeBandwidthSelector,
                       benjamini_hochberg_fdr, bonferroni_correction)
    assert ASW_STCLQ is not None
    assert AttributeType.CONTINUOUS is not None
    assert AttributeType.CATEGORICAL is not None


def test_accelerated_engine_available():
    """The sparse permutation engine should be importable (it falls back to pure Python when numba is missing)."""
    from asw_stclq import FastCLQv2
    assert hasattr(FastCLQv2, "test_label_permutation")
    assert hasattr(FastCLQv2, "test_attribute_permutation_fused")


def test_cross_implementation_baseline():
    """The GTWCLQ port should be usable for cross-implementation benchmarking."""
    from asw_stclq import GTWCLQMatlabPort
    port = GTWCLQMatlabPort(use_standard_gaussian=True)
    assert hasattr(port, "fun_gclqt")


@pytest.mark.parametrize("mod", ["asw_stclq.core", "asw_stclq.fast",
                                 "asw_stclq.conditional", "asw_stclq.gtwclq"])
def test_submodules_import(mod):
    assert importlib.import_module(mod) is not None


def test_no_gpu_backend_is_advertised():
    """
    This package is a pure-CPU implementation. The ASW_STCLQ constructor should no longer accept a use_gpu parameter
    (the paper has made clear that GPU is not implemented).
    """
    import inspect
    from asw_stclq import ASW_STCLQ
    params = inspect.signature(ASW_STCLQ.__init__).parameters
    assert "use_gpu" not in params
    assert "spatial_cutoff_factor" in params
