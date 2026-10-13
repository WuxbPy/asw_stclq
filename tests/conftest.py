"""Shared test fixtures: synthetic point data and attribute specs."""

import numpy as np
import pytest


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(20260923)


@pytest.fixture(scope="session")
def synth(rng):
    """
    Synthetic point pattern: n=1200, 3 types, 2 attributes (continuous + categorical).

    Coordinates are given in longitude/latitude (near London); at a spatial bandwidth of the order of 800 m the neighbourhoods are relatively sparse.
    """
    n = 1200
    coords = np.column_stack([
        -0.09 + rng.normal(0, 0.008, n),
        51.51 + rng.normal(0, 0.008, n),
    ])
    types = rng.integers(1, 4, n)                      # 1..3
    attributes = np.column_stack([
        rng.normal(5.0, 1.5, n),                        # continuous
        rng.integers(0, 2, n).astype(float),            # categorical
    ])
    return {"coords": coords, "types": types, "attributes": attributes, "n": n}


@pytest.fixture(scope="session")
def synth_attrs():
    """Attribute specs corresponding to `synth` (continuous + categorical)."""
    from asw_stclq import AttributeSpec, AttributeType
    return [
        AttributeSpec("severity", AttributeType.CONTINUOUS, bandwidth=1.2),
        AttributeSpec("time_of_day", AttributeType.CATEGORICAL),
    ]
