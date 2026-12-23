"""
Example 1: quick start -- global ASW-STCLQ
==========================================

Demonstrates the shortest path: build attribute specs -> build a model -> compute the global matrix.

Run:
    python examples/01_quickstart.py
"""

import numpy as np

from asw_stclq import ASW_STCLQ, AttributeSpec, AttributeType


def make_data(n=1500, seed=0):
    """Synthetic point pattern: 3 types, 2 attributes."""
    rng = np.random.default_rng(seed)
    coords = np.column_stack([
        -0.09 + rng.normal(0, 0.008, n),
        51.51 + rng.normal(0, 0.008, n),
    ])
    types = rng.integers(1, 4, n)
    attributes = np.column_stack([
        rng.normal(5.0, 1.5, n),                 # continuous: severity
        rng.integers(0, 2, n).astype(float),     # categorical: day/night
    ])
    return coords, types, attributes


def main():
    coords, types, attributes = make_data()

    specs = [
        AttributeSpec("severity", AttributeType.CONTINUOUS, bandwidth=1.2),
        AttributeSpec("time_of_day", AttributeType.CATEGORICAL),
    ]

    model = ASW_STCLQ(
        attribute_specs=specs,
        use_attribute_weights=True,
        spatial_cutoff_factor=3.0,      # Gaussian kernel cutoff factor (3.0 recommended)
        verbose=False,
    )

    bandwidth = 800.0                    # metres
    res = model.single_period_global_asw_stclq(coords, types, attributes, bandwidth)
    mat = res["mc_gclq"]

    n_types = int(types.max())
    names = [f"type{i}" for i in range(1, n_types + 1)]

    print(f"Data: n = {len(coords):,}   n_types = {n_types}   bandwidth = {bandwidth:.0f} m")
    print("\nGlobal ASW-STCLQ matrix (rows = source type, columns = target type)")
    print("        " + "".join(f"{n:>10s}" for n in names))
    for i, row in enumerate(mat):
        print(f"{names[i]:>8s}" + "".join(f"{v:>10.3f}" for v in row))

    # Normalization identity self-check: sum_b CLQ_ab * p_{b|a} = 1
    counts = np.array([np.sum(types == (b + 1)) for b in range(n_types)], dtype=float)
    p_share = (counts[None, :] - np.eye(n_types)) / (len(types) - 1)
    print("\nNormalization identity sum_b CLQ_ab*p_{b|a} (should all be 1):",
          np.round((mat * p_share).sum(axis=1), 10))

    # Neighbourhood fraction rho -- a required parameter when reporting results
    n = len(coords)
    from scipy.spatial import cKDTree
    tree = cKDTree(coords)
    lat = float(coords[:, 1].mean())
    scale_min = 111000.0 * min(np.cos(np.radians(lat)), 1.0)
    idx = np.random.default_rng(1).choice(n, size=min(2000, n), replace=False)
    k_bar = float(tree.query_ball_point(coords[idx], bandwidth / scale_min,
                                        return_length=True).mean()) - 1.0
    print(f"Neighbourhood fraction rho = k_bar/N = {k_bar:.0f}/{n} = {k_bar / n:.4f}")
    if k_bar / n > 0.01:
        print("  WARNING rho > 0.01: the co-location quotient may be mechanically compressed to 1, conclusions must be limited to descriptive")


if __name__ == "__main__":
    main()
