"""
Example 3: calibrated attribute-conditional permutation test (the core difference of this tool relative to existing implementations)
====================================================================================================================================

Background
----------
Under attribute weighting, the traditional "group-label permutation" test is **invalid** -- at the nominal 0.05 level the Type I
error rate rises to 0.145–0.175 (200 replications, 499 permutations). Reason: label permutation underestimates the null-distribution variance.

This tool provides **attribute-conditional permutation**: it permutes the attribute columns while preserving the marginal distribution of the attributes and the spatial-weight geometry,
restoring the test to 0.015–0.050 without loss of power.

This example runs both schemes side by side on the same data to show the difference between them.

Run:
    python examples/03_calibrated_conditional_test.py
"""

import numpy as np

from asw_stclq import (ASW_STCLQ, AttributeSpec, AttributeType,
                   conditional_localization_test)


def make_data(n=1500, seed=2):
    """
    Synthetic data: make the type 1 -> type 2 co-location appear **only** near type 1 points with high z,
    so as to demonstrate the detectability of "conditionality".

    Construction:
      - source-type points: half take low z, half take high z;
      - type 2 points are additionally generated only near **high-z source points** (i.e. conditional enhancement);
      - the rest are background type 2/3 points.
    The conditioning interval is set at z in [7, 10] (consistent with the controlled simulation setting of the paper).

    Note the spatial scale: the point cloud spans about 2 km in longitude and about 3 km in latitude,
    so a 700 m neighbourhood covers only a small part of the whole pattern (rho is not so large as to compress the results).

    Also note: the attribute-similarity weight acts on **both endpoints of a point pair**, so the conditional-enhancement points themselves
    should also take high z; otherwise the attribute kernel between them and the high-z source points approaches 0 and they are excluded.
    """
    rng = np.random.default_rng(seed)

    # source type 1
    n_src = 400
    half = n_src // 2
    z_src = np.concatenate([rng.normal(5.0, 0.8, half),
                            rng.normal(8.5, 0.5, n_src - half)])
    coords_src = np.column_stack([
        -0.09 + rng.normal(0, 0.030, n_src),
        51.51 + rng.normal(0, 0.030, n_src),
    ])

    # conditional enhancement: generate type 2 points only near high-z source points (about 2 per high-z source point)
    hi_idx = np.where(z_src > 7.0)[0]
    n_cond = min(2 * hi_idx.size, 700)
    parent = rng.choice(hi_idx, n_cond)
    coords_cond = coords_src[parent] + rng.normal(0, 0.0015, (n_cond, 2))

    # background type 2 / 3
    n_bg = max(n - n_src - n_cond, 10)
    coords_bg = np.column_stack([
        -0.09 + rng.normal(0, 0.030, n_bg),
        51.51 + rng.normal(0, 0.030, n_bg),
    ])
    types_bg = rng.integers(2, 4, n_bg)

    coords = np.vstack([coords_src, coords_cond, coords_bg])
    types = np.concatenate([np.ones(n_src, dtype=int),
                            np.full(n_cond, 2),
                            types_bg])
    z = np.concatenate([z_src,
                        rng.normal(8.5, 0.5, n_cond),   # conditional-enhancement points: attribute-similar to high-z source points
                        rng.normal(5.0, 1.0, n_bg)])
    tod = rng.integers(0, 2, len(coords)).astype(float)

    return coords, types, np.column_stack([z, tod])


def main():
    coords, types, attributes = make_data()
    bandwidth = 700.0
    z_index = 0

    spec = AttributeSpec("z", AttributeType.CONTINUOUS, bandwidth=1.0)
    model = ASW_STCLQ(attribute_specs=[spec], use_attribute_weights=True, verbose=False)

    # conditioning interval: z in [7, 10], consistent with the generating mechanism
    z_range = (7.0, 10.0)

    common = dict(model=model, coords=coords, types=types, attributes=attributes,
                  bandwidth=bandwidth, src_type=1, tgt_type=2, z_index=z_index,
                  z_range=z_range, n_permutations=199, seed=3)

    print(f"Data n = {len(coords):,}   bandwidth = {bandwidth:.0f} m")
    print(f"Conditioning interval z in [{z_range[0]:.2f}, {z_range[1]:.2f}]\n")

    res_cal = conditional_localization_test(**common, permute="attribute")
    res_nai = conditional_localization_test(**common, permute="label")

    print(f"{'scheme':<22}{'Δ = mean_in − mean_out':>26}{'p-value':>12}")
    print("-" * 62)
    print(f"{'attribute-conditional permutation (calibrated)':<22}{res_cal['diff_obs']:>26.4f}"
          f"{res_cal['p_value']:>12.3f}")
    print(f"{'group-label permutation (naive)':<22}{res_nai['diff_obs']:>26.4f}"
          f"{res_nai['p_value']:>12.3f}")
    print("-" * 62)
    print(f"conditional group n = {res_cal['n_in']}   non-conditional group n = {res_cal['n_out']}")

    print("\nInterpretation:")
    print("  - The Δ of the two schemes is identical (based on the same observation); the difference only shows up in the p-value.")
    print("  - In this example the conditional effect is strong, so both schemes detect the effect (and both hit the permutation floor).")
    print("    Their divergence appears **when the null hypothesis holds**: the naive label permutation underestimates the null-distribution variance,")
    print("    so the Type I error rate at nominal 0.05 rises to 0.145–0.175, whereas attribute-conditional permutation restores it to 0.015–0.050.")
    print("    See the controlled simulation in Section 3.4 of the methodology paper.")
    print("  - Therefore, when reporting conditional localization results, use **attribute-conditional permutation** and also give the effect size Δ;")
    print("    Δ is the 'difference of local shares', which has a different dimension from 'co-location quotient within the subgroup'")
    print("    and cannot be directly interpreted as association strength.")


if __name__ == "__main__":
    main()
