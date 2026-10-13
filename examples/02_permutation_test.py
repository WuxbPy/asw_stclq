"""
Example 2: significance test -- permutation test and multiple correction
========================================================================

Demonstrates Monte Carlo permutation test, one-tailed p-values, Bonferroni and FDR correction.

Run:
    python examples/02_permutation_test.py
"""

import numpy as np

from asw_stclq import ASW_STCLQ, AttributeSpec, AttributeType


def make_data(n=1200, seed=1):
    rng = np.random.default_rng(seed)
    coords = np.column_stack([
        -0.09 + rng.normal(0, 0.008, n),
        51.51 + rng.normal(0, 0.008, n),
    ])
    types = rng.integers(1, 4, n)
    attributes = np.column_stack([
        rng.normal(5.0, 1.5, n),
        rng.integers(0, 2, n).astype(float),
    ])
    return coords, types, attributes


def main():
    coords, types, attributes = make_data()
    bandwidth = 800.0

    specs = [
        AttributeSpec("severity", AttributeType.CONTINUOUS, bandwidth=1.2),
        AttributeSpec("time_of_day", AttributeType.CATEGORICAL),
    ]
    model = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=True, verbose=False)

    result = model.monte_carlo_test_global(
        coords, types, attributes, bandwidth, n_permutations=199, alpha=0.05,
        seed=2026,          # an integer seed makes the whole test reproducible
    )

    obs = result["observed_gclq"]
    p_attr = result["p_attract"]          # one-tailed (clustering direction)
    p_fdr = result["p_attract_fdr"]       # after FDR correction
    p_bonf = result["p_attract_bonferroni"]
    K = obs.shape[0]

    print(f"n_permutations = {result['n_permutations']}   K×K = {K}×{K} "
          f"({result['n_tests']} tests in total)\n")

    print("source->target      CLQ      p(clustering)   p(FDR)   p(Bonf)   significant?")
    for a in range(K):
        for b in range(K):
            sig = "**" if result["significant_fdr"][a, b] else ""
            print(f"{a + 1}→{b + 1}     {obs[a, b]:8.3f}  "
                  f"{p_attr[a, b]:7.3f}  {p_fdr[a, b]:7.3f}  "
                  f"{p_bonf[a, b]:7.3f}   {sig}")

    # --- the same table, as a frame you can filter, sort and export ---
    # 'direction' encodes the three-line rule everybody re-derives: read the clustering direction
    # off the one-tailed p_attract, never off a two-tailed p-value.
    from asw_stclq import global_to_dataframe

    frame = global_to_dataframe(
        obs,
        p_attract=p_attr, p_repel=result["p_repel"], p_fdr=p_fdr,
        type_names={1: "Type A", 2: "Type B", 3: "Type C"},
    )
    interesting = frame.loc[frame["direction"] != "random"]
    print(f"\nAs a frame: {len(interesting)} of {len(frame)} cells are not 'random'")
    if len(interesting):
        print(interesting[["source_name", "target_name", "clq", "p_attract",
                           "direction"]].to_string(index=False))

    print("\nNotes:")
    print("  - The clustering test should use a **one-tailed** p-value; a two-tailed test counts 'significant repulsion' as an extreme case,")
    print("    thereby systematically reducing the power of the clustering test.")
    print("  - The whole analysis involves K×K hypotheses and must undergo multiple-testing correction.")
    print(f"  - Number of cells significant after FDR correction: {int(result['significant_fdr'].sum())}")
    print("  - The permutation seeds are drawn once and handed out by index, so the p-values do not")
    print("    depend on the worker count: passing n_jobs=8 above gives exactly the same numbers.")


if __name__ == "__main__":
    main()
