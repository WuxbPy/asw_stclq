"""
Example 5: FGWCLQ -- fuzzy neighbourhood weights
================================================

Demonstrates the fuzzy-membership component ``w_f`` that turns the deterministic kernel into
the Fuzzy Geographically Weighted Colocation Quotient (FGWCLQ) of

    Li L, Duan L, Li M, Mai X. Exploring the spatial association between spatial categorical
    data using a fuzzy geographically weighted colocation quotient method.
    ISPRS Int. J. Geo-Inf. 2025;14(8):296. https://doi.org/10.3390/ijgi14080296

The fuzzy kernel replaces the hard distance cutoff by a continuous membership on the soft
interval [d1, d2]: full weight inside d1, a linear decay across the transition zone, and
exactly zero beyond d2. Because the membership multiplies the ordinary spatial kernel,
FGWCLQ is the ``w_s * w_f`` member of the same composable weight engine -- there is no
separate code path and no separate interface.

The example covers the three things a user needs in practice:

  (a) how to obtain d1 and d2 (the paper's rule of thumb plus an explicit multi-scale sweep);
  (b) that the soft boundary really is continuous, unlike the deterministic cutoff;
  (c) that shrinking the transition zone recovers the deterministic kernel exactly, so the
      fuzzy component is a strict extension rather than a different estimator.

Run:
    python examples/05_fgwclq_fuzzy.py
"""

import numpy as np

from asw_stclq import (
    ASW_STCLQ,
    AttributeSpec,
    AttributeType,
    fuzzy_bandwidth_rule_of_thumb,
    fuzzy_membership,
)


def make_data(n=1200, seed=0):
    """Synthetic point pattern: 3 types, 2 attributes.

    The type is tied to the cluster a point falls in (with 20% noise), so that the type
    labels carry a genuine spatial association and the quotient matrix is informative
    rather than sitting at 1 everywhere.
    """
    rng = np.random.default_rng(seed)
    centres = np.array([[-0.105, 51.505], [-0.085, 51.520], [-0.070, 51.500]])
    which = rng.integers(0, 3, n)
    coords = centres[which] + rng.normal(0, 0.006, (n, 2))
    types = which + 1
    noise = rng.random(n) < 0.20                      # 20% of the labels are unrelated to location
    types[noise] = rng.integers(1, 4, int(noise.sum()))
    attributes = np.column_stack([
        rng.normal(5.0, 1.5, n),                 # continuous
        rng.integers(0, 2, n).astype(float),     # categorical
    ])
    return coords, types, attributes


def rule_of_thumb(coords):
    """Bandwidths from the paper's rule of thumb: d1 = max(0, m - s), d2 = m + s."""
    d1, d2 = fuzzy_bandwidth_rule_of_thumb(coords)
    print("\n[1] Data-driven bandwidths (paper Eq. 7-8: d1 = max(0, m - sigma), d2 = m + sigma)")
    print(f"    rule of thumb over all point pairs:  d1 = {d1:,.0f} m   d2 = {d2:,.0f} m")
    return d1, d2


def show_membership(d1, d2):
    """The membership profile, including the exact values at both boundaries."""
    print("\n[2] Fuzzy membership U(d): 1 inside d1, linear decay across [d1, d2], 0 beyond d2")
    print("            d (m)   " + "".join(f"{v:>10.0f}" for v in [0, d1, 1.5 * d1, d2, 2 * d2]))
    print("            U(d)    " + "".join(
        f"{float(fuzzy_membership(v, d1, d2)):>10.3f}" for v in [0, d1, 1.5 * d1, d2, 2 * d2]))
    eps = 1e-3
    print(f"    continuity: |U(d1-eps) - U(d1+eps)| = "
          f"{abs(float(fuzzy_membership(d1 - eps, d1, d2)) - float(fuzzy_membership(d1 + eps, d1, d2))):.2e}")
    print(f"                |U(d2-eps) - U(d2+eps)| = "
          f"{abs(float(fuzzy_membership(d2 - eps, d1, d2)) - float(fuzzy_membership(d2 + eps, d1, d2))):.2e}")


def multi_scale(coords, types, attributes, d1, d2):
    """The paper's multi-scale view: how the global matrix changes with the transition zone."""
    specs = [
        AttributeSpec("severity", AttributeType.CONTINUOUS, bandwidth=1.2),
        AttributeSpec("time_of_day", AttributeType.CATEGORICAL),
    ]
    model = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=False,
                      diagnostics=False, verbose=False)
    fuzzy_model = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=False,
                            fuzzy_outer_bandwidth=d2, diagnostics=False, verbose=False)

    print(f"\n[3] Multi-scale sweep at d1 = {d1:,.0f} m "
          f"(deterministic = hard cutoff at d1, i.e. d2 -> d1)")
    print("    rows = source type, columns = target type")

    deterministic = model.single_period_global_asw_stclq(coords, types, attributes, d1)["mc_gclq"]
    print("\n    deterministic kernel (d2 = d1), rho is small so association is interpretable:")
    for name, row in zip(("type1", "type2", "type3"), deterministic):
        print(f"      {name}" + "".join(f"{v:>10.3f}" for v in row))

    for label, outer in (("d2 = 2 x d1", 2 * d1), ("d2 = 4 x d1", 4 * d1)):
        m = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=False,
                      fuzzy_outer_bandwidth=outer, diagnostics=False, verbose=False)
        mat = m.single_period_global_asw_stclq(coords, types, attributes, d1)["mc_gclq"]
        print(f"\n    fuzzy kernel ({label}), transition zone widens the neighbourhood:")
        for name, row in zip(("type1", "type2", "type3"), mat):
            print(f"      {name}" + "".join(f"{v:>10.3f}" for v in row))

    return deterministic, fuzzy_model


def degeneracy_check(coords, types, attributes, d1):
    """Shrinking the transition zone must recover the deterministic kernel exactly."""
    specs = [
        AttributeSpec("severity", AttributeType.CONTINUOUS, bandwidth=1.2),
        AttributeSpec("time_of_day", AttributeType.CATEGORICAL),
    ]
    hard = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=False,
                     spatial_cutoff_factor=1.0, diagnostics=False, verbose=False)
    collapsed = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=False,
                          fuzzy_outer_bandwidth=d1, diagnostics=False, verbose=False)

    a = hard.single_period_global_asw_stclq(coords, types, attributes, d1)["mc_gclq"]
    b = collapsed.single_period_global_asw_stclq(coords, types, attributes, d1)["mc_gclq"]
    print("\n[4] Degeneracy: with d2 = d1 the membership has no transition zone, so FGWCLQ")
    print("    must equal the plain kernel truncated at d1.")
    print(f"    max |fuzzy(d2 = d1) - deterministic(d2 = d1)| = {np.max(np.abs(a - b)):.3e}")


def normalisation_identity(coords, types, attributes, d1, d2):
    """The fuzzy engine keeps the identity that the deterministic engine preserves."""
    specs = [
        AttributeSpec("severity", AttributeType.CONTINUOUS, bandwidth=1.2),
        AttributeSpec("time_of_day", AttributeType.CATEGORICAL),
    ]
    model = ASW_STCLQ(attribute_specs=specs, use_attribute_weights=False,
                      fuzzy_outer_bandwidth=d2, diagnostics=False, verbose=False)
    mat = model.single_period_global_asw_stclq(coords, types, attributes, d1)["mc_gclq"]
    K = int(types.max())
    counts = np.array([np.sum(types == (b + 1)) for b in range(K)], dtype=float)
    p_share = (counts[None, :] - np.eye(K)) / (len(types) - 1)
    print("\n[5] Normalisation identity sum_b CLQ_ab * p_{b|a} (fuzzy weights, should all be 1):")
    print("    " + np.array2string((mat * p_share).sum(axis=1), precision=10))


def main():
    coords, types, attributes = make_data()

    print("=" * 78)
    print("FGWCLQ: fuzzy geographically weighted co-location quotient")
    print("=" * 78)

    d1, d2 = rule_of_thumb(coords)
    show_membership(d1, d2)
    multi_scale(coords, types, attributes, d1, d2)
    degeneracy_check(coords, types, attributes, d1)
    normalisation_identity(coords, types, attributes, d1, d2)

    print("\n" + "=" * 78)
    print("Notes")
    print("=" * 78)
    print("  * d1 is the core bandwidth and is passed to the analysis call as 'bandwidth';")
    print("    only the outer bandwidth d2 is a constructor argument (fuzzy_outer_bandwidth).")
    print("  * Weights vanish beyond d2, so d2 (not spatial_cutoff_factor x bandwidth) sets the")
    print("    truncation radius; the fuzzy kernel is therefore cheaper for the same d1.")
    print("  * With fuzzy_outer_bandwidth=None the engine is bit-for-bit the non-fuzzy one.")
    print("  * FGWCLQ uses the Gaussian kernel; the membership multiplies whatever spatial")
    print("    kernel is selected, so 'box' and 'inverse_distance' give the other variants of")
    print("    the original method (its densityType 1 and 3).")


if __name__ == "__main__":
    main()
