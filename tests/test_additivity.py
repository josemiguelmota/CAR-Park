"""D-038 2-3: additivity of the degradation, in s (pairs) and in D (detectors).

* I = v_pair - (v_a + v_b) (D-037 1) and I_D = v_measured - sum_j v_j(q_j of the perturbed input);
* per model, the interaction exceeds the threshold when |I| > max(0.25 (|v_a| + |v_b|), floor),
  floor = (Delta_NI / 2) x the model's mean clean loss on the same type and origins (D-038 3,
  units corrected by review 2026-12-19 M-3: Delta_NI is relative, I is absolute), and it counts
  when the 95 % CI also excludes 0;
* a pair x type (or a single/pair input in D) is large when that happens in at least half of the
  models (D-037 1); ONE large pair x type is enough for the 'maximum' variant (D-038 3).
"""

from __future__ import annotations

import math

import pytest

from carpark.degrade import additivity as ad


def _mi(
    i: float, lo: float, hi: float, *terms: float, clean: float = 0.1
) -> ad.ModelInteraction:
    return ad.ModelInteraction(
        interaction=i, ci_low=lo, ci_high=hi, additive_terms=terms, mean_clean_loss=clean
    )


def test_pair_interaction_and_additivity_in_d() -> None:
    assert ad.pair_interaction(0.5, 0.2, 0.1) == pytest.approx(0.2)
    assert ad.additivity_in_d(0.3, [0.1, 0.25, 0.0, 0.0]) == pytest.approx(-0.05)
    assert ad.additivity_in_d(0.3, []) == 0.3


def test_threshold_uses_the_sum_of_absolute_values() -> None:
    # v_a + v_b = 0 would make a relative threshold on (v_a + v_b) meaningless.
    assert ad.threshold(( 0.4, -0.4), floor=0.0) == pytest.approx(0.2)
    assert ad.exceeds_threshold(0.21, (0.4, -0.4), floor=0.0)
    assert not ad.exceeds_threshold(0.19, (0.4, -0.4), floor=0.0)


def test_negative_sum_of_singles_still_has_a_positive_threshold() -> None:
    # v_a + v_b <= 0 (both singles help the model): the threshold stays 0.25 (|v_a| + |v_b|).
    assert ad.threshold((-0.2, -0.2), floor=0.0) == pytest.approx(0.1)
    assert ad.exceeds_threshold(-0.11, (-0.2, -0.2), floor=0.0)
    assert not ad.exceeds_threshold(-0.09, (-0.2, -0.2), floor=0.0)


def test_floor_prevents_tiny_interactions_with_near_zero_profiles() -> None:
    terms = (1e-6, 2e-6)
    assert ad.exceeds_threshold(1e-5, terms, floor=0.0)  # relative alone: "large"
    assert not ad.exceeds_threshold(1e-5, terms, floor=0.01)  # the absolute floor wins
    assert ad.exceeds_threshold(0.011, terms, floor=0.01)


def test_equality_is_not_large() -> None:
    assert not ad.exceeds_threshold(0.1, (0.2, 0.2), floor=0.0)  # |I| == 0.25 * 0.4
    assert not ad.exceeds_threshold(0.01, (0.0, 0.0), floor=0.01)


def test_invalid_floor_or_non_finite_values_are_refused() -> None:
    with pytest.raises(ValueError, match="floor"):
        ad.threshold((0.1,), floor=-0.1)
    with pytest.raises(ValueError, match="finite"):
        ad.exceeds_threshold(math.nan, (0.1, 0.1), floor=0.0)
    with pytest.raises(ValueError, match="finite"):
        ad.threshold((math.inf, 0.1), floor=0.0)


def test_model_counts_only_when_the_ci_excludes_zero() -> None:
    assert ad.model_counts(_mi(0.3, 0.1, 0.5, 0.2, 0.2), delta_ni=0.0)
    assert ad.model_counts(_mi(-0.3, -0.5, -0.1, 0.2, 0.2), delta_ni=0.0)
    assert not ad.model_counts(_mi(0.3, -0.1, 0.5, 0.2, 0.2), delta_ni=0.0)  # CI crosses 0
    assert not ad.model_counts(_mi(0.3, 0.0, 0.5, 0.2, 0.2), delta_ni=0.0)  # CI touches 0
    assert not ad.model_counts(_mi(0.05, 0.01, 0.09, 0.2, 0.2), delta_ni=0.0)  # below threshold


def test_large_needs_at_least_half_of_the_models() -> None:
    big = _mi(0.3, 0.1, 0.5, 0.2, 0.2)
    small = _mi(0.01, -0.1, 0.1, 0.2, 0.2)
    assert ad.is_large_interaction([big, small], delta_ni=0.0)  # 1 of 2 = half
    assert not ad.is_large_interaction([big, small, small], delta_ni=0.0)  # 1 of 3
    assert ad.is_large_interaction([big, big, small], delta_ni=0.0)
    assert not ad.is_large_interaction([], delta_ni=0.0)


def test_one_large_pair_by_type_is_enough_for_the_maximum_variant() -> None:
    big = _mi(0.3, 0.1, 0.5, 0.2, 0.2)
    small = _mi(0.01, -0.1, 0.1, 0.2, 0.2)
    results = {
        ("q1_consecutive", "q2", "pmr"): [small, small],
        ("q2", "q3", "street"): [big, small],  # the only large one
        ("q3", "q4", "underground"): [small],
    }
    decision = ad.maximum_variant_decision(results, delta_ni=0.0)
    assert decision["enters_ablation"] is True
    assert decision["large"] == [["q2", "q3", "street"]]
    assert decision["n_checks"] == 3
    no = ad.maximum_variant_decision({("q2", "q3", "street"): [small]}, delta_ni=0.0)
    assert no["enters_ablation"] is False and no["large"] == []


def test_declaration() -> None:
    d = ad.additivity_declaration()
    assert d["large_relative_threshold"] == 0.25
    assert d["min_fraction_of_models"] == 0.5
    assert "|v_a| + |v_b|" in d["large_rule"]
    assert "Delta_NI / 2" in d["absolute_floor"]
    assert "any pair" in d["trigger"] and "18" in d["trigger"]
    assert "I_D = v_measured - sum_j v_j(q_j" in d["additivity_in_d"]["definition"]
    assert d["ref"].startswith("D-038 2-3")


# ---------------------------------------------------------------------------- review M-3
def test_absolute_floor_converts_the_relative_margin_into_loss_units() -> None:
    # Delta_NI = 2 % relative; mean clean MAE/K = 0.10 -> floor 0.001 (not 0.01 of capacity).
    assert ad.absolute_floor(0.02, 0.10) == pytest.approx(0.001)
    assert ad.absolute_floor(0.0, 0.10) == 0.0
    assert ad.absolute_floor(0.02, 0.0) == 0.0
    for bad in ((-0.01, 0.1), (1.0, 0.1), (math.nan, 0.1), (0.02, -0.1), (0.02, math.inf)):
        with pytest.raises(ValueError):
            ad.absolute_floor(*bad)


def test_the_floor_is_per_model_with_its_own_clean_loss() -> None:
    # |I| = 0.004 with tiny profiles (relative part 0.0005): the floor decides.
    low_loss = _mi(0.004, 0.002, 0.006, 0.001, 0.001, clean=0.1)  # floor 0.001 -> counts
    high_loss = _mi(0.004, 0.002, 0.006, 0.001, 0.001, clean=0.5)  # floor 0.005 -> not
    assert ad.model_counts(low_loss, delta_ni=0.02)
    assert not ad.model_counts(high_loss, delta_ni=0.02)
    # The old reading (floor = Delta_NI / 2 = 0.01 as an absolute MAE/K) would hide both.
    assert not ad.exceeds_threshold(0.004, (0.001, 0.001), floor=0.01)


def test_invalid_clean_loss_is_refused_at_model_level() -> None:
    with pytest.raises(ValueError):
        ad.model_counts(_mi(0.3, 0.1, 0.5, 0.2, 0.2, clean=math.nan), delta_ni=0.02)


def test_declaration_states_the_floor_units() -> None:
    d = ad.additivity_declaration()
    assert "mean clean loss" in d["absolute_floor"]
    assert "M-3" in d["absolute_floor"]


# ---------------------------------------------------------------------------- review m-5
def test_declaration_states_that_the_floor_is_aggregated_as_i_and_v() -> None:
    """The mean clean loss of the floor uses the same type, origins, HORIZONS and aggregation as
    I and v (spec: "si hay datos suficientes, también por horizonte")."""
    d = ad.additivity_declaration()
    assert "horizon" in d["absolute_floor"]
    agg = d["floor_aggregation"]
    assert "same car-park type, origins and horizons" in agg
    assert "per horizon" in agg and "pooled" in agg
    assert "horizon" in (ad.__doc__ or "")
