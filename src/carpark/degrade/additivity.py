"""Additivity of the degradation term D and the 'large interaction' rule (spec §5 "Aditividad";
D-037 1, D-038 2-3).

Two diagnostics, both from the same paired loss differences of the degradation benchmark:

* in s (D-037 1): I = v_pair - (v_a + v_b) for each of the 6 combined faults;
* in D (D-038 2): I_D = v_measured - sum_j v_j(q_j(X_perturbed)), for every single or combined
  perturbed input, because one fault fires several detectors (a hole fires q1 and q3).

Per model, an interaction exceeds the threshold when ``|I| > max(0.25 * sum |terms|, floor)``
(terms = v_a, v_b in s; the v_j(q_j) in D); ``floor`` is the absolute floor of D-038 3 in loss
units: (Delta_NI / 2) x the model's mean clean loss on the same car-park type, origins and
horizons, with the same aggregation as I and v (:func:`absolute_floor`; review 2026-12-19 M-3:
Delta_NI is a relative difference of cumulative loss, I is an absolute difference of MAE
normalised by K; m-5: when I and v are per horizon, the floor is per horizon too; when pooled over
the horizons, the mean clean loss is pooled over the same horizons with the same weights). It
counts when its 95 % CI also excludes 0. A pair x type is large when it counts in at least half
of the models (D-037 1). One large pair x type (or input in D) is enough for the 'maximum'
variant of D to enter the ablation (D-038 3).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "INTERACTION_LARGE_RELATIVE",
    "INTERACTION_MIN_FRACTION_OF_MODELS",
    "ModelInteraction",
    "absolute_floor",
    "additivity_declaration",
    "additivity_in_d",
    "exceeds_threshold",
    "is_large_interaction",
    "maximum_variant_decision",
    "model_counts",
    "pair_interaction",
    "threshold",
]

INTERACTION_LARGE_RELATIVE = 0.25  # D-037 1
INTERACTION_MIN_FRACTION_OF_MODELS = 0.5  # D-037 1


@dataclass(frozen=True)
class ModelInteraction:
    """One model's interaction estimate, its 95 % CI, the additive terms it is compared with and
    the model's mean clean loss l_m(X, Y) on the same car-park type, origins and horizons, with
    the same aggregation as the interaction (MAE / K; review m-5)."""

    interaction: float
    ci_low: float
    ci_high: float
    additive_terms: tuple[float, ...]
    mean_clean_loss: float


def _finite(values: Iterable[float]) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("interaction inputs must be finite")


def absolute_floor(delta_ni: float, mean_clean_loss: float) -> float:
    """(Delta_NI / 2) x mean clean loss: the relative margin in the units of I (review M-3)."""
    if not math.isfinite(delta_ni) or not 0.0 <= delta_ni < 1.0:
        raise ValueError(f"delta_ni must be a relative margin in [0, 1), got {delta_ni}")
    if not math.isfinite(mean_clean_loss) or mean_clean_loss < 0.0:
        raise ValueError(f"mean_clean_loss must be finite and >= 0, got {mean_clean_loss}")
    return 0.5 * delta_ni * mean_clean_loss


def pair_interaction(v_pair: float, v_a: float, v_b: float) -> float:
    """I = v_pair - (v_a + v_b) (D-037 1)."""
    return v_pair - (v_a + v_b)


def additivity_in_d(v_measured: float, v_terms: Sequence[float]) -> float:
    """I_D = v_measured - sum_j v_j(q_j of the perturbed input) (D-038 2)."""
    return v_measured - math.fsum(v_terms)


def threshold(additive_terms: Sequence[float], *, floor: float) -> float:
    """``max(0.25 * sum |terms|, floor)`` (D-038 3)."""
    _finite(additive_terms)
    if not math.isfinite(floor) or floor < 0.0:
        raise ValueError(f"floor must be finite and >= 0, got {floor}")
    relative = INTERACTION_LARGE_RELATIVE * math.fsum(abs(v) for v in additive_terms)
    return max(relative, floor)


def exceeds_threshold(interaction: float, additive_terms: Sequence[float], *, floor: float) -> bool:
    """``|I| > threshold`` (strict)."""
    _finite((interaction,))
    return abs(interaction) > threshold(additive_terms, floor=floor)


def model_counts(m: ModelInteraction, *, delta_ni: float) -> bool:
    """The model counts when |I| exceeds the threshold (floor from its own clean loss) AND its
    95 % CI excludes 0 (strictly)."""
    _finite((m.ci_low, m.ci_high))
    floor = absolute_floor(delta_ni, m.mean_clean_loss)
    ci_excludes_zero = m.ci_low > 0.0 or m.ci_high < 0.0
    return ci_excludes_zero and exceeds_threshold(m.interaction, m.additive_terms, floor=floor)


def is_large_interaction(per_model: Sequence[ModelInteraction], *, delta_ni: float) -> bool:
    """Large when it counts in at least half of the models (D-037 1); empty -> not large."""
    if not per_model:
        return False
    n = sum(1 for m in per_model if model_counts(m, delta_ni=delta_ni))
    return n >= INTERACTION_MIN_FRACTION_OF_MODELS * len(per_model)


def maximum_variant_decision(
    results: Mapping[tuple[str, ...], Sequence[ModelInteraction]], *, delta_ni: float
) -> dict[str, Any]:
    """Whether the 'maximum' variant of D enters the ablation: any large check (D-038 3)."""
    large = [
        list(key) for key in sorted(results)
        if is_large_interaction(results[key], delta_ni=delta_ni)
    ]
    return {"enters_ablation": bool(large), "large": large, "n_checks": len(results)}


def additivity_declaration() -> dict[str, Any]:
    """Registrable declaration of the additivity checks (protocol output)."""
    return {
        "large_relative_threshold": INTERACTION_LARGE_RELATIVE,
        "min_fraction_of_models": INTERACTION_MIN_FRACTION_OF_MODELS,
        "large_rule": (
            "per model: |I| > max(0.25 (|v_a| + |v_b|), floor) AND the 95 % CI of I excludes 0; "
            "a pair x car-park type is large when this holds in at least 50 % of the models"
        ),
        "absolute_floor": (
            "(Delta_NI / 2) x the model's mean clean loss l_m(X, Y) (MAE / K) on the same "
            "car-park type, origins and horizons as I (D-038 3; units corrected by review "
            "2026-12-19 M-3: Delta_NI is a relative difference of cumulative loss, I is absolute)"
        ),
        "floor_aggregation": (
            "the mean clean loss of the floor is computed on the same car-park type, origins and "
            "horizons, and with the same aggregation, as I and v: per horizon when I and v are "
            "estimated per horizon (spec §5: 'also by horizon if there are enough data'), pooled "
            "over the same horizons with the same weights when they are pooled (review "
            "2026-12-19 m-5)"
        ),
        "trigger": (
            "any pair x car-park type large (6 pairs x 3 types = 18 checks, no multiplicity "
            "correction: they only decide whether an ablation variant is run) -> the 'maximum' "
            "variant of D (max instead of sum over the faults) enters the ablation; registered "
            "here, not chosen a posteriori (spec §5)"
        ),
        "additivity_in_d": {
            "definition": (
                "I_D = v_measured - sum_j v_j(q_j of the perturbed input), the detectors run on "
                "every single and combined perturbed input (one fault fires several detectors: a "
                "hole fires q1 and q3)"
            ),
            "large_rule": (
                "the same rule with the terms v_j(q_j): |I_D| > max(0.25 sum_j |v_j(q_j)|, floor) "
                "AND the CI excludes 0, in at least 50 % of the models"
            ),
            "trigger": "a large I_D in any single or combined input also triggers the variant",
            "cost": "none: the same forecasts as the benchmark, plus the detectors",
        },
        "ref": "D-038 2-3; D-037 1; spec §5 additivity",
    }
