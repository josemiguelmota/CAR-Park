"""Protocol value: the maximum of the q4 robust score (spec q4, D-020, D-031).

Method. The raw (unnormalised) robust score of every step is computed by the real detector,
:func:`carpark.quality.detectors.q4_robust_scores` -- the same code ``q4_anomaly`` divides by the
maximum, so there is a single q4 implementation (D-031 5) and no circularity (the maximum is
estimated on the raw score, not on the capped one). That score compares each contiguous in-range
jump with the median and 1.4826 * MAD of the same-time-of-day jumps on previous days; steps with no
defined score (holes, out-of-range steps, no contiguous predecessor, short history) contribute
nothing. The protocol value is the p99 of the finite scores pooled over the main-analysis sections
(D-026); one number for the whole system.
"""

from __future__ import annotations

import math
from typing import Any

from carpark.data.grid import GridStep
from carpark.quality.detectors import Q4_MIN_HISTORY_DAYS_PROVISIONAL, q4_robust_scores

__all__ = ["compute_group", "pooled_scores"]


def pooled_scores(
    steps_by_guid: dict[str, list[GridStep]],
    *,
    min_history: int = Q4_MIN_HISTORY_DAYS_PROVISIONAL,
    include_guids: set[str] | None = None,
) -> tuple[list[float], int, int]:
    """Pool the detector's raw q4 robust scores; return (finite scores, n_infinite, n_undefined).

    B-1: when ``include_guids`` is provided, only those GUIDs contribute; series excluded from the
    main analysis (``verified_source_failure=True``, D-026) must be absent from the set. Scores are
    ``math.inf`` when a history has zero spread and the jump deviates from it; they are counted
    apart and left out of the p99 (as the zero-MAD case was before D-031).
    """
    finite: list[float] = []
    n_inf = 0
    n_undefined = 0
    for guid in sorted(steps_by_guid):
        if include_guids is not None and guid not in include_guids:
            continue
        for score in q4_robust_scores(steps_by_guid[guid], min_history=min_history):
            if score is None:
                n_undefined += 1
            elif math.isinf(score):
                n_inf += 1
            else:
                finite.append(score)
    return finite, n_inf, n_undefined


def _p99(values: list[float]) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    pos = 0.99 * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def compute_group(
    steps_by_guid: dict[str, list[GridStep]],
    *,
    provisional: bool = True,
    include_guids: set[str] | None = None,
    min_history: int = Q4_MIN_HISTORY_DAYS_PROVISIONAL,
) -> dict[str, Any]:
    scores, n_inf, n_undefined = pooled_scores(
        steps_by_guid, min_history=min_history, include_guids=include_guids
    )
    value = _p99(scores)
    return {
        "value": value,
        "justification": (
            "q4 maximum = p99 of the detector's raw robust score |jump - median| / (1.4826 * MAD) "
            "(carpark.quality.detectors.q4_robust_scores, the same code q4_anomaly normalises; "
            "D-031). Jumps are contiguous and in range; the history is the same-time-of-day "
            f"jumps on previous days (min_history = {min_history}, PROVISIONAL, D-020). Pooled "
            "over the sections not marked verified_source_failure=True (D-026); infinite scores "
            "(zero-spread history) are counted and left out."
        ),
        "components": {
            "n_scores": len(scores),
            "n_infinite_scores": n_inf,
            "n_undefined_steps": n_undefined,
            "min_history": min_history,
        },
        "data_range": None,
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }
