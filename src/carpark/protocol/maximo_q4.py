"""Protocol value: the maximum of the q4 robust score (spec q4, D-020, D-031).

Method. The raw (unnormalised) robust score of every step is computed by the real detector,
:func:`carpark.quality.detectors.q4_robust_scores` -- the same code ``q4_anomaly`` divides by the
maximum, so there is a single q4 implementation (D-031 5) and no circularity (the maximum is
estimated on the raw score, not on the capped one). That score compares each contiguous in-range
jump with the median of the jumps at the same local hour on previous days, over the scale
max(1.4826 * MAD, 1/K) (D-032 2); steps with no defined score (holes, out-of-range steps, no
contiguous predecessor, fewer than ``min_history`` previous days) contribute nothing. The
protocol value is the p99 of the scores pooled over the main-analysis sections (D-026); one number
for the whole system.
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
    main analysis (``validez_series.exclusion_reasons``, D-026, D-032 10) must be absent. Since the
    1/K scale floor (D-032 2) the detector never returns ``math.inf``; ``n_infinite`` is kept as a
    guard and must be 0.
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
            "q4 maximum = p99 of the detector's raw robust score "
            "|jump - median| / max(1.4826 * MAD, 1/K) "
            "(carpark.quality.detectors.q4_robust_scores, the same code q4_anomaly normalises; "
            "D-031, D-032 2). Jumps are contiguous and in range; the history is the jumps at the "
            "same local Madrid hour on previous days (min_history = "
            f"{min_history} previous days, PROVISIONAL, D-020). Pooled over the main-analysis "
            "series (validez_series: no verified_source_failure, D-026, and no "
            "no_change_in_development, D-032 10). The 1/K floor makes every score finite "
            "(n_infinite_scores must be 0)."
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
