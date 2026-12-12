"""Protocol value: the maximum of the q4 robust score (spec q4, D-020).

Method. For every section, compute per-step ``y = F/K`` jumps and pool them globally. The robust
score of a jump is ``|jump - median| / (1.4826 * MAD)``. The protocol value is the p99 of those
scores, used in the detector as the cap. One number for the whole system (q4 normalisation is
cross-series by design, spec §q4).
"""

from __future__ import annotations

import statistics
from typing import Any

from carpark.data.grid import GridStep

__all__ = ["compute_group", "pooled_jumps", "robust_scores"]


def pooled_jumps(steps_by_guid: dict[str, list[GridStep]]) -> list[float]:
    """Pool the per-step jumps of ``y`` across every series (no same-time-of-day grouping here)."""
    jumps: list[float] = []
    for steps in steps_by_guid.values():
        prev: GridStep | None = None
        for step in steps:
            if step.is_empty or step.y is None:
                prev = None
                continue
            if prev is not None and not prev.is_empty and prev.y is not None:
                jumps.append(step.y - prev.y)
            prev = step
    return jumps


def robust_scores(jumps: list[float]) -> list[float]:
    """Return ``|jump - median| / (1.4826 * MAD)`` for each jump; empty if MAD is zero."""
    if not jumps:
        return []
    median = statistics.median(jumps)
    mad = statistics.median([abs(j - median) for j in jumps])
    scale = 1.4826 * mad
    if scale < 1e-12:
        return []
    return [abs(j - median) / scale for j in jumps]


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
) -> dict[str, Any]:
    jumps = pooled_jumps(steps_by_guid)
    scores = robust_scores(jumps)
    value = _p99(scores)
    return {
        "value": value,
        "justification": (
            "q4 maximum robust score = p99 of |jump - median| / (1.4826 * MAD) over all pooled "
            "per-step jumps on y = F/K. Pooled across sections; the same-time-of-day robust "
            "comparison still happens inside the detector."
        ),
        "components": {
            "n_jumps": len(jumps),
            "n_scores": len(scores),
        },
        "data_range": None,
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }
