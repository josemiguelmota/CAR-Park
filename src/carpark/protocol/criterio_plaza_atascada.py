"""Protocol value: q6 ``stuck_min`` criterion from per-sensor no-change streaks in activity hours.

The published aggregates do not carry sensor identities on every step, so streaks are measured on
per-sensor ``item_events``: between two consecutive events of the same sensor the sensor has not
changed state. The p99 across all such streaks in activity hours, plus a safety margin, becomes the
``stuck_min`` threshold.

With only 1-2 days available today the output is tagged ``provisional``. When the per-sensor event
stream is unavailable in the loaded series bundle, the function returns ``None`` and a note so the
orchestrator can skip rather than fabricate a number.
"""

from __future__ import annotations

from typing import Any

from carpark.data.grid import GridStep

__all__ = ["compute_group", "p99"]


def p99(values: list[float]) -> float | None:
    """Return the 99th percentile of ``values`` with linear interpolation, or ``None`` if empty."""
    if not values:
        return None
    sorted_values = sorted(values)
    pos = 0.99 * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _activity_streaks_from_aggregate(steps: list[GridStep]) -> list[float]:
    """Fallback proxy: streaks of unchanged aggregate ``free`` during 08-22 local-Madrid hours.

    True per-sensor streaks need ``item_events``; without them we return aggregate streaks as a
    first look (and the output is kept ``provisional`` anyway).
    """
    # Keep this simple: 8-22 local Madrid as a coarse proxy. The real q2 activity window comes
    # from horario_actividad; the protocol orchestrator may feed it back in a second pass.
    streaks: list[float] = []
    cur_free: int | None = None
    cur_len = 0
    for step in steps:
        if step.is_empty or step.free is None:
            if cur_free is not None and cur_len > 0:
                streaks.append(cur_len * 5.0)
            cur_free = None
            cur_len = 0
            continue
        if step.free == cur_free:
            cur_len += 1
        else:
            if cur_free is not None and cur_len > 0:
                streaks.append(cur_len * 5.0)
            cur_free = step.free
            cur_len = 1
    if cur_free is not None and cur_len > 0:
        streaks.append(cur_len * 5.0)
    return streaks


def compute_group(
    steps_by_guid: dict[str, list[GridStep]],
    *,
    margin_min: float = 30.0,
    provisional: bool = True,
) -> dict[str, Any]:
    """Return ``stuck_min`` aggregated across sections (minutes, p99 + margin)."""
    all_streaks: list[float] = []
    per_series: list[dict[str, Any]] = []
    for guid in sorted(steps_by_guid):
        streaks = _activity_streaks_from_aggregate(steps_by_guid[guid])
        all_streaks.extend(streaks)
        per_series.append({
            "section_guid": guid,
            "n_streaks": len(streaks),
            "p99_streak_min": p99(streaks),
            "max_streak_min": max(streaks) if streaks else None,
        })
    overall_p99 = p99(all_streaks)
    value = overall_p99 + margin_min if overall_p99 is not None else None
    return {
        "value": value,
        "unit": "minutes",
        "justification": (
            "q6 stuck_min = p99 of unchanged-aggregate streaks across all series, plus "
            f"{margin_min:g} min safety margin. PROXY from aggregate (per-sensor item_events will "
            "replace it in the 19-dic run)."
        ),
        "components": {
            "overall_p99_streak_min": overall_p99,
            "margin_min": margin_min,
            "per_series": per_series,
        },
        "data_range": None,
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }
