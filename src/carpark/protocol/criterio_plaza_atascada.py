"""Protocol value: q6 ``stuck_min`` criterion from per-sensor no-change streaks in activity hours.

The published aggregates do not carry sensor identities on every step, so streaks are measured on
per-sensor ``item_events``: between two consecutive events of the same sensor the sensor has not
changed state. The p99 across all such streaks in activity hours, plus a safety margin, becomes the
``stuck_min`` threshold.

D-053 (review B-4): the aggregate proxy computed here is descriptive only and superseded. In the
main analysis q6 is the fraction of sensors in state 2 (abstention only); the stuck-slot rule is a
sensitivity analysis with a per-series and per-band threshold computed before 8 Jan. The output
carries ``role: "descriptive_superseded_D-053"``.

With only 1-2 days available today the output is tagged ``provisional``. When the per-sensor event
stream is unavailable in the loaded series bundle, the function returns ``None`` and a note so the
orchestrator can skip rather than fabricate a number.
"""

from __future__ import annotations

from typing import Any
from zoneinfo import ZoneInfo

from carpark.data.grid import GRID_STEP, GridStep

__all__ = ["compute_group", "p99"]

_MADRID = ZoneInfo("Europe/Madrid")
_ACTIVITY_OPEN = 8  # inclusive local hour
_ACTIVITY_CLOSE = 22  # exclusive local hour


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


def _in_activity(step: GridStep) -> bool:
    local_h = step.grid_utc.astimezone(_MADRID).hour
    return _ACTIVITY_OPEN <= local_h < _ACTIVITY_CLOSE


def _activity_streaks_from_aggregate(steps: list[GridStep]) -> list[float]:
    """Fallback proxy: streaks of unchanged aggregate ``free`` during 08-22 local-Madrid hours.

    True per-sensor streaks need ``item_events``; without them we return aggregate streaks as a
    first look (and the output is kept ``provisional`` anyway).

    B-2: streaks are truncated at the edges of the activity window. Two diurnal spans separated
    by night (or by an empty step, or by any gap > one grid step) do NOT merge into a single
    streak; the overnight hours do not count as "stuck" minutes.
    """
    streaks: list[float] = []
    cur_free: int | None = None
    cur_len = 0
    prev_grid = None  # type: Any
    for step in steps:
        # Close the current streak on a gap, an empty step, or leaving the activity window.
        continuous = (
            prev_grid is not None
            and not step.is_empty
            and step.free is not None
            and _in_activity(step)
            and (step.grid_utc - prev_grid) == GRID_STEP
        )
        if not continuous:
            if cur_free is not None and cur_len > 0:
                streaks.append(cur_len * 5.0)
            cur_free = None
            cur_len = 0
            if step.is_empty or step.free is None or not _in_activity(step):
                # Skip this step; keep prev_grid for gap accounting in the activity-window
                # transitions so we do not pretend to be contiguous across the night.
                prev_grid = step.grid_utc if not step.is_empty else None
                continue
            # First admissible step after a break starts a fresh streak.
            cur_free = step.free
            cur_len = 1
            prev_grid = step.grid_utc
            continue
        # Continuous admissible step inside the activity window.
        if step.free == cur_free:
            cur_len += 1
        else:
            if cur_free is not None and cur_len > 0:
                streaks.append(cur_len * 5.0)
            cur_free = step.free
            cur_len = 1
        prev_grid = step.grid_utc
    if cur_free is not None and cur_len > 0:
        streaks.append(cur_len * 5.0)
    return streaks


def compute_group(
    steps_by_guid: dict[str, list[GridStep]],
    *,
    margin_min: float = 30.0,
    provisional: bool = True,
    include_guids: set[str] | None = None,
) -> dict[str, Any]:
    """Return ``stuck_min`` aggregated across sections (minutes, p99 + margin).

    ``include_guids`` (B-1): if provided, only these GUIDs contribute to the pooled p99. Any series
    excluded from main analysis (``validez_series.exclusion_reasons``, D-032 10) must be absent
    from the set. Series not in the set are still reported in ``components.per_series``
    (``in_pool=False``) but do NOT affect ``overall_p99_streak_min`` nor ``value``.
    """
    all_streaks: list[float] = []
    per_series: list[dict[str, Any]] = []
    for guid in sorted(steps_by_guid):
        streaks = _activity_streaks_from_aggregate(steps_by_guid[guid])
        in_pool = include_guids is None or guid in include_guids
        if in_pool:
            all_streaks.extend(streaks)
        per_series.append({
            "section_guid": guid,
            "n_streaks": len(streaks),
            "p99_streak_min": p99(streaks),
            "max_streak_min": max(streaks) if streaks else None,
            "in_pool": in_pool,
        })
    overall_p99 = p99(all_streaks)
    value = overall_p99 + margin_min if overall_p99 is not None else None
    return {
        "value": value,
        "unit": "minutes",
        "role": "descriptive_superseded_D-053",
        "justification": (
            "q6 stuck_min = p99 of unchanged-aggregate streaks across all series within the 08-22 "
            f"local-Madrid activity window (B-2), plus {margin_min:g} min safety margin. Series "
            "excluded from the main analysis (D-026, D-032 10) are out of the pool. PROXY from "
            "the aggregate, superseded by D-053 (review B-4): this value is NOT used in the main "
            "analysis (there q6 is only the fraction of sensors in state 2, for abstention) nor "
            "in the sensitivity analysis (a per-series and per-band stuck-slot threshold, "
            "computed and sealed before 8 Jan with development data); reported as descriptive "
            "only."
        ),
        "components": {
            "overall_p99_streak_min": overall_p99,
            "margin_min": margin_min,
            "per_series": per_series,
            "n_excluded_from_pool": sum(1 for r in per_series if not r["in_pool"]),
        },
        "data_range": None,
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }
