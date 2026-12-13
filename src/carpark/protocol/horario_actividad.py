"""Protocol value: per-series activity window (q2) from the daily |dF|/K profile.

Method. For every grid step with an admissible observation, the normalised jump is
``|F_t - F_{t-1}| / K_t`` (out_of_range steps, F<0 or F>K, are not admissible: D-027 b).
Grouped by local Madrid hour, we take the mean across days. The activity window
``[open_local, close_local)`` is the smallest half-open hour interval that covers every hour
whose mean exceeds ``threshold`` (default 0.002 = 0.2% of capacity per 5 minutes). When no hour
crosses the threshold the result is ``null`` and a note is emitted (series without detectable
activity, e.g. a frozen counter).

A window of 24 h (``[0, 24)``) is not a valid activity window (D-035 2a): the output flags it per
series (``window_24h``) and lists such series in ``series_with_window_24h`` so the protocol run
warns; the method itself is pending the author's decision and is not changed here.

Deliberately simple: with 1-2 days the protocol will rerun on 2026-12-19 and lock values with two
weeks of data; today's run is tagged ``provisional``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from carpark.data.grid import GRID_STEP, GridStep

__all__ = ["ActivityWindow", "compute_activity_window", "compute_group"]

_MADRID = ZoneInfo("Europe/Madrid")
DEFAULT_THRESHOLD = 0.002  # fraction of K per 5-minute step


@dataclass(frozen=True)
class ActivityWindow:
    """Open/close local hours (``[open_local, close_local)``) or ``None`` if not detectable."""

    open_local: int | None
    close_local: int | None
    note: str | None = None


def _hourly_mean_profile(steps: list[GridStep]) -> dict[int, float]:
    """Mean |dF|/K per local Madrid hour, counting only strictly contiguous grid pairs (M-1).

    A jump is counted only when the current step and the previous admissible step are separated
    by exactly ``GRID_STEP``: a hole in the grid (no observation) does NOT contribute a spurious
    jump equal to the F-change across the gap (e.g. an overnight gap would otherwise look like a
    morning jump).

    m-2 (D-027 b): an ``out_of_range`` step (F<0 or F>K) is not admissible either; it breaks the
    chain so the artefact contributes no jump in either role.
    """
    totals: dict[int, float] = {}
    counts: dict[int, int] = {}
    prev: GridStep | None = None
    for step in steps:
        if (
            step.is_empty
            or step.free is None
            or step.total is None
            or step.total <= 0
            or step.out_of_range
        ):
            prev = None  # M-1: break the chain on any non-admissible step, including empties.
            continue
        if (
            prev is not None
            and prev.free is not None
            and (step.grid_utc - prev.grid_utc) == GRID_STEP
        ):
            jump = abs(step.free - prev.free) / step.total
            hour = step.grid_utc.astimezone(_MADRID).hour
            totals[hour] = totals.get(hour, 0.0) + jump
            counts[hour] = counts.get(hour, 0) + 1
        prev = step
    return {h: totals[h] / counts[h] for h in totals if counts[h] > 0}


def compute_activity_window(
    steps: list[GridStep], *, threshold: float = DEFAULT_THRESHOLD
) -> ActivityWindow:
    """Return the smallest hour-aligned window covering hours whose mean |dF|/K > threshold."""
    profile = _hourly_mean_profile(steps)
    if not profile:
        return ActivityWindow(None, None, note="no admissible observations to profile")
    active_hours = sorted(h for h, v in profile.items() if v > threshold)
    if not active_hours:
        return ActivityWindow(None, None, note="no hour above threshold (flat series)")
    open_local = active_hours[0]
    close_local = active_hours[-1] + 1  # half-open window
    return ActivityWindow(open_local=open_local, close_local=close_local)


def compute_group(
    steps_by_guid: dict[str, list[GridStep]],
    metadata_names: dict[str, str | None] | None = None,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    data_range: tuple[date, date] | None = None,
    provisional: bool = True,
) -> dict[str, Any]:
    """Build the protocol JSON for the activity-window group."""
    per_series: list[dict[str, Any]] = []
    for guid in sorted(steps_by_guid):
        window = compute_activity_window(steps_by_guid[guid], threshold=threshold)
        n_valid = sum(1 for s in steps_by_guid[guid] if not s.is_empty)
        span = _series_span(steps_by_guid[guid])
        per_series.append({
            "section_guid": guid,
            "name": (metadata_names or {}).get(guid),
            "open_local": window.open_local,
            "close_local": window.close_local,
            # D-035 2a: a 0-24 window is not valid; flagged, not corrected.
            "window_24h": window.open_local == 0 and window.close_local == 24,
            "note": window.note,
            "n_valid_observations": n_valid,
            "span_hours": span,
        })
    return {
        "value": per_series,
        "series_with_window_24h": [r["section_guid"] for r in per_series if r["window_24h"]],
        "justification": (
            "Per-series activity window = smallest hour-aligned interval covering the local-Madrid "
            f"hours whose mean |dF|/K across days exceeds {threshold} (out_of_range steps skipped, "
            "D-027 b). Flat or empty series yield "
            "null + a note; they must be examined before fixing q2. A 0-24 window is not valid "
            "(D-035 2a) and is flagged window_24h."
        ),
        "data_range": {
            "from": data_range[0].isoformat() if data_range else None,
            "to": data_range[1].isoformat() if data_range else None,
            "threshold": threshold,
        },
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }


def _series_span(steps: list[GridStep]) -> float | None:
    filled = [s for s in steps if not s.is_empty]
    if len(filled) < 2:
        return None
    span: timedelta = filled[-1].grid_utc - filled[0].grid_utc + GRID_STEP
    return round(span.total_seconds() / 3600.0, 3)
