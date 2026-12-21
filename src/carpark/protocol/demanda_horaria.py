"""Protocol table: high/low demand hours per series, for the H5 demand regime (D-052 B7).

Rule (D-052 B7, with the coordinator's precision of "the median of the series"). For each
main-analysis series (``validez_series.main_analysis_guids``, D-026) and each local Madrid hour
0-23 (hour of the step start ``s``), the mean occupancy over the development steps is computed,
with occupancy ``1 - F/K`` using the K in force at that step. Only filled steps with F in [0, K]
count (out-of-range steps excluded, D-027 b, D-043). The series threshold is the median of its 24
hourly means; an hour is of high demand when its mean is strictly above the threshold, otherwise
low (a tie with the median is low). All of it is exact rational arithmetic on the integers
``K - F`` and ``K`` (:class:`fractions.Fraction`, D-053), so a tie is never decided by a float
rounding; the JSON reports the means and threshold as floats and the threshold also as ``"p/q"``.
The steps are the grid as seen at the emission instant (D-050),
cut at the bundle's data cut. The table is frozen at registration.

An hour with no valid step is an error in a non-provisional run; in a provisional run the hour has
mean ``None``, is left out of the median and is listed in ``series_with_empty_hours``.
"""

from __future__ import annotations

import statistics
from fractions import Fraction
from typing import Any
from zoneinfo import ZoneInfo

from carpark.data.grid import GridStep

__all__ = ["compute_group", "hourly_occupancy"]

_MADRID = ZoneInfo("Europe/Madrid")
_HOURS = 24


def _occupancy(step: GridStep) -> Fraction | None:
    """``(K - F) / K`` with the K in force, exact; ``None`` for a hole or an out-of-range step."""
    if step.is_empty or step.out_of_range or step.free is None or step.total is None:
        return None
    if step.total <= 0 or not 0 <= step.free <= step.total:
        return None
    return Fraction(step.total - step.free, step.total)


def hourly_occupancy(steps: list[GridStep]) -> tuple[list[Fraction | None], list[int]]:
    """Exact mean occupancy and number of valid steps per local Madrid hour 0-23 (D-052 B7)."""
    sums = [Fraction(0)] * _HOURS
    counts = [0] * _HOURS
    for step in steps:
        occ = _occupancy(step)
        if occ is None:
            continue
        hour = step.grid_utc.astimezone(_MADRID).hour
        sums[hour] += occ
        counts[hour] += 1
    means: list[Fraction | None] = [
        sums[h] / counts[h] if counts[h] else None for h in range(_HOURS)
    ]
    return means, counts


def compute_group(
    steps_by_guid: dict[str, list[GridStep]],
    *,
    include_guids: set[str],
    provisional: bool = True,
) -> dict[str, Any]:
    """Per-series hourly demand table (D-052 B7); only ``include_guids`` contribute."""
    value: dict[str, dict[str, Any]] = {}
    empty_hours: dict[str, list[int]] = {}
    for guid in sorted(steps_by_guid):
        if guid not in include_guids:
            continue
        means, counts = hourly_occupancy(steps_by_guid[guid])
        missing = [h for h in range(_HOURS) if means[h] is None]
        if missing:
            if not provisional:
                raise ValueError(
                    f"series {guid}: local hours {missing} have no valid steps (D-052 B7)"
                )
            empty_hours[guid] = missing
        present = [m for m in means if m is not None]
        threshold = statistics.median(present) if present else None
        high = (
            []
            if threshold is None
            else [h for h in range(_HOURS) if (m := means[h]) is not None and m > threshold]
        )
        value[guid] = {
            "mean_occupancy_by_hour": [None if m is None else float(m) for m in means],
            "n_steps_by_hour": counts,
            "threshold": None if threshold is None else float(threshold),
            "threshold_fraction": None if threshold is None else str(threshold),
            "high_demand_hours": high,
        }
    return {
        "value": value,
        "justification": (
            "D-052 B7 high/low demand regime (H5). Per main-analysis series (D-026) and local "
            "Madrid hour of the step start (0-23): mean occupancy 1 - F/K with the K in force at "
            "each step, over filled steps with F in [0, K] (out-of-range excluded, D-027 b, "
            "D-043), on the grid as seen at emission (D-050), development data up to the data "
            "cut. Threshold of the series = the median of its 24 hourly means. An hour is of high "
            "demand when its mean is strictly above the threshold; otherwise low (a tie is low). "
            "An hour with no valid step is an error in a non-provisional run. Means, median and "
            "comparison use exact rational arithmetic (D-053) on the integers K - F and K; "
            "threshold_fraction is the exact threshold as p/q."
        ),
        "series_with_empty_hours": empty_hours,
        "data_range": None,
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }
