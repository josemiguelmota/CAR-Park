"""Protocol description: share of development steps classified as degraded, by car-park type.

D-053 (review M-2). Registered definition of the "degraded data" regime: a grid step s of a
main-analysis series (D-026) is degraded when at least one of these holds, each computed by the
real detector of :mod:`carpark.quality.detectors` (one implementation, no copies):

* q1 > 0: some empty step in the last ``Q1_WINDOW_MIN`` minutes of the grid (``q1_absence_series``);
* the age of the publication in force at the emission instant s + offset exceeds 10 min (the q3
  episode threshold, ``niveles_benchmark.Q3_EPISODE_MIN_AGE_MIN``; ``q3_age_minutes_series``), or
  there is no publication in force at all (q3 = 1);
* q4 = 1 (``q4_anomaly_series`` with the q4 maximum of the same protocol pass and
  ``Q4_MIN_HISTORY_DAYS``; an out-of-range value scores 1);
* q2 >= 0.5 (``q2_frozen_series``), only in series where q2 is active: with an activity window
  (``horario_actividad`` of the same pass, quiet_8h) and not in the registered q2 = 0 list.

q5 and q6 do not count. The steps are the grid as seen at the emission instant (D-050), up to the
data cut. Output: steps, degraded steps and percentage per car-park type and in total, plus how
many steps each component flags (not exclusive). Descriptive only: the definition is not tuned on
this percentage (D-053).
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, timedelta
from typing import Any

from carpark.data.grid import GridStep
from carpark.data.reader import Observation
from carpark.protocol.niveles_benchmark import Q3_EPISODE_MIN_AGE_MIN, Q4_TYPES
from carpark.quality.detectors import (
    Q1_WINDOW_MIN,
    Q4_MIN_HISTORY_DAYS,
    q1_absence_series,
    q2_frozen_series,
    q3_age_minutes_series,
    q4_anomaly_series,
)

__all__ = ["Q2_DEGRADED_MIN", "TRIGGERS", "compute_group", "degraded_flags"]

Q2_DEGRADED_MIN = 0.5  # q2 >= 0.5: unchanged for half of the 6 h normalisation (D-053)
TRIGGERS = ("q1", "q2", "q3", "q4")


def degraded_flags(
    steps: list[GridStep],
    observations: list[Observation],
    *,
    activity_hours: tuple[int, int] | None,
    holidays: frozenset[date],
    q4_max_score: float,
    emission_offset: timedelta,
) -> dict[str, list[bool]]:
    """Per-step flag of each component of the degraded-data rule (D-053); ``activity_hours`` is
    ``None`` for a series where q2 is not active."""
    q1 = q1_absence_series(steps, window_min=Q1_WINDOW_MIN)
    instants = [s.grid_utc + emission_offset for s in steps]
    ages = q3_age_minutes_series(observations, instants)
    q4 = q4_anomaly_series(steps, max_score=q4_max_score, min_history=Q4_MIN_HISTORY_DAYS)
    if activity_hours is None:
        q2_flags = [False] * len(steps)
    else:
        q2 = q2_frozen_series(steps, activity_hours=activity_hours, holidays=holidays)
        q2_flags = [v >= Q2_DEGRADED_MIN for v in q2]
    return {
        "q1": [v > 0.0 for v in q1],
        "q2": q2_flags,
        "q3": [a is None or a > Q3_EPISODE_MIN_AGE_MIN for a in ages],
        "q4": [v >= 1.0 for v in q4],
    }


def _new_bucket() -> dict[str, Any]:
    return {"n_series": 0, "n_steps": 0, "n_degraded": 0, "triggers": dict.fromkeys(TRIGGERS, 0)}


def _add(bucket: dict[str, Any], flags: dict[str, list[bool]], n_steps: int) -> None:
    bucket["n_series"] += 1
    bucket["n_steps"] += n_steps
    for name in TRIGGERS:
        bucket["triggers"][name] += sum(flags[name])
    bucket["n_degraded"] += sum(
        1 for i in range(n_steps) if any(flags[name][i] for name in TRIGGERS)
    )


def _finish(bucket: dict[str, Any]) -> dict[str, Any]:
    n = bucket["n_steps"]
    bucket["pct_degraded"] = 100.0 * bucket["n_degraded"] / n if n else None
    bucket["pct_by_trigger"] = {
        name: (100.0 * count / n if n else None) for name, count in bucket["triggers"].items()
    }
    return bucket


def compute_group(
    steps_by_guid: Mapping[str, list[GridStep]],
    observations_by_guid: Mapping[str, list[Observation]],
    *,
    type_by_guid: Mapping[str, str],
    include_guids: set[str],
    q2_zero_guids: frozenset[str],
    activity_by_guid: Mapping[str, tuple[int, int] | None],
    holidays: frozenset[date],
    q4_max_score: float,
    emission_offset: timedelta,
    provisional: bool = True,
) -> dict[str, Any]:
    """Share of degraded steps per car-park type and in total (D-053); main series only."""
    by_type: dict[str, dict[str, Any]] = {t: _new_bucket() for t in Q4_TYPES}
    total = _new_bucket()
    q2_active: list[str] = []
    for guid in sorted(steps_by_guid):
        if guid not in include_guids:
            continue
        steps = steps_by_guid[guid]
        window = None if guid in q2_zero_guids else activity_by_guid.get(guid)
        if window is not None:
            q2_active.append(guid)
        flags = degraded_flags(
            steps, observations_by_guid.get(guid, []), activity_hours=window,
            holidays=holidays, q4_max_score=q4_max_score, emission_offset=emission_offset,
        )
        kind = type_by_guid.get(guid, "unknown")
        _add(by_type.setdefault(kind, _new_bucket()), flags, len(steps))
        _add(total, flags, len(steps))
    return {
        "value": {
            "by_type": {k: _finish(v) for k, v in sorted(by_type.items())},
            "total": _finish(total),
        },
        "definition": {
            "q1": f"q1 > 0 (an empty step in the last {Q1_WINDOW_MIN} min of the grid)",
            "q3": (
                f"age of the publication in force at s + {emission_offset.total_seconds():g} s "
                f"> {Q3_EPISODE_MIN_AGE_MIN:g} min, or no publication in force"
            ),
            "q4": (
                f"q4 = 1 (q4 maximum {q4_max_score} of this pass, min history "
                f"{Q4_MIN_HISTORY_DAYS} days; out of range scores 1)"
            ),
            "q2": (
                f"q2 >= {Q2_DEGRADED_MIN:g}, only in series with an activity window that are not "
                "in the registered q2 = 0 list"
            ),
            "not_counted": ["q5", "q6"],
        },
        "q2_active_series": q2_active,
        "justification": (
            "Regime 'degraded data' (D-053, review M-2): a development step of a main-analysis "
            "series (D-026), on the grid as seen at emission (D-050), is degraded when q1 > 0, "
            "or the datum in force at the emission instant is older than the q3 episode "
            "threshold, or q4 = 1, or q2 >= 0.5 where q2 is active; q5 and q6 do not count. "
            "Real detectors (carpark.quality.detectors). Triggers are not exclusive. "
            "descriptive only; the definition is not tuned on this percentage (D-053)."
        ),
        "data_range": None,
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }
