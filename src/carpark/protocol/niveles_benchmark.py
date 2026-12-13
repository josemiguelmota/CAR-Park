"""Protocol value: intensity levels ``s`` for the degradation benchmark (spec §5, D-032).

The levels ``mild``, ``median``, ``high`` and ``extreme`` are the p25, p50, p75 and p95 of what the
real development data show for each fault that enters D (q1-q4). Nothing is re-implemented here:
every value comes from the detectors of :mod:`carpark.quality.detectors` (single implementation,
D-031 5 and D-032 H-5), evaluated as the D-032 table says:

* q1 and q2 on the grid prefix ending at each step (``q1_absence_series`` / ``q2_frozen_series``),
  q2 with the per-series activity window of the protocol (``horario_actividad``) and the calendar
  holidays (D-018);
* q3 on the publication in force at the emission instant ``s + offset`` of each step (D-030;
  ``q3_delay_series``, i.e. ``reader.latest(sec, t)``).

For q1-q3 the level is the percentile of the detector output over every step. q4 is different
(D-032 H-3): its output depends on the history and saturates, so it is not an intensity the
simulator can inject. Its levels are percentiles of the injectable magnitude ``|dF|/K``
(``q4_jump_magnitudes``) over the real steps with ``q4 > 0`` that have a contiguous in-range jump;
the map s -> q4 is obtained later by running the detector on the perturbed inputs (spec §5).
The q4 maximum used for ``q4 > 0`` and for the descriptive q4 output is the one computed by
``maximo_q4`` in the same run (D-032 H-4), passed in by the orchestrator.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from carpark.data.grid import GridStep
from carpark.data.reader import Observation
from carpark.quality.detectors import (
    q1_absence_series,
    q2_frozen_series,
    q3_delay_series,
    q4_anomaly_series,
    q4_jump_magnitudes,
    q4_robust_scores,
)

__all__ = ["LevelInputs", "compute_group", "percentile_levels"]

_MADRID = ZoneInfo("Europe/Madrid")
_LEVELS = (("mild", 0.25), ("median", 0.50), ("high", 0.75), ("extreme", 0.95))


@dataclass(frozen=True)
class LevelInputs:
    """Detector parameters the levels are computed with, all fixed by the same protocol run.

    ``q4_max_score`` must be the value ``maximo_q4`` produced in the same run (D-032 H-4).
    ``activity_by_guid`` is the ``horario_actividad`` window per series (``None`` when no
    activity was detected). ``emission_offset`` is :func:`carpark.data.periods.emission_offset`.
    """

    q1_window_min: int
    q4_max_score: float
    q4_min_history: int
    emission_offset: timedelta
    activity_by_guid: Mapping[str, tuple[int, int] | None]
    holidays: frozenset[date] = frozenset()
    unverified_holidays: frozenset[date] = frozenset()


def percentile_levels(values: list[float]) -> dict[str, float | None]:
    """p25/p50/p75/p95 with linear interpolation; ``None`` levels when ``values`` is empty."""
    if not values:
        return {name: None for name, _ in _LEVELS}
    s = sorted(values)

    def pct(p: float) -> float:
        pos = p * (len(s) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(s) - 1)
        return s[lo] + (s[hi] - s[lo]) * (pos - lo)

    return {name: pct(p) for name, p in _LEVELS}


def compute_group(
    steps_by_guid: Mapping[str, list[GridStep]],
    observations_by_guid: Mapping[str, list[Observation]],
    inputs: LevelInputs,
    *,
    provisional: bool = True,
    include_guids: set[str] | None = None,
) -> dict[str, Any]:
    """Build the protocol JSON for the benchmark levels (see the module docstring)."""
    pooled: dict[str, list[float]] = {"q1": [], "q2": [], "q3": [], "q4": []}
    q4_outputs_scored: list[float] = []
    n_q4_positive = 0
    n_q4_out_of_range = 0
    n_excluded = 0
    q2_no_window: list[str] = []
    days: set[date] = set()
    for guid in sorted(steps_by_guid):
        if include_guids is not None and guid not in include_guids:
            n_excluded += 1
            continue
        steps = steps_by_guid[guid]
        days.update(s.grid_utc.astimezone(_MADRID).date() for s in steps)
        pooled["q1"].extend(q1_absence_series(steps, window_min=inputs.q1_window_min))
        window = inputs.activity_by_guid.get(guid)
        if window is None:
            q2_no_window.append(guid)  # no activity window: q2 undefined for this series
        else:
            pooled["q2"].extend(
                q2_frozen_series(steps, activity_hours=window, holidays=inputs.holidays)
            )
        instants = [s.grid_utc + inputs.emission_offset for s in steps]
        pooled["q3"].extend(q3_delay_series(observations_by_guid.get(guid, []), instants))

        q4 = q4_anomaly_series(
            steps, max_score=inputs.q4_max_score, min_history=inputs.q4_min_history
        )
        scores = q4_robust_scores(steps, min_history=inputs.q4_min_history)
        magnitudes = q4_jump_magnitudes(steps)
        for step, q4_value, score, mag in zip(steps, q4, scores, magnitudes, strict=True):
            if score is not None:
                q4_outputs_scored.append(q4_value)
            if q4_value <= 0.0:
                continue
            n_q4_positive += 1
            if step.out_of_range:
                n_q4_out_of_range += 1
            if mag is not None:
                pooled["q4"].append(mag)

    value = {q: percentile_levels(v) for q, v in pooled.items()}
    unverified_used = sorted(d.isoformat() for d in inputs.unverified_holidays if d in days)
    return {
        "value": value,
        "justification": (
            "Benchmark levels s = p25/p50/p75/p95 (mild/median/high/extreme) of the real "
            "development data, from the real detectors only (D-031 5, D-032 H-5). q1 "
            f"(window {inputs.q1_window_min} min) and q2 (per-series horario_actividad window, "
            "calendar holidays) on the grid prefix of every step; q3 on the publication in "
            "force at the emission instant s + "
            f"{int(inputs.emission_offset.total_seconds())} s (D-030, D-032 table). "
            "q4 (D-032 H-3): s is the injectable magnitude |dF|/K_t over the steps with q4 > 0 "
            "that have a contiguous in-range jump; out-of-range steps (q4 = 1) are counted "
            "apart. q4 uses max_score from maximo_q4 in the same run (D-032 H-4). The map "
            "s -> q4 is obtained in the degradation benchmark by running the detector on the "
            "perturbed input (spec §5). Series with verified_source_failure=True are excluded "
            "(D-026); series without an activity window are left out of the q2 pool."
        ),
        "components": {
            "n_excluded_from_pool": n_excluded,
            **{q: {"n_values": len(v)} for q, v in pooled.items()},
            "q1_window_min": inputs.q1_window_min,
            "q2_series_without_activity_window": q2_no_window,
            "q3_emission_offset_s": int(inputs.emission_offset.total_seconds()),
            "q4_max_score": inputs.q4_max_score,
            "q4_min_history_days": inputs.q4_min_history,
            "q4_n_steps_positive": n_q4_positive,
            "q4_n_steps_out_of_range": n_q4_out_of_range,
            "q4_n_steps_scored": len(q4_outputs_scored),
            "q4_fraction_one_among_scored": (
                sum(1 for v in q4_outputs_scored if v >= 1.0) / len(q4_outputs_scored)
                if q4_outputs_scored else None
            ),
            "q4_output_levels_among_scored": percentile_levels(q4_outputs_scored),
            "conditional_levels_q_positive": {
                q: percentile_levels([v for v in pooled[q] if v > 0.0])
                for q in ("q1", "q2", "q3")
            },
            "unverified_holidays_in_range": unverified_used,
        },
        "data_range": None,
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }
