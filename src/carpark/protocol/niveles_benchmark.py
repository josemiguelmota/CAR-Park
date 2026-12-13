"""Protocol value: intensity levels ``s`` for the degradation benchmark (spec §5, D-032 7 and 9).

The levels ``mild``, ``median``, ``high`` and ``extreme`` are fitted to the FAULT EPISODES of the
development data, each defined beforehand and counted on the main-analysis series over the cut
development period (D-032 1, 8):

* q1: every maximal run of consecutive empty grid steps; magnitude = its length in steps, capped
  at the q1 window (12 steps for 60 min);
* q2: every maximal unchanged run, inside the series' activity window and outside holidays, whose
  active duration exceeds the p99 of the active runs of the healthy (main-analysis) series;
  magnitude = active duration in hours;
* q3: every maximal run of steps whose publication in force at the emission instant ``s + offset``
  (D-030) is more than 10 min old; magnitude = maximum age of the episode in minutes;
* q4 (D-032 7, per car-park type: underground, street, PMR): every in-range step with q4 = 1 (raw
  score >= the q4 maximum of the same run, D-032 H-4), a contiguous jump and dF != 0; magnitude =
  ``|dF| / K`` of the step. Out-of-range steps (F outside [0, K]) are counted apart.

With at least :data:`MIN_EPISODES` episodes the levels are p25/p50/p75/p95 of the magnitudes
(``source: empirical``); with fewer, the design levels fixed in D-032 (``source: design``): q1 1,
3, 6, 12 steps; q2 1, 2, 4, 6 h; q3 10, 20, 30, 60 min; q4 1, 2, ceil(K/2) and K slots per series,
with K the modal capacity of the series over the period. Every quantity comes from the real
detectors of :mod:`carpark.quality.detectors` (single implementation, D-031 5, D-032 H-5). The
former percentiles of the per-step detector outputs are kept only as a description in
``components``.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from itertools import pairwise
from typing import Any
from zoneinfo import ZoneInfo

from carpark.data.grid import GRID_STEP, GridStep
from carpark.data.reader import Observation
from carpark.quality.detectors import (
    q1_absence_series,
    q1_hole_runs,
    q2_frozen_runs,
    q2_frozen_series,
    q3_age_minutes_series,
    q3_delay_series,
    q4_anomaly_series,
    q4_jump_magnitudes,
    q4_robust_scores,
)

__all__ = [
    "DESIGN_LEVELS",
    "MIN_EPISODES",
    "Q3_EPISODE_MIN_AGE_MIN",
    "Q4_TYPES",
    "LevelInputs",
    "compute_group",
    "episode_levels",
    "modal_capacity",
    "percentile_levels",
    "q4_design_levels",
]

_MADRID = ZoneInfo("Europe/Madrid")
_LEVELS = (("mild", 0.25), ("median", 0.50), ("high", 0.75), ("extreme", 0.95))

# D-032 7 and 9: fixed before counting.
MIN_EPISODES = 20  # below it, design levels
DESIGN_LEVELS: dict[str, tuple[float, float, float, float]] = {
    "q1": (1, 3, 6, 12),  # steps (of the 12-step window)
    "q2": (1, 2, 4, 6),  # hours
    "q3": (10, 20, 30, 60),  # minutes
}
_UNITS = {"q1": "steps", "q2": "hours", "q3": "minutes"}
Q3_EPISODE_MIN_AGE_MIN = 10.0  # a q3 episode step: publication in force older than 10 min
Q2_EPISODE_PERCENTILE = 0.99  # q2 episode: active run longer than this percentile of healthy runs
Q4_TYPES = ("underground", "street", "pmr")  # spec: v is averaged by car-park type
_K_RULE = (
    "K_modal = the most frequent capacity K over the filled steps of the series in the cut "
    "development period (ties: the larger K)"
)


@dataclass(frozen=True)
class LevelInputs:
    """Detector parameters the levels are computed with, all fixed by the same protocol run.

    ``q4_max_score`` must be the value ``maximo_q4`` produced in the same run (D-032 H-4).
    ``activity_by_guid`` is the ``horario_actividad`` window per series (``None`` when no
    activity was detected). ``emission_offset`` is :func:`carpark.data.periods.emission_offset`.
    ``type_by_guid`` is :func:`carpark.protocol._loader.classify_series` per series.
    """

    q1_window_min: int
    q4_max_score: float
    q4_min_history: int
    emission_offset: timedelta
    activity_by_guid: Mapping[str, tuple[int, int] | None]
    holidays: frozenset[date] = frozenset()
    unverified_holidays: frozenset[date] = frozenset()
    type_by_guid: Mapping[str, str] = field(default_factory=dict)


def _percentile(sorted_values: list[float], p: float) -> float:
    pos = p * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def percentile_levels(values: list[float]) -> dict[str, float | None]:
    """p25/p50/p75/p95 with linear interpolation; ``None`` levels when ``values`` is empty."""
    if not values:
        return {name: None for name, _ in _LEVELS}
    s = sorted(values)
    return {name: _percentile(s, p) for name, p in _LEVELS}


def episode_levels(
    magnitudes: list[float], design: tuple[float, float, float, float], unit: str
) -> dict[str, Any]:
    """Empirical p25/p50/p75/p95 with >= MIN_EPISODES episodes, else the design levels."""
    if len(magnitudes) >= MIN_EPISODES:
        return {
            "source": "empirical", "n_episodes": len(magnitudes), "unit": unit,
            "levels": percentile_levels(magnitudes),
        }
    return {
        "source": "design", "n_episodes": len(magnitudes), "unit": unit,
        "levels": {name: value for (name, _), value in zip(_LEVELS, design, strict=True)},
    }


def modal_capacity(steps: list[GridStep]) -> int | None:
    """Most frequent K > 0 over the filled steps (ties: the larger K); ``None`` if none."""
    counts = Counter(
        s.total for s in steps if not s.is_empty and s.total is not None and s.total > 0
    )
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


def q4_design_levels(k: int) -> dict[str, Any]:
    """q4 design levels in slots for one series: 1, 2, ceil(K/2), K (D-032 7), with checks.

    The four values are those of D-032 7 as written; for K <= 3 they are not increasing and for
    K = 1 the level 2 exceeds K. Both facts are reported, not corrected here.
    """
    values = (1, 2, math.ceil(k / 2), k)
    return {
        "K_modal": k,
        "levels": {name: v for (name, _), v in zip(_LEVELS, values, strict=True)},
        "levels_non_decreasing": all(a <= b for a, b in pairwise(values)),
        "levels_within_K": all(v <= k for v in values),
    }


def _q2_episode_threshold(runs_by_guid: Mapping[str, list[float]]) -> float | None:
    """p99 of the active durations (minutes > 0) of the runs of the healthy series."""
    active = sorted(m for runs in runs_by_guid.values() for m in runs if m > 0.0)
    return _percentile(active, Q2_EPISODE_PERCENTILE) if active else None


def _q3_episodes(ages: list[float | None]) -> tuple[list[float], int]:
    """Maximum age of every maximal run of steps older than 10 min; steps without publication."""
    episodes: list[float] = []
    current: float | None = None
    n_without = 0
    for age in ages:
        if age is None:
            n_without += 1
        if age is not None and age > Q3_EPISODE_MIN_AGE_MIN:
            current = age if current is None else max(current, age)
            continue
        if current is not None:
            episodes.append(current)
            current = None
    if current is not None:
        episodes.append(current)
    return episodes, n_without


def compute_group(
    steps_by_guid: Mapping[str, list[GridStep]],
    observations_by_guid: Mapping[str, list[Observation]],
    inputs: LevelInputs,
    *,
    provisional: bool = True,
    include_guids: set[str] | None = None,
) -> dict[str, Any]:
    """Build the protocol JSON for the benchmark levels (see the module docstring)."""
    q1_cap = max(1, inputs.q1_window_min * 60 // int(GRID_STEP.total_seconds()))
    step_values: dict[str, list[float]] = {"q1": [], "q2": [], "q3": []}
    q4_positive_magnitudes: list[float] = []
    q4_outputs_scored: list[float] = []
    n_q4_positive = 0
    n_q4_out_of_range = 0
    n_excluded = 0
    q2_no_window: list[str] = []
    days: set[date] = set()

    q1_episodes: list[float] = []
    q2_runs_by_guid: dict[str, list[float]] = {}
    q3_episode_ages: list[float] = []
    q3_without_publication = 0
    q4_by_type: dict[str, dict[str, Any]] = {
        t: {"magnitudes": [], "n_out_of_range": 0, "series": []} for t in Q4_TYPES
    }
    for guid in sorted(steps_by_guid):
        if include_guids is not None and guid not in include_guids:
            n_excluded += 1
            continue
        steps = steps_by_guid[guid]
        days.update(s.grid_utc.astimezone(_MADRID).date() for s in steps)

        # q1: runs of holes (capped at the window).
        step_values["q1"].extend(q1_absence_series(steps, window_min=inputs.q1_window_min))
        q1_episodes.extend(float(min(n, q1_cap)) for n in q1_hole_runs(steps))

        # q2: unchanged runs in the activity window, holidays excluded.
        window = inputs.activity_by_guid.get(guid)
        if window is None:
            q2_no_window.append(guid)  # not identifiable: no default activity window
        else:
            step_values["q2"].extend(
                q2_frozen_series(steps, activity_hours=window, holidays=inputs.holidays)
            )
            q2_runs_by_guid[guid] = q2_frozen_runs(
                steps, activity_hours=window, holidays=inputs.holidays
            )

        # q3: age of the publication in force at the emission instants.
        observations = observations_by_guid.get(guid, [])
        instants = [s.grid_utc + inputs.emission_offset for s in steps]
        step_values["q3"].extend(q3_delay_series(observations, instants))
        episodes, n_without = _q3_episodes(q3_age_minutes_series(observations, instants))
        q3_episode_ages.extend(episodes)
        q3_without_publication += n_without

        # q4: q4 = 1 in range, contiguous non-zero jump; per car-park type.
        kind = inputs.type_by_guid.get(guid, "unknown")
        bucket = q4_by_type.setdefault(kind, {"magnitudes": [], "n_out_of_range": 0, "series": []})
        bucket["series"].append(guid)
        q4 = q4_anomaly_series(
            steps, max_score=inputs.q4_max_score, min_history=inputs.q4_min_history
        )
        scores = q4_robust_scores(steps, min_history=inputs.q4_min_history)
        magnitudes = q4_jump_magnitudes(steps)
        for step, q4_value, score, mag in zip(steps, q4, scores, magnitudes, strict=True):
            if score is not None:
                q4_outputs_scored.append(q4_value)
            if step.out_of_range:
                bucket["n_out_of_range"] += 1
            if q4_value <= 0.0:
                continue
            n_q4_positive += 1
            if step.out_of_range:
                n_q4_out_of_range += 1
            if mag is not None:
                q4_positive_magnitudes.append(mag)
                if q4_value >= 1.0 and mag > 0.0:
                    bucket["magnitudes"].append(mag)

    q2_threshold_min = _q2_episode_threshold(q2_runs_by_guid)
    q2_episodes = (
        []
        if q2_threshold_min is None
        else [
            m / 60.0
            for runs in q2_runs_by_guid.values()
            for m in runs
            if m > q2_threshold_min
        ]
    )
    value: dict[str, Any] = {
        "q1": episode_levels(q1_episodes, DESIGN_LEVELS["q1"], _UNITS["q1"]),
        "q2": {
            **episode_levels(q2_episodes, DESIGN_LEVELS["q2"], _UNITS["q2"]),
            "episode_threshold_hours": (
                None if q2_threshold_min is None else q2_threshold_min / 60.0
            ),
            "n_active_runs": sum(1 for r in q2_runs_by_guid.values() for m in r if m > 0.0),
        },
        "q3": episode_levels(q3_episode_ages, DESIGN_LEVELS["q3"], _UNITS["q3"]),
        "q4": {},
    }
    for kind in sorted(q4_by_type):
        bucket = q4_by_type[kind]
        mags: list[float] = bucket["magnitudes"]
        entry: dict[str, Any] = {
            "n_episodes": len(mags),
            "n_out_of_range": bucket["n_out_of_range"],
            "n_series": len(bucket["series"]),
        }
        if len(mags) >= MIN_EPISODES:
            entry |= {
                "source": "empirical", "unit": "abs_dF_over_K",
                "levels": percentile_levels(mags), "levels_by_series": None,
            }
        else:
            by_series: dict[str, Any] = {}
            for guid in bucket["series"]:
                k = modal_capacity(steps_by_guid[guid])
                by_series[guid] = None if k is None else q4_design_levels(k)
            entry |= {
                "source": "design", "unit": "slots", "levels": None,
                "levels_by_series": by_series, "k_rule": _K_RULE,
            }
        value["q4"][kind] = entry

    unverified_used = sorted(d.isoformat() for d in inputs.unverified_holidays if d in days)
    return {
        "value": value,
        "justification": (
            "Benchmark levels s = p25/p50/p75/p95 (mild/median/high/extreme) of fault episodes "
            "defined before counting (D-032 7, 9), on the main-analysis series of the cut "
            "development period, from the real detectors only (D-031 5, D-032 H-5). q1: maximal "
            f"runs of empty grid steps, length in steps capped at {q1_cap} (the q1 window). q2: "
            "maximal unchanged runs in the series' activity window (holidays excluded) longer "
            "than the p99 of the active runs of the healthy series, in hours. q3: maximal runs "
            "of steps whose publication in force at the emission instant s + "
            f"{int(inputs.emission_offset.total_seconds())} s is older than "
            f"{Q3_EPISODE_MIN_AGE_MIN:g} min, maximum age in minutes (q3 is never 0 at emission: "
            "about 0.023 from the normal latency). q4, per car-park type: in-range steps with "
            "q4 = 1 (raw score >= max_score of maximo_q4 in the same run), contiguous jump and "
            "dF != 0, magnitude |dF|/K; out-of-range steps are counted apart. With at least "
            f"{MIN_EPISODES} episodes the levels are empirical; with fewer, design levels (q1 1, "
            "3, 6, 12 steps; q2 1, 2, 4, 6 h; q3 10, 20, 30, 60 min; q4 1, 2, ceil(K/2), K slots "
            "per series with K the modal capacity). The map s -> q is obtained in the "
            "degradation benchmark by running the detectors on the perturbed input (spec §5)."
        ),
        "components": {
            "n_excluded_from_pool": n_excluded,
            **{q: {"n_values": len(v)} for q, v in step_values.items()},
            "q4": {"n_values": len(q4_positive_magnitudes)},
            "q1_window_min": inputs.q1_window_min,
            "q1_cap_steps": q1_cap,
            "q2_series_without_activity_window": q2_no_window,
            "q3_emission_offset_s": int(inputs.emission_offset.total_seconds()),
            "q3_steps_without_publication": q3_without_publication,
            "q4_max_score": inputs.q4_max_score,
            "q4_min_history_days": inputs.q4_min_history,
            "q4_n_steps_positive": n_q4_positive,
            "q4_n_steps_out_of_range": n_q4_out_of_range,
            "q4_n_steps_scored": len(q4_outputs_scored),
            "q4_fraction_one_among_scored": (
                sum(1 for v in q4_outputs_scored if v >= 1.0) / len(q4_outputs_scored)
                if q4_outputs_scored else None
            ),
            "descriptive_only": {
                "note": (
                    "Former per-step percentiles, kept as description only (D-032 9); they are "
                    "not benchmark levels."
                ),
                "step_output_levels": {q: percentile_levels(v) for q, v in step_values.items()},
                "step_output_levels_q_positive": {
                    q: percentile_levels([x for x in v if x > 0.0])
                    for q, v in step_values.items()
                },
                "q4_output_levels_among_scored": percentile_levels(q4_outputs_scored),
                "q4_magnitudes_q4_positive": percentile_levels(q4_positive_magnitudes),
            },
            "unverified_holidays_in_range": unverified_used,
        },
        "data_range": None,
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }
