"""Protocol value: intensity levels ``s`` for the degradation benchmark (spec §5, D-032 7 and 9).

The levels ``mild``, ``median``, ``high`` and ``extreme`` are fitted to the FAULT EPISODES of the
development data, each defined beforehand and counted on the main-analysis series over the cut
development period (D-032 1, 8):

* q1: every maximal run of consecutive empty grid steps; magnitude = its length in steps, capped
  at the q1 window (12 steps for 60 min);
* q2 (D-035 2, per car-park type): every maximal unchanged run, inside the series' activity
  window and outside holidays, whose active duration exceeds the p99 of the active runs of the
  healthy (main-analysis) series OF THE SAME TYPE; magnitude = active duration in hours, capped
  at 6 h (the q2 saturation). PMR series are out of the empirical q2 levels and always take the
  design levels (``design_reason: pmr_not_identifiable``). Empirical levels must be strictly
  increasing after the cap; otherwise the type takes the design levels
  (``design_reason: levels_not_strictly_increasing``);
* q3: every maximal run of steps whose publication in force at the emission instant ``s + offset``
  (D-030) is more than 10 min old; magnitude = maximum age of the episode in minutes, capped at
  60 min (the q3 scale, D-035 3). A hole of two steps or more also gives such an age, so a q3
  episode can be an absence (q1): the overlap is declared, not removed;
* q4 (D-032 7, per car-park type: underground, street, PMR): every in-range step with q4 = 1 (raw
  score >= the q4 maximum of the same run, D-032 H-4), a contiguous jump and dF != 0; magnitude =
  ``|dF| / K`` of the step. Out-of-range steps (F outside [0, K]) are counted apart.

With at least :data:`MIN_EPISODES` episodes (per type for q2 and q4) the levels are
p25/p50/p75/p95 of the magnitudes (``source: empirical``); with fewer, the design levels fixed in
D-032 (``source: design``): q1 1, 3, 6, 12 steps; q2 1, 2, 4, 6 h; q3 10, 20, 30, 60 min; q4 1, 2,
ceil(K/2) and K slots per series, with K the modal capacity of the series over the period. A
series with K <= 4 gets no in-range q4 injection at all: only out-of-range values at 1, 2, 3 and 4
slots above K or below 0 (D-035 1 and 6), whatever the source of its type. Every quantity comes
from the real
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
    "PMR_NOT_IDENTIFIABLE",
    "Q2_CAP_HOURS",
    "Q3_CAP_MINUTES",
    "Q3_EPISODE_MIN_AGE_MIN",
    "Q4_OUT_OF_RANGE_MAX_K",
    "Q4_OUT_OF_RANGE_SLOTS",
    "Q4_TYPES",
    "LevelInputs",
    "compute_group",
    "episode_levels",
    "modal_capacity",
    "percentile_levels",
    "q4_design_levels",
]

Q2_CAP_HOURS = 6.0  # D-035 2d: q2 saturates at 6 h
Q3_CAP_MINUTES = 60.0  # D-035 3: q3 saturates at 60 min
Q4_OUT_OF_RANGE_MAX_K = 4  # D-035 6: with K <= 4 only out-of-range values are injected
Q4_OUT_OF_RANGE_SLOTS = (1, 2, 3, 4)  # slots above K or below 0 (D-035 1)
PMR_NOT_IDENTIFIABLE = "pmr_not_identifiable"
FEWER_THAN_MIN_EPISODES = "fewer_than_min_episodes"
NOT_STRICTLY_INCREASING = "levels_not_strictly_increasing"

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


def _design(design: tuple[float, float, float, float]) -> dict[str, float]:
    return {name: value for (name, _), value in zip(_LEVELS, design, strict=True)}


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
        "levels": _design(design),
    }


def _strictly_increasing(levels: Mapping[str, float | None]) -> bool:
    values = [levels[name] for name, _ in _LEVELS]
    return all(a is not None and b is not None and a < b for a, b in pairwise(values))


def q2_type_levels(
    kind: str, runs_by_guid: Mapping[str, list[float]], *, n_series: int
) -> dict[str, Any]:
    """q2 levels of one car-park type (D-035 2b-2d; D-032 9).

    ``runs_by_guid`` holds the active minutes of every maximal unchanged run of the type's
    main-analysis series. The episode threshold is the p99 of the type's active runs; episodes are
    the runs above it; the magnitude (hours) is capped at :data:`Q2_CAP_HOURS`. PMR: always design.
    With >= MIN_EPISODES episodes the capped p25/p50/p75/p95 are used only if strictly increasing.
    """
    n_active = sum(1 for runs in runs_by_guid.values() for m in runs if m > 0.0)
    entry: dict[str, Any] = {
        "unit": "hours", "cap_hours": Q2_CAP_HOURS, "n_series": n_series,
        "n_active_runs": n_active,
    }
    if kind == "pmr":
        return entry | {
            "source": "design", "design_reason": PMR_NOT_IDENTIFIABLE, "levels": _design(
                DESIGN_LEVELS["q2"]
            ),
            "episode_threshold_hours": None, "n_episodes": None, "n_episodes_capped": None,
            "empirical_levels_capped": None,
        }
    threshold_min = _q2_episode_threshold(runs_by_guid)
    hours = (
        []
        if threshold_min is None
        else [m / 60.0 for runs in runs_by_guid.values() for m in runs if m > threshold_min]
    )
    capped = [min(h, Q2_CAP_HOURS) for h in hours]
    entry |= {
        "episode_threshold_hours": None if threshold_min is None else threshold_min / 60.0,
        "n_episodes": len(hours),
        "n_episodes_capped": sum(1 for h in hours if h > Q2_CAP_HOURS),
    }
    if len(capped) < MIN_EPISODES:
        return entry | {
            "source": "design", "design_reason": FEWER_THAN_MIN_EPISODES,
            "levels": _design(DESIGN_LEVELS["q2"]), "empirical_levels_capped": None,
        }
    empirical = percentile_levels(capped)
    if not _strictly_increasing(empirical):
        return entry | {
            "source": "design", "design_reason": NOT_STRICTLY_INCREASING,
            "levels": _design(DESIGN_LEVELS["q2"]), "empirical_levels_capped": empirical,
        }
    return entry | {
        "source": "empirical", "design_reason": None, "levels": empirical,
        "empirical_levels_capped": empirical,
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
    """q4 benchmark injection for one series with modal capacity ``k`` (D-032 7, D-035 1 and 6).

    K >= 5: in-range design levels 1, 2, ceil(K/2), K slots (strictly increasing, within K).
    K <= 4: no in-range injection; only out-of-range values at 1, 2, 3 and 4 slots above K or
    below 0 (``q4_injection: out_of_range_only``, reason ``K<=4``). No duplicates are dropped.
    """
    if k <= Q4_OUT_OF_RANGE_MAX_K:
        return {
            "K_modal": k,
            "q4_injection": "out_of_range_only",
            "reason": f"K<={Q4_OUT_OF_RANGE_MAX_K}",
            "levels": None,
            "out_of_range_slots": _design(Q4_OUT_OF_RANGE_SLOTS),
            "out_of_range_rule": (
                "inject F = K + s or F = -s (s slots outside [0, K]); no in-range jump"
            ),
        }
    values = (1, 2, math.ceil(k / 2), k)
    return {
        "K_modal": k,
        "q4_injection": "in_range",
        "levels": {name: v for (name, _), v in zip(_LEVELS, values, strict=True)},
        "levels_strictly_increasing": all(a < b for a, b in pairwise(values)),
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
    q2_series_by_type: dict[str, list[str]] = {}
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

        # q2: unchanged runs in the activity window, holidays excluded; pooled per type (D-035 2c).
        kind = inputs.type_by_guid.get(guid, "unknown")
        q2_series_by_type.setdefault(kind, []).append(guid)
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
        q3_episode_ages.extend(episodes)  # uncapped here; capped at Q3_CAP_MINUTES below
        q3_without_publication += n_without

        # q4: q4 = 1 in range, contiguous non-zero jump; per car-park type.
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

    q2_value: dict[str, Any] = {}
    for kind in sorted(set(Q4_TYPES) | set(q2_series_by_type)):
        guids = q2_series_by_type.get(kind, [])
        q2_value[kind] = q2_type_levels(
            kind, {g: q2_runs_by_guid[g] for g in guids if g in q2_runs_by_guid},
            n_series=len(guids),
        )
    value: dict[str, Any] = {
        "q1": episode_levels(q1_episodes, DESIGN_LEVELS["q1"], _UNITS["q1"]),
        "q2": q2_value,
        "q3": {
            **episode_levels(
                [min(a, Q3_CAP_MINUTES) for a in q3_episode_ages],
                DESIGN_LEVELS["q3"], _UNITS["q3"],
            ),
            "cap_minutes": Q3_CAP_MINUTES,
            "n_episodes_capped": sum(1 for a in q3_episode_ages if a > Q3_CAP_MINUTES),
        },
        "q4": {},
    }
    for kind in sorted(q4_by_type):
        bucket = q4_by_type[kind]
        mags: list[float] = bucket["magnitudes"]
        k_by_series = {g: modal_capacity(steps_by_guid[g]) for g in bucket["series"]}
        small_k = sorted(
            g for g, k in k_by_series.items() if k is not None and k <= Q4_OUT_OF_RANGE_MAX_K
        )
        entry: dict[str, Any] = {
            "n_episodes": len(mags),
            "n_out_of_range": bucket["n_out_of_range"],
            "n_series": len(bucket["series"]),
            # D-035 6: every series with K <= 4 gets out-of-range injections only.
            "series_out_of_range_only": small_k,
            "k_rule": _K_RULE,
        }
        if len(mags) >= MIN_EPISODES:
            entry |= {
                "source": "empirical", "unit": "abs_dF_over_K",
                "levels": percentile_levels(mags),
                "levels_by_series": (
                    {g: q4_design_levels(k_by_series[g] or 0) for g in small_k}
                    if small_k else None
                ),
            }
        else:
            entry |= {
                "source": "design", "unit": "slots", "levels": None,
                "levels_by_series": {
                    g: None if k is None else q4_design_levels(k)
                    for g, k in k_by_series.items()
                },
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
            "than the p99 of the active runs of the healthy series of the same car-park type, in "
            f"hours capped at {Q2_CAP_HOURS:g} h; PMR series always take the design levels (q2 "
            "not identifiable), and empirical levels must be strictly increasing after the cap "
            "(else design) (D-035 2). q3: maximal runs "
            "of steps whose publication in force at the emission instant s + "
            f"{int(inputs.emission_offset.total_seconds())} s is older than "
            f"{Q3_EPISODE_MIN_AGE_MIN:g} min, maximum age in minutes capped at "
            f"{Q3_CAP_MINUTES:g} min (D-035 3); a hole of two steps or more also gives such an "
            "age, so a q3 episode may be an absence (q1) (q3 is never 0 at emission: "
            "about 0.023 from the normal latency). q4, per car-park type: in-range steps with "
            "q4 = 1 (raw score >= max_score of maximo_q4 in the same run), contiguous jump and "
            "dF != 0, magnitude |dF|/K; out-of-range steps are counted apart. With at least "
            f"{MIN_EPISODES} episodes the levels are empirical; with fewer, design levels (q1 1, "
            "3, 6, 12 steps; q2 1, 2, 4, 6 h; q3 10, 20, 30, 60 min; q4 1, 2, ceil(K/2), K slots "
            "per series with K the modal capacity). Every series with K <= 4 gets only "
            "out-of-range q4 injections at 1, 2, 3 and 4 slots above K or below 0 (D-035 1, 6). "
            "The episode thresholds of q2 and of q4 = 1 are p99 of the same population, so about "
            "1 % of the runs or steps are episodes by construction: reaching 20 episodes is not "
            "evidence of faults. The map s -> q is obtained in the "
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
