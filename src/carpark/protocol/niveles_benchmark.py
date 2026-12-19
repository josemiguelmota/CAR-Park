"""Protocol value: intensity levels ``s`` of the degradation benchmark (spec §5; D-036 1-4, D-037).

The spec fixes the levels as "those of the benchmark of the research proposal, adjusted in the
protocol with the real faults of December". The proposal's initial levels (``source:
proposal_initial``, :data:`PROPOSAL_REF`) are therefore the default, and only real fault episodes,
defined beforehand and counted on the main-analysis series of the cut development period (D-032 1,
8), may adjust them (``source: empirical``, p25/p50/p75/p95 = mild/median/high/extreme, with at
least :data:`MIN_EPISODES` episodes and strictly increasing levels). For q1 consecutive loss and
q3 an episode is an EVENT in time (:func:`group_events`): runs of different series that overlap
in time are one event, so a simultaneous outage of N series counts once (review 2026-12-19 B-1).
The event definition is declared in the output (``episode_definition``, review 2026-12-19 m-4):
the chaining is transitive (a long run of one series absorbs the runs of other series inside it:
fewer events, the conservative direction, back to the proposal), an intermittent incident counts
as several events (the DNS outage of 16 Dec gives 3), the magnitude is the largest of the event's
runs, and q4 counts per step, not per event:

* q1, two perturbations (D-036 1). Random loss 5, 10, 20 and 40 % of the steps: proposal levels,
  never fitted (no fitting rule is defined). Consecutive loss 15, 30, 60 and 120 min (3, 6, 12, 24
  steps): adjusted with the maximal runs of empty grid steps, magnitude = run length capped at
  120 min (24 steps), the largest proposal level (D-037 6, modifies D-032 9); 60 and 120 min give
  q1 = 1 at emission, which the spec admits (the map s -> q saturates);
* q2 (D-036 3): 30 min, 1, 3 and 6 h in every car-park type. A q2 fault episode is only a
  VERIFIED source failure (as D-024); the verified failures are excluded series, so the main
  analysis has none and the proposal levels are used. The long unchanged runs (p99 of the active
  runs per type) are kept only as a description in ``components``: they are the tail of normal
  quietness, not faults;
* q3 (D-036 1): 5, 15, 30 and 60 min, adjusted with the maximal runs of steps whose publication in
  force at the emission instant ``s + offset`` (D-030) is more than 10 min old; magnitude = maximum
  age of the episode capped at 60 min (D-035 3). The minimum level is 5 min (D-037 7): the 10-min
  threshold only defines a real episode, so levels fitted with >= 20 episodes would all be
  > 10 min by construction (declared). A hole of two steps or more also gives such an age, so a q3
  episode can be an absence (q1): the overlap is declared, not removed;
* q4 (D-032 7, D-036 4, D-037 0), per car-park type (underground, street, PMR): every in-range
  step with q4 = 1 (raw score >= the q4 maximum of the same run, D-032 H-4), a contiguous jump and
  dF != 0; magnitude = ``|dF| / K``; EMPIRICAL where a type has >= 20 episodes and the levels are
  strictly increasing (:func:`q4_levels_from_episodes`, review 2026-12-19 m-4 c). Elsewhere the
  levels are a DESIGN concretisation, declared as such (``source: design``): the proposal gives no
  figures for anomalies ("several magnitudes relative to the capacity"), so 1, 2, ceil(K/2) and K
  slots per series, K the modal capacity (D-032 7), are not proposal levels. A series with K <= 4
  gets no in-range q4 injection: only out-of-range values at 1, 2, 3 and 4 slots above K or below 0
  (D-035 1, 6). q4 is never ``proposal_initial``. The injection rules of
  :func:`q4_injection_rules` (m-1, m-2a, m-2b) and the justification of :func:`q4_justification`
  are part of the output; so are the units per type (|dF|/K where empirical, slots where design).

Also declared (registrable, not simulated here): the combined faults :data:`COMBINED_FAULTS`
(D-037 1; the proposal leaves them to the protocol) with their interaction criterion, and the
origins of the benchmark (:mod:`carpark.degrade.origins`, D-037 3). The sample of the clean-reuse
check (:mod:`carpark.degrade.clean_reuse`, review 2026-12-19 M-1) gets its boundary origins from
the main-analysis series of this run: the first grid instant, the hole events (the same events as
q1) and the changes of K. The floor of the interaction rule is aggregated over the same type,
origins and horizons as I and v (``combined_faults.interaction.floor_aggregation``, m-5).

Every quantity comes from the real detectors of :mod:`carpark.quality.detectors` (single
implementation, D-031 5, D-032 H-5).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from itertools import combinations, pairwise
from typing import Any
from zoneinfo import ZoneInfo

from carpark.data.grid import GRID_STEP, GridStep
from carpark.data.reader import Observation
from carpark.degrade.additivity import additivity_declaration
from carpark.degrade.clean_reuse import clean_reuse_declaration
from carpark.degrade.origins import benchmark_origins, origins_rule
from carpark.degrade.vulnerability import v_estimation_declaration
from carpark.models.quantiles import residual_contract_declaration
from carpark.protocol.validez_series import VERIFIED_SOURCE_FAILURE_GUIDS
from carpark.quality.detectors import (
    q1_absence_series,
    q2_frozen_runs,
    q2_frozen_series,
    q3_age_minutes_series,
    q3_delay_series,
    q4_anomaly_series,
    q4_jump_magnitudes,
    q4_robust_scores,
)

__all__ = [
    "COMBINED_FAULTS",
    "COMBINED_FAULT_LEVEL",
    "DESIGN",
    "INITIAL_LEVELS",
    "MIN_EPISODES",
    "PROPOSAL_REF",
    "Q1_CONSECUTIVE_CAP_STEPS",
    "Q1_RANDOM_LOSS_PERCENT",
    "Q2_CAP_HOURS",
    "Q3_CAP_MINUTES",
    "Q3_EPISODE_MIN_AGE_MIN",
    "Q4_OUT_OF_RANGE_MAX_K",
    "Q4_OUT_OF_RANGE_SLOTS",
    "Q4_SIGN_SEED",
    "Q4_TYPES",
    "Event",
    "LevelInputs",
    "adjusted_levels",
    "combined_faults_spec",
    "compute_group",
    "group_events",
    "modal_capacity",
    "percentile_levels",
    "q4_design_levels",
    "q4_injection_rules",
    "q4_justification",
    "q4_levels_from_episodes",
]

PROPOSAL_REF = (
    "Research proposal (frozen), degradation benchmark table 'initial levels, to be adjusted with "
    "the real faults observed in December'; spec parameter table 'levels of the simulated faults "
    "s: those of the benchmark of the proposal; fixed in the protocol with the December faults' "
    "and spec §5 step 4"
)
PROPOSAL_INITIAL = "proposal_initial"
EMPIRICAL = "empirical"
DESIGN = "design"  # D-037 0: a design concretisation, not a proposal level
Q4_DESIGN_REF = "D-032 7; D-035 1, 6"
Q4_DESIGN_NOTE = (
    "the proposal gives no figures for anomalies; these are a design concretisation, "
    "declared as such"
)

Q1_CONSECUTIVE_CAP_STEPS = 24  # D-037 6: 120 min, the largest proposal level (not the q1 window)
Q2_CAP_HOURS = 6.0  # D-035 2d: q2 saturates at 6 h
Q3_CAP_MINUTES = 60.0  # D-035 3: q3 saturates at 60 min
Q4_OUT_OF_RANGE_MAX_K = 4  # D-035 6: with K <= 4 only out-of-range values are injected
Q4_OUT_OF_RANGE_SLOTS = (1, 2, 3, 4)  # slots above K or below 0 (D-035 1)
# D-036 m-2a: seed of the 50 % sign draw of the out-of-range injections (F = K + s or F = -s).
Q4_SIGN_SEED = 20261220

_MADRID = ZoneInfo("Europe/Madrid")
_LEVELS = (("mild", 0.25), ("median", 0.50), ("high", 0.75), ("extreme", 0.95))
_STEP_MIN = 5.0

MIN_EPISODES = 20  # D-032 9: below it, the initial levels (D-036 1)
# D-036 1 and 3: the proposal's initial levels.
Q1_RANDOM_LOSS_PERCENT: tuple[float, float, float, float] = (5, 10, 20, 40)
INITIAL_LEVELS: dict[str, tuple[float, float, float, float]] = {
    "q1_consecutive": (15, 30, 60, 120),  # minutes (3, 6, 12, 24 steps)
    "q2": (0.5, 1, 3, 6),  # hours
    "q3": (5, 15, 30, 60),  # minutes
}
Q3_EPISODE_MIN_AGE_MIN = 10.0  # a q3 episode step: publication in force older than 10 min
Q3_MIN_LEVEL_MIN = 5  # D-037 7: the proposal's lowest q3 level (the 10 min only defines episodes)
Q2_DESCRIPTIVE_PERCENTILE = 0.99  # descriptive only: p99 of the active unchanged runs (D-036 3)
Q4_TYPES = ("underground", "street", "pmr")  # spec: v is averaged by car-park type
_FITTING_RULE = (
    f">= {MIN_EPISODES} episodes, counted as events in time (runs of different series that "
    "overlap in time are one event; review 2026-12-19 B-1): p25/p50/p75/p95 of the event "
    "magnitudes (D-032 9, D-036 1), used only if strictly increasing; fewer events or levels "
    "not strictly increasing: the proposal's initial levels"
)
_Q4_FITTING_RULE = (
    f">= {MIN_EPISODES} episodes in the car-park type: p25/p50/p75/p95 of |dF|/K (D-032 7, D-036 "
    "4), used only if strictly increasing (review 2026-12-19 m-4 c); fewer episodes or levels not "
    "strictly increasing: design levels (source design, D-037 0), not proposal levels"
)
EPISODE_DEFINITION: dict[str, str] = {
    "event": (
        "q1 consecutive loss and q3: runs (maximal runs of empty grid steps; maximal runs of "
        "steps with the publication in force older than 10 min) of any main-analysis series whose "
        "half-open intervals [start, end) overlap strictly are one event; touching is not "
        "overlapping"
    ),
    "chaining": (
        "transitive: runs are sorted by start and each run that starts before the end of the "
        "current event joins it, so a long run of one series absorbs the runs of other series "
        "inside its interval (fewer events: conservative, it moves towards the proposal levels)"
    ),
    "intermittent_incident": (
        "an intermittent incident whose runs do not overlap counts as several events (the DNS "
        "outage of 16 Dec 2026 gives 3 q1 events); declared, not merged"
    ),
    "magnitude": "the largest (capped) magnitude of the runs of the event",
    "q4_unit": (
        "q4 episodes are counted per step (one per in-range step with q4 = 1, contiguous jump and "
        "dF != 0), not per event; n_distinct_instants is reported beside them"
    ),
    "ref": "review 2026-12-19 B-1 and m-4; precision of D-032 9",
}
# D-037 1 (B-2): combined faults = the 6 pairs of {q1 consecutive, q2, q3, q4} at the median level.
COMBINED_FAULT_SINGLES = ("q1_consecutive", "q2", "q3", "q4")
COMBINED_FAULTS: tuple[tuple[str, str], ...] = tuple(combinations(COMBINED_FAULT_SINGLES, 2))
COMBINED_FAULT_LEVEL = "median"
# Single-fault inputs per origin: q1 random, q1 consecutive, q2, q3, q4, four levels each.
N_SINGLE_FAULT_PERTURBATIONS = 5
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


def _named(values: tuple[float, ...]) -> dict[str, float]:
    return {name: value for (name, _), value in zip(_LEVELS, values, strict=True)}


def _strictly_increasing(levels: Mapping[str, float | None]) -> bool:
    values = [levels[name] for name, _ in _LEVELS]
    return all(a is not None and b is not None and a < b for a, b in pairwise(values))


def adjusted_levels(
    magnitudes: list[float], initial: tuple[float, float, float, float]
) -> tuple[str, dict[str, float | None]]:
    """``(source, levels)``: empirical p25/p50/p75/p95 with >= MIN_EPISODES episodes AND
    strictly increasing levels (review 2026-12-19 B-1), else the initial levels."""
    if len(magnitudes) >= MIN_EPISODES:
        empirical = percentile_levels(magnitudes)
        if _strictly_increasing(empirical):
            return EMPIRICAL, empirical
    return PROPOSAL_INITIAL, dict(_named(initial))


@dataclass(frozen=True)
class Event:
    """A fault event in time: the union of overlapping runs of one or more series (B-1)."""

    start: datetime
    end: datetime
    magnitude: float
    n_runs: int


def group_events(runs: list[tuple[datetime, datetime, float]]) -> list[Event]:
    """Group runs ``(start, end, magnitude)`` (half-open ``[start, end)``) into events.

    Runs whose intervals overlap (strictly: touching is not overlapping) are chained into one
    event, whatever their series; the event magnitude is the largest magnitude of its runs.
    Review 2026-12-19 B-1: a simultaneous outage of N series is one episode, not N.
    """
    events: list[Event] = []
    for start, end, mag in sorted(runs):
        if events and start < events[-1].end:
            last = events[-1]
            events[-1] = Event(
                last.start, max(last.end, end), max(last.magnitude, mag), last.n_runs + 1
            )
        else:
            events.append(Event(start, end, mag, 1))
    return events


def _event_fields(runs: list[tuple[datetime, datetime, float]]) -> dict[str, Any]:
    events = group_events(runs)
    return {
        "n_runs": len(runs),
        "n_episodes": len(events),
        "episode_unit": "event in time (overlapping runs of any series merged; B-1)",
        "max_series_per_event": max((e.n_runs for e in events), default=0),
    }


def _hole_runs_with_times(steps: list[GridStep]) -> list[tuple[datetime, datetime, int]]:
    """``(start, end, n_steps)`` of every maximal run of empty grid steps (same runs as
    :func:`carpark.quality.detectors.q1_hole_runs`), half-open in time."""
    runs: list[tuple[datetime, datetime, int]] = []
    start: datetime | None = None
    n = 0
    prev_end: datetime | None = None
    for step in steps:
        if step.is_empty:
            if start is None:
                start = step.grid_utc
            n += 1
            prev_end = step.grid_utc + GRID_STEP
        elif start is not None and prev_end is not None:
            runs.append((start, prev_end, n))
            start, n = None, 0
    if start is not None and prev_end is not None:
        runs.append((start, prev_end, n))
    return runs


def _q1_value(
    hole_runs: list[tuple[datetime, datetime, int]], cap_steps: int = Q1_CONSECUTIVE_CAP_STEPS
) -> dict[str, Any]:
    """q1: random loss (never fitted) and consecutive loss (adjusted with the hole events).

    The consecutive-loss magnitude is capped at 120 min (D-037 6), the largest proposal level;
    episodes are events in time (B-1), magnitude = the longest capped run of the event.
    """
    runs = [(a, b, min(n, cap_steps) * _STEP_MIN) for a, b, n in hole_runs]
    event_mags = [e.magnitude for e in group_events(runs)]
    initial = INITIAL_LEVELS["q1_consecutive"]
    source, lv_min = adjusted_levels(event_mags, initial)
    rejected = (
        percentile_levels(event_mags)
        if len(event_mags) >= MIN_EPISODES and source == PROPOSAL_INITIAL else None
    )
    return {
        "random_loss": {
            "source": PROPOSAL_INITIAL, "unit": "percent_of_steps",
            "levels": _named(Q1_RANDOM_LOSS_PERCENT), "fitting_rule": None,
        },
        "consecutive_loss": {
            "source": source, "unit": "minutes", **_event_fields(runs),
            "levels": lv_min,
            "empirical_levels_rejected": rejected,
            "levels_steps": {k: None if v is None else v / _STEP_MIN for k, v in lv_min.items()},
            "cap_minutes": cap_steps * _STEP_MIN,
            "cap_rule": (
                "episode magnitude capped at 120 min (24 steps), the largest proposal level, not "
                "at the q1 window (D-037 6, modifies D-032 9)"
            ),
            "n_runs_capped": sum(1 for _, _, n in hole_runs if n > cap_steps),
            "fitting_rule": _FITTING_RULE,
        },
    }


def q4_levels_from_episodes(
    magnitudes: list[float],
) -> tuple[str, dict[str, float | None] | None, dict[str, float | None] | None]:
    """``(source, levels, rejected)`` of q4 in one car-park type: empirical p25/p50/p75/p95 with
    >= MIN_EPISODES episodes AND strictly increasing levels; else design (``levels`` None, per
    series), with the rejected empirical levels when there were enough episodes (review m-4 c)."""
    if len(magnitudes) < MIN_EPISODES:
        return DESIGN, None, None
    empirical = percentile_levels(magnitudes)
    if _strictly_increasing(empirical):
        return EMPIRICAL, empirical, None
    return DESIGN, None, empirical


def _k_change_instants(steps: list[GridStep]) -> list[datetime]:
    """Grid instants of the first filled step with a K different from the previous filled one."""
    out: list[datetime] = []
    prev_k: int | None = None
    for step in steps:
        if step.is_empty or step.total is None or step.total <= 0:
            continue
        if prev_k is not None and step.total != prev_k:
            out.append(step.grid_utc)
        prev_k = step.total
    return out


def _q2_value(
    n_verified_series: int, verified_excluded: list[str], types: list[str]
) -> dict[str, Any]:
    """q2: the proposal's levels in every type; episodes are verified source failures only."""
    return {
        "source": PROPOSAL_INITIAL, "unit": "hours", "levels": _named(INITIAL_LEVELS["q2"]),
        "cap_hours": Q2_CAP_HOURS, "applies_to_types": types,
        "episode_definition": (
            "a q2 fault episode is only a verified source failure (as D-024); long unchanged "
            "runs are not faults (D-036 3)"
        ),
        # m-9: it counts series of the pool with a verified source failure, not episodes.
        "n_verified_source_failure_series_in_pool": n_verified_series,
        "verified_source_failure_series_excluded": verified_excluded,
        "fitting_rule": None,
    }


def _q2_descriptive(runs_by_guid: Mapping[str, list[float]], kind: str) -> dict[str, Any]:
    """Descriptive only (D-036 3): the p99 of the active runs and the runs above it."""
    active = sorted(m for runs in runs_by_guid.values() for m in runs if m > 0.0)
    entry: dict[str, Any] = {"n_series": len(runs_by_guid), "n_active_runs": len(active)}
    if kind == "pmr" or not active:
        return entry | {
            "p99_active_run_hours": None, "n_runs_above_p99": None, "n_runs_above_6h": None,
        }
    p99 = _percentile(active, Q2_DESCRIPTIVE_PERCENTILE)
    return entry | {
        "p99_active_run_hours": p99 / 60.0,
        "n_runs_above_p99": sum(1 for m in active if m > p99),
        "n_runs_above_6h": sum(1 for m in active if m > Q2_CAP_HOURS * 60.0),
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

    K >= 5: in-range levels 1, 2, ceil(K/2), K slots (the initial concretisation of the proposal's
    "several magnitudes relative to the capacity"; strictly increasing, within K).
    K <= 4: no in-range injection; only out-of-range values at 1, 2, 3 and 4 slots above K or
    below 0 (``q4_injection: out_of_range_only``, reason ``K<=4``). No duplicates are dropped.
    """
    if k <= Q4_OUT_OF_RANGE_MAX_K:
        return {
            "K_modal": k,
            "q4_injection": "out_of_range_only",
            "reason": f"K<={Q4_OUT_OF_RANGE_MAX_K}",
            "levels": None,
            "out_of_range_slots": _named(Q4_OUT_OF_RANGE_SLOTS),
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


def q4_injection_rules() -> dict[str, Any]:
    """Injection rules of the q4 benchmark declared in the protocol (D-036 m-1, m-2a, m-2b)."""
    return {
        "out_of_range_sign": {
            "rule": "F = K + s or F = -s (s slots outside [0, K]), each with probability 1/2",
            "probability_above_K": 0.5,
            "sign_seed": Q4_SIGN_SEED,
        },
        "in_range_unreachable": {
            "rule": (
                "if F_current +/- s is not reachable inside [0, K], clip the injected value to "
                "[0, K] and record the realised magnitude |F_injected - F_current|"
            ),
            "record_realised_magnitude": True,
        },
        "k_le_4_all_q4_one": (
            f"in series with K <= {Q4_OUT_OF_RANGE_MAX_K} the four out-of-range injections "
            "(1, 2, 3, 4 slots) all give q4 = 1: v_{m,4}(1) is the mean of the four intensities; "
            "in the PMR the segment q4 in (0, 1) of the curve comes only from the PMR with K >= 5 "
            "(series_for_q4_below_one)"
        ),
    }


def q4_justification() -> dict[str, str]:
    """Why q4 is empirical where possible, design elsewhere; the circularity (D-036 4, D-037 0)."""
    return {
        "why_empirical_q4_not_q2": (
            "A step with q4 = 1 is an anomaly by definition of the detector, whereas an "
            "unchanged run above the p99 is not a freeze. The proposal gives no figures for "
            "anomalies ('several magnitudes relative to the capacity'), so q4 is empirical where "
            ">= 20 episodes exist in a car-park type (underground in December) and a design "
            "concretisation elsewhere (street, PMR): 1, 2, ceil(K/2) and K slots per series, "
            "K <= 4 out of range only (D-032 7; D-035 1, 6), declared as design (source: design), "
            "never as a proposal level. q2 uses the proposal's levels because no verified freeze "
            "exists in the main analysis."
        ),
        "circularity": (
            "The q4 maximum is the p99 of the raw scores of the same population, so about 1 % of "
            "the scored steps are q4 = 1 episodes by construction: reaching 20 episodes is not "
            "independent evidence of faults."
        ),
    }


def combined_faults_spec() -> dict[str, Any]:
    """Registrable specification of the combined faults and their interaction (D-037 1, B-2).

    The proposal's benchmark table leaves "simultaneous faults" to the protocol; the spec (§5,
    additivity) compares the measured extra loss of a combination with the sum of the single
    ones and, if the interaction is large, tests the "maximum" variant of D in the ablation.
    """
    return {
        "pairs": [list(p) for p in COMBINED_FAULTS],
        "level": COMBINED_FAULT_LEVEL,
        "level_note": (
            "each perturbation of the pair at its own median level (the same per-type, per-series "
            "median as the single fault: q4 by type, design levels per series where design)"
        ),
        "origins": "the same origins as the single faults (benchmark_origins)",
        "interaction": {
            "definition": (
                "I = v_pair - (v_a + v_b), per model and car-park type, from the same paired "
                "loss differences as the single faults (same origin, same Y)"
            ),
            "confidence_interval": (
                "95 % block bootstrap, the same blocks as the profiles v (whole local days)"
            ),
            **additivity_declaration(),
            "consequence": (
                "if any check is large, the 'maximum' variant of D (max instead of sum over the "
                "faults) enters the ablation; registered here, not chosen a posteriori (spec §5)"
            ),
        },
        "q1_q3_overlap": (
            "q1 consecutive loss and q3 delay overlap by construction (a hole also ages the data "
            "in force), so the pair (q1_consecutive, q3) measures an overlap, not two independent "
            "faults; declared, not removed"
        ),
        "ref": (
            "D-037 1; D-038 2-3; proposal benchmark table 'simultaneous faults'; spec §5 "
            "additivity"
        ),
    }


def _origins_declaration(
    steps_by_guid: Mapping[str, list[GridStep]], pooled: list[str]
) -> dict[str, Any]:
    """The origin rule (D-037 3), its input count per origin and its count over the data range."""
    instants = [s.grid_utc for g in pooled for s in steps_by_guid[g]]
    n_origins = (
        len(benchmark_origins(min(instants), max(instants) + GRID_STEP)) if instants else 0
    )
    n_single = N_SINGLE_FAULT_PERTURBATIONS * len(_LEVELS)
    return origins_rule() | {
        "n_single_fault_inputs_per_origin": n_single,
        "n_combined_fault_inputs_per_origin": len(COMBINED_FAULTS),
        "n_perturbed_inputs_per_origin": n_single + len(COMBINED_FAULTS),
        "n_origins_per_series_in_data_range": n_origins,
        "inputs_note": (
            "per origin, series and model: one forecast with the real input (the replay's own, "
            "same context) and one per perturbed input; one forecast covers every horizon"
        ),
    }


def _q3_episodes(
    ages: list[float | None], instants: list[datetime]
) -> tuple[list[tuple[datetime, datetime, float]], int]:
    """``(start, end, maximum age)`` of every maximal run of instants older than 10 min (half-open
    in time, one grid step per instant); and the number of instants without publication."""
    episodes: list[tuple[datetime, datetime, float]] = []
    current: float | None = None
    start: datetime | None = None
    end: datetime | None = None
    n_without = 0
    for age, t in zip(ages, instants, strict=True):
        if age is None:
            n_without += 1
        if age is not None and age > Q3_EPISODE_MIN_AGE_MIN:
            if current is None:
                current, start = age, t
            else:
                current = max(current, age)
            end = t + GRID_STEP
            continue
        if current is not None and start is not None and end is not None:
            episodes.append((start, end, current))
            current = None
    if current is not None and start is not None and end is not None:
        episodes.append((start, end, current))
    return episodes, n_without


def _new_q4_bucket() -> dict[str, Any]:
    return {
        "magnitudes": [], "n_small_k": 0, "n_out_of_range": 0, "series": [], "instants": set(),
    }


def compute_group(
    steps_by_guid: Mapping[str, list[GridStep]],
    observations_by_guid: Mapping[str, list[Observation]],
    inputs: LevelInputs,
    *,
    provisional: bool = True,
    include_guids: set[str] | None = None,
) -> dict[str, Any]:
    """Build the protocol JSON for the benchmark levels (see the module docstring)."""
    q1_window_steps = max(1, inputs.q1_window_min * 60 // int(GRID_STEP.total_seconds()))
    step_values: dict[str, list[float]] = {"q1": [], "q2": [], "q3": []}
    q4_positive_magnitudes: list[float] = []
    q4_outputs_scored: list[float] = []
    n_q4_positive = 0
    n_q4_out_of_range = 0
    n_excluded = 0
    q2_no_window: list[str] = []
    days: set[date] = set()

    hole_runs: list[tuple[datetime, datetime, int]] = []
    k_changes: list[datetime] = []
    data_start: datetime | None = None
    q2_runs_by_guid: dict[str, list[float]] = {}
    q2_series_by_type: dict[str, list[str]] = {}
    q3_runs: list[tuple[datetime, datetime, float]] = []
    q3_without_publication = 0
    q4_by_type: dict[str, dict[str, Any]] = {
        t: _new_q4_bucket() for t in Q4_TYPES
    }
    for guid in sorted(steps_by_guid):
        if include_guids is not None and guid not in include_guids:
            n_excluded += 1
            continue
        steps = steps_by_guid[guid]
        days.update(s.grid_utc.astimezone(_MADRID).date() for s in steps)
        if steps:
            first = min(s.grid_utc for s in steps)
            data_start = first if data_start is None else min(data_start, first)
        k_changes.extend(_k_change_instants(steps))  # review M-1: boundary cases of clean reuse

        # q1: runs of holes (consecutive loss episodes; capped at the window below).
        step_values["q1"].extend(q1_absence_series(steps, window_min=inputs.q1_window_min))
        hole_runs.extend(_hole_runs_with_times(steps))

        # q2: unchanged runs in the activity window, holidays excluded (descriptive only).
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
        episodes, n_without = _q3_episodes(
            q3_age_minutes_series(observations, instants), instants
        )
        q3_runs.extend(episodes)  # uncapped here; capped at Q3_CAP_MINUTES below
        q3_without_publication += n_without

        # q4: q4 = 1 in range, contiguous non-zero jump; per car-park type.
        bucket = q4_by_type.setdefault(kind, _new_q4_bucket())
        bucket["series"].append(guid)
        k_modal = modal_capacity(steps)
        small_k = k_modal is not None and k_modal <= Q4_OUT_OF_RANGE_MAX_K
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
                    bucket["instants"].add(step.grid_utc)
                    bucket["n_small_k"] += int(small_k)  # m-5: declared, not removed

    pooled = [g for g in sorted(steps_by_guid) if include_guids is None or g in include_guids]
    verified_in_pool = [g for g in pooled if g in VERIFIED_SOURCE_FAILURE_GUIDS]
    verified_excluded = sorted(
        g for g in steps_by_guid if g in VERIFIED_SOURCE_FAILURE_GUIDS and g not in pooled
    )
    all_types = sorted(set(Q4_TYPES) | set(q2_series_by_type))
    q3_capped = [(a, b, min(age, Q3_CAP_MINUTES)) for a, b, age in q3_runs]
    q3_event_mags = [e.magnitude for e in group_events(q3_capped)]
    q3_source, q3_levels = adjusted_levels(q3_event_mags, INITIAL_LEVELS["q3"])
    value: dict[str, Any] = {
        "q1": _q1_value(hole_runs),
        "q2": _q2_value(len(verified_in_pool), verified_excluded, all_types),
        "q3": {
            "source": q3_source, **_event_fields(q3_capped), "unit": "minutes",
            "levels": q3_levels, "cap_minutes": Q3_CAP_MINUTES,
            "empirical_levels_rejected": (
                percentile_levels(q3_event_mags)
                if len(q3_event_mags) >= MIN_EPISODES and q3_source == PROPOSAL_INITIAL
                else None
            ),
            "n_runs_capped": sum(1 for _, _, age in q3_runs if age > Q3_CAP_MINUTES),
            "fitting_rule": _FITTING_RULE,
            # D-037 7: the minimum is the proposal's 5 min; the 10 min defines episodes only.
            "minimum_level_minutes": Q3_MIN_LEVEL_MIN,
            "episode_threshold_minutes": Q3_EPISODE_MIN_AGE_MIN,
            "episode_threshold_note": (
                f"the {Q3_EPISODE_MIN_AGE_MIN:g}-min threshold only defines what a real q3 "
                "episode is (two missed publications), not the lowest injectable level; if the "
                f"levels are ever fitted with >= {MIN_EPISODES} episodes, every fitted level is "
                f"> {Q3_EPISODE_MIN_AGE_MIN:g} min by construction (D-037 7)"
            ),
        },
        "q4": {},
        "q4_injection_rules": q4_injection_rules(),
        "q4_justification": q4_justification(),
        "combined_faults": combined_faults_spec(),
        "benchmark_origins": _origins_declaration(steps_by_guid, pooled),
        "v_estimation": v_estimation_declaration(),
        "clean_forecast_reuse": clean_reuse_declaration(
            data_start_utc=data_start,
            # the same hole events as q1 (B-1), uncapped
            empty_events=[
                (e.start, e.end)
                for e in group_events([(a, b, float(n)) for a, b, n in hole_runs])
            ],
            k_change_utc=sorted(set(k_changes)),
        ),
        "episode_definition": dict(EPISODE_DEFINITION),
        "quantile_tails": residual_contract_declaration(),
    }
    for kind in sorted(q4_by_type):
        bucket = q4_by_type[kind]
        mags: list[float] = bucket["magnitudes"]
        k_by_series = {g: modal_capacity(steps_by_guid[g]) for g in bucket["series"]}
        small_k_series = sorted(
            g for g, k in k_by_series.items() if k is not None and k <= Q4_OUT_OF_RANGE_MAX_K
        )
        entry: dict[str, Any] = {
            "n_episodes": len(mags),
            # B-1 (review 2026-12-19): how many distinct grid instants the episodes fall on
            # (descriptive; the q4 rule counts steps, not events).
            "n_distinct_instants": len(bucket["instants"]),
            # m-5: episodes of series with K <= 4 (no in-range injection) enter the pool; counted.
            "n_episodes_from_small_k_series": bucket["n_small_k"],
            "n_out_of_range": bucket["n_out_of_range"],
            "n_series": len(bucket["series"]),
            # D-035 6: every series with K <= 4 gets out-of-range injections only.
            "series_out_of_range_only": small_k_series,
            # m-1: the q4 in (0, 1) segment comes only from the series with K >= 5.
            "series_for_q4_below_one": sorted(
                g for g, k in k_by_series.items() if k is not None and k > Q4_OUT_OF_RANGE_MAX_K
            ),
            "k_rule": _K_RULE,
            "fitting_rule": _Q4_FITTING_RULE,
        }
        q4_source, q4_levels, q4_rejected = q4_levels_from_episodes(mags)
        entry["empirical_levels_rejected"] = q4_rejected
        if q4_source == EMPIRICAL:
            entry |= {
                "source": EMPIRICAL, "unit": "abs_dF_over_K",
                "levels": q4_levels,
                "levels_by_series": (
                    {g: q4_design_levels(k_by_series[g] or 0) for g in small_k_series}
                    if small_k_series else None
                ),
            }
        else:
            entry |= {
                "source": DESIGN, "unit": "slots", "levels": None,
                "design_ref": Q4_DESIGN_REF,
                "design_note": Q4_DESIGN_NOTE,
                "design_rule": (
                    "1, 2, ceil(K/2), K slots per series (D-032 7); K <= 4: out of range only, "
                    "1-4 slots above K or below 0 (D-035 1, 6)"
                ),
                "levels_by_series": {
                    g: None if k is None else q4_design_levels(k)
                    for g, k in k_by_series.items()
                },
            }
        value["q4"][kind] = entry
    # m-9: the q4 level units differ between types (v is per type, so nothing is mixed).
    value["q4_units_by_type"] = {kind: value["q4"][kind]["unit"] for kind in sorted(value["q4"])}
    value["q4_units_note"] = (
        "q4 levels are per car-park type: |dF|/K where empirical (underground in December), "
        "slots where design (street, PMR; a level of K slots is |dF|/K = 1); v_{m,4} is estimated "
        "per type, so the units are never mixed (m-9)"
    )

    q2_by_type = {
        kind: _q2_descriptive(
            {
                g: q2_runs_by_guid[g]
                for g in q2_series_by_type.get(kind, [])
                if g in q2_runs_by_guid
            },
            kind,
        )
        for kind in all_types
    }
    unverified_used = sorted(d.isoformat() for d in inputs.unverified_holidays if d in days)
    return {
        "value": value,
        "proposal_ref": PROPOSAL_REF,
        "justification": (
            "D-036 1-4, D-037. Levels s (mild/median/high/extreme) = the initial levels of the "
            "research proposal (proposal_ref), adjusted only with real fault episodes of the "
            "main-analysis series of the cut development period, defined before counting (D-032 "
            f"7-9): with at least {MIN_EPISODES} episodes the levels are p25/p50/p75/p95 of their "
            "magnitudes (source empirical) if strictly increasing, else the initial levels "
            "(source proposal_initial); for q1 consecutive loss and q3 the episodes are events in "
            "time, overlapping runs of any series merged, magnitude = the largest of the event "
            "(review 2026-12-19 B-1). "
            "q1 random loss 5/10/20/40 % of the steps: never fitted. q1 consecutive loss "
            "15/30/60/120 min (3/6/12/24 steps): episodes = maximal runs of empty grid steps, "
            f"magnitude capped at {Q1_CONSECUTIVE_CAP_STEPS} steps (120 min, D-037 6); 60 and "
            "120 min give q1 = 1 at emission (the spec admits it). q2 0.5/1/3/6 h in every "
            "car-park type: a q2 episode is only a verified "
            "source failure; the verified failures (D-024) are excluded series, so December has "
            "none in the main analysis; the long unchanged runs above the p99 are kept as a "
            "description only. q3 5/15/30/60 min: episodes = maximal runs of steps whose "
            "publication in force at the emission instant s + "
            f"{int(inputs.emission_offset.total_seconds())} s is older than "
            f"{Q3_EPISODE_MIN_AGE_MIN:g} min, maximum age capped at {Q3_CAP_MINUTES:g} min "
            "(D-035 3); a hole of two steps or more also gives such an age, so a q3 episode may "
            "be an absence (q1); minimum level 5 min, the 10 min only defines an episode (D-037 "
            "7). q4 per car-park type: in-range steps with q4 = 1, contiguous jump and dF != 0, "
            "magnitude |dF|/K, empirical where >= 20 episodes; elsewhere a design concretisation "
            "(source design, D-037 0): 1, 2, ceil(K/2), K slots per series; K <= 4 out of range "
            "only (D-035 1, 6); injection rules in q4_injection_rules, units in "
            "q4_units_by_type. Combined faults: the 6 pairs of combined_faults at the median "
            "level (D-037 1). Origins: benchmark_origins (D-037 3). The map s -> q is obtained "
            "in the degradation benchmark by running the detectors on the perturbed input "
            "(spec §5)."
        ),
        "components": {
            "n_excluded_from_pool": n_excluded,
            **{q: {"n_values": len(v)} for q, v in step_values.items()},
            "q4": {"n_values": len(q4_positive_magnitudes)},
            "q1_window_min": inputs.q1_window_min,
            "q1_window_steps": q1_window_steps,
            "q1_consecutive_cap_steps": Q1_CONSECUTIVE_CAP_STEPS,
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
                    "Description only, not benchmark levels (D-032 9, D-036 3)."
                ),
                "q2_unchanged_runs_by_type": {
                    "note": (
                        "Active unchanged runs per car-park type and their p99: the tail of "
                        "normal quietness, not fault episodes (D-036 3)."
                    ),
                    **q2_by_type,
                },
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
