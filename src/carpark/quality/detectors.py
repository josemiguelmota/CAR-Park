"""Data-quality detectors q1-q6 (spec § "Vector de calidad q").

Each detector maps a section's data at the query instant t to a value in [0, 1] (0 = no problem,
1 = worst), using only information available at t (causality, rule 2; D-022: available means
``fetched_utc <= t``, and the observation instant is ``last_modified``). q1-q4 enter the
degradation term D; q5 and q6 are reported and used only for abstention (spec). The detectors are
pure functions so they can be tested in isolation; the database is never touched here.

What each detector is computed on (D-025 as extended by D-032):

====  ===============================  ==========================================================
q     computed on                      why
====  ===============================  ==========================================================
q1    grid (+ capture log at t)        holes of the series the model sees
q2    grid                             unchanged runs of the model's series, in activity hours
q3    publication in force at t        age of the published datum: t - ``last_modified``
q4    grid                             jump between contiguous, filled, in-range steps
q5    publication in force at t        snapshot published at t
q6    publication in force at t        sensor state at the ``snapshot_id`` published at t
====  ===============================  ==========================================================

"Grid" is the causal 5-minute series (``carpark.data.grid.build_series_steps``); "publication in
force at t" is ``CausalReader.latest(sec, t)``. Each of q1-q4 has a single implementation here; the
``*_series`` functions return, in one pass, what the detector gives at every step (used by the
protocol; no other module re-implements a detector).

Five parameters are left to the protocol. Two are registered in the protocol (D-052) with the
values below:

* q1 absence window: 60 minutes ("last hour", 12 grid steps of the view at emission);
* q4 minimum history: 3 distinct previous local days with a jump at that hour (D-020, D-032 11).

Three are still PROVISIONAL here (their protocol values are set by ``run_protocol``):

* q2 per-series activity hours;
* q4 anomaly-score cap;
* q6 stuck-slot criterion.

They are collected in :class:`QualityConfig`; :func:`compute_quality` refuses to run with the
PROVISIONAL defaults unless the caller passes ``accept_provisional=True`` (and then records which
parameters were provisional and warns once per session), so a call from the protocol makes the
unfixed values obvious.
"""
from __future__ import annotations

import statistics
import warnings
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from itertools import pairwise
from zoneinfo import ZoneInfo

from carpark.data.calendar import CalendarEntry
from carpark.data.grid import GRID_STEP, GridStep
from carpark.data.reader import ItemEventRecord, Observation

__all__ = [
    "Q1_WINDOW_MIN",
    "Q2_ACTIVITY_HOURS_PROVISIONAL",
    "Q4_MAX_SCORE_PROVISIONAL",
    "Q4_MIN_HISTORY_DAYS",
    "Q6_STUCK_MIN_PROVISIONAL",
    "QualityConfig",
    "QualityVector",
    "compute_quality",
    "holiday_days",
    "q1_absence",
    "q1_absence_series",
    "q1_hole_runs",
    "q2_active_mask",
    "q2_frozen",
    "q2_frozen_runs",
    "q2_frozen_series",
    "q3_age_minutes_series",
    "q3_delay",
    "q3_delay_series",
    "q4_anomaly",
    "q4_anomaly_series",
    "q4_jump_magnitudes",
    "q4_robust_score",
    "q4_robust_scores",
    "q5_incoherence",
    "q6_invalid",
    "q6_state2",
    "q6_stuck",
]

_MADRID = ZoneInfo("Europe/Madrid")

# -- Parameters registered in the protocol (D-052) -------------------------------------
Q1_WINDOW_MIN = 60  # "last hour" window for q1, in minutes; registered in the protocol (D-052).
# Minimum number of DISTINCT previous local days with at least one admissible jump at that local
# hour before q4 scores (D-020 "3 days"; D-032 11). Days, not jumps. Registered in the protocol
# (D-052).
Q4_MIN_HISTORY_DAYS = 3

# -- PROVISIONAL parameters (values fixed by the protocol run) ---------------------------
Q2_ACTIVITY_HOURS_PROVISIONAL = (8, 22)  # [start, end) local Madrid hours, same for every series.
Q4_MAX_SCORE_PROVISIONAL = 10.0  # robust-score divisor for q4.
Q6_STUCK_MIN_PROVISIONAL = 180.0  # minutes a slot must be unchanged to count as "stuck".

# Fixed by the specification (not protocol parameters).
_Q2_MAX_HOURS = 6.0  # q2 normalises the frozen duration by 6 hours.
_Q3_MAX_MIN = 60.0  # q3 normalises the data age by 60 minutes.
_HOLIDAY_CATEGORIES = frozenset({"holiday", "local_holiday"})

_PROVISIONAL_WARNED = False


@dataclass(frozen=True)
class QualityConfig:
    """Protocol-tunable quality parameters (q1 window and q4 history registered, D-052)."""

    q1_window_min: int
    q2_activity_hours: tuple[int, int]
    q4_max_score: float
    q4_min_history_days: int
    q6_stuck_min: float
    provisional_params: frozenset[str] = frozenset()

    @classmethod
    def provisional(cls) -> QualityConfig:
        """Return the defaults; q2 hours, q4 cap and q6 criterion are flagged PROVISIONAL.

        The q1 window and the q4 minimum history are registered (D-052) and not flagged.
        """
        return cls(
            q1_window_min=Q1_WINDOW_MIN,
            q2_activity_hours=Q2_ACTIVITY_HOURS_PROVISIONAL,
            q4_max_score=Q4_MAX_SCORE_PROVISIONAL,
            q4_min_history_days=Q4_MIN_HISTORY_DAYS,
            q6_stuck_min=Q6_STUCK_MIN_PROVISIONAL,
            provisional_params=frozenset(
                {
                    "q2_activity_hours",
                    "q4_max_score",
                    "q6_stuck_min",
                }
            ),
        )


@dataclass(frozen=True)
class QualityVector:
    """The quality vector at an instant, with provenance (spec § "Vector de calidad q")."""

    q1: float
    q2: float
    q3: float
    q4: float
    q5: float
    q6: float
    q6_state2: float = 0.0  # q6 component: fraction of sensors in state 2 (provenance)
    q6_stuck: float = 0.0  # q6 component: fraction of free sensors stuck >= stuck_min (provenance)
    provisional_params: frozenset[str] = frozenset()
    unverified_calendar_days: tuple[date, ...] = ()

    def in_d(self) -> tuple[float, float, float, float]:
        """Return the components that enter the degradation term D: (q1, q2, q3, q4)."""
        return (self.q1, self.q2, self.q3, self.q4)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _local(dt: datetime) -> datetime:
    return dt.astimezone(_MADRID)


def _validate_activity_hours(activity_hours: tuple[int, int]) -> tuple[int, int]:
    start, end = activity_hours
    if not (0 <= start <= 23 and 0 <= end <= 24 and start != end):
        raise ValueError(
            f"invalid activity window {activity_hours!r}: need 0 <= open <= 23, "
            "0 <= close <= 24 and open != close"
        )
    return start, end


def _is_active(dt: datetime, activity_hours: tuple[int, int], holidays: frozenset[date]) -> bool:
    """Whether a grid instant is within a series's activity (local hours, not a holiday).

    ``activity_hours = (open, close)`` in local Madrid wall-clock hours (DST-aware through
    :mod:`zoneinfo`). ``open < close``: ``[open, close)``. ``open > close`` (D-036 2, a window that
    crosses midnight): ``[open, 24) U [0, close)``. Holidays are judged by the LOCAL calendar date
    of the step: the part of a crossing window after 00:00 belongs to the new local day, so the
    early hours of a holiday are inactive and those after a holiday are active (spec q2, D-018).
    """
    start, end = _validate_activity_hours(activity_hours)
    local = _local(dt)
    if local.date() in holidays:
        return False
    hour = local.hour
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end


def holiday_days(calendar: list[CalendarEntry] | None) -> tuple[frozenset[date], frozenset[date]]:
    """Return (all holiday days, unverified holiday days) from the calendar (D-018)."""
    if not calendar:
        return frozenset(), frozenset()
    holidays = {e.day for e in calendar if e.category in _HOLIDAY_CATEGORIES}
    unverified = {
        e.day for e in calendar if e.category in _HOLIDAY_CATEGORIES and not e.verified
    }
    return frozenset(holidays), frozenset(unverified)


def _last_valid(steps: list[GridStep]) -> GridStep | None:
    for step in reversed(steps):
        if not step.is_empty:
            return step
    return None


def _observation_as_step(obs: Observation) -> GridStep:
    """Build a :class:`GridStep` view of an :class:`Observation` for q3/q5/q6 reuse.

    q3/q5/q6/q6_stuck describe the publication currently in force at ``t`` (D-022, the value
    :func:`carpark.data.CausalReader.latest` returns), not the grid's last filled step. In the
    normal case the two coincide; in a stale republish (an old ``Last-Modified`` arriving with a
    fresh ``fetched_utc``) they diverge, and the detector must follow the current publication
    rather than any grid step. ``grid_utc`` is set to the observation's ``last_modified`` purely
    as a placeholder (q5/q6 do not read it; q3 reads ``last_modified`` directly from the
    published observation via :func:`compute_quality`).
    """
    k = obs.total
    f = obs.free
    out_of_range = k is None or f is None or k <= 0 or f < 0 or f > k
    y = (f / k) if (k is not None and f is not None and k > 0) else None
    return GridStep(
        grid_utc=obs.last_modified,
        last_modified=obs.last_modified,
        fetched_utc=obs.fetched_utc,
        total=k,
        free=f,
        y=y,
        inferred=obs.inferred,
        out_of_range=out_of_range,
        is_empty=False,
        n_obs=1,
        snapshot_id=obs.snapshot_id,
        n_items=obs.n_items,
        n_items_free=obs.n_items_free,
        n_items_other=obs.n_items_other,
    )


# --------------------------------------------------------------------------------------
# q1: absence of observations
# --------------------------------------------------------------------------------------
def q1_absence(steps: list[GridStep], *, window_min: int) -> float:
    """Fraction of empty steps in the last ``window_min`` minutes (spec q1; enters D).

    ``window_min`` is registered in the protocol as 60 min (D-052). Direct fraction in [0, 1].
    """
    if not steps:
        return 0.0
    n = _q1_window_steps(window_min)
    window = steps[-n:]
    empties = sum(1 for s in window if s.is_empty)
    return empties / len(window)


def _q1_window_steps(window_min: int) -> int:
    return max(1, window_min // int(GRID_STEP.total_seconds() // 60))


def q1_absence_series(steps: list[GridStep], *, window_min: int) -> list[float]:
    """``q1_absence`` at every step of ``steps``, each on its own grid prefix, in one pass."""
    n = _q1_window_steps(window_min)
    out: list[float] = []
    empties = 0
    for i, step in enumerate(steps):
        empties += step.is_empty
        if i >= n:
            empties -= steps[i - n].is_empty
        out.append(empties / min(i + 1, n))
    return out


def q1_hole_runs(steps: list[GridStep]) -> list[int]:
    """Length, in steps, of every maximal run of consecutive empty grid steps (q1 episodes).

    The episodes of q1 behind the benchmark levels (D-032 9); q1 itself is the fraction of empty
    steps in the window.
    """
    runs: list[int] = []
    current = 0
    for step in steps:
        if step.is_empty:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    if current:
        runs.append(current)
    return runs


# --------------------------------------------------------------------------------------
# q2: frozen counter
# --------------------------------------------------------------------------------------
def q2_frozen(
    steps: list[GridStep],
    *,
    activity_hours: tuple[int, int],
    holidays: frozenset[date] = frozenset(),
) -> float:
    """In-activity time the aggregate has not changed, over 6 h, capped at 1 (spec q2; enters D).

    Only steps inside the series's activity (local hours ``activity_hours``, excluding calendar
    holidays, D-018) count, so night and public-holiday low-occupancy periods do not trigger q2.
    ``activity_hours`` may cross midnight (``open > close``, D-036 2); it is PROVISIONAL (protocol
    2026-12-20).
    """
    if not steps:
        return 0.0
    current = steps[-1]
    if current.is_empty or current.free is None:
        return 0.0
    if not _is_active(current.grid_utc, activity_hours, holidays):
        return 0.0
    minutes = 0.0
    for step in reversed(steps):
        if step.is_empty or step.free is None or step.free != current.free:
            break  # a change or a gap ends the frozen run
        if _is_active(step.grid_utc, activity_hours, holidays):
            minutes += GRID_STEP.total_seconds() / 60.0
    return min(minutes / (_Q2_MAX_HOURS * 60.0), 1.0)


def q2_frozen_series(
    steps: list[GridStep],
    *,
    activity_hours: tuple[int, int],
    holidays: frozenset[date] = frozenset(),
) -> list[float]:
    """``q2_frozen`` at every step of ``steps``, each on its own grid prefix, in one pass.

    Same rule as the detector: the run of consecutive filled steps with the current ``free``
    includes the current step, is ended only by a change or a hole, and accumulates only its
    active steps; q2 is 0 at an inactive or empty current step.
    """
    return [
        min(minutes / (_Q2_MAX_HOURS * 60.0), 1.0) if scored else 0.0
        for minutes, scored, _ in _q2_scan(steps, activity_hours, holidays)
    ]


def _q2_scan(
    steps: list[GridStep], activity_hours: tuple[int, int], holidays: frozenset[date]
) -> list[tuple[float, bool, bool]]:
    """One pass of the q2 rule: per step ``(active minutes of the run so far, scored, run ends)``.

    A run is a maximal sequence of consecutive filled steps with the same ``free``; it accumulates
    only its active steps (activity hours, not a holiday). ``scored`` is False at an empty or
    inactive step (q2 = 0 there); ``run ends`` marks the last step of a run.
    """
    out: list[tuple[float, bool, bool]] = []
    step_min = GRID_STEP.total_seconds() / 60.0
    minutes = 0.0
    prev: GridStep | None = None
    for i, step in enumerate(steps):
        if step.is_empty or step.free is None:
            out.append((0.0, False, False))
            minutes = 0.0
            prev = step
            continue
        active = _is_active(step.grid_utc, activity_hours, holidays)
        continues = prev is not None and not prev.is_empty and prev.free == step.free
        if not continues:
            minutes = 0.0
        if active:
            minutes += step_min
        nxt = steps[i + 1] if i + 1 < len(steps) else None
        ends = nxt is None or nxt.is_empty or nxt.free is None or nxt.free != step.free
        out.append((minutes, active, ends))
        prev = step
    return out


def q2_active_mask(
    steps: list[GridStep],
    *,
    activity_hours: tuple[int, int],
    holidays: frozenset[date] = frozenset(),
) -> list[bool]:
    """Whether q2 is scored at each step: filled, within the activity window, not a holiday.

    Same rule as :func:`q2_frozen_series` (the steps where q2 can be > 0); used by the protocol
    diagnostics of the q2 load per car-park type (D-037 2).
    """
    return [scored for _, scored, _ in _q2_scan(steps, activity_hours, holidays)]


def q2_frozen_runs(
    steps: list[GridStep],
    *,
    activity_hours: tuple[int, int],
    holidays: frozenset[date] = frozenset(),
) -> list[float]:
    """Active minutes of every maximal unchanged run, uncapped (q2 episodes, D-032 9).

    Same rule as :func:`q2_frozen_series` (a run ends at a change or a hole and accumulates only its
    active steps); a run entirely outside the activity hours has 0 active minutes.
    """
    return [m for m, _, ends in _q2_scan(steps, activity_hours, holidays) if ends]


# --------------------------------------------------------------------------------------
# q3: update delay
# --------------------------------------------------------------------------------------
def q3_delay(steps: list[GridStep], now: datetime) -> float:
    """Age of the publication in force (now - Last-Modified) over 60 min, capped at 1 (spec q3; D).

    "Publication in force" is :func:`carpark.data.CausalReader.latest` at ``now`` (D-022). In the
    normal case it coincides with the grid's last filled step; in a stale republish it does not
    and the detector follows the current publication (see :func:`compute_quality`). This helper
    operates on ``steps`` and is kept for callers that have only the grid; prefer passing the
    published :class:`Observation` into :func:`compute_quality`. If there is no valid observation
    the data is maximally stale: q3 = 1.
    """
    latest = _last_valid(steps)
    if latest is None or latest.last_modified is None:
        return 1.0
    return _q3_from_lm(now, latest.last_modified)


def _q3_from_lm(now: datetime, last_modified: datetime) -> float:
    age_min = (now.astimezone(last_modified.tzinfo) - last_modified).total_seconds() / 60.0
    return min(max(age_min, 0.0) / _Q3_MAX_MIN, 1.0)


def q3_delay_series(
    observations: Sequence[Observation], instants: Sequence[datetime]
) -> list[float]:
    """q3 of the publication in force at each instant (spec q3; D-022, D-025, D-032 table).

    ``observations`` is one section's :meth:`carpark.data.CausalReader.observations` at a cutoff
    no earlier than the last instant (publication order: increasing ``fetched_utc``). At each
    instant ``t`` the publication in force is the last one with ``fetched_utc <= t`` and
    ``last_modified <= t`` -- what ``reader.latest(sec, t)`` returns -- and q3 is computed from its
    ``last_modified`` exactly as :func:`compute_quality` does with ``published``; 1 if there is
    none. Used by the protocol to evaluate q3 at the emission instants (D-030).
    """
    return [
        1.0 if age is None else min(max(age, 0.0) / _Q3_MAX_MIN, 1.0)
        for age in q3_age_minutes_series(observations, instants)
    ]


def q3_age_minutes_series(
    observations: Sequence[Observation], instants: Sequence[datetime]
) -> list[float | None]:
    """Uncapped age ``t - last_modified`` (minutes) of the publication in force at each instant.

    The quantity q3 normalises (q3 = min(max(age, 0) / 60, 1)); ``None`` if no publication is in
    force. Same publication-in-force rule as :func:`q3_delay_series` (D-022); used for the q3
    episodes of the benchmark levels (D-032 9).
    """
    fetched = [o.fetched_utc for o in observations]
    if any(b < a for a, b in pairwise(fetched)):
        raise ValueError("observations must be in publication order (increasing fetched_utc)")
    out: list[float | None] = []
    for t in instants:
        j = bisect_right(fetched, t) - 1
        while j >= 0 and observations[j].last_modified > t:
            j -= 1
        if j < 0:
            out.append(None)
        else:
            lm = observations[j].last_modified
            out.append((t.astimezone(lm.tzinfo) - lm).total_seconds() / 60.0)
    return out


# --------------------------------------------------------------------------------------
# q4: anomalous values
# --------------------------------------------------------------------------------------
#
# Single implementation of q4 for the whole project (D-031 5): the live/replay detector
# (q4_anomaly), the per-step series used by the protocol (q4_anomaly_series), the raw robust score
# used to estimate the q4 maximum (q4_robust_score[s]) and the jump magnitudes behind the benchmark
# levels (q4_jump_magnitudes) all go through _contiguous_jump / _q4_scan. q4 reads the causal grid
# (D-025 as extended by D-032: q1, q2, q4 on the grid; q3, q5, q6 on the publication in force).
#
# D-032 (2): the history "a esa hora en dias previos" is the local Madrid HOUR of the day (the 12
# five-minute steps of that hour share one bucket), it holds only jumps of previous days, and the
# robust scale is floored at one slot: scale = max(1.4826 * MAD, 1/K) with K of the current step.
# --------------------------------------------------------------------------------------
_MAD_TO_SIGMA = 1.4826


def _contiguous_jump(prev: GridStep | None, step: GridStep) -> float | None:
    """``y_t - y_{t-1}`` if both steps are filled, in range and exactly one grid step apart.

    D-031 (3)-(4): an ``out_of_range`` step (``GridStep.out_of_range``: F<0, F>K or K<=0) or a
    hole yields no jump, in either role (target or origin), and neither does a pair whose steps
    are not contiguous on the 5-minute grid. Used for the history and for the current jump alike.
    """
    if prev is None or prev.is_empty or step.is_empty or prev.y is None or step.y is None:
        return None
    if prev.out_of_range or step.out_of_range:
        return None
    if step.grid_utc - prev.grid_utc != GRID_STEP:
        return None
    return step.y - prev.y


@dataclass(frozen=True)
class _Q4Context:
    """What q4 sees at one step: the current jump and the same-hour history of previous days."""

    jump: float | None
    history: tuple[float, ...]
    n_history_days: int


def _q4_scan(steps: list[GridStep], *, all_steps: bool) -> list[_Q4Context]:
    """One causal pass over ``steps`` (increasing ``grid_utc``, as ``build_series_steps`` returns).

    The history of step ``i`` holds the contiguous in-range jumps of earlier steps whose local
    Madrid hour equals step ``i``'s, on previous local days only (spec q4 "a esa hora en dias
    previos", D-032 2): the jumps of the current day are held back until the day changes.
    ``n_history_days`` counts the distinct previous days that contributed at least one jump.
    Returns one context per step if ``all_steps``, else only the last one.
    """
    committed: dict[int, list[float]] = {}
    committed_days: dict[int, set[date]] = {}
    pending: list[tuple[int, date, float]] = []  # (hour, local day, jump) of the current day
    current_day: date | None = None
    out: list[_Q4Context] = []
    last = len(steps) - 1
    prev: GridStep | None = None
    for i, step in enumerate(steps):
        local = _local(step.grid_utc)
        day = local.date()
        if day != current_day:
            for hour, d, j in pending:
                committed.setdefault(hour, []).append(j)
                committed_days.setdefault(hour, set()).add(d)
            pending = []
            current_day = day
        jump = _contiguous_jump(prev, step)
        if all_steps or i == last:
            out.append(
                _Q4Context(
                    jump=jump,
                    history=tuple(committed.get(local.hour, ())),
                    n_history_days=len(committed_days.get(local.hour, ())),
                )
            )
        if jump is not None:
            pending.append((local.hour, day, jump))
        prev = step
    return out


def _same_time_jumps(steps: list[GridStep]) -> list[float]:
    """Same-hour jump history of previous days available to the last step (spec q4, D-032 2)."""
    return list(_q4_scan(steps, all_steps=False)[-1].history) if steps else []


def _robust_location_scale(history: Sequence[float]) -> tuple[float, float]:
    """Return (median, 1.4826 * MAD) of a non-empty jump history (spec q4 robust score)."""
    median = statistics.median(history)
    mad = statistics.median([abs(j - median) for j in history])
    return median, _MAD_TO_SIGMA * mad


def _q4_scale(raw_scale: float, total: int) -> float:
    """Robust scale floored at one slot: ``max(1.4826 * MAD, 1/K)`` (D-032 2; K > 0 here)."""
    return max(raw_scale, 1.0 / total)


def _raw_score(step: GridStep, ctx: _Q4Context, min_history: int) -> float | None:
    if ctx.jump is None or ctx.n_history_days < min_history or not ctx.history:
        return None
    if step.total is None or step.total <= 0:  # unreachable: a jump needs an in-range step
        return None
    median, raw_scale = _robust_location_scale(ctx.history)
    return abs(ctx.jump - median) / _q4_scale(raw_scale, step.total)


def q4_robust_scores(steps: list[GridStep], *, min_history: int) -> list[float | None]:
    """Unnormalised robust score ``|jump - median| / max(1.4826 MAD, 1/K)`` of every step (q4).

    The score of each step uses only earlier steps (the same causal prefix ``q4_anomaly`` sees).
    ``None`` when undefined: the step or its contiguous predecessor is empty or out of range, or
    fewer than ``min_history`` previous days have a jump at that local hour. Always finite (the
    1/K floor, D-032 2). This is the score the protocol uses to fix the q4 maximum
    (``carpark.protocol.maximo_q4``); ``q4_anomaly`` divides it by that maximum.
    """
    contexts = _q4_scan(steps, all_steps=True)
    return [_raw_score(s, c, min_history) for s, c in zip(steps, contexts, strict=True)]


def q4_robust_score(steps: list[GridStep], *, min_history: int) -> float | None:
    """Unnormalised robust score of the last step of ``steps`` (see :func:`q4_robust_scores`)."""
    if not steps:
        return None
    return _raw_score(steps[-1], _q4_scan(steps, all_steps=False)[-1], min_history)


def q4_jump_magnitudes(steps: list[GridStep]) -> list[float | None]:
    """``|F_t - F_{t-1}| / K_t`` of every step whose jump q4 can score, else ``None`` (D-032 3).

    Same admissibility as the q4 jump (:func:`_contiguous_jump`: contiguous, both steps with data
    and in range). This is the injectable magnitude ``s`` of the q4 benchmark levels; it is not a
    quality value (the benchmark obtains q4(s) by running the detector on the perturbed input).
    """
    out: list[float | None] = []
    prev: GridStep | None = None
    for step in steps:
        if (
            _contiguous_jump(prev, step) is None
            or prev is None
            or prev.free is None
            or step.free is None
            or step.total is None
        ):
            out.append(None)
        else:
            out.append(abs(step.free - prev.free) / step.total)
        prev = step
    return out


def _q4_value(step: GridStep, score: float | None, max_score: float) -> float:
    if step.is_empty:
        return 0.0
    if step.out_of_range:
        return 1.0  # spec q4: a value outside [0, K] scores 1
    if score is None:
        return 0.0  # no contiguous in-range jump or not enough history: not an anomaly
    return min(score / max_score, 1.0)


def q4_anomaly(steps: list[GridStep], *, max_score: float, min_history: int) -> float:
    """Robust anomaly score of the current jump, or 1 if out of range (spec q4; enters D).

    An out-of-range current value (outside [0, K], ``GridStep.out_of_range``) scores 1. Otherwise
    the jump is taken ONLY from the contiguous previous grid step (exactly one ``GRID_STEP``
    before), which must have data and be in range; if there is none, q4 = 0 (D-031 4: an outage is
    measured by q1, and the recovery after an F<0 artefact does not score twice). The jump is
    compared to the median of the contiguous in-range jumps at the same local hour on previous days
    (out-of-range steps are holes there, D-031 3), with scale ``max(1.4826 * MAD, 1/K)`` (D-032 2);
    the robust score is divided by ``max_score`` and capped at 1. ``min_history`` counts DISTINCT
    previous local days with at least one admissible jump at that local hour (not jumps; D-020,
    D-032 11): with fewer such days q4 = 0 (the unknown is not treated as an anomaly).
    ``max_score`` is PROVISIONAL (set by the protocol run); ``min_history`` is registered in the
    protocol as 3 days (D-020, D-052).
    """
    if not steps:
        return 0.0
    return _q4_value(steps[-1], q4_robust_score(steps, min_history=min_history), max_score)


def q4_anomaly_series(
    steps: list[GridStep], *, max_score: float, min_history: int
) -> list[float]:
    """``q4_anomaly`` at every step of ``steps``, each on its own causal prefix, in one pass."""
    scores = q4_robust_scores(steps, min_history=min_history)
    return [_q4_value(s, sc, max_score) for s, sc in zip(steps, scores, strict=True)]


# --------------------------------------------------------------------------------------
# q5: aggregate-vs-sensor incoherence (streets and PMR only)
# --------------------------------------------------------------------------------------
def q5_incoherence(step: GridStep | None) -> float:
    """|published free - sensor free| / K, capped at 1 (spec q5; abstention only).

    Applies only where per-sensor counts exist (streets and PMR; ``n_items > 0``). The Porvera
    gap of 3 (D-013) is conserved, not patched: it surfaces here as a small, steady q5.
    """
    if step is None or step.is_empty:
        return 0.0
    k = step.total
    free = step.free
    sensor_free = step.n_items_free
    if not step.n_items or k is None or k <= 0 or free is None or sensor_free is None:
        return 0.0
    return min(abs(free - sensor_free) / k, 1.0)


# --------------------------------------------------------------------------------------
# q6: invalid sensors (streets and PMR only)
#
# q6 has two separable components, kept apart for provenance and combined as their maximum in the
# reported q6 (both are "fraction of suspect sensors", so the max is the most suspect reading):
#   * q6a = state-2 fraction, from the 5-minute aggregate (sensors reporting an "unknown" state);
#   * q6b = stuck fraction, from per-sensor event history (sensors reporting "free" without change
#     for >= stuck_min, a PROVISIONAL criterion). q6b needs item_events; without them it is 0.
# --------------------------------------------------------------------------------------
def q6_state2(step: GridStep | None) -> float:
    """Fraction of sensors in state 2 ("unknown"): ``n_items_other / n_items`` (spec q6a).

    Abstention only. Applies only where per-sensor counts exist (``n_items > 0``).
    """
    if step is None or step.is_empty or not step.n_items or step.n_items_other is None:
        return 0.0
    return min(step.n_items_other / step.n_items, 1.0)


def q6_stuck(
    events: list[ItemEventRecord] | None,
    now: datetime | None,
    published_snapshot_id: int | None,
    *,
    stuck_min: float,
) -> float:
    """Fraction of "free" sensors unchanged for >= ``stuck_min`` minutes at ``now`` (spec q6b).

    The sensor state at ``now`` is the one *published* at ``now`` (D-022), so each sensor's current
    status is reconstructed as the last ``item_event`` with ``snapshot_id <= published_snapshot_id``
    (docs/infraestructura.md step 3), and the age is measured from that event's ``last_modified`` --
    not from the globally latest event, which could belong to a snapshot published and then reverted
    (A->B->A, frequent given the inferred rows). ``events`` are this section's ``item_events``, each
    carrying the content time of its originating snapshot and already causally filtered
    (``last_modified <= now``). A sensor whose reconstructed state began at ``now`` (newly seen) or
    that has no admissible event is not penalised. ``stuck_min`` is PROVISIONAL (protocol
    2026-12-20). Returns a fraction over the sensors with an admissible reconstructed state.
    """
    if not events or now is None or published_snapshot_id is None:
        return 0.0
    # Reconstruct each sensor's current state: the last change at or before the published snapshot.
    current: dict[str, ItemEventRecord] = {}
    for e in events:
        if e.snapshot_id > published_snapshot_id:
            continue  # change belongs to a snapshot not published at now (e.g. the reverted B)
        kept = current.get(e.item_guid)
        if kept is None or e.snapshot_id > kept.snapshot_id:
            current[e.item_guid] = e
    if not current:
        return 0.0
    threshold = timedelta(minutes=stuck_min)
    stuck = sum(
        1 for e in current.values() if e.status == 0 and (now - e.last_modified) >= threshold
    )
    return min(stuck / len(current), 1.0)


def q6_invalid(
    step: GridStep | None,
    events: list[ItemEventRecord] | None = None,
    now: datetime | None = None,
    published_snapshot_id: int | None = None,
    *,
    stuck_min: float,
) -> float:
    """Combined q6 = max(state-2 fraction, stuck-free fraction), in [0, 1] (spec q6).

    Abstention only. Without ``events``/``now``/``published_snapshot_id`` only the state-2 component
    contributes. ``published_snapshot_id`` is the snapshot published at ``now`` (see
    :func:`q6_stuck` and D-022); when omitted it defaults to the step's own ``snapshot_id``.
    """
    snapshot_id = published_snapshot_id
    if snapshot_id is None and step is not None:
        snapshot_id = step.snapshot_id
    return max(q6_state2(step), q6_stuck(events, now, snapshot_id, stuck_min=stuck_min))


# --------------------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------------------
def _warn_provisional_once(params: frozenset[str]) -> None:
    global _PROVISIONAL_WARNED
    if not _PROVISIONAL_WARNED:
        warnings.warn(
            "quality detectors are using PROVISIONAL parameters "
            f"({', '.join(sorted(params))}); fix them in the protocol (2026-12-20)",
            stacklevel=2,
        )
        _PROVISIONAL_WARNED = True


def compute_quality(
    steps: list[GridStep],
    now: datetime,
    config: QualityConfig,
    *,
    calendar: list[CalendarEntry] | None = None,
    item_events: list[ItemEventRecord] | None = None,
    published: Observation | None = None,
    accept_provisional: bool = False,
) -> QualityVector:
    """Compute q1-q6 for a section at ``now`` (spec § "Vector de q").

    Where each component is computed (D-025, D-032; see the module table): q1, q2 and q4 on the
    grid ``steps`` (the series the models use; q1 needs it extended to ``floor_to_step(now)`` so
    holes count); q3, q5, q6 and q6_stuck on the *publication in force at* ``now`` -- i.e.
    :func:`carpark.data.CausalReader.latest(sec, now)`, passed as ``published`` (D-022). In the
    normal case the current publication and the grid's last filled step coincide and the two
    paths agree bit-for-bit; in a stale republish --
    an old ``Last-Modified`` arriving with a fresh ``fetched_utc`` -- they diverge and the
    detector follows ``published``. If ``published`` is ``None`` (callers without a reader) the
    grid's last filled step is used as a fallback, which breaks the single contract under a stale
    republish. ``item_events`` are this section's sensor events, causally filtered
    (``last_modified <= now``), used for q6's stuck component; omit them to compute q6 from the
    state-2 fraction alone. If ``config`` carries PROVISIONAL params the caller must pass
    ``accept_provisional=True`` (which records them and warns once); otherwise a ``ValueError`` is
    raised, so unfixed protocol values cannot slip in silently.
    """
    if config.provisional_params and not accept_provisional:
        raise ValueError(
            "quality config uses PROVISIONAL parameters "
            f"({', '.join(sorted(config.provisional_params))}); pass accept_provisional=True to "
            "use them, or supply protocol-fixed values (frozen 2026-12-20)"
        )
    if config.provisional_params:
        _warn_provisional_once(config.provisional_params)

    holidays, unverified = holiday_days(calendar)
    # q3/q5/q6 describe the publication in force at ``now`` (D-022). When the caller passes it, use
    # it verbatim; otherwise fall back to the grid's last filled step so legacy callers still work.
    if published is not None:
        published_step: GridStep | None = _observation_as_step(published)
        published_last_modified: datetime | None = published.last_modified
    else:
        published_step = _last_valid(steps)
        published_last_modified = (
            published_step.last_modified if published_step is not None else None
        )
    published_snapshot_id = published_step.snapshot_id if published_step is not None else None
    series_days = {_local(s.grid_utc).date() for s in steps}
    unverified_used = tuple(sorted(d for d in unverified if d in series_days))

    q3 = 1.0 if published_last_modified is None else _q3_from_lm(now, published_last_modified)
    q6a = q6_state2(published_step)
    q6b = q6_stuck(item_events, now, published_snapshot_id, stuck_min=config.q6_stuck_min)

    return QualityVector(
        q1=q1_absence(steps, window_min=config.q1_window_min),
        q2=q2_frozen(steps, activity_hours=config.q2_activity_hours, holidays=holidays),
        q3=q3,
        q4=q4_anomaly(
            steps, max_score=config.q4_max_score, min_history=config.q4_min_history_days
        ),
        q5=q5_incoherence(published_step),
        q6=max(q6a, q6b),
        q6_state2=q6a,
        q6_stuck=q6b,
        provisional_params=config.provisional_params,
        unverified_calendar_days=unverified_used,
    )
