"""Data-quality detectors q1-q6 (spec § "Vector de calidad q").

Each detector maps a section's 5-minute grid series (carpark.data.grid) and the query instant t
to a value in [0, 1] (0 = no problem, 1 = worst), using only information available at t
(causality, rule 2). q1-q4 enter the degradation term D; q5 and q6 are reported and used only for
abstention (spec). The detectors are pure functions on ``GridStep`` lists so they can be tested in
isolation; the database is never touched here.

Four parameters are left to the protocol (frozen 2026-12-20) and are PROVISIONAL until then:

* q1 absence window (minutes of "last hour");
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
from dataclasses import dataclass
from datetime import date, datetime
from itertools import pairwise
from zoneinfo import ZoneInfo

from carpark.data.calendar import CalendarEntry
from carpark.data.grid import GRID_STEP, GridStep

__all__ = [
    "Q1_WINDOW_MIN_PROVISIONAL",
    "Q2_ACTIVITY_HOURS_PROVISIONAL",
    "Q4_MAX_SCORE_PROVISIONAL",
    "Q6_STUCK_MIN_PROVISIONAL",
    "QualityConfig",
    "QualityVector",
    "compute_quality",
    "q1_absence",
    "q2_frozen",
    "q3_delay",
    "q4_anomaly",
    "q5_incoherence",
    "q6_invalid",
]

_MADRID = ZoneInfo("Europe/Madrid")

# -- PROVISIONAL parameters (subject to protocol freezing on 2026-12-20) ----------------
Q1_WINDOW_MIN_PROVISIONAL = 60  # "last hour" window for q1, in minutes.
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
    """Protocol-tunable quality parameters (PROVISIONAL until 2026-12-20)."""

    q1_window_min: int
    q2_activity_hours: tuple[int, int]
    q4_max_score: float
    q6_stuck_min: float
    provisional_params: frozenset[str] = frozenset()

    @classmethod
    def provisional(cls) -> QualityConfig:
        """Return the PROVISIONAL defaults, flagged as such (must be accepted by the caller)."""
        return cls(
            q1_window_min=Q1_WINDOW_MIN_PROVISIONAL,
            q2_activity_hours=Q2_ACTIVITY_HOURS_PROVISIONAL,
            q4_max_score=Q4_MAX_SCORE_PROVISIONAL,
            q6_stuck_min=Q6_STUCK_MIN_PROVISIONAL,
            provisional_params=frozenset(
                {"q1_window_min", "q2_activity_hours", "q4_max_score", "q6_stuck_min"}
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


def _is_active(dt: datetime, activity_hours: tuple[int, int], holidays: frozenset[date]) -> bool:
    """Whether a grid instant is within a series's activity (local hours, not a holiday)."""
    local = _local(dt)
    if local.date() in holidays:
        return False
    start, end = activity_hours
    return start <= local.hour < end


def _holiday_days(calendar: list[CalendarEntry] | None) -> tuple[frozenset[date], frozenset[date]]:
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
        if not step.empty:
            return step
    return None


# --------------------------------------------------------------------------------------
# q1: absence of observations
# --------------------------------------------------------------------------------------
def q1_absence(steps: list[GridStep], *, window_min: int) -> float:
    """Fraction of empty steps in the last ``window_min`` minutes (spec q1; enters D).

    ``window_min`` is PROVISIONAL (protocol 2026-12-20). Direct fraction in [0, 1].
    """
    if not steps:
        return 0.0
    n = max(1, window_min // int(GRID_STEP.total_seconds() // 60))
    window = steps[-n:]
    empties = sum(1 for s in window if s.empty)
    return empties / len(window)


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
    ``activity_hours`` is PROVISIONAL (protocol 2026-12-20).
    """
    if not steps:
        return 0.0
    current = steps[-1]
    if current.empty or current.free is None:
        return 0.0
    if not _is_active(current.grid_utc, activity_hours, holidays):
        return 0.0
    minutes = 0.0
    for step in reversed(steps):
        if step.empty or step.free is None or step.free != current.free:
            break  # a change or a gap ends the frozen run
        if _is_active(step.grid_utc, activity_hours, holidays):
            minutes += GRID_STEP.total_seconds() / 60.0
    return min(minutes / (_Q2_MAX_HOURS * 60.0), 1.0)


# --------------------------------------------------------------------------------------
# q3: update delay
# --------------------------------------------------------------------------------------
def q3_delay(steps: list[GridStep], now: datetime) -> float:
    """Age of the freshest datum (now - Last-Modified) over 60 min, capped at 1 (spec q3; D).

    If there is no valid observation at all, the data is maximally stale: q3 = 1.
    """
    latest = _last_valid(steps)
    if latest is None or latest.last_modified is None:
        return 1.0
    age_min = (now.astimezone(latest.last_modified.tzinfo) - latest.last_modified).total_seconds()
    age_min /= 60.0
    return min(max(age_min, 0.0) / _Q3_MAX_MIN, 1.0)


# --------------------------------------------------------------------------------------
# q4: anomalous values
# --------------------------------------------------------------------------------------
def _same_time_jumps(steps: list[GridStep], current: GridStep) -> list[float]:
    """Normalised jumps at the current time-of-day (Madrid) on previous days (spec q4)."""
    cur_local = _local(current.grid_utc)
    jumps: list[float] = []
    for prev, step in pairwise(steps):
        if step.grid_utc >= current.grid_utc:
            break
        if prev.empty or step.empty or prev.y is None or step.y is None:
            continue
        local = _local(step.grid_utc)
        if (local.hour, local.minute) == (cur_local.hour, cur_local.minute):
            jumps.append(step.y - prev.y)
    return jumps


def q4_anomaly(steps: list[GridStep], *, max_score: float) -> float:
    """Robust anomaly score of the current jump, or 1 if out of range (spec q4; enters D).

    An out-of-range value (outside [0, K]) scores 1. Otherwise the jump from the previous step is
    compared to the median and MAD of jumps at the same time-of-day on previous days; the robust
    score is divided by ``max_score`` (PROVISIONAL, protocol 2026-12-20) and capped at 1. With too
    little history the robust part is 0.
    """
    if not steps:
        return 0.0
    current = steps[-1]
    if current.empty:
        return 0.0
    if current.out_of_range:
        return 1.0
    prev = _last_valid(steps[:-1])
    if prev is None or prev.y is None or current.y is None:
        return 0.0
    current_jump = current.y - prev.y
    history = _same_time_jumps(steps, current)
    if len(history) < 3:
        return 0.0
    median = statistics.median(history)
    mad = statistics.median([abs(j - median) for j in history])
    scale = 1.4826 * mad
    deviation = abs(current_jump - median)
    if scale < 1e-9:
        return 1.0 if deviation > 1e-9 else 0.0
    return min((deviation / scale) / max_score, 1.0)


# --------------------------------------------------------------------------------------
# q5: aggregate-vs-sensor incoherence (streets and PMR only)
# --------------------------------------------------------------------------------------
def q5_incoherence(step: GridStep | None) -> float:
    """|published free - sensor free| / K, capped at 1 (spec q5; abstention only).

    Applies only where per-sensor counts exist (streets and PMR; ``n_items > 0``). The Porvera
    gap of 3 (D-013) is conserved, not patched: it surfaces here as a small, steady q5.
    """
    if step is None or step.empty:
        return 0.0
    k = step.total
    free = step.free
    sensor_free = step.n_items_free
    if not step.n_items or k is None or k <= 0 or free is None or sensor_free is None:
        return 0.0
    return min(abs(free - sensor_free) / k, 1.0)


# --------------------------------------------------------------------------------------
# q6: invalid sensors (streets and PMR only)
# --------------------------------------------------------------------------------------
def q6_invalid(step: GridStep | None, *, stuck_min: float) -> float:
    """Fraction of slots in state 2 (plus stuck slots), as a fraction in [0, 1] (spec q6).

    Abstention only. The state-2 fraction is ``n_items_other / n_items``. The "stuck slot"
    criterion ``stuck_min`` is PROVISIONAL (protocol 2026-12-20); detecting stuck slots needs
    per-sensor history (``item_events``), which the 5-minute aggregate grid does not carry, so for
    now q6 reflects the state-2 fraction only. Applies only where ``n_items > 0``.
    """
    _ = stuck_min  # reserved for the per-sensor stuck criterion (needs item_events; see docstring)
    if step is None or step.empty or not step.n_items or step.n_items_other is None:
        return 0.0
    return min(step.n_items_other / step.n_items, 1.0)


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
    accept_provisional: bool = False,
) -> QualityVector:
    """Compute q1-q6 for a section at ``now`` from its causal grid series (spec § "Vector de q").

    ``steps`` must be the causal grid up to ``now`` (last_modified <= now). If ``config`` carries
    PROVISIONAL parameters the caller must pass ``accept_provisional=True`` (which records them and
    warns once); otherwise a ValueError is raised, so unfixed protocol values cannot slip in
    silently.
    """
    if config.provisional_params and not accept_provisional:
        raise ValueError(
            "quality config uses PROVISIONAL parameters "
            f"({', '.join(sorted(config.provisional_params))}); pass accept_provisional=True to "
            "use them, or supply protocol-fixed values (frozen 2026-12-20)"
        )
    if config.provisional_params:
        _warn_provisional_once(config.provisional_params)

    holidays, unverified = _holiday_days(calendar)
    current = steps[-1] if steps else None
    series_days = {_local(s.grid_utc).date() for s in steps}
    unverified_used = tuple(sorted(d for d in unverified if d in series_days))

    return QualityVector(
        q1=q1_absence(steps, window_min=config.q1_window_min),
        q2=q2_frozen(steps, activity_hours=config.q2_activity_hours, holidays=holidays),
        q3=q3_delay(steps, now),
        q4=q4_anomaly(steps, max_score=config.q4_max_score),
        q5=q5_incoherence(current),
        q6=q6_invalid(current, stuck_min=config.q6_stuck_min),
        provisional_params=config.provisional_params,
        unverified_calendar_days=unverified_used,
    )
