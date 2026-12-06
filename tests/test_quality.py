"""Tests for the data-quality detectors q1-q6 (spec § "Vector de calidad q")."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from carpark.data.calendar import CalendarEntry
from carpark.data.grid import GRID_STEP, GridStep
from carpark.data.reader import ItemEventRecord
from carpark.quality import detectors
from carpark.quality.detectors import (
    QualityConfig,
    compute_quality,
    q1_absence,
    q2_frozen,
    q3_delay,
    q4_anomaly,
    q5_incoherence,
    q6_invalid,
    q6_state2,
    q6_stuck,
)

# Winter: Madrid = UTC+1. 11:00 UTC == 12:00 Madrid (active); 02:00 UTC == 03:00 Madrid (night).
_NOON_UTC = datetime(2026, 12, 10, 11, 0, 6, tzinfo=UTC)  # a normal weekday, daytime
_NIGHT_UTC = datetime(2026, 12, 10, 2, 0, 6, tzinfo=UTC)


def _step(
    grid_utc: datetime,
    *,
    free: int | None = 10,
    total: int | None = 100,
    y: float | None = None,
    empty: bool = False,
    last_modified: datetime | None = None,
    snapshot_id: int | None = 1,
    n_items: int | None = None,
    n_items_free: int | None = None,
    n_items_other: int | None = None,
    out_of_range: bool = False,
) -> GridStep:
    if empty:
        return GridStep(grid_utc, None, None, None, None, None, False, False, True, 0)
    if y is None and free is not None and total:
        y = free / total
    lm = last_modified if last_modified is not None else grid_utc + timedelta(seconds=6)
    return GridStep(
        grid_utc=grid_utc,
        last_modified=lm,
        fetched_utc=lm + timedelta(seconds=1),
        total=total,
        free=free,
        y=y,
        inferred=False,
        out_of_range=out_of_range,
        is_empty=empty,
        n_obs=1,
        snapshot_id=snapshot_id,
        n_items=n_items,
        n_items_free=n_items_free,
        n_items_other=n_items_other,
    )


def _frozen_run(start: datetime, n: int, *, free: int = 10) -> list[GridStep]:
    return [_step(start + i * GRID_STEP, free=free) for i in range(n)]


# --------------------------------------------------------------------------------------
# q1 absence
# --------------------------------------------------------------------------------------
def test_q1_fraction_of_empty_steps() -> None:
    base = _NOON_UTC
    steps = [_step(base + i * GRID_STEP) for i in range(12)]
    steps[1] = _step(base + 1 * GRID_STEP, empty=True)
    steps[5] = _step(base + 5 * GRID_STEP, empty=True)
    steps[11] = _step(base + 11 * GRID_STEP, empty=True)
    assert q1_absence(steps, window_min=60) == pytest.approx(3 / 12)


def test_q1_triggers_after_n_minutes_without_observation() -> None:
    base = _NOON_UTC
    steps = [_step(base + i * GRID_STEP) for i in range(12)]
    # Last 30 minutes (6 steps) all empty -> 6/12 within a 60-minute window.
    for i in range(6, 12):
        steps[i] = _step(base + i * GRID_STEP, empty=True)
    assert q1_absence(steps, window_min=60) == pytest.approx(0.5)
    # A 30-minute window sees only the last 6 steps, all empty -> 1.0.
    assert q1_absence(steps, window_min=30) == pytest.approx(1.0)


# --------------------------------------------------------------------------------------
# q2 frozen counter
# --------------------------------------------------------------------------------------
def test_q2_frozen_during_activity() -> None:
    steps = _frozen_run(_NOON_UTC, 12)  # 12 steps * 5 min = 60 min frozen, daytime
    assert q2_frozen(steps, activity_hours=(8, 22)) == pytest.approx(60 / 360)


def test_q2_does_not_trigger_at_night() -> None:
    steps = _frozen_run(_NIGHT_UTC, 12)  # frozen but 03:00 Madrid
    assert q2_frozen(steps, activity_hours=(8, 22)) == 0.0


def test_q2_does_not_trigger_on_holiday() -> None:
    # 2026-12-07 daytime, frozen, but it is a holiday (D-018): must not trigger.
    base = datetime(2026, 12, 7, 11, 0, 6, tzinfo=UTC)
    steps = _frozen_run(base, 12)
    holidays = frozenset({date(2026, 12, 7)})
    assert q2_frozen(steps, activity_hours=(8, 22), holidays=holidays) == 0.0
    # Without the holiday marking it would have triggered.
    assert q2_frozen(steps, activity_hours=(8, 22)) > 0.0


def test_q2_caps_at_one() -> None:
    steps = _frozen_run(_NOON_UTC, 200)  # far more than 6 hours of daytime frozen steps
    assert q2_frozen(steps, activity_hours=(0, 24)) == 1.0


# --------------------------------------------------------------------------------------
# q3 delay
# --------------------------------------------------------------------------------------
def test_q3_grows_with_delay() -> None:
    lm = datetime(2026, 12, 10, 11, 0, 6, tzinfo=UTC)
    steps = [_step(lm, last_modified=lm)]
    assert q3_delay(steps, lm + timedelta(minutes=30)) == pytest.approx(0.5)
    assert q3_delay(steps, lm + timedelta(minutes=90)) == pytest.approx(1.0)  # capped
    assert q3_delay(steps, lm) == pytest.approx(0.0)


def test_q3_is_max_without_observation() -> None:
    assert q3_delay([], datetime(2026, 12, 10, 11, 0, tzinfo=UTC)) == 1.0


# --------------------------------------------------------------------------------------
# q4 anomaly
# --------------------------------------------------------------------------------------
def test_q4_out_of_range_is_one() -> None:
    steps = [_step(_NOON_UTC, out_of_range=True)]
    assert q4_anomaly(steps, max_score=10.0, min_history=3) == 1.0


def _q4_history_steps(current_jump: float) -> list[GridStep]:
    """Four prior days with small jumps at 12:00 Madrid, plus a current day with current_jump."""
    steps: list[GridStep] = []
    prev_ys = [0.5, 0.5, 0.51, 0.49]  # jumps 0, 0, 0.01, -0.01 at the target time
    for d, yb in enumerate(prev_ys):
        day = datetime(2026, 12, 1 + d, 10, 55, 6, tzinfo=UTC)  # 11:55 Madrid
        steps.append(_step(day, y=0.5))
        steps.append(_step(day + GRID_STEP, y=yb))  # 12:00 Madrid
    cur = datetime(2026, 12, 6, 10, 55, 6, tzinfo=UTC)
    steps.append(_step(cur, y=0.5))
    steps.append(_step(cur + GRID_STEP, y=0.5 + current_jump))
    return steps


def test_q4_caps_at_one_for_extreme_jump() -> None:
    steps = _q4_history_steps(current_jump=0.5)  # huge vs tiny historical spread
    assert q4_anomaly(steps, max_score=10.0, min_history=3) == 1.0


def test_q4_below_cap_scales_with_max_score() -> None:
    steps = _q4_history_steps(current_jump=0.5)
    q = q4_anomaly(steps, max_score=1000.0, min_history=3)  # large divisor keeps it below the cap
    assert 0.0 < q < 1.0


def test_q4_insufficient_history_is_zero() -> None:
    base = _NOON_UTC
    steps = [_step(base, y=0.5), _step(base + GRID_STEP, y=0.9)]
    assert q4_anomaly(steps, max_score=10.0, min_history=3) == 0.0


def test_q4_respects_min_history_threshold() -> None:
    # Keep only the last two history days (+ the current day): two same-time-of-day jumps.
    steps = _q4_history_steps(current_jump=0.5)[4:]
    assert q4_anomaly(steps, max_score=10.0, min_history=3) == 0.0  # not enough history -> 0
    assert q4_anomaly(steps, max_score=10.0, min_history=2) == 1.0  # enough history -> scores


# --------------------------------------------------------------------------------------
# q5 incoherence (Porvera regression)
# --------------------------------------------------------------------------------------
def test_q5_porvera_constant_gap() -> None:
    # D-013: Calle Porvera has published free - sensor free = 3 at K = 79.
    step = _step(_NOON_UTC, free=28, total=79, n_items=76, n_items_free=25)
    assert q5_incoherence(step) == pytest.approx(3 / 79)


def test_q5_zero_without_sensors() -> None:
    step = _step(_NOON_UTC, free=100, total=753, n_items=None)  # underground: no sensors
    assert q5_incoherence(step) == 0.0


# --------------------------------------------------------------------------------------
# q6 invalid sensors: state-2 component (q6a) and stuck component (q6b)
# --------------------------------------------------------------------------------------
def test_q6_state2_fraction() -> None:
    step = _step(_NOON_UTC, free=28, total=79, n_items=76, n_items_free=25, n_items_other=5)
    assert q6_state2(step) == pytest.approx(5 / 76)
    assert q6_invalid(step, stuck_min=180.0) == pytest.approx(5 / 76)  # no events -> state-2 only


def test_q6_zero_without_sensors() -> None:
    step = _step(_NOON_UTC, free=100, total=753, n_items=None)
    assert q6_state2(step) == 0.0
    assert q6_invalid(step, stuck_min=180.0) == 0.0


def _event(
    item: str, status: int, last_modified: datetime, snapshot_id: int = 1
) -> ItemEventRecord:
    return ItemEventRecord(
        snapshot_id=snapshot_id, item_guid=item, status=status, last_modified=last_modified
    )


def test_q6_stuck_free_sensor_over_threshold() -> None:
    now = _NOON_UTC
    events = [
        _event("s1", 0, now - timedelta(hours=4)),  # free, last change 4 h ago -> stuck
        _event("s2", 0, now - timedelta(minutes=30)),  # free, changed recently -> not stuck
        _event("s3", 1, now - timedelta(hours=5)),  # occupied for long -> not counted (not free)
    ]
    assert q6_stuck(events, now, 1, stuck_min=180.0) == pytest.approx(1 / 3)


def test_q6_stuck_below_threshold_is_zero() -> None:
    now = _NOON_UTC
    events = [_event("s1", 0, now - timedelta(minutes=60))]  # free only 1 h < 3 h
    assert q6_stuck(events, now, 1, stuck_min=180.0) == 0.0


def test_q6_stuck_newly_seen_sensor_not_penalised() -> None:
    now = _NOON_UTC
    events = [_event("s1", 0, now)]  # first (and only) event at t: unknown, not a fault
    assert q6_stuck(events, now, 1, stuck_min=180.0) == 0.0


def test_q6_stuck_no_history_is_zero() -> None:
    assert q6_stuck(None, _NOON_UTC, 1, stuck_min=180.0) == 0.0
    assert q6_stuck([], _NOON_UTC, 1, stuck_min=180.0) == 0.0
    # No published snapshot -> nothing to reconstruct.
    assert q6_stuck([_event("s1", 0, _NOON_UTC - timedelta(hours=4))], _NOON_UTC, None,
                    stuck_min=180.0) == 0.0


def test_q6_stuck_reconstructs_to_published_snapshot_after_revert() -> None:
    """H-1 regression (D-022): A->B->A reconstructs sensor state up to the published snapshot A.

    s1 was free in A (snap 1) long ago, occupied in B (snap 2) recently. After the revert the
    published snapshot is A again (snap 1), so the sensor is free and has been stuck since A.
    Reconstructing by the latest *event* (snap 2) would wrongly read "occupied" and give 0.0.
    """
    now = _NOON_UTC
    events = [
        _event("s1", 0, now - timedelta(hours=5), snapshot_id=1),  # free in A
        _event("s1", 1, now - timedelta(hours=4), snapshot_id=2),  # occupied in B
    ]
    assert q6_stuck(events, now, 1, stuck_min=180.0) == pytest.approx(1.0)  # A: stuck free
    assert q6_stuck(events, now, 2, stuck_min=180.0) == 0.0  # B published: occupied, not stuck


def test_q6_invalid_combines_state2_and_stuck() -> None:
    now = _NOON_UTC
    step = _step(now, free=28, total=79, n_items=76, n_items_free=25, n_items_other=5,
                 snapshot_id=1)  # state-2 fraction 5/76
    events = [  # four free sensors stuck since A (snap 1) -> stuck fraction 1.0
        _event(f"s{i}", 0, now - timedelta(hours=4), snapshot_id=1) for i in range(4)
    ]
    assert q6_invalid(step, events, now, stuck_min=180.0) == pytest.approx(1.0)  # max(5/76, 1.0)


# --------------------------------------------------------------------------------------
# compute_quality and the PROVISIONAL acceptance gate
# --------------------------------------------------------------------------------------
def test_compute_quality_refuses_provisional_without_acceptance() -> None:
    steps = _frozen_run(_NOON_UTC, 3)
    with pytest.raises(ValueError, match="PROVISIONAL"):
        compute_quality(steps, _NOON_UTC + 2 * GRID_STEP, QualityConfig.provisional())


def test_compute_quality_records_provisional_when_accepted() -> None:
    steps = _frozen_run(_NOON_UTC, 3)
    qv = compute_quality(
        steps,
        _NOON_UTC + 2 * GRID_STEP,
        QualityConfig.provisional(),
        accept_provisional=True,
    )
    assert qv.provisional_params == frozenset(
        {
            "q1_window_min",
            "q2_activity_hours",
            "q4_max_score",
            "q4_min_history_days",
            "q6_stuck_min",
        }
    )
    assert qv.in_d() == (qv.q1, qv.q2, qv.q3, qv.q4)


def test_compute_quality_fixed_config_needs_no_acceptance() -> None:
    steps = _frozen_run(_NOON_UTC, 3)
    fixed = QualityConfig(q1_window_min=60, q2_activity_hours=(8, 22), q4_max_score=10.0,
                          q4_min_history_days=3, q6_stuck_min=180.0)
    qv = compute_quality(steps, _NOON_UTC + 2 * GRID_STEP, fixed)
    assert qv.provisional_params == frozenset()


def test_compute_quality_reports_unverified_holidays_used() -> None:
    base = datetime(2026, 12, 7, 11, 0, 6, tzinfo=UTC)  # holiday, daytime, frozen
    steps = _frozen_run(base, 6)
    calendar = [
        CalendarEntry(date(2026, 12, 7), "Constitucion", "holiday", verified=False, source="BOJA")
    ]
    qv = compute_quality(
        steps,
        base + 5 * GRID_STEP,
        QualityConfig.provisional(),
        calendar=calendar,
        accept_provisional=True,
    )
    assert qv.q2 == 0.0  # holiday suppresses the freeze
    assert qv.unverified_calendar_days == (date(2026, 12, 7),)


def test_compute_quality_warns_once_on_provisional() -> None:
    detectors._PROVISIONAL_WARNED = False  # reset the session flag for the test
    steps = _frozen_run(_NOON_UTC, 3)
    with pytest.warns(UserWarning, match="PROVISIONAL"):
        compute_quality(
            steps, _NOON_UTC + 2 * GRID_STEP, QualityConfig.provisional(), accept_provisional=True
        )
