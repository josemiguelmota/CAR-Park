"""D-036 2: q2 activity windows may cross midnight (``open > close``).

``_is_active(dt, (open, close), holidays)`` is the single rule behind q2 (detector, per-step series
and runs). With ``open < close`` the window is ``[open, close)`` in local Madrid hours (unchanged);
with ``open > close`` it is ``[open, 24) U [0, close)``. Holidays are judged by the LOCAL calendar
date of the step: the part of a crossing window after 00:00 belongs to the new local day (so the
early hours of a holiday are inactive and the early hours after a holiday are active).
"""

from __future__ import annotations

import random
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from carpark.data.grid import GRID_STEP, GridStep
from carpark.quality.detectors import (
    _is_active,
    q2_frozen,
    q2_frozen_runs,
    q2_frozen_series,
)

_MADRID = ZoneInfo("Europe/Madrid")
_NONE: frozenset[date] = frozenset()


def _local(y: int, mo: int, d: int, h: int, mi: int) -> datetime:
    """A local Madrid wall-clock instant, returned in UTC (as grid instants are)."""
    return datetime(y, mo, d, h, mi, tzinfo=_MADRID).astimezone(UTC)


# --------------------------------------------------------------------------------------
# Borders
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("hh", "mm", "expected"),
    [
        (21, 55, False),
        (22, 0, True),
        (23, 55, True),
        (0, 0, True),
        (5, 55, True),
        (6, 0, False),
    ],
)
def test_window_22_6_borders(hh: int, mm: int, expected: bool) -> None:
    dt = _local(2026, 12, 10, hh, mm)
    assert _is_active(dt, (22, 6), _NONE) is expected


@pytest.mark.parametrize(
    ("hh", "mm", "expected"),
    [(8, 55, False), (9, 0, True), (23, 55, True), (0, 0, True), (0, 55, True), (1, 0, False)],
)
def test_window_9_1_mamelon_borders(hh: int, mm: int, expected: bool) -> None:
    """Mamelón-Cristina's quiet_8h window (9-1) on the development data."""
    dt = _local(2026, 12, 10, hh, mm)
    assert _is_active(dt, (9, 1), _NONE) is expected


@pytest.mark.parametrize(
    ("hh", "mm", "expected"),
    [(7, 55, False), (8, 0, True), (21, 55, True), (22, 0, False), (0, 0, False), (3, 0, False)],
)
def test_window_without_crossing_is_unchanged(hh: int, mm: int, expected: bool) -> None:
    dt = _local(2026, 12, 10, hh, mm)
    assert _is_active(dt, (8, 22), _NONE) is expected
    assert _is_active(dt, (8, 22), _NONE) is (8 <= hh < 22)


def test_window_0_24_is_always_active() -> None:
    for i in range(288):
        dt = _local(2026, 12, 10, 0, 0) + i * GRID_STEP
        assert _is_active(dt, (0, 24), _NONE)


@pytest.mark.parametrize("bad", [(5, 5), (0, 0), (-1, 6), (22, 25), (24, 6)])
def test_invalid_windows_raise(bad: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match="activity"):
        _is_active(_local(2026, 12, 10, 12, 0), bad, _NONE)


# --------------------------------------------------------------------------------------
# Daylight-saving changes (none in the development period; the rule must still hold)
# --------------------------------------------------------------------------------------
def test_spring_forward_uses_local_wall_clock() -> None:
    """2027-03-28: 02:00 CET jumps to 03:00 CEST at 01:00 UTC."""
    before = datetime(2027, 3, 28, 0, 55, tzinfo=UTC)  # 01:55 CET
    after = datetime(2027, 3, 28, 1, 0, tzinfo=UTC)  # 03:00 CEST
    assert after - before == GRID_STEP
    assert _is_active(before, (22, 6), _NONE) and _is_active(after, (22, 6), _NONE)
    assert _is_active(datetime(2027, 3, 28, 3, 55, tzinfo=UTC), (22, 6), _NONE)  # 05:55 CEST
    assert not _is_active(datetime(2027, 3, 28, 4, 0, tzinfo=UTC), (22, 6), _NONE)  # 06:00 CEST
    # A window opening at the skipped hour opens at the first existing local instant after it.
    assert not _is_active(before, (2, 6), _NONE)
    assert _is_active(after, (2, 6), _NONE)


def test_fall_back_uses_local_wall_clock() -> None:
    """2027-10-31: 03:00 CEST goes back to 02:00 CET at 01:00 UTC (02:xx happens twice)."""
    first_230 = datetime(2027, 10, 31, 0, 30, tzinfo=UTC)  # 02:30 CEST
    second_230 = datetime(2027, 10, 31, 1, 30, tzinfo=UTC)  # 02:30 CET
    for dt in (first_230, second_230):
        assert _is_active(dt, (22, 6), _NONE)
        assert not _is_active(dt, (9, 1), _NONE)
    assert _is_active(datetime(2027, 10, 31, 4, 55, tzinfo=UTC), (22, 6), _NONE)  # 05:55 CET
    assert not _is_active(datetime(2027, 10, 31, 5, 0, tzinfo=UTC), (22, 6), _NONE)  # 06:00 CET
    assert _is_active(datetime(2027, 10, 30, 22, 55, tzinfo=UTC), (9, 1), _NONE)  # 00:55 CEST
    assert not _is_active(datetime(2027, 10, 30, 23, 0, tzinfo=UTC), (9, 1), _NONE)  # 01:00 CEST


# --------------------------------------------------------------------------------------
# Holidays with a window that crosses midnight: judged by the local date of the step
# --------------------------------------------------------------------------------------
def test_holiday_with_crossing_window_uses_local_date_of_step() -> None:
    xmas = frozenset({date(2026, 12, 25)})
    # Evening before the holiday: 24-dic, active.
    assert _is_active(_local(2026, 12, 24, 23, 55), (9, 1), xmas)
    # After 00:00 the step belongs to 25-dic (holiday): inactive.
    assert not _is_active(_local(2026, 12, 25, 0, 0), (9, 1), xmas)
    assert not _is_active(_local(2026, 12, 25, 0, 55), (9, 1), xmas)
    # Daytime and evening of the holiday: inactive.
    assert not _is_active(_local(2026, 12, 25, 12, 0), (9, 1), xmas)
    assert not _is_active(_local(2026, 12, 25, 23, 55), (9, 1), xmas)
    # After 00:00 of 26-dic (not a holiday) the step is active again, though the window opened
    # on the holiday evening.
    assert _is_active(_local(2026, 12, 26, 0, 0), (9, 1), xmas)
    assert _is_active(_local(2026, 12, 26, 0, 55), (9, 1), xmas)
    assert not _is_active(_local(2026, 12, 26, 1, 0), (9, 1), xmas)


# --------------------------------------------------------------------------------------
# One implementation: series and runs follow the detector with a crossing window
# --------------------------------------------------------------------------------------
_K = 50
_START = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)


def _gs(grid_utc: datetime, free: int) -> GridStep:
    lm = grid_utc + timedelta(seconds=6)
    return GridStep(
        grid_utc=grid_utc, last_modified=lm, fetched_utc=lm + timedelta(seconds=1),
        total=_K, free=free, y=free / _K, inferred=False, out_of_range=free < 0 or free > _K,
        is_empty=False, n_obs=1, snapshot_id=1,
    )


def _random_grid(seed: int, n_days: int = 3) -> list[GridStep]:
    rng = random.Random(seed)
    steps: list[GridStep] = []
    free = 20
    for i in range(n_days * 288):
        t = _START + i * GRID_STEP
        if rng.random() > 0.6:
            free = max(0, min(_K, free + rng.randint(-3, 3)))
        step = _gs(t, free)
        if rng.random() < 0.04:
            step = replace(
                step, last_modified=None, fetched_utc=None, total=None, free=None, y=None,
                is_empty=True, n_obs=0, snapshot_id=None,
            )
        steps.append(step)
    return steps


def _ref_active(dt: datetime, window: tuple[int, int], holidays: frozenset[date]) -> bool:
    local = dt.astimezone(_MADRID)
    if local.date() in holidays:
        return False
    o, c = window
    return (o <= local.hour < c) if o < c else (local.hour >= o or local.hour < c)


def _ref_runs(
    steps: list[GridStep], window: tuple[int, int], holidays: frozenset[date]
) -> list[float]:
    runs: list[float] = []
    current: float | None = None
    prev: GridStep | None = None
    for step in steps:
        if step.is_empty or step.free is None:
            if current is not None:
                runs.append(current)
            current, prev = None, step
            continue
        if current is not None and (prev is None or prev.is_empty or prev.free != step.free):
            runs.append(current)
            current = None
        current = (current or 0.0) + (5.0 if _ref_active(step.grid_utc, window, holidays) else 0.0)
        prev = step
    if current is not None:
        runs.append(current)
    return runs


_WINDOWS = [(22, 6), (9, 1), (8, 22), (7, 23)]


@pytest.mark.parametrize("seed", [11, 12, 13])
@pytest.mark.parametrize("window", _WINDOWS)
def test_series_equals_detector_on_prefixes_crossing(seed: int, window: tuple[int, int]) -> None:
    steps = _random_grid(seed)
    holidays = frozenset({date(2026, 12, 6)})
    series = q2_frozen_series(steps, activity_hours=window, holidays=holidays)
    each = [
        q2_frozen(steps[: i + 1], activity_hours=window, holidays=holidays)
        for i in range(len(steps))
    ]
    assert series == each
    assert any(v > 0 for v in series)


@pytest.mark.parametrize("seed", [11, 12, 13])
@pytest.mark.parametrize("window", _WINDOWS)
def test_runs_equal_independent_reference(seed: int, window: tuple[int, int]) -> None:
    steps = _random_grid(seed)
    holidays = frozenset({date(2026, 12, 6)})
    runs = q2_frozen_runs(steps, activity_hours=window, holidays=holidays)
    assert runs == _ref_runs(steps, window, holidays)
    assert any(m > 0 for m in runs)


def test_frozen_run_accumulates_across_midnight_in_crossing_window() -> None:
    """A run frozen from 23:00 to 01:30 local with window 9-1: active 23:00-00:55 = 2 h."""
    start = _local(2026, 12, 10, 23, 0)
    steps = [_gs(start + i * GRID_STEP, 7) for i in range(31)]  # until 01:30
    assert q2_frozen(steps[:24], activity_hours=(9, 1)) == pytest.approx(120 / 360)
    assert q2_frozen(steps, activity_hours=(9, 1)) == 0.0  # 01:30: inactive now
    assert q2_frozen_runs(steps, activity_hours=(9, 1)) == [120.0]
    # The same instants with the old non-crossing 9-24 window: only 23:00-23:55 count.
    assert q2_frozen_runs(steps, activity_hours=(9, 24)) == [60.0]
