"""D-032 (2): robust scale of q4 = max(1.4826 * MAD, 1/K) and an hourly "same time" bucket.

spec q4 compares the jump "respecto al paso anterior" with "la variabilidad robusta (mediana de
desviaciones) de los saltos a esa hora en días previos". D-032 (H-2) reads "a esa hora" literally
(the local Madrid hour of the day: the 12 five-minute steps of that hour share one history) and
floors the scale at one slot, 1/K of the current step, because y = F/K is quantised in steps of
1/K: a zero MAD (frequent with discrete data and small K) no longer turns a one-slot move into
q4 = 1. The history only holds jumps of PREVIOUS days, and ``min_history`` counts distinct previous
days with at least one jump at that hour (D-020: "historico minimo ... 3 dias").
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pytest

from carpark.data.grid import GRID_STEP, GridStep
from carpark.quality import detectors
from carpark.quality.detectors import (
    q4_anomaly,
    q4_anomaly_series,
    q4_robust_score,
    q4_robust_scores,
)

_MAX_SCORE = 5.0
_MIN_HISTORY = 3
# Winter: Madrid = UTC+1. 10:55 UTC == 11:55 Madrid.
_DAY0 = datetime(2026, 12, 1, 10, 55, tzinfo=UTC)


def _gs(grid_utc: datetime, free: int, total: int = 100) -> GridStep:
    out_of_range = total <= 0 or free < 0 or free > total
    lm = grid_utc + timedelta(seconds=6)
    return GridStep(
        grid_utc=grid_utc, last_modified=lm, fetched_utc=lm + timedelta(seconds=1),
        total=total, free=free, y=free / total if total > 0 else None, inferred=False,
        out_of_range=out_of_range, is_empty=False, n_obs=1, snapshot_id=1,
    )


def _hour_block(day: int, frees: list[int], total: int = 100) -> list[GridStep]:
    """Steps 11:55, 12:00, ..., 12:55 Madrid (13 steps) of ``day`` with the given F values."""
    start = _DAY0 + timedelta(days=day)
    return [_gs(start + i * GRID_STEP, f, total) for i, f in enumerate(frees)]


def _flat_days(n_days: int, *, free: int = 50, total: int = 100) -> list[GridStep]:
    """``n_days`` previous days whose 12:xx jumps are all zero (history with MAD = 0)."""
    steps: list[GridStep] = []
    for d in range(n_days):
        steps.extend(_hour_block(d, [free] * 13, total))
    return steps


def _current(
    n_prev_days: int, current_free: int, *, total: int = 100, base_free: int = 50
) -> list[GridStep]:
    """Flat history days, then the current day's 11:55 (F=base) and 12:00 (F=current_free)."""
    steps = _flat_days(n_prev_days, free=base_free, total=total)
    steps.extend(_hour_block(n_prev_days, [base_free, current_free], total))
    return steps


# --------------------------------------------------------------------------------------
# Scale floor 1/K (zero MAD)
# --------------------------------------------------------------------------------------
def test_zero_mad_one_slot_jump_is_not_q4_one() -> None:
    """MAD = 0 history: a one-slot move scores |0.01 - 0| / (1/K) = 1, not infinity."""
    steps = _current(4, 51)
    score = q4_robust_score(steps, min_history=_MIN_HISTORY)
    assert score is not None and math.isfinite(score)
    assert score == pytest.approx(1.0)
    q4 = q4_anomaly(steps, max_score=_MAX_SCORE, min_history=_MIN_HISTORY)
    assert q4 == pytest.approx(1.0 / _MAX_SCORE)
    assert q4 < 1.0


def test_zero_mad_zero_jump_scores_zero() -> None:
    steps = _current(4, 50)
    assert q4_robust_score(steps, min_history=_MIN_HISTORY) == 0.0
    assert q4_anomaly(steps, max_score=_MAX_SCORE, min_history=_MIN_HISTORY) == 0.0


def test_zero_mad_large_jump_still_scores_one() -> None:
    """The floor does not switch the detector off: a 40-slot jump scores 40 > max -> q4 = 1."""
    steps = _current(4, 90)
    assert q4_robust_score(steps, min_history=_MIN_HISTORY) == pytest.approx(40.0)
    assert q4_anomaly(steps, max_score=_MAX_SCORE, min_history=_MIN_HISTORY) == 1.0


def test_no_score_is_ever_infinite() -> None:
    steps = _current(4, 51)
    assert all(s is None or math.isfinite(s) for s in q4_robust_scores(steps, min_history=1))


def test_floor_uses_the_capacity_of_the_current_step() -> None:
    """K of the current step: K = 10 gives floor 0.1, so one slot (0.1) scores 1 as well."""
    steps = _current(4, 6, total=10, base_free=5)
    assert q4_robust_score(steps, min_history=_MIN_HISTORY) == pytest.approx(1.0)


def test_floor_applies_when_mad_is_below_one_slot() -> None:
    """A positive MAD smaller than 1/K is also floored (scale = max(1.4826 MAD, 1/K))."""
    # K = 1000: jumps of 0 or 1 slot (0.001). MAD = 0.0005 -> 1.4826 MAD < 1/K = 0.001.
    hist = [0.0, 0.001, 0.0, 0.001]
    median, raw_scale = detectors._robust_location_scale(hist)
    assert raw_scale < 1.0 / 1000
    assert detectors._q4_scale(raw_scale, 1000) == pytest.approx(1.0 / 1000)
    # A MAD larger than one slot is kept as is.
    assert detectors._q4_scale(0.05, 100) == pytest.approx(0.05)
    assert median == pytest.approx(0.0005)


# --------------------------------------------------------------------------------------
# Hourly "same time of day" bucket, previous days only
# --------------------------------------------------------------------------------------
def _varied_days(n_days: int) -> list[GridStep]:
    """Each day 11:55..12:55 Madrid with F = 50 + d + i (12 jumps of +1/K per hour)."""
    steps: list[GridStep] = []
    for d in range(n_days):
        steps.extend(_hour_block(d, [40 + d + i for i in range(13)]))
    return steps


def test_hourly_bucket_groups_the_twelve_steps_of_the_hour() -> None:
    """At 12:25 on day 4 the history is the 12 jumps (12:00..12:55) of each of days 0-3 = 48."""
    steps = _varied_days(4)
    today = _hour_block(4, [50, 52, 49, 49, 50, 51, 50])  # 11:55 .. 12:25 Madrid
    steps.extend(today)
    history = detectors._same_time_jumps(steps)
    assert len(history) == 4 * 12
    assert history == pytest.approx([0.01] * 48)


def test_history_excludes_jumps_of_the_same_day() -> None:
    """Earlier jumps of the current day at the same hour are not "dias previos"."""
    base = _varied_days(3)
    early = [*base, *_hour_block(3, [50, 51])]  # 12:00 on day 3: first jump of the day
    late = [*base, *_hour_block(3, [50, 90, 10, 90, 10, 51])]  # 12:20 after big same-day jumps
    assert detectors._same_time_jumps(early) == detectors._same_time_jumps(late)


def test_history_excludes_other_hours() -> None:
    """A jump at 11:xx or 13:xx on previous days does not enter the 12:xx history."""
    steps = _varied_days(3)
    with_other = list(steps)
    # 13:00 Madrid on each day: one more step after 12:55 with a large jump.
    for d in range(3):
        last = _DAY0 + timedelta(days=d) + 12 * GRID_STEP
        idx = next(i for i, s in enumerate(with_other) if s.grid_utc == last)
        with_other.insert(idx + 1, _gs(last + GRID_STEP, 5))
    tail = _hour_block(3, [50, 51])
    assert detectors._same_time_jumps([*steps, *tail]) == detectors._same_time_jumps(
        [*with_other, *tail]
    )


def test_min_history_counts_distinct_previous_days() -> None:
    """One previous day gives 12 jumps at that hour but only 1 day: below min_history = 3."""
    one_day = [*_varied_days(1), *_hour_block(1, [50, 51])]
    assert len(detectors._same_time_jumps(one_day)) == 12
    assert q4_robust_score(one_day, min_history=3) is None
    assert q4_robust_score(one_day, min_history=1) is not None
    three_days = [*_varied_days(3), *_hour_block(3, [50, 51])]
    assert q4_robust_score(three_days, min_history=3) is not None


def test_series_equals_detector_on_prefixes_with_hourly_bucket() -> None:
    steps = [*_varied_days(4), *_hour_block(4, [50, 52, 49, 90, 50, 51, 50])]
    series = q4_anomaly_series(steps, max_score=_MAX_SCORE, min_history=_MIN_HISTORY)
    each = [
        q4_anomaly(steps[: i + 1], max_score=_MAX_SCORE, min_history=_MIN_HISTORY)
        for i in range(len(steps))
    ]
    assert series == each


# --------------------------------------------------------------------------------------
# Injectable magnitude |dF|/K of the benchmark levels (D-032 3)
# --------------------------------------------------------------------------------------
def test_jump_magnitudes_follow_the_q4_admissibility() -> None:
    """|F_t - F_{t-1}| / K_t where q4 has a jump; None at holes, out of range, non-contiguous."""
    t0 = _DAY0
    hole = _gs(t0 + 3 * GRID_STEP, 0)
    hole = GridStep(
        grid_utc=hole.grid_utc, last_modified=None, fetched_utc=None, total=None, free=None,
        y=None, inferred=False, out_of_range=False, is_empty=True, n_obs=0,
    )
    steps = [
        _gs(t0, 50),
        _gs(t0 + GRID_STEP, 47),  # |dF|/K = 3/100
        _gs(t0 + 2 * GRID_STEP, 48, total=80),  # K changes: |dF| / K_t = 1/80
        hole,
        _gs(t0 + 4 * GRID_STEP, 40),  # after a hole: None
        _gs(t0 + 5 * GRID_STEP, -2),  # out of range: None
        _gs(t0 + 6 * GRID_STEP, 41),  # recovery after F<0: None
        _gs(t0 + 8 * GRID_STEP, 45),  # not contiguous (a missing grid step): None
    ]
    mags = detectors.q4_jump_magnitudes(steps)
    assert mags == [None, pytest.approx(0.03), pytest.approx(1 / 80), None, None, None, None, None]
    # Exactly the steps where q4 has a current jump.
    contexts = detectors._q4_scan(steps, all_steps=True)
    assert [m is not None for m in mags] == [c.jump is not None for c in contexts]
