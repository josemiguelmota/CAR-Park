"""D-031 (4)-(6): the CURRENT jump of q4 needs a contiguous, in-range previous step.

spec q4 scores the "salto respecto al paso anterior". D-031 (4) fixes what "previous step" means:
the grid step exactly one ``GRID_STEP`` before the current one, with data and inside [0, K]. When
there is no such step, q4 = 0 for the current step: an outage is measured by q1 and the recovery
after an F<0 artefact does not score twice. A current value outside [0, K] still gives q4 = 1.

q4 reads the causal grid (D-025: only q3, q5, q6 follow the publication in force).

Cases B and C are those of the revisor-metodologico addendum to D-031.
"""

from __future__ import annotations

import random
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from carpark.data.grid import GRID_STEP, GridStep
from carpark.quality.detectors import (
    q1_absence,
    q4_anomaly,
    q4_anomaly_series,
    q4_robust_score,
)

_K = 100
_MAX_SCORE = 10.0
_MIN_HISTORY = 3
_STEPS_PER_DAY = 288
_DROP_STEPS = 36  # 3 hours of 5-minute steps


def _gs(grid_utc: datetime, free: int, total: int = _K) -> GridStep:
    out_of_range = total <= 0 or free < 0 or free > total
    lm = grid_utc + timedelta(seconds=6)
    return GridStep(
        grid_utc=grid_utc, last_modified=lm, fetched_utc=lm + timedelta(seconds=1),
        total=total, free=free, y=free / total if total > 0 else None, inferred=False,
        out_of_range=out_of_range, is_empty=False, n_obs=1, snapshot_id=1,
    )


def _hole(step: GridStep) -> GridStep:
    return replace(
        step, last_modified=None, fetched_utc=None, total=None, free=None, y=None,
        out_of_range=False, is_empty=True, n_obs=0, snapshot_id=None,
    )


_RNG = random.Random(20261212)  # explicit seed: deterministic synthetic occupancy
_FREES = [50 + _RNG.randint(-3, 3) for _ in range(10 * 288)]


def _free_pattern(i: int) -> int:
    """Seeded i.i.d. noise around 50: small, varied 5-minute jumps (non-zero MAD)."""
    return _FREES[i]


def _contiguous_days(n_days: int, start: datetime) -> list[GridStep]:
    """``n_days`` full days of contiguous grid steps (like ``build_series_steps`` output)."""
    return [_gs(start + i * GRID_STEP, _free_pattern(i)) for i in range(n_days * _STEPS_PER_DAY)]


_START = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)


def _q4_each(steps: list[GridStep]) -> list[float]:
    """q4 at every prefix (what a causal caller sees step by step)."""
    return [
        q4_anomaly(steps[: i + 1], max_score=_MAX_SCORE, min_history=_MIN_HISTORY)
        for i in range(len(steps))
    ]


def test_series_equals_step_by_step() -> None:
    """q4_anomaly_series is the same detector as q4_anomaly applied to every causal prefix."""
    steps = _contiguous_days(4, _START)[: 3 * _STEPS_PER_DAY + 40]
    steps[-10] = _gs(steps[-10].grid_utc, -7)
    steps[-20] = _hole(steps[-20])
    series = q4_anomaly_series(steps, max_score=_MAX_SCORE, min_history=_MIN_HISTORY)
    assert series == _q4_each(steps)


def test_three_hour_outage_scores_zero_during_and_right_after() -> None:
    """D-031 (6): during a 3 h outage and on the first step after it, q4 = 0 (q1 measures it)."""
    steps = _contiguous_days(5, _START)
    start = 4 * _STEPS_PER_DAY + 132  # 11:00 UTC on day 5 (12:00 Madrid, activity hours)
    for i in range(start, start + _DROP_STEPS):
        steps[i] = _hole(steps[i])
    after = start + _DROP_STEPS
    # Make the recovery level far from the pre-outage level: a big apparent "jump".
    steps[after] = _gs(steps[after].grid_utc, 95)
    steps = steps[: after + 1]

    q4 = _q4_each(steps)
    window = range(start, after + 1)
    assert all(q4[i] == 0.0 for i in window)
    q1 = [q1_absence(steps[: i + 1], window_min=60) for i in window]
    assert max(q1) > 0.0  # q1 does see the outage ...
    assert {q4[i] for i in window} == {0.0}  # ... q4 does not: zero covariance with q1 here

    # Not vacuous: had the step before the recovery been a contiguous valid step at the
    # pre-outage level, the same recovery value would have scored.
    ref = list(steps)
    ref[after - 1] = _gs(ref[after - 1].grid_utc, steps[start - 1].free or 0)
    assert q4_anomaly(ref, max_score=_MAX_SCORE, min_history=_MIN_HISTORY) > 0.0


def test_case_c_first_step_after_three_hour_gap_is_zero() -> None:
    """Reviewer case C: first step after a 3 h hole -> q4 = 0 (no contiguous previous step)."""
    steps = _contiguous_days(4, _START)
    start = 3 * _STEPS_PER_DAY + 132
    gap = [_hole(s) for s in steps[start : start + _DROP_STEPS]]
    after = _gs(steps[start + _DROP_STEPS].grid_utc, 5)
    series = [*steps[:start], *gap, after]
    assert q4_anomaly(series, max_score=_MAX_SCORE, min_history=_MIN_HISTORY) == 0.0
    assert q4_robust_score(series, min_history=_MIN_HISTORY) is None
    # Same if the hole is simply missing from the list (non-contiguous previous step).
    no_holes = [*steps[:start], after]
    assert q4_anomaly(no_holes, max_score=_MAX_SCORE, min_history=_MIN_HISTORY) == 0.0


def test_case_b_recovery_after_negative_free_is_zero() -> None:
    """Reviewer case B: the step that recovers after an F<0 artefact gives q4 = 0."""
    steps = _contiguous_days(4, _START)
    bad = 3 * _STEPS_PER_DAY + 132
    steps[bad] = _gs(steps[bad].grid_utc, -30)
    steps = steps[: bad + 2]  # ..., valid, F<0, recovery
    q4 = _q4_each(steps)
    assert q4[bad] == 1.0  # the artefact itself (spec: out of [0, K] -> 1)
    assert q4[bad + 1] == 0.0  # the recovery does not score a second time
    assert q4_robust_score(steps, min_history=_MIN_HISTORY) is None


@pytest.mark.parametrize("free", [-1, -30, _K + 1])
def test_current_out_of_range_still_scores_one(free: int) -> None:
    steps = _contiguous_days(4, _START)[: 3 * _STEPS_PER_DAY + 133]
    steps[-1] = _gs(steps[-1].grid_utc, free)
    assert q4_anomaly(steps, max_score=_MAX_SCORE, min_history=_MIN_HISTORY) == 1.0
    # The raw robust score is not defined for it (it does not enter the q4 maximum).
    assert q4_robust_score(steps, min_history=_MIN_HISTORY) is None


def test_large_contiguous_jump_still_scores() -> None:
    """The detector is not switched off: a big contiguous in-range jump scores (here capped)."""
    steps = _contiguous_days(4, _START)[: 3 * _STEPS_PER_DAY + 133]
    prev = steps[-2]
    assert prev.free is not None
    steps[-1] = _gs(steps[-1].grid_utc, min(_K, prev.free + 45))
    score = q4_robust_score(steps, min_history=_MIN_HISTORY)
    assert score is not None and score > _MAX_SCORE
    assert q4_anomaly(steps, max_score=_MAX_SCORE, min_history=_MIN_HISTORY) == 1.0
    # An ordinary jump (+1 slot) at the same instant scores below the cap.
    steps[-1] = _gs(steps[-1].grid_utc, prev.free + 1)
    assert 0.0 <= q4_anomaly(steps, max_score=_MAX_SCORE, min_history=_MIN_HISTORY) < 1.0


def test_previous_out_of_range_above_capacity_gives_zero() -> None:
    steps = _contiguous_days(4, _START)[: 3 * _STEPS_PER_DAY + 133]
    steps[-2] = _gs(steps[-2].grid_utc, _K + 20)
    assert q4_anomaly(steps, max_score=_MAX_SCORE, min_history=_MIN_HISTORY) == 0.0
