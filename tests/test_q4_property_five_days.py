"""D-032 (6): cheap seeded property test of q4 over 5 days, past the minimum history.

The random-state fuzz never reaches ``min_history`` days, so the q4 arithmetic is checked here on a
5-day seeded series with holes, F<0 steps, flat nights (zero-MAD histories) and a capacity change:

* causality: mutating the steps after i never changes q4 at steps <= i;
* ``q4_anomaly_series`` equals ``q4_anomaly`` on each prefix;
* q4 = 1 on every out-of-range step (spec);
* q4 = 0 on the first step after a hole and on the recovery after an F<0 step (D-031 4);
* the scale is never below one slot: score = |jump - median| / max(1.4826 MAD, 1/K) (D-032 2).
"""

from __future__ import annotations

import math
import random
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from carpark.data.grid import GRID_STEP, GridStep
from carpark.quality import detectors
from carpark.quality.detectors import q4_anomaly, q4_anomaly_series, q4_robust_scores

_SEED = 20261213
_MAX_SCORE = 5.0
_MIN_HISTORY = 3
_START = datetime(2026, 12, 6, 23, 0, tzinfo=UTC)  # 00:00 Madrid
_N = 5 * 288


def _gs(t: datetime, free: int, total: int) -> GridStep:
    lm = t + timedelta(seconds=6)
    return GridStep(
        grid_utc=t, last_modified=lm, fetched_utc=lm + timedelta(seconds=2), total=total,
        free=free, y=free / total, inferred=False, out_of_range=free < 0 or free > total,
        is_empty=False, n_obs=1, snapshot_id=1,
    )


def _hole(step: GridStep) -> GridStep:
    return replace(
        step, last_modified=None, fetched_utc=None, total=None, free=None, y=None,
        out_of_range=False, is_empty=True, n_obs=0, snapshot_id=None,
    )


def _series(seed: int = _SEED) -> list[GridStep]:
    rng = random.Random(seed)
    steps: list[GridStep] = []
    free = 30
    for i in range(_N):
        t = _START + i * GRID_STEP
        local_hour = (t + timedelta(hours=1)).hour
        total = 60 if i < 3 * 288 else 50  # capacity change on day 4 (variable K)
        if 8 <= local_hour < 21:
            free += rng.randint(-3, 3)
        elif rng.random() < 0.05:
            free += rng.choice([-1, 1])  # flat nights with rare one-slot moves (zero MAD)
        if rng.random() < 0.003:
            free += rng.choice([-20, 20])  # rare large jumps
        free = max(0, min(total, free))
        step = _gs(t, free, total)
        r = rng.random()
        if r < 0.02:
            step = _hole(step)
        elif r < 0.03:
            step = _gs(t, -rng.randint(1, 4), total)
        steps.append(step)
    return steps


_STEPS = _series()
_Q4 = q4_anomaly_series(_STEPS, max_score=_MAX_SCORE, min_history=_MIN_HISTORY)
_SCORES = q4_robust_scores(_STEPS, min_history=_MIN_HISTORY)


def test_fixture_reaches_the_minimum_history_and_is_not_trivial() -> None:
    scored = [s for s in _SCORES if s is not None]
    assert len(scored) > 500
    assert any(0.0 < v < 1.0 for v in _Q4)
    assert any(v == 1.0 for v, s in zip(_Q4, _STEPS, strict=True) if not s.out_of_range)
    assert any(s.is_empty for s in _STEPS) and any(s.out_of_range for s in _STEPS)


def test_series_equals_detector_on_prefixes() -> None:
    special = {
        i for i in range(1, _N)
        if _STEPS[i - 1].is_empty or _STEPS[i - 1].out_of_range or _STEPS[i].out_of_range
    }
    sample = sorted(special | set(range(0, _N, 7)))
    for i in sample:
        expected = q4_anomaly(_STEPS[: i + 1], max_score=_MAX_SCORE, min_history=_MIN_HISTORY)
        assert _Q4[i] == expected, i


@pytest.mark.parametrize("cut_day", [3, 4])
def test_mutating_the_future_never_changes_the_past(cut_day: int) -> None:
    cut = cut_day * 288 + 100
    other = _series(seed=_SEED + 1)
    mutated = [*_STEPS[: cut + 1], *other[cut + 1 :]]
    q4_mut = q4_anomaly_series(mutated, max_score=_MAX_SCORE, min_history=_MIN_HISTORY)
    assert q4_mut[: cut + 1] == _Q4[: cut + 1]
    assert q4_mut[cut + 1 :] != _Q4[cut + 1 :]  # not vacuous


def test_out_of_range_steps_score_one() -> None:
    assert all(v == 1.0 for v, s in zip(_Q4, _STEPS, strict=True) if s.out_of_range)


def test_zero_after_holes_and_after_negative_recoveries() -> None:
    after = [
        i for i in range(1, _N)
        if (_STEPS[i - 1].is_empty or _STEPS[i - 1].out_of_range)
        and not _STEPS[i].is_empty and not _STEPS[i].out_of_range
    ]
    assert len(after) > 20
    assert all(_Q4[i] == 0.0 and _SCORES[i] is None for i in after)


def test_scale_is_never_below_one_slot() -> None:
    checked = 0
    floored = 0
    for i, score in enumerate(_SCORES):
        if score is None:
            continue
        assert math.isfinite(score)
        if i % 5:
            continue
        step, prev = _STEPS[i], _STEPS[i - 1]
        assert step.y is not None and prev.y is not None and step.total is not None
        history = detectors._same_time_jumps(_STEPS[: i + 1])
        median, raw_scale = detectors._robust_location_scale(history)
        scale = max(raw_scale, 1.0 / step.total)
        floored += raw_scale < 1.0 / step.total
        assert score == pytest.approx(abs((step.y - prev.y) - median) / scale)
        assert score <= abs((step.y - prev.y) - median) * step.total + 1e-9
        checked += 1
    assert checked > 100
    assert floored > 10  # not vacuous: zero/small-MAD histories do occur (flat nights)
