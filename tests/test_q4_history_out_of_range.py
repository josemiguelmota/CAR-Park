"""D-031 (3): the q4 robust scale ignores out-of-range steps in its jump history.

spec q4: an out-of-range CURRENT value (outside [0, K]) scores 1 -- unchanged. The history of
same-time-of-day jumps behind the robust location/scale (median, 1.4826 * MAD) excludes steps with
``GridStep.out_of_range`` (F<0, F>K or K<=0) in both roles, as the jump's target or as its
origin (D-027 b). An out-of-range step therefore behaves like a hole in the history. Since D-031 (5)
the protocol's q4 levels and maximum use this same detector code.

Each test also checks that the artefact WOULD have changed the robust statistics had it been
included (the "naive" list), so the equality is not vacuous.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from carpark.data.grid import GRID_STEP, GridStep
from carpark.quality import detectors
from carpark.quality.detectors import QualityConfig, compute_quality, q4_anomaly

_K = 100
_MAX_SCORE = 10.0
_MIN_HISTORY = 3

# Winter: 11:00 UTC == 12:00 Madrid. Each day has steps at 11:50, 11:55 and 12:00 Madrid, so the
# 12:00 jump is the only one in the 12:xx hourly bucket (D-032 2) and the history of the current
# 12:00 step is exactly the five 12:00 jumps below.
_DAY_FREES: dict[int, list[int]] = {
    1: [40, 42, 45],  # 12:00 jump +0.03
    2: [50, 51, 50],  # -0.01
    3: [30, 33, 37],  # +0.04
    4: [60, 60, 62],  # +0.02
    5: [20, 22, 22],  # 0.00
}
_CURRENT_FREES = [50, 50, 55]  # 11:50, 11:55, 12:00 on 2026-12-06 (current jump +0.05)


def _gs(grid_utc: datetime, free: int, total: int = _K) -> GridStep:
    """A filled grid step; ``out_of_range`` with the project-wide rule of carpark.data.grid."""
    out_of_range = total <= 0 or free < 0 or free > total
    y = free / total if total > 0 else None
    lm = grid_utc + timedelta(seconds=6)
    return GridStep(
        grid_utc=grid_utc,
        last_modified=lm,
        fetched_utc=lm + timedelta(seconds=1),
        total=total,
        free=free,
        y=y,
        inferred=False,
        out_of_range=out_of_range,
        is_empty=False,
        n_obs=1,
        snapshot_id=1,
    )


def _hole(step: GridStep) -> GridStep:
    return replace(
        step, last_modified=None, fetched_utc=None, total=None, free=None, y=None,
        out_of_range=False, is_empty=True, n_obs=0, snapshot_id=None,
    )


def _day_start(day: int) -> datetime:
    return datetime(2026, 11, 30, 10, 50, tzinfo=UTC) + timedelta(days=day)  # 11:50 Madrid


def _series(day_frees: dict[int, list[int]], current: list[int] | None = None) -> list[GridStep]:
    steps: list[GridStep] = []
    for day in sorted(day_frees):
        start = _day_start(day)
        steps.extend(_gs(start + i * GRID_STEP, f) for i, f in enumerate(day_frees[day]))
    start = _day_start(6)
    steps.extend(_gs(start + i * GRID_STEP, f) for i, f in enumerate(current or _CURRENT_FREES))
    return steps


def _index(steps: list[GridStep], day: int, slot: int) -> int:
    target = _day_start(day) + slot * GRID_STEP
    return next(i for i, s in enumerate(steps) if s.grid_utc == target)


def _location_scale(steps: list[GridStep]) -> tuple[list[float], float, float]:
    history = detectors._same_time_jumps(steps)
    median, scale = detectors._robust_location_scale(history)
    return history, median, scale


def _q4(steps: list[GridStep]) -> float:
    return q4_anomaly(steps, max_score=_MAX_SCORE, min_history=_MIN_HISTORY)


def test_reference_history_is_what_we_think() -> None:
    history, median, scale = _location_scale(_series(_DAY_FREES))
    assert history == pytest.approx([0.03, -0.01, 0.04, 0.02, 0.0])
    assert median == pytest.approx(0.02)
    assert scale == pytest.approx(1.4826 * 0.02)


def test_scale_same_with_and_without_negative_step_as_jump_origin() -> None:
    """F<0 at 11:55 (origin of the 12:00 jump) on day 3 == that step being a hole."""
    with_bad = _series(_DAY_FREES)
    i = _index(with_bad, 3, 1)
    with_bad[i] = _gs(with_bad[i].grid_utc, -30)
    assert with_bad[i].out_of_range
    without = list(with_bad)
    without[i] = _hole(with_bad[i])

    h_bad, med_bad, scale_bad = _location_scale(with_bad)
    h_ref, med_ref, scale_ref = _location_scale(without)
    assert h_bad == h_ref
    assert (med_bad, scale_bad) == (med_ref, scale_ref)
    assert _q4(with_bad) == _q4(without)

    # Not vacuous: had the artefact's jump 0.37 - (-0.30) entered the history, it would differ.
    naive = [0.03, -0.01, 0.67, 0.02, 0.0]
    assert detectors._robust_location_scale(naive) != (med_ref, scale_ref)


def test_scale_same_with_and_without_a_day_whose_noon_step_is_negative() -> None:
    """Adding a whole extra history day whose 12:00 step is F<0 leaves median and scale intact."""
    clean = _series(_DAY_FREES)
    extended = _series({0: [40, 40, -30], **_DAY_FREES})
    assert extended[2].out_of_range

    h_ext, med_ext, scale_ext = _location_scale(extended)
    h_ref, med_ref, scale_ref = _location_scale(clean)
    assert h_ext == h_ref
    assert scale_ext == scale_ref  # the scale requested by D-031
    assert med_ext == med_ref
    assert _q4(extended) == _q4(clean)

    naive = [-0.70, *h_ref]
    assert detectors._robust_location_scale(naive) != (med_ref, scale_ref)


def test_scale_same_with_and_without_step_above_capacity() -> None:
    """F>K at 12:00 (target of the jump) on day 4 == that step being a hole."""
    with_bad = _series(_DAY_FREES)
    i = _index(with_bad, 4, 2)
    with_bad[i] = _gs(with_bad[i].grid_utc, _K + 40)
    assert with_bad[i].out_of_range
    without = list(with_bad)
    without[i] = _hole(with_bad[i])

    h_bad, med_bad, scale_bad = _location_scale(with_bad)
    h_ref, med_ref, scale_ref = _location_scale(without)
    assert h_bad == h_ref
    assert (med_bad, scale_bad) == (med_ref, scale_ref)
    assert _q4(with_bad) == _q4(without)

    naive = [0.03, -0.01, 0.04, 0.80, 0.0]
    assert detectors._robust_location_scale(naive)[1] != scale_ref


def test_scale_same_with_and_without_nonpositive_capacity_step() -> None:
    """K<=0 is the third out-of-range case of GridStep.out_of_range; it is a hole as well."""
    with_bad = _series(_DAY_FREES)
    i = _index(with_bad, 2, 2)
    with_bad[i] = _gs(with_bad[i].grid_utc, 0, total=0)
    assert with_bad[i].out_of_range
    without = list(with_bad)
    without[i] = _hole(with_bad[i])
    assert _location_scale(with_bad) == _location_scale(without)


@pytest.mark.parametrize("free", [-5, _K + 1])
def test_current_out_of_range_value_still_scores_one(free: int) -> None:
    """spec q4 unchanged: a current value outside [0, K] gives q4 = 1, whatever the history."""
    steps = _series(_DAY_FREES, current=[50, 50, free])
    assert steps[-1].out_of_range
    assert _q4(steps) == 1.0
    # Even with no usable history at all.
    assert _q4(steps[-1:]) == 1.0


def test_compute_quality_q4_ignores_out_of_range_history() -> None:
    """End to end through compute_quality: same q4 with the artefact or with a hole."""
    config = QualityConfig(
        q1_window_min=60, q2_activity_hours=(8, 22), q4_max_score=_MAX_SCORE,
        q4_min_history_days=_MIN_HISTORY, q6_stuck_min=180.0,
    )
    with_bad = _series(_DAY_FREES)
    i = _index(with_bad, 3, 1)
    with_bad[i] = _gs(with_bad[i].grid_utc, -30)
    without = list(with_bad)
    without[i] = _hole(with_bad[i])
    now = with_bad[-1].grid_utc + timedelta(seconds=90)
    q_bad = compute_quality(with_bad, now, config)
    q_ref = compute_quality(without, now, config)
    assert q_bad.q4 == q_ref.q4
    assert 0.0 < q_ref.q4 < 1.0
