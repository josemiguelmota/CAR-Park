"""D-032 H-3/H-4/H-5: benchmark levels from the real detectors, q4 in injectable units.

* H-5: q1-q3 levels are percentiles of the real detector series (no protocol-side copy).
* H-3: q4 levels are percentiles of |dF|/K over the real steps with q4 > 0 that have a contiguous
  in-range jump; out-of-range steps (q4 = 1) are counted apart.
* H-4: the q4 maximum is an explicit input (the orchestrator passes the one ``maximo_q4``
  computed in the same run) and it is the one used.
"""

from __future__ import annotations

import random
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest

from carpark.data.grid import GRID_STEP, GridStep
from carpark.protocol import niveles_benchmark
from carpark.quality.detectors import (
    q1_absence_series,
    q2_frozen_series,
    q3_delay_series,
    q4_anomaly_series,
    q4_jump_magnitudes,
)
from conftest import level_inputs

_START = datetime(2026, 12, 6, 0, 0, tzinfo=UTC)
_K = 100


def _gs(t: datetime, free: int) -> GridStep:
    lm = t + timedelta(seconds=6)
    return GridStep(
        grid_utc=t, last_modified=lm, fetched_utc=lm + timedelta(seconds=2), total=_K, free=free,
        y=free / _K, inferred=False, out_of_range=free < 0 or free > _K, is_empty=False, n_obs=1,
        snapshot_id=1,
    )


def _hole(step: GridStep) -> GridStep:
    return replace(
        step, last_modified=None, fetched_utc=None, total=None, free=None, y=None,
        out_of_range=False, is_empty=True, n_obs=0, snapshot_id=None,
    )


def _five_days(seed: int = 7) -> list[GridStep]:
    """5 days of a seeded walk with holes, F<0 steps, frozen runs and a few large jumps."""
    rng = random.Random(seed)
    free = 50
    steps: list[GridStep] = []
    for i in range(5 * 288):
        t = _START + i * GRID_STEP
        if rng.random() < 0.6:
            free = max(0, min(_K, free + rng.randint(-2, 2)))
        if rng.random() < 0.004:
            free = max(0, min(_K, free + rng.choice([-30, 30])))
        step = _gs(t, free)
        r = rng.random()
        if r < 0.03:
            step = _hole(step)
        elif r < 0.035:
            step = _gs(t, -3)
        steps.append(step)
    return steps


def test_no_reimplementation_of_detectors_left() -> None:
    for name in ("_q1_series", "_q2_series", "_q3_series", "_q4_series"):
        assert not hasattr(niveles_benchmark, name)


def test_q1_q2_q3_levels_are_the_detector_series() -> None:
    steps = _five_days()
    observations, inputs = level_inputs({"g": steps}, activity=(9, 21))
    inputs = replace(inputs, holidays=frozenset({date(2026, 12, 8)}))
    payload = niveles_benchmark.compute_group({"g": steps}, observations, inputs)
    q1 = q1_absence_series(steps, window_min=60)
    q2 = q2_frozen_series(steps, activity_hours=(9, 21), holidays=frozenset({date(2026, 12, 8)}))
    q3 = q3_delay_series(observations["g"], [s.grid_utc + timedelta(seconds=90) for s in steps])
    levels = niveles_benchmark.percentile_levels
    assert payload["value"]["q1"] == levels(q1)
    assert payload["value"]["q2"] == levels(q2)
    assert payload["value"]["q3"] == levels(q3)
    assert payload["components"]["q2"]["n_values"] == len(steps)


def test_q4_levels_are_jump_magnitudes_of_positive_q4_steps() -> None:
    steps = _five_days()
    observations, inputs = level_inputs({"g": steps})
    payload = niveles_benchmark.compute_group({"g": steps}, observations, inputs)
    q4 = q4_anomaly_series(steps, max_score=inputs.q4_max_score, min_history=3)
    mags = q4_jump_magnitudes(steps)
    expected = [m for v, m in zip(q4, mags, strict=True) if v > 0 and m is not None]
    assert expected  # not vacuous: the 5 days reach the minimum history
    assert payload["value"]["q4"] == niveles_benchmark.percentile_levels(expected)
    # Out-of-range steps score q4 = 1 but have no injectable jump: counted apart.
    n_oor = sum(1 for s in steps if s.out_of_range)
    assert payload["components"]["q4_n_steps_out_of_range"] == n_oor > 0
    assert payload["components"]["q4"]["n_values"] == len(expected)
    # The levels are magnitudes in units of K, not detector outputs.
    assert all(0.0 <= v <= 1.0 for v in payload["value"]["q4"].values() if v is not None)


def test_q4_max_score_is_an_input_and_is_used() -> None:
    """H-4: the max passed in is the one recorded and used (the q4 output changes with it)."""
    steps = _five_days()
    obs, low = level_inputs({"g": steps}, q4_max_score=1.0)
    _, high = level_inputs({"g": steps}, q4_max_score=50.0)
    p_low = niveles_benchmark.compute_group({"g": steps}, obs, low)
    p_high = niveles_benchmark.compute_group({"g": steps}, obs, high)
    assert p_low["components"]["q4_max_score"] == 1.0
    assert p_high["components"]["q4_max_score"] == 50.0
    assert (
        p_low["components"]["q4_fraction_one_among_scored"]
        > p_high["components"]["q4_fraction_one_among_scored"]
    )
    with pytest.raises(TypeError):
        niveles_benchmark.compute_group({"g": steps})  # type: ignore[call-arg]


def test_series_without_activity_window_is_left_out_of_q2_and_reported() -> None:
    steps = _five_days()
    observations, inputs = level_inputs({"g": steps, "h": steps})
    inputs = replace(inputs, activity_by_guid={"g": (8, 22), "h": None})
    payload = niveles_benchmark.compute_group({"g": steps, "h": steps}, observations, inputs)
    assert payload["components"]["q2_series_without_activity_window"] == ["h"]
    assert payload["components"]["q2"]["n_values"] == len(steps)
    assert payload["components"]["q1"]["n_values"] == 2 * len(steps)
