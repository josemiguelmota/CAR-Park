"""Hourly demand table for the H5 high/low demand regime (D-052 B7)."""
from __future__ import annotations

import statistics
from datetime import UTC, datetime, timedelta

import pytest

from carpark.data.grid import GRID_STEP, GridStep
from carpark.protocol import demanda_horaria

# 2026-12-07 00:00 Madrid = 2026-12-06 23:00 UTC (UTC+1 in December).
_DAY0_LOCAL_MIDNIGHT_UTC = datetime(2026, 12, 6, 23, 0, tzinfo=UTC)


def _step(t: datetime, free: int | None, total: int | None) -> GridStep:
    empty = free is None
    out = (not empty) and total is not None and (free < 0 or free > total or total <= 0)
    return GridStep(
        grid_utc=t,
        last_modified=None if empty else t,
        fetched_utc=None if empty else t,
        total=None if empty else total,
        free=free,
        y=None if empty or total is None else free / total,
        inferred=False,
        out_of_range=out,
        is_empty=empty,
        n_obs=0 if empty else 1,
    )


def _day(free_by_local_hour: dict[int, int], total: int) -> list[GridStep]:
    """One local day: one step at the start of every local hour with the given F."""
    return [
        _step(_DAY0_LOCAL_MIDNIGHT_UTC + timedelta(hours=h), free_by_local_hour[h], total)
        for h in range(24)
    ]


def test_occupancy_uses_k_in_force_and_local_madrid_hour() -> None:
    # Series a: K = 10, F = 10 - h % 10 -> occupancy (h % 10) / 10 at local hour h.
    a = _day({h: 10 - h % 10 for h in range(24)}, 10)
    # Series b: K = 4, constant F = 1 -> occupancy 0.75 everywhere.
    b = _day(dict.fromkeys(range(24), 1), 4)
    out = demanda_horaria.compute_group({"a": a, "b": b}, include_guids={"a", "b"})
    ra = out["value"]["a"]
    # The first step is 23:00 UTC = 00:00 Madrid: hour 0 must hold F = 10 (occupancy 0).
    assert ra["mean_occupancy_by_hour"][0] == pytest.approx(0.0)
    assert ra["mean_occupancy_by_hour"][9] == pytest.approx(0.9)
    assert ra["mean_occupancy_by_hour"][23] == pytest.approx(0.3)
    assert ra["n_steps_by_hour"] == [1] * 24
    assert out["value"]["b"]["mean_occupancy_by_hour"] == [pytest.approx(0.75)] * 24


def test_capacity_change_within_series() -> None:
    t = _DAY0_LOCAL_MIDNIGHT_UTC
    steps = _day(dict.fromkeys(range(24), 5), 10)
    # Second step in hour 0 with a different K: occupancy 1 - 5/20 = 0.75; first is 0.5.
    steps.insert(1, _step(t + GRID_STEP, 5, 20))
    out = demanda_horaria.compute_group({"a": steps}, include_guids={"a"})
    row = out["value"]["a"]
    assert row["mean_occupancy_by_hour"][0] == pytest.approx(0.625)
    assert row["n_steps_by_hour"][0] == 2


def test_out_of_range_and_empty_steps_are_excluded() -> None:
    t = _DAY0_LOCAL_MIDNIGHT_UTC
    steps = _day(dict.fromkeys(range(24), 5), 10)
    steps.insert(1, _step(t + GRID_STEP, -3, 10))  # F < 0
    steps.insert(2, _step(t + 2 * GRID_STEP, 12, 10))  # F > K
    steps.insert(3, _step(t + 3 * GRID_STEP, None, None))  # hole
    out = demanda_horaria.compute_group({"a": steps}, include_guids={"a"})
    row = out["value"]["a"]
    assert row["n_steps_by_hour"][0] == 1
    assert row["mean_occupancy_by_hour"][0] == pytest.approx(0.5)


def test_threshold_is_median_of_24_hourly_means_and_ties_are_low() -> None:
    # Occupancy 0.1 at hours 0..5, 0.5 at hours 6..18 (13 hours, ties with the median), 0.9 at
    # hours 19..23.
    k = 10
    free = {h: (9 if h < 6 else 5 if h < 19 else 1) for h in range(24)}
    out = demanda_horaria.compute_group({"a": _day(free, k)}, include_guids={"a"})
    row = out["value"]["a"]
    means = [1 - free[h] / k for h in range(24)]
    assert row["threshold"] == pytest.approx(statistics.median(means))
    assert row["threshold"] == pytest.approx(0.5)
    # Equality to the median counts as low: only 19..23 are high.
    assert row["high_demand_hours"] == [19, 20, 21, 22, 23]


def test_high_hours_are_strictly_above_threshold() -> None:
    k = 10
    free = {h: (2 if 8 <= h < 20 else 8) for h in range(24)}  # 12 busy hours, 12 quiet
    free[3] = 9
    out = demanda_horaria.compute_group({"a": _day(free, k)}, include_guids={"a"})
    row = out["value"]["a"]
    assert row["threshold"] == pytest.approx(0.5)  # median of 11 x 0.2, 1 x 0.1, 12 x 0.8
    assert row["high_demand_hours"] == list(range(8, 20))


def test_only_main_analysis_series() -> None:
    a = _day(dict.fromkeys(range(24), 5), 10)
    out = demanda_horaria.compute_group({"a": a, "frozen": a}, include_guids={"a"})
    assert set(out["value"]) == {"a"}


def test_hour_without_valid_steps_is_error_unless_provisional() -> None:
    steps = [s for s in _day(dict.fromkeys(range(24), 5), 10) if s.grid_utc.hour != 4]
    with pytest.raises(ValueError, match="no valid steps"):
        demanda_horaria.compute_group({"a": steps}, include_guids={"a"}, provisional=False)
    out = demanda_horaria.compute_group({"a": steps}, include_guids={"a"}, provisional=True)
    assert out["series_with_empty_hours"] == {"a": [5]}  # 04 UTC = 05 Madrid
    row = out["value"]["a"]
    assert row["mean_occupancy_by_hour"][5] is None
    assert row["n_steps_by_hour"][5] == 0


def test_note_states_rule() -> None:
    out = demanda_horaria.compute_group({}, include_guids=set(), provisional=False)
    note = out["justification"]
    assert "D-052 B7" in note
    assert "median of its 24 hourly means" in note
    assert out["provisional"] is False


def test_exact_arithmetic_tie_with_k3_and_k7() -> None:
    """D-053: hourly means and the median are exact rationals (K = 3 and K = 7).

    Hours 0..11 have one step with K = 3, F = 1 (occupancy 2/3). Hours 12..23 average two steps,
    K = 7 F = 3 (4/7) and K = 21 F = 5 (16/21): (4/7 + 16/21) / 2 = 2/3 exactly. Every hour ties
    with the median 2/3, so none is high. In float, 1 - 1/3 and (1 - 3/7 + 1 - 5/21) / 2 differ in
    the last bit, so a float comparison would mark hours 0..11 as high.
    """
    from fractions import Fraction

    t0 = _DAY0_LOCAL_MIDNIGHT_UTC
    steps: list[GridStep] = []
    for h in range(24):
        t = t0 + timedelta(hours=h)
        if h < 12:
            steps.append(_step(t, 1, 3))
        else:
            steps.append(_step(t, 3, 7))
            steps.append(_step(t + GRID_STEP, 5, 21))
    float_a = 1 - 1 / 3
    float_b = ((1 - 3 / 7) + (1 - 5 / 21)) / 2
    assert float_a != float_b  # the case is only meaningful if float gets it wrong
    out = demanda_horaria.compute_group({"a": steps}, include_guids={"a"})
    row = out["value"]["a"]
    assert row["threshold_fraction"] == "2/3"
    assert Fraction(row["threshold_fraction"]) == Fraction(2, 3)
    assert row["high_demand_hours"] == []
    assert "exact rational arithmetic (D-053)" in out["justification"]


def test_exact_threshold_strictly_above() -> None:
    k = 7
    free = {h: (6 if h < 12 else 3) for h in range(24)}  # 1/7 and 4/7: median 5/14
    out = demanda_horaria.compute_group({"a": _day(free, k)}, include_guids={"a"})
    row = out["value"]["a"]
    assert row["threshold_fraction"] == "5/14"
    assert row["threshold"] == pytest.approx(5 / 14)
    assert row["high_demand_hours"] == list(range(12, 24))
