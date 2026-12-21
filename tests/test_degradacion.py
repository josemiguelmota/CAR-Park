"""Descriptive share of degraded development steps, by car-park type (D-053, review M-2)."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from carpark.data.grid import GRID_STEP, GridStep
from carpark.data.reader import Observation
from carpark.protocol import degradacion

_OFFSET = timedelta(seconds=90)
# 2026-12-07 08:00 Madrid = 07:00 UTC (a Monday, inside an 08-22 activity window).
_T0 = datetime(2026, 12, 7, 7, 0, tzinfo=UTC)
_N = 36  # 3 hours


def _step(i: int, free: int | None, total: int = 10) -> GridStep:
    t = _T0 + i * GRID_STEP
    if free is None:
        return GridStep(
            grid_utc=t, last_modified=None, fetched_utc=None, total=None, free=None, y=None,
            inferred=False, out_of_range=False, is_empty=True, n_obs=0,
        )
    lm = t + timedelta(seconds=2)
    return GridStep(
        grid_utc=t, last_modified=lm, fetched_utc=lm, total=total, free=free, y=free / total,
        inferred=False, out_of_range=not 0 <= free <= total, is_empty=False, n_obs=1,
    )


def _obs(guid: str, steps: list[GridStep]) -> list[Observation]:
    return [
        Observation(
            section_guid=guid, last_modified=s.last_modified, fetched_utc=s.fetched_utc,
            snapshot_id=i, total=s.total, free=s.free, state=None, n_items=None,
            n_items_free=None, n_items_occ=None, n_items_other=None, inferred=False,
        )
        for i, s in enumerate(steps)
        if s.last_modified is not None and s.fetched_utc is not None
    ]


def _moving(n: int = _N) -> list[int | None]:
    return [4 + (i % 2) for i in range(n)]  # changes at every step: q2 = 0


def _run(
    frees: dict[str, list[int | None]],
    *,
    types: dict[str, str] | None = None,
    q2_zero: frozenset[str] = frozenset(),
    windows: dict[str, tuple[int, int] | None] | None = None,
    observations: dict[str, list[Observation]] | None = None,
) -> dict[str, object]:
    steps = {g: [_step(i, f) for i, f in enumerate(fr)] for g, fr in frees.items()}
    obs = observations or {g: _obs(g, s) for g, s in steps.items()}
    return degradacion.compute_group(
        steps, obs,
        type_by_guid=types or dict.fromkeys(frees, "street"),
        include_guids=set(frees),
        q2_zero_guids=q2_zero,
        activity_by_guid=windows or dict.fromkeys(frees, (8, 22)),
        holidays=frozenset(),
        q4_max_score=5.0,
        emission_offset=_OFFSET,
        provisional=True,
    )


def _total(out: dict[str, object]) -> dict[str, object]:
    return out["value"]["total"]  # type: ignore[index, no-any-return]


def test_clean_series_has_no_degraded_step() -> None:
    out = _run({"a": _moving()})
    total = _total(out)
    assert total["n_steps"] == _N
    assert total["n_degraded"] == 0
    assert total["pct_degraded"] == 0.0


def test_q1_hole_degrades_the_hole_and_the_next_hour() -> None:
    frees = _moving()
    frees[10] = None
    out = _run({"a": frees})
    total = _total(out)
    # Steps 10..21 see the hole inside the 60-min window (12 steps).
    assert total["triggers"]["q1"] == 12
    assert total["n_degraded"] == 12


def test_q3_age_over_10_min_degrades() -> None:
    frees = _moving()
    steps = [_step(i, f) for i, f in enumerate(frees)]
    obs = _obs("a", steps)
    # Steps 20..23 are published 11 min late: at s + 90 s the datum in force is older than 10 min.
    late = {20, 21, 22, 23}
    obs = [o for o in obs if o.snapshot_id not in late]
    out = _run({"a": frees}, observations={"a": obs})
    trig = _total(out)["triggers"]
    # The datum in force at 20..23 + 90 s is step 19's (lm 19 + 2 s): ages 6.5, 11.5, 16.5, 21.5.
    assert trig["q3"] == 3
    assert trig["q1"] == 0  # the grid view itself is untouched in this synthetic case


def test_q4_out_of_range_degrades() -> None:
    frees = _moving()
    frees[5] = -2
    out = _run({"a": frees})
    trig = _total(out)["triggers"]
    assert trig["q4"] == 1


def test_q2_frozen_half_window_degrades_only_when_q2_is_active() -> None:
    # Unchanged for 4 h in the activity window: q2 = active minutes / 360 reaches 0.5 after 3 h.
    long: list[int | None] = [5] * 48
    out = _run({"a": long})
    n_q2 = _total(out)["triggers"]["q2"]
    assert 1 <= n_q2 <= 48 - 35  # only the steps of the run's last hour or so
    # Same series with the first hour moving: never 3 h unchanged, q2 < 0.5 everywhere.
    out_short = _run({"a": _moving(12) + [6] * 36})
    assert _total(out_short)["triggers"]["q2"] <= 1
    out0 = _run({"a": long}, q2_zero=frozenset({"a"}))
    assert _total(out0)["triggers"]["q2"] == 0
    out_none = _run({"a": long}, windows={"a": None})
    assert _total(out_none)["triggers"]["q2"] == 0


def test_by_type_and_only_main_series() -> None:
    hole = _moving()
    hole[0] = None
    steps = {
        "u": [_step(i, f) for i, f in enumerate(_moving())],
        "p": [_step(i, f) for i, f in enumerate(hole)],
        "x": [_step(i, f) for i, f in enumerate(hole)],
    }
    out = degradacion.compute_group(
        steps, {g: _obs(g, s) for g, s in steps.items()},
        type_by_guid={"u": "underground", "p": "pmr", "x": "street"},
        include_guids={"u", "p"},
        q2_zero_guids=frozenset(),
        activity_by_guid={"u": (8, 22), "p": (8, 22), "x": (8, 22)},
        holidays=frozenset(),
        q4_max_score=5.0,
        emission_offset=_OFFSET,
        provisional=False,
    )
    by_type = out["value"]["by_type"]
    assert by_type["underground"]["n_degraded"] == 0
    assert by_type["pmr"]["n_degraded"] == 12
    assert by_type["pmr"]["pct_degraded"] == pytest.approx(100 * 12 / _N)
    assert by_type["street"]["n_steps"] == 0  # "x" is not a main-analysis series
    assert out["value"]["total"]["n_steps"] == 2 * _N
    assert out["provisional"] is False
    assert "descriptive only; the definition is not tuned on this percentage (D-053)" in (
        out["justification"]
    )
