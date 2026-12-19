"""D-038 4: the causal contract of the residuals that complete the tails of the 19 quantiles.

* only residuals of the same model, series and horizon, revealed at or before t (``revealed_utc``
  = ``fetched_utc`` of the target's publication, D-022);
* the last 288 revealed, at least 36; cold start: the same model, car-park type and horizon
  pooled; else degenerate tails q0.05 = q0.10, q0.95 = q0.90, marked by ``tail_source``;
* crossing native quantiles are rearranged; the median used for the tails is the rearranged 0.5;
* the replay/live entry point never raises;
* mutation test: changing or adding residuals revealed after t changes nothing, bit for bit.
"""

from __future__ import annotations

import random
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import pairwise

import pytest

from carpark.models.quantiles import (
    RESIDUAL_MIN,
    RESIDUAL_WINDOW,
    SPEC_QUANTILE_LEVELS,
    RevealedResidual,
    complete_quantiles,
    forecast_quantiles,
    select_tail_residuals,
)

_DECILES = tuple(round(0.1 * i, 1) for i in range(1, 10))
_T0 = datetime(2026, 12, 10, 0, 0, tzinfo=UTC)
_STEP = timedelta(minutes=5)


def _res(
    i: int,
    value: float,
    *,
    model: str = "timesfm",
    series: str = "a",
    kind: str = "underground",
    h: int = 30,
    reveal_delay: timedelta = timedelta(seconds=61),
) -> RevealedResidual:
    target = _T0 + i * _STEP
    return RevealedResidual(
        model=model, series=series, car_park_type=kind, horizon_min=h,
        target_utc=target, revealed_utc=target + reveal_delay, value=value,
    )


def _pool(n: int, *, seed: int = 0, **kw: object) -> list[RevealedResidual]:
    rng = random.Random(seed)
    return [_res(i, rng.gauss(0.0, 5.0), **kw) for i in range(n)]  # type: ignore[arg-type]


def test_constants_are_those_of_d038() -> None:
    assert RESIDUAL_WINDOW == 288
    assert RESIDUAL_MIN == 36


def test_only_same_model_series_horizon_revealed_by_t() -> None:
    own = _pool(100)
    noise = (
        _pool(100, seed=1, model="chronos2")
        + _pool(100, seed=2, series="b")
        + _pool(100, seed=3, h=60)
    )
    t = own[49].revealed_utc  # 50 revealed at t (inclusive)
    sel = select_tail_residuals(
        own + noise, model="timesfm", series="a", car_park_type="underground",
        horizon_min=30, t=t,
    )
    assert sel.source == "series"
    assert sel.values == tuple(r.value for r in own[:50])


def test_revealed_after_t_is_excluded_even_if_target_before_t() -> None:
    own = _pool(60)
    late = [replace(r, revealed_utc=r.target_utc + timedelta(hours=5)) for r in own[40:]]
    t = own[59].target_utc + timedelta(minutes=1)
    sel = select_tail_residuals(
        own[:40] + late, model="timesfm", series="a", car_park_type="underground",
        horizon_min=30, t=t,
    )
    assert sel.values == tuple(r.value for r in own[:40])


def test_window_keeps_the_last_288_revealed() -> None:
    own = _pool(400)
    t = own[-1].revealed_utc
    sel = select_tail_residuals(
        list(reversed(own)), model="timesfm", series="a", car_park_type="underground",
        horizon_min=30, t=t,
    )
    assert len(sel.values) == RESIDUAL_WINDOW
    assert sel.values == tuple(r.value for r in own[-RESIDUAL_WINDOW:])


def test_cold_start_pools_type_and_horizon_then_degenerates() -> None:
    own = _pool(10)  # fewer than 36 of its own
    same_type = _pool(50, seed=5, series="b")
    other_type = _pool(300, seed=6, series="c", kind="street")
    t = _T0 + timedelta(days=1)
    sel = select_tail_residuals(
        own + same_type + other_type, model="timesfm", series="a",
        car_park_type="underground", horizon_min=30, t=t,
    )
    assert sel.source == "type_horizon"
    assert sorted(sel.values) == sorted(r.value for r in own + same_type)

    sel2 = select_tail_residuals(
        own + other_type, model="timesfm", series="a", car_park_type="underground",
        horizon_min=30, t=t,
    )
    assert sel2.source == "degenerate"
    assert sel2.values == ()


def test_exactly_36_own_residuals_is_enough() -> None:
    own = _pool(RESIDUAL_MIN)
    sel = select_tail_residuals(
        own, model="timesfm", series="a", car_park_type="underground", horizon_min=30,
        t=own[-1].revealed_utc,
    )
    assert sel.source == "series"
    sel35 = select_tail_residuals(
        own, model="timesfm", series="a", car_park_type="underground", horizon_min=30,
        t=own[-2].revealed_utc,
    )
    assert sel35.source == "degenerate"


def test_non_finite_residuals_are_ignored() -> None:
    own = _pool(40)
    bad = [_res(100 + i, float("nan")) for i in range(5)]
    sel = select_tail_residuals(
        own + bad, model="timesfm", series="a", car_park_type="underground", horizon_min=30,
        t=_T0 + timedelta(days=2),
    )
    assert sel.values == tuple(r.value for r in own)


def test_naive_t_is_refused_by_the_selector() -> None:
    with pytest.raises(ValueError, match="aware"):
        select_tail_residuals(
            [], model="m", series="a", car_park_type="pmr", horizon_min=5,
            t=datetime(2026, 12, 10),  # noqa: DTZ001
        )


@pytest.mark.parametrize("seed", range(25))
def test_mutation_of_future_residuals_changes_nothing_bit_for_bit(seed: int) -> None:
    rng = random.Random(seed)
    pool = (
        _pool(rng.randint(0, 500), seed=seed)
        + _pool(rng.randint(0, 200), seed=seed + 1, series="b")
    )
    rng.shuffle(pool)
    t = _T0 + timedelta(minutes=5 * rng.randint(0, 600), seconds=rng.randint(0, 299))
    values = sorted(rng.uniform(0, 80) for _ in _DECILES)
    kw = dict(model="timesfm", series="a", car_park_type="underground", horizon_min=30)

    before = forecast_quantiles(
        _DECILES, values, pool=pool, capacity=100, t=t, **kw  # type: ignore[arg-type]
    )
    mutated = [
        replace(r, value=r.value + rng.uniform(-50, 50)) if r.revealed_utc > t else r
        for r in pool
    ]
    mutated += [_res(rng.randint(-50, 700), 1e6, reveal_delay=timedelta(days=30))
                for _ in range(40)]
    mutated += [replace(_res(rng.randint(-50, 700), -1e6), revealed_utc=t + timedelta(seconds=1))
                for _ in range(40)]
    rng.shuffle(mutated)
    after = forecast_quantiles(
        _DECILES, values, pool=mutated, capacity=100, t=t, **kw  # type: ignore[arg-type]
    )
    assert before == after


def test_crossing_native_quantiles_are_rearranged_and_median_is_the_rearranged_one() -> None:
    crossed = [10.0, 20.0, 30.0, 40.0, 70.0, 50.0, 60.0, 80.0, 90.0]  # q0.5 = 70 crosses
    out = complete_quantiles(_DECILES, crossed, residuals=[0.0] * 40, median=70.0, capacity=200)
    levels = dict(zip(SPEC_QUANTILE_LEVELS, out, strict=True))
    assert levels[0.5] == 50.0  # rearranged
    assert all(a <= b for a, b in pairwise(out))
    # The tails use the rearranged median 50, not the passed 70: 50 + 0 is inside [q.10, q.90].
    assert levels[0.05] == 10.0 and levels[0.95] == 90.0


def test_forecast_quantiles_never_raises_and_marks_the_tail_source() -> None:
    kw = dict(model="timesfm", series="a", car_park_type="underground", horizon_min=30,
              t=_T0)
    ok = forecast_quantiles(_DECILES, list(range(1, 10)), pool=[], capacity=20, **kw)  # type: ignore[arg-type]
    assert ok.values is not None and ok.tail_source == "degenerate" and ok.error is None
    bad_inputs = [
        dict(native_levels=_DECILES, native_values=[1.0, 2.0], capacity=20),
        dict(native_levels=_DECILES, native_values=list(range(9)), capacity=0),
        dict(native_levels=_DECILES, native_values=[float("nan")] * 9, capacity=20),
        dict(native_levels=(0.2, 0.5, 0.8), native_values=[1.0, 2.0, 3.0], capacity=20),
        dict(native_levels=(), native_values=[], capacity=20),
    ]
    for b in bad_inputs:
        res = forecast_quantiles(
            b["native_levels"], b["native_values"], pool=[],  # type: ignore[arg-type]
            capacity=b["capacity"], **kw,  # type: ignore[arg-type]
        )
        assert res.values is None and res.error
    naive = forecast_quantiles(
        _DECILES, list(range(1, 10)), pool=[], capacity=20, model="m", series="a",
        car_park_type="pmr", horizon_min=5, t=datetime(2026, 12, 10),  # noqa: DTZ001
    )
    assert naive.values is None and naive.error


def test_native_tails_need_no_residuals() -> None:
    chronos2 = (0.01, *SPEC_QUANTILE_LEVELS, 0.99)
    values = [float(i) for i in range(len(chronos2))]
    res = forecast_quantiles(
        chronos2, values, pool=[], capacity=40, model="chronos2", series="a",
        car_park_type="street", horizon_min=15, t=_T0,
    )
    assert res.tail_source == "native"
    assert res.values == tuple(values[1:-1])
