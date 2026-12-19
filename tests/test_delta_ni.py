"""D-048: the non-inferiority margin Delta_NI from a 1-day block bootstrap of B8's weekly loss.

Delta_NI = min(0.5 x CV, 0.02), CV = std / mean of the weekly cumulative loss over B replicates,
each replicate a week of 7 development days drawn with replacement (seed 20261219). The estimator
is tested on synthetic daily losses; the B8 loss source is separate.
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from carpark.protocol import delta_ni as dn

_MADRID_MIDNIGHT_UTC = datetime(2026, 12, 6, 23, 0, tzinfo=UTC)  # 7 Dec 00:00 Madrid (CET)


def test_registered_constants() -> None:
    assert dn.DELTA_NI_SEED == 20261219
    assert dn.N_REPLICATES == 10_000
    assert dn.STABILITY_REPLICATES == 2_000
    assert dn.WEEK_DAYS == 7
    assert dn.DELTA_NI_CAP == 0.02
    assert dn.HALF == 0.5


def test_complete_days_are_whole_local_days_inside_the_data() -> None:
    start = datetime(2026, 12, 5, 23, 37, tzinfo=UTC)  # 6 Dec 00:37 Madrid: 6 Dec incomplete
    cut = datetime(2026, 12, 18, 23, 0, tzinfo=UTC)  # 19 Dec 00:00 Madrid: 18 Dec complete
    days, excluded = dn.complete_days(start, cut)
    assert days == [date(2026, 12, d) for d in range(7, 19)]
    assert excluded == {date(2026, 12, 6): "starts before the first datum (00:37 local)"}
    # the real cut is the last capture attempt (23:59:02 local): the last step of 18 Dec
    # (23:55-24:00) started before it, so 18 Dec is complete
    real_cut = datetime(2026, 12, 18, 22, 59, 2, tzinfo=UTC)
    assert dn.complete_days(start, real_cut)[0] == days
    # a cut at the start of the last step (23:55 local) leaves that step out: 18 Dec incomplete
    days2, excluded2 = dn.complete_days(start, datetime(2026, 12, 18, 22, 55, tzinfo=UTC))
    assert days2[-1] == date(2026, 12, 17)
    assert date(2026, 12, 18) in excluded2
    with pytest.raises(ValueError):
        dn.complete_days(start.replace(tzinfo=None), cut)


def test_daily_losses_sum_by_local_day_of_the_target() -> None:
    days = [date(2026, 12, 7), date(2026, 12, 8)]
    t0 = _MADRID_MIDNIGHT_UTC
    rows = [
        (t0 - timedelta(minutes=5), 9.0),  # 6 Dec 23:55 local: not a complete day, ignored
        (t0, 0.1),
        (t0 + timedelta(hours=23, minutes=55), 0.2),  # still 7 Dec local
        (t0 + timedelta(hours=24), 0.4),  # 8 Dec 00:00 local
        (t0 + timedelta(hours=25), float("nan")),  # unscored (D-027 b): not summed
    ]
    daily = dn.daily_losses(rows, days)
    assert daily.sums == pytest.approx({days[0]: 0.3, days[1]: 0.4})
    assert daily.n_scored == {days[0]: 2, days[1]: 1}
    assert daily.n_unscored == 1
    assert daily.n_outside_days == 1
    with pytest.raises(ValueError):
        dn.daily_losses([(t0.replace(tzinfo=None), 0.1)], days)


def test_bootstrap_draws_weeks_of_seven_days_with_replacement() -> None:
    daily = [1.0, 2.0, 3.0]
    weekly = dn.bootstrap_weekly(daily, n_replicates=500, seed=1)
    assert weekly.shape == (500,)
    # every weekly sum is a sum of 7 values from {1, 2, 3}
    assert weekly.min() >= 7.0 and weekly.max() <= 21.0
    assert np.allclose(weekly, np.round(weekly))
    # deterministic with the seed; another seed differs
    assert np.array_equal(weekly, dn.bootstrap_weekly(daily, n_replicates=500, seed=1))
    assert not np.array_equal(weekly, dn.bootstrap_weekly(daily, n_replicates=500, seed=2))
    with pytest.raises(ValueError):
        dn.bootstrap_weekly([], n_replicates=10, seed=1)


def test_bootstrap_cv_matches_the_analytic_value() -> None:
    # Weekly sum of 7 iid draws from the empirical distribution: CV = sd_pop / (mean x sqrt(7)).
    daily = [1.0, 2.0, 3.0, 4.0, 10.0]
    sd_pop = float(np.std(daily))
    expected = sd_pop / (float(np.mean(daily)) * math.sqrt(7))
    cv = dn.coefficient_of_variation(dn.bootstrap_weekly(daily, n_replicates=200_000, seed=3))
    assert cv == pytest.approx(expected, rel=0.01)


def test_delta_ni_is_half_the_cv_capped_at_two_percent() -> None:
    assert dn.delta_ni_from_cv(0.01) == pytest.approx(0.005)
    assert dn.delta_ni_from_cv(0.04) == pytest.approx(0.02)
    assert dn.delta_ni_from_cv(0.30) == 0.02
    assert dn.coefficient_of_variation(np.array([2.0, 2.0, 2.0])) == 0.0
    with pytest.raises(ValueError):
        dn.coefficient_of_variation(np.array([0.0, 0.0]))


def test_derived_seeds_are_fixed_and_distinct() -> None:
    seeds = dn.derived_seeds(dn.DELTA_NI_SEED, 3)
    assert seeds == dn.derived_seeds(dn.DELTA_NI_SEED, 3)
    assert len(set(seeds)) == 3 and dn.DELTA_NI_SEED not in seeds


def _rows(days: list[date], per_day: dict[date, float]) -> list[tuple[datetime, float]]:
    out = []
    for d in days:
        t = datetime(d.year, d.month, d.day, 12, 0, tzinfo=UTC)
        out.append((t, per_day[d]))
    return out


def test_compute_reports_the_aggregate_value_and_breakdowns() -> None:
    days = [date(2026, 12, d) for d in range(7, 19)]
    rng = np.random.default_rng(0)
    loss_rows: dict[tuple[str, str, int], list[tuple[datetime, float]]] = {}
    for guid, kind in (("a", "underground"), ("b", "street"), ("c", "pmr")):
        for h in (15, 30, 60, 120):
            loss_rows[(guid, kind, h)] = _rows(
                days, {d: float(rng.uniform(1, 2)) for d in days}
            )
    start = datetime(2026, 12, 5, 23, 37, tzinfo=UTC)
    cut = datetime(2026, 12, 18, 23, 0, tzinfo=UTC)
    out = dn.compute_delta_ni(loss_rows, data_start_utc=start, data_cut_utc=cut,
                              n_replicates=2_000, stability_replicates=500)
    agg = out["aggregate"]
    assert out["days"]["used"] == [d.isoformat() for d in days]
    assert agg["delta_ni"] == min(0.5 * agg["cv"], 0.02)
    assert agg["half_cv"] == pytest.approx(0.5 * agg["cv"])
    assert agg["n_replicates"] == 2_000 and agg["seed"] == dn.DELTA_NI_SEED
    # aggregate daily loss = sum over every (series, horizon) of that day
    total_by_day = {
        d.isoformat(): sum(dict(r)[datetime(d.year, d.month, d.day, 12, tzinfo=UTC)]
                           for r in loss_rows.values())
        for d in days
    }
    assert agg["daily_loss"] == pytest.approx(total_by_day)
    assert set(out["by_horizon"]) == {"15", "30", "60", "120"}
    assert set(out["by_type"]) == {"underground", "street", "pmr"}
    stab = out["stability"]
    assert [s["seed"] for s in stab["seeds"]] == dn.derived_seeds(dn.DELTA_NI_SEED, 3)
    assert stab["b_small"]["n_replicates"] == 500
    assert out["value"] == agg["delta_ni"]
    # the run is reproducible bit for bit
    again = dn.compute_delta_ni(loss_rows, data_start_utc=start, data_cut_utc=cut,
                                n_replicates=2_000, stability_replicates=500)
    assert again == out
