"""D-038 5: reuse of the replay's clean forecast in the degradation benchmark.

The clean forecast of an origin is reused from the replay only when the setup is identical
(context, model revision, dtype, batch mode) and a sample of origins recomputed in the benchmark
matches the replay within ``rtol`` = 1e-5 plus ``atol`` = 1e-6 x K; otherwise it is recomputed.
The sample (review 2026-12-19 M-1) is one origin per local Madrid day of the v window, drawn with
the seed 20261219 inside the day, plus boundary origins fixed by rule (first origin after the data
start, first with a full context, around every hole event and every change of K).
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from carpark.degrade import clean_reuse as cr

_SETUP = cr.ForecastSetup(
    context_steps=2048, model_revision="abc123", dtype="float32", batch_mode="per_series"
)


def _origins(n: int) -> list[datetime]:
    t0 = datetime(2026, 12, 6, 0, 0, tzinfo=UTC)
    return [t0 + i * timedelta(hours=1) for i in range(n)]


def test_setup_mismatches_list_every_differing_field() -> None:
    assert cr.setup_mismatches(_SETUP, _SETUP) == []
    other = cr.ForecastSetup(2048, "def456", "bfloat16", "per_series")
    assert cr.setup_mismatches(_SETUP, other) == ["dtype", "model_revision"]


def test_sample_is_seeded_sorted_and_order_independent() -> None:
    origins = _origins(100)
    a = cr.sample_origins(origins, 10, seed=7)
    b = cr.sample_origins(list(reversed(origins)), 10, seed=7)
    assert a == b and len(a) == 10 and a == sorted(a)
    assert cr.sample_origins(origins, 10, seed=8) != a
    assert cr.sample_origins(origins[:5], 10, seed=7) == origins[:5]
    with pytest.raises(ValueError, match=">= 1"):
        cr.sample_origins(origins, 0, seed=7)


@pytest.mark.parametrize(
    ("a", "b", "ok"),
    [
        ([10.0, 20.0], [10.0, 20.0], True),
        ([10.0, 20.0], [10.0 * (1 + 0.9e-5), 20.0], True),
        ([10.0, 20.0], [10.0 * (1 + 1.1e-5), 20.0], False),
        ([0.0, 1.0], [0.0, 1.0], True),
        ([0.0], [1e-9], False),  # atol = 0 by default: no absolute slack at 0
        ([1.0, 2.0], [1.0], False),  # different length
        ([float("nan")], [float("nan")], False),
    ],
)
def test_forecasts_match_relative_tolerance(a: list[float], b: list[float], ok: bool) -> None:
    assert cr.forecasts_match(a, b) is ok


def test_check_reuse_passes_only_with_same_setup_and_matching_sample() -> None:
    pairs = {("s1", "t1"): ([1.0, 2.0], [1.0, 2.0]), ("s2", "t1"): ([3.0], [3.0])}
    caps = {("s1", "t1"): 10.0, ("s2", "t1"): 10.0, ("s3", "t2"): 10.0}
    ok = cr.check_clean_reuse(_SETUP, _SETUP, pairs, capacities=caps)
    assert ok["reusable"] is True and ok["n_checked"] == 2 and ok["mismatched"] == []

    bad = dict(pairs)
    bad[("s3", "t2")] = ([5.0], [5.1])
    res = cr.check_clean_reuse(_SETUP, _SETUP, bad, capacities=caps)
    assert res["reusable"] is False and res["mismatched"] == [["s3", "t2"]]
    assert res["max_relative_difference"] == pytest.approx(0.1 / 5.1)

    other = cr.ForecastSetup(1024, "abc123", "float32", "per_series")
    res2 = cr.check_clean_reuse(_SETUP, other, pairs, capacities=caps)
    assert res2["reusable"] is False and res2["setup_mismatches"] == ["context_steps"]

    # nothing checked
    assert cr.check_clean_reuse(_SETUP, _SETUP, {}, capacities={})["reusable"] is False


# ---------------------------------------------------------------------------- review m-6
@pytest.mark.parametrize(
    ("a", "b", "k", "ok"),
    [
        ([0.0], [1e-9], 10.0, True),  # clipped at 0: inside atol = 1e-6 x K
        ([0.0], [2e-5], 10.0, False),  # 2e-5 > 1e-5 = atol, and relative 1
        ([0.0, 10.0], [9e-6, 10.0], 10.0, True),
        ([100.0], [100.0 * (1 + 2e-5)], 100.0, False),  # atol 1e-4 < 2e-3: rtol decides
    ],
)
def test_atol_per_k_absorbs_quantiles_clipped_at_zero(
    a: list[float], b: list[float], k: float, ok: bool
) -> None:
    assert cr.forecasts_match(a, b, atol=cr.REUSE_ATOL_PER_K * k) is ok


def test_check_uses_the_capacity_of_each_pair_and_refuses_a_missing_one() -> None:
    pairs = {("s1", "t1"): ([0.0], [1e-9])}
    assert cr.check_clean_reuse(_SETUP, _SETUP, pairs, capacities={("s1", "t1"): 5.0})[
        "reusable"
    ] is True
    with pytest.raises(ValueError, match="capacit"):
        cr.check_clean_reuse(_SETUP, _SETUP, pairs, capacities={})
    with pytest.raises(ValueError, match="capacit"):
        cr.check_clean_reuse(_SETUP, _SETUP, pairs, capacities={("s1", "t1"): 0.0})


def test_declaration() -> None:
    d = cr.clean_reuse_declaration()
    assert d["rtol"] == 1e-5
    assert d["identical_setup_fields"] == ["batch_mode", "context_steps", "dtype", "model_revision"]
    assert "recomputed" in d["on_failure"]
    assert d["atol_per_K"] == cr.REUSE_ATOL_PER_K == 1e-6
    assert "atol" in d["tolerance_definition"]
    assert d["sample_seed"] == cr.REUSE_SAMPLE_SEED == 20261219
    assert d["n_daily_origins"] == 33
    assert "one origin per local" in d["sample_rule"]
    for word in ("first origin", "full context", "hole", "capacity"):
        assert word in d["boundary_rule"]
    assert d["ref"].startswith("D-038 5")


# ---------------------------------------------------------------------------- review M-1
_MADRID = ZoneInfo("Europe/Madrid")


def _local_day(t: datetime) -> date:
    return t.astimezone(_MADRID).date()


def test_daily_sample_has_one_origin_per_local_day_of_the_window() -> None:
    from carpark.degrade.vulnerability import V_ORIGINS_END, V_ORIGINS_START, v_window_origins

    daily = cr.reuse_daily_origins()
    days = [_local_day(t) for t in daily]
    assert len(daily) == 33 and len(set(days)) == 33  # 6 Dec .. 7 Jan, one each
    assert days[0] == V_ORIGINS_START.date() and days[-1] == (V_ORIGINS_END - timedelta(1)).date()
    assert set(daily) <= set(v_window_origins())
    assert daily == sorted(daily) == cr.reuse_daily_origins()
    # The short-context days (6-9 Dec) and the day of the DNS outage (16 Dec) are covered.
    for d in (6, 7, 8, 9, 16):
        assert date(2026, 12, d) in days
    # The seed fixes the draw inside each day.
    assert cr.reuse_daily_origins(seed=1) != daily


def test_daily_draw_of_a_day_does_not_depend_on_the_other_days() -> None:
    from carpark.degrade.vulnerability import v_window_origins

    allo = v_window_origins()
    first_day = [t for t in allo if _local_day(t) == _local_day(allo[0])]
    assert cr.daily_origins(first_day, seed=cr.REUSE_SAMPLE_SEED) == cr.reuse_daily_origins()[:1]


_T_DATA = datetime(2026, 12, 5, 23, 35, tzinfo=UTC)


def test_boundary_first_origin_after_data_start_and_first_full_context() -> None:
    from carpark.degrade.vulnerability import v_window_origins

    origins = v_window_origins()
    got = dict(cr.boundary_origins(data_start_utc=_T_DATA, empty_events=[], k_change_utc=[]))
    first = next(t for t in origins if t > _T_DATA)
    full = next(t for t in origins if t - cr.REUSE_CONTEXT_STEPS * timedelta(minutes=5) >= _T_DATA)
    assert got[first] == ["first_origin_after_data_start"]
    assert got[full] == ["first_origin_with_full_context"]
    assert len(got) == 2
    assert cr.REUSE_CONTEXT_STEPS == 2048


def test_boundary_around_every_hole_event_and_k_change() -> None:
    from carpark.degrade.vulnerability import v_window_origins

    origins = v_window_origins()
    a = datetime(2026, 12, 16, 9, 2, tzinfo=UTC).replace(minute=0)
    b = a + timedelta(hours=3)
    c = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
    got = dict(
        cr.boundary_origins(data_start_utc=None, empty_events=[(a, b)], k_change_utc=[c])
    )
    in_hole = next(t for t in origins if t > a)
    after_hole = next(t for t in origins if t > b)
    after_k = next(t for t in origins if t > c)
    assert got == {
        in_hole: ["first_origin_after_hole_start"],
        after_hole: ["first_origin_after_hole_end"],
        after_k: ["first_origin_after_capacity_change"],
    }
    assert a < in_hole <= b < after_hole


def test_boundary_ignores_events_outside_the_window_and_merges_reasons() -> None:
    late = datetime(2027, 1, 20, 0, 0, tzinfo=UTC)
    assert cr.boundary_origins(
        data_start_utc=None, empty_events=[(late, late + timedelta(hours=1))], k_change_utc=[late]
    ) == []
    a = datetime(2026, 12, 16, 9, 0, tzinfo=UTC)
    hole = [(a, a + timedelta(minutes=5))]
    got = dict(cr.boundary_origins(data_start_utc=None, empty_events=hole, k_change_utc=[a]))
    # one origin closes the hole and crosses the change: one entry, every reason listed (sorted)
    assert len(got) == 1
    (reasons,) = got.values()
    assert reasons == [
        "first_origin_after_capacity_change", "first_origin_after_hole_end",
        "first_origin_after_hole_start",
    ]


def test_reuse_sample_is_the_union_of_daily_and_boundary_origins() -> None:
    a = datetime(2026, 12, 16, 9, 0, tzinfo=UTC)
    kw = {"data_start_utc": _T_DATA, "empty_events": [(a, a + timedelta(hours=2))],
          "k_change_utc": []}
    sample = cr.reuse_sample(**kw)  # type: ignore[arg-type]
    expected = sorted(set(cr.reuse_daily_origins()) | {t for t, _ in cr.boundary_origins(**kw)})  # type: ignore[arg-type]
    assert sample == expected
    assert cr.reuse_sample() == cr.reuse_daily_origins()  # no data: the daily draw only
    d = cr.clean_reuse_declaration(**kw)  # type: ignore[arg-type]
    assert d["sample_origins_utc"] == [t.isoformat() for t in sample]
    assert d["n_boundary_origins"] == len(cr.boundary_origins(**kw))  # type: ignore[arg-type]
    assert all(set(e) == {"origin_utc", "reasons"} for e in d["boundary_origins"])
