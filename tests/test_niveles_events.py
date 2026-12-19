"""Review 2026-12-19 B-1: q1-consecutive and q3 episodes are counted as EVENTS in time.

* runs of different series that overlap in time are one event (a simultaneous outage of N series
  is 1 episode, not N); the rule of >= 20 episodes applies to events;
* the event magnitude is the largest (capped) magnitude of its runs;
* empirical levels must be strictly increasing; otherwise, or with fewer than 20 events, the
  proposal levels (15/30/60/120 and 5/15/30/60 min) are used;
* real case: the DNS outage of 16 Dec 2026 (empty steps 06:30, 06:55, 07:10, 07:15 UTC in the
  19 main-analysis series) is 3 hole events and 1 q3 event, not 57 and 19.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from itertools import pairwise

from carpark.data.grid import GRID_STEP, GridStep
from carpark.protocol import niveles_benchmark as nb
from conftest import level_inputs

_START = datetime(2026, 12, 15, 0, 0, tzinfo=UTC)
_N = 3 * 288


def _gs(i: int, free: int | None, total: int = 100) -> GridStep:
    t = _START + i * GRID_STEP
    if free is None:
        return GridStep(
            grid_utc=t, last_modified=None, fetched_utc=None, total=None, free=None, y=None,
            inferred=False, out_of_range=False, is_empty=True, n_obs=0,
        )
    lm = t + timedelta(seconds=6)
    return GridStep(
        grid_utc=t, last_modified=lm, fetched_utc=lm + timedelta(seconds=55), total=total,
        free=free, y=free / total, inferred=False, out_of_range=False,
        is_empty=False, n_obs=1, snapshot_id=i,
    )


def _series(empty: set[int]) -> list[GridStep]:
    return [_gs(i, None if i in empty else 50 + (i % 3)) for i in range(_N)]


def _idx(hh: int, mm: int, day: int = 16) -> int:
    t = datetime(2026, 12, day, hh, mm, tzinfo=UTC)
    return int((t - _START) / GRID_STEP)


def _value(bundle: dict[str, list[GridStep]]) -> dict:  # type: ignore[type-arg]
    obs, inputs = level_inputs(bundle)
    return nb.compute_group(bundle, obs, inputs)["value"]


def test_group_events_merges_overlapping_runs_across_series() -> None:
    t = _START
    m = timedelta(minutes=1)
    runs = [
        (t, t + 10 * m, 2.0), (t + 5 * m, t + 20 * m, 5.0),  # overlap -> one event
        (t + 20 * m, t + 25 * m, 1.0),  # touches but does not overlap -> new event
        (t + 60 * m, t + 65 * m, 3.0),
    ]
    events = nb.group_events(runs)
    assert [e.magnitude for e in events] == [5.0, 1.0, 3.0]
    assert [e.n_runs for e in events] == [2, 1, 1]
    assert nb.group_events(list(reversed(runs))) == events  # order independent


def test_two_series_failing_at_once_are_one_episode() -> None:
    holes = set(range(100, 104))
    value = _value({"a": _series(holes), "b": _series(holes)})
    q1 = value["q1"]["consecutive_loss"]
    assert q1["n_runs"] == 2
    assert q1["n_episodes"] == 1
    assert q1["source"] == "proposal_initial"


def test_dns_outage_of_16_dec_is_three_events_not_57() -> None:
    dns = {_idx(6, 30), _idx(6, 55), _idx(7, 10), _idx(7, 15)}
    bundle = {f"s{k:02d}": _series(dns) for k in range(19)}
    value = _value(bundle)
    q1 = value["q1"]["consecutive_loss"]
    assert q1["n_runs"] == 57
    assert q1["n_episodes"] == 3
    assert q1["source"] == "proposal_initial"
    assert q1["levels"] == {"mild": 15, "median": 30, "high": 60, "extreme": 120}
    q3 = value["q3"]
    assert q3["n_runs"] == 19
    assert q3["n_episodes"] == 1
    assert q3["source"] == "proposal_initial"
    assert q3["levels"] == {"mild": 5, "median": 15, "high": 30, "extreme": 60}


def test_twenty_distinct_events_with_spread_magnitudes_are_empirical() -> None:
    holes: set[int] = set()
    for e in range(24):  # 24 events of 1..24 steps, 6 h apart (no overlap)
        start = 10 + e * 30
        holes.update(range(start, start + 1 + e % 12))
    value = _value({"a": _series(holes), "b": _series(holes)})
    q1 = value["q1"]["consecutive_loss"]
    assert q1["n_episodes"] == 24
    assert q1["source"] == "empirical"
    lv = [q1["levels"][k] for k in ("mild", "median", "high", "extreme")]
    assert all(a < b for a, b in pairwise(lv))


def test_empirical_levels_not_strictly_increasing_fall_back_to_the_proposal() -> None:
    holes: set[int] = set()
    for e in range(25):  # 25 distinct one-step events: every percentile is 5 min
        holes.add(10 + e * 30)
    value = _value({"a": _series(holes)})
    q1 = value["q1"]["consecutive_loss"]
    assert q1["n_episodes"] == 25
    assert q1["source"] == "proposal_initial"
    assert q1["levels"] == {"mild": 15, "median": 30, "high": 60, "extreme": 120}
    assert "strictly increasing" in q1["fitting_rule"]
    assert q1["empirical_levels_rejected"] == {
        "mild": 5.0, "median": 5.0, "high": 5.0, "extreme": 5.0,
    }


def test_adjusted_levels_rule() -> None:
    src, lv = nb.adjusted_levels([1.0, 2.0, 3.0, 4.0] * 5, (15, 30, 60, 120))
    assert src == "empirical"
    src, lv = nb.adjusted_levels([2.0] * 30, (15, 30, 60, 120))
    assert src == "proposal_initial" and lv["mild"] == 15
    src, lv = nb.adjusted_levels([1.0, 2.0, 3.0], (5, 15, 30, 60))
    assert src == "proposal_initial"


def test_q4_reports_distinct_instants_of_its_episodes() -> None:
    value = _value({"a": _series(set()), "b": _series(set())})
    for kind in ("underground", "street", "pmr"):
        assert "n_distinct_instants" in value["q4"][kind]
