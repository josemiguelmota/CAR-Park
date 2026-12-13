"""D-032 11 (7e), D-035 4: steps whose datum arrives after the emission instant, counted by script.

q1, q2 and q4 are computed on the final grid, not on the view at ``s + offset`` (D-030). A step is
late when the observation that fills it in the final grid was downloaded after ``s + offset``:
at the emission instant the model saw a different (older) state for that step. The protocol
records how many such steps there are (``late_steps``: n and %), never a typed figure.

D-035 4 and m-2 of the D-034 review:

* the first filled step of each series (collector start-up) is counted apart; the 0.1 % threshold
  of the equivalence is checked on the other filled steps;
* regressions of ``Last-Modified`` (a publication whose ``Last-Modified`` is older than the
  greatest one already downloaded) are counted as a watch on the D-034 assumption.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

from carpark.data.grid import GRID_STEP, GridStep
from carpark.data.reader import Observation
from carpark.protocol import pasos_tardios

_START = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
_OFFSET = timedelta(seconds=90)
_ON_TIME = timedelta(seconds=61)


def _gs(i: int, fetched_after_start: timedelta) -> GridStep:
    t = _START + i * GRID_STEP
    return GridStep(
        grid_utc=t, last_modified=t + timedelta(seconds=6), fetched_utc=t + fetched_after_start,
        total=100, free=10, y=0.1, inferred=False, out_of_range=False, is_empty=False, n_obs=1,
    )


def _hole(i: int) -> GridStep:
    return replace(
        _gs(i, timedelta(seconds=60)), last_modified=None, fetched_utc=None, total=None,
        free=None, y=None, is_empty=True, n_obs=0,
    )


def _obs(guid: str, sid: int, lm_min: float, fetched_min: float) -> Observation:
    return Observation(
        section_guid=guid, last_modified=_START + timedelta(minutes=lm_min),
        fetched_utc=_START + timedelta(minutes=fetched_min), snapshot_id=sid, total=100, free=10,
        state=0, n_items=None, n_items_free=None, n_items_occ=None, n_items_other=None,
        inferred=False,
    )


def _run(steps_by_guid: dict[str, list[GridStep]], **kw):  # type: ignore[no-untyped-def]
    obs: dict[str, list[Observation]] = kw.pop("observations_by_guid", {})
    return pasos_tardios.compute_group(
        steps_by_guid, observations_by_guid=obs, offset=_OFFSET, **kw
    )["value"]


def test_counts_steps_downloaded_after_the_emission_instant() -> None:
    steps_a = [_gs(0, _ON_TIME), _gs(1, timedelta(seconds=91)), _gs(2, _OFFSET), _hole(3)]
    steps_b = [_gs(0, timedelta(minutes=3)), _gs(1, _ON_TIME)]
    steps_x = [_gs(0, timedelta(minutes=9))]  # excluded from the main analysis
    value = _run({"a": steps_a, "b": steps_b, "x": steps_x}, include_guids={"a", "b"})
    late = value["late_steps"]
    assert late["n"] == 2  # a@1 (91 s > 90 s) and b@0; exactly 90 s is on time
    assert late["n_filled_steps"] == 5
    assert late["n_steps"] == 6
    assert late["pct_of_filled_steps"] == 100.0 * 2 / 5
    assert value["emission_offset_s"] == 90
    assert value["n_series"] == 2


def test_first_step_of_each_series_is_counted_apart() -> None:
    """m-2: the first filled step (collector start-up) is reported apart from the others."""
    steps_a = [_hole(0), _gs(1, timedelta(minutes=4)), _gs(2, _ON_TIME), _gs(3, _ON_TIME)]
    steps_b = [_gs(0, timedelta(minutes=4)), _gs(1, timedelta(minutes=2)), _gs(2, _ON_TIME)]
    value = _run({"a": steps_a, "b": steps_b})
    assert value["late_steps"]["n"] == 3
    assert value["late_first_steps"] == {"n": 2, "n_series": 2}
    rest = value["late_steps_excluding_first"]
    assert rest["n"] == 1  # b@1
    assert rest["n_filled_steps"] == 4  # a@2, a@3, b@1, b@2
    assert rest["pct_of_filled_steps"] == 100.0 / 4


def test_equivalence_threshold_is_checked_on_the_steps_other_than_the_first() -> None:
    """D-035 4: the 0.1 % threshold; met when the late non-first steps are <= 0.1 %."""
    n = 2001
    first_late = [_gs(0, timedelta(minutes=4))] + [_gs(i, _ON_TIME) for i in range(1, n)]
    eq = _run({"a": first_late})["equivalence"]
    assert eq["threshold_pct"] == 0.1
    assert eq["pct_basis"] == "late_steps_excluding_first"
    assert eq["pct"] == 0.0
    assert eq["meets_threshold"] is True

    two_late = list(first_late)
    two_late[10] = _gs(10, timedelta(minutes=3))
    two_late[20] = _gs(20, timedelta(minutes=3))
    eq = _run({"a": two_late})["equivalence"]
    assert eq["pct"] == 100.0 * 2 / 2000  # exactly 0.1 %: not above the threshold
    assert eq["meets_threshold"] is True

    three_late = list(two_late)
    three_late[30] = _gs(30, timedelta(minutes=3))
    eq = _run({"a": three_late})["equivalence"]
    assert eq["meets_threshold"] is False


def test_last_modified_regressions_are_counted() -> None:
    """m-2: a publication whose Last-Modified is older than the greatest already downloaded."""
    a = [
        _obs("a", 1, 0.1, 1.0),
        _obs("a", 2, 5.1, 6.0),
        _obs("a", 1, 0.1, 7.0),  # the old file again, downloaded after a newer one: regression
        _obs("a", 3, 10.1, 11.0),
        _obs("a", 3, 4.0, 12.0),  # same content, older Last-Modified: regression
    ]
    b = [  # the same publications seen by another series count once as publications
        _obs("b", 1, 0.1, 1.0), _obs("b", 2, 5.1, 6.0), _obs("b", 1, 0.1, 7.0),
    ]
    x = [_obs("x", 9, 5.0, 1.0), _obs("x", 8, 1.0, 2.0)]  # excluded series: not counted
    steps = {"a": [_gs(0, _ON_TIME)], "b": [_gs(0, _ON_TIME)], "x": [_gs(0, _ON_TIME)]}
    value = _run(
        steps, observations_by_guid={"a": a, "b": b, "x": x}, include_guids={"a", "b"}
    )
    reg = value["last_modified_regressions"]
    assert reg["n_series_observations"] == 3
    assert reg["n_publications"] == 2


def test_no_late_step_gives_zero() -> None:
    steps = [_gs(i, _ON_TIME) for i in range(10)]
    value = _run({"a": steps})
    assert value["late_steps"]["n"] == 0
    assert value["late_steps"]["pct_of_filled_steps"] == 0.0
    assert value["late_first_steps"] == {"n": 0, "n_series": 1}
    assert value["last_modified_regressions"] == {"n_publications": 0, "n_series_observations": 0}
