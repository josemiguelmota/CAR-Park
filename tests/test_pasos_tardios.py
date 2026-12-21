"""D-050 1 (precises D-041, D-035 4): late steps on the view at the emission instant.

Every protocol quantity is computed on the emission view: a step is filled only if its datum had
``fetched_utc <= s + offset`` (D-022, D-030). The equivalence check of D-035 4 (0.1 %) is no longer
needed; the protocol reports instead the steps that were "empty at emission, filled later" (filled
in the final grid by a datum downloaded after ``s + offset``), with the first filled step of each
series (collector start-up) counted apart. Regressions of ``Last-Modified`` (m-2 of the D-034
review) are still counted as a watch on the D-034 assumption.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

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


def _emission(steps: list[GridStep]) -> list[GridStep]:
    """The emission view of a final grid: late steps become holes (as the loader builds it)."""
    return [
        _hole(i) if pasos_tardios.is_late(s, _OFFSET) else s for i, s in enumerate(steps)
    ]


def _run(final_by_guid: dict[str, list[GridStep]], **kw):  # type: ignore[no-untyped-def]
    obs: dict[str, list[Observation]] = kw.pop("observations_by_guid", {})
    emission = {g: _emission(v) for g, v in final_by_guid.items()}
    return pasos_tardios.compute_group(
        emission, final_steps_by_guid=final_by_guid, observations_by_guid=obs, offset=_OFFSET,
        **kw,
    )["value"]


def test_counts_steps_empty_at_emission_and_filled_later() -> None:
    steps_a = [_gs(0, _ON_TIME), _gs(1, timedelta(seconds=91)), _gs(2, _OFFSET), _hole(3)]
    steps_b = [_gs(0, timedelta(minutes=3)), _gs(1, _ON_TIME)]
    steps_x = [_gs(0, timedelta(minutes=9))]  # excluded from the main analysis
    value = _run({"a": steps_a, "b": steps_b, "x": steps_x}, include_guids={"a", "b"})
    later = value["empty_at_emission_filled_later"]
    assert later["n"] == 2  # a@1 (91 s > 90 s) and b@0; exactly 90 s is on time
    assert later["n_final_filled_steps"] == 5
    assert value["n_steps"] == 6
    assert value["n_filled_steps_at_emission"] == 3
    assert later["pct_of_final_filled_steps"] == 100.0 * 2 / 5
    assert value["late_steps_in_emission_view"] == 0
    assert value["view"] == "emission"
    assert value["emission_offset_s"] == 90
    assert value["n_series"] == 2


def test_first_step_of_each_series_is_counted_apart() -> None:
    """m-2: the first filled step of the final grid (collector start-up) is reported apart."""
    steps_a = [_hole(0), _gs(1, timedelta(minutes=4)), _gs(2, _ON_TIME), _gs(3, _ON_TIME)]
    steps_b = [_gs(0, timedelta(minutes=4)), _gs(1, timedelta(minutes=2)), _gs(2, _ON_TIME)]
    later = _run({"a": steps_a, "b": steps_b})["empty_at_emission_filled_later"]
    assert later["n"] == 3
    assert later["n_first_steps"] == 2
    assert later["n_excluding_first"] == 1  # b@1
    assert later["n_final_filled_steps_excluding_first"] == 4  # a@2, a@3, b@1, b@2
    assert later["pct_of_final_filled_steps_excluding_first"] == 100.0 / 4
    assert later["step_instants_excluding_first"] == [(_START + GRID_STEP).isoformat()]


def test_no_equivalence_threshold_is_checked() -> None:
    """D-050 1: the 0.1 % equivalence of D-035 4 is no longer a check of the protocol."""
    n = 2001
    steps = [_gs(i, timedelta(minutes=3) if i % 10 == 5 else _ON_TIME) for i in range(n)]
    value = _run({"a": steps})
    assert "equivalence" not in value
    assert value["equivalence_check"] == "not_required_emission_view_D-050"
    assert not hasattr(pasos_tardios, "EQUIVALENCE_THRESHOLD_PCT")
    assert value["empty_at_emission_filled_later"]["n"] == 200


def test_a_late_step_in_the_emission_view_is_an_error() -> None:
    """The emission view never holds a datum downloaded after s + offset (guard)."""
    late = [_gs(0, _ON_TIME), _gs(1, timedelta(minutes=2))]
    with pytest.raises(ValueError, match="emission view"):
        pasos_tardios.compute_group(
            {"a": late}, final_steps_by_guid={"a": late}, observations_by_guid={},
            offset=_OFFSET,
        )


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
    later = value["empty_at_emission_filled_later"]
    assert later["n"] == 0 and later["n_first_steps"] == 0
    assert later["pct_of_final_filled_steps"] == 0.0
    assert value["last_modified_regressions"] == {"n_publications": 0, "n_series_observations": 0}
