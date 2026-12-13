"""D-032 11 (7e): steps whose datum arrives after the emission instant, counted by script.

q1, q2 and q4 are computed on the final grid, not on the view at ``s + offset`` (D-030). A step is
late when the observation that fills it in the final grid was downloaded after ``s + offset``:
at the emission instant the model saw a different (older) state for that step. The protocol
records how many such steps there are (``late_steps``: n and %), never a typed figure.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

from carpark.data.grid import GRID_STEP, GridStep
from carpark.protocol import pasos_tardios

_START = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
_OFFSET = timedelta(seconds=90)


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


def test_counts_steps_downloaded_after_the_emission_instant() -> None:
    on_time = timedelta(seconds=61)
    steps_a = [_gs(0, on_time), _gs(1, timedelta(seconds=91)), _gs(2, _OFFSET), _hole(3)]
    steps_b = [_gs(0, timedelta(minutes=3)), _gs(1, on_time)]
    steps_x = [_gs(0, timedelta(minutes=9))]  # excluded from the main analysis
    payload = pasos_tardios.compute_group(
        {"a": steps_a, "b": steps_b, "x": steps_x}, offset=_OFFSET, include_guids={"a", "b"},
    )
    late = payload["value"]["late_steps"]
    assert late["n"] == 2  # a@1 (91 s > 90 s) and b@0; exactly 90 s is on time
    assert late["n_filled_steps"] == 5
    assert late["n_steps"] == 6
    assert late["pct_of_filled_steps"] == 100.0 * 2 / 5
    assert payload["value"]["emission_offset_s"] == 90
    assert payload["value"]["n_series"] == 2


def test_no_late_step_gives_zero() -> None:
    steps = [_gs(i, timedelta(seconds=61)) for i in range(10)]
    payload = pasos_tardios.compute_group({"a": steps}, offset=_OFFSET)
    assert payload["value"]["late_steps"]["n"] == 0
    assert payload["value"]["late_steps"]["pct_of_filled_steps"] == 0.0
