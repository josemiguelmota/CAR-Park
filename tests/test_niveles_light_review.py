"""Light review of the D-038 closure (2026-12-19) in ``niveles_benchmark``.

* M-1: the clean-reuse sample is built from the data of the run: first origin after the data
  start, first full context, around every hole event and every change of K (main-analysis series);
* m-4: the definition of an event (B-1) is declared: transitive chaining, an intermittent incident
  counts as several events, magnitude = largest run, q4 counted per step;
* m-4 (c): empirical q4 levels must be strictly increasing, else the design levels;
* m-5: the floor of the interaction rule is aggregated over the same horizons as I and v.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from carpark.data.grid import GRID_STEP, GridStep
from carpark.degrade import clean_reuse as cr
from carpark.protocol import niveles_benchmark as nb
from conftest import level_inputs

_START = datetime(2026, 12, 6, 0, 0, tzinfo=UTC)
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


def _idx(day: int, hh: int, mm: int) -> int:
    return int((datetime(2026, 12, day, hh, mm, tzinfo=UTC) - _START) / GRID_STEP)


def _payload(bundle: dict[str, list[GridStep]], include: set[str] | None = None) -> dict[str, Any]:
    obs, inputs = level_inputs(bundle)
    return nb.compute_group(bundle, obs, inputs, include_guids=include)["value"]


def test_clean_reuse_sample_uses_holes_and_k_changes_of_the_main_series() -> None:
    hole = set(range(_idx(7, 10, 0), _idx(7, 11, 0)))
    k_at = _idx(8, 15, 0)
    a = [_gs(i, None if i in hole else 50 + i % 3) for i in range(_N)]
    b = [_gs(i, 20 + i % 2, total=40 if i < k_at else 45) for i in range(_N)]
    excluded_hole = set(range(_idx(6, 12, 0), _idx(6, 12, 30)))
    c = [_gs(i, None if i in excluded_hole else 10) for i in range(_N)]
    reuse = _payload({"a": a, "b": b, "c": c}, include={"a", "b"})["clean_forecast_reuse"]

    t_hole_start = _START + min(hole) * GRID_STEP
    t_hole_end = _START + (max(hole) + 1) * GRID_STEP
    t_k = _START + k_at * GRID_STEP
    expected = cr.boundary_origins(
        data_start_utc=_START, empty_events=[(t_hole_start, t_hole_end)], k_change_utc=[t_k]
    )
    assert reuse["boundary_origins"] == [
        {"origin_utc": t.isoformat(), "reasons": r} for t, r in expected
    ]
    reasons = {x for _, r in expected for x in r}
    assert reasons == {
        "first_origin_after_data_start", "first_origin_with_full_context",
        "first_origin_after_hole_start", "first_origin_after_hole_end",
        "first_origin_after_capacity_change",
    }
    assert reuse["boundary_data_start_utc"] == _START.isoformat()
    # the hole of the excluded series is not a boundary case
    t_excl = _START + min(excluded_hole) * GRID_STEP
    assert all(not (t_excl < t <= t_excl + timedelta(hours=1)) for t, _ in expected)


def test_event_definition_is_declared() -> None:
    a = [_gs(i, 50 + i % 3) for i in range(_N)]
    ev = _payload({"a": a})["episode_definition"]
    assert "overlap" in ev["event"] and "transitive" in ev["chaining"]
    assert "several events" in ev["intermittent_incident"]
    assert "largest" in ev["magnitude"]
    assert "per step" in ev["q4_unit"]
    assert ev["ref"].startswith("review 2026-12-19 B-1")


def test_q4_empirical_levels_must_be_strictly_increasing() -> None:
    flat = [0.02] * 25
    src, levels, rejected = nb.q4_levels_from_episodes(flat)
    assert src == "design" and levels is None
    assert rejected == nb.percentile_levels(flat)
    spread = [0.01 * (i + 1) for i in range(25)]
    src2, levels2, rejected2 = nb.q4_levels_from_episodes(spread)
    assert src2 == "empirical" and levels2 == nb.percentile_levels(spread) and rejected2 is None
    src3, levels3, rejected3 = nb.q4_levels_from_episodes(spread[:19])
    assert (src3, levels3, rejected3) == ("design", None, None)


def test_floor_aggregation_is_carried_into_the_combined_faults() -> None:
    a = [_gs(i, 50 + i % 3) for i in range(_N)]
    crit = _payload({"a": a})["combined_faults"]["interaction"]
    assert "same car-park type, origins and horizons" in crit["floor_aggregation"]
