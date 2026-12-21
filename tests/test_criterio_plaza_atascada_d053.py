"""D-053 (review B-4): the aggregate stuck-slot proxy is descriptive only, superseded."""
from __future__ import annotations

from datetime import UTC, datetime

from carpark.data.grid import GRID_STEP, GridStep
from carpark.protocol import criterio_plaza_atascada


def _steps() -> list[GridStep]:
    t0 = datetime(2026, 12, 7, 8, 0, tzinfo=UTC)
    free = [5] * 30 + [4] * 30
    return [
        GridStep(
            grid_utc=t0 + i * GRID_STEP, last_modified=t0 + i * GRID_STEP,
            fetched_utc=t0 + i * GRID_STEP, total=10, free=f, y=f / 10, inferred=False,
            out_of_range=False, is_empty=False, n_obs=1,
        )
        for i, f in enumerate(free)
    ]


def test_role_and_justification_declare_the_proxy_superseded() -> None:
    out = criterio_plaza_atascada.compute_group({"a": _steps()}, provisional=False)
    assert out["role"] == "descriptive_superseded_D-053"
    note = out["justification"]
    assert "item_events will replace" not in note
    assert "19-dic" not in note
    assert "D-053" in note
    assert "NOT used" in note and "sensitivity" in note and "main analysis" in note
    assert "state 2" in note


def test_value_unchanged_by_the_relabelling() -> None:
    out = criterio_plaza_atascada.compute_group({"a": _steps()}, provisional=False)
    assert out["value"] == out["components"]["overall_p99_streak_min"] + 30.0
