"""Mandatory test: "Capacidad variable" (spec § "Pruebas de corrección del código")."""

from datetime import UTC, datetime, timedelta

import pytest

from carpark.data.grid import GRID_STEP, build_series_steps
from carpark.data.reader import Observation


def _obs(lm: datetime, free: int, total: int) -> Observation:
    return Observation(
        section_guid="sec",
        last_modified=lm,
        fetched_utc=lm + timedelta(seconds=6),
        snapshot_id=1,
        total=total,
        free=free,
        state=0,
        n_items=total,
        n_items_free=free,
        n_items_occ=None,
        n_items_other=None,
        inferred=False,
    )


@pytest.mark.obligatorio
def test_variable_capacity() -> None:
    """Variable capacity (spec § "Pruebas de corrección del código").

    If the total number of spaces K of a series changes, the normalisation uses the K in
    force at each instant. Here the same free count (60) maps to different normalised
    availabilities because K changes between steps, and a later K change is reflected again.
    """
    base = datetime(2026, 12, 6, 0, 0, 6, tzinfo=UTC)
    observations = [
        _obs(base, free=60, total=100),  # K = 100 -> y = 0.60
        _obs(base + GRID_STEP, free=60, total=120),  # K = 120 -> y = 0.50
        _obs(base + 2 * GRID_STEP, free=60, total=80),  # K = 80 -> y = 0.75
    ]
    steps = build_series_steps(observations)

    # The capacity in force at each step is preserved (not a single global K).
    assert [s.total for s in steps] == [100, 120, 80]
    # The same F = 60 normalises differently because K differs at each instant.
    assert [s.y for s in steps] == pytest.approx([0.60, 0.50, 0.75])
