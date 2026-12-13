"""Shared test fixtures: keep the real embargo/live logs untouched by tests (D-017)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from datetime import timedelta
from pathlib import Path

import pytest

from carpark.data.grid import GridStep
from carpark.data.reader import Observation, default_embargo_log_path, default_live_log_path
from carpark.protocol.niveles_benchmark import LevelInputs


@pytest.fixture(autouse=True)
def _redirect_access_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point every test's embargo/live log at a temporary file (D-017 decision 1).

    A CausalReader built without an explicit log path then writes to the tmp file via the
    CARPARK_EMBARGO_LOG / CARPARK_LIVE_LOG environment variables, never to results/*.log.
    """
    monkeypatch.setenv("CARPARK_EMBARGO_LOG", str(tmp_path / "embargo_access.log"))
    monkeypatch.setenv("CARPARK_LIVE_LOG", str(tmp_path / "live_access.log"))


@pytest.fixture(scope="session", autouse=True)
def _protect_real_access_logs() -> Iterator[None]:
    """Fail the session if any test writes to the real embargo/live audit logs (D-017)."""
    paths = [default_embargo_log_path(), default_live_log_path()]
    before = {p: (p.read_bytes() if p.exists() else None) for p in paths}
    yield
    for p in paths:
        after = p.read_bytes() if p.exists() else None
        assert after == before[p], (
            f"a test modified the real audit log {p}; tests must use CARPARK_EMBARGO_LOG / "
            f"CARPARK_LIVE_LOG (D-017)"
        )


def observations_from_steps(steps: list[GridStep], section_guid: str = "g") -> list[Observation]:
    """One synthetic publication per filled grid step (for protocol tests that need q3 inputs)."""
    return [
        Observation(
            section_guid=section_guid,
            last_modified=s.last_modified or s.grid_utc,
            fetched_utc=s.fetched_utc or s.last_modified or s.grid_utc,
            snapshot_id=i,
            total=s.total,
            free=s.free,
            state=0,
            n_items=s.n_items,
            n_items_free=s.n_items_free,
            n_items_occ=None,
            n_items_other=s.n_items_other,
            inferred=False,
        )
        for i, s in enumerate(steps)
        if not s.is_empty
    ]


def level_inputs(
    steps_by_guid: Mapping[str, list[GridStep]],
    *,
    q4_max_score: float = 5.0,
    activity: tuple[int, int] | None = (8, 22),
) -> tuple[dict[str, list[Observation]], LevelInputs]:
    """(observations_by_guid, LevelInputs) for ``niveles_benchmark.compute_group`` in tests."""
    observations = {g: observations_from_steps(st, g) for g, st in steps_by_guid.items()}
    inputs = LevelInputs(
        q1_window_min=60,
        q4_max_score=q4_max_score,
        q4_min_history=3,
        emission_offset=timedelta(seconds=90),
        activity_by_guid={g: activity for g in steps_by_guid},
    )
    return observations, inputs
