"""Shared test fixtures: keep the real embargo/live logs untouched by tests (D-017)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from carpark.data.reader import default_embargo_log_path, default_live_log_path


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
