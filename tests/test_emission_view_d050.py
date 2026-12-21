"""D-050 1: every protocol quantity is computed on the view at the emission instant.

A grid step ``s`` is filled only if its datum had ``fetched_utc <= s + offset`` (D-022, D-030,
offset = 90 s). A datum that arrives at ``s + 100 s`` leaves the step empty (q1 on that step), even
though the final grid fills it; the protocol reports such steps as "empty at emission, filled
later" instead of checking an equivalence threshold.
"""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

import pytest

from carpark.data.grid import GRID_STEP, build_series_steps, emission_view, floor_to_step
from carpark.data.periods import emission_offset
from carpark.data.reader import Observation
from carpark.protocol._loader import load_series_bundle

_OFFSET = timedelta(seconds=90)
_T0 = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
_SECTION = "11111111-aaaa-bbbb-cccc-000000000001"


def _obs(sid: int, lm: datetime, fetched: datetime, free: int = 10) -> Observation:
    return Observation(
        section_guid="g", last_modified=lm, fetched_utc=fetched, snapshot_id=sid, total=100,
        free=free, state=0, n_items=None, n_items_free=None, n_items_occ=None,
        n_items_other=None, inferred=False,
    )


# --------------------------------------------------------------------------------------
# Pure filter
# --------------------------------------------------------------------------------------


def test_datum_arriving_at_100_s_is_not_in_the_emission_view() -> None:
    lm = _T0 + timedelta(seconds=6)
    on_time = _obs(1, lm, _T0 + timedelta(seconds=90))  # exactly s + 90 s: available
    late = _obs(2, lm + GRID_STEP, _T0 + GRID_STEP + timedelta(seconds=100))
    assert emission_view([on_time, late], _OFFSET) == [on_time]


def test_within_a_step_the_last_datum_available_at_emission_fills_it() -> None:
    """Two publications in step s: the second arrives after s + 90 s, so the first one fills it."""
    first = _obs(1, _T0 + timedelta(seconds=6), _T0 + timedelta(seconds=30), free=10)
    second = _obs(2, _T0 + timedelta(seconds=40), _T0 + timedelta(seconds=120), free=20)
    steps = build_series_steps(emission_view([first, second], _OFFSET))
    assert len(steps) == 1 and steps[0].free == 10 and steps[0].n_obs == 1
    final = build_series_steps([first, second])
    assert final[0].free == 20  # the final grid would fill it with the later datum


def test_grid_step_with_datum_at_100_s_is_empty_at_emission() -> None:
    obs = [
        _obs(i, _T0 + i * GRID_STEP + timedelta(seconds=6),
             _T0 + i * GRID_STEP + timedelta(seconds=100 if i == 2 else 61))
        for i in range(4)
    ]
    steps = build_series_steps(emission_view(obs, _OFFSET))
    assert [s.is_empty for s in steps] == [False, False, True, False]
    assert all(s.fetched_utc is None or s.fetched_utc <= s.grid_utc + _OFFSET for s in steps)


def test_emission_view_does_not_depend_on_how_late_the_datum_arrived() -> None:
    """Leak test: moving a late datum's arrival (100 s, 1 h, 1 day) leaves the view bit for bit."""
    base = [
        _obs(i, _T0 + i * GRID_STEP + timedelta(seconds=6),
             _T0 + i * GRID_STEP + timedelta(seconds=61))
        for i in range(6)
    ]
    views = []
    for delay in (timedelta(seconds=100), timedelta(hours=1), timedelta(days=1)):
        mutated = list(base)
        mutated[3] = replace(base[3], fetched_utc=_T0 + 3 * GRID_STEP + delay)
        views.append(build_series_steps(emission_view(mutated, _OFFSET)))
    assert views[0] == views[1] == views[2]
    assert views[0][3].is_empty


def test_emission_view_rejects_a_negative_offset() -> None:
    with pytest.raises(ValueError, match="offset"):
        emission_view([], timedelta(seconds=-1))


# --------------------------------------------------------------------------------------
# Through the protocol loader (single access point, D-015)
# --------------------------------------------------------------------------------------


def _rfc(dt: datetime) -> str:
    return format_datetime(dt.astimezone(UTC), usegmt=True)


def _build_db(path: Path, *, n: int, late_index: int, late_after_start: timedelta) -> None:
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE snapshots (id INTEGER PRIMARY KEY, fetched_utc TEXT, last_modified TEXT,
            sha256 TEXT UNIQUE, source_file TEXT);
        CREATE TABLE publications (fetched_utc TEXT PRIMARY KEY, last_modified TEXT,
            snapshot_id INTEGER, sha256 TEXT, is_new INTEGER, inferred INTEGER);
        CREATE TABLE section_obs (snapshot_id INTEGER, section_guid TEXT, total INTEGER,
            free INTEGER, state INTEGER, n_items INTEGER, n_items_free INTEGER, n_items_occ INTEGER,
            n_items_other INTEGER, PRIMARY KEY (snapshot_id, section_guid));
        CREATE TABLE fetch_log (fetched_utc TEXT, ok INTEGER, changed INTEGER, message TEXT,
            http_status INTEGER, latency_ms REAL, etag TEXT, last_modified TEXT, bytes INTEGER,
            listing_status INTEGER, listing_latency_ms REAL);
        CREATE TABLE sections (guid TEXT PRIMARY KEY, name TEXT, type TEXT, placement_type TEXT,
            monitoring_type TEXT);
        """
    )
    con.execute(
        "INSERT INTO sections VALUES (?, 'Street A', 'street', 'onstreet', 'parkingsetas')",
        (_SECTION,),
    )
    for i in range(n):
        step = _T0 + i * GRID_STEP
        lm = step + timedelta(seconds=6)
        fetched = step + (late_after_start if i == late_index else timedelta(seconds=8))
        sid = i + 1
        con.execute(
            "INSERT INTO snapshots (id, last_modified, sha256) VALUES (?, ?, ?)",
            (sid, _rfc(lm), f"sha{sid}"),
        )
        con.execute(
            "INSERT INTO section_obs VALUES (?, ?, 80, ?, 0, 0, 0, 0, 0)", (sid, _SECTION, 40 + i)
        )
        con.execute(
            "INSERT INTO publications VALUES (?, ?, ?, ?, 1, 0)",
            (fetched.isoformat(), _rfc(lm), sid, f"sha{sid}"),
        )
        con.execute(
            "INSERT INTO fetch_log (fetched_utc, ok, http_status, last_modified) "
            "VALUES (?, 1, 200, ?)",
            (fetched.isoformat(), _rfc(lm)),
        )
    con.commit()
    con.close()


def _bundle(db: Path, n: int):  # type: ignore[no-untyped-def]
    until = _T0 + n * GRID_STEP + timedelta(seconds=8)
    return load_series_bundle(db, requested=until, requested_source="test", ceiling=until)


def test_loader_leaves_empty_the_step_whose_datum_arrives_at_100_s(tmp_path: Path) -> None:
    assert emission_offset() == _OFFSET  # periods.yaml (D-030)
    db = tmp_path / "db.sqlite"
    _build_db(db, n=12, late_index=5, late_after_start=timedelta(seconds=100))
    bundle = _bundle(db, 12)
    steps = bundle.steps_by_guid[_SECTION]
    by_step = {s.grid_utc: s for s in steps}
    late_step = _T0 + 5 * GRID_STEP
    assert by_step[late_step].is_empty  # q1 on that step
    assert sum(s.is_empty for s in steps) == 1
    # The final grid (reported apart, never used for protocol values) fills it.
    final = {s.grid_utc: s for s in bundle.final_steps_by_guid[_SECTION]}
    assert not final[late_step].is_empty and final[late_step].free == 45
    # The observations stay the causal view at the cut: q3 at a later instant sees the datum.
    assert any(o.snapshot_id == 6 for o in bundle.observations_by_guid[_SECTION])


def test_loader_fills_the_step_whose_datum_arrives_at_90_s(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    _build_db(db, n=12, late_index=5, late_after_start=timedelta(seconds=90))
    bundle = _bundle(db, 12)
    assert not any(s.is_empty for s in bundle.steps_by_guid[_SECTION])
    assert bundle.steps_by_guid == bundle.final_steps_by_guid


def test_loader_emission_view_invariant_to_late_arrival_time(tmp_path: Path) -> None:
    """Leak test through the loader: a late datum at 100 s or at 20 min gives the same grid."""
    grids = []
    for name, delay in (("a", timedelta(seconds=100)), ("b", timedelta(minutes=4, seconds=50))):
        db = tmp_path / f"{name}.sqlite"
        _build_db(db, n=12, late_index=5, late_after_start=delay)
        grids.append(_bundle(db, 12).steps_by_guid[_SECTION])
    assert grids[0] == grids[1]
    assert floor_to_step(grids[0][0].grid_utc) == _T0
