"""Dual-time causality tests: availability (fetched_utc) + observation instant (D-022).

Every causal query gates on BOTH times: a record is admissible at t only if its observation
instant ``last_modified <= t`` AND its availability ``fetched_utc <= t`` (the system cannot use a
download it had not yet made). The value *published* at t is fixed by the last publication seen by
then (max fetched_utc), which an A->B->A revert exercises. The embargo stays on ``last_modified``.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from carpark.data import CausalReader, EmbargoError
from carpark.data.grid import build_series_steps
from carpark.quality.detectors import q3_delay

_MADRID = ZoneInfo("Europe/Madrid")
_SECTION = "sec-A"


def _rfc(dt: datetime) -> str:
    return format_datetime(dt.astimezone(UTC), usegmt=True)


def _build(
    path: Path,
    *,
    snapshots: list[tuple[int, datetime, int]],  # (snapshot_id, last_modified, free)
    publications: list[tuple[datetime, datetime, int, bool]],  # (fetched, lm, snap_id, inferred)
    item_events: list[tuple[int, str, int]] | None = None,  # (snapshot_id, item_guid, status)
    fetch_log: list[tuple[datetime, datetime]] | None = None,  # (fetched, lm)
) -> None:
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
        CREATE TABLE items (guid TEXT PRIMARY KEY, section_guid TEXT, name TEXT, latitude REAL,
            longitude REAL, slot_type TEXT, device_type TEXT, first_seen_utc TEXT,
            last_seen_utc TEXT);
        CREATE TABLE item_events (snapshot_id INTEGER, item_guid TEXT, status INTEGER);
        CREATE TABLE fetch_log (fetched_utc TEXT, ok INTEGER, changed INTEGER, message TEXT,
            http_status INTEGER, latency_ms REAL, etag TEXT, last_modified TEXT, bytes INTEGER,
            listing_status INTEGER, listing_latency_ms REAL);
        CREATE TABLE sections (guid TEXT PRIMARY KEY, name TEXT, type TEXT, placement_type TEXT,
            monitoring_type TEXT);
        """
    )
    con.execute("INSERT INTO sections (guid, name) VALUES (?, 'A')", (_SECTION,))
    for sid, lm, free in snapshots:
        con.execute(
            "INSERT INTO snapshots (id, last_modified, sha256) VALUES (?, ?, ?)",
            (sid, _rfc(lm), f"sha{sid}"),
        )
        con.execute(
            "INSERT OR IGNORE INTO section_obs (snapshot_id, section_guid, total, free, state, "
            "n_items, n_items_free, n_items_occ, n_items_other) "
            "VALUES (?, ?, 100, ?, 0, 0, 0, 0, 0)",
            (sid, _SECTION, free),
        )
    for fetched, lm, sid, inferred in publications:
        con.execute(
            "INSERT INTO publications (fetched_utc, last_modified, snapshot_id, sha256, is_new, "
            "inferred) VALUES (?, ?, ?, ?, ?, ?)",
            (fetched.astimezone(UTC).isoformat(), _rfc(lm), sid, f"sha{sid}",
             0 if inferred else 1, 1 if inferred else 0),
        )
    for sid, guid, status in item_events or []:
        con.execute(
            "INSERT INTO item_events (snapshot_id, item_guid, status) VALUES (?, ?, ?)",
            (sid, guid, status),
        )
    for fetched, lm in fetch_log or []:
        con.execute(
            "INSERT INTO fetch_log (fetched_utc, ok, http_status, last_modified) "
            "VALUES (?, 1, 200, ?)",
            (fetched.astimezone(UTC).isoformat(), _rfc(lm)),
        )
    con.commit()
    con.close()


_BASE = datetime(2026, 12, 6, 9, 0, 6, tzinfo=UTC)


# --------------------------------------------------------------------------------------
# (b) A publication with last_modified <= t but fetched_utc > t is invisible at t.
# --------------------------------------------------------------------------------------
def test_observation_published_but_not_yet_fetched_is_hidden(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    lm = _BASE
    _build(
        db,
        snapshots=[(1, lm, 10)],
        publications=[(lm + timedelta(minutes=10), lm, 1, False)],  # fetched 10 min after publish
    )
    with CausalReader(db) as reader:
        # last_modified <= t but not yet fetched at t -> not available.
        assert reader.observations(_SECTION, lm + timedelta(minutes=5)) == []
        assert reader.latest(_SECTION, lm + timedelta(minutes=5)) is None
        # once fetched, it appears.
        assert reader.latest(_SECTION, lm + timedelta(minutes=10)) is not None


def test_dataset_accessors_hide_published_but_unfetched(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    lm = _BASE
    _build(
        db,
        snapshots=[(1, lm, 10)],
        publications=[(lm + timedelta(minutes=10), lm, 1, False)],
        item_events=[(1, "s1", 0)],
        fetch_log=[(lm + timedelta(minutes=10), lm)],
    )
    t = lm + timedelta(minutes=5)  # published, not yet fetched
    with CausalReader(db) as reader:
        assert reader.publication_records(t) == []
        assert reader.snapshot_records(t) == []
        assert reader.item_events(t) == []
        assert reader.section_obs(t) == []
        assert reader.fetch_log(t) == []  # the attempt itself is at +10 min


# --------------------------------------------------------------------------------------
# (a) Adding/mutating rows with fetched_utc > t does not change a past query, bit for bit.
# --------------------------------------------------------------------------------------
def test_future_fetched_rows_do_not_change_past_queries(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    lm0, lm1 = _BASE, _BASE + timedelta(minutes=5)
    _build(
        db,
        snapshots=[(1, lm0, 10), (2, lm1, 20)],
        publications=[
            (lm0, lm0, 1, False),
            (lm1, lm1, 2, False),
        ],
        item_events=[(1, "s1", 0), (2, "s1", 1)],
        fetch_log=[(lm0, lm0), (lm1, lm1)],
    )
    t = lm0 + timedelta(minutes=1)  # only snapshot 1 is available
    with CausalReader(db) as reader:
        before = {
            "obs": reader.observations(_SECTION, t),
            "pub": reader.publication_records(t),
            "snap": reader.snapshot_records(t),
            "ev": reader.item_events(t),
            "sobs": reader.section_obs(t),
            "flog": reader.fetch_log(t),
        }

    # Add a row available only after t, and mutate the future snapshot's values.
    con = sqlite3.connect(db)
    con.execute(
        "INSERT INTO publications (fetched_utc, last_modified, snapshot_id, sha256, is_new, "
        "inferred) VALUES (?, ?, 2, 'shaX', 1, 0)",
        ((lm0 + timedelta(minutes=2)).isoformat(), _rfc(lm0)),  # lm in the past, fetched after t
    )
    con.execute("UPDATE section_obs SET free = 999 WHERE snapshot_id = 2")
    con.commit()
    con.close()

    with CausalReader(db) as reader:
        assert reader.observations(_SECTION, t) == before["obs"]
        assert reader.publication_records(t) == before["pub"]
        assert reader.snapshot_records(t) == before["snap"]
        assert reader.item_events(t) == before["ev"]
        assert reader.section_obs(t) == before["sobs"]
        assert reader.fetch_log(t) == before["flog"]


# --------------------------------------------------------------------------------------
# A -> B -> A: the published value at t is A, known snapshots are {A, B} (D-022).
# A is a single snapshot (id 1); the revert is an extra publication with snapshot_id 1,
# whose last_modified reverts to A's (earlier than B's) -- so last_modified is not monotonic.
# --------------------------------------------------------------------------------------
def _aba_db(tmp_path: Path) -> tuple[Path, datetime]:
    db = tmp_path / "aba.sqlite"
    lm_a = _BASE + timedelta(seconds=10)  # 09:00:10
    lm_b = _BASE + timedelta(seconds=40)  # 09:00:40 (same 5-min step as A)
    f1 = _BASE + timedelta(seconds=11)
    f2 = _BASE + timedelta(seconds=41)
    f3 = _BASE + timedelta(seconds=71)
    _build(
        db,
        snapshots=[(1, lm_a, 10), (2, lm_b, 5)],  # A: free 10, B: free 5
        publications=[
            (f1, lm_a, 1, False),  # A
            (f2, lm_b, 2, False),  # B
            (f3, lm_a, 1, True),   # back to A (revert): snapshot 1 again, lm reverts to A's
        ],
        item_events=[(1, "s1", 0), (2, "s1", 1)],  # A: free, B: occupied
    )
    t = f3 + timedelta(seconds=1)
    return db, t


def test_aba_latest_and_grid_return_a(tmp_path: Path) -> None:
    db, t = _aba_db(tmp_path)
    with CausalReader(db) as reader:
        assert reader.latest(_SECTION, t).free == 10  # A, not B
        steps = build_series_steps(reader.observations(_SECTION, t), until=t)
    filled = [s for s in steps if not s.is_empty]
    assert filled[-1].free == 10  # the grid's current published value is A, not B


def test_aba_observations_end_in_a(tmp_path: Path) -> None:
    db, t = _aba_db(tmp_path)
    with CausalReader(db) as reader:
        obs = reader.observations(_SECTION, t)
    assert [o.free for o in obs] == [10, 5, 10]  # ordered by fetched_utc, ends in A
    assert obs[-1].free == 10
    assert obs[-1].inferred is True


def test_aba_snapshot_records_knows_two_and_publications_three(tmp_path: Path) -> None:
    db, t = _aba_db(tmp_path)
    with CausalReader(db) as reader:
        snaps = reader.snapshot_records(t)
        pubs = reader.publication_records(t)
    assert sorted(s.snapshot_id for s in snaps) == [1, 2]  # A and B are "known"
    assert len(pubs) == 3  # pub_A1, pub_B, pub_A2


def test_aba_sensor_state_reconstructs_to_a(tmp_path: Path) -> None:
    """The sensor state at t is reconstructed up to the published snapshot's id (A)."""
    db, t = _aba_db(tmp_path)
    with CausalReader(db) as reader:
        published = reader.latest(_SECTION, t)
        events = reader.item_events(t)
    assert published.snapshot_id == 1  # the value published at t is snapshot A
    # Reconstruct each sensor's state with the last event whose snapshot_id <= published snapshot id
    # (docs/infraestructura.md step 3): with A published, s1 is back to "free" (0), not "occupied".
    state: dict[str, int] = {}
    for e in sorted(events, key=lambda e: e.snapshot_id):
        if e.snapshot_id <= published.snapshot_id:
            state[e.item_guid] = e.status
    assert state == {"s1": 0}  # free, as in A


# --------------------------------------------------------------------------------------
# (c) q3 uses Last-Modified, not fetched_utc.
# --------------------------------------------------------------------------------------
def test_q3_uses_last_modified_not_fetched(tmp_path: Path) -> None:
    lm = _BASE
    now = lm + timedelta(minutes=30)
    # Two DBs with the same last_modified but different (still admissible) fetched_utc.
    results = []
    for fetched_offset in (timedelta(seconds=5), timedelta(minutes=10)):
        db = tmp_path / f"db_{fetched_offset.seconds}.sqlite"
        _build(db, snapshots=[(1, lm, 10)], publications=[(lm + fetched_offset, lm, 1, False)])
        with CausalReader(db) as reader:
            steps = build_series_steps(reader.observations(_SECTION, now), until=now)
        results.append(q3_delay(steps, now))
    assert results[0] == results[1]  # q3 depends on Last-Modified only
    assert results[0] == pytest.approx(0.5)  # 30 min age over 60 min


# --------------------------------------------------------------------------------------
# (d) The grid extended to floor(t) leaves a hole where an obs is not yet fetched.
# --------------------------------------------------------------------------------------
def test_grid_hole_when_obs_not_yet_fetched(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    lm0 = _BASE
    lm_late = _BASE + timedelta(minutes=10)  # a later step, but fetched in the future
    _build(
        db,
        snapshots=[(1, lm0, 10), (2, lm_late, 20)],
        publications=[
            (lm0, lm0, 1, False),
            (lm_late + timedelta(hours=1), lm_late, 2, False),  # fetched 1 h later
        ],
    )
    t = lm_late + timedelta(minutes=1)  # after lm_late, before its fetch
    with CausalReader(db) as reader:
        steps = build_series_steps(reader.observations(_SECTION, t), until=t)
    # Only the first step is filled; the lm_late step is a hole (its obs is not yet available).
    filled = [s for s in steps if not s.is_empty]
    assert [s.free for s in filled] == [10]
    assert any(s.is_empty for s in steps)
    assert steps[-1].grid_utc <= t  # extended up to floor(t)


# --------------------------------------------------------------------------------------
# (e) Embargo stays on Last-Modified even if fetched_utc is outside the window.
# --------------------------------------------------------------------------------------
def test_embargo_on_last_modified_even_if_fetched_outside_window(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    lm_in = datetime(2027, 2, 18, 10, 0, 6, tzinfo=UTC)  # inside the embargo window
    fetched_out = datetime(2027, 2, 25, 10, 0, 6, tzinfo=UTC)  # fetched after the window
    _build(db, snapshots=[(1, lm_in, 10)], publications=[(fetched_out, lm_in, 1, False)])
    log = tmp_path / "embargo_access.log"
    t = datetime(2027, 3, 1, 0, 0, tzinfo=_MADRID)  # after the window, obs is available
    with CausalReader(db, embargo_log_path=log) as reader, pytest.raises(EmbargoError):
        reader.observations(_SECTION, t)  # last_modified in window -> blocked despite fetched
