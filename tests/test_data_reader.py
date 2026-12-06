"""Tests for the causal SQLite reader (spec § "Notación, datos y pérdida"; D-003, D-005, D-011).

These tests are synthetic: each builds a tiny SQLite database in a temporary directory,
so they need no real data from $CARPARK_DATA.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from carpark.data import CausalReader, EmbargoError, Observation

_MADRID = ZoneInfo("Europe/Madrid")
_SECTION = "sec-A"


# --------------------------------------------------------------------------------------
# Database builder helpers
# --------------------------------------------------------------------------------------
def _rfc1123(dt: datetime) -> str:
    """Format a UTC datetime as an RFC 1123 Last-Modified header string."""
    return format_datetime(dt.astimezone(UTC), usegmt=True)


def _create_schema(con: sqlite3.Connection) -> None:
    con.executescript(
        """
        CREATE TABLE snapshots (
            id INTEGER PRIMARY KEY,
            fetched_utc TEXT,
            last_modified TEXT,
            sha256 TEXT UNIQUE,
            source_file TEXT
        );
        CREATE TABLE publications (
            fetched_utc TEXT PRIMARY KEY,
            last_modified TEXT,
            snapshot_id INTEGER,
            sha256 TEXT,
            is_new INTEGER,
            inferred INTEGER
        );
        CREATE TABLE section_obs (
            snapshot_id INTEGER,
            section_guid TEXT,
            total INTEGER,
            free INTEGER,
            state INTEGER,
            n_items INTEGER,
            n_items_free INTEGER,
            n_items_occ INTEGER,
            n_items_other INTEGER
        );
        """
    )


def _add_snapshot(
    con: sqlite3.Connection,
    snap_id: int,
    *,
    section_guid: str = _SECTION,
    total: int = 100,
    free: int = 10,
    state: int = 0,
) -> None:
    """Insert one snapshot and its single-section aggregate row."""
    con.execute(
        "INSERT INTO snapshots (id, sha256, source_file) VALUES (?, ?, ?)",
        (snap_id, f"sha-{snap_id}", f"file-{snap_id}.json"),
    )
    con.execute(
        "INSERT INTO section_obs (snapshot_id, section_guid, total, free, state, "
        "n_items, n_items_free, n_items_occ, n_items_other) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (snap_id, section_guid, total, free, state, total, free, total - free, 0),
    )


def _add_publication(
    con: sqlite3.Connection,
    *,
    fetched_utc: datetime,
    last_modified: datetime,
    snapshot_id: int,
    inferred: bool = False,
) -> None:
    con.execute(
        "INSERT INTO publications (fetched_utc, last_modified, snapshot_id, sha256, "
        "is_new, inferred) VALUES (?, ?, ?, ?, ?, ?)",
        (
            fetched_utc.astimezone(UTC).isoformat(),
            _rfc1123(last_modified),
            snapshot_id,
            f"sha-{snapshot_id}",
            0 if inferred else 1,
            1 if inferred else 0,
        ),
    )


def _make_db(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    _create_schema(con)
    return con


# --------------------------------------------------------------------------------------
# Causality
# --------------------------------------------------------------------------------------
def test_causality_future_data_does_not_change_past_query(tmp_path: Path) -> None:
    """Spec §"Pruebas": altering data after t leaves a query at t unchanged, bit for bit."""
    db = tmp_path / "jerez_parking.sqlite"
    base = datetime(2026, 12, 6, 0, 5, 6, tzinfo=UTC)
    con = _make_db(db)
    # Three snapshots with distinct free values.
    _add_snapshot(con, 1, free=10)
    _add_snapshot(con, 2, free=20)
    _add_snapshot(con, 3, free=30)
    for i, snap in enumerate((1, 2, 3)):
        lm = base + timedelta(minutes=5 * i)
        _add_publication(
            con, fetched_utc=lm + timedelta(seconds=1), last_modified=lm, snapshot_id=snap
        )
    con.commit()
    con.close()

    t = base + timedelta(minutes=5)  # instant of snapshot 2
    reader = CausalReader(db)
    before = reader.observations(_SECTION, t)
    reader.close()
    assert [o.free for o in before] == [10, 20]  # only lm <= t

    # Now add future rows and mutate a future snapshot's values.
    con = sqlite3.connect(db)
    _add_snapshot(con, 4, free=99)
    _add_publication(
        con,
        fetched_utc=base + timedelta(minutes=15),
        last_modified=base + timedelta(minutes=15),
        snapshot_id=4,
    )
    con.execute("UPDATE section_obs SET free = 777 WHERE snapshot_id = 3")  # future snapshot
    con.commit()
    con.close()

    reader = CausalReader(db)
    after = reader.observations(_SECTION, t)
    # Sanity: the new future row is visible when we query far enough ahead.
    future = reader.observations(_SECTION, base + timedelta(minutes=20))
    reader.close()
    assert after == before  # bit-for-bit identical: no leakage from the future
    assert [o.free for o in future] == [10, 20, 777, 99]


def test_causality_cutoff_is_inclusive(tmp_path: Path) -> None:
    """An observation whose last_modified equals t is included (last_modified <= t)."""
    db = tmp_path / "db.sqlite"
    lm = datetime(2026, 12, 10, 8, 0, 6, tzinfo=UTC)
    con = _make_db(db)
    _add_snapshot(con, 1, free=42)
    _add_publication(con, fetched_utc=lm + timedelta(seconds=2), last_modified=lm, snapshot_id=1)
    con.commit()
    con.close()

    reader = CausalReader(db)
    assert reader.latest(_SECTION, lm) is not None
    assert reader.latest(_SECTION, lm - timedelta(seconds=1)) is None
    reader.close()


def test_naive_datetime_is_rejected(tmp_path: Path) -> None:
    """t must be timezone-aware so everything stays in UTC internally."""
    db = tmp_path / "db.sqlite"
    con = _make_db(db)
    con.commit()
    con.close()
    reader = CausalReader(db)
    with pytest.raises(ValueError, match="aware"):
        reader.observations(_SECTION, datetime(2026, 12, 6, 0, 0))  # noqa: DTZ001
    reader.close()


# --------------------------------------------------------------------------------------
# A -> B -> A repetition and inferred rows (D-005)
# --------------------------------------------------------------------------------------
def test_repetition_a_b_a_reconstructed(tmp_path: Path) -> None:
    """D-005: a state that returns to a previous one is reconstructed (inferred rows)."""
    db = tmp_path / "db.sqlite"
    base = datetime(2026, 12, 6, 1, 0, 6, tzinfo=UTC)
    con = _make_db(db)
    _add_snapshot(con, 1, free=10)  # state A
    _add_snapshot(con, 2, free=5)  # state B
    t0, t1, t2 = (base + timedelta(minutes=5 * i) for i in range(3))
    _add_publication(con, fetched_utc=t0 + timedelta(seconds=1), last_modified=t0, snapshot_id=1)
    _add_publication(con, fetched_utc=t1 + timedelta(seconds=1), last_modified=t1, snapshot_id=2)
    # A -> B -> A: the third publication points back to snapshot 1, inferred.
    _add_publication(
        con, fetched_utc=t2 + timedelta(seconds=1), last_modified=t2, snapshot_id=1, inferred=True
    )
    con.commit()
    con.close()

    reader = CausalReader(db)
    obs = reader.observations(_SECTION, t2)
    assert [o.free for o in obs] == [10, 5, 10]  # returns to A, not stuck at B
    assert [o.inferred for o in obs] == [False, False, True]
    assert reader.latest(_SECTION, t1).free == 5
    assert reader.latest(_SECTION, t2).free == 10
    assert reader.latest(_SECTION, t2).inferred is True
    reader.close()


def test_inferred_rows_can_be_excluded(tmp_path: Path) -> None:
    """Inferred rows are marked and can be excluded so the method may treat them apart."""
    db = tmp_path / "db.sqlite"
    base = datetime(2026, 12, 6, 2, 0, 6, tzinfo=UTC)
    con = _make_db(db)
    _add_snapshot(con, 1, free=10)
    _add_snapshot(con, 2, free=5)
    t0, t1, t2 = (base + timedelta(minutes=5 * i) for i in range(3))
    _add_publication(con, fetched_utc=t0 + timedelta(seconds=1), last_modified=t0, snapshot_id=1)
    _add_publication(con, fetched_utc=t1 + timedelta(seconds=1), last_modified=t1, snapshot_id=2)
    _add_publication(
        con, fetched_utc=t2 + timedelta(seconds=1), last_modified=t2, snapshot_id=1, inferred=True
    )
    con.commit()
    con.close()

    reader = CausalReader(db)
    kept = reader.observations(_SECTION, t2, include_inferred=False)
    assert [o.free for o in kept] == [10, 5]
    assert all(o.inferred is False for o in kept)
    reader.close()


# --------------------------------------------------------------------------------------
# Deduplication: several downloads with the same Last-Modified = one observation
# --------------------------------------------------------------------------------------
def test_same_last_modified_is_one_observation(tmp_path: Path) -> None:
    """Spec: several downloads with the same Last-Modified collapse to one observation."""
    db = tmp_path / "db.sqlite"
    lm = datetime(2026, 12, 6, 3, 0, 6, tzinfo=UTC)
    con = _make_db(db)
    _add_snapshot(con, 1, free=7)
    # Two correct downloads, same Last-Modified, different capture times.
    _add_publication(con, fetched_utc=lm + timedelta(seconds=1), last_modified=lm, snapshot_id=1)
    _add_publication(con, fetched_utc=lm + timedelta(seconds=61), last_modified=lm, snapshot_id=1)
    con.commit()
    con.close()

    reader = CausalReader(db)
    obs = reader.observations(_SECTION, lm + timedelta(minutes=5))
    assert len(obs) == 1
    assert obs[0].free == 7
    reader.close()


def test_observation_types_are_utc_aware(tmp_path: Path) -> None:
    """Returned instants are UTC tz-aware datetimes (internal time is UTC)."""
    db = tmp_path / "db.sqlite"
    lm = datetime(2026, 12, 6, 4, 0, 6, tzinfo=UTC)
    con = _make_db(db)
    _add_snapshot(con, 1)
    _add_publication(con, fetched_utc=lm + timedelta(seconds=1), last_modified=lm, snapshot_id=1)
    con.commit()
    con.close()

    reader = CausalReader(db)
    o = reader.latest(_SECTION, lm + timedelta(minutes=1))
    assert isinstance(o, Observation)
    assert o.last_modified.tzinfo is not None
    assert o.last_modified.utcoffset() == timedelta(0)
    assert o.last_modified == lm
    reader.close()


# --------------------------------------------------------------------------------------
# Embargo of the final week (16-22 Feb 2027 Europe/Madrid) and D-011 logging
# --------------------------------------------------------------------------------------
def _embargo_db(tmp_path: Path) -> Path:
    """A DB with observations spread across early and mid February 2027."""
    db = tmp_path / "db.sqlite"
    con = _make_db(db)
    _add_snapshot(con, 1, free=1)
    _add_snapshot(con, 2, free=2)
    # One observation before the embargo, one inside it (UTC instants). The in-window one is
    # at 10:00 UTC = 11:00 Madrid, before the 12:00 Madrid query instant used in the tests.
    before = datetime(2027, 2, 10, 12, 0, 6, tzinfo=UTC)
    inside = datetime(2027, 2, 18, 10, 0, 6, tzinfo=UTC)
    _add_publication(con, fetched_utc=before, last_modified=before, snapshot_id=1)
    _add_publication(con, fetched_utc=inside, last_modified=inside, snapshot_id=2)
    con.commit()
    con.close()
    return db


def _read_log(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_embargo_rejects_without_final_eval_and_logs(tmp_path: Path) -> None:
    """D-011/rule 3: a rejected read of the final week is logged before raising."""
    db = _embargo_db(tmp_path)
    log = tmp_path / "embargo_access.log"
    t = datetime(2027, 2, 18, 12, 0, 0, tzinfo=_MADRID)
    reader = CausalReader(db, final_eval=False, embargo_log_path=log)
    with pytest.raises(EmbargoError):
        reader.observations(_SECTION, t)
    reader.close()
    entries = _read_log(log)
    assert len(entries) == 1
    assert entries[0]["granted"] is False
    assert entries[0]["final_eval"] is False


def test_embargo_allows_with_final_eval_and_logs(tmp_path: Path) -> None:
    """With final_eval the read is allowed and still recorded as an access (D-011)."""
    db = _embargo_db(tmp_path)
    log = tmp_path / "embargo_access.log"
    t = datetime(2027, 2, 18, 12, 0, 0, tzinfo=_MADRID)
    reader = CausalReader(db, final_eval=True, embargo_log_path=log)
    obs = reader.observations(_SECTION, t)  # must not raise
    reader.close()
    assert [o.free for o in obs] == [1, 2]
    entries = _read_log(log)
    assert len(entries) == 1
    assert entries[0]["granted"] is True
    assert entries[0]["final_eval"] is True


def test_embargo_window_boundaries(tmp_path: Path) -> None:
    """The window is [2027-02-16 00:00, 2027-02-23 00:00) Europe/Madrid."""
    db = _embargo_db(tmp_path)
    log = tmp_path / "embargo_access.log"
    reader = CausalReader(db, final_eval=False, embargo_log_path=log)

    just_before = datetime(2027, 2, 15, 23, 59, 59, tzinfo=_MADRID)
    start = datetime(2027, 2, 16, 0, 0, 0, tzinfo=_MADRID)
    end = datetime(2027, 2, 23, 0, 0, 0, tzinfo=_MADRID)

    reader.observations(_SECTION, just_before)  # allowed, not an embargo access
    with pytest.raises(EmbargoError):
        reader.observations(_SECTION, start)  # first embargoed instant
    reader.observations(_SECTION, end)  # exactly at the open end: allowed
    reader.close()

    entries = _read_log(log)
    # Only the single in-window attempt is logged; the two allowed reads are not.
    assert len(entries) == 1
    assert entries[0]["granted"] is False


def test_no_log_outside_embargo(tmp_path: Path) -> None:
    """Reads outside the embargo window never touch the audit log."""
    db = _embargo_db(tmp_path)
    log = tmp_path / "embargo_access.log"
    reader = CausalReader(db, final_eval=False, embargo_log_path=log)
    reader.observations(_SECTION, datetime(2027, 2, 10, 12, 0, 0, tzinfo=_MADRID))
    reader.latest(_SECTION, datetime(2027, 1, 1, 0, 0, 0, tzinfo=UTC))
    reader.close()
    assert _read_log(log) == []
