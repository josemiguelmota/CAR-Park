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

from carpark.data import (
    CausalReader,
    EmbargoError,
    Observation,
    PublicationRecord,
    SnapshotRecord,
)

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

    # Just after snapshot 2 was fetched (its fetched_utc = lm + 1 s); snapshot 3 is not yet seen.
    t = base + timedelta(minutes=5, seconds=2)
    reader = CausalReader(db)
    before = reader.observations(_SECTION, t)
    reader.close()
    assert [o.free for o in before] == [10, 20]  # only last_modified <= t and fetched_utc <= t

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
    # Capture time equals the publication instant so availability does not mask the cutoff test.
    _add_publication(con, fetched_utc=lm, last_modified=lm, snapshot_id=1)
    con.commit()
    con.close()

    reader = CausalReader(db)
    assert reader.latest(_SECTION, lm) is not None  # last_modified == t and fetched_utc == t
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
    # Query just after each publication was fetched (fetched_utc = instant + 1 s).
    obs = reader.observations(_SECTION, t2 + timedelta(seconds=2))
    assert [o.free for o in obs] == [10, 5, 10]  # returns to A, not stuck at B
    assert [o.inferred for o in obs] == [False, False, True]
    assert reader.latest(_SECTION, t1 + timedelta(seconds=2)).free == 5
    assert reader.latest(_SECTION, t2 + timedelta(seconds=2)).free == 10
    assert reader.latest(_SECTION, t2 + timedelta(seconds=2)).inferred is True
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
# Embargo of the final week (16-22 Feb 2027 Europe/Madrid): strict semantics (D-012),
# D-011 logging, and the dedicated live_mode path (D-012 decision 2).
# --------------------------------------------------------------------------------------
def _db_no_window(tmp_path: Path) -> Path:
    """A DB whose only observation is outside the embargo window (10 Feb 2027)."""
    db = tmp_path / "db_no_window.sqlite"
    con = _make_db(db)
    _add_snapshot(con, 1, free=1)
    before = datetime(2027, 2, 10, 12, 0, 6, tzinfo=UTC)
    _add_publication(con, fetched_utc=before, last_modified=before, snapshot_id=1)
    con.commit()
    con.close()
    return db


def _db_with_window(tmp_path: Path) -> Path:
    """A DB with one observation before the window and one inside it (18 Feb 2027)."""
    db = tmp_path / "db_with_window.sqlite"
    con = _make_db(db)
    _add_snapshot(con, 1, free=1)
    _add_snapshot(con, 2, free=2)
    before = datetime(2027, 2, 10, 12, 0, 6, tzinfo=UTC)
    inside = datetime(2027, 2, 18, 10, 0, 6, tzinfo=UTC)  # inside the window
    _add_publication(con, fetched_utc=before, last_modified=before, snapshot_id=1)
    _add_publication(con, fetched_utc=inside, last_modified=inside, snapshot_id=2)
    con.commit()
    con.close()
    return db


def _read_log(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _eval_accesses(path: Path) -> list[dict[str, object]]:
    """Entries that count as final-evaluation accesses in the embargo audit log."""
    return [e for e in _read_log(path) if e.get("mode") == "final_eval"]


# -- strict gating on last_modified (B-1) and the t-tripwire ----------------------------
def test_embargo_tripwire_rejects_without_final_eval_and_logs(tmp_path: Path) -> None:
    """Rule 3/D-011: a query whose t is in the window is logged and rejected (tripwire)."""
    db = _db_no_window(tmp_path)  # no in-window data yet
    log = tmp_path / "embargo_access.log"
    t = datetime(2027, 2, 18, 12, 0, 0, tzinfo=_MADRID)
    reader = CausalReader(db, final_eval=False, embargo_log_path=log)
    with pytest.raises(EmbargoError):
        reader.observations(_SECTION, t)
    reader.close()
    entries = _read_log(log)
    assert len(entries) == 1
    assert entries[0]["granted"] is False
    assert "t_tripwire" in entries[0]["reasons"]


def test_embargo_strict_blocks_window_data_from_a_later_t(tmp_path: Path) -> None:
    """D-012 B-1: the reviewer bypass. t after the window, data inside it, final_eval=False.

    Under the old (t-only) gating this returned embargoed data silently; now it must raise
    and leave an audit entry.
    """
    db = _db_with_window(tmp_path)
    log = tmp_path / "embargo_access.log"
    t = datetime(2027, 3, 1, 0, 0, 0, tzinfo=_MADRID)  # well after the window
    reader = CausalReader(db, final_eval=False, embargo_log_path=log)
    with pytest.raises(EmbargoError):
        reader.observations(_SECTION, t)
    reader.close()
    entries = _read_log(log)
    assert len(entries) == 1
    assert entries[0]["granted"] is False
    assert "last_modified_in_window" in entries[0]["reasons"]


def test_embargo_allows_window_data_with_final_eval_from_later_t(tmp_path: Path) -> None:
    """With final_eval the legitimate post-embargo read is allowed and logged as evaluation."""
    db = _db_with_window(tmp_path)
    log = tmp_path / "embargo_access.log"
    live_log = tmp_path / "live_access.log"
    t = datetime(2027, 3, 1, 0, 0, 0, tzinfo=_MADRID)
    reader = CausalReader(
        db, final_eval=True, embargo_log_path=log, live_log_path=live_log
    )
    obs = reader.observations(_SECTION, t)  # must not raise
    reader.close()
    assert [o.free for o in obs] == [1, 2]
    entries = _read_log(log)
    assert len(entries) == 1
    assert entries[0]["granted"] is True
    assert entries[0]["mode"] == "final_eval"
    assert _read_log(live_log) == []  # evaluation never writes to the live channel


def test_embargo_window_boundaries(tmp_path: Path) -> None:
    """The t-tripwire window is [2027-02-16 00:00, 2027-02-23 00:00) Europe/Madrid."""
    db = _db_no_window(tmp_path)  # isolate the t boundary from any in-window data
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
    assert len(entries) == 1
    assert entries[0]["granted"] is False


def test_no_log_outside_embargo(tmp_path: Path) -> None:
    """Reads that touch neither the window nor an in-window instant never log."""
    db = _db_no_window(tmp_path)
    log = tmp_path / "embargo_access.log"
    live_log = tmp_path / "live_access.log"
    reader = CausalReader(db, final_eval=False, embargo_log_path=log, live_log_path=live_log)
    reader.observations(_SECTION, datetime(2027, 2, 10, 12, 0, 0, tzinfo=_MADRID))
    reader.latest(_SECTION, datetime(2027, 1, 1, 0, 0, 0, tzinfo=UTC))
    reader.close()
    assert _read_log(log) == []
    assert _read_log(live_log) == []


# -- live_mode (D-012 decision 2; four conditions) -------------------------------------
def test_live_mode_allows_window_data_and_logs_to_live_channel(tmp_path: Path) -> None:
    """Condition 4: a live read of the window is allowed and logged to live_access.log only."""
    db = _db_with_window(tmp_path)
    log = tmp_path / "embargo_access.log"
    live_log = tmp_path / "live_access.log"
    now = datetime(2027, 2, 18, 12, 0, 0, tzinfo=_MADRID)  # "now" is inside the window
    reader = CausalReader(
        db,
        live_mode=True,
        embargo_log_path=log,
        live_log_path=live_log,
        clock=lambda: now,
    )
    obs = reader.observations(_SECTION, now)  # t == now, data inside the window
    reader.close()
    assert [o.free for o in obs] == [1, 2]
    live_entries = _read_log(live_log)
    assert len(live_entries) == 1
    assert live_entries[0]["mode"] == "live"
    assert live_entries[0]["granted"] is True
    # A live access must not contaminate the evaluation audit log.
    assert _read_log(log) == []
    assert _eval_accesses(log) == []


def test_live_mode_rejects_future_t(tmp_path: Path) -> None:
    """Condition 1: live_mode only reads t <= now; a future t fails."""
    db = _db_with_window(tmp_path)
    now = datetime(2027, 2, 18, 12, 0, 0, tzinfo=_MADRID)
    reader = CausalReader(
        db,
        live_mode=True,
        embargo_log_path=tmp_path / "embargo_access.log",
        live_log_path=tmp_path / "live_access.log",
        clock=lambda: now,
    )
    with pytest.raises(ValueError, match="future"):
        reader.observations(_SECTION, now + timedelta(minutes=5))
    reader.close()


def test_live_mode_cannot_be_activated_from_eval(tmp_path: Path) -> None:
    """Condition 3: no carpark.eval module may activate live_mode."""
    db = _db_with_window(tmp_path)
    namespace: dict[str, object] = {
        "CausalReader": CausalReader,
        "db": str(db),
        "live_log": str(tmp_path / "live_access.log"),
        "embargo_log": str(tmp_path / "embargo_access.log"),
        "__name__": "carpark.eval.fake_experiment",  # pretend the caller lives in carpark.eval
    }
    source = (
        "reader = CausalReader(db, live_mode=True, "
        "live_log_path=live_log, embargo_log_path=embargo_log)"
    )
    with pytest.raises(RuntimeError, match=r"carpark\.eval"):
        exec(compile(source, "<carpark.eval.fake>", "exec"), namespace)


def test_final_eval_and_live_mode_are_mutually_exclusive(tmp_path: Path) -> None:
    """final_eval and live_mode are distinct paths and must not be combined."""
    db = _db_with_window(tmp_path)
    with pytest.raises(ValueError, match="mutually exclusive"):
        CausalReader(db, final_eval=True, live_mode=True)


# --------------------------------------------------------------------------------------
# Dataset-level reads (single access point, D-015): publications, snapshots, metadata
# --------------------------------------------------------------------------------------
def test_publication_records_are_causal_and_undeduplicated(tmp_path: Path) -> None:
    """publication_records returns every correct download with last_modified <= t (D-014)."""
    db = tmp_path / "db.sqlite"
    base = datetime(2026, 12, 6, 0, 0, 6, tzinfo=UTC)
    con = _make_db(db)
    _add_snapshot(con, 1, free=10)
    _add_snapshot(con, 2, free=5)
    # Two downloads share a Last-Modified; publication_records keeps both (no dedup).
    _add_publication(
        con, fetched_utc=base + timedelta(seconds=1), last_modified=base, snapshot_id=1
    )
    _add_publication(
        con, fetched_utc=base + timedelta(seconds=61), last_modified=base, snapshot_id=1
    )
    _add_publication(
        con,
        fetched_utc=base + timedelta(minutes=5, seconds=1),
        last_modified=base + timedelta(minutes=5),
        snapshot_id=2,
        inferred=True,
    )
    con.commit()
    con.close()

    reader = CausalReader(db)
    recs = reader.publication_records(base + timedelta(minutes=10))
    assert len(recs) == 3  # not deduplicated by Last-Modified
    assert all(isinstance(r, PublicationRecord) for r in recs)
    assert recs[-1].inferred is True
    # Causality by availability (D-022): at base + 61 s only the two base-fetched downloads are
    # seen; the base + 5 min publication has not been fetched yet.
    assert len(reader.publication_records(base + timedelta(seconds=61))) == 2
    assert len(reader.publication_records(base + timedelta(seconds=1))) == 1
    reader.close()


def test_publication_records_respect_embargo(tmp_path: Path) -> None:
    """Dataset reads are gated by the strict embargo too (D-012/D-015)."""
    db = _db_with_window(tmp_path)
    log = tmp_path / "embargo_access.log"
    reader = CausalReader(db, final_eval=False, embargo_log_path=log)
    with pytest.raises(EmbargoError):
        reader.publication_records(datetime(2027, 3, 1, 0, 0, tzinfo=_MADRID))
    reader.close()
    entries = _read_log(log)
    assert len(entries) == 1
    assert entries[0]["section_guid"] == "<publications>"
    assert entries[0]["granted"] is False


def test_snapshot_records_are_causal(tmp_path: Path) -> None:
    """snapshot_records returns unique snapshots with last_modified <= t, ordered."""
    db = tmp_path / "db.sqlite"
    base = datetime(2026, 12, 6, 0, 0, 6, tzinfo=UTC)
    con = _make_db(db)
    # _add_snapshot does not set snapshots.last_modified; set it explicitly here.
    _add_snapshot(con, 1, free=10)
    _add_snapshot(con, 2, free=5)
    con.execute(
        "UPDATE snapshots SET last_modified = ? WHERE id = 1",
        (format_datetime(base, usegmt=True),),
    )
    con.execute(
        "UPDATE snapshots SET last_modified = ? WHERE id = 2",
        (format_datetime(base + timedelta(minutes=5), usegmt=True),),
    )
    # A snapshot's availability is the earliest fetched_utc of its publications (D-022).
    _add_publication(con, fetched_utc=base, last_modified=base, snapshot_id=1)
    _add_publication(
        con,
        fetched_utc=base + timedelta(minutes=5, seconds=1),
        last_modified=base + timedelta(minutes=5),
        snapshot_id=2,
    )
    con.commit()
    con.close()

    reader = CausalReader(db)
    recs = reader.snapshot_records(base + timedelta(minutes=10))
    assert [r.snapshot_id for r in recs] == [1, 2]
    assert all(isinstance(r, SnapshotRecord) for r in recs)
    assert len(reader.snapshot_records(base)) == 1  # causal cutoff (only snapshot 1 is available)
    reader.close()


def test_section_metadata_empty_when_no_sections_table(tmp_path: Path) -> None:
    """section_metadata degrades gracefully when the sections table is absent."""
    db = tmp_path / "db.sqlite"
    con = _make_db(db)
    con.commit()
    con.close()
    reader = CausalReader(db)
    assert reader.section_metadata(datetime(2026, 12, 10, tzinfo=UTC)) == {}
    reader.close()


# --------------------------------------------------------------------------------------
# Log path resolution: explicit arg > environment variable > default (D-017)
# --------------------------------------------------------------------------------------
def test_embargo_log_path_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without an explicit path, the embargo log goes to $CARPARK_EMBARGO_LOG (D-017)."""
    db = _db_no_window(tmp_path)
    env_log = tmp_path / "env_embargo.log"
    monkeypatch.setenv("CARPARK_EMBARGO_LOG", str(env_log))
    reader = CausalReader(db, final_eval=False)  # no explicit log path
    with pytest.raises(EmbargoError):
        reader.observations(_SECTION, datetime(2027, 2, 18, 12, 0, tzinfo=_MADRID))
    reader.close()
    assert len(_read_log(env_log)) == 1


def test_explicit_log_path_beats_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit embargo_log_path overrides the environment variable (D-017 preference)."""
    db = _db_no_window(tmp_path)
    env_log = tmp_path / "env.log"
    explicit = tmp_path / "explicit.log"
    monkeypatch.setenv("CARPARK_EMBARGO_LOG", str(env_log))
    reader = CausalReader(db, final_eval=False, embargo_log_path=explicit)
    with pytest.raises(EmbargoError):
        reader.observations(_SECTION, datetime(2027, 2, 18, 12, 0, tzinfo=_MADRID))
    reader.close()
    assert len(_read_log(explicit)) == 1
    assert _read_log(env_log) == []
