"""Tests for the dataset-level reader accessors used by the audit (D-015).

These are the API the auditor's audit_dataset.py migrates onto, so it no longer opens the
database directly. Synthetic SQLite, no real data needed.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from carpark.data import (
    CausalReader,
    EmbargoError,
    FetchLogRecord,
    ItemEventRecord,
    ItemRecord,
    SectionObsRecord,
)

_MADRID = ZoneInfo("Europe/Madrid")
_SECTION = "sec-A"


def _lm(dt: datetime) -> str:
    return format_datetime(dt.astimezone(UTC), usegmt=True)


def _build_db(path: Path, *, snapshot_lm: list[datetime]) -> None:
    """Build a DB with snapshots/section_obs/items/item_events/fetch_log for the given times."""
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE snapshots (id INTEGER PRIMARY KEY, fetched_utc TEXT, last_modified TEXT,
            sha256 TEXT UNIQUE, source_file TEXT);
        CREATE TABLE publications (fetched_utc TEXT PRIMARY KEY, last_modified TEXT,
            snapshot_id INTEGER, sha256 TEXT, is_new INTEGER, inferred INTEGER);
        CREATE TABLE section_obs (snapshot_id INTEGER, section_guid TEXT, total INTEGER,
            free INTEGER, state INTEGER, n_items INTEGER, n_items_free INTEGER,
            n_items_occ INTEGER, n_items_other INTEGER, PRIMARY KEY (snapshot_id, section_guid));
        CREATE TABLE items (guid TEXT PRIMARY KEY, section_guid TEXT, name TEXT, latitude REAL,
            longitude REAL, slot_type TEXT, device_type TEXT, first_seen_utc TEXT,
            last_seen_utc TEXT);
        CREATE TABLE item_events (snapshot_id INTEGER, item_guid TEXT, status INTEGER);
        CREATE TABLE fetch_log (fetched_utc TEXT, ok INTEGER, changed INTEGER, message TEXT,
            http_status INTEGER, latency_ms REAL, etag TEXT, last_modified TEXT, bytes INTEGER,
            listing_status INTEGER, listing_latency_ms REAL);
        """
    )
    con.execute(
        "INSERT INTO items (guid, section_guid, name, slot_type, device_type) VALUES "
        "('item-1', ?, 'Slot 1', 'standard', 'magnetometer')",
        (_SECTION,),
    )
    for i, lm in enumerate(snapshot_lm, start=1):
        con.execute(
            "INSERT INTO snapshots (id, last_modified, sha256) VALUES (?, ?, ?)",
            (i, _lm(lm), f"sha{i}"),
        )
        # One publication per snapshot: its fetched_utc defines the snapshot's availability (D-022).
        con.execute(
            "INSERT INTO publications (fetched_utc, last_modified, snapshot_id, sha256, is_new, "
            "inferred) VALUES (?, ?, ?, ?, 1, 0)",
            ((lm + timedelta(seconds=1)).astimezone(UTC).isoformat(), _lm(lm), i, f"sha{i}"),
        )
        con.execute(
            "INSERT INTO section_obs (snapshot_id, section_guid, total, free, state, n_items, "
            "n_items_free, n_items_occ, n_items_other) VALUES (?, ?, 100, ?, 0, 1, ?, ?, 0)",
            (i, _SECTION, 10 * i, 10 * i % 2, (10 * i + 1) % 2),
        )
        con.execute(
            "INSERT INTO item_events (snapshot_id, item_guid, status) VALUES (?, 'item-1', ?)",
            (i, i % 3),
        )
        con.execute(
            "INSERT INTO fetch_log (fetched_utc, ok, http_status, latency_ms, last_modified, "
            "bytes, listing_status) VALUES (?, 1, 200, 180.0, ?, 5000, 200)",
            ((lm + timedelta(seconds=1)).isoformat(), _lm(lm)),
        )
    con.commit()
    con.close()


def test_fetch_log_is_causal(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    base = datetime(2026, 12, 6, 0, 0, 6, tzinfo=UTC)
    _build_db(db, snapshot_lm=[base, base + timedelta(minutes=5), base + timedelta(minutes=10)])
    reader = CausalReader(db)
    recs = reader.fetch_log(base + timedelta(minutes=5, seconds=30))
    assert all(isinstance(r, FetchLogRecord) for r in recs)
    assert len(recs) == 2  # the 10-minute attempt is after t
    assert recs[0].ok is True
    assert recs[0].http_status == 200
    reader.close()


def test_items_metadata(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    base = datetime(2026, 12, 6, 0, 0, 6, tzinfo=UTC)
    _build_db(db, snapshot_lm=[base])
    reader = CausalReader(db)
    items = reader.items()
    assert items == [
        ItemRecord(
            guid="item-1",
            section_guid=_SECTION,
            name="Slot 1",
            latitude=None,
            longitude=None,
            slot_type="standard",
            device_type="magnetometer",
            first_seen_utc=None,
            last_seen_utc=None,
        )
    ]
    reader.close()


def test_item_events_causal(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    base = datetime(2026, 12, 6, 0, 0, 6, tzinfo=UTC)
    _build_db(db, snapshot_lm=[base, base + timedelta(minutes=5), base + timedelta(minutes=10)])
    reader = CausalReader(db)
    recs = reader.item_events(base + timedelta(minutes=5, seconds=30))
    assert all(isinstance(r, ItemEventRecord) for r in recs)
    assert [r.snapshot_id for r in recs] == [1, 2]  # snapshot 3 (lm +10 min) excluded
    reader.close()


def test_section_obs_raw_and_filter(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    base = datetime(2026, 12, 6, 0, 0, 6, tzinfo=UTC)
    _build_db(db, snapshot_lm=[base, base + timedelta(minutes=5)])
    reader = CausalReader(db)
    recs = reader.section_obs(base + timedelta(minutes=10))
    assert all(isinstance(r, SectionObsRecord) for r in recs)
    assert [r.snapshot_id for r in recs] == [1, 2]
    assert [r.total for r in recs] == [100, 100]  # raw per-snapshot aggregate preserved
    assert [r.free for r in recs] == [10, 20]
    only = reader.section_obs(base + timedelta(minutes=10), section_guid="other")
    assert only == []
    reader.close()


def test_dataset_accessors_respect_embargo(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    inside = datetime(2027, 2, 18, 10, 0, 6, tzinfo=UTC)  # inside the embargo window
    _build_db(db, snapshot_lm=[inside])
    log = tmp_path / "embargo_access.log"
    t = datetime(2027, 3, 1, 0, 0, tzinfo=_MADRID)  # after the window
    reader = CausalReader(db, final_eval=False, embargo_log_path=log)
    for accessor in (reader.fetch_log, reader.item_events, reader.section_obs):
        with pytest.raises(EmbargoError):
            accessor(t)
    reader.close()
    labels = {e["section_guid"] for e in _read_log_lines(log)}
    assert labels == {"<fetch_log>", "<item_events>", "<section_obs>"}


def test_integrity_check(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    base = datetime(2026, 12, 6, 0, 0, 6, tzinfo=UTC)
    _build_db(db, snapshot_lm=[base])
    reader = CausalReader(db)
    assert reader.integrity_check() == "ok"
    reader.close()


def _read_log_lines(path: Path) -> list[dict[str, object]]:
    import json

    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
