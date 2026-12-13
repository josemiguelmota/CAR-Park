"""Tests for the reproducible cadence generator (D-014, D-015)."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

from carpark.data import PublicationRecord, SnapshotRecord
from carpark.eval.dataset_cadence import build_cadence, compute_cadence


def _pub(lm: datetime, snap: int, *, inferred: bool = False) -> PublicationRecord:
    return PublicationRecord(
        fetched_utc=lm + timedelta(seconds=1),
        last_modified=lm,
        snapshot_id=snap,
        is_new=not inferred,
        inferred=inferred,
    )


def test_compute_cadence_figures() -> None:
    """Cadence is measured on the minute grid; second jitter is reported separately."""
    base = datetime(2026, 12, 6, 0, 0, 6, tzinfo=UTC)
    lms = [
        base,  # 00:00:06
        base.replace(minute=5, second=6),  # +300 s exactly
        base.replace(minute=10, second=8),  # +302 s
        base.replace(minute=15, second=6),  # +298 s
    ]
    pubs = [_pub(lms[0], 1), _pub(lms[0], 1, inferred=True)]  # duplicate -> one observation
    pubs += [_pub(lms[1], 2), _pub(lms[2], 3), _pub(lms[3], 4, inferred=True)]
    snaps = [
        SnapshotRecord(1, lms[0]),
        SnapshotRecord(2, lms[1]),
        SnapshotRecord(3, lms[3]),  # 10-minute gap after lms[1]
    ]
    c = compute_cadence(pubs, snaps)
    pub = c["publications"]
    assert pub["n_rows"] == 5
    assert pub["n_inferred"] == 2
    assert pub["n_distinct_last_modified"] == 4
    assert pub["n_intervals"] == 3
    assert pub["all_minute_part_multiple_of_5"] is True
    assert pub["seconds_past_mark_counts"] == {"6": 3, "8": 1}
    assert pub["interval_minute_grid_counts"] == {"5": 3}
    iv = pub["interval_seconds"]
    assert iv["n_exactly_300"] == 1
    assert iv["n_within_300_pm2"] == 3
    assert iv["n_ge_600"] == 0

    snap = c["snapshots"]
    assert snap["n_distinct"] == 3
    assert snap["interval_minute_grid_counts"] == {"5": 1, "10": 1}


def _write_cadence_db(path: Path) -> None:
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE snapshots (id INTEGER PRIMARY KEY, fetched_utc TEXT, last_modified TEXT,
            sha256 TEXT UNIQUE, source_file TEXT);
        CREATE TABLE publications (fetched_utc TEXT PRIMARY KEY, last_modified TEXT,
            snapshot_id INTEGER, sha256 TEXT, is_new INTEGER, inferred INTEGER DEFAULT 0);
        CREATE TABLE fetch_log (fetched_utc TEXT, ok INTEGER, changed INTEGER, message TEXT,
            http_status INTEGER, latency_ms REAL, etag TEXT, last_modified TEXT, bytes INTEGER,
            listing_status INTEGER, listing_latency_ms REAL);
        """
    )
    base = datetime(2026, 12, 6, 0, 0, 6, tzinfo=UTC)
    # Collector polls every minute up to 00:59:06 (the data cut follows the last attempt).
    for minute in range(60):
        con.execute(
            "INSERT INTO fetch_log (fetched_utc, ok, http_status) VALUES (?, 1, 200)",
            ((base + timedelta(minutes=minute)).isoformat(),),
        )
    lms = [base, base.replace(minute=5, second=7), base.replace(minute=10, second=6)]
    for i, lm in enumerate(lms, start=1):
        con.execute(
            "INSERT INTO snapshots (id, last_modified, sha256) VALUES (?, ?, ?)",
            (i, format_datetime(lm, usegmt=True), f"sha{i}"),
        )
        con.execute(
            "INSERT INTO publications (fetched_utc, last_modified, snapshot_id, sha256, is_new, "
            "inferred) VALUES (?, ?, ?, ?, 1, 0)",
            ((lm + timedelta(seconds=1)).isoformat(), format_datetime(lm, usegmt=True), i, f"s{i}"),
        )
    con.commit()
    con.close()


def test_build_cadence_through_reader(tmp_path: Path) -> None:
    """build_cadence reads through the reader and produces the figures end to end."""
    db = tmp_path / "jerez_parking.sqlite"
    _write_cadence_db(db)
    result = build_cadence(db, until=datetime(2026, 12, 6, 1, 0, 0, tzinfo=UTC))
    assert result["publications"]["n_distinct_last_modified"] == 3
    assert result["snapshots"]["n_distinct"] == 3
    assert result["generated_by"] == "carpark.eval.dataset_cadence"
