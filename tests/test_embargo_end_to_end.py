"""End-to-end final-week embargo through the generators (rule 3, D-011, D-012).

Covers two paths for ``make series`` (build_all_series) and ``make dataset-cadence``
(build_cadence):
- Path 1: the cutoff t is inside the embargo window -> refused by the t-tripwire before any
  window data is read.
- Path 2: t is after the window but the database holds observations whose Last-Modified falls in
  16-22 Feb -> refused by last_modified_in_window; with final_eval the read is allowed and logged as
  granted/final_eval.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from carpark.data.build_series import build_all_series
from carpark.data.reader import EmbargoError
from carpark.eval.dataset_cadence import build_cadence

_MADRID = ZoneInfo("Europe/Madrid")
_SECTION = "sec-A"
_BEFORE = datetime(2027, 2, 10, 12, 0, 6, tzinfo=UTC)  # outside the window
_INSIDE = datetime(2027, 2, 18, 10, 0, 6, tzinfo=UTC)  # 16-22 Feb Madrid: inside the window
_INSIDE_T = datetime(2027, 2, 17, 0, 0, tzinfo=_MADRID)  # a cutoff inside the window
_AFTER_T = datetime(2027, 2, 25, 0, 0, tzinfo=_MADRID)  # a cutoff after the window


def _rfc(dt: datetime) -> str:
    return format_datetime(dt.astimezone(UTC), usegmt=True)


def _build(path: Path, instants: list[tuple[int, datetime]]) -> None:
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
        CREATE TABLE sections (guid TEXT PRIMARY KEY, name TEXT, type TEXT, placement_type TEXT,
            monitoring_type TEXT);
        CREATE TABLE fetch_log (fetched_utc TEXT, ok INTEGER, changed INTEGER, message TEXT,
            http_status INTEGER, latency_ms REAL, etag TEXT, last_modified TEXT, bytes INTEGER,
            listing_status INTEGER, listing_latency_ms REAL);
        """
    )
    con.execute("INSERT INTO sections (guid, name) VALUES (?, 'A')", (_SECTION,))
    for sid, lm in instants:
        con.execute("INSERT INTO snapshots (id, last_modified, sha256) VALUES (?, ?, ?)",
                    (sid, _rfc(lm), f"sha{sid}"))
        con.execute(
            "INSERT INTO publications (fetched_utc, last_modified, snapshot_id, sha256, is_new, "
            "inferred) VALUES (?, ?, ?, ?, 1, 0)",
            ((lm + timedelta(seconds=1)).isoformat(), _rfc(lm), sid, f"sha{sid}"),
        )
        con.execute(  # the capture attempt that brought it (the data cut follows them)
            "INSERT INTO fetch_log (fetched_utc, ok, http_status) VALUES (?, 1, 200)",
            ((lm + timedelta(seconds=1)).isoformat(),),
        )
        con.execute(
            "INSERT INTO section_obs (snapshot_id, section_guid, total, free, state, n_items, "
            "n_items_free, n_items_occ, n_items_other) VALUES (?, ?, 100, ?, 0, 0, 0, 0, 0)",
            (sid, _SECTION, 10 * sid),
        )
    con.commit()
    con.close()


def _db(tmp_path: Path) -> Path:
    db = tmp_path / "db.sqlite"
    _build(db, [(1, _BEFORE), (2, _INSIDE)])
    return db


def _embargo_log() -> Path:
    return Path(os.environ["CARPARK_EMBARGO_LOG"])  # redirected to a tmp file by conftest


# --------------------------------------------------------------------------------------
# make series (build_all_series)
# --------------------------------------------------------------------------------------
def test_series_refused_when_cutoff_inside_window(tmp_path: Path) -> None:
    with pytest.raises(EmbargoError):
        build_all_series(_db(tmp_path), tmp_path / "out", until=_INSIDE_T, until_source="test")


def test_series_refused_when_window_data_from_later_cutoff(tmp_path: Path) -> None:
    with pytest.raises(EmbargoError):
        build_all_series(_db(tmp_path), tmp_path / "out", until=_AFTER_T, until_source="test")
    reasons = {r for e in _read(_embargo_log()) for r in e.get("reasons", [])}
    assert "last_modified_in_window" in reasons


def test_series_allowed_with_final_eval_and_logged(tmp_path: Path) -> None:
    build_all_series(
        _db(tmp_path), tmp_path / "out", until=_AFTER_T, final_eval=True, until_source="test"
    )
    granted = [e for e in _read(_embargo_log()) if e.get("mode") == "final_eval"]
    assert granted
    assert all(e["granted"] is True for e in granted)


# --------------------------------------------------------------------------------------
# make dataset-cadence (build_cadence)
# --------------------------------------------------------------------------------------
def test_cadence_refused_when_cutoff_inside_window(tmp_path: Path) -> None:
    with pytest.raises(EmbargoError):
        build_cadence(_db(tmp_path), until=_INSIDE_T, until_source="test")


def test_cadence_refused_when_window_data_from_later_cutoff(tmp_path: Path) -> None:
    with pytest.raises(EmbargoError):
        build_cadence(_db(tmp_path), until=_AFTER_T, until_source="test")


def test_cadence_allowed_with_final_eval(tmp_path: Path) -> None:
    result = build_cadence(_db(tmp_path), until=_AFTER_T, final_eval=True, until_source="test")
    assert result["final_eval"] is True
    granted = [e for e in _read(_embargo_log()) if e.get("mode") == "final_eval"]
    assert granted


def _read(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
