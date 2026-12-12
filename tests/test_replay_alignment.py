"""M-4 alignment tests: y_true = grid step at s+h, revealed at fetched_utc (D-022).

The prediction of grid step ``s`` is emitted at ``t_pred = s + offset`` (D-030, offset from
``carpark.data.periods``) and targets the step ``s + h``.

Covers:

* persistence predictor at h=0 yields zero loss on a dense series;
* a publication with ``last_modified = 10:00:00`` and ``fetched_utc = 10:01:00`` becomes the
  y_true of the 10:00 step, revealed at 10:01:00 (the fetched_utc of the collector's download),
  NOT at 10:00:30 nor at the last_modified instant;
* when the target step is never revealed by ``t_end``, the prediction is counted as dangling and
  no loss row is emitted.
"""

from __future__ import annotations

import math
import sqlite3
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

from carpark.data.periods import emission_instant, emission_offset
from carpark.data.reader import CausalReader
from carpark.eval.replay import constant_free_predictor, persistence_predictor, run_replay

_SECTION = "sec-A"


def _rfc1123(dt: datetime) -> str:
    return format_datetime(dt.astimezone(UTC), usegmt=True)


def _schema(con: sqlite3.Connection) -> None:
    con.executescript(
        """
        CREATE TABLE snapshots (id INTEGER PRIMARY KEY, fetched_utc TEXT, last_modified TEXT,
            sha256 TEXT UNIQUE, source_file TEXT);
        CREATE TABLE publications (fetched_utc TEXT PRIMARY KEY, last_modified TEXT,
            snapshot_id INTEGER, sha256 TEXT, is_new INTEGER, inferred INTEGER);
        CREATE TABLE section_obs (snapshot_id INTEGER, section_guid TEXT, total INTEGER,
            free INTEGER, state INTEGER, n_items INTEGER, n_items_free INTEGER,
            n_items_occ INTEGER, n_items_other INTEGER);
        """
    )


def _insert(con: sqlite3.Connection, snap_id: int, total: int, free: int,
            fetched: datetime, last_mod: datetime) -> None:
    con.execute(
        "INSERT INTO snapshots (id, sha256, source_file) VALUES (?, ?, ?)",
        (snap_id, f"sha-{snap_id}", f"file-{snap_id}.json"),
    )
    con.execute(
        "INSERT INTO section_obs (snapshot_id, section_guid, total, free, state, n_items, "
        "n_items_free, n_items_occ, n_items_other) VALUES (?, ?, ?, ?, 0, ?, ?, ?, 0)",
        (snap_id, _SECTION, total, free, total, free, total - free),
    )
    con.execute(
        "INSERT INTO publications (fetched_utc, last_modified, snapshot_id, sha256, is_new, "
        "inferred) VALUES (?, ?, ?, ?, 1, 0)",
        (
            fetched.astimezone(UTC).isoformat(),
            _rfc1123(last_mod),
            snap_id,
            f"sha-{snap_id}",
        ),
    )


def _dense_series(path: Path, base: datetime, free_series: list[int]) -> None:
    con = sqlite3.connect(path)
    _schema(con)
    for i, free in enumerate(free_series):
        lm = base + timedelta(minutes=5 * i)
        _insert(con, i + 1, total=100, free=free, fetched=lm, last_mod=lm)
    con.commit()
    con.close()


def test_persistence_h0_zero_loss(tmp_path: Path) -> None:
    """Persistence at h=0 on a dense series: every revealed loss is zero.

    Note (m-6): the zero loss relies on the synthetic download being no later than the emission
    instant (here ``fetched_utc == last_modified == s <= s + offset``), so the prediction of step
    ``s`` already sees that step's own publication. With a download after ``s + offset`` the
    persistence input would be the previous step and the loss would no longer be zero.
    ``t_end`` includes the emission offset (D-030) so the last step's prediction is emitted.
    """
    db = tmp_path / "jerez.sqlite"
    base = datetime(2026, 12, 6, 0, 0, 0, tzinfo=UTC)
    free_series = [10, 20, 30, 40, 50]
    _dense_series(db, base, free_series)

    t_start = base
    t_end = base + timedelta(minutes=5 * (len(free_series) - 1)) + emission_offset()

    with CausalReader(db) as reader:
        result = run_replay(reader, persistence_predictor(), _SECTION, t_start, t_end,
                            horizon_min=0)

    # All targets are revealed at their own tick (fetched == last_modified for each step).
    assert result.n_predictions_made == len(free_series)
    assert result.n_predictions_revealed == len(free_series)
    assert result.n_predictions_dangling == 0
    assert result.n_scored == len(free_series)
    for loss in result.losses["loss"].tolist():
        assert math.isclose(loss, 0.0, abs_tol=1e-12)
    assert math.isclose(result.mae, 0.0, abs_tol=1e-12)


def test_publication_at_x06_becomes_truth_of_x0_step(tmp_path: Path) -> None:
    """y_true for the 10:00 step is the publication with lm=10:00; revealed at its fetched_utc.

    Timeline (M-4 + author correction):
    * 09:00:00 publication, fetched 09:00:00 (prior-step publication).
    * 10:00:00 publication, fetched 10:01:00 (the fresh "10:00 step" obs).
    * step 09:00 (emitted at 09:00 + offset, D-030), horizon = 60 min, target_t = 10:00.

    The author's correction: the revelation is driven by ``fetched_utc`` of the collector's
    download (10:01:00), NOT by the source's ``last_modified`` (10:00:00) nor by any intermediate
    instant like 10:00:30.
    """
    db = tmp_path / "jerez.sqlite"
    base_day = datetime(2026, 12, 6, 0, 0, 0, tzinfo=UTC)
    nine = base_day + timedelta(hours=9)
    ten = base_day + timedelta(hours=10)

    con = sqlite3.connect(db)
    _schema(con)
    # Prior publication: last_modified = 09:00:00, fetched = 09:00:00. Will be y_hat input at 09:00.
    _insert(con, 1, total=100, free=70, fetched=nine, last_mod=nine)
    # Fresh publication for the 10:00 grid step: last_modified = 10:00:00, fetched = 10:01:00.
    _insert(con, 2, total=100, free=20, fetched=ten + timedelta(minutes=1), last_mod=ten)
    con.commit()
    con.close()

    # ---- (1) Before the fetch (t_end = 10:00:30): no revealed loss, dangling >= 1.
    with CausalReader(db) as reader:
        early = run_replay(
            reader, constant_free_predictor(50.0), _SECTION,
            t_start=nine, t_end=ten + timedelta(seconds=30), horizon_min=60,
        )
    assert early.n_predictions_revealed == 0
    assert early.n_predictions_dangling >= 1
    assert early.losses.empty

    # ---- (2) After the fetch (t_end = 10:10): the 09:00 prediction for target 10:00 is revealed.
    with CausalReader(db) as reader:
        late = run_replay(
            reader, constant_free_predictor(50.0), _SECTION,
            t_start=nine, t_end=ten + timedelta(minutes=10), horizon_min=60,
        )
    # Find the revealed row of the 09:00 step; it was emitted at 09:00 + offset (D-030).
    row = late.losses[late.losses["step_utc"] == nine].iloc[0]
    assert row["t_pred"].to_pydatetime() == emission_instant(nine)
    # y_true equals the free of the 10:00 publication (fresh snapshot), NOT the prior 09:00 one.
    assert row["y_true"] == 20.0
    # t_reveal equals the collector's fetched_utc: 10:01:00, not 10:00:00 nor 10:00:30.
    expected_reveal = ten + timedelta(minutes=1)
    assert row["t_reveal"].to_pydatetime() == expected_reveal
    assert row["target_t"].to_pydatetime() == ten
    # Loss is |50 - 20| / 100 = 0.30.
    assert math.isclose(row["loss"], 0.30, abs_tol=1e-9)


def test_horizon_not_revealed_yet_is_dangling(tmp_path: Path) -> None:
    """Step 09:00, h=60, t_end=09:30: target_t=10:00 > t_end, so the prediction is dangling."""
    db = tmp_path / "jerez.sqlite"
    base_day = datetime(2026, 12, 6, 0, 0, 0, tzinfo=UTC)
    nine = base_day + timedelta(hours=9)
    ten = base_day + timedelta(hours=10)

    con = sqlite3.connect(db)
    _schema(con)
    _insert(con, 1, total=100, free=70, fetched=nine, last_mod=nine)
    # The future 10:00 publication exists in the DB, but with fetched after t_end.
    _insert(con, 2, total=100, free=20, fetched=ten + timedelta(minutes=1), last_mod=ten)
    con.commit()
    con.close()

    with CausalReader(db) as reader:
        result = run_replay(
            reader, constant_free_predictor(50.0), _SECTION,
            t_start=nine, t_end=nine + timedelta(minutes=30), horizon_min=60,
        )
    assert result.n_predictions_dangling >= 1
    assert result.n_predictions_revealed == 0
    assert result.losses.empty
