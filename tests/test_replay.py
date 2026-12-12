"""Protocol A replay: analytic constant predictor, causal reads, and late-fetch respects D-022.

Covers the M-4 semantics: the prediction of grid step ``s`` (emitted at ``s + offset``, D-030) is
revealed at ``fetched_utc`` of the grid step ``s + h``; no loss row is emitted before that reveal.
"""

from __future__ import annotations

import math
import sqlite3
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

import pandas as pd

from carpark.data.periods import emission_instant, emission_offset
from carpark.data.reader import CausalReader
from carpark.eval.replay import LOSS_COLUMNS, constant_free_predictor, run_replay, write_replay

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


def _insert_snapshot(con: sqlite3.Connection, snap_id: int, total: int, free: int) -> None:
    con.execute(
        "INSERT INTO snapshots (id, sha256, source_file) VALUES (?, ?, ?)",
        (snap_id, f"sha-{snap_id}", f"file-{snap_id}.json"),
    )
    con.execute(
        "INSERT INTO section_obs (snapshot_id, section_guid, total, free, state, n_items, "
        "n_items_free, n_items_occ, n_items_other) VALUES (?, ?, ?, ?, 0, ?, ?, ?, 0)",
        (snap_id, _SECTION, total, free, total, free, total - free),
    )


def _insert_publication(
    con: sqlite3.Connection, fetched: datetime, last_mod: datetime, snap_id: int
) -> None:
    con.execute(
        "INSERT INTO publications (fetched_utc, last_modified, snapshot_id, sha256, is_new, "
        "inferred) VALUES (?, ?, ?, ?, 1, 0)",
        (fetched.astimezone(UTC).isoformat(), _rfc1123(last_mod), snap_id, f"sha-{snap_id}"),
    )


def _build_db(path: Path, free_series: list[int], base: datetime, *, total: int = 100) -> None:
    con = sqlite3.connect(path)
    _schema(con)
    for i, free in enumerate(free_series):
        snap = i + 1
        _insert_snapshot(con, snap, total, free)
        lm = base + timedelta(minutes=5 * i)
        _insert_publication(con, lm, lm, snap)  # fetched == last_modified for a clean analytic case
    con.commit()
    con.close()


def test_constant_predictor_yields_analytic_loss(tmp_path: Path) -> None:
    """Predict 0 free, horizon = one grid step; check the revealed loss for each target (M-4).

    With fetched == last_modified at every step, the prediction of step t_i for target t_{i+1}
    is revealed at the next emission tick. One loss row per (i -> i+1) transition. ``t_end``
    includes the emission offset (D-030) so the last step's prediction is emitted too.
    """
    db = tmp_path / "jerez.sqlite"
    base = datetime(2026, 12, 6, 0, 0, 0, tzinfo=UTC)
    free_series = [10, 20, 30, 40, 50]
    _build_db(db, free_series, base)

    predictor = constant_free_predictor(0.0)  # always predict 0 free
    t_start = base
    t_end = base + timedelta(minutes=5 * (len(free_series) - 1)) + emission_offset()

    with CausalReader(db) as reader:
        result = run_replay(reader, predictor, _SECTION, t_start, t_end, horizon_min=5)

    # 5 predictions made (one per tick), 4 revealed (last prediction targets beyond t_end).
    assert result.n_predictions_made == len(free_series)
    assert result.n_predictions_revealed == len(free_series) - 1
    assert result.n_predictions_dangling == 1

    losses = result.losses["loss"].tolist()
    assert len(losses) == len(free_series) - 1
    for i, loss in enumerate(losses, start=1):
        assert math.isclose(loss, free_series[i] / 100.0, abs_tol=1e-9)

    expected_mae = sum(free_series[1:]) / 100.0 / (len(free_series) - 1)
    assert math.isclose(result.mae, expected_mae, abs_tol=1e-9)


def test_late_fetch_hides_publication_at_t(tmp_path: Path) -> None:
    """A pub with ``last_modified <= t`` but ``fetched_utc > t`` is NOT visible at t (D-022)."""
    db = tmp_path / "jerez.sqlite"
    base = datetime(2026, 12, 6, 0, 0, 0, tzinfo=UTC)
    con = sqlite3.connect(db)
    _schema(con)
    # One snapshot (free=10) whose last_modified is base but was fetched much later.
    _insert_snapshot(con, 1, total=100, free=10)
    _insert_publication(con, fetched=base + timedelta(hours=1), last_mod=base, snap_id=1)
    # A second snapshot published later with a timely fetch.
    _insert_snapshot(con, 2, total=100, free=50)
    lm2 = base + timedelta(minutes=5)
    _insert_publication(con, fetched=lm2 + timedelta(seconds=1), last_mod=lm2, snap_id=2)
    con.commit()
    con.close()

    captured_at_start: dict[str, float | None] = {}

    def recorder(published, t):  # type: ignore[no-untyped-def]
        if t == emission_instant(base):  # prediction of the base step (D-030)
            captured_at_start["free"] = float(published.free) if published else None
        return 0.0

    with CausalReader(db) as reader:
        run_replay(reader, recorder, _SECTION, base, base + timedelta(minutes=5), horizon_min=5)
    # The late-fetched publication was NOT visible at t=base.
    assert captured_at_start["free"] is None


def test_write_replay_emits_manifest(tmp_path: Path) -> None:
    db = tmp_path / "jerez.sqlite"
    base = datetime(2026, 12, 6, 0, 0, 0, tzinfo=UTC)
    _build_db(db, [10, 20, 30], base)
    with CausalReader(db) as reader:
        result = run_replay(reader, constant_free_predictor(0.0), _SECTION,
                            base, base + timedelta(minutes=10), horizon_min=5)
    out = tmp_path / "replay"
    run_dir = write_replay(
        result, out, run_id="r1", series_id=_SECTION, predictor_name="constant_free",
        horizon_min=5, t_start=base, t_end=base + timedelta(minutes=10),
        database_path=db, provisional=True,
    )
    assert (run_dir / "losses.parquet").is_file()
    assert (run_dir / "_index.json").is_file()
    assert (run_dir / "manifest.json").is_file()
    df = pd.read_parquet(run_dir / "losses.parquet")
    assert list(df.columns) == list(LOSS_COLUMNS) == [
        "step_utc", "t_pred", "t_reveal", "target_t", "y_hat", "y_true", "k", "loss",
        "out_of_range",
    ]
    import json as _json
    summary = _json.loads((run_dir / "_index.json").read_text())
    assert summary["y_true_source"] == "grid_step_at_t_plus_h"
    assert summary["revelation_policy"] == "fetched_utc_of_step"
