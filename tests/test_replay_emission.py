"""D-030 + m-4: replay emits at ``step + offset`` and validates the horizon.

* m-4: ``horizon_min`` must be a non-negative multiple of the 5-minute grid; otherwise several
  predictions would target the same step and overwrite each other.
* D-030: the prediction of step ``s`` is emitted at ``s + offset`` (offset from periods.yaml via
  ``carpark.data.periods``), sees the causal view at that instant (D-022) and targets ``s + h``.
  A late or missing publication never delays nor skips the emission.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

import pytest

from carpark.data import periods as periods_mod
from carpark.data.periods import default_periods_path, emission_instant, emission_offset
from carpark.data.reader import CausalReader, Observation
from carpark.eval.replay import (
    constant_free_predictor,
    persistence_predictor,
    run_replay,
    write_replay,
)

_SECTION = "sec-A"
_DAY = datetime(2026, 12, 8, tzinfo=UTC)
_TEN = _DAY + timedelta(hours=10)


def _rfc1123(dt: datetime) -> str:
    return format_datetime(dt.astimezone(UTC), usegmt=True)


def _db(path: Path, rows: list[tuple[int, int, datetime, datetime]]) -> Path:
    """rows: (snapshot_id, free, last_modified, fetched_utc); K = 100."""
    con = sqlite3.connect(path)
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
    for snap, free, lm, fetched in rows:
        con.execute(
            "INSERT INTO snapshots (id, sha256, source_file) VALUES (?, ?, ?)",
            (snap, f"sha-{snap}", f"f-{snap}.json"),
        )
        con.execute(
            "INSERT INTO section_obs VALUES (?, ?, 100, ?, 0, 100, ?, ?, 0)",
            (snap, _SECTION, free, free, 100 - free),
        )
        con.execute(
            "INSERT INTO publications VALUES (?, ?, ?, ?, 1, 0)",
            (fetched.astimezone(UTC).isoformat(), _rfc1123(lm), snap, f"sha-{snap}"),
        )
    con.commit()
    con.close()
    return path


class _Recorder:
    """Persistence predictor that records what it saw and when it was called."""

    def __init__(self) -> None:
        self.calls: list[tuple[datetime, float | None]] = []

    def __call__(self, published: Observation | None, t: datetime) -> float | None:
        free = float(published.free) if published and published.free is not None else None
        self.calls.append((t, free))
        return free if free is not None else 0.0


# ------------------------------------------------------------------------------------- m-4
@pytest.mark.parametrize("bad", [-5, 3, 7, 61, 2.5])
def test_run_replay_rejects_horizon_not_multiple_of_grid(tmp_path: Path, bad: float) -> None:
    db = _db(tmp_path / "j.sqlite", [(1, 50, _TEN, _TEN)])
    with CausalReader(db) as reader, pytest.raises(ValueError, match="horizon_min"):
        run_replay(reader, constant_free_predictor(0.0), _SECTION, _TEN,
                   _TEN + timedelta(minutes=10), horizon_min=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("ok", [0, 5, 60, 120])
def test_run_replay_accepts_grid_multiples_and_zero(tmp_path: Path, ok: int) -> None:
    db = _db(tmp_path / "j.sqlite", [(1, 50, _TEN, _TEN)])
    with CausalReader(db) as reader:
        res = run_replay(reader, constant_free_predictor(0.0), _SECTION, _TEN,
                         _TEN + timedelta(minutes=10), horizon_min=ok)
    assert res.n_predictions_made >= 1


def test_one_prediction_per_target_step(tmp_path: Path) -> None:
    """Distinct emission steps map to distinct target steps: nothing is overwritten."""
    rows = [(i + 1, 10 * i, _TEN + timedelta(minutes=5 * i),
             _TEN + timedelta(minutes=5 * i, seconds=40)) for i in range(8)]
    db = _db(tmp_path / "j.sqlite", rows)
    with CausalReader(db) as reader:
        res = run_replay(reader, persistence_predictor(), _SECTION, _TEN,
                         _TEN + timedelta(minutes=40), horizon_min=10)
    df = res.losses
    assert df["target_t"].is_unique
    assert res.n_predictions_revealed + res.n_predictions_dangling == res.n_predictions_made
    for _, r in df.iterrows():
        assert r["target_t"] - r["step_utc"] == timedelta(minutes=10)
        assert r["t_pred"] - r["step_utc"] == emission_offset()
        assert r["t_reveal"] >= r["t_pred"]


# ------------------------------------------------------------------------------------ D-030
def test_publication_fetched_before_emission_is_seen(tmp_path: Path) -> None:
    """Fetched 10:01:00 < emission 10:01:30: the 10:00-step prediction sees the 10:00 value."""
    nine55 = _TEN - timedelta(minutes=5)
    db = _db(tmp_path / "j.sqlite", [
        (1, 70, nine55, nine55 + timedelta(minutes=1)),
        (2, 20, _TEN, _TEN + timedelta(minutes=1)),
    ])
    rec = _Recorder()
    with CausalReader(db) as reader:
        run_replay(reader, rec, _SECTION, _TEN, _TEN + timedelta(minutes=2), horizon_min=5)
    assert rec.calls == [(emission_instant(_TEN), 20.0)]
    assert rec.calls[0][0] == datetime(2026, 12, 8, 10, 1, 30, tzinfo=UTC)


def test_publication_fetched_after_emission_is_not_seen_and_emission_not_delayed(
    tmp_path: Path,
) -> None:
    """Fetched 10:01:45 > emission 10:01:30: the prediction uses 09:55 and is still emitted."""
    nine55 = _TEN - timedelta(minutes=5)
    db = _db(tmp_path / "j.sqlite", [
        (1, 70, nine55, nine55 + timedelta(minutes=1)),
        (2, 20, _TEN, _TEN + timedelta(minutes=1, seconds=45)),
    ])
    rec = _Recorder()
    with CausalReader(db) as reader:
        res = run_replay(reader, rec, _SECTION, _TEN, _TEN + timedelta(minutes=2), horizon_min=5)
    assert rec.calls == [(datetime(2026, 12, 8, 10, 1, 30, tzinfo=UTC), 70.0)]
    assert res.n_predictions_made == 1


def test_collector_gap_still_emits(tmp_path: Path) -> None:
    """No publication at all for the 10:00 step: a prediction is emitted at 10:01:30 anyway."""
    nine55 = _TEN - timedelta(minutes=5)
    ten05 = _TEN + timedelta(minutes=5)
    db = _db(tmp_path / "j.sqlite", [
        (1, 70, nine55, nine55 + timedelta(minutes=1)),
        (2, 40, ten05, ten05 + timedelta(minutes=1)),
    ])
    rec = _Recorder()
    with CausalReader(db) as reader:
        res = run_replay(reader, rec, _SECTION, _TEN, _TEN + timedelta(minutes=7), horizon_min=5)
    assert rec.calls == [
        (emission_instant(_TEN), 70.0),  # gap: last available datum, not delayed nor skipped
        (emission_instant(ten05), 40.0),
    ]
    assert res.n_predictions_made == 2


def test_replay_follows_the_accessor_not_a_constant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changing the offset in periods.yaml moves the emission instants (single source, D-030)."""
    text = default_periods_path().read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if not ln.startswith("prediction_emission_offset_s:")]
    alt = tmp_path / "periods.yaml"
    alt.write_text("\n".join([*lines, "prediction_emission_offset_s: 30"]) + "\n", encoding="utf-8")
    monkeypatch.setattr(periods_mod, "default_periods_path", lambda: alt)

    db = _db(tmp_path / "j.sqlite", [(1, 50, _TEN, _TEN)])
    rec = _Recorder()
    with CausalReader(db) as reader:
        res = run_replay(reader, rec, _SECTION, _TEN, _TEN + timedelta(minutes=1), horizon_min=0)
    assert [t for t, _ in rec.calls] == [_TEN + timedelta(seconds=30)]
    assert res.emission_offset_s == 30


def test_write_replay_records_offset(tmp_path: Path) -> None:
    db = _db(tmp_path / "j.sqlite", [(1, 50, _TEN, _TEN), (2, 60, _TEN + timedelta(minutes=5),
                                                          _TEN + timedelta(minutes=5))])
    t_end = _TEN + timedelta(minutes=10)
    with CausalReader(db) as reader:
        res = run_replay(reader, constant_free_predictor(0.0), _SECTION, _TEN, t_end,
                         horizon_min=5)
    run_dir = write_replay(
        res, tmp_path / "replay", run_id="r", series_id=_SECTION, predictor_name="c",
        horizon_min=5, t_start=_TEN, t_end=t_end, database_path=db, provisional=True,
    )
    offset_s = int(emission_offset().total_seconds())
    idx = json.loads((run_dir / "_index.json").read_text())
    man = json.loads((run_dir / "manifest.json").read_text())
    for doc in (idx, man):
        assert doc["prediction_emission_offset_s"] == offset_s
        assert doc["emission_policy"] == "step_start_plus_offset"
        assert doc["y_true_source"] == "grid_step_at_t_plus_h"
        assert doc["revelation_policy"] == "fetched_utc_of_step"
    assert "prediction_emission_offset_s" in man["provisional_params"]
