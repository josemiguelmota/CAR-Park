"""Tests for the 5-minute grid and variable-capacity series construction (spec §2).

Unit tests are synthetic and operate on the pure ``build_series_steps`` function so they need
no database. A light smoke test runs against the real database at $CARPARK_DATA when present.
"""

from __future__ import annotations

import itertools
import json
import os
import sqlite3
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

import pandas as pd
import pytest

from carpark.data import CausalReader
from carpark.data.build_series import build_all_series, steps_to_dataframe
from carpark.data.grid import (
    GRID_STEP,
    GridStep,
    build_series_steps,
    floor_to_step,
)
from carpark.data.reader import Observation

_SECTION = "sec-A"


def _obs(
    lm: datetime,
    *,
    free: int | None,
    total: int | None,
    fetched: datetime | None = None,
    inferred: bool = False,
) -> Observation:
    """Build a minimal Observation for grid tests."""
    return Observation(
        section_guid=_SECTION,
        last_modified=lm,
        fetched_utc=fetched or (lm + timedelta(seconds=6)),
        snapshot_id=1,
        total=total,
        free=free,
        state=0,
        n_items=total,
        n_items_free=free,
        n_items_occ=None,
        n_items_other=None,
        inferred=inferred,
    )


# --------------------------------------------------------------------------------------
# Grid alignment
# --------------------------------------------------------------------------------------
def test_floor_to_step_aligns_to_five_minutes() -> None:
    """A Last-Modified at :06s past a 5-minute multiple floors to that multiple."""
    dt = datetime(2026, 12, 6, 8, 5, 6, tzinfo=UTC)
    assert floor_to_step(dt) == datetime(2026, 12, 6, 8, 5, 0, tzinfo=UTC)
    assert floor_to_step(datetime(2026, 12, 6, 8, 9, 59, tzinfo=UTC)) == datetime(
        2026, 12, 6, 8, 5, 0, tzinfo=UTC
    )


def test_empty_observations_give_empty_series() -> None:
    assert build_series_steps([]) == []


# --------------------------------------------------------------------------------------
# Empty steps are holes (no fill)
# --------------------------------------------------------------------------------------
def test_missing_step_is_a_hole_not_filled() -> None:
    """Spec §2: a step with no observation stays empty (NaN) and is not imputed."""
    base = datetime(2026, 12, 6, 0, 0, 6, tzinfo=UTC)
    obs = [
        _obs(base, free=10, total=100),  # bin 0
        _obs(base + 2 * GRID_STEP, free=20, total=100),  # bin 2 (bin 1 skipped)
    ]
    steps = build_series_steps(obs)
    assert len(steps) == 3  # continuous grid: bins 0, 1, 2
    assert [s.is_empty for s in steps] == [False, True, False]
    hole = steps[1]
    assert hole.free is None and hole.total is None and hole.y is None
    assert hole.n_obs == 0
    assert hole.grid_utc == datetime(2026, 12, 6, 0, 5, 0, tzinfo=UTC)
    assert [s.free for s in steps] == [10, None, 20]


# --------------------------------------------------------------------------------------
# Two observations in the same step: keep the most recent valid one
# --------------------------------------------------------------------------------------
def test_two_observations_same_step_keeps_latest() -> None:
    """Spec §2: the last valid observation within the step is kept."""
    g = datetime(2026, 12, 6, 1, 0, 0, tzinfo=UTC)
    early = _obs(g + timedelta(seconds=6), free=10, total=100)
    late = _obs(g + timedelta(seconds=250), free=15, total=100)  # same 5-min bin, later
    steps = build_series_steps([early, late])
    assert len(steps) == 1
    assert steps[0].free == 15  # latest within the step
    assert steps[0].n_obs == 2
    # Order of the input must not matter.
    steps_rev = build_series_steps([late, early])
    assert steps_rev[0].free == 15


# --------------------------------------------------------------------------------------
# Variable capacity: normalisation uses the K in force at each instant
# --------------------------------------------------------------------------------------
def test_variable_capacity_normalisation() -> None:
    """Spec §2 / "Capacidad variable": y = F / K uses the K in force at each step."""
    base = datetime(2026, 12, 6, 2, 0, 6, tzinfo=UTC)
    obs = [
        _obs(base, free=50, total=100),  # K = 100 -> y = 0.5
        _obs(base + GRID_STEP, free=60, total=120),  # K changed to 120 -> y = 0.5
        _obs(base + 2 * GRID_STEP, free=30, total=120),  # y = 0.25
    ]
    steps = build_series_steps(obs)
    assert [s.total for s in steps] == [100, 120, 120]
    ys = [s.y for s in steps]
    assert ys == pytest.approx([0.5, 0.5, 0.25])
    assert all(not s.out_of_range for s in steps)


# --------------------------------------------------------------------------------------
# Out-of-range values are conserved and flagged (rule 9; Porvera D-013)
# --------------------------------------------------------------------------------------
def test_out_of_range_values_conserved_and_flagged() -> None:
    """Values outside [0, K] are kept raw and marked, never clipped (rule 9)."""
    base = datetime(2026, 12, 6, 3, 0, 6, tzinfo=UTC)
    obs = [
        _obs(base, free=130, total=100),  # free > K
        _obs(base + GRID_STEP, free=-5, total=100),  # free < 0
        _obs(base + 2 * GRID_STEP, free=10, total=0),  # K = 0
        _obs(base + 3 * GRID_STEP, free=10, total=100),  # valid
    ]
    steps = build_series_steps(obs)
    assert [s.out_of_range for s in steps] == [True, True, True, False]
    # Raw values conserved, not corrected.
    assert [s.free for s in steps] == [130, -5, 10, 10]
    assert [s.total for s in steps] == [100, 100, 0, 100]
    # y is conserved when K > 0 (even if > 1); undefined when K <= 0.
    assert steps[0].y == pytest.approx(1.3)
    assert steps[1].y == pytest.approx(-0.05)
    assert steps[2].y is None
    assert steps[3].y == pytest.approx(0.1)


def test_inferred_flag_propagates_to_step() -> None:
    """The inferred mark (D-005) survives resampling onto the grid."""
    base = datetime(2026, 12, 6, 5, 0, 6, tzinfo=UTC)
    steps = build_series_steps([_obs(base, free=10, total=100, inferred=True)])
    assert steps[0].inferred is True


# --------------------------------------------------------------------------------------
# Representation sanity
# --------------------------------------------------------------------------------------
def test_gridstep_fields() -> None:
    base = datetime(2026, 12, 6, 6, 0, 6, tzinfo=UTC)
    step = build_series_steps([_obs(base, free=10, total=100)])[0]
    assert isinstance(step, GridStep)
    assert step.grid_utc == datetime(2026, 12, 6, 6, 0, 0, tzinfo=UTC)
    assert step.last_modified == base
    assert step.is_empty is False


# --------------------------------------------------------------------------------------
# Parquet representation and end-to-end build
# --------------------------------------------------------------------------------------
def test_steps_to_dataframe_representation() -> None:
    """Holes become NaN/NaT rows; K and F stay nullable integers; y is float."""
    base = datetime(2026, 12, 6, 7, 0, 6, tzinfo=UTC)
    steps = build_series_steps(
        [_obs(base, free=10, total=100), _obs(base + 2 * GRID_STEP, free=130, total=100)]
    )
    df = steps_to_dataframe(steps)
    assert list(df["is_empty"]) == [False, True, False]
    assert df["total"].dtype == "Int64"
    assert df["free"].dtype == "Int64"
    assert pd.isna(df.loc[1, "free"])  # hole stays NA, not filled
    assert pd.isna(df.loc[1, "grid_utc"]) is False  # the grid instant still exists
    assert df.loc[1, "y"] != df.loc[1, "y"]  # NaN
    assert bool(df.loc[2, "out_of_range"]) is True
    assert int(df.loc[2, "free"]) == 130  # conserved


def _write_mini_db(path: Path, section: str) -> None:
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE publications (fetched_utc TEXT PRIMARY KEY, last_modified TEXT,
            snapshot_id INTEGER, sha256 TEXT, is_new INTEGER, inferred INTEGER DEFAULT 0);
        CREATE TABLE section_obs (snapshot_id INTEGER, section_guid TEXT, total INTEGER,
            free INTEGER, state INTEGER, n_items INTEGER, n_items_free INTEGER,
            n_items_occ INTEGER, n_items_other INTEGER, PRIMARY KEY (snapshot_id, section_guid));
        CREATE TABLE sections (guid TEXT PRIMARY KEY, parking_guid TEXT, name TEXT,
            latitude REAL, longitude REAL, monitoring_type TEXT, placement_type TEXT,
            type TEXT, first_seen_utc TEXT, last_seen_utc TEXT);
        CREATE TABLE fetch_log (fetched_utc TEXT, ok INTEGER, changed INTEGER, message TEXT,
            http_status INTEGER, latency_ms REAL, etag TEXT, last_modified TEXT, bytes INTEGER,
            listing_status INTEGER, listing_latency_ms REAL);
        """
    )
    con.execute(
        "INSERT INTO sections (guid, name, type, placement_type, monitoring_type) "
        "VALUES (?, ?, ?, ?, ?)",
        (section, "Test Street", "parking", '["directions_car"]', "sensor"),
    )
    base = datetime(2026, 12, 6, 9, 0, 6, tzinfo=UTC)
    rows = [(1, 100, 50), (2, 120, 60)]  # K changes 100 -> 120; skip a bin to make a hole
    offsets = [0, 2]
    for (snap, total, free), off in zip(rows, offsets, strict=True):
        con.execute(
            "INSERT INTO section_obs (snapshot_id, section_guid, total, free, state, n_items, "
            "n_items_free, n_items_occ, n_items_other) VALUES (?, ?, ?, ?, 0, ?, ?, ?, 0)",
            (snap, section, total, free, total, free, total - free),
        )
        lm = base + off * GRID_STEP
        con.execute(
            "INSERT INTO publications (fetched_utc, last_modified, snapshot_id, sha256, is_new, "
            "inferred) VALUES (?, ?, ?, ?, 1, 0)",
            (lm.isoformat(), format_datetime(lm, usegmt=True), snap, f"sha{snap}"),
        )
    # Collector polls (every capture attempt is a fetch_log row; the data cut follows them).
    for minute in range(13):
        con.execute(
            "INSERT INTO fetch_log (fetched_utc, ok, http_status) VALUES (?, 1, 200)",
            ((base + timedelta(minutes=minute)).isoformat(),),
        )
    con.commit()
    con.close()


def test_build_all_series_end_to_end(tmp_path: Path) -> None:
    """build_all_series writes one Parquet per section and a correct index."""
    db = tmp_path / "jerez_parking.sqlite"
    _write_mini_db(db, _SECTION)
    out = tmp_path / "series"
    # Last poll 09:12:06, after the last observation's step is due (09:10 + emission offset): the
    # grid ends at its bin (no trailing holes here, D-032 8).
    until = datetime(2026, 12, 6, 9, 12, 30, tzinfo=UTC)
    summaries = build_all_series(db, out, until=until)

    assert len(summaries) == 1
    parquet = out / f"{_SECTION}.parquet"
    assert parquet.exists()
    df = pd.read_parquet(parquet)
    assert len(df) == 3  # bins 0, 1 (hole), 2
    assert list(df["is_empty"]) == [False, True, False]
    assert list(df["total"].dropna().astype(int)) == [100, 120]  # variable K preserved
    assert df.loc[0, "y"] == pytest.approx(0.5)
    assert df.loc[2, "y"] == pytest.approx(0.5)  # 60/120, uses in-force K

    index = json.loads((out / "_index.json").read_text())
    assert index["n_sections"] == 1
    assert index["step_seconds"] == 300
    sec = index["sections"][0]
    assert sec["n_steps"] == 3
    assert sec["n_empty_before_last_obs"] == 1  # the skipped bin is a real source hole
    assert sec["n_empty_after_last_obs"] == 0  # until is at the last observation, no horizon
    assert sec["name"] == "Test Street"


# --------------------------------------------------------------------------------------
# Smoke test against the real database (skipped when absent)
# --------------------------------------------------------------------------------------
def _real_db() -> Path | None:
    root = os.environ.get("CARPARK_DATA")
    candidates = []
    if root:
        candidates.append(Path(root) / "jerez_parking.sqlite")
    candidates.append(Path.home() / "carpark-data" / "jerez_parking.sqlite")
    for c in candidates:
        if c.exists():
            return c
    return None


@pytest.mark.requires_data
def test_smoke_real_database_builds_23_series() -> None:
    """Smoke: build the grid for every section of the real database (content not asserted)."""
    db = _real_db()
    if db is None:
        pytest.skip("real database not available")
    until = datetime.now(UTC)
    with CausalReader(db) as reader:
        guids = reader.section_guids()
        assert len(guids) == 23
        for guid in guids:
            steps = build_series_steps(reader.observations(guid, until))
            assert steps, f"section {guid} produced no steps"
            # Grid is continuous at 5-minute spacing (consecutive steps differ by one bin).
            for a, b in itertools.pairwise(steps):
                assert b.grid_utc - a.grid_utc == GRID_STEP
            # Any filled step has a Last-Modified inside its 5-minute bin.
            for s in steps:
                if not s.is_empty:
                    assert s.last_modified is not None
                    assert floor_to_step(s.last_modified) == s.grid_utc
