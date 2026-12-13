"""D-032 (H-5): one implementation of q1-q3; the per-step series are the detector on each prefix.

The protocol (benchmark levels) needs q1-q3 at every step. It must not re-implement them: the
series functions of ``carpark.quality.detectors`` give, at each step, exactly what the real detector
returns at that instant (D-032 table):

* q1 and q2 on the grid prefix ending at the step (``q1_absence`` / ``q2_frozen``);
* q3 on the publication in force at the instant (``compute_quality(..., published=
  reader.latest(sec, t))``), evaluated at the emission instant ``s + offset`` (D-030).
"""

from __future__ import annotations

import random
import sqlite3
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

import pytest

from carpark.data import CausalReader
from carpark.data.grid import GRID_STEP, GridStep, build_series_steps
from carpark.quality.detectors import (
    QualityConfig,
    compute_quality,
    q1_absence,
    q1_absence_series,
    q2_frozen,
    q2_frozen_series,
    q3_delay_series,
)

_START = datetime(2026, 12, 6, 0, 0, tzinfo=UTC)
_K = 50


def _gs(grid_utc: datetime, free: int) -> GridStep:
    lm = grid_utc + timedelta(seconds=6)
    out = free < 0 or free > _K
    return GridStep(
        grid_utc=grid_utc, last_modified=lm, fetched_utc=lm + timedelta(seconds=1),
        total=_K, free=free, y=free / _K, inferred=False, out_of_range=out, is_empty=False,
        n_obs=1, snapshot_id=1,
    )


def _hole(step: GridStep) -> GridStep:
    return replace(
        step, last_modified=None, fetched_utc=None, total=None, free=None, y=None,
        out_of_range=False, is_empty=True, n_obs=0, snapshot_id=None,
    )


def _random_grid(seed: int, n_days: int = 2) -> list[GridStep]:
    """Seeded grid with frozen runs (day and night), holes and F<0 steps."""
    rng = random.Random(seed)
    steps: list[GridStep] = []
    free = 20
    for i in range(n_days * 288):
        t = _START + i * GRID_STEP
        r = rng.random()
        if r < 0.55:
            pass  # frozen: same F as before
        elif r < 0.9:
            free = max(0, min(_K, free + rng.randint(-3, 3)))
        step = _gs(t, free)
        r2 = rng.random()
        if r2 < 0.05:
            step = _hole(step)
        elif r2 < 0.07:
            step = _gs(t, -rng.randint(1, 5))
        steps.append(step)
    return steps


# --------------------------------------------------------------------------------------
# q1 and q2: series == detector on every grid prefix
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("window_min", [5, 30, 60, 90])
def test_q1_series_equals_detector_on_prefixes(seed: int, window_min: int) -> None:
    steps = _random_grid(seed)
    series = q1_absence_series(steps, window_min=window_min)
    each = [q1_absence(steps[: i + 1], window_min=window_min) for i in range(len(steps))]
    assert series == each


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("hours", [(8, 22), (0, 24), (10, 11)])
def test_q2_series_equals_detector_on_prefixes(seed: int, hours: tuple[int, int]) -> None:
    steps = _random_grid(seed)
    holidays = frozenset({date(2026, 12, 7)})  # day 2 of the grid
    series = q2_frozen_series(steps, activity_hours=hours, holidays=holidays)
    each = [
        q2_frozen(steps[: i + 1], activity_hours=hours, holidays=holidays)
        for i in range(len(steps))
    ]
    assert series == each
    assert any(v > 0 for v in series)  # not vacuous


def test_q2_series_counts_the_current_step_and_spans_inactive_steps() -> None:
    """The run counts the current step and is not broken by inactive steps (the detector's rule).

    The removed protocol copy reset the run at every inactive step and did not count the current
    step; that was the 52 % disagreement found by the reviewer (H-5).
    """
    # 06:30 .. 07:25 UTC (07:30 .. 08:25 Madrid): frozen across the 08:00 activity start.
    base = datetime(2026, 12, 10, 6, 30, tzinfo=UTC)
    steps = [_gs(base + i * GRID_STEP, 10) for i in range(12)]
    series = q2_frozen_series(steps, activity_hours=(8, 22))
    assert series[5] == 0.0  # 07:55 Madrid: inactive
    assert series[6] == pytest.approx(5 / 360)  # 08:00: the current active step counts
    assert series[11] == pytest.approx(30 / 360)  # 6 active steps, inactive ones do not break it


# --------------------------------------------------------------------------------------
# q3: series == compute_quality(published=reader.latest(sec, t)).q3 at every instant
# --------------------------------------------------------------------------------------
_SECTION = "sec-A"


def _rfc(dt: datetime) -> str:
    return format_datetime(dt.astimezone(UTC), usegmt=True)


def _build_db(
    path: Path,
    snapshots: list[tuple[int, datetime, int]],
    publications: list[tuple[datetime, datetime, int, bool]],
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
            "INSERT INTO section_obs VALUES (?, ?, 100, ?, 0, 0, 0, 0, 0)", (sid, _SECTION, free)
        )
    for fetched, lm, sid, inferred in publications:
        con.execute(
            "INSERT INTO publications VALUES (?, ?, ?, ?, ?, ?)",
            (fetched.astimezone(UTC).isoformat(), _rfc(lm), sid, f"sha{sid}",
             0 if inferred else 1, 1 if inferred else 0),
        )
    con.commit()
    con.close()


def _awkward_db(tmp_path: Path) -> tuple[Path, datetime]:
    """Regular 5-min publications plus every awkward case of the publication timeline (D-022).

    A late fetch (after the 90 s emission instant), a long gap, an A->B->A revert with an old
    Last-Modified, a stale republish of an old file, and consecutive re-serves of one snapshot.
    """
    base = datetime(2026, 12, 10, 9, 0, 6, tzinfo=UTC)
    snaps: list[tuple[int, datetime, int]] = []
    pubs: list[tuple[datetime, datetime, int, bool]] = []
    sid = 0
    for i in range(30):
        if 12 <= i < 20:
            continue  # 40-minute gap
        sid += 1
        lm = base + i * GRID_STEP
        snaps.append((sid, lm, 10 + i))
        fetched = lm + (timedelta(minutes=3) if i == 5 else timedelta(seconds=2))  # i=5: late
        pubs.append((fetched, lm, sid, False))
        if i == 8:  # consecutive re-serves of the same snapshot
            pubs.append((fetched + timedelta(seconds=30), lm, sid, False))
            pubs.append((fetched + timedelta(seconds=60), lm, sid, False))
    # A->B->A: at step 22 republish snapshot of step 21 (old Last-Modified, inferred revert).
    lm21 = base + 21 * GRID_STEP
    sid21 = next(s for s, lm, _ in snaps if lm == lm21)
    pubs.append((base + 22 * GRID_STEP + timedelta(seconds=40), lm21, sid21, True))
    # Stale republish at step 26 of a file from step 3 (old Last-Modified, fresh fetch).
    lm3 = base + 3 * GRID_STEP
    sid3 = next(s for s, lm, _ in snaps if lm == lm3)
    pubs.append((base + 26 * GRID_STEP + timedelta(seconds=50), lm3, sid3, False))
    db = tmp_path / "awkward.sqlite"
    _build_db(db, snaps, pubs)
    return db, base + 31 * GRID_STEP


def test_q3_series_equals_detector_on_publication_in_force(tmp_path: Path) -> None:
    db, until = _awkward_db(tmp_path)
    offset = timedelta(seconds=90)
    config = QualityConfig(
        q1_window_min=60, q2_activity_hours=(8, 22), q4_max_score=5.0,
        q4_min_history_days=3, q6_stuck_min=180.0,
    )
    with CausalReader(db) as reader:
        observations = reader.observations(_SECTION, until)
        steps = build_series_steps(observations, until=until)
        instants = [s.grid_utc + offset for s in steps]
        series = q3_delay_series(observations, instants)
        expected = []
        for i, t in enumerate(instants):
            q = compute_quality(
                steps[: i + 1], t, config, published=reader.latest(_SECTION, t)
            )
            expected.append(q.q3)
    assert series == expected
    # Not vacuous: holes are NOT q3 = 1 (the removed copy gave 1 on every empty step) ...
    holes = [i for i, s in enumerate(steps) if s.is_empty]
    assert holes and all(series[i] < 1.0 for i in holes[:3])
    # ... and the stale republish makes q3 jump to the old file's age.
    assert max(series) == 1.0


def test_q3_series_before_any_publication_is_one(tmp_path: Path) -> None:
    db, until = _awkward_db(tmp_path)
    with CausalReader(db) as reader:
        observations = reader.observations(_SECTION, until)
    first = observations[0].fetched_utc
    assert q3_delay_series(observations, [first - timedelta(seconds=1)]) == [1.0]
    assert q3_delay_series([], [first]) == [1.0]


def test_q3_series_requires_reader_order() -> None:
    """Observations must come in the reader's publication order (by fetched_utc)."""
    t = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="fetched_utc"):
        q3_delay_series([_obs(t + GRID_STEP), _obs(t)], [t + 2 * GRID_STEP])


def _obs(lm: datetime):  # type: ignore[no-untyped-def]
    from carpark.data.reader import Observation

    return Observation(
        section_guid=_SECTION, last_modified=lm, fetched_utc=lm + timedelta(seconds=2),
        snapshot_id=1, total=100, free=10, state=0, n_items=0, n_items_free=0, n_items_occ=0,
        n_items_other=0, inferred=False,
    )
