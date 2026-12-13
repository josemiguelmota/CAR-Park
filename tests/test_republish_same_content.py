"""D-034: a republication with a new ``Last-Modified`` and the same content is a new observation.

The source sometimes republishes, at night, a file identical to the previous one (same sha256, so
the same ``snapshot_id``) with a fresh ``Last-Modified``. ``Last-Modified`` is the observation
instant (D-003), so that publication is a new observation: it fills its own grid step, feeds q2
(an unchanged run) and not q1 (it is not an absence), and q3 uses its own ``Last-Modified``.
Repeated downloads of the same file (same ``snapshot_id`` AND same ``Last-Modified``) remain a
single observation, and an A->B->A revert is still a new observation (D-022, D-005).

The synthetic pattern reproduces the real case the reviewer verified on the database: the step of
2026-12-07 03:45 UTC, where snapshot 334 was published at 03:40:06 and again, unchanged, at
03:45:06 (downloaded at 03:46:01).
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

import pytest

from carpark.data import CausalReader, build_series_steps
from carpark.data.grid import GRID_STEP
from carpark.quality.detectors import (
    QualityConfig,
    compute_quality,
    q1_absence_series,
    q2_frozen_series,
    q3_delay_series,
)

_SECTION = "sec-night"
_CONFIG = QualityConfig(
    q1_window_min=60, q2_activity_hours=(0, 24), q4_max_score=5.0,
    q4_min_history_days=3, q6_stuck_min=180.0,
)


def _rfc(dt: datetime) -> str:
    return format_datetime(dt.astimezone(UTC), usegmt=True)


def _build_db(
    path: Path,
    snapshots: list[tuple[int, datetime, int]],
    publications: list[tuple[datetime, datetime, int, bool]],
) -> None:
    """Minimal database: snapshots ``(id, lm, free)``, publications ``(fetched, lm, id, inf)``."""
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
        """
    )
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


# Night of 2026-12-07 (UTC). Steps 03:00 .. 03:35 carry distinct snapshots; snapshot A is published
# at 03:40:06 and republished unchanged with a new Last-Modified at 03:45:06; B follows at 03:50:06;
# A comes back (A->B->A) at 03:55:06. Each file is downloaded on the minute after it appears and
# then re-downloaded by the 60 s poll with the same Last-Modified.
_NIGHT = datetime(2026, 12, 7, 3, 0, 6, tzinfo=UTC)
_A_LM = _NIGHT + 8 * GRID_STEP  # 03:40:06
_A2_LM = _NIGHT + 9 * GRID_STEP  # 03:45:06 (same content, new Last-Modified)
_B_LM = _NIGHT + 10 * GRID_STEP  # 03:50:06
_A3_LM = _NIGHT + 11 * GRID_STEP  # 03:55:06 (A->B->A)
_SID_A, _SID_B = 100, 101


def _night_db(tmp_path: Path) -> Path:
    snaps: list[tuple[int, datetime, int]] = []
    pubs: list[tuple[datetime, datetime, int, bool]] = []
    for i in range(8):  # 03:00 .. 03:35, alternating content
        lm = _NIGHT + i * GRID_STEP
        snaps.append((i + 1, lm, 39 + (i % 2)))
        pubs.append((lm + timedelta(seconds=55), lm, i + 1, False))
    snaps.append((_SID_A, _A_LM, 41))
    snaps.append((_SID_B, _B_LM, 42))
    for lm, sid, inferred in (
        (_A_LM, _SID_A, False),
        (_A2_LM, _SID_A, False),
        (_B_LM, _SID_B, False),
        (_A3_LM, _SID_A, True),
    ):
        for poll in range(3):  # first download + two re-downloads of the same file
            pubs.append((lm + timedelta(seconds=55 + 60 * poll), lm, sid, inferred))
    db = tmp_path / "night.sqlite"
    _build_db(db, snaps, pubs)
    return db


def test_republish_with_new_last_modified_is_a_new_observation(tmp_path: Path) -> None:
    db = _night_db(tmp_path)
    t = _NIGHT + 12 * GRID_STEP  # 04:00:06, everything downloaded
    with CausalReader(db) as reader:
        obs = reader.observations(_SECTION, t)
    tail = [(o.snapshot_id, o.last_modified) for o in obs[8:]]
    # One observation per Last-Modified; the six re-downloads collapse.
    assert tail == [
        (_SID_A, _A_LM), (_SID_A, _A2_LM), (_SID_B, _B_LM), (_SID_A, _A3_LM),
    ]
    # Each surviving observation is its first download.
    assert [o.fetched_utc for o in obs[8:]] == [
        lm + timedelta(seconds=55) for lm in (_A_LM, _A2_LM, _B_LM, _A3_LM)
    ]


def test_night_republish_fills_its_step_and_q3_uses_its_last_modified(tmp_path: Path) -> None:
    """The real 03:45 pattern: the step is filled, q3 ~ 1.4 min (not 6.4), q1 0, q2 accumulates."""
    db = _night_db(tmp_path)
    emission = datetime(2026, 12, 7, 3, 46, 30, tzinfo=UTC)  # 03:45 step + 90 s (D-030)
    with CausalReader(db) as reader:
        latest = reader.latest(_SECTION, emission)
        assert latest is not None
        assert latest.snapshot_id == _SID_A
        assert latest.last_modified == _A2_LM  # 03:45:06, not 03:40:06
        obs = reader.observations(_SECTION, emission)
        steps = build_series_steps(obs, until=emission)
        quality = compute_quality(steps, emission, _CONFIG, published=latest)

    step_0345 = steps[-1]
    assert step_0345.grid_utc == datetime(2026, 12, 7, 3, 45, tzinfo=UTC)
    assert not step_0345.is_empty
    assert step_0345.last_modified == _A2_LM
    assert step_0345.free == 41

    assert quality.q3 == pytest.approx(84.0 / 60.0 / 60.0)  # 1.4 min over 60 min
    assert not any(s.is_empty for s in steps)
    assert quality.q1 == 0.0
    assert q1_absence_series(steps, window_min=60)[-1] == 0.0
    # q2: the unchanged run 03:40 -> 03:45 counts (two active steps of 5 min).
    assert quality.q2 == pytest.approx(10.0 / 360.0)
    assert q2_frozen_series(steps, activity_hours=(0, 24))[-1] == pytest.approx(10.0 / 360.0)


def test_redownloads_of_the_same_file_stay_one_observation(tmp_path: Path) -> None:
    """Same snapshot AND same Last-Modified: one observation (the poll every 60 s)."""
    db = _night_db(tmp_path)
    t = _A_LM + timedelta(minutes=4)  # 03:44:06: the three downloads of A are visible
    with CausalReader(db) as reader:
        obs = reader.observations(_SECTION, t)
        latest = reader.latest(_SECTION, t)
    assert [o.last_modified for o in obs].count(_A_LM) == 1
    assert latest is not None and latest.fetched_utc == _A_LM + timedelta(seconds=55)


def test_revert_is_still_a_new_observation(tmp_path: Path) -> None:
    """A->B->A: the second A is a new observation in its own step (D-022)."""
    db = _night_db(tmp_path)
    t = _A3_LM + timedelta(minutes=2)
    with CausalReader(db) as reader:
        latest = reader.latest(_SECTION, t)
        steps = build_series_steps(reader.observations(_SECTION, t), until=t)
    assert latest is not None
    assert (latest.snapshot_id, latest.last_modified, latest.inferred) == (_SID_A, _A3_LM, True)
    assert steps[-1].snapshot_id == _SID_A and steps[-1].free == 41


def test_q3_series_matches_latest_after_future_last_modified_and_revert(tmp_path: Path) -> None:
    """Reviewer case m-3: A, then B with Last-Modified after its download, then A' (same snapshot,
    new Last-Modified). At t = 09:07, B is invisible; ``latest`` must give A' (q3 = 2 min), the
    same value ``q3_delay_series`` gives from the observations at a later cut.
    """
    base = datetime(2026, 12, 10, 9, 0, 6, tzinfo=UTC)
    a_lm, b_lm, a2_lm = base, datetime(2026, 12, 10, 9, 9, tzinfo=UTC), base + GRID_STEP
    snaps = [(1, a_lm, 10), (2, b_lm, 12)]
    pubs = [
        (base + timedelta(seconds=55), a_lm, 1, False),
        (datetime(2026, 12, 10, 9, 5, 10, tzinfo=UTC), b_lm, 2, False),  # LM > fetched
        (datetime(2026, 12, 10, 9, 6, tzinfo=UTC), a2_lm, 1, True),
    ]
    db = tmp_path / "patho.sqlite"
    _build_db(db, snaps, pubs)
    t = datetime(2026, 12, 10, 9, 7, tzinfo=UTC)
    cut = datetime(2026, 12, 10, 9, 15, tzinfo=UTC)
    with CausalReader(db) as reader:
        latest = reader.latest(_SECTION, t)
        at_cut = reader.observations(_SECTION, cut)
        steps = build_series_steps(reader.observations(_SECTION, t), until=t)
        direct = compute_quality(steps, t, _CONFIG, published=latest).q3
    assert latest is not None and latest.last_modified == a2_lm
    series = q3_delay_series(at_cut, [t])
    assert series == [direct]
    assert direct == pytest.approx((t - a2_lm).total_seconds() / 3600.0)
