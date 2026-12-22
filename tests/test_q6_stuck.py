"""Tests of the per-series, per-band, per-state stuck-slot rule of q6 (protocol-v1 §2, row "q6").

Registered rule (protocol-v1.es.md §2): streets and PMR only; a streak is the interval between two
consecutive events of the same sensor, with the state reconstructed per published snapshot (D-022)
on the view at the emission instant; the first streak of each sensor and the streaks still open at
the development cut are excluded; the band of a streak is that of its start instant (Madrid hour)
in the series' ``quiet_8h`` window; threshold(series, band, state) = p99 (linear interpolation) +
30 min, with the pooled p99 of the series type in that band and state when the cell has fewer than
20 streaks.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

import pytest

from carpark.data.reader import CausalReader, Observation
from carpark.protocol.criterio_plaza_atascada import p99
from carpark.protocol.q6_stuck import (
    ACTIVE,
    FREE,
    OCCUPIED,
    QUIET,
    Streak,
    band_of,
    compute_group,
    eligible,
    load_inputs,
    reconstruct_streaks,
    stuck_share,
    thresholds,
)

# 2026-12-07 is a Monday; 09:00 UTC = 10:00 Madrid (CET, UTC+1).
_T0 = datetime(2026, 12, 7, 9, 0, 6, tzinfo=UTC)
_WIN = (8, 22)  # active band [08, 22) Madrid


def _obs(i: int, lm: datetime, *, fetched: datetime | None = None, guid: str = "S") -> Observation:
    return Observation(
        section_guid=guid,
        last_modified=lm,
        fetched_utc=fetched if fetched is not None else lm + timedelta(seconds=20),
        snapshot_id=i,
        total=10,
        free=5,
        state=0,
        n_items=1,
        n_items_free=0,
        n_items_occ=0,
        n_items_other=0,
        inferred=False,
    )


def _timeline(n: int, step_min: int = 5, start: datetime = _T0) -> list[Observation]:
    return [_obs(i + 1, start + timedelta(minutes=step_min * i)) for i in range(n)]


# --------------------------------------------------------------------------------------
# Streak reconstruction
# --------------------------------------------------------------------------------------
def test_streaks_between_consecutive_events_first_and_open_flagged() -> None:
    obs = _timeline(10)
    # sensor x: free at snap 1, occupied at snap 3, free at snap 7 (still free at the cut)
    events = {"x": [(1, FREE), (3, OCCUPIED), (7, FREE)]}
    streaks = reconstruct_streaks(obs, events, ["x"])
    assert [(s.state, s.is_first, s.end_utc is None) for s in streaks] == [
        (FREE, True, False),
        (OCCUPIED, False, False),
        (FREE, False, True),
    ]
    occ = streaks[1]
    assert occ.start_utc == obs[2].last_modified
    assert occ.end_utc == obs[6].last_modified
    assert occ.duration_min == pytest.approx(20.0)
    # only the middle streak is eligible (first and open excluded)
    assert eligible(streaks) == [occ]


def test_state_is_reconstructed_per_published_snapshot_aba() -> None:
    # Published timeline: snap 1 (A), snap 2 (B), snap 1 again (A, revert), snap 3.
    lm = [_T0 + timedelta(minutes=5 * i) for i in range(4)]
    obs = [_obs(1, lm[0]), _obs(2, lm[1]), _obs(1, lm[2]), _obs(3, lm[3])]
    events = {"x": [(1, FREE), (2, OCCUPIED), (3, OCCUPIED)]}
    streaks = reconstruct_streaks(obs, events, ["x"])
    # A (free) -> B (occupied) -> A (free again, revert) -> snap 3 (occupied)
    assert [s.state for s in streaks] == [FREE, OCCUPIED, FREE, OCCUPIED]
    assert streaks[1].start_utc == lm[1] and streaks[1].end_utc == lm[2]
    assert streaks[2].start_utc == lm[2] and streaks[2].end_utc == lm[3]


def test_republication_without_state_change_is_not_an_event() -> None:
    obs = _timeline(6)
    events = {"x": [(1, FREE), (2, OCCUPIED), (5, FREE)]}  # snaps 3, 4 change nothing for x
    streaks = reconstruct_streaks(obs, events, ["x"])
    assert len(streaks) == 3
    assert streaks[1].duration_min == pytest.approx(15.0)


def test_sensor_appearing_later_has_its_own_first_streak_excluded() -> None:
    obs = _timeline(8)
    events = {"y": [(4, OCCUPIED), (5, FREE), (8, OCCUPIED)]}
    streaks = reconstruct_streaks(obs, events, ["y"])
    assert streaks[0].is_first and streaks[0].start_utc == obs[3].last_modified
    assert [s.state for s in eligible(streaks)] == [FREE]


def test_state_two_terminates_neighbouring_streaks_and_is_kept_as_its_own_state() -> None:
    obs = _timeline(8)
    events = {"x": [(1, OCCUPIED), (2, FREE), (4, 2), (5, FREE), (7, OCCUPIED)]}
    streaks = reconstruct_streaks(obs, events, ["x"])
    assert [s.state for s in streaks] == [OCCUPIED, FREE, 2, FREE, OCCUPIED]
    # the free streak before state 2 ends when the sensor goes to state 2
    assert streaks[1].duration_min == pytest.approx(10.0)


# --------------------------------------------------------------------------------------
# Band by start instant (Madrid hour), window possibly crossing midnight
# --------------------------------------------------------------------------------------
def test_band_of_uses_madrid_hour_of_start() -> None:
    # 06:59 UTC = 07:59 Madrid -> quiet; 07:00 UTC = 08:00 Madrid -> active
    assert band_of(datetime(2026, 12, 7, 6, 59, tzinfo=UTC), (8, 22)) == QUIET
    assert band_of(datetime(2026, 12, 7, 7, 0, tzinfo=UTC), (8, 22)) == ACTIVE
    # 21:00 UTC = 22:00 Madrid -> quiet (close exclusive)
    assert band_of(datetime(2026, 12, 7, 21, 0, tzinfo=UTC), (8, 22)) == QUIET
    # close = 24
    assert band_of(datetime(2026, 12, 7, 22, 30, tzinfo=UTC), (8, 24)) == ACTIVE


def test_band_of_window_crossing_midnight() -> None:
    win = (9, 1)  # active [09, 24) U [00, 01)
    assert band_of(datetime(2026, 12, 7, 23, 30, tzinfo=UTC), win) == ACTIVE  # 00:30 Madrid
    assert band_of(datetime(2026, 12, 8, 0, 30, tzinfo=UTC), win) == QUIET  # 01:30 Madrid
    assert band_of(datetime(2026, 12, 8, 7, 59, tzinfo=UTC), win) == QUIET  # 08:59 Madrid
    assert band_of(datetime(2026, 12, 8, 8, 0, tzinfo=UTC), win) == ACTIVE  # 09:00 Madrid


def test_band_is_that_of_the_start_even_if_streak_crosses_into_other_band() -> None:
    # Starts 21:50 Madrid (active), lasts 3 h into the quiet band: counted in the active band.
    start = datetime(2026, 12, 7, 20, 50, tzinfo=UTC)
    s = Streak("S", "x", FREE, start, start + timedelta(hours=3), False)
    out = thresholds({"S": [s]}, {"S": _WIN}, {"S": "street"})
    cell = _cell(out, "S", ACTIVE, FREE)
    assert cell["n_streaks"] == 1
    assert _cell(out, "S", QUIET, FREE)["n_streaks"] == 0


def test_window_must_be_valid() -> None:
    with pytest.raises(ValueError):
        band_of(_T0, (8, 8))


# --------------------------------------------------------------------------------------
# Thresholds: p99 + 30 per series x band x state, fallback < 20 to the type pool
# --------------------------------------------------------------------------------------
def _streaks(guid: str, state: int, durations: list[float], start: datetime = _T0) -> list[Streak]:
    return [
        Streak(guid, f"i{k}", state, start, start + timedelta(minutes=d), False)
        for k, d in enumerate(durations)
    ]


def _cell(out: dict[str, object], guid: str, band: str, state: int) -> dict[str, object]:
    cells = out["cells"]
    assert isinstance(cells, list)
    (row,) = [
        c for c in cells
        if c["section_guid"] == guid and c["band"] == band and c["state"] == state
    ]
    return row  # type: ignore[no-any-return]


def test_threshold_is_own_p99_plus_30_with_20_or_more_streaks() -> None:
    durs = [float(5 * (k + 1)) for k in range(20)]
    out = thresholds(
        {"S": _streaks("S", FREE, durs)}, {"S": _WIN}, {"S": "street"}
    )
    cell = _cell(out, "S", ACTIVE, FREE)
    assert cell["n_streaks"] == 20
    assert cell["fallback"] is False
    assert cell["p99_min"] == pytest.approx(p99(durs))
    assert cell["threshold_min"] == pytest.approx(p99(durs) + 30.0)


def test_states_are_separated() -> None:
    free = [10.0] * 25
    occ = [100.0] * 25
    out = thresholds(
        {"S": _streaks("S", FREE, free) + _streaks("S", OCCUPIED, occ)},
        {"S": _WIN},
        {"S": "street"},
    )
    assert _cell(out, "S", ACTIVE, FREE)["threshold_min"] == pytest.approx(40.0)
    assert _cell(out, "S", ACTIVE, OCCUPIED)["threshold_min"] == pytest.approx(130.0)


def test_fallback_to_type_pool_in_same_band_and_state_below_20() -> None:
    a = [float(k + 1) for k in range(30)]  # series A, street, 30 streaks
    b = [500.0] * 19  # series B, street, 19 streaks -> fallback
    c = [9999.0] * 40  # series C, PMR: never in the street pool
    d = [7777.0] * 40  # series A, quiet band: other band, not in the active pool
    quiet_start = datetime(2026, 12, 7, 2, 0, tzinfo=UTC)  # 03:00 Madrid
    streaks = {
        "A": _streaks("A", FREE, a) + _streaks("A", FREE, d, start=quiet_start),
        "B": _streaks("B", FREE, b) + _streaks("B", OCCUPIED, [1.0] * 30),
        "C": _streaks("C", FREE, c),
    }
    out = thresholds(
        streaks, {"A": _WIN, "B": _WIN, "C": _WIN}, {"A": "street", "B": "street", "C": "pmr"}
    )
    cell = _cell(out, "B", ACTIVE, FREE)
    assert cell["n_streaks"] == 19
    assert cell["fallback"] is True
    assert cell["p99_own_min"] == pytest.approx(500.0)
    pooled = p99(a + b)
    assert cell["p99_min"] == pytest.approx(pooled)
    assert cell["threshold_min"] == pytest.approx(pooled + 30.0)
    assert _cell(out, "A", ACTIVE, FREE)["fallback"] is False
    assert _cell(out, "A", QUIET, FREE)["p99_min"] == pytest.approx(7777.0)
    # pooled table reports n per type x band x state
    pool = [
        p for p in out["pooled_by_type"]  # type: ignore[union-attr]
        if p["type"] == "street" and p["band"] == ACTIVE and p["state"] == FREE
    ]
    assert pool[0]["n_streaks"] == 49


def test_twenty_streaks_is_not_fallback_nineteen_is() -> None:
    out20 = thresholds({"S": _streaks("S", FREE, [1.0] * 20)}, {"S": _WIN}, {"S": "pmr"})
    out19 = thresholds({"S": _streaks("S", FREE, [1.0] * 19)}, {"S": _WIN}, {"S": "pmr"})
    assert _cell(out20, "S", ACTIVE, FREE)["fallback"] is False
    assert _cell(out19, "S", ACTIVE, FREE)["fallback"] is True


def test_thresholds_ignore_first_open_and_state_two_streaks() -> None:
    base = _streaks("S", FREE, [10.0] * 20)
    extra = [
        Streak("S", "f", FREE, _T0, _T0 + timedelta(minutes=9000), True),  # first
        Streak("S", "o", FREE, _T0, None, False),  # open at the cut
        Streak("S", "u", 2, _T0, _T0 + timedelta(minutes=9000), False),  # state 2
    ]
    out = thresholds({"S": base + extra}, {"S": _WIN}, {"S": "street"})
    cell = _cell(out, "S", ACTIVE, FREE)
    assert cell["n_streaks"] == 20
    assert cell["threshold_min"] == pytest.approx(40.0)


def test_only_street_and_pmr_series() -> None:
    with pytest.raises(ValueError):
        thresholds({"U": []}, {"U": _WIN}, {"U": "underground"})


# --------------------------------------------------------------------------------------
# Descriptive share of stuck sensors 08-22 h (not used to tune the rule)
# --------------------------------------------------------------------------------------
def test_stuck_share_counts_sensor_instants_above_threshold_of_state_and_band_of_t() -> None:
    # One sensor: occupied at snap 1, free from snap 2 (09:05 UTC = 10:05 Madrid) to the end.
    obs = _timeline(37)  # 09:00 .. 12:00 UTC, every 5 min
    events = {"x": [(1, OCCUPIED), (2, FREE)]}
    table = {
        ("S", ACTIVE, FREE): 60.0,
        ("S", ACTIVE, OCCUPIED): 1000.0,
        ("S", QUIET, FREE): 1000.0,
        ("S", QUIET, OCCUPIED): 1000.0,
    }
    last_step = obs[-1].last_modified.replace(second=0)
    res = stuck_share(
        {"S": obs}, events, {"S": ["x"]}, table, {"S": _WIN}, {"S": "street"},
        last_step_utc=last_step, offset=timedelta(seconds=90),
    )
    # Emission instants s + 90 s for s = 09:00 .. 12:00 (37 instants, all 08-22 Madrid).
    assert res["denominator_sensor_instants"] == 37
    # free since 09:05:06; stuck when e - start > 60 min: e >= 10:06:30 -> s = 10:05 .. 12:00
    assert res["stuck_sensor_instants"] == 24
    assert res["share"] == pytest.approx(24 / 37)
    # the occupied first streak covers only s = 09:00 (1 pair, not stuck)
    assert res["pairs_in_first_streak"] == 1
    assert res["stuck_pairs_in_first_streak"] == 0
    assert res["share_excluding_first_streak_pairs"] == pytest.approx(24 / 36)


def test_stuck_share_outside_08_22_is_not_counted() -> None:
    start = datetime(2026, 12, 7, 21, 0, 6, tzinfo=UTC)  # 22:00 Madrid
    obs = _timeline(6, start=start)
    events = {"x": [(1, FREE)]}
    table = {(("S", b, s)): 0.0 for b in (ACTIVE, QUIET) for s in (FREE, OCCUPIED)}
    res = stuck_share(
        {"S": obs}, events, {"S": ["x"]}, table, {"S": _WIN}, {"S": "street"},
        last_step_utc=obs[-1].last_modified.replace(second=0), offset=timedelta(seconds=90),
    )
    assert res["denominator_sensor_instants"] == 0


# --------------------------------------------------------------------------------------
# Through the reader: emission view, cut and causality
# --------------------------------------------------------------------------------------
def _rfc(dt: datetime) -> str:
    return format_datetime(dt.astimezone(UTC), usegmt=True)


_SEC = "sec-street"


def _make_db(path: Path, pubs: list[tuple[datetime, datetime, int]],
             events: list[tuple[int, str, int]]) -> None:
    """pubs: (fetched, last_modified, snapshot_id); one snapshot row per id (first lm)."""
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
        CREATE TABLE items (guid TEXT PRIMARY KEY, section_guid TEXT, name TEXT, latitude REAL,
            longitude REAL, slot_type TEXT, device_type TEXT, first_seen_utc TEXT,
            last_seen_utc TEXT);
        CREATE TABLE item_events (snapshot_id INTEGER, item_guid TEXT, status INTEGER);
        CREATE TABLE fetch_log (fetched_utc TEXT, ok INTEGER, changed INTEGER, message TEXT,
            http_status INTEGER, latency_ms REAL, etag TEXT, last_modified TEXT, bytes INTEGER,
            listing_status INTEGER, listing_latency_ms REAL);
        CREATE TABLE sections (guid TEXT PRIMARY KEY, name TEXT, type TEXT, placement_type TEXT,
            monitoring_type TEXT);
        """
    )
    con.execute(
        "INSERT INTO sections (guid, name, placement_type, monitoring_type) "
        "VALUES (?, 'Street', 'on_street', 'parkingsetas')",
        (_SEC,),
    )
    con.execute("INSERT INTO items (guid, section_guid) VALUES ('x', ?)", (_SEC,))
    seen: set[int] = set()
    for fetched, lm, sid in pubs:
        if sid not in seen:
            seen.add(sid)
            con.execute(
                "INSERT INTO snapshots (id, fetched_utc, last_modified, sha256) "
                "VALUES (?, ?, ?, ?)",
                (sid, fetched.isoformat(), _rfc(lm), f"sha{sid}"),
            )
            con.execute(
                "INSERT INTO section_obs VALUES (?, ?, 10, 5, 0, 1, 0, 0, 0)", (sid, _SEC)
            )
        con.execute(
            "INSERT INTO publications VALUES (?, ?, ?, ?, 1, 0)",
            (fetched.isoformat(), _rfc(lm), sid, f"sha{sid}"),
        )
        con.execute(
            "INSERT INTO fetch_log (fetched_utc, ok, http_status, last_modified) "
            "VALUES (?, 1, 200, ?)",
            (fetched.isoformat(), _rfc(lm)),
        )
    con.executemany("INSERT INTO item_events VALUES (?, ?, ?)", events)
    con.commit()
    con.close()


def _pubs(n: int) -> list[tuple[datetime, datetime, int]]:
    return [
        (_T0 + timedelta(minutes=5 * i, seconds=20), _T0 + timedelta(minutes=5 * i), i + 1)
        for i in range(n)
    ]


def _run(db: Path, cut: datetime) -> dict[str, object]:
    with CausalReader(db) as reader:
        inputs = load_inputs(
            reader, until=cut, guids=[_SEC], offset=timedelta(seconds=90)
        )
    return compute_group(
        inputs, windows={_SEC: _WIN}, types={_SEC: "street"},
        last_step_utc=datetime(2026, 12, 7, 9, 45, tzinfo=UTC), offset=timedelta(seconds=90),
    )


def test_emission_view_late_observation_does_not_mark_the_event(tmp_path: Path) -> None:
    pubs = _pubs(10)
    # snapshot 4 (the change to occupied) is fetched 3 min late: invisible at its emission,
    # so the change is first seen with snapshot 5.
    _, lm, sid = pubs[3]
    pubs[3] = (lm + timedelta(minutes=3), lm, sid)
    db = tmp_path / "db.sqlite"
    _make_db(db, pubs, [(1, "x", FREE), (2, "x", OCCUPIED), (4, "x", FREE), (8, "x", OCCUPIED)])
    with CausalReader(db) as reader:
        inputs = load_inputs(
            reader, until=_T0 + timedelta(hours=1), guids=[_SEC], offset=timedelta(seconds=90)
        )
    streaks = reconstruct_streaks(
        inputs.observations_by_guid[_SEC], inputs.events_by_item, inputs.items_by_guid[_SEC]
    )
    occ = next(s for s in streaks if s.state == OCCUPIED and not s.is_first)
    assert occ.start_utc == pubs[1][1]
    assert occ.end_utc == pubs[4][1]  # snapshot 5, not the late snapshot 4


def test_causality_future_rows_do_not_change_the_result(tmp_path: Path) -> None:
    cut = _T0 + timedelta(minutes=47)
    events = [(1, "x", FREE), (2, "x", OCCUPIED), (4, "x", FREE), (8, "x", OCCUPIED)]
    db1 = tmp_path / "a.sqlite"
    _make_db(db1, _pubs(10), events)
    base = json.dumps(_run(db1, cut), sort_keys=True, default=str)

    # Future publications (last_modified after the cut) with new events ...
    pubs = _pubs(14)
    # ... and a publication with last_modified <= cut but fetched after the cut.
    late_lm = _T0 + timedelta(minutes=46)
    pubs.append((cut + timedelta(minutes=5), late_lm, 99))
    db2 = tmp_path / "b.sqlite"
    _make_db(db2, pubs, [*events, (11, "x", FREE), (12, "x", OCCUPIED), (99, "x", 2)])
    assert json.dumps(_run(db2, cut), sort_keys=True, default=str) == base
