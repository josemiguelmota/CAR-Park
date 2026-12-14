"""Randomised causal-fidelity fuzz for the reader, the grid and the detectors (spec rule 2, D-022).

This test is a cross-check of the causal gate: at any instant ``t``, the state surfaced by
:class:`carpark.data.CausalReader`, :func:`carpark.data.build_series_steps` and the q1-q6
detectors must match an independent Python oracle that is built straight from the sampled
events -- no SQL, no reader. For 32 seeds (0..31) we build a tiny in-memory SQLite database
from a randomised stream of events (new publications, pure re-serves of the same file,
republications of the same content with a new ``Last-Modified`` (D-034), publications whose
``Last-Modified`` is later than their download, A->B->A reverts with the inferred flag of D-005,
failed fetches, late fetches whose ``fetched_utc > t`` hides them at ``t``, holes, and variable
capacity K) and, for 3 query
instants per seed, assert that the reader/grid/detectors agree with the oracle (spec §
"Pruebas", rule 2, D-003, D-005, D-022, spec § "Vector de calidad q").

All scenarios are generated well before the embargo window (2027-02-16 Europe/Madrid, rule 3)
so the embargo gate is never crossed.
"""

from __future__ import annotations

import math
import random
import sqlite3
import statistics
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from itertools import pairwise
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from carpark.data import (
    CausalReader,
    ItemEventRecord,
    Observation,
    build_series_steps,
    floor_to_step,
)
from carpark.data.grid import GRID_STEP
from carpark.quality.detectors import (
    QualityConfig,
    compute_quality,
    q3_delay_series,
    q6_stuck,
)

_SECTION = "sec-fuzz"
_SEEDS = tuple(range(32))
_N_BINS = 30  # 30 x 5 min = 2.5 h of synthetic history per seed
_N_SENSORS = 4
_MADRID = ZoneInfo("Europe/Madrid")

_CONFIG = QualityConfig(
    q1_window_min=60,
    q2_activity_hours=(0, 24),  # always "active" so q2 is reachable in short scenarios
    q4_max_score=10.0,
    q4_min_history_days=3,
    q6_stuck_min=30.0,  # tight so a sensor can plausibly go stuck in a 2.5 h window
)
assert not _CONFIG.provisional_params  # fixed config: no provisional gate interference
# m-5 (D-036 review): a window that crosses midnight, with a boundary inside the scenario
# (01:00-03:30 local): active 22-02 local, so 01:00-02:00 is active and 02:00-03:30 is not.
_CONFIG_CROSSING = replace(_CONFIG, q2_activity_hours=(22, 2))
assert not _CONFIG_CROSSING.provisional_params

# Base date: well before the embargo window, inside the development range (spec rule 3).
_BASE = datetime(2026, 12, 7, 0, 0, 6, tzinfo=UTC)
# Every publication of a scenario is downloaded by then (late fetches arrive 25 min after the bin).
_SCENARIO_END = _BASE + _N_BINS * GRID_STEP + timedelta(hours=1)


# --------------------------------------------------------------------------------------
# Sampled event model (Python only; no SQL yet)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Snapshot:
    """One distinct content snapshot with its per-sensor state (oracle view)."""

    snapshot_id: int
    last_modified: datetime
    total: int  # published K
    free: int  # published F
    n_items: int
    n_items_free: int
    n_items_occ: int
    n_items_other: int
    sensor_status: tuple[tuple[str, int], ...]  # per-sensor status at this snapshot


@dataclass(frozen=True)
class Publication:
    """One correct download (row in ``publications``), referencing an existing snapshot."""

    fetched_utc: datetime
    last_modified: datetime  # the snapshot's Last-Modified
    snapshot_id: int
    inferred: bool


@dataclass(frozen=True)
class FetchFailure:
    """One failed capture attempt (row in ``fetch_log`` only; no publication row)."""

    fetched_utc: datetime


@dataclass(frozen=True)
class Scenario:
    """A whole randomised scenario (ready to render to SQLite and to query the oracle)."""

    snapshots: list[Snapshot] = field(default_factory=list)
    publications: list[Publication] = field(default_factory=list)
    item_events: list[tuple[int, str, int, datetime]] = field(default_factory=list)
    fetch_failures: list[FetchFailure] = field(default_factory=list)


def _sensor_counts(status_by_sensor: dict[str, int]) -> tuple[int, int, int, int]:
    """(n_items, n_items_free, n_items_occ, n_items_other) from a sensor-status map."""
    n = len(status_by_sensor)
    free = sum(1 for s in status_by_sensor.values() if s == 0)
    occ = sum(1 for s in status_by_sensor.values() if s == 1)
    other = n - free - occ
    return n, free, occ, other


def _make_snapshot(
    rng: random.Random,
    snapshot_id: int,
    last_modified: datetime,
    prev_status: dict[str, int],
    *,
    aggregate_offset: int,
    k_extra: int,
) -> tuple[Snapshot, dict[str, int]]:
    """Build a new snapshot by flipping a few sensors (and possibly K)."""
    new_status = dict(prev_status)
    # Flip a random handful of sensors to a new status in {0,1,2}.
    n_flips = rng.randint(1, max(1, _N_SENSORS // 2))
    for sensor in rng.sample(sorted(new_status), n_flips):
        new_status[sensor] = rng.choice((0, 1, 2))
    n, free, occ, other = _sensor_counts(new_status)
    snap = Snapshot(
        snapshot_id=snapshot_id,
        last_modified=last_modified,
        total=n + k_extra,  # K can exceed n_items (phantom aggregate-only slots)
        free=max(0, min(n + k_extra, free + aggregate_offset)),
        n_items=n,
        n_items_free=free,
        n_items_occ=occ,
        n_items_other=other,
        sensor_status=tuple(sorted(new_status.items())),
    )
    return snap, new_status


def _generate_scenario(seed: int) -> Scenario:
    """Generate one scenario's events (deterministic for ``seed``)."""
    rng = random.Random(seed)
    scenario = Scenario()
    # Initial sensor state: all free in snapshot 1 at bin 0.
    status: dict[str, int] = {f"s{i}": 0 for i in range(1, _N_SENSORS + 1)}
    k_extra = 0  # phantom slots (variable capacity: +0 or +2)
    aggregate_offset = 0  # steady Porvera-like gap (q5 content)
    if seed % 5 == 0:
        aggregate_offset = rng.choice((-1, 1))  # one scenario family keeps a steady q5 gap
    # Snapshot 1 at bin 0.
    snap1 = Snapshot(
        snapshot_id=1,
        last_modified=_BASE,
        total=_N_SENSORS + k_extra,
        free=_N_SENSORS + aggregate_offset,
        n_items=_N_SENSORS,
        n_items_free=_N_SENSORS,
        n_items_occ=0,
        n_items_other=0,
        sensor_status=tuple(sorted(status.items())),
    )
    scenario.snapshots.append(snap1)
    scenario.publications.append(
        Publication(_BASE + timedelta(seconds=6), _BASE, 1, inferred=False)
    )
    for guid, st in snap1.sensor_status:
        scenario.item_events.append((1, guid, st, _BASE))

    actions = (
        "publish_new",
        "publish_new",
        "publish_new",
        "repeat",
        "republish_same",
        "future_lm",
        "revert",
        "fetch_failure",
        "late_fetch",
        "hole",
    )
    next_snapshot_id = 2
    for bin_ix in range(1, _N_BINS):
        bin_start = _BASE + bin_ix * GRID_STEP
        action = rng.choice(actions)
        # Variable K: flip the capacity once around the middle of the scenario (for some seeds).
        if seed % 3 == 1 and bin_ix == _N_BINS // 2:
            k_extra = 2 if k_extra == 0 else 0
        if action == "publish_new":
            snap, status = _make_snapshot(
                rng, next_snapshot_id, bin_start, status,
                aggregate_offset=aggregate_offset, k_extra=k_extra,
            )
            next_snapshot_id += 1
            scenario.snapshots.append(snap)
            scenario.publications.append(
                Publication(bin_start + timedelta(seconds=6), snap.last_modified,
                            snap.snapshot_id, inferred=False)
            )
            # Emit one item_event per sensor that changed vs the previous snapshot.
            prev = dict(scenario.snapshots[-2].sensor_status)
            for guid, st in snap.sensor_status:
                if prev.get(guid) != st:
                    scenario.item_events.append((snap.snapshot_id, guid, st, snap.last_modified))
        elif action == "repeat":
            # Same snapshot_id as the latest publication; new fetched_utc; same last_modified.
            last_pub = scenario.publications[-1]
            scenario.publications.append(
                Publication(bin_start + timedelta(seconds=6), last_pub.last_modified,
                            last_pub.snapshot_id, inferred=False)
            )
        elif action == "republish_same":
            # D-034: the source republishes the SAME content (same snapshot_id) with a NEW
            # Last-Modified, as it does at night. It is a new observation (no new item_events: the
            # sensor state does not change).
            last_pub = scenario.publications[-1]
            scenario.publications.append(
                Publication(bin_start + timedelta(seconds=6), bin_start,
                            last_pub.snapshot_id, inferred=False)
            )
        elif action == "future_lm":
            # A new snapshot whose Last-Modified (bin_start + 7 min) is later than its download
            # (bin_start + 6 s): invisible until t >= Last-Modified (reviewer case m-3 when it is
            # followed by a revert or a same-content republication).
            snap, status = _make_snapshot(
                rng, next_snapshot_id, bin_start + timedelta(minutes=7), status,
                aggregate_offset=aggregate_offset, k_extra=k_extra,
            )
            next_snapshot_id += 1
            scenario.snapshots.append(snap)
            scenario.publications.append(
                Publication(bin_start + timedelta(seconds=6), snap.last_modified,
                            snap.snapshot_id, inferred=False)
            )
            prev = dict(scenario.snapshots[-2].sensor_status)
            for guid, st in snap.sensor_status:
                if prev.get(guid) != st:
                    scenario.item_events.append((snap.snapshot_id, guid, st, snap.last_modified))
        elif action == "revert":
            # A->B->A: pick a prior snapshot_id (not the latest) and point a new publication at it.
            # The HTTP source stamps a fresh ``Last-Modified`` on every response, so the revert's
            # publication row carries a NEW last_modified (coherent with its fetched_utc), even
            # though it references the earlier snapshot's content. The snapshot_id is reused and
            # the row is marked inferred (D-005). With this rule, reader.latest and the grid's
            # last filled step coincide in a normal revert.
            prior_ids = [p.snapshot_id for p in scenario.publications]
            latest = prior_ids[-1]
            candidates = [sid for sid in prior_ids if sid != latest]
            if not candidates:
                continue
            target = rng.choice(candidates)
            target_snap = next(s for s in scenario.snapshots if s.snapshot_id == target)
            scenario.publications.append(
                Publication(bin_start + timedelta(seconds=6), bin_start, target, inferred=True)
            )
            # Reverting re-establishes the sensor state of the target snapshot in the oracle.
            status = dict(target_snap.sensor_status)
        elif action == "fetch_failure":
            scenario.fetch_failures.append(FetchFailure(bin_start + timedelta(seconds=6)))
        elif action == "late_fetch":
            # Publish into this bin but with a fetched_utc 25 min later, so queries in-between
            # must not see it (D-022 availability gate).
            snap, status = _make_snapshot(
                rng, next_snapshot_id, bin_start, status,
                aggregate_offset=aggregate_offset, k_extra=k_extra,
            )
            next_snapshot_id += 1
            scenario.snapshots.append(snap)
            scenario.publications.append(
                Publication(bin_start + timedelta(minutes=25), snap.last_modified,
                            snap.snapshot_id, inferred=False)
            )
            prev = dict(scenario.snapshots[-2].sensor_status)
            for guid, st in snap.sensor_status:
                if prev.get(guid) != st:
                    scenario.item_events.append((snap.snapshot_id, guid, st, snap.last_modified))
        else:  # hole
            pass
    return scenario


# --------------------------------------------------------------------------------------
# Render the scenario to SQLite (uses the real reader against this file)
# --------------------------------------------------------------------------------------
def _rfc1123(dt: datetime) -> str:
    return format_datetime(dt.astimezone(UTC), usegmt=True)


def _render(scenario: Scenario, path: Path) -> None:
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
        CREATE TABLE sections (guid TEXT PRIMARY KEY, parking_guid TEXT, name TEXT,
            latitude REAL, longitude REAL, monitoring_type TEXT, placement_type TEXT,
            type TEXT, first_seen_utc TEXT, last_seen_utc TEXT);
        """
    )
    con.execute(
        "INSERT INTO sections (guid, name, type) VALUES (?, 'Fuzz Street', 'parking')",
        (_SECTION,),
    )
    for i in range(1, _N_SENSORS + 1):
        con.execute(
            "INSERT INTO items (guid, section_guid, name) VALUES (?, ?, ?)",
            (f"s{i}", _SECTION, f"Slot {i}"),
        )
    for snap in scenario.snapshots:
        con.execute(
            "INSERT INTO snapshots (id, last_modified, sha256) VALUES (?, ?, ?)",
            (snap.snapshot_id, _rfc1123(snap.last_modified), f"sha-{snap.snapshot_id}"),
        )
        con.execute(
            "INSERT INTO section_obs (snapshot_id, section_guid, total, free, state, n_items, "
            "n_items_free, n_items_occ, n_items_other) VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?)",
            (snap.snapshot_id, _SECTION, snap.total, snap.free, snap.n_items,
             snap.n_items_free, snap.n_items_occ, snap.n_items_other),
        )
    # Guard the publications primary key (fetched_utc TEXT PRIMARY KEY).
    seen_fetched: set[str] = set()
    for pub in scenario.publications:
        key = pub.fetched_utc.astimezone(UTC).isoformat()
        assert key not in seen_fetched, "scenario generated a duplicate publications.fetched_utc"
        seen_fetched.add(key)
        con.execute(
            "INSERT INTO publications (fetched_utc, last_modified, snapshot_id, sha256, is_new, "
            "inferred) VALUES (?, ?, ?, ?, ?, ?)",
            (key, _rfc1123(pub.last_modified), pub.snapshot_id,
             f"sha-{pub.snapshot_id}",
             0 if pub.inferred else 1, 1 if pub.inferred else 0),
        )
    for snap_id, guid, status, _lm in scenario.item_events:
        con.execute(
            "INSERT INTO item_events (snapshot_id, item_guid, status) VALUES (?, ?, ?)",
            (snap_id, guid, status),
        )
    for fail in scenario.fetch_failures:
        con.execute(
            "INSERT INTO fetch_log (fetched_utc, ok, http_status, message) VALUES (?, 0, 500, ?)",
            (fail.fetched_utc.astimezone(UTC).isoformat(), "fuzz failure"),
        )
    con.commit()
    con.close()


# --------------------------------------------------------------------------------------
# Oracle (no SQL, no reader): causal state at t straight from the sampled events
# --------------------------------------------------------------------------------------
def _snapshot_availability(scenario: Scenario) -> dict[int, datetime]:
    """Earliest ``fetched_utc`` per snapshot_id (D-022 availability)."""
    out: dict[int, datetime] = {}
    for pub in scenario.publications:
        prev = out.get(pub.snapshot_id)
        if prev is None or pub.fetched_utc < prev:
            out[pub.snapshot_id] = pub.fetched_utc
    return out


def _snapshot_by_id(scenario: Scenario) -> dict[int, Snapshot]:
    return {s.snapshot_id: s for s in scenario.snapshots}


def _causal_publications(scenario: Scenario, t: datetime) -> list[Publication]:
    """Publications admissible at t: ``last_modified <= t`` AND ``fetched_utc <= t`` (D-022)."""
    out = [p for p in scenario.publications if p.last_modified <= t and p.fetched_utc <= t]
    out.sort(key=lambda p: (p.fetched_utc, p.last_modified))
    return out


def _observations_ref(scenario: Scenario, t: datetime) -> list[Observation]:
    """Oracle observations at t (D-005/D-022/D-034).

    Consecutive publications collapse only when they are the same FILE: same ``snapshot_id`` AND
    same ``last_modified``. The same content with a new ``last_modified`` is a new observation.
    """
    by_id = _snapshot_by_id(scenario)
    result: list[Observation] = []
    prev_key: tuple[int, datetime] | None = None
    for pub in _causal_publications(scenario, t):
        key = (pub.snapshot_id, pub.last_modified)
        if key == prev_key:
            continue
        prev_key = key
        snap = by_id[pub.snapshot_id]
        result.append(
            Observation(
                section_guid=_SECTION,
                last_modified=pub.last_modified,
                fetched_utc=pub.fetched_utc,
                snapshot_id=snap.snapshot_id,
                total=snap.total,
                free=snap.free,
                state=0,
                n_items=snap.n_items,
                n_items_free=snap.n_items_free,
                n_items_occ=snap.n_items_occ,
                n_items_other=snap.n_items_other,
                inferred=pub.inferred,
            )
        )
    return result


def _latest_ref(scenario: Scenario, t: datetime) -> Observation | None:
    obs = _observations_ref(scenario, t)
    return obs[-1] if obs else None


def _sensor_state_ref(scenario: Scenario, t: datetime) -> dict[str, int]:
    """Reconstruct per-sensor state at t: last causally admissible change at or before the
    snapshot of the *publication in force* at t (D-022; single contract). q6_stuck uses this
    reconstruction, so the oracle mirrors the detector's rule, not the grid's last filled step."""
    latest = _latest_ref(scenario, t)
    if latest is None:
        return {}
    chosen: dict[str, tuple[int, int]] = {}  # sensor -> (snapshot_id, status)
    for ev in _item_events_ref(scenario, t):
        if ev.snapshot_id > latest.snapshot_id:
            continue
        prev = chosen.get(ev.item_guid)
        if prev is None or ev.snapshot_id > prev[0]:
            chosen[ev.item_guid] = (ev.snapshot_id, ev.status)
    return {g: v[1] for g, v in chosen.items()}


def _item_events_ref(scenario: Scenario, t: datetime) -> list[ItemEventRecord]:
    """Oracle ``item_events`` at t (causal gate on last_modified AND availability, D-022)."""
    avail = _snapshot_availability(scenario)
    by_id = _snapshot_by_id(scenario)
    out: list[tuple[int, str, int, datetime]] = []
    for snap_id, guid, status, _lm in scenario.item_events:
        lm = by_id[snap_id].last_modified
        fetched = avail.get(snap_id)
        if fetched is None or lm > t or fetched > t:
            continue
        out.append((snap_id, guid, status, lm))
    out.sort(key=lambda row: (row[0], row[1]))
    return [
        ItemEventRecord(snapshot_id=sid, item_guid=g, status=st, last_modified=lm)
        for sid, g, st, lm in out
    ]


@dataclass(frozen=True)
class _StepRef:
    grid_utc: datetime
    is_empty: bool
    snapshot_id: int | None
    free: int | None
    total: int | None
    n_items: int | None
    n_items_free: int | None
    n_items_other: int | None


def _grid_ref(scenario: Scenario, t: datetime) -> list[_StepRef]:
    """Oracle grid steps up to floor_to_step(t) (spec §2)."""
    obs = _observations_ref(scenario, t)
    if not obs:
        return []
    bins: dict[datetime, list[Observation]] = {}
    for o in obs:
        key = floor_to_step(o.last_modified)
        bins.setdefault(key, []).append(o)
    start = min(bins)
    end = max(max(bins), floor_to_step(t))
    out: list[_StepRef] = []
    grid = start
    while grid <= end:
        members = bins.get(grid)
        if members:
            chosen = max(members, key=lambda o: (o.fetched_utc, o.last_modified))
            out.append(_StepRef(grid, False, chosen.snapshot_id, chosen.free, chosen.total,
                                chosen.n_items, chosen.n_items_free, chosen.n_items_other))
        else:
            out.append(_StepRef(grid, True, None, None, None, None, None, None))
        grid = grid + GRID_STEP
    return out


# -- q1..q6 oracles (direct translation of the spec formulas) ---------------------------
def _q1_ref(grid: list[_StepRef], window_min: int) -> float:
    if not grid:
        return 0.0
    n = max(1, window_min // int(GRID_STEP.total_seconds() // 60))
    window = grid[-n:]
    return sum(1 for s in window if s.is_empty) / len(window)


def _active_hours_ref(activity: tuple[int, int]) -> set[int]:
    """Active local hours of ``[open, close)`` walking the clock from ``open`` (may cross 24)."""
    start, end = activity
    return {(start + k) % 24 for k in range((end - start) % 24 or 24)}


def _q2_ref(grid: list[_StepRef], activity: tuple[int, int]) -> float:
    if not grid:
        return 0.0
    active_hours = _active_hours_ref(activity)
    current = grid[-1]
    if current.is_empty or current.free is None:
        return 0.0
    local = current.grid_utc.astimezone(_MADRID)
    if local.hour not in active_hours:
        return 0.0
    minutes = 0.0
    for step in reversed(grid):
        if step.is_empty or step.free is None or step.free != current.free:
            break
        local = step.grid_utc.astimezone(_MADRID)
        if local.hour in active_hours:
            minutes += GRID_STEP.total_seconds() / 60.0
    return min(minutes / 360.0, 1.0)


def _q3_ref(scenario: Scenario, t: datetime) -> float:
    """q3 on the publication in force at t (D-022, single contract)."""
    latest = _latest_ref(scenario, t)
    if latest is None:
        return 1.0
    age_min = (t - latest.last_modified).total_seconds() / 60.0
    return min(max(age_min, 0.0) / 60.0, 1.0)


def _out_of_range_ref(step: _StepRef) -> bool:
    """Oracle of GridStep.out_of_range: F outside [0, K], or K <= 0, or no data."""
    k, f = step.total, step.free
    return k is None or f is None or k <= 0 or f < 0 or f > k


def _q4_ref(grid: list[_StepRef], max_score: float, min_history: int) -> float:
    if not grid:
        return 0.0
    current = grid[-1]
    if current.is_empty:
        return 0.0
    # out_of_range: free outside [0, K], or K <= 0
    k = current.total
    f = current.free
    if k is None or f is None or k <= 0 or f < 0 or f > k:
        return 1.0
    # D-031 (4): the current jump needs the CONTIGUOUS previous grid step (exactly one step
    # before), filled and in range; otherwise q4 = 0 (an outage is q1's business, and the recovery
    # after an F<0 artefact does not score twice).
    if len(grid) < 2:
        return 0.0
    prev = grid[-2]
    if (
        prev.is_empty
        or prev.grid_utc != current.grid_utc - GRID_STEP
        or _out_of_range_ref(prev)
    ):
        return 0.0
    y_cur = f / k
    y_prev = prev.free / prev.total  # type: ignore[operator]
    jump = y_cur - y_prev
    # Same time-of-day jumps on previous steps.
    cur_local = current.grid_utc.astimezone(_MADRID)
    history: list[float] = []
    for a, b in pairwise(grid):
        if b.grid_utc >= current.grid_utc:
            break
        if a.is_empty or b.is_empty:
            continue
        if a.total in (None, 0) or b.total in (None, 0):
            continue
        if a.free is None or b.free is None:
            continue
        if not a.total or not b.total:
            continue
        # D-031 (3): an out-of-range step (F<0, F>K or K<=0) is a hole in the jump history, in
        # either role (origin a or target b).
        if _out_of_range_ref(a) or _out_of_range_ref(b):
            continue
        if b.grid_utc - a.grid_utc != GRID_STEP:
            continue  # only contiguous jumps (D-031 4); the oracle grid is contiguous anyway
        local = b.grid_utc.astimezone(_MADRID)
        if (local.hour, local.minute) == (cur_local.hour, cur_local.minute):
            history.append(b.free / b.total - a.free / a.total)  # type: ignore[operator]
    if len(history) < min_history:
        return 0.0
    median = statistics.median(history)
    mad = statistics.median([abs(j - median) for j in history])
    scale = 1.4826 * mad
    deviation = abs(jump - median)
    if scale < 1e-9:
        return 1.0 if deviation > 1e-9 else 0.0
    return min((deviation / scale) / max_score, 1.0)


def _q5_ref(scenario: Scenario, t: datetime) -> float:
    """q5 on the publication in force at t (D-022, single contract)."""
    latest = _latest_ref(scenario, t)
    if latest is None:
        return 0.0
    k = latest.total
    f = latest.free
    sf = latest.n_items_free
    if not latest.n_items or k is None or k <= 0 or f is None or sf is None:
        return 0.0
    return min(abs(f - sf) / k, 1.0)


def _q6_state2_ref(scenario: Scenario, t: datetime) -> float:
    """q6a on the publication in force at t (D-022, single contract)."""
    latest = _latest_ref(scenario, t)
    if latest is None or not latest.n_items or latest.n_items_other is None:
        return 0.0
    return min(latest.n_items_other / latest.n_items, 1.0)


def _q6_stuck_ref(scenario: Scenario, t: datetime, stuck_min: float) -> float:
    """Fraction of free sensors stuck >= ``stuck_min``, using the publication in force at t as
    the "published" snapshot (D-022, single contract)."""
    latest = _latest_ref(scenario, t)
    if latest is None:
        return 0.0
    published_snapshot_id = latest.snapshot_id
    latest_event: dict[str, tuple[int, int, datetime]] = {}
    for ev in _item_events_ref(scenario, t):
        if ev.snapshot_id > published_snapshot_id:
            continue
        prev = latest_event.get(ev.item_guid)
        if prev is None or ev.snapshot_id > prev[0]:
            latest_event[ev.item_guid] = (ev.snapshot_id, ev.status, ev.last_modified)
    if not latest_event:
        return 0.0
    threshold = timedelta(minutes=stuck_min)
    stuck = sum(1 for sid, st, lm in latest_event.values()
                if st == 0 and (t - lm) >= threshold)
    return min(stuck / len(latest_event), 1.0)


# --------------------------------------------------------------------------------------
# Parametrisation: 32 seeds x 3 query instants = 96 points
# --------------------------------------------------------------------------------------
def _query_instants(seed: int) -> tuple[datetime, datetime, datetime]:
    """Three t values per scenario (near the start, middle, and end), offset deterministically."""
    rng = random.Random(seed ^ 0xA5A5)
    # Offsets include non-bin-aligned seconds so the grid floor actually matters.
    def _at(bin_ix: int) -> datetime:
        return _BASE + bin_ix * GRID_STEP + timedelta(seconds=rng.randint(10, 290))
    return _at(_N_BINS // 4), _at(_N_BINS // 2), _at(_N_BINS - 1)


_CASES = [
    (seed, label, t)
    for seed in _SEEDS
    for label, t in zip(("t1", "t2", "t3"), _query_instants(seed), strict=True)
]


@pytest.fixture(scope="module")
def _scenarios() -> dict[int, Scenario]:
    """One generated scenario per seed (deterministic, no I/O)."""
    return {seed: _generate_scenario(seed) for seed in _SEEDS}


@pytest.fixture(scope="module")
def _dbs(
    _scenarios: dict[int, Scenario],
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[int, Path]:
    """One rendered SQLite DB per seed, built once for the whole module."""
    root = tmp_path_factory.mktemp("fuzz-dbs")
    out: dict[int, Path] = {}
    for seed, scenario in _scenarios.items():
        path = root / f"fuzz-{seed:02d}.sqlite"
        _render(scenario, path)
        out[seed] = path
    return out


_IDS = [f"s{s:02d}-{lab}" for s, lab, _ in _CASES]


@pytest.mark.parametrize(("seed", "label", "t"), _CASES, ids=_IDS)
def test_random_state_at_t(
    seed: int,
    label: str,
    t: datetime,
    _scenarios: dict[int, Scenario],
    _dbs: dict[int, Path],
) -> None:
    """Reader, grid and detectors all reproduce the oracle at t (spec rule 2, D-022).

    Checks (per case):
    1. reader.latest(sec, t) == oracle.latest_ref(t)
    2. reader.observations(sec, t) == oracle.observations_ref(t) as an ordered sequence
    3. build_series_steps(..., until=t) matches the oracle grid on (grid_utc, snapshot_id, free,
       total, is_empty, n_items, n_items_free, n_items_other)
    4. reconstructed sensor state at t matches the oracle (q6 contract, H-1)
    5. reader.item_events(t) matches the oracle set
    6. q1..q6 from compute_quality match q*_ref(t); q6_stuck direct call matches its oracle too
    7. q3_delay_series over the observations at the end of the scenario gives, at t, the q3 of
       reader.latest(sec, t) (reviewer case m-3; D-034)
    """
    scenario = _scenarios[seed]
    db = _dbs[seed]

    with CausalReader(db) as reader:
        # (1) latest
        got_latest = reader.latest(_SECTION, t)
        want_latest = _latest_ref(scenario, t)
        assert got_latest == want_latest, f"latest mismatch at seed={seed} {label}"

        # (2) observations as an ordered sequence
        got_obs = reader.observations(_SECTION, t)
        want_obs = _observations_ref(scenario, t)
        assert got_obs == want_obs, f"observations mismatch at seed={seed} {label}"

        # (3) grid
        got_steps = build_series_steps(got_obs, until=t)
        want_steps = _grid_ref(scenario, t)
        assert len(got_steps) == len(want_steps), (
            f"grid length mismatch at seed={seed} {label}: "
            f"got {len(got_steps)} want {len(want_steps)}"
        )
        for g, w in zip(got_steps, want_steps, strict=True):
            assert g.grid_utc == w.grid_utc
            assert g.is_empty is w.is_empty
            assert g.snapshot_id == w.snapshot_id
            assert g.free == w.free
            assert g.total == w.total
            assert g.n_items == w.n_items
            assert g.n_items_free == w.n_items_free
            assert g.n_items_other == w.n_items_other

        # (4) sensor state reconstruction
        got_events = reader.item_events(t)
        want_events = _item_events_ref(scenario, t)
        # (5) item_events equality (ordered)
        assert got_events == want_events, f"item_events mismatch at seed={seed} {label}"
        # Reconstruct state from got_events the way compute_quality does under the single D-022
        # contract: anchored on the publication in force at t (reader.latest), not on the grid.
        reconstructed: dict[str, int] = {}
        if got_latest is not None:
            per_sensor: dict[str, ItemEventRecord] = {}
            for e in got_events:
                if e.snapshot_id > got_latest.snapshot_id:
                    continue
                kept = per_sensor.get(e.item_guid)
                if kept is None or e.snapshot_id > kept.snapshot_id:
                    per_sensor[e.item_guid] = e
            reconstructed = {g: e.status for g, e in per_sensor.items()}
        assert reconstructed == _sensor_state_ref(scenario, t), (
            f"sensor state mismatch at seed={seed} {label}"
        )

        # (6) q1..q6 via compute_quality vs oracles
        qv = compute_quality(
            got_steps, t, _CONFIG, item_events=got_events, published=got_latest
        )
        want_q1 = _q1_ref(want_steps, _CONFIG.q1_window_min)
        want_q2 = _q2_ref(want_steps, _CONFIG.q2_activity_hours)
        want_q3 = _q3_ref(scenario, t)
        want_q4 = _q4_ref(want_steps, _CONFIG.q4_max_score, _CONFIG.q4_min_history_days)
        want_q5 = _q5_ref(scenario, t)
        want_q6a = _q6_state2_ref(scenario, t)
        want_q6b = _q6_stuck_ref(scenario, t, _CONFIG.q6_stuck_min)
        want_q6 = max(want_q6a, want_q6b)

        _assert_close("q1", qv.q1, want_q1, seed, label)
        _assert_close("q2", qv.q2, want_q2, seed, label)
        _assert_close("q3", qv.q3, want_q3, seed, label)
        _assert_close("q4", qv.q4, want_q4, seed, label)
        _assert_close("q5", qv.q5, want_q5, seed, label)
        _assert_close("q6", qv.q6, want_q6, seed, label)
        _assert_close("q6_state2", qv.q6_state2, want_q6a, seed, label)
        _assert_close("q6_stuck", qv.q6_stuck, want_q6b, seed, label)

        # m-5: q2 with a window that crosses midnight, against the independent clock walk.
        qx = compute_quality(
            got_steps, t, _CONFIG_CROSSING, item_events=got_events, published=got_latest
        )
        want_q2x = _q2_ref(want_steps, _CONFIG_CROSSING.q2_activity_hours)
        _assert_close("q2_crossing", qx.q2, want_q2x, seed, label)

        # q6_stuck through the public function too (independent path).
        got_q6b = q6_stuck(
            got_events, t,
            got_latest.snapshot_id if got_latest is not None else None,
            stuck_min=_CONFIG.q6_stuck_min,
        )
        _assert_close("q6_stuck_direct", got_q6b, want_q6b, seed, label)

        # (7) q3 from the observations at a later cut (what the protocol uses) == q3 at t.
        at_end = reader.observations(_SECTION, _SCENARIO_END)
        _assert_close("q3_series", q3_delay_series(at_end, [t])[0], want_q3, seed, label)


def _assert_close(name: str, got: float, want: float, seed: int, label: str) -> None:
    assert math.isclose(got, want, abs_tol=1e-12), (
        f"{name} mismatch at seed={seed} {label}: got={got!r} want={want!r}"
    )


# A tiny guard against inadvertent drift in the parametrisation (96 cases minimum).
def test_parametrisation_covers_enough_points() -> None:
    assert len(_CASES) >= 96


def test_crossing_window_boundary_falls_inside_the_scenarios() -> None:
    """m-5: the crossing window is active at the start of the scenarios and inactive later."""
    assert _active_hours_ref((22, 2)) == {22, 23, 0, 1}
    assert _active_hours_ref((0, 24)) == set(range(24))
    assert _active_hours_ref((8, 22)) == set(range(8, 22))
    hours = {t.astimezone(_MADRID).hour for _, _, t in _CASES}
    active = _active_hours_ref(_CONFIG_CROSSING.q2_activity_hours)
    assert hours & active and hours - active
    assert len({seed for seed, _, _ in _CASES}) == 32


# --------------------------------------------------------------------------------------
# Stale republish: an old Last-Modified arriving with a fresh fetched_utc. Separate scenario
# because the grid's last filled step and the publication in force diverge: the single D-022
# contract says q3/q5/q6/q6_stuck follow the publication in force (reader.latest), not the grid.
# --------------------------------------------------------------------------------------
def _stale_scenario() -> Scenario:
    """Build a two-snapshot history where a stale republish surfaces at t.

    Snapshot 1 at 09:00 UTC: all 4 sensors free (F=4). Snapshot 2 at 10:00 UTC: 2 sensors flip
    to occupied (F=2). At 10:05:06 UTC a third publication appears with a FRESH ``fetched_utc``
    but an OLD ``last_modified = 09:00`` and ``snapshot_id = 1``: the server has republished
    the old file (same Last-Modified it already served for snapshot 1). ``inferred=True``.
    """
    base = datetime(2026, 12, 7, 9, 0, 0, tzinfo=UTC)
    status1 = {f"s{i}": 0 for i in range(1, _N_SENSORS + 1)}
    snap1 = Snapshot(
        snapshot_id=1, last_modified=base, total=_N_SENSORS, free=_N_SENSORS,
        n_items=_N_SENSORS, n_items_free=_N_SENSORS, n_items_occ=0, n_items_other=0,
        sensor_status=tuple(sorted(status1.items())),
    )
    status2 = dict(status1)
    status2["s1"] = 1
    status2["s2"] = 1
    _, s2_free, s2_occ, s2_other = _sensor_counts(status2)
    snap2 = Snapshot(
        snapshot_id=2, last_modified=base + timedelta(hours=1), total=_N_SENSORS,
        free=s2_free, n_items=_N_SENSORS, n_items_free=s2_free, n_items_occ=s2_occ,
        n_items_other=s2_other, sensor_status=tuple(sorted(status2.items())),
    )
    publications = [
        Publication(base + timedelta(seconds=6), base, 1, inferred=False),
        Publication(snap2.last_modified + timedelta(seconds=6), snap2.last_modified, 2,
                    inferred=False),
        # The stale republish: fresh fetched_utc, OLD last_modified (= snapshot 1's), snapshot_id=1.
        Publication(base + timedelta(hours=1, minutes=5, seconds=6), base, 1, inferred=True),
    ]
    item_events: list[tuple[int, str, int, datetime]] = []
    for guid, st in snap1.sensor_status:
        item_events.append((1, guid, st, base))
    for guid, st in snap2.sensor_status:
        if dict(snap1.sensor_status)[guid] != st:
            item_events.append((2, guid, st, snap2.last_modified))
    return Scenario(
        snapshots=[snap1, snap2],
        publications=publications,
        item_events=item_events,
    )


def test_stale_republish(tmp_path: Path) -> None:
    """A stale republish: reader.latest returns the republished (old) snapshot; the grid's last
    filled step is the newer snapshot's bin. Under the single D-022 contract, q3/q5/q6 follow
    reader.latest, so q3 saturates (age >> 60 min) and q5/q6/q6_stuck use snapshot 1's state.
    """
    scenario = _stale_scenario()
    db = tmp_path / "stale.sqlite"
    _render(scenario, db)
    t = datetime(2026, 12, 7, 10, 5, 30, tzinfo=UTC)  # after the stale republish's fetched_utc

    with CausalReader(db) as reader:
        latest = reader.latest(_SECTION, t)
        assert latest is not None
        # (1) reader.latest is the republished (old) snapshot: snapshot_id=1, last_modified=09:00.
        assert latest.snapshot_id == 1
        assert latest.last_modified == datetime(2026, 12, 7, 9, 0, 0, tzinfo=UTC)
        assert latest.inferred is True

        # (2) Grid: the republish's last_modified floors to the 09:00 bin, not the 10:05 bin, so
        # the last filled bin of the grid is snapshot 2's (10:00), NOT the republish.
        steps = build_series_steps(reader.observations(_SECTION, t), until=t)
        last_filled = next(s for s in reversed(steps) if not s.is_empty)
        assert last_filled.snapshot_id == 2
        assert last_filled.grid_utc == datetime(2026, 12, 7, 10, 0, 0, tzinfo=UTC)

        # (3) compute_quality follows the publication in force (D-022, single contract).
        events = reader.item_events(t)
        qv = compute_quality(steps, t, _CONFIG, item_events=events, published=latest)

        # q3 = (t - 09:00) / 60 min ~ 65.5 min -> capped at 1.
        assert qv.q3 == pytest.approx(1.0)
        # q5 on snapshot 1: |F_pub - sensor_free| / K = |4 - 4| / 4 = 0.
        assert qv.q5 == pytest.approx(0.0)
        # q6_state2 on snapshot 1: n_items_other / n_items = 0 / 4 = 0.
        assert qv.q6_state2 == pytest.approx(0.0)
        # q6_stuck on snapshot 1: all 4 sensors free since 09:00 (65.5 min); with stuck_min=30
        # they are all stuck -> fraction = 4/4 = 1.
        assert qv.q6_stuck == pytest.approx(1.0)
        assert qv.q6 == pytest.approx(1.0)

        # The oracle (also on publication in force) agrees with compute_quality.
        _assert_close("q3", qv.q3, _q3_ref(scenario, t), -1, "stale")
        _assert_close("q5", qv.q5, _q5_ref(scenario, t), -1, "stale")
        _assert_close("q6_state2", qv.q6_state2, _q6_state2_ref(scenario, t), -1, "stale")
        _assert_close(
            "q6_stuck", qv.q6_stuck, _q6_stuck_ref(scenario, t, _CONFIG.q6_stuck_min),
            -1, "stale",
        )

        # q6_stuck direct path uses latest.snapshot_id as the published snapshot.
        got_q6b = q6_stuck(events, t, latest.snapshot_id, stuck_min=_CONFIG.q6_stuck_min)
        assert got_q6b == pytest.approx(1.0)


# --------------------------------------------------------------------------------------
# Real-case pin: Santo Domingo night flicker (8-11 dec 2026, auditor-datos 2026-12-12).
#
# The auditor spotted 12 nocturnal cases of per-sensor flicker between 01:00 and 04:30 UTC
# where the published free count toggles like 39/41/40/41 (K=41) without any sensor being
# frozen for long. The test pins this pattern verbatim: it must NOT trigger q6_stuck, it
# MUST keep reader.latest strictly on the publication in force (D-022), and the grid /
# detectors with ``published=`` must agree with it.
# --------------------------------------------------------------------------------------
def _santo_domingo_scenario() -> Scenario:
    """Pin the 39/41/40/41 pattern Santo Domingo showed between 8-11 dec 2026, 01:00-04:30 UTC.

    Section with K = 41 phantom slots (aggregate-only; k_extra = 37) and 4 instrumented
    sensors. Sensors s1 and s2 toggle every 5 min bin (free<->occupied); s3, s4 stay free.
    Four consecutive publications with free = (39, 41, 40, 41): the aggregate gap (q5) is
    sampled from the raw data, not computed from the sensor toggles -- that is how Inforcity
    publishes it and how the auditor saw it.
    """
    base = datetime(2026, 12, 8, 1, 0, 0, tzinfo=UTC)
    n_items = 4
    k_extra = 37  # K = 41 phantom slots total.

    toggles = [
        # (s1, s2): bins 0..3 -> 00,10,01,11 to avoid a >=2-bin plateau on either sensor.
        {"s1": 0, "s2": 0},  # snap 1 (t = 01:00): s1=free, s2=free.
        {"s1": 1, "s2": 0},  # snap 2 (t = 01:05): s1 -> occupied.
        {"s1": 0, "s2": 1},  # snap 3 (t = 01:10): s1 -> free, s2 -> occupied.
        {"s1": 1, "s2": 1},  # snap 4 (t = 01:15): s1 -> occupied again.
    ]
    aggregate_free = [39, 41, 40, 41]  # the published F values the auditor found.

    snapshots: list[Snapshot] = []
    publications: list[Publication] = []
    item_events: list[tuple[int, str, int, datetime]] = []

    prev_status: dict[str, int] = {f"s{i}": 0 for i in range(1, n_items + 1)}
    for ix, (toggle, agg_free) in enumerate(zip(toggles, aggregate_free, strict=True)):
        status: dict[str, int] = {**prev_status, **toggle}
        lm = base + ix * GRID_STEP
        n, _free, occ, other = _sensor_counts(status)
        snap = Snapshot(
            snapshot_id=ix + 1,
            last_modified=lm,
            total=n + k_extra,
            free=agg_free,
            n_items=n,
            n_items_free=_free,
            n_items_occ=occ,
            n_items_other=other,
            sensor_status=tuple(sorted(status.items())),
        )
        snapshots.append(snap)
        publications.append(
            Publication(lm + timedelta(seconds=6), lm, snap.snapshot_id, inferred=False)
        )
        # Emit one item_event per sensor that changed vs the previous snapshot.
        for guid, st in snap.sensor_status:
            if prev_status.get(guid) != st:
                item_events.append((snap.snapshot_id, guid, st, lm))
        prev_status = status

    return Scenario(snapshots=snapshots, publications=publications, item_events=item_events)


def test_night_sensor_flicker_real_case(tmp_path: Path) -> None:
    """Santo Domingo night flicker (8-11 dec 2026, 01:00-04:30 UTC): q6_stuck must NOT fire.

    Pins the pattern 39/41/40/41 with per-sensor toggles. Verifies:
    - ``reader.latest(sec, t)`` returns the publication in force at ``t`` (D-022 strict),
    - the grid filled by ``build_series_steps`` carries the last published snapshot,
    - ``compute_quality(..., published=latest)`` and ``q6_stuck`` both read 0 -- no stuck
      sensor, this is flicker, not a frozen slot.
    """
    scenario = _santo_domingo_scenario()
    db = tmp_path / "santo_domingo.sqlite"
    _render(scenario, db)

    # Query after snapshot 4's fetch: 2026-12-08 01:15:30 UTC.
    t = datetime(2026, 12, 8, 1, 15, 30, tzinfo=UTC)

    with CausalReader(db) as reader:
        latest = reader.latest(_SECTION, t)
        assert latest is not None
        # D-022 strict: publication in force is snap 4 (F=41, K=41).
        assert latest.snapshot_id == 4
        assert latest.free == 41
        assert latest.total == 41
        assert latest.last_modified == datetime(2026, 12, 8, 1, 15, 0, tzinfo=UTC)

        steps = build_series_steps(reader.observations(_SECTION, t), until=t)
        last_filled = next(s for s in reversed(steps) if not s.is_empty)
        assert last_filled.snapshot_id == 4
        assert last_filled.free == 41

        events = reader.item_events(t)
        qv = compute_quality(steps, t, _CONFIG, item_events=events, published=latest)

        # The flicker makes every sensor change in <=10 min; with stuck_min=30 min, none is
        # stuck. q6_stuck MUST be 0.
        assert qv.q6_stuck == pytest.approx(0.0), (
            "q6_stuck must not fire on sensor flicker (real case Santo Domingo)"
        )
        got_q6b = q6_stuck(events, t, latest.snapshot_id, stuck_min=_CONFIG.q6_stuck_min)
        assert got_q6b == pytest.approx(0.0)

        # Sanity: q5 reflects the aggregate gap |F_pub - sum(sensor_free)| / K
        # = |41 - 2| / 41 for snap 4 (2 sensors free out of 4 instrumented).
        assert qv.q5 == pytest.approx(abs(41 - 2) / 41, rel=1e-6)


# Silence the dataclass-import lint rule: ``replace`` and ``field`` are kept for clarity above.
_ = (replace, field)
