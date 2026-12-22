"""Seal: per-series, per-band, per-state stuck-slot thresholds of q6 (protocol-v1 §2, row "q6").

Registered rule (protocol-v1.es.md §2, binding text; spec §"Calidad", q6 "atascadas"):

* streets and PMR of the main analysis only;
* a streak is the interval between two consecutive events of the same sensor, with the sensor
  state reconstructed per published snapshot (D-022: last ``item_events`` row with
  ``snapshot_id <=`` the published snapshot), on the view at the emission instant (D-050 1: an
  observation counts only if ``fetched_utc <= floor(last_modified) + emission offset``), on the
  development data up to the registered cut;
* the first streak of each sensor (it starts before the first datum) and the streaks still open
  at the cut are excluded;
* the band of a streak is that of its start instant (Madrid hour) in the series' ``quiet_8h``
  activity window of ``horario_actividad.json``: ``active`` inside the window, ``quiet`` outside;
* threshold(series, band, state) = p99 with linear interpolation
  (:func:`carpark.protocol.criterio_plaza_atascada.p99`) + 30 min, separately for free and
  occupied streaks; a cell with fewer than 20 streaks uses the pooled p99 of its type (street or
  PMR) in that band and state;
* a slot is stuck at ``t`` if its current streak exceeds the threshold of its state and of the
  band of ``t``. The share of stuck sensors 08-22 h Madrid in development is reported as a
  description only; the rule is not tuned on it.

Everything here is pure except :func:`load_inputs` (single access point, D-015) and :func:`main`.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from carpark.data.grid import GRID_STEP, emission_view, floor_to_step
from carpark.data.reader import CausalReader, Observation
from carpark.protocol.criterio_plaza_atascada import p99

__all__ = [
    "ACTIVE",
    "FREE",
    "OCCUPIED",
    "QUIET",
    "Q6Inputs",
    "Streak",
    "band_of",
    "compute_group",
    "eligible",
    "load_inputs",
    "main",
    "reconstruct_streaks",
    "stuck_share",
    "thresholds",
]

FREE = 0  # item_events.status of a free slot (checked against section_obs.n_items_free)
OCCUPIED = 1  # item_events.status of an occupied slot
UNKNOWN = 2  # "state 2": invalid / unknown sensor (q6 main analysis)
ACTIVE = "active"
QUIET = "quiet"
BANDS = (ACTIVE, QUIET)
STATES = (FREE, OCCUPIED)
TYPES = ("street", "pmr")
MARGIN_MIN = 30.0  # protocol-v1 §2: p99 + 30 min
MIN_STREAKS = 20  # protocol-v1 §2: fewer than 20 streaks -> pooled p99 of the type
DESCRIPTIVE_OPEN = 8  # descriptive share window, local Madrid hours [08, 22)
DESCRIPTIVE_CLOSE = 22
_MADRID = ZoneInfo("Europe/Madrid")


@dataclass(frozen=True)
class Streak:
    """One sensor streak: constant reconstructed state from ``start_utc`` to ``end_utc``.

    ``end_utc`` is ``None`` for a streak still open at the cut; ``is_first`` marks the first
    streak of the sensor (it began before the sensor's first datum).
    """

    section_guid: str
    item_guid: str
    state: int
    start_utc: datetime
    end_utc: datetime | None
    is_first: bool

    @property
    def duration_min(self) -> float | None:
        """Length in minutes, ``None`` if open."""
        if self.end_utc is None:
            return None
        return (self.end_utc - self.start_utc).total_seconds() / 60.0


@dataclass(frozen=True)
class Q6Inputs:
    """Inputs read through the causal reader at the cut (D-015, D-022, D-050 1)."""

    observations_by_guid: dict[str, list[Observation]]  # emission view, publication order
    events_by_item: dict[str, list[tuple[int, int]]]  # item -> sorted (snapshot_id, status)
    items_by_guid: dict[str, list[str]]  # section -> sorted item guids


def _state_at(
    events: Sequence[tuple[int, int]], ids: Sequence[int], snapshot_id: int
) -> int | None:
    k = bisect.bisect_right(ids, snapshot_id)
    return events[k - 1][1] if k else None


def _sensor_timelines(
    observations: Sequence[Observation],
    events_by_item: Mapping[str, Sequence[tuple[int, int]]],
    item_guids: Sequence[str],
) -> dict[str, list[tuple[datetime, int | None]]]:
    """Per sensor, the reconstructed state at each observation: ``[(last_modified, state)]``."""
    out: dict[str, list[tuple[datetime, int | None]]] = {}
    for item in item_guids:
        evs = list(events_by_item.get(item, ()))
        ids = [sid for sid, _ in evs]
        out[item] = [(o.last_modified, _state_at(evs, ids, o.snapshot_id)) for o in observations]
    return out


def reconstruct_streaks(
    observations: Sequence[Observation],
    events_by_item: Mapping[str, Sequence[tuple[int, int]]],
    item_guids: Sequence[str],
) -> list[Streak]:
    """All streaks (first and open included, flagged) of the sensors of one section.

    ``observations`` is the section's observation sequence in publication order (already on the
    emission view). The state of a sensor at an observation is reconstructed from the published
    snapshot (last event with ``snapshot_id <=`` it, D-022), so an A->B->A revert is followed. An
    event is a change of the reconstructed state between consecutive observations; its instant is
    the observation's ``last_modified`` (D-003). An observation at which a sensor has no state yet
    is skipped for that sensor. States other than free/occupied (state 2) are streaks of their own.
    """
    section = observations[0].section_guid if observations else ""
    streaks: list[Streak] = []
    for item, timeline in _sensor_timelines(observations, events_by_item, item_guids).items():
        cur: int | None = None
        start: datetime | None = None
        first = True
        for lm, state in timeline:
            if state is None:
                continue
            if start is None:
                cur, start = state, lm
                continue
            if state != cur:
                assert cur is not None
                if lm <= start:
                    raise ValueError(f"non-increasing event instant for sensor {item} at {lm}")
                streaks.append(Streak(section, item, cur, start, lm, first))
                cur, start, first = state, lm, False
        if start is not None and cur is not None:
            streaks.append(Streak(section, item, cur, start, None, first))
    return streaks


def eligible(streaks: Sequence[Streak]) -> list[Streak]:
    """Closed, non-first streaks (protocol-v1 §2: first and open-at-cut streaks excluded)."""
    return [s for s in streaks if not s.is_first and s.end_utc is not None]


def _check_window(window: tuple[int, int]) -> tuple[int, int]:
    open_h, close_h = window
    if not (0 <= open_h <= 23 and 1 <= close_h <= 24) or open_h == close_h % 24:
        raise ValueError(f"invalid activity window {window!r}")
    return open_h, close_h


def band_of(instant: datetime, window: tuple[int, int]) -> str:
    """``active`` if the Madrid hour of ``instant`` is in ``[open, close)`` (may wrap)."""
    open_h, close_h = _check_window(window)
    hour = instant.astimezone(_MADRID).hour
    inside = open_h <= hour < close_h if open_h < close_h else hour >= open_h or hour < close_h
    return ACTIVE if inside else QUIET


def thresholds(
    streaks_by_guid: Mapping[str, Sequence[Streak]],
    windows: Mapping[str, tuple[int, int]],
    types: Mapping[str, str],
    *,
    margin_min: float = MARGIN_MIN,
    min_streaks: int = MIN_STREAKS,
) -> dict[str, Any]:
    """Threshold table per series x band x state, with the type pool for cells under 20 streaks."""
    for guid in streaks_by_guid:
        if types.get(guid) not in TYPES:
            raise ValueError(f"series {guid} is not street/PMR (type {types.get(guid)!r})")
    durations: dict[tuple[str, str, int], list[float]] = {}
    for guid in sorted(streaks_by_guid):
        for b in BANDS:
            for st in STATES:
                durations[(guid, b, st)] = []
        for s in eligible(streaks_by_guid[guid]):
            if s.state not in STATES:
                continue
            d = s.duration_min
            assert d is not None
            durations[(guid, band_of(s.start_utc, windows[guid]), s.state)].append(d)
    pooled: dict[tuple[str, str, int], list[float]] = {
        (t, b, st): [] for t in TYPES for b in BANDS for st in STATES
    }
    for (guid, b, st), ds in durations.items():
        pooled[(types[guid], b, st)].extend(ds)
    pooled_rows = []
    for (t, b, st), ds in sorted(pooled.items()):
        pp = p99(ds)
        pooled_rows.append({
            "type": t, "band": b, "state": st, "n_streaks": len(ds), "p99_min": pp,
            "threshold_min": None if pp is None else pp + margin_min,
        })
    cells = []
    for (guid, b, st), ds in sorted(durations.items()):
        own = p99(ds)
        fallback = len(ds) < min_streaks
        pool = pooled[(types[guid], b, st)]
        used = p99(pool) if fallback else own
        cells.append({
            "section_guid": guid, "type": types[guid], "band": b, "state": st,
            "n_streaks": len(ds), "p99_own_min": own, "fallback": fallback,
            "n_streaks_used": len(pool) if fallback else len(ds),
            "p99_min": used, "threshold_min": None if used is None else used + margin_min,
        })
    return {"cells": cells, "pooled_by_type": pooled_rows}


def stuck_share(
    observations_by_guid: Mapping[str, Sequence[Observation]],
    events_by_item: Mapping[str, Sequence[tuple[int, int]]],
    items_by_guid: Mapping[str, Sequence[str]],
    table: Mapping[tuple[str, str, int], float | None],
    windows: Mapping[str, tuple[int, int]],
    types: Mapping[str, str],
    *,
    last_step_utc: datetime,
    offset: timedelta,
) -> dict[str, Any]:
    """Descriptive share of stuck sensors at the emission instants 08-22 h Madrid (no tuning).

    Unit: a (sensor, emission instant) pair. Emission instants are ``e = s + offset`` for every
    5-minute step ``s`` from the section's first observed step to ``last_step_utc``, with the
    Madrid hour of ``e`` in [08, 22). The denominator counts the pairs in which the sensor has a
    reconstructed state (any status) at the observation published at ``e`` on the emission view
    (last observation with ``fetched_utc <= e`` and ``last_modified <= e``). A pair is stuck if the
    state is free or occupied and ``e - start of the current streak`` is strictly greater than the
    threshold of (series, band of ``e``, state). For a sensor still in its first streak the start is
    its first datum (a lower bound of the true age), as in a detector started on these data.
    """
    den = 0
    stuck = 0
    by_type: dict[str, list[int]] = {t: [0, 0] for t in TYPES}
    by_state: dict[int, list[int]] = {}
    first_streak_pairs = 0
    first_streak_stuck = 0
    for guid in sorted(observations_by_guid):
        obs = list(observations_by_guid[guid])
        if not obs:
            continue
        timelines = _sensor_timelines(obs, events_by_item, items_by_guid.get(guid, ()))
        # Per sensor, per observation index: (state, start of current streak, is first streak).
        current: dict[str, list[tuple[int | None, datetime | None, bool]]] = {}
        for item, tl in timelines.items():
            rows: list[tuple[int | None, datetime | None, bool]] = []
            cur: int | None = None
            start: datetime | None = None
            first = True
            for lm, state in tl:
                if state is not None:
                    if start is None:
                        cur, start = state, lm
                    elif state != cur:
                        cur, start, first = state, lm, False
                rows.append((cur, start, first))
            current[item] = rows
        s = floor_to_step(min(o.last_modified for o in obs))
        idx = -1
        while s <= last_step_utc:
            e = s + offset
            s += GRID_STEP
            while idx + 1 < len(obs) and obs[idx + 1].fetched_utc <= e:
                idx += 1
            pub = idx
            while pub >= 0 and obs[pub].last_modified > e:
                pub -= 1
            if pub < 0:
                continue
            if not DESCRIPTIVE_OPEN <= e.astimezone(_MADRID).hour < DESCRIPTIVE_CLOSE:
                continue
            band = band_of(e, windows[guid])
            for item in sorted(current):
                state, start, first = current[item][pub]
                if state is None or start is None:
                    continue
                den += 1
                by_type[types[guid]][1] += 1
                cell = by_state.setdefault(state, [0, 0])
                cell[1] += 1
                if first:
                    first_streak_pairs += 1
                thr = table.get((guid, band, state)) if state in STATES else None
                if thr is not None and (e - start).total_seconds() / 60.0 > thr:
                    stuck += 1
                    if first:
                        first_streak_stuck += 1
                    by_type[types[guid]][0] += 1
                    cell[0] += 1
    return {
        "definition": (
            "unit = (sensor, emission instant) pair; emission instants e = s + emission offset "
            "for every 5-min step s of the development period up to the cut, with the Madrid "
            "hour of e in [08, 22); denominator = pairs in which the sensor has a reconstructed "
            "state (free, occupied or state 2) at the observation published at e on the emission "
            "view, over the street and PMR series of the main analysis; numerator = pairs whose "
            "state is free or occupied and whose current streak (e minus the start of the "
            "streak) is strictly greater than the threshold of (series, band of e, state); a "
            "sensor still in its first streak is aged from its first datum (lower bound)"
        ),
        "denominator_sensor_instants": den,
        "stuck_sensor_instants": stuck,
        "share": stuck / den if den else None,
        "by_type": {
            t: {"stuck": v[0], "denominator": v[1], "share": v[0] / v[1] if v[1] else None}
            for t, v in by_type.items()
        },
        "by_state": {
            str(st): {"stuck": v[0], "denominator": v[1], "share": v[0] / v[1] if v[1] else None}
            for st, v in sorted(by_state.items())
        },
        "pairs_in_first_streak": first_streak_pairs,
        "stuck_pairs_in_first_streak": first_streak_stuck,
        "share_excluding_first_streak_pairs": (
            (stuck - first_streak_stuck) / (den - first_streak_pairs)
            if den > first_streak_pairs
            else None
        ),
    }


def load_inputs(
    reader: CausalReader, *, until: datetime, guids: Sequence[str], offset: timedelta
) -> Q6Inputs:
    """Read observations (emission view), sensor events and items at ``until`` (D-015, D-022)."""
    observations = {g: emission_view(reader.observations(g, until), offset) for g in guids}
    events: dict[str, list[tuple[int, int]]] = {}
    for e in reader.item_events(until):
        events.setdefault(e.item_guid, []).append((e.snapshot_id, e.status))
    for lst in events.values():
        lst.sort()
    wanted = set(guids)
    items: dict[str, list[str]] = {g: [] for g in guids}
    for it in reader.items():
        if it.section_guid in wanted:
            items[it.section_guid].append(it.guid)
    return Q6Inputs(
        observations_by_guid=observations,
        events_by_item=events,
        items_by_guid={g: sorted(v) for g, v in items.items()},
    )


def compute_group(
    inputs: Q6Inputs,
    *,
    windows: Mapping[str, tuple[int, int]],
    types: Mapping[str, str],
    last_step_utc: datetime,
    offset: timedelta,
    holidays: frozenset[date] = frozenset(),
) -> dict[str, Any]:
    """Thresholds, diagnostics and the descriptive stuck share (protocol-v1 §2, row "q6")."""
    guids = sorted(inputs.observations_by_guid)
    streaks = {
        g: reconstruct_streaks(
            inputs.observations_by_guid[g], inputs.events_by_item, inputs.items_by_guid[g]
        )
        for g in guids
    }
    table = thresholds(streaks, windows, types)
    lookup = {
        (c["section_guid"], c["band"], c["state"]): c["threshold_min"] for c in table["cells"]
    }
    share = stuck_share(
        inputs.observations_by_guid, inputs.events_by_item, inputs.items_by_guid, lookup,
        windows, types, last_step_utc=last_step_utc, offset=offset,
    )
    per_series = []
    for g in guids:
        all_s = streaks[g]
        elig = eligible(all_s)
        per_series.append({
            "section_guid": g,
            "type": types[g],
            "window_open_local": windows[g][0],
            "window_close_local": windows[g][1],
            "n_sensors": len(inputs.items_by_guid[g]),
            "n_sensors_with_state": len({s.item_guid for s in all_s}),
            "n_observations_emission_view": len(inputs.observations_by_guid[g]),
            "n_streaks_total": len(all_s),
            "n_first_excluded": sum(1 for s in all_s if s.is_first),
            "n_open_excluded": sum(1 for s in all_s if s.end_utc is None),
            "n_eligible": len(elig),
            "n_sensors_without_eligible_streak": len(
                {s.item_guid for s in all_s} - {s.item_guid for s in elig}
            ),
            "n_eligible_state2": sum(1 for s in elig if s.state == UNKNOWN),
            "n_eligible_other_state": sum(
                1 for s in elig if s.state not in (FREE, OCCUPIED, UNKNOWN)
            ),
            "n_eligible_active_on_holiday": sum(
                1 for s in elig
                if s.state in STATES
                and band_of(s.start_utc, windows[g]) == ACTIVE
                and s.start_utc.astimezone(_MADRID).date() in holidays
            ),
        })
    return {
        "value": table["cells"],
        "pooled_by_type": table["pooled_by_type"],
        "per_series": per_series,
        "descriptive_stuck_share_08_22": share,
        "parameters": {
            "margin_min": MARGIN_MIN,
            "min_streaks": MIN_STREAKS,
            "percentile": "p99, linear interpolation (criterio_plaza_atascada.p99)",
            "states": {"0": "free", "1": "occupied", "2": "state 2 (not thresholded)"},
            "bands": {
                ACTIVE: "start hour (Madrid) inside the series' quiet_8h activity window",
                QUIET: "outside it",
            },
            "emission_offset_s": int(offset.total_seconds()),
        },
    }


# --------------------------------------------------------------------------------------
# CLI: development data, registered cut and registered inputs (protocol-v1.sha256)
# --------------------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _registered_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in (root / "protocol" / "protocol-v1.sha256").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            out[name.strip()] = digest
    return out


def _load_registered(root: Path, rel: str, hashes: Mapping[str, str]) -> Any:
    path = root / rel
    if hashes.get(rel) != _sha256(path):
        raise RuntimeError(f"{rel} does not match its protocol-v1 fingerprint")
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> None:
    """Compute the q6 stuck thresholds on the registered development cut and write the seal JSON."""
    from carpark.data.calendar import load_calendar
    from carpark.data.cut import resolve_data_cut
    from carpark.data.periods import emission_offset, load_periods
    from carpark.eval.manifest import write_manifest
    from carpark.protocol._loader import classify_series
    from carpark.quality.detectors import holiday_days

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[3]
    out_dir = args.out or root / "results" / "seals" / "q6_stuck"
    hashes = _registered_hashes(root)
    validez = _load_registered(root, "results/protocol/validez_series.json", hashes)
    horario = _load_registered(root, "results/protocol/horario_actividad.json", hashes)
    reg_manifest = _load_registered(root, "results/protocol/manifest.json", hashes)
    registered_cut = reg_manifest["data_cut"]

    dev_end = load_periods().get("development_end")
    offset = emission_offset()
    with CausalReader(args.db) as reader:
        cut = resolve_data_cut(reader, dev_end, "periods.yaml:development_end", ceiling=dev_end)
        for key in ("until_utc", "last_step_utc", "emission_offset_s"):
            if cut.as_manifest()[key] != registered_cut[key]:
                raise RuntimeError(f"data cut {key} differs from the registered protocol run")
        meta = reader.section_metadata(cut.until_utc)
        types_all = {g: classify_series(meta.get(g)) for g in validez["main_analysis_guids"]}
        guids = sorted(g for g, t in types_all.items() if t in TYPES)
        windows: dict[str, tuple[int, int]] = {}
        for row in horario["value"]:
            if row["section_guid"] in guids:
                if row["open_local"] is None or row["close_local"] is None:
                    raise RuntimeError(f"series {row['section_guid']} has no quiet_8h window")
                windows[row["section_guid"]] = (row["open_local"], row["close_local"])
        inputs = load_inputs(reader, until=cut.until_utc, guids=guids, offset=offset)
    holidays, _ = holiday_days(load_calendar())
    payload = compute_group(
        inputs,
        windows=windows,
        types={g: types_all[g] for g in guids},
        last_step_utc=cut.last_step_utc,
        offset=offset,
        holidays=holidays,
    )
    names = {g: (meta[g].name if g in meta else None) for g in guids}
    for row in payload["value"] + payload["per_series"]:
        row["name"] = names[row["section_guid"]]
    payload.update({
        "rule": (
            "protocol-v1.es.md §2, row 'q6 y criterio de plaza atascada': per street/PMR series of "
            "the main analysis, band (active/quiet of its quiet_8h window, by the streak start "
            "hour in Madrid) and state (free/occupied), threshold = p99 (linear interpolation) of "
            "the closed non-first sensor streaks (item_events, state reconstructed per published "
            "snapshot, emission view, development data up to the registered cut) + 30 min; a "
            "cell with fewer than 20 streaks uses the pooled p99 of its type in that band and "
            "state. Applied at t with the band of t; a slot is stuck if its current streak "
            "exceeds the threshold of its state. Sensitivity analysis of the abstention only."
        ),
        "data_cut": cut.as_manifest(),
        "inputs_sha256": {
            rel: hashes[rel]
            for rel in (
                "results/protocol/validez_series.json",
                "results/protocol/horario_actividad.json",
                "results/protocol/manifest.json",
            )
        },
        "provisional": False,
        "manifest_ref": "manifest.json",
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "q6_stuck.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    write_manifest(
        out_dir,
        database_path=args.db,
        until_utc=cut.until_utc.isoformat(),
        until_source=cut.until_source,
        extra={"generator": "carpark.protocol.q6_stuck", "data_cut": cut.as_manifest()},
    )


if __name__ == "__main__":  # pragma: no cover
    main()
