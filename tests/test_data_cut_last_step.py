"""D-032 (8, M-1) and (11): the last step of the cut, the shared cut and the collector check.

* Only grid steps ``s`` with ``s + emission_offset() <= cut`` are materialised (D-030: the datum of
  a step is expected ``offset`` after its start), so a cut that falls in the first minute of a step
  does not leave an artificial empty step at the end of every series.
* ``make series`` (``build_series``) and ``dataset_cadence`` use the same cut as the protocol
  (``resolve_data_cut`` plus the last-step rule).
* ``run_protocol`` fails if the last ``fetch_log`` attempt is more than 10 min before the requested
  cut, so a collector outage at the end of the period is not hidden by an earlier cut.
"""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from types import ModuleType

import pytest

from carpark.data import CausalReader, build_series_steps
from carpark.data.cut import (
    MAX_COLLECTOR_SILENCE,
    check_collector_silence,
    last_step_for_cut,
    resolve_data_cut,
)
from carpark.data.grid import GRID_STEP, floor_to_step
from carpark.data.periods import emission_offset, load_periods
from carpark.protocol._loader import load_series_bundle

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SECTION = "22222222-aaaa-bbbb-cccc-000000000002"
_DEV_END = load_periods().development_end
# Publications at :x0:06 / :x5:06 downloaded 55 s later; the collector polls every 60 s (at :01)
# from 06:01:01 to 07:50:01, as the real one does (every poll is a fetch_log attempt).
_START = datetime(2026, 12, 12, 6, 0, 6, tzinfo=UTC)
_N = 22  # 06:00:06 .. 07:45:06
_DOWNLOAD = timedelta(seconds=55)
_FIRST_POLL = datetime(2026, 12, 12, 6, 1, 1, tzinfo=UTC)
_LAST_POLL = datetime(2026, 12, 12, 7, 50, 1, tzinfo=UTC)


def _rfc(dt: datetime) -> str:
    return format_datetime(dt.astimezone(UTC), usegmt=True)


def _build_db(path: Path, *, n: int = _N) -> None:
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
        CREATE TABLE fetch_log (fetched_utc TEXT, ok INTEGER, changed INTEGER, message TEXT,
            http_status INTEGER, latency_ms REAL, etag TEXT, last_modified TEXT, bytes INTEGER,
            listing_status INTEGER, listing_latency_ms REAL);
        CREATE TABLE sections (guid TEXT PRIMARY KEY, name TEXT, type TEXT, placement_type TEXT,
            monitoring_type TEXT);
        """
    )
    con.execute(
        "INSERT INTO sections VALUES (?, 'Street B', 'street', 'onstreet', 'parkingsetas')",
        (_SECTION,),
    )
    for i in range(n):
        lm = _START + i * GRID_STEP
        sid = i + 1
        con.execute(
            "INSERT INTO snapshots (id, last_modified, sha256) VALUES (?, ?, ?)",
            (sid, _rfc(lm), f"sha{sid}"),
        )
        con.execute(
            "INSERT INTO section_obs VALUES (?, ?, 80, ?, 0, 0, 0, 0, 0)",
            (sid, _SECTION, 30 + i % 7),
        )
        fetched = (lm + _DOWNLOAD).isoformat()
        con.execute(
            "INSERT INTO publications VALUES (?, ?, ?, ?, 1, 0)",
            (fetched, _rfc(lm), sid, f"s{sid}"),
        )
    poll = _FIRST_POLL
    while poll <= _LAST_POLL:
        con.execute(
            "INSERT INTO fetch_log (fetched_utc, ok, http_status) VALUES (?, 1, 200)",
            (poll.isoformat(),),
        )
        poll += timedelta(minutes=1)
    con.commit()
    con.close()


def _at(hh: int, mm: int, ss: int) -> datetime:
    return datetime(2026, 12, 12, hh, mm, ss, tzinfo=UTC)


# --------------------------------------------------------------------------------------
# The grid's last step
# --------------------------------------------------------------------------------------
def test_last_step_uses_the_emission_offset_accessor() -> None:
    cut = _at(7, 45, 1)
    assert last_step_for_cut(cut) == floor_to_step(cut - emission_offset())
    # Explicit offsets move the boundary: s is kept iff s + offset <= cut.
    assert last_step_for_cut(_at(7, 46, 30), offset=timedelta(minutes=1, seconds=30)) == _at(
        7, 45, 0
    )
    assert last_step_for_cut(_at(7, 46, 29), offset=timedelta(minutes=1, seconds=30)) == _at(
        7, 40, 0
    )


def test_build_series_steps_last_step_truncates_and_extends() -> None:
    from carpark.data.reader import Observation

    def obs(lm: datetime) -> Observation:
        return Observation(
            section_guid=_SECTION, last_modified=lm, fetched_utc=lm + _DOWNLOAD, snapshot_id=1,
            total=80, free=30, state=0, n_items=0, n_items_free=0, n_items_occ=0,
            n_items_other=0, inferred=False,
        )

    observations = [obs(_START), obs(_START + GRID_STEP), obs(_START + 3 * GRID_STEP)]
    truncated = build_series_steps(observations, last_step=_at(6, 5, 0))
    assert [s.grid_utc for s in truncated] == [_at(6, 0, 0), _at(6, 5, 0)]
    extended = build_series_steps(observations, last_step=_at(6, 25, 0))
    assert extended[-1].grid_utc == _at(6, 25, 0) and extended[-1].is_empty
    with pytest.raises(ValueError, match="last_step"):
        build_series_steps(observations, until=_at(6, 25, 0), last_step=_at(6, 25, 0))


@pytest.mark.parametrize(
    ("requested", "last_step"),
    [
        (_at(7, 45, 30), _at(7, 40, 0)),  # cut 07:45:01, first minute of a step: 07:45 not due
        (_at(7, 46, 40), _at(7, 40, 0)),  # cut 07:46:01: 07:45 downloaded but due at 07:46:30
        (_at(7, 47, 10), _at(7, 45, 0)),  # cut 07:47:01: 07:45 due and downloaded
    ],
)
def test_bundle_last_step_is_never_empty_by_arriving_late(
    tmp_path: Path, requested: datetime, last_step: datetime
) -> None:
    db = tmp_path / "db.sqlite"
    _build_db(db)
    bundle = load_series_bundle(
        db, requested=requested, requested_source="cli", ceiling=_DEV_END
    )
    steps = bundle.steps_by_guid[_SECTION]
    assert bundle.cut.last_step_utc == last_step
    assert steps[-1].grid_utc == last_step
    assert not steps[-1].is_empty
    assert not any(s.is_empty for s in steps)
    assert all(s.grid_utc + emission_offset() <= bundle.until for s in steps)


def test_cut_records_the_last_step_and_offset(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    _build_db(db)
    with CausalReader(db) as reader:
        cut = resolve_data_cut(reader, _at(7, 45, 30), "cli", ceiling=_DEV_END)
    assert cut.until == _at(7, 45, 1)
    record = cut.as_manifest()
    assert record["last_step_utc"] == _at(7, 40, 0).isoformat()
    assert record["emission_offset_s"] == int(emission_offset().total_seconds())


# --------------------------------------------------------------------------------------
# Collector silence at the end of the cut (D-032 11)
# --------------------------------------------------------------------------------------
def test_collector_silence_threshold(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    _build_db(db)
    last_fetch = _LAST_POLL
    with CausalReader(db) as reader:
        ok = resolve_data_cut(reader, last_fetch + MAX_COLLECTOR_SILENCE, "cli", ceiling=_DEV_END)
        late = resolve_data_cut(
            reader, last_fetch + MAX_COLLECTOR_SILENCE + timedelta(seconds=1), "cli",
            ceiling=_DEV_END,
        )
    assert timedelta(minutes=10) == MAX_COLLECTOR_SILENCE  # D-032 11
    check_collector_silence(ok)  # exactly 10 min: accepted
    with pytest.raises(ValueError, match="collector"):
        check_collector_silence(late)


def _load_script(name: str) -> ModuleType:
    path = _REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}_last_step", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_run_protocol_fails_on_a_silent_collector(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    _build_db(db)
    mod = _load_script("run_protocol")
    late = _at(8, 5, 0)  # last attempt 07:50:01: 14 min 59 s of silence
    with pytest.raises(SystemExit) as exc:
        mod.main(["--db", str(db), "--out", str(tmp_path / "o"), "--provisional",
                  "--until", late.isoformat()])
    assert exc.value.code == 2
    assert not (tmp_path / "o" / "_index.json").exists()


# --------------------------------------------------------------------------------------
# make series and dataset_cadence use the same cut (D-032 11)
# --------------------------------------------------------------------------------------
def test_series_and_cadence_use_the_protocol_cut(tmp_path: Path) -> None:
    from carpark.data.build_series import main as series_main
    from carpark.eval.dataset_cadence import main as cadence_main

    db = tmp_path / "db.sqlite"
    _build_db(db)
    # Cut 07:46:01: the 07:45:06 publication is downloaded but its step is not due until 07:46:30,
    # so neither the series nor the cadence include it.
    requested = _at(7, 46, 20)
    series_main(["--db", str(db), "--out", str(tmp_path / "series"),
                 "--until", requested.isoformat()])
    cadence_main(["--db", str(db), "--out", str(tmp_path / "cad" / "cadence.json"),
                  "--until", requested.isoformat()])
    bundle = load_series_bundle(db, requested=requested, requested_source="cli",
                                ceiling=_DEV_END)

    def same_cut(record: dict[str, object]) -> dict[str, object]:
        # The ceiling differs by design (protocol: development_end; series/cadence: the requested
        # cut); everything that defines the data is identical.
        return {k: v for k, v in record.items() if k != "ceiling_utc"}

    index = json.loads((tmp_path / "series" / "_index.json").read_text(encoding="utf-8"))
    assert index["until_utc"] == bundle.until.isoformat()
    assert same_cut(index["data_cut"]) == same_cut(bundle.cut.as_manifest())
    (section,) = index["sections"]
    assert section["last_grid_utc"] == bundle.cut.last_step_utc.isoformat()
    assert section["n_empty_after_last_obs"] == 0
    assert section["n_steps"] == len(bundle.steps_by_guid[_SECTION])

    cadence = json.loads((tmp_path / "cad" / "cadence.json").read_text(encoding="utf-8"))
    assert cadence["until_utc"] == bundle.until.isoformat()
    assert same_cut(cadence["data_cut"]) == same_cut(bundle.cut.as_manifest())
    last_lm = datetime.fromisoformat(cadence["range"]["last_last_modified_utc"])
    assert last_lm - timedelta(seconds=6) == bundle.cut.last_step_utc
