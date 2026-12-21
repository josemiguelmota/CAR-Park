"""D-032 H-1: the protocol cuts at the last available datum, never past development_end.

``run_protocol`` (and every protocol computation through ``load_series_bundle``) uses as its cutoff
the ``fetched_utc`` of the last ``fetch_log`` attempt available at the requested cutoff (D-022:
availability), capped by ``development_end`` (D-033). Steps after the last capture attempt are not
absences (q1) or stale data (q3): the data does not exist yet, so they are never materialised.
The effective cutoff, its source and the last datum used are recorded in the manifest and in
``_index.json``.
"""

from __future__ import annotations

import importlib.util
import json
import random
import sqlite3
import sys
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from carpark.data import CausalReader
from carpark.data.periods import emission_offset, load_periods
from carpark.protocol._loader import load_series_bundle, resolve_data_cut

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SECTION = "11111111-aaaa-bbbb-cccc-000000000001"
_START = datetime(2026, 12, 6, 0, 0, 6, tzinfo=UTC)
_N_DAYS = 5
_DEV_END = load_periods().development_end  # 2026-12-18T23:00Z (D-033)


def _rfc(dt: datetime) -> str:
    return format_datetime(dt.astimezone(UTC), usegmt=True)


def _build_db(path: Path, *, n_days: int = _N_DAYS, failed_tail: int = 0, seed: int = 3) -> None:
    """One street section publishing every 5 min for ``n_days``; ``failed_tail`` failed captures
    after the last publication (they are capture attempts too: q1 measures them)."""
    rng = random.Random(seed)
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
        "INSERT INTO sections VALUES (?, 'Street A', 'street', 'onstreet', 'parkingsetas')",
        (_SECTION,),
    )
    free = 40
    n = n_days * 288
    for i in range(n):
        lm = _START + timedelta(minutes=5 * i)
        fetched = lm + timedelta(seconds=2)
        if rng.random() < 0.7:
            free = max(0, min(80, free + rng.randint(-3, 3)))
        sid = i + 1
        con.execute(
            "INSERT INTO snapshots (id, last_modified, sha256) VALUES (?, ?, ?)",
            (sid, _rfc(lm), f"sha{sid}"),
        )
        con.execute(
            "INSERT INTO section_obs VALUES (?, ?, 80, ?, 0, 0, 0, 0, 0)", (sid, _SECTION, free)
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
    for j in range(failed_tail):
        fetched = _START + timedelta(minutes=5 * (n + j), seconds=2)
        con.execute(
            "INSERT INTO fetch_log (fetched_utc, ok, http_status) VALUES (?, 0, 503)",
            (fetched.isoformat(),),
        )
    con.commit()
    con.close()


def _last_pub(n_days: int = _N_DAYS) -> datetime:
    return _START + timedelta(minutes=5 * (n_days * 288 - 1), seconds=2)


# --------------------------------------------------------------------------------------
# resolve_data_cut / load_series_bundle
# --------------------------------------------------------------------------------------
def test_cut_is_the_last_fetch_log_attempt(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    _build_db(db)
    with CausalReader(db) as reader:
        cut = resolve_data_cut(
            reader, _DEV_END, "periods.yaml:development_end", ceiling=_DEV_END
        )
    assert cut.until == _last_pub()
    assert cut.last_fetch_utc == _last_pub()
    assert cut.last_ok_fetch_utc == _last_pub()
    assert cut.requested_utc == _DEV_END
    assert cut.until_source.startswith("fetch_log")


def test_failed_attempts_count_as_data_availability(tmp_path: Path) -> None:
    """Failed captures are capture-log entries: the cut follows them (q1 measures the hole)."""
    db = tmp_path / "db.sqlite"
    _build_db(db, failed_tail=6)
    with CausalReader(db) as reader:
        cut = resolve_data_cut(reader, _DEV_END, "cli", ceiling=_DEV_END)
    assert cut.until == _last_pub() + timedelta(minutes=30)
    assert cut.last_ok_fetch_utc == _last_pub()


def test_requested_cut_before_the_last_fetch_is_kept(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    _build_db(db)
    requested = _START + timedelta(days=2, minutes=1)
    with CausalReader(db) as reader:
        cut = resolve_data_cut(reader, requested, "cli", ceiling=_DEV_END)
    assert cut.last_fetch_utc is not None and cut.last_fetch_utc <= requested
    assert cut.until == cut.last_fetch_utc  # the last attempt available at the requested cut


def test_cut_never_passes_development_end(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    _build_db(db)
    with CausalReader(db) as reader, pytest.raises(ValueError, match="development_end"):
        resolve_data_cut(reader, _DEV_END + timedelta(minutes=5), "cli", ceiling=_DEV_END)


def test_no_capture_log_fails_loudly(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    _build_db(db)
    with CausalReader(db) as reader, pytest.raises(ValueError, match="fetch_log"):
        resolve_data_cut(reader, _START - timedelta(days=1), "cli", ceiling=_DEV_END)


def test_bundle_has_no_step_after_the_last_datum(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    _build_db(db)
    bundle = load_series_bundle(
        db, requested=_DEV_END, requested_source="periods.yaml:development_end",
        ceiling=_DEV_END,
    )
    steps = bundle.steps_by_guid[_SECTION]
    # D-032 8: the last publication is fetched 2 s after its step starts, before the step is due
    # (step + emission offset), so it is not materialised; no empty step is left at the end.
    assert steps[-1].grid_utc + emission_offset() <= bundle.until
    assert len(steps) == _N_DAYS * 288 - 1
    assert not any(s.is_empty for s in steps)  # ~11 days of future empty steps are gone


# --------------------------------------------------------------------------------------
# run_protocol end to end
# --------------------------------------------------------------------------------------
def _load_run_protocol() -> ModuleType:
    path = _REPO_ROOT / "scripts" / "run_protocol.py"
    spec = importlib.util.spec_from_file_location("_script_run_protocol_cut", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _run(db: Path, out: Path, until: datetime | None) -> dict[str, object]:
    mod = _load_run_protocol()
    argv = ["--db", str(db), "--out", str(out), "--provisional"]
    if until is not None:
        argv += ["--until", until.isoformat()]
    mod.main(argv)
    return {
        p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("*.json"))
    }


def test_run_protocol_aggregates_ignore_the_empty_future(tmp_path: Path) -> None:
    """Same aggregates whether the requested cut is the last datum or later (within the 10 min
    accepted collector silence, D-032 11): steps after the last attempt are never materialised."""
    db = tmp_path / "db.sqlite"
    _build_db(db)
    later = _last_pub() + timedelta(minutes=9)
    at_end = _run(db, tmp_path / "end", later)
    at_data = _run(db, tmp_path / "data", _last_pub())
    for group in ("maximo_q4", "niveles_benchmark", "horario_actividad", "n_min"):
        assert at_end[group] == at_data[group], group  # type: ignore[index]

    niveles = at_end["niveles_benchmark"]
    # The last step is not due at the cut (D-032 8).
    assert niveles["components"]["q1"]["n_values"] == _N_DAYS * 288 - 1  # type: ignore[index]
    # No step after the last datum: no q1 or q3 episode at the end of the data.
    assert niveles["value"]["q1"]["consecutive_loss"]["n_episodes"] == 0  # type: ignore[index]
    assert niveles["value"]["q3"]["n_episodes"] == 0  # type: ignore[index]

    index = at_end["_index"]
    # D-036 2: the synthetic street moves at every hour, yet quiet_8h gives no 0-24 window.
    assert index["warnings"]["window_24h"] == []  # type: ignore[index]
    assert at_end["horario_actividad"]["series_with_window_24h"] == []  # type: ignore[index]
    assert index["until_utc"] == _last_pub().isoformat()  # type: ignore[index]
    assert index["until_source"].startswith("fetch_log")  # type: ignore[index]
    assert index["requested_until_utc"] == later.isoformat()  # type: ignore[index]
    assert index["last_fetch_utc"] == _last_pub().isoformat()  # type: ignore[index]
    assert index["last_observation_last_modified_utc"] == (  # type: ignore[index]
        _last_pub() - timedelta(seconds=2)
    ).isoformat()
    manifest = at_end["manifest"]
    assert manifest["until_utc"] == _last_pub().isoformat()  # type: ignore[index]
    assert manifest["data_cut"]["last_fetch_utc"] == _last_pub().isoformat()  # type: ignore[index]


def test_run_protocol_uses_the_q4_maximum_of_the_same_run(tmp_path: Path) -> None:
    """D-032 H-4: niveles_benchmark records the maximum maximo_q4 produced in this run."""
    db = tmp_path / "db.sqlite"
    _build_db(db)
    out = _run(db, tmp_path / "out", _last_pub())
    maximo = out["maximo_q4"]["value"]  # type: ignore[index]
    assert maximo is not None
    assert out["niveles_benchmark"]["components"]["q4_max_score"] == maximo  # type: ignore[index]
    # D-032 7: the orchestrator passes the car-park type (the street section lands in "street").
    q4 = out["niveles_benchmark"]["value"]["q4"]  # type: ignore[index]
    assert q4["street"]["n_series"] == 1 and q4["underground"]["n_series"] == 0
    # D-050 1: emission view; steps empty at emission and filled later are counted by script
    # (publications here arrive 2 s after the start of the step).
    tardios = out["pasos_tardios"]["value"]  # type: ignore[index]
    later = tardios["empty_at_emission_filled_later"]
    assert later["n"] == 0 and later["n_final_filled_steps"] == _N_DAYS * 288 - 1
    assert tardios["n_filled_steps_at_emission"] == _N_DAYS * 288 - 1
    assert tardios["late_steps_in_emission_view"] == 0
    assert tardios["last_modified_regressions"]["n_publications"] == 0


def test_run_protocol_rejects_development_end_after_a_silent_collector(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """D-032 11: the data end on day 5 but development_end is later: the collector was silent for
    more than 10 min before the requested cut, so the run fails instead of cutting early.

    m-3 (D-034 review): the message must not suggest an earlier ``--until`` (that would skip the
    check); it points to syncing and to the protocol pass with ``--period development_end``."""
    db = tmp_path / "db.sqlite"
    _build_db(db)
    with pytest.raises(SystemExit) as exc:
        _run(db, tmp_path / "out", None)  # periods.yaml:development_end
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "collector" in err
    assert "earlier" not in err
    assert "--period development_end" in err
    assert not (tmp_path / "out" / "_index.json").exists()


def test_run_protocol_rejects_a_cut_after_development_end(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    _build_db(db)
    with pytest.raises(SystemExit) as exc:
        _run(db, tmp_path / "out", _DEV_END + timedelta(days=1))
    assert exc.value.code == 2


# --------------------------------------------------------------------------------------
# D-036 2: a 0-24 activity window is an error outside --provisional
# --------------------------------------------------------------------------------------
def _force_window_24h(mod: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    real = mod.horario_actividad.compute_group

    def fake(*args: object, **kwargs: object) -> dict[str, object]:
        payload: dict[str, Any] = real(*args, **kwargs)
        for row in payload["value"]:
            row["open_local"], row["close_local"], row["window_24h"] = 0, 24, True
        payload["series_with_window_24h"] = [r["section_guid"] for r in payload["value"]]
        return payload

    monkeypatch.setattr(mod.horario_actividad, "compute_group", fake)


def test_window_24h_is_an_error_without_provisional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "db.sqlite"
    _build_db(db)
    mod = _load_run_protocol()
    _force_window_24h(mod, monkeypatch)
    out = tmp_path / "real"
    with pytest.raises(SystemExit) as exc:
        mod.main(["--db", str(db), "--out", str(out), "--until", _last_pub().isoformat()])
    assert exc.value.code == 2
    assert "0-24" in capsys.readouterr().err
    assert not (out / "_index.json").exists()  # nothing is registered with an invalid window


def test_window_24h_is_only_a_warning_with_provisional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "db.sqlite"
    _build_db(db)
    mod = _load_run_protocol()
    _force_window_24h(mod, monkeypatch)
    out = tmp_path / "prov"
    mod.main([
        "--db", str(db), "--out", str(out), "--until", _last_pub().isoformat(), "--provisional",
    ])
    index = json.loads((out / "_index.json").read_text(encoding="utf-8"))
    assert index["warnings"]["window_24h"] == [_SECTION]
    assert "WARNING" in capsys.readouterr().err


def test_valid_windows_pass_without_provisional(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    _build_db(db)
    mod = _load_run_protocol()
    out = tmp_path / "real_ok"
    mod.main(["--db", str(db), "--out", str(out), "--until", _last_pub().isoformat()])
    index = json.loads((out / "_index.json").read_text(encoding="utf-8"))
    assert index["provisional"] is False
    assert index["warnings"]["window_24h"] == []


# --------------------------------------------------------------------------------------
# m-2 (D-036 review): hours with few pairs are an error outside --provisional
# --------------------------------------------------------------------------------------
def _force_few_pairs(mod: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    real = mod.horario_actividad.compute_group

    def fake(*args: object, **kwargs: object) -> dict[str, object]:
        payload: dict[str, Any] = real(*args, **kwargs)
        for row in payload["value"]:
            row["hours_with_few_pairs"] = [3]
        payload["series_with_hours_with_few_pairs"] = [r["section_guid"] for r in payload["value"]]
        return payload

    monkeypatch.setattr(mod.horario_actividad, "compute_group", fake)


def test_hours_with_few_pairs_are_an_error_without_provisional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "db.sqlite"
    _build_db(db)
    mod = _load_run_protocol()
    _force_few_pairs(mod, monkeypatch)
    out = tmp_path / "real"
    with pytest.raises(SystemExit) as exc:
        mod.main(["--db", str(db), "--out", str(out), "--until", _last_pub().isoformat()])
    assert exc.value.code == 2
    assert "few pairs" in capsys.readouterr().err
    assert not (out / "_index.json").exists()


def test_hours_with_few_pairs_are_a_warning_with_provisional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "db.sqlite"
    _build_db(db)
    mod = _load_run_protocol()
    _force_few_pairs(mod, monkeypatch)
    out = tmp_path / "prov"
    mod.main([
        "--db", str(db), "--out", str(out), "--until", _last_pub().isoformat(), "--provisional",
    ])
    index = json.loads((out / "_index.json").read_text(encoding="utf-8"))
    assert index["warnings"]["hours_with_few_pairs"] == [_SECTION]
    assert "few pairs" in capsys.readouterr().err


def test_run_protocol_feeds_types_to_the_q2_load_and_declares_identifiability(
    tmp_path: Path,
) -> None:
    db = tmp_path / "db.sqlite"
    _build_db(db)
    out = _run(db, tmp_path / "out", _last_pub())
    horario: Any = out["horario_actividad"]
    load = horario["q2_load_by_type"]
    assert load["quiet_8h"]["street"]["n_series"] == 1  # the type reached the diagnostic
    assert horario["value"][0]["q2_identifiable"] is True
    assert horario["series_q2_not_identifiable"] == []
    index: Any = out["_index"]
    assert index["warnings"]["hours_with_few_pairs"] == []


def test_run_protocol_writes_the_frozen_q2_zero_list(tmp_path: Path) -> None:
    """Review 2026-12-19 M-2: the frozen list of q2 = 0 series (with max_p_change, threshold and
    borderline flags) is in horario_actividad.json and summarised in _index.json."""
    db = tmp_path / "db.sqlite"
    _build_db(db)
    res = _run(db, tmp_path / "out", _last_pub())
    block = res["horario_actividad"]["q2_zero_series_frozen"]  # type: ignore[index]
    assert block["threshold"] == 0.32
    assert "not recomputed" in block["freeze_rule"]
    summary = res["_index"]["q2_zero_series_frozen"]  # type: ignore[index]
    assert summary == {
        "section_guids": block["section_guids"],
        "borderline_series": block["borderline_series"],
        "threshold": 0.32,
        "max_p_change_by_series": {
            r["section_guid"]: r["max_p_change"] for r in block["series"]
        },
    }


def test_run_protocol_manifest_lists_every_group(tmp_path: Path) -> None:
    """The directory manifest (D-023) lists every group written in the pass, once, sorted, and
    agrees with ``_index.json`` (guardian-publico 2026-12-21: the last group used to overwrite)."""
    db = tmp_path / "db.sqlite"
    _build_db(db)
    out_dir = tmp_path / "out"
    out = _run(db, out_dir, _last_pub())
    group_files = sorted(p.stem for p in out_dir.glob("*.json") if p.stem not in {
        "_index", "manifest"
    })
    manifest_groups = out["manifest"]["groups"]  # type: ignore[index]
    assert manifest_groups == group_files
    assert manifest_groups == out["_index"]["groups"]  # type: ignore[index]
    assert {"demanda_horaria", "maximo_q4", "degradacion"} <= set(manifest_groups)
    assert out["degradacion"]["value"]["total"]["n_steps"] > 0  # type: ignore[index]
