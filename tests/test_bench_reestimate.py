"""D-035 5 (6e of the D-034 review): regenerate the replay extrapolations of the foundation bench
from the rows already measured, without rerunning any model and without reading the database.

``bench_foundation.py --reestimate`` rewrites only the derived field ``replay_estimates`` (13
development days, D-033), records the assumptions it used and writes a new D-023 manifest that
keeps the manifest of the measurement (database sha256 of the bench) under ``measurement_manifest``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from carpark.eval.manifest import MANIFEST_REQUIRED_FIELDS

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_bench() -> ModuleType:
    path = _REPO_ROOT / "experiments" / "perf" / "bench_foundation.py"
    spec = importlib.util.spec_from_file_location("_bench_foundation_reestimate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _row(
    model: str, variant: str, series: str, ms: float | None, ok: bool = True
) -> dict[str, Any]:
    return {
        "model": model, "variant": variant, "version": "1.0", "series": series,
        "ms_median": ms, "ms_p95": None if ms is None else 2 * ms, "rss_mb": 100.0, "ok": ok,
        "error": None if ok else "boom", "extra": {},
    }


def _write_measurement(out: Path) -> dict[str, Any]:
    rows = [
        _row("chronos_bolt", "tiny", "s1", 2.0),
        _row("chronos_bolt", "tiny", "s2", 4.0),
        _row("chronos_bolt", "tiny", "s3", 3.0),
        _row("moirai", "small", "s1", None, ok=False),
    ]
    payload = {
        "built_utc": "2026-12-07T09:17:22+00:00", "dry_run": False, "horizon_steps": 12,
        "n_series": 3, "series": ["s1", "s2", "s3"], "rows": rows,
        "replay_estimates": {"chronos_bolt:tiny": {"replay_dev_minutes": -1.0}},  # stale (14 days)
    }
    out.mkdir(parents=True)
    (out / "foundation.json").write_text(json.dumps(payload), encoding="utf-8")
    manifest = {"database_sha256": "abc", "until_utc": "2026-12-07T00:00:00+00:00",
                "until_source": "today_midnight_utc", "carpark_commit": "957ffab",
                "seeds": {"bench": 20261207}}
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return payload


def test_reestimate_uses_thirteen_days_and_keeps_the_rows(tmp_path: Path) -> None:
    bench = _load_bench()
    out = tmp_path / "perf"
    before = _write_measurement(out)
    sha_before = hashlib.sha256((out / "foundation.json").read_bytes()).hexdigest()
    assert bench.main(["--reestimate", "--out", str(out), "--db", str(tmp_path / "none")]) == 0

    after = json.loads((out / "foundation.json").read_text(encoding="utf-8"))
    assert after["rows"] == before["rows"]
    assert after["built_utc"] == before["built_utc"]  # the measurement is not redone
    assumptions = after["replay_assumptions"]
    assert assumptions["dev_days"] == 13
    assert assumptions["proto_a_days"] == 72
    assert assumptions["steps_per_day"] == 288
    n = assumptions["n_series"]
    assert n == 23
    est = after["replay_estimates"]
    assert set(est) == {"chronos_bolt:tiny"}  # failed rows do not enter
    med = 3.0  # sum of the per-series medians (9) over 3 series = 3 per series
    assert est["chronos_bolt:tiny"]["ms_median_series"] == med
    assert est["chronos_bolt:tiny"]["replay_dev_minutes"] == pytest.approx(
        med * 288 * n * 13 / 60000
    )
    assert est["chronos_bolt:tiny"]["replay_proto_a_minutes"] == pytest.approx(
        med * 288 * n * 72 / 60000
    )
    assert est["chronos_bolt:tiny"]["replay_dev_minutes_per_series"] == pytest.approx(
        med * 288 * 13 / 60000
    )
    assert after["reestimated_from_sha256"] == sha_before


def test_reestimate_is_deterministic_and_writes_a_manifest(tmp_path: Path) -> None:
    bench = _load_bench()
    out = tmp_path / "perf"
    _write_measurement(out)
    bench.main(["--reestimate", "--out", str(out)])
    first = json.loads((out / "foundation.json").read_text(encoding="utf-8"))
    bench.main(["--reestimate", "--out", str(out)])
    second = json.loads((out / "foundation.json").read_text(encoding="utf-8"))
    assert first["replay_estimates"] == second["replay_estimates"]

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert all(f in manifest for f in MANIFEST_REQUIRED_FIELDS)
    assert manifest["generator"] == "bench_foundation --reestimate"
    assert manifest["database_sha256"] is None  # the re-estimate does not read the database
    assert manifest["measurement_manifest"]["database_sha256"] == "abc"
    assert manifest["until_utc"] == "2026-12-07T00:00:00+00:00"
    assert manifest["until_source"] == "measurement_manifest:today_midnight_utc"  # m-6


def test_reestimate_refuses_a_missing_measurement(tmp_path: Path) -> None:
    bench = _load_bench()
    with pytest.raises(SystemExit):
        bench.main(["--reestimate", "--out", str(tmp_path / "nothing")])
