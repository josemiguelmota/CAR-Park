"""D-037 3, 4, 8 and m-6 in the foundation bench (spec §9 cost; D-023 manifest).

* Moirai leaves the study (cut plan item 4): not in the model list, declared as dropped.
* Chronos-2 is ``amazon/chronos-2``; Chronos-Bolt is only a declared live alternative and never
  carries the ``chronos2`` label.
* The compute verdict is split: clean replay, degradation benchmark (20 single + 6 combined
  perturbed inputs per origin, one origin per hour), grid (R, U, q-bar and D precomputed once per
  H) and live (pending).
* m-6: the extrapolation sums the per-series medians (``sequential_step_ms``); the perf extras are
  declared outside the lock.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from carpark.degrade.origins import STEPS_PER_ORIGIN
from carpark.protocol.niveles_benchmark import COMBINED_FAULTS

_PERF = Path(__file__).resolve().parents[1] / "experiments" / "perf"


def _load(name: str) -> ModuleType:
    if str(_PERF) not in sys.path:
        sys.path.insert(0, str(_PERF))
    spec = importlib.util.spec_from_file_location(f"_test_d037_{name}", _PERF / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_SUMMARIES: dict[str, dict[str, Any]] = {
    "chronos2:amazon/chronos-2": {
        "ok": True, "ms_median_series": 50.0, "sequential_step_ms": 1200.0,
        "batch_step_ms": 2000.0,
    },
    "timesfm:google/timesfm-3.0-pytorch": {
        "ok": True, "ms_median_series": 100.0, "sequential_step_ms": 2400.0,
        "batch_step_ms": 1000.0,
    },
    "chronos_bolt:amazon/chronos-bolt-small": {
        "ok": True, "ms_median_series": 10.0, "sequential_step_ms": 240.0,
        "batch_step_ms": 300.0,
    },
    "moirai:Salesforce/moirai-1.1-R-small": {
        "ok": False, "ms_median_series": None, "sequential_step_ms": None,
        "batch_step_ms": None,
    },
}


# ---------------------------------------------------------------------------- models
def test_moirai_is_dropped_and_declared() -> None:
    fm = _load("_foundation_models")
    assert all(m["family"] != "moirai" for m in fm.MODELS)
    assert "moirai" not in fm.WORKER_FAMILIES
    assert "cut plan item 4" in fm.DROPPED_MODELS["moirai"]
    assert "D-037" in fm.DROPPED_MODELS["moirai"]


def test_chronos2_label_is_only_chronos_2_and_bolt_is_a_live_alternative() -> None:
    fm = _load("_foundation_models")
    for m in fm.MODELS:
        if "bolt" in m["variant"]:
            assert m["family"] == "chronos_bolt"
        if m["family"] == "chronos2":
            assert m["variant"] == "amazon/chronos-2"
    assert fm.MODEL_ROLES["chronos2"].startswith("study")
    assert fm.MODEL_ROLES["timesfm"].startswith("study")
    assert fm.MODEL_ROLES["chronos_bolt"].startswith("live alternative")
    assert set(fm.STUDY_FAMILIES) == {"chronos2", "timesfm"}


def test_pyproject_has_no_moirai_extra() -> None:
    text = (_PERF.parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert "perf-moirai" not in text and "uni2ts" not in text


# ---------------------------------------------------------------------------- m-6
def test_replay_extrapolation_sums_the_per_series_medians() -> None:
    bench = _load("bench_foundation")
    est = bench.replay_estimates(_SUMMARIES, n_series_measured=23)
    e = est["chronos2:amazon/chronos-2"]
    assert e["replay_dev_minutes"] == pytest.approx(1200.0 * 288 * 13 / 60000)
    assert e["replay_proto_a_minutes"] == pytest.approx(1200.0 * 288 * 72 / 60000)
    # Fewer measured series: scaled to the 23 of the extrapolation.
    half = bench.replay_estimates(_SUMMARIES, n_series_measured=12)
    assert half["chronos2:amazon/chronos-2"]["replay_dev_minutes"] == pytest.approx(
        1200.0 * 23 / 12 * 288 * 13 / 60000
    )
    assert "moirai:Salesforce/moirai-1.1-R-small" not in est


def test_assumptions_declare_extrapolation_dropped_models_and_roles() -> None:
    bench = _load("bench_foundation")
    a = bench._assumptions()
    assert "sequential_step_ms" in a["extrapolation"]
    assert "cut plan item 4" in a["models_dropped"]["moirai"]
    assert a["perf_env_outside_lock"] is True
    assert a["model_roles"]["chronos_bolt"].startswith("live alternative")


# ---------------------------------------------------------------------------- verdict
def test_verdict_is_split_in_four_blocks() -> None:
    bench = _load("bench_foundation")
    v = bench.compute_verdict(_SUMMARIES, n_series_measured=23, us_per_update=10.0)
    assert set(v) >= {"replay_clean", "degradation_benchmark", "grid", "live"}
    study = {"chronos2:amazon/chronos-2", "timesfm:google/timesfm-3.0-pytorch"}
    assert set(v["replay_clean"]["per_model"]) == study  # Bolt and Moirai are not study models
    assert v["live"]["status"] == "pending"


def test_degradation_benchmark_cost_uses_the_origins_and_the_inputs() -> None:
    bench = _load("bench_foundation")
    v = bench.compute_verdict(_SUMMARIES, n_series_measured=23, us_per_update=10.0)
    b = v["degradation_benchmark"]
    assert b["perturbed_inputs_per_origin"] == 20 + len(COMBINED_FAULTS) == 26
    assert b["origins_per_series_per_day"] == 288 // STEPS_PER_ORIGIN == 24
    c2 = b["per_model"]["chronos2:amazon/chronos-2"]
    calls_per_day = 26 * 24
    assert c2["dev_hours_sequential"] == pytest.approx(1200.0 * calls_per_day * 13 / 3.6e6)
    assert c2["dev_hours_batched"] == pytest.approx(2000.0 * calls_per_day * 13 / 3.6e6)
    assert c2["ordinary_hours_sequential"] == pytest.approx(1200.0 * calls_per_day * 72 / 3.6e6)
    tot = b["study_models_total_hours"]
    t = v["degradation_benchmark"]["per_model"]["timesfm:google/timesfm-3.0-pytorch"]
    assert tot["dev_best_of_each"] == pytest.approx(
        min(c2["dev_hours_sequential"], c2["dev_hours_batched"])
        + min(t["dev_hours_sequential"], t["dev_hours_batched"])
    )
    assert "clean" in b["note"]


def test_grid_declares_the_precompute_assumption() -> None:
    bench = _load("bench_foundation")
    v = bench.compute_verdict(_SUMMARIES, n_series_measured=23, us_per_update=10.0)
    g = v["grid"]
    assert "precomputed once per H" in g["assumption"]
    assert g["hours"] == pytest.approx(bench.grid_estimate(10.0)["hours"])


def _write_measurement(out: Path) -> None:
    rows = [
        {"model": "chronos2", "variant": "amazon/chronos-2", "version": "1", "series": s,
         "ms_median": ms, "ms_p95": ms, "rss_peak_mb": 1.0, "ok": True, "error": None, "extra": {}}
        for s, ms in (("a", 2.0), ("b", 4.0))
    ]
    payload = {"built_utc": "2026-12-14T00:00:00+00:00", "n_series": 2, "series": ["a", "b"],
               "rows": rows, "selector_proxy_us_per_update": 10.0}
    out.mkdir(parents=True)
    (out / "foundation.json").write_text(json.dumps(payload), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({
        "database_sha256": "abc", "until_utc": "2026-12-12T07:45:01+00:00", "until_source": "cli",
        "carpark_commit": "x", "seeds": {"bench": 1},
    }), encoding="utf-8")


def test_reestimate_writes_the_verdict_and_the_lock_flag(tmp_path: Path) -> None:
    bench = _load("bench_foundation")
    out = tmp_path / "perf"
    _write_measurement(out)
    assert bench.main(["--reestimate", "--out", str(out)]) == 0
    after = json.loads((out / "foundation.json").read_text(encoding="utf-8"))
    assert after["perf_env_outside_lock"] is True
    assert set(after["verdict"]) >= {"replay_clean", "degradation_benchmark", "grid", "live"}
    est = after["replay_estimates"]["chronos2:amazon/chronos-2"]
    assert est["replay_dev_minutes"] == pytest.approx((2.0 + 4.0) * 23 / 2 * 288 * 13 / 60000)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["perf_env_outside_lock"] is True
    assert "cut plan item 4" in manifest["models_dropped"]["moirai"]
