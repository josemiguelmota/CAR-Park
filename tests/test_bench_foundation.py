"""D-036 5: foundation bench at context 2048 and the maximum replay horizon; live-step bench.

* ``bench_foundation.py`` (real series, development machine): context 2048 steps (the replay cap),
  horizon = the largest admitted horizon (120 min = 24 steps); a series shorter than 2048 steps is
  completed by tiling its own real history (latency depends on the length, not on the values) and
  the fill is recorded; peak RSS of each model's worker is captured (backlog bug).
* ``bench_live_step.py`` (any machine, e.g. the live server): synthetic series of length 2048, no
  database, everything from arguments; reports per model whether one 5-min step (23 series) fits
  in the emission budget (emission offset minus data-ready time, D-030) and the slack.
No model is run here: only the pure helpers are tested.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import pytest

from carpark.data.periods import ALLOWED_HORIZONS_MIN

_PERF = Path(__file__).resolve().parents[1] / "experiments" / "perf"


def _load(name: str) -> ModuleType:
    if str(_PERF) not in sys.path:
        sys.path.insert(0, str(_PERF))
    spec = importlib.util.spec_from_file_location(f"_test_{name}", _PERF / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------
def test_context_and_horizon_are_the_replay_maxima() -> None:
    fm = _load("_foundation_models")
    assert fm.CONTEXT_STEPS == 2048
    assert max(ALLOWED_HORIZONS_MIN) == 120
    assert fm.HORIZON_STEPS == 24


def test_fill_context_tiles_real_history_and_keeps_the_tail() -> None:
    fm = _load("_foundation_models")
    ys = [1.0, 2.0, 3.0]
    filled = fm.fill_context(ys, 7)
    assert filled == [3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0]
    assert filled[-3:] == ys  # the most recent values are the real ones, in order
    long = [float(i) for i in range(3000)]
    assert fm.fill_context(long, 2048) == long[-2048:]  # no fill when long enough
    exact = [float(i) for i in range(2048)]
    assert fm.fill_context(exact, 2048) == exact
    with pytest.raises(ValueError):
        fm.fill_context([], 2048)


def test_model_catalogue_has_the_spec_families() -> None:
    fm = _load("_foundation_models")
    variants = {(m["family"], m["variant"]) for m in fm.MODELS}
    assert ("chronos2", "amazon/chronos-2") in variants
    assert ("chronos_bolt", "amazon/chronos-bolt-tiny") in variants
    assert ("chronos_bolt", "amazon/chronos-bolt-small") in variants
    assert ("timesfm", "google/timesfm-3.0-pytorch") in variants
    assert set(fm.WORKER_FAMILIES) >= {m["family"] for m in fm.MODELS}


def test_summarise_payload_medians_and_rss() -> None:
    fm = _load("_foundation_models")
    payload = {
        "ok": True, "version": "1", "rss_peak_mb": 500.0, "rss_after_load_mb": 400.0,
        "load_s": 2.0,
        "rows": [{"series": "a", "ms": [1.0, 3.0, 2.0]}, {"series": "b", "ms": [4.0, 4.0, 5.0]}],
        "batch_ms": [10.0, 12.0, 11.0],
    }
    s = fm.summarise(payload)
    assert s["ms_median_series"] == 3.0  # median of the per-series medians (2, 4)
    assert s["sequential_step_ms"] == 6.0  # sum of the per-series medians
    assert s["batch_step_ms"] == 11.0
    assert s["rss_peak_mb"] == 500.0
    failed = fm.summarise({"ok": False, "error": "x", "rss_peak_mb": None})
    assert failed["ok"] is False and failed["sequential_step_ms"] is None


# --------------------------------------------------------------------------------------
# bench_foundation (development machine)
# --------------------------------------------------------------------------------------
def test_replay_estimates_use_the_measured_step_cost() -> None:
    bench = _load("bench_foundation")
    summaries = {
        "chronos2:amazon/chronos-2": {
            "ok": True, "ms_median_series": 50.0, "sequential_step_ms": 23 * 50.0,
            "batch_step_ms": 300.0,
        },
        "moirai:x": {"ok": False, "ms_median_series": None, "sequential_step_ms": None,
                     "batch_step_ms": None},
    }
    est = bench.replay_estimates(summaries, n_series_measured=23)
    assert set(est) == {"chronos2:amazon/chronos-2"}
    e = est["chronos2:amazon/chronos-2"]
    assert e["replay_dev_minutes"] == pytest.approx(50.0 * 288 * 23 * 13 / 60000)
    assert e["replay_proto_a_minutes"] == pytest.approx(50.0 * 288 * 23 * 72 / 60000)
    assert e["replay_dev_minutes_batched"] == pytest.approx(300.0 * 288 * 13 / 60000)
    assert e["replay_proto_a_minutes_batched"] == pytest.approx(300.0 * 288 * 72 / 60000)


def test_grid_estimate_scales_the_selector_proxy() -> None:
    bench = _load("bench_foundation")
    g = bench.grid_estimate(us_per_update=10.0)
    n_updates = 1296 * 72 * 288 * 23 * 4
    assert g["n_combinations"] == 1296
    assert g["updates"] == n_updates
    assert g["hours"] == pytest.approx(n_updates * 10.0 / 1e6 / 3600)


def test_reestimate_accepts_rows_with_the_old_rss_field() -> None:
    bench = _load("bench_foundation")
    old = {"model": "m", "variant": "v", "version": None, "series": "s", "ms_median": 1.0,
           "ms_p95": 1.0, "rss_mb": 10.0, "ok": True, "error": None, "extra": {}}
    row = bench.row_from_dict(old)
    assert row.rss_peak_mb == 10.0


# --------------------------------------------------------------------------------------
# bench_live_step (live server, synthetic data)
# --------------------------------------------------------------------------------------
def test_live_synthetic_series_are_deterministic_and_bounded() -> None:
    live = _load("bench_live_step")
    a = live.synthetic_series(23, 2048, seed=7)
    b = live.synthetic_series(23, 2048, seed=7)
    assert a == b
    assert len(a) == 23 and all(len(v) == 2048 for v in a.values())
    assert all(0.0 <= x <= 1.0 for v in a.values() for x in v)
    assert live.synthetic_series(23, 2048, seed=8) != a


def test_live_budget_and_slack() -> None:
    live = _load("bench_live_step")
    budget = live.compute_budget_s(emission_offset_s=90.0, data_ready_s=62.0)
    assert budget == 28.0
    assert live.fit(step_s=20.0, budget_s=budget) == {"fits": True, "slack_s": 8.0}
    assert live.fit(step_s=30.0, budget_s=budget) == {"fits": False, "slack_s": -2.0}
    assert live.fit(step_s=None, budget_s=budget) == {"fits": None, "slack_s": None}
    with pytest.raises(ValueError):
        live.compute_budget_s(emission_offset_s=60.0, data_ready_s=62.0)


def test_live_report_per_model_and_together() -> None:
    live = _load("bench_live_step")
    summaries = {
        "a": {"ok": True, "sequential_step_ms": 10_000.0, "batch_step_ms": 2_000.0,
              "rss_peak_mb": 400.0},
        "b": {"ok": True, "sequential_step_ms": 40_000.0, "batch_step_ms": 5_000.0,
              "rss_peak_mb": 2000.0},
        "c": {"ok": False, "sequential_step_ms": None, "batch_step_ms": None,
              "rss_peak_mb": None},
    }
    rep = live.report(summaries, budget_s=28.0)
    assert rep["per_model"]["a"]["sequential"] == {"fits": True, "slack_s": 18.0}
    assert rep["per_model"]["b"]["sequential"] == {"fits": False, "slack_s": -12.0}
    assert rep["per_model"]["b"]["batched"] == {"fits": True, "slack_s": 23.0}
    assert rep["per_model"]["c"]["sequential"] == {"fits": None, "slack_s": None}
    assert rep["fit_sequential"] == ["a"]
    assert rep["fit_batched"] == ["a", "b"]
    assert rep["all_ok_models_together"]["batched"] == {"fits": True, "slack_s": 21.0}
    assert rep["all_ok_models_together"]["sequential"]["fits"] is False
    assert rep["all_ok_models_together"]["rss_peak_sum_mb"] == 2400.0


def test_live_script_reads_no_database_and_has_no_fixed_paths() -> None:
    source = (_PERF / "bench_live_step.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = {
        (n.module or "") if isinstance(n, ast.ImportFrom) else a.name
        for n in ast.walk(tree) if isinstance(n, ast.Import | ast.ImportFrom)
        for a in n.names
    }
    forbidden = ("carpark.data.reader", "carpark.data.grid", "carpark.data.cut", "sqlite3")
    assert not any(m.startswith(forbidden) for m in imported)
    assert "CausalReader" not in source
    assert "CARPARK_DATA" not in source
    for const in (n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)):
        if isinstance(const, str):
            assert not const.startswith(("/Users", "/home", "/srv", "/opt")), const
    live = _load("bench_live_step")
    args = live.parse_args([])
    assert args.n_series == 23 and args.context == 2048 and args.horizon_steps == 24
    assert args.emission_offset_s == 90.0
    assert math.isclose(args.data_ready_s, 62.0)
