"""Live-service memory on the development machine (coordinator request, 2026-12-14).

``bench_live_step.py --groups`` loads several foundation models in ONE process (as the live service
would) and measures, per phase (import torch, load of each model, warm-up, one live step), the
current RSS and the peak RSS so far, plus the latency of one step of every series. Only the pure
helpers are tested here (no model is run).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

_PERF = Path(__file__).resolve().parents[1] / "experiments" / "perf"


def _load(name: str) -> ModuleType:
    if str(_PERF) not in sys.path:
        sys.path.insert(0, str(_PERF))
    spec = importlib.util.spec_from_file_location(f"_test_mem_{name}", _PERF / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_groups_are_parsed_against_the_catalogue() -> None:
    live = _load("bench_live_step")
    groups = live.parse_groups(["amazon/chronos-2", "amazon/chronos-2,google/timesfm-3.0-pytorch"])
    assert groups == [
        [("chronos2", "amazon/chronos-2")],
        [("chronos2", "amazon/chronos-2"), ("timesfm", "google/timesfm-3.0-pytorch")],
    ]
    with pytest.raises(ValueError, match="unknown"):
        live.parse_groups(["Salesforce/moirai-1.1-R-small"])
    with pytest.raises(ValueError, match="twice"):
        live.parse_groups(["amazon/chronos-2,amazon/chronos-2"])


def test_group_summary_phases_and_step() -> None:
    fm = _load("_foundation_models")
    payload = {
        "ok": True, "torch_version": "2.x", "torch_threads": 4,
        "versions": {"chronos2:amazon/chronos-2": "1"},
        "phases": [
            {"phase": "start", "rss_now_mb": 50.0, "rss_peak_mb": 50.0},
            {"phase": "import_torch", "rss_now_mb": 200.0, "rss_peak_mb": 210.0},
            {"phase": "load:chronos2:amazon/chronos-2", "rss_now_mb": 500.0, "rss_peak_mb": 520.0},
            {"phase": "live_step", "rss_now_mb": 700.0, "rss_peak_mb": 900.0},
        ],
        "step_sequential_ms": [3000.0, 1000.0, 2000.0],
        "step_batched_ms": [500.0, 700.0, 600.0],
        "per_model_sequential_ms": {"chronos2:amazon/chronos-2": [3000.0, 1000.0, 2000.0]},
        "per_model_batched_ms": {"chronos2:amazon/chronos-2": [500.0, 700.0, 600.0]},
        "rss_peak_mb": 900.0,
    }
    s = fm.summarise_group(payload)
    assert s["rss_peak_mb"] == 900.0
    assert s["step_sequential_ms_median"] == 2000.0
    assert s["step_batched_ms_median"] == 600.0
    assert s["phase_increments_mb"]["import_torch"] == pytest.approx(150.0)
    assert s["phase_increments_mb"]["load:chronos2:amazon/chronos-2"] == pytest.approx(300.0)
    assert s["per_model_step_ms_median"]["chronos2:amazon/chronos-2"] == {
        "sequential": 2000.0, "batched": 600.0,
    }
    assert s["torch_version"] == "2.x" and s["torch_threads"] == 4
    failed = fm.summarise_group({"ok": False, "error": "boom", "rss_peak_mb": 10.0})
    assert failed["ok"] is False and failed["step_sequential_ms_median"] is None


def test_current_rss_is_a_positive_number_or_none() -> None:
    fm = _load("_foundation_models")
    now = fm.current_rss_mb()
    assert now is None or now > 0.0
