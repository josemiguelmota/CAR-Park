"""Shared runner of the zero-shot foundation forecasters for the perf benches (spec §9, D-036 5).

Models (D-037 4, 8): the study's foundation models are Chronos-2 (``amazon/chronos-2``) and
TimesFM 3.0. Chronos-Bolt is measured only as a declared alternative for the live service and
never carries the Chronos-2 label. Moirai left the study (cut plan item 4; see
:data:`DROPPED_MODELS`).

Each (family, variant) is loaded and timed in its own spawned process (:func:`run_isolated`), so
the peak RSS of the worker (``resource.getrusage(RUSAGE_SELF).ru_maxrss``, taken at the end of
the worker: the high-water mark over loading AND inference) belongs to that model alone. Per
series, one untimed warm-up call, then ``repeats`` timed calls of one forecast at ``horizon`` steps
(all quantiles the model returns natively); then ``repeats`` timed calls of one BATCHED forecast of
every series at once. Latency uses ``time.perf_counter_ns`` (monotonic).

Context: :data:`CONTEXT_STEPS` = 2048 (the replay cap). Horizon: :data:`HORIZON_STEPS` = the
largest admitted horizon (120 min = 24 steps, D-031): one call yields every horizon 3, 6, 12, 24.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import resource
import statistics
import sys
import time
from collections.abc import Callable
from typing import Any

from carpark.data.periods import ALLOWED_HORIZONS_MIN, validate_horizon_config

STEP_MIN = 5
CONTEXT_STEPS = 2048  # D-036 5: the maximum context of the replay
HORIZON_STEPS = max(ALLOWED_HORIZONS_MIN) // STEP_MIN  # 120 min -> 24 steps
SEED = 20261207
REPEATS = 3

# fmt: off
MODELS: list[dict[str, str]] = [
    {"family": "chronos_bolt", "variant": "amazon/chronos-bolt-tiny"},
    {"family": "chronos_bolt", "variant": "amazon/chronos-bolt-small"},
    {"family": "chronos2",     "variant": "amazon/chronos-2"},
    {"family": "timesfm",      "variant": "google/timesfm-3.0-pytorch"},
]
# fmt: on

# D-037 4: role of each family in the study.
MODEL_ROLES: dict[str, str] = {
    "chronos2": "study: replay, degradation benchmark and live (amazon/chronos-2, D-037 4)",
    "timesfm": "study: replay, degradation benchmark and live (TimesFM 3.0, D-037 8)",
    "chronos_bolt": (
        "live alternative only, declared, if the live machine cannot run Chronos-2; never "
        "reported under the Chronos-2 name (D-037 4)"
    ),
}
STUDY_FAMILIES: tuple[str, ...] = ("chronos2", "timesfm")
# D-037 8: models of the spec's table that are not run.
DROPPED_MODELS: dict[str, str] = {
    "moirai": (
        "dropped per cut plan item 4, D-037 8 (never installed nor measured; CC-BY-NC licence); "
        "declared in the protocol"
    ),
}


def fill_context(ys: list[float], n: int) -> list[float]:
    """Last ``n`` values; if fewer, prepend earlier copies of the series' own real history.

    The latency of these encoders depends on the context length, not on the values, so a short
    series is completed by tiling its real history (``ys * k``, last ``n`` kept): the most recent
    values stay the real ones, in order. Raises on an empty series.
    """
    if not ys:
        raise ValueError("cannot fill the context of an empty series")
    if len(ys) >= n:
        return list(ys[-n:])
    reps = math.ceil(n / len(ys))
    return (list(ys) * reps)[-n:]


def rss_mb() -> float:
    """Peak resident set size of this process so far, in MiB (macOS: bytes; Linux: KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return ru / (1024 * 1024) if sys.platform == "darwin" else ru / 1024


def model_revision(variant: str) -> str | None:
    """Commit hash of the locally cached Hugging Face snapshot of ``variant`` (None if absent)."""
    try:
        from huggingface_hub import snapshot_download

        path = snapshot_download(variant, local_files_only=True)
    except Exception:
        return None
    return os.path.basename(os.path.normpath(path))


def _fmt_exc(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}".splitlines()[0][:400]


# ---------------------------------------------------------------------------- model loaders
Predict = Callable[[list[list[float]]], Any]


def _load_chronos(variant: str, horizon: int) -> tuple[Predict, str | None]:
    import torch
    from chronos import BaseChronosPipeline  # type: ignore[import-not-found]

    pipe = BaseChronosPipeline.from_pretrained(variant, device_map="cpu", torch_dtype=torch.float32)
    version = getattr(__import__("chronos"), "__version__", None)
    if version is None:
        from importlib.metadata import version as _v

        version = _v("chronos-forecasting")

    def predict(batch: list[list[float]]) -> Any:
        with torch.no_grad():
            return pipe.predict(
                [torch.tensor(ys, dtype=torch.float32) for ys in batch], prediction_length=horizon
            )

    return predict, version


def _load_timesfm(variant: str, horizon: int) -> tuple[Predict, str | None]:
    import numpy as np
    import timesfm  # type: ignore[import-not-found]
    import torch

    forecaster = timesfm.TimesFM3Forecaster.from_pretrained(variant, device="cpu")
    from importlib.metadata import version as _v

    version = _v("timesfm")

    def predict(batch: list[list[float]]) -> Any:
        ctxs = [np.asarray(ys, dtype=np.float32) for ys in batch]
        with torch.no_grad():
            if len(ctxs) == 1:
                return forecaster.predict(context=ctxs[0], horizon=horizon, return_quantiles=True)
            return list(forecaster.predict_batch(ctxs, horizon=horizon, return_quantiles=True))

    return predict, version


WORKER_FAMILIES: dict[str, Callable[[str, int], tuple[Predict, str | None]]] = {
    "chronos_bolt": _load_chronos,
    "chronos2": _load_chronos,
    "timesfm": _load_timesfm,
}


# ---------------------------------------------------------------------------- worker
def _worker(
    family: str, variant: str, series: dict[str, list[float]], horizon: int, repeats: int,
    threads: int, out_q: Any,
) -> None:
    try:
        import torch

        torch.manual_seed(SEED)
        torch.set_num_threads(threads)
        t0 = time.perf_counter()
        predict, version = WORKER_FAMILIES[family](variant, horizon)
        load_s = time.perf_counter() - t0
        rss_after_load = rss_mb()
        guids = sorted(series)
        predict([series[guids[0]]])  # warm-up, untimed
        rows: list[dict[str, Any]] = []
        for guid in guids:
            lat: list[float] = []
            for _ in range(repeats):
                t1 = time.perf_counter_ns()
                predict([series[guid]])
                lat.append((time.perf_counter_ns() - t1) / 1e6)
            rows.append({"series": guid, "ms": lat})
        batch_ms: list[float] = []
        batch = [series[g] for g in guids]
        for _ in range(repeats):
            t1 = time.perf_counter_ns()
            predict(batch)
            batch_ms.append((time.perf_counter_ns() - t1) / 1e6)
        out_q.put({
            "ok": True, "version": version, "rows": rows, "batch_ms": batch_ms,
            "load_s": load_s, "rss_after_load_mb": rss_after_load, "rss_peak_mb": rss_mb(),
            "torch_threads": threads,
        })
    except Exception as exc:  # pragma: no cover - environment-dependent
        out_q.put({"ok": False, "error": _fmt_exc(exc), "rss_peak_mb": rss_mb()})


def default_threads() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


def run_isolated(
    family: str, variant: str, series: dict[str, list[float]], *, horizon: int = HORIZON_STEPS,
    repeats: int = REPEATS, threads: int | None = None, timeout_s: float = 1800.0,
) -> dict[str, Any]:
    """Run one (family, variant) in a fresh spawned process and return its payload."""
    validate_horizon_config(horizon * STEP_MIN, source="horizon")  # D-031
    ctx = mp.get_context("spawn")
    q: Any = ctx.Queue()
    p = ctx.Process(
        target=_worker,
        args=(family, variant, series, horizon, repeats, threads or default_threads(), q),
    )
    p.start()
    try:
        payload: dict[str, Any] = q.get(timeout=timeout_s)
    except Exception:
        payload = {"ok": False, "error": f"no result within {timeout_s:.0f}s", "rss_peak_mb": None}
    p.join(10)
    if p.is_alive():
        p.terminate()
        p.join(5)
    payload["revision"] = model_revision(variant)
    return payload


def summarise(payload: dict[str, Any]) -> dict[str, Any]:
    """Per-model summary: medians per series, the 23-series step cost (sequential and batched)."""
    if not payload.get("ok"):
        return {
            "ok": False, "error": payload.get("error"), "version": None,
            "revision": payload.get("revision"), "ms_median_series": None, "ms_p95_series": None,
            "sequential_step_ms": None, "batch_step_ms": None,
            "rss_peak_mb": payload.get("rss_peak_mb"), "rss_after_load_mb": None, "load_s": None,
        }
    medians = [statistics.median(r["ms"]) for r in payload["rows"] if r["ms"]]
    ordered = sorted(medians)
    return {
        "ok": True, "error": None, "version": payload.get("version"),
        "revision": payload.get("revision"),
        "ms_median_series": statistics.median(medians),
        "ms_p95_series": ordered[max(0, round(0.95 * (len(ordered) - 1)))],
        "sequential_step_ms": sum(medians),
        "batch_step_ms": statistics.median(payload["batch_ms"]),
        "rss_peak_mb": payload.get("rss_peak_mb"),
        "rss_after_load_mb": payload.get("rss_after_load_mb"),
        "load_s": payload.get("load_s"),
        "torch_threads": payload.get("torch_threads"),
    }


# ---------------------------------------------------------------------------- live memory
def current_rss_mb() -> float | None:
    """Current resident set size of this process in MiB (``ps -o rss``, KiB on macOS and Linux)."""
    import subprocess

    try:
        out = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
        return int(out) / 1024 if out else None
    except Exception:
        return None


def _group_worker(
    specs: list[tuple[str, str]], series: dict[str, list[float]], horizon: int, repeats: int,
    threads: int, out_q: Any,
) -> None:
    """Load every model of ``specs`` in THIS process and time ``repeats`` live steps.

    A live step = one forecast per series for every model (sequential: one call per series and
    model; batched: one call per model with all the series). Phases record the current RSS and
    the peak RSS so far (``ru_maxrss``, a high-water mark).
    """
    phases: list[dict[str, Any]] = []

    def mark(name: str) -> None:
        phases.append({"phase": name, "rss_now_mb": current_rss_mb(), "rss_peak_mb": rss_mb()})

    try:
        mark("start")
        import torch

        torch.manual_seed(SEED)
        torch.set_num_threads(threads)
        mark("import_torch")
        predictors: dict[str, Predict] = {}
        versions: dict[str, str | None] = {}
        for family, variant in specs:
            key = f"{family}:{variant}"
            predictors[key], versions[key] = WORKER_FAMILIES[family](variant, horizon)
            mark(f"load:{key}")
        guids = sorted(series)
        batch = [series[g] for g in guids]
        for key, predict in predictors.items():
            predict([series[guids[0]]])  # warm-up, untimed
            mark(f"warmup:{key}")
        step_seq: list[float] = []
        step_bat: list[float] = []
        per_seq: dict[str, list[float]] = {k: [] for k in predictors}
        per_bat: dict[str, list[float]] = {k: [] for k in predictors}
        for _ in range(repeats):
            t_step = time.perf_counter_ns()
            for key, predict in predictors.items():
                t1 = time.perf_counter_ns()
                for g in guids:
                    predict([series[g]])
                per_seq[key].append((time.perf_counter_ns() - t1) / 1e6)
            step_seq.append((time.perf_counter_ns() - t_step) / 1e6)
            t_step = time.perf_counter_ns()
            for key, predict in predictors.items():
                t1 = time.perf_counter_ns()
                predict(batch)
                per_bat[key].append((time.perf_counter_ns() - t1) / 1e6)
            step_bat.append((time.perf_counter_ns() - t_step) / 1e6)
        mark("live_step")
        out_q.put({
            "ok": True, "phases": phases, "versions": versions,
            "torch_version": torch.__version__, "torch_threads": threads,
            "step_sequential_ms": step_seq, "step_batched_ms": step_bat,
            "per_model_sequential_ms": per_seq, "per_model_batched_ms": per_bat,
            "rss_peak_mb": rss_mb(),
        })
    except Exception as exc:  # pragma: no cover - environment-dependent
        out_q.put({"ok": False, "error": _fmt_exc(exc), "phases": phases, "rss_peak_mb": rss_mb()})


def _baseline_worker(out_q: Any) -> None:
    """Floor of a live process WITHOUT foundation models: numpy, pandas and carpark imported."""
    phases: list[dict[str, Any]] = []
    phases.append({"phase": "start", "rss_now_mb": current_rss_mb(), "rss_peak_mb": rss_mb()})
    import numpy  # noqa: F401
    import pandas  # noqa: F401

    import carpark.models.quantiles
    import carpark.quality.detectors
    import carpark.selector.baselines  # noqa: F401

    phases.append({"phase": "imports", "rss_now_mb": current_rss_mb(), "rss_peak_mb": rss_mb()})
    out_q.put({"ok": True, "phases": phases, "rss_peak_mb": rss_mb()})


def _run_spawned(target: Callable[..., None], args: tuple[Any, ...], timeout_s: float) -> Any:
    ctx = mp.get_context("spawn")
    q: Any = ctx.Queue()
    p = ctx.Process(target=target, args=(*args, q))
    p.start()
    try:
        payload = q.get(timeout=timeout_s)
    except Exception:
        payload = {"ok": False, "error": f"no result within {timeout_s:.0f}s", "rss_peak_mb": None}
    p.join(10)
    if p.is_alive():
        p.terminate()
        p.join(5)
    return payload


def run_group_isolated(
    specs: list[tuple[str, str]], series: dict[str, list[float]], *,
    horizon: int = HORIZON_STEPS, repeats: int = REPEATS, threads: int | None = None,
    timeout_s: float = 3600.0,
) -> dict[str, Any]:
    """Load the models of ``specs`` together in one fresh spawned process and time live steps."""
    validate_horizon_config(horizon * STEP_MIN, source="horizon")  # D-031
    payload: dict[str, Any] = _run_spawned(
        _group_worker, (specs, series, horizon, repeats, threads or default_threads()), timeout_s
    )
    payload["revisions"] = {f"{f}:{v}": model_revision(v) for f, v in specs}
    return payload


def run_baseline_isolated(timeout_s: float = 600.0) -> dict[str, Any]:
    """RSS floor of a process with the non-foundation stack imported (no torch)."""
    payload: dict[str, Any] = _run_spawned(_baseline_worker, (), timeout_s)
    return payload


def summarise_group(payload: dict[str, Any]) -> dict[str, Any]:
    """Peak RSS, RSS increment per phase and median step latency of one group run."""
    phases = payload.get("phases") or []
    increments: dict[str, float | None] = {}
    prev: float | None = None
    for ph in phases:
        now = ph.get("rss_now_mb")
        increments[ph["phase"]] = None if now is None or prev is None else now - prev
        prev = now if now is not None else prev
    ok = bool(payload.get("ok"))

    def med(xs: list[float] | None) -> float | None:
        return statistics.median(xs) if ok and xs else None

    return {
        "ok": ok, "error": payload.get("error"),
        "rss_peak_mb": payload.get("rss_peak_mb"),
        "phases": phases,
        "phase_increments_mb": increments,
        "step_sequential_ms_median": med(payload.get("step_sequential_ms")),
        "step_batched_ms_median": med(payload.get("step_batched_ms")),
        "per_model_step_ms_median": {
            k: {"sequential": med(v), "batched": med(payload["per_model_batched_ms"][k])}
            for k, v in (payload.get("per_model_sequential_ms") or {}).items()
        } if ok else {},
        "torch_version": payload.get("torch_version"),
        "torch_threads": payload.get("torch_threads"),
        "versions": payload.get("versions"),
        "revisions": payload.get("revisions"),
    }
