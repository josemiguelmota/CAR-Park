"""Shared runner of the zero-shot foundation forecasters for the perf benches (spec §9, D-036 5).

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
    {"family": "moirai",       "variant": "Salesforce/moirai-1.1-R-small"},
]
# fmt: on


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


def _load_moirai(variant: str, horizon: int) -> tuple[Predict, str | None]:
    import numpy as np
    import torch
    from uni2ts.model.moirai import MoiraiForecast, MoiraiModule  # type: ignore[import-not-found]

    module = MoiraiModule.from_pretrained(variant)
    version = getattr(__import__("uni2ts"), "__version__", None)

    def predict(batch: list[list[float]]) -> Any:
        ctx_len = len(batch[0])
        model = MoiraiForecast(
            module=module, prediction_length=horizon, context_length=ctx_len, patch_size="auto",
            num_samples=20, target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,
        )
        past = torch.tensor(np.asarray(batch, dtype=np.float32)).reshape(len(batch), ctx_len, 1)
        mask = torch.zeros(len(batch), ctx_len, 1, dtype=torch.bool)
        with torch.no_grad():
            return model(past_target=past, past_observed_target=~mask, past_is_pad=mask[..., 0])

    return predict, version


WORKER_FAMILIES: dict[str, Callable[[str, int], tuple[Predict, str | None]]] = {
    "chronos_bolt": _load_chronos,
    "chronos2": _load_chronos,
    "timesfm": _load_timesfm,
    "moirai": _load_moirai,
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
