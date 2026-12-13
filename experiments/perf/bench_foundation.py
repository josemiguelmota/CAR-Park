"""CPU bench of foundation forecasters on the 23 Jerez series (spec §9, D-023).

Measures per-step latency (``time.perf_counter_ns``, monotonic) and peak RSS
(``resource.getrusage(RUSAGE_SELF).ru_maxrss``) for a one-shot, zero-shot forecast at horizon
60 min (12 steps of 5 min) over each of the 23 sections. Each (model, variant) runs in its own
``multiprocessing.Process`` so the reported RSS is the peak of that worker alone and not
contaminated by other models' weights.

Results are written to ``results/perf/foundation.json`` together with a D-023 ``manifest.json``.
The script is tolerant: if a model is not installed, requires a GPU, or OOMs, the row is kept
with ``ok=False`` and the error message, and the run goes on.

``--reestimate`` (D-035 5) recomputes only the derived ``replay_estimates`` from the rows already
in ``foundation.json`` (no model call, no database read) and writes a new manifest that keeps the
measurement's manifest under ``measurement_manifest``.

The bench is read-only on the database (through :class:`carpark.data.CausalReader`), respects the
embargo (``t <= today``), and never trains or fine-tunes. Context length is capped at the number
of 5-min steps available in the development window (currently ~1 day of data).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import resource
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from carpark.data.grid import GRID_STEP, build_series_steps
from carpark.data.periods import validate_horizon_config
from carpark.data.reader import CausalReader
from carpark.eval.manifest import write_manifest

HORIZON_STEPS = 12  # 60 minutes at 5-min grid
MAX_CONTEXT_STEPS = 2048  # cap; takes whatever is available otherwise
SEED = 20261207
REPEATS = 3

# Replay extrapolation (D-033, D-035 5). N_SERIES_EXTRAPOLATION = 23, every published series, not
# the main-analysis subset: the bench measured all 23, the series excluded from the main analysis
# are still reported apart, and the subset is fixed by rule only on the 19-dic pass. The result is
# a conservative upper bound; ``replay_dev_minutes_per_series`` scales it to any other count.
STEPS_PER_DAY = 288
N_SERIES_EXTRAPOLATION = 23
DEV_DAYS = 13  # 2026-12-06 -> 2026-12-18 inclusive (D-033)
PROTO_A_DAYS = 72  # 2026-12-06 -> 2027-02-15 inclusive

# Variant catalogue. Keep the smallest CPU-friendly variant per family first.
# fmt: off
MODELS: list[dict[str, str]] = [
    {"family": "chronos2", "variant": "amazon/chronos-bolt-tiny"},
    {"family": "chronos2", "variant": "amazon/chronos-bolt-small"},
    {"family": "timesfm",  "variant": "google/timesfm-3.0-pytorch"},
    {"family": "moirai",   "variant": "Salesforce/moirai-1.1-R-small"},
]
# fmt: on


@dataclass
class Row:
    """One measurement row for the JSON output."""

    model: str
    variant: str
    version: str | None
    series: str
    ms_median: float | None
    ms_p95: float | None
    rss_mb: float | None
    ok: bool
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------- series I/O

def _collect_series(db_path: Path, until: datetime) -> dict[str, list[float]]:
    """Return ``{section_guid: last-N observed y values}`` from the causal reader."""
    out: dict[str, list[float]] = {}
    with CausalReader(db_path, final_eval=False) as reader:
        for guid in reader.section_guids():
            obs = reader.observations(guid, until)
            steps = build_series_steps(obs, until=until)
            ys = [float(s.y) for s in steps if s.y is not None]
            if len(ys) > MAX_CONTEXT_STEPS:
                ys = ys[-MAX_CONTEXT_STEPS:]
            out[guid] = ys
    return out


# ---------------------------------------------------------------------------- workers

def _p95(xs: list[float]) -> float:
    if not xs:
        return float("nan")
    k = max(0, round(0.95 * (len(xs) - 1)))
    return sorted(xs)[k]


def _worker_chronos(series: dict[str, list[float]], variant: str, out_q: mp.Queue) -> None:
    try:
        import numpy as np  # noqa: F401
        import torch
        from chronos import BaseChronosPipeline  # type: ignore[import-not-found]

        torch.manual_seed(SEED)
        torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
        pipe = BaseChronosPipeline.from_pretrained(
            variant, device_map="cpu", torch_dtype=torch.float32
        )
        version = getattr(
            __import__("chronos"), "__version__", None
        )
        rows: list[dict[str, Any]] = []
        for guid, ys in series.items():
            if len(ys) < HORIZON_STEPS:
                rows.append({"series": guid, "ms": [], "error": "too_short"})
                continue
            ctx = torch.tensor(ys, dtype=torch.float32)
            lat_ms: list[float] = []
            for _ in range(REPEATS):
                t0 = time.perf_counter_ns()
                _ = pipe.predict(ctx, prediction_length=HORIZON_STEPS)
                lat_ms.append((time.perf_counter_ns() - t0) / 1e6)
            rows.append({"series": guid, "ms": lat_ms})
        rss_mb = _rss_mb()
        out_q.put({"ok": True, "version": version, "rows": rows, "rss_mb": rss_mb})
    except Exception as exc:  # pragma: no cover - env-dependent
        out_q.put({"ok": False, "error": _fmt_exc(exc), "rss_mb": _rss_mb()})


def _worker_timesfm(series: dict[str, list[float]], variant: str, out_q: mp.Queue) -> None:
    try:
        import numpy as np
        import timesfm  # type: ignore[import-not-found]
        import torch

        torch.manual_seed(SEED)
        torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
        version = getattr(timesfm, "__version__", None) or "timesfm3"
        forecaster = timesfm.TimesFM3Forecaster.from_pretrained(variant, device="cpu")
        rows: list[dict[str, Any]] = []
        for guid, ys in series.items():
            if len(ys) < HORIZON_STEPS:
                rows.append({"series": guid, "ms": [], "error": "too_short"})
                continue
            ctx = np.asarray(ys, dtype=np.float32)
            lat_ms: list[float] = []
            for _ in range(REPEATS):
                t0 = time.perf_counter_ns()
                _ = forecaster.predict(context=ctx, horizon=HORIZON_STEPS)
                lat_ms.append((time.perf_counter_ns() - t0) / 1e6)
            rows.append({"series": guid, "ms": lat_ms})
        rss_mb = _rss_mb()
        out_q.put({"ok": True, "version": version, "rows": rows, "rss_mb": rss_mb})
    except Exception as exc:  # pragma: no cover - env-dependent
        out_q.put({"ok": False, "error": _fmt_exc(exc), "rss_mb": _rss_mb()})


def _worker_moirai(series: dict[str, list[float]], variant: str, out_q: mp.Queue) -> None:
    try:
        import numpy as np
        import torch
        from uni2ts.model.moirai import MoiraiForecast, MoiraiModule  # type: ignore[import-not-found]

        torch.manual_seed(SEED)
        torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
        version = getattr(
            __import__("uni2ts"), "__version__", None
        )
        module = MoiraiModule.from_pretrained(variant)
        rows: list[dict[str, Any]] = []
        for guid, ys in series.items():
            if len(ys) < HORIZON_STEPS:
                rows.append({"series": guid, "ms": [], "error": "too_short"})
                continue
            ctx_len = min(len(ys), 512)
            model = MoiraiForecast(
                module=module,
                prediction_length=HORIZON_STEPS,
                context_length=ctx_len,
                patch_size="auto",
                num_samples=20,
                target_dim=1,
                feat_dynamic_real_dim=0,
                past_feat_dynamic_real_dim=0,
            )
            past = torch.tensor(np.asarray(ys[-ctx_len:], dtype=np.float32)).reshape(1, ctx_len, 1)
            mask = torch.zeros(1, ctx_len, 1, dtype=torch.bool)
            lat_ms: list[float] = []
            for _ in range(REPEATS):
                t0 = time.perf_counter_ns()
                with torch.no_grad():
                    _ = model(
                        past_target=past,
                        past_observed_target=~mask,
                        past_is_pad=mask[..., 0],
                    )
                lat_ms.append((time.perf_counter_ns() - t0) / 1e6)
            rows.append({"series": guid, "ms": lat_ms})
        rss_mb = _rss_mb()
        out_q.put({"ok": True, "version": version, "rows": rows, "rss_mb": rss_mb})
    except Exception as exc:  # pragma: no cover - env-dependent
        out_q.put({"ok": False, "error": _fmt_exc(exc), "rss_mb": _rss_mb()})


WORKERS = {
    "chronos2": _worker_chronos,
    "timesfm": _worker_timesfm,
    "moirai": _worker_moirai,
}


def _rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports KiB.
    if sys.platform == "darwin":
        return ru / (1024 * 1024)
    return ru / 1024


def _fmt_exc(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}".splitlines()[0][:400]


# ---------------------------------------------------------------------------- bench driver

def _run_one(
    family: str, variant: str, series: dict[str, list[float]], timeout_s: float
) -> dict[str, Any]:
    """Run one (family, variant) in a fresh process; return the worker payload."""
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    worker = WORKERS[family]
    p = ctx.Process(target=worker, args=(series, variant, q))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate()
        p.join(5)
        return {"ok": False, "error": f"timeout after {timeout_s:.0f}s", "rss_mb": None}
    try:
        return q.get_nowait()
    except Exception:
        return {"ok": False, "error": "no result from worker", "rss_mb": None}


def _rows_from_payload(
    family: str, variant: str, payload: dict[str, Any], series_guids: list[str]
) -> list[Row]:
    out: list[Row] = []
    if not payload.get("ok"):
        for guid in series_guids:
            out.append(
                Row(
                    model=family,
                    variant=variant,
                    version=None,
                    series=guid,
                    ms_median=None,
                    ms_p95=None,
                    rss_mb=payload.get("rss_mb"),
                    ok=False,
                    error=payload.get("error"),
                )
            )
        return out
    version = payload.get("version")
    rss_mb = payload.get("rss_mb")
    for row in payload["rows"]:
        ms = row.get("ms") or []
        if ms:
            out.append(
                Row(
                    model=family,
                    variant=variant,
                    version=version,
                    series=row["series"],
                    ms_median=statistics.median(ms),
                    ms_p95=_p95(ms),
                    rss_mb=rss_mb,
                    ok=True,
                )
            )
        else:
            out.append(
                Row(
                    model=family,
                    variant=variant,
                    version=version,
                    series=row["series"],
                    ms_median=None,
                    ms_p95=None,
                    rss_mb=rss_mb,
                    ok=False,
                    error=row.get("error", "no_samples"),
                )
            )
    return out


def _replay_assumptions() -> dict[str, Any]:
    return {
        "steps_per_day": STEPS_PER_DAY,
        "n_series": N_SERIES_EXTRAPOLATION,
        "dev_days": DEV_DAYS,
        "proto_a_days": PROTO_A_DAYS,
        "inferences_per_step": 1,
        "statistic": "median over series of the per-series median latency",
        "note": (
            "n_series = 23 (all published series; upper bound for the main-analysis subset); "
            "replay_dev_minutes_per_series scales to any other number of series"
        ),
    }


def _replay_estimates(rows: list[Row]) -> dict[str, dict[str, float | None]]:
    """Estimate total replay time per (family, variant), in minutes (:func:`_replay_assumptions`).

    Development window = 2026-12-06 -> 2026-12-18 inclusive (13 days, D-033).
    Protocol A window  = 2026-12-06 -> 2027-02-15 inclusive (72 days).
    One inference per step and series; 288 steps per day; 23 series (upper bound).
    """
    by_key: dict[tuple[str, str], list[float]] = {}
    for r in rows:
        if r.ok and r.ms_median is not None:
            by_key.setdefault((r.model, r.variant), []).append(r.ms_median)
    out: dict[str, dict[str, float | None]] = {}
    for (fam, var), xs in by_key.items():
        med = statistics.median(xs)
        total_calls_dev = STEPS_PER_DAY * N_SERIES_EXTRAPOLATION * DEV_DAYS
        total_calls_proto = STEPS_PER_DAY * N_SERIES_EXTRAPOLATION * PROTO_A_DAYS
        key = f"{fam}:{var}"
        out[key] = {
            "ms_median_series": med,
            "replay_dev_minutes": med * total_calls_dev / 1000 / 60,
            "replay_dev_minutes_per_series": med * STEPS_PER_DAY * DEV_DAYS / 1000 / 60,
            "replay_proto_a_minutes": med * total_calls_proto / 1000 / 60,
        }
    return out


def reestimate(out_dir: Path) -> int:
    """Recompute ``replay_estimates`` from the stored rows; new manifest (D-035 5, D-023).

    No model is called and the database is not read: the rows (latencies) are the measurement,
    the estimates are a deterministic function of them. The manifest of the measurement is kept
    under ``measurement_manifest`` (carried forward on repeated re-estimates).
    """
    path = out_dir / "foundation.json"
    if not path.is_file():
        raise SystemExit(f"--reestimate: no measurement at {path}; run the bench first")
    raw = path.read_bytes()
    payload = json.loads(raw)
    rows = [Row(**r) for r in payload["rows"]]
    payload["replay_estimates"] = _replay_estimates(rows)
    payload["replay_assumptions"] = _replay_assumptions()
    payload["reestimated_from_sha256"] = hashlib.sha256(raw).hexdigest()
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    manifest_path = out_dir / "manifest.json"
    previous: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )
    measurement = previous.get("measurement_manifest", previous)
    write_manifest(
        out_dir,
        database_path=None,  # not read by the re-estimate; see measurement_manifest
        until_utc=measurement.get("until_utc", ""),
        until_source=measurement.get("until_source", "unknown"),
        seeds=measurement.get("seeds") or {"bench": SEED},
        provisional_params=["foundation_bench"],
        accept_provisional=True,
        extra={
            "generator": "bench_foundation --reestimate",
            "provisional": True,
            "measurement_manifest": measurement,
            "replay_assumptions": _replay_assumptions(),
        },
    )
    print(f"[bench] re-estimated {path}", flush=True)
    return 0


# ---------------------------------------------------------------------------- CLI

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CPU bench of foundation forecasters.")
    db_default = Path(os.environ.get("CARPARK_DATA", "../data")) / "jerez_parking.sqlite"
    p.add_argument("--db", type=Path, default=db_default)
    p.add_argument("--out", type=Path, default=Path("results/perf"))
    p.add_argument("--dry-run", action="store_true", help="validate setup; skip model calls")
    p.add_argument("--timeout-s", type=float, default=900.0)
    p.add_argument("--until", type=str, default=None, help="UTC ISO 8601 cutoff (default: now)")
    p.add_argument(
        "--reestimate",
        action="store_true",
        help="recompute replay_estimates from the stored rows only (no models, no database)",
    )
    return p.parse_args(argv)


def _resolve_until(raw: str | None) -> tuple[datetime, str]:
    if raw is None:
        now = datetime.now(UTC)
        today_midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return today_midnight, "today_midnight_utc"
    return datetime.fromisoformat(raw).astimezone(UTC), "cli"


def main(argv: list[str] | None = None) -> int:
    validate_horizon_config(  # D-031: only admitted horizons in experiments
        HORIZON_STEPS * int(GRID_STEP.total_seconds()) // 60, source="HORIZON_STEPS"
    )
    args = _parse_args(argv)
    if args.reestimate:
        return reestimate(Path(args.out))
    until, until_source = _resolve_until(args.until)

    today_utc = datetime.now(UTC)
    if until > today_utc:
        raise SystemExit(f"until={until.isoformat()} is in the future; refusing (embargo guard)")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[bench] db={args.db} until={until.isoformat()} dry_run={args.dry_run}", flush=True)
    series = _collect_series(args.db, until)
    series_guids = sorted(series.keys())
    print(f"[bench] {len(series_guids)} series; context lengths: "
          f"min={min(len(v) for v in series.values())} "
          f"max={max(len(v) for v in series.values())}", flush=True)

    all_rows: list[Row] = []
    if args.dry_run:
        print("[bench] dry-run: skipping model calls", flush=True)
    else:
        for spec in MODELS:
            family, variant = spec["family"], spec["variant"]
            print(f"[bench] running {family}:{variant}", flush=True)
            t0 = time.perf_counter()
            payload = _run_one(family, variant, series, args.timeout_s)
            dt = time.perf_counter() - t0
            print(f"[bench]   done in {dt:.1f}s ok={payload.get('ok')} "
                  f"err={payload.get('error')}", flush=True)
            all_rows.extend(_rows_from_payload(family, variant, payload, series_guids))

    payload_out = {
        "built_utc": datetime.now(UTC).isoformat(),
        "horizon_steps": HORIZON_STEPS,
        "step_seconds": int(GRID_STEP.total_seconds()),
        "repeats": REPEATS,
        "seed": SEED,
        "n_series": len(series_guids),
        "series": series_guids,
        "context_length_per_series": {g: len(series[g]) for g in series_guids},
        "dry_run": args.dry_run,
        "rows": [asdict(r) for r in all_rows],
        "replay_estimates": _replay_estimates(all_rows),
        "replay_assumptions": _replay_assumptions(),
    }
    (out_dir / "foundation.json").write_text(
        json.dumps(payload_out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_manifest(
        out_dir,
        database_path=args.db,
        until_utc=until.isoformat(),
        until_source=until_source,
        seeds={"bench": SEED},
        provisional_params=["foundation_bench"],
        accept_provisional=True,
        extra={"generator": "bench_foundation", "provisional": True},
    )
    print(f"[bench] wrote {out_dir / 'foundation.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
