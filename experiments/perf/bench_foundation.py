"""CPU bench of the foundation forecasters on the Jerez series (spec §9, D-023, D-036 5).

For every model of :data:`_foundation_models.MODELS`, in its own process: one untimed warm-up,
then per series ``repeats`` timed one-series forecasts, then ``repeats`` timed forecasts of all the
series in one batch; peak RSS of the worker. Context :data:`CONTEXT_STEPS` = 2048 (the replay cap,
D-036 5) and horizon :data:`HORIZON_STEPS` = 24 (120 min, the largest admitted horizon): this is
the most expensive call of the replay, so the extrapolations are an upper bound in latency per
call too (they were not with the former 289-step measurement, M-1 of the D-035 review).

Series shorter than 2048 filled steps are completed by tiling their own real history
(:func:`_foundation_models.fill_context`); the real length per series and the fill rule are
recorded in ``foundation.json`` and in the manifest.

Also measured: a PROXY of the cost of one selector update (the B8 EWA-Fixed Share baseline over
10 experts), to give the order of magnitude of the 1 296-combination grid, which replays the
selector over stored losses without rerunning any model (spec, "rejilla completa").

The compute verdict is split in four blocks (D-037 3): the clean replay, the degradation
benchmark (one origin per hour, 20 single-fault + 6 combined-fault perturbed inputs per origin),
the grid (R, U, q-bar and D precomputed once per H) and the live service (pending). Only the study
models count (Chronos-2 and TimesFM 3.0, D-037 4, 8); Chronos-Bolt is reported as the declared
live alternative and Moirai is dropped (cut plan item 4). The extrapolations sum the per-series
medians (``sequential_step_ms``, m-6 of the D-036 review).

Results: ``results/perf/foundation.json`` + D-023 ``manifest.json``. ``--reestimate`` recomputes
only the derived estimates from the stored measurement (no model call, no database read). The perf
extras are installed outside ``uv.lock`` (``perf_env_outside_lock``); their versions are in
``perf_library_versions``.

The bench reads the database only through :class:`carpark.data.CausalReader` (embargo enforced),
never trains or fine-tunes, and refuses a cut in the future.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _foundation_models as fm

from carpark.data.grid import build_series_steps
from carpark.data.periods import validate_horizon_config
from carpark.data.reader import CausalReader
from carpark.degrade.origins import STEPS_PER_ORIGIN
from carpark.eval.manifest import write_manifest
from carpark.protocol.niveles_benchmark import COMBINED_FAULTS, N_SINGLE_FAULT_PERTURBATIONS

CONTEXT_STEPS = fm.CONTEXT_STEPS
HORIZON_STEPS = fm.HORIZON_STEPS
SEED = fm.SEED
REPEATS = fm.REPEATS
CONTEXT_FILL_RULE = (
    "series with fewer than 2048 filled steps are completed by tiling their own real history "
    "(earlier copies prepended; the most recent values stay the real ones): latency depends on "
    "the context length, not on the values"
)

# Replay extrapolation (D-033). 23 = every published series (upper bound for the main analysis).
STEPS_PER_DAY = 288
N_SERIES_EXTRAPOLATION = 23
DEV_DAYS = 13  # 2026-12-06 -> 2026-12-18 inclusive (D-033)
PROTO_A_DAYS = 72  # 2026-12-06 -> 2027-02-15 inclusive
N_HORIZONS = 4  # 15, 30, 60, 120 min
GRID_COMBINATIONS = 1296  # spec: 3 x 4 x 4 x 3 x 3 x 3
SELECTOR_PROXY_EXPERTS = 10  # predictors of the spec's eligibility table (optional ones included)
SELECTOR_PROXY_UPDATES = 20000
N_LEVELS = 4  # mild, median, high, extreme
# D-037 3: perturbed inputs per origin and series (the clean forecast is the replay's own).
PERTURBED_INPUTS_PER_ORIGIN = N_SINGLE_FAULT_PERTURBATIONS * N_LEVELS + len(COMBINED_FAULTS)
ORIGINS_PER_DAY = STEPS_PER_DAY // STEPS_PER_ORIGIN
PERF_ENV_OUTSIDE_LOCK = True  # m-6: the perf extras are not pinned by uv.lock


@dataclass
class Row:
    """One per-series measurement row."""

    model: str
    variant: str
    version: str | None
    series: str
    ms_median: float | None
    ms_p95: float | None
    rss_peak_mb: float | None
    ok: bool
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def row_from_dict(d: dict[str, Any]) -> Row:
    """Row from JSON; accepts the former field name ``rss_mb`` (it was already the peak)."""
    d = dict(d)
    if "rss_mb" in d:
        d["rss_peak_mb"] = d.pop("rss_mb")
    return Row(**d)


# ---------------------------------------------------------------------------- series I/O
def _collect_series(
    db_path: Path, until: datetime
) -> tuple[dict[str, list[float]], dict[str, int]]:
    """``({guid: y context of CONTEXT_STEPS}, {guid: real filled length})`` via the reader."""
    out: dict[str, list[float]] = {}
    real: dict[str, int] = {}
    with CausalReader(db_path, final_eval=False) as reader:
        for guid in reader.section_guids():
            steps = build_series_steps(reader.observations(guid, until), until=until)
            ys = [float(s.y) for s in steps if s.y is not None]
            real[guid] = len(ys)
            if ys:
                out[guid] = fm.fill_context(ys, CONTEXT_STEPS)
    return out, real


# ---------------------------------------------------------------------------- estimates
def _step_ms_23(s: dict[str, Any], n_series_measured: int) -> float:
    """Sequential cost of one step of 23 series: the sum of per-series medians, rescaled (m-6)."""
    return float(s["sequential_step_ms"]) * N_SERIES_EXTRAPOLATION / n_series_measured


def replay_estimates(
    summaries: dict[str, dict[str, Any]], *, n_series_measured: int
) -> dict[str, dict[str, float | None]]:
    """Replay time per model in minutes: one forecast per step and series (all horizons).

    Sequential = the sum of the per-series median latencies (``sequential_step_ms``), rescaled to
    23 series; batched = one 23-series call per step.
    """
    out: dict[str, dict[str, float | None]] = {}
    for key, s in sorted(summaries.items()):
        if not s.get("ok") or s.get("sequential_step_ms") is None:
            continue
        step = _step_ms_23(s, n_series_measured)
        batch = s.get("batch_step_ms")
        per_dev = STEPS_PER_DAY * DEV_DAYS
        per_a = STEPS_PER_DAY * PROTO_A_DAYS
        out[key] = {
            "ms_median_series": s.get("ms_median_series"),
            "sequential_step_ms_23_series": step,
            "replay_dev_minutes": step * per_dev / 60000,
            "replay_dev_minutes_per_series": step / N_SERIES_EXTRAPOLATION * per_dev / 60000,
            "replay_proto_a_minutes": step * per_a / 60000,
            "replay_dev_minutes_batched": None if batch is None else batch * per_dev / 60000,
            "replay_proto_a_minutes_batched": None if batch is None else batch * per_a / 60000,
        }
    return out


def _study_keys(summaries: dict[str, dict[str, Any]]) -> list[str]:
    return sorted(
        k for k, s in summaries.items()
        if k.split(":", 1)[0] in fm.STUDY_FAMILIES and s.get("ok")
        and s.get("sequential_step_ms") is not None
    )


def compute_verdict(
    summaries: dict[str, dict[str, Any]], *, n_series_measured: int, us_per_update: float | None
) -> dict[str, Any]:
    """Compute verdict split in clean replay, degradation benchmark, grid and live (D-037 3)."""
    study = _study_keys(summaries)
    replay: dict[str, Any] = {}
    bench: dict[str, Any] = {}
    calls_per_day = PERTURBED_INPUTS_PER_ORIGIN * ORIGINS_PER_DAY
    for key in study:
        s = summaries[key]
        step = _step_ms_23(s, n_series_measured)
        batch = s.get("batch_step_ms")
        replay[key] = {
            f"{name}_hours_{mode}": (
                None if ms is None else ms * STEPS_PER_DAY * days / 3.6e6
            )
            for name, days in (("dev", DEV_DAYS), ("ordinary", PROTO_A_DAYS))
            for mode, ms in (("sequential", step), ("batched", batch))
        }
        bench[key] = {
            f"{name}_hours_{mode}": (
                None if ms is None else ms * calls_per_day * days / 3.6e6
            )
            for name, days in (("dev", DEV_DAYS), ("ordinary", PROTO_A_DAYS))
            for mode, ms in (("sequential", step), ("batched", batch))
        }

    def _totals(per_model: dict[str, Any]) -> dict[str, float]:
        out: dict[str, float] = {}
        for name in ("dev", "ordinary"):
            out[f"{name}_sequential"] = sum(
                m[f"{name}_hours_sequential"] for m in per_model.values()
            )
            out[f"{name}_best_of_each"] = sum(
                min(v for v in (m[f"{name}_hours_sequential"], m[f"{name}_hours_batched"])
                    if v is not None)
                for m in per_model.values()
            )
        return out

    return {
        "machine": "development machine (CPU)",
        "study_models": study,
        "replay_clean": {
            "per_model": replay, "study_models_total_hours": _totals(replay),
            "note": "one forecast per step and series (24 steps cover every horizon)",
        },
        "degradation_benchmark": {
            "per_model": bench, "study_models_total_hours": _totals(bench),
            "perturbed_inputs_per_origin": PERTURBED_INPUTS_PER_ORIGIN,
            "single_fault_inputs_per_origin": N_SINGLE_FAULT_PERTURBATIONS * N_LEVELS,
            "combined_fault_inputs_per_origin": len(COMBINED_FAULTS),
            "origins_per_series_per_day": ORIGINS_PER_DAY,
            "note": (
                "per origin and series, one forecast per perturbed input; the clean forecast at "
                "the origin is the replay's own (same context) and is not counted again. dev = "
                f"{DEV_DAYS} development days; ordinary = {PROTO_A_DAYS} days (6 Dec - 15 Feb), "
                "an upper bound of the ordinary period before the final week"
            ),
        },
        "grid": {
            **(grid_estimate(us_per_update) if us_per_update is not None else {}),
            "assumption": (
                "R, U, q-bar and D are precomputed once per H (3 values) and reused across the "
                "432 combinations of (lambda, gamma, delta, tau0, kappa) that do not affect them; "
                "the per-update cost is the B8 proxy; the bootstrap of U (precomputed once) and "
                "the calibration/abstention grid (81 combinations) are not included; a prototype "
                "update of S with U is to be measured before 20 Jan"
            ),
        },
        "live": {
            "status": "pending",
            "note": (
                "the live service has not been benchmarked on the live machine; the memory and "
                "latency of one live step on the development machine (models loaded together) "
                "are in results/perf/live_memory/"
            ),
        },
    }


def grid_estimate(us_per_update: float) -> dict[str, float | int]:
    """Order of magnitude of the 1 296-combination grid from the per-update selector proxy."""
    updates = GRID_COMBINATIONS * PROTO_A_DAYS * STEPS_PER_DAY * N_SERIES_EXTRAPOLATION * N_HORIZONS
    return {
        "n_combinations": GRID_COMBINATIONS,
        "updates": updates,
        "us_per_update": us_per_update,
        "hours": updates * us_per_update / 1e6 / 3600,
    }


def measure_selector_proxy() -> float:
    """Microseconds per B8 EWA-Fixed Share update over 10 experts (seeded random losses)."""
    import numpy as np

    from carpark.selector.baselines import EWAFixedShare

    rng = np.random.default_rng(SEED)
    losses = rng.random((SELECTOR_PROXY_UPDATES, SELECTOR_PROXY_EXPERTS))
    sel = EWAFixedShare(eta=1.0, alpha=0.01, n_experts=SELECTOR_PROXY_EXPERTS)
    t0 = time.perf_counter_ns()
    for row in losses:
        sel.update(row)
    return (time.perf_counter_ns() - t0) / 1e3 / SELECTOR_PROXY_UPDATES


def _assumptions() -> dict[str, Any]:
    return {
        "extrapolation": (
            "sequential cost = sum of the per-series median latencies (sequential_step_ms), "
            "rescaled to 23 series (m-6); batched = the median 23-series call"
        ),
        "models_dropped": dict(fm.DROPPED_MODELS),
        "model_roles": dict(fm.MODEL_ROLES),
        "study_families": list(fm.STUDY_FAMILIES),
        "perf_env_outside_lock": PERF_ENV_OUTSIDE_LOCK,
        "steps_per_day": STEPS_PER_DAY,
        "n_series": N_SERIES_EXTRAPOLATION,
        "dev_days": DEV_DAYS,
        "proto_a_days": PROTO_A_DAYS,
        "context_steps": CONTEXT_STEPS,
        "horizon_steps": HORIZON_STEPS,
        "inferences_per_step": "one forecast per series (all horizons from the 24-step forecast)",
        "statistic": "per-series median latency; summed over series for the step cost",
        "note": (
            "Upper bound: every call at the 2048-step replay cap and the 24-step horizon; 23 = all "
            "published series. Batched = the 23 series in one call per step. Model inference "
            "only: detectors, selector, calibration and I/O are not included."
        ),
        "grid_note": (
            "The grid replays the selector over stored losses without rerunning models (spec). "
            "The per-update cost is a PROXY (B8 EWA-Fixed Share, 10 experts); the CAR-Park score "
            "S does more work per update, so the grid estimate is an order of magnitude, likely "
            f"low. updates = {GRID_COMBINATIONS} x proto_a_days x 288 x 23 series x "
            f"{N_HORIZONS} horizons."
        ),
    }


def _summaries_from_rows(rows: list[Row]) -> dict[str, dict[str, Any]]:
    by_key: dict[str, list[float]] = {}
    for r in rows:
        if r.ok and r.ms_median is not None:
            by_key.setdefault(f"{r.model}:{r.variant}", []).append(r.ms_median)
    return {
        k: {"ok": True, "ms_median_series": statistics.median(v), "sequential_step_ms": sum(v),
            "batch_step_ms": None}
        for k, v in by_key.items()
    }


def _n_series_measured(payload: dict[str, Any]) -> int:
    n = payload.get("n_series") or len(payload.get("series") or [])
    if not n:
        raise SystemExit("--reestimate: the measurement does not record its number of series")
    return int(n)


def reestimate(out_dir: Path) -> int:
    """Recompute the derived estimates from the stored measurement; new manifest (D-023).

    No model is called and the database is not read. The measurement's manifest is kept under
    ``measurement_manifest``; ``until_utc`` / ``until_source`` are labelled as the measurement's
    (m-6 of the D-035 review).
    """
    path = out_dir / "foundation.json"
    if not path.is_file():
        raise SystemExit(f"--reestimate: no measurement at {path}; run the bench first")
    raw = path.read_bytes()
    payload = json.loads(raw)
    summaries = payload.get("per_model") or _summaries_from_rows(
        [row_from_dict(r) for r in payload["rows"]]
    )
    n_measured = _n_series_measured(payload)
    proxy = payload.get("selector_proxy_us_per_update")
    payload["replay_estimates"] = replay_estimates(summaries, n_series_measured=n_measured)
    payload["replay_assumptions"] = _assumptions()
    payload["verdict"] = compute_verdict(
        summaries, n_series_measured=n_measured, us_per_update=proxy
    )
    payload["perf_env_outside_lock"] = PERF_ENV_OUTSIDE_LOCK
    if proxy is not None:
        payload["grid_estimate"] = grid_estimate(proxy)
    payload["reestimated_from_sha256"] = hashlib.sha256(raw).hexdigest()
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    manifest_path = out_dir / "manifest.json"
    previous: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )
    measurement = previous.get("measurement_manifest", previous)
    source = measurement.get("until_source", "unknown")
    write_manifest(
        out_dir,
        database_path=None,  # not read by the re-estimate; see measurement_manifest
        until_utc=measurement.get("until_utc", ""),
        until_source=f"measurement_manifest:{source}",
        seeds=measurement.get("seeds") or {"bench": SEED},
        provisional_params=["foundation_bench"],
        accept_provisional=True,
        extra={
            "generator": "bench_foundation --reestimate",
            "provisional": True,
            "measurement_manifest": measurement,
            "replay_assumptions": _assumptions(),
            "perf_env_outside_lock": PERF_ENV_OUTSIDE_LOCK,
            "models_dropped": dict(fm.DROPPED_MODELS),
        },
    )
    print(f"[bench] re-estimated {path}", flush=True)
    return 0


# ---------------------------------------------------------------------------- CLI
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    import os

    p = argparse.ArgumentParser(description="CPU bench of foundation forecasters.")
    db_default = Path(os.environ.get("CARPARK_DATA", "../data")) / "jerez_parking.sqlite"
    p.add_argument("--db", type=Path, default=db_default)
    p.add_argument("--out", type=Path, default=Path("results/perf"))
    p.add_argument("--dry-run", action="store_true", help="validate setup; skip model calls")
    p.add_argument("--timeout-s", type=float, default=1800.0)
    p.add_argument("--threads", type=int, default=None, help="torch threads (default: cpus - 1)")
    p.add_argument("--until", type=str, default=None, help="UTC ISO 8601 cutoff (default: now)")
    p.add_argument(
        "--reestimate", action="store_true",
        help="recompute the estimates from the stored measurement only (no models, no database)",
    )
    return p.parse_args(argv)


def _resolve_until(raw: str | None) -> tuple[datetime, str]:
    if raw is None:
        now = datetime.now(UTC)
        return now.replace(hour=0, minute=0, second=0, microsecond=0), "today_midnight_utc"
    return datetime.fromisoformat(raw).astimezone(UTC), "cli"


def main(argv: list[str] | None = None) -> int:
    validate_horizon_config(HORIZON_STEPS * fm.STEP_MIN, source="HORIZON_STEPS")  # D-031
    args = _parse_args(argv)
    if args.reestimate:
        return reestimate(Path(args.out))
    until, until_source = _resolve_until(args.until)
    if until > datetime.now(UTC):
        raise SystemExit(f"until={until.isoformat()} is in the future; refusing (embargo guard)")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[bench] db={args.db} until={until.isoformat()} dry_run={args.dry_run}", flush=True)
    series, real_len = _collect_series(args.db, until)
    guids = sorted(series)
    print(f"[bench] {len(guids)} series; real lengths min={min(real_len.values())} "
          f"max={max(real_len.values())}; context {CONTEXT_STEPS}", flush=True)

    rows: list[Row] = []
    per_model: dict[str, dict[str, Any]] = {}
    if not args.dry_run:
        for spec in fm.MODELS:
            family, variant = spec["family"], spec["variant"]
            key = f"{family}:{variant}"
            print(f"[bench] running {key}", flush=True)
            t0 = time.perf_counter()
            payload = fm.run_isolated(
                family, variant, series, threads=args.threads, timeout_s=args.timeout_s
            )
            print(f"[bench]   done in {time.perf_counter() - t0:.1f}s ok={payload.get('ok')} "
                  f"err={payload.get('error')}", flush=True)
            per_model[key] = fm.summarise(payload)
            rows.extend(_rows(family, variant, payload, guids))
    proxy_us = measure_selector_proxy()

    out = {
        "built_utc": datetime.now(UTC).isoformat(),
        "horizon_steps": HORIZON_STEPS,
        "context_steps": CONTEXT_STEPS,
        "context_fill_rule": CONTEXT_FILL_RULE,
        "real_context_length_per_series": {g: real_len[g] for g in sorted(real_len)},
        "n_series_filled": sum(1 for g in guids if real_len[g] < CONTEXT_STEPS),
        "step_seconds": fm.STEP_MIN * 60,
        "repeats": REPEATS,
        "seed": SEED,
        "n_series": len(guids),
        "series": guids,
        "dry_run": args.dry_run,
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "python": platform.python_version()},
        "rss_method": "ru_maxrss of the model's own spawned worker at its end (load + inference)",
        "per_model": per_model,
        "rows": [asdict(r) for r in rows],
        "selector_proxy_us_per_update": proxy_us,
        "grid_estimate": grid_estimate(proxy_us),
        "replay_estimates": replay_estimates(per_model, n_series_measured=len(guids)),
        "replay_assumptions": _assumptions(),
        "verdict": compute_verdict(
            per_model, n_series_measured=len(guids), us_per_update=proxy_us
        ),
        "perf_env_outside_lock": PERF_ENV_OUTSIDE_LOCK,
    }
    (out_dir / "foundation.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_manifest(
        out_dir,
        database_path=args.db,
        until_utc=until.isoformat(),
        until_source=until_source,
        seeds={"bench": SEED},
        provisional_params=["foundation_bench"],
        accept_provisional=True,
        extra={
            "generator": "bench_foundation",
            "provisional": True,
            "context_steps": CONTEXT_STEPS,
            "horizon_steps": HORIZON_STEPS,
            "context_fill_rule": CONTEXT_FILL_RULE,
            "n_series_filled": out["n_series_filled"],
            "model_versions": {k: v.get("version") for k, v in per_model.items()},
            "model_revisions": {k: v.get("revision") for k, v in per_model.items()},
            "perf_library_versions": _perf_versions(),
            "perf_env_outside_lock": PERF_ENV_OUTSIDE_LOCK,
            "models_dropped": dict(fm.DROPPED_MODELS),
        },
    )
    print(f"[bench] wrote {out_dir / 'foundation.json'}", flush=True)
    return 0


def _perf_versions() -> dict[str, str | None]:
    from importlib.metadata import PackageNotFoundError, version

    out: dict[str, str | None] = {}
    for name in ("torch", "chronos-forecasting", "timesfm", "transformers"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def _rows(family: str, variant: str, payload: dict[str, Any], guids: list[str]) -> list[Row]:
    rss = payload.get("rss_peak_mb")
    if not payload.get("ok"):
        return [
            Row(family, variant, None, g, None, None, rss, False, payload.get("error"))
            for g in guids
        ]
    out: list[Row] = []
    for r in payload["rows"]:
        ms = sorted(r["ms"])
        out.append(Row(
            family, variant, payload.get("version"), r["series"], statistics.median(ms),
            ms[max(0, round(0.95 * (len(ms) - 1)))], rss, True,
        ))
    return out


if __name__ == "__main__":
    raise SystemExit(main())
