"""Live-step bench: can one 5-min step of the live prediction run on this machine? (D-036 5).

Generic and self-contained: it reads NO database (synthetic series; latency depends on the context
length, not on the values), takes every setting from arguments, and writes one JSON report.

For each foundation model (each in its own process, peak RSS of that process), it measures one
5-min step of the live service: one forecast per series for ``--n-series`` series at context
``--context`` and horizon ``--horizon-steps``, both one call per series (sequential) and one call
for all series (batched). It compares each step time with the compute budget

    budget = emission offset - data-ready time       (D-030: 90 s - 62 s = 28 s by default)

i.e. the time left between the moment the step's data is available (p99 of the download time
after the step start) and the emission instant. It reports, per model and for all the working
models together, whether the step fits and the slack in seconds. It decides nothing: which models
run live is a protocol decision.

Model inference only: detectors, selector, calibration and I/O are not included.

Memory mode (``--groups``): each group (comma-separated variants) is loaded TOGETHER in one spawned
process, as the live service would hold them, and the report gives per group the peak RSS, the
current RSS after each phase (import torch, load of each model, warm-up, live step), the latency of
one live step of every series (sequential and batched), the torch version and the thread count.
``--baseline`` adds the RSS floor of a process with the non-foundation stack imported (no torch).
With ``--manifest`` a D-023 ``manifest.json`` is written next to ``--out``. RSS is measured on the
machine that runs the script: another OS or CPU architecture may load different libraries.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _foundation_models as fm

from carpark.data.periods import validate_horizon_config
from carpark.eval.manifest import write_manifest

DEFAULT_EMISSION_OFFSET_S = 90.0  # D-030: emission at step start + 90 s
DEFAULT_DATA_READY_S = 62.0  # D-030: p99 of the download time after the step start
SYNTHETIC_SEED = 20261231


def synthetic_series(n_series: int, length: int, *, seed: int) -> dict[str, list[float]]:
    """Seeded occupancy-like series in [0, 1]: a daily cycle plus noise (values are irrelevant)."""
    rng = random.Random(seed)
    out: dict[str, list[float]] = {}
    for i in range(n_series):
        phase = rng.random() * 2 * math.pi
        amp = 0.2 + 0.3 * rng.random()
        base = 0.3 + 0.4 * rng.random()
        ys = [
            min(1.0, max(0.0, base + amp * math.sin(2 * math.pi * k / 288 + phase)
                         + rng.gauss(0.0, 0.02)))
            for k in range(length)
        ]
        out[f"synthetic-{i:02d}"] = ys
    return out


def compute_budget_s(*, emission_offset_s: float, data_ready_s: float) -> float:
    """Compute budget of one step: emission offset minus data-ready time (must be positive)."""
    budget = emission_offset_s - data_ready_s
    if budget <= 0:
        raise ValueError(
            f"emission offset {emission_offset_s} s must exceed the data-ready time "
            f"{data_ready_s} s"
        )
    return budget


def fit(*, step_s: float | None, budget_s: float) -> dict[str, bool | float | None]:
    """Whether a step of ``step_s`` seconds fits in ``budget_s``, and the slack (s)."""
    if step_s is None:
        return {"fits": None, "slack_s": None}
    slack = round(budget_s - step_s, 3)
    return {"fits": step_s <= budget_s, "slack_s": slack}


def _sec(ms: float | None) -> float | None:
    return None if ms is None else ms / 1000.0


def report(summaries: dict[str, dict[str, Any]], *, budget_s: float) -> dict[str, Any]:
    """Per model and all-together fit of one step (sequential and batched)."""
    per_model: dict[str, Any] = {}
    ok = [k for k in sorted(summaries) if summaries[k].get("ok")]
    for key in sorted(summaries):
        s = summaries[key]
        seq, bat = _sec(s.get("sequential_step_ms")), _sec(s.get("batch_step_ms"))
        per_model[key] = {
            "ok": bool(s.get("ok")),
            "step_s_sequential": seq,
            "step_s_batched": bat,
            "rss_peak_mb": s.get("rss_peak_mb"),
            "sequential": fit(step_s=seq, budget_s=budget_s),
            "batched": fit(step_s=bat, budget_s=budget_s),
        }
    seq_total = sum(per_model[k]["step_s_sequential"] for k in ok) if ok else None
    bat_total = sum(per_model[k]["step_s_batched"] for k in ok) if ok else None
    return {
        "budget_s": budget_s,
        "per_model": per_model,
        "fit_sequential": [k for k in ok if per_model[k]["sequential"]["fits"]],
        "fit_batched": [k for k in ok if per_model[k]["batched"]["fits"]],
        "all_ok_models_together": {
            "models": ok,
            "sequential": fit(step_s=seq_total, budget_s=budget_s),
            "batched": fit(step_s=bat_total, budget_s=budget_s),
            "rss_peak_sum_mb": sum(float(per_model[k]["rss_peak_mb"] or 0.0) for k in ok),
            "note": "models run one after the other in one step; RSS sum = all loaded at once",
        },
    }


def parse_groups(raw: list[str]) -> list[list[tuple[str, str]]]:
    """``["a,b", "c"]`` -> ``[[(fam_a, a), (fam_b, b)], [(fam_c, c)]]`` (catalogue only)."""
    family = {m["variant"]: m["family"] for m in fm.MODELS}
    groups: list[list[tuple[str, str]]] = []
    for item in raw:
        variants = [v.strip() for v in item.split(",") if v.strip()]
        if len(set(variants)) != len(variants):
            raise ValueError(f"a model appears twice in the group {item!r}")
        unknown = [v for v in variants if v not in family]
        if unknown:
            raise ValueError(f"unknown model(s) {unknown}; catalogue: {sorted(family)}")
        groups.append([(family[v], v) for v in variants])
    return groups


def _run_memory(args: argparse.Namespace, series: dict[str, list[float]]) -> int:
    groups = parse_groups(args.groups)
    results: list[dict[str, Any]] = []
    for specs in groups:
        label = "+".join(f"{f}:{v}" for f, v in specs)
        print(f"[live-mem] group {label}", flush=True)
        payload = fm.run_group_isolated(
            specs, series, horizon=args.horizon_steps, repeats=args.repeats,
            threads=args.threads, timeout_s=args.timeout_s,
        )
        summary = fm.summarise_group(payload)
        results.append({"group": [f"{f}:{v}" for f, v in specs]} | summary)
        print(f"[live-mem]   ok={summary['ok']} rss_peak={summary['rss_peak_mb']} MiB "
              f"step seq={summary['step_sequential_ms_median']} ms "
              f"batch={summary['step_batched_ms_median']} ms err={summary['error']}", flush=True)
    baseline = fm.run_baseline_isolated() if args.baseline else None
    out = {
        "built_utc": datetime.now(UTC).isoformat(),
        "settings": {
            "n_series": args.n_series, "context": args.context,
            "horizon_steps": args.horizon_steps, "repeats": args.repeats,
            "synthetic_seed": SYNTHETIC_SEED, "threads": args.threads or fm.default_threads(),
        },
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "machine": platform.machine(), "python": platform.python_version()},
        "rss_method": (
            "rss_peak_mb: ru_maxrss of the spawned process (high-water mark over the whole run); "
            "rss_now_mb per phase: current RSS (ps -o rss) after the phase"
        ),
        "groups": results,
        "baseline_no_foundation_models": baseline,
        "note": (
            "synthetic series (latency and memory depend on the context length, not on the "
            "values); model inference only; measured on this machine only"
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.manifest:
        write_manifest(
            args.out.parent, database_path=None, until_utc="", until_source="synthetic (no data)",
            seeds={"synthetic": SYNTHETIC_SEED, "torch": fm.SEED},
            provisional_params=["live_memory_bench"], accept_provisional=True,
            extra={
                "generator": "bench_live_step --groups", "provisional": True,
                "perf_env_outside_lock": True, "models_dropped": dict(fm.DROPPED_MODELS),
                "model_revisions": {
                    k: v for r in results for k, v in (r.get("revisions") or {}).items()
                },
            },
        )
    print(f"[live-mem] wrote {args.out}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live-step bench of the foundation forecasters.")
    p.add_argument("--out", type=Path, default=Path("bench_live_step.json"))
    p.add_argument("--n-series", type=int, default=23)
    p.add_argument("--context", type=int, default=fm.CONTEXT_STEPS)
    p.add_argument("--horizon-steps", type=int, default=fm.HORIZON_STEPS)
    p.add_argument("--repeats", type=int, default=fm.REPEATS)
    p.add_argument("--threads", type=int, default=None, help="torch threads (default: cpus - 1)")
    p.add_argument("--timeout-s", type=float, default=3600.0)
    p.add_argument("--emission-offset-s", type=float, default=DEFAULT_EMISSION_OFFSET_S)
    p.add_argument("--data-ready-s", type=float, default=DEFAULT_DATA_READY_S)
    p.add_argument(
        "--models", nargs="*", default=None,
        help="subset of variants (default: every model of the catalogue)",
    )
    p.add_argument(
        "--groups", nargs="*", default=None,
        help="memory mode: groups of comma-separated variants, each loaded in ONE process",
    )
    p.add_argument("--baseline", action="store_true", help="memory mode: add the no-torch floor")
    p.add_argument("--manifest", action="store_true", help="write a D-023 manifest next to --out")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    validate_horizon_config(args.horizon_steps * fm.STEP_MIN, source="--horizon-steps")  # D-031
    budget = compute_budget_s(
        emission_offset_s=args.emission_offset_s, data_ready_s=args.data_ready_s
    )
    series = synthetic_series(args.n_series, args.context, seed=SYNTHETIC_SEED)
    if args.groups:
        return _run_memory(args, series)
    models = [m for m in fm.MODELS if args.models is None or m["variant"] in args.models]
    summaries: dict[str, dict[str, Any]] = {}
    for spec in models:
        key = f"{spec['family']}:{spec['variant']}"
        print(f"[live-bench] running {key}", flush=True)
        t0 = time.perf_counter()
        payload = fm.run_isolated(
            spec["family"], spec["variant"], series, horizon=args.horizon_steps,
            repeats=args.repeats, threads=args.threads, timeout_s=args.timeout_s,
        )
        summaries[key] = fm.summarise(payload)
        print(f"[live-bench]   {time.perf_counter() - t0:.1f}s ok={payload.get('ok')} "
              f"err={payload.get('error')}", flush=True)
    rep = report(summaries, budget_s=budget)
    out = {
        "built_utc": datetime.now(UTC).isoformat(),
        "settings": {
            "n_series": args.n_series, "context": args.context,
            "horizon_steps": args.horizon_steps, "repeats": args.repeats,
            "emission_offset_s": args.emission_offset_s, "data_ready_s": args.data_ready_s,
            "synthetic_seed": SYNTHETIC_SEED, "threads": args.threads or fm.default_threads(),
        },
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "python": platform.python_version()},
        "per_model_summary": summaries,
        "report": rep,
    }
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[live-bench] budget {budget:.1f} s per step (offset {args.emission_offset_s:g} s - "
          f"data ready {args.data_ready_s:g} s)")
    for key, r in rep["per_model"].items():
        print(f"  {key:45s} seq={r['step_s_sequential']} s {r['sequential']}  "
              f"batch={r['step_s_batched']} s {r['batched']}  rss={r['rss_peak_mb']} MiB")
    print(f"  all together: {rep['all_ok_models_together']}")
    print(f"[live-bench] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
