"""Reuse of the replay's clean forecast in the degradation benchmark (D-038 5; D-037 review m-5).

Each origin of the benchmark needs the forecast with the real input X. It is reused from the
replay (the models are deterministic) only when:

1. the setup is identical: context length, model revision, dtype and batch mode
   (:class:`ForecastSetup`, :func:`setup_mismatches`);
2. a sample of origins recomputed in the benchmark matches the replay at every quantile
   (:func:`forecasts_match`): ``|a - b| <= atol + rtol * max(|a|, |b|)`` with ``rtol`` =
   :data:`REUSE_RTOL` = 1e-5 and ``atol`` = :data:`REUSE_ATOL_PER_K` x K = 1e-6 x K, K the
   capacity in force at the target (review 2026-12-19 m-6: a quantile clipped at 0 against 1e-9
   is a relative difference of 1, not a mismatch). Each sampled origin is checked for every
   model, series, horizon and quantile.

The sample (:func:`reuse_sample`; review 2026-12-19 M-1) is fixed by a rule written before any
result, in two parts:

* daily (:func:`reuse_daily_origins`): ONE origin per local Madrid day of the v window
  (6 Dec - 7 Jan, 33 days; the day is the cluster of the origins), the origin of day ``d`` being
  number ``int(sha256(f"{seed}:reuse:{d}")) mod n_d`` of the ``n_d`` origins of that day, with the
  registered seed :data:`REUSE_SAMPLE_SEED` = 20261219; it reads no data;
* boundary (:func:`boundary_origins`), from the main-analysis series of the data: the first origin
  after the data start (shortest context), the first whose context of :data:`REUSE_CONTEXT_STEPS`
  = 2048 steps lies entirely after the data start (first full context), and EVERY origin ``o``
  whose context ``[o - 2048 x 5 min, o)`` contains an empty grid step of an event (runs of any
  series merged in time, as the q1 events of ``niveles_benchmark``) or a change of K (the literal
  rule of the reviewer, review 2026-12-19 M-1; it replaced on 19 Dec the narrower "two origins
  around each event"). Only origins of the v window; one origin may carry several reasons. The
  boundary list depends on the data available at the run: the rule is registered, and it is
  re-applied on the data of the whole window when the benchmark runs.

Otherwise the clean forecast is recomputed in the benchmark (one forecast more per 26 perturbed
ones).
This module is the registrable specification and its check; the real run comes with the benchmark.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

from carpark.data.grid import GRID_STEP
from carpark.degrade.origins import BENCHMARK_ORIGIN_SEED
from carpark.degrade.vulnerability import v_window_origins

__all__ = [
    "REUSE_ATOL_PER_K",
    "REUSE_CONTEXT_STEPS",
    "REUSE_RTOL",
    "REUSE_SAMPLE_SEED",
    "ForecastSetup",
    "boundary_origins",
    "check_clean_reuse",
    "clean_reuse_declaration",
    "daily_origins",
    "forecasts_match",
    "reuse_daily_origins",
    "reuse_sample",
    "sample_origins",
    "setup_mismatches",
]

REUSE_RTOL = 1e-5  # D-038 5
REUSE_ATOL_PER_K = 1e-6  # review 2026-12-19 m-6: atol = 1e-6 x K (slots)
REUSE_SAMPLE_SEED = BENCHMARK_ORIGIN_SEED  # the registered origin seed (D-038 6)
# Context length of the foundation models in the replay (D-036 M-1 bench, D-037): 2048 steps.
REUSE_CONTEXT_STEPS = 2048

_MADRID = ZoneInfo("Europe/Madrid")
FIRST_AFTER_DATA_START = "first_origin_after_data_start"
FIRST_FULL_CONTEXT = "first_origin_with_full_context"
CONTEXT_HAS_EMPTY_STEP = "context_contains_empty_step"
CONTEXT_HAS_K_CHANGE = "context_contains_capacity_change"


@dataclass(frozen=True)
class ForecastSetup:
    """What must be identical between the replay and the benchmark for the reuse to be valid."""

    context_steps: int
    model_revision: str
    dtype: str
    batch_mode: str


def setup_mismatches(replay: ForecastSetup, benchmark: ForecastSetup) -> list[str]:
    """Sorted names of the setup fields that differ."""
    return sorted(
        f.name for f in fields(ForecastSetup)
        if getattr(replay, f.name) != getattr(benchmark, f.name)
    )


def sample_origins(origins: Sequence[datetime], n: int, *, seed: int) -> list[datetime]:
    """``n`` origins drawn with ``seed`` from the sorted origins (all if fewer); sorted output."""
    if n < 1:
        raise ValueError(f"the sample size must be >= 1, got {n}")
    pool = sorted(origins)
    if n >= len(pool):
        return pool
    return sorted(random.Random(seed).sample(pool, n))


def _day_pick(day: date, n: int, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:reuse:{day.isoformat()}".encode()).hexdigest()
    return int(digest, 16) % n


def daily_origins(origins: Iterable[datetime], *, seed: int = REUSE_SAMPLE_SEED) -> list[datetime]:
    """One origin per local Madrid day of ``origins`` (sorted), drawn with ``seed`` inside the day.

    The pick of a day depends only on the seed, the day and that day's origins (review M-1).
    """
    by_day: dict[date, list[datetime]] = {}
    for t in sorted(origins):
        if t.tzinfo is None:
            raise ValueError(f"origins must be timezone-aware, got {t!r}")
        by_day.setdefault(t.astimezone(_MADRID).date(), []).append(t)
    return [ts[_day_pick(d, len(ts), seed)] for d, ts in sorted(by_day.items())]


def reuse_daily_origins(*, seed: int = REUSE_SAMPLE_SEED) -> list[datetime]:
    """The daily part of the registered sample: one origin per local day of the v window."""
    return daily_origins(v_window_origins(), seed=seed)


def boundary_origins(
    *,
    data_start_utc: datetime | None,
    empty_events: Sequence[tuple[datetime, datetime]],
    k_change_utc: Sequence[datetime],
    context_steps: int = REUSE_CONTEXT_STEPS,
) -> list[tuple[datetime, list[str]]]:
    """Boundary origins of the sample with their reasons, sorted (rule in the module docstring).

    ``data_start_utc``: first grid instant of the data (``None``: no data-start cases);
    ``empty_events``: half-open ``[start, end)`` events of empty grid steps; ``k_change_utc``: the
    grid instants of the first step with a new K. Only origins of the v window.

    The context of origin ``o`` is the half-open ``[o - context_steps x 5 min, o)``. It contains a
    hole ``[a, b)`` when ``a < o`` and ``b > o - context``; it contains a change of K at ``c`` when
    both the last old-K step ``c - 5 min`` and ``c`` are in it, i.e. ``o - context < c < o``.
    """
    origins = v_window_origins()
    reasons: dict[datetime, set[str]] = {}
    context = context_steps * GRID_STEP

    def _check(t: datetime) -> None:
        if t.tzinfo is None:
            raise ValueError(f"instants must be timezone-aware, got {t!r}")

    def first_after(t: datetime, reason: str, *, inclusive: bool = False) -> None:
        _check(t)
        hit = next((o for o in origins if (o >= t if inclusive else o > t)), None)
        if hit is not None:
            reasons.setdefault(hit, set()).add(reason)

    if data_start_utc is not None:
        first_after(data_start_utc, FIRST_AFTER_DATA_START)
        first_after(data_start_utc + context, FIRST_FULL_CONTEXT, inclusive=True)
    for start, end in empty_events:
        _check(start)
        _check(end)
        for o in origins:
            if start < o and end > o - context:
                reasons.setdefault(o, set()).add(CONTEXT_HAS_EMPTY_STEP)
    for change in k_change_utc:
        _check(change)
        for o in origins:
            if o - context < change < o:
                reasons.setdefault(o, set()).add(CONTEXT_HAS_K_CHANGE)
    return [(t, sorted(r)) for t, r in sorted(reasons.items())]


def reuse_sample(
    *,
    data_start_utc: datetime | None = None,
    empty_events: Sequence[tuple[datetime, datetime]] = (),
    k_change_utc: Sequence[datetime] = (),
) -> list[datetime]:
    """The registered sample (UTC, sorted, no repeats): daily origins + boundary origins."""
    boundary = boundary_origins(
        data_start_utc=data_start_utc, empty_events=empty_events, k_change_utc=k_change_utc
    )
    return sorted(set(reuse_daily_origins()) | {t for t, _ in boundary})


def _relative_difference(a: float, b: float) -> float:
    if not (math.isfinite(a) and math.isfinite(b)):
        return math.inf
    scale = max(abs(a), abs(b))
    return 0.0 if scale == 0.0 else abs(a - b) / scale


def _close(a: float, b: float, rtol: float, atol: float) -> bool:
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))


def forecasts_match(
    replay: Sequence[float],
    recomputed: Sequence[float],
    *,
    rtol: float = REUSE_RTOL,
    atol: float = 0.0,
) -> bool:
    """Same length and ``|a - b| <= atol + rtol * max(|a|, |b|)`` everywhere (non-finite: no
    match). ``atol`` is in slots; the check passes ``REUSE_ATOL_PER_K * K`` (review m-6)."""
    if len(replay) != len(recomputed):
        return False
    return all(_close(a, b, rtol, atol) for a, b in zip(replay, recomputed, strict=True))


def check_clean_reuse(
    replay_setup: ForecastSetup,
    benchmark_setup: ForecastSetup,
    pairs: Mapping[tuple[str, ...], tuple[Sequence[float], Sequence[float]]],
    *,
    capacities: Mapping[tuple[str, ...], float],
    rtol: float = REUSE_RTOL,
) -> dict[str, Any]:
    """Outcome of the check on the sampled pairs ``key -> (replay values, recomputed values)``;
    ``capacities[key]`` is the K in force at the pair's target (atol = 1e-6 x K)."""
    for key in pairs:
        k = capacities.get(key)
        if k is None or not math.isfinite(k) or k <= 0:
            raise ValueError(f"missing or invalid capacity for {key!r}: {k!r}")
    mismatched = sorted(
        k for k, (a, b) in pairs.items()
        if not forecasts_match(a, b, rtol=rtol, atol=REUSE_ATOL_PER_K * capacities[k])
    )
    diffs = [
        _relative_difference(x, y)
        for a, b in pairs.values() if len(a) == len(b)
        for x, y in zip(a, b, strict=True)
    ]
    setup = setup_mismatches(replay_setup, benchmark_setup)
    return {
        "reusable": bool(pairs) and not setup and not mismatched,
        "setup_mismatches": setup,
        "n_checked": len(pairs),
        "mismatched": [list(k) for k in mismatched],
        "max_relative_difference": max(diffs) if diffs else None,
        "rtol": rtol,
        "atol_per_K": REUSE_ATOL_PER_K,
    }


def clean_reuse_declaration(
    *,
    data_start_utc: datetime | None = None,
    empty_events: Sequence[tuple[datetime, datetime]] = (),
    k_change_utc: Sequence[datetime] = (),
) -> dict[str, Any]:
    """Registrable declaration of the reuse rule, its check and its sample (protocol output)."""
    boundary = boundary_origins(
        data_start_utc=data_start_utc, empty_events=empty_events, k_change_utc=k_change_utc
    )
    daily = reuse_daily_origins()
    sample = sorted(set(daily) | {t for t, _ in boundary})
    return {
        "rule": (
            "the forecast with the real input at each benchmark origin is reused from the "
            "replay when the setup is identical and a sample of origins fixed by rule, recomputed "
            "in the benchmark, matches it within the tolerance at every quantile, series, horizon "
            "and model"
        ),
        "identical_setup_fields": sorted(f.name for f in fields(ForecastSetup)),
        "rtol": REUSE_RTOL,
        "atol_per_K": REUSE_ATOL_PER_K,
        "tolerance_definition": (
            "|replay - recomputed| <= atol + rtol * max(|replay|, |recomputed|), atol = 1e-6 x K "
            "slots (K in force at the target; review 2026-12-19 m-6: quantiles clipped at 0)"
        ),
        "on_failure": "the clean forecast is recomputed in the benchmark for every origin",
        "sample_seed": REUSE_SAMPLE_SEED,
        "sample_rule": (
            "one origin per local Madrid day of the v window (6 Dec - 7 Jan), origin number "
            "int(sha256(f'{seed}:reuse:{day}')) mod n_day of the n_day origins of that day, with "
            "the registered seed; reads no data (review 2026-12-19 M-1)"
        ),
        "boundary_rule": (
            "plus, on the main-analysis series: the first origin after the data start (shortest "
            f"context); the first origin whose context of {REUSE_CONTEXT_STEPS} steps lies after "
            "the data start (first full context); and every origin o whose context "
            f"[o - {REUSE_CONTEXT_STEPS} x 5 min, o) contains an empty grid step of an event "
            "(hole runs of any series merged in time, as the q1 events) or a change of the "
            "capacity K (literal rule of review 2026-12-19 M-1). Only origins of the v window; "
            "fixed before any result; re-applied on the data of the whole window when the "
            "benchmark runs"
        ),
        "context_steps": REUSE_CONTEXT_STEPS,
        "n_daily_origins": len(daily),
        "n_boundary_origins": len(boundary),
        "boundary_origins": [
            {"origin_utc": t.isoformat(), "reasons": r} for t, r in boundary
        ],
        "boundary_data_start_utc": None if data_start_utc is None else data_start_utc.isoformat(),
        "sample_origins_utc": [t.isoformat() for t in sample],
        "cost_note": "the 72 days of the ordinary period are only a cost bound (D-038 5)",
        "ref": "D-038 5; D-037 review m-5; review 2026-12-19 M-1 (literal boundary rule), m-6",
    }
