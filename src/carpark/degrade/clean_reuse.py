"""Reuse of the replay's clean forecast in the degradation benchmark (D-038 5; D-037 review m-5).

Each origin of the benchmark needs the forecast with the real input X. It is reused from the
replay (the models are deterministic) only when:

1. the setup is identical: context length, model revision, dtype and batch mode
   (:class:`ForecastSetup`, :func:`setup_mismatches`);
2. a seeded sample of origins (:func:`sample_origins`) recomputed in the benchmark matches the
   replay within the relative tolerance :data:`REUSE_RTOL` = 1e-5 at every quantile
   (:func:`forecasts_match`). The sample (:func:`reuse_sample`) is :data:`REUSE_SAMPLE_SIZE` = 33
   origins (as many as local days in the v window, so the check costs about one day of origins)
   drawn from the v-estimation origins with :data:`REUSE_SAMPLE_SEED` = 20261219, the registered
   origin seed; each sampled origin is checked for every model, series, horizon and quantile.

Otherwise the clean forecast is recomputed in the benchmark (one forecast more per 26 perturbed
ones).
This module is the registrable specification and its check; the real run comes with the benchmark.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import datetime
from typing import Any

from carpark.degrade.origins import BENCHMARK_ORIGIN_SEED
from carpark.degrade.vulnerability import V_ORIGINS_END, V_ORIGINS_START, v_estimation_origins

__all__ = [
    "REUSE_RTOL",
    "REUSE_SAMPLE_SEED",
    "REUSE_SAMPLE_SIZE",
    "ForecastSetup",
    "check_clean_reuse",
    "clean_reuse_declaration",
    "forecasts_match",
    "reuse_sample",
    "sample_origins",
    "setup_mismatches",
]

REUSE_RTOL = 1e-5  # D-038 5
# Sample of the check: one origin per local day of the v window on average (6 Dec - 7 Jan = 33
# days), drawn with the registered origin seed (D-038 6).
REUSE_SAMPLE_SIZE = (V_ORIGINS_END.date() - V_ORIGINS_START.date()).days
REUSE_SAMPLE_SEED = BENCHMARK_ORIGIN_SEED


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


def reuse_sample() -> list[datetime]:
    """The registered sample of origins (UTC, sorted) at which the clean forecast is recomputed."""
    return sample_origins(v_estimation_origins(), REUSE_SAMPLE_SIZE, seed=REUSE_SAMPLE_SEED)


def _relative_difference(a: float, b: float) -> float:
    if not (math.isfinite(a) and math.isfinite(b)):
        return math.inf
    scale = max(abs(a), abs(b))
    return 0.0 if scale == 0.0 else abs(a - b) / scale


def forecasts_match(
    replay: Sequence[float], recomputed: Sequence[float], *, rtol: float = REUSE_RTOL
) -> bool:
    """Same length and ``|a - b| <= rtol * max(|a|, |b|)`` everywhere (non-finite: no match)."""
    if len(replay) != len(recomputed):
        return False
    return all(_relative_difference(a, b) <= rtol for a, b in zip(replay, recomputed, strict=True))


def check_clean_reuse(
    replay_setup: ForecastSetup,
    benchmark_setup: ForecastSetup,
    pairs: Mapping[tuple[str, ...], tuple[Sequence[float], Sequence[float]]],
    *,
    rtol: float = REUSE_RTOL,
) -> dict[str, Any]:
    """Outcome of the check on the sampled pairs ``key -> (replay values, recomputed values)``."""
    mismatched = sorted(k for k, (a, b) in pairs.items() if not forecasts_match(a, b, rtol=rtol))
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
    }


def clean_reuse_declaration() -> dict[str, Any]:
    """Registrable declaration of the reuse rule and its check (protocol output)."""
    return {
        "rule": (
            "the forecast with the real input at each benchmark origin is reused from the "
            "replay when the setup is identical and a seeded sample of origins recomputed in the "
            "benchmark matches it within rtol at every quantile, series and horizon"
        ),
        "identical_setup_fields": sorted(f.name for f in fields(ForecastSetup)),
        "rtol": REUSE_RTOL,
        "tolerance_definition": "|replay - recomputed| <= rtol * max(|replay|, |recomputed|)",
        "on_failure": "the clean forecast is recomputed in the benchmark for every origin",
        "sample_size": REUSE_SAMPLE_SIZE,
        "sample_seed": REUSE_SAMPLE_SEED,
        "sample_size_note": (
            "origins drawn without replacement from the v-estimation origins (6 Dec - 7 Jan, "
            "Madrid) with the registered origin seed; as many as local days in that window; each "
            "sampled origin is checked for every model, series, horizon and quantile"
        ),
        "sample_origins_utc": [t.isoformat() for t in reuse_sample()],
        "cost_note": "the 72 days of the ordinary period are only a cost bound (D-038 5)",
        "ref": "D-038 5; D-037 review m-5",
    }
