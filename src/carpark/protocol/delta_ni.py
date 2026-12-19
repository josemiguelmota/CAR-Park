"""Protocol value: the non-inferiority margin Delta_NI against B8 (spec §"Criterios de éxito", H2;
D-048).

Spec rule: Delta_NI is half of the weekly variability of B8's cumulative loss in the development
period, capped at 2 %. The development period (6-18 Dec) has no two full weeks, so D-048 estimates
the weekly variability with a block bootstrap of 1-day blocks:

1. **Days.** Only COMPLETE local Madrid days count: a day that starts at or after the first datum
   and whose last grid step starts before the data cut (:func:`complete_days`). With the 19 Dec
   base this drops 6 Dec (the first datum is at 00:35 local) and keeps 7-18 Dec (12 days). A day with an
   incident (16 Dec, DNS outage, D-039) is a real day and is kept: its unscored steps simply add
   no loss.
2. **Daily loss.** Each revealed loss (MAE normalised by the K in force, D-022, out-of-range
   targets excluded, D-027 b / D-043) is assigned to the local day of its TARGET step ``s + h``,
   the instant it measures; the daily loss is the SUM of the losses of that day
   (:func:`daily_losses`). The aggregate daily loss sums every main-analysis series and horizon.
3. **Bootstrap.** ``B`` = :data:`N_REPLICATES` replicates, each a week of
   :data:`WEEK_DAYS` days drawn with replacement among the complete days (numpy PCG64,
   :data:`DELTA_NI_SEED`); the weekly loss is the sum of the 7 daily losses
   (:func:`bootstrap_weekly`).
4. **Variability.** CV = standard deviation (ddof = 1) / mean of the weekly losses
   (:func:`coefficient_of_variation`); Delta_NI = min(0.5 x CV, 0.02) (:func:`delta_ni_from_cv`).
5. **Stability (reported, not registered).** The same with ``B`` = :data:`STABILITY_REPLICATES`
   and with 3 seeds derived from the registered one (:func:`derived_seeds`).

The registered value is the aggregate one with the registered seed; the values per horizon and
per car-park type are informative. This module is the estimator: it takes the per-(series, type,
horizon) loss rows of B8 and reads no data itself (D-015).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from carpark.data.grid import GRID_STEP

__all__ = [
    "DELTA_NI_CAP",
    "DELTA_NI_SEED",
    "HALF",
    "N_REPLICATES",
    "STABILITY_REPLICATES",
    "WEEK_DAYS",
    "DailyLosses",
    "bootstrap_weekly",
    "coefficient_of_variation",
    "complete_days",
    "compute_delta_ni",
    "daily_losses",
    "delta_ni_from_cv",
    "derived_seeds",
]

DELTA_NI_SEED = 20261219  # D-048: registered seed of the bootstrap
N_REPLICATES = 10_000  # D-048: replicates of the registered value
STABILITY_REPLICATES = 2_000  # stability check only
N_DERIVED_SEEDS = 3  # stability check only
WEEK_DAYS = 7
HALF = 0.5  # spec: "la mitad de esa variabilidad"
DELTA_NI_CAP = 0.02  # spec: "sin superar el 2 %"

_MADRID = ZoneInfo("Europe/Madrid")

LossRows = Iterable[tuple[datetime, float]]
LossKey = tuple[str, str, int]  # (section_guid, car-park type, horizon in minutes)


def _aware(t: datetime) -> datetime:
    if t.tzinfo is None or t.utcoffset() is None:
        raise ValueError(f"instants must be timezone-aware, got {t!r}")
    return t


def _local_midnight(d: date) -> datetime:
    return datetime.combine(d, time(0, 0), tzinfo=_MADRID)


def complete_days(
    data_start_utc: datetime, data_cut_utc: datetime
) -> tuple[list[date], dict[date, str]]:
    """Complete local Madrid days inside ``[data_start, data_cut]`` and the excluded edge days.

    A day is complete when it starts at or after the first datum and its last 5-minute step
    (``23:55``-``24:00`` local) starts before the data cut, i.e. every grid step of the day lies in
    the data span (the cut is the last capture attempt, 23:59:02 local on 18 Dec, D-032 H-1).
    Returns the sorted complete days and ``{excluded day: reason}`` for the partial edge days.
    """
    start, cut = _aware(data_start_utc), _aware(data_cut_utc)
    first = start.astimezone(_MADRID).date()
    days: list[date] = []
    excluded: dict[date, str] = {}
    d = first
    while _local_midnight(d) < cut:  # a day that starts at the cut has no data at all
        lo, hi = _local_midnight(d), _local_midnight(d + timedelta(days=1))
        if lo < start:
            excluded[d] = (
                f"starts before the first datum ({start.astimezone(_MADRID):%H:%M} local)"
            )
        elif hi - GRID_STEP >= cut:
            excluded[d] = (
                f"its last step starts at or after the data cut "
                f"({cut.astimezone(_MADRID):%H:%M:%S} local)"
            )
        else:
            days.append(d)
        d += timedelta(days=1)
    return days, excluded


@dataclass(frozen=True)
class DailyLosses:
    """Sum of the scored losses per complete day, with the bookkeeping of what was left out."""

    sums: dict[date, float]
    n_scored: dict[date, int]
    n_unscored: int  # rows of a complete day with a non-finite loss (D-027 b / D-043)
    n_outside_days: int  # rows whose target is not on a complete day


def daily_losses(rows: LossRows, days: Sequence[date]) -> DailyLosses:
    """Sum the finite losses per local day of the TARGET instant, on the given days only."""
    wanted = set(days)
    sums = dict.fromkeys(sorted(wanted), 0.0)
    n_scored = dict.fromkeys(sorted(wanted), 0)
    n_unscored = n_outside = 0
    for target, loss in rows:
        d = _aware(target).astimezone(_MADRID).date()
        if d not in wanted:
            n_outside += 1
            continue
        if not np.isfinite(loss):
            n_unscored += 1
            continue
        sums[d] += float(loss)
        n_scored[d] += 1
    return DailyLosses(sums, n_scored, n_unscored, n_outside)


def bootstrap_weekly(
    daily: Sequence[float], *, n_replicates: int, seed: int, week_days: int = WEEK_DAYS
) -> NDArray[np.float64]:
    """Weekly losses of ``n_replicates`` weeks of ``week_days`` days drawn with replacement."""
    values = np.asarray(daily, dtype=float)
    if values.size == 0:
        raise ValueError("no complete day to resample")
    if n_replicates < 2:
        raise ValueError("at least 2 replicates are needed")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_replicates, week_days))
    weekly: NDArray[np.float64] = values[idx].sum(axis=1)
    return weekly


def coefficient_of_variation(weekly: NDArray[np.float64]) -> float:
    """CV = standard deviation (ddof = 1) / mean of the weekly losses."""
    mean = float(np.mean(weekly))
    if not mean > 0.0:
        raise ValueError(f"the mean weekly loss must be positive, got {mean}")
    return float(np.std(weekly, ddof=1)) / mean


def delta_ni_from_cv(cv: float) -> float:
    """Delta_NI = min(0.5 x CV, 0.02) (spec, H2 criteria table; D-048)."""
    return min(HALF * cv, DELTA_NI_CAP)


def derived_seeds(seed: int, n: int = N_DERIVED_SEEDS) -> list[int]:
    """``n`` seeds derived from ``seed`` as ``int(sha256(f"{seed}:delta_ni:{i}")) mod 2**32``."""
    return [
        int(hashlib.sha256(f"{seed}:delta_ni:{i}".encode()).hexdigest(), 16) % 2**32
        for i in range(1, n + 1)
    ]


def _estimate(daily: Mapping[date, float], *, n_replicates: int, seed: int) -> dict[str, Any]:
    values = [daily[d] for d in sorted(daily)]
    weekly = bootstrap_weekly(values, n_replicates=n_replicates, seed=seed)
    cv = coefficient_of_variation(weekly)
    return {
        "seed": seed,
        "n_replicates": n_replicates,
        "weekly_loss_mean": float(np.mean(weekly)),
        "weekly_loss_sd": float(np.std(weekly, ddof=1)),
        "cv": cv,
        "half_cv": HALF * cv,
        "delta_ni": delta_ni_from_cv(cv),
        "capped": HALF * cv > DELTA_NI_CAP,
    }


def _sum_daily(parts: Iterable[DailyLosses], days: Sequence[date]) -> tuple[dict[date, float], int]:
    total = dict.fromkeys(days, 0.0)
    n = 0
    for p in parts:
        for d in days:
            total[d] += p.sums[d]
            n += p.n_scored[d]
    return total, n


def compute_delta_ni(
    loss_rows: Mapping[LossKey, LossRows],
    *,
    data_start_utc: datetime,
    data_cut_utc: datetime,
    seed: int = DELTA_NI_SEED,
    n_replicates: int = N_REPLICATES,
    stability_replicates: int = STABILITY_REPLICATES,
) -> dict[str, Any]:
    """Delta_NI from B8's loss rows per ``(section_guid, type, horizon_min)`` (module docstring).

    ``value`` is the registered aggregate (all series and horizons, registered seed and ``B``);
    ``by_horizon`` and ``by_type`` are informative; ``stability`` repeats the aggregate with
    ``stability_replicates`` and with 3 derived seeds.
    """
    days, excluded = complete_days(data_start_utc, data_cut_utc)
    if not days:
        raise ValueError("no complete local day in the data span")
    per_key = {k: daily_losses(rows, days) for k, rows in sorted(loss_rows.items())}

    def block(keys: list[LossKey], with_daily: bool) -> dict[str, Any]:
        daily, n = _sum_daily((per_key[k] for k in keys), days)
        out = _estimate(daily, n_replicates=n_replicates, seed=seed)
        out["n_scored_losses"] = n
        out["n_series_horizon_pairs"] = len(keys)
        if with_daily:
            out["daily_loss"] = {d.isoformat(): v for d, v in sorted(daily.items())}
            n_by_day = dict.fromkeys(days, 0)
            for k in keys:
                for d in days:
                    n_by_day[d] += per_key[k].n_scored[d]
            out["daily_n_scored"] = {d.isoformat(): v for d, v in sorted(n_by_day.items())}
        return out

    keys = sorted(per_key)
    aggregate = block(keys, with_daily=True)
    horizons = sorted({k[2] for k in keys})
    types = sorted({k[1] for k in keys})
    daily_all, _ = _sum_daily((per_key[k] for k in keys), days)
    stability = {
        "b_small": _estimate(daily_all, n_replicates=stability_replicates, seed=seed),
        "seeds": [
            _estimate(daily_all, n_replicates=n_replicates, seed=s)
            for s in derived_seeds(seed)
        ],
    }
    return {
        "value": aggregate["delta_ni"],
        "aggregate": aggregate,
        "by_horizon": {
            str(h): block([k for k in keys if k[2] == h], with_daily=True) for h in horizons
        },
        "by_type": {
            t: block([k for k in keys if k[1] == t], with_daily=True) for t in types
        },
        "stability": stability,
        "days": {
            "used": [d.isoformat() for d in days],
            "excluded": {d.isoformat(): r for d, r in sorted(excluded.items())},
            "rule": (
                "a local Madrid day counts when it starts at or after the first datum and its "
                "last 5-minute step starts before the data cut; days with incidents (16 Dec, DNS outage, D-039) are "
                "real days and are kept"
            ),
        },
        "unscored_rows": sum(p.n_unscored for p in per_key.values()),
        "rows_outside_complete_days": sum(p.n_outside_days for p in per_key.values()),
        "estimator": {
            "loss": "MAE normalised by the K in force at the target (D-022; F<0 or F>K excluded, "
                    "D-027 b, D-043)",
            "day_of_a_loss": "local Madrid day of the target step s + h",
            "daily_loss": "sum of the scored losses of the day",
            "aggregate": "sum over every main-analysis series and horizon (assumption to "
                         "ratify: the CV of the total, not the mean of per-pair CVs)",
            "replicate": f"{WEEK_DAYS} complete days drawn with replacement (1-day blocks)",
            "variability": "CV = sd (ddof 1) / mean of the weekly losses",
            "delta_ni": f"min({HALF} x CV, {DELTA_NI_CAP})",
            "rng": "numpy default_rng (PCG64)",
            "seed": seed,
            "n_replicates": n_replicates,
            "ref": "spec H2 criteria table; D-048",
        },
    }
