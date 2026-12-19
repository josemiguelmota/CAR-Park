"""The spec's 19 predictive quantiles from a model's native ones (spec, "Distribución
predictiva común"; D-037 5, a declared deviation from "natively").

:func:`complete_quantiles` maps the native quantile levels/values of one forecast (one series, one
horizon, in slots) to the 19 levels 0.05, 0.10, ..., 0.95:

1. the native values are put in non-decreasing order first (monotone rearrangement; the identity
   when they already are), so crossing native quantiles never produce a crossing output;
2. a level that is native keeps its native value (Chronos-2 natively has all 19: identity);
3. a level strictly between two native levels is the linear interpolation in probability between
   them (TimesFM and Chronos-Bolt, deciles: 0.15 ... 0.85);
4. 0.05 and 0.95, when not native, are the model's median plus the empirical 0.05 / 0.95
   quantiles of its own recent residuals (observed - median; the spec's mechanism for the
   non-native models), with monotonicity forced: q0.05 <= the lowest covered level and q0.95 >=
   the highest one (the linear extrapolation of the tails was discarded, D-037 5);
5. every value is clipped to [0, K] (K = the capacity in force).

Any other level outside the native range is refused (not covered by D-037 5).

The residuals have a causal contract (D-038 4), enforced by :func:`select_tail_residuals`: only
residuals of the same model, series and horizon whose target publication was revealed at or before
the forecast instant t (``revealed_utc`` = ``fetched_utc`` of the target's publication, D-022), the
last :data:`RESIDUAL_WINDOW` = 288 of them, at least :data:`RESIDUAL_MIN` = 36. Cold start: the
residuals of the same model, car-park type and horizon pooled over the series (same filter and
window); if there are still fewer than 36, the tails are degenerate (q0.05 = q0.10, q0.95 = q0.90).
``tail_source`` records which of ``native``, ``series``, ``type_horizon`` or ``degenerate`` was
used. When 0.5 is native, the median used for the tails is the rearranged native 0.5 (D-037 review
m-3), not the value passed.

Each residual carries the capacity K in force at its target; it is normalised by that K and
rescaled with the K of the forecast (``r * K_now / K_target``; exactly ``r`` when both are equal),
so the cold start by type never mixes slots of series with different K and a change of K in a
series is followed (review 2026-12-19 m-2; the project rule "normalise with the K in force").

A malformed residual (naive ``target_utc`` or ``revealed_utc``, non-finite value, non-finite or
non-positive K) of the same model and horizon is discarded and counted (``n_discarded``), never
fatal to the forecast (review 2026-12-19 m-3). :func:`forecast_quantiles`, the replay/live entry
point, never raises: unusable inputs give ``values = None`` with the reason in ``error`` (D-038
4); ``values = None`` counts as UNAVAILABILITY of the forecast, not as abstention.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

__all__ = [
    "RESIDUAL_MIN",
    "RESIDUAL_WINDOW",
    "SPEC_QUANTILE_LEVELS",
    "QuantileForecast",
    "RevealedResidual",
    "TailResiduals",
    "complete_quantiles",
    "forecast_quantiles",
    "residual_contract_declaration",
    "select_tail_residuals",
]

RESIDUAL_WINDOW = 288  # D-038 4: the last 288 revealed residuals
RESIDUAL_MIN = 36  # D-038 4: minimum (the proposal's n_min)

SPEC_QUANTILE_LEVELS: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 20))
_TAILS = (0.05, 0.95)
_TOL = 1e-9


def _empirical_quantile(values: Sequence[float], p: float) -> float:
    """Linear-interpolation empirical quantile (type 7, as ``numpy.quantile`` by default)."""
    s = sorted(values)
    pos = p * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _native_index(levels: Sequence[float], p: float) -> int | None:
    for i, level in enumerate(levels):
        if abs(level - p) <= _TOL:
            return i
    return None


def complete_quantiles(
    native_levels: Sequence[float],
    native_values: Sequence[float],
    *,
    residuals: Sequence[float],
    median: float,
    capacity: float,
) -> tuple[float, ...]:
    """The 19 quantiles 0.05...0.95 of free slots for one forecast (see the module docstring)."""
    if len(native_levels) != len(native_values) or not native_levels:
        raise ValueError("native_levels and native_values must be non-empty and of equal length")
    if capacity <= 0:
        raise ValueError(f"capacity must be > 0, got {capacity}")
    order = sorted(range(len(native_levels)), key=lambda i: native_levels[i])
    levels = [float(native_levels[i]) for i in order]
    values = sorted(float(v) for v in native_values)  # monotone rearrangement (identity if sorted)

    out: dict[float, float] = {}
    for p in SPEC_QUANTILE_LEVELS:
        idx = _native_index(levels, p)
        if idx is not None:
            out[p] = values[idx]
            continue
        if p in _TAILS:
            continue  # filled from the residuals below
        upper = next((i for i, level in enumerate(levels) if level > p), None)
        if upper is None or upper == 0:
            raise ValueError(f"native levels {levels} do not cover the level {p}")
        lo, hi = upper - 1, upper
        w = (p - levels[lo]) / (levels[hi] - levels[lo])
        out[p] = values[lo] + w * (values[hi] - values[lo])

    missing = [p for p in _TAILS if p not in out]
    if missing:
        covered = sorted(out)
        mid_idx = _native_index(levels, 0.5)
        centre = values[mid_idx] if mid_idx is not None else median  # m-3: rearranged median
        finite = [r for r in residuals if math.isfinite(r)]
        if 0.05 in missing:
            # D-038 4: without residuals the tail is degenerate (q0.05 = the lowest covered).
            tail = centre + _empirical_quantile(finite, 0.05) if finite else math.inf
            out[0.05] = min(tail, out[covered[0]])
        if 0.95 in missing:
            tail = centre + _empirical_quantile(finite, 0.95) if finite else -math.inf
            out[0.95] = max(tail, out[covered[-1]])
    return tuple(min(max(out[p], 0.0), float(capacity)) for p in SPEC_QUANTILE_LEVELS)


@dataclass(frozen=True)
class RevealedResidual:
    """One residual ``observed - median`` (slots) of a past forecast and when it was revealed.

    ``revealed_utc`` is the ``fetched_utc`` of the target step's publication (D-022: a loss is
    known only after t + h, when the system has the target).
    """

    model: str
    series: str
    car_park_type: str
    horizon_min: int
    target_utc: datetime
    revealed_utc: datetime
    value: float
    capacity: float  # K in force at the target (review 2026-12-19 m-2)


@dataclass(frozen=True)
class TailResiduals:
    """The residuals chosen for the tails (in slots of the forecast's K), their origin
    (``series``, ``type_horizon``, ``degenerate``) and how many malformed ones were discarded."""

    values: tuple[float, ...]
    source: str
    n_discarded: int = 0


@dataclass(frozen=True)
class QuantileForecast:
    """Output of :func:`forecast_quantiles`: 19 values or ``None`` with ``error``."""

    values: tuple[float, ...] | None
    tail_source: str | None
    n_residuals: int
    error: str | None = None
    n_residuals_discarded: int = 0


def _require_aware(t: datetime) -> None:
    if t.tzinfo is None or t.utcoffset() is None:
        raise ValueError(f"t must be timezone-aware, got {t!r}")


def _is_aware(t: object) -> bool:
    return isinstance(t, datetime) and t.tzinfo is not None and t.utcoffset() is not None


def _well_formed(r: RevealedResidual) -> bool:
    """Aware instants, finite value, finite K > 0 (review m-3)."""
    try:
        return (
            _is_aware(r.target_utc) and _is_aware(r.revealed_utc)
            and math.isfinite(r.value) and math.isfinite(r.capacity) and r.capacity > 0
        )
    except TypeError:
        return False


def _rescaled(r: RevealedResidual, capacity: float) -> float:
    """The residual in slots of ``capacity``: ``r / K_target * K_now`` (exact when equal; m-2)."""
    return r.value if r.capacity == capacity else r.value / r.capacity * capacity


def _last_revealed(
    candidates: Iterable[RevealedResidual], t: datetime, capacity: float
) -> tuple[float, ...]:
    """Rescaled values of the last RESIDUAL_WINDOW (well-formed) residuals revealed at or before
    ``t``.

    The order is a total order on the residuals (reveal time, target time, series, value, K), so
    the result does not depend on the order of the pool.
    """
    known = sorted(
        (r for r in candidates if r.revealed_utc <= t),
        key=lambda r: (r.revealed_utc, r.target_utc, r.series, r.value, r.capacity),
    )
    return tuple(_rescaled(r, capacity) for r in known[-RESIDUAL_WINDOW:])


def select_tail_residuals(
    pool: Iterable[RevealedResidual],
    *,
    model: str,
    series: str,
    car_park_type: str,
    horizon_min: int,
    t: datetime,
    capacity: float,
) -> TailResiduals:
    """Residuals for the tails of a forecast made at ``t`` with capacity ``capacity`` (the K in
    force), in its slots (D-038 4; review m-2, m-3; see the module docstring)."""
    _require_aware(t)
    if not math.isfinite(capacity) or capacity <= 0:
        raise ValueError(f"capacity must be finite and > 0, got {capacity}")
    candidates = [r for r in pool if r.model == model and r.horizon_min == horizon_min]
    same = [r for r in candidates if _well_formed(r)]
    n_bad = len(candidates) - len(same)
    own = _last_revealed((r for r in same if r.series == series), t, capacity)
    if len(own) >= RESIDUAL_MIN:
        return TailResiduals(own, "series", n_bad)
    pooled = _last_revealed((r for r in same if r.car_park_type == car_park_type), t, capacity)
    if len(pooled) >= RESIDUAL_MIN:
        return TailResiduals(pooled, "type_horizon", n_bad)
    return TailResiduals((), "degenerate", n_bad)


def _input_error(
    native_levels: Sequence[float], native_values: Sequence[float], median: float | None,
    capacity: float,
) -> str | None:
    if not native_levels or len(native_levels) != len(native_values):
        return "native_levels and native_values must be non-empty and of equal length"
    if not all(math.isfinite(float(v)) for v in (*native_levels, *native_values)):
        return "non-finite native quantile"
    if median is not None and not math.isfinite(median):
        return "non-finite median"
    if not math.isfinite(capacity) or capacity <= 0:
        return f"capacity must be finite and > 0, got {capacity}"
    return None


def forecast_quantiles(
    native_levels: Sequence[float],
    native_values: Sequence[float],
    *,
    pool: Iterable[RevealedResidual],
    capacity: float,
    model: str,
    series: str,
    car_park_type: str,
    horizon_min: int,
    t: datetime,
    median: float | None = None,
) -> QuantileForecast:
    """The 19 quantiles of one forecast made at ``t`` with causal tails; never raises (D-038 4).

    ``median`` is needed only when 0.5 is not a native level; otherwise the rearranged native 0.5
    is used.
    """
    try:
        error = _input_error(native_levels, native_values, median, capacity)
        if error is not None:
            return QuantileForecast(None, None, 0, error)
        levels = [float(x) for x in native_levels]
        tails_native = all(_native_index(levels, p) is not None for p in _TAILS)
        if tails_native:
            tails = TailResiduals((), "native")
        else:
            tails = select_tail_residuals(
                pool, model=model, series=series, car_park_type=car_park_type,
                horizon_min=horizon_min, t=t, capacity=capacity,
            )
        if median is None and _native_index(levels, 0.5) is None and tails.values:
            return QuantileForecast(
                None, None, 0, "0.5 is not native and no median was given",
                n_residuals_discarded=tails.n_discarded,
            )
        values = complete_quantiles(
            levels, native_values, residuals=tails.values,
            median=0.0 if median is None else median, capacity=capacity,
        )
        return QuantileForecast(
            values, tails.source, len(tails.values), n_residuals_discarded=tails.n_discarded
        )
    except (ValueError, TypeError, ArithmeticError) as exc:  # D-038 4: never raise in replay/live
        return QuantileForecast(None, None, 0, f"{type(exc).__name__}: {exc}")


def residual_contract_declaration() -> dict[str, Any]:
    """Registrable declaration of the residual contract (protocol output; D-038 4)."""
    return {
        "residuals": (
            "observed - median (slots) of the same model, series and horizon, revealed at or "
            "before the forecast instant t (revealed = fetched_utc of the target's publication)"
        ),
        "window": RESIDUAL_WINDOW,
        "minimum": RESIDUAL_MIN,
        "cold_start": (
            "the same model, car-park type and horizon pooled over the series, same filter and "
            "window; if still fewer than the minimum: q0.05 = q0.10 and q0.95 = q0.90"
        ),
        "tail_source_values": ["native", "series", "type_horizon", "degenerate"],
        "capacity_normalisation": (
            "each residual is divided by the K in force at its target and multiplied by the K of "
            "the forecast (identity when equal), in the series and in the cold start by type: "
            "no slots of series with different K are mixed (review 2026-12-19 m-2)"
        ),
        "malformed_residuals": (
            "a residual of the same model and horizon with a naive instant, a non-finite value or "
            "a non-finite or non-positive K is discarded and counted (n_residuals_discarded); it "
            "never voids the forecast (review 2026-12-19 m-3)"
        ),
        "values_none": (
            "values = None (unusable inputs) counts as unavailability of the forecast, not as "
            "abstention"
        ),
        "crossing_native_quantiles": "rearranged (monotone rearrangement); the median used for "
        "the tails is the rearranged native 0.5",
        "never_raises": "forecast_quantiles returns values = None with the reason instead",
        "ref": "D-038 4; D-037 5",
    }
