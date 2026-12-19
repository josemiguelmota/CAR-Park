"""Common loss helpers for the selector and the evaluation (spec §"Puntuación del selector").

The selector's loss is the MAE normalised by the capacity K in force at each instant (spec rule
"capacidad variable"). MSE normalised by K is also provided for diagnostics. Both helpers are pure
and work on scalars or 1-D numeric sequences so they can be reused by the replay (per-step losses)
and by any downstream aggregation (recent risk R, uncertainty U).

A non-positive K yields ``NaN`` (undefined normalisation) rather than crashing: holes in the grid
and malformed capacities must bubble up to the caller, not be silently clipped (rule 9).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "mae_normalized",
    "mae_normalized_with_mask",
    "mse_normalized",
    "mse_normalized_with_mask",
    "observed_free_event",
    "out_of_range_mask",
    "per_step_absolute_error",
]

_ArrayLike = Sequence[float] | NDArray[Any] | float


def _as_array(x: _ArrayLike) -> NDArray[np.float64]:
    return np.asarray(x, dtype=float)


def per_step_absolute_error(
    y_true: _ArrayLike,
    y_hat: _ArrayLike,
    k: _ArrayLike,
) -> NDArray[np.float64]:
    """Return ``|y_hat - y_true| / K`` for each step; ``NaN`` where K<=0 or any value NaN."""
    yt = _as_array(y_true)
    yh = _as_array(y_hat)
    kk = _as_array(k)
    with np.errstate(divide="ignore", invalid="ignore"):
        out: NDArray[np.float64] = np.where(kk > 0, np.abs(yh - yt) / kk, np.nan)
    return out


def out_of_range_mask(
    y_true: _ArrayLike,
    k: _ArrayLike,
) -> NDArray[np.bool_]:
    """D-027 / D-043: steps with F<0 or F>K (out of physical range). Rule 9: never clip."""
    yt = _as_array(y_true)
    kk = _as_array(k)
    with np.errstate(invalid="ignore"):
        mask: NDArray[np.bool_] = (yt < 0.0) | (yt > kk)
    return mask


def observed_free_event(free: float | None) -> bool | None:
    """Observed outcome of P_free = P(F >= 1) (spec §"Calibración"): ``F >= 1``.

    D-027: ``F < 0`` counts as "no free slot"; D-043: ``F > K`` counts as "a free slot". Both
    follow from ``F >= 1`` with no clipping (rule 9). ``None`` (no observation) gives ``None``.
    """
    if free is None:
        return None
    return bool(free >= 1)


def _safe_nanmean(x: NDArray[np.float64]) -> float:
    if x.size == 0 or np.all(np.isnan(x)):
        return float("nan")
    with np.errstate(invalid="ignore"):
        return float(np.nanmean(x))


def mae_normalized(
    y_true: _ArrayLike,
    y_hat: _ArrayLike,
    k: _ArrayLike,
) -> float:
    """Mean per-step MAE normalised by K (spec, "pérdida del selector"). Option (a)."""
    errors = per_step_absolute_error(y_true, y_hat, k)
    return _safe_nanmean(errors)


def mse_normalized(
    y_true: _ArrayLike,
    y_hat: _ArrayLike,
    k: _ArrayLike,
) -> float:
    """Mean per-step squared error normalised by K (diagnostic). Option (a)."""
    yt = _as_array(y_true)
    yh = _as_array(y_hat)
    kk = _as_array(k)
    with np.errstate(divide="ignore", invalid="ignore"):
        err: NDArray[np.float64] = np.where(kk > 0, ((yh - yt) / kk) ** 2, np.nan)
    return _safe_nanmean(err)


def mae_normalized_with_mask(
    y_true: _ArrayLike,
    y_hat: _ArrayLike,
    k: _ArrayLike,
) -> tuple[float, float, int]:
    """D-027 option (b), extended to F>K by D-043: MAE excluding F<0 or F>K steps.

    Returns ``(mae_main, mae_sensitivity, n_excluded)`` where ``mae_main`` drops out-of-range
    steps (principal loss) and ``mae_sensitivity`` keeps them (option a, reported for comparison).
    """
    errors = per_step_absolute_error(y_true, y_hat, k)
    mask = out_of_range_mask(y_true, k)
    n_excluded = int(mask.sum())
    main = errors.copy()
    main[mask] = np.nan
    return _safe_nanmean(main), _safe_nanmean(errors), n_excluded


def mse_normalized_with_mask(
    y_true: _ArrayLike,
    y_hat: _ArrayLike,
    k: _ArrayLike,
) -> tuple[float, float, int]:
    """D-027 option (b) for MSE; same return shape as :func:`mae_normalized_with_mask`."""
    yt = _as_array(y_true)
    yh = _as_array(y_hat)
    kk = _as_array(k)
    with np.errstate(divide="ignore", invalid="ignore"):
        err: NDArray[np.float64] = np.where(kk > 0, ((yh - yt) / kk) ** 2, np.nan)
    mask = out_of_range_mask(y_true, k)
    n_excluded = int(mask.sum())
    main = err.copy()
    main[mask] = np.nan
    return _safe_nanmean(main), _safe_nanmean(err), n_excluded
