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

Any other level outside the native range is refused (not covered by D-037 5). Pure function: the
caller passes the residuals known at the forecast instant (causality is the caller's contract).
"""

from __future__ import annotations

from collections.abc import Sequence

__all__ = ["SPEC_QUANTILE_LEVELS", "complete_quantiles"]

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
        if not residuals:
            raise ValueError(
                f"levels {missing} are not native: recent residuals are needed (D-037 5)"
            )
        covered = sorted(out)
        if 0.05 in missing:
            tail = median + _empirical_quantile(residuals, 0.05)
            out[0.05] = min(tail, out[covered[0]])
        if 0.95 in missing:
            tail = median + _empirical_quantile(residuals, 0.95)
            out[0.95] = max(tail, out[covered[-1]])
    return tuple(min(max(out[p], 0.0), float(capacity)) for p in SPEC_QUANTILE_LEVELS)
