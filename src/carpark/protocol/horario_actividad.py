"""Protocol value: per-series activity window of q2 (spec §4 q2; D-036 2).

Main method, ``quiet_8h``. From the steps of the cut development period only (causal: the
profile never sees a step after the cut), the hourly profile is the mean ``|F_t - F_{t-1}| / K_t``
per local Madrid hour over strictly contiguous, in-range pairs (M-1; D-027 b). The quiet block is
the ``quiet_hours`` (default 8) consecutive CIRCULAR local hours with the lowest mean of the hourly
profile; the activity window is its complement, ``[open_local, close_local)``, which may cross
midnight (``open_local > close_local``; the detector reads it as ``[open, 24) U [0, close)``).
Fixed rules:

* an hour without any contiguous pair in the period counts as 0 (no observed activity);
* ties (exactly equal block means) go to the smallest start hour in 0..23;
* a series whose profile is empty or all 0 (no activity at all, e.g. a frozen counter) has no
  window (``null`` + a note), as before;
* by construction the window is never 0-24.

Registered sensitivities, computed in the same output (D-036 2):

* ``quiet_6h``: the same rule with a 6-hour block;
* ``detectability``: an hour is active when the probability of a change in 5 min,
  P(dF != 0) over the same contiguous in-range pairs, exceeds 0.32 (about 1 - 0.01^(1/12): an hour
  without change would have probability < 1 % under independence); the window is the complement
  of the longest circular block of inactive hours (ties: smallest start hour); no active hour gives
  ``null``; 24 active hours give 0-24 (allowed for this sensitivity only).

A 0-24 main window is flagged (``window_24h``); :mod:`scripts.run_protocol` makes it an error
outside ``--provisional`` (D-036 2).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from carpark.data.grid import GRID_STEP, GridStep

__all__ = [
    "ALTERNATIVES_EXPLORED",
    "DEFAULT_QUIET_HOURS",
    "DETECTABILITY_P_CHANGE",
    "SENSITIVITY_QUIET_HOURS",
    "ActivityWindow",
    "compute_detectability_window",
    "compute_group",
    "compute_quiet_window",
]

_MADRID = ZoneInfo("Europe/Madrid")
DEFAULT_QUIET_HOURS = 8  # D-036 2: main method quiet_8h
SENSITIVITY_QUIET_HOURS = 6  # D-036 2: registered sensitivity quiet_6h
DETECTABILITY_P_CHANGE = 0.32  # D-036 2: hour active if P(change in 5 min) > 0.32

# D-036 2: the 13 alternatives explored on the development data before choosing quiet_8h (the
# choice follows the purpose of the window, not the number of episodes it yields).
ALTERNATIVES_EXPLORED: tuple[str, ...] = (
    "abs_0.002_linear",
    "rel_0.10_of_peak_linear",
    "rel_0.20_of_peak_linear",
    "rel_0.30_of_peak_linear",
    "abs_0.005_linear",
    "abs_0.010_linear",
    "range_0.20_linear",
    "type_pooled_rel_0.20_linear",
    "rel_0.20_of_peak_circular",
    "rel_0.30_of_peak_circular",
    "abs_0.005_circular",
    "quiet_6h",
    "quiet_8h",
)


@dataclass(frozen=True)
class ActivityWindow:
    """``[open_local, close_local)`` (may cross midnight) or ``None`` if not identifiable."""

    open_local: int | None
    close_local: int | None
    note: str | None = None
    quiet_start_local: int | None = None
    quiet_mean: float | None = None


def _contiguous_pairs(steps: list[GridStep]) -> list[tuple[int, float, bool]]:
    """``(local hour, |dF|/K, changed)`` of every strictly contiguous pair of admissible steps.

    A pair counts only when both steps are filled and in range and their grid instants are exactly
    ``GRID_STEP`` apart (M-1): a hole does not contribute a spurious jump across the gap; an
    ``out_of_range`` step (F < 0 or F > K) breaks the chain in both roles (D-027 b). The hour is
    the local Madrid hour of the second step.
    """
    out: list[tuple[int, float, bool]] = []
    prev: GridStep | None = None
    for step in steps:
        if (
            step.is_empty
            or step.free is None
            or step.total is None
            or step.total <= 0
            or step.out_of_range
        ):
            prev = None
            continue
        if (
            prev is not None
            and prev.free is not None
            and (step.grid_utc - prev.grid_utc) == GRID_STEP
        ):
            diff = abs(step.free - prev.free)
            out.append((step.grid_utc.astimezone(_MADRID).hour, diff / step.total, diff != 0))
        prev = step
    return out


def _hourly_mean_profile(steps: list[GridStep]) -> dict[int, float]:
    """Mean |dF|/K per local Madrid hour over the contiguous admissible pairs."""
    totals: dict[int, float] = {}
    counts: dict[int, int] = {}
    for hour, jump, _ in _contiguous_pairs(steps):
        totals[hour] = totals.get(hour, 0.0) + jump
        counts[hour] = counts.get(hour, 0) + 1
    return {h: totals[h] / counts[h] for h in sorted(totals)}


def _hourly_change_probability(steps: list[GridStep]) -> dict[int, float]:
    """P(dF != 0) per local Madrid hour over the contiguous admissible pairs."""
    changes: dict[int, int] = {}
    counts: dict[int, int] = {}
    for hour, _, changed in _contiguous_pairs(steps):
        changes[hour] = changes.get(hour, 0) + int(changed)
        counts[hour] = counts.get(hour, 0) + 1
    return {h: changes[h] / counts[h] for h in sorted(counts)}


def _complement(block_start: int, block_hours: int) -> tuple[int, int]:
    """Activity window ``(open, close)`` complementary to a circular block of inactive hours."""
    open_local = (block_start + block_hours) % 24
    close_local = block_start if block_start != 0 else 24
    return open_local, close_local


def compute_quiet_window(
    steps: list[GridStep], *, quiet_hours: int = DEFAULT_QUIET_HOURS
) -> ActivityWindow:
    """Complement of the ``quiet_hours`` circular hours with the lowest mean |dF|/K (D-036 2)."""
    if not 1 <= quiet_hours <= 23:
        raise ValueError(f"quiet_hours must be in 1..23, got {quiet_hours}")
    profile = _hourly_mean_profile(steps)
    if not profile:
        return ActivityWindow(None, None, note="no admissible contiguous pairs to profile")
    if all(v == 0.0 for v in profile.values()):
        return ActivityWindow(None, None, note="flat series: no change in any hour")
    best_start = 0
    best_sum = float("inf")
    for start in range(24):  # ascending: a strict '<' keeps the smallest start on ties
        block_sum = 0.0
        for k in range(quiet_hours):
            block_sum += profile.get((start + k) % 24, 0.0)
        if block_sum < best_sum:
            best_start, best_sum = start, block_sum
    open_local, close_local = _complement(best_start, quiet_hours)
    return ActivityWindow(
        open_local, close_local, quiet_start_local=best_start, quiet_mean=best_sum / quiet_hours
    )


def compute_detectability_window(
    steps: list[GridStep], *, p_change: float = DETECTABILITY_P_CHANGE
) -> ActivityWindow:
    """Complement of the longest circular block of hours with P(change) <= ``p_change``."""
    probs = _hourly_change_probability(steps)
    if not probs:
        return ActivityWindow(None, None, note="no admissible contiguous pairs to profile")
    active = [probs.get(h, 0.0) > p_change for h in range(24)]
    if not any(active):
        return ActivityWindow(
            None, None, note=f"no hour with P(change) > {p_change}: q2 not identifiable"
        )
    if all(active):
        return ActivityWindow(0, 24, note="every hour detectable")
    best_start, best_len = 0, 0
    for start in range(24):  # a block starts at an inactive hour preceded by an active one
        if active[start] or not active[(start - 1) % 24]:
            continue
        length = 0
        while not active[(start + length) % 24]:
            length += 1
        if length > best_len:
            best_start, best_len = start, length
    open_local, close_local = _complement(best_start, best_len)
    return ActivityWindow(open_local, close_local, quiet_start_local=best_start)


def _window_fields(window: ActivityWindow) -> dict[str, Any]:
    return {
        "open_local": window.open_local,
        "close_local": window.close_local,
        "crosses_midnight": (
            window.open_local is not None
            and window.close_local is not None
            and window.open_local > window.close_local
        ),
        "note": window.note,
    }


def compute_group(
    steps_by_guid: dict[str, list[GridStep]],
    metadata_names: dict[str, str | None] | None = None,
    *,
    quiet_hours: int = DEFAULT_QUIET_HOURS,
    data_range: tuple[date, date] | None = None,
    provisional: bool = True,
) -> dict[str, Any]:
    """Build the protocol JSON for the activity-window group (main window + sensitivities)."""
    per_series: list[dict[str, Any]] = []
    for guid in sorted(steps_by_guid):
        steps = steps_by_guid[guid]
        window = compute_quiet_window(steps, quiet_hours=quiet_hours)
        q6 = compute_quiet_window(steps, quiet_hours=SENSITIVITY_QUIET_HOURS)
        det = compute_detectability_window(steps)
        per_series.append({
            "section_guid": guid,
            "name": (metadata_names or {}).get(guid),
            **_window_fields(window),
            "window_24h": window.open_local == 0 and window.close_local == 24,
            "quiet_block": {
                "start_local": window.quiet_start_local,
                "hours": quiet_hours,
                "mean_abs_dF_over_K": window.quiet_mean,
            },
            "sensitivities": {
                f"quiet_{SENSITIVITY_QUIET_HOURS}h": _window_fields(q6),
                "detectability": {
                    **_window_fields(det),
                    "p_change_threshold": DETECTABILITY_P_CHANGE,
                },
            },
            "n_valid_observations": sum(1 for s in steps if not s.is_empty),
            "span_hours": _series_span(steps),
        })
    return {
        "value": per_series,
        "method": f"quiet_{quiet_hours}h",
        "quiet_hours": quiet_hours,
        "sensitivity_methods": [f"quiet_{SENSITIVITY_QUIET_HOURS}h", "detectability"],
        "series_with_window_24h": [r["section_guid"] for r in per_series if r["window_24h"]],
        "alternatives_explored": list(ALTERNATIVES_EXPLORED),
        "justification": (
            f"D-036 2. Per-series activity window of q2 = complement of the {quiet_hours} "
            "consecutive circular local-Madrid hours with the lowest mean |dF|/K, from the steps "
            "of the cut development period only (strictly contiguous in-range pairs; "
            "out_of_range steps skipped, D-027 b). The window may cross midnight (open > close: "
            "[open, 24) U [0, close)); holidays are judged by the local date of each step. Hours "
            "without pairs count as 0; ties go to the smallest start hour 0..23; a flat or empty "
            "series has no window (null + note). Chosen for the purpose of the window (q2 must "
            "not fire when no change is normal): a too-wide window gives nightly false positives "
            "that feed D, a too-narrow one only delays the detection of a freeze until the "
            "window opens; the fixed width does not depend on the |dF|/K scale (which depends on "
            "K) and never yields 0-24. Not chosen by the number of episodes it produces. "
            f"{len(ALTERNATIVES_EXPLORED)} alternatives were explored on the development data "
            "(alternatives_explored). Registered sensitivities: quiet_6h and detectability "
            f"(hour active if P(change in 5 min) > {DETECTABILITY_P_CHANGE}, about "
            "1 - 0.01^(1/12); window = complement of the longest circular inactive block)."
        ),
        "data_range": {
            "from": data_range[0].isoformat() if data_range else None,
            "to": data_range[1].isoformat() if data_range else None,
        },
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }


def _series_span(steps: list[GridStep]) -> float | None:
    filled = [s for s in steps if not s.is_empty]
    if len(filled) < 2:
        return None
    span: timedelta = filled[-1].grid_utc - filled[0].grid_utc + GRID_STEP
    return round(span.total_seconds() / 3600.0, 3)
