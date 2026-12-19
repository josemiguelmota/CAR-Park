"""Protocol value: per-series activity window of q2 (spec §4 q2; D-036 2, D-037 2).

Main method, ``quiet_8h``. From the steps of the cut development period only (causal: the
profile never sees a step after the cut), the hourly profile is the mean ``|F_t - F_{t-1}| / K_t``
per local Madrid hour over strictly contiguous, in-range pairs (M-1; D-027 b). The quiet block is
the ``quiet_hours`` (default 8) consecutive CIRCULAR local hours with the lowest mean of the hourly
profile; the activity window is its complement, ``[open_local, close_local)``, which may cross
midnight (``open_local > close_local``; the detector reads it as ``[open, 24) U [0, close)``).
Fixed rules:

* an hour without any contiguous pair in the period counts as 0 (no observed activity); the hours
  with pairs on fewer than half of the local days of the period are emitted
  (``hours_with_few_pairs``, m-2) and are an error outside ``--provisional``;
* ties (exactly equal block sums, computed with :func:`math.fsum`) go to the smallest start hour
  in 0..23; the rule is arbitrary (not invariant to rotating the hour origin) and declared as such;
  the tied starts are emitted (``quiet_block.tied_starts``, m-1);
* a series whose profile is empty or all 0 (no activity at all, e.g. a frozen counter) has no
  window (``null`` + a note), as before;
* by construction the window is never 0-24.

Registered sensitivities, computed in the same output (D-036 2):

* ``quiet_6h``: the same rule with a 6-hour block;
* ``detectability``: an hour is active when the probability of a change in 5 min,
  P(dF != 0) over the same contiguous in-range pairs, exceeds 0.32 (about 1 - 0.01^(1/12): an hour
  without change would have probability < 1 % under independence); the window is the complement
  of the longest circular block of inactive hours (ties: smallest start hour); no active hour gives
  ``null``; 24 active hours give 0-24 (allowed for this sensitivity only). 0.32 is the rounding of
  1 - 0.01^(1/12) = 0.3187 (m-3); the hours whose P lies between both values are emitted per
  series with the window the exact value would give.

q2 identifiability (D-037 2): a series whose detectability window is ``null`` has q2 not
identifiable; in the main analysis q2 = 0 in D there (``q2_main_analysis: "zero"``), elsewhere the
quiet_8h window applies. Registered sensitivity ``q2_active_quiet_8h``: q2 active with the quiet_8h
window in every series. The list of main-analysis series with q2 = 0 is FROZEN at the registered
run (``q2_zero_series_frozen``, review 2026-12-19 M-2): it is not recomputed with later data (live,
protocol B, LOLO/LOTO); each series carries its ``max_p_change``, the counts behind it and the
binomial standard error sqrt(p (1 - p) / n) at that hour, and a series of either side within one
standard error of the threshold is declared BORDERLINE (its other classification is covered by the
sensitivity ``q2_active_quiet_8h``). The threshold does not move. The output gives, per car-park
type (main-analysis series), the fraction
of active steps with q2 >= 1/6 (1 h), >= 1/2 (3 h) and = 1 (6 h), with quiet_8h everywhere and
with the rule applied.

A 0-24 main window is flagged (``window_24h``); :mod:`scripts.run_protocol` makes it an error
outside ``--provisional`` (D-036 2).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from carpark.data.grid import GRID_STEP, GridStep
from carpark.quality.detectors import q2_active_mask, q2_frozen_series

__all__ = [
    "ALTERNATIVES_EXPLORED",
    "DEFAULT_QUIET_HOURS",
    "DETECTABILITY_P_CHANGE",
    "DETECTABILITY_P_CHANGE_EXACT",
    "SENSITIVITY_QUIET_HOURS",
    "ActivityWindow",
    "compute_detectability_window",
    "compute_group",
    "compute_quiet_window",
    "max_p_change",
]

_MADRID = ZoneInfo("Europe/Madrid")
DEFAULT_QUIET_HOURS = 8  # D-036 2: main method quiet_8h
SENSITIVITY_QUIET_HOURS = 6  # D-036 2: registered sensitivity quiet_6h
DETECTABILITY_P_CHANGE = 0.32  # D-036 2: hour active if P(change in 5 min) > 0.32
# m-3: 0.32 is the rounding of this value (an hour without change would have P < 1 %).
DETECTABILITY_P_CHANGE_EXACT = 1.0 - 0.01 ** (1.0 / 12.0)
FEW_PAIRS_FRACTION_OF_DAYS = 0.5  # m-2: an hour with pairs on fewer than half of the days
_Q2_LOAD_THRESHOLDS = (
    ("frac_q2_ge_1_6", 1.0 / 6.0), ("frac_q2_ge_1_2", 0.5), ("frac_q2_eq_1", 1.0),
)
_EPS = 1e-12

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
    tied_starts: tuple[int, ...] = ()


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


def _hourly_change_counts(steps: list[GridStep]) -> dict[int, tuple[int, int]]:
    """``hour -> (changes, pairs)`` per local Madrid hour over the contiguous admissible pairs."""
    changes: dict[int, int] = {}
    counts: dict[int, int] = {}
    for hour, _, changed in _contiguous_pairs(steps):
        changes[hour] = changes.get(hour, 0) + int(changed)
        counts[hour] = counts.get(hour, 0) + 1
    return {h: (changes[h], counts[h]) for h in sorted(counts)}


def _hourly_change_probability(steps: list[GridStep]) -> dict[int, float]:
    """P(dF != 0) per local Madrid hour over the contiguous admissible pairs."""
    return {h: c / n for h, (c, n) in _hourly_change_counts(steps).items()}


def max_p_change(steps: list[GridStep]) -> tuple[float | None, int | None]:
    """Largest hourly P(change in 5 min) and its local hour (ties: the earliest); None if none."""
    probs = _hourly_change_probability(steps)
    if not probs:
        return None, None
    hour = max(sorted(probs), key=lambda h: probs[h])
    return probs[hour], hour


def _q2_border_row(
    guid: str, name: str | None, identifiable: bool, steps: list[GridStep]
) -> dict[str, Any] | None:
    """Margin of a series to the detectability threshold at its max hour (review M-2)."""
    counts = _hourly_change_counts(steps)
    if not counts:
        return None
    hour = max(sorted(counts), key=lambda h: counts[h][0] / counts[h][1])
    changes, pairs = counts[hour]
    p = changes / pairs
    se = math.sqrt(p * (1.0 - p) / pairs)
    distance = DETECTABILITY_P_CHANGE - p
    not_detectable_max = math.floor(DETECTABILITY_P_CHANGE * pairs)  # k/n <= threshold
    return {
        "section_guid": guid,
        "name": name,
        "q2_identifiable": identifiable,
        "max_p_change": p,
        "max_p_change_hour_local": hour,
        "n_changes_at_hour": changes,
        "n_pairs_at_hour": pairs,
        "standard_error": se,
        "distance_to_threshold": distance,
        "borderline": abs(distance) < se,
        "n_changes_to_cross": not_detectable_max + 1,
        "max_changes_not_detectable": not_detectable_max,
    }


def _q2_zero_frozen(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The registered (frozen) list of series with q2 = 0 and the borderline cases (M-2)."""
    zero = [r for r in rows if not r["q2_identifiable"]]
    borderline_identifiable = [r for r in rows if r["q2_identifiable"] and r["borderline"]]
    return {
        "section_guids": [r["section_guid"] for r in zero],
        "series": zero,
        "borderline_series": sorted(r["section_guid"] for r in rows if r["borderline"]),
        "borderline_identifiable": borderline_identifiable,
        "threshold": DETECTABILITY_P_CHANGE,
        "threshold_exact": DETECTABILITY_P_CHANGE_EXACT,
        "borderline_rule": (
            "a main-analysis series is borderline when |max_p_change - threshold| is less than "
            "one standard error sqrt(p (1 - p) / n) of p = changes / pairs at its max hour "
            "(binomial); the maximum of 24 hourly proportions is biased upwards, so the border is "
            "declared, not used to move the threshold"
        ),
        "freeze_rule": (
            "the list of section_guid with q2 = 0 is the one of the registered protocol run and is "
            "not recomputed with later data: not in the live prediction, not in protocol B, not "
            "in LOLO or LOTO"
        ),
        "borderline_sensitivity": (
            "the registered sensitivity q2_active_quiet_8h (q2 active with the quiet_8h window in "
            "every series) covers the other classification of every borderline series"
        ),
        "ref": "D-037 2; review 2026-12-19 M-2",
    }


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
    # fsum: the block sum is correctly rounded, so equal multisets of hourly means tie exactly.
    sums = [
        math.fsum(profile.get((start + k) % 24, 0.0) for k in range(quiet_hours))
        for start in range(24)
    ]
    best_sum = min(sums)
    tied = tuple(start for start in range(24) if sums[start] == best_sum)
    best_start = tied[0]  # ties: the smallest start hour 0..23 (arbitrary, declared; m-1)
    open_local, close_local = _complement(best_start, quiet_hours)
    return ActivityWindow(
        open_local, close_local, quiet_start_local=best_start, quiet_mean=best_sum / quiet_hours,
        tied_starts=tied,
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


def _hours_with_few_pairs(steps: list[GridStep]) -> tuple[list[int], int]:
    """(local hours with pairs on fewer than half of the local days, number of local days)."""
    n_days = len({s.grid_utc.astimezone(_MADRID).date() for s in steps})
    days_by_hour: dict[int, set[date]] = {}
    prev: GridStep | None = None
    for step in steps:  # the same admissible contiguous pairs as the profile
        admissible = not (
            step.is_empty or step.free is None or step.total is None or step.total <= 0
            or step.out_of_range
        )
        if admissible and prev is not None and (step.grid_utc - prev.grid_utc) == GRID_STEP:
            local = step.grid_utc.astimezone(_MADRID)
            days_by_hour.setdefault(local.hour, set()).add(local.date())
        prev = step if admissible else None
    few = [
        h for h in range(24)
        if len(days_by_hour.get(h, set())) < FEW_PAIRS_FRACTION_OF_DAYS * n_days
    ]
    return few, n_days


def _rounding_effect(steps: list[GridStep], rounded: ActivityWindow) -> dict[str, Any]:
    """m-3: hours with 1 - 0.01^(1/12) < P(change) <= 0.32 and the window with the exact value."""
    probs = _hourly_change_probability(steps)
    between = [
        h for h in range(24)
        if DETECTABILITY_P_CHANGE_EXACT < probs.get(h, 0.0) <= DETECTABILITY_P_CHANGE
    ]
    exact = compute_detectability_window(steps, p_change=DETECTABILITY_P_CHANGE_EXACT)
    return {
        "hours_between_thresholds": between,
        "open_local_exact": exact.open_local,
        "close_local_exact": exact.close_local,
        "window_changes": (exact.open_local, exact.close_local)
        != (rounded.open_local, rounded.close_local),
    }


def _q2_load(
    steps: list[GridStep], window: ActivityWindow, holidays: frozenset[date]
) -> tuple[int, list[int]]:
    """(active steps, counts of q2 >= 1/6, >= 1/2, = 1) with ``window`` (D-037 2 diagnostic)."""
    if window.open_local is None or window.close_local is None:
        return 0, [0, 0, 0]
    hours = (window.open_local, window.close_local)
    mask = q2_active_mask(steps, activity_hours=hours, holidays=holidays)
    q2 = q2_frozen_series(steps, activity_hours=hours, holidays=holidays)
    active = [v for v, m in zip(q2, mask, strict=True) if m]
    return len(active), [sum(1 for v in active if v >= t - _EPS) for _, t in _Q2_LOAD_THRESHOLDS]


def _load_fields(n_active: int, counts: list[int]) -> dict[str, Any]:
    return {"n_active_steps": n_active} | {
        name: (c / n_active if n_active else None)
        for (name, _), c in zip(_Q2_LOAD_THRESHOLDS, counts, strict=True)
    }


def compute_group(
    steps_by_guid: dict[str, list[GridStep]],
    metadata_names: dict[str, str | None] | None = None,
    *,
    quiet_hours: int = DEFAULT_QUIET_HOURS,
    data_range: tuple[date, date] | None = None,
    provisional: bool = True,
    type_by_guid: Mapping[str, str] | None = None,
    holidays: frozenset[date] = frozenset(),
    include_guids: set[str] | None = None,
) -> dict[str, Any]:
    """Build the protocol JSON for the activity-window group (main window + sensitivities).

    ``type_by_guid``, ``holidays`` and ``include_guids`` (main-analysis series) only feed the
    q2 load diagnostic per car-park type (D-037 2); the windows themselves do not use them.
    """
    per_series: list[dict[str, Any]] = []
    method = f"quiet_{quiet_hours}h"
    load: dict[str, dict[str, dict[str, Any]]] = {method: {}, "rule_applied": {}}
    max_p_by_series: dict[str, float | None] = {}
    border_rows: list[dict[str, Any]] = []
    for guid in sorted(steps_by_guid):
        steps = steps_by_guid[guid]
        window = compute_quiet_window(steps, quiet_hours=quiet_hours)
        q6 = compute_quiet_window(steps, quiet_hours=SENSITIVITY_QUIET_HOURS)
        det = compute_detectability_window(steps)
        identifiable = det.open_local is not None
        max_p, max_p_hour = max_p_change(steps)
        max_p_by_series[guid] = max_p
        few, n_days = _hours_with_few_pairs(steps)
        n_active, counts = _q2_load(steps, window, holidays)
        per_series.append({
            "section_guid": guid,
            "name": (metadata_names or {}).get(guid),
            **_window_fields(window),
            "window_24h": window.open_local == 0 and window.close_local == 24,
            "quiet_block": {
                "start_local": window.quiet_start_local,
                "hours": quiet_hours,
                "mean_abs_dF_over_K": window.quiet_mean,
                "tied_starts": list(window.tied_starts),
            },
            # D-037 2: no detectable hour -> q2 not identifiable -> q2 = 0 in D (main analysis).
            "q2_identifiable": identifiable,
            "q2_main_analysis": method if identifiable else "zero",
            f"q2_load_{method}": _load_fields(n_active, counts),
            "hours_with_few_pairs": few,
            "n_days_in_period": n_days,
            "sensitivities": {
                f"quiet_{SENSITIVITY_QUIET_HOURS}h": _window_fields(q6)
                | {"tied_starts": list(q6.tied_starts)},
                "detectability": {
                    **_window_fields(det),
                    "p_change_threshold": DETECTABILITY_P_CHANGE,
                    # D-038 minor (D-037 review m-2): margin to the threshold, per series.
                    "max_p_change": max_p,
                    "max_p_change_hour_local": max_p_hour,
                    "rounding_effect": _rounding_effect(steps, det),
                },
                f"q2_active_{method}": _window_fields(window),
            },
            "n_valid_observations": sum(1 for s in steps if not s.is_empty),
            "span_hours": _series_span(steps),
        })
        if include_guids is not None and guid not in include_guids:
            continue
        border = _q2_border_row(guid, (metadata_names or {}).get(guid), identifiable, steps)
        if border is not None:
            border_rows.append(border)
        elif not identifiable:  # no pairs at all: q2 = 0, no margin to report
            border_rows.append({
                "section_guid": guid, "name": (metadata_names or {}).get(guid),
                "q2_identifiable": False, "max_p_change": None, "borderline": False,
            })
        kind = (type_by_guid or {}).get(guid, "unknown")
        for key, zero in ((method, False), ("rule_applied", not identifiable)):
            acc = load[key].setdefault(kind, {"n_series": 0, "n_active": 0, "counts": [0, 0, 0]})
            acc["n_series"] += 1
            acc["n_active"] += n_active
            if not zero:
                acc["counts"] = [a + b for a, b in zip(acc["counts"], counts, strict=True)]
    q2_load_by_type: dict[str, Any] = {
        key: {
            kind: {"n_series": acc["n_series"]} | _load_fields(acc["n_active"], acc["counts"])
            for kind, acc in sorted(by_type.items())
        }
        for key, by_type in load.items()
    }
    q2_load_by_type["note"] = (
        f"Main-analysis series per car-park type. Active steps = filled steps inside the {method} "
        "window and not a holiday (the q2 rule); the same denominator in both blocks. "
        f"'{method}': q2 with the {method} window in every series; 'rule_applied': q2 = 0 in "
        "the series where q2 is not identifiable (D-037 2). Thresholds: q2 >= 1/6 (1 h), >= 1/2 "
        "(3 h), = 1 (6 h)."
    )
    return {
        "value": per_series,
        "method": method,
        "quiet_hours": quiet_hours,
        "sensitivity_methods": [
            f"quiet_{SENSITIVITY_QUIET_HOURS}h", "detectability", f"q2_active_{method}",
        ],
        "series_with_window_24h": [r["section_guid"] for r in per_series if r["window_24h"]],
        "max_p_change_by_series": max_p_by_series,
        "series_q2_not_identifiable": [
            r["section_guid"] for r in per_series if not r["q2_identifiable"]
        ],
        "q2_zero_series_frozen": _q2_zero_frozen(border_rows),
        "q2_identifiability_rule": (
            "D-037 2: a series whose detectability window is null (no hour with P(change in "
            f"5 min) > {DETECTABILITY_P_CHANGE}) has q2 not identifiable; in the main analysis q2 "
            f"= 0 in D there; elsewhere the {method} window. Sensitivity q2_active_{method}: q2 "
            f"active with the {method} window in every series."
        ),
        "q2_load_by_type": q2_load_by_type,
        "series_with_tied_quiet_starts": [
            r["section_guid"] for r in per_series if len(r["quiet_block"]["tied_starts"]) > 1
        ],
        "tie_rule": (
            "exactly equal block sums (math.fsum) go to the smallest start hour 0..23; the rule "
            "is arbitrary (it is not invariant to rotating the origin of the hours) and is kept "
            "as declared (m-1); the tied starts are listed per series"
        ),
        "series_with_hours_with_few_pairs": [  # only where a window exists (it is biased)
            r["section_guid"] for r in per_series
            if r["hours_with_few_pairs"] and r["open_local"] is not None
        ],
        "few_pairs_rule": (
            "an hour has few pairs when it has contiguous admissible pairs on fewer than half of "
            "the local days of the series' period (hours without pairs count as 0 in the profile); "
            "an error outside --provisional for a series with a window (m-2)"
        ),
        "series_affected_by_detectability_rounding": [
            r["section_guid"] for r in per_series
            if r["sensitivities"]["detectability"]["rounding_effect"]["hours_between_thresholds"]
        ],
        "detectability_threshold_note": (
            f"{DETECTABILITY_P_CHANGE} is the rounding of 1 - 0.01^(1/12) = "
            f"{DETECTABILITY_P_CHANGE_EXACT:.4f} (an hour without any change in 12 pairs would "
            "have probability < 1 % under independence); with discrete P = k/n the rounding can "
            "change hours whose P lies between both values: listed per series in "
            "sensitivities.detectability.rounding_effect (m-3)"
        ),
        "validity_rule_note": (
            "validez_series (long frozen runs of a series) uses a fixed 08-22 local window: a "
            "rule of series VALIDITY, not the q2 activity window of this group (m-8)"
        ),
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
