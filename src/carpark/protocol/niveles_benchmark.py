"""Protocol value: intensity levels ``s`` for the degradation benchmark (spec §5).

Approach. For every q (q1-q4) the levels are the p25, p50, p75 and p95 of the detector output
observed in the development data. This gives four benchmark intensities that bracket the real
distribution of each fault: ``mild``, ``median``, ``high``, ``extreme``. Only q1-q4 (the ones that
enter D).

Right now q1-q4 are computed from the grid alone (q3 is derived from the per-step publication
age); without a proper, calendar-aware activity window q2 would spuriously fire at night. We
therefore apply 8-22 local Madrid as a coarse activity window here and tag the output provisional.
"""

from __future__ import annotations

import statistics
from typing import Any
from zoneinfo import ZoneInfo

from carpark.data.grid import GridStep

__all__ = ["compute_group"]

_MADRID = ZoneInfo("Europe/Madrid")
_DEFAULT_ACTIVITY = (8, 22)


def _q1_series(steps: list[GridStep], *, window_min: int = 60) -> list[float]:
    n = max(1, window_min // 5)
    out: list[float] = []
    for i in range(len(steps)):
        window = steps[max(0, i - n + 1): i + 1]
        if not window:
            continue
        empties = sum(1 for s in window if s.is_empty)
        out.append(empties / len(window))
    return out


def _q2_series(steps: list[GridStep], hours: tuple[int, int] = _DEFAULT_ACTIVITY) -> list[float]:
    out: list[float] = []
    minutes = 0.0
    last_free: int | None = None
    for step in steps:
        local_h = step.grid_utc.astimezone(_MADRID).hour
        if step.is_empty or step.free is None:
            last_free = None
            minutes = 0.0
            out.append(0.0)
            continue
        if not (hours[0] <= local_h < hours[1]):
            out.append(0.0)
            # window inactive but keep track of last_free
            last_free = step.free
            minutes = 0.0
            continue
        if last_free is not None and step.free == last_free:
            minutes += 5.0
        else:
            minutes = 0.0
        last_free = step.free
        out.append(min(minutes / 360.0, 1.0))
    return out


def _q3_series(steps: list[GridStep]) -> list[float]:
    out: list[float] = []
    for step in steps:
        if step.is_empty or step.last_modified is None:
            out.append(1.0)
            continue
        age = (step.grid_utc - step.last_modified).total_seconds() / 60.0
        out.append(min(max(age, 0.0) / 60.0, 1.0))
    return out


def _q4_series(steps: list[GridStep]) -> list[float]:
    """Robust q4 jump scores of one series, capped at 1 (spec q4, provisional cap 10).

    m-2 (D-027 b): ``out_of_range`` steps (F<0 or F>K) break the chain like a hole, so an
    artefactual value contributes no jump in either role (same rule as ``maximo_q4.pooled_jumps``).
    """
    jumps: list[float] = []
    prev: GridStep | None = None
    for step in steps:
        if step.is_empty or step.y is None or step.out_of_range:
            prev = None
            continue
        if prev is not None and prev.y is not None:
            jumps.append(step.y - prev.y)
        prev = step
    if len(jumps) < 3:
        return []
    median = statistics.median(jumps)
    mad = statistics.median([abs(j - median) for j in jumps])
    scale = 1.4826 * mad
    if scale < 1e-12:
        return []
    cap = 10.0  # provisional
    return [min(abs(j - median) / scale / cap, 1.0) for j in jumps]


def _levels(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mild": None, "median": None, "high": None, "extreme": None}
    s = sorted(values)
    def pct(p: float) -> float:
        pos = p * (len(s) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(s) - 1)
        return s[lo] + (s[hi] - s[lo]) * (pos - lo)
    return {"mild": pct(0.25), "median": pct(0.50), "high": pct(0.75), "extreme": pct(0.95)}


def compute_group(
    steps_by_guid: dict[str, list[GridStep]],
    *,
    provisional: bool = True,
    include_guids: set[str] | None = None,
) -> dict[str, Any]:
    pooled = {"q1": [], "q2": [], "q3": [], "q4": []}  # type: dict[str, list[float]]
    n_excluded = 0
    for guid, steps in steps_by_guid.items():
        if include_guids is not None and guid not in include_guids:
            n_excluded += 1
            continue
        pooled["q1"].extend(_q1_series(steps))
        pooled["q2"].extend(_q2_series(steps))
        pooled["q3"].extend(_q3_series(steps))
        pooled["q4"].extend(_q4_series(steps))
    value = {q: _levels(v) for q, v in pooled.items()}
    return {
        "value": value,
        "justification": (
            "Benchmark levels s per q = p25/p50/p75/p95 of the detector output on development data "
            "(q1 window 60 min, q2 activity 08-22 local, q3 60-min cap, q4 robust score / 10). "
            "Series with verified_source_failure=True are excluded from the pool (D-026); q4 "
            "jumps skip out_of_range steps (D-027 b). "
            "Levels will be re-estimated with two weeks on 2026-12-19."
        ),
        "components": {
            "n_excluded_from_pool": n_excluded,
            **{q: {"n_values": len(v)} for q, v in pooled.items()},
        },
        "data_range": None,
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }
