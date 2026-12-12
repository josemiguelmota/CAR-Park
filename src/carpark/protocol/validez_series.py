"""Protocol value: series validity (D-024) -- coverage, K changes, and long q2>6h streaks.

Reports per-series:

* coverage = fraction of non-empty 5-minute steps in the observed span;
* ``k_changes`` = number of transitions of the capacity K;
* ``n_long_frozen_runs`` = number of runs of >= 6 h with a constant ``free`` during 08-22 local
  (a weak proxy for q2 > 1 on the full day).

Marks ``verified_source_failure = true`` for the two sections the author confirmed by phone call
(D-024): ``Los Cisnes`` and ``Plaza Estación``. The orchestrator uses this to drop them from the
main analysis if they stay frozen until 2026-12-19.
"""

from __future__ import annotations

from typing import Any
from zoneinfo import ZoneInfo

from carpark.data.grid import GridStep
from carpark.data.reader import SectionMetadata

__all__ = ["VERIFIED_SOURCE_FAILURES", "compute_group"]

_MADRID = ZoneInfo("Europe/Madrid")
# D-024 + D-026: the two series the author verified by phone call as a confirmed source failure.
# Matched by case-insensitive canonical name so the whitelist does not depend on diacritics.
VERIFIED_SOURCE_FAILURES = frozenset({"LOS CISNES", "PLAZA ESTACIÓN", "PLAZA ESTACION"})
# Minimum of long-frozen runs (>=6h, 08-22 local) and K-changes to flag a candidate for verification
# when the series is NOT in the whitelist (author decides later; see D-026).
_CANDIDATE_MIN_LONG_RUNS = 1


def _canonical_name(name: str | None) -> str:
    return (name or "").strip().upper()


def _long_frozen_runs(steps: list[GridStep], *, min_minutes: float = 360.0) -> int:
    """Count runs of ``free`` unchanged for at least ``min_minutes`` within local hours 08-22."""
    count = 0
    cur_free: int | None = None
    cur_len_steps = 0
    for step in steps:
        if step.is_empty or step.free is None:
            if cur_len_steps * 5.0 >= min_minutes and cur_free is not None:
                count += 1
            cur_free = None
            cur_len_steps = 0
            continue
        local_h = step.grid_utc.astimezone(_MADRID).hour
        if not (8 <= local_h < 22):
            if cur_len_steps * 5.0 >= min_minutes and cur_free is not None:
                count += 1
            cur_free = step.free
            cur_len_steps = 0
            continue
        if step.free == cur_free:
            cur_len_steps += 1
        else:
            if cur_len_steps * 5.0 >= min_minutes and cur_free is not None:
                count += 1
            cur_free = step.free
            cur_len_steps = 1
    if cur_len_steps * 5.0 >= min_minutes and cur_free is not None:
        count += 1
    return count


def _k_changes(steps: list[GridStep]) -> int:
    k_prev: int | None = None
    changes = 0
    for step in steps:
        if step.is_empty or step.total is None:
            continue
        if k_prev is not None and step.total != k_prev:
            changes += 1
        k_prev = step.total
    return changes


def compute_group(
    steps_by_guid: dict[str, list[GridStep]],
    metadata_by_guid: dict[str, SectionMetadata],
    *,
    provisional: bool = True,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for guid in sorted(steps_by_guid):
        steps = steps_by_guid[guid]
        meta = metadata_by_guid.get(guid)
        name = meta.name if meta else None
        filled = sum(1 for s in steps if not s.is_empty)
        coverage = (filled / len(steps)) if steps else 0.0
        long_runs = _long_frozen_runs(steps)
        is_verified = _canonical_name(name) in VERIFIED_SOURCE_FAILURES
        # Candidate when it looks frozen (>= _CANDIDATE_MIN_LONG_RUNS) but is not whitelisted.
        is_candidate = (not is_verified) and long_runs >= _CANDIDATE_MIN_LONG_RUNS
        rows.append({
            "section_guid": guid,
            "name": name,
            "n_steps": len(steps),
            "n_filled": filled,
            "coverage": round(coverage, 4),
            "k_changes": _k_changes(steps),
            "n_long_frozen_runs": long_runs,
            "verified_source_failure": is_verified,
            "excluded_from_main": is_verified,
            "candidate_for_verification": is_candidate,
        })
    return {
        "value": rows,
        "justification": (
            "Validity table per series (D-024 + D-026). Coverage, K-change count and the number "
            "of >=6h frozen-free runs within 08-22 local. verified_source_failure is TRUE for the "
            "two sections the author verified by phone call (Los Cisnes, Plaza Estación); those "
            "are excluded_from_main=True. Others that look frozen are flagged as "
            "candidate_for_verification=True for the author to decide later."
        ),
        "data_range": None,
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }
