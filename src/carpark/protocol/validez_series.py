"""Protocol value: series validity (D-024) -- coverage, K changes, and long q2>6h streaks.

Reports per-series:

* coverage = fraction of non-empty 5-minute steps in the observed span;
* ``k_changes`` = number of transitions of the capacity K;
* ``n_long_frozen_runs`` = number of runs of >= 6 h with a constant ``free`` during 08-22 local
  (a weak proxy for q2 > 1 on the full day).

Marks ``verified_source_failure = true`` for the two sections the author confirmed by phone call
(D-024 + D-026). The whitelist is indexed by ``section_guid`` so it is stable across source-side
renames: the author's phone verification was of the physical car park, not of the public name
string. The two GUIDs are hardcoded (``LOS_CISNES_GUID``, ``PLAZA_ESTACION_GUID``) with the
public name as comment and were obtained from the 2026-12-12 sync.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from carpark.data.grid import GridStep
from carpark.data.reader import CausalReader, SectionMetadata

__all__ = [
    "LOS_CISNES_GUID",
    "PLAZA_ESTACION_GUID",
    "VERIFIED_SOURCE_FAILURE_GUIDS",
    "compute_group",
    "main_analysis_guids",
    "main_analysis_guids_from_bundle",
]

_MADRID = ZoneInfo("Europe/Madrid")

# D-024 + D-026 + M-3: the two series the author verified by phone call as a confirmed source
# failure. Matched by ``section_guid`` so the whitelist is stable across source-side renames.
LOS_CISNES_GUID = "49e0ae97-9163-4d09-8d5e-566456bda6a4"  # LOS CISNES
PLAZA_ESTACION_GUID = "974a8847-298d-4aa4-a1e6-44dbb02c9ef6"  # PLAZA ESTACION
VERIFIED_SOURCE_FAILURE_GUIDS: frozenset[str] = frozenset({
    LOS_CISNES_GUID,
    PLAZA_ESTACION_GUID,
})

# Minimum of long-frozen runs (>=6h, 08-22 local) and K-changes to flag a candidate for verification
# when the series is NOT in the whitelist (author decides later; see D-026).
_CANDIDATE_MIN_LONG_RUNS = 1


def main_analysis_guids(reader: CausalReader, until: datetime) -> set[str]:
    """Return the set of section GUIDs admissible for the main analysis at ``until`` (D-026).

    The main analysis excludes the sections the author confirmed by phone call as
    ``verified_source_failure=True`` (currently ``LOS_CISNES_GUID`` and ``PLAZA_ESTACION_GUID``).
    Every pooled / cross-series aggregator in the protocol MUST filter by this set first, so the
    frozen-counter saturation of those series does not drive p99 estimates (D-026).
    """
    all_guids = set(reader.section_guids())
    return all_guids - VERIFIED_SOURCE_FAILURE_GUIDS


def main_analysis_guids_from_bundle(steps_by_guid: dict[str, list[GridStep]]) -> set[str]:
    """Same as :func:`main_analysis_guids` but from an in-memory bundle (no reader round-trip)."""
    return set(steps_by_guid.keys()) - VERIFIED_SOURCE_FAILURE_GUIDS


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
        is_verified = guid in VERIFIED_SOURCE_FAILURE_GUIDS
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
            "two sections the author verified by phone call (Los Cisnes, Plaza Estación), matched "
            "by section_guid (M-3); those are excluded_from_main=True. Others that look frozen "
            "are flagged as candidate_for_verification=True for the author to decide later."
        ),
        "data_range": None,
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }
