"""Protocol value: series validity (D-024, D-026, D-032 10) and the main-analysis set.

Reports per-series:

* coverage = fraction of non-empty 5-minute steps in the observed span;
* ``k_changes`` = number of transitions of the capacity K;
* ``n_long_frozen_runs`` = number of runs of >= 6 h with a constant ``free`` during 08-22 local
  (a validity criterion of D-024, not q2: fixed hours and a run reset at inactive hours);
* the exclusion reasons from the main analysis (:func:`exclusion_reasons`), two independent ones:

  - ``verified_source_failure``: the two sections the author confirmed by phone call (D-024 +
    D-026), indexed by ``section_guid`` so the list is stable across source-side renames (the
    verification was of the physical car park, not of the public name string);
  - ``no_change_in_development`` (D-032 10, a rule, not a list): the series' ``free`` takes a
    single value (or none) inside [0, K] over every filled step of the cut development period;
    out-of-range values (F<0 or F>K) are not changes (D-035 7, D-027 b). For such a series q2 is
    identically 0 and marked "not identifiable" (no default activity window);
  - ``no_data`` (D-035 7): the series has no filled step at all (its own label, so it is
    reported apart from a series that has data but never changes).

Every pooled / cross-series aggregator of the protocol filters by
:func:`main_analysis_guids_from_bundle` first.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from zoneinfo import ZoneInfo

from carpark.data.grid import GridStep
from carpark.data.reader import SectionMetadata

__all__ = [
    "LOS_CISNES_GUID",
    "NO_CHANGE_REASON",
    "NO_DATA_REASON",
    "PLAZA_ESTACION_GUID",
    "Q2_NOT_IDENTIFIABLE",
    "VERIFIED_SOURCE_FAILURE_GUIDS",
    "VERIFIED_SOURCE_FAILURE_REASON",
    "compute_group",
    "exclusion_reasons",
    "has_no_change",
    "has_no_data",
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

VERIFIED_SOURCE_FAILURE_REASON = "verified_source_failure"  # D-024 + D-026 (by guid)
NO_CHANGE_REASON = "no_change_in_development"  # D-032 10 (by rule)
NO_DATA_REASON = "no_data"  # D-035 7: no filled step at all
# q2 of a no-change series (D-032 10): identically 0, never a default activity window.
Q2_NOT_IDENTIFIABLE = "0 (not identifiable: F never changes; no default activity window)"

# Minimum of long-frozen runs (>=6h, 08-22 local) and K-changes to flag a candidate for verification
# when the series is NOT in the whitelist (author decides later; see D-026).
_CANDIDATE_MIN_LONG_RUNS = 1


def has_no_data(steps: list[GridStep]) -> bool:
    """Whether the series has no filled step at all (D-035 7)."""
    return all(s.is_empty or s.free is None for s in steps)


def has_no_change(steps: list[GridStep]) -> bool:
    """Whether ``free`` takes at most one value inside [0, K] over the filled steps (D-032 10).

    Holes are not changes; a change across a hole is a change. Out-of-range values (F<0 or F>K)
    are not changes either (D-035 7, D-027 b). A series without any filled step has no change
    (it is labelled :data:`NO_DATA_REASON` by :func:`exclusion_reasons`).
    """
    return (
        len({
            s.free for s in steps if not s.is_empty and s.free is not None and not s.out_of_range
        })
        <= 1
    )


def exclusion_reasons(guid: str, steps: list[GridStep]) -> list[str]:
    """Reasons that keep a series out of the main analysis; empty if it enters (D-026, D-032 10).

    ``steps`` must be the series' grid over the cut development period (``load_series_bundle``).
    A series without any datum gets :data:`NO_DATA_REASON` instead of :data:`NO_CHANGE_REASON`.
    """
    reasons: list[str] = []
    if guid in VERIFIED_SOURCE_FAILURE_GUIDS:
        reasons.append(VERIFIED_SOURCE_FAILURE_REASON)
    if has_no_data(steps):
        reasons.append(NO_DATA_REASON)
    elif has_no_change(steps):
        reasons.append(NO_CHANGE_REASON)
    return reasons


def main_analysis_guids_from_bundle(steps_by_guid: Mapping[str, list[GridStep]]) -> set[str]:
    """Section GUIDs admissible for the main analysis: no :func:`exclusion_reasons` (D-032 10).

    Every pooled / cross-series aggregator in the protocol MUST filter by this set first, so the
    frozen-counter saturation of excluded series does not drive pooled estimates (D-026).
    """
    return {g for g, steps in steps_by_guid.items() if not exclusion_reasons(g, steps)}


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
    """Build the protocol JSON for series validity and the main-analysis set (D-032 10)."""
    rows: list[dict[str, Any]] = []
    excluded: dict[str, list[str]] = {}
    for guid in sorted(steps_by_guid):
        steps = steps_by_guid[guid]
        meta = metadata_by_guid.get(guid)
        name = meta.name if meta else None
        filled = sum(1 for s in steps if not s.is_empty)
        coverage = (filled / len(steps)) if steps else 0.0
        long_runs = _long_frozen_runs(steps)
        is_verified = guid in VERIFIED_SOURCE_FAILURE_GUIDS
        no_data = has_no_data(steps)
        no_change = has_no_change(steps)
        reasons = exclusion_reasons(guid, steps)
        if reasons:
            excluded[guid] = reasons
        # Candidate when it looks frozen (>= _CANDIDATE_MIN_LONG_RUNS) but is not excluded.
        is_candidate = (not reasons) and long_runs >= _CANDIDATE_MIN_LONG_RUNS
        rows.append({
            "section_guid": guid,
            "name": name,
            "n_steps": len(steps),
            "n_filled": filled,
            "coverage": round(coverage, 4),
            "k_changes": _k_changes(steps),
            "n_long_frozen_runs": long_runs,
            "n_distinct_free": len(
                {s.free for s in steps if not s.is_empty and s.free is not None}
            ),
            "n_distinct_free_in_range": len({
                s.free for s in steps
                if not s.is_empty and s.free is not None and not s.out_of_range
            }),
            "verified_source_failure": is_verified,
            "no_change_in_development": no_change and not no_data,
            "no_data": no_data,
            "exclusion_reasons": reasons,
            "excluded_from_main": bool(reasons),
            "has_change_in_development": not no_change,  # D-038 6 (was q2_identifiable)
            "q2": Q2_NOT_IDENTIFIABLE if no_change else "detector (activity window)",
            "candidate_for_verification": is_candidate,
        })
    return {
        "value": rows,
        "main_analysis_guids": sorted(set(steps_by_guid) - set(excluded)),
        "excluded": excluded,
        "q2_not_identifiable": sorted(
            g for g in steps_by_guid if has_no_change(steps_by_guid[g])
        ),
        "justification": (
            "Validity table per series (D-024, D-026, D-032 10). Coverage, K-change count and the "
            "number of >=6h frozen-free runs within 08-22 local (a validity criterion, not q2). "
            "Two independent exclusion reasons from the main analysis: verified_source_failure "
            "for the two sections the author verified by phone call (Los Cisnes, Plaza Estación), "
            "matched by section_guid (M-3); and no_change_in_development, a general rule: the "
            "series' F takes a single value over every filled step of the cut development period "
            "(holes and out-of-range values F<0 or F>K are not changes, D-035 7); a series "
            "without any datum is labelled no_data instead (D-035 7). For a no-change series "
            "q2 is identically 0 and marked not "
            "identifiable (no default activity window). Other series that look frozen are "
            "flagged candidate_for_verification=True for the author to decide."
        ),
        # m-8 (D-036 review): declared apart from the q2 window and from D-037 2.
        "frozen_runs_window_note": (
            "n_long_frozen_runs uses a fixed 08-22 local window for every series: a rule of "
            "series validity, not the q2 activity window (the per-series quiet_8h window of "
            "horario_actividad)"
        ),
        "has_change_in_development_note": (
            "has_change_in_development (renamed from q2_identifiable, D-038 6) only marks the "
            "no-change series (D-032 10: q2 identically 0); "
            "the q2 identifiability of the main analysis (detectability window null -> q2 = 0 "
            "in D) is in horario_actividad (D-037 2)"
        ),
        "data_range": None,
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }
