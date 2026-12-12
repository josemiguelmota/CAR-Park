"""Protocol value: operating reserve r_i per series (spec §"Probabilidades de eventos").

This script does not *decide* the reserve: the spec fixes it as 3 slots for streets,
``max(10, 5% K)`` for underground car parks, and 0 for PMR. It builds the per-series table and
verifies the rule, so the protocol has a static record (names, type, K latest, reserve).
"""

from __future__ import annotations

from typing import Any

from carpark.data.grid import GridStep
from carpark.data.reader import SectionMetadata
from carpark.protocol._loader import classify_series

__all__ = ["compute_group", "reserve_for"]


def reserve_for(category: str, k_latest: int | None) -> int | None:
    """Return the spec-fixed reserve for a series category."""
    if k_latest is None or k_latest <= 0:
        return None
    if category == "street":
        return 3
    if category == "underground":
        return max(10, round(0.05 * k_latest))
    if category == "pmr":
        return 0
    return None


def _latest_k(steps: list[GridStep]) -> int | None:
    for s in reversed(steps):
        if not s.is_empty and s.total is not None and s.total > 0:
            return int(s.total)
    return None


def compute_group(
    steps_by_guid: dict[str, list[GridStep]],
    metadata_by_guid: dict[str, SectionMetadata],
    *,
    provisional: bool = True,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for guid in sorted(steps_by_guid):
        meta = metadata_by_guid.get(guid)
        category = classify_series(meta)
        k_latest = _latest_k(steps_by_guid[guid])
        rows.append({
            "section_guid": guid,
            "name": meta.name if meta else None,
            "category": category,
            "k_latest": k_latest,
            "reserve": reserve_for(category, k_latest),
        })
    return {
        "value": rows,
        "justification": (
            "Reserve rule per series: streets -> 3; underground -> max(10, 5% K); PMR -> 0."
        ),
        "data_range": None,
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }
