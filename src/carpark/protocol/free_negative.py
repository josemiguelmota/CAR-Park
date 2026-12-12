"""Protocol report: out-of-range (``F < 0`` or ``F > K``) instances per series and local date.

Decision taken (D-027): the principal loss excludes out-of-range steps (option b); option (a)
keeps them for sensitivity. This script does NOT decide anything -- it only reports counts so the
author can audit D-027. Raw data is conserved regardless (rule 9).

Two reports are emitted:

* ``as_is``: every out-of-range step kept; one row per (section, local date).
* ``excluded``: the same steps removed from the per-date counts.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any
from zoneinfo import ZoneInfo

from carpark.data.grid import GridStep
from carpark.data.reader import SectionMetadata

__all__ = ["compute_group"]

_MADRID = ZoneInfo("Europe/Madrid")


def compute_group(
    steps_by_guid: dict[str, list[GridStep]],
    metadata_by_guid: dict[str, SectionMetadata],
    *,
    provisional: bool = True,
) -> dict[str, Any]:
    as_is: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for guid in sorted(steps_by_guid):
        steps = steps_by_guid[guid]
        meta = metadata_by_guid.get(guid)
        name = meta.name if meta else None
        counts: dict[str, int] = defaultdict(int)
        neg_counts: dict[str, int] = defaultdict(int)
        neg_min: dict[str, int] = {}
        for step in steps:
            if step.is_empty or step.free is None:
                continue
            day = step.grid_utc.astimezone(_MADRID).date().isoformat()
            counts[day] += 1
            if step.free < 0:
                neg_counts[day] += 1
                neg_min[day] = min(neg_min.get(day, step.free), step.free)
        for day in sorted(counts):
            as_is.append({
                "section_guid": guid,
                "name": name,
                "local_date": day,
                "n_filled": counts[day],
                "n_free_negative": neg_counts.get(day, 0),
                "min_free": neg_min.get(day),
            })
            excluded.append({
                "section_guid": guid,
                "name": name,
                "local_date": day,
                "n_filled_after_exclude": counts[day] - neg_counts.get(day, 0),
            })
    return {
        "value": {"as_is": as_is, "excluded": excluded},
        "justification": (
            "Per-series / per-local-date table of F<0 occurrences. Two parallel reports (as is and "
            "with F<0 excluded) so the author can pick the evaluation rule in the protocol."
        ),
        "data_range": None,
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }
