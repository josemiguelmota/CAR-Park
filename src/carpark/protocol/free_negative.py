"""Protocol report: out-of-range (``F < 0`` or ``F > K``) instances per series and local date.

Decision taken (D-027, extended to ``F > K`` by D-043): the principal loss excludes out-of-range
steps (option b); option (a) keeps them for sensitivity. This script does NOT decide anything --
it only reports counts so the author can audit D-027 / D-043. Raw data is conserved (rule 9).

Three reports are emitted:

* ``as_is``: every out-of-range step kept; one row per (section, local date), with ``F < 0`` and
  ``F > K`` counted apart (``n_free_negative``, ``n_free_above_capacity``);
* ``excluded``: the same steps removed from the per-date counts (both kinds, D-043);
* ``totals_by_series``: the same counts per series over the whole run.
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
    totals: dict[str, dict[str, Any]] = {}
    for guid in sorted(steps_by_guid):
        steps = steps_by_guid[guid]
        meta = metadata_by_guid.get(guid)
        name = meta.name if meta else None
        counts: dict[str, int] = defaultdict(int)
        neg_counts: dict[str, int] = defaultdict(int)
        neg_min: dict[str, int] = {}
        above_counts: dict[str, int] = defaultdict(int)
        above_max: dict[str, int] = {}
        for step in steps:
            if step.is_empty or step.free is None:
                continue
            day = step.grid_utc.astimezone(_MADRID).date().isoformat()
            counts[day] += 1
            if step.free < 0:
                neg_counts[day] += 1
                neg_min[day] = min(neg_min.get(day, step.free), step.free)
            elif step.total is not None and step.free > step.total:  # D-043
                excess = step.free - step.total
                above_counts[day] += 1
                above_max[day] = max(above_max.get(day, excess), excess)
        for day in sorted(counts):
            n_out = neg_counts.get(day, 0) + above_counts.get(day, 0)
            as_is.append({
                "section_guid": guid,
                "name": name,
                "local_date": day,
                "n_filled": counts[day],
                "n_free_negative": neg_counts.get(day, 0),
                "min_free": neg_min.get(day),
                "n_free_above_capacity": above_counts.get(day, 0),
                "max_free_minus_capacity": above_max.get(day),
                "n_out_of_range": n_out,
            })
            excluded.append({
                "section_guid": guid,
                "name": name,
                "local_date": day,
                "n_filled_after_exclude": counts[day] - n_out,
            })
        n_neg, n_above = sum(neg_counts.values()), sum(above_counts.values())
        totals[guid] = {
            "name": name,
            "n_filled": sum(counts.values()),
            "n_free_negative": n_neg,
            "n_free_above_capacity": n_above,
            "n_out_of_range": n_neg + n_above,
        }
    return {
        "value": {"as_is": as_is, "excluded": excluded, "totals_by_series": totals},
        "justification": (
            "Per-series / per-local-date table of out-of-range observations, F<0 and F>K counted "
            "apart. D-027 (b) extended by D-043: both are excluded from the principal loss and "
            "reported here; option (a), loss on F as published, is the supplementary sensitivity. "
            "For P_free = P(F >= 1) the observed event is F >= 1: F<0 counts as no free slot, "
            "F>K as a free slot (carpark.eval.losses.observed_free_event)."
        ),
        "data_range": None,
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }
