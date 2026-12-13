"""Protocol value: grid steps whose datum arrives after the emission instant (D-032 11, 7e).

q1, q2 and q4 are computed on the final grid (D-032 table), not on the view a prediction had at
its emission instant ``s + offset`` (D-030). The two differ only on LATE steps: filled steps whose
observation in the final grid was downloaded after ``s + offset`` (``fetched_utc > s + offset``).
This module counts them on the main-analysis series so the protocol can state the size of that
difference with a figure produced by script (computed after D-034).
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import timedelta
from typing import Any

from carpark.data.grid import GridStep

__all__ = ["compute_group", "is_late"]


def is_late(step: GridStep, offset: timedelta) -> bool:
    """Whether a filled step's datum was downloaded after its emission instant (s + offset)."""
    return (
        not step.is_empty
        and step.fetched_utc is not None
        and step.fetched_utc > step.grid_utc + offset
    )


def compute_group(
    steps_by_guid: Mapping[str, list[GridStep]],
    *,
    offset: timedelta,
    provisional: bool = True,
    include_guids: set[str] | None = None,
) -> dict[str, Any]:
    """Build the protocol JSON with ``late_steps`` (n and % of the filled steps)."""
    n_steps = n_filled = n_late = n_series = 0
    for guid in sorted(steps_by_guid):
        if include_guids is not None and guid not in include_guids:
            continue
        n_series += 1
        for step in steps_by_guid[guid]:
            n_steps += 1
            if step.is_empty:
                continue
            n_filled += 1
            n_late += is_late(step, offset)
    return {
        "value": {
            "late_steps": {
                "n": n_late,
                "n_filled_steps": n_filled,
                "n_steps": n_steps,
                "pct_of_filled_steps": 100.0 * n_late / n_filled if n_filled else None,
            },
            "emission_offset_s": int(offset.total_seconds()),
            "n_series": n_series,
        },
        "justification": (
            "Late steps (D-032 11, 7e): filled grid steps of the main-analysis series whose "
            "observation in the final grid was downloaded after the emission instant s + "
            f"{int(offset.total_seconds())} s (D-030). On them q1, q2 and q4 on the final grid "
            "differ from the view at emission; the figure is computed after D-034."
        ),
        "data_range": None,
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }
