"""Protocol value: grid steps whose datum arrives after the emission instant (D-032 11, D-035 4).

q1, q2 and q4 are computed on the final grid (D-032 table), not on the view a prediction had at
its emission instant ``s + offset`` (D-030). The two differ only on LATE steps: filled steps whose
observation in the final grid was downloaded after ``s + offset`` (``fetched_utc > s + offset``).
This module counts them on the main-analysis series so the protocol can state the size of that
difference with a figure produced by script (computed after D-034).

D-035 4 (and m-2 of the D-034 review):

* the first filled step of each series is counted apart (``late_first_steps``): it is the
  collector start-up, not the normal regime. The equivalence threshold (0.1 %) is checked on the
  other filled steps (``late_steps_excluding_first``); "met" means not above the threshold;
* regressions of ``Last-Modified`` are counted (``last_modified_regressions``): an observation,
  in ``fetched_utc`` order, whose ``Last-Modified`` is older than the greatest one already
  downloaded for that series. Such a publication may rewrite a past grid step (D-034); it is a
  watch on that assumption, reported per (series, observation) and per distinct publication.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any

from carpark.data.grid import GridStep
from carpark.data.reader import Observation

__all__ = ["EQUIVALENCE_THRESHOLD_PCT", "compute_group", "is_late", "last_modified_regressions"]

EQUIVALENCE_THRESHOLD_PCT = 0.1  # D-035 4: the equivalence is declared only up to this %


def is_late(step: GridStep, offset: timedelta) -> bool:
    """Whether a filled step's datum was downloaded after its emission instant (s + offset)."""
    return (
        not step.is_empty
        and step.fetched_utc is not None
        and step.fetched_utc > step.grid_utc + offset
    )


def last_modified_regressions(
    observations: Sequence[Observation],
) -> list[tuple[int, datetime, datetime]]:
    """Observations (in the given ``fetched_utc`` order) with ``Last-Modified`` below the running
    maximum; each as ``(snapshot_id, last_modified, fetched_utc)``."""
    out: list[tuple[int, datetime, datetime]] = []
    running: datetime | None = None
    for obs in observations:
        if running is not None and obs.last_modified < running:
            out.append((obs.snapshot_id, obs.last_modified, obs.fetched_utc))
        running = obs.last_modified if running is None else max(running, obs.last_modified)
    return out


def _pct(n: int, d: int) -> float | None:
    return 100.0 * n / d if d else None


def compute_group(
    steps_by_guid: Mapping[str, list[GridStep]],
    *,
    observations_by_guid: Mapping[str, Sequence[Observation]],
    offset: timedelta,
    provisional: bool = True,
    include_guids: set[str] | None = None,
) -> dict[str, Any]:
    """Build the protocol JSON with late steps (all, first steps, the rest) and LM regressions."""
    n_steps = n_filled = n_late = n_series = 0
    n_first_late = 0
    n_rest_filled = n_rest_late = 0
    n_reg_obs = 0
    reg_publications: set[tuple[int, datetime, datetime]] = set()
    for guid in sorted(steps_by_guid):
        if include_guids is not None and guid not in include_guids:
            continue
        n_series += 1
        seen_first = False
        for step in steps_by_guid[guid]:
            n_steps += 1
            if step.is_empty:
                continue
            n_filled += 1
            late = is_late(step, offset)
            n_late += late
            if not seen_first:
                seen_first = True
                n_first_late += late
                continue
            n_rest_filled += 1
            n_rest_late += late
        regressions = last_modified_regressions(observations_by_guid.get(guid, []))
        n_reg_obs += len(regressions)
        reg_publications.update(regressions)
    rest_pct = _pct(n_rest_late, n_rest_filled)
    return {
        "value": {
            "late_steps": {
                "n": n_late,
                "n_filled_steps": n_filled,
                "n_steps": n_steps,
                "pct_of_filled_steps": _pct(n_late, n_filled),
            },
            "late_first_steps": {"n": n_first_late, "n_series": n_series},
            "late_steps_excluding_first": {
                "n": n_rest_late,
                "n_filled_steps": n_rest_filled,
                "pct_of_filled_steps": rest_pct,
            },
            "equivalence": {
                "threshold_pct": EQUIVALENCE_THRESHOLD_PCT,
                "pct_basis": "late_steps_excluding_first",
                "pct": rest_pct,
                "meets_threshold": rest_pct is not None and rest_pct <= EQUIVALENCE_THRESHOLD_PCT,
            },
            "last_modified_regressions": {
                "n_publications": len(reg_publications),
                "n_series_observations": n_reg_obs,
            },
            "emission_offset_s": int(offset.total_seconds()),
            "n_series": n_series,
        },
        "justification": (
            "Late steps (D-032 11, D-035 4): filled grid steps of the main-analysis series whose "
            "observation in the final grid was downloaded after the emission instant s + "
            f"{int(offset.total_seconds())} s (D-030). On them q1, q2 and q4 on the final grid "
            "differ from the view at emission; the figure is computed after D-034. The first "
            "filled step of each series (collector start-up) is reported apart; the equivalence "
            f"is declared only if the late steps other than the first are at most "
            f"{EQUIVALENCE_THRESHOLD_PCT:g} % of the filled steps other than the first. "
            "Last-Modified regressions (an observation, in fetched_utc order, older than the "
            "greatest Last-Modified already downloaded for the series) are counted as a watch on "
            "the D-034 assumption."
        ),
        "data_range": None,
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }
