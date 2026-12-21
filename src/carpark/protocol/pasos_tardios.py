"""Protocol value: steps empty at the emission instant and filled later (D-050 1; D-041, D-035 4).

Every protocol quantity is computed on the view at the emission instant ``s + offset`` (D-050 1,
D-030): a grid step is filled only if its datum had ``fetched_utc <= s + offset`` (D-022). The
equivalence check of D-035 4 (late steps of the final grid at most 0.1 %) is therefore no longer
needed and is not computed. This module reports, on the main-analysis series:

* the steps that were EMPTY AT EMISSION AND FILLED LATER: filled in the final grid (every datum
  downloaded by the cut) by a datum downloaded after ``s + offset``, empty in the emission view
  (q1 on that step). The first filled step of each series (collector start-up) is counted apart
  (m-2 of the D-034 review); the instants of the others are listed;
* a guard: no step of the emission view may hold a datum downloaded after ``s + offset``;
* regressions of ``Last-Modified`` (``last_modified_regressions``): an observation, in
  ``fetched_utc`` order, whose ``Last-Modified`` is older than the greatest one already downloaded
  for that series. Such a publication may rewrite a past grid step (D-034); it is a watch on that
  assumption, reported per (series, observation) and per distinct publication.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any

from carpark.data.grid import GridStep
from carpark.data.reader import Observation

__all__ = ["compute_group", "is_late", "last_modified_regressions"]

EQUIVALENCE_CHECK = "not_required_emission_view_D-050"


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
    final_steps_by_guid: Mapping[str, list[GridStep]],
    observations_by_guid: Mapping[str, Sequence[Observation]],
    offset: timedelta,
    provisional: bool = True,
    include_guids: set[str] | None = None,
) -> dict[str, Any]:
    """Build the protocol JSON (see the module docstring).

    ``steps_by_guid`` is the emission view (the grid every protocol value uses) and
    ``final_steps_by_guid`` the final grid; both come from
    :func:`carpark.protocol._loader.load_series_bundle`.
    """
    n_steps = n_filled_emission = n_series = 0
    n_final_filled = n_later = n_first_later = 0
    n_rest_final_filled = n_rest_later = 0
    rest_instants: set[datetime] = set()
    n_reg_obs = 0
    reg_publications: set[tuple[int, datetime, datetime]] = set()
    for guid in sorted(steps_by_guid):
        if include_guids is not None and guid not in include_guids:
            continue
        n_series += 1
        emission = steps_by_guid[guid]
        n_steps += len(emission)
        filled_at_emission: set[datetime] = set()
        for step in emission:
            if step.is_empty:
                continue
            if is_late(step, offset):
                raise ValueError(
                    f"series {guid}: step {step.grid_utc.isoformat()} in the emission view holds a "
                    f"datum downloaded after s + {int(offset.total_seconds())} s (D-050 1)"
                )
            n_filled_emission += 1
            filled_at_emission.add(step.grid_utc)
        seen_first = False
        for step in final_steps_by_guid.get(guid, []):
            if step.is_empty:
                continue
            n_final_filled += 1
            later = step.grid_utc not in filled_at_emission
            n_later += later
            if not seen_first:
                seen_first = True
                n_first_later += later
                continue
            n_rest_final_filled += 1
            n_rest_later += later
            if later:
                rest_instants.add(step.grid_utc)
        regressions = last_modified_regressions(observations_by_guid.get(guid, []))
        n_reg_obs += len(regressions)
        reg_publications.update(regressions)
    off_s = int(offset.total_seconds())
    return {
        "value": {
            "view": "emission",
            "empty_at_emission_filled_later": {
                "n": n_later,
                "n_final_filled_steps": n_final_filled,
                "pct_of_final_filled_steps": _pct(n_later, n_final_filled),
                "n_first_steps": n_first_later,
                "n_excluding_first": n_rest_later,
                "n_final_filled_steps_excluding_first": n_rest_final_filled,
                "pct_of_final_filled_steps_excluding_first": _pct(
                    n_rest_later, n_rest_final_filled
                ),
                "step_instants_excluding_first": sorted(t.isoformat() for t in rest_instants),
            },
            "late_steps_in_emission_view": 0,
            "equivalence_check": EQUIVALENCE_CHECK,
            "n_steps": n_steps,
            "n_filled_steps_at_emission": n_filled_emission,
            "last_modified_regressions": {
                "n_publications": len(reg_publications),
                "n_series_observations": n_reg_obs,
            },
            "emission_offset_s": off_s,
            "n_series": n_series,
        },
        "justification": (
            "D-050 1 (precises D-041 and D-035 4): every protocol value is computed on the view at "
            f"the emission instant s + {off_s} s (D-030): a step is filled only if its datum had "
            f"fetched_utc <= s + {off_s} s (D-022). The equivalence check of D-035 4 is no longer "
            "needed. Steps of the main-analysis series that were empty at emission and filled "
            "later (filled in the final grid by a datum downloaded after s + offset) are reported "
            "and count as q1 on that step; the first filled step of each series (collector "
            "start-up) is reported apart. Last-Modified regressions (an observation, in "
            "fetched_utc order, older than the greatest Last-Modified already downloaded for the "
            "series) are counted as a watch on the D-034 assumption."
        ),
        "data_range": None,
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }
