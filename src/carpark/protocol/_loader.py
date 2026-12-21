"""Shared helpers for the protocol scripts: load per-section grid series through the causal reader.

Centralising the loading keeps every protocol script on the single data-access point (D-015) and
avoids subtle drift (every script sees the same ``until`` cutoff and the same section catalogue).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from carpark.data.cut import DataCut, resolve_data_cut
from carpark.data.grid import GridStep, build_series_steps, emission_view
from carpark.data.periods import emission_offset
from carpark.data.reader import CausalReader, Observation, SectionMetadata

__all__ = [
    "DataCut",
    "SeriesBundle",
    "classify_series",
    "load_series_bundle",
    "resolve_data_cut",
    "write_group_output",
    "write_protocol_manifest",
]


@dataclass(frozen=True)
class SeriesBundle:
    """The protocol input: per-section grid steps, observations and metadata at the data cut.

    ``steps_by_guid`` is the grid on the view at the emission instant (D-050 1): a step is filled
    only if its datum had ``fetched_utc <= s + emission_offset()``. Every protocol value is computed
    on it. ``final_steps_by_guid`` is the final grid (every datum downloaded by the cut); it is
    used only to report the steps that were empty at emission and filled later (pasos_tardios).
    ``observations_by_guid`` is the full causal view at the cut; instant-based detectors (q3 at
    ``t``) apply ``fetched_utc <= t`` themselves, which is already the view at ``t``.
    """

    cut: DataCut
    steps_by_guid: dict[str, list[GridStep]]
    metadata_by_guid: dict[str, SectionMetadata]
    database_path: Path
    observations_by_guid: dict[str, list[Observation]]
    final_steps_by_guid: dict[str, list[GridStep]]

    @property
    def until(self) -> datetime:
        """The effective cutoff (``cut.until_utc``)."""
        return self.cut.until_utc

    @property
    def until_source(self) -> str:
        """Where the effective cutoff comes from (``cut.until_source``)."""
        return self.cut.until_source

    def last_observation_last_modified(self) -> datetime | None:
        """Greatest ``last_modified`` among the observations used (the last datum)."""
        all_lm = [o.last_modified for obs in self.observations_by_guid.values() for o in obs]
        return max(all_lm) if all_lm else None


def load_series_bundle(
    db_path: Path, *, requested: datetime, requested_source: str, ceiling: datetime
) -> SeriesBundle:
    """Build every section's 5-minute grid up to the data cut through the causal reader (D-015).

    The cut is :func:`carpark.data.cut.resolve_data_cut` (D-032 H-1): the data end at the last
    capture attempt available at ``requested``, never after ``ceiling`` (``development_end``), and
    the grid ends at the last step already due at the cut (``cut.last_step_utc``, D-032 8).
    Steps are built on the view at the emission instant (D-050 1, :func:`emission_view`).
    """
    steps_by_guid: dict[str, list[GridStep]] = {}
    final_steps_by_guid: dict[str, list[GridStep]] = {}
    offset = emission_offset()
    observations_by_guid: dict[str, list[Observation]] = {}
    metadata_by_guid: dict[str, SectionMetadata] = {}
    with CausalReader(db_path) as reader:
        cut = resolve_data_cut(reader, requested, requested_source, ceiling=ceiling)
        until = cut.until_utc
        metadata_by_guid = dict(reader.section_metadata(until))
        for guid in reader.section_guids():
            observations = reader.observations(guid, until)
            observations_by_guid[guid] = observations
            steps_by_guid[guid] = build_series_steps(
                emission_view(observations, offset), last_step=cut.last_step_utc
            )
            final_steps_by_guid[guid] = build_series_steps(
                observations, last_step=cut.last_step_utc
            )
    return SeriesBundle(
        cut=cut,
        steps_by_guid=steps_by_guid,
        metadata_by_guid=metadata_by_guid,
        database_path=db_path,
        observations_by_guid=observations_by_guid,
        final_steps_by_guid=final_steps_by_guid,
    )


def classify_series(meta: SectionMetadata | None) -> str:
    """Return ``"underground" | "street" | "pmr" | "unknown"`` for the reserve policy and q5/q6.

    Uses the two metadata fields published by Inforcity:

    * ``monitoring_type == "parking"`` -> underground (barrier counter);
    * else, if ``placement_type`` contains ``"accessible"`` -> PMR (disabled slots);
    * else -> street-level sensors.

    Matches the spec rule "calles / subterráneos / PMR" (spec §"Probabilidades de eventos").
    """
    if meta is None:
        return "unknown"
    monitoring = (meta.monitoring_type or "").strip()
    placement = (meta.placement_type or "").lower()
    if monitoring == "parking":
        return "underground"
    if "accessible" in placement:
        return "pmr"
    if monitoring == "parkingsetas":
        return "street"
    return "unknown"


def write_group_output(out_dir: Path, name: str, payload: Mapping[str, Any]) -> Path:
    """Write ``<out_dir>/<name>.json`` (one protocol group).

    Each per-group JSON stands on its own; the orchestrator's ``_index.json`` references them and
    :func:`write_protocol_manifest` writes the directory's D-023 manifest once per pass.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}.json"
    out.write_text(json.dumps(dict(payload), indent=2, sort_keys=True, default=str) + "\n",
                   encoding="utf-8")
    return out


def write_protocol_manifest(
    out_dir: Path,
    groups: Sequence[str],
    *,
    database_path: Path | None,
    until_utc: str,
    until_source: str,
    provisional: bool,
    extra_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the protocol directory's single D-023 manifest, listing every group of the pass."""
    from carpark.eval.manifest import write_manifest

    return write_manifest(
        out_dir,
        database_path=database_path,
        until_utc=until_utc,
        until_source=until_source,
        provisional_params=["protocol_values"] if provisional else None,
        accept_provisional=provisional,
        extra={
            "generator": "carpark.protocol",
            "groups": sorted(groups),
            **(dict(extra_manifest) if extra_manifest else {}),
        },
    )
