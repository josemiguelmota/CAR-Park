"""Shared helpers for the protocol scripts: load per-section grid series through the causal reader.

Centralising the loading keeps every protocol script on the single data-access point (D-015) and
avoids subtle drift (every script sees the same ``until`` cutoff and the same section catalogue).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from carpark.data.grid import GridStep, build_series_steps
from carpark.data.reader import CausalReader, Observation, SectionMetadata

__all__ = ["SeriesBundle", "classify_series", "load_series_bundle", "write_group_output"]


@dataclass(frozen=True)
class SeriesBundle:
    """The protocol input: per-section grid steps and metadata at a cutoff ``until``."""

    until: datetime
    until_source: str
    steps_by_guid: dict[str, list[GridStep]]
    metadata_by_guid: dict[str, SectionMetadata]
    database_path: Path
    observations_by_guid: dict[str, list[Observation]]


def load_series_bundle(
    db_path: Path, *, until: datetime, until_source: str
) -> SeriesBundle:
    """Build every section's 5-minute grid up to ``until`` through the causal reader (D-015)."""
    steps_by_guid: dict[str, list[GridStep]] = {}
    observations_by_guid: dict[str, list[Observation]] = {}
    metadata_by_guid: dict[str, SectionMetadata] = {}
    with CausalReader(db_path) as reader:
        metadata_by_guid = dict(reader.section_metadata(until))
        for guid in reader.section_guids():
            observations = reader.observations(guid, until)
            observations_by_guid[guid] = observations
            steps_by_guid[guid] = build_series_steps(observations, until=until)
    return SeriesBundle(
        until=until,
        until_source=until_source,
        steps_by_guid=steps_by_guid,
        metadata_by_guid=metadata_by_guid,
        database_path=db_path,
        observations_by_guid=observations_by_guid,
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


def write_group_output(
    out_dir: Path,
    name: str,
    payload: Mapping[str, Any],
    *,
    database_path: Path | None,
    until_utc: str,
    until_source: str,
    provisional: bool,
    extra_manifest: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``<out_dir>/<name>.json`` and the directory's D-023 manifest.

    Each per-group JSON stands on its own; the orchestrator's ``_index.json`` references them.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}.json"
    out.write_text(json.dumps(dict(payload), indent=2, sort_keys=True, default=str) + "\n",
                   encoding="utf-8")
    # One manifest for the whole protocol directory (D-023 "per file or per directory").
    from carpark.eval.manifest import write_manifest

    write_manifest(
        out_dir,
        database_path=database_path,
        until_utc=until_utc,
        until_source=until_source,
        provisional_params=["protocol_values"] if provisional else None,
        accept_provisional=provisional,
        extra={
            "generator": "carpark.protocol",
            "groups": name,
            **(dict(extra_manifest) if extra_manifest else {}),
        },
    )
    return out
