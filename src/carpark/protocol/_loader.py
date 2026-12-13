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

__all__ = [
    "DataCut",
    "SeriesBundle",
    "classify_series",
    "load_series_bundle",
    "resolve_data_cut",
    "write_group_output",
]


@dataclass(frozen=True)
class DataCut:
    """The protocol cutoff: the last datum available, never past ``development_end`` (D-032 H-1).

    ``until_utc`` is the ``fetched_utc`` of the last ``fetch_log`` attempt (successful or not)
    available at ``requested_utc`` (D-022 availability); steps after it are never materialised,
    because the data does not exist yet (they are neither q1 absences nor q3 staleness).
    """

    until_utc: datetime
    until_source: str
    requested_utc: datetime
    requested_source: str
    ceiling_utc: datetime
    last_fetch_utc: datetime
    last_ok_fetch_utc: datetime | None

    @property
    def until(self) -> datetime:
        """Alias of ``until_utc``."""
        return self.until_utc

    def as_manifest(self) -> dict[str, str | None]:
        """JSON-ready record of the cut for the manifest and ``_index.json``."""
        return {
            "until_utc": self.until_utc.isoformat(),
            "until_source": self.until_source,
            "requested_until_utc": self.requested_utc.isoformat(),
            "requested_until_source": self.requested_source,
            "development_end_utc": self.ceiling_utc.isoformat(),
            "last_fetch_utc": self.last_fetch_utc.isoformat(),
            "last_ok_fetch_utc": (
                self.last_ok_fetch_utc.isoformat() if self.last_ok_fetch_utc else None
            ),
        }


def resolve_data_cut(
    reader: CausalReader, requested: datetime, requested_source: str, *, ceiling: datetime
) -> DataCut:
    """Cut at the last ``fetch_log`` attempt available at ``requested`` (D-032 H-1, D-033).

    Raises ``ValueError`` if ``requested`` is after ``ceiling`` (the development period end: the
    protocol uses development data only) or if no capture attempt is available at ``requested``.
    """
    if requested > ceiling:
        raise ValueError(
            f"protocol cutoff {requested.isoformat()} is after development_end "
            f"{ceiling.isoformat()} (D-033): the protocol uses development data only"
        )
    attempts = reader.fetch_log(requested)
    if not attempts:
        raise ValueError(f"no fetch_log attempt available at {requested.isoformat()}")
    last = attempts[-1].fetched_utc
    ok = [a.fetched_utc for a in attempts if a.ok]
    until = min(requested, last)
    source = (
        f"fetch_log:last_fetched_utc<={requested_source}" if until < requested
        else requested_source
    )
    return DataCut(
        until_utc=until,
        until_source=source,
        requested_utc=requested,
        requested_source=requested_source,
        ceiling_utc=ceiling,
        last_fetch_utc=last,
        last_ok_fetch_utc=ok[-1] if ok else None,
    )


@dataclass(frozen=True)
class SeriesBundle:
    """The protocol input: per-section grid steps, observations and metadata at the data cut."""

    cut: DataCut
    steps_by_guid: dict[str, list[GridStep]]
    metadata_by_guid: dict[str, SectionMetadata]
    database_path: Path
    observations_by_guid: dict[str, list[Observation]]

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

    The cut is :func:`resolve_data_cut` (D-032 H-1): the grid ends at the last capture attempt
    available at ``requested``, never after ``ceiling`` (``development_end``).
    """
    steps_by_guid: dict[str, list[GridStep]] = {}
    observations_by_guid: dict[str, list[Observation]] = {}
    metadata_by_guid: dict[str, SectionMetadata] = {}
    with CausalReader(db_path) as reader:
        cut = resolve_data_cut(reader, requested, requested_source, ceiling=ceiling)
        until = cut.until_utc
        metadata_by_guid = dict(reader.section_metadata(until))
        for guid in reader.section_guids():
            observations = reader.observations(guid, until)
            observations_by_guid[guid] = observations
            steps_by_guid[guid] = build_series_steps(observations, until=until)
    return SeriesBundle(
        cut=cut,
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
