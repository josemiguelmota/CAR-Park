"""Build the 23 five-minute series from the database (spec §2; ``make series``).

Run as ``python -m carpark.data.build_series --db <sqlite> --out <dir>``. For each section it
reads the causal observations through :class:`carpark.data.CausalReader`, resamples them onto the
5-minute grid with :func:`carpark.data.build_series_steps`, and writes one Parquet file per
section plus an ``_index.json`` summary. Each row carries the grid-step fields including the
per-sensor counts ``n_items``/``n_items_free``/``n_items_other`` (D-019), as nullable ``Int64``.
By default the embargoed final week is refused (rule 3); pass ``--final-eval`` for the authorised
final evaluation.

The cut is :func:`carpark.data.cut.resolve_data_cut` (the last capture attempt available, D-032
H-1, 8). Unlike ``run_protocol``, this tool does NOT check the collector silence
(:func:`carpark.data.cut.check_collector_silence`, D-032 11 requires it only for the protocol): a
collector outage before the requested cut shortens the series without an error; compare
``last_fetch_utc`` with ``requested_until_utc`` in the manifest.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pandas as pd

from carpark.data.cut import resolve_data_cut
from carpark.data.grid import GRID_STEP, GridStep, build_series_steps
from carpark.data.periods import resolve_until
from carpark.data.reader import CausalReader
from carpark.eval.manifest import write_manifest

_COLUMNS = [
    "grid_utc",
    "last_modified",
    "fetched_utc",
    "total",
    "free",
    "y",
    "inferred",
    "out_of_range",
    "is_empty",
    "n_obs",
    "snapshot_id",
    "n_items",
    "n_items_free",
    "n_items_other",
]


def steps_to_dataframe(steps: list[GridStep]) -> pd.DataFrame:
    """Turn grid steps into a typed DataFrame (nullable ints for K/F, UTC datetimes)."""
    records = [asdict(s) for s in steps]
    df = pd.DataFrame.from_records(records, columns=_COLUMNS)
    for col in ("grid_utc", "last_modified", "fetched_utc"):
        df[col] = pd.to_datetime(df[col], utc=True)
    for col in ("total", "free", "snapshot_id", "n_items", "n_items_free", "n_items_other"):
        df[col] = df[col].astype("Int64")
    df["y"] = df["y"].astype("float64")
    df["n_obs"] = df["n_obs"].astype("int64")
    for col in ("inferred", "out_of_range", "is_empty"):
        df[col] = df[col].astype("bool")
    return df


def _summary(section_guid: str, steps: list[GridStep]) -> dict[str, object]:
    """Per-section counts for the index (steps, holes, out-of-range, inferred).

    Holes are split (D-019): ``n_empty_before_last_obs`` are real gaps inside the observed range
    (the source skipped a step), while ``n_empty_after_last_obs`` is the horizon between the last
    observation and ``floor(t)`` added by the C2 extension -- the future is not a source gap.
    """
    last_filled_idx = max((i for i, s in enumerate(steps) if not s.is_empty), default=-1)
    filled = [s for s in steps if not s.is_empty]
    before = sum(1 for s in steps[: last_filled_idx + 1] if s.is_empty)
    after = sum(1 for s in steps[last_filled_idx + 1 :] if s.is_empty)
    return {
        "section_guid": section_guid,
        "n_steps": len(steps),
        "n_filled": len(filled),
        "n_empty_before_last_obs": before,
        "n_empty_after_last_obs": after,
        "n_out_of_range": sum(1 for s in steps if s.out_of_range),
        "n_inferred": sum(1 for s in filled if s.inferred),
        "first_grid_utc": steps[0].grid_utc.isoformat() if steps else None,
        "last_grid_utc": steps[-1].grid_utc.isoformat() if steps else None,
    }


def build_all_series(
    db_path: Path,
    out_dir: Path,
    *,
    until: datetime,
    final_eval: bool = False,
    until_source: str = "cli",
) -> list[dict[str, object]]:
    """Build and write every section's 5-minute series; return the per-section summaries.

    ``until`` is the requested cut; the data cut is :func:`carpark.data.cut.resolve_data_cut` with
    ``until`` as ceiling, so the default run (``development_end``) uses exactly the protocol's cut
    and last step (D-032 1, 8, 11).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, object]] = []
    with CausalReader(db_path, final_eval=final_eval) as reader:
        # Same cut as the protocol (D-032 11): the last capture attempt available at ``until``
        # and only the steps already due at it (D-032 8). The requested boundary is the ceiling.
        cut = resolve_data_cut(reader, until, until_source, ceiling=until)
        metadata = reader.section_metadata(cut.until_utc)
        for guid in reader.section_guids():  # sorted and deterministic
            steps = build_series_steps(
                reader.observations(guid, cut.until_utc), last_step=cut.last_step_utc
            )
            steps_to_dataframe(steps).to_parquet(
                out_dir / f"{guid}.parquet", engine="pyarrow", index=False
            )
            summary = _summary(guid, steps)
            meta = metadata.get(guid)
            if meta is not None:
                summary["name"] = meta.name
                summary["type"] = meta.type
                summary["placement_type"] = meta.placement_type
                summary["monitoring_type"] = meta.monitoring_type
            summaries.append(summary)
    index = {
        "built_utc": datetime.now(UTC).isoformat(),
        "until_utc": cut.until_utc.isoformat(),
        "until_source": cut.until_source,
        "data_cut": cut.as_manifest(),
        "step_seconds": int(GRID_STEP.total_seconds()),
        "final_eval": final_eval,
        "n_sections": len(summaries),
        "sections": summaries,
    }
    (out_dir / "_index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_manifest(
        out_dir,
        database_path=db_path,
        until_utc=cut.until_utc.isoformat(),
        until_source=cut.until_source,
        extra={"generator": "build_series", "final_eval": final_eval,
               "data_cut": cut.as_manifest()},
    )
    return summaries


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the 23 five-minute parking series.")
    parser.add_argument("--db", required=True, type=Path, help="Path to jerez_parking.sqlite")
    parser.add_argument("--out", required=True, type=Path, help="Output directory for series")
    parser.add_argument(
        "--until",
        type=str,
        default=None,
        help="ISO-8601 UTC cutoff t. Defaults to the periods.yaml development_end (no 'now').",
    )
    parser.add_argument(
        "--period",
        type=str,
        default="development_end",
        help="periods.yaml boundary to use as the cutoff when --until is omitted.",
    )
    parser.add_argument(
        "--final-eval",
        action="store_true",
        help="Authorise reading the embargoed final week (rule 3); logged.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for ``make series``."""
    args = _parse_args(argv)
    until, until_source = resolve_until(args.until, field=args.period)
    summaries = build_all_series(
        args.db, args.out, until=until, final_eval=args.final_eval, until_source=until_source
    )
    total_steps = sum(cast("int", s["n_steps"]) for s in summaries)
    total_empty = sum(cast("int", s["n_empty_before_last_obs"]) for s in summaries)
    print(
        f"Built {len(summaries)} series into {args.out} "
        f"({total_steps} steps, {total_empty} source holes) up to {until.isoformat()}"
    )


if __name__ == "__main__":
    main()
