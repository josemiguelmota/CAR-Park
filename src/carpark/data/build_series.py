"""Build the 23 five-minute series from the database (spec §2; ``make series``).

Run as ``python -m carpark.data.build_series --db <sqlite> --out <dir>``. For each section it
reads the causal observations through :class:`carpark.data.CausalReader`, resamples them onto the
5-minute grid with :func:`carpark.data.build_series_steps`, and writes one Parquet file per
section plus an ``_index.json`` summary. By default the embargoed final week is refused (rule 3);
pass ``--final-eval`` for the authorised final evaluation.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pandas as pd

from carpark.data.grid import GRID_STEP, GridStep, build_series_steps
from carpark.data.reader import CausalReader

_COLUMNS = [
    "grid_utc",
    "last_modified",
    "fetched_utc",
    "total",
    "free",
    "y",
    "inferred",
    "out_of_range",
    "empty",
    "n_obs",
]


def steps_to_dataframe(steps: list[GridStep]) -> pd.DataFrame:
    """Turn grid steps into a typed DataFrame (nullable ints for K/F, UTC datetimes)."""
    records = [asdict(s) for s in steps]
    df = pd.DataFrame.from_records(records, columns=_COLUMNS)
    for col in ("grid_utc", "last_modified", "fetched_utc"):
        df[col] = pd.to_datetime(df[col], utc=True)
    df["total"] = df["total"].astype("Int64")
    df["free"] = df["free"].astype("Int64")
    df["y"] = df["y"].astype("float64")
    df["n_obs"] = df["n_obs"].astype("int64")
    for col in ("inferred", "out_of_range", "empty"):
        df[col] = df[col].astype("bool")
    return df


def _section_metadata(db_path: Path) -> dict[str, dict[str, object]]:
    """Read non-time-indexed section metadata (name, type, placement) if the table exists."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        has_table = con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='sections'"
        ).fetchone()
        if has_table is None:
            return {}
        rows = con.execute(
            "SELECT guid, name, type, placement_type, monitoring_type FROM sections"
        ).fetchall()
    finally:
        con.close()
    return {
        str(r["guid"]): {
            "name": r["name"],
            "type": r["type"],
            "placement_type": r["placement_type"],
            "monitoring_type": r["monitoring_type"],
        }
        for r in rows
    }


def _summary(section_guid: str, steps: list[GridStep]) -> dict[str, object]:
    """Per-section counts for the index (steps, holes, out-of-range, inferred)."""
    filled = [s for s in steps if not s.empty]
    return {
        "section_guid": section_guid,
        "n_steps": len(steps),
        "n_filled": len(filled),
        "n_empty": sum(1 for s in steps if s.empty),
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
) -> list[dict[str, object]]:
    """Build and write every section's 5-minute series; return the per-section summaries."""
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = _section_metadata(db_path)
    summaries: list[dict[str, object]] = []
    with CausalReader(db_path, final_eval=final_eval) as reader:
        for guid in reader.section_guids():  # sorted and deterministic
            steps = build_series_steps(reader.observations(guid, until))
            steps_to_dataframe(steps).to_parquet(
                out_dir / f"{guid}.parquet", engine="pyarrow", index=False
            )
            summary = _summary(guid, steps)
            summary.update(metadata.get(guid, {}))
            summaries.append(summary)
    index = {
        "built_utc": datetime.now(UTC).isoformat(),
        "until_utc": until.isoformat(),
        "step_seconds": int(GRID_STEP.total_seconds()),
        "final_eval": final_eval,
        "n_sections": len(summaries),
        "sections": summaries,
    }
    (out_dir / "_index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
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
        help="ISO-8601 UTC cutoff t (default: now). Only data with last_modified <= t is used.",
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
    if args.until is None:
        until = datetime.now(UTC)
    else:
        text = args.until.replace("Z", "+00:00")
        until = datetime.fromisoformat(text)
        if until.tzinfo is None:
            until = until.replace(tzinfo=UTC)
    summaries = build_all_series(args.db, args.out, until=until, final_eval=args.final_eval)
    total_steps = sum(cast("int", s["n_steps"]) for s in summaries)
    total_empty = sum(cast("int", s["n_empty"]) for s in summaries)
    print(
        f"Built {len(summaries)} series into {args.out} "
        f"({total_steps} steps, {total_empty} empty) up to {until.isoformat()}"
    )


if __name__ == "__main__":
    main()
