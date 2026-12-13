"""Reproducible publication-cadence figures for the data section (D-014, rule 5).

Reads the database only through the official causal reader (single access point, D-015) and
writes the cadence figures to ``results/dataset/cadence.json`` so every such number in the paper
has a reproducible source. The cadence is measured on the minute grid, not to the second: the
source publishes ~6 s after each 5-minute multiple, so the second jitters within +-2 s.

Run as ``python -m carpark.eval.dataset_cadence --db <sqlite> --out <json>``.

The cut is the same as for ``make series`` (:func:`carpark.data.cut.resolve_data_cut`, D-032 11).
Like ``make series`` and unlike ``run_protocol``, it does NOT check the collector silence
(:func:`carpark.data.cut.check_collector_silence`): a collector outage before the requested cut
is not an error here; compare ``last_fetch_utc`` with ``requested_until_utc`` in the manifest.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from datetime import datetime
from itertools import pairwise
from pathlib import Path

from carpark.data.cut import resolve_data_cut
from carpark.data.grid import floor_to_step
from carpark.data.periods import resolve_until
from carpark.data.reader import CausalReader, PublicationRecord, SnapshotRecord
from carpark.eval.manifest import write_manifest


def _round_pct(a: int, b: int) -> float | None:
    return round(100.0 * a / b, 3) if b else None


def _interval_seconds(instants: list[datetime]) -> list[float]:
    return [(b - a).total_seconds() for a, b in pairwise(instants)]


def _minute_grid_counts(interval_seconds: list[float]) -> dict[str, int]:
    """Count intervals rounded to whole minutes (the grid cadence, not the second)."""
    counts = Counter(round(s / 60.0) for s in interval_seconds)
    return {str(k): int(v) for k, v in sorted(counts.items())}


def compute_cadence(
    pubs: list[PublicationRecord], snaps: list[SnapshotRecord]
) -> dict[str, object]:
    """Compute cadence figures from publication and snapshot records (pure; D-014)."""
    pub_lms = sorted({p.last_modified for p in pubs})
    pub_iv = _interval_seconds(pub_lms)
    n_inferred = sum(1 for p in pubs if p.inferred)

    publications: dict[str, object] = {
        "n_rows": len(pubs),
        "n_inferred": n_inferred,
        "pct_inferred": _round_pct(n_inferred, len(pubs)),
        "n_distinct_last_modified": len(pub_lms),
        "n_intervals": len(pub_iv),
        "all_minute_part_multiple_of_5": all(lm.minute % 5 == 0 for lm in pub_lms),
        "minute_part_mod5_counts": {
            str(k): int(v) for k, v in sorted(Counter(lm.minute % 5 for lm in pub_lms).items())
        },
        "seconds_past_mark_counts": {
            str(k): int(v) for k, v in sorted(Counter(lm.second for lm in pub_lms).items())
        },
        "interval_seconds": {
            "n_exactly_300": sum(1 for s in pub_iv if s == 300.0),
            "n_within_300_pm2": sum(1 for s in pub_iv if abs(s - 300.0) <= 2.0),
            "n_ge_600": sum(1 for s in pub_iv if s >= 600.0),
            "min": min(pub_iv) if pub_iv else None,
            "max": max(pub_iv) if pub_iv else None,
            "median": statistics.median(pub_iv) if pub_iv else None,
        },
        "interval_minute_grid_counts": _minute_grid_counts(pub_iv),
    }

    snap_lms = sorted({s.last_modified for s in snaps})
    snap_iv = _interval_seconds(snap_lms)
    snapshots: dict[str, object] = {
        "n_distinct": len(snaps),
        "n_distinct_last_modified": len(snap_lms),
        "n_intervals": len(snap_iv),
        "interval_minute_grid_counts": _minute_grid_counts(snap_iv),
    }

    return {
        "generated_by": "carpark.eval.dataset_cadence",
        "range": {
            "first_last_modified_utc": pub_lms[0].isoformat() if pub_lms else None,
            "last_last_modified_utc": pub_lms[-1].isoformat() if pub_lms else None,
        },
        "publications": publications,
        "snapshots": snapshots,
    }


def build_cadence(
    db_path: Path, *, until: datetime, final_eval: bool = False, until_source: str = "cli"
) -> dict[str, object]:
    """Read records through the causal reader and compute the cadence figures (D-015).

    Uses the same data cut as the protocol and ``make series`` (D-032 11): the last capture attempt
    available at ``until`` (the requested cut is the ceiling), and only records whose grid step is
    already due at the cut (``last_modified`` floored to a step ``<= cut.last_step_utc``, D-032 8).
    """
    with CausalReader(db_path, final_eval=final_eval) as reader:
        cut = resolve_data_cut(reader, until, until_source, ceiling=until)
        pubs = [
            p for p in reader.publication_records(cut.until_utc)
            if floor_to_step(p.last_modified) <= cut.last_step_utc
        ]
        snaps = [
            s for s in reader.snapshot_records(cut.until_utc)
            if floor_to_step(s.last_modified) <= cut.last_step_utc
        ]
    result = compute_cadence(pubs, snaps)
    result["until_utc"] = cut.until_utc.isoformat()
    result["until_source"] = cut.until_source
    result["data_cut"] = cut.as_manifest()
    result["final_eval"] = final_eval
    return result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute publication cadence figures (D-014).")
    parser.add_argument("--db", required=True, type=Path, help="Path to jerez_parking.sqlite")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/dataset/cadence.json"),
        help="Output JSON path (default: results/dataset/cadence.json)",
    )
    parser.add_argument(
        "--until",
        type=str,
        default=None,
        help="ISO-8601 UTC cutoff. Defaults to the periods.yaml development_end (no 'now').",
    )
    parser.add_argument(
        "--period",
        type=str,
        default="development_end",
        help="periods.yaml boundary to use as the cutoff when --until is omitted.",
    )
    parser.add_argument("--final-eval", action="store_true", help="Authorise the embargoed week.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for the cadence generator."""
    args = _parse_args(argv)
    until, until_source = resolve_until(args.until, field=args.period)
    result = build_cadence(
        args.db, until=until, final_eval=args.final_eval, until_source=until_source
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_manifest(
        args.out.parent,
        database_path=args.db,
        until_utc=str(result["until_utc"]),
        until_source=str(result["until_source"]),
        extra={"generator": "dataset_cadence", "final_eval": args.final_eval,
               "data_cut": result["data_cut"]},
    )
    print(f"Wrote cadence figures to {args.out}")


if __name__ == "__main__":
    main()
