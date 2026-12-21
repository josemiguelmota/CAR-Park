"""Run every protocol-value script and write the group JSONs + index to results/protocol/.

Each group is a pure function on the per-section grid steps loaded through
:class:`carpark.data.CausalReader` (single data access point, D-015). The orchestrator writes:

* one ``results/protocol/<group>.json`` per group;
* ``results/protocol/_index.json`` summarising every group and marking the run as provisional when
  ``--provisional`` is passed (the 19-dic rerun will drop the flag).
* one directory-level D-023 ``manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from carpark.data.calendar import load_calendar
from carpark.data.cut import check_collector_silence, resolve_data_cut
from carpark.data.grid import GRID_STEP
from carpark.data.periods import (
    emission_offset,
    load_periods,
    resolve_until,
    validate_horizon_config,
)
from carpark.data.reader import CausalReader
from carpark.protocol import (
    criterio_plaza_atascada,
    demanda_horaria,
    free_negative,
    horario_actividad,
    maximo_q4,
    niveles_benchmark,
    pasos_tardios,
    reserva_r,
    validez_series,
)
from carpark.protocol import (
    n_min as n_min_mod,
)
from carpark.protocol._loader import classify_series, load_series_bundle, write_group_output
from carpark.quality.detectors import (
    Q1_WINDOW_MIN,
    Q4_MIN_HISTORY_DAYS,
    holiday_days,
)


def _names(bundle_metadata: dict[str, object]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for guid, meta in bundle_metadata.items():
        out[guid] = getattr(meta, "name", None)  # type: ignore[arg-type]
    return out


def activity_windows(horario: dict[str, Any]) -> dict[str, tuple[int, int] | None]:
    """Per-series q2 activity window ``(open, close)`` from the horario_actividad payload."""
    out: dict[str, tuple[int, int] | None] = {}
    for row in horario["value"]:
        open_local, close_local = row["open_local"], row["close_local"]
        out[row["section_guid"]] = (
            None if open_local is None or close_local is None else (open_local, close_local)
        )
    return out


# Horizon of the persistence losses behind the n_min monotone check (60 min, the n_min default).
N_MIN_HORIZON_MIN = 60


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run every protocol script.")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/protocol"))
    parser.add_argument("--until", type=str, default=None)
    parser.add_argument("--period", type=str, default="development_end")
    parser.add_argument(
        "--provisional",
        action="store_true",
        help="Tag every group as provisional (today's partial-data run).",
    )
    parser.add_argument(
        "--n-min-horizon-min",
        type=int,
        default=N_MIN_HORIZON_MIN,
        help="horizon (minutes) of the n_min persistence check; one of 15, 30, 60, 120 (D-031)",
    )
    args = parser.parse_args(argv)
    try:
        n_min_horizon_min = validate_horizon_config(
            args.n_min_horizon_min, source="--n-min-horizon-min"
        )
    except ValueError as exc:
        parser.error(str(exc))
    n_min_horizon_steps = n_min_horizon_min * 60 // int(GRID_STEP.total_seconds())

    requested, requested_source = resolve_until(args.until, field=args.period)
    development_end = load_periods().development_end
    if requested > development_end:
        parser.error(
            f"--until/--period {requested.isoformat()} is after development_end "
            f"{development_end.isoformat()} (D-033): the protocol uses development data only"
        )
    # D-032 H-1: cut at the last capture attempt available (never past development_end), so no
    # future empty steps are materialised.
    # D-032 11: a collector outage at the end of the period must not be hidden by an earlier cut
    # (checked before the expensive load).
    with CausalReader(args.db) as reader:
        try:
            check_collector_silence(
                resolve_data_cut(reader, requested, requested_source, ceiling=development_end)
            )
        except ValueError as exc:
            parser.error(str(exc))
    bundle = load_series_bundle(
        args.db, requested=requested, requested_source=requested_source, ceiling=development_end
    )
    until, until_source = bundle.until, bundle.until_source
    last_lm = bundle.last_observation_last_modified()
    data_cut = {
        **bundle.cut.as_manifest(),
        "last_observation_last_modified_utc": last_lm.isoformat() if last_lm else None,
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # B-1 + D-026: pool / cross-series aggregators must exclude verified-source-failure series.
    include_guids = validez_series.main_analysis_guids_from_bundle(bundle.steps_by_guid)

    groups_outputs: dict[str, Path] = {}

    holidays, unverified = holiday_days(load_calendar())
    # D-032 7: car-park type per series (the spec's underground / street / PMR split).
    type_by_guid = {
        g: classify_series(bundle.metadata_by_guid.get(g)) for g in bundle.steps_by_guid
    }
    # horario_actividad and maximo_q4 run first: niveles_benchmark uses their values from THIS run
    # (q2 activity windows; q4 maximum, D-032 H-4). The types, holidays and main-analysis series
    # feed only the q2 load diagnostic per type (D-037 2).
    horario = horario_actividad.compute_group(
        bundle.steps_by_guid, _names(bundle.metadata_by_guid), provisional=args.provisional,
        type_by_guid=type_by_guid, holidays=holidays, include_guids=include_guids,
    )
    # D-036 2: a 0-24 activity window is an error in a non-provisional run (nothing is written);
    # with --provisional it stays a warning (stderr + _index.json).
    if horario["series_with_window_24h"] and not args.provisional:
        parser.error(
            f"{len(horario['series_with_window_24h'])} series have a 0-24 activity window, "
            "which is not valid (D-036 2): "
            + ", ".join(horario["series_with_window_24h"])
        )
    # m-2 (D-036 review): an hour with pairs on fewer than half of the days of a series with a
    # window biases its quiet block; an error in a non-provisional run (nothing is written).
    few_pairs = horario["series_with_hours_with_few_pairs"]
    if few_pairs and not args.provisional:
        parser.error(
            f"{len(few_pairs)} series have hours with few pairs (fewer than half of the days), "
            "which bias the q2 quiet block (m-2): " + ", ".join(few_pairs)
        )
    groups_outputs["horario_actividad"] = write_group_output(
        out_dir, "horario_actividad", horario,
        database_path=args.db, until_utc=until.isoformat(), until_source=until_source,
        provisional=args.provisional, extra_manifest={"data_cut": data_cut},
    )
    groups_outputs["criterio_plaza_atascada"] = write_group_output(
        out_dir, "criterio_plaza_atascada",
        criterio_plaza_atascada.compute_group(
            bundle.steps_by_guid, provisional=args.provisional,
            include_guids=include_guids,
        ),
        database_path=args.db, until_utc=until.isoformat(), until_source=until_source,
        provisional=args.provisional, extra_manifest={"data_cut": data_cut},
    )
    maximo = maximo_q4.compute_group(
        bundle.steps_by_guid, provisional=args.provisional, include_guids=include_guids,
        min_history=Q4_MIN_HISTORY_DAYS,
    )
    groups_outputs["maximo_q4"] = write_group_output(
        out_dir, "maximo_q4", maximo,
        database_path=args.db, until_utc=until.isoformat(), until_source=until_source,
        provisional=args.provisional, extra_manifest={"data_cut": data_cut},
    )
    if maximo["value"] is None:
        raise SystemExit("maximo_q4 produced no value: cannot compute the q4 benchmark levels")
    level_inputs = niveles_benchmark.LevelInputs(
        q1_window_min=Q1_WINDOW_MIN,
        q4_max_score=float(maximo["value"]),
        q4_min_history=Q4_MIN_HISTORY_DAYS,
        emission_offset=emission_offset(),
        activity_by_guid=activity_windows(horario),
        holidays=holidays,
        unverified_holidays=unverified,
        # D-032 7: q4 levels per car-park type (the spec's underground / street / PMR split).
        type_by_guid=type_by_guid,
    )
    groups_outputs["niveles_benchmark"] = write_group_output(
        out_dir, "niveles_benchmark",
        niveles_benchmark.compute_group(
            bundle.steps_by_guid, bundle.observations_by_guid, level_inputs,
            provisional=args.provisional, include_guids=include_guids,
        ),
        database_path=args.db, until_utc=until.isoformat(), until_source=until_source,
        provisional=args.provisional, extra_manifest={"data_cut": data_cut},
    )
    groups_outputs["n_min"] = write_group_output(
        out_dir, "n_min",
        n_min_mod.compute_group(
            bundle.steps_by_guid, provisional=args.provisional,
            include_guids=include_guids, horizon_steps=n_min_horizon_steps,
        ),
        database_path=args.db, until_utc=until.isoformat(), until_source=until_source,
        provisional=args.provisional, extra_manifest={"data_cut": data_cut},
    )
    groups_outputs["reserva_r"] = write_group_output(
        out_dir, "reserva_r",
        reserva_r.compute_group(
            bundle.steps_by_guid, bundle.metadata_by_guid, provisional=args.provisional,
        ),
        database_path=args.db, until_utc=until.isoformat(), until_source=until_source,
        provisional=args.provisional, extra_manifest={"data_cut": data_cut},
    )
    groups_outputs["validez_series"] = write_group_output(
        out_dir, "validez_series",
        validez_series.compute_group(
            bundle.steps_by_guid, bundle.metadata_by_guid, provisional=args.provisional,
        ),
        database_path=args.db, until_utc=until.isoformat(), until_source=until_source,
        provisional=args.provisional, extra_manifest={"data_cut": data_cut},
    )
    groups_outputs["free_negative"] = write_group_output(
        out_dir, "free_negative",
        free_negative.compute_group(
            bundle.steps_by_guid, bundle.metadata_by_guid, provisional=args.provisional,
        ),
        database_path=args.db, until_utc=until.isoformat(), until_source=until_source,
        provisional=args.provisional, extra_manifest={"data_cut": data_cut},
    )

    groups_outputs["pasos_tardios"] = write_group_output(
        out_dir, "pasos_tardios",
        pasos_tardios.compute_group(
            bundle.steps_by_guid, final_steps_by_guid=bundle.final_steps_by_guid,
            observations_by_guid=bundle.observations_by_guid,
            offset=emission_offset(), provisional=args.provisional,
            include_guids=include_guids,
        ),
        database_path=args.db, until_utc=until.isoformat(), until_source=until_source,
        provisional=args.provisional, extra_manifest={"data_cut": data_cut},
    )
    # D-052 B7: high/low demand hours per main-analysis series (H5 regime); an hour without valid
    # steps is an error in a non-provisional run (nothing is written).
    try:
        demanda = demanda_horaria.compute_group(
            bundle.steps_by_guid, include_guids=include_guids, provisional=args.provisional,
        )
    except ValueError as exc:
        parser.error(str(exc))
    groups_outputs["demanda_horaria"] = write_group_output(
        out_dir, "demanda_horaria", demanda,
        database_path=args.db, until_utc=until.isoformat(), until_source=until_source,
        provisional=args.provisional, extra_manifest={"data_cut": data_cut},
    )

    index = {
        "built_utc": datetime.now(UTC).isoformat(),
        **data_cut,
        "provisional": args.provisional,
        # D-050 1: every group is computed on the grid as seen at the emission instant s + offset.
        "grid_view": "emission",
        "groups": sorted(groups_outputs),
        # Review 2026-12-19 M-2: the registered (frozen) list of q2 = 0 series and its border;
        # details per series in horario_actividad.json (q2_zero_series_frozen).
        "q2_zero_series_frozen": {
            "section_guids": horario["q2_zero_series_frozen"]["section_guids"],
            "borderline_series": horario["q2_zero_series_frozen"]["borderline_series"],
            "threshold": horario["q2_zero_series_frozen"]["threshold"],
            "max_p_change_by_series": {
                r["section_guid"]: r["max_p_change"]
                for r in horario["q2_zero_series_frozen"]["series"]
            },
        },
        # D-036 2: a 0-24 activity window is not valid (error without --provisional).
        "warnings": {
            "window_24h": horario["series_with_window_24h"],
            "hours_with_few_pairs": few_pairs,  # m-2: error without --provisional
            # D-052 B7: hours without valid steps (error without --provisional).
            "demand_hours_without_steps": demanda["series_with_empty_hours"],
        },
    }
    (out_dir / "_index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    tag = " [PROVISIONAL]" if args.provisional else ""
    print(f"Wrote {len(groups_outputs)} protocol groups to {out_dir}{tag}")
    if horario["series_with_window_24h"]:
        print(
            f"WARNING: {len(horario['series_with_window_24h'])} series have a 0-24 activity "
            "window, which is not valid (D-036 2; an error without --provisional): see "
            "horario_actividad.json",
            file=sys.stderr,
        )
    if few_pairs:
        print(
            f"WARNING: {len(few_pairs)} series have hours with few pairs (m-2; an error without "
            "--provisional): see horario_actividad.json",
            file=sys.stderr,
        )
    if demanda["series_with_empty_hours"]:
        print(
            f"WARNING: {len(demanda['series_with_empty_hours'])} series have local hours without "
            "valid steps (D-052 B7; an error without --provisional): see demanda_horaria.json",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
