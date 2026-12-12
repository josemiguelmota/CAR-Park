"""Replay smoke run: constant predictor (50 free) on one section, h = 60 min (spec §6, M-4, D-030).

Regenerates ``results/replay/smoke_const50_sec0_h60/`` (losses.parquet + _index.json + D-023
manifest). The run is a plumbing check of :func:`carpark.eval.replay.run_replay`, not a result:
the constant predictor ignores its input, so the numbers only reflect the emission schedule, the
target alignment and the revelation policy. Data is read only through ``CausalReader`` (D-015).

Usage (from ``CAR-Park/``)::

    uv run python scripts/replay_smoke.py --db "$CARPARK_DATA/jerez_parking.sqlite"
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from carpark.data.periods import validate_horizon_config
from carpark.data.reader import CausalReader
from carpark.eval.replay import predictor_factory, run_replay, write_replay

RUN_ID = "smoke_const50_sec0_h60"
SERIES_ID = "000520d4-dbf9-4580-a82c-989ad12a47fd"  # same section as the original smoke run
PREDICTOR = "constant_free"
PREDICTOR_KWARGS: dict[str, float] = {"value": 50.0}
HORIZON_MIN = 60
T_START = datetime.fromisoformat("2026-12-08T00:00:00+00:00")
T_END = datetime.fromisoformat("2026-12-10T00:00:00+00:00")
SEEDS = {"predictor": 0}  # the constant predictor is deterministic; recorded for D-023


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Replay smoke run (constant predictor).")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/replay"))
    parser.add_argument(
        "--horizon-min",
        type=int,
        default=HORIZON_MIN,
        help="forecast horizon in minutes; one of 15, 30, 60, 120 (D-031)",
    )
    args = parser.parse_args(argv)
    try:
        horizon_min = validate_horizon_config(args.horizon_min, source="--horizon-min")
    except ValueError as exc:
        parser.error(str(exc))
    run_id = RUN_ID if horizon_min == HORIZON_MIN else f"smoke_const50_sec0_h{horizon_min}"

    predictor = predictor_factory(PREDICTOR, **PREDICTOR_KWARGS)
    with CausalReader(args.db) as reader:
        result = run_replay(
            reader, predictor, SERIES_ID, T_START, T_END, horizon_min=horizon_min
        )
    run_dir = write_replay(
        result,
        args.out,
        run_id=run_id,
        series_id=SERIES_ID,
        predictor_name=PREDICTOR,
        horizon_min=horizon_min,
        t_start=T_START,
        t_end=T_END,
        database_path=args.db,
        provisional=True,
        seeds=SEEDS,
        extra={"predictor_kwargs": PREDICTOR_KWARGS, "generator_script": "scripts/replay_smoke.py"},
    )
    print(run_dir)
    return run_dir


if __name__ == "__main__":
    main()
