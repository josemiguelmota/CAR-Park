"""Protocol A: chronological replay for a single (section, predictor) pair (spec §6, D-025).

The replay walks the 5-minute grid between ``t_start`` and ``t_end``, at each step:

* queries the *causal* reader for the publication in force at ``t`` (D-022), i.e.
  ``reader.latest(sec, t)``;
* calls the predictor with that published view -- never with anything future;
* at ``t + horizon`` compares the prediction to the publication in force then, computing the
  per-step MAE and MSE normalised by the capacity ``K(t + h)`` vigente en that instant (spec rule
  "capacidad variable").

The replay returns a tidy DataFrame (``t, y_true, y_hat, k, loss``) and writes one parquet per run
under ``results/replay/<run_id>/losses.parquet`` with a D-023 manifest. It is deterministic given
the same reader, predictor and bounds; this module does not open the database directly (D-015).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from carpark.data.grid import GRID_STEP, floor_to_step
from carpark.data.reader import CausalReader, Observation
from carpark.eval.losses import (
    mae_normalized_with_mask,
    mse_normalized_with_mask,
    out_of_range_mask,
    per_step_absolute_error,
)
from carpark.eval.manifest import write_manifest

__all__ = ["Predictor", "ReplayResult", "constant_free_predictor", "run_replay", "write_replay"]


class Predictor(Protocol):
    """A step-wise predictor: given the publication in force at ``t``, return a free-slot forecast.

    Implementations must be pure w.r.t. anything beyond ``published`` (no hidden state tied to the
    future, no database handle); state across steps is allowed but must only reflect information
    with ``last_modified <= t``. Return ``None`` when no prediction is possible.
    """

    def __call__(self, published: Observation | None, t: datetime) -> float | None: ...


class ReplayResult:
    """Outputs of one replay run: the per-step losses DataFrame and summary scalars."""

    __slots__ = (
        "losses",
        "mae",
        "mae_sensitivity",
        "mse",
        "mse_sensitivity",
        "n_excluded",
        "n_scored",
        "n_steps",
    )

    def __init__(
        self,
        losses: pd.DataFrame,
        mae: float,
        mse: float,
        n_steps: int,
        n_scored: int,
        mae_sensitivity: float = float("nan"),
        mse_sensitivity: float = float("nan"),
        n_excluded: int = 0,
    ):
        self.losses = losses
        self.mae = mae
        self.mse = mse
        self.n_steps = n_steps
        self.n_scored = n_scored
        self.mae_sensitivity = mae_sensitivity
        self.mse_sensitivity = mse_sensitivity
        self.n_excluded = n_excluded


def constant_free_predictor(value: float) -> Predictor:
    """Return a trivial predictor that always outputs ``value`` free slots (useful for tests)."""

    def _predict(published: Observation | None, t: datetime) -> float | None:
        return float(value)

    return _predict


def _iter_steps(t_start: datetime, t_end: datetime, step: timedelta) -> list[datetime]:
    start = floor_to_step(t_start, step)
    end = floor_to_step(t_end, step)
    out: list[datetime] = []
    cur = start
    while cur <= end:
        out.append(cur)
        cur = cur + step
    return out


def run_replay(
    reader: CausalReader,
    predictor: Predictor,
    series_id: str,
    t_start: datetime,
    t_end: datetime,
    *,
    horizon_min: int = 60,
    step: timedelta = GRID_STEP,
) -> ReplayResult:
    """Replay a predictor over one section, returning per-step losses (Protocol A, D-022, D-025).

    At each grid instant ``t`` the predictor sees only ``reader.latest(sec, t)`` (strict causality).
    The ground truth at ``t`` is compared to the prediction made at ``t - horizon``. The loss is
    MAE normalised by ``K(t)`` vigente, and is ``NaN`` when either side is missing.
    """
    if horizon_min <= 0:
        raise ValueError("horizon_min must be positive")
    horizon = timedelta(minutes=horizon_min)
    grid = _iter_steps(t_start, t_end, step)
    predictions: dict[datetime, float] = {}

    rows: list[dict[str, float | datetime | None]] = []
    for t in grid:
        published = reader.latest(series_id, t)
        y_hat = predictor(published, t)
        if y_hat is not None:
            predictions[t + horizon] = float(y_hat)

        true_obs = reader.latest(series_id, t)
        y_true = float(true_obs.free) if (true_obs and true_obs.free is not None) else np.nan
        k = float(true_obs.total) if (true_obs and true_obs.total is not None) else np.nan
        y_hat_for_t = predictions.get(t, np.nan)
        loss = float(
            per_step_absolute_error(np.array([y_true]), np.array([y_hat_for_t]), np.array([k]))[0]
        )
        rows.append(
            {
                "t": t,
                "y_true": y_true,
                "y_hat": y_hat_for_t,
                "k": k,
                "loss": loss,
            }
        )

    df = pd.DataFrame.from_records(
        rows, columns=["t", "y_true", "y_hat", "k", "loss"]
    )
    df["t"] = pd.to_datetime(df["t"], utc=True)
    for col in ("y_true", "y_hat", "k", "loss"):
        df[col] = df[col].astype("float64")

    # D-027 option (b): out_of_range (F<0 or F>K) excluded from main loss; (a) kept as sensitivity.
    df["out_of_range"] = out_of_range_mask(df["y_true"].to_numpy(), df["k"].to_numpy())
    df.loc[df["out_of_range"], "loss"] = np.nan  # main loss excludes out-of-range (D-027 b).

    valid = df.dropna(subset=["loss"])
    n_scored = len(valid)
    y_t_all = df["y_true"].to_numpy()
    y_h_all = df["y_hat"].to_numpy()
    k_all = df["k"].to_numpy()
    mae, mae_sens, n_excluded = mae_normalized_with_mask(y_t_all, y_h_all, k_all)
    mse, mse_sens, _ = mse_normalized_with_mask(y_t_all, y_h_all, k_all)
    return ReplayResult(
        losses=df,
        mae=mae,
        mse=mse,
        n_steps=len(df),
        n_scored=n_scored,
        mae_sensitivity=mae_sens,
        mse_sensitivity=mse_sens,
        n_excluded=n_excluded,
    )


def write_replay(
    result: ReplayResult,
    out_dir: Path,
    *,
    run_id: str,
    series_id: str,
    predictor_name: str,
    horizon_min: int,
    t_start: datetime,
    t_end: datetime,
    database_path: Path | None,
    provisional: bool,
    seeds: dict[str, int] | None = None,
    extra: dict[str, object] | None = None,
) -> Path:
    """Write the per-step losses parquet, the summary ``_index.json`` and the D-023 manifest."""
    run_dir = Path(out_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    result.losses.to_parquet(run_dir / "losses.parquet", engine="pyarrow", index=False)
    summary = {
        "built_utc": datetime.now(UTC).isoformat(),
        "run_id": run_id,
        "series_id": series_id,
        "predictor": predictor_name,
        "horizon_min": horizon_min,
        "t_start_utc": t_start.isoformat(),
        "t_end_utc": t_end.isoformat(),
        "n_steps": result.n_steps,
        "n_scored": result.n_scored,
        "mae_normalized": result.mae,
        "mse_normalized": result.mse,
        "mae_sensitivity_option_a": result.mae_sensitivity,
        "mse_sensitivity_option_a": result.mse_sensitivity,
        "n_out_of_range_excluded": result.n_excluded,
        "provisional": provisional,
    }
    if extra:
        summary.update({k: v for k, v in extra.items() if k not in summary})
    (run_dir / "_index.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    write_manifest(
        run_dir,
        database_path=database_path,
        until_utc=t_end.isoformat(),
        until_source="replay",
        seeds=seeds,
        provisional_params=["protocol_values"] if provisional else None,
        accept_provisional=provisional,
        extra={
            "generator": "carpark.eval.replay",
            "series_id": series_id,
            "predictor": predictor_name,
            "horizon_min": horizon_min,
            "t_start_utc": t_start.isoformat(),
        },
    )
    return run_dir


# For orchestrators that want to call a named predictor by string key.
_PREDICTOR_FACTORY: dict[str, Callable[..., Predictor]] = {
    "constant_free": lambda value=0.0: constant_free_predictor(float(value)),
}


def predictor_factory(name: str, **kwargs: object) -> Predictor:
    """Return a built-in predictor by name (used by the scripts; extend as new models land)."""
    if name not in _PREDICTOR_FACTORY:
        raise KeyError(f"unknown predictor {name!r}; known: {sorted(_PREDICTOR_FACTORY)}")
    return _PREDICTOR_FACTORY[name](**kwargs)
