"""Protocol A: chronological replay for a single (section, predictor) pair (spec §6, D-022, D-025).

Semantics (M-4, updated after the methodological review of prompt 2.1):

* The predictor's causal view at ``t_pred`` is ``reader.latest(sec, t_pred)``: the last publication
  with ``fetched_utc <= t_pred`` (and ``last_modified <= t_pred``). ``fetched_utc`` is what fixes
  "what the system knows at t"; ``last_modified`` places the observation on the 5-minute grid
  (``floor_to_step(last_modified)``) and defines q3, and is the field the embargo gates (D-012).
* The ground truth of a prediction made at ``t_pred`` for horizon ``h`` is the value of the grid
  step at ``t_pred + h``: the last observation whose ``last_modified`` falls in
  ``[t_pred + h, t_pred + h + GRID_STEP)`` (the step's bin).
* The loss is REVEALED only once that observation is available to the system:
  ``t_reveal = fetched_utc`` of that observation (``revelation_policy = "fetched_utc_of_step"``).
  Before ``t_reveal`` the prediction is ``dangling`` and no loss row is emitted.

Output per replay run:

* A tidy DataFrame of REVEALED losses, one row each:
  ``(t_pred, t_reveal, target_t, y_hat, y_true, k, loss, out_of_range)``. Rows are sorted by
  ``t_reveal``. Rows are not emitted for unrevealed predictions.
* Summary scalars: counts of predictions made, revealed, dangling and out-of-range; pooled
  mae/mse normalised by ``K(t_reveal)`` with D-027 handled per step.

Reserved file layout (unchanged): ``results/replay/<run_id>/losses.parquet`` +
``_index.json`` + D-023 ``manifest.json``.

This module does not open the database directly (D-015).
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
from carpark.eval.losses import out_of_range_mask, per_step_absolute_error
from carpark.eval.manifest import write_manifest

__all__ = [
    "Predictor",
    "ReplayResult",
    "constant_free_predictor",
    "persistence_predictor",
    "run_replay",
    "write_replay",
]


class Predictor(Protocol):
    """A step-wise predictor: given the publication in force at ``t``, return a free-slot forecast.

    Implementations must be pure w.r.t. anything beyond ``published`` (no hidden state tied to the
    future, no database handle); state across steps is allowed but must only reflect information
    with ``fetched_utc <= t`` and ``last_modified <= t``. Return ``None`` when no prediction is
    possible.
    """

    def __call__(self, published: Observation | None, t: datetime) -> float | None: ...


class ReplayResult:
    """Outputs of one replay run (M-4): revealed per-prediction losses and summary scalars.

    Fields:

    * ``losses``: DataFrame of REVEALED losses, columns
      ``(t_pred, t_reveal, target_t, y_hat, y_true, k, loss, out_of_range)``.
    * ``n_predictions_made``: predictions emitted by the predictor over the grid.
    * ``n_predictions_revealed``: predictions for which the target-step observation became
      available by ``t_end``.
    * ``n_predictions_dangling``: predictions whose target-step observation was not revealed by
      ``t_end`` (either ``target_t > t_end`` or the step was never published by then).
    * ``n_scored``: revealed predictions whose loss is finite (not out_of_range, finite y_true /
      y_hat / K>0).
    * ``n_excluded``: revealed predictions excluded from the main loss by D-027 b.
    * ``mae`` / ``mse``: principal loss (D-027 b) pooled across scored rows.
    * ``mae_sensitivity`` / ``mse_sensitivity``: option a (keep out-of-range) for comparison.
    """

    __slots__ = (
        "losses",
        "mae",
        "mae_sensitivity",
        "mse",
        "mse_sensitivity",
        "n_excluded",
        "n_predictions_dangling",
        "n_predictions_made",
        "n_predictions_revealed",
        "n_scored",
    )

    def __init__(
        self,
        losses: pd.DataFrame,
        mae: float,
        mse: float,
        n_predictions_made: int,
        n_predictions_revealed: int,
        n_predictions_dangling: int,
        n_scored: int,
        mae_sensitivity: float = float("nan"),
        mse_sensitivity: float = float("nan"),
        n_excluded: int = 0,
    ):
        self.losses = losses
        self.mae = mae
        self.mse = mse
        self.n_predictions_made = n_predictions_made
        self.n_predictions_revealed = n_predictions_revealed
        self.n_predictions_dangling = n_predictions_dangling
        self.n_scored = n_scored
        self.mae_sensitivity = mae_sensitivity
        self.mse_sensitivity = mse_sensitivity
        self.n_excluded = n_excluded


def constant_free_predictor(value: float) -> Predictor:
    """Return a trivial predictor that always outputs ``value`` free slots (useful for tests)."""

    def _predict(published: Observation | None, t: datetime) -> float | None:
        return float(value)

    return _predict


def persistence_predictor() -> Predictor:
    """Return the persistence predictor: ``y_hat = published.free`` (or None if not available)."""

    def _predict(published: Observation | None, t: datetime) -> float | None:
        if published is None or published.free is None:
            return None
        return float(published.free)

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


def _bin_observations_by_step(
    obs_list: list[Observation], step: timedelta
) -> dict[datetime, Observation]:
    """Group observations by their step's ``floor(last_modified)``; last obs per bin wins.

    Observations arrive from ``CausalReader.observations`` ordered by ``fetched_utc``, so iterating
    in order and overwriting yields "last publication in force in that bin" at the query time.
    """
    out: dict[datetime, Observation] = {}
    for o in obs_list:
        bin_t = floor_to_step(o.last_modified, step)
        out[bin_t] = o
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
    """Replay a predictor over one section (Protocol A, D-022, D-025, M-4 semantics).

    At each grid instant ``t_pred`` the predictor sees only ``reader.latest(sec, t_pred)``: the last
    observation with ``fetched_utc <= t_pred`` and ``last_modified <= t_pred``. Its forecast targets
    ``t_pred + horizon``; the loss is emitted at ``t_reveal`` -- the ``fetched_utc`` of the
    observation that populates the grid step at ``target_t = t_pred + horizon`` -- not before.

    Predictions whose target step is not revealed by ``t_end`` are counted as dangling and do not
    appear in the losses DataFrame.
    """
    if horizon_min < 0:
        raise ValueError("horizon_min must be non-negative")
    horizon = timedelta(minutes=horizon_min)
    grid = _iter_steps(t_start, t_end, step)

    pending: dict[datetime, tuple[datetime, float]] = {}  # target_t -> (t_pred, y_hat)
    revealed_targets: set[datetime] = set()
    rows: list[dict[str, object]] = []
    n_predictions_made = 0

    for t in grid:
        published = reader.latest(series_id, t)
        y_hat = predictor(published, t)
        if y_hat is not None:
            target_t = floor_to_step(t + horizon, step)
            n_predictions_made += 1
            # A later prediction for the same target replaces the earlier one (deterministic).
            pending[target_t] = (t, float(y_hat))

        # Try to reveal every pending target whose step observation is now causally visible.
        # We query the full causal observation list once per tick; cheap for small replays and
        # the only safe option under strict causality (no cached DB state outside the reader).
        obs = reader.observations(series_id, t)
        bins = _bin_observations_by_step(obs, step)

        for target_t in sorted(pending):
            if target_t > t:
                break
            if target_t in revealed_targets:
                continue
            step_obs = bins.get(target_t)
            if step_obs is None:
                continue  # not revealed yet
            t_pred, y_hat_val = pending[target_t]
            y_true = float(step_obs.free) if step_obs.free is not None else float("nan")
            k = float(step_obs.total) if step_obs.total is not None else float("nan")
            oor_mask = out_of_range_mask(np.array([y_true]), np.array([k]))
            oor = bool(oor_mask[0])
            if oor:
                loss = float("nan")  # D-027 b: out-of-range excluded from main loss.
            else:
                loss_arr = per_step_absolute_error(
                    np.array([y_true]), np.array([y_hat_val]), np.array([k])
                )
                loss = float(loss_arr[0])
            rows.append(
                {
                    "t_pred": t_pred,
                    "t_reveal": step_obs.fetched_utc,
                    "target_t": target_t,
                    "y_hat": y_hat_val,
                    "y_true": y_true,
                    "k": k,
                    "loss": loss,
                    "out_of_range": oor,
                }
            )
            revealed_targets.add(target_t)

    # Build DataFrame.
    df = pd.DataFrame.from_records(
        rows,
        columns=[
            "t_pred",
            "t_reveal",
            "target_t",
            "y_hat",
            "y_true",
            "k",
            "loss",
            "out_of_range",
        ],
    )
    if not df.empty:
        df["t_pred"] = pd.to_datetime(df["t_pred"], utc=True)
        df["t_reveal"] = pd.to_datetime(df["t_reveal"], utc=True)
        df["target_t"] = pd.to_datetime(df["target_t"], utc=True)
        for col in ("y_hat", "y_true", "k", "loss"):
            df[col] = df[col].astype("float64")
        df["out_of_range"] = df["out_of_range"].astype(bool)
        df = df.sort_values("t_reveal").reset_index(drop=True)
    else:
        # Normalise empty dataframe dtypes for downstream consumers.
        df = df.astype(
            {
                "y_hat": "float64",
                "y_true": "float64",
                "k": "float64",
                "loss": "float64",
                "out_of_range": bool,
            }
        )

    # Dangling = predictions never revealed by t_end.
    n_predictions_revealed = len(df)
    n_predictions_dangling = n_predictions_made - n_predictions_revealed

    # Principal vs sensitivity losses across revealed rows.
    if df.empty:
        mae = mae_sens = mse = mse_sens = float("nan")
        n_scored = n_excluded = 0
    else:
        oor_arr = df["out_of_range"].to_numpy()
        yt_arr = df["y_true"].to_numpy()
        yh_arr = df["y_hat"].to_numpy()
        k_arr = df["k"].to_numpy()
        per_abs = per_step_absolute_error(yt_arr, yh_arr, k_arr)
        per_sq = np.where(k_arr > 0, ((yh_arr - yt_arr) / k_arr) ** 2, np.nan)
        principal_abs = per_abs.copy()
        principal_abs[oor_arr] = np.nan
        principal_sq = per_sq.copy()
        principal_sq[oor_arr] = np.nan
        mae = float(np.nanmean(principal_abs)) if np.any(~np.isnan(principal_abs)) else float(
            "nan"
        )
        mse = float(np.nanmean(principal_sq)) if np.any(~np.isnan(principal_sq)) else float(
            "nan"
        )
        mae_sens = float(np.nanmean(per_abs)) if np.any(~np.isnan(per_abs)) else float("nan")
        mse_sens = float(np.nanmean(per_sq)) if np.any(~np.isnan(per_sq)) else float("nan")
        n_scored = int(np.sum(~np.isnan(principal_abs)))
        n_excluded = int(np.sum(oor_arr))

    return ReplayResult(
        losses=df,
        mae=mae,
        mse=mse,
        n_predictions_made=n_predictions_made,
        n_predictions_revealed=n_predictions_revealed,
        n_predictions_dangling=n_predictions_dangling,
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
    """Write the per-prediction losses parquet, the summary ``_index.json`` and the D-023 manifest.

    ``_index.json`` carries ``y_true_source = "grid_step_at_t_plus_h"`` and
    ``revelation_policy = "fetched_utc_of_step"`` so consumers can check the M-4 contract.
    """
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
        "n_predictions_made": result.n_predictions_made,
        "n_predictions_revealed": result.n_predictions_revealed,
        "n_predictions_dangling": result.n_predictions_dangling,
        "n_scored": result.n_scored,
        "n_out_of_range_excluded": result.n_excluded,
        "mae_normalized": result.mae,
        "mse_normalized": result.mse,
        "mae_sensitivity_option_a": result.mae_sensitivity,
        "mse_sensitivity_option_a": result.mse_sensitivity,
        "y_true_source": "grid_step_at_t_plus_h",
        "revelation_policy": "fetched_utc_of_step",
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
            "y_true_source": "grid_step_at_t_plus_h",
            "revelation_policy": "fetched_utc_of_step",
        },
    )
    return run_dir


# For orchestrators that want to call a named predictor by string key.
_PREDICTOR_FACTORY: dict[str, Callable[..., Predictor]] = {
    "constant_free": lambda value=0.0: constant_free_predictor(float(value)),
    "persistence": lambda: persistence_predictor(),
}


def predictor_factory(name: str, **kwargs: object) -> Predictor:
    """Return a built-in predictor by name (used by the scripts; extend as new models land)."""
    if name not in _PREDICTOR_FACTORY:
        raise KeyError(f"unknown predictor {name!r}; known: {sorted(_PREDICTOR_FACTORY)}")
    return _PREDICTOR_FACTORY[name](**kwargs)
