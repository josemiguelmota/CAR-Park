"""Resample section observations onto the 5-minute grid (spec §2 "Notación, datos y pérdida").

Each series is resampled at Delta = 5 min: a step takes the last valid observation whose
``last_modified`` falls inside the step; a step with no observation stays empty and is never
imputed. Normalisation ``y = F / K`` uses the capacity K in force at that instant (K can change
over time). Values outside [0, K] are conserved and flagged, never clipped (rule 9; the Porvera
aggregate-vs-sensor gap of D-013 is a q5 concern handled elsewhere).

This module is pure (no database, no pandas) so the grid rules can be tested in isolation.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from carpark.data.reader import Observation

__all__ = ["GRID_STEP", "GridStep", "build_series_steps", "emission_view", "floor_to_step"]

GRID_STEP = timedelta(minutes=5)
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class GridStep:
    """One 5-minute step of a resampled series (spec §2).

    ``grid_utc`` is the step's start instant (a 5-minute multiple, UTC). For a filled step the
    observation fields carry the last valid observation in the step; ``y = F / K`` uses that
    step's K. ``is_empty`` marks a hole (no observation; all values ``None``, no imputation; named
    ``is_empty`` to avoid clashing with ``DataFrame.empty``, D-019). ``out_of_range`` marks a
    conserved value outside [0, K] or a non-positive K. ``inferred`` carries the D-005 mark.
    ``snapshot_id`` is the published snapshot behind the step (``None`` for a hole); q6 reconstructs
    the sensor state up to it (D-022). ``n_obs`` counts the observations that fell in the step. The
    ``n_items*`` fields carry the per-sensor counts of the chosen observation (``None`` where the
    section has no sensors, e.g. underground car parks); q5 and q6 read them (D-019).
    """

    grid_utc: datetime
    last_modified: datetime | None
    fetched_utc: datetime | None
    total: int | None  # capacity K in force at this step
    free: int | None  # free slots F as published
    y: float | None  # normalised availability F / K
    inferred: bool
    out_of_range: bool
    is_empty: bool
    n_obs: int
    snapshot_id: int | None = None  # published snapshot behind the step (q6, D-022)
    n_items: int | None = None  # sensors reporting for this section (q5, q6)
    n_items_free: int | None = None  # sensors reporting "free" (q5)
    n_items_other: int | None = None  # sensors in a non-free/non-occupied state (q6)


def floor_to_step(dt: datetime, step: timedelta = GRID_STEP) -> datetime:
    """Floor a timezone-aware instant to the start of its grid step, in UTC."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("dt must be timezone-aware (internal time is UTC)")
    delta = dt.astimezone(UTC) - _EPOCH
    return _EPOCH + (delta // step) * step


def emission_view(
    observations: list[Observation], offset: timedelta, *, step: timedelta = GRID_STEP
) -> list[Observation]:
    """Keep only the observations available at their step's emission instant (D-050 1, D-030).

    An observation belongs to step ``s = floor_to_step(last_modified)``; it can fill that step only
    if it was downloaded by the emission instant, ``fetched_utc <= s + offset`` (D-022). A datum
    that arrives later leaves the step empty (q1 on that step), however late it arrives, so
    :func:`build_series_steps` on the result is the grid the system had at each emission. Order is
    preserved. Instant-based detectors (q3 at ``t``) keep using the full causal observations, whose
    availability rule ``fetched_utc <= t`` is already the view at ``t``.
    """
    if offset < timedelta(0):
        raise ValueError(f"emission offset must be non-negative, got {offset}")
    return [
        o for o in observations if o.fetched_utc <= floor_to_step(o.last_modified, step) + offset
    ]


def _step_from_observation(grid_utc: datetime, obs: Observation, n_obs: int) -> GridStep:
    """Build a filled grid step, conserving and flagging out-of-range values (rule 9)."""
    k = obs.total
    f = obs.free
    out_of_range = k is None or f is None or k <= 0 or f < 0 or f > k
    # y is conserved (may exceed 1) when K > 0; undefined when K is missing or non-positive.
    y = (f / k) if (k is not None and f is not None and k > 0) else None
    return GridStep(
        grid_utc=grid_utc,
        last_modified=obs.last_modified,
        fetched_utc=obs.fetched_utc,
        total=k,
        free=f,
        y=y,
        inferred=obs.inferred,
        out_of_range=out_of_range,
        is_empty=False,
        n_obs=n_obs,
        snapshot_id=obs.snapshot_id,
        n_items=obs.n_items,
        n_items_free=obs.n_items_free,
        n_items_other=obs.n_items_other,
    )


def _empty_step(grid_utc: datetime) -> GridStep:
    """Build an empty grid step (a hole; no imputation, spec §2)."""
    return GridStep(
        grid_utc=grid_utc,
        last_modified=None,
        fetched_utc=None,
        total=None,
        free=None,
        y=None,
        inferred=False,
        out_of_range=False,
        is_empty=True,
        n_obs=0,
    )


def build_series_steps(
    observations: list[Observation],
    *,
    step: timedelta = GRID_STEP,
    until: datetime | None = None,
    last_step: datetime | None = None,
) -> list[GridStep]:
    """Resample causal observations onto a continuous 5-minute grid (spec §2).

    ``observations`` must already be causally filtered (``last_modified <= t`` and ``fetched_utc <=
    t``, D-022); use :meth:`carpark.data.CausalReader.observations`. The grid spans from the first
    observed step to ``floor_to_step(until)`` inclusive when ``until`` is given, otherwise to the
    last observed step. ``last_step`` (exclusive with ``until``) makes the grid end exactly at that
    step: later observations are left out and the span up to it is filled with holes; the protocol
    cut uses it so that only steps already due at the cut are materialised (D-032 8,
    :func:`carpark.data.cut.last_step_for_cut`). Extending to ``until`` (the query instant t) is
    what turns the span between
    the last observation and t into real holes (``empty=True``) rather than the end of the series,
    so q1 can measure absence in the last hour up to t (not "end of data"). A step is keyed by the
    observation instant ``floor_to_step(last_modified)``; within a step the observation that was
    published last (greatest ``fetched_utc``) wins, so an A->B->A revert within one step reads A
    (D-022); missing steps are holes.
    """
    if until is not None and last_step is not None:
        raise ValueError("pass either until or last_step, not both")
    end_step = floor_to_step(last_step, step) if last_step is not None else None
    bins: dict[datetime, list[Observation]] = defaultdict(list)
    for obs in observations:
        key = floor_to_step(obs.last_modified, step)
        if end_step is not None and key > end_step:
            continue  # not yet due at the cut (D-032 8)
        bins[key].append(obs)
    if not bins:
        return []

    start = min(bins)
    end = max(bins)
    if until is not None:
        end = max(end, floor_to_step(until, step))
    if end_step is not None:
        end = end_step
    steps: list[GridStep] = []
    grid_utc = start
    while grid_utc <= end:
        members = bins.get(grid_utc)
        if members:
            # Last published wins (D-022): greatest fetched_utc; last_modified breaks ties.
            chosen = max(members, key=lambda o: (o.fetched_utc, o.last_modified))
            steps.append(_step_from_observation(grid_utc, chosen, len(members)))
        else:
            steps.append(_empty_step(grid_utc))
        grid_utc = grid_utc + step
    return steps
