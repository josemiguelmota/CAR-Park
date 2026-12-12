"""m-2: every protocol function that computes jumps, scores or losses skips out_of_range steps.

D-027 b excludes steps with ``F < 0`` or ``F > K`` from the main analysis. ``maximo_q4`` already
did so (M-2); these tests pin the same rule for the sibling functions found by the m-2 sweep:

* ``niveles_benchmark._q4_series`` (q4 benchmark levels, robust jump score);
* ``n_min.mean_losses_of_persistence`` (persistence losses behind the n_min check);
* ``horario_actividad._hourly_mean_profile`` (|dF|/K jumps behind the q2 activity window).

Each test injects a single artefactual ``F < 0`` step into an otherwise clean series and checks
the result is identical to the clean series with that step turned into a hole: the artefact
contributes nothing, in either role (as the current step or as the previous/source step).
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from carpark.data.grid import GridStep
from carpark.protocol import horario_actividad, n_min, niveles_benchmark

_BASE = datetime(2026, 12, 8, 9, 0, tzinfo=UTC)  # 10:00 Madrid: inside every activity window
_K = 100


def _step(i: int, free: int) -> GridStep:
    t = _BASE + timedelta(minutes=5 * i)
    return GridStep(
        grid_utc=t,
        last_modified=t,
        fetched_utc=t,
        total=_K,
        free=free,
        y=free / _K,
        inferred=False,
        out_of_range=free < 0 or free > _K,
        is_empty=False,
        n_obs=1,
    )


def _hole(step: GridStep) -> GridStep:
    return replace(
        step, last_modified=None, fetched_utc=None, total=None, free=None, y=None,
        out_of_range=False, is_empty=True, n_obs=0,
    )


def _series(frees: list[int]) -> list[GridStep]:
    return [_step(i, f) for i, f in enumerate(frees)]


# A varied clean series (non-zero MAD of jumps), long enough for h=2 losses.
_CLEAN = [50, 52, 49, 55, 51, 47, 53, 50, 56, 48, 52, 54, 49, 51, 50, 53]
_BAD_IDX = 7


def _with_artefact() -> list[GridStep]:
    steps = _series(_CLEAN)
    steps[_BAD_IDX] = _step(_BAD_IDX, -30)  # F<0 artefact (D-027)
    assert steps[_BAD_IDX].out_of_range
    return steps


def _artefact_as_hole() -> list[GridStep]:
    steps = _series(_CLEAN)
    steps[_BAD_IDX] = _hole(steps[_BAD_IDX])
    return steps


def test_q4_series_ignores_out_of_range_step() -> None:
    got = niveles_benchmark._q4_series(_with_artefact())
    expected = niveles_benchmark._q4_series(_artefact_as_hole())
    assert expected  # sanity: the clean reference produces scores
    assert got == expected


def test_mean_losses_of_persistence_ignores_out_of_range_step() -> None:
    for h in (1, 2):
        got = n_min.mean_losses_of_persistence(_with_artefact(), horizon_steps=h)
        expected = n_min.mean_losses_of_persistence(_artefact_as_hole(), horizon_steps=h)
        assert expected
        assert got == expected
        # The artefact is far from the clean values: had it leaked, a loss >= 0.7 would appear.
        assert all(loss < 0.2 for loss in got)


def test_n_min_compute_group_ignores_out_of_range_step() -> None:
    got = n_min.compute_group({"g": _with_artefact()}, grid=(1, 2), horizon_steps=1)
    expected = n_min.compute_group({"g": _artefact_as_hole()}, grid=(1, 2), horizon_steps=1)
    a = got["components"]["mean_horizon_loss_vs_n"]
    b = expected["components"]["mean_horizon_loss_vs_n"]
    assert len(a) == len(b)
    assert all(math.isclose(x, y) for x, y in zip(a, b, strict=True))


def test_hourly_mean_profile_ignores_out_of_range_step() -> None:
    got = horario_actividad._hourly_mean_profile(_with_artefact())
    expected = horario_actividad._hourly_mean_profile(_artefact_as_hole())
    assert expected
    assert got == expected


def test_out_of_range_above_capacity_is_also_ignored() -> None:
    """F > K is the other side of D-027's range; same treatment as F < 0."""
    steps = _series(_CLEAN)
    steps[_BAD_IDX] = _step(_BAD_IDX, _K + 40)
    assert steps[_BAD_IDX].out_of_range
    ref = _artefact_as_hole()
    assert niveles_benchmark._q4_series(steps) == niveles_benchmark._q4_series(ref)
    assert n_min.mean_losses_of_persistence(steps, horizon_steps=1) == (
        n_min.mean_losses_of_persistence(ref, horizon_steps=1)
    )
    assert horario_actividad._hourly_mean_profile(steps) == (
        horario_actividad._hourly_mean_profile(ref)
    )
