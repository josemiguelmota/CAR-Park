"""Origins of the degradation benchmark (spec §5 step 1; D-037 3).

One origin per hour, i.e. 1 out of :data:`STEPS_PER_ORIGIN` = 12 grid steps, at a random offset
of ``k_d`` steps (0..11) after the start of each UTC hour. The offset is drawn once per LOCAL
Madrid day ``d`` (one offset per local day: the day is a cluster, D-037 review m-4) from
``sha256(f"{seed}:{d.isoformat()}")`` with the registered seed :data:`BENCHMARK_ORIGIN_SEED`,
so every hour of a day shares its offset and the days are independent. Madrid offsets are whole
hours, so a UTC hour is a local hour (a DST day has 23 or 25 origins).

The rule is a pure function of the range and the seed: it reads no data (it cannot depend on
data after any origin), the origins of a range are the prefix of those of any longer range, and it
refuses any range that touches the embargoed final week (spec §5: "ninguno de la semana del 16 al
22 de febrero").
"""

from __future__ import annotations

import hashlib
from datetime import UTC, date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from carpark.data.grid import GRID_STEP

__all__ = [
    "BENCHMARK_ORIGIN_SEED",
    "STEPS_PER_ORIGIN",
    "benchmark_origins",
    "day_offset_steps",
    "origins_rule",
]

BENCHMARK_ORIGIN_SEED = 20261219  # D-037 3: registered seed of the per-day offset draw
STEPS_PER_ORIGIN = 12  # one origin per hour of 5-min steps

_MADRID = ZoneInfo("Europe/Madrid")
_HOUR = timedelta(hours=1)
# Same half-open window as carpark.data.reader (spec: final week, Europe/Madrid).
_EMBARGO_START = datetime(2027, 2, 16, 0, 0, tzinfo=_MADRID)
_EMBARGO_END = datetime(2027, 2, 23, 0, 0, tzinfo=_MADRID)


def day_offset_steps(day: date, *, seed: int = BENCHMARK_ORIGIN_SEED) -> int:
    """Offset (0..11 grid steps) of every origin of local day ``day`` (deterministic)."""
    digest = hashlib.sha256(f"{seed}:{day.isoformat()}".encode()).hexdigest()
    return int(digest, 16) % STEPS_PER_ORIGIN


def benchmark_origins(
    start_utc: datetime, end_utc: datetime, *, seed: int = BENCHMARK_ORIGIN_SEED
) -> list[datetime]:
    """Origins in ``[start_utc, end_utc)``: per UTC hour, hour start + ``k_d`` x 5 min (UTC)."""
    if start_utc.tzinfo is None or end_utc.tzinfo is None:
        raise ValueError("start_utc and end_utc must be timezone-aware")
    start, end = start_utc.astimezone(UTC), end_utc.astimezone(UTC)
    if start < _EMBARGO_END and end > _EMBARGO_START:
        raise ValueError(
            "the benchmark range touches the embargoed final week "
            "[2027-02-16, 2027-02-23) Europe/Madrid: no origin may fall in it (spec §5)"
        )
    out: list[datetime] = []
    hour = start.replace(minute=0, second=0, microsecond=0)
    while hour < end:
        k = day_offset_steps(hour.astimezone(_MADRID).date(), seed=seed)
        t = hour + k * GRID_STEP
        if start <= t < end:
            out.append(t)
        hour += _HOUR
    return out


def origins_rule() -> dict[str, Any]:
    """Declaration of the origin rule for the protocol output (D-037 3)."""
    return {
        "rule": (
            "one origin per hour (1 out of 12 grid steps) at hour start + k_d x 5 min, the offset "
            "k_d in 0..11 drawn once per local Madrid day (one offset per local day: each day is a "
            "cluster of origins, not a stratum) as "
            "int(sha256(f'{seed}:{day}')) mod 12; the same origins for every series, horizon, "
            "model, single fault and pair of faults; none in the embargoed final week"
        ),
        "seed": BENCHMARK_ORIGIN_SEED,
        "seed_note": (
            "chosen by the implementer on 14 Dec 2026 and committed then, fixed before seeing any "
            "result of the benchmark or the replay (D-038 6)"
        ),
        "steps_per_origin": STEPS_PER_ORIGIN,
        "periods": (
            "development days (6-18 Dec) for the protocol; the profiles v are estimated once with "
            "the origins of [2026-12-06, 2027-01-08) Europe/Madrid and frozen (D-038 1; spec §5 "
            "step 1); the 72 days of the ordinary period are only a cost bound (D-038 5)"
        ),
        "ref": "D-037 3; D-038 1, 6; spec §5 step 1",
    }
