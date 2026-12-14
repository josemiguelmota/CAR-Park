"""The 13 q2 activity-window alternatives explored before choosing quiet_8h (D-036 2; m-4 of the
D-036 review): makes the declared ``ALTERNATIVES_EXPLORED`` of ``horario_actividad`` verifiable.

For every main-analysis series of the cut development period it prints, per alternative, the
window (``open-close``, local Madrid hours; ``none`` when no hour qualifies) and, per car-park
type, the q2 episode statistics under the episode rule IN FORCE WHEN THE ALTERNATIVES WERE
EXPLORED (13 Dec): episode = an active unchanged run longer than the p99 of the type's active runs;
>= 20 episodes give empirical levels (p25/p50/p75/p95, capped at 6 h, strictly increasing), else
the then design levels 1/2/4/6 h; PMR always design. That rule was replaced by D-036 3 (q2 levels
of the proposal; an episode is only a verified source failure) and is reproduced here only to
document the exploration. The alternatives:

* ``base_abs_0.002``: hours whose mean |dF|/K > 0.002 (the former method), first to last;
* ``i_rel_r``: hours above r x the peak hour, first to last (r = 0.10, 0.20, 0.30);
* ``ii_abs_x``: hours above an absolute x (0.005, 0.010), first to last;
* ``iii_range_0.20``: above min + 0.20 (max - min);
* ``iii_type_rel_0.20``: one pooled profile per car-park type, above 0.20 of its peak;
* ``iii_*_circular``: the smallest circular arc covering the qualifying hours;
* ``iii_quiet_Nh``: complement of the N circular hours with the lowest mean (N = 6, 8).

Reads the database only through the protocol loader (CausalReader, embargo enforced). Usage::

    uv run python experiments/protocol/q2_window_alternatives.py --until 2026-12-12T07:45:01Z
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable, Mapping
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from carpark.data.calendar import load_calendar
from carpark.data.grid import GridStep
from carpark.data.periods import load_periods
from carpark.protocol import validez_series
from carpark.protocol._loader import classify_series, load_series_bundle
from carpark.protocol.horario_actividad import ALTERNATIVES_EXPLORED, _hourly_mean_profile
from carpark.protocol.niveles_benchmark import _percentile, modal_capacity, percentile_levels
from carpark.quality.detectors import holiday_days, q2_frozen_runs

_MADRID = ZoneInfo("Europe/Madrid")
_TYPES = ("underground", "street", "pmr")
Window = tuple[int, int] | None

# Episode rule of 13 Dec (replaced by D-036 3); kept only to document the exploration.
_FORMER_THRESHOLD = 0.002
_EPISODE_PERCENTILE = 0.99
_MIN_EPISODES = 20
_CAP_HOURS = 6.0
_FORMER_DESIGN_HOURS = {"mild": 1.0, "median": 2.0, "high": 4.0, "extreme": 6.0}


def _linear(active: list[int]) -> Window:
    return (min(active), max(active) + 1) if active else None


def _circular(active: list[int]) -> Window:
    """Smallest arc (possibly wrapping midnight) covering the active hours."""
    if not active:
        return None
    a = sorted(active)
    if len(a) == 24:
        return (0, 24)
    _, i = max(((a[(i + 1) % len(a)] - a[i]) % 24, i) for i in range(len(a)))
    open_h, close_h = a[(i + 1) % len(a)], (a[i] + 1) % 24
    return (open_h, close_h if close_h != 0 else 24)


def _alternatives(
    profiles: Mapping[str, dict[int, float]], types: Mapping[str, str], main: list[str]
) -> dict[str, Callable[[str], Window]]:
    def absolute(th: float, circ: bool = False) -> Callable[[str], Window]:
        def f(g: str) -> Window:
            act = [h for h, v in profiles[g].items() if v > th]
            return _circular(act) if circ else _linear(act)
        return f

    def relative(r: float, circ: bool = False) -> Callable[[str], Window]:
        def f(g: str) -> Window:
            p = profiles[g]
            if not p:
                return None
            act = [h for h, v in p.items() if v > r * max(p.values())]
            return _circular(act) if circ else _linear(act)
        return f

    def value_range(r: float) -> Callable[[str], Window]:
        def f(g: str) -> Window:
            p = profiles[g]
            lo, hi = min(p.values()), max(p.values())
            return _linear([h for h, v in p.items() if v > lo + r * (hi - lo)])
        return f

    def type_relative(r: float) -> Callable[[str], Window]:
        pooled: dict[str, Window] = {}
        for t in _TYPES:
            gs = [g for g in main if types[g] == t]
            if not gs:
                pooled[t] = None
                continue
            prof = {h: sum(profiles[g].get(h, 0.0) for g in gs) / len(gs) for h in range(24)}
            peak = max(prof.values())
            pooled[t] = _linear([h for h, v in prof.items() if v > r * peak])
        return lambda g: pooled[types[g]]

    def quiet(n: int) -> Callable[[str], Window]:
        def f(g: str) -> Window:
            p = profiles[g]
            best = min(
                range(24), key=lambda s: (sum(p.get((s + k) % 24, 0.0) for k in range(n)), s)
            )
            return ((best + n) % 24, best if best != 0 else 24)
        return f

    return {
        "abs_0.002_linear": absolute(_FORMER_THRESHOLD),
        "rel_0.10_of_peak_linear": relative(0.10),
        "rel_0.20_of_peak_linear": relative(0.20),
        "rel_0.30_of_peak_linear": relative(0.30),
        "abs_0.005_linear": absolute(0.005),
        "abs_0.010_linear": absolute(0.010),
        "range_0.20_linear": value_range(0.20),
        "type_pooled_rel_0.20_linear": type_relative(0.20),
        "rel_0.20_of_peak_circular": relative(0.20, circ=True),
        "rel_0.30_of_peak_circular": relative(0.30, circ=True),
        "abs_0.005_circular": absolute(0.005, circ=True),
        "quiet_6h": quiet(6),
        "quiet_8h": quiet(8),
    }


def _runs_with_hours(
    steps: list[GridStep], win: tuple[int, int], holidays: frozenset[Any]
) -> list[list[int]]:
    """q2 runs (same rule as the detector) with the local hour of each active step."""
    o, c = win
    is_active = (lambda h: o <= h < c) if o < c else (lambda h: h >= o or h < c)
    out: list[list[int]] = []
    cur: list[int] | None = None
    prev: GridStep | None = None
    for step in steps:
        if step.is_empty or step.free is None:
            if cur is not None:
                out.append(cur)
            cur, prev = None, step
            continue
        cont = prev is not None and not prev.is_empty and prev.free == step.free
        if not cont and cur is not None:
            out.append(cur)
            cur = None
        if cur is None:
            cur = []
        loc = step.grid_utc.astimezone(_MADRID)
        if loc.date() not in holidays and is_active(loc.hour):
            cur.append(loc.hour)
        prev = step
    if cur is not None:
        out.append(cur)
    return out


def _former_episode_stats(kind: str, runs: Mapping[str, list[list[int]]]) -> dict[str, Any]:
    """Episode statistics under the 13-Dec rule (see the module docstring)."""
    if kind == "pmr":
        return {"source": "design (pmr)", "threshold_h": None, "n_episodes": None,
                "n_nocturnal": None, "n_above_6h": None, "levels": _FORMER_DESIGN_HOURS}
    active = sorted(len(r) * 5.0 for rr in runs.values() for r in rr if r)
    thr = _percentile(active, _EPISODE_PERCENTILE) if active else None
    eps = [r for rr in runs.values() for r in rr if thr is not None and len(r) * 5.0 > thr]
    hours = [len(r) * 5.0 / 60.0 for r in eps]
    capped = [min(h, _CAP_HOURS) for h in hours]
    levels: Mapping[str, float | None] = _FORMER_DESIGN_HOURS
    source = "design (fewer than 20)"
    if len(capped) >= _MIN_EPISODES:
        emp = percentile_levels(capped)
        vals = list(emp.values())
        if all(a is not None and b is not None and a < b for a, b in pairwise(vals)):
            levels, source = emp, "empirical"
        else:
            source = "design (not strictly increasing)"
    return {
        "source": source, "threshold_h": None if thr is None else thr / 60.0,
        "n_episodes": len(eps),
        "n_nocturnal": sum(1 for r in eps if sum(1 for h in r if 0 <= h < 7) > len(r) / 2),
        "n_above_6h": sum(1 for h in hours if h > _CAP_HOURS), "levels": levels,
    }


def _fmt(w: Window) -> str:
    return "none" if w is None else f"{w[0]}-{w[1]}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    db_default = Path(os.environ.get("CARPARK_DATA", "../data")) / "jerez_parking.sqlite"
    ap.add_argument("--db", type=Path, default=db_default)
    ap.add_argument("--until", required=True, help="UTC ISO 8601 cut (within development)")
    args = ap.parse_args(argv)
    until = datetime.fromisoformat(args.until.replace("Z", "+00:00"))
    bundle = load_series_bundle(
        args.db, requested=until, requested_source="cli", ceiling=load_periods().development_end
    )
    main_guids = sorted(validez_series.main_analysis_guids_from_bundle(bundle.steps_by_guid))
    holidays, _ = holiday_days(load_calendar())
    meta = bundle.metadata_by_guid
    types = {g: classify_series(meta.get(g)) for g in bundle.steps_by_guid}
    names = {g: (meta[g].name if g in meta else g) for g in bundle.steps_by_guid}
    profiles = {g: _hourly_mean_profile(bundle.steps_by_guid[g]) for g in main_guids}
    kmod = {g: modal_capacity(bundle.steps_by_guid[g]) for g in main_guids}
    alts = _alternatives(profiles, types, main_guids)
    assert tuple(alts) == ALTERNATIVES_EXPLORED, "the declared list and this script diverge"

    windows = {a: {g: f(g) for g in main_guids} for a, f in alts.items()}
    order = sorted(main_guids, key=lambda g: (types[g], names[g], g))
    print(f"cut: {bundle.until.isoformat()} ({len(main_guids)} main-analysis series)\n")
    print("| type | series | K | " + " | ".join(alts) + " |")
    print("|" + "---|" * (3 + len(alts)))
    for g in order:
        cells = " | ".join(_fmt(windows[a][g]) for a in alts)
        print(f"| {types[g]} | {names[g]} ({g[:8]}) | {kmod[g]} | {cells} |")
    print("| | **0-24 window** | | " + " | ".join(
        str(sum(1 for w in windows[a].values() if w == (0, 24))) for a in alts) + " |")
    print("| | **no window** | | " + " | ".join(
        str(sum(1 for w in windows[a].values() if w is None)) for a in alts) + " |")
    print("\n| alternative | type | source | threshold h | episodes | nocturnal | >6h | levels h |")
    print("|---|---|---|---|---|---|---|---|")
    for a in alts:
        for t in ("underground", "street"):
            gs = [g for g in main_guids if types[g] == t and windows[a][g] is not None]
            runs = {}
            for g in gs:
                w = windows[a][g]
                assert w is not None
                runs[g] = _runs_with_hours(bundle.steps_by_guid[g], w, holidays)
                if w[0] < w[1]:  # fidelity with the real detector where it does not wrap
                    ref = q2_frozen_runs(bundle.steps_by_guid[g], activity_hours=w,
                                         holidays=holidays)
                    assert [len(r) * 5.0 for r in runs[g]] == ref, g
            e = _former_episode_stats(t, runs)
            thr = "-" if e["threshold_h"] is None else round(e["threshold_h"], 3)
            lv = "/".join(str(round(v, 2)) for v in e["levels"].values())
            print(f"| {a} | {t} | {e['source']} | {thr} | {e['n_episodes']} | "
                  f"{e['n_nocturnal']} | {e['n_above_6h']} | {lv} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
