#!/usr/bin/env python3
"""Read-only audit of the captured Jerez parking database.

Every database read goes through ``carpark.data.reader.CausalReader`` (D-015): the script never
opens SQLite itself, so causality (Last-Modified <= t) and the final-week embargo (rule 3) are
enforced by the single access point.  ``final_eval`` is never passed.  The cut-off ``t`` comes
from ``experiments/periods.yaml`` (``development_end``, D-016) unless ``--until`` overrides it.
Only the sha256 of the file is computed here, from its raw bytes.

Produces:
  * descriptivos.json  : figures for the data section of the paper (public-safe)
  * full stats JSON    : every figure used by the internal audit report

Usage (inside the project environment, e.g. ``uv run python``):
    python scripts/audit_dataset.py --db $CARPARK_DATA/jerez_parking.sqlite \
        --out results/dataset/descriptivos.json --full /path/to/full_stats.json \
        [--manifest $CARPARK_DATA/MANIFEST] [--until 2026-12-15T00:00:00Z]

Python >= 3.11, numpy only (besides the carpark package).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from carpark.data.periods import resolve_until
from carpark.data.reader import CausalReader
from carpark.eval.manifest import write_manifest

STEP = timedelta(minutes=5)


def fmt(d: datetime) -> str:
    return d.strftime("%Y-%m-%dT%H:%M:%SZ")


def pct(a: float, b: float) -> float | None:
    return round(100.0 * a / b, 3) if b else None


def quant(x, q):
    return float(np.percentile(np.asarray(x, dtype=float), q)) if len(x) else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--full", required=True)
    ap.add_argument("--until", default=None, help="UTC cut-off, ISO Z (default: periods.yaml development_end)")
    ap.add_argument("--manifest", default=None)
    a = ap.parse_args()

    t_cut, t_source = resolve_until(a.until)  # D-016: never "now", never hardcoded
    rdr = CausalReader(a.db)  # read-only, causal, embargo-gated; final_eval is never passed
    try:
        return run(a, rdr, t_cut, t_source)
    finally:
        rdr.close()


def run(a, rdr, t_cut: datetime, t_source: str) -> int:
    F: dict = {"cutoff_utc": fmt(t_cut), "cutoff_source": t_source}  # full stats

    # ---- 1. integrity ------------------------------------------------------
    F["integrity_check"] = rdr.integrity_check()
    h = hashlib.sha256(Path(a.db).read_bytes()).hexdigest()
    F["sha256_db"] = h
    if a.manifest:
        last = Path(a.manifest).read_text().strip().splitlines()[-1]
        F["manifest_last_line"] = last
        F["sha256_matches_manifest"] = f"sha256={h}" in last

    # ---- 2. capture coverage (fetch_log) ----------------------------------
    fl = [dataclasses.asdict(r) for r in rdr.fetch_log(t_cut)]
    ft = [r["fetched_utc"] for r in fl]
    F["fetch"] = {
        "attempts": len(fl),
        "ok": sum(r["ok"] for r in fl),
        "first": fmt(ft[0]),
        "last": fmt(ft[-1]),
        "http_status": dict(Counter(r["http_status"] for r in fl)),
        "listing_status": dict(Counter(r["listing_status"] for r in fl)),
    }
    lat = [r["latency_ms"] for r in fl if r["latency_ms"] is not None]
    F["fetch"]["latency_ms"] = {"median": quant(lat, 50), "p95": quant(lat, 95), "max": max(lat)}
    gaps = np.array([(b - a_).total_seconds() for a_, b in zip(ft, ft[1:])])
    F["fetch"]["interval_s"] = {
        "median": float(np.median(gaps)), "min": float(gaps.min()), "max": float(gaps.max()),
        "gt_90s": int((gaps > 90).sum()), "gt_10min": int((gaps > 600).sum()), "lt_50s": int((gaps < 50).sum()),
    }
    F["fetch"]["gaps_gt_10min"] = [
        [fmt(x), fmt(y)] for x, y in zip(ft, ft[1:]) if (y - x).total_seconds() > 600
    ]
    span_min = (ft[-1] - ft[0]).total_seconds() / 60
    F["fetch"]["span_hours"] = round(span_min / 60, 3)
    F["fetch"]["expected_minutely_attempts"] = int(span_min) + 1
    per_day: dict = defaultdict(lambda: [0, 0])
    for r in fl:
        d = r["fetched_utc"].strftime("%Y-%m-%d")
        per_day[d][0] += 1
        per_day[d][1] += r["ok"]
    F["fetch"]["per_day_utc"] = {d: {"attempts": v[0], "ok": v[1]} for d, v in sorted(per_day.items())}
    F["fetch"]["bytes"] = {"min": min(r["bytes"] for r in fl), "max": max(r["bytes"] for r in fl)}

    # ---- 3. publications / cadence ----------------------------------------
    # reader orders by (last_modified, fetched); the analysis below walks capture order
    pubs = sorted((dataclasses.asdict(r) for r in rdr.publication_records(t_cut)),
                  key=lambda p: p["fetched_utc"])
    snaps = {r.snapshot_id: {"last_modified": r.last_modified} for r in rdr.snapshot_records(t_cut)}
    for p in pubs:
        p["lm_dt"] = p["last_modified"]
    uniq_lm = sorted({p["lm_dt"] for p in pubs})
    dl = np.array([(y - x).total_seconds() / 60 for x, y in zip(uniq_lm, uniq_lm[1:])])
    F["cadence"] = {
        "n_distinct_last_modified": len(uniq_lm),
        "diff_min_counts": {str(k): int(v) for k, v in sorted(Counter(np.round(dl).astype(int)).items())},
        "pct_5min": pct(int(np.isclose(dl, 5, atol=0.5).sum()), len(dl)),
        "pct_10min": pct(int(np.isclose(dl, 10, atol=0.5).sum()), len(dl)),
        "pct_other": pct(int((~np.isclose(dl, 5, atol=0.5) & ~np.isclose(dl, 10, atol=0.5)).sum()), len(dl)),
        "non_monotonic_last_modified": int((dl <= 0).sum()),
        "seconds_past_5min_counts": dict(Counter(int(x.second) + 60 * (x.minute % 5) for x in uniq_lm)),
    }
    # delay capture - publication: first fetch seeing each Last-Modified
    first_seen: dict = {}
    for p in pubs:
        first_seen.setdefault(p["lm_dt"], p["fetched_utc"])
    dly = np.array([(first_seen[k] - k).total_seconds() for k in uniq_lm])
    F["cadence"]["capture_delay_s"] = {
        "median": float(np.median(dly)), "p95": quant(dly, 95), "max": float(dly.max()), "min": float(dly.min()),
        "note": "first-seen delay is quantised by the ~60 s polling interval",
    }
    # distinct 5-min grid steps (step = floor(last_modified to 5 min))
    def step_of(d: datetime) -> datetime:
        return d.replace(minute=d.minute - d.minute % 5, second=0, microsecond=0)
    grid0, grid1 = step_of(uniq_lm[0]), step_of(uniq_lm[-1])
    n_steps = int((grid1 - grid0) / STEP) + 1
    step_obs: dict = defaultdict(list)
    for k in uniq_lm:
        step_obs[step_of(k)].append(k)
    n_filled = len(step_obs)
    F["grid"] = {
        "first_step": fmt(grid0), "last_step": fmt(grid1), "n_steps": n_steps, "n_filled": n_filled,
        "n_empty": n_steps - n_filled, "pct_empty": pct(n_steps - n_filled, n_steps),
        "steps_with_2_lm": sum(1 for v in step_obs.values() if len(v) > 1),
        "empty_steps": [fmt(grid0 + i * STEP) for i in range(n_steps) if (grid0 + i * STEP) not in step_obs],
    }

    # ---- 4. repeated / inferred publications -------------------------------
    n = len(pubs)
    prev_snap = None
    revert = []
    for p in pubs:
        if p["is_new"] == 0 and prev_snap is not None and p["snapshot_id"] != prev_snap:
            revert.append(fmt(p["fetched_utc"]))
        prev_snap = p["snapshot_id"]
    inf = [p for p in pubs if p["inferred"]]
    noninf_repeat = [p for p in pubs if not p["inferred"] and not p["is_new"]]
    patch_first = min(p["fetched_utc"] for p in noninf_repeat) if noninf_repeat else None
    patch_last_inf = max(p["fetched_utc"] for p in inf) if inf else None
    # lm advanced without new content (own snapshot lm differs from header lm): the only rows where
    # an A->B->A could have been mislabelled by the inference "equal to last".
    at_risk = []
    for p in pubs:
        sn = snaps[p["snapshot_id"]]
        if sn["last_modified"] != p["lm_dt"]:
            at_risk.append(p)
    # Each at-risk lm counted once
    risk_lm = sorted({p["lm_dt"] for p in at_risk})
    risk_detail = []
    meta = rdr.section_metadata(t_cut)
    obs_all: dict = defaultdict(dict)  # section guid -> {snapshot_id: SectionObsRecord}
    for o in rdr.section_obs(t_cut):
        obs_all[o.section_guid][o.snapshot_id] = o
    by_snap_all: dict = defaultdict(dict)  # snapshot_id -> {section guid: SectionObsRecord}
    for g, d_ in obs_all.items():
        for sid_, o in d_.items():
            by_snap_all[sid_][g] = o
    for k in risk_lm:
        rows = [p for p in at_risk if p["lm_dt"] == k]
        sid = rows[0]["snapshot_id"]
        # previous distinct snapshot (candidate "A" in A->B->A)
        prev_ids = [i for i in snaps if i < sid]
        pid = max(prev_ids) if prev_ids else None
        diffs = 0
        if pid:
            a_ = {g: o.free for g, o in by_snap_all[pid].items()}
            b_ = {g: o.free for g, o in by_snap_all[sid].items()}
            diffs = sum(1 for g in b_ if a_.get(g) != b_[g])
        risk_detail.append({
            "last_modified": fmt(k), "assigned_snapshot": sid, "snapshot_own_last_modified": fmt(snaps[sid]["last_modified"]),
            "n_fetches": len(rows), "inferred_all": all(r["inferred"] for r in rows),
            "sections_differing_vs_previous_snapshot": diffs,
        })
    inf_by_hour = Counter(p["fetched_utc"].strftime("%Y-%m-%dT%H") for p in inf)
    F["publications"] = {
        "n_rows": n, "n_is_new": sum(p["is_new"] for p in pubs), "n_inferred": len(inf),
        "pct_inferred_of_rows": pct(len(inf), n),
        "n_noninferred_repeat": len(noninf_repeat),
        "n_snapshots_referenced": len({p["snapshot_id"] for p in pubs}),
        "first_noninferred_repeat_fetch": patch_first and fmt(patch_first),
        "last_inferred_fetch": patch_last_inf and fmt(patch_last_inf),
        "rows_before_patch": sum(1 for p in pubs if patch_first and p["fetched_utc"] < patch_first),
        "rows_after_patch": sum(1 for p in pubs if patch_first and p["fetched_utc"] >= patch_first),
        "inferred_per_hour_utc": dict(sorted(inf_by_hour.items())),
        "inferred_same_last_modified_as_snapshot": sum(
            1 for p in inf if snaps[p["snapshot_id"]]["last_modified"] == p["lm_dt"]),
        "inferred_with_advanced_last_modified": sum(1 for p in inf if snaps[p["snapshot_id"]]["last_modified"] != p["lm_dt"]),
        "is_new0_pointing_to_other_snapshot_than_previous": len(revert),
        "snapshot_id_decreases": sum(1 for x, y in zip(pubs, pubs[1:]) if y["snapshot_id"] < x["snapshot_id"]),
        "at_risk_last_modified_steps": risk_detail,
        "n_distinct_lm_in_inferred_period": len({p["lm_dt"] for p in pubs if patch_first and p["fetched_utc"] < patch_first}),
    }
    F["publications"]["inferred_per_snapshot_size_dist"] = dict(
        Counter(Counter(p["snapshot_id"] for p in inf).values()))

    # ---- 5. per-series --------------------------------------------------------
    secs = [{"guid": m.guid, "name": m.name, "type": m.type, "placement_type": m.placement_type,
             "monitoring_type": m.monitoring_type} for m in meta.values()]
    item_list = rdr.items()
    n_items = dict(Counter(i.section_guid for i in item_list))

    def stype(s):
        if s["monitoring_type"] == "parking":
            return "underground"
        return "pmr" if "accessible" in s["placement_type"] else "street"
    # unique display ids (names repeat: Calle Arcos / Calle Porvera / Calle Santo Domingo)
    for s in secs:
        s["kind"] = stype(s)
        s["label"] = s["name"] + (" [PMR]" if s["kind"] == "pmr" else "")
    # observation by distinct Last-Modified (the series time axis); one obs per lm
    obs_by_lm: dict = {}
    for p in pubs:
        obs_by_lm.setdefault(p["lm_dt"], p["snapshot_id"])
    ser: dict = {}
    for s in secs:
        by_snap = {sid_: dataclasses.asdict(o) for sid_, o in obs_all[s["guid"]].items()}
        t, free, tot, state, nit, nfree, nocc, noth = ([] for _ in range(8))
        for k in uniq_lm:
            r = by_snap.get(obs_by_lm[k])
            if r is None:
                continue
            t.append(k); free.append(r["free"]); tot.append(r["total"]); state.append(r["state"])
            nit.append(r["n_items"]); nfree.append(r["n_items_free"]); nocc.append(r["n_items_occ"]); noth.append(r["n_items_other"])
        free_a, tot_a = np.array(free), np.array(tot)
        # longest unchanged run in minutes (between lm of consecutive observations)
        runs = []
        start = 0
        for i in range(1, len(free) + 1):
            if i == len(free) or free[i] != free[start]:
                runs.append((start, i - 1))
                start = i
        longest = max(runs, key=lambda r: (t[r[1]] - t[r[0]]))
        n_changes = sum(1 for i in range(1, len(free)) if free[i] != free[i - 1])
        e = {
            "label": s["label"], "kind": s["kind"], "guid": s["guid"][:8],
            "K_values": sorted({int(x) for x in tot}), "K_changes": sum(1 for i in range(1, len(tot)) if tot[i] != tot[i - 1]),
            "n_items": n_items.get(s["guid"], 0), "n_obs": len(free),
            "free_min": int(free_a.min()), "free_max": int(free_a.max()), "free_median": float(np.median(free_a)),
            "out_of_range_free_lt0": int((free_a < 0).sum()), "out_of_range_free_gt_K": int((free_a > tot_a).sum()),
            "n_changes": n_changes, "pct_steps_with_change": pct(n_changes, len(free) - 1),
            "longest_unchanged_min": round((t[longest[1]] - t[longest[0]]).total_seconds() / 60 + 5, 1),
            "longest_unchanged_from": fmt(t[longest[0]]), "longest_unchanged_to": fmt(t[longest[1]]),
            "never_changes": n_changes == 0,
            "section_state_counts": {str(k): v for k, v in sorted(Counter(state).items())},
            "state_changes": sum(1 for i in range(1, len(state)) if state[i] != state[i - 1]),
        }
        if n_items.get(s["guid"], 0) > 0:
            d = free_a - np.array(nfree)
            dt_ = tot_a - np.array(nit)
            e["sensors"] = {
                "n_items_other_max": int(max(noth)), "snapshots_with_other_gt0": int(sum(1 for x in noth if x > 0)),
                "pct_obs_with_other_gt0": pct(sum(1 for x in noth if x > 0), len(noth)),
                "items_sum_consistent": bool(all(a_ + b_ + c_ == n_ for a_, b_, c_, n_ in zip(nfree, nocc, noth, nit))),
                "free_minus_sensors_counts": {str(k): int(v) for k, v in sorted(Counter(d.tolist()).items())},
                "total_minus_n_items_counts": {str(k): int(v) for k, v in sorted(Counter(dt_.tolist()).items())},
                "pct_diff_nonzero": pct(int((d != 0).sum()), len(d)),
                "pct_obs_diff_eq_mode": pct(Counter(d.tolist()).most_common(1)[0][1], len(d)),
            }
        ser[s["guid"]] = e
    F["series"] = list(ser.values())
    F["series_by_kind"] = {
        k: {"n": sum(1 for e in ser.values() if e["kind"] == k)} for k in ("street", "pmr", "underground")}

    # ---- 6. Porvera --------------------------------------------------------
    porv = [s for s in secs if s["name"] == "Calle Porvera"]
    p_street = next(s for s in porv if s["kind"] == "street")
    p_pmr = next(s for s in porv if s["kind"] == "pmr")
    sd = ser[p_street["guid"]]["sensors"]
    # relation with the PMR Porvera section
    a_ = {sid_: dataclasses.asdict(o) for sid_, o in obs_all[p_street["guid"]].items()}
    b_ = {sid_: dataclasses.asdict(o) for sid_, o in obs_all[p_pmr["guid"]].items()}
    rel = Counter()
    for sid in a_:
        d = a_[sid]["free"] - a_[sid]["n_items_free"]
        rel[(d, b_[sid]["free"])] += 1
    F["porvera"] = {
        "street_total_values": ser[p_street["guid"]]["K_values"], "street_n_items": ser[p_street["guid"]]["n_items"],
        "pmr_total_values": ser[p_pmr["guid"]]["K_values"], "pmr_n_items": ser[p_pmr["guid"]]["n_items"],
        "free_minus_sensors_counts": sd["free_minus_sensors_counts"],
        "total_minus_n_items_counts": sd["total_minus_n_items_counts"],
        "pct_obs_diff_eq_3": pct(sd["free_minus_sensors_counts"].get("3", 0), ser[p_street["guid"]]["n_obs"]),
        "diff_vs_pmr_porvera_free_snapshot_counts": {f"diff={k[0]},pmr_free={k[1]}": v for k, v in sorted(rel.items())},
        "street_free_range": [ser[p_street["guid"]]["free_min"], ser[p_street["guid"]]["free_max"]],
        "street_sensor_free_range": None,
    }
    nf = [a_[s_]["n_items_free"] for s_ in a_]
    F["porvera"]["street_sensor_free_range"] = [min(nf), max(nf)]
    # all-snapshot (not only unique-lm) check
    dall = [o.free - o.n_items_free for o in obs_all[p_street["guid"]].values()]
    F["porvera"]["all_snapshots"] = {"c": len(dall), "e3": sum(x == 3 for x in dall),
                                     "mn": min(dall), "mx": max(dall)}

    # ---- 7. sensors (items) -------------------------------------------------
    sd_cnt = Counter((i.slot_type, i.device_type) for i in item_list)
    ev_list = rdr.item_events(t_cut)
    max_seen = max(i.last_seen_utc for i in item_list)
    F["items"] = {
        "n_items": len(item_list),
        "by_slot_device": {k: v for k, v in sorted(
            (f"{x}|{y}", c) for (x, y), c in sd_cnt.items())},
        "events_total": len(ev_list),
        "items_with_last_seen_before_end": sum(1 for i in item_list if i.last_seen_utc < max_seen),
    }
    ev_count = Counter(e.item_guid for e in ev_list)
    nc = Counter(); tot_k = Counter()
    kind_of = {s_["guid"]: s_["kind"] for s_ in secs}
    for i in item_list:
        k_ = kind_of[i.section_guid]
        tot_k[k_] += 1
        nc[k_] += ev_count[i.guid] == 1
    F["items"]["never_changed_since_first_snapshot"] = {k: [nc[k], tot_k[k]] for k in tot_k}
    # sensors that spend time in state 2 (reconstructed by rule of docs/infraestructura.md)
    ev = defaultdict(list)
    for e in ev_list:  # already ordered by (snapshot_id, item_guid)
        ev[e.item_guid].append((e.snapshot_id, e.status))
    snap_ids = sorted({p["snapshot_id"] for p in pubs})
    st2 = {}
    for g, lst in ev.items():
        cur, k, n2 = None, 0, 0
        for sid in snap_ids:
            while k < len(lst) and lst[k][0] <= sid:
                cur = lst[k][1]; k += 1
            n2 += cur == 2
        if n2:
            st2[g[:8]] = n2
    F["items"]["sensors_with_state2"] = {"n_sensors": len(st2), "snapshots_in_state2": st2}
    F["items"]["status_counts_in_events"] = dict(Counter(e.status for e in ev_list))
    # reconstruction check vs section_obs.n_items_free
    bad = 0
    for s in secs:
        if n_items.get(s["guid"], 0) == 0:
            continue
        gi = [i.guid for i in item_list if i.section_guid == s["guid"]]
        ptr = {g: 0 for g in gi}
        cur = {g: None for g in gi}
        sec_obs = {sid_: o.n_items_free for sid_, o in obs_all[s["guid"]].items()}
        for sid in snap_ids:
            for g in gi:
                lst = ev[g]
                while ptr[g] < len(lst) and lst[ptr[g]][0] <= sid:
                    cur[g] = lst[ptr[g]][1]; ptr[g] += 1
            if sum(1 for g in gi if cur[g] == 0) != sec_obs[sid]:
                bad += 1
    F["items"]["reconstruction_mismatch_snapshots_x_sections"] = bad

    # ---- 8. descriptives for the paper --------------------------------------
    def kind_stats(k):
        es = [e for e in ser.values() if e["kind"] == k]
        return es
    desc = {
        "generated_by": "scripts/audit_dataset.py",
        "db_sha256": h, "data_until": F["fetch"]["last"],
        "capture_first_utc": F["fetch"]["first"], "capture_last_utc": F["fetch"]["last"],
        "span_hours": F["fetch"]["span_hours"],
        "n_series": len(ser), "series_by_type": {k: len(kind_stats(k)) for k in ("street", "pmr", "underground")},
        "n_sensors": F["items"]["n_items"],
        "n_sensors_by_type": {k: sum(e["n_items"] for e in kind_stats(k)) for k in ("street", "pmr", "underground")},
        "capacity_total_by_type": {k: sum(e["K_values"][-1] for e in kind_stats(k)) for k in ("street", "pmr", "underground")},
        "capacity_changes_total": sum(e["K_changes"] for e in ser.values()),
        "n_fetch_attempts": F["fetch"]["attempts"], "n_fetch_ok": F["fetch"]["ok"],
        "n_publications_rows": n, "n_distinct_snapshots": len(snap_ids), "n_distinct_last_modified": len(uniq_lm),
        "grid_step_minutes": 5, "n_grid_steps": n_steps, "n_empty_steps": F["grid"]["n_empty"],
        "pct_empty_steps": F["grid"]["pct_empty"],
        "pct_empty_steps_by_type": {k: F["grid"]["pct_empty"] for k in ("street", "pmr", "underground")},
        "note_empty_steps": "empty steps are a property of the shared publication clock; identical for all series",
        "cadence_pct_5min": F["cadence"]["pct_5min"], "cadence_pct_10min": F["cadence"]["pct_10min"],
        "cadence_pct_other": F["cadence"]["pct_other"],
        "capture_delay_s_median": F["cadence"]["capture_delay_s"]["median"],
        "capture_delay_s_p95": F["cadence"]["capture_delay_s"]["p95"],
        "fetch_latency_ms_median": F["fetch"]["latency_ms"]["median"], "fetch_latency_ms_p95": F["fetch"]["latency_ms"]["p95"],
        "pct_publication_rows_inferred": F["publications"]["pct_inferred_of_rows"],
        "n_inferred_rows": F["publications"]["n_inferred"],
        "n_lm_steps_at_risk_of_mislabel": len(risk_detail),
        "porvera_free_minus_sensors_counts": F["porvera"]["free_minus_sensors_counts"],
        "series_never_changing": [e["label"] for e in ser.values() if e["never_changes"]],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(desc, indent=2, ensure_ascii=False) + "\n")
    Path(a.full).write_text(json.dumps(F, indent=2, ensure_ascii=False) + "\n")
    # Public descriptivos.json gets a reproducibility manifest next to it (D-023).
    write_manifest(
        Path(a.out).parent,
        database_path=Path(a.db),
        until_utc=fmt(t_cut),
        until_source=t_source,
        extra={"generator": "audit_dataset"},
    )
    print(f"wrote {a.out} and {a.full}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
