"""Time-window forensic signal inspector for SHARK recordings.

Joins `.slimebin`, companion `.meta.json` / `_resets.jsonl`, optional `.ref.npz`,
and optional `SLIMELV2` live pose dumps over `[t0, t1]` to print a compact
per-slot summary, reset/freeze flags, time-stepped timeline, and worst intervals.

Usage:
    python tools/inspect_window.py --rec 023041 --t0 1140 --t1 1155
    python tools/inspect_window.py --rec path/to/rec.slimebin --t0 19:00 --t1 19:15 --live dump.bin --step 1.0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from ik_diag_utils import (  # noqa: E402
    SLOT_ABBR,
    fmt_mmss,
    hmd_yaw_deg,
    intervals_from_mask,
    load_bundle,
    parse_slot_list,
    parse_time_s,
    vertical_yaw_deg,
    wrap_deg,
)


def _bit_identical_freeze_stats(pos: np.ndarray, t_s: np.ndarray, min_run_s: float = 0.05) -> tuple[int, float]:
    """Count runs >= `min_run_s` where 3D optical coordinates stay bit-identical."""
    if pos.shape[0] < 2:
        return 0, 0.0
    same = np.all(pos[1:] == pos[:-1], axis=-1)
    mask = np.concatenate(([False], same))
    spans = intervals_from_mask(mask, t_s, min_dur_s=min_run_s)
    max_dur = max((s[3] - s[2] for s in spans), default=0.0)
    return len(spans), float(max_dur)


def _align_live_to_window(live: dict[str, Any], t0: float, t1: float) -> np.ndarray:
    t_lv = np.asarray(live["t_s"], dtype=np.float64)
    return np.flatnonzero((t_lv >= t0) & (t_lv <= t1))


def inspect_window(
    rec: str,
    t0: float,
    t1: float,
    ref_arg: str = "auto",
    live_path: str | None = None,
    cache_dir: str | None = None,
    slots: list[int] | None = None,
    step_s: float = 1.0,
    top_k: int = 5,
) -> dict[str, Any]:
    bundle = load_bundle(rec, ref_path=ref_arg, live_path=live_path, cache_dir=cache_dir)
    sb = bundle["slimebin"]
    ref = bundle["ref"]
    live = bundle["live"]
    sel_slots = slots if slots is not None else list(range(9))

    t_s = sb["t_s"]
    n_tot = sb["n_frames"]
    if n_tot == 0:
        raise ValueError(f"Recording has 0 frames: {bundle['paths']['slimebin']}")

    t0_eff = max(float(t_s[0]), min(t0, float(t_s[-1])))
    t1_eff = max(t0_eff, min(t1, float(t_s[-1])))
    i0 = int(np.searchsorted(t_s, t0_eff, side="left"))
    i1 = int(np.searchsorted(t_s, t1_eff, side="right"))
    if i1 <= i0:
        i1 = min(n_tot, i0 + 1)

    tw = t_s[i0:i1]
    dur = float(tw[-1] - tw[0]) if tw.size >= 2 else 0.0
    eff_hz = (tw.size - 1) / dur if dur > 1e-6 else 0.0
    rc_w = sb["reset_counter"][i0:i1]
    um_w = sb["update_mask"][i0:i1]

    # Resets in or adjacent to window
    reset_events: list[dict[str, Any]] = []
    rc_changes = np.flatnonzero(np.diff(sb["reset_counter"]) != 0) + 1
    resets_by_rc = {int(r.get("resetCounter", -1)): r for r in sb["resets"] if isinstance(r, dict)}
    for idx in rc_changes.tolist():
        tr = float(t_s[idx])
        if (t0_eff - 30.0) <= tr <= (t1_eff + 30.0):
            rc_new = int(sb["reset_counter"][idx])
            meta_r = resets_by_rc.get(rc_new, {})
            reset_events.append({
                "frame": idx,
                "t_s": round(tr, 3),
                "in_window": bool(t0_eff <= tr <= t1_eff),
                "rc_from": int(sb["reset_counter"][idx - 1]),
                "rc_to": rc_new,
                "type": meta_r.get("type", "unknown"),
            })

    # Native HMD & controller telemetry + bit-identical freeze check
    nat_pos_w = sb["native_pos"][i0:i1]
    nat_rot_w = sb["native_rot"][i0:i1]
    nat_conn_w = sb["native_connected"][i0:i1]
    hmd_yaw_w = np.asarray(hmd_yaw_deg(nat_rot_w[:, 0, :]), dtype=np.float64)
    hmd_y_w = nat_pos_w[:, 0, 1].astype(np.float64)

    native_freeze: dict[str, dict[str, Any]] = {}
    for ni, nname in enumerate(("HEAD", "L_HAND", "R_HAND")):
        conn_frac = float(np.mean(nat_conn_w[:, ni]))
        n_runs, max_run = _bit_identical_freeze_stats(nat_pos_w[:, ni, :], tw) if conn_frac > 0.0 else (0, 0.0)
        native_freeze[nname] = {
            "conn_pct": round(100.0 * conn_frac, 1),
            "freeze_runs_ge50ms": n_runs,
            "freeze_max_s": round(max_run, 3),
        }

    # Posture summary from ref if present
    posture_summary: dict[str, float] = {}
    ref_ok = ref is not None and "t_s" in ref and len(ref["t_s"]) == n_tot
    if ref_ok:
        for pk in ("is_upright_obs", "is_sit_chair", "is_kneel", "is_lying", "bad_global"):
            if pk in ref:
                posture_summary[pk] = round(100.0 * float(np.mean(ref[pk][i0:i1])), 1)

    # Live pose slice if provided
    live_idx = _align_live_to_window(live, t0_eff, t1_eff) if live is not None else np.empty(0, dtype=np.int64)
    has_live = live is not None and live_idx.size > 0
    if has_live:
        lv_fidx = np.clip(live["frame_idx"][live_idx], 0, n_tot - 1)
        lv_app = live["applied_yaw_deg"][live_idx]
        lv_tgt = live["target_yaw_deg"][live_idx]
        lv_hdw = live["hd_weight"][live_idx] if live.get("hd_weight") is not None else None
        lv_t = np.asarray(live["t_s"][live_idx], dtype=np.float64)
        if lv_t.size >= 2:
            d0_lv = float(np.median(np.diff(lv_t[: min(400, lv_t.size)])))
            if not np.isfinite(d0_lv) or d0_lv <= 0.0:
                d0_lv = 0.00625
            lv_dt = np.clip(np.diff(lv_t, prepend=lv_t[0] - d0_lv), 1e-4, 0.25)
        elif lv_t.size == 1:
            lv_dt = np.array([0.00625], dtype=np.float64)
        else:
            lv_dt = np.zeros(0, dtype=np.float64)
    else:
        lv_fidx = lv_app = lv_tgt = lv_hdw = lv_t = lv_dt = None

    # Per-slot stats
    adj_yaw_all = np.asarray(vertical_yaw_deg(sb["imu_adj_rot"][i0:i1]), dtype=np.float64)
    acc_norm_all = np.linalg.norm(sb["imu_lin_acc"][i0:i1].astype(np.float64), axis=-1)
    slot_rows: list[dict[str, Any]] = []
    worst_intervals: list[dict[str, Any]] = []

    for s in sel_slots:
        conn = sb["imu_connected"][i0:i1, s]
        conn_pct = 100.0 * float(np.mean(conn))
        hits = int(np.sum((um_w >> (s + 3)) & 1))
        hz = hits / dur if dur > 1e-6 else 0.0
        ages = sb["imu_age_ms"][i0:i1, s]
        valid_age = ages[ages >= 0.0]
        age_p95 = float(np.percentile(valid_age, 95)) if valid_age.size > 0 else -1.0
        age_max = float(np.max(valid_age)) if valid_age.size > 0 else -1.0

        row: dict[str, Any] = {
            "slot": s,
            "name": SLOT_ABBR[s],
            "conn_pct": round(conn_pct, 1),
            "hz": round(hz, 1),
            "age_p95_ms": round(age_p95, 1),
            "age_max_ms": round(age_max, 1),
            "adj_yaw_med": round(float(np.median(adj_yaw_all[:, s])), 2),
            "acc_p95": round(float(np.percentile(acc_norm_all[:, s], 95)), 2),
        }

        if ref_ok and "yaw_drift_deg" in ref:
            ry = np.asarray(ref["yaw_drift_deg"][i0:i1, s], dtype=np.float64)
            robs = np.asarray(ref["obs_yaw"][i0:i1, s], dtype=np.float64)
            row["ref_drift_med"] = round(float(np.median(ry)), 2)
            row["ref_drift_end"] = round(float(ry[-1]), 2)
            row["ref_obs_pct"] = round(100.0 * float(np.mean(robs >= 0.50)), 1)

        if has_live:
            app_s = lv_app[:, s]
            tgt_s = lv_tgt[:, s]
            row["live_app_med"] = round(float(np.median(app_s)), 2)
            row["live_tgt_med"] = round(float(np.median(tgt_s)), 2)
            if lv_hdw is not None:
                row["hd_w_min"] = round(float(np.min(lv_hdw[:, s])), 3)
            if ref_ok and "yaw_drift_deg" in ref:
                ref_at_lv = np.asarray(ref["yaw_drift_deg"][lv_fidx, s], dtype=np.float64)
                err = np.asarray(wrap_deg(app_s - ref_at_lv), dtype=np.float64)
                abs_err = np.abs(err)
                row["err_p50"] = round(float(np.median(abs_err)), 2)
                row["err_p95"] = round(float(np.percentile(abs_err, 95)), 2)
                row["err_max"] = round(float(np.max(abs_err)), 2)
                bad_g = np.asarray(ref["bad_global"][lv_fidx], dtype=bool) if "bad_global" in ref else np.zeros(lv_fidx.size, dtype=bool)
                pause_g = np.asarray(ref["pause_tracking"][lv_fidx], dtype=bool) if "pause_tracking" in ref else np.zeros(lv_fidx.size, dtype=bool)
                fresh_s = np.asarray(ref["fresh"][lv_fidx, s], dtype=bool) if "fresh" in ref else np.ones(lv_fidx.size, dtype=bool)
                valid_m = (~bad_g) & (~pause_g) & fresh_s & np.isfinite(err) & np.isfinite(app_s) & (lv_dt > 0.0)
                obs_s = np.asarray(ref["obs_yaw"][lv_fidx, s], dtype=np.float64) if "obs_yaw" in ref else np.ones(lv_fidx.size, dtype=np.float64)
                sig_s = np.asarray(ref["sigma_yaw_deg"][lv_fidx, s], dtype=np.float64) if "sigma_yaw_deg" in ref else np.zeros(lv_fidx.size, dtype=np.float64)
                sig_cap = 15.0 if s >= 7 else 12.0
                scored_m = valid_m & (obs_s > 0.0) & (sig_s <= sig_cap)
                ly_raw = np.asarray(ref["is_lying"][lv_fidx], dtype=bool) if "is_lying" in ref else np.zeros(lv_fidx.size, dtype=bool)
                ply_raw = np.asarray(ref["propped_lying_mask"][lv_fidx], dtype=bool) if "propped_lying_mask" in ref else np.zeros(lv_fidx.size, dtype=bool)
                lying_m = valid_m & (ly_raw | ply_raw)

                def _win_stats(msk: np.ndarray) -> dict[str, float | None]:
                    if not np.any(msk):
                        return {
                            "entry_err_deg": None,
                            "exit_err_deg": None,
                            "delta_err_deg": None,
                            "applied_delta_deg": None,
                            "mae_deg": None,
                            "hold_mae_deg": None,
                        }
                    idxs = np.flatnonzero(msk)
                    i_in, i_out = int(idxs[0]), int(idxs[-1])
                    wm = lv_dt[msk]
                    wsum = float(np.sum(wm))
                    e_in, e_out = float(err[i_in]), float(err[i_out])
                    a_in, a_out = float(app_s[i_in]), float(app_s[i_out])
                    e_hold = np.asarray(wrap_deg(err[msk] - (app_s[msk] - a_in)), dtype=np.float64)
                    return {
                        "entry_err_deg": round(e_in, 2),
                        "exit_err_deg": round(e_out, 2),
                        "delta_err_deg": round(float(wrap_deg(e_out - e_in)), 2),
                        "applied_delta_deg": round(float(wrap_deg(a_out - a_in)), 2),
                        "mae_deg": round(float(np.sum(np.abs(err[msk]) * wm) / wsum), 2),
                        "hold_mae_deg": round(float(np.sum(np.abs(e_hold) * wm) / wsum), 2),
                    }

                st_valid = _win_stats(valid_m)
                st_scored = _win_stats(scored_m)
                primary_st = st_scored if np.any(scored_m) else st_valid
                row["valid_s"] = round(float(np.sum(lv_dt[valid_m])), 3)
                row["scored_s"] = round(float(np.sum(lv_dt[scored_m])), 3)
                row["lying_s"] = round(float(np.sum(lv_dt[lying_m])), 3)
                row.update(primary_st)
                row["valid_stats"] = st_valid
                row["scored_stats"] = st_scored
                peak_k = int(np.argmax(abs_err))
                worst_intervals.append({
                    "slot": SLOT_ABBR[s],
                    "metric": "|live-ref|_deg",
                    "peak_val": round(float(abs_err[peak_k]), 2),
                    "signed_val": round(float(err[peak_k]), 2),
                    "t_peak_s": round(float(lv_t[peak_k]), 2),
                })
        elif ref_ok and "yaw_drift_deg" in ref:
            ry = np.asarray(ref["yaw_drift_deg"][i0:i1, s], dtype=np.float64)
            peak_k = int(np.argmax(np.abs(ry)))
            worst_intervals.append({
                "slot": SLOT_ABBR[s],
                "metric": "|ref_drift|_deg",
                "peak_val": round(float(np.abs(ry[peak_k])), 2),
                "signed_val": round(float(ry[peak_k]), 2),
                "t_peak_s": round(float(tw[peak_k]), 2),
            })
        else:
            peak_k = int(np.argmax(acc_norm_all[:, s]))
            worst_intervals.append({
                "slot": SLOT_ABBR[s],
                "metric": "|lin_acc|_mps2",
                "peak_val": round(float(acc_norm_all[peak_k, s]), 2),
                "signed_val": round(float(acc_norm_all[peak_k, s]), 2),
                "t_peak_s": round(float(tw[peak_k]), 2),
            })

        slot_rows.append(row)

    worst_intervals.sort(key=lambda d: -d["peak_val"])

    # Time-stepped timeline
    timeline: list[dict[str, Any]] = []
    if step_s > 0.0 and dur >= 0.0:
        sample_ts = np.arange(t0_eff, t1_eff + 1e-9, step_s)
        for ts in sample_ts.tolist():
            k = int(np.searchsorted(tw, ts))
            if k >= tw.size:
                k = tw.size - 1
            gf = i0 + k
            entry: dict[str, Any] = {
                "t_s": round(float(tw[k]), 2),
                "mmss": fmt_mmss(float(tw[k])),
                "frame": gf,
                "rc": int(rc_w[k]),
                "hmd_y": round(float(hmd_y_w[k]), 3),
                "hmd_yaw": round(float(hmd_yaw_w[k]), 1),
                "slots": {},
            }
            if has_live:
                lk = int(np.searchsorted(lv_t, float(tw[k])))
                if lk >= lv_t.size:
                    lk = lv_t.size - 1
                for s in sel_slots:
                    if ref_ok and "yaw_drift_deg" in ref:
                        val = float(wrap_deg(lv_app[lk, s] - float(ref["yaw_drift_deg"][gf, s])))
                    else:
                        val = float(lv_app[lk, s])
                    entry["slots"][SLOT_ABBR[s]] = round(val, 1)
            elif ref_ok and "yaw_drift_deg" in ref:
                for s in sel_slots:
                    entry["slots"][SLOT_ABBR[s]] = round(float(ref["yaw_drift_deg"][gf, s]), 1)
            else:
                for s in sel_slots:
                    entry["slots"][SLOT_ABBR[s]] = round(float(adj_yaw_all[k, s]), 1)
            timeline.append(entry)

    timeline_kind = (
        "live-ref_err_deg"
        if (has_live and ref_ok)
        else ("live_applied_deg" if has_live else ("ref_drift_deg" if ref_ok else "adj_yaw_deg"))
    )

    return {
        "paths": bundle["paths"],
        "window": {
            "t0_s": round(t0_eff, 3),
            "t1_s": round(t1_eff, 3),
            "dur_s": round(dur, 3),
            "frame_start": i0,
            "frame_end": i1,
            "n_frames": int(i1 - i0),
            "eff_hz": round(eff_hz, 1),
            "rc_values": sorted(int(x) for x in np.unique(rc_w)),
            "pause_pct": round(100.0 * float(np.mean(sb["pause_tracking"][i0:i1])), 1),
        },
        "resets_nearby": reset_events,
        "native_freeze": native_freeze,
        "posture_pct": posture_summary,
        "slots": slot_rows,
        "timeline_kind": timeline_kind,
        "timeline": timeline,
        "top_peaks": worst_intervals[: max(1, top_k)],
    }


def format_report(res: dict[str, Any]) -> str:
    w = res["window"]
    p = res["paths"]
    lines = [
        f"=== Window Inspector: {Path(p['slimebin']).name} ===",
        f"Window: [{w['t0_s']:.2f}, {w['t1_s']:.2f}] s ({fmt_mmss(w['t0_s'])}..{fmt_mmss(w['t1_s'])}) "
        f"| frames={w['frame_start']}..{w['frame_end']} ({w['n_frames']:,d} @ {w['eff_hz']:.1f} Hz) "
        f"| rc={w['rc_values']} | pause={w['pause_pct']:.1f}%",
        f"Ref: {Path(p['ref']).name if p['ref'] else 'NONE'} | Live: {Path(p['live']).name if p['live'] else 'NONE'}",
    ]
    if res["posture_pct"]:
        pp = ", ".join(f"{k}={v:.1f}%" for k, v in res["posture_pct"].items())
        lines.append(f"Posture: {pp}")
    nf = " | ".join(
        f"{k}: conn={v['conn_pct']:.0f}% frz={v['freeze_runs_ge50ms']}(max {v['freeze_max_s']:.2f}s)"
        for k, v in res["native_freeze"].items()
    )
    lines.append(f"Native: {nf}")
    if res["resets_nearby"]:
        rs = "; ".join(
            f"t={r['t_s']:.2f}s({fmt_mmss(r['t_s'])}) rc {r['rc_from']}->{r['rc_to']}({r['type']})"
            + ("*" if r["in_window"] else "")
            for r in res["resets_nearby"]
        )
        lines.append(f"Resets (+/-30s, *=in window): {rs}")

    has_ref = any("ref_drift_med" in r for r in res["slots"])
    has_live = any("live_app_med" in r for r in res["slots"])
    lines.append("\nPer-Slot Summary:")
    hdr = f"  {'SLOT':6s} {'CONN':>5s} {'HZ':>5s} {'AGE95':>6s} {'AGEMX':>6s} {'ADJ_Y':>7s} {'ACC95':>6s}"
    if has_ref:
        hdr += f" {'REF_M':>7s} {'REF_E':>7s} {'OBS%':>5s}"
    if has_live:
        hdr += f" {'LV_AP':>7s} {'LV_TG':>7s}"
        if has_ref:
            hdr += f" {'ERR50':>6s} {'ERR95':>6s} {'ERRMX':>6s}"
        if any("hd_w_min" in r for r in res["slots"]):
            hdr += f" {'HDMIN':>6s}"
    lines.append(hdr)
    for r in res["slots"]:
        row = (
            f"  {r['name']:6s} {r['conn_pct']:5.1f} {r['hz']:5.1f} "
            f"{r['age_p95_ms']:6.1f} {r['age_max_ms']:6.1f} {r['adj_yaw_med']:7.2f} {r['acc_p95']:6.2f}"
        )
        if has_ref:
            row += f" {r.get('ref_drift_med', 0.0):7.2f} {r.get('ref_drift_end', 0.0):7.2f} {r.get('ref_obs_pct', 0.0):5.1f}"
        if has_live:
            row += f" {r.get('live_app_med', 0.0):7.2f} {r.get('live_tgt_med', 0.0):7.2f}"
            if has_ref:
                row += f" {r.get('err_p50', 0.0):6.2f} {r.get('err_p95', 0.0):6.2f} {r.get('err_max', 0.0):6.2f}"
            if any("hd_w_min" in x for x in res["slots"]):
                row += f" {r.get('hd_w_min', 1.0):6.3f}"
        lines.append(row)

    if res["top_peaks"]:
        lines.append("\nTop Peaks in Window:")
        for pk in res["top_peaks"]:
            lines.append(
                f"  {pk['slot']:6s} {pk['metric']}={pk['peak_val']:6.2f} "
                f"(signed={pk['signed_val']:+7.2f}) @ t={pk['t_peak_s']:.2f}s ({fmt_mmss(pk['t_peak_s'])})"
            )

    if res["timeline"]:
        slot_names = list(res["timeline"][0]["slots"].keys())
        lines.append(f"\nTimeline ({res['timeline_kind']}):")
        thdr = f"  {'TIME':>8s} {'T_S':>7s} {'RC':>3s} {'HMD_Y':>6s} {'HMD_YW':>7s} " + " ".join(f"{sn:>6s}" for sn in slot_names)
        lines.append(thdr)
        for row in res["timeline"]:
            vals = " ".join(f"{row['slots'][sn]:6.1f}" for sn in slot_names)
            lines.append(
                f"  {row['mmss']:>8s} {row['t_s']:7.2f} {row['rc']:3d} "
                f"{row['hmd_y']:6.3f} {row['hmd_yaw']:7.1f} {vals}"
            )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect a SHARK recording window [t0, t1] across raw/ref/live streams.")
    ap.add_argument("--rec", required=True, help="Path, stem, or substring matching a .slimebin recording.")
    ap.add_argument("--t0", required=True, help="Window start in seconds or mm:ss.")
    ap.add_argument("--t1", required=True, help="Window end in seconds or mm:ss.")
    ap.add_argument("--ref", default="auto", help="Path to .ref.npz, 'auto' (default), or 'none'.")
    ap.add_argument("--live", default=None, help="Optional path to SLIMELV2 live pose dump.")
    ap.add_argument("--cache-dir", default=None, help="Optional directory to search for .ref.npz caches.")
    ap.add_argument("--slots", default="all", help="Comma-separated slot names/indices (default: all).")
    ap.add_argument("--step", type=float, default=1.0, help="Timeline step in seconds (0 disables timeline).")
    ap.add_argument("--top-k", type=int, default=5, help="Number of worst peaks to display.")
    ap.add_argument("--json-out", default=None, help="Optional JSON output path.")
    args = ap.parse_args()

    res = inspect_window(
        rec=args.rec,
        t0=parse_time_s(args.t0),
        t1=parse_time_s(args.t1),
        ref_arg=args.ref,
        live_path=args.live,
        cache_dir=args.cache_dir,
        slots=parse_slot_list(args.slots),
        step_s=args.step,
        top_k=args.top_k,
    )
    print(format_report(res))
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2), encoding="ascii")


if __name__ == "__main__":
    main()
