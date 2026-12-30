"""Export Raw data and Accel bias from the active unified_proportions_and_mounting pipeline.

The launcher supplies its single solver result. The standalone command runs
only R1-R4 for explicitly selected clips. Native packets are never adjusted.
"""
import argparse
import base64
import json
import sys
sys.dont_write_bytecode = True

from viewer_pipeline import HERE, PROJECT, RECORDINGS, USER_IDS, run_on_recording

import numpy as np
from pipeline_r1_r4 import (
    ACCEL_BIAS_DA_THRESH_MPS2, ACCEL_BIAS_MAX_ABS_Y_MPS2,
    ACCEL_BIAS_MIN_INLIERS_Y, ACCEL_BIAS_OMEGA_THRESH_DPS, run_pipeline_r1_r4,
)
from r1_loader import IMU_SENSORS, load_slimebin_raw
from r2_precond import dedup_strict_time, MAX_BRIDGE_S
from r5_regimes_autoid import _compute_d1_uniform_chunked

BANDS = {"geom": "geom", "body": "body_3_5hz", "arm": "arm_1_5hz", "strap": "strap_4_2hz"}
MASKS = {
    "observed": "observed_mask", "bridged": "bridged_mask",
    "discarded": "discarded_mask", "deriv": "deriv_observed_mask", "chunk": "chunk_ok"
}
# Source-clock boundaries for the two six-tracker Proportions recordings.
# User 1: headset descent, partial rise, alternating reaches, hip motion and
# forward/backward travel. User 2: 235908 timeline CSV, with individual bends
# from the knee study. These are navigation marks only, never solver gates.
USER_STAGES = {
    "060210": (
        (27.0, "Stand"), (27.8, "Head"), (37.5, "Stand"),
        (38.7, "Bend"), (43.1, "Bend"), (51.7, "Hip circles"),
        (60.0, "Stand"), (62.2, "Walk"), (75.7, "Finish"),
    ),
    "235908": (
        (15.9, "Stand"), (22.0, "Head"), (37.8, "Stand"),
        (39.0, "Bend"), (48.4, "Stand"), (48.6, "Bend"),
        (58.6, "Stand"), (60.0, "Hip circles"), (74.0, "Walk"), (86.0, "Finish"),
    ),
}
SEG_LABELS = {
    "mount_settle_stance": "Stand", "mount_stand_calm": "Stand", "mount_stand_still": "Stand",
    "setup_stand_calm": "Stand", "setup_ski_squat": "Bend", "mount_ski_squat": "Bend",
    "setup_ski_squat_head_turns": "Bend", "head_nods_and_figure8": "Head",
    "head_circles": "Head", "head_yaw_turns": "Turn", "arm_elbow_bends": "Arms",
    "arm_curls_tposes_overhead": "Arms", "torso_hip_circles": "Hip circles",
    "setup_walk_loops": "Walk", "walking_straight_fwd_bwd_gt": "Walk",
    "mount_walk_turn_cw": "Turn CW", "mount_walk_turn_ccw": "Turn CCW",
    "mount_reposition": "Reposition", "mount_stop_ui": "Finish", "setup_stop_ui": "Finish",
    "head_neck_turns_and_nods": "Head", "setup_deep_squat_floor_touch": "Bend",
    "setup_stand_transition": "Stand", "setup_deep_squat": "Bend",
    "arm_sweeps_standing": "Arms", "torso_hip_shifts": "Hip shifts",
    "calib_first_time_setup": "Setup", "opening_stand": "Stand",
    "repeated_head_movements": "Head", "side_to_side_head_turns": "Turn",
    "final_head_movements": "Head", "lowering_into_a_deep_bend": "Bend",
    "bent_posture_and_head_turns": "Bent turns", "deepest_reach_and_rise": "Rise",
    "upright_weight_shifts": "Weight shifts", "controller_raises": "Raises",
    "arms_spread": "Arms", "both_arms_move_vertically": "Arms",
    "walking_and_turns": "Walk", "steps_with_hands_raised": "Steps",
    "short_dip_while_slowing": "Dip", "setup_ends_before_application": "Finish",
}


def pack(a, typ="f"):
    dtype = {"f": "<f4", "b": "u1", "t": "<f8"}[typ]
    return typ + ":" + base64.b64encode(np.asarray(a, dtype=dtype).tobytes()).decode("ascii")


def xyz(a):
    assert a.ndim == 2 and a.shape[1] == 3
    return [pack(axis) for axis in a.T]


def native_traces(raw, loaded, slot):
    """Use actual arrival times and preserve measured outliers, skipping repeated polls."""
    st = loaded["streams"][slot]
    r = raw[slot]
    idx, t = dedup_strict_time(r["t_real_s"], None, r["real_mask"], dedup=False)
    native = {"tr": pack(t, "t"), "rot": xyz(r["rot_xyz_deg"][idx])}
    if st["is_optical"]:
        p = r["pos_xyz_m"][idx]
        # The native overlay uses the same centered stencil as raw angular speed at
        # actual timestamps. Raw linear speed is only a display diagnostic.
        speed = np.full(t.size, np.nan)
        dt = np.diff(t)
        valid = (dt[:-1] <= MAX_BRIDGE_S) & (dt[1:] <= MAX_BRIDGE_S)
        speed[1:-1] = np.where(valid, np.linalg.norm(p[2:] - p[:-2], axis=1) / (t[2:] - t[:-2]), np.nan)
        native.update(pos=xyz(p), speed=[pack(speed)], omega=[pack(r["omega_mag_dps"][idx])])
    else:
        # SLIMEHR2 supplies an independent clock for linear acceleration. The R4 raw
        # viewer trace contains its norm only. Retrieve unmodified XYZ from R1.
        acc = st["lin_acc"]
        ok = st["connected"] & ~loaded["pause_tracking"] & np.isfinite(acc).all(axis=1)
        # A fresh packet may contain exactly the same value as its predecessor.
        # Only the packet clock determines which apparently repeated polls to drop.
        ai, ta = dedup_strict_time(st["t_sample_acc_s"], None, ok, dedup=False)
        native.update(ta=pack(ta, "t"), acc=xyz(acc[ai]))
    return native


def uncorrected_accel(row, applied_y):
    """Undo V2's constant Y shift once on a copy, preserving the solver arrays.

    All four linear filters have unity DC gain. The UI applies the correction
    dynamically to each processed band, leaving the native overlay alone.
    """
    a = np.where(row["chunk_ok"][:, None], row["lin_acc"], np.nan)
    a[:, 1] += applied_y
    return a


def band_traces(row, t, applied_y):
    """Keep the original masks distinct and never draw missing data as zero."""
    mask = {name: row[src] for name, src in MASKS.items()}
    assert np.all(mask["observed"].astype(int) + mask["bridged"] + mask["discarded"] == 1)
    assert not np.any(mask["deriv"] & ~mask["observed"])
    out = {k: pack(v, "b") for k, v in mask.items()}
    out["rot"] = xyz(row["rot_xyz_deg"])
    if "pos_xyz_m" in row:
        p = row["pos_xyz_m"]
        out["pos"] = xyz(np.where(mask["chunk"][:, None], p, np.nan))
        # R4 exports angular speed, but no first position derivative. Use SHARK v4.0's
        # own chunk-aware operator on the selected band's position copy.
        velocity = _compute_d1_uniform_chunked(p, mask["chunk"], float(t[1] - t[0]))
        speed = np.where(mask["deriv"], np.linalg.norm(velocity, axis=1), np.nan)
        out["speed"] = [pack(speed)]
        out["omega"] = [pack(row["omega_mag_dps"])]
    else:
        out["acc"] = xyz(uncorrected_accel(row, applied_y))
    return out


def quiet_samples(row, t, info):
    """Reconstruct the R4 differential gate for plotting, not for estimating bias."""
    if not info["n_quiet"]:
        return np.empty((0, 3))
    a = uncorrected_accel(row, info["applied_y"])
    r = row["R_so3"]
    ok = (row["observed_mask"] & row["deriv_observed_mask"]
          & np.isfinite(a).all(axis=1) & np.isfinite(r).all(axis=(1, 2)))
    dt = np.diff(t)
    i = np.flatnonzero(ok[1:] & ok[:-1] & np.isfinite(dt) & (dt > 1e-6))
    da = np.linalg.norm(a[i + 1] - a[i], axis=1)
    rel = np.einsum("nji,njk->nik", r[i], r[i + 1])
    twice_sin = np.linalg.norm(rel[:, [2, 0, 1], [1, 2, 0]] - rel[:, [1, 2, 0], [2, 0, 1]], axis=1)
    twice_cos = np.trace(rel, axis1=1, axis2=2) - 1.0
    speed = np.degrees(np.arctan2(twice_sin, twice_cos)) / dt[i]
    samples = a[i[(da <= info["da_thresh"]) & (speed <= info["omega_thresh"])] + 1]
    if len(samples) != info["n_quiet"]:
        raise ValueError("Histogram quiet sample count disagrees with unified_proportions_and_mounting")
    return samples


def bias_histogram(result, file, missing):
    """Match the original shared +/-0.50 m/s^2 range and per-axis Tukey fences."""
    limit, n_bins = 0.5, 50
    edges = np.linspace(-limit, limit, n_bins + 1)
    sensors, extrema = {}, []
    for slot in IMU_SENSORS:
        if slot in missing:
            continue
        info = result["accel_bias"][slot]
        samples = quiet_samples(result["copies"]["geom"][slot], result["t_grid_s"], info)
        if len(samples):
            extrema.extend((float(samples.min()), float(samples.max())))
        axes = {}
        for axis, vals in zip("XYZ", samples.T):
            q1, q3 = np.percentile(vals, [25, 75]).tolist() if vals.size else (0., 0.)
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            inliers = vals[(vals >= lo) & (vals <= hi)]
            counts = np.histogram(vals, bins=edges)[0]
            peak = int(counts.max())
            axes[axis] = dict(
                bins=np.round(counts / max(1, peak), 6).tolist(), counts=counts.tolist(),
                peakCount=peak, nQuiet=len(vals), nInliers=len(inliers),
                nOutliers=len(vals) - len(inliers), clippedLeft=int((vals < -limit).sum()),
                clippedRight=int((vals > limit).sum()), mean=float(inliers.mean()) if inliers.size else 0.,
                applied=axis == "Y" and info["reason"] == "ok", reason=info["reason"],
                q1=q1, q3=q3, iqr=iqr, lo=lo, hi=hi,
                minVal=float(vals.min()) if vals.size else 0., maxVal=float(vals.max()) if vals.size else 0.,
            )
        sensors[slot] = axes
    return dict(
        recording=file.name, slots=list(sensors), sensors=sensors, nBins=n_bins,
        binWidth=2 * limit / n_bins, xLimit=limit, rawMaxAbs=max(map(abs, extrema), default=0.),
        globalMin=min(extrema, default=0.), globalMax=max(extrema, default=0.),
        daThresh=ACCEL_BIAS_DA_THRESH_MPS2, omegaThresh=ACCEL_BIAS_OMEGA_THRESH_DPS,
        minInliersY=ACCEL_BIAS_MIN_INLIERS_Y, maxAbsY=ACCEL_BIAS_MAX_ABS_Y_MPS2,
    )


def timeline_marks(key, file, t, source_start):
    """Keep unknown intervals visible without inventing motion labels."""
    if key in USER_STAGES:
        stages = USER_STAGES[key]
        cuts = [float(t[0])] + [s - source_start for s, _ in stages[1:]] + [float(t[-1])]
        return [dict(start=cuts[i], end=cuts[i+1], label=label)
                for i, (_, label) in enumerate(stages)]
    path = PROJECT / "etalon" / "timelines" / (file.stem + ".timeline.json")
    marks = []
    end = float(t[0])
    last = float(t[-1])
    if path.exists():
        timeline = json.loads(path.read_text(encoding="utf-8"))
        if timeline["recording"] != file.name:
            raise ValueError("Timeline recording does not match " + file.name)
        for seg in timeline["segments"]:
            start, stop = max(end, seg["t0_s"]), min(last, seg["t1_s"])
            if stop <= start:
                continue
            if start > end:
                marks.append({"start": end, "end": start, "label": "Unannotated"})
            label = SEG_LABELS.get(seg["label"], seg["label"].replace("_", " "))
            marks.append({"start": start, "end": stop, "label": label})
            end = stop
    if end < last:
        marks.append({"start": end, "end": last, "label": "Unannotated"})
    return marks


def export_for_viewer(key, pipe, out_dir):
    file = RECORDINGS[key]
    # R4 exports the native acceleration magnitude only. Get XYZ directly
    # from the packets. No second solve or resampling is needed.
    loaded = pipe["_viewer_native"] if key in USER_IDS else load_slimebin_raw(file)
    assert pipe["meta"]["grid_hz"] == 100
    assert len(pipe["sensors"]) == 12
    t = pipe["t_grid_s"]
    source_start = pipe["meta"].get("source_start_s", 0.0)
    marks = timeline_marks(key, file, t, source_start)
    missing = [s for s in pipe["sensors"] if not loaded["streams"][s]["connected"].any()]
    bias = pipe["accel_bias"]
    frames = {}
    for slot in pipe["sensors"]:
        frames[slot] = {"native": native_traces(pipe["raw"], loaded, slot)}
        applied_y = bias.get(slot, {}).get("applied_y", 0.)
        for band, source in BANDS.items():
            frames[slot][band] = band_traces(pipe["copies"][source][slot], t, applied_y)
    obj = {"id": key, "t": pack(t, "t"), "segments": marks, "sensors": frames,
           "polarity": pipe["polarity"], "recording": file.stem, "duration": pipe["meta"]["duration_s"]}
    if key in USER_IDS:
        obj.update(missingSensors=missing, sourceStart=source_start)
    target = out_dir / "signals" / (key + ".js")
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix(".pending")
    with pending.open("w", encoding="ascii", newline="\n") as stream:
        for name, value in (("SHARK_ACCEL_BIAS", bias), ("SHARK_ACCEL_BIAS_HIST", bias_histogram(pipe, file, missing))):
            stream.write(f"window.{name}=window.{name}||{{}};window.{name}[{json.dumps(key)}]=")
            json.dump(value, stream, separators=(",", ":"), allow_nan=False)
            stream.write(";\n")
        stream.write("window.__sharkSamples(")
        json.dump(obj, stream, separators=(",", ":"), allow_nan=False)
        stream.write(");\n")
    pending.replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+", choices=sorted(RECORDINGS), help="Capture IDs to export")
    for selected in parser.parse_args().ids:
        print(export_for_viewer(selected, run_on_recording(selected, run_pipeline_r1_r4), HERE))
