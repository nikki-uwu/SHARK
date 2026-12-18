"""Offline slice-based proportions cross-check and blind recovery (ref_v5).

Reuses the production Kotlin ``UnifiedCalibrationSolver`` via
``tools/EtalonReplayRunner.java --calib-windows`` (no solver reimplementation).
Scans any ``.slimebin`` recording non-causally at ~10 Hz using 3D-mount-invariant
gravity tilt and round-trip vertical squat/bend excursions to harvest the top
high-diversity clean motion slices, solves them in parallel via Java, filters
collapsed/railed windows using solver excitation diagnostics, and aggregates via
robust per-bone median.

Two clean operating modes:
  - Mode A (Verify First): Canonical ``user_proportions.json`` is provided and
    NEVER mutated. Reports per-bone agreement, ``max_abs_diff_cm``, floor
    offset / ``floor_mismatch``, O_24 polarity faults, and an honest verdict:
      * ``VERIFIED_MATCH``
      * ``LOW_EXCITATION_SKIP``
      * ``MISMATCH_OR_BAD_FLOOR_FLAGGED``
  - Mode B (Blind Recovery): Canonical ``user_proportions.json`` is withheld.
    Recovers a complete 21-key ``boneOffsets`` dictionary directly compatible
    with ``offline_pose_reconstructor.py``, falling back honestly to
    ``.meta.json`` (or height-scaled defaults) when the recording genuinely
    lacks squat/bend excitation (flagged ``FALLBACK_META_LOW_EXCITATION`` /
    ``FALLBACK_DEFAULT_LOW_EXCITATION``).

Importable by ``offline_pose_reconstructor.py`` AND runnable as a standalone CLI.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

_THREAD_ENV_KEYS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
for _k in _THREAD_ENV_KEYS:
    os.environ.setdefault(_k, "1")


def _discover_repo_root() -> Path:
    """Locate the SHARK repo root."""
    here = Path(__file__).resolve()
    for anc in here.parents:
        if (anc / "etalon" / "user_proportions.json").is_file() and (anc / "tools" / "EtalonReplayRunner.java").is_file():
            return anc
    return here.parents[1]


THIS_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = _discover_repo_root()
PROD_TOOLS_DIR: Path = REPO_ROOT / "tools"
for _p in (str(THIS_DIR), str(PROD_TOOLS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.append(_p)

import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from check_user_proportions import (  # noqa: E402
    EYE_TO_FULL_RATIO,
    default_worker_count,
    ensure_etalon_runner_compiled,
    find_jdk_tools,
    load_etalon_proportions,
    resolve_slimevr_jar,
)
from read_highrate_rec import load_slimebin  # noqa: E402

# 21-key boneOffsets schema matching DEFAULT_FULL_OFFSETS in offline_pose_reconstructor.py
DEFAULT_FULL_OFFSETS: dict[str, float] = {
    "headShift": 0.14266,
    "neckLength": 0.07949,
    "upperChestLength": 0.19991,
    "chestLength": 0.19991,
    "chestOffset": 0.0,
    "waistLength": 0.18464,
    "hipLength": 0.041122817,
    "hipOffset": 0.0,
    "hipsWidth": 0.26,
    "upperLegLength": 0.41781,
    "lowerLegLength": 0.50828,
    "footLength": 0.05,
    "footShift": -0.05,
    "skeletonOffset": 0.0,
    "shouldersDistance": 0.10,
    "shouldersWidth": 0.35,
    "upperArmLength": 0.31701,
    "lowerArmLength": 0.29422,
    "handDistanceY": 0.035,
    "handDistanceZ": 0.13,
    "elbowOffset": 0.0,
}

VERIFY_REPORT_BONES: tuple[str, ...] = (
    "eyeHeight",
    "torsoTotal",
    "upperLegLength",
    "lowerLegLength",
    "hipsWidth",
    "upperArmLength",
    "lowerArmLength",
)

# Observable core bones checked against canonical in Mode A (hipsWidth is gamma=0 prior)
MODE_A_BODY_LIMITS_CM: dict[str, float] = {
    "eyeHeight": 4.5,
    "torsoTotal": 4.5,
    "upperLegLength": 4.0,
    "lowerLegLength": 4.5,
}
MODE_A_ARM_LIMITS_CM: dict[str, float] = {
    "upperArmLength": 4.5,
    "lowerArmLength": 4.0,
}

# Physical sanity bounds to detect railed/collapsed arm solves (cm)
ARM_UA_RANGE_CM: tuple[float, float] = (18.0, 41.0)
ARM_LA_RANGE_CM: tuple[float, float] = (18.0, 39.5)  # 44.0 cm is solver upper clamp
ARM_RMS_MAX_CM: float = 4.5

# Core body slots required for calibration: HIP(0), CHEST(2), L_TH(3), R_TH(4), L_SH(5), R_SH(6)
CORE_IMU_SLOTS: tuple[int, ...] = (0, 2, 3, 4, 5, 6)


def _r(val: float | None, digits: int = 3) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    out = round(f, digits)
    return 0.0 if out == 0.0 else out


def _quat_ok(q_xyzw: np.ndarray) -> np.ndarray:
    """Return boolean mask of finite, non-zero-norm quaternions along last axis."""
    q = np.asarray(q_xyzw, dtype=np.float64)
    return np.all(np.isfinite(q), axis=-1) & (np.sum(q * q, axis=-1) > 1e-12)


def _sanitize_quats(q_xyzw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Replace non-finite or zero-norm quaternions with identity [0, 0, 0, 1]."""
    q = np.asarray(q_xyzw, dtype=np.float64)
    ok = _quat_ok(q)
    if np.all(ok):
        return q, ok
    q_clean = q.copy()
    q_clean[~ok] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q_clean, ok


def _g_in_sensor(q_xyzw: np.ndarray) -> np.ndarray:
    """Return world up [0, 1, 0] expressed in each sensor's local frame (mount-invariant)."""
    x = q_xyzw[..., 0]
    y = q_xyzw[..., 1]
    z = q_xyzw[..., 2]
    w = q_xyzw[..., 3]
    gx = 2.0 * (x * y + w * z)
    gy = 1.0 - 2.0 * (x * x + z * z)
    gz = 2.0 * (y * z - w * x)
    v = np.stack([gx, gy, gz], axis=-1).astype(np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def _quat_ang_speed(q_xyzw: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """Compute unsigned angular speed (rad/s) between consecutive xyzw quaternions."""
    dots = np.abs(np.sum(q_xyzw[:-1].astype(np.float64) * q_xyzw[1:].astype(np.float64), axis=-1))
    ang = 2.0 * np.arccos(np.clip(dots, 0.0, 1.0))
    denom = np.maximum(dt[:, None] if ang.ndim == 2 else dt, 1e-4)
    return ang / denom


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open [start, end) index runs where boolean mask is True."""
    if len(mask) == 0:
        return []
    m = np.asarray(mask, dtype=np.int8)
    edges = np.where(np.diff(np.concatenate(([0], m, [0]))) != 0)[0]
    return [(int(edges[i]), int(edges[i + 1])) for i in range(0, len(edges), 2)]


def _dilate_mask(mask: np.ndarray, ts: np.ndarray, pad_s: float) -> np.ndarray:
    """Dilate a boolean mask by +/- pad_s seconds."""
    if pad_s <= 0.0 or not np.any(mask):
        return mask.copy()
    out = mask.copy()
    for a, b in _contiguous_runs(mask):
        t0 = float(ts[a]) - pad_s
        t1 = float(ts[b - 1]) + pad_s
        lo = int(np.searchsorted(ts, t0, side="left"))
        hi = int(np.searchsorted(ts, t1, side="right"))
        out[lo:hi] = True
    return out


def _wrap_deg(a: np.ndarray | float) -> np.ndarray | float:
    return (a + 180.0) % 360.0 - 180.0


def _world_yaw_step_deg(R0: np.ndarray, R1: np.ndarray) -> np.ndarray:
    """Mount-invariant world-Y heading change of dR = R1 @ R0^T (right-side M cancels)."""
    c = np.sum(R1[..., 0, :] * R0[..., 0, :], axis=-1) + np.sum(R1[..., 2, :] * R0[..., 2, :], axis=-1)
    s = np.sum(R1[..., 0, :] * R0[..., 2, :], axis=-1) - np.sum(R1[..., 2, :] * R0[..., 0, :], axis=-1)
    return np.degrees(np.arctan2(s, c))


def _normalize_exclude_intervals(
    exclude_intervals: Sequence[tuple[float, float]] | None = None,
    strap_shift_events: Sequence[Mapping[str, Any]] | None = None,
    default_event_pad_s: float = 3.0,
) -> list[tuple[float, float]]:
    """Extract (t0, t1) exclusion intervals from explicit intervals and/or strap_shift_events."""
    out: list[tuple[float, float]] = []
    if exclude_intervals:
        for iv in exclude_intervals:
            if iv is not None and len(iv) >= 2:
                a, b = float(iv[0]), float(iv[1])
                if math.isfinite(a) and math.isfinite(b):
                    out.append((min(a, b), max(a, b)))
    if strap_shift_events:
        for ev in strap_shift_events:
            if not isinstance(ev, Mapping):
                continue
            win = ev.get("window")
            if isinstance(win, (list, tuple)) and len(win) >= 2:
                a, b = float(win[0]), float(win[1])
                if math.isfinite(a) and math.isfinite(b):
                    out.append((min(a, b), max(a, b)))
                continue
            if "start_s" in ev and "end_s" in ev:
                a, b = float(ev["start_s"]), float(ev["end_s"])
                if math.isfinite(a) and math.isfinite(b):
                    out.append((min(a, b), max(a, b)))
                continue
            if "t_s" in ev:
                tm = float(ev["t_s"])
                if math.isfinite(tm):
                    out.append((tm - default_event_pad_s, tm + default_event_pad_s))
    return out


def _detect_strap_spin_intervals(
    ts: np.ndarray,
    imu_q: np.ndarray,
    valid: np.ndarray,
    g_all: np.ndarray,
    g_stand: np.ndarray,
    w_body: np.ndarray,
    *,
    yaw_step_thresh_deg: float = 30.0,
    bin_s: float = 3.0,
) -> list[dict[str, Any]]:
    """3D-mount-invariant self-detector for mid-session strap spins.

    Uses right-mount-invariant relative world-yaw increments R(t) @ R(t0)^T across
    coupled anatomical pairs (L_TH-L_SH, R_TH-R_SH, HIP-CHEST) on upright calm bins
    so harvested calibration slices never span a physical mid-session strap spin.
    """
    core_q_ok = np.all(_quat_ok(imu_q[:, CORE_IMU_SLOTS]), axis=1)
    g_core_ok = np.all(np.isfinite(g_all[:, CORE_IMU_SLOTS]), axis=(1, 2)) & np.all(np.isfinite(g_stand[list(CORE_IMU_SLOTS)]))
    dot_all = np.sum(g_all * g_stand[None, :, :], axis=-1)
    tilt = np.degrees(np.arccos(np.clip(np.where(np.isfinite(dot_all), dot_all, 0.0), -1.0, 1.0)))
    up_all6 = valid & core_q_ok & g_core_ok & (np.max(tilt[:, CORE_IMU_SLOTS], axis=1) < 20.0) & np.isfinite(w_body) & (w_body < 1.2)
    idx_u = np.flatnonzero(up_all6)
    raw_evs: list[dict[str, Any]] = []

    if len(idx_u) >= 20:
        R_u = np.zeros((len(idx_u), len(CORE_IMU_SLOTS), 3, 3), dtype=np.float64)
        for ci, k in enumerate(CORE_IMU_SLOTS):
            R_u[:, ci] = Rotation.from_quat(imu_q[idx_u, k]).as_matrix()
        dy0 = _world_yaw_step_deg(R_u[0:1], R_u)
        tu = ts[idx_u]
        # CORE_IMU_SLOTS = (0:HIP, 2:CHEST, 3:L_TH, 4:R_TH, 5:L_SH, 6:R_SH)
        pair_sigs = {
            "L_TH-L_SH": _wrap_deg(dy0[:, 2] - dy0[:, 4]),
            "R_TH-R_SH": _wrap_deg(dy0[:, 3] - dy0[:, 5]),
            "HIP-CHEST": _wrap_deg(dy0[:, 0] - dy0[:, 1]),
        }
        bins = np.floor(tu / bin_s).astype(np.int64)
        ubins = np.unique(bins)
        b_t0: list[float] = []
        b_t1: list[float] = []
        b_tm: list[float] = []
        b_sigs: dict[str, list[float]] = {pn: [] for pn in pair_sigs}
        for b in ubins:
            m = bins == b
            if int(np.sum(m)) >= 4:
                b_t0.append(float(tu[m][0]))
                b_t1.append(float(tu[m][-1]))
                b_tm.append(float(np.median(tu[m])))
                for pn, arr in pair_sigs.items():
                    rad = np.radians(arr[m])
                    ang = float(np.degrees(np.arctan2(np.median(np.sin(rad)), np.median(np.cos(rad)))))
                    b_sigs[pn].append(ang)

        n_b = len(b_tm)
        if n_b >= 2:
            for pn, vals in b_sigs.items():
                v = np.asarray(vals, dtype=np.float64)
                for j in range(1, n_b):
                    # 1-step adjacent bin jump: bracket full [b_t0[j-1], b_t1[j]] so in-bin spins are excluded
                    d1 = float(_wrap_deg(v[j] - v[j - 1]))
                    if abs(d1) >= yaw_step_thresh_deg and (b_tm[j] - b_tm[j - 1]) <= 35.0:
                        raw_evs.append(
                            {
                                "t0": _r(b_t0[j - 1], 2),
                                "t1": _r(b_t1[j], 2),
                                "kind": f"yaw_spin_{pn}",
                                "step_deg": _r(abs(d1), 1),
                            }
                        )
                        continue
                    # 2-step monotonic jump when a spin straddles one bin boundary
                    if j >= 2 and (b_tm[j] - b_tm[j - 2]) <= 20.0:
                        d2 = float(_wrap_deg(v[j] - v[j - 2]))
                        da = float(_wrap_deg(v[j - 1] - v[j - 2]))
                        db = float(_wrap_deg(v[j] - v[j - 1]))
                        if (
                            abs(d2) >= yaw_step_thresh_deg
                            and abs(da) >= 10.0
                            and abs(db) >= 10.0
                            and (da * db > 0.0)
                        ):
                            raw_evs.append(
                                {
                                    "t0": _r(b_t0[j - 2], 2),
                                    "t1": _r(b_t1[j], 2),
                                    "kind": f"yaw_spin_{pn}",
                                    "step_deg": _r(abs(d2), 1),
                                }
                            )

    if not raw_evs:
        return []
    raw_evs.sort(key=lambda e: (str(e["kind"]), float(e["t0"])))
    merged: list[dict[str, Any]] = [dict(raw_evs[0])]
    for ev in raw_evs[1:]:
        if float(ev["t0"]) <= float(merged[-1]["t1"]) + 2.0 and ev["kind"] == merged[-1]["kind"]:
            merged[-1]["t1"] = _r(max(float(merged[-1]["t1"]), float(ev["t1"])), 2)
            merged[-1]["step_deg"] = _r(max(float(merged[-1]["step_deg"]), float(ev["step_deg"])), 1)
        else:
            merged.append(dict(ev))
    merged.sort(key=lambda e: float(e["t0"]))
    return merged


def harvest_calibration_slices(
    rec_data: Mapping[str, Any],
    *,
    quality_mask: np.ndarray | None = None,
    exclude_intervals: Sequence[tuple[float, float]] | None = None,
    strap_shift_events: Sequence[Mapping[str, Any]] | None = None,
    auto_detect_strap_spins: bool = True,
    max_slices: int = 3,
    min_window_s: float = 35.0,
    target_window_s: float = 150.0,
    max_window_s: float = 210.0,
    scan_hz: float = 10.0,
) -> dict[str, Any]:
    """Scan a full .slimebin recording at ~10 Hz and harvest top calibration slices.

    Uses 3D-mount-invariant gravity tilt and round-trip vertical squat/bend
    excursions to separate genuine planted-foot squats/bends from walking-only,
    sitting, kneeling, lying, stairs, paused, or off-head segments.
    """
    t_s = np.asarray(rec_data["t_s"], dtype=np.float64)
    n = len(t_s)
    if n < 20:
        return {
            "duration_s": 0.0,
            "has_9t_arms": False,
            "has_hands": False,
            "h_stand_m": 0.0,
            "bouts_all": [],
            "bouts_qualified": [],
            "slices": [],
            "excitation_ok": False,
            "reason": "recording too short (< 20 frames)",
        }

    dur = float(t_s[-1] - t_s[0])
    eff_hz = (n - 1) / max(dur, 1e-3)
    step = max(1, int(round(eff_hz / max(scan_hz, 2.0))))

    ts = t_s[::step]
    m_len = len(ts)
    dt = np.diff(ts)
    hmd_p = np.asarray(rec_data["native_pos"][::step, 0], dtype=np.float64)
    hmd_y = hmd_p[:, 1]
    hmd_q = np.asarray(rec_data["native_rot"][::step, 0], dtype=np.float64)
    lh_p = np.asarray(rec_data["native_pos"][::step, 1], dtype=np.float64)
    rh_p = np.asarray(rec_data["native_pos"][::step, 2], dtype=np.float64)
    nat_c = np.asarray(rec_data["native_connected"][::step], dtype=bool)
    imu_q = np.asarray(rec_data["imu_raw_rot"][::step], dtype=np.float64)
    imu_c = np.asarray(rec_data["imu_connected"][::step], dtype=bool)
    pause = np.asarray(rec_data["pause_tracking"][::step], dtype=bool)

    if quality_mask is not None:
        qm = np.asarray(quality_mask, dtype=bool)
        if len(qm) == n:
            q_ok = qm[::step]
        elif len(qm) == m_len:
            q_ok = qm
        else:
            q_ok = np.ones(m_len, dtype=bool)
    else:
        q_ok = np.ones(m_len, dtype=bool)

    hmd_p_ok = np.all(np.isfinite(hmd_p), axis=-1)
    hmd_q_clean, hmd_q_ok = _sanitize_quats(hmd_q)
    imu_q_clean, imu_q_ok = _sanitize_quats(imu_q)
    core_conn = np.all(imu_c[:, CORE_IMU_SLOTS], axis=1) & np.all(imu_q_ok[:, CORE_IMU_SLOTS], axis=1)
    valid = nat_c[:, 0] & (~pause) & core_conn & q_ok & hmd_p_ok & hmd_q_ok & (hmd_y > 0.30)

    has_9t_arms = bool(np.mean(imu_c[:, 7] & imu_c[:, 8]) > 0.5)
    has_hands = bool(np.mean(nat_c[:, 1] & nat_c[:, 2]) > 0.5)

    if int(np.sum(valid)) < 20:
        return {
            "duration_s": _r(dur, 2),
            "has_9t_arms": has_9t_arms,
            "has_hands": has_hands,
            "h_stand_m": 0.0,
            "bouts_all": [],
            "bouts_qualified": [],
            "slices": [],
            "excitation_ok": False,
            "reason": "insufficient valid connected frames",
        }

    g_hmd = _g_in_sensor(hmd_q_clean)
    g_all = _g_in_sensor(imu_q_clean)  # (M, 9, 3)

    hmd_up = valid & (g_hmd[:, 1] > 0.65)
    if int(np.sum(hmd_up)) >= 15:
        h_stand = float(np.percentile(hmd_y[hmd_up], 95))
    else:
        h_stand = float(np.percentile(hmd_y[valid], 95))
    h_drop = h_stand - hmd_y

    hmd_spd = np.zeros(m_len, dtype=np.float64)
    hmd_step_ok = hmd_p_ok[:-1] & hmd_p_ok[1:]
    dp_hmd = np.where(hmd_step_ok[:, None], np.diff(np.where(hmd_p_ok[:, None], hmd_p, 0.0), axis=0), 0.0)
    hmd_spd[1:] = np.linalg.norm(dp_hmd, axis=-1) / np.maximum(dt, 1e-4)
    w_imu = np.zeros((m_len, 9), dtype=np.float64)
    w_imu[1:] = _quat_ang_speed(imu_q_clean, dt)
    w_body = np.median(w_imu[:, CORE_IMU_SLOTS], axis=1)

    # Calm upright standing frames for global posture screening
    stand_calm = hmd_up & (np.abs(h_drop) < 0.10) & (hmd_spd < 0.30) & (w_body < 1.0)
    if int(np.sum(stand_calm)) < 10:
        stand_calm = hmd_up & (np.abs(h_drop) < 0.15)
    if int(np.sum(stand_calm)) < 5:
        return {
            "duration_s": _r(dur, 2),
            "has_9t_arms": has_9t_arms,
            "has_hands": has_hands,
            "h_stand_m": _r(h_stand, 4),
            "bouts_all": [],
            "bouts_qualified": [],
            "slices": [],
            "excitation_ok": False,
            "reason": "no upright standing anchor frames found",
        }

    # Compute per-slot calm standing gravity over connected finite samples only
    g_stand = np.zeros((9, 3), dtype=np.float64)
    g_stand[:, 1] = 1.0
    for k in range(9):
        mk = stand_calm & imu_c[:, k] & imu_q_ok[:, k] & np.all(np.isfinite(g_all[:, k]), axis=-1)
        if np.any(mk):
            v = np.median(g_all[mk, k], axis=0)
            nv = float(np.linalg.norm(v))
            if math.isfinite(nv) and nv > 1e-9:
                g_stand[k] = v / nv
    tilt_global = np.degrees(np.arccos(np.clip(np.sum(g_all * g_stand[None, :, :], axis=-1), -1.0, 1.0)))

    t_ch = tilt_global[:, 2]
    t_lth = tilt_global[:, 3]
    t_rth = tilt_global[:, 4]
    t_th_mean = 0.5 * (t_lth + t_rth)
    t_th_min = np.minimum(t_lth, t_rth)
    t_sh_mean = 0.5 * (tilt_global[:, 5] + tilt_global[:, 6])

    # Build contamination mask: exclude non-standing regimes (sitting, kneeling, lying, stairs, drops)
    bad = ~valid

    # 1) Sustained low-height dwell (> 16 s below upright without returning -> sitting/lying/kneeling/stairs)
    low_height = valid & (h_drop > 0.22)
    for a, b in _contiguous_runs(low_height):
        if (ts[b - 1] - ts[a]) > 16.0:
            bad[a:b] = True

    # 2) Kneeling (shins near horizontal while thighs relatively upright) or extreme shin horizontal
    kneel_mask = valid & ((t_sh_mean > 62.0) & (t_th_mean < 60.0) | (t_sh_mean > 72.0))
    bad |= kneel_mask

    # 3) Chair-sit / lying posture (thighs > 95 deg or sustained thighs > 72 deg with upright chest)
    sit_lie_mask = valid & ((t_th_min > 95.0) | ((h_drop > 0.30) & (t_th_mean > 78.0) & (t_ch < 25.0)))
    bad |= sit_lie_mask

    # 4) Stairs / playspace floor drop (large HMD drop with nearly upright torso and legs)
    # On flat ground, ch<22 & th<25 & sh<20 yields <= 10.9 cm vertical drop; >= 20 cm sustained is a floor step/stair.
    step_down_raw = valid & (h_drop > 0.20) & (t_ch < 22.0) & (t_th_mean < 25.0) & (t_sh_mean < 20.0)
    step_down_mask = np.zeros(m_len, dtype=bool)
    for a, b in _contiguous_runs(step_down_raw):
        if (ts[b - 1] - ts[a]) >= 1.5:
            step_down_mask[a:b] = True

    stairs_mask = (
        step_down_mask
        | (
            valid
            & (
                ((h_drop > 0.35) & (t_ch < 28.0) & (t_th_mean < 42.0) & (t_sh_mean < 55.0))
                | ((h_drop > 0.85) & (t_ch < 50.0) & (t_th_mean < 55.0))
            )
        )
    )
    bad |= stairs_mask

    # 5) Physical strap-spin / strap-slip exclusion (explicit caller events + built-in 3D-mount-invariant self-detector)
    detected_spins: list[dict[str, Any]] = []
    if auto_detect_strap_spins:
        detected_spins = _detect_strap_spin_intervals(ts, imu_q, valid, g_all, g_stand, w_body)
    explicit_excl = _normalize_exclude_intervals(exclude_intervals, strap_shift_events)
    all_spin_excl: list[tuple[float, float]] = list(explicit_excl) + [
        (float(ev["t0"]), float(ev["t1"])) for ev in detected_spins
    ]
    for ex0, ex1 in all_spin_excl:
        bad |= (ts >= ex0) & (ts <= ex1)

    # Dilate bad regions slightly to avoid cutting right across sit/kneel/spin transitions
    bad_dilated = _dilate_mask(bad, ts, pad_s=2.0)

    # Detect round-trip squat/bend bouts anchored to upright standing on both sides
    upright = hmd_up & (np.abs(h_drop) < 0.14) & (~bad)
    excursion_mask = valid & (~bad) & (h_drop >= 0.14)

    bouts_all: list[dict[str, Any]] = []
    bouts_qualified: list[dict[str, Any]] = []

    for a, b in _contiguous_runs(excursion_mask):
        bt0 = float(ts[a])
        bt1 = float(ts[b - 1])
        bdur = bt1 - bt0
        if bdur < 0.5 or bdur > 16.0:
            continue

        pre = (ts >= bt0 - 5.0) & (ts < bt0) & upright
        post = (ts > bt1) & (ts <= bt1 + 5.0) & upright
        if int(np.sum(pre)) < 3 or int(np.sum(post)) < 3:
            continue

        h_pre = float(np.median(hmd_y[pre]))
        h_post = float(np.median(hmd_y[post]))
        h_loc = 0.5 * (h_pre + h_post)
        if abs(h_pre - h_post) > 0.15 or (h_stand - h_loc) > 0.20:
            continue

        loc_drop = h_loc - hmd_y[a:b]
        pk = int(np.argmax(loc_drop))
        max_drop = float(loc_drop[pk])
        if max_drop < 0.22:
            continue

        # Local upright gravity reference -> immune to mid-session strap shifts AND 3D mounting
        ref_m = pre | post
        g_ref = np.median(g_all[ref_m], axis=0)
        g_ref /= np.maximum(np.linalg.norm(g_ref, axis=-1, keepdims=True), 1e-9)
        tilt = np.degrees(np.arccos(np.clip(np.sum(g_all[a:b] * g_ref[None, :, :], axis=-1), -1.0, 1.0)))

        ch_max = float(np.max(tilt[:, 2]))
        ch_pk = float(tilt[pk, 2])
        th_sym_max = float(np.max(np.minimum(tilt[:, 3], tilt[:, 4])))
        th_l_pk = float(tilt[pk, 3])
        th_r_pk = float(tilt[pk, 4])
        th_asym_pk = abs(th_l_pk - th_r_pk)
        sh_max = float(np.max(0.5 * (tilt[:, 5] + tilt[:, 6])))

        qualified = (
            max_drop >= 0.36
            and th_sym_max >= 32.0
            and th_sym_max <= 95.0
            and sh_max <= 58.0
            and (ch_max >= 28.0 or th_sym_max >= 45.0)
            and th_asym_pk <= 38.0
        )

        # Smooth quality score for ranking bouts
        drop_term = min(1.0, max(0.0, (max_drop - 0.30) / 0.45))
        th_term = min(1.0, max(0.0, (th_sym_max - 25.0) / 40.0))
        ch_term = min(1.0, max(0.0, (ch_max - 20.0) / 50.0))
        sh_term = min(1.0, max(0.0, sh_max / 30.0))
        bout_score = drop_term * (0.45 * th_term + 0.35 * ch_term + 0.20 * sh_term)

        rec_b = {
            "t0": _r(bt0, 2),
            "t1": _r(bt1, 2),
            "dur_s": _r(bdur, 2),
            "max_drop_m": _r(max_drop, 3),
            "ch_max_deg": _r(ch_max, 1),
            "ch_pk_deg": _r(ch_pk, 1),
            "th_sym_max_deg": _r(th_sym_max, 1),
            "th_asym_pk_deg": _r(th_asym_pk, 1),
            "sh_max_deg": _r(sh_max, 1),
            "qualified": bool(qualified),
            "score": _r(bout_score, 3),
        }
        bouts_all.append(rec_b)
        if qualified:
            bouts_qualified.append(rec_b)

    if not bouts_qualified:
        max_d = max((b["max_drop_m"] for b in bouts_all), default=0.0)
        max_th = max((b["th_sym_max_deg"] for b in bouts_all), default=0.0)
        return {
            "duration_s": _r(dur, 2),
            "has_9t_arms": has_9t_arms,
            "has_hands": has_hands,
            "h_stand_m": _r(h_stand, 4),
            "bouts_all": bouts_all,
            "bouts_qualified": [],
            "slices": [],
            "detected_strap_spins": detected_spins,
            "excluded_intervals": [[_r(a, 2), _r(b, 2)] for a, b in all_spin_excl],
            "excitation_ok": False,
            "reason": (
                f"no qualifying bilateral standing squat/bend excursions "
                f"(candidate_bouts={len(bouts_all)}, max_drop={max_d:.2f}m, max_th_sym={max_th:.1f}deg)"
            ),
        }

    # Find clean (non-bad_dilated) and raw (~bad) contiguous intervals
    ts_lo = float(ts[0])
    ts_hi = float(ts[-1])
    clean_runs = _contiguous_runs(~bad_dilated)
    clean_runs_raw = _contiguous_runs(~bad)

    def _enclosing_clean(t_lo: float, t_hi: float) -> tuple[float, float] | None:
        for ra, rb in clean_runs:
            r0 = max(ts_lo, float(ts[ra]))
            r1 = min(ts_hi, float(ts[rb - 1]))
            if r0 <= t_lo + 2.5 and r1 >= t_hi - 2.5:
                return r0, r1
        # Fall back at most to un-dilated ~bad run; drop bout if no clean run encloses it
        for ra, rb in clean_runs_raw:
            r0 = max(ts_lo, float(ts[ra]))
            r1 = min(ts_hi, float(ts[rb - 1]))
            if r0 <= t_lo + 0.5 and r1 >= t_hi - 0.5:
                return r0, r1
        return None

    # Cluster qualified bouts that share the same clean interval and are <= 85 s apart
    clusters: list[dict[str, Any]] = []
    for b in bouts_qualified:
        enc = _enclosing_clean(float(b["t0"]), float(b["t1"]))
        if enc is None:
            continue
        c_lo, c_hi = enc
        if (
            clusters
            and abs(clusters[-1]["clean_lo"] - c_lo) < 1e-3
            and abs(clusters[-1]["clean_hi"] - c_hi) < 1e-3
            and (float(b["t0"]) - clusters[-1]["bout_t1"]) <= 85.0
            and (float(b["t1"]) - clusters[-1]["bout_t0"]) <= max_window_s - 20.0
        ):
            clusters[-1]["bouts"].append(b)
            clusters[-1]["bout_t1"] = float(b["t1"])
        else:
            clusters.append(
                {
                    "clean_lo": c_lo,
                    "clean_hi": c_hi,
                    "bout_t0": float(b["t0"]),
                    "bout_t1": float(b["t1"]),
                    "bouts": [b],
                }
            )

    # Precompute arm excitation signal (when 9T + hands present)
    if has_9t_arms and has_hands:
        lh_rel = np.linalg.norm(lh_p - hmd_p, axis=1)
        rh_rel = np.linalg.norm(rh_p - hmd_p, axis=1)
        ua_tilt_l = tilt_global[:, 7]
        ua_tilt_r = tilt_global[:, 8]
    else:
        lh_rel = rh_rel = ua_tilt_l = ua_tilt_r = None

    # Expand each cluster inside its clean interval into a balanced calibration slice
    candidates: list[dict[str, Any]] = []
    for cl in clusters:
        c_lo = cl["clean_lo"]
        c_hi = cl["clean_hi"]
        bt0 = cl["bout_t0"]
        bt1 = cl["bout_t1"]

        # Clamp span inside clean interval
        w0 = max(c_lo, bt0)
        w1 = min(c_hi, bt1)
        clean_avail = c_hi - c_lo

        # Determine desired window length: include rich upright walking + arm motion while <= max_window_s
        desired = min(max_window_s, max(target_window_s, (w1 - w0) + 40.0))
        if clean_avail <= desired:
            w0, w1 = c_lo, c_hi
        else:
            # Center expansion around bout cluster, shifting to stay inside [c_lo, c_hi]
            pad_needed = desired - (w1 - w0)
            left_avail = w0 - c_lo
            right_avail = c_hi - w1
            add_left = min(left_avail, 0.5 * pad_needed)
            add_right = min(right_avail, pad_needed - add_left)
            if add_left + add_right < pad_needed:
                rem = pad_needed - (add_left + add_right)
                add_left = min(left_avail, add_left + rem)
                rem2 = pad_needed - (add_left + add_right)
                add_right = min(right_avail, add_right + rem2)
            w0 = w0 - add_left
            w1 = w1 + add_right

        # Hard cap to max_window_s (well below PhysicsProportionsCalibrator 300 s auto-stop)
        if (w1 - w0) > max_window_s:
            mid = 0.5 * (bt0 + bt1)
            w0 = max(c_lo, mid - 0.5 * max_window_s)
            w1 = min(c_hi, w0 + max_window_s)
            w0 = max(c_lo, w1 - max_window_s)
        w0 = max(ts_lo, w0)
        w1 = min(ts_hi, w1)

        w_dur = w1 - w0
        if w_dur < min_window_s:
            # Allow slightly shorter slice only if recording/clean interval itself is short (>= 18 s)
            if w_dur < 18.0:
                continue

        wm = (ts >= w0) & (ts <= w1) & valid
        if int(np.sum(wm)) < 30:
            continue

        stand_s = float(np.sum(stand_calm[wm])) / max(scan_hz, 1.0)
        stand_frac = float(np.mean(upright[wm]))
        bad_frac = float(np.mean(bad[(ts >= w0) & (ts <= w1)]))
        if bad_frac > 0.15:
            continue
        th_diff_p90 = float(np.percentile(np.abs(t_lth[wm] - t_rth[wm]), 90))
        sh_p90 = float(np.percentile(t_sh_mean[wm], 90))
        w_active_frac = float(np.mean(w_body[wm] > 0.35))

        max_bout_drop = max(float(b["max_drop_m"]) for b in cl["bouts"])
        max_bout_ch = max(float(b["ch_max_deg"]) for b in cl["bouts"])
        max_bout_th = max(float(b["th_sym_max_deg"]) for b in cl["bouts"])
        bout_score_sum = sum(float(b["score"]) for b in cl["bouts"])

        # Arm excitation score (only meaningful on 9T + hands with connected finite samples)
        arm_score = 0.0
        arm_ua_p90 = 0.0
        arm_hand_span_m = 0.0
        if lh_rel is not None and rh_rel is not None and ua_tilt_l is not None and ua_tilt_r is not None:
            wm_ua = (
                wm
                & imu_c[:, 7]
                & imu_c[:, 8]
                & imu_q_ok[:, 7]
                & imu_q_ok[:, 8]
                & np.isfinite(ua_tilt_l)
                & np.isfinite(ua_tilt_r)
            )
            wm_h = wm & nat_c[:, 1] & nat_c[:, 2] & np.isfinite(lh_rel) & np.isfinite(rh_rel)
            if int(np.sum(wm_ua)) >= 10:
                v_ua = 0.5 * (
                    float(np.percentile(ua_tilt_l[wm_ua], 90)) + float(np.percentile(ua_tilt_r[wm_ua], 90))
                )
                if math.isfinite(v_ua):
                    arm_ua_p90 = v_ua
            if int(np.sum(wm_h)) >= 10:
                l_span = float(np.percentile(lh_rel[wm_h], 95) - np.percentile(lh_rel[wm_h], 5))
                r_span = float(np.percentile(rh_rel[wm_h], 95) - np.percentile(rh_rel[wm_h], 5))
                v_h = 0.5 * (l_span + r_span)
                if math.isfinite(v_h):
                    arm_hand_span_m = v_h
            if math.isfinite(arm_ua_p90) and math.isfinite(arm_hand_span_m):
                arm_score = min(1.0, max(0.0, arm_ua_p90) / 45.0) * 0.5 + min(1.0, max(0.0, arm_hand_span_m) / 0.25) * 0.5

        # Composite balanced diversity score
        anchor_score = min(1.0, stand_s / 6.0) * (1.0 if stand_frac >= 0.08 else stand_frac / 0.08)
        squat_score = min(1.5, bout_score_sum) / 1.5
        walk_score = min(1.0, th_diff_p90 / 30.0) * 0.5 + min(1.0, sh_p90 / 22.0) * 0.3 + min(1.0, w_active_frac / 0.4) * 0.2
        clean_score = max(0.0, 1.0 - 4.0 * bad_frac)

        if has_9t_arms and has_hands:
            total_score = clean_score * (0.20 * anchor_score + 0.45 * squat_score + 0.20 * walk_score + 0.15 * arm_score)
        else:
            total_score = clean_score * (0.25 * anchor_score + 0.55 * squat_score + 0.20 * walk_score)
        if not math.isfinite(total_score) or total_score <= 0.0:
            continue

        candidates.append(
            {
                "t0": _r(w0, 2),
                "t1": _r(w1, 2),
                "dur_s": _r(w_dur, 2),
                "n_bouts": len(cl["bouts"]),
                "max_drop_m": _r(max_bout_drop, 3),
                "max_ch_deg": _r(max_bout_ch, 1),
                "max_th_sym_deg": _r(max_bout_th, 1),
                "stand_s": _r(stand_s, 1),
                "stand_frac": _r(stand_frac, 3),
                "bad_frac": _r(bad_frac, 3),
                "th_diff_p90_deg": _r(th_diff_p90, 1),
                "arm_ua_p90_deg": _r(arm_ua_p90, 1),
                "arm_hand_span_m": _r(arm_hand_span_m, 3),
                "score": _r(total_score, 4),
            }
        )

    # Sort descending by score and apply non-maximum suppression (< 25% overlap)
    candidates.sort(key=lambda c: float(c["score"]), reverse=True)
    selected: list[dict[str, Any]] = []
    for cand in candidates:
        ct0 = float(cand["t0"])
        ct1 = float(cand["t1"])
        cdur = max(1e-3, ct1 - ct0)
        overlaps = False
        for prev in selected:
            pt0 = float(prev["t0"])
            pt1 = float(prev["t1"])
            ov = max(0.0, min(ct1, pt1) - max(ct0, pt0))
            if ov / min(cdur, max(1e-3, pt1 - pt0)) > 0.25:
                overlaps = True
                break
        if not overlaps:
            selected.append(cand)
            if len(selected) >= max(1, int(max_slices)):
                break

    selected.sort(key=lambda c: float(c["t0"]))
    return {
        "duration_s": _r(dur, 2),
        "has_9t_arms": has_9t_arms,
        "has_hands": has_hands,
        "h_stand_m": _r(h_stand, 4),
        "bouts_all": bouts_all,
        "bouts_qualified": bouts_qualified,
        "slices": selected,
        "detected_strap_spins": detected_spins,
        "excluded_intervals": [[_r(a, 2), _r(b, 2)] for a, b in all_spin_excl],
        "excitation_ok": len(selected) > 0,
        "reason": "ok" if selected else "no clean candidate window around qualified bouts",
    }


def solve_windows_via_java(
    jobs: Sequence[Mapping[str, Any]],
    *,
    max_workers: int | None = None,
    repo_root: Path | None = None,
    jar_path: Path | None = None,
    tmp_root: Path | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Run production Kotlin UnifiedCalibrationSolver in parallel via EtalonReplayRunner --calib-windows."""
    if not jobs:
        return [], "none"
    root = REPO_ROOT if repo_root is None else Path(repo_root)
    jar = resolve_slimevr_jar(root, jar_override=jar_path)
    javac_bin, java_bin = find_jdk_tools(root)
    runner_java = root / "tools" / "EtalonReplayRunner.java"

    class_cache_dir = root / "processing_cache" / "java_class_cache" / "etalon"
    ensure_etalon_runner_compiled(runner_java, jar, class_cache_dir, javac_bin)

    auto_cap = default_worker_count()
    eff_workers = (
        max(1, min(int(max_workers), auto_cap, len(jobs)))
        if max_workers is not None
        else max(1, min(auto_cap, len(jobs)))
    )

    if tmp_root is None:
        tmp_parent = root / "processing_cache" / "calib_windows_tmp"
    else:
        tmp_parent = Path(tmp_root)
    tmp_parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="opc_", dir=str(tmp_parent)) as td:
        td_path = Path(td)
        manifest_path = td_path / "manifest.json"
        out_path = td_path / "out.json"
        manifest = {
            "max_workers": int(eff_workers),
            "windows": [
                {
                    "user": str(j.get("user", "unknown")),
                    "label": str(j["label"]),
                    "path": str(j["path"]),
                    "t0": float(j["t0"]),
                    "t1": float(j["t1"]),
                    "stride": int(j.get("stride", 1)),
                    "include_hands": bool(j.get("include_hands", True)),
                    "y_floor_hint_m": float(j.get("y_floor_hint_m", 0.0)),
                }
                for j in jobs
            ],
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="ascii")

        cp = f"{class_cache_dir}{os.pathsep}{jar}"
        cmd: list[str] = [
            str(java_bin),
            "-Xmx2G",
            "-cp",
            cp,
            "EtalonReplayRunner",
            "--calib-windows",
            str(manifest_path),
            "--out",
            str(out_path),
        ]
        if (
            sys.platform.startswith("linux")
            and platform.machine().lower() in ("aarch64", "arm64")
            and (os.cpu_count() or 0) == 20
            and shutil.which("taskset")
        ):
            cmd = ["taskset", "-c", "1-9,11-19"] + cmd

        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0 or not out_path.is_file():
            raise RuntimeError(
                f"EtalonReplayRunner --calib-windows failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        return list(payload.get("results", [])), str(payload.get("server_version", "unknown"))


def _is_valid_body_slice(res: Mapping[str, Any]) -> tuple[bool, str]:
    """Filter out collapsed / under-excited Java solver slices using physical diagnostics."""
    if not bool(res.get("solved", False)):
        return False, f"unsolved ({res.get('message', '')})"
    bones = res.get("bones_cm") or {}
    gamma = res.get("bone_gamma") or {}
    eye = float(res.get("eye_height_cm", 0.0))
    ul = float(bones.get("upperLegLength", 0.0))
    ll = float(bones.get("lowerLegLength", 0.0))
    ul_g = float(gamma.get("upperLegLength", 0.0))
    ll_g = float(gamma.get("lowerLegLength", 0.0))
    fl_mis = bool(res.get("floor_mismatch_detected", False))

    if not (100.0 <= eye <= 220.0):
        return False, f"eyeHeight out of range ({eye:.1f} cm)"
    if not (22.0 <= ul <= 60.0 and 24.0 <= ll <= 65.0):
        return False, f"leg lengths out of range (UL={ul:.1f}, LL={ll:.1f} cm)"
    if ul_g < 0.55:
        return False, f"low upperLeg excitation (ul_gamma={ul_g:.2f} < 0.55)"
    # On floor_free (fl_mis=True), ll_gamma=0 is expected by design; on floor_closed require non-zero ll_gamma or strong ul_gamma
    if (not fl_mis) and ll_g < 0.05 and ul_g < 0.70:
        return False, f"low leg excitation (ul_gamma={ul_g:.2f}, ll_gamma={ll_g:.2f})"
    return True, "ok"


def _is_valid_arm_slice(res: Mapping[str, Any], has_9t_arms: bool, has_hands: bool) -> tuple[bool, str]:
    """Check whether a solved slice has genuine non-railed 9T bent-elbow arm solution."""
    if not (has_9t_arms and has_hands):
        return False, "non-9T or no controllers"
    if not bool(res.get("solved", False)) or not bool(res.get("arms_solved", False)):
        return False, "arms_solved=False"
    rms = float(res.get("arm_rms_cm", 99.0))
    if not math.isfinite(rms) or rms > ARM_RMS_MAX_CM:
        return False, f"arm_rms too high ({rms:.2f} cm)"
    bones = res.get("bones_cm") or {}
    gamma = res.get("bone_gamma") or {}
    ua = float(bones.get("upperArmLength", 0.0))
    la = float(bones.get("lowerArmLength", 0.0))
    ua_g = float(gamma.get("upperArmLength", 0.0))
    la_g = float(gamma.get("lowerArmLength", 0.0))
    if not (ARM_UA_RANGE_CM[0] <= ua <= ARM_UA_RANGE_CM[1]):
        return False, f"upperArmLength railed ({ua:.2f} cm)"
    if not (ARM_LA_RANGE_CM[0] <= la <= ARM_LA_RANGE_CM[1]):
        return False, f"lowerArmLength railed ({la:.2f} cm)"
    if ua_g < 0.45 or la_g < 0.45:
        return False, f"low arm excitation (ua_g={ua_g:.2f}, la_g={la_g:.2f})"
    return True, "ok"


def _fallback_bone_offsets_from_meta(
    meta: Mapping[str, Any] | None,
    h_stand_m: float,
) -> tuple[dict[str, float], str]:
    """Build honest fallback boneOffsets from .meta.json (or height-scaled defaults)."""
    bo = dict(DEFAULT_FULL_OFFSETS)
    if isinstance(meta, Mapping) and isinstance(meta.get("boneOffsets"), Mapping):
        bm = meta["boneOffsets"]
        for k in list(bo.keys()):
            v = bm.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                if k in ("chestOffset", "hipOffset", "footShift", "skeletonOffset", "elbowOffset") or float(v) > 1e-4:
                    bo[k] = float(v)
        # Keep standard offline_pose_reconstructor foot/hip defaults for neutral FK
        is_railed = (
            bo["lowerLegLength"] < 0.25
            or bo["upperLegLength"] < 0.20
            or bo["upperLegLength"] > 0.52
            or bo["hipsWidth"] < 0.18
            or (not bool(meta.get("finished", True)) and abs(bo["lowerLegLength"] - 0.50) < 1e-4)
        )
        if not is_railed:
            return bo, "FALLBACK_META_LOW_EXCITATION"

    bo = dict(DEFAULT_FULL_OFFSETS)
    if h_stand_m > 1.0:
        scale = h_stand_m / 1.635
        for k in (
            "neckLength",
            "upperChestLength",
            "chestLength",
            "waistLength",
            "hipLength",
            "upperLegLength",
            "lowerLegLength",
            "upperArmLength",
            "lowerArmLength",
        ):
            bo[k] = round(bo[k] * scale, 5)
    return bo, "FALLBACK_DEFAULT_LOW_EXCITATION"


def _extract_canonical_cm(canonical_bo: Mapping[str, Any], key: str) -> float:
    """Extract bone length in cm from either a user entry or a flat boneOffsets dict."""
    bo = canonical_bo["boneOffsets"] if "boneOffsets" in canonical_bo else canonical_bo
    if key == "eyeHeight":
        derived = canonical_bo.get("derived_m") if isinstance(canonical_bo, Mapping) else None
        if isinstance(derived, Mapping) and "eyeHeightFromOffsets" in derived:
            return float(derived["eyeHeightFromOffsets"]) * 100.0
        return (
            float(bo["neckLength"])
            + float(bo["upperChestLength"])
            + float(bo["chestLength"])
            + float(bo["waistLength"])
            + float(bo["hipLength"])
            + float(bo["upperLegLength"])
            + float(bo["lowerLegLength"])
        ) * 100.0
    if key == "torsoTotal":
        return (float(bo["upperChestLength"]) + float(bo["chestLength"]) + float(bo["waistLength"])) * 100.0
    return float(bo[key]) * 100.0


def aggregate_and_evaluate(
    harvest: Mapping[str, Any],
    slice_results: Sequence[Mapping[str, Any]],
    *,
    meta: Mapping[str, Any] | None = None,
    canonical_profile: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate Java slice solutions via robust median and produce Mode A + Mode B outputs."""
    has_9t_arms = bool(harvest.get("has_9t_arms", False))
    has_hands = bool(harvest.get("has_hands", False))
    h_stand_m = float(harvest.get("h_stand_m") or 0.0)

    valid_body: list[Mapping[str, Any]] = []
    valid_arms: list[Mapping[str, Any]] = []
    slice_diag: list[dict[str, Any]] = []

    for r in slice_results:
        ok_b, why_b = _is_valid_body_slice(r)
        ok_a, why_a = _is_valid_arm_slice(r, has_9t_arms, has_hands)
        if ok_b:
            valid_body.append(r)
        if ok_a:
            valid_arms.append(r)
        bones = r.get("bones_cm") or {}
        gamma = r.get("bone_gamma") or {}
        slice_diag.append(
            {
                "label": str(r.get("label", "")),
                "t0": r.get("t0"),
                "t1": r.get("t1"),
                "solved": bool(r.get("solved", False)),
                "body_valid": ok_b,
                "body_reason": why_b,
                "arm_valid": ok_a,
                "arm_reason": why_a,
                "floor_mismatch_detected": bool(r.get("floor_mismatch_detected", False)),
                "raw_floor_offset_cm": _r(float(r.get("raw_floor_offset_cm", 0.0)), 2),
                "z_floor": _r(float(r.get("z_floor", 0.0)), 2),
                "eye_height_cm": _r(float(r.get("eye_height_cm", 0.0)), 2),
                "torso_total_cm": _r(float(bones.get("torsoTotal", 0.0)), 2),
                "ul_cm": _r(float(bones.get("upperLegLength", 0.0)), 2),
                "ll_cm": _r(float(bones.get("lowerLegLength", 0.0)), 2),
                "ul_gamma": _r(float(gamma.get("upperLegLength", 0.0)), 3),
                "ll_gamma": _r(float(gamma.get("lowerLegLength", 0.0)), 3),
                "ua_cm": _r(float(bones.get("upperArmLength", 0.0)), 2),
                "la_cm": _r(float(bones.get("lowerArmLength", 0.0)), 2),
                "arm_rms_cm": _r(float(r.get("arm_rms_cm", 0.0)), 2),
                "polarity_faults": [
                    {"slot": str(f["slot"]), "label": str(f["label"])}
                    for f in (r.get("polarity_faults") or [])
                ],
                "elapsed_s": _r(float(r.get("elapsed_s", 0.0)), 2),
            }
        )

    # Low-excitation path: neither Mode A nor Mode B trusts collapsed solves
    if not valid_body:
        fb_bo, fb_status = _fallback_bone_offsets_from_meta(meta, h_stand_m)
        reason = str(harvest.get("reason", "no valid solved slices"))
        if slice_diag:
            reasons = "; ".join(f"{d['label']}: {d['body_reason']}" for d in slice_diag)
            reason = f"all solved slices rejected ({reasons})"
        mode_a = None
        if canonical_profile is not None:
            mode_a = {
                "verdict": "LOW_EXCITATION_SKIP",
                "reason": reason,
                "n_valid_slices": 0,
                "n_valid_arm_slices": 0,
                "floor_mismatch": False,
                "floor_offset_cm": None,
                "z_floor": None,
                "max_abs_diff_cm": None,
                "per_bone_cm": {},
                "polarity_faults": {},
            }
        mode_b = {
            "status": fb_status,
            "reason": reason,
            "n_valid_slices": 0,
            "n_valid_arm_slices": 0,
            "floor_mismatch": False,
            "floor_offset_cm": None,
            "boneOffsets": fb_bo,
            "solved_bones_cm": {},
            "polarity_faults": {},
        }
        return {
            "n_harvested_slices": len(harvest.get("slices") or []),
            "n_valid_body_slices": 0,
            "n_valid_arm_slices": 0,
            "slices": slice_diag,
            "mode_a": mode_a,
            "mode_b": mode_b,
        }

    # Robust median aggregation across valid body slices
    body_bone_keys = (
        "headShift",
        "neckLength",
        "upperChestLength",
        "chestLength",
        "waistLength",
        "hipLength",
        "upperLegLength",
        "lowerLegLength",
        "hipsWidth",
    )
    arm_bone_keys = (
        "shouldersDistance",
        "shouldersWidth",
        "upperArmLength",
        "lowerArmLength",
    )

    solved_cm: dict[str, float] = {}
    solved_gamma: dict[str, float] = {}
    for k in body_bone_keys:
        vals = [float(r["bones_cm"][k]) for r in valid_body if k in (r.get("bones_cm") or {})]
        gvals = [float(r["bone_gamma"][k]) for r in valid_body if k in (r.get("bone_gamma") or {})]
        if vals:
            solved_cm[k] = float(np.median(vals))
        if gvals:
            solved_gamma[k] = float(np.median(gvals))

    eye_vals = [float(r["eye_height_cm"]) for r in valid_body]
    solved_cm["eyeHeight"] = float(np.median(eye_vals))
    solved_cm["torsoTotal"] = (
        solved_cm.get("upperChestLength", 0.0)
        + solved_cm.get("chestLength", 0.0)
        + solved_cm.get("waistLength", 0.0)
    )

    arms_recovered = len(valid_arms) > 0
    if arms_recovered:
        for k in arm_bone_keys:
            vals = []
            wts = []
            gvals = []
            for r in valid_arms:
                bmap = r.get("bones_cm") or {}
                gmap = r.get("bone_gamma") or {}
                smap = r.get("bone_sigma_cm") or {}
                if k in bmap:
                    vals.append(float(bmap[k]))
                    sig = max(0.5, float(smap.get(k, 2.0)))
                    rms = max(1.0, float(r.get("arm_rms_cm", 2.0)))
                    wts.append(1.0 / (sig * sig + rms * rms))
                if k in gmap:
                    gvals.append(float(gmap[k]))
            if vals:
                if len(vals) == 1:
                    solved_cm[k] = float(vals[0])
                else:
                    w_arr = np.asarray(wts, dtype=np.float64)
                    v_arr = np.asarray(vals, dtype=np.float64)
                    solved_cm[k] = float(np.sum(w_arr * v_arr) / np.sum(w_arr))
            if gvals:
                solved_gamma[k] = float(np.median(gvals))

    # Floor diagnostics across valid body slices
    fl_flags = [bool(r.get("floor_mismatch_detected", False)) for r in valid_body]
    fl_offs = [float(r.get("raw_floor_offset_cm", 0.0)) for r in valid_body]
    fl_zs = [float(r.get("z_floor", 0.0)) for r in valid_body]
    floor_offset_cm = float(np.median(fl_offs))
    z_floor_med = float(np.median(fl_zs))
    floor_mismatch = (sum(fl_flags) * 2 >= len(fl_flags)) or (abs(floor_offset_cm) >= 8.0 and z_floor_med >= 2.5)

    # Polarity consensus (reported if seen on >= 50% of valid body slices)
    pol_counts: dict[tuple[str, str], int] = {}
    for r in valid_body:
        for f in (r.get("polarity_faults") or []):
            key = (str(f["slot"]), str(f["label"]))
            pol_counts[key] = pol_counts.get(key, 0) + 1
    pol_consensus: dict[str, str] = {}
    for (slot, lbl), cnt in sorted(pol_counts.items()):
        if cnt * 2 >= len(valid_body):
            pol_consensus[slot] = lbl

    # --- Mode B: Blind Recovery -> full 21-key boneOffsets dict ---
    fb_bo, _ = _fallback_bone_offsets_from_meta(meta, h_stand_m)
    rec_bo = dict(DEFAULT_FULL_OFFSETS)
    for k in body_bone_keys:
        if k in solved_cm:
            rec_bo[k] = round(solved_cm[k] / 100.0, 4)

    # Conserve waist+hip while keeping unobservable hipLength at anatomical 0.04 m (matching etalon convention)
    if solved_gamma.get("hipLength", 0.0) < 0.05:
        wh = rec_bo["waistLength"] + rec_bo["hipLength"]
        rec_bo["hipLength"] = 0.04
        rec_bo["waistLength"] = round(max(0.10, wh - 0.04), 4)

    if arms_recovered:
        for k in arm_bone_keys:
            if k in solved_cm:
                rec_bo[k] = round(solved_cm[k] / 100.0, 4)
    else:
        # Preserve valid meta arm offsets on 6T (or height-scaled default if no meta)
        for k in arm_bone_keys:
            rec_bo[k] = round(fb_bo[k], 4)

    # Recompute derived eyeHeight from recovered boneOffsets for consistency
    rec_eye_from_off_cm = (
        rec_bo["neckLength"]
        + rec_bo["upperChestLength"]
        + rec_bo["chestLength"]
        + rec_bo["waistLength"]
        + rec_bo["hipLength"]
        + rec_bo["upperLegLength"]
        + rec_bo["lowerLegLength"]
    ) * 100.0

    mode_b_status = "RECOVERED_FLOOR_FREE" if floor_mismatch else "RECOVERED_OK"
    mode_b_reason = (
        f"recovered from {len(valid_body)} slice(s) (floor_free, raw_floor={floor_offset_cm:+.2f} cm)"
        if floor_mismatch
        else f"recovered from {len(valid_body)} slice(s)" + (f" + {len(valid_arms)} arm slice(s)" if arms_recovered else " (6T/meta arms)")
    )
    mode_b = {
        "status": mode_b_status,
        "reason": mode_b_reason,
        "n_valid_slices": len(valid_body),
        "n_valid_arm_slices": len(valid_arms),
        "arms_recovered": arms_recovered,
        "floor_mismatch": bool(floor_mismatch),
        "floor_offset_cm": _r(floor_offset_cm, 2),
        "z_floor": _r(z_floor_med, 2),
        "eye_height_offsets_cm": _r(rec_eye_from_off_cm, 2),
        "estimated_full_height_cm": _r(rec_eye_from_off_cm / EYE_TO_FULL_RATIO, 2),
        "boneOffsets": rec_bo,
        "solved_bones_cm": {k: _r(v, 2) for k, v in solved_cm.items()},
        "polarity_faults": pol_consensus,
    }

    # --- Mode A: Verify First (never mutates canonical_profile) ---
    mode_a = None
    if canonical_profile is not None:
        per_bone: dict[str, dict[str, Any]] = {}
        checked_abs_diffs: list[float] = []
        flag_reasons: list[str] = []

        if floor_mismatch:
            flag_reasons.append(
                f"bad floor detected (raw_floor_offset={floor_offset_cm:+.2f} cm, z={z_floor_med:.2f})"
            )

        for bkey in VERIFY_REPORT_BONES:
            canon_cm = _extract_canonical_cm(canonical_profile, bkey)
            is_arm = bkey in ("upperArmLength", "lowerArmLength")
            if is_arm and not arms_recovered:
                per_bone[bkey] = {
                    "canonical_cm": _r(canon_cm, 2),
                    "solved_cm": None,
                    "diff_cm": None,
                    "gamma": None,
                    "checked": False,
                    "status": "SKIPPED_NO_ARM_SOLVE",
                }
                continue
            sol_v = solved_cm.get(bkey)
            if sol_v is None:
                continue
            diff = sol_v - canon_cm
            g_v = solved_gamma.get(bkey)
            lim = MODE_A_BODY_LIMITS_CM.get(bkey) if not is_arm else MODE_A_ARM_LIMITS_CM.get(bkey)
            checked = lim is not None
            if checked:
                checked_abs_diffs.append(abs(diff))
                within = abs(diff) <= lim
                if not within:
                    flag_reasons.append(f"{bkey} diff={diff:+.2f} cm (limit +/-{lim:.1f} cm)")
                b_status = "MATCH" if within else "MISMATCH"
            else:
                b_status = "INFO_PRIOR"
            per_bone[bkey] = {
                "canonical_cm": _r(canon_cm, 2),
                "solved_cm": _r(sol_v, 2),
                "diff_cm": _r(diff, 2),
                "gamma": _r(g_v, 3),
                "checked": checked,
                "status": b_status,
            }

        max_abs_diff = max(checked_abs_diffs) if checked_abs_diffs else None
        verdict = "MISMATCH_OR_BAD_FLOOR_FLAGGED" if flag_reasons else "VERIFIED_MATCH"
        mode_a = {
            "verdict": verdict,
            "reason": "; ".join(flag_reasons) if flag_reasons else "all observable bones within tolerance and floor clean",
            "n_valid_slices": len(valid_body),
            "n_valid_arm_slices": len(valid_arms),
            "floor_mismatch": bool(floor_mismatch),
            "floor_offset_cm": _r(floor_offset_cm, 2),
            "z_floor": _r(z_floor_med, 2),
            "max_abs_diff_cm": _r(max_abs_diff, 2),
            "per_bone_cm": per_bone,
            "polarity_faults": pol_consensus,
        }

    return {
        "n_harvested_slices": len(harvest.get("slices") or []),
        "n_valid_body_slices": len(valid_body),
        "n_valid_arm_slices": len(valid_arms),
        "slices": slice_diag,
        "mode_a": mode_a,
        "mode_b": mode_b,
    }


def crosscheck_recording(
    slimebin_path: str | Path,
    *,
    canonical_profile: Mapping[str, Any] | None = None,
    rec_data: Mapping[str, Any] | None = None,
    quality_mask: np.ndarray | None = None,
    exclude_intervals: Sequence[tuple[float, float]] | None = None,
    strap_shift_events: Sequence[Mapping[str, Any]] | None = None,
    auto_detect_strap_spins: bool = True,
    max_slices: int = 3,
    max_workers: int | None = None,
    repo_root: Path | None = None,
    jar_path: Path | None = None,
) -> dict[str, Any]:
    """Run full slice-based proportions cross-check on one .slimebin recording.

    Can be imported directly by ``offline_pose_reconstructor.py`` (pass already-loaded
    ``rec_data`` to avoid double disk reads).
    """
    t0 = time.perf_counter()
    p = Path(slimebin_path)
    data = load_slimebin(p) if rec_data is None else rec_data
    harvest = harvest_calibration_slices(
        data,
        quality_mask=quality_mask,
        exclude_intervals=exclude_intervals,
        strap_shift_events=strap_shift_events,
        auto_detect_strap_spins=auto_detect_strap_spins,
        max_slices=max_slices,
    )

    jobs = [
        {
            "user": "target",
            "label": f"{p.stem}_s{i+1}_{int(round(s['t0']))}_{int(round(s['t1']))}",
            "path": str(p),
            "t0": float(s["t0"]),
            "t1": float(s["t1"]),
            "include_hands": bool(harvest["has_hands"]),
        }
        for i, s in enumerate(harvest["slices"])
    ]

    slice_results: list[dict[str, Any]] = []
    server_version = "none"
    if jobs:
        slice_results, server_version = solve_windows_via_java(
            jobs,
            max_workers=max_workers,
            repo_root=repo_root,
            jar_path=jar_path,
        )

    ev = aggregate_and_evaluate(
        harvest,
        slice_results,
        meta=data.get("meta"),
        canonical_profile=canonical_profile,
    )
    return {
        "file": p.name,
        "path": str(p),
        "server_version": server_version,
        "wall_s": _r(time.perf_counter() - t0, 3),
        "harvest": {
            "duration_s": harvest["duration_s"],
            "has_9t_arms": harvest["has_9t_arms"],
            "has_hands": harvest["has_hands"],
            "h_stand_m": harvest["h_stand_m"],
            "n_bouts_all": len(harvest["bouts_all"]),
            "n_bouts_qualified": len(harvest["bouts_qualified"]),
            "slices": harvest["slices"],
            "detected_strap_spins": harvest.get("detected_strap_spins", []),
            "excluded_intervals": harvest.get("excluded_intervals", []),
            "excitation_ok": harvest["excitation_ok"],
            "reason": harvest["reason"],
        },
        **ev,
    }


def verify_proportions(
    slimebin_path: str | Path,
    canonical_profile: Mapping[str, Any],
    **kwargs: Any,
) -> dict[str, Any]:
    """Mode A convenience entry point: verify canonical proportions without mutating them."""
    return crosscheck_recording(slimebin_path, canonical_profile=canonical_profile, **kwargs)


def recover_proportions(
    slimebin_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    """Mode B convenience entry point: blind recovery with canonical proportions withheld."""
    return crosscheck_recording(slimebin_path, canonical_profile=None, **kwargs)


def crosscheck_batch(
    entries: Sequence[Mapping[str, Any]],
    *,
    max_slices: int = 3,
    max_workers: int | None = None,
    repo_root: Path | None = None,
    jar_path: Path | None = None,
) -> dict[str, Any]:
    """Batch-run multiple captures using ONE parallel Java --calib-windows invocation.

    Each entry dict has: ``path``, optional ``label``, optional ``canonical_profile``.
    """
    t0 = time.perf_counter()
    harvests: list[dict[str, Any]] = []
    metas: list[Any] = []
    all_jobs: list[dict[str, Any]] = []
    job_spans: list[tuple[int, int]] = []

    for idx, ent in enumerate(entries):
        p = Path(ent["path"])
        data = load_slimebin(p)
        h = harvest_calibration_slices(
            data,
            exclude_intervals=ent.get("exclude_intervals"),
            strap_shift_events=ent.get("strap_shift_events"),
            auto_detect_strap_spins=bool(ent.get("auto_detect_strap_spins", True)),
            max_slices=max_slices,
        )
        harvests.append(h)
        metas.append(data.get("meta"))
        j_start = len(all_jobs)
        tag = str(ent.get("label") or p.stem)
        for s_i, sl in enumerate(h["slices"]):
            all_jobs.append(
                {
                    "user": tag,
                    "label": f"{tag}_s{s_i+1}_{int(round(sl['t0']))}_{int(round(sl['t1']))}",
                    "path": str(p),
                    "t0": float(sl["t0"]),
                    "t1": float(sl["t1"]),
                    "include_hands": bool(h["has_hands"]),
                }
            )
        job_spans.append((j_start, len(all_jobs)))

    all_res: list[dict[str, Any]] = []
    server_version = "none"
    if all_jobs:
        all_res, server_version = solve_windows_via_java(
            all_jobs,
            max_workers=max_workers,
            repo_root=repo_root,
            jar_path=jar_path,
        )

    out_items: list[dict[str, Any]] = []
    for idx, ent in enumerate(entries):
        p = Path(ent["path"])
        h = harvests[idx]
        j0, j1 = job_spans[idx]
        sub_res = all_res[j0:j1]
        ev = aggregate_and_evaluate(
            h,
            sub_res,
            meta=metas[idx],
            canonical_profile=ent.get("canonical_profile"),
        )
        out_items.append(
            {
                "label": str(ent.get("label") or p.stem),
                "file": p.name,
                "path": str(p),
                "harvest": {
                    "duration_s": h["duration_s"],
                    "has_9t_arms": h["has_9t_arms"],
                    "has_hands": h["has_hands"],
                    "h_stand_m": h["h_stand_m"],
                    "n_bouts_all": len(h["bouts_all"]),
                    "n_bouts_qualified": len(h["bouts_qualified"]),
                    "slices": h["slices"],
                    "detected_strap_spins": h.get("detected_strap_spins", []),
                    "excluded_intervals": h.get("excluded_intervals", []),
                    "excitation_ok": h["excitation_ok"],
                    "reason": h["reason"],
                },
                **ev,
            }
        )

    return {
        "schema_version": 1,
        "server_version": server_version,
        "total_jobs": len(all_jobs),
        "wall_s": _r(time.perf_counter() - t0, 3),
        "captures": out_items,
    }


def _guess_user_for_path(
    p: str | Path | None,
    meta: Mapping[str, Any] | None = None,
    *,
    known_users: Sequence[str] = ("nikki", "user1", "user2"),
    repo_root: Path | None = None,
) -> str | None:
    """Identify canonical user ID from meta.userId or repo-relative/local path.

    Mirrors ``offline_pose_reconstructor._identify_recording_user``: never matches
    OS home/user ancestors (/home/nikki/, C:/Users/nikki/) and never treats bare
    external ``rec_*`` captures outside ``sessions_highrate/`` as ``nikki``.
    """
    known_set = {str(u).strip().lower() for u in known_users if str(u).strip()}
    if not known_set:
        return None
    if isinstance(meta, Mapping):
        uid = meta.get("userId")
        if isinstance(uid, str):
            uid_l = uid.strip().lower()
            if uid_l in known_set:
                return uid_l
    if p is None:
        return None

    raw_s = str(p).replace("\\", "/")
    path_obj = Path(p)
    stem = path_obj.stem.lower()
    root = REPO_ROOT if repo_root is None else Path(repo_root)

    dir_segs: list[str] = []
    has_win_drive = len(raw_s) >= 2 and raw_s[1] == ":" and raw_s[0].isalpha()
    is_abs_any = path_obj.is_absolute() or raw_s.startswith("/") or has_win_drive

    rel_parts: tuple[str, ...] | None = None
    if is_abs_any:
        if path_obj.is_absolute():
            try:
                rel = path_obj.resolve().relative_to(root.resolve())
                rel_parts = rel.parent.parts
            except Exception:
                rel_parts = None
    else:
        rel_parts = path_obj.parent.parts

    if rel_parts is not None:
        dir_segs = [seg.lower() for seg in rel_parts if seg and seg not in (".", "..", "/", "\\")]
    else:
        segs_all = [seg.lower() for seg in raw_s.split("/") if seg]
        if len(segs_all) >= 2:
            parent_seg = segs_all[-2]
            grandparent_seg = segs_all[-3] if len(segs_all) >= 3 else ""
            if grandparent_seg not in ("home", "users") and not (len(parent_seg) == 2 and parent_seg[1] == ":"):
                dir_segs = [parent_seg]

    def _matches_uid(seg: str, uid: str) -> bool:
        return seg == uid or seg.startswith(uid + "_") or seg.startswith(uid + "-")

    for uid in ("user1", "user2"):
        if uid in known_set and (any(_matches_uid(seg, uid) for seg in dir_segs) or stem.startswith(uid + "_")):
            return uid

    if "nikki" in known_set and (
        "sessions_highrate" in dir_segs
        or any(_matches_uid(seg, "nikki") for seg in dir_segs)
        or stem.startswith("nikki_")
    ):
        return "nikki"
    return None


def _fmt(v: float | None, width: int = 6, signed: bool = False) -> str:
    if v is None:
        return "n/a".rjust(width)
    spec = f"{v:+{width}.2f}" if signed else f"{v:{width}.2f}"
    return spec


def format_summary_text(batch: Mapping[str, Any], mode: str = "both") -> str:
    lines: list[str] = []
    lines.append(
        f"OFFLINE PROPORTIONS CROSS-CHECK (mode={mode}, jobs={batch['total_jobs']}, "
        f"wall={batch['wall_s']:.2f}s, server={batch['server_version']})"
    )
    for cap in batch["captures"]:
        h = cap["harvest"]
        sl_str = ", ".join(f"[{s['t0']:.0f}-{s['t1']:.0f}s]" for s in h["slices"]) or "none"
        lines.append("")
        lines.append(
            f"=== {cap['label']} ({cap['file']}, dur={h['duration_s']:.1f}s, "
            f"{'9T' if h['has_9t_arms'] else '6T'}, bouts={h['n_bouts_qualified']}, slices={sl_str}) ==="
        )
        if mode in ("verify", "both") and cap.get("mode_a") is not None:
            ma = cap["mode_a"]
            lines.append(
                f"  [Mode A Verify ] verdict={ma['verdict']} | max_abs_diff={_fmt(ma['max_abs_diff_cm'], 5)} cm | "
                f"floor_off={_fmt(ma['floor_offset_cm'], 6, signed=True)} cm (mis={ma['floor_mismatch']}) | "
                f"pol={ma['polarity_faults']}"
            )
            lines.append(f"                   reason: {ma['reason']}")
            if ma["per_bone_cm"]:
                parts = []
                for bk in VERIFY_REPORT_BONES:
                    b = ma["per_bone_cm"].get(bk)
                    if b and b["diff_cm"] is not None:
                        parts.append(f"{bk}={b['solved_cm']:.2f}({b['diff_cm']:+.2f})")
                lines.append("                   bones : " + " | ".join(parts))
        if mode in ("recover", "both") and cap.get("mode_b") is not None:
            mb = cap["mode_b"]
            bo = mb["boneOffsets"]
            tor_cm = (bo["upperChestLength"] + bo["chestLength"] + bo["waistLength"]) * 100.0
            eye_cm = (
                bo["neckLength"] + bo["upperChestLength"] + bo["chestLength"]
                + bo["waistLength"] + bo["hipLength"] + bo["upperLegLength"] + bo["lowerLegLength"]
            ) * 100.0
            lines.append(
                f"  [Mode B Recover] status={mb['status']} | "
                f"eye={eye_cm:.2f} tor={tor_cm:.2f} UL={bo['upperLegLength']*100:.2f} "
                f"LL={bo['lowerLegLength']*100:.2f} HW={bo['hipsWidth']*100:.2f} "
                f"UA={bo['upperArmLength']*100:.2f} LA={bo['lowerArmLength']*100:.2f} cm"
            )
            lines.append(f"                   reason: {mb['reason']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="offline_proportions_crosscheck.py",
        description="Slice-based offline proportions cross-check (Mode A Verify / Mode B Blind Recovery).",
    )
    parser.add_argument("recordings", nargs="+", help="One or more .slimebin recording paths.")
    parser.add_argument("--mode", choices=("verify", "recover", "both"), default="both")
    parser.add_argument("--user", type=str, default=None, help="Canonical user ID override (default: auto from path).")
    parser.add_argument("--etalon", type=str, default=None, help="Path to user_proportions.json.")
    parser.add_argument("--max-slices", type=int, default=3)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--jar", type=str, default=None)
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args(argv)

    etalon_users: dict[str, Any] = {}
    if args.mode in ("verify", "both"):
        et_path = Path(args.etalon) if args.etalon else (REPO_ROOT / "etalon" / "user_proportions.json")
        etalon_users = load_etalon_proportions(et_path).get("users", {})

    entries: list[dict[str, Any]] = []
    known_ids = tuple(etalon_users.keys()) if etalon_users else ("nikki", "user1", "user2")
    for raw_p in args.recordings:
        p = Path(raw_p)
        meta_dict: dict[str, Any] | None = None
        meta_p = p.with_suffix(".meta.json")
        if meta_p.is_file():
            try:
                loaded_meta = json.loads(meta_p.read_text(encoding="utf-8"))
                if isinstance(loaded_meta, dict):
                    meta_dict = loaded_meta
            except Exception:
                meta_dict = None
        uid = args.user if args.user else _guess_user_for_path(p, meta=meta_dict, known_users=known_ids)
        canon = etalon_users.get(uid) if (args.mode in ("verify", "both") and uid) else None
        entries.append({"path": str(p), "label": p.stem, "canonical_profile": canon})

    batch = crosscheck_batch(
        entries,
        max_slices=args.max_slices,
        max_workers=args.max_workers,
        jar_path=Path(args.jar) if args.jar else None,
    )
    print(format_summary_text(batch, mode=args.mode), flush=True)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(batch, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
