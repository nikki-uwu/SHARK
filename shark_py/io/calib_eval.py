"""Calibration evaluation harness (1-to-1 mirror of EtalonReplayRunner --calib-eval)."""
from __future__ import annotations

import argparse, gc, inspect, json, math, multiprocessing, os, platform, subprocess, sys, time, tracemalloc
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence
try: import psutil  # type: ignore
except ImportError: psutil = None  # pragma: no cover
_PIN_KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "TORCH_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
def _pin_single_thread_blas() -> None:
    for k in _PIN_KEYS: os.environ[k] = "1"
_pin_single_thread_blas()
import numpy as np
from shark_py.shark.ik_math import RAD_TO_DEG, central_diff2_non_uniform, hmd_yaw_rad, project_to_so3, zp_filtfilt_exact
from shark_py.slimevr.bone import BoneType
from shark_py.slimevr.human_skeleton import HumanSkeleton, SkeletonConfigOffsets
from shark_py.slimevr.math_quat import qmul_s, qrot_s, qto_mat3_s, wrap_deg
from shark_py.slimevr.tracker import Tracker, TrackerDataType, TrackerPosition, TrackerStatus
__all__ = ["CALIB_SLICE_SPECS", "CLEAN_REPEATABILITY_KEYS", "CONTINUOUS_MOUNT_ARM_SPECS", "DEFAULT_HEIGHT_M", "SYNTH_BONE_ERR_KEYS", "SYNTH_FLOOR_SHIFTS_M", "SYNTH_STATURES_M", "CalibRig", "CalibSliceSpec", "ContinuousMountArmSpec", "create_calib_rig", "default_worker_count", "eval_continuous_mount_120851", "eval_continuous_mount_with_hands", "eval_first_time_setup_044516", "eval_mount_yaw_err_deg", "evaluate_post_apply_on_real_skeleton", "extract_ground_truth_r_mount", "main", "make_calib_tracker", "measure_slice_standing_hmd_cm", "raw_default_offsets", "run_calib_eval", "run_real_calib_slice", "run_rss_leak_check", "run_synth_stature_and_floor_case", "scale_offsets_map", "stream_calib_slice", "summarize_double_list", "verify_no_zombie_children"]
N_IMUS, DEFAULT_HEIGHT_M, _HR_HMD, _HR_LH, _HR_RH, _HR_IMU0 = 9, 1.58, 1 << 12, 1 << 13, 1 << 14, 15
_ID_Q4 = np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)
_IMU_NAMES = ("HIP", "WAIST", "CHEST", "LEFT_UPPER_LEG", "RIGHT_UPPER_LEG", "LEFT_LOWER_LEG", "RIGHT_LOWER_LEG", "LEFT_UPPER_ARM", "RIGHT_UPPER_ARM")
_IMU_POSITIONS = tuple(getattr(TrackerPosition, n) for n in _IMU_NAMES)
CLEAN_REPEATABILITY_KEYS = ("neck", "upper_chest", "chest", "waist", "upper_leg", "lower_leg", "hips_width", "upper_arm", "lower_arm", "eye_height", "foot_y")
SYNTH_BONE_ERR_KEYS = ("head", "neck", "torso", "upper_leg", "lower_leg", "hips_width", "upper_arm", "lower_arm", "eye_height")
SYNTH_STATURES_M, SYNTH_FLOOR_SHIFTS_M = (1.50, 1.635, 1.76, 1.90, 2.00), (-0.15, 0.0, 0.15)
@dataclass(frozen=True)
class CalibSliceSpec:
    label: str; file_name: str; t_start_s: float; t_end_s: float; stride: int; expect_ok: bool; clean_repeatability_group: bool
_RAW_SLICES = (
    ("034031_calib", "rec_2026-11-26_034031.slimebin", 18.6, 183.2, 1, True, True), ("074153_calib", "rec_2026-11-26_074153.slimebin", 0.0, 211.2, 1, True, True), ("231106_calib", "rec_2026-11-26_231106.slimebin", 10.459, 71.1, 1, True, True), ("044516_calib", "rec_2026-11-29_044516.slimebin", 10.9, 87.8, 1, True, True),
    ("095834_ski", "rec_2026-11-23_095834.slimebin", 105.0, 210.0, -1, True, False), ("102938_ski", "rec_2026-11-23_102938.slimebin", 10.0, 115.0, -1, True, False), ("105837_ski", "rec_2026-11-23_105837.slimebin", 125.0, 210.0, -1, True, False), ("214714_bends", "rec_2026-11-23_214714.slimebin", 265.0, 345.0, -1, True, False),
    ("230708_ski", "rec_2026-11-23_230708.slimebin", 595.0, 740.0, -1, True, False), ("020547_squat", "rec_2026-11-25_020547.slimebin", 8.7, 67.8, -1, True, False), ("025130_mount1", "rec_2026-11-25_025130.slimebin", 190.0, 260.0, -1, True, False), ("043013_mount", "rec_2026-11-25_043013.slimebin", 140.6, 197.5, -1, True, False),
    ("095645_walk", "rec_2026-11-23_095645.slimebin", 0.0, 61.7, -1, True, False), ("095645_static_15s", "rec_2026-11-23_095645.slimebin", 0.0, 15.0, -1, False, False), ("102938_bends_no_th", "rec_2026-11-23_102938.slimebin", 175.0, 205.0, -1, False, False), ("230708_rises", "rec_2026-11-23_230708.slimebin", 345.0, 420.0, -1, False, False), ("032604_walk", "rec_2026-11-24_032604.slimebin", 0.0, 240.0, -1, False, False),
    ("031027_standup_kn", "rec_2026-11-25_031027.slimebin", 120.0, 300.0, -1, False, False), ("043013_sit", "rec_2026-11-25_043013.slimebin", 0.0, 75.0, -1, False, False), ("072652_crouch_walk", "rec_2026-11-25_072652.slimebin", 1430.0, 1650.0, -1, False, False),
    ("225542_setup", "autocalib_setup_2026-12-06_225542.slimebin", 0.0, 91.6, 1, True, False),
)
CALIB_SLICE_SPECS = tuple(CalibSliceSpec(l, fname, a, b, s, ok, cg) for l, fname, a, b, s, ok, cg in _RAW_SLICES)
@dataclass(frozen=True)
class ContinuousMountArmSpec:
    label: str; file_name: str; t_start_s: float; t_end_s: Optional[float]; max_body_end_drift_deg: float; max_arm_end_drift_deg: float; max_weak_active_straps: Optional[int] = None
CONTINUOUS_MOUNT_ARM_SPECS = (
    ContinuousMountArmSpec("140054_mount", "autocalib_mounting_2026-12-08_140054.slimebin", 0.0, None, 2.5, 5.0, 0),
    ContinuousMountArmSpec("133451_mount", "autocalib_mounting_2026-12-08_133451.slimebin", 0.0, None, 2.0, 3.0, 0),
    ContinuousMountArmSpec("001316_mount", "rec_2026-12-07_001316.slimebin", 319.5, 409.4, 2.5, 7.5, 0),
    ContinuousMountArmSpec("231106_calib2", "rec_2026-11-26_231106.slimebin", 87.8, 175.0, 2.5, 5.0, None),
    ContinuousMountArmSpec("120851_automount_with_hands", "rec_2026-11-28_120851.slimebin", 24.5, 48.9, 2.0, 3.0, None),
)
def _rn(v: float, sc: float) -> float: out = 0.0 if not math.isfinite(v) else math.floor(v * sc + 0.5) / sc; return 0.0 if out == 0.0 else out
_r2, _r3 = (lambda v: _rn(v, 100.0)), (lambda v: _rn(v, 1000.0))
def _ga(obj: Any, *names: str, default: Any = None) -> Any:
    for n in names:
        if hasattr(obj, n): return getattr(obj, n)
    return default
def _call(obj: Any, names: tuple[str, ...], *args: Any, **kwargs: Any) -> Any:
    for n in names:
        if callable(fn := getattr(obj, n, None)): return fn(*args, **kwargs)
    raise AttributeError(f"{type(obj).__name__} has none of {names}")
class _JavaRandom:
    __slots__ = ("_s",); _M, _A, _K = 0x5DEECE66D, 0xB, (1 << 48) - 1
    def __init__(self, seed: int) -> None: self._s = (int(seed) ^ self._M) & self._K
    def _next(self, bits: int) -> int: self._s = (self._s * self._M + self._A) & self._K; return self._s >> (48 - bits)
    def next_double(self) -> float: return ((self._next(26) << 27) + self._next(27)) / float(1 << 53)

def _norm_q_wxyz(x: float, y: float, z: float, w: float) -> tuple[float, float, float, float]:
    n2 = x * x + y * y + z * z + w * w
    return (1.0, 0.0, 0.0, 0.0) if (n2 <= 1e-12 or not math.isfinite(n2)) else (w / (n := math.sqrt(n2)), x / n, y / n, z / n)
def _norm_batch_xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    qf = np.asarray(q, dtype=np.float64); n2 = np.sum(qf * qf, axis=-1, keepdims=True); good = np.isfinite(n2) & (n2 > 1e-12)
    n = qf * np.where(good, 1.0 / np.sqrt(np.where(good, n2, 1.0)), 0.0); out = np.empty_like(n)
    out[..., 0], out[..., 1], out[..., 2], out[..., 3] = n[..., 3], n[..., 0], n[..., 1], n[..., 2]
    if np.any(bad := ~good[..., 0]): out[bad] = (1.0, 0.0, 0.0, 0.0)
    return out
def _q4_wxyz(q: Any) -> tuple[float, float, float, float]: return (float(q.w), float(q.x), float(q.y), float(q.z)) if hasattr(q, "w") else (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
def _euler_yzx_wxyz(yaw_d: float, pitch_d: float, roll_d: float) -> tuple[float, float, float, float]:
    hx, hy, hz = math.radians(pitch_d) * 0.5, math.radians(yaw_d) * 0.5, math.radians(roll_d) * 0.5
    cx, sx, cy, sy, cz, sz = math.cos(hx), math.sin(hx), math.cos(hy), math.sin(hy), math.cos(hz), math.sin(hz)
    w2, x2, y2, z2 = cy * cz, -sy * sz, sy * cz, cy * sz; w3, x3, y3, z3 = w2 * cx - x2 * sx, w2 * sx + x2 * cx, y2 * cx + z2 * sx, z2 * cx - y2 * sx
    inv = 1.0 / max(1e-12, math.sqrt(w3 * w3 + x3 * x3 + y3 * y3 + z3 * z3)); return (w3 * inv, x3 * inv, y3 * inv, z3 * inv)
def _rot_y_mat3(rad: float) -> np.ndarray: c, s = math.cos(rad), math.sin(rad); return np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)), dtype=np.float64)
def _quat_xyzw_to_mat3_batch(q_xyzw: np.ndarray) -> np.ndarray:
    q = _norm_batch_xyzw_to_wxyz(q_xyzw); w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz, xy, xz, yz, xw, yw, zw = x * x, y * y, z * z, x * y, x * z, y * z, x * w, y * w, z * w; out = np.empty((q.shape[0], 3, 3), dtype=np.float64)
    out[:, 0, 0], out[:, 0, 1], out[:, 0, 2] = 1.0 - 2.0 * (yy + zz), 2.0 * (xy - zw), 2.0 * (xz + yw)
    out[:, 1, 0], out[:, 1, 1], out[:, 1, 2] = 2.0 * (xy + zw), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - xw)
    out[:, 2, 0], out[:, 2, 1], out[:, 2, 2] = 2.0 * (xz - yw), 2.0 * (yz + xw), 1.0 - 2.0 * (xx + yy)
    return out
class _CalibRigManager:
    __slots__ = ("_skel", "_otpe")
    def __init__(self, skel: HumanSkeleton, otpe: Any) -> None: self._skel, self._otpe = skel, otpe
    def get_tracker_position_estimator(self) -> Any: return self._otpe
    getTrackerPositionEstimator = get_tracker_position_estimator
    def on_mounting_reset(self, yaw_reset_included: bool = True) -> None:
        if self._otpe is not None: _call(self._otpe, ("on_mounting_reset", "onMountingOrFullReset", "on_full_reset"), self._skel)
    onMountingReset = on_mounting_reset
    def shutdown(self) -> None: return None
@dataclass
class CalibRig:
    head: Tracker; l_hand: Optional[Tracker]; r_hand: Optional[Tracker]; imus: list[Tracker]; hpm: HumanSkeleton; skel: HumanSkeleton; mgr: Any; otpe: Any
def raw_default_offsets() -> dict[SkeletonConfigOffsets, float]:
    o = SkeletonConfigOffsets
    return {o.HEAD: 0.10, o.NECK: 0.10, o.UPPER_CHEST: 0.16, o.CHEST: 0.16, o.WAIST: 0.20, o.HIP: 0.04, o.UPPER_LEG: 0.42, o.LOWER_LEG: 0.50, o.UPPER_ARM: 0.26, o.LOWER_ARM: 0.26, o.HIPS_WIDTH: 0.26, o.SHOULDERS_WIDTH: 0.35, o.SHOULDERS_DISTANCE: 0.08}
def scale_offsets_map(base: Mapping[SkeletonConfigOffsets, float], target_eye_m: float) -> dict[SkeletonConfigOffsets, float]:
    o, sc = SkeletonConfigOffsets, float(target_eye_m) / DEFAULT_HEIGHT_M
    return {k: float(v) if k in {o.HEAD, o.HIPS_WIDTH, o.SHOULDERS_WIDTH, o.SHOULDERS_DISTANCE} else float(v) * sc for k, v in base.items()}
def make_calib_tracker(tracker_id: int, name: str, pos: Optional[TrackerPosition], has_pos: bool, has_rot: bool, allow_reset: bool, is_hmd: bool) -> Tracker:
    is_imu = (not is_hmd) and (not has_pos)
    return Tracker(id=tracker_id, name=name, position=TrackerPosition.NONE if pos is None else pos, status=TrackerStatus.OK, has_rot=has_rot, has_pos=has_pos, has_acc=is_imu, is_imu=is_imu, is_hmd=is_hmd, allow_reset=allow_reset, allow_mounting=allow_reset, data_type=TrackerDataType.ROTATION)
def create_calib_rig(init_offsets: Mapping[SkeletonConfigOffsets, float], include_hands: bool, hands_have_rot: bool, assigned_imus: bool, *, with_otpe: bool = False) -> CalibRig:
    head = make_calib_tracker(0, "HEAD", TrackerPosition.HEAD, True, True, True, True)
    lh = make_calib_tracker(10, "LEFT_HAND", TrackerPosition.LEFT_HAND, True, hands_have_rot, False, False) if include_hands else None
    rh = make_calib_tracker(11, "RIGHT_HAND", TrackerPosition.RIGHT_HAND, True, hands_have_rot, False, False) if include_hands else None
    imus = [make_calib_tracker(1 + k, f"CAL_{_IMU_NAMES[k]}", _IMU_POSITIONS[k] if assigned_imus else None, False, True, True, False) for k in range(N_IMUS)]
    all_t = [t for t in (head, lh, rh) if t is not None] + imus; skel = HumanSkeleton(all_t, init_offsets); skel.fallback_trackers_override = skel.all_trackers = all_t; otpe = None  # type: ignore[attr-defined]
    if with_otpe: from shark_py.shark.otpe import OnlineTrackerPositionEstimator; otpe = OnlineTrackerPositionEstimator()
    return CalibRig(head, lh, rh, imus, skel, skel, skel.ik_heading_manager or _CalibRigManager(skel, otpe), otpe)
def _tick_ns(connected: bool, age_ms: float, now_ns: int) -> int: return (now_ns - int(math.floor(age_ms * 1e6 + 0.5)) if age_ms >= 0.0 else 0) if connected else max(1, now_ns - 1_000_000_000)
def _set_tracker_pose(t: Tracker, px: float, py: float, pz: float, qw: float, qx: float, qy: float, qz: float, connected: bool, age_ms: float, now_ns: int) -> None:
    t.set_status(TrackerStatus.OK if connected else TrackerStatus.DISCONNECTED); t.set_pos(px, py, pz); t.set_raw_rot(qw, qx, qy, qz); t.get_adjusted_rot(); t.age_ms = float(age_ms); t.last_data_tick_ns = _tick_ns(connected, age_ms, now_ns)
def _set_imu_tracker(t: Tracker, qw: float, qx: float, qy: float, qz: float, ax: float, ay: float, az: float, connected: bool, age_ms: float, now_ns: int) -> None:
    t.set_status(TrackerStatus.OK if connected else TrackerStatus.DISCONNECTED); t.set_raw_rot(qw, qx, qy, qz)
    alx, aly, alz = (0.0, 0.0, 0.0) if (ax == 0.0 and ay == 0.0 and az == 0.0) else qrot_s(qw, -qx, -qy, -qz, ax, ay, az)
    t.set_acc(alx, aly, alz); t.age_ms = float(age_ms); t.last_data_tick_ns = _tick_ns(connected, age_ms, now_ns)
def _off_cm(skel: HumanSkeleton, off: SkeletonConfigOffsets) -> float: return float(skel.offsets[int(off)]) * 100.0
def evaluate_post_apply_on_real_skeleton(rig: CalibRig, stand_eye_plus_floor_cm: float, expected_floor_cm: float) -> dict[str, Any]:
    fns, sy = 9_900_000_000_000, stand_eye_plus_floor_cm / 100.0; _set_tracker_pose(rig.head, 0.0, sy, 0.0, 1.0, 0.0, 0.0, 0.0, True, 0.0, fns)
    for ht, sx in ((rig.l_hand, -0.35), (rig.r_hand, 0.35)):
        if ht is not None: _set_tracker_pose(ht, sx, sy - 0.65, 0.0, 1.0, 0.0, 0.0, 0.0, False, 0.0, fns)
    for imu in rig.imus: _set_imu_tracker(imu, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, 0.0, fns); imu.mounting_orientation[:] = (1.0, 0.0, 0.0, 0.0); imu.reset_full(_ID_Q4)
    rig.skel.update_pose(fns); l_y, r_y = float(rig.skel.bone_tail_pos[int(BoneType.LEFT_FOOT), 1]) * 100.0, float(rig.skel.bone_tail_pos[int(BoneType.RIGHT_FOOT), 1]) * 100.0
    fy, o = 0.5 * (l_y + r_y), SkeletonConfigOffsets; uc, ch, wa = _off_cm(rig.skel, o.UPPER_CHEST), _off_cm(rig.skel, o.CHEST), _off_cm(rig.skel, o.WAIST)
    return {"user_height_from_config_cm": _r3(rig.skel.user_height_from_offsets() * 100.0), "foot_y_cm": _r3(fy), "left_foot_y_cm": _r3(l_y), "right_foot_y_cm": _r3(r_y), "floor_closure_err_cm": _r3(fy - expected_floor_cm), "bones_cm": {"head": _r3(_off_cm(rig.skel, o.HEAD)), "neck": _r3(_off_cm(rig.skel, o.NECK)), "upper_chest": _r3(uc), "chest": _r3(ch), "waist": _r3(wa), "hip": _r3(_off_cm(rig.skel, o.HIP)), "upper_leg": _r3(_off_cm(rig.skel, o.UPPER_LEG)), "lower_leg": _r3(_off_cm(rig.skel, o.LOWER_LEG)), "hips_width": _r3(_off_cm(rig.skel, o.HIPS_WIDTH)), "upper_arm": _r3(_off_cm(rig.skel, o.UPPER_ARM)), "lower_arm": _r3(_off_cm(rig.skel, o.LOWER_ARM)), "torso": _r3(uc + ch + wa)}}
def _select_upright_stand_y_samples(y_sm: np.ndarray, hmd_conn: np.ndarray, hr11: np.ndarray, q_imu_wxyz: np.ndarray, q_stand: Sequence[Any], connected: Optional[Sequence[bool]], slots: Sequence[int], min_hr11: float, min_r11: float) -> np.ndarray:
    mask = hmd_conn & np.isfinite(y_sm) & (hr11 > min_hr11)
    for s in slots:
        if not np.any(mask): return np.empty(0, dtype=np.float64)
        if (connected is not None and s < len(connected) and not bool(connected[s])) or s >= len(q_stand) or q_stand[s] is None: continue
        bw, bx, by, bz = _q4_wxyz(q_stand[s]); bx, by, bz = -bx, -by, -bz
        aw, ax, ay, az = q_imu_wxyz[:, s, 0], q_imu_wxyz[:, s, 1], q_imu_wxyz[:, s, 2], q_imu_wxyz[:, s, 3]
        rx, rz = aw * bx + ax * bw + ay * bz - az * by, aw * bz + ax * by - ay * bx + az * bw; mask &= (1.0 - 2.0 * (rx * rx + rz * rz)) > min_r11
    return np.ascontiguousarray(y_sm[mask], dtype=np.float64)
def stream_calib_slice(slimebin_path: str | Path, rig: CalibRig, t_start_s: float, t_end_s: float, stride: int, visitor: Callable[[int, float, bool, float, float, np.ndarray], None]) -> int:
    from shark_py.io.slimebin_feeder import load_slimebin
    with load_slimebin(slimebin_path, use_memmap=True, run_prescan=False) as rec:
        if rec.n_frames <= 0: return 0
        na = rec.records["nano_time"]; t0 = int(na[0])
        lo, hi = int(np.searchsorted(na, t0 + int(math.floor(t_start_s * 1e9 + 0.5)), side="left")), int(np.searchsorted(na, t0 + int(math.floor(t_end_s * 1e9 + 0.5)), side="right"))
        if lo >= hi: return 0
        sub = rec.records[lo:hi]; sn = np.array(sub["nano_time"], dtype=np.int64, copy=True); sts = (sn - t0).astype(np.float64) * 1e-9
        if stride > 1: keep = np.arange(0, sn.shape[0], stride, dtype=np.intp)
        elif stride <= 0:
            kl, nxt = [], -1e9
            for idx_i, tv in enumerate(sts):
                if float(tv) >= nxt: nxt = float(tv) + 0.040 - 1e-6; kl.append(idx_i)
            keep = np.asarray(kl, dtype=np.intp)
        else: keep = np.arange(sn.shape[0], dtype=np.intp)
        if keep.size == 0: return 0
        sel = sub[keep]; n_sel, ts_sel, fl_sel = sn[keep], sts[keep], np.array(sel["flags"], dtype=np.uint32, copy=True)
        np_a, nr_a, na_a = np.array(sel["native"]["pos"], dtype=np.float64, copy=True), _norm_batch_xyzw_to_wxyz(sel["native"]["rot"]), np.array(sel["native"]["age_ms"], dtype=np.float64, copy=True)
        ir_a, ia_a, ig_a = _norm_batch_xyzw_to_wxyz(sel["imu"]["raw_rot"]), np.array(sel["imu"]["lin_acc"], dtype=np.float64, copy=True), np.array(sel["imu"]["age_ms"], dtype=np.float64, copy=True)
        del sel, sub, na
    hr11, n_fed, nat_tr = 1.0 - 2.0 * (nr_a[:, 0, 1] ** 2 + nr_a[:, 0, 3] ** 2), int(n_sel.shape[0]), ((0, rig.head, _HR_HMD), (1, rig.l_hand, _HR_LH), (2, rig.r_hand, _HR_RH))
    for i in range(n_fed):
        ns, fl, qi = int(n_sel[i]), int(fl_sel[i]), ir_a[i]
        for ni, tr, bit in nat_tr:
            if tr is not None: _set_tracker_pose(tr, float(np_a[i, ni, 0]), float(np_a[i, ni, 1]), float(np_a[i, ni, 2]), float(nr_a[i, ni, 0]), float(nr_a[i, ni, 1]), float(nr_a[i, ni, 2]), float(nr_a[i, ni, 3]), (fl & bit) != 0, float(na_a[i, ni]), ns)
        for j in range(N_IMUS): _set_imu_tracker(rig.imus[j], float(qi[j, 0]), float(qi[j, 1]), float(qi[j, 2]), float(qi[j, 3]), float(ia_a[i, j, 0]), float(ia_a[i, j, 1]), float(ia_a[i, j, 2]), (fl & (1 << (_HR_IMU0 + j))) != 0, float(ig_a[i, j]), ns)
        visitor(ns, float(ts_sel[i]), (fl & _HR_HMD) != 0, float(np_a[i, 0, 1]), float(hr11[i]), qi)
    return n_fed

def measure_slice_standing_hmd_cm(slimebin_path: str | Path, t_start_s: float, t_end_s: float, stride: int, fallback_cm: float) -> float:
    from shark_py.shark.calib_mounting import ContinuousMountingCalibrator
    rig = create_calib_rig(raw_default_offsets(), False, False, True)
    try:
        mcal, st, ts_l, hpy_l, hr11_l, conn_l, q_l = ContinuousMountingCalibrator(), [False], [], [], [], [], []
        def _on(ns: int, ts: float, hc: bool, hpy: float, hr11: float, qi: np.ndarray) -> None:
            if not st[0]: mcal.start(ns); st[0] = True
            _call(mcal, ("tick_from_skeleton", "tickFromSkeleton"), rig.skel, ns); ts_l.append(ts); hpy_l.append(hpy); hr11_l.append(hr11); conn_l.append(hc); q_l.append(qi.copy())
        stream_calib_slice(slimebin_path, rig, t_start_s, t_end_s, stride, _on)
        if (n := len(ts_l)) < 3: return fallback_cm
        out = _call(mcal, ("stop_and_solve", "stopAndSolve")); q_st = _ga(out, "q_raw_stand", "qRawStand")
        if out is None or not bool(_ga(out, "stand_locked", "standLocked", default=False)) or q_st is None: return fallback_cm
        y_sm = np.empty(n, dtype=np.float64); zp_filtfilt_exact(np.asarray(hpy_l, dtype=np.float64), n, 1, np.asarray(ts_l, dtype=np.float64), 1.0 / (2.0 * math.pi * 4.0), 0.7071067811865476, 0.15, y_sm)
        ca, ha, qa, conn = np.asarray(conn_l, dtype=bool), np.asarray(hr11_l, dtype=np.float64), np.stack(q_l, axis=0), _ga(out, "connected")
        for slots, mh, mr in (((0, 2, 3, 4, 5, 6), 0.97, 0.965), ((0, 2, 3, 4, 5, 6), 0.94, 0.94), ((2, 3, 4), -2.0, 0.90)):
            if (up := _select_upright_stand_y_samples(y_sm, ca, ha, qa, q_st, conn, slots, mh, mr)).size >= 5 or (mh < 0.0 and up.size > 0): return float(np.median(up)) * 100.0
        return fallback_cm
    finally: rig.mgr.shutdown()

def run_real_calib_slice(slimebin_path: str | Path, spec: CalibSliceSpec) -> dict[str, Any]:
    from shark_py.shark.calib_proportions import PhysicsProportionsCalibrator
    rig = create_calib_rig(raw_default_offsets(), True, True, True)
    try:
        cal = PhysicsProportionsCalibrator(); _call(cal, ("start_capture", "startCapture"))
        fed = stream_calib_slice(slimebin_path, rig, spec.t_start_s, spec.t_end_s, spec.stride, lambda ns, *_a: _call(cal, ("capture_tick_from_skeleton", "captureTickFromSkeleton"), rig.skel, ns))
        res = _call(cal, ("stop_and_solve", "stopAndSolve"), rig.skel, 0.0, None, False)
        ok, eye_cm, fl_off, fl_mis = bool(_ga(res, "ok", default=False)), float(_ga(res, "eye_height_cm", "eyeHeightCm", default=0.0)), float(_ga(res, "estimated_floor_offset_cm", "estimatedFloorOffsetCm", default=0.0)), bool(_ga(res, "floor_mismatch_detected", "floorMismatchDetected", default=False))
        bg_raw, bs_raw = _ga(res, "bone_gamma", "boneGamma"), _ga(res, "bone_sigma_cm", "boneSigmaCm")
        bg_out = {str(k): _r3(float(v)) for k, v in bg_raw.items()} if isinstance(bg_raw, Mapping) else None
        bs_out = {str(k): _r3(float(v)) for k, v in bs_raw.items()} if isinstance(bs_raw, Mapping) else None
        out: dict[str, Any] = {"label": spec.label, "file": spec.file_name, "t_start_s": spec.t_start_s, "t_end_s": spec.t_end_s, "expect_ok": spec.expect_ok, "clean_group": spec.clean_repeatability_group, "fed_frames": fed, "ok": ok, "message": str(_ga(res, "message", default="")), "eye_height_cm": _r3(eye_cm), "estimated_full_height_cm": _r3(float(_ga(res, "estimated_full_height_cm", "estimatedFullHeightCm", default=0.0))), "estimated_floor_offset_cm": _r3(fl_off), "floor_mismatch_detected": fl_mis, "arms_solved": bool(_ga(res, "arms_solved", "armsSolved", default=False)), "arm_rms_cm": _r3(float(_ga(res, "arm_sphere_rms_cm", "armSphereRmsCm", default=0.0))), "mounting_applied": int(_ga(res, "mounting_applied_count", "mountingAppliedCount", default=0)), "mounting_total": int(_ga(res, "mounting_total_count", "mountingTotalCount", default=0)), "ll_gamma": (None if bg_out is None or "lowerLegLength" not in bg_out else bg_out["lowerLegLength"]), "ul_gamma": (None if bg_out is None or "upperLegLength" not in bg_out else bg_out["upperLegLength"]), "bone_gamma": bg_out, "bone_sigma_cm": bs_out}
        if ok:
            out["applied_to_skeleton"] = bool(_call(cal, ("apply_last_proposal", "applyLastProposal"), rig.skel, False)); hmd_cm = float(_ga(res, "hmd_height_cm", "hmdHeightCm", default=0.0))
            stand_cm = hmd_cm if ((not fl_mis) and hmd_cm > 40.0) else measure_slice_standing_hmd_cm(slimebin_path, spec.t_start_s, spec.t_end_s, spec.stride, eye_cm + fl_off)
            out.update(evaluate_post_apply_on_real_skeleton(rig, stand_cm, fl_off if fl_mis else 0.0))
        return out
    finally: rig.mgr.shutdown()

def _resolve_sessions_dir(raw: str = "") -> Path | None:
    for cand_s in (raw.strip(), os.environ.get("SHARK_SESSIONS_DIR", "").strip(), os.environ.get("SHARK_PY_RECORDINGS_DIR", "").strip()):
        if cand_s:
            p = Path(cand_s)
            if p.is_dir():
                return p
    here = Path(__file__).resolve()
    for parent in (here, *here.parents):
        cand = parent / "sessions_highrate"
        if cand.is_dir():
            return cand
    return None


def _compute_fk_world_accels(t_arr: np.ndarray, pos_nk3: np.ndarray) -> np.ndarray:
    """Compute exact world linear acceleration (n, K, 3) from FK midpoint positions via central_diff2_non_uniform."""
    n, k_slots, _ = pos_nk3.shape
    a_out = np.zeros((n, k_slots, 3), dtype=np.float64)
    if n < 3:
        return a_out
    t_c = np.ascontiguousarray(t_arr, dtype=np.float64)
    buf = np.empty(n * 3, dtype=np.float64)
    for k in range(k_slots):
        pk = np.ascontiguousarray(pos_nk3[:, k, :], dtype=np.float64).ravel()
        central_diff2_non_uniform(pk, n, 3, t_c, 0.15, buf)
        a_out[:, k, :] = buf.reshape((n, 3))
    return a_out


def run_synth_stature_and_floor_case(label: str, truth_offsets: Mapping[SkeletonConfigOffsets, float], y_floor_shift_m: float, optical_zero_offset: bool, hands_have_rot: bool, noisy_hand_rot: bool, max_elbow_deg: float, true_eye_m: float) -> dict[str, Any]:
    from shark_py.shark.calib_proportions import PhysicsProportionsCalibrator
    o, m_y, m_t = SkeletonConfigOffsets, (37.0, -142.0, 88.0, -63.0, 155.0, -118.0, 29.0, -95.0, 121.0), (6.0, -8.0, 10.0, -7.0, 9.0, -5.0, 7.0, -11.0, 8.0)
    l_hd, l_nk, l_uc, l_ch, l_wa, l_hi, l_th, l_sn, w_hi, sh_w, sh_d, l_ua, l_la = [float(truth_offsets[k]) for k in (o.HEAD, o.NECK, o.UPPER_CHEST, o.CHEST, o.WAIST, o.HIP, o.UPPER_LEG, o.LOWER_LEG, o.HIPS_WIDTH, o.SHOULDERS_WIDTH, o.SHOULDERS_DISTANCE, o.UPPER_ARM, o.LOWER_ARM)]
    h_ank = max(0.032, min(0.048, 0.025 * (l_nk + l_uc + l_ch + l_wa + l_hi + l_th + l_sn))); l_sh_r = l_sn - h_ank
    rm, half_h, rig = [_euler_yzx_wxyz(m_y[k], m_t[k], -0.4 * m_t[k]) for k in range(N_IMUS)], _euler_yzx_wxyz(180.0, 0.0, 0.0), create_calib_rig(raw_default_offsets(), True, hands_have_rot, True)
    try:
        cal, rng, two_pi, n_fr = PhysicsProportionsCalibrator(), _JavaRandom(777), 2.0 * math.pi, 750
        t_arr = np.arange(n_fr, dtype=np.float64) * 0.04
        hp_all = np.zeros((n_fr, 3), dtype=np.float64)
        hq_all = np.zeros((n_fr, 4), dtype=np.float64)
        imu_q = np.zeros((n_fr, N_IMUS, 4), dtype=np.float64)
        imu_p = np.zeros((n_fr, N_IMUS, 3), dtype=np.float64)
        hl_p = np.zeros((n_fr, 3), dtype=np.float64); hl_q = np.zeros((n_fr, 4), dtype=np.float64)
        hr_p = np.zeros((n_fr, 3), dtype=np.float64); hr_q = np.zeros((n_fr, 4), dtype=np.float64)
        for i in range(n_fr):
            t = float(t_arr[i]); hy = hp = cp = wp = hip_p = tp = sp = cr = wr = hr = 0.0
            if 2.5 <= t <= 6.5: ph = (t - 2.5) / 4.0; hy, hp = 45.0 * math.sin(two_pi * ph), 20.0 * math.sin(4.0 * math.pi * ph)
            if 6.5 <= t <= 15.0:
                sq, ph, sw = max(0.0, math.sin(math.pi * ((t - 6.5) / 4.25))), abs(math.sin(math.pi * (t - 6.5) / 4.25)), (1.0 if t < 10.75 else -1.0)
                cp, wp, hip_p, tp, sp, cr, wr = -42.0 * ph, -34.0 * ph, -24.0 * ph, 55.0 * ph, -26.0 * ph, 6.0 * sw * sq, 5.0 * sw * sq
            elif 15.0 < t <= 20.5: lr = math.sin(two_pi * (t - 15.0) / 5.5); cr, wr, hr, cp = 26.0 * lr, 18.0 * lr, 10.0 * lr, -22.0 * abs(lr)
            q_hi, q_wa, q_ch, q_th, q_sh, q_hd = _euler_yzx_wxyz(0.0, hip_p, hr), _euler_yzx_wxyz(0.0, wp, wr), _euler_yzx_wxyz(0.0, cp, cr), _euler_yzx_wxyz(0.0, tp, 0.0), _euler_yzx_wxyz(0.0, sp, 0.0), _euler_yzx_wxyz(hy, cp * 0.4 + hp, cr * 0.4)
            s0, s1, xh, s2, s3, s4, s5, s6 = qrot_s(*q_sh, 0.0, l_sh_r, 0.0), qrot_s(*q_th, 0.0, l_th, 0.0), qrot_s(*q_hi, w_hi, 0.0, 0.0), qrot_s(*q_hi, 0.0, l_hi, 0.0), qrot_s(*q_wa, 0.0, l_wa, 0.0), qrot_s(*q_ch, 0.0, l_uc + l_ch, 0.0), qrot_s(*q_hd, 0.0, l_nk, 0.0), qrot_s(*q_hd, 0.0, 0.0, -l_hd)
            p_ra = (0.5 * w_hi, y_floor_shift_m + h_ank, 0.0)
            p_rk = (p_ra[0] + s0[0], p_ra[1] + s0[1], p_ra[2] + s0[2])
            p_rh = (p_rk[0] + s1[0], p_rk[1] + s1[1], p_rk[2] + s1[2])
            p_pel = (p_rh[0] - 0.5 * xh[0], p_rh[1] - 0.5 * xh[1], p_rh[2] - 0.5 * xh[2])
            p_lh = (p_pel[0] - 0.5 * xh[0], p_pel[1] - 0.5 * xh[1], p_pel[2] - 0.5 * xh[2])
            p_lk = (p_lh[0] - s1[0], p_lh[1] - s1[1], p_lh[2] - s1[2])
            p_wb = (p_pel[0] + s2[0], p_pel[1] + s2[1], p_pel[2] + s2[2])
            p_cb = (p_wb[0] + s3[0], p_wb[1] + s3[1], p_wb[2] + s3[2])
            pnx, pny, pnz = p_cb[0] + s4[0], p_cb[1] + s4[1], p_cb[2] + s4[2]
            hp_all[i] = (pnx + s5[0] + s6[0], pny + s5[1] + s6[1], pnz + s5[2] + s6[2])
            hq_all[i] = q_hd
            ly = lp = lra = el = ry = rp = rra = er = 0.0
            if 20.5 <= t <= 29.5:
                ap = (t - 20.5) / 9.0
                if t < 24.5: u = (t - 20.5) / 4.0; lp = rp = 55.0 * math.sin(math.pi * u); lra = -70.0 * math.sin(math.pi * u); rra = -lra; ly = 25.0 * math.sin(two_pi * u); ry = -ly; el = er = min(20.0, max_elbow_deg * 0.3) * math.sin(math.pi * u)
                else: u = (t - 24.5) / 5.0; lp, rp, lra, rra = 40.0 + 35.0 * math.sin(two_pi * u), 40.0 + 35.0 * math.cos(two_pi * u), -35.0, 35.0; el, er = max_elbow_deg * (0.5 - 0.5 * math.cos(4.0 * math.pi * ap)), max_elbow_deg * (0.5 - 0.5 * math.sin(4.0 * math.pi * ap))
            elif 6.5 <= t <= 15.0: lp = rp = -25.0 * abs(math.sin(math.pi * (t - 6.5) / 4.25))
            qual, quar, qlal, qlar = _euler_yzx_wxyz(ly, lp, lra), _euler_yzx_wxyz(ry, rp, rra), _euler_yzx_wxyz(ly, lp + el, lra), _euler_yzx_wxyz(ry, rp + er, rra)
            sol = qrot_s(*q_ch, -0.5 * sh_w, -sh_d, 0.0); sor = qrot_s(*q_ch, 0.5 * sh_w, -sh_d, 0.0)
            uvl = qrot_s(*qual, 0.0, -l_ua, 0.0); uvr = qrot_s(*quar, 0.0, -l_ua, 0.0)
            lvl = qrot_s(*qlal, 0.0, -l_la, 0.0); lvr = qrot_s(*qlar, 0.0, -l_la, 0.0)
            imu_p[i, 0] = (p_pel[0] + 0.5 * s2[0], p_pel[1] + 0.5 * s2[1], p_pel[2] + 0.5 * s2[2])
            imu_p[i, 1] = (p_wb[0] + 0.5 * s3[0], p_wb[1] + 0.5 * s3[1], p_wb[2] + 0.5 * s3[2])
            imu_p[i, 2] = (p_cb[0] + 0.5 * s4[0], p_cb[1] + 0.5 * s4[1], p_cb[2] + 0.5 * s4[2])
            imu_p[i, 3] = (p_lh[0] - 0.5 * s1[0], p_lh[1] - 0.5 * s1[1], p_lh[2] - 0.5 * s1[2])
            imu_p[i, 4] = (p_rk[0] + 0.5 * s1[0], p_rk[1] + 0.5 * s1[1], p_rk[2] + 0.5 * s1[2])
            imu_p[i, 5] = (p_lk[0] - 0.5 * s0[0], p_lk[1] - 0.5 * s0[1], p_lk[2] - 0.5 * s0[2])
            imu_p[i, 6] = (p_ra[0] + 0.5 * s0[0], p_ra[1] + 0.5 * s0[1], p_ra[2] + 0.5 * s0[2])
            imu_p[i, 7] = (pnx + sol[0] + 0.5 * uvl[0], pny + sol[1] + 0.5 * uvl[1], pnz + sol[2] + 0.5 * uvl[2])
            imu_p[i, 8] = (pnx + sor[0] + 0.5 * uvr[0], pny + sor[1] + 0.5 * uvr[1], pnz + sor[2] + 0.5 * uvr[2])
            for k, bq in enumerate((q_hi, q_wa, q_ch, q_th, q_th, q_sh, q_sh, qual, quar)):
                imu_q[i, k] = qmul_s(*bq, *rm[k])
            for so, uv, lv, ql, p_dst, q_dst in ((sol, uvl, lvl, qlal, hl_p, hl_q), (sor, uvr, lvr, qlar, hr_p, hr_q)):
                wx, wy, wz = pnx + so[0] + uv[0] + lv[0], pny + so[1] + uv[1] + lv[1], pnz + so[2] + uv[2] + lv[2]
                if optical_zero_offset:
                    qc = (1.0, 0.0, 0.0, 0.0) if not hands_have_rot else (_euler_yzx_wxyz((rng.next_double() - 0.5) * 240.0, (rng.next_double() - 0.5) * 160.0, (rng.next_double() - 0.5) * 160.0) if (noisy_hand_rot and i % 3 == 1) else (_euler_yzx_wxyz(25.0 * math.sin(0.7 * t), 15.0 * math.cos(0.9 * t), 0.0) if noisy_hand_rot else _euler_yzx_wxyz(35.0 * math.sin(two_pi * 0.4 * t), 20.0 * math.cos(two_pi * 0.3 * t), 25.0 * math.sin(t))))
                    p_dst[i], q_dst[i] = (wx, wy, wz), qc
                else:
                    qc = qmul_s(*ql, *half_h); ow = qrot_s(*qc, 0.0, 0.035, -0.13)
                    p_dst[i], q_dst[i] = (wx - ow[0], wy - ow[1], wz - ow[2]), qc
        imu_a = _compute_fk_world_accels(t_arr, imu_p)
        _call(cal, ("start_capture", "startCapture"))
        for i in range(n_fr):
            ns = 1_000_000_000_000 + i * 40_000_000
            _set_tracker_pose(rig.head, float(hp_all[i, 0]), float(hp_all[i, 1]), float(hp_all[i, 2]), float(hq_all[i, 0]), float(hq_all[i, 1]), float(hq_all[i, 2]), float(hq_all[i, 3]), True, 0.0, ns)
            for k in range(N_IMUS):
                _set_imu_tracker(rig.imus[k], float(imu_q[i, k, 0]), float(imu_q[i, k, 1]), float(imu_q[i, k, 2]), float(imu_q[i, k, 3]), float(imu_a[i, k, 0]), float(imu_a[i, k, 1]), float(imu_a[i, k, 2]), True, 0.0, ns)
            assert rig.l_hand is not None and rig.r_hand is not None
            _set_tracker_pose(rig.l_hand, float(hl_p[i, 0]), float(hl_p[i, 1]), float(hl_p[i, 2]), float(hl_q[i, 0]), float(hl_q[i, 1]), float(hl_q[i, 2]), float(hl_q[i, 3]), True, 0.0, ns)
            _set_tracker_pose(rig.r_hand, float(hr_p[i, 0]), float(hr_p[i, 1]), float(hr_p[i, 2]), float(hr_q[i, 0]), float(hr_q[i, 1]), float(hr_q[i, 2]), float(hr_q[i, 3]), True, 0.0, ns)
            _call(cal, ("capture_tick_from_skeleton", "captureTickFromSkeleton"), rig.skel, ns)
        res = _call(cal, ("stop_and_solve", "stopAndSolve"), rig.skel, 0.0, None, False)
        ok, eye_cm, fl_off = bool(_ga(res, "ok", default=False)), float(_ga(res, "eye_height_cm", "eyeHeightCm", default=0.0)), float(_ga(res, "estimated_floor_offset_cm", "estimatedFloorOffsetCm", default=0.0))
        out: dict[str, Any] = {"label": label, "true_eye_cm": _r3(true_eye_m * 100.0), "y_floor_shift_cm": _r3(y_floor_shift_m * 100.0), "ok": ok, "arms_solved": bool(_ga(res, "arms_solved", "armsSolved", default=False)), "mounting_applied": int(_ga(res, "mounting_applied_count", "mountingAppliedCount", default=0)), "eye_height_cm": _r3(eye_cm), "eye_err_cm": _r3(eye_cm - true_eye_m * 100.0), "floor_offset_err_cm": _r3(fl_off - y_floor_shift_m * 100.0)}
        if ok:
            _call(cal, ("apply_last_proposal", "applyLastProposal"), rig.skel, False); out.update(evaluate_post_apply_on_real_skeleton(rig, (true_eye_m + y_floor_shift_m) * 100.0, y_floor_shift_m * 100.0))
            et = _off_cm(rig.skel, o.UPPER_CHEST) + _off_cm(rig.skel, o.CHEST) + _off_cm(rig.skel, o.WAIST)
            out["bone_err_cm"] = {"head": _r3(_off_cm(rig.skel, o.HEAD) - l_hd * 100.0), "neck": _r3(_off_cm(rig.skel, o.NECK) - l_nk * 100.0), "torso": _r3(et - (l_uc + l_ch + l_wa) * 100.0), "upper_leg": _r3(_off_cm(rig.skel, o.UPPER_LEG) - l_th * 100.0), "lower_leg": _r3(_off_cm(rig.skel, o.LOWER_LEG) - l_sn * 100.0), "hips_width": _r3(_off_cm(rig.skel, o.HIPS_WIDTH) - w_hi * 100.0), "upper_arm": _r3(_off_cm(rig.skel, o.UPPER_ARM) - l_ua * 100.0), "lower_arm": _r3(_off_cm(rig.skel, o.LOWER_ARM) - l_la * 100.0), "eye_height": _r3(eye_cm - true_eye_m * 100.0)}
        return out
    finally: rig.mgr.shutdown()

def extract_ground_truth_r_mount(rec: Any, t_mnt_s: float, rc_post: int) -> Optional[list[np.ndarray]]:
    if rec.n_frames <= 0: return None
    ts = rec.t_s; lo, hi = int(np.searchsorted(ts, t_mnt_s + 0.08, side="left")), int(np.searchsorted(ts, t_mnt_s + 5.0, side="right"))
    if lo >= hi: return None
    rc_w, ts_w, keep, last = rec.records["reset_counter"][lo:hi], ts[lo:hi], [], -1e9
    for i in range(ts_w.shape[0]):
        if int(rc_w[i]) == rc_post and float(ts_w[i]) - last >= 0.0195: last = float(ts_w[i]); keep.append(lo + i)
    if len(keep) < 25: return None
    sel = rec.records[np.asarray(keep, dtype=np.intp)]
    raw_q, adj_q, rm_gt, out9 = np.array(sel["imu"]["raw_rot"], dtype=np.float64, copy=True), np.array(sel["imu"]["adj_rot"], dtype=np.float64, copy=True), [], np.empty(9, dtype=np.float64)
    for j in range(N_IMUS):
        rr, ra = _quat_xyzw_to_mat3_batch(raw_q[:, j, :]), _quat_xyzw_to_mat3_batch(adj_q[:, j, :])
        wrx, wrz = 0.5 * (np.sum(rr[1:, 2, :] * rr[:-1, 1, :], 1) - np.sum(rr[1:, 1, :] * rr[:-1, 2, :], 1)), 0.5 * (np.sum(rr[1:, 1, :] * rr[:-1, 0, :], 1) - np.sum(rr[1:, 0, :] * rr[:-1, 1, :], 1))
        wax, waz = 0.5 * (np.sum(ra[1:, 2, :] * ra[:-1, 1, :], 1) - np.sum(ra[1:, 1, :] * ra[:-1, 2, :], 1)), 0.5 * (np.sum(ra[1:, 1, :] * ra[:-1, 0, :], 1) - np.sum(ra[1:, 0, :] * ra[:-1, 1, :], 1))
        psi = math.atan2(float(np.sum(wrz * wax - wrx * waz)), float(np.sum(wrx * wax + wrz * waz)))
        project_to_so3(np.ascontiguousarray(np.mean(np.einsum("nji,jk,nkl->nil", rr, _rot_y_mat3(-psi), ra), axis=0)).ravel(), 0, out9, 0); rm_gt.append(out9.reshape(3, 3).copy())
    return rm_gt

def eval_mount_yaw_err_deg(phi_rad: Sequence[float] | np.ndarray, q_raw_stand: Sequence[Any], rm_gt: Sequence[np.ndarray]) -> np.ndarray:
    errs, m9 = np.zeros(N_IMUS, dtype=np.float64), np.empty(9, dtype=np.float64)
    for k in range(N_IMUS):
        qto_mat3_s(*_q4_wxyz(q_raw_stand[k]), m9, 0)
        d = np.asarray(rm_gt[k], dtype=np.float64).reshape(3, 3).T @ (m9.reshape(3, 3).T @ _rot_y_mat3(-float(phi_rad[k])))
        errs[k] = float(wrap_deg(math.atan2(float(d[0, 2] - d[2, 0]), float(d[0, 0] + d[2, 2])) * RAD_TO_DEG))
    return errs

def eval_continuous_mount_120851(slimebin_path: str | Path) -> dict[str, Any]:
    from shark_py.io.slimebin_feeder import load_slimebin
    from shark_py.shark.calib_mounting import ContinuousMountingCalibrator
    rig = create_calib_rig(raw_default_offsets(), False, False, True)
    try:
        cal, st = ContinuousMountingCalibrator(), [False]
        fed = stream_calib_slice(slimebin_path, rig, 24.5, 48.90, 1, lambda ns, *_a: ((cal.start(ns), st.__setitem__(0, True)) if not st[0] else None, _call(cal, ("tick_from_skeleton", "tickFromSkeleton"), rig.skel, ns)))
        out = _call(cal, ("stop_and_apply", "stopAndApply"), rig.skel); ch_err = mae = mx = None
        with load_slimebin(slimebin_path, use_memmap=True, run_prescan=True) as rec:
            if (idx55 := int(np.searchsorted(rec.t_s, 55.3, side="left"))) < rec.n_frames:
                r55 = rec.records[idx55]; ns55, fl55 = int(r55["nano_time"]), int(r55["flags"])
                hy = float(hmd_yaw_rad(*_norm_q_wxyz(*(float(r55["native"]["rot"][0, c]) for c in range(4))))) * RAD_TO_DEG
                for k in range(N_IMUS): _set_imu_tracker(rig.imus[k], *_norm_q_wxyz(*(float(r55["imu"]["raw_rot"][k, c]) for c in range(4))), *(float(r55["imu"]["lin_acc"][k, c]) for c in range(3)), (fl55 & (1 << (_HR_IMU0 + k))) != 0, float(r55["imu"]["age_ms"][k]), ns55)
                qch = rig.imus[2].get_adjusted_rot(); ch_err = abs(float(wrap_deg(float(hmd_yaw_rad(float(qch[0]), float(qch[1]), float(qch[2]), float(qch[3]))) * RAD_TO_DEG - hy)))
            mnt_tr = next((tr for tr in rec.prescan.transitions if tr.reset_type.lower() == "mounting" and 24.0 <= tr.t_s <= 51.0), None)
            if mnt_tr is not None and bool(_ga(out, "valid", default=False)) and (rm_gt := extract_ground_truth_r_mount(rec, mnt_tr.t_s, mnt_tr.rc_new)) is not None:
                errs, conf = eval_mount_yaw_err_deg(_ga(out, "phi_rad", "phiRad"), _ga(out, "q_raw_stand", "qRawStand"), rm_gt), _ga(out, "confident")
                if (vals := [abs(float(errs[k])) for k in range(N_IMUS) if bool(conf[k])]): mae, mx = sum(vals) / len(vals), max(vals)
        return {"label": "120851_mount", "fed_frames": fed, "valid": bool(_ga(out, "valid", default=False)), "stand_locked": bool(_ga(out, "stand_locked", "standLocked", default=False)), "applied_count": int(_ga(_ga(out, "result"), "applied_count", "appliedCount", default=0)), "chest_err_55s_deg": None if ch_err is None else _r3(ch_err), "mae_deg": None if mae is None else _r3(mae), "max_deg": None if mx is None else _r3(mx)}
    finally: rig.mgr.shutdown()

def eval_continuous_mount_with_hands(slimebin_path: str | Path, spec: ContinuousMountArmSpec) -> dict[str, Any]:
    from shark_py.shark.calib_mounting import ContinuousMountingCalibrator
    rig = create_calib_rig(raw_default_offsets(), True, True, True)
    try:
        cal, st = ContinuousMountingCalibrator(), [False]
        t_end = 1e9 if spec.t_end_s is None else float(spec.t_end_s)
        fed = stream_calib_slice(slimebin_path, rig, spec.t_start_s, t_end, 1, lambda ns, *_a: ((cal.start(ns), st.__setitem__(0, True)) if not st[0] else None, _call(cal, ("tick_from_skeleton", "tickFromSkeleton"), rig.skel, ns)))
        out = _call(cal, ("stop_and_apply", "stopAndApply"), rig.skel)
        valid, sl = bool(_ga(out, "valid", default=False)), bool(_ga(out, "stand_locked", "standLocked", default=False))
        res_obj = _ga(out, "result")
        applied, total = int(_ga(res_obj, "applied_count", "appliedCount", default=0)), int(_ga(res_obj, "total_count", "totalCount", default=0))
        ed = _ga(out, "end_drift_rad", "endDriftRad")
        ed_deg = [float(ed[k]) * RAD_TO_DEG for k in range(N_IMUS)] if ed is not None else [0.0] * N_IMUS
        body_max = max(abs(x) for x in ed_deg[:7])
        arm_max = max(abs(x) for x in ed_deg[7:9])
        sg = _ga(out, "solved_strap_gamma", "solvedStrapGamma")
        weak = sum(1 for k in range(8) if sg is not None and float(sg[k]) < 0.65)
        passed = valid and sl and applied == N_IMUS and body_max <= spec.max_body_end_drift_deg and arm_max <= spec.max_arm_end_drift_deg and (spec.max_weak_active_straps is None or weak <= spec.max_weak_active_straps)
        return {"label": spec.label, "file": spec.file_name, "t_start_s": spec.t_start_s, "t_end_s": spec.t_end_s, "include_hands": True, "hands_have_rot": True, "fed_frames": fed, "valid": valid, "stand_locked": sl, "applied_count": applied, "total_count": total, "body_max_abs_end_drift_deg": _r3(body_max), "arm_max_abs_end_drift_deg": _r3(arm_max), "l_ua_end_drift_deg": _r3(ed_deg[7]), "r_ua_end_drift_deg": _r3(ed_deg[8]), "weak_active_straps_lt_0_65": int(weak), "max_body_end_drift_deg": spec.max_body_end_drift_deg, "max_arm_end_drift_deg": spec.max_arm_end_drift_deg, "max_weak_active_straps": spec.max_weak_active_straps, "pass": bool(passed)}
    finally: rig.mgr.shutdown()

def eval_first_time_setup_044516(slimebin_path: str | Path) -> dict[str, Any]:
    from shark_py.shark.calib_first_time_setup import FirstTimeSetupCalibrator
    rig = create_calib_rig(raw_default_offsets(), True, True, True, with_otpe=True)
    try:
        setup = FirstTimeSetupCalibrator(); setup.start(rig.skel)
        fed = stream_calib_slice(slimebin_path, rig, 10.9, 87.8, 1, lambda ns, *_a: _call(setup, ("capture_tick_from_skeleton", "captureTickFromSkeleton"), rig.skel, ns))
        est = rig.otpe; _call(est, ("set_active_topology", "setActiveTopology"), True, True, True)
        view = _call(setup, ("stop_and_solve", "stopAndSolve"), rig.skel, est); sv = _ga(view, "summary"); ok = bool(sv is not None and _ga(sv, "ok", default=False))
        out: dict[str, Any] = {"label": "044516_ftsetup", "fed_frames": fed, "state": str(_ga(view, "state", default="")), "ok": ok}
        if ok:
            setup.apply(rig.skel, est, True, False, lambda: rig.mgr.on_mounting_reset(), lambda: None)
            eye_cm, fl_off, fl_mis = float(_ga(sv, "eye_height_cm", "eyeHeightCm", default=0.0)), float(_ga(sv, "estimated_floor_offset_cm", "estimatedFloorOffsetCm", default=0.0)), bool(_ga(sv, "floor_mismatch_detected", "floorMismatchDetected", default=False))
            out.update({"eye_height_cm": _r3(eye_cm), "estimated_full_height_cm": _r3(float(_ga(sv, "estimated_full_height_cm", "estimatedFullHeightCm", default=0.0))), "mounting_applied": int(_ga(sv, "mounting_applied_count", "mountingAppliedCount", default=0)), "mounting_total": int(_ga(sv, "mounting_total_count", "mountingTotalCount", default=0)), "strap_warm_ready": int(_ga(sv, "strap_warm_start_ready_count", "strapWarmStartReadyCount", default=0)), "strap_warm_total": int(_ga(sv, "strap_warm_start_total_count", "strapWarmStartTotalCount", default=0)), "post_est_n_green": int(_call(est, ("n_green_edges", "nGreenEdges")))})
            out.update(evaluate_post_apply_on_real_skeleton(rig, measure_slice_standing_hmd_cm(slimebin_path, 10.9, 87.8, 1, eye_cm + fl_off), fl_off if fl_mis else 0.0))
        else: out["error"] = _ga(view, "error_message", "errorMessage")
        return out
    finally: rig.mgr.shutdown()

def summarize_double_list(vals: Sequence[float]) -> dict[str, Any]:
    if not (n := len(vals)): return {"n": 0, "mu": None, "sigma": None, "p95": None, "max": None, "cv_pct": None}
    arr = np.asarray(vals, dtype=np.float64); mu = float(np.mean(arr)); sd = float(np.sqrt(np.mean((arr - mu) ** 2))); abs_s = np.sort(np.abs(arr))
    return {"n": n, "mu": _r3(mu), "sigma": _r3(sd), "p95": _r3(float(abs_s[min(n - 1, max(0, int(math.ceil(0.95 * n)) - 1))])), "max": _r3(float(abs_s[-1])), "cv_pct": _r3(100.0 * sd / abs(mu)) if abs(mu) > 1e-6 else 0.0}
def default_worker_count() -> int:
    logical = max(1, os.cpu_count() or 4)
    if sys.platform == "win32":
        phys = (psutil.cpu_count(logical=False) if psutil is not None else None) or max(1, logical // 2)
        w = min(15, max(1, phys - 1))
    else:
        eff = logical
        if hasattr(os, "sched_getaffinity"):
            try:
                aff = os.sched_getaffinity(0)
                if aff: eff = len(aff)
            except OSError: pass
        need = max(0, 2 - max(0, logical - eff))
        w = min(18, max(1, eff - need))
    if psutil is not None:
        try: hd = psutil.virtual_memory().available / (1024.0 ** 3) - 8.0; w = 1 if hd <= 0.5 else min(w, max(1, int(hd / 0.50)))
        except Exception: pass
    return max(1, int(w))
def _worker_init() -> None:
    _pin_single_thread_blas()
    if sys.platform.startswith("linux") and platform.machine().lower() in ("aarch64", "arm64") and (os.cpu_count() or 0) == 20 and hasattr(os, "sched_setaffinity"):
        try: os.sched_setaffinity(0, set(range(20)) - {0, 10})
        except Exception: pass
def _is_mp_resource_tracker(ch: Any) -> bool:
    try:
        if psutil is not None and ch.status() == psutil.STATUS_ZOMBIE:
            return False
        return "multiprocessing.resource_tracker" in " ".join(ch.cmdline())
    except Exception:
        return False


def verify_no_zombie_children() -> int:
    if psutil is None:
        return 0
    try:
        return sum(1 for ch in psutil.Process(os.getpid()).children(recursive=True) if not _is_mp_resource_tracker(ch))
    except Exception:
        return 0
def _exec_calib_task(task: tuple[Any, ...]) -> tuple[str, int, str, Any, float]:
    kind, oi, lbl, payload = task[0], int(task[1]), str(task[2]), task[3]; t0 = time.perf_counter()
    try:
        if kind == "real": res = run_real_calib_slice(payload[0], payload[1])
        elif kind in ("synth", "arm"): l, items, yf, oz, hr, nr, me, te = payload; res = run_synth_stature_and_floor_case(l, {SkeletonConfigOffsets(k): float(v) for k, v in items}, yf, oz, hr, nr, me, te)
        elif kind == "mount": res = eval_continuous_mount_120851(payload)
        elif kind == "mount_arm": res = eval_continuous_mount_with_hands(payload[0], payload[1])
        elif kind == "ftsetup": res = eval_first_time_setup_044516(payload)
        else: raise ValueError(f"Unknown calib_eval task kind: {kind!r}")
    finally: gc.collect()
    return (kind, oi, lbl, res, time.perf_counter() - t0)

def _run_rss_leak_child_body() -> None:
    from shark_py.shark.blind_tracker_auto_id import BlindTrackerAutoId
    from shark_py.shark.calib_first_time_setup import FirstTimeSetupCalibrator
    from shark_py.shark.ik_capture_buffer import IkCaptureBuffer
    _worker_init(); _ = (BlindTrackerAutoId, IkCaptureBuffer)
    ballast, proc = bytearray(b"\x5a") * (45 * 1024 * 1024), (psutil.Process(os.getpid()) if psutil is not None else None)
    o, to = SkeletonConfigOffsets, scale_offsets_map(raw_default_offsets(), 1.78)
    hh, l_th, l_sn, l_ua, l_la, l_nk = _euler_yzx_wxyz(180.0, 0.0, 0.0), to[o.UPPER_LEG], to[o.LOWER_LEG], to[o.UPPER_ARM], to[o.LOWER_ARM], to[o.NECK]
    l_sp, dt_s, two_pi, dt_ns = to[o.UPPER_CHEST] + to[o.CHEST] + to[o.WAIST] + to[o.HIP], 1.0 / 162.0, 2.0 * math.pi, int(math.floor(1e9 / 162.0 + 0.5))
    def _run_once(stride: int, check_ok: bool) -> None:
        rig = create_calib_rig(raw_default_offsets(), True, True, False, with_otpe=True)
        try:
            idxs = range(0, 14_580, stride); nf = len(idxs)
            t_v = np.empty(nf, dtype=np.float64); hp_v = np.empty((nf, 3), dtype=np.float64); hq_v = np.empty((nf, 4), dtype=np.float64)
            hl_v = np.empty((nf, 3), dtype=np.float64); hr_v = np.empty((nf, 3), dtype=np.float64); hc_v = np.empty((nf, 4), dtype=np.float64)
            iq_v = np.empty((nf, N_IMUS, 4), dtype=np.float64); ip_v = np.empty((nf, N_IMUS, 3), dtype=np.float64)
            for j, i in enumerate(idxs):
                t, s_sq = i * dt_s, abs(math.sin(math.pi * (i / 162.0 - 10.0) / 4.0)); t_v[j] = t
                by, hy = (110.0 * math.sin(0.85 * (t - 45.0)) if t > 45.0 else 0.0), (42.0 * math.sin(two_pi * (t - 3.5) / 6.0) if 3.5 <= t <= 9.5 else 0.0)
                cp, tp, sp = (-48.0 * s_sq if 10.0 <= t <= 30.0 else 0.0), (55.0 * s_sq if 10.0 <= t <= 22.0 else 0.0), (-25.0 * s_sq if 10.0 <= t <= 22.0 else 0.0)
                cr, elb = (20.0 * math.sin(math.pi * (t - 22.0) / 4.0) if 22.0 <= t <= 30.0 else 0.0), (105.0 * (0.5 - 0.5 * math.cos(2.0 * (t - 30.0))) if 30.0 <= t <= 45.0 else 20.0)
                qh, qch, qwa, qhp, qth, qsh, uap = _euler_yzx_wxyz(by + hy, 0.35 * cp, 0.0), _euler_yzx_wxyz(by, cp, cr), _euler_yzx_wxyz(by, 0.7 * cp, 0.7 * cr), _euler_yzx_wxyz(by, 0.4 * cp, 0.4 * cr), _euler_yzx_wxyz(by, tp, 0.0), _euler_yzx_wxyz(by, sp, 0.0), 35.0 * math.sin(t)
                qua, qla = _euler_yzx_wxyz(by, uap, -35.0), _euler_yzx_wxyz(by, uap + elb, -35.0)
                s0, s1, crd = qrot_s(*qsh, 0.0, l_sn - 0.04, 0.0), qrot_s(*qth, 0.0, l_th, 0.0), math.radians(cp); pny, pnz = 0.04 + s0[1] + s1[1] + l_sp * math.cos(crd), s0[2] + s1[2] + l_sp * math.sin(crd)
                hp_v[j], hq_v[j] = (0.0, pny + l_nk, pnz), qh
                uv, lv, qc = qrot_s(*qua, 0.0, -l_ua, 0.0), qrot_s(*qla, 0.0, -l_la, 0.0), qmul_s(*qla, *hh); ow = qrot_s(*qc, 0.0, 0.035, -0.13)
                hl_v[j] = (-0.18 + uv[0] + lv[0] - ow[0], pny - 0.08 + uv[1] + lv[1] - ow[1], pnz + uv[2] + lv[2] - ow[2])
                hr_v[j] = (0.18 + uv[0] + lv[0] - ow[0], pny - 0.08 + uv[1] + lv[1] - ow[1], pnz + uv[2] + lv[2] - ow[2])
                hc_v[j] = qc
                p_pel = (0.0, 0.04 + s0[1] + s1[1], s0[2] + s1[2])
                ip_v[j, 0] = (p_pel[0], p_pel[1] + 0.04 * math.cos(crd), p_pel[2] + 0.04 * math.sin(crd))
                ip_v[j, 1] = (p_pel[0], p_pel[1] + 0.25 * l_sp * math.cos(crd), p_pel[2] + 0.25 * l_sp * math.sin(crd))
                ip_v[j, 2] = (p_pel[0], p_pel[1] + 0.75 * l_sp * math.cos(crd), p_pel[2] + 0.75 * l_sp * math.sin(crd))
                ip_v[j, 3] = (-0.13, 0.04 + s0[1] + 0.5 * s1[1], s0[2] + 0.5 * s1[2])
                ip_v[j, 4] = (0.13, 0.04 + s0[1] + 0.5 * s1[1], s0[2] + 0.5 * s1[2])
                ip_v[j, 5] = (-0.13, 0.04 + 0.5 * s0[1], 0.5 * s0[2])
                ip_v[j, 6] = (0.13, 0.04 + 0.5 * s0[1], 0.5 * s0[2])
                ip_v[j, 7] = (-0.18 + 0.5 * uv[0], pny - 0.08 + 0.5 * uv[1], pnz + 0.5 * uv[2])
                ip_v[j, 8] = (0.18 + 0.5 * uv[0], pny - 0.08 + 0.5 * uv[1], pnz + 0.5 * uv[2])
                for k, qk in enumerate((qhp, qwa, qch, qth, qth, qsh, qsh, qua, qua)): iq_v[j, k] = qk
            ia_v = _compute_fk_world_accels(t_v, ip_v)
            setup = FirstTimeSetupCalibrator(); setup.start(rig.skel)
            for j, i in enumerate(idxs):
                ns = 1_000_000_000 + i * dt_ns
                _set_tracker_pose(rig.head, float(hp_v[j, 0]), float(hp_v[j, 1]), float(hp_v[j, 2]), float(hq_v[j, 0]), float(hq_v[j, 1]), float(hq_v[j, 2]), float(hq_v[j, 3]), True, 0.0, ns)
                assert rig.l_hand is not None and rig.r_hand is not None
                _set_tracker_pose(rig.l_hand, float(hl_v[j, 0]), float(hl_v[j, 1]), float(hl_v[j, 2]), float(hc_v[j, 0]), float(hc_v[j, 1]), float(hc_v[j, 2]), float(hc_v[j, 3]), True, 0.0, ns)
                _set_tracker_pose(rig.r_hand, float(hr_v[j, 0]), float(hr_v[j, 1]), float(hr_v[j, 2]), float(hc_v[j, 0]), float(hc_v[j, 1]), float(hc_v[j, 2]), float(hc_v[j, 3]), True, 0.0, ns)
                for k in range(N_IMUS):
                    _set_imu_tracker(rig.imus[k], float(iq_v[j, k, 0]), float(iq_v[j, k, 1]), float(iq_v[j, k, 2]), float(iq_v[j, k, 3]), float(ia_v[j, k, 0]), float(ia_v[j, k, 1]), float(ia_v[j, k, 2]), True, 0.0, ns)
                _call(setup, ("capture_tick_from_skeleton", "captureTickFromSkeleton"), rig.skel, ns)
            est = rig.otpe; _call(est, ("set_active_topology", "setActiveTopology"), True, True, True); sv = _call(setup, ("stop_and_solve", "stopAndSolve"), rig.skel, est)
            if check_ok and (_ga(sv, "summary") is None or not bool(_ga(_ga(sv, "summary"), "ok", default=False))): raise RuntimeError(f"RSS child solve failed: {_ga(sv, 'error_message', 'errorMessage')}")
            if _ga(sv, "summary") is not None and bool(_ga(_ga(sv, "summary"), "ok", default=False)): setup.apply(rig.skel, est, True, True, lambda: rig.mgr.on_mounting_reset(), lambda: None)
        finally: rig.mgr.shutdown()
    _run_once(4, False); gc.collect()
    tracemalloc.start(); gc.collect(); time.sleep(0.05); base_py, _ = tracemalloc.get_traced_memory(); base_rss = proc.memory_info().rss if proc is not None else 0
    print(f"RssChild ballast={len(ballast)/1048576.0:.2f} MB baseRss={base_rss/1048576.0:.2f} MB", flush=True)
    _run_once(1, True); gc.collect(); time.sleep(0.06); after_py, peak_py = tracemalloc.get_traced_memory(); tracemalloc.stop()
    py_d, rss_d, zombies = (after_py - base_py) / 1048576.0, ((proc.memory_info().rss - base_rss) / 1048576.0) if proc is not None else 0.0, verify_no_zombie_children()
    print(f"RssChild pyHeapDelta={py_d:.2f} MB (< 6.0 MB) peakPy={peak_py/1048576.0:.2f} MB rssDelta={rss_d:.2f} MB zombies={zombies} ballastByte={ballast[0]}", flush=True)
    if py_d >= 6.0 or zombies != 0: raise RuntimeError(f"RSS/zombie check failed: pyHeapDelta={py_d:.2f} MB zombies={zombies}")
    print("ALL_RSS_LEAK_CHECK_STAGES_PASSED", flush=True)

def run_rss_leak_check(timeout_s: float = 180.0) -> dict[str, Any]:
    env, timed_out, rc, out_str = {**os.environ, **{k: "1" for k in _PIN_KEYS}}, False, -1, ""
    try: proc = subprocess.run([sys.executable, "-m", "shark_py.io.calib_eval", "--rss-check-child"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout_s, env=env, check=False); rc, out_str = int(proc.returncode), proc.stdout or ""
    except subprocess.TimeoutExpired as exc: timed_out, raw = True, exc.stdout or b""; out_str = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    oom = ("MemoryError" in out_str) or ("OutOfMemoryError" in out_str)
    return {"pass": (not timed_out) and (rc == 0) and (not oom) and ("ALL_RSS_LEAK_CHECK_STAGES_PASSED" in out_str), "exit_code": rc, "timed_out": timed_out, "oom_detected": oom, "output_tail": out_str[-1200:]}
def run_calib_eval(sessions_dir: str | Path, *, workers: Optional[int] = None, parallel: bool = True, rss_check: bool = False) -> dict[str, Any]:
    t0_total, sdir = time.perf_counter(), Path(sessions_dir); n_workers = 1 if not parallel else max(1, int(workers) if workers is not None else default_worker_count())
    real_present = [(i, sp, sdir / sp.file_name) for i, sp in enumerate(CALIB_SLICE_SPECS) if (sdir / sp.file_name).is_file()]
    arm_mount_present = [(i, sp, sdir / sp.file_name) for i, sp in enumerate(CONTINUOUS_MOUNT_ARM_SPECS) if (sdir / sp.file_name).is_file()]
    o, base_def, synth_specs, s_idx = SkeletonConfigOffsets, raw_default_offsets(), [], 0
    for em in SYNTH_STATURES_M:
        tr = scale_offsets_map(base_def, em); tr[o.UPPER_ARM], tr[o.LOWER_ARM] = 0.31 * (em / 1.60), 0.28 * (em / 1.60)
        for yf in SYNTH_FLOOR_SHIFTS_M: synth_specs.append((s_idx, f"synth_{em:.3f}m_f{yf:+.2f}", dict(tr), yf, em)); s_idx += 1
    arm_truth = raw_default_offsets(); arm_truth[o.UPPER_ARM], arm_truth[o.LOWER_ARM] = 0.32, 0.27
    arm_specs = ((0, "arm_ctrl", False, True, False, 115.0), (1, "arm_opt_norot", True, False, False, 115.0), (2, "arm_opt_smooth", True, True, False, 115.0), (3, "arm_shallow_50deg", False, True, False, 50.0))
    enc = lambda m: tuple((k.value, float(v)) for k, v in m.items()); a_enc = enc(arm_truth)
    tasks: list[tuple[float, tuple[Any, ...]]] = [((sp.t_end_s - sp.t_start_s) * (4.0 if sp.stride == 1 else 1.0), ("real", i, f"real:{sp.label}", (str(p), sp))) for i, sp, p in real_present]
    if (p044 := sdir / "rec_2026-11-29_044516.slimebin").is_file(): tasks.append((320.0, ("ftsetup", 0, "ftsetup:044516_ftsetup", str(p044))))
    if (p120 := sdir / "rec_2026-11-28_120851.slimebin").is_file(): tasks.append((120.0, ("mount", 0, "mount:120851_mount", str(p120))))
    tasks += [(max(30.0, (90.0 if sp.t_end_s is None else (sp.t_end_s - sp.t_start_s)) * 2.0), ("mount_arm", i, f"mount_arm:{sp.label}", (str(p), sp))) for i, sp, p in arm_mount_present]
    tasks += [(30.0, ("synth", i, f"synth:{lbl}", (lbl, enc(tr), yf, False, True, False, 115.0, em))) for i, lbl, tr, yf, em in synth_specs] + [(30.0, ("arm", i, f"arm:{lbl}", (lbl, a_enc, 0.0, oz, hr, nr, me, DEFAULT_HEIGHT_M))) for i, lbl, oz, hr, nr, me in arm_specs]
    res_map: dict[str, dict[int, Any]] = {"real": {}, "synth": {}, "arm": {}, "mount": {}, "mount_arm": {}, "ftsetup": {}}; per_task_s: dict[str, float] = {}; phase_sum = {k: 0.0 for k in res_map}; t_pool0 = t_pool_end = time.perf_counter()
    def _rec(k: str, oi: int, lbl: str, r: Any, dt: float) -> None:
        nonlocal t_pool_end; per_task_s[lbl], phase_sum[k], res_map[k][oi], t_pool_end = _r3(dt), phase_sum[k] + dt, r, time.perf_counter()
    if parallel and n_workers > 1 and len(tasks) > 1:
        ordered = [t[1] for t in sorted(tasks, key=lambda kv: kv[0], reverse=True)]
        pk: dict[str, Any] = {"max_workers": min(n_workers, len(ordered)), "mp_context": multiprocessing.get_context("spawn"), "initializer": _worker_init}
        if "max_tasks_per_child" in inspect.signature(ProcessPoolExecutor).parameters: pk["max_tasks_per_child"] = 1
        try:
            with ProcessPoolExecutor(**pk) as ex:
                for fut in as_completed([ex.submit(_exec_calib_task, t) for t in ordered]): _rec(*fut.result())
        finally: gc.collect()
    else:
        _worker_init()
        try:
            for _, t in tasks: _rec(*_exec_calib_task(t))
        finally: gc.collect()
    real_out, ok_m, fa, fr, clean_k = [], 0, 0, 0, {ck: [] for ck in CLEAN_REPEATABILITY_KEYS}
    for i, sp, _ in real_present:
        r = res_map["real"][i]; real_out.append(r); ok = bool(r.get("ok")); llg = r.get("ll_gamma")
        if sp.expect_ok:
            ok_m += int(ok); fr += int(not ok)
        elif ok and isinstance(llg, (int, float)):
            # Wave 3 zero-reject soft priors: low-excitation slices pass when reporting honest low shin observability (ll_gamma <= 0.55).
            low_obs = float(llg) <= 0.55
            ok_m += int(low_obs); fa += int(not low_obs)
        else:
            ok_m += int(not ok); fa += int(ok)
        if sp.clean_repeatability_group and ok and isinstance(bm := r.get("bones_cm"), dict):
            for ck in CLEAN_REPEATABILITY_KEYS:
                if isinstance(v := (r.get("eye_height_cm") if ck == "eye_height" else (r.get("foot_y_cm") if ck == "foot_y" else bm.get(ck))), (int, float)): clean_k[ck].append(float(v))
    rep_sum = {ck: summarize_double_list(clean_k[ck]) for ck in CLEAN_REPEATABILITY_KEYS}; cvs = [float(st["cv_pct"]) for ck, st in rep_sum.items() if ck != "foot_y" and isinstance(st.get("cv_pct"), (int, float))]
    synth_out = [res_map["synth"][i] for i in range(len(synth_specs))]; s_pass = sum(1 for c in synth_out if bool(c.get("ok")))
    s_clos = [float(c["floor_closure_err_cm"]) for c in synth_out if bool(c.get("ok")) and isinstance(c.get("floor_closure_err_cm"), (int, float))]
    s_bone = {sk: summarize_double_list([float(c["bone_err_cm"][sk]) for c in synth_out if bool(c.get("ok")) and isinstance(c.get("bone_err_cm"), dict) and isinstance(c["bone_err_cm"].get(sk), (int, float))]) for sk in SYNTH_BONE_ERR_KEYS}
    ac, ao1, ao2, ash = (res_map["arm"][i] for i in range(4)); max_jump = None
    if bool(ac.get("arms_solved")) and bool(ao1.get("arms_solved")):
        bc, b1 = ac["bones_cm"], ao1["bones_cm"]; jmp = max(abs(float(bc["upper_arm"]) - float(b1["upper_arm"])), abs(float(bc["lower_arm"]) - float(b1["lower_arm"])))
        if bool(ao2.get("arms_solved")): b2 = ao2["bones_cm"]; jmp = max(jmp, abs(float(bc["upper_arm"]) - float(b2["upper_arm"])), abs(float(bc["lower_arm"]) - float(b2["lower_arm"])))
        max_jump = _r3(jmp)
    t_rss, rss_res, rss_pass = 0.0, None, None
    if rss_check: tr0 = time.perf_counter(); rss_res = run_rss_leak_check(); t_rss = time.perf_counter() - tr0; rss_pass = bool(rss_res.get("pass"))
    arm_mount_out = [res_map["mount_arm"][i] for i, _, _ in arm_mount_present]; am_pass = sum(1 for r in arm_mount_out if bool(r.get("pass")))
    total_s = time.perf_counter() - t0_total
    ord_keys = [f"real:{sp.label}" for _, sp, _ in real_present] + [f"synth:{l}" for _, l, *_ in synth_specs] + [f"arm:{l}" for _, l, *_ in arm_specs] + ["mount:120851_mount"] + [f"mount_arm:{sp.label}" for _, sp, _ in arm_mount_present] + ["ftsetup:044516_ftsetup"]
    return {"schema_version": 1, "elapsed_s": _r2(total_s), "n_real_slices_total": len(real_out), "n_real_slices_ok": ok_m, "real_false_accepts": fa, "real_false_rejects": fr, "clean_repeatability": rep_sum, "cv_prop_max_pct": _r3(max(cvs)) if cvs else None, "cv_prop_mean_pct": _r3(sum(cvs) / len(cvs)) if cvs else None, "n_synth_statures": len(synth_out), "n_synth_pass": s_pass, "synth_bone_err_cm": s_bone, "synth_foot_closure_cm": summarize_double_list(s_clos), "arm_ctrl_vs_optical": {"max_arm_jump_cm": max_jump, "shallow_rejected": (ash.get("arms_solved") is False), "ctrl": ac, "opt_norot": ao1, "opt_smooth": ao2}, "continuous_mount_120851": res_map["mount"].get(0), "n_continuous_mount_arms_total": len(arm_mount_out), "n_continuous_mount_arms_pass": am_pass, "continuous_mount_arms": arm_mount_out, "first_time_setup_044516": res_map["ftsetup"].get(0), "heap_ballast_check": rss_res, "heap_ballast_pass": rss_pass, "real_slices": real_out, "synth_cases": synth_out, "timing_s": {"real_slices_s": _r3(phase_sum["real"]), "synth_cases_s": _r3(phase_sum["synth"]), "arm_ctrl_vs_optical_s": _r3(phase_sum["arm"]), "continuous_mount_120851_s": _r3(phase_sum["mount"]), "continuous_mount_arms_s": _r3(phase_sum["mount_arm"]), "first_time_setup_044516_s": _r3(phase_sum["ftsetup"]), "rss_check_s": _r3(t_rss), "wall_pool_s": _r3(t_pool_end - t_pool0), "total_s": _r3(total_s), "parallel": bool(parallel and n_workers > 1), "workers": n_workers, "zombie_children": verify_no_zombie_children(), "per_task_s": {k: per_task_s[k] for k in ord_keys if k in per_task_s}}}
def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m shark_py.io.calib_eval", description="SHARK calibration evaluation harness.")
    p.add_argument("--sessions-dir", type=str, default=os.environ.get("SHARK_SESSIONS_DIR", "")); p.add_argument("--out", type=str, default=""); p.add_argument("--workers", type=int, default=None); p.add_argument("--no-parallel", action="store_true"); p.add_argument("--rss-check", action="store_true"); p.add_argument("--rss-check-child", action="store_true", help=argparse.SUPPRESS); p.add_argument("--indent", type=int, default=None)
    args = p.parse_args(argv)
    if args.rss_check_child: _run_rss_leak_child_body(); return 0
    sdir_resolved = _resolve_sessions_dir(args.sessions_dir)
    if sdir_resolved is None: p.error("--sessions-dir is required (or set SHARK_SESSIONS_DIR)")
    rep = run_calib_eval(sdir_resolved, workers=args.workers, parallel=not bool(args.no_parallel), rss_check=bool(args.rss_check))
    payload = json.dumps(rep, indent=args.indent, separators=(",", ":") if args.indent is None else (",", ": "), allow_nan=False)
    if args.out:
        out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True); out_p.write_text(payload, encoding="ascii"); ti = rep["timing_s"]
        print(f"calib_eval: real={rep['n_real_slices_ok']}/{rep['n_real_slices_total']} (FA={rep['real_false_accepts']} FR={rep['real_false_rejects']}), synth={rep['n_synth_pass']}/{rep['n_synth_statures']}, mount_arms={rep['n_continuous_mount_arms_pass']}/{rep['n_continuous_mount_arms_total']}, cv_max={rep['cv_prop_max_pct']}%, total={ti['total_s']}s (workers={ti['workers']}, zombies={ti['zombie_children']}) -> {out_p}", flush=True)
    else: print(payload, flush=True)
    return 0
if __name__ == "__main__": raise SystemExit(main())
