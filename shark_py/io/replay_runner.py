"""Headless deterministic SHARK replay runners: Etalon, RefSeeded/Equalize, batch & CLI.

All JIT NamedTuples live strictly in imported library modules (ik_heading_manager.py,
slimebin_feeder.py, slimevr/*, shark/*) to guarantee Numba .nbc cache hits across processes.
"""
from __future__ import annotations

import argparse, dataclasses, gc, importlib, json, math, os, threading, time
from array import array
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, make_dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence
import numpy as np
from shark_py.shark.arm_acquisition import ArmAcquisition

from shark_py.io.slimebin_feeder import (
    HR_FLAG_PAUSE_TRACKING,
    LIVE_FLAG_SWAP_ACTIVE,
    OUT_F64_HD_MIN_W, OUT_F64_MAX_MOUNT_DEG, OUT_F64_MAX_STRETCH_MM,
    OUT_F64_MAX_YAW_DEG, OUT_F64_T0_MAX_ERR_DEG, OUT_F64_T_ALL_GREEN_S,
    OUT_I64_GLITCH_HOLD_EVENTS, OUT_I64_HD_ACTIVE_TICKS, OUT_I64_HD_DAMPED_TICKS,
    OUT_I64_HMD_LOST_EVENTS, OUT_I64_LAST_NS, OUT_I64_NAN_COUNT, OUT_I64_N_REPLAYED,
    OUT_I64_N_WRITTEN, OUT_I64_SD_ACTIVE_TICKS, OUT_I64_SD_MAX_ACTIVE_COUNT,
    OUT_I64_STALL_HOLD_EVENTS, OUT_U8_EVER_SHIFT, OUT_U8_EVER_SWAP,
    SB_I64_T0_NS, allocate_live_pose_out, build_slimebin_arrays,
    load_slimebin, lookup_seg_psi_njit, resolve_meta_hand_conn, write_live_pose_bulk,
)
from shark_py.shark.analytical_smooth_spine import SP_U8_ENABLED
from shark_py.shark.auto_heading_recovery import (
    AHR_B_CAL_EDGE_LOCKED, AHR_B_SVF_MASK,
    AHR_F_CAL_AC_RMS, AHR_F_CAL_CH_INFO, AHR_F_CAL_CH_YAW, AHR_F_ELAPSED_SINCE_RESET_S,
    AHR_F_LAST_UP_FRAC, AHR_F_PREP_NOW_S, AHR_F_PREP_T_UP, AHR_F_PREP_UP_F, AHR_F_SVF_CH_INFO,
    AHR_I_CAL_N25_LOCKED, AHR_I_EQ_EPOCH, AHR_I_LAST_5HZ_NS, AHR_I_OPTICAL_6DOF_MASK,
    AHR_I_PREP_EN25, AHR_I_RECENTER_EPOCH, AHR_I_RESET_EPOCH, AHR_I_RING5_N, AHR_I_RING5_W,
    AHR_META_DROP_MASK_BITS, AHR_META_EFF_T, AHR_META_EQ_EPOCH, AHR_META_LEN,
    AHR_META_RECENTER_EPOCH, AHR_META_RESET_EPOCH, AHR_META_WS_CRC64,
    AHR_U_CAL_CH_LOCKED, AHR_U_CAL_LOCKED, AHR_U_ENABLED, AHR_U_LAST_SVF_BAND_OK, AHR_U_RECENT_POSTURE_HOLD,
    CAL_WINDOW_MAX_S, MIN_EDGE_INFO, RING_5HZ_CAP,
    ahr_bump_eq_epoch_njit, ahr_finish_infer_njit, ahr_finish_infer_yc_njit, ahr_prepare_infer_njit,
)
from shark_py.shark.bg_reference_estimator import (
    BG_PI_PUBLISH_AT_NS, BG_PU_VALID,
    BG_SF_SNAP_ARM_PSI_L, BG_SF_SNAP_ARM_PSI_R,
    BG_SU_SNAP_ARM_ANCHORED_L, BG_SU_SNAP_ARM_ANCHORED_R, BG_SU_SNAP_ARM_STATE_VALID,
    bgref_advance_publish_njit, bgref_invalidate_pending_njit,
    bgref_set_frozen_online_strap_njit,
    bgref_snapshot_for_solve_njit, bgref_solve_window_njit, bgref_solve_window_yc_njit,
)
from shark_py.shark.high_disturbance_filter import K9_U_ENABLED
from shark_py.shark.ik_heading_manager import (
    CFG_F_BG_STRIDE_S, CFG_F_LEN, CFG_F_TR_STEP, CFG_F_TR_T0, CFG_F_TR_T1, CFG_F_YAW_D_BASE,
    CFG_I_ASYNC_SWAP, CFG_I_BG_EN, CFG_I_DUMP_LV2, CFG_I_ENFORCE_C, CFG_I_IS_6T, CFG_I_LEN,
    CFG_I_LT_EN, CFG_I_REF_SEEDED, CFG_I_RUN_SA, CFG_I_SHARK_EN, CFG_I_SKEL_HAS_LH, CFG_I_SKEL_HAS_RH,
    CFG_I_TRACE_EN, EVT_AH_TINYORI, EVT_BGREF_APPLY, EVT_BGREF_TRIGGER, EVT_DONE,
    EVT_PAUSE_CHANGE, EVT_POLARITY_CHANGED, EVT_RECENTER_SYNC, EVT_RESET, EVT_SWAP_EVAL,
    RUN_F_COS_PSI_BASE, RUN_F_CUR_T_S, RUN_F_LEN, RUN_F_NEXT_INFER_S, RUN_F_NEXT_SWAP_S,
    RUN_F_REC_DATA_BASE, RUN_F_SIN_PSI_BASE, RUN_F_SLIP_T_BASE,
    RUN_I_AH_INGEST_CALLS, RUN_I_AH_STATE_CODE, RUN_I_AH_SVF_BAND_OK,
    RUN_I_BG_HAS_PENDING, RUN_I_BG_IN_FLIGHT, RUN_I_BG_PUBLISH_AT_NS,
    RUN_I_COMP_LT_CALLS, RUN_I_CUR_FLAGS, RUN_I_CUR_NOW_NS, RUN_I_CUR_RC, RUN_I_FEED_CALLS, RUN_I_LEN,
    RUN_I_OTPE_CALLS, RUN_I_OUT_IDX, RUN_I_POL_CHANGED_MASK, RUN_I_PREV_NS, RUN_I_PREV_RC, RUN_I_REC_COUNT,
    RUN_I_REC_FRAME_BASE, RUN_I_SKEL_CALLS, RUN_I_SLIP_COUNT, RUN_I_SLIP_EDGE_BASE,
    RUN_I_SPINE_CALLS, RUN_I_TR_COUNT, TRACE_F64_COLS, TRACE_I64_COLS,
    _compute_ah_state_code_njit, build_pipeline_bundle, build_seam_runtime, build_speculative_5hz_njit,
)
from shark_py.shark.replay_loop_kernel import step_chunk_njit
from shark_py.shark.ik_math import hmd_yaw_rad, vertical_yaw_rad_from_mat3
from shark_py.shark.live_swap_monitor import (
    SW_I64_MIN_DT_NS, SW_U8_ACTIVE_ALERT, SW_U8_CLEAR_ALERT_PENDING, live_swap_snapshot_njit,
)
from shark_py.shark.online_mounting import OM_SF_YAW_COMP, OM_SI_OPT, OM_U8_ENABLED
from shark_py.shark.otpe import (
    U_ENABLED as OTPE_U_ENABLED,
    otpe_copy_heading_snapshot_njit, otpe_copy_online_strap_snapshot_njit,
    otpe_get_expected_eye_height_njit, otpe_get_online_strap_version_njit,
    otpe_is_torso_leg_all_green_njit,
)
from shark_py.shark.posture_and_standing import (
    PS_F_Y_STAND, PS_I_Y_STAND_N, PS_U_Y_STAND_VALID,
    expected_eye_height_from_offsets_njit,
)
from shark_py.shark.seated_lying_drift import SD_U8_ENABLED, seated_drift_feed_svf_njit
from shark_py.shark.session_shift_detector import SH_U8_ENABLED
from shark_py.shark.tracker_accel_polarity import AP_I64_TRUSTED_MASK, AP_U8_ENABLED
from shark_py.slimevr.human_skeleton import (
    HumanSkeleton, SkeletonConfigOffsets, SkeletonConfigToggles, U_PAUSE_TRACKING,
)
from shark_py.slimevr.leg_tweaks import LT_F64_FLOOR_LEVEL, LegTweaks, LegTweaksConfig
from shark_py.slimevr.math_quat import DEG_TO_RAD, RAD_TO_DEG, f32, qmul_s, qto_mat3_s
from shark_py.slimevr.tracker import (
    F_POL_OK, F_SEND, NUM_EDGES, NUM_IMUS, SPINE_OUT_DIM, TOTAL_EDGE_SLOTS,
    Tracker, TrackerDataType, TrackerPosition, TrackerStatus,
)

N_IMU, N_EDGES, N_MOUNT_SLOTS = NUM_IMUS, NUM_EDGES, 7
DEFAULT_BG_REF_STRIDE_S, DEFAULT_BG_REF_LAG_S, DEFAULT_BG_REF_LATENCY_S = 15.0, 15.0, 0.5
SLOTS_9T, SLOTS_6T, ABSENT_6T_SLOTS = (0, 1, 2, 3, 4, 5, 6, 7, 8), (0, 2, 3, 4, 5, 6), (1, 7, 8)
HR_FLAG_HMD_CONN, HR_FLAG_L_HAND_CONN, HR_FLAG_R_HAND_CONN, HR_FLAG_IMU_CONN_BASE = 1 << 12, 1 << 13, 1 << 14, 15
AH_STATE_TO_CODE = {"WARMING": 0, "CORRECTING": 1, "MONITORING": 2, "PAUSED_POSTURE": 3, "RESET": 4}
IMU_NAMES = ("HIP", "WAIST", "CHEST", "LEFT_UPPER_LEG", "RIGHT_UPPER_LEG", "LEFT_LOWER_LEG", "RIGHT_LOWER_LEG", "LEFT_UPPER_ARM", "RIGHT_UPPER_ARM")
TRACE_SLOT_NAMES = ("hip", "waist", "chest", "l_th", "r_th", "l_sh", "r_sh", "l_ua", "r_ua")
TRACE_CSV_HEADER = "t_s,frame,rc,hmd_yaw_deg,hmd_y_m,paused_posture,sideways_gaze,bg_seq,k9_damped_count" + "".join(f",raw_yaw_{s},applied_yaw_{s},online_yaw_{s},bg_delta_{s},strap_green_{s},disturbed_{s}" for s in TRACE_SLOT_NAMES) + "\n"
_POS_MAP = {n: TrackerPosition[n] for n in ("HEAD", "LEFT_HAND", "RIGHT_HAND", *IMU_NAMES)}
_EDGE_PARENTS, _EDGE_CHILDREN = (0, 1, 0, 0, 3, 4, 2, 2, 0), (1, 2, 3, 4, 5, 6, 7, 8, 2)
_EDGE_NAMES = ("HIP->WAIST", "WAIST->CHEST", "HIP->L_TH", "HIP->R_TH", "L_TH->L_SH", "R_TH->R_SH", "CH->L_UA", "CH->R_UA", "HIP->CHEST")


def _ga(o: Any, *ns: str, default: Any = None) -> Any:
    for n in ns:
        if hasattr(o, n): return getattr(o, n)
    return default


def _cm(o: Any, ns: tuple[str, ...], *a: Any, **kw: Any) -> Any:
    for n in ns:
        if callable(fn := getattr(o, n, None)): return fn(*a, **kw)
    return None


def _round_n(val: float, dec: int) -> float:
    v = float(val)
    if not math.isfinite(v): return 0.0
    sc = 10.0 ** dec
    r = math.floor(v * sc + 0.5) / sc if v >= 0.0 else math.ceil(v * sc - 0.5) / sc
    return 0.0 if r == 0.0 else r


def _round_arr(arr: Sequence[float] | np.ndarray, dec: int) -> list[float]:
    return [_round_n(float(v), dec) for v in arr]


def clean_trace_double(val: float) -> float:
    v = float(val)
    return 0.0 if (not math.isfinite(v) or abs(v) < 1e-12) else v


def _norm_q_xyzw(x: float, y: float, z: float, w: float) -> tuple[float, float, float, float]:
    n2 = x * x + y * y + z * z + w * w
    if n2 <= 1e-12 or not math.isfinite(n2): return 0.0, 0.0, 0.0, 1.0
    inv = 1.0 / math.sqrt(n2)
    return x * inv, y * inv, z * inv, w * inv


class _StageStats:
    __slots__ = ("calls", "total_ns", "max_ns", "_cap", "_samples", "_seen")
    def __init__(self, cap: int) -> None:
        self.calls = self.total_ns = self.max_ns = self._seen = 0
        self._cap, self._samples = max(64, int(cap)), array("Q")
    def record(self, dt: int) -> None:
        self.calls += 1; self.total_ns += dt; self._seen += 1
        if dt > self.max_ns: self.max_ns = dt
        if len(self._samples) < self._cap: self._samples.append(dt)
        elif (slot := (self._seen * 2654435761) % self._seen) < self._cap: self._samples[slot] = dt
    def record_batch(self, calls: int, total_ns: int = 0) -> None:
        if calls <= 0: return
        self.calls += int(calls); self.total_ns += int(total_ns)
        if total_ns > 0:
            avg = total_ns // calls
            if avg > self.max_ns: self.max_ns = avg
    def p95_us(self) -> float:
        if not self._samples: return 0.0
        s = sorted(self._samples)
        return s[min(len(s) - 1, int(0.95 * (len(s) - 1)))] * 1e-3


class StageProfile:
    """MATLAB-style tic/toc per-stage wall-clock profiler with bounded memory."""
    def __init__(self, *, enabled: bool = True, max_samples_per_stage: int = 16384) -> None:
        self.enabled, self._cap, self._stats, self._open, self._t0, self._t1 = bool(enabled), int(max_samples_per_stage), {}, {}, 0, 0
    def start_wall(self) -> None: self._t0, self._t1 = time.perf_counter_ns(), 0
    def stop_wall(self) -> None: self._t1 = time.perf_counter_ns()
    def tic(self, name: str) -> None:
        if self.enabled: self._open[name] = time.perf_counter_ns()
    def toc(self, name: str) -> float:
        if not self.enabled or (t0 := self._open.pop(name, None)) is None: return 0.0
        dt = max(0, time.perf_counter_ns() - t0)
        self._stats.setdefault(name, _StageStats(self._cap)).record(dt)
        return dt * 1e-6
    def record_batch(self, name: str, calls: int, total_ns: int = 0) -> None:
        if self.enabled and calls > 0:
            self._stats.setdefault(name, _StageStats(self._cap)).record_batch(calls, total_ns)
    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        if not self.enabled: yield; return
        self.tic(name)
        try: yield
        finally: self.toc(name)
    def total_wall_ms(self) -> float:
        return 0.0 if self._t0 == 0 else max(0, (self._t1 or time.perf_counter_ns()) - self._t0) * 1e-6
    def to_dict(self) -> dict[str, Any]:
        tot = self.total_wall_ms()
        return {"enabled": self.enabled, "total_wall_ms": round(tot, 3), "stages": {k: {"calls": s.calls, "total_ms": round(s.total_ns * 1e-6, 3), "mean_us": round((s.total_ns / max(1, s.calls)) * 1e-3, 3), "p95_us": round(s.p95_us(), 3), "max_us": round(s.max_ns * 1e-3, 3), "pct_wall": round(100.0 * (s.total_ns * 1e-6) / tot, 2) if tot > 0 else 0.0} for k, s in self._stats.items()}}
    def format_report(self, *, sort_by_total: bool = True) -> str:
        d = self.to_dict()
        if not d["stages"]: return f"StageProfile(wall={d['total_wall_ms']:.1f} ms, no stages)"
        items = sorted(d["stages"].items(), key=lambda kv: kv[1]["total_ms"], reverse=True) if sort_by_total else list(d["stages"].items())
        return "\n".join([f"StageProfile (wall={d['total_wall_ms']:.1f} ms):", *(f"  {k:<32s} calls={s['calls']:>7d} total={s['total_ms']:>8.2f} ms mean={s['mean_us']:>7.1f} us p95={s['p95_us']:>7.1f} us ({s['pct_wall']:>5.1f}%)" for k, s in items)])


ReplayLiveSwapView = make_dataclass("ReplayLiveSwapView", ("active", "dismissed", "message", "primaryLabel", "roleA", "roleB", "snrLr", "wSignedCm", "treeGapScore"), slots=True, frozen=True)
ReplayStatusSnapshot = make_dataclass("ReplayStatusSnapshot", ("autoHeading", "trackerPositionEstimator", "sessionShift", "liveSwap", "backgroundReference"), slots=True, frozen=True)


class ReplayIkHeadingManager:
    """Headless deterministic SHARK coordinator for Etalon & RefSeeded replays."""
    def __init__(self, skeleton: HumanSkeleton) -> None:
        self.skeleton, self.shark_master_enabled, self.live_swap_dismissed, self.prev_pre_update_ns = skeleton, True, False, 0
        _s = lambda m, c: getattr(importlib.import_module(f"shark_py.shark.{m}"), c)
        self.front_end_bus = _s("front_end_signal_bus", "FrontEndSignalBus")()
        self.posture_state = _s("posture_and_standing", "PostureAndStandingState")()
        self.accel_polarity = _s("tracker_accel_polarity", "TrackerAccelPolarityMonitor")(enabled=True)
        self.hmd_recenter_guard, self.otpe = _s("hmd_recenter_guard", "HmdRecenterGuard")(), _s("otpe", "OnlineTrackerPositionEstimator")()
        self.auto_heading, self.high_disturbance = _s("auto_heading_recovery", "AutoHeadingRecovery")(self.otpe), _s("high_disturbance_filter", "HighDisturbanceTrackerFilter")(enabled=False)
        self.analytical_spine = _s("analytical_smooth_spine", "AnalyticalSmoothSpine")(skeleton=skeleton, auto_heading_provider=lambda: self.auto_heading, disturbance_filter_provider=lambda: self.high_disturbance, online_mounting_provider=lambda: self.online_mounting)
        self.online_mounting, self.session_shift = _s("online_mounting", "OnlineMountingEstimator")(), _s("session_shift_detector", "SessionShiftDetector")(recenter_guard=self.hmd_recenter_guard)
        self.live_swap, self.bg_ref = _s("live_swap_monitor", "LiveSwapMonitor")(), _s("bg_reference_estimator", "BackgroundReferenceEstimator")(startBackgroundWorker=False)
        self.latest_snapshot: ReplayStatusSnapshot | None = None
        skeleton.ik_heading_manager = self
    def should_pause_stock_stay_aligned(self) -> bool:
        return bool(self.shark_master_enabled and _cm(self.auto_heading, ("is_operational", "isOperational"), self.skeleton))
    def is_tracker_controlled_by_shark_operational(self, tr: Tracker) -> bool:
        if (not tr.send_data) or tr.is_external_6dof: return False
        pt = self.skeleton.pos_trackers
        if tr in (pt[6], pt[5], pt[4], pt[7], pt[8], pt[9], pt[10]) or ((pt[4] is None or not pt[4].send_data) and tr is pt[3]): return True
        return (tr is pt[15] and bool(_ga(self.auto_heading, "has_left_arm", "hasLeftArm", default=False)) and not tr.needs_reset) or (tr is pt[16] and bool(_ga(self.auto_heading, "has_right_arm", "hasRightArm", default=False)) and not tr.needs_reset)
    def is_tracker_controlled_by_shark(self, tr: Tracker | None) -> bool:
        return bool(tr is not None and tr.send_data and self.should_pause_stock_stay_aligned() and self.is_tracker_controlled_by_shark_operational(tr))
    def is_shark_mounting_calibrated(self) -> bool:
        return bool(_cm(self.auto_heading, ("is_calibrated_mounting_mode", "isCalibratedMountingMode")) or False)
    def get_online_mount_yaw_reset_offset_rad(self, tr: Tracker | None) -> float:
        if (not self.shark_master_enabled) or tr is None or (not tr.send_data) or tr.is_external_6dof or (not bool(getattr(self.online_mounting, "enabled", False))): return 0.0
        pt = self.skeleton.pos_trackers
        slot = (0 if tr is pt[6] else (1 if (pt[6] is not None and pt[6].send_data) else 0) if tr is pt[5] else 2 if (tr is pt[4] or ((pt[4] is None or not pt[4].send_data) and tr is pt[3])) else 3 if tr is pt[7] else 4 if tr is pt[8] else 5 if tr is pt[9] else 6 if tr is pt[10] else -1)
        if slot < 0: return 0.0
        rad = float(_cm(self.online_mounting, ("get_applied_mount_offset_deg", "getAppliedMountOffsetDeg"), slot) or 0.0) * DEG_TO_RAD
        return rad if abs(rad) > 1e-5 else 0.0
    def get_downstream_yaw_rad_for_tracker(self, tr: Tracker | None) -> float:
        if (not self.shark_master_enabled) or tr is None or (not tr.send_data) or tr.is_external_6dof: return 0.0
        pt = self.skeleton.pos_trackers
        slot = (0 if tr is pt[6] else (1 if (pt[6] is not None and pt[6].send_data) else 0) if tr is pt[5] else 2 if (tr is pt[4] or ((pt[4] is None or not pt[4].send_data) and tr is pt[3])) else 3 if tr is pt[7] else 4 if tr is pt[8] else 5 if tr is pt[9] else 6 if tr is pt[10] else 7 if (tr is pt[15] and bool(_ga(self.auto_heading, "has_left_arm", "hasLeftArm", default=False))) else 8 if (tr is pt[16] and bool(_ga(self.auto_heading, "has_right_arm", "hasRightArm", default=False))) else -1)
        if slot < 0: return 0.0
        ah_rad = float(_cm(self.auto_heading, ("get_applied_yaw_rad", "getAppliedYawRad"), slot)) if _cm(self.auto_heading, ("is_applying_live", "isApplyingLive")) else 0.0
        om_rad = float(_cm(self.online_mounting, ("get_yaw_comp_rad", "getYawCompRad"), slot) or 0.0) if slot < 7 else 0.0
        return ah_rad + om_rad
    def pre_update_pose(self, now_ns: int) -> None: self.prev_pre_update_ns = int(now_ns)
    def apply_auto_heading_downstream(self, now_ns: int) -> None:
        if (not self.shark_master_enabled) or not (self.auto_heading.enabled or self.high_disturbance.enabled or self.online_mounting.enabled): return
        stab = bool(_ga(self.hmd_recenter_guard, "is_stabilizing", "isStabilizing", default=False))
        if stab and (int(_ga(self.high_disturbance, "latest_damped_count", "latestDampedCount", default=0)) > 0 or bool(_ga(self.high_disturbance, "is_active", "isActive", default=False))): _cm(self.high_disturbance, ("clear_damped_state", "clearDampedState"))
        _cm(self.auto_heading, ("apply_downstream_with_disturbance_filter", "applyDownstreamWithDisturbanceFilter"), self.skeleton, self.high_disturbance, self.otpe, now_ns, not stab, self.online_mounting)
    def apply_spine_ik(self, now_ns: int) -> None:
        if self.shark_master_enabled and not self.skeleton.pause_tracking: self.analytical_spine.update(now_ns)
    def did_spine_ik_modify_bones(self) -> bool:
        return bool(self.shark_master_enabled and _ga(self.analytical_spine, "did_modify_bones", "did_modify_bones_last_tick", "didModifyBonesLastTick", default=False))
    def post_update_pose(self, _now_ns: int) -> None: pass
    def _build_snapshot(self) -> ReplayStatusSnapshot:
        sw = _ga(self.live_swap, "active_alert", "activeAlert")
        sp = sw.primary if sw is not None else None
        sv = ReplayLiveSwapView(sw is not None, bool(self.live_swap_dismissed or _ga(self.live_swap, "is_dismissed", "isDismissed", default=False)), getattr(sw, "message", None), getattr(sp, "label", None), int(_ga(sp, "role_a", "roleA", default=-1)) if sp else -1, int(_ga(sp, "role_b", "roleB", default=-1)) if sp else -1, float(_ga(sw, "snr_lr", "snrLr", default=0.0)) if sw else 0.0, float(_ga(sw, "w_signed_cm", "wSignedCm", default=0.0)) if sw else 0.0, float(_ga(sw, "tree_gap_score", "treeGapScore", default=0.0)) if sw else 0.0)
        self.latest_snapshot = ReplayStatusSnapshot(_cm(self.auto_heading, ("refresh_snapshot", "refreshSnapshot")), _cm(self.otpe, ("refresh_snapshot", "refreshSnapshot")) or _ga(self.otpe, "last_snapshot", "lastSnapshot"), _cm(self.session_shift, ("snapshot",)), sv, _cm(self.bg_ref, ("get_snapshot", "getSnapshot")))
        return self.latest_snapshot
    def force_refresh_snapshot(self) -> ReplayStatusSnapshot:
        if not self.live_swap_dismissed: _cm(self.live_swap, ("evaluate_if_due", "evaluateIfDue"), (self.prev_pre_update_ns or time.perf_counter_ns()) * 1e-9, yFloorM=float(self.skeleton.leg_tweaks.floor_level) if self.skeleton.leg_tweaks else 0.0)
        return self._build_snapshot()
    def evaluate_live_alerts_now(self, now_ns: int | None = None) -> ReplayStatusSnapshot:
        ns = (self.prev_pre_update_ns or time.perf_counter_ns()) if now_ns is None else int(now_ns)
        if not self.live_swap_dismissed: _cm(self.live_swap, ("evaluate_if_due", "evaluateIfDue"), ns * 1e-9, minEvalIntervalS=0.0, yFloorM=float(self.skeleton.leg_tweaks.floor_level) if self.skeleton.leg_tweaks else 0.0)
        return self._build_snapshot()
    def set_paused_for_tracking(self, paused: bool) -> None:
        if paused:
            self.front_end_bus.reset_continuity()
            self.posture_state.on_pause_or_recenter()
            self.hmd_recenter_guard.reset()
            self.high_disturbance.reset()
            self.accel_polarity.set_paused_for_tracking(True)
        _cm(self.live_swap, ("set_paused_for_tracking", "setPausedForTracking"), bool(paused))
        _cm(self.auto_heading, ("set_paused_for_tracking", "setPausedForTrackingState"), paused)
        _cm(self.bg_ref, ("set_paused_for_tracking", "setPausedForTrackingState"), paused)
    def on_unpause_tracking(self) -> None:
        self.front_end_bus.reset_continuity()
        self.posture_state.on_pause_or_recenter()
        self.accel_polarity.on_unpause_tracking()
        for obj, ns in ((self.hmd_recenter_guard, ("reset",)), (self.high_disturbance, ("reset",)), (self.otpe, ("on_yaw_reset", "onYawReset")), (self.auto_heading, ("on_unpause_tracking", "onUnpauseTracking")), (self.bg_ref, ("on_unpause_tracking", "onUnpauseTracking")), (self.session_shift, ("on_unpause_tracking", "onUnpauseTracking")), (self.live_swap, ("on_unpause_tracking", "onUnpauseTracking")), (self.online_mounting, ("on_recenter_shift", "onYawOrRecenterPause"))): _cm(obj, ns)
    def on_full_reset(self) -> None: _dispatch_reset("full", self.skeleton, self, True, reset_floor=False)
    def on_yaw_reset(self) -> None: _dispatch_reset("yaw", self.skeleton, self, True, reset_floor=False)
    def on_mounting_reset(self, yaw_reset_included: bool = True) -> None: _dispatch_reset("mounting", self.skeleton, self, True, reset_floor=False, yaw_inc=yaw_reset_included)
    def shutdown(self) -> None:
        for obj, ns in ((self.auto_heading, ("stop_worker", "stopWorker")), (self.bg_ref, ("shutdown",)), (self.live_swap, ("release_workspace", "releaseWorkspace"))):
            try: _cm(obj, ns)
            except Exception: pass
    for _cc, _sc in (("sharkMasterEnabled", "shark_master_enabled"), ("accelPolarityMonitor", "accel_polarity"), ("hmdRecenterGuard", "hmd_recenter_guard"), ("trackerPositionEstimator", "otpe"), ("autoHeading", "auto_heading"), ("highDisturbanceFilter", "high_disturbance"), ("analyticalSpine", "analytical_spine"), ("onlineMounting", "online_mounting"), ("sessionShiftDetector", "session_shift"), ("liveSwapMonitor", "live_swap"), ("backgroundReferenceEstimator", "bg_ref"), ("latestSnapshot", "latest_snapshot")):
        locals()[_cc] = property(lambda self, _s=_sc: getattr(self, _s))
    for _cc, _sc in (("isSharkMountingCalibrated", "is_shark_mounting_calibrated"), ("getOnlineMountYawResetOffsetRad", "get_online_mount_yaw_reset_offset_rad"), ("shouldPauseStockStayAligned", "should_pause_stock_stay_aligned"), ("isTrackerControlledBySharkOperational", "is_tracker_controlled_by_shark_operational"), ("isTrackerControlledByShark", "is_tracker_controlled_by_shark"), ("getDownstreamYawRadForTracker", "get_downstream_yaw_rad_for_tracker"), ("applyAutoHeadingDownstream", "apply_auto_heading_downstream"), ("applySpineIk", "apply_spine_ik"), ("didSpineIkModifyBones", "did_spine_ik_modify_bones"), ("forceRefreshSnapshot", "force_refresh_snapshot"), ("evaluateLiveAlertsNow", "evaluate_live_alerts_now"), ("onUnpauseTracking", "on_unpause_tracking"), ("onFullReset", "on_full_reset"), ("onYawReset", "on_yaw_reset"), ("onMountingReset", "on_mounting_reset")):
        locals()[_cc] = locals()[_sc]


def make_replay_tracker(tracker_num: int, name: str, position_name: str, *, has_position: bool, allow_reset: bool, is_hmd: bool) -> Tracker:
    is_imu = (not is_hmd) and (not has_position)
    return Tracker(id=int(tracker_num), name=str(name), position=_POS_MAP[position_name], status=TrackerStatus.OK, has_rot=True, has_pos=bool(has_position), has_acc=is_imu, is_imu=is_imu, allow_reset=bool(allow_reset), allow_mounting=bool(allow_reset), is_hmd=bool(is_hmd), data_type=TrackerDataType.ROTATION)


def build_offsets_map(meta: Mapping[str, Any] | None) -> dict[SkeletonConfigOffsets, float]:
    bo = meta.get("boneOffsets") if isinstance(meta, Mapping) else None
    return {o: f32(float(bo[o.config_key]) if (isinstance(bo, Mapping) and isinstance(bo.get(o.config_key), (int, float)) and math.isfinite(float(bo[o.config_key]))) else float(o.default_value)) for o in SkeletonConfigOffsets}


def apply_meta_skeleton_config(skel: HumanSkeleton, meta: Mapping[str, Any] | None, *, leg_tweaks_enabled: bool) -> tuple[bool, bool]:
    cfg = meta.get("config") if isinstance(meta, Mapping) else None
    togs = cfg.get("toggles") if isinstance(cfg, Mapping) else None
    lt_s = float(cfg["legTweaksCorrectionStrength"]) if (isinstance(cfg, Mapping) and isinstance(cfg.get("legTweaksCorrectionStrength"), (int, float)) and math.isfinite(float(cfg["legTweaksCorrectionStrength"]))) else 0.3
    skel.leg_tweaks = LegTweaks(skel, LegTweaksConfig(correction_strength=f32(lt_s)))
    for tgl in SkeletonConfigToggles:
        skel.set_toggle(tgl, bool(togs[tgl.config_key]) if (isinstance(togs, Mapping) and tgl.config_key in togs) else bool(tgl.default_value))
    skel.leg_tweaks.update_config()
    skel.leg_tweaks.set_enabled(bool(leg_tweaks_enabled))
    return bool(skel.toggles[int(SkeletonConfigToggles.ENFORCE_CONSTRAINTS)]), (bool(cfg["rigidPipEnabled"]) if (isinstance(cfg, Mapping) and "rigidPipEnabled" in cfg) else True)


def _write_trace_arrays_csv(path: Path, tf64: np.ndarray, ti64: np.ndarray, n_rows: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [TRACE_CSV_HEADER]
    for r in range(n_rows):
        fv, iv = tf64[r], ti64[r]
        parts = [f"{clean_trace_double(fv[0]):.6f},{int(iv[0])},{int(iv[1])},{clean_trace_double(fv[1]):.3f},{clean_trace_double(fv[2]):.4f},{int(iv[2])},{int(iv[3])},{int(iv[4])},{int(iv[5])}"]
        for k in range(N_IMU):
            parts.append(f",{clean_trace_double(fv[3 + k]):.3f},{clean_trace_double(fv[12 + k]):.3f},{clean_trace_double(fv[21 + k]):.3f},{clean_trace_double(fv[30 + k]):.3f},{int(iv[6 + k])},{int(iv[15 + k])}")
        lines.append("".join(parts) + "\n")
    path.write_text("".join(lines), encoding="ascii", newline="\n")


def _dispatch_reset(r_type: str, skel: HumanSkeleton, mgr: ReplayIkHeadingManager, bg_en: bool, *, reset_floor: bool = True, yaw_inc: bool = True, force_latch_yaw_comp: bool = False) -> None:
    rl = r_type.lower()
    if hasattr(mgr, "front_end_bus"):
        mgr.front_end_bus.reset_continuity()
    if hasattr(mgr, "posture_state"):
        mgr.posture_state.on_pause_or_recenter()
    if rl in ("full", "mounting"):
        if hasattr(mgr, "accel_polarity"):
            if rl == "full":
                _cm(mgr.accel_polarity, ("on_full_reset", "onFullReset"))
            else:
                _cm(mgr.accel_polarity, ("on_mounting_reset", "onMountingReset"), yaw_inc)
        _cm(mgr.otpe, ("on_full_reset", "onMountingOrFullReset"), skel)
        if rl == "full":
            _cm(mgr.auto_heading, ("on_full_reset", "onFullReset"))
            _cm(mgr.session_shift, ("on_full_reset", "onFullReset"))
            if bg_en: _cm(mgr.bg_ref, ("on_full_reset", "onFullReset"))
            if reset_floor and skel.leg_tweaks is not None: skel.leg_tweaks.reset_floor_level()
        else:
            _cm(mgr.auto_heading, ("on_mounting_reset", "onMountingReset"), yaw_inc)
            _cm(mgr.session_shift, ("on_mounting_reset", "onMountingReset"))
            if bg_en: _cm(mgr.bg_ref, ("on_mounting_reset", "onMountingReset"), yaw_inc)
        for obj, ns in ((mgr.high_disturbance, ("on_full_reset", "reset")), (mgr.analytical_spine, ("on_full_reset", "reset")), (mgr.online_mounting, ("on_full_reset", "reset")), (mgr.live_swap, ("reset",))):
            _cm(obj, ns)
    else:
        if hasattr(mgr, "accel_polarity"):
            _cm(mgr.accel_polarity, ("on_yaw_reset", "onYawReset"))
        _cm(mgr.otpe, ("on_yaw_reset", "onYawReset"), float(getattr(type(mgr.otpe), "RESET_WARMUP_S", 1.5)))
        _cm(mgr.auto_heading, ("on_yaw_reset", "onYawReset"))
        _cm(mgr.session_shift, ("on_yaw_reset", "onYawReset"))
        if bg_en: _cm(mgr.bg_ref, ("on_yaw_reset", "onYawReset"))
        _cm(mgr.high_disturbance, ("on_recenter_shift", "onYawOrRecenterReset"))
        cal_mode = bool(_cm(mgr.auto_heading, ("is_calibrated_mounting_mode", "isCalibratedMountingMode")) or False)
        latch_yc = True if force_latch_yaw_comp else (not cal_mode)
        _cm(mgr.online_mounting, ("on_yaw_reset", "onYawReset"), latch_yc)
        yc7 = [float(mgr.online_mounting.get_yaw_comp_rad(k)) for k in range(N_MOUNT_SLOTS)]
        _cm(mgr.auto_heading, ("set_om_yaw_comp_rad7",), yc7)
        if bg_en:
            _cm(mgr.bg_ref, ("set_om_yaw_comp_rad7", "setOmYawCompRad7"), int(mgr.bg_ref.currentRc), yc7)
    if skel.leg_tweaks is not None: skel.leg_tweaks.reset_buffer()


def _unpack_ori_res(ori: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    def _p9(v: Any, dv: float) -> np.ndarray:
        out = np.full(9, dv, dtype=np.float64)
        if v is not None:
            a = np.asarray(v, dtype=np.float64).ravel()
            n = min(9, a.size)
            out[:n] = a[:n]
        return out
    obs9 = _p9(_ga(ori, "cor_obs_deg", "corObsDeg"), math.nan)
    zf9 = _p9(_ga(ori, "cor_zfirm_deg", "corZfirmDeg"), math.nan)
    mzf_r = _ga(ori, "mask_zfirm", "maskZfirm")
    mzf9 = np.zeros(9, dtype=np.bool_)
    if mzf_r is not None:
        a = np.asarray(mzf_r, dtype=np.bool_).ravel()
        mzf9[: min(9, a.size)] = a[: min(9, a.size)]
    rsig_r = _ga(ori, "rel_sig_deg", "relSigDeg")
    rsig8 = np.full(8, 90.0, dtype=np.float64)
    if rsig_r is not None:
        a = np.asarray(rsig_r, dtype=np.float64).ravel()
        rsig8[: min(8, a.size)] = a[: min(8, a.size)]
    rooms = float(_ga(ori, "room_sig_deg", "roomSigDeg", default=90.0))
    act_r = _ga(ori, "active_mask", "activeMask")
    act9 = np.ones(9, dtype=np.bool_)
    if act_r is not None:
        a = np.asarray(act_r, dtype=np.bool_).ravel()
        act9[: min(9, a.size)] = a[: min(9, a.size)]
    return obs9, zf9, mzf9, rsig8, rooms, act9


def _find_next_frame_for_t(nano_time: np.ndarray, t0_ns: int, next_t_s: float, f_lo: int, f_end: int, f_base: int, stride: int) -> int:
    if f_lo >= f_end:
        return f_end
    target_ns = t0_ns + int(math.floor(next_t_s * 1e9))
    idx = int(np.searchsorted(nano_time, target_ns, side="left"))
    if idx < f_lo:
        idx = f_lo
    if stride > 1:
        rem = (idx - f_base) % stride
        if rem != 0:
            idx += stride - rem
    while idx < f_end and float(int(nano_time[idx]) - t0_ns) * 1e-9 < next_t_s:
        idx += stride
    while idx - stride >= f_lo and float(int(nano_time[idx - stride]) - t0_ns) * 1e-9 >= next_t_s:
        idx -= stride
    return idx


class _ReplayWorkers:
    """Deterministic 2-worker pool: Thread-2 (BgRef) + Thread-3 (LiveSwap & TinyOri prefetch)."""
    def __init__(self, bundle: Any, sb: Any, mgr: ReplayIkHeadingManager, arm_acquisition: ArmAcquisition) -> None:
        self._arm_acquisition = arm_acquisition
        self._b = bundle
        self._sb = sb
        self._mgr = mgr
        self._stop = False
        # Thread-2: BgRef
        self._bg_cv = threading.Condition()
        self._bg_req = False
        self._bg_busy = False
        self._bg_err: BaseException | None = None
        # Thread-3: LiveSwap (priority) + TinyOri speculative prefetch
        self._aux_cv = threading.Condition()
        self._sw_job: tuple[int, float, float] | None = None
        self._sw_busy = False
        self._sw_result: bool | None = None
        self._sw_err: BaseException | None = None
        self._ori_job: tuple[Any, ...] | None = None
        self._ori_busy = False
        self._ori_target_f = -1
        self._ori_key: tuple[int, int, int, int, int, int] | None = None
        self._ori_res: Any = None
        self._ori_err: BaseException | None = None
        self._spec_q5 = np.zeros((RING_5HZ_CAP, 36), dtype=np.float32)
        self._spec_v5 = np.zeros((RING_5HZ_CAP, 21), dtype=np.float32)
        self._spec_ws_q = np.zeros(RING_5HZ_CAP * 36, dtype=np.float32)
        self._spec_ws_v = np.zeros(RING_5HZ_CAP * 21, dtype=np.float32)
        self.ori_hits = 0
        self.ori_misses = 0

        self._t_bg = threading.Thread(target=self._bg_loop, name="SharkBgRefWorker", daemon=False)
        self._t_aux = threading.Thread(target=self._aux_loop, name="SharkAuxWorker", daemon=False)
        self._t_bg.start()
        self._t_aux.start()

    def _bg_loop(self) -> None:
        while True:
            with self._bg_cv:
                while (not self._bg_req) and (not self._stop):
                    self._bg_cv.wait()
                if self._stop and (not self._bg_req):
                    return
                self._bg_req = False
                self._bg_busy = True
            err: BaseException | None = None
            try:
                t_bg0 = time.perf_counter_ns()
                if bgref_solve_window_yc_njit(self._b.bg, self._mgr.bg_ref._yc_rc, self._mgr.bg_ref._yc_rad):
                    self._arm_acquisition.assess(self._b.bg)
                bg_ms = (time.perf_counter_ns() - t_bg0) * 1e-6
                self._mgr.bg_ref.lastSolveWallMs = bg_ms
                self._mgr.bg_ref.lastSolveCpuMs = bg_ms
                self._mgr.bg_ref.lastDutyCycle = 1.0
            except BaseException as exc:
                err = exc
            with self._bg_cv:
                self._bg_err = err
                self._bg_busy = False
                self._bg_cv.notify_all()

    def _aux_loop(self) -> None:
        model = getattr(self._mgr.auto_heading, "_net_obj", None)
        while True:
            sw_job = None
            ori_job = None
            with self._aux_cv:
                while (self._sw_job is None) and (self._ori_job is None) and (not self._stop):
                    self._aux_cv.wait()
                if self._stop and self._sw_job is None:
                    return
                if self._sw_job is not None:
                    sw_job = self._sw_job
                    self._sw_job = None
                    self._sw_busy = True
                elif self._ori_job is not None:
                    ori_job = self._ori_job
                    self._ori_job = None
                    self._ori_busy = True
            if sw_job is not None:
                ni, floor_y, now_s = sw_job
                active = False
                err: BaseException | None = None
                try:
                    alert = self._mgr.live_swap.evaluate_snapshot_arrays(ni, floor_y, now_s, pace_enabled=False, commit=True)
                    active = alert is not None
                except BaseException as exc:
                    err = exc
                with self._aux_cv:
                    self._sw_result = active
                    self._sw_err = err
                    self._sw_busy = False
                    self._aux_cv.notify_all()
            elif ori_job is not None:
                f_from, f_to, stride, exp_rc, is_6t, has_lh, has_rh, ring_w, ring_n, l5_ns, dm_bits, rst_ep, rec_ep, eq_ep, dmask, dw = ori_job
                key = None
                res = None
                err = None
                try:
                    if model is not None:
                        eff_t, crc64, aborted = build_speculative_5hz_njit(
                            self._sb, f_from, f_to, stride, exp_rc, is_6t, has_lh, has_rh,
                            self._spec_q5, self._spec_v5, ring_w, ring_n, l5_ns,
                            self._spec_ws_q, self._spec_ws_v,
                        )
                        if aborted == 0 and eff_t > 0:
                            try:
                                res = model.infer(self._spec_ws_q, self._spec_ws_v, int(eff_t), False, 0, None, dmask, dw)
                            except TypeError:
                                res = model.infer(self._spec_ws_q, self._spec_ws_v, int(eff_t), imu_drop_mask=dmask, drop_waist=dw)
                            key = (int(eff_t), int(dm_bits), int(rst_ep), int(rec_ep), int(eq_ep), int(np.uint64(crc64)))
                except BaseException as exc:
                    err = exc
                with self._aux_cv:
                    self._ori_key = key
                    self._ori_res = res
                    self._ori_err = err
                    self._ori_busy = False
                    self._aux_cv.notify_all()

    def submit_bg_solve(self) -> None:
        with self._bg_cv:
            while self._bg_busy or self._bg_req:
                self._bg_cv.wait()
            if self._bg_err is not None:
                e = self._bg_err; self._bg_err = None; raise e
            self._bg_req = True
            self._bg_cv.notify_all()

    def join_bg(self) -> None:
        with self._bg_cv:
            while self._bg_busy or self._bg_req:
                self._bg_cv.wait()
            if self._bg_err is not None:
                e = self._bg_err; self._bg_err = None; raise e

    def join_swap(self) -> bool | None:
        with self._aux_cv:
            while self._sw_busy or self._sw_job is not None:
                self._aux_cv.wait()
            if self._sw_err is not None:
                e = self._sw_err; self._sw_err = None; raise e
            res = self._sw_result
            self._sw_result = None
            return res

    def submit_swap(self, ni: int, floor_y: float, now_s: float) -> None:
        with self._aux_cv:
            while self._sw_busy or self._sw_job is not None:
                self._aux_cv.wait()
            self._sw_result = None
            self._sw_job = (int(ni), float(floor_y), float(now_s))
            self._aux_cv.notify_all()

    def cancel_ori_prefetch(self) -> None:
        with self._aux_cv:
            self._ori_job = None
            while self._ori_busy:
                self._aux_cv.wait()
            self._ori_target_f = -1
            self._ori_key = None
            self._ori_res = None
            self._ori_err = None

    def submit_ori_prefetch(
        self, ahr: Any, f_from: int, f_to: int, stride: int, exp_rc: int,
        is_6t: bool, has_lh: bool, has_rh: bool, dm_bits: int,
        rst_ep: int, rec_ep: int, eq_ep: int, dmask: np.ndarray | None, dw: bool,
    ) -> None:
        with self._aux_cv:
            if self._ori_busy:
                return
            np.copyto(self._spec_q5, ahr.ring_q5)
            np.copyto(self._spec_v5, ahr.ring_v5)
            self._ori_target_f = int(f_to)
            self._ori_key = None
            self._ori_res = None
            self._ori_err = None
            self._ori_job = (
                int(f_from), int(f_to), int(stride), int(exp_rc), bool(is_6t), bool(has_lh), bool(has_rh),
                int(ahr.i64[AHR_I_RING5_W]), int(ahr.i64[AHR_I_RING5_N]), int(ahr.i64[AHR_I_LAST_5HZ_NS]),
                int(dm_bits), int(rst_ep), int(rec_ep), int(eq_ep), dmask, bool(dw),
            )
            self._aux_cv.notify_all()

    def consume_ori_prefetch(self, f_idx: int, live_key: tuple[int, int, int, int, int, int]) -> Any:
        with self._aux_cv:
            if self._ori_target_f == f_idx:
                while self._ori_busy or self._ori_job is not None:
                    self._aux_cv.wait()
            if self._ori_err is not None:
                self._ori_err = None
            if self._ori_target_f == f_idx and self._ori_key == live_key and self._ori_res is not None:
                res = self._ori_res
                self._ori_res = None
                self._ori_key = None
                self._ori_target_f = -1
                self.ori_hits += 1
                return res
            self._ori_job = None
            while self._ori_busy:
                self._aux_cv.wait()
            self._ori_res = None
            self._ori_key = None
            self._ori_target_f = -1
            self.ori_misses += 1
            return None

    def close(self) -> None:
        with self._bg_cv:
            self._stop = True
            self._bg_cv.notify_all()
        with self._aux_cv:
            self._stop = True
            self._ori_job = None
            self._aux_cv.notify_all()
        if self._t_bg.is_alive():
            self._t_bg.join()
        if self._t_aux.is_alive():
            self._t_aux.join()


def _disable_shark_bundle(b: Any) -> None:
    b.ahr.u8[AHR_U_ENABLED] = np.uint8(0)
    b.om.u8[OM_U8_ENABLED] = np.uint8(0)
    b.sp.u8[SP_U8_ENABLED] = np.uint8(0)
    b.k9.u8[K9_U_ENABLED] = np.uint8(0)
    b.sh.u8[SH_U8_ENABLED] = np.uint8(0)
    b.sd.u8[SD_U8_ENABLED] = np.uint8(0)
    b.otpe.u8[OTPE_U_ENABLED] = np.uint8(0)
    b.ap.u8[AP_U8_ENABLED] = np.uint8(0)
    b.trk.pol_op[:] = np.int8(0)
    b.trk.flags[:] |= np.uint8(F_POL_OK)
    b.trk.raw_body_flags[:] |= np.uint8(F_POL_OK)
    b.sw.i64[SW_I64_MIN_DT_NS] = np.int64(10**15)


def _disable_shark_manager(mgr: ReplayIkHeadingManager) -> None:
    mgr.shark_master_enabled = False
    mgr.live_swap_dismissed = True
    mgr.otpe.enabled = False
    mgr.analytical_spine.enabled = False
    mgr.high_disturbance.enabled = False
    mgr.online_mounting.enabled = False
    if hasattr(mgr, "accel_polarity"):
        mgr.accel_polarity.enabled = False
        if hasattr(mgr.accel_polarity, "state"):
            mgr.accel_polarity.state.u8[AP_U8_ENABLED] = np.uint8(0)
    _cm(mgr.auto_heading, ("set_enabled", "set_enabled_state", "setEnabledState"), False)
    _cm(mgr.auto_heading, ("set_seated_drift_enabled", "set_seated_drift_enabled_state", "setSeatedDriftEnabledState"), False)
    _cm(mgr.bg_ref, ("set_enabled_state", "setEnabledState"), False)
    if hasattr(mgr.auto_heading, "state"):
        mgr.auto_heading.state.u8[AHR_U_ENABLED] = np.uint8(0)
    if hasattr(mgr.online_mounting, "state"):
        mgr.online_mounting.state.u8[OM_U8_ENABLED] = np.uint8(0)
    if hasattr(mgr.analytical_spine, "state"):
        mgr.analytical_spine.state.u8[SP_U8_ENABLED] = np.uint8(0)
    if hasattr(mgr.high_disturbance, "state"):
        mgr.high_disturbance.state.u8[K9_U_ENABLED] = np.uint8(0)
    if hasattr(mgr.session_shift, "state"):
        mgr.session_shift.state.u8[SH_U8_ENABLED] = np.uint8(0)
    if hasattr(mgr.otpe, "state"):
        mgr.otpe.state.u8[OTPE_U_ENABLED] = np.uint8(0)


def _bake_stock_ref_alignment(
    sb: Any,
    rc0: int,
    f_start: int,
    f_last: int,
    yaw_d: Sequence[float],
    m_ref_deg: Sequence[float],
    use_rmo: bool,
    rmo_rc: int,
) -> None:
    """Bake initial Ref yaw (+yaw_d left) and local mount (-m_ref_deg right) into rc0 for Stock Equalize."""
    rmo_active = bool(use_rmo) and int(rmo_rc) == int(rc0)
    if rmo_active:
        for j in range(N_IMU):
            yr = float(yaw_d[j]) * DEG_TO_RAD
            lyw, lyy = math.cos(0.5 * yr), math.sin(0.5 * yr)
            lw, lx, ly, lz = qmul_s(
                lyw, 0.0, lyy, 0.0,
                float(sb.rmo_l_wxyz[j, 0]), float(sb.rmo_l_wxyz[j, 1]),
                float(sb.rmo_l_wxyz[j, 2]), float(sb.rmo_l_wxyz[j, 3]),
            )
            n2 = lw * lw + lx * lx + ly * ly + lz * lz
            inv = (1.0 / math.sqrt(n2)) if n2 > 1e-12 else 1.0
            sb.rmo_l_wxyz[j, 0] = lw * inv
            sb.rmo_l_wxyz[j, 1] = lx * inv
            sb.rmo_l_wxyz[j, 2] = ly * inv
            sb.rmo_l_wxyz[j, 3] = lz * inv
            if j < N_MOUNT_SLOTS and abs(float(m_ref_deg[j])) > 1e-7:
                mr = -float(m_ref_deg[j]) * DEG_TO_RAD
                rmw, rmy = math.cos(0.5 * mr), math.sin(0.5 * mr)
                rw, rx, ry, rz = qmul_s(
                    float(sb.rmo_r_wxyz[j, 0]), float(sb.rmo_r_wxyz[j, 1]),
                    float(sb.rmo_r_wxyz[j, 2]), float(sb.rmo_r_wxyz[j, 3]),
                    rmw, 0.0, rmy, 0.0,
                )
                n2r = rw * rw + rx * rx + ry * ry + rz * rz
                invr = (1.0 / math.sqrt(n2r)) if n2r > 1e-12 else 1.0
                sb.rmo_r_wxyz[j, 0] = rw * invr
                sb.rmo_r_wxyz[j, 1] = rx * invr
                sb.rmo_r_wxyz[j, 2] = ry * invr
                sb.rmo_r_wxyz[j, 3] = rz * invr
        return

    rc_slice = sb.rc[f_start : f_last + 1]
    rel_idx = np.flatnonzero(rc_slice == int(rc0))
    if rel_idx.size == 0:
        return
    f_idx = rel_idx + int(f_start)
    for j in range(N_IMU):
        yr = float(yaw_d[j]) * DEG_TO_RAD
        mr = (-float(m_ref_deg[j]) * DEG_TO_RAD) if j < N_MOUNT_SLOTS else 0.0
        if abs(yr) <= 1e-7 and abs(mr) <= 1e-7:
            continue
        q = sb.imu_adj_q[f_idx, j, :].astype(np.float64)
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        n = np.sqrt(w * w + x * x + y * y + z * z)
        good = np.isfinite(n) & (n > 1e-6)
        if not bool(np.any(good)):
            continue
        inv_n = np.where(good, 1.0 / np.maximum(n, 1e-12), 0.0)
        w, x, y, z = w * inv_n, x * inv_n, y * inv_n, z * inv_n
        if abs(yr) > 1e-7:
            cw, cy = math.cos(0.5 * yr), math.sin(0.5 * yr)
            w, x, y, z = (
                cw * w - cy * y,
                cw * x + cy * z,
                cw * y + cy * w,
                cw * z - cy * x,
            )
        if abs(mr) > 1e-7:
            mw, my = math.cos(0.5 * mr), math.sin(0.5 * mr)
            w, x, y, z = (
                w * mw - y * my,
                x * mw - z * my,
                y * mw + w * my,
                z * mw + x * my,
            )
        n2 = np.sqrt(w * w + x * x + y * y + z * z)
        inv2 = np.where(good & np.isfinite(n2) & (n2 > 1e-12), 1.0 / np.maximum(n2, 1e-12), 0.0)
        out_q = sb.imu_adj_q[f_idx, j, :].copy()
        out_q[good, 0] = (w * inv2)[good].astype(np.float32)
        out_q[good, 1] = (x * inv2)[good].astype(np.float32)
        out_q[good, 2] = (y * inv2)[good].astype(np.float32)
        out_q[good, 3] = (z * inv2)[good].astype(np.float32)
        sb.imu_adj_q[f_idx, j, :] = out_q


def _run_compiled_loop(
    *,
    skel: HumanSkeleton, mgr: ReplayIkHeadingManager, sb: Any, out: Any,
    f_start: int, f_end: int, stride: int, layout: int,
    enforce_c: bool, lt_en: bool, bg_en: bool, bg_lat: float,
    dump_lv2: bool, trace_cfg: tuple[float, float, float, Path] | None,
    ref_seeded: bool, yaw_d: Sequence[float] | None,
    pre_transitions: Sequence[Any] | None, reset_types: Mapping[int, str],
    num_threads: int, prof: StageProfile, shark_enabled: bool = True,
) -> dict[str, Any]:
    is_6t = layout == 6
    active_slots = SLOTS_6T if is_6t else SLOTS_9T
    shark_en = bool(shark_enabled)
    use_workers = (int(num_threads) > 1) and shark_en
    b = build_pipeline_bundle(skel, mgr)
    if not shark_en:
        _disable_shark_bundle(b)
    seam_rt = build_seam_runtime(b)
    skel_has_lh = int(b.skel.pos_slot_map[17] >= 0)
    skel_has_rh = int(b.skel.pos_slot_map[18] >= 0)

    cfg_i64 = np.zeros(CFG_I_LEN, dtype=np.int64)
    cfg_i64[CFG_I_IS_6T] = 1 if is_6t else 0
    cfg_i64[CFG_I_ENFORCE_C] = 1 if enforce_c else 0
    cfg_i64[CFG_I_LT_EN] = 1 if lt_en else 0
    cfg_i64[CFG_I_BG_EN] = 1 if (bg_en and shark_en) else 0
    cfg_i64[CFG_I_DUMP_LV2] = 1 if dump_lv2 else 0
    cfg_i64[CFG_I_TRACE_EN] = 1 if trace_cfg is not None else 0
    cfg_i64[CFG_I_REF_SEEDED] = 1 if ref_seeded else 0
    cfg_i64[CFG_I_ASYNC_SWAP] = 1 if use_workers else 0
    cfg_i64[CFG_I_RUN_SA] = 0
    cfg_i64[CFG_I_SKEL_HAS_LH] = skel_has_lh
    cfg_i64[CFG_I_SKEL_HAS_RH] = skel_has_rh
    cfg_i64[CFG_I_SHARK_EN] = 1 if shark_en else 0

    cfg_f64 = np.zeros(CFG_F_LEN, dtype=np.float64)
    raw_bg_stride = float(getattr(mgr.bg_ref, "solveStrideS", getattr(type(mgr.bg_ref), "STRIDE_S", DEFAULT_BG_REF_STRIDE_S)))
    cfg_f64[CFG_F_BG_STRIDE_S] = max(1.0, raw_bg_stride) if math.isfinite(raw_bg_stride) else DEFAULT_BG_REF_STRIDE_S
    if trace_cfg is not None:
        tr_t0, tr_t1, tr_step, _ = trace_cfg
        cfg_f64[CFG_F_TR_T0], cfg_f64[CFG_F_TR_T1], cfg_f64[CFG_F_TR_STEP] = tr_t0, tr_t1, tr_step
        n_est = max(64, int(math.ceil((tr_t1 - tr_t0) / max(1e-4, tr_step))) + 16)
        n_max_f = max(1, (f_end - f_start + stride - 1) // stride)
        tr_cap = min(n_max_f + 4, n_est)
        trace_f64 = np.zeros((tr_cap, TRACE_F64_COLS), dtype=np.float64)
        trace_i64 = np.zeros((tr_cap, TRACE_I64_COLS), dtype=np.int64)
    else:
        trace_f64 = np.zeros((0, TRACE_F64_COLS), dtype=np.float64)
        trace_i64 = np.zeros((0, TRACE_I64_COLS), dtype=np.int64)
    if yaw_d is not None:
        for k in range(min(N_IMU, len(yaw_d))):
            cfg_f64[CFG_F_YAW_D_BASE + k] = float(yaw_d[k])

    run_i64 = np.zeros(RUN_I_LEN, dtype=np.int64)
    run_f64 = np.zeros(RUN_F_LEN, dtype=np.float64)
    run_i64[RUN_I_AH_STATE_CODE] = int(_compute_ah_state_code_njit(b.ahr))
    run_i64[RUN_I_AH_SVF_BAND_OK] = int(b.ahr.u8[AHR_U_LAST_SVF_BAND_OK])

    ws_q = np.zeros(RING_5HZ_CAP * 36, dtype=np.float32)
    ws_v = np.zeros(RING_5HZ_CAP * 21, dtype=np.float32)
    ws_meta = np.zeros(AHR_META_LEN, dtype=np.int64)
    eu6 = np.zeros((9, 6), dtype=np.float64)
    uch3 = np.zeros(3, dtype=np.float64)
    u_online_buf = np.zeros(TOTAL_EDGE_SLOTS * 6, dtype=np.float64)
    last_online_strap_ver = -1
    model = getattr(mgr.auto_heading, "_net_obj", None)
    t0_ns = int(sb.meta_i64[SB_I64_T0_NS])
    use_rmo = bool(sb.use_rmo[0] != 0)
    rmo_rc = int(sb.rmo_rc[0])

    reset_evals: list[dict[str, Any]] = []
    pol_ev: list[dict[str, Any]] = []
    psi_upd = 0
    prev_swap_i0 = 0
    cur_swap_active = False
    ever_swap = False

    def _clear_swap_alert() -> None:
        nonlocal cur_swap_active
        mgr.live_swap._active_alert = None
        b.sw.u8[SW_U8_ACTIVE_ALERT] = np.uint8(0)
        b.sw.u8[SW_U8_CLEAR_ALERT_PENDING] = np.uint8(0)
        cur_swap_active = False

    def _commit_swap_patch(end_oi: int) -> None:
        nonlocal cur_swap_active, ever_swap
        if workers is None:
            return
        res = workers.join_swap()
        if res is not None:
            cur_swap_active = bool(res)
        if cur_swap_active:
            if dump_lv2 and end_oi > prev_swap_i0:
                out.live_flags[prev_swap_i0:end_oi] |= np.uint32(LIVE_FLAG_SWAP_ACTIVE)
            ever_swap = True

    arm_acquisition = ArmAcquisition()
    workers = _ReplayWorkers(b, sb, mgr, arm_acquisition) if use_workers else None
    try:
        cur_f = f_start
        while cur_f < f_end:
            prof.tic("step_chunk_njit")
            evt, f_evt = step_chunk_njit(
                b.trk, b.skel, b.sa, b.lt, b.otpe, b.sd, b.ahr, b.k9, b.om, b.sp, b.hrg, b.sh, b.sw, b.bg,
                b.feb, b.ps, b.ap,
                sb, out, cur_f, f_end, stride, cfg_i64, cfg_f64, run_i64, run_f64, trace_f64, trace_i64,
                arm_acquisition.identity, arm_acquisition.yaw,
                seam_rt.addrs, seam_rt.ptrs,
            )
            prof.toc("step_chunk_njit")
            if evt == EVT_DONE:
                break
            cur_f = int(f_evt)
            now_ns = int(sb.nano_time[cur_f]) if evt == EVT_RESET else int(run_i64[RUN_I_CUR_NOW_NS])
            t_s = float(now_ns - t0_ns) * 1e-9 if evt == EVT_RESET else float(run_f64[RUN_F_CUR_T_S])

            if evt == EVT_RESET:
                cur_oi = int(run_i64[RUN_I_OUT_IDX])
                _commit_swap_patch(cur_oi)
                prev_swap_i0 = cur_oi
                if workers is not None:
                    workers.join_bg()
                    workers.cancel_ori_prefetch()
                if bg_en:
                    bgref_invalidate_pending_njit(b.bg)
                run_i64[RUN_I_BG_HAS_PENDING] = 0
                run_i64[RUN_I_BG_IN_FLIGHT] = 0
                rc_old = int(run_i64[RUN_I_PREV_RC])
                rc_new = int(sb.rc[cur_f])
                if ref_seeded:
                    rt = reset_types.get(rc_new, "yaw")
                else:
                    tr = None
                    if pre_transitions:
                        tr = next((x for x in pre_transitions if x.rc_old == rc_old and x.rc_new == rc_new), None) or next((x for x in pre_transitions if x.rc_new == rc_new), None)
                    rt = tr.reset_type if tr is not None else reset_types.get(rc_new, "yaw")
                pa = list(b.ahr.applied_deg.tolist()) if not ref_seeded else None
                pt_arr = list(mgr.auto_heading.get_combined_target_yaw_deg_copy()) if not ref_seeded else None
                _dispatch_reset(rt, skel, mgr, bg_en and shark_en, reset_floor=not ref_seeded, force_latch_yaw_comp=True)
                if not shark_en:
                    _disable_shark_bundle(b)
                last_online_strap_ver = -1
                cur_swap_active = bool(b.sw.u8[SW_U8_ACTIVE_ALERT])
                if bg_en:
                    mgr.bg_ref._sync_live_invalidated()
                lookup_seg_psi_njit(sb, rc_new, run_f64[RUN_F_COS_PSI_BASE : RUN_F_COS_PSI_BASE + 9], run_f64[RUN_F_SIN_PSI_BASE : RUN_F_SIN_PSI_BASE + 9])
                if ref_seeded:
                    psi_upd += 1
                    if use_rmo and ((rc_old == rmo_rc) != (rc_new == rmo_rc)):
                        ahr_bump_eq_epoch_njit(b.ahr)
                else:
                    post_a = b.ahr.applied_deg
                    reset_evals.append({"frame_idx": int(cur_f), "t_s": _round_n(t_s, 3), "rc_old": rc_old, "rc_new": rc_new, "type": rt, "pre_applied_deg": _round_arr(pa, 2), "pre_target_deg": _round_arr(pt_arr, 2), "post_applied_max_deg": _round_n(max(abs(float(post_a[k])) for k in active_slots), 4)})
                run_i64[RUN_I_PREV_RC] = rc_new
                run_i64[RUN_I_PREV_NS] = 0
                run_f64[RUN_F_NEXT_INFER_S] = t_s + 3.5
                run_i64[RUN_I_AH_STATE_CODE] = int(_compute_ah_state_code_njit(b.ahr))
                run_i64[RUN_I_AH_SVF_BAND_OK] = int(b.ahr.u8[AHR_U_LAST_SVF_BAND_OK])

            elif evt == EVT_PAUSE_CHANGE:
                cur_oi = int(run_i64[RUN_I_OUT_IDX])
                _commit_swap_patch(cur_oi)
                prev_swap_i0 = cur_oi
                if workers is not None:
                    workers.join_bg()
                    workers.cancel_ori_prefetch()
                want_pause = (int(run_i64[RUN_I_CUR_FLAGS]) & HR_FLAG_PAUSE_TRACKING) != 0
                if want_pause:
                    skel.pause_tracking = True
                    b.skel.u8[U_PAUSE_TRACKING] = np.uint8(1)
                    if shark_en:
                        mgr.set_paused_for_tracking(True)
                    if bg_en and shark_en:
                        bgref_invalidate_pending_njit(b.bg)
                    run_i64[RUN_I_BG_HAS_PENDING] = 0
                    run_i64[RUN_I_BG_IN_FLIGHT] = 0
                else:
                    if skel.leg_tweaks is not None:
                        skel.leg_tweaks.reset_buffer()
                    if shark_en:
                        mgr.on_unpause_tracking()
                    skel.pause_tracking = False
                    b.skel.u8[U_PAUSE_TRACKING] = np.uint8(0)
                    run_i64[RUN_I_PREV_NS] = 0
                    run_f64[RUN_F_NEXT_INFER_S] = t_s + 3.5
                    run_f64[RUN_F_NEXT_SWAP_S] = t_s + 5.0
                if not shark_en:
                    _disable_shark_bundle(b)
                run_i64[RUN_I_AH_STATE_CODE] = int(_compute_ah_state_code_njit(b.ahr))
                run_i64[RUN_I_AH_SVF_BAND_OK] = int(b.ahr.u8[AHR_U_LAST_SVF_BAND_OK])

            elif evt == EVT_RECENTER_SYNC:
                if workers is not None:
                    workers.join_bg()
                    workers.cancel_ori_prefetch()
                if bg_en:
                    bgref_invalidate_pending_njit(b.bg)
                run_i64[RUN_I_BG_HAS_PENDING] = 0
                run_i64[RUN_I_BG_IN_FLIGHT] = 0

            elif evt == EVT_POLARITY_CHANGED:
                cur_oi = int(run_i64[RUN_I_OUT_IDX])
                _commit_swap_patch(cur_oi)
                prev_swap_i0 = cur_oi
                if workers is not None:
                    workers.join_bg()
                    workers.cancel_ori_prefetch()
                if bg_en:
                    bgref_invalidate_pending_njit(b.bg)
                run_i64[RUN_I_BG_HAS_PENDING] = 0
                run_i64[RUN_I_BG_IN_FLIGHT] = 0
                chg_mask = int(run_i64[RUN_I_POL_CHANGED_MASK])
                sep_w = (not is_6t) and ((int(b.trk.flags[0]) & F_SEND) != 0) and ((int(b.trk.flags[1]) & F_SEND) != 0)
                for j in range(N_IMU):
                    if chg_mask & (1 << j):
                        mgr.front_end_bus.reset_slot(j)
                        if j == 0 and (not sep_w):
                            mgr.front_end_bus.reset_slot(1)
                        mgr.otpe.reset_edges_touching_slot(j, preserve_prior=True)
                        mgr.high_disturbance.clear_slot_state(j)
                mgr.otpe.bump_mount_epoch_for_polarity_fix()
                mgr.auto_heading.on_mounting_reset(False)
                if bg_en:
                    mgr.bg_ref.on_mounting_reset(False)
                    mgr.bg_ref._sync_live_invalidated()
                last_online_strap_ver = -1
                mgr.live_swap.reset()
                _clear_swap_alert()
                mgr.online_mounting.on_recenter_shift()
                run_i64[RUN_I_AH_STATE_CODE] = int(_compute_ah_state_code_njit(b.ahr))
                run_i64[RUN_I_AH_SVF_BAND_OK] = int(b.ahr.u8[AHR_U_LAST_SVF_BAND_OK])
                pol_ev.append({
                    "frame_idx": int(cur_f),
                    "t_s": _round_n(t_s, 3),
                    "changed_mask": chg_mask,
                    "pol_ops": [int(x) for x in b.ap.pol_op.tolist()],
                    "stages": [int(x) for x in b.ap.stage.tolist()],
                    "trusted_mask": int(b.ap.i64[AP_I64_TRUSTED_MASK]),
                })

            elif evt == EVT_BGREF_TRIGGER:
                prof.tic("bg_ref_solve")
                if workers is not None and run_i64[RUN_I_BG_IN_FLIGHT] != 0:
                    workers.join_bg()
                    run_i64[RUN_I_BG_IN_FLIGHT] = 0
                cur_strap_ver = int(otpe_get_online_strap_version_njit(b.otpe))
                if cur_strap_ver != last_online_strap_ver:
                    lmask = int(otpe_copy_online_strap_snapshot_njit(b.otpe, u_online_buf))
                    bgref_set_frozen_online_strap_njit(b.bg, u_online_buf, lmask)
                    last_online_strap_ver = cur_strap_ver
                # The publisher validates against BgRef's own reset and recenter generations.
                n_win = int(bgref_snapshot_for_solve_njit(b.bg, now_ns, bg_lat, -1, -1))
                if n_win > 0:
                    b.bg.solve_f64[BG_SF_SNAP_ARM_PSI_L] = float(b.ahr.applied_deg[7])
                    b.bg.solve_f64[BG_SF_SNAP_ARM_PSI_R] = float(b.ahr.applied_deg[8])
                    b.bg.solve_u8[BG_SU_SNAP_ARM_STATE_VALID] = 1
                    b.bg.solve_u8[BG_SU_SNAP_ARM_ANCHORED_L] = 1 if b.ahr.arm_ctrl_anchored[0] else 0
                    b.bg.solve_u8[BG_SU_SNAP_ARM_ANCHORED_R] = 1 if b.ahr.arm_ctrl_anchored[1] else 0
                    arm_acquisition.snapshot(b.bg, b.ahr.applied_deg)
                    run_i64[RUN_I_BG_HAS_PENDING] = 1
                    run_i64[RUN_I_BG_PUBLISH_AT_NS] = int(b.bg.pub_i64[BG_PI_PUBLISH_AT_NS])
                    if workers is not None:
                        run_i64[RUN_I_BG_IN_FLIGHT] = 1
                        workers.submit_bg_solve()
                    else:
                        t_bg0 = time.perf_counter_ns()
                        if bgref_solve_window_yc_njit(b.bg, mgr.bg_ref._yc_rc, mgr.bg_ref._yc_rad):
                            arm_acquisition.assess(b.bg)
                        bg_ms = (time.perf_counter_ns() - t_bg0) * 1e-6
                        mgr.bg_ref.lastSolveWallMs = bg_ms
                        mgr.bg_ref.lastSolveCpuMs = bg_ms
                        mgr.bg_ref.lastDutyCycle = 1.0
                prof.toc("bg_ref_solve")

            elif evt == EVT_BGREF_APPLY:
                prof.tic("bg_ref_join_wait")
                if workers is not None and run_i64[RUN_I_BG_IN_FLIGHT] != 0:
                    workers.join_bg()
                    run_i64[RUN_I_BG_IN_FLIGHT] = 0
                if bgref_advance_publish_njit(b.bg, now_ns):
                    arm_acquisition.publish(b.bg)
                    mgr.bg_ref._sync_result_from_pub(mgr.bg_ref.liveResult)
                run_i64[RUN_I_BG_HAS_PENDING] = 0
                prof.toc("bg_ref_join_wait")

            elif evt == EVT_SWAP_EVAL:
                if not shark_en:
                    continue
                prof.tic("live_swap")
                cur_oi = int(run_i64[RUN_I_OUT_IDX])
                floor_y = float(b.lt.f64[LT_F64_FLOOR_LEVEL]) if lt_en else 0.0
                if workers is not None:
                    _commit_swap_patch(cur_oi)
                    prev_swap_i0 = cur_oi
                    ni = int(live_swap_snapshot_njit(b.sw, now_ns * 1e-9, 0.0, 400, floor_y))
                    if ni > 0:
                        workers.submit_swap(ni, floor_y, now_ns * 1e-9)
                    elif b.sw.u8[SW_U8_CLEAR_ALERT_PENDING] != 0:
                        _clear_swap_alert()
                else:
                    ni = int(live_swap_snapshot_njit(b.sw, now_ns * 1e-9, 0.0, 400, floor_y))
                    if ni > 0:
                        alert = mgr.live_swap.evaluate_snapshot_arrays(ni, floor_y, now_ns * 1e-9, pace_enabled=False, commit=True)
                        cur_swap_active = alert is not None
                    elif b.sw.u8[SW_U8_CLEAR_ALERT_PENDING] != 0:
                        _clear_swap_alert()
                    if cur_swap_active:
                        ever_swap = True
                run_i64[RUN_I_AH_STATE_CODE] = int(_compute_ah_state_code_njit(b.ahr))
                run_i64[RUN_I_AH_SVF_BAND_OK] = int(b.ahr.u8[AHR_U_LAST_SVF_BAND_OK])
                prof.toc("live_swap")

            elif evt == EVT_AH_TINYORI:
                if not shark_en:
                    continue
                prof.tic("ah_inference")
                eh = float(otpe_get_expected_eye_height_njit(b.otpe))
                need = int(ahr_prepare_infer_njit(b.ahr, eh, True, ws_q, ws_v, ws_meta))
                dw = not bool(mgr.auto_heading.has_waist)
                dl = not bool(mgr.auto_heading.has_left_arm)
                dr = not bool(mgr.auto_heading.has_right_arm)
                dmask = np.array([False, False, False, False, False, False, False, dl, dr], dtype=np.bool_) if (dl or dr) else None
                prev_hold = False
                if need == 1 and model is not None:
                    eff_t = int(ws_meta[AHR_META_EFF_T])
                    live_key = (
                        eff_t,
                        int(ws_meta[AHR_META_DROP_MASK_BITS]),
                        int(ws_meta[AHR_META_RESET_EPOCH]),
                        int(ws_meta[AHR_META_RECENTER_EPOCH]),
                        int(ws_meta[AHR_META_EQ_EPOCH]),
                        int(np.uint64(ws_meta[AHR_META_WS_CRC64])),
                    )
                    t_inf0 = time.perf_counter_ns()
                    ori = workers.consume_ori_prefetch(cur_f, live_key) if workers is not None else None
                    if ori is None:
                        try:
                            ori = model.infer(ws_q, ws_v, eff_t, False, 0, None, dmask, dw)
                        except TypeError:
                            ori = model.infer(ws_q, ws_v, eff_t, imu_drop_mask=dmask, drop_waist=dw)
                    infer_ms = (time.perf_counter_ns() - t_inf0) * 1e-6
                    en25 = int(b.ahr.i64[AHR_I_PREP_EN25])
                    if en25 >= 25:
                        otpe_copy_heading_snapshot_njit(b.otpe, eu6, uch3)
                    obs9, zf9, mzf9, rsig8, rooms, act9 = _unpack_ori_res(ori)
                    all_green = bool(otpe_is_torso_leg_all_green_njit(b.otpe))
                    prev_hold = bool(b.ahr.u8[AHR_U_RECENT_POSTURE_HOLD])
                    om_yc_arr = np.zeros(N_MOUNT_SLOTS, dtype=np.float64)
                    has_om_yc = False
                    if b.om.u8[OM_U8_ENABLED] != 0:
                        for _k in range(N_MOUNT_SLOTS):
                            if b.om.si[_k, OM_SI_OPT] == 0:
                                _yv = float(b.om.sf[_k, OM_SF_YAW_COMP])
                                if abs(_yv) > 1e-9:
                                    om_yc_arr[_k] = _yv
                                    has_om_yc = True
                    if has_om_yc:
                        should_feed_svf = bool(ahr_finish_infer_yc_njit(
                            b.ahr, eu6, uch3, all_green,
                            obs9, zf9, mzf9, rsig8, rooms, act9,
                            ws_q, ws_v, eff_t, en25,
                            float(b.ahr.f64[AHR_F_PREP_UP_F]), float(b.ahr.f64[AHR_F_PREP_T_UP]),
                            float(b.ahr.f64[AHR_F_PREP_NOW_S]), infer_ms,
                            om_yc_arr,
                        ))
                    else:
                        should_feed_svf = bool(ahr_finish_infer_njit(
                            b.ahr, eu6, uch3, all_green,
                            obs9, zf9, mzf9, rsig8, rooms, act9,
                            ws_q, ws_v, eff_t, en25,
                            float(b.ahr.f64[AHR_F_PREP_UP_F]), float(b.ahr.f64[AHR_F_PREP_T_UP]),
                            float(b.ahr.f64[AHR_F_PREP_NOW_S]), infer_ms,
                        ))
                    if (not prev_hold) and should_feed_svf:
                        seated_drift_feed_svf_njit(
                            b.sd, b.ahr.svf_obs, b.ahr.b9[AHR_B_SVF_MASK], b.ahr.svf_ni,
                            float(b.ahr.f64[AHR_F_SVF_CH_INFO]), MIN_EDGE_INFO, dw, dl, dr,
                            int(b.ahr.i64[AHR_I_OPTICAL_6DOF_MASK]),
                        )
                if (need == 0) or (not prev_hold):
                    run_i64[RUN_I_AH_STATE_CODE] = int(_compute_ah_state_code_njit(b.ahr))
                    run_i64[RUN_I_AH_SVF_BAND_OK] = int(b.ahr.u8[AHR_U_LAST_SVF_BAND_OK])
                prof.toc("ah_inference")
                if workers is not None and model is not None and int(b.ahr.i64[AHR_I_RING5_N]) >= 80:
                    f_nxt = _find_next_frame_for_t(sb.nano_time, t0_ns, float(run_f64[RUN_F_NEXT_INFER_S]), cur_f + stride, f_end, f_start, stride)
                    if cur_f + stride <= f_nxt < f_end:
                        dm_bits = (2 if dw else 0) | (128 if dl else 0) | (256 if dr else 0)
                        workers.submit_ori_prefetch(
                            b.ahr, cur_f + stride, f_nxt, stride, int(run_i64[RUN_I_CUR_RC]),
                            is_6t, bool(skel_has_lh), bool(skel_has_rh), dm_bits,
                            int(b.ahr.i64[AHR_I_RESET_EPOCH]), int(b.ahr.i64[AHR_I_RECENTER_EPOCH]),
                            int(b.ahr.i64[AHR_I_EQ_EPOCH]), dmask, dw,
                        )

        # End-of-loop join & final deferred LiveSwap patch
        if workers is not None:
            workers.join_bg()
            workers.cancel_ori_prefetch()
        _commit_swap_patch(int(run_i64[RUN_I_OUT_IDX]))
        if bg_en:
            if b.bg.pub_u8[BG_PU_VALID] != 0:
                mgr.bg_ref._sync_result_from_pub(mgr.bg_ref.liveResult)
            else:
                mgr.bg_ref._sync_live_invalidated()
    finally:
        if workers is not None:
            workers.close()

    out.out_u8[OUT_U8_EVER_SWAP] = np.uint8(1 if ever_swap else 0)
    mgr.prev_pre_update_ns = int(out.out_i64[OUT_I64_LAST_NS])
    # Record compiled per-frame call counts for StageProfile compatibility
    prof.record_batch("feed_frame", int(run_i64[RUN_I_FEED_CALLS]), 0)
    prof.record_batch("otpe_step", int(run_i64[RUN_I_OTPE_CALLS]), 0)
    prof.record_batch("ah_ingest", int(run_i64[RUN_I_AH_INGEST_CALLS]), 0)
    prof.record_batch("skeleton_bones_and_constraints", int(run_i64[RUN_I_SKEL_CALLS]), 0)
    prof.record_batch("spine_ik", int(run_i64[RUN_I_SPINE_CALLS]), 0)
    prof.record_batch("computed_and_leg_tweaks", int(run_i64[RUN_I_COMP_LT_CALLS]), 0)

    if trace_cfg is not None:
        prof.tic("trace_csv")
        _write_trace_arrays_csv(trace_cfg[3], trace_f64, trace_i64, int(run_i64[RUN_I_TR_COUNT]))
        prof.toc("trace_csv")

    rec_trig: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    for i in range(int(run_i64[RUN_I_REC_COUNT])):
        fi = int(run_i64[RUN_I_REC_FRAME_BASE + i])
        ro = RUN_F_REC_DATA_BASE + i * 3
        ts, dy, tot = float(run_f64[ro]), float(run_f64[ro + 1]), float(run_f64[ro + 2])
        rec_trig.append({"frame_idx": fi, "t_s": _round_n(ts, 3), "delta_yaw_deg": _round_n(dy, 3), "total_shift_deg": _round_n(tot, 3)})
        anomalies.append({"type": "FALSE_RECENTER", "start_s": _round_n(ts, 3), "end_s": _round_n(ts, 3), "slot": -1, "value": _round_n(dy, 3), "detail": f"RECENTER_SHIFT dYaw={dy:.2f} deg at frame {fi}"})
    slip_ev = [{"t_s": _round_n(float(run_f64[RUN_F_SLIP_T_BASE + i]), 3), "edge_idx": int(run_i64[RUN_I_SLIP_EDGE_BASE + i]), "edge_name": _EDGE_NAMES[int(run_i64[RUN_I_SLIP_EDGE_BASE + i])]} for i in range(int(run_i64[RUN_I_SLIP_COUNT]))]

    return {
        "b": b, "reset_evals": reset_evals, "psi_upd": psi_upd, "ever_swap": ever_swap,
        "rec_trig": rec_trig, "anomalies": anomalies, "slip_ev": slip_ev, "pol_ev": pol_ev,
    }


def _build_bg_json(en: bool, lag: float, lat: float, snap: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"enabled": bool(en), "lag_s": _round_n(lag, 3), "latency_s": _round_n(lat, 3)}
    if snap is not None:
        out.update({"solves_completed": int(_ga(snap, "solves_completed", "solvesCompleted", default=0)), "solves_skipped_idle": int(_ga(snap, "solves_skipped_idle", "solvesSkippedIdle", default=0)), "solves_aborted": int(_ga(snap, "solves_aborted", "solvesAborted", default=0)), "last_solve_cpu_ms": _round_n(float(_ga(snap, "last_solve_cpu_ms", "lastSolveCpuMs", default=0.0)), 3), "allocated_bytes": int(_ga(snap, "allocated_bytes", "allocatedBytes", default=0)), "obs_slots": int(_ga(snap, "obs_slots", "obsSlots", default=0)), "green_strap_edges": int(_ga(snap, "green_strap_edges", "greenStrapEdges", default=0)), "mount_observed_slots": int(_ga(snap, "mount_observed_slots", "mountObservedSlots", default=0))})
    return out


def _cleanup(*pairs: tuple[Any, str]) -> None:
    for obj, fn in pairs:
        if obj is not None:
            try: getattr(obj, fn)()
            except Exception: pass
    gc.collect()


@dataclass(slots=True)
class EtalonReplayConfig:
    slimebin_path: str | Path; events_path: str | Path | None = None; out_json_path: str | Path | None = None
    dump_live_pose_path: str | Path | None = None; dump_status_json_path: str | Path | None = None
    trace_window: tuple[float, float] | None = None; trace_hz: float = 10.0; trace_out_path: str | Path | None = None
    no_leg_tweaks: bool = False; warm_start: bool = False; stride: int = 1; layout: int = 9
    max_frames: int | None = None; end_time_s: float | None = None; bg_ref_enabled: bool = True
    bg_ref_lag_s: float = DEFAULT_BG_REF_LAG_S; bg_ref_latency_s: float = DEFAULT_BG_REF_LATENCY_S
    profile_stages: bool = True; use_memmap: bool = True; server_version: str = "shark_py"
    num_threads: int = 3; calibrated_mounting_mode: bool = False; shark_enabled: bool = True
    pose_disagreement_guard: bool = False


def _resolve_trace(cfg: EtalonReplayConfig) -> tuple[float, float, float, Path] | None:
    if cfg.trace_window is None: return None
    t0, t1, hz = float(cfg.trace_window[0]), float(cfg.trace_window[1]), float(cfg.trace_hz)
    if (not math.isfinite(t0)) or (not math.isfinite(t1)) or t0 > t1 or (not math.isfinite(hz)) or hz <= 0.0:
        raise ValueError("Invalid trace settings")
    p = Path(cfg.trace_out_path) if cfg.trace_out_path else (Path(f"{cfg.dump_live_pose_path}.trace.csv") if cfg.dump_live_pose_path else (Path(f"{cfg.out_json_path}.trace.csv") if cfg.out_json_path else None))
    if p is None: raise ValueError("trace_out_path required")
    return t0, t1, 1.0 / max(0.1, min(200.0, hz)), p


def run_etalon_replay(config: EtalonReplayConfig, *, profile: StageProfile | None = None) -> dict[str, Any]:
    """Run deterministic full-stack Etalon replay mirroring EtalonReplayRunner.java."""
    if config.layout not in (6, 9) or config.stride < 1:
        raise ValueError(f"Bad layout={config.layout}/stride={config.stride}")
    sf = importlib.import_module("shark_py.io.slimebin_feeder")
    sb_path, lt_en, is_6t = Path(config.slimebin_path), not bool(config.no_leg_tweaks), config.layout == 6
    active_slots, trace_cfg = (SLOTS_6T if is_6t else SLOTS_9T), _resolve_trace(config)
    prof = profile if profile is not None else StageProfile(enabled=bool(config.profile_stages))
    prof.start_wall(); t_w0 = time.perf_counter_ns()
    rec = mgr = None
    try:
        with prof.stage("load_and_prescan"):
            rec = load_slimebin(sb_path, use_memmap=bool(config.use_memmap), run_prescan=True)
            pre, meta, end_f = rec.prescan, rec.meta, rec.n_frames
            if config.end_time_s is not None and rec.n_frames > 0:
                end_f = min(end_f, max(0, int(np.searchsorted(rec.t_s, float(config.end_time_s), side="right"))))
            if config.max_frames is not None:
                end_f = min(end_f, max(0, int(config.max_frames)) * int(config.stride))
            feeder = sf.SlimebinFeeder(rec, layout=config.layout, stride=config.stride, start_frame=0, end_frame=end_f)
            skel_tr, unass_h, _ = feeder.create_trackers(tracker_factory=make_replay_tracker, status_ok=TrackerStatus.OK, status_disconnected=TrackerStatus.DISCONNECTED)
            skel = HumanSkeleton(skel_tr, build_offsets_map(meta))
            if unass_h: setattr(skel, "fallback_trackers_override", unass_h)
            enf_c, rigid_pip = apply_meta_skeleton_config(skel, meta, leg_tweaks_enabled=lt_en)
            mgr = ReplayIkHeadingManager(skel)
            strap, ah, pg, sp, om, bg = mgr.otpe, mgr.auto_heading, mgr.high_disturbance, mgr.analytical_spine, mgr.online_mounting, mgr.bg_ref
            shark_en = bool(config.shark_enabled)
            bg_en = bool(config.bg_ref_enabled) and shark_en
            _cm(bg, ("set_enabled_state", "setEnabledState"), bg_en)
            setattr(bg, "nominalLagS", float(config.bg_ref_lag_s))
            _cm(bg, ("set_bone_offsets_from_skeleton", "setBoneOffsetsFromSkeleton"), skel)
            sp.enabled = rigid_pip and shark_en
            _cm(strap, ("set_nominal_priors_from_skeleton", "setNominalPriorsFromSkeleton"), skel)
            if is_6t:
                _cm(strap, ("set_active_topology", "setActiveTopology"), False, False, False)
                _cm(ah, ("set_active_topology", "set_active_topology_for_test", "setActiveTopologyForTest"), False, False, False)
            if config.warm_start and shark_en:
                wm, tmp = {}, np.zeros(6)
                for e in range(N_EDGES):
                    if _cm(strap, ("is_edge_active", "isEdgeActive"), e):
                        _cm(strap, ("copy_edge_prior", "copyEdgePrior"), e, tmp)
                        wm[_EDGE_NAMES[e]] = tmp.tolist()
                _cm(strap, ("load_warm_start", "load_warm_start_double_arrays", "loadWarmStartDoubleArrays"), wm)
            _dispatch_reset("full", skel, mgr, bg_en, reset_floor=False)
            if not shark_en:
                _disable_shark_manager(mgr)
            else:
                if config.pose_disagreement_guard:
                    pg.enabled = True
                    if hasattr(pg, "state"):
                        pg.state.u8[K9_U_ENABLED] = np.uint8(1)
                if config.calibrated_mounting_mode:
                    _cm(ah, ("set_calibrated_mounting_mode", "setCalibratedMountingMode"), True)
                    _cm(bg, ("set_calibrated_mounting_mode", "setCalibratedMountingMode"), True)
            sb = build_slimebin_arrays(rec, layout=config.layout, f_start=0, f_end=end_f, has_hand_l=pre.any_l_hand_conn, has_hand_r=pre.any_r_hand_conn)
            n_out_est = len(range(0, end_f, int(config.stride)))
            dump_lv2 = config.dump_live_pose_path is not None
            out = allocate_live_pose_out(n_out_est if dump_lv2 else 0, enabled=dump_lv2)

        rtypes = {k: v.reset_type for k, v in rec.reset_map.items()}
        loop_res = _run_compiled_loop(
            skel=skel, mgr=mgr, sb=sb, out=out,
            f_start=0, f_end=end_f, stride=int(config.stride), layout=int(config.layout),
            enforce_c=enf_c, lt_en=lt_en, bg_en=bg_en, bg_lat=float(config.bg_ref_latency_s),
            dump_lv2=dump_lv2, trace_cfg=trace_cfg, ref_seeded=False, yaw_d=None,
            pre_transitions=pre.transitions, reset_types=rtypes,
            num_threads=int(config.num_threads), prof=prof, shark_enabled=shark_en,
        )

        if dump_lv2:
            prof.tic("dump_slimelv2")
            write_live_pose_bulk(config.dump_live_pose_path, out, int(out.out_i64[OUT_I64_N_WRITTEN]), layout=config.layout, stride=config.stride)
            prof.toc("dump_slimelv2")

        last_ns = int(out.out_i64[OUT_I64_LAST_NS])
        fin_s = mgr.evaluate_live_alerts_now(last_ns) if last_ns > 0 else mgr.force_refresh_snapshot()
        el_s = (time.perf_counter_ns() - t_w0) * 1e-9
        prof.stop_wall()

        replayed = int(out.out_i64[OUT_I64_N_REPLAYED])
        ss = fin_s.trackerPositionEstimator
        cap_ver = str(meta.get("serverVersion", "unknown")) if isinstance(meta, Mapping) else "unknown"
        t_all_green = float(out.out_f64[OUT_F64_T_ALL_GREEN_S])
        mnt7 = [float(om.state.offsets_deg[k]) for k in range(N_MOUNT_SLOTS)]
        max_mnt = float(out.out_f64[OUT_F64_MAX_MOUNT_DEG])
        summary = {
            "n_events": 0, "n_pass": 0, "n_warn": 0, "n_fail": 0, "n_anomalies": len(loop_res["anomalies"]),
            "max_bone_stretch_mm": _round_n(float(out.out_f64[OUT_F64_MAX_STRETCH_MM]), 6),
            "nan_count": int(out.out_i64[OUT_I64_NAN_COUNT]),
            "recenter_triggers": len(loop_res["rec_trig"]),
            "hmd_lost_events": int(out.out_i64[OUT_I64_HMD_LOST_EVENTS]),
            "stall_hold_events": int(out.out_i64[OUT_I64_STALL_HOLD_EVENTS]),
            "glitch_hold_events": int(out.out_i64[OUT_I64_GLITCH_HOLD_EVENTS]),
            "final_n_green": int(_ga(ss, "n_green", "nGreen", default=0)),
            "final_active_edges": int(_cm(strap, ("active_edge_count", "activeEdgeCount")) or 0),
            "final_all_green": bool(_ga(ss, "all_green", "allGreen", default=False)),
            "final_suspected_slip_edges": list(_ga(ss, "suspected_slip_edges", "suspectedSlipEdges", default=())),
            "max_applied_yaw_deg": _round_n(float(out.out_f64[OUT_F64_MAX_YAW_DEG]), 3),
            "mean_closure_drop_pct": 0.0,
        }
        root: dict[str, Any] = {
            "recording": sb_path.name, "slimebin_path": str(sb_path.resolve()), "server_version": config.server_version,
            "shark_enabled": bool(shark_en),
            "capture_server_version": cap_ver, "layout": int(config.layout), "active_slots": list(active_slots),
            "stride": int(config.stride), "n_frames_total": int(pre.n_total), "n_frames_replayed": replayed,
            "duration_s": _round_n(pre.duration_s, 3), "elapsed_s": _round_n(el_s, 3), "fps": _round_n(replayed / max(1e-6, el_s), 1),
            "summary": summary,
            "strap_self_id": {"n_green": summary["final_n_green"], "active_edges": summary["final_active_edges"], "all_green": summary["final_all_green"], "locked_green": bool(_cm(strap, ("is_locked_green", "isLockedGreen"))), "t_all_green_s": None if math.isnan(t_all_green) else _round_n(t_all_green, 2), "n_slip_events": len(loop_res["slip_ev"])},
            "online_mounting": {"enabled": bool(om.enabled), "active": bool(om.enabled and max_mnt > 0.05), "max_offset_deg": _round_n(max_mnt, 3), "offsets_deg": _round_arr(mnt7, 3)},
            "seated_drift": {"enabled": bool(_ga(ah, "seated_drift_enabled", "seatedDriftEnabled", default=True)), "seated_posture_active_ticks": int(out.out_i64[OUT_I64_SD_ACTIVE_TICKS]), "max_active_seated_count": int(out.out_i64[OUT_I64_SD_MAX_ACTIVE_COUNT])},
            "high_disturbance": {"enabled": bool(pg.enabled), "active_ticks": int(out.out_i64[OUT_I64_HD_ACTIVE_TICKS]), "damped_ticks": int(out.out_i64[OUT_I64_HD_DAMPED_TICKS]), "min_w_seen": _round_n(float(out.out_f64[OUT_F64_HD_MIN_W]), 4)},
            "session_shift": {"shift_detected": bool(_ga(fin_s.sessionShift, "shift_detected", "shiftDetected", default=False)), "ever_detected": bool(out.out_u8[OUT_U8_EVER_SHIFT] != 0)},
            "live_swap": {"active": bool(fin_s.liveSwap.active), "ever_active": bool(out.out_u8[OUT_U8_EVER_SWAP] != 0), "primary_label": fin_s.liveSwap.primaryLabel},
            "leg_tweaks": {"enabled": lt_en, "final_standing_active": bool(skel.leg_tweaks.is_standing_active) if skel.leg_tweaks else False, "final_standing_blend": _round_n(float(skel.leg_tweaks.standing_blend) if skel.leg_tweaks else 0.0, 3)},
            "background_reference": _build_bg_json(bg_en, config.bg_ref_lag_s, config.bg_ref_latency_s, fin_s.backgroundReference),
            "accel_polarity": {
                "enabled": bool(mgr.accel_polarity.enabled),
                "pol_ops": [int(x) for x in loop_res["b"].ap.pol_op.tolist()],
                "stages": [int(x) for x in loop_res["b"].ap.stage.tolist()],
                "trusted_mask": int(mgr.accel_polarity.accel_trusted_mask),
                "events": loop_res["pol_ev"],
            },
            "resets": loop_res["reset_evals"], "automount_windows": [], "events": [], "anomalies": loop_res["anomalies"],
            "stage_profile": prof.to_dict(),
        }
        sp_path = Path(config.dump_status_json_path) if config.dump_status_json_path else (Path(f"{config.dump_live_pose_path}.status.json") if config.dump_live_pose_path else None)
        if sp_path is not None:
            sp_path.parent.mkdir(parents=True, exist_ok=True)
            sp_path.write_text(json.dumps({**{k: root[k] for k in ("recording", "layout", "stride", "n_frames_replayed", "duration_s", "server_version", "shark_enabled", "capture_server_version", "summary", "strap_self_id", "online_mounting", "seated_drift", "high_disturbance", "session_shift", "live_swap", "leg_tweaks", "background_reference", "accel_polarity", "resets", "automount_windows")}, "schema_version": 2}, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        if config.out_json_path is not None:
            op = Path(config.out_json_path); op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(root, indent=2, allow_nan=False), encoding="utf-8")
        return root
    finally:
        _cleanup((mgr, "shutdown"), (rec, "close"))


def _read_f64(val: Any, n: int, dv: float) -> list[float]:
    out = [float(dv)] * n
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        for i in range(min(n, len(val))):
            if math.isfinite(v := float(val[i])): out[i] = v
    return out


def _read_q_arr(val: Any, n: int) -> list[tuple[float, float, float, float]]:
    out = [(0.0, 0.0, 0.0, 1.0)] * n
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        for j in range(min(n, len(val))):
            if isinstance(val[j], Sequence) and len(val[j]) >= 4:
                out[j] = _norm_q_xyzw(float(val[j][0]), float(val[j][1]), float(val[j][2]), float(val[j][3]))
    return out


def resolve_post_reset_psi(rc: int, bin_psi: Mapping[int, Sequence[float]], bin_val: Mapping[int, Sequence[bool]], seed_psi: Mapping[int, Sequence[float]]) -> list[float]:
    bp, bv, sp = bin_psi.get(rc), bin_val.get(rc), seed_psi.get(rc)
    return [float(bp[j]) if (bp is not None and bv is not None and j < len(bp) and bv[j] and math.isfinite(float(bp[j]))) else (float(sp[j]) if (sp is not None and j < len(sp) and math.isfinite(float(sp[j]))) else 0.0) for j in range(N_IMU)]


def _quat_xyzw_to_mat3_batch(q_xyzw: np.ndarray) -> np.ndarray:
    q = np.asarray(q_xyzw, dtype=np.float64)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    n2 = x * x + y * y + z * z + w * w
    bad = (~np.isfinite(n2)) | (n2 <= 1e-12)
    inv = np.where(bad, 0.0, 1.0 / np.sqrt(np.where(bad, 1.0, n2)))
    x = np.where(bad, 0.0, x * inv)
    y = np.where(bad, 0.0, y * inv)
    z = np.where(bad, 0.0, z * inv)
    w = np.where(bad, 0.0, w * inv)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    m = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    m[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    m[..., 0, 1] = 2.0 * (xy - wz)
    m[..., 0, 2] = 2.0 * (xz + wy)
    m[..., 1, 0] = 2.0 * (xy + wz)
    m[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    m[..., 1, 2] = 2.0 * (yz - wx)
    m[..., 2, 0] = 2.0 * (xz - wy)
    m[..., 2, 1] = 2.0 * (yz + wx)
    m[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return m


def prescan_ref_seeded_window(recording: Any, f_start: int, f_last: int, *, compute_psi: bool = True) -> tuple[bool, bool, dict[int, list[float]], dict[int, list[bool]]]:
    recs = recording.records[f_start : f_last + 1]
    n_win = int(recs.shape[0])
    if n_win == 0: return False, False, {}, {}
    flags, npos = recs["flags"], recs["native"]["pos"]
    def _hand(bit: int, sl: int) -> bool:
        m = (flags & np.uint32(bit)) != 0
        if not bool(np.any(m)): return False
        p = npos[m, sl, :]
        return bool(np.any(np.all(np.isfinite(p), axis=1) & (np.sum(p.astype(np.float64) ** 2, axis=1) > 1e-8)))
    b_psi: dict[int, list[float]] = {}
    b_val: dict[int, list[bool]] = {}
    if compute_psi:
        rc_arr = recs["reset_counter"]
        rc0 = int(rc_arr[0])
        ch = np.flatnonzero(rc_arr[1:] != rc_arr[:-1]) + 1
        for s0, s1 in zip(np.concatenate(([0], ch)).tolist(), np.concatenate((ch, [n_win])).tolist()):
            seg_rc, cnt = int(rc_arr[s0]), s1 - s0
            if seg_rc == rc0: continue
            psi, val = [0.0] * N_IMU, [False] * N_IMU
            if cnt >= 10 and (sub := recs["imu"][s0:s1:3]).shape[0] >= 2:
                mr = _quat_xyzw_to_mat3_batch(sub["raw_rot"])
                ma = _quat_xyzw_to_mat3_batch(sub["adj_rot"])
                rr0, rr1, ra0, ra1 = mr[:-1], mr[1:], ma[:-1], ma[1:]
                wrx = 0.5 * (np.sum(rr1[..., 2, :] * rr0[..., 1, :], -1) - np.sum(rr1[..., 1, :] * rr0[..., 2, :], -1))
                wrz = 0.5 * (np.sum(rr1[..., 1, :] * rr0[..., 0, :], -1) - np.sum(rr1[..., 0, :] * rr0[..., 1, :], -1))
                wax = 0.5 * (np.sum(ra1[..., 2, :] * ra0[..., 1, :], -1) - np.sum(ra1[..., 1, :] * ra0[..., 2, :], -1))
                waz = 0.5 * (np.sum(ra1[..., 1, :] * ra0[..., 0, :], -1) - np.sum(ra1[..., 0, :] * ra0[..., 1, :], -1))
                cn, sn = np.sum(wrx * wax + wrz * waz, 0), np.sum(wrz * wax - wrx * waz, 0)
                for j in range(N_IMU):
                    if (cn[j] != 0.0 or sn[j] != 0.0) and math.isfinite(v := math.atan2(float(sn[j]), float(cn[j]))): psi[j], val[j] = v, True
            b_psi[seg_rc], b_val[seg_rc] = psi, val
    return _hand(HR_FLAG_L_HAND_CONN, 1), _hand(HR_FLAG_R_HAND_CONN, 2), b_psi, b_val


def seed_online_from_reference(*, skel: HumanSkeleton, strap: Any, online_mounting: Any, ah: Any, spine: Any, is_six_tracker: bool, yaw_drift_deg: Sequence[float], u_hat_ref_9x6: Sequence[Sequence[float]], u_min_eig_9: Sequence[float], u_ch_vec_3: Sequence[float], m_ref_deg_9: Sequence[float], stand_hmd_y: float, is_upright_start: bool, spine_w_sm: float, spine_floor_gain: float, posture_state: Any = None, bg: Any = None) -> None:
    _cm(strap, ("set_nominal_priors_from_skeleton", "setNominalPriorsFromSkeleton"), skel)
    if is_six_tracker:
        _cm(strap, ("set_active_topology", "setActiveTopology"), False, False, False)
        _cm(ah, ("set_active_topology", "set_active_topology_for_test", "setActiveTopologyForTest"), False, False, False)
    if hasattr(strap, "seed_locked_green"):
        strap.seed_locked_green(np.asarray(u_hat_ref_9x6, np.float64), np.asarray(u_min_eig_9, np.float64), np.asarray(u_ch_vec_3, np.float64), float(stand_hmd_y))
    elif hasattr(strap, "seed_from_reference"):
        strap.seed_from_reference(u_hat_ref_9x6, u_min_eig_9, u_ch_vec_3, stand_hmd_y)
    else:
        wm = {_EDGE_NAMES[e]: [float(v) for v in u_hat_ref_9x6[e][:6]] for e in range(TOTAL_EDGE_SLOTS) if _cm(strap, ("is_edge_solved", "isEdgeSolved"), e)}
        _cm(strap, ("load_warm_start", "load_warm_start_double_arrays", "loadWarmStartDoubleArrays"), wm)
        _cm(strap, ("clear_background_state", "clearBackgroundState"))
    _cm(online_mounting, ("clear_background_state", "clearBackgroundState"))
    _cm(online_mounting, ("load_saved_offsets_deg", "loadSavedOffsetsDeg"), [float(m_ref_deg_9[k]) for k in range(N_MOUNT_SLOTS)])
    if hasattr(online_mounting, "state"):
        online_mounting.state.gf[3] = float(stand_hmd_y)
        online_mounting.state.gi[3] = 1
        online_mounting.state.gi[4] = 100
    elif hasattr(online_mounting, "_yStandEma"):
        online_mounting._yStandEma, online_mounting._hasStandY, online_mounting._standInitSamples = float(stand_hmd_y), True, 100
    _cm(ah, ("clear_background_delta", "clearBackgroundDelta"))
    _cm(ah, ("set_calibrated_mounting_mode", "setCalibratedMountingMode"), True)
    if bg is not None:
        _cm(bg, ("set_calibrated_mounting_mode", "setCalibratedMountingMode"), True)
    _cm(ah, ("set_applied_yaw_deg", "set_applied_yaw_deg_for_test", "setAppliedYawDegForTest"), [float(v) for v in yaw_drift_deg[:N_IMU]])
    _cm(ah, ("set_target_safe_deg", "set_target_safe_deg_for_test", "setTargetSafeDegForTest"), [float(v) for v in yaw_drift_deg[:N_IMU]])
    if hasattr(ah, "state"):
        ah.state.stand_st[0] = float(stand_hmd_y)
        ah.state.stand_st[1] = 100.0
        ah.state.f64[AHR_F_ELAPSED_SINCE_RESET_S] = float(CAL_WINDOW_MAX_S) + 10.0
        ah.state.u8[AHR_U_CAL_LOCKED] = np.uint8(1)
        ah.state.u8[AHR_U_CAL_CH_LOCKED] = np.uint8(1)
        ah.state.f64[AHR_F_CAL_CH_YAW] = 0.0
        ah.state.f64[AHR_F_CAL_CH_INFO] = 1000.0
        ah.state.f64[AHR_F_CAL_AC_RMS] = 0.50
        ah.state.i64[AHR_I_CAL_N25_LOCKED] = 700
        ah.state.cal_edge_yaw[:] = 0.0
        ah.state.cal_edge_info[:] = 1000.0
        ah.state.b9[AHR_B_CAL_EDGE_LOCKED, :] = True
        ah.state.f64[AHR_F_LAST_UP_FRAC] = 1.0 if is_upright_start else 0.0
    elif hasattr(ah, "_cal_locked"):
        ah._stand_st[0], ah._stand_st[1], ah._cal_locked, ah._cal_ch_locked, ah._last_up_frac = float(stand_hmd_y), 100.0, True, True, (1.0 if is_upright_start else 0.0)
    elif hasattr(ah, "_calLocked"):
        ah._yStandM, ah._yStandSamples, ah._calLocked, ah._calChLocked, ah._lastUprightFrac = float(stand_hmd_y), 100, True, True, (1.0 if is_upright_start else 0.0)
    _cm(ah, ("refresh_snapshot", "refreshSnapshot"))
    if hasattr(spine, "state"):
        if math.isfinite(stand_hmd_y) and stand_hmd_y > 0.25:
            spine.state.buf[1] = f32(stand_hmd_y)
            spine.state.ist[0] = 40
        if math.isfinite(spine_w_sm): spine.state.buf[0] = max(0.0, min(1.0, float(spine_w_sm)))
        if math.isfinite(spine_floor_gain): spine.state.buf[2] = f32(max(0.25, min(1.0, float(spine_floor_gain))))
    elif hasattr(spine, "_buf") and hasattr(spine, "_ist"):
        if math.isfinite(stand_hmd_y) and stand_hmd_y > 0.25: spine._buf[1], spine._ist[0] = float(stand_hmd_y), 40
        if math.isfinite(spine_w_sm): spine._buf[0] = max(0.0, min(1.0, float(spine_w_sm)))
        if math.isfinite(spine_floor_gain): spine._buf[2] = max(0.25, min(1.0, float(spine_floor_gain)))
    if posture_state is not None:
        _cm(
            posture_state,
            ("set_expected_eye_height_m", "setExpectedEyeHeightM"),
            float(expected_eye_height_from_offsets_njit(skel.offsets)),
        )
        if math.isfinite(stand_hmd_y) and stand_hmd_y > 0.25 and hasattr(posture_state, "state"):
            ps = posture_state.state
            ps.f64[PS_F_Y_STAND] = float(stand_hmd_y)
            ps.i64[PS_I_Y_STAND_N] = 100
            ps.u8[PS_U_Y_STAND_VALID] = np.uint8(1)


@dataclass(slots=True)
class RefSeededReplayConfig:
    slimebin_path: str | Path; dump_live_pose_path: str | Path; seed_json_path: str | Path | None = None
    seed_data: dict[str, Any] | None = None; dump_status_json_path: str | Path | None = None; no_leg_tweaks: bool = False
    bg_ref_enabled: bool = True; bg_ref_lag_s: float = DEFAULT_BG_REF_LAG_S; bg_ref_latency_s: float = DEFAULT_BG_REF_LATENCY_S
    max_frames: int | None = None; profile_stages: bool = True; use_memmap: bool = True; server_version: str = "shark_py"
    num_threads: int = 3; shark_enabled: bool = True


def carry_attachment(arrays, recording, seed, f_start):
    """Transport only the seeded chest-local correction across confirmed yaw taps.

    From the seed-frame raw sensor, recorded adjusted sensor, and seed's world
    rotation get the seed epoch's recorded local mount. Right-multiply that
    fixed local correction onto subsequent recorded adjusted chest quaternions.
    Every recorded yaw reset remains on the left. No post-start segment fitting.
    """
    from scipy.spatial.transform import Rotation
    from shark_py.io.slimebin_feeder import HR_FLAG_IMU_CONN_BASE

    epochs = arrays.rc
    if (not seed.get("use_raw_mount_override")
            or int(arrays.rmo_rc[0]) != int(epochs[f_start])):
        return
    # The ordinary loader silently labels a row without a type "yaw". Inspect
    # the original rows here: an unknown or duplicate event ends the override.
    sidecar = recording.path.with_name(recording.path.stem + "_resets.jsonl")
    if not sidecar.is_file():
        return
    events = {}
    for line in sidecar.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            events.setdefault(row.get("resetCounter"), []).append(row.get("type"))
    j = 2
    if not arrays.flags[f_start] & (1 << (HR_FLAG_IMU_CONN_BASE+j)):
        return
    if not all(np.isfinite(q).all() and np.dot(q,q)>1e-10
               for q in (arrays.imu_raw_q[f_start,j],arrays.imu_adj_q[f_start,j])):
        return
    raw = Rotation.from_quat(arrays.imu_raw_q[f_start, j], scalar_first=True)
    recorded = Rotation.from_quat(arrays.imu_adj_q[f_start, j], scalar_first=True)
    world = Rotation.from_quat(arrays.rmo_l_wxyz[j],scalar_first=True)
    seeded_mount = Rotation.from_quat(arrays.rmo_r_wxyz[j],scalar_first=True)
    recorded_mount = (world * raw).inv() * recorded
    correction = recorded_mount.inv() * seeded_mount
    transitions = (np.flatnonzero(np.diff(epochs[f_start:])) + f_start + 1).tolist()
    for start, end in zip(transitions, transitions[1:] + [len(epochs)]):
        counter = int(epochs[start])
        if counter != int(epochs[start-1])+1 or events.get(counter) != ["yaw"]:
            break
        q = arrays.imu_adj_q[start:end, j]
        valid = np.isfinite(q).all(axis=1) & (np.sum(q*q,axis=1)>1e-10)
        if valid.any():
            q[valid] = (Rotation.from_quat(q[valid], scalar_first=True) * correction).as_quat(scalar_first=True)



def run_ref_seeded_replay(config: RefSeededReplayConfig, *, profile: StageProfile | None = None) -> dict[str, Any]:
    """Run Equalize reference-seeded window replay mirroring RefSeededReplayRunner.java."""
    seed = config.seed_data if config.seed_data is not None else (json.loads(Path(config.seed_json_path).read_text(encoding="utf-8")) if config.seed_json_path else None)
    if seed is None: raise ValueError("seed_json_path or seed_data required")
    f_start, f_end, layout = int(seed["f_start"]), int(seed["f_end"]), int(seed.get("layout", 9))
    if layout not in (6, 9): raise ValueError(f"Unsupported layout={layout}")
    is_6t, lt_en = layout == 6, not bool(config.no_leg_tweaks)
    yaw_d, cur_psi = _read_f64(seed.get("yaw_drift_deg"), N_IMU, 0.0), _read_f64(seed.get("psi_seg_rad"), N_IMU, 0.0)
    u_ref = [_read_f64(seed["u_hat_ref"][e] if (isinstance(seed.get("u_hat_ref"), Sequence) and e < len(seed["u_hat_ref"])) else None, 6, 0.0) for e in range(TOTAL_EDGE_SLOTS)]
    seed_psi_rc = {int(str(k).strip()): _read_f64(v, N_IMU, 0.0) for k, v in (seed.get("psi_seg_rad_by_rc") or {}).items() if str(k).strip().lstrip("-").isdigit()}
    use_rmo, rmo_rc = bool(seed.get("use_raw_mount_override", False)), int(seed.get("raw_mount_override_rc", seed.get("rc_start", -1)))
    rmo_l, rmo_r = _read_q_arr(seed.get("raw_mount_left_xyzw"), N_IMU), _read_q_arr(seed.get("raw_mount_right_xyzw"), N_IMU)
    prof = profile if profile is not None else StageProfile(enabled=bool(config.profile_stages))
    prof.start_wall(); t_w0 = time.perf_counter_ns()
    sb_path, dump_path = Path(config.slimebin_path), Path(config.dump_live_pose_path)
    rec = mgr = None
    try:
        with prof.stage("load_and_window_prescan"):
            rec = load_slimebin(sb_path, use_memmap=bool(config.use_memmap), run_prescan=False)
            if f_start < 0 or f_start >= rec.n_frames: raise ValueError(f"f_start={f_start} out of [0,{rec.n_frames})")
            f_last = min(rec.n_frames - 1, max(f_start, f_end))
            if config.max_frames is not None: f_last = min(f_last, f_start + max(1, int(config.max_frames)) - 1)
            meta, rtypes = rec.meta, {k: v.reset_type for k, v in rec.reset_map.items()}
            any_l, any_r, b_psi, b_val = prescan_ref_seeded_window(rec, f_start, f_last, compute_psi=bool(config.shark_enabled))
            meta_l, meta_r = resolve_meta_hand_conn(meta, any_l, any_r)
            head_t = make_replay_tracker(0, "HEAD", "HEAD", has_position=True, allow_reset=False, is_hmd=True)
            lh_t = make_replay_tracker(10, "LEFT_HAND", "LEFT_HAND", has_position=True, allow_reset=False, is_hmd=False) if any_l else None
            rh_t = make_replay_tracker(11, "RIGHT_HAND", "RIGHT_HAND", has_position=True, allow_reset=False, is_hmd=False) if any_r else None
            skel_tr = [head_t]
            unass_h: list[Tracker] = []
            if lh_t is not None:
                (skel_tr if meta_l else unass_h).append(lh_t)
            if rh_t is not None:
                (skel_tr if meta_r else unass_h).append(rh_t)
            for j in range(N_IMU):
                ts = make_replay_tracker(1 + j, f"SKEL_{IMU_NAMES[j]}", IMU_NAMES[j], has_position=False, allow_reset=False, is_hmd=False)
                if (not is_6t) or (j not in ABSENT_6T_SLOTS): skel_tr.append(ts)
            skel = HumanSkeleton(skel_tr, build_offsets_map(meta))
            if unass_h: setattr(skel, "fallback_trackers_override", unass_h)
            enf_c, rigid_pip = apply_meta_skeleton_config(skel, meta, leg_tweaks_enabled=lt_en)
            shark_en = bool(config.shark_enabled)
            mgr, bg_en = ReplayIkHeadingManager(skel), bool(config.bg_ref_enabled) and shark_en
            _cm(mgr.bg_ref, ("set_enabled_state", "setEnabledState"), bg_en)
            setattr(mgr.bg_ref, "nominalLagS", float(config.bg_ref_lag_s))
            _cm(mgr.bg_ref, ("set_bone_offsets_from_skeleton", "setBoneOffsetsFromSkeleton"), skel)
            mgr.analytical_spine.enabled = rigid_pip and shark_en
            _cm(mgr.posture_state, ("set_expected_eye_height_m", "setExpectedEyeHeightM"), float(expected_eye_height_from_offsets_njit(skel.offsets)))
            _cm(mgr.posture_state, ("reset",))
            m_ref_deg = _read_f64(seed.get("m_ref_deg"), N_IMU, 0.0)
            if shark_en:
                seed_online_from_reference(
                    skel=skel, strap=mgr.otpe, online_mounting=mgr.online_mounting, ah=mgr.auto_heading, spine=mgr.analytical_spine,
                    is_six_tracker=is_6t, yaw_drift_deg=yaw_d, u_hat_ref_9x6=u_ref,
                    u_min_eig_9=_read_f64(seed.get("u_min_eig"), TOTAL_EDGE_SLOTS, 60.0),
                    u_ch_vec_3=_read_f64(seed.get("u_ch_vec"), 3, 0.0),
                    m_ref_deg_9=m_ref_deg,
                    stand_hmd_y=float(seed.get("stand_hmd_y", 1.70)),
                    is_upright_start=bool(seed.get("is_upright_start", True)),
                    spine_w_sm=float(seed.get("spine_w_sm", 0.0)),
                    spine_floor_gain=float(seed.get("spine_floor_gain", 1.0)),
                    posture_state=mgr.posture_state,
                    bg=mgr.bg_ref,
                )
            else:
                if is_6t:
                    _cm(mgr.otpe, ("set_active_topology", "setActiveTopology"), False, False, False)
                    _cm(mgr.auto_heading, ("set_active_topology", "set_active_topology_for_test", "setActiveTopologyForTest"), False, False, False)
                _disable_shark_manager(mgr)
                if hasattr(mgr.auto_heading, "state"):
                    for k in range(N_IMU):
                        mgr.auto_heading.state.applied_deg[k] = float(yaw_d[k])
                        mgr.auto_heading.state.applied_rad[k] = float(yaw_d[k]) * DEG_TO_RAD
                else:
                    _cm(mgr.auto_heading, ("set_applied_yaw_deg", "set_applied_yaw_deg_for_test", "setAppliedYawDegForTest"), [float(v) for v in yaw_d[:N_IMU]])
            win_rcs = np.unique(rec.records["reset_counter"][f_start : f_last + 1]).tolist()
            rc0 = int(rec.records["reset_counter"][f_start])
            seg_psi_ovr: dict[int, list[float]] = {rc0: cur_psi}
            for rck in win_rcs:
                rci = int(rck)
                if rci != rc0:
                    seg_psi_ovr[rci] = resolve_post_reset_psi(rci, b_psi, b_val, seed_psi_rc)
            sb = build_slimebin_arrays(
                rec, layout=layout, f_start=f_start, f_end=f_last + 1,
                seg_psi_override=seg_psi_ovr, use_raw_mount_override=use_rmo,
                raw_mount_override_rc=rmo_rc, raw_mount_left_xyzw=rmo_l, raw_mount_right_xyzw=rmo_r,
                has_hand_l=any_l, has_hand_r=any_r,
            )
            carry_attachment(sb, rec, seed, f_start)
            if not shark_en:
                _bake_stock_ref_alignment(sb, rc0, f_start, f_last, yaw_d, m_ref_deg, use_rmo, rmo_rc)
            out = allocate_live_pose_out(f_last - f_start + 1, enabled=True)

        loop_res = _run_compiled_loop(
            skel=skel, mgr=mgr, sb=sb, out=out,
            f_start=f_start, f_end=f_last + 1, stride=1, layout=layout,
            enforce_c=enf_c, lt_en=lt_en, bg_en=bg_en, bg_lat=float(config.bg_ref_latency_s),
            dump_lv2=True, trace_cfg=None, ref_seeded=True, yaw_d=yaw_d,
            pre_transitions=None, reset_types=rtypes,
            num_threads=int(config.num_threads), prof=prof, shark_enabled=shark_en,
        )
        prof.tic("dump_slimelv2")
        write_live_pose_bulk(dump_path, out, int(out.out_i64[OUT_I64_N_WRITTEN]), layout=layout, stride=1)
        prof.toc("dump_slimelv2")

        wall_s = (time.perf_counter_ns() - t_w0) * 1e-9
        prof.stop_wall()
        n_out = int(out.out_i64[OUT_I64_N_REPLAYED])
        t0_err = float(out.out_f64[OUT_F64_T0_MAX_ERR_DEG])
        sidecar = {
            "schema_version": 2, "runner": "RefSeededReplayRunner", "recording": sb_path.name,
            "layout": layout, "f_start": f_start, "f_end": f_last, "n_frames_replayed": n_out,
            "t0_max_err_deg": _round_n(t0_err, 4), "raw_mount_override": use_rmo, "raw_mount_override_rc": rmo_rc,
            "psi_updates_midclip": int(loop_res["psi_upd"]), "server_version": config.server_version,
            "shark_enabled": bool(shark_en),
            "capture_server_version": str(meta.get("serverVersion", "unknown")) if isinstance(meta, Mapping) else "unknown",
            "background_reference": _build_bg_json(bg_en, config.bg_ref_lag_s, config.bg_ref_latency_s, _cm(mgr.bg_ref, ("get_snapshot", "getSnapshot"))),
            "accel_polarity": {
                "enabled": bool(mgr.accel_polarity.enabled),
                "pol_ops": [int(x) for x in loop_res["b"].ap.pol_op.tolist()],
                "stages": [int(x) for x in loop_res["b"].ap.stage.tolist()],
                "trusted_mask": int(mgr.accel_polarity.accel_trusted_mask),
                "events": loop_res["pol_ev"],
            },
        }
        sp_p = Path(config.dump_status_json_path) if config.dump_status_json_path else Path(f"{dump_path}.status.json")
        sp_p.parent.mkdir(parents=True, exist_ok=True)
        sp_p.write_text(json.dumps(sidecar, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        return {**sidecar, "wall_s": _round_n(wall_s, 3), "strap_locked": bool(_cm(mgr.otpe, ("is_locked_green", "isLockedGreen"))), "n_green": int(_cm(mgr.otpe, ("n_green_edges", "nGreenEdges")) or 0), "stage_profile": prof.to_dict()}
    finally:
        _cleanup((mgr, "shutdown"), (rec, "close"))


def _batch_worker_init() -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "TORCH_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[k] = "1"


def _run_one(task: tuple[int, EtalonReplayConfig | RefSeededReplayConfig]) -> tuple[int, dict[str, Any]]:
    cfg = dataclasses.replace(task[1], num_threads=1)
    return task[0], (run_etalon_replay(cfg) if isinstance(cfg, EtalonReplayConfig) else run_ref_seeded_replay(cfg))


def resolve_batch_workers(requested: int | None, n_tasks: int, *, min_ram_headroom_gb: float = 6.0, est_ram_per_worker_gb: float = 1.0, max_default_workers: int = 12) -> int:
    if n_tasks <= 0: return 0
    cores, avail = os.cpu_count() or 2, 16.0
    try:
        import psutil
        cores, avail = int(psutil.cpu_count(logical=False) or cores), float(psutil.virtual_memory().available) / float(1024**3)
    except Exception:
        pass
    cap = min(max(1, cores - 1), max(1, int(max(0.0, avail - min_ram_headroom_gb) // max(0.25, est_ram_per_worker_gb))))
    return max(1, min(min(max_default_workers, cap) if requested is None else min(int(requested), cap), n_tasks))


def run_batch_replays(configs: Sequence[EtalonReplayConfig | RefSeededReplayConfig], max_workers: int | None = None, *, min_ram_headroom_gb: float = 6.0, est_ram_per_worker_gb: float = 1.0) -> list[dict[str, Any]]:
    if not configs: return []
    out: list[dict[str, Any] | None] = [None] * len(configs)
    with ProcessPoolExecutor(max_workers=resolve_batch_workers(max_workers, len(configs), min_ram_headroom_gb=min_ram_headroom_gb, est_ram_per_worker_gb=est_ram_per_worker_gb), initializer=_batch_worker_init, max_tasks_per_child=1) as ex:
        for i, res in ex.map(_run_one, list(enumerate(configs))): out[i] = res
    gc.collect()
    return [r for r in out if r is not None]


def _parse_trace_window_arg(raw: str) -> tuple[float, float]:
    parts = raw.split(":")
    if len(parts) != 2: raise argparse.ArgumentTypeError(f"Expected t0:t1, got {raw}")
    t0, t1 = float(parts[0].strip()), float(parts[1].strip())
    if (not math.isfinite(t0)) or (not math.isfinite(t1)) or t0 > t1: raise argparse.ArgumentTypeError(f"Bad bounds: {raw}")
    return t0, t1


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SHARK headless deterministic replay runner (Etalon & RefSeeded/Equalize).")
    p.add_argument("--slimebin", required=True); p.add_argument("--seed-json", default=None); p.add_argument("--events", default=None); p.add_argument("--out", default=None); p.add_argument("--dump-live-pose", default=None); p.add_argument("--dump-status-json", default=None)
    p.add_argument("--trace-window", type=_parse_trace_window_arg, default=None); p.add_argument("--trace-hz", type=float, default=10.0); p.add_argument("--trace-out", default=None); p.add_argument("--no-leg-tweaks", action="store_true"); p.add_argument("--warm-start", action="store_true")
    p.add_argument("--stride", type=int, default=1); p.add_argument("--layout", type=int, choices=(6, 9), default=9); p.add_argument("--max-frames", type=int, default=None); p.add_argument("--end-time-s", type=float, default=None)
    p.add_argument("--no-bg-ref", action="store_true"); p.add_argument("--no-shark", action="store_true"); p.add_argument("--pose-disagreement-guard", action="store_true"); p.add_argument("--bg-ref-lag-s", type=float, default=DEFAULT_BG_REF_LAG_S); p.add_argument("--bg-ref-latency-s", type=float, default=DEFAULT_BG_REF_LATENCY_S); p.add_argument("--no-profile", action="store_true")
    p.add_argument("--threads", type=int, default=3)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    p = build_arg_parser(); ns = p.parse_args(argv); prof = StageProfile(enabled=not bool(ns.no_profile))
    if ns.seed_json is not None:
        if ns.dump_live_pose is None: p.error("--dump-live-pose required with --seed-json")
        res = run_ref_seeded_replay(RefSeededReplayConfig(ns.slimebin, ns.dump_live_pose, seed_json_path=ns.seed_json, dump_status_json_path=ns.dump_status_json, no_leg_tweaks=ns.no_leg_tweaks, bg_ref_enabled=not ns.no_bg_ref, bg_ref_lag_s=ns.bg_ref_lag_s, bg_ref_latency_s=ns.bg_ref_latency_s, max_frames=ns.max_frames, profile_stages=prof.enabled, num_threads=int(ns.threads), shark_enabled=not ns.no_shark), profile=prof)
        print(f"REF_SEEDED_OK frames={res['n_frames_replayed']} range=[{res['f_start']}..{res['f_end']}] layout={res['layout']}T t0_max_err={res['t0_max_err_deg']:.4f} deg bg_solves={res['background_reference'].get('solves_completed', 0)} wall={res['wall_s']:.2f}s")
    else:
        res = run_etalon_replay(EtalonReplayConfig(ns.slimebin, events_path=ns.events, out_json_path=ns.out, dump_live_pose_path=ns.dump_live_pose, dump_status_json_path=ns.dump_status_json, trace_window=ns.trace_window, trace_hz=ns.trace_hz, trace_out_path=ns.trace_out, no_leg_tweaks=ns.no_leg_tweaks, warm_start=ns.warm_start, stride=ns.stride, layout=ns.layout, max_frames=ns.max_frames, end_time_s=ns.end_time_s, bg_ref_enabled=not ns.no_bg_ref, bg_ref_lag_s=ns.bg_ref_lag_s, bg_ref_latency_s=ns.bg_ref_latency_s, profile_stages=prof.enabled, num_threads=int(ns.threads), shark_enabled=not ns.no_shark, pose_disagreement_guard=bool(ns.pose_disagreement_guard)), profile=prof)
        sm = res["summary"]
        print(f"ETALON_OK recording={res['recording']} frames={res['n_frames_replayed']} layout={res['layout']}T stride={res['stride']} n_green={sm['final_n_green']}/{sm['final_active_edges']} nans={sm['nan_count']} max_stretch_mm={sm['max_bone_stretch_mm']:.6f} bg_solves={res['background_reference'].get('solves_completed', 0)} fps={res['fps']:.1f} wall={res['elapsed_s']:.2f}s")
    if prof.enabled: print(prof.format_report())
    return 0


__all__ = ["EtalonReplayConfig", "RefSeededReplayConfig", "ReplayIkHeadingManager", "ReplayLiveSwapView", "ReplayStatusSnapshot", "SPINE_OUT_DIM", "StageProfile", "TRACE_CSV_HEADER", "TRACE_SLOT_NAMES", "apply_meta_skeleton_config", "build_arg_parser", "build_offsets_map", "clean_trace_double", "main", "make_replay_tracker", "prescan_ref_seeded_window", "resolve_batch_workers", "resolve_post_reset_psi", "run_batch_replays", "run_etalon_replay", "run_ref_seeded_replay", "seed_online_from_reference"]
if __name__ == "__main__": raise SystemExit(main())
