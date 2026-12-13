"""Unified First-Time Setup calibrator backed by single-pass UnifiedCalibrationSolver.

1-to-1 mirror of SlimeVR-Server Wave 3 FirstTimeSetupCalibrator.kt:
  - Physical body IMU discovery (assigned + unassigned across 6T/7T/9T; excludes external 6-DoF optical)
  - Full-rate 200 Hz SoA capture of raw IMUs, HMD, and controllers
  - Single-pass PhysicsProportionsCalibrator -> UnifiedCalibrationSolver (blind_unassigned_mode, y_floor_hint_m=0.0)
  - 6T WAIST->HIP canonical remap, conditional swap re-solve, MAX_RETAINED_SOLVE_FRAMES=16_000
  - Direct canonical apply or un-permuted mounting + filtered OTPE warm-start handoff
"""
from __future__ import annotations

from dataclasses import make_dataclass, replace
from enum import Enum
import math
import threading
import time
from typing import Any, Callable, List, Optional, Sequence

import numpy as np
from numba import njit

from shark_py.shark.blind_tracker_auto_id import defaultApplySwapsForCandidates
from shark_py.shark.calib_unified_types import MAX_BODY_SLOTS, TOTAL_EDGE_SLOTS
from shark_py.shark.ik_capture_buffer import IkCaptureBuffer, IkSkeletonCaptureHelper
from shark_py.shark.calib_unified_types import (
    PolarityBindingSnapshot,
    is_physical_body_imu_base as _is_physical_body_imu_base,
    make_empty_polarity_snapshot,
    revalidate_polarity_snapshot_in_place,
    snapshot_prior_polarity,
)
from shark_py.shark.ik_math import RAD_TO_DEG, is_finite_quat, is_finite_xyz
from shark_py.slimevr.human_skeleton import HumanSkeleton, SkeletonConfigOffsets
from shark_py.slimevr.math_quat import qto_mat3_s
from shark_py.slimevr.tracker import (
    ArmsResetModes,
    NUM_IMUS,
    SLOT_CHEST,
    SLOT_HIP,
    SLOT_L_SH,
    SLOT_L_TH,
    SLOT_L_UA,
    SLOT_R_SH,
    SLOT_R_TH,
    SLOT_R_UA,
    SLOT_WAIST,
    Tracker,
    TrackerDataType,
    TrackerPosition,
)

_SLOT_TO_TPOS = (
    TrackerPosition.HIP,
    TrackerPosition.WAIST,
    TrackerPosition.CHEST,
    TrackerPosition.LEFT_UPPER_LEG,
    TrackerPosition.RIGHT_UPPER_LEG,
    TrackerPosition.LEFT_LOWER_LEG,
    TrackerPosition.RIGHT_LOWER_LEG,
    TrackerPosition.LEFT_UPPER_ARM,
    TrackerPosition.RIGHT_UPPER_ARM,
)
_TPOS_TO_SLOT = {p: i for i, p in enumerate(_SLOT_TO_TPOS)}
_SKEL_POS_20 = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 13, 14, 17, 18, 19, 20)
_TIER_SLOTS = {"HIP": (0,), "WAIST": (1,), "CHEST": (2,), "THIGH": (3, 4), "SHIN": (5, 6), "UPPER_ARM": (7, 8)}
_REQ_NON_PELVIS_MASK = (1 << SLOT_CHEST) | (1 << SLOT_L_TH) | (1 << SLOT_R_TH) | (1 << SLOT_L_SH) | (1 << SLOT_R_SH)
_TORSO_TIERS = ("HIP", "WAIST", "CHEST")

SetupState = Enum("SetupState", {"IDLE": "IDLE", "CAPTURING": "CAPTURING", "SOLVED": "SOLVED", "ERROR": "ERROR"})
UnassignedMappingView = make_dataclass(
    "UnassignedMappingView",
    [
        ("trackerId", int),
        ("trackerName", str),
        ("predictedRole", str),
        ("predictedRoleIndex", int),
        ("bodyPart", str),
        ("boneTier", str),
        ("confident", bool),
        ("assigned", bool),
    ],
    frozen=True,
    slots=True,
)
SetupSummaryView = make_dataclass(
    "SetupSummaryView",
    [
        ("ok", bool),
        ("message", str),
        ("eyeHeightCm", float),
        ("estimatedFullHeightCm", float),
        ("footSlideOldCm", float),
        ("footSlideNewCm", float),
        ("mountingAppliedCount", int),
        ("mountingTotalCount", int),
        ("mountingSummary", str),
        ("strapWarmStartReadyCount", int),
        ("strapWarmStartTotalCount", int),
        ("armsSolved", bool),
        ("armSummary", str),
        ("floorMismatchDetected", bool),
        ("estimatedFloorOffsetCm", float),
        ("unassignedDetectedCount", int),
        ("unassignedMappings", list),
        ("swapDetected", bool),
        ("snrLr", float),
        ("lrConfident", bool),
        ("defaultApplySwaps", bool),
        ("swapCandidates", list),
        ("diffs", list),
    ],
    frozen=True,
    slots=True,
)
FirstTimeSetupView = make_dataclass(
    "FirstTimeSetupView",
    [
        ("state", str),
        ("connectedImuCount", int),
        ("assignedImuCount", int),
        ("unassignedImuCount", int),
        ("elapsedSec", float),
        ("frameCount", int),
        ("headTurnFrames", int),
        ("squatBendFrames", int),
        ("standLocked", bool),
        ("readyToSolve", bool),
        ("errorMessage", Optional[str]),
        ("summary", Optional[SetupSummaryView]),
        ("savedRecordingPath", Optional[str], None),
        ("savedRecordingName", Optional[str], None),
        ("savedRecordingBytes", int, 0),
        ("autoStoppedAtLimit", bool, False),
    ],
    frozen=True,
    slots=True,
)
State, SetupResult, SetupSnapshot = SetupState, SetupSummaryView, FirstTimeSetupView


@njit(nogil=True, cache=True)
def _ang_spd(ra: np.ndarray, oa: int, rb: np.ndarray, ob: int, dt: float) -> float:
    tr = 0.0
    for j in range(9):
        tr += ra[oa + j] * rb[ob + j]
    c = (tr - 1.0) * 0.5
    if c < -1.0:
        c = -1.0
    elif c > 1.0:
        c = 1.0
    return math.acos(c) * RAD_TO_DEG / (dt if dt > 1e-3 else 1e-3)


@njit(nogil=True, cache=True)
def _live_progress_step_njit(
    t_s: float,
    ph: np.ndarray,
    qh: np.ndarray,
    q_row: np.ndarray,
    k_total: int,
    cur_hm: np.ndarray,
    prev_hm: np.ndarray,
    prev_hp: np.ndarray,
    cur_rm: np.ndarray,
    prev_rm: np.ndarray,
    ref_rm: np.ndarray,
    st_f: np.ndarray,
    st_i: np.ndarray,
) -> None:
    qto_mat3_s(qh[0], qh[1], qh[2], qh[3], cur_hm, 0)
    nm = k_total * 9
    for bi in range(k_total):
        qto_mat3_s(q_row[bi, 0], q_row[bi, 1], q_row[bi, 2], q_row[bi, 3], cur_rm, bi * 9)
    if st_i[0] == 0:
        if nm > 0:
            prev_rm[:nm] = cur_rm[:nm]
        prev_hm[:9], prev_hp[:3], st_f[0], st_i[0] = cur_hm[:9], ph[:3], t_s, 1
        return
    dt = max(t_s - st_f[0], 1e-3)
    max_w = 0.0
    wh = _ang_spd(prev_hm, 0, cur_hm, 0, dt)
    hmd_spd = math.sqrt((ph[0] - prev_hp[0]) ** 2 + (ph[1] - prev_hp[1]) ** 2 + (ph[2] - prev_hp[2]) ** 2) / dt
    for bi in range(k_total):
        w = _ang_spd(prev_rm, bi * 9, cur_rm, bi * 9, dt)
        if w > max_w:
            max_w = w
    if st_i[4] == 0:
        st_f[2] = (st_f[2] + dt) if (t_s >= 1.0 and wh < 6.0 and hmd_spd < 0.12 and max_w < 5.0) else 0.0
        if st_f[2] >= 0.8:
            st_i[4] = 1
    if st_i[1] == 0 and max(wh, max_w) < 15.0:
        if nm > 0:
            ref_rm[:nm] = cur_rm[:nm]
        st_f[1], st_i[1] = ph[1], 1
    if wh > 25.0 and max_w < 15.0:
        st_i[2] += 1
    if st_i[1] != 0:
        mc = 1.0
        for bi in range(k_total):
            o = bi * 9
            c = cur_rm[o + 3] * ref_rm[o + 3] + cur_rm[o + 4] * ref_rm[o + 4] + cur_rm[o + 5] * ref_rm[o + 5]
            if c < -1.0:
                c = -1.0
            elif c > 1.0:
                c = 1.0
            if c < mc:
                mc = c
        if mc < 0.94 or (st_f[1] - ph[1]) >= 0.15:
            st_i[3] += 1
    if nm > 0:
        prev_rm[:nm] = cur_rm[:nm]
    prev_hm[:9], prev_hp[:3], st_f[0] = cur_hm[:9], ph[:3], t_s


def _tpos(tr: Any) -> Any:
    return getattr(tr, "position", getattr(tr, "trackerPosition", None))


def _set_tpos(tr: Any, pos: Any) -> None:
    if hasattr(tr, "set_position_role"):
        tr.set_position_role(TrackerPosition.NONE if pos is None else pos)
    else:
        setattr(tr, "trackerPosition", pos)


def _resolve_pool(skel: Any) -> tuple[Any, Any]:
    srv = getattr(getattr(skel, "humanPoseManager", None), "server", None)
    sa = getattr(srv, "allTrackers", None) if srv is not None else None
    fb = getattr(getattr(skel, "highRateRecorder", None), "fallbackTrackersOverride", None)
    return srv, (
        sa
        if sa is not None
        else (fb if fb is not None else getattr(skel, "fallback_trackers_override", getattr(skel, "all_trackers", None)))
    )


def _ocall(obj: Any, sn: str, cm: str, *a: Any) -> Any:
    return (getattr(obj, sn, None) or getattr(obj, cm))(*a)


def _build_u_nom(est: Any, use_l: bool) -> np.ndarray:
    n_edges = int(getattr(type(est), "TOTAL_EDGE_SLOTS", TOTAL_EDGE_SLOTS))
    out = np.zeros((n_edges, 6), dtype=np.float64)
    ws = bool(getattr(est, "warm_started", getattr(est, "warmStarted", False)))
    iw = getattr(est, "is_edge_warm_trusted", getattr(est, "isEdgeWarmTrusted", None))
    for e in range(n_edges):
        is_trusted = bool(_ocall(est, "is_edge_green", "isEdgeGreen", e)) or (bool(iw(e)) if iw is not None else ws)
        if use_l and is_trusted:
            _ocall(est, "copy_edge_u", "copyEdgeU", e, out[e])
        else:
            _ocall(est, "copy_edge_prior", "copyEdgePrior", e, out[e])
    return out


class FirstTimeSetupCalibrator:
    """Unified First-Time Setup calibrator (Wave 3 single-pass UnifiedCalibrationSolver)."""

    SetupState = State = SetupState
    INITIAL_CAP: int = 2048
    MAX_FRAMES: int = 24_000
    MIN_SAMPLE_INTERVAL_NS: int = 5_000_000
    HEARTBEAT_INTERVAL_NS: int = 40_000_000
    READY_MIN_FRAMES: int = 150
    READY_MIN_SEC: float = 5.0
    SNR_LR_CONFIDENT: float = 15.0
    STALE_IMU_NS: int = 100_000_000
    MAX_LIVE_SCAN: int = 64
    MAX_RETAINED_SOLVE_FRAMES: int = 16_000
    SKELETON_TRACKER_SLOTS: int = 20

    captureState = property(lambda s: s._capture_state)
    isCapturing = property(lambda s: s._capture_state == SetupState.CAPTURING)
    isIdle = property(lambda s: s._capture_state == SetupState.IDLE)

    @staticmethod
    def isPhysicalBodyImu(tr: Optional[Tracker]) -> bool:
        if tr is None:
            return False
        live = bool(getattr(tr, "send_data", False)) or bool(getattr(getattr(tr, "status", None), "sendData", False))
        if not live:
            return False
        flag = getattr(tr, "isPhysicalImuWithAccelFlag", None)
        if flag is not None:
            return bool(flag)
        return (
            (not bool(getattr(tr, "is_external_6dof", False)))
            and (not tr.is_internal)
            and (not tr.is_hmd)
            and (not tr.is_computed)
            and (not tr.has_pos)
            and tr.has_rot
            and tr.has_acc
            and tr.data_type == TrackerDataType.ROTATION
            and (tr.is_imu or getattr(tr, "device", None) is None)
        )

    is_physical_body_imu = isPhysicalBodyImu

    @staticmethod
    def slotForTrackerPosition(pos: Any, hasChestTracker: bool) -> int:
        if pos == TrackerPosition.UPPER_CHEST:
            return SLOT_CHEST if not hasChestTracker else -1
        return _TPOS_TO_SLOT.get(pos, -1) if pos is not None else -1

    @staticmethod
    def trackerPositionForSlot(slot: int) -> TrackerPosition:
        s = int(slot)
        if 0 <= s < NUM_IMUS:
            return _SLOT_TO_TPOS[s]
        raise ValueError(f"Invalid body IMU slot: {s}")

    @classmethod
    def collectAllTrackersForSync(cls, skeleton: HumanSkeleton, extraTrackers: Sequence[Tracker]) -> List[Tracker]:
        pt = getattr(skeleton, "pos_trackers", None)
        out: List[Tracker] = []
        seen: set[int] = set()
        for tr in (*([pt[p] for p in _SKEL_POS_20] if pt is not None else ()), *extraTrackers):
            if tr is not None and id(tr) not in seen:
                seen.add(id(tr))
                out.append(tr)
        return out

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._capture_state: SetupState = SetupState.IDLE
        self._last_elapsed_sec: float = 0.0
        self._k_total = self._snap_assigned = self._snap_unassigned = self._snap_extra = self._start_ns = 0
        self._captured_trackers: List[Tracker] = []
        self._snapshot_pool: List[Tracker] = []
        self._initial_slots = np.empty(0, dtype=np.int32)
        self._cap_buf: Optional[IkCaptureBuffer] = None
        self._capture_helper = IkSkeletonCaptureHelper(initial_max_trackers=NUM_IMUS)
        self._live_cur_rm = self._live_prev_rm = self._live_ref_rm = np.empty(0, dtype=np.float64)
        self._live_cur_hm = np.zeros(9, dtype=np.float64)
        self._live_prev_hm = np.zeros(9, dtype=np.float64)
        self._live_prev_hp = np.zeros(3, dtype=np.float64)
        self._st_f = np.zeros(3, dtype=np.float64)
        self._st_i = np.zeros(5, dtype=np.int64)

        self._pending_cal: Any = None
        self._pending_prop: Any = None
        self._pending_blind_mode: bool = False
        self._pending_lr_confident: bool = False
        self._pending_swaps: List[Any] = []
        self._pending_initial_canon_slots = np.empty(0, dtype=np.int32)
        self._pending_predicted_slots = np.empty(0, dtype=np.int32)
        self._pending_raw_slot_for_canonical = np.empty(0, dtype=np.int32)
        self._pending_arms_mode: ArmsResetModes = ArmsResetModes.BACK
        self._last_summary: Optional[SetupSummaryView] = None
        self._last_error: Optional[str] = None
        self._polarity_snapshot: Optional[PolarityBindingSnapshot] = None
        self._last_applied_polarity: Optional[tuple[np.ndarray, int, int, np.ndarray, bool, Optional[PolarityBindingSnapshot]]] = None

    def get_last_applied_polarity_handoff(self) -> Optional[tuple[np.ndarray, int, int, np.ndarray, bool, Optional[PolarityBindingSnapshot]]]:
        with self._lock:
            return self._last_applied_polarity

    getLastAppliedPolarityHandoff = get_last_applied_polarity_handoff

    def _release_frames(self) -> None:
        if self._cap_buf is not None:
            self._cap_buf.release()
        self._cap_buf = None
        self._capture_helper.reset_timing()
        self._live_cur_rm = self._live_prev_rm = self._live_ref_rm = np.empty(0, dtype=np.float64)

    def _clear_pending(self) -> None:
        self._pending_cal = None
        self._pending_prop = None
        self._pending_blind_mode = False
        self._pending_lr_confident = False
        self._pending_swaps = []
        self._pending_initial_canon_slots = np.empty(0, dtype=np.int32)
        self._pending_predicted_slots = np.empty(0, dtype=np.int32)
        self._pending_raw_slot_for_canonical = np.empty(0, dtype=np.int32)
        self._polarity_snapshot = None
        self._snapshot_pool = []

    def _scan_physical_imus(
        self,
        skel: HumanSkeleton,
        out_tr: Optional[List[Tracker]] = None,
        out_sl: Optional[List[int]] = None,
        out_pool: Optional[List[Tracker]] = None,
    ) -> tuple[int, int, int, int]:
        _, pool = _resolve_pool(skel)
        pt = getattr(skel, "pos_trackers", None)
        items = list(pool) if pool is not None else ([pt[p] for p in _SKEL_POS_20 if pt[p] is not None] if pt is not None else [])
        if out_pool is not None:
            out_pool.extend(items)
        ch = pt[4] if pt is not None else getattr(skel, "chestTracker", None)
        has_ch = (
            ch is not None and (bool(getattr(ch, "send_data", False)) or bool(getattr(getattr(ch, "status", None), "sendData", False)))
        ) or any(self.isPhysicalBodyImu(t) and _tpos(t) == TrackerPosition.CHEST for t in items)
        seen: set[int] = set()
        um = tot = ass = unass = ext = 0
        for tr in items:
            if not self.isPhysicalBodyImu(tr) or id(tr) in seen:
                continue
            if len(seen) < self.MAX_LIVE_SCAN:
                seen.add(id(tr))
            pos = _tpos(tr)
            un = pos is None or pos == TrackerPosition.NONE
            s = -1 if un else self.slotForTrackerPosition(pos, has_ch)
            if un:
                tot += 1
                unass += 1
            elif s < 0 or (um & (1 << s)):
                ext += int(s < 0)
                continue
            else:
                um |= 1 << s
                tot += 1
                ass += 1
            if out_tr is not None:
                out_tr.append(tr)
            if out_sl is not None:
                out_sl.append(s)
        return tot, ass, unass, ext

    def start(self, skeleton: HumanSkeleton) -> None:
        with self._lock:
            self._release_frames()
            self._clear_pending()
            self._last_summary = None
            self._last_error = None
            self._last_applied_polarity = None
            trs: List[Tracker] = []
            sls: List[int] = []
            pool: List[Tracker] = []
            _, self._snap_assigned, self._snap_unassigned, self._snap_extra = self._scan_physical_imus(skeleton, trs, sls, pool)
            self._k_total = len(trs)
            self._captured_trackers = trs
            self._initial_slots = np.asarray(sls, dtype=np.int32)
            self._polarity_snapshot = snapshot_prior_polarity(trs)
            self._snapshot_pool = pool
            pt = getattr(skeleton, "pos_trackers", None)
            arm_m = next((getattr(tr, "arms_reset_mode", None) for tr in ((pt[15], pt[16]) if pt is not None else ()) if tr is not None), None)
            self._pending_arms_mode = ArmsResetModes.BACK if arm_m is None else arm_m
            ka = max(1, self._k_total)
            self._capture_helper = IkSkeletonCaptureHelper(initial_max_trackers=ka)
            self._live_cur_rm = np.zeros(ka * 9, dtype=np.float64)
            self._live_prev_rm = np.zeros(ka * 9, dtype=np.float64)
            self._live_ref_rm = np.zeros(ka * 9, dtype=np.float64)
            self._cap_buf = IkCaptureBuffer(
                k_slots=self._k_total,
                use_bitmasks=False,
                track_fresh_mask=True,
                include_hand_rot_and_reset=True,
                initial_cap=self.INITIAL_CAP,
                max_frames=self.MAX_FRAMES,
            )
            self._cap_buf.ensure_allocated()
            self._start_ns = 0
            self._last_elapsed_sec = 0.0
            self._capture_state = SetupState.CAPTURING
            self._st_f.fill(0.0)
            self._st_i.fill(0)

    def cancel(self) -> None:
        with self._lock:
            self._release_frames()
            self._clear_pending()
            self._k_total = self._snap_assigned = self._snap_unassigned = self._snap_extra = 0
            self._captured_trackers = []
            self._initial_slots = np.empty(0, dtype=np.int32)
            self._last_elapsed_sec = 0.0
            self._last_summary = None
            self._last_error = None
            self._last_applied_polarity = None
            self._capture_state = SetupState.IDLE
            self._st_f.fill(0.0)
            self._st_i.fill(0)

    def shutdown(self) -> None:
        with self._lock:
            self.cancel()

    def onTrackingPausedOrHmdOutage(self) -> None:
        with self._lock:
            if self._capture_state == SetupState.CAPTURING:
                self._capture_helper.clear_tick_timing()
                self._st_i[0] = 0

    on_tracking_paused_or_hmd_outage = onTrackingPausedOrHmdOutage

    def captureTickFromSkeleton(self, skeleton: HumanSkeleton, nowNs: Optional[int] = None) -> None:
        with self._lock:
            if self._capture_state != SetupState.CAPTURING or self._cap_buf is None:
                return
            if bool(getattr(skeleton, "pause_tracking", False)):
                self.onTrackingPausedOrHmdOutage()
                return
            now_ns = time.perf_counter_ns() if nowNs is None else int(nowNs)
            head = getattr(skeleton, "head_tracker", getattr(skeleton, "headTracker", None))
            htk = int(getattr(head, "last_data_tick_ns", 0)) if head is not None else 0
            if (
                head is None
                or (not getattr(head, "send_data", False))
                or (not getattr(head, "has_pos", False))
                or (not getattr(head, "has_rot", False))
                or (htk > 0 and (now_ns - htk) * 1e-6 > 100.0)
            ):
                self.onTrackingPausedOrHmdOutage()
                return
            qh = head.get_adjusted_rot() if hasattr(head, "get_adjusted_rot") else head.rot
            ph = head.pos
            if (not is_finite_xyz(float(ph[0]), float(ph[1]), float(ph[2]))) or (not is_finite_quat(float(qh[0]), float(qh[1]), float(qh[2]), float(qh[3]), 1e-24)):
                self.onTrackingPausedOrHmdOutage()
                return
            self._capture_helper.hand_cache.resolve(skeleton, now_ns)
            for _ht in (self._capture_helper.hand_cache.resolved_l, self._capture_helper.hand_cache.resolved_r):
                if _ht is not None and getattr(_ht, "has_rot", False) and hasattr(_ht, "get_adjusted_rot"):
                    _ht.get_adjusted_rot()
            t_s = 0.0 if self._start_ns == 0 else (now_ns - self._start_ns) * 1e-9
            if not self._capture_helper.capture_tick_from_skeleton(
                skeleton,
                now_ns,
                self._cap_buf,
                t_sec=t_s,
                trackers=self._captured_trackers,
                require_finite=True,
                absent_need_reset=True,
                compact_on_full=True,
            ):
                return
            if self._start_ns == 0:
                self._start_ns = now_ns
            self._last_elapsed_sec = t_s
            idx = self._cap_buf.count - 1
            _live_progress_step_njit(
                t_s,
                self._cap_buf.hmd_pos[idx],
                self._cap_buf.hmd_rot[idx],
                self._cap_buf.q_raw[idx],
                self._k_total,
                self._live_cur_hm,
                self._live_prev_hm,
                self._live_prev_hp,
                self._live_cur_rm,
                self._live_prev_rm,
                self._live_ref_rm,
                self._st_f,
                self._st_i,
            )

    capture_tick_from_skeleton = captureTickFromSkeleton

    def stopAndSolve(self, skeleton: HumanSkeleton, trackerPositionEstimator: Any) -> FirstTimeSetupView:
        with self._lock:
            if self._capture_state != SetupState.CAPTURING:
                return self.snapshot(skeleton)
            buf = self._cap_buf
            n = buf.count if buf is not None else 0
            if buf is None or n < 60 or self._last_elapsed_sec < 2.3 or buf.t_sec is None:
                return self._fail_stop(
                    skeleton,
                    f"Not enough frames captured ({n}). Record at least 5 seconds of standing, head turns, and squats/bends.",
                )
            try:
                from shark_py.shark.calib_proportions import PhysicsProportionsCalibrator

                floor_y = 0.0
                u_nom = _build_u_nom(trackerPositionEstimator, use_l=(self._snap_unassigned == 0))

                if self._snap_unassigned > 0:
                    k = self._k_total
                    if k not in (6, 7, 9):
                        pref = f"Found {k} unassigned IMUs." if self._snap_unassigned == k else f"Found {k} IMUs ({self._snap_unassigned} unassigned)."
                        msg = (
                            f"{pref} Assign Foot / extra trackers first (or turn them off during Blind Auto-ID); Blind Auto-ID identifies 6, 7, or 9 core body IMUs."
                            if (k == 8 or k > 9)
                            else f"Blind Auto-ID requires 6, 7, or 9 connected physical body IMUs (found {k})."
                        )
                        return self._fail_stop(skeleton, msg)

                    seed_slots = self._build_blind_seed_slots()
                    pcal = PhysicsProportionsCalibrator()
                    prop = self._solve_with_slot_mapping(
                        pcal=pcal,
                        skel=skeleton,
                        slot_mapping=seed_slots,
                        floor_y=floor_y,
                        u_nom=u_nom,
                        use_l=False,
                        run_swaps=True,
                        blind_mode=True,
                    )
                    if not prop.ok:
                        return self._fail_stop(skeleton, prop.message or "Unable to identify tracker roles from capture.")
                    verified_list = prop.verifiedRoleSlots
                    if (
                        verified_list is None
                        or len(verified_list) < k
                        or any(not (0 <= int(verified_list[bi]) < NUM_IMUS) for bi in range(k))
                    ):
                        return self._fail_stop(skeleton, f"Unable to identify all {k} tracker roles from capture.")
                    pred_slots = np.array([int(verified_list[bi]) for bi in range(k)], dtype=np.int32)
                    snr_lr = float(prop.swapSnrLr)
                    lr_c = bool(prop.swapLrConfident)
                    swaps = self._build_mixed_swap_candidates(pred_slots, snr_lr, lr_c)
                    mappings = self._build_unassigned_mappings(pred_slots, lr_c, applied=False)
                    extra = (
                        None
                        if lr_c
                        else f"Low turn excitation (SNR_LR={snr_lr:.1f}): torso confident; take 2 steps or turn slightly to confirm L/R limbs."
                    )
                    self._last_summary = self._build_summary(skeleton, prop, pred_slots, mappings, swaps, snr_lr, lr_c, extra)
                    orig_assigned_canon = np.where(self._initial_slots >= 0, seed_slots, -1).astype(np.int32)
                    self._pending_cal = pcal
                    self._pending_prop = prop
                    self._pending_blind_mode = True
                    self._pending_lr_confident = lr_c
                    self._pending_swaps = swaps
                    self._pending_initial_canon_slots = orig_assigned_canon
                    self._pending_predicted_slots = pred_slots
                    self._pending_raw_slot_for_canonical = self._build_orig_slot_for_canonical(orig_assigned_canon, pred_slots)
                    self._last_error = None
                    self._capture_state = SetupState.SOLVED
                    return self.snapshot(skeleton)

                pmask = 0
                for bi in range(self._k_total):
                    s = int(self._initial_slots[bi])
                    if 0 <= s < NUM_IMUS:
                        pmask |= 1 << s
                has_hip = (pmask & (1 << SLOT_HIP)) != 0
                has_waist = (pmask & (1 << SLOT_WAIST)) != 0
                if ((not has_hip) and (not has_waist)) or ((pmask & _REQ_NON_PELVIS_MASK) != _REQ_NON_PELVIS_MASK):
                    return self._fail_stop(
                        skeleton,
                        "First-Time Setup requires Hip/Waist, Chest, and all 4 leg trackers (6T/7T/9T) connected and assigned.",
                    )
                init_canon = (
                    self._initial_slots.copy()
                    if has_hip
                    else np.where(self._initial_slots == SLOT_WAIST, SLOT_HIP, self._initial_slots).astype(np.int32)
                )
                from shark_py.shark.calib_mounting import ContinuousMountingCalibrator

                _u_ctx, use_learned, prior_vmask, prior_r_old, prior_has_mnt = (
                    ContinuousMountingCalibrator.extract_otpe_prior_context(trackerPositionEstimator)
                )
                pcal = PhysicsProportionsCalibrator()
                prop = self._solve_with_slot_mapping(
                    pcal=pcal,
                    skel=skeleton,
                    slot_mapping=init_canon,
                    floor_y=floor_y,
                    u_nom=u_nom,
                    use_l=use_learned,
                    run_swaps=True,
                    blind_mode=False,
                    prior_valid_mask=prior_vmask,
                    prior_r_right_old=prior_r_old,
                    prior_has_mnt=prior_has_mnt,
                )
                swaps = list(prop.swapCandidates)
                snr_lr = float(prop.swapSnrLr)
                lr_c = bool(prop.swapLrConfident)
                verified_list = prop.verifiedRoleSlots
                if (
                    verified_list is not None
                    and len(verified_list) >= self._k_total
                    and all(0 <= int(verified_list[bi]) < NUM_IMUS for bi in range(self._k_total))
                ):
                    pred_slots = np.array([int(verified_list[bi]) for bi in range(self._k_total)], dtype=np.int32)
                else:
                    pred_slots = init_canon.copy()

                self._last_summary = self._build_summary(skeleton, prop, pred_slots, [], swaps, snr_lr, lr_c, None)
                if not prop.ok:
                    self._last_error = prop.message
                    self._capture_state = SetupState.ERROR
                    self._clear_pending()
                    self._release_frames()
                    return self.snapshot(skeleton)

                self._pending_cal = pcal
                self._pending_prop = prop
                self._pending_blind_mode = False
                self._pending_lr_confident = lr_c
                self._pending_swaps = swaps
                self._pending_initial_canon_slots = init_canon
                self._pending_predicted_slots = pred_slots
                self._pending_raw_slot_for_canonical = self._build_orig_slot_for_canonical(init_canon, pred_slots)
                self._last_error = None
                self._capture_state = SetupState.SOLVED
                return self.snapshot(skeleton)
            finally:
                can_re_solve = (self._capture_state == SetupState.SOLVED) and (
                    self._snap_unassigned > 0 or len(self._pending_swaps) > 0
                )
                if not can_re_solve:
                    if self._capture_state == SetupState.CAPTURING:
                        self._last_error = self._last_error or "First-time setup calibration failed unexpectedly."
                        self._capture_state = SetupState.ERROR
                        self._clear_pending()
                    self._release_frames()

    stop_and_solve = stopAndSolve

    def apply(
        self,
        skeleton: HumanSkeleton,
        trackerPositionEstimator: Any,
        applyMounting: bool = True,
        applySwaps: Optional[bool] = None,
        onMountingApplied: Optional[Callable[[], None]] = None,
        onNoMountingApplied: Optional[Callable[[], None]] = None,
    ) -> None:
        with self._lock:
            self._last_applied_polarity = None
            if self._capture_state != SetupState.SOLVED:
                return
            cur_cal = self._pending_cal
            cur_prop = self._pending_prop
            cur_sum = self._last_summary
            if cur_cal is None or cur_prop is None or cur_sum is None or (not cur_prop.ok):
                self.cancel()
                return
            try:
                do_swaps = cur_sum.defaultApplySwaps if applySwaps is None else bool(applySwaps)
                blind_mode = self._pending_blind_mode
                lr_c = self._pending_lr_confident
                pred_slots = self._pending_predicted_slots
                target = pred_slots.copy() if blind_mode else self._pending_initial_canon_slots.copy()
                modified: List[Tracker] = []

                if blind_mode:
                    self._apply_blind_slots(pred_slots, lr_c, do_swaps, target, modified)
                elif do_swaps and self._pending_swaps:
                    self._apply_assigned_swaps(pred_slots, target, modified)

                if modified:
                    self._sync_modified_trackers(skeleton, modified)

                matches_solved = (pred_slots.size == self._k_total) and np.array_equal(target, pred_slots)
                keep_assigned_unswapped = (not blind_mode) and (len(modified) == 0) and (not matches_solved)
                need_re_solve = (not matches_solved) and (not keep_assigned_unswapped)

                if need_re_solve:
                    if self._cap_buf is None or self._cap_buf.t_sec is None or self._cap_buf.count <= 0:
                        self._last_error = "Capture buffers unavailable for re-solve."
                        self._capture_state = SetupState.ERROR
                        return
                    from shark_py.shark.calib_proportions import PhysicsProportionsCalibrator

                    eff_cal = PhysicsProportionsCalibrator()
                    eff_prop = self._solve_with_slot_mapping(
                        pcal=eff_cal,
                        skel=skeleton,
                        slot_mapping=target,
                        floor_y=0.0,
                        u_nom=_build_u_nom(trackerPositionEstimator, False),
                        use_l=False,
                        run_swaps=False,
                        blind_mode=False,
                        release_after=True,
                    )
                    if not eff_prop.ok:
                        self._last_error = eff_prop.message
                        self._last_summary = self._build_summary(
                            skeleton,
                            eff_prop,
                            target,
                            self._build_mappings_after_apply(),
                            [] if do_swaps else self._pending_swaps,
                            cur_sum.snrLr,
                            cur_sum.lrConfident,
                            None,
                        )
                        self._capture_state = SetupState.ERROR
                        return
                else:
                    eff_cal = cur_cal
                    eff_prop = cur_prop

                roles_swapped_to_can = need_re_solve or (not keep_assigned_unswapped)
                raw_warm = eff_prop.solvedStrapWarmStart
                if (not need_re_solve) and keep_assigned_unswapped:
                    from shark_py.shark.calib_mounting import ContinuousMountingCalibrator

                    eff_warm = ContinuousMountingCalibrator.filterStrapWarmStartForUnswapped(
                        raw_warm,
                        self._pending_raw_slot_for_canonical,
                    )
                else:
                    eff_warm = raw_warm

                eff_o24 = getattr(eff_prop, "accelPolarityO24Idx", None)
                eff_q_mask = int(getattr(eff_prop, "accelPolarityQuarantinedMask", 0))
                eff_eval_mask = int(getattr(eff_prop, "accelPolarityEvaluatedMask", 0))
                eff_raw_map = (
                    np.arange(MAX_BODY_SLOTS, dtype=np.int32)
                    if roles_swapped_to_can
                    else np.array(self._pending_raw_slot_for_canonical, dtype=np.int32, copy=True)
                )

                if eff_cal.applyLastProposal(
                    skeleton,
                    applyMounting=applyMounting,
                    rolesSwappedToCanonical=roles_swapped_to_can,
                ):
                    if eff_o24 is not None:
                        handoff_snap: Optional[PolarityBindingSnapshot] = None
                        if self._polarity_snapshot is not None:
                            handoff_snap = make_empty_polarity_snapshot(MAX_BODY_SLOTS)
                            for bi in range(min(len(self._polarity_snapshot.trackers), target.size)):
                                dst_s = int(target[bi])
                                if 0 <= dst_s < MAX_BODY_SLOTS:
                                    handoff_snap.trackers[dst_s] = self._polarity_snapshot.trackers[bi]
                                    handoff_snap.hw_gen[dst_s] = self._polarity_snapshot.hw_gen[bi]
                                    handoff_snap.proto_ver[dst_s] = self._polarity_snapshot.proto_ver[bi]
                                    handoff_snap.prior_o24_ik_math[dst_s] = self._polarity_snapshot.prior_o24_ik_math[bi]
                                    handoff_snap.prior_confirmed_quar[dst_s] = self._polarity_snapshot.prior_confirmed_quar[bi]
                        self._last_applied_polarity = (
                            np.array(eff_o24, dtype=np.int32, copy=True),
                            eff_q_mask,
                            eff_eval_mask,
                            eff_raw_map,
                            bool(roles_swapped_to_can),
                            handoff_snap,
                        )
                    _ocall(trackerPositionEstimator, "set_nominal_priors_from_skeleton", "setNominalPriorsFromSkeleton", skeleton)
                    if applyMounting and eff_prop.mountingAvailable:
                        eff_gam = getattr(eff_prop, "solvedStrapGamma", None)
                        mnt_out = eff_cal.get_last_mounting_outcome_for_merge()
                        if mnt_out is not None:
                            from shark_py.shark.calib_mounting import ContinuousMountingCalibrator

                            orig_for_keep = (
                                self._build_orig_slot_for_canonical(self._pending_initial_canon_slots, target)
                                if need_re_solve
                                else self._pending_raw_slot_for_canonical
                            )
                            mnt_out_eff = replace(
                                mnt_out,
                                rawSlotForCanonical=np.array(orig_for_keep, dtype=np.int32, copy=True),
                            )
                            ContinuousMountingCalibrator.merge_otpe_warm_start_from_outcome(
                                trackerPositionEstimator,
                                skeleton,
                                mnt_out_eff,
                                eff_warm,
                                roles_swapped_to_can,
                                preserve_cold_warm_start=True,
                            )
                        elif (eff_warm is not None and len(eff_warm) > 0) or eff_gam is not None:
                            q_mask = int(getattr(eff_prop, "accelPolarityQuarantinedMask", 0))
                            from shark_py.shark.calib_mounting import ContinuousMountingCalibrator

                            orig_for_keep = (
                                self._build_orig_slot_for_canonical(self._pending_initial_canon_slots, target)
                                if need_re_solve
                                else self._pending_raw_slot_for_canonical
                            )
                            keep_mask = ContinuousMountingCalibrator.buildAllowKeepMask(
                                orig_for_keep,
                                rolesSwappedToCanonical=roles_swapped_to_can,
                                accelPolarityQuarantinedMask=q_mask,
                            )
                            fn_merge = getattr(trackerPositionEstimator, "merge_warm_start_per_edge_guarded", getattr(trackerPositionEstimator, "mergeWarmStartPerEdgeGuarded", None))
                            if fn_merge is not None and eff_gam is not None:
                                fn_merge(
                                    eff_warm,
                                    strap_gamma=eff_gam,
                                    skeleton=skeleton,
                                    allow_keep_mask=keep_mask,
                                )
                            elif eff_warm is not None and len(eff_warm) > 0:
                                _ocall(trackerPositionEstimator, "load_warm_start_per_edge_guarded", "loadWarmStartDoubleArrays", eff_warm)
                                _ocall(trackerPositionEstimator, "capture_current_mount_rot_fix", "captureCurrentMountRotFix", skeleton)
                        if onMountingApplied is not None:
                            onMountingApplied()
                    elif onNoMountingApplied is not None:
                        onNoMountingApplied()

                keep_msg = cur_sum.message if ((not cur_sum.lrConfident) and blind_mode and (not do_swaps)) else None
                self._last_summary = self._build_summary(
                    skeleton,
                    eff_prop,
                    target,
                    self._build_mappings_after_apply(),
                    [] if do_swaps else self._pending_swaps,
                    cur_sum.snrLr,
                    cur_sum.lrConfident,
                    keep_msg,
                    warm_override=eff_warm,
                )
                self._last_error = None
                self._capture_state = SetupState.IDLE
            except Exception as exc:
                self._last_error = str(exc) or f"First-time setup apply failed ({type(exc).__name__})."
                self._capture_state = SetupState.ERROR
                raise
            finally:
                self._clear_pending()
                self._release_frames()

    def _apply_blind_slots(
        self,
        pred_slots: np.ndarray,
        lr_c: bool,
        do_swaps: bool,
        target: np.ndarray,
        modified: List[Tracker],
    ) -> None:
        from shark_py.shark.blind_tracker_auto_id import BlindTrackerAutoId

        k = self._k_total
        fa = np.full(k, -1, dtype=np.int32)
        used = np.zeros(NUM_IMUS, dtype=np.bool_)
        init = [int(x) for x in self._initial_slots]
        eq6 = (k == 6) and (SLOT_HIP not in init)

        def _mark(s: int) -> None:
            if 0 <= s < NUM_IMUS:
                used[s] = True
                if eq6 and s == SLOT_WAIST:
                    used[SLOT_HIP] = True

        def _free(tier: Any, u_arr: np.ndarray) -> int:
            return next((s for s in _TIER_SLOTS.get(getattr(tier, "name", str(tier)), ()) if not u_arr[s]), -1)

        if do_swaps:
            for bi in range(k):
                ir, pr = init[bi], int(pred_slots[bi])
                fa[bi] = (pr if self._is_conf_disagree(ir, pr, lr_c) else ir) if ir >= 0 else pr
            for bi in range(k):
                if init[bi] >= 0 and int(fa[bi]) == init[bi]:
                    _mark(int(fa[bi]))
            for bi in range(k):
                if init[bi] >= 0 and int(fa[bi]) != init[bi]:
                    s = init[bi] if (0 <= int(fa[bi]) < NUM_IMUS and used[int(fa[bi])]) else int(fa[bi])
                    fa[bi] = s
                    if s >= 0:
                        _mark(s)
            for bi in range(k):
                if init[bi] < 0 and int(fa[bi]) >= 0:
                    tier = BlindTrackerAutoId.roleToBoneTier(int(pred_slots[bi]))
                    s = _free(tier, used) if used[int(fa[bi])] else int(fa[bi])
                    fa[bi] = s
                    if 0 <= s < NUM_IMUS:
                        used[s] = True
        else:
            for bi in range(k):
                if init[bi] >= 0:
                    fa[bi] = init[bi]
                    _mark(init[bi])
            for bi in range(k):
                if init[bi] < 0:
                    pr = int(pred_slots[bi])
                    tier = BlindTrackerAutoId.roleToBoneTier(pr)
                    if tier.name in _TORSO_TIERS or lr_c:
                        s = _free(tier, used) if used[pr] else pr
                        fa[bi] = s
                        if 0 <= s < NUM_IMUS:
                            used[s] = True

        has_hip = bool(np.any(fa == SLOT_HIP))
        used_target = np.zeros(NUM_IMUS, dtype=np.bool_)
        for bi in range(k):
            t_slot = int(fa[bi])
            tr = self._captured_trackers[bi]
            if t_slot >= 0 and t_slot != init[bi]:
                _set_tpos(tr, self.trackerPositionForSlot(t_slot))
                modified.append(tr)
            ct = SLOT_HIP if ((not has_hip) and t_slot == SLOT_WAIST) else t_slot
            if ct >= 0:
                target[bi] = ct
                if ct < NUM_IMUS:
                    used_target[ct] = True
            else:
                target[bi] = -1

        for bi in range(k):
            if int(target[bi]) >= 0:
                continue
            pr = int(pred_slots[bi])
            fb = pr if (0 <= pr < NUM_IMUS and (not used_target[pr])) else _free(BlindTrackerAutoId.roleToBoneTier(pr), used_target)
            if fb < 0:
                fb = next((int(s) for s in pred_slots if 0 <= int(s) < NUM_IMUS and (not used_target[int(s)])), pr)
            target[bi] = fb
            if 0 <= fb < NUM_IMUS:
                used_target[fb] = True

    def _apply_assigned_swaps(self, pred_slots: np.ndarray, target: np.ndarray, modified: List[Tracker]) -> None:
        if self._is_valid_slot_permutation(pred_slots, self._pending_initial_canon_slots):
            orig_pos: List[Any] = [None] * NUM_IMUS
            for bi in range(self._k_total):
                ic = int(self._pending_initial_canon_slots[bi])
                if 0 <= ic < NUM_IMUS:
                    orig_pos[ic] = _tpos(self._captured_trackers[bi])
            for bi in range(self._k_total):
                ic = int(self._pending_initial_canon_slots[bi])
                pc = int(pred_slots[bi])
                target[bi] = pc
                if pc != ic:
                    tr = self._captured_trackers[bi]
                    _set_tpos(tr, orig_pos[pc] if orig_pos[pc] is not None else self.trackerPositionForSlot(pc))
                    modified.append(tr)
            return
        swapped = np.zeros(NUM_IMUS, dtype=np.bool_)
        for c in self._pending_swaps:
            ra, rb = int(c.roleA), int(c.roleB)
            if not (0 <= ra < NUM_IMUS and 0 <= rb < NUM_IMUS) or swapped[ra] or swapped[rb]:
                continue
            ma, mb = np.nonzero(target == ra)[0], np.nonzero(target == rb)[0]
            if ma.size == 0 or mb.size == 0 or int(ma[0]) == int(mb[0]):
                continue
            ia, ib = int(ma[0]), int(mb[0])
            ta, tb = self._captured_trackers[ia], self._captured_trackers[ib]
            pa, pb = _tpos(ta), _tpos(tb)
            _set_tpos(ta, pb)
            _set_tpos(tb, pa)
            target[ia], target[ib] = rb, ra
            swapped[ra] = swapped[rb] = True
            modified.extend((ta, tb))

    def _sync_modified_trackers(self, skel: HumanSkeleton, modified: List[Tracker]) -> None:
        srv, pool = _resolve_pool(skel)
        (skel.set_trackers if hasattr(skel, "set_trackers") else skel.setTrackersFromList)(
            pool if pool is not None else self.collectAllTrackersForSync(skel, self._snapshot_pool)
        )
        if srv is not None:
            shpm = getattr(srv, "humanPoseManager", None)
            cmgr = getattr(srv, "configManager", None)
            vrc = getattr(cmgr, "vrConfig", None) if cmgr is not None else None
            for tr in modified:
                if shpm is not None and hasattr(shpm, "trackerUpdated"):
                    shpm.trackerUpdated(tr)
                if vrc is not None and hasattr(vrc, "writeTrackerConfig"):
                    vrc.writeTrackerConfig(tr)
            for obj, fn in ((srv, "refreshTrackersDriftCompensationEnabled"), (cmgr, "saveConfig"), (srv, "updateSkeletonModel")):
                if obj is not None and hasattr(obj, fn):
                    getattr(obj, fn)()

    def snapshot(self, skeleton: HumanSkeleton) -> FirstTimeSetupView:
        with self._lock:
            st = self._capture_state
            nf = self._cap_buf.count if self._cap_buf is not None else 0
            if st in (SetupState.CAPTURING, SetupState.SOLVED):
                tot, ass, unass = self._k_total, self._snap_assigned, self._snap_unassigned
            else:
                tot, ass, unass = self._scan_physical_imus(skeleton)[:3]
            return FirstTimeSetupView(
                st.name,
                tot,
                ass,
                unass,
                self._last_elapsed_sec,
                nf,
                int(self._st_i[2]),
                int(self._st_i[3]),
                bool(self._st_i[4]),
                st == SetupState.CAPTURING and nf >= self.READY_MIN_FRAMES and self._last_elapsed_sec >= self.READY_MIN_SEC,
                self._last_error,
                self._last_summary,
            )

    def _is_equiv_6t(self, ir: int, pr: int) -> bool:
        return self._k_total == 6 and (not bool(np.any(self._initial_slots == SLOT_HIP))) and ir == SLOT_WAIST and pr == SLOT_HIP

    def _build_blind_seed_slots(self) -> np.ndarray:
        if self._k_total == 6:
            target_set = (SLOT_HIP, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)
        elif self._k_total == 7:
            target_set = (SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)
        else:
            target_set = (SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH, SLOT_L_UA, SLOT_R_UA)
        allowed = set(target_set)
        used = np.zeros(NUM_IMUS, dtype=np.bool_)
        seed = np.full(self._k_total, -1, dtype=np.int32)
        eq6 = self._k_total == 6 and (not bool(np.any(self._initial_slots == SLOT_HIP)))
        for bi in range(self._k_total):
            ir = int(self._initial_slots[bi])
            if ir < 0:
                continue
            mapped = SLOT_HIP if (eq6 and ir == SLOT_WAIST) else ir
            if 0 <= mapped < NUM_IMUS and mapped in allowed and (not used[mapped]):
                seed[bi] = mapped
                used[mapped] = True
        nxt = 0
        for bi in range(self._k_total):
            if seed[bi] >= 0:
                continue
            while nxt < len(target_set) and used[target_set[nxt]]:
                nxt += 1
            if nxt < len(target_set):
                s = target_set[nxt]
                seed[bi] = s
                used[s] = True
                nxt += 1
        return seed

    @staticmethod
    def _build_orig_slot_for_canonical(init_canon: np.ndarray, pred_slots: np.ndarray) -> np.ndarray:
        out = np.full(MAX_BODY_SLOTS, -1, dtype=np.int32)
        k = min(init_canon.size, pred_slots.size)
        for bi in range(k):
            can_s = int(pred_slots[bi])
            orig_s = int(init_canon[bi])
            if 0 <= can_s < MAX_BODY_SLOTS and orig_s >= 0:
                out[can_s] = orig_s
        return out

    def _is_valid_slot_permutation(self, pred: np.ndarray, init: np.ndarray) -> bool:
        if pred.size != self._k_total or init.size != self._k_total:
            return False
        i_mask = p_mask = 0
        for bi in range(self._k_total):
            ic, pc = int(init[bi]), int(pred[bi])
            if not (0 <= ic < NUM_IMUS and 0 <= pc < NUM_IMUS):
                return False
            ib, pb = 1 << ic, 1 << pc
            if (i_mask & ib) != 0 or (p_mask & pb) != 0:
                return False
            i_mask |= ib
            p_mask |= pb
        return i_mask == p_mask

    def _is_conf_disagree(self, ir: int, pr: int, lr_c: bool) -> bool:
        if ir == pr or self._is_equiv_6t(ir, pr):
            return False
        from shark_py.shark.blind_tracker_auto_id import BlindTrackerAutoId

        t0 = BlindTrackerAutoId.roleToBoneTier(ir).name
        t1 = BlindTrackerAutoId.roleToBoneTier(pr).name
        if t0 != t1 or ir <= SLOT_CHEST or pr <= SLOT_CHEST:
            return True
        if t0 in ("THIGH", "SHIN", "UPPER_ARM"):
            return lr_c
        return False

    def _build_mixed_swap_candidates(self, pred_slots: np.ndarray, snr_lr: float, lr_c: bool) -> List[Any]:
        if self._snap_assigned == 0:
            return []
        from shark_py.shark.blind_tracker_auto_id import BlindTrackerAutoId, SwapCandidate

        out: List[Any] = []
        seen: set[int] = set()
        for bi in range(self._k_total):
            ir = int(self._initial_slots[bi])
            if ir < 0:
                continue
            pr = int(pred_slots[bi])
            if ir == pr or self._is_equiv_6t(ir, pr) or (not self._is_conf_disagree(ir, pr, lr_c)):
                continue
            ra, rb = (ir, pr) if ir < pr else (pr, ir)
            key = (ra << 8) | rb
            if key not in seen:
                seen.add(key)
                out.append(
                    SwapCandidate(
                        ra,
                        rb,
                        f"{BlindTrackerAutoId.roleLabel(ra)}<->{BlindTrackerAutoId.roleLabel(rb)}",
                        1.0,
                        f"UnifiedSysID role disagreement (snrLr={snr_lr:.1f})",
                    )
                )
        return out

    def _build_unassigned_mappings(self, pred_slots: np.ndarray, lr_c: bool, applied: bool) -> List[UnassignedMappingView]:
        from shark_py.shark.blind_tracker_auto_id import BlindTrackerAutoId

        out: List[UnassignedMappingView] = []
        for bi in range(self._k_total):
            if int(self._initial_slots[bi]) >= 0:
                continue
            tr = self._captured_trackers[bi]
            role = int(pred_slots[bi])
            tier = BlindTrackerAutoId.roleToBoneTier(role)
            out.append(
                UnassignedMappingView(
                    int(tr.id),
                    str(tr.name),
                    BlindTrackerAutoId.roleLabel(role),
                    role,
                    self.trackerPositionForSlot(role).name,
                    tier.name,
                    (tier.name in _TORSO_TIERS) or lr_c,
                    bool(applied and _tpos(tr) not in (None, TrackerPosition.NONE)),
                )
            )
        return out

    def _build_mappings_after_apply(self) -> List[UnassignedMappingView]:
        if (not self._pending_blind_mode) or self._pending_predicted_slots.size < self._k_total:
            return []
        return self._build_unassigned_mappings(self._pending_predicted_slots, self._pending_lr_confident, applied=True)

    def _solve_with_slot_mapping(
        self,
        *,
        pcal: Any,
        skel: HumanSkeleton,
        slot_mapping: np.ndarray,
        floor_y: float,
        u_nom: np.ndarray,
        use_l: bool,
        run_swaps: bool,
        blind_mode: bool = False,
        release_after: bool = False,
        prior_valid_mask: int = 0,
        prior_r_right_old: Optional[np.ndarray] = None,
        prior_has_mnt: Optional[np.ndarray] = None,
    ) -> Any:
        buf = self._cap_buf
        assert buf is not None
        if (not release_after) and buf.count > self.MAX_RETAINED_SOLVE_FRAMES:
            buf.compact_half_in_place()
        n = int(buf.count)
        t_s = buf.t_sec[:n]
        hp = buf.hmd_pos[:n]
        hr = buf.hmd_rot[:n]
        b_conn = buf.conn_per_slot[:n]
        b_fresh = buf.fresh_per_slot[:n]
        b_q = buf.q_raw[:n]
        b_a = buf.a_raw[:n]
        hl = buf.has_hand_l[:n]
        hrl = buf.has_hand_rot_l[:n]
        pl = buf.hand_pos_l[:n]
        rl = buf.hand_rot_l[:n]
        nl = buf.hand_need_reset_l[:n]
        hrf = buf.has_hand_r[:n]
        hrr = buf.has_hand_rot_r[:n]
        pr = buf.hand_pos_r[:n]
        rr = buf.hand_rot_r[:n]
        nr = buf.hand_need_reset_r[:n]

        is_imu = np.array(
            [
                (not bool(getattr(tr, "is_external_6dof", False))) and _is_physical_body_imu_base(tr)
                for tr in self._captured_trackers
            ],
            dtype=np.bool_,
        )
        has_acc = np.array(
            [
                bool(is_imu[bi])
                and bool(getattr(tr, "is_imu", False))
                and bool(getattr(tr, "has_acc", False))
                for bi, tr in enumerate(self._captured_trackers)
            ],
            dtype=np.bool_,
        )
        if release_after:
            self._release_frames()

        prior_o24: Optional[np.ndarray] = None
        prior_quar: Optional[np.ndarray] = None
        if self._polarity_snapshot is not None:
            revalidate_polarity_snapshot_in_place(self._polarity_snapshot, self._captured_trackers)
            prior_o24 = self._polarity_snapshot.prior_o24_ik_math.copy()
            prior_quar = self._polarity_snapshot.prior_confirmed_quar.copy()

        return pcal.solveFromCanonicalArrays(
            nFrames=n,
            tSec=t_s,
            hmdPosArr=hp,
            hmdRotArr=hr,
            connMaskArr=None,
            freshMaskArr=None,
            qRawArr=b_q,
            aRawArr=b_a,
            hasHandLArr=hl,
            hasHandRotLArr=hrl,
            handPosLArr=pl,
            handRotLArr=rl,
            handNeedRstLArr=nl,
            hasHandRArr=hrf,
            hasHandRotRArr=hrr,
            handPosRArr=pr,
            handRotRArr=rr,
            handNeedRstRArr=nr,
            armsCopy=[self._pending_arms_mode] * NUM_IMUS,
            hpm=getattr(skel, "humanPoseManager", skel),
            yFloorM=floor_y,
            uNomPriors=u_nom,
            usingLearnedU=use_l,
            liveHeadTurnCount=int(self._st_i[2]),
            liveSquatBendCount=int(self._st_i[3]),
            runAssignedSwaps=run_swaps,
            kSlots=self._k_total,
            connPerSlot=b_conn,
            freshPerSlot=b_fresh,
            slotMapping=slot_mapping,
            isImuFlags=is_imu,
            hasAccelerationFlags=has_acc,
            blindUnassignedMode=blind_mode,
            priorValidMask=int(prior_valid_mask),
            priorRRightOld=prior_r_right_old,
            priorHasMnt=prior_has_mnt,
            priorPolarityO24Idx=prior_o24,
            priorPolarityQuarantined=prior_quar,
            polarityBindingSnapshot=self._polarity_snapshot,
        )

    _UNSET: Any = object()

    def _build_summary(
        self,
        skel: HumanSkeleton,
        prop: Any,
        canon: np.ndarray,
        unass: List[UnassignedMappingView],
        swaps: List[Any],
        snr_lr: float,
        lr_c: bool,
        extra: Optional[str],
        warm_override: Any = _UNSET,
    ) -> SetupSummaryView:
        hw = bool(np.any(canon == SLOT_WAIST))
        hla = bool(np.any(canon == SLOT_L_UA))
        hra = bool(np.any(canon == SLOT_R_UA))
        tot_edges = (2 if hw else 1) + 4 + int(hla) + int(hra)
        ready_edges = 0
        warm = prop.solvedStrapWarmStart if warm_override is self._UNSET else warm_override
        if prop.ok and warm is not None and len(warm) > 0:
            from shark_py.shark.otpe import OnlineTrackerPositionEstimator

            est = OnlineTrackerPositionEstimator()
            pm = prop.proposedMeters
            hpm = getattr(skel, "humanPoseManager", None)

            def _off(k: SkeletonConfigOffsets) -> float:
                if k in pm:
                    return float(pm[k])
                if hpm is not None and hasattr(hpm, "getOffset"):
                    return float(hpm.getOffset(k))
                return float(skel.offsets[int(k)])

            _ocall(est, "set_active_topology", "setActiveTopology", hw, hla, hra)
            _ocall(
                est,
                "set_nominal_priors",
                "setNominalPriors",
                _off(SkeletonConfigOffsets.UPPER_CHEST),
                _off(SkeletonConfigOffsets.CHEST),
                _off(SkeletonConfigOffsets.WAIST),
                _off(SkeletonConfigOffsets.HIP),
                _off(SkeletonConfigOffsets.UPPER_LEG),
                _off(SkeletonConfigOffsets.LOWER_LEG),
                _off(SkeletonConfigOffsets.UPPER_ARM),
                _off(SkeletonConfigOffsets.HIPS_WIDTH),
                _off(SkeletonConfigOffsets.SHOULDERS_WIDTH),
                True,
            )
            ready_edges = int(_ocall(est, "load_warm_start_per_edge_guarded", "loadWarmStartDoubleArrays", warm))

        msg = prop.message if (extra is None or not extra.strip()) else f"{prop.message}; {extra}"
        return SetupSummaryView(
            bool(prop.ok),
            str(msg),
            float(prop.eyeHeightCm),
            float(prop.estimatedFullHeightCm),
            float(prop.footSlideOldCm),
            float(prop.footSlideNewCm),
            int(prop.mountingAppliedCount),
            int(prop.mountingTotalCount),
            str(prop.mountingSummary),
            ready_edges,
            tot_edges,
            bool(prop.armsSolved),
            str(prop.armSummary),
            bool(prop.floorMismatchDetected),
            float(prop.estimatedFloorOffsetCm),
            len(unass),
            unass,
            len(swaps) > 0,
            float(snr_lr),
            bool(lr_c),
            defaultApplySwapsForCandidates(
                swaps,
                float(snr_lr),
                hasUnassigned=(len(unass) > 0),
            ),
            swaps,
            list(prop.diffs),
        )

    def _fail_stop(self, skeleton: HumanSkeleton, msg: str) -> FirstTimeSetupView:
        self._last_error = msg
        self._last_summary = SetupSummaryView(
            False, msg, 0.0, 0.0, 0.0, 0.0, 0, 0, "", 0, 0, False, "", False, 0.0, self._snap_unassigned, [], False, 0.0, False, False, [], []
        )
        self._capture_state = SetupState.ERROR
        self._clear_pending()
        self._release_frames()
        return self.snapshot(skeleton)


__all__ = [
    "FirstTimeSetupCalibrator",
    "FirstTimeSetupView",
    "SetupResult",
    "SetupSnapshot",
    "SetupState",
    "SetupSummaryView",
    "State",
    "UnassignedMappingView",
]
