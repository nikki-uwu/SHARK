"""Unified First-Time Setup calibrator (FirstTimeSetupCalibrator.kt @ 0b6adc1a4)."""
from __future__ import annotations
import math, threading, time
from dataclasses import make_dataclass
from enum import Enum
from typing import Any, Callable, Optional, Sequence
import numpy as np
from numba import njit
from shark_py.shark.ik_capture_buffer import IkCaptureBuffer, IkSkeletonCaptureHelper
from shark_py.shark.ik_math import RAD_TO_DEG, is_finite_quat, is_finite_xyz
from shark_py.slimevr.human_skeleton import HumanSkeleton, SkeletonConfigOffsets
from shark_py.slimevr.math_quat import qto_mat3_s
from shark_py.slimevr.tracker import ArmsResetModes, NUM_IMUS, SLOT_CHEST, SLOT_HIP, SLOT_L_SH, SLOT_L_TH, SLOT_L_UA, SLOT_R_SH, SLOT_R_TH, SLOT_R_UA, SLOT_WAIST, Tracker, TrackerDataType, TrackerPosition

_SLOT_TO_TPOS = (TrackerPosition.HIP, TrackerPosition.WAIST, TrackerPosition.CHEST, TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG, TrackerPosition.LEFT_LOWER_LEG, TrackerPosition.RIGHT_LOWER_LEG, TrackerPosition.LEFT_UPPER_ARM, TrackerPosition.RIGHT_UPPER_ARM)
_TPOS_TO_SLOT, _SKEL_POS_20 = {p: i for i, p in enumerate(_SLOT_TO_TPOS)}, (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 13, 14, 17, 18, 19, 20)
_TIER_SLOTS, _REQ_NON_PELVIS_MASK, _TORSO_TIERS = {"HIP": (0,), "WAIST": (1,), "CHEST": (2,), "THIGH": (3, 4), "SHIN": (5, 6), "UPPER_ARM": (7, 8)}, 124, ("HIP", "WAIST", "CHEST")
SetupState = Enum("SetupState", {"IDLE": "IDLE", "CAPTURING": "CAPTURING", "SOLVED": "SOLVED", "ERROR": "ERROR"})
UnassignedMappingView = make_dataclass("UnassignedMappingView", [("trackerId", int), ("trackerName", str), ("predictedRole", str), ("predictedRoleIndex", int), ("bodyPart", str), ("boneTier", str), ("confident", bool), ("assigned", bool)], frozen=True, slots=True)
SetupSummaryView = make_dataclass("SetupSummaryView", [("ok", bool), ("message", str), ("eyeHeightCm", float), ("estimatedFullHeightCm", float), ("footSlideOldCm", float), ("footSlideNewCm", float), ("mountingAppliedCount", int), ("mountingTotalCount", int), ("mountingSummary", str), ("strapWarmStartReadyCount", int), ("strapWarmStartTotalCount", int), ("armsSolved", bool), ("armSummary", str), ("floorMismatchDetected", bool), ("estimatedFloorOffsetCm", float), ("unassignedDetectedCount", int), ("unassignedMappings", list), ("swapDetected", bool), ("snrLr", float), ("lrConfident", bool), ("defaultApplySwaps", bool), ("swapCandidates", list), ("diffs", list)], frozen=True, slots=True)
FirstTimeSetupView = make_dataclass("FirstTimeSetupView", [("state", str), ("connectedImuCount", int), ("assignedImuCount", int), ("unassignedImuCount", int), ("elapsedSec", float), ("frameCount", int), ("headTurnFrames", int), ("squatBendFrames", int), ("standLocked", bool), ("readyToSolve", bool), ("errorMessage", Optional[str]), ("summary", Optional[SetupSummaryView]), ("savedRecordingPath", Optional[str], None), ("savedRecordingName", Optional[str], None), ("savedRecordingBytes", int, 0), ("autoStoppedAtLimit", bool, False)], frozen=True, slots=True)
State, SetupResult, SetupSnapshot = SetupState, SetupSummaryView, FirstTimeSetupView

@njit(nogil=True, cache=True)
def _ang_spd(ra, oa, rb, ob, dt):
    tr = 0.0
    for j in range(9): tr += ra[oa + j] * rb[ob + j]
    c = (tr - 1.0) * 0.5; return math.acos(-1.0 if c < -1.0 else (1.0 if c > 1.0 else c)) * RAD_TO_DEG / (dt if dt > 1e-3 else 1e-3)
@njit(nogil=True, cache=True)
def _live_progress_step_njit(t_s, ph, qh, q_row, k_total, cur_hm, prev_hm, prev_hp, cur_rm, prev_rm, ref_rm, st_f, st_i):
    qto_mat3_s(qh[0], qh[1], qh[2], qh[3], cur_hm, 0); nm = k_total * 9
    for bi in range(k_total): qto_mat3_s(q_row[bi, 0], q_row[bi, 1], q_row[bi, 2], q_row[bi, 3], cur_rm, bi * 9)
    if st_i[0] == 0:
        if nm > 0: prev_rm[:nm] = cur_rm[:nm]
        prev_hm[:9], prev_hp[:3], st_f[0], st_i[0] = cur_hm[:9], ph[:3], t_s, 1; return
    dt, max_w = max(t_s - st_f[0], 1e-3), 0.0
    wh, hmd_spd = _ang_spd(prev_hm, 0, cur_hm, 0, dt), math.sqrt((ph[0] - prev_hp[0]) ** 2 + (ph[1] - prev_hp[1]) ** 2 + (ph[2] - prev_hp[2]) ** 2) / dt
    for bi in range(k_total): max_w = max(max_w, _ang_spd(prev_rm, bi * 9, cur_rm, bi * 9, dt))
    if st_i[4] == 0:
        st_f[2] = (st_f[2] + dt) if (t_s >= 1.0 and wh < 6.0 and hmd_spd < 0.12 and max_w < 5.0) else 0.0
        if st_f[2] >= 0.8: st_i[4] = 1
    if st_i[1] == 0 and max(wh, max_w) < 15.0:
        if nm > 0: ref_rm[:nm] = cur_rm[:nm]
        st_f[1], st_i[1] = ph[1], 1
    if wh > 25.0 and max_w < 15.0: st_i[2] += 1
    if st_i[1] != 0:
        mc = 1.0
        for bi in range(k_total): o = bi * 9; c = cur_rm[o + 3] * ref_rm[o + 3] + cur_rm[o + 4] * ref_rm[o + 4] + cur_rm[o + 5] * ref_rm[o + 5]; mc = min(mc, -1.0 if c < -1.0 else (1.0 if c > 1.0 else c))
        if mc < 0.94 or (st_f[1] - ph[1]) >= 0.15: st_i[3] += 1
    if nm > 0: prev_rm[:nm] = cur_rm[:nm]
    prev_hm[:9], prev_hp[:3], st_f[0] = cur_hm[:9], ph[:3], t_s
def _tpos(tr): return getattr(tr, "position", getattr(tr, "trackerPosition", None))
def _set_tpos(tr, pos): tr.set_position_role(TrackerPosition.NONE if pos is None else pos) if hasattr(tr, "set_position_role") else setattr(tr, "trackerPosition", pos)
def _resolve_pool(skel):
    srv = getattr(getattr(skel, "humanPoseManager", None), "server", None); sa = getattr(srv, "allTrackers", None) if srv is not None else None; fb = getattr(getattr(skel, "highRateRecorder", None), "fallbackTrackersOverride", None)
    return srv, (sa if sa is not None else (fb if fb is not None else getattr(skel, "fallback_trackers_override", getattr(skel, "all_trackers", None))))
def _ocall(obj, sn: str, cm: str, *a): return (getattr(obj, sn, None) or getattr(obj, cm))(*a)
def _build_u_nom(est, use_l: bool) -> np.ndarray:
    out, ws = np.zeros((int(getattr(type(est), "NUM_EDGES", 8)), 6)), bool(getattr(est, "warm_started", getattr(est, "warmStarted", False)))
    for e in range(out.shape[0]): _ocall(est, "copy_edge_u", "copyEdgeU", e, out[e]) if (use_l and 2 <= e <= 5 and (_ocall(est, "is_edge_green", "isEdgeGreen", e) or ws)) else _ocall(est, "copy_edge_prior", "copyEdgePrior", e, out[e])
    return out
def _pack_canonical(buf: IkCaptureBuffer, n: int, k_total: int, smap: np.ndarray):
    cm, fm, qc, ac = np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros((n, NUM_IMUS, 4)), np.zeros((n, NUM_IMUS, 3)); qc[:, :, 0] = 1.0
    if n > 0 and k_total > 0:
        c2, f2, q3, a3, z = buf.conn_per_slot[:n], buf.fresh_per_slot[:n], buf.q_raw[:n], buf.a_raw[:n], np.int32(0)
        for bi in range(k_total):
            s = int(smap[bi])
            if 0 <= s < NUM_IMUS and np.any(c2[:, bi]): col, bit = c2[:, bi], np.int32(1 << s); cm |= np.where(col, bit, z); fm |= np.where(col & f2[:, bi], bit, z); qc[col, s], ac[col, s] = q3[col, bi], a3[col, bi]
    return cm, fm, qc, ac

class FirstTimeSetupCalibrator:
    """Unified First-Time Setup calibrator (FirstTimeSetupCalibrator.kt @ 0b6adc1a4)."""
    SetupState = State = SetupState
    INITIAL_CAP, MAX_FRAMES, MIN_SAMPLE_INTERVAL_NS, HEARTBEAT_INTERVAL_NS = 2048, 24_000, 5_000_000, 40_000_000
    READY_MIN_FRAMES, READY_MIN_SEC, SNR_LR_CONFIDENT, STALE_IMU_NS, MAX_LIVE_SCAN, MAX_RETAINED_SOLVE_FRAMES, SKELETON_TRACKER_SLOTS = 150, 5.0, 15.0, 100_000_000, 64, 16_000, 20
    captureState, isCapturing, isIdle = property(lambda s: s._capture_state), property(lambda s: s._capture_state == SetupState.CAPTURING), property(lambda s: s._capture_state == SetupState.IDLE)
    @staticmethod
    def isPhysicalBodyImu(tr: Optional[Tracker]) -> bool:
        if tr is None or not (bool(getattr(tr, "send_data", False)) or bool(getattr(getattr(tr, "status", None), "sendData", False))): return False
        flag = getattr(tr, "isPhysicalImuWithAccelFlag", None)
        return bool(flag) if flag is not None else ((not tr.is_internal) and (not tr.is_hmd) and (not tr.is_computed) and (not tr.has_pos) and tr.has_rot and tr.has_acc and tr.data_type == TrackerDataType.ROTATION and (tr.is_imu or getattr(tr, "device", None) is None))
    slotForTrackerPosition = staticmethod(lambda pos, hasChestTracker: (SLOT_CHEST if not hasChestTracker else -1) if pos == TrackerPosition.UPPER_CHEST else (_TPOS_TO_SLOT.get(pos, -1) if pos is not None else -1))
    @staticmethod
    def trackerPositionForSlot(slot: int) -> TrackerPosition:
        if 0 <= int(slot) < NUM_IMUS: return _SLOT_TO_TPOS[int(slot)]
        raise ValueError(f"Invalid body IMU slot: {int(slot)}")
    @classmethod
    def collectAllTrackersForSync(cls, skeleton: HumanSkeleton, extraTrackers: Sequence[Tracker]) -> list[Tracker]:
        pt, out, seen = getattr(skeleton, "pos_trackers", None), [], set()
        for tr in (*([pt[p] for p in _SKEL_POS_20] if pt is not None else ()), *extraTrackers):
            if tr is not None and id(tr) not in seen: seen.add(id(tr)); out.append(tr)
        return out
    def __init__(self) -> None:
        self._lock, self._capture_state, self._last_elapsed_sec = threading.RLock(), SetupState.IDLE, 0.0
        self._k_total = self._snap_assigned = self._snap_unassigned = self._snap_extra = self._start_ns = 0
        self._captured_trackers: list[Tracker] = []; self._snapshot_pool: list[Tracker] = []; self._pending_swaps: list[Any] = []
        self._initial_slots = self._pending_canon_slots = np.empty(0, np.int32); self._cap_buf: Optional[IkCaptureBuffer] = None
        self._capture_helper = IkSkeletonCaptureHelper(initial_max_trackers=NUM_IMUS); self._live_cur_rm = self._live_prev_rm = self._live_ref_rm = np.empty(0)
        self._live_cur_hm, self._live_prev_hm, self._live_prev_hp, self._st_f, self._st_i = np.zeros(9), np.zeros(9), np.zeros(3), np.zeros(3), np.zeros(5, np.int64)
        self._pending_cal = self._pending_prop = self._pending_auto_id = self._last_summary = self._last_error = None; self._pending_arms_mode = ArmsResetModes.BACK
    def _release_frames(self) -> None:
        if self._cap_buf is not None: self._cap_buf.release()
        self._cap_buf = None; self._capture_helper.reset_timing(); self._live_cur_rm = self._live_prev_rm = self._live_ref_rm = np.empty(0)
    def _clear_pending(self) -> None: self._pending_cal = self._pending_prop = self._pending_auto_id = None; self._pending_swaps, self._pending_canon_slots, self._snapshot_pool = [], np.empty(0, np.int32), []
    def _scan_physical_imus(self, skel: HumanSkeleton, out_tr=None, out_sl=None, out_pool=None) -> tuple[int, int, int, int]:
        _, pool = _resolve_pool(skel); pt = getattr(skel, "pos_trackers", None)
        items = list(pool) if pool is not None else ([pt[p] for p in _SKEL_POS_20 if pt[p] is not None] if pt is not None else [])
        if out_pool is not None: out_pool.extend(items)
        ch = pt[4] if pt is not None else getattr(skel, "chestTracker", None)
        has_ch = (ch is not None and (bool(getattr(ch, "send_data", False)) or bool(getattr(getattr(ch, "status", None), "sendData", False)))) or any(self.isPhysicalBodyImu(t) and _tpos(t) == TrackerPosition.CHEST for t in items)
        seen, um, tot, ass, unass, ext = set(), 0, 0, 0, 0, 0
        for tr in items:
            if not self.isPhysicalBodyImu(tr) or id(tr) in seen: continue
            if len(seen) < self.MAX_LIVE_SCAN: seen.add(id(tr))
            pos = _tpos(tr); un = pos is None or pos == TrackerPosition.NONE; s = -1 if un else self.slotForTrackerPosition(pos, has_ch)
            if un: tot += 1; unass += 1
            elif s < 0 or (um & (1 << s)): ext += int(s < 0); continue
            else: um |= 1 << s; tot += 1; ass += 1
            if out_tr is not None: out_tr.append(tr); out_sl.append(s)
        return tot, ass, unass, ext
    def start(self, skeleton: HumanSkeleton) -> None:
        with self._lock:
            self._release_frames(); self._clear_pending(); self._last_summary = self._last_error = None; trs, sls, pool = [], [], []
            _, self._snap_assigned, self._snap_unassigned, self._snap_extra = self._scan_physical_imus(skeleton, trs, sls, pool)
            self._k_total, self._captured_trackers, self._initial_slots, self._snapshot_pool = len(trs), trs, np.asarray(sls, np.int32), pool
            pt = getattr(skeleton, "pos_trackers", None); arm_m = next((getattr(tr, "arms_reset_mode", None) for tr in ((pt[15], pt[16]) if pt is not None else ()) if tr is not None), None)
            self._pending_arms_mode, ka = (ArmsResetModes.BACK if arm_m is None else arm_m), max(1, self._k_total)
            self._capture_helper, self._live_cur_rm, self._live_prev_rm, self._live_ref_rm = IkSkeletonCaptureHelper(initial_max_trackers=ka), np.zeros(ka * 9), np.zeros(ka * 9), np.zeros(ka * 9)
            self._cap_buf = IkCaptureBuffer(self._k_total, False, True, True, self.INITIAL_CAP, self.MAX_FRAMES); self._cap_buf.ensure_allocated()
            self._start_ns, self._last_elapsed_sec, self._capture_state = 0, 0.0, SetupState.CAPTURING; self._st_f.fill(0.0); self._st_i.fill(0)
    def cancel(self) -> None:
        with self._lock:
            self._release_frames(); self._clear_pending(); self._k_total = self._snap_assigned = self._snap_unassigned = self._snap_extra = 0
            self._captured_trackers, self._initial_slots, self._last_elapsed_sec, self._last_summary, self._last_error, self._capture_state = [], np.empty(0, np.int32), 0.0, None, None, SetupState.IDLE; self._st_f.fill(0.0); self._st_i.fill(0)
    def shutdown(self) -> None:
        with self._lock: self.cancel()
    def captureTickFromSkeleton(self, skeleton: HumanSkeleton, nowNs: Optional[int] = None) -> None:
        with self._lock:
            if self._capture_state != SetupState.CAPTURING or self._cap_buf is None: return
            head = getattr(skeleton, "head_tracker", getattr(skeleton, "headTracker", None))
            if head is None or not getattr(head, "send_data", False) or not getattr(head, "has_pos", False) or not getattr(head, "has_rot", False): return
            qh, ph = (head.get_adjusted_rot() if hasattr(head, "get_adjusted_rot") else head.rot), head.pos
            if not is_finite_xyz(float(ph[0]), float(ph[1]), float(ph[2])) or not is_finite_quat(float(qh[0]), float(qh[1]), float(qh[2]), float(qh[3]), 1e-24): return
            now_ns = time.perf_counter_ns() if nowNs is None else int(nowNs); t_s = 0.0 if self._start_ns == 0 else (now_ns - self._start_ns) * 1e-9
            if not self._capture_helper.capture_tick_from_skeleton(skeleton, now_ns, self._cap_buf, t_sec=t_s, trackers=self._captured_trackers, require_finite=True, absent_need_reset=True, compact_on_full=True): return
            if self._start_ns == 0: self._start_ns = now_ns
            self._last_elapsed_sec, idx = t_s, self._cap_buf.count - 1
            _live_progress_step_njit(t_s, self._cap_buf.hmd_pos[idx], self._cap_buf.hmd_rot[idx], self._cap_buf.q_raw[idx], self._k_total, self._live_cur_hm, self._live_prev_hm, self._live_prev_hp, self._live_cur_rm, self._live_prev_rm, self._live_ref_rm, self._st_f, self._st_i)
    def stopAndSolve(self, skeleton: HumanSkeleton, trackerPositionEstimator: Any) -> FirstTimeSetupView:
        with self._lock:
            if self._capture_state != SetupState.CAPTURING: return self.snapshot(skeleton)
            buf, n = self._cap_buf, (self._cap_buf.count if self._cap_buf is not None else 0)
            if buf is None or n < 60 or self._last_elapsed_sec < 2.3 or buf.t_sec is None: return self._fail_stop(skeleton, f"Not enough frames captured ({n}). Record at least 5 seconds of standing, head turns, and squats/bends.")
            try:
                from shark_py.shark.calib_proportions import PhysicsProportionsCalibrator
                u_nom = _build_u_nom(trackerPositionEstimator, use_l=(self._snap_unassigned == 0))
                if self._snap_unassigned > 0:
                    k = self._k_total
                    if k not in (6, 7, 9):
                        pref = f"Found {k} unassigned IMUs." if self._snap_unassigned == k else f"Found {k} IMUs ({self._snap_unassigned} unassigned)."
                        return self._fail_stop(skeleton, f"{pref} Assign Foot / extra trackers first (or turn them off during Blind Auto-ID); Blind Auto-ID identifies 6, 7, or 9 core body IMUs." if (k == 8 or k > 9) else f"Blind Auto-ID requires 6, 7, or 9 connected physical body IMUs (found {k}).")
                    from shark_py.shark.blind_tracker_auto_id import BlindTrackerAutoId, SwapCandidate
                    fr2, a3 = buf.fresh_per_slot[:n, :k], np.abs(buf.a_raw[:n, :k]); acc_fr = fr2 & (np.where(fr2[:, :, None] & np.isfinite(a3), a3, 0.0).max(axis=(0, 2))[None, :] >= 0.05)
                    auto_id = BlindTrackerAutoId.solveFromCapture(n=n, k=k, tSec=buf.t_sec[:n], ph=buf.hmd_pos[:n], hmdRot=buf.hmd_rot[:n], qBlind=buf.q_raw[:n, :k], aBlind=buf.a_raw[:n, :k], freshBlind=acc_fr, hasHandL=buf.has_hand_l[:n], handPosL=buf.hand_pos_l[:n], hasHandR=buf.has_hand_r[:n], handPosR=buf.hand_pos_r[:n], yFloorM=0.0, assignedRoles=None)
                    if not auto_id.ok: return self._fail_stop(skeleton, auto_id.promptMessage or "Unable to identify tracker roles from capture.")
                    canon = np.asarray(auto_id.predictedRoles[:k], np.int32).copy(); swaps = self._build_mixed_swaps(auto_id, canon, BlindTrackerAutoId, SwapCandidate); pcal = PhysicsProportionsCalibrator(); prop = self._solve_mapped(pcal, skeleton, canon, 0.0, u_nom, False, False); lr_c = bool(auto_id.lrConfident)
                    self._last_summary = self._build_summary(skeleton, prop, canon, self._build_unassigned_mappings(auto_id, False, BlindTrackerAutoId), swaps, float(auto_id.snrLr), lr_c, None if lr_c else f"Low turn excitation (SNR_LR={auto_id.snrLr:.1f}): torso confident; take 2 steps or turn slightly to confirm L/R limbs.")
                    return self._finish_solve(skeleton, pcal, prop, auto_id, swaps, canon)
                pmask = sum((1 << s) for s in {int(x) for x in self._initial_slots if 0 <= int(x) < NUM_IMUS}); has_hip = (pmask & (1 << SLOT_HIP)) != 0
                if (not has_hip and (pmask & (1 << SLOT_WAIST)) == 0) or ((pmask & _REQ_NON_PELVIS_MASK) != _REQ_NON_PELVIS_MASK): return self._fail_stop(skeleton, "First-Time Setup requires Hip/Waist, Chest, and all 4 leg trackers (6T/7T/9T) connected and assigned.")
                canon = self._initial_slots.copy() if has_hip else np.where(self._initial_slots == SLOT_WAIST, SLOT_HIP, self._initial_slots).astype(np.int32)
                ws = bool(getattr(trackerPositionEstimator, "warm_started", getattr(trackerPositionEstimator, "warmStarted", False)))
                pcal = PhysicsProportionsCalibrator(); prop = self._solve_mapped(pcal, skeleton, canon, 0.0, u_nom, sum(1 for i in range(4) if (_ocall(trackerPositionEstimator, "is_edge_green", "isEdgeGreen", 2 + i) or ws)) == 4, True); swaps = list(prop.swapCandidates)
                self._last_summary = self._build_summary(skeleton, prop, canon, [], swaps, float(prop.swapSnrLr), bool(prop.swapLrConfident), None); return self._finish_solve(skeleton, pcal, prop, None, swaps, canon)
            finally:
                if not ((self._capture_state == SetupState.SOLVED) and (self._snap_unassigned > 0 or len(self._pending_swaps) > 0)):
                    if self._capture_state == SetupState.CAPTURING: self._last_error, self._capture_state = (self._last_error or "First-time setup calibration failed unexpectedly."), SetupState.ERROR; self._clear_pending()
                    self._release_frames()
    def _finish_solve(self, skel, pcal, prop, auto_id, swaps, canon) -> FirstTimeSetupView:
        if not prop.ok: self._last_error, self._capture_state = prop.message, SetupState.ERROR; self._clear_pending(); self._release_frames(); return self.snapshot(skel)
        self._pending_cal, self._pending_prop, self._pending_auto_id, self._pending_swaps, self._pending_canon_slots, self._last_error, self._capture_state = pcal, prop, auto_id, swaps, canon, None, SetupState.SOLVED; return self.snapshot(skel)
    def apply(self, skeleton: HumanSkeleton, trackerPositionEstimator: Any, applyMounting: bool = True, applySwaps: Optional[bool] = None, onMountingApplied: Optional[Callable[[], None]] = None, onNoMountingApplied: Optional[Callable[[], None]] = None) -> None:
        with self._lock:
            if self._capture_state != SetupState.SOLVED: return
            cur_cal, cur_prop, cur_sum = self._pending_cal, self._pending_prop, self._last_summary
            if cur_cal is None or cur_prop is None or cur_sum is None or not cur_prop.ok: self.cancel(); return
            try:
                do_swaps, auto_id, target, modified, auto_cls = (cur_sum.defaultApplySwaps if applySwaps is None else bool(applySwaps)), self._pending_auto_id, self._pending_canon_slots.copy(), [], None
                if auto_id is not None:
                    from shark_py.shark.blind_tracker_auto_id import BlindTrackerAutoId as auto_cls
                    self._apply_auto_id_slots(auto_id, auto_cls, do_swaps, target, modified)
                elif do_swaps and self._pending_swaps: self._apply_assigned_swaps(target, modified)
                if modified: self._sync_modified_trackers(skeleton, modified)
                eff_cal, eff_prop = cur_cal, cur_prop
                if modified and not np.array_equal(target, self._pending_canon_slots):
                    if self._cap_buf is None or self._cap_buf.t_sec is None or self._cap_buf.count <= 0: self._last_error, self._capture_state = "Capture buffers unavailable for re-solve.", SetupState.ERROR; return
                    from shark_py.shark.calib_proportions import PhysicsProportionsCalibrator
                    eff_cal = PhysicsProportionsCalibrator(); eff_prop = self._solve_mapped(eff_cal, skeleton, target, 0.0, _build_u_nom(trackerPositionEstimator, False), False, False, release_after=True)
                    if not eff_prop.ok: self._last_error, self._capture_state = eff_prop.message, SetupState.ERROR; self._last_summary = self._build_summary(skeleton, eff_prop, target, self._build_unassigned_mappings(auto_id, True, auto_cls) if auto_id else [], [] if do_swaps else self._pending_swaps, cur_sum.snrLr, cur_sum.lrConfident, None); return
                warm = eff_prop.solvedStrapWarmStart
                if eff_cal.applyLastProposal(skeleton, applyMounting=applyMounting):
                    _ocall(trackerPositionEstimator, "set_nominal_priors_from_skeleton", "setNominalPriorsFromSkeleton", skeleton)
                    if applyMounting and eff_prop.mountingAvailable:
                        if warm is not None and len(warm) > 0: _ocall(trackerPositionEstimator, "load_warm_start_per_edge_guarded", "loadWarmStartDoubleArrays", warm); _ocall(trackerPositionEstimator, "capture_current_mount_rot_fix", "captureCurrentMountRotFix", skeleton)
                        if onMountingApplied is not None: onMountingApplied()
                    elif onNoMountingApplied is not None: onNoMountingApplied()
                keep = cur_sum.message if (not cur_sum.lrConfident and auto_id is not None and not do_swaps) else None
                self._last_summary = self._build_summary(skeleton, eff_prop, target, self._build_unassigned_mappings(auto_id, True, auto_cls) if auto_id else [], [] if do_swaps else self._pending_swaps, cur_sum.snrLr, cur_sum.lrConfident, keep); self._last_error, self._capture_state = None, SetupState.IDLE
            except Exception as exc: self._last_error, self._capture_state = (str(exc) or f"First-time setup apply failed ({type(exc).__name__})."), SetupState.ERROR; raise
            finally: self._clear_pending(); self._release_frames()
    def _apply_auto_id_slots(self, auto_id, auto_cls, do_swaps: bool, target: np.ndarray, modified: list[Tracker]) -> None:
        k, fa, used, init = self._k_total, np.full(self._k_total, -1, np.int32), np.zeros(NUM_IMUS, bool), [int(x) for x in self._initial_slots]
        eq6 = (k == 6) and (SLOT_HIP not in init)
        def _mark(s): used[s] = True; used[SLOT_HIP] = True if (eq6 and s == SLOT_WAIST) else used[SLOT_HIP]
        def _free(tier): return next((s for s in _TIER_SLOTS.get(getattr(tier, "name", str(tier)), ()) if not used[s]), -1)
        if do_swaps:
            for bi in range(k): ir, pr = init[bi], int(auto_id.predictedRoles[bi]); fa[bi] = (pr if self._is_conf_disagree(ir, pr, auto_id, auto_cls) else ir) if ir >= 0 else pr
            for bi in range(k):
                if init[bi] >= 0 and int(fa[bi]) == init[bi]: _mark(int(fa[bi]))
            for bi in range(k):
                if init[bi] >= 0 and int(fa[bi]) != init[bi]: s = init[bi] if (int(fa[bi]) >= 0 and used[int(fa[bi])]) else int(fa[bi]); fa[bi] = s; (_mark(s) if s >= 0 else None)
            for bi in range(k):
                if init[bi] < 0 and int(fa[bi]) >= 0: s = _free(auto_id.boneTiers[bi]) if used[int(fa[bi])] else int(fa[bi]); fa[bi] = s; (used.__setitem__(s, True) if s >= 0 else None)
        else:
            for bi in range(k):
                if init[bi] >= 0: fa[bi] = init[bi]; _mark(init[bi])
            for bi in range(k):
                if init[bi] < 0 and (auto_id.boneTiers[bi].name in _TORSO_TIERS or bool(auto_id.lrConfident)): s = int(auto_id.predictedRoles[bi]); s = _free(auto_id.boneTiers[bi]) if used[s] else s; fa[bi] = s; (used.__setitem__(s, True) if s >= 0 else None)
        has_hip = bool(np.any(fa == SLOT_HIP))
        for bi in range(k):
            t, tr = int(fa[bi]), self._captured_trackers[bi]; ct = SLOT_HIP if (not has_hip and t == SLOT_WAIST) else t; target[bi] = ct if ct >= 0 else int(self._pending_canon_slots[bi])
            if t >= 0 and t != init[bi]: _set_tpos(tr, self.trackerPositionForSlot(t)); modified.append(tr)
    def _apply_assigned_swaps(self, target: np.ndarray, modified: list[Tracker]) -> None:
        swapped, leg_half = np.zeros(NUM_IMUS, bool), False
        for c in self._pending_swaps:
            ra, rb = int(c.roleA), int(c.roleB); is_leg = (ra == SLOT_L_TH and rb == SLOT_R_TH) or (ra == SLOT_L_SH and rb == SLOT_R_SH)
            if not (0 <= ra < NUM_IMUS and 0 <= rb < NUM_IMUS) or swapped[ra] or swapped[rb] or (is_leg and leg_half and not c.reason.startswith("Paired full-leg")): continue
            ma, mb = np.nonzero(target == ra)[0], np.nonzero(target == rb)[0]
            if ma.size == 0 or mb.size == 0 or int(ma[0]) == int(mb[0]): continue
            ia, ib = int(ma[0]), int(mb[0]); ta, tb = self._captured_trackers[ia], self._captured_trackers[ib]; pa, pb = _tpos(ta), _tpos(tb)
            _set_tpos(ta, pb); _set_tpos(tb, pa); target[ia], target[ib], swapped[ra], swapped[rb], leg_half = rb, ra, True, True, (leg_half or is_leg); modified.extend((ta, tb))
    def _sync_modified_trackers(self, skel: HumanSkeleton, modified: list[Tracker]) -> None:
        srv, pool = _resolve_pool(skel); (skel.set_trackers if hasattr(skel, "set_trackers") else skel.setTrackersFromList)(pool if pool is not None else self.collectAllTrackersForSync(skel, self._snapshot_pool))
        if srv is not None:
            shpm, cmgr = getattr(srv, "humanPoseManager", None), getattr(srv, "configManager", None); vrc = getattr(cmgr, "vrConfig", None) if cmgr is not None else None
            for tr in modified:
                if shpm is not None and hasattr(shpm, "trackerUpdated"): shpm.trackerUpdated(tr)
                if vrc is not None and hasattr(vrc, "writeTrackerConfig"): vrc.writeTrackerConfig(tr)
            for obj, fn in ((srv, "refreshTrackersDriftCompensationEnabled"), (cmgr, "saveConfig"), (srv, "updateSkeletonModel")):
                if obj is not None and hasattr(obj, fn): getattr(obj, fn)()
    def snapshot(self, skeleton: HumanSkeleton) -> FirstTimeSetupView:
        with self._lock:
            st, nf = self._capture_state, (self._cap_buf.count if self._cap_buf is not None else 0)
            tot, ass, unass = (self._k_total, self._snap_assigned, self._snap_unassigned) if st in (SetupState.CAPTURING, SetupState.SOLVED) else self._scan_physical_imus(skeleton)[:3]
            return FirstTimeSetupView(st.name, tot, ass, unass, self._last_elapsed_sec, nf, int(self._st_i[2]), int(self._st_i[3]), bool(self._st_i[4]), st == SetupState.CAPTURING and nf >= self.READY_MIN_FRAMES and self._last_elapsed_sec >= self.READY_MIN_SEC, self._last_error, self._last_summary)
    def _is_equiv_6t(self, ir: int, pr: int) -> bool: return self._k_total == 6 and not bool(np.any(self._initial_slots == SLOT_HIP)) and ir == SLOT_WAIST and pr == SLOT_HIP
    def _is_conf_disagree(self, ir: int, pr: int, auto_id, auto_cls) -> bool:
        if ir == pr or self._is_equiv_6t(ir, pr): return False
        t0, t1 = auto_cls.roleToBoneTier(ir).name, auto_cls.roleToBoneTier(pr).name
        return True if (t0 != t1 or ir <= SLOT_CHEST or pr <= SLOT_CHEST) else (bool(auto_id.lrConfident) if t0 in ("THIGH", "SHIN") else ((bool(auto_id.lrConfident) or bool(auto_id.armLrConfident)) if t0 == "UPPER_ARM" else False))
    def _build_mixed_swaps(self, auto_id, canon: np.ndarray, auto_cls, swap_cls) -> list[Any]:
        if self._snap_assigned == 0: return []
        out, seen = [], set()
        for bi in range(self._k_total):
            ir, pr = int(self._initial_slots[bi]), int(auto_id.predictedRoles[bi])
            if ir < 0 or ir == pr or self._is_equiv_6t(ir, pr): continue
            if not self._is_conf_disagree(ir, pr, auto_id, auto_cls):
                m = np.nonzero(canon == ir)[0] if int(canon[bi]) != ir else np.empty(0, np.int64)
                if m.size > 0 and int(m[0]) != bi: canon[int(m[0])], canon[bi] = canon[bi], ir
                continue
            ra, rb = (ir, pr) if ir < pr else (pr, ir); key = (ra << 8) | rb
            if key not in seen: seen.add(key); out.append(swap_cls(ra, rb, f"{auto_cls.roleLabel(ra)}<->{auto_cls.roleLabel(rb)}", 1.0, f"Auto-ID disagreement (snrLr={auto_id.snrLr:.1f})"))
        return out
    def _build_unassigned_mappings(self, auto_id, applied: bool, auto_cls) -> list[UnassignedMappingView]:
        return [UnassignedMappingView(int(self._captured_trackers[bi].id), str(self._captured_trackers[bi].name), auto_cls.roleLabel(int(auto_id.predictedRoles[bi])), int(auto_id.predictedRoles[bi]), self.trackerPositionForSlot(int(auto_id.predictedRoles[bi])).name, auto_id.boneTiers[bi].name, (auto_id.boneTiers[bi].name in _TORSO_TIERS or bool(auto_id.lrConfident)), bool(applied and _tpos(self._captured_trackers[bi]) not in (None, TrackerPosition.NONE))) for bi in range(self._k_total) if int(self._initial_slots[bi]) < 0]
    def _solve_mapped(self, pcal, skel: HumanSkeleton, smap: np.ndarray, floor_y: float, u_nom: np.ndarray, use_l: bool, run_swaps: bool, release_after: bool = False) -> Any:
        buf = self._cap_buf; assert buf is not None
        if (not release_after) and buf.count > self.MAX_RETAINED_SOLVE_FRAMES: buf.compact_half_in_place()
        n = buf.count; t_s, hp, hr, hl, hrl, pl, rl, nl, hrf, hrr, pr, rr, nr = buf.t_sec[:n], buf.hmd_pos[:n], buf.hmd_rot[:n], buf.has_hand_l[:n], buf.has_hand_rot_l[:n], buf.hand_pos_l[:n], buf.hand_rot_l[:n], buf.hand_need_reset_l[:n], buf.has_hand_r[:n], buf.has_hand_rot_r[:n], buf.hand_pos_r[:n], buf.hand_rot_r[:n], buf.hand_need_reset_r[:n]
        cm, fm, qc, ac = _pack_canonical(buf, n, self._k_total, smap)
        if release_after: self._release_frames()
        return pcal.solveFromCanonicalArrays(nFrames=n, tSec=t_s, hmdPosArr=hp, hmdRotArr=hr, connMaskArr=cm, freshMaskArr=fm, qRawArr=qc, aRawArr=ac, hasHandLArr=hl, hasHandRotLArr=hrl, handPosLArr=pl, handRotLArr=rl, handNeedRstLArr=nl, hasHandRArr=hrf, hasHandRotRArr=hrr, handPosRArr=pr, handRotRArr=rr, handNeedRstRArr=nr, armsCopy=[self._pending_arms_mode] * NUM_IMUS, hpm=getattr(skel, "humanPoseManager", skel), yFloorM=floor_y, uNomPriors=u_nom, usingLearnedU=use_l, liveHeadTurnCount=int(self._st_i[2]), liveSquatBendCount=int(self._st_i[3]), runAssignedSwaps=run_swaps)
    def _build_summary(self, skel: HumanSkeleton, prop, canon: np.ndarray, unass: list[UnassignedMappingView], swaps: list[Any], snr_lr: float, lr_c: bool, extra: Optional[str]) -> SetupSummaryView:
        hw, hla, hra = bool(np.any(canon == SLOT_WAIST)), bool(np.any(canon == SLOT_L_UA)), bool(np.any(canon == SLOT_R_UA))
        tot_edges, ready_edges, warm = (2 if hw else 1) + 4 + int(hla) + int(hra), 0, prop.solvedStrapWarmStart
        if prop.ok and warm is not None and len(warm) > 0:
            from shark_py.shark.otpe import OnlineTrackerPositionEstimator
            est, pm, hpm = OnlineTrackerPositionEstimator(), prop.proposedMeters, getattr(skel, "humanPoseManager", None)
            def _off(k): return float(pm[k]) if k in pm else (float(hpm.getOffset(k)) if (hpm is not None and hasattr(hpm, "getOffset")) else float(skel.offsets[int(k)]))
            _ocall(est, "set_active_topology", "setActiveTopology", hw, hla, hra); _ocall(est, "set_nominal_priors", "setNominalPriors", _off(SkeletonConfigOffsets.UPPER_CHEST), _off(SkeletonConfigOffsets.CHEST), _off(SkeletonConfigOffsets.WAIST), _off(SkeletonConfigOffsets.HIP), _off(SkeletonConfigOffsets.UPPER_LEG), _off(SkeletonConfigOffsets.LOWER_LEG), _off(SkeletonConfigOffsets.UPPER_ARM), _off(SkeletonConfigOffsets.HIPS_WIDTH), _off(SkeletonConfigOffsets.SHOULDERS_WIDTH), True)
            ready_edges = int(_ocall(est, "load_warm_start_per_edge_guarded", "loadWarmStartDoubleArrays", warm))
        msg = prop.message if (extra is None or not extra.strip()) else f"{prop.message}; {extra}"
        return SetupSummaryView(bool(prop.ok), str(msg), float(prop.eyeHeightCm), float(prop.estimatedFullHeightCm), float(prop.footSlideOldCm), float(prop.footSlideNewCm), int(prop.mountingAppliedCount), int(prop.mountingTotalCount), str(prop.mountingSummary), ready_edges, tot_edges, bool(prop.armsSolved), str(prop.armSummary), bool(prop.floorMismatchDetected), float(prop.estimatedFloorOffsetCm), len(unass), unass, len(swaps) > 0, float(snr_lr), bool(lr_c), float(snr_lr) >= self.SNR_LR_CONFIDENT, swaps, list(prop.diffs))
    def _fail_stop(self, skeleton: HumanSkeleton, msg: str) -> FirstTimeSetupView:
        self._last_error, self._capture_state = msg, SetupState.ERROR; self._last_summary = SetupSummaryView(False, msg, 0.0, 0.0, 0.0, 0.0, 0, 0, "", 0, 0, False, "", False, 0.0, self._snap_unassigned, [], False, 0.0, False, False, [], [])
        self._clear_pending(); self._release_frames(); return self.snapshot(skeleton)

__all__ = ["FirstTimeSetupCalibrator", "FirstTimeSetupView", "SetupResult", "SetupSnapshot", "SetupState", "SetupSummaryView", "State", "UnassignedMappingView"]
