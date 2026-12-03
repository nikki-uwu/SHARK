"""1-to-1 Python mirror of ``dev.slimevr.tracking.processor.ik.SessionShiftDetector``.

Causal active-motion session-shift detector over ``[0 .. t_loco + windowHorizonS]``
(``20 s`` default), plus Phase-2 mid-session yaw-drift-invariant ``loc_hinge``
monitoring on leg trackers during upright straight forward walking.

Mirrors SlimeVR-Server ``SessionShiftDetector.kt`` (1,253 L).
Per-tick ingestion runs on pure Python scalar FP64 buffers with zero tiny NumPy
array allocations per tick; window-level circular medians and percentiles use
pre-allocated NumPy scratch buffers.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from ..slimevr.human_skeleton import HumanSkeleton
from ..slimevr.tracker import Tracker
from . import ik_math

# ---------------------------------------------------------------------------
# Snapshot dataclass (SessionShiftDetector.kt L31-46)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShiftSnapshot:
    """Immutable status snapshot of ``SessionShiftDetector``."""

    shiftDetected: bool
    maxShiftDeg: float
    dominantCue: str
    dismissed: bool
    evaluated: bool
    torWalkDeg: float
    interTorDeg: float
    locHingeDeg: float
    yrHingeDeg: float
    tLocoS: float
    activeElapsedS: float
    locoFound: bool
    thresholdDeg: float
    windowHorizonS: float


def _guard_is_blocking(guard: Optional[object]) -> bool:
    """Duck-typed check for ``HmdRecenterGuard`` stabilizing/lost state."""
    if guard is None:
        return False
    stab = getattr(guard, "isStabilizing", None)
    if callable(stab):
        if bool(stab()):
            return True
    elif stab is not None and bool(stab):
        return True
    lost = getattr(guard, "isHmdLost", None)
    if callable(lost):
        if bool(lost()):
            return True
    elif lost is not None and bool(lost):
        return True
    return False


class SessionShiftDetector:
    """Causal active-motion mounting/strap shift detector.

    Evaluates four independent physical cues at decimated ``~50 Hz`` frames
    (``CAP = 2048``):
      - ``tor_walk``: straight-walk torso forward ``-R[:, 2]_{xz}`` vs smoothed HMD walk direction.
      - ``inter_tor``: pairwise horizontal forward disagreement across active torso trackers.
      - ``loc_hinge``: bone-local ``[wx, wz]`` hinge axis scatter SVD vs anatomical ``+X`` flexion axis.
      - ``yr_hinge``: world ``[wx, wz]`` hinge axis on shins (5, 6) and torso (0..2) vs walk/HMD
        right axis plus bilateral shin consistency (thighs 3, 4 excluded to ignore turnout/valgus).
    """

    NUM_SLOTS: int = 7
    SLOT_HIP: int = 0
    SLOT_WAIST: int = 1
    SLOT_CHEST: int = 2
    SLOT_L_TH: int = 3
    SLOT_R_TH: int = 4
    SLOT_L_SH: int = 5
    SLOT_R_SH: int = 6

    CAP: int = 2048
    MIN_DT_S: float = 0.019
    NOMINAL_DT_S: float = 0.020
    GAP_DT_S: float = 0.10
    MAX_AGE_MS: float = 100.0

    DEFAULT_SHIFT_THRESHOLD_DEG: float = 16.0
    DEFAULT_WINDOW_HORIZON_S: float = 20.0

    CUE_NONE: str = "none"
    CUE_TOR_WALK: str = "tor_walk"
    CUE_INTER_TOR: str = "inter_tor"
    CUE_LOC_HINGE: str = "loc_hinge"
    CUE_YR_HINGE: str = "yr_hinge"

    DEG_TO_RAD: float = math.pi / 180.0
    RAD_TO_DEG: float = 180.0 / math.pi

    EMA_TAU_S: float = 0.15
    VH_LAG: int = 8
    Y_STAND_CAP: int = 250
    Y_STAND_PCT: float = 0.88
    DT_HIST_CAP: int = 64

    WF_MIN_SPD: float = 0.38
    WF_MIN_DOT: float = 0.85
    WF_MAX_HMD_WY_DEG_S: float = 15.0
    BEND_MIN_DROP_M: float = 0.20
    BEND_MAX_HMD_WY_DEG_S: float = 25.0
    LOCO_WIN_S: float = 0.40
    LOCO_MIN_FRAC: float = 0.60

    CUE1_MIN_WF_FRAMES: int = 38
    CUE3_MIN_FRAMES: int = 25
    CUE3_MIN_RATIO: float = 3.5
    CUE3_W_SHIN: float = 0.80
    CUE3_W_THIGH: float = 1.00
    CUE3_W_TORSO: float = 0.50

    CUE4_SHIN_W_MIN: float = 0.90
    CUE4_SHIN_MIN_FRAMES: int = 25
    CUE4_SHIN_MIN_RATIO: float = 3.5
    CUE4_TORSO_W_MIN: float = 0.50
    CUE4_TORSO_MIN_FRAMES: int = 20
    CUE4_TORSO_MIN_RATIO: float = 3.0
    CUE4_BILAT_W_MIN: float = 0.85
    CUE4_BILAT_MIN_FRAMES: int = 25
    CUE4_BILAT_MIN_RATIO: float = 3.5
    CUE4_BILAT_SCALE: float = 0.85

    PERIODIC_EVAL_INTERVAL_S: float = 5.0
    MID_SESSION_MAX_DROP_M: float = 0.15
    MID_SESSION_LOC_W_LEG: float = 0.80
    MID_SESSION_LOC_MIN_FRAMES: int = 25
    MID_SESSION_LOC_MIN_RATIO: float = 5.0
    MID_SESSION_LOC_GROSS_MIN_FRAMES: int = 12
    MID_SESSION_LOC_GROSS_MIN_RATIO: float = 10.0
    MID_SESSION_LOC_THRESHOLD_DEG: float = 30.0
    MID_SESSION_LOC_GROSS_DEG: float = 45.0
    MID_SESSION_CONFIRM_MAX_AGE_S: float = 120.0

    def __init__(
        self,
        shiftThresholdDeg: float = DEFAULT_SHIFT_THRESHOLD_DEG,
        windowHorizonS: float = DEFAULT_WINDOW_HORIZON_S,
        recenter_guard: Optional[object] = None,
    ) -> None:
        self.enabled: bool = True
        self.shiftThresholdDeg: float = float(shiftThresholdDeg)
        self.windowHorizonS: float = float(windowHorizonS)
        self._recenter_guard: Optional[object] = recenter_guard

        self._shift_detected: bool = False
        self._max_shift_deg: float = 0.0
        self._dominant_cue: str = self.CUE_NONE
        self._dismissed: bool = False
        self._evaluated: bool = False

        self._auto_evaluated: bool = False
        self._next_periodic_eval_clock_s: float = math.inf
        self._first_mid_hit_clock_s: float = math.nan
        self._first_mid_hit_slot: int = -1
        self._tor_walk_deg: float = 0.0
        self._inter_tor_deg: float = 0.0
        self._loc_hinge_deg: float = 0.0
        self._yr_hinge_deg: float = 0.0

        # Active clock, decimation, and onset tracking
        self._has_last_accepted_wall: bool = False
        self._last_accepted_wall_sec: float = 0.0
        self._has_prev_frame: bool = False
        self._active_clock_s: float = 0.0
        self._loco_found: bool = False
        self._t_loco_s: float = 0.0
        self._loco_consec_count: int = 0

        # Causal HMD EMA, 8-sample velocity lag, yaw rate, and standing height baseline
        self._ph_sm_initialized: bool = False
        self._ph_sm_x: float = 0.0
        self._ph_sm_y: float = 0.0
        self._ph_sm_z: float = 0.0
        self._prev_hmd_yaw_rad: float = 0.0

        self._vh_lag_t: list[float] = [0.0] * self.VH_LAG
        self._vh_lag_x: list[float] = [0.0] * self.VH_LAG
        self._vh_lag_z: list[float] = [0.0] * self.VH_LAG
        self._vh_lag_write: int = 0
        self._vh_lag_count: int = 0

        self._y_stand_samples: np.ndarray = np.zeros(self.Y_STAND_CAP, dtype=np.float64)
        self._y_stand_scratch: np.ndarray = np.zeros(self.Y_STAND_CAP, dtype=np.float64)
        self._y_stand_count: int = 0
        self._y_stand: float = 0.0

        self._dt_hist: np.ndarray = np.zeros(self.DT_HIST_CAP, dtype=np.float64)
        self._dt_scratch: np.ndarray = np.zeros(self.DT_HIST_CAP, dtype=np.float64)
        self._dt_hist_write: int = 0
        self._dt_hist_count: int = 0

        # Pre-allocated SoA ring buffer (CAP = 2048 frames)
        cap = self.CAP
        ns = self.NUM_SLOTS
        self._buf_active_t: list[float] = [0.0] * cap
        self._buf_ph_y: list[float] = [0.0] * cap
        self._buf_hmd_wy_deg_s: list[float] = [0.0] * cap
        self._buf_hmd_fwd_x: list[float] = [0.0] * cap
        self._buf_hmd_fwd_z: list[float] = [0.0] * cap
        self._buf_vw_ux: list[float] = [0.0] * cap
        self._buf_vw_uz: list[float] = [0.0] * cap
        self._buf_is_wf: list[bool] = [False] * cap
        self._buf_is_loco_raw: list[bool] = [False] * cap

        self._buf_tor_fx: list[float] = [0.0] * (cap * 3)
        self._buf_tor_fz: list[float] = [0.0] * (cap * 3)
        self._buf_slot_valid: list[bool] = [False] * (cap * ns)
        self._buf_slot_diff_valid: list[bool] = [False] * (cap * ns)
        self._buf_w_loc_x: list[float] = [0.0] * (cap * ns)
        self._buf_w_loc_z: list[float] = [0.0] * (cap * ns)
        self._buf_w_world_x: list[float] = [0.0] * (cap * ns)
        self._buf_w_world_z: list[float] = [0.0] * (cap * ns)
        self._buf_w_mag: list[float] = [0.0] * (cap * ns)

        self._buf_head: int = 0
        self._buf_count: int = 0

        # Previous frame rotation state for finite-difference angular velocity
        self._prev_slot_valid: list[bool] = [False] * ns
        self._prev_slot_r: list[float] = [0.0] * (ns * 9)
        self._cur_slot_valid: list[bool] = [False] * ns
        self._cur_slot_r: list[float] = [0.0] * (ns * 9)
        self._cur_hmd_r: list[float] = [0.0] * 9

        # Pre-allocated skeleton extraction & solver scratch arrays
        self._scratch_hmd_pos3: list[float] = [0.0, 0.0, 0.0]
        self._scratch_hmd_rot4: list[float] = [0.0, 0.0, 0.0, 1.0]
        self._scratch_body_rots4: list[float] = [0.0] * (ns * 4)
        self._scratch_body_ages_ms: list[float] = [0.0] * ns
        self._scratch_body_valid: list[bool] = [False] * ns
        self._scratch_ang_deg: np.ndarray = np.zeros(cap, dtype=np.float64)
        self._svd_out4: list[float] = [0.0, 0.0, 0.0, 0.0]
        self._svd_out_x: float = 0.0
        self._svd_out_z: float = 0.0
        self._svd_out2_x: float = 0.0
        self._svd_out2_z: float = 0.0

    # ------------------------------------------------------------------
    # Read-only properties mirroring Kotlin public private-set vars
    # ------------------------------------------------------------------

    @property
    def shiftDetected(self) -> bool:
        return self._shift_detected

    @property
    def maxShiftDeg(self) -> float:
        return self._max_shift_deg

    @property
    def dominantCue(self) -> str:
        return self._dominant_cue

    @property
    def dismissed(self) -> bool:
        return self._dismissed

    @property
    def evaluated(self) -> bool:
        return self._evaluated

    # ------------------------------------------------------------------
    # Lifecycle & reset controls (SessionShiftDetector.kt L234-341)
    # ------------------------------------------------------------------

    def dismiss(self) -> None:
        self._dismissed = True
        self._shift_detected = False
        self._auto_evaluated = True
        self._first_mid_hit_clock_s = math.nan
        self._first_mid_hit_slot = -1

    def resetSession(self) -> None:
        self._shift_detected = False
        self._dismissed = False
        self._evaluated = False
        self._auto_evaluated = False
        self._next_periodic_eval_clock_s = math.inf
        self._first_mid_hit_clock_s = math.nan
        self._first_mid_hit_slot = -1
        self._max_shift_deg = 0.0
        self._dominant_cue = self.CUE_NONE
        self._tor_walk_deg = 0.0
        self._inter_tor_deg = 0.0
        self._loc_hinge_deg = 0.0
        self._yr_hinge_deg = 0.0

        self._has_last_accepted_wall = False
        self._last_accepted_wall_sec = 0.0
        self._active_clock_s = 0.0
        self._loco_found = False
        self._t_loco_s = 0.0

        self._y_stand_count = 0
        self._y_stand = 0.0
        self._dt_hist_write = 0
        self._dt_hist_count = 0
        self._buf_head = 0
        self._buf_count = 0

        self._flush_transient_window()

    def onUnpauseTracking(self) -> None:
        self._flush_transient_window()

    def onYawReset(self) -> None:
        self._flush_transient_window()

    def onPlayspaceYawShift(self) -> None:
        self._flush_transient_window()

    def onFullReset(self) -> None:
        self.resetSession()

    def onMountingReset(self) -> None:
        self.resetSession()

    def markCalibratedThisSession(self) -> None:
        self.resetSession()
        self._auto_evaluated = True
        self._evaluated = True
        self._dismissed = True

    def snapshot(self) -> ShiftSnapshot:
        return ShiftSnapshot(
            shiftDetected=self._shift_detected,
            maxShiftDeg=self._max_shift_deg,
            dominantCue=self._dominant_cue,
            dismissed=self._dismissed,
            evaluated=self._evaluated,
            torWalkDeg=self._tor_walk_deg,
            interTorDeg=self._inter_tor_deg,
            locHingeDeg=self._loc_hinge_deg,
            yrHingeDeg=self._yr_hinge_deg,
            tLocoS=self._t_loco_s,
            activeElapsedS=self._active_clock_s,
            locoFound=self._loco_found,
            thresholdDeg=self.shiftThresholdDeg,
            windowHorizonS=self.windowHorizonS,
        )

    def evaluateWindowNow(self) -> ShiftSnapshot:
        """Evaluate currently buffered frames ``[0 .. min(last, tLocoS + windowHorizonS)]``."""
        if (not self._dismissed) and (not self._shift_detected) and (not self._auto_evaluated):
            self.evaluateWindowInternal()
            self._evaluated = True
            if self._max_shift_deg >= max(0.0, self.shiftThresholdDeg):
                self._shift_detected = True
                self._auto_evaluated = True
        return self.snapshot()

    # ------------------------------------------------------------------
    # Ingestion entry points (SessionShiftDetector.kt L343-509)
    # ------------------------------------------------------------------

    def ingestFromSkeleton(
        self,
        skeleton: HumanSkeleton,
        nowNs: Optional[int] = None,
        hmdRecenterGuard: Optional[object] = None,
    ) -> None:
        """Live skeleton ingestion called before ``updateTransforms()``."""
        if (not self.enabled) or self._shift_detected or self._dismissed:
            return

        guard = hmdRecenterGuard
        if guard is None:
            guard = self._recenter_guard
        if guard is None and skeleton.ikHeadingManager is not None:
            guard = getattr(skeleton.ikHeadingManager, "hmdRecenterGuard", None)

        head = skeleton.headTracker
        if (
            skeleton.getPauseTracking()
            or _guard_is_blocking(guard)
            or head is None
            or (not head.status.sendData)
            or (not head.hasPosition)
            or (not head.hasRotation)
        ):
            self._flush_transient_window()
            return

        t_ns = time.monotonic_ns() if nowNs is None else int(nowNs)
        hmd_age_ms = max(0.0, (t_ns - head.lastDataTickNs) * 1e-6) if head.lastDataTickNs > 0 else 0.0
        if hmd_age_ms > self.MAX_AGE_MS:
            self._flush_transient_window()
            return

        now_sec = t_ns * 1e-9
        # Early 50 Hz decimation check before reading tracker getters
        if self._has_last_accepted_wall:
            raw_dt = now_sec - self._last_accepted_wall_sec
            if raw_dt >= -0.5 and raw_dt < self.MIN_DT_S:
                return

        hp = head.position
        hq = head.getRotation()
        self._scratch_hmd_pos3[0] = float(hp.x)
        self._scratch_hmd_pos3[1] = float(hp.y)
        self._scratch_hmd_pos3[2] = float(hp.z)
        self._scratch_hmd_rot4[0] = float(hq.x)
        self._scratch_hmd_rot4[1] = float(hq.y)
        self._scratch_hmd_rot4[2] = float(hq.z)
        self._scratch_hmd_rot4[3] = float(hq.w)

        live_hip = self._live_tracker(skeleton.hipTracker)
        live_waist = self._live_tracker(skeleton.waistTracker)
        live_chest = self._live_tracker(skeleton.chestTracker)
        live_upper_chest = self._live_tracker(skeleton.upperChestTracker)
        pelvis = live_hip if live_hip is not None else live_waist
        waist = live_waist
        chest = live_chest if live_chest is not None else live_upper_chest
        has_separate_waist = (live_hip is not None) and (live_waist is not None)

        self._pack_skeleton_slot(self.SLOT_HIP, pelvis, t_ns)
        if has_separate_waist:
            self._pack_skeleton_slot(self.SLOT_WAIST, waist, t_ns)
        else:
            self._mark_scratch_slot_invalid(self.SLOT_WAIST)
        self._pack_skeleton_slot(self.SLOT_CHEST, chest, t_ns)
        self._pack_skeleton_slot(self.SLOT_L_TH, skeleton.leftUpperLegTracker, t_ns)
        self._pack_skeleton_slot(self.SLOT_R_TH, skeleton.rightUpperLegTracker, t_ns)
        self._pack_skeleton_slot(self.SLOT_L_SH, skeleton.leftLowerLegTracker, t_ns)
        self._pack_skeleton_slot(self.SLOT_R_SH, skeleton.rightLowerLegTracker, t_ns)

        self.stepSampleInternal(
            nowSec=now_sec,
            hmdPos3=self._scratch_hmd_pos3,
            hmdRot4=self._scratch_hmd_rot4,
            hmdValid=True,
            bodyRots4=self._scratch_body_rots4,
            bodyValid=self._scratch_body_valid,
            hasWaist=has_separate_waist,
            hmdAgeMs=hmd_age_ms,
            bodyAgesMs=self._scratch_body_ages_ms,
            pauseTracking=False,
            hmdStabilizing=False,
        )

    def ingestSample(
        self,
        nowSec: float,
        hmdPos3: Sequence[float],
        hmdRot4: Sequence[float],
        hmdValid: bool,
        bodyRots4: Sequence[float],
        bodyValid: Sequence[bool],
        hasWaist: Optional[bool] = None,
        hmdAgeMs: float = 0.0,
        bodyAgesMs: Optional[Sequence[float]] = None,
        pauseTracking: bool = False,
        hmdStabilizing: bool = False,
    ) -> None:
        """Direct sample ingestion for offline replay and deterministic tests."""
        if (not self.enabled) or self._shift_detected or self._dismissed:
            return
        use_waist = (
            (len(bodyValid) > self.SLOT_WAIST and bool(bodyValid[self.SLOT_WAIST]))
            if hasWaist is None
            else bool(hasWaist)
        )
        self.stepSampleInternal(
            nowSec=nowSec,
            hmdPos3=hmdPos3,
            hmdRot4=hmdRot4,
            hmdValid=hmdValid,
            bodyRots4=bodyRots4,
            bodyValid=bodyValid,
            hasWaist=use_waist,
            hmdAgeMs=hmdAgeMs,
            bodyAgesMs=bodyAgesMs,
            pauseTracking=pauseTracking,
            hmdStabilizing=hmdStabilizing,
        )

    @staticmethod
    def _live_tracker(t: Optional[Tracker]) -> Optional[Tracker]:
        return t if (t is not None and t.status.sendData) else None

    def _pack_skeleton_slot(self, slot: int, tr: Optional[Tracker], now_ns: int) -> None:
        if (
            tr is None
            or (not tr.status.sendData)
            or (not tr.hasRotation)
            or tr.needReset
            or tr.isExternal6DofOpticalFlag
            or (not tr.isPhysicalBodyImuBaseFlag)
            or (not tr.accelPolarityTrusted)
        ):
            self._mark_scratch_slot_invalid(slot)
            return
        age_ms = max(0.0, (now_ns - tr.lastDataTickNs) * 1e-6) if tr.lastDataTickNs > 0 else 0.0
        if age_ms > self.MAX_AGE_MS:
            self._mark_scratch_slot_invalid(slot)
            return
        q = tr.getPhysicsRotation()
        off = slot * 4
        self._scratch_body_rots4[off] = float(q.x)
        self._scratch_body_rots4[off + 1] = float(q.y)
        self._scratch_body_rots4[off + 2] = float(q.z)
        self._scratch_body_rots4[off + 3] = float(q.w)
        self._scratch_body_ages_ms[slot] = age_ms
        self._scratch_body_valid[slot] = True

    def _mark_scratch_slot_invalid(self, slot: int) -> None:
        self._scratch_body_valid[slot] = False
        self._scratch_body_ages_ms[slot] = 1e9
        off = slot * 4
        self._scratch_body_rots4[off] = 0.0
        self._scratch_body_rots4[off + 1] = 0.0
        self._scratch_body_rots4[off + 2] = 0.0
        self._scratch_body_rots4[off + 3] = 1.0

    def _flush_transient_window(self) -> None:
        self._has_prev_frame = False
        self._ph_sm_initialized = False
        self._vh_lag_write = 0
        self._vh_lag_count = 0
        self._loco_consec_count = 0
        for k in range(self.NUM_SLOTS):
            self._prev_slot_valid[k] = False

    # ------------------------------------------------------------------
    # Core 50 Hz sample stepper (SessionShiftDetector.kt L511-849)
    # ------------------------------------------------------------------

    def stepSampleInternal(
        self,
        nowSec: float,
        hmdPos3: Sequence[float],
        hmdRot4: Sequence[float],
        hmdValid: bool,
        bodyRots4: Sequence[float],
        bodyValid: Sequence[bool],
        hasWaist: bool,
        hmdAgeMs: float,
        bodyAgesMs: Optional[Sequence[float]],
        pauseTracking: bool,
        hmdStabilizing: bool,
    ) -> None:
        now_sec = float(nowSec)
        hmd_age = float(hmdAgeMs)
        if (
            (not math.isfinite(now_sec))
            or pauseTracking
            or hmdStabilizing
            or (not hmdValid)
            or (not math.isfinite(hmd_age))
            or hmd_age > self.MAX_AGE_MS
            or len(hmdPos3) < 3
            or len(hmdRot4) < 4
        ):
            self._flush_transient_window()
            return

        px = float(hmdPos3[0])
        py = float(hmdPos3[1])
        pz = float(hmdPos3[2])
        hqx = float(hmdRot4[0])
        hqy = float(hmdRot4[1])
        hqz = float(hmdRot4[2])
        hqw = float(hmdRot4[3])
        if (
            (not math.isfinite(px))
            or (not math.isfinite(py))
            or (not math.isfinite(pz))
            or (not math.isfinite(hqx))
            or (not math.isfinite(hqy))
            or (not math.isfinite(hqz))
            or (not math.isfinite(hqw))
        ):
            self._flush_transient_window()
            return
        hq_norm2 = hqx * hqx + hqy * hqy + hqz * hqz + hqw * hqw
        if hq_norm2 <= 1e-8:
            self._flush_transient_window()
            return

        # Decimate incoming ticks to ~50 Hz (minDtS = 0.019) and isolate gaps > 0.10 s
        is_gap_or_flush = not self._has_prev_frame
        if not self._has_last_accepted_wall:
            self._has_last_accepted_wall = True
            self._last_accepted_wall_sec = now_sec
            dt = self.NOMINAL_DT_S
            is_gap_or_flush = True
        else:
            raw_dt = now_sec - self._last_accepted_wall_sec
            if raw_dt < -0.5:
                self._flush_transient_window()
                self._last_accepted_wall_sec = now_sec
                dt = self.NOMINAL_DT_S
                is_gap_or_flush = True
            elif raw_dt < self.MIN_DT_S:
                return
            elif raw_dt > self.GAP_DT_S:
                self._flush_transient_window()
                self._last_accepted_wall_sec = now_sec
                dt = self.NOMINAL_DT_S
                is_gap_or_flush = True
            else:
                self._last_accepted_wall_sec = now_sec
                if not self._has_prev_frame:
                    dt = self.NOMINAL_DT_S
                    is_gap_or_flush = True
                else:
                    dt = raw_dt

        is_diff_valid = not is_gap_or_flush
        if self._buf_count == 0 and (not self._has_prev_frame):
            self._active_clock_s = 0.0
        elif is_diff_valid:
            self._active_clock_s += dt
        else:
            self._active_clock_s += self.NOMINAL_DT_S

        if is_diff_valid:
            self._dt_hist[self._dt_hist_write] = dt
            self._dt_hist_write = (self._dt_hist_write + 1) % self.DT_HIST_CAP
            if self._dt_hist_count < self.DT_HIST_CAP:
                self._dt_hist_count += 1

        # Causal HMD EMA & 8-sample (~0.16 s) horizontal velocity
        if not self._ph_sm_initialized:
            self._ph_sm_x = px
            self._ph_sm_y = py
            self._ph_sm_z = pz
            self._ph_sm_initialized = True
        else:
            alpha = dt / (self.EMA_TAU_S + dt)
            self._ph_sm_x += alpha * (px - self._ph_sm_x)
            self._ph_sm_y += alpha * (py - self._ph_sm_y)
            self._ph_sm_z += alpha * (pz - self._ph_sm_z)

        vw_ux = 0.0
        vw_uz = 0.0
        spd = 0.0
        w_idx = self._vh_lag_write
        if self._vh_lag_count == self.VH_LAG:
            dt_span = max(self._active_clock_s - self._vh_lag_t[w_idx], 1e-3)
            vh_x = (self._ph_sm_x - self._vh_lag_x[w_idx]) / dt_span
            vh_z = (self._ph_sm_z - self._vh_lag_z[w_idx]) / dt_span
            spd = math.hypot(vh_x, vh_z)
            inv_spd = 1.0 / max(spd, 1e-6)
            vw_ux = vh_x * inv_spd
            vw_uz = vh_z * inv_spd
        self._vh_lag_t[w_idx] = self._active_clock_s
        self._vh_lag_x[w_idx] = self._ph_sm_x
        self._vh_lag_z[w_idx] = self._ph_sm_z
        self._vh_lag_write = (w_idx + 1) % self.VH_LAG
        if self._vh_lag_count < self.VH_LAG:
            self._vh_lag_count += 1

        # HMD forward (-Rh[:, 2]_{xz}) with zenith (-curHmdR[5] > 0.0) & 1e-12 guard
        _sqrt = math.sqrt
        _hypot = math.hypot
        _isfinite = math.isfinite
        inv_hn = 1.0 / _sqrt(hq_norm2)
        nhx = hqx * inv_hn
        nhy = hqy * inv_hn
        nhz = hqz * inv_hn
        nhw = hqw * inv_hn
        h_r01 = 2.0 * (nhx * nhy - nhz * nhw)
        h_r02 = 2.0 * (nhx * nhz + nhy * nhw)
        h_r12 = 2.0 * (nhy * nhz - nhx * nhw)
        h_r21 = 2.0 * (nhy * nhz + nhx * nhw)
        h_r22 = 1.0 - 2.0 * (nhx * nhx + nhy * nhy)
        hfx_raw = -h_r02
        hfz_raw = -h_r22
        hn = _hypot(hfx_raw, hfz_raw)
        if hn >= 0.25:
            fx = hfx_raw
            fz = hfz_raw
        elif -h_r12 > 0.0:
            fx = -h_r01
            fz = -h_r21
        else:
            fx = h_r01
            fz = h_r21
        hf_norm = _hypot(fx, fz)
        if hf_norm < 1e-12:
            hf_norm = 1e-12
        hmd_fwd_x = fx / hf_norm
        hmd_fwd_z = fz / hf_norm
        hmd_yaw_rad = math.atan2(hmd_fwd_x, hmd_fwd_z)
        if is_diff_valid:
            dyaw = ((hmd_yaw_rad - self._prev_hmd_yaw_rad) * self.RAD_TO_DEG + 180.0) % 360.0 - 180.0
            hmd_wy_deg_s = abs(dyaw) / (dt if dt > 1e-4 else 1e-4)
        else:
            hmd_wy_deg_s = 0.0
        self._prev_hmd_yaw_rad = hmd_yaw_rad

        # Early standing baseline yStand (88th percentile over first 250 frames)
        if self._y_stand_count < self.Y_STAND_CAP:
            self._y_stand_samples[self._y_stand_count] = py
            self._y_stand_count += 1
            self._y_stand = self._compute_percentile88(self._y_stand_samples, self._y_stand_count)

        is_wf = (
            (spd >= self.WF_MIN_SPD)
            and ((vw_ux * hmd_fwd_x + vw_uz * hmd_fwd_z) > self.WF_MIN_DOT)
            and (hmd_wy_deg_s < self.WF_MAX_HMD_WY_DEG_S)
        )
        is_bend = ((self._y_stand - py) >= self.BEND_MIN_DROP_M) and (
            hmd_wy_deg_s < self.BEND_MAX_HMD_WY_DEG_S
        )
        is_loco = is_wf or is_bend

        # Append frame to pre-allocated SoA ring buffer
        cap = self.CAP
        if self._buf_count == cap:
            write_slot = self._buf_head
            self._buf_head = (self._buf_head + 1) % cap
        else:
            write_slot = (self._buf_head + self._buf_count) % cap
            self._buf_count += 1

        self._buf_active_t[write_slot] = self._active_clock_s
        self._buf_ph_y[write_slot] = py
        self._buf_hmd_wy_deg_s[write_slot] = hmd_wy_deg_s
        self._buf_hmd_fwd_x[write_slot] = hmd_fwd_x
        self._buf_hmd_fwd_z[write_slot] = hmd_fwd_z
        self._buf_vw_ux[write_slot] = vw_ux
        self._buf_vw_uz[write_slot] = vw_uz
        self._buf_is_wf[write_slot] = is_wf
        self._buf_is_loco_raw[write_slot] = is_loco

        inv_two_dt = (0.5 / (dt if dt > 1e-4 else 1e-4)) if is_diff_valid else 0.0
        tor_off = write_slot * 3
        ns = self.NUM_SLOTS
        slot_base = write_slot * ns
        n_valid_len = len(bodyValid)
        n_rots_len = len(bodyRots4)
        n_ages_len = 0 if bodyAgesMs is None else len(bodyAgesMs)
        cur_slot_r = self._cur_slot_r
        prev_slot_r = self._prev_slot_r
        cur_slot_valid = self._cur_slot_valid
        prev_slot_valid = self._prev_slot_valid
        buf_slot_valid = self._buf_slot_valid
        buf_slot_diff_valid = self._buf_slot_diff_valid
        buf_w_loc_x = self._buf_w_loc_x
        buf_w_loc_z = self._buf_w_loc_z
        buf_w_world_x = self._buf_w_world_x
        buf_w_world_z = self._buf_w_world_z
        buf_w_mag = self._buf_w_mag
        buf_tor_fx = self._buf_tor_fx
        buf_tor_fz = self._buf_tor_fz
        max_age_ms = self.MAX_AGE_MS
        slot_waist = self.SLOT_WAIST

        for k in range(ns):
            q_off = k * 4
            if bodyAgesMs is None:
                age_ok = True
            elif k < n_ages_len:
                ak = float(bodyAgesMs[k])
                age_ok = _isfinite(ak) and ak <= max_age_ms
            else:
                age_ok = False
            ok = (
                not (k == slot_waist and (not hasWaist))
                and k < n_valid_len
                and bool(bodyValid[k])
                and (q_off + 3 < n_rots_len)
                and age_ok
            )

            qx = 0.0
            qy = 0.0
            qz = 0.0
            qw = 1.0
            qn2 = 1.0
            if ok:
                qx = float(bodyRots4[q_off])
                qy = float(bodyRots4[q_off + 1])
                qz = float(bodyRots4[q_off + 2])
                qw = float(bodyRots4[q_off + 3])
                qn2 = qx * qx + qy * qy + qz * qz + qw * qw
                if (
                    (not _isfinite(qx))
                    or (not _isfinite(qy))
                    or (not _isfinite(qz))
                    or (not _isfinite(qw))
                    or qn2 <= 1e-8
                ):
                    ok = False

            cur_slot_valid[k] = ok
            out_idx = slot_base + k
            buf_slot_valid[out_idx] = ok

            if not ok:
                buf_slot_diff_valid[out_idx] = False
                buf_w_loc_x[out_idx] = 0.0
                buf_w_loc_z[out_idx] = 0.0
                buf_w_world_x[out_idx] = 0.0
                buf_w_world_z[out_idx] = 0.0
                buf_w_mag[out_idx] = 0.0
                if k < 3:
                    buf_tor_fx[tor_off + k] = 0.0
                    buf_tor_fz[tor_off + k] = 0.0
                continue

            # Inline normalized quatToMat3 (exact match to ik_math.quatToMat3)
            inv_q = 1.0 / _sqrt(qn2)
            nx = qx * inv_q
            ny = qy * inv_q
            nz = qz * inv_q
            nw = qw * inv_q
            xx = nx * nx
            yy = ny * ny
            zz = nz * nz
            xy = nx * ny
            xz = nx * nz
            yz = ny * nz
            xw = nx * nw
            yw = ny * nw
            zw = nz * nw
            r00 = 1.0 - 2.0 * (yy + zz)
            r01 = 2.0 * (xy - zw)
            r02 = 2.0 * (xz + yw)
            r10 = 2.0 * (xy + zw)
            r11 = 1.0 - 2.0 * (xx + zz)
            r12 = 2.0 * (yz - xw)
            r20 = 2.0 * (xz - yw)
            r21 = 2.0 * (yz + xw)
            r22 = 1.0 - 2.0 * (xx + yy)

            r_off = k * 9
            cur_slot_r[r_off] = r00
            cur_slot_r[r_off + 1] = r01
            cur_slot_r[r_off + 2] = r02
            cur_slot_r[r_off + 3] = r10
            cur_slot_r[r_off + 4] = r11
            cur_slot_r[r_off + 5] = r12
            cur_slot_r[r_off + 6] = r20
            cur_slot_r[r_off + 7] = r21
            cur_slot_r[r_off + 8] = r22

            if k < 3:
                tfx = -r02
                tfz = -r22
                tfn = _hypot(tfx, tfz)
                if tfn < 1e-6:
                    tfn = 1e-6
                buf_tor_fx[tor_off + k] = tfx / tfn
                buf_tor_fz[tor_off + k] = tfz / tfn

            diff_ok = is_diff_valid and prev_slot_valid[k]
            buf_slot_diff_valid[out_idx] = diff_ok
            if diff_ok:
                # dR = R_t * R_{t-1}^T skew-symmetric extraction -> w_world & w_loc = R_t^T * w_world
                p00 = prev_slot_r[r_off]
                p01 = prev_slot_r[r_off + 1]
                p02 = prev_slot_r[r_off + 2]
                p10 = prev_slot_r[r_off + 3]
                p11 = prev_slot_r[r_off + 4]
                p12 = prev_slot_r[r_off + 5]
                p20 = prev_slot_r[r_off + 6]
                p21 = prev_slot_r[r_off + 7]
                p22 = prev_slot_r[r_off + 8]

                dr21 = r20 * p10 + r21 * p11 + r22 * p12
                dr12 = r10 * p20 + r11 * p21 + r12 * p22
                dr02 = r00 * p20 + r01 * p21 + r02 * p22
                dr20 = r20 * p00 + r21 * p01 + r22 * p02
                dr10 = r10 * p00 + r11 * p01 + r12 * p02
                dr01 = r00 * p10 + r01 * p11 + r02 * p12

                wx = (dr21 - dr12) * inv_two_dt
                wy = (dr02 - dr20) * inv_two_dt
                wz = (dr10 - dr01) * inv_two_dt

                buf_w_world_x[out_idx] = wx
                buf_w_world_z[out_idx] = wz
                buf_w_mag[out_idx] = _hypot(wx, wz)
                buf_w_loc_x[out_idx] = r00 * wx + r10 * wy + r20 * wz
                buf_w_loc_z[out_idx] = r02 * wx + r12 * wy + r22 * wz
            else:
                buf_w_world_x[out_idx] = 0.0
                buf_w_world_z[out_idx] = 0.0
                buf_w_mag[out_idx] = 0.0
                buf_w_loc_x[out_idx] = 0.0
                buf_w_loc_z[out_idx] = 0.0

        self._prev_slot_valid[:] = self._cur_slot_valid
        self._prev_slot_r[:] = self._cur_slot_r
        self._has_prev_frame = True

        # Causal locomotion/bend onset t_loco
        self._loco_consec_count = min(cap, self._loco_consec_count + 1)
        if not self._loco_found:
            dt_med = self._compute_dt_median()
            # Match Kotlin Double.roundToInt() (half toward +inf for positive values)
            k_w = min(cap, max(5, int(math.floor(self.LOCO_WIN_S / max(dt_med, 1e-4) + 0.5))))
            if self._loco_consec_count >= k_w and self._buf_count >= k_w:
                loco_hits = 0
                start_rel = self._buf_count - k_w
                buf_head = self._buf_head
                buf_loco = self._buf_is_loco_raw
                for i in range(start_rel, self._buf_count):
                    if buf_loco[(buf_head + i) % cap]:
                        loco_hits += 1
                if loco_hits >= int(self.LOCO_MIN_FRAC * k_w):
                    self._loco_found = True
                    onset_idx = (buf_head + start_rel) % cap
                    self._t_loco_s = self._buf_active_t[onset_idx]

        if (
            self._loco_found
            and (not self._auto_evaluated)
            and self._active_clock_s >= self._t_loco_s + self.windowHorizonS - 1e-9
        ):
            self.evaluateWindowInternal()
            self._evaluated = True
            self._auto_evaluated = True
            if (not self._dismissed) and self._max_shift_deg >= max(0.0, self.shiftThresholdDeg):
                self._shift_detected = True
            else:
                self._next_periodic_eval_clock_s = self._active_clock_s + self.PERIODIC_EVAL_INTERVAL_S
                self._first_mid_hit_clock_s = math.nan
                self._first_mid_hit_slot = -1
        elif (
            self._auto_evaluated
            and (not self._shift_detected)
            and (not self._dismissed)
            and self._active_clock_s >= self._next_periodic_eval_clock_s - 1e-9
        ):
            self._next_periodic_eval_clock_s = self._active_clock_s + self.PERIODIC_EVAL_INTERVAL_S
            self.evaluateMidSessionLocHingeInternal()

    # ------------------------------------------------------------------
    # Phase-2 mid-session leg-only loc_hinge monitor (L859-946)
    # ------------------------------------------------------------------

    def evaluateMidSessionLocHingeInternal(self) -> None:
        """Phase-2 sliding monitor on leg trackers during upright straight forward walking."""
        if self._buf_count <= 0:
            return
        t_min = self._active_clock_s - self.windowHorizonS - 1e-9
        best_mid = 0.0
        best_mid_slot = -1
        best_gross = 0.0
        any_mid_qualified = False

        cap = self.CAP
        ns = self.NUM_SLOTS
        buf_head = self._buf_head
        buf_count = self._buf_count
        buf_t = self._buf_active_t
        buf_wf = self._buf_is_wf
        buf_py = self._buf_ph_y
        buf_diff = self._buf_slot_diff_valid
        buf_wmag = self._buf_w_mag
        buf_wlx = self._buf_w_loc_x
        buf_wlz = self._buf_w_loc_z
        y_stand_min = self._y_stand - self.MID_SESSION_MAX_DROP_M
        w_leg_thr = self.MID_SESSION_LOC_W_LEG

        # Single-pass filter over upright straight-forward walking frames
        wf_bases: list[int] = []
        end_idx = buf_head + buf_count
        if end_idx <= cap:
            for idx in range(buf_head, end_idx):
                if buf_wf[idx] and buf_t[idx] >= t_min and buf_py[idx] > y_stand_min:
                    wf_bases.append(idx * ns)
        else:
            for idx in range(buf_head, cap):
                if buf_wf[idx] and buf_t[idx] >= t_min and buf_py[idx] > y_stand_min:
                    wf_bases.append(idx * ns)
            for idx in range(0, end_idx - cap):
                if buf_wf[idx] and buf_t[idx] >= t_min and buf_py[idx] > y_stand_min:
                    wf_bases.append(idx * ns)

        for k in range(self.SLOT_L_TH, self.SLOT_R_SH + 1):
            sxx_loc = 0.0
            sxz_loc = 0.0
            szz_loc = 0.0
            cnt_loc = 0

            for base in wf_bases:
                out_idx = base + k
                if not buf_diff[out_idx]:
                    continue
                wm = buf_wmag[out_idx]
                if wm >= w_leg_thr:
                    lx = buf_wlx[out_idx]
                    lz = buf_wlz[out_idx]
                    sxx_loc += wm * lx * lx
                    sxz_loc += wm * lx * lz
                    szz_loc += wm * lz * lz
                    cnt_loc += 1

            if cnt_loc >= self.MID_SESSION_LOC_GROSS_MIN_FRAMES:
                if self.solve2x2MajorAxis(
                    sxx_loc, sxz_loc, szz_loc, self.MID_SESSION_LOC_GROSS_MIN_RATIO, primary=True
                ):
                    deg = self._axial_deg(self._svd_out_x, self._svd_out_z, 1.0, 0.0)
                    if deg > best_gross:
                        best_gross = deg
                    if cnt_loc >= self.MID_SESSION_LOC_MIN_FRAMES:
                        any_mid_qualified = True
                        if deg > best_mid:
                            best_mid = deg
                            best_mid_slot = k
                elif cnt_loc >= self.MID_SESSION_LOC_MIN_FRAMES and self.solve2x2MajorAxis(
                    sxx_loc, sxz_loc, szz_loc, self.MID_SESSION_LOC_MIN_RATIO, primary=True
                ):
                    deg = self._axial_deg(self._svd_out_x, self._svd_out_z, 1.0, 0.0)
                    any_mid_qualified = True
                    if deg > best_mid:
                        best_mid = deg
                        best_mid_slot = k

        mid_thresh = max(max(0.0, self.shiftThresholdDeg), self.MID_SESSION_LOC_THRESHOLD_DEG)
        gross_thresh = max(mid_thresh, self.MID_SESSION_LOC_GROSS_DEG)
        if best_gross >= gross_thresh:
            self._loc_hinge_deg = best_gross
            self._max_shift_deg = best_gross
            self._dominant_cue = self.CUE_LOC_HINGE
            self._shift_detected = True
            self._evaluated = True
            self._first_mid_hit_clock_s = math.nan
            self._first_mid_hit_slot = -1
        elif best_mid >= mid_thresh:
            if (
                self._first_mid_hit_slot != best_mid_slot
                or math.isnan(self._first_mid_hit_clock_s)
                or (self._active_clock_s - self._first_mid_hit_clock_s) > self.MID_SESSION_CONFIRM_MAX_AGE_S
            ):
                self._first_mid_hit_clock_s = self._active_clock_s
                self._first_mid_hit_slot = best_mid_slot
            elif (self._active_clock_s - self._first_mid_hit_clock_s) >= self.windowHorizonS - 1e-9:
                self._loc_hinge_deg = best_mid
                self._max_shift_deg = best_mid
                self._dominant_cue = self.CUE_LOC_HINGE
                self._shift_detected = True
                self._evaluated = True
                self._first_mid_hit_clock_s = math.nan
                self._first_mid_hit_slot = -1
        elif any_mid_qualified or (
            (not math.isnan(self._first_mid_hit_clock_s))
            and (self._active_clock_s - self._first_mid_hit_clock_s) > self.MID_SESSION_CONFIRM_MAX_AGE_S
        ):
            self._first_mid_hit_clock_s = math.nan
            self._first_mid_hit_slot = -1

    # ------------------------------------------------------------------
    # Median / percentile helpers (L948-960)
    # ------------------------------------------------------------------

    def _compute_dt_median(self) -> float:
        n = self._dt_hist_count
        if n <= 0:
            return self.NOMINAL_DT_S
        # Kotlin SessionShiftDetector.computeDtMedian -> ik_math.medianInPlace (NumPy sort)
        self._dt_scratch[:n] = self._dt_hist[:n]
        return ik_math.medianInPlace(self._dt_scratch, n)

    def _compute_percentile88(self, src: np.ndarray, count: int) -> float:
        if count <= 0:
            return 0.0
        if count == 1:
            return float(src[0])
        # Kotlin SessionShiftDetector.computePercentile88 -> ik_math sort + percentileSorted
        self._y_stand_scratch[:count] = src[:count]
        ik_math.sortInPlace(self._y_stand_scratch, count)
        return ik_math.percentileSorted(self._y_stand_scratch, count, self.Y_STAND_PCT * 100.0)

    # ------------------------------------------------------------------
    # Phase-1 4-cue window evaluation (SessionShiftDetector.kt L962-1252)
    # ------------------------------------------------------------------

    def evaluateWindowInternal(self) -> None:
        if self._buf_count <= 0:
            self._tor_walk_deg = 0.0
            self._inter_tor_deg = 0.0
            self._loc_hinge_deg = 0.0
            self._yr_hinge_deg = 0.0
            self._max_shift_deg = 0.0
            self._dominant_cue = self.CUE_NONE
            return

        t_lim = (self._t_loco_s + self.windowHorizonS + 1e-9) if self._loco_found else math.inf
        cap = self.CAP
        ns = self.NUM_SLOTS
        buf_head = self._buf_head
        buf_count = self._buf_count
        buf_t = self._buf_active_t

        win_count = 0
        for i in range(buf_count):
            if buf_t[(buf_head + i) % cap] <= t_lim:
                win_count += 1
            else:
                break
        if win_count <= 0:
            self._tor_walk_deg = 0.0
            self._inter_tor_deg = 0.0
            self._loc_hinge_deg = 0.0
            self._yr_hinge_deg = 0.0
            self._max_shift_deg = 0.0
            self._dominant_cue = self.CUE_NONE
            return

        buf_wf = self._buf_is_wf
        buf_slot_valid = self._buf_slot_valid
        buf_tor_fx = self._buf_tor_fx
        buf_tor_fz = self._buf_tor_fz
        buf_vw_ux = self._buf_vw_ux
        buf_vw_uz = self._buf_vw_uz
        scratch_ang = self._scratch_ang_deg

        # Cue 1: Straight-walk torso forward (-R[:,2]_{xz}) vs smoothed walk direction vwU
        max_tor_walk = 0.0
        wf_total = 0
        for i in range(win_count):
            if buf_wf[(buf_head + i) % cap]:
                wf_total += 1
        if wf_total >= self.CUE1_MIN_WF_FRAMES:
            for k in range(3):
                cnt = 0
                for i in range(win_count):
                    idx = (buf_head + i) % cap
                    if not buf_wf[idx]:
                        continue
                    if not buf_slot_valid[idx * ns + k]:
                        continue
                    tor_idx = idx * 3 + k
                    fx = buf_tor_fx[tor_idx]
                    fz = buf_tor_fz[tor_idx]
                    vx = buf_vw_ux[idx]
                    vz = buf_vw_uz[idx]
                    scratch_ang[cnt] = math.atan2(fx * vz - fz * vx, fx * vx + fz * vz) * self.RAD_TO_DEG
                    cnt += 1
                if cnt >= self.CUE1_MIN_WF_FRAMES:
                    max_tor_walk = max(max_tor_walk, abs(self._circ_med_deg(scratch_ang, cnt)))

        # Cue 2: Inter-torso pairwise agreement across active torso pairs
        max_inter_tor = 0.0
        max_inter_tor = max(max_inter_tor, self.evalInterTorsoPair(win_count, self.SLOT_HIP, self.SLOT_CHEST))
        max_inter_tor = max(max_inter_tor, self.evalInterTorsoPair(win_count, self.SLOT_WAIST, self.SLOT_CHEST))
        max_inter_tor = max(max_inter_tor, self.evalInterTorsoPair(win_count, self.SLOT_HIP, self.SLOT_WAIST))

        # Cue 3 (loc_hinge) and Cue 4 (yr_hinge)
        max_loc_hinge = 0.0
        max_yr_hinge = 0.0
        buf_diff = self._buf_slot_diff_valid
        buf_py = self._buf_ph_y
        buf_wy = self._buf_hmd_wy_deg_s
        buf_wmag = self._buf_w_mag
        buf_wlx = self._buf_w_loc_x
        buf_wlz = self._buf_w_loc_z
        buf_wwx = self._buf_w_world_x
        buf_wwz = self._buf_w_world_z
        buf_hfx = self._buf_hmd_fwd_x
        buf_hfz = self._buf_hmd_fwd_z
        y_stand = self._y_stand

        for k in range(ns):
            if k >= 5:
                w_thr_loc = self.CUE3_W_SHIN
            elif k >= 3:
                w_thr_loc = self.CUE3_W_THIGH
            else:
                w_thr_loc = self.CUE3_W_TORSO

            sxx_loc = 0.0
            sxz_loc = 0.0
            szz_loc = 0.0
            cnt_loc = 0

            sxx_yr = 0.0
            sxz_yr = 0.0
            szz_yr = 0.0
            cnt_yr = 0

            is_shin = (k == self.SLOT_L_SH) or (k == self.SLOT_R_SH)
            is_torso = k < 3

            for i in range(win_count):
                idx = (buf_head + i) % cap
                out_idx = idx * ns + k
                if not buf_diff[out_idx]:
                    continue

                is_wf = buf_wf[idx]
                is_bend = ((y_stand - buf_py[idx]) >= self.BEND_MIN_DROP_M) and (
                    buf_wy[idx] < self.BEND_MAX_HMD_WY_DEG_S
                )
                is_loco = is_wf or is_bend
                wm = buf_wmag[out_idx]

                active_loc = is_loco if k >= 3 else is_bend
                if active_loc and wm >= w_thr_loc:
                    lx = buf_wlx[out_idx]
                    lz = buf_wlz[out_idx]
                    sxx_loc += wm * lx * lx
                    sxz_loc += wm * lx * lz
                    szz_loc += wm * lz * lz
                    cnt_loc += 1

                if is_shin and is_wf and wm >= self.CUE4_SHIN_W_MIN:
                    wx = buf_wwx[out_idx]
                    wz = buf_wwz[out_idx]
                    fx = buf_vw_ux[idx]
                    fz = buf_vw_uz[idx]
                    rx = -fz
                    rz = fx
                    p_r = wx * rx + wz * rz
                    p_f = wx * fx + wz * fz
                    sxx_yr += wm * p_r * p_r
                    sxz_yr += wm * p_r * p_f
                    szz_yr += wm * p_f * p_f
                    cnt_yr += 1
                elif is_torso and is_bend and wm >= self.CUE4_TORSO_W_MIN:
                    wx = buf_wwx[out_idx]
                    wz = buf_wwz[out_idx]
                    fx = buf_hfx[idx]
                    fz = buf_hfz[idx]
                    rx = -fz
                    rz = fx
                    p_r = wx * rx + wz * rz
                    p_f = wx * fx + wz * fz
                    sxx_yr += wm * p_r * p_r
                    sxz_yr += wm * p_r * p_f
                    szz_yr += wm * p_f * p_f
                    cnt_yr += 1

            if cnt_loc >= self.CUE3_MIN_FRAMES and self.solve2x2MajorAxis(
                sxx_loc, sxz_loc, szz_loc, self.CUE3_MIN_RATIO, primary=True
            ):
                max_loc_hinge = max(max_loc_hinge, self._axial_deg(self._svd_out_x, self._svd_out_z, 1.0, 0.0))

            if (
                is_shin
                and cnt_yr >= self.CUE4_SHIN_MIN_FRAMES
                and self.solve2x2MajorAxis(sxx_yr, sxz_yr, szz_yr, self.CUE4_SHIN_MIN_RATIO, primary=True)
            ):
                max_yr_hinge = max(max_yr_hinge, self._axial_deg(self._svd_out_x, self._svd_out_z, 1.0, 0.0))
            elif (
                is_torso
                and cnt_yr >= self.CUE4_TORSO_MIN_FRAMES
                and self.solve2x2MajorAxis(sxx_yr, sxz_yr, szz_yr, self.CUE4_TORSO_MIN_RATIO, primary=True)
            ):
                max_yr_hinge = max(max_yr_hinge, self._axial_deg(self._svd_out_x, self._svd_out_z, 1.0, 0.0))

        # Bilateral shin-vs-shin (5, 6) world hinge consistency during straight walk
        sxx_l = 0.0
        sxz_l = 0.0
        szz_l = 0.0
        sxx_r = 0.0
        sxz_r = 0.0
        szz_r = 0.0
        cnt_bilat = 0
        for i in range(win_count):
            idx = (buf_head + i) % cap
            if not buf_wf[idx]:
                continue
            out_l = idx * ns + self.SLOT_L_SH
            out_r = idx * ns + self.SLOT_R_SH
            if (not buf_diff[out_l]) or (not buf_diff[out_r]):
                continue
            wm_l = buf_wmag[out_l]
            wm_r = buf_wmag[out_r]
            if wm_l < self.CUE4_BILAT_W_MIN or wm_r < self.CUE4_BILAT_W_MIN:
                continue

            fx = buf_vw_ux[idx]
            fz = buf_vw_uz[idx]
            rx = -fz
            rz = fx

            wlx = buf_wwx[out_l]
            wlz = buf_wwz[out_l]
            l_r = wlx * rx + wlz * rz
            l_f = wlx * fx + wlz * fz
            sxx_l += wm_l * l_r * l_r
            sxz_l += wm_l * l_r * l_f
            szz_l += wm_l * l_f * l_f

            wrx = buf_wwx[out_r]
            wrz = buf_wwz[out_r]
            r_r = wrx * rx + wrz * rz
            r_f = wrx * fx + wrz * fz
            sxx_r += wm_r * r_r * r_r
            sxz_r += wm_r * r_r * r_f
            szz_r += wm_r * r_f * r_f

            cnt_bilat += 1

        if (
            cnt_bilat >= self.CUE4_BILAT_MIN_FRAMES
            and self.solve2x2MajorAxis(sxx_l, sxz_l, szz_l, self.CUE4_BILAT_MIN_RATIO, primary=True)
            and self.solve2x2MajorAxis(sxx_r, sxz_r, szz_r, self.CUE4_BILAT_MIN_RATIO, primary=False)
        ):
            max_yr_hinge = max(
                max_yr_hinge,
                self.CUE4_BILAT_SCALE
                * self._axial_deg(self._svd_out_x, self._svd_out_z, self._svd_out2_x, self._svd_out2_z),
            )

        self._tor_walk_deg = max_tor_walk
        self._inter_tor_deg = max_inter_tor
        self._loc_hinge_deg = max_loc_hinge
        self._yr_hinge_deg = max_yr_hinge

        best_deg = max_tor_walk
        best_cue = self.CUE_TOR_WALK
        if max_inter_tor > best_deg:
            best_deg = max_inter_tor
            best_cue = self.CUE_INTER_TOR
        if max_loc_hinge > best_deg:
            best_deg = max_loc_hinge
            best_cue = self.CUE_LOC_HINGE
        if max_yr_hinge > best_deg:
            best_deg = max_yr_hinge
            best_cue = self.CUE_YR_HINGE
        self._max_shift_deg = best_deg
        self._dominant_cue = best_cue if best_deg > 0.0 else self.CUE_NONE

    def evalInterTorsoPair(self, winCount: int, slotA: int, slotB: int) -> float:
        cap = self.CAP
        ns = self.NUM_SLOTS
        buf_head = self._buf_head
        buf_slot_valid = self._buf_slot_valid
        buf_tor_fx = self._buf_tor_fx
        buf_tor_fz = self._buf_tor_fz
        scratch_ang = self._scratch_ang_deg

        cnt = 0
        for i in range(winCount):
            idx = (buf_head + i) % cap
            base = idx * ns
            if (not buf_slot_valid[base + slotA]) or (not buf_slot_valid[base + slotB]):
                continue
            tor_base = idx * 3
            fax = buf_tor_fx[tor_base + slotA]
            faz = buf_tor_fz[tor_base + slotA]
            fbx = buf_tor_fx[tor_base + slotB]
            fbz = buf_tor_fz[tor_base + slotB]
            scratch_ang[cnt] = math.atan2(fax * fbz - faz * fbx, fax * fbx + faz * fbz) * self.RAD_TO_DEG
            cnt += 1
        if cnt <= 0:
            return 0.0
        return abs(self._circ_med_deg(scratch_ang, cnt))

    def _circ_med_deg(self, ang_deg: np.ndarray, count: int) -> float:
        if count <= 0:
            return 0.0
        # Kotlin SessionShiftDetector.circMedDeg -> NumPy vectorized circular mean + medianInPlace
        view = ang_deg[:count]
        rads = view * self.DEG_TO_RAD
        sum_sin = float(np.sum(np.sin(rads)))
        sum_cos = float(np.sum(np.cos(rads)))
        c0_deg = math.atan2(sum_sin / count, sum_cos / count) * self.RAD_TO_DEG
        view[:] = ((view - c0_deg + 180.0) % 360.0) - 180.0
        med_rel = ik_math.medianInPlace(ang_deg, count)
        return float(((c0_deg + med_rel + 180.0) % 360.0) - 180.0)

    def solve2x2MajorAxis(
        self,
        sxx: float,
        sxz: float,
        szz: float,
        minRatio: float,
        primary: bool = True,
    ) -> bool:
        ik_math.svd2x2ScatterInto(sxx, sxz, szz, self._svd_out4)
        ux = self._svd_out4[0]
        uz = self._svd_out4[1]
        lam1 = self._svd_out4[2]
        lam0 = self._svd_out4[3]
        if lam1 <= 1e-6 or lam1 / max(lam0, 1e-8) < minRatio:
            return False
        if primary:
            self._svd_out_x = ux
            self._svd_out_z = uz
        else:
            self._svd_out2_x = ux
            self._svd_out2_z = uz
        return True

    @staticmethod
    def _axial_deg(ux: float, uz: float, vx: float, vz: float) -> float:
        d = ux * vx + uz * vz
        c = ux * vz - uz * vx
        return abs(0.5 * math.atan2(2.0 * c * d, d * d - c * c) * SessionShiftDetector.RAD_TO_DEG)


__all__ = [
    "SessionShiftDetector",
    "ShiftSnapshot",
]
