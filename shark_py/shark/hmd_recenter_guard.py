"""1-to-1 Python mirror of ``dev.slimevr.tracking.processor.ik.HmdRecenterGuard``.

Self-contained Playspace Recenter Auto-Yaw-Shift and HMD Tracking-Loss / Glitch
Guard running at the start of every skeleton tick with pure-Python scalar FP64
math and zero per-tick NumPy allocations:
- Detects HMD tracking loss, stale packets (> 50 ms), and SteamVR linear
  dead-reckoning (non-zero velocity bit-identical for >= 0.10 s), requiring
  0.25 s continuous live frames before releasing the stabilization hold.
- Guards against host timing stalls (``dt > 0.10 s`` or ``> 10x`` running median
  ``dt``) without shifting.
- Guards against re-don / wake glitches (pre-cut HMD frozen >= 0.25 s) and
  bit-identical stream freezes (>= 0.05 s) without composing stale yaw.
- Preserves a bounded 0.15..0.30 s rolling IMU anchor during bit-identical
  500-950 Hz server ticks or omitted-velocity micro-drift streaks.
- On a clean playspace recenter (HMD jumps > 0.15 m, > 15 deg, or > 50 m/s^2
  while body IMUs rotate < 10 deg), extracts exact vertical-only world-Y delta
  yaw via SO(2) Frobenius projection and shifts all active physical IMU
  trackers' ``yawFix`` atomically via ``resetsHandler.applyPlayspaceYawShift``.
"""
from __future__ import annotations

import logging
import math
import time
from enum import Enum
from typing import Any, Optional, Sequence

from ..slimevr.math_quat import Quaternion, Vector3

_LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants matching HmdRecenterGuard.kt companion object
# ---------------------------------------------------------------------------

JUMP_POS_M: float = 0.15
JUMP_ROT_DEG: float = 15.0
JUMP_ACCEL_MPS2: float = 50.0
ACCEL_MIN_DP_M: float = 0.05
ACCEL_NO_VEL_MIN_DP_M: float = 0.10
IMU_STILL_MAX_ROT_DEG: float = 10.0
MAX_HMD_AGE_MS: float = 50.0
VEL_SILENCE_S: float = 0.10
PRECUT_FROZEN_S: float = 0.25
BIT_FREEZE_STALL_S: float = 0.05
RETURN_DEBOUNCE_S: float = 0.25
HOST_STALL_DT_S: float = 0.10
STALL_MEDIAN_MULT: float = 10.0
STALL_MIN_DT_S: float = 0.04
MICRO_DRIFT_POS_M: float = 0.0005
MICRO_DRIFT_ROT_DEG: float = 0.06
MICRO_DRIFT_ANCHOR_STEP_S: float = 0.15

_DT_HIST_CAP: int = 15
_IMU_SNAP_CAP: int = 24
_RAD_TO_DEG: float = 180.0 / math.pi


class Event(Enum):
    """Guard event returned by ``HmdRecenterGuard.update`` (``HmdRecenterGuard.kt:29-35``)."""

    NONE = "NONE"
    RECENTER_SHIFT = "RECENTER_SHIFT"
    HMD_LOST = "HMD_LOST"
    STALL_HOLD = "STALL_HOLD"
    GLITCH_HOLD = "GLITCH_HOLD"


# ---------------------------------------------------------------------------
# Zero-allocation scalar helpers
# ---------------------------------------------------------------------------


def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _is_finite_vec3(v: Vector3) -> bool:
    return math.isfinite(v.x) and math.isfinite(v.y) and math.isfinite(v.z)


def _is_finite_non_zero_quat(q: Quaternion, min_norm_sq: float = 1e-8) -> bool:
    n2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
    return math.isfinite(n2) and n2 > min_norm_sq


def _float_bits_equal(a: float, b: float) -> bool:
    """Exact bit equality for finite IEEE-754 floats (distinguishes -0.0 from +0.0)."""
    return a == b and (a != 0.0 or math.copysign(1.0, a) == math.copysign(1.0, b))


def _canonicalize_quat(q: Quaternion) -> Quaternion:
    """Canonicalize quaternion hemisphere so ``q`` and ``-q`` share identical sign (``L80-90``)."""
    w, x, y, z = q.w, q.x, q.y, q.z
    if w < 0.0 or (
        w == 0.0 and (x < 0.0 or (x == 0.0 and (y < 0.0 or (y == 0.0 and z < 0.0))))
    ):
        return Quaternion(-w, -x, -y, -z)
    return q


def _quat_angle_deg_q(a: Quaternion, b: Quaternion) -> float:
    """Geodesic angle in degrees between two ``Quaternion``s (matches ``IkMath.quatAngleDeg``)."""
    ax, ay, az, aw = a.x, a.y, a.z, a.w
    bx, by, bz, bw = b.x, b.y, b.z, b.w
    rw = abs(aw * bw + ax * bx + ay * by + az * bz)
    rx = aw * bx - ax * bw - ay * bz + az * by
    ry = aw * by + ax * bz - ay * bw - az * bx
    rz = aw * bz - ax * by + ay * bx - az * bw
    return 2.0 * math.atan2(math.sqrt(rx * rx + ry * ry + rz * rz), rw) * _RAD_TO_DEG


def _quat_angle_deg_8(
    ax: float,
    ay: float,
    az: float,
    aw: float,
    bx: float,
    by: float,
    bz: float,
    bw: float,
) -> float:
    """Geodesic angle in degrees from raw ``(x, y, z, w)`` pairs (matches ``IkMath.quatAngleDeg``)."""
    na = ax * ax + ay * ay + az * az + aw * aw
    nb = bx * bx + by * by + bz * bz + bw * bw
    denom = math.sqrt(na * nb)
    if (not math.isfinite(denom)) or denom < 1e-12:
        return 0.0
    d = abs(ax * bx + ay * by + az * bz + aw * bw) / denom
    if d < 0.0:
        d = 0.0
    elif d > 1.0:
        d = 1.0
    ang = 2.0 * math.acos(d) * _RAD_TO_DEG
    return ang if math.isfinite(ang) else 0.0


def _median_in_place_small(buf: list[float], count: int) -> float:
    """Zero-alloc insertion-sort median for small prefixes (``count <= 15``)."""
    if count <= 0:
        return 0.0
    if count == 1:
        return buf[0]
    for i in range(1, count):
        key = buf[i]
        j = i - 1
        while j >= 0 and buf[j] > key:
            buf[j + 1] = buf[j]
            j -= 1
        buf[j + 1] = key
    mid = count >> 1
    if (count & 1) == 1:
        return buf[mid]
    return 0.5 * (buf[mid - 1] + buf[mid])


def extractVerticalYawRad(qPrev: Quaternion, qNow: Quaternion) -> float:
    """Exact SO(2) Frobenius projection of ``qNow * qPrev.inv()`` onto pure world-Y rotation.

    Preserves exact vertical yaw even in the presence of small simultaneous
    pitch/roll noise (``HmdRecenterGuard.kt:64-78``).
    """
    qd = (qNow * qPrev.inv()).unit()
    x = qd.x
    y = qd.y
    z = qd.z
    w = qd.w
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r02 = 2.0 * (x * z + y * w)
    r20 = 2.0 * (x * z - y * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    s = r02 - r20
    c = r00 + r22
    if s * s + c * c < 1e-12:
        return 0.0
    return math.atan2(s, c)


def _is_fresh_imu(t: Any, now_ns: int) -> bool:
    ldt = t.lastDataTickNs
    return ldt <= 0 or (now_ns - ldt) * 1e-6 <= t.hardPacketAgeMs()


def _is_physical_body_imu(t: Any) -> bool:
    return bool(t.allowReset and t.isPhysicalBodyImuBaseFlag and t.status.sendData)


# ---------------------------------------------------------------------------
# HmdRecenterGuard (1-to-1 mirror of HmdRecenterGuard.kt)
# ---------------------------------------------------------------------------


class HmdRecenterGuard:
    """Playspace Recenter Auto-Yaw-Shift and HMD Tracking-Loss / Glitch Guard."""

    Event = Event

    JUMP_POS_M: float = JUMP_POS_M
    JUMP_ROT_DEG: float = JUMP_ROT_DEG
    JUMP_ACCEL_MPS2: float = JUMP_ACCEL_MPS2
    ACCEL_MIN_DP_M: float = ACCEL_MIN_DP_M
    ACCEL_NO_VEL_MIN_DP_M: float = ACCEL_NO_VEL_MIN_DP_M
    IMU_STILL_MAX_ROT_DEG: float = IMU_STILL_MAX_ROT_DEG
    MAX_HMD_AGE_MS: float = MAX_HMD_AGE_MS
    VEL_SILENCE_S: float = VEL_SILENCE_S
    PRECUT_FROZEN_S: float = PRECUT_FROZEN_S
    BIT_FREEZE_STALL_S: float = BIT_FREEZE_STALL_S
    RETURN_DEBOUNCE_S: float = RETURN_DEBOUNCE_S
    HOST_STALL_DT_S: float = HOST_STALL_DT_S
    STALL_MEDIAN_MULT: float = STALL_MEDIAN_MULT
    STALL_MIN_DT_S: float = STALL_MIN_DT_S
    MICRO_DRIFT_POS_M: float = MICRO_DRIFT_POS_M
    MICRO_DRIFT_ROT_DEG: float = MICRO_DRIFT_ROT_DEG
    MICRO_DRIFT_ANCHOR_STEP_S: float = MICRO_DRIFT_ANCHOR_STEP_S

    extractVerticalYawRad = staticmethod(extractVerticalYawRad)
    extract_vertical_yaw_rad = staticmethod(extractVerticalYawRad)

    __slots__ = (
        "lastEvent",
        "lastDeltaYawRad",
        "isStabilizing",
        "isHmdLost",
        "recenterCount",
        "totalShiftDeg",
        "_lastTickNs",
        "_hasPrev",
        "_prevPos",
        "_prevRot",
        "_prevVel",
        "_hasPrevVelSample",
        "_prevStepVel",
        "_hasPrevStepVel",
        "_prevVxVal",
        "_prevVyVal",
        "_prevVzVal",
        "_hasPrevVelBits",
        "_velSameAccumS",
        "_lastMovedNs",
        "_frozenAccumS",
        "_holdRemainingS",
        "_wasHmdLost",
        "_dtHist",
        "_dtScratch",
        "_dtHistWrite",
        "_dtHistCount",
        "_snapIds",
        "_snapQ4",
        "_snapCount",
        "_snapAnchorNs",
        "_prevSnapIds",
        "_prevSnapQ4",
        "_prevSnapCount",
    )

    def __init__(self) -> None:
        self.lastEvent: Event = Event.NONE
        self.lastDeltaYawRad: float = 0.0
        self.isStabilizing: bool = False
        self.isHmdLost: bool = False
        self.recenterCount: int = 0
        self.totalShiftDeg: float = 0.0

        self._lastTickNs: int = 0
        self._hasPrev: bool = False
        self._prevPos: Vector3 = Vector3.NULL
        self._prevRot: Quaternion = Quaternion.IDENTITY
        self._prevVel: Vector3 = Vector3.NULL
        self._hasPrevVelSample: bool = False
        self._prevStepVel: Vector3 = Vector3.NULL
        self._hasPrevStepVel: bool = False

        self._prevVxVal: float = 0.0
        self._prevVyVal: float = 0.0
        self._prevVzVal: float = 0.0
        self._hasPrevVelBits: bool = False
        self._velSameAccumS: float = 0.0

        self._lastMovedNs: int = 0
        self._frozenAccumS: float = 0.0
        self._holdRemainingS: float = 0.0
        self._wasHmdLost: bool = False

        self._dtHist: list[float] = [0.0] * _DT_HIST_CAP
        self._dtScratch: list[float] = [0.0] * _DT_HIST_CAP
        self._dtHistWrite: int = 0
        self._dtHistCount: int = 0

        # Fixed-capacity IMU raw-rotation snapshot tables
        self._snapIds: list[int] = [-1] * _IMU_SNAP_CAP
        self._snapQ4: list[float] = [0.0] * (_IMU_SNAP_CAP * 4)
        self._snapCount: int = 0
        self._snapAnchorNs: int = 0

        # Older rolling anchor during omitted-velocity / bit-identical freeze streaks
        self._prevSnapIds: list[int] = [-1] * _IMU_SNAP_CAP
        self._prevSnapQ4: list[float] = [0.0] * (_IMU_SNAP_CAP * 4)
        self._prevSnapCount: int = 0

    def reset(self) -> None:
        """Reset transient tracking-loss/stall state (preserves recenter counters, ``L151-171``)."""
        self.lastEvent = Event.NONE
        self.lastDeltaYawRad = 0.0
        self.isStabilizing = False
        self.isHmdLost = False
        self._lastTickNs = 0
        self._hasPrev = False
        self._hasPrevVelSample = False
        self._hasPrevStepVel = False
        self._hasPrevVelBits = False
        self._velSameAccumS = 0.0
        self._lastMovedNs = 0
        self._frozenAccumS = 0.0
        self._holdRemainingS = 0.0
        self._wasHmdLost = False
        self._dtHistWrite = 0
        self._dtHistCount = 0
        self._snapCount = 0
        self._snapAnchorNs = 0
        self._prevSnapCount = 0

    def update(
        self,
        headTracker: Optional[Any],
        bodyTrackers: Sequence[Any],
        nowNs: Optional[int] = None,
    ) -> Event:
        """Advance recenter & outage guard one tick (``HmdRecenterGuard.kt:173-412``)."""
        now_ns = time.monotonic_ns() if nowNs is None else int(nowNs)
        self.lastEvent = Event.NONE
        self.lastDeltaYawRad = 0.0

        if self._lastTickNs == 0 or now_ns <= self._lastTickNs:
            dt_s = 0.0
        else:
            dt_s = (now_ns - self._lastTickNs) * 1e-9
        self._lastTickNs = now_ns

        # 1. Validate HMD availability, status, finite pose, and packet freshness (<= 50 ms)
        if (
            headTracker is None
            or (not headTracker.status.sendData)
            or (not headTracker.hasPosition)
            or (not headTracker.hasRotation)
        ):
            return self._enter_lost(dt_s)

        p_now = headTracker.position
        q_raw_now = headTracker.getRotation()
        if (not _is_finite_vec3(p_now)) or (not _is_finite_non_zero_quat(q_raw_now, 1e-8)):
            return self._enter_lost(dt_s)

        q_now = _canonicalize_quat(q_raw_now)
        ldt = headTracker.lastDataTickNs
        if ldt > 0 and (now_ns - ldt) * 1e-6 > MAX_HMD_AGE_MS:
            return self._enter_lost(dt_s)

        # 2. SteamVR linear dead-reckoning detector: non-zero velocity bit-identical >= 0.10 s
        has_vel = bool(headTracker.hasVelocity)
        v_now = headTracker.getVelocity() if has_vel else Vector3.NULL
        if has_vel and _is_finite_vec3(v_now):
            v_norm_sq = v_now.x * v_now.x + v_now.y * v_now.y + v_now.z * v_now.z
            if v_norm_sq > 1e-10:
                if (
                    self._hasPrevVelBits
                    and _float_bits_equal(v_now.x, self._prevVxVal)
                    and _float_bits_equal(v_now.y, self._prevVyVal)
                    and _float_bits_equal(v_now.z, self._prevVzVal)
                ):
                    self._velSameAccumS += _clamp(dt_s, 0.0, 1.0)
                else:
                    self._velSameAccumS = 0.0
                    self._prevVxVal = v_now.x
                    self._prevVyVal = v_now.y
                    self._prevVzVal = v_now.z
                    self._hasPrevVelBits = True
                if self._velSameAccumS >= VEL_SILENCE_S:
                    return self._enter_lost(dt_s)
            else:
                self._velSameAccumS = 0.0
                self._hasPrevVelBits = False
        else:
            self._velSameAccumS = 0.0
            self._hasPrevVelBits = False

        # 3. First valid frame initialization
        if not self._hasPrev:
            self._snapshot_state(p_now, q_now, has_vel, v_now, bodyTrackers, now_ns)
            self._hasPrev = True
            self._lastMovedNs = now_ns
            self._frozenAccumS = 0.0
            self._wasHmdLost = False
            self.isHmdLost = False
            self.isStabilizing = False
            return Event.NONE

        # 4. Returning from an HMD outage -> debounce 0.25 s, never compose stale jump
        if self._wasHmdLost:
            self._wasHmdLost = False
            self._frozenAccumS = 0.0
            self._holdRemainingS = RETURN_DEBOUNCE_S
            self._lastMovedNs = now_ns
            self._hasPrevStepVel = False
            self._snapshot_state(p_now, q_now, has_vel, v_now, bodyTrackers, now_ns)
            self.isHmdLost = False
            self.isStabilizing = True
            self.lastEvent = Event.GLITCH_HOLD
            return Event.GLITCH_HOLD

        # 5. Host timing stall guard (dt > 0.10 s or > 10x running median dt)
        if dt_s > HOST_STALL_DT_S:
            is_stall = True
        elif self._dtHistCount >= 5 and dt_s > STALL_MIN_DT_S:
            n_hist = self._dtHistCount
            self._dtScratch[:n_hist] = self._dtHist[:n_hist]
            dt_med = _median_in_place_small(self._dtScratch, n_hist)
            is_stall = dt_med > 0.0 and dt_s > STALL_MEDIAN_MULT * dt_med
        else:
            is_stall = False

        if is_stall:
            self._holdRemainingS = RETURN_DEBOUNCE_S
            self._frozenAccumS = 0.0
            self._lastMovedNs = now_ns
            self._hasPrevStepVel = False
            self._snapshot_state(p_now, q_now, has_vel, v_now, bodyTrackers, now_ns)
            self.isHmdLost = False
            self.isStabilizing = True
            self.lastEvent = Event.STALL_HOLD
            return Event.STALL_HOLD

        # 6. Compute single-tick deltas & capture pre-cut frozen duration BEFORE updating lastMovedNs
        pre_cut_frozen_s = max(self._frozenAccumS, (now_ns - self._lastMovedNs) * 1e-9)
        prev_pos = self._prevPos
        prev_rot = self._prevRot
        dx = p_now.x - prev_pos.x
        dy = p_now.y - prev_pos.y
        dz = p_now.z - prev_pos.z
        dp = math.sqrt(dx * dx + dy * dy + dz * dz)
        d_rot_deg = _quat_angle_deg_q(q_now, prev_rot)

        pose_changed = (
            (not _float_bits_equal(p_now.x, prev_pos.x))
            or (not _float_bits_equal(p_now.y, prev_pos.y))
            or (not _float_bits_equal(p_now.z, prev_pos.z))
            or (not _float_bits_equal(q_now.w, prev_rot.w))
            or (not _float_bits_equal(q_now.x, prev_rot.x))
            or (not _float_bits_equal(q_now.y, prev_rot.y))
            or (not _float_bits_equal(q_now.z, prev_rot.z))
        )
        if pose_changed:
            self._lastMovedNs = now_ns

        accel_jump = False
        if dt_s >= 0.004:
            if has_vel and self._hasPrevVelSample and _is_finite_vec3(v_now) and dp > ACCEL_MIN_DP_M:
                dvx = v_now.x - self._prevVel.x
                dvy = v_now.y - self._prevVel.y
                dvz = v_now.z - self._prevVel.z
                if math.sqrt(dvx * dvx + dvy * dvy + dvz * dvz) / dt_s > JUMP_ACCEL_MPS2:
                    accel_jump = True
            elif (not has_vel) and dp > ACCEL_NO_VEL_MIN_DP_M and self._hasPrevStepVel:
                svx = (dx / dt_s) - self._prevStepVel.x
                svy = (dy / dt_s) - self._prevStepVel.y
                svz = (dz / dt_s) - self._prevStepVel.z
                if math.sqrt(svx * svx + svy * svy + svz * svz) / dt_s > JUMP_ACCEL_MPS2:
                    accel_jump = True
            self._prevStepVel = Vector3(dx / dt_s, dy / dt_s, dz / dt_s)
            self._hasPrevStepVel = True

        is_jump = (dp > JUMP_POS_M) or (d_rot_deg > JUMP_ROT_DEG) or accel_jump

        if is_jump:
            self._holdRemainingS = RETURN_DEBOUNCE_S
            self._frozenAccumS = 0.0
            self._hasPrevStepVel = False
            if pre_cut_frozen_s >= PRECUT_FROZEN_S:
                # Re-don / wake after frozen HMD pose -> never compose stale yaw
                self._snapshot_state(p_now, q_now, has_vel, v_now, bodyTrackers, now_ns)
                self.isHmdLost = False
                self.isStabilizing = True
                self.lastEvent = Event.GLITCH_HOLD
                return Event.GLITCH_HOLD
            if pre_cut_frozen_s >= BIT_FREEZE_STALL_S:
                # Bit-identical HMD stream freeze >= 50 ms (e.g. SteamVR/Link stale pose) -> STALL_HOLD
                self._snapshot_state(p_now, q_now, has_vel, v_now, bodyTrackers, now_ns)
                self.isHmdLost = False
                self.isStabilizing = True
                self.lastEvent = Event.STALL_HOLD
                return Event.STALL_HOLD
            max_imu_rot_deg = self._compute_max_imu_rot_deg(bodyTrackers, now_ns)
            if (not math.isfinite(max_imu_rot_deg)) or max_imu_rot_deg >= IMU_STILL_MAX_ROT_DEG:
                # Physical body moved simultaneously OR 0 fresh matched body IMUs -> not a verified shift
                self._snapshot_state(p_now, q_now, has_vel, v_now, bodyTrackers, now_ns)
                self.isHmdLost = False
                self.isStabilizing = True
                self.lastEvent = Event.STALL_HOLD
                return Event.STALL_HOLD

            # Clean playspace recenter: apply exact vertical-only world-Y yaw shift to all active physical IMUs
            delta_yaw_rad = extractVerticalYawRad(prev_rot, q_now)
            shifted_count = 0
            for t in bodyTrackers:
                if _is_physical_body_imu(t):
                    t.resetsHandler.applyPlayspaceYawShift(delta_yaw_rad, q_now)
                    shifted_count += 1
            self.lastDeltaYawRad = delta_yaw_rad
            self.recenterCount += 1
            self.totalShiftDeg += delta_yaw_rad * _RAD_TO_DEG
            self._snapshot_state(p_now, q_now, has_vel, v_now, bodyTrackers, now_ns)
            self.isHmdLost = False
            self.isStabilizing = True
            self.lastEvent = Event.RECENTER_SHIFT
            _LOG.info(
                "[HmdRecenterGuard] Playspace recenter: dYaw=%.2f deg, dp=%.3f m, "
                "dRot=%.2f deg, shifted %d IMUs",
                delta_yaw_rad * _RAD_TO_DEG,
                dp,
                d_rot_deg,
                shifted_count,
            )
            return Event.RECENTER_SHIFT

        # 7. Normal live frame: advance running dt median and stabilization debounce timer
        if 0.0005 <= dt_s <= HOST_STALL_DT_S:
            self._dtHist[self._dtHistWrite] = dt_s
            self._dtHistWrite = (self._dtHistWrite + 1) % _DT_HIST_CAP
            if self._dtHistCount < _DT_HIST_CAP:
                self._dtHistCount += 1
        self._frozenAccumS = 0.0
        if self._holdRemainingS > 0.0:
            self._holdRemainingS = max(0.0, self._holdRemainingS - _clamp(dt_s, 0.0, HOST_STALL_DT_S))

        # Preserve a bounded 0.15..0.30 s rolling IMU anchor whenever the HMD pose is bit-identical
        # (e.g. fast 500-950 Hz server ticks or 35-49 ms wireless stalls even when velocity is present)
        # OR when velocity is omitted and HMD exhibits only micro-drift (< 0.5 mm, < 0.06 deg/frame).
        preserve_imu_anchor = (not pose_changed) or (
            (not has_vel) and (dp < MICRO_DRIFT_POS_M) and (d_rot_deg < MICRO_DRIFT_ROT_DEG)
        )
        if preserve_imu_anchor and self._snapCount > 0:
            self._prevPos = p_now
            self._prevRot = q_now
            if has_vel and _is_finite_vec3(v_now):
                self._prevVel = v_now
                self._hasPrevVelSample = True
            else:
                self._hasPrevVelSample = False
            anchor_age_s = (
                (now_ns - self._snapAnchorNs) * 1e-9
                if (self._snapAnchorNs > 0 and now_ns > self._snapAnchorNs)
                else 0.0
            )
            if anchor_age_s >= MICRO_DRIFT_ANCHOR_STEP_S:
                sc = self._snapCount
                self._prevSnapIds[:sc] = self._snapIds[:sc]
                self._prevSnapQ4[: sc * 4] = self._snapQ4[: sc * 4]
                self._prevSnapCount = sc
                self._capture_imu_snapshot(bodyTrackers, now_ns)
        else:
            self._snapshot_state(p_now, q_now, has_vel, v_now, bodyTrackers, now_ns)

        self.isHmdLost = False
        self.isStabilizing = self._holdRemainingS > 0.0
        self.lastEvent = Event.NONE
        return Event.NONE

    def _enter_lost(self, dt_s: float) -> Event:
        self._wasHmdLost = True
        self._frozenAccumS += _clamp(dt_s, 0.0, 1.0)
        self._holdRemainingS = RETURN_DEBOUNCE_S
        self._hasPrevStepVel = False
        self.isHmdLost = True
        self.isStabilizing = True
        self.lastEvent = Event.HMD_LOST
        return Event.HMD_LOST

    def _compute_max_imu_rot_deg(self, body_trackers: Sequence[Any], now_ns: int) -> float:
        max_deg = 0.0
        matched_fresh = 0
        snap_count = self._snapCount
        snap_ids = self._snapIds
        snap_q4 = self._snapQ4
        prev_snap_count = self._prevSnapCount
        prev_snap_ids = self._prevSnapIds
        prev_snap_q4 = self._prevSnapQ4

        for t in body_trackers:
            if (not _is_physical_body_imu(t)) or (not _is_fresh_imu(t, now_ns)):
                continue
            q_cur = t.getRawRotation()
            if not _is_finite_non_zero_quat(q_cur, 1e-8):
                continue
            tid = t.id
            qx, qy, qz, qw = q_cur.x, q_cur.y, q_cur.z, q_cur.w
            matched_this = False
            for j in range(snap_count):
                if snap_ids[j] == tid:
                    o = j * 4
                    ang = _quat_angle_deg_8(
                        qx, qy, qz, qw,
                        snap_q4[o], snap_q4[o + 1], snap_q4[o + 2], snap_q4[o + 3],
                    )
                    if math.isfinite(ang) and ang > max_deg:
                        max_deg = ang
                    matched_this = True
                    break
            for j in range(prev_snap_count):
                if prev_snap_ids[j] == tid:
                    o = j * 4
                    ang = _quat_angle_deg_8(
                        qx, qy, qz, qw,
                        prev_snap_q4[o], prev_snap_q4[o + 1], prev_snap_q4[o + 2], prev_snap_q4[o + 3],
                    )
                    if math.isfinite(ang) and ang > max_deg:
                        max_deg = ang
                    matched_this = True
                    break
            if matched_this:
                matched_fresh += 1

        return max_deg if matched_fresh > 0 else math.inf

    def _capture_imu_snapshot(self, body_trackers: Sequence[Any], now_ns: int) -> None:
        n = 0
        snap_ids = self._snapIds
        snap_q4 = self._snapQ4
        for t in body_trackers:
            if (not _is_physical_body_imu(t)) or (not _is_fresh_imu(t, now_ns)):
                continue
            q_raw = t.getRawRotation()
            if not _is_finite_non_zero_quat(q_raw, 1e-8):
                continue
            if n >= _IMU_SNAP_CAP:
                break
            snap_ids[n] = t.id
            o = n * 4
            snap_q4[o] = q_raw.x
            snap_q4[o + 1] = q_raw.y
            snap_q4[o + 2] = q_raw.z
            snap_q4[o + 3] = q_raw.w
            n += 1
        self._snapCount = n
        self._snapAnchorNs = now_ns

    def _snapshot_state(
        self,
        p_now: Vector3,
        q_now: Quaternion,
        has_vel: bool,
        v_now: Vector3,
        body_trackers: Sequence[Any],
        now_ns: int,
    ) -> None:
        self._prevPos = p_now
        self._prevRot = q_now
        if has_vel and _is_finite_vec3(v_now):
            self._prevVel = v_now
            self._hasPrevVelSample = True
        else:
            self._hasPrevVelSample = False
        self._prevSnapCount = 0
        self._capture_imu_snapshot(body_trackers, now_ns)


# Module-level snake_case alias
extract_vertical_yaw_rad = extractVerticalYawRad

__all__ = [
    "ACCEL_MIN_DP_M",
    "ACCEL_NO_VEL_MIN_DP_M",
    "BIT_FREEZE_STALL_S",
    "Event",
    "HOST_STALL_DT_S",
    "HmdRecenterGuard",
    "IMU_STILL_MAX_ROT_DEG",
    "JUMP_ACCEL_MPS2",
    "JUMP_POS_M",
    "JUMP_ROT_DEG",
    "MAX_HMD_AGE_MS",
    "MICRO_DRIFT_ANCHOR_STEP_S",
    "MICRO_DRIFT_POS_M",
    "MICRO_DRIFT_ROT_DEG",
    "PRECUT_FROZEN_S",
    "RETURN_DEBOUNCE_S",
    "STALL_MEDIAN_MULT",
    "STALL_MIN_DT_S",
    "VEL_SILENCE_S",
    "extractVerticalYawRad",
    "extract_vertical_yaw_rad",
]
