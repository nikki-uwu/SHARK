"""1-to-1 Python mirror of ``dev.slimevr.tracking.processor.ik.IkCaptureBuffer``.

Mirrors every class, constant, field, and method from SlimeVR-Server ``0b6adc1a4``:
- ``IkCaptureBuffer``: lazy-allocated Structure-of-Arrays (SoA) capture buffer backed
  by flat contiguous NumPy ``float64`` / ``int32`` / ``bool`` arrays with geometric
  ``1.5x`` growth up to ``maxFrames`` and in-place 2x compaction preserving even-indexed
  frames (``0, 2, 4, ...``).
- ``HandFallbackCache``: 500 ms throttled hand/controller fallback resolver preserving
  exact L/R anti-aliasing (``exclude``) parity with ``HighRateRecorder.resolveControllerTracker``.
- ``IkSkeletonCaptureHelper``: preallocated tick gating (200 Hz / 5 ms min interval,
  40 ms heartbeat, 100 ms stale threshold), timestamp tracking, hand packing, and
  scratch buffers.
- ``resolveControllerTracker`` / ``resolveFallbackController``: exact mirror of
  ``HighRateRecorder.kt`` L250-358.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from .ik_math import isFiniteNonZeroQuat, isFiniteXYZ
from ..slimevr.math_quat import Quaternion
from ..slimevr.tracker import TrackerPosition

try:
    from .ik_heading_manager import IkDefaults
except ImportError:

    class IkDefaults:  # type: ignore[no-redef]
        """Standalone fallback matching ``IkDefaults.kt`` (``0b6adc1a4``)."""

        IMU_HIP: int = 0
        IMU_WAIST: int = 1
        IMU_CHEST: int = 2
        IMU_L_THIGH: int = 3
        IMU_R_THIGH: int = 4
        IMU_L_SHIN: int = 5
        IMU_R_SHIN: int = 6
        IMU_L_UA: int = 7
        IMU_R_UA: int = 8
        NUM_IMUS: int = 9

        @staticmethod
        def isTrackerLive(t: Any) -> bool:
            return _tracker_send_data(t)

        @staticmethod
        def isExternal6DofOptical(t: Any) -> bool:
            return t is not None and bool(getattr(t, "isExternal6DofOpticalFlag", False))

        @staticmethod
        def isPhysicalBodyImuBase(t: Any) -> bool:
            return t is not None and bool(getattr(t, "isPhysicalBodyImuBaseFlag", False))

        @staticmethod
        def isPhysicalImuWithAccel(t: Any) -> bool:
            return t is not None and bool(getattr(t, "isPhysicalImuWithAccelFlag", False))

        @staticmethod
        def softPacketAgeMs(tracker: Any) -> float:
            if tracker is None:
                return 20.0
            fn = getattr(tracker, "softPacketAgeMs", None)
            if callable(fn):
                return float(fn())
            return 20.0

        @staticmethod
        def hardPacketAgeMs(tracker: Any) -> float:
            if tracker is None:
                return 50.0
            fn = getattr(tracker, "hardPacketAgeMs", None)
            if callable(fn):
                return float(fn())
            return 50.0


# ---------------------------------------------------------------------------
# Internal helpers for Tracker / HumanSkeleton / HighRateRecorder interop
# ---------------------------------------------------------------------------

_LONG_MAX_VALUE: int = (1 << 63) - 1

_NON_CONTROLLER_TOKENS: tuple[str, ...] = (
    "foot",
    "knee",
    "waist",
    "hip",
    "chest",
    "elbow",
    "shoulder",
    "ankle",
    "shin",
    "thigh",
    "pelvis",
    "back",
)
_TRACKER_PUCK_TOKENS: tuple[str, ...] = (
    "vive_tracker",
    "vive tracker",
    "tundra",
    "lhr-",
)
_CONTROLLER_ALLOW_TOKENS: tuple[str, ...] = (
    "controller",
    "ctrl",
    "hand",
    "knuckles",
    "touch",
    "wand",
    "quest",
    "index",
    "roy",
    "oculus",
    "pico",
)


def _contains_any_token(text: str, tokens: tuple[str, ...]) -> bool:
    if not text:
        return False
    low = text.lower()
    for tok in tokens:
        if tok in low:
            return True
    return False


def _tracker_send_data(t: Any) -> bool:
    if t is None:
        return False
    st = getattr(t, "status", None)
    if st is None:
        return False
    sd = getattr(st, "sendData", None)
    if sd is not None:
        return bool(sd)
    if isinstance(st, str):
        return st.upper() in ("OK", "BUSY")
    return False


def _tracker_has_position(t: Any) -> bool:
    val = getattr(t, "hasPosition", None)
    if val is not None:
        return bool(val)
    return bool(getattr(t, "has_position", False))


def _tracker_has_rotation(t: Any) -> bool:
    val = getattr(t, "hasRotation", None)
    if val is not None:
        return bool(val)
    return bool(getattr(t, "has_rotation", False))


def _tracker_is_hmd(t: Any) -> bool:
    val = getattr(t, "isHmd", None)
    if val is not None:
        return bool(val)
    return bool(getattr(t, "is_hmd", False))


def _tracker_is_internal(t: Any) -> bool:
    return bool(getattr(t, "isInternal", False))


def _tracker_last_data_tick_ns(t: Any) -> int:
    if t is None:
        return 0
    val = getattr(t, "lastDataTickNs", None)
    if val is not None:
        return int(val)
    val2 = getattr(t, "last_data_tick_ns", None)
    return int(val2) if val2 is not None else 0


def _tracker_get_rotation(t: Any) -> Quaternion:
    fn = getattr(t, "getRotation", None)
    if callable(fn):
        return fn()
    fn2 = getattr(t, "get_rotation", None)
    if callable(fn2):
        return fn2()
    return getattr(t, "rotation", Quaternion.IDENTITY)


def _tracker_get_raw_rotation(t: Any) -> Quaternion:
    fn = getattr(t, "getRawRotation", None)
    if callable(fn):
        return fn()
    fn2 = getattr(t, "get_raw_rotation", None)
    if callable(fn2):
        return fn2()
    return getattr(t, "rotation", Quaternion.IDENTITY)


def _tracker_get_acceleration(t: Any) -> Any:
    fn = getattr(t, "getAcceleration", None)
    if callable(fn):
        return fn()
    fn2 = getattr(t, "get_acceleration", None)
    if callable(fn2):
        return fn2()
    return getattr(t, "acceleration", None)


def _tracker_position_resolved(t: Any) -> Optional[TrackerPosition]:
    if hasattr(t, "trackerPosition"):
        return t.trackerPosition
    role = getattr(t, "position_role", None)
    if isinstance(role, str) and role:
        return getattr(TrackerPosition, role, None)
    return None


def _is_steamvr_device(t: Any) -> bool:
    dev = getattr(t, "device", None)
    if dev is None:
        return False
    origin = getattr(dev, "origin", None)
    if origin is None:
        return False
    if origin == "STEAMVR":
        return True
    return getattr(origin, "name", None) == "STEAMVR"


def _get_fallback_trackers_override(skeleton: Any) -> Optional[Sequence[Any]]:
    hrr = getattr(skeleton, "highRateRecorder", None)
    if hrr is None:
        hrr = getattr(skeleton, "high_rate_recorder", None)
    if hrr is None:
        return None
    fb = getattr(hrr, "fallbackTrackersOverride", None)
    if fb is None:
        fb = getattr(hrr, "fallback_trackers_override", None)
    return fb


def _get_server_all_trackers(skeleton: Any) -> Optional[Sequence[Any]]:
    hpm = getattr(skeleton, "humanPoseManager", None)
    if hpm is None:
        hpm = getattr(skeleton, "human_pose_manager", None)
    if hpm is None:
        return None
    srv = getattr(hpm, "server", None)
    if srv is None:
        return None
    all_t = getattr(srv, "allTrackers", None)
    if all_t is None:
        all_t = getattr(srv, "all_trackers", None)
    return all_t


def _copy_of(arr: Optional[np.ndarray], new_len: int) -> Optional[np.ndarray]:
    """Mirror Kotlin ``Array.copyOf(newLen)`` (copy prefix, zero-fill tail)."""
    if arr is None:
        return None
    out = np.zeros(new_len, dtype=arr.dtype)
    n_copy = min(arr.size, new_len)
    if n_copy > 0:
        out[:n_copy] = arr[:n_copy]
    return out


def _compact_1d_inplace(arr: Optional[np.ndarray], new_count: int) -> None:
    if arr is None or new_count <= 1:
        return
    arr[:new_count] = arr[0 : new_count * 2 : 2]


def _compact_stride_inplace(arr: Optional[np.ndarray], stride: int, new_count: int) -> None:
    if arr is None or new_count <= 1:
        return
    if stride == 1:
        arr[:new_count] = arr[0 : new_count * 2 : 2]
        return
    view = arr.reshape(-1, stride)
    view[:new_count] = view[0 : new_count * 2 : 2]


def _as_flat_f64(src: Any) -> np.ndarray:
    if isinstance(src, np.ndarray) and src.ndim == 1:
        return src
    return np.asarray(src, dtype=np.float64).ravel()


# ---------------------------------------------------------------------------
# Controller fallback resolution (mirror of HighRateRecorder.kt L250-358)
# ---------------------------------------------------------------------------


def resolveFallbackController(
    wantLeft: bool,
    allTrackers: Optional[Sequence[Any]],
    exclude: Optional[Any] = None,
) -> Optional[Any]:
    """Resolve an unassigned L/R controller tracker from ``allTrackers``.

    Exact 1-to-1 mirror of ``HighRateRecorder.resolveFallbackController``
    (``HighRateRecorder.kt`` L307-357), preserving SteamVR preference,
    non-controller / tracker-puck filtering, and ``exclude`` identity check.
    """
    if allTrackers is None:
        return None
    target_pos = TrackerPosition.LEFT_HAND if wantLeft else TrackerPosition.RIGHT_HAND
    side_token = "left" if wantLeft else "right"
    short_token = "handl" if wantLeft else "handr"
    other_token = "right" if wantLeft else "left"
    other_short = "handr" if wantLeft else "handl"

    first_matched_non_steam: Optional[Any] = None
    first_pos_only_steam: Optional[Any] = None

    for t in allTrackers:
        if (
            t is None
            or t is exclude
            or _tracker_is_internal(t)
            or _tracker_is_hmd(t)
            or (not _tracker_has_position(t))
            or (not _tracker_send_data(t))
        ):
            continue
        pos = _tracker_position_resolved(t)
        if pos is not None and pos != target_pos:
            continue
        is_steam = _is_steamvr_device(t)
        n = str(getattr(t, "name", "") or "")
        d = str(getattr(t, "displayName", "") or "")
        if _contains_any_token(n, _NON_CONTROLLER_TOKENS) or _contains_any_token(
            d, _NON_CONTROLLER_TOKENS
        ):
            continue
        has_ctrl_token = _contains_any_token(n, _CONTROLLER_ALLOW_TOKENS) or _contains_any_token(
            d, _CONTROLLER_ALLOW_TOKENS
        )
        if (not has_ctrl_token) and (
            _contains_any_token(n, _TRACKER_PUCK_TOKENS)
            or _contains_any_token(d, _TRACKER_PUCK_TOKENS)
        ):
            continue
        if pos != target_pos and not has_ctrl_token:
            continue

        n_low = n.lower()
        d_low = d.lower()
        matches_other = (
            (other_token in n_low)
            or (other_token in d_low)
            or (other_short in n_low)
            or (other_short in d_low)
        )
        matches_side = (not matches_other) and (
            (side_token in n_low)
            or (side_token in d_low)
            or (short_token in n_low)
            or (short_token in d_low)
        )
        if matches_side:
            if is_steam:
                return t
            if first_matched_non_steam is None:
                first_matched_non_steam = t
        elif pos == target_pos:
            if is_steam and first_pos_only_steam is None:
                first_pos_only_steam = t
            if (not is_steam) and first_matched_non_steam is None:
                first_matched_non_steam = t

    return first_pos_only_steam if first_pos_only_steam is not None else first_matched_non_steam


def resolveControllerTracker(
    skeleton: Any,
    wantLeft: bool,
    exclude: Optional[Any] = None,
    allTrackersOverride: Optional[Sequence[Any]] = None,
) -> Optional[Any]:
    """Resolve L/R hand controller tracker for ``skeleton``.

    Exact 1-to-1 mirror of ``HighRateRecorder.resolveControllerTracker``
    (``HighRateRecorder.kt`` L292-304).
    """
    assigned = (
        getattr(skeleton, "leftHandTracker", None)
        if wantLeft
        else getattr(skeleton, "rightHandTracker", None)
    )
    if (
        assigned is not None
        and assigned is not exclude
        and _tracker_has_position(assigned)
        and _tracker_send_data(assigned)
    ):
        return assigned
    all_trackers = allTrackersOverride
    if all_trackers is None:
        all_trackers = _get_fallback_trackers_override(skeleton)
    if all_trackers is None:
        all_trackers = _get_server_all_trackers(skeleton)
    return resolveFallbackController(
        wantLeft=wantLeft,
        allTrackers=all_trackers,
        exclude=exclude,
    )


resolve_fallback_controller = resolveFallbackController
resolve_controller_tracker = resolveControllerTracker


# ---------------------------------------------------------------------------
# IkCaptureBuffer (mirror of IkCaptureBuffer.kt L14-317)
# ---------------------------------------------------------------------------


class IkCaptureBuffer:
    """Lazy-allocated SoA capture buffer for 160-200 Hz IK calibration.

    Allocates zero NumPy buffers while idle and grows geometrically (1.5x)
    up to ``maxFrames``. All numeric SoA buffers are flat 1D NumPy arrays
    (``float64``, ``int32``, ``bool``) matching ``IkCaptureBuffer.kt`` layout.
    """

    DEFAULT_INITIAL_CAP: int = 2048
    DEFAULT_MAX_FRAMES: int = 24_000

    __slots__ = (
        "kSlots",
        "useBitmasks",
        "trackFreshMask",
        "includeHandRotAndReset",
        "initialCap",
        "maxFrames",
        "count",
        "capacity",
        "kAlloc",
        "tSec",
        "hmdPos",
        "hmdRot",
        "connMask",
        "freshMask",
        "connPerSlot",
        "freshPerSlot",
        "qRaw",
        "aRaw",
        "hasHandL",
        "handPosL",
        "hasHandR",
        "handPosR",
        "hasHandRotL",
        "handRotL",
        "handNeedResetL",
        "hasHandRotR",
        "handRotR",
        "handNeedResetR",
    )

    def __init__(
        self,
        kSlots: int = IkDefaults.NUM_IMUS,
        useBitmasks: bool = True,
        trackFreshMask: bool = True,
        includeHandRotAndReset: bool = True,
        initialCap: int = DEFAULT_INITIAL_CAP,
        maxFrames: int = DEFAULT_MAX_FRAMES,
    ) -> None:
        self.kSlots: int = int(kSlots)
        self.useBitmasks: bool = bool(useBitmasks)
        self.trackFreshMask: bool = bool(trackFreshMask)
        self.includeHandRotAndReset: bool = bool(includeHandRotAndReset)
        self.initialCap: int = int(initialCap)
        self.maxFrames: int = int(maxFrames)

        self.count: int = 0
        self.capacity: int = 0
        self.kAlloc: int = max(1, self.kSlots)

        self.tSec: Optional[np.ndarray] = None
        self.hmdPos: Optional[np.ndarray] = None
        self.hmdRot: Optional[np.ndarray] = None
        self.connMask: Optional[np.ndarray] = None
        self.freshMask: Optional[np.ndarray] = None
        self.connPerSlot: Optional[np.ndarray] = None
        self.freshPerSlot: Optional[np.ndarray] = None
        self.qRaw: Optional[np.ndarray] = None
        self.aRaw: Optional[np.ndarray] = None
        self.hasHandL: Optional[np.ndarray] = None
        self.handPosL: Optional[np.ndarray] = None
        self.hasHandR: Optional[np.ndarray] = None
        self.handPosR: Optional[np.ndarray] = None
        self.hasHandRotL: Optional[np.ndarray] = None
        self.handRotL: Optional[np.ndarray] = None
        self.handNeedResetL: Optional[np.ndarray] = None
        self.hasHandRotR: Optional[np.ndarray] = None
        self.handRotR: Optional[np.ndarray] = None
        self.handNeedResetR: Optional[np.ndarray] = None

    def ensureAllocated(self) -> None:
        """Lazily allocate initial SoA NumPy buffers (``IkCaptureBuffer.kt`` L71-99)."""
        if self.tSec is not None:
            return
        cap = min(max(1, self.maxFrames), max(1, self.initialCap))
        k_alloc = self.kAlloc
        self.capacity = cap
        self.tSec = np.zeros(cap, dtype=np.float64)
        self.hmdPos = np.zeros(cap * 3, dtype=np.float64)
        self.hmdRot = np.zeros(cap * 4, dtype=np.float64)
        if self.useBitmasks:
            self.connMask = np.zeros(cap, dtype=np.int32)
            if self.trackFreshMask:
                self.freshMask = np.zeros(cap, dtype=np.int32)
        else:
            self.connPerSlot = np.zeros(cap * k_alloc, dtype=np.bool_)
            if self.trackFreshMask:
                self.freshPerSlot = np.zeros(cap * k_alloc, dtype=np.bool_)
        self.qRaw = np.zeros(cap * k_alloc * 4, dtype=np.float64)
        self.aRaw = np.zeros(cap * k_alloc * 3, dtype=np.float64)
        self.hasHandL = np.zeros(cap, dtype=np.bool_)
        self.handPosL = np.zeros(cap * 3, dtype=np.float64)
        self.hasHandR = np.zeros(cap, dtype=np.bool_)
        self.handPosR = np.zeros(cap * 3, dtype=np.float64)
        if self.includeHandRotAndReset:
            self.hasHandRotL = np.zeros(cap, dtype=np.bool_)
            self.handRotL = np.zeros(cap * 4, dtype=np.float64)
            self.handNeedResetL = np.zeros(cap, dtype=np.bool_)
            self.hasHandRotR = np.zeros(cap, dtype=np.bool_)
            self.handRotR = np.zeros(cap * 4, dtype=np.float64)
            self.handNeedResetR = np.zeros(cap, dtype=np.bool_)

    def ensureCapacity(self, needed: int) -> bool:
        """Grow SoA buffers geometrically (1.5x) up to ``maxFrames`` (L101-132)."""
        needed_i = int(needed)
        if needed_i <= self.capacity:
            return True
        if self.capacity >= self.maxFrames or needed_i > self.maxFrames:
            return False
        if self.tSec is None:
            self.ensureAllocated()
            if needed_i <= self.capacity:
                return True
        grown = self.capacity + max(self.initialCap, self.capacity // 2)
        new_cap = min(self.maxFrames, max(needed_i, grown))
        if new_cap <= self.capacity:
            return False
        k_alloc = self.kAlloc
        self.tSec = _copy_of(self.tSec, new_cap)
        self.hmdPos = _copy_of(self.hmdPos, new_cap * 3)
        self.hmdRot = _copy_of(self.hmdRot, new_cap * 4)
        self.connMask = _copy_of(self.connMask, new_cap)
        self.freshMask = _copy_of(self.freshMask, new_cap)
        self.connPerSlot = _copy_of(self.connPerSlot, new_cap * k_alloc)
        self.freshPerSlot = _copy_of(self.freshPerSlot, new_cap * k_alloc)
        self.qRaw = _copy_of(self.qRaw, new_cap * k_alloc * 4)
        self.aRaw = _copy_of(self.aRaw, new_cap * k_alloc * 3)
        self.hasHandL = _copy_of(self.hasHandL, new_cap)
        self.handPosL = _copy_of(self.handPosL, new_cap * 3)
        self.hasHandR = _copy_of(self.hasHandR, new_cap)
        self.handPosR = _copy_of(self.handPosR, new_cap * 3)
        self.hasHandRotL = _copy_of(self.hasHandRotL, new_cap)
        self.handRotL = _copy_of(self.handRotL, new_cap * 4)
        self.handNeedResetL = _copy_of(self.handNeedResetL, new_cap)
        self.hasHandRotR = _copy_of(self.hasHandRotR, new_cap)
        self.handRotR = _copy_of(self.handRotR, new_cap * 4)
        self.handNeedResetR = _copy_of(self.handNeedResetR, new_cap)
        self.capacity = new_cap
        return True

    def release(self) -> None:
        """Release all SoA arrays and reset count/capacity to 0 (L134-156)."""
        self.count = 0
        self.capacity = 0
        self.tSec = None
        self.hmdPos = None
        self.hmdRot = None
        self.connMask = None
        self.freshMask = None
        self.connPerSlot = None
        self.freshPerSlot = None
        self.qRaw = None
        self.aRaw = None
        self.hasHandL = None
        self.handPosL = None
        self.hasHandR = None
        self.handPosR = None
        self.hasHandRotL = None
        self.handRotL = None
        self.handNeedResetL = None
        self.hasHandRotR = None
        self.handRotR = None
        self.handNeedResetR = None

    def _prepare_append_index(self) -> int:
        idx = self.count
        if idx >= self.maxFrames:
            return -1
        self.ensureAllocated()
        if idx >= self.capacity and not self.ensureCapacity(idx + 1):
            return -1
        return idx

    def _prepare_bitmask_index(self, cMask: int, fMask: int) -> int:
        if not self.useBitmasks:
            raise RuntimeError("appendBitmask requires useBitmasks=true")
        idx = self._prepare_append_index()
        if idx < 0:
            return -1
        assert self.connMask is not None
        self.connMask[idx] = int(cMask)
        if self.freshMask is not None:
            self.freshMask[idx] = int(fMask)
        return idx

    def _write_common_frame(
        self,
        idx: int,
        t: float,
        hPos3: Any,
        hRot4: Any,
        qRawFlat: Any,
        aRawFlat: Any,
        hasL: bool,
        hPosL3: Any,
        hasR: bool,
        hPosR3: Any,
    ) -> None:
        assert self.tSec is not None
        assert self.hmdPos is not None
        assert self.hmdRot is not None
        assert self.qRaw is not None
        assert self.aRaw is not None
        assert self.hasHandL is not None
        assert self.handPosL is not None
        assert self.hasHandR is not None
        assert self.handPosR is not None

        self.tSec[idx] = float(t)
        o3 = idx * 3
        o4 = idx * 4
        self.hmdPos[o3 : o3 + 3] = hPos3[:3]
        self.hmdRot[o4 : o4 + 4] = hRot4[:4]

        k_alloc = self.kAlloc
        q_src = _as_flat_f64(qRawFlat)
        q_copy = min(k_alloc * 4, q_src.size)
        if q_copy > 0:
            qo = idx * k_alloc * 4
            self.qRaw[qo : qo + q_copy] = q_src[:q_copy]

        a_src = _as_flat_f64(aRawFlat)
        a_copy = min(k_alloc * 3, a_src.size)
        if a_copy > 0:
            ao = idx * k_alloc * 3
            self.aRaw[ao : ao + a_copy] = a_src[:a_copy]

        self.hasHandL[idx] = bool(hasL)
        self.handPosL[o3 : o3 + 3] = hPosL3[:3]
        self.hasHandR[idx] = bool(hasR)
        self.handPosR[o3 : o3 + 3] = hPosR3[:3]

    @staticmethod
    def _write_quat4_or_identity(dst: np.ndarray, dst_off: int, src4: Optional[Any]) -> None:
        if src4 is not None:
            dst[dst_off : dst_off + 4] = src4[:4]
        else:
            dst[dst_off + 0] = 0.0
            dst[dst_off + 1] = 0.0
            dst[dst_off + 2] = 0.0
            dst[dst_off + 3] = 1.0

    def _write_hand_rot_and_reset(
        self,
        idx: int,
        hasRotL: bool,
        hRotL4: Optional[Any],
        needRstL: bool,
        hasRotR: bool,
        hRotR4: Optional[Any],
        needRstR: bool,
    ) -> None:
        if not self.includeHandRotAndReset:
            return
        assert self.hasHandRotL is not None
        assert self.handRotL is not None
        assert self.handNeedResetL is not None
        assert self.hasHandRotR is not None
        assert self.handRotR is not None
        assert self.handNeedResetR is not None

        o4 = idx * 4
        self.hasHandRotL[idx] = bool(hasRotL)
        self._write_quat4_or_identity(self.handRotL, o4, hRotL4)
        self.handNeedResetL[idx] = bool(needRstL)
        self.hasHandRotR[idx] = bool(hasRotR)
        self._write_quat4_or_identity(self.handRotR, o4, hRotR4)
        self.handNeedResetR[idx] = bool(needRstR)

    def appendFromHelper(
        self,
        t: float,
        helper: IkSkeletonCaptureHelper,
        cMask: int,
        fMask: int,
        hmL: int,
        hmR: int,
    ) -> None:
        """Append one frame directly from ``IkSkeletonCaptureHelper`` scratch buffers (L210-242)."""
        idx = self._prepare_append_index()
        if idx < 0:
            return
        if self.useBitmasks:
            assert self.connMask is not None
            self.connMask[idx] = int(cMask)
            if self.freshMask is not None:
                self.freshMask[idx] = int(fMask)
        else:
            assert self.connPerSlot is not None
            k_alloc = self.kAlloc
            s_conn = helper.scratchConn
            conn_copy = min(k_alloc, s_conn.size)
            if conn_copy > 0:
                co = idx * k_alloc
                self.connPerSlot[co : co + conn_copy] = s_conn[:conn_copy]
            if self.freshPerSlot is not None:
                s_fresh = helper.scratchFresh
                fresh_copy = min(k_alloc, s_fresh.size)
                if fresh_copy > 0:
                    fo = idx * k_alloc
                    self.freshPerSlot[fo : fo + fresh_copy] = s_fresh[:fresh_copy]

        self._write_common_frame(
            idx,
            t,
            helper.scratchHmdPos3,
            helper.scratchHmdRot4,
            helper.scratchQRaw,
            helper.scratchARaw,
            (hmL & IkSkeletonCaptureHelper.HAND_BIT_POS) != 0,
            helper.scratchHandPosL3,
            (hmR & IkSkeletonCaptureHelper.HAND_BIT_POS) != 0,
            helper.scratchHandPosR3,
        )
        self._write_hand_rot_and_reset(
            idx,
            (hmL & IkSkeletonCaptureHelper.HAND_BIT_ROT) != 0,
            helper.scratchHandRotL4,
            (hmL & IkSkeletonCaptureHelper.HAND_BIT_NEED_RESET) != 0,
            (hmR & IkSkeletonCaptureHelper.HAND_BIT_ROT) != 0,
            helper.scratchHandRotR4,
            (hmR & IkSkeletonCaptureHelper.HAND_BIT_NEED_RESET) != 0,
        )
        self.count = idx + 1

    def appendBitmask(self, *args: Any, **kwargs: Any) -> None:
        """Append one bitmask frame matching both Kotlin ``appendBitmask`` overloads (L244-258).

        Overload 1 (10 args):
            ``(t, cMask, hPos3, hRot4, qRawFlat, aRawFlat, hasL, hPosL3, hasR, hPosR3)``
        Overload 2 (17 args):
            ``(t, cMask, fMask, hPos3, hRot4, qRawFlat, aRawFlat, hasL, hPosL3, hasRotL,
               hRotL4, needRstL, hasR, hPosR3, hasRotR, hRotR4, needRstR)``
        """
        if not kwargs:
            n_args = len(args)
            if n_args == 10:
                (
                    t,
                    c_mask,
                    h_pos3,
                    h_rot4,
                    q_raw_flat,
                    a_raw_flat,
                    has_l,
                    h_pos_l3,
                    has_r,
                    h_pos_r3,
                ) = args
                idx = self._prepare_bitmask_index(c_mask, c_mask)
                if idx < 0:
                    return
                self._write_common_frame(
                    idx,
                    t,
                    h_pos3,
                    h_rot4,
                    q_raw_flat,
                    a_raw_flat,
                    has_l,
                    h_pos_l3,
                    has_r,
                    h_pos_r3,
                )
                self._write_hand_rot_and_reset(
                    idx, False, None, not bool(has_l), False, None, not bool(has_r)
                )
                self.count = idx + 1
                return
            if n_args == 17:
                (
                    t,
                    c_mask,
                    f_mask,
                    h_pos3,
                    h_rot4,
                    q_raw_flat,
                    a_raw_flat,
                    has_l,
                    h_pos_l3,
                    has_rot_l,
                    h_rot_l4,
                    need_rst_l,
                    has_r,
                    h_pos_r3,
                    has_rot_r,
                    h_rot_r4,
                    need_rst_r,
                ) = args
                idx = self._prepare_bitmask_index(c_mask, f_mask)
                if idx < 0:
                    return
                self._write_common_frame(
                    idx,
                    t,
                    h_pos3,
                    h_rot4,
                    q_raw_flat,
                    a_raw_flat,
                    has_l,
                    h_pos_l3,
                    has_r,
                    h_pos_r3,
                )
                self._write_hand_rot_and_reset(
                    idx,
                    has_rot_l,
                    h_rot_l4,
                    need_rst_l,
                    has_rot_r,
                    h_rot_r4,
                    need_rst_r,
                )
                self.count = idx + 1
                return

        # Keyword / mixed dispatch matching both Kotlin overload parameter names
        has_fmask_pos = len(args) >= 3 and isinstance(args[2], (int, np.integer)) and not isinstance(args[2], bool)
        if has_fmask_pos or ("fMask" in kwargs) or ("hasRotL" in kwargs) or ("hRotL4" in kwargs):
            names = (
                "t",
                "cMask",
                "fMask",
                "hPos3",
                "hRot4",
                "qRawFlat",
                "aRawFlat",
                "hasL",
                "hPosL3",
                "hasRotL",
                "hRotL4",
                "needRstL",
                "hasR",
                "hPosR3",
                "hasRotR",
                "hRotR4",
                "needRstR",
            )
            bound = dict(zip(names, args))
            bound.update(kwargs)
            t = bound["t"]
            c_mask = bound["cMask"]
            f_mask = bound.get("fMask", c_mask)
            has_l = bool(bound["hasL"])
            has_r = bool(bound["hasR"])
            idx = self._prepare_bitmask_index(c_mask, f_mask)
            if idx < 0:
                return
            self._write_common_frame(
                idx,
                t,
                bound["hPos3"],
                bound["hRot4"],
                bound["qRawFlat"],
                bound["aRawFlat"],
                has_l,
                bound["hPosL3"],
                has_r,
                bound["hPosR3"],
            )
            self._write_hand_rot_and_reset(
                idx,
                bool(bound.get("hasRotL", False)),
                bound.get("hRotL4", None),
                bool(bound.get("needRstL", not has_l)),
                bool(bound.get("hasRotR", False)),
                bound.get("hRotR4", None),
                bool(bound.get("needRstR", not has_r)),
            )
            self.count = idx + 1
            return

        names_short = (
            "t",
            "cMask",
            "hPos3",
            "hRot4",
            "qRawFlat",
            "aRawFlat",
            "hasL",
            "hPosL3",
            "hasR",
            "hPosR3",
        )
        bound = dict(zip(names_short, args))
        bound.update(kwargs)
        if len(bound) < 10:
            raise TypeError(
                "appendBitmask expects 10 args (short overload) or 17 args (full overload)"
            )
        t = bound["t"]
        c_mask = bound["cMask"]
        has_l = bool(bound["hasL"])
        has_r = bool(bound["hasR"])
        idx = self._prepare_bitmask_index(c_mask, c_mask)
        if idx < 0:
            return
        self._write_common_frame(
            idx,
            t,
            bound["hPos3"],
            bound["hRot4"],
            bound["qRawFlat"],
            bound["aRawFlat"],
            has_l,
            bound["hPosL3"],
            has_r,
            bound["hPosR3"],
        )
        self._write_hand_rot_and_reset(idx, False, None, not has_l, False, None, not has_r)
        self.count = idx + 1

    def appendFrame(
        self,
        t: float,
        hPos3: Any,
        hRot4: Any,
        qRawFlat: Any,
        aRawFlat: Any,
        *,
        cMask: int = 0,
        fMask: Optional[int] = None,
        connPerSlot: Optional[Any] = None,
        freshPerSlot: Optional[Any] = None,
        hasL: bool = False,
        hPosL3: Optional[Any] = None,
        hasRotL: bool = False,
        hRotL4: Optional[Any] = None,
        needRstL: Optional[bool] = None,
        hasR: bool = False,
        hPosR3: Optional[Any] = None,
        hasRotR: bool = False,
        hRotR4: Optional[Any] = None,
        needRstR: Optional[bool] = None,
    ) -> int:
        """Convenience unified frame-append supporting both bitmask and per-slot buffers.

        Returns the written frame index, or ``-1`` if the buffer is at ``maxFrames``.
        """
        idx = self._prepare_append_index()
        if idx < 0:
            return -1
        if self.useBitmasks:
            assert self.connMask is not None
            self.connMask[idx] = int(cMask)
            if self.freshMask is not None:
                self.freshMask[idx] = int(cMask if fMask is None else fMask)
        else:
            assert self.connPerSlot is not None
            k_alloc = self.kAlloc
            if connPerSlot is not None:
                c_arr = np.asarray(connPerSlot, dtype=np.bool_).ravel()
                n_c = min(k_alloc, c_arr.size)
                if n_c > 0:
                    co = idx * k_alloc
                    self.connPerSlot[co : co + n_c] = c_arr[:n_c]
            if self.freshPerSlot is not None and freshPerSlot is not None:
                f_arr = np.asarray(freshPerSlot, dtype=np.bool_).ravel()
                n_f = min(k_alloc, f_arr.size)
                if n_f > 0:
                    fo = idx * k_alloc
                    self.freshPerSlot[fo : fo + n_f] = f_arr[:n_f]

        zero3 = (0.0, 0.0, 0.0)
        self._write_common_frame(
            idx,
            t,
            hPos3,
            hRot4,
            qRawFlat,
            aRawFlat,
            hasL,
            zero3 if hPosL3 is None else hPosL3,
            hasR,
            zero3 if hPosR3 is None else hPosR3,
        )
        self._write_hand_rot_and_reset(
            idx,
            hasRotL,
            hRotL4,
            (not hasL) if needRstL is None else bool(needRstL),
            hasRotR,
            hRotR4,
            (not hasR) if needRstR is None else bool(needRstR),
        )
        self.count = idx + 1
        return idx

    def compactHalfInPlace(self) -> int:
        """In-place 2x compaction keeping even-indexed frames ``0, 2, 4, ...`` (L264-288)."""
        if self.count <= 1:
            return self.count
        new_count = (self.count + 1) // 2
        k_alloc = self.kAlloc
        _compact_1d_inplace(self.tSec, new_count)
        _compact_stride_inplace(self.hmdPos, 3, new_count)
        _compact_stride_inplace(self.hmdRot, 4, new_count)
        _compact_1d_inplace(self.connMask, new_count)
        _compact_1d_inplace(self.freshMask, new_count)
        _compact_stride_inplace(self.connPerSlot, k_alloc, new_count)
        _compact_stride_inplace(self.freshPerSlot, k_alloc, new_count)
        _compact_stride_inplace(self.qRaw, k_alloc * 4, new_count)
        _compact_stride_inplace(self.aRaw, k_alloc * 3, new_count)
        _compact_1d_inplace(self.hasHandL, new_count)
        _compact_stride_inplace(self.handPosL, 3, new_count)
        _compact_1d_inplace(self.hasHandR, new_count)
        _compact_stride_inplace(self.handPosR, 3, new_count)
        _compact_1d_inplace(self.hasHandRotL, new_count)
        _compact_stride_inplace(self.handRotL, 4, new_count)
        _compact_1d_inplace(self.handNeedResetL, new_count)
        _compact_1d_inplace(self.hasHandRotR, new_count)
        _compact_stride_inplace(self.handRotR, 4, new_count)
        _compact_1d_inplace(self.handNeedResetR, new_count)
        self.count = new_count
        return new_count

    # Snake-case aliases
    ensure_allocated = ensureAllocated
    ensure_capacity = ensureCapacity
    append_from_helper = appendFromHelper
    append_bitmask = appendBitmask
    append_frame = appendFrame
    compact_half_in_place = compactHalfInPlace


# ---------------------------------------------------------------------------
# HandFallbackCache (mirror of IkCaptureBuffer.kt L320-367)
# ---------------------------------------------------------------------------


class HandFallbackCache:
    """Zero-allocation hand/controller fallback resolver shared across 200 Hz IK loops."""

    FALLBACK_LOOKUP_INTERVAL_NS: int = 500_000_000

    __slots__ = (
        "_cachedFallbackL",
        "_cachedFallbackR",
        "_lastCtrlLookupNs",
        "_hasCtrlLookup",
        "resolvedL",
        "resolvedR",
    )

    def __init__(self) -> None:
        self._cachedFallbackL: Optional[Any] = None
        self._cachedFallbackR: Optional[Any] = None
        self._lastCtrlLookupNs: int = 0
        self._hasCtrlLookup: bool = False
        self.resolvedL: Optional[Any] = None
        self.resolvedR: Optional[Any] = None

    def clear(self) -> None:
        """Reset all cached fallback trackers and lookup timestamps (L334-341)."""
        self._cachedFallbackL = None
        self._cachedFallbackR = None
        self._lastCtrlLookupNs = 0
        self._hasCtrlLookup = False
        self.resolvedL = None
        self.resolvedR = None

    def resolve(self, skeleton: Any, nowNs: int) -> None:
        """Resolve L/R hand trackers with 500 ms throttling and L/R anti-aliasing (L343-366)."""
        l_hand = getattr(skeleton, "leftHandTracker", None)
        r_hand = getattr(skeleton, "rightHandTracker", None)
        if l_hand is None or r_hand is None:
            fb_list = _get_fallback_trackers_override(skeleton)
            if fb_list is not None:
                if l_hand is None:
                    l_hand = resolveControllerTracker(
                        skeleton,
                        wantLeft=True,
                        exclude=r_hand,
                        allTrackersOverride=fb_list,
                    )
                if r_hand is None:
                    r_hand = resolveControllerTracker(
                        skeleton,
                        wantLeft=False,
                        exclude=l_hand,
                        allTrackersOverride=fb_list,
                    )
            else:
                if not _tracker_send_data(self._cachedFallbackL):
                    self._cachedFallbackL = None
                if not _tracker_send_data(self._cachedFallbackR):
                    self._cachedFallbackR = None
                now_i = int(nowNs)
                if (not self._hasCtrlLookup) or (
                    (now_i - self._lastCtrlLookupNs) >= self.FALLBACK_LOOKUP_INTERVAL_NS
                ):
                    self._lastCtrlLookupNs = now_i
                    self._hasCtrlLookup = True
                    if l_hand is None:
                        self._cachedFallbackL = resolveControllerTracker(
                            skeleton,
                            wantLeft=True,
                            exclude=r_hand,
                        )
                    if r_hand is None:
                        excl = l_hand if l_hand is not None else self._cachedFallbackL
                        self._cachedFallbackR = resolveControllerTracker(
                            skeleton,
                            wantLeft=False,
                            exclude=excl,
                        )
                if l_hand is None:
                    l_hand = self._cachedFallbackL
                if r_hand is None:
                    r_hand = self._cachedFallbackR
        self.resolvedL = l_hand
        self.resolvedR = r_hand


# ---------------------------------------------------------------------------
# IkSkeletonCaptureHelper (mirror of IkCaptureBuffer.kt L370-528)
# ---------------------------------------------------------------------------


class IkSkeletonCaptureHelper:
    """Preallocated tick gating, timestamp tracking, hand resolution, and scratch packing."""

    DEFAULT_MIN_SAMPLE_INTERVAL_NS: int = 5_000_000
    MAX_SAMPLE_INTERVAL_NS: int = 40_000_000
    MIN_SAMPLE_INTERVAL_NS: int = DEFAULT_MIN_SAMPLE_INTERVAL_NS
    HEARTBEAT_INTERVAL_NS: int = 40_000_000
    STALE_IMU_NS: int = 100_000_000
    HAND_BIT_POS: int = 1
    HAND_BIT_ROT: int = 2
    HAND_BIT_NEED_RESET: int = 4

    __slots__ = (
        "minSampleIntervalNs",
        "_initialSlots",
        "prevTickTrackerNs",
        "prevHeadTickNs",
        "prevHandLTickNs",
        "prevHandRTickNs",
        "lastSampleNs",
        "_hasLastSample",
        "handCache",
        "scratchHmdPos3",
        "scratchHmdRot4",
        "scratchQRaw",
        "scratchARaw",
        "scratchConn",
        "scratchFresh",
        "scratchHandPosL3",
        "scratchHandRotL4",
        "scratchHandPosR3",
        "scratchHandRotR4",
        "resolvedHandL",
        "resolvedHandR",
    )

    def __init__(self, initialMaxTrackers: int = IkDefaults.NUM_IMUS) -> None:
        initial_slots = max(1, int(initialMaxTrackers))
        self.minSampleIntervalNs: int = self.DEFAULT_MIN_SAMPLE_INTERVAL_NS
        self._initialSlots: int = initial_slots
        self.prevTickTrackerNs: np.ndarray = np.zeros(initial_slots, dtype=np.int64)
        self.prevHeadTickNs: int = 0
        self.prevHandLTickNs: int = 0
        self.prevHandRTickNs: int = 0
        self.lastSampleNs: int = 0
        self._hasLastSample: bool = False
        self.handCache: HandFallbackCache = HandFallbackCache()

        self.scratchHmdPos3: np.ndarray = np.zeros(3, dtype=np.float64)
        self.scratchHmdRot4: np.ndarray = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.scratchQRaw: np.ndarray = np.zeros(initial_slots * 4, dtype=np.float64)
        self.scratchARaw: np.ndarray = np.zeros(initial_slots * 3, dtype=np.float64)
        self.scratchConn: np.ndarray = np.zeros(initial_slots, dtype=np.bool_)
        self.scratchFresh: np.ndarray = np.zeros(initial_slots, dtype=np.bool_)
        self.scratchHandPosL3: np.ndarray = np.zeros(3, dtype=np.float64)
        self.scratchHandRotL4: np.ndarray = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.scratchHandPosR3: np.ndarray = np.zeros(3, dtype=np.float64)
        self.scratchHandRotR4: np.ndarray = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.resolvedHandL: Optional[Any] = None
        self.resolvedHandR: Optional[Any] = None

    def ensureSlotCapacity(self, kSlots: int) -> None:
        """Grow per-slot scratch and tick-stamp arrays to at least ``kSlots`` (L415-422)."""
        needed = max(1, int(kSlots))
        if self.prevTickTrackerNs.size < needed:
            resized = _copy_of(self.prevTickTrackerNs, needed)
            assert resized is not None
            self.prevTickTrackerNs = resized
        if self.scratchQRaw.size < needed * 4:
            self.scratchQRaw = np.zeros(needed * 4, dtype=np.float64)
        if self.scratchARaw.size < needed * 3:
            self.scratchARaw = np.zeros(needed * 3, dtype=np.float64)
        if self.scratchConn.size < needed:
            self.scratchConn = np.zeros(needed, dtype=np.bool_)
        if self.scratchFresh.size < needed:
            self.scratchFresh = np.zeros(needed, dtype=np.bool_)

    def resetTickStampsOnly(self) -> None:
        """Reset sample and tracker timestamps without changing ``minSampleIntervalNs`` (L424-431)."""
        self.lastSampleNs = 0
        self._hasLastSample = False
        self.prevTickTrackerNs.fill(0)
        self.prevHeadTickNs = 0
        self.prevHandLTickNs = 0
        self.prevHandRTickNs = 0

    def resetTiming(self) -> None:
        """Reset all timestamps, sampling interval, and hand fallback cache (L433-439)."""
        self.resetTickStampsOnly()
        self.minSampleIntervalNs = self.DEFAULT_MIN_SAMPLE_INTERVAL_NS
        self.handCache.clear()
        self.resolvedHandL = None
        self.resolvedHandR = None

    def doubleSampleInterval(self) -> int:
        """Double ``minSampleIntervalNs`` clamped at ``MAX_SAMPLE_INTERVAL_NS`` (L441-444)."""
        self.minSampleIntervalNs = min(
            self.MAX_SAMPLE_INTERVAL_NS,
            self.minSampleIntervalNs * 2,
        )
        return self.minSampleIntervalNs

    def isTickReady200Hz(
        self,
        nowNs: int,
        trackers: Sequence[Optional[Any]],
        nTrackers: int,
        head: Optional[Any],
    ) -> bool:
        """Gate 200 Hz capture on minimum interval + sensor tick advancement/heartbeat (L446-467)."""
        now_i = int(nowNs)
        elapsed_ns = _LONG_MAX_VALUE if (not self._hasLastSample) else (now_i - self.lastSampleNs)
        if elapsed_ns < self.minSampleIntervalNs:
            return False
        limit = min(max(0, int(nTrackers)), len(trackers))
        if limit > self.prevTickTrackerNs.size:
            self.ensureSlotCapacity(limit)
        prev_ticks = self.prevTickTrackerNs
        has_any_data_tick = False
        any_advanced = False
        for k in range(limit):
            tr = trackers[k]
            if tr is None:
                continue
            tick = _tracker_last_data_tick_ns(tr)
            if tick != 0:
                has_any_data_tick = True
                if tick != int(prev_ticks[k]):
                    any_advanced = True
        head_tick = _tracker_last_data_tick_ns(head)
        if head_tick != 0:
            has_any_data_tick = True
            if head_tick != self.prevHeadTickNs:
                any_advanced = True
        return (
            (not self._hasLastSample)
            or (elapsed_ns >= self.HEARTBEAT_INTERVAL_NS)
            or any_advanced
            or (not has_any_data_tick)
        )

    def resolveHands(self, skeleton: Any, nowNs: int) -> None:
        """Resolve L/R hands via ``handCache`` and mirror onto ``resolvedHandL/R`` (L469-473)."""
        self.handCache.resolve(skeleton, int(nowNs))
        self.resolvedHandL = self.handCache.resolvedL
        self.resolvedHandR = self.handCache.resolvedR

    def recordTickTimestamps(
        self,
        trackers: Sequence[Optional[Any]],
        nTrackers: int,
        head: Optional[Any],
        lHand: Optional[Any],
        rHand: Optional[Any],
        nowNs: int,
    ) -> None:
        """Record latest tracker/HMD/hand tick stamps and sample time (L475-484)."""
        limit = min(max(0, int(nTrackers)), len(trackers))
        if limit > self.prevTickTrackerNs.size:
            self.ensureSlotCapacity(limit)
        prev_ticks = self.prevTickTrackerNs
        for k in range(limit):
            prev_ticks[k] = _tracker_last_data_tick_ns(trackers[k])
        self.prevHeadTickNs = _tracker_last_data_tick_ns(head)
        self.prevHandLTickNs = _tracker_last_data_tick_ns(lHand)
        self.prevHandRTickNs = _tracker_last_data_tick_ns(rHand)
        self.lastSampleNs = int(nowNs)
        self._hasLastSample = True

    def packHand(
        self,
        hand: Optional[Any],
        isLeft: bool,
        skeleton: Any,
        requireFinite: bool,
        absentNeedReset: bool,
    ) -> int:
        """Pack one hand controller's pos/rot into scratch arrays and return bitmask (L486-527)."""
        pos_out = self.scratchHandPosL3 if isLeft else self.scratchHandPosR3
        rot_out = self.scratchHandRotL4 if isLeft else self.scratchHandRotR4
        if hand is not None and _tracker_has_position(hand) and _tracker_send_data(hand):
            p = hand.position
            if (not requireFinite) or isFiniteXYZ(p.x, p.y, p.z):
                mask = self.HAND_BIT_POS
                pos_out[0] = float(p.x)
                pos_out[1] = float(p.y)
                pos_out[2] = float(p.z)
                has_valid_rot = False
                if _tracker_has_rotation(hand):
                    q = _tracker_get_rotation(hand)
                    if (not requireFinite) or isFiniteNonZeroQuat(q, 1e-24):
                        has_valid_rot = True
                        mask |= self.HAND_BIT_ROT
                        rot_out[0] = float(q.x)
                        rot_out[1] = float(q.y)
                        rot_out[2] = float(q.z)
                        rot_out[3] = float(q.w)
                if not has_valid_rot:
                    rot_out[0] = 0.0
                    rot_out[1] = 0.0
                    rot_out[2] = 0.0
                    rot_out[3] = 1.0
                tracking_from_ctrl = bool(
                    getattr(skeleton, "isTrackingLeftArmFromController", False)
                    if isLeft
                    else getattr(skeleton, "isTrackingRightArmFromController", False)
                )
                need_rst = bool(getattr(hand, "needReset", False))
                if (not tracking_from_ctrl) or need_rst:
                    mask |= self.HAND_BIT_NEED_RESET
                return mask
        pos_out[0] = 0.0
        pos_out[1] = 0.0
        pos_out[2] = 0.0
        rot_out[0] = 0.0
        rot_out[1] = 0.0
        rot_out[2] = 0.0
        rot_out[3] = 1.0
        return self.HAND_BIT_NEED_RESET if absentNeedReset else 0

    def captureTickFromSkeleton(
        self,
        skeleton: Any,
        buf: IkCaptureBuffer,
        tSec: float,
        nowNs: int,
        trackers: Optional[Sequence[Optional[Any]]] = None,
        *,
        requireFinite: bool = True,
        absentNeedReset: bool = False,
        compactOnFull: bool = True,
    ) -> bool:
        """Convenience end-to-end 200 Hz skeleton tick capture into ``buf``.

        Gates via ``isTickReady200Hz``, resolves L/R fallback controllers, packs HMD,
        body IMU raw rotations/accelerations, and hands into scratch buffers, compacts
        and doubles the sampling interval when ``buf.count >= buf.maxFrames``, and
        appends via ``buf.appendFromHelper``.
        """
        head = getattr(skeleton, "headTracker", None)
        if head is None or (not _tracker_has_position(head)) or (not _tracker_send_data(head)):
            return False

        if trackers is None:
            tr_seq: Sequence[Optional[Any]] = (
                getattr(skeleton, "hipTracker", None),
                getattr(skeleton, "waistTracker", None),
                getattr(skeleton, "chestTracker", None),
                getattr(skeleton, "leftUpperLegTracker", None),
                getattr(skeleton, "rightUpperLegTracker", None),
                getattr(skeleton, "leftLowerLegTracker", None),
                getattr(skeleton, "rightLowerLegTracker", None),
                getattr(skeleton, "leftUpperArmTracker", None),
                getattr(skeleton, "rightUpperArmTracker", None),
            )
        else:
            tr_seq = trackers

        k_slots = min(buf.kAlloc, len(tr_seq))
        now_i = int(nowNs)
        if not self.isTickReady200Hz(now_i, tr_seq, k_slots, head):
            return False

        self.ensureSlotCapacity(buf.kAlloc)
        self.resolveHands(skeleton, now_i)
        l_hand = self.resolvedHandL
        r_hand = self.resolvedHandR
        self.recordTickTimestamps(tr_seq, k_slots, head, l_hand, r_hand, now_i)

        ph = head.position
        qh = _tracker_get_rotation(head)
        if requireFinite and (
            (not isFiniteXYZ(ph.x, ph.y, ph.z)) or (not isFiniteNonZeroQuat(qh, 1e-24))
        ):
            return False
        self.scratchHmdPos3[0] = float(ph.x)
        self.scratchHmdPos3[1] = float(ph.y)
        self.scratchHmdPos3[2] = float(ph.z)
        self.scratchHmdRot4[0] = float(qh.x)
        self.scratchHmdRot4[1] = float(qh.y)
        self.scratchHmdRot4[2] = float(qh.z)
        self.scratchHmdRot4[3] = float(qh.w)

        s_q = self.scratchQRaw
        s_a = self.scratchARaw
        s_conn = self.scratchConn
        s_fresh = self.scratchFresh
        s_conn[: buf.kAlloc] = False
        s_fresh[: buf.kAlloc] = False

        c_mask = 0
        f_mask = 0
        for k in range(k_slots):
            tr = tr_seq[k]
            qo = k * 4
            ao = k * 3
            is_optical = IkDefaults.isExternal6DofOptical(tr)
            live_rot = (
                tr is not None
                and _tracker_send_data(tr)
                and _tracker_has_rotation(tr)
            )
            qr = _tracker_get_raw_rotation(tr) if live_rot else Quaternion.IDENTITY
            has_trusted_acc = (
                live_rot
                and (not is_optical)
                and IkDefaults.isPhysicalImuWithAccel(tr)
                and bool(getattr(tr, "accelPolarityTrusted", True))
            )
            acc = _tracker_get_acceleration(tr) if has_trusted_acc else None
            is_ok = live_rot and (
                (not requireFinite)
                or (
                    isFiniteNonZeroQuat(qr, 1e-24)
                    and (acc is None or isFiniteXYZ(acc.x, acc.y, acc.z))
                )
            )
            s_conn[k] = is_ok
            if is_ok:
                c_mask |= 1 << k
                tick_ns = _tracker_last_data_tick_ns(tr)
                if is_optical:
                    max_age_ns = self.STALE_IMU_NS
                else:
                    max_age_ns = max(
                        self.STALE_IMU_NS,
                        int(math.trunc(IkDefaults.hardPacketAgeMs(tr) * 1_000_000.0)),
                    )
                fresh = (tick_ns == 0) or ((now_i - tick_ns) <= max_age_ns)
                s_fresh[k] = fresh
                if fresh:
                    f_mask |= 1 << k
                s_q[qo + 0] = float(qr.x)
                s_q[qo + 1] = float(qr.y)
                s_q[qo + 2] = float(qr.z)
                s_q[qo + 3] = float(qr.w)
                if acc is not None:
                    s_a[ao + 0] = float(acc.x)
                    s_a[ao + 1] = float(acc.y)
                    s_a[ao + 2] = float(acc.z)
                else:
                    s_a[ao + 0] = 0.0
                    s_a[ao + 1] = 0.0
                    s_a[ao + 2] = 0.0
            else:
                s_fresh[k] = False
                s_q[qo + 0] = 0.0
                s_q[qo + 1] = 0.0
                s_q[qo + 2] = 0.0
                s_q[qo + 3] = 1.0
                s_a[ao + 0] = 0.0
                s_a[ao + 1] = 0.0
                s_a[ao + 2] = 0.0

        hm_l = self.packHand(l_hand, True, skeleton, requireFinite, absentNeedReset)
        hm_r = self.packHand(r_hand, False, skeleton, requireFinite, absentNeedReset)

        if compactOnFull and buf.count >= buf.maxFrames:
            buf.compactHalfInPlace()
            self.doubleSampleInterval()

        buf.appendFromHelper(float(tSec), self, c_mask, f_mask, hm_l, hm_r)
        return True

    # Aliases
    reset = resetTiming
    ensure_slot_capacity = ensureSlotCapacity
    reset_tick_stamps_only = resetTickStampsOnly
    reset_timing = resetTiming
    double_sample_interval = doubleSampleInterval
    is_tick_ready_200hz = isTickReady200Hz
    resolve_hands = resolveHands
    record_tick_timestamps = recordTickTimestamps
    pack_hand = packHand
    capture_tick_from_skeleton = captureTickFromSkeleton


__all__ = [
    "HandFallbackCache",
    "IkCaptureBuffer",
    "IkDefaults",
    "IkSkeletonCaptureHelper",
    "resolveControllerTracker",
    "resolveFallbackController",
    "resolve_controller_tracker",
    "resolve_fallback_controller",
]
