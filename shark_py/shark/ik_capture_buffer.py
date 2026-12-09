"""Lazy-allocated SoA capture buffer and 200 Hz skeleton capture helper (0b6adc1a4)."""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Any, Sequence
import numpy as np
from .ik_math import is_finite_quat, is_finite_xyz
from ..slimevr import tracker as _tk
TrackerPosition, TrackerStatus, NUM_IMUS = _tk.TrackerPosition, _tk.TrackerStatus, getattr(_tk, "NUM_IMUS", 9)
_LONG_MAX, _POS_NONE = (1 << 63) - 1, getattr(TrackerPosition, "NONE", None)
_ID_Q, _Z3 = np.array((1.0, 0.0, 0.0, 0.0)), np.zeros(3)
_NON_CTRL = ("foot", "knee", "waist", "hip", "chest", "elbow", "shoulder", "ankle", "shin", "thigh", "pelvis", "back")
_PUCK = ("vive_tracker", "vive tracker", "tundra", "lhr-")
_ALLOW = ("controller", "ctrl", "hand", "knuckles", "touch", "wand", "quest", "index", "roy", "oculus", "pico")
_BUF_FIELDS = ("t_sec", "hmd_pos", "hmd_rot", "conn_mask", "fresh_mask", "conn_per_slot", "fresh_per_slot", "q_raw", "a_raw", "has_hand_l", "hand_pos_l", "has_hand_r", "hand_pos_r", "has_hand_rot_l", "hand_rot_l", "hand_need_reset_l", "has_hand_rot_r", "hand_rot_r", "hand_need_reset_r")

def _is_live(t: Any) -> bool:
    st = getattr(t, "status", None) if t is not None else None
    return t is not None and (bool(getattr(t, "send_data", False)) or st in (TrackerStatus.OK, TrackerStatus.BUSY) or bool(getattr(st, "sendData", False)))
def _grow(arr: np.ndarray | None, cap: int) -> np.ndarray | None:
    if arr is None:
        return None
    out = np.zeros((cap,) + arr.shape[1:], dtype=arr.dtype)
    out[: min(arr.shape[0], cap)] = arr[: min(arr.shape[0], cap)]
    return out
def resolve_fallback_controller(want_left: bool, all_trackers: Sequence[Any] | None, exclude: Any = None) -> Any:
    if all_trackers is None:
        return None
    tgt = TrackerPosition.LEFT_HAND if want_left else TrackerPosition.RIGHT_HAND
    side_t, short_t, other_t, other_s = ("left", "handl", "right", "handr") if want_left else ("right", "handr", "left", "handl")
    first_non_st = first_pos_st = None
    for t in all_trackers:
        if t is None or t is exclude or getattr(t, "is_internal", False) or getattr(t, "is_hmd", False) or not getattr(t, "has_pos", False) or not _is_live(t):
            continue
        raw_p = getattr(t, "position", None)
        pos = None if (raw_p is None or raw_p == _POS_NONE) else raw_p
        nl, dl = str(getattr(t, "name", "") or "").lower(), str(getattr(t, "display_name", "") or "").lower()
        txt = nl + "\0" + dl
        if (pos is not None and pos != tgt) or any(k in txt for k in _NON_CTRL):
            continue
        has_ctrl = any(k in txt for k in _ALLOW)
        if (not has_ctrl and any(k in txt for k in _PUCK)) or (pos != tgt and not has_ctrl):
            continue
        is_side = (other_t not in txt and other_s not in txt) and (side_t in txt or short_t in txt)
        orig = getattr(getattr(t, "device", None), "origin", None)
        is_st = orig == "STEAMVR" or getattr(orig, "name", None) == "STEAMVR"
        if is_side and is_st:
            return t
        if is_side:
            first_non_st = t if first_non_st is None else first_non_st
        elif pos == tgt:
            first_pos_st = t if (is_st and first_pos_st is None) else first_pos_st
            first_non_st = t if ((not is_st) and first_non_st is None) else first_non_st
    return first_pos_st if first_pos_st is not None else first_non_st
def resolve_controller_tracker(skeleton: Any, want_left: bool, exclude: Any = None, all_trackers_override: Sequence[Any] | None = None) -> Any:
    assigned = getattr(skeleton, "l_hand_tracker" if want_left else "r_hand_tracker", None)
    if assigned is not None and assigned is not exclude and getattr(assigned, "has_pos", False) and _is_live(assigned):
        return assigned
    all_t = all_trackers_override if all_trackers_override is not None else getattr(skeleton, "fallback_trackers_override", getattr(skeleton, "all_trackers", None))
    return resolve_fallback_controller(want_left, all_t, exclude=exclude)
@dataclass(slots=True)
class IkCaptureBuffer:
    k_slots: int = NUM_IMUS
    use_bitmasks: bool = True
    track_fresh_mask: bool = True
    include_hand_rot_and_reset: bool = True
    initial_cap: int = 2048
    max_frames: int = 24_000
    count: int = 0
    capacity: int = 0
    t_sec: np.ndarray | None = None
    hmd_pos: np.ndarray | None = None
    hmd_rot: np.ndarray | None = None
    conn_mask: np.ndarray | None = None
    fresh_mask: np.ndarray | None = None
    conn_per_slot: np.ndarray | None = None
    fresh_per_slot: np.ndarray | None = None
    q_raw: np.ndarray | None = None
    a_raw: np.ndarray | None = None
    has_hand_l: np.ndarray | None = None
    hand_pos_l: np.ndarray | None = None
    has_hand_r: np.ndarray | None = None
    hand_pos_r: np.ndarray | None = None
    has_hand_rot_l: np.ndarray | None = None
    hand_rot_l: np.ndarray | None = None
    hand_need_reset_l: np.ndarray | None = None
    has_hand_rot_r: np.ndarray | None = None
    hand_rot_r: np.ndarray | None = None
    hand_need_reset_r: np.ndarray | None = None
    def ensure_allocated(self) -> None:
        if self.t_sec is not None:
            return
        cap, k = min(max(1, self.max_frames), max(1, self.initial_cap)), max(1, self.k_slots)
        self.capacity = cap
        self.t_sec, self.hmd_pos, self.hmd_rot, self.q_raw, self.a_raw = np.zeros(cap), np.zeros((cap, 3)), np.zeros((cap, 4)), np.zeros((cap, k, 4)), np.zeros((cap, k, 3))
        self.has_hand_l, self.hand_pos_l, self.has_hand_r, self.hand_pos_r = np.zeros(cap, bool), np.zeros((cap, 3)), np.zeros(cap, bool), np.zeros((cap, 3))
        if self.use_bitmasks:
            self.conn_mask, self.fresh_mask = np.zeros(cap, np.int32), (np.zeros(cap, np.int32) if self.track_fresh_mask else None)
        else:
            self.conn_per_slot, self.fresh_per_slot = np.zeros((cap, k), bool), (np.zeros((cap, k), bool) if self.track_fresh_mask else None)
        if self.include_hand_rot_and_reset:
            self.has_hand_rot_l, self.hand_rot_l, self.hand_need_reset_l = np.zeros(cap, bool), np.zeros((cap, 4)), np.zeros(cap, bool)
            self.has_hand_rot_r, self.hand_rot_r, self.hand_need_reset_r = np.zeros(cap, bool), np.zeros((cap, 4)), np.zeros(cap, bool)
    def ensure_capacity(self, needed: int) -> bool:
        if needed <= self.capacity:
            return True
        if self.capacity >= self.max_frames or needed > self.max_frames:
            return False
        self.ensure_allocated()
        if needed <= self.capacity:
            return True
        new_cap = min(self.max_frames, max(needed, self.capacity + max(self.initial_cap, self.capacity // 2)))
        if new_cap <= self.capacity:
            return False
        for name in _BUF_FIELDS:
            setattr(self, name, _grow(getattr(self, name), new_cap))
        self.capacity = new_cap
        return True
    def append_frame(self, t_sec: float, hmd_pos: np.ndarray, hmd_rot: np.ndarray, q_raw: np.ndarray, a_raw: np.ndarray, *, conn_mask: int = 0, fresh_mask: int | None = None, conn_per_slot: np.ndarray | None = None, fresh_per_slot: np.ndarray | None = None, has_l: bool = False, hand_pos_l: np.ndarray = _Z3, has_rot_l: bool = False, hand_rot_l: np.ndarray = _ID_Q, need_rst_l: bool | None = None, has_r: bool = False, hand_pos_r: np.ndarray = _Z3, has_rot_r: bool = False, hand_rot_r: np.ndarray = _ID_Q, need_rst_r: bool | None = None) -> int:
        idx, k = self.count, max(1, self.k_slots)
        if idx >= self.max_frames or (self.ensure_allocated() is None and idx >= self.capacity and not self.ensure_capacity(idx + 1)):
            return -1
        self.t_sec[idx], self.hmd_pos[idx], self.hmd_rot[idx] = t_sec, hmd_pos[:3], hmd_rot[:4]
        self.q_raw[idx], self.a_raw[idx] = np.asarray(q_raw, np.float64).reshape(k, 4), np.asarray(a_raw, np.float64).reshape(k, 3)
        if self.use_bitmasks:
            self.conn_mask[idx] = conn_mask
            if self.fresh_mask is not None:
                self.fresh_mask[idx] = conn_mask if fresh_mask is None else fresh_mask
        elif conn_per_slot is not None:
            self.conn_per_slot[idx] = conn_per_slot[:k]
            if self.fresh_per_slot is not None and fresh_per_slot is not None:
                self.fresh_per_slot[idx] = fresh_per_slot[:k]
        self.has_hand_l[idx], self.hand_pos_l[idx], self.has_hand_r[idx], self.hand_pos_r[idx] = has_l, hand_pos_l[:3], has_r, hand_pos_r[:3]
        if self.include_hand_rot_and_reset:
            self.has_hand_rot_l[idx], self.hand_rot_l[idx], self.hand_need_reset_l[idx] = has_rot_l, hand_rot_l[:4], ((not has_l) if need_rst_l is None else need_rst_l)
            self.has_hand_rot_r[idx], self.hand_rot_r[idx], self.hand_need_reset_r[idx] = has_rot_r, hand_rot_r[:4], ((not has_r) if need_rst_r is None else need_rst_r)
        self.count = idx + 1
        return idx
    def compact_half_in_place(self) -> int:
        if self.count <= 1:
            return self.count
        nc = (self.count + 1) // 2
        for name in _BUF_FIELDS:
            arr = getattr(self, name)
            if arr is not None and nc > 1:
                arr[:nc] = arr[0 : nc * 2 : 2]
        self.count = nc
        return nc
    def release(self) -> None:
        self.count = self.capacity = 0
        for name in _BUF_FIELDS:
            setattr(self, name, None)

@dataclass(slots=True)
class HandFallbackCache:
    FALLBACK_LOOKUP_INTERVAL_NS = 500_000_000
    _cached_l: Any = None
    _cached_r: Any = None
    _last_lookup_ns: int = 0
    _has_lookup: bool = False
    resolved_l: Any = None
    resolved_r: Any = None
    def clear(self) -> None:
        self._cached_l = self._cached_r = self.resolved_l = self.resolved_r = None
        self._last_lookup_ns, self._has_lookup = 0, False
    def resolve(self, skeleton: Any, now_ns: int) -> None:
        lh, rh = getattr(skeleton, "l_hand_tracker", None), getattr(skeleton, "r_hand_tracker", None)
        if lh is None or rh is None:
            fb = getattr(skeleton, "fallback_trackers_override", None)
            if fb is not None:
                lh = resolve_controller_tracker(skeleton, True, exclude=rh, all_trackers_override=fb) if lh is None else lh
                rh = resolve_controller_tracker(skeleton, False, exclude=lh, all_trackers_override=fb) if rh is None else rh
            else:
                self._cached_l, self._cached_r = (self._cached_l if _is_live(self._cached_l) else None), (self._cached_r if _is_live(self._cached_r) else None)
                if (not self._has_lookup) or ((now_ns - self._last_lookup_ns) >= self.FALLBACK_LOOKUP_INTERVAL_NS):
                    self._last_lookup_ns, self._has_lookup = now_ns, True
                    self._cached_l = resolve_controller_tracker(skeleton, True, exclude=rh) if lh is None else self._cached_l
                    self._cached_r = resolve_controller_tracker(skeleton, False, exclude=lh if lh is not None else self._cached_l) if rh is None else self._cached_r
                lh, rh = (self._cached_l if lh is None else lh), (self._cached_r if rh is None else rh)
        self.resolved_l, self.resolved_r = lh, rh
@dataclass(slots=True)
class IkSkeletonCaptureHelper:
    DEFAULT_MIN_SAMPLE_INTERVAL_NS, MAX_SAMPLE_INTERVAL_NS, HEARTBEAT_INTERVAL_NS, STALE_IMU_NS = 5_000_000, 40_000_000, 40_000_000, 100_000_000
    initial_max_trackers: int = NUM_IMUS
    min_sample_interval_ns: int = DEFAULT_MIN_SAMPLE_INTERVAL_NS
    prev_tick_tracker_ns: np.ndarray = field(init=False)
    prev_head_tick_ns: int = 0
    last_sample_ns: int = 0
    _has_last_sample: bool = False
    hand_cache: HandFallbackCache = field(default_factory=HandFallbackCache)
    resolved_hand_l: Any = None
    resolved_hand_r: Any = None
    def __post_init__(self) -> None:
        self.prev_tick_tracker_ns = np.zeros(max(1, self.initial_max_trackers), dtype=np.int64)
    def clear_tick_timing(self) -> None:
        self.last_sample_ns, self.prev_head_tick_ns, self._has_last_sample = 0, 0, False
        self.prev_tick_tracker_ns.fill(0)
        self.hand_cache.clear()
        self.resolved_hand_l = self.resolved_hand_r = None
    def reset_timing(self) -> None:
        self.clear_tick_timing()
        self.min_sample_interval_ns = self.DEFAULT_MIN_SAMPLE_INTERVAL_NS
    def double_sample_interval(self) -> int:
        self.min_sample_interval_ns = min(self.MAX_SAMPLE_INTERVAL_NS, self.min_sample_interval_ns * 2)
        return self.min_sample_interval_ns
    def capture_tick_from_skeleton(self, skeleton: Any, now_ns: int, buf: IkCaptureBuffer, t_sec: float | None = None, trackers: Sequence[Any] | None = None, require_finite: bool = True, absent_need_reset: bool = False, compact_on_full: bool = True) -> bool:
        head, tr_seq = getattr(skeleton, "head_tracker", None), (skeleton.imu_trackers if trackers is None else trackers)
        elapsed = _LONG_MAX if not self._has_last_sample else (now_ns - self.last_sample_ns)
        if head is None or not getattr(head, "has_pos", False) or not _is_live(head) or elapsed < self.min_sample_interval_ns:
            return False
        k_alloc, k_slots = max(1, buf.k_slots), min(max(1, buf.k_slots), len(tr_seq))
        if self.prev_tick_tracker_ns.size < k_alloc:
            self.prev_tick_tracker_ns = _grow(self.prev_tick_tracker_ns, k_alloc)
        ticks, htk = [int(getattr(tr, "last_data_tick_ns", 0)) if tr is not None else 0 for tr in tr_seq[:k_slots]], int(getattr(head, "last_data_tick_ns", 0))
        any_adv = (htk != 0 and htk != self.prev_head_tick_ns) or any(tk != 0 and tk != int(self.prev_tick_tracker_ns[k]) for k, tk in enumerate(ticks))
        if self._has_last_sample and elapsed < self.HEARTBEAT_INTERVAL_NS and not any_adv and ((htk != 0) or any(ticks)):
            return False
        self.hand_cache.resolve(skeleton, now_ns)
        lh, rh = self.hand_cache.resolved_l, self.hand_cache.resolved_r
        self.resolved_hand_l, self.resolved_hand_r, self.prev_head_tick_ns, self.last_sample_ns, self._has_last_sample = lh, rh, htk, now_ns, True
        self.prev_tick_tracker_ns[:k_slots], ph, qh = ticks, head.pos, head.rot
        if require_finite and (not is_finite_xyz(ph[0], ph[1], ph[2]) or not is_finite_quat(qh[0], qh[1], qh[2], qh[3], 1e-24)):
            return False
        sq, sa, a3 = np.broadcast_to(_ID_Q, (k_alloc, 4)).copy(), np.zeros((k_alloc, 3)), np.empty(3)
        sc, sf, c_mask, f_mask = np.zeros(k_alloc, bool), np.zeros(k_alloc, bool), 0, 0
        for k, tr in enumerate(tr_seq[:k_slots]):
            if tr is None or not _is_live(tr) or not getattr(tr, "has_rot", False):
                continue
            qr, is_opt = tr.raw_rot, bool(getattr(tr, "is_external_6dof", False))
            has_acc = (not is_opt) and getattr(tr, "is_imu", False) and getattr(tr, "has_acc", False) and getattr(tr, "accel_polarity_trusted", True)
            acc = (tr.get_reference_adjusted_accel(a3) if hasattr(tr, "get_reference_adjusted_accel") else tr.acc) if has_acc else None
            if require_finite and (not is_finite_quat(qr[0], qr[1], qr[2], qr[3], 1e-24) or (acc is not None and not is_finite_xyz(acc[0], acc[1], acc[2]))):
                continue
            max_age = self.STALE_IMU_NS if is_opt else max(self.STALE_IMU_NS, int(math.trunc(tr.hard_packet_age_ms() * 1_000_000.0)))
            fresh = (ticks[k] == 0) or ((now_ns - ticks[k]) <= max_age)
            sc[k], sf[k], c_mask, f_mask, sq[k] = True, fresh, c_mask | (1 << k), f_mask | ((1 << k) if fresh else 0), qr[:4]
            if acc is not None:
                sa[k] = acc[:3]
        h_out = []
        for h, attr in ((lh, "is_tracking_left_arm_from_controller"), (rh, "is_tracking_right_arm_from_controller")):
            if h is not None and getattr(h, "has_pos", False) and _is_live(h) and ((not require_finite) or is_finite_xyz(h.pos[0], h.pos[1], h.pos[2])):
                hr = getattr(h, "has_rot", False) and ((not require_finite) or is_finite_quat(h.rot[0], h.rot[1], h.rot[2], h.rot[3], 1e-24))
                h_out.append((True, h.pos, hr, h.rot if hr else _ID_Q, (not bool(getattr(skeleton, attr, False))) or bool(getattr(h, "needs_reset", False))))
            else:
                h_out.append((False, _Z3, False, _ID_Q, absent_need_reset))
        (hl, pl, hrl, rl, rsl), (hr, pr, hrr, rr, rsr) = h_out
        if compact_on_full and buf.count >= buf.max_frames:
            buf.compact_half_in_place()
            self.double_sample_interval()
        buf.append_frame(now_ns * 1e-9 if t_sec is None else float(t_sec), ph, qh, sq, sa, conn_mask=c_mask, fresh_mask=f_mask, conn_per_slot=sc, fresh_per_slot=sf, has_l=hl, hand_pos_l=pl, has_rot_l=hrl, hand_rot_l=rl, need_rst_l=rsl, has_r=hr, hand_pos_r=pr, has_rot_r=hrr, hand_rot_r=rr, need_rst_r=rsr)
        return True
