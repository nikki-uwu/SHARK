"""High-rate ``SLIMEHR1`` (``.slimebin``) and ``SLIMELV2`` I/O + replay feeder.

1-to-1 mirror of:
- ``HighRateRecorder.kt`` (``SLIMEHR1`` 32 B header + 776 B/frame binary layout
  and controller fallback policy)
- ``EtalonReplayRunner.java`` (``.meta.json``, ``_resets.jsonl``, streaming
  prescan + per-segment raw-to-adjusted yaw alignment ``segPsi``, unassigned
  hand controller fallback, per-frame tracker ingestion, reset dispatch, and
  ``SLIMELV2`` 32 B header + 1,288 B/frame pose/telemetry dump)
- ``tools/read_highrate_rec.py`` and ``tools/compare_live_vs_reference.py``

Zero mutable module-level global state; all replay state lives inside explicit
session objects (``SlimebinRecording``, ``SlimebinFeeder``, ``SlimeLv2Writer``).
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np

from ..shark.ik_math import RAD_TO_DEG, quat_to_mat3_batch_xyzw
from ..slimevr.math_quat import Quaternion, Vector3, _mk_quat, _mk_v3

_Q_ID = Quaternion.IDENTITY
_V3_NULL = Vector3.NULL
_sqrt = math.sqrt
_isfinite = math.isfinite
_floor = math.floor

# Precompiled binary structs for zero-overhead per-frame unpack / pack
_HR1_FEED_STRUCT = struct.Struct("<qqIi" + "8f" * 3 + "12f" * 9)  # 552 B prefix of 776 B record
_hr1_unpack_from = _HR1_FEED_STRUCT.unpack_from
_LV2_FRAME_STRUCT = struct.Struct("<dii180f9f9fiifi48f9f7f9f9f9f9f15ff")  # 1,288 B exact
_lv2_pack_into = _LV2_FRAME_STRUCT.pack_into
_ZERO_9F: tuple[float, ...] = (0.0,) * 9
_ZERO_7F: tuple[float, ...] = (0.0,) * 7
_ZERO_48F: tuple[float, ...] = (0.0,) * 48
_ZERO_15F: tuple[float, ...] = (0.0,) * 15

# ---------------------------------------------------------------------------
# SLIMEHR1 binary format constants & structured NumPy dtypes
# ---------------------------------------------------------------------------

SLIMEHR1_MAGIC: bytes = b"SLIMEHR1"
SLIMEHR1_VERSION: int = 1
SLIMEHR1_HEADER_BYTES: int = 32
SLIMEHR1_RECORD_BYTES: int = 776
N_NATIVE: int = 3
N_IMU: int = 9
N_OUT_JOINTS: int = 7

NATIVE_NAMES: tuple[str, ...] = ("HEAD", "LEFT_HAND", "RIGHT_HAND")
IMU_NAMES: tuple[str, ...] = (
    "HIP",
    "WAIST",
    "CHEST",
    "LEFT_UPPER_LEG",
    "RIGHT_UPPER_LEG",
    "LEFT_LOWER_LEG",
    "RIGHT_LOWER_LEG",
    "LEFT_UPPER_ARM",
    "RIGHT_UPPER_ARM",
)
OUT_JOINT_NAMES: tuple[str, ...] = (
    "CHEST",
    "WAIST",
    "HIP",
    "LEFT_KNEE",
    "RIGHT_KNEE",
    "LEFT_FOOT",
    "RIGHT_FOOT",
)

SLOTS_9T: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8)
SLOTS_6T: tuple[int, ...] = (0, 2, 3, 4, 5, 6)
ABSENT_6T_SLOTS: tuple[int, ...] = (1, 7, 8)

# HighRateRecorder.kt:1070-1084 frame flags bitmask
HR_FLAG_UPDATE_MASK: int = 0xFFF
HR_FLAG_HMD_CONN: int = 1 << 12
HR_FLAG_L_HAND_CONN: int = 1 << 13
HR_FLAG_R_HAND_CONN: int = 1 << 14
HR_FLAG_IMU_CONN_BASE: int = 15
HR_FLAG_SPINE_IK_ACTIVE: int = 1 << 24
HR_FLAG_PAUSE_TRACKING: int = 1 << 25

SLIMEHR1_NATIVE_DTYPE = np.dtype(
    [
        ("pos", "<f4", (3,)),
        ("rot", "<f4", (4,)),  # xyzw
        ("age_ms", "<f4"),
    ]
)

SLIMEHR1_IMU_DTYPE = np.dtype(
    [
        ("raw_rot", "<f4", (4,)),  # xyzw
        ("adj_rot", "<f4", (4,)),  # xyzw
        ("lin_acc", "<f4", (3,)),  # world m/s^2
        ("age_ms", "<f4"),
    ]
)

SLIMEHR1_REC_DTYPE = np.dtype(
    [
        ("nano_time", "<i8"),
        ("wall_ms", "<i8"),
        ("flags", "<u4"),
        ("reset_counter", "<i4"),
        ("native", SLIMEHR1_NATIVE_DTYPE, (N_NATIVE,)),
        ("imu", SLIMEHR1_IMU_DTYPE, (N_IMU,)),
        ("pre_pos", "<f4", (N_OUT_JOINTS, 3)),
        ("post_pos", "<f4", (N_OUT_JOINTS, 3)),
        ("pip_deltas", "<f4", (4, 3)),
        ("seq_num", "<i4"),
        ("dropped_frames", "<i4"),
    ]
)

if SLIMEHR1_REC_DTYPE.itemsize != SLIMEHR1_RECORD_BYTES:
    raise AssertionError(
        f"SLIMEHR1_REC_DTYPE itemsize {SLIMEHR1_REC_DTYPE.itemsize} != {SLIMEHR1_RECORD_BYTES}"
    )

# ---------------------------------------------------------------------------
# SLIMELV1 / SLIMELV2 binary format constants & structured NumPy dtypes
# ---------------------------------------------------------------------------

SLIMELV1_MAGIC: bytes = b"SLIMELV1"
SLIMELV1_VERSION: int = 1
SLIMELV1_RECORD_BYTES: int = 824

SLIMELV2_MAGIC: bytes = b"SLIMELV2"
SLIMELV2_VERSION: int = 2
SLIMELV2_HEADER_BYTES: int = 32
SLIMELV2_RECORD_BYTES: int = 1288

N_DUMP_BONES: int = 18
N_DUMP_IMUS: int = 9
N_MOUNT_SLOTS: int = 7
N_EDGES: int = 8
TOTAL_EDGE_SLOTS: int = 9
N_COMPUTED_LEG_POS: int = 5

# Exact 18-bone dump order from EtalonReplayRunner.java:1828-1837
DUMP_BONE_NAMES: tuple[str, ...] = (
    "HEAD",
    "NECK",
    "UPPER_CHEST",
    "CHEST",
    "WAIST",
    "HIP",
    "LEFT_UPPER_LEG",
    "RIGHT_UPPER_LEG",
    "LEFT_LOWER_LEG",
    "RIGHT_LOWER_LEG",
    "LEFT_FOOT",
    "RIGHT_FOOT",
    "LEFT_UPPER_ARM",
    "RIGHT_UPPER_ARM",
    "LEFT_LOWER_ARM",
    "RIGHT_LOWER_ARM",
    "LEFT_KNEE_TRACKER",
    "RIGHT_KNEE_TRACKER",
)

# Snake-case / camelCase HumanSkeleton attribute pairs for each of the 18 dump bones
_DUMP_BONE_ATTRS: tuple[tuple[str, str], ...] = (
    ("head_bone", "headBone"),
    ("neck_bone", "neckBone"),
    ("upper_chest_bone", "upperChestBone"),
    ("chest_bone", "chestBone"),
    ("waist_bone", "waistBone"),
    ("hip_bone", "hipBone"),
    ("left_upper_leg_bone", "leftUpperLegBone"),
    ("right_upper_leg_bone", "rightUpperLegBone"),
    ("left_lower_leg_bone", "leftLowerLegBone"),
    ("right_lower_leg_bone", "rightLowerLegBone"),
    ("left_foot_bone", "leftFootBone"),
    ("right_foot_bone", "rightFootBone"),
    ("left_upper_arm_bone", "leftUpperArmBone"),
    ("right_upper_arm_bone", "rightUpperArmBone"),
    ("left_lower_arm_bone", "leftLowerArmBone"),
    ("right_lower_arm_bone", "rightLowerArmBone"),
    ("left_knee_tracker_bone", "leftKneeTrackerBone"),
    ("right_knee_tracker_bone", "rightKneeTrackerBone"),
)

COMPUTED_LEG_NAMES: tuple[str, ...] = (
    "HIP",
    "LEFT_KNEE",
    "RIGHT_KNEE",
    "LEFT_FOOT",
    "RIGHT_FOOT",
)

# (computed tracker attr pair, fallback bone attr pair) from EtalonReplayRunner.java:1843-1856
_COMPUTED_LEG_ATTRS: tuple[tuple[tuple[str, str], tuple[str, str]], ...] = (
    (("computed_hip_tracker", "computedHipTracker"), ("hip_bone", "hipBone")),
    (
        ("computed_left_knee_tracker", "computedLeftKneeTracker"),
        ("left_knee_tracker_bone", "leftKneeTrackerBone"),
    ),
    (
        ("computed_right_knee_tracker", "computedRightKneeTracker"),
        ("right_knee_tracker_bone", "rightKneeTrackerBone"),
    ),
    (
        ("computed_left_foot_tracker", "computedLeftFootTracker"),
        ("left_foot_bone", "leftFootBone"),
    ),
    (
        ("computed_right_foot_tracker", "computedRightFootTracker"),
        ("right_foot_bone", "rightFootBone"),
    ),
)

# EtalonReplayRunner.java:4183-4193
AH_STATE_TO_CODE: dict[str, int] = {
    "WARMING": 0,
    "CORRECTING": 1,
    "MONITORING": 2,
    "PAUSED_POSTURE": 3,
    "RESET": 4,
}
CODE_TO_AH_STATE: dict[int, str] = {v: k for k, v in AH_STATE_TO_CODE.items()}

# EtalonReplayRunner.java:4293-4310 live_flags bit definitions
LIVE_FLAG_SPINE_ACTIVE: int = 1 << 0
LIVE_FLAG_STRAP_ALL_GREEN: int = 1 << 1
LIVE_FLAG_STRAP_LOCKED_GREEN: int = 1 << 2
LIVE_FLAG_EDGE_GREEN_BASE: int = 3  # bits 3..11 (9 edges)
LIVE_FLAG_SVF_BAND_OK: int = 1 << 12
LIVE_FLAG_EDGE_SLIP_BASE: int = 13  # bits 13..21 (9 edges)
LIVE_FLAG_RECENTER_STABILIZING: int = 1 << 22
LIVE_FLAG_LEG_TWEAKS_STANDING: int = 1 << 23
LIVE_FLAG_HMD_LOST: int = 1 << 24
LIVE_FLAG_SEATED_POSTURE: int = 1 << 25
LIVE_FLAG_ONLINE_MOUNTING: int = 1 << 26
LIVE_FLAG_POSE_GUARD_ACTIVE: int = 1 << 27
LIVE_FLAG_SHIFT_DETECTED: int = 1 << 28
LIVE_FLAG_SWAP_ACTIVE: int = 1 << 29

SLIMELV1_REC_DTYPE = np.dtype(
    [
        ("t_s", "<f8"),
        ("frame_idx", "<i4"),
        ("rc", "<i4"),
        ("bones", "<f4", (N_DUMP_BONES, 10)),
        ("applied_yaw_deg", "<f4", (N_DUMP_IMUS,)),
        ("target_yaw_deg", "<f4", (N_DUMP_IMUS,)),
        ("ah_state_code", "<i4"),
        ("live_flags", "<i4"),
        ("floor_gain", "<f4"),
        ("n_green", "<i4"),
    ]
)

SLIMELV2_REC_DTYPE = np.dtype(
    SLIMELV1_REC_DTYPE.descr
    + [
        ("u_hat_live", "<f4", (N_EDGES, 6)),
        ("edge_min_eig", "<f4", (TOTAL_EDGE_SLOTS,)),
        ("online_mount_deg", "<f4", (N_MOUNT_SLOTS,)),
        ("seated_applied_deg", "<f4", (N_DUMP_IMUS,)),
        ("seated_est_dpm", "<f4", (N_DUMP_IMUS,)),
        ("hd_weight", "<f4", (N_DUMP_IMUS,)),
        ("svf_node_info", "<f4", (N_DUMP_IMUS,)),
        ("computed_leg_pos", "<f4", (N_COMPUTED_LEG_POS, 3)),
        ("leg_tweaks_blend", "<f4"),
    ]
)

if SLIMELV1_REC_DTYPE.itemsize != SLIMELV1_RECORD_BYTES:
    raise AssertionError(
        f"SLIMELV1_REC_DTYPE itemsize {SLIMELV1_REC_DTYPE.itemsize} != {SLIMELV1_RECORD_BYTES}"
    )
if SLIMELV2_REC_DTYPE.itemsize != SLIMELV2_RECORD_BYTES:
    raise AssertionError(
        f"SLIMELV2_REC_DTYPE itemsize {SLIMELV2_REC_DTYPE.itemsize} != {SLIMELV2_RECORD_BYTES}"
    )


def encode_ah_state(state: str | None) -> int:
    """Encode AutoHeading state string to ``SLIMELV2`` integer code (``EtalonReplayRunner.java:4183``)."""
    if state is None:
        return -1
    return AH_STATE_TO_CODE.get(state, -1)


# ---------------------------------------------------------------------------
# SLIMEHR1 data structures & prescan (mirror of EtalonReplayRunner.prescanSlimebin)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResetRecord:
    """Single reset entry loaded from ``<stem>_resets.jsonl``."""

    nano_time: int
    wall_ms: int
    reset_counter: int
    reset_type: str
    source: str


@dataclass
class RcTransition:
    """Reset counter transition detected during prescan (``EtalonReplayRunner.java:850-982``)."""

    frame_idx: int
    t_s: float
    rc_old: int
    rc_new: int
    reset_type: str = "yaw"
    source: str = ""
    pre_adj_q: np.ndarray = field(default_factory=lambda: np.zeros((N_IMU, 4), dtype=np.float32))
    post_adj_q: np.ndarray = field(default_factory=lambda: np.zeros((N_IMU, 4), dtype=np.float32))
    true_fix_deg: np.ndarray = field(default_factory=lambda: np.zeros(N_IMU, dtype=np.float64))
    has_true_fix: bool = False


@dataclass
class SlimebinPrescan:
    """Prescan summary mirroring ``EtalonReplayRunner.PreScanResult``."""

    n_total: int
    t0_ns: int
    t_last_ns: int
    duration_s: float
    any_l_hand_conn: bool
    any_r_hand_conn: bool
    meta_l_hand_conn: bool
    meta_r_hand_conn: bool
    seg_psi: dict[int, np.ndarray]
    transitions: list[RcTransition]


@dataclass(frozen=True)
class SlimeHr1Header:
    """Decoded 32-byte ``SLIMEHR1`` file header."""

    magic: str
    version: int
    rec_bytes: int
    n_native: int
    n_imu: int
    n_out_joints: int
    reserved: int


class SlimebinRecording:
    """Loaded ``SLIMEHR1`` recording with companion ``.meta.json``, ``_resets.jsonl``, and prescan.

    Supports context-manager cleanup when opened with ``use_memmap=True``.
    """

    def __init__(
        self,
        path: Path,
        header: SlimeHr1Header,
        records: np.ndarray,
        meta: dict[str, Any] | None,
        resets: list[ResetRecord],
        reset_map: dict[int, ResetRecord],
        prescan: SlimebinPrescan,
        _memmap: np.memmap | None = None,
    ) -> None:
        self.path: Path = path
        self.header: SlimeHr1Header = header
        self.records: np.ndarray = records
        self.n_frames: int = int(records.shape[0])
        self.meta: dict[str, Any] | None = meta
        self.resets: list[ResetRecord] = resets
        self.reset_map: dict[int, ResetRecord] = reset_map
        self.prescan: SlimebinPrescan = prescan
        self._memmap: np.memmap | None = _memmap
        if self.n_frames > 0:
            nt = records["nano_time"]
            self.t_s: np.ndarray = (nt - nt[0]).astype(np.float64) * 1e-9
        else:
            self.t_s = np.zeros(0, dtype=np.float64)

    def close(self) -> None:
        """Close backing memmap handle if opened with ``use_memmap=True``."""
        mm = self._memmap
        if mm is not None:
            mmap_obj = getattr(mm, "_mmap", None)
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except Exception:
                    pass
            self._memmap = None

    def __enter__(self) -> SlimebinRecording:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    @property
    def nano_time(self) -> np.ndarray:
        return self.records["nano_time"]

    @property
    def wall_ms(self) -> np.ndarray:
        return self.records["wall_ms"]

    @property
    def flags(self) -> np.ndarray:
        return self.records["flags"]

    @property
    def reset_counter(self) -> np.ndarray:
        return self.records["reset_counter"]

    @property
    def native_pos(self) -> np.ndarray:
        return self.records["native"]["pos"]

    @property
    def native_rot(self) -> np.ndarray:
        return self.records["native"]["rot"]

    @property
    def native_age_ms(self) -> np.ndarray:
        return self.records["native"]["age_ms"]

    @property
    def imu_raw_rot(self) -> np.ndarray:
        return self.records["imu"]["raw_rot"]

    @property
    def imu_adj_rot(self) -> np.ndarray:
        return self.records["imu"]["adj_rot"]

    @property
    def imu_lin_acc(self) -> np.ndarray:
        return self.records["imu"]["lin_acc"]

    @property
    def imu_age_ms(self) -> np.ndarray:
        return self.records["imu"]["age_ms"]

    @property
    def pre_pos(self) -> np.ndarray:
        return self.records["pre_pos"]

    @property
    def post_pos(self) -> np.ndarray:
        return self.records["post_pos"]

    @property
    def pip_deltas(self) -> np.ndarray:
        return self.records["pip_deltas"]

    @property
    def seq_num(self) -> np.ndarray:
        return self.records["seq_num"]

    @property
    def dropped_frames(self) -> np.ndarray:
        return self.records["dropped_frames"]

    @property
    def update_mask(self) -> np.ndarray:
        return (self.flags & np.uint32(HR_FLAG_UPDATE_MASK)).astype(np.uint16)

    @property
    def native_connected(self) -> np.ndarray:
        shifts = np.arange(12, 15, dtype=np.uint32)
        return ((self.flags[:, None] >> shifts) & np.uint32(1)).astype(bool)

    @property
    def imu_connected(self) -> np.ndarray:
        shifts = np.arange(15, 24, dtype=np.uint32)
        return ((self.flags[:, None] >> shifts) & np.uint32(1)).astype(bool)

    @property
    def rigid_pip_active(self) -> np.ndarray:
        return ((self.flags >> np.uint32(24)) & np.uint32(1)).astype(bool)

    @property
    def pause_tracking(self) -> np.ndarray:
        return ((self.flags >> np.uint32(25)) & np.uint32(1)).astype(bool)


def _is_hand_connected_in_meta(meta: dict[str, Any] | None, role: str, slot: int) -> bool:
    """Exact mirror of ``EtalonReplayRunner.isHandConnectedInMeta`` (L734-744)."""
    if not isinstance(meta, dict):
        return False
    nat_devs = meta.get("nativeDevices")
    if not isinstance(nat_devs, list):
        return False
    for dev in nat_devs:
        if not isinstance(dev, dict):
            continue
        if dev.get("role") == role or dev.get("slot", -1) == slot:
            return bool(dev.get("connected", False))
    return False


def _compute_true_fix_deg(pre_adj_q: np.ndarray, post_adj_q: np.ndarray) -> np.ndarray:
    """Vectorized mirror of ``EtalonReplayRunner.computeTrueFixFromQuats`` (L958-982)."""
    # Java EtalonReplayRunner.computeTrueFixFromQuats -> vectorized NumPy quaternion diff yaw
    p = np.asarray(pre_adj_q, dtype=np.float64)
    n = np.asarray(post_adj_q, dtype=np.float64)
    pn = np.linalg.norm(p, axis=-1, keepdims=True)
    nn = np.linalg.norm(n, axis=-1, keepdims=True)
    valid = (pn > 1e-6) & (nn > 1e-6)
    p = np.where(valid, p / np.where(valid, pn, 1.0), p)
    n = np.where(valid, n / np.where(valid, nn, 1.0), n)

    px, py, pz, pw = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    nx, ny, nz, nw = n[:, 0], n[:, 1], n[:, 2], n[:, 3]

    dw = nw * pw + nx * px + ny * py + nz * pz
    dx = -nw * px + nx * pw - ny * pz + nz * py
    dy = -nw * py + nx * pz + ny * pw - nz * px
    dz = -nw * pz - nx * py + ny * px + nz * pw

    r00 = 1.0 - 2.0 * (dy * dy + dz * dz)
    r02 = 2.0 * (dx * dz + dy * dw)
    r20 = 2.0 * (dx * dz - dy * dw)
    r22 = 1.0 - 2.0 * (dx * dx + dy * dy)
    s = r02 - r20
    c = r00 + r22
    return np.where(s * s + c * c < 1e-12, 0.0, np.arctan2(s, c) * RAD_TO_DEG)


def _prescan_records(
    records: np.ndarray,
    meta: dict[str, Any] | None,
    reset_map: dict[int, ResetRecord],
) -> SlimebinPrescan:
    """Vectorized exact mirror of ``EtalonReplayRunner.prescanSlimebin`` (L763-982)."""
    # Java EtalonReplayRunner.prescanSlimebin -> vectorized NumPy controller prescan & segPsi
    n_total = int(records.shape[0])
    if n_total == 0:
        has_native_meta = isinstance(meta, dict) and isinstance(meta.get("nativeDevices"), list)
        meta_l = _is_hand_connected_in_meta(meta, "LEFT_HAND", 1) if has_native_meta else False
        meta_r = _is_hand_connected_in_meta(meta, "RIGHT_HAND", 2) if has_native_meta else False
        return SlimebinPrescan(
            n_total=0,
            t0_ns=0,
            t_last_ns=0,
            duration_s=0.0,
            any_l_hand_conn=False,
            any_r_hand_conn=False,
            meta_l_hand_conn=meta_l,
            meta_r_hand_conn=meta_r,
            seg_psi={},
            transitions=[],
        )

    nano = records["nano_time"]
    t0_ns = int(nano[0])
    t_last_ns = int(nano[-1])
    duration_s = (t_last_ns - t0_ns) * 1e-9

    flags = records["flags"]
    l_mask = (flags & np.uint32(HR_FLAG_L_HAND_CONN)) != 0
    if bool(np.any(l_mask)):
        l_pos = records["native"]["pos"][l_mask, 1, :]
        l_fin = np.all(np.isfinite(l_pos), axis=1)
        l_n2 = np.sum(l_pos * l_pos, axis=1)
        any_l_hand = bool(np.any(l_fin & (l_n2 > 1e-8)))
    else:
        any_l_hand = False

    r_mask = (flags & np.uint32(HR_FLAG_R_HAND_CONN)) != 0
    if bool(np.any(r_mask)):
        r_pos = records["native"]["pos"][r_mask, 2, :]
        r_fin = np.all(np.isfinite(r_pos), axis=1)
        r_n2 = np.sum(r_pos * r_pos, axis=1)
        any_r_hand = bool(np.any(r_fin & (r_n2 > 1e-8)))
    else:
        any_r_hand = False

    has_native_meta = isinstance(meta, dict) and isinstance(meta.get("nativeDevices"), list)
    meta_l_hand = (
        _is_hand_connected_in_meta(meta, "LEFT_HAND", 1) if has_native_meta else any_l_hand
    )
    meta_r_hand = (
        _is_hand_connected_in_meta(meta, "RIGHT_HAND", 2) if has_native_meta else any_r_hand
    )

    rc_arr = records["reset_counter"]
    change_idx = np.flatnonzero(rc_arr[1:] != rc_arr[:-1]) + 1
    seg_starts = np.concatenate((np.array([0], dtype=np.intp), change_idx))
    seg_ends = np.concatenate((change_idx, np.array([n_total], dtype=np.intp)))

    imu_raw = records["imu"]["raw_rot"]
    imu_adj = records["imu"]["adj_rot"]

    seg_psi: dict[int, np.ndarray] = {}
    lag = 3
    for s_idx in range(seg_starts.size):
        st = int(seg_starts[s_idx])
        en = int(seg_ends[s_idx])
        rc_val = int(rc_arr[st])
        seg_len = en - st
        psi = np.zeros(N_IMU, dtype=np.float64)
        if seg_len >= 10:
            sub = np.arange(st, en, lag, dtype=np.intp)
            if sub.size >= 2:
                r_raw = quat_to_mat3_batch_xyzw(imu_raw[sub])  # (M, 9, 3, 3)
                r_adj = quat_to_mat3_batch_xyzw(imu_adj[sub])  # (M, 9, 3, 3)
                rr0 = r_raw[:-1]
                rr1 = r_raw[1:]
                ra0 = r_adj[:-1]
                ra1 = r_adj[1:]
                # EtalonReplayRunner.java:909-918 exact horizontal angular-rate alignment
                wrx = 0.5 * (
                    np.sum(rr1[..., 2, :] * rr0[..., 1, :], axis=-1)
                    - np.sum(rr1[..., 1, :] * rr0[..., 2, :], axis=-1)
                )
                wrz = 0.5 * (
                    np.sum(rr1[..., 1, :] * rr0[..., 0, :], axis=-1)
                    - np.sum(rr1[..., 0, :] * rr0[..., 1, :], axis=-1)
                )
                wax = 0.5 * (
                    np.sum(ra1[..., 2, :] * ra0[..., 1, :], axis=-1)
                    - np.sum(ra1[..., 1, :] * ra0[..., 2, :], axis=-1)
                )
                waz = 0.5 * (
                    np.sum(ra1[..., 1, :] * ra0[..., 0, :], axis=-1)
                    - np.sum(ra1[..., 0, :] * ra0[..., 1, :], axis=-1)
                )
                c_num = np.sum(wrx * wax + wrz * waz, axis=0)
                s_num = np.sum(wrz * wax - wrx * waz, axis=0)
                nz = (c_num != 0.0) | (s_num != 0.0)
                psi = np.where(nz, np.arctan2(s_num, c_num), 0.0)
        seg_psi[rc_val] = psi

    transitions: list[RcTransition] = []
    for k in range(change_idx.size):
        f_idx = int(change_idx[k])
        prev_start = int(seg_starts[k])
        next_end = int(seg_ends[k + 1])
        frames_in_prev = f_idx - prev_start
        rc_old = int(rc_arr[f_idx - 1])
        rc_new = int(rc_arr[f_idx])
        rr = reset_map.get(rc_new)
        pre_idx = (f_idx - 2) if frames_in_prev >= 2 else (f_idx - 1)
        # pendingCountdown = 2 -> captures frame f_idx, f_idx+1, f_idx+2 (clamped to next_end - 1)
        post_idx = min(f_idx + 2, next_end - 1)
        pre_q = imu_adj[pre_idx].copy()
        post_q = imu_adj[post_idx].copy()
        true_fix = _compute_true_fix_deg(pre_q, post_q)
        transitions.append(
            RcTransition(
                frame_idx=f_idx,
                t_s=(int(nano[f_idx]) - t0_ns) * 1e-9,
                rc_old=rc_old,
                rc_new=rc_new,
                reset_type=rr.reset_type if rr is not None else "yaw",
                source=rr.source if rr is not None else "",
                pre_adj_q=pre_q,
                post_adj_q=post_q,
                true_fix_deg=true_fix,
                has_true_fix=True,
            )
        )

    return SlimebinPrescan(
        n_total=n_total,
        t0_ns=t0_ns,
        t_last_ns=t_last_ns,
        duration_s=duration_s,
        any_l_hand_conn=any_l_hand,
        any_r_hand_conn=any_r_hand,
        meta_l_hand_conn=meta_l_hand,
        meta_r_hand_conn=meta_r_hand,
        seg_psi=seg_psi,
        transitions=transitions,
    )


def _load_companion_meta(bin_path: Path) -> dict[str, Any] | None:
    meta_path = bin_path.with_suffix(".meta.json")
    if not meta_path.is_file():
        return None
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _load_companion_resets(bin_path: Path) -> tuple[list[ResetRecord], dict[int, ResetRecord]]:
    resets_path = bin_path.with_name(bin_path.stem + "_resets.jsonl")
    resets: list[ResetRecord] = []
    reset_map: dict[int, ResetRecord] = {}
    if not resets_path.is_file():
        return resets, reset_map
    for line in resets_path.read_text(encoding="utf-8").splitlines():
        tr = line.strip()
        if not tr:
            continue
        obj = json.loads(tr)
        rec = ResetRecord(
            nano_time=int(obj.get("nanoTime", 0)),
            wall_ms=int(obj.get("wallMs", 0)),
            reset_counter=int(obj.get("resetCounter", -1)),
            reset_type=str(obj.get("type", "yaw")),
            source=str(obj.get("source", "")),
        )
        resets.append(rec)
        if rec.reset_counter >= 0:
            reset_map[rec.reset_counter] = rec
    return resets, reset_map


def load_slimebin(
    path: str | Path,
    *,
    use_memmap: bool = False,
    run_prescan: bool = True,
) -> SlimebinRecording:
    """Load a ``SLIMEHR1`` ``.slimebin`` recording with companion ``.meta.json`` and ``_resets.jsonl``.

    Args:
        path: Path to ``.slimebin`` file.
        use_memmap: When True, opens payload via ``np.memmap`` (caller should
            use ``with load_slimebin(..., use_memmap=True) as rec:`` or call
            ``rec.close()``). Default False loads via ``np.frombuffer`` and
            closes the OS file handle immediately.
        run_prescan: When True (default), runs exact ``EtalonReplayRunner``
            prescan (controller presence, ``seg_psi``, and reset transitions).
    """
    bin_path = Path(path)
    file_sz = bin_path.stat().st_size
    if file_sz < SLIMEHR1_HEADER_BYTES:
        raise ValueError(f"SLIMEHR1 file too short ({file_sz} B): {bin_path}")

    with bin_path.open("rb") as f:
        hdr_bytes = f.read(SLIMEHR1_HEADER_BYTES)

    magic_raw, ver, rec_bytes, n_nat, n_imu, n_out, reserved = struct.unpack_from(
        "<8s6i", hdr_bytes, 0
    )
    if magic_raw != SLIMEHR1_MAGIC:
        raise ValueError(
            f"Invalid SLIMEHR1 magic {magic_raw!r} in {bin_path} (expected {SLIMEHR1_MAGIC!r})"
        )
    if (
        ver != SLIMEHR1_VERSION
        or rec_bytes != SLIMEHR1_RECORD_BYTES
        or n_nat != N_NATIVE
        or n_imu != N_IMU
        or n_out != N_OUT_JOINTS
    ):
        raise ValueError(
            f"Unsupported SLIMEHR1 header in {bin_path}: "
            f"ver={ver}, rec_bytes={rec_bytes}, nat={n_nat}, imu={n_imu}, out={n_out}"
        )

    header = SlimeHr1Header(
        magic=magic_raw.decode("ascii"),
        version=int(ver),
        rec_bytes=int(rec_bytes),
        n_native=int(n_nat),
        n_imu=int(n_imu),
        n_out_joints=int(n_out),
        reserved=int(reserved),
    )

    payload_bytes = file_sz - SLIMEHR1_HEADER_BYTES
    n_rec = payload_bytes // SLIMEHR1_RECORD_BYTES
    mm: np.memmap | None = None
    if n_rec == 0:
        records = np.empty(0, dtype=SLIMEHR1_REC_DTYPE)
    elif use_memmap:
        mm = np.memmap(
            bin_path,
            dtype=SLIMEHR1_REC_DTYPE,
            mode="r",
            offset=SLIMEHR1_HEADER_BYTES,
            shape=(n_rec,),
        )
        records = mm
    else:
        raw_bytes = bin_path.read_bytes()
        usable = memoryview(raw_bytes)[
            SLIMEHR1_HEADER_BYTES : SLIMEHR1_HEADER_BYTES + n_rec * SLIMEHR1_RECORD_BYTES
        ]
        records = np.frombuffer(usable, dtype=SLIMEHR1_REC_DTYPE).copy()

    meta = _load_companion_meta(bin_path)
    resets, reset_map = _load_companion_resets(bin_path)

    if run_prescan:
        prescan = _prescan_records(records, meta, reset_map)
    else:
        t0 = int(records["nano_time"][0]) if n_rec > 0 else 0
        t_last = int(records["nano_time"][-1]) if n_rec > 0 else 0
        has_native_meta = isinstance(meta, dict) and isinstance(meta.get("nativeDevices"), list)
        meta_l = _is_hand_connected_in_meta(meta, "LEFT_HAND", 1) if has_native_meta else False
        meta_r = _is_hand_connected_in_meta(meta, "RIGHT_HAND", 2) if has_native_meta else False
        prescan = SlimebinPrescan(
            n_total=n_rec,
            t0_ns=t0,
            t_last_ns=t_last,
            duration_s=(t_last - t0) * 1e-9 if n_rec > 0 else 0.0,
            any_l_hand_conn=meta_l,
            any_r_hand_conn=meta_r,
            meta_l_hand_conn=meta_l,
            meta_r_hand_conn=meta_r,
            seg_psi={},
            transitions=[],
        )

    return SlimebinRecording(
        path=bin_path,
        header=header,
        records=records,
        meta=meta,
        resets=resets,
        reset_map=reset_map,
        prescan=prescan,
        _memmap=mm,
    )


# ---------------------------------------------------------------------------
# SLIMELV2 / SLIMELV1 reader & writer (100% byte-exact with EtalonReplayRunner)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SlimeLv2Header:
    """Decoded 32-byte ``SLIMELV2`` (or ``SLIMELV1``) binary dump header."""

    magic: str
    version: int
    rec_bytes: int
    n_bones: int
    n_imus: int
    layout: int
    stride: int


@dataclass
class SlimeLv2Dump:
    """Decoded ``SLIMELV2`` (or legacy ``SLIMELV1``) binary pose & telemetry dump."""

    header: SlimeLv2Header
    n_frames: int
    has_v2: bool
    records: np.ndarray
    t_s: np.ndarray
    frame_idx: np.ndarray
    rc: np.ndarray
    bones: np.ndarray  # (N, 18, 10) float64: head3, tail3, quat_xyzw4
    head_pos: np.ndarray  # (N, 18, 3) float64
    tail_pos: np.ndarray  # (N, 18, 3) float64
    quat_xyzw: np.ndarray  # (N, 18, 4) float64
    applied_yaw_deg: np.ndarray
    target_yaw_deg: np.ndarray
    ah_state_code: np.ndarray
    live_flags: np.ndarray
    floor_gain: np.ndarray
    n_green: np.ndarray
    u_hat_live: np.ndarray | None = None
    edge_min_eig: np.ndarray | None = None
    online_mount_deg: np.ndarray | None = None
    seated_applied_deg: np.ndarray | None = None
    seated_est_dpm: np.ndarray | None = None
    hd_weight: np.ndarray | None = None
    svf_node_info: np.ndarray | None = None
    computed_leg_pos: np.ndarray | None = None
    leg_tweaks_blend: np.ndarray | None = None
    raw_nans: int = 0
    status_json: dict[str, Any] | None = None

    def to_compare_dict(self) -> dict[str, Any]:
        """Return dict schema matching ``tools/compare_live_vs_reference.py:load_live_pose_bin``."""
        return {
            "magic": self.header.magic,
            "version": self.header.version,
            "has_v2": self.has_v2,
            "n_frames": self.n_frames,
            "layout": self.header.layout,
            "stride": self.header.stride,
            "t_s": self.t_s,
            "frame_idx": self.frame_idx,
            "rc": self.rc,
            "head_pos": self.head_pos,
            "tail_pos": self.tail_pos,
            "quat_xyzw": self.quat_xyzw,
            "applied_yaw_deg": self.applied_yaw_deg,
            "target_yaw_deg": self.target_yaw_deg,
            "ah_state_code": self.ah_state_code,
            "live_flags": self.live_flags,
            "floor_gain": self.floor_gain,
            "n_green": self.n_green,
            "u_hat_live": self.u_hat_live,
            "edge_min_eig": self.edge_min_eig,
            "online_mount_deg": self.online_mount_deg,
            "seated_applied_deg": self.seated_applied_deg,
            "seated_est_dpm": self.seated_est_dpm,
            "hd_weight": self.hd_weight,
            "svf_node_info": self.svf_node_info,
            "computed_leg_pos": self.computed_leg_pos,
            "leg_tweaks_blend": self.leg_tweaks_blend,
            "status_json": self.status_json,
            "_precomputed_live_nans": self.raw_nans,
        }


def read_slimelv2(path: str | Path) -> SlimeLv2Dump:
    """Read a ``SLIMELV2`` (1288 B/f) or legacy ``SLIMELV1`` (824 B/f) dump.

    Byte-exact compatible with ``EtalonReplayRunner.java`` and
    ``tools/compare_live_vs_reference.py:load_live_pose_bin``. Releases any
    Windows memmap handle immediately before returning.
    """
    p = Path(path)
    file_sz = p.stat().st_size
    if file_sz < SLIMELV2_HEADER_BYTES:
        raise ValueError(f"Live pose dump too small: {p} ({file_sz} B)")

    with p.open("rb") as f:
        hdr_bytes = f.read(SLIMELV2_HEADER_BYTES)

    magic_raw, ver, rec_bytes, n_bones, n_imus, layout, stride = struct.unpack_from(
        "<8s6i", hdr_bytes, 0
    )
    magic = magic_raw.decode("ascii", errors="replace")
    if n_bones != N_DUMP_BONES or n_imus != N_DUMP_IMUS:
        raise ValueError(f"Unsupported skeleton dims in {p}: bones={n_bones}, imus={n_imus}")

    if magic_raw == SLIMELV2_MAGIC:
        if ver != SLIMELV2_VERSION or rec_bytes != SLIMELV2_RECORD_BYTES:
            raise ValueError(f"Unsupported SLIMELV2 header in {p}: ver={ver}, rec={rec_bytes}")
        dtype = SLIMELV2_REC_DTYPE
        has_v2 = True
    elif magic_raw == SLIMELV1_MAGIC:
        if ver != SLIMELV1_VERSION or rec_bytes != SLIMELV1_RECORD_BYTES:
            raise ValueError(f"Unsupported SLIMELV1 header in {p}: ver={ver}, rec={rec_bytes}")
        dtype = SLIMELV1_REC_DTYPE
        has_v2 = False
    else:
        raise ValueError(f"Invalid magic {magic!r} in {p} (expected SLIMELV2 or SLIMELV1)")

    payload_bytes = file_sz - SLIMELV2_HEADER_BYTES
    if payload_bytes % rec_bytes != 0:
        raise ValueError(
            f"Truncated {magic} payload in {p}: {payload_bytes} B not divisible by {rec_bytes}"
        )
    n_frames = payload_bytes // rec_bytes

    mm: np.memmap | None = None
    if n_frames > 0:
        mm = np.memmap(
            p,
            dtype=dtype,
            mode="r",
            offset=SLIMELV2_HEADER_BYTES,
            shape=(n_frames,),
        )
        arr: np.ndarray = mm
    else:
        arr = np.empty(0, dtype=dtype)

    try:
        nan_fields: tuple[str, ...] = (
            "t_s",
            "bones",
            "applied_yaw_deg",
            "target_yaw_deg",
            "floor_gain",
        )
        if has_v2:
            nan_fields = nan_fields + (
                "u_hat_live",
                "edge_min_eig",
                "online_mount_deg",
                "seated_applied_deg",
                "seated_est_dpm",
                "hd_weight",
                "svf_node_info",
                "computed_leg_pos",
                "leg_tweaks_blend",
            )
        raw_nans = 0
        for fk in nan_fields:
            raw_nans += int(np.sum(~np.isfinite(arr[fk])))

        records_copy = np.array(arr, dtype=dtype, copy=True)
        bones = arr["bones"].astype(np.float64, copy=True)
        dump = SlimeLv2Dump(
            header=SlimeLv2Header(
                magic=magic,
                version=int(ver),
                rec_bytes=int(rec_bytes),
                n_bones=int(n_bones),
                n_imus=int(n_imus),
                layout=int(layout),
                stride=int(stride),
            ),
            n_frames=int(n_frames),
            has_v2=has_v2,
            records=records_copy,
            t_s=arr["t_s"].astype(np.float64, copy=True),
            frame_idx=arr["frame_idx"].astype(np.int32, copy=True),
            rc=arr["rc"].astype(np.int32, copy=True),
            bones=bones,
            head_pos=bones[:, :, 0:3],
            tail_pos=bones[:, :, 3:6],
            quat_xyzw=bones[:, :, 6:10],
            applied_yaw_deg=arr["applied_yaw_deg"].astype(np.float64, copy=True),
            target_yaw_deg=arr["target_yaw_deg"].astype(np.float64, copy=True),
            ah_state_code=arr["ah_state_code"].astype(np.int32, copy=True),
            live_flags=arr["live_flags"].astype(np.int32, copy=True),
            floor_gain=arr["floor_gain"].astype(np.float64, copy=True),
            n_green=arr["n_green"].astype(np.int32, copy=True),
            u_hat_live=arr["u_hat_live"].astype(np.float64, copy=True) if has_v2 else None,
            edge_min_eig=arr["edge_min_eig"].astype(np.float64, copy=True) if has_v2 else None,
            online_mount_deg=arr["online_mount_deg"].astype(np.float64, copy=True) if has_v2 else None,
            seated_applied_deg=arr["seated_applied_deg"].astype(np.float64, copy=True) if has_v2 else None,
            seated_est_dpm=arr["seated_est_dpm"].astype(np.float64, copy=True) if has_v2 else None,
            hd_weight=arr["hd_weight"].astype(np.float64, copy=True) if has_v2 else None,
            svf_node_info=arr["svf_node_info"].astype(np.float64, copy=True) if has_v2 else None,
            computed_leg_pos=arr["computed_leg_pos"].astype(np.float64, copy=True) if has_v2 else None,
            leg_tweaks_blend=arr["leg_tweaks_blend"].astype(np.float64, copy=True) if has_v2 else None,
            raw_nans=raw_nans,
            status_json=None,
        )
    finally:
        if mm is not None:
            mmap_obj = getattr(mm, "_mmap", None)
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except Exception:
                    pass
            del mm

    status_path = Path(str(p) + ".status.json")
    if status_path.is_file():
        try:
            dump.status_json = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            dump.status_json = None
    return dump


def pack_slimelv2_header(layout: int = 9, stride: int = 1) -> bytes:
    """Pack exact 32-byte little-endian ``SLIMELV2`` header (``EtalonReplayRunner.java:1861-1870``)."""
    return struct.pack(
        "<8s6i",
        SLIMELV2_MAGIC,
        SLIMELV2_VERSION,
        SLIMELV2_RECORD_BYTES,
        N_DUMP_BONES,
        N_DUMP_IMUS,
        int(layout),
        int(stride),
    )


def write_slimelv2(
    path: str | Path,
    data: SlimeLv2Dump | np.ndarray | None = None,
    *,
    layout: int = 9,
    stride: int = 1,
    t_s: np.ndarray | None = None,
    frame_idx: np.ndarray | None = None,
    rc: np.ndarray | None = None,
    bones: np.ndarray | None = None,
    applied_yaw_deg: np.ndarray | None = None,
    target_yaw_deg: np.ndarray | None = None,
    ah_state_code: np.ndarray | None = None,
    live_flags: np.ndarray | None = None,
    floor_gain: np.ndarray | None = None,
    n_green: np.ndarray | None = None,
    u_hat_live: np.ndarray | None = None,
    edge_min_eig: np.ndarray | None = None,
    online_mount_deg: np.ndarray | None = None,
    seated_applied_deg: np.ndarray | None = None,
    seated_est_dpm: np.ndarray | None = None,
    hd_weight: np.ndarray | None = None,
    svf_node_info: np.ndarray | None = None,
    computed_leg_pos: np.ndarray | None = None,
    leg_tweaks_blend: np.ndarray | None = None,
) -> Path:
    """Write a byte-exact ``SLIMELV2`` binary dump from a ``SlimeLv2Dump``, structured array, or field arrays."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(data, SlimeLv2Dump):
        hdr_layout = data.header.layout
        hdr_stride = data.header.stride
        if data.has_v2 and data.records.dtype == SLIMELV2_REC_DTYPE:
            recs = np.ascontiguousarray(data.records, dtype=SLIMELV2_REC_DTYPE)
        else:
            recs = np.zeros(data.n_frames, dtype=SLIMELV2_REC_DTYPE)
            recs["t_s"] = data.t_s
            recs["frame_idx"] = data.frame_idx
            recs["rc"] = data.rc
            recs["bones"] = data.bones.astype(np.float32)
            recs["applied_yaw_deg"] = data.applied_yaw_deg.astype(np.float32)
            recs["target_yaw_deg"] = data.target_yaw_deg.astype(np.float32)
            recs["ah_state_code"] = data.ah_state_code
            recs["live_flags"] = data.live_flags
            recs["floor_gain"] = data.floor_gain.astype(np.float32)
            recs["n_green"] = data.n_green
            if data.u_hat_live is not None:
                recs["u_hat_live"] = data.u_hat_live.astype(np.float32)
            if data.edge_min_eig is not None:
                recs["edge_min_eig"] = data.edge_min_eig.astype(np.float32)
            if data.online_mount_deg is not None:
                recs["online_mount_deg"] = data.online_mount_deg.astype(np.float32)
            if data.seated_applied_deg is not None:
                recs["seated_applied_deg"] = data.seated_applied_deg.astype(np.float32)
            if data.seated_est_dpm is not None:
                recs["seated_est_dpm"] = data.seated_est_dpm.astype(np.float32)
            if data.hd_weight is not None:
                recs["hd_weight"] = data.hd_weight.astype(np.float32)
            if data.svf_node_info is not None:
                recs["svf_node_info"] = data.svf_node_info.astype(np.float32)
            if data.computed_leg_pos is not None:
                recs["computed_leg_pos"] = data.computed_leg_pos.astype(np.float32)
            if data.leg_tweaks_blend is not None:
                recs["leg_tweaks_blend"] = data.leg_tweaks_blend.astype(np.float32)
    elif isinstance(data, np.ndarray) and data.dtype == SLIMELV2_REC_DTYPE:
        hdr_layout = int(layout)
        hdr_stride = int(stride)
        recs = np.ascontiguousarray(data, dtype=SLIMELV2_REC_DTYPE)
    else:
        if t_s is None or bones is None:
            raise ValueError("write_slimelv2 requires either data or (t_s, bones) arrays")
        t_arr = np.asarray(t_s, dtype=np.float64)
        n_frames = int(t_arr.shape[0])
        hdr_layout = int(layout)
        hdr_stride = int(stride)
        recs = np.zeros(n_frames, dtype=SLIMELV2_REC_DTYPE)
        recs["t_s"] = t_arr
        recs["frame_idx"] = (
            np.arange(n_frames, dtype=np.int32)
            if frame_idx is None
            else np.asarray(frame_idx, dtype=np.int32)
        )
        if rc is not None:
            recs["rc"] = np.asarray(rc, dtype=np.int32)
        recs["bones"] = np.asarray(bones, dtype=np.float32)
        if applied_yaw_deg is not None:
            recs["applied_yaw_deg"] = np.asarray(applied_yaw_deg, dtype=np.float32)
        if target_yaw_deg is not None:
            recs["target_yaw_deg"] = np.asarray(target_yaw_deg, dtype=np.float32)
        if ah_state_code is not None:
            recs["ah_state_code"] = np.asarray(ah_state_code, dtype=np.int32)
        else:
            recs["ah_state_code"] = -1
        if live_flags is not None:
            recs["live_flags"] = np.asarray(live_flags, dtype=np.int32)
        if floor_gain is not None:
            recs["floor_gain"] = np.asarray(floor_gain, dtype=np.float32)
        if n_green is not None:
            recs["n_green"] = np.asarray(n_green, dtype=np.int32)
        if u_hat_live is not None:
            recs["u_hat_live"] = np.asarray(u_hat_live, dtype=np.float32)
        if edge_min_eig is not None:
            recs["edge_min_eig"] = np.asarray(edge_min_eig, dtype=np.float32)
        if online_mount_deg is not None:
            recs["online_mount_deg"] = np.asarray(online_mount_deg, dtype=np.float32)
        if seated_applied_deg is not None:
            recs["seated_applied_deg"] = np.asarray(seated_applied_deg, dtype=np.float32)
        if seated_est_dpm is not None:
            recs["seated_est_dpm"] = np.asarray(seated_est_dpm, dtype=np.float32)
        if hd_weight is not None:
            recs["hd_weight"] = np.asarray(hd_weight, dtype=np.float32)
        if svf_node_info is not None:
            recs["svf_node_info"] = np.asarray(svf_node_info, dtype=np.float32)
        if computed_leg_pos is not None:
            recs["computed_leg_pos"] = np.asarray(computed_leg_pos, dtype=np.float32)
        if leg_tweaks_blend is not None:
            recs["leg_tweaks_blend"] = np.asarray(leg_tweaks_blend, dtype=np.float32)

    with out_path.open("wb") as f:
        f.write(pack_slimelv2_header(hdr_layout, hdr_stride))
        if recs.size > 0:
            f.write(recs.tobytes())
    return out_path


# ---------------------------------------------------------------------------
# Duck-typed skeleton bone & computed leg extraction for SLIMELV2
# ---------------------------------------------------------------------------


def _get_attr_any(obj: Any, names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def _call_or_get(obj: Any, names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        if hasattr(obj, name):
            val = getattr(obj, name)
            return val() if callable(val) else val
    return default


def _bone_head_pos(bone: Any) -> Vector3:
    return _call_or_get(bone, ("get_position", "getPosition", "position"), Vector3.NULL)


def _bone_tail_pos(bone: Any) -> Vector3:
    return _call_or_get(bone, ("get_tail_position", "getTailPosition", "tail_position"), Vector3.NULL)


def _bone_global_rot(bone: Any) -> Quaternion:
    return _call_or_get(
        bone, ("get_global_rotation", "getGlobalRotation", "global_rotation"), Quaternion.IDENTITY
    )


def _bone_rot_offset(bone: Any) -> Quaternion:
    return _call_or_get(
        bone, ("get_rotation_offset", "getRotationOffset", "rotation_offset", "rotationOffset"), Quaternion.IDENTITY
    )


def _resolve_dump_bones(skeleton: Any) -> tuple[tuple[Any, Any, Any], ...]:
    out: list[tuple[Any, Any, Any]] = []
    for attr_pair in _DUMP_BONE_ATTRS:
        bone = _get_attr_any(skeleton, attr_pair)
        if bone is not None and hasattr(bone, "headNode"):
            out.append((bone, bone.headNode.worldTransform, bone.tailNode.worldTransform))
        else:
            out.append((bone, None, None))
    return tuple(out)


def _resolve_computed_leg_pairs(skeleton: Any) -> tuple[tuple[Any, Any, Any], ...]:
    out: list[tuple[Any, Any, Any]] = []
    for trk_attrs, bone_attrs in _COMPUTED_LEG_ATTRS:
        trk = _get_attr_any(skeleton, trk_attrs)
        bone = _get_attr_any(skeleton, bone_attrs)
        twt = bone.tailNode.worldTransform if (bone is not None and hasattr(bone, "tailNode")) else None
        out.append((trk, bone, twt))
    return tuple(out)


def _fill_dump_bones_into_list(
    bones: tuple[tuple[Any, Any, Any], ...], dst: list[float], off: int
) -> None:
    """Fill 180 bone floats into ``dst[off : off + 180]`` (zero NumPy/hasattr overhead)."""
    q_id = _Q_ID
    sqrt = _sqrt
    isfinite = _isfinite
    base = off
    for bone, hwt, twt in bones:
        if bone is None:
            dst[base] = 0.0
            dst[base + 1] = 0.0
            dst[base + 2] = 0.0
            dst[base + 3] = 0.0
            dst[base + 4] = 0.0
            dst[base + 5] = 0.0
            dst[base + 6] = 0.0
            dst[base + 7] = 0.0
            dst[base + 8] = 0.0
            dst[base + 9] = 1.0
            base += 10
            continue
        if hwt is not None:
            hp = hwt.translation
            tp = twt.translation
            gq = hwt.rotation
            oq = bone.rotationOffset
        else:
            hp = _bone_head_pos(bone)
            tp = _bone_tail_pos(bone)
            gq = _bone_global_rot(bone)
            oq = _bone_rot_offset(bone)
        gx = gq.x
        gy = gq.y
        gz = gq.z
        gw = gq.w
        if oq is q_id or (oq.w == 1.0 and oq.x == 0.0 and oq.y == 0.0 and oq.z == 0.0):
            qx, qy, qz, qw = gx, gy, gz, gw
        else:
            ox = oq.x
            oy = oq.y
            oz = oq.z
            ow = oq.w
            qw = gw * ow + gx * ox + gy * oy + gz * oz
            qx = -gw * ox + gx * ow - gy * oz + gz * oy
            qy = -gw * oy + gx * oz + gy * ow - gz * ox
            qz = -gw * oz - gx * oy + gy * ox + gz * ow
        n2 = qw * qw + qx * qx + qy * qy + qz * qz
        if n2 > 1e-12 and isfinite(n2):
            inv = 1.0 / sqrt(n2)
            qx *= inv
            qy *= inv
            qz *= inv
            qw *= inv
        else:
            qx = 0.0
            qy = 0.0
            qz = 0.0
            qw = 1.0
        dst[base] = hp.x
        dst[base + 1] = hp.y
        dst[base + 2] = hp.z
        dst[base + 3] = tp.x
        dst[base + 4] = tp.y
        dst[base + 5] = tp.z
        dst[base + 6] = qx
        dst[base + 7] = qy
        dst[base + 8] = qz
        dst[base + 9] = qw
        base += 10


def _fill_computed_leg_pos_into_list(
    pairs: tuple[tuple[Any, Any, Any], ...], dst: list[float], off: int
) -> None:
    """Fill 15 computed leg position floats into ``dst[off : off + 15]``."""
    isfinite = _isfinite
    base = off
    for trk, bone, twt in pairs:
        pos = None
        if trk is not None:
            pos = getattr(trk, "position", None)
            if pos is None:
                pos = _call_or_get(trk, ("get_position", "getPosition"))
        if (
            pos is None
            or not isfinite(pos.x)
            or not isfinite(pos.y)
            or not isfinite(pos.z)
        ):
            if twt is not None:
                pos = twt.translation
            elif bone is not None:
                pos = _bone_tail_pos(bone)
            else:
                pos = _V3_NULL
        dst[base] = pos.x
        dst[base + 1] = pos.y
        dst[base + 2] = pos.z
        base += 3


def extract_dump_bones(skeleton: Any, out: np.ndarray | None = None) -> np.ndarray:
    """Extract exact ``(18, 10)`` float32 bone array matching ``EtalonReplayRunner.writeLivePoseFrame`` (L4243-4287).

    Per bone: ``[head_x, head_y, head_z, tail_x, tail_y, tail_z, qx, qy, qz, qw]``
    where ``q = (bone.getGlobalRotation() * bone.rotationOffset.inv()).unit()``.
    """
    arr = np.empty((N_DUMP_BONES, 10), dtype=np.float32) if out is None else out
    q_id = _Q_ID
    sqrt = _sqrt
    isfinite = _isfinite
    for idx, attr_pair in enumerate(_DUMP_BONE_ATTRS):
        bone = _get_attr_any(skeleton, attr_pair)
        if bone is None:
            arr[idx, :6] = 0.0
            arr[idx, 6:9] = 0.0
            arr[idx, 9] = 1.0
            continue
        hn = getattr(bone, "headNode", None)
        if hn is not None:
            hwt = hn.worldTransform
            hp = hwt.translation
            tp = bone.tailNode.worldTransform.translation
            gq = hwt.rotation
            oq = bone.rotationOffset
        else:
            hp = _bone_head_pos(bone)
            tp = _bone_tail_pos(bone)
            gq = _bone_global_rot(bone)
            oq = _bone_rot_offset(bone)
        gx, gy, gz, gw = gq.x, gq.y, gq.z, gq.w
        if oq is q_id or (oq.w == 1.0 and oq.x == 0.0 and oq.y == 0.0 and oq.z == 0.0):
            qx, qy, qz, qw = gx, gy, gz, gw
        else:
            ox, oy, oz, ow = oq.x, oq.y, oq.z, oq.w
            qw = gw * ow + gx * ox + gy * oy + gz * oz
            qx = -gw * ox + gx * ow - gy * oz + gz * oy
            qy = -gw * oy + gx * oz + gy * ow - gz * ox
            qz = -gw * oz - gx * oy + gy * ox + gz * ow
        n2 = qw * qw + qx * qx + qy * qy + qz * qz
        if n2 > 1e-12 and isfinite(n2):
            inv = 1.0 / sqrt(n2)
            qx *= inv
            qy *= inv
            qz *= inv
            qw *= inv
        else:
            qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0

        arr[idx, 0] = hp.x
        arr[idx, 1] = hp.y
        arr[idx, 2] = hp.z
        arr[idx, 3] = tp.x
        arr[idx, 4] = tp.y
        arr[idx, 5] = tp.z
        arr[idx, 6] = qx
        arr[idx, 7] = qy
        arr[idx, 8] = qz
        arr[idx, 9] = qw
    return arr


def extract_computed_leg_pos(skeleton: Any, out: np.ndarray | None = None) -> np.ndarray:
    """Extract exact ``(5, 3)`` float32 leg positions matching ``EtalonReplayRunner.java:4195-4203, 4359-4362``."""
    arr = np.empty((N_COMPUTED_LEG_POS, 3), dtype=np.float32) if out is None else out
    isfinite = _isfinite
    for idx, (trk_attrs, bone_attrs) in enumerate(_COMPUTED_LEG_ATTRS):
        trk = _get_attr_any(skeleton, trk_attrs)
        pos = None
        if trk is not None:
            pos = getattr(trk, "position", None)
            if pos is None:
                pos = _call_or_get(trk, ("get_position", "getPosition"))
        if (
            pos is None
            or not isfinite(pos.x)
            or not isfinite(pos.y)
            or not isfinite(pos.z)
        ):
            bone = _get_attr_any(skeleton, bone_attrs)
            if bone is not None:
                tn = getattr(bone, "tailNode", None)
                pos = tn.worldTransform.translation if tn is not None else _bone_tail_pos(bone)
            else:
                pos = _V3_NULL
        arr[idx, 0] = pos.x
        arr[idx, 1] = pos.y
        arr[idx, 2] = pos.z
    return arr


class SlimeLv2Writer:
    """Buffered streaming ``SLIMELV2`` writer (explicit resource lifecycle, zero globals)."""

    def __init__(
        self,
        path: str | Path,
        *,
        layout: int = 9,
        stride: int = 1,
        chunk_frames: int = 512,
    ) -> None:
        self.path: Path = Path(path)
        self.layout: int = int(layout)
        self.stride: int = int(stride)
        self._chunk_cap: int = max(1, int(chunk_frames))
        self._raw_buf: bytearray = bytearray(self._chunk_cap * SLIMELV2_RECORD_BYTES)
        self._pack_args: list[Any] = [0.0] * 321
        self._buf_len: int = 0
        self.frames_written: int = 0
        self._fp: Any = None
        self._cached_skel_ref: Any = None
        self._cached_bones: tuple[Any, ...] = ()
        self._cached_leg_pairs: tuple[tuple[Any, Any, Any], ...] = ()

    def open(self) -> SlimeLv2Writer:
        if self._fp is not None:
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open("wb")
        self._fp.write(pack_slimelv2_header(self.layout, self.stride))
        self._buf_len = 0
        self.frames_written = 0
        return self

    def flush(self) -> None:
        if self._fp is not None and self._buf_len > 0:
            self._fp.write(memoryview(self._raw_buf)[: self._buf_len * SLIMELV2_RECORD_BYTES])
            self._buf_len = 0

    def close(self) -> None:
        if self._fp is not None:
            try:
                self.flush()
            finally:
                self._fp.close()
                self._fp = None
        self._cached_skel_ref = None
        self._cached_bones = ()
        self._cached_leg_pairs = ()

    def __enter__(self) -> SlimeLv2Writer:
        return self.open()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def write_replay_frame(
        self,
        *,
        t_s: float,
        frame_idx: int,
        rc: int,
        skeleton: Any,
        applied_yaw_deg: Sequence[float] | np.ndarray | None,
        target_yaw_deg: Sequence[float] | np.ndarray | None,
        ah_state_code: int,
        live_flags: int,
        floor_gain: float,
        n_green: int,
        u_hat_edges8: Sequence[Any] | None,
        edge_min_eig: Sequence[float] | np.ndarray | None,
        online_mount_deg: Sequence[float] | np.ndarray | None,
        seated_applied_deg: Sequence[float] | np.ndarray | None,
        seated_est_dpm: Sequence[float] | np.ndarray | None,
        hd_weight: Sequence[float] | np.ndarray | None,
        svf_node_info: Sequence[float] | np.ndarray | None,
        leg_tweaks_blend: float,
    ) -> None:
        """Fast direct-to-bytearray ``SLIMELV2`` frame writer (zero per-frame NumPy allocs)."""
        if self._fp is None:
            raise RuntimeError("SlimeLv2Writer is not open")

        if skeleton is not self._cached_skel_ref:
            self._cached_skel_ref = skeleton
            self._cached_bones = _resolve_dump_bones(skeleton)
            self._cached_leg_pairs = _resolve_computed_leg_pairs(skeleton)

        args = self._pack_args
        args[0] = float(t_s)
        args[1] = int(frame_idx)
        args[2] = int(rc)
        # [3..183): 180 bone floats
        _fill_dump_bones_into_list(self._cached_bones, args, 3)

        # [183..192): applied_yaw_deg (9)
        if applied_yaw_deg is None:
            args[183:192] = _ZERO_9F
        else:
            for k in range(9):
                args[183 + k] = float(applied_yaw_deg[k])
        # [192..201): target_yaw_deg (9)
        if target_yaw_deg is None:
            args[192:201] = _ZERO_9F
        else:
            for k in range(9):
                args[192 + k] = float(target_yaw_deg[k])

        args[201] = int(ah_state_code)
        args[202] = int(live_flags)
        args[203] = float(floor_gain)
        args[204] = int(n_green)

        # [205..253): u_hat_live (8 x 6 = 48)
        if u_hat_edges8 is None:
            args[205:253] = _ZERO_48F
        else:
            p = 205
            for e_i in range(8):
                ue = u_hat_edges8[e_i]
                args[p] = float(ue[0])
                args[p + 1] = float(ue[1])
                args[p + 2] = float(ue[2])
                args[p + 3] = float(ue[3])
                args[p + 4] = float(ue[4])
                args[p + 5] = float(ue[5])
                p += 6

        # [253..262): edge_min_eig (9)
        if edge_min_eig is None:
            args[253:262] = _ZERO_9F
        else:
            for k in range(9):
                args[253 + k] = float(edge_min_eig[k])

        # [262..269): online_mount_deg (7)
        if online_mount_deg is None:
            args[262:269] = _ZERO_7F
        else:
            for k in range(7):
                args[262 + k] = float(online_mount_deg[k])

        # [269..278): seated_applied_deg (9)
        if seated_applied_deg is None:
            args[269:278] = _ZERO_9F
        else:
            n_sa = len(seated_applied_deg)
            for k in range(9):
                args[269 + k] = float(seated_applied_deg[k]) if k < n_sa else 0.0

        # [278..287): seated_est_dpm (9)
        if seated_est_dpm is None:
            args[278:287] = _ZERO_9F
        else:
            n_se = len(seated_est_dpm)
            for k in range(9):
                args[278 + k] = float(seated_est_dpm[k]) if k < n_se else 0.0

        # [287..296): hd_weight (9)
        if hd_weight is None:
            args[287:296] = _ZERO_9F
        else:
            for k in range(9):
                args[287 + k] = float(hd_weight[k])

        # [296..305): svf_node_info (9)
        if svf_node_info is None:
            args[296:305] = _ZERO_9F
        else:
            for k in range(9):
                args[296 + k] = float(svf_node_info[k])

        # [305..320): computed_leg_pos (15)
        _fill_computed_leg_pos_into_list(self._cached_leg_pairs, args, 305)
        args[320] = float(leg_tweaks_blend)

        _lv2_pack_into(self._raw_buf, self._buf_len * SLIMELV2_RECORD_BYTES, *args)
        self._buf_len += 1
        self.frames_written += 1
        if self._buf_len >= self._chunk_cap:
            self.flush()

    def write_frame(
        self,
        *,
        t_s: float,
        frame_idx: int,
        rc: int,
        bones: np.ndarray,
        applied_yaw_deg: np.ndarray | None = None,
        target_yaw_deg: np.ndarray | None = None,
        ah_state_code: int = -1,
        live_flags: int = 0,
        floor_gain: float = 0.0,
        n_green: int = 0,
        u_hat_live: np.ndarray | None = None,
        edge_min_eig: np.ndarray | None = None,
        online_mount_deg: np.ndarray | None = None,
        seated_applied_deg: np.ndarray | None = None,
        seated_est_dpm: np.ndarray | None = None,
        hd_weight: np.ndarray | None = None,
        svf_node_info: np.ndarray | None = None,
        computed_leg_pos: np.ndarray | None = None,
        leg_tweaks_blend: float = 0.0,
    ) -> None:
        if self._fp is None:
            raise RuntimeError("SlimeLv2Writer is not open")
        args = self._pack_args
        args[0] = float(t_s)
        args[1] = int(frame_idx)
        args[2] = int(rc)
        args[3:183] = np.asarray(bones, dtype=np.float32).reshape(180).tolist()
        args[183:192] = (
            _ZERO_9F
            if applied_yaw_deg is None
            else np.asarray(applied_yaw_deg, dtype=np.float32).reshape(9).tolist()
        )
        args[192:201] = (
            _ZERO_9F
            if target_yaw_deg is None
            else np.asarray(target_yaw_deg, dtype=np.float32).reshape(9).tolist()
        )
        args[201] = int(ah_state_code)
        args[202] = int(live_flags)
        args[203] = float(floor_gain)
        args[204] = int(n_green)
        args[205:253] = (
            _ZERO_48F
            if u_hat_live is None
            else np.asarray(u_hat_live, dtype=np.float32).reshape(48).tolist()
        )
        args[253:262] = (
            _ZERO_9F
            if edge_min_eig is None
            else np.asarray(edge_min_eig, dtype=np.float32).reshape(9).tolist()
        )
        args[262:269] = (
            _ZERO_7F
            if online_mount_deg is None
            else np.asarray(online_mount_deg, dtype=np.float32).reshape(7).tolist()
        )
        args[269:278] = (
            _ZERO_9F
            if seated_applied_deg is None
            else np.asarray(seated_applied_deg, dtype=np.float32).reshape(9).tolist()
        )
        args[278:287] = (
            _ZERO_9F
            if seated_est_dpm is None
            else np.asarray(seated_est_dpm, dtype=np.float32).reshape(9).tolist()
        )
        args[287:296] = (
            _ZERO_9F
            if hd_weight is None
            else np.asarray(hd_weight, dtype=np.float32).reshape(9).tolist()
        )
        args[296:305] = (
            _ZERO_9F
            if svf_node_info is None
            else np.asarray(svf_node_info, dtype=np.float32).reshape(9).tolist()
        )
        args[305:320] = (
            _ZERO_15F
            if computed_leg_pos is None
            else np.asarray(computed_leg_pos, dtype=np.float32).reshape(15).tolist()
        )
        args[320] = float(leg_tweaks_blend)

        _lv2_pack_into(self._raw_buf, self._buf_len * SLIMELV2_RECORD_BYTES, *args)
        self._buf_len += 1
        self.frames_written += 1
        if self._buf_len >= self._chunk_cap:
            self.flush()

    def write_skeleton_frame(
        self,
        *,
        t_s: float,
        frame_idx: int,
        rc: int,
        skeleton: Any,
        applied_yaw_deg: np.ndarray | None = None,
        target_yaw_deg: np.ndarray | None = None,
        ah_state_code: int = -1,
        live_flags: int = 0,
        floor_gain: float = 0.0,
        n_green: int = 0,
        u_hat_live: np.ndarray | None = None,
        edge_min_eig: np.ndarray | None = None,
        online_mount_deg: np.ndarray | None = None,
        seated_applied_deg: np.ndarray | None = None,
        seated_est_dpm: np.ndarray | None = None,
        hd_weight: np.ndarray | None = None,
        svf_node_info: np.ndarray | None = None,
        leg_tweaks_blend: float | None = None,
    ) -> None:
        """Extract 18 bones + 5 computed leg positions directly from ``skeleton`` and write frame."""
        bones = extract_dump_bones(skeleton)
        leg_pos = extract_computed_leg_pos(skeleton)
        if leg_tweaks_blend is None:
            lt = _get_attr_any(skeleton, ("leg_tweaks", "legTweaks"))
            if lt is not None:
                leg_tweaks_blend = float(
                    _call_or_get(
                        lt,
                        ("get_standing_blend_for_test", "getStandingBlendForTest", "standing_blend", "standingBlend"),
                        0.0,
                    )
                )
            else:
                leg_tweaks_blend = 0.0
        self.write_frame(
            t_s=t_s,
            frame_idx=frame_idx,
            rc=rc,
            bones=bones,
            applied_yaw_deg=applied_yaw_deg,
            target_yaw_deg=target_yaw_deg,
            ah_state_code=ah_state_code,
            live_flags=live_flags,
            floor_gain=floor_gain,
            n_green=n_green,
            u_hat_live=u_hat_live,
            edge_min_eig=edge_min_eig,
            online_mount_deg=online_mount_deg,
            seated_applied_deg=seated_applied_deg,
            seated_est_dpm=seated_est_dpm,
            hd_weight=hd_weight,
            svf_node_info=svf_node_info,
            computed_leg_pos=leg_pos,
            leg_tweaks_blend=float(leg_tweaks_blend),
        )


# ---------------------------------------------------------------------------
# SlimebinFeeder: per-frame replay session mirroring EtalonReplayRunner.java
# ---------------------------------------------------------------------------


@dataclass
class ReplayTracker:
    """Minimal standalone tracker used when ``SlimebinFeeder`` runs without a full ``Tracker`` class."""

    tracker_num: int
    name: str
    position_role: str
    has_position: bool
    has_rotation: bool
    has_acceleration: bool
    allow_reset: bool
    is_hmd: bool
    status: str = "OK"
    position: Vector3 = Vector3.NULL
    rotation: Quaternion = Quaternion.IDENTITY
    acceleration: Vector3 = Vector3.NULL
    last_data_tick_ns: int = 0

    def get_rotation(self) -> Quaternion:
        return self.rotation

    def get_raw_rotation(self) -> Quaternion:
        return self.rotation

    def get_physics_rotation(self) -> Quaternion:
        return self.rotation

    def get_acceleration(self) -> Vector3:
        return self.acceleration

    def get_raw_acceleration(self) -> Vector3:
        return self.acceleration


@dataclass(frozen=True)
class ResetEvent:
    """Reset transition emitted by ``SlimebinFeeder`` at the exact ``rc`` change frame."""

    frame_idx: int
    t_s: float
    now_ns: int
    wall_ms: int
    rc_old: int
    rc_new: int
    reset_type: str
    source: str


@dataclass(frozen=True)
class FrameStep:
    """Per-frame metadata returned by ``SlimebinFeeder.feed_frame``."""

    frame_idx: int
    out_idx: int
    now_ns: int
    wall_ms: int
    t_s: float
    dt_s: float
    flags: int
    rc: int
    hmd_connected: bool
    hmd_age_ms: float
    any_active_imu_stale: bool
    pause_tracking: bool
    reset_event: ResetEvent | None


def _norm_quat_xyzw(x: float, y: float, z: float, w: float) -> Quaternion:
    """Exact mirror of ``EtalonReplayRunner.normQuatXyzwInto`` (L4109-4117) -> ``Quaternion(w, x, y, z)``."""
    n2 = x * x + y * y + z * z + w * w
    if n2 <= 1e-12 or not _isfinite(n2):
        return _Q_ID
    inv = 1.0 / _sqrt(n2)
    return _mk_quat(w * inv, x * inv, y * inv, z * inv)


def _compute_last_tick_ns(connected: bool, age_ms: float, now_ns: int) -> int:
    """Exact mirror of ``EtalonReplayRunner.setTrackerPose/setImuTracker`` tick logic (L4017-4034)."""
    if connected:
        if age_ms >= 0.0:
            return now_ns - int(_floor(age_ms * 1_000_000.0 + 0.5))
        return 0
    v = now_ns - 1_000_000_000
    return v if v > 1 else 1


class _TrackerAdapter:
    """Binds setter callables once per tracker instance to avoid per-frame ``hasattr`` overhead."""

    __slots__ = (
        "tracker",
        "_status_ok",
        "_status_disc",
        "_set_status",
        "_set_pos",
        "_set_rot",
        "_set_acc",
        "_set_tick",
    )

    def __init__(self, tracker: Any, status_ok: Any, status_disc: Any) -> None:
        self.tracker = tracker
        self._status_ok = status_ok
        self._status_disc = status_disc

        # Status setter
        if hasattr(tracker, "set_status") and callable(tracker.set_status):
            self._set_status: Callable[[Any], None] = tracker.set_status
        elif hasattr(tracker, "setStatus") and callable(tracker.setStatus):
            self._set_status = tracker.setStatus
        else:
            self._set_status = lambda st: setattr(tracker, "status", st)

        # Position setter
        if hasattr(tracker, "set_position") and callable(tracker.set_position):
            self._set_pos: Callable[[Vector3], None] = tracker.set_position
        elif hasattr(tracker, "setPosition") and callable(tracker.setPosition):
            self._set_pos = tracker.setPosition
        else:
            self._set_pos = lambda p: setattr(tracker, "position", p)

        # Rotation setter (raw rotation feed, matching EtalonReplayRunner MH_TRACKER_SET_ROT)
        if hasattr(tracker, "set_rotation") and callable(tracker.set_rotation):
            self._set_rot: Callable[[Quaternion], None] = tracker.set_rotation
        elif hasattr(tracker, "setRotation") and callable(tracker.setRotation):
            self._set_rot = tracker.setRotation
        else:
            self._set_rot = lambda q: setattr(tracker, "rotation", q)

        # Acceleration setter (matching EtalonReplayRunner MH_TRACKER_SET_ACC)
        if hasattr(tracker, "set_acceleration") and callable(tracker.set_acceleration):
            self._set_acc: Callable[[Vector3], None] = tracker.set_acceleration
        elif hasattr(tracker, "setAcceleration") and callable(tracker.setAcceleration):
            self._set_acc = tracker.setAcceleration
        else:
            self._set_acc = lambda a: setattr(tracker, "acceleration", a)

        # last_data_tick_ns setter
        if hasattr(tracker, "last_data_tick_ns"):
            self._set_tick: Callable[[int], None] = lambda ns: setattr(
                tracker, "last_data_tick_ns", ns
            )
        elif hasattr(tracker, "lastDataTickNs"):
            self._set_tick = lambda ns: setattr(tracker, "lastDataTickNs", ns)
        else:
            self._set_tick = lambda ns: setattr(tracker, "last_data_tick_ns", ns)

    def update_native(
        self,
        pos: Vector3,
        rot: Quaternion,
        connected: bool,
        age_ms: float,
        now_ns: int,
    ) -> None:
        self._set_status(self._status_ok if connected else self._status_disc)
        self._set_pos(pos)
        self._set_rot(rot)
        self._set_tick(_compute_last_tick_ns(connected, age_ms, now_ns))

    def update_imu(
        self,
        rot: Quaternion,
        acc: Vector3,
        connected: bool,
        age_ms: float,
        now_ns: int,
    ) -> None:
        self._set_status(self._status_ok if connected else self._status_disc)
        self._set_rot(rot)
        self._set_acc(acc)
        self._set_tick(_compute_last_tick_ns(connected, age_ms, now_ns))


class SlimebinFeeder:
    """Explicit per-session feeder ingesting ``SLIMEHR1`` frames into ``Tracker`` / ``HumanSkeleton``.

    Mirrors ``EtalonReplayRunner.java``:
    - Exact 9 body IMU trackers (``imu_skel`` with ``allowReset=False`` + ``imu_raw`` with ``allowReset=True``)
    - HMD + L/R SteamVR hand controllers with exact ``.meta.json`` vs frame-flag fallback rule
    - Per-segment ``seg_psi[rc]`` horizontal yaw rotation of IMU ``lin_acc`` into world frame
    - Exact reset transition detection and callback dispatch at ``rc != prev_rc`` frames
    - Exact 6T vs 9T layout slot masking
    """

    def __init__(
        self,
        recording: SlimebinRecording,
        *,
        layout: int = 9,
        stride: int = 1,
        start_frame: int = 0,
        end_frame: int | None = None,
    ) -> None:
        if layout not in (6, 9):
            raise ValueError(f"Unsupported layout={layout} (expected 6 or 9)")
        if stride < 1:
            raise ValueError(f"Unsupported stride={stride} (expected >= 1)")

        self.recording: SlimebinRecording = recording
        self.layout: int = int(layout)
        self.is_six_tracker: bool = layout == 6
        self.active_slots: tuple[int, ...] = SLOTS_6T if self.is_six_tracker else SLOTS_9T
        self.stride: int = int(stride)
        self.start_frame: int = max(0, int(start_frame))
        self.end_frame: int = (
            recording.n_frames
            if end_frame is None
            else min(recording.n_frames, int(end_frame))
        )

        # Populated by create_trackers() or bind_trackers()
        self.head_tracker: Any = None
        self.l_hand_tracker: Any = None
        self.r_hand_tracker: Any = None
        self.imu_skel: list[Any] = []
        self.imu_raw: list[Any] = []
        self.skel_trackers: list[Any] = []
        self.unassigned_hands: list[Any] = []
        self.raw_body_trackers: list[Any] = []

        self._head_adp: _TrackerAdapter | None = None
        self._l_hand_adp: _TrackerAdapter | None = None
        self._r_hand_adp: _TrackerAdapter | None = None
        self._imu_skel_adp: list[_TrackerAdapter] = []
        self._imu_raw_adp: list[_TrackerAdapter] = []
        self._fast_trackers: bool = False
        self._status_ok: Any = "OK"
        self._status_disc: Any = "DISCONNECTED"

        # Contiguous uint8 view for fast struct.unpack_from without holding a PEP-3118 lock
        recs = recording.records
        self._raw_u8: np.ndarray | None = (
            recs.view(np.uint8)
            if (recs.ndim == 1 and recs.dtype == SLIMEHR1_REC_DTYPE and recs.flags.c_contiguous)
            else None
        )

        # Per-session replay cursor state (zero module-level globals)
        self._t0_ns: int = recording.prescan.t0_ns
        self._prev_ns: int = 0
        self._prev_rc: int | None = None
        self._out_idx: int = 0
        self._identity_psi: np.ndarray = np.zeros(N_IMU, dtype=np.float64)
        self._cur_psi: np.ndarray = self._identity_psi.copy()
        self._cur_cos_psi: np.ndarray = np.ones(N_IMU, dtype=np.float64)
        self._cur_sin_psi: np.ndarray = np.zeros(N_IMU, dtype=np.float64)
        self._cur_cos_psi_list: list[float] = [1.0] * N_IMU
        self._cur_sin_psi_list: list[float] = [0.0] * N_IMU

        # Pre-allocated per-frame working buffers (pure NumPy, zero per-frame allocations)
        self.a_world: np.ndarray = np.zeros((N_IMU, 3), dtype=np.float64)
        self._a_world_flat: np.ndarray = self.a_world.ravel()
        self.age_ms_9: np.ndarray = np.zeros(N_IMU, dtype=np.float64)
        self._active_imu_flags: tuple[bool, ...] = tuple(
            (not self.is_six_tracker) or (j not in ABSENT_6T_SLOTS) for j in range(N_IMU)
        )

    # -- Companion .meta.json helpers ----------------------------------------

    def get_bone_offsets(self) -> dict[str, float]:
        """Return raw ``boneOffsets`` dict from companion ``.meta.json`` (empty if absent)."""
        meta = self.recording.meta
        if not isinstance(meta, dict):
            return {}
        bo = meta.get("boneOffsets")
        if not isinstance(bo, dict):
            return {}
        return {str(k): float(v) for k, v in bo.items()}

    def get_skeleton_toggles(self) -> dict[str, bool]:
        """Return raw ``config.toggles`` dict from companion ``.meta.json`` (empty if absent)."""
        meta = self.recording.meta
        if not isinstance(meta, dict):
            return {}
        cfg = meta.get("config")
        if not isinstance(cfg, dict):
            return {}
        toggles = cfg.get("toggles")
        if not isinstance(toggles, dict):
            return {}
        return {str(k): bool(v) for k, v in toggles.items()}

    def get_leg_tweaks_strength(self, default: float = 0.3) -> float:
        meta = self.recording.meta
        if isinstance(meta, dict) and isinstance(meta.get("config"), dict):
            val = meta["config"].get("legTweaksCorrectionStrength")
            if val is not None:
                return float(val)
        return float(default)

    def get_rigid_pip_enabled(self, default: bool = True) -> bool:
        meta = self.recording.meta
        if isinstance(meta, dict) and isinstance(meta.get("config"), dict):
            val = meta["config"].get("rigidPipEnabled")
            if val is not None:
                return bool(val)
        return bool(default)

    # -- Tracker instantiation & skeleton binding ----------------------------

    @staticmethod
    def _default_tracker_factory(
        tracker_num: int,
        name: str,
        position_name: str,
        *,
        has_position: bool,
        allow_reset: bool,
        is_hmd: bool,
    ) -> ReplayTracker:
        return ReplayTracker(
            tracker_num=tracker_num,
            name=name,
            position_role=position_name,
            has_position=has_position,
            has_rotation=True,
            has_acceleration=(not is_hmd and not has_position),
            allow_reset=allow_reset,
            is_hmd=is_hmd,
        )

    def create_trackers(
        self,
        tracker_factory: Callable[..., Any] | None = None,
        *,
        status_ok: Any = "OK",
        status_disconnected: Any = "DISCONNECTED",
    ) -> tuple[list[Any], list[Any], list[Any]]:
        """Instantiate all trackers mirroring ``EtalonReplayRunner.java:1550-1586``.

        Args:
            tracker_factory: Optional callable with signature
                ``(tracker_num, name, position_name, *, has_position, allow_reset, is_hmd) -> Tracker``.
                Defaults to standalone ``ReplayTracker``.
            status_ok: Connected status value assigned to trackers (e.g. ``TrackerStatus.OK``).
            status_disconnected: Disconnected status value (e.g. ``TrackerStatus.DISCONNECTED``).

        Returns:
            ``(skel_trackers, unassigned_hands, raw_body_trackers)``.
        """
        factory = tracker_factory or self._default_tracker_factory
        pre = self.recording.prescan

        head = factory(0, "HEAD", "HEAD", has_position=True, allow_reset=False, is_hmd=True)
        l_hand = (
            factory(
                10,
                "LEFT_HAND",
                "LEFT_HAND",
                has_position=True,
                allow_reset=False,
                is_hmd=False,
            )
            if pre.any_l_hand_conn
            else None
        )
        r_hand = (
            factory(
                11,
                "RIGHT_HAND",
                "RIGHT_HAND",
                has_position=True,
                allow_reset=False,
                is_hmd=False,
            )
            if pre.any_r_hand_conn
            else None
        )

        imu_skel: list[Any] = []
        imu_raw: list[Any] = []
        skel_list: list[Any] = [head]
        unassigned: list[Any] = []
        raw_body: list[Any] = []

        if l_hand is not None:
            if pre.meta_l_hand_conn:
                skel_list.append(l_hand)
            else:
                unassigned.append(l_hand)
        if r_hand is not None:
            if pre.meta_r_hand_conn:
                skel_list.append(r_hand)
            else:
                unassigned.append(r_hand)

        for j in range(N_IMU):
            active = (not self.is_six_tracker) or (j not in ABSENT_6T_SLOTS)
            ts = factory(
                1 + j,
                f"SKEL_{IMU_NAMES[j]}",
                IMU_NAMES[j],
                has_position=False,
                allow_reset=False,
                is_hmd=False,
            )
            tr = factory(
                101 + j,
                f"RAW_{IMU_NAMES[j]}",
                IMU_NAMES[j],
                has_position=False,
                allow_reset=True,
                is_hmd=False,
            )
            imu_skel.append(ts)
            imu_raw.append(tr)
            if active:
                skel_list.append(ts)
                raw_body.append(tr)

        self.bind_trackers(
            head_tracker=head,
            imu_skel=imu_skel,
            imu_raw=imu_raw,
            l_hand_tracker=l_hand,
            r_hand_tracker=r_hand,
            skel_trackers=skel_list,
            unassigned_hands=unassigned,
            raw_body_trackers=raw_body,
            status_ok=status_ok,
            status_disconnected=status_disconnected,
        )
        return self.skel_trackers, self.unassigned_hands, self.raw_body_trackers

    def bind_trackers(
        self,
        *,
        head_tracker: Any,
        imu_skel: Sequence[Any],
        imu_raw: Sequence[Any] | None = None,
        l_hand_tracker: Any = None,
        r_hand_tracker: Any = None,
        skel_trackers: Sequence[Any] | None = None,
        unassigned_hands: Sequence[Any] | None = None,
        raw_body_trackers: Sequence[Any] | None = None,
        status_ok: Any = "OK",
        status_disconnected: Any = "DISCONNECTED",
    ) -> None:
        """Bind pre-created tracker instances to this replay session."""
        if len(imu_skel) != N_IMU:
            raise ValueError(f"Expected {N_IMU} imu_skel trackers, got {len(imu_skel)}")
        if imu_raw is not None and len(imu_raw) != N_IMU:
            raise ValueError(f"Expected {N_IMU} imu_raw trackers, got {len(imu_raw)}")

        self.head_tracker = head_tracker
        self.l_hand_tracker = l_hand_tracker
        self.r_hand_tracker = r_hand_tracker
        self.imu_skel = list(imu_skel)
        self.imu_raw = list(imu_raw) if imu_raw is not None else []
        self.skel_trackers = list(skel_trackers) if skel_trackers is not None else []
        self.unassigned_hands = list(unassigned_hands) if unassigned_hands is not None else []
        self.raw_body_trackers = list(raw_body_trackers) if raw_body_trackers is not None else []

        self._head_adp = _TrackerAdapter(head_tracker, status_ok, status_disconnected)
        self._l_hand_adp = (
            _TrackerAdapter(l_hand_tracker, status_ok, status_disconnected)
            if l_hand_tracker is not None
            else None
        )
        self._r_hand_adp = (
            _TrackerAdapter(r_hand_tracker, status_ok, status_disconnected)
            if r_hand_tracker is not None
            else None
        )
        self._imu_skel_adp = [
            _TrackerAdapter(t, status_ok, status_disconnected) for t in self.imu_skel
        ]
        self._imu_raw_adp = [
            _TrackerAdapter(t, status_ok, status_disconnected) for t in self.imu_raw
        ]
        self._status_ok = status_ok
        self._status_disc = status_disconnected
        from ..slimevr.tracker import Tracker as _SlimeTracker

        all_bound: list[Any] = [head_tracker]
        if l_hand_tracker is not None:
            all_bound.append(l_hand_tracker)
        if r_hand_tracker is not None:
            all_bound.append(r_hand_tracker)
        all_bound.extend(self.imu_skel)
        all_bound.extend(self.imu_raw)
        self._fast_trackers = all(type(t) is _SlimeTracker for t in all_bound)

    def attach_to_skeleton(self, skeleton: Any) -> None:
        """Attach ``skel_trackers`` and register ``unassigned_hands`` fallback on ``skeleton``."""
        if not self.skel_trackers:
            raise RuntimeError("Call create_trackers() or bind_trackers() before attach_to_skeleton()")
        set_fn = _get_attr_any(skeleton, ("set_trackers_from_list", "setTrackersFromList"))
        if callable(set_fn):
            set_fn(self.skel_trackers)
        if self.unassigned_hands:
            hrr = _get_attr_any(skeleton, ("high_rate_recorder", "highRateRecorder"))
            if hrr is not None:
                ov_fn = _get_attr_any(
                    hrr, ("set_fallback_trackers_override", "setFallbackTrackersOverride")
                )
                if callable(ov_fn):
                    ov_fn(self.unassigned_hands)
                elif hasattr(hrr, "fallback_trackers_override"):
                    hrr.fallback_trackers_override = list(self.unassigned_hands)
                elif hasattr(hrr, "fallbackTrackersOverride"):
                    hrr.fallbackTrackersOverride = list(self.unassigned_hands)

    def reset_state(self) -> None:
        """Reset replay cursor state so the session can be re-run cleanly from scratch."""
        self._prev_ns = 0
        self._prev_rc = None
        self._out_idx = 0
        self._cur_psi[:] = 0.0
        self._cur_cos_psi[:] = 1.0
        self._cur_sin_psi[:] = 0.0
        self._cur_cos_psi_list = [1.0] * N_IMU
        self._cur_sin_psi_list = [0.0] * N_IMU
        self.a_world[:] = 0.0
        self.age_ms_9[:] = 0.0

    def _update_seg_psi(self, rc: int) -> None:
        psi = self.recording.prescan.seg_psi.get(rc, self._identity_psi)
        self._cur_psi[:] = psi
        self._cur_cos_psi[:] = np.cos(psi)
        self._cur_sin_psi[:] = np.sin(psi)
        self._cur_cos_psi_list = self._cur_cos_psi.tolist()
        self._cur_sin_psi_list = self._cur_sin_psi.tolist()

    def feed_frame(
        self,
        frame_idx: int,
        *,
        on_reset: Callable[[ResetEvent], None] | None = None,
    ) -> FrameStep:
        """Ingest one ``SLIMEHR1`` frame into all bound trackers (``EtalonReplayRunner.java:2089-2210``)."""
        if self._head_adp is None:
            raise RuntimeError("No trackers bound; call create_trackers() or bind_trackers() first")

        raw_u8 = self._raw_u8
        if raw_u8 is not None:
            u = _hr1_unpack_from(raw_u8, frame_idx * SLIMEHR1_RECORD_BYTES)
            now_ns: int = u[0]
            wall_ms: int = u[1]
            flags: int = u[2]
            rc: int = u[3]
        else:
            rec = self.recording.records[frame_idx]
            now_ns = int(rec["nano_time"])
            wall_ms = int(rec["wall_ms"])
            flags = int(rec["flags"])
            rc = int(rec["reset_counter"])
            u = None

        t_s = (now_ns - self._t0_ns) * 1e-9
        prev_ns = self._prev_ns
        dt_s = (now_ns - prev_ns) * 1e-9 if prev_ns != 0 else 0.0
        self._prev_ns = now_ns

        reset_event: ResetEvent | None = None
        if self._prev_rc is None:
            self._prev_rc = rc
            self._update_seg_psi(rc)
        elif rc != self._prev_rc:
            rr = self.recording.reset_map.get(rc)
            reset_event = ResetEvent(
                frame_idx=int(frame_idx),
                t_s=t_s,
                now_ns=now_ns,
                wall_ms=wall_ms,
                rc_old=self._prev_rc,
                rc_new=rc,
                reset_type=rr.reset_type if rr is not None else "yaw",
                source=rr.source if rr is not None else "",
            )
            self._prev_rc = rc
            self._update_seg_psi(rc)
            if on_reset is not None:
                on_reset(reset_event)

        if u is not None and self._fast_trackers:
            mk_v3 = _mk_v3
            mk_q = _mk_quat
            q_id = _Q_ID
            sqrt = _sqrt
            isfinite = _isfinite
            floor = _floor
            st_ok = self._status_ok
            st_disc = self._status_disc
            disc_tick = now_ns - 1_000_000_000
            if disc_tick < 1:
                disc_tick = 1

            # Native 0: HEAD (u[4..12])
            hmd_conn = (flags & HR_FLAG_HMD_CONN) != 0
            h_age: float = u[11]
            ht = self.head_tracker
            h_st = st_ok if hmd_conn else st_disc
            if ht._status is not h_st:
                ht.status = h_st
            ht.position = mk_v3(u[4], u[5], u[6])
            qx, qy, qz, qw = u[7], u[8], u[9], u[10]
            n2 = qx * qx + qy * qy + qz * qz + qw * qw
            if n2 <= 1e-12 or not isfinite(n2):
                ht._rotation = q_id
            else:
                inv = 1.0 / sqrt(n2)
                ht._rotation = mk_q(qw * inv, qx * inv, qy * inv, qz * inv)
            ht.lastDataTickNs = (
                (now_ns - int(floor(h_age * 1_000_000.0 + 0.5)) if h_age >= 0.0 else 0)
                if hmd_conn
                else disc_tick
            )
            hmd_age_ms = (h_age if h_age >= 0.0 else 0.0) if hmd_conn else 1e9

            # Native 1: LEFT_HAND (u[12..20])
            lt = self.l_hand_tracker
            if lt is not None:
                lc = (flags & HR_FLAG_L_HAND_CONN) != 0
                l_age: float = u[19]
                l_st = st_ok if lc else st_disc
                if lt._status is not l_st:
                    lt.status = l_st
                lt.position = mk_v3(u[12], u[13], u[14])
                qx, qy, qz, qw = u[15], u[16], u[17], u[18]
                n2 = qx * qx + qy * qy + qz * qz + qw * qw
                if n2 <= 1e-12 or not isfinite(n2):
                    lt._rotation = q_id
                else:
                    inv = 1.0 / sqrt(n2)
                    lt._rotation = mk_q(qw * inv, qx * inv, qy * inv, qz * inv)
                lt.lastDataTickNs = (
                    (now_ns - int(floor(l_age * 1_000_000.0 + 0.5)) if l_age >= 0.0 else 0)
                    if lc
                    else disc_tick
                )

            # Native 2: RIGHT_HAND (u[20..28])
            rt = self.r_hand_tracker
            if rt is not None:
                rc_hand = (flags & HR_FLAG_R_HAND_CONN) != 0
                r_age: float = u[27]
                r_st = st_ok if rc_hand else st_disc
                if rt._status is not r_st:
                    rt.status = r_st
                rt.position = mk_v3(u[20], u[21], u[22])
                qx, qy, qz, qw = u[23], u[24], u[25], u[26]
                n2 = qx * qx + qy * qy + qz * qz + qw * qw
                if n2 <= 1e-12 or not isfinite(n2):
                    rt._rotation = q_id
                else:
                    inv = 1.0 / sqrt(n2)
                    rt._rotation = mk_q(qw * inv, qx * inv, qy * inv, qz * inv)
                rt.lastDataTickNs = (
                    (now_ns - int(floor(r_age * 1_000_000.0 + 0.5)) if r_age >= 0.0 else 0)
                    if rc_hand
                    else disc_tick
                )

            # 9 IMUs: u[28 + j*12 .. 28 + j*12 + 12]
            any_active_stale = (not hmd_conn) or (hmd_age_ms > 50.0)
            imu_skel = self.imu_skel
            imu_raw = self.imu_raw
            has_raw = len(imu_raw) == N_IMU
            cos_list = self._cur_cos_psi_list
            sin_list = self._cur_sin_psi_list
            aw_flat = self._a_world_flat
            age9 = self.age_ms_9
            active_flags = self._active_imu_flags

            off = 28
            aw_idx = 0
            for j in range(N_IMU):
                i_conn = (flags & (1 << (HR_FLAG_IMU_CONN_BASE + j))) != 0
                i_st = st_ok if i_conn else st_disc
                ax: float = u[off + 8]
                ay: float = u[off + 9]
                az: float = u[off + 10]
                i_age: float = u[off + 11]
                cp = cos_list[j]
                sp = sin_list[j]
                awx = cp * ax + sp * az
                awy = ay
                awz = -sp * ax + cp * az
                aw_flat[aw_idx] = awx
                aw_flat[aw_idx + 1] = awy
                aw_flat[aw_idx + 2] = awz
                aw_idx += 3

                active_imu = active_flags[j]
                age_val = (i_age if i_age >= 0.0 else 0.0) if i_conn else 1e9
                age9[j] = age_val if active_imu else 0.0
                if active_imu and ((not i_conn) or (age_val > 50.0)):
                    any_active_stale = True

                tick_ns = (
                    (now_ns - int(floor(i_age * 1_000_000.0 + 0.5)) if i_age >= 0.0 else 0)
                    if i_conn
                    else disc_tick
                )

                ts = imu_skel[j]
                if ts._status is not i_st:
                    ts.status = i_st
                qx, qy, qz, qw = u[off + 4], u[off + 5], u[off + 6], u[off + 7]
                n2 = qx * qx + qy * qy + qz * qz + qw * qw
                if n2 <= 1e-12 or not isfinite(n2):
                    ts._rotation = q_id
                else:
                    inv = 1.0 / sqrt(n2)
                    ts._rotation = mk_q(qw * inv, qx * inv, qy * inv, qz * inv)
                ts._acceleration = mk_v3(awx, awy, awz)
                ts.lastDataTickNs = tick_ns

                if has_raw:
                    tr = imu_raw[j]
                    if tr._status is not i_st:
                        tr.status = i_st
                    rx, ry, rz, rw = u[off], u[off + 1], u[off + 2], u[off + 3]
                    rn2 = rx * rx + ry * ry + rz * rz + rw * rw
                    if rn2 <= 1e-12 or not isfinite(rn2):
                        tr._rotation = q_id
                    else:
                        rinv = 1.0 / sqrt(rn2)
                        tr._rotation = mk_q(rw * rinv, rx * rinv, ry * rinv, rz * rinv)
                    tr._acceleration = mk_v3(ax, ay, az)
                    tr.lastDataTickNs = tick_ns

                off += 12

            if self.is_six_tracker:
                self.a_world[1] = self.a_world[0]
                age9[1] = age9[0]
                self.a_world[7] = 0.0
                self.a_world[8] = 0.0
                age9[7] = 0.0
                age9[8] = 0.0

            out_idx = self._out_idx
            self._out_idx += 1

            return FrameStep(
                frame_idx=int(frame_idx),
                out_idx=out_idx,
                now_ns=now_ns,
                wall_ms=wall_ms,
                t_s=t_s,
                dt_s=dt_s,
                flags=flags,
                rc=rc,
                hmd_connected=hmd_conn,
                hmd_age_ms=hmd_age_ms,
                any_active_imu_stale=any_active_stale,
                pause_tracking=(flags & HR_FLAG_PAUSE_TRACKING) != 0,
                reset_event=reset_event,
            )

        # General adapter fallback (ReplayTracker or custom duck-typed trackers)
        rec = self.recording.records[frame_idx]
        nat = rec["native"]
        hmd_conn = (flags & HR_FLAG_HMD_CONN) != 0
        hp = nat[0]["pos"]
        hq = nat[0]["rot"]
        h_age = float(nat[0]["age_ms"])
        self._head_adp.update_native(
            _mk_v3(float(hp[0]), float(hp[1]), float(hp[2])),
            _norm_quat_xyzw(float(hq[0]), float(hq[1]), float(hq[2]), float(hq[3])),
            hmd_conn,
            h_age,
            now_ns,
        )
        hmd_age_ms = (h_age if h_age >= 0.0 else 0.0) if hmd_conn else 1e9

        if self._l_hand_adp is not None:
            lc = (flags & HR_FLAG_L_HAND_CONN) != 0
            lp = nat[1]["pos"]
            lq = nat[1]["rot"]
            l_age = float(nat[1]["age_ms"])
            self._l_hand_adp.update_native(
                _mk_v3(float(lp[0]), float(lp[1]), float(lp[2])),
                _norm_quat_xyzw(float(lq[0]), float(lq[1]), float(lq[2]), float(lq[3])),
                lc,
                l_age,
                now_ns,
            )

        if self._r_hand_adp is not None:
            rc_hand = (flags & HR_FLAG_R_HAND_CONN) != 0
            rp = nat[2]["pos"]
            rq = nat[2]["rot"]
            r_age = float(nat[2]["age_ms"])
            self._r_hand_adp.update_native(
                _mk_v3(float(rp[0]), float(rp[1]), float(rp[2])),
                _norm_quat_xyzw(float(rq[0]), float(rq[1]), float(rq[2]), float(rq[3])),
                rc_hand,
                r_age,
                now_ns,
            )

        imu = rec["imu"]
        any_active_stale = (not hmd_conn) or (hmd_age_ms > 50.0)
        has_raw = len(self._imu_raw_adp) == N_IMU
        cos_psi = self._cur_cos_psi_list
        sin_psi = self._cur_sin_psi_list

        for j in range(N_IMU):
            i_conn = (flags & (1 << (HR_FLAG_IMU_CONN_BASE + j))) != 0
            qr = imu[j]["raw_rot"]
            qa = imu[j]["adj_rot"]
            acc = imu[j]["lin_acc"]
            i_age = float(imu[j]["age_ms"])

            ax = float(acc[0])
            ay = float(acc[1])
            az = float(acc[2])
            cp = cos_psi[j]
            sp = sin_psi[j]
            awx = cp * ax + sp * az
            awy = ay
            awz = -sp * ax + cp * az
            self.a_world[j, 0] = awx
            self.a_world[j, 1] = awy
            self.a_world[j, 2] = awz

            active_imu = self._active_imu_flags[j]
            age_val = (i_age if i_age >= 0.0 else 0.0) if i_conn else 1e9
            self.age_ms_9[j] = age_val if active_imu else 0.0
            if active_imu and ((not i_conn) or (age_val > 50.0)):
                any_active_stale = True

            q_adj = _norm_quat_xyzw(float(qa[0]), float(qa[1]), float(qa[2]), float(qa[3]))
            self._imu_skel_adp[j].update_imu(
                q_adj, _mk_v3(awx, awy, awz), i_conn, i_age, now_ns
            )
            if has_raw:
                q_raw = _norm_quat_xyzw(float(qr[0]), float(qr[1]), float(qr[2]), float(qr[3]))
                self._imu_raw_adp[j].update_imu(
                    q_raw, _mk_v3(ax, ay, az), i_conn, i_age, now_ns
                )

        if self.is_six_tracker:
            self.a_world[1] = self.a_world[0]
            self.age_ms_9[1] = self.age_ms_9[0]
            self.a_world[7] = 0.0
            self.a_world[8] = 0.0
            self.age_ms_9[7] = 0.0
            self.age_ms_9[8] = 0.0

        out_idx = self._out_idx
        self._out_idx += 1

        return FrameStep(
            frame_idx=int(frame_idx),
            out_idx=out_idx,
            now_ns=now_ns,
            wall_ms=wall_ms,
            t_s=t_s,
            dt_s=dt_s,
            flags=flags,
            rc=rc,
            hmd_connected=hmd_conn,
            hmd_age_ms=hmd_age_ms,
            any_active_imu_stale=any_active_stale,
            pause_tracking=(flags & HR_FLAG_PAUSE_TRACKING) != 0,
            reset_event=reset_event,
        )

    def iter_frames(
        self,
        *,
        on_reset: Callable[[ResetEvent], None] | None = None,
    ) -> Iterator[FrameStep]:
        """Iterate over ``range(start_frame, end_frame, stride)`` feeding each frame."""
        for f_idx in range(self.start_frame, self.end_frame, self.stride):
            yield self.feed_frame(f_idx, on_reset=on_reset)


__all__ = [
    "ABSENT_6T_SLOTS",
    "AH_STATE_TO_CODE",
    "CODE_TO_AH_STATE",
    "COMPUTED_LEG_NAMES",
    "DUMP_BONE_NAMES",
    "HR_FLAG_HMD_CONN",
    "HR_FLAG_IMU_CONN_BASE",
    "HR_FLAG_L_HAND_CONN",
    "HR_FLAG_PAUSE_TRACKING",
    "HR_FLAG_R_HAND_CONN",
    "HR_FLAG_SPINE_IK_ACTIVE",
    "HR_FLAG_UPDATE_MASK",
    "IMU_NAMES",
    "LIVE_FLAG_EDGE_GREEN_BASE",
    "LIVE_FLAG_EDGE_SLIP_BASE",
    "LIVE_FLAG_HMD_LOST",
    "LIVE_FLAG_LEG_TWEAKS_STANDING",
    "LIVE_FLAG_ONLINE_MOUNTING",
    "LIVE_FLAG_POSE_GUARD_ACTIVE",
    "LIVE_FLAG_RECENTER_STABILIZING",
    "LIVE_FLAG_SEATED_POSTURE",
    "LIVE_FLAG_SHIFT_DETECTED",
    "LIVE_FLAG_SPINE_ACTIVE",
    "LIVE_FLAG_STRAP_ALL_GREEN",
    "LIVE_FLAG_STRAP_LOCKED_GREEN",
    "LIVE_FLAG_SVF_BAND_OK",
    "LIVE_FLAG_SWAP_ACTIVE",
    "NATIVE_NAMES",
    "N_COMPUTED_LEG_POS",
    "N_DUMP_BONES",
    "N_DUMP_IMUS",
    "N_EDGES",
    "N_IMU",
    "N_MOUNT_SLOTS",
    "N_NATIVE",
    "N_OUT_JOINTS",
    "OUT_JOINT_NAMES",
    "SLIMEHR1_HEADER_BYTES",
    "SLIMEHR1_IMU_DTYPE",
    "SLIMEHR1_MAGIC",
    "SLIMEHR1_NATIVE_DTYPE",
    "SLIMEHR1_RECORD_BYTES",
    "SLIMEHR1_REC_DTYPE",
    "SLIMEHR1_VERSION",
    "SLIMELV1_MAGIC",
    "SLIMELV1_RECORD_BYTES",
    "SLIMELV1_REC_DTYPE",
    "SLIMELV1_VERSION",
    "SLIMELV2_HEADER_BYTES",
    "SLIMELV2_MAGIC",
    "SLIMELV2_RECORD_BYTES",
    "SLIMELV2_REC_DTYPE",
    "SLIMELV2_VERSION",
    "SLOTS_6T",
    "SLOTS_9T",
    "TOTAL_EDGE_SLOTS",
    "FrameStep",
    "RcTransition",
    "ReplayTracker",
    "ResetEvent",
    "ResetRecord",
    "SlimeHr1Header",
    "SlimeLv2Dump",
    "SlimeLv2Header",
    "SlimeLv2Writer",
    "SlimebinFeeder",
    "SlimebinPrescan",
    "SlimebinRecording",
    "encode_ah_state",
    "extract_computed_leg_pos",
    "extract_dump_bones",
    "load_slimebin",
    "pack_slimelv2_header",
    "read_slimelv2",
    "write_slimelv2",
]
