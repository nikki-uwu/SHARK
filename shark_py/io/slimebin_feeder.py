"""High-rate SLIMEHR1 (.slimebin) and SLIMELV2 binary I/O and replay feeder (0b6adc1a4).

Converts [x, y, z, w] <-> canonical [w, x, y, z] ONLY at binary I/O boundaries.
"""
from __future__ import annotations
import json, math, struct, sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, NamedTuple, Sequence
import numpy as np
from numba import njit
from ..slimevr.math_quat import RAD_TO_DEG, qmul_s, qto_mat3_s

_hr1_unpack_from = struct.Struct("<qqIi" + "8f" * 3 + "12f" * 9).unpack_from
SLIMEHR1_MAGIC, SLIMEHR1_VERSION, SLIMEHR1_HEADER_BYTES, SLIMEHR1_RECORD_BYTES = b"SLIMEHR1", 1, 32, 776
N_NATIVE, N_IMU, N_OUT_JOINTS = 3, 9, 7
NATIVE_NAMES = ("HEAD", "LEFT_HAND", "RIGHT_HAND")
IMU_NAMES = ("HIP", "WAIST", "CHEST", "LEFT_UPPER_LEG", "RIGHT_UPPER_LEG", "LEFT_LOWER_LEG", "RIGHT_LOWER_LEG", "LEFT_UPPER_ARM", "RIGHT_UPPER_ARM")
OUT_JOINT_NAMES = ("CHEST", "WAIST", "HIP", "LEFT_KNEE", "RIGHT_KNEE", "LEFT_FOOT", "RIGHT_FOOT")
SLOTS_9T, SLOTS_6T, ABSENT_6T_SLOTS = (0, 1, 2, 3, 4, 5, 6, 7, 8), (0, 2, 3, 4, 5, 6), (1, 7, 8)
HR_FLAG_UPDATE_MASK, HR_FLAG_HMD_CONN, HR_FLAG_L_HAND_CONN, HR_FLAG_R_HAND_CONN = 0xFFF, 1 << 12, 1 << 13, 1 << 14
HR_FLAG_IMU_CONN_BASE, HR_FLAG_SPINE_IK_ACTIVE, HR_FLAG_PAUSE_TRACKING = 15, 1 << 24, 1 << 25
SLIMEHR1_NATIVE_DTYPE = np.dtype([("pos", "<f4", (3,)), ("rot", "<f4", (4,)), ("age_ms", "<f4")])
SLIMEHR1_IMU_DTYPE = np.dtype([("raw_rot", "<f4", (4,)), ("adj_rot", "<f4", (4,)), ("lin_acc", "<f4", (3,)), ("age_ms", "<f4")])
SLIMEHR1_REC_DTYPE = np.dtype([
    ("nano_time", "<i8"), ("wall_ms", "<i8"), ("flags", "<u4"), ("reset_counter", "<i4"),
    ("native", SLIMEHR1_NATIVE_DTYPE, (N_NATIVE,)), ("imu", SLIMEHR1_IMU_DTYPE, (N_IMU,)),
    ("pre_pos", "<f4", (N_OUT_JOINTS, 3)), ("post_pos", "<f4", (N_OUT_JOINTS, 3)),
    ("pip_deltas", "<f4", (4, 3)), ("seq_num", "<i4"), ("dropped_frames", "<i4"),
])
assert SLIMEHR1_REC_DTYPE.itemsize == SLIMEHR1_RECORD_BYTES

SLIMELV1_MAGIC, SLIMELV1_VERSION, SLIMELV1_RECORD_BYTES = b"SLIMELV1", 1, 824
SLIMELV2_MAGIC, SLIMELV2_VERSION, SLIMELV2_HEADER_BYTES, SLIMELV2_RECORD_BYTES = b"SLIMELV2", 2, 32, 1288
N_DUMP_BONES, N_DUMP_IMUS, N_MOUNT_SLOTS, N_EDGES, TOTAL_EDGE_SLOTS, N_COMPUTED_LEG_POS = 18, 9, 7, 8, 9, 5
DUMP_BONE_NAMES = ("HEAD", "NECK", "UPPER_CHEST", "CHEST", "WAIST", "HIP", "LEFT_UPPER_LEG", "RIGHT_UPPER_LEG", "LEFT_LOWER_LEG", "RIGHT_LOWER_LEG", "LEFT_FOOT", "RIGHT_FOOT", "LEFT_UPPER_ARM", "RIGHT_UPPER_ARM", "LEFT_LOWER_ARM", "RIGHT_LOWER_ARM", "LEFT_KNEE_TRACKER", "RIGHT_KNEE_TRACKER")
_DUMP_BONE_IDX = np.array([0, 2, 3, 5, 6, 7, 11, 12, 15, 16, 17, 18, 25, 26, 21, 22, 13, 14], dtype=np.int32)
_DUMP_BONE_IDX.setflags(write=False)
DUMP_BONE_IDX = _DUMP_BONE_IDX
COMPUTED_LEG_NAMES, _LEG_SPEC = ("HIP", "LEFT_KNEE", "RIGHT_KNEE", "LEFT_FOOT", "RIGHT_FOOT"), ((6, 7), (7, 13), (8, 14), (11, 17), (12, 18))
COMPUTED_LEG_FALLBACK_IDX = np.array([7, 13, 14, 17, 18], dtype=np.int32)
COMPUTED_LEG_FALLBACK_IDX.setflags(write=False)
RST_TYPE_YAW, RST_TYPE_FULL, RST_TYPE_MOUNTING = 0, 1, 2
SB_I64_N_FRAMES, SB_I64_T0_NS, SB_I64_SEG_RC_BASE, SB_I64_SEG_RC_LEN = 0, 1, 2, 3
SB_I64_N_RESETS, SB_I64_F_START, SB_I64_F_END, SB_I64_LAYOUT, SB_I64_LEN = 4, 5, 6, 7, 8
OUT_I64_N_WRITTEN, OUT_I64_N_REPLAYED, OUT_I64_NAN_COUNT = 0, 1, 2
OUT_I64_HD_ACTIVE_TICKS, OUT_I64_HD_DAMPED_TICKS = 3, 4
OUT_I64_SD_ACTIVE_TICKS, OUT_I64_SD_MAX_ACTIVE_COUNT = 5, 6
OUT_I64_HMD_LOST_EVENTS, OUT_I64_STALL_HOLD_EVENTS, OUT_I64_GLITCH_HOLD_EVENTS = 7, 8, 9
OUT_I64_LAST_NS, OUT_I64_PSI_UPDATES_MIDCLIP, OUT_I64_CAP, OUT_I64_N_SLIP_EVENTS = 10, 11, 12, 13
OUT_I64_LEN = 16
OUT_F64_MAX_STRETCH_MM, OUT_F64_MAX_YAW_DEG, OUT_F64_MAX_MOUNT_DEG = 0, 1, 2
OUT_F64_HD_MIN_W, OUT_F64_T_ALL_GREEN_S, OUT_F64_LAST_T_S, OUT_F64_T0_MAX_ERR_DEG = 3, 4, 5, 6
OUT_F64_LEN = 16
OUT_U8_ENABLED, OUT_U8_EVER_SHIFT, OUT_U8_EVER_SWAP, OUT_U8_PREV_SLIP_BASE = 0, 1, 2, 3
OUT_U8_LEN = 16
AH_STATE_TO_CODE = {"WARMING": 0, "CORRECTING": 1, "MONITORING": 2, "PAUSED_POSTURE": 3, "RESET": 4}
CODE_TO_AH_STATE = {v: k for k, v in AH_STATE_TO_CODE.items()}
LIVE_FLAG_SPINE_ACTIVE, LIVE_FLAG_STRAP_ALL_GREEN, LIVE_FLAG_STRAP_LOCKED_GREEN = 1 << 0, 1 << 1, 1 << 2
LIVE_FLAG_EDGE_GREEN_BASE, LIVE_FLAG_SVF_BAND_OK, LIVE_FLAG_EDGE_SLIP_BASE = 3, 1 << 12, 13
LIVE_FLAG_RECENTER_STABILIZING, LIVE_FLAG_LEG_TWEAKS_STANDING, LIVE_FLAG_HMD_LOST = 1 << 22, 1 << 23, 1 << 24
LIVE_FLAG_SEATED_POSTURE, LIVE_FLAG_ONLINE_MOUNTING, LIVE_FLAG_POSE_GUARD_ACTIVE = 1 << 25, 1 << 26, 1 << 27
LIVE_FLAG_SHIFT_DETECTED, LIVE_FLAG_SWAP_ACTIVE = 1 << 28, 1 << 29
SLIMELV1_REC_DTYPE = np.dtype([("t_s", "<f8"), ("frame_idx", "<i4"), ("rc", "<i4"), ("bones", "<f4", (18, 10)), ("applied_yaw_deg", "<f4", (9,)), ("target_yaw_deg", "<f4", (9,)), ("ah_state_code", "<i4"), ("live_flags", "<i4"), ("floor_gain", "<f4"), ("n_green", "<i4")])
SLIMELV2_REC_DTYPE = np.dtype(SLIMELV1_REC_DTYPE.descr + [("u_hat_live", "<f4", (8, 6)), ("edge_min_eig", "<f4", (9,)), ("online_mount_deg", "<f4", (7,)), ("seated_applied_deg", "<f4", (9,)), ("seated_est_dpm", "<f4", (9,)), ("hd_weight", "<f4", (9,)), ("svf_node_info", "<f4", (9,)), ("computed_leg_pos", "<f4", (5, 3)), ("leg_tweaks_blend", "<f4")])
assert SLIMELV1_REC_DTYPE.itemsize == SLIMELV1_RECORD_BYTES and SLIMELV2_REC_DTYPE.itemsize == SLIMELV2_RECORD_BYTES
_LV2_V2_KEYS = ("u_hat_live", "edge_min_eig", "online_mount_deg", "seated_applied_deg", "seated_est_dpm", "hd_weight", "svf_node_info", "computed_leg_pos", "leg_tweaks_blend")
_LV1_NAN_KEYS, _LV2_F32_KEYS = ("t_s", "bones", "applied_yaw_deg", "target_yaw_deg", "floor_gain"), ("applied_yaw_deg", "target_yaw_deg", "floor_gain") + _LV2_V2_KEYS
_HR1_DIRECT = frozenset(("nano_time", "wall_ms", "flags", "reset_counter", "pre_pos", "post_pos", "pip_deltas", "seq_num", "dropped_frames"))
_HR1_NESTED = {"native_pos": ("native", "pos"), "native_rot": ("native", "rot"), "native_age_ms": ("native", "age_ms"), "imu_raw_rot": ("imu", "raw_rot"), "imu_adj_rot": ("imu", "adj_rot"), "imu_lin_acc": ("imu", "lin_acc"), "imu_age_ms": ("imu", "age_ms")}
def encode_ah_state(state: str | None) -> int: return -1 if state is None else AH_STATE_TO_CODE.get(state, -1)
def encode_reset_type(reset_type: str | None) -> int:
    if reset_type is None: return RST_TYPE_YAW
    rl = reset_type.lower()
    if rl == "full": return RST_TYPE_FULL
    if rl == "mounting": return RST_TYPE_MOUNTING
    return RST_TYPE_YAW
def decode_reset_type(code: int) -> str:
    if code == RST_TYPE_FULL: return "full"
    if code == RST_TYPE_MOUNTING: return "mounting"
    return "yaw"

@njit(nogil=True, cache=True)
def _seg_psi_njit(raw_xyzw: np.ndarray, adj_xyzw: np.ndarray, st: int, en: int, lag: int) -> np.ndarray:
    psi = np.zeros(N_IMU, dtype=np.float64)
    if en - st < 10 or st + lag >= en: return psi
    r0, r1, a0, a1 = np.empty(9), np.empty(9), np.empty(9), np.empty(9)
    for j in range(N_IMU):
        qto_mat3_s(np.float64(raw_xyzw[st, j, 3]), np.float64(raw_xyzw[st, j, 0]), np.float64(raw_xyzw[st, j, 1]), np.float64(raw_xyzw[st, j, 2]), r0, 0)
        qto_mat3_s(np.float64(adj_xyzw[st, j, 3]), np.float64(adj_xyzw[st, j, 0]), np.float64(adj_xyzw[st, j, 1]), np.float64(adj_xyzw[st, j, 2]), a0, 0)
        c_num = s_num = 0.0
        for idx in range(st + lag, en, lag):
            qto_mat3_s(np.float64(raw_xyzw[idx, j, 3]), np.float64(raw_xyzw[idx, j, 0]), np.float64(raw_xyzw[idx, j, 1]), np.float64(raw_xyzw[idx, j, 2]), r1, 0)
            qto_mat3_s(np.float64(adj_xyzw[idx, j, 3]), np.float64(adj_xyzw[idx, j, 0]), np.float64(adj_xyzw[idx, j, 1]), np.float64(adj_xyzw[idx, j, 2]), a1, 0)
            wrx = 0.5 * ((r1[6] * r0[3] + r1[7] * r0[4] + r1[8] * r0[5]) - (r1[3] * r0[6] + r1[4] * r0[7] + r1[5] * r0[8]))
            wrz = 0.5 * ((r1[3] * r0[0] + r1[4] * r0[1] + r1[5] * r0[2]) - (r1[0] * r0[3] + r1[1] * r0[4] + r1[2] * r0[5]))
            wax = 0.5 * ((a1[6] * a0[3] + a1[7] * a0[4] + a1[8] * a0[5]) - (a1[3] * a0[6] + a1[4] * a0[7] + a1[5] * a0[8]))
            waz = 0.5 * ((a1[3] * a0[0] + a1[4] * a0[1] + a1[5] * a0[2]) - (a1[0] * a0[3] + a1[1] * a0[4] + a1[2] * a0[5]))
            c_num += wrx * wax + wrz * waz; s_num += wrz * wax - wrx * waz
            for m in range(9): r0[m] = r1[m]; a0[m] = a1[m]
        if c_num != 0.0 or s_num != 0.0: psi[j] = math.atan2(s_num, c_num)
    return psi

@njit(nogil=True, cache=True)
def _compute_true_fix_deg(pre_xyzw: np.ndarray, post_xyzw: np.ndarray) -> np.ndarray:
    out = np.zeros(N_IMU, dtype=np.float64)
    for j in range(N_IMU):
        px, py, pz, pw = np.float64(pre_xyzw[j, 0]), np.float64(pre_xyzw[j, 1]), np.float64(pre_xyzw[j, 2]), np.float64(pre_xyzw[j, 3])
        nx, ny, nz, nw = np.float64(post_xyzw[j, 0]), np.float64(post_xyzw[j, 1]), np.float64(post_xyzw[j, 2]), np.float64(post_xyzw[j, 3])
        pn, nn = math.sqrt(px * px + py * py + pz * pz + pw * pw), math.sqrt(nx * nx + ny * ny + nz * nz + nw * nw)
        if pn > 1e-6 and nn > 1e-6: px /= pn; py /= pn; pz /= pn; pw /= pn; nx /= nn; ny /= nn; nz /= nn; nw /= nn
        dw, dx, dy, dz = qmul_s(nw, nx, ny, nz, pw, -px, -py, -pz)
        s, c = 4.0 * dy * dw, 2.0 - 2.0 * (dx * dx + 2.0 * dy * dy + dz * dz)
        out[j] = 0.0 if (s * s + c * c < 1e-12) else math.atan2(s, c) * RAD_TO_DEG
    return out

@njit(nogil=True, cache=True)
def _extract_dump_bones_soa_njit(hpos: np.ndarray, tpos: np.ndarray, grot: np.ndarray, roff: np.ndarray, idx18: np.ndarray, out18x10: np.ndarray) -> None:
    for k in range(18):
        b = idx18[k]
        gw, gx, gy, gz, ow, ox, oy, oz = grot[b, 0], grot[b, 1], grot[b, 2], grot[b, 3], roff[b, 0], roff[b, 1], roff[b, 2], roff[b, 3]
        qw, qx, qy, qz = (gw, gx, gy, gz) if (ow == 1.0 and ox == 0.0 and oy == 0.0 and oz == 0.0) else qmul_s(gw, gx, gy, gz, ow, -ox, -oy, -oz)
        n2 = qw * qw + qx * qx + qy * qy + qz * qz
        if n2 > 1e-12 and math.isfinite(n2): inv = 1.0 / math.sqrt(n2); qw *= inv; qx *= inv; qy *= inv; qz *= inv
        else: qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
        out18x10[k, 0], out18x10[k, 1], out18x10[k, 2] = np.float32(hpos[b, 0]), np.float32(hpos[b, 1]), np.float32(hpos[b, 2])
        out18x10[k, 3], out18x10[k, 4], out18x10[k, 5] = np.float32(tpos[b, 0]), np.float32(tpos[b, 1]), np.float32(tpos[b, 2])
        out18x10[k, 6], out18x10[k, 7], out18x10[k, 8], out18x10[k, 9] = np.float32(qx), np.float32(qy), np.float32(qz), np.float32(qw)

ResetRecord = NamedTuple("ResetRecord", [("nano_time", int), ("wall_ms", int), ("reset_counter", int), ("reset_type", str), ("source", str)])
SlimeHr1Header = NamedTuple("SlimeHr1Header", [("magic", str), ("version", int), ("rec_bytes", int), ("n_native", int), ("n_imu", int), ("n_out_joints", int), ("reserved", int)])
SlimeLv2Header = NamedTuple("SlimeLv2Header", [("magic", str), ("version", int), ("rec_bytes", int), ("n_bones", int), ("n_imus", int), ("layout", int), ("stride", int)])
ResetEvent = NamedTuple("ResetEvent", [("frame_idx", int), ("t_s", float), ("now_ns", int), ("wall_ms", int), ("rc_old", int), ("rc_new", int), ("reset_type", str), ("source", str)])
FrameStep = NamedTuple("FrameStep", [("frame_idx", int), ("out_idx", int), ("now_ns", int), ("wall_ms", int), ("t_s", float), ("dt_s", float), ("flags", int), ("rc", int), ("hmd_connected", bool), ("hmd_age_ms", float), ("any_active_imu_stale", bool), ("pause_tracking", bool), ("reset_event", "ResetEvent | None")])
@dataclass(slots=True)
class RcTransition:
    frame_idx: int; t_s: float; rc_old: int; rc_new: int; reset_type: str = "yaw"; source: str = ""
    pre_adj_q: np.ndarray = field(default_factory=lambda: np.zeros((N_IMU, 4), dtype=np.float32))
    post_adj_q: np.ndarray = field(default_factory=lambda: np.zeros((N_IMU, 4), dtype=np.float32))
    true_fix_deg: np.ndarray = field(default_factory=lambda: np.zeros(N_IMU, dtype=np.float64)); has_true_fix: bool = False
@dataclass(slots=True)
class SlimebinPrescan:
    n_total: int; t0_ns: int; t_last_ns: int; duration_s: float; any_l_hand_conn: bool; any_r_hand_conn: bool
    meta_l_hand_conn: bool; meta_r_hand_conn: bool; seg_psi: dict[int, np.ndarray]; transitions: list[RcTransition]
class SlimebinRecording:
    """Loaded SLIMEHR1 recording with companion .meta.json, _resets.jsonl, and prescan."""
    def __init__(self, path: Path, header: SlimeHr1Header, records: np.ndarray, meta: dict[str, Any] | None, resets: list[ResetRecord], reset_map: dict[int, ResetRecord], prescan: SlimebinPrescan, _memmap: np.memmap | None = None) -> None:
        self.path, self.header, self.records, self.n_frames = path, header, records, int(records.shape[0])
        self.meta, self.resets, self.reset_map, self.prescan, self._memmap = meta, resets, reset_map, prescan, _memmap
        nt = records["nano_time"]; self.t_s = ((nt - nt[0]).astype(np.float64) * 1e-9) if self.n_frames > 0 else np.zeros(0, dtype=np.float64)
    def close(self) -> None:
        m = getattr(self._memmap, "_mmap", None)
        if m is not None:
            try: m.close()
            except Exception: pass
        self._memmap = None
    def __enter__(self) -> SlimebinRecording: return self
    def __exit__(self, *_a: object) -> None: self.close()
    def __getattr__(self, name: str) -> Any:
        if name in _HR1_DIRECT: return self.records[name]
        if name in _HR1_NESTED: a, b = _HR1_NESTED[name]; return self.records[a][b]
        raise AttributeError(name)
    update_mask = property(lambda s: (s.records["flags"] & np.uint32(HR_FLAG_UPDATE_MASK)).astype(np.uint16))
    native_connected = property(lambda s: ((s.records["flags"][:, None] >> np.arange(12, 15, dtype=np.uint32)) & np.uint32(1)).astype(bool))
    imu_connected = property(lambda s: ((s.records["flags"][:, None] >> np.arange(15, 24, dtype=np.uint32)) & np.uint32(1)).astype(bool))
    rigid_pip_active = property(lambda s: ((s.records["flags"] >> np.uint32(24)) & np.uint32(1)).astype(bool))
    pause_tracking = property(lambda s: ((s.records["flags"] >> np.uint32(25)) & np.uint32(1)).astype(bool))

def _meta_hand_conn(meta: dict[str, Any] | None, role: str, slot: int) -> bool:
    devs = meta.get("nativeDevices") if isinstance(meta, dict) else None
    return isinstance(devs, list) and any(isinstance(d, dict) and (d.get("role") == role or d.get("slot", -1) == slot) and bool(d.get("connected", False)) for d in devs)
def _has_hand_pose(records: np.ndarray, bit: int, slot: int) -> bool:
    mask = (records["flags"] & np.uint32(bit)) != 0
    if not bool(np.any(mask)): return False
    pos = records["native"]["pos"][mask, slot, :]
    return bool(np.any(np.all(np.isfinite(pos), axis=1) & (np.sum(pos * pos, axis=1) > 1e-8)))
def _prescan_records(records: np.ndarray, meta: dict[str, Any] | None, reset_map: dict[int, ResetRecord]) -> SlimebinPrescan:
    n_total, has_nat = int(records.shape[0]), (isinstance(meta, dict) and isinstance(meta.get("nativeDevices"), list))
    if n_total == 0: return SlimebinPrescan(0, 0, 0, 0.0, False, False, _meta_hand_conn(meta, "LEFT_HAND", 1) if has_nat else False, _meta_hand_conn(meta, "RIGHT_HAND", 2) if has_nat else False, {}, [])
    nano = records["nano_time"]; t0_ns, t_last_ns = int(nano[0]), int(nano[-1])
    any_l, any_r = _has_hand_pose(records, HR_FLAG_L_HAND_CONN, 1), _has_hand_pose(records, HR_FLAG_R_HAND_CONN, 2)
    meta_l, meta_r = (_meta_hand_conn(meta, "LEFT_HAND", 1) if has_nat else any_l), (_meta_hand_conn(meta, "RIGHT_HAND", 2) if has_nat else any_r)
    rc_arr = records["reset_counter"]; ch_idx = np.flatnonzero(rc_arr[1:] != rc_arr[:-1]) + 1
    starts, ends = np.concatenate((np.array([0], dtype=np.intp), ch_idx)), np.concatenate((ch_idx, np.array([n_total], dtype=np.intp)))
    imu_raw, imu_adj = records["imu"]["raw_rot"], records["imu"]["adj_rot"]
    seg_psi = {int(rc_arr[int(st)]): _seg_psi_njit(imu_raw, imu_adj, int(st), int(en), 3) for st, en in zip(starts, ends)}
    transitions = []
    for k, fi_v in enumerate(ch_idx):
        fi, prev_st, next_en = int(fi_v), int(starts[k]), int(ends[k + 1])
        rc_old, rc_new = int(rc_arr[fi - 1]), int(rc_arr[fi]); rr = reset_map.get(rc_new)
        pre_q, post_q = imu_adj[(fi - 2) if (fi - prev_st) >= 2 else (fi - 1)].copy(), imu_adj[min(fi + 2, next_en - 1)].copy()
        transitions.append(RcTransition(fi, (int(nano[fi]) - t0_ns) * 1e-9, rc_old, rc_new, rr.reset_type if rr else "yaw", rr.source if rr else "", pre_q, post_q, _compute_true_fix_deg(pre_q, post_q), True))
    return SlimebinPrescan(n_total, t0_ns, t_last_ns, (t_last_ns - t0_ns) * 1e-9, any_l, any_r, meta_l, meta_r, seg_psi, transitions)
def load_slimebin(path: str | Path, *, use_memmap: bool = False, run_prescan: bool = True) -> SlimebinRecording:
    """Load SLIMEHR1 .slimebin with companion .meta.json and _resets.jsonl."""
    bin_path = Path(path); file_sz = bin_path.stat().st_size
    if file_sz < SLIMEHR1_HEADER_BYTES: raise ValueError(f"SLIMEHR1 file too short ({file_sz} B): {bin_path}")
    with bin_path.open("rb") as f: hdr_bytes = f.read(SLIMEHR1_HEADER_BYTES)
    magic_raw, ver, rec_bytes, n_nat, n_imu, n_out, reserved = struct.unpack_from("<8s6i", hdr_bytes, 0)
    if (magic_raw, ver, rec_bytes, n_nat, n_imu, n_out) != (SLIMEHR1_MAGIC, SLIMEHR1_VERSION, SLIMEHR1_RECORD_BYTES, N_NATIVE, N_IMU, N_OUT_JOINTS):
        raise ValueError(f"Unsupported SLIMEHR1 header in {bin_path}: {magic_raw!r} v{ver} rec={rec_bytes}")
    header = SlimeHr1Header(magic_raw.decode("ascii"), int(ver), int(rec_bytes), int(n_nat), int(n_imu), int(n_out), int(reserved))
    n_rec, mm = (file_sz - SLIMEHR1_HEADER_BYTES) // SLIMEHR1_RECORD_BYTES, None
    if n_rec == 0: records = np.empty(0, dtype=SLIMEHR1_REC_DTYPE)
    elif use_memmap: mm = np.memmap(bin_path, dtype=SLIMEHR1_REC_DTYPE, mode="r", offset=SLIMEHR1_HEADER_BYTES, shape=(n_rec,)); records = mm
    else: records = np.frombuffer(memoryview(bin_path.read_bytes())[SLIMEHR1_HEADER_BYTES : SLIMEHR1_HEADER_BYTES + n_rec * SLIMEHR1_RECORD_BYTES], dtype=SLIMEHR1_REC_DTYPE).copy()
    meta_p, resets_p = bin_path.with_suffix(".meta.json"), bin_path.with_name(bin_path.stem + "_resets.jsonl")
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else None
    resets: list[ResetRecord] = []; reset_map: dict[int, ResetRecord] = {}
    if resets_p.is_file():
        for line in resets_p.read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            o = json.loads(line)
            rr = ResetRecord(int(o.get("nanoTime", 0)), int(o.get("wallMs", 0)), int(o.get("resetCounter", -1)), str(o.get("type", "yaw")), str(o.get("source", "")))
            resets.append(rr)
            if rr.reset_counter >= 0: reset_map[rr.reset_counter] = rr
    if run_prescan: prescan = _prescan_records(records, meta, reset_map)
    else:
        t0, tl = (int(records["nano_time"][0]), int(records["nano_time"][-1])) if n_rec > 0 else (0, 0)
        hn = isinstance(meta, dict) and isinstance(meta.get("nativeDevices"), list)
        ml, mr = (_meta_hand_conn(meta, "LEFT_HAND", 1) if hn else False), (_meta_hand_conn(meta, "RIGHT_HAND", 2) if hn else False)
        prescan = SlimebinPrescan(n_rec, t0, tl, (tl - t0) * 1e-9 if n_rec > 0 else 0.0, ml, mr, ml, mr, {}, [])
    return SlimebinRecording(bin_path, header, records, meta, resets, reset_map, prescan, mm)

@dataclass(slots=True)
class SlimeLv2Dump:
    header: SlimeLv2Header; n_frames: int; has_v2: bool; records: np.ndarray; t_s: np.ndarray; frame_idx: np.ndarray; rc: np.ndarray
    bones: np.ndarray; head_pos: np.ndarray; tail_pos: np.ndarray; quat_xyzw: np.ndarray; applied_yaw_deg: np.ndarray
    target_yaw_deg: np.ndarray; ah_state_code: np.ndarray; live_flags: np.ndarray; floor_gain: np.ndarray; n_green: np.ndarray
    u_hat_live: np.ndarray | None = None; edge_min_eig: np.ndarray | None = None; online_mount_deg: np.ndarray | None = None
    seated_applied_deg: np.ndarray | None = None; seated_est_dpm: np.ndarray | None = None; hd_weight: np.ndarray | None = None
    svf_node_info: np.ndarray | None = None; computed_leg_pos: np.ndarray | None = None; leg_tweaks_blend: np.ndarray | None = None
    raw_nans: int = 0; status_json: dict[str, Any] | None = None
    def to_compare_dict(self) -> dict[str, Any]:
        ks = ("has_v2", "n_frames", "t_s", "frame_idx", "rc", "head_pos", "tail_pos", "quat_xyzw", "applied_yaw_deg", "target_yaw_deg", "ah_state_code", "live_flags", "floor_gain", "n_green", *_LV2_V2_KEYS, "status_json")
        return {"magic": self.header.magic, "version": self.header.version, "layout": self.header.layout, "stride": self.header.stride, "_precomputed_live_nans": self.raw_nans, **{k: getattr(self, k) for k in ks}}

def pack_slimelv2_header(layout: int = 9, stride: int = 1) -> bytes:
    return struct.pack("<8s6i", SLIMELV2_MAGIC, SLIMELV2_VERSION, SLIMELV2_RECORD_BYTES, N_DUMP_BONES, N_DUMP_IMUS, int(layout), int(stride))
def read_slimelv2(path: str | Path) -> SlimeLv2Dump:
    """Read SLIMELV2 (1288 B/f) or legacy SLIMELV1 (824 B/f) binary dump."""
    p = Path(path); file_sz = p.stat().st_size
    if file_sz < SLIMELV2_HEADER_BYTES: raise ValueError(f"Live pose dump too small: {p} ({file_sz} B)")
    raw = p.read_bytes(); magic_raw, ver, rec_bytes, n_bones, n_imus, layout, stride = struct.unpack_from("<8s6i", raw, 0)
    magic = magic_raw.decode("ascii", errors="replace")
    if (n_bones, n_imus) != (N_DUMP_BONES, N_DUMP_IMUS): raise ValueError(f"Unsupported dims in {p}: {n_bones}/{n_imus}")
    if (magic_raw, ver, rec_bytes) == (SLIMELV2_MAGIC, SLIMELV2_VERSION, SLIMELV2_RECORD_BYTES): dtype, has_v2 = SLIMELV2_REC_DTYPE, True
    elif (magic_raw, ver, rec_bytes) == (SLIMELV1_MAGIC, SLIMELV1_VERSION, SLIMELV1_RECORD_BYTES): dtype, has_v2 = SLIMELV1_REC_DTYPE, False
    else: raise ValueError(f"Unsupported header {magic!r} v{ver} rec={rec_bytes} in {p}")
    payload_bytes = file_sz - SLIMELV2_HEADER_BYTES
    if payload_bytes % rec_bytes != 0: raise ValueError(f"Truncated {magic} payload in {p}: {payload_bytes} B")
    n_frames = payload_bytes // rec_bytes
    arr = np.frombuffer(memoryview(raw)[SLIMELV2_HEADER_BYTES:], dtype=dtype).copy() if n_frames > 0 else np.empty(0, dtype=dtype)
    raw_nans = sum(int(np.sum(~np.isfinite(arr[k]))) for k in (_LV1_NAN_KEYS + (_LV2_V2_KEYS if has_v2 else ())))
    bones = arr["bones"].astype(np.float64, copy=True); sp, sj = Path(str(p) + ".status.json"), None
    if sp.is_file():
        try: sj = json.loads(sp.read_text(encoding="utf-8"))
        except Exception: sj = None
    f64 = lambda k: arr[k].astype(np.float64, copy=True) if has_v2 else None
    return SlimeLv2Dump(SlimeLv2Header(magic, int(ver), int(rec_bytes), int(n_bones), int(n_imus), int(layout), int(stride)), n_frames, has_v2, arr, arr["t_s"].astype(np.float64, copy=True), arr["frame_idx"].astype(np.int32, copy=True), arr["rc"].astype(np.int32, copy=True), bones, bones[:, :, 0:3], bones[:, :, 3:6], bones[:, :, 6:10], arr["applied_yaw_deg"].astype(np.float64, copy=True), arr["target_yaw_deg"].astype(np.float64, copy=True), arr["ah_state_code"].astype(np.int32, copy=True), arr["live_flags"].astype(np.int32, copy=True), arr["floor_gain"].astype(np.float64, copy=True), arr["n_green"].astype(np.int32, copy=True), *(f64(k) for k in _LV2_V2_KEYS), raw_nans, sj)
def write_slimelv2(path: str | Path, data: SlimeLv2Dump | np.ndarray | None = None, *, layout: int = 9, stride: int = 1, **kw: Any) -> Path:
    """Write byte-exact SLIMELV2 dump from SlimeLv2Dump, structured array, or field arrays."""
    out_path = Path(path); out_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, SlimeLv2Dump):
        hl, hs = data.header.layout, data.header.stride
        if data.has_v2 and data.records.dtype == SLIMELV2_REC_DTYPE: recs = np.ascontiguousarray(data.records, dtype=SLIMELV2_REC_DTYPE)
        else:
            recs = np.zeros(data.n_frames, dtype=SLIMELV2_REC_DTYPE)
            recs["t_s"], recs["frame_idx"], recs["rc"], recs["bones"], recs["ah_state_code"], recs["live_flags"], recs["n_green"] = data.t_s, data.frame_idx, data.rc, data.bones.astype(np.float32), data.ah_state_code, data.live_flags, data.n_green
            for k in _LV2_F32_KEYS:
                if (v := getattr(data, k)) is not None: recs[k] = v.astype(np.float32)
    elif isinstance(data, np.ndarray) and data.dtype == SLIMELV2_REC_DTYPE: hl, hs, recs = int(layout), int(stride), np.ascontiguousarray(data, dtype=SLIMELV2_REC_DTYPE)
    else:
        t_s, bones = kw.get("t_s"), kw.get("bones")
        if t_s is None or bones is None: raise ValueError("write_slimelv2 requires data or (t_s, bones)")
        t_arr = np.asarray(t_s, dtype=np.float64); hl, hs, recs = int(layout), int(stride), np.zeros(int(t_arr.shape[0]), dtype=SLIMELV2_REC_DTYPE)
        recs["t_s"], recs["bones"] = t_arr, np.asarray(bones, dtype=np.float32)
        recs["frame_idx"] = np.arange(recs.size, dtype=np.int32) if kw.get("frame_idx") is None else np.asarray(kw["frame_idx"], dtype=np.int32)
        recs["ah_state_code"] = -1 if kw.get("ah_state_code") is None else np.asarray(kw["ah_state_code"], dtype=np.int32)
        for k in ("rc", "live_flags", "n_green"):
            if kw.get(k) is not None: recs[k] = np.asarray(kw[k], dtype=np.int32)
        for k in _LV2_F32_KEYS:
            if kw.get(k) is not None: recs[k] = np.asarray(kw[k], dtype=np.float32)
    with out_path.open("wb") as f:
        f.write(pack_slimelv2_header(hl, hs))
        if recs.size > 0: f.write(recs.tobytes())
    return out_path
def extract_dump_bones(skeleton: Any, out: np.ndarray | None = None) -> np.ndarray:
    arr = np.empty((N_DUMP_BONES, 10), dtype=np.float32) if out is None else out
    _extract_dump_bones_soa_njit(skeleton.bone_head_pos, skeleton.bone_tail_pos, skeleton.bone_global_rot, skeleton.bone_rot_offset, _DUMP_BONE_IDX, arr); return arr
def extract_computed_leg_pos(skeleton: Any, out: np.ndarray | None = None) -> np.ndarray:
    arr = np.empty((N_COMPUTED_LEG_POS, 3), dtype=np.float32) if out is None else out
    ct, tpos = skeleton.computed_trackers, skeleton.bone_tail_pos
    for idx, (tp, fb) in enumerate(_LEG_SPEC):
        trk = ct.get(tp); p = trk.pos if trk is not None else None
        arr[idx] = p if (p is not None and math.isfinite(float(p[0])) and math.isfinite(float(p[1])) and math.isfinite(float(p[2]))) else tpos[fb]
    return arr
def _copy_f32_row(dst: np.ndarray, src: Any) -> None:
    if src is None: return
    arr = np.asarray(src, dtype=np.float32)
    if arr.shape == dst.shape: dst[...] = arr
    else: n = min(dst.size, arr.size); dst.ravel()[:n] = arr.ravel()[:n]

class SlimeLv2Writer:
    """Buffered streaming SLIMELV2 writer (explicit lifecycle, zero globals)."""
    def __init__(self, path: str | Path, *, layout: int = 9, stride: int = 1, chunk_frames: int = 512) -> None:
        self.path, self.layout, self.stride, self._chunk_cap = Path(path), int(layout), int(stride), max(1, int(chunk_frames))
        self._buf, self._buf_len, self.frames_written, self._fp = np.zeros(self._chunk_cap, dtype=SLIMELV2_REC_DTYPE), 0, 0, None
    def open(self) -> SlimeLv2Writer:
        if self._fp is None:
            self.path.parent.mkdir(parents=True, exist_ok=True); self._fp = self.path.open("wb")
            self._fp.write(pack_slimelv2_header(self.layout, self.stride)); self._buf_len = self.frames_written = 0
        return self
    def flush(self) -> None:
        if self._fp is not None and self._buf_len > 0: self._fp.write(memoryview(self._buf[: self._buf_len])); self._buf_len = 0
    def close(self) -> None:
        if self._fp is not None:
            try: self.flush()
            finally: self._fp.close(); self._fp = None
    def __enter__(self) -> SlimeLv2Writer: return self.open()
    def __exit__(self, *_a: object) -> None: self.close()
    def _commit(self, t_s: float, frame_idx: int, rc: int, skel: Any, bones: Any, legs: Any, kw: dict[str, Any]) -> None:
        if self._fp is None: raise RuntimeError("SlimeLv2Writer is not open")
        self._buf[self._buf_len] = 0; rec = self._buf[self._buf_len]
        rec["t_s"], rec["frame_idx"], rec["rc"] = float(t_s), int(frame_idx), int(rc)
        if skel is not None: extract_dump_bones(skel, rec["bones"]); extract_computed_leg_pos(skel, rec["computed_leg_pos"])
        else: rec["bones"] = np.asarray(bones, dtype=np.float32); _copy_f32_row(rec["computed_leg_pos"], legs)
        rec["ah_state_code"], rec["live_flags"], rec["floor_gain"], rec["n_green"], rec["leg_tweaks_blend"] = int(kw.get("ah_state_code", -1)), int(kw.get("live_flags", 0)), float(kw.get("floor_gain", 0.0)), int(kw.get("n_green", 0)), float(kw.get("leg_tweaks_blend", 0.0))
        _copy_f32_row(rec["u_hat_live"], kw.get("u_hat_live", kw.get("u_hat_edges8")))
        for k in ("applied_yaw_deg", "target_yaw_deg", "edge_min_eig", "online_mount_deg", "seated_applied_deg", "seated_est_dpm", "hd_weight", "svf_node_info"):
            _copy_f32_row(rec[k], kw.get(k))
        self._buf_len += 1; self.frames_written += 1
        if self._buf_len >= self._chunk_cap: self.flush()
    def write_frame(self, *, t_s: float, frame_idx: int, rc: int, bones: np.ndarray, computed_leg_pos: Any = None, **kw: Any) -> None: self._commit(t_s, frame_idx, rc, None, bones, computed_leg_pos, kw)
    def write_replay_frame(self, *, t_s: float, frame_idx: int, rc: int, skeleton: Any, **kw: Any) -> None: self._commit(t_s, frame_idx, rc, skeleton, None, None, kw)
    def write_skeleton_frame(self, *, t_s: float, frame_idx: int, rc: int, skeleton: Any, leg_tweaks_blend: float | None = None, **kw: Any) -> None:
        lt = getattr(skeleton, "leg_tweaks", None)
        kw["leg_tweaks_blend"] = float(leg_tweaks_blend if leg_tweaks_blend is not None else (lt.standing_blend if lt is not None else 0.0))
        self._commit(t_s, frame_idx, rc, skeleton, None, None, kw)

@dataclass(slots=True)
class ReplayTracker:
    tracker_num: int; name: str; position_role: str; has_position: bool; has_rotation: bool; has_acceleration: bool; allow_reset: bool; is_hmd: bool
    status: Any = "OK"; send_data: bool = True; age_ms: float = 0.0; last_data_tick_ns: int = 0
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    raw_rot: np.ndarray = field(default_factory=lambda: np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64))
    rot: np.ndarray = field(default_factory=lambda: np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64))
    acc: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    def set_status(self, st: Any) -> None: self.status = st; self.send_data = st in ("OK", "BUSY") or bool(getattr(st, "send_data", False))

def _norm_xyzw_into(dst: np.ndarray, x: float, y: float, z: float, w: float) -> None:
    n2 = x * x + y * y + z * z + w * w
    if n2 <= 1e-12 or not math.isfinite(n2): dst[0], dst[1], dst[2], dst[3] = 1.0, 0.0, 0.0, 0.0
    else: inv = 1.0 / math.sqrt(n2); dst[0], dst[1], dst[2], dst[3] = w * inv, x * inv, y * inv, z * inv

def _tick_ns(conn: bool, age_ms: float, now_ns: int, disc_tick: int) -> int:
    return disc_tick if not conn else ((now_ns - int(math.floor(age_ms * 1_000_000.0 + 0.5))) if age_ms >= 0.0 else 0)

class SlimebinFeeder:
    """Per-session feeder ingesting SLIMEHR1 frames into flat SoA Tracker instances."""
    def __init__(self, recording: SlimebinRecording, *, layout: int = 9, stride: int = 1, start_frame: int = 0, end_frame: int | None = None) -> None:
        if layout not in (6, 9) or stride < 1: raise ValueError(f"Unsupported layout={layout} or stride={stride}")
        self.recording, self.layout, self.is_six_tracker, self.stride = recording, int(layout), layout == 6, int(stride)
        self.active_slots = SLOTS_6T if self.is_six_tracker else SLOTS_9T
        self.start_frame, self.end_frame = max(0, int(start_frame)), recording.n_frames if end_frame is None else min(recording.n_frames, int(end_frame))
        self.head_tracker = self.l_hand_tracker = self.r_hand_tracker = None
        self.imu_skel: list[Any] = []; self.imu_raw: list[Any] = []; self.skel_trackers: list[Any] = []; self.unassigned_hands: list[Any] = []; self.raw_body_trackers: list[Any] = []
        self._status_ok: Any = "OK"; self._status_disc: Any = "DISCONNECTED"
        recs = recording.records
        self._raw_u8 = recs.view(np.uint8) if (recs.ndim == 1 and recs.dtype == SLIMEHR1_REC_DTYPE and recs.flags.c_contiguous) else np.ascontiguousarray(recs, dtype=SLIMEHR1_REC_DTYPE).view(np.uint8)
        self._t0_ns, self._prev_ns, self._prev_rc, self._out_idx = recording.prescan.t0_ns, 0, None, 0
        self._identity_psi, self._cur_cos_psi, self._cur_sin_psi = np.zeros(N_IMU), [1.0] * N_IMU, [0.0] * N_IMU
        self.a_world, self.age_ms_9 = np.zeros((N_IMU, 3), dtype=np.float64), np.zeros(N_IMU, dtype=np.float64)
        self._active_imu_flags = tuple((not self.is_six_tracker) or (j not in ABSENT_6T_SLOTS) for j in range(N_IMU))
    def _meta_cfg(self) -> dict[str, Any]:
        c = self.recording.meta.get("config") if isinstance(self.recording.meta, dict) else None
        return c if isinstance(c, dict) else {}
    def get_bone_offsets(self) -> dict[str, float]:
        bo = self.recording.meta.get("boneOffsets") if isinstance(self.recording.meta, dict) else None
        return {str(k): float(v) for k, v in bo.items()} if isinstance(bo, dict) else {}
    def get_skeleton_toggles(self) -> dict[str, bool]:
        tg = self._meta_cfg().get("toggles"); return {str(k): bool(v) for k, v in tg.items()} if isinstance(tg, dict) else {}
    def get_leg_tweaks_strength(self, default: float = 0.3) -> float:
        v = self._meta_cfg().get("legTweaksCorrectionStrength"); return float(v) if v is not None else float(default)
    def get_rigid_pip_enabled(self, default: bool = True) -> bool:
        v = self._meta_cfg().get("rigidPipEnabled"); return bool(v) if v is not None else bool(default)
    @staticmethod
    def _default_factory(num: int, name: str, pos_name: str, *, has_position: bool, allow_reset: bool, is_hmd: bool) -> ReplayTracker:
        return ReplayTracker(num, name, pos_name, has_position, True, (not is_hmd and not has_position), allow_reset, is_hmd)
    def create_trackers(self, tracker_factory: Callable[..., Any] | None = None, *, status_ok: Any = "OK", status_disconnected: Any = "DISCONNECTED") -> tuple[list[Any], list[Any], list[Any]]:
        f, pre = tracker_factory or self._default_factory, self.recording.prescan
        head = f(0, "HEAD", "HEAD", has_position=True, allow_reset=False, is_hmd=True)
        lh = f(10, "LEFT_HAND", "LEFT_HAND", has_position=True, allow_reset=False, is_hmd=False) if pre.any_l_hand_conn else None
        rh = f(11, "RIGHT_HAND", "RIGHT_HAND", has_position=True, allow_reset=False, is_hmd=False) if pre.any_r_hand_conn else None
        imu_s, imu_r, skel_l, unass, raw_b = [], [], [head], [], []
        if lh is not None: (skel_l if pre.meta_l_hand_conn else unass).append(lh)
        if rh is not None: (skel_l if pre.meta_r_hand_conn else unass).append(rh)
        for j in range(N_IMU):
            ts = f(1 + j, f"SKEL_{IMU_NAMES[j]}", IMU_NAMES[j], has_position=False, allow_reset=False, is_hmd=False)
            tr = f(101 + j, f"RAW_{IMU_NAMES[j]}", IMU_NAMES[j], has_position=False, allow_reset=True, is_hmd=False)
            imu_s.append(ts); imu_r.append(tr)
            if self._active_imu_flags[j]: skel_l.append(ts); raw_b.append(tr)
        self.bind_trackers(head_tracker=head, imu_skel=imu_s, imu_raw=imu_r, l_hand_tracker=lh, r_hand_tracker=rh, skel_trackers=skel_l, unassigned_hands=unass, raw_body_trackers=raw_b, status_ok=status_ok, status_disconnected=status_disconnected)
        return self.skel_trackers, self.unassigned_hands, self.raw_body_trackers
    def bind_trackers(self, *, head_tracker: Any, imu_skel: Sequence[Any], imu_raw: Sequence[Any] | None = None, l_hand_tracker: Any = None, r_hand_tracker: Any = None, skel_trackers: Sequence[Any] | None = None, unassigned_hands: Sequence[Any] | None = None, raw_body_trackers: Sequence[Any] | None = None, status_ok: Any = "OK", status_disconnected: Any = "DISCONNECTED") -> None:
        if len(imu_skel) != N_IMU or (imu_raw is not None and len(imu_raw) != N_IMU): raise ValueError(f"Expected {N_IMU} IMU trackers")
        self.head_tracker, self.l_hand_tracker, self.r_hand_tracker = head_tracker, l_hand_tracker, r_hand_tracker
        self.imu_skel, self.imu_raw = list(imu_skel), (list(imu_raw) if imu_raw is not None else [])
        self.skel_trackers, self.unassigned_hands = (list(skel_trackers) if skel_trackers else []), (list(unassigned_hands) if unassigned_hands else [])
        self.raw_body_trackers, self._status_ok, self._status_disc = (list(raw_body_trackers) if raw_body_trackers else []), status_ok, status_disconnected
    def attach_to_skeleton(self, skeleton: Any) -> None:
        if not self.skel_trackers: raise RuntimeError("Call create_trackers() or bind_trackers() first")
        if hasattr(skeleton, "set_trackers"): skeleton.set_trackers(self.skel_trackers)
        if self.unassigned_hands: skeleton.fallback_trackers_override = list(self.unassigned_hands)
    def reset_state(self) -> None:
        self._prev_ns, self._prev_rc, self._out_idx, self._cur_cos_psi, self._cur_sin_psi = 0, None, 0, [1.0] * N_IMU, [0.0] * N_IMU
        self.a_world[:] = 0.0; self.age_ms_9[:] = 0.0
    def _update_seg_psi(self, rc: int) -> None:
        psi = self.recording.prescan.seg_psi.get(rc, self._identity_psi); self._cur_cos_psi, self._cur_sin_psi = np.cos(psi).tolist(), np.sin(psi).tolist()
    def _set_native(self, trk: Any, u: tuple[Any, ...], off: int, conn: bool, now_ns: int, disc_tick: int) -> float:
        st = self._status_ok if conn else self._status_disc
        if trk.status != st: trk.set_status(st)
        trk.pos[0], trk.pos[1], trk.pos[2] = u[off], u[off + 1], u[off + 2]
        _norm_xyzw_into(trk.raw_rot, u[off + 3], u[off + 4], u[off + 5], u[off + 6])
        if not trk.allow_reset: trk.rot[:] = trk.raw_rot
        age = float(u[off + 7]); trk.last_data_tick_ns, trk.age_ms = _tick_ns(conn, age, now_ns, disc_tick), ((age if age >= 0.0 else 0.0) if conn else 1e9)
        return trk.age_ms
    def _set_imu(self, trk: Any, st: Any, qx: float, qy: float, qz: float, qw: float, ax: float, ay: float, az: float, tk_ns: int, age_val: float) -> None:
        if trk.status != st: trk.set_status(st)
        _norm_xyzw_into(trk.raw_rot, qx, qy, qz, qw)
        if not trk.allow_reset: trk.rot[:] = trk.raw_rot
        trk.acc[0], trk.acc[1], trk.acc[2] = ax, ay, az; trk.last_data_tick_ns, trk.age_ms = tk_ns, age_val
    def feed_frame(self, frame_idx: int, *, on_reset: Callable[[ResetEvent], None] | None = None) -> FrameStep:
        if self.head_tracker is None: raise RuntimeError("No trackers bound")
        u = _hr1_unpack_from(self._raw_u8, frame_idx * SLIMEHR1_RECORD_BYTES)
        now_ns, wall_ms, flags, rc = int(u[0]), int(u[1]), int(u[2]), int(u[3])
        t_s, dt_s = (now_ns - self._t0_ns) * 1e-9, ((now_ns - self._prev_ns) * 1e-9 if self._prev_ns != 0 else 0.0)
        self._prev_ns = now_ns; reset_event: ResetEvent | None = None
        if self._prev_rc is None: self._prev_rc = rc; self._update_seg_psi(rc)
        elif rc != self._prev_rc:
            rr = self.recording.reset_map.get(rc)
            reset_event = ResetEvent(int(frame_idx), t_s, now_ns, wall_ms, self._prev_rc, rc, rr.reset_type if rr else "yaw", rr.source if rr else "")
            self._prev_rc = rc; self._update_seg_psi(rc)
            if on_reset is not None: on_reset(reset_event)
        disc_tick, hmd_conn = max(1, now_ns - 1_000_000_000), (flags & HR_FLAG_HMD_CONN) != 0
        hmd_age = self._set_native(self.head_tracker, u, 4, hmd_conn, now_ns, disc_tick)
        if self.l_hand_tracker is not None: self._set_native(self.l_hand_tracker, u, 12, (flags & HR_FLAG_L_HAND_CONN) != 0, now_ns, disc_tick)
        if self.r_hand_tracker is not None: self._set_native(self.r_hand_tracker, u, 20, (flags & HR_FLAG_R_HAND_CONN) != 0, now_ns, disc_tick)
        any_stale, has_raw, cos_l, sin_l, aw, age9 = ((not hmd_conn) or (hmd_age > 50.0)), (len(self.imu_raw) == N_IMU), self._cur_cos_psi, self._cur_sin_psi, self.a_world, self.age_ms_9
        for j in range(N_IMU):
            off, i_conn = 28 + j * 12, (flags & (1 << (HR_FLAG_IMU_CONN_BASE + j))) != 0
            i_st, ax, ay, az, i_age = (self._status_ok if i_conn else self._status_disc), float(u[off + 8]), float(u[off + 9]), float(u[off + 10]), float(u[off + 11])
            cp, sp = cos_l[j], sin_l[j]; awx, awy, awz = cp * ax + sp * az, ay, -sp * ax + cp * az
            aw[j, 0], aw[j, 1], aw[j, 2] = awx, awy, awz
            act, age_val = self._active_imu_flags[j], ((i_age if i_age >= 0.0 else 0.0) if i_conn else 1e9)
            age9[j] = age_val if act else 0.0
            if act and ((not i_conn) or (age_val > 50.0)): any_stale = True
            tk_ns = _tick_ns(i_conn, i_age, now_ns, disc_tick)
            self._set_imu(self.imu_skel[j], i_st, u[off + 4], u[off + 5], u[off + 6], u[off + 7], awx, awy, awz, tk_ns, age_val)
            if has_raw: self._set_imu(self.imu_raw[j], i_st, u[off], u[off + 1], u[off + 2], u[off + 3], ax, ay, az, tk_ns, age_val)
        if self.is_six_tracker: aw[1], age9[1], aw[7], aw[8], age9[7], age9[8] = aw[0], age9[0], 0.0, 0.0, 0.0, 0.0
        out_idx = self._out_idx; self._out_idx += 1
        return FrameStep(int(frame_idx), out_idx, now_ns, wall_ms, t_s, dt_s, flags, rc, hmd_conn, hmd_age, any_stale, (flags & HR_FLAG_PAUSE_TRACKING) != 0, reset_event)
    def iter_frames(self, *, on_reset: Callable[[ResetEvent], None] | None = None) -> Iterator[FrameStep]:
        for f_idx in range(self.start_frame, self.end_frame, self.stride): yield self.feed_frame(f_idx, on_reset=on_reset)


class SlimebinArrays(NamedTuple):
    """Compiled C-contiguous SLIMEHR1 arrays for @njit(nogil=True, cache=True) replay.

    All fields are C-contiguous NumPy arrays (zero Python objects, lists, dicts, or None).
    Quaternions are stored in canonical [w, x, y, z] order (unnormalized float32 from SLIMEHR1;
    widen with explicit np.float64(...) and normalize via norm_wxyz_f32_s inside @njit).
    """
    nano_time: np.ndarray       # (N,) int64
    wall_ms: np.ndarray         # (N,) int64
    flags: np.ndarray           # (N,) uint32
    rc: np.ndarray              # (N,) int32
    nat_pos: np.ndarray         # (N, 3, 3) float32  (0=HEAD, 1=LEFT_HAND, 2=RIGHT_HAND)
    nat_rot: np.ndarray         # (N, 3, 4) float32  canonical [w, x, y, z]
    nat_age: np.ndarray         # (N, 3) float32
    imu_raw_q: np.ndarray       # (N, 9, 4) float32  canonical [w, x, y, z]
    imu_adj_q: np.ndarray       # (N, 9, 4) float32  canonical [w, x, y, z]
    imu_acc: np.ndarray         # (N, 9, 3) float32
    imu_age: np.ndarray         # (N, 9) float32
    seg_psi_cos: np.ndarray     # (R, 9) float64     indexed by rc - meta_i64[SB_I64_SEG_RC_BASE]
    seg_psi_sin: np.ndarray     # (R, 9) float64     indexed by rc - meta_i64[SB_I64_SEG_RC_BASE]
    rc_reset_type: np.ndarray   # (R,) int32         RST_TYPE_* indexed by rc - seg_rc_base
    rst_frame_idx: np.ndarray   # (K,) int32         rc transition frame indices
    rst_rc_old: np.ndarray      # (K,) int32         rc before transition
    rst_rc_new: np.ndarray      # (K,) int32         rc after transition
    rst_type: np.ndarray        # (K,) int32         RST_TYPE_* per transition
    use_rmo: np.ndarray         # (1,) uint8         RefSeeded raw mount override flag (0/1)
    rmo_rc: np.ndarray          # (1,) int64         RefSeeded raw mount override rc (-1 unused)
    rmo_l_wxyz: np.ndarray      # (9, 4) float64     canonical [w, x, y, z] left mount override
    rmo_r_wxyz: np.ndarray      # (9, 4) float64     canonical [w, x, y, z] right mount override
    has_hand_l: np.ndarray      # (1,) uint8         left hand tracker present (0/1)
    has_hand_r: np.ndarray      # (1,) uint8         right hand tracker present (0/1)
    meta_i64: np.ndarray        # (8,) int64         SB_I64_* scalars


class LivePoseOutArrays(NamedTuple):
    """Pre-allocated C-contiguous SLIMELV2 output arrays & summary accumulators for @njit.

    All fields are C-contiguous NumPy arrays (zero Python objects, lists, dicts, or None).
    Matches SLIMELV2_REC_DTYPE (1288 B/frame) byte-for-byte via write_live_pose_bulk().
    Supports direct deferred LiveSwap bit-29 patching:
        out.live_flags[i0:i1] |= np.uint32(LIVE_FLAG_SWAP_ACTIVE)
    """
    t_s: np.ndarray                 # (M,) float64
    frame_idx: np.ndarray           # (M,) int32
    rc: np.ndarray                  # (M,) int32
    bones: np.ndarray               # (M, 18, 10) float32  head[0:3], tail[3:6], q_xyzw[6:10]
    applied_yaw_deg: np.ndarray     # (M, 9) float32
    target_yaw_deg: np.ndarray      # (M, 9) float32
    ah_state_code: np.ndarray       # (M,) int32
    live_flags: np.ndarray          # (M,) uint32
    floor_gain: np.ndarray          # (M,) float32
    n_green: np.ndarray             # (M,) int32
    u_hat_live: np.ndarray          # (M, 8, 6) float32
    edge_min_eig: np.ndarray        # (M, 9) float32
    online_mount_deg: np.ndarray    # (M, 7) float32
    seated_applied_deg: np.ndarray  # (M, 9) float32
    seated_est_dpm: np.ndarray      # (M, 9) float32
    hd_weight: np.ndarray           # (M, 9) float32
    svf_node_info: np.ndarray       # (M, 9) float32
    computed_leg_pos: np.ndarray    # (M, 5, 3) float32
    leg_tweaks_blend: np.ndarray    # (M,) float32
    out_i64: np.ndarray             # (16,) int64   OUT_I64_* counters
    out_f64: np.ndarray             # (16,) float64 OUT_F64_* accumulators
    out_u8: np.ndarray              # (16,) uint8   OUT_U8_* flags


@njit(nogil=True, cache=True)
def _extract_hr1_arrays_njit(
    raw_i64: np.ndarray, raw_u32: np.ndarray, raw_i32: np.ndarray, raw_f32: np.ndarray,
    nano_time: np.ndarray, wall_ms: np.ndarray, flags: np.ndarray, rc: np.ndarray,
    nat_pos: np.ndarray, nat_rot: np.ndarray, nat_age: np.ndarray,
    imu_raw_q: np.ndarray, imu_adj_q: np.ndarray, imu_acc: np.ndarray, imu_age: np.ndarray,
) -> None:
    n = raw_i64.shape[0]
    for i in range(n):
        nano_time[i] = raw_i64[i, 0]
        wall_ms[i] = raw_i64[i, 1]
        flags[i] = raw_u32[i, 4]
        rc[i] = raw_i32[i, 5]
        for s in range(3):
            b = 6 + s * 8
            nat_pos[i, s, 0] = raw_f32[i, b]
            nat_pos[i, s, 1] = raw_f32[i, b + 1]
            nat_pos[i, s, 2] = raw_f32[i, b + 2]
            nat_rot[i, s, 0] = raw_f32[i, b + 6]
            nat_rot[i, s, 1] = raw_f32[i, b + 3]
            nat_rot[i, s, 2] = raw_f32[i, b + 4]
            nat_rot[i, s, 3] = raw_f32[i, b + 5]
            nat_age[i, s] = raw_f32[i, b + 7]
        for j in range(9):
            b = 30 + j * 12
            imu_raw_q[i, j, 0] = raw_f32[i, b + 3]
            imu_raw_q[i, j, 1] = raw_f32[i, b]
            imu_raw_q[i, j, 2] = raw_f32[i, b + 1]
            imu_raw_q[i, j, 3] = raw_f32[i, b + 2]
            imu_adj_q[i, j, 0] = raw_f32[i, b + 7]
            imu_adj_q[i, j, 1] = raw_f32[i, b + 4]
            imu_adj_q[i, j, 2] = raw_f32[i, b + 5]
            imu_adj_q[i, j, 3] = raw_f32[i, b + 6]
            imu_acc[i, j, 0] = raw_f32[i, b + 8]
            imu_acc[i, j, 1] = raw_f32[i, b + 9]
            imu_acc[i, j, 2] = raw_f32[i, b + 10]
            imu_age[i, j] = raw_f32[i, b + 11]


@njit(nogil=True, cache=True)
def norm_wxyz_f32_s(wf: np.float32, xf: np.float32, yf: np.float32, zf: np.float32):
    w, x, y, z = np.float64(wf), np.float64(xf), np.float64(yf), np.float64(zf)
    n2 = x * x + y * y + z * z + w * w
    if n2 <= 1e-12 or not math.isfinite(n2):
        return 1.0, 0.0, 0.0, 0.0
    inv = 1.0 / math.sqrt(n2)
    return w * inv, x * inv, y * inv, z * inv


@njit(nogil=True, cache=True)
def mul_quat_wxyz3_s(
    lw: float, lx: float, ly: float, lz: float,
    mw: float, mx: float, my: float, mz: float,
    rw: float, rx: float, ry: float, rz: float,
):
    tx = lw * mx + lx * mw + ly * mz - lz * my
    ty = lw * my - lx * mz + ly * mw + lz * mx
    tz = lw * mz + lx * my - ly * mx + lz * mw
    tw = lw * mw - lx * mx - ly * my - lz * mz
    qx = tw * rx + tx * rw + ty * rz - tz * ry
    qy = tw * ry - tx * rz + ty * rw + tz * rx
    qz = tw * rz + tx * ry - ty * rx + tz * rw
    qw = tw * rw - tx * rx - ty * ry - tz * rz
    n2 = qx * qx + qy * qy + qz * qz + qw * qw
    if n2 <= 1e-12 or not math.isfinite(n2):
        return 1.0, 0.0, 0.0, 0.0
    inv = 1.0 / math.sqrt(n2)
    return qw * inv, qx * inv, qy * inv, qz * inv


@njit(nogil=True, cache=True)
def tick_ns_s(conn: bool, age_ms: float, now_ns: int, disc_tick: int) -> int:
    if not conn:
        return disc_tick
    if age_ms >= 0.0:
        return now_ns - np.int64(math.floor(age_ms * 1_000_000.0 + 0.5))
    return 0


@njit(nogil=True, cache=True)
def lookup_seg_psi_njit(sb: SlimebinArrays, rc: int, out_cos9: np.ndarray, out_sin9: np.ndarray) -> None:
    idx = rc - sb.meta_i64[SB_I64_SEG_RC_BASE]
    n_rc = sb.meta_i64[SB_I64_SEG_RC_LEN]
    if 0 <= idx < n_rc:
        for j in range(9):
            out_cos9[j] = sb.seg_psi_cos[idx, j]
            out_sin9[j] = sb.seg_psi_sin[idx, j]
    else:
        for j in range(9):
            out_cos9[j] = 1.0
            out_sin9[j] = 0.0


@njit(nogil=True, cache=True)
def lookup_reset_type_njit(sb: SlimebinArrays, rc_old: int, rc_new: int) -> int:
    n_rst = sb.meta_i64[SB_I64_N_RESETS]
    for k in range(n_rst):
        if sb.rst_rc_old[k] == rc_old and sb.rst_rc_new[k] == rc_new:
            return int(sb.rst_type[k])
    for k in range(n_rst):
        if sb.rst_rc_new[k] == rc_new:
            return int(sb.rst_type[k])
    idx = rc_new - sb.meta_i64[SB_I64_SEG_RC_BASE]
    if 0 <= idx < sb.meta_i64[SB_I64_SEG_RC_LEN]:
        return int(sb.rc_reset_type[idx])
    return RST_TYPE_YAW


@njit(nogil=True, cache=True)
def extract_dump_bones_row_njit(
    hpos: np.ndarray, tpos: np.ndarray, grot: np.ndarray, roff: np.ndarray,
    idx18: np.ndarray, out_bones: np.ndarray, out_idx: int,
) -> None:
    for k in range(18):
        b = idx18[k]
        gw, gx, gy, gz = grot[b, 0], grot[b, 1], grot[b, 2], grot[b, 3]
        ow, ox, oy, oz = roff[b, 0], roff[b, 1], roff[b, 2], roff[b, 3]
        if ow == 1.0 and ox == 0.0 and oy == 0.0 and oz == 0.0:
            qw, qx, qy, qz = gw, gx, gy, gz
        else:
            qw, qx, qy, qz = qmul_s(gw, gx, gy, gz, ow, -ox, -oy, -oz)
        n2 = qw * qw + qx * qx + qy * qy + qz * qz
        if n2 > 1e-12 and math.isfinite(n2):
            inv = 1.0 / math.sqrt(n2)
            qw *= inv; qx *= inv; qy *= inv; qz *= inv
        else:
            qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
        out_bones[out_idx, k, 0] = np.float32(hpos[b, 0])
        out_bones[out_idx, k, 1] = np.float32(hpos[b, 1])
        out_bones[out_idx, k, 2] = np.float32(hpos[b, 2])
        out_bones[out_idx, k, 3] = np.float32(tpos[b, 0])
        out_bones[out_idx, k, 4] = np.float32(tpos[b, 1])
        out_bones[out_idx, k, 5] = np.float32(tpos[b, 2])
        out_bones[out_idx, k, 6] = np.float32(qx)
        out_bones[out_idx, k, 7] = np.float32(qy)
        out_bones[out_idx, k, 8] = np.float32(qz)
        out_bones[out_idx, k, 9] = np.float32(qw)


@njit(nogil=True, cache=True)
def extract_computed_leg_pos_row_njit(
    comp_pos: np.ndarray, tpos: np.ndarray, fb_idx5: np.ndarray,
    out_legs: np.ndarray, out_idx: int,
) -> None:
    for k in range(5):
        p0, p1, p2 = comp_pos[k, 0], comp_pos[k, 1], comp_pos[k, 2]
        if math.isfinite(p0) and math.isfinite(p1) and math.isfinite(p2):
            out_legs[out_idx, k, 0] = np.float32(p0)
            out_legs[out_idx, k, 1] = np.float32(p1)
            out_legs[out_idx, k, 2] = np.float32(p2)
        else:
            fb = fb_idx5[k]
            out_legs[out_idx, k, 0] = np.float32(tpos[fb, 0])
            out_legs[out_idx, k, 1] = np.float32(tpos[fb, 1])
            out_legs[out_idx, k, 2] = np.float32(tpos[fb, 2])


def _fill_rmo_wxyz(dst: np.ndarray, src_xyzw: Sequence[Sequence[float]] | None) -> None:
    dst[:, 0] = 1.0
    dst[:, 1:4] = 0.0
    if src_xyzw is None:
        return
    for j in range(min(N_IMU, len(src_xyzw))):
        q = src_xyzw[j]
        if len(q) >= 4:
            _norm_xyzw_into(dst[j], float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def build_slimebin_arrays(
    recording: SlimebinRecording,
    *,
    layout: int = 9,
    f_start: int = 0,
    f_end: int | None = None,
    seg_psi_override: Mapping[int, Sequence[float]] | None = None,
    use_raw_mount_override: bool = False,
    raw_mount_override_rc: int = -1,
    raw_mount_left_xyzw: Sequence[Sequence[float]] | None = None,
    raw_mount_right_xyzw: Sequence[Sequence[float]] | None = None,
    has_hand_l: bool | None = None,
    has_hand_r: bool | None = None,
) -> SlimebinArrays:
    """Build C-contiguous SlimebinArrays from a SlimebinRecording without Python frame loops."""
    if layout not in (6, 9):
        raise ValueError(f"Unsupported layout={layout}")
    recs = recording.records
    n_total = int(recs.shape[0])
    fs = max(0, int(f_start))
    n_ext = n_total if f_end is None else min(n_total, max(0, int(f_end)))
    if fs > n_ext:
        fs = n_ext
    t0_ns = int(recs["nano_time"][0]) if n_total > 0 else 0

    nano_time = np.empty(n_ext, dtype=np.int64)
    wall_ms = np.empty(n_ext, dtype=np.int64)
    flags = np.empty(n_ext, dtype=np.uint32)
    rc = np.empty(n_ext, dtype=np.int32)
    nat_pos = np.empty((n_ext, N_NATIVE, 3), dtype=np.float32)
    nat_rot = np.empty((n_ext, N_NATIVE, 4), dtype=np.float32)
    nat_age = np.empty((n_ext, N_NATIVE), dtype=np.float32)
    imu_raw_q = np.empty((n_ext, N_IMU, 4), dtype=np.float32)
    imu_adj_q = np.empty((n_ext, N_IMU, 4), dtype=np.float32)
    imu_acc = np.empty((n_ext, N_IMU, 3), dtype=np.float32)
    imu_age = np.empty((n_ext, N_IMU), dtype=np.float32)

    if n_ext > 0:
        sub = recs[:n_ext]
        if sys.byteorder == "little" and sub.dtype == SLIMEHR1_REC_DTYPE and sub.flags.c_contiguous:
            u8 = sub.view(np.uint8).reshape(n_ext, SLIMEHR1_RECORD_BYTES)
            _extract_hr1_arrays_njit(
                u8.view(np.int64), u8.view(np.uint32), u8.view(np.int32), u8.view(np.float32),
                nano_time, wall_ms, flags, rc,
                nat_pos, nat_rot, nat_age, imu_raw_q, imu_adj_q, imu_acc, imu_age,
            )
        else:
            nano_time[:] = sub["nano_time"]
            wall_ms[:] = sub["wall_ms"]
            flags[:] = sub["flags"]
            rc[:] = sub["reset_counter"]
            nat_pos[:] = sub["native"]["pos"]
            nr = sub["native"]["rot"]
            nat_rot[:, :, 0] = nr[:, :, 3]
            nat_rot[:, :, 1:4] = nr[:, :, 0:3]
            nat_age[:] = sub["native"]["age_ms"]
            ir = sub["imu"]["raw_rot"]
            imu_raw_q[:, :, 0] = ir[:, :, 3]
            imu_raw_q[:, :, 1:4] = ir[:, :, 0:3]
            ia = sub["imu"]["adj_rot"]
            imu_adj_q[:, :, 0] = ia[:, :, 3]
            imu_adj_q[:, :, 1:4] = ia[:, :, 0:3]
            imu_acc[:] = sub["imu"]["lin_acc"]
            imu_age[:] = sub["imu"]["age_ms"]

    if n_ext > 0:
        rc_min = int(rc.min())
        rc_max = int(rc.max())
        seg_rc_base = 0 if (rc_min >= 0 and rc_max < 65536) else rc_min
        seg_rc_len = (rc_max - seg_rc_base) + 1
        if seg_rc_len > 65536:
            raise ValueError(f"Reset counter span [{rc_min}..{rc_max}] exceeds dense table limit")
    else:
        seg_rc_base, seg_rc_len = 0, 1

    seg_psi_cos = np.ones((seg_rc_len, N_IMU), dtype=np.float64)
    seg_psi_sin = np.zeros((seg_rc_len, N_IMU), dtype=np.float64)
    rc_reset_type = np.zeros(seg_rc_len, dtype=np.int32)

    pre = recording.prescan
    for seg_rc, psi_vec in pre.seg_psi.items():
        idx = int(seg_rc) - seg_rc_base
        if 0 <= idx < seg_rc_len:
            pv = np.asarray(psi_vec, dtype=np.float64)
            seg_psi_cos[idx, :] = np.cos(pv[:N_IMU])
            seg_psi_sin[idx, :] = np.sin(pv[:N_IMU])
    if seg_psi_override is not None:
        for seg_rc, psi_vec in seg_psi_override.items():
            idx = int(seg_rc) - seg_rc_base
            if 0 <= idx < seg_rc_len:
                pv = np.asarray(psi_vec, dtype=np.float64)
                seg_psi_cos[idx, :] = np.cos(pv[:N_IMU])
                seg_psi_sin[idx, :] = np.sin(pv[:N_IMU])

    for seg_rc, rr in recording.reset_map.items():
        idx = int(seg_rc) - seg_rc_base
        if 0 <= idx < seg_rc_len:
            rc_reset_type[idx] = encode_reset_type(rr.reset_type)

    if pre.transitions:
        trs = [tr for tr in pre.transitions if tr.frame_idx < n_ext]
        k_rst = len(trs)
        rst_frame_idx = np.empty(k_rst, dtype=np.int32)
        rst_rc_old = np.empty(k_rst, dtype=np.int32)
        rst_rc_new = np.empty(k_rst, dtype=np.int32)
        rst_type = np.empty(k_rst, dtype=np.int32)
        for k, tr in enumerate(trs):
            rst_frame_idx[k] = int(tr.frame_idx)
            rst_rc_old[k] = int(tr.rc_old)
            rst_rc_new[k] = int(tr.rc_new)
            rt_code = encode_reset_type(tr.reset_type)
            rst_type[k] = rt_code
            idx = int(tr.rc_new) - seg_rc_base
            if 0 <= idx < seg_rc_len:
                rc_reset_type[idx] = rt_code
    elif n_ext > 1:
        ch_idx = np.flatnonzero(rc[1:] != rc[:-1]) + 1
        k_rst = int(ch_idx.shape[0])
        rst_frame_idx = np.ascontiguousarray(ch_idx, dtype=np.int32)
        rst_rc_old = np.ascontiguousarray(rc[ch_idx - 1], dtype=np.int32) if k_rst > 0 else np.empty(0, dtype=np.int32)
        rst_rc_new = np.ascontiguousarray(rc[ch_idx], dtype=np.int32) if k_rst > 0 else np.empty(0, dtype=np.int32)
        rst_type = np.empty(k_rst, dtype=np.int32)
        for k in range(k_rst):
            rr = recording.reset_map.get(int(rst_rc_new[k]))
            rst_type[k] = encode_reset_type(rr.reset_type if rr is not None else "yaw")
    else:
        k_rst = 0
        rst_frame_idx = np.empty(0, dtype=np.int32)
        rst_rc_old = np.empty(0, dtype=np.int32)
        rst_rc_new = np.empty(0, dtype=np.int32)
        rst_type = np.empty(0, dtype=np.int32)

    use_rmo_arr = np.array([1 if use_raw_mount_override else 0], dtype=np.uint8)
    rmo_rc_arr = np.array([int(raw_mount_override_rc)], dtype=np.int64)
    rmo_l_wxyz = np.empty((N_IMU, 4), dtype=np.float64)
    rmo_r_wxyz = np.empty((N_IMU, 4), dtype=np.float64)
    _fill_rmo_wxyz(rmo_l_wxyz, raw_mount_left_xyzw)
    _fill_rmo_wxyz(rmo_r_wxyz, raw_mount_right_xyzw)

    hl = pre.any_l_hand_conn if has_hand_l is None else bool(has_hand_l)
    hr = pre.any_r_hand_conn if has_hand_r is None else bool(has_hand_r)
    has_hand_l_arr = np.array([1 if hl else 0], dtype=np.uint8)
    has_hand_r_arr = np.array([1 if hr else 0], dtype=np.uint8)

    meta_i64 = np.zeros(SB_I64_LEN, dtype=np.int64)
    meta_i64[SB_I64_N_FRAMES] = n_ext
    meta_i64[SB_I64_T0_NS] = t0_ns
    meta_i64[SB_I64_SEG_RC_BASE] = seg_rc_base
    meta_i64[SB_I64_SEG_RC_LEN] = seg_rc_len
    meta_i64[SB_I64_N_RESETS] = k_rst
    meta_i64[SB_I64_F_START] = fs
    meta_i64[SB_I64_F_END] = n_ext
    meta_i64[SB_I64_LAYOUT] = int(layout)

    return SlimebinArrays(
        nano_time, wall_ms, flags, rc,
        nat_pos, nat_rot, nat_age,
        imu_raw_q, imu_adj_q, imu_acc, imu_age,
        seg_psi_cos, seg_psi_sin, rc_reset_type,
        rst_frame_idx, rst_rc_old, rst_rc_new, rst_type,
        use_rmo_arr, rmo_rc_arr, rmo_l_wxyz, rmo_r_wxyz,
        has_hand_l_arr, has_hand_r_arr, meta_i64,
    )


def allocate_live_pose_out(max_out_frames: int, *, enabled: bool = True) -> LivePoseOutArrays:
    """Pre-allocate C-contiguous LivePoseOutArrays (zero-alloc when enabled=False or cap=0)."""
    cap = max(0, int(max_out_frames)) if enabled else 0
    out_i64 = np.zeros(OUT_I64_LEN, dtype=np.int64)
    out_i64[OUT_I64_CAP] = cap
    out_f64 = np.zeros(OUT_F64_LEN, dtype=np.float64)
    out_f64[OUT_F64_HD_MIN_W] = 1.0
    out_f64[OUT_F64_T_ALL_GREEN_S] = math.nan
    out_f64[OUT_F64_T0_MAX_ERR_DEG] = math.nan
    out_u8 = np.zeros(OUT_U8_LEN, dtype=np.uint8)
    out_u8[OUT_U8_ENABLED] = 1 if (enabled and cap > 0) else 0
    return LivePoseOutArrays(
        t_s=np.zeros(cap, dtype=np.float64),
        frame_idx=np.zeros(cap, dtype=np.int32),
        rc=np.zeros(cap, dtype=np.int32),
        bones=np.zeros((cap, N_DUMP_BONES, 10), dtype=np.float32),
        applied_yaw_deg=np.zeros((cap, N_DUMP_IMUS), dtype=np.float32),
        target_yaw_deg=np.zeros((cap, N_DUMP_IMUS), dtype=np.float32),
        ah_state_code=np.full(cap, -1, dtype=np.int32),
        live_flags=np.zeros(cap, dtype=np.uint32),
        floor_gain=np.zeros(cap, dtype=np.float32),
        n_green=np.zeros(cap, dtype=np.int32),
        u_hat_live=np.zeros((cap, N_EDGES, 6), dtype=np.float32),
        edge_min_eig=np.zeros((cap, TOTAL_EDGE_SLOTS), dtype=np.float32),
        online_mount_deg=np.zeros((cap, N_MOUNT_SLOTS), dtype=np.float32),
        seated_applied_deg=np.zeros((cap, N_DUMP_IMUS), dtype=np.float32),
        seated_est_dpm=np.zeros((cap, N_DUMP_IMUS), dtype=np.float32),
        hd_weight=np.zeros((cap, N_DUMP_IMUS), dtype=np.float32),
        svf_node_info=np.zeros((cap, N_DUMP_IMUS), dtype=np.float32),
        computed_leg_pos=np.zeros((cap, N_COMPUTED_LEG_POS, 3), dtype=np.float32),
        leg_tweaks_blend=np.zeros(cap, dtype=np.float32),
        out_i64=out_i64,
        out_f64=out_f64,
        out_u8=out_u8,
    )


def write_live_pose_bulk(
    path: str | Path,
    out: LivePoseOutArrays,
    n_written: int | None = None,
    *,
    layout: int = 9,
    stride: int = 1,
    chunk_frames: int = 16384,
) -> Path:
    """Bulk-write LivePoseOutArrays to byte-exact SLIMELV2 binary file."""
    n = int(out.out_i64[OUT_I64_N_WRITTEN]) if n_written is None else int(n_written)
    cap = int(out.t_s.shape[0])
    if n < 0 or n > cap:
        raise ValueError(f"Invalid n_written={n} for LivePoseOutArrays capacity={cap}")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(pack_slimelv2_header(layout, stride))
        if n > 0:
            c_cap = min(max(1, int(chunk_frames)), n)
            buf = np.empty(c_cap, dtype=SLIMELV2_REC_DTYPE)
            for s in range(0, n, c_cap):
                e = min(n, s + c_cap)
                c = buf[: e - s]
                c["t_s"] = out.t_s[s:e]
                c["frame_idx"] = out.frame_idx[s:e]
                c["rc"] = out.rc[s:e]
                c["bones"] = out.bones[s:e]
                c["applied_yaw_deg"] = out.applied_yaw_deg[s:e]
                c["target_yaw_deg"] = out.target_yaw_deg[s:e]
                c["ah_state_code"] = out.ah_state_code[s:e]
                c["live_flags"] = out.live_flags[s:e].view(np.int32)
                c["floor_gain"] = out.floor_gain[s:e]
                c["n_green"] = out.n_green[s:e]
                c["u_hat_live"] = out.u_hat_live[s:e]
                c["edge_min_eig"] = out.edge_min_eig[s:e]
                c["online_mount_deg"] = out.online_mount_deg[s:e]
                c["seated_applied_deg"] = out.seated_applied_deg[s:e]
                c["seated_est_dpm"] = out.seated_est_dpm[s:e]
                c["hd_weight"] = out.hd_weight[s:e]
                c["svf_node_info"] = out.svf_node_info[s:e]
                c["computed_leg_pos"] = out.computed_leg_pos[s:e]
                c["leg_tweaks_blend"] = out.leg_tweaks_blend[s:e]
                f.write(memoryview(c))
    return out_path


__all__ = [
    "ABSENT_6T_SLOTS", "AH_STATE_TO_CODE", "CODE_TO_AH_STATE", "COMPUTED_LEG_NAMES", "DUMP_BONE_NAMES", "HR_FLAG_HMD_CONN", "HR_FLAG_IMU_CONN_BASE", "HR_FLAG_L_HAND_CONN", "HR_FLAG_PAUSE_TRACKING", "HR_FLAG_R_HAND_CONN", "HR_FLAG_SPINE_IK_ACTIVE", "HR_FLAG_UPDATE_MASK", "IMU_NAMES",
    "LIVE_FLAG_EDGE_GREEN_BASE", "LIVE_FLAG_EDGE_SLIP_BASE", "LIVE_FLAG_HMD_LOST", "LIVE_FLAG_LEG_TWEAKS_STANDING", "LIVE_FLAG_ONLINE_MOUNTING", "LIVE_FLAG_POSE_GUARD_ACTIVE", "LIVE_FLAG_RECENTER_STABILIZING", "LIVE_FLAG_SEATED_POSTURE", "LIVE_FLAG_SHIFT_DETECTED", "LIVE_FLAG_SPINE_ACTIVE", "LIVE_FLAG_STRAP_ALL_GREEN", "LIVE_FLAG_STRAP_LOCKED_GREEN", "LIVE_FLAG_SVF_BAND_OK", "LIVE_FLAG_SWAP_ACTIVE",
    "NATIVE_NAMES", "N_COMPUTED_LEG_POS", "N_DUMP_BONES", "N_DUMP_IMUS", "N_EDGES", "N_IMU", "N_MOUNT_SLOTS", "N_NATIVE", "N_OUT_JOINTS", "OUT_JOINT_NAMES", "SLIMEHR1_HEADER_BYTES", "SLIMEHR1_IMU_DTYPE", "SLIMEHR1_MAGIC", "SLIMEHR1_NATIVE_DTYPE", "SLIMEHR1_RECORD_BYTES", "SLIMEHR1_REC_DTYPE", "SLIMEHR1_VERSION",
    "SLIMELV1_MAGIC", "SLIMELV1_RECORD_BYTES", "SLIMELV1_REC_DTYPE", "SLIMELV1_VERSION", "SLIMELV2_HEADER_BYTES", "SLIMELV2_MAGIC", "SLIMELV2_RECORD_BYTES", "SLIMELV2_REC_DTYPE", "SLIMELV2_VERSION", "SLOTS_6T", "SLOTS_9T", "TOTAL_EDGE_SLOTS",
    "FrameStep", "RcTransition", "ReplayTracker", "ResetEvent", "ResetRecord", "SlimeHr1Header", "SlimeLv2Dump", "SlimeLv2Header", "SlimeLv2Writer", "SlimebinFeeder", "SlimebinPrescan", "SlimebinRecording", "encode_ah_state", "extract_computed_leg_pos", "extract_dump_bones", "load_slimebin", "pack_slimelv2_header", "read_slimelv2", "write_slimelv2",
    "COMPUTED_LEG_FALLBACK_IDX", "DUMP_BONE_IDX", "LivePoseOutArrays", "OUT_F64_HD_MIN_W", "OUT_F64_LAST_T_S", "OUT_F64_LEN", "OUT_F64_MAX_MOUNT_DEG", "OUT_F64_MAX_STRETCH_MM", "OUT_F64_MAX_YAW_DEG", "OUT_F64_T0_MAX_ERR_DEG", "OUT_F64_T_ALL_GREEN_S",
    "OUT_I64_CAP", "OUT_I64_GLITCH_HOLD_EVENTS", "OUT_I64_HD_ACTIVE_TICKS", "OUT_I64_HD_DAMPED_TICKS", "OUT_I64_HMD_LOST_EVENTS", "OUT_I64_LAST_NS", "OUT_I64_LEN", "OUT_I64_NAN_COUNT", "OUT_I64_N_REPLAYED", "OUT_I64_N_SLIP_EVENTS", "OUT_I64_N_WRITTEN", "OUT_I64_PSI_UPDATES_MIDCLIP", "OUT_I64_SD_ACTIVE_TICKS", "OUT_I64_SD_MAX_ACTIVE_COUNT", "OUT_I64_STALL_HOLD_EVENTS",
    "OUT_U8_ENABLED", "OUT_U8_EVER_SHIFT", "OUT_U8_EVER_SWAP", "OUT_U8_LEN", "OUT_U8_PREV_SLIP_BASE",
    "RST_TYPE_FULL", "RST_TYPE_MOUNTING", "RST_TYPE_YAW",
    "SB_I64_F_END", "SB_I64_F_START", "SB_I64_LAYOUT", "SB_I64_LEN", "SB_I64_N_FRAMES", "SB_I64_N_RESETS", "SB_I64_SEG_RC_BASE", "SB_I64_SEG_RC_LEN", "SB_I64_T0_NS",
    "SlimebinArrays", "allocate_live_pose_out", "build_slimebin_arrays", "decode_reset_type", "encode_reset_type", "extract_computed_leg_pos_row_njit", "extract_dump_bones_row_njit", "lookup_reset_type_njit", "lookup_seg_psi_njit", "mul_quat_wxyz3_s", "norm_wxyz_f32_s", "tick_ns_s", "write_live_pose_bulk",
]
