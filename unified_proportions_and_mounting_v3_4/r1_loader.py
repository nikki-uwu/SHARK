"""R1: Lean NumPy SLIMEHR1/SLIMEHR2 loader with true sample timestamps (no height shift)."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

MAGIC = b"SLIMEHR1"
MAGIC_V2 = b"SLIMEHR2"
HEADER_BYTES = 32
RECORD_BYTES = 776
RECORD_BYTES_V2 = 884

OPTICAL_SENSORS = ["HEAD", "L_CTRL", "R_CTRL"]
IMU_SENSORS = ["CHEST", "WAIST", "HIP", "L_TH", "R_TH", "L_SH", "R_SH", "L_UA", "R_UA"]
SENSORS = OPTICAL_SENSORS + IMU_SENSORS

# SLIMEHR binary order for IMUs: [HIP, WAIST, CHEST, L_TH, R_TH, L_SH, R_SH, L_UA, R_UA].
SENSOR_TO_IMU_IDX = {
    "HIP": 0,
    "WAIST": 1,
    "CHEST": 2,
    "L_TH": 3,
    "R_TH": 4,
    "L_SH": 5,
    "R_SH": 6,
    "L_UA": 7,
    "R_UA": 8,
}
SENSOR_TO_OPT_IDX = {"HEAD": 0, "L_CTRL": 1, "R_CTRL": 2}
SENSOR_TO_FLAG_BIT = {
    "HEAD": 0,
    "L_CTRL": 1,
    "R_CTRL": 2,
    "HIP": 3,
    "WAIST": 4,
    "CHEST": 5,
    "L_TH": 6,
    "R_TH": 7,
    "L_SH": 8,
    "R_SH": 9,
    "L_UA": 10,
    "R_UA": 11,
}

NATIVE_DTYPE = np.dtype([
    ("pos", "<f4", (3,)),
    ("rot", "<f4", (4,)),  # xyzw
    ("age_ms", "<f4"),
])
IMU_DTYPE = np.dtype([
    ("raw_rot", "<f4", (4,)),  # xyzw
    ("adj_rot", "<f4", (4,)),  # xyzw
    ("lin_acc", "<f4", (3,)),  # world m/s^2 gravity-removed
    ("age_ms", "<f4"),
])
REC_DTYPE = np.dtype([
    ("nano_time", "<i8"),
    ("wall_ms", "<i8"),
    ("flags", "<u4"),
    ("reset_counter", "<i4"),
    ("native", NATIVE_DTYPE, (3,)),
    ("imu", IMU_DTYPE, (9,)),
    ("pre_pos", "<f4", (7, 3)),
    ("post_pos", "<f4", (7, 3)),
    ("pip_deltas", "<f4", (4, 3)),
    ("seq_num", "<i4"),
    ("dropped_frames", "<i4"),
])
assert REC_DTYPE.itemsize == RECORD_BYTES

NATIVE_DTYPE_V2 = np.dtype([
    ("pos", "<f4", (3,)),
    ("rot", "<f4", (4,)),      # xyzw
    ("lin_vel", "<f4", (3,)),  # m/s
    ("ang_vel", "<f4", (3,)),  # rad/s
    ("age_ms", "<f4"),
])
IMU_DTYPE_V2 = np.dtype([
    ("raw_rot", "<f4", (4,)),  # xyzw
    ("adj_rot", "<f4", (4,)),  # xyzw
    ("lin_acc", "<f4", (3,)),  # world m/s^2 gravity-removed
    ("age_ms", "<f4"),
    ("accel_age_ms", "<f4"),
])
REC_DTYPE_V2 = np.dtype([
    ("nano_time", "<i8"),
    ("wall_ms", "<i8"),
    ("flags", "<u4"),
    ("reset_counter", "<i4"),
    ("native", NATIVE_DTYPE_V2, (3,)),
    ("imu", IMU_DTYPE_V2, (9,)),
    ("pre_pos", "<f4", (7, 3)),
    ("post_pos", "<f4", (7, 3)),
    ("pip_deltas", "<f4", (4, 3)),
    ("seq_num", "<i4"),
    ("dropped_frames", "<i4"),
])
assert REC_DTYPE_V2.itemsize == RECORD_BYTES_V2


def _compute_sample_time_s(t_record_s: np.ndarray, age_ms: np.ndarray) -> np.ndarray:
    """Recover true thread/SteamVR sample timestamp t_sample = t_record - age_ms * 1e-3.

    Allows -0.00 ms thread-race float zero (age_ms > -0.5); maps -1.0 sentinels and non-finite
    values to NaN so invalid rows never corrupt valid timestamps.
    """
    ok = np.isfinite(age_ms) & (age_ms > -0.5)
    out = np.full_like(t_record_s, np.nan, dtype=np.float64)
    out[ok] = t_record_s[ok] - age_ms[ok] * 1e-3
    return out


def rot_to_cum_rotvec_deg(
    R_or_q: np.ndarray | Rotation,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Pole-free cumulative world-frame SO(3) rotation vector (deg) via SciPy Rotation.

    Accepts a SciPy Rotation, (N, 3, 3) rotation matrices, or (N, 4) xyzw quaternions.
    Integrates dR = R[k] @ R[k-1].T over valid samples so there are zero gimbal poles.
    """
    if isinstance(R_or_q, Rotation):
        n = len(R_or_q)
        out = np.full((n, 3), np.nan, dtype=np.float64)
        if n == 0:
            return out
        idx = np.arange(n) if valid_mask is None else np.where(np.asarray(valid_mask, dtype=bool))[0]
        if idx.size == 0:
            return out
        vals = np.zeros((idx.size, 3), dtype=np.float64)
        if idx.size >= 2:
            sub = R_or_q[idx]
            vals[1:] = np.cumsum(np.degrees((sub[1:] * sub[:-1].inv()).as_rotvec()), axis=0)
        out[idx] = vals
        return out
    arr = np.asarray(R_or_q, dtype=np.float64)
    n = arr.shape[0]
    out = np.full((n, 3), np.nan, dtype=np.float64)
    if n == 0:
        return out
    is_quat = (arr.ndim == 2 and arr.shape[1] == 4)
    if is_quat:
        ok = np.all(np.isfinite(arr), axis=1) & (np.linalg.norm(arr, axis=1) > 1e-12)
    else:
        ok = np.all(np.isfinite(arr), axis=(1, 2))
    if valid_mask is not None:
        ok = ok & np.asarray(valid_mask, dtype=bool)
    idx = np.where(ok)[0]
    if idx.size == 0:
        return out
    vals = np.zeros((idx.size, 3), dtype=np.float64)
    if idx.size >= 2:
        rot = Rotation.from_quat(arr[idx]) if is_quat else Rotation.from_matrix(arr[idx])
        vals[1:] = np.cumsum(np.degrees((rot[1:] * rot[:-1].inv()).as_rotvec()), axis=0)
    out[idx] = vals
    return out


def compute_omega_from_R(
    R_or_rot: np.ndarray | Rotation,
    t_s: np.ndarray,
    assume_valid: bool = True,
) -> np.ndarray:
    """Centered body-frame angular velocity vector (rad/s) from Rotation or (N, 3, 3) R."""
    rot = (
        R_or_rot
        if isinstance(R_or_rot, Rotation)
        else Rotation.from_matrix(R_or_rot, assume_valid=assume_valid)
    )
    n = len(rot)
    omega = np.zeros((n, 3), dtype=np.float64)
    if n < 2:
        return omega
    if n >= 3:
        drot = rot[:-2].inv() * rot[2:]
        dt = np.maximum(t_s[2:] - t_s[:-2], 1e-6)
        omega[1:-1] = drot.as_rotvec() / dt[:, None]
        omega[0] = (rot[0].inv() * rot[1]).as_rotvec() / max(float(t_s[1] - t_s[0]), 1e-6)
        omega[-1] = (rot[-2].inv() * rot[-1]).as_rotvec() / max(float(t_s[-1] - t_s[-2]), 1e-6)
    else:
        omega[:] = (rot[0].inv() * rot[1]).as_rotvec() / max(float(t_s[1] - t_s[0]), 1e-6)
    return omega


def load_slimebin_raw(path: str | Path) -> dict[str, Any]:
    """Load SLIMEHR1 (776 B) or SLIMEHR2 (884 B) capture with true sample timestamps."""
    bin_path = Path(path)
    raw_bytes = bin_path.read_bytes()
    if len(raw_bytes) < HEADER_BYTES:
        raise ValueError(f"File too short ({len(raw_bytes)} bytes): {bin_path}")
    magic, ver, rec_bytes, n_nat, n_imu, n_out, _ = struct.unpack_from("<8s6i", raw_bytes, 0)
    if magic == MAGIC and ver == 1 and rec_bytes == RECORD_BYTES and n_nat == 3 and n_imu == 9 and n_out == 7:
        is_v2 = False
        dtype = REC_DTYPE
    elif magic == MAGIC_V2 and ver == 2 and rec_bytes == RECORD_BYTES_V2 and n_nat == 3 and n_imu == 9 and n_out == 7:
        is_v2 = True
        dtype = REC_DTYPE_V2
    else:
        raise ValueError(
            f"Unsupported SLIMEHR header in {bin_path}: magic={magic!r}, ver={ver}, "
            f"bytes={rec_bytes}, n_nat={n_nat}, n_imu={n_imu}, n_out={n_out}"
        )
    n_raw = (len(raw_bytes) - HEADER_BYTES) // rec_bytes
    if n_raw == 0:
        raise ValueError(f"Empty {magic.decode('ascii')} recording: {bin_path}")
    arr = np.frombuffer(raw_bytes[HEADER_BYTES: HEADER_BYTES + n_raw * rec_bytes], dtype=dtype)

    t_record_s = (arr["nano_time"] - arr["nano_time"][0]).astype(np.float64) * 1e-9
    dt = np.diff(t_record_s)
    pos_dt = dt[dt > 0.0]
    native_hz = float(1.0 / np.median(pos_dt)) if pos_dt.size > 0 else 0.0

    flags = arr["flags"]
    update_mask = (flags & 0xFFF).astype(np.uint16)
    spine_ik_active = ((flags >> 24) & 1).astype(bool)
    pause_tracking = ((flags >> 25) & 1).astype(bool)

    meta_path = bin_path.with_suffix(".meta.json")
    rec_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    imu_meta_by_slot: dict[int, dict[str, Any]] = {}
    if isinstance(rec_meta, dict):
        for entry in rec_meta.get("imuTrackers", []) or []:
            if isinstance(entry, dict) and "slot" in entry:
                imu_meta_by_slot[int(entry["slot"])] = entry

    streams: dict[str, dict[str, Any]] = {}
    for s in OPTICAL_SENSORS:
        idx = SENSOR_TO_OPT_IDX[s]
        bit = SENSOR_TO_FLAG_BIT[s]
        age_ms = arr["native"]["age_ms"][:, idx].astype(np.float64)
        opt_entry: dict[str, Any] = {
            "is_optical": True,
            "connected": ((flags >> (12 + idx)) & 1).astype(bool),
            "updated": ((update_mask >> bit) & 1).astype(bool),
            "age_ms": age_ms,
            "t_sample_s": _compute_sample_time_s(t_record_s, age_ms),
            "pos_xyz_m": arr["native"]["pos"][:, idx, :].astype(np.float64),  # raw, NO height offset
            "quat_xyzw": arr["native"]["rot"][:, idx, :].astype(np.float64),
        }
        if is_v2:
            opt_entry["lin_vel_mps"] = arr["native"]["lin_vel"][:, idx, :].astype(np.float64)
            opt_entry["ang_vel_rps"] = arr["native"]["ang_vel"][:, idx, :].astype(np.float64)
            opt_entry["openvr_active"] = ((flags >> (26 + idx)) & 1).astype(bool)
        streams[s] = opt_entry

    for s in IMU_SENSORS:
        idx = SENSOR_TO_IMU_IDX[s]
        bit = SENSOR_TO_FLAG_BIT[s]
        m_slot = imu_meta_by_slot.get(idx, {})
        age_ms = arr["imu"]["age_ms"][:, idx].astype(np.float64)
        t_sample_s = _compute_sample_time_s(t_record_s, age_ms)
        imu_entry: dict[str, Any] = {
            "is_optical": False,
            "is_imu": bool(m_slot.get("isImu", True)),
            "has_acceleration": bool(m_slot.get("hasAcceleration", True)),
            "connected": ((flags >> (15 + idx)) & 1).astype(bool),
            "updated": ((update_mask >> bit) & 1).astype(bool),
            "age_ms": age_ms,
            "t_sample_s": t_sample_s,
            "t_sample_acc_s": t_sample_s,
            "quat_xyzw": arr["imu"]["raw_rot"][:, idx, :].astype(np.float64),
            "lin_acc": arr["imu"]["lin_acc"][:, idx, :].astype(np.float64),
        }
        if is_v2:
            accel_age_ms = arr["imu"]["accel_age_ms"][:, idx].astype(np.float64)
            imu_entry["accel_age_ms"] = accel_age_ms
            imu_entry["t_sample_acc_s"] = _compute_sample_time_s(t_record_s, accel_age_ms)
        streams[s] = imu_entry

    return {
        "recording_id": bin_path.stem,
        "path": str(bin_path),
        "format": "SLIMEHR2" if is_v2 else "SLIMEHR1",
        "format_version": int(ver),
        "record_bytes": int(rec_bytes),
        "n_raw": int(n_raw),
        "duration_s": float(t_record_s[-1] - t_record_s[0]),
        "native_hz_median": native_hz,
        "t_record_s": t_record_s,
        "spine_ik_active": spine_ik_active,
        "pause_tracking": pause_tracking,
        "reset_counter": arr["reset_counter"].astype(np.int32),
        "rec_meta": rec_meta,
        "streams": streams,
    }


def list_curated_recordings() -> list[dict[str, str]]:
    """Curated Dec 18-24 captures plus named diagnostic edge captures."""
    here = Path(__file__).resolve().parent
    base = next(
        (p for p in (here, *here.parents) if (p / "sessions_highrate").is_dir()),
        here.parent,
    )
    candidates = [
        {
            "id": "autocalib_setup_2026-12-24_005400",
            "label": "NEW SLIMEHR2: Dec 24 Custom-DLL Setup 005400 (9T + 3 opt)",
            "path": str(base / "sessions_highrate" / "autocalib_setup_2026-12-24_005400.slimebin"),
            "category": "slimehr2_test",
        },
        {
            "id": "2026-12-20_011126",
            "label": "Dec 20 Auto-Mount 011126 (cleanest default)",
            "path": str(base / "sessions_highrate" / "autocalib_mounting_2026-12-20_011126.slimebin"),
            "category": "auto_mount",
        },
        {
            "id": "2026-12-20_043928",
            "label": "Dec 20 Auto-Mount 043928 (42 stale HIP fr)",
            "path": str(base / "sessions_highrate" / "autocalib_mounting_2026-12-20_043928.slimebin"),
            "category": "auto_mount",
        },
        {
            "id": "2026-12-20_043807",
            "label": "Dec 20 Auto-Mount 043807 (short)",
            "path": str(base / "sessions_highrate" / "autocalib_mounting_2026-12-20_043807.slimebin"),
            "category": "auto_mount",
        },
        {
            "id": "2026-12-19_232440",
            "label": "Dec 19 Setup/Proportions 232440 (HID)",
            "path": str(base / "sessions_highrate" / "autocalib_setup_2026-12-19_232440.slimebin"),
            "category": "setup_proportions",
        },
        {
            "id": "2026-12-19_074143",
            "label": "Dec 19 Auto-Mount 074143 (end-dance)",
            "path": str(base / "sessions_highrate" / "autocalib_mounting_2026-12-19_074143.slimebin"),
            "category": "auto_mount",
        },
        {
            "id": "2026-12-19_064538",
            "label": "Dec 19 Auto-Mount 064538 (pre-dance)",
            "path": str(base / "sessions_highrate" / "autocalib_mounting_2026-12-19_064538.slimebin"),
            "category": "auto_mount",
        },
        {
            "id": "2026-12-19_045455",
            "label": "Dec 19 Setup/Proportions 045455",
            "path": str(base / "sessions_highrate" / "autocalib_setup_2026-12-19_045455.slimebin"),
            "category": "setup_proportions",
        },
        {
            "id": "2026-12-18_075400",
            "label": "Dec 18 Auto-Mount 075400",
            "path": str(base / "sessions_highrate" / "autocalib_mounting_2026-12-18_075400.slimebin"),
            "category": "auto_mount",
        },
        {
            "id": "2026-12-18_073402",
            "label": "Dec 18 Setup/Proportions 073402",
            "path": str(base / "sessions_highrate" / "autocalib_setup_2026-12-18_073402.slimebin"),
            "category": "setup_proportions",
        },
        {
            "id": "2026-12-13_051622",
            "label": "Edge: 051622 R_SH 9.13g impact (fr 3749)",
            "path": str(base / "sessions_highrate" / "autocalib_mounting_2026-12-13_051622.slimebin"),
            "category": "edge_impact",
        },
        {
            "id": "2026-12-20_072519",
            "label": "Edge: 072519 optical jump (fr 3503)",
            "path": str(base / "SHARK_IMU_Microscope" / "ChatGPT-version" / "results" / "data" / "source-captures" / "autocalib_mounting_2026-12-20_072519.slimebin"),
            "category": "edge_optical_jump",
        },
        {
            "id": "user1_2026-12-12_134508",
            "label": "Edge: user1 134508 6T HIP Rz180 flip",
            "path": str(base / "sessions_users" / "user1" / "user1_2026-12-12_134508.slimebin"),
            "category": "edge_polarity_flip",
        },
    ]
    return [c for c in candidates if Path(c["path"]).exists()]
