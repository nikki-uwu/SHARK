"""Fast NumPy loader & diagnostics for SlimeVR HighRateRecorder `.slimebin` v1/v2 files.

Loads a ~200 Hz binary recording:
  - `SLIMEHR1` (v1): 32-byte header + 776 bytes/record
  - `SLIMEHR2` (v2): 32-byte header + 884 bytes/record (adds native lin_vel/ang_vel,
    IMU accel_age_ms, and flags bits 26..28 for opticalOpenVrActive)
into structured NumPy arrays in < 0.05 s and prints effective Hz, per-tracker
packet arrival rates, per-tracker packet age/latency statistics, and reset events.

Usage:
    python tools/read_highrate_rec.py <path/to/rec_YYYY-MM-DD_HHMMSS.slimebin>
"""
from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Legacy SLIMEHR1 exports kept unchanged for backward compatibility.
MAGIC = b"SLIMEHR1"
HEADER_BYTES = 32
RECORD_BYTES = 776

MAGIC_V1 = b"SLIMEHR1"
MAGIC_V2 = b"SLIMEHR2"
RECORD_BYTES_V1 = 776
RECORD_BYTES_V2 = 884
N_NATIVE = 3
N_IMU = 9
N_OUT_JOINTS = 7

NATIVE_NAMES = ["HEAD", "LEFT_HAND", "RIGHT_HAND"]
IMU_NAMES = [
    "HIP",
    "WAIST",
    "CHEST",
    "LEFT_UPPER_LEG",
    "RIGHT_UPPER_LEG",
    "LEFT_LOWER_LEG",
    "RIGHT_LOWER_LEG",
    "LEFT_UPPER_ARM",
    "RIGHT_UPPER_ARM",
]
OUT_JOINT_NAMES = [
    "CHEST",
    "WAIST",
    "HIP",
    "LEFT_KNEE",
    "RIGHT_KNEE",
    "LEFT_FOOT",
    "RIGHT_FOOT",
]

NATIVE_DTYPE = np.dtype([
    ("pos", "<f4", (3,)),
    ("rot", "<f4", (4,)),  # xyzw
    ("age_ms", "<f4"),
])

IMU_DTYPE = np.dtype([
    ("raw_rot", "<f4", (4,)),  # xyzw
    ("adj_rot", "<f4", (4,)),  # xyzw
    ("lin_acc", "<f4", (3,)),  # world m/s^2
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

NATIVE_DTYPE_V1 = NATIVE_DTYPE
IMU_DTYPE_V1 = IMU_DTYPE
REC_DTYPE_V1 = REC_DTYPE

NATIVE_DTYPE_V2 = np.dtype([
    ("pos", "<f4", (3,)),
    ("rot", "<f4", (4,)),     # xyzw
    ("lin_vel", "<f4", (3,)), # m/s
    ("ang_vel", "<f4", (3,)), # rad/s
    ("age_ms", "<f4"),
])

IMU_DTYPE_V2 = np.dtype([
    ("raw_rot", "<f4", (4,)), # xyzw
    ("adj_rot", "<f4", (4,)), # xyzw
    ("lin_acc", "<f4", (3,)), # world m/s^2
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

assert REC_DTYPE_V1.itemsize == RECORD_BYTES_V1, (
    f"REC_DTYPE_V1 mismatch: {REC_DTYPE_V1.itemsize} != {RECORD_BYTES_V1}"
)
assert REC_DTYPE_V2.itemsize == RECORD_BYTES_V2, (
    f"REC_DTYPE_V2 mismatch: {REC_DTYPE_V2.itemsize} != {RECORD_BYTES_V2}"
)

_FORMAT_SPECS: dict[bytes, tuple[int, int, np.dtype[Any]]] = {
    MAGIC_V1: (1, RECORD_BYTES_V1, REC_DTYPE_V1),
    MAGIC_V2: (2, RECORD_BYTES_V2, REC_DTYPE_V2),
}


def parse_slimebin_header(header: bytes) -> dict[str, Any]:
    """Validate a 32-byte SLIMEHR1 or SLIMEHR2 header and return format metadata."""
    if len(header) < HEADER_BYTES:
        raise ValueError(f"Header too short ({len(header)} bytes, expected {HEADER_BYTES})")

    magic, ver, rec_bytes, n_nat, n_imu, n_out, reserved = struct.unpack_from("<8s6i", header, 0)
    spec = _FORMAT_SPECS.get(magic)
    if spec is None:
        raise ValueError(f"Invalid magic {magic!r} (expected {MAGIC_V1!r} or {MAGIC_V2!r})")

    exp_ver, exp_rec_bytes, dtype = spec
    if (
        ver != exp_ver
        or rec_bytes != exp_rec_bytes
        or n_nat != N_NATIVE
        or n_imu != N_IMU
        or n_out != N_OUT_JOINTS
    ):
        raise ValueError(
            f"Unsupported header for {magic!r}: "
            f"ver={ver}, rec_bytes={rec_bytes}, nat={n_nat}, imu={n_imu}, out={n_out}"
        )

    return {
        "magic": magic,
        "format": magic.decode("ascii"),
        "version": int(ver),
        "header_bytes": HEADER_BYTES,
        "record_bytes": int(rec_bytes),
        "n_native": int(n_nat),
        "n_imu": int(n_imu),
        "n_out": int(n_out),
        "reserved": int(reserved),
        "dtype": dtype,
    }


def inspect_slimebin_header(path: str | Path) -> dict[str, Any]:
    """Read and validate a `.slimebin` header without loading frame payloads."""
    bin_path = Path(path)
    st = bin_path.stat()
    if st.st_size < HEADER_BYTES:
        raise ValueError(f"File too short ({st.st_size} bytes): {bin_path}")
    with bin_path.open("rb") as f:
        hdr = f.read(HEADER_BYTES)
    info = parse_slimebin_header(hdr)
    payload_bytes = int(st.st_size) - HEADER_BYTES
    rec_bytes = int(info["record_bytes"])
    info["header"] = hdr
    info["file_size"] = int(st.st_size)
    info["n_frames"] = payload_bytes // rec_bytes
    info["trailing_bytes"] = payload_bytes % rec_bytes
    return info


def memmap_slimebin(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Open a `.slimebin` file read-only as a structured array memmap (empty ndarray if 0 frames)."""
    bin_path = Path(path)
    info = inspect_slimebin_header(bin_path)
    n_frames = int(info["n_frames"])
    dtype = info["dtype"]
    if n_frames <= 0:
        return np.empty(0, dtype=dtype), info
    mm = np.memmap(bin_path, dtype=dtype, mode="r", offset=HEADER_BYTES, shape=(n_frames,))
    return mm, info


def load_slimebin(path: str | Path) -> dict[str, Any]:
    """Load a `.slimebin` file (v1 or v2) plus companion `.meta.json` and `_resets.jsonl`."""
    bin_path = Path(path)
    t0 = time.perf_counter()
    raw = bin_path.read_bytes()
    if len(raw) < HEADER_BYTES:
        raise ValueError(f"File too short ({len(raw)} bytes): {bin_path}")

    info = parse_slimebin_header(raw[:HEADER_BYTES])
    ver = int(info["version"])
    rec_bytes = int(info["record_bytes"])
    rec_dtype = info["dtype"]

    payload = raw[HEADER_BYTES:]
    n_rec = len(payload) // rec_bytes
    usable = payload[: n_rec * rec_bytes]
    arr = np.frombuffer(usable, dtype=rec_dtype)

    t_s = (arr["nano_time"] - arr["nano_time"][0]).astype(np.float64) * 1e-9 if n_rec > 0 else np.zeros(0)

    meta_path = bin_path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None

    resets_path = bin_path.with_name(bin_path.stem + "_resets.jsonl")
    resets: list[dict[str, Any]] = []
    if resets_path.exists():
        for ln in resets_path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln:
                resets.append(json.loads(ln))

    load_ms = (time.perf_counter() - t0) * 1000.0
    flags = arr["flags"]
    is_v2 = ver >= 2

    out: dict[str, Any] = {
        "path": str(bin_path),
        "format": info["format"],
        "version": ver,
        "record_bytes": rec_bytes,
        "load_ms": load_ms,
        "n_frames": int(n_rec),
        "meta": meta,
        "resets": resets,
        "nano_time": arr["nano_time"],
        "wall_ms": arr["wall_ms"],
        "t_s": t_s,
        "flags": flags,
        "update_mask": (flags & 0xFFF).astype(np.uint16),
        "native_connected": ((flags[:, None] >> np.arange(12, 15, dtype=np.uint32)) & 1).astype(bool),
        "imu_connected": ((flags[:, None] >> np.arange(15, 24, dtype=np.uint32)) & 1).astype(bool),
        "rigid_pip_active": ((flags >> 24) & 1).astype(bool),
        "pause_tracking": ((flags >> 25) & 1).astype(bool),
        "optical_openvr_active": ((flags[:, None] >> np.arange(26, 29, dtype=np.uint32)) & 1).astype(bool),
        "reset_counter": arr["reset_counter"],
        "native_pos": arr["native"]["pos"],       # (N, 3, 3)
        "native_rot": arr["native"]["rot"],       # (N, 3, 4) xyzw
        "native_lin_vel": arr["native"]["lin_vel"] if is_v2 else None, # (N, 3, 3) or None
        "native_ang_vel": arr["native"]["ang_vel"] if is_v2 else None, # (N, 3, 3) or None
        "native_age_ms": arr["native"]["age_ms"], # (N, 3)
        "imu_raw_rot": arr["imu"]["raw_rot"],     # (N, 9, 4) xyzw
        "imu_adj_rot": arr["imu"]["adj_rot"],     # (N, 9, 4) xyzw
        "imu_lin_acc": arr["imu"]["lin_acc"],     # (N, 9, 3)
        "imu_age_ms": arr["imu"]["age_ms"],       # (N, 9)
        "imu_accel_age_ms": arr["imu"]["accel_age_ms"] if is_v2 else None, # (N, 9) or None
        "pre_pos": arr["pre_pos"],                # (N, 7, 3)
        "post_pos": arr["post_pos"],              # (N, 7, 3)
        "pip_deltas": arr["pip_deltas"],          # (N, 4, 3)
        "seq_num": arr["seq_num"],
        "dropped_frames": arr["dropped_frames"],
    }
    return out


def summarize_slimebin(data: dict[str, Any]) -> str:
    """Format a compact diagnostic summary for a loaded `.slimebin` recording."""
    n = data["n_frames"]
    t_s = data["t_s"]
    dur = float(t_s[-1] - t_s[0]) if n >= 2 else 0.0
    eff_hz = (n - 1) / dur if dur > 1e-6 else 0.0
    dts_ms = np.diff(t_s) * 1000.0 if n >= 2 else np.zeros(1)
    dropped = int(data["dropped_frames"][-1]) if n > 0 else 0
    fmt = data.get("format", "SLIMEHR1")
    ver = int(data.get("version", 1))
    rec_b = int(data.get("record_bytes", RECORD_BYTES_V1))

    lines = [
        f"=== SlimeVR HighRate Recording: {Path(data['path']).name} [{fmt} v{ver}, {rec_b} B/rec] ===",
        f"Loaded {n:,d} frames in {data['load_ms']:.1f} ms | dur={dur:.2f} s | eff_hz={eff_hz:.1f} Hz | dropped={dropped}",
        f"Frame dt (ms): p50={np.percentile(dts_ms, 50):.2f} p95={np.percentile(dts_ms, 95):.2f} max={np.max(dts_ms):.2f}",
        f"RigidPIP active: {100.0 * float(np.mean(data['rigid_pip_active'])):.1f}% | resets={len(data['resets'])}",
    ]
    if ver >= 2 and data.get("optical_openvr_active") is not None and n > 0:
        opt = data["optical_openvr_active"]
        lines.append(
            "OpenVR optical active: "
            + " ".join(f"{NATIVE_NAMES[i]}={100.0 * float(np.mean(opt[:, i])):.1f}%" for i in range(N_NATIVE))
        )
    if data["meta"] is not None:
        m = data["meta"]
        cfg = m.get("config", {})
        lines.append(
            f"Server={m.get('serverVersion')} | filter={cfg.get('filterType')}({cfg.get('filterAmount')}) "
            f"| floorClip={cfg.get('toggles', {}).get('floorClip')} skating={cfg.get('toggles', {}).get('skatingCorrection')}"
        )

    lines.append("Per-device arrival rate & packet age:")
    um = data["update_mask"]
    all_names = NATIVE_NAMES + IMU_NAMES
    imu_acc_age = data.get("imu_accel_age_ms")
    for slot, name in enumerate(all_names):
        hits = int(np.sum((um >> slot) & 1))
        hz = hits / dur if dur > 1e-6 else 0.0
        ages = data["native_age_ms"][:, slot] if slot < 3 else data["imu_age_ms"][:, slot - 3]
        valid = ages[ages >= 0.0]
        if valid.size > 0:
            age_str = f"age p50={np.percentile(valid, 50):5.2f}ms p95={np.percentile(valid, 95):5.2f}ms max={np.max(valid):6.2f}ms"
        else:
            age_str = "no packets"
        if slot >= 3 and imu_acc_age is not None:
            a_col = imu_acc_age[:, slot - 3]
            a_val = a_col[a_col >= 0.0]
            if a_val.size > 0:
                age_str += f" | acc_age p50={np.percentile(a_val, 50):5.2f}ms max={np.max(a_val):6.2f}ms"
        lines.append(f"  [{slot:2d}] {name:16s}: {hits:6d} updates ({hz:6.1f} Hz) | {age_str}")

    return "\n".join(lines)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python tools/read_highrate_rec.py <file.slimebin>")
        sys.exit(2)
    data = load_slimebin(sys.argv[1])
    print(summarize_slimebin(data))


if __name__ == "__main__":
    main()
