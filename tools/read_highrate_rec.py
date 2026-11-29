"""Fast NumPy loader & diagnostics for SlimeVR HighRateRecorder `.slimebin` v1 files.

Loads a ~200 Hz binary recording (`SLIMEHR1`, 32-byte header + 776 bytes/record)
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

MAGIC = b"SLIMEHR1"
HEADER_BYTES = 32
RECORD_BYTES = 776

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

assert REC_DTYPE.itemsize == RECORD_BYTES, f"REC_DTYPE mismatch: {REC_DTYPE.itemsize} != {RECORD_BYTES}"


def load_slimebin(path: str | Path) -> dict[str, Any]:
    """Load a `.slimebin` file (plus companion `.meta.json` and `_resets.jsonl` if present)."""
    bin_path = Path(path)
    t0 = time.perf_counter()
    raw = bin_path.read_bytes()
    if len(raw) < HEADER_BYTES:
        raise ValueError(f"File too short ({len(raw)} bytes): {bin_path}")

    magic, ver, rec_bytes, n_nat, n_imu, n_out, _ = struct.unpack_from("<8s6i", raw, 0)
    if magic != MAGIC:
        raise ValueError(f"Invalid magic {magic!r} (expected {MAGIC!r})")
    if ver != 1 or rec_bytes != RECORD_BYTES or n_nat != 3 or n_imu != 9 or n_out != 7:
        raise ValueError(
            f"Unsupported header: ver={ver}, rec_bytes={rec_bytes}, nat={n_nat}, imu={n_imu}, out={n_out}"
        )

    payload = raw[HEADER_BYTES:]
    n_rec = len(payload) // RECORD_BYTES
    usable = payload[: n_rec * RECORD_BYTES]
    arr = np.frombuffer(usable, dtype=REC_DTYPE)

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

    return {
        "path": str(bin_path),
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
        "reset_counter": arr["reset_counter"],
        "native_pos": arr["native"]["pos"],       # (N, 3, 3)
        "native_rot": arr["native"]["rot"],       # (N, 3, 4) xyzw
        "native_age_ms": arr["native"]["age_ms"], # (N, 3)
        "imu_raw_rot": arr["imu"]["raw_rot"],     # (N, 9, 4) xyzw
        "imu_adj_rot": arr["imu"]["adj_rot"],     # (N, 9, 4) xyzw
        "imu_lin_acc": arr["imu"]["lin_acc"],     # (N, 9, 3)
        "imu_age_ms": arr["imu"]["age_ms"],       # (N, 9)
        "pre_pos": arr["pre_pos"],                # (N, 7, 3)
        "post_pos": arr["post_pos"],              # (N, 7, 3)
        "pip_deltas": arr["pip_deltas"],          # (N, 4, 3)
        "seq_num": arr["seq_num"],
        "dropped_frames": arr["dropped_frames"],
    }


def summarize_slimebin(data: dict[str, Any]) -> str:
    """Format a compact diagnostic summary for a loaded `.slimebin` recording."""
    n = data["n_frames"]
    t_s = data["t_s"]
    dur = float(t_s[-1] - t_s[0]) if n >= 2 else 0.0
    eff_hz = (n - 1) / dur if dur > 1e-6 else 0.0
    dts_ms = np.diff(t_s) * 1000.0 if n >= 2 else np.zeros(1)
    dropped = int(data["dropped_frames"][-1]) if n > 0 else 0

    lines = [
        f"=== SlimeVR HighRate Recording: {Path(data['path']).name} ===",
        f"Loaded {n:,d} frames in {data['load_ms']:.1f} ms | dur={dur:.2f} s | eff_hz={eff_hz:.1f} Hz | dropped={dropped}",
        f"Frame dt (ms): p50={np.percentile(dts_ms, 50):.2f} p95={np.percentile(dts_ms, 95):.2f} max={np.max(dts_ms):.2f}",
        f"RigidPIP active: {100.0 * float(np.mean(data['rigid_pip_active'])):.1f}% | resets={len(data['resets'])}",
    ]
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
    for slot, name in enumerate(all_names):
        hits = int(np.sum((um >> slot) & 1))
        hz = hits / dur if dur > 1e-6 else 0.0
        ages = data["native_age_ms"][:, slot] if slot < 3 else data["imu_age_ms"][:, slot - 3]
        valid = ages[ages >= 0.0]
        if valid.size > 0:
            age_str = f"age p50={np.percentile(valid, 50):5.2f}ms p95={np.percentile(valid, 95):5.2f}ms max={np.max(valid):6.2f}ms"
        else:
            age_str = "no packets"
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
