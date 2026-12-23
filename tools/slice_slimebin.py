"""Stream-slicing CLI & library for SlimeVR HighRateRecorder `.slimebin` captures.

Splits long `SLIMEHR1` `.slimebin` captures (plus companion `.meta.json` and
`_resets.jsonl`, and optional unbroken offline `.ref.npz` reference caches)
into fixed-duration chunks using Nikki's `10 min` / `<= 15 min` tail rule:
  - While remaining duration > `max_tail_min` (default `15.0` min = `900 s`),
    cut a `chunk_min` (default `10.0` min = `600 s`) slice.
  - The final remaining piece (`<= max_tail_min`) becomes the last slice.
  - Pieces are named 1-based starting at `-01` (never `-00`), defaulting to
    `<stem>_-01.slimebin`, `<stem>_-02.slimebin`, ...

Optional unbroken `.ref.npz` injection (`--ref-npz` + `--ref-out-dir`):
  - Injects the exact Reference state at each slice cut point `f_start`
    (mounting quats/yaw offsets, strap lever arms `savedStrapOffsets`,
    `savedMountingOffsetsDeg`, heading/yaw state, spine EMA state, and a
    drop-in `RefSeededReplayRunner` `reference_seed` block) into each slice's
    `.meta.json`.
  - When `--ref-out-dir` is given, stream-slices the unbroken `.ref.npz` via
    zero-copy `ZIP_STORED` memmap into cache-compatible `<slice_stem>.ref.npz`
    files that produce an instant cache hit in `offline_pose_reconstructor.py`,
    `run_ref_spike_gate.py`, and `shark_replay_viewer.py` without rebuilding.

Pure ASCII. Python stdlib + numpy only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib import format as npfmt

from read_highrate_rec import (
    HEADER_BYTES,
    RECORD_BYTES_V1,
    RECORD_BYTES_V2,
    parse_slimebin_header,
)
from ref_cache_lookup import compute_input_content_sig

MAGIC = b"SLIMEHR1"
FORMAT_VERSION = 1
RECORD_BYTES = RECORD_BYTES_V1
N_NATIVE = 3
N_IMU = 9
N_OUT_JOINTS = 7

DEFAULT_CHUNK_MIN = 10.0
DEFAULT_MAX_TAIL_MIN = 15.0
DEFAULT_SEP = "_-"

IMU_SHORT_NAMES: tuple[str, ...] = (
    "HIP",
    "WAIST",
    "CHEST",
    "L_TH",
    "R_TH",
    "L_SH",
    "R_SH",
    "L_UA",
    "R_UA",
)

EDGE_NAMES_9: tuple[str, ...] = (
    "HIP->WAIST",
    "WAIST->CHEST",
    "HIP->L_TH",
    "HIP->R_TH",
    "L_TH->L_SH",
    "R_TH->R_SH",
    "CH->L_UA",
    "CH->R_UA",
    "HIP->CHEST",
)

EDGE_PAIRS_9: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (0, 3),
    (0, 4),
    (3, 5),
    (4, 6),
    (2, 7),
    (2, 8),
    (0, 2),
)

# Arrays in `.ref.npz` that are global metadata vectors rather than per-frame (N, ...).
NON_PER_FRAME_REF_KEYS = frozenset({
    "slot_present",
    "bone_expected_lens",
})

# Minimal structured dtypes matching leading 24 B and trailing 8 B of SLIMEHR1 (776 B) / SLIMEHR2 (884 B).
def _make_scan_dtype(rec_bytes: int) -> np.dtype[Any]:
    return np.dtype([
        ("nano_time", "<i8"),
        ("wall_ms", "<i8"),
        ("flags", "<u4"),
        ("reset_counter", "<i4"),
        ("_body", f"V{rec_bytes - 32}"),
        ("seq_num", "<i4"),
        ("dropped_frames", "<i4"),
    ])


_SCAN_RECORD_DTYPE = _make_scan_dtype(RECORD_BYTES_V1)
_SCAN_RECORD_DTYPE_BY_SIZE: dict[int, np.dtype[Any]] = {
    RECORD_BYTES_V1: _SCAN_RECORD_DTYPE,
    RECORD_BYTES_V2: _make_scan_dtype(RECORD_BYTES_V2),
}
assert _SCAN_RECORD_DTYPE_BY_SIZE[RECORD_BYTES_V1].itemsize == RECORD_BYTES_V1
assert _SCAN_RECORD_DTYPE_BY_SIZE[RECORD_BYTES_V2].itemsize == RECORD_BYTES_V2


# ---------------------------------------------------------------------------
# Pure Partitioning & Naming Helpers
# ---------------------------------------------------------------------------

def compute_slice_intervals(
    total_s: float,
    chunk_s: float = 600.0,
    max_tail_s: float = 900.0,
    eps_s: float = 1e-6,
) -> list[tuple[float, float]]:
    """Partition `total_s` seconds under the chunk/max-tail rule.

    While remaining duration > `max_tail_s`, emit a `chunk_s` interval.
    The final remaining duration (`<= max_tail_s`) is emitted as the last interval.

    Examples (chunk=10 min, max_tail=15 min):
      - 15 min -> [15]
      - 25 min -> [10, 15]
      - 26 min -> [10, 10, 6]
      - 35 min -> [10, 10, 15]
      - 36 min -> [10, 10, 10, 6]
      - 120 min -> [10] * 12
    """
    if not math.isfinite(total_s) or total_s < 0.0:
        raise ValueError(f"total_s must be finite and >= 0, got {total_s}")
    if not math.isfinite(chunk_s) or chunk_s <= 0.0:
        raise ValueError(f"chunk_s must be finite and > 0, got {chunk_s}")
    if not math.isfinite(max_tail_s) or max_tail_s < chunk_s - 1e-9:
        raise ValueError(f"max_tail_s ({max_tail_s}) must be >= chunk_s ({chunk_s})")

    if total_s <= max_tail_s + eps_s:
        return [(0.0, float(total_s))]

    intervals: list[tuple[float, float]] = []
    step = 0
    cursor = 0.0
    while (total_s - cursor) > (max_tail_s + eps_s):
        step += 1
        nxt = step * chunk_s
        intervals.append((cursor, nxt))
        cursor = nxt
    intervals.append((cursor, float(total_s)))
    return intervals


def plan_frame_slices(
    nano_time: np.ndarray,
    chunk_s: float = 600.0,
    max_tail_s: float = 900.0,
) -> list[tuple[int, int]]:
    """Map time-based slice intervals onto contiguous `[f_start, f_end)` frame ranges."""
    nt = np.asarray(nano_time, dtype=np.int64)
    n = int(nt.shape[0])
    if n <= 0:
        raise ValueError("Cannot slice empty recording (0 frames)")
    if n == 1:
        return [(0, 1)]

    t_s = (nt - nt[0]).astype(np.float64) * 1e-9
    total_s = float(max(0.0, t_s[-1]))
    intervals = compute_slice_intervals(total_s, chunk_s=chunk_s, max_tail_s=max_tail_s)
    k = len(intervals)
    if k <= 1:
        return [(0, n)]
    if n <= k:
        # Degenerate tiny frame count with wide timestamps: emit at most 1 frame per slice.
        return [(i, i + 1) for i in range(n)]

    ranges: list[tuple[int, int]] = []
    prev = 0
    for idx in range(k - 1):
        t_cut = intervals[idx][1]
        f_cut = int(np.searchsorted(t_s, t_cut, side="left"))
        lo = prev + 1
        hi = n - (k - 1 - idx)
        f_cut = max(lo, min(hi, f_cut))
        ranges.append((prev, f_cut))
        prev = f_cut
    ranges.append((prev, n))
    return ranges


def format_slice_stem(
    base_stem: str,
    slice_idx_1based: int,
    slice_count: int,
    sep: str = DEFAULT_SEP,
) -> str:
    """Format 1-based slice stem (`-01`, `-02`, ..., never `-00`)."""
    if slice_idx_1based < 1:
        raise ValueError(f"slice_idx_1based must be >= 1, got {slice_idx_1based}")
    if slice_count < 1:
        raise ValueError(f"slice_count must be >= 1, got {slice_count}")
    if any(ch in sep for ch in ("/", "\\", "\x00")) or ".." in sep:
        raise ValueError(f"Unsafe separator {sep!r}")
    width = max(2, len(str(slice_count)))
    return f"{base_stem}{sep}{slice_idx_1based:0{width}d}"


# ---------------------------------------------------------------------------
# SO(3) / Quaternion Math Helpers (Matches shark_replay_viewer.py Exactly)
# ---------------------------------------------------------------------------

def _rot_y_3x3(rad: float) -> np.ndarray:
    c = math.cos(rad)
    s = math.sin(rad)
    return np.array(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        dtype=np.float64,
    )


def _quat_xyzw_to_rotmat_3x3(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if not math.isfinite(n) or n <= 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = q[0] / n, q[1] / n, q[2] / n, q[3] / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy)],
        [2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)],
    ], dtype=np.float64)


def _rotmat_to_quat_xyzw_list(R: np.ndarray) -> list[float]:
    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3) or not np.all(np.isfinite(R)):
        return [0.0, 0.0, 0.0, 1.0]
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-15, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-15, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1e-15, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(n) or n <= 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    inv = 1.0 / n
    if w < 0.0:
        inv = -inv
    return [float(x * inv), float(y * inv), float(z * inv), float(w * inv)]


def _project_so3_3x3(M: np.ndarray) -> np.ndarray:
    M = np.asarray(M, dtype=np.float64)
    if M.shape != (3, 3) or not np.all(np.isfinite(M)):
        return np.eye(3, dtype=np.float64)
    u, _, vt = np.linalg.svd(M)
    R = u @ vt
    if np.linalg.det(R) < 0.0:
        u[:, -1] *= -1.0
        R = u @ vt
    return R


def _finite_float_list(arr: np.ndarray, default: float = 0.0) -> list[float]:
    out: list[float] = []
    for x in np.asarray(arr, dtype=np.float64).ravel():
        fx = float(x)
        out.append(fx if math.isfinite(fx) else float(default))
    return out


# ---------------------------------------------------------------------------
# Streaming SLIMEHR1 / SLIMEHR2 Reader & Writer
# ---------------------------------------------------------------------------

def _validate_slimebin_header(header: bytes, path: Path) -> dict[str, Any]:
    if len(header) != HEADER_BYTES:
        raise ValueError(f"Short slimebin header ({len(header)} B): {path}")
    try:
        return parse_slimebin_header(header)
    except ValueError as exc:
        raise ValueError(f"{exc}: {path}") from exc


def scan_slimebin_index(bin_path: Path, chunk_frames: int = 65536) -> dict[str, Any]:
    """Stream-scan `.slimebin` header, `nano_time`, and `reset_counter` in low RAM."""
    st = bin_path.stat()
    if st.st_size < HEADER_BYTES:
        raise ValueError(f"Recording too short ({st.st_size} B): {bin_path}")

    with bin_path.open("rb") as f:
        header = f.read(HEADER_BYTES)
        hdr_info = _validate_slimebin_header(header, bin_path)
        rec_bytes = int(hdr_info["record_bytes"])
        if st.st_size < HEADER_BYTES + rec_bytes:
            raise ValueError(f"Recording too short ({st.st_size} B): {bin_path}")

        scan_dtype = _SCAN_RECORD_DTYPE_BY_SIZE[rec_bytes]
        n_frames = (st.st_size - HEADER_BYTES) // rec_bytes
        trailing_bytes = (st.st_size - HEADER_BYTES) % rec_bytes

        nano_time = np.empty(n_frames, dtype=np.int64)
        flags = np.empty(n_frames, dtype=np.uint32)
        reset_counter = np.empty(n_frames, dtype=np.int32)

        pos = 0
        while pos < n_frames:
            cnt = min(chunk_frames, n_frames - pos)
            raw = f.read(cnt * rec_bytes)
            if len(raw) != cnt * rec_bytes:
                raise IOError(f"Unexpected EOF reading {bin_path} at frame {pos}")
            arr = np.frombuffer(raw, dtype=scan_dtype)
            nano_time[pos : pos + cnt] = arr["nano_time"]
            flags[pos : pos + cnt] = arr["flags"]
            reset_counter[pos : pos + cnt] = arr["reset_counter"]
            pos += cnt

    return {
        "header": header,
        "format": hdr_info["format"],
        "version": int(hdr_info["version"]),
        "record_bytes": rec_bytes,
        "n_frames": int(n_frames),
        "trailing_bytes": int(trailing_bytes),
        "file_size": int(st.st_size),
        "nano_time": nano_time,
        "flags": flags,
        "reset_counter": reset_counter,
    }


def stream_write_slimebin_slice(
    src_path: Path,
    dst_path: Path,
    header: bytes,
    f_start: int,
    f_end: int,
    chunk_frames: int = 8192,
) -> dict[str, Any]:
    """Stream-copy `[f_start, f_end)` frames byte-for-byte into `dst_path` atomically."""
    n_slice = f_end - f_start
    if n_slice <= 0:
        raise ValueError(f"Empty slice [{f_start}, {f_end})")
    if src_path.resolve() == dst_path.resolve():
        raise ValueError(f"Refusing to overwrite input file: {src_path}")

    hdr_info = _validate_slimebin_header(header, src_path)
    rec_bytes = int(hdr_info["record_bytes"])

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(f".tmp_{os.getpid()}.slimebin")
    hasher = hashlib.sha256()

    first_nano = 0
    first_wall = 0
    first_dropped = 0
    last_nano = 0
    last_dropped = 0
    written = 0

    try:
        with src_path.open("rb") as fin, tmp_path.open("wb") as fout:
            fout.write(header)
            hasher.update(header)

            fin.seek(HEADER_BYTES + f_start * rec_bytes)
            rem = n_slice
            while rem > 0:
                cnt = min(chunk_frames, rem)
                nbytes = cnt * rec_bytes
                buf = fin.read(nbytes)
                if len(buf) != nbytes:
                    raise IOError(
                        f"Unexpected EOF copying slice [{f_start}, {f_end}) from {src_path}"
                    )
                if written == 0:
                    first_nano, first_wall = struct.unpack_from("<qq", buf, 0)
                    first_dropped = struct.unpack_from("<i", buf, rec_bytes - 4)[0]
                if rem == cnt:
                    last_off = (cnt - 1) * rec_bytes
                    last_nano = struct.unpack_from("<q", buf, last_off)[0]
                    last_dropped = struct.unpack_from("<i", buf, last_off + rec_bytes - 4)[0]

                fout.write(buf)
                hasher.update(buf)
                written += cnt
                rem -= cnt
            fout.flush()
        os.replace(tmp_path, dst_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    st = dst_path.stat()
    return {
        "size_bytes": int(st.st_size),
        "sha256": hasher.hexdigest(),
        "n_frames": int(n_slice),
        "first_nano_time": int(first_nano),
        "last_nano_time": int(last_nano),
        "first_wall_ms": int(first_wall),
        "first_dropped": int(first_dropped),
        "last_dropped": int(last_dropped),
    }


# ---------------------------------------------------------------------------
# Companion `_resets.jsonl` & `.meta.json` Builders
# ---------------------------------------------------------------------------

def load_companion_resets(bin_path: Path) -> list[dict[str, Any]]:
    resets_path = bin_path.with_name(bin_path.stem + "_resets.jsonl")
    if not resets_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for raw in resets_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line:
            out.append(json.loads(line))
    return out


def filter_resets_for_slice(
    orig_resets: list[dict[str, Any]],
    rc_slice: np.ndarray,
    nano_start: int,
    nano_end: int,
    f_start: int,
    source_t_start_s: float,
) -> list[dict[str, Any]]:
    """Select reset events occurring inside `[f_start, f_end)` and re-index any slice-relative fields."""
    if not orig_resets or rc_slice.size == 0:
        return []

    jumps = np.where(rc_slice[1:] != rc_slice[:-1])[0] + 1
    jump_rcs = {int(rc_slice[i]) for i in jumps}

    kept: list[dict[str, Any]] = []
    for ev in orig_resets:
        ev_nano = int(ev.get("nanoTime", -1))
        if "resetCounter" in ev:
            ev_rc = int(ev["resetCounter"])
            # Exact alignment with in-slice reset_counter transitions: prevents a reset
            # logged just before frame f_end (affecting the next slice's frame 0) from
            # leaking into this slice when ev_rc never appears in rc_slice.
            in_slice = ev_rc in jump_rcs
        else:
            in_slice = nano_start < ev_nano <= nano_end

        if not in_slice:
            continue

        ev_copy = dict(ev)
        # Re-index optional slice-relative fields if present while keeping native
        # HighRateRecorder fields (`nanoTime`, `wallMs`, `resetCounter`, `type`, `source`) exact.
        if "frame" in ev_copy and isinstance(ev_copy["frame"], (int, float)):
            ev_copy["frame"] = max(0, int(ev_copy["frame"]) - int(f_start))
        if "frameIdx" in ev_copy and isinstance(ev_copy["frameIdx"], (int, float)):
            ev_copy["frameIdx"] = max(0, int(ev_copy["frameIdx"]) - int(f_start))
        if "t_s" in ev_copy and isinstance(ev_copy["t_s"], (int, float)):
            ev_copy["t_s"] = round(max(0.0, float(ev_copy["t_s"]) - float(source_t_start_s)), 6)
        kept.append(ev_copy)
    return kept


def write_resets_jsonl_atomic(resets_path: Path, events: list[dict[str, Any]]) -> None:
    resets_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = resets_path.with_suffix(f".tmp_{os.getpid()}.jsonl")
    lines = [json.dumps(ev, separators=(",", ":"), ensure_ascii=True) for ev in events]
    content = ("\n".join(lines) + "\n") if lines else ""
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, resets_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def write_json_atomic(json_path: Path, obj: dict[str, Any]) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = json_path.with_suffix(f".tmp_{os.getpid()}.json")
    try:
        tmp_path.write_text(json.dumps(obj, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        os.replace(tmp_path, json_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _input_signature(bin_path: Path) -> dict[str, Any]:
    """Exact match to `offline_pose_reconstructor._input_signature`."""
    st = bin_path.stat()
    meta_path = bin_path.with_suffix(".meta.json")
    rst_path = bin_path.with_name(bin_path.stem + "_resets.jsonl")
    return {
        "bin_size": int(st.st_size),
        "bin_mtime_ns": int(st.st_mtime_ns),
        "meta_mtime_ns": int(meta_path.stat().st_mtime_ns) if meta_path.is_file() else -1,
        "resets_mtime_ns": int(rst_path.stat().st_mtime_ns) if rst_path.is_file() else -1,
    }


def _default_meta_skeleton(header_info: dict[str, Any] | None = None) -> dict[str, Any]:
    if header_info is not None:
        return {
            "format": str(header_info["format"]),
            "version": int(header_info["version"]),
            "headerBytes": int(header_info["header_bytes"]),
            "recordBytes": int(header_info["record_bytes"]),
            "serverVersion": "unknown",
            "minEmitIntervalMs": 5.0,
        }
    return {
        "format": "SLIMEHR1",
        "version": FORMAT_VERSION,
        "headerBytes": HEADER_BYTES,
        "recordBytes": RECORD_BYTES,
        "serverVersion": "unknown",
        "minEmitIntervalMs": 5.0,
    }


# ---------------------------------------------------------------------------
# Zero-Copy `.ref.npz` View, Reference-Seed Extraction & Streaming Slicer
# ---------------------------------------------------------------------------

def _read_npy_header(f: Any) -> tuple[tuple[int, ...], bool, np.dtype[Any]]:
    version = npfmt.read_magic(f)
    if version == (1, 0):
        return npfmt.read_array_header_1_0(f)
    if version == (2, 0):
        return npfmt.read_array_header_2_0(f)
    return npfmt.read_array_header_3_0(f)


class _RefNpzView:
    """Low-RAM view over an unbroken `.ref.npz` using `ZIP_STORED` memmaps."""

    def __init__(self, ref_path: Path) -> None:
        self.path = Path(ref_path).resolve()
        self._zf = zipfile.ZipFile(self.path, "r")
        self._infos: dict[str, zipfile.ZipInfo] = {}
        self.array_keys: list[str] = []
        self._memmaps: dict[str, np.ndarray] = {}

        for zi in self._zf.infolist():
            key = zi.filename[:-4] if zi.filename.endswith(".npy") else zi.filename
            self._infos[key] = zi
            if key not in ("__meta_json__", "__ref_algo_hash__"):
                self.array_keys.append(key)

        if "__meta_json__" not in self._infos or "__ref_algo_hash__" not in self._infos:
            self.close()
            raise ValueError(f"Invalid .ref.npz (missing __meta_json__ or __ref_algo_hash__): {self.path}")

        with self._zf.open(self._infos["__ref_algo_hash__"], "r") as mf:
            self.ref_algo_hash = str(npfmt.read_array(mf, allow_pickle=False).item())
        with self._zf.open(self._infos["__meta_json__"], "r") as mf:
            self.meta: dict[str, Any] = json.loads(str(npfmt.read_array(mf, allow_pickle=False).item()))

        self.n_frames = int(self.meta["n_frames"])

        # Build zero-copy memmap descriptors for all uncompressed ZIP_STORED entries.
        self._raw_offsets: dict[str, tuple[int, tuple[int, ...], bool, np.dtype[Any]]] = {}
        with self.path.open("rb") as raw_f:
            for key in self.array_keys:
                zi = self._infos[key]
                if zi.compress_type == zipfile.ZIP_STORED:
                    raw_f.seek(zi.header_offset)
                    hdr = raw_f.read(30)
                    fn_len, ex_len = struct.unpack("<HH", hdr[26:30])
                    data_off = zi.header_offset + 30 + fn_len + ex_len
                    raw_f.seek(data_off)
                    shape, fortran, dtype = _read_npy_header(raw_f)
                    arr_off = raw_f.tell()
                    self._raw_offsets[key] = (arr_off, shape, fortran, dtype)

    def has_key(self, key: str) -> bool:
        return key in self._infos

    def get_array(self, key: str) -> np.ndarray:
        if key in self._memmaps:
            return self._memmaps[key]
        if key in self._raw_offsets:
            arr_off, shape, fortran, dtype = self._raw_offsets[key]
            mm = np.memmap(
                self.path,
                dtype=dtype,
                mode="r",
                offset=arr_off,
                shape=shape,
                order="F" if fortran else "C",
            )
            self._memmaps[key] = mm
            return mm
        with self._zf.open(self._infos[key], "r") as mf:
            arr = npfmt.read_array(mf, allow_pickle=False)
        self._memmaps[key] = arr
        return arr

    def get_slice(self, key: str, f_start: int, f_end: int) -> np.ndarray:
        """Return contiguous array slice `[f_start:f_end]` (or whole non-per-frame array)."""
        if key in self._raw_offsets:
            arr_off, shape, fortran, dtype = self._raw_offsets[key]
            mm = np.memmap(
                self.path,
                dtype=dtype,
                mode="r",
                offset=arr_off,
                shape=shape,
                order="F" if fortran else "C",
            )
            try:
                if key in NON_PER_FRAME_REF_KEYS or len(shape) == 0 or shape[0] != self.n_frames:
                    return np.array(mm, copy=True, order="C")
                return np.array(mm[f_start:f_end], copy=True, order="C")
            finally:
                mm_obj = getattr(mm, "_mmap", None)
                del mm
                if mm_obj is not None:
                    try:
                        mm_obj.close()
                    except Exception:
                        pass
        with self._zf.open(self._infos[key], "r") as mf:
            arr = npfmt.read_array(mf, allow_pickle=False)
        if key in NON_PER_FRAME_REF_KEYS or arr.ndim == 0 or arr.shape[0] != self.n_frames:
            return np.ascontiguousarray(arr)
        return np.ascontiguousarray(arr[f_start:f_end])

    def close(self) -> None:
        mmaps = list(self._memmaps.values())
        self._memmaps.clear()
        for arr in mmaps:
            mm_obj = getattr(arr, "_mmap", None)
            if mm_obj is not None:
                try:
                    mm_obj.close()
                except Exception:
                    pass
        try:
            self._zf.close()
        except Exception:
            pass

    def __enter__(self) -> _RefNpzView:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def extract_slice_reference_seed(
    ref_view: _RefNpzView,
    f_start: int,
    f_end: int,
    slice_dur_s: float,
) -> dict[str, Any]:
    """Extract exact Reference state at cut frame `f_start` for `.meta.json` & `RefSeededReplayRunner`."""
    meta = ref_view.meta
    n_slice = int(f_end - f_start)
    mode_6t = bool(meta.get("mode_6t", False))
    layout = 6 if mode_6t else 9

    if ref_view.has_key("slot_present"):
        slot_present = np.asarray(ref_view.get_array("slot_present"), dtype=bool).copy()
    else:
        slot_present = np.ones(N_IMU, dtype=bool)
        if mode_6t:
            slot_present[[1, 7, 8]] = False

    active_slots = slot_present.copy()
    if mode_6t:
        active_slots[1] = False
        active_slots[7:9] = False

    rc_start = int(ref_view.get_array("rc")[f_start]) if ref_view.has_key("rc") else 0
    yaw_drift = _finite_float_list(ref_view.get_array("yaw_drift_deg")[f_start]) if ref_view.has_key("yaw_drift_deg") else [0.0] * N_IMU
    sigma_yaw = _finite_float_list(ref_view.get_array("sigma_yaw_deg")[f_start], default=1.5) if ref_view.has_key("sigma_yaw_deg") else [1.5] * N_IMU
    u_hat_arr = np.asarray(ref_view.get_array("u_hat")[f_start], dtype=np.float64) if ref_view.has_key("u_hat") else np.zeros((9, 6), dtype=np.float64)
    u_hat_ref = [_finite_float_list(u_hat_arr[e]) for e in range(9)]
    u_ch_vec = _finite_float_list(ref_view.get_array("u_ch_vec")[f_start]) if ref_view.has_key("u_ch_vec") else [0.0, 0.45, -0.10]
    m_ref_deg = _finite_float_list(ref_view.get_array("m_ref_deg")[f_start]) if ref_view.has_key("m_ref_deg") else [0.0] * N_IMU
    psi_seg_rad = _finite_float_list(ref_view.get_array("psi_seg_rad")[f_start]) if ref_view.has_key("psi_seg_rad") else [0.0] * N_IMU
    is_upright_start = bool(ref_view.get_array("is_upright_obs")[f_start]) if ref_view.has_key("is_upright_obs") else True

    stand_hmd_y = float(
        meta.get(
            "stand_hmd_y",
            float(ref_view.get_array("native_pos")[f_start, 0, 1]) if ref_view.has_key("native_pos") else 1.70,
        )
    )
    if not math.isfinite(stand_hmd_y) or stand_hmd_y <= 0.25:
        stand_hmd_y = 1.70
    y_floor_m = float(meta.get("y_floor_m", 0.0))
    if not math.isfinite(y_floor_m):
        y_floor_m = 0.0

    # Pre-step AnalyticalSmoothSpine EMA state (exact shark_replay_viewer.py convention).
    spine_w_sm = 0.0
    spine_floor_gain = 1.0
    if f_start > 0:
        if ref_view.has_key("spine_w_sm"):
            v = float(ref_view.get_array("spine_w_sm")[f_start - 1])
            if math.isfinite(v):
                spine_w_sm = float(max(0.0, min(1.0, v)))
        if ref_view.has_key("spine_floor_gain"):
            v = float(ref_view.get_array("spine_floor_gain")[f_start - 1])
            if math.isfinite(v):
                spine_floor_gain = float(max(0.25, min(1.0, v)))

    # Segment u_min_eig at f_start (clipped [45.0, 200.0] to match RefSeededReplayRunner).
    u_min_eig = [60.0] * 9
    seg_id_val = int(ref_view.get_array("seg_id")[f_start]) if ref_view.has_key("seg_id") else -1
    for sb in meta.get("segment_boundaries", []):
        if int(sb.get("sub_idx", -2)) == seg_id_val or (
            int(sb.get("s0", -1)) <= f_start < int(sb.get("s1", -1))
        ):
            um = sb.get("u_min_eig", {})
            for ei, ename in enumerate(EDGE_NAMES_9):
                val = float(um.get(ename, 60.0))
                if math.isfinite(val) and val > 0.0:
                    u_min_eig[ei] = float(max(45.0, min(200.0, val)))
            break

    # Optional drift rate if present in ref.
    drift_rate_dpm = [0.0] * N_IMU
    for key in ("drift_rate_dpm", "b_pcb_dpm", "yaw_rate_dpm"):
        if ref_view.has_key(key):
            arr = np.asarray(ref_view.get_array(key), dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] == N_IMU:
                drift_rate_dpm = _finite_float_list(arr[f_start])
            elif arr.ndim == 1 and arr.shape[0] == N_IMU:
                drift_rate_dpm = _finite_float_list(arr)
            break

    # Per-slot Reference mounting quaternions (`L_mount_ref`, `pcb_local_rot`) and
    # exact `R_meas_0 = Ry(psi_seg) * R_raw * L_mount` override detection.
    mount_quat_xyzw = [[0.0, 0.0, 0.0, 1.0] for _ in range(N_IMU)]
    pcb_local_rot_xyzw = [[0.0, 0.0, 0.0, 1.0] for _ in range(N_IMU)]
    raw_mount_left_xyzw = [[0.0, 0.0, 0.0, 1.0] for _ in range(N_IMU)]
    raw_mount_right_xyzw = [[0.0, 0.0, 0.0, 1.0] for _ in range(N_IMU)]
    raw_mount_diff_deg = 0.0
    use_raw_mount_override = False

    if ref_view.has_key("L_mount_ref"):
        L_ref0 = np.asarray(ref_view.get_array("L_mount_ref")[f_start], dtype=np.float64)
        for k in range(N_IMU):
            if slot_present[k]:
                mount_quat_xyzw[k] = _rotmat_to_quat_xyzw_list(_project_so3_3x3(L_ref0[k]))
    else:
        L_ref0 = None

    if ref_view.has_key("pcb_local_rot"):
        pcb0 = np.asarray(ref_view.get_array("pcb_local_rot")[f_start], dtype=np.float64)
        for k in range(N_IMU):
            if slot_present[k]:
                pcb_local_rot_xyzw[k] = _rotmat_to_quat_xyzw_list(_project_so3_3x3(pcb0[k]))

    if (
        L_ref0 is not None
        and ref_view.has_key("imu_raw_rot")
        and ref_view.has_key("imu_adj_rot")
    ):
        psi0 = np.asarray(psi_seg_rad, dtype=np.float64)
        m_apply = np.radians(np.asarray(m_ref_deg, dtype=np.float64))
        if mode_6t:
            m_apply[1] = m_apply[0]
        for ka in (7, 8):
            if not slot_present[ka]:
                m_apply[ka] = m_apply[2]

        raw_all = ref_view.get_array("imu_raw_rot")
        adj_all = ref_view.get_array("imu_adj_rot")
        rc_all = ref_view.get_array("rc") if ref_view.has_key("rc") else None
        conn_all = ref_view.get_array("imu_connected") if ref_view.has_key("imu_connected") else None

        L_sess = np.zeros((N_IMU, 3, 3), dtype=np.float64)
        max_diff_deg = 0.0
        probe_end = min(int(f_end), int(f_start) + 500)
        for k in range(N_IMU):
            if not slot_present[k]:
                L_sess[k] = np.eye(3, dtype=np.float64)
                continue
            L_k = _project_so3_3x3(L_ref0[k] @ _rot_y_3x3(float(m_apply[k])))
            L_sess[k] = L_k

            ha = 0.5 * float(psi0[k])
            ql = [0.0, math.sin(ha), 0.0, math.cos(ha)]
            if ql[3] < 0.0:
                ql = [-c for c in ql]
            raw_mount_left_xyzw[k] = ql
            raw_mount_right_xyzw[k] = _rotmat_to_quat_xyzw_list(L_k)

            f_probe = -1
            if conn_all is None:
                f_probe = int(f_start)
            elif bool(conn_all[f_start, k]):
                f_probe = int(f_start)
            elif probe_end > f_start + 1:
                c_win = np.asarray(conn_all[f_start:probe_end, k], dtype=bool)
                if rc_all is not None:
                    c_win = c_win & (np.asarray(rc_all[f_start:probe_end], dtype=np.int32) == rc_start)
                hits = np.where(c_win)[0]
                if hits.size > 0:
                    f_probe = int(f_start + int(hits[0]))

            if f_probe >= 0:
                raw_fk = np.asarray(raw_all[f_probe, k], dtype=np.float64)
                adj_fk = np.asarray(adj_all[f_probe, k], dtype=np.float64)
                R_raw = _quat_xyzw_to_rotmat_3x3(raw_fk) if raw_fk.ndim == 1 else raw_fk
                R_adj = _quat_xyzw_to_rotmat_3x3(adj_fk) if adj_fk.ndim == 1 else adj_fk
                R_m0 = _rot_y_3x3(float(psi0[k])) @ R_raw @ L_k
                R_err = R_adj.T @ R_m0
                tr = float(np.trace(R_err))
                wx = R_err[2, 1] - R_err[1, 2]
                wy = R_err[0, 2] - R_err[2, 0]
                wz = R_err[1, 0] - R_err[0, 1]
                wn = 0.5 * math.sqrt(wx * wx + wy * wy + wz * wz)
                ang_deg = math.degrees(math.atan2(wn, 0.5 * (tr - 1.0)))
                if math.isfinite(ang_deg) and ang_deg > max_diff_deg:
                    max_diff_deg = ang_deg

        raw_mount_diff_deg = round(float(max_diff_deg), 4)
        use_raw_mount_override = max_diff_deg > 0.05

    # SHARK IkHeadingConfig-compatible active strap offsets & 7-slot mounting offsets.
    saved_strap_offsets: dict[str, list[float]] = {}
    for ei, (p_slot, c_slot) in enumerate(EDGE_PAIRS_9):
        if active_slots[p_slot] and active_slots[c_slot]:
            saved_strap_offsets[EDGE_NAMES_9[ei]] = list(u_hat_ref[ei])
    saved_mounting_offsets_deg = [float(m_ref_deg[k]) for k in range(7)]

    bo_meta = meta.get("bo")
    bone_offsets = (
        {str(k): float(v) for k, v in bo_meta.items() if isinstance(v, (int, float)) and math.isfinite(float(v))}
        if isinstance(bo_meta, dict)
        else {}
    )

    # Structured block is directly usable as `--seed-json` for RefSeededReplayRunner on the slice.
    seed: dict[str, Any] = {
        "f_start": 0,
        "f_end": max(0, n_slice - 1),
        "source_f_start": int(f_start),
        "source_f_end": int(f_end - 1),
        "t_start_s": 0.0,
        "t_end_s": float(slice_dur_s),
        "duration_s": float(slice_dur_s),
        "rc_start": int(rc_start),
        "layout": int(layout),
        "stand_hmd_y": float(stand_hmd_y),
        "y_floor_m": float(y_floor_m),
        "is_upright_start": bool(is_upright_start),
        "spine_w_sm": float(spine_w_sm),
        "spine_floor_gain": float(spine_floor_gain),
        "yaw_drift_deg": yaw_drift,
        "sigma_yaw_deg": sigma_yaw,
        "u_hat_ref": u_hat_ref,
        "u_min_eig": u_min_eig,
        "u_ch_vec": u_ch_vec,
        "m_ref_deg": m_ref_deg,
        "psi_seg_rad": psi_seg_rad,
        "drift_rate_dpm": drift_rate_dpm,
        "use_raw_mount_override": bool(use_raw_mount_override),
        "raw_mount_override_rc": int(rc_start),
        "raw_mount_diff_deg": float(raw_mount_diff_deg),
        "raw_mount_left_xyzw": raw_mount_left_xyzw,
        "raw_mount_right_xyzw": raw_mount_right_xyzw,
        "mount_quat_xyzw": mount_quat_xyzw,
        "pcb_local_rot_xyzw": pcb_local_rot_xyzw,
        "savedStrapOffsets": saved_strap_offsets,
        "savedMountingOffsetsDeg": saved_mounting_offsets_deg,
        "bone_offsets": bone_offsets,
        "ref_algo_version": str(meta.get("ref_algo_version", "")),
        "ref_algo_hash": str(ref_view.ref_algo_hash),
        "source_ref_npz": ref_view.path.name,
    }
    return seed


def _slice_ref_segment_boundaries_and_seg_id(
    orig_sbs: list[dict[str, Any]],
    orig_seg_id_slice: np.ndarray | None,
    t_s_slice: np.ndarray,
    f_start: int,
    f_end: int,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    n_slice = int(f_end - f_start)
    new_sbs: list[dict[str, Any]] = []
    new_seg_id = np.zeros(n_slice, dtype=np.int32)

    for sb in orig_sbs:
        s0_orig = int(sb.get("s0", 0))
        s1_orig = int(sb.get("s1", 0))
        ov0 = max(f_start, s0_orig)
        ov1 = min(f_end, s1_orig)
        if ov1 <= ov0:
            continue
        new_s0 = ov0 - f_start
        new_s1 = ov1 - f_start
        sub_idx = len(new_sbs)
        new_seg_id[new_s0:new_s1] = sub_idx

        sb_copy = dict(sb)
        sb_copy["sub_idx"] = int(sub_idx)
        sb_copy["s0"] = int(new_s0)
        sb_copy["s1"] = int(new_s1)
        sb_copy["t0_s"] = float(t_s_slice[new_s0])
        sb_copy["t1_s"] = float(t_s_slice[new_s1 - 1])
        if sub_idx == 0 and f_start > 0:
            sb_copy["reset_type"] = "start"
        new_sbs.append(sb_copy)

    if not new_sbs and orig_seg_id_slice is not None and n_slice > 0:
        uniq = sorted({int(x) for x in np.unique(orig_seg_id_slice)})
        remap = {old: i for i, old in enumerate(uniq)}
        for old, new in remap.items():
            new_seg_id[orig_seg_id_slice == old] = new
    return new_sbs, new_seg_id


def _filter_ref_events_for_slice(
    orig_meta: dict[str, Any],
    new_sbs: list[dict[str, Any]],
    source_t_start_s: float,
    source_t_end_s: float,
    next_t_start_s: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    eps = 1e-6

    def _in_slice_window(t_val: float) -> bool:
        if t_val < source_t_start_s - eps:
            return False
        if next_t_start_s is not None:
            return t_val < next_t_start_s - eps
        return t_val <= source_t_end_s + eps

    strap_shifts: list[dict[str, Any]] = []
    for ev in orig_meta.get("strap_shift_events", []):
        t_ev = float(ev.get("t_s", -1.0))
        if _in_slice_window(t_ev):
            c = dict(ev)
            c["t_s"] = max(0.0, t_ev - source_t_start_s)
            strap_shifts.append(c)

    def _find_sb_t0(t_local: float) -> float:
        for sb in new_sbs:
            if float(sb["t0_s"]) - eps <= t_local <= float(sb["t1_s"]) + eps:
                return float(sb["t0_s"])
        return 0.0

    def _filter_timed(key: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ev in orig_meta.get(key, []):
            t_g = float(ev.get("t_global_s", ev.get("t_abs", ev.get("t_s", -1.0))))
            if _in_slice_window(t_g):
                t_local = max(0.0, t_g - source_t_start_s)
                c = dict(ev)
                c["t_global_s"] = t_local
                if "t_abs" in c:
                    c["t_abs"] = t_local
                if "t_s" in c:
                    c["t_s"] = max(0.0, t_local - _find_sb_t0(t_local))
                out.append(c)
        return out

    return strap_shifts, _filter_timed("slip_events"), _filter_timed("bump_events")


def write_sliced_ref_npz(
    ref_view: _RefNpzView,
    ref_out_path: Path,
    slice_bin_path: Path,
    orig_bin_path: Path,
    slice_nano_time: np.ndarray,
    slice_info: dict[str, Any],
    slice_idx_1based: int,
    slice_count: int,
    f_start: int,
    f_end: int,
    source_t_start_s: float,
    source_t_end_s: float,
    next_t_start_s: float | None = None,
) -> Path:
    """Stream-write a cache-hit-compatible `<slice_stem>.ref.npz` (ZIP_STORED) atomically."""
    if ref_view.path == ref_out_path.resolve():
        raise ValueError(f"Refusing to overwrite input .ref.npz: {ref_view.path}")

    n_slice = int(f_end - f_start)
    t_s_slice = (slice_nano_time - slice_nano_time[0]).astype(np.float64) * 1e-9
    dur_s = float(t_s_slice[-1]) if n_slice > 0 else 0.0

    dt_slice = ref_view.get_slice("dt", f_start, f_end) if ref_view.has_key("dt") else None
    if dt_slice is not None and n_slice >= 2:
        fs_hz = float(1.0 / max(float(np.median(dt_slice)), 1e-4))
    else:
        fs_hz = float(ref_view.meta.get("fs_hz", 0.0))

    orig_seg_id_slice = ref_view.get_slice("seg_id", f_start, f_end) if ref_view.has_key("seg_id") else None
    new_sbs, new_seg_id = _slice_ref_segment_boundaries_and_seg_id(
        ref_view.meta.get("segment_boundaries", []),
        orig_seg_id_slice,
        t_s_slice,
        f_start,
        f_end,
    )
    new_strap_shifts, new_slips, new_bumps = _filter_ref_events_for_slice(
        ref_view.meta,
        new_sbs,
        source_t_start_s,
        source_t_end_s,
        next_t_start_s=next_t_start_s,
    )

    # IMPORTANT: input_sig is computed AFTER .slimebin, .meta.json, and _resets.jsonl are finalized.
    meta_blob = dict(ref_view.meta)
    meta_blob.update({
        "ref_algo_version": str(ref_view.meta.get("ref_algo_version", "")),
        "ref_algo_hash": str(ref_view.ref_algo_hash),
        "slimebin_path": str(slice_bin_path.resolve()),
        "rec_id": slice_bin_path.name,
        "n_frames": int(n_slice),
        "frame_count": int(n_slice),
        "dur_s": float(dur_s),
        "fs_hz": float(fs_hz),
        "segment_boundaries": new_sbs,
        "strap_shift_events": new_strap_shifts,
        "slip_events": new_slips,
        "bump_events": new_bumps,
        "input_sig": _input_signature(slice_bin_path),
        "input_content_sig": compute_input_content_sig(slice_bin_path),
        "use_meta_bo_strict": bool(ref_view.meta.get("use_meta_bo_strict", False)),
        "source_slimebin": orig_bin_path.name,
        "source_ref_npz": ref_view.path.name,
        "slimebin_size": int(slice_info["size_bytes"]),
        "slimebin_sha256": str(slice_info["sha256"]),
        "slice_index": int(slice_idx_1based),
        "slice_count": int(slice_count),
        "source_frame_start": int(f_start),
        "source_frame_end": int(f_end),
        "source_t_start_s": float(source_t_start_s),
        "source_t_end_s": float(source_t_end_s),
    })

    ref_out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ref_out_path.with_suffix(f".tmp_{os.getpid()}.npz")
    try:
        with zipfile.ZipFile(tmp_path, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            with zf.open("__meta_json__.npy", "w", force_zip64=True) as f_meta:
                npfmt.write_array(f_meta, np.array(json.dumps(meta_blob, ensure_ascii=True)), allow_pickle=False)
            with zf.open("__ref_algo_hash__.npy", "w", force_zip64=True) as f_hash:
                npfmt.write_array(f_hash, np.array(ref_view.ref_algo_hash), allow_pickle=False)

            for key in ref_view.array_keys:
                if key == "t_s" or key == "t_abs":
                    arr_out = t_s_slice
                elif key == "seg_id":
                    arr_out = new_seg_id
                elif key == "dt" and dt_slice is not None:
                    arr_out = np.ascontiguousarray(dt_slice)
                else:
                    arr_out = ref_view.get_slice(key, f_start, f_end)

                with zf.open(f"{key}.npy", "w", force_zip64=True) as f_arr:
                    npfmt.write_array(f_arr, arr_out, allow_pickle=False)
                del arr_out
        os.replace(tmp_path, ref_out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    return ref_out_path


# ---------------------------------------------------------------------------
# High-Level Orchestrator (`slice_recording`)
# ---------------------------------------------------------------------------

def _reconcile_native_devices_from_flags(
    slice_meta: dict[str, Any],
    flags_slice: np.ndarray,
) -> list[str]:
    """Repair `nativeDevices[0..2]` `connected`/`hasPosition` when binary flags show live connection.

    Handles recordings like `rec_2026-12-08_141406` where SteamVR disconnected shortly before
    recording stop, causing `HighRateRecorder` to emit `connected: false` in `.meta.json` even
    though binary frames carry live 6-DoF HMD/controller data (`flags` bits 12..14).
    """
    reconciled: list[str] = []
    nat_list = slice_meta.get("nativeDevices")
    if not isinstance(nat_list, list) or len(flags_slice) == 0:
        return reconciled
    role_by_slot = {0: "HEAD", 1: "LEFT_HAND", 2: "RIGHT_HAND"}
    for entry in nat_list:
        if not isinstance(entry, dict):
            continue
        slot = entry.get("slot")
        if slot not in (0, 1, 2):
            continue
        bit = 12 + int(slot)
        any_conn = bool(np.any((flags_slice >> bit) & 1))
        if any_conn and (not bool(entry.get("connected", False)) or not bool(entry.get("hasPosition", False))):
            entry["connected"] = True
            entry["hasPosition"] = True
            reconciled.append(str(entry.get("role") or role_by_slot[int(slot)]))
    return reconciled


def slice_recording(
    slimebin_path: str | Path,
    out_dir: str | Path,
    *,
    chunk_min: float = DEFAULT_CHUNK_MIN,
    max_tail_min: float = DEFAULT_MAX_TAIL_MIN,
    sep: str = DEFAULT_SEP,
    start_s: float | None = None,
    end_s: float | None = None,
    out_stem: str | None = None,
    ref_npz_path: str | Path | None = None,
    ref_out_dir: str | Path | None = None,
    dry_run: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Slice a `.slimebin` recording (+ companions and optional unbroken `.ref.npz`)."""
    src_bin = Path(slimebin_path).resolve()
    if not src_bin.is_file():
        raise FileNotFoundError(f"Input .slimebin not found: {src_bin}")

    dst_dir = Path(out_dir).resolve()
    ref_in = Path(ref_npz_path).resolve() if ref_npz_path is not None else None
    ref_out = Path(ref_out_dir).resolve() if ref_out_dir is not None else None

    if ref_out is not None and ref_in is None:
        raise ValueError("--ref-out-dir requires --ref-npz")
    if ref_in is not None and not ref_in.is_file():
        raise FileNotFoundError(f"Input .ref.npz not found: {ref_in}")

    chunk_s = float(chunk_min) * 60.0
    max_tail_s = float(max_tail_min) * 60.0

    t_wall0 = time.perf_counter()
    idx_data = scan_slimebin_index(src_bin)
    n_total = int(idx_data["n_frames"])
    nano_time = idx_data["nano_time"]
    flags_all = idx_data["flags"]
    reset_counter = idx_data["reset_counter"]
    header = idx_data["header"]

    t_s_all = (nano_time - nano_time[0]).astype(np.float64) * 1e-9
    total_dur_s = float(t_s_all[-1]) if n_total > 1 else 0.0
    window_mode = (start_s is not None) or (end_s is not None)
    if window_mode:
        w0 = 0.0 if start_s is None else float(start_s)
        w1 = total_dur_s if end_s is None else float(end_s)
        if w0 < 0.0 or w1 <= w0:
            raise ValueError(f"Invalid window [--start-s={w0}, --end-s={w1}] for dur={total_dur_s:.3f}s")
        f0 = int(np.searchsorted(t_s_all, w0, side="left"))
        f1 = int(np.searchsorted(t_s_all, w1, side="right"))
        f0 = max(0, min(n_total - 1, f0))
        f1 = max(f0 + 1, min(n_total, f1))
        frame_ranges = [(f0, f1)]
    else:
        frame_ranges = plan_frame_slices(nano_time, chunk_s=chunk_s, max_tail_s=max_tail_s)
    slice_count = len(frame_ranges)

    src_meta_path = src_bin.with_suffix(".meta.json")
    orig_meta: dict[str, Any] = (
        json.loads(src_meta_path.read_text(encoding="utf-8"))
        if src_meta_path.is_file()
        else _default_meta_skeleton(idx_data)
    )
    orig_resets = load_companion_resets(src_bin)

    ref_view: _RefNpzView | None = None
    if ref_in is not None:
        ref_view = _RefNpzView(ref_in)
        if ref_view.n_frames != n_total:
            ref_n = ref_view.n_frames
            ref_view.close()
            raise ValueError(
                f"Frame count mismatch: .slimebin has {n_total} frames, "
                f".ref.npz has {ref_n} frames ({ref_in})"
            )

    slices_report: list[dict[str, Any]] = []
    try:
        if verbose:
            mode_tag = "DRY-RUN" if dry_run else "SLICING"
            print(
                f"[SliceSlimebin] {mode_tag} {src_bin.name}: {n_total:,d} frames, "
                f"{total_dur_s:.2f} s ({total_dur_s / 60.0:.2f} min) -> "
                f"{slice_count} slices (chunk={chunk_min:g}m, max_tail={max_tail_min:g}m)"
            )

        for i0, (f_start, f_end) in enumerate(frame_ranges):
            slice_idx = i0 + 1  # ALWAYS 1-based (-01, -02, ...)
            if window_mode and out_stem:
                slice_stem = str(out_stem).strip()
            elif window_mode:
                slice_stem = f"{src_bin.stem}_w{int(round(float(t_s_all[f_start])))}s_{int(round(float(t_s_all[f_end - 1])))}s"
            else:
                slice_stem = format_slice_stem(src_bin.stem, slice_idx, slice_count, sep=sep)
            slice_bin_path = dst_dir / f"{slice_stem}.slimebin"
            slice_meta_path = dst_dir / f"{slice_stem}.meta.json"
            slice_resets_path = dst_dir / f"{slice_stem}_resets.jsonl"
            slice_ref_path = (ref_out / f"{slice_stem}.ref.npz") if ref_out is not None else None

            n_slice = int(f_end - f_start)
            src_t0 = float(t_s_all[f_start])
            src_t1 = float(t_s_all[f_end - 1])
            slice_dur_s = max(0.0, src_t1 - src_t0)
            rc_slice = reset_counter[f_start:f_end]
            slice_resets = filter_resets_for_slice(
                orig_resets,
                rc_slice,
                int(nano_time[f_start]),
                int(nano_time[f_end - 1]),
                f_start,
                src_t0,
            )

            entry: dict[str, Any] = {
                "slice_index": int(slice_idx),
                "slice_count": int(slice_count),
                "slice_stem": slice_stem,
                "slimebin_path": str(slice_bin_path),
                "meta_path": str(slice_meta_path),
                "resets_path": str(slice_resets_path),
                "ref_npz_path": str(slice_ref_path) if slice_ref_path is not None else None,
                "source_frame_start": int(f_start),
                "source_frame_end": int(f_end),
                "frame_count": int(n_slice),
                "source_t_start_s": round(src_t0, 6),
                "source_t_end_s": round(src_t1, 6),
                "duration_s": round(slice_dur_s, 6),
                "n_resets": int(len(slice_resets)),
            }

            if not dry_run:
                # 1. Stream-copy binary .slimebin frames byte-for-byte.
                bin_info = stream_write_slimebin_slice(
                    src_bin, slice_bin_path, header, f_start, f_end
                )

                # 2. Write filtered _resets.jsonl.
                write_resets_jsonl_atomic(slice_resets_path, slice_resets)

                # 3. Build & write updated .meta.json (preserving all original fields).
                slice_meta = json.loads(json.dumps(orig_meta))
                eff_hz = (
                    (n_slice - 1) / slice_dur_s
                    if (n_slice > 1 and slice_dur_s > 1e-6)
                    else 0.0
                )
                slice_dropped = max(0, int(bin_info["last_dropped"] - bin_info["first_dropped"]))
                slice_meta["format"] = str(idx_data["format"])
                slice_meta["version"] = int(idx_data["version"])
                slice_meta["headerBytes"] = HEADER_BYTES
                slice_meta["recordBytes"] = int(idx_data["record_bytes"])
                slice_meta["binFile"] = slice_bin_path.name
                slice_meta["resetsFile"] = slice_resets_path.name
                slice_meta["startWallMs"] = int(bin_info["first_wall_ms"])
                slice_meta["startNanoTime"] = int(bin_info["first_nano_time"])
                slice_meta["finished"] = True
                slice_meta["framesWritten"] = int(n_slice)
                slice_meta["droppedFrames"] = int(slice_dropped)
                slice_meta["durationS"] = round(float(slice_dur_s), 6)
                slice_meta["effectiveHz"] = round(float(eff_hz), 3)

                reconciled_native = _reconcile_native_devices_from_flags(
                    slice_meta, flags_all[f_start:f_end]
                )
                provenance = {
                    "source_recording": src_bin.name,
                    "slice_index": int(slice_idx),
                    "slice_count": int(slice_count),
                    "source_frame_start": int(f_start),
                    "source_frame_end": int(f_end),
                    "source_t_start_s": round(src_t0, 6),
                    "source_t_end_s": round(src_t1, 6),
                    "frame_count": int(n_slice),
                    "duration_s": round(slice_dur_s, 6),
                }
                if reconciled_native:
                    provenance["native_devices_reconciled_from_flags"] = reconciled_native
                slice_meta["slice_provenance"] = provenance
                for pk, pv in provenance.items():
                    slice_meta[pk] = pv

                if ref_view is not None:
                    ref_seed = extract_slice_reference_seed(
                        ref_view, f_start, f_end, slice_dur_s
                    )
                    slice_meta["savedStrapOffsets"] = ref_seed["savedStrapOffsets"]
                    slice_meta["savedMountingOffsetsDeg"] = ref_seed["savedMountingOffsetsDeg"]
                    slice_meta["ikHeadingConfig"] = {
                        "warmStartStraps": True,
                        "savedStrapOffsets": ref_seed["savedStrapOffsets"],
                        "savedMountingOffsetsDeg": ref_seed["savedMountingOffsetsDeg"],
                    }
                    slice_meta["reference_seed"] = ref_seed

                write_json_atomic(slice_meta_path, slice_meta)

                # 4. Write sliced .ref.npz AFTER .slimebin, .meta.json, and _resets.jsonl
                #    so input_sig mtime_ns values match `_input_signature` identically.
                if ref_view is not None and slice_ref_path is not None:
                    next_t0 = float(t_s_all[f_end]) if f_end < n_total else None
                    write_sliced_ref_npz(
                        ref_view=ref_view,
                        ref_out_path=slice_ref_path,
                        slice_bin_path=slice_bin_path,
                        orig_bin_path=src_bin,
                        slice_nano_time=nano_time[f_start:f_end],
                        slice_info=bin_info,
                        slice_idx_1based=slice_idx,
                        slice_count=slice_count,
                        f_start=f_start,
                        f_end=f_end,
                        source_t_start_s=src_t0,
                        source_t_end_s=src_t1,
                        next_t_start_s=next_t0,
                    )

                entry["slimebin_size"] = int(bin_info["size_bytes"])
                entry["slimebin_sha256"] = str(bin_info["sha256"])

            slices_report.append(entry)
            if verbose:
                ref_tag = f" + ref" if (slice_ref_path is not None and not dry_run) else ""
                print(
                    f"  [{slice_idx:02d}/{slice_count:02d}] {slice_stem}.slimebin: "
                    f"frames=[{f_start:,d}..{f_end:,d}) ({n_slice:,d}f) "
                    f"t=[{src_t0:7.2f}..{src_t1:7.2f}s] dur={slice_dur_s / 60.0:5.2f}m "
                    f"resets={len(slice_resets)}{ref_tag}"
                )
    finally:
        if ref_view is not None:
            ref_view.close()

    elapsed_s = time.perf_counter() - t_wall0
    return {
        "source_recording": src_bin.name,
        "source_path": str(src_bin),
        "source_frames": int(n_total),
        "source_duration_s": round(total_dur_s, 6),
        "chunk_min": float(chunk_min),
        "max_tail_min": float(max_tail_min),
        "sep": sep,
        "dry_run": bool(dry_run),
        "ref_npz_source": str(ref_in) if ref_in is not None else None,
        "ref_out_dir": str(ref_out) if ref_out is not None else None,
        "slice_count": int(slice_count),
        "elapsed_s": round(float(elapsed_s), 3),
        "slices": slices_report,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Stream-slice a SLIMEHR1/SLIMEHR2 .slimebin recording (+ .meta.json, _resets.jsonl, "
            "and optional unbroken .ref.npz) using Nikki's 10 min / <= 15 min tail rule."
        )
    )
    ap.add_argument("slimebin", type=Path, help="Path to source .slimebin recording")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for sliced .slimebin/.meta.json/_resets.jsonl")
    ap.add_argument("--chunk-min", type=float, default=DEFAULT_CHUNK_MIN, help="Nominal chunk duration in minutes (default: 10.0)")
    ap.add_argument("--max-tail-min", type=float, default=DEFAULT_MAX_TAIL_MIN, help="Maximum final tail duration in minutes (default: 15.0)")
    ap.add_argument("--sep", type=str, default=DEFAULT_SEP, help="Separator before 1-based slice index (default: '_-' -> '<stem>_-01')")
    ap.add_argument("--start-s", type=float, default=None, help="Optional single-window start time in seconds (bypasses chunking)")
    ap.add_argument("--end-s", type=float, default=None, help="Optional single-window end time in seconds (bypasses chunking)")
    ap.add_argument("--out-stem", type=str, default=None, help="Optional output stem override for single-window --start-s/--end-s mode")
    ap.add_argument("--ref-npz", type=Path, default=None, help="Optional unbroken .ref.npz to extract boundary seeds from")
    ap.add_argument("--ref-out-dir", type=Path, default=None, help="Optional output directory for cache-hit-ready sliced <slice_stem>.ref.npz files (requires --ref-npz)")
    ap.add_argument("--manifest-out", type=Path, default=None, help="Optional JSON manifest output path")
    ap.add_argument("--dry-run", action="store_true", help="Plan slices and print summary without writing files")
    ap.add_argument("--quiet", action="store_true", help="Suppress progress output")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)
    report = slice_recording(
        slimebin_path=args.slimebin,
        out_dir=args.out_dir,
        chunk_min=args.chunk_min,
        max_tail_min=args.max_tail_min,
        sep=args.sep,
        start_s=args.start_s,
        end_s=args.end_s,
        out_stem=args.out_stem,
        ref_npz_path=args.ref_npz,
        ref_out_dir=args.ref_out_dir,
        dry_run=args.dry_run,
        verbose=not args.quiet,
    )
    if args.manifest_out is not None:
        write_json_atomic(args.manifest_out.resolve(), report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
