"""Replay only calibration states and pauses evidenced by the capture itself."""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from read_highrate_rec import (
    HEADER_BYTES,
    MAGIC_V1,
    MAGIC_V2,
    REC_DTYPE_V1,
    REC_DTYPE_V2,
    RECORD_BYTES_V1,
    RECORD_BYTES_V2,
    parse_slimebin_header,
)


class CalibrationContext(NamedTuple):
    initial: bool = False
    windows: tuple[tuple[int, int], ...] = ()

    @property
    def tag(self) -> str:
        if not self.initial and not self.windows:
            return ""
        payload = json.dumps(self, separators=(",", ":")).encode("ascii")
        return ".cal_" + hashlib.sha256(payload).hexdigest()[:12]

    def args(self, *, seeded: bool) -> list[str]:
        args = ["--calibrated-mounting-mode"] if self.initial and not seeded else []
        for start, end in self.windows:
            args.extend(["--auto-mount-window", str(start), str(end)])
        return args


def _safe(p: Path) -> bool:
    return p.is_file() and not p.is_symlink() and p.resolve().parent == p.parent.resolve()


def _rows(p: Path, meta: dict) -> np.ndarray:
    if meta.get("finished") is not True or meta.get("binFile") != p.name:
        raise ValueError("Missing or unfinished capture")
    count = int(meta["framesWritten"])
    if count < 1:
        raise ValueError("Capture size mismatch")
    with p.open("rb") as f:
        hdr = f.read(HEADER_BYTES)
    if hdr == MAGIC_V1.ljust(HEADER_BYTES, b"\0"):
        rec_bytes, dtype = RECORD_BYTES_V1, REC_DTYPE_V1
    elif hdr == MAGIC_V2.ljust(HEADER_BYTES, b"\0"):
        rec_bytes, dtype = RECORD_BYTES_V2, REC_DTYPE_V2
    else:
        info = parse_slimebin_header(hdr)
        rec_bytes, dtype = int(info["record_bytes"]), info["dtype"]
    if p.stat().st_size != HEADER_BYTES + count * rec_bytes:
        raise ValueError("Capture size mismatch")
    return np.memmap(p, dtype, mode="r", offset=HEADER_BYTES, shape=(count,))


@lru_cache(maxsize=128)
def _load(
    path: Path,
    stamps: tuple[tuple[Path, int, int], ...],
) -> CalibrationContext:
    # Each metadata file is finalized at stop. A calibrated state *after*
    # a remount is not proof of the state before that remount.
    meta = json.loads(stamps[1][0].read_text("utf-8"))
    events = [json.loads(row) for row in stamps[2][0].read_text("utf-8").splitlines() if row.strip()]
    # The HMD guard logs a recenter without advancing the software reset counter.
    events = [ev for ev in events if ev.get("type") != "recenter_shift"]
    rows = _rows(path, meta)
    rc = int(rows["reset_counter"][0])
    if (int(rows["reset_counter"][-1]) != rc + len(events)
            or any(int(ev["resetCounter"]) != rc + j + 1 for j, ev in enumerate(events))):
        return CalibrationContext()
    changes = [ev for ev in events if ev.get("type") != "yaw"]
    if not changes:
        return CalibrationContext(meta["config"].get("sharkMountingCalibrated") is True)

    # Positive proof requires an identical dual-sink byte sequence, a matching
    # logged apply counter, and a continuous PIP-off interval through the solve.
    windows = []
    initial = False
    for event in changes:
        if event.get("type") != "mounting" or event.get("source") != "ContinuousAutoMount":
            continue
        counter = int(event["resetCounter"])
        end = int(np.searchsorted(rows["nano_time"], int(event["nanoTime"])))
        if not (0 < end < len(rows) and rows["reset_counter"][end] == counter
                and rows["reset_counter"][end - 1] == counter - 1):
            continue
        matches = []
        for p, _, _ in stamps[3::2]:
            try:
                metadata = json.loads(p.with_suffix(".meta.json").read_text("utf-8"))
                pair = _rows(p, metadata)
                first = int(pair["nano_time"][0])
                if first < rows["nano_time"][0] or first >= rows["nano_time"][end]:
                    continue
                start = int(np.searchsorted(rows["nano_time"], first))
                stop = start + len(pair)
                if (stop > end or rows["reset_counter"][start] != counter - 1
                        or np.any(rows["flags"][start:end] & (1 << 24))):
                    continue
                if np.array_equal(rows[start:stop].view("u1"), pair.view("u1")):
                    matches.append((start, metadata["config"].get("sharkMountingCalibrated") is True))
            except (OSError, KeyError, ValueError, TypeError, AttributeError):
                continue
        if len(matches) == 1:
            start, calibrated = matches[0]
            windows.append((start, end))
            if event is changes[0]:
                # stopCalibRecording snapshots the state before solve and apply.
                initial = calibrated
    return CalibrationContext(initial, tuple(windows))


def recorded_calibration(path: Path) -> CalibrationContext:
    """Fail closed on missing/conflicting data. No traversal outside this capture folder."""
    if not path.name.startswith("rec_"):
        return CalibrationContext()
    try:
        log = path.with_name(path.stem + "_resets.jsonl")
        files = [path, path.with_suffix(".meta.json"), log]
        if not all(_safe(p) for p in files):
            return CalibrationContext()
        if "ContinuousAutoMount" in log.read_text("utf-8"):
            for p in sorted(path.parent.glob("autocalib_mounting_*.slimebin")):
                if not re.fullmatch(r"autocalib_mounting_[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{6}\.slimebin", p.name):
                    continue
                side = p.with_suffix(".meta.json")
                if _safe(p) and _safe(side):
                    files.extend([p, side])
        stamps = tuple((p, p.stat().st_size, p.stat().st_mtime_ns) for p in files)
        return _load(path, stamps)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return CalibrationContext()
