"""Tier 1 tests for SLIMEHR1 (776 B) and SLIMEHR2 (884 B) Python `.slimebin` readers.

Verifies exact little-endian binary layout parity with `HighRateRecorder.kt` and
backward compatibility across:
  - `read_highrate_rec` (constants, header validation, load_slimebin, memmap_slimebin, summarize_slimebin)
  - `slice_slimebin` (format-preserving slice round-trip, droppedFrames delta, .meta.json, _resets.jsonl)
  - `ref_cache_lookup.slimebin_boundary_fingerprint`
  - `replay_calibration.recorded_calibration`
  - `run_replay_check.analyze_slimebin` & `format_report`
  - `shark_replay_viewer` header/scan/topology/hands/pcb helpers

Tier: Tier 1 (pure synthetic temp-dir fixtures, 1 core, < 1 MB data, < 2 s).
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import read_highrate_rec as rhr  # noqa: E402
import ref_cache_lookup as rcl  # noqa: E402
import replay_calibration as rc_mod  # noqa: E402
import run_replay_check as rrc  # noqa: E402
import shark_replay_viewer as srv  # noqa: E402
import slice_slimebin as sls  # noqa: E402


def _pack_v1_record(
    idx: int,
    *,
    nano_time: int,
    wall_ms: int,
    flags: int,
    reset_counter: int,
    dropped: int,
) -> bytes:
    buf = bytearray(776)
    struct.pack_into("<qqIi", buf, 0, nano_time, wall_ms, flags, reset_counter)
    # 3 native x 32 B at offset 24 (HEAD@24, L@56, R@88)
    for n in range(3):
        off = 24 + n * 32
        struct.pack_into(
            "<3f4ff",
            buf,
            off,
            float(n + 0.1 * idx),
            1.6 - 0.3 * n,
            -0.2,
            0.0,
            0.0,
            0.0,
            1.0,
            2.5 + n,
        )
    # 9 IMU x 48 B at offset 120
    for k in range(9):
        off = 120 + k * 48
        ang = 0.05 * (idx + k)
        s = float(np.sin(ang))
        c = float(np.cos(ang))
        struct.pack_into(
            "<4f4f3ff",
            buf,
            off,
            s, 0.0, 0.0, c,
            s, 0.0, 0.0, c,
            0.1 * k, 9.81, -0.1 * k,
            3.0 + 0.25 * k,
        )
    # pre_pos (7x3f @ 552), post_pos (7x3f @ 636), pip_deltas (12f @ 720)
    struct.pack_into("<3f", buf, 552, 0.1, 1.2, 0.3)
    struct.pack_into("<3f", buf, 636, 0.2, 1.3, 0.4)
    struct.pack_into("<3f", buf, 720, 0.01, 0.02, 0.03)
    struct.pack_into("<ii", buf, 768, idx, dropped)
    return bytes(buf)


def _pack_v2_record(
    idx: int,
    *,
    nano_time: int,
    wall_ms: int,
    flags: int,
    reset_counter: int,
    dropped: int,
) -> bytes:
    buf = bytearray(884)
    struct.pack_into("<qqIi", buf, 0, nano_time, wall_ms, flags, reset_counter)
    # 3 native x 56 B at offsets 24, 80, 136
    for n in range(3):
        off = 24 + n * 56
        struct.pack_into(
            "<3f4f3f3ff",
            buf,
            off,
            float(n + 0.1 * idx), 1.6 - 0.3 * n, -0.2,
            0.0, 0.0, 0.0, 1.0,
            0.5 + n, -0.25 * n, 1.0 + 0.01 * idx,
            -0.1 * n, 0.2 + 0.02 * idx, 0.3 * n,
            2.5 + n,
        )
    # 9 IMU x 52 B at offset 192
    for k in range(9):
        off = 192 + k * 52
        ang = 0.05 * (idx + k)
        s = float(np.sin(ang))
        c = float(np.cos(ang))
        struct.pack_into(
            "<4f4f3fff",
            buf,
            off,
            s, 0.0, 0.0, c,
            s, 0.0, 0.0, c,
            0.1 * k, 9.81, -0.1 * k,
            3.0 + 0.25 * k,
            4.5 + 0.5 * k,
        )
    # pre_pos (7x3f @ 660), post_pos (7x3f @ 744), pip_deltas (12f @ 828)
    struct.pack_into("<3f", buf, 660, 0.1, 1.2, 0.3)
    struct.pack_into("<3f", buf, 744, 0.2, 1.3, 0.4)
    struct.pack_into("<3f", buf, 828, 0.01, 0.02, 0.03)
    struct.pack_into("<ii", buf, 876, idx, dropped)
    return bytes(buf)


def _write_synthetic(
    path: Path,
    version: int,
    n_frames: int = 24,
    *,
    rc_split: int | None = None,
    with_companions: bool = True,
    base_dropped: int = 0,
) -> tuple[int, int]:
    magic = b"SLIMEHR1" if version == 1 else b"SLIMEHR2"
    rec_bytes = 776 if version == 1 else 884
    header = struct.pack("<8s6i", magic, version, rec_bytes, 3, 9, 7, 0)
    base_ns = 10_000_000_000
    base_ms = 1_750_000_000_000
    dt_ns = 5_000_000

    out = bytearray(header)
    for i in range(n_frames):
        rc = 1 if (rc_split is not None and i >= rc_split) else 0
        flags = (
            0xFFF
            | (0x7 << 12)
            | (0x1FF << 15)
            | (1 << 24)
        )
        if version == 2:
            # Set HEAD + RIGHT_HAND opticalOpenVrActive (bits 26 and 28), leave LEFT_HAND 0
            flags |= (1 << 26) | (1 << 28)
        if i == 0:
            flags |= (1 << 25)
        dropped = base_dropped + (i // 8)
        if version == 1:
            out.extend(_pack_v1_record(i, nano_time=base_ns + i * dt_ns, wall_ms=base_ms + i * 5, flags=flags, reset_counter=rc, dropped=dropped))
        else:
            out.extend(_pack_v2_record(i, nano_time=base_ns + i * dt_ns, wall_ms=base_ms + i * 5, flags=flags, reset_counter=rc, dropped=dropped))

    path.write_bytes(bytes(out))

    if with_companions:
        meta = {
            "format": magic.decode("ascii"),
            "version": version,
            "headerBytes": 32,
            "recordBytes": rec_bytes,
            "binFile": path.name,
            "resetsFile": path.stem + "_resets.jsonl",
            "serverVersion": "test-0.1",
            "finished": True,
            "framesWritten": n_frames,
            "config": {
                "filterType": "none",
                "filterAmount": 0.0,
                "sharkMountingCalibrated": True,
                "toggles": {"floorClip": True, "skatingCorrection": True},
            },
            "imuTrackers": [
                {"slot": k, "role": rhr.IMU_NAMES[k], "connected": True}
                for k in range(9)
            ],
        }
        path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        rst_lines = []
        if rc_split is not None:
            rst_lines.append(
                json.dumps({
                    "nanoTime": base_ns + rc_split * dt_ns - 1,
                    "wallMs": base_ms + rc_split * 5,
                    "resetCounter": 1,
                    "type": "yaw",
                    "source": "TapDetection",
                })
            )
        path.with_name(path.stem + "_resets.jsonl").write_text(
            ("\n".join(rst_lines) + "\n") if rst_lines else "",
            encoding="utf-8",
        )

    return base_ns, dt_ns


def test_dtype_sizes_and_legacy_exports() -> None:
    assert rhr.MAGIC == b"SLIMEHR1"
    assert rhr.HEADER_BYTES == 32
    assert rhr.RECORD_BYTES == 776
    assert rhr.REC_DTYPE is rhr.REC_DTYPE_V1
    assert rhr.REC_DTYPE_V1.itemsize == 776
    assert rhr.REC_DTYPE_V2.itemsize == 884
    assert rhr.NATIVE_DTYPE_V2.itemsize == 56
    assert rhr.IMU_DTYPE_V2.itemsize == 52


@pytest.mark.parametrize("version,rec_bytes,fmt", [(1, 776, "SLIMEHR1"), (2, 884, "SLIMEHR2")])
def test_load_memmap_and_summarize_roundtrip(tmp_path: Path, version: int, rec_bytes: int, fmt: str) -> None:
    bin_p = tmp_path / f"rec_v{version}.slimebin"
    base_ns, dt_ns = _write_synthetic(bin_p, version, n_frames=20, rc_split=12, base_dropped=2)

    hdr_info = rhr.inspect_slimebin_header(bin_p)
    assert hdr_info["format"] == fmt
    assert hdr_info["version"] == version
    assert hdr_info["record_bytes"] == rec_bytes
    assert hdr_info["n_frames"] == 20
    assert hdr_info["trailing_bytes"] == 0

    data = rhr.load_slimebin(bin_p)
    assert data["format"] == fmt
    assert data["version"] == version
    assert data["record_bytes"] == rec_bytes
    assert data["n_frames"] == 20
    assert int(data["nano_time"][0]) == base_ns
    assert int(data["nano_time"][-1]) == base_ns + 19 * dt_ns
    assert np.all(data["seq_num"] == np.arange(20))
    assert int(data["dropped_frames"][-1]) == 4
    assert bool(data["pause_tracking"][0]) is True
    assert bool(data["pause_tracking"][1]) is False
    assert np.all(data["rigid_pip_active"])
    assert np.all(data["native_connected"])
    assert np.all(data["imu_connected"])
    assert len(data["resets"]) == 1

    np.testing.assert_allclose(data["native_pos"][5, 2], [2.5, 1.0, -0.2], atol=1e-6)
    np.testing.assert_allclose(data["native_age_ms"][5], [2.5, 3.5, 4.5], atol=1e-6)
    np.testing.assert_allclose(data["imu_lin_acc"][3, 4], [0.4, 9.81, -0.4], atol=1e-5)
    np.testing.assert_allclose(data["pre_pos"][0, 0], [0.1, 1.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(data["post_pos"][0, 0], [0.2, 1.3, 0.4], atol=1e-6)
    np.testing.assert_allclose(data["pip_deltas"][0, 0], [0.01, 0.02, 0.03], atol=1e-6)

    if version == 1:
        assert data["native_lin_vel"] is None
        assert data["native_ang_vel"] is None
        assert data["imu_accel_age_ms"] is None
        assert not np.any(data["optical_openvr_active"])
    else:
        np.testing.assert_allclose(data["native_lin_vel"][7, 1], [1.5, -0.25, 1.07], atol=1e-6)
        np.testing.assert_allclose(data["native_ang_vel"][7, 2], [-0.2, 0.34, 0.6], atol=1e-6)
        np.testing.assert_allclose(data["imu_accel_age_ms"][4, 6], 7.5, atol=1e-6)
        assert np.all(data["optical_openvr_active"][:, 0])
        assert not np.any(data["optical_openvr_active"][:, 1])
        assert np.all(data["optical_openvr_active"][:, 2])

    mm, mm_info = rhr.memmap_slimebin(bin_p)
    assert mm_info["version"] == version
    assert len(mm) == 20
    assert int(mm["seq_num"][19]) == 19
    mm_obj = getattr(mm, "_mmap", None)
    del mm
    if mm_obj is not None:
        mm_obj.close()

    summary = rhr.summarize_slimebin(data)
    assert fmt in summary
    assert f"{rec_bytes} B/rec" in summary
    if version == 2:
        assert "OpenVR optical active" in summary
        assert "acc_age" in summary


def test_invalid_headers_rejected(tmp_path: Path) -> None:
    bad_cases = [
        b"short",
        struct.pack("<8s6i", b"SLIMEHR9", 2, 884, 3, 9, 7, 0),
        struct.pack("<8s6i", b"SLIMEHR1", 2, 776, 3, 9, 7, 0),
        struct.pack("<8s6i", b"SLIMEHR2", 1, 884, 3, 9, 7, 0),
        struct.pack("<8s6i", b"SLIMEHR2", 2, 776, 3, 9, 7, 0),
        struct.pack("<8s6i", b"SLIMEHR2", 2, 884, 4, 9, 7, 0),
        struct.pack("<8s6i", b"SLIMEHR2", 2, 884, 3, 8, 7, 0),
        struct.pack("<8s6i", b"SLIMEHR2", 2, 884, 3, 9, 6, 0),
    ]
    for i, hdr in enumerate(bad_cases):
        with pytest.raises(ValueError):
            rhr.parse_slimebin_header(hdr)
        p = tmp_path / f"bad_{i}.slimebin"
        p.write_bytes(hdr)
        with pytest.raises(ValueError):
            rhr.load_slimebin(p)
        assert rcl.slimebin_boundary_fingerprint(p) is None


@pytest.mark.parametrize("version,rec_bytes,fmt", [(1, 776, "SLIMEHR1"), (2, 884, "SLIMEHR2")])
def test_slice_slimebin_preserves_format(tmp_path: Path, version: int, rec_bytes: int, fmt: str) -> None:
    src = tmp_path / f"rec_src_v{version}.slimebin"
    _write_synthetic(src, version, n_frames=40, rc_split=25, base_dropped=10)
    out_dir = tmp_path / f"out_v{version}"

    rep = sls.slice_recording(
        src,
        out_dir,
        start_s=0.05,
        end_s=0.16,
        out_stem=f"slice_v{version}",
        verbose=False,
    )
    assert rep["slice_count"] == 1
    sl_bin = Path(rep["slices"][0]["slimebin_path"])
    sl_meta = json.loads(Path(rep["slices"][0]["meta_path"]).read_text(encoding="utf-8"))
    assert sl_meta["format"] == fmt
    assert sl_meta["version"] == version
    assert sl_meta["recordBytes"] == rec_bytes

    orig = rhr.load_slimebin(src)
    sliced = rhr.load_slimebin(sl_bin)
    f0 = int(rep["slices"][0]["source_frame_start"])
    f1 = int(rep["slices"][0]["source_frame_end"])
    assert sliced["format"] == fmt
    assert sliced["version"] == version
    assert sliced["record_bytes"] == rec_bytes
    assert sliced["n_frames"] == f1 - f0
    np.testing.assert_array_equal(sliced["nano_time"], orig["nano_time"][f0:f1])
    np.testing.assert_array_equal(sliced["dropped_frames"], orig["dropped_frames"][f0:f1])
    assert sl_meta["droppedFrames"] == int(orig["dropped_frames"][f1 - 1] - orig["dropped_frames"][f0])
    if version == 2:
        np.testing.assert_array_equal(sliced["native_lin_vel"], orig["native_lin_vel"][f0:f1])
        np.testing.assert_array_equal(sliced["imu_accel_age_ms"], orig["imu_accel_age_ms"][f0:f1])


@pytest.mark.parametrize("version", [1, 2])
def test_ref_cache_lookup_replay_calib_replay_check_and_viewer_helpers(tmp_path: Path, version: int) -> None:
    bin_p = tmp_path / f"rec_2026-01-01_00000{version}.slimebin"
    _write_synthetic(bin_p, version, n_frames=32, rc_split=None)

    fp = rcl.slimebin_boundary_fingerprint(bin_p)
    assert fp is not None
    assert fp["n_frames"] == 32
    assert fp["rc_first"] == 0 and fp["rc_last"] == 0
    assert fp["dur_s"] == pytest.approx(31 * 0.005, abs=1e-6)

    assert rc_mod.recorded_calibration(bin_p) == rc_mod.CalibrationContext(initial=True, windows=())

    rep = rrc.analyze_slimebin(bin_p)
    assert rep["version"] == version
    assert rep["record_bytes"] == (776 if version == 1 else 884)
    assert rep["n_frames"] == 32
    assert rep["seq_errors"] == 0
    report_txt = rrc.format_report(rep)
    assert ("SLIMEHR1" if version == 1 else "SLIMEHR2") in report_txt

    sb_info = srv._inspect_viewer_slimebin(bin_p)
    assert sb_info is not None
    assert sb_info["version"] == version
    assert sb_info["n_frames"] == 32

    scan = srv._quick_scan_slimebin(
        bin_p,
        {"id": "sessions", "label": "Sessions", "legacy_unprefixed": True, "dir": tmp_path},
    )
    assert scan["n_frames"] == 32
    assert scan["duration_s"] == pytest.approx(round(31 * 0.005, 2), abs=1e-6)

    slots, topo, layout, mode_6t = srv._detect_topology(bin_p, None)
    assert slots == [True] * 9 and topo == "9T" and layout == 9 and mode_6t is False

    hands = srv._extract_hands_from_slimebin(bin_p, np.array([0, 10, 31]))
    assert hands.shape == (3, 2, 8)
    assert np.all(hands[:, :, 7] == 1.0)
    np.testing.assert_allclose(hands[1, 0, 0:3], [2.0, 1.3, -0.2], atol=1e-6)

    pcb = srv._pcb_in_gauge(bin_p, np.array([0, 5]), np.zeros((2, 9)))
    assert pcb.shape == (2, 9, 4)
    np.testing.assert_allclose(np.linalg.norm(pcb, axis=-1), 1.0, atol=1e-6)
