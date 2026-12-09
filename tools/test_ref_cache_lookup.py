"""Fast Tier-1 unit tests for cross-machine `.ref.npz` cache lookup and `slice_slimebin.py` windowing.

Invariant tested:
  1. `ref_cache_lookup` hits existing `ref_v4_3` caches across Windows <-> Spark
     `mtime_ns` jitter (`+/-100..200 ns` up to 2 s on legacy files; arbitrary
     `mtime_ns` on `input_content_sig`-bearing files) while strictly invalidating
     on `.slimebin`, `.meta.json`, `_resets.jsonl`, hash, or option changes.
  2. `slice_slimebin.py` reconciles SteamVR-disconnect `connected:false` native
     metadata from binary frame flags, writes `input_content_sig`, and supports
     `--start-s`/`--end-s` single-window slicing.

Tier: Tier 1 (pure logic / temp-dir file I/O, parallel-safe, zero shared state).
Headroom budget: 1 core, < 100 MB RAM, < 2 s wall time.
"""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from numpy.lib import format as npfmt

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import offline_pose_reconstructor as opr  # noqa: E402
import ref_cache_lookup as rcl  # noqa: E402
import slice_slimebin as sls  # noqa: E402


def _make_synthetic_slimebin(
    bin_path: Path,
    n_frames: int = 100,
    *,
    rc_split: int | None = None,
    flags_val: int = (1 << 12) | (1 << 13) | (1 << 14) | (0x1FF << 15),
    meta_connected: bool = True,
) -> tuple[Path, Path, Path]:
    header = struct.pack("<8s6i", b"SLIMEHR1", 1, 776, 3, 9, 7, 0)
    recs = bytearray(header)
    base_ns = 1_000_000_000_000
    base_ms = 1_700_000_000_000
    dt_ns = 6_000_000  # ~166.7 Hz
    for i in range(n_frames):
        rc = 1 if (rc_split is not None and i >= rc_split) else 0
        rec = bytearray(776)
        struct.pack_into("<qqIi", rec, 0, base_ns + i * dt_ns, base_ms + i * 6, flags_val, rc)
        struct.pack_into("<ii", rec, 768, i, 0)
        recs.extend(rec)
    bin_path.write_bytes(bytes(recs))

    meta_path = bin_path.with_suffix(".meta.json")
    meta = {
        "format": "SLIMEHR1",
        "version": 1,
        "headerBytes": 32,
        "recordBytes": 776,
        "framesWritten": n_frames,
        "nativeDevices": [
            {"slot": 0, "role": "HEAD", "connected": meta_connected, "hasPosition": meta_connected, "deviceModel": ""},
            {"slot": 1, "role": "LEFT_HAND", "connected": meta_connected, "hasPosition": meta_connected, "deviceModel": ""},
            {"slot": 2, "role": "RIGHT_HAND", "connected": meta_connected, "hasPosition": meta_connected, "deviceModel": ""},
        ],
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    rst_path = bin_path.with_name(bin_path.stem + "_resets.jsonl")
    if rc_split is not None:
        ev = {
            "wallMs": base_ms + rc_split * 6,
            "nanoTime": base_ns + rc_split * dt_ns,
            "resetCounter": 1,
            "type": "yaw",
            "source": "TapDetection",
        }
        rst_path.write_text(json.dumps(ev) + "\n", encoding="utf-8")
    else:
        rst_path.write_text("", encoding="utf-8")
    return bin_path, meta_path, rst_path


def _write_fake_ref_npz(
    ref_path: Path,
    bin_path: Path,
    *,
    ref_hash: str,
    n_frames: int = 100,
    rc_split: int | None = None,
    flags_val: int = (1 << 12) | (1 << 13) | (1 << 14) | (0x1FF << 15),
    include_content_sig: bool = True,
    mtime_offset_ns: int = 0,
    attachment_events: list | None = None,
) -> Path:
    sig = rcl.compute_input_signature(bin_path)
    if mtime_offset_ns:
        sig["bin_mtime_ns"] += mtime_offset_ns
        if sig["meta_mtime_ns"] != -1:
            sig["meta_mtime_ns"] -= mtime_offset_ns
        if sig["resets_mtime_ns"] != -1:
            sig["resets_mtime_ns"] += mtime_offset_ns

    t_s = np.arange(n_frames, dtype=np.float64) * 0.006
    rc = np.zeros(n_frames, dtype=np.int32)
    if rc_split is not None:
        rc[rc_split:] = 1
    flags = np.full(n_frames, flags_val, dtype=np.uint32)

    meta_blob = {
        "ref_algo_version": opr.REF_ALGO_VERSION,
        "ref_algo_hash": ref_hash,
        "rec_id": bin_path.name,
        "n_frames": n_frames,
        "dur_s": float(t_s[-1]),
        "fs_hz": 166.667,
        "mode_6t": False,
        "proportions_source": "meta",
        "max_bone_stretch_mm": 0.0,
        "y_floor_m": 0.0,
        "stand_hmd_y": 1.62,
        "segment_boundaries": [],
        "strap_shift_events": [],
        "slip_events": [],
        "bump_events": [],
        "attachment_events": attachment_events or [],
        "detect_strap_shifts": True,
        "use_meta_bo_strict": False,
        "input_sig": sig,
    }
    if include_content_sig:
        meta_blob["input_content_sig"] = rcl.compute_input_content_sig(bin_path)

    ref_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ref_path, "w", compression=zipfile.ZIP_STORED) as zf:
        with zf.open("__ref_algo_hash__.npy", "w") as f:
            npfmt.write_array(f, np.array(ref_hash), allow_pickle=False)
        with zf.open("__meta_json__.npy", "w") as f:
            npfmt.write_array(f, np.array(json.dumps(meta_blob)), allow_pickle=False)
        for name, arr in (
            ("t_s", t_s),
            ("t_abs", t_s),
            ("dt", np.full(n_frames, 0.006, dtype=np.float64)),
            ("rc", rc),
            ("flags", flags),
            ("seg_id", np.zeros(n_frames, dtype=np.int32)),
            ("slot_present", np.ones(9, dtype=bool)),
            ("yaw_drift_deg", np.zeros((n_frames, 9), dtype=np.float32)),
            ("m_ref_deg", np.zeros((n_frames, 9), dtype=np.float32)),
            ("u_hat", np.zeros((n_frames, 9, 6), dtype=np.float32)),
            ("u_ch_vec", np.zeros((n_frames, 3), dtype=np.float32)),
            ("R_body", np.broadcast_to(np.eye(3, dtype=np.float32), (n_frames, 9, 3, 3)).copy()),
            ("R_meas_aligned", np.broadcast_to(np.eye(3, dtype=np.float32), (n_frames, 9, 3, 3)).copy()),
            ("imu_raw_rot", np.broadcast_to(np.array([0, 0, 0, 1], dtype=np.float32), (n_frames, 9, 4)).copy()),
            ("imu_adj_rot", np.broadcast_to(np.array([0, 0, 0, 1], dtype=np.float32), (n_frames, 9, 4)).copy()),
            ("bone_expected_lens", np.full(14, 0.3, dtype=np.float64)),
            ("spine_d_nk_deg", np.zeros(n_frames, dtype=np.float32)),
            ("spine_d_uc_deg", np.zeros(n_frames, dtype=np.float32)),
            ("spine_d_ch_deg", np.zeros(n_frames, dtype=np.float32)),
            ("spine_d_wa_deg", np.zeros(n_frames, dtype=np.float32)),
            ("spine_E_bend", np.zeros(n_frames, dtype=np.float32)),
            ("spine_floor_gain", np.zeros(n_frames, dtype=np.float32)),
            ("spine_w_sm", np.zeros(n_frames, dtype=np.float32)),
            ("insp_summary_json", np.array("{}")),
        ):
            with zf.open(f"{name}.npy", "w") as f:
                npfmt.write_array(f, arr, allow_pickle=False)
    return ref_path


class TestRefCacheLookup(unittest.TestCase):
    def test_ref_algo_hash_v4_2_distinct_from_v4_1(self) -> None:
        cur_hash = opr.compute_ref_algo_hash()
        self.assertEqual(opr.REF_ALGO_VERSION, "ref_v4_3")
        self.assertEqual(len(cur_hash), 64)
        self.assertEqual(cur_hash, opr._source_hash())
        self.assertNotEqual(
            cur_hash,
            "3e94800648a67c501014029e88a779fbde19ad883e3d660614660ebc691ea63a",
        )

    def test_legacy_cross_machine_mtime_jitter_hits_and_strictly_invalidates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_p, meta_p, _ = _make_synthetic_slimebin(root / "rec_test.slimebin", n_frames=100)
            cache_dir = root / "ref_cache"
            cur_hash = opr.compute_ref_algo_hash()
            spark_ref = cache_dir / opr.REF_ALGO_VERSION / cur_hash / "deadbeef0123456789ab" / "rec_test.ref.npz"
            _write_fake_ref_npz(spark_ref, bin_p, ref_hash=cur_hash, include_content_sig=False, mtime_offset_ns=200)

            hit = rcl.resolve_existing_reference_cache_path(bin_p, cache_dir)
            self.assertEqual(hit, spark_ref)

            # Mutating frame 99 rc without changing file size must invalidate legacy hit.
            raw = bytearray(bin_p.read_bytes())
            struct.pack_into("<i", raw, 32 + 99 * 776 + 20, 7)
            orig_st = bin_p.stat()
            bin_p.write_bytes(bytes(raw))
            os.utime(bin_p, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
            self.assertIsNone(rcl.resolve_existing_reference_cache_path(bin_p, cache_dir))

            # Restore bin, shift meta mtime by +10 s -> legacy hit must invalidate.
            _make_synthetic_slimebin(bin_p, n_frames=100)
            os.utime(bin_p, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
            meta_st = meta_p.stat()
            os.utime(meta_p, ns=(meta_st.st_atime_ns, meta_st.st_mtime_ns + 10_000_000_000))
            self.assertIsNone(rcl.resolve_existing_reference_cache_path(bin_p, cache_dir))

    def test_content_sig_hits_across_large_mtime_shift_and_invalidates_on_1byte_edit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_p, meta_p, rst_p = _make_synthetic_slimebin(root / "rec_new.slimebin", n_frames=100, rc_split=50)
            cache_dir = root / "ref_cache"
            cur_hash = opr.compute_ref_algo_hash()
            # Simulate a cache built 10 days earlier on another host with input_content_sig.
            other_ref = cache_dir / opr.REF_ALGO_VERSION / cur_hash / "11223344556677889900" / "rec_new.ref.npz"
            _write_fake_ref_npz(
                other_ref,
                bin_p,
                ref_hash=cur_hash,
                rc_split=50,
                include_content_sig=True,
                mtime_offset_ns=864_000_000_000_000,
            )
            self.assertEqual(rcl.resolve_existing_reference_cache_path(bin_p, cache_dir), other_ref)

            # 1-byte edit to meta.json (even with restored mtime) must miss.
            orig_meta = meta_p.read_text(encoding="utf-8")
            meta_p.write_text(orig_meta + " ", encoding="utf-8")
            self.assertIsNone(rcl.resolve_existing_reference_cache_path(bin_p, cache_dir))
            meta_p.write_text(orig_meta, encoding="utf-8")
            self.assertEqual(rcl.resolve_existing_reference_cache_path(bin_p, cache_dir), other_ref)

            # 1-byte edit to resets.jsonl must miss.
            orig_rst = rst_p.read_text(encoding="utf-8")
            rst_p.write_text(orig_rst + "\n", encoding="utf-8")
            self.assertIsNone(rcl.resolve_existing_reference_cache_path(bin_p, cache_dir))
            rst_p.write_text(orig_rst, encoding="utf-8")
            self.assertEqual(rcl.resolve_existing_reference_cache_path(bin_p, cache_dir), other_ref)

    def test_slice_window_reconciles_native_meta_and_hits_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_p, _, _ = _make_synthetic_slimebin(
                root / "rec_2026-12-08_141406.slimebin",
                n_frames=200,
                rc_split=150,
                meta_connected=False,  # Simulates SteamVR-disconnect stop metadata
            )
            cur_hash = opr.compute_ref_algo_hash()
            full_ref = _write_fake_ref_npz(
                root / "full.ref.npz", bin_p, ref_hash=cur_hash, n_frames=200, rc_split=150
            )
            out_dir = root / "sliced"
            ref_out = root / "sliced_ref"
            rep = sls.slice_recording(
                bin_p,
                out_dir,
                start_s=0.30,
                end_s=0.95,
                out_stem="rec_2026-12-08_141406_win1",
                ref_npz_path=full_ref,
                ref_out_dir=ref_out,
                verbose=False,
            )
            self.assertEqual(rep["slice_count"], 1)
            sl_bin = Path(rep["slices"][0]["slimebin_path"])
            sl_meta = json.loads(Path(rep["slices"][0]["meta_path"]).read_text(encoding="utf-8"))
            sl_ref = Path(rep["slices"][0]["ref_npz_path"])
            self.assertTrue(sl_bin.is_file() and sl_ref.is_file())
            self.assertEqual(rep["slices"][0]["n_resets"], 1)
            for nd in sl_meta["nativeDevices"]:
                self.assertTrue(nd["connected"])
                self.assertTrue(nd["hasPosition"])
            self.assertEqual(
                sl_meta["slice_provenance"]["native_devices_reconciled_from_flags"],
                ["HEAD", "LEFT_HAND", "RIGHT_HAND"],
            )
            # Flat sliced ref must HIT via resolve_existing_reference_cache_path even after mtime shift!
            st = sl_bin.stat()
            os.utime(sl_bin, ns=(st.st_atime_ns, st.st_mtime_ns + 50_000_000_000))
            self.assertEqual(rcl.resolve_existing_reference_cache_path(sl_bin, ref_out), sl_ref)


if __name__ == "__main__":
    unittest.main()
