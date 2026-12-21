"""Calibration replay provenance, automatic pauses and cache identity.
Tier 1: independent captures under tmp_path, one core, < 1 MB data.
"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shark_replay_viewer as viewer
from read_highrate_rec import HEADER_BYTES, REC_DTYPE
from replay_calibration import CalibrationContext, recorded_calibration


def _write(path, rows, calibrated):
    path.write_bytes(b"SLIMEHR1".ljust(HEADER_BYTES, b"\0") + rows.tobytes())
    path.with_suffix(".meta.json").write_text(json.dumps({
        "binFile": path.name, "finished": True, "framesWritten": len(rows),
        "config": {"sharkMountingCalibrated": calibrated},
    }))
    path.with_name(path.stem + "_resets.jsonl").write_text("")


def _make(tmp_path, initial=True):
    path = tmp_path / "rec_2026-01-02_123400.slimebin"
    rows = np.zeros(40, dtype=REC_DTYPE)
    rows["nano_time"] = np.arange(40) * 5_000_000 + 101
    rows["flags"] = 1 << 24
    rows["flags"][2:7] = 0  # PIP low without a paired capture.
    rows["flags"][10:30] = 0
    rows["reset_counter"][30:] = 1
    _write(path, rows, True)
    path.with_name(path.stem + "_resets.jsonl").write_text(json.dumps({
        "nanoTime": int(rows["nano_time"][30]) - 5, "resetCounter": 1,
        "type": "mounting", "source": "ContinuousAutoMount",
    }))
    pair = tmp_path / "autocalib_mounting_2026-01-02_123420.slimebin"
    _write(pair, rows[10:27], initial)
    return path, pair, rows


def test_exact_dual_sink_evidence_and_cache_invalidation(tmp_path, monkeypatch):
    path, pair, rows = _make(tmp_path)
    monkeypatch.setattr(viewer, "_java_artifacts_fingerprint", lambda: {"combined": "abc"})
    monkeypatch.setattr(viewer, "ensure_etalon_compiled", lambda: (tmp_path, Path("java")))
    monkeypatch.setattr(viewer, "ensure_ref_seeded_compiled", lambda: (tmp_path, Path("java")))
    key = viewer._live_pose_dump_path(path.stem, slimebin_path=path)
    assert recorded_calibration(path) == CalibrationContext(True, ((10, 30),))
    cmd = viewer._build_etalon_cmd(path, tmp_path / "dump")
    assert "--calibrated-mounting-mode" in cmd
    eq = viewer._build_ref_seeded_cmd(path, tmp_path / "seed", tmp_path / "dump")
    assert "--calibrated-mounting-mode" not in eq
    assert cmd[-3:] == eq[-3:] == ["--auto-mount-window", "10", "30"]
    stock = viewer._build_etalon_cmd(path, tmp_path / "dump", shark_off=True)
    assert "--calibrated-mounting-mode" not in stock and "--auto-mount-window" not in stock
    rows["pre_pos"][14, 3, 0] = 0.1
    _write(pair, rows[10:27], True)
    assert recorded_calibration(path) == CalibrationContext()
    assert viewer._live_pose_dump_path(path.stem, slimebin_path=path) != key


def test_final_metadata_is_not_startup_proof(tmp_path):
    path, pair, rows = _make(tmp_path, initial=False)
    assert recorded_calibration(path) == CalibrationContext(False, ((10, 30),))
    _write(tmp_path / "autocalib_mounting_2026-01-02_123421.slimebin", rows[10:27], True)
    assert recorded_calibration(path) == CalibrationContext()
    pair.unlink()
    path.with_name(path.stem + "_resets.jsonl").unlink()
    assert recorded_calibration(path) == CalibrationContext()


def test_no_window_for_pip_only_or_unmatched_reset(tmp_path):
    path, pair, rows = _make(tmp_path)
    _write(pair, rows[:4], True)
    assert recorded_calibration(path) == CalibrationContext()
    rows["reset_counter"] = 0
    _write(path, rows, True)
    assert recorded_calibration(path) == CalibrationContext(True)
    _write(path, rows, False)
    assert recorded_calibration(path) == CalibrationContext()


def test_recenter_does_not_increment_reset_counter_or_break_calibration(tmp_path):
    path, _, rows = _make(tmp_path)
    log = path.with_name(path.stem + "_resets.jsonl")
    shift = [json.dumps({"nanoTime": int(rows["nano_time"][j]),
                         "type": "recenter_shift", "source": "HmdRecenterGuard"})
             for j in (3, 18)]
    log.write_text("\n".join([*shift, log.read_text()]))
    assert recorded_calibration(path) == CalibrationContext(True, ((10, 30),))
    rows["reset_counter"] = 0
    _write(path, rows, True)
    log.write_text("\n".join(shift))
    assert recorded_calibration(path) == CalibrationContext(True)
