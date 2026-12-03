"""Batch calibration parity, unit, RSS/lifecycle, and hygiene pytest suite (Track A).

Verifies 1-to-1 numerical and behavioral parity of the SHARK Python batch
calibration modules against the Kotlin ``0b6adc1a4`` golden reference
(``etalon/baseline_shark_v1_calib.json``, overridable via
``SHARK_CALIB_GOLDEN_JSON``).

Parallel Execution & Resource Budget
------------------------------------
- Tier 1 (Data/Logic): Deterministic index-ordered assembly of 19 real capture
  slices, 15 synthetic stature x floor-offset cases, 4 controller-vs-optical
  arm cases, continuous mounting on ``120851``, first-time setup on ``044516``,
  plus unit checks on ``IkCaptureBuffer``, ``BlindTrackerAutoId``, and
  ``LiveSwapMonitor``.
- Tier 2 (Hardware Headroom): ``run_calib_eval(..., parallel=True, rss_check=True)``
  runs once per pytest session using ``ProcessPoolExecutor`` (``spawn`` context,
  ``max_tasks_per_child=1``) bounded to ``W <= 15`` workers on Windows
  (``W <= 18`` on DGX Spark), with ``OMP_NUM_THREADS=1``,
  ``OPENBLAS_NUM_THREADS=1``, and ``MKL_NUM_THREADS=1`` pinned before heavy
  NumPy/SciPy imports, keeping ``>= 1`` physical core and ``>= 6 GB`` RAM free
  for the desktop/OS and verifying zero lingering child/zombie processes.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import pytest

import shark_py
from shark_py.io.calib_eval import (
    _set_imu_tracker,
    _set_tracker_pose,
    create_calib_rig,
    raw_default_offsets,
    run_calib_eval,
    verify_no_zombie_children,
)
from shark_py.io.slimebin_feeder import (
    HR_FLAG_IMU_CONN_BASE,
    HR_FLAG_L_HAND_CONN,
    HR_FLAG_R_HAND_CONN,
    load_slimebin,
)
from shark_py.shark.blind_tracker_auto_id import (
    BlindTrackerAutoId,
    EvalWorkspace,
    Topology,
)
from shark_py.shark.ik_capture_buffer import (
    HandFallbackCache,
    IkCaptureBuffer,
    IkSkeletonCaptureHelper,
)
from shark_py.shark.live_swap_monitor import LiveSwapMonitor
from shark_py.slimevr.math_quat import Quaternion, Vector3
from shark_py.slimevr.tracker import (
    Tracker,
    TrackerDataType,
    TrackerPosition,
    TrackerStatus,
)


# ---------------------------------------------------------------------------
# Paths & session fixtures
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_GOLDEN_JSON = _REPO_ROOT / "etalon" / "baseline_shark_v1_calib.json"
_DEFAULT_SESSIONS_DIR = _REPO_ROOT / "sessions_highrate"

# Arm lengths can shift by up to ~0.023 cm from a single 1e-7 m float32 ULP
# crossing a discrete 6-D arm voxel bin boundary (Kotlin itself exhibits a
# 0.022 cm delta between f-0.15 and f+0.15 on synth_1.635m).
_ARM_BONE_TOL_CM = 0.03
_CORE_BONE_TOL_CM = 0.005
_ANGLE_TOL_DEG = 0.01


def _resolve_golden_path() -> Path:
    override = os.environ.get("SHARK_CALIB_GOLDEN_JSON", "").strip()
    return Path(override) if override else _DEFAULT_GOLDEN_JSON


def _resolve_sessions_dir() -> Path:
    override = os.environ.get("SHARK_SESSIONS_DIR", "").strip()
    return Path(override) if override else _DEFAULT_SESSIONS_DIR


@pytest.fixture(scope="session")
def calib_golden() -> dict[str, Any]:
    path = _resolve_golden_path()
    if not path.is_file():
        pytest.skip(f"Golden JSON not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def calib_eval_report() -> dict[str, Any]:
    sdir = _resolve_sessions_dir()
    if not sdir.is_dir():
        pytest.skip(f"Sessions directory not found: {sdir}")
    # Enforce single-thread BLAS/OpenMP in parent as well as spawned workers.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    report = run_calib_eval(sdir, parallel=True, rss_check=True)
    gc.collect()
    return report


@pytest.fixture(scope="session")
def capture_044516_sub4() -> dict[str, Any]:
    """Load 10.9..87.8 s of rec_2026-11-29_044516.slimebin subsampled 4x (~3116 frames)."""
    sb_path = _resolve_sessions_dir() / "rec_2026-11-29_044516.slimebin"
    if not sb_path.is_file():
        pytest.skip(f"Recording not found: {sb_path}")
    rec = load_slimebin(sb_path)
    t_all = (
        rec.records["nano_time"].astype(np.int64) - int(rec.records["nano_time"][0])
    ) * 1e-9
    mask = (t_all >= 10.9) & (t_all <= 87.8)
    idxs = np.flatnonzero(mask)[::4]
    n = int(idxs.size)
    t_sec = np.ascontiguousarray(t_all[idxs] - t_all[idxs[0]], dtype=np.float64)
    h_pos = np.ascontiguousarray(
        rec.records["native"][idxs, 0]["pos"].astype(np.float64).reshape(n * 3)
    )
    h_rot = np.ascontiguousarray(
        rec.records["native"][idxs, 0]["rot"].astype(np.float64).reshape(n * 4)
    )
    flags = rec.records["flags"][idxs]
    has_l = np.ascontiguousarray((flags & HR_FLAG_L_HAND_CONN) != 0, dtype=np.bool_)
    has_r = np.ascontiguousarray((flags & HR_FLAG_R_HAND_CONN) != 0, dtype=np.bool_)
    lh_pos = np.ascontiguousarray(
        rec.records["native"][idxs, 1]["pos"].astype(np.float32).reshape(n * 3)
    )
    rh_pos = np.ascontiguousarray(
        rec.records["native"][idxs, 2]["pos"].astype(np.float32).reshape(n * 3)
    )
    imu_q = np.ascontiguousarray(rec.records["imu"][idxs, :9]["raw_rot"].astype(np.float32))
    imu_a = np.ascontiguousarray(rec.records["imu"][idxs, :9]["lin_acc"].astype(np.float32))
    imu_fresh = np.zeros((n, 9), dtype=np.bool_)
    for k in range(9):
        imu_fresh[:, k] = (flags & (HR_FLAG_IMU_CONN_BASE << k)) != 0
    return {
        "n": n,
        "t_sec": t_sec,
        "h_pos": h_pos,
        "h_rot": h_rot,
        "has_l": has_l,
        "has_r": has_r,
        "lh_pos": lh_pos,
        "rh_pos": rh_pos,
        "imu_q": imu_q,
        "imu_a": imu_a,
        "imu_fresh": imu_fresh,
    }


# ---------------------------------------------------------------------------
# 1. Full calib_eval parity vs Kotlin 0b6adc1a4 baseline_shark_v1_calib.json
# ---------------------------------------------------------------------------


def test_calib_eval_top_level_and_repeatability_parity(
    calib_golden: dict[str, Any],
    calib_eval_report: dict[str, Any],
) -> None:
    assert calib_eval_report["schema_version"] == calib_golden["schema_version"]
    assert calib_eval_report["n_real_slices_total"] == 19
    assert calib_eval_report["n_real_slices_ok"] == 19
    assert calib_eval_report["real_false_accepts"] == 0
    assert calib_eval_report["real_false_rejects"] == 0
    assert calib_eval_report["n_synth_statures"] == 15
    assert calib_eval_report["n_synth_pass"] == 15

    assert abs(calib_eval_report["cv_prop_max_pct"] - calib_golden["cv_prop_max_pct"]) <= 0.002
    assert abs(calib_eval_report["cv_prop_mean_pct"] - calib_golden["cv_prop_mean_pct"]) <= 0.005

    g_rep = calib_golden["clean_repeatability"]
    p_rep = calib_eval_report["clean_repeatability"]
    assert set(p_rep.keys()) == set(g_rep.keys())
    for key, g_stats in g_rep.items():
        p_stats = p_rep[key]
        assert p_stats["n"] == g_stats["n"]
        is_arm = key in ("upper_arm", "lower_arm")
        val_tol = 0.02 if is_arm else 0.002
        cv_tol = 0.05 if is_arm else 0.005
        for fld in ("mu", "sigma", "p95", "max"):
            assert abs(p_stats[fld] - g_stats[fld]) <= val_tol, (
                f"clean_repeatability.{key}.{fld}: py={p_stats[fld]} gold={g_stats[fld]}"
            )
        assert abs(p_stats["cv_pct"] - g_stats["cv_pct"]) <= cv_tol, (
            f"clean_repeatability.{key}.cv_pct: py={p_stats['cv_pct']} gold={g_stats['cv_pct']}"
        )


def test_calib_eval_real_slices_19_parity(
    calib_golden: dict[str, Any],
    calib_eval_report: dict[str, Any],
) -> None:
    g_slices = calib_golden["real_slices"]
    p_slices = calib_eval_report["real_slices"]
    assert len(p_slices) == len(g_slices) == 19

    for g, p in zip(g_slices, p_slices):
        lbl = g["label"]
        assert p["label"] == lbl
        assert p["file"] == g["file"]
        assert p["expect_ok"] is g["expect_ok"]
        assert p["clean_group"] is g["clean_group"]
        assert p["fed_frames"] == g["fed_frames"], f"{lbl}: fed_frames mismatch"
        assert p["ok"] is g["ok"], f"{lbl}: ok mismatch"
        assert p["floor_mismatch_detected"] is g["floor_mismatch_detected"], (
            f"{lbl}: floor_mismatch_detected mismatch"
        )
        assert p["arms_solved"] is g["arms_solved"], f"{lbl}: arms_solved mismatch"
        assert p["mounting_applied"] == g["mounting_applied"], f"{lbl}: mounting_applied mismatch"
        assert p["mounting_total"] == g["mounting_total"], f"{lbl}: mounting_total mismatch"

        if not g["ok"]:
            assert p["message"] == g["message"], f"{lbl}: negative rejection message mismatch"
            continue

        assert p["applied_to_skeleton"] is g["applied_to_skeleton"]
        for fld in (
            "eye_height_cm",
            "estimated_full_height_cm",
            "estimated_floor_offset_cm",
            "user_height_from_config_cm",
            "foot_y_cm",
            "left_foot_y_cm",
            "right_foot_y_cm",
            "floor_closure_err_cm",
        ):
            assert abs(p[fld] - g[fld]) <= _CORE_BONE_TOL_CM, (
                f"{lbl}.{fld}: py={p[fld]} gold={g[fld]}"
            )
        assert abs(p["arm_rms_cm"] - g["arm_rms_cm"]) <= 0.02, (
            f"{lbl}.arm_rms_cm: py={p['arm_rms_cm']} gold={g['arm_rms_cm']}"
        )

        assert set(p["bones_cm"].keys()) == set(g["bones_cm"].keys())
        for bk, g_val in g["bones_cm"].items():
            tol = _ARM_BONE_TOL_CM if bk in ("upper_arm", "lower_arm") else _CORE_BONE_TOL_CM
            assert abs(p["bones_cm"][bk] - g_val) <= tol, (
                f"{lbl}.bones_cm.{bk}: py={p['bones_cm'][bk]} gold={g_val}"
            )


def test_calib_eval_synth_statures_15_parity(
    calib_golden: dict[str, Any],
    calib_eval_report: dict[str, Any],
) -> None:
    g_cases = calib_golden["synth_cases"]
    p_cases = calib_eval_report["synth_cases"]
    assert len(p_cases) == len(g_cases) == 15

    for g, p in zip(g_cases, p_cases):
        lbl = g["label"]
        assert p["label"] == lbl
        assert p["ok"] is g["ok"] is True
        assert p["arms_solved"] is g["arms_solved"] is True
        assert p["mounting_applied"] == g["mounting_applied"] == 9
        for fld in (
            "eye_height_cm",
            "eye_err_cm",
            "floor_offset_err_cm",
            "user_height_from_config_cm",
            "foot_y_cm",
            "left_foot_y_cm",
            "right_foot_y_cm",
            "floor_closure_err_cm",
        ):
            assert abs(p[fld] - g[fld]) <= _CORE_BONE_TOL_CM, (
                f"{lbl}.{fld}: py={p[fld]} gold={g[fld]}"
            )
        for bk, g_val in g["bones_cm"].items():
            tol = _ARM_BONE_TOL_CM if bk in ("upper_arm", "lower_arm") else _CORE_BONE_TOL_CM
            assert abs(p["bones_cm"][bk] - g_val) <= tol, (
                f"{lbl}.bones_cm.{bk}: py={p['bones_cm'][bk]} gold={g_val}"
            )
        for bk, g_val in g["bone_err_cm"].items():
            tol = _ARM_BONE_TOL_CM if bk in ("upper_arm", "lower_arm") else _CORE_BONE_TOL_CM
            assert abs(p["bone_err_cm"][bk] - g_val) <= tol, (
                f"{lbl}.bone_err_cm.{bk}: py={p['bone_err_cm'][bk]} gold={g_val}"
            )

    # Aggregate synthetic summaries
    g_fc = calib_golden["synth_foot_closure_cm"]
    p_fc = calib_eval_report["synth_foot_closure_cm"]
    for fld in ("n", "mu", "sigma", "p95", "max", "cv_pct"):
        assert abs(p_fc[fld] - g_fc[fld]) <= 0.002, (
            f"synth_foot_closure_cm.{fld}: py={p_fc[fld]} gold={g_fc[fld]}"
        )

    g_be = calib_golden["synth_bone_err_cm"]
    p_be = calib_eval_report["synth_bone_err_cm"]
    assert set(p_be.keys()) == set(g_be.keys())
    for key, g_stats in g_be.items():
        p_stats = p_be[key]
        assert p_stats["n"] == g_stats["n"]
        is_arm = key in ("upper_arm", "lower_arm")
        val_tol = 0.02 if is_arm else 0.002
        cv_tol = 0.25 if is_arm else 0.005
        for fld in ("mu", "sigma", "p95", "max"):
            assert abs(p_stats[fld] - g_stats[fld]) <= val_tol, (
                f"synth_bone_err_cm.{key}.{fld}: py={p_stats[fld]} gold={g_stats[fld]}"
            )
        assert abs(p_stats["cv_pct"] - g_stats["cv_pct"]) <= cv_tol, (
            f"synth_bone_err_cm.{key}.cv_pct: py={p_stats['cv_pct']} gold={g_stats['cv_pct']}"
        )


def test_calib_eval_arm_ctrl_vs_optical_parity(
    calib_golden: dict[str, Any],
    calib_eval_report: dict[str, Any],
) -> None:
    g_arm = calib_golden["arm_ctrl_vs_optical"]
    p_arm = calib_eval_report["arm_ctrl_vs_optical"]
    assert p_arm["shallow_rejected"] is g_arm["shallow_rejected"] is True
    assert abs(p_arm["max_arm_jump_cm"] - g_arm["max_arm_jump_cm"]) <= 0.005

    for variant in ("ctrl", "opt_norot", "opt_smooth"):
        gv = g_arm[variant]
        pv = p_arm[variant]
        assert pv["ok"] is gv["ok"] is True
        assert pv["arms_solved"] is gv["arms_solved"] is True
        assert pv["mounting_applied"] == gv["mounting_applied"] == 9
        for fld in ("eye_height_cm", "eye_err_cm", "floor_offset_err_cm", "foot_y_cm", "floor_closure_err_cm"):
            assert abs(pv[fld] - gv[fld]) <= _CORE_BONE_TOL_CM
        for bk, g_val in gv["bones_cm"].items():
            tol = 0.005 if bk in ("upper_arm", "lower_arm") else _CORE_BONE_TOL_CM
            assert abs(pv["bones_cm"][bk] - g_val) <= tol, (
                f"arm_ctrl_vs_optical.{variant}.bones_cm.{bk}: py={pv['bones_cm'][bk]} gold={g_val}"
            )


def test_calib_eval_continuous_mount_120851_parity(
    calib_golden: dict[str, Any],
    calib_eval_report: dict[str, Any],
) -> None:
    g_m = calib_golden["continuous_mount_120851"]
    p_m = calib_eval_report["continuous_mount_120851"]
    assert p_m["label"] == g_m["label"]
    assert p_m["fed_frames"] == g_m["fed_frames"]
    assert p_m["valid"] is g_m["valid"] is True
    assert p_m["stand_locked"] is g_m["stand_locked"] is True
    assert p_m["applied_count"] == g_m["applied_count"] == 9
    for fld in ("chest_err_55s_deg", "mae_deg", "max_deg"):
        assert abs(p_m[fld] - g_m[fld]) <= _ANGLE_TOL_DEG, (
            f"continuous_mount_120851.{fld}: py={p_m[fld]} gold={g_m[fld]}"
        )


def test_calib_eval_first_time_setup_044516_parity(
    calib_golden: dict[str, Any],
    calib_eval_report: dict[str, Any],
) -> None:
    g_f = calib_golden["first_time_setup_044516"]
    p_f = calib_eval_report["first_time_setup_044516"]
    assert p_f["label"] == g_f["label"]
    assert p_f["fed_frames"] == g_f["fed_frames"]
    assert p_f["state"] == g_f["state"] == "SOLVED"
    assert p_f["ok"] is g_f["ok"] is True
    assert p_f["mounting_applied"] == g_f["mounting_applied"] == 9
    assert p_f["mounting_total"] == g_f["mounting_total"] == 9
    assert p_f["strap_warm_ready"] == g_f["strap_warm_ready"] == 8
    assert p_f["strap_warm_total"] == g_f["strap_warm_total"] == 8
    assert p_f["post_est_n_green"] == g_f["post_est_n_green"] == 8
    for fld in (
        "eye_height_cm",
        "estimated_full_height_cm",
        "user_height_from_config_cm",
        "foot_y_cm",
        "left_foot_y_cm",
        "right_foot_y_cm",
        "floor_closure_err_cm",
    ):
        assert abs(p_f[fld] - g_f[fld]) <= _CORE_BONE_TOL_CM, (
            f"first_time_setup_044516.{fld}: py={p_f[fld]} gold={g_f[fld]}"
        )
    for bk, g_val in g_f["bones_cm"].items():
        tol = 0.01 if bk in ("upper_arm", "lower_arm") else _CORE_BONE_TOL_CM
        assert abs(p_f["bones_cm"][bk] - g_val) <= tol, (
            f"first_time_setup_044516.bones_cm.{bk}: py={p_f['bones_cm'][bk]} gold={g_val}"
        )


# ---------------------------------------------------------------------------
# 2. IkCaptureBuffer, IkSkeletonCaptureHelper, HandFallbackCache
# ---------------------------------------------------------------------------


def test_ik_capture_buffer_lifecycle_and_hand_fallback() -> None:
    assert IkCaptureBuffer.DEFAULT_MAX_FRAMES == 24_000

    buf = IkCaptureBuffer(
        kSlots=9,
        useBitmasks=True,
        trackFreshMask=True,
        includeHandRotAndReset=True,
        initialCap=8,
        maxFrames=16,
    )
    buf.ensureAllocated()
    q_flat = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), 9)
    a_flat = np.zeros(27, dtype=np.float32)

    for i in range(16):
        t_val = i * 0.005
        h_pos = np.array([float(i), 1.6, -float(i)], dtype=np.float32)
        h_rot = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        buf.appendFrame(
            t_val,
            h_pos,
            h_rot,
            q_flat,
            a_flat,
            cMask=0x1FF,
            fMask=0x1FF,
            hasL=True,
            hPosL3=np.array([-0.2, 1.1, -0.3], dtype=np.float32),
            hasRotL=True,
            hRotL4=h_rot,
            needRstL=False,
        )
    assert buf.count == 16
    assert not buf.ensureCapacity(17)

    new_size = buf.compactHalfInPlace()
    assert new_size == 8
    assert buf.count == 8
    # Even-indexed frames (0, 2, 4, ..., 14) preserved in order
    expected_t = np.arange(0, 16, 2, dtype=np.float64) * 0.005
    np.testing.assert_allclose(buf.tSec[:8], expected_t, atol=1e-12)
    np.testing.assert_allclose(
        buf.hmdPos[:24].reshape(8, 3)[:, 0],
        np.arange(0, 16, 2, dtype=np.float32),
        atol=1e-6,
    )

    helper = IkSkeletonCaptureHelper(initialMaxTrackers=9)
    dt0 = helper.minSampleIntervalNs
    dt1 = helper.doubleSampleInterval()
    assert dt1 == dt0 * 2
    dt2 = helper.doubleSampleInterval()
    assert dt2 == dt1 * 2
    helper.resetTiming()
    assert helper.minSampleIntervalNs == dt0

    # HandFallbackCache anti-aliasing: a single controller must never be
    # assigned to both left and right hands simultaneously.
    shared_ctrl = Tracker(
        name="generic_left_controller",
        trackerPosition=TrackerPosition.LEFT_CONTROLLER,
        hasRotation=True,
        hasPosition=True,
        status=TrackerStatus.OK,
        isInternal=False,
        trackerDataType=TrackerDataType.ROTATION,
    )
    shared_ctrl.position = Vector3(-0.2, 1.0, -0.3)
    shared_ctrl.setRotation(Quaternion.IDENTITY)

    class _DummyHrr:
        fallbackTrackersOverride = [shared_ctrl]

    class _DummyServer:
        allTrackers = [shared_ctrl]

    class _DummyHpm:
        server = _DummyServer()

    class _DummySkeletonOverride:
        leftHandTracker = None
        rightHandTracker = None
        highRateRecorder = _DummyHrr()

    class _DummySkeletonServer:
        leftHandTracker = None
        rightHandTracker = None
        humanPoseManager = _DummyHpm()

    cache = HandFallbackCache()
    cache.resolve(_DummySkeletonOverride(), nowNs=1_000_000_000)
    assert cache.resolvedL is shared_ctrl
    assert cache.resolvedR is None
    assert not (cache.resolvedL is not None and cache.resolvedL is cache.resolvedR)
    cache.clear()
    cache.resolve(_DummySkeletonServer(), nowNs=2_000_000_000)
    assert cache.resolvedL is shared_ctrl
    assert cache.resolvedR is None
    cache.clear()
    assert cache.resolvedL is None and cache.resolvedR is None

    buf.release()
    assert buf.count == 0
    assert buf.tSec is None


# ---------------------------------------------------------------------------
# 3. BlindTrackerAutoId (6T / 7T / 9T blind recovery, MAX_SUBSAMPLED_FRAMES, EvalWorkspace)
# ---------------------------------------------------------------------------


def test_blind_tracker_auto_id_6t_7t_9t_and_workspace(
    capture_044516_sub4: dict[str, Any],
) -> None:
    assert BlindTrackerAutoId.MAX_SUBSAMPLED_FRAMES == 6_000

    d = capture_044516_sub4
    n = d["n"]
    ws = EvalWorkspace()

    cases = [
        (Topology.T6, [2, 0, 5, 3, 6, 4], False),
        (Topology.T7, [1, 2, 0, 4, 3, 6, 5], False),
        (Topology.T9, [2, 1, 0, 4, 3, 6, 5, 8, 7], True),
    ]
    for expected_topo, perm, expect_arm_lr in cases:
        k = len(perm)
        q_b = np.ascontiguousarray(d["imu_q"][:, perm, :].reshape(n * k * 4))
        a_b = np.ascontiguousarray(d["imu_a"][:, perm, :].reshape(n * k * 3))
        f_b = np.ascontiguousarray(d["imu_fresh"][:, perm].reshape(n * k))
        res = BlindTrackerAutoId.solveFromCapture(
            n=n,
            k=k,
            tSec=d["t_sec"],
            ph=d["h_pos"],
            hmdRot=d["h_rot"],
            qBlind=q_b,
            aBlind=a_b,
            freshBlind=f_b,
            hasHandL=d["has_l"],
            handPosL=d["lh_pos"],
            hasHandR=d["has_r"],
            handPosR=d["rh_pos"],
            yFloorM=0.0,
            workspace=ws,
        )
        assert res.ok is True, f"{expected_topo.name} blind auto-id failed"
        assert res.topology == expected_topo
        assert list(res.predictedRoles) == perm, (
            f"{expected_topo.name}: predicted={list(res.predictedRoles)} expected={perm}"
        )
        assert res.lrConfident is True
        assert res.snrLr > 10.0
        if expect_arm_lr:
            assert res.armLrConfident is True
            assert res.snrUa > 10.0


# ---------------------------------------------------------------------------
# 4. LiveSwapMonitor (evaluateIfDue, yFloorM forwarding, swaps, R_z(180) suppression)
# ---------------------------------------------------------------------------


def _feed_live_swap_monitor(
    mon: LiveSwapMonitor,
    d: dict[str, Any],
    perm9: list[int],
) -> None:
    n = d["n"]
    t_sec = d["t_sec"]
    h_pos = d["h_pos"]
    h_rot = d["h_rot"]
    has_l = d["has_l"]
    has_r = d["has_r"]
    lh_pos = d["lh_pos"]
    rh_pos = d["rh_pos"]
    imu_q = d["imu_q"]
    imu_a = d["imu_a"]
    imu_fresh = d["imu_fresh"]

    for i in range(n):
        cm = 0
        for s in range(9):
            if imu_fresh[i, perm9[s]]:
                cm |= 1 << s
        mon.ingestSample(
            tSec=float(t_sec[i]),
            phX=float(h_pos[i * 3]),
            phY=float(h_pos[i * 3 + 1]),
            phZ=float(h_pos[i * 3 + 2]),
            qhX=float(h_rot[i * 4]),
            qhY=float(h_rot[i * 4 + 1]),
            qhZ=float(h_rot[i * 4 + 2]),
            qhW=float(h_rot[i * 4 + 3]),
            connMask=cm,
            freshMask=cm,
            qRaw36=imu_q[i, perm9, :].reshape(36),
            aRaw27=imu_a[i, perm9, :].reshape(27),
            hasHandL=bool(has_l[i]),
            lhX=float(lh_pos[i * 3]),
            lhY=float(lh_pos[i * 3 + 1]),
            lhZ=float(lh_pos[i * 3 + 2]),
            hasHandR=bool(has_r[i]),
            rhX=float(rh_pos[i * 3]),
            rhY=float(rh_pos[i * 3 + 1]),
            rhZ=float(rh_pos[i * 3 + 2]),
        )


def test_live_swap_monitor_eval_yfloor_and_rz180_suppression(
    capture_044516_sub4: dict[str, Any],
) -> None:
    d = capture_044516_sub4
    t_end = float(d["t_sec"][-1])

    # 1. Clean assignment -> zero alerts + yFloorM forwarding check
    mon_clean = LiveSwapMonitor()
    _feed_live_swap_monitor(mon_clean, d, list(range(9)))
    assert mon_clean.sampleCount > 400
    assert mon_clean.motionSampleCount > 400
    alert_clean = mon_clean.evaluateIfDue(
        nowS=t_end,
        minEvalIntervalS=0.0,
        minMotionFrames=200,
        yFloorM=0.0,
    )
    assert alert_clean is None
    assert mon_clean.hasAllocatedWorkspace() is True
    # Verify yFloorM change triggers re-evaluation and remains clean
    alert_floor = mon_clean.evaluateIfDue(
        nowS=t_end + 1.0,
        minEvalIntervalS=0.0,
        minMotionFrames=200,
        yFloorM=0.15,
    )
    assert alert_floor is None
    mon_clean.releaseWorkspace()
    assert mon_clean.hasAllocatedWorkspace() is False

    # 2. Swapped L_UPPER_LEG <-> R_UPPER_LEG -> deterministic detection
    mon_lr = LiveSwapMonitor()
    _feed_live_swap_monitor(mon_lr, d, [0, 1, 2, 4, 3, 5, 6, 7, 8])
    alert_lr = mon_lr.evaluateIfDue(
        nowS=t_end,
        minEvalIntervalS=0.0,
        minMotionFrames=200,
        yFloorM=0.0,
    )
    assert alert_lr is not None and alert_lr.primary is not None
    assert {alert_lr.primary.roleA, alert_lr.primary.roleB} == {3, 4}
    mon_lr.releaseWorkspace()
    assert mon_lr.hasAllocatedWorkspace() is False

    # 3. Swapped HIP <-> CHEST -> deterministic detection
    mon_hc = LiveSwapMonitor()
    _feed_live_swap_monitor(mon_hc, d, [2, 1, 0, 3, 4, 5, 6, 7, 8])
    alert_hc = mon_hc.evaluateIfDue(
        nowS=t_end,
        minEvalIntervalS=0.0,
        minMotionFrames=200,
        yFloorM=0.0,
    )
    assert alert_hc is not None and alert_hc.primary is not None
    assert {alert_hc.primary.roleA, alert_hc.primary.roleB} == {0, 2}
    mon_hc.releaseWorkspace()

    # 4. R_z(180) accel-polarity quarantine on a core tracker suppresses false alerts
    rig = create_calib_rig(
        init_offsets=raw_default_offsets(),
        include_hands=True,
        hands_have_rot=True,
        assigned_imus=True,
    )
    rig.imus[3].accelPolarityTrusted = False
    mon_q = LiveSwapMonitor()
    perm_sw = [0, 1, 2, 4, 3, 5, 6, 7, 8]
    n = d["n"]
    t_sec = d["t_sec"]
    h_pos = d["h_pos"]
    h_rot = d["h_rot"]
    has_l = d["has_l"]
    has_r = d["has_r"]
    lh_pos = d["lh_pos"]
    rh_pos = d["rh_pos"]
    imu_q = d["imu_q"]
    imu_a = d["imu_a"]
    imu_fresh = d["imu_fresh"]

    for i in range(0, n, 2):
        now_ns = int(1_000_000_000 + t_sec[i] * 1e9)
        _set_tracker_pose(
            rig.head,
            float(h_pos[i * 3]),
            float(h_pos[i * 3 + 1]),
            float(h_pos[i * 3 + 2]),
            float(h_rot[i * 4 + 3]),
            float(h_rot[i * 4]),
            float(h_rot[i * 4 + 1]),
            float(h_rot[i * 4 + 2]),
            True,
            0.0,
            now_ns,
        )
        if rig.l_hand is not None:
            _set_tracker_pose(
                rig.l_hand,
                float(lh_pos[i * 3]),
                float(lh_pos[i * 3 + 1]),
                float(lh_pos[i * 3 + 2]),
                1.0,
                0.0,
                0.0,
                0.0,
                bool(has_l[i]),
                0.0,
                now_ns,
            )
        if rig.r_hand is not None:
            _set_tracker_pose(
                rig.r_hand,
                float(rh_pos[i * 3]),
                float(rh_pos[i * 3 + 1]),
                float(rh_pos[i * 3 + 2]),
                1.0,
                0.0,
                0.0,
                0.0,
                bool(has_r[i]),
                0.0,
                now_ns,
            )
        for s in range(9):
            src = perm_sw[s]
            q = imu_q[i, src]
            a = imu_a[i, src]
            # Apply R_z(180) polarity inversion (-ax, -ay, +az) on quarantined slot 3
            ax = float(-a[0]) if s == 3 else float(a[0])
            ay = float(-a[1]) if s == 3 else float(a[1])
            az = float(a[2])
            _set_imu_tracker(
                rig.imus[s],
                float(q[3]),
                float(q[0]),
                float(q[1]),
                float(q[2]),
                ax,
                ay,
                az,
                bool(imu_fresh[i, src]),
                0.0,
                now_ns,
            )
        mon_q.ingestFromSkeleton(rig.skel, nowNs=now_ns)

    alert_q = mon_q.evaluateIfDue(
        nowS=t_end,
        minEvalIntervalS=0.0,
        minMotionFrames=200,
        yFloorM=0.0,
    )
    assert alert_q is None
    mon_q.releaseWorkspace()


# ---------------------------------------------------------------------------
# 5. Clean Start / Shutdown RSS & Zero-Zombie-Process Check
# ---------------------------------------------------------------------------


def test_rss_retention_and_zero_zombie_children(
    calib_eval_report: dict[str, Any],
) -> None:
    assert calib_eval_report["heap_ballast_pass"] is True
    hb = calib_eval_report["heap_ballast_check"]
    assert hb["pass"] is True
    assert hb["exit_code"] == 0
    assert hb["timed_out"] is False
    assert hb["oom_detected"] is False

    timing = calib_eval_report["timing_s"]
    assert timing["zombie_children"] == 0
    assert timing["total_s"] > 0.0

    gc.collect()
    assert verify_no_zombie_children() == 0
    assert psutil.Process().children(recursive=True) == []


# ---------------------------------------------------------------------------
# 6. Track A & Package Hygiene (pure ASCII, zero forbidden scratch literals)
# ---------------------------------------------------------------------------


def test_track_a_and_package_hygiene_ascii_and_no_scratch_paths() -> None:
    pkg_root = Path(shark_py.__file__).resolve().parent
    track_a_rel = [
        Path("shark") / "ik_capture_buffer.py",
        Path("shark") / "blind_tracker_auto_id.py",
        Path("shark") / "live_swap_monitor.py",
        Path("shark") / "calib_mounting.py",
        Path("shark") / "calib_proportions.py",
        Path("shark") / "calib_first_time_setup.py",
        Path("io") / "calib_eval.py",
        Path("tests") / "test_batch_calib_parity.py",
    ]
    for rel in track_a_rel:
        assert (pkg_root / rel).is_file(), f"Missing Track A file: {rel}"

    forbidden_token = "to_" + "delete"
    py_files = sorted(pkg_root.rglob("*.py"))
    assert len(py_files) >= len(track_a_rel)
    for py_file in py_files:
        raw = py_file.read_bytes()
        non_ascii = [idx for idx, byte in enumerate(raw) if byte > 127]
        assert not non_ascii, f"Non-ASCII bytes in {py_file}: offsets={non_ascii[:5]}"
        text = raw.decode("ascii").lower()
        assert forbidden_token not in text, f"Forbidden scratch token found in {py_file}"
