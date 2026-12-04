"""Batch calibration parity, unit, RSS/lifecycle, and hygiene pytest suite (Track A)."""
from __future__ import annotations

import gc, json, math, os, sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "TORCH_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import psutil
import pytest

import shark_py
from shark_py.io.calib_eval import (
    _set_imu_tracker, _set_tracker_pose, create_calib_rig, raw_default_offsets,
    run_calib_eval, verify_no_zombie_children,
)
from shark_py.io.slimebin_feeder import (
    HR_FLAG_HMD_CONN, HR_FLAG_IMU_CONN_BASE, HR_FLAG_L_HAND_CONN,
    HR_FLAG_PAUSE_TRACKING, HR_FLAG_R_HAND_CONN, load_slimebin,
)
from shark_py.shark.blind_tracker_auto_id import BlindTrackerAutoId, EvalWorkspace, Topology
from shark_py.shark.ik_capture_buffer import (
    HandFallbackCache, IkCaptureBuffer, IkSkeletonCaptureHelper, resolve_controller_tracker,
)
from shark_py.shark.live_swap_monitor import LiveSwapMonitor
from shark_py.shark.session_shift_detector import SessionShiftDetector
from shark_py.slimevr.tracker import Tracker, TrackerDataType, TrackerPosition, TrackerStatus

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_GOLDEN_JSON = _REPO_ROOT / "etalon" / "baseline_shark_v1_calib.json"
_DEFAULT_SESSIONS_DIR = _REPO_ROOT / "sessions_highrate"
_ARM_BONE_TOL_CM, _CORE_BONE_TOL_CM, _ANGLE_TOL_DEG = 0.03, 0.005, 0.01
_ARM_KEYS = ("upper_arm", "lower_arm")


def _resolve_env_path(env_key: str, default: Path) -> Path:
    ov = os.environ.get(env_key, "").strip()
    return Path(ov) if ov else default

def _assert_close_fields(p: dict[str, Any], g: dict[str, Any], fields: Sequence[str], tol: float, ctx: str) -> None:
    for f in fields:
        assert abs(p[f] - g[f]) <= tol, f"{ctx}.{f}: py={p[f]} gold={g[f]}"

def _assert_bones_close(p_map: dict[str, float], g_map: dict[str, float], arm_tol: float, core_tol: float, ctx: str) -> None:
    assert set(p_map.keys()) == set(g_map.keys())
    for k, gv in g_map.items():
        assert abs(p_map[k] - gv) <= (arm_tol if k in _ARM_KEYS else core_tol), f"{ctx}.{k}: py={p_map[k]} gold={gv}"

def _assert_summary_map(p_map: dict[str, dict[str, Any]], g_map: dict[str, dict[str, Any]], arm_cv_tol: float, ctx: str) -> None:
    assert set(p_map.keys()) == set(g_map.keys())
    for k, gs in g_map.items():
        ps, is_arm = p_map[k], (k in _ARM_KEYS)
        assert ps["n"] == gs["n"]
        _assert_close_fields(ps, gs, ("mu", "sigma", "p95", "max"), 0.02 if is_arm else 0.002, f"{ctx}.{k}")
        assert abs(ps["cv_pct"] - gs["cv_pct"]) <= (arm_cv_tol if is_arm else 0.005), f"{ctx}.{k}.cv_pct"

@pytest.fixture(scope="session")
def calib_golden() -> dict[str, Any]:
    path = _resolve_env_path("SHARK_CALIB_GOLDEN_JSON", _DEFAULT_GOLDEN_JSON)
    if not path.is_file():
        pytest.skip(f"Golden JSON not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))

@pytest.fixture(scope="session")
def calib_eval_report() -> dict[str, Any]:
    sdir = _resolve_env_path("SHARK_SESSIONS_DIR", _DEFAULT_SESSIONS_DIR)
    if not sdir.is_dir():
        pytest.skip(f"Sessions directory not found: {sdir}")
    report = run_calib_eval(sdir, parallel=True, rss_check=True)
    gc.collect()
    return report

@pytest.fixture(scope="session")
def capture_044516_sub4() -> dict[str, Any]:
    """Load 10.9..87.8 s of 044516 subsampled 4x with canonical [w,x,y,z] quats."""
    sb = _resolve_env_path("SHARK_SESSIONS_DIR", _DEFAULT_SESSIONS_DIR) / "rec_2026-11-29_044516.slimebin"
    if not sb.is_file():
        pytest.skip(f"Recording not found: {sb}")
    with load_slimebin(sb) as rec:
        t_all = (rec.records["nano_time"].astype(np.int64) - int(rec.records["nano_time"][0])) * 1e-9
        idxs = np.flatnonzero((t_all >= 10.9) & (t_all <= 87.8))[::4]
        fl = rec.records["flags"][idxs]
        # Convert raw slimebin [x,y,z,w] quaternions to canonical [w,x,y,z] at I/O boundary.
        return {
            "n": int(idxs.size),
            "t_sec": np.ascontiguousarray(t_all[idxs] - t_all[idxs[0]], dtype=np.float64),
            "h_pos": np.ascontiguousarray(rec.records["native"][idxs, 0]["pos"].astype(np.float64)),
            "h_rot": np.ascontiguousarray(rec.records["native"][idxs, 0]["rot"].astype(np.float64)[..., [3, 0, 1, 2]]),
            "has_l": np.ascontiguousarray((fl & HR_FLAG_L_HAND_CONN) != 0, dtype=np.bool_),
            "has_r": np.ascontiguousarray((fl & HR_FLAG_R_HAND_CONN) != 0, dtype=np.bool_),
            "lh_pos": np.ascontiguousarray(rec.records["native"][idxs, 1]["pos"].astype(np.float64)),
            "rh_pos": np.ascontiguousarray(rec.records["native"][idxs, 2]["pos"].astype(np.float64)),
            "imu_q": np.ascontiguousarray(rec.records["imu"][idxs, :9]["raw_rot"].astype(np.float64)[..., [3, 0, 1, 2]]),
            "imu_a": np.ascontiguousarray(rec.records["imu"][idxs, :9]["lin_acc"].astype(np.float64)),
            "imu_fresh": np.ascontiguousarray(
                np.column_stack([(fl & (HR_FLAG_IMU_CONN_BASE << k)) != 0 for k in range(9)]), dtype=np.bool_
            ),
        }


# 1. Full calib_eval parity vs Kotlin 0b6adc1a4 golden
def test_calib_eval_top_level_and_repeatability_parity(calib_golden: dict[str, Any], calib_eval_report: dict[str, Any]) -> None:
    p, g = calib_eval_report, calib_golden
    assert p["schema_version"] == g["schema_version"]
    assert (p["n_real_slices_total"], p["n_real_slices_ok"], p["real_false_accepts"], p["real_false_rejects"]) == (19, 19, 0, 0)
    assert (p["n_synth_statures"], p["n_synth_pass"]) == (15, 15)
    assert abs(p["cv_prop_max_pct"] - g["cv_prop_max_pct"]) <= 0.002
    assert abs(p["cv_prop_mean_pct"] - g["cv_prop_mean_pct"]) <= 0.005
    _assert_summary_map(p["clean_repeatability"], g["clean_repeatability"], 0.05, "clean_repeatability")


def test_calib_eval_real_slices_19_parity(calib_golden: dict[str, Any], calib_eval_report: dict[str, Any]) -> None:
    g_slices, p_slices = calib_golden["real_slices"], calib_eval_report["real_slices"]
    assert len(p_slices) == len(g_slices) == 19
    eq_keys = ("label", "file", "expect_ok", "clean_group", "fed_frames", "ok", "floor_mismatch_detected", "arms_solved", "mounting_applied", "mounting_total")
    scalar_keys = ("eye_height_cm", "estimated_full_height_cm", "estimated_floor_offset_cm", "user_height_from_config_cm", "foot_y_cm", "left_foot_y_cm", "right_foot_y_cm", "floor_closure_err_cm")
    for g, p in zip(g_slices, p_slices):
        lbl = g["label"]
        for k in eq_keys:
            assert p[k] == g[k], f"{lbl}.{k}: py={p[k]} gold={g[k]}"
        if not g["ok"]:
            assert p["message"] == g["message"], f"{lbl}: rejection message mismatch"
            continue
        assert p["applied_to_skeleton"] is g["applied_to_skeleton"]
        _assert_close_fields(p, g, scalar_keys, _CORE_BONE_TOL_CM, lbl)
        assert abs(p["arm_rms_cm"] - g["arm_rms_cm"]) <= 0.02, f"{lbl}.arm_rms_cm"
        _assert_bones_close(p["bones_cm"], g["bones_cm"], _ARM_BONE_TOL_CM, _CORE_BONE_TOL_CM, f"{lbl}.bones_cm")


def test_calib_eval_synth_statures_15_parity(calib_golden: dict[str, Any], calib_eval_report: dict[str, Any]) -> None:
    g_cases, p_cases = calib_golden["synth_cases"], calib_eval_report["synth_cases"]
    assert len(p_cases) == len(g_cases) == 15
    scalar_keys = ("eye_height_cm", "eye_err_cm", "floor_offset_err_cm", "user_height_from_config_cm", "foot_y_cm", "left_foot_y_cm", "right_foot_y_cm", "floor_closure_err_cm")
    for g, p in zip(g_cases, p_cases):
        lbl = g["label"]
        assert p["label"] == lbl and p["ok"] is g["ok"] is True and p["arms_solved"] is g["arms_solved"] is True
        assert p["mounting_applied"] == g["mounting_applied"] == 9
        _assert_close_fields(p, g, scalar_keys, _CORE_BONE_TOL_CM, lbl)
        _assert_bones_close(p["bones_cm"], g["bones_cm"], _ARM_BONE_TOL_CM, _CORE_BONE_TOL_CM, f"{lbl}.bones_cm")
        _assert_bones_close(p["bone_err_cm"], g["bone_err_cm"], _ARM_BONE_TOL_CM, _CORE_BONE_TOL_CM, f"{lbl}.bone_err_cm")
    _assert_close_fields(
        calib_eval_report["synth_foot_closure_cm"], calib_golden["synth_foot_closure_cm"],
        ("n", "mu", "sigma", "p95", "max", "cv_pct"), 0.002, "synth_foot_closure_cm",
    )
    _assert_summary_map(calib_eval_report["synth_bone_err_cm"], calib_golden["synth_bone_err_cm"], 0.25, "synth_bone_err_cm")


def test_calib_eval_arm_ctrl_vs_optical_parity(calib_golden: dict[str, Any], calib_eval_report: dict[str, Any]) -> None:
    g_arm, p_arm = calib_golden["arm_ctrl_vs_optical"], calib_eval_report["arm_ctrl_vs_optical"]
    assert p_arm["shallow_rejected"] is g_arm["shallow_rejected"] is True
    assert abs(p_arm["max_arm_jump_cm"] - g_arm["max_arm_jump_cm"]) <= 0.005
    for var in ("ctrl", "opt_norot", "opt_smooth"):
        gv, pv = g_arm[var], p_arm[var]
        assert pv["ok"] is gv["ok"] is True and pv["arms_solved"] is gv["arms_solved"] is True
        assert pv["mounting_applied"] == gv["mounting_applied"] == 9
        _assert_close_fields(pv, gv, ("eye_height_cm", "eye_err_cm", "floor_offset_err_cm", "foot_y_cm", "floor_closure_err_cm"), _CORE_BONE_TOL_CM, f"arm.{var}")
        _assert_bones_close(pv["bones_cm"], gv["bones_cm"], 0.005, _CORE_BONE_TOL_CM, f"arm.{var}.bones_cm")


def test_calib_eval_continuous_mount_120851_parity(calib_golden: dict[str, Any], calib_eval_report: dict[str, Any]) -> None:
    g_m, p_m = calib_golden["continuous_mount_120851"], calib_eval_report["continuous_mount_120851"]
    assert (p_m["label"], p_m["fed_frames"], p_m["applied_count"]) == (g_m["label"], g_m["fed_frames"], 9)
    assert p_m["valid"] is g_m["valid"] is True and p_m["stand_locked"] is g_m["stand_locked"] is True
    _assert_close_fields(p_m, g_m, ("chest_err_55s_deg", "mae_deg", "max_deg"), _ANGLE_TOL_DEG, "continuous_mount_120851")


def test_calib_eval_first_time_setup_044516_parity(calib_golden: dict[str, Any], calib_eval_report: dict[str, Any]) -> None:
    g_f, p_f = calib_golden["first_time_setup_044516"], calib_eval_report["first_time_setup_044516"]
    for k in ("label", "fed_frames", "state", "ok", "mounting_applied", "mounting_total", "strap_warm_ready", "strap_warm_total", "post_est_n_green"):
        assert p_f[k] == g_f[k]
    assert (p_f["state"], p_f["mounting_applied"], p_f["strap_warm_ready"], p_f["post_est_n_green"]) == ("SOLVED", 9, 8, 8)
    _assert_close_fields(
        p_f, g_f,
        ("eye_height_cm", "estimated_full_height_cm", "user_height_from_config_cm", "foot_y_cm", "left_foot_y_cm", "right_foot_y_cm", "floor_closure_err_cm"),
        _CORE_BONE_TOL_CM, "first_time_setup_044516",
    )
    _assert_bones_close(p_f["bones_cm"], g_f["bones_cm"], 0.01, _CORE_BONE_TOL_CM, "first_time_setup_044516.bones_cm")


# 2. IkCaptureBuffer, IkSkeletonCaptureHelper, HandFallbackCache
def test_ik_capture_buffer_lifecycle_and_hand_fallback() -> None:
    assert IkCaptureBuffer().max_frames == 24_000
    buf = IkCaptureBuffer(k_slots=9, use_bitmasks=True, track_fresh_mask=True, include_hand_rot_and_reset=True, initial_cap=8, max_frames=16)
    buf.ensure_allocated()
    q_id, a_9 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), np.zeros((9, 3), dtype=np.float64)
    q_9 = np.tile(q_id, (9, 1))
    for i in range(16):
        buf.append_frame(
            i * 0.005, np.array([float(i), 1.6, -float(i)]), q_id, q_9, a_9,
            conn_mask=0x1FF, fresh_mask=0x1FF, has_l=True, hand_pos_l=np.array([-0.2, 1.1, -0.3]),
            has_rot_l=True, hand_rot_l=q_id, need_rst_l=False,
        )
    assert buf.count == 16 and not buf.ensure_capacity(17)
    assert buf.compact_half_in_place() == 8 and buf.count == 8
    np.testing.assert_allclose(buf.t_sec[:8], np.arange(0, 16, 2, dtype=np.float64) * 0.005, atol=1e-12)
    np.testing.assert_allclose(buf.hmd_pos[:8, 0], np.arange(0, 16, 2, dtype=np.float64), atol=1e-6)

    helper = IkSkeletonCaptureHelper(initial_max_trackers=9)
    dt0 = helper.min_sample_interval_ns
    assert helper.double_sample_interval() == dt0 * 2 and helper.double_sample_interval() == dt0 * 4
    helper.reset_timing()
    assert helper.min_sample_interval_ns == dt0

    # L/R anti-aliasing: one controller must never resolve to both hands.
    ctrl = Tracker(
        name="generic_left_controller", position=TrackerPosition.LEFT_CONTROLLER, has_rot=True,
        has_pos=True, status=TrackerStatus.OK, is_internal=False, data_type=TrackerDataType.ROTATION,
    )
    ctrl.set_pos(-0.2, 1.0, -0.3)
    ctrl.set_raw_rot(1.0, 0.0, 0.0, 0.0)
    skel_ov = SimpleNamespace(l_hand_tracker=None, r_hand_tracker=None, fallback_trackers_override=[ctrl])
    skel_all = SimpleNamespace(l_hand_tracker=None, r_hand_tracker=None, all_trackers=[ctrl])
    assert resolve_controller_tracker(skel_ov, True) is ctrl
    assert resolve_controller_tracker(skel_ov, False, exclude=ctrl) is None
    cache = HandFallbackCache()
    for skel, now_ns in ((skel_ov, 1_000_000_000), (skel_all, 2_000_000_000)):
        cache.resolve(skel, now_ns)
        assert cache.resolved_l is ctrl and cache.resolved_r is None
        cache.clear()
        assert cache.resolved_l is None and cache.resolved_r is None

    buf.release()
    assert buf.count == 0 and buf.t_sec is None


# 3. BlindTrackerAutoId (6T / 7T / 9T + EvalWorkspace reuse)
def test_blind_tracker_auto_id_6t_7t_9t_and_workspace(capture_044516_sub4: dict[str, Any]) -> None:
    assert BlindTrackerAutoId.MAX_SUBSAMPLED_FRAMES == 6_000
    d, n, ws = capture_044516_sub4, capture_044516_sub4["n"], EvalWorkspace()
    for topo, perm, expect_arm in (
        (Topology.T6, [2, 0, 5, 3, 6, 4], False),
        (Topology.T7, [1, 2, 0, 4, 3, 6, 5], False),
        (Topology.T9, [2, 1, 0, 4, 3, 6, 5, 8, 7], True),
    ):
        res = BlindTrackerAutoId.solveFromCapture(
            n=n, k=len(perm), tSec=d["t_sec"], ph=d["h_pos"].reshape(-1), hmdRot=d["h_rot"].reshape(-1),
            qBlind=np.ascontiguousarray(d["imu_q"][:, perm, :]).reshape(-1),
            aBlind=np.ascontiguousarray(d["imu_a"][:, perm, :]).reshape(-1),
            freshBlind=np.ascontiguousarray(d["imu_fresh"][:, perm]).reshape(-1),
            hasHandL=d["has_l"], handPosL=d["lh_pos"].reshape(-1),
            hasHandR=d["has_r"], handPosR=d["rh_pos"].reshape(-1), yFloorM=0.0, workspace=ws,
        )
        assert res.ok is True and res.topology == topo and list(res.predictedRoles) == perm
        assert res.lrConfident is True and res.snrLr > 10.0
        if expect_arm:
            assert res.armLrConfident is True and res.snrUa > 10.0


# 4. LiveSwapMonitor (clean, yFloorM, L/R & HIP/CHEST swaps, R_z(180) quarantine)
def _feed_live_swap(mon: LiveSwapMonitor, d: dict[str, Any], perm9: Sequence[int]) -> None:
    t_s, hp, hr, hl, hr_f, lhp, rhp, iq, ia, ifr = (
        d["t_sec"], d["h_pos"], d["h_rot"], d["has_l"], d["has_r"],
        d["lh_pos"], d["rh_pos"], d["imu_q"], d["imu_a"], d["imu_fresh"],
    )
    for i in range(d["n"]):
        cm = sum((1 << s) for s in range(9) if ifr[i, perm9[s]])
        mon.ingestSample(
            float(t_s[i]), hp[i], hr[i], cm, cm, iq[i, perm9].reshape(36), ia[i, perm9].reshape(27),
            bool(hl[i]), lhp[i], bool(hr_f[i]), rhp[i],
        )


def test_live_swap_monitor_eval_yfloor_and_rz180_suppression(capture_044516_sub4: dict[str, Any]) -> None:
    d, t_end = capture_044516_sub4, float(capture_044516_sub4["t_sec"][-1])

    mon_clean = LiveSwapMonitor()
    _feed_live_swap(mon_clean, d, list(range(9)))
    assert mon_clean.sampleCount > 400 and mon_clean.motionSampleCount > 400
    assert mon_clean.evaluateIfDue(nowS=t_end, minEvalIntervalS=0.0, minMotionFrames=200, yFloorM=0.0) is None
    assert mon_clean.hasAllocatedWorkspace() is True
    assert mon_clean.evaluateIfDue(nowS=t_end + 1.0, minEvalIntervalS=0.0, minMotionFrames=200, yFloorM=0.15) is None
    mon_clean.releaseWorkspace()
    assert mon_clean.hasAllocatedWorkspace() is False

    for perm, expected_pair in (([0, 1, 2, 4, 3, 5, 6, 7, 8], {3, 4}), ([2, 1, 0, 3, 4, 5, 6, 7, 8], {0, 2})):
        mon = LiveSwapMonitor()
        _feed_live_swap(mon, d, perm)
        al = mon.evaluateIfDue(nowS=t_end, minEvalIntervalS=0.0, minMotionFrames=200, yFloorM=0.0)
        assert al is not None and al.primary is not None and {al.primary.roleA, al.primary.roleB} == expected_pair
        mon.releaseWorkspace()
        assert mon.hasAllocatedWorkspace() is False

    # R_z(180) accel-polarity quarantine on core tracker suppresses false alerts.
    rig = create_calib_rig(raw_default_offsets(), include_hands=True, hands_have_rot=True, assigned_imus=True)
    rig.imus[3].accel_polarity_trusted = False
    mon_q, perm_sw = LiveSwapMonitor(), [0, 1, 2, 4, 3, 5, 6, 7, 8]
    for i in range(0, d["n"], 2):
        ns = int(1_000_000_000 + d["t_sec"][i] * 1e9)
        _set_tracker_pose(rig.head, *d["h_pos"][i], *d["h_rot"][i], True, 0.0, ns)
        for ht, hp, hf in ((rig.l_hand, d["lh_pos"][i], d["has_l"][i]), (rig.r_hand, d["rh_pos"][i], d["has_r"][i])):
            if ht is not None:
                _set_tracker_pose(ht, *hp, 1.0, 0.0, 0.0, 0.0, bool(hf), 0.0, ns)
        for s in range(9):
            src = perm_sw[s]
            a = d["imu_a"][i, src]
            ax, ay, az = (-float(a[0]), -float(a[1]), float(a[2])) if s == 3 else (float(a[0]), float(a[1]), float(a[2]))
            _set_imu_tracker(rig.imus[s], *d["imu_q"][i, src], ax, ay, az, bool(d["imu_fresh"][i, src]), 0.0, ns)
        mon_q.ingestFromSkeleton(rig.skel, nowNs=ns)
    assert mon_q.evaluateIfDue(nowS=t_end, minEvalIntervalS=0.0, minMotionFrames=200, yFloorM=0.0) is None
    mon_q.releaseWorkspace()

# 5. SessionShiftDetector (real 023041 negative + Phase-1/2 parity + reset hooks)
def _run_ssd_synth(n_frames: int, yaw_offs: Sequence[float], spin_s: float | None = None, spin_deg: float = 0.0) -> SessionShiftDetector:
    det, t = SessionShiftDetector(16.0, 20.0), 0.0
    for _ in range(n_frames):
        hp = (0.0, float(np.float32(1.65 + 0.02 * math.sin(2.0 * math.pi * 1.8 * t))), float(np.float32(-0.75 * t)))
        ph, br = 2.0 * math.pi * 1.1 * t, []
        for k in range(7):
            p = 0.08 * math.sin(ph) if k < 3 else (0.45 * math.sin(ph) if k in (3, 5) else -0.45 * math.sin(ph))
            od = yaw_offs[k] + (spin_deg if (spin_s is not None and t >= spin_s and k in (3, 5)) else 0.0)
            sx, cx, sy, cy = math.sin(0.5 * p), math.cos(0.5 * p), math.sin(0.5 * math.radians(od)), math.cos(0.5 * math.radians(od))
            br.extend((float(np.float32(sx * cy)), float(np.float32(cx * sy)), float(np.float32(sx * sy)), float(np.float32(cx * cy))))
        det.ingestSample(t, hp, (0.0, 0.0, 0.0, 1.0), True, br, (True,) * 7, True, 0.0, (0.0,) * 7, False, False)
        t += 0.02
    return det

def test_session_shift_detector_parity_and_hooks() -> None:
    sb = _resolve_env_path("SHARK_SESSIONS_DIR", _DEFAULT_SESSIONS_DIR) / "rec_2026-11-30_023041.slimebin"
    if sb.is_file():
        with load_slimebin(sb, use_memmap=True, run_prescan=False) as rec:
            sub = rec.records[:6000]
            ts = (sub["nano_time"].astype(np.int64) - int(sub["nano_time"][0])) * 1e-9
            det_r = SessionShiftDetector(16.0, 20.0)
            for j in range(len(sub)):
                fl = int(sub["flags"][j])
                bv = [bool((fl >> (HR_FLAG_IMU_CONN_BASE + k)) & 1) for k in range(7)]
                det_r.ingestSample(
                    float(ts[j]), sub["native"]["pos"][j, 0], sub["native"]["rot"][j, 0], bool(fl & HR_FLAG_HMD_CONN),
                    sub["imu"]["adj_rot"][j, :7].reshape(-1), bv, bv[1], float(sub["native"]["age_ms"][j, 0]),
                    sub["imu"]["age_ms"][j, :7], bool(fl & HR_FLAG_PAUSE_TRACKING), False,
                )
            sr = det_r.evaluateWindowNow()
            assert sr.shiftDetected is False and sr.maxShiftDeg < 16.0
    s_clean = _run_ssd_synth(1250, [0.0] * 7).evaluateWindowNow()
    assert s_clean.locoFound is True and s_clean.shiftDetected is False and s_clean.maxShiftDeg < 1e-6
    det_p1 = _run_ssd_synth(1250, [24.0, 0.0, 24.0, 24.0, 0.0, 24.0, 0.0])
    s1 = det_p1.evaluateWindowNow()
    assert s1.shiftDetected is True and s1.dominantCue == "tor_walk" and abs(s1.maxShiftDeg - 24.0337) <= 1e-3
    det_p2 = _run_ssd_synth(2250, [0.0] * 7, spin_s=22.0, spin_deg=52.0)
    s2 = det_p2.evaluateWindowNow()
    assert s2.shiftDetected is True and s2.dominantCue == "loc_hinge" and abs(s2.maxShiftDeg - 48.8357) <= 1e-3
    det_p1.dismiss()
    assert det_p1.dismissed is True and det_p1.shiftDetected is False
    det_p1.on_full_reset()
    assert det_p1.dismissed is False and det_p1.evaluated is False and det_p1.shiftDetected is False
    det_p2.on_mounting_reset()
    assert det_p2.evaluated is False and det_p2.shiftDetected is False

# 6. RSS Retention, Zero-Zombie-Process, & Package Hygiene
def test_rss_retention_and_zero_zombie_children(calib_eval_report: dict[str, Any]) -> None:
    assert calib_eval_report["heap_ballast_pass"] is True
    hb = calib_eval_report["heap_ballast_check"]
    assert hb["pass"] is True and hb["exit_code"] == 0 and hb["timed_out"] is False and hb["oom_detected"] is False
    assert calib_eval_report["timing_s"]["zombie_children"] == 0 and calib_eval_report["timing_s"]["total_s"] > 0.0
    gc.collect()
    assert verify_no_zombie_children() == 0 and psutil.Process().children(recursive=True) == []

def test_track_a_and_package_hygiene_ascii_and_lazy_torch() -> None:
    pkg_root = Path(shark_py.__file__).resolve().parent
    required = (
        "shark/ik_capture_buffer.py", "shark/blind_tracker_auto_id.py", "shark/live_swap_monitor.py",
        "shark/session_shift_detector.py", "shark/calib_mounting.py", "shark/calib_proportions.py",
        "shark/calib_first_time_setup.py", "io/calib_eval.py", "tests/test_batch_calib_parity.py",
    )
    for rel in required:
        assert (pkg_root / rel).is_file(), f"Missing Track A file: {rel}"
    forbidden = "to_" + "delete"
    for py_file in sorted(pkg_root.rglob("*.py")):
        raw = py_file.read_bytes()
        assert not [b for b in raw if b > 127], f"Non-ASCII byte in {py_file}"
        if any(part in ("shark", "slimevr", "io") for part in py_file.relative_to(pkg_root).parts):
            assert forbidden not in raw.decode("ascii").lower(), f"Forbidden scratch token in {py_file}"
    assert "torch" not in sys.modules
