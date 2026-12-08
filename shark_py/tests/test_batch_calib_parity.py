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

pytestmark = [pytest.mark.slow, pytest.mark.tier2]

import shark_py
from shark_py.io.calib_eval import (
    CLEAN_REPEATABILITY_KEYS, SYNTH_BONE_ERR_KEYS, _resolve_sessions_dir,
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
_DEFAULT_SESSIONS_DIR = _REPO_ROOT / "sessions_highrate"


def _resolve_sessions_path() -> Path | None:
    ov = os.environ.get("SHARK_SESSIONS_DIR", "").strip()
    if ov:
        p = Path(ov)
        return p if p.is_dir() else None
    if _DEFAULT_SESSIONS_DIR.is_dir():
        return _DEFAULT_SESSIONS_DIR
    return _resolve_sessions_dir("")


def _assert_not_railed(bones_cm: dict[str, float], ctx: str) -> None:
    assert 38.2 <= bones_cm["torso"] <= 73.8, f"{ctx} torso railed: {bones_cm['torso']}"
    assert 32.2 <= bones_cm["upper_leg"] <= 53.8, f"{ctx} upper_leg railed: {bones_cm['upper_leg']}"
    assert 36.2 <= bones_cm["lower_leg"] <= 61.8, f"{ctx} lower_leg railed: {bones_cm['lower_leg']}"
    assert 18.2 <= bones_cm["hips_width"] <= 33.8, f"{ctx} hips_width railed: {bones_cm['hips_width']}"


@pytest.fixture(scope="session")
def calib_eval_report() -> dict[str, Any]:
    sdir = _resolve_sessions_path()
    if sdir is None or not sdir.is_dir():
        pytest.skip("Sessions directory not found")
    report = run_calib_eval(sdir, parallel=not bool(os.environ.get("PYTEST_XDIST_WORKER")), rss_check=True)
    gc.collect()
    return report

@pytest.fixture(scope="session")
def capture_044516_sub4() -> dict[str, Any]:
    """Load 10.9..87.8 s of 044516 subsampled 4x with canonical [w,x,y,z] quats."""
    sdir = _resolve_sessions_path()
    sb = (sdir / "rec_2026-11-29_044516.slimebin") if sdir is not None else Path("__missing__")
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


# 1. Full calib_eval Wave 3 Unified SysID contract & continuous accuracy invariants
def test_calib_eval_top_level_and_repeatability_parity(calib_eval_report: dict[str, Any]) -> None:
    p = calib_eval_report
    assert p["schema_version"] == 1
    assert p["n_real_slices_total"] in (20, 21)
    assert (p["n_real_slices_ok"], p["real_false_accepts"], p["real_false_rejects"]) == (p["n_real_slices_total"], 0, 0)
    assert p["n_continuous_mount_arms_total"] >= 3
    assert p["n_continuous_mount_arms_pass"] == p["n_continuous_mount_arms_total"]
    assert (p["n_synth_statures"], p["n_synth_pass"]) == (15, 15)
    assert p["cv_prop_mean_pct"] is not None and p["cv_prop_mean_pct"] <= 6.0
    rep = p["clean_repeatability"]
    assert set(rep.keys()) == set(CLEAN_REPEATABILITY_KEYS)
    for k in CLEAN_REPEATABILITY_KEYS:
        assert rep[k]["n"] == 4, f"clean_repeatability.{k}.n={rep[k]['n']}"
    assert 157.0 <= rep["eye_height"]["mu"] <= 162.5 and rep["eye_height"]["sigma"] <= 2.0 and rep["eye_height"]["cv_pct"] <= 1.5
    assert 39.0 <= rep["upper_leg"]["mu"] <= 44.0 and rep["upper_leg"]["cv_pct"] <= 2.5
    assert 47.0 <= rep["lower_leg"]["mu"] <= 52.5 and rep["lower_leg"]["cv_pct"] <= 2.5
    assert 30.0 <= rep["upper_arm"]["mu"] <= 36.0 and rep["upper_arm"]["cv_pct"] <= 4.0
    assert 28.0 <= rep["lower_arm"]["mu"] <= 33.5 and rep["lower_arm"]["cv_pct"] <= 5.0
    assert abs(rep["foot_y"]["mu"]) <= 1.0 and rep["foot_y"]["max"] <= 2.5


def test_calib_eval_real_slices_parity(calib_eval_report: dict[str, Any]) -> None:
    p_slices = calib_eval_report["real_slices"]
    assert len(p_slices) in (20, 21)
    for p in p_slices:
        lbl = p["label"]
        assert p["ok"] is True, f"{lbl} Wave 3 zero-reject expected ok=True, msg={p['message']}"
        assert p["applied_to_skeleton"] is True, f"{lbl} apply_last_proposal failed"
        assert p["ll_gamma"] is not None and 0.0 <= p["ll_gamma"] <= 1.0, f"{lbl} ll_gamma={p['ll_gamma']}"
        assert abs(p["user_height_from_config_cm"] - p["eye_height_cm"]) <= 0.1, f"{lbl} userHeight vs eye mismatch"
        if p["clean_group"]:
            assert p["floor_mismatch_detected"] is False, f"{lbl} false floor mismatch off={p['estimated_floor_offset_cm']}"
            assert p["arms_solved"] is True and p["arm_rms_cm"] <= 4.0, f"{lbl} arms={p['arms_solved']} rms={p['arm_rms_cm']}"
            assert p["mounting_applied"] == p["mounting_total"] == 9, f"{lbl} mnt={p['mounting_applied']}/{p['mounting_total']}"
            assert 156.0 <= p["eye_height_cm"] <= 163.0, f"{lbl} eye={p['eye_height_cm']}"
            assert abs(p["floor_closure_err_cm"]) <= 2.0, f"{lbl} closure={p['floor_closure_err_cm']}"
            _assert_not_railed(p["bones_cm"], lbl)
        elif lbl == "225542_setup":
            assert p["floor_mismatch_detected"] is False, f"{lbl} false floor mismatch off={p['estimated_floor_offset_cm']}"
            assert p["arms_solved"] is True
            assert p["mounting_applied"] == p["mounting_total"] == 9, f"{lbl} mnt={p['mounting_applied']}/{p['mounting_total']}"
            assert 153.0 <= p["eye_height_cm"] <= 160.0, f"{lbl} eye={p['eye_height_cm']}"
            assert abs(p["floor_closure_err_cm"]) <= 2.5, f"{lbl} closure={p['floor_closure_err_cm']}"
            _assert_not_railed(p["bones_cm"], lbl)
        elif p["expect_ok"]:
            assert p["floor_mismatch_detected"] is True, f"{lbl} should detect Guardian floor offset"
            assert p["mounting_applied"] >= 7, f"{lbl} mnt={p['mounting_applied']}/{p['mounting_total']}"
            assert 150.0 <= p["eye_height_cm"] <= 179.0, f"{lbl} eye={p['eye_height_cm']}"
            _assert_not_railed(p["bones_cm"], lbl)
            if lbl == "095645_walk":
                assert 0.0 <= p["ll_gamma"] <= 0.55, f"{lbl} expected low-to-moderate ll_gamma <= 0.55, got {p['ll_gamma']}"
        else:
            # Wave 3 soft-prior low-excitation slices: report honest low shin observability without binary rejection cliffs.
            assert 0.0 <= p["ll_gamma"] <= 0.55, f"{lbl} overconfident ll_gamma={p['ll_gamma']}"
            if lbl == "095645_static_15s":
                assert p["ll_gamma"] <= 0.35 and (p["ul_gamma"] is not None and p["ul_gamma"] <= 0.35)
                assert p["mounting_applied"] <= 2, f"{lbl} static slice mounted {p['mounting_applied']}"
            else:
                _assert_not_railed(p["bones_cm"], lbl)


def test_calib_eval_synth_statures_15_parity(calib_eval_report: dict[str, Any]) -> None:
    p_cases = calib_eval_report["synth_cases"]
    assert len(p_cases) == 15
    for p in p_cases:
        lbl = p["label"]
        assert p["ok"] is True and p["arms_solved"] is True, f"{lbl} ok={p['ok']} arms={p['arms_solved']}"
        assert p["mounting_applied"] >= 8, f"{lbl} mounting_applied={p['mounting_applied']}"
        assert abs(p["eye_err_cm"]) <= 1.0, f"{lbl} eye_err_cm={p['eye_err_cm']}"
        assert abs(p["floor_offset_err_cm"]) <= 1.0, f"{lbl} floor_offset_err_cm={p['floor_offset_err_cm']}"
        assert abs(p["floor_closure_err_cm"]) <= 1.0, f"{lbl} floor_closure_err_cm={p['floor_closure_err_cm']}"
        assert abs(p["user_height_from_config_cm"] - p["eye_height_cm"]) <= 0.1, f"{lbl} userHeight vs eye"
        be = p["bone_err_cm"]
        assert abs(be["head"]) <= 0.5 and abs(be["neck"]) <= 0.5, f"{lbl} head/neck err={be}"
        assert abs(be["torso"]) <= 1.5 and abs(be["upper_leg"]) <= 1.5 and abs(be["lower_leg"]) <= 1.5, f"{lbl} leg/torso err={be}"
        assert abs(be["upper_arm"]) <= 1.5 and abs(be["lower_arm"]) <= 1.5, f"{lbl} arm err={be}"
    clos = calib_eval_report["synth_foot_closure_cm"]
    assert clos["n"] == 15 and clos["max"] <= 1.0
    s_bone = calib_eval_report["synth_bone_err_cm"]
    assert set(s_bone.keys()) == set(SYNTH_BONE_ERR_KEYS)
    assert s_bone["eye_height"]["max"] <= 1.0


def test_calib_eval_arm_ctrl_vs_optical_parity(calib_eval_report: dict[str, Any]) -> None:
    p_arm = calib_eval_report["arm_ctrl_vs_optical"]
    assert p_arm["shallow_rejected"] is True
    assert p_arm["max_arm_jump_cm"] is not None and p_arm["max_arm_jump_cm"] <= 0.5
    for var in ("ctrl", "opt_norot", "opt_smooth"):
        pv = p_arm[var]
        assert pv["ok"] is True and pv["arms_solved"] is True
        assert pv["mounting_applied"] >= 8
        assert abs(pv["eye_err_cm"]) <= 0.5 and abs(pv["floor_closure_err_cm"]) <= 0.5
        assert abs(pv["bone_err_cm"]["upper_arm"]) <= 0.5 and abs(pv["bone_err_cm"]["lower_arm"]) <= 0.5


def test_calib_eval_continuous_mount_120851_parity(calib_eval_report: dict[str, Any]) -> None:
    p_m = calib_eval_report["continuous_mount_120851"]
    assert (p_m["label"], p_m["fed_frames"], p_m["applied_count"]) == ("120851_mount", 3928, 7)
    assert p_m["valid"] is True and p_m["stand_locked"] is True
    assert p_m["chest_err_55s_deg"] is not None and p_m["chest_err_55s_deg"] <= 2.0
    assert p_m["mae_deg"] is not None and p_m["mae_deg"] <= 15.0
    assert p_m["max_deg"] is not None and p_m["max_deg"] <= 20.0


def test_calib_eval_continuous_mount_arms_with_hands(calib_eval_report: dict[str, Any]) -> None:
    """Invariant: include_hands=True Auto-Mount holds arm/body end-drift inside physical bounds (Tier 2 session fixture)."""
    arms = calib_eval_report["continuous_mount_arms"]
    assert len(arms) == calib_eval_report["n_continuous_mount_arms_total"] >= 3
    for row in arms:
        lbl = row["label"]
        assert row["include_hands"] is True and row["hands_have_rot"] is True
        assert row["valid"] is True and row["stand_locked"] is True, f"{lbl} valid/stand_locked failed"
        assert row["applied_count"] == 9, f"{lbl} applied={row['applied_count']}"
        assert row["pass"] is True, f"{lbl} failed arm mount gate: {row}"


def test_calib_eval_first_time_setup_044516_parity(calib_eval_report: dict[str, Any]) -> None:
    p_f = calib_eval_report["first_time_setup_044516"]
    assert (p_f["label"], p_f["fed_frames"], p_f["state"], p_f["ok"]) == ("044516_ftsetup", 12463, "SOLVED", True)
    assert (p_f["mounting_applied"], p_f["mounting_total"], p_f["strap_warm_ready"], p_f["strap_warm_total"], p_f["post_est_n_green"]) == (9, 9, 8, 8, 8)
    assert 156.5 <= p_f["eye_height_cm"] <= 161.5
    assert abs(p_f["user_height_from_config_cm"] - p_f["eye_height_cm"]) <= 0.1
    assert abs(p_f["floor_closure_err_cm"]) <= 2.0
    _assert_not_railed(p_f["bones_cm"], "first_time_setup_044516")
    assert 30.0 <= p_f["bones_cm"]["upper_arm"] <= 36.0 and 28.0 <= p_f["bones_cm"]["lower_arm"] <= 34.0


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
    sdir = _resolve_sessions_path()
    sb = (sdir / "rec_2026-11-30_023041.slimebin") if sdir is not None else Path("__missing__")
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
    assert verify_no_zombie_children() == 0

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
