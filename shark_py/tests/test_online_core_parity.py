"""Track B Online Core parity, integration, RSS leak, and hygiene test suite."""
from __future__ import annotations

import io, json, math, os, pathlib, subprocess, sys, zipfile
from types import SimpleNamespace

import numpy as np
import psutil
import pytest

import shark_py
from shark_py.shark.analytical_smooth_spine import AnalyticalSmoothSpine, Sig28, compute_raw_deltas_rad, compute_raw_deltas_rad_batch
from shark_py.shark.auto_heading_recovery import AutoHeadingRecovery, OBS_OBSERVED, woodbury_info_predict_9x9
from shark_py.shark.high_disturbance_filter import DENORMAL_FLUSH_THRESH, HighDisturbanceTrackerFilter, flush_denormal
from shark_py.shark.hmd_recenter_guard import Event, HmdRecenterGuard
from shark_py.shark.online_mounting import OnlineMountingEstimator
from shark_py.shark.otpe import OnlineTrackerPositionEstimator, solve_batch_zp_svf4_warm_start
from shark_py.shark.seated_lying_drift import SeatedLyingDriftEstimator
from shark_py.shark.tiny_ori import AutoHeadingOriKotlinNet, InferenceResult, resolve_weights_path
from shark_py.shark.tracker_accel_polarity import O24_IDENTITY, O24_RZ_180, O24_RZ_270, TrackerAccelPolarityMonitor, apply_o24_vec3
from shark_py.slimevr.human_skeleton import HumanSkeleton
from shark_py.slimevr.math_quat import Quaternion, Vector3, qfrom_rotvec_s, qrot_s, qrot_y_s, qto_mat3_s
from shark_py.slimevr.tracker import Tracker, TrackerPosition, TrackerStatus

_THIS_FILE = pathlib.Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]
_TRACK_B_FILES = (
    "otpe.py", "auto_heading_recovery.py", "high_disturbance_filter.py", "online_mounting.py",
    "seated_lying_drift.py", "analytical_smooth_spine.py", "hmd_recenter_guard.py",
    "tracker_accel_polarity.py", "tiny_ori.py",
)
_IMU_POS9 = (
    TrackerPosition.HIP, TrackerPosition.WAIST, TrackerPosition.CHEST,
    TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG,
    TrackerPosition.LEFT_LOWER_LEG, TrackerPosition.RIGHT_LOWER_LEG,
    TrackerPosition.LEFT_UPPER_ARM, TrackerPosition.RIGHT_UPPER_ARM,
)


def _make_skeleton(with_arms: bool = True, ded_uc: bool = False) -> tuple[HumanSkeleton, Tracker, list[Tracker]]:
    head = Tracker(id=0, name="head", position=TrackerPosition.HEAD, status=TrackerStatus.OK, has_rot=True, has_pos=True, allow_velocity=True, is_hmd=True, send_data=True)
    head.pos[:] = (0.0, 1.65, 0.0); head.rot[:] = (1.0, 0.0, 0.0, 0.0); head.raw_rot[:] = (1.0, 0.0, 0.0, 0.0)
    positions = list(_IMU_POS9 if with_arms else _IMU_POS9[:7]) + ([TrackerPosition.UPPER_CHEST] if ded_uc else [])
    body = [Tracker(id=i + 1, name=f"imu{i}", position=pos, status=TrackerStatus.OK, has_rot=True, has_acc=True, is_imu=True, allow_reset=True, allow_mounting=True, send_data=True) for i, pos in enumerate(positions)]
    for tr in body:
        tr.rot[:] = (1.0, 0.0, 0.0, 0.0); tr.raw_rot[:] = (1.0, 0.0, 0.0, 0.0)
    skel = HumanSkeleton(trackers=[head, *body])
    skel.update_pose(1_000_000_000)
    return skel, head, body


def _max_stretch_mm(skel: HumanSkeleton) -> float:
    return float(np.max(np.abs(np.linalg.norm(skel.bone_tail_pos - skel.bone_head_pos, axis=1) - skel.bone_len)) * 1000.0)


def _synth_motion(n: int, dt: float):
    t = np.arange(n, dtype=np.float64) * dt
    r9, q_wxyz, a_world, p_hmd = np.zeros((n, 9, 9)), np.zeros((n, 9, 4)), np.zeros((n, 9, 3)), np.zeros((n, 3))
    p_hmd[:, 0], p_hmd[:, 1], p_hmd[:, 2] = 0.25 * np.sin(2.0 * math.pi * 0.6 * t), 1.65 + 0.04 * np.sin(2.0 * math.pi * 1.4 * t), 0.20 * np.cos(2.0 * math.pi * 0.5 * t)
    offsets = np.array([[0, 0, 0], [0, 0.14, 0], [0, 0.30, 0], [-0.10, -0.22, 0], [0.10, -0.22, 0], [-0.10, -0.62, 0], [0.10, -0.62, 0], [-0.20, 0.28, 0], [0.20, 0.28, 0]], dtype=np.float64)
    pos_s, m9 = np.zeros((n, 9, 3)), np.empty(9)
    for k in range(n):
        tk, hip_p = t[k], p_hmd[k] + np.array((0.0, -0.70, 0.0))
        for s in range(9):
            ph = 0.37 * s
            qw, qx, qy, qz = qfrom_rotvec_s(0.35 * math.sin(2.0 * math.pi * (0.9 + 0.11 * s) * tk + ph), 0.45 * math.cos(2.0 * math.pi * (0.7 + 0.09 * s) * tk + 1.3 * ph), 0.30 * math.sin(2.0 * math.pi * (1.1 + 0.07 * s) * tk + 2.1 * ph))
            q_wxyz[k, s] = (qw, qx, qy, qz); qto_mat3_s(qw, qx, qy, qz, m9, 0); r9[k, s] = m9
            v = offsets[s]; pos_s[k, s] = hip_p + np.array(qrot_s(qw, qx, qy, qz, v[0], v[1], v[2]))
    a_world[1:-1] = (pos_s[2:] - 2.0 * pos_s[1:-1] + pos_s[:-2]) / (dt * dt)
    a_world[0], a_world[-1] = a_world[1], a_world[-2]
    return t, q_wxyz, r9, a_world, p_hmd


# 1. OTPE
def test_otpe_online_and_batch_parity() -> None:
    dt, n = 0.01, 1750  # 17.5 s (1.5 s warmup + 16 s walk-to-GREEN)
    t, _, r9, a_world, p_hmd = _synth_motion(n, dt)
    otpe = OnlineTrackerPositionEstimator(); otpe.enabled = True
    for k in range(n):
        otpe.step_direct(dt, a_world[k], r9[k], p_hmd[k])
    snap = otpe.solve_and_check_green()
    assert otpe.svf_valid and otpe.n_updates == n - 150  # 1.5 s RESET_WARMUP_S
    assert np.all(np.isfinite(otpe.u_hat)) and np.all(np.isfinite(otpe.u_ch_hat))
    assert int(np.sum(otpe.edge_green[:6])) >= 4 and len(snap.edges) == 8

    # Warm start + BgRef strap fusion
    otpe_w = OnlineTrackerPositionEstimator(); otpe_w.enabled = True
    otpe_w.load_warm_start_per_edge_guarded(otpe.export_offsets_map())
    bg = SimpleNamespace(
        valid=True, mount_epoch=otpe_w.current_mount_epoch, solve_seq=1,
        min_eig_bg=np.full(9, 12.0), u_bg=np.zeros((9, 6)),
        g_bg=np.tile(np.eye(6).ravel(), (9, 1)) * 12.0,
        slip_clean_bg=np.ones(9, dtype=bool), has_rhs_bg=np.ones(9, dtype=bool), rhs_bg=np.zeros((9, 6)),
    )
    assert otpe_w.apply_background_strap_estimate(bg) in (True, False)

    # Squat/E0 guard, dropout gap, resets, live HumanSkeleton update
    q_id = np.array((1.0, 0.0, 0.0, 0.0))
    for k in range(25):
        otpe.step_direct_guarded(dt, a_world[k], r9[k], np.array((0.0, 0.95, 0.0)), q_id, 0.0)
    otpe.step_direct(0.5, a_world[0], r9[0], p_hmd[0])
    otpe.on_yaw_reset(1.5); otpe.on_mounting_reset(yaw_reset_included=True)
    skel, head, body = _make_skeleton(with_arms=True)
    for k in range(5):
        ns = 2_000_000_000 + k * 10_000_000; head.data_tick(ns)
        for tr in body: tr.data_tick(ns)
        otpe.update(skel, ns)
    otpe.on_full_reset(skel)

    # Batch zpSVF4 9T & 6T
    fr = np.ones((n, 9), dtype=bool)
    r9t = solve_batch_zp_svf4_warm_start(n, t, r9, a_world, fr, True, True, True, 0.16, 0.16, 0.12, 0.08, 0.42, 0.40, 0.28, 0.24, 0.36)
    r6t = solve_batch_zp_svf4_warm_start(n, t, r9, a_world, fr, False, False, False, 0.16, 0.16, 0.12, 0.08, 0.42, 0.40, 0.28, 0.24, 0.36)
    assert len(r9t) == 8 and len(r6t) == 5
    assert all(v.shape == (6,) and np.all(np.isfinite(v)) for v in (*r9t.values(), *r6t.values()))


# 2. AutoHeadingRecovery
def test_auto_heading_recovery_parity() -> None:
    i0, q_proc = np.eye(9) * 5.0 + 0.3, np.diag(np.linspace(0.05, 0.25, 9))
    w_out = np.empty(81, dtype=np.float64)
    woodbury_info_predict_9x9(i0.ravel(), np.diag(q_proc), w_out)
    assert float(np.max(np.abs(w_out.reshape(9, 9) - np.linalg.inv(np.linalg.inv(i0) + q_proc)))) < 1e-12

    svf = AutoHeadingRecovery.build_factor_graph_svf4_result(
        np.array([0.0, 0.12, 0.05, -0.04, 0.02, -0.02, 0.01, -0.01, 0.12]), np.full(9, 25.0), np.full(9, 0.94),
        0.10, 18.0, True, np.ones(9, dtype=bool), np.zeros(9), np.full(9, 20.0), True, 0.0, 15.0,
        0.96, 0.65, False, False, False, 0.09, 12.0, 0.92, True,
    )
    assert svf.graph_solved and svf.ch_com_ok and np.all(np.isfinite(svf.cor_obs_deg))

    ori = InferenceResult(np.array([5.0, 5.2, 11.5, 8.0, 3.0, 9.0, 4.0, 6.0, 5.5]), np.array([4.5, 4.7, 10.5, 7.2, 2.5, 8.2, 3.2, 5.2, 4.8]), np.ones(9, dtype=bool), np.full(8, 3.0), 3.0, np.ones(9, dtype=bool))
    fus_ok = AutoHeadingRecovery.fuse_svf4_and_tiny_ori(svf, ori, 0.95, 0.60, 0.65, cal_locked=True)
    fus_hold = AutoHeadingRecovery.fuse_svf4_and_tiny_ori(svf, ori, 0.20, 0.60, 0.65, cal_locked=True, applied_yaw_deg=[2.5] * 9)
    assert fus_ok.svf_band_ok and np.all(np.isfinite(fus_ok.fus_safe_deg))
    assert (not fus_hold.svf_band_ok) and np.allclose(fus_hold.fus_safe_deg, [2.5] * 9)

    otpe = OnlineTrackerPositionEstimator(); otpe.enabled = True
    ahr = AutoHeadingRecovery(otpe, net=None); ahr.set_enabled(True)
    skel, head, body = _make_skeleton(with_arms=True)
    for k in range(12):
        ns = 1_000_000_000 + k * 20_000_000; head.data_tick(ns)
        for tr in body: tr.data_tick(ns)
        ahr.ingest_pre_heading(skel, ns)
    ahr.step_mhe_dt(0.05)
    bg_h = SimpleNamespace(
        valid=True, rc=ahr.current_rc, solve_seq=1, psi_bg_deg=np.full(9, 8.0),
        obs_state=np.full(9, OBS_OBSERVED, dtype=np.int32), sigma_bg_deg=np.full(9, 2.0),
        min_eig_bg=np.full(9, 8.0), ls_pub_9x9=np.eye(9).ravel() * 4.0,
        arm_info_bg=np.full(2, 5.0), arm_clean_bg=np.ones(2, dtype=bool),
    )
    ahr.step_background_heading_fusion(bg_h, 2.0, 0.05)
    assert math.isfinite(ahr.get_online_applied_yaw_deg(0)) and math.isfinite(ahr.get_applied_yaw_deg(0))
    ahr.apply_downstream_to_skeleton(skel); skel.update_bones()
    assert _max_stretch_mm(skel) <= 1e-6
    ahr.on_yaw_reset(); ahr.on_mounting_reset(yaw_reset_included=False); ahr.on_recenter_shift(); ahr.on_full_reset()
    assert abs(ahr.get_applied_yaw_deg(0)) < 1e-12


# 3. HighDisturbanceTrackerFilter
def test_high_disturbance_filter_parity() -> None:
    assert HighDisturbanceTrackerFilter().enabled is False
    assert DENORMAL_FLUSH_THRESH == 1e-20 and flush_denormal(1e-21) == 0.0 and flush_denormal(1e-19) == 1e-19
    hdf = HighDisturbanceTrackerFilter(enabled=True)
    q_id, p_hmd, a0, fr9, ag9, out4 = Quaternion.IDENTITY, Vector3(0.0, 1.65, 0.0), np.zeros((9, 3)), [True] * 9, [2.0] * 9, np.zeros(4)
    for _ in range(40):
        hdf.stepDirect(0.01, p_hmd, q_id, [q_id] * 9, a0, fr9, True, True, True, True, None, None, ag9, 0)
    hdf.copyEffectiveSlotQuatWxyz(5, out4)
    assert abs(np.linalg.norm(out4) - 1.0) < 1e-9 and hdf.get_slot_weight(5) > 0.5
    q_dist, a_dist = [q_id] * 9, a0.copy()
    q_dist[5], a_dist[5] = Quaternion(*qrot_y_s(math.radians(70.0))), (18.0, 0.0, -14.0)
    for _ in range(15):
        hdf.stepDirect(0.01, p_hmd, q_id, q_dist, a_dist, fr9, True, True, True, True, None, None, ag9, 0)
    hdf.copyEffectiveSlotQuatWxyz(5, out4)
    assert abs(np.linalg.norm(out4) - 1.0) < 1e-9 and hdf.get_slot_disturbance_score(5) > 0.0
    skel, _, _ = _make_skeleton(with_arms=True)
    hdf.step(skel, now_ns=1_020_000_000)
    hdf.set_paused_for_tracking(True); hdf.on_unpause_tracking(); hdf.on_yaw_reset(); hdf.on_mounting_reset(True); hdf.on_recenter_shift(); hdf.on_full_reset()
    assert not hdf.is_slot_damped(5)


# 4. OnlineMountingEstimator
@pytest.mark.slow
def test_online_mounting_parity() -> None:
    om = OnlineMountingEstimator(); om.enabled = True; om.bgMountFusionEnabled = True
    dt, n = 0.02, 300
    _, q_wxyz, _, a_world, p_hmd = _synth_motion(n, dt)
    fr9, ag9 = [True] * 9, [2.0] * 9
    for k in range(n):
        b_xyzw = np.concatenate((q_wxyz[k, :, 1:4], q_wxyz[k, :, 0:1]), axis=1).ravel()
        om.ingest_pre_heading_coupled(k * dt, p_hmd[k], (0.0, 0.0, 0.0, 1.0), True, b_xyzw, a_world[k].ravel(), ag9, fr9, False)
    assert np.all(np.isfinite(om.get_snapshot().offsetsDeg))
    bg_m = SimpleNamespace(valid=True, mountEpoch=int(om._gi[0]), mountFisher=np.full(7, 4000.0), mBgDeg=np.array([6.0, -5.0, 4.0, -4.0, 5.0, -6.0, 3.0]))
    applied = False
    for _ in range(30):
        applied = om.apply_background_mount_estimate(bg_m, 0.2, gateOnActiveMotion=False) or applied
    snap1 = om.get_snapshot()
    assert applied and float(np.max(np.abs(snap1.offsetsDeg))) > 0.5
    skel, _, _ = _make_skeleton(with_arms=True)
    om.apply_downstream_to_bones(skel); skel.update_bones()
    assert _max_stretch_mm(skel) <= 1e-6
    prev = tuple(snap1.offsetsDeg)
    om.on_yaw_reset()
    assert np.allclose(om.get_snapshot().offsetsDeg, prev)
    om.on_mounting_reset(yaw_reset_included=False)
    assert float(np.max(np.abs(om.get_snapshot().offsetsDeg))) == 0.0
    om.on_full_reset()


# 5. SeatedLyingDriftEstimator
def test_seated_lying_drift_parity() -> None:
    est = SeatedLyingDriftEstimator(stagger_blocks=False)
    est.set_optical_slot_mask(1 << 8)
    assert est.get_optical_slot_mask() == (1 << 8)
    dc_sig = np.full(128, 3.5, dtype=np.float64)
    osc_sig = 3.5 + 8.0 * np.sin(2.0 * math.pi * 0.08 * np.arange(128))
    r_dc, r_osc = est.compute_stft_ratio_dc_post(dc_sig), est.compute_stft_ratio_dc_post(osc_sig)
    assert math.isfinite(r_dc) and math.isfinite(r_osc) and r_dc > r_osc

    dt, cur_a, out_d = 0.02, np.zeros(9), np.zeros(9)
    fr9, o9, z9 = np.ones(9, dtype=bool), np.ones(9), np.zeros(9)
    for k in range(1750):
        est.step_tick(dt, True, True, True, True, z9, z9, z9, o9, z9, fr9, np.full(9, (4.0 / 60.0) * (k * dt)), o9, cur_a, out_d)
        cur_a += out_d
    tel = est.get_telemetry()
    assert tel.seatedPostureActive and int(np.sum(tel.blk5AdmittedCount)) > 0 and abs(tel.appliedSeatedDeg[8]) < 1e-12
    est.feed_svf_anchors(np.full(9, 2.0), np.ones(9, dtype=bool), np.full(9, 15.0), 20.0, 12.0, False, False, False)
    assert int(np.sum(est.get_telemetry().svfAnchorCount)) > 0
    est.on_yaw_reset(); est.on_full_reset()
    assert int(np.sum(est.get_telemetry().blk5AdmittedCount)) == 0


# 6. AnalyticalSmoothSpine
def test_analytical_smooth_spine_parity() -> None:
    rng = np.random.default_rng(11)
    q_h, q_s = rng.normal(size=(8, 4)), rng.normal(size=(8, 4, 4))
    q_h /= np.linalg.norm(q_h, axis=-1, keepdims=True); q_s /= np.linalg.norm(q_s, axis=-1, keepdims=True)
    r_h, r_s, m9 = np.empty((8, 3, 3)), np.empty((8, 4, 3, 3)), np.empty(9)
    for i in range(8):
        qto_mat3_s(*q_h[i], m9, 0); r_h[i] = m9.reshape(3, 3)
        for j in range(4):
            qto_mat3_s(*q_s[i, j], m9, 0); r_s[i, j] = m9.reshape(3, 3)
    d_b, d_s = compute_raw_deltas_rad_batch(r_h, r_s), Sig28.computeRawDeltasRadBatch(r_h, r_s)
    assert np.allclose(d_b, d_s, atol=1e-14)
    for i in range(8):
        assert np.allclose(d_b[i], compute_raw_deltas_rad(r_h[i], r_s[i]), atol=1e-14)

    spine, q_id, q_lean = AnalyticalSmoothSpine(), np.array((1.0, 0.0, 0.0, 0.0)), np.array(qfrom_rotvec_s(0.65, 0.08, -0.10))
    q7 = [q_id, q_id, q_lean, q_id, q_id, q_id, q_id]
    for m6 in (False, True):
        out = spine.step_direct(np.array((0.0, 1.65, 0.0)), q_id, q7, dt_s=0.02, apply_damper=True, mode_6t=m6)
        assert out.shape == (12,) and np.all(np.isfinite(out))
        assert np.allclose(np.linalg.norm(spine.last_solved_quats, axis=1), 1.0, atol=1e-9)
    for ded_uc in (False, True):
        skel, _, body = _make_skeleton(with_arms=True, ded_uc=ded_uc)
        body[2].raw_rot[:] = q_lean; body[2].rot[:] = q_lean; skel.update_transforms(); skel.update_bones()
        sp = AnalyticalSmoothSpine(skel)
        ok = False
        for k in range(15):
            ok = sp.update(1_020_000_000 + k * 20_000_000) or ok
        assert ok and sp.did_modify_bones
        skel.update_bones()
        assert _max_stretch_mm(skel) <= 1e-6
        sp.on_yaw_reset(); sp.on_recenter_shift(); sp.on_full_reset()


# 7. HmdRecenterGuard
def test_hmd_recenter_guard_parity() -> None:
    guard = HmdRecenterGuard()
    _, head, body = _make_skeleton(with_arms=False)
    t_ns = 1_000_000_000
    for k in range(15):
        t_ns += 10_000_000; head.pos[:] = (0.001 * (k % 3), 1.65, 0.0); head.data_tick(t_ns)
        for tr in body: tr.data_tick(t_ns)
        assert guard.update(head, body, t_ns) == Event.NONE

    # Recenter shift (75 deg yaw jump while body is still)
    t_ns += 10_000_000; head.raw_rot[:] = qrot_y_s(math.radians(75.0)); head.rot[:] = head.raw_rot; head.pos[:] = (0.002, 1.65, 0.0); head.data_tick(t_ns)
    assert guard.update(head, body, t_ns) == Event.RECENTER_SHIFT and guard.recenter_count == 1 and abs(guard.total_shift_deg) > 70.0

    # Host stall (> 0.5 s gap)
    t_ns += 700_000_000; head.pos[:] = (0.003, 1.65, 0.0); head.data_tick(t_ns)
    assert guard.update(head, body, t_ns) == Event.STALL_HOLD

    # Bit-identical freeze (>= 0.5 s) + jump -> GLITCH_HOLD
    for _ in range(30):
        t_ns += 20_000_000; head.data_tick(t_ns); guard.update(head, body, t_ns)
    t_ns += 20_000_000; head.raw_rot[:] = qrot_y_s(math.radians(150.0)); head.rot[:] = head.raw_rot; head.pos[:] = (0.4, 1.65, 0.2); head.data_tick(t_ns)
    assert guard.update(head, body, t_ns) == Event.GLITCH_HOLD

    # HMD lost (stale/no-data) + recovery; pause preserves recenter_count
    head.send_data = False; t_ns += 20_000_000
    assert guard.update(head, body, t_ns) == Event.HMD_LOST and guard.is_hmd_lost
    rc = guard.recenter_count; guard.set_paused_for_tracking(True); guard.on_unpause_tracking()
    assert guard.recenter_count == rc


# 8. TrackerAccelPolarityMonitor
def test_tracker_accel_polarity_parity() -> None:
    mon = TrackerAccelPolarityMonitor(enabled=True)
    dt, n = 0.02, 450
    _, q_wxyz, _, a_world, p_hmd = _synth_motion(n, dt)
    q_hmd, planted = np.array((1.0, 0.0, 0.0, 0.0)), {3: O24_RZ_180, 4: O24_RZ_270}
    for k in range(n):
        a_sens = np.zeros((9, 3))
        for s in range(9):
            qw, qx, qy, qz = q_wxyz[k, s]
            bx, by, bz = qrot_s(qw, -qx, -qy, -qz, a_world[k, s, 0], a_world[k, s, 1], a_world[k, s, 2])
            if s in planted: bx, by, bz = apply_o24_vec3(planted[s], bx, by, bz)
            elif s == 6: bx, by, bz = 0.3 * math.sin(k * 0.7), -0.4 * math.cos(k * 0.5), 0.2 * math.sin(k * 1.1)
            a_sens[s] = (bx, by, bz)
        mon.ingest_direct(1_000_000_000 + k * 20_000_000, p_hmd[k], q_hmd, True, q_wxyz[k], a_sens, 0x1FF, 0x1FF)
    assert len(mon.snapshot().slots) == 9 and mon.get_resolved_op(0) == O24_IDENTITY
    skel, head, body = _make_skeleton(with_arms=True)
    head.data_tick(2_000_000_000)
    for tr in body: tr.data_tick(2_000_000_000)
    mon.update_from_skeleton(skel, 2_000_000_000)
    mon.on_yaw_reset(); mon.on_mounting_reset(False); mon.on_full_reset()
    assert mon.get_resolved_op(3) == O24_IDENTITY


# 9. TinyOri
def test_tiny_ori_jar_sha256_parity_and_lazy_torch() -> None:
    wp = resolve_weights_path()
    net32, net64, net_cp = AutoHeadingOriKotlinNet.load(wp, np.float32), AutoHeadingOriKotlinNet.load(wp, np.float64), AutoHeadingOriKotlinNet.load_from_classpath()
    assert np.array_equal(net32._w_raw_f32, net_cp._w_raw_f32) and AutoHeadingOriKotlinNet.EXPECTED_SHA256.startswith("7f73d3c1")
    raw = zipfile.ZipFile(wp, "r").read("ik/auto_heading_ori_weights.bin") if wp.suffix.lower() in (".jar", ".zip") else wp.read_bytes()
    bad = bytearray(raw); bad[0] ^= 0xFF
    with pytest.raises(ValueError):
        AutoHeadingOriKotlinNet.load_from_stream(io.BytesIO(bad), verify_sha256=True)

    rng = np.random.default_rng(77)
    q = rng.normal(size=(48, 9, 4)).astype(np.float32); q /= np.linalg.norm(q, axis=-1, keepdims=True)
    v = rng.normal(size=(48, 3, 7)).astype(np.float32); v[..., 3:7] /= np.linalg.norm(v[..., 3:7], axis=-1, keepdims=True)
    dm = [False] * 7 + [True, True]
    r32 = net32.infer(q.reshape(-1), v.reshape(-1), 48, maskHmd=True, imuDropMask=dm, dropWaist=True)
    r64 = net64.infer(q, v, 48, maskHmd=True, imuDropMask=dm, dropWaist=True)
    assert float(np.max(np.abs(r32.corObsDeg - r64.corObsDeg))) < 1e-4 and np.array_equal(r32.activeMask, r64.activeMask)
    assert (not r32.active_mask[1]) and (not r32.active_mask[8])
    q_nan = q.copy(); q_nan[3, 2, 0] = np.nan
    b_res = net32.infer_batch(np.stack([q, q_nan]), np.stack([v, v]), mask_hmd=[True, False], drop_waist=[True, False], imu_drop_mask=[dm, [False] * 9])
    assert float(np.max(np.abs(b_res[0].corObsDeg - r32.corObsDeg))) < 1e-5 and (not np.any(b_res[1].activeMask)) and b_res[1].room_sig_deg == 120.0
    assert "torch" not in sys.modules


# 10. Isolated subprocess RSS leak check + Track B hygiene
_RSS_CHILD = r"""
import gc, json, os, sys
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "TORCH_NUM_THREADS"): os.environ[k] = "1"
import numpy as np, psutil
from shark_py.shark.analytical_smooth_spine import AnalyticalSmoothSpine
from shark_py.shark.auto_heading_recovery import AutoHeadingRecovery
from shark_py.shark.high_disturbance_filter import HighDisturbanceTrackerFilter
from shark_py.shark.hmd_recenter_guard import HmdRecenterGuard
from shark_py.shark.online_mounting import OnlineMountingEstimator
from shark_py.shark.otpe import OnlineTrackerPositionEstimator
from shark_py.shark.seated_lying_drift import SeatedLyingDriftEstimator
from shark_py.shark.tiny_ori import AutoHeadingOriKotlinNet
from shark_py.shark.tracker_accel_polarity import TrackerAccelPolarityMonitor
from shark_py.slimevr.human_skeleton import HumanSkeleton
from shark_py.slimevr.math_quat import Quaternion, Vector3
from shark_py.slimevr.tracker import Tracker, TrackerPosition, TrackerStatus

proc, rss = psutil.Process(), []
qw = np.zeros((16, 9, 4), dtype=np.float32); qw[:, :, 3] = 1.0
vw = np.zeros((16, 3, 7), dtype=np.float32); vw[:, 0, 1] = 1.65; vw[:, :, 6] = 1.0
pos9 = (TrackerPosition.HIP, TrackerPosition.WAIST, TrackerPosition.CHEST, TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG, TrackerPosition.LEFT_LOWER_LEG, TrackerPosition.RIGHT_LOWER_LEG, TrackerPosition.LEFT_UPPER_ARM, TrackerPosition.RIGHT_UPPER_ARM)
q9_id, q9_w, r9_id, a9, fr9, ag9, z9, o9 = [Quaternion.IDENTITY]*9, np.tile((1.0, 0.0, 0.0, 0.0), (9, 1)), np.tile(np.eye(3).ravel(), (9, 1)), np.zeros((9, 3)), [True]*9, [2.0]*9, np.zeros(9), np.ones(9)
q7, b36 = [np.array((1.0, 0.0, 0.0, 0.0))]*7, np.tile((0.0, 0.0, 0.0, 1.0), 9)
for _ in range(5):
    head = Tracker(id=0, name="h", position=TrackerPosition.HEAD, status=TrackerStatus.OK, has_rot=True, has_pos=True, is_hmd=True, send_data=True)
    head.pos[:] = (0.0, 1.65, 0.0); head.rot[:] = (1.0, 0.0, 0.0, 0.0)
    body = [Tracker(id=i+1, name=f"t{i}", position=p, status=TrackerStatus.OK, has_rot=True, has_acc=True, is_imu=True, allow_reset=True, send_data=True) for i, p in enumerate(pos9)]
    skel = HumanSkeleton(trackers=[head, *body])
    spine, guard, pol, net = AnalyticalSmoothSpine(skel), HmdRecenterGuard(), TrackerAccelPolarityMonitor(), AutoHeadingOriKotlinNet.load_from_classpath()
    seated, otpe, om, hdf = SeatedLyingDriftEstimator(stagger_blocks=False), OnlineTrackerPositionEstimator(), OnlineMountingEstimator(), HighDisturbanceTrackerFilter(enabled=True)
    otpe.enabled = om.enabled = True; ahr = AutoHeadingRecovery(otpe, net); ahr.set_enabled(True); ahr.start_worker()
    cur_a, out_d = np.zeros(9), np.zeros(9)
    for k in range(60):
        ns = 1_000_000_000 + k * 20_000_000; head.data_tick(ns)
        for b in body: b.data_tick(ns)
        skel.update_pose(ns, 0.02); spine.step_direct(np.array((0.0, 1.65, 0.0)), np.array((1.0, 0.0, 0.0, 0.0)), q7, 0.02)
        guard.update(head, body, ns); pol.ingest_direct(ns, (0.0, 1.65, 0.0), (1.0, 0.0, 0.0, 0.0), True, q9_w, a9, 0x1FF, 0x1FF)
        seated.step_tick(0.02, False, True, True, True, z9, z9, z9, o9, z9, fr9, z9, o9, cur_a, out_d)
        otpe.step_direct(0.02, a9, r9_id, np.array((0.0, 1.65, 0.0)), ag9); ahr.ingest_pre_heading(skel, ns)
        om.ingest_pre_heading_coupled(k * 0.02, (0.0, 1.65, 0.0), (0.0, 0.0, 0.0, 1.0), True, b36, a9.ravel(), ag9, fr9, False, ahr, hdf, otpe)
        hdf.stepDirect(0.02, Vector3(0.0, 1.65, 0.0), Quaternion.IDENTITY, q9_id, a9, fr9, True, True, True, True, otpe, None, ag9, 0)
    _ = net.infer(qw.reshape(-1), vw.reshape(-1), 16); _ = otpe.solve_and_check_green(); ahr.stop_worker()
    for obj in (ahr, spine, pol, seated, om, hdf): obj.on_full_reset()
    guard.reset(); otpe.on_full_reset(skel)
    del hdf, om, ahr, otpe, seated, net, pol, guard, spine, skel, body, head; gc.collect()
    rss.append(proc.memory_info().rss / (1024.0 * 1024.0))
print(json.dumps({"rss_mb": rss, "steady_delta_mb": max(rss[1:]) - rss[1], "torch": "torch" in sys.modules, "children": len(proc.children(recursive=True))}))
"""


@pytest.mark.tier2
def test_online_core_isolated_rss_and_track_b_hygiene() -> None:
    base_ch = len(psutil.Process().children(recursive=True))
    env = os.environ.copy()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "TORCH_NUM_THREADS"):
        env[k] = "1"
    env["PYTHONPATH"] = f"{_PROJECT_ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
    cp = subprocess.run([sys.executable, "-c", _RSS_CHILD], cwd=str(_PROJECT_ROOT), env=env, capture_output=True, text=True, timeout=120, check=False)
    assert cp.returncode == 0, f"RSS child failed (rc={cp.returncode}):\n{cp.stdout}\n{cp.stderr}"
    data = json.loads([ln for ln in cp.stdout.splitlines() if ln.strip()][-1])
    assert len(data["rss_mb"]) == 5 and float(data["steady_delta_mb"]) <= 2.0, f"RSS leak: {data}"
    assert data["torch"] is False and int(data["children"]) == 0
    from shark_py.io.calib_eval import verify_no_zombie_children
    assert "torch" not in sys.modules and len(psutil.Process().children(recursive=True)) <= base_ch and verify_no_zombie_children() == 0

    shark_dir = pathlib.Path(shark_py.__file__).resolve().parent / "shark"
    forbidden = ("to_" + "delete", "mar" + "cus", "ni" + "kki", "man" + "ok")
    for path in [*(shark_dir / f for f in _TRACK_B_FILES), _THIS_FILE]:
        raw = path.read_bytes()
        assert all(b <= 127 for b in raw), f"Non-ASCII byte in {path.name}"
        low = raw.decode("ascii").lower()
        for tok in forbidden:
            assert tok not in low, f"Forbidden token in {path.name}"
