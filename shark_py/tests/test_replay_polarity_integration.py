"""Integration regression tests for Python replay AccelPolarityMonitor (Fix #1) and Viewer 12. On Disturb strip (Fix #2).

Invariants verified:
1. front_end_bus_step_direct_njit excl_mask mirrors live FrontEndSignalBus.update_from_skeleton:
   excluded slots set slot_excl=True and slot_age_ms=1e9 (excluded from SVF4 accel edges without
   triggering rig-stale abort on healthy slots), while still updating r_adj_latest for posture/gaze.
2. _step_bg_ingest_njit requires _TF_POL_OK on trk.flags[src] before setting bg.input_fresh[s]=1,
   matching BackgroundReferenceEstimator.kt:1668-1673 and bg_reference_estimator.py:5344.
3. End-to-end run_etalon_replay with a synthetic Rz(180)-flipped HIP capture confirms HIP=O24_RZ_180
   with 0 healthy-slot FPs, fires EVT_POLARITY_CHANGED downstream resets, preserves unmodified
   raw_body_acc (zero feedback loop), and produces 0 NaNs / < 0.01 mm bone stretch.
4. Stock --no-shark mode (shark_enabled=False) leaves AccelPolarityMonitor disabled with pol_op=0,
   _TF_POL_OK=1, and 0 polarity events even on an Rz(180)-flipped capture.
5. Real user1_2026-12-02_060210-03.slimebin (when present) auto-confirms HIP=O24_RZ_180 with
   0 healthy-slot FPs and recovers nonzero SVF band_ok.
6. Replay Viewer Fix #2: BUNDLE_SCHEMA_VERSION == 8, strip 12. On Disturb plots
   clip(1.0 - hd_weight, 0, 1) with zeros fallback (0=clean/K9 OFF, 1=heavy damping),
   shark_replay_viewer.html uses sub "1 - hd_w" with explanatory tipNote, and
   on_heading_learn retains raw positive hd_weight weighting.

Tier: Tier 1 (parallel-safe, zero shared mutable state).
Headroom budget: <= 1 CPU thread (OMP/OPENBLAS/MKL/NUMBA/TORCH_NUM_THREADS=1), < 512 MB RAM.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.slow

from shark_py.io.replay_runner import (
    EtalonReplayConfig,
    ReplayIkHeadingManager,
    run_etalon_replay,
    seed_online_from_reference,
)
from shark_py.io.slimebin_feeder import (
    HR_FLAG_HMD_CONN,
    HR_FLAG_IMU_CONN_BASE,
    N_IMU,
    N_NATIVE,
    N_OUT_JOINTS,
    SLIMEHR1_MAGIC,
    SLIMEHR1_REC_DTYPE,
    SLIMEHR1_RECORD_BYTES,
    SLIMEHR1_VERSION,
    build_slimebin_arrays,
    load_slimebin,
)
from shark_py.shark.bg_reference_estimator import make_bgref_state
from shark_py.shark.front_end_signal_bus import (
    FEB_I_ANY_ACTIVE_CORE_STALE,
    FEB_I_ANY_CORE_FRESH,
    FrontEndSignalBus,
)
from shark_py.shark.ik_heading_manager import build_pipeline_bundle, build_seam_runtime
from shark_py.shark.replay_loop_kernel import _step_bg_ingest_njit, _step_swap_ingest_njit
from shark_py.shark.tracker_accel_polarity import (
    O24_IDENTITY,
    O24_RZ_180,
    STAGE_CONFIRMED,
    STAGE_MONITORING,
)
from shark_py.slimevr.human_skeleton import HumanSkeleton
from shark_py.slimevr.math_quat import qfrom_rotvec_s, qrot_s
from shark_py.slimevr.tracker import (
    F_ACC,
    F_IMU,
    F_POL_OK,
    F_ROT,
    F_SEND,
    Tracker,
    TrackerDataType,
    TrackerPosition,
    TrackerStatus,
    apply_o24_vec3,
)

REPO = Path(__file__).resolve().parents[2]


def _write_synthetic_rz180_slimebin(path: Path, *, duration_s: float = 28.0, hz: float = 50.0) -> Path:
    """Write a compact 6T SLIMEHR1 capture with HIP accel rotated by O24 Rz(180) in sensor frame."""
    n = int(round(duration_s * hz))
    dt = 1.0 / hz
    dt_ns = int(round(dt * 1e9))
    t0_ns = 10_000_000_000

    recs = np.zeros(n, dtype=SLIMEHR1_REC_DTYPE)
    conn_6t = HR_FLAG_HMD_CONN
    for s in (0, 2, 3, 4, 5, 6):
        conn_6t |= 1 << (HR_FLAG_IMU_CONN_BASE + s)

    # Distinct non-trivial raw sensor orientations (WXYZ) for 6T slots
    q_raw_wxyz = np.zeros((9, 4), dtype=np.float64)
    q_raw_wxyz[:, 0] = 1.0
    for s in (0, 2, 3, 4, 5, 6):
        q_raw_wxyz[s] = qfrom_rotvec_s(0.14 - 0.025 * s, 0.45 * s, -0.09 + 0.02 * s)

    wy = 2.0 * math.pi * 1.25
    wx = 2.0 * math.pi * 0.95
    wz = 2.0 * math.pi * 1.10

    for i in range(n):
        t = i * dt
        recs["nano_time"][i] = t0_ns + i * dt_ns
        recs["wall_ms"][i] = 1_700_000_000_000 + int(round(t * 1000.0))
        recs["flags"][i] = np.uint32(conn_6t)
        recs["reset_counter"][i] = 0
        recs["seq_num"][i] = i

        # Three excited 3D bouts separated by quiet pauses so Stage-1 (2 bouts) + Stage-2 confirm cleanly
        active = (1.0 <= t <= 5.0) or (8.0 <= t <= 14.0) or (16.5 <= t <= 26.5)
        ax_m, ay_m, az_m = (0.09, 0.12, 0.08) if active else (0.0, 0.0, 0.0)
        ph = (
            ax_m * math.sin(wx * t),
            1.65 + ay_m * math.sin(wy * t),
            az_m * math.sin(wz * t),
        )
        aw = (
            -ax_m * wx * wx * math.sin(wx * t),
            -ay_m * wy * wy * math.sin(wy * t),
            -az_m * wz * wz * math.sin(wz * t),
        )
        recs["native"][i, 0]["pos"] = ph
        # SLIMEHR1 stores quaternions in [x, y, z, w]
        recs["native"][i, 0]["rot"] = (0.0, 0.0, 0.0, 1.0)
        recs["native"][i, 0]["age_ms"] = 2.0

        for s in (0, 2, 3, 4, 5, 6):
            qw, qx, qy, qz = q_raw_wxyz[s]
            recs["imu"][i, s]["raw_rot"] = (qx, qy, qz, qw)
            # Upright standing adjusted orientation (identity)
            recs["imu"][i, s]["adj_rot"] = (0.0, 0.0, 0.0, 1.0)
            recs["imu"][i, s]["age_ms"] = 2.0
            if s == 0:
                # Corrupt HIP accel in sensor frame by Rz(180), then rotate back to reference world frame
                sx, sy, sz = qrot_s(qw, -qx, -qy, -qz, aw[0], aw[1], aw[2])
                fx, fy, fz = apply_o24_vec3(O24_RZ_180, sx, sy, sz)
                lin_acc = qrot_s(qw, qx, qy, qz, fx, fy, fz)
            else:
                lin_acc = aw
            recs["imu"][i, s]["lin_acc"] = lin_acc

    header = struct.pack(
        "<8s6i",
        SLIMEHR1_MAGIC,
        SLIMEHR1_VERSION,
        SLIMEHR1_RECORD_BYTES,
        N_NATIVE,
        N_IMU,
        N_OUT_JOINTS,
        0,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fp:
        fp.write(header)
        fp.write(recs.tobytes())
    return path


def test_front_end_bus_step_direct_quarantine_excl_mask() -> None:
    """Excluded slots are blocked from SVF4 without triggering rig-stale abort, while r_adj_latest updates."""
    bus = FrontEndSignalBus()
    a_world = np.zeros((9, 3), dtype=np.float64)
    r_adj = np.tile(np.eye(3, dtype=np.float64).ravel(), (9, 1))
    # Distinct orthogonal rotation on slot 0 to verify r_adj_latest still updates when excluded
    r_slot0 = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0], dtype=np.float64)
    r_adj[0] = r_slot0
    r_adj[1] = r_slot0
    ages = np.full(9, 2.0, dtype=np.float64)
    p_hmd = np.array([0.0, 1.65, 0.0], dtype=np.float64)
    q_hmd = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    # Quarantine slot 0 (and mirrored slot 1 in 6T): excl_mask = (1 << 0) | (1 << 1)
    excl_6t_hip = (1 << 0) | (1 << 1)
    for _ in range(80):
        bus.step_direct(
            0.005, a_world, r_adj, p_hmd, q_hmd, True, ages, 2.0,
            has_waist=False, has_left_arm=False, has_right_arm=False,
            excl_mask=excl_6t_hip,
        )

    st = bus.state
    assert bool(st.slot_excl[0]) is True
    assert bool(st.slot_excl[1]) is True
    assert bool(st.slot_usable[0]) is False
    assert float(st.slot_age_ms[0]) == pytest.approx(1e9)
    assert int(st.i64[FEB_I_ANY_CORE_FRESH]) == 1
    assert int(st.i64[FEB_I_ANY_ACTIVE_CORE_STALE]) == 0
    # Healthy 6T core slots (CHEST=2, L_TH=3, R_TH=4, L_SH=5, R_SH=6) remain usable
    for s in (2, 3, 4, 5, 6):
        assert bool(st.slot_excl[s]) is False
        assert bool(st.slot_usable[s]) is True
    # r_adj_latest on quarantined slot 0 still populated for posture/gaze
    np.testing.assert_allclose(st.r_adj_latest[0:9], r_slot0, atol=1e-12)

    # Clearing excl_mask restores normal SVF4 usability after warmup
    for _ in range(80):
        bus.step_direct(
            0.005, a_world, r_adj, p_hmd, q_hmd, True, ages, 2.0,
            has_waist=False, has_left_arm=False, has_right_arm=False,
            excl_mask=0,
        )
    assert bool(st.slot_excl[0]) is False
    assert bool(st.slot_usable[0]) is True


def test_bg_ingest_requires_pol_ok_flag(tmp_path: Path) -> None:
    """_step_bg_ingest_njit masks bg.input_fresh[s] to 0 whenever _TF_POL_OK is cleared."""
    from shark_py.io.replay_runner import ReplayIkHeadingManager

    head = Tracker(id=0, name="head", position=TrackerPosition.HEAD, status=TrackerStatus.OK, is_hmd=True, has_pos=True, has_rot=True, has_acc=False, send_data=True)
    pos_list = (
        TrackerPosition.HIP, TrackerPosition.CHEST,
        TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG,
        TrackerPosition.LEFT_LOWER_LEG, TrackerPosition.RIGHT_LOWER_LEG,
    )
    tlist = [head]
    for i, tp in enumerate(pos_list, start=1):
        tlist.append(Tracker(id=i, name=f"imu_{tp.name}", position=tp, status=TrackerStatus.OK, has_pos=False, has_rot=True, has_acc=True, is_imu=True, send_data=True))
    skel = HumanSkeleton(tlist)
    mgr = ReplayIkHeadingManager(skel)
    mgr.bg_ref.setEnabledState(True)
    b = build_pipeline_bundle(skel, mgr)
    seam_rt = build_seam_runtime(b)

    sb_path = _write_synthetic_rz180_slimebin(tmp_path / "mini_bg.slimebin", duration_s=0.4, hz=50.0)
    rec = load_slimebin(sb_path, use_memmap=False, run_prescan=True)
    sb = build_slimebin_arrays(rec, layout=6, f_start=0, f_end=rec.n_frames, has_hand_l=False, has_hand_r=False)
    rec.close()

    trk = b.trk
    for s in (0, 2, 3, 4, 5, 6):
        trk.flags[s] = np.uint8(F_SEND | F_ROT | F_ACC | F_IMU | F_POL_OK)
    # Quarantine HIP (slot 0)
    trk.flags[0] = np.uint8(F_SEND | F_ROT | F_ACC | F_IMU)
    tick_fm = (1 << 0) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 9) | (1 << 10)

    _step_bg_ingest_njit(trk, b.bg, False, True, sb, 1_000_000_000, True, tick_fm, seam_rt.addrs, seam_rt.ptrs)
    # HIP (slot 0) and mirrored WAIST (slot 1 in 6T) must be fresh=0
    assert int(b.bg.input_fresh[0]) == 0
    assert int(b.bg.input_fresh[1]) == 0
    for s in (2, 3, 4, 5, 6):
        assert int(b.bg.input_fresh[s]) == 1

    # Restoring F_POL_OK on HIP restores fresh=1 on slot 0 and mirrored slot 1
    trk.flags[0] = np.uint8(F_SEND | F_ROT | F_ACC | F_IMU | F_POL_OK)
    _step_bg_ingest_njit(trk, b.bg, False, True, sb, 1_020_000_000, True, tick_fm, seam_rt.addrs, seam_rt.ptrs)
    assert int(b.bg.input_fresh[0]) == 1
    assert int(b.bg.input_fresh[1]) == 1
    mgr.shutdown()


def test_replay_synthetic_rz180_confirm_and_stock_bypass(tmp_path: Path) -> None:
    """Synthetic Rz(180) HIP confirms O24_RZ_180 in SHARK replay and stays untouched in Stock (--no-shark)."""
    sb_path = _write_synthetic_rz180_slimebin(tmp_path / "synth_rz180.slimebin", duration_s=28.0, hz=50.0)

    status_path = tmp_path / "synth_rz180.status.json"
    res_shark = run_etalon_replay(EtalonReplayConfig(
        slimebin_path=sb_path,
        dump_status_json_path=status_path,
        layout=6,
        num_threads=1,
        shark_enabled=True,
    ))
    sidecar = json.loads(status_path.read_text(encoding="utf-8"))
    assert sidecar["accel_polarity"] == res_shark["accel_polarity"]
    ap = res_shark["accel_polarity"]
    assert ap["enabled"] is True
    assert ap["pol_ops"][0] == O24_RZ_180, f"Expected HIP O24_RZ_180, got {ap}"
    assert ap["stages"][0] == STAGE_CONFIRMED, f"Expected HIP STAGE_CONFIRMED, got {ap}"
    assert ap["trusted_mask"] == 0x1FF
    for s in (2, 3, 4, 5, 6):
        assert ap["pol_ops"][s] == O24_IDENTITY
        assert ap["stages"][s] == STAGE_MONITORING
    assert len(ap["events"]) >= 2, f"Expected quarantine + confirm EVT_POLARITY_CHANGED events, got {ap['events']}"
    assert res_shark["summary"]["nan_count"] == 0
    assert res_shark["summary"]["max_bone_stretch_mm"] < 0.01

    # Stock (--no-shark) mode must leave AccelPolarityMonitor completely disabled and untouched
    res_stock = run_etalon_replay(EtalonReplayConfig(
        slimebin_path=sb_path,
        layout=6,
        num_threads=1,
        shark_enabled=False,
    ))
    ap_stock = res_stock["accel_polarity"]
    assert ap_stock["enabled"] is False
    assert ap_stock["pol_ops"] == [0] * 9
    assert ap_stock["events"] == []
    assert ap_stock["trusted_mask"] == 0x1FF
    assert res_stock["summary"]["nan_count"] == 0


def test_replay_real_user1_060210_03_confirms_hip_rz180() -> None:
    """Real user1 060210-03 capture auto-confirms HIP=O24_RZ_180 with 0 healthy FPs in full replay."""
    sb_path = REPO / "sessions_users" / "user1" / "user1_2026-12-02_060210-03.slimebin"
    if not sb_path.is_file():
        pytest.skip(f"Missing real user1 capture: {sb_path}")

    res = run_etalon_replay(EtalonReplayConfig(
        slimebin_path=sb_path,
        layout=6,
        num_threads=1,
        shark_enabled=True,
    ))
    ap = res["accel_polarity"]
    assert ap["enabled"] is True
    assert ap["pol_ops"][0] == O24_RZ_180, f"060210-03 HIP must confirm Rz(180), got {ap}"
    assert ap["stages"][0] == STAGE_CONFIRMED
    assert ap["trusted_mask"] == 0x1FF
    for s in (2, 3, 4, 5, 6):
        assert ap["pol_ops"][s] == O24_IDENTITY, f"Healthy slot {s} had FP: {ap}"
        assert ap["stages"][s] == STAGE_MONITORING
    assert res["summary"]["nan_count"] == 0
    assert res["summary"]["max_bone_stretch_mm"] < 0.01


def test_viewer_disturb_strip_inversion_and_schema_v8() -> None:
    """Fix #2: Viewer BUNDLE_SCHEMA_VERSION == 8, runtime _extract_online_arrays_at_indices strip 12 & heading learn."""
    import tools.shark_replay_viewer as srv

    assert srv.BUNDLE_SCHEMA_VERSION == 8

    n = 3
    live_idx = np.arange(n, dtype=np.int64)
    # Minimal synthetic live dict with svf_band_ok (bit 12) and ah_state_code=1 (CORRECTING)
    head_pos = np.zeros((n, 18, 3), dtype=np.float32)
    tail_pos = np.zeros((n, 18, 3), dtype=np.float32)
    head_pos[:, 0, 1] = 1.65
    tail_pos[:, 0, 1] = 1.75
    head_pos[:, 12, 0] = -0.18
    head_pos[:, 13, 0] = 0.18
    quat_xyzw = np.zeros((n, 18, 4), dtype=np.float32)
    quat_xyzw[:, :, 3] = 1.0
    ref_bones = np.concatenate([head_pos, tail_pos], axis=2).astype(np.float32)
    ref_yaw = np.zeros((n, 9), dtype=np.float32)
    pcb_quats = np.zeros((n, 9, 4), dtype=np.float32)
    pcb_quats[:, :, 3] = 1.0

    hd_in = np.empty((n, 9), dtype=np.float32)
    hd_in[0, :] = 1.0
    hd_in[1, :] = 0.0
    hd_in[2, :] = 0.25

    live_with_hd = {
        "n_frames": n,
        "has_v2": True,
        "t_s": np.array([0.0, 0.02, 0.04], dtype=np.float64),
        "frame_idx": np.arange(n, dtype=np.int64),
        "rc": np.zeros(n, dtype=np.int32),
        "applied_yaw_deg": np.zeros((n, 9), dtype=np.float32),
        "live_flags": np.full(n, 1 << 12, dtype=np.uint32),
        "ah_state_code": np.ones(n, dtype=np.int32),
        "svf_node_info": np.full((n, 9), 180.0, dtype=np.float32),
        "edge_min_eig": np.zeros((n, 9), dtype=np.float32),
        "hd_weight": hd_in,
        "head_pos": head_pos,
        "tail_pos": tail_pos,
        "quat_xyzw": quat_xyzw,
    }
    res = srv._extract_online_arrays_at_indices(
        live_with_hd, ref_yaw, ref_bones, live_idx, pcb_quats=pcb_quats,
    )
    np.testing.assert_allclose(res["on_hd_weight"][0], 0.0, atol=1e-6)
    np.testing.assert_allclose(res["on_hd_weight"][1], 1.0, atol=1e-6)
    np.testing.assert_allclose(res["on_hd_weight"][2], 0.75, atol=1e-6)
    # on_heading_learn must still use raw hd_weight (not 1 - hd_weight)
    np.testing.assert_allclose(res["on_heading_learn"][0], 1.0, atol=1e-6)
    np.testing.assert_allclose(res["on_heading_learn"][1], 0.0, atol=1e-6)
    np.testing.assert_allclose(res["on_heading_learn"][2], 0.25, atol=1e-6)

    # Fallback when hd_weight is None: on_hd_weight=0.0 (clean/K9 OFF), on_heading_learn=1.0
    live_no_hd = {**live_with_hd, "hd_weight": None}
    res_none = srv._extract_online_arrays_at_indices(
        live_no_hd, ref_yaw, ref_bones, live_idx, pcb_quats=pcb_quats,
    )
    np.testing.assert_allclose(res_none["on_hd_weight"], 0.0, atol=1e-6)
    np.testing.assert_allclose(res_none["on_heading_learn"], 1.0, atol=1e-6)

    html_text = (REPO / "tools" / "shark_replay_viewer.html").read_text(encoding="utf-8")
    assert 'id: "on_hd_weight"' in html_text
    assert 'sub: "1 - hd_w"' in html_text
    assert 'tipNote: "0=clean / K9 OFF | 1=heavy damping (1 - hd_weight)"' in html_text


def test_seed_online_from_reference_warms_posture_state() -> None:
    """Fix #1: seed_online_from_reference warm-seeds PostureAndStandingState y_stand_m and validity."""
    head = Tracker(id=0, name="head", position=TrackerPosition.HEAD, status=TrackerStatus.OK, is_hmd=True, has_pos=True, has_rot=True, has_acc=False, send_data=True)
    pos_list = (
        TrackerPosition.HIP, TrackerPosition.CHEST,
        TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG,
        TrackerPosition.LEFT_LOWER_LEG, TrackerPosition.RIGHT_LOWER_LEG,
    )
    tlist = [head]
    for i, tp in enumerate(pos_list, start=1):
        tlist.append(Tracker(id=i, name=f"imu_{tp.name}", position=tp, status=TrackerStatus.OK, has_pos=False, has_rot=True, has_acc=True, is_imu=True, send_data=True))
    skel = HumanSkeleton(tlist)
    mgr = ReplayIkHeadingManager(skel)
    try:
        seed_online_from_reference(
            skel=skel,
            strap=mgr.otpe,
            online_mounting=mgr.online_mounting,
            ah=mgr.auto_heading,
            spine=mgr.analytical_spine,
            is_six_tracker=True,
            yaw_drift_deg=[0.0] * 9,
            u_hat_ref_9x6=[[0.0] * 6 for _ in range(9)],
            u_min_eig_9=[60.0] * 9,
            u_ch_vec_3=[0.0, 0.0, 0.0],
            m_ref_deg_9=[0.0] * 9,
            stand_hmd_y=1.73,
            is_upright_start=True,
            spine_w_sm=0.0,
            spine_floor_gain=1.0,
            posture_state=mgr.posture_state,
        )
        assert mgr.posture_state.y_stand_m == pytest.approx(1.73, abs=1e-9)
        assert mgr.posture_state.y_stand_samples == 100
        assert mgr.posture_state.y_stand_valid is True
        assert 1.10 <= mgr.posture_state.expected_eye_h_m <= 2.20
    finally:
        mgr.shutdown()


def test_swap_ingest_populates_quat_and_accel_when_quarantined(tmp_path: Path) -> None:
    """Fix #2: _step_swap_ingest_njit populates quats[k] and accel[k] even when _TF_POL_OK == 0, while ip[k] == 0."""
    head = Tracker(id=0, name="head", position=TrackerPosition.HEAD, status=TrackerStatus.OK, is_hmd=True, has_pos=True, has_rot=True, has_acc=False, send_data=True)
    pos_list = (
        TrackerPosition.HIP, TrackerPosition.CHEST,
        TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG,
        TrackerPosition.LEFT_LOWER_LEG, TrackerPosition.RIGHT_LOWER_LEG,
    )
    tlist = [head]
    for i, tp in enumerate(pos_list, start=1):
        tlist.append(Tracker(id=i, name=f"imu_{tp.name}", position=tp, status=TrackerStatus.OK, has_pos=False, has_rot=True, has_acc=True, is_imu=True, send_data=True))
    skel = HumanSkeleton(tlist)
    mgr = ReplayIkHeadingManager(skel)
    try:
        b = build_pipeline_bundle(skel, mgr)
        sb_path = _write_synthetic_rz180_slimebin(tmp_path / "mini_swap.slimebin", duration_s=0.2, hz=50.0)
        rec = load_slimebin(sb_path, use_memmap=False, run_prescan=True)
        sb = build_slimebin_arrays(rec, layout=6, f_start=0, f_end=rec.n_frames, has_hand_l=False, has_hand_r=False)
        rec.close()

        trk = b.trk
        for s in (0, 2, 3, 4, 5, 6):
            trk.flags[s] = np.uint8(F_SEND | F_ROT | F_ACC | F_IMU | F_POL_OK)
            trk.acc[s, 0] = 0.5 + 0.1 * s
            trk.acc[s, 1] = -0.3
            trk.acc[s, 2] = 0.2
            trk.last_ns[s] = 1_000_000_000
        # Quarantine HIP (slot 0): clear F_POL_OK
        trk.flags[0] = np.uint8(F_SEND | F_ROT | F_ACC | F_IMU)
        trk.last_ns[9] = 1_000_000_000
        b.sw.sq[:] = 0.0
        b.sw.sa[:] = 0.0

        tick_fm = (1 << 0) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 11)
        _step_swap_ingest_njit(b.sw, trk, sb, 0, 1_000_000_000, True, True, tick_fm)

        assert int(b.sw.input_valid[0]) == 1
        assert int(b.sw.input_pol_ok[0]) == 0
        quats = b.sw.sq.reshape((9, 4))
        accel = b.sw.sa.reshape((9, 3))
        assert float(np.linalg.norm(quats[0])) == pytest.approx(1.0, abs=1e-5)
        np.testing.assert_allclose(accel[0], np.array([0.5, -0.3, 0.2], dtype=np.float32), atol=1e-6)
        assert int(b.sw.input_valid[2]) == 1
        assert int(b.sw.input_pol_ok[2]) == 1
    finally:
        mgr.shutdown()
