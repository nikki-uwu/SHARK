"""Tier 1 regression tests for Tier A direct improvements (zero Tier B modules).

Invariants tested:
  1. AhrState dead TinyOri prune & ring_gaze5 (125, 8) float32:
     - Dead fields (ring_q5, ring_v5, ring5_fidx, ori_obs) and dead i64 constants
       (AHR_I_RING5_FIRST_F/LAST_F, AHR_I_PREP_DMASK_BITS/WS_CRC64) are removed.
     - len(AhrState._fields) == len(AHR_STATE_SPEC) == 47, AHR_PTRS_LEN == 63,
       AHR_I64_LEN == 21, net savings == 137,704 B, HeadingSnapshot.ori_obs_deg zeros.
     - _has_sideways_gaze_ring_njit on ring_gaze5 matches a 600-slot reference ring
       identically across 700 ticks (wrap > 125 and > 600), ch_app offsets, yaw reset,
       and pause/unpause, and _push_5hz_commit_njit detects motion directly from phys_q9.
  2. Live Bug #1 fix: compiled _otpe_step_direct_core_njit preserves real
     ext_hmd_off_head and ext_e0_disturbed flags and latches F_E0_COOLDOWN.
  3. Live Bug #2 fix: 6T HIP accel-polarity change in IkHeadingManager resets BOTH
     slot 0 and mirrored slot 1 on FrontEndSignalBus.
  4. Acyclic PostureAndStandingState: detects HMD-on-desk natively via FrontEndSignalBus
     with zero AutoHeadingRecovery dependency, and flushes off-head state + accumulators
     immediately when dt_s > 0.5 s.
  5. Purified 4-op R_z(0/90/180/270) TrackerAccelPolarityMonitor: AccelPolarityState
     footprint is exactly 17,139 B (-6,752 B vs 24-op), candidate ops stay in [0..3],
     and slot-0 confirms all 3 non-identity R_z rotations (90/180/270) at 10 deg tilt
     via FrontEndSignalBus.
  6. tools/sim_physical_imu.py lazy torch binding keeps "torch" not in sys.modules on CPU
     and binds cleanly when a dummy "torch" module is already present in sys.modules.
  7. Pure-physics arbitrate_svf4_pure_physics_njit holds exact app_yaw on unobservable
     legs, unstrapped legs, and uncorroborated CHEST/HIP while recovering observable R_TH.

Tier: Tier 1 (pure logic/state tests, parallel-safe, zero shared mutable state).
Headroom budget: 1 CPU thread (all 6 *_NUM_THREADS=1), < 128 MB RAM, 0 GPU VRAM.
Pure ASCII.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from shark_py.shark import auto_heading_recovery as ahr_mod
from shark_py.shark.auto_heading_recovery import (
    AHR_I64_LEN,
    AHR_I_MONO_5HZ,
    AHR_I_RING5_GEN,
    AHR_I_RING5_N,
    AHR_I_RING5_W,
    AHR_U_HAS_PREV_5HZ,
    AHR_U_MOTION_SINCE_INFER,
    AutoHeadingRecovery,
    RING_GAZE5_CAP,
    _has_sideways_gaze_ring_njit,
    _push_5hz_commit_njit,
    ahr_on_unpause_tracking_njit,
    ahr_reset_yaw_njit,
    ahr_set_paused_for_tracking_njit,
    arbitrate_svf4_pure_physics_njit,
    make_ahr_state,
)
from shark_py.shark.front_end_signal_bus import FrontEndSignalBus
from shark_py.shark.ik_heading_manager import IkHeadingManager
from shark_py.shark.online_mounting import OM_CF_HMD_OFF_HEAD, OnlineMountingEstimator
from shark_py.shark.otpe import (
    F_E0_COOLDOWN,
    U_EXT_E0_DISTURBED,
    U_EXT_HMD_OFF_HEAD,
    OnlineTrackerPositionEstimator,
    _otpe_step_direct_core_njit,
    make_otpe_state,
)
from shark_py.shark.posture_and_standing import (
    PS_F_OH_5HZ_ACC,
    PS_F_OH_25HZ_ACC,
    PS_I_OH_5HZ_W,
    PS_I_OH_25HZ_W,
    PS_U_HMD_OFF_HEAD,
    PostureAndStandingState,
    posture_step_from_r_adj_bus_njit,
    posture_step_off_head_njit,
)
from shark_py.shark.seam_abi import AHR_PTRS_LEN, AHR_STATE_SPEC
from shark_py.shark.tracker_accel_polarity import (
    O24_IDENTITY,
    O24_RZ_90,
    O24_RZ_180,
    O24_RZ_270,
    RZ_OP_COUNT,
    STAGE_CONFIRMED,
    TrackerAccelPolarityMonitor,
    apply_o24_vec3,
    make_accel_polarity_state,
)
from shark_py.slimevr.human_skeleton import HumanSkeleton
from shark_py.slimevr.math_quat import DEG_TO_RAD, qfrom_rotvec_s, qto_mat3_s
from shark_py.slimevr.tracker import Tracker, TrackerPosition, TrackerStatus


def _yaw_quat_wxyz(deg: float) -> tuple[float, float, float, float]:
    half = math.radians(deg) * 0.5
    return (math.cos(half), 0.0, math.sin(half), 0.0)


def _ref_has_sideways_gaze_600(
    ring_q5: np.ndarray,
    ring_v5: np.ndarray,
    s5: int,
    t_len: int,
    ch_app: float,
) -> bool:
    """Reference implementation of the old 600-slot sideways-gaze check."""
    vc, sc, lg = 0, 0, 0.0
    i_start = 0 if t_len < 125 else t_len - 125
    for i in range(i_start, t_len):
        r = (s5 + i) % 600
        hx, hy, hz, hw = float(ring_v5[r, 3]), float(ring_v5[r, 4]), float(ring_v5[r, 5]), float(ring_v5[r, 6])
        cx, cy, cz, cw = float(ring_q5[r, 8]), float(ring_q5[r, 9]), float(ring_q5[r, 10]), float(ring_q5[r, 11])
        hfx, hfz = -2.0 * (hx * hz + hw * hy), -(1.0 - 2.0 * (hx * hx + hy * hy))
        cfx, cfz = -2.0 * (cx * cz + cw * cy), -(1.0 - 2.0 * (cx * cx + cy * cy))
        if hfx * hfx + hfz * hfz >= 0.03 and cfx * cfx + cfz * cfz >= 0.03:
            diff = (math.atan2(-hfx, -hfz) * (180.0 / math.pi)) - (
                math.atan2(-cfx, -cfz) * (180.0 / math.pi) + ch_app
            )
            while diff > 180.0:
                diff -= 360.0
            while diff <= -180.0:
                diff += 360.0
            lg = abs(diff)
            vc += 1
            if lg > 25.0:
                sc += 1
    return vc > 0 and (lg > 25.0 or (sc / float(vc)) >= 0.15)


def _make_6t_skeleton() -> HumanSkeleton:
    head = Tracker(
        id=0, name="head", position=TrackerPosition.HEAD, status=TrackerStatus.OK,
        is_hmd=True, has_pos=True, has_rot=True, has_acc=False, send_data=True,
    )
    head.pos[:] = (0.0, 1.65, 0.0)
    head.rot[:] = (1.0, 0.0, 0.0, 0.0)
    head.raw_rot[:] = (1.0, 0.0, 0.0, 0.0)
    tlist = [head]
    for idx, pos in enumerate(
        (
            TrackerPosition.HIP,
            TrackerPosition.CHEST,
            TrackerPosition.LEFT_UPPER_LEG,
            TrackerPosition.RIGHT_UPPER_LEG,
            TrackerPosition.LEFT_LOWER_LEG,
            TrackerPosition.RIGHT_LOWER_LEG,
        ),
        start=1,
    ):
        tr = Tracker(
            id=idx, name=f"imu_{pos.name}", position=pos, status=TrackerStatus.OK,
            has_pos=False, has_rot=True, has_acc=True, is_imu=True, send_data=True,
        )
        tr.rot[:] = (1.0, 0.0, 0.0, 0.0)
        tr.raw_rot[:] = (1.0, 0.0, 0.0, 0.0)
        tlist.append(tr)
    skel = HumanSkeleton(trackers=tlist)
    skel.update_pose(1_000_000_000)
    return skel


def test_ahr_state_dead_tinyori_pruned_and_ring_gaze5_footprint() -> None:
    """Invariant: Dead TinyOri buffers/constants are gone; ring_gaze5 saves 137,704 B per AhrState."""
    st = make_ahr_state()
    fields = set(st._fields)

    for dead_field in ("ring_q5", "ring_v5", "ring5_fidx", "ori_obs"):
        assert dead_field not in fields, f"Dead field {dead_field} still on AhrState"
    for dead_const in (
        "AHR_I_RING5_FIRST_F",
        "AHR_I_RING5_LAST_F",
        "AHR_I_PREP_DMASK_BITS",
        "AHR_I_PREP_WS_CRC64",
    ):
        assert not hasattr(ahr_mod, dead_const), f"Dead constant {dead_const} still exported"

    assert RING_GAZE5_CAP == 125
    assert st.ring_gaze5.shape == (125, 8)
    assert st.ring_gaze5.dtype == np.float32
    assert st.ring_gaze5.nbytes == 4_000
    assert st.i64.shape == (21,)
    assert AHR_I64_LEN == 21
    assert len(st._fields) == 47
    assert len(AHR_STATE_SPEC) == 47
    assert AHR_PTRS_LEN == 63

    old_removed_bytes = (600 * 36 * 4) + (600 * 21 * 4) + (600 * 8) + (9 * 8) + (4 * 8)
    assert old_removed_bytes - st.ring_gaze5.nbytes == 137_704

    ahr_obj = AutoHeadingRecovery(OnlineTrackerPositionEstimator())
    snap = ahr_obj.refresh_snapshot()
    assert snap.ori_obs_deg.shape == (9,)
    assert snap.ori_obs_deg.dtype == np.float64
    assert np.all(snap.ori_obs_deg == 0.0)


def test_ring_gaze5_700_tick_wrap_and_reset_pause_parity() -> None:
    """Invariant: ring_gaze5 (125, 8) matches 600-slot ring identically across 700 ticks,
    ch_app offsets, yaw resets, pause/unpause, and direct phys_q9 motion detection."""
    st = make_ahr_state()
    ref_q5 = np.zeros((600, 36), dtype=np.float32)
    ref_v5 = np.zeros((600, 21), dtype=np.float32)
    ref_w = 0
    ref_n = 0

    for tick in range(700):
        chest_deg = 10.0 * math.sin(0.03 * tick)
        if 200 <= tick <= 225:
            hmd_deg = chest_deg + 40.0
        elif 371 <= tick <= 380:
            hmd_deg = chest_deg + 35.0
        elif 610 <= tick <= 635:
            hmd_deg = chest_deg - 32.0
        else:
            hmd_deg = chest_deg + 5.0

        qw_c, qx_c, qy_c, qz_c = _yaw_quat_wxyz(chest_deg)
        qw_h, qx_h, qy_h, qz_h = _yaw_quat_wxyz(hmd_deg)

        st.phys_q9[:, 0] = 1.0
        st.phys_q9[:, 1:4] = 0.0
        st.phys_q9[2, :] = (qw_c, qx_c, qy_c, qz_c)
        st.nat_pq[0, 0:3] = (0.0, 1.65, 0.0)
        st.nat_pq[0, 3:7] = (qw_h, qx_h, qy_h, qz_h)

        _push_5hz_commit_njit(st, tick)

        rslot = ref_w % 600
        ref_q5[rslot, 8:12] = np.array([qx_c, qy_c, qz_c, qw_c], dtype=np.float32)
        ref_v5[rslot, 3:7] = np.array([qx_h, qy_h, qz_h, qw_h], dtype=np.float32)
        ref_w += 1
        ref_n = min(ref_n + 1, 600)

        w5 = int(st.i64[AHR_I_RING5_W])
        t_len = int(st.i64[AHR_I_RING5_N])
        assert w5 == tick + 1
        assert t_len == min(tick + 1, RING_GAZE5_CAP)
        assert int(st.i64[AHR_I_MONO_5HZ]) == tick + 1

        s5_new = (w5 - t_len) % RING_GAZE5_CAP
        s5_ref = (ref_w - ref_n) % 600
        for ch_app in (0.0, 15.0, -20.0):
            got = bool(_has_sideways_gaze_ring_njit(st.ring_gaze5, s5_new, t_len, ch_app))
            exp = _ref_has_sideways_gaze_600(ref_q5, ref_v5, s5_ref, ref_n, ch_app)
            assert got == exp, f"Mismatch at tick={tick}, ch_app={ch_app}: got={got}, exp={exp}"

    gen_before = int(st.i64[AHR_I_RING5_GEN])
    ahr_reset_yaw_njit(st)
    assert int(st.i64[AHR_I_RING5_N]) == 0
    assert int(st.i64[AHR_I_RING5_W]) == 0
    assert int(st.i64[AHR_I_RING5_GEN]) == gen_before + 1
    assert int(st.u8[AHR_U_HAS_PREV_5HZ]) == 0

    for tick in range(5):
        _push_5hz_commit_njit(st, tick)
    assert int(st.i64[AHR_I_RING5_N]) == 5
    gen_pre_pause = int(st.i64[AHR_I_RING5_GEN])
    ahr_set_paused_for_tracking_njit(st, True)
    assert int(st.i64[AHR_I_RING5_GEN]) == gen_pre_pause + 1
    ahr_on_unpause_tracking_njit(st)
    assert int(st.i64[AHR_I_RING5_N]) == 0
    assert int(st.i64[AHR_I_RING5_W]) == 0

    # Direct phys_q9 motion detection parity
    st_m = make_ahr_state()
    st_m.phys_q9[:, 0] = 1.0
    st_m.phys_q9[:, 1:4] = 0.0
    st_m.nat_pq[0, 0:3] = (0.0, 1.65, 0.0)
    st_m.nat_pq[0, 3:7] = (1.0, 0.0, 0.0, 0.0)
    st_m.u8[AHR_U_MOTION_SINCE_INFER] = 0
    _push_5hz_commit_njit(st_m, 0)
    assert int(st_m.u8[AHR_U_HAS_PREV_5HZ]) == 1 and int(st_m.u8[AHR_U_MOTION_SINCE_INFER]) == 1
    st_m.u8[AHR_U_MOTION_SINCE_INFER] = 0
    _push_5hz_commit_njit(st_m, 1)
    assert int(st_m.u8[AHR_U_MOTION_SINCE_INFER]) == 0
    st_m.phys_q9[5, :] = _yaw_quat_wxyz(1.0)
    st_m.u8[AHR_U_MOTION_SINCE_INFER] = 0
    _push_5hz_commit_njit(st_m, 2)
    assert int(st_m.u8[AHR_U_MOTION_SINCE_INFER]) == 1
    st_m.u8[AHR_U_MOTION_SINCE_INFER] = 0
    _push_5hz_commit_njit(st_m, 3)
    assert int(st_m.u8[AHR_U_MOTION_SINCE_INFER]) == 0
    st_m.nat_pq[0, 0] = 0.006
    st_m.u8[AHR_U_MOTION_SINCE_INFER] = 0
    _push_5hz_commit_njit(st_m, 4)
    assert int(st_m.u8[AHR_U_MOTION_SINCE_INFER]) == 1


def test_bug1_otpe_step_direct_preserves_ext_flags() -> None:
    """Invariant: _otpe_step_direct_core_njit writes real ext_hmd_off_head & ext_e0_disturbed."""
    st = make_otpe_state()
    a27 = np.zeros(27, dtype=np.float64)
    r81 = np.tile(np.eye(3, dtype=np.float64).ravel(), 9)
    ages = np.zeros(9, dtype=np.float64)
    for _ in range(350):
        _otpe_step_direct_core_njit(
            st, 0.005, a27, r81, 0.0, 1.65, 0.0, True,
            1.0, 0.0, 0.0, 0.0, 0.0, True, ages, False, 50.0, ages,
            False, st.f64, st.i64, st.a_f, st.k_f, st.ah_f, st.p_hmd,
            st.slot_b[0], st.slot_b[1],
            False, st.f64, st.i64, st.u8,
            True, True,
        )
    assert int(st.u8[U_EXT_HMD_OFF_HEAD]) == 1
    assert int(st.u8[U_EXT_E0_DISTURBED]) == 1
    assert float(st.f64[F_E0_COOLDOWN]) > 0.0


def test_bug2_6t_polarity_resets_mirrored_slot1() -> None:
    """Invariant: 6T HIP polarity change in IkHeadingManager resets BOTH slot 0 and mirrored slot 1."""
    skel = _make_6t_skeleton()
    mgr = IkHeadingManager(skel, startBackgroundWorker=False)
    try:
        mgr.front_end_bus.state.slot_usable[0] = True
        mgr.front_end_bus.state.slot_usable[1] = True
        mgr._on_accel_polarity_changed(1 << 0)
        assert not bool(mgr.front_end_bus.state.slot_usable[0])
        assert not bool(mgr.front_end_bus.state.slot_usable[1]), (
            "6T HIP polarity reset must also reset mirrored slot 1"
        )
    finally:
        mgr.shutdown()


def test_acyclic_posture_state_hmd_off_head_and_dt_gt_05_flush() -> None:
    """Invariant: PostureAndStandingState detects HMD-on-desk natively via FrontEndSignalBus
    with zero AutoHeadingRecovery dependency, and flushes cleanly when dt_s > 0.5 s."""
    bus = FrontEndSignalBus()
    ps = PostureAndStandingState()
    dt = 0.005
    a_w = np.zeros(27, dtype=np.float64)
    r_adj = np.tile(np.eye(3, dtype=np.float64).ravel(), 9)
    ages = np.zeros(9, dtype=np.float64)
    w = 2.0 * math.pi * 1.2
    for k in range(1400):
        t = k * dt
        a_w[6] = 1.5 * math.sin(w * t)
        a_w[7] = 1.2 * math.cos(w * t)
        ang = 25.0 * DEG_TO_RAD * math.sin(w * t)
        qw, qx, qy, qz = qfrom_rotvec_s(ang, 0.0, 0.0)
        qto_mat3_s(qw, qx, qy, qz, r_adj, 18)
        bus.step_direct(dt if k > 0 else 0.0, a_w, r_adj, (0.0, 0.85, 0.0), (1.0, 0.0, 0.0, 0.0), True, ages, 0.0)
        posture_step_from_r_adj_bus_njit(
            ps.state, dt, 0.0, 0.85, 0.0, True, 1.0, 0.0, 0.0, 0.0, True,
            r_adj, True, bus.a_f, bus.ah_f, bool(bus.slot_usable[2]), bool(bus.hmd_svf_usable),
        )
    assert bool(ps.state.u8[PS_U_HMD_OFF_HEAD] != 0)
    assert ps.hmd_off_head is True
    assert int(ps.state.i64[PS_I_OH_5HZ_W]) > 0

    # Gap dt_s > 0.5 s must flush off-head accumulators, cursors, and latched flag
    flushed = posture_step_off_head_njit(
        ps.state, 0.60, 0.0, 0.85, 0.0, True, 1.0, 0.0, 0.0, 0.0, True,
        r_adj, bus.a_f, bus.ah_f, bool(bus.slot_usable[2]), bool(bus.hmd_svf_usable),
    )
    assert flushed is False
    assert int(ps.state.u8[PS_U_HMD_OFF_HEAD]) == 0
    assert int(ps.state.i64[PS_I_OH_5HZ_W]) == 0
    assert int(ps.state.i64[PS_I_OH_25HZ_W]) == 0
    assert float(ps.state.f64[PS_F_OH_5HZ_ACC]) == 0.0
    assert float(ps.state.f64[PS_F_OH_25HZ_ACC]) == 0.0


def test_online_mounting_sync_coupling_reads_posture_off_head_without_ahr() -> None:
    """Invariant: OnlineMountingEstimator.sync_coupling propagates PostureState.hmd_off_head
    into OM_CF_HMD_OFF_HEAD even when AutoHeadingRecovery is None/disabled."""
    ps = PostureAndStandingState()
    ps.step_direct(0.005, 0.0, 1.60, 0.0, True, 1.0, 0.0, 0.0, 0.0, True, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, True)
    assert ps.step_seq > 0 and ps.hmd_off_head is True
    om = OnlineMountingEstimator()
    om.sync_coupling(None, None, None, shared_posture=ps)
    assert int(om.state.cf[OM_CF_HMD_OFF_HEAD]) == 1
    ps.set_hmd_off_head(False)
    om.sync_coupling(None, None, None, shared_posture=ps)
    assert int(om.state.cf[OM_CF_HMD_OFF_HEAD]) == 0


def test_4op_rz_polarity_state_bytes_and_confirmation() -> None:
    """Invariant: Purified 4-op R_z(0/90/180/270) PolarityMonitor uses 17,139 B state
    (-6,752 B vs 24-op), restricts candidate ops to [0..3], and confirms all 3
    non-identity R_z rotations (90->270, 180->180, 270->90) at realistic 10 deg tilt."""
    assert RZ_OP_COUNT == 4
    ap_state = make_accel_polarity_state()
    state_bytes = sum(int(arr.nbytes) for arr in ap_state)
    assert state_bytes == 17_139, f"Expected 17,139 B AccelPolarityState, got {state_bytes}"

    dt = 0.005
    qt_w, qt_x, qt_y, qt_z = qfrom_rotvec_s(10.0 * DEG_TO_RAD, 0.0, 0.0)
    rm = np.zeros(9, dtype=np.float64)
    qto_mat3_s(qt_w, qt_x, qt_y, qt_z, rm, 0)
    w1, w2 = 2.0 * math.pi * 1.1, 2.0 * math.pi * 0.85

    for injected_op, expected_fix_op in (
        (O24_RZ_90, O24_RZ_270),
        (O24_RZ_180, O24_RZ_180),
        (O24_RZ_270, O24_RZ_90),
    ):
        bus = FrontEndSignalBus()
        pol = TrackerAccelPolarityMonitor(enabled=True)
        a_w = np.zeros(27, dtype=np.float64)
        r_adj = np.tile(rm, 9)
        ages = np.zeros(9, dtype=np.float64)
        q_raw = np.zeros((9, 4), dtype=np.float64)
        q_raw[:] = (qt_w, qt_x, qt_y, qt_z)
        q_wf = np.zeros((9, 4), dtype=np.float64)
        q_wf[:, 0] = 1.0
        a_sens = np.zeros((9, 3), dtype=np.float64)
        for k in range(2000):
            t = k * dt
            now_ns = 1_000_000_000 + int(round(t * 1e9))
            px, py, pz = 0.08 * math.sin(w2 * t), 1.65 + 0.12 * math.sin(w1 * t), 0.07 * math.cos(w2 * t)
            ax_w = -0.08 * w2 * w2 * math.sin(w2 * t)
            ay_w = -0.12 * w1 * w1 * math.sin(w1 * t)
            az_w = -0.07 * w2 * w2 * math.cos(w2 * t)
            ax_s = rm[0] * ax_w + rm[3] * ay_w + rm[6] * az_w
            ay_s = rm[1] * ax_w + rm[4] * ay_w + rm[7] * az_w
            az_s = rm[2] * ax_w + rm[5] * ay_w + rm[8] * az_w
            for s in range(9):
                a_w[s * 3 : s * 3 + 3] = (ax_w, ay_w, az_w)
                a_sens[s] = apply_o24_vec3(injected_op, ax_s, ay_s, az_s) if s == 0 else (ax_s, ay_s, az_s)
            bus.step_direct(dt if k > 0 else 0.0, a_w, r_adj, (px, py, pz), (1.0, 0.0, 0.0, 0.0), True, ages, 0.0)
            pol.ingest_direct_with_bus(now_ns, bus, q_raw, a_sens, 0x1FF, 0x1FF, q_wf, 0x1FF)
        assert pol.get_resolved_op(0) == expected_fix_op, (
            f"injected={injected_op}: expected resolved={expected_fix_op}, got {pol.get_resolved_op(0)}"
        )
        assert pol.get_stage(0) == STAGE_CONFIRMED, f"injected={injected_op}: stage={pol.get_stage(0)}"
        for s in range(1, 9):
            assert pol.get_resolved_op(s) == O24_IDENTITY
            assert 0 <= pol.get_candidate_op(s) < RZ_OP_COUNT


def test_arbitrate_svf4_pure_physics_holds_unobservable_and_uncorroborated() -> None:
    """Invariant: arbitrate_svf4_pure_physics_njit holds exact app_yaw on unobservable
    legs, unstrapped legs, and uncorroborated CHEST/HIP while recovering observable R_TH."""
    svf_cor = np.full(9, 22.0, dtype=np.float64)
    svf_mask = np.ones(9, dtype=np.bool_)
    svf_eok = np.ones(9, dtype=np.bool_)
    svf_ecal = np.full(9, 400.0, dtype=np.float64)
    svf_er = np.full(9, 0.96, dtype=np.float64)
    app_yaw = np.array([4.5, -3.0, 7.25, -8.5, 5.0, 6.25, -9.75, 11.0, -12.0], dtype=np.float64)

    # (a) All-unobservable legs (svf_ni[3..6] = 0.0) hold exact app_yaw[3..6].
    svf_ni_a = np.array([450.0, 450.0, 450.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ot_me_all = np.full(9, 25.0, dtype=np.float64)
    _, fs_a, _, band_a, _ = arbitrate_svf4_pure_physics_njit(
        svf_cor, svf_mask, svf_ni_a, svf_ni_a,
        450.0, 0.96, True, svf_eok, svf_ecal, svf_er, False, 0.0,
        1.0, 0.60, 0.60, True, False, False, False, app_yaw, False, ot_me_all,
    )
    assert band_a is True
    for k in (3, 4, 5, 6):
        assert abs(float(fs_a[k]) - float(app_yaw[k])) < 1e-12, f"Unobservable leg {k} drifted"

    # (b) Observable R_TH (svf_ni[4] >= 400, E3 converged) recovers while unobservable L_TH
    #     (svf_ni[3] == 0) and unstrapped R_SH (ot_me[5] == 0 despite svf_ni[6] >= 400) hold exact app_yaw.
    svf_ni_b = np.array([450.0, 450.0, 450.0, 0.0, 450.0, 0.0, 450.0, 0.0, 0.0], dtype=np.float64)
    ot_me_b = np.array([25.0, 25.0, 25.0, 25.0, 25.0, 0.0, 0.0, 0.0, 25.0], dtype=np.float64)
    _, fs_b, _, band_b, w_b = arbitrate_svf4_pure_physics_njit(
        svf_cor, svf_mask, svf_ni_b, svf_ni_b,
        450.0, 0.96, True, svf_eok, svf_ecal, svf_er, False, 0.0,
        1.0, 0.60, 0.60, True, False, False, False, app_yaw, False, ot_me_b,
    )
    assert band_b is True
    assert float(w_b[4]) >= 1.0 - 1e-12
    assert float(w_b[6]) == 0.0
    assert float(fs_b[4]) > float(app_yaw[4]) + 10.0, f"Observable R_TH did not recover: {fs_b[4]}"
    assert abs(float(fs_b[3]) - float(app_yaw[3])) < 1e-12
    assert abs(float(fs_b[5]) - float(app_yaw[5])) < 1e-12
    assert abs(float(fs_b[6]) - float(app_yaw[6])) < 1e-12

    # (c) Uncorroborated CHEST/HIP (svf_ch_info == 0.0, svf_ni[2] == 0.0) hold exact app_yaw.
    svf_ni_c = np.array([450.0, 450.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    _, fs_c, _, band_c, _ = arbitrate_svf4_pure_physics_njit(
        svf_cor, svf_mask, svf_ni_c, svf_ni_c,
        0.0, 0.96, True, svf_eok, svf_ecal, svf_er, False, 0.0,
        1.0, 0.60, 0.60, True, False, False, False, app_yaw, False, ot_me_all,
    )
    assert band_c is True
    assert abs(float(fs_c[0]) - float(app_yaw[0])) < 1e-12, f"Uncorroborated HIP drifted: {fs_c[0]}"
    assert abs(float(fs_c[2]) - float(app_yaw[2])) < 1e-12, f"Uncorroborated CHEST drifted: {fs_c[2]}"


def test_sim_physical_imu_lazy_torch_cpu_free() -> None:
    """Invariant: Importing tools.sim_physical_imu keeps torch unloaded on CPU, and binds
    cleanly when a torch module is already present in sys.modules."""
    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "TORCH_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[k] = "1"
    code_cpu = (
        "import sys, numpy as np; "
        f"sys.path.insert(0, {str(repo_root)!r}); "
        "from tools import sim_physical_imu as sim; "
        "m = sim.quat_to_mat(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64)); "
        "assert m.shape == (1, 3, 3); "
        "assert sim._is_torch(m) is False; "
        "assert 'torch' not in sys.modules, 'torch unexpectedly loaded on CPU import'; "
        "print('OK_NO_TORCH')"
    )
    res_cpu = subprocess.run([sys.executable, "-c", code_cpu], env=env, capture_output=True, text=True, check=True)
    assert "OK_NO_TORCH" in res_cpu.stdout

    code_dummy = "\n".join(
        [
            "import sys, types, numpy as np",
            f"sys.path.insert(0, {str(repo_root)!r})",
            "dt = types.ModuleType('torch')",
            "class DummyTensor: pass",
            "dt.Tensor = DummyTensor",
            "dnn = types.ModuleType('torch.nn')",
            "df = types.ModuleType('torch.nn.functional')",
            "dnn.functional = df",
            "dt.nn = dnn",
            "sys.modules['torch'] = dt",
            "sys.modules['torch.nn'] = dnn",
            "sys.modules['torch.nn.functional'] = df",
            "from tools import sim_physical_imu as sim",
            "assert sim._ensure_torch() is True",
            "assert sim.torch is dt and sim.F is df",
            "assert sim._is_torch(DummyTensor()) is True",
            "assert sim._is_torch(np.zeros(3)) is False",
            "print('OK_DUMMY_TORCH')",
        ]
    )
    res_dummy = subprocess.run([sys.executable, "-c", code_dummy], env=env, capture_output=True, text=True, check=True)
    assert "OK_DUMMY_TORCH" in res_dummy.stdout
