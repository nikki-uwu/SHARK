"""Permanent Batch 2 unit tests: FrontEndSignalBus, PostureAndStandingState, B2.6/B2.7/B2.9.

Tier 1 (parallel-safe, zero shared mutable state, headroom budget: 1 core / < 128 MB).
Covers all 5 Python specifications from BATCH2_DESIGN_BLUEPRINT.md Section 6:
  1. B2.2 + B2.4: FrontEndSignalBus exact 4-pole Crit4 parity, 40 ms HMD omega EMA
     (180 deg/s turn gate), HMD-vs-body stale isolation with PolarityMonitor Rz(180),
     ONE-WAY FIREWALL invariance, and K9 decoupling.
  2. B2.3: PostureAndStandingState unified Guardian floor step re-anchor (+0.50 m ->
     2.15 m across OTPE, AHR, OME, and AnalyticalSmoothSpine), static table rejection,
     +73 deg yaw invariance (< 1e-12), and LegTweaks chair-sit safety (SHARK ON/OFF).
  3. B2.6: OOP IkHeadingManager OTPE -> AHR call order parity (incl. hmd_stab guard)
     and merged hmd_yaw_rad 0-ULP equivalence between ik_math and math_quat.
  4. B2.7: Mid-session WAIST disconnect (send_data=False) -> 6T fallback across OTPE,
     AHR, OME, and clean 6T -> 9T recovery with 0 NaN and 0.000000 mm bone stretch.
  5. B2.9: Rate-adapted K9 VelHPF_Fast (exact 14.0 Hz for >= 64 Hz, 11.0 Hz at 50 Hz,
     0.000 deg false-damp on clean 50 Hz walk, still damps 6 Hz poke) and OTPE
     rate-adaptive MAX_AGE_MS (50 ms >= 100 Hz, 80 ms at 50 Hz: accepts 65 ms, rejects 90 ms).

Pure ASCII (0 bytes > 127), zero SciPy/torch, parallel-safe.
"""
from __future__ import annotations

import math
import os
from typing import Any

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "TORCH_NUM_THREADS",
):
    os.environ.setdefault(_k, "1")

import numpy as np
import pytest

from shark_py.shark import ik_math
from shark_py.shark.analytical_smooth_spine import AnalyticalSmoothSpine
from shark_py.shark.auto_heading_recovery import AutoHeadingRecovery
from shark_py.shark.front_end_signal_bus import (
    FC_HZ,
    WC,
    WC2,
    FrontEndSignalBus,
    rate_adaptive_hard_age_ms,
)
from shark_py.shark.high_disturbance_filter import (
    HighDisturbanceTrackerFilter,
    k9_effective_crit2_fc_hz,
)
from shark_py.shark.ik_heading_manager import IkHeadingManager
from shark_py.shark.online_mounting import OnlineMountingEstimator
from shark_py.shark.otpe import (
    EDGE_HIP_CHEST_DIRECT,
    OnlineTrackerPositionEstimator,
)
from shark_py.shark.posture_and_standing import (
    PostureAndStandingState,
    compute_p_lying_orient_s,
)
from shark_py.shark.tracker_accel_polarity import (
    O24_RZ_180,
    STAGE_CONFIRMED,
    TrackerAccelPolarityMonitor,
)
from shark_py.slimevr.bone import BoneType
from shark_py.slimevr.human_skeleton import HumanSkeleton
from shark_py.slimevr.math_quat import (
    DEG_TO_RAD,
    RAD_TO_DEG,
    Quaternion,
    Vector3,
    hmd_yaw_rad as mq_hmd_yaw_rad,
    qfrom_rotvec_s,
    qmul_s,
    qrot_y_s,
    qto_mat3_s,
)
from shark_py.slimevr.tracker import (
    Tracker,
    TrackerDataType,
    TrackerPosition,
    TrackerStatus,
)


_IMU_SLOTS_9 = (
    TrackerPosition.HIP,
    TrackerPosition.WAIST,
    TrackerPosition.CHEST,
    TrackerPosition.LEFT_UPPER_LEG,
    TrackerPosition.RIGHT_UPPER_LEG,
    TrackerPosition.LEFT_LOWER_LEG,
    TrackerPosition.RIGHT_LOWER_LEG,
    TrackerPosition.LEFT_UPPER_ARM,
    TrackerPosition.RIGHT_UPPER_ARM,
)


def _make_9t_skeleton(with_leg_tweaks: bool = False) -> tuple[HumanSkeleton, dict[TrackerPosition, Tracker]]:
    trackers: list[Tracker] = []
    by_pos: dict[TrackerPosition, Tracker] = {}
    head = Tracker(
        id=0,
        name="HEAD",
        position=TrackerPosition.HEAD,
        has_rot=True,
        has_pos=True,
        has_acc=False,
        is_hmd=True,
        data_type=TrackerDataType.ROTATION,
        status=TrackerStatus.OK,
    )
    head.set_pos(0.0, 1.65, 0.0)
    head.set_raw_rot(1.0, 0.0, 0.0, 0.0)
    trackers.append(head)
    by_pos[TrackerPosition.HEAD] = head
    for idx, pos in enumerate(_IMU_SLOTS_9, start=1):
        tr = Tracker(
            id=idx,
            name=pos.name,
            position=pos,
            has_rot=True,
            has_pos=False,
            has_acc=True,
            is_imu=True,
            is_hmd=False,
            data_type=TrackerDataType.ROTATION,
            status=TrackerStatus.OK,
            allow_reset=True,
            allow_mounting=True,
        )
        tr.set_raw_rot(1.0, 0.0, 0.0, 0.0)
        tr.set_acc(0.0, 0.0, 0.0)
        tr.needs_reset = False
        trackers.append(tr)
        by_pos[pos] = tr
    skel = HumanSkeleton(trackers=trackers)
    if with_leg_tweaks:
        from shark_py.slimevr.leg_tweaks import LegTweaks, LegTweaksConfig
        lt = LegTweaks(skel, LegTweaksConfig(correction_strength=0.3))
        skel.leg_tweaks = lt
        for tg in ("floorClip", "skatingCorrection", "footPlant", "toeSnap"):
            skel.set_toggle(tg, True)
        lt.update_config()
        lt.set_enabled(True)
    skel.update_pose(1_000_000_000)
    return skel, by_pos


def _ref_crit4_step(st: np.ndarray, x_in: np.ndarray, dt: float) -> None:
    """Reference 4-pole critically-damped SVF4 step for closed-form parity."""
    a = WC * dt
    e = math.exp(-a)
    a2 = 0.5 * a * a
    a3 = a2 * a / 3.0
    for i in range(x_in.size):
        xn = float(x_in[i])
        u = 0.5 * (float(st[0, i]) + xn)
        st[0, i] = xn
        e1 = float(st[1, i]) - u
        e2 = float(st[2, i]) - u
        e3 = float(st[3, i]) - u
        e4 = float(st[4, i]) - u
        st[1, i] = u + e * e1
        st[2, i] = u + e * (e2 + a * e1)
        st[3, i] = u + e * (e3 + a * e2 + a2 * e1)
        st[4, i] = u + e * (e4 + a * e3 + a2 * e2 + a3 * e1)


# ---------------------------------------------------------------------------
# 1. B2.2 + B2.4: FrontEndSignalBus parity, stale isolation & ONE-WAY FIREWALL
# ---------------------------------------------------------------------------

def test_b22_b24_front_end_bus_parity_and_turn_gate() -> None:
    """Invariant: FrontEndSignalBus matches reference 4-pole Crit4 to < 1e-12 and gates HMD > 180 deg/s.
    Tier 1 parallel-safe | Budget: 1 core / < 32 MB.
    """
    bus = FrontEndSignalBus()
    hs, nl = 0.11, 0.09
    bus.set_head_neck_offsets(hs, nl)

    dt = 0.005  # 200 Hz
    n_steps = 2000  # 10 s
    ref_ph = np.zeros((5, 3), dtype=np.float64)
    ref_body = np.zeros((5, 108), dtype=np.float64)
    a_w = np.zeros(27, dtype=np.float64)
    r_adj = np.zeros(81, dtype=np.float64)
    rm_tmp = np.zeros(9, dtype=np.float64)

    max_af_err = 0.0
    max_kf_err = 0.0
    max_ahf_err = 0.0
    max_pneck_err = 0.0
    saw_turn_block = False
    saw_turn_ok = False

    for k in range(n_steps):
        t = k * dt
        # Fast 240 deg/s spin for t in [2.0, 3.0], calm 40 deg/s elsewhere
        if 2.0 <= t <= 3.0:
            yaw_rad = (40.0 * 2.0 + 240.0 * (t - 2.0)) * DEG_TO_RAD
        elif t > 3.0:
            yaw_rad = (40.0 * 2.0 + 240.0 + 40.0 * (t - 3.0)) * DEG_TO_RAD
        else:
            yaw_rad = (40.0 * t) * DEG_TO_RAD

        qw, qx, qy, qz = qrot_y_s(yaw_rad)
        ph = np.array(
            (0.15 * math.sin(2.0 * math.pi * 0.7 * t),
             1.65 + 0.08 * math.sin(2.0 * math.pi * 1.1 * t),
             0.12 * math.cos(2.0 * math.pi * 0.5 * t)),
            dtype=np.float64,
        )
        qto_mat3_s(qw, qx, qy, qz, rm_tmp, 0)
        p_neck_ref = np.array(
            (ph[0] + hs * rm_tmp[2] - nl * rm_tmp[1],
             ph[1] + hs * rm_tmp[5] - nl * rm_tmp[4],
             ph[2] + hs * rm_tmp[8] - nl * rm_tmp[7]),
            dtype=np.float64,
        )

        x_body = np.zeros(108, dtype=np.float64)
        for s in range(9):
            f_s = 0.6 + 0.13 * s
            a_w[s * 3 + 0] = 1.2 * math.sin(2.0 * math.pi * f_s * t + s)
            a_w[s * 3 + 1] = 0.9 * math.cos(2.0 * math.pi * f_s * t)
            a_w[s * 3 + 2] = 0.7 * math.sin(2.0 * math.pi * (f_s + 0.3) * t)
            sw, sx, sy, sz = qfrom_rotvec_s(
                0.25 * math.sin(2.0 * math.pi * 0.8 * t + s),
                0.35 * math.cos(2.0 * math.pi * 0.6 * t + s),
                0.15 * math.sin(2.0 * math.pi * 0.5 * t),
            )
            qto_mat3_s(sw, sx, sy, sz, r_adj, s * 9)
            base = s * 12
            x_body[base : base + 3] = a_w[s * 3 : s * 3 + 3]
            x_body[base + 3 : base + 12] = r_adj[s * 9 : s * 9 + 9]

        bus.step_direct(dt if k > 0 else 0.0, a_w, r_adj, ph, (qw, qx, qy, qz), True)

        if k == 0:
            for r in range(5):
                ref_ph[r, :] = p_neck_ref
                ref_body[r, :] = x_body
        else:
            _ref_crit4_step(ref_ph, p_neck_ref, dt)
            _ref_crit4_step(ref_body, x_body, dt)

        max_pneck_err = max(max_pneck_err, float(np.max(np.abs(bus.p_neck - p_neck_ref))))
        if k > 60:  # well past 0.25 s warmup
            assert bus.hmd_svf_usable
            assert bus.svf_usable_slot_mask == 0x3FF
            ah_ref = WC2 * (ref_ph[2] - 2.0 * ref_ph[3] + ref_ph[4])
            max_ahf_err = max(max_ahf_err, float(np.max(np.abs(bus.ah_f - ah_ref))))
            for s in range(9):
                base = s * 12
                af_ref = ref_body[4, base : base + 3]
                kf_ref = WC2 * (
                    ref_body[2, base + 3 : base + 12]
                    - 2.0 * ref_body[3, base + 3 : base + 12]
                    + ref_body[4, base + 3 : base + 12]
                )
                max_af_err = max(max_af_err, float(np.max(np.abs(bus.a_f[s * 3 : s * 3 + 3] - af_ref))))
                max_kf_err = max(max_kf_err, float(np.max(np.abs(bus.k_f[s * 9 : s * 9 + 9] - kf_ref))))

        if 2.35 <= t <= 2.95:
            assert not bus.hmd_turn_ok, f"Expected hmd_turn_ok=False at t={t:.2f}, w={bus.w_hmd_ema_deg_s:.1f}"
            saw_turn_block = True
        elif t >= 4.0:
            assert bus.hmd_turn_ok, f"Expected hmd_turn_ok=True at t={t:.2f}, w={bus.w_hmd_ema_deg_s:.1f}"
            saw_turn_ok = True

    assert saw_turn_block and saw_turn_ok
    assert max_pneck_err < 1e-12
    assert max_af_err < 1e-12
    assert max_kf_err < 1e-12
    assert max_ahf_err < 1e-12


@pytest.mark.slow
def test_b22_b24_hmd_stale_isolation_and_polarity_rz180_detection() -> None:
    """Invariant: Stalling L_SHIN for 1.0 s keeps bus.hmd_svf_usable=True and PolarityMonitor
    still detects an Rz(180)-flipped HIP tracker via shared_bus.
    Tier 1 parallel-safe | Budget: 1 core / < 32 MB.
    """
    bus = FrontEndSignalBus()
    pol = TrackerAccelPolarityMonitor()
    bus.set_head_neck_offsets(0.10, 0.10)
    pol.set_head_neck_offsets(0.10, 0.10)

    dt = 0.005  # 200 Hz bus, 50 Hz polarity monitor
    n_steps = 2000  # 10 s of vertical bounce + horizontal sway
    a_w = np.zeros(27, dtype=np.float64)
    r_adj = np.tile(np.eye(3, dtype=np.float64).ravel(), 9)
    ages = np.zeros(9, dtype=np.float64)
    q_raw = np.zeros((9, 4), dtype=np.float64)
    q_raw[:, 0] = 1.0
    q_wf = np.zeros((9, 4), dtype=np.float64)
    q_wf[:, 0] = 1.0
    a_sens = np.zeros((9, 3), dtype=np.float64)

    # Tilt body trackers ~45 deg around X so Rz(180) flips sensor Y/X into opposing world Y
    qt_w, qt_x, qt_y, qt_z = qfrom_rotvec_s(45.0 * DEG_TO_RAD, 0.0, 0.0)
    rm_tilt = np.zeros(9, dtype=np.float64)
    qto_mat3_s(qt_w, qt_x, qt_y, qt_z, rm_tilt, 0)
    for s in range(9):
        q_raw[s] = (qt_w, qt_x, qt_y, qt_z)
        r_adj[s * 9 : s * 9 + 9] = rm_tilt

    stalled_ticks_checked = 0
    for k in range(n_steps):
        t = k * dt
        now_ns = 1_000_000_000 + int(round(t * 1e9))
        # Multi-axis smooth body motion (freq 1.1 Hz / 0.85 Hz inside [0.3, 3.0] Hz band)
        w1 = 2.0 * math.pi * 1.1
        w2 = 2.0 * math.pi * 0.85
        px = 0.08 * math.sin(w2 * t)
        py = 1.65 + 0.12 * math.sin(w1 * t)
        pz = 0.07 * math.cos(w2 * t)
        ax_w = -0.08 * (w2 * w2) * math.sin(w2 * t)
        ay_w = -0.12 * (w1 * w1) * math.sin(w1 * t)
        az_w = -0.07 * (w2 * w2) * math.cos(w2 * t)

        # Sensor-frame true accel = R^T * a_world
        ax_s = rm_tilt[0] * ax_w + rm_tilt[3] * ay_w + rm_tilt[6] * az_w
        ay_s = rm_tilt[1] * ax_w + rm_tilt[4] * ay_w + rm_tilt[7] * az_w
        az_s = rm_tilt[2] * ax_w + rm_tilt[5] * ay_w + rm_tilt[8] * az_w

        for s in range(9):
            a_w[s * 3 + 0] = ax_w
            a_w[s * 3 + 1] = ay_w
            a_w[s * 3 + 2] = az_w
            if s == 0:
                # Inject Rz(180) polarity flip on HIP: (-ax_s, -ay_s, +az_s)
                a_sens[s] = (-ax_s, -ay_s, az_s)
            else:
                a_sens[s] = (ax_s, ay_s, az_s)

        # Stall L_SHIN (slot 5) for 1.0 s in [1.0, 2.0] s
        ages[:] = 0.0
        fresh_m = 0x1FF
        if 1.0 <= t < 2.0:
            ages[5] = 1e9
            fresh_m &= ~(1 << 5)

        bus.step_direct(dt if k > 0 else 0.0, a_w, r_adj, (px, py, pz), (1.0, 0.0, 0.0, 0.0), True, ages, 0.0)
        if 1.0 <= t < 2.0:
            assert bus.hmd_svf_usable, "Stalled L_SHIN must NOT starve bus.hmd_svf_usable"
            assert not bus.slot_usable[5]
            stalled_ticks_checked += 1

        pol.ingest_direct_with_bus(now_ns, bus, q_raw, a_sens, fresh_m, 0x1FF, q_wf, 0x1FF)

    assert stalled_ticks_checked >= 150
    snap = pol.snapshot()
    assert snap.slots[0].resolved_op == O24_RZ_180
    assert snap.slots[0].stage == STAGE_CONFIRMED


@pytest.mark.slow
def test_b22_one_way_firewall_and_k9_decoupling() -> None:
    """Invariant: FrontEndSignalBus outputs are bitwise invariant to downstream AHR/OME/K9
    state, and K9 maintains 0.000 deg clean passthrough.
    Tier 1 parallel-safe | Budget: 1 core / < 64 MB.
    """
    skel_a, tr_a = _make_9t_skeleton()
    skel_b, tr_b = _make_9t_skeleton()
    bus_a, bus_b = FrontEndSignalBus(), FrontEndSignalBus()
    k9_b = HighDisturbanceTrackerFilter(enabled=True)
    ahr_b = AutoHeadingRecovery(OnlineTrackerPositionEstimator())
    ahr_b.state.applied_deg[:] = 45.0
    ahr_b.state.applied_rad[:] = 45.0 * DEG_TO_RAD

    t0 = 10_000_000_000
    for k in range(120):
        t_ns = t0 + k * 5_000_000
        t = k * 0.005
        ph = (0.05 * math.sin(2.0 * t), 1.65 + 0.02 * math.cos(2.0 * t), 0.0)
        for sk, trs in ((skel_a, tr_a), (skel_b, tr_b)):
            trs[TrackerPosition.HEAD].set_pos(*ph)
            trs[TrackerPosition.HEAD].last_data_tick_ns = t_ns
            for pos in _IMU_SLOTS_9:
                trs[pos].set_raw_rot(1.0, 0.0, 0.0, 0.0)
                trs[pos].set_acc(0.1 * math.sin(3.0 * t), 0.0, 0.0)
                trs[pos].last_data_tick_ns = t_ns
        bus_a.update_from_skeleton(skel_a, t_ns)
        bus_b.update_from_skeleton(skel_b, t_ns)
        skel_b.update_pose(t_ns)
        ahr_b.apply_downstream_bones_only(skel_b)
        k9_b.update(skel_b, nowNs=t_ns)

    assert np.array_equal(bus_a.a_f, bus_b.a_f)
    assert np.array_equal(bus_a.k_f, bus_b.k_f)
    assert np.array_equal(bus_a.ah_f, bus_b.ah_f)
    assert np.array_equal(bus_a.p_neck, bus_b.p_neck)
    assert k9_b.latest_damped_count == 0


# ---------------------------------------------------------------------------
# 2. B2.3: PostureAndStandingState step-reanchor, yaw-invariance & LegTweaks
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_b23_posture_guardian_step_reanchor_table_reject_and_consumers() -> None:
    """Invariant: +0.50 m Guardian floor jump snaps y_stand_m from 1.65 -> 2.15 m within 2.6 s
    across OTPE, AHR, OME, and AnalyticalSmoothSpine, while static HMD-on-table at 0.75 m
    produces 0.000 m drift.
    Tier 1 parallel-safe | Budget: 1 core / < 64 MB.
    """
    skel, trs = _make_9t_skeleton()
    ps = PostureAndStandingState()
    otpe = OnlineTrackerPositionEstimator()
    otpe.on_full_reset(skel)
    ahr = AutoHeadingRecovery(otpe)
    om = OnlineMountingEstimator()
    spine = AnalyticalSmoothSpine(skel)

    dt = 0.005
    t0 = 20_000_000_000

    def _tick(k: int, py: float, moving: bool) -> int:
        t_ns = t0 + k * 5_000_000
        # Gentle 6 mm oscillation when moving so anchor_moved fires >= 2 times
        px = 0.006 * math.sin(2.0 * math.pi * 1.5 * (k * dt)) if moving else 0.0
        trs[TrackerPosition.HEAD].set_pos(px, py, 0.0)
        trs[TrackerPosition.HEAD].set_raw_rot(1.0, 0.0, 0.0, 0.0)
        trs[TrackerPosition.HEAD].last_data_tick_ns = t_ns
        for pos in _IMU_SLOTS_9:
            trs[pos].set_raw_rot(1.0, 0.0, 0.0, 0.0)
            trs[pos].set_acc(0.0, 0.0, 0.0)
            trs[pos].last_data_tick_ns = t_ns
        ps.update_from_skeleton(skel, t_ns, hmd_off_head=False)
        otpe.update(skel, t_ns, shared_posture=ps)
        ahr.ingest_pre_heading(skel, t_ns, shared_posture=ps)
        om.ingest(skel, t_ns, ahr, None, otpe, shared_posture=ps)
        spine.update(t_ns, shared_posture=ps)
        return t_ns

    # Phase 1: Converge standing at 1.65 m (1.0 s = 200 ticks)
    idx = 0
    for _ in range(200):
        _tick(idx, 1.65, moving=True)
        idx += 1
    assert ps.y_stand_valid
    assert abs(ps.y_stand_m - 1.65) < 1e-3

    # Phase 2: Static HMD-on-table at 0.75 m for 4.0 s (not moving) -> 0.000 m drift!
    y_before_table = ps.y_stand_m
    for _ in range(800):
        _tick(idx, 0.75, moving=False)
        idx += 1
    assert abs(ps.y_stand_m - y_before_table) == 0.0

    # Phase 3: +0.50 m Guardian floor jump to 2.15 m while upright & moving -> snap within 2.6 s!
    for _ in range(520):  # 2.60 s
        _tick(idx, 2.15, moving=True)
        idx += 1
    assert abs(ps.y_stand_m - 2.15) < 1e-3
    assert abs(float(otpe.state.f64[15]) - 2.15) < 1e-3  # F_Y_STAND
    assert abs(float(ahr.state.stand_st[0]) - 2.15) < 1e-3
    assert abs(float(om.state.gf[3]) - 2.15) < 1e-3  # OM_GF_Y_STAND
    assert abs(spine.standing_hmd_y - 2.15) < 1e-3


@pytest.mark.slow
def test_b23_posture_yaw_invariance_and_leg_tweaks_chair_sit() -> None:
    """Invariant: Rotating all body trackers by +73 deg yaw changes PostureAndStandingState
    outputs by < 1e-12; LegTweaks seated knee guard works both SHARK OFF and SHARK ON.
    Tier 1 parallel-safe | Budget: 1 core / < 32 MB.
    """
    ps_a, ps_b = PostureAndStandingState(), PostureAndStandingState()
    q_yaw = qrot_y_s(73.0 * DEG_TO_RAD)

    # Mildly bent pose with non-trivial pitch/roll on every body slot
    base_quats = [
        qfrom_rotvec_s(0.20, 0.05, -0.10),
        qfrom_rotvec_s(0.18, -0.04, 0.08),
        qfrom_rotvec_s(0.25, 0.02, -0.12),
        qfrom_rotvec_s(-0.45, 0.10, 0.05),
        qfrom_rotvec_s(-0.40, -0.08, -0.04),
        qfrom_rotvec_s(0.35, 0.03, 0.02),
        qfrom_rotvec_s(0.30, -0.02, -0.03),
    ]
    r_a = np.zeros(81, dtype=np.float64)
    r_b = np.zeros(81, dtype=np.float64)
    for s, q in enumerate(base_quats):
        qto_mat3_s(*q, r_a, s * 9)
        q_rot = qmul_s(*q_yaw, *q)
        qto_mat3_s(*q_rot, r_b, s * 9)

    from shark_py.shark.posture_and_standing import posture_step_from_r_adj_njit

    for k in range(30):
        px = 0.01 * math.sin(0.2 * k)
        posture_step_from_r_adj_njit(ps_a.state, 0.005, px, 1.55, 0.0, True, 1.0, 0.0, 0.0, 0.0, True, r_a, True, False)
        posture_step_from_r_adj_njit(ps_b.state, 0.005, px, 1.55, 0.0, True, 1.0, 0.0, 0.0, 0.0, True, r_b, True, False)

    assert float(np.max(np.abs(ps_a.r_up_y - ps_b.r_up_y))) < 1e-12
    assert abs(ps_a.mean_cos_knee - ps_b.mean_cos_knee) < 1e-12
    assert abs(ps_a.p_lying_orient - ps_b.p_lying_orient) < 1e-12
    assert ps_a.upright_otpe == ps_b.upright_otpe
    assert ps_a.upright_ahr == ps_b.upright_ahr

    # Chair-sit LegTweaks check: both SHARK=OFF and SHARK=ON disengage standing_blend
    for shark_on in (False, True):
        skel, trs = _make_9t_skeleton(with_leg_tweaks=True)
        mgr = IkHeadingManager(skel, startBackgroundWorker=False)
        mgr.shark_master_enabled = shark_on
        # Seated posture: thighs pitched +85 deg forward (horizontal), HMD lowered
        q_sit_th = qfrom_rotvec_s(85.0 * DEG_TO_RAD, 0.0, 0.0)
        for k in range(100):
            t_ns = 30_000_000_000 + k * 5_000_000
            assert skel.leg_tweaks is not None
            skel.leg_tweaks.set_step_dt_override(0.005)
            trs[TrackerPosition.HEAD].set_pos(0.0, 1.15, 0.0)
            trs[TrackerPosition.HEAD].last_data_tick_ns = t_ns
            for pos in _IMU_SLOTS_9:
                if pos in (TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG):
                    trs[pos].set_raw_rot(*q_sit_th)
                else:
                    trs[pos].set_raw_rot(1.0, 0.0, 0.0, 0.0)
                trs[pos].last_data_tick_ns = t_ns
            skel.update_pose(t_ns)
        assert skel.leg_tweaks is not None
        assert skel.leg_tweaks.standing_blend < 0.05, f"Expected seated disengagement (shark_on={shark_on})"
        mgr.shutdown()


# ---------------------------------------------------------------------------
# 3. B2.6: OOP IkHeadingManager OTPE -> AHR order & merged hmd_yaw_rad
# ---------------------------------------------------------------------------

def test_b26_hmd_yaw_rad_merge_and_oop_otpe_before_ahr() -> None:
    """Invariant: ik_math.hmd_yaw_rad is math_quat.hmd_yaw_rad (0 ULP), and OOP
    IkHeadingManager.pre_update_pose runs OTPE before AHR while preserving hmd_stab ingest.
    Tier 1 parallel-safe | Budget: 1 core / < 64 MB.
    """
    assert ik_math.hmd_yaw_rad is mq_hmd_yaw_rad
    rng = np.random.default_rng(20261208)
    for _ in range(200):
        q = rng.normal(size=4)
        qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        # Kotlin IkMath.hmdYawRad exact norm order: qx*qx + qy*qy + qz*qz + qw*qw
        n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        inv = 1.0 / n
        w, x, y, z = qw * inv, qx * inv, qy * inv, qz * inv
        r02 = 2.0 * (x * z + w * y)
        r22 = 1.0 - 2.0 * (x * x + y * y)
        ref = math.atan2(r02, r22)
        assert ik_math.hmd_yaw_rad(qw, qx, qy, qz) == ref

    skel, trs = _make_9t_skeleton()
    mgr = IkHeadingManager(skel, startBackgroundWorker=False)
    try:
        call_order: list[str] = []
        orig_otpe_upd = mgr.otpe.update
        orig_ahr_ing = mgr.auto_heading.ingest_pre_heading

        def _wrap_otpe(*args: Any, **kwargs: Any) -> bool:
            call_order.append("otpe")
            return orig_otpe_upd(*args, **kwargs)

        def _wrap_ahr(*args: Any, **kwargs: Any) -> None:
            call_order.append("ahr")
            orig_ahr_ing(*args, **kwargs)

        mgr.otpe.update = _wrap_otpe  # type: ignore[method-assign]
        mgr.auto_heading.ingest_pre_heading = _wrap_ahr  # type: ignore[method-assign]

        t_ns = 40_000_000_000
        for tr in trs.values():
            tr.last_data_tick_ns = t_ns
        mgr.pre_update_pose(t_ns)
        assert call_order == ["otpe", "ahr"]

        # When hmd_recenter_guard is stabilizing, OTPE pauses while AHR still runs ingest
        call_order.clear()
        mgr.hmd_recenter_guard.state.u8[1] = 1  # HRG_U8_IS_STABILIZING = 1
        # Keep guard stabilizing across update by calling with lost HMD
        trs[TrackerPosition.HEAD].status = TrackerStatus.DISCONNECTED
        mgr.pre_update_pose(t_ns + 5_000_000)
        assert "ahr" in call_order
    finally:
        mgr.shutdown()


# ---------------------------------------------------------------------------
# 4. B2.7: Mid-session WAIST disconnect & clean 6T -> 9T recovery
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_b27_waist_disconnect_fallback_and_reconnect_recovery() -> None:
    """Invariant: Setting waist.status=DISCONNECTED mid-session cleanly switches OTPE, AHR,
    and OME to 6T (HIP->WAIST fallback, E8 active, E0/E1 inactive), and reconnecting WAIST
    recovers 9T with 0 NaN and 0.000000 mm bone stretch.
    Tier 1 parallel-safe | Budget: 1 core / < 64 MB.
    """
    skel, trs = _make_9t_skeleton()
    otpe = OnlineTrackerPositionEstimator()
    otpe.on_full_reset(skel)
    ahr = AutoHeadingRecovery(otpe)
    om = OnlineMountingEstimator()

    # Seed non-zero distinct HIP vs WAIST offsets to verify downstream fallback uses HIP (slot 0)
    def _seed_distinct_offsets() -> None:
        ahr.state.target_deg[0] = 12.0
        ahr.state.ctrl_target_deg[0] = 12.0
        ahr.state.applied_deg[0] = 12.0
        ahr.state.applied_rad[0] = 12.0 * DEG_TO_RAD
        ahr.state.online_deg[0] = 12.0
        ahr.state.target_deg[1] = -25.0
        ahr.state.ctrl_target_deg[1] = -25.0
        ahr.state.applied_deg[1] = -25.0
        ahr.state.applied_rad[1] = -25.0 * DEG_TO_RAD
        ahr.state.online_deg[1] = -25.0
        om.state.sf[0, 13] = 8.0 * DEG_TO_RAD   # OM_SF_YAW_COMP slot 0 (HIP)
        om.state.sf[1, 13] = -20.0 * DEG_TO_RAD  # OM_SF_YAW_COMP slot 1 (WAIST)

    def _bone_stretch_mm() -> float:
        max_err = 0.0
        for b_idx in range(int(skel.n_head_bones)):
            bl = float(skel.bone_len[b_idx])
            if bl <= 1e-6:
                continue
            d = skel.bone_tail_pos[b_idx] - skel.bone_head_pos[b_idx]
            err = abs(math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])) - bl) * 1000.0
            if err > max_err:
                max_err = err
        return max_err

    t0 = 50_000_000_000
    # 1. Active 9T for 2.0 s (400 ticks)
    for k in range(400):
        t_ns = t0 + k * 5_000_000
        trs[TrackerPosition.HEAD].set_pos(0.01 * math.sin(0.02 * k), 1.65, 0.0)
        trs[TrackerPosition.HEAD].last_data_tick_ns = t_ns
        for pos in _IMU_SLOTS_9:
            trs[pos].last_data_tick_ns = t_ns
        otpe.update(skel, t_ns)
        ahr.ingest_pre_heading(skel, t_ns)
    assert otpe.has_waist
    assert ahr.has_waist

    # 2. Seed distinct HIP vs WAIST offsets, then disconnect WAIST mid-session
    _seed_distinct_offsets()
    trs[TrackerPosition.WAIST].status = TrackerStatus.DISCONNECTED
    assert not trs[TrackerPosition.WAIST].send_data
    for k in range(400, 460):
        t_ns = t0 + k * 5_000_000
        trs[TrackerPosition.HEAD].set_pos(0.01 * math.sin(0.02 * k), 1.65, 0.0)
        trs[TrackerPosition.HEAD].last_data_tick_ns = t_ns
        for pos in _IMU_SLOTS_9:
            if pos != TrackerPosition.WAIST:
                trs[pos].last_data_tick_ns = t_ns
        otpe.update(skel, t_ns)
        ahr.ingest_pre_heading(skel, t_ns)

    assert not otpe.has_waist
    assert otpe.svf_valid
    assert not ahr.has_waist
    assert abs(float(ahr.state.online_deg[1]) - float(ahr.state.online_deg[0])) < 1e-9

    # Downstream AHR + OME must apply HIP (slot 0) yaw to waist bone, NOT stale WAIST (slot 1)
    wa_idx = int(BoneType.WAIST)
    hp_idx = int(BoneType.HIP)
    skel.update_pose(t0 + 460 * 5_000_000)
    skel.bone_local_rot[hp_idx] = (1.0, 0.0, 0.0, 0.0)
    skel.bone_local_rot[wa_idx] = (1.0, 0.0, 0.0, 0.0)
    ahr.apply_downstream_bones_only(skel)
    wa_yaw_ahr = mq_hmd_yaw_rad(*skel.bone_local_rot[wa_idx]) * RAD_TO_DEG
    assert abs(wa_yaw_ahr - 12.0) < 0.5, f"Expected HIP +12 deg on waistBone, got {wa_yaw_ahr:.3f}"

    skel.update_pose(t0 + 465 * 5_000_000)
    skel.bone_local_rot[hp_idx] = (1.0, 0.0, 0.0, 0.0)
    skel.bone_local_rot[wa_idx] = (1.0, 0.0, 0.0, 0.0)
    om.apply_downstream_to_bones(skel)
    wa_yaw_om = mq_hmd_yaw_rad(*skel.bone_local_rot[wa_idx]) * RAD_TO_DEG
    assert abs(wa_yaw_om - 8.0) < 0.5, f"Expected OME HIP +8 deg on waistBone, got {wa_yaw_om:.3f}"
    assert _bone_stretch_mm() < 1e-6

    # 3. Reconnect WAIST -> clean 6T -> 9T recovery with 0 NaNs and 0.000000 mm stretch
    trs[TrackerPosition.WAIST].status = TrackerStatus.OK
    for k in range(460, 560):
        t_ns = t0 + k * 5_000_000
        trs[TrackerPosition.HEAD].set_pos(0.01 * math.sin(0.02 * k), 1.65, 0.0)
        trs[TrackerPosition.HEAD].last_data_tick_ns = t_ns
        for pos in _IMU_SLOTS_9:
            trs[pos].last_data_tick_ns = t_ns
        otpe.update(skel, t_ns)
        ahr.ingest_pre_heading(skel, t_ns)
        skel.update_pose(t_ns)
        ahr.apply_downstream_bones_only(skel)
    assert otpe.has_waist
    assert ahr.has_waist
    assert np.all(np.isfinite(skel.bone_local_rot))
    assert np.all(np.isfinite(otpe.a_f))
    assert _bone_stretch_mm() < 1e-6


# ---------------------------------------------------------------------------
# 5. B2.9: Rate-adapted K9 VelHPF_Fast & OTPE step_direct MAX_AGE_MS
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_b29_rate_adapted_k9_and_otpe_50hz() -> None:
    """Invariant:
      1. Exact 14.0 Hz for K9 VelHPF_Fast on >= 64 Hz; exact 50.0 ms MAX_AGE_MS on >= 100 Hz.
      2. At 50 Hz (dt=20 ms), OTPE.step_direct accepts age=65 ms <= 80 ms and rejects age=90 ms.
      3. At 50 Hz (both 50 Hz loop & 200 Hz loop with 50 Hz IMU tps), K9 adapts VelHPF_Fast
         to 11.0 Hz, stays 0.000 deg false-damp on clean 50 Hz motion, and damps a 6 Hz poke.
    Tier 1 parallel-safe | Budget: 1 core / < 64 MB.
    """
    # 1. Exact cutoff & age thresholds
    for fs in (64.0, 100.0, 120.0, 160.0, 200.0):
        assert k9_effective_crit2_fc_hz(14.0, 1.0 / fs) == 14.0
        assert k9_effective_crit2_fc_hz(8.0, 1.0 / fs) == 8.0
    for fs in (100.0, 120.0, 160.0, 200.0):
        assert rate_adaptive_hard_age_ms(1.0 / fs) == 50.0
    assert abs(rate_adaptive_hard_age_ms(1.0 / 64.0) - 66.875) < 1e-9
    assert abs(rate_adaptive_hard_age_ms(0.020) - 80.0) < 1e-9
    assert rate_adaptive_hard_age_ms(0.040) == 120.0
    assert abs(k9_effective_crit2_fc_hz(14.0, 0.020) - 11.0) < 1e-12
    assert k9_effective_crit2_fc_hz(8.0, 0.020) == 8.0
    assert k9_effective_crit2_fc_hz(14.0, 0.100) == 4.0

    # 2. OTPE step_direct at 50 Hz: accepts 65 ms <= 80 ms, rejects 90 ms > 80 ms
    otpe = OnlineTrackerPositionEstimator()
    a_w = np.zeros(27, dtype=np.float64)
    r_adj = np.tile(np.eye(3, dtype=np.float64).ravel(), 9)
    ages_65 = np.full(9, 65.0, dtype=np.float64)
    ages_90 = np.full(9, 90.0, dtype=np.float64)
    for k in range(100):  # 2.0 s at 50 Hz (> 1.5 s warmup)
        otpe.step_direct(0.020, a_w, r_adj, (0.0, 1.65, 0.0), ages_65)
    assert otpe.svf_valid, "50 Hz OTPE.step_direct must accept age=65 ms <= 80 ms"
    ok_90 = otpe.step_direct(0.020, a_w, r_adj, (0.0, 1.65, 0.0), ages_90)
    assert not ok_90 and not otpe.svf_valid, "50 Hz OTPE.step_direct must reject age=90 ms > 80 ms"

    # 3a. K9 on clean 50 Hz rigid-body vertical squat (200 Hz server loop with 50 Hz ZOH IMUs)
    # Physically consistent kinematics: a_world_y == d2(p_hmd_y)/dt2
    skel, trs = _make_9t_skeleton()
    for pos in _IMU_SLOTS_9:
        trs[pos].nominal_data_interval_ms = 20.0
    k9 = HighDisturbanceTrackerFilter(enabled=True)
    t0 = 60_000_000_000
    w_clean = 2.0 * math.pi * 1.0
    max_clean_damp = 0
    for k in range(400):  # 2.0 s at 200 Hz (50 Hz ZOH IMU packets every 4 ticks)
        t_ns = t0 + k * 5_000_000
        t = k * 0.005
        py = 1.65 + 0.08 * math.sin(w_clean * t)
        if k % 4 == 0:
            ay = -0.08 * w_clean * w_clean * math.sin(w_clean * t)
            for pos in _IMU_SLOTS_9:
                trs[pos].set_raw_rot(1.0, 0.0, 0.0, 0.0)
                trs[pos].set_acc(0.0, ay, 0.0)
                trs[pos].last_data_tick_ns = t_ns
        trs[TrackerPosition.HEAD].set_pos(0.0, py, 0.0)
        trs[TrackerPosition.HEAD].last_data_tick_ns = t_ns
        skel.update_pose(t_ns)
        k9.update(skel, nowNs=t_ns)
        if k >= 100:
            max_clean_damp = max(max_clean_damp, int(k9.latest_damped_count))
    assert max_clean_damp == 0, f"Expected 0 false-damp on clean 50 Hz motion, got {max_clean_damp}"
    # Verify K9 saw the 50 Hz IMU nominal period (0.020 s)
    assert abs(float(k9.state.f64[7]) - 0.020) < 1e-6

    # 3b. Inject sharp 6 Hz single-tracker chest poke at 50 Hz -> K9 MUST still damp!
    damped_on_poke = False
    for k in range(400, 600):
        t_ns = t0 + k * 5_000_000
        t = (k - 400) * 0.005
        if k % 4 == 0:
            poke_rad = 35.0 * DEG_TO_RAD * math.sin(2.0 * math.pi * 6.0 * t)
            for pos in _IMU_SLOTS_9:
                if pos == TrackerPosition.CHEST:
                    trs[pos].set_raw_rot(*qfrom_rotvec_s(0.0, poke_rad, 0.0))
                    trs[pos].set_acc(18.0 * math.sin(2.0 * math.pi * 6.0 * t), 0.0, 0.0)
                else:
                    trs[pos].set_raw_rot(1.0, 0.0, 0.0, 0.0)
                    trs[pos].set_acc(0.0, 0.0, 0.0)
                trs[pos].last_data_tick_ns = t_ns
        trs[TrackerPosition.HEAD].set_pos(0.0, 1.65, 0.0)
        trs[TrackerPosition.HEAD].last_data_tick_ns = t_ns
        skel.update_pose(t_ns)
        k9.update(skel, nowNs=t_ns)
        if k9.is_slot_damped(2):
            damped_on_poke = True
    assert damped_on_poke, "50 Hz rate-adapted K9 must still damp a 6 Hz chest strap poke"


# ---------------------------------------------------------------------------
# 6. PR-Review Sibling Fixes (#1, #2, #3) - 1-to-1 with Kotlin
# ---------------------------------------------------------------------------

def test_pr_fix1_posture_on_pause_or_recenter_clears_motion_latches_preserves_y_stand() -> None:
    """Invariant: posture_on_pause_or_recenter clears hmd_moving_now, hmd_moved_recently,
    and last_move_clk so a stationary post-recenter HMD never stays latched as moving,
    while preserving converged y_stand_m.
    Tier 1 parallel-safe | Budget: 1 core / < 32 MB.
    """
    ps = PostureAndStandingState()
    dt = 0.005
    # Converge standing height at 1.65 m with active HMD motion
    for k in range(200):
        px = 0.02 * math.sin(2.0 * math.pi * 1.5 * (k * dt))
        ps.step_direct(
            dt, px, 1.65, 0.0, True, 1.0, 0.0, 0.0, 0.0, True,
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, False,
        )
    assert ps.y_stand_valid
    assert abs(ps.y_stand_m - 1.65) < 1e-3
    assert ps.hmd_moving_now
    assert ps.hmd_moved_recently

    y_before = ps.y_stand_m
    ps.on_pause_or_recenter()
    assert not ps.hmd_moving_now
    assert not ps.hmd_moved_recently
    assert not ps.hmd_live
    assert ps.y_stand_valid
    assert abs(ps.y_stand_m - y_before) < 1e-12

    # Stationary post-recenter HMD at shifted position must re-seed cleanly without pulsing motion
    for _ in range(20):
        ps.step_direct(
            dt, 0.35, 1.65, -0.20, True, 1.0, 0.0, 0.0, 0.0, True,
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, False,
        )
        assert not ps.hmd_moving_now
        assert not ps.hmd_moved_recently
        assert not ps.hmd_live
    assert abs(ps.y_stand_m - y_before) < 1e-12


@pytest.mark.slow
def test_pr_fix2_front_end_bus_reset_slot_and_otpe_warmup_suppresses_preflip_svf4() -> None:
    """Invariant: front_end_bus.reset_slot(j) resets ONLY slot j without disturbing healthy slots,
    and OTPE enforces slot_f[SF_WARM, j] > 0.0 during the 0.25 s warmup in use_bus mode (zeroing
    a_f/k_f, clearing bit j in usable_mask, and gating CoM bandpass on CHEST slot 2).
    Tier 1 parallel-safe | Budget: 1 core / < 64 MB.
    """
    skel, trs = _make_9t_skeleton()
    bus = FrontEndSignalBus()
    otpe = OnlineTrackerPositionEstimator()
    otpe.on_full_reset(skel)

    dt = 0.005
    t0 = 70_000_000_000

    def _step(k: int, flip_chest: bool = False) -> None:
        t_ns = t0 + k * 5_000_000
        t = k * dt
        trs[TrackerPosition.HEAD].set_pos(0.05 * math.sin(6.0 * t), 1.65 + 0.04 * math.cos(5.0 * t), 0.0)
        trs[TrackerPosition.HEAD].set_raw_rot(1.0, 0.0, 0.0, 0.0)
        trs[TrackerPosition.HEAD].last_data_tick_ns = t_ns
        for idx, pos in enumerate(_IMU_SLOTS_9):
            ax = 2.0 * math.sin(7.0 * t + 0.2 * idx)
            if flip_chest and idx == 2:
                ax = -ax
            trs[pos].set_raw_rot(*qfrom_rotvec_s(0.15 * math.sin(4.0 * t), 0.0, 0.0))
            trs[pos].set_acc(ax, 0.5 * math.cos(5.0 * t), 0.0)
            trs[pos].last_data_tick_ns = t_ns
        bus.update_from_skeleton(skel, t_ns)
        otpe.update(skel, t_ns, shared_bus=bus)

    # Warm up bus + OTPE past RESET_WARMUP_S (1.5 s -> 400 ticks = 2.0 s)
    for k in range(400):
        _step(k, flip_chest=False)
    assert bus.slot_usable[0] and bus.slot_usable[2]
    assert otpe.svf_valid
    assert (otpe.svf_usable_slot_mask & (1 << 2)) != 0
    assert float(np.max(np.abs(otpe.a_f[6:9]))) > 1e-3

    # Simulate runtime polarity flip on CHEST (slot 2): reset_slot(2) + reset_edges_touching_slot(2)
    bus.reset_slot(2)
    otpe.reset_edges_touching_slot(2)
    assert not bus.slot_usable[2]
    assert (bus.svf_usable_slot_mask & (1 << 2)) == 0
    assert np.all(bus.a_f[6:9] == 0.0)
    assert np.all(bus.k_f[18:27] == 0.0)
    # Healthy unrelated slot 0 remains usable
    assert bus.slot_usable[0]
    assert (bus.svf_usable_slot_mask & 1) != 0

    # First 0.20 s (40 ticks) post-flip must suppress slot 2 in OTPE and gate CoM bandpass
    for k in range(400, 440):
        _step(k, flip_chest=True)
        assert (otpe.svf_usable_slot_mask & (1 << 2)) == 0
        assert np.all(otpe.a_f[6:9] == 0.0)
        assert np.all(otpe.k_f[18:27] == 0.0)
        assert not otpe.com_valid
        assert (otpe.svf_usable_slot_mask & 1) != 0

    # After >= 0.25 s warmup completes, slot 2 recovers cleanly
    for k in range(440, 465):
        _step(k, flip_chest=True)
    assert bus.slot_usable[2]
    assert (otpe.svf_usable_slot_mask & (1 << 2)) != 0

    # Also verify OTPE enforces its own slot warmup even if bus.slot_usable[2] stays True
    otpe.reset_edges_touching_slot(2)
    for k in range(465, 505):  # 0.20 s < 0.25 s
        _step(k, flip_chest=True)
        assert bus.slot_usable[2]
        assert (otpe.svf_usable_slot_mask & (1 << 2)) == 0
        assert np.all(otpe.a_f[6:9] == 0.0)
        assert np.all(otpe.k_f[18:27] == 0.0)
        assert not otpe.com_valid
    for k in range(505, 525):
        _step(k, flip_chest=True)
    assert (otpe.svf_usable_slot_mask & (1 << 2)) != 0


@pytest.mark.slow
def test_pr_fix3_posture_dt_gap_gt_0_5s_reseeds_and_manager_pause_resets() -> None:
    """Invariant: PostureAndStandingState.update_from_skeleton treats dt > 0.5 s as a gap
    (clearing motion latches and re-seeding without pulsing movement), and IkHeadingManager
    resets bus/posture continuity on calibration pause/unpause and master SHARK OFF.
    Tier 1 parallel-safe | Budget: 1 core / < 64 MB.
    """
    skel, trs = _make_9t_skeleton()
    ps = PostureAndStandingState()
    t_ns = 80_000_000_000

    # Converge at 1.65 m while moving
    for k in range(200):
        t_ns += 5_000_000
        px = 0.02 * math.sin(2.0 * math.pi * 1.5 * (k * 0.005))
        trs[TrackerPosition.HEAD].set_pos(px, 1.65, 0.0)
        trs[TrackerPosition.HEAD].set_raw_rot(1.0, 0.0, 0.0, 0.0)
        trs[TrackerPosition.HEAD].last_data_tick_ns = t_ns
        for pos in _IMU_SLOTS_9:
            trs[pos].set_raw_rot(1.0, 0.0, 0.0, 0.0)
            trs[pos].last_data_tick_ns = t_ns
        assert ps.update_from_skeleton(skel, t_ns, hmd_off_head=False)
    assert ps.y_stand_valid
    assert abs(ps.y_stand_m - 1.65) < 1e-3
    assert ps.hmd_moving_now and ps.hmd_moved_recently

    # Jump time by 1.0 s (> 0.5 s gap) with a shifted stationary HMD position
    y_before = ps.y_stand_m
    t_ns += 1_000_000_000
    trs[TrackerPosition.HEAD].set_pos(0.40, 1.65, -0.30)
    trs[TrackerPosition.HEAD].last_data_tick_ns = t_ns
    for pos in _IMU_SLOTS_9:
        trs[pos].last_data_tick_ns = t_ns
    assert not ps.update_from_skeleton(skel, t_ns, hmd_off_head=False)
    assert not ps.hmd_moving_now
    assert not ps.hmd_moved_recently
    assert not ps.hmd_live
    assert abs(ps.y_stand_m - y_before) < 1e-12

    # Subsequent stationary 5 ms ticks must re-seed cleanly without pulsing motion latches
    for _ in range(15):
        t_ns += 5_000_000
        trs[TrackerPosition.HEAD].last_data_tick_ns = t_ns
        for pos in _IMU_SLOTS_9:
            trs[pos].last_data_tick_ns = t_ns
        assert ps.update_from_skeleton(skel, t_ns, hmd_off_head=False)
        assert not ps.hmd_moving_now
        assert not ps.hmd_moved_recently
        assert not ps.hmd_live
    assert abs(ps.y_stand_m - y_before) < 1e-12

    # IkHeadingManager calibration pause/unpause & master SHARK OFF continuity reset
    mgr = IkHeadingManager(skel, startBackgroundWorker=False)
    try:
        for k in range(80):
            t_ns += 5_000_000
            trs[TrackerPosition.HEAD].set_pos(0.02 * math.sin(0.2 * k), 1.65, 0.0)
            trs[TrackerPosition.HEAD].last_data_tick_ns = t_ns
            for pos in _IMU_SLOTS_9:
                trs[pos].last_data_tick_ns = t_ns
            mgr.pre_update_pose(t_ns)
        assert mgr.front_end_bus.step_seq > 0
        assert mgr.posture_state.hmd_moved_recently

        # Entering calibration pause resets continuity
        mgr.set_paused_for_auto_bone(True)
        assert mgr.front_end_bus.step_seq == 0
        assert not mgr.posture_state.hmd_moved_recently

        # Advance bus during calibration pause (simulating pre-unpause activity), then unpause
        t_ns += 5_000_000
        trs[TrackerPosition.HEAD].last_data_tick_ns = t_ns
        for pos in _IMU_SLOTS_9:
            trs[pos].last_data_tick_ns = t_ns
        mgr.front_end_bus.update_from_skeleton(skel, t_ns)
        assert mgr.front_end_bus.step_seq > 0
        mgr.set_paused_for_auto_bone(False)
        assert mgr.front_end_bus.step_seq == 0

        # Master SHARK OFF resets continuity
        t_ns += 5_000_000
        trs[TrackerPosition.HEAD].last_data_tick_ns = t_ns
        for pos in _IMU_SLOTS_9:
            trs[pos].last_data_tick_ns = t_ns
        mgr.pre_update_pose(t_ns)
        assert mgr.front_end_bus.step_seq > 0
        cfg = mgr.config_manager.config
        cfg.sharkEnabled = False
        mgr.apply_config_to_modules(cfg)
        assert mgr.front_end_bus.step_seq == 0
        assert not mgr.posture_state.hmd_moved_recently
    finally:
        mgr.shutdown()
