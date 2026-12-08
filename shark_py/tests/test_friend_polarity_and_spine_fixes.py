"""Targeted regression tests for Fix #2A (TrackerAccelPolarityMonitor) and Fix #3 (AnalyticalSmoothSpine).

Invariants verified:
1. TrackerAccelPolarityMonitor Stage-2 mutual-excitation & amplitude-ratio gate rejects
   uncoupled chair kicks (stationary HIP while L_THIGH kicks) instead of burning the
   300-sample Stage-2 budget into STAGE_UNRESOLVABLE.
2. TrackerAccelPolarityMonitor cooldown-paced re-probing recovers from STAGE_UNRESOLVABLE
   once clean coupled walking excitation arrives (confirming exact Rz(180) and restoring
   trust), while keeping genuinely unresolvable/corrupt sensors safely quarantined
   (trusted=False, op=I) and blocking planted-shin squat Stage-1 false positives.
3. Real user1 060210-02 and 063513-01 captures confirm HIP=Rz(180) with 0 healthy FPs.
4. AnalyticalSmoothSpine enforces true hasSeparateWaist=(hip && waist), status.sendData
   on every tracker read (including L_SH 5T dropouts), and !hmdStabilizing with smooth
   20 ms ramp-back (preserving standing_hmd_y) and 0.000000 mm bone stretch.

Tier: Tier 1 (parallel-safe, zero shared mutable state).
Headroom budget: <= 1 CPU thread (OMP/OPENBLAS/MKL/NUMBA/TORCH_NUM_THREADS=1), < 256 MB RAM.
"""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shark_py.shark.analytical_smooth_spine import AnalyticalSmoothSpine
from shark_py.shark.tracker_accel_polarity import (
    O24_IDENTITY,
    O24_RZ_180,
    SLOT_LABELS,
    STAGE_CONFIRMED,
    STAGE_MONITORING,
    STAGE_QUARANTINED,
    STAGE_UNRESOLVABLE,
    TrackerAccelPolarityMonitor,
    apply_o24_vec3,
)
from shark_py.slimevr.human_skeleton import HumanSkeleton
from shark_py.slimevr.math_quat import qfrom_rotvec_s, qrot_s, qrot_y_s
from shark_py.slimevr.tracker import Tracker, TrackerDataType, TrackerPosition, TrackerStatus

REPO = Path(__file__).resolve().parents[2]


def _make_6t_skeleton(pelvis_pos: TrackerPosition = TrackerPosition.HIP, with_waist: bool = False):
    head = Tracker(id=0, name="head", position=TrackerPosition.HEAD, status=TrackerStatus.OK, is_hmd=True, has_pos=True, has_rot=True, has_acc=False, send_data=True)
    head.pos[:] = (0.0, 1.65, 0.0)
    head.rot[:] = (1.0, 0.0, 0.0, 0.0)
    head.raw_rot[:] = (1.0, 0.0, 0.0, 0.0)
    positions = [pelvis_pos, TrackerPosition.CHEST, TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG, TrackerPosition.LEFT_LOWER_LEG, TrackerPosition.RIGHT_LOWER_LEG]
    if with_waist:
        positions.insert(1, TrackerPosition.WAIST)
    body = {}
    tlist = [head]
    for idx, pos in enumerate(positions, start=1):
        tr = Tracker(id=idx, name=f"imu_{pos.name}", position=pos, status=TrackerStatus.OK, has_pos=False, has_rot=True, has_acc=True, is_imu=True, send_data=True)
        tr.rot[:] = (1.0, 0.0, 0.0, 0.0)
        tr.raw_rot[:] = (1.0, 0.0, 0.0, 0.0)
        body[pos] = tr
        tlist.append(tr)
    skel = HumanSkeleton(trackers=tlist)
    skel.update_pose(1_000_000_000)
    return skel, head, body


def _max_stretch_mm(skel: HumanSkeleton) -> float:
    mx = 0.0
    for b in range(skel.bone_len.shape[0]):
        bl = float(skel.bone_len[b])
        if bl <= 0.0:
            continue
        d = skel.bone_tail_pos[b] - skel.bone_head_pos[b]
        mx = max(mx, abs(math.sqrt(float(np.dot(d, d))) - bl) * 1000.0)
    return mx


def test_polarity_seated_kicks_and_reprobe_confirm_rz180() -> None:
    mon = TrackerAccelPolarityMonitor(enabled=True)
    dt = 0.02
    dt_ns = 20_000_000
    now_ns = 1_000_000_000

    # 6T active mask: HIP(0), CHEST(2), L_TH(3), R_TH(4), L_SH(5), R_SH(6)
    mask_6t = (1 << 0) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6)
    q_base = np.zeros((9, 4), dtype=np.float64)
    q_base[:, 0] = 1.0
    for s in (0, 2, 3, 4, 5, 6):
        q_base[s] = qfrom_rotvec_s(0.12 - 0.03 * s, 0.5 * s, -0.08 + 0.02 * s)
    q_wf = np.zeros((9, 4), dtype=np.float64)
    q_wf[:, 0] = 1.0
    q_hmd = np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)

    def feed_step(t_s: float, p_hmd, a_world_by_slot: np.ndarray, q_wf_report=None):
        nonlocal now_ns
        a_sens = np.zeros((9, 3), dtype=np.float64)
        for s in (0, 2, 3, 4, 5, 6):
            # True world accel -> sensor-local accel using true identity world fix
            sx, sy, sz = qrot_s(q_base[s, 0], -q_base[s, 1], -q_base[s, 2], -q_base[s, 3], a_world_by_slot[s, 0], a_world_by_slot[s, 1], a_world_by_slot[s, 2])
            if s == 0:
                sx, sy, sz = apply_o24_vec3(O24_RZ_180, sx, sy, sz)
            a_sens[s] = (sx, sy, sz)
        wf = q_wf if q_wf_report is None else q_wf_report
        mon.ingest_direct(now_ns, p_hmd, q_hmd, True, q_base, a_sens, mask_6t, mask_6t, wf, mask_6t)
        now_ns += dt_ns

    # Phase 1: 2 vertical+3D bouts -> HIP enters STAGE_QUARANTINED (cand=Rz(180))
    wy, wx, wz = 2.0 * math.pi * 1.25, 2.0 * math.pi * 0.95, 2.0 * math.pi * 1.10
    quarantined = False
    t_cur = 0.0
    for step in range(800):
        t_cur = step * dt
        active = (1.0 <= t_cur <= 4.5) or (8.0 <= t_cur <= 15.0)
        ax_m, ay_m, az_m = (0.09, 0.12, 0.08) if active else (0.0, 0.0, 0.0)
        p_h = np.array((ax_m * math.sin(wx * t_cur), 1.65 + ay_m * math.sin(wy * t_cur), az_m * math.sin(wz * t_cur)))
        aw = np.array((-ax_m * wx * wx * math.sin(wx * t_cur), -ay_m * wy * wy * math.sin(wy * t_cur), -az_m * wz * wz * math.sin(wz * t_cur)))
        a_slots = np.broadcast_to(aw, (9, 3)).copy()
        feed_step(t_cur, p_h, a_slots)
        if mon.get_stage(0) == STAGE_QUARANTINED:
            quarantined = True
            break
    assert quarantined, "HIP with Rz(180) must enter STAGE_QUARANTINED"
    assert mon.get_candidate_op(0) == O24_RZ_180 and not mon.is_slot_trusted(0)

    # Phase 2: 10 s chair kicks (L_THIGH kicks vigorously at ~2.5 m/s^2 while HIP & CHEST stay seated/still)
    for k in range(500):
        t_cur += dt
        p_h = np.array((0.0, 1.05, 0.0))
        a_slots = np.zeros((9, 3), dtype=np.float64)
        a_slots[0] = (0.12 * math.sin(wy * t_cur), 0.10 * math.cos(wx * t_cur), 0.08 * math.sin(wz * t_cur))
        a_slots[3] = (2.2 * math.sin(wy * t_cur), 1.5 * math.cos(wy * t_cur), 1.8 * math.sin(wz * t_cur))
        a_slots[5] = a_slots[3] * 1.4
        feed_step(t_cur, p_h, a_slots)
    assert mon.get_stage(0) == STAGE_QUARANTINED, "Chair kicks with stationary HIP must NOT burn Stage-2 budget into STAGE_UNRESOLVABLE"
    assert int(mon.state.i64[6 + 2]) < 25, "Uncoupled L_THIGH chair kicks must not burn Stage-2 peer count"

    # Phase 3: 8 s heavily yaw-twisted torso sway (80 deg relative yaw mismatch -> forces STAGE_UNRESOLVABLE)
    q_wf_twist = q_wf.copy()
    q_wf_twist[0] = qrot_y_s(math.radians(80.0))
    for k in range(420):
        t_cur += dt
        p_h = np.array((0.08 * math.sin(wx * t_cur), 1.60 + 0.02 * math.sin(wy * t_cur), 0.08 * math.sin(wz * t_cur)))
        aw = np.array((-0.08 * wx * wx * math.sin(wx * t_cur), -0.02 * wy * wy * math.sin(wy * t_cur), -0.08 * wz * wz * math.sin(wz * t_cur)))
        a_slots = np.broadcast_to(aw, (9, 3)).copy()
        feed_step(t_cur, p_h, a_slots, q_wf_report=q_wf_twist)
        if mon.get_stage(0) == STAGE_UNRESOLVABLE:
            break
    assert mon.get_stage(0) == STAGE_UNRESOLVABLE and not mon.is_slot_trusted(0) and mon.get_resolved_op(0) == O24_IDENTITY

    # Phase 4: 11 s quiet/seated cooldown followed by clean upright walking -> re-probes and confirms Rz(180)
    for k in range(550):
        t_cur += dt
        feed_step(t_cur, np.array((0.0, 1.65, 0.0)), np.zeros((9, 3), dtype=np.float64))
    assert mon.get_stage(0) == STAGE_UNRESOLVABLE and not mon.is_slot_trusted(0)

    confirmed = False
    for k in range(400):
        t_cur += dt
        p_h = np.array((0.10 * math.sin(wx * t_cur), 1.65 + 0.11 * math.sin(wy * t_cur), 0.09 * math.sin(wz * t_cur)))
        aw = np.array((-0.10 * wx * wx * math.sin(wx * t_cur), -0.11 * wy * wy * math.sin(wy * t_cur), -0.09 * wz * wz * math.sin(wz * t_cur)))
        a_slots = np.broadcast_to(aw, (9, 3)).copy()
        feed_step(t_cur, p_h, a_slots)
        if mon.get_stage(0) == STAGE_CONFIRMED:
            confirmed = True
            break
    assert confirmed, "STAGE_UNRESOLVABLE must re-probe and confirm Rz(180) when clean upright walking arrives"
    assert mon.get_resolved_op(0) == O24_RZ_180 and mon.is_slot_trusted(0)
    for s in (2, 3, 4, 5, 6):
        assert mon.get_stage(s) == STAGE_MONITORING and mon.get_resolved_op(s) == O24_IDENTITY and mon.is_slot_trusted(s)


def test_polarity_planted_shin_zero_fp_and_corrupt_stays_quarantined() -> None:
    # Part A: planted shin moving at 12% of HMD squat amplitude with 90-deg horizontal phase -> 0 FP
    mon = TrackerAccelPolarityMonitor(enabled=True)
    dt, dt_ns, now_ns = 0.02, 20_000_000, 2_000_000_000
    mask_6t = (1 << 0) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6)
    q_raw = np.zeros((9, 4), dtype=np.float64)
    q_raw[:, 0] = 1.0
    q_hmd = np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)
    wy = 2.0 * math.pi * 1.2
    for step in range(900):
        t = step * dt
        active = (1.0 <= t <= 5.0) or (8.5 <= t <= 14.0)
        ay = -0.14 * wy * wy * math.sin(wy * t) if active else 0.0
        p_h = np.array((0.0, 1.65 + (0.14 * math.sin(wy * t) if active else 0.0), 0.0))
        a_sens = np.zeros((9, 3), dtype=np.float64)
        for s in (0, 2, 3, 4, 6):
            a_sens[s] = (0.0, ay, 0.0)
        # Planted L_SHIN: tiny 12% horizontal tilt accel orthogonal to Y (would alias Rz(270) without amplitude guard)
        a_sens[5] = (0.12 * ay, -0.02 * ay, 0.0)
        mon.ingest_direct(now_ns, p_h, q_hmd, True, q_raw, a_sens, mask_6t, mask_6t)
        now_ns += dt_ns
    for s in (0, 2, 3, 4, 5, 6):
        assert mon.get_stage(s) == STAGE_MONITORING and mon.get_resolved_op(s) == O24_IDENTITY and mon.is_slot_trusted(s)

    # Part B: genuinely corrupt non-O24 sensor stays safely quarantined across multiple reprobe cycles
    mon_bad = TrackerAccelPolarityMonitor(enabled=True)
    now_ns = 5_000_000_000
    t_cur = 0.0
    q_entered = False
    for step in range(800):
        t_cur = step * dt
        active = (1.0 <= t_cur <= 4.5) or (8.0 <= t_cur <= 15.0)
        ay = -0.12 * wy * wy * math.sin(wy * t_cur) if active else 0.0
        p_h = np.array((0.0, 1.65 + (0.12 * math.sin(wy * t_cur) if active else 0.0), 0.0))
        a_sens = np.zeros((9, 3), dtype=np.float64)
        for s in (2, 3, 4, 5, 6):
            a_sens[s] = (0.0, ay, 0.0)
        a_sens[0] = (0.0, -ay, 0.0)
        mon_bad.ingest_direct(now_ns, p_h, q_hmd, True, q_raw, a_sens, mask_6t, mask_6t, q_raw, mask_6t)
        now_ns += dt_ns
        if mon_bad.get_stage(0) == STAGE_QUARANTINED:
            q_entered = True
            break
    assert q_entered, "Precondition: HIP must enter Stage-1 quarantine"
    w_bad = 2.0 * math.pi * 1.73
    for step in range(1800):
        t_cur += dt
        ay = -0.12 * wy * wy * math.sin(wy * t_cur)
        p_h = np.array((0.0, 1.65 + 0.12 * math.sin(wy * t_cur), 0.0))
        a_sens = np.zeros((9, 3), dtype=np.float64)
        for s in (2, 3, 4, 5, 6):
            a_sens[s] = (0.0, ay, 0.0)
        # Band-limited uncorrelated/orthogonal 1.73 Hz signal of comparable amplitude -> hits 300 frames -> STAGE_UNRESOLVABLE
        amp_bad = abs(0.12 * wy * wy)
        a_sens[0] = (amp_bad * math.cos(w_bad * t_cur), 0.0, amp_bad * math.sin(w_bad * t_cur))
        mon_bad.ingest_direct(now_ns, p_h, q_hmd, True, q_raw, a_sens, mask_6t, mask_6t, q_raw, mask_6t)
        now_ns += dt_ns
    assert mon_bad.get_stage(0) == STAGE_UNRESOLVABLE
    assert not mon_bad.is_slot_trusted(0) and mon_bad.get_resolved_op(0) == O24_IDENTITY


@pytest.mark.slow
@pytest.mark.parametrize(
    "fname",
    [
        "user1_2026-12-02_060210-02.slimebin",
        "user1_2026-12-02_063513-01.slimebin",
    ],
)
def test_polarity_real_user1_captures_confirm_rz180(fname: str) -> None:
    bin_path = REPO / "sessions_users" / "user1" / fname
    if not bin_path.exists():
        pytest.skip(f"Missing real user1 capture: {bin_path}")
    from tools.read_highrate_rec import load_slimebin
    from shark_py.io.slimebin_feeder import load_slimebin as feeder_load_slimebin

    rec = load_slimebin(bin_path)
    frec = feeder_load_slimebin(bin_path, use_memmap=False, run_prescan=True)
    seg_psi = frec.prescan.seg_psi
    nano, n = rec["nano_time"], rec["n_frames"]
    ph = rec["native_pos"][:, 0, :].astype(np.float64)
    qh_xyzw = rec["native_rot"][:, 0, :].astype(np.float64)
    qh = np.stack([qh_xyzw[..., 3], qh_xyzw[..., 0], qh_xyzw[..., 1], qh_xyzw[..., 2]], axis=-1)
    h_conn, h_age = rec["native_connected"][:, 0], rec["native_age_ms"][:, 0]
    qr_xyzw = rec["imu_raw_rot"].astype(np.float64)
    q_raw = np.stack([qr_xyzw[..., 3], qr_xyzw[..., 0], qr_xyzw[..., 1], qr_xyzw[..., 2]], axis=-1)
    a_w = rec["imu_lin_acc"].astype(np.float64)
    qinv = q_raw.copy()
    qinv[..., 1:] *= -1.0
    tt = 2.0 * np.cross(qinv[..., 1:4], a_w)
    a_sens = a_w + qinv[..., 0:1] * tt + np.cross(qinv[..., 1:4], tt)
    imu_conn, imu_age, rc = rec["imu_connected"], rec["imu_age_ms"], rec["reset_counter"]

    q_wf = np.zeros((n, 9, 4), dtype=np.float64)
    q_wf[..., 0] = 1.0
    for rc_val in np.unique(rc):
        psis = seg_psi.get(int(rc_val))
        if psis is not None:
            m = rc == rc_val
            for s in range(9):
                ang = 0.5 * float(psis[s])
                q_wf[m, s, 0] = math.cos(ang)
                q_wf[m, s, 2] = math.sin(ang)

    mon = TrackerAccelPolarityMonitor(enabled=True)
    prev_rc = int(rc[0])
    for i in range(n):
        if int(rc[i]) != prev_rc:
            mon.on_full_reset()
            prev_rc = int(rc[i])
        cm = fm = 0
        for s in range(9):
            if imu_conn[i, s]:
                cm |= 1 << s
                if 0.0 <= imu_age[i, s] <= 100.0:
                    fm |= 1 << s
        hf = bool(h_conn[i] and 0.0 <= h_age[i] <= 100.0)
        mon.ingest_direct(int(nano[i]), ph[i], qh[i], hf, q_raw[i], a_sens[i], fm, cm, q_wf[i], cm)

    assert mon.get_stage(0) == STAGE_CONFIRMED, f"{fname}: HIP must confirm Rz(180), got stage={mon.get_stage(0)}"
    assert mon.get_resolved_op(0) == O24_RZ_180 and mon.is_slot_trusted(0)
    for s in (2, 3, 4, 5, 6):
        assert mon.get_stage(s) == STAGE_MONITORING and mon.get_resolved_op(s) == O24_IDENTITY and mon.is_slot_trusted(s), (
            f"{fname}: healthy slot {SLOT_LABELS[s]} had FP"
        )


def test_spine_6t_waist_only_matches_hip_only_has_separate_waist() -> None:
    skel_hip, head_hip, body_hip = _make_6t_skeleton(TrackerPosition.HIP, with_waist=False)
    skel_wai, head_wai, body_wai = _make_6t_skeleton(TrackerPosition.WAIST, with_waist=False)
    for sk in (skel_hip, skel_wai):
        sk.toggles[10] = False  # enforce_constraints off
        sk.toggles[0] = False   # extended spine off
        sk.toggles[1] = False   # extended pelvis off
    sp_hip = AnalyticalSmoothSpine(skel_hip)
    sp_wai = AnalyticalSmoothSpine(skel_wai)

    q_head = np.array(qfrom_rotvec_s(-0.25, 0.0, 0.0))
    q_chest = np.array(qfrom_rotvec_s(-1.05, 0.05, -0.06))
    q_pelvis = np.array(qfrom_rotvec_s(-0.45, 0.0, 0.0))
    p_bow = np.array((0.0, 1.32, -0.34))

    for k in range(30):
        t_ns = 1_000_000_000 + k * 20_000_000
        for hd, bd, pel_pos, sk, sp in (
            (head_hip, body_hip, TrackerPosition.HIP, skel_hip, sp_hip),
            (head_wai, body_wai, TrackerPosition.WAIST, skel_wai, sp_wai),
        ):
            hd.pos[:] = p_bow
            hd.raw_rot[:] = q_head
            hd.rot[:] = q_head
            bd[TrackerPosition.CHEST].raw_rot[:] = q_chest
            bd[TrackerPosition.CHEST].rot[:] = q_chest
            bd[pel_pos].raw_rot[:] = q_pelvis
            bd[pel_pos].rot[:] = q_pelvis
            sk.update_transforms()
            sk.update_bones()
            sp.update(t_ns)

    assert sp_hip.did_modify_bones and sp_wai.did_modify_bones
    assert np.allclose(sp_hip.last_solved_quats, sp_wai.last_solved_quats, atol=1e-6), (
        "6T WAIST+CHEST must synthesize the same 6T lumbar knot as 6T HIP+CHEST (hasSeparateWaist=False)"
    )
    assert np.allclose(sp_hip.latest_deltas_rad[:9], sp_wai.latest_deltas_rad[:9], atol=1e-6)
    assert _max_stretch_mm(skel_hip) <= 1e-6 and _max_stretch_mm(skel_wai) <= 1e-6


def test_spine_disconnected_lsh_dropout_and_hmd_stabilizing_guards() -> None:
    skel, head, body = _make_6t_skeleton(TrackerPosition.HIP, with_waist=False)
    guard = SimpleNamespace(is_hmd_lost=False, is_stabilizing=False)
    skel.ik_heading_manager = SimpleNamespace(hmd_recenter_guard=guard, online_mounting=None)
    sp = AnalyticalSmoothSpine(skel)

    q_head = np.array(qfrom_rotvec_s(-0.20, 0.0, 0.0))
    q_chest = np.array(qfrom_rotvec_s(-1.05, 0.0, 0.0))
    q_hip = np.array(qfrom_rotvec_s(-0.40, 0.0, 0.0))
    q_id = np.array((1.0, 0.0, 0.0, 0.0))
    q_horiz = np.array(qfrom_rotvec_s(1.55, 0.0, 0.0))

    # Warm up standing height first
    t_ns = 1_000_000_000
    for k in range(10):
        head.pos[:] = (0.002 * k, 1.65, 0.0)
        head.raw_rot[:] = q_id
        head.rot[:] = q_id
        for tr in body.values():
            tr.raw_rot[:] = q_id
            tr.rot[:] = q_id
        skel.update_transforms()
        skel.update_bones()
        sp.update(t_ns)
        t_ns += 20_000_000
    stand_y = sp.standing_hmd_y
    assert stand_y > 1.5

    # Engage deep forward bow
    for k in range(25):
        head.pos[:] = (0.0, 1.35, -0.32)
        head.raw_rot[:] = q_head
        head.rot[:] = q_head
        body[TrackerPosition.CHEST].raw_rot[:] = q_chest
        body[TrackerPosition.CHEST].rot[:] = q_chest
        body[TrackerPosition.HIP].raw_rot[:] = q_hip
        body[TrackerPosition.HIP].rot[:] = q_hip
        skel.update_transforms()
        skel.update_bones()
        sp.update(t_ns)
        t_ns += 20_000_000
    assert sp.is_active and sp.did_modify_bones and sp.w_sm > 0.5

    # Part A: L_SH disconnects (!send_data, simulating user1 5T dropout) with frozen horizontal quat
    l_sh = body[TrackerPosition.LEFT_LOWER_LEG]
    l_sh.send_data = False
    l_sh.raw_rot[:] = q_horiz
    l_sh.rot[:] = q_horiz
    skel.update_transforms()
    skel.update_bones()
    mod = sp.update(t_ns)
    t_ns += 20_000_000
    assert (not mod) and (not sp.is_active) and (not sp.did_modify_bones)
    assert sp.w_sm == 0.0 and abs(sp.standing_hmd_y - stand_y) < 1e-6
    assert _max_stretch_mm(skel) <= 1e-6

    # Reconnect L_SH and re-engage cleanly
    l_sh.send_data = True
    l_sh.raw_rot[:] = q_id
    l_sh.rot[:] = q_id
    for k in range(20):
        skel.update_transforms()
        skel.update_bones()
        sp.update(t_ns)
        t_ns += 20_000_000
    assert sp.is_active and sp.did_modify_bones and sp.w_sm > 0.5

    # Part B: hmdRecenterGuard.is_stabilizing=True (while is_hmd_lost=False) holds spine inactive cleanly
    guard.is_stabilizing = True
    head.pos[:] = (3.5, 0.2, -2.0)  # glitch spike during stabilizing
    skel.update_transforms()
    skel.update_bones()
    mod_stab = sp.update(t_ns)
    t_ns += 20_000_000
    assert (not mod_stab) and (not sp.is_active) and (not sp.did_modify_bones)
    assert sp.w_sm == 0.0 and abs(sp.standing_hmd_y - stand_y) < 1e-6
    assert _max_stretch_mm(skel) <= 1e-6

    # Clearing is_stabilizing ramps smoothly from 0 (no 1-tick snap)
    guard.is_stabilizing = False
    head.pos[:] = (0.0, 1.35, -0.32)
    skel.update_transforms()
    skel.update_bones()
    sp.update(t_ns)
    assert sp.is_active and 0.0 < sp.w_sm < 0.5
    assert _max_stretch_mm(skel) <= 1e-6
