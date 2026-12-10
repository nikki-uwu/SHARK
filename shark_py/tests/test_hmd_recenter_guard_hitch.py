"""Tier-1 regression tests for HmdRecenterGuard wireless hitch immunity & rigid SE(2) settlement.

Invariant:
  - Wireless VRLink dead-reckoning catch-up snaps & SLAM glitches (with OR without controllers,
    with OR without HMD velocity) must produce 0 RECENTER_SHIFT triggers and 0.0 deg yawFix shift.
  - Genuine rigid gravity-aligned SE(2) playspace recenters (single & double-cut, 0/1/2 controllers,
    G1-frozen controller, 1-tick pipe stagger, quiet standing/seated, has_vel True/False, 50-500 Hz
    server with 90 Hz HMD) must commit exact vertical delta-yaw after the 90 ms settlement window.
Tier: Tier 1 (pure data/logic, parallel-safe, zero shared mutable state).
Headroom budget: 1 core, < 150 MB RAM.
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pytest

from shark_py.shark.hmd_recenter_guard import (
    CONFIRM_WINDOW_S,
    Event,
    HRG_U8_PEND_CTRL_OK,
    HmdRecenterGuard,
)
from shark_py.slimevr.math_quat import qangle_r_s, qmul_s, qrot_y_s
from shark_py.slimevr.tracker import Tracker, TrackerDataType, TrackerPosition, TrackerStatus

REPO_ROOT = Path(__file__).resolve().parents[2]
SESSIONS_DIR = REPO_ROOT / "sessions_highrate"
REC_072652 = SESSIONS_DIR / "rec_2026-11-25_072652.slimebin"
REC_075537 = SESSIONS_DIR / "rec_2026-11-28_075537.slimebin"
REC_232252 = SESSIONS_DIR / "rec_2026-11-28_232252.slimebin"


def _make_hmd(allow_vel: bool = False) -> Tracker:
    t = Tracker(
        id=0, name="sim_hmd", position=TrackerPosition.HEAD,
        has_pos=True, has_rot=True, has_acc=False,
        is_computed=True, allow_reset=True, allow_velocity=allow_vel, is_hmd=True,
    )
    t.status = TrackerStatus.OK
    t.pos[:] = (0.0, 1.65, 0.0)
    t.raw_rot[:] = (1.0, 0.0, 0.0, 0.0)
    t.rot[:] = t.raw_rot
    return t


def _make_ctrl(tid: int, pos_xyz: tuple[float, float, float], yaw_deg: float = 0.0) -> Tracker:
    tp = TrackerPosition.LEFT_HAND if tid == 50 else TrackerPosition.RIGHT_HAND
    t = Tracker(
        id=tid, name=f"sim_ctrl_{tid}", position=tp,
        has_pos=True, has_rot=True, has_acc=False,
        is_computed=True, allow_reset=False, allow_velocity=False, is_hmd=False,
    )
    t.status = TrackerStatus.OK
    t.pos[:] = pos_xyz
    q = qrot_y_s(math.radians(yaw_deg))
    t.raw_rot[:] = q
    t.rot[:] = q
    return t


def _make_imus(n: int = 9) -> list[Tracker]:
    positions = [
        TrackerPosition.HIP, TrackerPosition.WAIST, TrackerPosition.CHEST,
        TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG,
        TrackerPosition.LEFT_LOWER_LEG, TrackerPosition.RIGHT_LOWER_LEG,
        TrackerPosition.LEFT_UPPER_ARM, TrackerPosition.RIGHT_UPPER_ARM,
    ][:n]
    out: list[Tracker] = []
    for idx, tp in enumerate(positions):
        t = Tracker(
            id=101 + idx, name=f"imu_{idx}", position=tp,
            has_pos=False, has_rot=True, has_acc=True,
            is_computed=False, allow_reset=True, allow_mounting=True,
            data_type=TrackerDataType.ROTATION,
        )
        t.status = TrackerStatus.OK
        q = qrot_y_s(math.radians(10.0 * idx))
        t.raw_rot[:] = q
        t.rot[:] = q
        out.append(t)
    return out


def _rot_y_vec(v: np.ndarray, rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]], dtype=np.float64)


def _xyzw_to_wxyz_row(q4: np.ndarray) -> tuple[float, float, float, float]:
    w, x, y, z = float(q4[3]), float(q4[0]), float(q4[1]), float(q4[2])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return 1.0, 0.0, 0.0, 0.0
    inv = 1.0 / n
    return w * inv, x * inv, y * inv, z * inv


def _replay_raw_dict(d: dict, f0: int, f1: int, with_ctrl: bool) -> tuple[int, int, int]:
    guard = HmdRecenterGuard()
    hmd = _make_hmd(allow_vel=False)
    lh = _make_ctrl(50, (-0.25, 1.1, -0.3))
    rh = _make_ctrl(51, (0.25, 1.1, -0.3))
    imus = _make_imus(9)
    stalls = glitches = 0
    for f in range(f0, f1):
        ts = int(d["nano_time"][f])
        hmd.status = TrackerStatus.OK if bool(d["native_connected"][f, 0]) else TrackerStatus.DISCONNECTED
        hmd.pos[:] = d["native_pos"][f, 0].astype(np.float64)
        hq = _xyzw_to_wxyz_row(d["native_rot"][f, 0])
        hmd.raw_rot[:] = hq
        hmd.rot[:] = hq
        hmd.last_data_tick_ns = ts - int(max(0.0, float(d["native_age_ms"][f, 0])) * 1e6)

        lh_arg = None
        rh_arg = None
        if with_ctrl:
            if bool(d["native_connected"][f, 1]):
                lh.status = TrackerStatus.OK
                lh.pos[:] = d["native_pos"][f, 1].astype(np.float64)
                lq = _xyzw_to_wxyz_row(d["native_rot"][f, 1])
                lh.raw_rot[:] = lq
                lh.rot[:] = lq
                lh.last_data_tick_ns = ts - int(max(0.0, float(d["native_age_ms"][f, 1])) * 1e6)
                lh_arg = lh
            if bool(d["native_connected"][f, 2]):
                rh.status = TrackerStatus.OK
                rh.pos[:] = d["native_pos"][f, 2].astype(np.float64)
                rq = _xyzw_to_wxyz_row(d["native_rot"][f, 2])
                rh.raw_rot[:] = rq
                rh.rot[:] = rq
                rh.last_data_tick_ns = ts - int(max(0.0, float(d["native_age_ms"][f, 2])) * 1e6)
                rh_arg = rh

        for j in range(9):
            imus[j].status = TrackerStatus.OK if bool(d["imu_connected"][f, j]) else TrackerStatus.DISCONNECTED
            iq = _xyzw_to_wxyz_row(d["imu_raw_rot"][f, j])
            imus[j].raw_rot[:] = iq
            imus[j].rot[:] = iq
            imus[j].last_data_tick_ns = ts - int(max(0.0, float(d["imu_age_ms"][f, j])) * 1e6)

        ev = guard.update(hmd, imus, ts, lh_arg, rh_arg)
        if ev == Event.STALL_HOLD:
            stalls += 1
        elif ev == Event.GLITCH_HOLD:
            glitches += 1
    return guard.recenter_count, stalls, glitches


def _replay_raw_window(path: Path, t0_s: float, t1_s: float, with_ctrl: bool) -> tuple[int, int, int]:
    from tools.read_highrate_rec import load_slimebin
    d = load_slimebin(path)
    t_s = d["t_s"]
    f0 = max(0, int(np.searchsorted(t_s, t0_s)))
    f1 = min(d["n_frames"], int(np.searchsorted(t_s, t1_s)))
    return _replay_raw_dict(d, f0, f1, with_ctrl=with_ctrl)


@pytest.mark.parametrize("with_ctrl", [True, False])
def test_055701_primary_couch_hitch_zero_false_recenter(with_ctrl: bool) -> None:
    from shark_py.tests.fixtures.hrg_055701_couch_hitch import load_couch_hitch_fixture
    d = load_couch_hitch_fixture()
    rc, stalls, _ = _replay_raw_dict(d, 0, int(d["n_frames"]), with_ctrl=with_ctrl)
    assert rc == 0, f"Expected 0 false recenters on 055701 couch hitch fixture (with_ctrl={with_ctrl}), got {rc}"
    assert stalls >= 1, "Expected STALL_HOLD protection on the 19.9 deg catch-up snap"


@pytest.mark.parametrize(
    "rec_path,t0,t1",
    [
        (REC_072652, 2504.2, 2505.4),
        (REC_075537, 19.0, 20.1),
        (REC_075537, 374.7, 375.9),
        (REC_232252, 87.2, 88.4),
    ],
)
def test_corpus_hitches_zero_false_recenter_with_and_without_ctrl(rec_path: Path, t0: float, t1: float) -> None:
    if not rec_path.exists():
        pytest.skip(f"Missing capture: {rec_path}")
    for with_ctrl in (True, False):
        rc, _, _ = _replay_raw_window(rec_path, t0, t1, with_ctrl=with_ctrl)
        assert rc == 0, f"False recenter on {rec_path.name} [{t0}..{t1}s] with_ctrl={with_ctrl}"


def test_adversarial_short_dr_snapback_no_ctrl_rejected() -> None:
    """Even without controllers AND without > 55 ms pre-DR, post-cut snapback rejects recenter."""
    guard = HmdRecenterGuard()
    hmd = _make_hmd(allow_vel=False)
    imus = _make_imus(9)
    t_ns = 1_000_000_000
    for k in range(20):
        t_ns += 6_000_000
        s = k * 0.006
        hmd.pos[:] = (0.002 * math.sin(s * 9.0), 1.65 + 0.001 * math.cos(s * 7.0), 0.001 * math.sin(s * 5.0))
        q = qrot_y_s(math.radians(0.4 * math.sin(s * 8.0)))
        hmd.raw_rot[:] = q
        hmd.rot[:] = q
        hmd.data_tick(t_ns)
        for im in imus:
            im.data_tick(t_ns)
        assert guard.update(hmd, imus, t_ns) == Event.NONE

    # Sudden +20 deg yaw jump (no pre-DR, 0 controllers) -> enters STALL_HOLD pending
    t_ns += 6_000_000
    q_jump = qmul_s(*qrot_y_s(math.radians(20.0)), *hmd.rot)
    hmd.raw_rot[:] = q_jump
    hmd.rot[:] = q_jump
    hmd.pos[:] = (0.04, 1.65, 0.01)
    hmd.data_tick(t_ns)
    assert guard.update(hmd, imus, t_ns) == Event.STALL_HOLD
    assert guard.is_pending_recenter

    # 6 calm frames (36 ms), then -5.2 deg snapback at 42 ms -> GLITCH_HOLD, 0 recenters!
    for k in range(6):
        t_ns += 6_000_000
        hmd.pos[0] += 0.001
        hmd.data_tick(t_ns)
        assert guard.update(hmd, imus, t_ns) == Event.NONE
    t_ns += 6_000_000
    q_back = qmul_s(*qrot_y_s(math.radians(-5.2)), *hmd.rot)
    hmd.raw_rot[:] = q_back
    hmd.rot[:] = q_back
    hmd.data_tick(t_ns)
    assert guard.update(hmd, imus, t_ns) == Event.GLITCH_HOLD
    assert guard.recenter_count == 0 and (not guard.is_pending_recenter)


@pytest.mark.parametrize("shift_deg", [+16.91, -78.18, +80.33, +45.0, -110.0, +90.0])
@pytest.mark.parametrize("n_ctrl", [0, 1, 2])
@pytest.mark.parametrize("has_vel", [False, True])
def test_real_playspace_recenters_pass_all_modes(shift_deg: float, n_ctrl: int, has_vel: bool) -> None:
    guard = HmdRecenterGuard()
    hmd = _make_hmd(allow_vel=has_vel)
    imus = _make_imus(9)
    lh = _make_ctrl(50, (-0.25, 1.10, -0.35), yaw_deg=15.0) if n_ctrl >= 1 else None
    rh = _make_ctrl(51, (0.28, 1.05, -0.32), yaw_deg=-20.0) if n_ctrl >= 2 else None
    t_ns = 1_000_000_000

    # 0.50 s quiet standing with realistic optical micro-noise before recenter
    rng = np.random.default_rng(int(abs(shift_deg) * 100) + n_ctrl * 7 + int(has_vel))
    for k in range(50):
        t_ns += 10_000_000
        hmd.pos[:] = (0.0004 * rng.normal(), 1.65 + 0.0003 * rng.normal(), 0.0004 * rng.normal())
        q = qrot_y_s(math.radians(0.08 * rng.normal()))
        hmd.raw_rot[:] = q
        hmd.rot[:] = q
        if has_vel:
            hmd.vel[:] = (0.01 + 0.002 * rng.normal(), 0.001 * rng.normal(), -0.002 * rng.normal())
        hmd.data_tick(t_ns)
        for c in (lh, rh):
            if c is not None:
                c.pos[0] += 0.0002 * rng.normal()
                c.data_tick(t_ns)
        for im in imus:
            im.data_tick(t_ns)
        assert guard.update(hmd, imus, t_ns, lh, rh) == Event.NONE

    # Apply exact rigid SE(2) playspace recenter to HMD + live controllers (IMUs unchanged)
    rad = math.radians(shift_deg)
    ry = qrot_y_s(rad)
    t_shift = np.array([0.30, 0.0, -0.20], dtype=np.float64)
    t_ns += 10_000_000
    hmd.pos[:] = _rot_y_vec(hmd.pos, rad) + t_shift
    hq_new = qmul_s(*ry, *hmd.rot)
    hmd.raw_rot[:] = hq_new
    hmd.rot[:] = hq_new
    hmd.data_tick(t_ns)
    for c in (lh, rh):
        if c is not None:
            c.pos[:] = _rot_y_vec(c.pos, rad) + t_shift
            cq_new = qmul_s(*ry, *c.rot)
            c.raw_rot[:] = cq_new
            c.rot[:] = cq_new
            c.data_tick(t_ns)
    for im in imus:
        im.data_tick(t_ns)

    assert guard.update(hmd, imus, t_ns, lh, rh) == Event.STALL_HOLD
    assert guard.is_stabilizing and guard.recenter_count == 0

    # Settle for 100 ms (>= 90 ms CONFIRM_WINDOW_S)
    ev_commit = Event.NONE
    for k in range(12):
        t_ns += 10_000_000
        hmd.pos[0] += 0.0003 * rng.normal()
        if has_vel:
            hmd.vel[:] = (0.01 + 0.002 * rng.normal(), 0.0, 0.0)
        hmd.data_tick(t_ns)
        for c in (lh, rh):
            if c is not None:
                c.pos[0] += 0.0002 * rng.normal()
                c.data_tick(t_ns)
        for im in imus:
            im.data_tick(t_ns)
        ev = guard.update(hmd, imus, t_ns, lh, rh)
        if ev == Event.RECENTER_SHIFT:
            ev_commit = ev
            break
    assert ev_commit == Event.RECENTER_SHIFT
    assert guard.recenter_count == 1
    assert abs(guard.total_shift_deg - shift_deg) < 0.5


def test_double_cut_recenter_50ms_apart_composes_to_50_deg() -> None:
    guard = HmdRecenterGuard()
    hmd = _make_hmd(allow_vel=False)
    imus = _make_imus(9)
    lh = _make_ctrl(50, (-0.25, 1.10, -0.35))
    rh = _make_ctrl(51, (0.25, 1.10, -0.35))
    t_ns = 1_000_000_000

    for k in range(20):
        t_ns += 10_000_000
        hmd.pos[:] = (0.001 * (k % 3), 1.65, 0.0)
        hmd.data_tick(t_ns)
        lh.pos[0] = -0.25 + 0.001 * (k % 2); lh.data_tick(t_ns)
        rh.pos[0] = 0.25 + 0.001 * (k % 2); rh.data_tick(t_ns)
        for im in imus:
            im.data_tick(t_ns)
        assert guard.update(hmd, imus, t_ns, lh, rh) == Event.NONE

    def apply_cut(deg: float) -> Event:
        nonlocal t_ns
        t_ns += 10_000_000
        rad = math.radians(deg)
        ry = qrot_y_s(rad)
        hmd.pos[:] = _rot_y_vec(hmd.pos, rad) + np.array([0.25, 0.0, 0.0])
        hmd.raw_rot[:] = qmul_s(*ry, *hmd.rot); hmd.rot[:] = hmd.raw_rot; hmd.data_tick(t_ns)
        for c in (lh, rh):
            c.pos[:] = _rot_y_vec(c.pos, rad) + np.array([0.25, 0.0, 0.0])
            c.raw_rot[:] = qmul_s(*ry, *c.rot); c.rot[:] = c.raw_rot; c.data_tick(t_ns)
        for im in imus:
            im.data_tick(t_ns)
        return guard.update(hmd, imus, t_ns, lh, rh)

    # Cut 1: +30 deg
    assert apply_cut(30.0) == Event.STALL_HOLD
    # 40 ms live ticks, then Cut 2: +20 deg at 50 ms
    for k in range(4):
        t_ns += 10_000_000
        hmd.pos[0] += 0.0005 * ((k % 2) * 2 - 1); hmd.data_tick(t_ns)
        lh.data_tick(t_ns); rh.data_tick(t_ns)
        for im in imus:
            im.data_tick(t_ns)
        assert guard.update(hmd, imus, t_ns, lh, rh) == Event.NONE
    assert apply_cut(20.0) == Event.STALL_HOLD

    # Settle >= 90 ms -> commits exact +50.0 deg!
    ev_commit = Event.NONE
    for k in range(12):
        t_ns += 10_000_000
        hmd.pos[0] += 0.0005 * ((k % 2) * 2 - 1); hmd.data_tick(t_ns)
        lh.data_tick(t_ns); rh.data_tick(t_ns)
        for im in imus:
            im.data_tick(t_ns)
        ev = guard.update(hmd, imus, t_ns, lh, rh)
        if ev == Event.RECENTER_SHIFT:
            ev_commit = ev
            break
    assert ev_commit == Event.RECENTER_SHIFT
    assert guard.recenter_count == 1
    assert abs(guard.total_shift_deg - 50.0) < 1e-4


def test_one_g1_frozen_controller_and_one_live_controller_passes_recenter() -> None:
    guard = HmdRecenterGuard()
    hmd = _make_hmd(allow_vel=False)
    imus = _make_imus(6)
    lh = _make_ctrl(50, (-0.25, 1.10, -0.35))  # will be G1 bit-identical frozen for 0.20 s
    rh = _make_ctrl(51, (0.25, 1.10, -0.35))   # live controller
    t_ns = 1_000_000_000

    for k in range(25):
        t_ns += 10_000_000
        hmd.pos[:] = (0.001 * (k % 3), 1.65, 0.0); hmd.data_tick(t_ns)
        lh.data_tick(t_ns)  # bit-identical pose!
        rh.pos[0] = 0.25 + 0.001 * (k % 3); rh.data_tick(t_ns)
        for im in imus:
            im.data_tick(t_ns)
        assert guard.update(hmd, imus, t_ns, lh, rh) == Event.NONE

    # Recenter +60 deg: HMD and live RH rotate, G1-frozen LH stays stuck!
    t_ns += 10_000_000
    rad = math.radians(60.0)
    ry = qrot_y_s(rad)
    hmd.pos[:] = _rot_y_vec(hmd.pos, rad)
    hmd.raw_rot[:] = qmul_s(*ry, *hmd.rot); hmd.rot[:] = hmd.raw_rot; hmd.data_tick(t_ns)
    rh.pos[:] = _rot_y_vec(rh.pos, rad)
    rh.raw_rot[:] = qmul_s(*ry, *rh.rot); rh.rot[:] = rh.raw_rot; rh.data_tick(t_ns)
    lh.data_tick(t_ns)  # STILL frozen at old coords!
    for im in imus:
        im.data_tick(t_ns)
    assert guard.update(hmd, imus, t_ns, lh, rh) == Event.STALL_HOLD

    committed = False
    for k in range(12):
        t_ns += 10_000_000
        hmd.pos[0] += 0.0005 * ((k % 2) * 2 - 1); hmd.data_tick(t_ns)
        rh.pos[0] += 0.0005 * ((k % 2) * 2 - 1); rh.data_tick(t_ns)
        lh.data_tick(t_ns)
        for im in imus:
            im.data_tick(t_ns)
        if guard.update(hmd, imus, t_ns, lh, rh) == Event.RECENTER_SHIFT:
            committed = True
            break
    assert committed and abs(guard.total_shift_deg - 60.0) < 1e-4


def test_500hz_server_with_90hz_hmd_recenter_and_pipe_stagger() -> None:
    """500 Hz server ticks (2 ms) polling 90 Hz HMD (11.1 ms) + 1-packet controller stagger."""
    guard = HmdRecenterGuard()
    hmd = _make_hmd(allow_vel=False)
    imus = _make_imus(9)
    lh = _make_ctrl(50, (-0.25, 1.10, -0.35))
    rh = _make_ctrl(51, (0.25, 1.10, -0.35))
    t_ns = 1_000_000_000
    rng = np.random.default_rng(7)

    # 200 ticks @ 500 Hz (0.40 s), HMD + ctrls update every 5 ticks (~10 ms / 100 Hz)
    for k in range(200):
        t_ns += 2_000_000
        if k % 5 == 0:
            hmd.pos[:] = (0.001 * rng.normal(), 1.65 + 0.0005 * rng.normal(), 0.001 * rng.normal())
            q = qrot_y_s(math.radians(0.15 * rng.normal()))
            hmd.raw_rot[:] = q; hmd.rot[:] = q; hmd.data_tick(t_ns)
            lh.pos[0] = -0.25 + 0.001 * rng.normal(); lh.data_tick(t_ns)
            rh.pos[0] = 0.25 + 0.001 * rng.normal(); rh.data_tick(t_ns)
            for im in imus:
                im.data_tick(t_ns)
        assert guard.update(hmd, imus, t_ns, lh, rh) == Event.NONE

    # HMD recenters +45 deg on tick 0; controllers receive the transform 2 ticks (4 ms) later!
    rad = math.radians(45.0)
    ry = qrot_y_s(rad)
    t_ns += 2_000_000
    hmd.pos[:] = _rot_y_vec(hmd.pos, rad)
    hmd.raw_rot[:] = qmul_s(*ry, *hmd.rot); hmd.rot[:] = hmd.raw_rot; hmd.data_tick(t_ns)
    assert guard.update(hmd, imus, t_ns, lh, rh) == Event.STALL_HOLD

    committed = False
    for k in range(1, 60):
        t_ns += 2_000_000
        if k == 2:
            for c in (lh, rh):
                c.pos[:] = _rot_y_vec(c.pos, rad)
                c.raw_rot[:] = qmul_s(*ry, *c.rot); c.rot[:] = c.raw_rot; c.data_tick(t_ns)
        elif k % 5 == 0:
            hmd.pos[0] += 0.0003 * rng.normal(); hmd.data_tick(t_ns)
            lh.pos[0] += 0.0003 * rng.normal(); lh.data_tick(t_ns)
            rh.pos[0] += 0.0003 * rng.normal(); rh.data_tick(t_ns)
            for im in imus:
                im.data_tick(t_ns)
        ev = guard.update(hmd, imus, t_ns, lh, rh)
        if ev == Event.RECENTER_SHIFT:
            committed = True
            break
    assert committed and abs(guard.total_shift_deg - 45.0) < 0.5


@pytest.mark.parametrize("use_fallback", [False, True])
def test_ik_heading_manager_forwards_assigned_and_fallback_controllers(use_fallback: bool) -> None:
    """IkHeadingManager.pre_update_pose forwards l_hand_tracker/r_hand_tracker AND fallback_trackers_override."""
    from shark_py.shark.ik_heading_manager import IkHeadingManager
    from shark_py.slimevr.human_skeleton import HumanSkeleton

    hmd = _make_hmd(allow_vel=False)
    imus = _make_imus(9)
    lh = _make_ctrl(50, (-0.25, 1.10, -0.35))
    rh = _make_ctrl(51, (0.25, 1.10, -0.35))
    if use_fallback:
        lh.name = "Left Controller"
        rh.name = "Right Controller"
        lh.position = TrackerPosition.NONE
        rh.position = TrackerPosition.NONE
        skel = HumanSkeleton([hmd] + imus)
        assert skel.l_hand_tracker is None and skel.r_hand_tracker is None
        skel.fallback_trackers_override = [lh, rh]  # type: ignore[attr-defined]
    else:
        skel = HumanSkeleton([hmd, lh, rh] + imus)
        assert skel.l_hand_tracker is lh and skel.r_hand_tracker is rh

    mgr = IkHeadingManager(skel, startBackgroundWorker=False)
    t_ns = 1_000_000_000
    for k in range(25):
        t_ns += 10_000_000
        hmd.pos[:] = (0.001 * (k % 3), 1.65, 0.0); hmd.data_tick(t_ns)
        lh.pos[0] = -0.25 + 0.001 * (k % 3); lh.data_tick(t_ns)
        rh.pos[0] = 0.25 + 0.001 * (k % 3); rh.data_tick(t_ns)
        for im in imus:
            im.data_tick(t_ns)
        mgr.pre_update_pose(t_ns)
    assert mgr.hmd_recenter_guard.recenter_count == 0

    # Non-rigid HMD +25 deg yaw snap while controllers stay unmoved -> controller SE(2) MUST reject!
    rad = math.radians(25.0)
    t_ns += 10_000_000
    hmd.pos[:] = (0.04, 1.65, 0.01)
    hmd.raw_rot[:] = qmul_s(*qrot_y_s(rad), *hmd.rot); hmd.rot[:] = hmd.raw_rot; hmd.data_tick(t_ns)
    lh.pos[0] = -0.25; lh.data_tick(t_ns)
    rh.pos[0] = 0.25; rh.data_tick(t_ns)
    for im in imus:
        im.data_tick(t_ns)
    mgr.pre_update_pose(t_ns)
    assert mgr.hmd_recenter_guard.is_pending_recenter
    assert int(mgr.hmd_recenter_guard.state.u8[HRG_U8_PEND_CTRL_OK]) == 0

    # Settle 120 ms with controllers still unmoved -> must abort to STALL_HOLD past 25 ms, 0 recenters!
    for k in range(12):
        t_ns += 10_000_000
        hmd.pos[0] += 0.0004 * ((k % 2) * 2 - 1); hmd.data_tick(t_ns)
        lh.pos[0] = -0.25 + 0.0003 * ((k % 2) * 2 - 1); lh.data_tick(t_ns)
        rh.pos[0] = 0.25 + 0.0003 * ((k % 2) * 2 - 1); rh.data_tick(t_ns)
        for im in imus:
            im.data_tick(t_ns)
        mgr.pre_update_pose(t_ns)
    assert mgr.hmd_recenter_guard.recenter_count == 0
    assert not mgr.hmd_recenter_guard.is_pending_recenter

    if use_fallback:
        # Clearing fallback_trackers_override must clear cached fallback controllers so a
        # subsequent HMD-only +25 deg recenter commits cleanly even with lh/rh unmoved.
        skel.fallback_trackers_override = None  # type: ignore[attr-defined]
        for k in range(35):
            t_ns += 10_000_000
            hmd.pos[0] += 0.0005 * ((k % 2) * 2 - 1); hmd.data_tick(t_ns)
            lh.pos[0] = -0.25 + 0.0003 * ((k % 2) * 2 - 1); lh.data_tick(t_ns)
            rh.pos[0] = 0.25 + 0.0003 * ((k % 2) * 2 - 1); rh.data_tick(t_ns)
            for im in imus:
                im.data_tick(t_ns)
            mgr.pre_update_pose(t_ns)
        assert mgr._hrg_cached_l_hand is None and mgr._hrg_cached_r_hand is None
        t_ns += 10_000_000
        hmd.pos[:] = _rot_y_vec(hmd.pos, rad)
        hmd.raw_rot[:] = qmul_s(*qrot_y_s(rad), *hmd.rot); hmd.rot[:] = hmd.raw_rot; hmd.data_tick(t_ns)
        lh.data_tick(t_ns); rh.data_tick(t_ns)
        for im in imus:
            im.data_tick(t_ns)
        mgr.pre_update_pose(t_ns)
        for k in range(12):
            t_ns += 10_000_000
            hmd.pos[0] += 0.0004 * ((k % 2) * 2 - 1); hmd.data_tick(t_ns)
            lh.data_tick(t_ns); rh.data_tick(t_ns)
            for im in imus:
                im.data_tick(t_ns)
            mgr.pre_update_pose(t_ns)
        assert mgr.hmd_recenter_guard.recenter_count == 1
    mgr.shutdown()


@pytest.mark.parametrize("return_non_rigid", [False, True])
def test_cut_tick_controller_dropout_non_rigid_recovery_rejected(return_non_rigid: bool) -> None:
    """Cut-tick controller dropout (pre_mask != 0, ctrl_mask_now == 0) must not vacuously pass SE(2)."""
    guard = HmdRecenterGuard()
    hmd = _make_hmd(allow_vel=False)
    imus = _make_imus(9)
    lh = _make_ctrl(50, (-0.25, 1.10, -0.35))
    rh = _make_ctrl(51, (0.25, 1.10, -0.35))
    t_ns = 1_000_000_000

    for k in range(25):
        t_ns += 10_000_000
        hmd.pos[:] = (0.001 * (k % 3), 1.65, 0.0); hmd.data_tick(t_ns)
        lh.pos[0] = -0.25 + 0.001 * (k % 3); lh.data_tick(t_ns)
        rh.pos[0] = 0.25 + 0.001 * (k % 3); rh.data_tick(t_ns)
        for im in imus:
            im.data_tick(t_ns)
        assert guard.update(hmd, imus, t_ns, lh, rh) == Event.NONE

    # Cut tick: HMD jumps +30 deg while BOTH controllers drop out (ctrl_mask_now == 0)
    t_ns += 10_000_000
    rad = math.radians(30.0)
    hmd.pos[:] = (0.05, 1.65, 0.01)
    hmd.raw_rot[:] = qmul_s(*qrot_y_s(rad), *hmd.rot); hmd.rot[:] = hmd.raw_rot; hmd.data_tick(t_ns)
    for im in imus:
        im.data_tick(t_ns)
    assert guard.update(hmd, imus, t_ns, None, None) == Event.STALL_HOLD
    assert guard.is_pending_recenter
    assert int(guard.state.u8[HRG_U8_PEND_CTRL_OK]) == 0  # must NOT be vacuous 1

    # Next 120 ms: either stay dropped OR return at 20 ms with non-rigid (un-rotated) pose
    saw_abort_stall = False
    for k in range(1, 13):
        t_ns += 10_000_000
        hmd.pos[0] += 0.0003 * ((k % 2) * 2 - 1); hmd.data_tick(t_ns)
        for im in imus:
            im.data_tick(t_ns)
        if return_non_rigid and k >= 2:
            lh.pos[0] = -0.25 + 0.0002 * ((k % 2) * 2 - 1); lh.data_tick(t_ns)
            rh.pos[0] = 0.25 + 0.0002 * ((k % 2) * 2 - 1); rh.data_tick(t_ns)
            ev = guard.update(hmd, imus, t_ns, lh, rh)
        else:
            ev = guard.update(hmd, imus, t_ns, None, None)
        if ev == Event.STALL_HOLD:
            saw_abort_stall = True
        assert ev != Event.RECENTER_SHIFT
    assert saw_abort_stall
    assert guard.recenter_count == 0 and (not guard.is_pending_recenter)


def test_sub_25ms_double_cut_while_pend_ctrl_unverified_aborts_to_stall_hold() -> None:
    """A 2nd cut arriving while pend_ctrl_ok == 0 must abort cleanly to STALL_HOLD instead of composing."""
    guard = HmdRecenterGuard()
    hmd = _make_hmd(allow_vel=False)
    imus = _make_imus(9)
    lh = _make_ctrl(50, (-0.25, 1.10, -0.35))
    rh = _make_ctrl(51, (0.25, 1.10, -0.35))
    t_ns = 1_000_000_000

    for k in range(25):
        t_ns += 10_000_000
        hmd.pos[:] = (0.001 * (k % 3), 1.65, 0.0); hmd.data_tick(t_ns)
        lh.pos[0] = -0.25 + 0.001 * (k % 3); lh.data_tick(t_ns)
        rh.pos[0] = 0.25 + 0.001 * (k % 3); rh.data_tick(t_ns)
        for im in imus:
            im.data_tick(t_ns)
        assert guard.update(hmd, imus, t_ns, lh, rh) == Event.NONE

    # Cut 1: +25 deg HMD jump while controllers have NOT shifted (pend_ctrl_ok == 0)
    t_ns += 10_000_000
    hmd.pos[:] = (0.05, 1.65, 0.0)
    hmd.raw_rot[:] = qmul_s(*qrot_y_s(math.radians(25.0)), *hmd.rot); hmd.rot[:] = hmd.raw_rot; hmd.data_tick(t_ns)
    lh.data_tick(t_ns); rh.data_tick(t_ns)
    for im in imus:
        im.data_tick(t_ns)
    assert guard.update(hmd, imus, t_ns, lh, rh) == Event.STALL_HOLD
    assert guard.is_pending_recenter and int(guard.state.u8[HRG_U8_PEND_CTRL_OK]) == 0

    # Cut 2 arrives 10 ms later (< 25 ms) while pend_ctrl_ok is STILL 0 -> MUST abort to STALL_HOLD!
    t_ns += 10_000_000
    hmd.pos[:] = (0.10, 1.65, 0.0)
    hmd.raw_rot[:] = qmul_s(*qrot_y_s(math.radians(20.0)), *hmd.rot); hmd.rot[:] = hmd.raw_rot; hmd.data_tick(t_ns)
    lh.data_tick(t_ns); rh.data_tick(t_ns)
    for im in imus:
        im.data_tick(t_ns)
    assert guard.update(hmd, imus, t_ns, lh, rh) == Event.STALL_HOLD
    assert not guard.is_pending_recenter

    # Continue settling 120 ms -> must stay at 0 recenters!
    for k in range(12):
        t_ns += 10_000_000
        hmd.pos[0] += 0.0003 * ((k % 2) * 2 - 1); hmd.data_tick(t_ns)
        lh.data_tick(t_ns); rh.data_tick(t_ns)
        for im in imus:
            im.data_tick(t_ns)
        assert guard.update(hmd, imus, t_ns, lh, rh) != Event.RECENTER_SHIFT
    assert guard.recenter_count == 0


@pytest.mark.parametrize("server_hz", [50, 1000])
def test_50hz_and_1000hz_server_with_90hz_hmd_recenter(server_hz: int) -> None:
    """50 Hz (20 ms) and 1000 Hz (1 ms) server ticks polling 90 Hz HMD + controllers commit rigid SE(2)."""
    guard = HmdRecenterGuard()
    hmd = _make_hmd(allow_vel=False)
    imus = _make_imus(9)
    lh = _make_ctrl(50, (-0.25, 1.10, -0.35))
    rh = _make_ctrl(51, (0.25, 1.10, -0.35))
    dt_ns = int(round(1_000_000_000 / server_hz))
    hmd_period_ns = int(round(1_000_000_000 / 90.0))
    t_ns = 1_000_000_000
    next_hmd_ns = t_ns
    rng = np.random.default_rng(100 + server_hz)

    # 0.40 s calm warmup
    n_warm = int(round(0.40 * server_hz))
    for _ in range(n_warm):
        t_ns += dt_ns
        if t_ns >= next_hmd_ns:
            while next_hmd_ns <= t_ns:
                next_hmd_ns += hmd_period_ns
            hmd.pos[:] = (0.001 * rng.normal(), 1.65 + 0.0005 * rng.normal(), 0.001 * rng.normal())
            q = qrot_y_s(math.radians(0.12 * rng.normal()))
            hmd.raw_rot[:] = q; hmd.rot[:] = q; hmd.data_tick(t_ns)
            lh.pos[0] = -0.25 + 0.001 * rng.normal(); lh.data_tick(t_ns)
            rh.pos[0] = 0.25 + 0.001 * rng.normal(); rh.data_tick(t_ns)
            for im in imus:
                im.data_tick(t_ns)
        assert guard.update(hmd, imus, t_ns, lh, rh) == Event.NONE

    # Rigid SE(2) +45 deg playspace recenter
    rad = math.radians(45.0)
    ry = qrot_y_s(rad)
    t_ns += dt_ns
    hmd.pos[:] = _rot_y_vec(hmd.pos, rad)
    hmd.raw_rot[:] = qmul_s(*ry, *hmd.rot); hmd.rot[:] = hmd.raw_rot; hmd.data_tick(t_ns)
    for c in (lh, rh):
        c.pos[:] = _rot_y_vec(c.pos, rad)
        c.raw_rot[:] = qmul_s(*ry, *c.rot); c.rot[:] = c.raw_rot; c.data_tick(t_ns)
    for im in imus:
        im.data_tick(t_ns)
    assert guard.update(hmd, imus, t_ns, lh, rh) == Event.STALL_HOLD

    # Settle for up to 0.20 s -> must commit exact +45.0 deg!
    committed = False
    n_settle = int(round(0.20 * server_hz))
    for _ in range(n_settle):
        t_ns += dt_ns
        if t_ns >= next_hmd_ns:
            while next_hmd_ns <= t_ns:
                next_hmd_ns += hmd_period_ns
            hmd.pos[0] += 0.0003 * rng.normal(); hmd.data_tick(t_ns)
            lh.pos[0] += 0.0003 * rng.normal(); lh.data_tick(t_ns)
            rh.pos[0] += 0.0003 * rng.normal(); rh.data_tick(t_ns)
            for im in imus:
                im.data_tick(t_ns)
        if guard.update(hmd, imus, t_ns, lh, rh) == Event.RECENTER_SHIFT:
            committed = True
            break
    assert committed and guard.recenter_count == 1
    assert abs(guard.total_shift_deg - 45.0) < 0.5
