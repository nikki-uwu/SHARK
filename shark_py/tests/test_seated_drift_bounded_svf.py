"""Tier 1 regression tests for SeatedLyingDriftEstimator bounded SVF4 spans,
always-on posterior variance shrinkage, and yaw-reset A_obs trace capping.

Invariants tested:
  1. Multi-hour zero-reset svfAnc leverage bound: over 110 min of active wear
     with reversing non-stationary drift and gentle pitch/roll excursions,
     ||phi_pcb|| stays bounded via periodic Schur c_0 marginalization,
     max eigenvalue of A_obs[:3,:3] stays < 100 (vs ~75,000..95,000 unpatched),
     orthogonal bias ||b_perp|| stays < 1.0 dpm, and subsequent 18-min
     reclined sitting with 0 real drift produces < 0.25 deg false pull.
  2. Always-on posterior variance guard (blk5 >= 1): after admitting upright
     blk5 observations while orthogonal axes remain unobserved, tilting onto
     an unobserved orthogonal axis reports true posterior uncertainty (vp >= vn)
     rather than frequentist covBNoise -> 0, suppressing hallucinated b_perp.
  3. Yaw-reset A_obs trace cap: on_yaw_reset() preserves learned b_pcb to
     machine precision when trace(A_obs[:3,:3]) <= YAW_RESET_A_OBS_TRACE_CAP,
     and caps bloated pre-reset trace(A_obs[:3,:3]) <= 15.0 + 1e-9 while
     allowing post-reset blk5 observations to adapt cleanly.
  4. Preservation of genuine slow 2.0 dpm drift, 3-axis multi-posture learning
     (axes [1, 2, 3], 150 deg seated tracking), and b_walk vs b_pcb separation.
  5. Rollover 1-tick SVF4 glitch resilience: injecting a +170 deg 1-tick SVF4
     outlier directly on the phi_norm >= 6.0 rollover tick attenuates the new
     span anchor weight w0 = hub / se^2 so |b_y| stays < 0.05 dpm and shrunk
     drift output remains 0.0 both immediately and across the following span.

Tier: Tier 1 (pure data/logic, parallel-safe, zero shared mutable state).
Headroom budget: 1 core (OMP/OPENBLAS/MKL/NUMBA/TORCH_NUM_THREADS=1), < 0.5 GB RAM.
"""
from __future__ import annotations

import math
import numpy as np

from shark_py.shark.seated_lying_drift import (
    PHI_SVF_SPAN_MAX_MIN,
    SeatedLyingDriftEstimator,
    YAW_RESET_A_OBS_TRACE_CAP,
    _eval_shrink,
    _solve_rls,
)
from shark_py.slimevr.math_quat import qmul_s, qto_mat3_s, wrap_deg

DEG_TO_RAD = math.pi / 180.0


def _axis_angle_q(ax: float, ay: float, az: float, ang_rad: float):
    n = math.sqrt(ax * ax + ay * ay + az * az)
    if n < 1e-12 or abs(ang_rad) < 1e-15:
        return (1.0, 0.0, 0.0, 0.0)
    h = 0.5 * ang_rad
    s = math.sin(h) / n
    return (math.cos(h), ax * s, ay * s, az * s)


def _yaw_q(deg: float):
    return _axis_angle_q(0.0, 1.0, 0.0, deg * DEG_TO_RAD)


def _euler_yzx_q(pitch_deg: float, yaw_deg: float, roll_deg: float):
    qy = _axis_angle_q(0.0, 1.0, 0.0, yaw_deg * DEG_TO_RAD)
    qz = _axis_angle_q(0.0, 0.0, 1.0, roll_deg * DEG_TO_RAD)
    qx = _axis_angle_q(1.0, 0.0, 0.0, pitch_deg * DEG_TO_RAD)
    return qmul_s(*qmul_s(*qy, *qz), *qx)


def _from_to_q(ux: float, uy: float, uz: float, vx: float, vy: float, vz: float):
    nu = math.sqrt(ux * ux + uy * uy + uz * uz)
    nv = math.sqrt(vx * vx + vy * vy + vz * vz)
    ax, ay, az = ux / nu, uy / nu, uz / nu
    bx, by, bz = vx / nv, vy / nv, vz / nv
    d = max(-1.0, min(1.0, ax * bx + ay * by + az * bz))
    if d > 1.0 - 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    if d < -1.0 + 1e-12:
        ox, oy, oz = (0.0, 1.0, 0.0) if abs(ax) > 0.9 else (1.0, 0.0, 0.0)
        return _axis_angle_q(ay * oz - az * oy, az * ox - ax * oz, ax * oy - ay * ox, math.pi)
    return _axis_angle_q(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx, math.acos(d))


def _make_bufs():
    return {
        "qx": np.zeros(9, dtype=np.float64),
        "qy": np.zeros(9, dtype=np.float64),
        "qz": np.zeros(9, dtype=np.float64),
        "qw": np.ones(9, dtype=np.float64),
        "acc": np.zeros(9, dtype=np.float64),
        "fr": np.ones(9, dtype=np.bool_),
        "ay": np.zeros(9, dtype=np.float64),
        "au": np.ones(9, dtype=np.float64),
        "ca": np.zeros(9, dtype=np.float64),
        "da": np.zeros(9, dtype=np.float64),
        "m": np.zeros(9, dtype=np.float64),
    }


def _set_all_q(b, q):
    qto_mat3_s(q[0], q[1], q[2], q[3], b["m"], 0)
    up_y = b["m"][4]
    yaw_d = SeatedLyingDriftEstimator.verticalYawDegFromMat3(b["m"], 0)
    b["qw"][:] = q[0]
    b["qx"][:] = q[1]
    b["qy"][:] = q[2]
    b["qz"][:] = q[3]
    b["au"][:] = up_y
    b["ay"][:] = yaw_d


def test_multihour_reversing_svf_bounds_leverage_and_b_perp() -> None:
    """Invariant 1: 110 min zero-reset reversing wear drift keeps eigs(A_obs) and b_perp bounded."""
    est = SeatedLyingDriftEstimator(stagger_blocks=False)
    b = _make_bufs()
    dt = 0.04
    slot = 2
    svf_cor = np.zeros(9, dtype=np.float64)
    svf_mask = np.zeros(9, dtype=np.bool_)
    svf_mask[slot] = True
    svf_info = np.full(9, 400.0, dtype=np.float64)

    # 60 s quiet standing (10 upright blk5)
    b["acc"][:] = 0.05
    _set_all_q(b, (1.0, 0.0, 0.0, 0.0))
    for _ in range(int(60.0 / dt)):
        est.step_tick(dt, False, True, True, True, b["qx"], b["qy"], b["qz"], b["qw"],
                      b["acc"], b["fr"], b["ay"], b["au"], b["ca"], b["da"])

    # 110 min active wear with reversing wear drift (+2.9 -> -10.5 -> -5.4 deg) & mild posture tilt
    b["acc"][:] = 0.85
    n_tot = int(6600.0 / dt)
    for i in range(n_tot):
        frac = (i * dt) / 6600.0
        y_true = (2.9 + (-10.5 - 2.9) * (frac / 0.75)) if frac < 0.75 else (-10.5 + (-5.4 - (-10.5)) * ((frac - 0.75) / 0.25))
        _set_all_q(b, _euler_yzx_q(0.5 + 3.5 * frac, y_true, 0.4 * math.sin(2.0 * math.pi * frac)))
        est.step_tick(dt, False, True, True, True, b["qx"], b["qy"], b["qz"], b["qw"],
                      b["acc"], b["fr"], b["ay"], b["au"], b["ca"], b["da"])
        if (i + 1) % 500 == 0:
            svf_cor[slot] = wrap_deg(-y_true)
            est.feed_svf_anchors(svf_cor, svf_mask, svf_info, 400.0, 180.0, False, False, False)

    ao3 = est.state.rls[slot, 2].reshape(5, 5)[:3, :3]
    e_ao = np.linalg.eigvalsh(0.5 * (ao3 + ao3.T))
    b_pre = est.get_estimated_bpcb(slot)
    b_perp = math.hypot(float(b_pre[0]), float(b_pre[2]))
    assert float(e_ao[2]) < 100.0, f"A_obs max eig exploded: {e_ao[2]:.1f}"
    assert b_perp < 1.0, f"Hallucinated b_perp too large: {b_perp:.3f} dpm"

    # Yaw reset + 18 min reclined sit at 0 real drift must hold cleanly
    est.on_yaw_reset()
    b["acc"][:] = 0.02
    _set_all_q(b, _euler_yzx_q(-28.0, 0.0, 0.0))
    for _ in range(int(1080.0 / dt)):
        est.step_tick(dt, True, True, True, True, b["qx"], b["qy"], b["qz"], b["qw"],
                      b["acc"], b["fr"], b["ay"], b["au"], b["ca"], b["da"])
    pull = abs(float(est.get_telemetry().appliedSeatedDeg[slot]))
    assert pull < 0.25, f"False reclined sit pull after 2-hr wear: {pull:.3f} deg"


def test_varpost_guards_unobserved_orthogonal_axis_after_blk5() -> None:
    """Invariant 2: blk5 >= 1 on upright Y must NOT collapse uncertainty on unobserved orthogonal Z."""
    est = SeatedLyingDriftEstimator(stagger_blocks=False)
    st = est.state
    k = 2
    # Admit 10 upright blk5 along g = (0, 1, 0) with 0 dpm -> strong precision on Y, zero on X/Z
    w_up = 10.0 * 0.16
    st.rls[k, 0, 6] += w_up
    # Add tiny noisy observation along Z (A_obs_zz = 0.08) pulling b_z to +2.0 dpm
    st.rls[k, 0, 12] += 0.08
    st.cx[k, 0, 2] += 0.08 * 6.0  # posterior b_z = 0.48 / 0.24 = +2.0 dpm
    st.si[k, 3] = 10  # blk5AdmittedCount == 10 (>= 1)
    _solve_rls(k, st.rls, st.cx, st.cov, st.si, st.a_prior)

    # Frequentist covBNoise along Z is 0.08 / 0.24^2 = 1.389 (sig_n = 1.18), whereas
    # posterior varPost along Z is 1 / 0.24 = 4.167 (sig_p = 2.04 -> db = 2.45 > 2.0 dpm!)
    est_z = float(_eval_shrink(0.0, 0.0, 1.0, st.cx[k, 1], st.cov[k], st.rls[k, 3]))
    assert abs(est_z) < 1e-12, f"Unobserved orthogonal b_z should be shrunk to 0, got {est_z:.4f} dpm"


def test_yaw_reset_caps_bloated_a_obs_and_preserves_normal_state() -> None:
    """Invariant 3: on_yaw_reset preserves exact b_pcb when tr <= cap, and caps bloated A_obs."""
    est = SeatedLyingDriftEstimator(stagger_blocks=False)
    b = _make_bufs()
    dt = 0.04
    ang = 0.0
    for _ in range(int(120.0 / dt)):
        ang += (4.5 / 60.0) * dt
        _set_all_q(b, _yaw_q(ang))
        est.step_tick(dt, True, True, True, True, b["qx"], b["qy"], b["qz"], b["qw"],
                      b["acc"], b["fr"], b["ay"], b["au"], b["ca"], b["da"])
    bp_small_pre = est.get_estimated_bpcb(2).copy()
    est.on_yaw_reset()
    bp_small_post = est.get_estimated_bpcb(2).copy()
    assert float(np.max(np.abs(bp_small_pre - bp_small_post))) < 1e-9

    # Inject bloated pre-reset A_obs (trace = 90.0) with stale +1.0 dpm bias
    st = est.state
    k = 2
    st.rls[k, 0, :] = st.a_prior.copy()
    st.cx[k, 0, :] = 0.0
    st.rls[k, 0, 6] += 90.0
    st.cx[k, 0, 1] += 90.0 * 1.0
    _solve_rls(k, st.rls, st.cx, st.cov, st.si, st.a_prior)
    est.on_yaw_reset()

    ao = st.rls[k, 2].reshape(5, 5)[:3, :3]
    tr_post = float(np.trace(ao))
    assert tr_post <= YAW_RESET_A_OBS_TRACE_CAP + 1e-9, f"Post-reset trace not capped: {tr_post:.3f}"
    # Well-observed direction stays near +1.0 dpm
    assert abs(float(est.get_estimated_bpcb(k)[1]) - 1.0) < 0.05

    # Feed post-reset blk5 blocks along Y at +2.5 dpm: trace cap allows clean adaptation > +1.5 dpm
    # (uncapped A_obs = 90.0 would stall near ~1.15 dpm over the same 5-min seated bout).
    blk5_pre = int(st.si[k, 3])
    b["acc"][:] = 0.02
    ang = 0.0
    for _ in range(int(305.0 / dt)):
        ang += (2.5 / 60.0) * dt
        _set_all_q(b, _yaw_q(ang))
        est.step_tick(dt, True, True, True, True, b["qx"], b["qy"], b["qz"], b["qw"],
                      b["acc"], b["fr"], b["ay"], b["au"], b["ca"], b["da"])
    blk5_added = int(st.si[k, 3]) - blk5_pre
    b_y_post = float(est.get_estimated_bpcb(k)[1])
    assert blk5_added >= 60, f"Expected >= 60 admitted post-reset blk5 blocks, got {blk5_added}"
    assert b_y_post > 1.5, f"Post-reset b_pcb[1] failed to adapt above +1.5 dpm: {b_y_post:.4f}"


def test_preserves_slow_2dpm_drift_and_3axis_tracking() -> None:
    """Invariant 4: preserves genuine 2.0 dpm slow drift and 3-axis multi-posture SVF4+blk5 learning."""
    est = SeatedLyingDriftEstimator(stagger_blocks=False)
    b = _make_bufs()
    dt = 0.04
    slot = 1
    svf_cor = np.zeros(9, dtype=np.float64)
    svf_mask = np.zeros(9, dtype=np.bool_)
    svf_mask[slot] = True
    svf_info = np.full(9, 400.0, dtype=np.float64)
    cum = 0.0

    # 100 s quiet standing (20 blk5) + 140 s walking SVF4 + 133 s sit at genuine +2.0 dpm
    b["acc"][:] = 0.05
    for _ in range(int(100.0 / dt)):
        cum += (2.0 / 60.0) * dt
        _set_all_q(b, _yaw_q(cum))
        est.step_tick(dt, False, True, True, True, b["qx"], b["qy"], b["qz"], b["qw"],
                      b["acc"], b["fr"], b["ay"], b["au"], b["ca"], b["da"])
    b["acc"][:] = 0.80
    for i in range(int(140.0 / dt)):
        cum += (2.0 / 60.0) * dt
        _set_all_q(b, _yaw_q(cum))
        est.step_tick(dt, False, True, True, True, b["qx"], b["qy"], b["qz"], b["qw"],
                      b["acc"], b["fr"], b["ay"], b["au"], b["ca"], b["da"])
        if (i + 1) % 250 == 0:
            svf_cor[slot] = wrap_deg(-cum)
            est.feed_svf_anchors(svf_cor, svf_mask, svf_info, 400.0, 180.0, False, False, False)
    b["acc"][:] = 0.02
    a0 = float(est.get_telemetry().appliedSeatedDeg[slot])
    c0 = cum
    for _ in range(int(133.0 / dt)):
        cum += (2.0 / 60.0) * dt
        _set_all_q(b, _yaw_q(cum))
        est.step_tick(dt, True, True, True, True, b["qx"], b["qy"], b["qz"], b["qw"],
                      b["acc"], b["fr"], b["ay"], b["au"], b["ca"], b["da"])
    d_true = cum - c0
    d_app = float(est.get_telemetry().appliedSeatedDeg[slot]) - a0
    assert abs(d_true + d_app) < 1.0, f"Slow 2.0 dpm drift suppressed: true={d_true:.2f}, app={d_app:.2f}"

    # Verify 3-axis learning (180 s SVF4 on g0 -> 1 axis; 180 s blk5 on g1 -> 2; 180 s blk5 on g2 -> 3)
    est3 = SeatedLyingDriftEstimator(stagger_blocks=False)
    b3 = _make_bufs()
    q_m = _euler_yzx_q(35.0, -50.0, 28.0)
    poses = [
        (1.0, 0.0, 0.0, 0.0),
        _from_to_q(0.0, 0.0, 1.0, 0.0, 1.0, 0.0),
        _from_to_q(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    ]
    svf_mask2 = np.zeros(9, dtype=np.bool_)
    svf_mask2[2] = True
    cum3 = 0.0
    m_tmp = np.zeros(9, dtype=np.float64)
    b_true = np.array([2.5, -3.0, 2.0], dtype=np.float64)
    for idx_p, qp in enumerate(poses):
        qm = qmul_s(*qp, *q_m)
        qto_mat3_s(qm[0], qm[1], qm[2], qm[3], m_tmp, 0)
        g = np.array([m_tmp[3], m_tmp[4], m_tmp[5]], dtype=np.float64)
        g /= np.linalg.norm(g)
        rate = float(np.dot(g, b_true))
        b3["acc"][:] = 0.40 if idx_p == 0 else 0.0
        for i in range(int(180.0 / dt)):
            cum3 += (rate / 60.0) * dt
            _set_all_q(b3, qmul_s(*qmul_s(*_yaw_q(cum3), *qp), *q_m))
            est3.step_tick(dt, idx_p > 0, True, True, True, b3["qx"], b3["qy"], b3["qz"], b3["qw"],
                           b3["acc"], b3["fr"], b3["ay"], b3["au"], b3["ca"], b3["da"])
            if idx_p == 0 and ((i + 1) % 125 == 0):
                svf_cor[2] = wrap_deg(-cum3)
                est3.feed_svf_anchors(svf_cor, svf_mask2, svf_info, 400.0, 180.0, False, False, False)
        assert int(est3.get_telemetry().learnedAxisCount[2]) == idx_p + 1


def test_rollover_1tick_svf_glitch_hub_weighted() -> None:
    """Invariant 5: 1-tick +170 deg SVF4 glitch on phi_norm >= 6.0 rollover keeps |b_y| < 0.05 and shrunk == 0."""
    est = SeatedLyingDriftEstimator(stagger_blocks=False)
    b = _make_bufs()
    b["acc"][:] = 0.85
    _set_all_q(b, (1.0, 0.0, 0.0, 0.0))
    dt = 0.04
    slot = 2
    svf_cor = np.zeros(9, dtype=np.float64)
    svf_mask = np.zeros(9, dtype=np.bool_)
    svf_mask[slot] = True
    svf_info = np.full(9, 400.0, dtype=np.float64)

    glitched = False
    by_imm = 0.0
    shrunk_imm = 0.0
    for i in range(int(720.0 / dt)):
        est.step_tick(dt, False, True, True, True, b["qx"], b["qy"], b["qz"], b["qw"],
                      b["acc"], b["fr"], b["ay"], b["au"], b["ca"], b["da"])
        if (i + 1) % 500 == 0:
            phi_n = math.sqrt(
                float(est.state.sv[slot, 0]) ** 2
                + float(est.state.sv[slot, 1]) ** 2
                + float(est.state.sv[slot, 2]) ** 2
            )
            if (not glitched) and phi_n >= PHI_SVF_SPAN_MAX_MIN:
                svf_cor[slot] = -170.0
                glitched = True
                est.feed_svf_anchors(svf_cor, svf_mask, svf_info, 400.0, 180.0, False, False, False)
                by_imm = float(est.get_estimated_bpcb(slot)[1])
                shrunk_imm = float(est.get_telemetry().estDriftDpm[slot])
            else:
                svf_cor[slot] = 0.0
                est.feed_svf_anchors(svf_cor, svf_mask, svf_info, 400.0, 180.0, False, False, False)

    by_post = float(est.get_estimated_bpcb(slot)[1])
    shrunk_post = float(est.get_telemetry().estDriftDpm[slot])
    assert glitched, "Rollover tick (phi_norm >= PHI_SVF_SPAN_MAX_MIN) was never reached"
    assert abs(by_imm) < 0.05, f"Immediate rollover glitch bias too large: {by_imm:.5f} dpm"
    assert shrunk_imm == 0.0, f"Immediate shrunk drift non-zero after rollover glitch: {shrunk_imm:.5f}"
    assert abs(by_post) < 0.05, f"Post-rollover span glitch bias too large: {by_post:.5f} dpm"
    assert shrunk_post == 0.0, f"Post-rollover shrunk drift non-zero: {shrunk_post:.5f}"
