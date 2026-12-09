"""Unit tests for Option B live physics fixes (Fix 1 polarity verify + EB_VER decoupling/relearn + Fix 2 BgRef smooth strap fusion).

Invariants tested:
- Tier 1 parallel-safe pure logic & kinematics (0 shared mutable state, < 1 GB RAM, 1 core).
1. Fix 1: Polarity quarantine + confirm preserve clean warm/verified priors into
   EB_VER=True, EB_VLOCK=False while clearing corrupted Gram/RHS/BgRef/slot SVF4,
   withholding WK_SNAP_FROZEN_ONLINE_U until verified, hard-wiping cold unverified
   edges, keeping swap-only preserve_prior=False hard-wiping, and rejecting a 10 cm
   shifted strap within ~3-5 s of excited motion so OTPE re-learns cleanly (with
   clean rigid-body bout-seed accelerating re-learn while keeping EB_GREEN=False,
   EB_CYAW=True, and rejecting high-residual poke bouts from seeding).
2. EB_VER strapAllGreen decoupling: otpe_is_torso_leg_all_green_njit / is_torso_leg_all_green
   returns False whenever any active torso/leg edge is unverified (EB_VER=True), while
   is_all_green() / n_green_edges() preserve existing EB_GREEN snapshot invariants.
3. Fix 2: Continuous smooth BgRef strap-confidence fusion in _step_bg_solve_njit:
   exact 0.0 at node_me <= BG_STRAP_ME_LO (3.0), exact 1.0 bit-parity at >= 12.0,
   coherent parent-child shin min(parent, child) coupling, SPD symmetry of
   congruence-scaled precision matrix, and OBS_BRIDGED withheld while w_strap < 1.0.
"""
from __future__ import annotations

import math
import numpy as np

from shark_py.shark.auto_heading_recovery import (
    AHR_B_BG_ANCHORED,
    BG_STRAP_ME_LO,
    GREEN_MIN_EIG_BG,
    OBS_BRIDGED,
    OBS_OBSERVED,
    _step_bg_solve_njit,
    make_ahr_state,
)
from shark_py.shark.otpe import (
    EB_CYAW,
    EB_GREEN,
    EB_VER,
    EB_VLOCK,
    EB_WARM,
    EF_WDT,
    U_HAS_CLEAN_RESET,
    U_HAS_LEFT_ARM,
    U_HAS_RIGHT_ARM,
    U_HAS_WAIST,
    OnlineTrackerPositionEstimator,
    _bout_innov,
    otpe_copy_online_strap_snapshot_njit,
    otpe_is_torso_leg_all_green_njit,
    otpe_seed_locked_green_njit,
)


def _make_seeded_6t_otpe() -> OnlineTrackerPositionEstimator:
    otpe = OnlineTrackerPositionEstimator()
    st = otpe.state
    st.u8[U_HAS_WAIST] = 0
    st.u8[U_HAS_LEFT_ARM] = 0
    st.u8[U_HAS_RIGHT_ARM] = 0
    u_hat = st.u_nominal.copy()
    u_hat[8, :] = np.array([0.02, 0.08, 0.06, -0.01, -0.10, 0.05], dtype=np.float64)
    u_hat[2, :] = np.array([-0.08, -0.02, 0.05, 0.02, 0.14, 0.06], dtype=np.float64)
    u_hat[3, :] = np.array([0.08, -0.02, 0.05, -0.02, 0.14, 0.06], dtype=np.float64)
    me = np.full(9, 80.0, dtype=np.float64)
    u_ch = st.u_ch_prior.copy()
    otpe_seed_locked_green_njit(st, u_hat, me, u_ch, 1.60)
    return otpe


def test_fix1_polarity_two_event_preserve_and_swap_hard_wipe() -> None:
    otpe = _make_seeded_6t_otpe()
    st = otpe.state
    u8_orig = st.u_hat[8].copy()
    u2_orig = st.u_hat[2].copy()
    u3_orig = st.u_hat[3].copy()

    # Verified locked 6T starts with strapAllGreen True
    assert bool(otpe_is_torso_leg_all_green_njit(st))
    assert otpe.is_torso_leg_all_green()
    assert otpe.is_all_green()

    for e in (8, 2, 3):
        st.gram[e, :] = 123.0
        st.rhs[e, :] = -45.0
        st.edge_f[EF_WDT, e] = 7.5
        st.bg_b[e, :] = True

    # Event A: Stage-1 quarantine on HIP (slot 0)
    otpe.reset_edges_touching_slot(0, preserve_prior=True)
    dst = np.zeros(54, dtype=np.float64)
    lmask = int(otpe_copy_online_strap_snapshot_njit(st, dst))
    for e, u_exp in ((8, u8_orig), (2, u2_orig), (3, u3_orig)):
        assert bool(st.edge_b[EB_GREEN, e])
        assert bool(st.edge_b[EB_VER, e])
        assert not bool(st.edge_b[EB_VLOCK, e])
        assert np.allclose(st.u_hat[e], u_exp, atol=1e-12)
        assert float(np.max(np.abs(st.gram[e]))) == 0.0
        assert float(np.max(np.abs(st.rhs[e]))) == 0.0
        assert float(st.edge_f[EF_WDT, e]) == 0.0
        assert not bool(np.any(st.bg_b[e]))
        assert (lmask & (1 << e)) == 0

    # Unverified EB_VER edges MUST NOT trigger strapAllGreen, while EB_GREEN snapshot invariants stay intact
    assert not bool(otpe_is_torso_leg_all_green_njit(st))
    assert not otpe.is_torso_leg_all_green()
    assert otpe.is_all_green()
    assert otpe.n_green_edges() == 5

    # Event B: Stage-2 confirm on HIP (slot 0) 4 s later
    otpe.reset_edges_touching_slot(0, preserve_prior=True)
    for e, u_exp in ((8, u8_orig), (2, u2_orig), (3, u3_orig)):
        assert bool(st.edge_b[EB_GREEN, e])
        assert bool(st.edge_b[EB_VER, e])
        assert not bool(st.edge_b[EB_VLOCK, e])
        assert np.allclose(st.u_hat[e], u_exp, atol=1e-12)
    assert not bool(otpe_is_torso_leg_all_green_njit(st))

    # Once EB_VER clears on all torso+leg edges, strapAllGreen returns True
    for e in (8, 2, 3):
        st.edge_b[EB_VER, e] = False
        st.edge_b[EB_VLOCK, e] = True
    assert bool(otpe_is_torso_leg_all_green_njit(st))

    # Swap-only site (default preserve_prior=False) MUST hard-wipe
    otpe.reset_edges_touching_slot(0)
    for e in (8, 2, 3):
        assert not bool(st.edge_b[EB_GREEN, e])
        assert not bool(st.edge_b[EB_VER, e])
        assert not bool(st.edge_b[EB_WARM, e])
        assert np.allclose(st.u_hat[e], st.u_nominal[e], atol=1e-12)
    assert not bool(otpe_is_torso_leg_all_green_njit(st))


def test_fix1_cold_unverified_edge_still_hard_wiped() -> None:
    otpe = OnlineTrackerPositionEstimator()
    st = otpe.state
    st.u8[U_HAS_WAIST] = 0
    st.u8[U_HAS_CLEAN_RESET] = 0
    st.edge_b[EB_WARM, 2] = False
    st.edge_b[EB_GREEN, 2] = False
    st.u_hat[2, :] = np.array([0.11, -0.05, 0.09, -0.07, 0.12, -0.08], dtype=np.float64)
    st.gram[2, :] = 50.0
    otpe.reset_edges_touching_slot(0, preserve_prior=True)
    assert not bool(st.edge_b[EB_GREEN, 2])
    assert not bool(st.edge_b[EB_VER, 2])
    assert np.allclose(st.u_hat[2], st.u_nominal[2], atol=1e-12)


def test_fix1_shifted_strap_10cm_rejected_and_relearned_cleanly() -> None:
    """Prove a 10 cm pre-confirm strap shift is caught by EB_VER, bout-seeded cleanly, and re-learned."""
    otpe = _make_seeded_6t_otpe()
    st = otpe.state
    otpe.reset_edges_touching_slot(0, preserve_prior=True)
    otpe.reset_edges_touching_slot(0, preserve_prior=True)
    assert bool(st.edge_b[EB_VER, 2])
    assert bool(st.edge_b[EB_WARM, 2])

    u_true = st.u_hat[2].copy()
    u_true[3] += 0.08
    u_true[5] += 0.06  # 10.0 cm shift

    dt = 0.005
    n_steps = 2000
    ages = np.zeros(9, dtype=np.float64)
    st.slot_f[1, :] = 0.0
    st.f64[0] = 0.0
    st.f64[1] = 0.0

    def _rot_mat(ax: float, ay: float, az: float) -> np.ndarray:
        ang = math.sqrt(ax * ax + ay * ay + az * az)
        if ang < 1e-12:
            return np.eye(3, dtype=np.float64)
        ux, uy, uz = ax / ang, ay / ang, az / ang
        c, s = math.cos(ang), math.sin(ang)
        t = 1.0 - c
        return np.array([
            [t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy],
            [t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux],
            [t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c],
        ], dtype=np.float64)

    ts = np.arange(n_steps + 2, dtype=np.float64) * dt
    R_p = np.zeros((n_steps + 2, 3, 3), dtype=np.float64)
    R_c = np.zeros((n_steps + 2, 3, 3), dtype=np.float64)
    for idx, t in enumerate(ts):
        R_p[idx] = _rot_mat(
            0.18 * math.sin(2.0 * math.pi * 1.1 * t),
            0.22 * math.sin(2.0 * math.pi * 1.5 * t + 0.5),
            0.16 * math.sin(2.0 * math.pi * 1.9 * t + 1.1),
        )
        R_c[idx] = _rot_mat(
            0.30 * math.sin(2.0 * math.pi * 1.4 * t + 0.3),
            0.26 * math.sin(2.0 * math.pi * 1.8 * t + 1.2),
            0.28 * math.sin(2.0 * math.pi * 2.1 * t + 2.0),
        )

    rejected_at_s = None
    immediate_err_cm = None
    for i in range(1, n_steps + 1):
        ddRp = (R_p[i + 1] - 2.0 * R_p[i] + R_p[i - 1]) / (dt * dt)
        ddRc = (R_c[i + 1] - 2.0 * R_c[i] + R_c[i - 1]) / (dt * dt)
        a_joint = np.array([
            1.5 * math.sin(2.0 * math.pi * 1.3 * ts[i]),
            0.4 * math.sin(2.0 * math.pi * 1.0 * ts[i]),
            1.5 * math.cos(2.0 * math.pi * 1.6 * ts[i]),
        ], dtype=np.float64)
        a_p = a_joint - ddRp @ u_true[:3]
        a_c = a_joint - ddRc @ u_true[3:]

        r81 = np.zeros(81, dtype=np.float64)
        a27 = np.zeros(27, dtype=np.float64)
        for s in range(9):
            r81[s * 9 : s * 9 + 9] = np.eye(3, dtype=np.float64).ravel()
        r81[0:9] = R_p[i].ravel()
        r81[9:18] = R_p[i].ravel()
        r81[27:36] = R_c[i].ravel()
        a27[0:3] = a_p
        a27[3:6] = a_p
        a27[9:12] = a_c

        otpe.step_direct(dt, a27, r81, np.array([0.0, 1.60, 0.0], dtype=np.float64))
        if rejected_at_s is None and (not bool(st.edge_b[EB_VER, 2])):
            rejected_at_s = i * dt
            assert not bool(st.edge_b[EB_GREEN, 2])
            assert not bool(st.edge_b[EB_WARM, 2])
            assert bool(st.edge_b[EB_CYAW, 2])
            immediate_err_cm = float(np.linalg.norm(st.u_hat[2, 3:] - u_true[3:])) * 100.0
            assert float(st.edge_f[EF_WDT, 2]) > 0.0

    nom_err_cm = float(np.linalg.norm(st.u_nominal[2, 3:] - u_true[3:])) * 100.0
    assert rejected_at_s is not None and rejected_at_s < 6.0, f"10 cm shift not rejected promptly: {rejected_at_s}"
    assert immediate_err_cm is not None and immediate_err_cm < 0.5 * nom_err_cm, (
        f"Bout-seed did not cut initial error >2x vs u_nominal ({immediate_err_cm:.2f} vs {nom_err_cm:.2f} cm)"
    )
    err_c = float(np.linalg.norm(st.u_hat[2, 3:] - u_true[3:]))
    assert err_c < 0.035, f"Re-learned shifted strap error too large: {err_c * 100:.2f} cm"


def test_fix1_poke_high_residual_bout_does_not_seed_gram() -> None:
    """Non-rigid poke-corrupted bout (rr_bu > VERIFY_MAX_REL_RMS) must NOT seed gram/rhs."""
    otpe = _make_seeded_6t_otpe()
    st = otpe.state
    bs = np.zeros((5, 16), dtype=np.float64)
    b0 = np.eye(4, dtype=np.float64) * 30.0
    b0[0, 0] = 500.0
    b1 = np.eye(4, dtype=np.float64) * 30.0
    b1[0, 0] = 500.0
    bs[0] = b0.ravel()
    bs[1] = b1.ravel()
    g_e = np.full(36, 99.0, dtype=np.float64)
    r_e = np.full(6, 99.0, dtype=np.float64)
    okb, rr, _du, _me, _cb, _sbv = _bout_innov(2, 1.0, bs, st.u_nominal[2], st.u_hat[2], st.bones, g_e, r_e, st.edge_f)
    assert okb
    assert rr > 0.8
    assert float(np.max(np.abs(g_e))) == 0.0
    assert float(np.max(np.abs(r_e))) == 0.0
    assert float(st.edge_f[EF_WDT, 2]) == 0.0


def test_fix2_smooth_bgref_strap_fusion_monotonic_spd_and_parent_child() -> None:
    assert BG_STRAP_ME_LO == 3.0
    assert GREEN_MIN_EIG_BG == 12.0

    def _run(me_arr: np.ndarray, obs_arr: np.ndarray) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        st = make_ahr_state()
        psi = np.array([15.0, 0.0, 15.0, 12.0, 12.0, 10.0, 10.0, 0.0, 0.0], dtype=np.float64)
        sig = np.full(9, 2.0, dtype=np.float64)
        ot_me = np.zeros(9, dtype=np.float64)
        lsp = np.zeros((9, 9), dtype=np.float64)
        for i in range(7):
            if i != 1:
                lsp[i, i] = 100.0
        lsp[0, 3] = lsp[3, 0] = -25.0
        lsp[3, 5] = lsp[5, 3] = -25.0
        sni = np.zeros(9, dtype=np.float64)
        om_yc = np.zeros(7, dtype=np.float64)
        bga = st.b9[AHR_B_BG_ANCHORED]
        rc = int(_step_bg_solve_njit(
            psi, obs_arr, sig, me_arr, ot_me, lsp.ravel(), sni,
            10.0, 10.0, True, False, False, False, 0,
            st.online_deg, st.last_step, st.bg_delta, st.bg_delta_tgt,
            bga, st.arm_ctrl_anchored, st.applied_deg,
            st.bg_vectors, st.bg_matrices, False, om_yc,
        ))
        return rc, bga.copy(), st.bg_delta_tgt.copy(), st.bg_matrices[0].copy()

    obs = np.array([OBS_OBSERVED, 0, OBS_OBSERVED, OBS_OBSERVED, OBS_OBSERVED, OBS_OBSERVED, OBS_OBSERVED, 0, 0], dtype=np.int32)

    # 1. Below or at BG_STRAP_ME_LO -> exact zero activation
    me_lo = np.full(9, BG_STRAP_ME_LO, dtype=np.float64)
    rc0, bga0, _, _ = _run(me_lo, obs)
    assert rc0 == 0
    assert not bool(np.any(bga0))

    # 2. Monotonic ramp between BG_STRAP_ME_LO and GREEN_MIN_EIG_BG, SPD-symmetric lsm2
    prev_t = -1.0
    for val in (BG_STRAP_ME_LO + 1.0, 0.5 * (BG_STRAP_ME_LO + GREEN_MIN_EIG_BG), GREEN_MIN_EIG_BG):
        me_v = np.full(9, val, dtype=np.float64)
        rc, bga, tgt, lsm2 = _run(me_v, obs)
        assert rc == 1
        assert bool(bga[3]) and bool(bga[5])
        assert np.allclose(lsm2, lsm2.T, atol=1e-12)
        eigs = np.linalg.eigvalsh(lsm2)
        assert float(np.min(eigs)) >= -1e-10
        assert tgt[3] >= prev_t - 1e-9
        prev_t = float(tgt[3])

    # 3. Parent-child shin coupling: if thigh E2 <= BG_STRAP_ME_LO, shin L_SH (k=5) MUST stay off even if E4=50
    me_pc = np.full(9, 50.0, dtype=np.float64)
    me_pc[2] = BG_STRAP_ME_LO - 0.5
    rc_pc, bga_pc, _, _ = _run(me_pc, obs)
    assert rc_pc == 1
    assert not bool(bga_pc[3])
    assert not bool(bga_pc[5])
    assert bool(bga_pc[4]) and bool(bga_pc[6])

    # 4. OBS_BRIDGED withheld while w_strap < 1.0, allowed once node_me >= 12.0
    obs_br = obs.copy()
    obs_br[3] = OBS_BRIDGED
    me_mid = np.full(9, 0.5 * (BG_STRAP_ME_LO + GREEN_MIN_EIG_BG), dtype=np.float64)
    _, bga_mid, _, _ = _run(me_mid, obs_br)
    assert not bool(bga_mid[3])
    me_hi = np.full(9, GREEN_MIN_EIG_BG, dtype=np.float64)
    _, bga_hi, _, _ = _run(me_hi, obs_br)
    assert bool(bga_hi[3])
