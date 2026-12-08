"""Fix #3 Relative-to-Parent z_fb Slip Check unit tests (Python 1-to-1 with Kotlin).

Invariant:
  1. `_marginal_rel_var_9x9` matches `(e_k - e_p)^T (sym(L) + 1e-4 I)^-1 (e_k - e_p)`
     to < 1e-6 across both 9T and 6T, remaining bounded even under weak room-anchor precision.
  2. Common-mode HMD->CHEST yaw swing (-12 deg rigidly across all body trackers) produces
     `slipCount == 0` and all `segSlipFound[k] == False` in both 6T and 9T.
  3. Single-tracker +18 deg slip on CHEST(2), HIP(0), R_TH(4), L_SH(5) -- both with 0 deg
     and with simultaneous -12 deg common-mode swing -- sets `segSlipFound[k] == True`
     strictly on the slipped tracker (0 collateral triggers on parent/children) in both 9T and 6T.
  4. Wrap-around (+/-180 deg) blame attribution and `step_persist_rel` transient veto behave
     identically to Kotlin `BackgroundReferenceSmoother.kt`.

Tier: Tier 1 (pure data/logic, parallel-safe, zero shared mutable state).
Headroom budget: 1 thread/worker (`OMP/OPENBLAS/MKL/NUMBA/TORCH_NUM_THREADS=1`), < 64 MB RAM.
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pytest

from shark_py.shark import bg_reference_estimator as m


def _run_smoother_grid_case(
    *,
    mode_6t: bool,
    common_deg: float,
    slip_slot: int | None = None,
    slip_deg: float = 0.0,
    transient_revert_knots: int = 0,
    base_deg: float = 0.0,
    w_hmd: float = 120.0,
    w_edge: float = 180.0,
) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
    """Run `_chain_fb_njit(save_diag=True)` + `_detect_slips_bumps_njit` on a 60 s grid."""
    m_len = 120
    step_knot = 60
    grid_tg = np.array([(0.5 + lm) * m.GRID_STEP_S for lm in range(m_len)], dtype=np.float64)
    grid_locw = np.zeros(m_len * m.GRID_LOCW_STRIDE, dtype=np.float64)
    grid_lf = np.zeros(m_len * m.GRID_LF_STRIDE, dtype=np.float64)
    grid_v64 = np.zeros(m_len * m.GRID_VEC64_STRIDE, dtype=np.float64)
    grid_d32 = np.zeros(m_len * m.GRID_DIAG32_STRIDE, dtype=np.float32)
    grid_b = np.zeros(m_len * m.GRID_BYTE_STRIDE, dtype=np.uint8)

    active_slots = (0, 2, 3, 4, 5, 6) if mode_6t else (0, 1, 2, 3, 4, 5, 6, 7, 8)
    active_edges = (2, 3, 4, 5, 8) if mode_6t else (0, 1, 2, 3, 4, 5, 6, 7, 8)
    q_step = m.Q_ACT_VAR * m.GRID_STEP_S

    for lm in range(m_len):
        wo = lm * m.GRID_LOCW_STRIDE
        grid_locw[wo] = w_hmd
        for e in active_edges:
            grid_locw[wo + 1 + e] = w_edge
        bo = lm * m.GRID_BYTE_STRIDE
        grid_b[bo + m.GB_WIN_ACT] = 1
        vo = lm * m.GRID_VEC64_STRIDE
        for k in active_slots:
            grid_b[bo + m.GB_OBSLOC + k] = 1
        for k in range(9):
            grid_v64[vo + m.GV_QDIAG + k] = q_step
            deg = base_deg
            in_step = lm >= step_knot and (transient_revert_knots <= 0 or lm < step_knot + transient_revert_knots)
            if in_step:
                deg += common_deg
                if slip_slot is not None and k == slip_slot:
                    deg += slip_deg
            grid_v64[vo + m.GV_THLOC + k] = m.wrap_rad(deg * m.DEG_TO_RAD)

    seg_val = np.array([True], dtype=np.bool_)
    seg_go = np.array([0], dtype=np.int32)
    seg_gl = np.array([m_len], dtype=np.int32)
    seg_t0 = np.array([0.0], dtype=np.float64)
    seg_rc = np.array([0], dtype=np.int32)
    seg_rt = np.array([0], dtype=np.int32)
    seg_at = np.array([False], dtype=np.bool_)

    c_dhw = np.zeros(72, dtype=np.float64)
    c_qrob = np.zeros(72, dtype=np.float64)
    c_mpre = np.zeros(72, dtype=np.float64)
    c_lpre = np.zeros(648, dtype=np.float64)
    c_mpst = np.zeros(72, dtype=np.float64)
    c_lpst = np.zeros(648, dtype=np.float64)
    yp_mu = np.zeros(9, dtype=np.float64)
    yp_l = np.zeros(81, dtype=np.float64)
    cand_state = np.zeros(4, dtype=np.float64)
    cand_mu = np.zeros(9, dtype=np.float64)
    cand_l = np.zeros(81, dtype=np.float64)

    m._chain_fb_njit(
        grid_tg, grid_locw, grid_lf, grid_v64, grid_d32, grid_b,
        seg_val, seg_go, seg_gl, seg_t0, seg_rc, seg_rt, seg_at,
        c_dhw, c_qrob, c_mpre, c_lpre, c_mpst, c_lpst,
        0, 1, True, True, True, False, False, 1e9, False,
        False, 0, yp_mu, yp_l, -1e9, cand_state, cand_mu, cand_l, mode_6t,
    )
    seg_slip = np.zeros(9, dtype=np.bool_)
    q_before = grid_v64.reshape(m_len, m.GRID_VEC64_STRIDE)[:, m.GV_QDIAG : m.GV_QDIAG + 9].copy()
    packed = int(m._detect_slips_bumps_njit(
        grid_tg, grid_locw, grid_v64, grid_d32, grid_b, seg_slip,
        0, m_len, not mode_6t, not mode_6t, mode_6t,
    ))
    q_after = grid_v64.reshape(m_len, m.GRID_VEC64_STRIDE)[:, m.GV_QDIAG : m.GV_QDIAG + 9].copy()
    return packed >> 16, packed & 0xFFFF, seg_slip, q_before, q_after


def test_marginal_rel_var_identity_and_weak_anchor_invariance() -> None:
    rng = np.random.default_rng(20261208)
    for mode_6t in (False, True):
        # 1. Dense random SPD + mild asymmetry
        r = rng.standard_normal((9, 9))
        l_mat = r.T @ r + np.eye(9) * 2.5
        l_asym = l_mat + 1e-6 * (rng.standard_normal((9, 9)) - 0.5)
        out = np.zeros(9, dtype=np.float64)
        m._marginal_rel_var_9x9(np.ascontiguousarray(l_asym).ravel(), 0, mode_6t, out)
        a_sym = 0.5 * (l_asym + l_asym.T) + 1e-4 * np.eye(9)
        p_inv = np.linalg.inv(a_sym)
        for k in range(9):
            p = int(m._slip_ref_node(k, mode_6t))
            e = np.zeros(9, dtype=np.float64)
            e[k] = 1.0
            e[p] = -1.0
            ref = float(e @ p_inv @ e)
            assert abs(out[k] - ref) < 1e-10, f"mode6t={mode_6t} k={k} got={out[k]} ref={ref}"
            assert out[k] >= 0.0

        # 2. Weak room anchor on CHEST(2) + strong internal body edges:
        #    absolute marginal variance is huge (~1/w_hmd), while relative variance stays ~1/w_edge
        l_chain = np.zeros((9, 9), dtype=np.float64)
        l_chain[2, 2] += 1.0  # very weak room anchor (var ~ 1.0 rad^2)
        edges = (2, 3, 4, 5, 8) if mode_6t else (0, 1, 2, 3, 4, 5, 6, 7, 8)
        for e_idx in edges:
            u, v = int(m.EDGE_PARENT[e_idx]), int(m.EDGE_CHILD[e_idx])
            l_chain[u, u] += 200.0
            l_chain[v, v] += 200.0
            l_chain[u, v] -= 200.0
            l_chain[v, u] -= 200.0
        out_rel = np.zeros(9, dtype=np.float64)
        out_abs = np.zeros(9, dtype=np.float64)
        l_flat = np.ascontiguousarray(l_chain).ravel()
        m._marginal_rel_var_9x9(l_flat, 0, mode_6t, out_rel)
        m._marginal_var_9x9(l_flat, 0, out_abs)
        p_chain = np.linalg.inv(l_chain + 1e-4 * np.eye(9))
        active = (0, 2, 3, 4, 5, 6) if mode_6t else (0, 1, 2, 3, 4, 5, 6, 7, 8)
        for k in active:
            p = int(m._slip_ref_node(k, mode_6t))
            e = np.zeros(9, dtype=np.float64)
            e[k] = 1.0
            e[p] = -1.0
            ref = float(e @ p_chain @ e)
            assert abs(out_rel[k] - ref) < 1e-10
            assert out_abs[k] > 0.5, f"expected large abs var under weak anchor, got {out_abs[k]}"
            assert out_rel[k] < 0.02, f"expected tight rel var, got {out_rel[k]}"


@pytest.mark.parametrize("mode_6t", [False, True])
def test_common_mode_hmd_chest_swing_produces_zero_slips(mode_6t: bool) -> None:
    n_slips, _, seg_slip, q_before, q_after = _run_smoother_grid_case(
        mode_6t=mode_6t,
        common_deg=-12.0,
        slip_slot=None,
        slip_deg=0.0,
    )
    assert n_slips == 0, f"mode6t={mode_6t}: rigid -12 deg common-mode swing must produce 0 slips, got {n_slips}"
    assert not bool(np.any(seg_slip)), f"mode6t={mode_6t}: seg_slip must be all False, got {seg_slip}"
    assert np.array_equal(q_before, q_after), "Q_diag must not be inflated on common-mode swing"


@pytest.mark.parametrize("mode_6t", [False, True])
@pytest.mark.parametrize("common_deg", [0.0, -12.0])
@pytest.mark.parametrize("slip_slot", [2, 0, 4, 5])
def test_single_tracker_slip_triggers_strictly_slipped_tracker(
    mode_6t: bool, common_deg: float, slip_slot: int
) -> None:
    n_slips, _, seg_slip, q_before, q_after = _run_smoother_grid_case(
        mode_6t=mode_6t,
        common_deg=common_deg,
        slip_slot=slip_slot,
        slip_deg=18.0,
    )
    assert n_slips >= 1, f"mode6t={mode_6t} common={common_deg} slot={slip_slot}: expected slip detection"
    expected = np.zeros(9, dtype=np.bool_)
    expected[slip_slot] = True
    assert np.array_equal(seg_slip, expected), (
        f"mode6t={mode_6t} common={common_deg} slot={slip_slot}: "
        f"expected strictly slot {slip_slot} slipped, got {np.flatnonzero(seg_slip).tolist()}"
    )
    dq = q_after - q_before
    assert float(np.sum(dq[:, slip_slot])) > 0.05, "slipped slot must receive Q_diag inflation"
    for k in range(9):
        if k != slip_slot:
            assert float(np.max(np.abs(dq[:, k]))) == 0.0, f"non-slipped slot {k} must have 0 Q_diag inflation"


def test_wrap_around_and_transient_step_persist_veto() -> None:
    # Wrap-around crossing +/-180 deg: base=+172 deg, common=0, slip=+18 deg on R_TH(4) -> -170 deg
    n_slips, _, seg_slip, _, _ = _run_smoother_grid_case(
        mode_6t=False,
        common_deg=0.0,
        slip_slot=4,
        slip_deg=18.0,
        base_deg=172.0,
    )
    assert n_slips >= 1
    assert np.flatnonzero(seg_slip).tolist() == [4]

    # Transient 2.5 s spike (5 knots) on R_TH(4) that reverts immediately:
    # step_persist_rel compares [-14, -3] s vs [+3, +14] s and vetoes (< 3.5 deg)
    n_slips_tr, _, seg_slip_tr, _, _ = _run_smoother_grid_case(
        mode_6t=False,
        common_deg=0.0,
        slip_slot=4,
        slip_deg=18.0,
        transient_revert_knots=4,
    )
    assert n_slips_tr == 0 and not bool(np.any(seg_slip_tr))


def test_ascii_hygiene() -> None:
    raw = Path(__file__).read_bytes()
    assert all(b <= 127 for b in raw), "Test file must remain pure ASCII"
