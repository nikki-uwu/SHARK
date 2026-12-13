"""Tier-1 Anti-Flip & Accelerometer Polarity Calibration Regression Suite (`alpha/v1`).

Invariants verified:
  1. O_24 LUT bijection: exact 24/24 round-trip and 3D matrix-vector equivalence between
     `ik_math.OCTAHEDRAL_O24_MATS` and `IkDefaults` / `apply_o24_vec3`, plus out-of-range clamp.
  2. Real `user1` hardware (`060210-03` and `134508`, when present): `HIP = Rz180` is detected
     and auto-compensated (`fault_mask == 1`, `quarantined_mask == 0`, `evaluated_mask` includes
     HIP), all 5/5 6T straps (`HIP->CHEST`, `HIP->L_TH`, `HIP->R_TH`, `L_TH->L_SH`, `R_TH->R_SH`)
     are exported & kept, and all 3 `IkHeadingManager` calibration paths (`setup`, `mount`,
     `proportions`) seed live `TrackerAccelPolarityMonitor` (`op=2`, `trusted=True`,
     `STAGE_CONFIRMED`) while preserving `Rz180` (`op=2`) and non-`R_z` `Rx180` (`op=4`) across
     `on_mounting_reset()`.
  3. Synthetic all-direction proper `O_24` flips (`Rz90`, `Rz180`, `Rz270`, `Rx180`, `Ry180`,
     `Rx90`): exact inverse `O_24` recovery (`M_det @ M_inj == I`), zero neighbor contagion,
     straps exported, and live monitor seeding + reset preservation + compensated stream stepping.
  4. Synthetic improper reflections (`-I`, `diag(1, 1, -1)`, `det = -1`): strictly quarantined
     (`quarantined_mask == 1`, `o24_idx == 0`, label `"IMPROPER_REFLECTION"`), affected straps
     excluded from warm-start, healthy straps kept, and live handoff marks `trusted=False` /
     `STAGE_UNRESOLVABLE`.
  5. 6T (`n_t=2`) and 9T (`n_t=3`) StandLock `_live_standlock_psi_body0` yaw-wrap across `+-pi`:
     `stand_i0`-anchored bidirectional unwrap and circular delta combining prevent 180-deg flips.
  6. Zenith HMD pitch (`+90 deg` and `-90 deg`) in `_compute_robust_body_heading_chest` and
     `_hmd_yaw_batch`: `-r[5] > 0.0` sign branch yields finite exact yaw with zero 180-deg flip.
  7. Pre-quarantined (`trusted=False`) and pre-confirmed (`op=O24_RZ_180`) live tracker
     re-calibration captures raw un-polarized accel without zeroing or double-flipping.
  8. Role-swap polarity slot remapping in `IkHeadingManager`: `apply_swaps=True` seeds canonical
     post-swap slot while `apply_swaps=False` seeds raw pre-swap slot; unevaluated slots preserve
     existing confirmed live polarity.
  9. Repeat calibration survival (`134508` full -> 35 s / 48 s across Auto-Mount, Proportions,
     First-Time Setup): inconclusive short recaptures keep confirmed `HIP = Rz180` live and apply
     it exactly 1x in batch Stages 1B/1C/3/4 without corrupting straps.
  10. Affirmative identity recovery & prior quarantine survival: energetic clean identity captures
      retire prior `Rz180` and prior confirmed reflection quarantine; weak inconclusive captures
      preserve prior reflection quarantine both in batch and live.
  11. Confirmed reflection quarantine survives manual role reassignment (`HIP <-> CHEST`) alongside
      confirmed non-`R_z` `op=12`, while transient untrusted Stage-1 candidates reset cleanly.
  12. Same-object `reset_accel_polarity()` increments `accel_polarity_hw_gen`, invalidates bound
      monitor state with changed-mask bit set, and blocks stale pre-reset calibration handoff.
  13. Master `sharkEnabled == False` bypass clears live and momentarily `TIMED_OUT` tracker
      polarity, blocks seeding across all 3 calibrators, and keeps vanilla raw acceleration.

Execution Tier & Headroom Contract:
  - Tier: Tier 1 (parallel-safe, zero shared mutable global state, pure ASCII, zero scratch/temp
    path dependencies; optional `SHARK_TEST_134508_BIN` env override only for pre-promotion runs).
  - Core/RAM budget: 1 core / < 1 GB per test (`OMP/OPENBLAS/MKL/NUMBA/TORCH/VECLIB_MAXIMUM_THREADS=1`).
"""
from __future__ import annotations

import dataclasses
import math
import os
import time
from pathlib import Path
from typing import Dict, Optional

for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_env_key, "1")

import numpy as np
import pytest

from shark_py.io.calib_eval import (
    _set_imu_tracker,
    _set_tracker_pose,
    create_calib_rig,
    raw_default_offsets,
)
from shark_py.shark import ik_math
from shark_py.shark.calib_first_time_setup import FirstTimeSetupCalibrator
from shark_py.shark.calib_mounting import ContinuousMountingCalibrator
from shark_py.shark.calib_proportions import PhysicsProportionsCalibrator
from shark_py.shark.calib_unified import solve_unified_calibration
from shark_py.shark.calib_unified_s012 import (
    _compute_robust_body_heading_chest,
    _hmd_yaw_batch,
    _live_standlock_psi_body0,
)
from shark_py.shark.calib_unified_types import (
    CaptureInput,
    SLOT_CHEST,
    SLOT_HIP,
    SLOT_L_SH,
    SLOT_L_TH,
    SLOT_R_SH,
    SLOT_R_TH,
    SLOT_WAIST,
    SolveConfig,
)
from shark_py.shark.ik_capture_buffer import IkCaptureBuffer, IkSkeletonCaptureHelper
from shark_py.shark.ik_heading_manager import IkDefaults, IkHeadingManager
from shark_py.shark.otpe import OnlineTrackerPositionEstimator
from shark_py.shark.tracker_accel_polarity import (
    AP_SI_RESOLVED_OP,
    AP_SI_STAGE,
    AP_SI_TRUSTED,
    O24_RZ_180,
    STAGE_CONFIRMED,
    STAGE_MONITORING,
    STAGE_UNRESOLVABLE,
    TrackerAccelPolarityMonitor,
    apply_o24_vec3,
)
from shark_py.slimevr.tracker import TrackerPosition, TrackerStatus
from shark_py.tests import _wave3_fixtures as fx

REPO_ROOT = Path(__file__).resolve().parents[2]
USER1_060210_03 = REPO_ROOT / "sessions_users" / "user1" / "user1_2026-12-02_060210-03.slimebin"
USER1_134508_DEFAULT = REPO_ROOT / "sessions_users" / "user1" / "user1_2026-12-12_134508.slimebin"
SIX_T_SLOTS = (SLOT_HIP, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)
SIX_T_STRAPS = ("HIP->CHEST", "HIP->L_TH", "HIP->R_TH", "L_TH->L_SH", "R_TH->R_SH")
SIX_T_KEEP_EDGES = (2, 3, 4, 5, 8)
SLOTS_6T_UNUSED = (1, 7, 8)


def _resolve_134508_path() -> Optional[Path]:
    env_override = os.environ.get("SHARK_TEST_134508_BIN", "").strip()
    if env_override:
        p_env = Path(env_override)
        if p_env.is_file():
            return p_env
    if USER1_134508_DEFAULT.is_file():
        return USER1_134508_DEFAULT
    return None


def _default_cfg(fixed_bone_lengths: bool = False) -> SolveConfig:
    return SolveConfig(
        fixed_bone_lengths=fixed_bone_lengths,
        initial_bone_lengths_m=fx.UCST_DEFAULT_INIT_BONES_13,
    )


def _feed_rig_frame(
    rig,
    cap: fx.Wave3CaptureData,
    i: int,
    now_ns: int,
    phys_for_raw: Optional[Dict[int, int]] = None,
    active_slots: tuple[int, ...] = SIX_T_SLOTS,
) -> None:
    p = cap.hmd_pos[i]
    q = cap.hmd_rot_wxyz[i]
    _set_tracker_pose(
        rig.head,
        float(p[0]),
        float(p[1]),
        float(p[2]),
        float(q[0]),
        float(q[1]),
        float(q[2]),
        float(q[3]),
        True,
        0.0,
        now_ns,
    )
    active_set = set(active_slots)
    for s in range(9):
        if s not in active_set and rig.imus[s] is not None:
            rig.imus[s].set_status(TrackerStatus.DISCONNECTED)
    cm = int(cap.conn_mask[i])
    for raw_s in active_slots:
        phys_s = raw_s if phys_for_raw is None else int(phys_for_raw.get(raw_s, raw_s))
        tr = rig.imus[raw_s]
        if tr is None:
            continue
        live = bool((cm >> phys_s) & 1)
        qi = cap.q_raw_wxyz[i, phys_s]
        ai = cap.a_raw[i, phys_s]
        _set_imu_tracker(
            tr,
            float(qi[0]),
            float(qi[1]),
            float(qi[2]),
            float(qi[3]),
            float(ai[0]),
            float(ai[1]),
            float(ai[2]),
            live,
            0.0,
            now_ns,
        )


def _apply_sensor_frame_mat3(cap: fx.Wave3CaptureData, slot: int, mat3: np.ndarray) -> fx.Wave3CaptureData:
    """Apply an arbitrary 3x3 sensor-frame transform M to slot accel: R (M (R^T a))."""
    a_new = cap.a_raw.copy()
    r_raw = fx.quats_wxyz_to_mats(cap.q_raw_wxyz[:, slot, :])
    a_pcb = np.einsum("nji,nj->ni", r_raw, a_new[:, slot, :])
    a_pcb_corrupt = np.einsum("ij,nj->ni", mat3, a_pcb)
    a_new[:, slot, :] = np.einsum("nij,nj->ni", r_raw, a_pcb_corrupt)
    return dataclasses.replace(cap, a_raw=a_new)


def _rot_y_mat3(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_x_mat3(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. O_24 LUT Bijection + Exact 3D Matrix Equivalence
# ---------------------------------------------------------------------------


def test_o24_ik_math_ik_defaults_bijection_and_matrix_equivalence() -> None:
    """24/24 IkMath <-> IkDefaults bijection, SO(3) integrity, and exact 3D vector action."""
    assert len(ik_math.IKMATH_O24_TO_IKDEFAULTS_O24) == 24
    assert len(ik_math.IKDEFAULTS_O24_TO_IKMATH_O24) == 24
    assert set(ik_math.IKMATH_O24_TO_IKDEFAULTS_O24) == set(range(24))
    assert set(ik_math.IKDEFAULTS_O24_TO_IKMATH_O24) == set(range(24))

    # Out-of-range clamp safety
    for bad in (-5, -1, 24, 99):
        assert ik_math.ik_math_o24_to_ik_defaults_o24(bad) == 0
        assert ik_math.ik_defaults_o24_to_ik_math_o24(bad) == 0

    # Key landmark indices
    assert ik_math.ik_math_o24_to_ik_defaults_o24(ik_math.O24_IDX_IDENTITY) == 0
    assert ik_math.ik_math_o24_to_ik_defaults_o24(ik_math.O24_IDX_RZ180) == O24_RZ_180 == 2
    assert ik_math.ik_math_o24_to_ik_defaults_o24(1) == 4  # Rx180
    assert ik_math.ik_math_o24_to_ik_defaults_o24(2) == 5  # Ry180

    probe_vecs = (
        np.array([1.3, -2.7, 4.1], dtype=np.float64),
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )
    for m_idx in range(24):
        d_idx = ik_math.ik_math_o24_to_ik_defaults_o24(m_idx)
        assert IkDefaults.ik_math_o24_to_ik_defaults_o24(m_idx) == d_idx
        assert ik_math.ik_defaults_o24_to_ik_math_o24(d_idx) == m_idx
        assert IkDefaults.ik_defaults_o24_to_ik_math_o24(d_idx) == m_idx

        mat = ik_math.OCTAHEDRAL_O24_MATS[m_idx].reshape(3, 3)
        assert abs(float(np.linalg.det(mat)) - 1.0) < 1e-12
        assert np.allclose(mat.T @ mat, np.eye(3), atol=1e-12)
        for v in probe_vecs:
            mv = mat @ v
            dv = np.array(apply_o24_vec3(d_idx, float(v[0]), float(v[1]), float(v[2])), dtype=np.float64)
            assert np.allclose(mv, dv, atol=1e-12), f"Mismatch at ik_math={m_idx} -> ik_def={d_idx}: {mv} vs {dv}"


# ---------------------------------------------------------------------------
# 2. Real user1 (060210-03 & 134508): Rz180 Detection, 5/5 Straps & Live Seed
# ---------------------------------------------------------------------------


def test_real_user1_060210_03_and_134508_anti_flip_and_straps() -> None:
    """Real user1 060210-03 and 134508: HIP=Rz180 compensated (q=0, f=1) and all 5/5 straps exported & kept."""
    targets: list[tuple[str, Path, float, float]] = []
    if USER1_060210_03.is_file():
        targets.append(("060210-03", USER1_060210_03, 0.0, 180.0))
    p134 = _resolve_134508_path()
    if p134 is not None:
        targets.append(("134508", p134, 0.0, 1000.0))
    if not targets:
        pytest.skip("Neither user1 060210-03 nor 134508 capture is available")

    cfg = _default_cfg(fixed_bone_lengths=False)
    for label, path, t0, t1 in targets:
        cap = fx.load_real_capture_slice(path, t0, t1, k_slots=9, use_cache=False)
        res = solve_unified_calibration(cap.to_capture_input(CaptureInput), cfg)
        assert res.solved, f"{label}: solve failed ({res.message})"
        assert int(res.accel_polarity_o24_idx[SLOT_HIP]) == ik_math.O24_IDX_RZ180, f"{label}: expected HIP=Rz180"
        assert int(res.accel_polarity_o24_idx[SLOT_CHEST]) == ik_math.O24_IDX_IDENTITY, f"{label}: CHEST contagion"
        assert int(res.accel_polarity_quarantined_mask) == 0, f"{label}: Rz180 must be compensated, not quarantined"
        assert int(res.accel_polarity_fault_mask) == (1 << SLOT_HIP), f"{label}: unexpected fault_mask"
        assert (int(res.accel_polarity_evaluated_mask) & (1 << SLOT_HIP)) != 0, f"{label}: HIP not marked evaluated"

        ws = res.strap_warm_start
        assert ws is not None, f"{label}: strap_warm_start missing"
        for edge_name in SIX_T_STRAPS:
            assert edge_name in ws, f"{label}: missing auto-compensated strap {edge_name}"
            assert np.all(np.isfinite(ws[edge_name])), f"{label}: non-finite strap {edge_name}"

        keep_mask = ContinuousMountingCalibrator.buildAllowKeepMask(
            res.raw_slot_for_canonical,
            rolesSwappedToCanonical=False,
            accelPolarityQuarantinedMask=int(res.accel_polarity_quarantined_mask),
        )
        for e_idx in SIX_T_KEEP_EDGES:
            assert bool(keep_mask[e_idx]) is True, f"{label}: allowKeepMask dropped healthy/compensated edge {e_idx}"


def test_ik_heading_manager_three_calib_modes_seed_polarity_and_preserve_rx180(tmp_path: Path) -> None:
    """All 3 IkHeadingManager apply handlers seed HIP=Rz180 (op=2, trusted=True) and preserve Rx180 (op=4) on reset."""
    src_path = _resolve_134508_path()
    t0_s, t1_s = 0.0, 1000.0
    if src_path is None:
        if USER1_060210_03.is_file():
            src_path = USER1_060210_03
            t0_s, t1_s = 0.0, 120.0
        else:
            pytest.skip("Neither user1 134508 nor 060210-03 capture is available")

    cap = fx.load_real_capture_slice(src_path, t0_s, t1_s, k_slots=9, use_cache=False)
    t0 = float(cap.t_sec[0])
    for mode in ("setup", "mount", "proportions"):
        rig = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
        for unused_s in SLOTS_6T_UNUSED:
            if rig.imus[unused_s] is not None:
                rig.imus[unused_s].set_status(TrackerStatus.DISCONNECTED)
        mgr = IkHeadingManager(rig.skel, configPath=tmp_path / f"{mode}.yml", startBackgroundWorker=False)
        try:
            if mode == "setup":
                mgr.handle_first_time_setup_action("start")
            elif mode == "mount":
                mgr.handle_mounting_action("start")
            else:
                mgr.handle_proportions_action("start")

            # Use perf_counter_ns-anchored timestamps so ContinuousMountingCalibrator settling advances cleanly.
            base_ns = time.perf_counter_ns() + 2_000_000_000
            for i in range(0, cap.n_frames, 2):
                ns = int(base_ns + (float(cap.t_sec[i]) - t0) * 1e9)
                _feed_rig_frame(rig, cap, i, ns)
                if mode == "setup":
                    mgr.first_time_setup.captureTickFromSkeleton(rig.skel, nowNs=ns)
                elif mode == "mount":
                    mgr.mounting.tickFromSkeleton(rig.skel, nowNs=ns)
                else:
                    mgr.proportions.captureTickFromSkeleton(rig.skel, nowNs=ns)

            if mode == "setup":
                s_stop = mgr.handle_first_time_setup_action("stop")
                assert s_stop.firstTimeSetup.summary is not None and s_stop.firstTimeSetup.summary.ok is True
                mgr.handle_first_time_setup_action("apply")
            elif mode == "mount":
                mgr.handle_mounting_action("stop")
            else:
                mgr.handle_proportions_action("stop")
                assert mgr.proportions.lastProposal is not None and mgr.proportions.lastProposal.ok is True
                mgr.handle_proportions_action("apply")

            hip = rig.imus[SLOT_HIP]
            assert hip is not None
            assert int(hip.accel_polarity_op) == O24_RZ_180, f"{mode}: HIP tracker op={hip.accel_polarity_op}"
            assert bool(hip.accel_polarity_trusted) is True, f"{mode}: HIP tracker must be trusted"
            assert int(mgr.accel_polarity.state.si[SLOT_HIP, AP_SI_RESOLVED_OP]) == O24_RZ_180
            assert int(mgr.accel_polarity.state.si[SLOT_HIP, AP_SI_STAGE]) == STAGE_CONFIRMED
            assert int(mgr.accel_polarity.state.si[SLOT_HIP, AP_SI_TRUSTED]) == 1

            # Rz180 must survive on_mounting_reset()
            mgr.on_mounting_reset(yaw_reset_included=True, clear_mounting_result=False, shark_calibrated=True)
            assert int(hip.accel_polarity_op) == O24_RZ_180
            assert bool(hip.accel_polarity_trusted) is True
            assert int(mgr.accel_polarity.state.si[SLOT_HIP, AP_SI_RESOLVED_OP]) == O24_RZ_180
            assert int(mgr.accel_polarity.state.si[SLOT_HIP, AP_SI_STAGE]) == STAGE_CONFIRMED

            # Non-R_z Rx180 (IkDefaults op=4) must also survive on_mounting_reset()
            rx180_ikdef = ik_math.ik_math_o24_to_ik_defaults_o24(1)
            assert rx180_ikdef == 4
            mgr.accel_polarity.seed_calibrated_polarity(SLOT_HIP, hip, rx180_ikdef, quarantined=False)
            mgr.on_mounting_reset(yaw_reset_included=True, clear_mounting_result=False, shark_calibrated=True)
            assert int(hip.accel_polarity_op) == 4
            assert bool(hip.accel_polarity_trusted) is True
            assert int(mgr.accel_polarity.state.si[SLOT_HIP, AP_SI_RESOLVED_OP]) == 4
            assert int(mgr.accel_polarity.state.si[SLOT_HIP, AP_SI_STAGE]) == STAGE_CONFIRMED
        finally:
            mgr.shutdown()


# ---------------------------------------------------------------------------
# 3. Synthetic All-Direction O_24 Flips (R_z & Non-R_z) + Live Monitor Safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,inj_ikmath_idx",
    [
        ("Rz90", 9),
        ("Rz180", 3),
        ("Rz270", 10),
        ("Rx180", 1),
        ("Ry180", 2),
        ("Rx90", 6),
    ],
)
def test_synthetic_all_direction_o24_flips_compensated_and_live_seeded(name: str, inj_ikmath_idx: int) -> None:
    """Proper O_24 flips (Rz90/180/270 and Rx180/Ry180/Rx90) recover exact inverse op, export straps, and seed live."""
    syn = fx.generate_ucst_synthetic_capture(
        seed=510 + inj_ikmath_idx,
        dur_sec=24.0,
        fs_hz=50.0,
        mount_mode="haar",
        include_controllers=False,
        polarity_inject={SLOT_HIP: inj_ikmath_idx},
    )
    res = solve_unified_calibration(syn.capture.to_capture_input(CaptureInput), _default_cfg())
    assert res.solved, f"{name}: solve failed"
    det_idx = int(res.accel_polarity_o24_idx[SLOT_HIP])
    m_inj = ik_math.OCTAHEDRAL_O24_MATS[inj_ikmath_idx].reshape(3, 3)
    m_det = ik_math.OCTAHEDRAL_O24_MATS[det_idx].reshape(3, 3)
    assert np.allclose(m_det @ m_inj, np.eye(3), atol=1e-12), f"{name}: M_det({det_idx}) @ M_inj({inj_ikmath_idx}) != I"
    assert int(res.accel_polarity_o24_idx[SLOT_WAIST]) == ik_math.O24_IDX_IDENTITY
    assert int(res.accel_polarity_o24_idx[SLOT_CHEST]) == ik_math.O24_IDX_IDENTITY
    assert int(res.accel_polarity_quarantined_mask) == 0, f"{name}: proper O_24 must not be quarantined"
    assert int(res.accel_polarity_fault_mask) == (1 << SLOT_HIP)
    assert res.strap_warm_start is not None
    for edge_k in ("HIP->WAIST", "HIP->L_TH", "HIP->R_TH"):
        assert edge_k in res.strap_warm_start, f"{name}: compensated HIP edge {edge_k} missing"

    # Seed into live TrackerAccelPolarityMonitor and verify preservation across resets & live stepping.
    ikdef_op = ik_math.ik_math_o24_to_ik_defaults_o24(det_idx)
    assert ikdef_op != 0
    rig = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
    mon = TrackerAccelPolarityMonitor()
    hip = rig.imus[SLOT_HIP]
    assert hip is not None
    mon.seed_calibrated_polarity(SLOT_HIP, hip, ikdef_op, quarantined=False)
    assert int(hip.accel_polarity_op) == ikdef_op
    assert bool(hip.accel_polarity_trusted) is True
    assert int(mon.state.si[SLOT_HIP, AP_SI_RESOLVED_OP]) == ikdef_op
    assert int(mon.state.si[SLOT_HIP, AP_SI_STAGE]) == STAGE_CONFIRMED

    mon.on_mounting_reset()
    mon.on_full_reset()
    assert int(mon.state.si[SLOT_HIP, AP_SI_RESOLVED_OP]) == ikdef_op
    assert int(mon.state.si[SLOT_HIP, AP_SI_STAGE]) == STAGE_CONFIRMED

    # Step 2 seconds of live ticks with the compensated non-R_z / R_z op active: must remain CONFIRMED.
    cap = syn.capture
    t0 = float(cap.t_sec[0])
    n_step = min(cap.n_frames, 120)
    for i in range(n_step):
        ns = int(1_000_000_000 + (float(cap.t_sec[i]) - t0) * 1e9)
        _feed_rig_frame(rig, cap, i, ns, active_slots=tuple(range(9)))
        mon.update_from_skeleton(rig.skel, ns)
    assert int(mon.state.si[SLOT_HIP, AP_SI_RESOLVED_OP]) == ikdef_op
    assert int(mon.state.si[SLOT_HIP, AP_SI_STAGE]) == STAGE_CONFIRMED
    assert bool(hip.accel_polarity_trusted) is True


# ---------------------------------------------------------------------------
# 4. Synthetic Improper Reflections (det = -1): Strictly Quarantined
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,mat3",
    [
        ("neg_identity", np.diag([-1.0, -1.0, -1.0])),
        ("diag_1_1_neg1", np.diag([1.0, 1.0, -1.0])),
    ],
)
def test_synthetic_improper_reflections_det_neg1_strictly_quarantined(
    name: str,
    mat3: np.ndarray,
    tmp_path: Path,
) -> None:
    """Improper reflections (det = -1) MUST be quarantined, exclude HIP straps, and seed trusted=False."""
    assert abs(float(np.linalg.det(mat3)) + 1.0) < 1e-12
    syn = fx.generate_ucst_synthetic_capture(
        seed=620,
        dur_sec=24.0,
        fs_hz=50.0,
        mount_mode="haar",
        include_controllers=False,
    )
    # Add smooth windowed rigid-body 3D lateral side-step (X axis) during t in [6, 20] s
    # (leaving calm upright StandLock untouched) rotated into each tracker's gauge_yaw =
    # -true_phi_world_rad[k], so HIP acceleration spans full rank-3 3D space (on strictly
    # rank-2 planar motion, det=-1 is algebraically identical to a proper rotation flipping
    # the unexcited normal axis).
    t_s = syn.capture.t_sec
    env = np.clip(np.sin(math.pi * np.clip((t_s - 6.0) / 14.0, 0.0, 1.0)), 0.0, 1.0) ** 2
    dx_lat = 0.20 * env * np.sin(2.0 * math.pi * 0.55 * t_s)
    ax_lat = np.gradient(np.gradient(dx_lat, t_s), t_s)
    hmd_pos_3d = syn.capture.hmd_pos.copy()
    hmd_pos_3d[:, 0] += dx_lat
    a_raw_3d = syn.capture.a_raw.copy()
    for k_slot in range(9):
        ry = fx.rot_y_mats(np.array([-float(syn.true_phi_world_rad[k_slot])]))[0]
        a_raw_3d[:, k_slot, :] += np.outer(ax_lat, ry[:, 0])
    cap_3d = dataclasses.replace(syn.capture, hmd_pos=hmd_pos_3d, a_raw=a_raw_3d)
    cap_imp = _apply_sensor_frame_mat3(cap_3d, SLOT_HIP, mat3)
    cfg = SolveConfig(
        fixed_bone_lengths=False,
        initial_bone_lengths_m=fx.UCST_DEFAULT_INIT_BONES_13,
        enable_role_verification=False,
    )
    res = solve_unified_calibration(cap_imp.to_capture_input(CaptureInput), cfg)
    assert res.solved, f"{name}: solve failed"
    assert int(res.accel_polarity_quarantined_mask) == (1 << SLOT_HIP), f"{name}: expected HIP quarantine"
    assert (int(res.accel_polarity_fault_mask) & (1 << SLOT_HIP)) != 0
    assert int(res.accel_polarity_o24_idx[SLOT_HIP]) == ik_math.O24_IDX_IDENTITY
    hip_faults = [f for f in res.accel_polarity_faults if int(f.slot) == SLOT_HIP]
    assert len(hip_faults) == 1 and hip_faults[0].label == "IMPROPER_REFLECTION"

    ws = res.strap_warm_start
    assert ws is not None
    for forbidden in ("HIP->WAIST", "HIP->L_TH", "HIP->R_TH", "HIP->CHEST"):
        assert forbidden not in ws, f"{name}: quarantined HIP strap {forbidden} leaked into warm-start"
    for healthy in ("L_TH->L_SH", "R_TH->R_SH"):
        assert healthy in ws, f"{name}: healthy strap {healthy} missing"

    # Live handoff for quarantined slot must mark tracker untrusted / STAGE_UNRESOLVABLE.
    rig = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
    mgr = IkHeadingManager(rig.skel, configPath=tmp_path / f"imp_{name}.yml", startBackgroundWorker=False)
    try:
        mgr._seed_calibrated_accel_polarity(
            res.accel_polarity_o24_idx,
            int(res.accel_polarity_quarantined_mask),
            int(res.accel_polarity_evaluated_mask),
            res.raw_slot_for_canonical,
            roles_swapped=False,
        )
        hip = rig.imus[SLOT_HIP]
        assert hip is not None
        assert int(hip.accel_polarity_op) == 0
        assert bool(hip.accel_polarity_trusted) is False
        assert int(mgr.accel_polarity.state.si[SLOT_HIP, AP_SI_STAGE]) == STAGE_UNRESOLVABLE
        assert int(mgr.accel_polarity.state.si[SLOT_HIP, AP_SI_TRUSTED]) == 0
    finally:
        mgr.shutdown()


# ---------------------------------------------------------------------------
# 5. 6T & 9T StandLock Yaw-Wrap Across +-pi (BUG-5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_t", [2, 3])
def test_standlock_yaw_wrap_across_plus_minus_pi_no_180_flip(n_t: int) -> None:
    """_live_standlock_psi_body0 must not flip 180 deg when pre-stand torso yaws cross +-pi."""
    fs = 50.0
    dt = 1.0 / fs
    n = 600  # 12 s
    t_arr = np.arange(n, dtype=np.float64) * dt
    stand_i0 = 250  # t = 5.0 s
    true_psi0 = math.radians(12.0)

    # Turn smoothly from -195 deg at t=0 through -180/+180 wrap to 0 deg by t=3.5 s,
    # then hold calm upright stance across stand_i0 (t=5.0 s) and through t=12 s.
    yaw_traj = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if i < 175:
            u = float(i) / 175.0
            yaw_traj[i] = math.radians(-195.0) * (1.0 - u)
        else:
            yaw_traj[i] = 0.0

    hmd_pos = np.tile(np.array([0.0, 1.60, 0.0], dtype=np.float64), (n, 1))
    hmd_vel = np.zeros((n, 3), dtype=np.float64)
    hmd_ok = np.ones(n, dtype=np.bool_)
    hmd_mats = np.stack([_rot_y_mat3(true_psi0 + float(y)) for y in yaw_traj], axis=0)
    hmd_quat = fx.mats_to_quats_wxyz(hmd_mats)

    # Construct n_t torso IMUs with small opposing noise near +-pi at t=0 so an un-anchored
    # i=0 unwrap branches by +-2*pi between trackers, while stand_i0-anchored unwrap agrees.
    q_torso = np.zeros((n_t, n, 4), dtype=np.float64)
    ok_torso = np.ones((n_t, n), dtype=np.bool_)
    r0_torso = np.zeros((n_t, 9), dtype=np.float64)
    phi_torso = np.zeros(n_t, dtype=np.float64)
    offsets_deg = (-2.0, +2.0, +0.5)[:n_t]
    for ti in range(n_t):
        mats = np.empty((n, 3, 3), dtype=np.float64)
        for i in range(n):
            dy = math.radians(offsets_deg[ti]) if i < 20 else 0.0
            mats[i] = _rot_y_mat3(float(yaw_traj[i]) + dy)
        r0_torso[ti] = mats[stand_i0].ravel()
        q_torso[ti] = fx.mats_to_quats_wxyz(mats)

    psi_est = _live_standlock_psi_body0(
        t_arr=t_arr,
        dt_proc=dt,
        hmd_pos=hmd_pos,
        hmd_vel=hmd_vel,
        hmd_quat=hmd_quat,
        hmd_ok=hmd_ok,
        q_torso=q_torso,
        ok_torso=ok_torso,
        r0_torso=r0_torso,
        phi_torso=phi_torso,
        q_lth=None,
        ok_lth=None,
        r0_lth=None,
        q_rth=None,
        ok_rth=None,
        r0_rth=None,
        y_stand_hmd=1.60,
        psi_hmd0=true_psi0,
        exp_body_h=1.60,
        stand_i0=stand_i0,
    )
    err_deg = abs(float(ik_math.wrap_deg(math.degrees(psi_est - true_psi0))))
    assert err_deg < 1.0, f"n_t={n_t}: yaw-wrap error {err_deg:.2f} deg (est={math.degrees(psi_est):.2f})"


# ---------------------------------------------------------------------------
# 6. Zenith HMD Pitch in _compute_robust_body_heading_chest (BUG-9)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pitch_deg", [90.0, -90.0])
@pytest.mark.parametrize("yaw_deg", [0.0, 45.0, -120.0, 170.0])
def test_zenith_hmd_pitch_robust_body_heading_chest(pitch_deg: float, yaw_deg: float) -> None:
    """Exact zenith (+90 deg) and nadir (-90 deg) HMD pitch yield exact finite heading without 180-deg flip."""
    n = 40
    yaw_rad = math.radians(yaw_deg)
    r_hmd_single = _rot_y_mat3(yaw_rad) @ _rot_x_mat3(math.radians(pitch_deg))
    r_hmd_batch = np.repeat(r_hmd_single[None, :, :], n, axis=0)
    hmd_yaws = _hmd_yaw_batch(r_hmd_batch)
    assert np.all(np.isfinite(hmd_yaws))
    batch_err = abs(float(ik_math.wrap_deg(math.degrees(float(hmd_yaws[0]) - yaw_rad))))
    assert batch_err < 1e-6, f"pitch={pitch_deg} yaw={yaw_deg}: _hmd_yaw_batch err={batch_err:.4f} deg"

    q_ch = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (n, 1))
    r0_ch = np.eye(3, dtype=np.float64).ravel()
    hmd_quat = fx.mats_to_quats_wxyz(r_hmd_batch)
    hmd_ok = np.ones(n, dtype=np.bool_)
    psi_out = _compute_robust_body_heading_chest(
        q_ch=q_ch,
        r0_ch=r0_ch,
        hmd_quat=hmd_quat,
        hmd_ok=hmd_ok,
        phi_ch=0.0,
        psi_hmd0=0.0,
    )
    assert math.isfinite(psi_out)
    out_err = abs(float(ik_math.wrap_deg(math.degrees(psi_out - yaw_rad))))
    assert out_err < 1e-6, f"pitch={pitch_deg} yaw={yaw_deg}: robust heading err={out_err:.4f} deg"


# ---------------------------------------------------------------------------
# 7. Pre-Quarantined & Pre-Confirmed Live Re-Calibration (Raw Accel Capture)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "preset_name,preset_op,preset_trusted",
    [
        ("pre_quarantined", 0, False),
        ("pre_confirmed_rz180", O24_RZ_180, True),
    ],
)
def test_pre_quarantined_and_pre_confirmed_live_recalibration_captures_raw_accel(
    preset_name: str,
    preset_op: int,
    preset_trusted: bool,
) -> None:
    """Calibrators & IkCaptureBuffer capture raw un-polarized accel regardless of prior live polarity state."""
    syn = fx.generate_ucst_synthetic_capture(
        seed=711,
        dur_sec=22.0,
        fs_hz=50.0,
        mount_mode="haar",
        include_controllers=False,
        polarity_inject={SLOT_HIP: ik_math.O24_IDX_RZ180},
    )
    cap = syn.capture
    t0 = float(cap.t_sec[0])

    # Direct IkCaptureBuffer contract: raw accel preserved when apply_polarity=False, non-zero when !trusted
    rig_buf = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
    hip_buf = rig_buf.imus[SLOT_HIP]
    assert hip_buf is not None
    hip_buf.accel_polarity_op = preset_op
    hip_buf.accel_polarity_trusted = preset_trusted
    idx_probe = min(200, cap.n_frames - 1)
    _feed_rig_frame(rig_buf, cap, idx_probe, 1_000_000_000, active_slots=tuple(range(9)))
    raw_world = np.zeros(3, dtype=np.float64)
    hip_buf.get_reference_adjusted_accel(raw_world, apply_polarity=False)
    expected_raw = cap.a_raw[idx_probe, SLOT_HIP]
    assert np.allclose(raw_world, expected_raw, atol=1e-5), f"{preset_name}: raw accel altered"

    buf = IkCaptureBuffer()
    buf.ensure_allocated()
    helper = IkSkeletonCaptureHelper()
    ok_cap = helper.capture_tick_from_skeleton(rig_buf.skel, 1_000_000_000, buf, t_sec=0.0)
    assert ok_cap is True and buf.count == 1 and buf.a_raw is not None
    captured_a = np.asarray(buf.a_raw[0, SLOT_HIP], dtype=np.float64)
    assert np.allclose(captured_a, expected_raw, atol=1e-5), f"{preset_name}: IkCaptureBuffer altered/zeroed HIP accel"

    # End-to-end calibrator re-solve under pre-quarantined / pre-confirmed HIP tracker
    for cal_kind in ("mount", "proportions", "setup"):
        rig = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
        hip = rig.imus[SLOT_HIP]
        assert hip is not None
        hip.accel_polarity_op = preset_op
        hip.accel_polarity_trusted = preset_trusted

        if cal_kind == "mount":
            cal = ContinuousMountingCalibrator()
            cal.start(nowNs=1_000_000_000)
        elif cal_kind == "proportions":
            cal = PhysicsProportionsCalibrator()
            cal.start_capture()
        else:
            cal = FirstTimeSetupCalibrator()
            cal.start(rig.skel)

        for i in range(cap.n_frames):
            ns = int(1_000_000_000 + (float(cap.t_sec[i]) - t0) * 1e9)
            _feed_rig_frame(rig, cap, i, ns, active_slots=tuple(range(9)))
            if cal_kind == "mount":
                cal.tickFromSkeleton(rig.skel, nowNs=ns)
            elif cal_kind == "proportions":
                cal.captureTickFromSkeleton(rig.skel, nowNs=ns)
            else:
                cal.captureTickFromSkeleton(rig.skel, nowNs=ns)

        if cal_kind == "mount":
            out = cal.stopAndApply(rig.skel, applySwaps=False)
            assert out.valid, f"{preset_name}/{cal_kind}: solve failed"
            assert out.accelPolarityO24Idx is not None
            assert int(out.accelPolarityO24Idx[SLOT_HIP]) == ik_math.O24_IDX_RZ180
            assert int(out.accelPolarityQuarantinedMask) == 0
        elif cal_kind == "proportions":
            cal.stop_and_solve(rig.skel, yFloorM=0.0)
            o24 = cal.get_last_accel_polarity_o24_idx()
            assert o24 is not None and int(o24[SLOT_HIP]) == ik_math.O24_IDX_RZ180
            assert int(cal.get_last_accel_polarity_quarantined_mask()) == 0
        else:
            otpe = OnlineTrackerPositionEstimator()
            otpe.set_nominal_priors_from_skeleton(rig.skel)
            cal.stop_and_solve(rig.skel, otpe)
            cal.apply(rig.skel, otpe, applyMounting=True, applySwaps=False)
            fts_pol = cal.get_last_applied_polarity_handoff()
            assert fts_pol is not None
            assert int(fts_pol[0][SLOT_HIP]) == ik_math.O24_IDX_RZ180
            assert int(fts_pol[1]) == 0


# ---------------------------------------------------------------------------
# 8. Role-Swap Polarity Slot Remapping & Unevaluated Slot Preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("apply_swaps", [True, False])
def test_role_swap_polarity_slot_remapping_applied_vs_kept(apply_swaps: bool, tmp_path: Path) -> None:
    """Swapped HIP(Rz180)<->CHEST(I) seeds canonical slot 0 when apply_swaps=True and raw slot 2 when False."""
    syn = fx.generate_ucst_synthetic_capture(
        seed=812,
        dur_sec=24.0,
        fs_hz=50.0,
        active_slots=SIX_T_SLOTS,
        mount_mode="haar",
        include_controllers=False,
        polarity_inject={SLOT_HIP: ik_math.O24_IDX_RZ180},
    )
    cap = syn.capture
    t0 = float(cap.t_sec[0])
    # Raw slot 0 receives physical CHEST (healthy); raw slot 2 receives physical HIP (Rz180).
    swap_map = {
        SLOT_HIP: SLOT_CHEST,
        SLOT_CHEST: SLOT_HIP,
        SLOT_L_TH: SLOT_L_TH,
        SLOT_R_TH: SLOT_R_TH,
        SLOT_L_SH: SLOT_L_SH,
        SLOT_R_SH: SLOT_R_SH,
    }

    rig = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
    for unused_s in SLOTS_6T_UNUSED:
        if rig.imus[unused_s] is not None:
            rig.imus[unused_s].set_status(TrackerStatus.DISCONNECTED)
    phys_hip_tracker = rig.imus[SLOT_CHEST]
    phys_chest_tracker = rig.imus[SLOT_HIP]
    assert phys_hip_tracker is not None and phys_chest_tracker is not None

    mgr = IkHeadingManager(rig.skel, configPath=tmp_path / f"swap_{apply_swaps}.yml", startBackgroundWorker=False)
    try:
        mgr.handle_proportions_action("start")
        for i in range(cap.n_frames):
            ns = int(1_000_000_000 + (float(cap.t_sec[i]) - t0) * 1e9)
            _feed_rig_frame(rig, cap, i, ns, phys_for_raw=swap_map)
            mgr.proportions.captureTickFromSkeleton(rig.skel, nowNs=ns)
        mgr.handle_proportions_action("stop")
        assert mgr.proportions.lastProposal is not None and mgr.proportions.lastProposal.ok is True
        assert mgr.proportions.lastProposal.swapDetected is True

        mgr.handle_proportions_action("apply", apply_mounting=True, apply_swaps=apply_swaps)

        expected_flipped_slot = SLOT_HIP if apply_swaps else SLOT_CHEST
        expected_healthy_slot = SLOT_CHEST if apply_swaps else SLOT_HIP
        assert int(phys_hip_tracker.accel_polarity_op) == O24_RZ_180
        assert bool(phys_hip_tracker.accel_polarity_trusted) is True
        assert int(phys_chest_tracker.accel_polarity_op) == 0
        assert int(mgr.accel_polarity.state.si[expected_flipped_slot, AP_SI_RESOLVED_OP]) == O24_RZ_180
        assert int(mgr.accel_polarity.state.si[expected_flipped_slot, AP_SI_STAGE]) == STAGE_CONFIRMED
        assert int(mgr.accel_polarity.state.si[expected_healthy_slot, AP_SI_RESOLVED_OP]) == 0

        # Unevaluated low-excitation slot (evaluated_mask bit == 0, o24 == 0, quar == 0) must keep prior op.
        mgr.accel_polarity.seed_calibrated_polarity(expected_flipped_slot, phys_hip_tracker, 4, quarantined=False)
        mgr._seed_calibrated_accel_polarity(
            o24_idx=np.zeros(9, dtype=np.int32),
            quarantined_mask=0,
            evaluated_mask=0,
            raw_slot_for_canonical=np.arange(9, dtype=np.int32),
            roles_swapped=True,
        )
        assert int(phys_hip_tracker.accel_polarity_op) == 4
        assert int(mgr.accel_polarity.state.si[expected_flipped_slot, AP_SI_RESOLVED_OP]) == 4
    finally:
        mgr.shutdown()


# ---------------------------------------------------------------------------
# 9. WP1: Repeat-Calibration Rz180 Survival on Real 134508 (35 s & 48 s)
# ---------------------------------------------------------------------------


def _add_rank3_lateral_excitation(syn: fx.Wave3SyntheticCapture) -> fx.Wave3CaptureData:
    """Add smooth windowed 3D lateral side-step so all 3 axes are excited (rank-3)."""
    t_s = syn.capture.t_sec
    env = np.clip(np.sin(math.pi * np.clip((t_s - 6.0) / 14.0, 0.0, 1.0)), 0.0, 1.0) ** 2
    dx_lat = 0.20 * env * np.sin(2.0 * math.pi * 0.55 * t_s)
    ax_lat = np.gradient(np.gradient(dx_lat, t_s), t_s)
    hmd_pos_3d = syn.capture.hmd_pos.copy()
    hmd_pos_3d[:, 0] += dx_lat
    a_raw_3d = syn.capture.a_raw.copy()
    for k_slot in range(9):
        ry = fx.rot_y_mats(np.array([-float(syn.true_phi_world_rad[k_slot])]))[0]
        a_raw_3d[:, k_slot, :] += np.outer(ax_lat, ry[:, 0])
    return dataclasses.replace(syn.capture, hmd_pos=hmd_pos_3d, a_raw=a_raw_3d)


def test_full_to_short_134508_recalibration_preserves_rz180_all_three_calibrators(tmp_path: Path) -> None:
    """Tier 1 (parallel-safe, 1 core / <1 GB): 134508 full -> 35s/48s preserves HIP=Rz180 1x in batch & live."""
    p134 = _resolve_134508_path()
    if p134 is None:
        pytest.skip("user1_2026-12-12_134508.slimebin is required for repeat-calibration survival test")

    cap_full = fx.load_real_capture_slice(p134, 0.0, 1000.0, k_slots=9, use_cache=False)
    t0_full = float(cap_full.t_sec[0])
    cfg_fixed = _default_cfg(fixed_bone_lengths=True)

    # Batch-level 1x application control on 35 s and 48 s prefixes:
    # Prior Rz180 must survive inconclusive recapture (evaluated_mask bit 0 == 0, o24 == Rz180, quar == 0)
    # and match a manually pre-corrected Rz180 stream (proving exact 1x application inside batch solve).
    rz180_mat = ik_math.OCTAHEDRAL_O24_MATS[ik_math.O24_IDX_RZ180].reshape(3, 3)
    prior_arr = np.zeros(9, dtype=np.int32)
    prior_arr[SLOT_HIP] = ik_math.O24_IDX_RZ180
    for pref_s in (35.0, 48.0):
        cap_p = fx.load_real_capture_slice(p134, 0.0, pref_s, k_slots=9, use_cache=False)
        cin_prior = cap_p.to_capture_input(CaptureInput)
        cin_prior.prior_polarity_o24_idx = prior_arr
        res_prior = solve_unified_calibration(cin_prior, cfg_fixed)
        assert res_prior.solved, f"134508 {pref_s}s prior solve failed"
        assert int(res_prior.accel_polarity_o24_idx[SLOT_HIP]) == ik_math.O24_IDX_RZ180
        assert int(res_prior.accel_polarity_quarantined_mask) == 0
        assert (int(res_prior.accel_polarity_fault_mask) & (1 << SLOT_HIP)) != 0
        assert (int(res_prior.accel_polarity_evaluated_mask) & (1 << SLOT_HIP)) == 0
        assert res_prior.strap_warm_start is not None and "HIP->L_TH" in res_prior.strap_warm_start

        cap_corr = _apply_sensor_frame_mat3(cap_p, SLOT_HIP, rz180_mat)
        res_ctrl = solve_unified_calibration(cap_corr.to_capture_input(CaptureInput), cfg_fixed)
        assert res_ctrl.solved and res_ctrl.strap_warm_start is not None and "HIP->L_TH" in res_ctrl.strap_warm_start
        assert np.allclose(
            res_prior.strap_warm_start["HIP->L_TH"],
            res_ctrl.strap_warm_start["HIP->L_TH"],
            atol=1e-3,
        ), f"134508 {pref_s}s batch HIP->L_TH diverged from 1x-corrected control"

    # End-to-end live manager: full 134508 Auto-Mount -> short repeat (35 s, 48 s) across all 3 calibrators.
    for pref_s in (35.0, 48.0):
        idx_cut = int(np.searchsorted(cap_full.t_sec, t0_full + pref_s, side="right"))
        for mode in ("mount", "proportions", "setup"):
            rig = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
            for unused_s in SLOTS_6T_UNUSED:
                if rig.imus[unused_s] is not None:
                    rig.imus[unused_s].set_status(TrackerStatus.DISCONNECTED)
            mgr = IkHeadingManager(rig.skel, configPath=tmp_path / f"rep_{mode}_{int(pref_s)}.yml", startBackgroundWorker=False)
            try:
                # Step 1: Full 134508 Auto-Mount confirms HIP = Rz180.
                mgr.handle_mounting_action("start")
                base_ns = time.perf_counter_ns() + 2_000_000_000
                for i in range(0, cap_full.n_frames, 2):
                    ns = int(base_ns + (float(cap_full.t_sec[i]) - t0_full) * 1e9)
                    _feed_rig_frame(rig, cap_full, i, ns)
                    mgr.mounting.tickFromSkeleton(rig.skel, nowNs=ns)
                mgr.handle_mounting_action("stop")
                hip = rig.imus[SLOT_HIP]
                assert hip is not None
                assert int(hip.accel_polarity_op) == O24_RZ_180
                assert bool(hip.accel_polarity_trusted) is True
                assert int(mgr.accel_polarity.get_resolved_op(SLOT_HIP)) == O24_RZ_180
                assert int(mgr.accel_polarity.get_stage(SLOT_HIP)) == STAGE_CONFIRMED

                # Step 2: Short inconclusive repeat on exact same rig + Tracker objects.
                if mode == "mount":
                    mgr.handle_mounting_action("start")
                elif mode == "proportions":
                    mgr.handle_proportions_action("start")
                else:
                    mgr.handle_first_time_setup_action("start")

                rep_base_ns = base_ns + 200_000_000_000
                for i in range(0, idx_cut, 2):
                    ns = int(rep_base_ns + (float(cap_full.t_sec[i]) - t0_full) * 1e9)
                    _feed_rig_frame(rig, cap_full, i, ns)
                    if mode == "mount":
                        mgr.mounting.tickFromSkeleton(rig.skel, nowNs=ns)
                    elif mode == "proportions":
                        mgr.proportions.captureTickFromSkeleton(rig.skel, nowNs=ns)
                    else:
                        mgr.first_time_setup.captureTickFromSkeleton(rig.skel, nowNs=ns)

                if mode == "mount":
                    mgr.handle_mounting_action("stop")
                    assert mgr.mounting._last_out is not None and mgr.mounting._last_out.valid is True
                    assert int(mgr.mounting._last_out.accelPolarityQuarantinedMask) == 0
                elif mode == "proportions":
                    mgr.handle_proportions_action("stop")
                    assert mgr.proportions.lastProposal is not None and mgr.proportions.lastProposal.ok is True
                    assert int(mgr.proportions.get_last_accel_polarity_quarantined_mask()) == 0
                    mgr.handle_proportions_action("apply", apply_mounting=False, apply_swaps=False)
                else:
                    s_stop = mgr.handle_first_time_setup_action("stop")
                    assert s_stop.firstTimeSetup.summary is not None and s_stop.firstTimeSetup.summary.ok is True
                    mgr.handle_first_time_setup_action("apply", apply_mounting=False, apply_swaps=False)

                assert int(hip.accel_polarity_op) == O24_RZ_180, f"{mode}/{pref_s}s: lost HIP op"
                assert bool(hip.accel_polarity_trusted) is True
                assert int(mgr.accel_polarity.get_resolved_op(SLOT_HIP)) == O24_RZ_180
                assert int(mgr.accel_polarity.get_stage(SLOT_HIP)) == STAGE_CONFIRMED
                assert bool(mgr.accel_polarity.is_slot_trusted(SLOT_HIP)) is True

                # Step 3: Post-repeat live pre_update_pose frames keep Rz180 100% intact.
                post_base_ns = rep_base_ns + int(pref_s * 1e9) + 50_000_000
                for i in range(idx_cut, cap_full.n_frames, 4):
                    ns = int(post_base_ns + (float(cap_full.t_sec[i]) - (t0_full + pref_s)) * 1e9)
                    _feed_rig_frame(rig, cap_full, i, ns)
                    mgr.pre_update_pose(now_ns=ns)
                    assert int(hip.accel_polarity_op) == O24_RZ_180
                    assert int(mgr.accel_polarity.get_resolved_op(SLOT_HIP)) == O24_RZ_180
            finally:
                mgr.shutdown()


# ---------------------------------------------------------------------------
# 10. WP1: Positive Identity Recovery & Quarantined Inconclusive Recapture
# ---------------------------------------------------------------------------


def test_positive_identity_recovery_and_quarantined_inconclusive_recapture(tmp_path: Path) -> None:
    """Tier 1 (parallel-safe, 1 core / <1 GB): clean 3D identity retires prior op/quarantine; weak keeps quarantine."""
    syn = fx.generate_ucst_synthetic_capture(
        seed=901,
        dur_sec=24.0,
        fs_hz=50.0,
        mount_mode="haar",
        include_controllers=False,
    )
    cap_3d = _add_rank3_lateral_excitation(syn)
    t0 = float(cap_3d.t_sec[0])

    # Cases A (prior Rz180), B (prior confirmed reflection quarantine), D (healthy control)
    for case_name in ("retire_rz180", "retire_confirmed_quar", "healthy_control"):
        rig = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
        mgr = IkHeadingManager(rig.skel, configPath=tmp_path / f"idrec_{case_name}.yml", startBackgroundWorker=False)
        try:
            hip = rig.imus[SLOT_HIP]
            assert hip is not None
            if case_name == "retire_rz180":
                mgr.accel_polarity.seed_calibrated_polarity(SLOT_HIP, hip, O24_RZ_180, quarantined=False)
                assert int(hip.accel_polarity_op) == O24_RZ_180
            elif case_name == "retire_confirmed_quar":
                mgr.accel_polarity.seed_calibrated_polarity(SLOT_HIP, hip, 0, quarantined=True)
                assert bool(hip.accel_polarity_confirmed_quarantine) is True
                assert bool(hip.accel_polarity_trusted) is False

            mgr.handle_mounting_action("start")
            base_ns = time.perf_counter_ns() + 2_000_000_000
            for i in range(cap_3d.n_frames):
                ns = int(base_ns + (float(cap_3d.t_sec[i]) - t0) * 1e9)
                _feed_rig_frame(rig, cap_3d, i, ns, active_slots=tuple(range(9)))
                mgr.mounting.tickFromSkeleton(rig.skel, nowNs=ns)
            mgr.handle_mounting_action("stop")
            out = mgr.mounting._last_out
            assert out is not None and out.valid is True
            assert (int(out.accelPolarityEvaluatedMask) & (1 << SLOT_HIP)) != 0, f"{case_name}: HIP not decided"
            assert int(out.accelPolarityO24Idx[SLOT_HIP]) == ik_math.O24_IDX_IDENTITY
            assert int(out.accelPolarityQuarantinedMask) == 0
            assert int(hip.accel_polarity_op) == 0
            assert bool(hip.accel_polarity_trusted) is True
            assert bool(hip.accel_polarity_confirmed_quarantine) is False
            assert int(mgr.accel_polarity.get_resolved_op(SLOT_HIP)) == 0
            assert int(mgr.accel_polarity.get_stage(SLOT_HIP)) == STAGE_MONITORING
        finally:
            mgr.shutdown()

    # Case C: Prior confirmed reflection quarantine + weak/inconclusive capture -> stays quarantined in batch & live.
    syn_weak = fx.generate_ucst_synthetic_capture(
        seed=902,
        dur_sec=16.0,
        fs_hz=50.0,
        mount_mode="haar",
        include_controllers=False,
    )
    a_weak = syn_weak.capture.a_raw.copy()
    a_weak[:, SLOT_HIP, :] *= 0.05  # Below rms_a=0.16 Stage 0B score floor (inconclusive), above 0.01 preprocess floor
    cap_weak = dataclasses.replace(syn_weak.capture, a_raw=a_weak)
    t0_w = float(cap_weak.t_sec[0])

    # Batch-level check (role verification off so HIP stays at canonical slot 0 for exact strap exclusion check).
    cin_q = cap_weak.to_capture_input(CaptureInput)
    prior_q = np.zeros(9, dtype=np.bool_)
    prior_q[SLOT_HIP] = True
    cin_q.prior_polarity_quarantined = prior_q
    cfg_q = SolveConfig(
        fixed_bone_lengths=True,
        initial_bone_lengths_m=fx.UCST_DEFAULT_INIT_BONES_13,
        enable_role_verification=False,
    )
    res_q = solve_unified_calibration(cin_q, cfg_q)
    assert res_q.solved
    assert (int(res_q.accel_polarity_quarantined_mask) & (1 << SLOT_HIP)) != 0
    assert (int(res_q.accel_polarity_evaluated_mask) & (1 << SLOT_HIP)) == 0
    assert (int(res_q.accel_polarity_fault_mask) & (1 << SLOT_HIP)) != 0
    assert res_q.strap_warm_start is not None
    for forbidden in ("HIP->WAIST", "HIP->L_TH", "HIP->R_TH", "HIP->CHEST"):
        assert forbidden not in res_q.strap_warm_start
    for healthy in ("L_TH->L_SH", "R_TH->R_SH"):
        assert healthy in res_q.strap_warm_start

    # End-to-end live Auto-Mount preserves confirmed reflection quarantine on physical HIP.
    rig_q = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
    mgr_q = IkHeadingManager(rig_q.skel, configPath=tmp_path / "idrec_keep_quar.yml", startBackgroundWorker=False)
    try:
        hip_q = rig_q.imus[SLOT_HIP]
        assert hip_q is not None
        mgr_q.accel_polarity.seed_calibrated_polarity(SLOT_HIP, hip_q, 0, quarantined=True)
        mgr_q.handle_mounting_action("start")
        base_ns = time.perf_counter_ns() + 2_000_000_000
        for i in range(cap_weak.n_frames):
            ns = int(base_ns + (float(cap_weak.t_sec[i]) - t0_w) * 1e9)
            _feed_rig_frame(rig_q, cap_weak, i, ns, active_slots=tuple(range(9)))
            mgr_q.mounting.tickFromSkeleton(rig_q.skel, nowNs=ns)
        mgr_q.handle_mounting_action("stop")
        out_q = mgr_q.mounting._last_out
        assert out_q is not None and out_q.valid is True
        can_hip_matches = np.where(out_q.rawSlotForCanonical == SLOT_HIP)[0]
        assert can_hip_matches.size == 1
        can_hip = int(can_hip_matches[0])
        assert (int(out_q.accelPolarityQuarantinedMask) & (1 << can_hip)) != 0
        assert (int(out_q.accelPolarityEvaluatedMask) & (1 << can_hip)) == 0
        assert int(hip_q.accel_polarity_op) == 0
        assert bool(hip_q.accel_polarity_trusted) is False
        assert bool(hip_q.accel_polarity_confirmed_quarantine) is True
        assert int(mgr_q.accel_polarity.get_stage(SLOT_HIP)) == STAGE_UNRESOLVABLE
        assert bool(mgr_q.accel_polarity.is_slot_trusted(SLOT_HIP)) is False
    finally:
        mgr_q.shutdown()


# ---------------------------------------------------------------------------
# 11. WP1: Confirmed Reflection Quarantine Survives Manual Reassignment
# ---------------------------------------------------------------------------


def test_confirmed_reflection_quarantine_survives_manual_rebind_transient_resets() -> None:
    """Tier 1 (parallel-safe, 1 core / <1 GB): confirmed quarantine follows manual role swap; transient resets."""
    rig = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
    mon = TrackerAccelPolarityMonitor()
    hip = rig.imus[SLOT_HIP]
    chest = rig.imus[SLOT_CHEST]
    lth = rig.imus[SLOT_L_TH]
    rth = rig.imus[SLOT_R_TH]
    assert hip is not None and chest is not None and lth is not None and rth is not None

    # Seed confirmed reflection quarantine on HIP and confirmed non-R_z op=12 on CHEST.
    mon.seed_calibrated_polarity(SLOT_HIP, hip, 0, quarantined=True)
    mon.seed_calibrated_polarity(SLOT_CHEST, chest, 12, quarantined=False)
    assert bool(hip.accel_polarity_confirmed_quarantine) is True
    assert bool(hip.accel_polarity_trusted) is False
    assert int(mon.get_stage(SLOT_HIP)) == STAGE_UNRESOLVABLE
    assert int(chest.accel_polarity_op) == 12
    assert bool(chest.accel_polarity_confirmed_quarantine) is False

    # on_mounting_reset preserves both.
    mon.on_mounting_reset()
    assert int(mon.get_stage(SLOT_HIP)) == STAGE_UNRESOLVABLE
    assert bool(mon.is_slot_trusted(SLOT_HIP)) is False
    assert int(mon.get_resolved_op(SLOT_CHEST)) == 12
    assert int(mon.get_stage(SLOT_CHEST)) == STAGE_CONFIRMED

    # Transient unconfirmed Stage-1 candidate on L_TH (op=0, trusted=False, confirmed_quar=False).
    lth.accel_polarity_op = 0
    lth.accel_polarity_trusted = False
    lth.accel_polarity_confirmed_quarantine = False

    # Manually swap HIP <-> CHEST and L_TH <-> R_TH on skeleton, then tick monitor.
    hip.position = TrackerPosition.CHEST
    chest.position = TrackerPosition.HIP
    lth.position = TrackerPosition.RIGHT_UPPER_LEG
    rth.position = TrackerPosition.LEFT_UPPER_LEG
    all_tr = [rig.head] + [t for t in rig.imus if t is not None]
    rig.skel.set_trackers(all_tr)
    chg = mon.update_from_skeleton(rig.skel, 1_000_000_000)

    assert (chg & (1 << SLOT_HIP)) != 0
    assert (chg & (1 << SLOT_CHEST)) != 0
    # Former HIP (now in CHEST slot 2) preserves confirmed reflection quarantine.
    assert int(hip.accel_polarity_op) == 0
    assert bool(hip.accel_polarity_trusted) is False
    assert bool(hip.accel_polarity_confirmed_quarantine) is True
    assert int(mon.get_resolved_op(SLOT_CHEST)) == 0
    assert int(mon.get_stage(SLOT_CHEST)) == STAGE_UNRESOLVABLE
    assert bool(mon.is_slot_trusted(SLOT_CHEST)) is False
    # Former CHEST (now in HIP slot 0) preserves confirmed op=12.
    assert int(chest.accel_polarity_op) == 12
    assert bool(chest.accel_polarity_trusted) is True
    assert bool(chest.accel_polarity_confirmed_quarantine) is False
    assert int(mon.get_resolved_op(SLOT_HIP)) == 12
    assert int(mon.get_stage(SLOT_HIP)) == STAGE_CONFIRMED
    assert bool(mon.is_slot_trusted(SLOT_HIP)) is True
    # Former transient untrusted L_TH (now in R_TH slot 4) resets cleanly to MONITORING.
    assert int(lth.accel_polarity_op) == 0
    assert bool(lth.accel_polarity_trusted) is True
    assert bool(lth.accel_polarity_confirmed_quarantine) is False
    assert int(mon.get_resolved_op(SLOT_R_TH)) == 0
    assert int(mon.get_stage(SLOT_R_TH)) == STAGE_MONITORING
    assert bool(mon.is_slot_trusted(SLOT_R_TH)) is True


# ---------------------------------------------------------------------------
# 12. WP1: Same-Object reset_accel_polarity() hw_gen & Stale Handoff Guard
# ---------------------------------------------------------------------------


def test_same_object_reset_accel_polarity_invalidates_monitor_and_stale_handoff(tmp_path: Path) -> None:
    """Tier 1 (parallel-safe, 1 core / <1 GB): hw_gen invalidates bound monitor & blocks stale pre-reset apply."""
    rig = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
    mon = TrackerAccelPolarityMonitor()
    hip = rig.imus[SLOT_HIP]
    chest = rig.imus[SLOT_CHEST]
    assert hip is not None and chest is not None

    mon.seed_calibrated_polarity(SLOT_CHEST, chest, 12, quarantined=False)
    mon.seed_calibrated_polarity(SLOT_HIP, hip, 0, quarantined=True)
    g0_ch = chest.accel_polarity_hw_gen
    g0_hip = hip.accel_polarity_hw_gen

    # Same-object hardware reset (no object replacement or protocol change).
    chest.reset_accel_polarity()
    hip.reset_accel_polarity()
    assert chest.accel_polarity_hw_gen == g0_ch + 1
    assert hip.accel_polarity_hw_gen == g0_hip + 1
    assert bool(hip.accel_polarity_confirmed_quarantine) is False

    chg = mon.update_from_skeleton(rig.skel, 1_000_000_000)
    assert (chg & (1 << SLOT_CHEST)) != 0
    assert (chg & (1 << SLOT_HIP)) != 0
    for slot_i, tr in ((SLOT_CHEST, chest), (SLOT_HIP, hip)):
        assert int(tr.accel_polarity_op) == 0
        assert bool(tr.accel_polarity_trusted) is True
        assert bool(tr.accel_polarity_confirmed_quarantine) is False
        assert int(mon.get_resolved_op(slot_i)) == 0
        assert int(mon.get_stage(slot_i)) == STAGE_MONITORING
        assert bool(mon.is_slot_trusted(slot_i)) is True

    # Stale handoff rejection on Proportions and First-Time Setup:
    # solve with Rz180, bump hw_gen via reset_accel_polarity() before apply, verify stale op is NOT seeded.
    syn = fx.generate_ucst_synthetic_capture(
        seed=913,
        dur_sec=22.0,
        fs_hz=50.0,
        mount_mode="haar",
        include_controllers=False,
        polarity_inject={SLOT_HIP: ik_math.O24_IDX_RZ180},
    )
    cap = syn.capture
    t0 = float(cap.t_sec[0])
    for mode in ("proportions", "setup"):
        rig_s = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
        mgr_s = IkHeadingManager(rig_s.skel, configPath=tmp_path / f"stale_{mode}.yml", startBackgroundWorker=False)
        try:
            hip_s = rig_s.imus[SLOT_HIP]
            assert hip_s is not None
            if mode == "proportions":
                mgr_s.handle_proportions_action("start")
            else:
                mgr_s.handle_first_time_setup_action("start")

            base_ns = time.perf_counter_ns() + 2_000_000_000
            for i in range(cap.n_frames):
                ns = int(base_ns + (float(cap.t_sec[i]) - t0) * 1e9)
                _feed_rig_frame(rig_s, cap, i, ns, active_slots=tuple(range(9)))
                if mode == "proportions":
                    mgr_s.proportions.captureTickFromSkeleton(rig_s.skel, nowNs=ns)
                else:
                    mgr_s.first_time_setup.captureTickFromSkeleton(rig_s.skel, nowNs=ns)

            if mode == "proportions":
                mgr_s.handle_proportions_action("stop")
                assert mgr_s.proportions.lastProposal is not None and mgr_s.proportions.lastProposal.ok is True
            else:
                s_stop = mgr_s.handle_first_time_setup_action("stop")
                assert s_stop.firstTimeSetup.summary is not None and s_stop.firstTimeSetup.summary.ok is True

            # Hardware reset happens between solve and apply.
            hip_s.reset_accel_polarity()
            if mode == "proportions":
                mgr_s.handle_proportions_action("apply", apply_mounting=True, apply_swaps=False)
            else:
                mgr_s.handle_first_time_setup_action("apply", apply_mounting=True, apply_swaps=False)

            assert int(hip_s.accel_polarity_op) == 0, f"{mode}: stale Rz180 leaked after hw_gen reset"
            assert bool(hip_s.accel_polarity_trusted) is True
            assert int(mgr_s.accel_polarity.get_resolved_op(SLOT_HIP)) == 0
            assert int(mgr_s.accel_polarity.get_stage(SLOT_HIP)) == STAGE_MONITORING
        finally:
            mgr_s.shutdown()


# ---------------------------------------------------------------------------
# 13. WP1: Master sharkEnabled == False Bypass Isolation
# ---------------------------------------------------------------------------


def test_master_shark_bypass_blocks_live_polarity_seeding_and_keeps_vanilla_accel(tmp_path: Path) -> None:
    """Tier 1 (parallel-safe, 1 core / <1 GB): master bypass clears polarity, blocks seeding & keeps vanilla accel."""
    syn = fx.generate_ucst_synthetic_capture(
        seed=921,
        dur_sec=22.0,
        fs_hz=50.0,
        mount_mode="haar",
        include_controllers=False,
        polarity_inject={SLOT_HIP: ik_math.O24_IDX_RZ180},
    )
    cap = syn.capture
    t0 = float(cap.t_sec[0])

    rig = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
    mgr = IkHeadingManager(rig.skel, configPath=tmp_path / "bypass.yml", startBackgroundWorker=False)
    try:
        hip = rig.imus[SLOT_HIP]
        lsh = rig.imus[SLOT_L_SH]
        assert hip is not None and lsh is not None
        mgr.accel_polarity.seed_calibrated_polarity(SLOT_HIP, hip, O24_RZ_180, quarantined=False)
        # Also verify momentarily TIMED_OUT tracker is cleared on bypass OFF.
        lsh.accel_polarity_op = 4
        lsh.accel_polarity_confirmed_quarantine = True
        lsh.set_status(TrackerStatus.TIMED_OUT)

        # Confirm active Rz180 transforms get_reference_adjusted_accel when enabled.
        _feed_rig_frame(rig, cap, 200, 1_000_000_000, active_slots=tuple(range(9)))
        hip.set_acc(1.5, 0.2, -0.8)
        a_pol = np.zeros(3, dtype=np.float64)
        a_raw = np.zeros(3, dtype=np.float64)
        hip.get_reference_adjusted_accel(a_pol, apply_polarity=True)
        hip.get_reference_adjusted_accel(a_raw, apply_polarity=False)
        assert not np.allclose(a_pol, a_raw, atol=1e-4)

        # Disable Master SHARK bypass.
        mgr.update_config_patch(sharkEnabled=False)
        assert int(hip.accel_polarity_op) == 0
        assert bool(hip.accel_polarity_trusted) is True
        assert bool(hip.accel_polarity_confirmed_quarantine) is False
        assert int(lsh.accel_polarity_op) == 0
        assert bool(lsh.accel_polarity_confirmed_quarantine) is False
        assert int(mgr.accel_polarity.get_resolved_op(SLOT_HIP)) == 0
        assert int(mgr.accel_polarity.get_stage(SLOT_HIP)) == STAGE_MONITORING
        hip.get_reference_adjusted_accel(a_pol, apply_polarity=True)
        hip.get_reference_adjusted_accel(a_raw, apply_polarity=False)
        assert np.allclose(a_pol, a_raw, atol=1e-12)

        # Restore L_SH OK status and run all 3 calibrators while sharkEnabled == False.
        lsh.set_status(TrackerStatus.OK)
        for mode in ("mount", "proportions", "setup"):
            if mode == "mount":
                mgr.handle_mounting_action("start")
            elif mode == "proportions":
                mgr.handle_proportions_action("start")
            else:
                mgr.handle_first_time_setup_action("start")

            base_ns = time.perf_counter_ns() + 2_000_000_000
            for i in range(cap.n_frames):
                ns = int(base_ns + (float(cap.t_sec[i]) - t0) * 1e9)
                _feed_rig_frame(rig, cap, i, ns, active_slots=tuple(range(9)))
                if mode == "mount":
                    mgr.mounting.tickFromSkeleton(rig.skel, nowNs=ns)
                elif mode == "proportions":
                    mgr.proportions.captureTickFromSkeleton(rig.skel, nowNs=ns)
                else:
                    mgr.first_time_setup.captureTickFromSkeleton(rig.skel, nowNs=ns)

            if mode == "mount":
                mgr.handle_mounting_action("stop")
            elif mode == "proportions":
                mgr.handle_proportions_action("stop")
                mgr.handle_proportions_action("apply", apply_mounting=True, apply_swaps=False)
            else:
                mgr.handle_first_time_setup_action("stop")
                mgr.handle_first_time_setup_action("apply", apply_mounting=True, apply_swaps=False)

            assert int(hip.accel_polarity_op) == 0, f"{mode}: bypass leaked accel_polarity_op"
            assert bool(hip.accel_polarity_trusted) is True
            assert bool(hip.accel_polarity_confirmed_quarantine) is False
            assert int(mgr.accel_polarity.get_resolved_op(SLOT_HIP)) == 0
            assert int(mgr.accel_polarity.get_stage(SLOT_HIP)) == STAGE_MONITORING
            hip.set_acc(1.5, 0.2, -0.8)
            hip.get_reference_adjusted_accel(a_pol, apply_polarity=True)
            hip.get_reference_adjusted_accel(a_raw, apply_polarity=False)
            assert np.allclose(a_pol, a_raw, atol=1e-12), f"{mode}: bypass mutated vanilla accel"
    finally:
        mgr.shutdown()


# ---------------------------------------------------------------------------
# 14. WP1: Post-Swap Inconclusive Swapped-In Slot Immediate Binding Sync
# ---------------------------------------------------------------------------


def test_post_swap_inconclusive_swapped_in_slot_syncs_monitor_binding_immediately(tmp_path: Path) -> None:
    """Tier 1 (parallel-safe, 1 core / <1 GB): post-swap inconclusive slot drops previous occupant resolved_op."""
    rig = create_calib_rig(raw_default_offsets(), include_hands=False, hands_have_rot=False, assigned_imus=True)
    mgr = IkHeadingManager(rig.skel, configPath=tmp_path / "post_swap_sync.yml", startBackgroundWorker=False)
    try:
        orig_hip = rig.imus[SLOT_HIP]
        orig_chest = rig.imus[SLOT_CHEST]
        assert orig_hip is not None and orig_chest is not None

        # Bind initial trackers: HIP has confirmed Rz180 (op=2), CHEST is healthy identity (op=0).
        mgr.accel_polarity.seed_calibrated_polarity(SLOT_HIP, orig_hip, O24_RZ_180, quarantined=False)
        mgr.accel_polarity.seed_calibrated_polarity(SLOT_CHEST, orig_chest, 0, quarantined=False)
        assert int(mgr.accel_polarity.get_resolved_op(SLOT_HIP)) == O24_RZ_180
        assert int(mgr.accel_polarity.get_stage(SLOT_HIP)) == STAGE_CONFIRMED
        assert int(mgr.accel_polarity.get_resolved_op(SLOT_CHEST)) == 0
        assert int(mgr.accel_polarity.get_stage(SLOT_CHEST)) == STAGE_MONITORING

        # Swap peeled HIP tracker out to CHEST and swap healthy CHEST tracker into HIP on the skeleton.
        orig_hip.position = TrackerPosition.CHEST
        orig_chest.position = TrackerPosition.HIP
        all_tr = [rig.head] + [t for t in rig.imus if t is not None]
        rig.skel.set_trackers(all_tr)

        # Calibration finishes with roles_swapped=True; canonical CHEST (orig_hip) is evaluated as Rz180,
        # while canonical HIP (swapped-in healthy orig_chest) is inconclusive (evaluated_mask bit 0 == 0).
        o24 = np.zeros(9, dtype=np.int32)
        o24[SLOT_CHEST] = ik_math.O24_IDX_RZ180
        raw_map = np.arange(9, dtype=np.int32)
        raw_map[SLOT_HIP] = SLOT_CHEST
        raw_map[SLOT_CHEST] = SLOT_HIP

        chg = mgr._seed_calibrated_accel_polarity(
            o24_idx=o24,
            quarantined_mask=0,
            evaluated_mask=(1 << SLOT_CHEST),
            raw_slot_for_canonical=raw_map,
            roles_swapped=True,
        )

        # Immediately (with zero update_from_skeleton calls), swapped-in HIP slot drops old Rz180.
        assert (chg & (1 << SLOT_HIP)) != 0
        assert int(orig_chest.accel_polarity_op) == 0
        assert bool(orig_chest.accel_polarity_trusted) is True
        assert int(mgr.accel_polarity.get_resolved_op(SLOT_HIP)) == 0
        assert int(mgr.accel_polarity.get_stage(SLOT_HIP)) == STAGE_MONITORING
        assert bool(mgr.accel_polarity.is_slot_trusted(SLOT_HIP)) is True
        # Swapped-out peeled tracker in CHEST slot holds confirmed Rz180.
        assert int(orig_hip.accel_polarity_op) == O24_RZ_180
        assert bool(orig_hip.accel_polarity_trusted) is True
        assert int(mgr.accel_polarity.get_resolved_op(SLOT_CHEST)) == O24_RZ_180
        assert int(mgr.accel_polarity.get_stage(SLOT_CHEST)) == STAGE_CONFIRMED

        # Also verify evaluated_mask == 0 after a swap still syncs both swapped slots immediately.
        orig_hip.position = TrackerPosition.HIP
        orig_chest.position = TrackerPosition.CHEST
        rig.skel.set_trackers(all_tr)
        chg2 = mgr._seed_calibrated_accel_polarity(
            o24_idx=np.zeros(9, dtype=np.int32),
            quarantined_mask=0,
            evaluated_mask=0,
            raw_slot_for_canonical=np.arange(9, dtype=np.int32),
            roles_swapped=True,
        )
        assert (chg2 & (1 << SLOT_HIP)) != 0
        assert (chg2 & (1 << SLOT_CHEST)) != 0
        assert int(mgr.accel_polarity.get_resolved_op(SLOT_CHEST)) == 0
        assert int(mgr.accel_polarity.get_stage(SLOT_CHEST)) == STAGE_MONITORING
        assert int(mgr.accel_polarity.get_resolved_op(SLOT_HIP)) == O24_RZ_180
        assert int(mgr.accel_polarity.get_stage(SLOT_HIP)) == STAGE_CONFIRMED
    finally:
        mgr.shutdown()
