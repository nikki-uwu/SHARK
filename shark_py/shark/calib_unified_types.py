"""Frozen public + inter-stage types, constants, and shared math bridges for Wave 3 Unified SysID.

Mirrors SlimeVR-Server UnifiedCalibrationSolver.kt (L1-679) so Stage 0-2 (calib_unified_s012.py)
and Stage 3-4 (calib_unified_map.py) compile and interoperate with zero schema mismatches.

Quaternion & Matrix Conventions
-------------------------------
- Internal quaternions across shark_py and all Wave 3 stages are canonical [w, x, y, z] float64.
- Rotation matrices are flat row-major float64[9] (or (..., 9) contiguous float64).
- External SLIMEHR1 / Kotlin CaptureInput streams use [x, y, z, w]. Convert explicitly at the
  CaptureInput / SLIMEHR1 boundary with xyzw_to_wxyz() / wxyz_to_xyzw().
- O_24 polarity indices in AccelPolarityFault / Stage0PolarityResult / SolveResult use
  shark_py.shark.ik_math ordering (0=I, 1=Rx180, 2=Ry180, 3=Rz180), NEVER tracker.py O24_PERM.

Inter-Stage Container Schema Summary
------------------------------------
1. PreprocessedCapture (Stage 0A output; mirrors Kotlin PreprocessedStream):
   fs: float, dt: float, n: int, t_sec: f64[n],
   active_slots: i32[K], raw_idx_for_slot: i32[11], slot_is_imu: bool[11], slot_has_accel: bool[11],
   hmd_pos/hmd_vel/hmd_acc/hmd_w/hmd_alpha: f64[n, 3], hmd_quat: f64[n, 4] (wxyz), hmd_ok: bool[n],
   ctrl_pos/ctrl_acc: list[f64[n, 3] | None] (len 2), ctrl_valid: bool[2, n],
   has_hand_rot_input: bool, ctrl_rot: list[f64[n, 4] | None] (len 2, wxyz),
   ctrl_need_reset: list[bool[n] | None] (len 2), ctrl_rot_usable: bool[2],
   q_filt: list[f64[n, 4] | None] (len 11, wxyz), a_filt/w_filt/alpha_filt/tracker_pos_opt:
   list[f64[n, 3] | None] (len 11), imu_ok: list[bool[n] | None] (len 11),
   arms_reset_modes: i32[11], splice_break_times: f64[n_breaks].
   Call release() immediately after Stage 1C to drop full-length arrays.

2. Stage0PolarityResult (Stage 0B output; mirrors Kotlin PolarityReport):
   o24_idx: i32[11], faults: list[AccelPolarityFault],
   quarantined_for_solver: bool[11], fault_detected_mask: int.

3. Stage1AnchorResult (Stage 1A output; mirrors Kotlin StandAnchorResult):
   i0: int, t0_sec: float, y_stand_hmd: float, y_high_p95: float,
   r_hmd0: f64[9], psi_hmd0: float, r_raw0: f64[11, 9].

4. Stage1RoleResult (Stage 1B output; mirrors Kotlin RoleCheckResult):
   swapped: bool, perm_to_canonical: i32[11], score_user: float, score_best: float,
   margin: float, lr_signed_m: float, swap_candidates: list[SwapCandidate].

5. Stage2CoresetResult (Stage 2 output; mirrors Kotlin ChainCoresets):
   Head R1: m_head: int, head_w: f64[m_head], head_ep: i32[m_head],
     p_hmd_head: f64[m_head, 3], r_hmd_head: f64[m_head, 9], head_turn_frames: int.
   Lower R2/R3/R6: m_lower: int, lower_idx: i32[m_lower], lower_t/lower_w/lower_sp_l/lower_sp_r: f64[m_lower],
     foot_q_l/foot_q_r: f64[max(0, m_lower-1)], p_hmd_lower: f64[m_lower, 3], r_hmd_lower: f64[m_lower, 9],
     v_hmd_lower_xz/v_hmd_lower_y: f64[m_lower],
     has_rt_lower: bool[11], rt_lower: f64[11, m_lower, 9],
     has_w_lower: bool[11], w_lower: f64[11, m_lower, 3],
     has_opt_pos_lower: bool[11], opt_pos_lower: f64[11, m_lower, 3], squat_bend_frames: int.
   Arms R4: arms: list[ArmCoresetData], total_arm_frames: int.
   zpSVF4 R5: m_svf: int, svf_t/svf_w: f64[m_svf], a_hmd_svf: f64[m_svf, 3], k_hmd_svf: f64[m_svf, 9],
     has_a_svf: bool[11], a_svf: f64[11, m_svf, 3], has_kt_svf: bool[11], kt_svf: f64[11, m_svf, 9],
     svf_is_walk: bool[m_svf].
   Diag: peak_tilt_deg/planarity: f64[11], tilt_sign_cancelled: bool[11],
     walk_fwd_samples: int, robust_psi_body0_for_chest: float | None.

6. Stage1AzimuthResult (Stage 1C output; mirrors Kotlin S1InitResult):
   psi_body0: float, phi_init: f64[11], dy_init: f64[11], lower_damper_gain: f64[m_lower].
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from numba import njit

from shark_py.shark.ik_math import (
    O24_COUNT,
    ik_defaults_o24_to_ik_math_o24,
    mat3_mul,
    mat3_mul_trans_a,
    mat3_mul_trans_b,
    rot_y_mat3,
    so3_exp,
    wrap_rad,
)

if TYPE_CHECKING:
    from shark_py.shark.blind_tracker_auto_id import SwapCandidate


class ProportionsStatus(Enum):
    RAW_DEFAULT = "RAW_DEFAULT"
    HEIGHT_SCALED_ONLY = "HEIGHT_SCALED_ONLY"
    CALIBRATED = "CALIBRATED"


class StrapFitCode(IntEnum):
    """Mutually exclusive 5-way per-edge saved-strap fit verification code."""

    COLD_UNOBSERVED = 0
    REUSED_UNVERIFIED = 1
    VERIFIED_PRIOR = 2
    CONVERGED_SOLVE = 3
    PRIOR_MISMATCH_SHIFTED = 4


@dataclass(frozen=True, slots=True)
class StrapPriorFitReport:
    """Dispersion-calibrated Rao-score saved-strap fit verification report (sidecar to SolveResult)."""

    status_code: np.ndarray      # int32[9]
    strap_gamma: np.ndarray      # float64[9]
    min_comp_gamma: np.ndarray   # float64[9]
    d_eff: np.ndarray            # float64[9]
    rel_rms_prior: np.ndarray    # float64[9]
    rel_rms_map: np.ndarray      # float64[9]
    du_max_m: np.ndarray         # float64[9]
    t2_score: np.ndarray         # float64[9]
    t2_crit: np.ndarray          # float64[9]
    verified_mask: int
    shifted_mask: int
    u_resolved: dict[str, np.ndarray]


@dataclass(frozen=True, slots=True)
class AccelPolarityDiagnostic:
    """Detected accelerometer polarity fault on a body slot.

    o24Index uses shark_py.shark.ik_math O_24 ordering (0=I, 1=Rx180, 2=Ry180, 3=Rz180);
    never pass directly into Tracker.accel_polarity_op (which uses tracker.py O24_PERM).
    """

    slot: int
    bodyPart: str
    o24Index: int
    label: str
    votes: int
    r2: float
    vertCorr: float

    @property
    def body_part(self) -> str:
        return self.bodyPart

    @property
    def o24_index(self) -> int:
        return self.o24Index

    @property
    def vert_corr(self) -> float:
        return self.vertCorr


DEFAULT_PROPORTIONS_HEIGHT_M: float = 1.58


def is_physical_body_imu_base(tr: Any) -> bool:
    if tr is None:
        return False
    return bool(getattr(tr, "has_rot", False)) and not (
        bool(getattr(tr, "is_internal", False))
        or bool(getattr(tr, "is_hmd", False))
        or bool(getattr(tr, "is_computed", False))
        or bool(getattr(tr, "is_external_6dof", False))
    )


def maybe_yield(pacer: Any) -> None:
    if pacer is None:
        return
    fn = getattr(pacer, "maybe_yield", None) or getattr(pacer, "maybeYield", None)
    if fn is not None:
        fn(0)

# ---------------------------------------------------------------------------
# Public topology, bone, slot, residual, and bound constants (UCS:38-89)
# ---------------------------------------------------------------------------

NUM_BONES: int = 13
BONE_HEAD: int = 0
BONE_NECK: int = 1
BONE_UPPER_CHEST: int = 2
BONE_CHEST: int = 3
BONE_WAIST: int = 4
BONE_HIP: int = 5
BONE_UPPER_LEG: int = 6
BONE_LOWER_LEG: int = 7
BONE_HIPS_WIDTH: int = 8
BONE_SHOULDERS_WIDTH: int = 9
BONE_SHOULDERS_DISTANCE: int = 10
BONE_UPPER_ARM: int = 11
BONE_LOWER_ARM: int = 12

MAX_BODY_SLOTS: int = 11
NUM_CORE_SLOTS: int = 9
TOTAL_EDGE_SLOTS: int = 9

SLOT_HMD: int = -1
SLOT_HIP: int = 0
SLOT_WAIST: int = 1
SLOT_CHEST: int = 2
SLOT_L_TH: int = 3
SLOT_R_TH: int = 4
SLOT_L_SH: int = 5
SLOT_R_SH: int = 6
SLOT_L_UA: int = 7
SLOT_R_UA: int = 8
SLOT_L_FT: int = 9
SLOT_R_FT: int = 10
SLOT_L_FOOT: int = SLOT_L_FT
SLOT_R_FOOT: int = SLOT_R_FT

SLOT_NAMES: tuple[str, ...] = (
    "HIP",
    "WAIST",
    "CHEST",
    "L_TH",
    "R_TH",
    "L_SH",
    "R_SH",
    "L_UA",
    "R_UA",
    "L_FT",
    "R_FT",
)

R_AX_CTRL: float = 0.13
R_RAD_CTRL: float = 0.035
EYE_TO_FULL_RATIO: float = 0.936
GAP_RESET_S: float = 0.15
FC_WORK_HZ: float = 4.2
NR_NULL_EDGE: float = 0.95
NR_NULL_HINGE: float = 0.55
NR_NULL_CTRL: float = 1.35

BIT_R1: int = 1
BIT_R236: int = 2
BIT_R4: int = 4
BIT_R5: int = 8
BIT_PRIOR: int = 16
BIT_ALL: int = BIT_R1 | BIT_R236 | BIT_R4 | BIT_R5 | BIT_PRIOR

STAGE_ALL: int = 0
STAGE_BODY: int = 1
STAGE_ARM: int = 2

# Box bounds for internal 13-bone vector and MAP state (UCS:7777-7808)
BONE_INTERNAL_LB: np.ndarray = np.array(
    (0.02, 0.03, 0.25, -0.10, 0.015, 0.18, 0.20, 0.20, 0.025, 0.22, 0.02, 0.15, 0.14),
    dtype=np.float64,
)
BONE_INTERNAL_LB.setflags(write=False)

BONE_INTERNAL_UB: np.ndarray = np.array(
    (0.25, 0.16, 0.85, 0.10, 0.080, 0.34, 0.60, 0.58, 0.100, 0.55, 0.18, 0.46, 0.44),
    dtype=np.float64,
)
BONE_INTERNAL_UB.setflags(write=False)

# Default SlimeVR 13-bone lengths matching slimevrBonesToInternal fallbacks (UCS:5025-5041)
DEFAULT_BONES13_M: np.ndarray = np.array(
    (0.100, 0.085, 0.180, 0.180, 0.215, 0.040, 0.410, 0.495, 0.260, 0.360, 0.090, 0.310, 0.290),
    dtype=np.float64,
)
DEFAULT_BONES13_M.setflags(write=False)

W6T_LB: float = 0.54
W6T_UB: float = 0.82
U_EDGE_BOUND_M: float = 0.45
STRAP_GAMMA_OVERWRITE_THRESH: float = 0.65
DRIFT_BOUND_RAD: float = 1.2
FLOOR_BOUND_PAD_M: float = 2.0

# Physical duration-scaled MEMS yaw-drift guards (non-spliced continuous captures):
# - Upper-arm drift splines are unobservable on < 60 s captures and collinear with 3-6 cm scapula
#   protraction between early arm swings and late resting/Stop-click poses (Dec 8 140054 runaway).
# - Body/leg closed-chain slots allow up to 45 deg/min + 5 deg floor (covers 33.3 deg/min UCST:830
#   with +60% headroom while capping absurd > 100 deg/min short-capture runaway).
# - Arm slots (when enabled on >= 60 s captures) allow up to 15 deg/min + 3 deg floor (covers
#   multi-minute 10 deg/min BNO085/BMI270 drift with +60% headroom).
SHORT_CAPTURE_ARM_DRIFT_MIN_SEC: float = 60.0
SHORT_CAPTURE_ARM_DRIFT_MIN_TRAVEL_DEG: float = 720.0
DRIFT_BODY_FLOOR_DEG: float = 5.0
DRIFT_BODY_MAX_RATE_DPM: float = 45.0
DRIFT_ARM_FLOOR_DEG: float = 3.0
DRIFT_ARM_MAX_RATE_DPM: float = 15.0

# Anthropometric default priors (UCS:9183-9206)
PRIOR_EYE_HEIGHT_M: float = 1.62
PRIOR_EYE_HEIGHT_SIGMA_M: float = 0.45
PRIOR_NECK_RATIO: float = 0.055
PRIOR_NECK_SIGMA: float = 0.015
PRIOR_SPINE_RATIO: float = 0.352
PRIOR_SPINE_SIGMA: float = 0.042
PRIOR_HIP_RATIO: float = 0.025
PRIOR_HIP_SIGMA: float = 0.006
PRIOR_W_HIP_RATIO: float = 0.1646
PRIOR_W_HIP_SIGMA: float = 0.0095
PRIOR_THIGH_RATIO: float = 0.260
PRIOR_THIGH_SIGMA: float = 0.028
PRIOR_TIBIA_RATIO: float = 0.260
PRIOR_TIBIA_SIGMA: float = 0.028
PRIOR_ANKLE_RATIO: float = 0.0385
PRIOR_ANKLE_SIGMA: float = 0.008
PRIOR_CRURAL_RATIO: float = 1.00
PRIOR_CRURAL_SIGMA: float = 0.060
PRIOR_W_SH_RATIO: float = 0.220
PRIOR_W_SH_SIGMA: float = 0.015
PRIOR_D_SH_RATIO: float = 0.055
PRIOR_D_SH_SIGMA: float = 0.032
PRIOR_UA_RATIO: float = 0.195
PRIOR_UA_SIGMA: float = 0.024
PRIOR_LA_RATIO: float = 0.180
PRIOR_LA_SIGMA: float = 0.024

# Card-6 defaults (runtime-parameterized via SolveConfig)
# Stage 3A closed-chain body/leg slots retain heavy-tailed Student-t(1) (4.2 deg/min scale,
# 0.06 deg/s/sqrt(s) BI) paired with duration-scaled box bounds so both Card-6 real 020547
# (small-rate stiffness) and extreme 33.3 deg/min UCST:830 body drift remain simultaneously
# satisfiable. Stage 3B open-chain floating upper-arm slots default to strictly convex
# Pseudo-Huber (r8_arm_use_pseudo_huber=True, d = 3.0) to eliminate redescending Cauchy cliff
# runaway under unmodeled scapula protraction / Stop-click posture shifts; < 60 s arm-drift
# suppression and tight 15 deg/min arm ceilings are gated on Auto-Mount (fixed_bone_lengths=True),
# while SysID (fixed_bone_lengths=False) keeps arm drift active under the 45 deg/min ceiling.
DEFAULT_R8_SIGMA_BIAS_DEG: float = 0.07
DEFAULT_R8_Q_BI_DEG: float = 0.06
DEFAULT_R8_USE_PSEUDO_HUBER: bool = False
DEFAULT_R8_ARM_USE_PSEUDO_HUBER: bool = True
DEFAULT_R8_PSEUDO_HUBER_D: float = 3.0
DEFAULT_SPINE_COPL_SIGMA_RAD: float = 0.065
DEFAULT_SPINE_PRIOR_NEFF_NORM: bool = True
DEFAULT_ARM_SIG_DIST_M: float = 0.025
ARM_KSTA_PRIOR_MU: float = 0.955
ARM_KSTA_PRIOR_SIG: float = 0.025
ARM_KSTA_LB: float = 0.91
ARM_KSTA_UB: float = 1.04


def max_physical_drift_rad(dt_sec: float, is_arm: bool) -> float:
    """Return duration-scaled physical yaw-drift ceiling (rad) for a continuous capture span."""
    dt_pos = max(0.0, float(dt_sec)) if math.isfinite(float(dt_sec)) else 0.0
    if is_arm:
        lim_deg = DRIFT_ARM_FLOOR_DEG + DRIFT_ARM_MAX_RATE_DPM * (dt_pos / 60.0)
    else:
        lim_deg = DRIFT_BODY_FLOOR_DEG + DRIFT_BODY_MAX_RATE_DPM * (dt_pos / 60.0)
    return min(DRIFT_BOUND_RAD, lim_deg * (math.pi / 180.0))


def _default_prior_status() -> ProportionsStatus:
    return ProportionsStatus.RAW_DEFAULT


# Untouched SlimeVR stock shouldersWidth default (SkeletonConfigOffsets.SHOULDERS_WIDTH = 0.35 m)
# and UnifiedCalibrationSolver fallback (DEFAULT_BONES13_M[BONE_SHOULDERS_WIDTH] = 0.36 m).
STOCK_DEFAULT_SHOULDERS_WIDTH_M: float = 0.35
DEFAULT_SHOULDERS_WIDTH_TOL_M: float = 0.002


def is_calibrated_prior(status: Any) -> bool:
    """Return True if prior_status corresponds to ProportionsStatus.CALIBRATED."""
    return (
        status == "CALIBRATED"
        or getattr(status, "value", None) == "CALIBRATED"
        or getattr(status, "name", None) == "CALIBRATED"
    )


def is_custom_calibrated_shoulders_width(status: Any, shoulders_width_m: float | None) -> bool:
    """Return True only when CALIBRATED prior carries a non-default user-measured shouldersWidth."""
    if shoulders_width_m is None or (not is_calibrated_prior(status)):
        return False
    w = float(shoulders_width_m)
    if (not math.isfinite(w)) or w <= 0.15:
        return False
    if abs(w - STOCK_DEFAULT_SHOULDERS_WIDTH_M) <= DEFAULT_SHOULDERS_WIDTH_TOL_M:
        return False
    if abs(w - float(DEFAULT_BONES13_M[BONE_SHOULDERS_WIDTH])) <= DEFAULT_SHOULDERS_WIDTH_TOL_M:
        return False
    return True


def is_live_stand_lock(cfg: SolveConfig) -> bool:
    """Return True for live StandLock (external stand anchor without an explicit stand window)."""
    return cfg.stand_anchor is not None and not cfg.stand_anchor.has_explicit_stand_window


def active_tree_edges(active_slots: np.ndarray) -> list[tuple[int, int]]:
    """Return canonical kinematic parent->child edges present in active_slots (UCS:2754-2776)."""
    s = {int(v) for v in active_slots}
    edges: list[tuple[int, int]] = []
    if SLOT_CHEST in s and SLOT_WAIST in s:
        edges.append((SLOT_CHEST, SLOT_WAIST))
        if SLOT_HIP in s:
            edges.append((SLOT_WAIST, SLOT_HIP))
    elif SLOT_CHEST in s and SLOT_HIP in s:
        edges.append((SLOT_CHEST, SLOT_HIP))
    if SLOT_HIP in s:
        if SLOT_L_TH in s:
            edges.append((SLOT_HIP, SLOT_L_TH))
        if SLOT_R_TH in s:
            edges.append((SLOT_HIP, SLOT_R_TH))
    if SLOT_L_TH in s and SLOT_L_SH in s:
        edges.append((SLOT_L_TH, SLOT_L_SH))
    if SLOT_R_TH in s and SLOT_R_SH in s:
        edges.append((SLOT_R_TH, SLOT_R_SH))
    if SLOT_CHEST in s:
        if SLOT_L_UA in s:
            edges.append((SLOT_CHEST, SLOT_L_UA))
        if SLOT_R_UA in s:
            edges.append((SLOT_CHEST, SLOT_R_UA))
    if SLOT_L_SH in s and SLOT_L_FOOT in s:
        edges.append((SLOT_L_SH, SLOT_L_FOOT))
    if SLOT_R_SH in s and SLOT_R_FOOT in s:
        edges.append((SLOT_R_SH, SLOT_R_FOOT))
    return edges


def compute_stance_episodes(foot_q: np.ndarray, sp_side: np.ndarray, m_l: int) -> tuple[np.ndarray, int]:
    """Segment lower coreset into planted stance episodes separated by sqrt(foot_q) > 0.10 m (UCS:7446-7462)."""
    ep = np.zeros(m_l, dtype=np.int32)
    cur = 0
    step_break_q = 0.10 * 0.10
    seen_planted = m_l > 0 and float(sp_side[0]) >= 0.5
    had_step_break = False
    fq_size = int(foot_q.size)
    for m in range(1, m_l):
        if m - 1 < fq_size and float(foot_q[m - 1]) > step_break_q:
            had_step_break = True
        if float(sp_side[m]) >= 0.5:
            if seen_planted and had_step_break:
                cur += 1
            seen_planted = True
            had_step_break = False
        ep[m] = cur
    return ep, cur + 1


# ---------------------------------------------------------------------------
# Quaternion boundary conversion helpers: [x, y, z, w] <-> [w, x, y, z]
# ---------------------------------------------------------------------------

def xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    """Convert [x, y, z, w] quaternion array (shape (..., 4) or flat 1D multiple of 4) to canonical [w, x, y, z] float64."""
    arr = np.ascontiguousarray(q, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size % 4 != 0:
            raise ValueError(f"1D quaternion array length must be a multiple of 4, got {arr.size}")
        if arr.size == 0:
            return np.empty(0, dtype=np.float64)
        return np.ascontiguousarray(arr.reshape(-1, 4)[:, (3, 0, 1, 2)].ravel())
    if arr.shape[-1] != 4:
        raise ValueError(f"Quaternion array last dimension must be 4, got shape {arr.shape}")
    return np.ascontiguousarray(arr[..., (3, 0, 1, 2)])


def wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    """Convert canonical [w, x, y, z] quaternion array (shape (..., 4) or flat 1D multiple of 4) to [x, y, z, w] float64."""
    arr = np.ascontiguousarray(q, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size % 4 != 0:
            raise ValueError(f"1D quaternion array length must be a multiple of 4, got {arr.size}")
        if arr.size == 0:
            return np.empty(0, dtype=np.float64)
        return np.ascontiguousarray(arr.reshape(-1, 4)[:, (1, 2, 3, 0)].ravel())
    if arr.shape[-1] != 4:
        raise ValueError(f"Quaternion array last dimension must be 4, got shape {arr.shape}")
    return np.ascontiguousarray(arr[..., (1, 2, 3, 0)])


# ---------------------------------------------------------------------------
# Batch NumPy SO(3) helpers (bit-exact mirrors of ik_math scalar routines)
# ---------------------------------------------------------------------------

def _unpack_mat3(r: np.ndarray) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[int, ...],
]:
    arr = np.asarray(r, dtype=np.float64)
    if arr.ndim >= 2 and arr.shape[-2:] == (3, 3):
        lead = arr.shape[:-2]
        return (
            arr[..., 0, 0],
            arr[..., 0, 1],
            arr[..., 0, 2],
            arr[..., 1, 0],
            arr[..., 1, 1],
            arr[..., 1, 2],
            arr[..., 2, 0],
            arr[..., 2, 1],
            arr[..., 2, 2],
            lead,
        )
    if arr.ndim >= 1 and arr.shape[-1] == 9:
        lead = arr.shape[:-1]
        return (
            arr[..., 0],
            arr[..., 1],
            arr[..., 2],
            arr[..., 3],
            arr[..., 4],
            arr[..., 5],
            arr[..., 6],
            arr[..., 7],
            arr[..., 8],
            lead,
        )
    raise ValueError(f"Expected rotation matrix array of shape (..., 3, 3) or (..., 9), got {arr.shape}")


def quats_to_mats(q: np.ndarray) -> np.ndarray:
    """Batch convert canonical [w, x, y, z] quaternions (..., 4) to (..., 3, 3) rotation matrices.

    Matches ik_math.quat_to_mat3_wxyz expression order bit-for-bit.
    """
    arr = np.asarray(q, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != 4:
        raise ValueError(f"Expected quaternion array of shape (..., 4), got {arr.shape}")
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        qw = arr[..., 0]
        qx = arr[..., 1]
        qy = arr[..., 2]
        qz = arr[..., 3]
        n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        ok = np.isfinite(n) & (n > 1e-12)
        inv = np.where(ok, 1.0 / np.where(ok, n, 1.0), 1.0)
        nx = qx * inv
        ny = qy * inv
        nz = qz * inv
        nw = qw * inv
        xx = nx * nx
        yy = ny * ny
        zz = nz * nz
        xy = nx * ny
        xz = nx * nz
        yz = ny * nz
        xw = nx * nw
        yw = ny * nw
        zw = nz * nw
        out = np.empty(arr.shape[:-1] + (3, 3), dtype=np.float64)
        out[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
        out[..., 0, 1] = 2.0 * (xy - zw)
        out[..., 0, 2] = 2.0 * (xz + yw)
        out[..., 1, 0] = 2.0 * (xy + zw)
        out[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
        out[..., 1, 2] = 2.0 * (yz - xw)
        out[..., 2, 0] = 2.0 * (xz - yw)
        out[..., 2, 1] = 2.0 * (yz + xw)
        out[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return out


def mats_to_quats(r: np.ndarray) -> np.ndarray:
    """Batch convert (..., 3, 3) or (..., 9) rotation matrices to canonical [w, x, y, z] quaternions.

    Matches ik_math.mat3_to_quat_wxyz branch order and expression order bit-for-bit.
    """
    m0, m1, m2, m3, m4, m5, m6, m7, m8, lead = _unpack_mat3(r)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        tr = m0 + m4 + m8
        b0 = tr > 0.0
        b1 = (~b0) & (m0 > m4) & (m0 > m8)
        b2 = (~b0) & (~b1) & (m4 > m8)
        b3 = (~b0) & (~b1) & (~b2)

        s0 = np.sqrt(np.where(b0, tr + 1.0, 1.0)) * 2.0
        s1 = np.sqrt(np.where(b1, 1.0 + m0 - m4 - m8, 1.0)) * 2.0
        s2 = np.sqrt(np.where(b2, 1.0 + m4 - m0 - m8, 1.0)) * 2.0
        s3 = np.sqrt(np.where(b3, 1.0 + m8 - m0 - m4, 1.0)) * 2.0

        w = np.where(b0, 0.25 * s0, np.where(b1, (m7 - m5) / s1, np.where(b2, (m2 - m6) / s2, (m3 - m1) / s3)))
        x = np.where(b0, (m7 - m5) / s0, np.where(b1, 0.25 * s1, np.where(b2, (m1 + m3) / s2, (m2 + m6) / s3)))
        y = np.where(b0, (m2 - m6) / s0, np.where(b1, (m1 + m3) / s1, np.where(b2, 0.25 * s2, (m5 + m7) / s3)))
        z = np.where(b0, (m3 - m1) / s0, np.where(b1, (m2 + m6) / s1, np.where(b2, (m5 + m7) / s2, 0.25 * s3)))

        n = np.sqrt(w * w + x * x + y * y + z * z)
        ok = np.isfinite(n) & (n > 1e-12)
        inv = np.where(ok, 1.0 / np.where(ok, n, 1.0), 0.0)
        out = np.empty(lead + (4,), dtype=np.float64)
        out[..., 0] = np.where(ok, w * inv, 1.0)
        out[..., 1] = np.where(ok, x * inv, 0.0)
        out[..., 2] = np.where(ok, y * inv, 0.0)
        out[..., 3] = np.where(ok, z * inv, 0.0)
    return out


def rot_y_batch(rad: np.ndarray) -> np.ndarray:
    """Batch Y-axis rotation matrices R_y(rad) of shape (..., 3, 3), matching ik_math.rot_y_mat3."""
    a = np.asarray(rad, dtype=np.float64)
    c = np.cos(a)
    s = np.sin(a)
    out = np.zeros(a.shape + (3, 3), dtype=np.float64)
    out[..., 0, 0] = c
    out[..., 0, 2] = s
    out[..., 1, 1] = 1.0
    out[..., 2, 0] = -s
    out[..., 2, 2] = c
    return out


def so3_exp_batch(w: np.ndarray) -> np.ndarray:
    """Batch Rodrigues exponential map (..., 3) -> (..., 3, 3), matching ik_math.so3_exp bit-for-bit."""
    arr = np.asarray(w, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise ValueError(f"Expected rotation vector array of shape (..., 3), got {arr.shape}")
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        wx = arr[..., 0]
        wy = arr[..., 1]
        wz = arr[..., 2]
        th2 = wx * wx + wy * wy + wz * wz
        ok = np.isfinite(wx) & np.isfinite(wy) & np.isfinite(wz) & np.isfinite(th2)
        th = np.sqrt(np.where(ok, th2, 0.0))
        small = th < 1e-6
        safe = ok & (~small)
        th_s = np.where(safe, th, 1.0)
        th2_s = np.where(safe, th2, 1.0)
        a = np.where(small, 1.0 - th2 / 6.0, np.sin(th_s) / th_s)
        b = np.where(small, 0.5 - th2 / 24.0, (1.0 - np.cos(th_s)) / th2_s)
        xx = wx * wx
        yy = wy * wy
        zz = wz * wz
        xy = wx * wy
        xz = wx * wz
        yz = wy * wz
        out = np.empty(arr.shape[:-1] + (3, 3), dtype=np.float64)
        out[..., 0, 0] = np.where(ok, 1.0 - b * (yy + zz), 1.0)
        out[..., 0, 1] = np.where(ok, -a * wz + b * xy, 0.0)
        out[..., 0, 2] = np.where(ok, a * wy + b * xz, 0.0)
        out[..., 1, 0] = np.where(ok, a * wz + b * xy, 0.0)
        out[..., 1, 1] = np.where(ok, 1.0 - b * (xx + zz), 1.0)
        out[..., 1, 2] = np.where(ok, -a * wx + b * yz, 0.0)
        out[..., 2, 0] = np.where(ok, -a * wy + b * xz, 0.0)
        out[..., 2, 1] = np.where(ok, a * wx + b * yz, 0.0)
        out[..., 2, 2] = np.where(ok, 1.0 - b * (xx + yy), 1.0)
    return out


def so3_log_batch(r: np.ndarray) -> np.ndarray:
    """Batch SO(3) logarithm (..., 3, 3) or (..., 9) -> (..., 3), matching ik_math.so3_log bit-for-bit."""
    r0, r1, r2, r3, r4, r5, r6, r7, r8, lead = _unpack_mat3(r)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        vx = r7 - r5
        vy = r2 - r6
        vz = r3 - r1
        wn = np.sqrt(vx * vx + vy * vy + vz * vz)
        tr = r0 + r4 + r8
        th = np.arctan2(0.5 * wn, 0.5 * (tr - 1.0))
        fin = np.isfinite(th)
        b_small = fin & (th < 1e-5)
        b_mid = fin & (~b_small) & (th < math.pi - 1e-3) & (wn > 1e-12)
        b_pi = fin & (~b_small) & (~b_mid)

        scale_small = 0.5 + (th * th) / 12.0
        scale_mid = th / np.where(b_mid, wn, 1.0)

        # Near-pi branch: largest column of 0.5 * (R + R^T) + I
        d0 = r0 + 1.0
        d1 = r4 + 1.0
        d2 = r8 + 1.0
        s01 = 0.5 * (r1 + r3)
        s02 = 0.5 * (r2 + r6)
        s12 = 0.5 * (r5 + r7)
        c0 = (d0 >= d1) & (d0 >= d2)
        c1 = (~c0) & (d1 >= d2)
        ax = np.where(c0, d0, np.where(c1, s01, s02))
        ay = np.where(c0, s01, np.where(c1, d1, s12))
        az = np.where(c0, s02, np.where(c1, s12, d2))
        an = np.sqrt(ax * ax + ay * ay + az * az)
        an_ok = b_pi & (an > 1e-12)
        an_s = np.where(an_ok, an, 1.0)
        ax_n = ax / an_s
        ay_n = ay / an_s
        az_n = az / an_s
        flip = (wn > 1e-12) & (ax_n * vx + ay_n * vy + az_n * vz < 0.0)
        ax_n = np.where(flip, -ax_n, ax_n)
        ay_n = np.where(flip, -ay_n, ay_n)
        az_n = np.where(flip, -az_n, az_n)
        pi_x = np.where(an_ok, th * ax_n, 0.0)
        pi_y = np.where(an_ok, th * ay_n, th)
        pi_z = np.where(an_ok, th * az_n, 0.0)

        out = np.zeros(lead + (3,), dtype=np.float64)
        out[..., 0] = np.where(b_small, scale_small * vx, np.where(b_mid, scale_mid * vx, np.where(b_pi, pi_x, 0.0)))
        out[..., 1] = np.where(b_small, scale_small * vy, np.where(b_mid, scale_mid * vy, np.where(b_pi, pi_y, 0.0)))
        out[..., 2] = np.where(b_small, scale_small * vz, np.where(b_mid, scale_mid * vz, np.where(b_pi, pi_z, 0.0)))
    return out


def swing_twist_batch(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Batch Y-twist / XZ-swing decomposition matching ik_math.swing_twist_yxz bit-for-bit.

    Returns (gamma, tilt_xz) with shapes lead and lead + (2,).
    """
    r0, r1, r2, r3, r4, r5, r6, r7, r8, lead = _unpack_mat3(r)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        all_fin = (
            np.isfinite(r0)
            & np.isfinite(r1)
            & np.isfinite(r2)
            & np.isfinite(r3)
            & np.isfinite(r4)
            & np.isfinite(r5)
            & np.isfinite(r6)
            & np.isfinite(r7)
            & np.isfinite(r8)
        )
        sy = r2 - r6
        cy = r0 + r8
        g_ok = np.isfinite(sy) & np.isfinite(cy) & (sy * sy + cy * cy >= 1e-12)
        gamma_raw = np.where(g_ok, np.arctan2(sy, cy), 0.0)
        gamma = np.where(all_fin & np.isfinite(gamma_raw), gamma_raw, 0.0)

        c = np.cos(gamma)
        s = np.sin(gamma)
        q0 = c * r0 - s * r6
        q1 = c * r1 - s * r7
        q2 = c * r2 - s * r8
        q6 = s * r0 + c * r6
        q7 = s * r1 + c * r7
        q8 = s * r2 + c * r8
        vx = q7 - r5
        vy = q2 - q6
        vz = r3 - q1
        wn = np.sqrt(vx * vx + vy * vy + vz * vz)
        th = np.arctan2(0.5 * wn, 0.5 * (q0 + r4 + q8 - 1.0))
        fin = all_fin & np.isfinite(th)
        b_small = fin & (th < 1e-5)
        b_mid = fin & (~b_small) & (th < math.pi - 1e-3) & (wn > 1e-12)
        b_pi = fin & (~b_small) & (~b_mid)

        scale_small = 0.5 + (th * th) / 12.0
        scale_mid = th / np.where(b_mid, wn, 1.0)

        d0 = q0 + 1.0
        d1 = r4 + 1.0
        d2 = q8 + 1.0
        s01 = 0.5 * (q1 + r3)
        s02 = 0.5 * (q2 + q6)
        s12 = 0.5 * (r5 + q7)
        c0 = (d0 >= d1) & (d0 >= d2)
        c1 = (~c0) & (d1 >= d2)
        ax = np.where(c0, d0, np.where(c1, s01, s02))
        ay = np.where(c0, s01, np.where(c1, d1, s12))
        az = np.where(c0, s02, np.where(c1, s12, d2))
        an = np.sqrt(ax * ax + ay * ay + az * az)
        an_ok = b_pi & (an > 1e-12)
        an_s = np.where(an_ok, an, 1.0)
        ax_n = ax / an_s
        az_n = az / an_s
        flip = (wn > 1e-12) & (ax_n * vx + (ay / an_s) * vy + az_n * vz < 0.0)
        ax_n = np.where(flip, -ax_n, ax_n)
        az_n = np.where(flip, -az_n, az_n)
        pi_dx = np.where(an_ok, th * ax_n, th)
        pi_dz = np.where(an_ok, th * az_n, 0.0)

        dx = np.where(b_small, scale_small * vx, np.where(b_mid, scale_mid * vx, np.where(b_pi, pi_dx, 0.0)))
        dz = np.where(b_small, scale_small * vz, np.where(b_mid, scale_mid * vz, np.where(b_pi, pi_dz, 0.0)))
        tilt = np.zeros(lead + (2,), dtype=np.float64)
        tilt[..., 0] = np.where(np.isfinite(dx), dx, 0.0)
        tilt[..., 1] = np.where(np.isfinite(dz), dz, 0.0)
    return np.asarray(gamma, dtype=np.float64), tilt


# ---------------------------------------------------------------------------
# Public data contracts (UCS:90-223)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class AccelPolarityFault:
    """Detected accelerometer axis polarity fault on a body IMU slot.

    o24_index uses shark_py.shark.ik_math O_24 ordering (0=I, 1=Rx180, 2=Ry180, 3=Rz180);
    never pass directly into Tracker.accel_polarity_op (which uses tracker.py O24_PERM).
    """

    slot: int
    o24_index: int
    label: str
    votes: int
    r2: float
    vert_corr: float


@dataclass(slots=True)
class StandAnchorInput:
    """External StandLock anchor passed into Stage 1A.

    q_raw_stand has shape (K, 4) float64 in canonical [w, x, y, z] order.
    """

    has_explicit_stand_window: bool
    q_raw_stand: np.ndarray
    hmd_yaw_stand_rad: float
    y_stand_m: float


@dataclass(slots=True)
class PolarityBindingSnapshot:
    """Frozen physical-tracker & hardware-generation snapshot for calibration handoff."""

    trackers: list[Any]
    hw_gen: np.ndarray  # (K,) int64
    proto_ver: np.ndarray  # (K,) int32
    prior_o24_ik_math: np.ndarray  # (K,) int32 (ik_math O_24 ordering)
    prior_confirmed_quar: np.ndarray  # (K,) bool


def tracker_protocol_version(tr: Any) -> int:
    if tr is None:
        return -1
    pv = getattr(getattr(tr, "device", None), "protocolVersion", -1)
    return pv if (isinstance(pv, int) and not isinstance(pv, bool)) else -1


def _is_physical_imu_accel_tracker(tr: Any) -> bool:
    if tr is None:
        return False
    return (
        bool(getattr(tr, "is_imu", False))
        and bool(getattr(tr, "has_acc", False))
        and (not bool(getattr(tr, "is_external_6dof", False)))
        and (not bool(getattr(tr, "is_internal", False)))
        and (not bool(getattr(tr, "is_hmd", False)))
        and (not bool(getattr(tr, "is_computed", False)))
    )


def make_empty_polarity_snapshot(k_slots: int) -> PolarityBindingSnapshot:
    k = max(0, int(k_slots))
    return PolarityBindingSnapshot(
        trackers=[None] * k,
        hw_gen=np.full(k, -1, dtype=np.int64),
        proto_ver=np.full(k, -1, dtype=np.int32),
        prior_o24_ik_math=np.zeros(k, dtype=np.int32),
        prior_confirmed_quar=np.zeros(k, dtype=np.bool_),
    )


def record_polarity_snapshot_slot(snap: PolarityBindingSnapshot, bi: int, tr: Any) -> None:
    if bi < 0 or bi >= len(snap.trackers):
        return
    if tr is None or (not _is_physical_imu_accel_tracker(tr)):
        return
    prev_tr = snap.trackers[bi]
    if prev_tr is None:
        g0 = int(getattr(tr, "accel_polarity_hw_gen", 0))
        pv = tracker_protocol_version(tr)
        quar = bool(getattr(tr, "accel_polarity_confirmed_quarantine", False))
        trusted = bool(getattr(tr, "accel_polarity_trusted", True))
        raw_op = int(getattr(tr, "accel_polarity_op", 0))
        op_m = ik_defaults_o24_to_ik_math_o24(raw_op) if ((not quar) and trusted and 1 <= raw_op < O24_COUNT) else 0
        g1 = int(getattr(tr, "accel_polarity_hw_gen", 0))
        if g1 != g0:
            g0 = g1
            pv = tracker_protocol_version(tr)
            quar = False
            op_m = 0
        snap.trackers[bi] = tr
        snap.hw_gen[bi] = g0
        snap.proto_ver[bi] = pv
        snap.prior_o24_ik_math[bi] = op_m
        snap.prior_confirmed_quar[bi] = quar
    elif (
        prev_tr is not tr
        or int(getattr(tr, "accel_polarity_hw_gen", 0)) != int(snap.hw_gen[bi])
        or tracker_protocol_version(tr) != int(snap.proto_ver[bi])
    ):
        snap.prior_o24_ik_math[bi] = 0
        snap.prior_confirmed_quar[bi] = False


def snapshot_prior_polarity(trackers: Any) -> PolarityBindingSnapshot:
    tr_list = list(trackers)
    snap = make_empty_polarity_snapshot(len(tr_list))
    for bi, tr in enumerate(tr_list):
        record_polarity_snapshot_slot(snap, bi, tr)
    return snap


def revalidate_polarity_snapshot_in_place(
    snap: PolarityBindingSnapshot,
    current_trackers: Any = None,
) -> None:
    cur_list = None if current_trackers is None else list(current_trackers)
    for bi, snap_tr in enumerate(snap.trackers):
        if snap_tr is None:
            continue
        cur_tr = snap_tr if (cur_list is None or bi >= len(cur_list)) else cur_list[bi]
        if (
            cur_tr is not snap_tr
            or int(getattr(cur_tr, "accel_polarity_hw_gen", 0)) != int(snap.hw_gen[bi])
            or tracker_protocol_version(cur_tr) != int(snap.proto_ver[bi])
        ):
            snap.prior_o24_ik_math[bi] = 0
            snap.prior_confirmed_quar[bi] = False


@dataclass(slots=True)
class CaptureInput:
    """Raw calibration capture input passed into UnifiedCalibrationSolver.

    Canonical shark_py internal layout uses [w, x, y, z] float64 for hmd_rot, q_raw,
    hand_rot_l, and hand_rot_r (matching IkCaptureBuffer directly). If supplying raw
    SLIMEHR1 / Kotlin [x, y, z, w] buffers, either convert beforehand via xyzw_to_wxyz()
    or set quat_order="xyzw" so Stage 0A converts strictly at the boundary.
    """

    n_frames: int
    k_slots: int
    t_sec: np.ndarray  # (n_frames,) float64
    hmd_pos: np.ndarray  # (n_frames, 3) float64
    hmd_rot: np.ndarray  # (n_frames, 4) float64 [w, x, y, z] (or xyzw if quat_order=="xyzw")
    conn_mask: np.ndarray | None  # (n_frames,) int32
    fresh_mask: np.ndarray | None  # (n_frames,) int32
    conn_per_slot: np.ndarray | None  # (n_frames, k_slots) bool
    fresh_per_slot: np.ndarray | None  # (n_frames, k_slots) bool
    q_raw: np.ndarray  # (n_frames, k_slots, 4) float64 [w, x, y, z] (or xyzw if quat_order=="xyzw")
    a_raw: np.ndarray  # (n_frames, k_slots, 3) float64
    has_hand_l: np.ndarray | None = None  # (n_frames,) bool
    hand_pos_l: np.ndarray | None = None  # (n_frames, 3) float64
    has_hand_rot_l: np.ndarray | None = None  # (n_frames,) bool
    hand_rot_l: np.ndarray | None = None  # (n_frames, 4) float64
    hand_need_reset_l: np.ndarray | None = None  # (n_frames,) bool
    has_hand_r: np.ndarray | None = None  # (n_frames,) bool
    hand_pos_r: np.ndarray | None = None  # (n_frames, 3) float64
    has_hand_rot_r: np.ndarray | None = None  # (n_frames,) bool
    hand_rot_r: np.ndarray | None = None  # (n_frames, 4) float64
    hand_need_reset_r: np.ndarray | None = None  # (n_frames,) bool
    arms_reset_modes: np.ndarray | None = None  # (MAX_BODY_SLOTS,) int32 (ArmsResetModes int values)
    slot_mapping: np.ndarray | None = None  # (k_slots,) int32 raw slot -> canonical slot 0..10
    is_imu: np.ndarray | None = None  # (k_slots,) bool
    has_acceleration: np.ndarray | None = None  # (k_slots,) bool
    tracker_world_pos: np.ndarray | None = None  # (n_frames, k_slots, 3) float64
    has_tracker_world_pos: np.ndarray | None = None  # (k_slots,) bool
    quat_order: str = "wxyz"
    prior_polarity_o24_idx: np.ndarray | None = None  # (k_slots,) int32 (ik_math O_24 ordering)
    prior_polarity_quarantined: np.ndarray | None = None  # (k_slots,) bool


@dataclass(slots=True)
class SolveConfig:
    """Configuration for UnifiedCalibrationSolver, including runtime-parameterized Card-6 controls."""

    fixed_bone_lengths: bool
    initial_bone_lengths_m: np.ndarray  # (NUM_BONES,) float64
    prior_status: Any = field(default_factory=_default_prior_status)
    y_floor_hint_m: float = 0.0
    stand_anchor: StandAnchorInput | None = None
    u_nom_priors: np.ndarray | None = None  # (TOTAL_EDGE_SLOTS, 6) or (8, 6) float64 OTPE edge priors
    using_learned_u: bool = False
    enable_o24_polarity_check: bool = True
    enable_role_verification: bool = True
    blind_unassigned_mode: bool = False
    enable_drift_splines: bool = True
    compute_strap_warm_start: bool = True
    pacer: Any = None
    polarity_mode: str = "auto"
    uniform_sampling: bool = True
    fs_work: float = 40.0
    hand_offset_y: float = R_RAD_CTRL
    hand_offset_z: float = R_AX_CTRL
    # Runtime-parameterized Card-6 physics fields (sweepable without rebuilds)
    r8_sigma_bias_deg: float = DEFAULT_R8_SIGMA_BIAS_DEG
    r8_q_bi_deg: float = DEFAULT_R8_Q_BI_DEG
    r8_use_pseudo_huber: bool = DEFAULT_R8_USE_PSEUDO_HUBER
    r8_arm_use_pseudo_huber: bool = DEFAULT_R8_ARM_USE_PSEUDO_HUBER
    r8_pseudo_huber_d: float = DEFAULT_R8_PSEUDO_HUBER_D
    spine_copl_sigma_rad: float = DEFAULT_SPINE_COPL_SIGMA_RAD
    spine_prior_neff_norm: bool = DEFAULT_SPINE_PRIOR_NEFF_NORM
    arm_sig_dist_m: float = DEFAULT_ARM_SIG_DIST_M


@dataclass(slots=True)
class SolveResult:
    """Full output of UnifiedCalibrationSolver.solve() (mirrors UCS:158-223)."""

    solved: bool
    message: str
    # 1. Proportions & Floor
    bone_lengths_m: np.ndarray  # (13,) float64
    bone_sigma_m: np.ndarray  # (13,) float64
    bone_gamma: np.ndarray  # (13,) float64
    eye_height_m: float
    eye_height_sigma_m: float
    eye_height_gamma: float
    estimated_full_height_m: float
    hmd_stand_y_m: float
    y_floor_m: float
    y_floor_sigma_m: float
    z_floor: float
    floor_mismatch_detected: bool
    foot_slide_old_cm: float
    foot_slide_new_cm: float
    floor_branch: str
    w6t: float
    # 2. Arbitrary SO(3) Mounting (length MAX_BODY_SLOTS = 11)
    stand_locked: bool
    stand_ref_idx: int
    world_yaw_stand_rad: float
    q_raw_stand_eff: np.ndarray  # (11, 4) float64 canonical [w, x, y, z]
    r_sensor_to_bone: np.ndarray  # (11, 9) float64 row-major 3x3
    alpha_rad: np.ndarray  # (11,) float64
    phi_world_rad: np.ndarray  # (11,) float64
    stance_dy_rad: np.ndarray  # (11,) float64
    slouch_xz_rad: np.ndarray  # (22,) float64 (MAX_BODY_SLOTS * 2)
    end_drift_rad: np.ndarray  # (11,) float64
    mount_sigma_deg: np.ndarray  # (11,) float64
    mount_gamma: np.ndarray  # (11,) float64
    mount_confident: np.ndarray  # (11,) bool
    connected: np.ndarray  # (11,) bool
    peak_tilt_deg: np.ndarray  # (11,) float64
    planarity: np.ndarray  # (11,) float64
    mermaid_refined: bool
    mermaid_delta_deg: np.ndarray  # (11,) float64
    walk_fwd_samples: int
    # 3. Arms & Activity Counters
    arms_solved: bool
    arm_frames: int
    arm_rms_cm: float
    arm_summary: str
    head_turn_frames: int
    squat_bend_frames: int
    # 4. 3D Strap Lever Arms (OTPE ALL_EDGES map)
    strap_warm_start: dict[str, np.ndarray] | None
    strap_gamma: np.ndarray  # (TOTAL_EDGE_SLOTS,) float64
    # 5. O_24 Accel Polarity Quarantine (ik_math O_24 ordering)
    accel_polarity_o24_idx: np.ndarray  # (11,) int32
    accel_polarity_quarantined_mask: int
    accel_polarity_faults: list[AccelPolarityFault]
    # 6. Role Verification / Blind Auto-ID
    predicted_slots: np.ndarray  # (k_slots,) int32
    swap_candidates: list[SwapCandidate]
    swap_snr_lr: float
    swap_lr_confident: bool
    swap_bayes_log_factor: float
    # 7. Diagnostics
    chi2_per_dof: float
    lm_iterations: int
    raw_floor_offset_m: float = 0.0
    raw_slot_for_canonical: np.ndarray = field(
        default_factory=lambda: np.arange(MAX_BODY_SLOTS, dtype=np.int32)
    )
    accel_polarity_fault_mask: int = 0
    accel_polarity_evaluated_mask: int = 0


# ---------------------------------------------------------------------------
# Frozen inter-stage containers (Stage 0A/0B/1A/1B/2/1C -> Stage 3/4)
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class PreprocessedCapture:
    """Stage 0A 40 Hz zero-phase preprocessed stream (mirrors Kotlin PreprocessedStream)."""

    fs: float
    dt: float
    n: int
    t_sec: np.ndarray  # (n,) float64
    active_slots: np.ndarray  # (K,) int32
    raw_idx_for_slot: np.ndarray  # (11,) int32 (-1 if absent)
    slot_is_imu: np.ndarray  # (11,) bool
    slot_has_accel: np.ndarray  # (11,) bool
    hmd_pos: np.ndarray  # (n, 3) float64
    hmd_vel: np.ndarray  # (n, 3) float64
    hmd_acc: np.ndarray  # (n, 3) float64
    hmd_quat: np.ndarray  # (n, 4) float64 canonical [w, x, y, z]
    hmd_w: np.ndarray  # (n, 3) float64
    hmd_alpha: np.ndarray  # (n, 3) float64
    hmd_ok: np.ndarray  # (n,) bool
    ctrl_pos: list[np.ndarray | None]  # len 2, each (n, 3) float64 or None
    ctrl_acc: list[np.ndarray | None]  # len 2, each (n, 3) float64 or None
    ctrl_valid: np.ndarray  # (2, n) bool
    has_hand_rot_input: bool
    ctrl_rot: list[np.ndarray | None]  # len 2, each (n, 4) float64 [w, x, y, z] or None
    ctrl_need_reset: list[np.ndarray | None]  # len 2, each (n,) bool or None
    ctrl_rot_usable: np.ndarray  # (2,) bool
    q_filt: list[np.ndarray | None]  # len 11, each (n, 4) float64 [w, x, y, z] or None
    a_filt: list[np.ndarray | None]  # len 11, each (n, 3) float64 or None
    w_filt: list[np.ndarray | None]  # len 11, each (n, 3) float64 or None
    alpha_filt: list[np.ndarray | None]  # len 11, each (n, 3) float64 or None
    imu_ok: list[np.ndarray | None]  # len 11, each (n,) bool or None
    tracker_pos_opt: list[np.ndarray | None]  # len 11, each (n, 3) float64 or None
    arms_reset_modes: np.ndarray = field(
        default_factory=lambda: np.zeros(MAX_BODY_SLOTS, dtype=np.int32)
    )
    splice_break_times: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64)
    )
    prior_polarity_o24_idx: np.ndarray = field(
        default_factory=lambda: np.zeros(MAX_BODY_SLOTS, dtype=np.int32)
    )
    prior_polarity_quarantined: np.ndarray = field(
        default_factory=lambda: np.zeros(MAX_BODY_SLOTS, dtype=np.bool_)
    )

    def release(self) -> None:
        """Drop full-length per-slot and controller buffers immediately after Stage 1C."""
        for k in range(MAX_BODY_SLOTS):
            self.q_filt[k] = None
            self.a_filt[k] = None
            self.w_filt[k] = None
            self.alpha_filt[k] = None
            self.imu_ok[k] = None
            self.tracker_pos_opt[k] = None
        for s in range(2):
            self.ctrl_pos[s] = None
            self.ctrl_acc[s] = None
            self.ctrl_rot[s] = None
            self.ctrl_need_reset[s] = None


@dataclass(slots=True)
class Stage0PolarityResult:
    """Stage 0B O_24 sparse peeling result (mirrors Kotlin PolarityReport)."""

    o24_idx: np.ndarray  # (11,) int32 (ik_math O_24 index)
    faults: list[AccelPolarityFault]
    quarantined_for_solver: np.ndarray  # (11,) bool
    fault_detected_mask: int
    evaluated_mask: int = 0


@dataclass(slots=True)
class Stage1AnchorResult:
    """Stage 1A stand anchor result (mirrors Kotlin StandAnchorResult)."""

    i0: int
    t0_sec: float
    y_stand_hmd: float
    y_high_p95: float
    r_hmd0: np.ndarray  # (9,) float64 row-major 3x3
    psi_hmd0: float
    r_raw0: np.ndarray  # (11, 9) float64 row-major 3x3 per canonical slot


@dataclass(slots=True)
class Stage1RoleResult:
    """Stage 1B role verification / auto-ID result (mirrors Kotlin RoleCheckResult)."""

    swapped: bool
    perm_to_canonical: np.ndarray  # (11,) int32: canonical c -> raw slot r (-1 if inactive)
    score_user: float
    score_best: float
    margin: float
    lr_signed_m: float
    swap_candidates: list[SwapCandidate]


@dataclass(slots=True)
class ArmCoresetData:
    """Per-side arm pose-space FPS coreset (mirrors Kotlin ArmCoresetData)."""

    side: int  # 0=LEFT, 1=RIGHT
    sign: float  # -1.0 left, +1.0 right
    slot: int  # SLOT_L_UA or SLOT_R_UA
    m: int
    t_sec: np.ndarray  # (m,) float64
    w: np.ndarray  # (m,) float64
    p_hmd: np.ndarray  # (m, 3) float64
    r_hmd: np.ndarray  # (m, 9) float64
    p_hand: np.ndarray  # (m, 3) float64
    rt_ch: np.ndarray  # (m, 9) float64
    rt_ua: np.ndarray  # (m, 9) float64
    r_hand: np.ndarray | None = None  # (m, 9) float64
    need_reset: np.ndarray | None = None  # (m,) bool
    hand_rot_usable: bool = False
    uses_wrist_pos: bool = False
    arm_idx: np.ndarray | None = None  # (m,) int32 frame indices into proc
    has_rt_hip: bool = False
    rt_hip: np.ndarray | None = None  # (m, 9) float64
    has_rt_wa: bool = False
    rt_wa: np.ndarray | None = None  # (m, 9) float64
    damper_gain: np.ndarray | None = None  # (m,) float64


@dataclass(slots=True)
class Stage2CoresetResult:
    """Stage 2 independent per-chain FPS coresets (mirrors Kotlin ChainCoresets).

    Per-slot lower/SVF tensors are stored as dense C-contiguous float64 arrays paired with
    11-slot boolean presence masks so Stage 3/4 @njit kernels consume them directly without
    Python list unpacking.
    """

    # Head R1
    m_head: int
    head_w: np.ndarray  # (m_head,) float64
    head_ep: np.ndarray  # (m_head,) int32
    p_hmd_head: np.ndarray  # (m_head, 3) float64
    r_hmd_head: np.ndarray  # (m_head, 9) float64
    head_turn_frames: int
    # Lower R2/R3/R6
    m_lower: int
    lower_idx: np.ndarray  # (m_lower,) int32
    lower_t: np.ndarray  # (m_lower,) float64
    lower_w: np.ndarray  # (m_lower,) float64
    lower_sp_l: np.ndarray  # (m_lower,) float64
    lower_sp_r: np.ndarray  # (m_lower,) float64
    foot_q_l: np.ndarray  # (max(0, m_lower - 1),) float64
    foot_q_r: np.ndarray  # (max(0, m_lower - 1),) float64
    p_hmd_lower: np.ndarray  # (m_lower, 3) float64
    r_hmd_lower: np.ndarray  # (m_lower, 9) float64
    v_hmd_lower_xz: np.ndarray  # (m_lower,) float64
    v_hmd_lower_y: np.ndarray  # (m_lower,) float64
    has_rt_lower: np.ndarray  # (11,) bool
    rt_lower: np.ndarray  # (11, m_lower, 9) float64
    has_w_lower: np.ndarray  # (11,) bool
    w_lower: np.ndarray  # (11, m_lower, 3) float64
    has_opt_pos_lower: np.ndarray  # (11,) bool
    opt_pos_lower: np.ndarray  # (11, m_lower, 3) float64
    squat_bend_frames: int
    # Arms R4
    arms: list[ArmCoresetData]
    total_arm_frames: int
    # zpSVF4 R5
    m_svf: int
    svf_t: np.ndarray  # (m_svf,) float64
    svf_w: np.ndarray  # (m_svf,) float64
    a_hmd_svf: np.ndarray  # (m_svf, 3) float64
    k_hmd_svf: np.ndarray  # (m_svf, 9) float64
    has_a_svf: np.ndarray  # (11,) bool
    a_svf: np.ndarray  # (11, m_svf, 3) float64
    has_kt_svf: np.ndarray  # (11,) bool
    kt_svf: np.ndarray  # (11, m_svf, 9) float64
    svf_is_walk: np.ndarray  # (m_svf,) bool
    # Diagnostics computed before releasing full stream
    peak_tilt_deg: np.ndarray  # (11,) float64
    planarity: np.ndarray  # (11,) float64
    tilt_sign_cancelled: np.ndarray  # (11,) bool
    walk_fwd_samples: int
    robust_psi_body0_for_chest: float | None = None
    head_t: np.ndarray | None = None  # (m_head,) float64
    has_rt_head: np.ndarray | None = None  # (11,) bool
    rt_head: np.ndarray | None = None  # (11, m_head, 9) float64


@dataclass(slots=True)
class Stage1AzimuthResult:
    """Stage 1C global S^1 azimuth basin search result (mirrors Kotlin S1InitResult)."""

    psi_body0: float
    phi_init: np.ndarray  # (11,) float64
    dy_init: np.ndarray  # (11,) float64
    lower_damper_gain: np.ndarray  # (m_lower,) float64 in [0.20, 1.0]


@dataclass(slots=True)
class Stage0To2Output:
    """Complete verified Stage 0A -> 0B -> 1A -> 1B -> 2 -> 1C -> Wrist output ready for Stage 3/4."""

    active_slots: np.ndarray  # (K,) int32
    slot_is_imu: np.ndarray  # (11,) bool
    slot_has_accel: np.ndarray  # (11,) bool
    raw_idx_for_slot: np.ndarray  # (11,) int32
    dur_sec: float
    t_start_sec: float
    t_end_sec: float
    splice_break_times: np.ndarray  # (n_breaks,) float64
    post_fault_mask: int
    pol: Stage0PolarityResult
    stand: Stage1AnchorResult
    role: Stage1RoleResult
    coresets: Stage2CoresetResult
    s1_init: Stage1AzimuthResult
    proc: PreprocessedCapture | None = None
    post_quarantined_mask: int = 0
    post_evaluated_mask: int = 0
    torso_yaw_travel_deg: float = 0.0


# ---------------------------------------------------------------------------
# Exact algebraic SO(3) bridge & shared @njit kernels (UCS:235-675)
# ---------------------------------------------------------------------------

@njit(nogil=True, cache=True)
def compute_stand_canonical_mount(
    r_raw0: np.ndarray,
    psi_body0: float,
    phi_world: float,
    stance_dy: float,
    slouch_dx: float,
    slouch_dz: float,
    out_r_sensor_to_bone9: np.ndarray,
    out_r_raw_stand_eff9: np.ndarray,
) -> float:
    """Exact < 1e-12 FP64 algebraic bridge (UnifiedCalibrationSolver.kt L235-269).

    Maps Unified SysID stand-canonicalized SO(3) mounting parameters into both:
      - out_r_sensor_to_bone9: R_{S, B} = R_raw0^T * R_y(alpha_mount) * exp([dx, 0, dz]_x)
      - out_r_raw_stand_eff9: R_rawStandEff for Tracker.apply_continuous_mounting_from_stand
        with hmd_yaw_stand_eff = psi_body0 - end_drift_rad, mount_phi_rad = -alpha_eff.
    Returns alpha_eff = wrap_rad(psi_body0 - phi_world).
    """
    alpha_eff = wrap_rad(psi_body0 - phi_world)
    alpha_mount = wrap_rad(psi_body0 + stance_dy - phi_world)
    d_rst = np.empty(9, np.float64)
    ry_mount = np.empty(9, np.float64)
    ry_dy = np.empty(9, np.float64)
    q_stance = np.empty(9, np.float64)
    ry_alpha = np.empty(9, np.float64)
    ry_neg_alpha = np.empty(9, np.float64)
    tmp = np.empty(9, np.float64)
    tmp2 = np.empty(9, np.float64)

    so3_exp(slouch_dx, 0.0, slouch_dz, d_rst, 0)
    rot_y_mat3(alpha_mount, ry_mount, 0)
    mat3_mul(ry_mount, 0, d_rst, 0, tmp, 0)
    mat3_mul_trans_a(r_raw0, 0, tmp, 0, out_r_sensor_to_bone9, 0)

    rot_y_mat3(stance_dy, ry_dy, 0)
    mat3_mul(ry_dy, 0, d_rst, 0, q_stance, 0)
    rot_y_mat3(alpha_eff, ry_alpha, 0)
    rot_y_mat3(-alpha_eff, ry_neg_alpha, 0)
    mat3_mul_trans_b(ry_alpha, 0, q_stance, 0, tmp, 0)
    mat3_mul(tmp, 0, ry_neg_alpha, 0, tmp2, 0)
    mat3_mul(tmp2, 0, r_raw0, 0, out_r_raw_stand_eff9, 0)
    return alpha_eff


@njit(nogil=True, cache=True)
def pseudo_huber_residual(z: float, delta: float) -> float:
    """Strictly convex Pseudo-Huber residual matching 0.5*r^2 = delta^2*(sqrt(1+(z/delta)^2)-1).

    Matches r(z) = z (r'(0) = 1) at small |z| without cancellation and grows as sqrt(2*delta*|z|)
    for large |z| (linear loss tail, Card-6 Part A).
    """
    u = z / delta
    u2 = u * u
    if u2 < 1e-12:
        return z
    mag = delta * math.sqrt(2.0 * u2 / (math.sqrt(1.0 + u2) + 1.0))
    return mag if z >= 0.0 else -mag


@njit(nogil=True, cache=True)
def student_t1_residual(z: float, delta: float) -> float:
    """1-DoF Student-t(nu=1)/Cauchy prior residual 0.5*r^2 = 0.5*delta^2*ln(1+(z/delta)^2) (UCS:299-305)."""
    u = z / delta
    u2 = u * u
    if u2 < 1e-12:
        return z
    mag = delta * math.sqrt(math.log1p(u2))
    return mag if z >= 0.0 else -mag


@njit(nogil=True, cache=True)
def softplus(x: float, beta: float) -> float:
    z = beta * x
    if z > 20.0:
        return z / beta
    if z < -30.0:
        return 0.0
    return math.log1p(math.exp(z)) / beta


@njit(nogil=True, cache=True)
def sigmoid(x: float) -> float:
    if x >= 20.0:
        return 1.0
    if x <= -20.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


# ---------------------------------------------------------------------------
# O(M) Thomas Tridiagonal VarPro foot-anchor elimination (UCS:582-674)
# ---------------------------------------------------------------------------

class TridiagVarPro(NamedTuple):
    """Numba-compatible pre-factored Thomas tridiagonal solver for foot-anchor XZ elimination."""

    m: int
    lam: np.ndarray
    sqrt_lam: np.ndarray
    kap: np.ndarray
    sqrt_kap: np.ndarray
    off: np.ndarray
    inv_d: np.ndarray
    cp: np.ndarray


@njit(nogil=True, cache=True)
def tridiag_varpro_factor(lam_in: np.ndarray, kap_in: np.ndarray) -> TridiagVarPro:
    m = lam_in.size
    lam = np.empty(m, np.float64)
    sqrt_lam = np.empty(m, np.float64)
    for i in range(m):
        v = np.float64(lam_in[i])
        lam[i] = v if v > 0.0 else 0.0
        sqrt_lam[i] = math.sqrt(lam[i])
    kap_len = m - 1 if m > 1 else 0
    kap = np.empty(kap_len, np.float64)
    sqrt_kap = np.empty(kap_len, np.float64)
    for i in range(kap_len):
        v = np.float64(kap_in[i])
        kap[i] = v if v > 1e-9 else 1e-9
        sqrt_kap[i] = math.sqrt(kap[i])
    if m <= 1:
        inv_d = np.ones(m, np.float64)
        empty0 = np.empty(0, np.float64)
        return TridiagVarPro(m, lam, sqrt_lam, kap, sqrt_kap, empty0, inv_d, empty0)
    d = np.empty(m, np.float64)
    for i in range(m):
        d[i] = lam[i] + 1e-9
    for i in range(m - 1):
        d[i] += kap[i]
        d[i + 1] += kap[i]
    off = np.empty(m - 1, np.float64)
    for i in range(m - 1):
        off[i] = -kap[i]
    inv_d = np.empty(m, np.float64)
    cp = np.empty(m - 1, np.float64)
    inv_d[0] = 1.0 / d[0]
    cp[0] = off[0] * inv_d[0]
    for i in range(1, m):
        denom = d[i] - off[i - 1] * cp[i - 1]
        inv_d[i] = 1.0 / (denom if denom > 1e-12 else 1e-12)
        if i < m - 1:
            cp[i] = off[i] * inv_d[i]
    return TridiagVarPro(m, lam, sqrt_lam, kap, sqrt_kap, off, inv_d, cp)


@njit(nogil=True, cache=True)
def tridiag_varpro_solve_xz(
    vp: TridiagVarPro,
    px: np.ndarray,
    pz: np.ndarray,
    cx_out: np.ndarray,
    cz_out: np.ndarray,
    yx_work: np.ndarray,
    yz_work: np.ndarray,
) -> None:
    m = vp.m
    if m <= 0:
        return
    if m == 1:
        cx_out[0] = px[0]
        cz_out[0] = pz[0]
        return
    yx_work[0] = vp.lam[0] * px[0] * vp.inv_d[0]
    yz_work[0] = vp.lam[0] * pz[0] * vp.inv_d[0]
    for i in range(1, m):
        o = vp.off[i - 1]
        inv_di = vp.inv_d[i]
        yx_work[i] = (vp.lam[i] * px[i] - o * yx_work[i - 1]) * inv_di
        yz_work[i] = (vp.lam[i] * pz[i] - o * yz_work[i - 1]) * inv_di
    cx_out[m - 1] = yx_work[m - 1]
    cz_out[m - 1] = yz_work[m - 1]
    for i in range(m - 2, -1, -1):
        cpi = vp.cp[i]
        cx_out[i] = yx_work[i] - cpi * cx_out[i + 1]
        cz_out[i] = yz_work[i] - cpi * cz_out[i + 1]


@njit(nogil=True, cache=True)
def tridiag_varpro_eval_cost_xz(
    vp: TridiagVarPro,
    px: np.ndarray,
    pz: np.ndarray,
    cx: np.ndarray,
    cz: np.ndarray,
    yx: np.ndarray,
    yz: np.ndarray,
) -> float:
    m = vp.m
    if m <= 0:
        return 0.0
    tridiag_varpro_solve_xz(vp, px, pz, cx, cz, yx, yz)
    cost = 0.0
    tot_w = 1e-9
    for i in range(m):
        dx = px[i] - cx[i]
        dz = pz[i] - cz[i]
        li = vp.lam[i]
        cost += li * (dx * dx + dz * dz)
        tot_w += li
    for i in range(m - 1):
        dx = cx[i + 1] - cx[i]
        dz = cz[i + 1] - cz[i]
        cost += vp.kap[i] * (dx * dx + dz * dz)
    return cost / tot_w


# ---------------------------------------------------------------------------
# Fallback result helper (UCS:12023-12090)
# ---------------------------------------------------------------------------

def build_fallback_result(config: SolveConfig, k_slots: int, msg: str) -> SolveResult:
    """Build an honest unsolved fallback SolveResult matching Kotlin buildFallbackResult()."""
    init_b = np.asarray(config.initial_bone_lengths_m, dtype=np.float64).ravel()
    bones = np.full(NUM_BONES, 0.1, dtype=np.float64)
    n_copy = min(NUM_BONES, init_b.size)
    if n_copy > 0:
        bones[:n_copy] = init_b[:n_copy]
    eye = float(
        bones[BONE_NECK]
        + bones[BONE_UPPER_CHEST]
        + bones[BONE_CHEST]
        + bones[BONE_WAIST]
        + bones[BONE_HIP]
        + bones[BONE_UPPER_LEG]
        + bones[BONE_LOWER_LEG]
    )
    q_id = np.zeros((MAX_BODY_SLOTS, 4), dtype=np.float64)
    q_id[:, 0] = 1.0
    r_id = np.zeros((MAX_BODY_SLOTS, 9), dtype=np.float64)
    r_id[:, 0] = 1.0
    r_id[:, 4] = 1.0
    r_id[:, 8] = 1.0
    raw_for_can = np.array(
        [i if i < k_slots else -1 for i in range(MAX_BODY_SLOTS)],
        dtype=np.int32,
    )
    return SolveResult(
        solved=False,
        message=msg,
        bone_lengths_m=bones,
        bone_sigma_m=np.full(NUM_BONES, 0.10, dtype=np.float64),
        bone_gamma=np.zeros(NUM_BONES, dtype=np.float64),
        eye_height_m=eye,
        eye_height_sigma_m=0.25,
        eye_height_gamma=0.0,
        estimated_full_height_m=eye / EYE_TO_FULL_RATIO,
        hmd_stand_y_m=eye,
        y_floor_m=float(config.y_floor_hint_m),
        y_floor_sigma_m=0.70,
        z_floor=0.0,
        floor_mismatch_detected=False,
        foot_slide_old_cm=0.0,
        foot_slide_new_cm=0.0,
        floor_branch="fallback",
        w6t=0.70,
        stand_locked=False,
        stand_ref_idx=0,
        world_yaw_stand_rad=0.0,
        q_raw_stand_eff=q_id,
        r_sensor_to_bone=r_id,
        alpha_rad=np.zeros(MAX_BODY_SLOTS, dtype=np.float64),
        phi_world_rad=np.zeros(MAX_BODY_SLOTS, dtype=np.float64),
        stance_dy_rad=np.zeros(MAX_BODY_SLOTS, dtype=np.float64),
        slouch_xz_rad=np.zeros(MAX_BODY_SLOTS * 2, dtype=np.float64),
        end_drift_rad=np.zeros(MAX_BODY_SLOTS, dtype=np.float64),
        mount_sigma_deg=np.full(MAX_BODY_SLOTS, 180.0, dtype=np.float64),
        mount_gamma=np.zeros(MAX_BODY_SLOTS, dtype=np.float64),
        mount_confident=np.zeros(MAX_BODY_SLOTS, dtype=bool),
        connected=np.zeros(MAX_BODY_SLOTS, dtype=bool),
        peak_tilt_deg=np.zeros(MAX_BODY_SLOTS, dtype=np.float64),
        planarity=np.zeros(MAX_BODY_SLOTS, dtype=np.float64),
        mermaid_refined=False,
        mermaid_delta_deg=np.zeros(MAX_BODY_SLOTS, dtype=np.float64),
        walk_fwd_samples=0,
        arms_solved=False,
        arm_frames=0,
        arm_rms_cm=0.0,
        arm_summary="No arm data",
        head_turn_frames=0,
        squat_bend_frames=0,
        strap_warm_start=None,
        strap_gamma=np.zeros(TOTAL_EDGE_SLOTS, dtype=np.float64),
        accel_polarity_o24_idx=np.zeros(MAX_BODY_SLOTS, dtype=np.int32),
        accel_polarity_quarantined_mask=0,
        accel_polarity_faults=[],
        predicted_slots=np.arange(max(0, int(k_slots)), dtype=np.int32),
        swap_candidates=[],
        swap_snr_lr=0.0,
        swap_lr_confident=False,
        swap_bayes_log_factor=0.0,
        chi2_per_dof=0.0,
        lm_iterations=0,
        raw_floor_offset_m=0.0,
        raw_slot_for_canonical=raw_for_can,
    )
