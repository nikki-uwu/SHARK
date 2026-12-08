"""Public facade for the Wave 3 Unified SysID Calibration Solver.

1-to-1 orchestration mirror of SlimeVR-Server UnifiedCalibrationSolver.kt (solve(), L12092-12284):
  Stage 0A -> 0B (O_24 polarity) -> 1A (Stand anchor) -> 1B (Role verification) ->
  Stage 2 (Pose-space FPS coresets) -> 1C (Global S^1 azimuth search) -> release stream ->
  Wrist target resolution -> Stage 3A/3B (Lie-group MAP BA) -> Stage 4 (Huber-White Laplace,
  Z_2 subtree ambiguity check, exogenous floor tie-in, SO(3) mount bridge, strap warm-start).
"""
from __future__ import annotations

import numpy as np

from shark_py.shark.calib_unified_map import (
    build_empty_strap_fit_report,
    run_stages_3_to_4_from_s012,
    run_stages_3_to_4_from_s012_with_strap_fit,
)
from shark_py.shark.calib_unified_s012 import run_stages_0_to_2
from shark_py.shark.calib_unified_types import (
    BONE_CHEST,
    BONE_HEAD,
    BONE_HIP,
    BONE_HIPS_WIDTH,
    BONE_LOWER_ARM,
    BONE_LOWER_LEG,
    BONE_NECK,
    BONE_SHOULDERS_DISTANCE,
    BONE_SHOULDERS_WIDTH,
    BONE_UPPER_ARM,
    BONE_UPPER_CHEST,
    BONE_UPPER_LEG,
    BONE_WAIST,
    DEFAULT_BONES13_M,
    EYE_TO_FULL_RATIO,
    MAX_BODY_SLOTS,
    NUM_BONES,
    NUM_CORE_SLOTS,
    R_AX_CTRL,
    R_RAD_CTRL,
    SLOT_CHEST,
    SLOT_HIP,
    SLOT_HMD,
    SLOT_L_FOOT,
    SLOT_L_FT,
    SLOT_L_SH,
    SLOT_L_TH,
    SLOT_L_UA,
    SLOT_NAMES,
    SLOT_R_FOOT,
    SLOT_R_FT,
    SLOT_R_SH,
    SLOT_R_TH,
    SLOT_R_UA,
    SLOT_WAIST,
    TOTAL_EDGE_SLOTS,
    AccelPolarityFault,
    CaptureInput,
    SolveConfig,
    SolveResult,
    StandAnchorInput,
    StrapFitCode,
    StrapPriorFitReport,
    build_fallback_result,
    compute_stand_canonical_mount,
)


def solve_unified_calibration_with_strap_fit(
    cap: CaptureInput,
    cfg: SolveConfig | None = None,
    *,
    prior_u_in_bnew: np.ndarray | dict[str, np.ndarray] | None = None,
    prior_valid_mask: int = 0,
    prior_r_right_old: np.ndarray | None = None,
    prior_has_mnt: np.ndarray | None = None,
) -> tuple[SolveResult, StrapPriorFitReport]:
    """Run Stages 0A-4 and evaluate dispersion-calibrated Rao-score saved-strap fit verification."""
    eff_cfg = (
        SolveConfig(
            fixed_bone_lengths=False,
            initial_bone_lengths_m=DEFAULT_BONES13_M.copy(),
        )
        if cfg is None
        else cfg
    )
    if int(cap.n_frames) < 8 or int(cap.k_slots) <= 0:
        return (
            build_fallback_result(
                eff_cfg,
                int(cap.k_slots),
                "Capture too short or no connected body trackers",
            ),
            build_empty_strap_fit_report(),
        )
    s012 = run_stages_0_to_2(cap, eff_cfg, release_proc=True)
    if s012 is None:
        return (
            build_fallback_result(
                eff_cfg,
                int(cap.k_slots),
                "Capture too short or no connected body trackers",
            ),
            build_empty_strap_fit_report(),
        )
    return run_stages_3_to_4_from_s012_with_strap_fit(
        cap,
        eff_cfg,
        s012,
        prior_u_in_bnew=prior_u_in_bnew,
        prior_valid_mask=prior_valid_mask,
        prior_r_right_old=prior_r_right_old,
        prior_has_mnt=prior_has_mnt,
    )


def solve_unified_calibration(
    cap: CaptureInput,
    cfg: SolveConfig | None = None,
) -> SolveResult:
    """Run the complete Wave 3 Unified SysID pipeline (Stages 0A through 4).

    Releases full-length Stage 0/1/2 preprocessed arrays immediately after Stage 1C to keep
    peak heap bounded on 5-minute (60k-frame) captures.
    """
    return solve_unified_calibration_with_strap_fit(cap, cfg)[0]


class UnifiedCalibrationSolver:
    """Namespace facade mirroring Kotlin `object UnifiedCalibrationSolver`."""

    NUM_BONES = NUM_BONES
    BONE_HEAD = BONE_HEAD
    BONE_NECK = BONE_NECK
    BONE_UPPER_CHEST = BONE_UPPER_CHEST
    BONE_CHEST = BONE_CHEST
    BONE_WAIST = BONE_WAIST
    BONE_HIP = BONE_HIP
    BONE_UPPER_LEG = BONE_UPPER_LEG
    BONE_LOWER_LEG = BONE_LOWER_LEG
    BONE_HIPS_WIDTH = BONE_HIPS_WIDTH
    BONE_SHOULDERS_WIDTH = BONE_SHOULDERS_WIDTH
    BONE_SHOULDERS_DISTANCE = BONE_SHOULDERS_DISTANCE
    BONE_UPPER_ARM = BONE_UPPER_ARM
    BONE_LOWER_ARM = BONE_LOWER_ARM

    MAX_BODY_SLOTS = MAX_BODY_SLOTS
    NUM_CORE_SLOTS = NUM_CORE_SLOTS
    TOTAL_EDGE_SLOTS = TOTAL_EDGE_SLOTS
    SLOT_HMD = SLOT_HMD
    SLOT_HIP = SLOT_HIP
    SLOT_WAIST = SLOT_WAIST
    SLOT_CHEST = SLOT_CHEST
    SLOT_L_TH = SLOT_L_TH
    SLOT_R_TH = SLOT_R_TH
    SLOT_L_SH = SLOT_L_SH
    SLOT_R_SH = SLOT_R_SH
    SLOT_L_UA = SLOT_L_UA
    SLOT_R_UA = SLOT_R_UA
    SLOT_L_FT = SLOT_L_FT
    SLOT_R_FT = SLOT_R_FT
    SLOT_L_FOOT = SLOT_L_FOOT
    SLOT_R_FOOT = SLOT_R_FOOT
    SLOT_NAMES = SLOT_NAMES

    R_AX_CTRL = R_AX_CTRL
    R_RAD_CTRL = R_RAD_CTRL
    EYE_TO_FULL_RATIO = EYE_TO_FULL_RATIO

    AccelPolarityFault = AccelPolarityFault
    StandAnchorInput = StandAnchorInput
    CaptureInput = CaptureInput
    SolveConfig = SolveConfig
    SolveResult = SolveResult
    StrapFitCode = StrapFitCode
    StrapPriorFitReport = StrapPriorFitReport

    compute_stand_canonical_mount = staticmethod(compute_stand_canonical_mount)
    computeStandCanonicalMount = staticmethod(compute_stand_canonical_mount)

    @staticmethod
    def solve_with_strap_fit(
        cap: CaptureInput,
        cfg: SolveConfig | None = None,
        *,
        prior_u_in_bnew: np.ndarray | dict[str, np.ndarray] | None = None,
        prior_valid_mask: int = 0,
        prior_r_right_old: np.ndarray | None = None,
        prior_has_mnt: np.ndarray | None = None,
    ) -> tuple[SolveResult, StrapPriorFitReport]:
        """Solve unified calibration and evaluate dispersion-calibrated Rao-score strap fit report."""
        return solve_unified_calibration_with_strap_fit(
            cap,
            cfg,
            prior_u_in_bnew=prior_u_in_bnew,
            prior_valid_mask=prior_valid_mask,
            prior_r_right_old=prior_r_right_old,
            prior_has_mnt=prior_has_mnt,
        )

    @staticmethod
    def solve(cap: CaptureInput, cfg: SolveConfig | None = None) -> SolveResult:
        """Solve unified proportions, SO(3) mounting, floor offset, drift, roles, and strap warm-start."""
        return UnifiedCalibrationSolver.solve_with_strap_fit(cap, cfg)[0]


__all__ = [
    "AccelPolarityFault",
    "BONE_CHEST",
    "BONE_HEAD",
    "BONE_HIP",
    "BONE_HIPS_WIDTH",
    "BONE_LOWER_ARM",
    "BONE_LOWER_LEG",
    "BONE_NECK",
    "BONE_SHOULDERS_DISTANCE",
    "BONE_SHOULDERS_WIDTH",
    "BONE_UPPER_ARM",
    "BONE_UPPER_CHEST",
    "BONE_UPPER_LEG",
    "BONE_WAIST",
    "CaptureInput",
    "EYE_TO_FULL_RATIO",
    "MAX_BODY_SLOTS",
    "NUM_BONES",
    "NUM_CORE_SLOTS",
    "R_AX_CTRL",
    "R_RAD_CTRL",
    "SLOT_CHEST",
    "SLOT_HIP",
    "SLOT_HMD",
    "SLOT_L_FOOT",
    "SLOT_L_FT",
    "SLOT_L_SH",
    "SLOT_L_TH",
    "SLOT_L_UA",
    "SLOT_NAMES",
    "SLOT_R_FOOT",
    "SLOT_R_FT",
    "SLOT_R_SH",
    "SLOT_R_TH",
    "SLOT_R_UA",
    "SLOT_WAIST",
    "SolveConfig",
    "SolveResult",
    "StandAnchorInput",
    "StrapFitCode",
    "StrapPriorFitReport",
    "TOTAL_EDGE_SLOTS",
    "UnifiedCalibrationSolver",
    "compute_stand_canonical_mount",
    "solve_unified_calibration",
    "solve_unified_calibration_with_strap_fit",
]
