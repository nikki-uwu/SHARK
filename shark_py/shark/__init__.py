"""SHARK IK, heading recovery, mounting, calibration, and manager modules (lazy)."""
from __future__ import annotations
import importlib
from typing import Any

_SUBMODULES = frozenset((
    "analytical_smooth_spine", "arm_acquisition", "auto_heading_recovery", "bg_reference_estimator", "blind_tracker_auto_id",
    "calib_first_time_setup", "calib_mounting", "calib_proportions", "calib_unified", "calib_unified_map",
    "calib_unified_map_kernels", "calib_unified_s012", "calib_unified_s012_kernels", "calib_unified_types",
    "high_disturbance_filter", "hmd_recenter_guard",
    "ik_capture_buffer", "ik_heading_manager", "ik_math", "live_swap_monitor", "online_mounting",
    "otpe", "seated_lying_drift", "session_shift_detector", "tracker_accel_polarity",
))
_MOD_EXPORTS: dict[str, tuple[str, ...]] = {
    "ik_math": (
        "DEG_TO_RAD", "RAD_TO_DEG", "wrap_deg", "wrap_rad", "is_finite_xyz", "is_finite_quat",
        "quat_to_mat3_wxyz", "mat3_to_quat_wxyz", "hmd_yaw_rad", "hmd_yaw_rad_from_mat3",
        "vertical_yaw_rad_from_mat3", "vertical_yaw_deg_from_mat3", "safe_so3_log_vec",
        "svd_2x2_scatter", "huber_2d_yaw_align", "cyclic_jacobi_symmetric", "project_to_so3",
        "solve_from_cholesky_in_place", "solve_spd_cholesky", "invert_spd_diag_from_cholesky",
        "zp_filtfilt_exact", "zp_filtfilt_quat", "zp_filtfilt_quat_with_scratch",
        "central_diff1_non_uniform", "central_diff2_non_uniform", "zp_svf4_and_accel",
        "sort_in_place", "percentile_sorted", "median_in_place", "median_small",
        "so3_exp", "so3_log", "rot_y_mat3", "swing_twist_yxz",
        "mat3_mul", "mat3_mul_trans_a", "mat3_mul_trans_b", "mat3_mul_vec", "mat3_mul_trans_vec",
        "O24_COUNT", "O24_IDX_IDENTITY", "O24_IDX_RX180", "O24_IDX_RY180", "O24_IDX_RZ180",
        "OCTAHEDRAL_O24_MATS", "OCTAHEDRAL_O24_MATS_FLAT", "OCTAHEDRAL_O24_LABELS",
        "IKMATH_O24_TO_IKDEFAULTS_O24", "IKDEFAULTS_O24_TO_IKMATH_O24",
        "ik_math_o24_to_ik_defaults_o24", "ik_defaults_o24_to_ik_math_o24",
    ),
    "calib_unified": (
        "UnifiedCalibrationSolver", "solve_unified_calibration",
    ),
    "calib_unified_types": (
        "AccelPolarityFault", "ArmCoresetData", "CaptureInput", "PreprocessedCapture",
        "SolveConfig", "SolveResult", "Stage0PolarityResult", "Stage1AnchorResult",
        "Stage1AzimuthResult", "Stage1RoleResult", "Stage2CoresetResult", "StandAnchorInput",
        "TridiagVarPro", "compute_stand_canonical_mount", "pseudo_huber_residual",
        "student_t1_residual", "wxyz_to_xyzw", "xyzw_to_wxyz",
    ),
    "ik_capture_buffer": ("HandFallbackCache", "IkCaptureBuffer", "IkSkeletonCaptureHelper", "resolve_controller_tracker", "resolve_fallback_controller"),
    "analytical_smooth_spine": ("AnalyticalSmoothSpine", "FloorDamper", "Sig28"),
    "auto_heading_recovery": ("AutoHeadingRecovery", "ControlTarget", "CouplingState", "FusedHeadingResult", "HeadingSnapshot"),
    "bg_reference_estimator": ("BackgroundReferenceEstimator", "BackgroundReferenceResult", "BackgroundReferenceSnapshot", "CooperativePacer", "DiagSummary", "ResetType"),
    "blind_tracker_auto_id": ("AutoIdResult", "BlindTrackerAutoId", "BoneTier", "EvalWorkspace", "SwapAlert", "SwapCandidate", "SwapEvalResult", "Topology"),
    "calib_first_time_setup": ("FirstTimeSetupCalibrator", "FirstTimeSetupView", "SetupResult", "SetupSnapshot", "SetupState", "SetupSummaryView", "UnassignedMappingView"),
    "calib_mounting": ("ContinuousMountingCalibrator", "FootMountOutcome", "MountingResult", "MountingSnapshot", "SolveOutcome", "TrackerMountStatus"),
    "calib_proportions": ("AccelPolarityDiagnostic", "CalibrationProposal", "CalibratorSnapshot", "CaptureState", "DetectorResult", "OffsetDiff", "PhysicsProportionsCalibrator", "ProportionsStatus"),
    "high_disturbance_filter": ("HighDisturbanceTrackerFilter",),
    "hmd_recenter_guard": ("HmdRecenterGuard",),
    "ik_heading_manager": ("IkDefaults", "IkHeadingConfig", "IkHeadingConfigManager", "IkHeadingManager", "IkStatusSnapshot"),
    "live_swap_monitor": ("LiveSwapMonitor", "LiveSwapSnapshot"),
    "online_mounting": ("OnlineMountingEstimator", "OnlineMountingSnapshot"),
    "otpe": ("EdgeDef", "EdgeSnapshot", "EdgeStatusSnapshot", "OnlineTrackerPositionEstimator", "StrapSnapshot"),
    "seated_lying_drift": ("SeatedDriftTelemetry", "SeatedLyingDriftEstimator"),
    "session_shift_detector": ("SessionShiftDetector", "ShiftSnapshot"),
    "tracker_accel_polarity": ("AccelPolaritySlotStatus", "AccelPolaritySnapshot", "TrackerAccelPolarityMonitor"),
}
_ALIASES = {"HmdRecenterEvent": ("hmd_recenter_guard", "Event")}
_EXPORT_MAP = {s: m for m, syms in _MOD_EXPORTS.items() for s in syms}
__all__ = sorted([*_SUBMODULES, *_EXPORT_MAP, *_ALIASES])

def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__); globals()[name] = mod; return mod
    if name in _ALIASES:
        m, a = _ALIASES[name]; val = getattr(importlib.import_module(f".{m}", __name__), a); globals()[name] = val; return val
    if (mod_name := _EXPORT_MAP.get(name)) is not None:
        val = getattr(importlib.import_module(f".{mod_name}", __name__), name); globals()[name] = val; return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

def __dir__() -> list[str]: return sorted(set(globals()) | set(__all__))
