"""SHARK IK, heading recovery, mounting, calibration, and manager modules (lazy)."""
from __future__ import annotations
import importlib
from typing import Any

_SUBMODULES = frozenset((
    "analytical_smooth_spine", "auto_heading_recovery", "bg_reference_estimator", "blind_tracker_auto_id",
    "calib_first_time_setup", "calib_mounting", "calib_proportions", "high_disturbance_filter",
    "hmd_recenter_guard", "ik_capture_buffer", "ik_heading_manager", "ik_math", "live_swap_monitor",
    "online_mounting", "otpe", "seated_lying_drift", "session_shift_detector", "tiny_ori", "tracker_accel_polarity",
))
_MOD_EXPORTS: dict[str, tuple[str, ...]] = {
    "ik_math": ("DEG_TO_RAD", "RAD_TO_DEG", "wrap_rad", "is_finite_xyz", "is_finite_quat", "hmd_yaw_rad", "hmd_yaw_rad_from_mat3", "vertical_yaw_rad_from_mat3", "safe_so3_log_vec", "svd_2x2_scatter", "huber_2d_yaw_align", "cyclic_jacobi_symmetric", "project_to_so3", "solve_spd_cholesky", "invert_spd_diag_from_cholesky", "zp_filtfilt_exact", "zp_filtfilt_quat", "central_diff1_non_uniform", "central_diff2_non_uniform", "zp_svf4_and_accel"),
    "ik_capture_buffer": ("HandFallbackCache", "IkCaptureBuffer", "IkSkeletonCaptureHelper", "resolve_controller_tracker", "resolve_fallback_controller"),
    "analytical_smooth_spine": ("AnalyticalSmoothSpine", "FloorDamper", "Sig28"),
    "auto_heading_recovery": ("AutoHeadingRecovery", "ControlTarget", "CouplingState", "FusedHeadingResult", "HeadingSnapshot"),
    "bg_reference_estimator": ("BackgroundReferenceEstimator", "BackgroundReferenceResult", "BackgroundReferenceSnapshot", "CooperativePacer", "DiagSummary", "ResetType"),
    "blind_tracker_auto_id": ("AutoIdResult", "BlindTrackerAutoId", "BoneTier", "EvalWorkspace", "SwapAlert", "SwapCandidate", "SwapEvalResult", "Topology"),
    "calib_first_time_setup": ("FirstTimeSetupCalibrator", "FirstTimeSetupView", "SetupResult", "SetupSnapshot", "SetupState", "SetupSummaryView", "UnassignedMappingView"),
    "calib_mounting": ("ContinuousMountingCalibrator", "MountingResult", "MountingSnapshot", "SolveOutcome", "TrackerMountStatus"),
    "calib_proportions": ("CalibrationProposal", "CalibratorSnapshot", "CaptureState", "DetectorResult", "OffsetDiff", "PhysicsProportionsCalibrator", "ProportionsStatus"),
    "high_disturbance_filter": ("HighDisturbanceTrackerFilter",),
    "hmd_recenter_guard": ("HmdRecenterGuard",),
    "ik_heading_manager": ("IkDefaults", "IkHeadingConfig", "IkHeadingConfigManager", "IkHeadingManager", "IkStatusSnapshot"),
    "live_swap_monitor": ("LiveSwapMonitor", "LiveSwapSnapshot"),
    "online_mounting": ("OnlineMountingEstimator", "OnlineMountingSnapshot"),
    "otpe": ("EdgeDef", "EdgeSnapshot", "EdgeStatusSnapshot", "OnlineTrackerPositionEstimator", "StrapSnapshot"),
    "seated_lying_drift": ("SeatedDriftTelemetry", "SeatedLyingDriftEstimator"),
    "session_shift_detector": ("SessionShiftDetector", "ShiftSnapshot"),
    "tiny_ori": ("AutoHeadingOriKotlinNet", "InferenceResult", "resolve_weights_path"),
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
