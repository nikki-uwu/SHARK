"""SlimeVR Stage-1 flat SoA math, tracker, skeleton, StayAligned, and LegTweaks (lazy)."""
from __future__ import annotations
import importlib
from typing import Any

_SUBMODULES = frozenset(("bone", "human_skeleton", "leg_tweaks", "math_quat", "stay_aligned", "tracker"))
_MOD_EXPORTS: dict[str, tuple[str, ...]] = {
    "math_quat": ("DEG_TO_RAD", "EPS", "EPSILON", "ETA_HALF_PI", "F32_EPS", "FLOAT_EPSILON", "FTZ", "HALF_PI", "IDENTITY", "RAD_TO_DEG", "TWO_PI", "EulerOrder", "Quaternion", "Vector3", "clamp", "f32", "hmd_yaw_rad", "mat3_to_euler_s", "mat3_to_q", "mat3_to_q_s", "q_from_euler_s", "qangle_r_s", "qconj", "qconj_s", "qfrom_rotvec_s", "qfrom_to_s", "qinterp_r", "qinterp_r_s", "qinv", "qinv_s", "qlerp_r_s", "qmul", "qmul_s", "qnorm", "qnorm_s", "qpow_s", "qproject_s", "qrot", "qrot_s", "qrot_y_s", "qto_mat3", "qto_mat3_s", "qto_rotvec_s", "qtwin_nearest_s", "vertical_yaw_rad", "wrap_deg", "wrap_rad"),
    "bone": ("N_BONES", "CTYPE_COMPLETE", "CTYPE_TWIST_SWING", "CTYPE_HINGE", "CTYPE_LOOSE_HINGE", "ConstraintType", "BodyPart", "BoneType", "BONE_BODY_PART", "BONE_IS_UPPER_CHEST", "SPINE_LOWER_BONES_12", "LEFT_FINGER_BONES_15", "RIGHT_FINGER_BONES_15", "make_cparams", "build_default_constraints", "build_topology", "fk_update_njit", "fk_constraints_njit", "set_bone_rot_njit", "set_bone_rot_raw_njit"),
    "tracker": ("SLOT_HIP", "SLOT_WAIST", "SLOT_CHEST", "SLOT_L_TH", "SLOT_R_TH", "SLOT_L_SH", "SLOT_R_SH", "SLOT_L_UA", "SLOT_R_UA", "IMU_SLOTS", "NUM_IMUS", "NUM_EDGES", "EDGE_HIP_CHEST_DIRECT", "TOTAL_EDGE_SLOTS", "SPINE_OUT_DIM", "O24_COUNT", "O24_PERM", "O24_SIGN", "ALL_BODY_PARTS_BUT_FINGERS", "ALL_BODY_PARTS_BUT_FINGERS_AND_FEET", "FEET_BODY_PARTS", "ArmsResetModes", "TrackerDataType", "TrackerStatus", "TrackerPosition", "TRACKER_POS_BODY_PART", "apply_o24_vec3", "Tracker", "get_tracker_for_skeleton", "get_non_internal_non_imu_tracker", "get_first_available_tracker"),
    "human_skeleton": ("OFFSET_DEFAULTS", "OFFSET_KEYS", "TOGGLE_DEFAULTS", "TOGGLE_KEYS", "VALUE_DEFAULTS", "VALUE_KEYS", "SkeletonConfigOffsets", "SkeletonConfigToggles", "SkeletonConfigValues", "OFFSET_BY_KEY", "TOGGLE_BY_KEY", "VALUE_BY_KEY", "HumanSkeleton", "compute_all_node_offsets_njit"),
    "stay_aligned": ("RelaxedPoseConfig", "StayAligned", "StayAlignedConfig", "StayAlignedRelaxedPoseConfig", "StayAlignedTrackerState", "get_downstream_yaw_rad_for_tracker", "is_tracker_controlled_by_shark", "is_tracker_controlled_by_shark_operational", "stay_aligned_adjust_tick", "step_stay_aligned_for_skeleton", "stepStayAlignedForSkeleton"),
    "leg_tweaks": ("LegTweaks", "LegTweaksConfig", "leg_tweaks_pre_update", "leg_tweaks_solve_lower_body", "leg_tweaks_tweak_legs"),
}
_EXPORT_MAP = {s: m for m, syms in _MOD_EXPORTS.items() for s in syms}
__all__ = sorted([*_SUBMODULES, *_EXPORT_MAP])

def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__); globals()[name] = mod; return mod
    if (mod_name := _EXPORT_MAP.get(name)) is not None:
        val = getattr(importlib.import_module(f".{mod_name}", __name__), name); globals()[name] = val; return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

def __dir__() -> list[str]: return sorted(set(globals()) | set(__all__))
