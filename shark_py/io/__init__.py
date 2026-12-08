"""High-rate SLIMEHR1/SLIMELV2 binary I/O, replay runners, and calib-eval harness (lazy)."""
from __future__ import annotations
import importlib
from typing import Any

_SUBMODULES = frozenset(("calib_eval", "replay_runner", "slimebin_feeder"))
_MOD_EXPORTS: dict[str, tuple[str, ...]] = {
    "calib_eval": ("CALIB_SLICE_SPECS", "CLEAN_REPEATABILITY_KEYS", "CONTINUOUS_MOUNT_ARM_SPECS", "DEFAULT_HEIGHT_M", "SYNTH_BONE_ERR_KEYS", "SYNTH_FLOOR_SHIFTS_M", "SYNTH_STATURES_M", "CalibRig", "CalibSliceSpec", "ContinuousMountArmSpec", "create_calib_rig", "default_worker_count", "eval_continuous_mount_120851", "eval_continuous_mount_with_hands", "eval_first_time_setup_044516", "eval_mount_yaw_err_deg", "evaluate_post_apply_on_real_skeleton", "extract_ground_truth_r_mount", "make_calib_tracker", "measure_slice_standing_hmd_cm", "raw_default_offsets", "run_calib_eval", "run_real_calib_slice", "run_rss_leak_check", "run_synth_stature_and_floor_case", "scale_offsets_map", "stream_calib_slice", "summarize_double_list", "verify_no_zombie_children"),
    "replay_runner": ("EtalonReplayConfig", "RefSeededReplayConfig", "ReplayIkHeadingManager", "StageProfile", "run_batch_replays", "run_etalon_replay", "run_ref_seeded_replay"),
    "slimebin_feeder": ("HR_FLAG_HMD_CONN", "HR_FLAG_IMU_CONN_BASE", "HR_FLAG_L_HAND_CONN", "HR_FLAG_PAUSE_TRACKING", "HR_FLAG_R_HAND_CONN", "IMU_NAMES", "N_IMU", "SLOTS_6T", "SLOTS_9T", "SlimeHr1Header", "SlimeLv2Dump", "SlimeLv2Header", "SlimeLv2Writer", "SlimebinFeeder", "SlimebinPrescan", "SlimebinRecording", "load_slimebin", "read_slimelv2", "write_slimelv2"),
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
