"""SHARK canonical Python reference package (lazy exports, zero eager torch)."""
from __future__ import annotations
import importlib
import os as _os
import sys as _sys
from typing import Any

_DEFAULT_NUMBA_LOCATORS = (
    "shark_py.numba_cache.SharkTransitiveCacheLocator,"
    "UserProvidedCacheLocator,"
    "InTreeCacheLocator"
)
_os.environ.setdefault("NUMBA_CACHE_LOCATOR_CLASSES", _DEFAULT_NUMBA_LOCATORS)
# Handle rare case where caller imported numba before shark_py (e.g. direct pytest file run)
_nb_cfg = _sys.modules.get("numba.core.config")
if _nb_cfg is not None and not getattr(_nb_cfg, "CACHE_LOCATOR_CLASSES", ""):
    _nb_cfg.CACHE_LOCATOR_CLASSES = _os.environ["NUMBA_CACHE_LOCATOR_CLASSES"]

__version__ = "0.1.0"
_SUBMODULES = frozenset(("cli", "io", "numba_build", "numba_cache", "shark", "slimevr"))
_MOD_EXPORTS: dict[str, tuple[str, ...]] = {
    "cli": ("verify_clean",),
    "io": ("EtalonReplayConfig", "RefSeededReplayConfig", "ReplayIkHeadingManager", "StageProfile", "load_slimebin", "read_slimelv2", "run_batch_replays", "run_calib_eval", "run_etalon_replay", "run_ref_seeded_replay", "write_slimelv2"),
    "shark": ("AnalyticalSmoothSpine", "AutoHeadingOriKotlinNet", "AutoHeadingRecovery", "BackgroundReferenceEstimator", "BlindTrackerAutoId", "ContinuousMountingCalibrator", "FirstTimeSetupCalibrator", "HighDisturbanceTrackerFilter", "HmdRecenterGuard", "IkCaptureBuffer", "IkDefaults", "IkHeadingConfig", "IkHeadingConfigManager", "IkHeadingManager", "LiveSwapMonitor", "OnlineMountingEstimator", "OnlineTrackerPositionEstimator", "PhysicsProportionsCalibrator", "SeatedLyingDriftEstimator", "SessionShiftDetector", "TrackerAccelPolarityMonitor"),
    "slimevr": ("HumanSkeleton", "Quaternion", "Tracker", "Vector3"),
}
_EXPORT_MAP = {s: m for m, syms in _MOD_EXPORTS.items() for s in syms}
__all__ = sorted(["__version__", *_SUBMODULES, *_EXPORT_MAP])

def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__); globals()[name] = mod; return mod
    if (mod_name := _EXPORT_MAP.get(name)) is not None:
        val = getattr(importlib.import_module(f".{mod_name}", __name__), name); globals()[name] = val; return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

def __dir__() -> list[str]: return sorted(set(globals()) | set(__all__))
