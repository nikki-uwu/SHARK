"""SHARK IkDefaults, IkHeadingConfigManager, and IkHeadingManager (0b6adc1a4)."""
from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import logging
import math
import os
import platform
import secrets
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, make_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence
import numpy as np
from shark_py.shark.front_end_signal_bus import (
    FrontEndBusState,
    FrontEndSignalBus,
    make_front_end_bus_state as _make_feb_state,
)
from shark_py.shark.ik_capture_buffer import resolve_controller_tracker
from shark_py.shark.ik_math import (
    IKDEFAULTS_O24_TO_IKMATH_O24,
    IKMATH_O24_TO_IKDEFAULTS_O24,
    ik_defaults_o24_to_ik_math_o24,
    ik_math_o24_to_ik_defaults_o24,
)
from shark_py.shark.posture_and_standing import (
    PostureAndStandingState,
    PostureState,
    make_posture_state as _make_ps_state,
)
from shark_py.slimevr.bone import BoneType
from shark_py.slimevr.human_skeleton import HumanSkeleton
from shark_py.slimevr.math_quat import DEG_TO_RAD, RAD_TO_DEG, Vector3, qinv_s, qmul_s, qnorm_s, qrot_s
from shark_py.slimevr.tracker import EDGE_HIP_CHEST_DIRECT, NUM_EDGES, NUM_IMUS, O24_COUNT, O24_PERM, O24_SIGN, SPINE_OUT_DIM, TOTAL_EDGE_SLOTS, Tracker, apply_o24_vec3

try:
    import yaml as _yaml
except ImportError:
    _yaml = None

_LOG = logging.getLogger(__name__)
_DEFAULT_SERVER_VER, _DEFAULT_REC_VER = "unknown", 1
_BODY_TPOS = (6, 5, 4, 3, 7, 8, 9, 10, 11, 12, 15, 16, 13, 14)
_IMU_NAMES_9 = ("HIP", "WAIST", "CHEST", "LEFT_UPPER_LEG", "RIGHT_UPPER_LEG", "LEFT_LOWER_LEG", "RIGHT_LOWER_LEG", "LEFT_UPPER_ARM", "RIGHT_UPPER_ARM")
_FILTER_LABELS = ("HIP", "WAIST", "CHEST", "L_THIGH", "R_THIGH", "L_SHIN", "R_SHIN", "L_UA", "R_UA")
_FALLBACK_EDGES = {"HIP->WAIST": 0, "WAIST->CHEST": 1, "HIP->L_TH": 2, "HIP->R_TH": 3, "L_TH->L_SH": 4, "R_TH->R_SH": 5, "CH->L_UA": 6, "CH->R_UA": 7, "HIP->CHEST": 8}
_SHARK_MODS = {
    "TrackerAccelPolarityMonitor": "shark_py.shark.tracker_accel_polarity",
    "OnlineTrackerPositionEstimator": "shark_py.shark.otpe",
    "AutoHeadingRecovery": "shark_py.shark.auto_heading_recovery",
    "HighDisturbanceTrackerFilter": "shark_py.shark.high_disturbance_filter",
    "AnalyticalSmoothSpine": "shark_py.shark.analytical_smooth_spine",
    "HmdRecenterGuard": "shark_py.shark.hmd_recenter_guard",
    "PhysicsProportionsCalibrator": "shark_py.shark.calib_proportions",
    "ContinuousMountingCalibrator": "shark_py.shark.calib_mounting",
    "OnlineMountingEstimator": "shark_py.shark.online_mounting",
    "SessionShiftDetector": "shark_py.shark.session_shift_detector",
    "LiveSwapMonitor": "shark_py.shark.live_swap_monitor",
    "FirstTimeSetupCalibrator": "shark_py.shark.calib_first_time_setup",
    "BackgroundReferenceEstimator": "shark_py.shark.bg_reference_estimator",
}


def _load_cls(name: str) -> Any:
    return getattr(importlib.import_module(_SHARK_MODS[name]), name)

class IkDefaults:
    """Shared slot indices, O_24 helpers (from tracker.py), and tracker predicates."""
    IMU_HIP, IMU_WAIST, IMU_CHEST, IMU_L_THIGH, IMU_R_THIGH, IMU_L_SHIN, IMU_R_SHIN, IMU_L_UA, IMU_R_UA = range(9)
    NUM_IMUS, NUM_EDGES, EDGE_HIP_CHEST_DIRECT, TOTAL_EDGE_SLOTS, SPINE_OUT_DIM = NUM_IMUS, NUM_EDGES, EDGE_HIP_CHEST_DIRECT, TOTAL_EDGE_SLOTS, SPINE_OUT_DIM
    DEG_TO_RAD, RAD_TO_DEG, SPINE_MODE_ANALYTICAL = DEG_TO_RAD, RAD_TO_DEG, "ANALYTICAL"
    MAX_PACKET_AGE_MS, MIN_EDGE_INFO, UPRIGHT_FRAC_MIN, MAX_SLEW_DEG_PER_S = 50.0, 180.0, 0.45, 0.5
    POST_SIT_BURST_SLEW_DEG_PER_S, POST_SIT_RESCUE_WINDOW_S, POST_SIT_BURST_WINDOW_S = 1.5, 60.0, 45.0
    POST_SIT_MIN_INFO, POST_SIT_MIN_DRIFT_DEG, SUSTAINED_NON_UPRIGHT_MIN_S, MHE_GAIN = 450.0, 15.0, 30.0, 0.12
    O24_COUNT, O24_IDENTITY, O24_RZ_90, O24_RZ_180, O24_RZ_270, O24_PERM, O24_SIGN = O24_COUNT, 0, 1, 2, 3, O24_PERM, O24_SIGN
    IKMATH_O24_TO_IKDEFAULTS_O24 = IKMATH_O24_TO_IKDEFAULTS_O24
    IKDEFAULTS_O24_TO_IKMATH_O24 = IKDEFAULTS_O24_TO_IKMATH_O24
    ik_math_o24_to_ik_defaults_o24 = ikMathO24ToIkDefaultsO24 = staticmethod(ik_math_o24_to_ik_defaults_o24)
    ik_defaults_o24_to_ik_math_o24 = ikDefaultsO24ToIkMathO24 = staticmethod(ik_defaults_o24_to_ik_math_o24)
    O24_LABELS = ("I", "Rz(+90)", "Rz(180)", "Rz(270)", "Rx(180)", "Ry(180)", "O24(+y,+z,+x)", "O24(+y,-z,-x)", "O24(-y,+z,-x)", "O24(-y,-z,+x)", "O24(+z,+x,+y)", "O24(+z,-x,-y)", "O24(-z,+x,-y)", "O24(-z,-x,+y)", "O24(+y,+x,-z)", "O24(-y,-x,-z)", "Rx(+90)", "Rx(270)", "O24(-x,+z,+y)", "O24(-x,-z,-y)", "Ry(+90)", "Ry(270)", "O24(+z,-y,+x)", "O24(-z,-y,-x)")
    apply_o24_vec3 = staticmethod(apply_o24_vec3)
    o24_label = o24Label = staticmethod(lambda op: IkDefaults.O24_LABELS[op] if 0 <= op < O24_COUNT else "I")
    apply_o24_to_vec3 = applyO24ToVec3 = applyO24 = staticmethod(lambda op, v: v if (op <= 0 or op >= O24_COUNT) else Vector3(*apply_o24_vec3(op, v.x, v.y, v.z)))
    is_tracker_live = isTrackerLive = staticmethod(lambda t: t is not None and bool(t.send_data))
    is_external_6dof_optical = isExternal6DofOptical = staticmethod(lambda t: t is not None and bool(t.is_external_6dof))
    is_physical_body_imu_base = isPhysicalBodyImuBase = staticmethod(lambda t: t is not None and t.has_rot and not (t.is_internal or t.is_hmd or t.is_computed or t.is_external_6dof))
    is_physical_imu_with_accel = isPhysicalImuWithAccel = staticmethod(lambda t: IkDefaults.is_physical_body_imu_base(t) and bool(t.is_imu and t.has_acc))
    soft_packet_age_ms = softPacketAgeMs = staticmethod(lambda t: 20.0 if t is None else float(t.soft_packet_age_ms()))
    hard_packet_age_ms = hardPacketAgeMs = staticmethod(lambda t: 50.0 if t is None else float(t.hard_packet_age_ms()))
    @staticmethod
    def apply_o24_into(op: int, ax: float, ay: float, az: float, out: np.ndarray, off: int = 0) -> None:
        out[off], out[off + 1], out[off + 2] = apply_o24_vec3(op, ax, ay, az)
    applyO24Into = apply_o24_into

ConfigView = make_dataclass("ConfigView", ("autoHeadingEnabled", "strapAdaptationEnabled", "rigidSpineIkEnabled", "spineIkMode", "warmStartStraps", "proportionsPromptDismissed", "lowImpactScheduling", "poseDisagreementGuardEnabled", "onlineMountingEnabled", "seatedDriftEnabled", "backgroundReferenceEstimatorEnabled", "sharkEnabled"), slots=True)
SeatedDriftView = make_dataclass("SeatedDriftView", ("enabled", "seatedPostureActive", "activeSeatedCount", "estDriftDpm", "appliedSeatedDeg", "learnedAxisCount", "bPcbNormDpm", "bWalkDpm"), slots=True)
SessionShiftView = make_dataclass("SessionShiftView", ("shiftDetected", "dismissed", "evaluated", "maxShiftDeg", "dominantCue", "activeElapsedS", "thresholdDeg"), slots=True)
LiveSwapView = make_dataclass("LiveSwapView", ("active", "dismissed", "message", "primaryLabel", "roleA", "roleB", "snrLr", "wSignedCm", "treeGapScore", ("candidates", list, field(default_factory=list))), slots=True)
UnassignedMappingView = make_dataclass("UnassignedMappingView", ("trackerIndex", "trackerName", "roleSlot", "roleName", "margin", "score", "accepted", "reason"), slots=True)
SetupSummaryView = make_dataclass("SetupSummaryView", ("valid", "nActiveImus", "nGreenEdges", "nMountConverged", "nSwapsDetected", "nUnassignedMapped", "nLowQualityTrackers", "message", ("scaleFactor", float, 1.0)), slots=True)
FirstTimeSetupView = make_dataclass("FirstTimeSetupView", ("state", "elapsedSec", "frameCount", "readyToSolve", "activeTrackers", "unassignedCount", "proportions", "mounting", "swaps", "unassignedMappings", "summary", "errorMessage", ("savedRecordingPath", Any, None), ("savedRecordingName", Any, None), ("savedRecordingBytes", int, 0), ("autoStoppedAtLimit", bool, False)), slots=True)
OnlineMountingView = make_dataclass("OnlineMountingView", ("enabled", "active", "acceptedSec", "maxOffsetDeg", "offsetsDeg"), slots=True)
HighDisturbanceTrackerFilterView = make_dataclass("HighDisturbanceTrackerFilterView", ("enabled", "active", "minW", "dampedCount", "dampedNode"), slots=True)
RigidSpineView = make_dataclass("RigidSpineView", ("enabled", "active", "mode", "pausedForAutoBone", "lastStepMs", "fsHz", "latestDeltasDeg"), slots=True)
RecorderView = make_dataclass("RecorderView", ("recording", "elapsedSec", "framesWritten", "lastFileName"), slots=True)
ProportionsView = make_dataclass("ProportionsView", ("status", "shouldPrompt", "captureState", "maxDiffRawCm", "maxDiffScaledCm", "currentHeightCm", "eyeHeightCm", "estimatedFullHeightCm", "elapsedSec", "frameCount", "headTurnFrames", "squatBendFrames", "readyToSolve", "proposal", "errorMessage", ("savedRecordingPath", Any, None), ("savedRecordingName", Any, None), ("savedRecordingBytes", int, 0), ("autoStoppedAtLimit", bool, False)), slots=True)
TrackerVisualView = make_dataclass("TrackerVisualView", ("bodyPart", "boneType", "connected", "learned", "localOffsetMeters", "worldPos", "worldRot", "pcbLocalRot", "appliedYawDeg"), slots=True)
IkStatusSnapshot = make_dataclass("IkStatusSnapshot", ("schemaVersion", "serverVersion", "timestampMs", "config", "autoHeading", "trackerPositionEstimator", "rigidSpineIk", "highDisturbanceFilter", "proportions", "recorder", "mounting", "onlineMounting", "trackerVisuals", "seatedDrift", "sessionShift", "liveSwap", "firstTimeSetup", "backgroundReference", "filteringWarning"), slots=True)
_CalibRecMeta = make_dataclass("_CalibRecMeta", (("path", Any, None), ("name", Any, None), ("nbytes", int, 0), ("auto_stopped", bool, False)), slots=True)
TrackerIdAssignResult = make_dataclass("TrackerIdAssignResult", ("id", "salt", "mutated"), slots=True, frozen=True)
_EMPTY_REC = _CalibRecMeta()

class IkThreadSchedulerHook:
    class ThreadRole(Enum):
        HEADING_WORKER, BACKGROUND_SMOOTHER = "HEADING_WORKER", "BACKGROUND_SMOOTHER"
    _lock, _low_impact, _gen = threading.Lock(), True, 0
    is_low_impact_enabled = isLowImpactEnabled = classmethod(lambda cls: cls._low_impact)
    apply_to_current_thread = applyToCurrentThread = classmethod(lambda cls, _role: None)
    @classmethod
    def set_low_impact_enabled(cls, enabled: bool) -> None:
        with cls._lock:
            b = bool(enabled)
            if cls._low_impact != b: cls._low_impact = b; cls._gen += 1
    setLowImpactEnabled = set_low_impact_enabled

_CFG_BOOLS = ("autoHeadingEnabled", "strapAdaptationEnabled", "rigidSpineIkEnabled", "warmStartStraps", "proportionsPromptDismissed", "lowImpactScheduling", "poseDisagreementGuardEnabled", "onlineMountingEnabled", "seatedDriftEnabled", "seatedTorsoFenceEnabled", "backgroundReferenceEstimatorEnabled", "sharkEnabled", "sharkMountingCalibrated")
_CFG_INTS = ("version", "savedStrapTimestampMs", "savedMountingTimestampMs")

@dataclass(slots=True)
class IkHeadingConfig:
    version: int = 1; autoHeadingEnabled: bool = True; strapAdaptationEnabled: bool = True; rigidSpineIkEnabled: bool = True
    spineIkMode: str = IkDefaults.SPINE_MODE_ANALYTICAL; warmStartStraps: bool = True; proportionsPromptDismissed: bool = False
    lowImpactScheduling: bool = True; poseDisagreementGuardEnabled: bool = False; onlineMountingEnabled: bool = True
    seatedDriftEnabled: bool = True; seatedTorsoFenceEnabled: bool = True; backgroundReferenceEstimatorEnabled: bool = True
    savedStrapTimestampMs: int = 0; savedStrapOffsets: dict[str, list[float]] = field(default_factory=dict)
    savedMountingTimestampMs: int = 0; savedMountingOffsetsDeg: list[float] = field(default_factory=list)
    sharkEnabled: bool = True; trackerIdSalt: str = ""; trackerIdMap: dict[str, str] = field(default_factory=dict)
    sharkMountingCalibrated: bool = False
    sanitize_spine_mode = sanitizeSpineMode = staticmethod(lambda _raw=None: IkDefaults.SPINE_MODE_ANALYTICAL)
    def deep_copy(self) -> IkHeadingConfig: return IkHeadingConfig.from_dict(self.to_dict())
    deepCopy = deep_copy
    def to_dict(self) -> dict[str, Any]:
        return {**{k: bool(getattr(self, k)) for k in _CFG_BOOLS}, **{k: int(getattr(self, k)) for k in _CFG_INTS}, "spineIkMode": IkDefaults.SPINE_MODE_ANALYTICAL, "trackerIdSalt": str(self.trackerIdSalt), "savedStrapOffsets": {str(k): [float(x) for x in v] for k, v in self.savedStrapOffsets.items()}, "savedMountingOffsetsDeg": [float(x) for x in self.savedMountingOffsetsDeg], "trackerIdMap": {str(k): str(v) for k, v in self.trackerIdMap.items()}}
    @classmethod
    def from_dict(cls, raw: Optional[Mapping[str, Any]]) -> IkHeadingConfig:
        cfg = cls()
        if not isinstance(raw, Mapping): return cfg
        for k in _CFG_BOOLS:
            if raw.get(k) is not None: setattr(cfg, k, bool(raw[k]))
        for k in _CFG_INTS:
            if raw.get(k) is not None: setattr(cfg, k, int(raw[k]))
        if raw.get("trackerIdSalt") is not None: cfg.trackerIdSalt = str(raw["trackerIdSalt"])
        if isinstance(raw.get("savedStrapOffsets"), Mapping): cfg.savedStrapOffsets = {str(k): [float(x) for x in v] for k, v in raw["savedStrapOffsets"].items() if isinstance(v, Sequence) and not isinstance(v, (str, bytes))}
        if isinstance(raw.get("savedMountingOffsetsDeg"), Sequence) and not isinstance(raw["savedMountingOffsetsDeg"], (str, bytes)): cfg.savedMountingOffsetsDeg = [float(x) for x in raw["savedMountingOffsetsDeg"]]
        if isinstance(raw.get("trackerIdMap"), Mapping): cfg.trackerIdMap = {str(k): str(v) for k, v in raw["trackerIdMap"].items() if v is not None}
        return cfg

class IkHeadingConfigManager:
    FILE_NAME, MAX_SAVED_LEVER_NORM_M, MAX_SAVED_RADIAL_M = "ik_heading_config.yml", 0.45, 0.30
    TrackerIdAssignResult = TrackerIdAssignResult
    def __init__(self, config_file: Optional[Path | str] = None) -> None:
        self._path: Path = self.resolve_sibling_path(None) if config_file is None else Path(config_file)
        self._lock, self._config = threading.RLock(), IkHeadingConfig()
    from_vr_config_path = classmethod(lambda cls, p: cls(cls.resolve_sibling_path(p)))
    config = property(lambda self: self._config)
    get_config_path = getConfigPath = lambda self: self._path
    @staticmethod
    def resolve_or_assign_tracker_id(salt: str, id_map: dict[str, str], raw_key: str) -> TrackerIdAssignResult:
        blank = not (salt and salt.strip()); eff = secrets.token_hex(16) if blank else salt
        dig = hashlib.sha256(f"{eff}:{raw_key}".encode("utf-8")).hexdigest()
        if (ex := id_map.get(dig)) and ex.strip(): return TrackerIdAssignResult(ex, eff, blank)
        mx = max((int(v[1:]) for v in id_map.values() if len(v) >= 2 and v[0] == "T" and v[1:].isdigit()), default=0)
        aid = f"T{mx + 1}"; id_map[dig] = aid; return TrackerIdAssignResult(aid, eff, True)
    resolveOrAssignTrackerId = resolve_or_assign_tracker_id
    @staticmethod
    def is_valid_saved_strap_offsets(offsets: Optional[Mapping[str, Sequence[float]]]) -> bool:
        if not offsets or not all(k in _FALLBACK_EDGES for k in offsets): return False
        if not all(n in offsets for n in ("HIP->L_TH", "HIP->R_TH", "L_TH->L_SH", "R_TH->R_SH")): return False
        if not (("HIP->WAIST" in offsets and "WAIST->CHEST" in offsets) or ("HIP->CHEST" in offsets)): return False
        mn, mr = IkHeadingConfigManager.MAX_SAVED_LEVER_NORM_M, IkHeadingConfigManager.MAX_SAVED_RADIAL_M
        for name, vals in offsets.items():
            if vals is None or len(vals) != 6: return False
            v = [float(x) for x in vals]
            if not all(math.isfinite(x) for x in v) or math.sqrt(v[0]**2 + v[1]**2 + v[2]**2) > mn or math.sqrt(v[3]**2 + v[4]**2 + v[5]**2) > mn or math.hypot(v[0], v[2]) > mr or math.hypot(v[3], v[5]) > mr: return False
            ei = _FALLBACK_EDGES[name]
            if (ei in (1, EDGE_HIP_CHEST_DIRECT) and v[4] >= 0.0) or (ei in (2, 3, 6, 7) and v[4] <= 0.0) or (ei in (4, 5) and (v[1] >= 0.0 or v[4] <= 0.0)): return False
        return True
    isValidSavedStrapOffsets = is_valid_saved_strap_offsets
    @staticmethod
    def is_valid_saved_mounting_offsets(offsets: Optional[Sequence[float]]) -> bool:
        return offsets is not None and len(offsets) == 7 and all(math.isfinite(float(v)) and abs(float(v)) <= 30.0 + 1e-6 for v in offsets)
    isValidSavedMountingOffsets = is_valid_saved_mounting_offsets
    @staticmethod
    def resolve_sibling_path(vr_cfg: Optional[str | Path]) -> Path:
        if vr_cfg is not None and str(vr_cfg).strip(): return Path(str(vr_cfg).strip()).resolve().parent / IkHeadingConfigManager.FILE_NAME
        ad = os.environ.get("APPDATA", "").strip()
        return (Path(ad) / "dev.slimevr.SlimeVR" / IkHeadingConfigManager.FILE_NAME) if ad else Path(IkHeadingConfigManager.FILE_NAME).resolve()
    resolveSiblingPath = resolve_sibling_path
    def load(self) -> IkHeadingConfig:
        with self._lock:
            p = self._path
            if not p.is_file(): self._config = IkHeadingConfig(); return self._config
            try:
                txt = p.read_text(encoding="utf-8")
                data = {} if not txt.strip() else (json.loads(txt) if (p.suffix.lower() == ".json" or _yaml is None) else _yaml.safe_load(txt))
                cfg = IkHeadingConfig.from_dict(data if isinstance(data, Mapping) else None)
                if cfg.savedStrapOffsets and not self.is_valid_saved_strap_offsets(cfg.savedStrapOffsets): cfg.savedStrapOffsets.clear(); cfg.savedStrapTimestampMs = 0
                if cfg.savedMountingOffsetsDeg and not self.is_valid_saved_mounting_offsets(cfg.savedMountingOffsetsDeg): cfg.savedMountingOffsetsDeg.clear(); cfg.savedMountingTimestampMs = 0
                self._config = cfg
            except Exception as exc: _LOG.warning("[IkHeadingConfig] Load failed %s (%s)", p, exc); self._config = IkHeadingConfig()
            return self._config
    def save(self, new_cfg: Optional[IkHeadingConfig] = None) -> bool:
        with self._lock:
            cfg = self._config if new_cfg is None else new_cfg; self._config, target = cfg, self._path.resolve(); tmp = Path(f"{target}.tmp")
            try:
                target.parent.mkdir(parents=True, exist_ok=True); payload = cfg.to_dict()
                out = json.dumps(payload, indent=2) if (target.suffix.lower() == ".json" or _yaml is None) else _yaml.safe_dump(payload, sort_keys=False, default_flow_style=False, width=4096)
                tmp.write_text(out, encoding="utf-8"); os.replace(str(tmp), str(target)); return True
            except Exception as exc:
                _LOG.error("[IkHeadingConfig] Save failed %s: %s", target, exc)
                if tmp.exists():
                    try: tmp.unlink()
                    except Exception: pass
                return False
    def update(self, mutator: Callable[[IkHeadingConfig], None]) -> IkHeadingConfig:
        with self._lock: nxt = self._config.deep_copy(); mutator(nxt); self.save(nxt); return nxt

def _with_rec_meta(snap: Any, meta: _CalibRecMeta) -> Any:
    if snap is None or not dataclasses.is_dataclass(snap): return snap
    fn = {f.name for f in dataclasses.fields(snap)}
    kw = {k: v for k, v in (("savedRecordingPath", meta.path), ("savedRecordingName", meta.name), ("savedRecordingBytes", meta.nbytes), ("autoStoppedAtLimit", meta.auto_stopped)) if k in fn}
    return dataclasses.replace(snap, **kw) if kw else snap

class IkHeadingManager:
    """Unified SHARK coordinator wired to flat-SoA HumanSkeleton (CONTRACT.md Sec 5)."""
    MAX_CALIB_DURATION_NS, _SNAPSHOT_INTERVAL_NS = 300_000_000_000, 250_000_000
    ConfigView, SeatedDriftView, SessionShiftView, LiveSwapView, UnassignedMappingView, SetupSummaryView, FirstTimeSetupView = ConfigView, SeatedDriftView, SessionShiftView, LiveSwapView, UnassignedMappingView, SetupSummaryView, FirstTimeSetupView
    OnlineMountingView, HighDisturbanceTrackerFilterView, RigidSpineView, RecorderView, ProportionsView, TrackerVisualView, IkStatusSnapshot = OnlineMountingView, HighDisturbanceTrackerFilterView, RigidSpineView, RecorderView, ProportionsView, TrackerVisualView, IkStatusSnapshot

    def __init__(self, skeleton: HumanSkeleton, configPath: Optional[Path | str] = None, startBackgroundWorker: bool = False, **kw: Any) -> None:
        self.skeleton = skeleton
        self._start_bg = bool(kw.get("start_background_worker", startBackgroundWorker))
        cp = kw.get("config_path", configPath) or (Path(tempfile.gettempdir()) / f"slimevr_headless_ik_{time.time_ns()}.yml")
        self.config_manager = kw.get("configManager") or IkHeadingConfigManager(cp)
        self.front_end_bus = kw.get("frontEndBus") or FrontEndSignalBus()
        self.posture_state = kw.get("postureState") or PostureAndStandingState()
        for _attr, _kw, _cls in (("accel_polarity", "trackerAccelPolarityMonitor", "TrackerAccelPolarityMonitor"), ("otpe", "trackerPositionEstimator", "OnlineTrackerPositionEstimator"), ("high_disturbance", "highDisturbanceFilter", "HighDisturbanceTrackerFilter"), ("hmd_recenter_guard", "hmdRecenterGuard", "HmdRecenterGuard"), ("proportions", "proportions", "PhysicsProportionsCalibrator"), ("mounting", "mounting", "ContinuousMountingCalibrator"), ("online_mounting", "onlineMounting", "OnlineMountingEstimator"), ("session_shift", "sessionShiftDetector", "SessionShiftDetector"), ("live_swap", "liveSwapMonitor", "LiveSwapMonitor"), ("first_time_setup", "firstTimeSetup", "FirstTimeSetupCalibrator")):
            setattr(self, _attr, kw.get(_kw) or _load_cls(_cls)())
        self.auto_heading = kw.get("autoHeading") or _load_cls("AutoHeadingRecovery")(self.otpe)
        self.analytical_spine = kw.get("analyticalSpine") or _load_cls("AnalyticalSmoothSpine")(skeleton, auto_heading_provider=lambda: self.auto_heading, disturbance_filter_provider=lambda: self.high_disturbance, online_mounting_provider=lambda: self.online_mounting)
        self.bg_ref = kw.get("backgroundReferenceEstimator") or _load_cls("BackgroundReferenceEstimator")(startBackgroundWorker=self._start_bg)

        self.spine_ik_mode, self.max_calib_duration_ns, self.shark_master_enabled, self.shark_mounting_calibrated = IkDefaults.SPINE_MODE_ANALYTICAL, self.MAX_CALIB_DURATION_NS, True, False
        self._mount_gen = self._strap_gen = self._calib_start_ns = self._last_snap_ns = self._prev_pre_ns = self._ema_dt_ns = self._tick_samples = self._last_swap_ns = 0
        self._otpe_online_u_buf, self._last_synced_online_strap_ver = np.zeros(TOTAL_EDGE_SLOTS * 6, dtype=np.float64), -1
        self._active_calib: Optional[str] = None; self._hmd_guard_clean = True
        self._hrg_cached_l_hand: Any = None
        self._hrg_cached_r_hand: Any = None
        self._hrg_last_fallback_ref: Any = None
        self._hrg_last_ctrl_resolve_ns: int = 0
        self._paused_autobone = self._paused_mount = self._last_calib_paused = self._swap_dismissed = self._swap_in_flight = self._shutdown_called = False
        self._prop_rec = self._mount_rec = self._setup_rec = _EMPTY_REC
        self._id_lock, self._swap_lock, self._exec_lock = threading.RLock(), threading.Lock(), threading.Lock()
        self._id_salt, self._id_map = "", {}
        self._deltas_scratch, self._u6_scratch, self._body_scratch = np.zeros(SPINE_OUT_DIM, dtype=np.float32), np.zeros(6), []
        self._persist_ex: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(max_workers=1, thread_name_prefix="IkConfigPersist")
        self._swap_ex: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(max_workers=1, thread_name_prefix="IkSwapMonitor") if self._start_bg else None

        cfg = self.config_manager.load()
        with self._id_lock:
            self._id_salt = cfg.trackerIdSalt
            self._id_map = dict(cfg.trackerIdMap)
        self.otpe.set_nominal_priors_from_skeleton(skeleton)
        self.bg_ref.setBoneOffsetsFromSkeleton(skeleton)
        self.otpe.set_persist_callback(self._persist_straps_async)
        if cfg.warmStartStraps and cfg.savedStrapOffsets and not self.otpe.load_warm_start_per_edge_guarded(cfg.savedStrapOffsets):
            self._update_cfg(lambda c: (c.savedStrapOffsets.clear(), setattr(c, "savedStrapTimestampMs", 0)))
        self.otpe.capture_current_mount_rot_fix(skeleton)
        self.online_mounting.set_persist_callback(self._persist_mount_async)
        if cfg.savedMountingOffsetsDeg and not self.online_mounting.load_saved_offsets_deg(cfg.savedMountingOffsetsDeg):
            self._update_cfg(lambda c: (c.savedMountingOffsetsDeg.clear(), setattr(c, "savedMountingTimestampMs", 0)))
        self.apply_config_to_modules(cfg)
        if self._start_bg:
            self.auto_heading.start_worker()
            if bool(self.bg_ref.enabled):
                self.bg_ref.startWorker()
        self.latest_snapshot: IkStatusSnapshot = self._build_snapshot()

    def __enter__(self) -> IkHeadingManager:
        return self

    def __exit__(self, *_a: Any) -> None:
        self.shutdown()

    def _submit_persist(self, fn: Callable[[], None]) -> None:
        with self._exec_lock:
            if self._persist_ex is not None and not self._shutdown_called:
                try:
                    self._persist_ex.submit(fn)
                except RuntimeError:
                    pass

    def _update_cfg(self, mut: Callable[[IkHeadingConfig], None]) -> IkHeadingConfig:
        def _w(c: IkHeadingConfig) -> None:
            mut(c)
            with self._id_lock:
                c.trackerIdSalt = self._id_salt
                c.trackerIdMap = dict(self._id_map)
        return self.config_manager.update(_w)

    def _persist_straps_async(self, m: Mapping[str, Sequence[float]]) -> None:
        snap = {str(k): [float(x) for x in v] for k, v in m.items()}
        ts = int(time.time() * 1000)
        gen = self._strap_gen
        def _apply(c: IkHeadingConfig) -> None:
            if self._strap_gen == gen:
                c.savedStrapOffsets = snap
                c.savedStrapTimestampMs = ts
        self._submit_persist(lambda: self._update_cfg(_apply) if self._strap_gen == gen else None)

    def _persist_mount_async(self, arr: Sequence[float]) -> None:
        cp = [float(x) for x in arr]
        ts = int(time.time() * 1000)
        gen = self._mount_gen
        def _apply(c: IkHeadingConfig) -> None:
            if self._mount_gen == gen:
                c.savedMountingOffsetsDeg = cp
                c.savedMountingTimestampMs = ts
        self._submit_persist(lambda: self._update_cfg(_apply) if self._mount_gen == gen else None)

    def resolve_anonymized_tracker_id(self, tr: Tracker) -> str:
        with self._id_lock:
            res = IkHeadingConfigManager.resolve_or_assign_tracker_id(
                self._id_salt, self._id_map, f"{tr.id}:{tr.name}:{int(tr.position)}",
            )
            self._id_salt = res.salt
        if res.mutated:
            self._submit_persist(lambda: self._update_cfg(lambda _c: None))
        return res.id

    def _fill_body_trackers(self) -> list[Tracker]:
        out = self._body_scratch
        pt = self.skeleton.pos_trackers
        out.clear()
        for p in _BODY_TPOS:
            t = pt[p]
            if t is not None and t.send_data and not t.is_external_6dof:
                out.append(t)
        return out

    def _reset_all_known_trackers_accel_polarity(self, restore_stay_aligned: bool = False) -> None:
        seen: set[int] = set()
        for t in self.skeleton.pos_trackers:
            if t is None or id(t) in seen:
                continue
            seen.add(id(t))
            if (
                int(t.accel_polarity_op) != 0
                or (not bool(t.accel_polarity_trusted))
                or bool(t.accel_polarity_confirmed_quarantine)
            ):
                t.reset_accel_polarity()
            if restore_stay_aligned and t.stay_aligned is not None:
                t.stay_aligned.hide_correction = False

    def is_shark_mounting_calibrated(self) -> bool:
        return bool(self.shark_mounting_calibrated)

    def _sync_calibrated_mounting_mode(self, calibrated: bool) -> None:
        cal = bool(calibrated)
        self.shark_mounting_calibrated = cal
        self.auto_heading.set_calibrated_mounting_mode(cal)
        self.bg_ref.set_calibrated_mounting_mode(cal)

    def _sync_online_strap_snapshot_to_bgref_if_needed(self) -> None:
        cur_v = int(self.otpe.get_online_strap_version())
        if cur_v != self._last_synced_online_strap_ver:
            lmask = int(self.otpe.copy_online_strap_snapshot(self._otpe_online_u_buf) or 0)
            self.bg_ref.set_frozen_online_strap_estimates(self._otpe_online_u_buf, lmask)
            self._last_synced_online_strap_ver = cur_v

    def _sync_online_mounting_enable_state(self) -> None:
        if not self.online_mounting.enabled:
            if self.auto_heading._has_om_yc:
                self.auto_heading.set_om_yaw_comp_rad7(None)
            if self.bg_ref._has_om_yc:
                self.bg_ref.set_om_yaw_comp_rad7(-1, None)

    def apply_config_to_modules(self, cfg: IkHeadingConfig) -> None:
        IkThreadSchedulerHook.set_low_impact_enabled(cfg.lowImpactScheduling)
        m = bool(cfg.sharkEnabled)
        self.shark_master_enabled = m
        ah_en = m and cfg.autoHeadingEnabled
        st_en = m and cfg.strapAdaptationEnabled
        om_en = m and cfg.onlineMountingEnabled
        if bool(self.auto_heading.enabled) != ah_en:
            self.auto_heading.set_enabled(ah_en)
        self.auto_heading.set_seated_drift_enabled(m and cfg.seatedDriftEnabled)
        sld = self.auto_heading.seated_lying_drift
        if sld is not None:
            sld.torso_safety_fence_enabled = m and cfg.seatedTorsoFenceEnabled
        if bool(self.otpe.enabled) != st_en:
            self.otpe.enabled = st_en
            self.otpe.refresh_snapshot()
        self.spine_ik_mode = IkHeadingConfig.sanitize_spine_mode(cfg.spineIkMode)
        self.analytical_spine.enabled = m and cfg.rigidSpineIkEnabled
        self.high_disturbance.enabled = m and cfg.poseDisagreementGuardEnabled
        self.online_mounting.enabled = om_en
        if not om_en:
            self.auto_heading.set_om_yaw_comp_rad7(None)
            self.bg_ref.set_om_yaw_comp_rad7(-1, None)
        self.accel_polarity.enabled = m
        bg_en = m and cfg.backgroundReferenceEstimatorEnabled and (ah_en or st_en or om_en)
        self.bg_ref.setEnabledState(bg_en)
        self._sync_calibrated_mounting_mode(bool(cfg.sharkMountingCalibrated))
        if not bg_en:
            self.auto_heading.clear_background_delta()
            self.otpe.clear_background_state()
            self.online_mounting.clear_background_state()
            self._last_synced_online_strap_ver = -1
        if not m:
            self.front_end_bus.reset_continuity()
            self.posture_state.on_pause_or_recenter()
            self.high_disturbance.clear_damped_state()
            self.analytical_spine.reset()
            self.hmd_recenter_guard.reset()
            self.accel_polarity.reset()
            self._reset_all_known_trackers_accel_polarity(restore_stay_aligned=True)

    def should_pause_stock_stay_aligned(self) -> bool:
        return bool(self.shark_master_enabled and self.auto_heading.is_operational(self.skeleton))

    def is_tracker_controlled_by_shark_operational(self, tr: Tracker) -> bool:
        if (not tr.send_data) or tr.is_external_6dof:
            return False
        pt = self.skeleton.pos_trackers
        if tr in (pt[6], pt[5], pt[4], pt[7], pt[8], pt[9], pt[10]) or ((pt[4] is None or not pt[4].send_data) and tr is pt[3]):
            return True
        return (
            (tr is pt[15] and bool(self.auto_heading.has_left_arm) and not tr.needs_reset)
            or (tr is pt[16] and bool(self.auto_heading.has_right_arm) and not tr.needs_reset)
        )

    def is_tracker_controlled_by_shark(self, tr: Optional[Tracker]) -> bool:
        return bool(
            tr is not None
            and tr.send_data
            and self.should_pause_stock_stay_aligned()
            and self.is_tracker_controlled_by_shark_operational(tr)
        )

    def get_online_mount_yaw_reset_offset_rad(self, tr: Optional[Tracker]) -> float:
        if (not self.shark_master_enabled) or tr is None or (not tr.send_data) or tr.is_external_6dof or (not bool(self.online_mounting.enabled)):
            return 0.0
        pt = self.skeleton.pos_trackers
        if tr is pt[6]:
            slot = 0
        elif tr is pt[5]:
            slot = 1 if (pt[6] is not None and pt[6].send_data) else 0
        elif tr is pt[4] or ((pt[4] is None or not pt[4].send_data) and tr is pt[3]):
            slot = 2
        elif tr is pt[7]:
            slot = 3
        elif tr is pt[8]:
            slot = 4
        elif tr is pt[9]:
            slot = 5
        elif tr is pt[10]:
            slot = 6
        else:
            return 0.0
        rad = float(self.online_mounting.get_applied_mount_offset_deg(slot) or 0.0) * DEG_TO_RAD
        return rad if abs(rad) > 1e-5 else 0.0

    def get_downstream_yaw_rad_for_tracker(self, tr: Optional[Tracker]) -> float:
        if (not self.shark_master_enabled) or tr is None or (not tr.send_data) or tr.is_external_6dof:
            return 0.0
        pt = self.skeleton.pos_trackers
        if tr is pt[6]:
            slot = 0
        elif tr is pt[5]:
            slot = 1 if (pt[6] is not None and pt[6].send_data) else 0
        elif tr is pt[4] or ((pt[4] is None or not pt[4].send_data) and tr is pt[3]):
            slot = 2
        elif tr is pt[7]:
            slot = 3
        elif tr is pt[8]:
            slot = 4
        elif tr is pt[9]:
            slot = 5
        elif tr is pt[10]:
            slot = 6
        elif tr is pt[15] and bool(self.auto_heading.has_left_arm):
            slot = 7
        elif tr is pt[16] and bool(self.auto_heading.has_right_arm):
            slot = 8
        else:
            return 0.0
        ah_rad = float(self.auto_heading.get_applied_yaw_rad(slot)) if self.auto_heading.is_applying_live() else 0.0
        om_rad = float(self.online_mounting.get_yaw_comp_rad(slot) or 0.0) if slot < 7 else 0.0
        return ah_rad + om_rad

    def pre_update_pose(self, now_ns: Optional[int] = None) -> None:
        now = time.perf_counter_ns() if now_ns is None else int(now_ns)
        tick_dt = 0.0
        if self._prev_pre_ns != 0:
            dt_ns = now - self._prev_pre_ns
            if dt_ns > 0:
                tick_dt = min(0.25, dt_ns * 1e-9)
            if 200_000 <= dt_ns <= 250_000_000:
                self._ema_dt_ns = dt_ns if self._tick_samples == 0 else ((self._ema_dt_ns * 15 + dt_ns) >> 4)
                if self._tick_samples < 2:
                    self._tick_samples += 1
        self._prev_pre_ns = now
        self._sync_online_mounting_enable_state()
        if self.skeleton.pause_tracking:
            self.set_paused_for_tracking(True)
            return
        if bool(self.auto_heading.paused_for_tracking):
            self.on_unpause_tracking()
        setup_cap = bool(self.first_time_setup.isCapturing)
        master = self.shark_master_enabled
        any_pre = master and (
            bool(self.auto_heading.enabled)
            or bool(self.otpe.enabled)
            or bool(self.high_disturbance.enabled)
            or bool(self.online_mounting.enabled)
        )
        hg_cls = type(self.hmd_recenter_guard)
        ev_enum = hg_cls.Event
        ret_deb = float(hg_cls.RETURN_DEBOUNCE_S)
        prop_cap = type(self.proportions).CaptureState.CAPTURING
        if any_pre:
            self._hmd_guard_clean = False
            was_stab = bool(self.hmd_recenter_guard.is_stabilizing)
            lh_trk = getattr(self.skeleton, "l_hand_tracker", None)
            rh_trk = getattr(self.skeleton, "r_hand_tracker", None)
            if self._hrg_cached_l_hand is not None and not bool(getattr(self._hrg_cached_l_hand, "send_data", False)):
                self._hrg_cached_l_hand = None
            if self._hrg_cached_r_hand is not None and not bool(getattr(self._hrg_cached_r_hand, "send_data", False)):
                self._hrg_cached_r_hand = None
            fb_ref = getattr(self.skeleton, "fallback_trackers_override", None)
            need_resolve = (lh_trk is None or rh_trk is None) and (
                fb_ref is not self._hrg_last_fallback_ref
                or self._hrg_last_ctrl_resolve_ns == 0
                or now < self._hrg_last_ctrl_resolve_ns
                or (now - self._hrg_last_ctrl_resolve_ns) >= 1_000_000_000
            )
            if need_resolve:
                self._hrg_last_fallback_ref = fb_ref
                self._hrg_last_ctrl_resolve_ns = now
                all_ref = getattr(self.skeleton, "all_trackers", None)
                if fb_ref is not None or all_ref is not None:
                    resolved_l = resolve_controller_tracker(self.skeleton, True, exclude=rh_trk) if lh_trk is None else None
                    self._hrg_cached_l_hand = resolved_l
                    excl_r = lh_trk if lh_trk is not None else resolved_l
                    resolved_r = resolve_controller_tracker(self.skeleton, False, exclude=excl_r) if rh_trk is None else None
                    self._hrg_cached_r_hand = resolved_r
                else:
                    self._hrg_cached_l_hand = None
                    self._hrg_cached_r_hand = None
            if lh_trk is None:
                lh_trk = self._hrg_cached_l_hand
            if rh_trk is None:
                rh_trk = self._hrg_cached_r_hand
            if lh_trk is not None and lh_trk is rh_trk:
                rh_trk = None
            ev = self.hmd_recenter_guard.update(self.skeleton.head_tracker, self._fill_body_trackers(), now, lh_trk, rh_trk)
            if ev == ev_enum.RECENTER_SHIFT:
                self.on_recenter_shift(ret_deb)
            elif ev != ev_enum.NONE and not was_stab:
                self.front_end_bus.reset_continuity()
                self.posture_state.on_pause_or_recenter()
                self.accel_polarity.on_pause_tracking()
                self.otpe.on_yaw_reset(ret_deb)
                self.high_disturbance.on_recenter_shift()
                self.online_mounting.on_recenter_shift()
            elif bool(self.hmd_recenter_guard.is_stabilizing) and not was_stab:
                self.front_end_bus.reset_continuity()
                self.posture_state.on_pause_or_recenter()
                self.accel_polarity.on_pause_tracking()
                self.high_disturbance.on_recenter_shift()
                self.online_mounting.on_recenter_shift()
        else:
            if not self._hmd_guard_clean:
                self.hmd_recenter_guard.reset()
                self.auto_heading.on_hmd_stabilizing(False)
                self.bg_ref.setHmdStabilizingState(False)
                self._hmd_guard_clean = True
            if (not bool(self.mounting.is_active)) and self.proportions.captureState != prop_cap and (not setup_cap) and self._active_calib is None:
                return
        if self._active_calib is not None:
            if self._calib_start_ns == 0:
                self._calib_start_ns = now
            if now - self._calib_start_ns >= self.max_calib_duration_ns:
                self._auto_stop_calib(self._active_calib)
                setup_cap = bool(self.first_time_setup.isCapturing)
        hmd_stab = bool(self.hmd_recenter_guard.is_stabilizing)
        self.auto_heading.on_hmd_stabilizing(hmd_stab)
        self.bg_ref.setHmdStabilizingState(hmd_stab)
        hd = self.skeleton.head_tracker
        hmd_live_ok = bool(
            (not hmd_stab)
            and hd is not None
            and hd.send_data
            and hd.has_pos
            and hd.has_rot
            and (hd.last_data_tick_ns <= 0 or (now - hd.last_data_tick_ns) * 1e-6 <= 100.0)
        )
        if bool(self.mounting.is_active):
            if hmd_live_ok:
                self.mounting.tick_from_skeleton(self.skeleton, now)
            else:
                self.mounting.on_tracking_paused_or_hmd_outage()
        elif master:
            unp = not (self._paused_autobone or self._paused_mount or setup_cap)
            if any_pre and (not hmd_stab):
                self.front_end_bus.update_from_skeleton(self.skeleton, now)
                self.posture_state.update_from_skeleton(
                    self.skeleton,
                    now,
                    shared_bus=self.front_end_bus,
                )
            if any_pre and (not hmd_stab) and unp:
                chg = int(self.accel_polarity.update_from_skeleton(self.skeleton, now, shared_bus=self.front_end_bus) or 0)
                if chg != 0:
                    self._on_accel_polarity_changed(chg)
            if (not hmd_stab) and (self.auto_heading.enabled or self.otpe.enabled):
                self.otpe.update(self.skeleton, now, shared_bus=self.front_end_bus, shared_posture=self.posture_state)
            if self.auto_heading.enabled:
                self.auto_heading.ingest_pre_heading(self.skeleton, now, shared_posture=self.posture_state)
            if not hmd_stab:
                if self.online_mounting.enabled and unp:
                    self.online_mounting.ingest(
                        self.skeleton, now, self.auto_heading, self.high_disturbance, self.otpe,
                        shared_posture=self.posture_state,
                    )
                if self.bg_ref.enabled and unp:
                    if self.otpe.enabled:
                        self._sync_online_strap_snapshot_to_bgref_if_needed()
                    self.bg_ref.ingestFromSkeleton(self.skeleton, now, bool(self.otpe.has_clean_reset), hmd_stab)
                    bg_res = self.bg_ref.getLatestResult()
                    if getattr(bg_res, "valid", False):
                        if self.otpe.enabled:
                            self.otpe.apply_background_strap_estimate(bg_res)
                            reanc = int(self.otpe.consume_pending_bg_prior_reanchor_mask() or 0)
                            if reanc != 0:
                                self.bg_ref.request_strap_prior_reanchor(reanc)
                                self._sync_online_strap_snapshot_to_bgref_if_needed()
                        if self.auto_heading.enabled and tick_dt > 0.0:
                            self.auto_heading.step_background_heading_fusion(
                                bg_res, float(self.bg_ref.getSimTimeSec(now) or 0.0), tick_dt,
                            )
                        if self.online_mounting.enabled and tick_dt > 0.0:
                            self.online_mounting.apply_background_mount_estimate(bg_res, tick_dt, True)
            if any_pre and unp:
                fts_en = type(self.first_time_setup).SetupState
                if self.first_time_setup.captureState not in (fts_en.CAPTURING, fts_en.SOLVED):
                    self.session_shift.ingest(self.skeleton, now, self.hmd_recenter_guard)
                if not hmd_stab:
                    self.live_swap.ingest(self.skeleton, now)
                    if (
                        self._start_bg
                        and (not self._swap_dismissed)
                        and int(self.live_swap.motion_sample_count) >= int(type(self.live_swap).DEFAULT_MIN_MOTION_FRAMES)
                        and (self._last_swap_ns == 0 or now - self._last_swap_ns >= 5_000_000_000)
                    ):
                        with self._swap_lock:
                            acq = not self._swap_in_flight
                            if acq:
                                self._swap_in_flight = True
                        if acq:
                            self._last_swap_ns = now
                            self._dispatch_swap_eval(now * 1e-9, self._floor_level())
        if self.proportions.captureState == prop_cap:
            if hmd_live_ok:
                self.proportions.capture_tick_from_skeleton(self.skeleton, now)
            else:
                self.proportions.on_tracking_paused_or_hmd_outage()
        if setup_cap:
            if hmd_live_ok:
                self.first_time_setup.capture_tick_from_skeleton(self.skeleton, now)
            else:
                self.first_time_setup.on_tracking_paused_or_hmd_outage()

    def _dispatch_swap_eval(self, eval_s: float, floor_y: float) -> None:
        def _task() -> None:
            try:
                self.live_swap.evaluate_if_due(eval_s, yFloorM=floor_y, paceEnabled=True)
            except Exception as exc:
                _LOG.warning("[LiveSwapMonitor] %s", exc)
            finally:
                with self._swap_lock:
                    self._swap_in_flight = False
        with self._exec_lock:
            if self._swap_ex is not None and not self._shutdown_called:
                try:
                    self._swap_ex.submit(_task)
                    return
                except RuntimeError:
                    pass
        with self._swap_lock:
            self._swap_in_flight = False

    def _on_accel_polarity_changed(self, mask: int) -> None:
        pt = self.skeleton.pos_trackers
        sep_w = (pt[6] is not None and pt[6].send_data) and (pt[5] is not None and pt[5].send_data)
        for j in range(NUM_IMUS):
            if mask & (1 << j):
                self.front_end_bus.reset_slot(j)
                if j == 0 and (not sep_w):
                    self.front_end_bus.reset_slot(1)
                self.otpe.reset_edges_touching_slot(j, preserve_prior=True)
                self.high_disturbance.clear_slot_state(j)
        self.otpe.bump_mount_epoch_for_polarity_fix()
        self.auto_heading.on_mounting_reset(False)
        self.bg_ref.on_mounting_reset(False)
        self._last_synced_online_strap_ver = -1
        self.live_swap.reset()
        self.online_mounting.on_recenter_shift()

    def apply_auto_heading_downstream(self, now_ns: Optional[int] = None) -> None:
        now = time.perf_counter_ns() if now_ns is None else int(now_ns)
        if (not self.shark_master_enabled) or not (
            self.auto_heading.enabled or self.high_disturbance.enabled or self.online_mounting.enabled
        ):
            return
        stab = bool(self.hmd_recenter_guard.is_stabilizing)
        if stab and (int(self.high_disturbance.latest_damped_count) > 0 or bool(self.high_disturbance.is_active)):
            self.high_disturbance.clear_damped_state()
        self.auto_heading.apply_downstream_with_disturbance_filter(
            self.skeleton, self.high_disturbance, self.otpe, now, not stab, self.online_mounting,
        )

    def apply_spine_ik(self, now_ns: Optional[int] = None) -> None:
        if self.shark_master_enabled and not self.skeleton.pause_tracking:
            self.analytical_spine.update(
                time.perf_counter_ns() if now_ns is None else int(now_ns),
                shared_posture=self.posture_state,
            )

    def is_spine_ik_active(self) -> bool:
        return bool(self.shark_master_enabled and self.analytical_spine.is_active)

    def did_spine_ik_modify_bones(self) -> bool:
        return bool(self.shark_master_enabled and self.analytical_spine.did_modify_bones)

    def write_active_spine_deltas_to(self, buf: Any) -> None:
        self.analytical_spine.write_solved_deltas_to(buf)

    def post_update_pose(self, now_ns: Optional[int] = None) -> None:
        now = time.perf_counter_ns() if now_ns is None else int(now_ns)
        if self._last_snap_ns == 0 or (now - self._last_snap_ns) >= self._SNAPSHOT_INTERVAL_NS:
            self._last_snap_ns = now
            self.latest_snapshot = self._build_snapshot()

    def on_full_reset(self) -> None:
        self._sync_calibrated_mounting_mode(False)
        self.front_end_bus.reset_continuity()
        self.posture_state.on_pause_or_recenter()
        self.accel_polarity.on_full_reset()
        self.otpe.on_full_reset(self.skeleton)
        self.auto_heading.on_full_reset()
        self.bg_ref.setBoneOffsetsFromSkeleton(self.skeleton)
        self.bg_ref.on_full_reset()
        self._last_synced_online_strap_ver = -1
        self.session_shift.on_full_reset()
        self.live_swap.reset()
        self._swap_dismissed = False
        self._last_swap_ns = 0
        self.high_disturbance.on_full_reset()
        self.analytical_spine.on_full_reset()
        self.mounting.clear_last_result()
        self._mount_rec = _EMPTY_REC
        self._mount_gen += 1
        self.online_mounting.on_full_reset()
        self._clear_saved_mounting_and_set_provenance(False)
        self.latest_snapshot = self._build_snapshot()

    def on_yaw_reset(self) -> None:
        self.front_end_bus.reset_continuity()
        self.posture_state.on_pause_or_recenter()
        self.accel_polarity.on_full_reset()
        self.otpe.on_yaw_reset()
        self.auto_heading.on_yaw_reset()
        self.bg_ref.on_yaw_reset()
        self.session_shift.on_yaw_reset()
        self.high_disturbance.on_yaw_reset()
        self.online_mounting.on_yaw_reset(not self.shark_mounting_calibrated)
        yc7 = [self.online_mounting.get_yaw_comp_rad(k) for k in range(7)]
        self.auto_heading.set_om_yaw_comp_rad7(yc7)
        self.bg_ref.set_om_yaw_comp_rad7(self.bg_ref.currentRc, yc7)
        self.latest_snapshot = self._build_snapshot()

    def on_tap_impulse(self, slot: int, hold_s: float = 1.5) -> None:
        self.high_disturbance.on_tap_impulse(int(slot), float(hold_s))

    onTapImpulse = on_tap_impulse

    def on_mounting_reset(
        self,
        yaw_reset_included: bool = False,
        *,
        clear_mounting_result: bool = True,
        shark_calibrated: bool = False,
    ) -> None:
        self._sync_calibrated_mounting_mode(shark_calibrated)
        self.front_end_bus.reset_continuity()
        self.posture_state.on_pause_or_recenter()
        self.accel_polarity.on_full_reset()
        self.otpe.on_mounting_reset(self.skeleton)
        self.auto_heading.on_mounting_reset(yaw_reset_included)
        self.bg_ref.setBoneOffsetsFromSkeleton(self.skeleton)
        self.bg_ref.on_mounting_reset(yaw_reset_included)
        self._last_synced_online_strap_ver = -1
        self.session_shift.on_mounting_reset()
        self.live_swap.reset()
        self._swap_dismissed = False
        self._last_swap_ns = 0
        self.high_disturbance.on_mounting_reset()
        self.analytical_spine.reset()
        if clear_mounting_result:
            if bool(self.mounting.is_active):
                if self._active_calib == "mounting":
                    self._stop_calib_rec()
                self.mounting.cancel()
                self._paused_mount = False
                self._sync_calib_pause()
            self.mounting.clear_last_result()
            self._mount_rec = _EMPTY_REC
        self._mount_gen += 1
        self.online_mounting.on_mounting_reset()
        self._clear_saved_mounting_and_set_provenance(shark_calibrated)
        self.latest_snapshot = self._build_snapshot()

    def on_recenter_shift(self, return_debounce_s: float = 2.0) -> None:
        self.front_end_bus.reset_continuity()
        self.posture_state.on_pause_or_recenter()
        self.accel_polarity.on_full_reset()
        self.otpe.on_yaw_reset(return_debounce_s)
        self.auto_heading.on_recenter_shift()
        self.bg_ref.on_recenter_shift()
        self.session_shift.on_recenter_shift()
        self.high_disturbance.on_recenter_shift()
        self.online_mounting.on_recenter_shift()

    def set_paused_for_tracking(self, paused: bool) -> None:
        if paused:
            self.front_end_bus.reset_continuity()
            self.posture_state.on_pause_or_recenter()
            self.hmd_recenter_guard.reset()
            self.high_disturbance.reset()
            self.accel_polarity.on_pause_tracking()
            self.mounting.on_tracking_paused_or_hmd_outage()
            self.proportions.on_tracking_paused_or_hmd_outage()
            self.first_time_setup.on_tracking_paused_or_hmd_outage()
        self.live_swap.set_paused_for_tracking(bool(paused))
        self.auto_heading.set_paused_for_tracking(bool(paused))
        self.bg_ref.set_paused_for_tracking(bool(paused))

    def on_unpause_tracking(self) -> None:
        self.front_end_bus.reset_continuity()
        self.posture_state.on_pause_or_recenter()
        self.hmd_recenter_guard.reset()
        self.high_disturbance.reset()
        self.accel_polarity.on_pause_tracking()
        self.otpe.on_yaw_reset()
        self.auto_heading.on_unpause_tracking()
        self.bg_ref.on_unpause_tracking()
        self.session_shift.on_unpause_tracking()
        self.live_swap.on_unpause_tracking()
        self.online_mounting.on_recenter_shift()
        self.mounting.on_tracking_paused_or_hmd_outage()
        self.proportions.on_tracking_paused_or_hmd_outage()
        self.first_time_setup.on_tracking_paused_or_hmd_outage()

    def set_paused_for_auto_bone(self, paused: bool) -> None:
        self._paused_autobone = bool(paused)
        self._sync_calib_pause()

    def _sync_calib_pause(self) -> None:
        p = self._paused_autobone or self._paused_mount
        if p:
            self.front_end_bus.reset_continuity()
            self.posture_state.on_pause_or_recenter()
            self.accel_polarity.on_pause_tracking()
        elif self._last_calib_paused:
            self.front_end_bus.reset_continuity()
            self.posture_state.on_pause_or_recenter()
        self._last_calib_paused = p
        self.analytical_spine.paused_for_auto_bone = p
        self.high_disturbance.paused_for_calibration = p
        self.auto_heading.set_paused_for_calibration(p)
        self.bg_ref.setPausedForCalibrationState(p)

    def _clear_saved_mounting_and_set_provenance(self, shark_calibrated: bool) -> None:
        c = self.config_manager.config
        if c.savedMountingOffsetsDeg or c.savedMountingTimestampMs != 0 or c.sharkMountingCalibrated != bool(shark_calibrated):
            def _mut(cfg: IkHeadingConfig) -> None:
                cfg.savedMountingOffsetsDeg.clear()
                cfg.savedMountingTimestampMs = 0
                cfg.sharkMountingCalibrated = bool(shark_calibrated)
            self._update_cfg(_mut)

    def _clear_saved_mounting(self) -> None:
        self._clear_saved_mounting_and_set_provenance(False)

    def _floor_level(self) -> float:
        return 0.0 if self.skeleton.leg_tweaks is None else float(self.skeleton.leg_tweaks.floor_level)

    def force_refresh_snapshot(self) -> IkStatusSnapshot:
        if (not self._start_bg) and (not self._swap_dismissed):
            self.live_swap.evaluate_if_due((self._prev_pre_ns or time.perf_counter_ns()) * 1e-9, yFloorM=self._floor_level())
        self.latest_snapshot = self._build_snapshot()
        return self.latest_snapshot

    def evaluate_live_alerts_now(self, now_ns: Optional[int] = None) -> IkStatusSnapshot:
        ns = (self._prev_pre_ns or time.perf_counter_ns()) if now_ns is None else int(now_ns)
        if not self._swap_dismissed:
            self.live_swap.evaluate_if_due(ns * 1e-9, minEvalIntervalS=0.0, yFloorM=self._floor_level())
        self.latest_snapshot = self._build_snapshot()
        return self.latest_snapshot

    def update_config_patch(self, **kwargs: Any) -> IkStatusSnapshot:
        def _patch(cfg: IkHeadingConfig) -> None:
            for k, v in kwargs.items():
                if v is not None and hasattr(cfg, k):
                    setattr(cfg, k, IkHeadingConfig.sanitize_spine_mode(v) if k == "spineIkMode" else bool(v))
        self.apply_config_to_modules(self._update_cfg(_patch))
        return self.force_refresh_snapshot()

    def reset_straps_cold(self) -> IkStatusSnapshot:
        self._strap_gen += 1
        self.otpe.reset_cold(self.skeleton)
        self.bg_ref.onStrapColdReset()
        self._last_synced_online_strap_ver = -1
        self._update_cfg(lambda c: (c.savedStrapOffsets.clear(), setattr(c, "savedStrapTimestampMs", 0)))
        return self.force_refresh_snapshot()

    def reset_all_learned_state(self) -> IkStatusSnapshot:
        self._stop_calib_rec()
        self._cancel_other_calibs()
        self._paused_autobone = False
        self._paused_mount = False
        self._swap_dismissed = False
        self._sync_calib_pause()
        self._prop_rec = _EMPTY_REC
        self._mount_rec = _EMPTY_REC
        self._setup_rec = _EMPTY_REC
        self._strap_gen += 1
        self._mount_gen += 1
        self._last_swap_ns = 0
        def _clear_cfg(c: IkHeadingConfig) -> None:
            c.savedStrapOffsets.clear()
            c.savedStrapTimestampMs = 0
            c.savedMountingOffsetsDeg.clear()
            c.savedMountingTimestampMs = 0
            c.sharkMountingCalibrated = False
        self._update_cfg(_clear_cfg)
        self._sync_calibrated_mounting_mode(False)
        self.front_end_bus.reset()
        self.posture_state.reset()
        self.otpe.reset_cold(self.skeleton)
        self.otpe.capture_current_mount_rot_fix(self.skeleton)
        self.bg_ref.setBoneOffsetsFromSkeleton(self.skeleton)
        self.auto_heading.on_full_reset()
        self.bg_ref.on_full_reset()
        self.online_mounting.reset()
        self.high_disturbance.reset()
        self.analytical_spine.reset_all_including_standing_height()
        self.session_shift.reset_session()
        self.live_swap.reset()
        self.hmd_recenter_guard.reset()
        self.accel_polarity.reset()
        self.mounting.clear_last_result()
        self._last_synced_online_strap_ver = -1
        self._reset_all_known_trackers_accel_polarity(restore_stay_aligned=False)
        return self.force_refresh_snapshot()

    def _start_calib_rec(self, kind: str) -> None:
        self._active_calib = kind
        self._calib_start_ns = 0

    def _stop_calib_rec(self) -> None:
        self._active_calib = None
        self._calib_start_ns = 0

    def _cancel_other_calibs(self, keep: Optional[str] = None) -> None:
        if keep != "mounting" and bool(self.mounting.is_active):
            self.mounting.cancel()
            self._paused_mount = False
        if keep != "proportions":
            self.proportions.cancel_capture()
            self._paused_autobone = False
        if keep != "setup" and not bool(self.first_time_setup.isIdle):
            self.first_time_setup.cancel()
            self._paused_autobone = False

    def _auto_stop_calib(self, kind: str) -> None:
        self._stop_calib_rec()
        handlers = {
            "proportions": self.handle_proportions_action,
            "mounting": self.handle_mounting_action,
            "setup": self.handle_first_time_setup_action,
        }
        try:
            handlers[kind]("stop")
        except Exception as exc:
            _LOG.error("[IkHeadingManager] Auto-stop (%s): %s", kind, exc)
            self._paused_autobone = False
            self._paused_mount = False
            self._sync_calib_pause()

    def _build_otpe_u_nom_priors(self) -> tuple[Optional[np.ndarray], bool]:
        est = self.otpe
        if est is None:
            return None, False
        out = np.zeros((9, 6), dtype=np.float64)
        lc = 0
        for e in range(9):
            use_l = bool(est.is_edge_green(e)) or bool(est.is_edge_warm_trusted(e))
            if use_l:
                est.copy_edge_u(e, out[e])
            else:
                est.copy_edge_prior(e, out[e])
            lc += int(use_l)
        return out, lc > 0

    def _seed_calibrated_accel_polarity(
        self,
        o24_idx: Optional[np.ndarray],
        quarantined_mask: int,
        evaluated_mask: int,
        raw_slot_for_canonical: Optional[np.ndarray],
        roles_swapped: bool,
        binding_snapshot: Optional[Any] = None,
    ) -> int:
        if not self.shark_master_enabled:
            return 0
        changed_mask = self.accel_polarity.sync_bindings_from_skeleton(self.skeleton) if roles_swapped else 0
        if o24_idx is None or int(evaluated_mask) == 0:
            return changed_mask
        from shark_py.shark.calib_mounting import ContinuousMountingCalibrator

        skel_tr: list[Optional[Tracker]] = [None] * 11
        ContinuousMountingCalibrator.fillSkeletonTrackers11(self.skeleton, skel_tr)
        o24_arr = np.asarray(o24_idx, dtype=np.int32)
        raw_map = None if raw_slot_for_canonical is None else np.asarray(raw_slot_for_canonical, dtype=np.int32)
        n_c = min(int(o24_arr.size), len(skel_tr))
        eval_i = int(evaluated_mask)
        quar_i = int(quarantined_mask)
        for c in range(n_c):
            bit = 1 << c
            if (eval_i & bit) == 0:
                continue
            if roles_swapped or raw_map is None or c >= raw_map.size:
                target_slot = c
            else:
                target_slot = int(raw_map[c])
            if not (0 <= target_slot < len(skel_tr)):
                continue
            tr = skel_tr[target_slot]
            if tr is None or (not IkDefaults.is_physical_imu_with_accel(tr)):
                continue
            raw_idx = int(raw_map[c]) if (raw_map is not None and c < raw_map.size) else c
            if binding_snapshot is not None and 0 <= raw_idx < len(binding_snapshot.trackers):
                snap_tr = binding_snapshot.trackers[raw_idx]
                if snap_tr is not None:
                    cur_pv = getattr(getattr(tr, "device", None), "protocolVersion", -1)
                    cur_pv = cur_pv if (isinstance(cur_pv, int) and not isinstance(cur_pv, bool)) else -1
                    if (
                        snap_tr is not tr
                        or int(tr.accel_polarity_hw_gen) != int(binding_snapshot.hw_gen[raw_idx])
                        or cur_pv != int(binding_snapshot.proto_ver[raw_idx])
                    ):
                        continue
            quar_c = (quar_i & bit) != 0
            ik_def_op = 0 if quar_c else ik_math_o24_to_ik_defaults_o24(int(o24_arr[c]))
            prev_op = int(tr.accel_polarity_op)
            prev_trusted = bool(tr.accel_polarity_trusted)
            prev_cquar = bool(tr.accel_polarity_confirmed_quarantine)
            if target_slot < NUM_IMUS:
                self.accel_polarity.seed_calibrated_polarity(target_slot, tr, ik_def_op, quarantined=quar_c)
                if (
                    int(tr.accel_polarity_op) != prev_op
                    or bool(tr.accel_polarity_trusted) != prev_trusted
                    or bool(tr.accel_polarity_confirmed_quarantine) != prev_cquar
                ):
                    changed_mask |= 1 << target_slot
            else:
                tr.accel_polarity_op = ik_def_op
                tr.accel_polarity_trusted = not quar_c
                tr.accel_polarity_confirmed_quarantine = quar_c
        return changed_mask

    def handle_proportions_action(self, action: str, apply_mounting: bool = True, apply_swaps: bool = False) -> IkStatusSnapshot:
        act = action.lower()
        if act == "start":
            self._cancel_other_calibs("proportions")
            self.set_paused_for_auto_bone(True)
            self.proportions.start_capture()
            self._start_calib_rec("proportions")
        elif act == "stop":
            self._stop_calib_rec()
            from shark_py.shark.calib_mounting import ContinuousMountingCalibrator
            u_nom, use_l, prior_vmask, prior_r_old, prior_has_mnt = (
                ContinuousMountingCalibrator.extract_otpe_prior_context(self.otpe)
            )
            try:
                self.proportions.stop_and_solve(
                    self.skeleton,
                    yFloorM=0.0,
                    uNomPriors=u_nom,
                    usingLearnedU=use_l,
                    priorValidMask=prior_vmask,
                    priorRRightOld=prior_r_old,
                    priorHasMnt=prior_has_mnt,
                )
            finally:
                self.set_paused_for_auto_bone(False)
        elif act == "cancel":
            self._stop_calib_rec()
            self.proportions.cancel_capture()
            self.set_paused_for_auto_bone(False)
            self.session_shift.on_unpause_tracking()
        elif act == "apply":
            prop = self.proportions.lastProposal
            do_swaps = bool(apply_swaps) and bool(prop is not None and prop.swapCandidates)
            warm_start = self.proportions.get_last_solved_strap_warm_start(do_swaps)
            strap_gamma = self.proportions.get_last_solved_strap_gamma()
            raw_slot_map = self.proportions.get_last_raw_slot_for_canonical()
            q_mask = int(self.proportions.get_last_accel_polarity_quarantined_mask() or 0)
            o24_idx = self.proportions.get_last_accel_polarity_o24_idx()
            eval_mask = int(self.proportions.get_last_accel_polarity_evaluated_mask() or 0)
            pol_snap = self.proportions.get_last_polarity_binding_snapshot()
            had_mount = bool(prop.mountingAvailable) if prop is not None else False
            pre_slots = tuple(self.skeleton.imu_trackers) if do_swaps else None
            if self.proportions.apply_last_proposal(self.skeleton, applyMounting=apply_mounting, applySwaps=do_swaps):
                did_swap = bool(getattr(self.proportions, "last_applied_roles_swapped", False))
                self.otpe.set_nominal_priors_from_skeleton(self.skeleton)
                self.bg_ref.setBoneOffsetsFromSkeleton(self.skeleton)
                if apply_mounting and had_mount:
                    mnt_out = self.proportions.get_last_mounting_outcome_for_merge()
                    if mnt_out is not None:
                        from shark_py.shark.calib_mounting import ContinuousMountingCalibrator
                        ContinuousMountingCalibrator.merge_otpe_warm_start_from_outcome(
                            self.otpe, self.skeleton, mnt_out, warm_start, did_swap,
                            preserve_cold_warm_start=True,
                        )
                    elif (warm_start is not None and len(warm_start) > 0) or strap_gamma is not None:
                        if strap_gamma is not None:
                            keep_mask = None
                            if raw_slot_map is not None:
                                from shark_py.shark.calib_mounting import ContinuousMountingCalibrator
                                keep_mask = ContinuousMountingCalibrator.buildAllowKeepMask(
                                    raw_slot_map,
                                    rolesSwappedToCanonical=did_swap,
                                    accelPolarityQuarantinedMask=q_mask,
                                )
                            self.otpe.merge_warm_start_per_edge_guarded(
                                warm_start, strap_gamma=strap_gamma, skeleton=self.skeleton, allow_keep_mask=keep_mask,
                            )
                        elif warm_start is not None and len(warm_start) > 0:
                            self.otpe.load_warm_start_per_edge_guarded(warm_start)
                            self.otpe.capture_current_mount_rot_fix(self.skeleton)
                    self.on_mounting_reset(yaw_reset_included=True, clear_mounting_result=True, shark_calibrated=True)
                    self._seed_calibrated_accel_polarity(o24_idx, q_mask, eval_mask, raw_slot_map, did_swap, pol_snap)
                    self.session_shift.mark_calibrated_this_session()
                elif did_swap:
                    if pre_slots is not None:
                        post_slots = tuple(self.skeleton.imu_trackers)
                        for k in range(min(len(pre_slots), len(post_slots))):
                            if pre_slots[k] is not post_slots[k]:
                                self.otpe.reset_edges_touching_slot(k)
                    self.on_mounting_reset(yaw_reset_included=True, clear_mounting_result=True, shark_calibrated=False)
                    self._seed_calibrated_accel_polarity(o24_idx, q_mask, eval_mask, raw_slot_map, True, pol_snap)
                else:
                    self.analytical_spine.reset()
                    pol_changed_mask = self._seed_calibrated_accel_polarity(o24_idx, q_mask, eval_mask, raw_slot_map, False, pol_snap)
                    if pol_changed_mask != 0:
                        self._on_accel_polarity_changed(pol_changed_mask)
        elif act == "dismiss":
            self._update_cfg(lambda c: setattr(c, "proportionsPromptDismissed", True))
        return self.force_refresh_snapshot()

    def handle_mounting_action(self, action: str, apply_swaps: bool = False) -> IkStatusSnapshot:
        act = action.lower()
        if act == "start":
            self._cancel_other_calibs("mounting")
            self._paused_mount = True
            self._sync_calib_pause()
            self.mounting.start()
            self._start_calib_rec("mounting")
        elif act == "stop":
            self._stop_calib_rec()
            ok = False
            try:
                res = self.mounting.stop_and_apply(self.skeleton, self.otpe, applySwaps=apply_swaps)
                if getattr(res, "valid", False):
                    self.on_mounting_reset(yaw_reset_included=True, clear_mounting_result=False, shark_calibrated=True)
                    self._seed_calibrated_accel_polarity(
                        getattr(res, "accelPolarityO24Idx", None),
                        int(getattr(res, "accelPolarityQuarantinedMask", 0)),
                        int(getattr(res, "accelPolarityEvaluatedMask", 0)),
                        getattr(res, "rawSlotForCanonical", None),
                        bool(self.mounting.last_apply_did_swap),
                        getattr(res, "polarityBindingSnapshot", None),
                    )
                    self.session_shift.mark_calibrated_this_session()
                    ok = True
            finally:
                self._paused_mount = False
                self._sync_calib_pause()
                if not ok:
                    self.session_shift.on_unpause_tracking()
        elif act == "apply":
            res = self.mounting.apply_last_outcome_swaps(self.skeleton, self.otpe, applySwaps=apply_swaps)
            if apply_swaps and getattr(res, "valid", False):
                self.on_mounting_reset(yaw_reset_included=True, clear_mounting_result=False, shark_calibrated=True)
                self._seed_calibrated_accel_polarity(
                    getattr(res, "accelPolarityO24Idx", None),
                    int(getattr(res, "accelPolarityQuarantinedMask", 0)),
                    int(getattr(res, "accelPolarityEvaluatedMask", 0)),
                    getattr(res, "rawSlotForCanonical", None),
                    True,
                    getattr(res, "polarityBindingSnapshot", None),
                )
                self.session_shift.mark_calibrated_this_session()
        elif act == "cancel":
            self._stop_calib_rec()
            self.mounting.cancel()
            self._paused_mount = False
            self._sync_calib_pause()
            self.session_shift.on_unpause_tracking()
        return self.force_refresh_snapshot()

    def handle_first_time_setup_action(
        self,
        action: str,
        apply_mounting: bool = True,
        apply_swaps: Optional[bool] = None,
    ) -> IkStatusSnapshot:
        act = action.lower()
        if act == "start":
            self._cancel_other_calibs("setup")
            self.set_paused_for_auto_bone(True)
            self.first_time_setup.start(self.skeleton)
            self._start_calib_rec("setup")
        elif act == "stop":
            self._stop_calib_rec()
            try:
                self.first_time_setup.stop_and_solve(self.skeleton, self.otpe)
            finally:
                self.set_paused_for_auto_bone(False)
        elif act == "cancel":
            self._stop_calib_rec()
            self.first_time_setup.cancel()
            self.set_paused_for_auto_bone(False)
            self.session_shift.on_unpause_tracking()
        elif act == "apply":
            pre_slots = tuple(self.skeleton.imu_trackers)
            def _on_fts_mount() -> None:
                self.on_mounting_reset(yaw_reset_included=True, clear_mounting_result=False, shark_calibrated=True)
                fts_pol = self.first_time_setup.get_last_applied_polarity_handoff()
                if fts_pol is not None:
                    self._seed_calibrated_accel_polarity(*fts_pol)
                self.session_shift.mark_calibrated_this_session()
            def _on_fts_no_mount() -> None:
                post_slots = tuple(self.skeleton.imu_trackers)
                roles_changed = False
                for k in range(min(len(pre_slots), len(post_slots))):
                    if pre_slots[k] is not post_slots[k]:
                        roles_changed = True
                        self.otpe.reset_edges_touching_slot(k)
                if roles_changed:
                    self.on_mounting_reset(yaw_reset_included=True, clear_mounting_result=True, shark_calibrated=False)
                else:
                    self.live_swap.reset()
                    self._swap_dismissed = False
                    self._last_swap_ns = 0
                    self.analytical_spine.reset()
                    self.bg_ref.setBoneOffsetsFromSkeleton(self.skeleton)
                fts_pol = self.first_time_setup.get_last_applied_polarity_handoff()
                if fts_pol is not None:
                    pol_changed_mask = self._seed_calibrated_accel_polarity(*fts_pol)
                    if (not roles_changed) and pol_changed_mask != 0:
                        self._on_accel_polarity_changed(pol_changed_mask)
            self.first_time_setup.apply(
                self.skeleton,
                self.otpe,
                applyMounting=apply_mounting,
                applySwaps=apply_swaps,
                onMountingApplied=_on_fts_mount,
                onNoMountingApplied=_on_fts_no_mount,
            )
        return self.force_refresh_snapshot()

    def dismiss_shift_alert(self) -> IkStatusSnapshot:
        self.session_shift.dismiss()
        return self.force_refresh_snapshot()

    def dismiss_swap_alert(self) -> IkStatusSnapshot:
        self.live_swap.dismiss()
        self._swap_dismissed = True
        return self.force_refresh_snapshot()

    def apply_live_swap_fix(self) -> IkStatusSnapshot:
        alert = self.live_swap.active_alert
        if alert is not None:
            ra = int(alert.primary.roleA)
            rb = int(alert.primary.roleB)
            if 0 <= ra < NUM_IMUS and 0 <= rb < NUM_IMUS and ra != rb:
                ta = self.skeleton.imu_trackers[ra]
                tb = self.skeleton.imu_trackers[rb]
                if (
                    ta is not None
                    and tb is not None
                    and ta is not tb
                    and IkDefaults.is_physical_imu_with_accel(ta)
                    and IkDefaults.is_physical_imu_with_accel(tb)
                ):
                    pa, pb = ta.position, tb.position
                    ta.set_position_role(pb)
                    tb.set_position_role(pa)
                    self.skeleton.set_trackers([t for t in self.skeleton.pos_trackers if t is not None])
                    self.on_mounting_reset(yaw_reset_included=True, clear_mounting_result=True, shark_calibrated=False)
        return self.force_refresh_snapshot()

    def build_support_summary(self) -> str:
        cfg = self.config_manager.config
        imus = self.skeleton.imu_trackers
        lh = resolve_controller_tracker(self.skeleton, True, exclude=self.skeleton.r_hand_tracker)
        rh = resolve_controller_tracker(self.skeleton, False, exclude=lh)
        bg = self.bg_ref.getSnapshot()
        sh = self.session_shift.snapshot()
        bg_st = "OFF" if not bg.enabled else ("VALID" if bg.valid else ("WARMING" if bg.running else "IDLE"))
        q_cnt = bin((~int(self.accel_polarity.accel_trusted_mask)) & 0x1FF).count("1")
        b = lambda v: "true" if v else "false"
        os_f = {"windows": "windows", "darwin": "macos", "linux": "linux"}.get(platform.system().lower(), "other")
        lines = [
            "SHARK Support Summary",
            f"serverVersion={_DEFAULT_SERVER_VER} recorderVersion={_DEFAULT_REC_VER} osFamily={os_f}",
            (
                f"settings: sharkEnabled={b(cfg.sharkEnabled)} autoHeading={b(cfg.autoHeadingEnabled)} "
                f"strapAdapt={b(cfg.strapAdaptationEnabled)} spineIk={b(cfg.rigidSpineIkEnabled)} "
                f"k9Guard={b(cfg.poseDisagreementGuardEnabled)} onlineMount={b(cfg.onlineMountingEnabled)} "
                f"seatedDrift={b(cfg.seatedDriftEnabled)} bgRef={b(cfg.backgroundReferenceEstimatorEnabled)} "
                f"lowImpact={b(cfg.lowImpactScheduling)} stayAligned=false"
            ),
            (
                f"topology: activeImus={sum(1 for t in imus if t and t.send_data)} "
                f"hmd={'present' if (self.skeleton.head_tracker and self.skeleton.head_tracker.send_data) else 'none'} "
                f"leftController={'present' if lh else 'none'} rightController={'present' if rh else 'none'}"
            ),
            "imuTrackers:",
            *(
                f"  slot={i} role={_IMU_NAMES_9[i]} trackerId={self.resolve_anonymized_tracker_id(tr)}"
                for i, tr in enumerate(imus)
                if tr and tr.send_data
            ),
            (
                f"status: ahOperational={b(self.should_pause_stock_stay_aligned())} bgRefState={bg_st} "
                f"shiftDetected={b(bool(sh.shiftDetected))} "
                f"swapDetected={b(self.live_swap.active_alert is not None and not self._swap_dismissed)} "
                f"accelPolarityQuarantined={q_cnt} filteringWarning=false"
            ),
        ]
        return "\n".join(lines)

    def shutdown(self) -> None:
        self._shutdown_called = True
        try:
            self._stop_calib_rec()
            for fn in (
                self.mounting.cancel,
                self.proportions.cancel_capture,
                self.first_time_setup.shutdown,
                self.accel_polarity.reset,
                self.auto_heading.stop_worker,
                self.bg_ref.shutdown,
            ):
                try:
                    fn()
                except Exception:
                    pass
        finally:
            with self._exec_lock:
                sw, pe = self._swap_ex, self._persist_ex
                self._swap_ex = None
                self._persist_ex = None
            try:
                if sw is not None:
                    sw.shutdown(wait=True, cancel_futures=False)
            finally:
                try:
                    if pe is not None:
                        pe.shutdown(wait=True, cancel_futures=False)
                finally:
                    try:
                        self.live_swap.release_workspace()
                    except Exception:
                        pass

    def _build_snapshot(self) -> IkStatusSnapshot:
        cfg = self.config_manager.config
        ah_s = self.auto_heading.refresh_snapshot()
        st_s = self.otpe.last_snapshot
        self.analytical_spine.copy_latest_deltas(self._deltas_scratch)
        fs_hz = round((1e9 / self._ema_dt_ns) * 10.0) / 10.0 if (self._tick_samples >= 2 and self._ema_dt_ns > 0) else 200.0
        pg_s = int(self.high_disturbance.latest_damped_slot)
        pg_c = int(self.high_disturbance.latest_damped_count)
        pg_m = float(self.high_disturbance.latest_min_w)
        sd = self.auto_heading.get_seated_drift_telemetry()
        sh = self.session_shift.snapshot()
        sw = self.live_swap.active_alert
        sp = sw.primary if sw is not None else None
        om_offs = np.asarray(self.online_mounting.offsetsDeg, dtype=np.float32).copy()
        om_max = float(self.online_mounting.max_offset_deg() or 0.0)
        return IkStatusSnapshot(
            1,
            _DEFAULT_SERVER_VER,
            int(time.time() * 1000),
            ConfigView(
                cfg.autoHeadingEnabled,
                cfg.strapAdaptationEnabled,
                cfg.rigidSpineIkEnabled,
                self.spine_ik_mode,
                cfg.warmStartStraps,
                cfg.proportionsPromptDismissed,
                cfg.lowImpactScheduling,
                cfg.poseDisagreementGuardEnabled,
                cfg.onlineMountingEnabled,
                cfg.seatedDriftEnabled,
                cfg.backgroundReferenceEstimatorEnabled,
                cfg.sharkEnabled,
            ),
            ah_s,
            st_s,
            RigidSpineView(
                bool(self.analytical_spine.enabled),
                self.is_spine_ik_active(),
                self.spine_ik_mode,
                bool(self.analytical_spine.paused_for_auto_bone),
                float(self.analytical_spine.last_step_ms),
                float(fs_hz),
                self._deltas_scratch.astype(np.float64) * RAD_TO_DEG,
            ),
            HighDisturbanceTrackerFilterView(
                bool(self.high_disturbance.enabled),
                bool(self.high_disturbance.enabled) and not bool(self.high_disturbance.paused_for_calibration) and pg_c > 0 and pg_m < 0.999,
                pg_m,
                pg_c,
                _FILTER_LABELS[pg_s] if 0 <= pg_s < 9 else None,
            ),
            ProportionsView("UNSET", not cfg.proportionsPromptDismissed, "IDLE", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, False, None, None),
            RecorderView(False, 0.0, 0, None),
            _with_rec_meta(self.mounting.snapshot(), self._mount_rec),
            OnlineMountingView(
                bool(self.online_mounting.enabled),
                bool(self.online_mounting.enabled) and om_max > 0.05,
                float(self.online_mounting.acceptedSec),
                om_max,
                om_offs,
            ),
            self._build_tracker_visuals(ah_s),
            SeatedDriftView(
                bool(sd.enabled),
                bool(sd.seatedPostureActive),
                int(sd.activeSeatedCount),
                np.asarray(sd.estDriftDpm, float),
                np.asarray(sd.appliedSeatedDeg, float),
                np.asarray(sd.learnedAxisCount, np.int32),
                np.asarray(sd.bPcbNormDpm, float),
                np.asarray(sd.bWalkDpm, float),
            ),
            SessionShiftView(
                bool(sh.shiftDetected),
                bool(sh.dismissed),
                bool(sh.evaluated),
                float(sh.maxShiftDeg),
                str(sh.dominantCue),
                float(sh.activeElapsedS),
                float(sh.thresholdDeg),
            ),
            LiveSwapView(
                sw is not None and not self._swap_dismissed,
                self._swap_dismissed,
                sw.message if sw is not None else None,
                sp.label if sp is not None else None,
                int(sp.roleA) if sp is not None else -1,
                int(sp.roleB) if sp is not None else -1,
                float(sw.snrLr) if sw is not None else 0.0,
                float(sw.wSignedCm) if sw is not None else 0.0,
                float(sw.treeGapScore) if sw is not None else 0.0,
                list(sw.candidates) if sw is not None else [],
            ),
            _with_rec_meta(self.first_time_setup.snapshot(self.skeleton), self._setup_rec),
            self.bg_ref.getSnapshot(),
            False,
        )

    def _build_tracker_visuals(self, ah_s: Any) -> list[TrackerVisualView]:
        u6 = self._u6_scratch
        o = self.skeleton.offsets
        pt = self.skeleton.pos_trackers
        gr = self.skeleton.bone_global_rot
        hp = self.skeleton.bone_head_pos
        yaw9 = ah_s.applied_yaw_deg if ah_s is not None else np.zeros(9)
        ig = self.otpe.is_edge_green
        iw = self.otpe.is_edge_warm_trusted
        edge_ok = lambda idx: bool(ig(idx)) or bool(iw(idx))
        ch_tr = pt[4] if (pt[4] is not None and pt[4].send_data) else pt[3]
        specs = (
            ("HIP", BoneType.HIP, 7, pt[6], -1, (0.0, -0.5 * o[6], 0.055), 0.035, 0.055, 0.090, 0.055, 0),
            ("WAIST", BoneType.WAIST, 6, pt[5], -2, (0.0, -0.5 * o[5], 0.060), 0.040, 0.060, 0.110, 0.060, 1),
            ("CHEST", BoneType.CHEST, 5, ch_tr, -3, (0.0, -0.5 * o[3], -0.100), 0.060, 0.100, 0.150, -0.100, 2),
            ("LEFT_UPPER_LEG", BoneType.LEFT_UPPER_LEG, 11, pt[7], 2, (0.0, -0.5 * o[9], -0.055), 0.035, 0.055, 0.095, -0.055, 3),
            ("RIGHT_UPPER_LEG", BoneType.RIGHT_UPPER_LEG, 12, pt[8], 3, (0.0, -0.5 * o[9], -0.055), 0.035, 0.055, 0.095, -0.055, 4),
            ("LEFT_LOWER_LEG", BoneType.LEFT_LOWER_LEG, 15, pt[9], 4, (0.0, -0.5 * o[10], -0.035), 0.025, 0.035, 0.065, -0.035, 5),
            ("RIGHT_LOWER_LEG", BoneType.RIGHT_LOWER_LEG, 16, pt[10], 5, (0.0, -0.5 * o[10], -0.035), 0.025, 0.035, 0.065, -0.035, 6),
            ("LEFT_UPPER_ARM", BoneType.LEFT_UPPER_ARM, 25, pt[15], 6, (-0.065, -0.45 * o[16], 0.0), 0.035, 0.065, 0.095, 0.065, 7),
            ("RIGHT_UPPER_ARM", BoneType.RIGHT_UPPER_ARM, 26, pt[16], 7, (0.065, -0.45 * o[16], 0.0), 0.035, 0.065, 0.095, 0.065, 8),
        )
        out: list[TrackerVisualView] = []
        for bp, bt, bi, tr, e_i, nom, rmin, rdef, rmax, nz_nom, slot in specs:
            learned = False
            raw = np.array(nom, dtype=np.float64)
            if e_i >= 0 and (learned := edge_ok(e_i)):
                self.otpe.copy_edge_u(e_i, u6)
                raw = np.array((-u6[3], -u6[4], -u6[5]))
            elif e_i in (-2, -3) and (learned := edge_ok(1)):
                self.otpe.copy_edge_u(1, u6)
                raw = np.array((-u6[0], -u6[1], -u6[2])) if e_i == -2 else np.array((-u6[3], -o[3] - u6[4], -u6[5]))
            elif e_i == -1:
                use_l = edge_ok(2)
                use_r = edge_ok(3)
                gw = edge_ok(0)
                learned = use_l or use_r or gw
                if use_l or use_r:
                    acc = np.zeros(3)
                    c = 0
                    for ee, sx in ((2, -0.5 * o[8]), (3, 0.5 * o[8])):
                        if use_l if ee == 2 else use_r:
                            self.otpe.copy_edge_u(ee, u6)
                            acc += (sx - u6[0], -o[6] - u6[1], -u6[2])
                            c += 1
                    raw = acc / max(1, c)
                elif gw:
                    self.otpe.copy_edge_u(0, u6)
                    raw = np.array((-u6[0], -u6[1], -u6[2]))
            bq = gr[bi]
            bw, bx, by, bz = float(bq[0]), float(bq[1]), float(bq[2]), float(bq[3])
            if tr is not None:
                pw = qnorm_s(*qmul_s(
                    tr.world_heading_fix[0], tr.world_heading_fix[1], tr.world_heading_fix[2], tr.world_heading_fix[3],
                    tr.raw_rot[0], tr.raw_rot[1], tr.raw_rot[2], tr.raw_rot[3],
                ))
                pl = qnorm_s(*qmul_s(*qinv_s(bw, bx, by, bz), *pw))
                nx, _, nz = qrot_s(*pl, 0.0, 0.0, 1.0)
                nl = math.hypot(nx, nz)
                nx, nz = (nx / nl, nz / nl) if nl > 1e-4 else (0.0, 1.0 if nz_nom >= 0.0 else -1.0)
                dot = raw[0] * nx + raw[2] * nz
                rv = max(rmin, min(rmax, dot)) if (learned and dot > 0.0) else rdef
                vis = np.array((rv * nx, raw[1], rv * nz), dtype=np.float64)
            else:
                pw = (bw, bx, by, bz)
                pl = (1.0, 0.0, 0.0, 0.0)
                vis = raw
            out.append(TrackerVisualView(
                bp, bt.name, tr is not None and tr.send_data, learned, vis,
                hp[bi] + qrot_s(bw, bx, by, bz, vis[0], vis[1], vis[2]),
                np.array((pw[1], pw[2], pw[3], pw[0])),
                np.array((pl[1], pl[2], pl[3], pl[0])),
                float(yaw9[slot]),
            ))
        return out

    for _cc, _sc in (("configManager", "config_manager"), ("trackerAccelPolarityMonitor", "accel_polarity"), ("trackerPositionEstimator", "otpe"), ("autoHeading", "auto_heading"), ("highDisturbanceFilter", "high_disturbance"), ("analyticalSpine", "analytical_spine"), ("hmdRecenterGuard", "hmd_recenter_guard"), ("onlineMounting", "online_mounting"), ("sessionShiftDetector", "session_shift"), ("liveSwapMonitor", "live_swap"), ("firstTimeSetup", "first_time_setup"), ("backgroundReferenceEstimator", "bg_ref"), ("latestSnapshot", "latest_snapshot")):
        locals()[_cc] = property(lambda self, _s=_sc: getattr(self, _s))
    for _cc, _sc in (("isSharkMountingCalibrated", "is_shark_mounting_calibrated"), ("getOnlineMountYawResetOffsetRad", "get_online_mount_yaw_reset_offset_rad"), ("resolveAnonymizedTrackerId", "resolve_anonymized_tracker_id"), ("applyConfigToModules", "apply_config_to_modules"), ("shouldPauseStockStayAligned", "should_pause_stock_stay_aligned"), ("isTrackerControlledBySharkOperational", "is_tracker_controlled_by_shark_operational"), ("isTrackerControlledByShark", "is_tracker_controlled_by_shark"), ("getDownstreamYawRadForTracker", "get_downstream_yaw_rad_for_tracker"), ("preUpdatePose", "pre_update_pose"), ("applyAutoHeadingDownstream", "apply_auto_heading_downstream"), ("applySpineIk", "apply_spine_ik"), ("isSpineIkActive", "is_spine_ik_active"), ("didSpineIkModifyBones", "did_spine_ik_modify_bones"), ("writeActiveSpineDeltasTo", "write_active_spine_deltas_to"), ("postUpdatePose", "post_update_pose"), ("onFullReset", "on_full_reset"), ("onYawReset", "on_yaw_reset"), ("onMountingReset", "on_mounting_reset"), ("onRecenterShift", "on_recenter_shift"), ("onUnpauseTracking", "on_unpause_tracking"), ("setPausedForAutoBone", "set_paused_for_auto_bone"), ("forceRefreshSnapshot", "force_refresh_snapshot"), ("evaluateLiveAlertsNow", "evaluate_live_alerts_now"), ("updateConfigPatch", "update_config_patch"), ("resetStrapsCold", "reset_straps_cold"), ("resetAllLearnedState", "reset_all_learned_state"), ("handleProportionsAction", "handle_proportions_action"), ("handleMountingAction", "handle_mounting_action"), ("handleFirstTimeSetupAction", "handle_first_time_setup_action"), ("dismissShiftAlert", "dismiss_shift_alert"), ("dismissSwapAlert", "dismiss_swap_alert"), ("applyLiveSwapFix", "apply_live_swap_fix"), ("buildSupportSummary", "build_support_summary")):
        locals()[_cc] = locals()[_sc]
    onPauseTracking = lambda self: self.set_paused_for_tracking(True)


# -- Compiled replay frame loop (CONTRACT_V3 Sec 1-3) ---------
# All NamedTuples in JIT signatures live strictly in imported library modules
# (never in replay_runner.py / cli.py) to satisfy the Numba .nbc cache guard.
from typing import NamedTuple as _NamedTuple
from numba import njit as _njit

from shark_py.io.slimebin_feeder import SlimebinArrays
from shark_py.slimevr.human_skeleton import SkeletonState
from shark_py.slimevr.leg_tweaks import (
    LegTweaksState,
    make_leg_tweaks_state as _make_lt_state,
)
from shark_py.slimevr.stay_aligned import (
    StayAlignedState,
    make_stay_aligned_state as _make_sa_state,
)
from shark_py.slimevr.tracker import TrackerSoA
from shark_py.shark.analytical_smooth_spine import SpineState
from shark_py.shark import (
    auto_heading_recovery as _ahr_mod,
    bg_reference_estimator as _bg_mod,
    high_disturbance_filter as _k9_mod,
    online_mounting as _om_mod,
    otpe as _otpe_mod,
    seated_lying_drift as _sd_mod,
)
from shark_py.shark.auto_heading_recovery import (
    AHR_F_LAST_UP_FRAC as _AHR_F_UPF,
    AHR_I_RING5_N as _AHR_I_R5N,
    AHR_U_ENABLED as _AHR_U_EN,
    AHR_U_HAS_NET as _AHR_U_NET,
    AHR_U_PAUSED_CALIB as _AHR_U_PCAL,
    AHR_U_PAUSED_TRACK as _AHR_U_PTRK,
    AhrState,
    MIN_5HZ_FRAMES as _AHR_MIN_5HZ,
    SAMPLE_DT_5 as _AHR_DT5,
    UPRIGHT_FRAC_MIN as _AHR_UP_MIN,
    ahr_comb_tgt_slot_njit as _ahr_comb_tgt_slot_njit,
)
from shark_py.shark.bg_reference_estimator import BgRefState
from shark_py.shark.high_disturbance_filter import K9State
from shark_py.shark.hmd_recenter_guard import HmdRecenterState
from shark_py.shark.live_swap_monitor import LiveSwapState
from shark_py.shark.online_mounting import OmState
from shark_py.shark.otpe import OtpeState
from shark_py.shark.replay_loop_kernel import (
    CFG_F_BG_STRIDE_S, CFG_F_LEN, CFG_F_TR_STEP, CFG_F_TR_T0, CFG_F_TR_T1, CFG_F_YAW_D_BASE,
    CFG_I_ASYNC_SWAP, CFG_I_BG_EN, CFG_I_DUMP_LV2, CFG_I_ENFORCE_C, CFG_I_IS_6T, CFG_I_LEN,
    CFG_I_LT_EN, CFG_I_REF_SEEDED, CFG_I_RUN_SA, CFG_I_SHARK_EN, CFG_I_SKEL_HAS_LH, CFG_I_SKEL_HAS_RH, CFG_I_TRACE_EN,
    EVT_AH_TINYORI, EVT_BGREF_APPLY, EVT_BGREF_TRIGGER, EVT_DONE,
    EVT_PAUSE_CHANGE, EVT_POLARITY_CHANGED, EVT_RECENTER_SYNC, EVT_RESET, EVT_SWAP_EVAL,
    PHASE_POST_AH_INFER, PHASE_POST_BGREF_APPLY, PHASE_POST_BGREF_TRIGGER,
    PHASE_POST_POLARITY_CHANGED, PHASE_POST_RECENTER_SYNC,
    PHASE_POST_SWAP_EVAL, PHASE_START,
    RUN_F_AGE9_BASE, RUN_F_AWORLD_BASE, RUN_F_COS_PSI_BASE, RUN_F_CUR_DT_S, RUN_F_CUR_HMD_AGE,
    RUN_F_CUR_SDT_S, RUN_F_CUR_T_S, RUN_F_LEN, RUN_F_NEXT_BG_S, RUN_F_NEXT_INFER_S, RUN_F_NEXT_SWAP_S,
    RUN_F_RADJ_BASE, RUN_F_REC_DATA_BASE, RUN_F_SIN_PSI_BASE, RUN_F_SLIP_T_BASE, RUN_F_TR_LAST_T,
    RUN_I_AH_INGEST_CALLS, RUN_I_AH_STATE_CODE, RUN_I_AH_SVF_BAND_OK, RUN_I_BG_HAS_PENDING,
    RUN_I_BG_IN_FLIGHT, RUN_I_BG_PUBLISH_AT_NS, RUN_I_COMP_LT_CALLS, RUN_I_CUR_F, RUN_I_CUR_FLAGS,
    RUN_I_CUR_NOW_NS, RUN_I_CUR_RC, RUN_I_CUR_STAB, RUN_I_FEED_CALLS, RUN_I_LEN, RUN_I_LOG_CAP,
    RUN_I_OTPE_CALLS, RUN_I_OUT_IDX, RUN_I_POL_CHANGED_MASK, RUN_I_PREV_NS, RUN_I_PREV_RC, RUN_I_REC_COUNT,
    RUN_I_REC_FRAME_BASE, RUN_I_RESUME_PHASE, RUN_I_SKEL_CALLS, RUN_I_SLIP_COUNT, RUN_I_SLIP_EDGE_BASE,
    RUN_I_SPINE_CALLS, RUN_I_TR_COUNT, RUN_I_TR_EMITTED,
    TRACE_F64_COLS, TRACE_I64_COLS,
    step_chunk_njit as _step_chunk_kernel_njit,
)
from shark_py.shark.seam_abi import SeamRuntime, verify_module_constants
from shark_py.shark.seated_lying_drift import SeatedDriftState
from shark_py.shark.session_shift_detector import ShiftDetectorState
from shark_py.shark.tracker_accel_polarity import (
    AccelPolarityState,
    make_accel_polarity_state as _make_ap_state,
)

_SEAM_CONSTANTS_VERIFIED = False
_SEAM_VERIFY_LOCK = threading.Lock()


def _ensure_seam_constants_verified() -> None:
    global _SEAM_CONSTANTS_VERIFIED
    if _SEAM_CONSTANTS_VERIFIED:
        return
    with _SEAM_VERIFY_LOCK:
        if not _SEAM_CONSTANTS_VERIFIED:
            verify_module_constants({
                "otpe": _otpe_mod,
                "auto_heading_recovery": _ahr_mod,
                "seated_lying_drift": _sd_mod,
                "high_disturbance_filter": _k9_mod,
                "online_mounting": _om_mod,
                "bg_reference_estimator": _bg_mod,
            })
            _SEAM_CONSTANTS_VERIFIED = True


class PipelineBundle(_NamedTuple):
    """Python-side module handles for replay boundary work."""
    trk: TrackerSoA
    skel: SkeletonState
    sa: StayAlignedState
    lt: LegTweaksState
    otpe: OtpeState
    sd: SeatedDriftState
    ahr: AhrState
    k9: K9State
    om: OmState
    sp: SpineState
    hrg: HmdRecenterState
    ap: AccelPolarityState
    sh: ShiftDetectorState
    sw: LiveSwapState
    bg: BgRefState
    feb: FrontEndBusState
    ps: PostureState


def build_pipeline_bundle(skel: HumanSkeleton, mgr: Any) -> PipelineBundle:
    """Assemble PipelineBundle from HumanSkeleton + IkHeadingManager / ReplayIkHeadingManager."""
    bg_obj = mgr.bg_ref
    if hasattr(bg_obj, "ensureBuffersAllocated"):
        bg_obj.ensureBuffersAllocated()
    elif hasattr(bg_obj, "ensure_buffers_allocated"):
        bg_obj.ensure_buffers_allocated()
    sa_st = skel.stay_aligned.state if (skel.stay_aligned is not None and hasattr(skel.stay_aligned, "state")) else _make_sa_state()
    lt_st = skel.leg_tweaks.state if (skel.leg_tweaks is not None and hasattr(skel.leg_tweaks, "state")) else _make_lt_state()
    ap_obj = getattr(mgr, "accel_polarity", None)
    ap_st = ap_obj.state if (ap_obj is not None and hasattr(ap_obj, "state")) else _make_ap_state(enabled=False)
    feb_obj = getattr(mgr, "front_end_bus", None)
    feb_st = feb_obj.state if (feb_obj is not None and hasattr(feb_obj, "state")) else _make_feb_state()
    ps_obj = getattr(mgr, "posture_state", None)
    ps_st = ps_obj.state if (ps_obj is not None and hasattr(ps_obj, "state")) else _make_ps_state()
    return PipelineBundle(
        skel.trk_soa, skel.state, sa_st, lt_st,
        mgr.otpe.state, mgr.auto_heading.seated_lying_drift.state, mgr.auto_heading.state,
        mgr.high_disturbance.state, mgr.online_mounting.state, mgr.analytical_spine.state,
        mgr.hmd_recenter_guard.state, ap_st, mgr.session_shift.state, mgr.live_swap.state,
        bg_obj.state, feb_st, ps_st,
    )


def build_seam_runtime(bundle: PipelineBundle) -> SeamRuntime:
    """Validate seam ABI constants/arrays and build a GC-safe SeamRuntime for ``bundle``."""
    _ensure_seam_constants_verified()
    addrs = (
        _otpe_mod.get_otpe_cfunc_addr(),
        _sd_mod.get_sd_cfunc_addr(),
        _ahr_mod.get_ahr_cfunc_addr(),
        _k9_mod.get_k9_cfunc_addr(),
        _om_mod.get_om_cfunc_addr(),
        _bg_mod.get_bg_ingest_cfunc_addr(),
    )
    return SeamRuntime(bundle, addrs)


@_njit(nogil=True, cache=True)
def _compute_ah_state_code_njit(ahr: AhrState) -> int:
    if ahr.u8[_AHR_U_EN] == 0 or ahr.u8[_AHR_U_PCAL] != 0 or ahr.u8[_AHR_U_PTRK] != 0 or ahr.u8[_AHR_U_NET] == 0:
        return -1
    if float(ahr.i64[_AHR_I_R5N]) * _AHR_DT5 < float(_AHR_MIN_5HZ) * _AHR_DT5:
        return 0
    if ahr.f64[_AHR_F_UPF] < _AHR_UP_MIN:
        return 3
    ma = 0.0
    mt = 0.0
    for k in range(9):
        va = abs(ahr.applied_deg[k])
        vt = abs(_ahr_comb_tgt_slot_njit(ahr, k))
        if va > ma:
            ma = va
        if vt > mt:
            mt = vt
    return 1 if (ma > 0.5 or mt > 0.5) else 2


def step_chunk_njit(
    trk: TrackerSoA, skel: SkeletonState, sa: StayAlignedState, lt: LegTweaksState, otpe: OtpeState,
    sd: SeatedDriftState, ahr: AhrState, k9: K9State, om: OmState, sp: SpineState,
    hrg: HmdRecenterState, sh: ShiftDetectorState, sw: LiveSwapState, bg: BgRefState,
    sb: SlimebinArrays, out: Any, f_start: int, f_end: int, stride: int,
    cfg_i64: np.ndarray, cfg_f64: np.ndarray, run_i64: np.ndarray, run_f64: np.ndarray,
    trace_f64: np.ndarray, trace_i64: np.ndarray,
    decision_identity: Any = None, decision_yaw: Any = None,
    seam_addrs: Any = None, seam_ptrs: Any = None,
    feb: Optional[FrontEndBusState] = None, ps: Optional[PostureState] = None,
    ap: Optional[AccelPolarityState] = None,
) -> tuple[int, int]:
    """Backward-compatible entry delegating to decoupled replay_loop_kernel.step_chunk_njit."""
    feb_st = _make_feb_state() if feb is None else feb
    ps_st = _make_ps_state() if ps is None else ps
    ap_st = _make_ap_state(enabled=False) if ap is None else ap
    if seam_addrs is None or seam_ptrs is None:
        tmp_b = PipelineBundle(
            trk, skel, sa, lt, otpe, sd, ahr, k9, om, sp, hrg, ap_st, sh, sw, bg,
            feb_st, ps_st,
        )
        rt = build_seam_runtime(tmp_b)
        seam_addrs, seam_ptrs = rt.addrs, rt.ptrs
    return _step_chunk_kernel_njit(
        trk, skel, sa, lt, otpe, sd, ahr, k9, om, sp, hrg, sh, sw, bg, feb_st, ps_st, ap_st,
        sb, out, f_start, f_end, stride, cfg_i64, cfg_f64, run_i64, run_f64,
        trace_f64, trace_i64, decision_identity, decision_yaw, seam_addrs, seam_ptrs,
    )


__all__ = [
    "CFG_F_BG_STRIDE_S", "CFG_F_LEN", "CFG_F_TR_STEP", "CFG_F_TR_T0", "CFG_F_TR_T1", "CFG_F_YAW_D_BASE",
    "CFG_I_ASYNC_SWAP", "CFG_I_BG_EN", "CFG_I_DUMP_LV2", "CFG_I_ENFORCE_C", "CFG_I_IS_6T", "CFG_I_LEN",
    "CFG_I_LT_EN", "CFG_I_REF_SEEDED", "CFG_I_RUN_SA", "CFG_I_SHARK_EN", "CFG_I_SKEL_HAS_LH", "CFG_I_SKEL_HAS_RH", "CFG_I_TRACE_EN",
    "ConfigView", "EVT_AH_TINYORI", "EVT_BGREF_APPLY", "EVT_BGREF_TRIGGER", "EVT_DONE",
    "EVT_PAUSE_CHANGE", "EVT_POLARITY_CHANGED", "EVT_RECENTER_SYNC", "EVT_RESET", "EVT_SWAP_EVAL",
    "FirstTimeSetupView", "HighDisturbanceTrackerFilterView", "IkDefaults", "IkHeadingConfig", "IkHeadingConfigManager",
    "IkHeadingManager", "IkStatusSnapshot", "IkThreadSchedulerHook", "LiveSwapView", "OnlineMountingView",
    "PHASE_POST_AH_INFER", "PHASE_POST_BGREF_APPLY", "PHASE_POST_BGREF_TRIGGER",
    "PHASE_POST_POLARITY_CHANGED", "PHASE_POST_RECENTER_SYNC",
    "PHASE_POST_SWAP_EVAL", "PHASE_START", "PipelineBundle", "ProportionsView",
    "RUN_F_AGE9_BASE", "RUN_F_AWORLD_BASE", "RUN_F_COS_PSI_BASE", "RUN_F_CUR_DT_S", "RUN_F_CUR_HMD_AGE",
    "RUN_F_CUR_SDT_S", "RUN_F_CUR_T_S", "RUN_F_LEN", "RUN_F_NEXT_BG_S", "RUN_F_NEXT_INFER_S", "RUN_F_NEXT_SWAP_S",
    "RUN_F_RADJ_BASE", "RUN_F_REC_DATA_BASE", "RUN_F_SIN_PSI_BASE", "RUN_F_SLIP_T_BASE", "RUN_F_TR_LAST_T",
    "RUN_I_AH_INGEST_CALLS", "RUN_I_AH_STATE_CODE", "RUN_I_AH_SVF_BAND_OK", "RUN_I_BG_HAS_PENDING",
    "RUN_I_BG_IN_FLIGHT", "RUN_I_BG_PUBLISH_AT_NS", "RUN_I_COMP_LT_CALLS", "RUN_I_CUR_F", "RUN_I_CUR_FLAGS",
    "RUN_I_CUR_NOW_NS", "RUN_I_CUR_RC", "RUN_I_CUR_STAB", "RUN_I_FEED_CALLS", "RUN_I_LEN", "RUN_I_LOG_CAP",
    "RUN_I_OTPE_CALLS", "RUN_I_OUT_IDX", "RUN_I_POL_CHANGED_MASK", "RUN_I_PREV_NS", "RUN_I_PREV_RC", "RUN_I_REC_COUNT",
    "RUN_I_REC_FRAME_BASE", "RUN_I_RESUME_PHASE", "RUN_I_SKEL_CALLS", "RUN_I_SLIP_COUNT", "RUN_I_SLIP_EDGE_BASE",
    "RUN_I_SPINE_CALLS", "RUN_I_TR_COUNT", "RUN_I_TR_EMITTED",
    "RecorderView", "RigidSpineView", "SeatedDriftView", "SessionShiftView", "SetupSummaryView",
    "TRACE_F64_COLS", "TRACE_I64_COLS", "TrackerIdAssignResult", "TrackerVisualView", "UnassignedMappingView",
    "build_pipeline_bundle", "build_seam_runtime", "step_chunk_njit",
]
