"""SHARK IkDefaults, IkHeadingConfigManager, and IkHeadingManager (0b6adc1a4)."""
from __future__ import annotations

import dataclasses, hashlib, importlib, json, logging, math, os, platform, secrets, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, make_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence
import numpy as np
from shark_py.shark.arm_acquisition import heading_consumer_yaw
from shark_py.shark.ik_capture_buffer import resolve_controller_tracker
from shark_py.slimevr.bone import BoneType
from shark_py.slimevr.human_skeleton import HumanSkeleton
from shark_py.slimevr.math_quat import DEG_TO_RAD, RAD_TO_DEG, Vector3, qinv_s, qmul_s, qnorm_s, qrot_s
from shark_py.slimevr.tracker import EDGE_HIP_CHEST_DIRECT, NUM_EDGES, NUM_IMUS, O24_COUNT, O24_PERM, O24_SIGN, SPINE_OUT_DIM, TOTAL_EDGE_SLOTS, Tracker, apply_o24_vec3

try: import yaml as _yaml
except ImportError: _yaml = None

_LOG = logging.getLogger(__name__)
_DEFAULT_SERVER_VER, _DEFAULT_REC_VER = "unknown", 1
_BODY_TPOS = (6, 5, 4, 3, 7, 8, 9, 10, 11, 12, 15, 16, 13, 14)
_IMU_NAMES_9 = ("HIP", "WAIST", "CHEST", "LEFT_UPPER_LEG", "RIGHT_UPPER_LEG", "LEFT_LOWER_LEG", "RIGHT_LOWER_LEG", "LEFT_UPPER_ARM", "RIGHT_UPPER_ARM")
_FILTER_LABELS = ("HIP", "WAIST", "CHEST", "L_THIGH", "R_THIGH", "L_SHIN", "R_SHIN", "L_UA", "R_UA")
_FALLBACK_EDGES = {"HIP->WAIST": 0, "WAIST->CHEST": 1, "HIP->L_TH": 2, "HIP->R_TH": 3, "L_TH->L_SH": 4, "R_TH->R_SH": 5, "CH->L_UA": 6, "CH->R_UA": 7, "HIP->CHEST": 8}
_SHARK_MODS = {
    "TrackerAccelPolarityMonitor": "shark_py.shark.tracker_accel_polarity", "OnlineTrackerPositionEstimator": "shark_py.shark.otpe", "AutoHeadingRecovery": "shark_py.shark.auto_heading_recovery",
    "HighDisturbanceTrackerFilter": "shark_py.shark.high_disturbance_filter", "AnalyticalSmoothSpine": "shark_py.shark.analytical_smooth_spine", "HmdRecenterGuard": "shark_py.shark.hmd_recenter_guard",
    "PhysicsProportionsCalibrator": "shark_py.shark.calib_proportions", "ContinuousMountingCalibrator": "shark_py.shark.calib_mounting", "OnlineMountingEstimator": "shark_py.shark.online_mounting",
    "SessionShiftDetector": "shark_py.shark.session_shift_detector", "LiveSwapMonitor": "shark_py.shark.live_swap_monitor", "FirstTimeSetupCalibrator": "shark_py.shark.calib_first_time_setup", "BackgroundReferenceEstimator": "shark_py.shark.bg_reference_estimator",
}

def _load_cls(name: str) -> Any: return getattr(importlib.import_module(_SHARK_MODS[name]), name)
def _ga(obj: Any, *names: str, default: Any = None) -> Any:
    for n in names:
        if hasattr(obj, n): return getattr(obj, n)
    return default
def _sa(obj: Any, names: tuple[str, ...], val: Any) -> None:
    for n in names:
        if hasattr(obj, n): setattr(obj, n, val); return
    setattr(obj, names[0], val)
def _cm(obj: Any, names: tuple[str, ...], *args: Any, **kwargs: Any) -> Any:
    for n in names:
        if callable(fn := getattr(obj, n, None)): return fn(*args, **kwargs)
    return None

class IkDefaults:
    """Shared slot indices, O_24 helpers (from tracker.py), and tracker predicates."""
    IMU_HIP, IMU_WAIST, IMU_CHEST, IMU_L_THIGH, IMU_R_THIGH, IMU_L_SHIN, IMU_R_SHIN, IMU_L_UA, IMU_R_UA = range(9)
    NUM_IMUS, NUM_EDGES, EDGE_HIP_CHEST_DIRECT, TOTAL_EDGE_SLOTS, SPINE_OUT_DIM = NUM_IMUS, NUM_EDGES, EDGE_HIP_CHEST_DIRECT, TOTAL_EDGE_SLOTS, SPINE_OUT_DIM
    DEG_TO_RAD, RAD_TO_DEG, SPINE_MODE_ANALYTICAL = DEG_TO_RAD, RAD_TO_DEG, "ANALYTICAL"
    MAX_PACKET_AGE_MS, MIN_EDGE_INFO, UPRIGHT_FRAC_MIN, MAX_SLEW_DEG_PER_S = 50.0, 180.0, 0.45, 0.5
    POST_SIT_BURST_SLEW_DEG_PER_S, POST_SIT_RESCUE_WINDOW_S, POST_SIT_BURST_WINDOW_S = 1.5, 60.0, 45.0
    POST_SIT_MIN_INFO, POST_SIT_MIN_DRIFT_DEG, SUSTAINED_NON_UPRIGHT_MIN_S, MHE_GAIN = 450.0, 15.0, 30.0, 0.12
    O24_COUNT, O24_IDENTITY, O24_RZ_90, O24_RZ_180, O24_RZ_270, O24_PERM, O24_SIGN = O24_COUNT, 0, 1, 2, 3, O24_PERM, O24_SIGN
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
        for _attr, _kw, _cls in (("accel_polarity", "trackerAccelPolarityMonitor", "TrackerAccelPolarityMonitor"), ("otpe", "trackerPositionEstimator", "OnlineTrackerPositionEstimator"), ("high_disturbance", "highDisturbanceFilter", "HighDisturbanceTrackerFilter"), ("hmd_recenter_guard", "hmdRecenterGuard", "HmdRecenterGuard"), ("proportions", "proportions", "PhysicsProportionsCalibrator"), ("mounting", "mounting", "ContinuousMountingCalibrator"), ("online_mounting", "onlineMounting", "OnlineMountingEstimator"), ("session_shift", "sessionShiftDetector", "SessionShiftDetector"), ("live_swap", "liveSwapMonitor", "LiveSwapMonitor"), ("first_time_setup", "firstTimeSetup", "FirstTimeSetupCalibrator")):
            setattr(self, _attr, kw.get(_kw) or _load_cls(_cls)())
        self.auto_heading = kw.get("autoHeading") or _load_cls("AutoHeadingRecovery")(self.otpe)
        self.analytical_spine = kw.get("analyticalSpine") or _load_cls("AnalyticalSmoothSpine")(skeleton, auto_heading_provider=lambda: self.auto_heading, disturbance_filter_provider=lambda: self.high_disturbance, online_mounting_provider=lambda: self.online_mounting)
        self.bg_ref = kw.get("backgroundReferenceEstimator") or _load_cls("BackgroundReferenceEstimator")(startBackgroundWorker=self._start_bg)

        self.spine_ik_mode, self.max_calib_duration_ns, self.shark_master_enabled, self.shark_mounting_calibrated = IkDefaults.SPINE_MODE_ANALYTICAL, self.MAX_CALIB_DURATION_NS, True, False
        self._mount_gen = self._strap_gen = self._calib_start_ns = self._last_snap_ns = self._prev_pre_ns = self._ema_dt_ns = self._tick_samples = self._last_swap_ns = 0
        self._otpe_online_u_buf, self._last_synced_online_strap_ver = np.zeros(TOTAL_EDGE_SLOTS * 6, dtype=np.float64), -1
        self._active_calib: Optional[str] = None; self._hmd_guard_clean = True
        self._paused_autobone = self._paused_mount = self._swap_dismissed = self._swap_in_flight = self._shutdown_called = False
        self._prop_rec = self._mount_rec = self._setup_rec = _EMPTY_REC
        self._id_lock, self._swap_lock, self._exec_lock = threading.RLock(), threading.Lock(), threading.Lock()
        self._id_salt, self._id_map = "", {}
        self._deltas_scratch, self._u6_scratch, self._body_scratch = np.zeros(SPINE_OUT_DIM, dtype=np.float32), np.zeros(6), []
        self._persist_ex: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(max_workers=1, thread_name_prefix="IkConfigPersist")
        self._swap_ex: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(max_workers=1, thread_name_prefix="IkSwapMonitor") if self._start_bg else None

        cfg = self.config_manager.load()
        with self._id_lock: self._id_salt, self._id_map = cfg.trackerIdSalt, dict(cfg.trackerIdMap)
        _cm(self.otpe, ("set_nominal_priors_from_skeleton", "setNominalPriorsFromSkeleton"), skeleton)
        _cm(self.bg_ref, ("set_bone_offsets_from_skeleton", "setBoneOffsetsFromSkeleton"), skeleton)
        _cm(self.otpe, ("set_persist_callback", "setPersistCallback"), self._persist_straps_async)
        if cfg.warmStartStraps and cfg.savedStrapOffsets and not _cm(self.otpe, ("load_warm_start_per_edge_guarded", "loadWarmStartPerEdgeGuarded"), cfg.savedStrapOffsets):
            self._update_cfg(lambda c: (c.savedStrapOffsets.clear(), setattr(c, "savedStrapTimestampMs", 0)))
        _cm(self.otpe, ("capture_current_mount_rot_fix", "captureCurrentMountRotFix"), skeleton)
        _cm(self.online_mounting, ("set_persist_callback", "setPersistCallback"), self._persist_mount_async)
        if cfg.savedMountingOffsetsDeg and not _cm(self.online_mounting, ("load_saved_offsets_deg", "loadSavedOffsetsDeg"), cfg.savedMountingOffsetsDeg):
            self._update_cfg(lambda c: (c.savedMountingOffsetsDeg.clear(), setattr(c, "savedMountingTimestampMs", 0)))
        self.apply_config_to_modules(cfg)
        if self._start_bg:
            _cm(self.auto_heading, ("start_worker", "startWorker"))
            if bool(getattr(self.bg_ref, "enabled", False)): _cm(self.bg_ref, ("start_worker", "startWorker"))
        self.latest_snapshot: IkStatusSnapshot = self._build_snapshot()

    def __enter__(self) -> IkHeadingManager: return self
    def __exit__(self, *_a: Any) -> None: self.shutdown()
    def _submit_persist(self, fn: Callable[[], None]) -> None:
        with self._exec_lock:
            if self._persist_ex is not None and not self._shutdown_called:
                try: self._persist_ex.submit(fn)
                except RuntimeError: pass
    def _update_cfg(self, mut: Callable[[IkHeadingConfig], None]) -> IkHeadingConfig:
        def _w(c: IkHeadingConfig) -> None:
            mut(c)
            with self._id_lock: c.trackerIdSalt, c.trackerIdMap = self._id_salt, dict(self._id_map)
        return self.config_manager.update(_w)
    def _persist_straps_async(self, m: Mapping[str, Sequence[float]]) -> None:
        snap, ts, gen = {str(k): [float(x) for x in v] for k, v in m.items()}, int(time.time() * 1000), self._strap_gen
        self._submit_persist(lambda: self._update_cfg(lambda c: (setattr(c, "savedStrapOffsets", snap), setattr(c, "savedStrapTimestampMs", ts)) if self._strap_gen == gen else None) if self._strap_gen == gen else None)
    def _persist_mount_async(self, arr: Sequence[float]) -> None:
        cp, ts, gen = [float(x) for x in arr], int(time.time() * 1000), self._mount_gen
        self._submit_persist(lambda: self._update_cfg(lambda c: (setattr(c, "savedMountingOffsetsDeg", cp), setattr(c, "savedMountingTimestampMs", ts)) if self._mount_gen == gen else None) if self._mount_gen == gen else None)
    def resolve_anonymized_tracker_id(self, tr: Tracker) -> str:
        with self._id_lock:
            res = IkHeadingConfigManager.resolve_or_assign_tracker_id(self._id_salt, self._id_map, f"{tr.id}:{tr.name}:{int(tr.position)}"); self._id_salt = res.salt
        if res.mutated: self._submit_persist(lambda: self._update_cfg(lambda _c: None))
        return res.id
    def _fill_body_trackers(self) -> list[Tracker]:
        out, pt = self._body_scratch, self.skeleton.pos_trackers; out.clear()
        for p in _BODY_TPOS:
            if (t := pt[p]) is not None and t.send_data and not t.is_external_6dof: out.append(t)
        return out

    def is_shark_mounting_calibrated(self) -> bool: return bool(self.shark_mounting_calibrated)
    def _sync_calibrated_mounting_mode(self, calibrated: bool) -> None:
        cal = bool(calibrated); self.shark_mounting_calibrated = cal
        _cm(self.auto_heading, ("set_calibrated_mounting_mode", "setCalibratedMountingMode"), cal)
        _cm(self.bg_ref, ("set_calibrated_mounting_mode", "setCalibratedMountingMode"), cal)
    def _sync_online_strap_snapshot_to_bgref_if_needed(self) -> None:
        cur_v = _cm(self.otpe, ("get_online_strap_version", "getOnlineStrapVersion"))
        if cur_v is not None and int(cur_v) != self._last_synced_online_strap_ver:
            lmask = int(_cm(self.otpe, ("copy_online_strap_snapshot", "copyOnlineStrapSnapshot"), self._otpe_online_u_buf) or 0)
            _cm(self.bg_ref, ("set_frozen_online_strap_estimates", "setFrozenOnlineStrapEstimates"), self._otpe_online_u_buf, lmask)
            self._last_synced_online_strap_ver = int(cur_v)

    def apply_config_to_modules(self, cfg: IkHeadingConfig) -> None:
        IkThreadSchedulerHook.set_low_impact_enabled(cfg.lowImpactScheduling)
        m = bool(cfg.sharkEnabled); self.shark_master_enabled = m
        ah_en, st_en, om_en = m and cfg.autoHeadingEnabled, m and cfg.strapAdaptationEnabled, m and cfg.onlineMountingEnabled
        if bool(getattr(self.auto_heading, "enabled", False)) != ah_en: _cm(self.auto_heading, ("set_enabled", "set_enabled_state", "setEnabledState"), ah_en)
        _cm(self.auto_heading, ("set_seated_drift_enabled", "set_seated_drift_enabled_state", "setSeatedDriftEnabledState"), m and cfg.seatedDriftEnabled)
        if (sld := _ga(self.auto_heading, "seated_lying_drift", "seatedLyingDrift")) is not None: _sa(sld, ("torso_safety_fence_enabled", "torsoSafetyFenceEnabled"), m and cfg.seatedTorsoFenceEnabled)
        if bool(getattr(self.otpe, "enabled", False)) != st_en: self.otpe.enabled = st_en; _cm(self.otpe, ("refresh_snapshot", "refreshSnapshot"))
        self.spine_ik_mode = IkHeadingConfig.sanitize_spine_mode(cfg.spineIkMode)
        self.analytical_spine.enabled, self.high_disturbance.enabled, self.online_mounting.enabled, self.accel_polarity.enabled = m and cfg.rigidSpineIkEnabled, m and cfg.poseDisagreementGuardEnabled, om_en, m
        bg_en = m and cfg.backgroundReferenceEstimatorEnabled and (ah_en or st_en or om_en)
        _cm(self.bg_ref, ("set_enabled_state", "setEnabledState"), bg_en)
        self._sync_calibrated_mounting_mode(bool(cfg.sharkMountingCalibrated))
        if not bg_en:
            _cm(self.auto_heading, ("clear_background_delta", "clearBackgroundDelta")); _cm(self.otpe, ("clear_background_state", "clearBackgroundState")); _cm(self.online_mounting, ("clear_background_state", "clearBackgroundState"))
            self._last_synced_online_strap_ver = -1
        if not m:
            _cm(self.high_disturbance, ("clear_damped_state", "clearDampedState")); _cm(self.analytical_spine, ("reset",)); _cm(self.hmd_recenter_guard, ("reset",)); _cm(self.accel_polarity, ("reset",))
            for t in self._fill_body_trackers():
                t.reset_accel_polarity()
                if t.stay_aligned is not None: t.stay_aligned.hide_correction = False

    def should_pause_stock_stay_aligned(self) -> bool: return bool(self.shark_master_enabled and _cm(self.auto_heading, ("is_operational", "isOperational"), self.skeleton))
    def is_tracker_controlled_by_shark_operational(self, tr: Tracker) -> bool:
        if (not tr.send_data) or tr.is_external_6dof: return False
        pt = self.skeleton.pos_trackers
        if tr in (pt[6], pt[5], pt[4], pt[7], pt[8], pt[9], pt[10]) or ((pt[4] is None or not pt[4].send_data) and tr is pt[3]): return True
        return (tr is pt[15] and bool(_ga(self.auto_heading, "has_left_arm", "hasLeftArm", default=False)) and not tr.needs_reset) or (tr is pt[16] and bool(_ga(self.auto_heading, "has_right_arm", "hasRightArm", default=False)) and not tr.needs_reset)
    def is_tracker_controlled_by_shark(self, tr: Optional[Tracker]) -> bool: return bool(tr is not None and tr.send_data and self.should_pause_stock_stay_aligned() and self.is_tracker_controlled_by_shark_operational(tr))
    def get_online_mount_yaw_reset_offset_rad(self, tr: Optional[Tracker]) -> float:
        if (not self.shark_master_enabled) or tr is None or (not tr.send_data) or tr.is_external_6dof or (not bool(getattr(self.online_mounting, "enabled", False))): return 0.0
        pt = self.skeleton.pos_trackers
        slot = (0 if tr is pt[6] else (1 if (pt[6] is not None and pt[6].send_data) else 0) if tr is pt[5] else 2 if (tr is pt[4] or ((pt[4] is None or not pt[4].send_data) and tr is pt[3])) else 3 if tr is pt[7] else 4 if tr is pt[8] else 5 if tr is pt[9] else 6 if tr is pt[10] else -1)
        if slot < 0: return 0.0
        rad = float(_cm(self.online_mounting, ("get_applied_mount_offset_deg", "getAppliedMountOffsetDeg"), slot) or 0.0) * DEG_TO_RAD
        return rad if abs(rad) > 1e-5 else 0.0
    def get_downstream_yaw_rad_for_tracker(self, tr: Optional[Tracker]) -> float:
        if (not self.shark_master_enabled) or tr is None or (not tr.send_data) or tr.is_external_6dof: return 0.0
        pt = self.skeleton.pos_trackers
        slot = (0 if tr is pt[6] else (1 if (pt[6] is not None and pt[6].send_data) else 0) if tr is pt[5] else 2 if (tr is pt[4] or ((pt[4] is None or not pt[4].send_data) and tr is pt[3])) else 3 if tr is pt[7] else 4 if tr is pt[8] else 5 if tr is pt[9] else 6 if tr is pt[10] else 7 if (tr is pt[15] and bool(_ga(self.auto_heading, "has_left_arm", "hasLeftArm", default=False))) else 8 if (tr is pt[16] and bool(_ga(self.auto_heading, "has_right_arm", "hasRightArm", default=False))) else -1)
        if slot < 0: return 0.0
        ah_rad = float(_cm(self.auto_heading, ("get_applied_yaw_rad", "getAppliedYawRad"), slot)) if _cm(self.auto_heading, ("is_applying_live", "isApplyingLive")) else 0.0
        om_rad = float(_cm(self.online_mounting, ("get_yaw_comp_rad", "getYawCompRad"), slot) or 0.0) if slot < 7 else 0.0
        return ah_rad + om_rad

    def pre_update_pose(self, now_ns: Optional[int] = None) -> None:
        now, tick_dt = (time.perf_counter_ns() if now_ns is None else int(now_ns)), 0.0
        if self._prev_pre_ns != 0:
            dt_ns = now - self._prev_pre_ns
            if dt_ns > 0: tick_dt = min(0.25, dt_ns * 1e-9)
            if 200_000 <= dt_ns <= 250_000_000:
                self._ema_dt_ns = dt_ns if self._tick_samples == 0 else ((self._ema_dt_ns * 15 + dt_ns) >> 4)
                if self._tick_samples < 2: self._tick_samples += 1
        self._prev_pre_ns = now
        if self.skeleton.pause_tracking: self.set_paused_for_tracking(True); return
        if bool(_ga(self.auto_heading, "paused_for_tracking", "pausedForTracking", default=False)): self.on_unpause_tracking()
        setup_cap, master = bool(_ga(self.first_time_setup, "is_capturing", "isCapturing", default=False)), self.shark_master_enabled
        any_pre = master and (bool(self.auto_heading.enabled) or bool(self.otpe.enabled) or bool(self.high_disturbance.enabled) or bool(self.online_mounting.enabled))
        hg_cls = type(self.hmd_recenter_guard); ev_enum, ret_deb = getattr(hg_cls, "Event", None), float(getattr(hg_cls, "RETURN_DEBOUNCE_S", 2.0))
        prop_cap = getattr(getattr(type(self.proportions), "CaptureState", None), "CAPTURING", None)
        if any_pre:
            self._hmd_guard_clean = False
            was_stab = bool(_ga(self.hmd_recenter_guard, "is_stabilizing", "isStabilizing", default=False))
            ev = self.hmd_recenter_guard.update(self.skeleton.head_tracker, self._fill_body_trackers(), now)
            if ev == getattr(ev_enum, "RECENTER_SHIFT", None): self.on_recenter_shift(ret_deb)
            elif ev != getattr(ev_enum, "NONE", None) and not was_stab:
                _cm(self.accel_polarity, ("on_pause_tracking", "onPauseTracking")); _cm(self.otpe, ("on_yaw_reset", "onYawReset"), ret_deb); _cm(self.high_disturbance, ("on_recenter_shift", "onYawOrRecenterReset")); _cm(self.online_mounting, ("on_recenter_shift", "onYawOrRecenterPause"))
            elif bool(_ga(self.hmd_recenter_guard, "is_stabilizing", "isStabilizing", default=False)) and not was_stab:
                _cm(self.accel_polarity, ("on_pause_tracking", "onPauseTracking")); _cm(self.high_disturbance, ("on_recenter_shift", "onYawOrRecenterReset")); _cm(self.online_mounting, ("on_recenter_shift", "onYawOrRecenterPause"))
        else:
            if not self._hmd_guard_clean:
                _cm(self.hmd_recenter_guard, ("reset",)); _cm(self.auto_heading, ("on_hmd_stabilizing", "onHmdStabilizing"), False); _cm(self.bg_ref, ("set_hmd_stabilizing_state", "setHmdStabilizingState"), False); self._hmd_guard_clean = True
            if (not bool(_ga(self.mounting, "is_active", "isActive", default=False))) and _ga(self.proportions, "capture_state", "captureState") != prop_cap and (not setup_cap) and self._active_calib is None: return
        if self._active_calib is not None:
            if self._calib_start_ns == 0: self._calib_start_ns = now
            if now - self._calib_start_ns >= self.max_calib_duration_ns: self._auto_stop_calib(self._active_calib); setup_cap = bool(_ga(self.first_time_setup, "is_capturing", "isCapturing", default=False))
        hmd_stab = bool(_ga(self.hmd_recenter_guard, "is_stabilizing", "isStabilizing", default=False))
        _cm(self.auto_heading, ("on_hmd_stabilizing", "onHmdStabilizing"), hmd_stab); _cm(self.bg_ref, ("set_hmd_stabilizing_state", "setHmdStabilizingState"), hmd_stab)
        if bool(_ga(self.mounting, "is_active", "isActive", default=False)):
            hd = self.skeleton.head_tracker
            if (not hmd_stab) and hd is not None and hd.send_data and hd.has_pos and hd.has_rot and (hd.last_data_tick_ns <= 0 or (now - hd.last_data_tick_ns) * 1e-6 <= 100.0): _cm(self.mounting, ("tick_from_skeleton", "tickFromSkeleton"), self.skeleton, now)
            else: _cm(self.mounting, ("on_tracking_paused_or_hmd_outage", "onTrackingPausedOrHmdOutage"))
        elif master:
            unp = not (self._paused_autobone or self._paused_mount or setup_cap)
            if any_pre and (not hmd_stab) and unp and (chg := int(_cm(self.accel_polarity, ("update_from_skeleton", "updateFromSkeleton"), self.skeleton, now) or 0)) != 0: self._on_accel_polarity_changed(chg)
            if self.auto_heading.enabled: _cm(self.auto_heading, ("ingest_pre_heading", "ingestPreHeadingFromSkeleton"), self.skeleton, now)
            if not hmd_stab:
                if self.auto_heading.enabled or self.otpe.enabled: _cm(self.otpe, ("update", "updateFromSkeleton"), self.skeleton, now)
                if self.online_mounting.enabled and unp: _cm(self.online_mounting, ("ingest", "ingestFromSkeleton"), self.skeleton, now, self.auto_heading, self.high_disturbance, self.otpe)
                if self.bg_ref.enabled and unp:
                    if self.otpe.enabled: self._sync_online_strap_snapshot_to_bgref_if_needed()
                    _cm(self.bg_ref, ("ingest", "ingestFromSkeleton"), self.skeleton, now, bool(_ga(self.otpe, "has_clean_reset", "hasCleanReset", default=False)), hmd_stab)
                    if getattr(bg_res := _cm(self.bg_ref, ("get_latest_result", "getLatestResult")), "valid", False):
                        if self.otpe.enabled:
                            _cm(self.otpe, ("apply_background_strap_estimate", "applyBackgroundStrapEstimate"), bg_res)
                            reanc = int(_cm(self.otpe, ("consume_pending_bg_prior_reanchor_mask", "consumePendingBgPriorReanchorMask")) or 0)
                            if reanc != 0:
                                _cm(self.bg_ref, ("request_strap_prior_reanchor", "requestStrapPriorReanchor"), reanc)
                                self._sync_online_strap_snapshot_to_bgref_if_needed()
                        if self.auto_heading.enabled and tick_dt > 0.0: _cm(self.auto_heading, ("step_background_heading_fusion", "stepBackgroundHeadingFusion"), bg_res, float(_cm(self.bg_ref, ("get_sim_time_sec", "getSimTimeSec"), now) or 0.0), tick_dt)
                        if self.online_mounting.enabled and tick_dt > 0.0: _cm(self.online_mounting, ("apply_background_mount_estimate", "applyBackgroundMountEstimate"), bg_res, tick_dt, True)
            if any_pre and unp:
                fts_en = getattr(type(self.first_time_setup), "SetupState", None)
                if _ga(self.first_time_setup, "capture_state", "captureState") not in (getattr(fts_en, "CAPTURING", None), getattr(fts_en, "SOLVED", None)): _cm(self.session_shift, ("ingest", "ingestFromSkeleton"), self.skeleton, now, self.hmd_recenter_guard)
                if not hmd_stab:
                    _cm(self.live_swap, ("ingest", "ingestFromSkeleton"), self.skeleton, now)
                    if self._start_bg and (not self._swap_dismissed) and int(_ga(self.live_swap, "motion_sample_count", "motionSampleCount", default=0)) >= int(getattr(type(self.live_swap), "DEFAULT_MIN_MOTION_FRAMES", 400)) and (self._last_swap_ns == 0 or now - self._last_swap_ns >= 5_000_000_000):
                        with self._swap_lock:
                            acq = not self._swap_in_flight
                            if acq: self._swap_in_flight = True
                        if acq: self._last_swap_ns = now; self._dispatch_swap_eval(now * 1e-9, self._floor_level())
        if _ga(self.proportions, "capture_state", "captureState") == prop_cap and not hmd_stab: _cm(self.proportions, ("capture_tick_from_skeleton", "captureTickFromSkeleton"), self.skeleton, now)
        if setup_cap and not hmd_stab: _cm(self.first_time_setup, ("capture_tick_from_skeleton", "captureTickFromSkeleton"), self.skeleton, now)

    def _dispatch_swap_eval(self, eval_s: float, floor_y: float) -> None:
        def _task() -> None:
            try: _cm(self.live_swap, ("evaluate_if_due", "evaluateIfDue"), eval_s, yFloorM=floor_y, paceEnabled=True)
            except Exception as exc: _LOG.warning("[LiveSwapMonitor] %s", exc)
            finally:
                with self._swap_lock: self._swap_in_flight = False
        with self._exec_lock:
            if self._swap_ex is not None and not self._shutdown_called:
                try: self._swap_ex.submit(_task); return
                except RuntimeError: pass
        with self._swap_lock: self._swap_in_flight = False

    def _on_accel_polarity_changed(self, mask: int) -> None:
        for j in range(NUM_IMUS):
            if mask & (1 << j): _cm(self.otpe, ("reset_edges_touching_slot", "resetEdgesTouchingSlot"), j); _cm(self.high_disturbance, ("clear_slot_state", "clearSlotState"), j)
        _cm(self.otpe, ("bump_mount_epoch_for_polarity_fix", "bumpMountEpochForPolarityFix")); _cm(self.auto_heading, ("on_mounting_reset", "onMountingReset"), False)
        _cm(self.bg_ref, ("on_mounting_reset", "onMountingReset"), False); self._last_synced_online_strap_ver = -1; _cm(self.live_swap, ("reset",)); _cm(self.online_mounting, ("on_recenter_shift", "onYawOrRecenterPause"))

    def apply_auto_heading_downstream(self, now_ns: Optional[int] = None) -> None:
        now = time.perf_counter_ns() if now_ns is None else int(now_ns)
        if (not self.shark_master_enabled) or not (self.auto_heading.enabled or self.high_disturbance.enabled or self.online_mounting.enabled): return
        stab = bool(_ga(self.hmd_recenter_guard, "is_stabilizing", "isStabilizing", default=False))
        if stab and (int(_ga(self.high_disturbance, "latest_damped_count", "latestDampedCount", default=0)) > 0 or bool(_ga(self.high_disturbance, "is_active", "isActive", default=False))): _cm(self.high_disturbance, ("clear_damped_state", "clearDampedState"))
        _cm(self.auto_heading, ("apply_downstream_with_disturbance_filter", "applyDownstreamWithDisturbanceFilter"), self.skeleton, self.high_disturbance, self.otpe, now, not stab, self.online_mounting)

    def apply_spine_ik(self, now_ns: Optional[int] = None) -> None:
        if self.shark_master_enabled and not self.skeleton.pause_tracking: self.analytical_spine.update(time.perf_counter_ns() if now_ns is None else int(now_ns))
    def is_spine_ik_active(self) -> bool: return bool(self.shark_master_enabled and _ga(self.analytical_spine, "is_active", "isActive", default=False))
    def did_spine_ik_modify_bones(self) -> bool: return bool(self.shark_master_enabled and _ga(self.analytical_spine, "did_modify_bones", "did_modify_bones_last_tick", "didModifyBonesLastTick", default=False))
    def write_active_spine_deltas_to(self, buf: Any) -> None: _cm(self.analytical_spine, ("write_solved_deltas_to", "writeSolvedDeltasTo"), buf)
    def post_update_pose(self, now_ns: Optional[int] = None) -> None:
        now = time.perf_counter_ns() if now_ns is None else int(now_ns)
        if self._last_snap_ns == 0 or (now - self._last_snap_ns) >= self._SNAPSHOT_INTERVAL_NS: self._last_snap_ns = now; self.latest_snapshot = self._build_snapshot()

    def on_full_reset(self) -> None:
        self._sync_calibrated_mounting_mode(False)
        _cm(self.accel_polarity, ("on_full_reset", "onFullReset")); _cm(self.otpe, ("on_full_reset", "onMountingOrFullReset"), self.skeleton)
        _cm(self.auto_heading, ("on_full_reset", "onFullReset")); _cm(self.bg_ref, ("set_bone_offsets_from_skeleton", "setBoneOffsetsFromSkeleton"), self.skeleton)
        _cm(self.bg_ref, ("on_full_reset", "onFullReset")); self._last_synced_online_strap_ver = -1; _cm(self.session_shift, ("on_full_reset", "onFullReset")); _cm(self.live_swap, ("reset",))
        self._swap_dismissed = False; self._last_swap_ns = 0; _cm(self.high_disturbance, ("on_full_reset", "reset")); _cm(self.analytical_spine, ("on_full_reset", "reset"))
        _cm(self.mounting, ("clear_last_result", "clearLastResult")); self._mount_rec = _EMPTY_REC; self._mount_gen += 1
        _cm(self.online_mounting, ("on_full_reset", "reset")); self._clear_saved_mounting_and_set_provenance(False); self.latest_snapshot = self._build_snapshot()

    def on_yaw_reset(self) -> None:
        for obj, ns in ((self.accel_polarity, ("on_full_reset", "onFullReset")), (self.otpe, ("on_yaw_reset", "onYawReset")), (self.auto_heading, ("on_yaw_reset", "onYawReset")), (self.bg_ref, ("on_yaw_reset", "onYawReset")), (self.session_shift, ("on_yaw_reset", "onYawReset")), (self.high_disturbance, ("on_yaw_reset", "onYawOrRecenterReset"))): _cm(obj, ns)
        _cm(self.online_mounting, ("on_yaw_reset", "onYawReset"), not self.shark_mounting_calibrated)
        self.latest_snapshot = self._build_snapshot()

    def on_tap_impulse(self, slot: int, hold_s: float = 1.5) -> None:
        _cm(self.high_disturbance, ("on_tap_impulse", "onTapImpulse"), int(slot), float(hold_s))

    onTapImpulse = on_tap_impulse

    def on_mounting_reset(self, yaw_reset_included: bool = False, *, clear_mounting_result: bool = True, shark_calibrated: bool = False) -> None:
        self._sync_calibrated_mounting_mode(shark_calibrated)
        _cm(self.accel_polarity, ("on_full_reset", "onFullReset")); _cm(self.otpe, ("on_mounting_reset", "onMountingOrFullReset"), self.skeleton)
        _cm(self.auto_heading, ("on_mounting_reset", "onMountingReset"), yaw_reset_included); _cm(self.bg_ref, ("set_bone_offsets_from_skeleton", "setBoneOffsetsFromSkeleton"), self.skeleton)
        _cm(self.bg_ref, ("on_mounting_reset", "onMountingReset"), yaw_reset_included); self._last_synced_online_strap_ver = -1; _cm(self.session_shift, ("on_mounting_reset", "onMountingReset"))
        _cm(self.live_swap, ("reset",)); self._swap_dismissed = False; self._last_swap_ns = 0; _cm(self.high_disturbance, ("on_mounting_reset", "reset")); _cm(self.analytical_spine, ("on_mounting_reset", "reset"))
        if clear_mounting_result:
            if bool(_ga(self.mounting, "is_active", "isActive", default=False)):
                if self._active_calib == "mounting": self._stop_calib_rec()
                _cm(self.mounting, ("cancel",)); self._paused_mount = False; self._sync_calib_pause()
            _cm(self.mounting, ("clear_last_result", "clearLastResult")); self._mount_rec = _EMPTY_REC
        self._mount_gen += 1; _cm(self.online_mounting, ("on_mounting_reset", "reset")); self._clear_saved_mounting_and_set_provenance(shark_calibrated); self.latest_snapshot = self._build_snapshot()

    def on_recenter_shift(self, return_debounce_s: float = 2.0) -> None:
        _cm(self.accel_polarity, ("on_full_reset", "onFullReset")); _cm(self.otpe, ("on_yaw_reset", "onYawReset"), return_debounce_s)
        _cm(self.auto_heading, ("on_recenter_shift", "onPlayspaceYawShift")); _cm(self.bg_ref, ("on_recenter_shift", "onRecenterShift"))
        _cm(self.session_shift, ("on_recenter_shift", "onPlayspaceYawShift")); _cm(self.high_disturbance, ("on_recenter_shift", "onYawOrRecenterReset")); _cm(self.online_mounting, ("on_recenter_shift", "onYawOrRecenterPause"))

    def set_paused_for_tracking(self, paused: bool) -> None:
        if paused:
            _cm(self.hmd_recenter_guard, ("reset",)); _cm(self.high_disturbance, ("reset",)); _cm(self.accel_polarity, ("on_pause_tracking", "onPauseTracking")); _cm(self.mounting, ("on_tracking_paused_or_hmd_outage", "onTrackingPausedOrHmdOutage"))
        _cm(self.auto_heading, ("set_paused_for_tracking", "setPausedForTrackingState"), bool(paused)); _cm(self.bg_ref, ("set_paused_for_tracking", "setPausedForTrackingState"), bool(paused))

    def on_unpause_tracking(self) -> None:
        for obj, ns in ((self.hmd_recenter_guard, ("reset",)), (self.high_disturbance, ("reset",)), (self.accel_polarity, ("on_pause_tracking", "onPauseTracking")), (self.otpe, ("on_yaw_reset", "onYawReset")), (self.auto_heading, ("on_unpause_tracking", "onUnpauseTracking")), (self.bg_ref, ("on_unpause_tracking", "onUnpauseTracking")), (self.session_shift, ("on_unpause_tracking", "onUnpauseTracking")), (self.online_mounting, ("on_recenter_shift", "onYawOrRecenterPause")), (self.mounting, ("on_tracking_paused_or_hmd_outage", "onTrackingPausedOrHmdOutage"))): _cm(obj, ns)

    def set_paused_for_auto_bone(self, paused: bool) -> None: self._paused_autobone = bool(paused); self._sync_calib_pause()
    def _sync_calib_pause(self) -> None:
        p = self._paused_autobone or self._paused_mount
        if p: _cm(self.accel_polarity, ("on_pause_tracking", "onPauseTracking"))
        _sa(self.analytical_spine, ("paused_for_auto_bone", "pausedForAutoBone"), p); _sa(self.high_disturbance, ("paused_for_calibration", "pausedForCalibration"), p)
        _cm(self.auto_heading, ("set_paused_for_calibration", "set_paused_for_calibration_state", "setPausedForCalibrationState"), p); _cm(self.bg_ref, ("set_paused_for_calibration_state", "setPausedForCalibrationState"), p)
    def _clear_saved_mounting_and_set_provenance(self, shark_calibrated: bool) -> None:
        c = self.config_manager.config
        if c.savedMountingOffsetsDeg or c.savedMountingTimestampMs != 0 or c.sharkMountingCalibrated != bool(shark_calibrated):
            self._update_cfg(lambda cfg: (cfg.savedMountingOffsetsDeg.clear(), setattr(cfg, "savedMountingTimestampMs", 0), setattr(cfg, "sharkMountingCalibrated", bool(shark_calibrated))))
    def _clear_saved_mounting(self) -> None: self._clear_saved_mounting_and_set_provenance(False)
    def _floor_level(self) -> float: return 0.0 if self.skeleton.leg_tweaks is None else float(getattr(self.skeleton.leg_tweaks, "floor_level", 0.0))
    def force_refresh_snapshot(self) -> IkStatusSnapshot:
        if (not self._start_bg) and (not self._swap_dismissed): _cm(self.live_swap, ("evaluate_if_due", "evaluateIfDue"), (self._prev_pre_ns or time.perf_counter_ns()) * 1e-9, yFloorM=self._floor_level())
        self.latest_snapshot = self._build_snapshot(); return self.latest_snapshot
    def evaluate_live_alerts_now(self, now_ns: Optional[int] = None) -> IkStatusSnapshot:
        ns = (self._prev_pre_ns or time.perf_counter_ns()) if now_ns is None else int(now_ns)
        if not self._swap_dismissed: _cm(self.live_swap, ("evaluate_if_due", "evaluateIfDue"), ns * 1e-9, minEvalIntervalS=0.0, yFloorM=self._floor_level())
        self.latest_snapshot = self._build_snapshot(); return self.latest_snapshot
    def update_config_patch(self, **kwargs: Any) -> IkStatusSnapshot:
        self.apply_config_to_modules(self._update_cfg(lambda cfg: [setattr(cfg, k, IkHeadingConfig.sanitize_spine_mode(v) if k == "spineIkMode" else bool(v)) for k, v in kwargs.items() if v is not None and hasattr(cfg, k)])); return self.force_refresh_snapshot()
    def reset_straps_cold(self) -> IkStatusSnapshot:
        self._strap_gen += 1; _cm(self.otpe, ("reset_cold", "resetCold"), self.skeleton); _cm(self.bg_ref, ("on_strap_cold_reset", "onStrapColdReset")); self._last_synced_online_strap_ver = -1
        self._update_cfg(lambda c: (c.savedStrapOffsets.clear(), setattr(c, "savedStrapTimestampMs", 0))); return self.force_refresh_snapshot()
    def reset_all_learned_state(self) -> IkStatusSnapshot:
        self._stop_calib_rec(); self._cancel_other_calibs(); self._paused_autobone = self._paused_mount = self._swap_dismissed = False; self._sync_calib_pause()
        self._prop_rec = self._mount_rec = self._setup_rec = _EMPTY_REC; self._strap_gen += 1; self._mount_gen += 1; self._last_swap_ns = 0
        self._update_cfg(lambda c: (c.savedStrapOffsets.clear(), setattr(c, "savedStrapTimestampMs", 0), c.savedMountingOffsetsDeg.clear(), setattr(c, "savedMountingTimestampMs", 0), setattr(c, "sharkMountingCalibrated", False)))
        self._sync_calibrated_mounting_mode(False)
        _cm(self.otpe, ("reset_cold", "resetCold"), self.skeleton); _cm(self.otpe, ("capture_current_mount_rot_fix", "captureCurrentMountRotFix"), self.skeleton); _cm(self.bg_ref, ("set_bone_offsets_from_skeleton", "setBoneOffsetsFromSkeleton"), self.skeleton)
        for obj, ns in ((self.auto_heading, ("on_full_reset", "onFullReset")), (self.bg_ref, ("on_full_reset", "onFullReset")), (self.online_mounting, ("reset",)), (self.high_disturbance, ("reset",)), (self.analytical_spine, ("reset_all_including_standing_height", "resetAllIncludingStandingHeight")), (self.session_shift, ("reset_session", "resetSession")), (self.live_swap, ("reset",)), (self.hmd_recenter_guard, ("reset",)), (self.accel_polarity, ("reset",)), (self.mounting, ("clear_last_result", "clearLastResult"))): _cm(obj, ns)
        self._last_synced_online_strap_ver = -1
        for t in self._fill_body_trackers(): t.reset_accel_polarity()
        return self.force_refresh_snapshot()
    def _start_calib_rec(self, kind: str) -> None: self._active_calib, self._calib_start_ns = kind, 0
    def _stop_calib_rec(self) -> None: self._active_calib, self._calib_start_ns = None, 0
    def _cancel_other_calibs(self, keep: Optional[str] = None) -> None:
        if keep != "mounting" and bool(_ga(self.mounting, "is_active", "isActive", default=False)): _cm(self.mounting, ("cancel",)); self._paused_mount = False
        if keep != "proportions": _cm(self.proportions, ("cancel_capture", "cancelCapture")); self._paused_autobone = False
        if keep != "setup" and not bool(_ga(self.first_time_setup, "is_idle", "isIdle", default=True)): _cm(self.first_time_setup, ("cancel",)); self._paused_autobone = False
    def _auto_stop_calib(self, kind: str) -> None:
        self._stop_calib_rec()
        try: {"proportions": self.handle_proportions_action, "mounting": self.handle_mounting_action, "setup": self.handle_first_time_setup_action}[kind]("stop")
        except Exception as exc: _LOG.error("[IkHeadingManager] Auto-stop (%s): %s", kind, exc); self._paused_autobone = self._paused_mount = False; self._sync_calib_pause()
    def _build_otpe_u_nom_priors(self) -> tuple[Optional[np.ndarray], bool]:
        est = self.otpe
        cu = getattr(est, "copy_edge_u", getattr(est, "copyEdgeU", None))
        cp = getattr(est, "copy_edge_prior", getattr(est, "copyEdgePrior", None))
        if est is None or cu is None or cp is None:
            return None, False
        ig = getattr(est, "is_edge_green", getattr(est, "isEdgeGreen", lambda _: False))
        ws = bool(getattr(est, "warm_started", getattr(est, "warmStarted", False)))
        iw = getattr(est, "is_edge_warm_trusted", getattr(est, "isEdgeWarmTrusted", lambda _: ws))
        out = np.zeros((9, 6), dtype=np.float64)
        lc = 0
        for e in range(9):
            use_l = bool(ig(e)) or bool(iw(e))
            (cu if use_l else cp)(e, out[e])
            lc += int(use_l)
        return out, lc > 0

    def handle_proportions_action(self, action: str, apply_mounting: bool = True) -> IkStatusSnapshot:
        act = action.lower()
        if act == "start": self._cancel_other_calibs("proportions"); self.set_paused_for_auto_bone(True); _cm(self.proportions, ("start_capture", "startCapture")); self._start_calib_rec("proportions")
        elif act == "stop":
            self._stop_calib_rec()
            u_nom, use_l = self._build_otpe_u_nom_priors()
            try: _cm(self.proportions, ("stop_and_solve", "stopAndSolve"), self.skeleton, yFloorM=0.0, uNomPriors=u_nom, usingLearnedU=use_l)
            finally: self.set_paused_for_auto_bone(False)
        elif act == "cancel": self._stop_calib_rec(); _cm(self.proportions, ("cancel_capture", "cancelCapture")); self.set_paused_for_auto_bone(False); _cm(self.session_shift, ("on_unpause_tracking", "onUnpauseTracking"))
        elif act == "apply":
            prop = _ga(self.proportions, "lastProposal", "last_proposal")
            warm_start = _cm(self.proportions, ("get_last_solved_strap_warm_start", "getLastSolvedStrapWarmStart"), False)
            strap_gamma = _cm(self.proportions, ("get_last_solved_strap_gamma", "getLastSolvedStrapGamma"))
            raw_slot_map = _cm(self.proportions, ("get_last_raw_slot_for_canonical", "getLastRawSlotForCanonical"))
            had_mount = bool(_ga(prop, "mountingAvailable", "mounting_available", default=False)) if prop is not None else False
            if _cm(self.proportions, ("apply_last_proposal", "applyLastProposal"), self.skeleton, applyMounting=apply_mounting):
                _cm(self.otpe, ("set_nominal_priors_from_skeleton", "setNominalPriorsFromSkeleton"), self.skeleton)
                _cm(self.bg_ref, ("set_bone_offsets_from_skeleton", "setBoneOffsetsFromSkeleton"), self.skeleton)
                if apply_mounting and had_mount:
                    if (warm_start is not None and len(warm_start) > 0) or strap_gamma is not None:
                        fn_merge = getattr(self.otpe, "merge_warm_start_per_edge_guarded", getattr(self.otpe, "mergeWarmStartPerEdgeGuarded", None))
                        if fn_merge is not None and strap_gamma is not None:
                            keep_mask = None
                            if raw_slot_map is not None:
                                raw_arr = np.asarray(raw_slot_map, dtype=np.int32).ravel()
                                from shark_py.shark.otpe import ALL_EDGES as _OTPE_EDGES
                                keep_mask = [
                                    bool(
                                        (0 <= int(ed.child) < raw_arr.size and int(raw_arr[int(ed.child)]) == int(ed.child))
                                        and (int(ed.parent) < 0 or (0 <= int(ed.parent) < raw_arr.size and int(raw_arr[int(ed.parent)]) == int(ed.parent)))
                                    )
                                    for ed in _OTPE_EDGES
                                ]
                            fn_merge(warm_start, strap_gamma=strap_gamma, skeleton=self.skeleton, allow_keep_mask=keep_mask)
                        elif warm_start is not None and len(warm_start) > 0:
                            _cm(self.otpe, ("load_warm_start_per_edge_guarded", "load_warm_start", "loadWarmStartDoubleArrays"), warm_start)
                            _cm(self.otpe, ("capture_current_mount_rot_fix", "captureCurrentMountRotFix"), self.skeleton)
                    self.on_mounting_reset(yaw_reset_included=True, clear_mounting_result=True, shark_calibrated=True)
                    _cm(self.session_shift, ("mark_calibrated_this_session", "markCalibratedThisSession"))
                else:
                    _cm(self.analytical_spine, ("reset",))
        elif act == "dismiss": self._update_cfg(lambda c: setattr(c, "proportionsPromptDismissed", True))
        return self.force_refresh_snapshot()
    def handle_mounting_action(self, action: str) -> IkStatusSnapshot:
        act = action.lower()
        if act == "start": self._cancel_other_calibs("mounting"); self._paused_mount = True; self._sync_calib_pause(); _cm(self.mounting, ("start",)); self._start_calib_rec("mounting")
        elif act == "stop":
            self._stop_calib_rec(); ok = False
            try:
                if getattr(_cm(self.mounting, ("stop_and_apply", "stopAndApply"), self.skeleton, self.otpe), "valid", False):
                    self.on_mounting_reset(yaw_reset_included=True, clear_mounting_result=False, shark_calibrated=True); _cm(self.session_shift, ("mark_calibrated_this_session", "markCalibratedThisSession")); ok = True
            finally:
                self._paused_mount = False; self._sync_calib_pause()
                if not ok: _cm(self.session_shift, ("on_unpause_tracking", "onUnpauseTracking"))
        elif act == "cancel": self._stop_calib_rec(); _cm(self.mounting, ("cancel",)); self._paused_mount = False; self._sync_calib_pause(); _cm(self.session_shift, ("on_unpause_tracking", "onUnpauseTracking"))
        return self.force_refresh_snapshot()
    def handle_first_time_setup_action(self, action: str, apply_mounting: bool = True, apply_swaps: Optional[bool] = None) -> IkStatusSnapshot:
        act = action.lower()
        if act == "start": self._cancel_other_calibs("setup"); self.set_paused_for_auto_bone(True); _cm(self.first_time_setup, ("start",), self.skeleton); self._start_calib_rec("setup")
        elif act == "stop":
            self._stop_calib_rec()
            try: _cm(self.first_time_setup, ("stop_and_solve", "stopAndSolve"), self.skeleton, self.otpe)
            finally: self.set_paused_for_auto_bone(False)
        elif act == "cancel": self._stop_calib_rec(); _cm(self.first_time_setup, ("cancel",)); self.set_paused_for_auto_bone(False); _cm(self.session_shift, ("on_unpause_tracking", "onUnpauseTracking"))
        elif act == "apply":
            _cm(self.first_time_setup, ("apply",), self.skeleton, self.otpe, applyMounting=apply_mounting, applySwaps=apply_swaps, onMountingApplied=(lambda: (self.on_mounting_reset(yaw_reset_included=True, clear_mounting_result=False, shark_calibrated=True), _cm(self.session_shift, ("mark_calibrated_this_session", "markCalibratedThisSession")))))
        return self.force_refresh_snapshot()
    def dismiss_shift_alert(self) -> IkStatusSnapshot: _cm(self.session_shift, ("dismiss",)); return self.force_refresh_snapshot()
    def dismiss_swap_alert(self) -> IkStatusSnapshot: _cm(self.live_swap, ("dismiss",)); self._swap_dismissed = True; return self.force_refresh_snapshot()
    def apply_live_swap_fix(self) -> IkStatusSnapshot:
        if (alert := _ga(self.live_swap, "active_alert", "activeAlert")) is not None:
            ra, rb = int(_ga(alert.primary, "role_a", "roleA", default=-1)), int(_ga(alert.primary, "role_b", "roleB", default=-1))
            if 0 <= ra < NUM_IMUS and 0 <= rb < NUM_IMUS and ra != rb:
                ta, tb = self.skeleton.imu_trackers[ra], self.skeleton.imu_trackers[rb]
                if ta is not None and tb is not None and ta is not tb and IkDefaults.is_physical_imu_with_accel(ta) and IkDefaults.is_physical_imu_with_accel(tb):
                    pa, pb = ta.position, tb.position; ta.set_position_role(pb); tb.set_position_role(pa)
                    self.skeleton.set_trackers([t for t in self.skeleton.pos_trackers if t is not None]); self.on_mounting_reset(yaw_reset_included=True, clear_mounting_result=True, shark_calibrated=False)
        return self.force_refresh_snapshot()

    def build_support_summary(self) -> str:
        cfg, imus = self.config_manager.config, self.skeleton.imu_trackers
        lh = resolve_controller_tracker(self.skeleton, True, exclude=self.skeleton.r_hand_tracker); rh = resolve_controller_tracker(self.skeleton, False, exclude=lh)
        bg, sh = _cm(self.bg_ref, ("get_snapshot", "getSnapshot")), _cm(self.session_shift, ("snapshot",))
        bg_st = "OFF" if not getattr(bg, "enabled", False) else ("VALID" if getattr(bg, "valid", False) else ("WARMING" if getattr(bg, "running", False) else "IDLE"))
        q_cnt = bin((~int(_ga(self.accel_polarity, "accel_trusted_mask", "accelTrustedMask", default=0x1FF))) & 0x1FF).count("1")
        b = lambda v: "true" if v else "false"; os_f = {"windows": "windows", "darwin": "macos", "linux": "linux"}.get(platform.system().lower(), "other")
        return "\n".join(["SHARK Support Summary", f"serverVersion={_DEFAULT_SERVER_VER} recorderVersion={_DEFAULT_REC_VER} osFamily={os_f}", f"settings: sharkEnabled={b(cfg.sharkEnabled)} autoHeading={b(cfg.autoHeadingEnabled)} strapAdapt={b(cfg.strapAdaptationEnabled)} spineIk={b(cfg.rigidSpineIkEnabled)} k9Guard={b(cfg.poseDisagreementGuardEnabled)} onlineMount={b(cfg.onlineMountingEnabled)} seatedDrift={b(cfg.seatedDriftEnabled)} bgRef={b(cfg.backgroundReferenceEstimatorEnabled)} lowImpact={b(cfg.lowImpactScheduling)} stayAligned=false", f"topology: activeImus={sum(1 for t in imus if t and t.send_data)} hmd={'present' if (self.skeleton.head_tracker and self.skeleton.head_tracker.send_data) else 'none'} leftController={'present' if lh else 'none'} rightController={'present' if rh else 'none'}", "imuTrackers:", *(f"  slot={i} role={_IMU_NAMES_9[i]} trackerId={self.resolve_anonymized_tracker_id(tr)}" for i, tr in enumerate(imus) if tr and tr.send_data), f"status: ahOperational={b(self.should_pause_stock_stay_aligned())} bgRefState={bg_st} shiftDetected={b(bool(_ga(sh, 'shift_detected', 'shiftDetected', default=False)))} swapDetected={b(_ga(self.live_swap, 'active_alert', 'activeAlert') is not None and not self._swap_dismissed)} accelPolarityQuarantined={q_cnt} filteringWarning=false"])

    def shutdown(self) -> None:
        self._shutdown_called = True
        try:
            self._stop_calib_rec()
            for obj, ns in ((self.mounting, ("cancel",)), (self.proportions, ("cancel_capture", "cancelCapture")), (self.first_time_setup, ("shutdown", "cancel")), (self.accel_polarity, ("reset",)), (self.auto_heading, ("stop_worker", "stopWorker")), (self.bg_ref, ("shutdown",))):
                try: _cm(obj, ns)
                except Exception: pass
        finally:
            with self._exec_lock: sw, pe = self._swap_ex, self._persist_ex; self._swap_ex = self._persist_ex = None
            try:
                if sw is not None: sw.shutdown(wait=True, cancel_futures=False)
            finally:
                try:
                    if pe is not None: pe.shutdown(wait=True, cancel_futures=False)
                finally:
                    try: _cm(self.live_swap, ("release_workspace", "releaseWorkspace"))
                    except Exception: pass

    def _build_snapshot(self) -> IkStatusSnapshot:
        cfg, ah_s, st_s = self.config_manager.config, _cm(self.auto_heading, ("refresh_snapshot", "refreshSnapshot")), _ga(self.otpe, "last_snapshot", "lastSnapshot")
        _cm(self.analytical_spine, ("copy_latest_deltas", "copyLatestDeltas"), self._deltas_scratch)
        fs_hz = round((1e9 / self._ema_dt_ns) * 10.0) / 10.0 if (self._tick_samples >= 2 and self._ema_dt_ns > 0) else 200.0
        pg_s, pg_c, pg_m = int(_ga(self.high_disturbance, "latest_damped_slot", "latestDampedSlot", default=-1)), int(_ga(self.high_disturbance, "latest_damped_count", "latestDampedCount", default=0)), float(_ga(self.high_disturbance, "latest_min_w", "latestMinW", default=1.0))
        sd, sh, sw = _cm(self.auto_heading, ("get_seated_drift_telemetry", "getSeatedDriftTelemetry", "getLatestSeatedDriftTelemetry")), _cm(self.session_shift, ("snapshot",)), _ga(self.live_swap, "active_alert", "activeAlert")
        sp, om_offs, om_max = (sw.primary if sw is not None else None), np.asarray(_ga(self.online_mounting, "offsets_deg", "offsetsDeg", default=np.zeros(7)), dtype=np.float32).copy(), float(_cm(self.online_mounting, ("max_offset_deg", "maxOffsetDeg")) or 0.0)
        return IkStatusSnapshot(
            1, _DEFAULT_SERVER_VER, int(time.time() * 1000),
            ConfigView(cfg.autoHeadingEnabled, cfg.strapAdaptationEnabled, cfg.rigidSpineIkEnabled, self.spine_ik_mode, cfg.warmStartStraps, cfg.proportionsPromptDismissed, cfg.lowImpactScheduling, cfg.poseDisagreementGuardEnabled, cfg.onlineMountingEnabled, cfg.seatedDriftEnabled, cfg.backgroundReferenceEstimatorEnabled, cfg.sharkEnabled),
            ah_s, st_s,
            RigidSpineView(bool(self.analytical_spine.enabled), self.is_spine_ik_active(), self.spine_ik_mode, bool(_ga(self.analytical_spine, "paused_for_auto_bone", "pausedForAutoBone", default=False)), float(_ga(self.analytical_spine, "last_step_ms", "lastStepMs", default=0.0)), float(fs_hz), self._deltas_scratch.astype(np.float64) * RAD_TO_DEG),
            HighDisturbanceTrackerFilterView(bool(self.high_disturbance.enabled), bool(self.high_disturbance.enabled) and not bool(_ga(self.high_disturbance, "paused_for_calibration", "pausedForCalibration", default=False)) and pg_c > 0 and pg_m < 0.999, pg_m, pg_c, _FILTER_LABELS[pg_s] if 0 <= pg_s < 9 else None),
            ProportionsView("UNSET", not cfg.proportionsPromptDismissed, "IDLE", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, False, None, None),
            RecorderView(False, 0.0, 0, None), _with_rec_meta(_cm(self.mounting, ("snapshot",)), self._mount_rec),
            OnlineMountingView(bool(self.online_mounting.enabled), bool(self.online_mounting.enabled) and om_max > 0.05, float(_ga(self.online_mounting, "accepted_sec", "acceptedSec", default=0.0)), om_max, om_offs),
            self._build_tracker_visuals(ah_s),
            SeatedDriftView(bool(_ga(sd, "enabled", default=False)), bool(_ga(sd, "seated_posture_active", "seatedPostureActive", default=False)), int(_ga(sd, "active_seated_count", "activeSeatedCount", default=0)), np.asarray(_ga(sd, "est_drift_dpm", "estDriftDpm", default=np.zeros(9)), float), np.asarray(_ga(sd, "applied_seated_deg", "appliedSeatedDeg", default=np.zeros(9)), float), np.asarray(_ga(sd, "learned_axis_count", "learnedAxisCount", default=np.zeros(9)), np.int32), np.asarray(_ga(sd, "b_pcb_norm_dpm", "bPcbNormDpm", default=np.zeros(9)), float), np.asarray(_ga(sd, "b_walk_dpm", "bWalkDpm", default=np.zeros(9)), float)),
            SessionShiftView(bool(_ga(sh, "shift_detected", "shiftDetected", default=False)), bool(_ga(sh, "dismissed", default=False)), bool(_ga(sh, "evaluated", default=False)), float(_ga(sh, "max_shift_deg", "maxShiftDeg", default=0.0)), str(_ga(sh, "dominant_cue", "dominantCue", default="none")), float(_ga(sh, "active_elapsed_s", "activeElapsedS", default=0.0)), float(_ga(sh, "threshold_deg", "thresholdDeg", default=0.0))),
            LiveSwapView(sw is not None and not self._swap_dismissed, self._swap_dismissed, getattr(sw, "message", None), getattr(sp, "label", None), int(_ga(sp, "role_a", "roleA", default=-1)) if sp else -1, int(_ga(sp, "role_b", "roleB", default=-1)) if sp else -1, float(_ga(sw, "snr_lr", "snrLr", default=0.0)) if sw else 0.0, float(_ga(sw, "w_signed_cm", "wSignedCm", default=0.0)) if sw else 0.0, float(_ga(sw, "tree_gap_score", "treeGapScore", default=0.0)) if sw else 0.0, list(getattr(sw, "candidates", [])) if sw else []),
            _with_rec_meta(_cm(self.first_time_setup, ("snapshot",), self.skeleton), self._setup_rec), _cm(self.bg_ref, ("get_snapshot", "getSnapshot")), False,
        )

    def _build_tracker_visuals(self, ah_s: Any) -> list[TrackerVisualView]:
        sk, u6, o, pt, gr, hp = self.skeleton, self._u6_scratch, self.skeleton.offsets, self.skeleton.pos_trackers, self.skeleton.bone_global_rot, self.skeleton.bone_head_pos
        warm, yaw9 = bool(_ga(self.otpe, "warm_started", "warmStarted", default=False)), _ga(ah_s, "applied_yaw_deg", "appliedYawDeg", default=np.zeros(9))
        ig = getattr(self.otpe, "is_edge_green", getattr(self.otpe, "isEdgeGreen", lambda _: False))
        iw = getattr(self.otpe, "is_edge_warm_trusted", getattr(self.otpe, "isEdgeWarmTrusted", lambda _: warm))
        edge_ok = lambda idx: bool(ig(idx)) or bool(iw(idx))
        ch_tr = pt[4] if (pt[4] is not None and pt[4].send_data) else pt[3]
        specs = (("HIP", BoneType.HIP, 7, pt[6], -1, (0.0, -0.5 * o[6], 0.055), 0.035, 0.055, 0.090, 0.055, 0), ("WAIST", BoneType.WAIST, 6, pt[5], -2, (0.0, -0.5 * o[5], 0.060), 0.040, 0.060, 0.110, 0.060, 1), ("CHEST", BoneType.CHEST, 5, ch_tr, -3, (0.0, -0.5 * o[3], -0.100), 0.060, 0.100, 0.150, -0.100, 2), ("LEFT_UPPER_LEG", BoneType.LEFT_UPPER_LEG, 11, pt[7], 2, (0.0, -0.5 * o[9], -0.055), 0.035, 0.055, 0.095, -0.055, 3), ("RIGHT_UPPER_LEG", BoneType.RIGHT_UPPER_LEG, 12, pt[8], 3, (0.0, -0.5 * o[9], -0.055), 0.035, 0.055, 0.095, -0.055, 4), ("LEFT_LOWER_LEG", BoneType.LEFT_LOWER_LEG, 15, pt[9], 4, (0.0, -0.5 * o[10], -0.035), 0.025, 0.035, 0.065, -0.035, 5), ("RIGHT_LOWER_LEG", BoneType.RIGHT_LOWER_LEG, 16, pt[10], 5, (0.0, -0.5 * o[10], -0.035), 0.025, 0.035, 0.065, -0.035, 6), ("LEFT_UPPER_ARM", BoneType.LEFT_UPPER_ARM, 25, pt[15], 6, (-0.065, -0.45 * o[16], 0.0), 0.035, 0.065, 0.095, 0.065, 7), ("RIGHT_UPPER_ARM", BoneType.RIGHT_UPPER_ARM, 26, pt[16], 7, (0.065, -0.45 * o[16], 0.0), 0.035, 0.065, 0.095, 0.065, 8))
        out: list[TrackerVisualView] = []
        for bp, bt, bi, tr, e_i, nom, rmin, rdef, rmax, nz_nom, slot in specs:
            learned, raw = False, np.array(nom, dtype=np.float64)
            if e_i >= 0 and (learned := edge_ok(e_i)):
                _cm(self.otpe, ("copy_edge_u", "copyEdgeU"), e_i, u6); raw = np.array((-u6[3], -u6[4], -u6[5]))
            elif e_i in (-2, -3) and (learned := edge_ok(1)):
                _cm(self.otpe, ("copy_edge_u", "copyEdgeU"), 1, u6); raw = np.array((-u6[0], -u6[1], -u6[2])) if e_i == -2 else np.array((-u6[3], -o[3] - u6[4], -u6[5]))
            elif e_i == -1:
                use_l, use_r, gw = edge_ok(2), edge_ok(3), edge_ok(0)
                learned = use_l or use_r or gw
                if use_l or use_r:
                    acc, c = np.zeros(3), 0
                    for ee, sx in ((2, -0.5 * o[8]), (3, 0.5 * o[8])):
                        if (use_l if ee == 2 else use_r): _cm(self.otpe, ("copy_edge_u", "copyEdgeU"), ee, u6); acc += (sx - u6[0], -o[6] - u6[1], -u6[2]); c += 1
                    raw = acc / max(1, c)
                elif gw: _cm(self.otpe, ("copy_edge_u", "copyEdgeU"), 0, u6); raw = np.array((-u6[0], -u6[1], -u6[2]))
            bq = gr[bi]; bw, bx, by, bz = float(bq[0]), float(bq[1]), float(bq[2]), float(bq[3])
            if tr is not None:
                pw = qnorm_s(*qmul_s(tr.world_heading_fix[0], tr.world_heading_fix[1], tr.world_heading_fix[2], tr.world_heading_fix[3], tr.raw_rot[0], tr.raw_rot[1], tr.raw_rot[2], tr.raw_rot[3]))
                pl = qnorm_s(*qmul_s(*qinv_s(bw, bx, by, bz), *pw)); nx, _, nz = qrot_s(*pl, 0.0, 0.0, 1.0); nl = math.hypot(nx, nz)
                nx, nz = (nx / nl, nz / nl) if nl > 1e-4 else (0.0, 1.0 if nz_nom >= 0.0 else -1.0)
                dot = raw[0] * nx + raw[2] * nz; rv = max(rmin, min(rmax, dot)) if (learned and dot > 0.0) else rdef; vis = np.array((rv * nx, raw[1], rv * nz), dtype=np.float64)
            else: pw, pl, vis = (bw, bx, by, bz), (1.0, 0.0, 0.0, 0.0), raw
            out.append(TrackerVisualView(bp, bt.name, tr is not None and tr.send_data, learned, vis, hp[bi] + qrot_s(bw, bx, by, bz, vis[0], vis[1], vis[2]), np.array((pw[1], pw[2], pw[3], pw[0])), np.array((pl[1], pl[2], pl[3], pl[0])), float(yaw9[slot])))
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

from shark_py.io.slimebin_feeder import (
    COMPUTED_LEG_FALLBACK_IDX as _LEG_FB_IDX,
    DUMP_BONE_IDX as _DUMP_BONE_IDX,
    HR_FLAG_HMD_CONN as _HR_HMD_CONN,
    HR_FLAG_IMU_CONN_BASE as _HR_IMU_BASE,
    HR_FLAG_L_HAND_CONN as _HR_LH_CONN,
    HR_FLAG_R_HAND_CONN as _HR_RH_CONN,
    LIVE_FLAG_EDGE_GREEN_BASE as _LF_EGREEN_BASE,
    LIVE_FLAG_EDGE_SLIP_BASE as _LF_ESLIP_BASE,
    LIVE_FLAG_HMD_LOST as _LF_HMD_LOST,
    LIVE_FLAG_LEG_TWEAKS_STANDING as _LF_LT_STAND,
    LIVE_FLAG_ONLINE_MOUNTING as _LF_OM,
    LIVE_FLAG_POSE_GUARD_ACTIVE as _LF_PG,
    LIVE_FLAG_RECENTER_STABILIZING as _LF_REC_STAB,
    LIVE_FLAG_SEATED_POSTURE as _LF_SEATED,
    LIVE_FLAG_SHIFT_DETECTED as _LF_SHIFT,
    LIVE_FLAG_SPINE_ACTIVE as _LF_SPINE,
    LIVE_FLAG_STRAP_ALL_GREEN as _LF_ALL_GREEN,
    LIVE_FLAG_STRAP_LOCKED_GREEN as _LF_LOCK_GREEN,
    LIVE_FLAG_SVF_BAND_OK as _LF_SVF_OK,
    LIVE_FLAG_SWAP_ACTIVE as _LF_SWAP,
    LivePoseOutArrays,
    OUT_F64_HD_MIN_W as _OF_HD_MIN_W,
    OUT_F64_LAST_T_S as _OF_LAST_T,
    OUT_F64_MAX_MOUNT_DEG as _OF_MAX_MNT,
    OUT_F64_MAX_STRETCH_MM as _OF_MAX_STR,
    OUT_F64_MAX_YAW_DEG as _OF_MAX_YAW,
    OUT_F64_T0_MAX_ERR_DEG as _OF_T0_ERR,
    OUT_F64_T_ALL_GREEN_S as _OF_T_GREEN,
    OUT_I64_GLITCH_HOLD_EVENTS as _OI_GLITCH,
    OUT_I64_HD_ACTIVE_TICKS as _OI_HD_ACT,
    OUT_I64_HD_DAMPED_TICKS as _OI_HD_DMP,
    OUT_I64_HMD_LOST_EVENTS as _OI_HMD_LOST,
    OUT_I64_LAST_NS as _OI_LAST_NS,
    OUT_I64_NAN_COUNT as _OI_NAN,
    OUT_I64_N_REPLAYED as _OI_REPLAYED,
    OUT_I64_N_SLIP_EVENTS as _OI_SLIPS,
    OUT_I64_N_WRITTEN as _OI_WRITTEN,
    OUT_I64_SD_ACTIVE_TICKS as _OI_SD_ACT,
    OUT_I64_SD_MAX_ACTIVE_COUNT as _OI_SD_MAX,
    OUT_I64_STALL_HOLD_EVENTS as _OI_STALL,
    OUT_U8_ENABLED as _OU_EN,
    OUT_U8_EVER_SHIFT as _OU_SHIFT,
    OUT_U8_PREV_SLIP_BASE as _OU_SLIP_BASE,
    SB_I64_T0_NS as _SB_T0_NS,
    SlimebinArrays,
    extract_computed_leg_pos_row_njit as _extract_legs_row_njit,
    extract_dump_bones_row_njit as _extract_bones_row_njit,
    lookup_seg_psi_njit as _lookup_seg_psi_njit,
    mul_quat_wxyz3_s as _mul_q3_s,
    norm_wxyz_f32_s as _norm_q_f32_s,
    tick_ns_s as _tick_ns_s,
)
from shark_py.slimevr.bone import set_bone_rot_njit as _set_bone_rot_njit
from shark_py.slimevr.human_skeleton import (
    I_N_HEAD_BONES as _SK_I_NHEAD,
    I_PRE_ARM_MASK as _SK_I_PRE_ARM,
    SkeletonState,
    U_ASSEMBLED_L_CTRL as _SK_U_LCTRL,
    U_ASSEMBLED_R_CTRL as _SK_U_RCTRL,
    U_HAS_SEPARATE_WAIST as _SK_U_SEP_W,
    U_PAUSE_TRACKING as _SK_U_PAUSE,
    U_PRE_SPINE_SAVED as _SK_U_PRE_SP,
    skel_apply_constraints_njit as _skel_apply_constraints_njit,
    skel_recompute_post_ah_raw_njit as _skel_recompute_post_ah_raw_njit,
    skel_update_bones_njit as _skel_update_bones_njit,
    skel_update_computed_njit as _skel_update_computed_njit,
    skel_update_transforms_njit as _skel_update_transforms_njit,
)
from shark_py.slimevr.leg_tweaks import (
    LT_F64_STANDING_BLEND as _LT_F_BLEND,
    LT_F64_STEP_DT_OVERRIDE as _LT_F_DT_OVR,
    LT_U8_HMD_OFF_HEAD as _LT_U_OFF_H,
    LT_U8_STANDING_ACTIVE as _LT_U_STAND,
    LegTweaksState,
    leg_tweaks_step_njit as _lt_step_njit,
    make_leg_tweaks_state as _make_lt_state,
)
from shark_py.slimevr.math_quat import qto_mat3_s as _qto_mat3_s, wrap_deg as _wrap_deg_s
from shark_py.slimevr.stay_aligned import (
    StayAlignedState,
    make_stay_aligned_state as _make_sa_state,
    stay_aligned_step_njit as _sa_step_njit,
)
from shark_py.slimevr.tracker import (
    F_ACC as _TF_ACC,
    F_EXT6 as _TF_EXT6,
    F_IMU as _TF_IMU,
    F_NEED_RST as _TF_NEED_RST,
    F_POL_OK as _TF_POL_OK,
    F_POS as _TF_POS,
    F_ROT as _TF_ROT,
    F_SEND as _TF_SEND,
    SLOT_HEAD as _SL_HEAD,
    SLOT_L_HAND as _SL_LH,
    SLOT_R_HAND as _SL_RH,
    TrackerSoA,
    tracker_apply_playspace_yaw_njit as _trk_playspace_yaw_njit,
)
from shark_py.shark.analytical_smooth_spine import (
    SP_BUF_FLOOR_GAIN as _SP_F_GAIN,
    SP_U8_ENABLED as _SP_U_EN,
    SP_U8_IS_ACTIVE as _SP_U_ACT,
    SP_U8_PAUSED_AUTO_BONE as _SP_U_PAUSED,
    SpineState,
    spine_update_njit as _spine_update_njit,
)
from shark_py.shark.auto_heading_recovery import (
    AHR_B_FRESH_IN9 as _AHR_B_FRESH,
    AHR_B_PRES9 as _AHR_B_PRES,
    AHR_B_SD_FRESH as _AHR_B_SD_FRESH,
    AHR_F_INGEST_DT_S as _AHR_F_DT,
    AHR_F_LAST_UP_FRAC as _AHR_F_UPF,
    AHR_INGEST_CONTINUE as _AHR_FL_CONT,
    AHR_INGEST_DO5 as _AHR_FL_DO5,
    AHR_INGEST_IN_SEATED as _AHR_FL_IN_SD,
    AHR_INGEST_OPT_CHG as _AHR_FL_OPT_CHG,
    AHR_INGEST_RUN_SEATED as _AHR_FL_RUN_SD,
    AHR_I_CURRENT_RC as _AHR_I_RC,
    AHR_I_LAST_25HZ_NS as _AHR_I_L25,
    AHR_I_LAST_5HZ_NS as _AHR_I_L5,
    AHR_I_OPTICAL_6DOF_MASK as _AHR_I_OPT,
    AHR_I_RING5_N as _AHR_I_R5N,
    AHR_SD_ACC as _AHR_SD_ACC,
    AHR_SD_CUR as _AHR_SD_CUR,
    AHR_SD_DELTA as _AHR_SD_DELTA,
    AHR_SD_QW as _AHR_SD_QW,
    AHR_SD_QX as _AHR_SD_QX,
    AHR_SD_QY as _AHR_SD_QY,
    AHR_SD_QZ as _AHR_SD_QZ,
    AHR_SD_UPY as _AHR_SD_UPY,
    AHR_SD_YAW as _AHR_SD_YAW,
    AHR_U_COUP_CAL_LOCKED as _AHR_U_COUP_CAL,
    AHR_U_COUP_PAUSED_POSTURE as _AHR_U_COUP_PP,
    AHR_U_COUP_SIDEWAYS_GAZE as _AHR_U_COUP_SG,
    AHR_U_COUP_SVF_BAND_OK as _AHR_U_COUP_SVF,
    AHR_U_ENABLED as _AHR_U_EN,
    AHR_U_HAS_LEFT_ARM as _AHR_U_LA,
    AHR_U_HAS_NET as _AHR_U_NET,
    AHR_U_HAS_RIGHT_ARM as _AHR_U_RA,
    AHR_U_HAS_WAIST as _AHR_U_W,
    AHR_U_HMD_STABILIZING as _AHR_U_STAB,
    AHR_U_LAST_HMD_OFF_HEAD as _AHR_U_OFF_H,
    AHR_U_LAST_SVF_BAND_OK as _AHR_U_SVF_OK,
    AHR_U_PAUSED_CALIB as _AHR_U_PCAL,
    AHR_U_PAUSED_TRACK as _AHR_U_PTRK,
    AHR_U_SEATED_DRIFT_ENABLED as _AHR_U_SD_EN,
    AhrState,
    MIN_5HZ_FRAMES as _AHR_MIN_5HZ,
    RING_5HZ_CAP as _AHR_R5_CAP,
    SAMPLE_DT_5 as _AHR_DT5,
    UPRIGHT_FRAC_MIN as _AHR_UP_MIN,
    ahr_apply_downstream_njit as _ahr_apply_downstream_njit,
    ahr_comb_tgt_slot_njit as _ahr_comb_tgt_slot_njit,
    ahr_copy_yaw_sincos7_njit as _ahr_copy_yaw_sincos7_njit,
    ahr_ingest_post_seated_njit as _ahr_ingest_post_seated_njit,
    ahr_ingest_pre_seated_njit as _ahr_ingest_pre_seated_njit,
    ahr_on_recenter_shift_njit as _ahr_on_recenter_njit,
    ahr_step_bg_fusion_njit as _ahr_step_bg_fusion_njit,
    fnv1a64_ws_njit as _fnv1a64_ws_njit,
)
from shark_py.shark.bg_reference_estimator import (
    BG_I_CURRENT_RC as _BG_I_RC,
    BG_PF_T_PUB_SEC as _BG_PF_TPUB,
    BG_PF_T_SOLVE_SEC as _BG_PF_TSOL,
    BG_PF_WINDOW_END_T_SEC as _BG_PF_WEND,
    BG_PI_ARM_MASK as _BG_PI_ARM,
    BG_PI_MOUNT_EPOCH as _BG_PI_MEP,
    BG_PI_RC as _BG_PI_RC,
    BG_PI_SOLVE_SEQ as _BG_PI_SEQ,
    BG_PU_VALID as _BG_PU_VALID,
    BgRefState,
    bgref_get_sim_time_sec_njit as _bg_sim_t_njit,
    bgref_ingest_wxyz_njit as _bg_ingest_wxyz_njit,
    bgref_on_recenter_shift_njit as _bg_on_recenter_njit,
    bgref_request_strap_prior_reanchor_njit as _bg_req_reanchor_njit,
    bgref_set_hmd_stabilizing_njit as _bg_set_stab_njit,
    bgref_set_paused_tracking_njit as _bg_set_pause_njit,
)
from shark_py.shark.high_disturbance_filter import (
    K9_F_MINW as _K9_F_MINW,
    K9_F_PLIE as _K9_F_PLIE,
    K9_I_DAMPED_COUNT as _K9_I_DMPC,
    K9_SF_ACC_TRUST as _K9_SF_AT,
    K9_SF_EXT6 as _K9_SF_EXT6,
    K9_SF_HAS_DISP as _K9_SF_HDISP,
    K9_SF_NEED_RST as _K9_SF_NR,
    K9_SF_OPT as _K9_SF_OPT,
    K9_SF_PRESENT as _K9_SF_PRES,
    K9_SF_SEND as _K9_SF_SEND,
    K9_U_ACTIVE as _K9_U_ACT,
    K9_U_ENABLED as _K9_U_EN,
    K9_U_PAUSED_CAL as _K9_U_PCAL,
    K9State,
    k9_clear_damped_njit as _k9_clear_damped_njit,
    k9_is_slot_damped_njit as _k9_is_damped_njit,
    k9_is_slot_disturbed_njit as _k9_is_disturbed_njit,
    k9_reset_yaw_or_recenter_njit as _k9_on_recenter_njit,
    k9_step_njit as _k9_step_njit,
)
from shark_py.shark.hmd_recenter_guard import (
    HRG_F64_LAST_DYAW_RAD as _HRG_F_DYAW,
    HRG_F64_TOTAL_SHIFT_DEG as _HRG_F_TOT,
    HRG_U8_IS_HMD_LOST as _HRG_U_LOST,
    HRG_U8_IS_STABILIZING as _HRG_U_STAB,
    HmdRecenterState,
    RETURN_DEBOUNCE_S as _HRG_RET_DEB,
    hrg_update_njit as _hrg_update_njit,
)
from shark_py.shark.ik_math import hmd_yaw_rad as _hmd_yaw_rad_s, vertical_yaw_rad_from_mat3 as _vert_yaw_m3_s
from shark_py.shark.live_swap_monitor import (
    LiveSwapState,
    SW_I64_LAST_SKEL_NS as _SW_I_LAST,
    SW_I64_MIN_DT_NS as _SW_I_MINDT,
    SW_U8_ACTIVE_ALERT as _SW_U_ACT,
    live_swap_ingest_njit as _sw_ingest_njit,
)
from shark_py.shark.online_mounting import (
    DT_STEP_MIN_S as _OM_DT_MIN,
    OM_GF_LAST_ST as _OM_GF_LAST,
    OM_GI_HAS_ST as _OM_GI_HAS_ST,
    OM_SF_YAW_COMP as _OM_SF_YAW_COMP,
    OM_SI_OPT as _OM_SI_OPT,
    OM_U8_ENABLED as _OM_U_EN,
    OmState,
    om_apply_bgref_njit as _om_apply_bgref_njit,
    om_apply_downstream_njit as _om_apply_downstream_njit,
    om_copy_mount_sin_cos7_njit as _om_copy_sc7_njit,
    om_ingest_njit as _om_ingest_njit,
    om_pause_njit as _om_pause_njit,
    om_sync_coupling_njit as _om_sync_coupling_njit,
)
from shark_py.shark.otpe import (
    EB_GREEN as _OT_EB_GREEN,
    EB_SLIP as _OT_EB_SLIP,
    EB_VER as _OT_EB_VER,
    EF_SNAP_MEIG as _OT_EF_SNAP_MEIG,
    F_HMD_INST_OMEGA as _OT_F_OMG,
    I_COM_VALID as _OT_I_COMV,
    I_LOCKED_GREEN as _OT_I_LOCKG,
    I_SVF_VALID as _OT_I_SVFV,
    I_USABLE_MASK as _OT_I_UMASK,
    OtpeState,
    U_ENABLED as _OT_U_EN,
    U_HAS_CLEAN_RESET as _OT_U_CLEAN,
    U_HAS_LEFT_ARM as _OT_U_LA,
    U_HAS_RIGHT_ARM as _OT_U_RA,
    U_HAS_WAIST as _OT_U_W,
    otpe_apply_bgref_njit as _otpe_apply_bgref_njit,
    otpe_consume_pending_bg_reanchor_mask_njit as _otpe_consume_reanchor_njit,
    otpe_get_expected_eye_height_njit as _otpe_exp_eye_njit,
    otpe_is_edge_solved_njit as _otpe_is_edge_solved_njit,
    otpe_reset_yaw_njit as _otpe_reset_yaw_njit,
    otpe_step_direct_njit as _otpe_step_direct_njit,
)
from shark_py.shark.seated_lying_drift import (
    SD_GI_OPT_MASK as _SD_GI_OPT,
    SD_SF_PUBLISHED_APPLIED_DEG as _SD_SF_APP,
    SD_SF_PUBLISHED_EST_DPM as _SD_SF_EST,
    SD_U8_PUBLISHED_ACTIVE as _SD_U_PUB_ACTIVE,
    SD_U8_PUBLISHED_COUNT as _SD_U_PUB_COUNT,
    SD_U8_ENABLED as _SD_U_EN,
    SeatedDriftState,
    seated_drift_step_njit as _sd_step_njit,
)
from shark_py.shark.session_shift_detector import (
    SH_SF_LAST_SAMPLE_S as _SH_SF_LAST,
    SH_SI_DISMISSED as _SH_SI_DISM,
    SH_SI_HAS_LAST_SAMPLE as _SH_SI_HASL,
    SH_SI_SHIFT_DETECTED as _SH_SI_DET,
    SH_U8_ENABLED as _SH_U_EN,
    SH_U8_PAUSED as _SH_U_PAUSED,
    ShiftDetectorState,
    shift_flush_njit as _sh_flush_njit,
    shift_ingest_njit as _sh_ingest_njit,
    shift_reset_recenter_njit as _sh_reset_recenter_njit,
)
from shark_py.shark.tracker_accel_polarity import (
    AccelPolarityState,
    make_accel_polarity_state as _make_ap_state,
)

EVT_DONE: int = 0
EVT_RESET: int = 1
EVT_AH_TINYORI: int = 2
EVT_BGREF_TRIGGER: int = 3
EVT_BGREF_APPLY: int = 4
EVT_SWAP_EVAL: int = 5
EVT_CALIB_TICK: int = 6
EVT_RECENTER_SYNC: int = 7

PHASE_START: int = 0
PHASE_POST_RECENTER_SYNC: int = 1
PHASE_POST_BGREF_TRIGGER: int = 2
PHASE_POST_BGREF_APPLY: int = 3
PHASE_POST_SWAP_EVAL: int = 4
PHASE_POST_AH_INFER: int = 5

CFG_I_IS_6T: int = 0
CFG_I_ENFORCE_C: int = 1
CFG_I_LT_EN: int = 2
CFG_I_BG_EN: int = 3
CFG_I_DUMP_LV2: int = 4
CFG_I_TRACE_EN: int = 5
CFG_I_REF_SEEDED: int = 6
CFG_I_ASYNC_SWAP: int = 7
CFG_I_RUN_SA: int = 8
CFG_I_RUN_AP: int = 9
CFG_I_SKEL_HAS_LH: int = 10
CFG_I_SKEL_HAS_RH: int = 11
CFG_I_LEN: int = 16

CFG_F_BG_STRIDE_S: int = 0
CFG_F_TR_T0: int = 1
CFG_F_TR_T1: int = 2
CFG_F_TR_STEP: int = 3
CFG_F_YAW_D_BASE: int = 4
CFG_F_LEN: int = 24

RUN_I_RESUME_PHASE: int = 0
RUN_I_PREV_RC: int = 1
RUN_I_PREV_NS: int = 2
RUN_I_BG_HAS_PENDING: int = 3
RUN_I_BG_PUBLISH_AT_NS: int = 4
RUN_I_BG_IN_FLIGHT: int = 5
RUN_I_OUT_IDX: int = 6
RUN_I_TR_COUNT: int = 7
RUN_I_TR_EMITTED: int = 8
RUN_I_FEED_CALLS: int = 9
RUN_I_OTPE_CALLS: int = 10
RUN_I_AH_INGEST_CALLS: int = 11
RUN_I_SKEL_CALLS: int = 12
RUN_I_SPINE_CALLS: int = 13
RUN_I_COMP_LT_CALLS: int = 14
RUN_I_REC_COUNT: int = 15
RUN_I_SLIP_COUNT: int = 16
RUN_I_CUR_STAB: int = 17
RUN_I_CUR_F: int = 18
RUN_I_CUR_RC: int = 19
RUN_I_CUR_NOW_NS: int = 20
RUN_I_CUR_FLAGS: int = 21
RUN_I_AH_STATE_CODE: int = 22
RUN_I_AH_SVF_BAND_OK: int = 23
RUN_I_REC_FRAME_BASE: int = 32
RUN_I_SLIP_EDGE_BASE: int = 96
RUN_I_LOG_CAP: int = 64
RUN_I_LEN: int = 256

RUN_F_NEXT_INFER_S: int = 0
RUN_F_NEXT_BG_S: int = 1
RUN_F_NEXT_SWAP_S: int = 2
RUN_F_TR_LAST_T: int = 3
RUN_F_CUR_T_S: int = 4
RUN_F_CUR_DT_S: int = 5
RUN_F_CUR_HMD_AGE: int = 6
RUN_F_COS_PSI_BASE: int = 8
RUN_F_SIN_PSI_BASE: int = 17
RUN_F_AWORLD_BASE: int = 32
RUN_F_RADJ_BASE: int = 64
RUN_F_AGE9_BASE: int = 145
RUN_F_REC_DATA_BASE: int = 160
RUN_F_SLIP_T_BASE: int = 352
RUN_F_LEN: int = 512

TRACE_F64_COLS: int = 39
TRACE_I64_COLS: int = 24

_CHK_BONES_6T = np.array((0, 2, 3, 5, 6, 7, 11, 12, 15, 16), dtype=np.int32)
_CHK_BONES_9T = np.array((0, 2, 3, 5, 6, 7, 11, 12, 15, 16, 25, 26), dtype=np.int32)
_EDGE_PAR9 = np.array((0, 1, 0, 0, 3, 4, 2, 2, 0), dtype=np.int32)
_EDGE_CHI9 = np.array((1, 2, 3, 4, 5, 6, 7, 8, 2), dtype=np.int32)
_ZERO_F64_3 = np.zeros(3, dtype=np.float64)
_SWAP_HARD_AGE_MS = np.full(9, 50.0, dtype=np.float64)
_ID_Q4_F64 = np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)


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
    return PipelineBundle(
        skel.trk_soa, skel.state, sa_st, lt_st,
        mgr.otpe.state, mgr.auto_heading.seated_lying_drift.state, mgr.auto_heading.state,
        mgr.high_disturbance.state, mgr.online_mounting.state, mgr.analytical_spine.state,
        mgr.hmd_recenter_guard.state, ap_st, mgr.session_shift.state, mgr.live_swap.state,
        bg_obj.state,
    )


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


@_njit(nogil=True, cache=True)
def _edge_active_s(otpe: OtpeState, e: int) -> bool:
    if e <= 1:
        return otpe.u8[_OT_U_W] != 0
    if e <= 5:
        return True
    if e == 6:
        return otpe.u8[_OT_U_LA] != 0
    if e == 7:
        return otpe.u8[_OT_U_RA] != 0
    if e == 8:
        return otpe.u8[_OT_U_W] == 0
    return False


@_njit(nogil=True, cache=True)
def _sync_uch_arms_njit(skel: SkeletonState) -> None:
    ul = skel.bone_local_rot[3]
    uo = skel.bone_rot_offset[3]
    if uo[0] == 1.0 and uo[1] == 0.0 and uo[2] == 0.0 and uo[3] == 0.0:
        uw, ux, uy, uz = ul[0], ul[1], ul[2], ul[3]
    else:
        iw, ix, iy, iz = qinv_s(uo[0], uo[1], uo[2], uo[3])
        mw, mx, my, mz = qmul_s(ul[0], ul[1], ul[2], ul[3], iw, ix, iy, iz)
        uw, ux, uy, uz = qnorm_s(mw, mx, my, mz)
    pm = skel.pos_slot_map
    lr = skel.bone_local_rot
    ro = skel.bone_rot_offset
    if skel.u8[_SK_U_LCTRL] == 0:
        _set_bone_rot_njit(lr, ro, 29, uw, ux, uy, uz)
        if pm[19] < 0:
            _set_bone_rot_njit(lr, ro, 27, uw, ux, uy, uz)
        if pm[15] < 0 and pm[13] < 0:
            _set_bone_rot_njit(lr, ro, 25, uw, ux, uy, uz)
            _set_bone_rot_njit(lr, ro, 23, uw, ux, uy, uz)
            _set_bone_rot_njit(lr, ro, 21, uw, ux, uy, uz)
            if pm[17] < 0:
                _set_bone_rot_njit(lr, ro, 31, uw, ux, uy, uz)
                _set_bone_rot_njit(lr, ro, 33, uw, ux, uy, uz)
    if skel.u8[_SK_U_RCTRL] == 0:
        _set_bone_rot_njit(lr, ro, 30, uw, ux, uy, uz)
        if pm[20] < 0:
            _set_bone_rot_njit(lr, ro, 28, uw, ux, uy, uz)
        if pm[16] < 0 and pm[14] < 0:
            _set_bone_rot_njit(lr, ro, 26, uw, ux, uy, uz)
            _set_bone_rot_njit(lr, ro, 24, uw, ux, uy, uz)
            _set_bone_rot_njit(lr, ro, 22, uw, ux, uy, uz)
            if pm[18] < 0:
                _set_bone_rot_njit(lr, ro, 32, uw, ux, uy, uz)
                _set_bone_rot_njit(lr, ro, 34, uw, ux, uy, uz)


@_njit(nogil=True, cache=True)
def _feed_frame_njit(
    trk: TrackerSoA, sb: SlimebinArrays, f: int, now_ns: int, flags: np.uint32, rc: int,
    is_6t: bool, cos_psi: np.ndarray, sin_psi: np.ndarray,
    a_world: np.ndarray, r_adj: np.ndarray, age9: np.ndarray,
) -> float:
    disc_tick = now_ns - 1_000_000_000
    if disc_tick < 1:
        disc_tick = 1
    hc = (flags & np.uint32(_HR_HMD_CONN)) != np.uint32(0)
    trk.status[_SL_HEAD] = np.uint8(1 if hc else 0)
    if hc:
        trk.flags[_SL_HEAD] = trk.flags[_SL_HEAD] | np.uint8(_TF_SEND)
    else:
        trk.flags[_SL_HEAD] = trk.flags[_SL_HEAD] & np.uint8(~_TF_SEND & 0xFF)
    trk.pos[_SL_HEAD, 0] = np.float64(sb.nat_pos[f, 0, 0])
    trk.pos[_SL_HEAD, 1] = np.float64(sb.nat_pos[f, 0, 1])
    trk.pos[_SL_HEAD, 2] = np.float64(sb.nat_pos[f, 0, 2])
    hw, hx, hy, hz = _norm_q_f32_s(sb.nat_rot[f, 0, 0], sb.nat_rot[f, 0, 1], sb.nat_rot[f, 0, 2], sb.nat_rot[f, 0, 3])
    trk.raw_rot[_SL_HEAD, 0] = hw; trk.raw_rot[_SL_HEAD, 1] = hx; trk.raw_rot[_SL_HEAD, 2] = hy; trk.raw_rot[_SL_HEAD, 3] = hz
    trk.rot[_SL_HEAD, 0] = hw; trk.rot[_SL_HEAD, 1] = hx; trk.rot[_SL_HEAD, 2] = hy; trk.rot[_SL_HEAD, 3] = hz
    trk.phys_rot[_SL_HEAD, 0] = hw; trk.phys_rot[_SL_HEAD, 1] = hx; trk.phys_rot[_SL_HEAD, 2] = hy; trk.phys_rot[_SL_HEAD, 3] = hz
    ha_raw = np.float64(sb.nat_age[f, 0])
    trk.last_ns[_SL_HEAD] = _tick_ns_s(hc, ha_raw, now_ns, disc_tick)
    hmd_age = (ha_raw if ha_raw >= 0.0 else 0.0) if hc else 1e9
    trk.age_ms[_SL_HEAD] = hmd_age

    if sb.has_hand_l[0] != 0:
        lc = (flags & np.uint32(_HR_LH_CONN)) != np.uint32(0)
        trk.status[_SL_LH] = np.uint8(1 if lc else 0)
        base_h = trk.flags[_SL_LH] | np.uint8(_TF_POS | _TF_ROT)
        trk.flags[_SL_LH] = (base_h | np.uint8(_TF_SEND)) if lc else (base_h & np.uint8(~_TF_SEND & 0xFF))
        trk.pos[_SL_LH, 0] = np.float64(sb.nat_pos[f, 1, 0])
        trk.pos[_SL_LH, 1] = np.float64(sb.nat_pos[f, 1, 1])
        trk.pos[_SL_LH, 2] = np.float64(sb.nat_pos[f, 1, 2])
        lw, lx, ly, lz = _norm_q_f32_s(sb.nat_rot[f, 1, 0], sb.nat_rot[f, 1, 1], sb.nat_rot[f, 1, 2], sb.nat_rot[f, 1, 3])
        trk.raw_rot[_SL_LH, 0] = lw; trk.raw_rot[_SL_LH, 1] = lx; trk.raw_rot[_SL_LH, 2] = ly; trk.raw_rot[_SL_LH, 3] = lz
        trk.rot[_SL_LH, 0] = lw; trk.rot[_SL_LH, 1] = lx; trk.rot[_SL_LH, 2] = ly; trk.rot[_SL_LH, 3] = lz
        trk.phys_rot[_SL_LH, 0] = lw; trk.phys_rot[_SL_LH, 1] = lx; trk.phys_rot[_SL_LH, 2] = ly; trk.phys_rot[_SL_LH, 3] = lz
        la_raw = np.float64(sb.nat_age[f, 1])
        trk.last_ns[_SL_LH] = _tick_ns_s(lc, la_raw, now_ns, disc_tick)
        trk.age_ms[_SL_LH] = (la_raw if la_raw >= 0.0 else 0.0) if lc else 1e9

    if sb.has_hand_r[0] != 0:
        rc_h = (flags & np.uint32(_HR_RH_CONN)) != np.uint32(0)
        trk.status[_SL_RH] = np.uint8(1 if rc_h else 0)
        base_h = trk.flags[_SL_RH] | np.uint8(_TF_POS | _TF_ROT)
        trk.flags[_SL_RH] = (base_h | np.uint8(_TF_SEND)) if rc_h else (base_h & np.uint8(~_TF_SEND & 0xFF))
        trk.pos[_SL_RH, 0] = np.float64(sb.nat_pos[f, 2, 0])
        trk.pos[_SL_RH, 1] = np.float64(sb.nat_pos[f, 2, 1])
        trk.pos[_SL_RH, 2] = np.float64(sb.nat_pos[f, 2, 2])
        rw, rx, ry, rz = _norm_q_f32_s(sb.nat_rot[f, 2, 0], sb.nat_rot[f, 2, 1], sb.nat_rot[f, 2, 2], sb.nat_rot[f, 2, 3])
        trk.raw_rot[_SL_RH, 0] = rw; trk.raw_rot[_SL_RH, 1] = rx; trk.raw_rot[_SL_RH, 2] = ry; trk.raw_rot[_SL_RH, 3] = rz
        trk.rot[_SL_RH, 0] = rw; trk.rot[_SL_RH, 1] = rx; trk.rot[_SL_RH, 2] = ry; trk.rot[_SL_RH, 3] = rz
        trk.phys_rot[_SL_RH, 0] = rw; trk.phys_rot[_SL_RH, 1] = rx; trk.phys_rot[_SL_RH, 2] = ry; trk.phys_rot[_SL_RH, 3] = rz
        ra_raw = np.float64(sb.nat_age[f, 2])
        trk.last_ns[_SL_RH] = _tick_ns_s(rc_h, ra_raw, now_ns, disc_tick)
        trk.age_ms[_SL_RH] = (ra_raw if ra_raw >= 0.0 else 0.0) if rc_h else 1e9

    rmo_now = (sb.use_rmo[0] != 0) and (rc == sb.rmo_rc[0])
    for j in range(9):
        ic = (flags & (np.uint32(1) << np.uint32(_HR_IMU_BASE + j))) != np.uint32(0)
        ia_raw = np.float64(sb.imu_age[f, j])
        ax = np.float64(sb.imu_acc[f, j, 0])
        ay = np.float64(sb.imu_acc[f, j, 1])
        az = np.float64(sb.imu_acc[f, j, 2])
        cp = cos_psi[j]
        sp_v = sin_psi[j]
        awx = cp * ax + sp_v * az
        awy = ay
        awz = -sp_v * ax + cp * az
        a_world[j * 3] = awx
        a_world[j * 3 + 1] = awy
        a_world[j * 3 + 2] = awz
        rw, rx, ry, rz = _norm_q_f32_s(sb.imu_raw_q[f, j, 0], sb.imu_raw_q[f, j, 1], sb.imu_raw_q[f, j, 2], sb.imu_raw_q[f, j, 3])
        if rmo_now:
            qw, qx, qy, qz = _mul_q3_s(
                sb.rmo_l_wxyz[j, 0], sb.rmo_l_wxyz[j, 1], sb.rmo_l_wxyz[j, 2], sb.rmo_l_wxyz[j, 3],
                rw, rx, ry, rz,
                sb.rmo_r_wxyz[j, 0], sb.rmo_r_wxyz[j, 1], sb.rmo_r_wxyz[j, 2], sb.rmo_r_wxyz[j, 3],
            )
        else:
            qw, qx, qy, qz = _norm_q_f32_s(sb.imu_adj_q[f, j, 0], sb.imu_adj_q[f, j, 1], sb.imu_adj_q[f, j, 2], sb.imu_adj_q[f, j, 3])
        tk_ns = _tick_ns_s(ic, ia_raw, now_ns, disc_tick)
        act = (not is_6t) or (j != 1 and j != 7 and j != 8)
        age_val = (ia_raw if ia_raw >= 0.0 else 0.0) if ic else 1e9
        age9[j] = age_val if act else 0.0
        trk.status[j] = np.uint8(1 if ic else 0)
        if ic:
            trk.flags[j] = trk.flags[j] | np.uint8(_TF_SEND)
        else:
            trk.flags[j] = trk.flags[j] & np.uint8(~_TF_SEND & 0xFF)
        trk.raw_rot[j, 0] = qw; trk.raw_rot[j, 1] = qx; trk.raw_rot[j, 2] = qy; trk.raw_rot[j, 3] = qz
        trk.rot[j, 0] = qw; trk.rot[j, 1] = qx; trk.rot[j, 2] = qy; trk.rot[j, 3] = qz
        trk.phys_rot[j, 0] = qw; trk.phys_rot[j, 1] = qx; trk.phys_rot[j, 2] = qy; trk.phys_rot[j, 3] = qz
        trk.acc[j, 0] = awx; trk.acc[j, 1] = awy; trk.acc[j, 2] = awz
        trk.last_ns[j] = tk_ns
        trk.age_ms[j] = age_val
        trk.raw_body_rot[j, 0] = rw; trk.raw_body_rot[j, 1] = rx; trk.raw_body_rot[j, 2] = ry; trk.raw_body_rot[j, 3] = rz
        trk.raw_body_acc[j, 0] = ax; trk.raw_body_acc[j, 1] = ay; trk.raw_body_acc[j, 2] = az
        trk.raw_body_last_ns[j] = tk_ns
        trk.raw_body_flags[j] = np.uint8((_TF_SEND if ic else 0) | _TF_ROT | _TF_ACC | _TF_IMU | _TF_POL_OK)
        _qto_mat3_s(qw, qx, qy, qz, r_adj, j * 9)

    if is_6t:
        a_world[3] = a_world[0]; a_world[4] = a_world[1]; a_world[5] = a_world[2]
        age9[1] = age9[0]
        for k in range(21, 27):
            a_world[k] = 0.0
        age9[7] = 0.0; age9[8] = 0.0
        for m in range(9):
            r_adj[9 + m] = r_adj[m]
        for base in (63, 72):
            for m in range(9):
                r_adj[base + m] = 1.0 if (m == 0 or m == 4 or m == 8) else 0.0
    return hmd_age


@_njit(nogil=True, cache=True)
def _step_hrg_njit(
    hrg: HmdRecenterState, trk: TrackerSoA, out: LivePoseOutArrays, f: int, now_ns: int, t_s: float,
    is_6t: bool, run_i64: np.ndarray, run_f64: np.ndarray,
) -> int:
    h_fl = trk.flags[_SL_HEAD]
    h_tk = trk.last_ns[_SL_HEAD]
    hmd_ok = (
        ((h_fl & np.uint8(_TF_SEND)) != 0)
        and ((h_fl & np.uint8(_TF_POS)) != 0)
        and ((h_fl & np.uint8(_TF_ROT)) != 0)
        and (h_tk <= 0 or float(now_ns - h_tk) * 1e-6 <= 100.0)
    )
    n_cur = 0
    s_ids2 = hrg.s_ids[2]
    s_q4_2 = hrg.s_q4[2]
    for j in range(9):
        if is_6t and (j == 1 or j == 7 or j == 8):
            continue
        rfl = trk.raw_body_flags[j]
        rtk = trk.raw_body_last_ns[j]
        if ((rfl & np.uint8(_TF_SEND)) != 0) and (rtk <= 0 or float(now_ns - rtk) * 1e-6 <= 50.0):
            s_ids2[n_cur] = 101 + j
            s_q4_2[n_cur, 0] = trk.raw_body_rot[j, 0]
            s_q4_2[n_cur, 1] = trk.raw_body_rot[j, 1]
            s_q4_2[n_cur, 2] = trk.raw_body_rot[j, 2]
            s_q4_2[n_cur, 3] = trk.raw_body_rot[j, 3]
            n_cur += 1
    p_now = trk.pos[_SL_HEAD] if hmd_ok else hrg.zero3
    q_now = trk.rot[_SL_HEAD] if hmd_ok else hrg.tmp_q
    rec_ev = int(_hrg_update_njit(hrg, hmd_ok, p_now, q_now, False, hrg.zero3, s_ids2, s_q4_2, n_cur, now_ns))
    if rec_ev == 2:
        out.out_i64[_OI_HMD_LOST] += 1
    elif rec_ev == 3:
        out.out_i64[_OI_STALL] += 1
    elif rec_ev == 4:
        out.out_i64[_OI_GLITCH] += 1
    if rec_ev == 1:
        rc_i = int(run_i64[RUN_I_REC_COUNT])
        if rc_i < RUN_I_LOG_CAP:
            run_i64[RUN_I_REC_FRAME_BASE + rc_i] = f
            ro = RUN_F_REC_DATA_BASE + rc_i * 3
            run_f64[ro] = t_s
            run_f64[ro + 1] = hrg.f64[_HRG_F_DYAW] * RAD_TO_DEG
            run_f64[ro + 2] = hrg.f64[_HRG_F_TOT]
            run_i64[RUN_I_REC_COUNT] = rc_i + 1
    return rec_ev


@_njit(nogil=True, cache=True)
def _step_ahr_ingest_njit(
    ahr: AhrState, otpe: OtpeState, trk: TrackerSoA, sd: SeatedDriftState, pause_trk: bool,
    now_ns: int, f: int, is_6t: bool, skel_has_lh: bool, skel_has_rh: bool, run_i64: np.ndarray,
) -> None:
    if ahr.u8[_AHR_U_EN] == 0 or ahr.u8[_AHR_U_PTRK] != 0 or pause_trk:
        ahr.u8[10] = 0
        ahr.u8[11] = 0
        ahr.i64[13] = 0
        ahr.i64[15] = 0
        return
    hw = not is_6t
    hl = (not is_6t) and ((trk.flags[7] & np.uint8(_TF_SEND)) != 0) and ((trk.flags[7] & np.uint8(_TF_NEED_RST)) == 0)
    hr = (not is_6t) and ((trk.flags[8] & np.uint8(_TF_SEND)) != 0) and ((trk.flags[8] & np.uint8(_TF_NEED_RST)) == 0)
    h_tk = trk.last_ns[_SL_HEAD]
    h_fl = trk.flags[_SL_HEAD]
    head_valid = (
        ((h_fl & np.uint8(_TF_SEND)) != 0)
        and ((h_fl & np.uint8(_TF_POS)) != 0)
        and ((h_fl & np.uint8(_TF_ROT)) != 0)
        and (h_tk <= 0 or float(now_ns - h_tk) * 1e-6 <= 50.0)
    )
    if head_valid:
        ahr.nat_pq[0, 0] = trk.pos[_SL_HEAD, 0]
        ahr.nat_pq[0, 1] = trk.pos[_SL_HEAD, 1]
        ahr.nat_pq[0, 2] = trk.pos[_SL_HEAD, 2]
        ahr.nat_pq[0, 3] = trk.rot[_SL_HEAD, 0]
        ahr.nat_pq[0, 4] = trk.rot[_SL_HEAD, 1]
        ahr.nat_pq[0, 5] = trk.rot[_SL_HEAD, 2]
        ahr.nat_pq[0, 6] = trk.rot[_SL_HEAD, 3]
    rl = otpe.r_adj
    opt_mask = 0
    any_rst = False
    for s in range(9):
        if (s == 7 and not hl) or (s == 8 and not hr):
            ahr.b9[_AHR_B_PRES, s] = False
            continue
        src = 0 if (s == 1 and not hw) else s
        sfl = trk.flags[src]
        if (sfl & np.uint8(_TF_EXT6)) != 0:
            opt_mask |= 1 << s
        elif s < 7 and (s != 1 or hw) and ((sfl & np.uint8(_TF_SEND)) != 0) and ((sfl & np.uint8(_TF_NEED_RST)) != 0):
            any_rst = True
        ahr.b9[_AHR_B_PRES, s] = True
        ahr.raw_q9[s, 0] = trk.raw_rot[src, 0]; ahr.raw_q9[s, 1] = trk.raw_rot[src, 1]
        ahr.raw_q9[s, 2] = trk.raw_rot[src, 2]; ahr.raw_q9[s, 3] = trk.raw_rot[src, 3]
        ahr.phys_q9[s, 0] = trk.phys_rot[src, 0]; ahr.phys_q9[s, 1] = trk.phys_rot[src, 1]
        ahr.phys_q9[s, 2] = trk.phys_rot[src, 2]; ahr.phys_q9[s, 3] = trk.phys_rot[src, 3]
        ahr.acc9[s, 0] = trk.acc[src, 0]; ahr.acc9[s, 1] = trk.acc[src, 1]; ahr.acc9[s, 2] = trk.acc[src, 2]
        stk = trk.last_ns[src]
        ahr.b9[_AHR_B_FRESH, s] = ((sfl & np.uint8(_TF_SEND)) != 0) and (stk <= 0 or float(now_ns - stk) * 1e-6 <= 50.0)
    fl = int(_ahr_ingest_pre_seated_njit(
        ahr, pause_trk, True, hw, hl, hr, opt_mask,
        otpe.u8[_OT_U_CLEAN] != 0, any_rst, True, head_valid, rl, now_ns,
    ))
    if (fl & _AHR_FL_OPT_CHG) != 0:
        sd.gi[_SD_GI_OPT] = opt_mask
    if (fl & _AHR_FL_CONT) == 0:
        return
    sd.u8[_SD_U_EN] = np.uint8(1 if (ahr.u8[_AHR_U_EN] != 0 and ahr.u8[_AHR_U_SD_EN] != 0) else 0)
    if (fl & _AHR_FL_RUN_SD) != 0:
        _sd_step_njit(
            sd, ahr.f64[_AHR_F_DT], (fl & _AHR_FL_IN_SD) != 0, hw, hl, hr, opt_mask,
            ahr.scratch_sd[_AHR_SD_QX], ahr.scratch_sd[_AHR_SD_QY], ahr.scratch_sd[_AHR_SD_QZ], ahr.scratch_sd[_AHR_SD_QW],
            ahr.scratch_sd[_AHR_SD_ACC], ahr.b9[_AHR_B_SD_FRESH], ahr.scratch_sd[_AHR_SD_YAW], ahr.scratch_sd[_AHR_SD_UPY],
            ahr.scratch_sd[_AHR_SD_CUR], ahr.scratch_sd[_AHR_SD_DELTA],
        )
    lh_pok = False; lh_rok = False; rh_pok = False; rh_rok = False
    if (fl & _AHR_FL_DO5) != 0:
        if skel_has_lh:
            lfl = trk.flags[_SL_LH]; ltk = trk.last_ns[_SL_LH]
            if ((lfl & np.uint8(_TF_SEND)) != 0) and ((lfl & np.uint8(_TF_POS)) != 0) and (ltk <= 0 or float(now_ns - ltk) * 1e-6 <= 50.0):
                lh_pok = True
                ahr.nat_pq[1, 0] = trk.pos[_SL_LH, 0]; ahr.nat_pq[1, 1] = trk.pos[_SL_LH, 1]; ahr.nat_pq[1, 2] = trk.pos[_SL_LH, 2]
                if (lfl & np.uint8(_TF_ROT)) != 0:
                    lh_rok = True
                    ahr.nat_pq[1, 3] = trk.rot[_SL_LH, 0]; ahr.nat_pq[1, 4] = trk.rot[_SL_LH, 1]
                    ahr.nat_pq[1, 5] = trk.rot[_SL_LH, 2]; ahr.nat_pq[1, 6] = trk.rot[_SL_LH, 3]
        if skel_has_rh:
            rfl = trk.flags[_SL_RH]; rtk = trk.last_ns[_SL_RH]
            if ((rfl & np.uint8(_TF_SEND)) != 0) and ((rfl & np.uint8(_TF_POS)) != 0) and (rtk <= 0 or float(now_ns - rtk) * 1e-6 <= 50.0):
                rh_pok = True
                ahr.nat_pq[2, 0] = trk.pos[_SL_RH, 0]; ahr.nat_pq[2, 1] = trk.pos[_SL_RH, 1]; ahr.nat_pq[2, 2] = trk.pos[_SL_RH, 2]
                if (rfl & np.uint8(_TF_ROT)) != 0:
                    rh_rok = True
                    ahr.nat_pq[2, 3] = trk.rot[_SL_RH, 0]; ahr.nat_pq[2, 4] = trk.rot[_SL_RH, 1]
                    ahr.nat_pq[2, 5] = trk.rot[_SL_RH, 2]; ahr.nat_pq[2, 6] = trk.rot[_SL_RH, 3]
    svf_v = otpe.i64[_OT_I_SVFV] != 0
    l25 = ahr.i64[_AHR_I_L25]
    do25 = svf_v and (l25 == 0 or (now_ns - l25) >= 39_000_000)
    untr = 0
    if do25:
        for s in range(9):
            if (s == 7 and not hl) or (s == 8 and not hr):
                continue
            src = 0 if (s == 1 and not hw) else s
            if (trk.flags[src] & np.uint8(_TF_POL_OK)) == 0:
                untr |= 1 << s
    entered = int(_ahr_ingest_post_seated_njit(
        ahr, fl, hw, hl, hr, lh_pok, lh_rok, rh_pok, rh_rok,
        svf_v, otpe.a_f, otpe.k_f, otpe.ah_f, rl,
        otpe.a_com_ch, otpe.k_com_ch, otpe.ah_com, otpe.i64[_OT_I_COMV] != 0,
        otpe.f64[_OT_F_OMG], int(otpe.i64[_OT_I_UMASK]), _otpe_exp_eye_njit(otpe),
        untr, now_ns, f,
    ))
    if entered != 0:
        run_i64[RUN_I_AH_STATE_CODE] = _compute_ah_state_code_njit(ahr)
        run_i64[RUN_I_AH_SVF_BAND_OK] = int(ahr.u8[_AHR_U_SVF_OK])


@_njit(nogil=True, cache=True)
def _step_om_ingest_njit(
    om: OmState, trk: TrackerSoA, otpe: OtpeState, k9: K9State, pause_trk: bool,
    ahr_flags: np.ndarray, online_deg: np.ndarray, svf_obs: np.ndarray, svf_ni: np.ndarray,
    now_ns: int, is_6t: bool,
) -> None:
    if om.u8[_OM_U_EN] == 0:
        return
    if pause_trk:
        _om_pause_njit(om)
        return
    if (trk.flags[_SL_HEAD] & np.uint8(_TF_SEND)) == 0:
        return
    hw = not is_6t
    for s in (0, 2, 3, 4, 5, 6):
        if (trk.flags[s] & np.uint8(_TF_SEND)) == 0:
            return
    if hw and (trk.flags[1] & np.uint8(_TF_SEND)) == 0:
        return
    now_s = float(now_ns) * 1e-9
    if (not math.isfinite(now_s)) or (om.gi[_OM_GI_HAS_ST] != 0 and -0.5 <= (now_s - om.gf[_OM_GF_LAST]) < _OM_DT_MIN):
        return
    htk = trk.last_ns[_SL_HEAD]
    hv = ((trk.flags[_SL_HEAD] & np.uint8(_TF_POS)) != 0) and ((trk.flags[_SL_HEAD] & np.uint8(_TF_ROT)) != 0) and (htk <= 0 or float(now_ns - htk) * 1e-6 <= 50.0)
    om.s_hp[0] = trk.pos[_SL_HEAD, 0]; om.s_hp[1] = trk.pos[_SL_HEAD, 1]; om.s_hp[2] = trk.pos[_SL_HEAD, 2]
    om.s_hr[0] = trk.rot[_SL_HEAD, 1]; om.s_hr[1] = trk.rot[_SL_HEAD, 2]; om.s_hr[2] = trk.rot[_SL_HEAD, 3]; om.s_hr[3] = trk.rot[_SL_HEAD, 0]
    for s in range(7):
        if s == 1 and not hw:
            om.s_opt[1] = 0; om.s_acc_t[1] = 1; om.s_max_age[1] = 50.0
            om.s_bv[1] = False; om.s_bag[1] = 1e9
            om.s_br[4] = 0.0; om.s_br[5] = 0.0; om.s_br[6] = 0.0; om.s_br[7] = 1.0
            om.s_ba[3] = 0.0; om.s_ba[4] = 0.0; om.s_ba[5] = 0.0
            continue
        sfl = trk.flags[s]
        opt = (sfl & np.uint8(_TF_EXT6)) != 0
        acc_t = (not opt) and ((sfl & np.uint8(_TF_ACC)) != 0) and ((sfl & np.uint8(_TF_POL_OK)) != 0)
        om.s_opt[s] = np.int8(1 if opt else 0)
        om.s_acc_t[s] = np.int8(1 if acc_t else 0)
        om.s_max_age[s] = 50.0
        ldt = trk.last_ns[s]
        age = float(now_ns - ldt) * 1e-6 if (ldt > 0 and now_ns > ldt) else 0.0
        om.s_bag[s] = age
        om.s_bv[s] = ((sfl & np.uint8(_TF_SEND)) != 0) and ((sfl & np.uint8(_TF_ROT)) != 0) and (age <= 50.0)
        om.s_br[s * 4] = trk.phys_rot[s, 1]; om.s_br[s * 4 + 1] = trk.phys_rot[s, 2]
        om.s_br[s * 4 + 2] = trk.phys_rot[s, 3]; om.s_br[s * 4 + 3] = trk.phys_rot[s, 0]
        if acc_t:
            om.s_ba[s * 3] = trk.acc[s, 0]; om.s_ba[s * 3 + 1] = trk.acc[s, 1]; om.s_ba[s * 3 + 2] = trk.acc[s, 2]
        else:
            om.s_ba[s * 3] = 0.0; om.s_ba[s * 3 + 1] = 0.0; om.s_ba[s * 3 + 2] = 0.0
    eh = _otpe_exp_eye_njit(otpe)
    ah_on = (ahr_flags[_AHR_U_EN] != 0) and (ahr_flags[_AHR_U_PCAL] == 0)
    k9_on = (k9.u8[_K9_U_EN] != 0) and (k9.u8[_K9_U_PCAL] == 0)
    otpe_on = otpe.u8[_OT_U_EN] != 0
    for k in range(9):
        om.k9_dist[k] = _k9_is_disturbed_njit(k9, k) if k9_on else False
        om.str_ed[k] = _otpe_is_edge_solved_njit(otpe, k) if otpe_on else False
    c_cal = False
    c_svf = False
    c_pp = False
    c_sg = False
    c_oh = False
    if ah_on:
        c_cal = ahr_flags[_AHR_U_COUP_CAL] != 0
        c_svf = ahr_flags[_AHR_U_COUP_SVF] != 0
        c_pp = ahr_flags[_AHR_U_COUP_PP] != 0
        c_sg = ahr_flags[_AHR_U_COUP_SG] != 0
        c_oh = ahr_flags[_AHR_U_OFF_H] != 0
    k9_plie = k9.f64[_K9_F_PLIE] if k9_on else 0.0
    _om_sync_coupling_njit(
        om, eh, ah_on, c_cal, c_svf, c_pp, c_sg, c_oh,
        online_deg, svf_obs, svf_ni,
        k9_on, k9_plie, om.k9_dist, otpe_on, om.str_ed,
    )
    _om_ingest_njit(om, now_s, om.s_hp, om.s_hr, hv, om.s_br, om.s_ba, om.s_bag, om.s_bv, is_6t, om.s_opt, om.s_acc_t, om.s_max_age)


@_njit(nogil=True, cache=True)
def _step_bg_ingest_njit(
    trk: TrackerSoA, bg: BgRefState, pause_trk: bool, otpe_clean: bool, sb: SlimebinArrays,
    now_ns: int, is_6t: bool,
) -> None:
    hw = not is_6t
    hl = (not is_6t) and ((trk.flags[7] & np.uint8(_TF_SEND)) != 0) and ((trk.flags[7] & np.uint8(_TF_NEED_RST)) == 0)
    hr = (not is_6t) and ((trk.flags[8] & np.uint8(_TF_SEND)) != 0) and ((trk.flags[8] & np.uint8(_TF_NEED_RST)) == 0)
    fresh9 = bg.input_fresh
    pq9 = bg.input_quats
    aw9 = bg.input_acc
    opt_m = 0
    for s in range(9):
        if s == 1 and not hw:
            src = 0
        elif (s == 7 and not hl) or (s == 8 and not hr):
            src = 2
        else:
            src = s
        sfl = trk.flags[src]
        if (s != 7 or hl) and (s != 8 or hr) and ((sfl & np.uint8(_TF_EXT6)) != 0):
            opt_m |= 1 << s
        pq9[s, 0] = trk.phys_rot[src, 0]; pq9[s, 1] = trk.phys_rot[src, 1]
        pq9[s, 2] = trk.phys_rot[src, 2]; pq9[s, 3] = trk.phys_rot[src, 3]
        aw9[s, 0] = trk.acc[src, 0]; aw9[s, 1] = trk.acc[src, 1]; aw9[s, 2] = trk.acc[src, 2]
        ldt = trk.last_ns[src]
        age = float(now_ns - ldt) * 1e-6 if (ldt > 0 and now_ns > ldt) else 0.0
        fresh9[s] = np.uint8(1 if (((sfl & np.uint8(_TF_SEND)) != 0) and ((sfl & np.uint8(_TF_ROT)) != 0) and age <= 50.0) else 0)
    htk = trk.last_ns[_SL_HEAD]
    hage = float(now_ns - htk) * 1e-6 if (htk > 0 and now_ns > htk) else 0.0
    nat_ok = ((trk.flags[_SL_HEAD] & np.uint8(_TF_SEND)) != 0) and ((trk.flags[_SL_HEAD] & np.uint8(_TF_POS)) != 0) and ((trk.flags[_SL_HEAD] & np.uint8(_TF_ROT)) != 0) and hage <= 50.0
    lh_ok = False
    if sb.has_hand_l[0] != 0:
        ltk = trk.last_ns[_SL_LH]
        lage = float(now_ns - ltk) * 1e-6 if (ltk > 0 and now_ns > ltk) else 0.0
        lh_ok = ((trk.flags[_SL_LH] & np.uint8(_TF_SEND)) != 0) and ((trk.flags[_SL_LH] & np.uint8(_TF_POS)) != 0) and lage <= 50.0
    rh_ok = False
    if sb.has_hand_r[0] != 0:
        rtk = trk.last_ns[_SL_RH]
        rage = float(now_ns - rtk) * 1e-6 if (rtk > 0 and now_ns > rtk) else 0.0
        rh_ok = ((trk.flags[_SL_RH] & np.uint8(_TF_SEND)) != 0) and ((trk.flags[_SL_RH] & np.uint8(_TF_POS)) != 0) and rage <= 50.0
    _bg_ingest_wxyz_njit(
        bg, now_ns, pq9, aw9, trk.pos[_SL_HEAD], trk.rot[_SL_HEAD], fresh9, nat_ok,
        trk.pos[_SL_LH], lh_ok, trk.pos[_SL_RH], rh_ok,
        is_6t, hl, hr, pause_trk, opt_m, otpe_clean, False,
    )


@_njit(nogil=True, cache=True)
def _step_shift_njit(
    sh: ShiftDetectorState, trk: TrackerSoA, pause_trk: bool, g_blk: bool, now_ns: int,
    is_6t: bool,
) -> None:
    if sh.u8[_SH_U_EN] == 0 or sh.si[_SH_SI_DET] != 0 or sh.si[_SH_SI_DISM] != 0:
        return
    hfl = trk.flags[_SL_HEAD]
    h_ok = ((hfl & np.uint8(_TF_SEND)) != 0) and ((hfl & np.uint8(_TF_POS)) != 0) and ((hfl & np.uint8(_TF_ROT)) != 0)
    if sh.u8[_SH_U_PAUSED] != 0 or pause_trk or g_blk or (not h_ok):
        _sh_flush_njit(sh)
        return
    htk = trk.last_ns[_SL_HEAD]
    h_age = max(0.0, float(now_ns - htk) * 1e-6) if htk > 0 else 0.0
    if h_age > 100.0:
        _sh_flush_njit(sh)
        return
    now_s = float(now_ns) * 1e-9
    if sh.si[_SH_SI_HASL] != 0 and (-0.5 <= (now_s - sh.sf[_SH_SF_LAST]) < 0.019):
        return
    sh.hp[0] = trk.pos[_SL_HEAD, 0]; sh.hp[1] = trk.pos[_SL_HEAD, 1]; sh.hp[2] = trk.pos[_SL_HEAD, 2]
    sh.hr[0] = trk.rot[_SL_HEAD, 0]; sh.hr[1] = trk.rot[_SL_HEAD, 1]; sh.hr[2] = trk.rot[_SL_HEAD, 2]; sh.hr[3] = trk.rot[_SL_HEAD, 3]
    hw = not is_6t
    for k in range(7):
        if k == 1 and not hw:
            sh.bv[1] = np.uint8(0); sh.ba[1] = 1e9
            continue
        sfl = trk.flags[k]
        if ((sfl & np.uint8(_TF_SEND)) == 0) or ((sfl & np.uint8(_TF_ROT)) == 0) or ((sfl & np.uint8(_TF_POL_OK)) == 0) or ((sfl & np.uint8(_TF_NEED_RST)) != 0) or ((sfl & np.uint8(_TF_EXT6)) != 0):
            sh.bv[k] = np.uint8(0); sh.ba[k] = 1e9
            continue
        tk = trk.last_ns[k]
        age = max(0.0, float(now_ns - tk) * 1e-6) if tk > 0 else 0.0
        if age > 100.0:
            sh.bv[k] = np.uint8(0); sh.ba[k] = 1e9
            continue
        sh.br[k, 0] = trk.phys_rot[k, 0]; sh.br[k, 1] = trk.phys_rot[k, 1]
        sh.br[k, 2] = trk.phys_rot[k, 2]; sh.br[k, 3] = trk.phys_rot[k, 3]
        sh.bv[k] = np.uint8(1); sh.ba[k] = age
    _sh_ingest_njit(sh, now_ns, sh.hp, sh.hr, True, h_age, sh.br, sh.bv, sh.ba, hw, False, False)


@_njit(nogil=True, cache=True)
def _swap_packet_quat_njit(raw: np.ndarray, out: np.ndarray) -> None:
    """The replay tracker packet rounds the normalization multiplier and product to Float."""
    w, x, y, z = np.float64(raw[0]), np.float64(raw[1]), np.float64(raw[2]), np.float64(raw[3])
    norm2 = x * x + y * y + z * z + w * w
    if norm2 <= 1e-12 or not math.isfinite(norm2):
        out[0], out[1], out[2], out[3] = 1.0, 0.0, 0.0, 0.0
        return
    inv = np.float32(1.0 / math.sqrt(norm2))
    for j in range(4):
        out[j] = raw[j] * inv


@_njit(nogil=True, cache=True)
def _step_swap_ingest_njit(
    sw: LiveSwapState, trk: TrackerSoA, sb: SlimebinArrays, frame: int, now_ns: int, is_6t: bool,
    async_swap: bool,
) -> None:
    last_sk = sw.i64[_SW_I_LAST]
    if last_sk != 0 and (now_ns - last_sk) < sw.i64[_SW_I_MINDT]:
        return
    htk = trk.last_ns[_SL_HEAD]
    hfl = trk.flags[_SL_HEAD]
    h_ok = ((hfl & np.uint8(_TF_SEND)) != 0) and ((hfl & np.uint8(_TF_POS)) != 0) and ((hfl & np.uint8(_TF_ROT)) != 0)
    if (not h_ok) or (htk != 0 and (now_ns - htk) > 100_000_000):
        return
    iv = sw.input_valid
    ip = sw.input_pol_ok
    _swap_packet_quat_njit(sb.nat_rot[frame, 0], sw.input_hmd_quat)
    quats = sw.sq.reshape((9, 4))
    accel = sw.sa.reshape((9, 3))
    mount_override = sb.use_rmo[0] != 0 and sb.rc[frame] == sb.rmo_rc[0]
    for k in range(9):
        iv[k] = 0
        ip[k] = 0
        if is_6t and (k == 1 or k == 7 or k == 8):
            continue
        sfl = trk.flags[k]
        if ((sfl & np.uint8(_TF_SEND)) != 0) and ((sfl & np.uint8(_TF_EXT6)) == 0) and ((sfl & np.uint8(_TF_IMU)) != 0) and ((sfl & np.uint8(_TF_ROT)) != 0) and ((sfl & np.uint8(_TF_ACC)) != 0):
            iv[k] = np.uint8(1)
            if (sfl & np.uint8(_TF_POL_OK)) != 0:
                ip[k] = np.uint8(1)
                if mount_override:
                    for j in range(4):
                        quats[k, j] = np.float32(trk.raw_rot[k, j])
                else:
                    _swap_packet_quat_njit(sb.imu_adj_q[frame, k], quats[k])
                for j in range(3):
                    accel[k, j] = np.float32(trk.acc[k, j])
    hl = (sb.has_hand_l[0] != 0) and ((trk.flags[_SL_LH] & np.uint8(_TF_SEND)) != 0) and ((trk.flags[_SL_LH] & np.uint8(_TF_POS)) != 0) and (trk.last_ns[_SL_LH] <= 0 or now_ns - trk.last_ns[_SL_LH] <= 50_000_000)
    hr = (sb.has_hand_r[0] != 0) and ((trk.flags[_SL_RH] & np.uint8(_TF_SEND)) != 0) and ((trk.flags[_SL_RH] & np.uint8(_TF_POS)) != 0) and (trk.last_ns[_SL_RH] <= 0 or now_ns - trk.last_ns[_SL_RH] <= 50_000_000)
    _sw_ingest_njit(
        sw, now_ns, True, htk, trk.pos[_SL_HEAD], sw.input_hmd_quat,
        iv, ip, trk.last_ns, _SWAP_HARD_AGE_MS, quats, accel,
        hl, trk.pos[_SL_LH], hr, trk.pos[_SL_RH],
        not async_swap,
    )


@_njit(nogil=True, cache=True)
def _apply_heading_mount_njit(
    skel: SkeletonState, trk: TrackerSoA, ahr: AhrState, om: OmState,
) -> tuple:
    pm = skel.pos_slot_map
    hw = skel.u8[_SK_U_SEP_W] != 0
    ext_k = skel.toggles[2] != 0
    l_ctrl = skel.u8[_SK_U_LCTRL] != 0
    r_ctrl = skel.u8[_SK_U_RCTRL] != 0
    lua_s = pm[15]; rua_s = pm[16]
    lua_nr = ((trk.flags[lua_s] & np.uint8(_TF_NEED_RST)) != 0) if lua_s >= 0 else False
    rua_nr = ((trk.flags[rua_s] & np.uint8(_TF_NEED_RST)) != 0) if rua_s >= 0 else False
    rc_ah = int(_ahr_apply_downstream_njit(
        ahr, skel.bone_local_rot, False, hw,
        pm[3] >= 0, pm[4] >= 0, pm[5] >= 0, pm[6] >= 0,
        pm[7] >= 0, pm[8] >= 0, pm[9] >= 0, pm[10] >= 0,
        pm[11] >= 0, pm[12] >= 0, ext_k,
        lua_s >= 0, lua_nr, l_ctrl, pm[13] >= 0, pm[17] >= 0,
        rua_s >= 0, rua_nr, r_ctrl, pm[14] >= 0, pm[18] >= 0,
    ))
    if rc_ah == 2:
        _sync_uch_arms_njit(skel)
    ah_ok = rc_ah > 0
    pres_m = 0
    opt_m = 0
    for tp in range(3, 21):
        sl = pm[tp]
        if sl >= 0:
            bit = 1 << tp
            pres_m |= bit
            if tp <= 10 and ((trk.flags[sl] & np.uint8(_TF_EXT6)) != 0):
                opt_m |= bit
    om_ok = _om_apply_downstream_njit(
        om, skel.bone_local_rot, skel.bone_rot_offset, False, ext_k, pres_m, opt_m, l_ctrl, r_ctrl,
    )
    return ah_ok, om_ok, pres_m, ext_k, l_ctrl, r_ctrl


@_njit(nogil=True, cache=True)
def _step_k9_pose_njit(
    skel: SkeletonState, trk: TrackerSoA, k9: K9State, om: OmState, now_ns: int, stab: bool,
    pres_m: int, ext_k: bool, l_ctrl: bool, r_ctrl: bool, ah_live: bool, applied_rad: np.ndarray,
    u_hat: np.ndarray, edge8_green: bool,
) -> bool:
    pm = skel.pos_slot_map
    if not stab:
        om_m = int(_om_copy_sc7_njit(om, k9.om_wy[0], k9.om_wy[1]))
        htk = trk.last_ns[_SL_HEAD]
        h_ok = ((trk.flags[_SL_HEAD] & np.uint8(_TF_SEND)) != 0) and ((trk.flags[_SL_HEAD] & np.uint8(_TF_POS)) != 0) and ((trk.flags[_SL_HEAD] & np.uint8(_TF_ROT)) != 0)
        h_fr = h_ok and (htk <= 0 or float(now_ns - htk) * 1e-6 <= 50.0)
        for s in range(9):
            sl = -1
            if s == 0:
                sl = pm[6] if pm[6] >= 0 else pm[5]
            elif s == 1:
                sl = pm[5] if (pm[6] >= 0 and pm[5] >= 0) else -1
            elif s == 2:
                sl = pm[4] if pm[4] >= 0 else pm[3]
            elif s == 3:
                sl = pm[7]
            elif s == 4:
                sl = pm[8]
            elif s == 5:
                sl = pm[9]
            elif s == 6:
                sl = pm[10]
            elif s == 7:
                sl = pm[15]
            else:
                sl = pm[16]
            if sl < 0:
                k9.in_flags[_K9_SF_PRES, s] = False
                k9.in_flags[_K9_SF_SEND, s] = False
                k9.in_flags[_K9_SF_OPT, s] = False
                k9.in_flags[_K9_SF_EXT6, s] = False
                k9.in_flags[_K9_SF_NR, s] = False
                k9.in_flags[_K9_SF_AT, s] = False
                k9.in_flags[_K9_SF_HDISP, s] = False
            else:
                sfl = trk.flags[sl]
                ext6 = (sfl & np.uint8(_TF_EXT6)) != 0
                k9.in_flags[_K9_SF_PRES, s] = True
                k9.in_flags[_K9_SF_SEND, s] = (sfl & np.uint8(_TF_SEND)) != 0
                k9.in_flags[_K9_SF_OPT, s] = ext6
                k9.in_flags[_K9_SF_EXT6, s] = ext6
                k9.in_flags[_K9_SF_NR, s] = (sfl & np.uint8(_TF_NEED_RST)) != 0
                k9.in_flags[_K9_SF_AT, s] = (sfl & np.uint8(_TF_POL_OK)) != 0
                k9.in_flags[_K9_SF_HDISP, s] = True
                k9.in_last_ns[s] = trk.last_ns[sl]
                k9.in_f9[0, s] = 20.0
                k9.in_f9[1, s] = 50.0
                k9.in_q[0, s, 0] = trk.phys_rot[sl, 0]; k9.in_q[0, s, 1] = trk.phys_rot[sl, 1]
                k9.in_q[0, s, 2] = trk.phys_rot[sl, 2]; k9.in_q[0, s, 3] = trk.phys_rot[sl, 3]
                k9.in_q[1, s, 0] = trk.rot[sl, 0]; k9.in_q[1, s, 1] = trk.rot[sl, 1]
                k9.in_q[1, s, 2] = trk.rot[sl, 2]; k9.in_q[1, s, 3] = trk.rot[sl, 3]
                k9.in_acc[s * 3] = trk.acc[sl, 0]; k9.in_acc[s * 3 + 1] = trk.acc[sl, 1]; k9.in_acc[s * 3 + 2] = trk.acc[sl, 2]
        eff_live = ah_live
        om_en = om.u8[_OM_U_EN] != 0
        for s in range(9):
            v = applied_rad[s] if ah_live else 0.0
            if s < 7 and om_en and om.si[s, _OM_SI_OPT] == 0:
                yc = om.sf[s, _OM_SF_YAW_COMP]
                if abs(yc) > 1e-5:
                    v += yc
                    eff_live = True
            k9.in_f9[2, s] = v
        _k9_step_njit(
            k9, now_ns, False, h_ok, h_fr, trk.pos[_SL_HEAD], trk.rot[_SL_HEAD],
            False, _ID_Q4_F64, k9.in_flags, k9.in_last_ns, k9.in_f9[0], k9.in_f9[1],
            k9.in_q[0], k9.in_q[1], k9.in_acc, eff_live, k9.in_f9[2],
            True, u_hat, edge8_green,
            skel.offsets, skel.bone_local_rot, skel.bone_rot_offset,
            pres_m, ext_k, l_ctrl, r_ctrl, om_m, k9.om_wy[0], k9.om_wy[1],
        )
    elif k9.i64[_K9_I_DMPC] > 0 or k9.u8[_K9_U_ACT] != 0:
        _k9_clear_damped_njit(k9)
    return k9.i64[_K9_I_DMPC] > 0


@_njit(nogil=True, cache=True)
def _recompute_pose_njit(
    skel: SkeletonState, trk: TrackerSoA, ahr: AhrState, k9: K9State, om: OmState,
    use_ah: bool, ah_ok: bool, om_ok: bool, damped: bool,
) -> None:
    if ah_ok or om_ok or damped:
        k9_dm = 0
        if damped:
            for s in range(7):
                if _k9_is_damped_njit(k9, s):
                    k9_dm |= 1 << s
        om_m2 = int(_om_copy_sc7_njit(om, skel.om_w7, skel.om_y7)) if om_ok else 0
        hw = skel.u8[_SK_U_SEP_W] != 0
        om_en = om.u8[_OM_U_EN] != 0
        om_yc_nz = False
        for i in range(7):
            s = 0 if (i == 1 and not hw) else i
            rad = ahr.applied_rad[s] if use_ah else 0.0
            if om_en and om.si[s, _OM_SI_OPT] == 0:
                yc = om.sf[s, _OM_SF_YAW_COMP]
                if abs(yc) > 1e-5:
                    rad += yc
                    om_yc_nz = True
            if rad != 0.0:
                ahr.down_w7[i] = math.cos(0.5 * rad)
                ahr.down_y7[i] = math.sin(0.5 * rad)
            else:
                ahr.down_w7[i] = 1.0
                ahr.down_y7[i] = 0.0
        _skel_recompute_post_ah_raw_njit(
            skel, trk, use_ah or om_yc_nz, ahr.down_w7, ahr.down_y7, k9_dm, k9.eff_q, om_m2, skel.om_w7, skel.om_y7,
        )


@_njit(nogil=True, cache=True)
def _step_spine_pose_njit(
    skel: SkeletonState, trk: TrackerSoA, sp: SpineState, k9: K9State, om: OmState, now_ns: int, enforce_c: bool,
    is_lost: bool, off_head: bool, standing: float, ah_live: bool, applied_rad: np.ndarray,
) -> None:
    if sp.u8[_SP_U_EN] != 0 and sp.u8[_SP_U_PAUSED] == 0 and not is_lost:
        pm = skel.pos_slot_map
        hw = skel.u8[_SK_U_SEP_W] != 0
        w_slot = 1 if hw else 0
        qb7 = sp.input_quats
        eff_rad = np.empty(7, dtype=np.float64)
        om_en = om.u8[_OM_U_EN] != 0
        k9_dm = 0
        for idx in range(7):
            sl = 0 if (idx == 1 and not hw) else idx
            if k9.u8[_K9_U_EN] != 0 and _k9_is_damped_njit(k9, sl):
                k9_dm |= 1 << sl
            qb7[idx, 0] = trk.rot[sl, 0]; qb7[idx, 1] = trk.rot[sl, 1]
            qb7[idx, 2] = trk.rot[sl, 2]; qb7[idx, 3] = trk.rot[sl, 3]
            v = applied_rad[sl] if ah_live else 0.0
            if om_en and om.si[sl, _OM_SI_OPT] == 0:
                yc = om.sf[sl, _OM_SF_YAW_COMP]
                if abs(yc) > 1e-5:
                    v += yc
            eff_rad[idx] = v
        arm_m = (
            (1 if pm[19] >= 0 else 0)
            | (2 if pm[15] >= 0 else 0)
            | (4 if pm[13] >= 0 else 0)
            | (8 if pm[17] >= 0 else 0)
            | (16 if pm[20] >= 0 else 0)
            | (32 if pm[16] >= 0 else 0)
            | (64 if pm[14] >= 0 else 0)
            | (128 if pm[18] >= 0 else 0)
            | (256 if skel.u8[_SK_U_LCTRL] != 0 else 0)
            | (512 if skel.u8[_SK_U_RCTRL] != 0 else 0)
        )
        has_hip_t = pm[6] >= 0
        has_waist_t = pm[5] >= 0
        ded_nk = pm[2] >= 0
        ded_uc = (pm[3] >= 0) and (pm[4] >= 0)
        ah_off_h = off_head
        pre_sp_s = skel.u8[_SK_U_PRE_SP] != 0
        pre_arm_m = int(skel.i64[_SK_I_PRE_ARM])
        n_head_b = int(skel.i64[_SK_I_NHEAD])
        mod = _spine_update_njit(
            sp, now_ns, False, False, True,
            has_hip_t, has_waist_t, ded_nk, ded_uc,
            trk.pos[_SL_HEAD], trk.rot[_SL_HEAD], qb7, k9_dm, k9.eff_q, eff_rad,
            ah_off_h, standing,
            skel.bone_len, skel.bone_local_rot, skel.bone_rot_offset, skel.bone_global_rot,
            skel.bone_head, skel.bone_tail, skel.bone_local_pos,
            skel.bone_order, n_head_b, skel.bone_parent, skel.bone_attach,
            skel.pre_spine_rot, skel.pre_arm_rot, enforce_c,
            pre_sp_s, pre_arm_m, arm_m,
        )
        if mod and enforce_c:
            skel.u8[_SK_U_PRE_SP] = np.uint8(0)
            skel.i64[_SK_I_PRE_ARM] = 0
            _skel_apply_constraints_njit(skel, False)
    else:
        sp.u8[_SP_U_ACT] = np.uint8(0)


@_njit(nogil=True, cache=True)
def _summarize_motion_njit(
    om: OmState, k9: K9State, sd: SeatedDriftState, out: LivePoseOutArrays, sh_now: bool,
) -> tuple:
    max_mnt = out.out_f64[_OF_MAX_MNT]
    om_max_now = 0.0
    for k in range(7):
        v = abs(om.offsets_deg[k])
        if math.isfinite(v):
            if v > max_mnt:
                max_mnt = v
            if v > om_max_now:
                om_max_now = v
    out.out_f64[_OF_MAX_MNT] = max_mnt
    if k9.u8[_K9_U_ACT] != 0:
        out.out_i64[_OI_HD_ACT] += 1
    mw = k9.f64[_K9_F_MINW]
    if math.isfinite(mw):
        if mw < out.out_f64[_OF_HD_MIN_W]:
            out.out_f64[_OF_HD_MIN_W] = mw
        if k9.i64[_K9_I_DMPC] > 0 and mw < 0.999:
            out.out_i64[_OI_HD_DMP] += 1
    sd_act = sd.u8[_SD_U_PUB_ACTIVE] != 0
    if sd_act:
        out.out_i64[_OI_SD_ACT] += 1
    sd_cnt = int(sd.u8[_SD_U_PUB_COUNT])
    if sd_cnt > out.out_i64[_OI_SD_MAX]:
        out.out_i64[_OI_SD_MAX] = sd_cnt
    if sh_now:
        out.out_u8[_OU_SHIFT] = np.uint8(1)
    return om_max_now, sd_act


@_njit(nogil=True, cache=True)
def _summarize_bones_njit(
    skel: SkeletonState, sp: SpineState, out: LivePoseOutArrays, is_6t: bool,
) -> None:
    chk = _CHK_BONES_6T if is_6t else _CHK_BONES_9T
    nan_add = 0
    max_str = out.out_f64[_OF_MAX_STR]
    for i in range(chk.size):
        bi = chk[i]
        hx = skel.bone_head[bi, 0]; hy = skel.bone_head[bi, 1]; hz = skel.bone_head[bi, 2]
        tx = skel.bone_tail[bi, 0]; ty = skel.bone_tail[bi, 1]; tz = skel.bone_tail[bi, 2]
        if math.isfinite(hx + hy + hz + tx + ty + tz):
            dx = tx - hx; dy = ty - hy; dz = tz - hz
            st_mm = abs(math.sqrt(dx * dx + dy * dy + dz * dz) - skel.bone_len[bi]) * 1000.0
            if st_mm > max_str:
                max_str = st_mm
        else:
            nan_add += 1
    for i in range(12):
        if not math.isfinite(np.float64(sp.deltas[i])):
            nan_add += 1
    out.out_i64[_OI_NAN] += nan_add
    out.out_f64[_OF_MAX_STR] = max_str


@_njit(nogil=True, cache=True)
def _summarize_edges_njit(
    otpe: OtpeState, out: LivePoseOutArrays, t_s: float, run_i64: np.ndarray, run_f64: np.ndarray,
) -> tuple:
    n_green = 0
    all_green = True
    any_ver = False
    for e in range(9):
        if _edge_active_s(otpe, e):
            gr = bool(otpe.edge_b[_OT_EB_GREEN, e])
            if gr:
                n_green += 1
            else:
                all_green = False
            if bool(otpe.edge_b[_OT_EB_VER, e]):
                any_ver = True
            sl = bool(otpe.edge_b[_OT_EB_SLIP, e])
            if sl and out.out_u8[_OU_SLIP_BASE + e] == 0:
                sc = int(run_i64[RUN_I_SLIP_COUNT])
                if sc < RUN_I_LOG_CAP:
                    run_i64[RUN_I_SLIP_EDGE_BASE + sc] = e
                    run_f64[RUN_F_SLIP_T_BASE + sc] = t_s
                    run_i64[RUN_I_SLIP_COUNT] = sc + 1
                out.out_i64[_OI_SLIPS] += 1
            out.out_u8[_OU_SLIP_BASE + e] = np.uint8(1 if sl else 0)
    if math.isnan(out.out_f64[_OF_T_GREEN]) and all_green and not any_ver:
        out.out_f64[_OF_T_GREEN] = t_s
    return n_green, all_green


@_njit(nogil=True, cache=True)
def _summarize_yaw_njit(
    ahr: AhrState, out: LivePoseOutArrays, is_6t: bool, ref_seeded: bool, cfg_f64: np.ndarray,
) -> None:
    max_yaw = out.out_f64[_OF_MAX_YAW]
    for k in range(9):
        if is_6t and (k == 1 or k == 7 or k == 8):
            continue
        yv = abs(ahr.applied_deg[k])
        if yv > max_yaw:
            max_yaw = yv
    out.out_f64[_OF_MAX_YAW] = max_yaw
    if ref_seeded and out.out_i64[_OI_REPLAYED] == 1:
        t0e = 0.0
        for k in range(9):
            e_k = abs(_wrap_deg_s(ahr.applied_deg[k] - cfg_f64[CFG_F_YAW_D_BASE + k]))
            if e_k > t0e:
                t0e = e_k
        out.out_f64[_OF_T0_ERR] = t0e


@_njit(nogil=True, cache=True)
def _write_pose_njit(
    skel: SkeletonState, otpe: OtpeState, ahr: AhrState, om: OmState, out: LivePoseOutArrays, oi: int, f: int,
    rc: int, t_s: float, n_green: int, leg_blend: float, run_i64: np.ndarray,
) -> None:
    out.t_s[oi] = t_s
    out.frame_idx[oi] = np.int32(f)
    out.rc[oi] = np.int32(rc)
    _extract_bones_row_njit(skel.bone_head, skel.bone_tail, skel.bone_global_rot, skel.bone_rot_offset, _DUMP_BONE_IDX, out.bones, oi)
    _extract_legs_row_njit(skel.comp_pos, skel.bone_tail, _LEG_FB_IDX, out.computed_leg_pos, oi)
    om_en = om.u8[_OM_U_EN] != 0
    for k in range(9):
        app_deg = ahr.applied_deg[k]
        if k < 7 and om_en and om.si[k, _OM_SI_OPT] == 0:
            yc = om.sf[k, _OM_SF_YAW_COMP]
            if abs(yc) > 1e-5:
                app_deg = _wrap_deg_s(app_deg + yc * RAD_TO_DEG)
        out.applied_yaw_deg[oi, k] = np.float32(app_deg)
        out.target_yaw_deg[oi, k] = np.float32(_ahr_comb_tgt_slot_njit(ahr, k))
        out.edge_min_eig[oi, k] = np.float32(otpe.edge_f[_OT_EF_SNAP_MEIG, k] if _edge_active_s(otpe, k) else 0.0)
        out.svf_node_info[oi, k] = np.float32(ahr.svf_ni[k])
    for e in range(8):
        for c in range(6):
            out.u_hat_live[oi, e, c] = np.float32(otpe.u_hat[e, c])
    out.ah_state_code[oi] = np.int32(run_i64[RUN_I_AH_STATE_CODE])
    out.n_green[oi] = np.int32(n_green)
    out.leg_tweaks_blend[oi] = np.float32(leg_blend)


@_njit(nogil=True, cache=True)
def _write_motion_njit(
    om: OmState, k9: K9State, sd: SeatedDriftState, sp: SpineState, out: LivePoseOutArrays, oi: int,
) -> None:
    for k in range(9):
        out.seated_applied_deg[oi, k] = np.float32(sd.sf[k, _SD_SF_APP])
        out.seated_est_dpm[oi, k] = np.float32(sd.sf[k, _SD_SF_EST])
        out.hd_weight[oi, k] = np.float32(k9.weights[k])
    for k in range(7):
        out.online_mount_deg[oi, k] = np.float32(om.offsets_deg[k])
    out.floor_gain[oi] = np.float32(sp.buf[_SP_F_GAIN])


@_njit(nogil=True, cache=True)
def _live_flags_njit(
    otpe: OtpeState, sp_active: bool, all_green: bool, stab: bool, lt_standing: bool, hmd_lost: bool,
    sd_act: bool, om_active: bool, k9_active: bool, sh_now: bool, swap_active: bool,
    run_i64: np.ndarray,
) -> np.uint32:
    lf = np.uint32(0)
    if sp_active:
        lf |= np.uint32(_LF_SPINE)
    if all_green:
        lf |= np.uint32(_LF_ALL_GREEN)
    if otpe.i64[_OT_I_LOCKG] != 0:
        lf |= np.uint32(_LF_LOCK_GREEN)
    for e in range(9):
        if bool(otpe.edge_b[_OT_EB_GREEN, e]):
            lf |= np.uint32(1) << np.uint32(_LF_EGREEN_BASE + e)
        if bool(otpe.edge_b[_OT_EB_SLIP, e]):
            lf |= np.uint32(1) << np.uint32(_LF_ESLIP_BASE + e)
    if run_i64[RUN_I_AH_SVF_BAND_OK] != 0:
        lf |= np.uint32(_LF_SVF_OK)
    if stab:
        lf |= np.uint32(_LF_REC_STAB)
    if lt_standing:
        lf |= np.uint32(_LF_LT_STAND)
    if hmd_lost:
        lf |= np.uint32(_LF_HMD_LOST)
    if sd_act:
        lf |= np.uint32(_LF_SEATED)
    if om_active:
        lf |= np.uint32(_LF_OM)
    if k9_active:
        lf |= np.uint32(_LF_PG)
    if sh_now:
        lf |= np.uint32(_LF_SHIFT)
    if swap_active:
        lf |= np.uint32(_LF_SWAP)
    return lf


@_njit(nogil=True, cache=True)
def _write_trace_njit(
    trk: TrackerSoA, ahr: AhrState, otpe: OtpeState, k9: K9State, f: int, rc: int, t_s: float,
    bg_seq: int, cfg_f64: np.ndarray, run_i64: np.ndarray, run_f64: np.ndarray, trace_f64: np.ndarray,
    trace_i64: np.ndarray,
) -> None:
    tr_t0 = cfg_f64[CFG_F_TR_T0]; tr_t1 = cfg_f64[CFG_F_TR_T1]; tr_step = cfg_f64[CFG_F_TR_STEP]
    em = run_i64[RUN_I_TR_EMITTED] != 0
    if tr_t0 <= t_s <= tr_t1 and ((not em) or (t_s - run_f64[RUN_F_TR_LAST_T]) >= tr_step - 1e-6):
        ti = int(run_i64[RUN_I_TR_COUNT])
        if ti < trace_f64.shape[0]:
            hq = trk.rot[_SL_HEAD]
            trace_f64[ti, 0] = t_s
            trace_f64[ti, 1] = _hmd_yaw_rad_s(hq[0], hq[1], hq[2], hq[3]) * RAD_TO_DEG
            trace_f64[ti, 2] = trk.pos[_SL_HEAD, 1]
            r_adj = run_f64[RUN_F_RADJ_BASE : RUN_F_RADJ_BASE + 81]
            for k in range(9):
                trace_f64[ti, 3 + k] = _vert_yaw_m3_s(r_adj, k * 9) * RAD_TO_DEG
                trace_f64[ti, 12 + k] = ahr.applied_deg[k]
                trace_f64[ti, 21 + k] = ahr.online_deg[k]
                trace_f64[ti, 30 + k] = ahr.bg_delta[k]
            trace_i64[ti, 0] = f
            trace_i64[ti, 1] = rc
            trace_i64[ti, 2] = 1 if ahr.u8[_AHR_U_COUP_PP] != 0 else 0
            trace_i64[ti, 3] = 1 if ahr.u8[_AHR_U_COUP_SG] != 0 else 0
            trace_i64[ti, 4] = bg_seq
            trace_i64[ti, 5] = int(k9.i64[_K9_I_DMPC])
            for k in range(9):
                grn = 0
                for e in range(9):
                    if _edge_active_s(otpe, e) and ((k == 0 and _EDGE_PAR9[e] == 0) or (k > 0 and _EDGE_CHI9[e] == k)) and bool(otpe.edge_b[_OT_EB_GREEN, e]):
                        grn = 1
                        break
                trace_i64[ti, 6 + k] = grn
                trace_i64[ti, 15 + k] = 1 if _k9_is_disturbed_njit(k9, k) else 0
            run_i64[RUN_I_TR_COUNT] = ti + 1
        run_f64[RUN_F_TR_LAST_T] = t_s
        run_i64[RUN_I_TR_EMITTED] = 1


@_njit(nogil=True, cache=True)
def build_speculative_5hz_njit(
    sb: SlimebinArrays, f_from: int, f_to: int, stride: int, expected_rc: int,
    is_6t: bool, skel_has_lh: bool, skel_has_rh: bool,
    ring_q5: np.ndarray, ring_v5: np.ndarray, ring_w: int, ring_n: int, last_5hz_ns: int,
    out_ws_q: np.ndarray, out_ws_v: np.ndarray,
) -> tuple[int, np.uint64, int]:
    """Thread-3 speculative 5 Hz window builder + FNV-1a 64-bit hash (nogil=True)."""
    hw = not is_6t
    rmo_en = sb.use_rmo[0] != 0
    rmo_rc = sb.rmo_rc[0]
    w = ring_w
    n = ring_n
    l5 = last_5hz_ns
    for f in range(f_from, f_to + 1, stride):
        rc = int(sb.rc[f])
        if rc != expected_rc:
            return 0, np.uint64(0), 1
        now_ns = int(sb.nano_time[f])
        if l5 != 0 and (now_ns - l5) < 195_000_000:
            continue
        flags = sb.flags[f]
        hc = (flags & np.uint32(_HR_HMD_CONN)) != np.uint32(0)
        if not hc:
            continue
        ha = np.float64(sb.nat_age[f, 0])
        if ha > 50.0:
            continue
        phx = np.float64(sb.nat_pos[f, 0, 0]); phy = np.float64(sb.nat_pos[f, 0, 1]); phz = np.float64(sb.nat_pos[f, 0, 2])
        if not math.isfinite(phx + phy + phz):
            continue
        qhw, qhx, qhy, qhz = _norm_q_f32_s(sb.nat_rot[f, 0, 0], sb.nat_rot[f, 0, 1], sb.nat_rot[f, 0, 2], sb.nat_rot[f, 0, 3])
        all_ok = True
        for s in range(7):
            if s == 1 and not hw:
                continue
            ic = (flags & (np.uint32(1) << np.uint32(_HR_IMU_BASE + s))) != np.uint32(0)
            if (not ic) or np.float64(sb.imu_age[f, s]) > 50.0:
                all_ok = False
                break
        if not all_ok:
            continue
        l5 = now_ns
        slot = w % _AHR_R5_CAP
        rmo_now = rmo_en and (rc == rmo_rc)
        for s in range(9):
            if s == 1 and not hw:
                for c in range(4):
                    ring_q5[slot, 4 + c] = ring_q5[slot, c]
                continue
            if (s == 7 or s == 8) and (is_6t or ((flags & (np.uint32(1) << np.uint32(_HR_IMU_BASE + s))) == np.uint32(0))):
                ring_q5[slot, s * 4] = np.float32(0.0); ring_q5[slot, s * 4 + 1] = np.float32(0.0)
                ring_q5[slot, s * 4 + 2] = np.float32(0.0); ring_q5[slot, s * 4 + 3] = np.float32(1.0)
                continue
            if rmo_now:
                rw, rx, ry, rz = _norm_q_f32_s(sb.imu_raw_q[f, s, 0], sb.imu_raw_q[f, s, 1], sb.imu_raw_q[f, s, 2], sb.imu_raw_q[f, s, 3])
                qw, qx, qy, qz = _mul_q3_s(
                    sb.rmo_l_wxyz[s, 0], sb.rmo_l_wxyz[s, 1], sb.rmo_l_wxyz[s, 2], sb.rmo_l_wxyz[s, 3],
                    rw, rx, ry, rz,
                    sb.rmo_r_wxyz[s, 0], sb.rmo_r_wxyz[s, 1], sb.rmo_r_wxyz[s, 2], sb.rmo_r_wxyz[s, 3],
                )
            else:
                qw, qx, qy, qz = _norm_q_f32_s(sb.imu_adj_q[f, s, 0], sb.imu_adj_q[f, s, 1], sb.imu_adj_q[f, s, 2], sb.imu_adj_q[f, s, 3])
            ring_q5[slot, s * 4] = np.float32(qx); ring_q5[slot, s * 4 + 1] = np.float32(qy)
            ring_q5[slot, s * 4 + 2] = np.float32(qz); ring_q5[slot, s * 4 + 3] = np.float32(qw)
        ring_v5[slot, 0] = np.float32(phx); ring_v5[slot, 1] = np.float32(phy); ring_v5[slot, 2] = np.float32(phz)
        ring_v5[slot, 3] = np.float32(qhx); ring_v5[slot, 4] = np.float32(qhy); ring_v5[slot, 5] = np.float32(qhz); ring_v5[slot, 6] = np.float32(qhw)
        # Left hand
        if skel_has_lh and ((flags & np.uint32(_HR_LH_CONN)) != np.uint32(0)) and np.float64(sb.nat_age[f, 1]) <= 50.0:
            px = np.float64(sb.nat_pos[f, 1, 0]); py = np.float64(sb.nat_pos[f, 1, 1]); pz = np.float64(sb.nat_pos[f, 1, 2])
            if math.isfinite(px + py + pz):
                ring_v5[slot, 7] = np.float32(px); ring_v5[slot, 8] = np.float32(py); ring_v5[slot, 9] = np.float32(pz)
            else:
                ring_v5[slot, 7] = np.float32(phx); ring_v5[slot, 8] = np.float32(phy); ring_v5[slot, 9] = np.float32(phz)
            lw, lx, ly, lz = _norm_q_f32_s(sb.nat_rot[f, 1, 0], sb.nat_rot[f, 1, 1], sb.nat_rot[f, 1, 2], sb.nat_rot[f, 1, 3])
            ring_v5[slot, 10] = np.float32(lx); ring_v5[slot, 11] = np.float32(ly); ring_v5[slot, 12] = np.float32(lz); ring_v5[slot, 13] = np.float32(lw)
        else:
            ring_v5[slot, 7] = np.float32(phx); ring_v5[slot, 8] = np.float32(phy); ring_v5[slot, 9] = np.float32(phz)
            ring_v5[slot, 10] = np.float32(0.0); ring_v5[slot, 11] = np.float32(0.0); ring_v5[slot, 12] = np.float32(0.0); ring_v5[slot, 13] = np.float32(1.0)
        # Right hand
        if skel_has_rh and ((flags & np.uint32(_HR_RH_CONN)) != np.uint32(0)) and np.float64(sb.nat_age[f, 2]) <= 50.0:
            px = np.float64(sb.nat_pos[f, 2, 0]); py = np.float64(sb.nat_pos[f, 2, 1]); pz = np.float64(sb.nat_pos[f, 2, 2])
            if math.isfinite(px + py + pz):
                ring_v5[slot, 14] = np.float32(px); ring_v5[slot, 15] = np.float32(py); ring_v5[slot, 16] = np.float32(pz)
            else:
                ring_v5[slot, 14] = np.float32(phx); ring_v5[slot, 15] = np.float32(phy); ring_v5[slot, 16] = np.float32(phz)
            rw, rx, ry, rz = _norm_q_f32_s(sb.nat_rot[f, 2, 0], sb.nat_rot[f, 2, 1], sb.nat_rot[f, 2, 2], sb.nat_rot[f, 2, 3])
            ring_v5[slot, 17] = np.float32(rx); ring_v5[slot, 18] = np.float32(ry); ring_v5[slot, 19] = np.float32(rz); ring_v5[slot, 20] = np.float32(rw)
        else:
            ring_v5[slot, 14] = np.float32(phx); ring_v5[slot, 15] = np.float32(phy); ring_v5[slot, 16] = np.float32(phz)
            ring_v5[slot, 17] = np.float32(0.0); ring_v5[slot, 18] = np.float32(0.0); ring_v5[slot, 19] = np.float32(0.0); ring_v5[slot, 20] = np.float32(1.0)
        w += 1
        if n < _AHR_R5_CAP:
            n += 1
    if n < _AHR_MIN_5HZ:
        return 0, np.uint64(0), 0
    s0 = (w - n) % _AHR_R5_CAP
    for i in range(n):
        r = s0 + i
        if r >= _AHR_R5_CAP:
            r -= _AHR_R5_CAP
        qo = i * 36
        vo = i * 21
        for c in range(36):
            out_ws_q[qo + c] = ring_q5[r, c]
        for c in range(21):
            out_ws_v[vo + c] = ring_v5[r, c]
    crc = _fnv1a64_ws_njit(out_ws_q, out_ws_v, n)
    return n, crc, 0


@_njit(nogil=True, cache=True)
def step_chunk_njit(
    trk: TrackerSoA, skel: SkeletonState, sa: StayAlignedState, lt: LegTweaksState, otpe: OtpeState,
    sd: SeatedDriftState, ahr: AhrState, k9: K9State, om: OmState, sp: SpineState,
    hrg: HmdRecenterState, sh: ShiftDetectorState, sw: LiveSwapState, bg: BgRefState,
    sb: SlimebinArrays, out: LivePoseOutArrays, f_start: int, f_end: int, stride: int,
    cfg_i64: np.ndarray, cfg_f64: np.ndarray, run_i64: np.ndarray, run_f64: np.ndarray,
    trace_f64: np.ndarray, trace_i64: np.ndarray,
    decision_identity=None, decision_yaw=None,
) -> tuple[int, int]:
    """Compiled full-stack SHARK frame loop (Etalon, RefSeeded/Equalize, --trace-window)."""
    is_6t = cfg_i64[CFG_I_IS_6T] != 0
    enforce_c = cfg_i64[CFG_I_ENFORCE_C] != 0
    lt_en = cfg_i64[CFG_I_LT_EN] != 0
    bg_en = cfg_i64[CFG_I_BG_EN] != 0
    dump_lv2 = cfg_i64[CFG_I_DUMP_LV2] != 0
    trace_en = cfg_i64[CFG_I_TRACE_EN] != 0
    ref_seeded = cfg_i64[CFG_I_REF_SEEDED] != 0
    async_swap = cfg_i64[CFG_I_ASYNC_SWAP] != 0
    run_sa = cfg_i64[CFG_I_RUN_SA] != 0
    skel_has_lh = cfg_i64[CFG_I_SKEL_HAS_LH] != 0
    skel_has_rh = cfg_i64[CFG_I_SKEL_HAS_RH] != 0
    bg_stride_s = cfg_f64[CFG_F_BG_STRIDE_S]
    t0_ns = sb.meta_i64[_SB_T0_NS]
    cos_psi = run_f64[RUN_F_COS_PSI_BASE : RUN_F_COS_PSI_BASE + 9]
    sin_psi = run_f64[RUN_F_SIN_PSI_BASE : RUN_F_SIN_PSI_BASE + 9]
    a_world = run_f64[RUN_F_AWORLD_BASE : RUN_F_AWORLD_BASE + 27]
    r_adj = run_f64[RUN_F_RADJ_BASE : RUN_F_RADJ_BASE + 81]
    age9 = run_f64[RUN_F_AGE9_BASE : RUN_F_AGE9_BASE + 9]

    f = f_start
    while f < f_end:
        phase = int(run_i64[RUN_I_RESUME_PHASE])
        if phase == PHASE_START:
            now_ns = int(sb.nano_time[f])
            flags = sb.flags[f]
            rc = int(sb.rc[f])
            t_s = float(now_ns - t0_ns) * 1e-9
            replayed = int(out.out_i64[_OI_REPLAYED])
            if replayed == 0:
                run_i64[RUN_I_PREV_RC] = rc
                _lookup_seg_psi_njit(sb, rc, cos_psi, sin_psi)
                run_f64[RUN_F_NEXT_INFER_S] = t_s + 3.5
                run_f64[RUN_F_NEXT_BG_S] = t_s + bg_stride_s
                run_f64[RUN_F_NEXT_SWAP_S] = t_s + 5.0
                dt_s = 0.0
            else:
                if rc != int(run_i64[RUN_I_PREV_RC]):
                    return EVT_RESET, f
                dt_s = t_s - out.out_f64[_OF_LAST_T]
                if dt_s < 0.0:
                    dt_s = 0.0
            out.out_i64[_OI_REPLAYED] = replayed + 1
            out.out_f64[_OF_LAST_T] = t_s
            out.out_i64[_OI_LAST_NS] = now_ns
            run_i64[RUN_I_CUR_F] = f
            run_i64[RUN_I_CUR_RC] = rc
            run_i64[RUN_I_CUR_NOW_NS] = now_ns
            run_i64[RUN_I_CUR_FLAGS] = int(flags)
            run_f64[RUN_F_CUR_T_S] = t_s
            run_f64[RUN_F_CUR_DT_S] = dt_s
            if lt_en and 0.0 < dt_s < 0.25:
                lt.f64[_LT_F_DT_OVR] = np.float64(np.float32(dt_s))
            hmd_age = _feed_frame_njit(trk, sb, f, now_ns, flags, rc, is_6t, cos_psi, sin_psi, a_world, r_adj, age9)
            run_f64[RUN_F_CUR_HMD_AGE] = hmd_age
            run_i64[RUN_I_FEED_CALLS] += 1
            if run_sa:
                _sa_step_njit(sa, trk, skel, 0, dt_s)
            was_stab = hrg.u8[_HRG_U_STAB] != 0
            rec_ev = _step_hrg_njit(hrg, trk, out, f, now_ns, t_s, is_6t, run_i64, run_f64)
            if rec_ev == 1:
                if bg_en and run_i64[RUN_I_BG_IN_FLIGHT] != 0:
                    run_i64[RUN_I_RESUME_PHASE] = PHASE_POST_RECENTER_SYNC
                    return EVT_RECENTER_SYNC, f
                _otpe_reset_yaw_njit(otpe, _HRG_RET_DEB)
                _ahr_on_recenter_njit(ahr)
                _sh_reset_recenter_njit(sh)
                if bg_en:
                    _bg_on_recenter_njit(bg)
                _k9_on_recenter_njit(k9)
                _om_pause_njit(om)
            elif rec_ev != 0 and not was_stab:
                _otpe_reset_yaw_njit(otpe, _HRG_RET_DEB)
                _k9_on_recenter_njit(k9)
                _om_pause_njit(om)
            elif (hrg.u8[_HRG_U_STAB] != 0) and not was_stab:
                _k9_on_recenter_njit(k9)
                _om_pause_njit(om)
            stab = hrg.u8[_HRG_U_STAB] != 0
            if bg_en:
                _bg_set_stab_njit(bg, stab)
                _bg_set_pause_njit(bg, skel.u8[_SK_U_PAUSE] != 0)
            run_i64[RUN_I_CUR_STAB] = 1 if stab else 0
        else:
            now_ns = int(run_i64[RUN_I_CUR_NOW_NS])
            rc = int(run_i64[RUN_I_CUR_RC])
            t_s = run_f64[RUN_F_CUR_T_S]
            dt_s = run_f64[RUN_F_CUR_DT_S]
            hmd_age = run_f64[RUN_F_CUR_HMD_AGE]

        if phase == PHASE_POST_RECENTER_SYNC:
            _otpe_reset_yaw_njit(otpe, _HRG_RET_DEB)
            _ahr_on_recenter_njit(ahr)
            _sh_reset_recenter_njit(sh)
            if bg_en:
                _bg_on_recenter_njit(bg)
            _k9_on_recenter_njit(k9)
            _om_pause_njit(om)
            stab = hrg.u8[_HRG_U_STAB] != 0
            if bg_en:
                _bg_set_stab_njit(bg, stab)
                _bg_set_pause_njit(bg, skel.u8[_SK_U_PAUSE] != 0)
            run_i64[RUN_I_CUR_STAB] = 1 if stab else 0
            phase = PHASE_START

        stab = run_i64[RUN_I_CUR_STAB] != 0

        if phase <= PHASE_START:
            if not stab:
                pns = int(run_i64[RUN_I_PREV_NS])
                sdt = 0.0 if pns == 0 else float(now_ns - pns) * 1e-9
                run_i64[RUN_I_PREV_NS] = now_ns
                ph = trk.pos[_SL_HEAD]
                qh = trk.rot[_SL_HEAD]
                _otpe_step_direct_njit(
                    otpe, sdt, a_world, r_adj, ph[0], ph[1], ph[2],
                    True, qh[0], qh[1], qh[2], qh[3], hmd_age, True, age9,
                )
                run_i64[RUN_I_OTPE_CALLS] += 1
                _step_ahr_ingest_njit(
                    ahr, otpe, trk, sd, skel.u8[_SK_U_PAUSE] != 0, now_ns, f, is_6t, skel_has_lh,
                    skel_has_rh, run_i64,
                )
                run_i64[RUN_I_AH_INGEST_CALLS] += 1
                _step_om_ingest_njit(
                    om, trk, otpe, k9, skel.u8[_SK_U_PAUSE] != 0, ahr.u8, ahr.online_deg, ahr.svf_obs,
                    ahr.svf_ni, now_ns, is_6t,
                )
                if bg_en:
                    _step_bg_ingest_njit(
                        trk, bg, skel.u8[_SK_U_PAUSE] != 0, otpe.u8[_OT_U_CLEAN] != 0, sb, now_ns, is_6t,
                    )
                    if t_s >= run_f64[RUN_F_NEXT_BG_S]:
                        nb = run_f64[RUN_F_NEXT_BG_S]
                        while nb <= t_s:
                            nb += bg_stride_s
                        run_f64[RUN_F_NEXT_BG_S] = nb
                        run_i64[RUN_I_RESUME_PHASE] = PHASE_POST_BGREF_TRIGGER
                        return EVT_BGREF_TRIGGER, f

        if phase <= PHASE_POST_BGREF_TRIGGER:
            if (not stab) and bg_en:
                if run_i64[RUN_I_BG_HAS_PENDING] != 0 and now_ns >= int(run_i64[RUN_I_BG_PUBLISH_AT_NS]):
                    run_i64[RUN_I_RESUME_PHASE] = PHASE_POST_BGREF_APPLY
                    return EVT_BGREF_APPLY, f

        if phase <= PHASE_POST_BGREF_APPLY:
            if (not stab) and bg_en and bg.pub_u8[_BG_PU_VALID] != 0:
                _otpe_apply_bgref_njit(
                    otpe, True, int(bg.pub_i64[_BG_PI_MEP]), int(bg.pub_i64[_BG_PI_SEQ]),
                    bg.pub_me, bg.pub_u_bg, bg.pub_g_bg, bg.pub_edge_b[1], bg.pub_edge_b[0], bg.pub_rhs_bg,
                    bg.pub_f64[_BG_PF_WEND], bg.pub_f64[_BG_PF_TSOL], bg.pub_edge_b[2], bg.pub_u_win_bg,
                )
                reanc_m = _otpe_consume_reanchor_njit(otpe)
                if reanc_m != 0:
                    _bg_req_reanchor_njit(bg, reanc_m)
                if dt_s > 0.0:
                    yaw_for_heading = bg.pub_psi
                    if decision_identity is not None and decision_yaw is not None:
                        yaw_for_heading = heading_consumer_yaw(bg, decision_identity, decision_yaw)
                    _ahr_step_bg_fusion_njit(
                        ahr, True, int(bg.pub_i64[_BG_PI_RC]), int(bg.pub_i64[_BG_PI_SEQ]),
                        int(bg.pub_i64[_BG_PI_ARM]), bg.pub_f64[_BG_PF_TPUB],
                        yaw_for_heading, bg.pub_obs, bg.pub_sig, bg.pub_me, bg.pub_lsp,
                        _bg_sim_t_njit(bg, now_ns), dt_s, int(ahr.i64[_AHR_I_RC]),
                    )
                    _om_apply_bgref_njit(
                        om, dt_s, True, True, int(bg.pub_i64[_BG_PI_MEP]), bg.pub_mount[1], bg.pub_mount[0],
                    )
            _step_shift_njit(sh, trk, skel.u8[_SK_U_PAUSE] != 0, stab or hrg.u8[_HRG_U_LOST] != 0, now_ns, is_6t)
            if not stab:
                _step_swap_ingest_njit(sw, trk, sb, f, now_ns, is_6t, async_swap)
                if t_s >= run_f64[RUN_F_NEXT_SWAP_S]:
                    nsw = run_f64[RUN_F_NEXT_SWAP_S]
                    while nsw <= t_s:
                        nsw += 5.0
                    run_f64[RUN_F_NEXT_SWAP_S] = nsw
                    run_i64[RUN_I_RESUME_PHASE] = PHASE_POST_SWAP_EVAL
                    return EVT_SWAP_EVAL, f

        if phase <= PHASE_POST_SWAP_EVAL:
            if t_s >= run_f64[RUN_F_NEXT_INFER_S]:
                ni = run_f64[RUN_F_NEXT_INFER_S]
                while ni <= t_s:
                    ni += 3.5
                run_f64[RUN_F_NEXT_INFER_S] = ni
                run_i64[RUN_I_RESUME_PHASE] = PHASE_POST_AH_INFER
                return EVT_AH_TINYORI, f

        pause_trk = skel.u8[_SK_U_PAUSE] != 0
        _skel_update_transforms_njit(skel, trk)
        ah_live = ahr.u8[_AHR_U_EN] != 0 and ahr.u8[_AHR_U_PCAL] == 0 and ahr.u8[_AHR_U_PTRK] == 0
        if not pause_trk:
            ah_ok, om_ok, pres_m, ext_k, l_ctrl, r_ctrl = _apply_heading_mount_njit(skel, trk, ahr, om)
            damped = False
            if k9.u8[_K9_U_EN] != 0:
                damped = _step_k9_pose_njit(
                    skel, trk, k9, om, now_ns, stab, pres_m, ext_k, l_ctrl, r_ctrl,
                    ah_live, ahr.applied_rad, otpe.u_hat, bool(otpe.edge_b[_OT_EB_GREEN, 8]),
                )
            use_ah = ah_ok and ah_live
            _recompute_pose_njit(skel, trk, ahr, k9, om, use_ah, ah_ok, om_ok, damped)

        _skel_update_bones_njit(skel)
        if enforce_c and not pause_trk:
            _skel_apply_constraints_njit(skel, False)
        run_i64[RUN_I_SKEL_CALLS] += 1
        if not pause_trk:
            _step_spine_pose_njit(
                skel, trk, sp, k9, om, now_ns, enforce_c, hrg.u8[_HRG_U_LOST] != 0,
                ahr.u8[_AHR_U_OFF_H] != 0, ahr.stand_st[0], ah_live, ahr.applied_rad,
            )
        run_i64[RUN_I_SPINE_CALLS] += 1
        _skel_update_computed_njit(skel, now_ns)
        if lt_en and not pause_trk:
            lt.u8[_LT_U_OFF_H] = ahr.u8[_AHR_U_OFF_H]
            _lt_step_njit(lt, skel, trk, 0.0)
        run_i64[RUN_I_COMP_LT_CALLS] += 1
        sh_now = sh.si[_SH_SI_DET] != 0
        om_max_now, sd_act = _summarize_motion_njit(om, k9, sd, out, sh_now)
        _summarize_bones_njit(skel, sp, out, is_6t)
        n_green, all_green = _summarize_edges_njit(otpe, out, t_s, run_i64, run_f64)
        _summarize_yaw_njit(ahr, out, is_6t, ref_seeded, cfg_f64)
        if dump_lv2 and out.out_u8[_OU_EN] != 0:
            oi = int(run_i64[RUN_I_OUT_IDX])
            _write_pose_njit(
                skel, otpe, ahr, om, out, oi, f, rc, t_s, n_green,
                lt.f64[_LT_F_BLEND] if lt_en else 0.0, run_i64,
            )
            _write_motion_njit(om, k9, sd, sp, out, oi)
            out.live_flags[oi] = _live_flags_njit(
                otpe, sp.u8[_SP_U_ACT] != 0, all_green, stab,
                lt_en and lt.u8[_LT_U_STAND] != 0, hrg.u8[_HRG_U_LOST] != 0, sd_act,
                om.u8[_OM_U_EN] != 0 and om_max_now > 0.05, k9.u8[_K9_U_ACT] != 0,
                sh_now, (not async_swap) and sw.u8[_SW_U_ACT] != 0, run_i64,
            )
            out.out_i64[_OI_WRITTEN] = oi + 1
            run_i64[RUN_I_OUT_IDX] = oi + 1
        if trace_en:
            bg_seq = int(bg.pub_i64[_BG_PI_SEQ]) if (bg_en and bg.pub_u8[_BG_PU_VALID] != 0) else 0
            _write_trace_njit(trk, ahr, otpe, k9, f, rc, t_s, bg_seq, cfg_f64, run_i64, run_f64, trace_f64, trace_i64)
        run_i64[RUN_I_RESUME_PHASE] = PHASE_START
        f += stride

    return EVT_DONE, f_end


__all__ = [
    "CFG_F_BG_STRIDE_S", "CFG_F_LEN", "CFG_F_TR_STEP", "CFG_F_TR_T0", "CFG_F_TR_T1", "CFG_F_YAW_D_BASE",
    "CFG_I_ASYNC_SWAP", "CFG_I_BG_EN", "CFG_I_DUMP_LV2", "CFG_I_ENFORCE_C", "CFG_I_IS_6T", "CFG_I_LEN",
    "CFG_I_LT_EN", "CFG_I_REF_SEEDED", "CFG_I_RUN_AP", "CFG_I_RUN_SA", "CFG_I_SKEL_HAS_LH", "CFG_I_SKEL_HAS_RH", "CFG_I_TRACE_EN",
    "ConfigView", "EVT_AH_TINYORI", "EVT_BGREF_APPLY", "EVT_BGREF_TRIGGER", "EVT_CALIB_TICK", "EVT_DONE",
    "EVT_RECENTER_SYNC", "EVT_RESET", "EVT_SWAP_EVAL",
    "FirstTimeSetupView", "HighDisturbanceTrackerFilterView", "IkDefaults", "IkHeadingConfig", "IkHeadingConfigManager",
    "IkHeadingManager", "IkStatusSnapshot", "IkThreadSchedulerHook", "LiveSwapView", "OnlineMountingView",
    "PHASE_POST_AH_INFER", "PHASE_POST_BGREF_APPLY", "PHASE_POST_BGREF_TRIGGER", "PHASE_POST_RECENTER_SYNC",
    "PHASE_POST_SWAP_EVAL", "PHASE_START", "PipelineBundle", "ProportionsView",
    "RUN_F_AGE9_BASE", "RUN_F_AWORLD_BASE", "RUN_F_COS_PSI_BASE", "RUN_F_CUR_DT_S", "RUN_F_CUR_HMD_AGE",
    "RUN_F_CUR_T_S", "RUN_F_LEN", "RUN_F_NEXT_BG_S", "RUN_F_NEXT_INFER_S", "RUN_F_NEXT_SWAP_S",
    "RUN_F_RADJ_BASE", "RUN_F_REC_DATA_BASE", "RUN_F_SIN_PSI_BASE", "RUN_F_SLIP_T_BASE", "RUN_F_TR_LAST_T",
    "RUN_I_AH_INGEST_CALLS", "RUN_I_AH_STATE_CODE", "RUN_I_AH_SVF_BAND_OK", "RUN_I_BG_HAS_PENDING",
    "RUN_I_BG_IN_FLIGHT", "RUN_I_BG_PUBLISH_AT_NS", "RUN_I_COMP_LT_CALLS", "RUN_I_CUR_F", "RUN_I_CUR_FLAGS",
    "RUN_I_CUR_NOW_NS", "RUN_I_CUR_RC", "RUN_I_CUR_STAB", "RUN_I_FEED_CALLS", "RUN_I_LEN", "RUN_I_LOG_CAP",
    "RUN_I_OTPE_CALLS", "RUN_I_OUT_IDX", "RUN_I_PREV_NS", "RUN_I_PREV_RC", "RUN_I_REC_COUNT",
    "RUN_I_REC_FRAME_BASE", "RUN_I_RESUME_PHASE", "RUN_I_SKEL_CALLS", "RUN_I_SLIP_COUNT", "RUN_I_SLIP_EDGE_BASE",
    "RUN_I_SPINE_CALLS", "RUN_I_TR_COUNT", "RUN_I_TR_EMITTED",
    "RecorderView", "RigidSpineView", "SeatedDriftView", "SessionShiftView", "SetupSummaryView",
    "TRACE_F64_COLS", "TRACE_I64_COLS", "TrackerIdAssignResult", "TrackerVisualView", "UnassignedMappingView",
    "build_pipeline_bundle", "build_speculative_5hz_njit", "step_chunk_njit",
]
