# Mirrors SlimeVR-Server @ 0b6adc1a4:
#   - dev/slimevr/tracking/processor/config/SkeletonConfigOffsets.java
#   - dev/slimevr/tracking/processor/config/SkeletonConfigToggles.java
#   - dev/slimevr/tracking/processor/config/SkeletonConfigValues.java
#   - dev/slimevr/tracking/processor/config/SkeletonConfigManager.kt
#   - dev/slimevr/tracking/processor/HumanPoseManager.kt (headless subset)
#   - dev/slimevr/tracking/processor/skeleton/HumanSkeleton.kt

from __future__ import annotations

import math
import time
from enum import Enum
from typing import Mapping, Optional, Sequence

import numpy as np

from shark_py.slimevr.bone import BodyPart, Bone, BoneType, Constraint, ConstraintType
from shark_py.slimevr.math_quat import Quaternion, Vector3, _mk_quat

_Q_ID = Quaternion.IDENTITY
_Q_NULL = Quaternion.NULL
_sqrt = math.sqrt
_monotonic_ns = time.monotonic_ns
from shark_py.slimevr.stay_aligned import (
    StayAligned,
    StayAlignedConfig,
    TrackerSkeleton,
    stepStayAlignedForSkeleton,
)
from shark_py.slimevr.tracker import (
    Tracker,
    TrackerDataType,
    TrackerPosition,
    TrackerRole,
    TrackerStatus,
    TrackerUtils,
    get_first_available_tracker,
    get_tracker_for_skeleton,
)

_NUM_OM_SLOTS: int = 7  # OnlineMountingEstimator.NUM_SLOTS


class SkeletonConfigOffsets(Enum):
    """21 bone length/offset keys and defaults (SkeletonConfigOffsets.java L9-172)."""

    HEAD = (1, "headShift", 0.1, (BoneType.HEAD,))
    NECK = (2, "neckLength", 0.1, (BoneType.NECK,))
    UPPER_CHEST = (21, "upperChestLength", 0.16, (BoneType.UPPER_CHEST, BoneType.CHEST_TRACKER))
    CHEST = (3, "chestLength", 0.16, (BoneType.CHEST, BoneType.CHEST_TRACKER))
    CHEST_OFFSET = (4, "chestOffset", 0.0, (BoneType.CHEST_TRACKER,))
    WAIST = (5, "waistLength", 0.20, (BoneType.WAIST,))
    HIP = (6, "hipLength", 0.04, (BoneType.HIP,))
    HIP_OFFSET = (7, "hipOffset", 0.0, (BoneType.HIP_TRACKER,))
    HIPS_WIDTH = (8, "hipsWidth", 0.26, (BoneType.LEFT_HIP, BoneType.RIGHT_HIP))
    UPPER_LEG = (9, "upperLegLength", 0.42, (BoneType.LEFT_UPPER_LEG, BoneType.RIGHT_UPPER_LEG))
    LOWER_LEG = (10, "lowerLegLength", 0.50, (BoneType.LEFT_LOWER_LEG, BoneType.RIGHT_LOWER_LEG))
    FOOT_LENGTH = (11, "footLength", 0.05, (BoneType.LEFT_FOOT, BoneType.RIGHT_FOOT))
    FOOT_SHIFT = (12, "footShift", -0.05, (BoneType.LEFT_LOWER_LEG, BoneType.RIGHT_LOWER_LEG))
    SKELETON_OFFSET = (
        13,
        "skeletonOffset",
        0.0,
        (
            BoneType.CHEST_TRACKER,
            BoneType.HIP_TRACKER,
            BoneType.LEFT_KNEE_TRACKER,
            BoneType.RIGHT_KNEE_TRACKER,
            BoneType.LEFT_FOOT_TRACKER,
            BoneType.RIGHT_FOOT_TRACKER,
        ),
    )
    SHOULDERS_DISTANCE = (
        14,
        "shouldersDistance",
        0.08,
        (BoneType.LEFT_SHOULDER, BoneType.RIGHT_SHOULDER),
    )
    SHOULDERS_WIDTH = (
        15,
        "shouldersWidth",
        0.35,
        (BoneType.LEFT_SHOULDER, BoneType.RIGHT_SHOULDER),
    )
    UPPER_ARM = (16, "upperArmLength", 0.26, (BoneType.LEFT_UPPER_ARM, BoneType.RIGHT_UPPER_ARM))
    LOWER_ARM = (17, "lowerArmLength", 0.26, (BoneType.LEFT_LOWER_ARM, BoneType.RIGHT_LOWER_ARM))
    HAND_Y = (18, "handDistanceY", 0.035, (BoneType.LEFT_HAND, BoneType.RIGHT_HAND))
    HAND_Z = (19, "handDistanceZ", 0.13, (BoneType.LEFT_HAND, BoneType.RIGHT_HAND))
    ELBOW_OFFSET = (
        20,
        "elbowOffset",
        0.0,
        (BoneType.LEFT_ELBOW_TRACKER, BoneType.RIGHT_ELBOW_TRACKER),
    )

    def __init__(
        self,
        offset_id: int,
        config_key: str,
        default_value: float,
        affected_offsets: tuple[BoneType, ...],
    ) -> None:
        self.id: int = offset_id
        self.configKey: str = config_key
        self.defaultValue: float = float(default_value)
        self.affectedOffsets: tuple[BoneType, ...] = affected_offsets

    @classmethod
    def getById(cls, offset_id: int) -> Optional[SkeletonConfigOffsets]:
        return _OFFSETS_BY_ID.get(int(offset_id))

    @classmethod
    def getByConfigKey(cls, config_key: str) -> Optional[SkeletonConfigOffsets]:
        return _OFFSETS_BY_KEY.get(config_key)


_OFFSETS_BY_ID: dict[int, SkeletonConfigOffsets] = {o.id: o for o in SkeletonConfigOffsets}
_OFFSETS_BY_KEY: dict[str, SkeletonConfigOffsets] = {
    o.configKey: o for o in SkeletonConfigOffsets
}


class SkeletonConfigToggles(Enum):
    """12 boolean skeleton toggles and defaults (SkeletonConfigToggles.java L7-54)."""

    EXTENDED_SPINE_MODEL = (1, "Extended spine model", "extendedSpine", True)
    EXTENDED_PELVIS_MODEL = (2, "Extended pelvis model", "extendedPelvis", True)
    EXTENDED_KNEE_MODEL = (3, "Extended knee model", "extendedKnee", True)
    FORCE_ARMS_FROM_HMD = (4, "Force arms from HMD", "forceArmsFromHMD", True)
    FLOOR_CLIP = (5, "Floor clip", "floorClip", True)
    SKATING_CORRECTION = (6, "Skating correction", "skatingCorrection", True)
    TOE_SNAP = (8, "Toe Snap", "toeSnap", False)
    FOOT_PLANT = (9, "Foot Plant", "footPlant", True)
    SELF_LOCALIZATION = (10, "Self Localization", "selfLocalization", False)
    USE_POSITION = (11, "Use Position", "usePosition", True)
    ENFORCE_CONSTRAINTS = (12, "Enforce Constraints", "enforceConstraints", True)
    CORRECT_CONSTRAINTS = (13, "Correct Constraints", "correctConstraints", True)

    def __init__(
        self,
        toggle_id: int,
        string_val: str,
        config_key: str,
        default_value: bool,
    ) -> None:
        self.id: int = toggle_id
        self.stringVal: str = string_val
        self.configKey: str = config_key
        self.defaultValue: bool = bool(default_value)

    @classmethod
    def getByStringValue(cls, string_val: Optional[str]) -> Optional[SkeletonConfigToggles]:
        if string_val is None:
            return None
        return _TOGGLES_BY_STR.get(string_val.lower())

    @classmethod
    def getById(cls, toggle_id: int) -> Optional[SkeletonConfigToggles]:
        return _TOGGLES_BY_ID.get(int(toggle_id))

    @classmethod
    def getByConfigKey(cls, config_key: str) -> Optional[SkeletonConfigToggles]:
        return _TOGGLES_BY_KEY.get(config_key)


_TOGGLES_BY_ID: dict[int, SkeletonConfigToggles] = {t.id: t for t in SkeletonConfigToggles}
_TOGGLES_BY_STR: dict[str, SkeletonConfigToggles] = {
    t.stringVal.lower(): t for t in SkeletonConfigToggles
}
_TOGGLES_BY_KEY: dict[str, SkeletonConfigToggles] = {
    t.configKey: t for t in SkeletonConfigToggles
}


class SkeletonConfigValues(Enum):
    """7 float averaging ratios and defaults (SkeletonConfigValues.java L7-45)."""

    WAIST_FROM_CHEST_HIP_AVERAGING = (1, "waistFromChestHipAveraging", 0.30)
    WAIST_FROM_CHEST_LEGS_AVERAGING = (2, "waistFromChestLegsAveraging", 0.30)
    HIP_FROM_CHEST_LEGS_AVERAGING = (3, "hipFromChestLegsAveraging", 0.50)
    HIP_FROM_WAIST_LEGS_AVERAGING = (4, "hipFromWaistLegsAveraging", 0.40)
    HIP_LEGS_AVERAGING = (5, "hipLegsAveraging", 0.25)
    KNEE_TRACKER_ANKLE_AVERAGING = (6, "kneeTrackerAnkleAveraging", 0.85)
    KNEE_ANKLE_AVERAGING = (7, "kneeAnkleAveraging", 0.00)

    def __init__(self, value_id: int, config_key: str, default_value: float) -> None:
        self.id: int = value_id
        self.configKey: str = config_key
        self.defaultValue: float = float(default_value)

    @classmethod
    def getById(cls, value_id: int) -> Optional[SkeletonConfigValues]:
        return _VALUES_BY_ID.get(int(value_id))

    @classmethod
    def getByConfigKey(cls, config_key: str) -> Optional[SkeletonConfigValues]:
        return _VALUES_BY_KEY.get(config_key)


_VALUES_BY_ID: dict[int, SkeletonConfigValues] = {v.id: v for v in SkeletonConfigValues}
_VALUES_BY_KEY: dict[str, SkeletonConfigValues] = {
    v.configKey: v for v in SkeletonConfigValues
}


class SkeletonConfigManager:
    """Computes per-bone offsets and manages toggles/values (SkeletonConfigManager.kt)."""

    PHALANX_SUM: float = 4.6
    DISTAL_RATIO: float = 1.0
    INTERMEDIATE_RATIO: float = 1.3
    PROXIMAL_RATIO: float = 2.3
    FLOOR_OFFSET: float = 0.05

    HEIGHT_OFFSETS: tuple[SkeletonConfigOffsets, ...] = (
        SkeletonConfigOffsets.NECK,
        SkeletonConfigOffsets.UPPER_CHEST,
        SkeletonConfigOffsets.CHEST,
        SkeletonConfigOffsets.WAIST,
        SkeletonConfigOffsets.HIP,
        SkeletonConfigOffsets.UPPER_LEG,
        SkeletonConfigOffsets.LOWER_LEG,
    )

    def __init__(
        self,
        autoUpdateOffsets: bool = True,
        humanPoseManager: Optional[HumanPoseManager] = None,
    ) -> None:
        self._autoUpdateOffsets: bool = bool(autoUpdateOffsets)
        self._humanPoseManager: Optional[HumanPoseManager] = humanPoseManager
        self._configOffsets: dict[SkeletonConfigOffsets, float] = {}
        self._configToggles: dict[SkeletonConfigToggles, bool] = {}
        self._configValues: dict[SkeletonConfigValues, float] = {}
        self._nodeOffsets: dict[BoneType, Vector3] = {}

        self.userHeightFromOffsets: float = self._calculate_user_height()
        self.userNeckHeightFromOffsets: float = self.userHeightFromOffsets

        if self._humanPoseManager is None or self._humanPoseManager.isSkeletonPresent:
            self.updateSettingsInSkeleton()
            if self._autoUpdateOffsets:
                self.computeAllNodeOffsets()

    def updateSettingsInSkeleton(self) -> None:
        if self._humanPoseManager is None:
            return
        for cfg in SkeletonConfigToggles:
            self._humanPoseManager.updateToggleState(
                cfg, self._configToggles.get(cfg, cfg.defaultValue)
            )
        for cfg in SkeletonConfigValues:
            self._humanPoseManager.updateValueState(
                cfg, self._configValues.get(cfg, cfg.defaultValue)
            )

    def updateNodeOffsetsInSkeleton(self) -> None:
        if self._humanPoseManager is None:
            return
        for bt in BoneType:
            off = self._nodeOffsets.get(bt)
            if off is not None:
                self._humanPoseManager.updateNodeOffset(bt, off)

    def setOffset(
        self,
        config: SkeletonConfigOffsets,
        newValue: Optional[float],
        computeOffsets: bool = True,
    ) -> None:
        if newValue is not None:
            self._configOffsets[config] = float(newValue)
        else:
            self._configOffsets.pop(config, None)

        if computeOffsets and self._autoUpdateOffsets:
            for bt in config.affectedOffsets:
                self.computeNodeOffset(bt)

        self.userHeightFromOffsets = self._calculate_user_height()
        self.userNeckHeightFromOffsets = self.userHeightFromOffsets - self.getOffset(
            SkeletonConfigOffsets.NECK
        )

    def getOffset(self, config: Optional[SkeletonConfigOffsets]) -> float:
        if config is None:
            return 0.0
        return self._configOffsets.get(config, config.defaultValue)

    def setOffsets(
        self,
        configOffsets: Optional[Mapping[SkeletonConfigOffsets, float]],
        computeOffsets: bool = True,
    ) -> None:
        if configOffsets is not None:
            for key, value in configOffsets.items():
                self.setOffset(key, value, computeOffsets=False)
        if computeOffsets and self._autoUpdateOffsets:
            self.computeAllNodeOffsets()

    def setToggle(
        self, config: SkeletonConfigToggles, newValue: Optional[bool]
    ) -> None:
        if newValue is not None:
            self._configToggles[config] = bool(newValue)
        else:
            self._configToggles.pop(config, None)
        if self._humanPoseManager is not None:
            self._humanPoseManager.updateToggleState(
                config, config.defaultValue if newValue is None else bool(newValue)
            )

    def getToggle(self, config: Optional[SkeletonConfigToggles]) -> bool:
        if config is None:
            return False
        return self._configToggles.get(config, config.defaultValue)

    def setValue(
        self, config: SkeletonConfigValues, newValue: Optional[float]
    ) -> None:
        if newValue is not None:
            self._configValues[config] = float(newValue)
        else:
            self._configValues.pop(config, None)
        if self._humanPoseManager is not None:
            self._humanPoseManager.updateValueState(
                config, config.defaultValue if newValue is None else float(newValue)
            )

    def getValue(self, config: Optional[SkeletonConfigValues]) -> float:
        if config is None:
            return 0.0
        return self._configValues.get(config, config.defaultValue)

    def getNodeOffset(self, boneType: BoneType) -> Vector3:
        return self._nodeOffsets.get(boneType, Vector3.NULL)

    def _calculate_user_height(self) -> float:
        return sum(self.getOffset(o) for o in self.HEIGHT_OFFSETS)

    def _set_node_offset(self, nodeOffset: BoneType, x: float, y: float, z: float) -> None:
        offset = Vector3(x, y, z)
        self._nodeOffsets[nodeOffset] = offset
        if self._humanPoseManager is not None:
            self._humanPoseManager.updateNodeOffset(nodeOffset, offset)

    @classmethod
    def _phalanx_length_divider(cls, thirdOfTotal: float, ratio: float) -> float:
        phalanx_total = thirdOfTotal * 3.0
        unit = phalanx_total / cls.PHALANX_SUM
        return unit * ratio

    def computeNodeOffset(self, nodeOffset: BoneType) -> None:
        # SkeletonConfigManager.kt L181-393
        O = SkeletonConfigOffsets
        B = BoneType
        if nodeOffset == B.HEAD:
            self._set_node_offset(nodeOffset, 0.0, 0.0, self.getOffset(O.HEAD))
        elif nodeOffset == B.NECK:
            self._set_node_offset(nodeOffset, 0.0, -self.getOffset(O.NECK), 0.0)
        elif nodeOffset == B.UPPER_CHEST:
            self._set_node_offset(nodeOffset, 0.0, -self.getOffset(O.UPPER_CHEST), 0.0)
        elif nodeOffset == B.CHEST_TRACKER:
            self._set_node_offset(
                nodeOffset,
                0.0,
                -self.getOffset(O.CHEST_OFFSET) - self.getOffset(O.CHEST),
                -self.getOffset(O.SKELETON_OFFSET),
            )
        elif nodeOffset == B.CHEST:
            self._set_node_offset(nodeOffset, 0.0, -self.getOffset(O.CHEST), 0.0)
        elif nodeOffset == B.WAIST:
            self._set_node_offset(nodeOffset, 0.0, -self.getOffset(O.WAIST), 0.0)
        elif nodeOffset == B.HIP:
            self._set_node_offset(nodeOffset, 0.0, -self.getOffset(O.HIP), 0.0)
        elif nodeOffset == B.HIP_TRACKER:
            self._set_node_offset(
                nodeOffset,
                0.0,
                -self.getOffset(O.HIP_OFFSET),
                -self.getOffset(O.SKELETON_OFFSET),
            )
        elif nodeOffset == B.LEFT_HIP:
            self._set_node_offset(nodeOffset, -self.getOffset(O.HIPS_WIDTH) / 2.0, 0.0, 0.0)
        elif nodeOffset == B.RIGHT_HIP:
            self._set_node_offset(nodeOffset, self.getOffset(O.HIPS_WIDTH) / 2.0, 0.0, 0.0)
        elif nodeOffset in (B.LEFT_UPPER_LEG, B.RIGHT_UPPER_LEG):
            self._set_node_offset(nodeOffset, 0.0, -self.getOffset(O.UPPER_LEG), 0.0)
        elif nodeOffset in (
            B.LEFT_KNEE_TRACKER,
            B.RIGHT_KNEE_TRACKER,
            B.LEFT_FOOT_TRACKER,
            B.RIGHT_FOOT_TRACKER,
        ):
            self._set_node_offset(nodeOffset, 0.0, 0.0, -self.getOffset(O.SKELETON_OFFSET))
        elif nodeOffset in (B.LEFT_LOWER_LEG, B.RIGHT_LOWER_LEG):
            self._set_node_offset(
                nodeOffset,
                0.0,
                -self.getOffset(O.LOWER_LEG),
                -self.getOffset(O.FOOT_SHIFT),
            )
        elif nodeOffset in (B.LEFT_FOOT, B.RIGHT_FOOT):
            self._set_node_offset(nodeOffset, 0.0, 0.0, -self.getOffset(O.FOOT_LENGTH))
        elif nodeOffset in (B.LEFT_UPPER_SHOULDER, B.RIGHT_UPPER_SHOULDER):
            self._set_node_offset(nodeOffset, 0.0, 0.0, 0.0)
        elif nodeOffset == B.LEFT_SHOULDER:
            self._set_node_offset(
                nodeOffset,
                -self.getOffset(O.SHOULDERS_WIDTH) / 2.0,
                -self.getOffset(O.SHOULDERS_DISTANCE),
                0.0,
            )
        elif nodeOffset == B.RIGHT_SHOULDER:
            self._set_node_offset(
                nodeOffset,
                self.getOffset(O.SHOULDERS_WIDTH) / 2.0,
                -self.getOffset(O.SHOULDERS_DISTANCE),
                0.0,
            )
        elif nodeOffset in (B.LEFT_UPPER_ARM, B.RIGHT_UPPER_ARM):
            self._set_node_offset(nodeOffset, 0.0, -self.getOffset(O.UPPER_ARM), 0.0)
        elif nodeOffset in (B.LEFT_LOWER_ARM, B.RIGHT_LOWER_ARM):
            self._set_node_offset(nodeOffset, 0.0, -self.getOffset(O.LOWER_ARM), 0.0)
        elif nodeOffset in (B.LEFT_HAND, B.RIGHT_HAND):
            self._set_node_offset(
                nodeOffset, 0.0, -self.getOffset(O.HAND_Y), -self.getOffset(O.HAND_Z)
            )
        elif nodeOffset in (B.LEFT_ELBOW_TRACKER, B.RIGHT_ELBOW_TRACKER):
            self._set_node_offset(nodeOffset, 0.0, -self.getOffset(O.ELBOW_OFFSET), 0.0)
        elif nodeOffset in (B.LEFT_THUMB_METACARPAL, B.RIGHT_THUMB_METACARPAL):
            seg_y = self._phalanx_length_divider(
                self.getOffset(O.HAND_Y) * 0.2, self.PROXIMAL_RATIO
            )
            self._set_node_offset(nodeOffset, 0.0, -seg_y, -(seg_y * 0.5))
        elif nodeOffset in (B.LEFT_THUMB_PROXIMAL, B.RIGHT_THUMB_PROXIMAL):
            seg_y = self._phalanx_length_divider(
                self.getOffset(O.HAND_Y) * 0.2, self.INTERMEDIATE_RATIO
            )
            self._set_node_offset(nodeOffset, 0.0, -seg_y, -(seg_y * 0.5))
        elif nodeOffset in (B.LEFT_THUMB_DISTAL, B.RIGHT_THUMB_DISTAL):
            seg_y = self._phalanx_length_divider(
                self.getOffset(O.HAND_Y) * 0.2, self.DISTAL_RATIO
            )
            self._set_node_offset(nodeOffset, 0.0, -seg_y, -(seg_y * 0.5))
        elif nodeOffset in (B.LEFT_INDEX_PROXIMAL, B.RIGHT_INDEX_PROXIMAL):
            self._set_node_offset(
                nodeOffset,
                0.0,
                -self._phalanx_length_divider(
                    self.getOffset(O.HAND_Y) * 0.25, self.PROXIMAL_RATIO
                ),
                0.0,
            )
        elif nodeOffset in (B.LEFT_INDEX_INTERMEDIATE, B.RIGHT_INDEX_INTERMEDIATE):
            self._set_node_offset(
                nodeOffset,
                0.0,
                -self._phalanx_length_divider(
                    self.getOffset(O.HAND_Y) * 0.25, self.INTERMEDIATE_RATIO
                ),
                0.0,
            )
        elif nodeOffset in (B.LEFT_INDEX_DISTAL, B.RIGHT_INDEX_DISTAL):
            self._set_node_offset(
                nodeOffset,
                0.0,
                -self._phalanx_length_divider(
                    self.getOffset(O.HAND_Y) * 0.25, self.DISTAL_RATIO
                ),
                0.0,
            )
        elif nodeOffset in (B.LEFT_MIDDLE_PROXIMAL, B.RIGHT_MIDDLE_PROXIMAL):
            self._set_node_offset(
                nodeOffset,
                0.0,
                -self._phalanx_length_divider(
                    self.getOffset(O.HAND_Y) * 0.3, self.PROXIMAL_RATIO
                ),
                0.0,
            )
        elif nodeOffset in (B.LEFT_MIDDLE_INTERMEDIATE, B.RIGHT_MIDDLE_INTERMEDIATE):
            self._set_node_offset(
                nodeOffset,
                0.0,
                -self._phalanx_length_divider(
                    self.getOffset(O.HAND_Y) * 0.3, self.INTERMEDIATE_RATIO
                ),
                0.0,
            )
        elif nodeOffset in (B.LEFT_MIDDLE_DISTAL, B.RIGHT_MIDDLE_DISTAL):
            self._set_node_offset(
                nodeOffset,
                0.0,
                -self._phalanx_length_divider(
                    self.getOffset(O.HAND_Y) * 0.3, self.DISTAL_RATIO
                ),
                0.0,
            )
        elif nodeOffset in (B.LEFT_RING_PROXIMAL, B.RIGHT_RING_PROXIMAL):
            self._set_node_offset(
                nodeOffset,
                0.0,
                -self._phalanx_length_divider(
                    self.getOffset(O.HAND_Y) * 0.28, self.PROXIMAL_RATIO
                ),
                0.0,
            )
        elif nodeOffset in (B.LEFT_RING_INTERMEDIATE, B.RIGHT_RING_INTERMEDIATE):
            self._set_node_offset(
                nodeOffset,
                0.0,
                -self._phalanx_length_divider(
                    self.getOffset(O.HAND_Y) * 0.28, self.INTERMEDIATE_RATIO
                ),
                0.0,
            )
        elif nodeOffset in (B.LEFT_RING_DISTAL, B.RIGHT_RING_DISTAL):
            self._set_node_offset(
                nodeOffset,
                0.0,
                -self._phalanx_length_divider(
                    self.getOffset(O.HAND_Y) * 0.28, self.DISTAL_RATIO
                ),
                0.0,
            )
        elif nodeOffset in (B.LEFT_LITTLE_PROXIMAL, B.RIGHT_LITTLE_PROXIMAL):
            self._set_node_offset(
                nodeOffset,
                0.0,
                -self._phalanx_length_divider(
                    self.getOffset(O.HAND_Y) * 0.2, self.PROXIMAL_RATIO
                ),
                0.0,
            )
        elif nodeOffset in (B.LEFT_LITTLE_INTERMEDIATE, B.RIGHT_LITTLE_INTERMEDIATE):
            self._set_node_offset(
                nodeOffset,
                0.0,
                -self._phalanx_length_divider(
                    self.getOffset(O.HAND_Y) * 0.2, self.INTERMEDIATE_RATIO
                ),
                0.0,
            )
        elif nodeOffset in (B.LEFT_LITTLE_DISTAL, B.RIGHT_LITTLE_DISTAL):
            self._set_node_offset(
                nodeOffset,
                0.0,
                -self._phalanx_length_divider(
                    self.getOffset(O.HAND_Y) * 0.2, self.DISTAL_RATIO
                ),
                0.0,
            )

    def computeAllNodeOffsets(self) -> None:
        for bt in BoneType:
            self.computeNodeOffset(bt)


class HumanPoseManager:
    """Headless facade bridging SkeletonConfigManager and HumanSkeleton (HumanPoseManager.kt)."""

    def __init__(
        self,
        trackers: Optional[Sequence[Tracker]] = None,
        offsetConfigs: Optional[Mapping[SkeletonConfigOffsets, float]] = None,
        altOffsetConfigs: Optional[Mapping[SkeletonConfigOffsets, float]] = None,
        *,
        _create_skeleton: bool = True,
    ) -> None:
        self.server: Optional[object] = None
        self.computedTrackers: list[Tracker] = []
        self._next_local_tracker_id: int = 1000
        self.skeleton: Optional[HumanSkeleton] = None
        self.skeletonConfigManager: SkeletonConfigManager = SkeletonConfigManager(
            autoUpdateOffsets=True, humanPoseManager=self
        )
        self._initialize_computed_human_pose_trackers()

        if _create_skeleton:
            self.skeleton = HumanSkeleton(self, trackers=trackers)
            if altOffsetConfigs is not None:
                self.skeletonConfigManager.setOffsets(altOffsetConfigs)
            if offsetConfigs is not None:
                self.skeletonConfigManager.setOffsets(offsetConfigs)
            else:
                self.skeletonConfigManager.computeAllNodeOffsets()
            self.skeletonConfigManager.updateSettingsInSkeleton()

    @property
    def isSkeletonPresent(self) -> bool:
        return self.skeleton is not None

    def _make_computed_tracker(
        self, name: str, display: str, pos: TrackerPosition
    ) -> Tracker:
        tid = self._next_local_tracker_id
        self._next_local_tracker_id += 1
        return Tracker(
            device=None,
            id=tid,
            name=name,
            displayName=display,
            trackerPosition=pos,
            hasPosition=True,
            hasRotation=True,
            isInternal=True,
            isComputed=True,
            allowFiltering=False,
            trackRotDirection=False,
            status=TrackerStatus.OK,
        )

    def _initialize_computed_human_pose_trackers(self) -> None:
        # HumanPoseManager.kt L134-224
        specs = (
            ("human://HEAD", "Computed head", TrackerPosition.HEAD),
            ("human://CHEST", "Computed chest", TrackerPosition.UPPER_CHEST),
            ("human://WAIST", "Computed hip", TrackerPosition.HIP),
            ("human://LEFT_KNEE", "Computed left knee", TrackerPosition.LEFT_UPPER_LEG),
            ("human://RIGHT_KNEE", "Computed right knee", TrackerPosition.RIGHT_UPPER_LEG),
            ("human://LEFT_FOOT", "Computed left foot", TrackerPosition.LEFT_FOOT),
            ("human://RIGHT_FOOT", "Computed right foot", TrackerPosition.RIGHT_FOOT),
            ("human://LEFT_ELBOW", "Computed left elbow", TrackerPosition.LEFT_UPPER_ARM),
            ("human://RIGHT_ELBOW", "Computed right elbow", TrackerPosition.RIGHT_UPPER_ARM),
            ("human://LEFT_HAND", "Computed left hand", TrackerPosition.LEFT_HAND),
            ("human://RIGHT_HAND", "Computed right hand", TrackerPosition.RIGHT_HAND),
        )
        for name, display, pos in specs:
            self.computedTrackers.append(self._make_computed_tracker(name, display, pos))

    def getOffset(self, config: SkeletonConfigOffsets) -> float:
        return self.skeletonConfigManager.getOffset(config)

    def setOffset(
        self,
        config: SkeletonConfigOffsets,
        newValue: Optional[float],
        computeOffsets: bool = True,
    ) -> None:
        self.skeletonConfigManager.setOffset(config, newValue, computeOffsets)

    def setOffsets(
        self,
        configOffsets: Optional[Mapping[SkeletonConfigOffsets, float]],
        computeOffsets: bool = True,
    ) -> None:
        self.skeletonConfigManager.setOffsets(configOffsets, computeOffsets)

    def getToggle(self, config: SkeletonConfigToggles) -> bool:
        return self.skeletonConfigManager.getToggle(config)

    def setToggle(
        self, config: SkeletonConfigToggles, newValue: Optional[bool]
    ) -> None:
        self.skeletonConfigManager.setToggle(config, newValue)

    def getValue(self, config: SkeletonConfigValues) -> float:
        return self.skeletonConfigManager.getValue(config)

    def setValue(
        self, config: SkeletonConfigValues, newValue: Optional[float]
    ) -> None:
        self.skeletonConfigManager.setValue(config, newValue)

    def computeNodeOffset(self, boneType: BoneType) -> None:
        self.skeletonConfigManager.computeNodeOffset(boneType)

    def updateNodeOffset(self, boneType: BoneType, offset: Vector3) -> None:
        if self.skeleton is not None:
            self.skeleton.updateNodeOffset(boneType, offset)

    def updateToggleState(
        self, configToggle: SkeletonConfigToggles, newValue: bool
    ) -> None:
        if self.skeleton is not None:
            self.skeleton.updateToggleState(configToggle, newValue)

    def updateValueState(
        self, configValue: SkeletonConfigValues, newValue: float
    ) -> None:
        if self.skeleton is not None:
            self.skeleton.updateValueState(configValue, newValue)

    def updateNodeOffsetsInSkeleton(self) -> None:
        self.skeletonConfigManager.updateNodeOffsetsInSkeleton()

    def checkTrackersRequiringReset(self) -> None:
        pass


class HumanSkeleton:
    """Full 65-bone SlimeVR skeleton mirroring dev.slimevr.tracking.processor.skeleton.HumanSkeleton."""

    def __init__(
        self,
        humanPoseManager: Optional[HumanPoseManager] = None,
        trackers: Optional[Sequence[Tracker]] = None,
        *,
        ik_heading_manager: Optional[object] = None,
        leg_tweaks: Optional[object] = None,
    ) -> None:
        owned_hpm = humanPoseManager is None
        if humanPoseManager is None:
            humanPoseManager = HumanPoseManager(_create_skeleton=False)
        self.humanPoseManager: HumanPoseManager = humanPoseManager
        if owned_hpm:
            humanPoseManager.skeleton = self

        # Upper body bones (HumanSkeleton.kt L48-53)
        self.headBone = Bone(BoneType.HEAD, Constraint(ConstraintType.COMPLETE))
        self.neckBone = Bone(BoneType.NECK, Constraint(ConstraintType.COMPLETE))
        self.upperChestBone = Bone(
            BoneType.UPPER_CHEST, Constraint(ConstraintType.TWIST_SWING, 90.0, 120.0)
        )
        self.chestBone = Bone(
            BoneType.CHEST, Constraint(ConstraintType.TWIST_SWING, 60.0, 120.0)
        )
        self.waistBone = Bone(
            BoneType.WAIST, Constraint(ConstraintType.TWIST_SWING, 60.0, 120.0)
        )
        self.hipBone = Bone(
            BoneType.HIP, Constraint(ConstraintType.TWIST_SWING, 60.0, 120.0)
        )

        # Lower body bones (HumanSkeleton.kt L56-63)
        self.leftHipBone = Bone(
            BoneType.LEFT_HIP, Constraint(ConstraintType.TWIST_SWING, 0.0, 15.0)
        )
        self.rightHipBone = Bone(
            BoneType.RIGHT_HIP, Constraint(ConstraintType.TWIST_SWING, 0.0, 15.0)
        )
        self.leftUpperLegBone = Bone(
            BoneType.LEFT_UPPER_LEG, Constraint(ConstraintType.TWIST_SWING, 120.0, 180.0)
        )
        self.rightUpperLegBone = Bone(
            BoneType.RIGHT_UPPER_LEG, Constraint(ConstraintType.TWIST_SWING, 120.0, 180.0)
        )
        self.leftLowerLegBone = Bone(
            BoneType.LEFT_LOWER_LEG, Constraint(ConstraintType.LOOSE_HINGE, 180.0, 0.0, 50.0)
        )
        self.rightLowerLegBone = Bone(
            BoneType.RIGHT_LOWER_LEG, Constraint(ConstraintType.LOOSE_HINGE, 180.0, 0.0, 50.0)
        )
        self.leftFootBone = Bone(
            BoneType.LEFT_FOOT, Constraint(ConstraintType.TWIST_SWING, 60.0, 60.0)
        )
        self.rightFootBone = Bone(
            BoneType.RIGHT_FOOT, Constraint(ConstraintType.TWIST_SWING, 60.0, 60.0)
        )

        # Arm bones (HumanSkeleton.kt L66-75)
        self.leftUpperShoulderBone = Bone(
            BoneType.LEFT_UPPER_SHOULDER, Constraint(ConstraintType.COMPLETE)
        )
        self.rightUpperShoulderBone = Bone(
            BoneType.RIGHT_UPPER_SHOULDER, Constraint(ConstraintType.COMPLETE)
        )
        self.leftShoulderBone = Bone(
            BoneType.LEFT_SHOULDER, Constraint(ConstraintType.TWIST_SWING, 0.0, 30.0)
        )
        self.rightShoulderBone = Bone(
            BoneType.RIGHT_SHOULDER, Constraint(ConstraintType.TWIST_SWING, 0.0, 30.0)
        )
        self.leftUpperArmBone = Bone(
            BoneType.LEFT_UPPER_ARM, Constraint(ConstraintType.TWIST_SWING, 120.0, 180.0)
        )
        self.rightUpperArmBone = Bone(
            BoneType.RIGHT_UPPER_ARM, Constraint(ConstraintType.TWIST_SWING, 120.0, 180.0)
        )
        self.leftLowerArmBone = Bone(
            BoneType.LEFT_LOWER_ARM, Constraint(ConstraintType.LOOSE_HINGE, 0.0, -180.0, 40.0)
        )
        self.rightLowerArmBone = Bone(
            BoneType.RIGHT_LOWER_ARM, Constraint(ConstraintType.LOOSE_HINGE, 0.0, -180.0, 40.0)
        )
        self.leftHandBone = Bone(
            BoneType.LEFT_HAND, Constraint(ConstraintType.TWIST_SWING, 120.0, 120.0)
        )
        self.rightHandBone = Bone(
            BoneType.RIGHT_HAND, Constraint(ConstraintType.TWIST_SWING, 120.0, 120.0)
        )

        # Finger bones (HumanSkeleton.kt L78-107)
        self.leftThumbMetacarpalBone = Bone(
            BoneType.LEFT_THUMB_METACARPAL, Constraint(ConstraintType.COMPLETE)
        )
        self.leftThumbProximalBone = Bone(
            BoneType.LEFT_THUMB_PROXIMAL, Constraint(ConstraintType.COMPLETE)
        )
        self.leftThumbDistalBone = Bone(
            BoneType.LEFT_THUMB_DISTAL, Constraint(ConstraintType.COMPLETE)
        )
        self.leftIndexProximalBone = Bone(
            BoneType.LEFT_INDEX_PROXIMAL, Constraint(ConstraintType.COMPLETE)
        )
        self.leftIndexIntermediateBone = Bone(
            BoneType.LEFT_INDEX_INTERMEDIATE, Constraint(ConstraintType.COMPLETE)
        )
        self.leftIndexDistalBone = Bone(
            BoneType.LEFT_INDEX_DISTAL, Constraint(ConstraintType.COMPLETE)
        )
        self.leftMiddleProximalBone = Bone(
            BoneType.LEFT_MIDDLE_PROXIMAL, Constraint(ConstraintType.COMPLETE)
        )
        self.leftMiddleIntermediateBone = Bone(
            BoneType.LEFT_MIDDLE_INTERMEDIATE, Constraint(ConstraintType.COMPLETE)
        )
        self.leftMiddleDistalBone = Bone(
            BoneType.LEFT_MIDDLE_DISTAL, Constraint(ConstraintType.COMPLETE)
        )
        self.leftRingProximalBone = Bone(
            BoneType.LEFT_RING_PROXIMAL, Constraint(ConstraintType.COMPLETE)
        )
        self.leftRingIntermediateBone = Bone(
            BoneType.LEFT_RING_INTERMEDIATE, Constraint(ConstraintType.COMPLETE)
        )
        self.leftRingDistalBone = Bone(
            BoneType.LEFT_RING_DISTAL, Constraint(ConstraintType.COMPLETE)
        )
        self.leftLittleProximalBone = Bone(
            BoneType.LEFT_LITTLE_PROXIMAL, Constraint(ConstraintType.COMPLETE)
        )
        self.leftLittleIntermediateBone = Bone(
            BoneType.LEFT_LITTLE_INTERMEDIATE, Constraint(ConstraintType.COMPLETE)
        )
        self.leftLittleDistalBone = Bone(
            BoneType.LEFT_LITTLE_DISTAL, Constraint(ConstraintType.COMPLETE)
        )
        self.rightThumbMetacarpalBone = Bone(
            BoneType.RIGHT_THUMB_METACARPAL, Constraint(ConstraintType.COMPLETE)
        )
        self.rightThumbProximalBone = Bone(
            BoneType.RIGHT_THUMB_PROXIMAL, Constraint(ConstraintType.COMPLETE)
        )
        self.rightThumbDistalBone = Bone(
            BoneType.RIGHT_THUMB_DISTAL, Constraint(ConstraintType.COMPLETE)
        )
        self.rightIndexProximalBone = Bone(
            BoneType.RIGHT_INDEX_PROXIMAL, Constraint(ConstraintType.COMPLETE)
        )
        self.rightIndexIntermediateBone = Bone(
            BoneType.RIGHT_INDEX_INTERMEDIATE, Constraint(ConstraintType.COMPLETE)
        )
        self.rightIndexDistalBone = Bone(
            BoneType.RIGHT_INDEX_DISTAL, Constraint(ConstraintType.COMPLETE)
        )
        self.rightMiddleProximalBone = Bone(
            BoneType.RIGHT_MIDDLE_PROXIMAL, Constraint(ConstraintType.COMPLETE)
        )
        self.rightMiddleIntermediateBone = Bone(
            BoneType.RIGHT_MIDDLE_INTERMEDIATE, Constraint(ConstraintType.COMPLETE)
        )
        self.rightMiddleDistalBone = Bone(
            BoneType.RIGHT_MIDDLE_DISTAL, Constraint(ConstraintType.COMPLETE)
        )
        self.rightRingProximalBone = Bone(
            BoneType.RIGHT_RING_PROXIMAL, Constraint(ConstraintType.COMPLETE)
        )
        self.rightRingIntermediateBone = Bone(
            BoneType.RIGHT_RING_INTERMEDIATE, Constraint(ConstraintType.COMPLETE)
        )
        self.rightRingDistalBone = Bone(
            BoneType.RIGHT_RING_DISTAL, Constraint(ConstraintType.COMPLETE)
        )
        self.rightLittleProximalBone = Bone(
            BoneType.RIGHT_LITTLE_PROXIMAL, Constraint(ConstraintType.COMPLETE)
        )
        self.rightLittleIntermediateBone = Bone(
            BoneType.RIGHT_LITTLE_INTERMEDIATE, Constraint(ConstraintType.COMPLETE)
        )
        self.rightLittleDistalBone = Bone(
            BoneType.RIGHT_LITTLE_DISTAL, Constraint(ConstraintType.COMPLETE)
        )

        # Tracker offset bones (HumanSkeleton.kt L110-120)
        self.headTrackerBone = Bone(BoneType.HEAD_TRACKER, Constraint(ConstraintType.COMPLETE))
        self.chestTrackerBone = Bone(BoneType.CHEST_TRACKER, Constraint(ConstraintType.COMPLETE))
        self.hipTrackerBone = Bone(BoneType.HIP_TRACKER, Constraint(ConstraintType.COMPLETE))
        self.leftKneeTrackerBone = Bone(
            BoneType.LEFT_KNEE_TRACKER, Constraint(ConstraintType.COMPLETE)
        )
        self.rightKneeTrackerBone = Bone(
            BoneType.RIGHT_KNEE_TRACKER, Constraint(ConstraintType.COMPLETE)
        )
        self.leftFootTrackerBone = Bone(
            BoneType.LEFT_FOOT_TRACKER, Constraint(ConstraintType.COMPLETE)
        )
        self.rightFootTrackerBone = Bone(
            BoneType.RIGHT_FOOT_TRACKER, Constraint(ConstraintType.COMPLETE)
        )
        self.leftElbowTrackerBone = Bone(
            BoneType.LEFT_ELBOW_TRACKER, Constraint(ConstraintType.COMPLETE)
        )
        self.rightElbowTrackerBone = Bone(
            BoneType.RIGHT_ELBOW_TRACKER, Constraint(ConstraintType.COMPLETE)
        )
        self.leftHandTrackerBone = Bone(
            BoneType.LEFT_HAND_TRACKER, Constraint(ConstraintType.COMPLETE)
        )
        self.rightHandTrackerBone = Bone(
            BoneType.RIGHT_HAND_TRACKER, Constraint(ConstraintType.COMPLETE)
        )

        self._bonesByType: dict[BoneType, Bone] = {
            BoneType.HEAD: self.headBone,
            BoneType.HEAD_TRACKER: self.headTrackerBone,
            BoneType.NECK: self.neckBone,
            BoneType.UPPER_CHEST: self.upperChestBone,
            BoneType.CHEST_TRACKER: self.chestTrackerBone,
            BoneType.CHEST: self.chestBone,
            BoneType.WAIST: self.waistBone,
            BoneType.HIP: self.hipBone,
            BoneType.HIP_TRACKER: self.hipTrackerBone,
            BoneType.LEFT_HIP: self.leftHipBone,
            BoneType.RIGHT_HIP: self.rightHipBone,
            BoneType.LEFT_UPPER_LEG: self.leftUpperLegBone,
            BoneType.RIGHT_UPPER_LEG: self.rightUpperLegBone,
            BoneType.LEFT_KNEE_TRACKER: self.leftKneeTrackerBone,
            BoneType.RIGHT_KNEE_TRACKER: self.rightKneeTrackerBone,
            BoneType.LEFT_LOWER_LEG: self.leftLowerLegBone,
            BoneType.RIGHT_LOWER_LEG: self.rightLowerLegBone,
            BoneType.LEFT_FOOT: self.leftFootBone,
            BoneType.RIGHT_FOOT: self.rightFootBone,
            BoneType.LEFT_FOOT_TRACKER: self.leftFootTrackerBone,
            BoneType.RIGHT_FOOT_TRACKER: self.rightFootTrackerBone,
            BoneType.LEFT_UPPER_SHOULDER: self.leftUpperShoulderBone,
            BoneType.RIGHT_UPPER_SHOULDER: self.rightUpperShoulderBone,
            BoneType.LEFT_SHOULDER: self.leftShoulderBone,
            BoneType.RIGHT_SHOULDER: self.rightShoulderBone,
            BoneType.LEFT_UPPER_ARM: self.leftUpperArmBone,
            BoneType.RIGHT_UPPER_ARM: self.rightUpperArmBone,
            BoneType.LEFT_ELBOW_TRACKER: self.leftElbowTrackerBone,
            BoneType.RIGHT_ELBOW_TRACKER: self.rightElbowTrackerBone,
            BoneType.LEFT_LOWER_ARM: self.leftLowerArmBone,
            BoneType.RIGHT_LOWER_ARM: self.rightLowerArmBone,
            BoneType.LEFT_HAND: self.leftHandBone,
            BoneType.RIGHT_HAND: self.rightHandBone,
            BoneType.LEFT_HAND_TRACKER: self.leftHandTrackerBone,
            BoneType.RIGHT_HAND_TRACKER: self.rightHandTrackerBone,
            BoneType.LEFT_THUMB_METACARPAL: self.leftThumbMetacarpalBone,
            BoneType.LEFT_THUMB_PROXIMAL: self.leftThumbProximalBone,
            BoneType.LEFT_THUMB_DISTAL: self.leftThumbDistalBone,
            BoneType.LEFT_INDEX_PROXIMAL: self.leftIndexProximalBone,
            BoneType.LEFT_INDEX_INTERMEDIATE: self.leftIndexIntermediateBone,
            BoneType.LEFT_INDEX_DISTAL: self.leftIndexDistalBone,
            BoneType.LEFT_MIDDLE_PROXIMAL: self.leftMiddleProximalBone,
            BoneType.LEFT_MIDDLE_INTERMEDIATE: self.leftMiddleIntermediateBone,
            BoneType.LEFT_MIDDLE_DISTAL: self.leftMiddleDistalBone,
            BoneType.LEFT_RING_PROXIMAL: self.leftRingProximalBone,
            BoneType.LEFT_RING_INTERMEDIATE: self.leftRingIntermediateBone,
            BoneType.LEFT_RING_DISTAL: self.leftRingDistalBone,
            BoneType.LEFT_LITTLE_PROXIMAL: self.leftLittleProximalBone,
            BoneType.LEFT_LITTLE_INTERMEDIATE: self.leftLittleIntermediateBone,
            BoneType.LEFT_LITTLE_DISTAL: self.leftLittleDistalBone,
            BoneType.RIGHT_THUMB_METACARPAL: self.rightThumbMetacarpalBone,
            BoneType.RIGHT_THUMB_PROXIMAL: self.rightThumbProximalBone,
            BoneType.RIGHT_THUMB_DISTAL: self.rightThumbDistalBone,
            BoneType.RIGHT_INDEX_PROXIMAL: self.rightIndexProximalBone,
            BoneType.RIGHT_INDEX_INTERMEDIATE: self.rightIndexIntermediateBone,
            BoneType.RIGHT_INDEX_DISTAL: self.rightIndexDistalBone,
            BoneType.RIGHT_MIDDLE_PROXIMAL: self.rightMiddleProximalBone,
            BoneType.RIGHT_MIDDLE_INTERMEDIATE: self.rightMiddleIntermediateBone,
            BoneType.RIGHT_MIDDLE_DISTAL: self.rightMiddleDistalBone,
            BoneType.RIGHT_RING_PROXIMAL: self.rightRingProximalBone,
            BoneType.RIGHT_RING_INTERMEDIATE: self.rightRingIntermediateBone,
            BoneType.RIGHT_RING_DISTAL: self.rightRingDistalBone,
            BoneType.RIGHT_LITTLE_PROXIMAL: self.rightLittleProximalBone,
            BoneType.RIGHT_LITTLE_INTERMEDIATE: self.rightLittleIntermediateBone,
            BoneType.RIGHT_LITTLE_DISTAL: self.rightLittleDistalBone,
        }

        # Cached availability flags (HumanSkeleton.kt L123-128)
        self.hasSpineTracker: bool = False
        self.hasKneeTrackers: bool = False
        self.hasLeftArmTracker: bool = False
        self.hasRightArmTracker: bool = False
        self.hasLeftFingerTracker: bool = False
        self.hasRightFingerTracker: bool = False

        # Input trackers (HumanSkeleton.kt L131-184)
        self.headTracker: Optional[Tracker] = None
        self.neckTracker: Optional[Tracker] = None
        self.upperChestTracker: Optional[Tracker] = None
        self.chestTracker: Optional[Tracker] = None
        self.waistTracker: Optional[Tracker] = None
        self.hipTracker: Optional[Tracker] = None
        self.leftUpperLegTracker: Optional[Tracker] = None
        self.leftLowerLegTracker: Optional[Tracker] = None
        self.leftFootTracker: Optional[Tracker] = None
        self.rightUpperLegTracker: Optional[Tracker] = None
        self.rightLowerLegTracker: Optional[Tracker] = None
        self.rightFootTracker: Optional[Tracker] = None
        self.leftLowerArmTracker: Optional[Tracker] = None
        self.rightLowerArmTracker: Optional[Tracker] = None
        self.leftUpperArmTracker: Optional[Tracker] = None
        self.rightUpperArmTracker: Optional[Tracker] = None
        self.leftHandTracker: Optional[Tracker] = None
        self.rightHandTracker: Optional[Tracker] = None
        self.leftShoulderTracker: Optional[Tracker] = None
        self.rightShoulderTracker: Optional[Tracker] = None

        self.leftThumbMetacarpalTracker: Optional[Tracker] = None
        self.leftThumbProximalTracker: Optional[Tracker] = None
        self.leftThumbDistalTracker: Optional[Tracker] = None
        self.leftIndexProximalTracker: Optional[Tracker] = None
        self.leftIndexIntermediateTracker: Optional[Tracker] = None
        self.leftIndexDistalTracker: Optional[Tracker] = None
        self.leftMiddleProximalTracker: Optional[Tracker] = None
        self.leftMiddleIntermediateTracker: Optional[Tracker] = None
        self.leftMiddleDistalTracker: Optional[Tracker] = None
        self.leftRingProximalTracker: Optional[Tracker] = None
        self.leftRingIntermediateTracker: Optional[Tracker] = None
        self.leftRingDistalTracker: Optional[Tracker] = None
        self.leftLittleProximalTracker: Optional[Tracker] = None
        self.leftLittleIntermediateTracker: Optional[Tracker] = None
        self.leftLittleDistalTracker: Optional[Tracker] = None
        self.rightThumbMetacarpalTracker: Optional[Tracker] = None
        self.rightThumbProximalTracker: Optional[Tracker] = None
        self.rightThumbDistalTracker: Optional[Tracker] = None
        self.rightIndexProximalTracker: Optional[Tracker] = None
        self.rightIndexIntermediateTracker: Optional[Tracker] = None
        self.rightIndexDistalTracker: Optional[Tracker] = None
        self.rightMiddleProximalTracker: Optional[Tracker] = None
        self.rightMiddleIntermediateTracker: Optional[Tracker] = None
        self.rightMiddleDistalTracker: Optional[Tracker] = None
        self.rightRingProximalTracker: Optional[Tracker] = None
        self.rightRingIntermediateTracker: Optional[Tracker] = None
        self.rightRingDistalTracker: Optional[Tracker] = None
        self.rightLittleProximalTracker: Optional[Tracker] = None
        self.rightLittleIntermediateTracker: Optional[Tracker] = None
        self.rightLittleDistalTracker: Optional[Tracker] = None

        # Output computed trackers (HumanSkeleton.kt L187-197)
        self.computedHeadTracker: Optional[Tracker] = None
        self.computedChestTracker: Optional[Tracker] = None
        self.computedHipTracker: Optional[Tracker] = None
        self.computedLeftKneeTracker: Optional[Tracker] = None
        self.computedLeftFootTracker: Optional[Tracker] = None
        self.computedRightKneeTracker: Optional[Tracker] = None
        self.computedRightFootTracker: Optional[Tracker] = None
        self.computedLeftElbowTracker: Optional[Tracker] = None
        self.computedRightElbowTracker: Optional[Tracker] = None
        self.computedLeftHandTracker: Optional[Tracker] = None
        self.computedRightHandTracker: Optional[Tracker] = None

        # Toggles (HumanSkeleton.kt L200-205, updated by SkeletonConfigManager)
        self.extendedSpineModel: bool = False
        self.extendedPelvisModel: bool = False
        self.extendedKneeModel: bool = False
        self.forceArmsFromHMD: bool = True
        self.enforceConstraints: bool = True
        self.correctConstraints: bool = True

        # Ratios (HumanSkeleton.kt L208-214, updated by SkeletonConfigManager)
        self.waistFromChestHipAveraging: float = 0.0
        self.waistFromChestLegsAveraging: float = 0.0
        self.hipFromChestLegsAveraging: float = 0.0
        self.hipFromWaistLegsAveraging: float = 0.0
        self.hipLegsAveraging: float = 0.0
        self.kneeTrackerAnkleAveraging: float = 0.0
        self.kneeAnkleAveraging: float = 0.0

        # Tracking pause
        self._pauseTracking: bool = False

        # Plug-in module hooks (LegTweaks wired by default mirroring HumanSkeleton.kt)
        if leg_tweaks is None:
            from .leg_tweaks import LegTweaks

            self.legTweaks: Optional[object] = LegTweaks(self)
        else:
            self.legTweaks = leg_tweaks
        self.ikHeadingManager: Optional[object] = ik_heading_manager
        self.highRateRecorder: Optional[object] = None
        self.tapDetectionManager: Optional[object] = None
        self.localizer: Optional[object] = None
        self.ikSolver: Optional[object] = None
        self.userHeightCalibration: Optional[object] = None

        # Zero-allocation scratch buffers (HumanSkeleton.kt L231-251)
        self._extOmW7: np.ndarray = np.ones(_NUM_OM_SLOTS, dtype=np.float32)
        self._extOmY7: np.ndarray = np.zeros(_NUM_OM_SLOTS, dtype=np.float32)
        self._extHdQ4: np.ndarray = np.zeros(4, dtype=np.float32)
        self._preConstraintArmLocalRots: list[Quaternion] = [_Q_ID] * 8
        self._preConstraintArmSavedMask: int = 0
        self._preConstraintSpineLowerLocalRots: list[Quaternion] = [_Q_ID] * 12
        self._preConstraintSpineLowerSaved: bool = False
        self._leftFingerBones: tuple[Bone, ...] = (
            self.leftThumbMetacarpalBone,
            self.leftThumbProximalBone,
            self.leftThumbDistalBone,
            self.leftIndexProximalBone,
            self.leftIndexIntermediateBone,
            self.leftIndexDistalBone,
            self.leftMiddleProximalBone,
            self.leftMiddleIntermediateBone,
            self.leftMiddleDistalBone,
            self.leftRingProximalBone,
            self.leftRingIntermediateBone,
            self.leftRingDistalBone,
            self.leftLittleProximalBone,
            self.leftLittleIntermediateBone,
            self.leftLittleDistalBone,
        )
        self._rightFingerBones: tuple[Bone, ...] = (
            self.rightThumbMetacarpalBone,
            self.rightThumbProximalBone,
            self.rightThumbDistalBone,
            self.rightIndexProximalBone,
            self.rightIndexIntermediateBone,
            self.rightIndexDistalBone,
            self.rightMiddleProximalBone,
            self.rightMiddleIntermediateBone,
            self.rightMiddleDistalBone,
            self.rightRingProximalBone,
            self.rightRingIntermediateBone,
            self.rightRingDistalBone,
            self.rightLittleProximalBone,
            self.rightLittleIntermediateBone,
            self.rightLittleDistalBone,
        )

        # StayAligned state (instance-owned, zero module globals)
        self.stayAligned: StayAligned = StayAligned()
        self.stayAlignedConfig: StayAlignedConfig = StayAlignedConfig()
        self.trackerSkeleton: TrackerSkeleton = TrackerSkeleton(self)

        # Cached controller-mode arm assembly flags (HumanSkeleton.kt L262-263)
        self._assembledLeftArmFromController: bool = False
        self._assembledRightArmFromController: bool = False

        # Assemble bone tree and attach computed trackers
        self.assembleSkeleton()
        self.setComputedTrackers(self.humanPoseManager.computedTrackers)

        if trackers is not None:
            self.setTrackersFromList(trackers)

        if owned_hpm:
            self.humanPoseManager.skeletonConfigManager.computeAllNodeOffsets()
            self.humanPoseManager.skeletonConfigManager.updateSettingsInSkeleton()

    # Ergonomic snake_case aliases for Stage-0/Stage-1 callers
    @property
    def ik_heading_manager(self) -> Optional[object]:
        return self.ikHeadingManager

    @ik_heading_manager.setter
    def ik_heading_manager(self, value: Optional[object]) -> None:
        self.ikHeadingManager = value

    @property
    def leg_tweaks(self) -> Optional[object]:
        return self.legTweaks

    @leg_tweaks.setter
    def leg_tweaks(self, value: Optional[object]) -> None:
        self.legTweaks = value

    @property
    def computedWaistTracker(self) -> Optional[Tracker]:
        """Alias for computedHipTracker (human://WAIST maps to computedHipTracker in Kotlin)."""
        return self.computedHipTracker

    @computedWaistTracker.setter
    def computedWaistTracker(self, value: Optional[Tracker]) -> None:
        self.computedHipTracker = value

    @property
    def analyticalSpine(self) -> Optional[object]:
        if self.ikHeadingManager is None:
            return None
        return getattr(self.ikHeadingManager, "analyticalSpine", None)

    def _sharkStayAlignedSkip(self, t: Tracker) -> bool:
        return bool(
            self.ikHeadingManager is not None
            and self.ikHeadingManager.isTrackerControlledByShark(t)
        )

    def _sharkStayAlignedExtraYawRad(self, t: Tracker) -> float:
        if self.ikHeadingManager is None:
            return 0.0
        return float(self.ikHeadingManager.getDownstreamYawRadForTracker(t))

    # ------------------------------------------------------------------
    # Stock-FK slot resolution & live tracker helpers
    # ------------------------------------------------------------------

    @staticmethod
    def live(tracker: Optional[Tracker]) -> Optional[Tracker]:
        """Returns tracker iff non-None and status.sendData is True."""
        if tracker is not None and tracker.status.sendData:
            return tracker
        return None

    @staticmethod
    def firstLive(*trackers: Optional[Tracker]) -> Optional[Tracker]:
        """Returns first tracker that is non-None and status.sendData is True."""
        for t in trackers:
            if t is not None and t.status.sendData:
                return t
        return None

    @property
    def hasSeparateWaist(self) -> bool:
        """True when both waistTracker and hipTracker are assigned (7T/9T separate waist)."""
        return self.waistTracker is not None and self.hipTracker is not None

    @property
    def waistSlot(self) -> int:
        """Stock-FK waist priority: waist -> chest -> hip -> upperChest.

        Returns canonical SHARK IMU slot index:
          0 = HIP/pelvis, 1 = WAIST (separate), 2 = CHEST.
        """
        return self.resolveWaistSlot()

    def resolveWaistSlot(self) -> int:
        """Mirrors stock-FK waist slot resolution (AutoHeadingRecovery L5461, OME L2011)."""
        if self.waistTracker is not None:
            return 1 if self.hipTracker is not None else 0
        if self.chestTracker is not None:
            return 2
        if self.hipTracker is not None:
            return 0
        if self.upperChestTracker is not None:
            return 2
        return 0

    # ------------------------------------------------------------------
    # Skeleton assembly (HumanSkeleton.kt L302-413)
    # ------------------------------------------------------------------

    def assembleSkeleton(self) -> None:
        # Upper skeleton (head to hip)
        self.headBone.attachChild(self.neckBone)
        self.neckBone.attachChild(self.upperChestBone)
        self.upperChestBone.attachChild(self.chestBone)
        self.chestBone.attachChild(self.waistBone)
        self.waistBone.attachChild(self.hipBone)

        # Lower skeleton (hip to feet)
        self.hipBone.attachChild(self.leftHipBone)
        self.hipBone.attachChild(self.rightHipBone)
        self.leftHipBone.attachChild(self.leftUpperLegBone)
        self.rightHipBone.attachChild(self.rightUpperLegBone)
        self.leftUpperLegBone.attachChild(self.leftLowerLegBone)
        self.rightUpperLegBone.attachChild(self.rightLowerLegBone)
        self.leftLowerLegBone.attachChild(self.leftFootBone)
        self.rightLowerLegBone.attachChild(self.rightFootBone)

        # Tracker offset bones
        self.neckBone.attachChild(self.headTrackerBone)
        self.upperChestBone.attachChild(self.chestTrackerBone)
        self.hipBone.attachChild(self.hipTrackerBone)
        self.leftUpperLegBone.attachChild(self.leftKneeTrackerBone)
        self.rightUpperLegBone.attachChild(self.rightKneeTrackerBone)
        self.leftFootBone.attachChild(self.leftFootTrackerBone)
        self.rightFootBone.attachChild(self.rightFootTrackerBone)

        # Arms & fingers
        self.assembleSkeletonArms(False)

    def assembleSkeletonArms(self, reset: bool) -> None:
        if reset:
            for bone in self.allArmBones:
                bone.detachWithChildren()

        self.neckBone.attachChild(self.leftUpperShoulderBone)
        self.neckBone.attachChild(self.rightUpperShoulderBone)
        self.leftUpperShoulderBone.attachChild(self.leftShoulderBone)
        self.rightUpperShoulderBone.attachChild(self.rightShoulderBone)
        self.leftShoulderBone.attachChild(self.leftUpperArmBone)
        self.rightShoulderBone.attachChild(self.rightUpperArmBone)

        left_from_ctrl = self.isTrackingLeftArmFromController
        right_from_ctrl = self.isTrackingRightArmFromController
        self._assembledLeftArmFromController = left_from_ctrl
        self._assembledRightArmFromController = right_from_ctrl

        if left_from_ctrl:
            self.leftHandTrackerBone.attachChild(self.leftHandBone)
            self.leftHandBone.attachChild(self.leftLowerArmBone)
            self.leftLowerArmBone.attachChild(self.leftElbowTrackerBone)
        else:
            self.leftUpperArmBone.attachChild(self.leftLowerArmBone)
            self.leftUpperArmBone.attachChild(self.leftElbowTrackerBone)
            self.leftLowerArmBone.attachChild(self.leftHandBone)
            self.leftHandBone.attachChild(self.leftHandTrackerBone)

        if right_from_ctrl:
            self.rightHandTrackerBone.attachChild(self.rightHandBone)
            self.rightHandBone.attachChild(self.rightLowerArmBone)
            self.rightLowerArmBone.attachChild(self.rightElbowTrackerBone)
        else:
            self.rightUpperArmBone.attachChild(self.rightLowerArmBone)
            self.rightUpperArmBone.attachChild(self.rightElbowTrackerBone)
            self.rightLowerArmBone.attachChild(self.rightHandBone)
            self.rightHandBone.attachChild(self.rightHandTrackerBone)

        # Fingers
        self.leftHandBone.attachChild(self.leftThumbMetacarpalBone)
        self.leftThumbMetacarpalBone.attachChild(self.leftThumbProximalBone)
        self.leftThumbProximalBone.attachChild(self.leftThumbDistalBone)
        self.leftHandBone.attachChild(self.leftIndexProximalBone)
        self.leftIndexProximalBone.attachChild(self.leftIndexIntermediateBone)
        self.leftIndexIntermediateBone.attachChild(self.leftIndexDistalBone)
        self.leftHandBone.attachChild(self.leftMiddleProximalBone)
        self.leftMiddleProximalBone.attachChild(self.leftMiddleIntermediateBone)
        self.leftMiddleIntermediateBone.attachChild(self.leftMiddleDistalBone)
        self.leftHandBone.attachChild(self.leftRingProximalBone)
        self.leftRingProximalBone.attachChild(self.leftRingIntermediateBone)
        self.leftRingIntermediateBone.attachChild(self.leftRingDistalBone)
        self.leftHandBone.attachChild(self.leftLittleProximalBone)
        self.leftLittleProximalBone.attachChild(self.leftLittleIntermediateBone)
        self.leftLittleIntermediateBone.attachChild(self.leftLittleDistalBone)

        self.rightHandBone.attachChild(self.rightThumbMetacarpalBone)
        self.rightThumbMetacarpalBone.attachChild(self.rightThumbProximalBone)
        self.rightThumbProximalBone.attachChild(self.rightThumbDistalBone)
        self.rightHandBone.attachChild(self.rightIndexProximalBone)
        self.rightIndexProximalBone.attachChild(self.rightIndexIntermediateBone)
        self.rightIndexIntermediateBone.attachChild(self.rightIndexDistalBone)
        self.rightHandBone.attachChild(self.rightMiddleProximalBone)
        self.rightMiddleProximalBone.attachChild(self.rightMiddleIntermediateBone)
        self.rightMiddleIntermediateBone.attachChild(self.rightMiddleDistalBone)
        self.rightHandBone.attachChild(self.rightRingProximalBone)
        self.rightRingProximalBone.attachChild(self.rightRingIntermediateBone)
        self.rightRingIntermediateBone.attachChild(self.rightRingDistalBone)
        self.rightHandBone.attachChild(self.rightLittleProximalBone)
        self.rightLittleProximalBone.attachChild(self.rightLittleIntermediateBone)
        self.rightLittleIntermediateBone.attachChild(self.rightLittleDistalBone)

    # ------------------------------------------------------------------
    # Tracker assignment (HumanSkeleton.kt L418-581)
    # ------------------------------------------------------------------

    def setTrackersFromList(self, trackers: Sequence[Tracker]) -> None:
        TP = TrackerPosition
        self.headTracker = get_tracker_for_skeleton(trackers, TP.HEAD)
        self.neckTracker = get_tracker_for_skeleton(trackers, TP.NECK)

        self.upperChestTracker = get_tracker_for_skeleton(trackers, TP.UPPER_CHEST)
        self.chestTracker = get_tracker_for_skeleton(trackers, TP.CHEST)
        self.waistTracker = get_tracker_for_skeleton(trackers, TP.WAIST)
        self.hipTracker = get_tracker_for_skeleton(trackers, TP.HIP)

        self.leftUpperLegTracker = get_tracker_for_skeleton(trackers, TP.LEFT_UPPER_LEG)
        self.leftLowerLegTracker = get_tracker_for_skeleton(trackers, TP.LEFT_LOWER_LEG)
        self.leftFootTracker = get_tracker_for_skeleton(trackers, TP.LEFT_FOOT)
        self.rightUpperLegTracker = get_tracker_for_skeleton(trackers, TP.RIGHT_UPPER_LEG)
        self.rightLowerLegTracker = get_tracker_for_skeleton(trackers, TP.RIGHT_LOWER_LEG)
        self.rightFootTracker = get_tracker_for_skeleton(trackers, TP.RIGHT_FOOT)

        self.leftLowerArmTracker = get_tracker_for_skeleton(trackers, TP.LEFT_LOWER_ARM)
        self.rightLowerArmTracker = get_tracker_for_skeleton(trackers, TP.RIGHT_LOWER_ARM)
        self.leftUpperArmTracker = get_tracker_for_skeleton(trackers, TP.LEFT_UPPER_ARM)
        self.rightUpperArmTracker = get_tracker_for_skeleton(trackers, TP.RIGHT_UPPER_ARM)
        self.leftHandTracker = get_tracker_for_skeleton(trackers, TP.LEFT_HAND)
        self.rightHandTracker = get_tracker_for_skeleton(trackers, TP.RIGHT_HAND)
        self.leftShoulderTracker = get_tracker_for_skeleton(trackers, TP.LEFT_SHOULDER)
        self.rightShoulderTracker = get_tracker_for_skeleton(trackers, TP.RIGHT_SHOULDER)

        self.leftThumbMetacarpalTracker = get_tracker_for_skeleton(
            trackers, TP.LEFT_THUMB_METACARPAL
        )
        self.leftThumbProximalTracker = get_tracker_for_skeleton(
            trackers, TP.LEFT_THUMB_PROXIMAL
        )
        self.leftThumbDistalTracker = get_tracker_for_skeleton(trackers, TP.LEFT_THUMB_DISTAL)
        self.leftIndexProximalTracker = get_tracker_for_skeleton(
            trackers, TP.LEFT_INDEX_PROXIMAL
        )
        self.leftIndexIntermediateTracker = get_tracker_for_skeleton(
            trackers, TP.LEFT_INDEX_INTERMEDIATE
        )
        self.leftIndexDistalTracker = get_tracker_for_skeleton(trackers, TP.LEFT_INDEX_DISTAL)
        self.leftMiddleProximalTracker = get_tracker_for_skeleton(
            trackers, TP.LEFT_MIDDLE_PROXIMAL
        )
        self.leftMiddleIntermediateTracker = get_tracker_for_skeleton(
            trackers, TP.LEFT_MIDDLE_INTERMEDIATE
        )
        self.leftMiddleDistalTracker = get_tracker_for_skeleton(
            trackers, TP.LEFT_MIDDLE_DISTAL
        )
        self.leftRingProximalTracker = get_tracker_for_skeleton(
            trackers, TP.LEFT_RING_PROXIMAL
        )
        self.leftRingIntermediateTracker = get_tracker_for_skeleton(
            trackers, TP.LEFT_RING_INTERMEDIATE
        )
        self.leftRingDistalTracker = get_tracker_for_skeleton(trackers, TP.LEFT_RING_DISTAL)
        self.leftLittleProximalTracker = get_tracker_for_skeleton(
            trackers, TP.LEFT_LITTLE_PROXIMAL
        )
        self.leftLittleIntermediateTracker = get_tracker_for_skeleton(
            trackers, TP.LEFT_LITTLE_INTERMEDIATE
        )
        self.leftLittleDistalTracker = get_tracker_for_skeleton(
            trackers, TP.LEFT_LITTLE_DISTAL
        )
        self.rightThumbMetacarpalTracker = get_tracker_for_skeleton(
            trackers, TP.RIGHT_THUMB_METACARPAL
        )
        self.rightThumbProximalTracker = get_tracker_for_skeleton(
            trackers, TP.RIGHT_THUMB_PROXIMAL
        )
        self.rightThumbDistalTracker = get_tracker_for_skeleton(
            trackers, TP.RIGHT_THUMB_DISTAL
        )
        self.rightIndexProximalTracker = get_tracker_for_skeleton(
            trackers, TP.RIGHT_INDEX_PROXIMAL
        )
        self.rightIndexIntermediateTracker = get_tracker_for_skeleton(
            trackers, TP.RIGHT_INDEX_INTERMEDIATE
        )
        self.rightIndexDistalTracker = get_tracker_for_skeleton(
            trackers, TP.RIGHT_INDEX_DISTAL
        )
        self.rightMiddleProximalTracker = get_tracker_for_skeleton(
            trackers, TP.RIGHT_MIDDLE_PROXIMAL
        )
        self.rightMiddleIntermediateTracker = get_tracker_for_skeleton(
            trackers, TP.RIGHT_MIDDLE_INTERMEDIATE
        )
        self.rightMiddleDistalTracker = get_tracker_for_skeleton(
            trackers, TP.RIGHT_MIDDLE_DISTAL
        )
        self.rightRingProximalTracker = get_tracker_for_skeleton(
            trackers, TP.RIGHT_RING_PROXIMAL
        )
        self.rightRingIntermediateTracker = get_tracker_for_skeleton(
            trackers, TP.RIGHT_RING_INTERMEDIATE
        )
        self.rightRingDistalTracker = get_tracker_for_skeleton(trackers, TP.RIGHT_RING_DISTAL)
        self.rightLittleProximalTracker = get_tracker_for_skeleton(
            trackers, TP.RIGHT_LITTLE_PROXIMAL
        )
        self.rightLittleIntermediateTracker = get_tracker_for_skeleton(
            trackers, TP.RIGHT_LITTLE_INTERMEDIATE
        )
        self.rightLittleDistalTracker = get_tracker_for_skeleton(
            trackers, TP.RIGHT_LITTLE_DISTAL
        )

        self.hasSpineTracker = any(
            t is not None
            for t in (
                self.upperChestTracker,
                self.chestTracker,
                self.waistTracker,
                self.hipTracker,
            )
        )
        self.hasKneeTrackers = (
            self.leftUpperLegTracker is not None and self.rightUpperLegTracker is not None
        )
        self.hasLeftArmTracker = (
            self.leftLowerArmTracker is not None or self.leftUpperArmTracker is not None
        )
        self.hasRightArmTracker = (
            self.rightLowerArmTracker is not None or self.rightUpperArmTracker is not None
        )
        self.hasLeftFingerTracker = any(
            t is not None
            for t in (
                self.leftThumbMetacarpalTracker,
                self.leftThumbProximalTracker,
                self.leftThumbDistalTracker,
                self.leftIndexProximalTracker,
                self.leftIndexIntermediateTracker,
                self.leftIndexDistalTracker,
                self.leftMiddleProximalTracker,
                self.leftMiddleIntermediateTracker,
                self.leftMiddleDistalTracker,
                self.leftRingProximalTracker,
                self.leftRingIntermediateTracker,
                self.leftRingDistalTracker,
                self.leftLittleProximalTracker,
                self.leftLittleIntermediateTracker,
                self.leftLittleDistalTracker,
            )
        )
        self.hasRightFingerTracker = any(
            t is not None
            for t in (
                self.rightThumbMetacarpalTracker,
                self.rightThumbProximalTracker,
                self.rightThumbDistalTracker,
                self.rightIndexProximalTracker,
                self.rightIndexIntermediateTracker,
                self.rightIndexDistalTracker,
                self.rightMiddleProximalTracker,
                self.rightMiddleIntermediateTracker,
                self.rightMiddleDistalTracker,
                self.rightRingProximalTracker,
                self.rightRingIntermediateTracker,
                self.rightRingDistalTracker,
                self.rightLittleProximalTracker,
                self.rightLittleIntermediateTracker,
                self.rightLittleDistalTracker,
            )
        )

        self.assembleSkeletonArms(True)
        self.humanPoseManager.updateNodeOffsetsInSkeleton()
        if self.tapDetectionManager is not None and hasattr(
            self.tapDetectionManager, "refresh"
        ):
            self.tapDetectionManager.refresh()
        if self.userHeightCalibration is not None and hasattr(
            self.userHeightCalibration, "checkTrackers"
        ):
            self.userHeightCalibration.checkTrackers()
        if self.ikSolver is not None and hasattr(self.ikSolver, "buildChains"):
            self.ikSolver.buildChains(trackers)

        self._refresh_bone_tracker()
        self.trackerSkeleton = TrackerSkeleton(self)

    def setComputedTrackers(self, trackers: Sequence[Tracker]) -> None:
        for t in trackers:
            self._set_computed_tracker(t)

    def _set_computed_tracker(self, tracker: Tracker) -> None:
        pos = tracker.trackerPosition
        if pos == TrackerPosition.HEAD:
            self.computedHeadTracker = tracker
        elif pos == TrackerPosition.UPPER_CHEST:
            self.computedChestTracker = tracker
        elif pos == TrackerPosition.HIP:
            self.computedHipTracker = tracker
        elif pos == TrackerPosition.LEFT_UPPER_LEG:
            self.computedLeftKneeTracker = tracker
        elif pos == TrackerPosition.LEFT_FOOT:
            self.computedLeftFootTracker = tracker
        elif pos == TrackerPosition.RIGHT_UPPER_LEG:
            self.computedRightKneeTracker = tracker
        elif pos == TrackerPosition.RIGHT_FOOT:
            self.computedRightFootTracker = tracker
        elif pos == TrackerPosition.LEFT_UPPER_ARM:
            self.computedLeftElbowTracker = tracker
        elif pos == TrackerPosition.RIGHT_UPPER_ARM:
            self.computedRightElbowTracker = tracker
        elif pos == TrackerPosition.LEFT_HAND:
            self.computedLeftHandTracker = tracker
        elif pos == TrackerPosition.RIGHT_HAND:
            self.computedRightHandTracker = tracker

    def getComputedTracker(self, trackerRole: TrackerRole) -> Tracker:
        mapping = {
            TrackerRole.HEAD: self.computedHeadTracker,
            TrackerRole.CHEST: self.computedChestTracker,
            TrackerRole.WAIST: self.computedHipTracker,
            TrackerRole.LEFT_KNEE: self.computedLeftKneeTracker,
            TrackerRole.LEFT_FOOT: self.computedLeftFootTracker,
            TrackerRole.RIGHT_KNEE: self.computedRightKneeTracker,
            TrackerRole.RIGHT_FOOT: self.computedRightFootTracker,
            TrackerRole.LEFT_ELBOW: self.computedLeftElbowTracker,
            TrackerRole.RIGHT_ELBOW: self.computedRightElbowTracker,
            TrackerRole.LEFT_HAND: self.computedLeftHandTracker,
            TrackerRole.RIGHT_HAND: self.computedRightHandTracker,
        }
        tr = mapping.get(trackerRole)
        if tr is None:
            raise ValueError(
                f"Unsupported or unset computed tracker role in HumanSkeleton: {trackerRole}"
            )
        return tr

    def _refresh_bone_tracker(self) -> None:
        for bone in self.allHumanBones:
            bone.attachedTracker = self.getTrackerForBone(bone.boneType)

    # ------------------------------------------------------------------
    # Main pose update pipeline (HumanSkeleton.kt L588-650)
    # ------------------------------------------------------------------

    def updatePose(
        self, nowNs: Optional[int] = None, timePerFrameSec: float = 0.001
    ) -> None:
        t_ns = time.monotonic_ns() if nowNs is None else int(nowNs)

        if self.tapDetectionManager is not None:
            self.tapDetectionManager.update()
        if self.userHeightCalibration is not None:
            self.userHeightCalibration.tick()

        # 1. Per-slot SHARK-gated StayAligned (L592-614)
        stepStayAlignedForSkeleton(self, self.stayAligned, timePerFrameSec)

        # 2. SHARK preUpdatePose (L616)
        ik_mgr = self.ikHeadingManager
        if ik_mgr is not None:
            ik_mgr.preUpdatePose(t_ns)

        # 3. Stock FK updateTransforms (L618)
        self.updateTransforms()

        # 4. SHARK downstream yaw/mount/K9 + extended model recompute (L619-621)
        if (not self._pauseTracking) and ik_mgr is not None:
            ik_mgr.applyAutoHeadingDownstream(t_ns)

        # 5. Pre-Pass-1 snapshot & bone FK propagation (L622)
        self.updateBones()

        # 6. Pass-1 bone constraints (L623-627; hardcoded false per issue #1297)
        if self.enforceConstraints and (not self._pauseTracking):
            self.headBone.updateWithConstraints(False)

        if self.highRateRecorder is not None:
            self.highRateRecorder.capturePrePip()

        # 7. Spine IK + conditional Pass-2 constraints (L629-636)
        if (not self._pauseTracking) and ik_mgr is not None:
            ik_mgr.applySpineIk(t_ns)
            if self.enforceConstraints and ik_mgr.didSpineIkModifyBones():
                self.headBone.updateWithConstraints(False)

        # 8. Computed trackers (L637)
        self.updateComputedTrackers(now_ns=t_ns)

        # 9. Pause early-exit (L640-644)
        if self._pauseTracking:
            if self.highRateRecorder is not None:
                self.highRateRecorder.capturePostPose()
            if ik_mgr is not None:
                ik_mgr.postUpdatePose(t_ns)
            return

        # 10. Post-processing (L646-649)
        if self.legTweaks is not None:
            self.legTweaks.tweakLegs()
        if self.localizer is not None:
            self.localizer.update()
        if self.highRateRecorder is not None:
            self.highRateRecorder.capturePostPose()
        if ik_mgr is not None:
            ik_mgr.postUpdatePose(t_ns)

    # ------------------------------------------------------------------
    # Bone propagation & transforms (HumanSkeleton.kt L665-1156, 1572-2096)
    # ------------------------------------------------------------------

    def updateBones(self) -> None:
        # HumanSkeleton.kt L665-676
        if self.enforceConstraints:
            self._save_pre_constraint_arm_rotations()
            self._save_pre_constraint_spine_and_lower_body_rotations()
        else:
            self._preConstraintArmSavedMask = 0
            self._preConstraintSpineLowerSaved = False
        self.headBone.update()
        if self.isTrackingLeftArmFromController:
            self.leftHandTrackerBone.update()
        if self.isTrackingRightArmFromController:
            self.rightHandTrackerBone.update()

    def updateTransforms(self) -> None:
        # HumanSkeleton.kt L681-864
        self._preConstraintArmSavedMask = 0
        self._preConstraintSpineLowerSaved = False
        if (
            self._assembledLeftArmFromController != self.isTrackingLeftArmFromController
            or self._assembledRightArmFromController != self.isTrackingRightArmFromController
        ):
            self.assembleSkeletonArms(True)
            self._compute_dependent_arm_offsets()

        self._update_head_transforms()
        if self._pauseTracking:
            return

        self._update_spine_transforms()

        self._update_leg_transforms(
            self.leftUpperLegBone,
            self.leftKneeTrackerBone,
            self.leftLowerLegBone,
            self.leftFootBone,
            self.leftFootTrackerBone,
            self.leftUpperLegTracker,
            self.leftLowerLegTracker,
            self.leftFootTracker,
        )
        self._update_leg_transforms(
            self.rightUpperLegBone,
            self.rightKneeTrackerBone,
            self.rightLowerLegBone,
            self.rightFootBone,
            self.rightFootTrackerBone,
            self.rightUpperLegTracker,
            self.rightLowerLegTracker,
            self.rightFootTracker,
        )

        self._update_arm_transforms(
            self.isTrackingLeftArmFromController,
            self.leftUpperShoulderBone,
            self.leftShoulderBone,
            self.leftUpperArmBone,
            self.leftElbowTrackerBone,
            self.leftLowerArmBone,
            self.leftHandBone,
            self.leftHandTrackerBone,
            self.leftShoulderTracker,
            self.leftUpperArmTracker,
            self.leftLowerArmTracker,
            self.leftHandTracker,
        )
        self._update_arm_transforms(
            self.isTrackingRightArmFromController,
            self.rightUpperShoulderBone,
            self.rightShoulderBone,
            self.rightUpperArmBone,
            self.rightElbowTrackerBone,
            self.rightLowerArmBone,
            self.rightHandBone,
            self.rightHandTrackerBone,
            self.rightShoulderTracker,
            self.rightUpperArmTracker,
            self.rightLowerArmTracker,
            self.rightHandTracker,
        )

        l_hand_rot = self.leftHandTrackerBone.headNode.worldTransform.rotation
        if (
            self.leftThumbMetacarpalTracker is None
            and self.leftThumbProximalTracker is None
            and self.leftThumbDistalTracker is None
            and self.leftIndexProximalTracker is None
            and self.leftIndexIntermediateTracker is None
            and self.leftIndexDistalTracker is None
            and self.leftMiddleProximalTracker is None
            and self.leftMiddleIntermediateTracker is None
            and self.leftMiddleDistalTracker is None
            and self.leftRingProximalTracker is None
            and self.leftRingIntermediateTracker is None
            and self.leftRingDistalTracker is None
            and self.leftLittleProximalTracker is None
            and self.leftLittleIntermediateTracker is None
            and self.leftLittleDistalTracker is None
        ):
            for fb in self._leftFingerBones:
                if fb.rotationOffset is _Q_ID:
                    fb.headNode.localTransform.rotation = l_hand_rot
                else:
                    fb.setRotation(l_hand_rot)
        else:
            self._update_finger_transforms(
                l_hand_rot,
                self.leftThumbMetacarpalBone,
                self.leftThumbProximalBone,
                self.leftThumbDistalBone,
                self.leftThumbMetacarpalTracker,
                self.leftThumbProximalTracker,
                self.leftThumbDistalTracker,
            )
            self._update_finger_transforms(
                l_hand_rot,
                self.leftIndexProximalBone,
                self.leftIndexIntermediateBone,
                self.leftIndexDistalBone,
                self.leftIndexProximalTracker,
                self.leftIndexIntermediateTracker,
                self.leftIndexDistalTracker,
            )
            self._update_finger_transforms(
                l_hand_rot,
                self.leftMiddleProximalBone,
                self.leftMiddleIntermediateBone,
                self.leftMiddleDistalBone,
                self.leftMiddleProximalTracker,
                self.leftMiddleIntermediateTracker,
                self.leftMiddleDistalTracker,
            )
            self._update_finger_transforms(
                l_hand_rot,
                self.leftRingProximalBone,
                self.leftRingIntermediateBone,
                self.leftRingDistalBone,
                self.leftRingProximalTracker,
                self.leftRingIntermediateTracker,
                self.leftRingDistalTracker,
            )
            self._update_finger_transforms(
                l_hand_rot,
                self.leftLittleProximalBone,
                self.leftLittleIntermediateBone,
                self.leftLittleDistalBone,
                self.leftLittleProximalTracker,
                self.leftLittleIntermediateTracker,
                self.leftLittleDistalTracker,
            )

        r_hand_rot = self.rightHandTrackerBone.headNode.worldTransform.rotation
        if (
            self.rightThumbMetacarpalTracker is None
            and self.rightThumbProximalTracker is None
            and self.rightThumbDistalTracker is None
            and self.rightIndexProximalTracker is None
            and self.rightIndexIntermediateTracker is None
            and self.rightIndexDistalTracker is None
            and self.rightMiddleProximalTracker is None
            and self.rightMiddleIntermediateTracker is None
            and self.rightMiddleDistalTracker is None
            and self.rightRingProximalTracker is None
            and self.rightRingIntermediateTracker is None
            and self.rightRingDistalTracker is None
            and self.rightLittleProximalTracker is None
            and self.rightLittleIntermediateTracker is None
            and self.rightLittleDistalTracker is None
        ):
            for fb in self._rightFingerBones:
                if fb.rotationOffset is _Q_ID:
                    fb.headNode.localTransform.rotation = r_hand_rot
                else:
                    fb.setRotation(r_hand_rot)
        else:
            self._update_finger_transforms(
                r_hand_rot,
                self.rightThumbMetacarpalBone,
                self.rightThumbProximalBone,
                self.rightThumbDistalBone,
                self.rightThumbMetacarpalTracker,
                self.rightThumbProximalTracker,
                self.rightThumbDistalTracker,
            )
            self._update_finger_transforms(
                r_hand_rot,
                self.rightIndexProximalBone,
                self.rightIndexIntermediateBone,
                self.rightIndexDistalBone,
                self.rightIndexProximalTracker,
                self.rightIndexIntermediateTracker,
                self.rightIndexDistalTracker,
            )
            self._update_finger_transforms(
                r_hand_rot,
                self.rightMiddleProximalBone,
                self.rightMiddleIntermediateBone,
                self.rightMiddleDistalBone,
                self.rightMiddleProximalTracker,
                self.rightMiddleIntermediateTracker,
                self.rightMiddleDistalTracker,
            )
            self._update_finger_transforms(
                r_hand_rot,
                self.rightRingProximalBone,
                self.rightRingIntermediateBone,
                self.rightRingDistalBone,
                self.rightRingProximalTracker,
                self.rightRingIntermediateTracker,
                self.rightRingDistalTracker,
            )
            self._update_finger_transforms(
                r_hand_rot,
                self.rightLittleProximalBone,
                self.rightLittleIntermediateBone,
                self.rightLittleDistalBone,
                self.rightLittleProximalTracker,
                self.rightLittleIntermediateTracker,
                self.rightLittleDistalTracker,
            )

    def _update_head_transforms(self) -> None:
        # HumanSkeleton.kt L869-904
        head_rot = Quaternion.IDENTITY
        if self.headTracker is not None:
            if self.headTracker.hasPosition:
                self.headBone.setPosition(self.headTracker.position)
            head_rot = self.headTracker.getRotation()
            self.headBone.setRotation(head_rot)
            self.headTrackerBone.setRotation(head_rot)
            if self.neckTracker is not None:
                head_rot = self.neckTracker.getRotation()
            self.neckBone.setRotation(head_rot)
        else:
            localizer_enabled = bool(
                self.localizer is not None and self.localizer.getEnabled()
            )
            if not localizer_enabled:
                self.headBone.setPosition(Vector3.NULL)
            tr = get_first_available_tracker(
                self.neckTracker,
                self.upperChestTracker,
                self.chestTracker,
                self.waistTracker,
                self.hipTracker,
            )
            if tr is not None:
                head_rot = tr.getRotation()
            self.headBone.setRotation(head_rot)
            self.headTrackerBone.setRotation(head_rot)
            self.neckBone.setRotation(head_rot)

    def _update_spine_transforms(self) -> None:
        # HumanSkeleton.kt L909-957
        if self.hasSpineTracker:
            tr = get_first_available_tracker(
                self.upperChestTracker,
                self.chestTracker,
                self.waistTracker,
                self.hipTracker,
            )
            if tr is not None:
                q = tr.getRotation()
                self.upperChestBone.setRotation(q)
                self.chestTrackerBone.setRotation(q)

            tr = get_first_available_tracker(
                self.chestTracker,
                self.upperChestTracker,
                self.waistTracker,
                self.hipTracker,
            )
            if tr is not None:
                self.chestBone.setRotation(tr.getRotation())

            tr = get_first_available_tracker(
                self.waistTracker,
                self.chestTracker,
                self.hipTracker,
                self.upperChestTracker,
            )
            if tr is not None:
                self.waistBone.setRotation(tr.getRotation())

            # HIP -> WAIST RF-dropout fallback (HumanSkeleton.kt L928-936)
            if (
                self.hipTracker is not None
                and (not self.hipTracker.status.sendData)
                and self.waistTracker is not None
                and self.waistTracker.status.sendData
            ):
                active_hip = self.waistTracker
            else:
                active_hip = get_first_available_tracker(
                    self.hipTracker,
                    self.waistTracker,
                    self.chestTracker,
                    self.upperChestTracker,
                )
            if active_hip is not None:
                q = active_hip.getRotation()
                self.hipBone.setRotation(q)
                self.hipTrackerBone.setRotation(q)
        elif self.headTracker is not None:
            yaw_rot = self.neckBone.getGlobalRotation().project(Vector3.POS_Y).unit()
            self.upperChestBone.setRotation(yaw_rot)
            self.chestTrackerBone.setRotation(yaw_rot)
            self.chestBone.setRotation(yaw_rot)
            self.waistBone.setRotation(yaw_rot)
            self.hipBone.setRotation(yaw_rot)
            self.hipTrackerBone.setRotation(yaw_rot)

        self._apply_extended_spine_and_pelvis(
            qHipYaw=Quaternion.IDENTITY,
            qWaistYaw=Quaternion.IDENTITY,
            qChestYaw=Quaternion.IDENTITY,
            qLeftThighYaw=Quaternion.IDENTITY,
            qRightThighYaw=Quaternion.IDENTITY,
            fromPreAutoHeading=True,
        )

    @staticmethod
    def _resolve_tracker_rot_with_guards(
        tracker: Optional[Tracker],
        slot: int,
        qYaw: Quaternion,
        disturbanceFilter: Optional[object],
        onlineMounting: Optional[object] = None,
    ) -> Quaternion:
        # HumanSkeleton.kt L959-976
        q_mount = (
            onlineMounting.getMountQuat(slot)
            if onlineMounting is not None
            else Quaternion.IDENTITY
        )
        if disturbanceFilter is not None and disturbanceFilter.isSlotDamped(slot):
            q_est = disturbanceFilter.getEffectiveSlotQuat(slot)
            return q_est if q_mount == Quaternion.IDENTITY else (q_est * q_mount).unit()
        if tracker is None:
            return Quaternion.IDENTITY
        raw = tracker.getRotation()
        if q_mount != Quaternion.IDENTITY:
            raw = (raw * q_mount).unit()
        return raw if qYaw == Quaternion.IDENTITY else (qYaw * raw).unit()

    def _apply_extended_spine_and_pelvis(
        self,
        qHipYaw: Quaternion,
        qWaistYaw: Quaternion,
        qChestYaw: Quaternion,
        qLeftThighYaw: Quaternion,
        qRightThighYaw: Quaternion,
        fromPreAutoHeading: bool,
        disturbanceFilter: Optional[object] = None,
        onlineMounting: Optional[object] = None,
    ) -> None:
        # HumanSkeleton.kt L978-1097
        left_leg_rot = (
            self._resolve_tracker_rot_with_guards(
                self.leftUpperLegTracker, 3, qLeftThighYaw, disturbanceFilter, onlineMounting
            )
            if self.leftUpperLegTracker is not None
            else Quaternion.IDENTITY
        )
        right_leg_rot = (
            self._resolve_tracker_rot_with_guards(
                self.rightUpperLegTracker, 4, qRightThighYaw, disturbanceFilter, onlineMounting
            )
            if self.rightUpperLegTracker is not None
            else Quaternion.IDENTITY
        )

        hip_recomputed = False

        if self.extendedSpineModel and self.hasSpineTracker:
            if self.waistTracker is None:
                chest = get_first_available_tracker(
                    self.chestTracker, self.upperChestTracker
                )
                if chest is not None:
                    chest_rot = self._resolve_tracker_rot_with_guards(
                        chest, 2, qChestYaw, disturbanceFilter, onlineMounting
                    )
                    if self.hipTracker is not None:
                        hip_rot = self._resolve_tracker_rot_with_guards(
                            self.hipTracker, 0, qHipYaw, disturbanceFilter, onlineMounting
                        )
                        self.waistBone.setRotation(
                            chest_rot.interpR(hip_rot, self.waistFromChestHipAveraging)
                        )
                    elif self.hasKneeTrackers:
                        self.waistBone.setRotation(
                            chest_rot.interpR(
                                left_leg_rot.lerpR(right_leg_rot, 0.5),
                                self.waistFromChestLegsAveraging,
                            ).unit()
                        )

            if self.hipTracker is None and self.hasKneeTrackers:
                if self.waistTracker is not None:
                    w_slot = 1 if self.hipTracker is not None else 0
                    waist_rot = self._resolve_tracker_rot_with_guards(
                        self.waistTracker,
                        w_slot,
                        qWaistYaw,
                        disturbanceFilter,
                        onlineMounting,
                    )
                    waist_rot = waist_rot.interpR(
                        left_leg_rot.lerpR(right_leg_rot, 0.5),
                        self.hipFromWaistLegsAveraging,
                    ).unit()
                    self.hipBone.setRotation(waist_rot)
                    self.hipTrackerBone.setRotation(waist_rot)
                    hip_recomputed = True
                else:
                    chest = get_first_available_tracker(
                        self.chestTracker, self.upperChestTracker
                    )
                    if chest is not None:
                        chest_rot = self._resolve_tracker_rot_with_guards(
                            chest, 2, qChestYaw, disturbanceFilter, onlineMounting
                        )
                        chest_rot = chest_rot.interpR(
                            left_leg_rot.lerpR(right_leg_rot, 0.5),
                            self.hipFromChestLegsAveraging,
                        ).unit()
                        self.hipBone.setRotation(chest_rot)
                        self.hipTrackerBone.setRotation(chest_rot)
                        hip_recomputed = True

        if self.extendedPelvisModel and self.hasKneeTrackers and self.hipTracker is None:
            if fromPreAutoHeading or hip_recomputed or (not self.hasSpineTracker):
                if fromPreAutoHeading:
                    hip_rot = self.hipBone.getLocalRotation()
                else:
                    hip_rot = (
                        self.hipBone.getLocalRotation() * self.hipBone.rotationOffset.inv()
                    ).unit()
            else:
                base_tr = get_first_available_tracker(
                    self.waistTracker, self.chestTracker, self.upperChestTracker
                )
                if base_tr is not None:
                    is_waist = base_tr is self.waistTracker
                    base_yaw = qWaistYaw if is_waist else qChestYaw
                    base_slot = (1 if self.hipTracker is not None else 0) if is_waist else 2
                    hip_rot = self._resolve_tracker_rot_with_guards(
                        base_tr, base_slot, base_yaw, disturbanceFilter, onlineMounting
                    )
                else:
                    hip_rot = (
                        self.hipBone.getLocalRotation() * self.hipBone.rotationOffset.inv()
                    ).unit()

            ext_pelvis = self.extendedPelvisYawRoll(left_leg_rot, right_leg_rot, hip_rot)
            new_hip = hip_rot.interpR(
                ext_pelvis if ext_pelvis.lenSq() != 0.0 else Quaternion.IDENTITY,
                self.hipLegsAveraging,
            )
            self.hipBone.setRotation(new_hip)
            self.hipTrackerBone.setRotation(new_hip)
            hip_recomputed = True

        if fromPreAutoHeading or hip_recomputed:
            hip_local = self.hipBone.getLocalRotation()
            self.leftHipBone.setRotation(hip_local)
            self.rightHipBone.setRotation(hip_local)

    def _apply_extended_knee_leg(
        self,
        upperLegBone: Bone,
        kneeTrackerBone: Bone,
        upperLegTracker: Optional[Tracker],
        lowerLegTracker: Optional[Tracker],
        qUpperYaw: Quaternion,
        qLowerYaw: Quaternion,
        onlyIfRotated: bool = False,
        upperSlot: int = -1,
        lowerSlot: int = -1,
        disturbanceFilter: Optional[object] = None,
        onlineMounting: Optional[object] = None,
    ) -> None:
        # HumanSkeleton.kt L1099-1149
        if not self.extendedKneeModel:
            return
        upper_damped = bool(
            disturbanceFilter is not None and disturbanceFilter.isSlotDamped(upperSlot)
        )
        lower_damped = bool(
            disturbanceFilter is not None and disturbanceFilter.isSlotDamped(lowerSlot)
        )
        q_upper_mount = (
            onlineMounting.getMountQuat(upperSlot)
            if onlineMounting is not None
            else Quaternion.IDENTITY
        )
        q_lower_mount = (
            onlineMounting.getMountQuat(lowerSlot)
            if onlineMounting is not None
            else Quaternion.IDENTITY
        )
        if (
            onlyIfRotated
            and qUpperYaw == Quaternion.IDENTITY
            and qLowerYaw == Quaternion.IDENTITY
            and q_upper_mount == Quaternion.IDENTITY
            and q_lower_mount == Quaternion.IDENTITY
            and not upper_damped
            and not lower_damped
        ):
            return
        if upperLegTracker is None or lowerLegTracker is None:
            return

        if upper_damped and disturbanceFilter is not None:
            q_est = disturbanceFilter.getEffectiveSlotQuat(upperSlot)
            upper_rot = (
                q_est
                if q_upper_mount == Quaternion.IDENTITY
                else (q_est * q_upper_mount).unit()
            )
        else:
            upper_raw = upperLegTracker.getRotation()
            if q_upper_mount != Quaternion.IDENTITY:
                upper_raw = (upper_raw * q_upper_mount).unit()
            upper_rot = (
                upper_raw
                if qUpperYaw == Quaternion.IDENTITY
                else (qUpperYaw * upper_raw).unit()
            )

        if lower_damped and disturbanceFilter is not None:
            q_est = disturbanceFilter.getEffectiveSlotQuat(lowerSlot)
            lower_rot = (
                q_est
                if q_lower_mount == Quaternion.IDENTITY
                else (q_est * q_lower_mount).unit()
            )
        else:
            lower_raw = lowerLegTracker.getRotation()
            if q_lower_mount != Quaternion.IDENTITY:
                lower_raw = (lower_raw * q_lower_mount).unit()
            lower_rot = (
                lower_raw
                if qLowerYaw == Quaternion.IDENTITY
                else (qLowerYaw * lower_raw).unit()
            )

        ext_rot = self.extendedKneeYawRoll(upper_rot, lower_rot)
        upperLegBone.setRotation(upper_rot.interpR(ext_rot, self.kneeAnkleAveraging))
        kneeTrackerBone.setRotation(
            upper_rot.interpR(ext_rot, self.kneeTrackerAnkleAveraging)
        )

    def isExtendedKneeActiveForLeg(self, isLeft: bool) -> bool:
        # HumanSkeleton.kt L1151-1155
        if isLeft:
            return (
                self.extendedKneeModel
                and self.leftUpperLegTracker is not None
                and self.leftLowerLegTracker is not None
            )
        return (
            self.extendedKneeModel
            and self.rightUpperLegTracker is not None
            and self.rightLowerLegTracker is not None
        )

    def recomputeExtendedModelsPostAutoHeading(
        self,
        qHipYaw: Quaternion = Quaternion.IDENTITY,
        qWaistYaw: Quaternion = Quaternion.IDENTITY,
        qChestYaw: Quaternion = Quaternion.IDENTITY,
        qLeftThighYaw: Quaternion = Quaternion.IDENTITY,
        qRightThighYaw: Quaternion = Quaternion.IDENTITY,
        qLeftShinYaw: Quaternion = Quaternion.IDENTITY,
        qRightShinYaw: Quaternion = Quaternion.IDENTITY,
        disturbanceFilter: Optional[object] = None,
        onlineMounting: Optional[object] = None,
    ) -> None:
        # HumanSkeleton.kt L1157-1230
        if self._pauseTracking:
            return
        if self.hasSpineTracker and (self.extendedSpineModel or self.extendedPelvisModel):
            any_yaw = any(
                q != Quaternion.IDENTITY
                for q in (qHipYaw, qWaistYaw, qChestYaw, qLeftThighYaw, qRightThighYaw)
            )
            any_mount = onlineMounting is not None and any(
                onlineMounting.getMountQuat(s) != Quaternion.IDENTITY for s in range(5)
            )
            any_damped = disturbanceFilter is not None and any(
                disturbanceFilter.isSlotDamped(s) for s in range(5)
            )
            if any_yaw or any_mount or any_damped:
                self._apply_extended_spine_and_pelvis(
                    qHipYaw=qHipYaw,
                    qWaistYaw=qWaistYaw,
                    qChestYaw=qChestYaw,
                    qLeftThighYaw=qLeftThighYaw,
                    qRightThighYaw=qRightThighYaw,
                    fromPreAutoHeading=False,
                    disturbanceFilter=disturbanceFilter,
                    onlineMounting=onlineMounting,
                )

        self._apply_extended_knee_leg(
            self.leftUpperLegBone,
            self.leftKneeTrackerBone,
            self.leftUpperLegTracker,
            self.leftLowerLegTracker,
            qLeftThighYaw,
            qLeftShinYaw,
            onlyIfRotated=True,
            upperSlot=3,
            lowerSlot=5,
            disturbanceFilter=disturbanceFilter,
            onlineMounting=onlineMounting,
        )
        self._apply_extended_knee_leg(
            self.rightUpperLegBone,
            self.rightKneeTrackerBone,
            self.rightUpperLegTracker,
            self.rightLowerLegTracker,
            qRightThighYaw,
            qRightShinYaw,
            onlyIfRotated=True,
            upperSlot=4,
            lowerSlot=6,
            disturbanceFilter=disturbanceFilter,
            onlineMounting=onlineMounting,
        )

    @staticmethod
    def _has_non_identity_yaw(
        yawW7: np.ndarray, yawY7: np.ndarray, slot: int
    ) -> bool:
        return 0 <= slot < len(yawW7) and (yawW7[slot] != 1.0 or yawY7[slot] != 0.0)

    def _resolve_slot_wxyz(
        self,
        tracker: Tracker,
        slot: int,
        yawSlot: int,
        useAhYaw: bool,
        yawW7: np.ndarray,
        yawY7: np.ndarray,
        omMask: int,
        damped: bool,
        disturbanceFilter: Optional[object],
        out4: np.ndarray,
    ) -> None:
        # HumanSkeleton.kt L1234-1297
        if damped and disturbanceFilter is not None:
            disturbanceFilter.copyEffectiveSlotQuatWxyz(slot, out4)
            w = float(out4[0])
            x = float(out4[1])
            y = float(out4[2])
            z = float(out4[3])
        else:
            raw = tracker.getRotation()
            w, x, y, z = raw.w, raw.x, raw.y, raw.z

        if 0 <= slot < _NUM_OM_SLOTS and (omMask & (1 << slot)) != 0:
            mw = float(self._extOmW7[slot])
            my = float(self._extOmY7[slot])
            tw = w * mw - y * my
            tx = x * mw - z * my
            ty = y * mw + w * my
            tz = z * mw + x * my
            n2 = tw * tw + tx * tx + ty * ty + tz * tz
            inv = (1.0 / math.sqrt(n2)) if n2 > 1e-24 else 1.0
            w, x, y, z = tw * inv, tx * inv, ty * inv, tz * inv

        if (not damped) and useAhYaw and self._has_non_identity_yaw(yawW7, yawY7, yawSlot):
            yw = float(yawW7[yawSlot])
            yy = float(yawY7[yawSlot])
            tw = yw * w - yy * y
            tx = yw * x + yy * z
            ty = yw * y + yy * w
            tz = yw * z - yy * x
            n2 = tw * tw + tx * tx + ty * ty + tz * tz
            inv = (1.0 / math.sqrt(n2)) if n2 > 1e-24 else 1.0
            w, x, y, z = tw * inv, tx * inv, ty * inv, tz * inv

        out4[0] = w
        out4[1] = x
        out4[2] = y
        out4[3] = z

    def applyExtendedSpineAndPelvisPrimitive(
        self,
        useAhYaw: bool,
        yawW7: np.ndarray,
        yawY7: np.ndarray,
        omMask: int,
        disturbanceFilter: Optional[object],
    ) -> None:
        # HumanSkeleton.kt L1305-1501
        out4 = self._extHdQ4
        if self.leftUpperLegTracker is not None:
            self._resolve_slot_wxyz(
                self.leftUpperLegTracker,
                3,
                3,
                useAhYaw,
                yawW7,
                yawY7,
                omMask,
                bool(disturbanceFilter is not None and disturbanceFilter.isSlotDamped(3)),
                disturbanceFilter,
                out4,
            )
            left_leg_rot = Quaternion(
                float(out4[0]), float(out4[1]), float(out4[2]), float(out4[3])
            )
        else:
            left_leg_rot = Quaternion.IDENTITY

        if self.rightUpperLegTracker is not None:
            self._resolve_slot_wxyz(
                self.rightUpperLegTracker,
                4,
                4,
                useAhYaw,
                yawW7,
                yawY7,
                omMask,
                bool(disturbanceFilter is not None and disturbanceFilter.isSlotDamped(4)),
                disturbanceFilter,
                out4,
            )
            right_leg_rot = Quaternion(
                float(out4[0]), float(out4[1]), float(out4[2]), float(out4[3])
            )
        else:
            right_leg_rot = Quaternion.IDENTITY

        hip_recomputed = False

        if self.extendedSpineModel and self.hasSpineTracker:
            if self.waistTracker is None:
                chest = get_first_available_tracker(
                    self.chestTracker, self.upperChestTracker
                )
                if chest is not None:
                    self._resolve_slot_wxyz(
                        chest,
                        2,
                        2,
                        useAhYaw,
                        yawW7,
                        yawY7,
                        omMask,
                        bool(disturbanceFilter is not None and disturbanceFilter.isSlotDamped(2)),
                        disturbanceFilter,
                        out4,
                    )
                    chest_rot = Quaternion(
                        float(out4[0]), float(out4[1]), float(out4[2]), float(out4[3])
                    )
                    if self.hipTracker is not None:
                        self._resolve_slot_wxyz(
                            self.hipTracker,
                            0,
                            0,
                            useAhYaw,
                            yawW7,
                            yawY7,
                            omMask,
                            bool(
                                disturbanceFilter is not None and disturbanceFilter.isSlotDamped(0)
                            ),
                            disturbanceFilter,
                            out4,
                        )
                        hip_rot = Quaternion(
                            float(out4[0]), float(out4[1]), float(out4[2]), float(out4[3])
                        )
                        self.waistBone.setRotation(
                            chest_rot.interpR(hip_rot, self.waistFromChestHipAveraging)
                        )
                    elif self.hasKneeTrackers:
                        self.waistBone.setRotation(
                            chest_rot.interpR(
                                left_leg_rot.lerpR(right_leg_rot, 0.5),
                                self.waistFromChestLegsAveraging,
                            ).unit()
                        )

            if self.hipTracker is None and self.hasKneeTrackers:
                if self.waistTracker is not None:
                    w_slot = 1 if self.hipTracker is not None else 0
                    self._resolve_slot_wxyz(
                        self.waistTracker,
                        w_slot,
                        1,
                        useAhYaw,
                        yawW7,
                        yawY7,
                        omMask,
                        bool(
                            disturbanceFilter is not None and disturbanceFilter.isSlotDamped(w_slot)
                        ),
                        disturbanceFilter,
                        out4,
                    )
                    waist_rot = Quaternion(
                        float(out4[0]), float(out4[1]), float(out4[2]), float(out4[3])
                    )
                    waist_rot = waist_rot.interpR(
                        left_leg_rot.lerpR(right_leg_rot, 0.5),
                        self.hipFromWaistLegsAveraging,
                    ).unit()
                    self.hipBone.setRotation(waist_rot)
                    self.hipTrackerBone.setRotation(waist_rot)
                    hip_recomputed = True
                else:
                    chest = get_first_available_tracker(
                        self.chestTracker, self.upperChestTracker
                    )
                    if chest is not None:
                        self._resolve_slot_wxyz(
                            chest,
                            2,
                            2,
                            useAhYaw,
                            yawW7,
                            yawY7,
                            omMask,
                            bool(
                                disturbanceFilter is not None and disturbanceFilter.isSlotDamped(2)
                            ),
                            disturbanceFilter,
                            out4,
                        )
                        chest_rot = Quaternion(
                            float(out4[0]), float(out4[1]), float(out4[2]), float(out4[3])
                        )
                        chest_rot = chest_rot.interpR(
                            left_leg_rot.lerpR(right_leg_rot, 0.5),
                            self.hipFromChestLegsAveraging,
                        ).unit()
                        self.hipBone.setRotation(chest_rot)
                        self.hipTrackerBone.setRotation(chest_rot)
                        hip_recomputed = True

        if self.extendedPelvisModel and self.hasKneeTrackers and self.hipTracker is None:
            if hip_recomputed or (not self.hasSpineTracker):
                hip_rot = (
                    self.hipBone.getLocalRotation() * self.hipBone.rotationOffset.inv()
                ).unit()
            else:
                base_tr = get_first_available_tracker(
                    self.waistTracker, self.chestTracker, self.upperChestTracker
                )
                if base_tr is not None:
                    is_waist = base_tr is self.waistTracker
                    base_slot = (1 if self.hipTracker is not None else 0) if is_waist else 2
                    base_yaw_slot = 1 if is_waist else 2
                    self._resolve_slot_wxyz(
                        base_tr,
                        base_slot,
                        base_yaw_slot,
                        useAhYaw,
                        yawW7,
                        yawY7,
                        omMask,
                        bool(
                            disturbanceFilter is not None
                            and disturbanceFilter.isSlotDamped(base_slot)
                        ),
                        disturbanceFilter,
                        out4,
                    )
                    hip_rot = Quaternion(
                        float(out4[0]), float(out4[1]), float(out4[2]), float(out4[3])
                    )
                else:
                    hip_rot = (
                        self.hipBone.getLocalRotation() * self.hipBone.rotationOffset.inv()
                    ).unit()

            ext_pelvis = self.extendedPelvisYawRoll(left_leg_rot, right_leg_rot, hip_rot)
            new_hip = hip_rot.interpR(
                ext_pelvis if ext_pelvis.lenSq() != 0.0 else Quaternion.IDENTITY,
                self.hipLegsAveraging,
            )
            self.hipBone.setRotation(new_hip)
            self.hipTrackerBone.setRotation(new_hip)
            hip_recomputed = True

        if hip_recomputed:
            hip_local = self.hipBone.getLocalRotation()
            self.leftHipBone.setRotation(hip_local)
            self.rightHipBone.setRotation(hip_local)

    def _apply_extended_knee_leg_primitive(
        self,
        upperLegBone: Bone,
        kneeTrackerBone: Bone,
        upperLegTracker: Optional[Tracker],
        lowerLegTracker: Optional[Tracker],
        useAhYaw: bool,
        yawW7: np.ndarray,
        yawY7: np.ndarray,
        omMask: int,
        upperSlot: int,
        lowerSlot: int,
        disturbanceFilter: Optional[object],
    ) -> None:
        # HumanSkeleton.kt L1503-1564
        if not self.extendedKneeModel:
            return
        upper_damped = bool(
            disturbanceFilter is not None and disturbanceFilter.isSlotDamped(upperSlot)
        )
        lower_damped = bool(
            disturbanceFilter is not None and disturbanceFilter.isSlotDamped(lowerSlot)
        )
        has_upper_yaw = useAhYaw and self._has_non_identity_yaw(yawW7, yawY7, upperSlot)
        has_lower_yaw = useAhYaw and self._has_non_identity_yaw(yawW7, yawY7, lowerSlot)
        has_upper_mount = 0 <= upperSlot < _NUM_OM_SLOTS and (omMask & (1 << upperSlot)) != 0
        has_lower_mount = 0 <= lowerSlot < _NUM_OM_SLOTS and (omMask & (1 << lowerSlot)) != 0
        if not (
            has_upper_yaw
            or has_lower_yaw
            or has_upper_mount
            or has_lower_mount
            or upper_damped
            or lower_damped
        ):
            return
        if upperLegTracker is None or lowerLegTracker is None:
            return

        out4 = self._extHdQ4
        self._resolve_slot_wxyz(
            upperLegTracker,
            upperSlot,
            upperSlot,
            useAhYaw,
            yawW7,
            yawY7,
            omMask,
            upper_damped,
            disturbanceFilter,
            out4,
        )
        upper_rot = Quaternion(
            float(out4[0]), float(out4[1]), float(out4[2]), float(out4[3])
        )
        self._resolve_slot_wxyz(
            lowerLegTracker,
            lowerSlot,
            lowerSlot,
            useAhYaw,
            yawW7,
            yawY7,
            omMask,
            lower_damped,
            disturbanceFilter,
            out4,
        )
        lower_rot = Quaternion(
            float(out4[0]), float(out4[1]), float(out4[2]), float(out4[3])
        )
        ext_rot = self.extendedKneeYawRoll(upper_rot, lower_rot)
        upperLegBone.setRotation(upper_rot.interpR(ext_rot, self.kneeAnkleAveraging))
        kneeTrackerBone.setRotation(
            upper_rot.interpR(ext_rot, self.kneeTrackerAnkleAveraging)
        )

    def recomputeExtendedModelsPostAutoHeadingPrimitive(
        self,
        useAhYaw: bool,
        yawW7: np.ndarray,
        yawY7: np.ndarray,
        disturbanceFilter: Optional[object] = None,
        onlineMounting: Optional[object] = None,
    ) -> None:
        # HumanSkeleton.kt L1572-1638
        if self._pauseTracking:
            return
        om_mask = (
            int(onlineMounting.copyMountSinCos7(self._extOmW7, self._extOmY7))
            if onlineMounting is not None
            else 0
        )
        if (
            self.hasSpineTracker
            and (self.extendedSpineModel or self.extendedPelvisModel)
            and (self.waistTracker is None or self.hipTracker is None)
        ):
            any_yaw = useAhYaw and any(
                self._has_non_identity_yaw(yawW7, yawY7, s) for s in range(5)
            )
            any_mount = (om_mask & 0x1F) != 0
            any_damped = disturbanceFilter is not None and any(
                disturbanceFilter.isSlotDamped(s) for s in range(5)
            )
            if any_yaw or any_mount or any_damped:
                self.applyExtendedSpineAndPelvisPrimitive(
                    useAhYaw=useAhYaw,
                    yawW7=yawW7,
                    yawY7=yawY7,
                    omMask=om_mask,
                    disturbanceFilter=disturbanceFilter,
                )

        self._apply_extended_knee_leg_primitive(
            self.leftUpperLegBone,
            self.leftKneeTrackerBone,
            self.leftUpperLegTracker,
            self.leftLowerLegTracker,
            useAhYaw,
            yawW7,
            yawY7,
            om_mask,
            3,
            5,
            disturbanceFilter,
        )
        self._apply_extended_knee_leg_primitive(
            self.rightUpperLegBone,
            self.rightKneeTrackerBone,
            self.rightUpperLegTracker,
            self.rightLowerLegTracker,
            useAhYaw,
            yawW7,
            yawY7,
            om_mask,
            4,
            6,
            disturbanceFilter,
        )

    def _update_leg_transforms(
        self,
        upperLegBone: Bone,
        kneeTrackerBone: Bone,
        lowerLegBone: Bone,
        footBone: Bone,
        footTrackerBone: Bone,
        upperLegTracker: Optional[Tracker],
        lowerLegTracker: Optional[Tracker],
        footTracker: Optional[Tracker],
    ) -> None:
        # HumanSkeleton.kt L1643-1691
        if upperLegTracker is not None:
            leg_rot = upperLegTracker.getRotation()
        else:
            leg_rot = self.hipBone.getLocalRotation().project(Vector3.POS_Y).unit()
        upperLegBone.setRotation(leg_rot)
        kneeTrackerBone.setRotation(leg_rot)

        if lowerLegTracker is not None:
            leg_rot = lowerLegTracker.getRotation()
        else:
            leg_rot = leg_rot.project(Vector3.POS_Y).unit()
        lowerLegBone.setRotation(leg_rot)

        if footTracker is not None:
            leg_rot = footTracker.getRotation()
        footBone.setRotation(leg_rot)
        footTrackerBone.setRotation(leg_rot)

        self._apply_extended_knee_leg(
            upperLegBone,
            kneeTrackerBone,
            upperLegTracker,
            lowerLegTracker,
            Quaternion.IDENTITY,
            Quaternion.IDENTITY,
        )

    def _update_arm_transforms(
        self,
        isTrackingFromController: bool,
        upperShoulderBone: Bone,
        shoulderBone: Bone,
        upperArmBone: Bone,
        elbowTrackerBone: Bone,
        lowerArmBone: Bone,
        handBone: Bone,
        handTrackerBone: Bone,
        shoulderTracker: Optional[Tracker],
        upperArmTracker: Optional[Tracker],
        lowerArmTracker: Optional[Tracker],
        handTracker: Optional[Tracker],
    ) -> None:
        # HumanSkeleton.kt L1696-1759
        if isTrackingFromController:
            if handTracker is not None:
                handTrackerBone.setPosition(handTracker.position)
                q_hand = handTracker.getRotation()
                handTrackerBone.setRotation(q_hand)
                handBone.setRotation(q_hand)

            tr = get_first_available_tracker(lowerArmTracker, upperArmTracker)
            arm_rot = tr.getRotation() if tr is not None else Quaternion.IDENTITY
            lowerArmBone.setRotation(arm_rot)

            tr = get_first_available_tracker(upperArmTracker, lowerArmTracker)
            arm_rot = tr.getRotation() if tr is not None else Quaternion.IDENTITY
            elbowTrackerBone.setRotation(arm_rot)
        else:
            uch_local = self.upperChestBone.getLocalRotation()
            arm_rot = (
                shoulderTracker.getRotation() if shoulderTracker is not None else uch_local
            )
            upperShoulderBone.setRotation(uch_local)
            shoulderBone.setRotation(arm_rot)

            if upperArmTracker is not None or lowerArmTracker is not None:
                tr = get_first_available_tracker(upperArmTracker, lowerArmTracker)
                if tr is not None:
                    arm_rot = tr.getRotation()
                upperArmBone.setRotation(arm_rot)
                elbowTrackerBone.setRotation(arm_rot)

                tr = get_first_available_tracker(lowerArmTracker, upperArmTracker)
                if tr is not None:
                    arm_rot = tr.getRotation()
                lowerArmBone.setRotation(arm_rot)
            else:
                arm_rot = uch_local
                upperArmBone.setRotation(arm_rot)
                elbowTrackerBone.setRotation(arm_rot)
                lowerArmBone.setRotation(arm_rot)

            if handTracker is not None:
                arm_rot = handTracker.getRotation()
            handBone.setRotation(arm_rot)
            handTrackerBone.setRotation(arm_rot)

    # ------------------------------------------------------------------
    # Pre-Pass-1 constraint save/restore & upper-chest arm sync
    # (HumanSkeleton.kt L1761-1969)
    # ------------------------------------------------------------------

    def _store_pre_constraint_arm_rot(self, slot: int, bone: Bone) -> None:
        self._preConstraintArmLocalRots[slot] = bone.headNode.localTransform.rotation

    def _restore_pre_constraint_arm_rot(self, slot: int, bone: Bone) -> None:
        bone.headNode.localTransform.rotation = self._preConstraintArmLocalRots[slot]

    def _save_pre_constraint_arm_rotations(self) -> None:
        # HumanSkeleton.kt L1782-1815
        mask = 0
        buf = self._preConstraintArmLocalRots
        if not self.isTrackingLeftArmFromController:
            if self.leftShoulderTracker is not None:
                buf[0] = self.leftShoulderBone.headNode.localTransform.rotation
                mask |= 1 << 0
            if self.leftUpperArmTracker is not None or self.leftLowerArmTracker is not None:
                buf[1] = self.leftUpperArmBone.headNode.localTransform.rotation
                buf[2] = self.leftLowerArmBone.headNode.localTransform.rotation
                buf[3] = self.leftHandBone.headNode.localTransform.rotation
                mask |= (1 << 1) | (1 << 2) | (1 << 3)
            elif self.leftHandTracker is not None:
                buf[3] = self.leftHandBone.headNode.localTransform.rotation
                mask |= 1 << 3

        if not self.isTrackingRightArmFromController:
            if self.rightShoulderTracker is not None:
                buf[4] = self.rightShoulderBone.headNode.localTransform.rotation
                mask |= 1 << 4
            if self.rightUpperArmTracker is not None or self.rightLowerArmTracker is not None:
                buf[5] = self.rightUpperArmBone.headNode.localTransform.rotation
                buf[6] = self.rightLowerArmBone.headNode.localTransform.rotation
                buf[7] = self.rightHandBone.headNode.localTransform.rotation
                mask |= (1 << 5) | (1 << 6) | (1 << 7)
            elif self.rightHandTracker is not None:
                buf[7] = self.rightHandBone.headNode.localTransform.rotation
                mask |= 1 << 7

        self._preConstraintArmSavedMask = mask

    def _store_pre_constraint_spine_lower_rot(self, slot: int, bone: Bone) -> None:
        self._preConstraintSpineLowerLocalRots[slot] = bone.headNode.localTransform.rotation

    def _restore_pre_constraint_spine_lower_rot(self, slot: int, bone: Bone) -> None:
        bone.headNode.localTransform.rotation = self._preConstraintSpineLowerLocalRots[slot]

    def _save_pre_constraint_spine_and_lower_body_rotations(self) -> None:
        # HumanSkeleton.kt L1838-1852
        buf = self._preConstraintSpineLowerLocalRots
        buf[0] = self.upperChestBone.headNode.localTransform.rotation
        buf[1] = self.chestBone.headNode.localTransform.rotation
        buf[2] = self.waistBone.headNode.localTransform.rotation
        buf[3] = self.hipBone.headNode.localTransform.rotation
        buf[4] = self.leftHipBone.headNode.localTransform.rotation
        buf[5] = self.rightHipBone.headNode.localTransform.rotation
        buf[6] = self.leftUpperLegBone.headNode.localTransform.rotation
        buf[7] = self.rightUpperLegBone.headNode.localTransform.rotation
        buf[8] = self.leftLowerLegBone.headNode.localTransform.rotation
        buf[9] = self.rightLowerLegBone.headNode.localTransform.rotation
        buf[10] = self.leftFootBone.headNode.localTransform.rotation
        buf[11] = self.rightFootBone.headNode.localTransform.rotation
        self._preConstraintSpineLowerSaved = True

    def copyPreConstraintSpineRotOrCurrent(
        self, slot: int, bone: Bone, out: np.ndarray, outOff: int = 0
    ) -> None:
        # HumanSkeleton.kt L1854-1868
        if self.enforceConstraints and self._preConstraintSpineLowerSaved:
            q = self._preConstraintSpineLowerLocalRots[slot]
        else:
            q = bone.headNode.localTransform.rotation
        out[outOff] = q.w
        out[outOff + 1] = q.x
        out[outOff + 2] = q.y
        out[outOff + 3] = q.z

    def restorePreConstraintSpineRot(self, slot: int, bone: Bone) -> None:
        # HumanSkeleton.kt L1870-1873
        if (not self.enforceConstraints) or (not self._preConstraintSpineLowerSaved):
            return
        self._restore_pre_constraint_spine_lower_rot(slot, bone)

    def restorePreConstraintLowerBodyRotations(self) -> None:
        # HumanSkeleton.kt L1875-1887
        if (not self.enforceConstraints) or (not self._preConstraintSpineLowerSaved):
            return
        self._preConstraintSpineLowerSaved = False
        self._restore_pre_constraint_spine_lower_rot(3, self.hipBone)
        self._restore_pre_constraint_spine_lower_rot(4, self.leftHipBone)
        self._restore_pre_constraint_spine_lower_rot(5, self.rightHipBone)
        self._restore_pre_constraint_spine_lower_rot(6, self.leftUpperLegBone)
        self._restore_pre_constraint_spine_lower_rot(7, self.rightUpperLegBone)
        self._restore_pre_constraint_spine_lower_rot(8, self.leftLowerLegBone)
        self._restore_pre_constraint_spine_lower_rot(9, self.rightLowerLegBone)
        self._restore_pre_constraint_spine_lower_rot(10, self.leftFootBone)
        self._restore_pre_constraint_spine_lower_rot(11, self.rightFootBone)

    def syncUpperChestDerivedArmBonesFromUpperChest(
        self, restorePreConstraintArms: bool = False
    ) -> None:
        # HumanSkeleton.kt L1906-1969
        rot_off = self.upperChestBone.rotationOffset
        q_local = self.upperChestBone.getLocalRotation()
        if rot_off.w == 1.0 and rot_off.x == 0.0 and rot_off.y == 0.0 and rot_off.z == 0.0:
            q_uch = q_local
        else:
            q_uch = (q_local * rot_off.inv()).unit()

        if (
            restorePreConstraintArms
            and self.enforceConstraints
            and self._preConstraintArmSavedMask != 0
        ):
            restore_mask = self._preConstraintArmSavedMask
            self._preConstraintArmSavedMask = 0
        else:
            restore_mask = 0

        if not self.isTrackingLeftArmFromController:
            self.leftUpperShoulderBone.setRotation(q_uch)
            if self.leftShoulderTracker is None:
                self.leftShoulderBone.setRotation(q_uch)
            elif (restore_mask & (1 << 0)) != 0:
                self._restore_pre_constraint_arm_rot(0, self.leftShoulderBone)
            if self.leftUpperArmTracker is None and self.leftLowerArmTracker is None:
                self.leftUpperArmBone.setRotation(q_uch)
                self.leftElbowTrackerBone.setRotation(q_uch)
                self.leftLowerArmBone.setRotation(q_uch)
                if self.leftHandTracker is None:
                    self.leftHandBone.setRotation(q_uch)
                    self.leftHandTrackerBone.setRotation(q_uch)
                elif (restore_mask & (1 << 3)) != 0:
                    self._restore_pre_constraint_arm_rot(3, self.leftHandBone)
            else:
                if (restore_mask & (1 << 1)) != 0:
                    self._restore_pre_constraint_arm_rot(1, self.leftUpperArmBone)
                if (restore_mask & (1 << 2)) != 0:
                    self._restore_pre_constraint_arm_rot(2, self.leftLowerArmBone)
                if (restore_mask & (1 << 3)) != 0:
                    self._restore_pre_constraint_arm_rot(3, self.leftHandBone)

        if not self.isTrackingRightArmFromController:
            self.rightUpperShoulderBone.setRotation(q_uch)
            if self.rightShoulderTracker is None:
                self.rightShoulderBone.setRotation(q_uch)
            elif (restore_mask & (1 << 4)) != 0:
                self._restore_pre_constraint_arm_rot(4, self.rightShoulderBone)
            if self.rightUpperArmTracker is None and self.rightLowerArmTracker is None:
                self.rightUpperArmBone.setRotation(q_uch)
                self.rightElbowTrackerBone.setRotation(q_uch)
                self.rightLowerArmBone.setRotation(q_uch)
                if self.rightHandTracker is None:
                    self.rightHandBone.setRotation(q_uch)
                    self.rightHandTrackerBone.setRotation(q_uch)
                elif (restore_mask & (1 << 7)) != 0:
                    self._restore_pre_constraint_arm_rot(7, self.rightHandBone)
            else:
                if (restore_mask & (1 << 5)) != 0:
                    self._restore_pre_constraint_arm_rot(5, self.rightUpperArmBone)
                if (restore_mask & (1 << 6)) != 0:
                    self._restore_pre_constraint_arm_rot(6, self.rightLowerArmBone)
                if (restore_mask & (1 << 7)) != 0:
                    self._restore_pre_constraint_arm_rot(7, self.rightHandBone)

    # ------------------------------------------------------------------
    # Fingers, extended yaw-roll formulas, computed trackers
    # ------------------------------------------------------------------

    @staticmethod
    def _update_finger_transforms(
        handRotation: Quaternion,
        proximalBone: Bone,
        intermediateBone: Bone,
        distalBone: Bone,
        proximalTracker: Optional[Tracker],
        intermediateTracker: Optional[Tracker],
        distalTracker: Optional[Tracker],
    ) -> None:
        # HumanSkeleton.kt L1974-2033
        if distalTracker is None and intermediateTracker is None and proximalTracker is None:
            proximalBone.setRotation(handRotation)
            intermediateBone.setRotation(handRotation)
            distalBone.setRotation(handRotation)
            return

        if proximalTracker is not None:
            f_rot = (
                handRotation * proximalTracker.getRotation()
                if proximalTracker.trackerDataType
                in (TrackerDataType.FLEX_RESISTANCE, TrackerDataType.FLEX_ANGLE)
                else proximalTracker.getRotation()
            )
            proximalBone.setRotation(f_rot)
            if intermediateTracker is None:
                intermediateBone.setRotation(handRotation.interpQ(f_rot, 2.12))
            if distalTracker is None:
                distalBone.setRotation(handRotation.interpQ(f_rot, 3.03))

        if intermediateTracker is not None:
            f_rot = (
                handRotation * intermediateTracker.getRotation()
                if intermediateTracker.trackerDataType
                in (TrackerDataType.FLEX_RESISTANCE, TrackerDataType.FLEX_ANGLE)
                else intermediateTracker.getRotation()
            )
            if proximalTracker is None:
                proximalBone.setRotation(handRotation.interpQ(f_rot, 0.47))
            intermediateBone.setRotation(f_rot)
            if distalTracker is None:
                distalBone.setRotation(handRotation.interpQ(f_rot, 1.43))

        if distalTracker is not None:
            f_rot = (
                handRotation * distalTracker.getRotation()
                if distalTracker.trackerDataType
                in (TrackerDataType.FLEX_RESISTANCE, TrackerDataType.FLEX_ANGLE)
                else distalTracker.getRotation()
            )
            if proximalTracker is None and intermediateTracker is None:
                proximalBone.setRotation(handRotation.interpQ(f_rot, 0.33))
            if intermediateTracker is None:
                intermediateBone.setRotation(handRotation.interpQ(f_rot, 0.7))
            distalBone.setRotation(f_rot)

    @staticmethod
    def extendedKneeYawRoll(knee: Quaternion, ankle: Quaternion) -> Quaternion:
        # HumanSkeleton.kt L2043-2047 (scalarized, zero temp allocs)
        kw = knee.w
        kx = knee.x
        ky = knee.y
        kz = knee.z
        klsq = kw * kw + kx * kx + ky * ky + kz * kz
        if klsq == 0.0:
            return _Q_NULL
        ikw = kw / klsq
        ikx = -kx / klsq
        iky = -ky / klsq
        ikz = -kz / klsq
        aw = ankle.w
        ax = ankle.x
        ay = ankle.y
        az = ankle.z
        # r = knee.inv() * ankle
        rw = ikw * aw - ikx * ax - iky * ay - ikz * az
        rx = ikx * aw + ikw * ax - ikz * ay + iky * az
        ry = iky * aw + ikz * ax + ikw * ay - ikx * az
        rz = ikz * aw - iky * ax + ikx * ay + ikw * az
        # kr = knee * r
        krw = kw * rw - kx * rx - ky * ry - kz * rz
        krx = kx * rw + kw * rx - kz * ry + ky * rz
        kry = ky * rw + kz * rx + kw * ry - kx * rz
        krz = kz * rw - ky * rx + kx * ry + kw * rz
        # c = (rw, -rx, 0, 0); out = (kr * c).unit()
        cx = -rx
        ow = krw * rw - krx * cx
        ox = krx * rw + krw * cx
        oy = kry * rw + krz * cx
        oz = krz * rw - kry * cx
        m = _sqrt(ow * ow + ox * ox + oy * oy + oz * oz)
        if m == 0.0:
            return _Q_NULL
        im = 1.0 / m
        return _mk_quat(ow * im, ox * im, oy * im, oz * im)

    @staticmethod
    def extendedPelvisYawRoll(
        leftKnee: Quaternion, rightKnee: Quaternion, hip: Quaternion
    ) -> Quaternion:
        # HumanSkeleton.kt L2058-2070 (scalarized, zero temp allocs)
        lw, lx, ly, lz = leftKnee.w, leftKnee.x, leftKnee.y, leftKnee.z
        rw0, rx0, ry0, rz0 = rightKnee.w, rightKnee.x, rightKnee.y, rightKnee.z
        if (rw0 * lw + rx0 * lx + ry0 * ly + rz0 * lz) < 0.0:
            aw, ax, ay, az = lw - rw0, lx - rx0, ly - ry0, lz - rz0
        else:
            aw, ax, ay, az = lw + rw0, lx + rx0, ly + ry0, lz + rz0
        hw, hx, hy, hz = hip.w, hip.x, hip.y, hip.z
        hlsq = hw * hw + hx * hx + hy * hy + hz * hz
        if hlsq == 0.0:
            return _Q_NULL
        ihw = hw / hlsq
        ihx = -hx / hlsq
        ihy = -hy / hlsq
        ihz = -hz / hlsq
        rw = ihw * aw - ihx * ax - ihy * ay - ihz * az
        rx = ihx * aw + ihw * ax - ihz * ay + ihy * az
        ry = ihy * aw + ihz * ax + ihw * ay - ihx * az
        rz = ihz * aw - ihy * ax + ihx * ay + ihw * az
        hrw = hw * rw - hx * rx - hy * ry - hz * rz
        hrx = hx * rw + hw * rx - hz * ry + hy * rz
        hry = hy * rw + hz * rx + hw * ry - hx * rz
        hrz = hz * rw - hy * rx + hx * ry + hw * rz
        cx = -rx
        ow = hrw * rw - hrx * cx
        ox = hrx * rw + hrw * cx
        oy = hry * rw + hrz * cx
        oz = hrz * rw - hry * cx
        m = _sqrt(ow * ow + ox * ox + oy * oy + oz * oz)
        if m == 0.0:
            return _Q_NULL
        im = 1.0 / m
        return _mk_quat(ow * im, ox * im, oy * im, oz * im)

    def updateComputedTrackers(self, now_ns: Optional[int] = None) -> None:
        # HumanSkeleton.kt L2073-2096
        self._preConstraintArmSavedMask = 0
        self._preConstraintSpineLowerSaved = False
        t_ns = _monotonic_ns() if now_ns is None else now_ns
        self._update_computed_tracker(self.computedHeadTracker, self.headTrackerBone, t_ns)
        self._update_computed_tracker(self.computedChestTracker, self.chestTrackerBone, t_ns)
        self._update_computed_tracker(self.computedHipTracker, self.hipTrackerBone, t_ns)
        self._update_computed_tracker(
            self.computedLeftKneeTracker, self.leftKneeTrackerBone, t_ns
        )
        self._update_computed_tracker(
            self.computedRightKneeTracker, self.rightKneeTrackerBone, t_ns
        )
        self._update_computed_tracker(
            self.computedLeftFootTracker, self.leftFootTrackerBone, t_ns
        )
        self._update_computed_tracker(
            self.computedRightFootTracker, self.rightFootTrackerBone, t_ns
        )
        self._update_computed_tracker(
            self.computedLeftElbowTracker, self.leftElbowTrackerBone, t_ns
        )
        self._update_computed_tracker(
            self.computedRightElbowTracker, self.rightElbowTrackerBone, t_ns
        )
        self._update_computed_tracker(
            self.computedLeftHandTracker, self.leftHandTrackerBone, t_ns
        )
        self._update_computed_tracker(
            self.computedRightHandTracker, self.rightHandTrackerBone, t_ns
        )

    @staticmethod
    def _update_computed_tracker(
        computedTracker: Optional[Tracker],
        trackerBone: Bone,
        now_ns: Optional[int] = None,
    ) -> None:
        if computedTracker is None:
            return
        computedTracker.position = trackerBone.tailNode.worldTransform.translation
        grot = trackerBone.headNode.worldTransform.rotation
        ro = trackerBone.rotationOffset
        if ro is _Q_ID or (ro.w == 1.0 and ro.x == 0.0 and ro.y == 0.0 and ro.z == 0.0):
            computedTracker._rotation = grot
        else:
            computedTracker._rotation = grot * ro.inv()
        computedTracker.dataTick(now_ns=now_ns)
        computedTracker.updateDerivedVelocity(now_ns=now_ns)

    # ------------------------------------------------------------------
    # Config updates (HumanSkeleton.kt L2099-2188)
    # ------------------------------------------------------------------

    def updateToggleState(
        self, configToggle: SkeletonConfigToggles, newValue: bool
    ) -> None:
        T = SkeletonConfigToggles
        if configToggle == T.EXTENDED_SPINE_MODEL:
            self.extendedSpineModel = newValue
        elif configToggle == T.EXTENDED_PELVIS_MODEL:
            self.extendedPelvisModel = newValue
        elif configToggle == T.EXTENDED_KNEE_MODEL:
            self.extendedKneeModel = newValue
        elif configToggle == T.FORCE_ARMS_FROM_HMD:
            self.forceArmsFromHMD = newValue
            self.assembleSkeletonArms(True)
            self._compute_dependent_arm_offsets()
        elif configToggle == T.SKATING_CORRECTION:
            if self.legTweaks is not None:
                self.legTweaks.setSkatingCorrectionEnabled(newValue)
        elif configToggle == T.FLOOR_CLIP:
            if self.legTweaks is not None:
                self.legTweaks.setFloorClipEnabled(newValue)
        elif configToggle == T.TOE_SNAP:
            if self.legTweaks is not None:
                self.legTweaks.toeSnapEnabled = newValue
        elif configToggle == T.FOOT_PLANT:
            if self.legTweaks is not None:
                self.legTweaks.footPlantEnabled = newValue
        elif configToggle == T.SELF_LOCALIZATION:
            if self.localizer is not None:
                self.localizer.setEnabled(newValue)
        elif configToggle == T.USE_POSITION:
            if self.ikSolver is not None:
                self.ikSolver.enabled = newValue
        elif configToggle == T.ENFORCE_CONSTRAINTS:
            self.enforceConstraints = newValue
        elif configToggle == T.CORRECT_CONSTRAINTS:
            self.correctConstraints = newValue

    def updateValueState(
        self, configValue: SkeletonConfigValues, newValue: float
    ) -> None:
        V = SkeletonConfigValues
        val = float(newValue)
        if configValue == V.WAIST_FROM_CHEST_HIP_AVERAGING:
            self.waistFromChestHipAveraging = val
        elif configValue == V.WAIST_FROM_CHEST_LEGS_AVERAGING:
            self.waistFromChestLegsAveraging = val
        elif configValue == V.HIP_FROM_CHEST_LEGS_AVERAGING:
            self.hipFromChestLegsAveraging = val
        elif configValue == V.HIP_FROM_WAIST_LEGS_AVERAGING:
            self.hipFromWaistLegsAveraging = val
        elif configValue == V.HIP_LEGS_AVERAGING:
            self.hipLegsAveraging = val
        elif configValue == V.KNEE_TRACKER_ANKLE_AVERAGING:
            self.kneeTrackerAnkleAveraging = val
        elif configValue == V.KNEE_ANKLE_AVERAGING:
            self.kneeAnkleAveraging = val

    def updateNodeOffset(self, boneType: BoneType, offset: Vector3) -> None:
        # HumanSkeleton.kt L2145-2181
        trans_offset = offset

        if boneType in (BoneType.HEAD, BoneType.NECK) and (
            self.headTracker is None
            or not (self.headTracker.hasPosition and self.headTracker.hasRotation)
        ):
            trans_offset = Vector3.NULL

        if (
            boneType in (BoneType.LEFT_LOWER_ARM, BoneType.LEFT_HAND)
            and self.isTrackingLeftArmFromController
        ) or (
            boneType in (BoneType.RIGHT_LOWER_ARM, BoneType.RIGHT_HAND)
            and self.isTrackingRightArmFromController
        ):
            trans_offset = -trans_offset

        length = trans_offset.len()
        if length > 0.0:
            if trans_offset.unit().y == 1.0:
                rot_offset = Quaternion.I
            else:
                rot_offset = Quaternion.fromTo(Vector3.NEG_Y, trans_offset)
        else:
            rot_offset = Quaternion.IDENTITY

        bone = self.getBone(boneType)
        bone.length = length
        bone.rotationOffset = rot_offset

    def _compute_dependent_arm_offsets(self) -> None:
        self.humanPoseManager.computeNodeOffset(BoneType.LEFT_LOWER_ARM)
        self.humanPoseManager.computeNodeOffset(BoneType.RIGHT_LOWER_ARM)
        self.humanPoseManager.computeNodeOffset(BoneType.LEFT_HAND)
        self.humanPoseManager.computeNodeOffset(BoneType.RIGHT_HAND)

    # ------------------------------------------------------------------
    # Bone / Tracker lookups & properties (HumanSkeleton.kt L2190-2468)
    # ------------------------------------------------------------------

    def getBone(self, bone: BoneType) -> Bone:
        return self._bonesByType[bone]

    def getTrackerForBone(self, bone: Optional[BoneType]) -> Optional[Tracker]:
        if bone is None:
            return None
        B = BoneType
        mapping = {
            B.HEAD: self.headTracker,
            B.NECK: self.neckTracker,
            B.UPPER_CHEST: self.upperChestTracker,
            B.CHEST: self.chestTracker,
            B.WAIST: self.waistTracker,
            B.HIP: self.hipTracker,
            B.LEFT_UPPER_LEG: self.leftUpperLegTracker,
            B.RIGHT_UPPER_LEG: self.rightUpperLegTracker,
            B.LEFT_LOWER_LEG: self.leftLowerLegTracker,
            B.RIGHT_LOWER_LEG: self.rightLowerLegTracker,
            B.LEFT_FOOT: self.leftFootTracker,
            B.RIGHT_FOOT: self.rightFootTracker,
            B.LEFT_SHOULDER: self.leftShoulderTracker,
            B.RIGHT_SHOULDER: self.rightShoulderTracker,
            B.LEFT_UPPER_ARM: self.leftUpperArmTracker,
            B.RIGHT_UPPER_ARM: self.rightUpperArmTracker,
            B.LEFT_LOWER_ARM: self.leftLowerArmTracker,
            B.RIGHT_LOWER_ARM: self.rightLowerArmTracker,
            B.LEFT_HAND: self.leftHandTracker,
            B.RIGHT_HAND: self.rightHandTracker,
        }
        return mapping.get(bone)

    @property
    def allHumanBones(self) -> tuple[Bone, ...]:
        return (
            self.headBone,
            self.neckBone,
            self.upperChestBone,
            self.chestBone,
            self.waistBone,
            self.hipBone,
            self.leftHipBone,
            self.rightHipBone,
            self.leftUpperLegBone,
            self.rightUpperLegBone,
            self.leftLowerLegBone,
            self.rightLowerLegBone,
            self.leftFootBone,
            self.rightFootBone,
            self.leftUpperShoulderBone,
            self.rightUpperShoulderBone,
            self.leftShoulderBone,
            self.rightShoulderBone,
            self.leftUpperArmBone,
            self.rightUpperArmBone,
            self.leftLowerArmBone,
            self.rightLowerArmBone,
            self.leftHandBone,
            self.rightHandBone,
            self.leftThumbMetacarpalBone,
            self.leftThumbProximalBone,
            self.leftThumbDistalBone,
            self.leftIndexProximalBone,
            self.leftIndexIntermediateBone,
            self.leftIndexDistalBone,
            self.leftMiddleProximalBone,
            self.leftMiddleIntermediateBone,
            self.leftMiddleDistalBone,
            self.leftRingProximalBone,
            self.leftRingIntermediateBone,
            self.leftRingDistalBone,
            self.leftLittleProximalBone,
            self.leftLittleIntermediateBone,
            self.leftLittleDistalBone,
            self.rightThumbMetacarpalBone,
            self.rightThumbProximalBone,
            self.rightThumbDistalBone,
            self.rightIndexProximalBone,
            self.rightIndexIntermediateBone,
            self.rightIndexDistalBone,
            self.rightMiddleProximalBone,
            self.rightMiddleIntermediateBone,
            self.rightMiddleDistalBone,
            self.rightRingProximalBone,
            self.rightRingIntermediateBone,
            self.rightRingDistalBone,
            self.rightLittleProximalBone,
            self.rightLittleIntermediateBone,
            self.rightLittleDistalBone,
        )

    @property
    def allArmBones(self) -> tuple[Bone, ...]:
        return (
            self.leftUpperShoulderBone,
            self.rightUpperShoulderBone,
            self.leftShoulderBone,
            self.rightShoulderBone,
            self.leftUpperArmBone,
            self.rightUpperArmBone,
            self.leftElbowTrackerBone,
            self.rightElbowTrackerBone,
            self.leftLowerArmBone,
            self.rightLowerArmBone,
            self.leftHandBone,
            self.rightHandBone,
            self.leftHandTrackerBone,
            self.rightHandTrackerBone,
            self.leftThumbMetacarpalBone,
            self.leftThumbProximalBone,
            self.leftThumbDistalBone,
            self.leftIndexProximalBone,
            self.leftIndexIntermediateBone,
            self.leftIndexDistalBone,
            self.leftMiddleProximalBone,
            self.leftMiddleIntermediateBone,
            self.leftMiddleDistalBone,
            self.leftRingProximalBone,
            self.leftRingIntermediateBone,
            self.leftRingDistalBone,
            self.leftLittleProximalBone,
            self.leftLittleIntermediateBone,
            self.leftLittleDistalBone,
            self.rightThumbMetacarpalBone,
            self.rightThumbProximalBone,
            self.rightThumbDistalBone,
            self.rightIndexProximalBone,
            self.rightIndexIntermediateBone,
            self.rightIndexDistalBone,
            self.rightMiddleProximalBone,
            self.rightMiddleIntermediateBone,
            self.rightMiddleDistalBone,
            self.rightRingProximalBone,
            self.rightRingIntermediateBone,
            self.rightRingDistalBone,
            self.rightLittleProximalBone,
            self.rightLittleIntermediateBone,
            self.rightLittleDistalBone,
        )

    @property
    def hmdHeight(self) -> float:
        return self.headTracker.position.y if self.headTracker is not None else 0.0

    @property
    def isTrackingLeftArmFromController(self) -> bool:
        return (
            self.leftHandTracker is not None
            and self.leftHandTracker.hasPosition
            and self.leftHandTracker.status.sendData
            and not self.forceArmsFromHMD
        )

    @property
    def isTrackingRightArmFromController(self) -> bool:
        return (
            self.rightHandTracker is not None
            and self.rightHandTracker.hasPosition
            and self.rightHandTracker.status.sendData
            and not self.forceArmsFromHMD
        )

    @property
    def trackersToReset(self) -> tuple[Optional[Tracker], ...]:
        return (
            self.neckTracker,
            self.upperChestTracker,
            self.chestTracker,
            self.waistTracker,
            self.hipTracker,
            self.leftUpperLegTracker,
            self.leftLowerLegTracker,
            self.leftFootTracker,
            self.rightUpperLegTracker,
            self.rightLowerLegTracker,
            self.rightFootTracker,
            self.leftLowerArmTracker,
            self.rightLowerArmTracker,
            self.leftUpperArmTracker,
            self.rightUpperArmTracker,
            self.leftHandTracker,
            self.rightHandTracker,
            self.leftShoulderTracker,
            self.rightShoulderTracker,
            self.leftThumbMetacarpalTracker,
            self.leftThumbProximalTracker,
            self.leftThumbDistalTracker,
            self.leftIndexProximalTracker,
            self.leftIndexIntermediateTracker,
            self.leftIndexDistalTracker,
            self.leftMiddleProximalTracker,
            self.leftMiddleIntermediateTracker,
            self.leftMiddleDistalTracker,
            self.leftRingProximalTracker,
            self.leftRingIntermediateTracker,
            self.leftRingDistalTracker,
            self.leftLittleProximalTracker,
            self.leftLittleIntermediateTracker,
            self.leftLittleDistalTracker,
            self.rightThumbMetacarpalTracker,
            self.rightThumbProximalTracker,
            self.rightThumbDistalTracker,
            self.rightIndexProximalTracker,
            self.rightIndexIntermediateTracker,
            self.rightIndexDistalTracker,
            self.rightMiddleProximalTracker,
            self.rightMiddleIntermediateTracker,
            self.rightMiddleDistalTracker,
            self.rightRingProximalTracker,
            self.rightRingIntermediateTracker,
            self.rightRingDistalTracker,
            self.rightLittleProximalTracker,
            self.rightLittleIntermediateTracker,
            self.rightLittleDistalTracker,
        )

    # ------------------------------------------------------------------
    # Resets & pause controls (HumanSkeleton.kt L2470-2746)
    # ------------------------------------------------------------------

    def resetTrackersFull(
        self,
        resetSourceName: Optional[str] = None,
        bodyParts: Sequence[int] = (),
        now_ms: Optional[int] = None,
    ) -> None:
        # HumanSkeleton.kt L2471-2502
        ref_rot = Quaternion.IDENTITY
        if self.headTracker is not None:
            if (not bodyParts) or (int(BodyPart.HEAD) in bodyParts):
                self.headTracker.resetsHandler.resetFull(ref_rot, now_ms=now_ms)
            ref_rot = self.headTracker.getRotation()

        for tracker in self.trackersToReset:
            if (
                tracker is not None
                and tracker.status.sendData
                and (tracker.allowReset or tracker.isHmd)
                and (
                    (not bodyParts)
                    or (
                        tracker.trackerPosition is not None
                        and tracker.trackerPosition.bodyPart in bodyParts
                    )
                )
            ):
                tracker.resetsHandler.resetFull(ref_rot, now_ms=now_ms)

        localizer_enabled = bool(
            self.localizer is not None and self.localizer.getEnabled()
        )
        if (not localizer_enabled) and self.legTweaks is not None:
            self.legTweaks.resetFloorLevel()
        if self.ikHeadingManager is not None:
            self.ikHeadingManager.onFullReset()
        if self.highRateRecorder is not None:
            self.highRateRecorder.onResetEvent("full", resetSourceName)
        if self.legTweaks is not None:
            self.legTweaks.resetBuffer()
        if self.localizer is not None:
            self.localizer.reset()
        if self.ikSolver is not None:
            self.ikSolver.resetOffsets()

    def resetTrackersYaw(
        self,
        resetSourceName: Optional[str] = None,
        bodyParts: Sequence[int] = TrackerUtils.allBodyPartsButFingers,
        now_ms: Optional[int] = None,
    ) -> None:
        # HumanSkeleton.kt L2506-2528
        ref_rot = Quaternion.IDENTITY
        if self.headTracker is not None:
            if (not bodyParts) or (int(BodyPart.HEAD) in bodyParts):
                if self.headTracker.allowReset and (not self.headTracker.isComputed):
                    self.headTracker.resetsHandler.resetYaw(ref_rot, now_ms=now_ms)
            ref_rot = self.headTracker.getRotation()

        for tracker in self.trackersToReset:
            if (
                tracker is not None
                and tracker.status.sendData
                and tracker.allowReset
                and (
                    (not bodyParts)
                    or (
                        tracker.trackerPosition is not None
                        and tracker.trackerPosition.bodyPart in bodyParts
                    )
                )
            ):
                tracker.resetsHandler.resetYaw(ref_rot, now_ms=now_ms)

        if self.ikHeadingManager is not None:
            self.ikHeadingManager.onYawReset()
        if self.highRateRecorder is not None:
            self.highRateRecorder.onResetEvent("yaw", resetSourceName)
        if self.legTweaks is not None:
            self.legTweaks.resetBuffer()

    def resetTrackersMounting(
        self,
        resetSourceName: Optional[str] = None,
        bodyParts: Sequence[int] = (),
        now_ms: Optional[int] = None,
    ) -> None:
        # HumanSkeleton.kt L2536-2600
        ref_rot = Quaternion.IDENTITY
        if self.headTracker is not None:
            if (not bodyParts) or (int(BodyPart.HEAD) in bodyParts):
                if self.headTracker.allowMounting or (
                    self.headTracker.isComputed
                    and (not self.headTracker.isHmd)
                    and self.headTracker.trackerPosition != TrackerPosition.HEAD
                ):
                    self.headTracker.resetsHandler.resetMounting(ref_rot, now_ms=now_ms)
            ref_rot = self.headTracker.getRotation()

        any_shark_mounted = False
        for tracker in self.trackersToReset:
            bp = (
                tracker.trackerPosition.bodyPart
                if (tracker is not None and tracker.trackerPosition is not None)
                else None
            )
            if (
                tracker is not None
                and tracker.status.sendData
                and tracker.allowMounting
                and ((not bodyParts) or (bp in bodyParts))
            ):
                tracker.resetsHandler.resetMounting(ref_rot, now_ms=now_ms)
                if bp is not None and self._is_shark_body_part(bp):
                    any_shark_mounted = True

        if any_shark_mounted and self.ikHeadingManager is not None:
            self.ikHeadingManager.onMountingReset(yawResetIncluded=False)
        if self.highRateRecorder is not None:
            self.highRateRecorder.onResetEvent("mounting", resetSourceName)
        if self.legTweaks is not None:
            self.legTweaks.resetBuffer()
        if self.localizer is not None:
            self.localizer.reset()

    @staticmethod
    def _is_shark_body_part(bodyPart: int) -> bool:
        return bodyPart in (
            int(BodyPart.HIP),
            int(BodyPart.WAIST),
            int(BodyPart.CHEST),
            int(BodyPart.UPPER_CHEST),
            int(BodyPart.LEFT_UPPER_LEG),
            int(BodyPart.RIGHT_UPPER_LEG),
            int(BodyPart.LEFT_LOWER_LEG),
            int(BodyPart.RIGHT_LOWER_LEG),
            int(BodyPart.LEFT_UPPER_ARM),
            int(BodyPart.RIGHT_UPPER_ARM),
        )

    def clearTrackersMounting(self, resetSourceName: Optional[str] = None) -> None:
        # HumanSkeleton.kt L2619-2640
        if self.headTracker is not None and self.headTracker.allowMounting:
            self.headTracker.resetsHandler.clearMounting()
        for tracker in self.trackersToReset:
            if tracker is not None and tracker.allowMounting:
                tracker.resetsHandler.clearMounting()
        if self.legTweaks is not None:
            self.legTweaks.resetBuffer()
        if self.ikHeadingManager is not None:
            self.ikHeadingManager.onMountingReset(yawResetIncluded=False)
        if self.highRateRecorder is not None:
            self.highRateRecorder.onResetEvent(
                "mounting", resetSourceName or "ClearMounting"
            )

    def setLegTweaksStateTemp(
        self,
        skatingCorrection: bool,
        floorClip: bool,
        toeSnap: bool,
        footPlant: bool,
    ) -> None:
        if self.legTweaks is None:
            return
        self.legTweaks.setSkatingCorrectionEnabled(skatingCorrection)
        self.legTweaks.setFloorClipEnabled(floorClip)
        self.legTweaks.toeSnapEnabled = toeSnap
        self.legTweaks.footPlantEnabled = footPlant

    def clearLegTweaksStateTemp(
        self,
        skatingCorrection: bool,
        floorClip: bool,
        toeSnap: bool,
        footPlant: bool,
    ) -> None:
        if self.legTweaks is None:
            return
        if skatingCorrection:
            self.legTweaks.setSkatingCorrectionEnabled(
                self.humanPoseManager.getToggle(SkeletonConfigToggles.SKATING_CORRECTION)
            )
        if floorClip:
            self.legTweaks.setFloorClipEnabled(
                self.humanPoseManager.getToggle(SkeletonConfigToggles.FLOOR_CLIP)
            )
        if toeSnap:
            self.legTweaks.toeSnapEnabled = self.humanPoseManager.getToggle(
                SkeletonConfigToggles.TOE_SNAP
            )
        if footPlant:
            self.legTweaks.footPlantEnabled = self.humanPoseManager.getToggle(
                SkeletonConfigToggles.FOOT_PLANT
            )

    @property
    def legTweaksState(self) -> tuple[bool, bool, bool, bool]:
        if self.legTweaks is None:
            return (False, False, False, False)
        return (
            bool(self.legTweaks.floorClipEnabled),
            bool(self.legTweaks.skatingCorrectionEnabled),
            bool(self.legTweaks.toeSnapEnabled),
            bool(self.legTweaks.footPlantEnabled),
        )

    def setLegTweaksEnabled(self, value: bool) -> None:
        if self.legTweaks is not None:
            self.legTweaks.enabled = value
        if self.ikHeadingManager is not None:
            self.ikHeadingManager.setPausedForAutoBone(not value)

    def setIKSolverEnabled(self, value: bool) -> None:
        if self.ikSolver is not None:
            self.ikSolver.enabled = value

    def setFloorclipEnabled(self, value: bool) -> None:
        self.humanPoseManager.setToggle(SkeletonConfigToggles.FLOOR_CLIP, value)

    def setSkatingCorrectionEnabled(self, value: bool) -> None:
        self.humanPoseManager.setToggle(SkeletonConfigToggles.SKATING_CORRECTION, value)

    def getPauseTracking(self) -> bool:
        return self._pauseTracking

    def setPauseTracking(
        self, pauseTracking: bool, sourceName: Optional[str] = None
    ) -> None:
        # HumanSkeleton.kt L2728-2740
        if pauseTracking and not self._pauseTracking:
            if self.ikHeadingManager is not None:
                self.ikHeadingManager.onPauseTracking()
        elif (not pauseTracking) and self._pauseTracking:
            if self.legTweaks is not None:
                self.legTweaks.resetBuffer()
            if self.ikHeadingManager is not None:
                self.ikHeadingManager.onUnpauseTracking()
        self._pauseTracking = bool(pauseTracking)

    def togglePauseTracking(self, sourceName: Optional[str] = None) -> bool:
        new_state = not self._pauseTracking
        self.setPauseTracking(new_state, sourceName)
        return new_state
