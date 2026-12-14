# SHARK System Architecture (`alpha/v2 @ db4a69d1a`)

This directory documents the shipped clean-room single-engine Kotlin/JVM tracking stack in `SlimeVR-Server` (`alpha/v2`, tag `v21.1.3-shark-alpha-v2 @ db4a69d1a`, `dist/slimevr.jar` SHA-256 `94d89ffb308df6e37c07c9c4213121ed6c6902aa3776e573b16e2ba86d99c190`; Phase 1 online baseline `v21.1.2-shark-alpha-v2 @ ebd6b198b`) alongside its Java-only verification workbench in `SHARK` (`ref_v4_3` offline ground truth and `42`-capture continuous regression suite).

## Reading Guide

- **Human systems engineer or physics reader:** Start with [HUMAN_PHYSICS_GUIDE.md](HUMAN_PHYSICS_GUIDE.md). It builds the entire system from ideal welded rigid trackers up through skin wobble, sitting/breathing, upper arms, 5-minute hindsight, the rigid 3D spine, real-world chaos guards, and continuous calibration in plain physical terms before walking through one live `200 Hz` frame.
- **Interactive visual walkthrough:** Open [explorer/index.html](explorer/index.html) (Stage C interactive 11-module animated explorer) to inspect real recorded telemetry and module interactions visually.
- **Code contributor or AI engineering agent:** Jump directly to the matching design specification in `design/01_...` through `design/06_...` below, using [../CODE_MAP.md](../CODE_MAP.md) for automated symbol and line-number anchors.

---

## Navigation Map

### Overview & Visual Explorer

| Document | Audience & Purpose |
|---|---|
| [HUMAN_PHYSICS_GUIDE.md](HUMAN_PHYSICS_GUIDE.md) | Plain-English physics build-up (Layers 0-6) and `200 Hz` single-frame walkthrough for human systems engineers |
| [explorer/index.html](explorer/index.html) | Stage C interactive 11-module animated explorer driven by real recorded `alpha/v2` telemetry |

### Engineering Design Chapters (`design/`)

| Chapter | Subsystems Covered |
|---|---|
| [design/01_frontend_and_guards.md](design/01_frontend_and_guards.md) | `HumanSkeleton.updatePose()` pose-loop waterfall, `IkHeadingManager`, `Tracker.kt` minimal independent accel-freshness contract (`-80.1%` trim), `FrontEndSignalBus`, `PostureAndStandingState`, `TrackerAccelPolarityMonitor` (`4-op R_z` / `24/24` `O_24`), and `HmdRecenterGuard` (`90 ms` gravity-aligned `SE(2)` optical-hold filter) |
| [design/02_fast_observers_and_straps.md](design/02_fast_observers_and_straps.md) | `IkMath`, `DspFilters` (`1e-20` FTZ), `SharedRawPoseRing`, `OnlineTrackerPositionEstimator` (`OTPE`: `Cauchy-4`, `R_right` FP64 transport, cold-boot slot masking, CoM bandpass), `BodyHeading` (algebraic 2-node torso loop), and `Svf4FastObserver` (`V3` `blendBody`-decoupled loop, `60 s / 10 s` pause-clock protection) |
| [design/03_seated_drift_and_online_mounting.md](design/03_seated_drift_and_online_mounting.md) | `SeatedLyingDriftEstimator` (`5 s` `blk5`, paired `10 s` breathing-leakage combiner, `B2` `6 min` `phi_pcb` rollover, `2048`-pt STFT slow-turn veto, accel-independent arm cutoff) and `OnlineMountingEstimator` (coupled causal torso/leg mounting on `slots 0..6`, arms excluded) |
| [design/04_background_reference_and_arms.md](design/04_background_reference_and_arms.md) | `BackgroundReferenceEstimator` (`50 Hz / 5-min / 15 s` free-run, `5.9526 <= 6.0 MiB` lazy arena), `CooperativePacer` (`0.35 ms / 12 ms` EcoQoS / `SCHED_IDLE`), `BackgroundSamples`/`Filter`/`Window`/`Straps`/`Body`, `ShoulderMount`, `BackgroundArms`, `ArmHeading` (`7.5 s` circular `S^1` HMM, `V_SCH25_SCL`, `V2_MIRAGE` 8-phase `8 s` block-Schur, `G1..G8`/`G8_NC`, Guard B, independent `armEpochLeft`/`armEpochRight`) |
| [design/05_actuator_spine_and_skeleton_output.md](design/05_actuator_spine_and_skeleton_output.md) | `HeadingActuator` (dual decoupled `online[7]` vs `applied[9]` trajectories, `0.25 s` pre-acceptance retirement, transient RF HOLD), `YawGaugeLedger` (`Event C` `om_yaw_comp` parity), `TrackerResetsHandler` (`YZX` sideways gimbal-lock fix, signed `armUpY` Fix A), `AnalyticalSmoothSpine` (`M2c` 3D Cosserat spline, `0.000000 mm` stretch), and `LegTweaks` (seated disengagement, lowest-foot floor-jump recovery) |
| [design/06_calibration_swaps_and_phase2_roadmap.md](design/06_calibration_swaps_and_phase2_roadmap.md) | `CalibLifecycle`, `CalibBatch`, `CalibRoles`, `StandLock`, `CalibrationSig28`, paged `-Xmx128M`-safe `IkCaptureBuffer`, shipped Phase 2B `10` acyclic `Calib*.kt` bricks + thin `UnifiedCalibrationSolver.kt` (`11` core files, max `2,383 B`, `0` `Ref$*`, `0` cycles, Memory Barriers #1 & #2, `76/76` Chaos Suite), `LiveSwapMonitor`, `SessionShiftDetector`, and remaining open physical walls |

### Companion SHARK Documentation & Flagship Audits

- [../README.md](../README.md) - Project overview, launch commands, verification gates, and repository layout
- [../CODE_MAP.md](../CODE_MAP.md) - Automated symbol and line-number map across `SlimeVR-Server` and `SHARK`
- [../DEVELOPMENT_STORY.md](../DEVELOPMENT_STORY.md) - Chronological plain-English history from `v21.1.0` through `alpha/v1` to `alpha/v2`
- [../LESSONS_LEARNED.md](../LESSONS_LEARNED.md) - Confirmed physical limits, falsified `NO-GO` experiments, and standing engineering laws
- [../HANDOFF.md](../HANDOFF.md) - 60-second master technical handoff for `alpha/v2 @ ebd6b198b`
- [../references/REFERENCES.md](../references/REFERENCES.md) - Categorized attribution catalog (biomechanics, DSP, open-source foundations)
- [../results/research/](../results/research/) - Permanent research archive, including:
  - [PHASE2B_UNIFIED_CALIB_REBUILD_AND_CHAOS_20261213.md](../results/research/PHASE2B_UNIFIED_CALIB_REBUILD_AND_CHAOS_20261213.md) - Phase 2B clean-room modular `UnifiedCalibration` rebuild (`10` acyclic `Calib*.kt` bricks + thin facade, `0` cycles, max `2,383 B`, `0` `Ref$*`, `-11..15 MiB` peak, `-16.9%` `--calib-eval`), 6 chaos + 2 bonus latent bugfixes, `76/76` Chaos Suite, `984/984` JUnit, and `42/42` Spark `0.000000` parity
  - [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) - Clean-room `alpha/v2` architecture, audit fixes, discarded `NO-GO`s, and full release scorecard
  - [ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](../results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md) - Fix A lying reset, Fix B/C/D2a Auto-Mount elbow physics, and WP1 repeat-cal polarity survival
  - [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](../results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md) - `user1` `134508` `Rz180`, `24/24` `O_24` bijection, `-O_24` quarantine, and sideways `YZX` gimbal-lock fixes
  - [HUMERAL_STA_AND_CLAVICLE_RISE_BRIEF_20261213.md](../results/research/HUMERAL_STA_AND_CLAVICLE_RISE_BRIEF_20261213.md) - Humeral soft-tissue artifact, clavicle-rise identifiability wall, and phased roadmap
  - [BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md](../results/research/BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md) - Flat-load `50 Hz / 5-min` background smoother design and closed-loop validation
  - [LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md](../results/research/LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md) - Live 6-DoF per-arm circular HMM, `G1..G8` optical freeze stack, and `0/1/2` x `0/1/2` independence
  - [HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md](../results/research/HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md) - Multi-user protocol `< 22` `Rz180` aux-IMU, `50-1000 Hz` rate safety, and `8T` foot ownership
  - [KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md](../results/research/KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md) - 74-citation biomechanics survey confirming the hard 3-DOF torso/spine observability wall

---

## 1-Frame `HumanSkeleton.updatePose(nowNs)` Waterfall (`200 Hz`, `ebd6b198b`)

Every live pose tick enforces a strict **one-way downstream firewall**: all online estimators ingest strictly unfiltered raw sensor streams (`Tracker.getPhysicsRotation()` + `writeWorldAcceleration()`) inside `preUpdatePose(nowNs)`, and skeletal mutations apply strictly downstream after `updateTransforms()` with zero estimation-on-estimation feedback and `0.000000 mm` bone stretch.

```mermaid
flowchart TD
    S0["0. TapDetection + UserHeight + Per-Slot StayAligned Arbitration"]
    S1["1. preUpdatePose(nowNs): Strictly Raw Pre-Heading Ingestion"]
    S1A["HmdRecenterGuard -> FrontEndSignalBus -> SharedRawPoseRing -> PostureState"]
    S1B["PolarityMonitor -> OTPE -> HeadingActuator Ingest + Async Svf4FastObserver"]
    S1C["OnlineMounting -> BgRef 50Hz Ingest/Publish -> stepHeading() -> Shift/Swap"]
    S2["2. updateTransforms(): Stock FK + HIP-to-WAIST RF Fallback + interpR"]
    S3["3. applyAutoHeadingDownstream(nowNs): Heading + OME + Shoulder Sync + Extended Recompute"]
    S4["4. updateBones(): Save Pre-Constraint Arm(8) + Spine/Lower(12) -> FK Tree"]
    S5["5. Pass-1 headBone.updateWithConstraints(false) [if !pauseTracking] + capturePrePip()"]
    S6["6. applySpineIk(nowNs): M2c 3D Cosserat Spine (0.000000 mm Stretch) + Pre-Pass-1 Restore"]
    S7["7. Gated Pass-2 headBone.updateWithConstraints(false) [ONLY if didSpineIkModifyBones()]"]
    S8["8. updateComputedTrackers() -> LegTweaks + Localizer [if !pause] -> capturePostPose() -> postUpdatePose(nowNs)"]

    S0 --> S1
    S1 --> S1A --> S1B --> S1C --> S2
    S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8
```

```text
200 Hz Pose Thread (HumanSkeleton.updatePose @ ebd6b198b)
=============================================================================
[Raw Inputs: Tracker.getPhysicsRotation() + writeWorldAcceleration() + HMD]
  |
  +-> 0. tapDetection / userHeight / per-slot StayAligned arbitration
  +-> 1. ikHeadingManager.preUpdatePose(nowNs)          <-- STRICTLY RAW ZONE
  |       |-- pauseTracking gate (freezes estimators, ticks calib 5:00 cap)
  |       |-- HmdRecenterGuard (90 ms SE(2) optical-hold & wireless hitch guard)
  |       |-- FrontEndSignalBus (3.0 Hz SVF4, p_neck) + SharedRawPoseRing (50 Hz)
  |       |-- PostureAndStandingState (acyclic hmdOffHead) + PolarityMonitor
  |       |-- OTPE (3D straps + CoM) + HeadingActuator ingest / Svf4FastObserver async
  |       |-- OnlineMounting (pre-BgRef online[7]) + BgRef ingest/publish accept
  |       |-- HeadingActuator.stepHeading() (live vs BgRef vs SeatedDrift + HOLD)
  |       +-- SessionShiftDetector + LiveSwapMonitor async (5 s, IkAux-Worker)
  |
  +-> 2. updateTransforms()                             <-- STOCK FK BASELINE
  |       +-- HIP->WAIST RF-dropout fallback + hemisphere-safe interpR/lerpR
  |
  +-> 3. applyAutoHeadingDownstream(nowNs)              <-- DOWNSTREAM FIREWALL
  |       |-- HeadingActuator.applyDownstream() + OME conjugation Ry(psi+c)*R*Ry(-m)
  |       |-- syncUpperChestDerivedArmBonesFromUpperChest(restorePreConstraintArms = false)
  |       +-- recomputeExtendedModelsPostAutoHeadingPrimitive() (85%-shin knees)
  |
  +-> 4. updateBones()                                  <-- SAVE + TREE WALK
  |       +-- save preConstraintArmLocalRots[8] + preConstraintSpineLowerLocalRots[12]
  |
  +-> 5. Pass-1 headBone.updateWithConstraints(false)   [guarded: !pauseTracking]
  |       +-- highRateRecorder.capturePrePip()
  |
  +-> 6. applySpineIk(nowNs)                            <-- M2c RIGID 3D SPINE
  |       +-- reads pre-Pass-1 spine; if modified, restores lower-body + arms & syncs shoulders
  |
  +-> 7. Gated Pass-2 headBone.updateWithConstraints(false)
  |       +-- runs ONLY if enforceConstraints && didSpineIkModifyBones() (0 double-clamp)
  |
  +-> 8. updateComputedTrackers() -> [if !pause] legTweaks.tweakLegs() + localizer.update()
          -> highRateRecorder.capturePostPose() -> postUpdatePose(nowNs) [4 Hz UI snapshot]
```

---

## Verified `alpha/v1 -> alpha/v2` Footprint & Release Scorecard (`db4a69d1a`)

All metrics below are verified against `SlimeVR-Server alpha/v2 @ db4a69d1a` (`v21.1.3-shark-alpha-v2`; Phase 1 online baseline `ebd6b198b`), `ref_v4_3` (`ref_algo_hash = 224af55e7e3f`), [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md), and [PHASE2B_UNIFIED_CALIB_REBUILD_AND_CHAOS_20261213.md](../results/research/PHASE2B_UNIFIED_CALIB_REBUILD_AND_CHAOS_20261213.md).

| Metric / Gate | `alpha/v1` | `alpha/v2 @ db4a69d1a` (`v21.1.3`) | Delta / Status |
|---|---:|---:|---|
| **`ik/*.kt` codebase size** | `73,827` LOC total (`72,760` pre-cutover `ik/*.kt`) | **`43,624` LOC** (`53` `ik/*.kt`: `28,209` online/lifecycle + `15,415` `10` acyclic `Calib*.kt` bricks + thin `UnifiedCalibrationSolver.kt`)* | **`-40.9%`** (`-40.0%` vs `72,760`); Phase 2B complete, `0` cycles |
| **Background smoother (`BgRef`)** | `13,432` LOC | **`4,558` LOC** (`7` `Background*.kt` files) | **`-66.1%`** LOC; `7.5 s` circular-HMM arm bins + algebraic `BodyHeading` |
| **Retired `v1` subsystems** | `TinyOri`, `K9`, legacy `AutoHeadingRecovery`, `BlindTrackerAutoId`, `shark_py/`, `5` `UnifiedCalibration*` monoliths | **Retired / removed** | Single-engine pure-physics Kotlin runtime + acyclic `Calib*.kt` bricks |
| **`BgRef` lazy memory arena** | `<= 6.50 MiB` (`6.4983 MiB`) | **`5.9526 MiB` (`6,241,777 B`) <= `6.0 MiB`** | `0 B` disabled or `< 6T`; `0 B/tick` ingest; `0 B/slice` solve; max array `360 KiB < 512 KiB` |
| **Tier 2 `50k`-tick soak** | `12.76 / 14.96 us/tick` (`K9` OFF) | **`12.483 / 13.830 us/tick`** (`0.026 us` disabled) | `+0.01 MB` heap; **`0.000000 mm`** max bone stretch |
| **`42/42` Normal continuous gate (`ref_v4_3`)** | `8.6006 deg` mean MAE (`27,115.4 s` `dur>10s`) | **`7.0879 deg` mean MAE** (`0.000000` bit-exact vs `ebd6b198b`) | **`-1.5126 deg` (`73W / 5L > 1 deg`)**, `0/12,125` cells changed, `0` NaN/flips/lockups; `#42` (`100657`) `0` excursions |
| **`42/42` `Eq0` continuous gate (`ref_v4_3`)** | `2.3534 deg` mean MAE (`5,798.6 s` `dur>10s`) | **`2.1651 deg` mean MAE** (`0.000000` bit-exact vs `ebd6b198b`) | **`-0.1883 deg` (`6W / 5L > 1 deg`)**, `0/12,364` cells changed, `maxLiveStretch = 0.000532 mm` |
| **JUnit, Chaos Suite & architecture hygiene** | `v1` suite | **`984 / 984` JUnit PASS** (`72` suites) + **`76 / 76` Chaos Suite** | `check_architecture.py` PASS: `254/254` classes, max `2,869 B` all `ik` / `2,383 B` Phase 2B (`2,226 B` exec), `0` `Ref$*`, `0` API 26 |
| **Calibration & `-Xmx128M` ballast** | `upper_arm_cv = 2.089%`, `77.36 s` (`ebd6b198b`) | **`21/21` real, `15/15` synth, `5/5` `mount_arms`, `64.31 s` (`-16.9%`)** | `cv_prop_mean = 3.681%`, `upper_arm_cv = 1.101%`, `max_foot_closure = 0.583 cm`, `-11..15 MiB` peak, ballast `1.07 < 6.0 MB` |
| **CMU MoCap SIL & `tools/` tests** | `27/27` CMU SIL | **`27/27` CMU SIL PASS (`100.00%`)**, **`89/89` `tools/` pytest PASS** | `0.000000 mm` stretch, `0.000 ms` lag; bit-identical `slimevr.jar` Windows == Spark |

*\*LOC count note: `43,624` LOC is `splitlines()` across all `53` `ik/*.kt` files (`28,209` online/lifecycle + `15,415` core Phase 2B `UnifiedCalibrationSolver.kt` + `10` `Calib*.kt` bricks); `tools/check_architecture.py` (used in [../CODE_MAP.md](../CODE_MAP.md)) counts `\n + 1` per file = `43,677` lines (`43,624 + 53`).*
