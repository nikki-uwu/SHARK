# Chapter 1: Front-End Signal Normalization, Pose Spine & Hardware Chaos Guards

**Subsystem Scope:** `SlimeVR-Server` (`alpha/v2 @ ebd6b198b`, release tag `v21.1.2-shark-alpha-v2`) Layer 0-1 transport freshness, unfiltered physics-rotation normalization, Windows high-resolution timer, shared `200 Hz` pre-heading signal bus & stateless DSP kernels, yaw-invariant posture & standing state, accelerometer polarity guard, playspace recenter & wireless hitch guard, and `HumanSkeleton` / `IkHeadingManager` pose-loop orchestration.

**Audience:** Written jointly as an engineering reference for human developers (physics, failure modes, hardware protocols, and concurrency rationale) and as an exact structural contract for AI agents (canonical symbol anchors, exact invariants, threading rules, and retired `v1` boundaries).

**Navigation:** [System Architecture Index](../README.md) | [Human Physics Guide](../HUMAN_PHYSICS_GUIDE.md) | Next: [Chapter 2: Fast Observers & Straps](02_fast_observers_and_straps.md) | [CODE_MAP.md](../../CODE_MAP.md)

---

## 1. Architecture Role & Layer Boundaries

Layer 0-1 is the **canonical sensory boundary** between heterogeneous, asynchronous, lossy real-world VR hardware (`50-1000 Hz` UDP/HID IMUs, mixed 6-DoF optical trackers, inside-out HMDs and controllers, Windows/Linux/Android OS timers) and SHARK's downstream kinematic estimators. Its single architectural mandate is to guarantee that every downstream physics module consumes **phase-locked, freshness-verified, right-handed, recenter-aligned, zero-allocation** sensor streams while keeping stock SlimeVR rendering paths and non-SHARK trackers clean.

### 1.1 Owned Responsibilities

1. **Transport & Tracker Normalization (`Tracker.kt`, `TrackerResetsHandler.kt`, `HIDCommon.kt`, `DesktopHIDManager.kt`, `AndroidHIDManager.kt`, `TrackersUDPServer.kt`, `UDPDevice.kt`, `WindowsHighResTimer.kt`, `FiltersConfig.kt`):**
   - Unfiltered, zero-lag `Tracker.getPhysicsRotation()` (`0.00 ms` phase-locked with linear acceleration even if user display `SMOOTHING`/`PREDICTION`/`yawResetSmoothing` is enabled).
   - Tear-free `StampedLock` seqlocks on raw rotation, raw acceleration, reset fixes, and cached physics rotation.
   - Strict separation between sensor freshness (`dataTick(hasAccel)`, `accelTick()`) and keepalive liveness (`heartbeat()`), plus independent rotation vs. acceleration timestamps (`lastDataTickNs` vs. `accelReceiptTickNs()`).
   - Rate-adaptive packet-age limits (`50-1000 Hz` safe), immutable capability flags (`isExternal6DofOpticalFlag`, `isPhysicalBodyImuBaseFlag`, `isPhysicalImuWithAccelFlag`), and Windows 11 `PROCESS_POWER_THROTTLING` opt-out (`70.6 -> 161.6-200 Hz`).
   - Exact left/right reset frame algebra (`getWorldHeadingFix()`, `R_right`, `tposeDownFix`), sideways `EulerOrder.YZX` gimbal-lock fallback, and supine/UI-reach `armUpY` Fix A.
2. **Pre-Heading Signal Bus & Stateless DSP Kernels (`FrontEndSignalBus.kt`, `DspFilters.kt`):**
   - Single-pass `200 Hz` computation of HMD cervical neck pivot (`p_neck`), HMD angular-rate guard, and 9-slot body `3.0 Hz` `SVF4` filtered linear acceleration (`aF`) and orientation second derivative (`kF`).
   - Stateless zero-allocation DSP primitives (`SVF4`, `SVF4+HP1`, `Crit2`/`zpSVF4` with `gapResetS = 0.15 s`, 4th-order Cytomic TPT-SVF Butterworth, radix-2 FFT, `1e-20` FTZ subnormal flush).
3. **Yaw-Invariant Posture & Acyclic Off-Head State (`PostureAndStandingState.kt`):**
   - Shared `yStandM`, `hmdYDropM`, `hmdHeightRatio`, `rUpY[0..6]`, `meanCosKnee`, discrete uprightness flags, `smoothstep`, and acyclic `@Volatile hmdOffHead` decoupled from heading-ON state.
4. **Hardware Chaos Guards (`TrackerAccelPolarityMonitor.kt`, `HmdRecenterGuard.kt`, `IkDefaults.kt`, `CalibRoles.kt`, `IkCaptureBuffer.kt`):**
   - Live `50 Hz` two-stage `4-op R_z` accelerometer polarity detection & isolation + `24/24` `O_24` batch calibration handoff + improper `-O_24` (`det = -1`) reflection quarantine + WP1 repeat-calibration survival.
   - Playspace recenter detection (`90 ms` gravity-aligned rigid `SE(2)` settlement filter) and wireless hitch / optical-freeze / re-don snap rejection.
5. **Pose-Loop Orchestration, Topology & Isolation (`HumanSkeleton.kt`, `IkHeadingManager.kt`, `IkStatusSnapshotBuilder.kt`):**
   - Exact 12-step `200 Hz` `HumanSkeleton.updatePose(nowNs)` order, `IkHeadingManager.preUpdatePose(nowNs)` sequencing, per-slot `StayAligned` arbitration, `HIP -> WAIST` RF-dropout fallback, `pauseTracking` freeze & ring flush, reset-tier routing, and visual 3D strap projection (`makeVisual`).

### 1.2 Explicit Non-Ownership (What This Layer Deliberately Does NOT Own)

- **Retired `v1` subsystems (absent in `alpha/v2 @ ebd6b198b`):** `HighDisturbanceTrackerFilter` (`K9`), `TinyOri` (`AutoHeadingOriKotlinNet`), legacy monolithic `AutoHeadingRecovery`, standalone `BlindTrackerAutoId`, `OtpeLegacyBatchWarmStart`, `BackgroundReferenceMounting`, and `PolarityBindingSnapshot` (replaced by `CalibBindings` + `IkCaptureBuffer` `hwGen` double-read). Do not reintroduce `v1` hooks or lore.
- **No `SMOOTHING` / `PREDICTION` / `yawResetSmoothing` into physics:** Display filtering remains strictly in `Tracker.getRotation()` for rendering; online physics estimators never consume filtered rotations.
- **No `postUpdateTransforms()` hook:** `HumanSkeleton.updatePose()` invokes four distinct hooks (`preUpdatePose`, `applyAutoHeadingDownstream`, `applySpineIk`, `postUpdatePose`), never a monolithic `postUpdateTransforms`.
- **No continuous `p_lying` / `p_sitting` stored on `PostureAndStandingState`:** `PostureAndStandingState` exposes raw physical scalars (`rUpY[]`, `meanCosKnee`, `hmdYDropM`, `hmdHeightRatio`) and discrete uprightness gates plus static `smoothstep(t)`; downstream modules (`AnalyticalSmoothSpine`, `BodyHeading`, `HeadingActuator`, `SeatedLyingDriftEstimator`) compute their own continuous blend weights.
- **Verified `B2.2` signal-bus non-merges:** `FrontEndSignalBus` deliberately does **NOT** merge:
  1. `OnlineMountingEstimator`'s `50 Hz` Butterworth filter (`|H(2 Hz)| = 0.999` vs. `Crit4` `0.480` - a `2.08x` passband mismatch).
  2. `BackgroundReferenceEstimator`'s lazy `5.9526 <= 6.0 MiB` primitive arena (`0 B` when disabled or `< 6T`).
  3. `OnlineTrackerPositionEstimator`'s `[0.25, 0.90] Hz` `LP4+HP2` CoM bandpass filter (`OnlineTrackerPositionEstimator.kt:68-73, 1759-1799`), which reuses `DspFilters.stepSvf4ChannelRange` on bus outputs without bloating `FrontEndSignalBus` when CoM is inactive.
- **No zeroing of quarantined acceleration inside `Tracker.getAcceleration()`:** `Tracker.kt:792-799` applies `accelPolarityOp` (`0..23`) when non-zero regardless of `accelPolarityTrusted`; isolation of `!accelPolarityTrusted` slots is enforced explicitly by consumers (`FrontEndSignalBus`, `IkCaptureBuffer`, `TrackerAccelPolarityMonitor`), while `getRawAcceleration()` remains lossless for recording and batch calibration.

---

## 2. Exact Inputs, Outputs, State Contracts & Threading / Seqlock Model

### 2.1 Canonical 9-Slot Body Topology (`IkDefaults.kt:14-25`)

Every pre-heading SHARK estimator indexes body trackers through `IkDefaults.sensor(skeleton, slot)` so topology collapses (`6T`, `7T`, `9T`, `6T WAIST+CHEST`, `6T HIP+UPPER_CHEST`) share one stable physical-slot contract:

| Slot | Role | `IkDefaults.sensor(skeleton, slot)` Resolution | Notes |
|---:|---|---|---|
| `0` | Pelvis (`HIP`) | `skeleton.hipTracker ?: skeleton.waistTracker` | Holds `WAIST` on `6T WAIST+CHEST` (`hasSeparateWaist = false`). |
| `1` | Waist (`WAIST`) | `if (skeleton.hipTracker == null) null else skeleton.waistTracker` | Active only when both `HIP` and `WAIST` exist (`7T`/`9T`). |
| `2` | Chest (`CHEST`) | `skeleton.chestTracker ?: skeleton.upperChestTracker` | Falls back to `UPPER_CHEST` on `6T HIP+UPPER_CHEST`. |
| `3..4` | Thighs (`L_TH`, `R_TH`) | `leftUpperLegTracker`, `rightUpperLegTracker` | Required for `< 6T` vs. `>= 6T` operational check. |
| `5..6` | Shins (`L_SH`, `R_SH`) | `leftLowerLegTracker`, `rightLowerLegTracker` | Required for `>= 6T` operational check. |
| `7..8` | Upper Arms (`L_UA`, `R_UA`) | `leftUpperArmTracker`, `rightUpperArmTracker` | Optional (`0/1/2` per-arm independence). |

Slot ownership in `FrontEndSignalBus` stays **stable across RF dropouts**: display-only `HIP -> WAIST` fallback in `HumanSkeleton.updateSpineTransforms()` (`HumanSkeleton.kt:927-935`) never mutates `FrontEndSignalBus` slot ownership or leaks `WAIST` filter history into slot `0`.

### 2.2 Three-Tier Acceleration & Unfiltered Rotation Contract (`Tracker.kt`)

| Method (`Tracker.kt`) | Rotation Used | `accelPolarityOp` Applied? | Filtering / Smoothing? | Intended Consumers |
|---|---|---|---|---|
| `getPhysicsRotation()` / `writePhysicsRotationXyzw()` (`L675-685, 735-783`) | Raw `_rotation` + `resetsHandler` drift/ref | N/A | **Bypassed** (`filteringHandler`, `yawResetSmoothing`, `stayAligned` skipped) | All online physics estimators (`FrontEndSignalBus`, `OTPE`, `BgRef`, `Svf4FastObserver`, `OME`, `SessionShiftDetector`, calibrators) |
| `getRotation()` | Filtered `_rotation` | N/A | **Applied** (user `SMOOTHING`/`PREDICTION`/`yawResetSmoothing` + `stayAligned`) | Stock `HumanSkeleton` rendering FK |
| `getAcceleration()` / `writeWorldAcceleration()` (`L788-799`) | Raw `_rotation` (+ `getWorldHeadingFix()` for world) | **Yes** (`0..23` via `IkDefaults.applyO24ToVec3`) | **None** | `FrontEndSignalBus` (gated by `accelPolarityTrusted`), live physics |
| `getRawAcceleration()` (`L805-812`) | Raw `_rotation` (`rawRot.sandwich(_acceleration)`) | **No** | **None** | `HighRateRecorder` (`SHARK-HRR-v1`), batch calibrators (`IkCaptureBuffer.kt:276`) |
| `getRawSensorAcceleration()` (`L818`) | **None** (sensor PCB local frame) | **No** | **None** | `TrackerAccelPolarityMonitor` (prevents self-feedback) |

### 2.3 Threading, Seqlocks & JMM Visibility Model

Packet ingestion runs concurrently on UDP (`TrackersUDPServer`), Desktop/Android HID (`DesktopHIDManager` / `AndroidHIDManager`), and OpenVR/SolarXR threads, while `HumanSkeleton.updatePose(nowNs)` runs at `160-200+ Hz` on `@VRServerThread` and slow work (`Svf4FastObserver`, `LiveSwapMonitor`, `BackgroundReferenceEstimator`, batch calibration) runs on background worker threads.

1. **Three independent `StampedLock` seqlocks on `Tracker.kt` (`L195-208, 496-545, 687-709, 735-783, 829-855`):**
   - `rotLock` (serialized writes via `rotWriteLock`) guards `_rotation`.
   - `accLock` (serialized writes via `accWriteLock`) guards `_acceleration`.
   - `physCacheLock` guards `(cachedPhysRawRot, cachedPhysFixStamp, cachedPhysIsHmdHead) -> cachedPhysRot` inside `getPhysicsRotation()`, coordinated with `TrackerResetsHandler.fixLock: StampedLock` (`readFixStamp()` / `validateFixStamp(stamp)`, `TrackerResetsHandler.kt:36, 203-205`).
   - All optimistic readers spin `0..63`, call `Thread.yield()` for `64..511`, and fall back to blocking `readLock()` at `>= 512` (zero allocation, wait-free in the uncontended case).
2. **`TrackerResetsHandler.fixLock` (`TrackerResetsHandler.kt:35-45, 193-214, 322-379, 406-470`):**
   - Every mutation of `gyroFix`, `attachmentFix`, `mountRotFix`, `yawFix`, `constraintFix`, `mountingOrientation`, or `tposeDownFix` holds `synchronized(fixWriteLock)` + `fixLock.writeLock()`, updates precomputed `cachedLeftFix = constraintFix * yawFix * mountRotFix.inv() * gyroFix` and `cachedLeftIsIdentity`, and increments `@Volatile referenceFixGeneration`.
   - Readers (`getWorldHeadingFix()`, `writeWorldAdjustedAccel()`, `getRightMountRot()`, `copyRightMountRotD()`) read optimistically with identical `64 / 512` fallback.
3. **JMM-safe independent acceleration freshness (`Tracker.kt:124-144, 400-459`):**
   - Writers stamp `@Volatile prevDataTickWallNs = lastDataTickWallNs; lastDataTickWallNs = nowNs; lastDataTickNs = nowNs`, and stamp `lastAccelTickWallNs = nowNs; lastAccelTickNs = nowNs` ONLY when `dataTick(hasAccel = true)`, `accelTick()`, or `setAcceleration(vec)` runs.
   - `accelReceiptTickNs()` (`L442-451`) checks `rotNs == wallNs || rotNs == prevDataTickWallNs` and then performs a **double-read** `rotNs2 = lastDataTickNs` (`rotNs2 != rotNs || rotNs2 == wallNs || rotNs2 == prevDataTickWallNs`) to close the concurrent writer race window without locks, returning `accNs` for live streams and `stampSyntheticReceiptNs` (`*WallNs = Long.MIN_VALUE`) while falling back to `rotNs` only for legacy reflection tests that overwrite `lastDataTickNs` directly.
4. **Polarities, hardware generations & batch binding snapshots:**
   - `Tracker.accelPolarityOp`, `accelPolarityTrusted`, `accelPolarityConfirmedQuarantine`, and `UDPDevice.protocolVersion` (`UDPDevice.kt:63-65`) are `@Volatile`; `Tracker.accelPolarityHwGen` wraps an `AtomicLong` incremented on every `resetAccelPolarity()`.
   - `IkCaptureBuffer.kt:243-274` captures prior polarity lock-free via a `g0 = tr.accelPolarityHwGen ... g1 = tr.accelPolarityHwGen` double-read and clears the prior if `hwGen` or `protocolVersion` changes mid-capture.
   - `CalibBindings` (`CalibRoles.kt:55-104`) snapshots per-physical-tracker binding, `R_right`, `connected`, `needReset`, polarity state, `hwGen`, and `protocolVersion` at capture start and rejects async calibration commit if any field drifted.
5. **Pose-thread worker dispatch & snapshot boundaries (`IkHeadingManager.kt`):**
   - `IkAux-Worker` (single-thread daemon, `Thread.MIN_PRIORITY`, `ThreadRole.BACKGROUND_SMOOTHER` -> Windows EcoQoS / Linux `SCHED_IDLE`) executes `Svf4FastObserver` (guarded by `svfEvalInFlight` CAS) and paced `LiveSwapMonitor` (every `5.0 s`).
   - `IkStatusSnapshot` is refreshed at `4 Hz` (`SNAPSHOT_INTERVAL_NS = 250_000_000L`, `IkHeadingManager.kt:154, 1120-1125`) and published through an immutable `@Volatile` reference.

---

## 3. Signal Flow & Exact Equations

### 3.1 End-to-End `200 Hz` Pose-Loop & Front-End Data Flow

```text
UDP / HID / OpenVR Threads                      @VRServerThread (160-200+ Hz, WindowsHighResTimer)
--------------------------                      --------------------------------------------------
TrackersUDPServer / HIDCommon                   HumanSkeleton.updatePose(nowNs) [HumanSkeleton.kt:587-649]
  rot+acc -> dataTick(hasAccel=true)              1. tapDetectionManager.update(), userHeightCalibration.tick()
  rot only -> dataTick(hasAccel=false)            2. Per-slot StayAligned arbitration (non-SHARK + feet get extraYawRad)
  acc only -> accelTick()                         3. ikHeadingManager.preUpdatePose(nowNs) [IkHeadingManager.kt:720-901]
  ping/info -> heartbeat() (NO tick spoof)           +-- pauseTracking? -> freeze & flush all modules, return
       |                                             +-- HmdRecenterGuard.update() [90 ms SE(2) + 55 ms optical hold]
       v                                             +-- !hmdStabilizing:
Tracker (StampedLock seqlocks)                         (a) FrontEndSignalBus.updateFromSkeleton() [3.0 Hz SVF4, p_neck]
  getPhysicsRotation()   [0.00 ms phase-locked]        (b) onSensorBindingsChanged(slotChangedMask)
  writeWorldAcceleration [O_24 op applied]             (c) SharedRawPoseRing.ingestFromSkeleton()
  getRawAcceleration()   [lossless, no op]             (d) PostureAndStandingState.updateFromSkeleton() [acyclic hmdOffHead]
  getRawSensorAccel()    [PCB-local, no op]            (e) TrackerAccelPolarityMonitor.updateFromSkeleton() [50 Hz 4-op R_z]
                                                       (f) OTPE -> AutoHeading ingest/async SVF4 -> OME -> BgRef -> stepHeading
                                                       (g) SessionShiftDetector + async LiveSwapMonitor (5 s)
                                                  4. updateTransforms() [HIP->WAIST RF fallback, hemisphere-safe interpR]
                                                  5. !pauseTracking -> ikHeadingManager.applyAutoHeadingDownstream(nowNs)
                                                     +-- syncUpperChestDerivedArmBonesFromUpperChest(restorePreConstraintArms = false) [in HeadingActuator.rotateBones() / OnlineMountingEstimator.applyDownstreamToBones()]
                                                     +-- HeadingActuator -> recomputeExtendedModelsPostAutoHeadingPrimitive() [HeadingActuator.kt:L1082]
                                                  6. updateBones() [save preConstraintArm(8*4) + preConstraintSpineLower(12*4)]
                                                  7. enforceConstraints && !pauseTracking -> headBone.updateWithConstraints(false)
                                                  8. highRateRecorder.capturePrePip()
                                                  9. !pauseTracking -> applySpineIk(nowNs) [M2c Cosserat]
                                                     +-- if didSpineIkModifyBones(): restore pre-Pass-1 & run Pass-2 constraints
                                                 10. updateComputedTrackers()
                                                 11. if pauseTracking: capturePostPose(), postUpdatePose(), return
                                                 12. legTweaks.tweakLegs(), localizer.update(), capturePostPose(), postUpdatePose()
```

### 3.2 Canonical Reset Frame, World Heading Fix & `R_right` (`TrackerResetsHandler.kt`)

Every physical tracker rotation decomposes cleanly into a left world-space factor and a right sensor-to-bone mounting factor (`TrackerResetsHandler.kt:209-214, 322-379, 400-470`):

```text
q_phys = L_world * q_raw * R_right

L_world = getWorldHeadingFix()
        = driftFix * constraintFix * yawFix * mountRotFix^(-1) * gyroFix

R_right = mountingOrientation * attachmentFix * mountRotFix * tposeDownFix
          (for HMD HEAD: mountingOrientation omitted)

a_world = L_world * (q_raw * (M_op * a_sensor) * q_raw^(-1)) * L_world^(-1)
```

Because `R_right` acts purely on the right, applying a pure world-`+Y` playspace recenter shift (`applyPlayspaceYawShift(deltaYawRad)`, `L386-398`):

```text
yawFix_new = normalize( Ry(deltaYawRad) * yawFix )
```

rotates both `q_phys` and `a_world` identically by `deltaYawRad` around world `+Y` while leaving pitch, roll, `R_right`, and learned strap vectors algebraically invariant.

**Sideways `EulerOrder.YZX` Gimbal-Lock Guard (`TrackerResetsHandler.kt:23-24, 758-787, 818-820, 1112-1137`):**

Near `|sin(z)| = |R[1,0]| -> 1` (tracker local `+X` vertical, e.g., a `90 deg` sideways hip strap), `toEulerAngles(EulerOrder.YZX).y` jumps `134-180 deg` across a `1 deg` lean:

```text
yzxSinZ(q) = 2 * (q.x * q.y + q.w * q.z) / ||q||^2

if |yzxSinZ(q)| > 0.95:
    yaw = atan2( 2*(q.x*q.z + q.w*q.y), q.w^2 - q.x^2 - q.y^2 + q.z^2 )   # nonsingular YXZ yaw
else:
    yaw = q.toEulerAngles(EulerOrder.YZX).y
```

During `resetFull()` (`L760-775, 818-820`), if `|yzxSinZ(q_raw * mountingOrientation)| > 0.85` (or `lastGyroFixUsedFallback == true`) and the pre-reset upright bone axis satisfies `boneUpY = 1 - 2*(q.x^2 + q.z^2) > 0.7`, `mountRotFix = normalize(gyroFix * getYawQuaternion(qBoneBefore))` preserves calibrated sideways bone yaw with `< 0.05 deg` error (`0.000000 deg` diff for ordinary mounts with `|sin(z)| <= 0.85`).

**Supine / UI-Reach `resetYaw()` Signed `armUpY` Fix A (`TrackerResetsHandler.kt:874-903`):**

For calibrated upper arms holding a standing I-pose `yawResetOffsetRad` (`baseOff`, clamped `[-45, +45] deg`), applying `baseOff` around world `+Y` when the user is lying supine (`armUpY ~ 0.12..0.21`) swings elbows `23-29 deg` into the ribcage. Fix A attenuates `baseOff` smoothly using **signed** `armUpY` without mutating stored `yawResetOffsetRad` or attenuating `extraYawOffsetRad` (`Event C` online-mounting offset):

```text
armUpY    = 1.0 - 2.0 * (prx^2 + prz^2) / ||preYawRot||^2
u         = (armUpY - 0.50) / 0.35
wUp       = clamp_smoothstep(u) = 0 (u <= 0), 1 (u >= 1), u^2 * (3 - 2*u) otherwise
yrOff     = baseOff * wUp + extraYawOffsetRad
effRef    = reference * Ry(yrOff)
```

Because `armUpY` is signed, overhead reaches (`armUpY < 0`, `130-180 deg`) cleanly evaluate to `wUp = 0.0` rather than applying an inverted axial twist.

### 3.3 Rate-Adaptive Packet Age & Transport Freshness (`Tracker.kt:400-477`)

Healthy inter-packet intervals (`dtMs in [1.0, 40.0] ms`, i.e., `25-1000 Hz`, ignoring freeze gaps `> 40 ms` and burst duplicates `< 1 ms`) update an exponential moving average:

```text
nominalDataIntervalMs <- 0.95 * nominalDataIntervalMs + 0.05 * dtMs

softPacketAgeMs() = clamp(1.8 * nominalDataIntervalMs +  8.0, 20.0,  55.0)   # 20.0 ms if uninitialized
hardPacketAgeMs() = clamp(3.0 * nominalDataIntervalMs + 20.0, 50.0, 120.0)   # 50.0 ms if uninitialized
```

At `>= 150 Hz` (`<= 6.7 ms`), limits stay at `(20.0, 50.0) ms`; at `50 Hz` (`20.0 ms`, e.g., Wi-Fi `BNO085`), limits automatically relax to `(44.0, 80.0) ms` so normal packet cadence never trips stale lockouts.

### 3.4 Shared Front-End Bus & Stateless DSP Filter Equations (`FrontEndSignalBus.kt`, `DspFilters.kt`)

**Cervical Neck Pivot & HMD Turn-Rate Guard (`FrontEndSignalBus.kt:284-309`):**

```text
p_neck = p_hmd + headShiftM * R_hmd[:, 2] - neckLengthM * R_hmd[:, 1]
         (headShiftM, neckLengthM clamped to [0.0, 0.25] m; default 0.10 m)

instDegS    = min(2000.0, quatAngleDeg(q_hmd, q_hmd_prev) / dt)
wHmdEmaDegS <- wHmdEmaDegS + (dt / (0.04 + dt)) * (instDegS - wHmdEmaDegS)
hmdTurnOk   = (wHmdEmaDegS <= 180.0)
```

Real-signal verification (`023041 [254..268 s]`, `86.3 deg` / `226.6 deg/s` head glance): shifting from raw HMD to `p_neck` drops translational acceleration noise from `0.954` to `0.717 m/s^2` RMS (`4.494 -> 3.595 m/s^2` peak).

**Trapezoidal-ZOH 4-Pole Critically Damped `SVF4` (`DspFilters.kt:221-250`, `FrontEndSignalBus.kt:354, 648`):**

For cutoff `fc = 3.0 Hz` (`wc = 2 * pi * 3.0`, `a = wc * dt`, `e = exp(-a)`, `a2 = a^2 / 2`, `a3 = a^3 / 6`), applied to `108` body channels (`9 x (a_world[3], R_adj[9])`) and `3` HMD `p_neck` channels with flush-to-zero `FTZ(v) = 0 if |v| < 1e-20 else v`:

```text
u  = 0.5 * (x_prev + x_now)
e_k = y_k - u   for k in {1, 2, 3, 4}

y1_new = FTZ( u + e * e1 )
y2_new = FTZ( u + e * (e2 + a*e1) )
y3_new = FTZ( u + e * (e3 + a*e2 + a2*e1) )
y4_new = FTZ( u + e * (e4 + a*e3 + a2*e2 + a3*e1) )

aF     = y4[0..2]                                  # filtered world linear acceleration
kF, ahF = FTZ( wc^2 * (y2 - 2*y3 + y4) )           # exact analytic 2nd derivative d2/dt2
```

Real-signal verification (`023041 [889..897 s]` `L_SH` stepping): `4.62 Hz` soft-tissue strap wobble (`11.297 m/s^2` peak / `2.250 m/s^2` RMS) is attenuated to `4.800 m/s^2` peak / `1.009 m/s^2` RMS while preserving rigid joint acceleration phase identically across `aF` and `kF`.

**Dual-Band `[0.25, 0.90] Hz` `LP4+HP2` CoM Bandpass (`OnlineTrackerPositionEstimator.kt:68-73, 1759-1799`):**

Operates on `15` channels (`a_chest[0..2]`, `p_neck[3..5]`, `R_chest[6..14]`) with `COM_WARMUP_S = 2.0 s` and **no body-local EMA** (avoiding curved-walk centripetal bleed):

```text
LP4(0.90 Hz): DspFilters.stepSvf4ChannelRange(..., wc_lp = 2*pi*0.90)
hpIn[i]     = y4[i]                                   for i in 0..2  (a_chest)
hpIn[i]     = wc_lp^2 * (y2[i] - 2*y3[i] + y4[i])     for i in 3..14 (ah_com, k_com)

HP2(0.25 Hz): eh = exp(-2*pi*0.25 * dt)
hp1_new     = FTZ( eh * hp1 + (1 - eh) * hpIn )
h1          = hpIn - hp1_new
hp2_new     = FTZ( eh * hp2 + (1 - eh) * h1 )
bp_out      = FTZ( h1 - hp2_new )
```

**Zero-Phase Variable-`dt` `Crit2` / `zpSVF4` (`DspFilters.kt:323-668`):**

Used by batch calibrators and `BackgroundReferenceEstimator` (`fc = 4.2 Hz`, `zeta = 1.0` critically damped or `ZETA_BUTTER2 = 1/sqrt(2)`): reflects `pad = clamp(round(3 * tauS / dtMed), 1, n-1)` samples at both ends (`2*x[0] - x[pad-i]`), runs exact variable-`dt` analytical exponential forward/backward 2nd-order sweeps resetting state `(y = x_n, v = 0)` on any `dt <= 0 || dt > gapResetS` (`0.15 s`), and applies two cascaded `Crit2` forward-backward passes (`8th-order` effective `zpSVF4`) followed by non-uniform centered 2nd difference `centralDiff2NonUniform` (zeroed across gaps).

### 3.5 Posture & Acyclic `hmdOffHead` Equations (`PostureAndStandingState.kt`)

```text
rUpY[k]       = R_adj[k][1, 1]                                  for k in 0..6 (gravity alignment)
meanCosKnee   = mean_valid_legs( dot(R_th[:, 1], R_sh[:, 1]) )  (1.0 straight, ~0.0 90-deg bent)
hmdYDropM     = yStandM - phY
hmdHeightRatio = 1.0 - (yStandM - phY) / expectedEyeHM          (expectedEyeHM in [1.10, 2.20] m)
smoothstep(t) = 0 (t <= 0), 1 (t >= 1), t^2 * (3 - 2*t)
```

Acyclic `hmdOffHead` (`PostureAndStandingState.kt:281-423`) samples `(||aF[CHEST]||^2, ||ahF||^2)` at `25 Hz` (`40 ms`, `375`-sample / `15 s` ring) and scans `SharedRawPoseRing` every `1.0 s` (`0.20 s` stride over `15.0 s`, requiring `>= 5.0 s` support and `validSamples >= 25` with `FLAG_HMD_VALID` and core-4 `HIP/CHEST/L_TH/R_TH` fresh):

```text
hmdOffHead = (hd < 0.03 m  &&  hr < 2.0 deg  &&  (cRms >= 0.18 m/s^2 || br > 12.0 deg))
          || (n25 >= 25    &&  cRms >= 0.25 m/s^2  &&  aRms < 0.04 m/s^2)
```

where `hd` = max HMD translation, `hr` = max HMD rotation, `br` = max core-4 body rotation, and `cRms`/`aRms` = `25 Hz` `SVF4` RMS magnitudes.

### 3.6 Accelerometer Polarity Monitor Equations (`TrackerAccelPolarityMonitor.kt`, `IkDefaults.kt`)

**`O_24` Proper Octahedral Group & Bijection (`IkDefaults.kt:60-192`):**

```text
(M_op * v)[p] = O24_SIGN[op*3 + p] * v[ O24_PERM[op*3 + p] ],   op in 0..23, det(M_op) = +1
```

Subgroup `0..3` is the physical `R_z` family: `0 = I`, `1 = Rz(+90)`, `2 = Rz(180) = diag(-1,-1,+1)`, `3 = Rz(270)`. Exact `24/24` bijection `M_ikdefaults[ikMathO24ToIkDefaultsO24(o)] == M_ikmath[o]` translates batch Stage-0B `IkMath` indices (`Rz180 = 3`, `Rz90 = 9`) into live `IkDefaults` indices (`Rz180 = 2`, `Rz90 = 1`).

**Stage 1 Yaw-Invariant Vertical Basis (`50 Hz`, `TrackerAccelPolarityMonitor.kt:149-160, 459-583`):**

Projecting gravity into the sensor PCB frame `g_pcb = R_raw^T * e_y` makes predicted vertical linear acceleration `a_y_pred(op) = g_pcb^T * (M_op * a_sens)` **completely invariant to tracker world yaw drift**. For the 4 `R_z` ops (`0..3`), `a_y_pred(op)` is a linear combination of 3 channels:

```text
b0 = gx*ax + gy*ay      b1 = -gx*ay + gy*ax      b2 = gz*az

a_y_pred(I)      =  b0 + b2          a_y_pred(Rz+90)  =  b1 + b2
a_y_pred(Rz180)  = -b0 + b2          a_y_pred(Rz270)  = -b1 + b2
```

Because `SVF4(3.0 Hz) + HP1(0.30 Hz)` is linear, filtering `(b0, b1, b2)` once lets all 4 correlations `corr(ay_HMD, a_y_pred(op))` be evaluated identically from 9 running sums (`RzStatsBank.corr`). Triggering requires `O_24`-invariant magnitude agreement (`magN >= 50`, `meanS >= 0.20`, `meanS >= 0.25 * meanH`, `corrMag >= 0.35`), vertical excitation (`nExc >= 100`, `nBouts >= 2` of `>= 35` frames separated by `>= 2.0 s`), `r0 < 0.25`, and margin gates (`Rz180`: `r0 < -0.25`, `bestR >= 0.60`, `bestR - r0 >= 0.50`, `bestR - secondR >= 0.25`; `Rz+-90`: `bestR >= 0.70`, `bestR - r0 >= 0.50`, `bestR - secondR >= 0.30`).

**Stage 2 Lazy 21-Channel 3D Peer Confirmation (`TrackerAccelPolarityMonitor.kt:649-842`):**

Only when a slot is quarantined, a lazy `WorldSvfBank` (`21` channels) filters the rotated world-frame basis `R_world * (ax,ay,0)`, `R_world * (-ay,ax,0)`, `R_world * (0,0,az)` and compares reconstructed `j0` (`I`) vs. `jC` (`candOp`) against up to 4 healthy body peers (`slotTrusted && lastR0 >= 0.50`, falling back to `aHmdBp`). Samples admit only under **mutual parent+child excitation** (`||j|| >= 0.20`, `||peer|| >= 0.20` [or `>= 0.50` if `|ayHmd| <= 0.35`], `sqrt(||j||^2 / ||peer||^2) in [0.40, 2.50]`). Commit (`STAGE_CONFIRMED`) requires `cnt >= 100`, `bestRC >= 0.65`, `bestRC - bestR0 >= 0.40`, and `1 - bestRmsC/bestRms0 >= 0.35`.

Real-signal verification (`user1_134508 [78..88 s]`, protocol `< 22` aux `HIP = Rz180` worn `90 deg` sideways): sensor-X correlation vs. `CHEST` flips `r = -0.920 -> +0.920` (world-Z `-0.528 -> +0.667`).

### 3.7 HMD Recenter & Wireless Hitch Settlement Filter (`HmdRecenterGuard.kt`)

1. **Exact `SO(2)` Frobenius Vertical Yaw (`extractVerticalYawRadD`, `L97-127`):**
   ```text
   qd = normalize(q_now * q_prev^(-1))
   s  = R(qd)[0, 2] - R(qd)[2, 0]
   c  = R(qd)[0, 0] + R(qd)[2, 2]
   dyaw = 0.0 if (s^2 + c^2 < 1e-12) else atan2(s, c)
   ```
2. **Pre-Cut 0th + 1st-Order Optical-Hold Integrator (`L734-805`):**
   Accumulates `preHoldS` across both bit-identical freezes (`!poseChanged`) and 6-DoF constant-screw VRLink linear dead-reckoning (`cos(v, vRef) >= 0.999657`, `cos(w, wRef) >= 0.999657`, `|dp/dRot - ratRef| / ratRef <= 0.08`). Any jump cut preceded by `preCutFrozenS >= 0.25 s` -> `GLITCH_HOLD` (re-don snap); `preHoldS >= 0.055 s || preCutFrozenS >= 0.05 s` -> `STALL_HOLD` (wireless hitch).
3. **`90 ms` Gravity-Aligned Rigid `SE(2)` Settlement Cone (`L838-1009`):**
   On a jump cut (`dp > 0.15 m || dRot > 15.0 deg`, or accel cut `dv/dt > 50 m/s^2` with `dp >= 0.05/0.10 m`), if all fresh physical body IMUs moved `< 10.0 deg` vs. the rolling `0.15 s` snapshot (`snap` + `prevSnap`), arm hypothesis `qHyp = Ry(dyaw) * qPre`:
   ```text
   initial gate:   angDeg(qNow, qHyp) <= 6.0 deg
   cone check:     angDeg(qNow, qHyp) <= 6.0 + 35.0 * elapsedS     for elapsedS in [0, 0.090 s]
   snapback veto:  abort (GLITCH_HOLD) if dRotDeg > 1.5 && (dRotDeg / dtChgS) > 250.0 deg/s
   reversal veto:  abort (GLITCH_HOLD) if |prevTot| > 10 deg && |wrap(prevTot + dyaw)| < 0.5 * |prevTot|
   ctrl SE(2):     for each pre-cut live (ctrlFrzS < 0.10 s) controller (25 ms stagger grace):
                   ||(p_c_now - p_h_now) - Ry(dyaw)*(p_c_pre - p_h_pre)|| <= 0.08 m
                   angDeg(q_c_now, Ry(dyaw)*q_c_pre) <= 15.0 deg
   ```
   After `0.090 s` clean settlement, commits `applyPlayspaceYawShift(pendDyawRad)` to all live physical body IMUs and emits zero-PII `"recenter_shift"` in `_resets.jsonl`.

Real-signal verification (`072652` `E169` `[2504.304..2505.299 s]`): a real `56.3 ms` Quest Link freeze (`2504.749..2504.805 s`) ending in a `-15.15 deg` / `3.12 cm` catch-up snap while `CHEST` rotates produces `0` false `RECENTER_SHIFT` triggers.

---

## 4. Constants & Equations Table

| Symbol / Constant | Value | Code (`file:line @ ebd6b198b`) | Physical Reason / Bug Prevented | Provenance Report |
|---|---|---|---|---|
| `FiltersConfig.type` / `amount` | `"none"` / `0.0f` | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/config/FiltersConfig.kt:L8-L11` | Fresh-install `Filtering = OFF` prevents `+28 ms` smoothing desync and `+5.7..+7.2 deg` prediction overshoot (`0.00 ms` phase-lock). | [HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md](../../results/research/HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md) |
| `DESIRED_NT_RES_100NS` / `PROCESS_POWER_THROTTLING_*` | `5000` (`0.5 ms`) / `0x1 \| 0x4` -> `0` | `SlimeVR-Server/server/desktop/src/main/java/dev/slimevr/desktop/platform/windows/WindowsHighResTimer.kt:L23-L27, L94-L125` | Clears Win11 background `java.exe` timer throttling (`70.6 -> 161.6-200 Hz` server/HID cadence). | [TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md](../../results/research/TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md) |
| `softPacketAgeMs()` / `hardPacketAgeMs()` | `clamp(1.8*dt+8, 20, 55)` / `clamp(3.0*dt+20, 50, 120)` ms | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/trackers/Tracker.kt:L464-L477` | Rate-adaptive staleness keeps `50 Hz` Wi-Fi `BNO085` IMUs (`44/80 ms`) alive while catching `14-16 s` RF freezes (`50 ms` at `>= 100 Hz`). | [HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md](../../results/research/HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md) |
| `nominalDataIntervalMs` EMA | `alpha = 0.05f`, gate `dtMs in [1.0, 40.0]` | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/trackers/Tracker.kt:L410-L418` | Tracks true sensor period (`25-1000 Hz`) while ignoring freeze gaps `> 40 ms` and packet bursts `< 1 ms`. | [HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md](../../results/research/HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md) |
| `SENSOR_OFFSET_CORRECTION` (`protocol < 22`) | `R_z(-90 deg)` (`-HALF_PI`) | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/trackers/udp/TrackersUDPServer.kt:L441-L445, L484-L488, L692` | Pre-PR#480 uniform rotation causes exact `R_z(180 deg)` horizontal accel flip on official `sensorId=1` extension IMUs; normalized downstream by polarity guard. | [HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md](../../results/research/HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md) |
| `YZX_GIMBAL_FALLBACK_SIN_Z` / `PRESERVE_SIN_Z` | `0.95f` / `0.85f` (`boneUpY > 0.7f`) | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/trackers/TrackerResetsHandler.kt:L23-L24, L767-L786, L1112-L1136` | Prevents `134-180 deg` (`90.0 -> < 0.05 deg`) `resetFull()` yaw flip on sideways (`~90 deg` roll) trackers (`user1 134508`). | [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](../../results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md) |
| Fix A `armUpY` smoothstep | `smoothstep(0.50, 0.85, armUpY)` (signed) | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/trackers/TrackerResetsHandler.kt:L878-L897` | Prevents supine/UI-reach `resetYaw()` from swinging elbows `23-29 deg` into ribcage (`100657 L_UA -23.74 -> +5.01 deg`); overhead `armUpY < 0` stays `0.0`. | [ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](../../results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md) |
| `DspFilters.FTZ_THRESH` | `1e-20` | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/DspFilters.kt:L68, L75` | Flushes decaying IIR states before IEEE-754 subnormal range (`~1e-308`), preventing `7.3x` x86 FPU stall during quiet lying (`-70.7%`). | [SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](../../results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md) |
| `FrontEndSignalBus.FC_HZ` / `STALE_RECOVERY_WARMUP_S` | `3.0 Hz` / `0.25 s` | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/FrontEndSignalBus.kt:L22-L31` | Rejects `~6 Hz` skin/strap wobble while keeping rigid joint dynamics phase-matched across `aF` and `kF`; `0.25 s` silences dropout re-anchor transients. | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| `MAX_ACC_MPS2` / `MAX_K_FROB` / `MAX_W_HMD_DEG_S` | `35.0 m/s^2` / `250.0 s^-2` / `180.0 deg/s` (`tau = 40 ms`) | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/FrontEndSignalBus.kt:L26-L32, L298-L309` | Rejects clipped/impact spikes and fast HMD head-turn lever noise on `p_neck` (`3.6x` chest heading noise cut). | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| `COM_LP_FC_HZ` / `COM_HP_FC_HZ` / `COM_WARMUP_S` | `0.90 Hz` / `0.25 Hz` / `2.0 s` | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/OnlineTrackerPositionEstimator.kt:L68-L73, L1759-L1799` | Dual-band `LP4+HP2` `HMD p_neck <-> CHEST` CoM anchor without body-local EMA (avoids curved-walk centripetal bleed). | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| `gapResetS` (`zpFiltFiltExact`, `zpSvf4AndAccel`) | `0.15 s` (`fcHz = 4.2 Hz`) | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/DspFilters.kt:L418, L545, L594-L595` | Prevents filter ringing across packet/pause gaps in variable-`dt` zero-phase sweeps. | [SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](../../results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md) |
| `Y_STAND_TAU_S` / `Y_STEP_FRAC` / `Y_STEP_DWELL_S` | `15.0 s` / `0.12` / `2.5 s` (`>= 2` moves) | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/PostureAndStandingState.kt:L19-L23, L544-L584` | Smoothly tracks standing eye height and re-anchors floor/height shifts while preventing momentary crouch/jump latches. | [TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md](../../results/research/TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md) |
| `hmdOffHead` thresholds (`OH_WINDOW_S`, `OH_25HZ_CAP`) | `15 s` (`375` @ `25 Hz`), `hd < 0.03 m`, `hr < 2 deg`, `cRms >= 0.18/0.25`, `aRms < 0.04` | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/PostureAndStandingState.kt:L26-L33, L412-L423` | Acyclic HMD-on-desk detection active even when `AutoHeading` is OFF (`OTPE`/`Spine`/`OME`/`LegTweaks` protected). | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| Polarity Stage-1 bandpass & warmup | `0.30..3.0 Hz` (`SVF4+HP1`), `0.60 s`, `50 Hz`, `nExc >= 100`, `nBouts >= 2` | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/TrackerAccelPolarityMonitor.kt:L32-L64, L459-L583` | `4-op R_z` live detection with `0.60 s` HMD HPF warmup achieves `0/39 > 0.5 deg` parity and catches `user1` `< 22` `Rz180` with `0` FPs. | [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](../../results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md) |
| Polarity Stage-2 seated-kick gate & reprobe | `||j|| >= 0.20`, `ratio in [0.40, 2.50]`, `cnt >= 100`, `max = 300`, `cooldown = 10.0 s` | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/TrackerAccelPolarityMonitor.kt:L66-L76, L711-L810` | Stops seated leg kicks (`user1 060210-02`/`063513-01`) from exhausting Stage-2 budget into permanent `STAGE_UNRESOLVABLE`. | [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](../../results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md) |
| `IKMATH_O24_TO_IKDEFAULTS_O24` | `24/24` verified LUT (`3 -> 2`, `9 -> 1`, ...) | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/IkDefaults.kt:L179-L192` | Exact bijection between Stage-0B `IkMath` `O_24` indexing and live `Tracker.accelPolarityOp` indexing (`user1 134508`). | [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](../../results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md) |
| `DR_HOLD_STALL_S` / `BIT_FREEZE_STALL_S` / `PRECUT_FROZEN_S` | `0.055 s` / `0.05 s` / `0.25 s` (`DR_COS = 0.999657`, `tol = 8%`) | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/HmdRecenterGuard.kt:L51-L52, L62-L66, L734-L805` | Rejects `56-172 ms` Link/VRLink freezes & screw-extrapolation catch-up snaps (`072652 E169`) and `>= 0.25 s` re-don snaps. | [HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md](../../results/research/HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md) |
| `CONFIRM_WINDOW_S` / `SE2_TILT_MAX_DEG` / `SE2_SETTLE_RATE_DEG_S` / `SNAPBACK_OMEGA_DEG_S` | `0.090 s` / `6.0 deg` / `35.0 deg/s` / `250.0 deg/s` (`> 1.5 deg`) | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/HmdRecenterGuard.kt:L67-L71, L80, L838-L975` | Rigid gravity-aligned `SE(2)` settlement & snapback/reversal veto eliminates wireless hitch false recenters (`0/41` FP). | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| `JUMP_POS_M` / `JUMP_ROT_DEG` / `IMU_STILL_MAX_ROT_DEG` | `0.15 m` / `15.0 deg` / `10.0 deg` | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/HmdRecenterGuard.kt:L43-L48` | Separates playspace recenter cuts from genuine body turns while preserving `0` false shifts across `13.38 hr` corpus. | [HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md](../../results/research/HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md) |
| `CTRL_G1_FREEZE_S` / `CTRL_SE2_MAX_POS_M` / `ROT_DEG` / `STAGGER_S` | `0.10 s` / `0.08 m` / `15.0 deg` / `0.025 s` | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/HmdRecenterGuard.kt:L72-L75, L609-L732` | Cross-checks live non-frozen controllers for rigid `SE(2)` agreement with `25 ms` pipe-stagger grace. | [LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md](../../results/research/LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md) |
| `isShinTibialBow` / inward-`-Z` PCB flip | `horizR > 0.012 m`, `dot < -0.15 * horizR` | `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/IkStatusSnapshotBuilder.kt:L579-L594` | Flips inward-`-Z` DIY PCB preview normal outward without mis-flipping outer-ankle trackers under tibial bow. | [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](../../results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md) |

---

## 5. Edge Cases, Hardware Failure Modes & Verified Invariants

### 5.1 Hardware & Protocol Failure Modes Defended

1. **Pre-PR#480 (`protocol < 22`) wired I2C extension `Rz180` flip (`user1 6T`, `134508`):**
   - `TrackersUDPServer.kt:441-445, 484-488` applies uniform `R_z(-90)` to `< 22` packets, inverting official `BOARD_SLIMEVR` `sensorId = 1` extension IMUs by exact `R_z(180 deg) = diag(-1, -1, +1)`.
   - Live `TrackerAccelPolarityMonitor` isolates the bad slot in Stage 1, confirms `Rz180` via lazy 21-ch Stage 2, and calls `onAccelPolarityStateChanged` (`IkHeadingManager.kt:942-961`) using `preservePrior = true` so already-learned straps verify instead of wiping.
   - Batch Stage 0B reads lossless `getRawAcceleration()`, solves full `O_24` (`0..23`) or detects improper `-O_24` (`det = -1`) reflections, and hands off via `IKMATH_O24_TO_IKDEFAULTS_O24`.
   - **WP1 Repeat-Cal Survival:** Short inconclusive repeat calibrations (`evaluated == false`) leave confirmed ops and confirmed reflection quarantines untouched; only affirmative 3D identity evidence reverts a confirmed op back to `0`.
   - **Firmware Upgrade & Rebind:** `TrackersUDPServer.kt:88-93, 116-121, 257-260` resets polarity (`hwGen++`) when `protocolVersion` or `imuType` changes; `TrackerAccelPolarityMonitor` detects `protoChanged || hwGenChanged` on same-object bindings and preserves `accelPolarityConfirmedQuarantine` across manual role rebinds while re-probing unconfirmed Stage-1 quarantines.
2. **Stock `SMOOTHING` / `PREDICTION` / `yawResetSmoothTime` desync (`user2 003607`):**
   - `Tracker.getPhysicsRotation()` bypasses all three filters unconditionally (`0.00 ms` phase-lock with `writeWorldAcceleration`), while `IkStatusSnapshotBuilder.computeFilteringWarning()` (`L111-131`) alerts the user in the GUI whenever `filters.type != NONE || yawResetSmoothTime > 0.01f`.
3. **Keepalive & rotation-only freshness spoofing:**
   - `UDPPacket10PingPong` (`TrackersUDPServer.kt:492-500`), HID info/status packets (`HIDCommon.kt:441`), and HID reattach (`DesktopHIDManager.kt:70`, `AndroidHIDManager.kt:79`) NEVER call `dataTick()`.
   - Rotation-only packets (`HID type 4` quat+mag, `UDPPacket17RotationData`) call `dataTick(hasAccel = false)` so `accelReceiptTickNs()` never spoofs stale accelerometer streams as fresh.
   - *Subtle verified nuance:* `Tracker.setAcceleration(vec)` (`Tracker.kt:852-854`) also stamps `lastAccelTickNs`, and `TrackerAccelPolarityMonitor.updateFromSkeleton` (`L319-320`) currently gates on `lastDataTickNs <= hardPacketAgeMs(tr)` whereas `FrontEndSignalBus` (`L570-590`) and `IkCaptureBuffer` (`L215-232`) enforce both `lastDataTickNs` and `accelReceiptTickNs()`.
4. **Mixed 6-DoF optical trackers & `< 6T` / `8T` physical foot topologies:**
   - External 6-DoF trackers (Vive/Tundra/OSC/VMC: `isExternal6DofOpticalFlag == true`) are excluded from body IMU accel edges, `HmdRecenterGuard` body-still checks, and `StayAligned` suppression so zero-drift optical bones are never corrupted.
   - On `< 6T` or non-SHARK slots (physical `LEFT_FOOT`/`RIGHT_FOOT`, forearms, shoulders, neck, separate `upperChestTracker`), `isTrackerControlledBySharkOperational` returns `false`, letting stock `StayAligned` run with SHARK's `getDownstreamYawRadForTracker(t)` (`ahRad + omRad`, `IkHeadingManager.kt:675-712`) so physical feet track SHARK shin yaw instead of twisting backward (`user2` 3-layer foot bug).
5. **`HIP` RF dropout (`120851` `42.5 s` sit-on-tracker disconnect):**
   - `HumanSkeleton.updateSpineTransforms()` (`L927-935`) falls back to live `waistTracker` (`status.sendData == true`) whenever `hipTracker?.status?.sendData == false`, keeping pelvis rendering live without contaminating `FrontEndSignalBus` slot `0` history.
6. **Wireless HMD freezes, VRLink screw extrapolation & fast `500-950 Hz` servers:**
   - `HmdRecenterGuard` gates freeze detection on wall-clock duration (`!poseChanged` + `BIT_FREEZE_STALL_S = 0.05 s`, `DR_HOLD_STALL_S = 0.055 s`, `PRECUT_FROZEN_S = 0.25 s`) rather than raw tick counts, preventing `500-950 Hz` servers from misclassifying repeated `90 Hz` HMD frames as freezes.
   - `172 ms` VRLink constant-screw extrapolation catch-up snaps and `56.3 ms` Quest Link freezes (`072652 E169`) are caught by `preHoldS >= 0.055 s`, body-IMU motion (`>= 10 deg`), controller `SE(2)` check, and the `90 ms` settlement + `250 deg/s` snapback veto.
7. **`pauseTracking` isolation & `< 0.15 s` ring flush (`IkHeadingManager.kt:735-750, 1085-1099`):**
   - While `skeleton.getPauseTracking()` is true, every front-end, estimator, and shift/swap module freezes, downstream bone rotations and `headBone.updateWithConstraints(false)` are skipped, and `HumanSkeleton.updatePose()` returns before `legTweaks`/`localizer`.
   - On unpause (even `< 0.15 s`), `onUnpauseTracking()` flushes `frontEndBus`, `sharedRawPoseRing`, `postureState`, `hmdRecenterGuard`, and `trackerPositionEstimator`, preventing stale pre-pause samples from mixing into active motion.
8. **Master SHARK ON/OFF bypass & Reset All Learned State (`IkHeadingManager.kt:481-581, 1320-1356`):**
   - Turning `sharkEnabled = false` cleanly resets all estimators and deduplicates all known trackers (including `server.allTrackers`, `fallbackTrackersOverride`, feet, and `TIMED_OUT` trackers) via `IdentityHashMap` to call `resetAccelPolarity()` and restore stock `StayAligned.hideCorrection` while preserving saved disk offsets in `ik_heading_config.yml`.
9. **Pass-1 / Pass-2 `Constraint.kt` holonomy & `kotlinc` `-Xvalue-classes` lowering (`HumanSkeleton.kt:621-635, 1256-1434, 1697-1884`):**
   - Pre-Pass-1 local rotations (`preConstraintArmLocalRots[8*4]`, `preConstraintSpineLowerLocalRots[12*4]`) are saved zero-alloc before Pass 1 and restored only when `didSpineIkModifyBones()` triggers Pass 2, enforcing exact single-pass equivalence (`<= 0.052 deg` FP32 floor) and skipping Pass 2 completely when spine IK is idle (`-6.6..-7.4 us`, `-10,008 B/tick`).
   - `applyExtendedSpineAndPelvisPrimitive` accepts primitive `Float` parameters (zero value-class `Quaternion` parameters) to avoid a `kotlinc` `-Xvalue-classes` duplicate-`aload` register-lowering bug.
   - `syncUpperChestDerivedArmBonesFromUpperChest()` runs after both AutoHeading and Spine IK so shoulder/untracked arm bones never lag on drifted chest rotations.

### 5.2 Verified Release Invariants (`ebd6b198b`)

- **Hot-path allocation & latency:** `0 B/tick` on `FrontEndSignalBus`, `PostureAndStandingState`, `TrackerAccelPolarityMonitor`, `HmdRecenterGuard`, and `HumanSkeleton` extended-model recompute; `50k` soak = `12.471 / 13.920 us/tick`; `0` `Ref$*` closure boxes; all methods `<= 4,043 B < 7,000 B` C2 JIT ceiling (`231/231` classes); `0` Android API 26 violations in `:server:core`.
- **Structural stretch:** `0.000000 mm` in `50k` soak & `27/27` CMU SIL; `0.000534 mm` max across `42/42` (`7,641,536` frames) continuous corpus.
- **Polarity & Recenter corpus gates:** `0/39 > 0.5 deg` live polarity parity; `6/6` real `user1 134508` repeat-cal survival; `0/41` false `HmdRecenterGuard` triggers; `979/979` JUnit PASS.

---

## 6. Key Discarded `NO-GO` Alternatives & Physical Walls

| Discarded Idea / Physical Wall | Measured Evidence & Root Cause | Provenance Report |
|---|---|---|
| **Heavy paired-lock `(q, a)` snapshot rewrite in `Tracker.kt` / `HIDCommon.kt`** | `+354 L` / `+67 L` only guarded a `~100 ns` inter-field skew buried 4-5 orders of magnitude beneath `2-12 ms` wireless jitter and separate-packet UDP; trimmed `-80.1%` (`532 -> 106 L` pre-WP1) to the minimal independent `lastAccelTickNs` contract. | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| **Stock SlimeVR `SMOOTHING` / `PREDICTION` into physics** | `012120`: `+28 ms` smoothing desync + `+18 ms` SteamVR lag; `034757`: `Prediction 10-20%` added `-24..-36 ms` lag, `4.3-5.0 cm p95 / 8.6 cm peak` overshoot, `3.1x` quiet jiggle; `user2 003607` (`smoothing 0.2`) collapsed `OTPE` `5/5 -> 1/5 GREEN`. | [HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md](../../results/research/HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md) |
| **Calling `winmm.timeBeginPeriod(1)` alone on Windows 11** | Win11 `PROCESS_POWER_THROTTLING` ignores timer resolution on windowless child `java.exe`, capping `VRServer` and `DesktopHIDManager` at `~70.6 Hz` until `SetProcessInformation` explicitly clears `0x1 \| 0x4`. | [TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md](../../results/research/TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md) |
| **Delaying HMD by `+6.1..+8.6 ms` IMU lag** | Rejected in Blind-Spot Audit; keep HMD un-delayed (`p_neck` stays zero-delay). | [LESSONS_LEARNED.md](../../LESSONS_LEARNED.md) |
| **Merging `OME` `50 Hz` Butterworth into `FrontEndSignalBus` `Crit4`** | `|H(2 Hz)| = 0.999` (Butterworth) vs. `0.480` (`Crit4`), a `2.08x` passband mismatch (`B2.2` verified non-merge). | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| **2nd/3rd-derivative (`SG4`/`FD4`) or `>= 6-10 Hz` `SVF4` on wireless ZOH streams** | `7.0-9.8%` orientation repeats and `10-25%` accel repeats invert poke SNR (`SG4` `0.38`, `FD4` `0.34`; even packet-dedup `0.68`/`0.43`) and alias at `64 Hz` (`-84.8..-107.8 ms` at `10 Hz`); keep `3.0 Hz` live `SVF4` and `4.2 Hz` `zpSVF4`. | [K9_FINAL_PHYSICS_INNOVATION_AUDIT.md](../../results/research/K9_FINAL_PHYSICS_INNOVATION_AUDIT.md) |
| **External JVM linear algebra libraries (`EJML`, `JOML`, `oJalGo`)** | Violate `server/core/build.gradle.kts` freeze, add `+550..700 KB` JAR bloat, complicate Android API 26/R8, and still require stateful wrapper pooling; internal zero-alloc `DspFilters`/`IkMath` cut `1 Hz` allocs `-99.2%`. | [SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](../../results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md) |
| **Expanding uncalibrated live polarity search from `4-op R_z` to all `24` `O_24` ops** | Inflates live FP surface and search memory (`-6,752 B` saved); `4-op R_z` catches `4/4` `user1` `HIP=Rz180` live (`0` FP) while batch Stage 0B seeds full `0..23` `O_24`. | [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](../../results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md) |
| **Compensating improper `-O_24` (`det = -1`) reflections** | Left-handed reflection breaks right-handed lever-arm kinematics and is non-unique under 2D planar motion (requires rank-3 3D excitation to detect); strict quarantine is mandatory. | [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](../../results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md) |
| **Reading `getAcceleration()` inside calibrators or conflating attempted Stage 0B with affirmative identity** | `getAcceleration()` blinds Stage 0B on quarantined slots and hides pre-confirmed ops; conflating attempt with identity erased `HIP Rz180` on short `35 s`/`48 s` repeat calibrations (`134508`). | [ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](../../results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md) |
| **Raw `VRServer` tick-count freeze/staleness gates & `20 ms` fixed ceiling** | `hmdFrozenStreak >= 3` latched `~100%` `RFLAG_BAD_BASE` on `500-950 Hz` servers; `20 ms` ceiling muted `50 Hz` IMUs. All freshness/freeze gates must be wall-clock (`dt`/s) or `tps`-adaptive. | [HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md](../../results/research/HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md) |
| **Using `abs(armUpY)` in Fix A or replacing `EulerOrder.YZX` globally** | `abs(armUpY)` applies inverted-sign `-stance_dy` twist on overhead reaches (`130-180 deg`); global `YZX` replacement breaks stock SlimeVR upright reset parity. | [ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](../../results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md) |
| **Physical Wall: Small (`< 15 cm` / `< 15 deg`) HMD playspace recenters** | Unobservable while SteamVR's pipe omits OpenVR `801/804/808` / `eTrackingResult` recenter events. | [LESSONS_LEARNED.md](../../LESSONS_LEARNED.md) |
| **Physical Wall: Inward-`-Z` inner-ankle DIY PCB 3D preview** | Wire protocol carries no PCB-face bit; an inward-`-Z` inner-ankle PCB is geometrically indistinguishable from an outward-`+Z` outer-ankle PCB under tibial bow (`isShinTibialBow`). | [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](../../results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md) |
| **Physical Wall: Elevated standing-swing Case C & `yStand` latch (`S1`, `+0.45 m`)** | Holding `>= 1.5 s` upright straight-leg dwell on an elevated VR swing latches `yStandM` upward (`+32..+51 cm`) because downward re-anchor requires `2.5 s` uninterrupted `veryUpright` stance (documented open hardening item). | [TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md](../../results/research/TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md) |

---

## 7. Cross-Links

- **Architecture Hub:** [README.md](../README.md) | [HUMAN_PHYSICS_GUIDE.md](../HUMAN_PHYSICS_GUIDE.md)
- **Next Design Chapter:** [02_fast_observers_and_straps.md](02_fast_observers_and_straps.md) (consumes `FrontEndSignalBus`, `PostureAndStandingState`, `TrackerAccelPolarityMonitor`, and `HmdRecenterGuard`)
- **Primary Source & Audit References:** [CODE_MAP.md](../../CODE_MAP.md) | [LESSONS_LEARNED.md](../../LESSONS_LEARNED.md) | [DEVELOPMENT_STORY.md](../../DEVELOPMENT_STORY.md) | [REFERENCES.md](../../references/REFERENCES.md)
- **Key Research Provenance:** [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) | [HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md](../../results/research/HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md) | [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](../../results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md) | [ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](../../results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md) | [SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](../../results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md)
