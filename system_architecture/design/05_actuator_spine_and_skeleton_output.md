# Chapter 5: Heading Actuator, Rigid 3D Cosserat Spine & Skeleton Output (`alpha/v2`)

> **Target Codebase:** `SlimeVR-Server` (`origin/alpha/v2 @ ebd6b198b`, tag `v21.1.2-shark-alpha-v2`)
> **Primary Modules:** `HeadingActuator.kt` (`1,199 L`), `YawGaugeLedger.kt` (`141 L`), `TrackerResetsHandler.kt` (`1,277 L`), `AnalyticalSmoothSpine.kt` (`1,062 L`), `HumanSkeleton.kt`, `LegTweaks.kt` (`1,513 L`), `BodyHeading.kt` (`112 L`)
> **Cross-Links:** [Architecture Index](../README.md) | [Human Physics Guide](../HUMAN_PHYSICS_GUIDE.md) | [Ch 1: Front-End & Guards](01_frontend_and_guards.md) | [Ch 2: Fast Observers & Straps](02_fast_observers_and_straps.md) | [Ch 3: Seated Drift & Online Mounting](03_seated_drift_and_online_mounting.md) | [Ch 4: Background Reference & Arms](04_background_reference_and_arms.md) | [Ch 6: Calibration, Swaps & Phase 2 Roadmap](06_calibration_swaps_and_phase2_roadmap.md) | [Code Map](../../CODE_MAP.md)

---

## 1. Architecture Role & Layer Boundaries

Chapter 5 governs the **strictly downstream actuation and rigid-kinematics output stage** executed every `200 Hz` tick on `@VRServerThread`. Everything upstream of this boundary (raw sensor capture, `FrontEndSignalBus`, `OTPE`, `Svf4FastObserver`, `SeatedLyingDriftEstimator`, `OnlineMountingEstimator`, `BackgroundReferenceEstimator`) operates on unfiltered, pre-heading, pre-spine kinematics (`Tracker.getPhysicsRotation()`). Everything inside this layer fuses those estimates into continuous, bumpless, strictly rigid **`SO(3)`** bone rotations (`0.000000 mm` bone stretch, Hard Law #1), resolves `Constraint.kt` single-pass holonomy, and hands off clean world bones to `LegTweaks`, computed trackers, and SolarXR output.

```text
Upstream Estimators (Raw Unfiltered Physics Frame)
  Svf4FastObserver (0..6)   BackgroundReferenceEstimator (lsPub7x7 + armDiagPrec[2])
  SeatedLyingDrift (0..8)   OnlineMountingEstimator (mHat 0..6)   YawGaugeLedger (om_yaw_comp)
         \                           |                               /
          v                          v                              v
+---------------------------------------------------------------------------------+
| HeadingActuator.kt (1,199 L)                                                    |
|  - Dual decoupled trajectories: online[7] (causal) vs applied[9] (displayed)    |
|  - 7x7 Woodbury + SPD Cholesky blendBody() [torsoSupport = 0.0 (V3 decoupled)]  |
|  - 1D optical-HMM advanceArm() [per-hand armEpoch, retainAcquisition, RF HOLD]  |
|  - HOLD-not-zero envelope + C^1 continuous slews + om_yaw_comp conjugation      |
+---------------------------------------------------------------------------------+
                                     |
                                     v
+---------------------------------------------------------------------------------+
| HumanSkeleton.updatePose(nowNs) 12-Step 1-Frame Waterfall                       |
|  StayAligned (per-slot) -> preUpdatePose -> updateTransforms (HIP->WAIST) ->    |
|  applyAutoHeadingDownstream (recomputeExtendedModels + syncShoulders) ->        |
|  updateBones (save preConstraint arrays) -> Pass-1 updateWithConstraints ->     |
|  applySpineIk (M2c Cosserat SO(3) + restore lower/arms) ->                      |
|  gated Pass-2 updateWithConstraints (if didSpineIkModifyBones) ->               |
|  updateComputedTrackers -> LegTweaks (seated blend + floor jump) -> postUpdate  |
+---------------------------------------------------------------------------------+
```

### Strict Layer Boundaries
- **Zero upstream self-feedback:** Downstream bone rotations (`setRotationRaw` / `setRotation`) NEVER write back into `Tracker._rotation`, `TrackerResetsHandler` fixes, or `FrontEndSignalBus`.
- **Pre-BgRef causal firewall:** `OnlineMountingEstimator` (`OnlineMountingEstimator.kt:490`) reads strictly `HeadingActuator.getOnlineAppliedYawDeg(slot)` (`online[0..6]`), never `applied[0..8]`, breaking the `234658` mounting-heading feedback loop ([BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md](../../results/research/BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md)).
- **`alpha/v2` clean-room shift:** Legacy `v1` `AutoHeadingRecovery.kt`, `TinyOri`, `HighDisturbanceTrackerFilter` (`K9`), `bgDelta`, `bgLiveDiag[7,8]`, and `lsPub9x9` are **completely retired** (`0` occurrences in `ebd6b198b`).

---

## 2. Inputs, Outputs, State Contracts & Concurrency / Memory Model

### 2.1 Dual Decoupled Trajectories (`HeadingActuator.kt:29-31, 105-111`)
Instead of `v1`'s additive `onlineApplied + bgDelta` split (which risked double-counting when background paused and required explicit `bgLiveDiag[7,8] = 0` hacks), `HeadingActuator` owns two separate pose-thread arrays:

| Array | Length | Consumers | Mutated By |
|---|---:|---|---|
| `online` (`onlineTarget`) | `7` (`0..6` body only) | Causal downstream observers via `getOnlineAppliedYawDeg(slot)` (`L306`) and `getOnlineAppliedYawDegCopy(out9)` (`L310-314`), notably `OnlineMountingEstimator` | `fastStep()` in `ingestPreHeadingFromSkeleton()` (`L688-693`), `predictSeated()` (`L582`), reset/equalize hooks (`L443, 470, 607, 651`) |
| `applied` (`target`) | `9` (`0..6` body + `7..8` arms) | Displayed skeleton via `cacheAngles()` (`L1038-1057`) -> `applyDownstream()` (`L1061-1088`), `AnalyticalSmoothSpine` (`getAppliedYawRad`, `L304`), `BgRef.setAppliedArmState()` (`L1055`) | `backgroundStep()` (`L985`) OR `fastStep()` (`L992`) in `stepHeading()`, `advanceArm()` (`L1016`), `predictSeated()` (`L580`), reset/equalize/clear hooks (`L442, 454-455, 468, 606, 650`) |

- **Structural bumpless body handoff (`chooseBackground`, `L869-891`):** Whenever `blendBody()` activates slots in `fusionMask`, line `L890` clears them from fast display (`displayFastMask = displayFastMask and fusionMask.inv()`). Inside `stepHeading()` (`L984-993`), each allowed slot executes exclusively `backgroundStep(...)` OR `fastStep(...)`, while `blendBody()` anchors `fused[k] = wrapDeg(applied[k] + confidence * change)` (`L846`) directly at current `applied[k]`.
- **Structural arm decoupling:** `blendBody()` solves only the `7x7` body matrix `r.lsPub7x7` (`L756, L783`) and `online` has length `7`. Arms (`7..8`, with `TinyOri` retired) have no fast `SVF4` observer and are driven strictly by 1D optical-HMM `BgRef` publications in `advanceArm()` (`L926-954`) plus `SeatedLyingDriftEstimator` (`L580`).

### 2.2 Lock-Free `YawGaugeLedger.kt` (`141 L`) & `TrackerResetsHandler` Seqlocks
- **`YawGaugeLedger` (`YawGaugeLedger.kt:10-141`):** Holds `mHatRad[9]` and `omYawCompRad[9]` (`MOUNT_SLOTS = 7`, `EPS_RAD = 1e-5`). Writers synchronize on `writeLock` (`L18`) and bracket updates with `@Volatile seq++ ... seq++` (odd = write in progress). Readers (`getMHatRad`, `getOmYawCompRad`, `copyOmYawCompRad`, `effectiveAppliedYawRad`, `effectiveEstimatorYawRad`) spin lock-free with `0 B/tick` allocation; `getOmYawCompRad` fast-exits on `!hasNonZeroComp` (`L109`).
- **Reset-tier bookkeeping (`YawGaugeLedger.kt:34-96`, `IkHeadingManager.kt:520-556, 1155-1244`):**

| Event / Reset Tier | `calibratedMode` | `mHatRad[0..8]` | `omYawCompRad[0..8]` | Key Side Effect |
|---|---|---|---|---|
| **Yaw reset (uncalibrated)** | `false` | Preserved | Latched to `mHatRad[s]` (`\|mh\| > 1e-5`) | Synced into `BgRef` via `setOmYawCompFromLedger` (`L1242`) |
| **Yaw reset (calibrated)** | `true` | Preserved | `0.0` (`hasNonZeroComp = false`) | `HumanSkeleton.kt:2437-2438` injects `extraYawOffsetRad` directly into `resetYaw()` |
| **Full reset** | `false` | Cleared (`0.0`) | Cleared (`0.0`) | Resets all estimators; calls `legTweaks.resetFloorLevel()` if `!localizer.getEnabled()` |
| **Mounting reset (manual / Auto-Mount)** | `sharkCalibrated` | Cleared (`0.0`) | Cleared (`0.0`) | Pure manual `MOUNTING_ONLY` (`yawResetIncluded = false`) preserves world yaw anchors |
| **Master SHARK / mode toggle** | Updated | Preserved | Cleared (`0.0`) | Keeps learned `mHat` intact without stale comp |
| **Single-slot reset (`0..6`)** | Unchanged | `mHatRad[slot] = 0.0` | `omYawCompRad[slot] = 0.0` | Recomputes `hasNonZeroComp` |

- **`TrackerResetsHandler` (`TrackerResetsHandler.kt:36-47, 203-214, 322-379, 437-521`):** Protects `gyroFix`, `mountRotFix`, `yawFix`, `constraintFix`, `attachmentFix`, `mountingOrientation`, `tposeDownFix`, and cached left factor `cachedLeftFix = constraintFix * yawFix * mountRotFix.inv() * gyroFix` under `StampedLock fixLock` + `fixWriteLock`. Readers use optimistic `tryOptimisticRead()` (`64`-spin yield, `512`-spin read-lock fallback). `copyRightMountRotD(out4)` evaluates full FP64 `R_right = [mountingOrientation if !isHmdHead] * attachmentFix * mountRotFix * tposeDownFix` with `0 B` allocation (`< 1e-11 m` `OTPE` strap transport across room turns).
- **Zero-alloc `200 Hz` scratch contracts:** `HumanSkeleton` pre-allocates `preConstraintArmLocalRots = FloatArray(8 * 4)` (`L239`), `preConstraintSpineLowerLocalRots = FloatArray(12 * 4)` (`L249`), and `extOmW7`/`extOmY7`; `HeadingActuator`, `AnalyticalSmoothSpine`, and `LegTweaks` allocate **`0 B/tick`** on active `200 Hz` ticks (`12.471 / 13.920 us/tick` 50k soak).

---

## 3. Step-by-Step Physics & Exact Equations

### 3.1 `HeadingActuator.kt`: `7x7` Woodbury Fusion, `V3` Decoupling, `HOLD`-Not-Zero & `C^1` Slews

1. **Fast servo shaping (`HeadingActuator.kt:65-93, 688-710`):**
   - `boundedStep(current, error, gain, limit) = wrapDeg(current + clamp(gain * error, -limit, +limit))`.
   - `reducing(hold, step) = (hold * step < 0.0)` (strictly moves back toward zero, immune to `+-180 deg` sign wraps).
   - `fastTarget(hold, observed, support, unwind, strong)` shapes `magnitude = |observed|` through a continuous deadband:
     ```text
     low    = clamp((magnitude - 3.2) / 4.5, 0, 1)
     small  = (magnitude - 2.4 * (1 - 0.5 * low)) * low
     base   = small + ramp(13.5, 20.5, magnitude) * (magnitude - small)
     shaped = base + strong * (magnitude * ramp(3.0, 6.0, magnitude) - base)
     ```
     (`strong = clamp((unwind - 0.45) / 0.55, 0, 1)` only for `k <= 4 && info >= 600.0`). Non-reducing steps take `hold + support * step`; reducing steps attenuate by `confidence / (confidence + 0.20)` where `confidence = support * unwind` (`HOLD` when `<= 0`).
   - `fastStep(hold, target, boost, dt)` steps with `gain = 0.12 * dt` (`MHE_GAIN`) and rate ceiling `speed = 0.5 + boost * ramp(8.0, 15.0, |err|) * ramp(10.0, 15.0, |target|)` deg/s (`boost` scaled by `1 + 2 * unwind` on displayed fast when `fast.moving`, unboosted on `online[]`).
2. **Smooth `w_strap` congruence scaling & `V3` decoupled `blendBody` (`BodyHeading.kt:15-38`, `HeadingActuator.kt:739-846`):**
   - Merges online edge eigenvalues `copyOnlineGreenMinEig9(strength)` with slip-clean `BgRef` `r.minEigBg[e]` (`0.0` if `isEdgeSuspectedSlip(e)`).
   - Smooth cubic Hermite ramp (`MIN_STRAP_EIG = 3.0`, `GREEN_MIN_EIG_BG = 12.0`):
     ```text
     strap(x) = smoothstep((x - 3.0) / 9.0) = 3u^2 - 2u^3,  u = clamp((x - 3.0) / 9.0, 0, 1)
     w[2]     = 1.0                                                     (CHEST)
     w[0]     = max(strap(hasWaist ? max(s8, min(s0, s1)) : s8), loop)  (HIP)
     w[1]     = hasWaist ? max(strap(max(s1, min(s8, s0))), loop) : 0.0 (WAIST)
     w[k]     = min(w[parent[k - 1]], strap(s[k - 1]))                  (k in 3..6: thighs -> HIP, shins -> thigh)
     ```
   - **`V3` decoupling (`HeadingActuator.kt:748`):** `Svf4FastObserver.kt:720-729` passes `torsoSupport > 0` (`loop = torsoSupport * ramp(0.0, 1.5, min(s8, s0, s1))`), whereas `HeadingActuator.blendBody()` calls `BodyHeading.strapWeights` with **`torsoSupport = 0.0`** (`loop = 0.0` identically), eliminating the `234953 WAIST +0.207 deg` regression for a `7W/0L` Normal Pareto win ([ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md)).
   - **Symmetric PSD congruence + `7x7` Woodbury + SPD Cholesky (`L754-802`):**
     - Eligible slots satisfy `allowed` bit set, finite `psiBgDeg`, `sigma in [0, 15]`, `w > 0`, `lsPub7x7[k,k] > 0`, and (`OBS_OBSERVED` or (`OBS_BRIDGED && w >= 1.0 && sigma <= 12.0`)).
     - Congruence scaling preserves positive semidefiniteness:
       ```text
       I_scaled[i, j] = 0.5 * (lsPub7x7[i, j] + lsPub7x7[j, i]) * sqrt(w[i] * w[j])
       ```
     - Causal live prior per slot (`LIVE_FLOOR = 1 / (15 deg)^2`, `LIVE_CAP = 1 / (6 deg)^2` rad^-2):
       ```text
       support       = (obs != null && anchorMask[i]) ? 0.15 * obs.gain[i] * obs.info[i] : 0.0
       weight        = LIVE_FLOOR + support
       liveWeight[i] = LIVE_CAP * weight / (LIVE_CAP + weight)
       liveMean[i]   = online[i] + (support / weight) * wrapDeg(obs.angle[i] - online[i])
       historical[i] = r.psiBgDeg[i] - compensation[i] * RAD_TO_DEG
       ```
     - Temporal prediction & solve: `q = 0.49 * DEG_TO_RAD^2 * age` (`CONTROL_NOISE_SQ = 0.70^2` deg^2/s) -> `IkMath.woodburyInfoPredictInPlace(7, I_scaled, q, predicted, ...)` -> adds `liveWeight[i]` (anchored) or `LIVE_FLOOR` (unanchored) to diagonal -> `IkMath.solveSpdCholeskyInPlace(7, matrix, rhs, delta, chol)`.
   - **Reducing-step & bridge contradiction veto (`L814-846, 912-922`):**
     - Reducing steps (`applied[k] * change < 0`) require `w[k] >= 1.0`, non-opposed fresh fast obs (`change * wrapDeg(obs.angle[k] - applied[k]) >= 0`), and `confidence = measured * ramp(12.0, 4.0, sqrt(sigma^2 + 0.49 * age))` (else removed from `anchors` -> `HOLD`).
     - Non-reducing `OBS_BRIDGED` slots with fresh fast obs are vetoed (`confidence = 0`) if they oppose or under-request `fastStep`.
     - Inside `backgroundStep()` (`L912-922`), reducing steps clamp `applied[k]` at `obs.angle[k]` so cached reductions cannot overshoot past fresh observations.
   - **Caching & continuous body slew (`L869-908, 980`):** `chooseBackground()` caches `fusionMask`/`fused` for `1.0 s` unless `solveSeq`, `allowed`, `observation.sampleNs`, or `strapEstimator.headingRevision` changes. `backgroundStep()` (`L902-907`) applies `gain = 1 - exp(-dt / 2.0)` capped at `0.5 + boost` deg/s, where `measured = (r.obsState[k] == OBS_OBSERVED ? ramp(5.0, 2.5, sigma) : 0.0)` and `boost = max(1.25 * measured, 3.0 * agreement) * ramp(4.0, 10.0, |err|) * ramp(2.0, 4.0, |err| / max(sigma, 1.0))` (up to `3.5 deg/s` total; uncorroborated `OBS_BRIDGED` slots with `agreement == 0` get `boost = 0.0`).
3. **`HOLD`-not-zero invariant (`L337-338, 587-591, 664-673, 700, 720-721, 961-994`):**
   - `PAUSED_POSTURE` (`offHead || fast.seated`), `PAUSED_TRACKING`, `PAUSED_CALIB`, `stabilizing`, quiet/non-moving frames (`!motion`), sideways gaze (`|wrapDeg(relativeGaze - chestReference(obs))| > 18.0 deg`, `0.40 s` debounce; using `obs.angle[2]` when accepted so large chest rescues never fake a glance), and uncorroborated zero-evidence slots (outside `roomMask` or `!result.accepted[k]`) all **HOLD `applied[k]` verbatim** (`applied.copyInto(target)`), eliminating the `v1` `30-37 deg` bleed-to-zero failures.
4. **1D Arm Servo (`advanceArm`, `L926-954`), `retainAcquisition` & Transient RF HOLD vs Retirement (`L186-239, 965-1036`):**
   - `syncArmEpochs()` checks independent `bg.getArmEpoch(side)` (`armEpochLeft`/`armEpochRight`); mismatch resets only that side (`retainAcquisition = false`).
   - `retainAcquisition = true` (preserving `acquired` and monotonic `evidence` while clearing `sequence = -1, active = false`) is used on pause, calibration pause, HMD stabilize, recenter shift, sit transitions, and worn/gap interrupts, preventing re-acceptance of already-spent optical observations (`59.600 s` bug). `retainAcquisition = false` runs on full/yaw/mounting resets, calibration-mode toggle, clear, equalize seed, optical exclusion, and per-hand epoch bumps.
   - `Arm.accepts()` (`L208-238`) enforces one-shot admission (`source > evidence` strictly monotonic, `0 <= source <= windowEndTSec`, `armCtrlActiveMask` set, `armGuardHeldMask` clear, `armDiagPrec > 0`, `sigma in [0, 15]`). Future-dated evidence (`source > now`) returns `false` *without* latching `sequence`.
   - **Exact transient RF HOLD vs `>= 0.25 s` retirement split (`L965-971, 997-1017`):**
     - `chestYaw = wrapDeg(r.psiBgDeg[2] - compensation[2] * RAD_TO_DEG)`.
     - `rChestValid = (r != null && r.obsState[2] != 0 && r.sigmaBgDeg[2] in [0, 15] && chestYaw.isFinite())`.
     - `shoulderReady = rChestValid && |wrapDeg(chestYaw - chestReference(obs))| <= 35.0 && |wrapDeg(chestYaw - applied[2])| <= 35.0`.
     - `!rChestValid` jumps `shoulderLossDuration` immediately to `0.25 s` (`SHOULDER_LOSS_DEBOUNCE_S`) and permanently retires `solveSeq`; angular chest disagreement (`> 35 deg`) retires after `0.25 s`; **post-acceptance transient wireless chest/arm RF dropout** (`usableMask and (4 or (128 shl side)) != required` or `!pose || displayGlance > 0 || !(motion || arm.acceleration >= 0.20)` at `L1014-1015`) strictly **HOLDS without retiring `solveSeq`** (fixing `065729` `577 ms` chest RF dropout blacklisting `R_UA` for `~200 s` / `+2.99 deg` MAE).
   - **Continuous arm slew (`advanceArm`, `L926-954`):**
     ```text
     variance    = max(sigmaBgDeg[k], 3.5)^2;  HOLD if variance + 0.49 * max(age, unsupported) > 225.0
     sigma       = sqrt(variance + 0.49 * age)
     persistence = 144.0 / (144.0 + 0.49 * unsupported)
     z           = |err| / sigma
     speed       = persistence + 2.5 * ramp(10.0, 4.5, sigma) * ramp(2.0, 5.0, z)
     swing       = ramp(0.20, 0.37, arm.acceleration)
     activeRate  = persistence * (0.5 + 3.0 * swing * z^2 / (1 + z^2))
     limit       = max(0.5 * speed, activeRate)        // up to 3.5 deg/s
     gain        = 1 - exp(-dt * max(1.0, speed) / 2.0)
     ```
5. **Seated-drift clock & `40 ms` multi-boundary receipt guard (`L495-609`):**
   - `predictSeated()` advances `dt = (now - lastChipTickNs) * 1e-9` independently of HMD pose clock resets. When `dt > 0.040 s` (`SAMPLE_DT_S`), `fresh[k]` verifies `previous > 0 && stamp > previous && (stamp - previous) * 1e-6 <= limit && dt * 1000 <= limit`, preventing stale reads from straddling two `40 ms` bins on `42 ms` hitches (preserving exact `125` hip / `500` STFT counts). During `stabilizing`, `readChip()` reads `writePhysicsRotationXyzw` directly with a `2.0 s` tilt fallback when `!roomLive`. `onSensorBindingsChanged(changed)` clears only changed slots while preserving `lastChipTickNs` and unchanged slot receipts.
6. **`om_yaw_comp` conjugation & `TrackerResetsHandler` Fix A / `YZX` gimbal-lock guards:**
   - **Conjugation (`Event C`):** Uncalibrated mode applies `Ry(psi_AH + om_yaw_comp) * R_adj * Ry(-m_hat)` downstream (`HeadingActuator.applyDownstream` `L1069-1087` + `OnlineMountingEstimator.applyDownstreamToBones`) while subtracting `om_yaw_comp` inside `Svf4FastObserver.solve()` (`L432`), `HeadingActuator.blendBody()` (`L769`), `HeadingActuator.stepHeading()` (`L965`), and `BackgroundStraps.calibrate()` (`L549-550`). Calibrated mode injects `extraYawOffsetRad` directly into `TrackerResetsHandler.resetYaw()` (`HumanSkeleton.kt:2437-2438`) with `omYawComp = 0`.
   - **Fix A supine / UI-reach `resetYaw()` (`TrackerResetsHandler.kt:874-903`):** Computes FP64 signed local-up `armUpY = 1.0 - 2.0 * (prx^2 + prz^2) / lenSq` of `preYawRot`, weights ONLY stored `yawResetOffsetRad` by `wUp = smoothstep((armUpY - 0.50) / 0.35)` (never mutating `yawResetOffsetRad`, never attenuating `extraYawOffsetRad`): standing hanging arms (`armUpY >= 0.85`) keep `wUp = 1.0` (`0.000000 deg` parity); supine horizontal (`100657`: `armUpY = 0.1215` L / `0.2144` R -> `wUp = 0.0`, fixing `L_UA` `-23.74 -> +5.01 deg`) and overhead arms (`armUpY < 0`) zero out cleanly ([ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](../../results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md)).
   - **Sideways `EulerOrder.YZX` gimbal-lock fix (`TrackerResetsHandler.kt:23-24, 760-822, 1112-1137`):** When `|yzxSinZ(rot)| = |2*(x*y + w*z)/lenSq| > 0.95f`, `getYawQuaternion()` switches to nonsingular left-Y-equivariant `YXZ` yaw `atan2(2*(x*z + w*y), w^2 - x^2 - y^2 + z^2)`. In `resetFull()`, if `|yzxSinZ| > 0.85f || lastGyroFixUsedFallback` and upright (`boneUpY > 0.7f`), preserves `mountRotFix = (gyroFix * preservedBoneYaw).unit()`, cutting sideways `90 deg` `HIP` bend error from `90.0 deg` to `< 0.05 deg` with `0.000000 deg` diff for ordinary mounts (`|sin(z)| <= 0.85`) ([CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](../../results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md)).

### 3.2 `AnalyticalSmoothSpine.kt` (`M2c` Analytic 3D Constant-Arc-Length Cosserat Spline)
Provenance: Hard Law #1 (`0.000000 mm` stretch), `1bf8bc88f`, `7af6d8301`, `e2b21e033`, [PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md](../../results/research/PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md), [ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](../../results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md).

1. **Compliance-weighted arc-length spline (`L43-59, 516-520, 596-789`):**
   - Takes 5 rigid bone lengths `boneLen5 = [neck, upperChest, chest, waist, hip]` (`>= 1e-4 m`) and 4 unit `+Y` world tangent anchors `uA[0..3]` (HMD, chest, waist knot, hip).
   - **6T waist knot (`L254-274, 390`):** Uses canonical `hasSeparateWaist = (hipTracker != null && waistTracker != null)`; when `false` (`6T HIP+CHEST` or `6T WAIST+CHEST`), synthesizes the lumbar knot via `slerpQuats(qCh, qHp, 0.06 + 0.35 * wC)`.
   - **Continuous `S-bow` + `C-lean` branch blend (`L518-520, 622-755`):**
     ```text
     cInd = (uChY - uHdY) * smoothstep((dot(horiz(uHd), horiz(uCh)) + 0.1) / 0.5)
     wC   = smoothstep((cInd - 0.03) / 0.12)
     ```
     - **`S-bow` (`wC < 1.0`):** Compliance `c = [1.0, 1.0, 1.3, 1.2]`, `sChFrac = 0.80`, `sWaFrac = 0.25`, `neckKeep = 0.85`, `chestKeep = 0.0`, monotone Fritsch-Carlson `pchipSlope()`.
     - **`C-lean` (`wC > 0.0`):** Compliance `c = [1.0, 1.5, 0.35, 1.5]`, `sChFrac = 1.15`, `sWaFrac = 0.50`, `neckKeep = 0.90`, `chestKeep = 0.65`, distance-weighted compliance Hermite `(h1*s0 + h0*s1) / (h0 + h1)`.
   - Integrates each bone tangent via 2-point Gauss-Legendre quadrature (`mid +- 0.5 * L_b / sqrt(3)`, normalized onto `S^2`), then applies bottom-up `C^2` soft anatomical curvature limits `lim = thSoft + thSpan * tanh((th - thSoft) / thSpan)` (`L642-646, 791-822`): lumbar `42 / 16 deg`, lower thoracic `28 / 14 deg`, upper thoracic `26 / 14 deg`, cervical `52 / 20 deg`.
   - **Pure `SO(3)` Rodrigues shortest-arc solve (`L848-937`):** Rotates `qKnot`'s `+Y` onto target unit tangent (antipodal guard `c < -0.9999`), blends via `slerpQuats(q0, target, wSm)` (`SLERP_TAU_S = 0.020 s`), guaranteeing **`0.000000 mm` bone stretch** (`0.0003 mm` FP32 bone-length spread on real `074153` `70.5 deg` bow saving `+7.27 cm` foot lift and `+6.62 cm` hip lift vs Stock).
2. **`gNotLying`, activity gate, tucked-crouch damper & live `FloorDamper` (`L522-594`):**
   - `gNotLying = smoothstep((uHpY - 0.35) / 0.22) * smoothstep((shUp - 0.30) / 0.35)` (`shUp = 0.5 * (u_Lsh.y + u_Rsh.y)` -> `0.000000` across `100%` of supine lying `100657`).
   - `standLeg = smoothstep((thUp - 0.65) / 0.20)`, `chairSuppress = 1 - (1 - standLeg) * (1 - smoothstep((tiltChDeg - 45.0) / 18.0))`, `gAct = gNotLying * chairSuppress * max(gTilt * gBend, gHiprot)`.
   - **Live `FloorDamper` (`stepFloorDamper`, `L583-594`):** `floorDropThresh = clamp(0.305 * H, 0.42, 0.58) m`; when `(refStandY - phy) > floorDropThresh && meanCosKnee < 0.72`, slews gain to `0.25` (`tau = 0.15 s` down / `0.55 s` up). *(Note: batch calibration `Sig28` uses `0.25 * H` `[0.35, 0.48] m`, `meanCosKnee < 0.78`, gain `0.20` via `1.0 Hz` ZP `Crit2`.)*
   - **Tucked-crouch damper (`L560-565`):** `deepFold = smoothstep((tiltChDeg - 76.0) / 16.0)` lets straight-leg deep forward folds (`>= 76..92 deg`) bypass floor/crouch damping.
3. **`8T+` dual-chest preservation, `setRotation()` vs `setRotationRaw()`, `didSpineIkModifyBones()` & `holdInactive()` (`L236-245, 379-494`):**
   - `hasDedicatedNeck = neckTracker != null` skips `neckBone`.
   - `hasDedicatedUpperChest = upperChestTracker != null && chestTracker != null`:
     - When `false`: writes `upperChestBone` via `setRotationRaw`, calls `syncUpperChestDerivedArmBonesFromUpperChest(restorePreConstraintArms = true)`, and writes `chestTrackerBone` via **`Bone.setRotation(qChestWorld)`** (`L476-485`) so non-identity `SKELETON_OFFSET` / `CHEST_OFFSET` `rotationOffset` inversions are preserved (calling `setRotationRaw()` drops `rotationOffset`, while calling `setRotation()` on offset-free bones squares `rotationOffset`, flipping feet `+54.4 deg`).
     - When `true` (`8T+` dual-chest): preserves dedicated `upperChestBone` (restored to pre-Pass-1) and skips `chestTrackerBone` overwrite.
   - Idle fast-exit (`wSm < 1e-6`, `L379-385`) sets `didModifyBonesLastTick = false` (zero bone writes), allowing `HumanSkeleton` to skip Pass-2 constraints.
   - `holdInactive()` (`L238-245`) resets spine state cleanly on `hmdLost`, `isStabilizing`, or any missing/offline (`!status.sendData`) required tracker.

### 3.3 Exact 1-Frame `HumanSkeleton.updatePose(nowNs)` 12-Step Waterfall (`HumanSkeleton.kt:587-649`)

| Step | Code (`HumanSkeleton.kt`) | Exact Action & Invariant Enforced |
|---:|---|---|
| 1 | `L588-589` | `tapDetectionManager?.update()`, `userHeightCalibration?.tick()` |
| 2 | `L591-613` | **Per-slot `StayAligned` ownership:** When `shouldPauseStockStayAligned()`, hides `StayAligned` ONLY on SHARK-controlled slots (`isTrackerControlledBySharkOperational`, `IkHeadingManager.kt:600-628`); runs `StayAligned.adjustNextTracker` on non-SHARK trackers (physical feet, forearms, shoulders, neck, separate `upperChest`, 6-DoF optical) with `extraYawRad = getDownstreamYawRadForTracker(t)` (`ahRad + omRad`, `0 B/tick` cached lambdas), closing `user2`'s 3-layer physical foot bug. |
| 3 | `L615` | **`ikHeadingManager.preUpdatePose(nowNs)`:** Pause isolation -> `HmdRecenterGuard` -> `FrontEndSignalBus` -> `onSensorBindingsChanged` -> `SharedRawPoseRing` -> `PostureAndStandingState` -> `TrackerAccelPolarityMonitor` -> `OTPE` -> `HeadingActuator.ingest` + async `Svf4FastObserver` (`3.5 s` on `IkAux-Worker`) -> `OnlineMountingEstimator` -> `BgRef.ingest` + `acceptBackgroundResult` -> `HeadingActuator.stepHeading` -> `SessionShiftDetector` / `LiveSwapMonitor` (`5.0 s`). |
| 4 | `L617` (`L680, 908-956`) | **`updateTransforms()`:** Clears pre-constraint save flags. **`HIP -> WAIST` RF-dropout fallback (`L927-935`):** if `hipTracker?.status?.sendData == false && waistTracker?.status?.sendData == true`, drives pelvis from live `waistTracker`. Runs pre-AutoHeading `applyExtendedSpineAndPelvis` using hemisphere-safe shortest-arc **`interpR` / `lerpR` / `twinNearest`** (`L1005-1073, 1982`, never `interpQ`/`lerpQ`, preventing `6T` `108 deg` waist flips). |
| 5 | `L618-620` | **`if (!pauseTracking) ikHeadingManager.applyAutoHeadingDownstream(nowNs)`:** `HeadingActuator.rotateBones` applies `setRotationRaw((Ry * localRot).unit())` using exact stock-FK `waistSlot` priority (`waist -> chest -> hip -> upperChest`, `HeadingActuator.kt:1097-1120`, with `HIP` dropout fallback, skipping physical feet when `footTracker != null`, skipping `extendedKnee` knees, skipping controller arms). Calls **`recomputeExtendedModelsPostAutoHeadingPrimitive`** (`HumanSkeleton.kt:1499-1553`, recomputing `85%`-shin-blended `extendedKnee` and extended spine/pelvis via primitive-only `applyExtendedSpineAndPelvisPrimitive` avoiding `kotlinc` `-Xvalue-classes` register-lowering bug) + **`syncUpperChestDerivedArmBonesFromUpperChest(false)`** (`L1821-1884`, syncing `upperShoulderBone`, untracked `shoulderBone`, and `6T/7T` untracked arm chains to `upperChestBone`). |
| 6 | `L621` (`L664-675`) | **`updateBones()`:** If `enforceConstraints`, snapshots unconstrained local rotations into zero-alloc **`preConstraintArmLocalRots`** (`8 x 4` floats, `L1697-1730`) and **`preConstraintSpineLowerLocalRots`** (`12 x 4` floats: `upperChest, chest, waist, hip, L/R hip, L/R thigh, L/R shin, L/R foot`, `L1753-1767`); runs `headBone.update()` + controller hand updates. |
| 7 | `L622-626` | **Pass-1 constraints:** `if (enforceConstraints && !pauseTracking) headBone.updateWithConstraints(false)`. |
| 8 | `L627` | `highRateRecorder.capturePrePip()` (zero-GC pre-spine telemetry). |
| 9 | `L628-635` | **`applySpineIk(nowNs)` + gated Pass-2 constraints:** When `!pauseTracking`, `AnalyticalSmoothSpine.update(nowNs)` reads pre-Pass-1 spine rotations (`copyPreConstraintSpineRotOrCurrent`), writes rigid `SO(3)` spine bones (`setRotationRaw`, plus `Bone.setRotation` on `chestTrackerBone` if `!hasDedicatedUpperChest`), restores `preConstraintSpineLowerLocalRots` lower body (`L1790-1802`), calls `syncUpperChestDerivedArmBonesFromUpperChest(true)` (restoring pre-Pass-1 arm bones), and updates `headBone`. Only if `enforceConstraints && didSpineIkModifyBones()` runs **Pass-2 `headBone.updateWithConstraints(false)`** (`L632-634`): saves `~6.6-7.4 us` & `10,008 B/tick` when idle, eliminates non-idempotent `Constraint.kt` `TWIST_SWING` double-clamp holonomy (`157.08 deg -> <= 0.052 deg` FP32 floor across `150,867` real frames, `1bf8bc88f`). |
| 10 | `L636` (`L1988-2011`) | `updateComputedTrackers()` (resets save masks, writes tail position & `rot * rotOffset.inv()`, ticks velocity). |
| 11 | `L639-643` | **Pause short-circuit:** If `pauseTracking`, runs `capturePostPose()` + `postUpdatePose(nowNs)` and returns (skips `LegTweaks` and `localizer`). |
| 12 | `L645-648` | `legTweaks.tweakLegs()` -> `localizer.update()` -> `capturePostPose()` -> `postUpdatePose(nowNs)` (`4 Hz` `@Volatile` immutable `IkStatusSnapshot` refresh, `250 ms`). |

### 3.4 `LegTweaks.kt`, Physical Feet & Stock `162 Hz` Foot-Sticking Boundary
1. **Seated knee disengagement (`LegTweaks.kt:70-89, 706-708, 790-928, 1243-1347`):**
   - Stock `LegTweaks.isStanding()` checked only `STANDING_CUTOFF_VERTICAL = 0.65f`, leaving `skatingCorrection` and `KNEE_LATERAL_WEIGHT = 0.8f` active on `83.12%` of seated frames (`25` unlock snaps up to `7.34 cm`).
   - `isNonStandingPosture()` classifies four non-standing regimes using `quatUpY = 1 - 2*(x^2 + z^2)/nSq` and `hipRatio = (hipY - effFloor) / refHipHeight`:
     - `lowHipCutoff`: `hipCalibrated && hipY < floorLevel + hipToFloorDist * 0.35f`
     - `chairSit`: `maxThY < 0.42f && hipRatio < 0.65f`
     - `crossedSit`: `minThY < 0.40f && (minShY < 0.58f || maxFootY > effFloor + 0.12f) && hipRatio < 0.65f`
     - `floorKneelOrLie`: `(maxShY < 0.35f && hipRatio < 0.82f) || (maxTorsoY < 0.55f && (hipRatio < 0.75f || maxShY < 0.45f))`
   - Integrates a smooth `0.25 s` linear `standingBlend` (`+- dtS / 0.25f`, `active = standingBlend > 0.50f`) that scales `correctClipping()`, releases `correctSkating()` linearly via `stepRatio = standingBlend / prevStandingBlend` (no compound `blend^N` decay), and gates `solveLowerBody()`, yielding **`0.000` seated skating** on `043013`/`031027` while leaving walking, high knees, and squats unchanged.
2. **Lowest-foot floor-jump recovery (`updateFloorJumpRecovery`, `LegTweaks.kt:92-108, 404-668`):**
   - Anchors at `minFootY = min(leftFoot.y, rightFoot.y)` under live-sensor (`sendData`), FP64 `quatAngDeg()` HMD-on-table (`< 2.5 cm`, `< 2.0 deg` for `>= 0.40 s` with `> 10 deg` physical torso turn), and acyclic `postureState.hmdOffHead` guards.
   - Requires `1.5 s` `veryUpright` dwell (`thighs > 0.96`, `shins > 0.94`, `hip/chest > 0.93`, `footSpread < 0.06 m`, `hipToFoot >= 0.94 * legLen`, tolerating `<= 0.25 s` `strictUpright` sway and `<= 0.12 m` drift):
     - **Case A (downward drop):** `minFootY <= floorLevel - 0.25 m` -> recovers floor down.
     - **Case B (static elevated startup):** `0.5 s` warmup latches `prevUprightFootY` (`2.0 s` EMA within `< 0.25 m`), preventing false upward lifts on startups above `Y = 0`.
     - **Case C (upward Guardian jump):** `minFootY >= floorLevel + 0.25 m && minFootY >= prevUprightFootY + 0.25 m` -> shifts floor up, sets `floorLevelAutoRecovered = true`, invalidates buffer. *(Known edge case: `>= 1.5 s` motionless upright elevated VR swing can trigger Case C; [TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md](../../results/research/TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md).)*
     - **`autoRefineDown`:** Once recovered, refines further downward residuals `<= floorLevel - 0.015 m` over `1.5 s`.
3. **Deterministic `stepDtOverrideS` & stock `162 Hz` `LegTweaksBuffer` foot-sticking note (`LegTweaks.kt:133, 279-281, 469-470, 751-755, 1315-1317`):**
   - `setStepDtOverrideForTest(dtS)` replaces wall-clock `System.nanoTime()` with exact capture `dt` across `updateFloorJumpRecovery`, `LegTweaksBuffer.timeOfFrame`, and `standingBlend` (`c99685053`).
   - Matching live `72-160 Hz` VR `dt` unmasked a **pre-existing upstream stock `LegTweaksBuffer.kt` bug** (`FLOOR_DISTANCE_CUTOFF = 0.065f`, `SKATING_VELOCITY_THRESHOLD = 2.4f`, `SKATING_DISTANCE_CUTOFF = 0.50f`): stock skating correction pins slow-stepping/uncalibrated feet by `10-24 cm` (`103616`, `095834`, `060149`, `004611`) and pins backward-sliding harness-treadmill feet up to **`49.97 cm`** (`20.47 cm` walk p95 vs `0.00 cm` OFF). Keep `Skating Correction = OFF` on VR treadmills; a clean stock `LegTweaksBuffer` fix is queued for Phase 2 ([Ch 6](06_calibration_swaps_and_phase2_roadmap.md)).
4. **`8T` physical foot alignment + per-slot `StayAligned` (`HumanSkeleton.kt:591-613`, `IkHeadingManager.kt:600-712`):**
   - On setups with physical `LEFT_FOOT` / `RIGHT_FOOT` IMUs, `HeadingActuator` leaves physical foot bones untouched while `HumanSkeleton` keeps stock `StayAligned` active on non-SHARK slots and feeds SHARK's downstream shin yaw (`ahRad + omRad`) via `extraYawRad`, preventing the `user2` `-13.1..-51.0 deg` shin-vs-foot yaw decoupling (`50.0 -> 76.2 mm` foot stretch; [HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md](../../results/research/HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md)).

---

## 4. Constants & Equations Table

| Symbol / Constant | Value | Code (`SlimeVR-Server @ ebd6b198b`) | Physical Reason / Bug Prevented | Provenance Report |
|---|---|---|---|---|
| `online[7]` vs `applied[9]` + `lsPub7x7` | `7` body causal / `9` displayed / `7x7` body info | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/HeadingActuator.kt:29-31, 756, 890, 984-993` | Eliminates `v1` `bgDelta`/`bgLiveDiag` double-counting and `234658` `OME` feedback loop (`3.838 -> 2.249 deg`) | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| `w_strap` & `V3` `torsoSupport` | `smoothstep(3.0, 12.0, node_me)`, `torsoSupport = 0.0` in `blendBody()` | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/BodyHeading.kt:15-38`; `HeadingActuator.kt:748, 783` | Replaces binary `12.0` cliff (Option B `060210-03` p95 `12.20 -> 6.59 deg`); `V3` decoupling fixes `234953 WAIST +0.207 deg` (`7W/0L`) | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md), [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| `LIVE_CAP` / `LIVE_FLOOR` / `CONTROL_NOISE_SQ` | `1/(6 deg)^2` / `1/(15 deg)^2` rad^-2 / `0.49` deg^2/s | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/HeadingActuator.kt:61-63, 765-792` | Bounds causal prior dominance in `7x7` Woodbury + SPD Cholesky fusion and drives arm/body variance aging | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| `GAZE_THRESH_DEG` / `GAZE_DEBOUNCE_S` | `18.0 deg` / `0.40 s` | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/HeadingActuator.kt:57-58, 587-591, 700` | Holds body/arm actuation during sideways monitor glances without blocking `> 18 deg` chest drift recovery | [BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md](../../results/research/BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md) |
| `SHOULDER_LOSS_DEBOUNCE_S` & RF HOLD split | `0.25 s` pre-accept debounce; post-accept RF -> HOLD | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/HeadingActuator.kt:59, 997-1017` | Retires arm `solveSeq` on `>= 0.25 s` chest angular disagreement; keeps `065729` `577 ms` wireless RF dropout in HOLD (`+2.99 deg` saved) | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| `MAX_SLEW_DEG_PER_S` / `MHE_GAIN` / arm persistence | `0.5` (`3.5` max) deg/s / `0.12` s^-1 / `144/(144 + 0.49*u)` | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/IkDefaults.kt:49, 56`; `HeadingActuator.kt:89-93, 902-954` | Continuous `C^1` state-space slews replacing binary post-sit/unpause/arm TTL timers | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| Fix A `armUpY` weight | `smoothstep(0.50, 0.85, armUpY)` on `yawResetOffsetRad` only | `server/core/src/main/java/dev/slimevr/tracking/trackers/TrackerResetsHandler.kt:874-903` | Prevents `23-29 deg` supine/UI-reach world-`+Y` arm swing (`100657 L_UA -23.74 -> +5.01 deg`), `0.000000 deg` standing parity | [ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](../../results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md) |
| Sideways `YZX` gimbal-lock guards | `\|yzxSinZ\| > 0.95` (`YXZ` fallback), `> 0.85` (preserve yaw) | `server/core/src/main/java/dev/slimevr/tracking/trackers/TrackerResetsHandler.kt:23-24, 760-822, 1112-1137` | Eliminates `134-180 deg` sideways `90 deg` tracker flips (`90.0 -> < 0.05 deg`) with `0.000000 deg` diff for ordinary mounts | [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](../../results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md) |
| `M2c` spine `gNotLying` & `FloorDamper` | `smoothstep((uHpY-0.35)/0.22)*smoothstep((shUp-0.30)/0.35)`; `0.305*H` `[0.42, 0.58] m`, `meanCosKnee < 0.72`, gain `0.25` | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/AnalyticalSmoothSpine.kt:529-531, 560-594` | `0.000000 mm` stretch (`SO(3)` only); `0.000000` supine lying interference (`100657`); prevents deep-crouch over-curvature | [PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md](../../results/research/PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md), [ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](../../results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md) |
| Pass-1/Pass-2 save buffers & Pass-2 gate | `preConstraintArmLocalRots[32]`, `preConstraintSpineLowerLocalRots[48]`, `didSpineIkModifyBones()` | `server/core/src/main/java/dev/slimevr/tracking/processor/skeleton/HumanSkeleton.kt:239, 249, 622-635, 1697-1884` | Exact single-pass `Constraint.kt` equivalence (`157.08 -> <= 0.052 deg`); saves `6.6-7.4 us` & `10,008 B/tick` when spine idle | [SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](../../results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md) |
| `LegTweaks` seated blend & floor jump | `POSTURE_*_TAU_S = 0.25 s`; `FLOOR_JUMP_MIN_DIFF_M = 0.25 m`, `DWELL_S = 1.5 s`, `AUTO_REFINE = 0.015 m` | `server/core/src/main/java/dev/slimevr/tracking/processor/skeleton/LegTweaks.kt:70-108, 404-668, 1243-1347` | Zeroes seated knee kicks (`0.000` skating on `043013`/`031027`); recovers Guardian floor jumps cleanly across Cases A/B/C | [TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md](../../results/research/TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md), [PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md](../../results/research/PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md) |

---

## 5. Edge Cases, Failure Modes & Verified Invariants

- **`0.000000 mm` bone-length rigidity:** Verified across `50k` soak (`0.000000 mm`), `27/27` `120 Hz` CMU SIL (`0.000 mm`), and `42/42` (`7,641,536` frames / `13.38 hr`) live continuous replay (`maxLiveStretch = 0.000534 mm` FP32 floor; `maxRefStretch = 0.000000 mm`).
- **Pause & `HIP` RF-dropout safety:** When `pauseTracking == true`, `HumanSkeleton` skips downstream heading, Pass-1/Pass-2 constraints, spine IK, `LegTweaks`, and `localizer` so deltas never compound onto un-refreshed bones (`> 100 deg` in `50 ms`). When `hipTracker.status.sendData == false` and `waistTracker.status.sendData == true`, `updateSpineTransforms()`, `HeadingActuator.rotateBones()`, and `AnalyticalSmoothSpine` all fall back coherently to live `WAIST` (`120851` `42.5 s` sit-on-hip dropout).
- **Quaternion hemisphere & `rotationOffset` parity:** `interpR` / `lerpR` / `twinNearest` eliminate `6T` `108-180 deg` waist flips; `Bone.setRotation()` on `chestTrackerBone` (when `!hasDedicatedUpperChest`) preserves non-identity `SKELETON_OFFSET` / `CHEST_OFFSET` inversions while offset-free bones strictly use `setRotationRaw()`.
- **Continuous `42/42` `alpha/v2` verification (`ebd6b198b` vs `v1`):** `41`-capture Normal mean MAE improved **`8.6006 -> 7.0879 deg`** (`73W/5L`; body `6.3743`, arm `11.5403`); `Eq0` MAE improved **`2.3534 -> 2.1651 deg`** (`6W/5L`); Capture `#42` (`100657` supine lying) recorded `0` NaN, `0` lockups, `0` flips, `0` `> 10 deg` excursions.
- **Honest physical walls:** Chair-cushion thigh tilt (`~8-12 deg` upward femur tilt) lifts seated knees `+5..+8 cm` physically; `5/5` remaining `> 1 deg` `alpha/v2` deltas vs `v1` stem from glance-HOLD protection, the `0.095` arm curvature cliff, and cold-lock strap-eigenvalue floors ([ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md)).

---

## 6. Key Discarded `NO-GO` Alternatives & Physical Walls

| Discarded Alternative / Wall | Measured Failure & Why Rejected | Provenance Report |
|---|---|---|
| **`ClosedChain_v2_Y` vertical bone Y offsets** | Stretched spine `82-99 mm`, worsened LAFAN5 3D hip `+63%`, felt like an integrated vertical spring -> established Hard Law #1 (pure `SO(3)` forever). | [LESSONS_LEARNED.md](../../LESSONS_LEARNED.md) |
| **`RigidAngleIK_v2` reactive floor-contact switch & neural spines (`RigidPIP_9IMU_v2/v3`)** | Contact switch popped on bent side-steps; neural `v2` dropped straight-back bends `-4.7..-5.24 cm`, `v3` (`5.82 MB`) added quiet-stand/sit bias and carried `NC-ND` weights -> superseded by zero-weight `AnalyticalSmoothSpine` `M2c`. | [LESSONS_LEARNED.md](../../LESSONS_LEARNED.md) |
| **Bleed-to-zero on quiet / sitting / veto / zero-evidence** | Caused `36.9/28.1 deg` `CHEST->WAIST` bleeds (`031027`) and `30.1 deg` `L_TH->L_SH` bleeds (`072652`). Always `HOLD` `applied[]`. | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| **Unconditional post-EMA output smoothing (`tau = 15..60 s`)** | Monotonically worsened every MAE metric (`+0.14..+0.47 deg`, `2..6` clips `> +1.0 deg`) by lagging genuine acquisition ramps. Retained as Viewer preview slider only. | [AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md](../../results/research/AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md) |
| **Stage 3 smooth `straps[k]` shin boost ramp & unguarded `> 0` torso bonus in `blendBody()`** | Shin boost yielded `0.00 deg` delta across all `5` shin clips (Tier 3 `NO-GO`); torso bonus in `blendBody()` regressed `234953 WAIST +0.207 deg` (fixed by `V3` `torsoSupport = 0.0`). | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| **Permanent `solveSeq` arm retirement on transient chest RF dropout & global `epoch` wipe** | `065729` `577 ms` chest RF dropout blacklisted valid `R_UA` for `~200 s` (`+2.99 deg` MAE); global `epoch` wipe withdrew healthy body & opposite-arm authority (`-15.07 deg`). | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| **Two-pass `updateWithConstraints(false)` without pre-Pass-1 save/restore** | Non-idempotent `Constraint.kt` `TWIST_SWING` holonomy caused up to `157.08 deg` / `23.67 cm` divergence and `85 deg` shoulder teleports on `> 90 deg` look-backs. | [SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](../../results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md) |
| **`abs(armUpY)` in Fix A & global replacement of `EulerOrder.YZX`** | `abs(armUpY)` inverted axial twist on overhead arms (`armUpY < 0`); global `YZX` replacement broke stock upright reset parity. | [ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](../../results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md), [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](../../results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md) |
| **Live zero-lag `Swing-Twist` joint-ROM cones (`66/51/87` or `45/35/60 deg`)** | Clean active ROM overlaps real sitting/lounging (`H->W <= 56.3` active vs `52.1 deg` lounge); `45/35/60` fought `15.27%` of lounging (`66/51/87/130/165` cones remain offline-only in `ref_v4_3`). | [LESSONS_LEARNED.md](../../LESSONS_LEARNED.md) |
| **Stock `LegTweaksBuffer` `162 Hz` foot-sticking (Upstream Bug)** | Pins slow-stepping feet `10-24 cm` and sliding treadmill stance feet up to `49.97 cm`; queued for Phase 2. | [TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md](../../results/research/TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md) |

---

## 7. Prior-Art Attribution & Cross-Links

- **Foundational prior art** (see [REFERENCES.md](../../references/REFERENCES.md)): Antman (2005) and Rucker & Webster (2011) inextensible 3D Cosserat rod mechanics; Fritsch & Carlson (1980) monotone PCHIP tangents; Astrom & Wittenmark (1984/1997) bumpless transfer and actuator conditioning; upstream `SlimeVR-Server` (`HumanSkeleton.kt`, `LegTweaks.kt`, `Constraint.kt`, `TrackerResetsHandler.kt`, `StayAligned`).
- **Original SHARK engineering:** Clean-room dual-trajectory `HeadingActuator` (`online[7]` vs `applied[9]`, `V3`-decoupled `7x7` Woodbury + SPD Cholesky `blendBody`, `HOLD`-not-zero, `retainAcquisition`, transient RF HOLD split), `YawGaugeLedger` seqlock & `Event C` conjugation, Fix A signed `armUpY` supine reset & sideways `YZX` gimbal-lock fallback, zero-weight `M2c` 3D Cosserat `AnalyticalSmoothSpine` + `FloorDamper`, Pass-1/2 `Constraint.kt` single-pass equivalence, `syncUpperChestDerivedArmBonesFromUpperChest`, `recomputeExtendedModelsPostAutoHeadingPrimitive`, `LegTweaks` seated disengagement & lowest-foot floor-jump recovery, and per-slot `StayAligned` foot ownership.
- **Continue reading:** [Ch 6: Calibration, Swaps & Phase 2 Roadmap](06_calibration_swaps_and_phase2_roadmap.md) | [Ch 4: Background Reference & Arms](04_background_reference_and_arms.md) | [Architecture Index](../README.md) | [Human Physics Guide](../HUMAN_PHYSICS_GUIDE.md) | [Code Map](../../CODE_MAP.md)
