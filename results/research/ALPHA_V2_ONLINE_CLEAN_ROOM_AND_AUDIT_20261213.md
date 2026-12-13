# Online `alpha/v2` Clean-Room Architecture, Audit Hardening, and Release Verification (`v21.1.2-shark-alpha-v2`, 2026-12-13)

- **Date:** `2026-12-13`
- **Landed Server Release:** `SlimeVR-Server` (`origin/alpha/v2`, annotated tag `v21.1.2-shark-alpha-v2` @ `ebd6b198bc5c367c59d13df629c3894469f8812a`), built `slimevr.jar` = `26,366,242` B (`25.14 MiB`, bit-identical Windows == DGX Spark), SHA-256 `189a55f33e25c7d096e90b9778445961c21ffa67bc9d8b9a04a9e8929e965ae0`.
- **Companion `alpha/v1` Final Pre-Cutover Bookmark:** `SHARK` (`origin/main`, annotated tag `v21.1.2-shark-alpha-v1` @ `f7d8b2b`, preserving historical `alpha-v1-final` @ `f78ad51`), pairing `SlimeVR-Server alpha/v1` (`v21.1.2-shark-alpha-v1` @ `496bcd9ca`) with the canonical `shark_py/` mirror and `ref_v4_3` `41`-capture continuous baselines.
- **Scope Boundary:** Phase 1 delivers the clean-room single-engine Kotlin `alpha/v2` online runtime, lifecycle, and transport contracts plus all verified `v21.1.1`/`v21.1.2` shared fixes (`WP1`, `Fix A`, `Fixes B/C/D2a`). `UnifiedCalibration*.kt` physics internals remain intentionally separate for a dedicated Phase 2 pass.

---

## 1. Clean-Room Single-Engine `alpha/v2` Online Architecture

`alpha/v1` accumulated `72,760` lines across `ik/*.kt` through iterative exploration (`TinyOri` neural priors, `K9` disturbance filtering, monolithic `AutoHeadingRecovery`, `BlindTrackerAutoId`, legacy batch warm-start, and background mounting paths). `alpha/v2` replaces the online heading and lifecycle core with a compact, single-engine pure-physics Kotlin architecture while preserving `0.000000 mm` rigid `SO(3)` bone length, Android API 26 purity, zero-allocation `200 Hz` ticks, and sub-`6.0 MiB` background smoothing.

### 1.1 Codebase Distillation & Module Boundaries

- **Footprint reduction:** `48` `ik/*.kt` files totaling **`43,115` LOC** (`28,174 L` online/lifecycle + `14,941 L` `UnifiedCalibration*`) at `ebd6b198b` (`-29,645 L` / `-40.7%` vs `v1`'s `72,760 L`; pre-Wave-2B Stage 4 `8a25b5843` stood at `42,372 L` / `-41.8%` before folding `v21.1.2` shared fixes and RC2 hardening).
- **Retired legacy subsystems (completely removed):** `TinyOri` neural orientation network, `HighDisturbanceTrackerFilter` (`K9`), monolithic `AutoHeadingRecovery`, `BlindTrackerAutoId`, `OtpeLegacyBatchWarmStart`, `BackgroundReferenceMounting`, and dead `SupervisorEpochBus`.
- **Core clean-room blocks and why they work:**
  1. **`BodyHeading.kt` (`106 L` algebraic 2-node torso loop):** Replaces iterative `7x7` circular Cauchy-IRLS on the `HIP - WAIST - CHEST` loop with an exact algebraic 2-node solver matching iterative IRLS to `4.459e-07 deg` across 500 random graphs, with smooth strap weighting (`V3` loop ramp) and zero allocation.
  2. **`Svf4FastObserver.kt` (causal `3.0 Hz` fast observer):** Runs the causal SVF4 fast heading observation loop with smooth torso `yawInfo` gating (`smoothstep(180.0, 281.25, min(roomInfo, E0, E1, E8))`), `Result.revision` sync against `OnlineTrackerPositionEstimator` slip/verify transitions, and pause-clock wall-age baseline protection (`Svf4FastObserver + HeadingActuator + BodyHeading` total `~1.8k L`).
  3. **`HeadingActuator.kt` (downstream actuator & guard arbitration):** Consolidates body and arm slew/hold policy with `blendBody` contradiction veto (`230708 Normal L_SH 13.62 -> 7.70 deg`, `43.9 -> 0.0 s > 10 deg`), `advanceArm` quiet `HOLD` (`232252 L_UA` quiet creep `10.16 -> 0.00 deg`, `max_glance_step 19/117 -> 0/117`), `displayFastMask` + `reducingMask` zero-crossing clamp (preventing lagged `OBS_BRIDGED` from wiping active fast display clamps), per-hand `syncArmEpochs()`, `0.25 s` shoulder debounce, and `retainAcquisition` across tracking pauses.
  4. **`BackgroundReferenceEstimator.kt` + `BackgroundSamples.kt` + `BackgroundWindow.kt` + `BackgroundArms.kt` + `ArmHeading.kt` (`<= 6.0 MiB` flat-load smoother):** Lazy `0 B` when disabled or `< 6T`; active primitive footprint **`6,241,777 B` (`5.9526 MiB <= 6.0 MiB`)**, `0 B` post-solve growth, largest single array `360,016 B < 512 KiB` (below G1GC's `-Xmx128M` humongous threshold), all 7 aliased buffer families verified disjoint, and strictly `0 B/slice` cooperative pacing on `CooperativePacer` (`7.84 s` Spark / `11.71 s` Windows for paced 2-arm solves vs `15 s` cadence).
  5. **`LiveSwapMonitor.kt` (`233 L`):** Compact live tracker-swap monitor achieving `0` natural corpus false positives per mode (down from `33` in `v1`) with targeted `7 <-> 8` 2-cycle reversal.
  6. **`CalibLifecycle.kt`:** Centralizes calibration pause, `300 s` auto-stop deadline enforcement during `pauseTracking`, non-destructive `needPause` gating (preventing no-mount/no-swap applies from wiping `FrontEndSignalBus` continuity on untouched slots), and deferred unpause commit.
  7. **`UnifiedCalibration*.kt` (`14,941 L`, separate for Phase 2):** Preserves full `24`-op `O_24` + `-O_24` reflection quarantine, `Sig28` curved-spine `R4`, `M1a` torso `p_c7`, cooperative cancellation checkpoints (`17` checkpoints in `UnifiedCalibrationInit.kt`), and the folded `v21.1.2` shared fixes while keeping larger calibration physics redesign decoupled from Phase 1 online cutover.

---

## 2. Proven Physics Fixes & Architectural Placement Decisions (`ebd6b198b`)

Following the clean-room synthesis (`8a25b5843`) and an independent replay-and-source audit that placed a merge hold on three blocking failure classes, Wave 2A (`0868af5c0`) and Wave 2B (`9b5a145ea` -> `ebd6b198b`) resolved every verified defect at its physical or architectural root cause:

### 2.1 Arm Lifecycle Isolation, Receipt Preservation & Cold Calibration Safety
- **Per-hand and shared-shoulder generations (`BackgroundReferenceEstimator.kt`, `BackgroundSamples.kt`, `HeadingActuator.kt`):** Replacing the global `epoch` wipe on single-hand changes or chest slips with independent `armEpochLeft` / `armEpochRight` and `BackgroundReferenceResult.armEpoch = LongArray(2)` (`+48 B` total across 3 result buffers) checked at snapshot, commit, delayed replay release (`advanceReplayPublish`), and actuator consumption (`syncArmEpochs()`) prevents a left-hand replacement from withdrawing healthy body (`0..6`) or unaffected right-arm authority (`-15.07 deg` synthetic probe fixed cleanly).
- **One-shot arm-prior retirement & gauge clear (`ArmHeading.kt`, `BackgroundWindow.kt`, `BackgroundArms.kt`):** Adding monotone `ArmPrior.retiredSeq` and `ArmPrior.gauge` clears learned arm priors exactly once per physical replacement or non-transported yaw cut rather than repeating every `15 s` for up to `5 min` while the retirement record remains inside the `300 s` ring, while keeping sample-exclusion cuts intact in the ring.
- **Consumed optical hand receipt preserved across pause (`HeadingActuator.kt`, `BackgroundSamples.kt`, `BackgroundArms.kt`):** Tagging single-slot parity-carried optical hand packets with `HAND_CARRIED` in unused positive bits `12..13` of `BgSamples.measured` (`0 B` Arena growth), clearing `receipts[1][10..11]` across reset/retire/slip boundaries, stamping physical `evidenceTime(j)`, and adding `retainAcquisition` to `interrupt()` (set `true` on pause, calibration-pause, HMD-stabilize, recenter, and off-head) prevents tracking pauses in the same sensor frame from forgetting `arm.evidence` and re-spending an already-used hand observation (`59.600 s` `+5.08 deg` revival eliminated).
- **Chest-slip cutoff preserved across 9-span truncation (`BackgroundWindow.kt`, `BackgroundArms.kt`):** Hoisting active `chestSlip` retirement ahead of the `20 ms` grid tick and preserving `shoulderSince`, `retiredSeq`, clean `lastEvidence`, and `head > 0` `dropPrior` gauge continuity prevents `>= 8` yaw resets from truncating an active chest-slip cutoff.
- **Pre-acceptance `solveSeq` retirement with `0.25 s` debounce & transient RF HOLD (`HeadingActuator.kt`):** `Arm.retire(seq)` records permanent `solveSeq` retirement after sustained `>= 0.25 s` (`SHOULDER_LOSS_RETIRE_S`) physical angular disagreement or invalid background chest (`!rChestValid`) even before first acceptance (`coldStart(false)` fix), while keeping transient wireless chest RF dropouts strictly as HOLD so brief radio glitches do not blacklist valid arm solves.
- **Cold elbow-plane pre-solve rollback guard (`BackgroundArms.kt`):** Preserves disjoint/mirage-gated cold calibration (`!cold || !mirage()`, `calibrate(history, cold && weakTurn())`) and the hard `ARM_CH2_SIG_CAL_MAX_DEG = 8.0 deg` floor while snapshotting and rolling back `(twist, support, calibrationTime, history.combined)` whenever a cold solve is rejected or held by `guard.hold()`, stopping unverified cold twists from leaking into `ArmPrior`.

### 2.2 `134932` Pause-Clock Baseline Protection (`Svf4FastObserver.kt`)
- **Mechanism:** Freezing active integration elapsed time across pauses (`resetNs` shift) stopped short pauses from cutting short post-reset calibration, but across a `501 s` real pause (`134932`), the frozen counter still allowed an unmeasured edge to adopt drifted gyro angles (`+10.13 deg` at `1295.261 s`) as its freshly aligned calibration baseline.
- **Fix:** Preserve active integration clock freeze across brief pauses while simultaneously tracking real wall-clock age (`alignWallNs <= 60 s`) and cumulative paused time (`pausedDuringCalNs <= MAX_CAL_PAUSE_S = 10.0 s`) inside `canCalibrate(ref)`. Brief pauses (`<= 10 s`) calibrate normally; long pauses never bake unmeasured drift into zero (`134932 Normal R_TH`: **`10.37 -> 9.24 deg`**, `-1.12 deg`).

### 2.3 `SeatedLyingDriftEstimator` Hitch Binning, Unrelated-Slot Clock & Arm-Motion Cutoff
- **Two-boundary `40 ms` hitch binning (`SeatedLyingDriftEstimator.kt`):** A `42 ms` hitch spanning two `40 ms` boundaries previously emitted `499` instead of `500` STFT samples at `20 s` (`124` vs `125` hip bins at `5 s`), bypassing the STFT slow-turn veto (`+1.49 deg` hip shift at `80 s`). Unifying actual-time weighted `hipBinAccSq`/`hipBinSupportS` per `40 ms` bin, emitting each supported `40 ms` STFT angular-rate bin once, and guarding only discrete `latestGPcb` gravity recording on `lastBoundary` restores exact `125`-bin / `500`-sample cadence across two-boundary hitches.
- **Unrelated-slot chip-clock preservation (`HeadingActuator.kt`):** `onSensorBindingsChanged(changed)` now preserves shared `lastChipTickNs` and unchanged slots' `chipReceipt[]`, resetting only replaced slots and dropping the `poseDt <= 0.0` skip in `predictSeated()` when preserved `dt > 0.0`, so replacing an arm over a `300 ms` gap never hides the gap from `HIP`.
- **Accel-independent angular arm-motion cutoff (`SeatedLyingDriftEstimator.kt`):** Decoupling `intervalOmegaSupported`/`binOmegaSupportS` from `intervalAccSupported`/`binAccSupportS` lets angular arm high-motion count independently of accelerometer trust, blocks unsupported delayed-tick ghost seated prediction (`dt > 40 ms && !anyOmega`), and stops `onYawReset()` from zeroing `highMotionSinceBlk5S` until a newly qualified quiet `blk5` admits.

### 2.4 Bounded Shutdown, Paused Auto-Calib Deadline & Structural Slot Ownership
- **Bounded `HighRateRecorder` shutdown (`HighRateRecorder.kt`, `VRServer.kt`):** Switched `sessionLock` to a `ReentrantLock` with a unified `2 s` shutdown deadline (`writer.join(2_000L)`), detached `manualSession` under `routeLock` so a wedged writer never stalls shutdown or lets a late-unblocking `openManual()` resurrect `isRecording = true`, and synchronized `VRServer` teardown via `@Volatile shutdownRequested` + `AtomicBoolean` `shutdownIkHeadingOnce()`.
- **`300 s` paused auto-calib auto-stop (`IkHeadingManager.kt`, `CalibLifecycle.kt`):** Replaced `calibration.gap()` with `calibration.tick(nowNs, false)` during `pauseTracking`, enforcing `MAX_CALIB_DURATION_NS` (`300 s`) without ingesting paused samples and deferring solve commit until unpause.
- **Structural slot ownership (`IkStatusSnapshotBuilder.kt`):** Switched `isWaistInPelvisSlot0` and `chTracker` (`IkDefaults.sensor(skeleton, IkDefaults.IMU_CHEST)`) to structural slot assignment while keeping live per-tracker `connected` status separate, preventing transient hip dropouts or dual-chest topologies from distorting UI slot ownership.

### 2.5 Architectural Root-Cause Placement Trim (`Tracker.kt` / `HIDCommon.kt`, `-80.1%`)
Applying `SIGNAL_DEBUG_PROTOCOL.md` Step 4 (Architectural Root-Cause Placement) separated a genuine transport contract from over-placed upstream lock boilerplate:
- **Kept (transport freshness contract + JMM fix):** Rotation-only packets (`UDPPacket17RotationData`, `UDPPacket1RotationData`, HID type 4) advance `lastDataTickNs` without delivering linear acceleration, which would otherwise keep a stale acceleration vector alive for seconds. Independent `lastAccelTickNs`, `accelTick()`, `dataTick(hasAccel)`, `accelReceiptTickNs()`, and `stampSyntheticReceiptNs()` close this cleanly at the transport boundary while `FrontEndSignalBus`, `IkCaptureBuffer`, and `SharedRawPoseRing` enforce freshness at SHARK's input boundary. Added `@Volatile private var prevDataTickWallNs = 0L` plus double-read `rotNs2` in `accelReceiptTickNs()` to close a live rotation-only JMM race (verified by concurrent stress test in `Wave2DropInsAndProtocolP0Test`).
- **Trimmed (upstream diff `-80.1%` pre-WP1 across 6 prod files: `532 -> 106 L`):** Dropped the paired-lock `poseLock` / `setRotationAndAcceleration` snapshot rewrite (`HIDCommon.kt` `67 -> 2 L`, `TrackersUDPServer.kt` `14 -> 3 L`, `Tracker.kt` `354 -> 77 L` even including WP1 polarity fields and the JMM fix) while restoring `0 B/tick` `writePhysicsRotationXyzw` / `writeWorldAcceleration` / `getRawRotation` / `getAcceleration` paths and 100% of independent accel freshness gating.

### 2.6 `V3` `blendBody`-Decoupled Torso Loop Fix
- **Design:** Replaced the hard `minEig >= 3.0` torso-loop cliff with `BodyHeading.kt` smoothstep `(0.0, 1.5, min(E0, E1, E8))` (`0.001` noise -> `1.33e-6`, `NaN -> 0.0`), gated `Svf4FastObserver.kt` `yawInfo` via `smoothstep(180.0, 281.25, min(roomInfo, E0, E1, E8))`, and kept `HeadingActuator.kt` `blendBody` explicitly decoupled (`torsoSupport = 0.0`).
- **Measured result:** Strict Pareto win over `8a25b5843` across `41/41` captures (`7W/0L` Normal, `0W/0L` `Eq0`, `-0.0861 deg` Normal MAE, `-173.5 s` `dur>10s`), fastest `120851` lock times (`HIP 22.47 s`, `WAIST 37.97 s`, `R_TH 38.06 s`, `L_SH 37.89 s`, `R_SH 50.96 s`), and `0.0000 deg` regression on `234953 WAIST`.

### 2.7 Folded `v21.1.1` & `v21.1.2` Shared Fixes (`WP1`, `Fix A`, `Fixes B/C/D2a`)
- **`v21.1.1` anti-flip foundation:** Lossless `tr.getRawAcceleration()` capture across all calibrators, full 24-op `O_24` bijection (`IKDEFAULTS_O24_TO_IKMATH_O24`) + `-O_24` reflection quarantine (`-(o+1)` + `anchorR2`), `quarantinedForSolver` strap export, `EulerOrder.YZX` sideways gimbal-lock fix (`90.0 -> < 0.05 deg`), `6T` `+-PI` yaw-wrap fix, inward-`-Z` PCB preview, and GUI antipodal `similarQuaternions(q, -q)`.
- **`WP1` (repeat-calibration polarity survival & master bypass):** Separated Stage 0B attempted evaluation from affirmative 3D identity evidence (`134508` `6/6` `{Auto-Mount, Proportions, FTS} x {35 s, 48 s}` preserves confirmed `Rz180` strictly `1x` in batch while keeping `proc.accelOk[k]` independent freshness intact), persisted `accelPolarityConfirmedQuarantine` across manual rebinds with immediate `syncBindingsFromSkeleton`, added monotonic `accelPolarityHwGen` + `@Volatile UDPDevice.protocolVersion` + `CalibBindings`/`IkCaptureBuffer` mid-capture revalidation, and gated live polarity seeding on `sharkMasterEnabled` (clearing all known trackers across skeleton + `allTrackers` + `fallbackTrackersOverride` on bypass OFF and `resetAllLearnedState()`).
- **`Fix A` (supine/UI-reach `resetYaw()` guard):** Weighted upper-arm `yawResetOffsetRad` by `C^1` `smoothstep(0.50, 0.85, armUpY)` strictly inside `TrackerResetsHandler.resetYaw()` without mutating stored offset or scaling `extraYawOffsetRad` (`100657` supine `L_UA -23.74 -> +5.01 deg`, `0.0000 deg` standing parity).
- **`Fixes B/C/D2a` (Auto-Mount elbow physics):** Saturation-gated stratified `ArmCoreset` (adapted to `v2`'s `PoseCloud`) + capped `reqBent` (`12`/`8`/`6`) across both solver sites (`073346 armsSolved = true`), `720 deg` torso-travel short-capture arm-drift gate (`051622` locked `0.000 deg`, `073346`/`091304` unlocked cleanly), and `D2a` smooth deep-squat `R4` attenuation (`1 - 0.80 * smoothstep(30, 60, chTiltDeg)`) + Auto-Mount live `k_sta = 1.0` parity (`idxArmKsta = -1`, Proportions `[0.91, 1.04]` untouched), cutting `upper_arm` CV `-49.1%` (`2.089% -> 1.063%`) and `cv_prop_mean` `3.741% -> 3.645%`.

---

## 3. Tested & Discarded Alternatives (Why Each Was Rejected)

| Alternative Tested | Scope / Test Bench | Measured Outcome | Physical / Architectural Reason Discarded |
|---|---|---|---|
| **`B05V2C5R` (`C5shoulder`) bridged-chest speed brake** | Full `41/41` Normal + `Eq0` vs `B05V2C5` (`Full`) | Trailed `Full` by `461 / 786 deg-s` (`8/4` vs `7/3` losses vs Matched `v1`) | Binary speed brake misfired on 6 genuine arm recoveries (`065729`, `231106`, `231822`, `103616`, `141406_-06`). |
| **Stage 3 smooth `straps[k]` shin boost ramp (`HeadingActuator.kt`, Modes `1` & `2`)** | `5` shin clips, Normal + `Eq0` on Spark | **`0.00 deg`** delta across all 5 clips (Tier 3 `NO-GO`) | Shin recovery was already governed by existing strap/edge gates; added code complexity for zero physical effect. |
| **Stage 3 1-pass MM profile/Laplace arm marginalization (`sigma_prot in {45, 60, 80} mm`)** | `9` arm clips, Normal + `Eq0` on Spark | Improved `075537 L_UA` / `141406_-04 R_UA`, **but** regressed `232252 Eq0 L_UA +2.36..+3.33 deg` and `031059 Normal R_UA +0.78..+0.99 deg`; `230708 Eq0 R_UA` stayed `41.50 deg` (Tier 4 `NO-GO`) | 1-pass marginalization suffered opposite-sign reach-slope cancellation and variance broadening on `232252`, shifting artifacts rather than fixing physics. |
| **Unguarded `> 0.0` torso bonus leaking into `blendBody` (`yaw_open` / `yaw.patch`)** | `8`-clip Spark A/B (`60/60` replays) | Regressed `234953 WAIST +0.207 deg` and left `085001` on a `0.008 deg` hairline margin | Feeding torso loop bonus into `blendBody` coupled unverified low-eigenvalue torso weight into body blending; `V3` decoupled `blendBody` (`torsoSupport = 0.0`) and eliminated the regression (`+0.0000 deg`). |
| **Retiring arm `solveSeq` permanently on transient chest RF dropout** | `065729` (`t = 856.690..857.144 s`, `577 ms` wireless chest dropout) | **`+2.99 deg`** `R_UA` MAE regression, `+3.45 s` `hand_closure_3d > 5 cm` | Blacklisted a valid `R_UA` solve for `~200 s` after chest reconnected `327 ms` later with valid orientation; transient RF dropout must HOLD, retiring permanently only on physical angular disagreement or invalid background chest. |
| **Deferring cold elbow-plane `calibrate()` past `accept()`** | Multi-clip arm bench (`001316`, `134932`, `141406_-03`, `231822`) | Starved 5 hanging-arm clips and lost both `231822 R_UA` locks | Hanging-arm captures rely on disjoint/mirage-gated cold calibration to bootstrap; pre-solve rollback on rejected/held solves stops unverified twist leaks without starvation. |
| **Heavy `+354 L` `Tracker.kt` / `+67 L` `HIDCommon.kt` paired-lock `(q, a)` snapshot rewrite** | Architectural Root-Cause Placement audit (`532 L` across 6 files) | Guarded only a `~100 ns` inter-field skew while duplicating `O_24` + quaternion-sandwich math twice in `Tracker.kt` | `~100 ns` skew is buried 4-5 orders of magnitude beneath `2-12 ms` wireless jitter and separate-packet UDP; trimmed `-80.1%` to the minimal independent accel freshness contract + JMM race fix. |

---

## 4. Complete Verified Release Scorecard (`ebd6b198b`, `v21.1.2-shark-alpha-v2`)

### 4.1 Build, Hygiene, Runtime, Memory, Calibration & GUI Gates

| Gate | Host | Result | Exact Measured Metrics |
|---|---|---|---|
| **Clean Tier 3 Gradle** (`spotlessCheck`, `:server:core:test`, `:server:desktop:test`, `:server:desktop:shadowJar`, `--rerun-tasks --no-daemon -PexcludeSoak --max-workers=8`) | Windows | **PASS** | **`979 / 979` JUnit PASS** (`964/964` core across `68` suites incl. `11/11` `CalibrationAndMountingAntiFlipTest` and `9/9` `ElbowMountAndLyingResetTest` + `15/15` desktop across `3` suites; `0` fail, `0` err, `0` skip, `0` flake, `3m 20s`); JAR `26,366,242 B` (`25.14 MiB`), SHA-256 `189a55f3...5ae0` |
| **Architecture & Bytecode Brick Check (`check_v2_brick.py`)** | Windows | **PASS 5/5** | `228` classes, max JVM method **`4,043 B < 7,000 B`** (`>=7k=0`, `>=8k=0`), `0` hot `Ref$*`, `0` non-ASCII (`40` changed files), `0` Android API 26 (`54` core files), frozen files (`Bone.kt`, `server/core/build.gradle.kts`) untouched |
| **`BgRef` Memory (`BgBytesProbe`, `<= 6.0 MiB`)** | Windows & Spark | **PASS** | Lazy **`0 B`**; active **`6,241,777 B` (`5.9526 MiB <= 6.0 MiB`)**; `0 B` post-solve growth (identical on both hosts) |
| **`Warm 2` Paced 2-Arm (`0 B` alloc, `< 15 s`)** | Spark / Windows | **PASS** | **`24/24` strictly `0 B` alloc** on both hosts; Spark **`7.836 s`** (`222.8 ms` work, `627` slices, `maxSlice 0.619 ms`); Windows **`11.707 s`** (`270.1 ms` work, `750` slices, `maxSlice 1.949 ms`) |
| **Tier 2 `50k` Soak (`PerformanceAndLeakSoakTest`, quiet CPU)** | Windows | **PASS 3/3** | Steady **`12.471 us/tick`** (`+0.01 MB`), active-reset **`13.920 us/tick`** (`p95 = 16.50 us`, `p99 = 32.30 us`, `+0.01 MB`), disabled `0.026 us/tick`, **`0.000000 mm`** max stretch |
| **`-Xmx128M` `--calib-eval --heap-ballast-check`** | Windows | **PASS** | **`21/21`** real (`0` FA/FR, `cv_prop_mean = 3.645%`, `upper_arm_cv = 1.063%`, `lower_arm = 3.299%`), **`15/15`** synth (`max = 0.651 cm`), `5/5` `mount_arms`, `120851 = 1.225 deg`, `044516` (`SOLVED`, `9/9`, `8/8`, `green = 8`), **`45 MB` ballast `0.07 MB < 6.0 MB`** |
| **Direct Set B (`051622`/`073346`/`091304`), `100657` & `134508`** | Windows | **PASS** | `051622`/`073346`/`091304`: all `armsSolved = true`, RMS `1.398 / 1.193 / 0.983 cm`, `k_sta = 1.0`, drift locked on `051622` (`0.000/0.000`) & unlocked on spins; `100657`: supine applied offset `0.0000 deg`, `L_UA -23.74 -> +5.01 deg`; `134508`: `6/6` repeat-cal `Rz180` preserved |
| **`27/27` `120 Hz` CMU SIL (`--engine java --full --max-speed`)** | Spark | **PASS 27/27** | `2.34 s`, **`100.00%`** exact passthrough, `0.000 deg` RMSE, `0.000 ms` lag, **`0.000000 mm`** stretch (`3.89e-13 mm` max) |
| **Electron GUI (`pnpm run lint && pnpm run build`)** | Windows | **PASS** | `tsc --noEmit`, `eslint --max-warnings=0`, `prettier --check`, `electron-vite build` all `exit 0` |
| **Sharded Fresh `Model: "pro"` PR Review + Hunk Re-Review** | Local | **`APPROVE`** | 5 pre-split shards (`39/39` files) + fresh hunk re-review (`9b5a145ea..ebd6b198b`, `9` files): **`0 P0 / 0 P1 / 0 P2`** |

### 4.2 Spark `41/41` Normal + `41/41` `Eq0` Continuous Gate (`7,635,609` Frames, `13.3671 hr`, `ref_v4_3`)

| Mode / Engine | Slot Mean MAE | Time-Wtd MAE | Clean `dur>10s` | Exc (`>=2/5/10s`) | Locks | `ARM_STARV` | NaN (L/R) | `ikFlips` | Lockups | Max Live/Ref Stretch (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Normal - frozen `v1`** | 8.6006 | 6.2257 | 27,115.4 s | 649/589/445 | 388 | 6 | 0/0 | 1 | 0 | 0.000533 / 0.000000 |
| **Normal - Stage 4 (`8a25b5843`)** | 7.1740 | 4.8214 | 18,376.0 s | 572/522/391 | 382 | 6 | 0/0 | 0 | 0 | 0.000534 / 0.000000 |
| **Normal - `alpha/v2` (`ebd6b198b`)** | **7.0879** | **4.7743** | **18,202.5 s** | **565/519/389** | **382** | **6** | **0/0** | **0** | **0** | **0.000534 / 0.000000** |
| **Eq0 - frozen `v1`** | 2.3534 | 2.4726 | 5,798.6 s | 201/185/114 | 427 | 2 | 0/0 | 0 | 0 | 0.000546 / 0.000000 |
| **Eq0 - Stage 4 (`8a25b5843`)** | 2.1654 | 2.3437 | 5,662.6 s | 203/185/119 | 425 | 3 | 0/0 | 28 | 0 | 0.000532 / 0.000000 |
| **Eq0 - `alpha/v2` (`ebd6b198b`)** | **2.1651** | **2.3436** | **5,662.5 s** | **203/185/119** | **425** | **3** | **0/0** | **28** | **0** | **0.000532 / 0.000000** |

- **vs frozen Java `v1`:**
  - Normal: **`-1.5126 deg`** mean MAE (`-1.4514 deg` time-wtd), **`-8,912.9 s`** `dur>10s`, **`73` wins / `5` losses `> 1 deg`** (also `kpi7_f_pull_gaze_ah 4.196 -> 0.220 deg` [`-94.8%`], `target_zero_bleed 1,174 -> 267` frames [`-77.3%`], `kpi8_false_alarm 72 -> 38` [`-47.2%`]).
  - `Eq0`: **`-0.1883 deg`** mean MAE (`-0.1290 deg` time-wtd), **`-136.1 s`** `dur>10s`, **`6` wins / `5` losses `> 1 deg`**.
- **vs Stage 4 anchor (`8a25b5843`) - strict Pareto win:**
  - Normal: `-0.0861 deg` mean MAE, `-173.5 s` `dur>10s`, **`7` wins / `0` losses `> 1 deg`** (best `103616:L_SH -4.305 deg`, worst `+0.106 deg`), `0` lost locks, `0` new `ARM_STARVATION`.
  - `Eq0`: `-0.0003 deg` mean MAE, `-0.1 s` `dur>10s`, **`0` wins / `0` losses `> 1 deg`** (worst `+0.098 deg`), `0` lost locks, `0` new `ARM_STARVATION`.
- **vs Wave 2A (`0868af5c0`):** Exact `0.000000 deg` Normal parity across `333/333` active slots; `Eq0` `+0.0002 deg` mean delta (`0/333 > 0.1 deg`, strictly from Fix A `armUpY` weighting on `141406_-05/-03:R_UA`).

### 4.3 Honest Remaining `5/5` `> 1 deg` Physical Boundaries vs Frozen Java `v1`

All 5 remaining Normal slots and all 5 remaining `Eq0` slots are pre-existing Stage 4 (`8a25b5843`) physical/safety boundaries (glance-HOLD protection, `0.095` arm curvature cliff, and cold-lock strap-eigenvalue floors); `0` regressions were introduced by Wave 2A/2B, and 3 of the 10 improved slightly vs `8a25b5843`:

| Mode | # | Clip : Slot | Frozen `v1` MAE | `8a25b5843` MAE | `ebd6b198b` MAE | Delta vs `v1` | Delta vs `8a25b5843` |
|---|---:|---|---:|---:|---:|---:|---:|
| Normal | 1 | `232252:L_SH` | 4.358 | 6.657 | 6.616 | +2.258 | -0.041 |
| Normal | 2 | `120851:L_UA` | 8.453 | 10.696 | 10.696 | +2.244 | +0.000 |
| Normal | 3 | `075537:L_UA` | 10.809 | 12.293 | 12.293 | +1.484 | +0.000 |
| Normal | 4 | `232252:R_UA` | 9.268 | 10.567 | 10.567 | +1.299 | +0.000 |
| Normal | 5 | `141406_-06:L_SH` | 9.239 | 10.810 | 10.496 | +1.257 | -0.313 (`dur>10s 129.7 -> 81.3 s`) |
| Eq0 | 1 | `120851:L_UA` | 8.017 | 10.456 | 10.456 | +2.439 | +0.000 |
| Eq0 | 2 | `230708:R_UA` | 40.346 | 41.498 | 41.479 | +1.133 | -0.020 |
| Eq0 | 3 | `120851:R_SH` | 3.228 | 4.273 | 4.273 | +1.045 | +0.000 |
| Eq0 | 4 | `141406_-04:R_UA` | 1.421 | 2.436 | 2.436 | +1.015 | +0.000 (`dur>10s 0.0 -> 0.0 s`) |
| Eq0 | 5 | `020547:L_SH` | 3.117 | 4.128 | 4.128 | +1.011 | +0.000 (`dur>10s 0.0 -> 0.0 s`) |

---

## 5. Next Phase Boundary

- **Phase 2 (`UnifiedCalibration*.kt`):** Any future calibration architecture cleanup or adaptive humeral STA / clavicle-rise / lying relative-to-chest arm recovery work proceeds cleanly atop `SlimeVR-Server origin/alpha/v2 @ ebd6b198b` (`v21.1.2-shark-alpha-v2`) without altering the verified online runtime core.
