# Chapter 06: Batch Calibration, Session Integrity, Support Telemetry & Phase 2B Rebuild (`alpha/v2 @ db4a69d1a`)

- **Target Release:** `SlimeVR-Server` branch `alpha/v2` @ `db4a69d1a` (`v21.1.3-shark-alpha-v2`, `dist/slimevr.jar` SHA-256 `94d89ffb308df6e37c07c9c4213121ed6c6902aa3776e573b16e2ba86d99c190`; Phase 1 online baseline `ebd6b198b` / `v21.1.2-shark-alpha-v2`)
- **Base Source Paths (`SlimeVR-Server`):**
  - Core IK: `server/core/src/main/java/dev/slimevr/tracking/processor/ik/` (abbreviated `ik/`)
  - Skeleton & Telemetry: `server/core/src/main/java/dev/slimevr/tracking/processor/skeleton/` (abbreviated `skeleton/`)
  - Tracker Resets: `server/core/src/main/java/dev/slimevr/tracking/trackers/` (abbreviated `trackers/`)
- **Retired `v1` Subsystems (NOT present in `alpha/v2`):** `TinyOri`, `HighDisturbanceTrackerFilter` (`K9`), `BlindTrackerAutoId.kt`, monolithic `AutoHeadingRecovery.kt`, `OtpeLegacyBatchWarmStart.kt`, `BackgroundReferenceMounting`, the `v1` `shark_py/` Python mirror, and the `5` monolithic `UnifiedCalibration{Preprocess,RolesAndCoresets,Init,Map,MapPost}.kt` files (replaced in Phase 2B by `10` acyclic `Calib*.kt` bricks).
- **Architectural Boundary:** Following Phase 1 (`48` `ik/*.kt`, `43,163` LOC) and Phase 2B (`db4a69d1a`, `53` `ik/*.kt`, `43,624` LOC / `43,677` lines), batch System-ID calibration is now split into **`10` strictly acyclic `Calib*.kt` bricks + thin `UnifiedCalibrationSolver.kt` facade** (`11` core files, `15,415` LOC, `0` cycles, max Phase 2B bytecode `2,383 B` `<init>` / `2,226 B` exec, `0` `Ref$*`), preserving `100%` external ABI and exact `0.000000` online parity across `42/42` Spark Normal + `Eq0`.

---

## 1. Architecture Role & Layer Boundaries

This layer owns everything outside the continuous `200 Hz` online heading/spine loops: guided and blind full-body calibration (proportions, mounting, 3D strap initialization, and accelerometer polarity detection), mid-session tracker-swap and strap-shift integrity checks, privacy-first `~200 Hz` recording, UI status snapshots, master SHARK ON/OFF bypass, and reset-time orientation guards.

```text
[200 Hz VRServer Pose Thread]
  |
  +--> CalibLifecycle (single-owner transaction: SETUP | PROPORTIONS | MOUNTING)
  |      |-- CalibBindings (pose-thread topology/geometry/polarity snapshot)
  |      |-- StandLock (Auto-Mount initial 1.0 s quiet / 6.0 s best-s anchor)
  |      |-- IkCaptureBuffer (<= 24k frames, 256 KiB paged CaptureFloats, 200->100->50 Hz)
  |      |-- HighRateRecorder.startCalibRecording() (dual-sink autocalib_* capture)
  |      +--> [CALIB_SOLVER Daemon, Thread.MIN_PRIORITY, ThreadRole.CALIB_SOLVER]
  |             +--> CalibBatch -> UnifiedCalibrationSolver (10 acyclic Calib*.kt bricks + thin facade, 15,415 LOC)
  |                    +--> Non-blocking poll() -> Calibrator apply/commit
  |                           |-- CalibRoles.permute / assign (complete permutations only)
  |                           |-- TrackerResetsHandler (YZX gimbal guard, Fix A armUpY)
  |                           |-- OTPE guarded merge (3.5-sigma Rao, autocalVerifiedMask)
  |                           |-- BgRef 0 s lockout handoff & WP1 O_24 polarity seed
  |                           +--> SessionShiftDetector.markCalibratedThisSession()
  |
  +--> SharedRawPoseRing (50 Hz, CAP=2048, ~41 s)
  |      |-- LiveSwapMonitor (split worker/rawRingLock, pooled SwapSnapshot, 0.4/6 ms pacer)
  |      +--> SessionShiftDetector (Phase-1 4-cue 20 s + Phase-2 5 s leg loc_hinge)
  |
  +--> HighRateRecorder (SLIMEHR1 / SHARK-HRR-v1, manualSession + calibSession, zero-PII)
  +--> IkStatusSnapshotBuilder (DTO views, 3D PCB visual normal projection, filtering alert)
  +--> IkHeadingConfigManager (ik_heading_config.yml, master sharkEnabled bypass, T1..Tn salt)
```

### 1.1 Module Ownership Inventory (`db4a69d1a`)

| Module (`SlimeVR-Server`) | LOC | Layer Role & Strict Boundary |
|---|---:|---|
| `ik/CalibLifecycle.kt` | 292 | Single-owner transaction coordinator (`SETUP`, `PROPORTIONS`, `MOUNTING`), `300 s` auto-stop, pause sync, non-blocking poll/commit. |
| `ik/CalibBatch.kt` | 95 | Transfers sole buffer ownership to `CALIB_SOLVER`, freezes 13-bone `CalibGeometry`, dispatches `UnifiedCalibrationSolver`. |
| `ik/CalibRoles.kt` | 131 | `CalibPolarityHandoff`, complete-permutation `CalibRoles.permute` / `assign`, and pose-thread `CalibBindings` staleness/WP1 validation. |
| `ik/IkCaptureBuffer.kt` | 441 | `-Xmx128M`-safe paged `CaptureFloats` (`256 KiB` pages), `<= 24k` in-place compaction, lossless raw ingest, lazy `Hand` allocation (`-1.42 MiB` handless). |
| `ik/StandLock.kt` | 107 | Online Auto-Mount `State.STANDING` initial anchor trigger (`1.0 s` quiet / `6.0 s` fallback). |
| `ik/CalibrationSig28.kt` | 93 | Stateless 1D sagittal curved-spine pitch model for batch calibration FK (distinct from live 3D `M2c` `AnalyticalSmoothSpine`). |
| `ik/ContinuousMountingCalibrator.kt` | 645 | Auto-Mount state machine, Fix C drift clamp, `8T` foot/extra align, OTPE prior/merge (`0` `Ref$*`), deferred swap apply with `lrConfident`. |
| `ik/PhysicsProportionsCalibrator.kt` | 345 | Proportions status classifier, proposal generator, bone/floor apply (owns `resetFloorLevel()` whenever `!localizer.getEnabled()`), OTPE cold warm-start merge. |
| `ik/FirstTimeSetupCalibrator.kt` | 269 | Guided and blind `6/7/9T` single-pass onboarding coordinator. |
| `ik/UnifiedCalibrationSolver.kt` + `10` `ik/Calib*.kt` bricks (`11` core files) | 15,415 | Strictly acyclic FP64 batch System-ID engine (`Solver` `853`, `Preprocess` `1,882`, `PairAccelFit` `1,020`, `PolarityStage0B` `551`, `StandAndRoles` `1,616`, `Coresets` `1,441`, `Stage1Init` `1,193`, `ArmWristInit` `1,096`, `MapResiduals` `2,566`, `MapOptimizer` `1,576`, `MapExport` `1,621`; max `2,383 B` `<init>` / `2,226 B` exec, `0` cycles, `0` `Ref$*`). Phase 2B complete. |
| `ik/LiveSwapMonitor.kt` | 246 | Cooperatively paced split-lock live swap monitor over `SharedRawPoseRing` with `@Volatile releaseGen` race guard (replaces retired `BlindTrackerAutoId.kt`). |
| `ik/SessionShiftDetector.kt` | 1,072 | Causal `0 B`-alloc Phase-1 startup + Phase-2 sliding leg `loc_hinge` strap-shift monitor (`18 KiB` onset metadata). |
| `skeleton/HighRateRecorder.kt` | 1,489 | Dual-sink (`manualSession` + `calibSession`) zero-GC `SHARK-HRR-v1` binary/metadata/reset recorder with `2 s` bounded shutdown. |
| `ik/IkStatusSnapshotBuilder.kt` | 630 | UI DTO builder, structural slot ownership, filtering warning, and 3D PCB visual normal projection (`makeVisual`). |
| `ik/IkHeadingConfigManager.kt` | 288 | Atomic sibling YAML (`ik_heading_config.yml`) persistence, master `sharkEnabled` bypass, salted `T1..Tn` pseudonym resolver. |
| `trackers/TrackerResetsHandler.kt` | 1,277 | Upstream reset handler hardened with sideways `YZX` gimbal-lock fallback and Fix A `armUpY` supine `resetYaw()` guard. |

### 1.2 Boundary Clarifications (`alpha/v2` Code Truth vs `alpha/v1`)

1. **`BlindTrackerAutoId.kt` is retired:** Its duties are cleanly split across `CalibRoles.kt` (complete-permutation assignment + pose-thread bindings), `CalibStandAndRoles.kt` (`verifyAndReassignRoles`, `supportedCycles`), `LiveSwapMonitor.kt` (split-lock live swap monitoring), and `CalibLifecycle.kt` (transaction lifecycle).
2. **`ShoulderMount.kt` (`302 L`) is NOT a batch calibrator:** It runs inside `BackgroundReferenceEstimator` (`BgWindow`) after body smoothing and before 6-DoF arm HMM filtering, estimating historical chest/shoulder mount (`gait` + `flex` 13-pass Cauchy IRLS, clamped `[-30, +30] deg`, `176 B` scratch + aliased `w.a`/`w.b`) so arm shoulder pivots stay accurate. See [Chapter 04](04_background_reference_and_arms.md).
3. **Floor ownership is strictly partitioned:** `PhysicsProportionsCalibrator.applyLengths()` owns `legTweaks.resetFloorLevel()` whenever `!localizer.getEnabled()` (both `applyMounting == true` and `false`, hardened in Phase 2B Bonus #1), alongside Full Reset. `ContinuousMountingCalibrator.applyOutcomeToSkeleton()` **explicitly never** calls `legTweaks.resetFloorLevel()`.
4. **Configuration isolation:** All SHARK toggles, master bypass, learned strap/mounting offsets, and tracker pseudonym salts live strictly in sibling `ik_heading_config.yml`; stock `vrconfig.yml` and SolarXR (`ws://localhost:21110`) remain untouched by default.

---

## 2. Exact Inputs, Outputs, State Contracts & `-Xmx128M` Concurrency Model

### 2.1 Calibration Lifecycle State & Thread Contracts

- **Single-Owner Transaction (`ik/CalibLifecycle.kt:12-81`):** Only one mode (`SETUP`, `PROPORTIONS`, `MOUNTING`) can run at a time on the `VRServer` pose thread. Calling `start(mode)` first runs `invalidate()`, bumping `epoch`, cancelling any active capture/job across all three calibrators, closing prior calibration recordings, snapshotting `CalibBindings(skeleton)`, setting `started = Long.MIN_VALUE`, pausing online tracking (`pause(true)` -> `IkHeadingManager.syncCalibrationPause()`), resetting `liveSwapMonitor`, and starting dual-sink `highRateRecorder.startCalibRecording(mode.name.lowercase())`.
- **Pause Propagation (`ik/IkHeadingManager.kt:1253-1271`):** Entering or leaving calibration pause resets `frontEndBus`, `sharedRawPoseRing.onPauseOrUnpause()`, `postureState.onPauseOrRecenter()`, `sessionShiftDetector.onResetOrPause()`, and (on pause entry) `trackerAccelPolarityMonitor.onPauseTracking()`, then propagates pause state to `analyticalSpine`, `autoHeading`, and `backgroundReferenceEstimator`.
- **Hard `5:00` (`300 s`) Auto-Stop Including During `pauseTracking` (`ik/CalibLifecycle.kt:126-150`, `ik/IkHeadingManager.kt:152`):** Every tick validates `binding?.matches() == true`; mismatch aborts cleanly (`"Tracker assignments or calibration changed. Start a new capture."`). While `job == null`, `started` latches on the first tick, and once `now - started >= MAX_CALIB_DURATION_NS` (`300_000_000_000L`), `CalibLifecycle` fires `stop(mode, automatic = true, swaps = false)`. During user `pauseTracking`, `IkHeadingManager` calls `calibration.tick(nowNs, false)` so the `300 s` deadline still fires while `gap()` suppresses paused sample ingest and `poll()` defers commit until unpause (`L167`).
- **Off-Pose-Thread Batch Execution (`ik/CalibLifecycle.kt:22-46`, `ik/CalibBatch.kt:40-95`):** Heavy solves never block the `200 Hz` pose thread. `CalibBatch.freeze()` transfers sole ownership of `IkCaptureBuffer` to a single-thread daemon `CALIB_SOLVER` (`Thread.MIN_PRIORITY`, `IkThreadSchedulerHook.applyToCurrentThread(ThreadRole.CALIB_SOLVER)`). `Job.run()` clears `input = null` in `finally` (`L27`) so capture pages become GC-eligible immediately.
- **Non-Destructive Commit (`ik/CalibLifecycle.kt:163-290`, `ik/IkHeadingManager.kt:1503-1552`):**
  - `poll()` checks `@Volatile request.result`, defers while `s.getPauseTracking()` or `(hmdRecenterGuard.isStabilizing && mode == MOUNTING && value.mount.valid)`, and validates `request.epoch == epoch && binding.matches(committing = true)`.
  - `SETUP` and `PROPORTIONS` store a reviewable proposal and unpause; `MOUNTING` auto-applies immediately and keeps a refreshed `CalibBindings(s)` only if `swapCandidates.isNotEmpty()` for deferred swap acceptance (`action(MOUNTING, "apply", swaps = true)`).
  - `needPause` pauses tracking during `action(..., "apply")` **only** when mounts or swaps actually change, preventing no-op applies from wiping `FrontEndSignalBus` continuity.
  - `completeCalibration(...)` executes in strict order: (1) `frontEndBus.bindCalibratedSources`, `seatedLyingDrift.resetSlot`, OTPE edge reset (if `!mounted`), async `forgetReassignedStraps` in YAML; (2) `setNominalPriorsFromSkeleton`; (3) `onMountingReset(yawResetIncluded = applied.mounted, sharkCalibrated = applied.mounted, changedSlots = changed)` + `sessionShiftDetector.markCalibratedThisSession()` + async `persistWarmStartOffsetsAsync(applied.gamma)` when mounted; (4) live `syncBindingsFromSkeleton` + WP1 `applyCalibAccelPolarityHandoff`.

### 2.2 Raw Sensor Ingest, `CalibBindings` & WP1 Polarity Revalidation

- **`CalibBindings` (`ik/CalibRoles.kt:55-104`):** Pose-thread snapshot of `CalibGeometry` (13 `SkeletonConfigOffsets` + `handY = 0.035` + `handZ = 0.13`, checked by exact double bits), `headTracker`, 11 skeleton slots, every physical body IMU in `pool`, its `trackerPosition`, FP64 `copyRightMountRotD`, `status.sendData`, `needReset`, `accelPolarityOp`, `accelPolarityTrusted`, `accelPolarityConfirmedQuarantine`, `accelPolarityHwGen`, and `(device as? UDPDevice)?.protocolVersion ?: -1`. Any mutation invalidates the transaction (and `committing = true` also rejects trackers that dropped `!status.sendData`).
- **Lossless Raw Ingest (`ik/IkCaptureBuffer.kt:169-294`):**
  - **HMD freshness & pause parity (`C4`, `L170-190`):** Requires `!pauseTracking`, `head.status.sendData`, `hasRotation && hasPosition`, `headStamp > 0`, monotonic `headStamp >= lastHead`, `now - headStamp <= CAPTURE_AGE_NS` (`100 ms`), and finite pose; otherwise calls `gap()` (`runStart = count`, clears `lastNs`/`nextNs`/`hands`). At least one sensor or HMD timestamp must advance.
  - **Per-slot IMU freshness (`L217-232`):** Uses `limit = if (imu) max(100 ms, hardPacketAgeMs(tr)) else 100 ms` so `50 Hz` IMUs never starve. Reads unfiltered `tr.getRawRotation()` and lossless **`tr.getRawAcceleration()`** (`L222, L276`) - never `getAcceleration()`, which zeroes quarantined slots and hides pre-confirmed polarity ops. Unfresh or non-finite acceleration writes `Float.NaN` (never `0f`).
  - **WP1 prior polarity capture (`L243-274`):** Double-reads `tr.accelPolarityHwGen` (`g0`/`g1`) and `UDPDevice.protocolVersion`. Maps `tr.accelPolarityOp` (`1..23`) through the verified `24/24` bijection `IkDefaults.ikDefaultsO24ToIkMathO24` into `priorPolarityO24Idx[k]` alongside `priorPolarityQuarantined[k]`. Any mid-capture `hwGen` or `protocolVersion` change (or torn `g1 != g0`) resets the prior to `(0, false)`.

### 2.3 `-Xmx128M` Memory Architecture & G1GC `< 512 KiB` Humongous Cliff Compliance

Stock SlimeVR Electron launches `java -Xmx128M` (with `~45 MB` live server heap ballast). Under `-Xmx128M`, G1GC chooses `1 MiB` heap regions, so **any single contiguous array exceeding `512 KiB` (`regionSize / 2`) becomes a humongous allocation** that fragments heap and causes `OutOfMemoryError` on `300 s` captures. Every buffer across capture, preprocessing, MAP solve, and live swap monitoring stays strictly below `512 KiB`:

| Subsystem & Buffer | Code (`SlimeVR-Server`) | Sizing & Peak Single Array | `-Xmx128M` Mechanism |
|---|---|---|---|
| `IkCaptureBuffer` `q` (`24k * 11 * 4`) & `a` (`24k * 11 * 3`) | `ik/IkCaptureBuffer.kt:15-46` | Paged `CaptureFloats`: `65,536` floats = **`256 KiB` / page** | Bit-indexed pages (`p = idx ushr 16`, `off = idx and 65535`); lazy allocation. |
| `IkCaptureBuffer` `t`, `hPos`, `hRot`, `valid`, `Hand` | `ik/IkCaptureBuffer.kt:56-61, 98-101` | `t`: `192 KiB`, `hPos`/`Hand.pos`: `288 KiB`, `hRot`/`Hand.rot`: `384 KiB`, `valid`: `96 KiB` | Every array `< 512 KiB`. At `count >= 24_000`, `reserve()` compacts even indices in-place (`200 -> 100 -> 50 Hz`, `stride *= 2`, `0 B` extra alloc; `direct()` keeps phase-aligned stride). |
| `CalibPreprocess` streaming & `SparseYSteps` | `ik/CalibPreprocess.kt:79-145, 1683` | `40 Hz` (`nU <= 12,041` for `300 s`), 1 tracker at a time (`d = 4` `q`, `d = 3` `w/alpha/a`): max **`385 KiB`**; `MAX_PERIOD_SAMPLES = 4096` + `SparseYSteps` | Eliminates `nRaw >= 65,535` humongous array cliff; single reusable `IdentificationScratch`; `DspFilters.zpSvf4AndAccel` slices at `min(3, d)`. |
| Memory Barriers #1 & #2 + compact LM/Laplace | `ik/UnifiedCalibrationSolver.kt:662, 760`, `ik/CalibStandAndRoles.kt`, `ik/CalibMapResiduals.kt` | **Barrier #1:** `RoleScratch` (~10.1 MiB, max `423.32 KiB`) scoped/freed before Stage 2; **Barrier #2:** `proc.release()` before wrist/MAP; compact `maxStageDim^2 <= 279.07 KiB` | **`~11-15 MiB` lower peak heap** (`-10.1 MiB` scoped `RoleScratch`, `-3.2 MiB` deleted/compacted MAP matrices, `-1.42 MiB` lazy `Hand`), `0` arrays `>= 512 KiB`. |
| `LiveSwapMonitor` `SwapSnapshot` | `ik/LiveSwapMonitor.kt:52-75`, `ik/IkCaptureBuffer.kt:17-20` | `CAP = 2048` (`q`: `288 KiB`, `a`: `216 KiB`); flat `CaptureFloats` enforces `size < 131,068` (`< 512 KiB`) | Single `@Volatile` pooled workspace cuts per-eval churn **`-99.9%`** (`~28 MB -> ~25 KB`), freed cleanly on `releaseWorkspace()`. |

### 2.4 Lock Hierarchy & Concurrency Contracts

| Module | Locks & Ordering | Pose-Thread Guarantee |
|---|---|---|
| `CalibLifecycle` / `CalibBatch` | Pose thread owns state; `CALIB_SOLVER` daemon runs isolated immutable `CalibBatch`; handoff via `@Volatile result` | Zero blocking waits on pose thread (`poll()` is `O(1)`); `input = null` in `finally`. |
| `LiveSwapMonitor` | `worker: ReentrantLock` (`tryLock()`) -> `sharedRing.rawRingLock` (`O(1)` `System.arraycopy` via `snapshotForSwap`) | Pose-thread max stall cut `417x` (`68.528 -> 0.164 ms`); `SwapSnapshot` allocated outside `rawRingLock`; epoch/dismiss re-checked under `rawRingLock` before publish. |
| `SessionShiftDetector` | `@Synchronized` pose-thread step over `SharedRawPoseRing` + `PostureAndStandingState` | `0 B` heap allocs, `18 KiB` metadata, zero private pose rings. |
| `HighRateRecorder` | `routeLock` (O(1) queue routing/detachment only, zero disk I/O) + `sessionLock: ReentrantLock` (lifecycle/shutdown) | Zero-GC `512`-frame ring pool on pose thread; unified `2 s` shutdown deadline (`writer.join(2_000L)`), detached `manualSession` prevents wedged-writer hangs or resurrection. |

---

## 3. Step-by-Step Physics & Exact Equations

### 3.1 Stage 0A: Uniform `40 Hz` Preprocessing, `C1` Freshness & `C3` Optical Freeze Padding

In `UnifiedCalibrationPreprocess.kt:935`, raw captures (`dur in [0.25, 301.0] s`) are resampled to uniform `40 Hz` (`dt = 0.025 s`) with `0.4 s` boundary trims, startup `(0,0,0)` HMD and identity-IMU prefix masking, and HMD step/splice break detection.

1. **`C1` per-slot freshness (`UnifiedCalibrationSolver.kt:190`, `UnifiedCalibrationPreprocess.kt:21-24`):**
   ```text
   slotValidRaw(i, rawSlot) = (((connMask[i] ?: -1) & (freshMask[i] ?: -1)) & (1 << rawSlot)) != 0
   ```
   A slot is active only if connected and fresh on `> 50%` of frames (`L1014`).
2. **`C3` controller optical freeze and dropout edge padding (`prepCtrlPos`, `UnifiedCalibrationPreprocess.kt:426-517`):**
   - Bit-identical freeze detector (`G1`): increment `runFreeze` whenever `||p[u] - p[u-1]|| < 1e-7 m`; at `runFreeze == 3`, retroactively invalidate `validU[u-2] = validU[u-1] = false` so freeze onsets never leak into `R4`.
   - Teleport & reach gate: reject if `dGood > max(0.14, 4.0 * dtGood)`, high-rate raw jump `> 0.05 m` in `< 0.015 s`, or `||p_ctrl - p_hmd|| not in (0.08, 1.55) m`.
   - Gap bridging & `G2` padding: linearly bridge only tiny gaps (`gapLen <= 4` and `dt <= 0.15 s`) inside `filtValidU` while keeping `validU = false`; pad every unbridged jump or `filtValidU` transition (including all `> 0.30 s` optical dropouts) by `+-padSamples = +-max(3, round(0.125 * fsWork))` (`+-5` frames / `+-0.125 s` at `40 Hz`) in `coresetValidU`.
3. **Zero-phase per-tracker streaming (`UnifiedCalibrationPreprocess.kt:732-933`):** Each active tracker is filtered alone through `DspFilters.zpFiltFiltExact` (`fc = 4.2 Hz`, `zeta = 1 / sqrt(2)`, `gapResetS = 0.15 s`) to produce `qFilt`, `wFilt`, `alphaFilt`, and `aFilt` with `0.000 ms` phase lag.

### 3.2 Stage 0B: `O_24` / `-O_24` Polarity Peeling & WP1 Affirmative-Identity Survival

For each excited IMU pair `(k, r)` over up to `220` excited frames (`thresh = 0.35`, `minCount = 30`, `rmsA[k] >= 0.16 m/s^2`), `detectAndHandleAccelPolarity` (`UnifiedCalibrationPreprocess.kt:1975-2326`) evaluates joint acceleration consistency under candidate orthogonal chip transforms `M in O_24 union (-O_24)` using `pairAccelFitFast` (`nYaw = 12`, `ridge = 0.05`, `uCap = 0.45 m`):

```text
a_world_cand(t) = R_k(t) * M * R_k(t)^T * a_filt_k(t)
K_w(t)          = [alpha_k(t)]_x + [omega_k(t)]_x^2
r_pair(t)       = (a_world_cand(t) + K_w_k(t) * R_k(t) * u_k) - (a_world_r(t) + K_w_r(t) * R_r(t) * u_r)
```

- **Proper vs improper reflection discrimination (`L2188-2241`):**
  Let `eI` be the identity fit MSE, `bestE` the best proper `O_24` MSE, `bestImpE` the best improper `-O_24` (`det(M) = -1`, keyed negatively as `-(bestImpO + 1)`) MSE, `ratio = bestE / (eI + 1e-12)`, `r2B = 1 - bestE / varR`, `r2Imp = 1 - bestImpE / varR`, `ratioImp = bestImpE / (eI + 1e-12)`, and `r2IBoth = 1 - eI / min(varK, varR)`.
  - Improper reflection wins (`impBeatsProper`) iff `r2Imp >= 0.35 && ratioImp < 0.55 && bestImpE < bestE` and at least one separation rule holds: `(r2Imp > r2B + 0.10 && (r2Imp >= 0.70 || vcImp > 0))`, `(bestImpE < 0.50 * bestE && vcImp > 0.35)`, or `(vcProper < -0.25 && vcImp > 0.35)`.
  - Proper fault votes require `bestO != O24_IDX_IDENTITY && ratio < 0.55 && r2B > 0.25`.
  - Candidate `R^2` anchor pruning (`L2254-2261`): `anchorR2 = max(topCandR2, maxStrongIdR2)`; drop any candidate with `candMaxR2 < anchorR2 - 0.15` when `anchorR2 >= 0.80`.
- **Iterative sparse peeling (`L2274-2326`):** Peels at most one slot per round (`votes >= 2 && votes > strongIdAgree`, or leaf fallback `votes == 1 && strongIdAgree == 0 && ratio < 0.32 && r2 > 0.55`). Proper faults with `mode == "auto" && maxR2 >= 0.42` are unflipped in place (`applyO24ToSlotStreamInPlace`, `quarantinedForSolver[k] = false`, `faultDetectedMask` bit set); improper `-O_24` reflections and low-`R^2` faults are strictly quarantined (`quarantinedForSolver[k] = true`) and removed from `validRefs`.
- **WP1 affirmative-identity survival (`L2229-2245, 1930-1973`):**
  - `affIdAgree` requires `r2IBoth > 0.65 && ratio >= 0.80 && ratioImp >= 0.80`, plus `eI < 0.55 * ePrior` if `hasPriorOp`, and `eI < 0.70 * bestImpE` if `priorQuar`.
  - `decidedIdentity[k]` holds iff `(affIdAgree >= 2 && affIdAgree > totalFaultVotes)` or `(refEvalCount == 1 && affIdAgree == 1 && totalFaultVotes == 0 && maxAffIdR2 >= 0.75)`.
  - Unpeeled slots with `!decidedIdentity[k]` set `evaluated[k] = false` (leaving live `TrackerAccelPolarityMonitor` untouched on short/inconclusive repeat calibrations) and carry forward any surviving prior op, applying proper prior ops **exactly once** (`L1961`) because batch calibration ingests lossless `getRawAcceleration()`.
- **Real-signal proof (`user1_134508`, `[78.0, 88.0] s`):** Protocol `< 22` aux `HIP = Rz180` (worn `90 deg` sideways) anti-correlates against `CHEST` at `r = -0.920` along sensor X (world Z `r = -0.528`); applying `Rz180` flips correlation directly to `r = +0.920` (world Z `r = +0.667`).

### 3.3 Stage 1A/1B/2: Stand Anchor, Role DFS, Uniform Pose-Cloud FPS & Fix B `ArmCoreset`

1. **Stand-canonicalized `S^1` collapse (`UnifiedCalibrationSolver.kt:307`):** Relative to one calm upright instant `t_0` (`StandLock` or `selectStandAnchor`), every IMU's arbitrary 3D physical mounting `R_raw(t_0)` cancels algebraically, collapsing 3-DOF mounting per slot to a single 1-DOF azimuth `alpha_k in S^1` around gravity:
   ```text
   R_delta_k(t) = R_raw_k(t) * R_raw_k(t_0)^T
   R_bone_k(t)  = R_y(psi_0 + dpsi_k(t)) * R_y(alpha_k) * R_delta_k(t) * R_y(-alpha_k)
   ```
2. **Batch role verification (`UnifiedCalibrationRolesAndCoresets.kt:474-1240`):** Combines `JointMotion` `d = 3` `zpSVF4` acceleration coupling, hinge-axis correlation, and forearm-sphere constancy into a DFS Bayes-factor search. `supportedCycles` (`L1171-1239`) decomposes the assignment into complete disjoint permutation cycles (requiring `margin > 0.65`, or `margin >= -0.05` with `legTurn || armTurn || handSwap || restoresPelvis`), never emitting partial cycles or hardcoded pair lists.
3. **Uniform Pose-Cloud FPS ("White Balls on Water", `fpsWhiteBalls`, `L1432-1527`):** Prevents thousands of idle standing frames from drowning brief bends and squats.
   - Start ball minimizes `||z_i - med(z)||^2 / (validW[i] + 1e-3)` over `validW > 0.04`; subsequent greedy farthest points require `validW > 0.18` until `minDist^2 < radius^2` (with one optional refinement pass at `0.18 * h`, `limit <= 130` if `nChosen in 8..35`).
   - Voronoi spike damping assigns each valid frame to its nearest ball `b`, sums weights into `ballSumW[b]`, and weights each selected ball by:
     ```text
     wBall[b] = clamp( (ballSumW[b] / (ballSumW[b] + 1.5)) * validW[idx[b]], 0.05, 1.0 )
     ```
   - Four independent coresets: **Head/Neck** (`d = 3`, `h = 0.14`, `<= 180`), **Lower Body** (`d = N_low + 1 + 2`, `h = 0.055`, `<= 220`), **Arms** (`d = 6`, `h = 0.14`, `<= 160` per side / `320` total), **SVF4 Excited** (`d = 7`, `h = 0.22`, `<= 180`).
   - **Real-signal proof (`074153`, `[0.0, 211.0] s`):** Time-uniform sampling packs `81.0%` of samples into idle standing (`< 15 deg` chest tilt, `< 20 deg` knee bend); uniform FPS cuts idle-cluster share to `21.7%` across `87.1 deg` bows and `91.8 deg` squats.
4. **Fix B: Saturation-gated stratified `ArmCoreset` & capped `reqBent` (`UnifiedCalibrationRolesAndCoresets.kt:2489-2555`):**
   - Triggers **strictly** when arm FPS saturates (`aIdx.size >= 160`) AND fewer than `32` selected balls satisfy bent-elbow reach `dRel = ||p_ctrl - (p_hmd - [0, 0.14 * standH, 0])|| / standH < 0.38` (`standH = max(1.10, yStandHmd)`).
   - Splits valid frames into `cvBent` (`maxBalls = 40`) and `cvRest` (`remBalls = max(1, 160 - fpsB.idx.size)`), runs `fpsWhiteBalls(..., h = 0.14)` on each, and merges sorted by frame index.
   - Capped `reqBent` at both conditioning gates (`flexDeg in [65, 135]`, `sv1 >= 12.0 && cond <= 12.0`):
     - Stage 1C wrist IRLS (`UnifiedCalibrationInit.kt:1733-1736`): `reqBent = min(capBent, max(floorBent, ceil(0.10 * mObs)))` with `(floorBent, capBent) = (8, 12)` for 2 arms or `(6, 6)` for 1 arm.
     - Stage 4 arm gate (`UnifiedCalibrationMapPost.kt:168-170`): `reqBent = min(capBent, max(8, ceil(0.10 * totalArmBalls)))` with `capBent = 12` (2 arms) or `8` (1 arm), plus `totalArmBalls >= 12` and `anyArmExcited` (`ang95 >= 20 deg && posStdM >= 0.05 m`).
   - **Real-signal proof (`073346`, `[0.0, 41.82] s`):** Fast straight-arm spinning (`1,268 deg` travel) occupies `73.8%` of frames (`124/168`, median `d_rel = 0.984`); Fix B preserves the `44` bent-elbow samples (`26.2%`, median `d_rel = 0.554`) and restores `armsSolved = true`.

### 3.4 Stage 1C & Stage 3: Joint Lie-Group MAP Bundle Adjustment

Stage 1C (`UnifiedCalibrationInit.kt:429`) runs coarse `S^1` azimuth basin searches (torso 36-pt, legs 24x24 planted FK + `zpSVF4`, feet 36-pt), applies two-evidence `StandLock` / `6T` circular `estimateRobustPsiBody0` (`L784`), computes the `1.0 Hz` `Crit2` knee-flexion `FloorDamper` gain (`L1290`), releases `proc.release()` (`UnifiedCalibrationSolver.kt:874`), and runs `resolveArmWristTargets` (`L2056`) including Quest Pro ergonomic `c_hat` refinement (`tryRefineErgonomicGripCand`, `L1812-1940`).

Stage 3 (`UnifiedCalibrationMap.kt:3396`) runs box-constrained Levenberg-Marquardt (`runBoxLm`, `L3157`) wrapped in Cauchy IRLS (`runCauchyIrls`, `L3287`) strictly **floor-free** (`runStage3FloorFree`), keeping bone lengths free internally as nuisance parameters (discarded at output when `fixedBoneLengths == true`):

1. **`R1` Head-Neck with `M1a` Torso `p_c7` Counter-Sway Subtraction (`UnifiedCalibrationMap.kt:1561-1624, 1939-1991`):**
   ```text
   p_c7_head(m) = (0.6154 * b[2] + b[3]) * rCh_y + (0.3846 * b[2] - b[3]) * rWa_y + b[4] * rHp_y
   r_R1(m)      = ( (p_hmd(m) - p_c7_head(m)) + R_hmd(m) * [0, -L_neck, L_head]^T - c_c7 ) / 0.014
   ```
   Subtracting torso-only `p_c7` counter-sway (frozen outside `runBoxLm`) cut `074153` `R1` RMS `-46.3%` (`2.70 -> 1.45 cm`) and tightened `yFloorSigmaCm` (`3.074 -> 2.764 cm`).
2. **`R2`/`R3`/`R6` Planted-Foot Relative Bouts (`TridiagVarPro`) & `CalibrationSig28` Spine (`UnifiedCalibrationSolver.kt:537-629`, `CalibrationSig28.kt:55-91`):**
   - `TridiagVarPro` analytically eliminates per-frame horizontal foot anchors `(c_x[m], c_z[m])` in `O(M)` via Thomas tridiagonal factorization over planted-foot weights `lam[m] = (lowerW[m] * spSide[m]) / sigmaR2T[m]^2` and inter-frame step/rocker couplings `kap[m] = 1 / max(qSide[m], 1e-8)`, cancelling any constant playspace floor shift identically.
   - `CalibrationSig28` computes sagittal pitch deltas `[dNk, dCh, dCh, dWa]` scaled by the zero-phase `1.0 Hz` `Crit2` `FloorDamper` gain `dg`:
     ```text
     gFwd     = smoothstep((thChDeg - 24.0) / 36.0)
     gWa      = smoothstep((thWaDeg - 22.0) / 36.0)
     gDeep    = smoothstep((thChDeg - 55.0) / 45.0)
     wRound   = sigmoid((totSpineDeg - 28.0) / 7.5)
     effCurve = 3.0 * softplus((totSpineDeg - 8.0) / 3.0)
     dChDeg   = 14.5 * tanh(gFwd * (0.09 * effCurve * (1 - wRound) + 0.27 * wRound * effCurve) / 14.5)
     dWaDeg   =  5.0 * tanh(gWa  * (0.12 * softplus((flexLumbDeg - 10.0) / 3.0) + 0.15 * wRound * softplus((flexLumbDeg - 15.0) / 3.0)) / 5.0)
     dNkDeg   = 14.0 * tanh(gDeep * wRound * (0.40 * softplus(extCervDeg / 4.0) + 0.56 * softplus((thHmdDeg - 30.0) / 4.0)) / 14.0)
     ```
3. **`R4` Curved-Spine Arms, `D2a` Deep-Squat De-Weight, `k_sta` Split & Quest Pro `c_hat` (`UnifiedCalibrationMap.kt:427-436, 1626-1732, 2291`):**
   - Shoulder pivot `p_sh = p_neck + 0.5 * W_sh * rCh_x - d_sh * u_cy` passes through `Sig28` curved-spine rotations (`dn = dNk * dg`, `dc = dCh * dg`, with `w6t` SLERP waist synthesis when `!hasWaist`).
   - **`D2a` deep-squat attenuation (`L427-436`):**
     ```text
     u_sq     = clamp((chTiltDeg - 30.0) / 30.0, 0.0, 1.0)
     w_sq     = 1.0 - 0.80 * (u_sq^2 * (3.0 - 2.0 * u_sq))   // 1.0 at <= 30 deg -> 0.20 at >= 60 deg
     sqrt_w_m = sqrt(ad.w[m] * w_sq)
     ```
   - **`D2a` `k_sta` split (`UnifiedCalibrationMap.kt:637-639, 1025-1028, 2291`):** Auto-Mount (`fixedBoneLengths == true`) sets `idxArmKsta = -1` so `k_sta = 1.0` (exact match to live `HumanSkeleton`/`BgRef`). Proportions (`fixedBoneLengths == false`) keeps `k_sta in [0.91, 1.04]` with Gaussian prior `(0.955, 0.025)`, scaling humeral elevation `acos(dot(u_ua, u_cy))` by `1 / k_sta` (clamped `<= 3.08 rad`). Result: `upper_arm` CV drops **`-49.1%`** (`2.089% -> 1.063%`), `cv_prop_mean` drops `3.741% -> 3.645%`.
   - **Quest Pro ergonomic `c_hat` (`UnifiedCalibrationInit.kt:1812-1940`):** Estimates mirror-symmetric unit grip direction `(cx, cy, cz)` around `dHand = hypot(0.035, 0.13)`; accepts only if grip delta `in [5.0, 40.0] deg`, `cz < -0.35`, `L_la / L_ua in [0.62, 1.25]`, conditioning preserved, and strict RMS improvement `candAdpt.rmsInCm < winner.rmsInCm - 1e-4`.
4. **`R5` `zpSVF4` Joint-Acceleration Strap Lever Arms & `R8` Fix C Arm-Drift Gate (`UnifiedCalibrationMap.kt:625-635, 2883-2927`):**
   - `R5` fits 3D strap lever arms `uHat` on active `zpSVF4` edges (`E0..E8`), using all-edge anatomical MAP priors (`evalPriorResiduals`) rather than `(0,0,0)` anchors.
   - `R8` places per-IMU yaw drift splines: closed-chain body/leg slots use heavy-tailed `Student-t(1)`, whereas open-chain floating upper arms (`7..8`) use strictly convex `Pseudo-Huber (d = 3.0)`:
     ```text
     r_PH(z; d) = sgn(z) * d * sqrt( 2 * (z / d)^2 / (sqrt(1 + (z / d)^2) + 1) )
     ```
   - **Fix C `720 deg` torso-travel short-capture gate (`UnifiedCalibrationMap.kt:625-635`, `ContinuousMountingCalibrator.kt:186-204`):** Suppresses upper-arm drift knots and clamps `endDriftRad[7..8] = 0.0` whenever `fixedBoneLengths && spliceBreakTimes.isEmpty() && durSec < 60.0 && torsoYawTravelDeg < 720.0`, where `torsoYawTravelDeg = sum(|w_y| * dt) * RAD_TO_DEG` (`dt in (0, 0.15] s`, priority `CHEST -> HIP -> WAIST -> HMD`, `UnifiedCalibrationRolesAndCoresets.kt:2557-2585`). Calm `< 60 s` arm-waving captures stay `<= 602.7 deg` (locked at `0.000 deg`); multi-turn spins (`849..1,268 deg`) unlock cleanly (`>= 117 deg` separation margin).

### 3.5 Stage 4 & Post: Laplace Covariance, `epScale` Split, Floor Tie-In & `3.5-sigma` Rao-Score Handoff

1. **Decoupled Body/Arm Sandwich Covariance & `R2` `epScale` Split (`UnifiedCalibrationMapPost.kt:193-216, 874-945, 1257, 1347`):**
   - Computes central-difference Jacobian and Huber-White block-clustered sandwich covariance.
   - Stance-episode effective DoF scale:
     ```text
     g_eff   = (sum_e w_e)^2 / sum_e (w_e^2),   df_eff = max(1, g_eff - 1)
     epScale = clamp( (g_eff / df_eff) * (1 + 1.5 / df_eff + 0.87 / df_eff^2), 1.0, 8.0 )
     ```
   - `hDataDispBB` retains `epScale` (capped `inflate <= 12.0`) to produce honest `yFloorRawSigmaM` and `zFloorRaw` (preventing false sus-floor alerts on `user1`).
   - `hDataDispLlBB` (`L907-945`) subtracts `deltaInf = blockInflate - blockInflateLl` on `BIT_R236` columns strictly for `evalLaplacePostVarCondUpper` (`L1257`) inside `computeLowerLegObsFromLaplace` (`L1347-1417`), restoring single-block squat `llGamma = 0.43..0.57` instead of collapsing to `0.00`.
2. **Continuous Floor Tie-In (`FloorTieInState.alphaFl`) & Sus-Floor ROC (`UnifiedCalibrationMapPost.kt:2547-2587`, `UnifiedCalibrationSolver.kt:968-969`):**
   - Replaces older `v1` `standingFloorAlpha` with an exogenous 1-step Kalman update gated by a **Tukey Biweight (`z_c = 2.5`)**:
     ```text
     z_floor_raw = |rawFloorOffsetM| / max(yFloorRawSigmaM, 1e-4)
     alpha_fl    = (1 - (z_floor_raw / 2.5)^2)^2    if !fixedBoneLengths && hStand in [0.80, 2.30] && z_floor_raw < 2.5
                   0                                otherwise
     x_post[j]   = clamp(x_opt[j] - (alpha_fl * r_fl / v_disp) * u_disp[j])
     floorMismatchDetected = (|rawFloorOffsetM| >= 0.05) && (z_floor_raw >= 2.5)
     ```
   - **Real-signal proof (`user2_001549`):** Standing HMD sits at `1.651 m` while solved eye height is `1.496 m` (`lowerLeg = 40.71 cm`, within `0.07 cm` of manual tape) and planted ankles sit at `p15 = +0.147 m` (`+15.5 cm` real Steam Frame floor error). `alpha_fl -> 0` prevents stretching shins `+15 cm` underground while flagging `floorMismatchDetected = true` (`AUC = 1.0000` at `>= 5 cm`).
3. **Endpoint `mountConfident` & Dispersion-Calibrated `3.5-sigma` Rao-Score Strap Verification (`UnifiedCalibrationSolver.kt:953-960`, `UnifiedCalibrationMapPost.kt:2171-2542`):**
   - `mountConfident[k] = connected[k] && gamma_k >= 0.35 && sigmaDeg_k in [0.0, 20.0]` (after `applySubtreeZ2AmbiguityCheck`, `L1469`, `refMountRad = 35 deg`).
   - Prior strap transport across `dM_k = R_right_new^T * R_right_old` uses full FP64 `R_right = mountingOrientation * attachmentFix * mountRotFix * tposeDownFix` (`TrackerResetsHandler.kt:442`), holding **`dM_k = I`** on unconfident or cold-boot unmounted slots (`L2459-2460`, cutting Day-2 next-day strap wipes from `62.5-87.5%` to **`0/160`**) and invalidating above `MOUNT_ROT_INVALIDATE_DEG = 75.0 deg`.
   - Dispersion-calibrated Rao test with `H_eff = G / inflRao` and diagonal prior precision `Lambda = diag(1/0.07^2, 1/0.20^2, 1/0.09^2, 1/0.07^2, 1/0.20^2, 1/0.09^2)`:
     ```text
     d_eff   = tr( (H_eff + Lambda)^-1 * H_eff )
     t2_crit = d_eff + 3.5 * sqrt(2.0 * max(d_eff, 1e-6))
     statFail = (t2_score > t2_crit)
     physFail = (duMax > 0.055 m) || (relRmsPrior > max(0.65, relRmsMap + 0.12))
     fitOk    = !(statFail && physFail)
     ```
   - **5-Way `StrapFitCode` (`UnifiedCalibrationSolver.kt:14-20`, `ContinuousMountingCalibrator.kt:308-356`):**
     1. `CONVERGED_SOLVE (3)`: `mountOk && strapGamma >= 0.65 && minCompGamma >= 0.35 && y2 >= 3.0` -> updates OTPE, latches `autocalVerifiedMask`.
     2. `VERIFIED_PRIOR (2)`: `mountOk && hasPrior && minCompGamma >= 0.50 && d_eff >= 3.0 && y2 >= 3.0 && fitOk` -> preserves `uPrior`, latches `autocalVerifiedMask`.
     3. `PRIOR_MISMATCH_SHIFTED (4)`: `mountOk && hasPrior && d_eff >= 1.5 && y2 >= 3.0 && !fitOk` -> sets `shiftedMask`, cold-resets edge in OTPE.
     4. `REUSED_UNVERIFIED (1)`: `hasPrior && (!mountOk || (!allAxesVerified && (!partialAxesTestable || fitOk)))` -> zeroes `gamma[e]` so `mergeWarmStartPerEdgeGuarded` (`STRAP_GAMMA_OVERWRITE_THRESH = 0.65`) keeps `uPrior` transported by `R_right` without overwriting or falsely promoting to GREEN.
     5. `COLD_UNOBSERVED (0)`: else -> zeroes `gamma[e]` unless `preserveColdWarmStart == true` (Proportions / First-Time Setup) and edge is not yet trusted.
   - **Zero-second post-Auto-Mount `BgRef` lockout (`OnlineTrackerPositionEstimator.kt:308, 631, 1367-1368`):** `autocalVerifiedMask` is consumed once on `onMountingReset()`, clearing stale `WKB_SEG_SLIP` and seeding `BgRef`'s current-epoch anchor (`pend_me = max(me, 12.0) < 16.0` for zero circular feedback), dropping `134932` R3 `BgRef` lockout from `60 s -> 0 s` while preserving `001619` pre-mount spun-thigh isolation (`0.000000e+00`).

### 3.6 Calibrator Entrypoints, Two-Evidence `StandLock`, `YZX` Gimbal Fix & Fix A `armUpY`

1. **Two-Evidence `StandLock` Anchor & `6T` Circular Unwrap (`ik/StandLock.kt:14-107`, `ik/UnifiedCalibrationInit.kt:784-1115`):**
   - `StandLock` locks on `>= 1.0 s` quiet upright body (`body < 3.5 deg/s`, `head < 6.0 deg/s`, `vertical < 0.12 m/s`, `|dy| < 0.06 m`, excluding arms `7..8` whenever core body IMUs exist) or falls back at `6.0 s` to the quietest upright second (`< 12.0 deg/s`, `meanY >= high - 0.15 * expectedHeight`), emitting `StandAnchorInput(hasExplicitStandWindow = false, ...)`.
   - `estimateRobustPsiBody0` unwraps connected torso IMUs bidirectionally from `stand.i0` (where `R_raw * r0^T == I`), combining `6T` pairs via `a + 0.5 * wrapRad(b - a)` (preventing `+-PI` branch splits). It preserves `stand.psiHmd0` against post-squat UI/mirror glances unless overridden by two-evidence proof:
     - **Evidence A (`L1039-1054`):** Pre-squat (`>= 1.5 s`, `>= 5` frames) and post-squat (`>= 2.0 s`, `>= 5` frames) upright plateaus (`>= 65%` inliers within `5.0 deg`) agree within `<= 4.0 deg` AND both disagree `> 3.5 deg` with `stand.psiHmd0`.
     - **Evidence B (`L1055-1065`):** Sustained post-squat walking (`v_xz > 0.18 m/s`, `>= 3.0 s`, `>= 65%` inliers within `6.0 deg`) disagrees `> 4.0 deg` with `stand.psiHmd0`.
2. **`8T` Physical Foot Alignment (`ik/ContinuousMountingCalibrator.kt:140-168`):** Resolves `footRef = shinOrHeadYawRef(shin, headNowRef)` (using calibrated shin pure yaw when `qShin.sandwich(POS_Y).y > 0.70f`, else `headNowRef`); runs `resetFull(footRef)` if `foot.needReset || !hasResetApplied` (clearing the stock `60 deg` `TWIST_SWING` clamp), else `resetYaw(footRef)`. Paired with per-slot `StayAligned` ownership (`IkHeadingManager.isTrackerControlledByShark`, `L595-625`) and shin-to-foot downstream yaw forwarding (`StayAligned`), this closes `user2`'s 3-layer physical foot bug.
3. **Sideways `EulerOrder.YZX` Gimbal-Lock Fix (`trackers/TrackerResetsHandler.kt:23-24, 760-787, 1112-1137`):**
   - For sideways-mounted trackers (`~90 deg` roll, local `+X` near vertical), `|sin(z)| = |2 * (q.x * q.y + q.w * q.z) / lenSq| -> 1` hits `EulerOrder.YZX` gimbal lock, flipping `resetFull()` `134-180 deg` across a `1 deg` lean.
   - When `|yzxSinZ(rot)| > 0.95f` (`YZX_GIMBAL_FALLBACK_SIN_Z`), `getYawQuaternion()` switches to nonsingular left-Y-equivariant `YXZ` yaw:
     ```text
     yaw = atan2( 2 * (q.x * q.z + q.w * q.y), q.w^2 - q.x^2 - q.y^2 + q.z^2 )
     ```
   - In `resetFull()`, when `|yzxSinZ(mountingAdjustedRotation)| > 0.85f` (`YZX_GIMBAL_PRESERVE_SIN_Z`) or `lastGyroFixUsedFallback` (with `hasValidRightMount && boneUpY > 0.7f` and no `TPOSE_DOWN`), `preservedBoneYaw = getYawQuaternion(qBoneBefore)` preserves calibrated bone yaw into `mountRotFix = (gyroFix * preservedBoneYaw).unit()`, cutting `90.0 deg` bend error to `< 0.05 deg` with `0.000000 deg` diff for ordinary mounts (`|sin(z)| <= 0.85`).
4. **Fix A Signed `armUpY` Supine / UI-Reach `resetYaw()` Guard (`trackers/TrackerResetsHandler.kt:874-903`):**
   - Calibrated upper arms store clamped resting humeral yaw `yawResetOffsetRad in [-45, +45] deg` (`ContinuousMountingCalibrator.kt:236-242`). Applying it unattenuated around world `+Y` while lying supine (`armUpY = +0.12..+0.21`) or reaching toward a UI swings elbows `23-29 deg` into the ribcage.
   - `resetYaw()` computes signed `armUpY = 1 - 2 * (prx^2 + prz^2) / lenSq` from `preYawRot`, weights `yawResetOffsetRad` by `C^1` `smoothstep(0.50, 0.85, armUpY)` (keeping overhead `armUpY < 0` at `0.0`, without mutating stored `yawResetOffsetRad` or attenuating `extraYawOffsetRad`):
     ```text
     u          = clamp((armUpY - 0.50) / 0.35, 0.0, 1.0)
     w_up       = u^2 * (3.0 - 2.0 * u)
     yrOff      = yawResetOffsetRad * w_up + extraYawOffsetRad
     ```
   - **Real-signal proof (`100657`, `[20.0, 34.0] s`, reset at `26.103 s`):** Supine `armUpY = 0.1215` (L) / `0.2144` (R) gives `w_up = 0.0`, fixing `L_UA` from `-23.74 deg -> +5.01 deg` at `0.000000 deg` standing parity.

### 3.7 Session Integrity (`LiveSwapMonitor` & `SessionShiftDetector`) and Support Telemetry

1. **`LiveSwapMonitor` (`ik/LiveSwapMonitor.kt:51-233`, `ik/SharedRawPoseRing.kt:16-34`):**
   - Runs off the pose thread every `>= 5.0 s` once `SharedRawPoseRing` (`CAP = 2048` @ `50 Hz`) holds `>= 500` motion frames (`~10 s`), cooperatively paced at `0.40 ms` slice / `6.0 ms` park (`CooperativePacer(400_000L, 6_000_000L, 1)`).
   - Requires core 6-slot mask `0x7d` (`HIP, CHEST, L_TH, R_TH, L_SH, R_SH`) connected+fresh at latest frame. Allows at most **1** polarity-quarantined or accel-missing slot (`quarantine[k] = true`; orientation remains usable for DFS); **bails out (`return null`)** if `Integer.bitCount(quarantinedSlotMask) > 1` or `quarantine.count { it } > 1`.
   - Calls `UnifiedCalibrationSolver.verifyAndReassignRoles(..., liveWarning = true)` emitting complete disjoint DFS permutation cycles (undoing unsupported 2-arm cycles without `armTurn`), then enforces three live false-positive guards (`L122-129`):
     - Leg L/R mirrors (`3<->4`, `5<->6`) or any `> 2`-slot cycle touching legs require turning SNR `snrLr >= 15.0` (`kneeCrossAmbig` guard).
     - Any `> 2`-slot cycle touching arms (`7..8`) requires `armKnown == true`.
     - Every moved slot must be connected+fresh at `n - 1` and pass `supportedMove` (`rmsA >= 0.20 m/s^2`; any proposed torso slot `0..2` must co-excite with another torso slot or `neckRms >= 0.20 m/s^2` within `[0.40, 2.50] * rms`).
   - Measured result: **`0`** natural corpus false positives per mode (down from `33` in `v1`).
2. **`SessionShiftDetector` (`ik/SessionShiftDetector.kt:14-1072`):**
   - `HmdWalkState` smooths HMD XYZ (`EMA_TAU_S = 0.15 s`), computes horizontal velocity over `VH_LAG = 8` (`~0.16 s`), and guards zenith HMD pitch (`hypot(hfx, hfz) < 0.25` -> `-R[:,1]` if `-R[5] > 0` else `+R[:,1]`).
   - Latches locomotion onset (`tLocoS`) once `>= floor(0.60 * kW)` frames in `0.40 s` satisfy `isWf` (`spd >= 0.38 m/s`, `dot(v_hat, hmd_fwd) > 0.85`, `|wy_hmd| < 15 deg/s`) or `isBend` (`yStand - py >= 0.20 m`, `|wy_hmd| < 25 deg/s`).
   - **Phase 1 (one-shot at `tLocoS + 20.0 s`, threshold `16.0 deg`):** Evaluates max across 4 cues: `tor_walk` (torso forward vs walk velocity, `cnt >= 38`), `inter_tor` (pairwise torso forward agreement), `loc_hinge` (yaw-drift-invariant local `w_loc = R_adj^T * w_world` 2D `(x, z)` scatter axial angle `0.5 * atan2(2*c*d, d^2 - c^2)` vs local X hinge, `ratio >= 3.5`), and `yr_hinge` (world `w` projected into walk/HMD frame + `0.85`-scaled bilateral shin check). `0/9` clean walk FPR.
   - **Phase 2 (sliding every `5.0 s` over trailing `20.0 s`):** Arms automatically after a clean Phase 1 and monitors **strictly yaw-drift-invariant Cue 3 `loc_hinge` on legs (`L_TH..R_SH`) during upright straight forward walking** (`isWf`, `yStand - py < 0.15 m`, `wm >= 0.80 rad/s`):
     - *Gross spin:* `cnt >= 12`, eig ratio `>= 10.0`, axial angle `>= max(midThresh, 45.0 deg)` -> immediate alert.
     - *Moderate shift:* `cnt >= 25`, eig ratio `>= 5.0`, axial angle `>= max(thresh, 30.0 deg)` on the **same leg slot** across two disjoint windows separated by `[20.0, 120.0] s` -> alert.
   - Measured result: catches `001619`'s mid-session `103.5 deg` thigh spin in **`8.76 / 9.88 s @ 72.62 deg`** with **`0/28` Phase-2 FPR** across `5,992,214` frames.
3. **`HighRateRecorder` (`skeleton/HighRateRecorder.kt:126-260, 450-745`) & `IkStatusSnapshotBuilder` (`ik/IkStatusSnapshotBuilder.kt:15-630`):**
   - `SHARK-HRR-v1` / `SLIMEHR1` (`32 B` header + `776 B/frame`, `512`-frame zero-GC pool, `5 ms` / `200 Hz` cap, `40 ms` / `25 Hz` idle heartbeat). Dual-sink `Route(manual, calibration)` records `autocalib_<proportions|mounting|setup>_*.slimebin` independently of manual `[200Hz]` captures and completes a `CompletableFuture<CalibRecordingInfo?>` for the UI save banner.
   - Strict zero-PII allowlists strip MACs, IPs, OpenVR serials, HID IDs, hostnames, usernames, file paths, custom board names, firmware hashes, and arbitrary reset sources (`classifyOsFamily`, `classifyDeviceModel`, `classifyBoardClass`, `classifyConnectionClass`, semver `sanitizeFirmwareVersion`, `RESET_SOURCE_ALLOWLIST`, `RESET_TYPE_ALLOWLIST`), replacing hardware IDs with local 128-bit random-salted SHA-256 pseudonyms `T1..Tn` (`IkHeadingConfigManager.resolveOrAssignTrackerId`, `ik/IkHeadingConfigManager.kt:120-139`).
   - `IkStatusSnapshotBuilder.makeVisual()` (`L537-630`) keeps axial `y = -u_c.y` and projects horizontal `(x, z)` onto `pcbLocalRot`'s outward `+Z` normal `n_xz`, flipping inward-`-Z` DIY PCBs when `learned && !isShinTibialBow && horizR > 0.012 && dot < -0.15 * horizR`.
   - **Master SHARK ON/OFF bypass (`ik/IkHeadingConfigManager.kt:40`, `ik/IkHeadingManager.kt:536-581, 1320-1410`):** Setting `sharkEnabled = false` invalidates active calibrations, disables every SHARK module, resets `frontEndBus`/`postureState`/`analyticalSpine`/`hmdRecenterGuard`/`trackerAccelPolarityMonitor`, restores stock `StayAligned` and resets tracker polarity flags while preserving saved offsets in `ik_heading_config.yml`. `resetAllLearnedState()` clears learned straps, mounting offsets, and runtime estimators while keeping toggles and `T1..Tn` pseudonym maps intact. `buildSupportSummary()` emits a pure-ASCII zero-PII diagnostic snapshot.

---

## 4. Constants & Equations Table

| Symbol / Constant | Value | Code (`file:line @ ebd6b198b`) | Physical Reason / Bug Prevented | Provenance Report |
|---|---|---|---|---|
| `MAX_CALIB_DURATION_NS` | `300 s` (`300_000_000_000L`) | `ik/IkHeadingManager.kt:152`, `ik/CalibLifecycle.kt:136` | Hard `5:00` auto-stop (even during `pauseTracking`) capping capture duration and heap growth. | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| `DEFAULT_MAX_FRAMES` / page size | `24,000` / `65,536` floats (`256 KiB`) | `ik/IkCaptureBuffer.kt:15-54, 159-167` | Stays `< 512 KiB` G1GC humongous cliff under `-Xmx128M` (`200 -> 100 -> 50 Hz` in-place compaction). | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| `CAPTURE_AGE_NS` | `100 ms` (`100_000_000L`) | `ik/IkCaptureBuffer.kt:54, 170-232` | `C4` HMD staleness parity; per-slot IMU limit uses `max(100 ms, hardPacketAgeMs)` for `50 Hz` IMUs. | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| `runFreeze == 3` / `padSamples` | `dp < 1e-7 m` (`3` frames) / `+-5` (`0.125 s` @ `40 Hz`) | `ik/UnifiedCalibrationPreprocess.kt:434-441, 507-516` | `C3` retroactive `G1`/`G2` freeze onset clear and `> 0.15 s` optical dropout zero-phase edge padding. | [LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md](../../results/research/LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md) |
| Stage 0B proper / WP1 identity | `ratio < 0.55`, `r2B > 0.25`, `maxR2 >= 0.42`; `affId >= 2`, `r2IBoth > 0.65`, `eI < 0.55 * ePrior` | `ik/UnifiedCalibrationPreprocess.kt:2214-2245, 2274-2326` | Auto-unflips proper `O_24` faults (`user1 134508`), quarantines `-O_24` reflections, preserves prior ops on inconclusive repeat cals. | [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](../../results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md), [ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](../../results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md) |
| FPS `h` / `maxBalls` & Voronoi `1.5` | Head `0.14/180`, Low `0.055/220`, Arm `0.14/160`, SVF `0.22/180` | `ik/UnifiedCalibrationRolesAndCoresets.kt:1432-1527, 1868-2645` | Uniform pose-cloud coverage ("white balls on water") cuts idle-stand dominance `81.0% -> 21.7%`. | [PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md](../../results/research/PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md) |
| Fix B arm stratification & `reqBent` | `aIdx >= 160 && bent < 32`, `dRel < 0.38`, `40` bent; `reqBent <= 12` (2-arm) | `ik/UnifiedCalibrationRolesAndCoresets.kt:2489-2555`, `ik/UnifiedCalibrationInit.kt:1733`, `ik/UnifiedCalibrationMapPost.kt:168` | Prevents straight-arm spins (`073346`) from starving bent balls without duplicating unsaturated captures (`001316`). | [ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](../../results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md) |
| Fix C short-capture arm-drift gate | `dur < 60.0 s && torsoYawTravel < 720.0 deg`; `Pseudo-Huber d = 3.0` | `ik/UnifiedCalibrationSolver.kt:111-126`, `ik/UnifiedCalibrationMap.kt:625-635`, `ik/ContinuousMountingCalibrator.kt:186-204` | Blocks calm `< 60 s` scapula drift blowup (`<= 602.7 deg`) while unlocking multi-turn spins (`849..1,268 deg`). | [ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](../../results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md), [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| `D2a` squat `w_sq` & `k_sta` split | `w_sq: 1.0 -> 0.20` (`chTilt 30..60 deg`); Auto-Mount `k_sta = 1.0`, Prop `[0.91, 1.04]` | `ik/UnifiedCalibrationSolver.kt:129-132`, `ik/UnifiedCalibrationMap.kt:427-436, 637, 2291` | Aligns Auto-Mount with live `1.0` rendering and de-weights deep-squat protraction (`upper_arm_cv -49.1%` to `1.063%`). | [ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](../../results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md) |
| `FloorTieInState.alphaFl` & sus-floor | Tukey `z_c = 2.5`, `|rawFloorOff| >= 0.05 m && z >= 2.5` | `ik/UnifiedCalibrationMapPost.kt:2547-2587`, `ik/UnifiedCalibrationSolver.kt:968-969` | Continuous 1-step Kalman floor closure + `AUC = 1.0000` sus-floor detection (`user2` `+15.5 cm` floor immune). | [PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md](../../results/research/PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md) |
| `epScale` split (`hDataDispBB` vs `LlBB`) | `epScale in [1.0, 8.0]`, `inflate <= 12.0` | `ik/UnifiedCalibrationMapPost.kt:193-216, 888-945, 1257` | Preserves honest `yFloorRawSigmaM` (`user1` `0` false floor flags) while restoring single-block squat `llGamma = 0.43..0.57`. | [DEC6_7_LIVE_FORENSICS_AND_OPEN_ISSUES_20261207.md](../../results/research/DEC6_7_LIVE_FORENSICS_AND_OPEN_ISSUES_20261207.md) |
| `isCustomCalibratedShouldersWidth` | `|w - 0.35| > 2 mm && |w - 0.36| > 2 mm` | `ik/UnifiedCalibrationSolver.kt:133-135, 154-163` | Unlocks untouched stock `0.35 m` `CALIBRATED` defaults while preserving genuinely custom widths (`0.41 m`). | [DEC6_7_LIVE_FORENSICS_AND_OPEN_ISSUES_20261207.md](../../results/research/DEC6_7_LIVE_FORENSICS_AND_OPEN_ISSUES_20261207.md) |
| Ergonomic `c_hat` grip pitch | `ang in [5, 40] deg`, `cz < -0.35`, `rms < win - 1e-4` | `ik/UnifiedCalibrationInit.kt:1812-1940` | Removes Quest Pro `+8..9 cm` T-pose wrist pitch bias without touching Vive wands or optical wrist trackers. | [DEC6_7_LIVE_FORENSICS_AND_OPEN_ISSUES_20261207.md](../../results/research/DEC6_7_LIVE_FORENSICS_AND_OPEN_ISSUES_20261207.md) |
| Two-evidence `StandLock` guard | Ev A: pre/post `<= 4.0`, `> 3.5 deg`; Ev B: `>= 3.0 s` walk `> 0.18 m/s`, `>= 65%`, `> 4.0 deg` | `ik/StandLock.kt:45-74`, `ik/UnifiedCalibrationInit.kt:1039-1065` | Blocks post-squat UI/mirror glance corruption (`001619 +0.0000 deg`, `120851 0.110 deg`). | [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](../../results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md) |
| `3.5-sigma` Rao-score & OTPE reuse | `t2_crit = dEff + 3.5*sqrt(2*dEff)`, `du > 5.5 cm`, `strapGamma >= 0.65`, `mountConfident (gamma >= 0.35, sig <= 20 deg)` | `ik/UnifiedCalibrationMapPost.kt:2171-2404`, `ik/ContinuousMountingCalibrator.kt:308-356`, `ik/OnlineTrackerPositionEstimator.kt:111-112, 1367` | Stops ski-pose strap collapse and Day-2 cold-boot wipes (`0/160`), enables `0 s` post-Auto-Mount `BgRef` lockout. | [AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md](../../results/research/AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md), [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| `YZX` gimbal fallback / preserve | `|yzxSinZ| > 0.95f` (`YXZ`), `> 0.85f` (`boneUpY > 0.7f`) | `trackers/TrackerResetsHandler.kt:23-24, 767-774, 1125-1135` | Eliminates `134-180 deg` sideways `resetFull()` flips (`90.0 -> < 0.05 deg`, `0.000000 deg` diff for `|sin(z)| <= 0.85`). | [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](../../results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md) |
| Fix A `armUpY` `resetYaw()` weight | `smoothstep(0.50, 0.85, armUpY)` (signed) | `trackers/TrackerResetsHandler.kt:878-899` | Stops supine/UI-reach world-Y arm swing into ribcage (`100657 L_UA -23.74 -> +5.01 deg`, `0.0000 deg` standing parity). | [ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](../../results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md) |
| `LiveSwapMonitor` live gates | `minMotion = 500`, `interval = 5.0 s`, `snrLr >= 15.0`, `rmsA >= 0.20`, `qMask bitCount <= 1`, `0.4 / 6.0 ms` pacer | `ik/LiveSwapMonitor.kt:48, 74-141, 190-223` | `0` natural corpus FPs/mode (vs `33` in `v1`), `68.5 -> 0.164 ms` stall cut, `-99.9%` allocs. | [SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](../../results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md), [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| `SessionShiftDetector` Phase 1 & 2 | P1: `20 s`, `16.0 deg`; P2: `5 s` stride, `loc_hinge` `>= 45 deg` (`cnt>=12, r>=10`) or 2-win `>= 30 deg` (`[20, 120] s`) | `ik/SessionShiftDetector.kt:165-215, 574-925` | Catches `001619` `103.5 deg` thigh spin in `8.76 / 9.88 s @ 72.62 deg` with `0/28` FPR across `5.99M` frames. | [TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md](../../results/research/TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md) |
| `HighRateRecorder` `SHARK-HRR-v1` | `32 B` hdr, `776 B`/frame, `512` pool, `5 ms` min / `40 ms` idle, `2 s` shutdown join | `skeleton/HighRateRecorder.kt:127-148, 501-509, 690-721` | Zero-GC dual-sink recording, zero-PII allowlists + salted SHA-256 `T1..Tn`, bounded non-wedging shutdown. | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |

---

## 5. Edge Cases, Failure Modes & Verified Invariants

### 5.1 Critical Edge Cases Handled

- **Short inconclusive repeat calibrations (`134508` `35 s` / `48 s`):** WP1 sets `evaluated[k] = false` when `!decidedIdentity[k]`, preserving confirmed live `HIP Rz180` across `6/6` `{Auto-Mount, Proportions, FTS} x {35 s, 48 s}` without double-applying the op in batch or wiping live polarity state.
- **Compensated polarity vs strap export (`134508`):** Strap export gates on `quarantinedForSolver` rather than `faultDetectedMask`, preserving `E8/E2/E3` straps on auto-unflipped `HIP = Rz180` while strictly excluding uncompensated/reflection slots.
- **Role swaps & declined swaps (`FirstTimeSetupCalibrator`, `ContinuousMountingCalibrator`):** Moved or originally unassigned trackers (`blind` `original[i] < 0`) never inherit pre-swap `OTPE` straps (`buildAllowKeepMask` requires `raw[k] == k && !quarantined`); applying a swap with `applyMounting = false` still resets moved `OTPE` edges + `onMountingReset`; declining swaps clears pending candidates for idempotency.
- **Blind topology rejection (`FirstTimeSetupCalibrator.kt:104-123`):** Blind mode accepts `k in {6, 7, 9}` only; `k == 8 || k > 9` prompts the user to assign foot/extra trackers first so feet are never confused with body slots.
- **Day-2 cold-boot random VQF yaw (`OnlineTrackerPositionEstimator` + `UnifiedCalibrationMapPost`):** Unmounted cold-boot slots hold `dM = I` until the session's first reset (`0/160` next-day strap wipes, `0.000000 cm` corruption), while same-day room turns (`+65/+80/+125 deg`) transport `8/8` GREEN edges to `< 1e-11 m` via full FP64 `R_right`.
- **Deep flat-bend leg inflation (`user1`) vs real `-15 cm` playspace floor (`user2`):** Separated cleanly by sign of `rawFloorOffsetM` and `epScale`-protected `yFloorRawSigmaM`; `user1` stays `8/8 floorMismatch = false` while `user2` solves `lowerLeg = 40.71 cm` (manual `40.78 cm`) and accurately warns on `+15.5 cm` Steam Frame floor offset.
- **Consecutive calibrations, `pauseTracking` & HMD outages:** `CalibLifecycle.start()` invalidates stale jobs/recordings/buffers; `ContinuousMountingCalibrator.onTrackingPausedOrHmdOutage()` discards pre-outage `STANDING` frames and resets `StandLock`; unconfident slots fall back to `resetFull(headNowRef)` (current HMD yaw, never stale `refStand`).
- **Master SHARK ON/OFF bypass & `TIMED_OUT`/foot trackers (`IkHeadingManager.kt:567-575`):** Turning `sharkEnabled = false` clears polarity across skeleton + `allTrackers` + `fallbackTrackersOverride` (including `TIMED_OUT` and foot trackers) and restores stock `StayAligned` cleanly.

### 5.2 Verified Release Invariants (`alpha/v2 @ db4a69d1a`, `v21.1.3-shark-alpha-v2`)

- **Phase 2A/2B Chaos & All-Flip Suite (`UnifiedCalibrationChaosAndAllFlipTest`, permanent in `:server:core`):**
  - **`76/76` PASS (`100%`):** `8/8` synthetic CI invariance (`CI_01 = 0.0001 deg`, `gimbalErr = 0.0000 deg`) + `68/68` real multi-fault captures (`A1_08 = 0.0509 deg`, `A3 17/17` `O_24`/`-O_24`, `A4 8/8` cycles, `A5 6/6` 1-arm, `B2 5/5` flicker/dropout, `C 10/10` compound chaos).
- **`--calib-eval --heap-ballast-check` (`etalon/baseline_shark_v2_calib.json`, SHA-256 `9f8d4168...4105`, `64.31 s` [`-16.9%` vs `77.36 s`]):**
  - **`21/21` real captures PASS** (`0` FA/FR, `cv_prop_mean = 3.681%`, `upper_arm_cv = 1.101%`, `eye_height_cv = 0.855%`, `lower_leg_cv = 1.128%`, `cv_prop_max = 11.197%`, `120851_mount = 1.243 deg`, `044516` `SOLVED`, `9/9`, `8/8`, `post_est_n_green = 8`).
  - **`15/15` synthetic statures PASS** (`1.50..2.00 m` across `{-0.15, 0.0, +0.15} m` floor shifts, `max_foot_closure = 0.583 < 0.651 cm`).
  - **`5/5` `continuous_mount_arms` PASS** + Direct Set B (`051622`/`073346`/`091304` all `armsSolved = true`, `k_sta = 1.0`).
  - **`-Xmx128M` + `45 MB` live-server ballast PASS:** `1.07 < 6.0 MB` (`BatchHeapLimit128MTest` `0.00 MB` retained delta across `9` child-JVM stages up to `300 s`, `~11-15 MiB` lower peak heap, `0` arrays `>= 512 KiB`).
- **Anti-flip, lying & WP1 suites:** `CalibrationAndMountingAntiFlipTest` (`11/11`), `ElbowMountAndLyingResetTest` (`9/9`), `MountingGimbalLockFixTest` (`5/5`), `100657` supine `L_UA -23.74 -> +5.01 deg`, `134508` `6/6` repeat-cal `Rz180` survival.
- **Session integrity:** `LiveSwapMonitor` `0` natural corpus FPs/mode (vs `33` in `v1`), `68.5 -> 0.164 ms` stall, `-99.9%` allocs, `@Volatile releaseGen` race guard; `SessionShiftDetector` `0/9` Phase-1 walk FPR, `0/28` Phase-2 FPR across `5.99M` frames, `001619` thigh spin caught in `8.76 / 9.88 s`.
- **Canonical proportions, online parity & architecture hygiene:** `check_user_proportions.py --verify` **`12/12` PASS** (`etalon/user_proportions.json` SHA-256 `F811ACB5...1960` untouched); **`984/984` clean Tier 3 JUnit PASS** (`72` suites); Tier 2 soak **`12.483 / 13.830 us/tick`** (`0.000000 mm` stretch); **`42/42` Spark Normal + `Eq0` `0.000000` bit-exact** (`0/12,125` and `0/12,364` cells changed); `check_architecture.py` PASS (`254/254` classes, max `2,869 B` all `ik` / `2,383 B` Phase 2B `<init>` / `2,226 B` exec, `Ref$ = 0`, `API 26 = 0`); sharded `Model: "pro"` PR review + 2 hunk re-reviews **`APPROVE (0 P0 / 0 P1 / 0 P2)`**.

---

## 6. Key Discarded `NO-GO` Alternatives & Physical Walls

| Discarded Alternative | Measured Failure / Physical Cause | Provenance Report |
|---|---|---|
| **Permanent cross-day multi-knot `0..100%` humeral STA LUT** | `Hoglund et al. (2021)` measured `2.5-2.7x` slope shift between proximal and distal upper-arm strap placement; a `3-4 cm` Day-2 placement shift overshoots `+10..+17 deg`, and `90 deg` T-pose is `100%` collinear with vertical clavicle rise. | [HUMERAL_STA_AND_CLAVICLE_RISE_BRIEF_20261213.md](../../results/research/HUMERAL_STA_AND_CLAVICLE_RISE_BRIEF_20261213.md) |
| **Straight-arm T-pose elevation calibration** | Quadratically blind (`O(delta_theta^2)`, `+1.67 cm` at `15 deg`) and sign-ambiguous; a `15 deg` relaxed elbow bend injects `8.3 deg` angle error. | [HUMERAL_STA_AND_CLAVICLE_RISE_BRIEF_20261213.md](../../results/research/HUMERAL_STA_AND_CLAVICLE_RISE_BRIEF_20261213.md) |
| **Unconditional two-pool `ArmCoreset` stratification (`d_rel = 0.38`)** | Boundary duplication on unsaturated captures broke `001316_mount` (`5/5 -> 4/5`, `-8.96..-9.90 deg`); Fix B gates strictly on saturation (`aIdx >= 160 && bent < 32`). | [ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](../../results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md) |
| **Per-arm `< 60 s` `360 / 540 deg` arm-drift gate** | Calm `< 60 s` arm waving (`043013_mount`) reaches `602.7 deg`; Fix C uses Stage 0 torso yaw travel `>= 720.0 deg`. | [ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](../../results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md) |
| **`D1a/D1b/D2b/D3a/D3b` `R4` & `k_sta` variants** | `D1a/b` kept Auto-Mount `k_sta` mismatched against live `1.0`; `D2b` (`25:1`) over-starved squat-heavy captures; `D3a/b` (`ARM_KSTA_LB = 0.75..0.80`) widened batch-vs-live divergence under `90 deg` clavicle collinearity. | [ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](../../results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md) |
| **Fixed `Morrey & Chao` carrying angle in `R4b_orth` (`C2`)** | Blew up `clean4` `upper_arm_cv` `3.57% -> 5.00%`, re-inflated `upper_arm` on `7/8` real sessions, and worsened L/R `stance_dy` symmetry (`58.71 -> 71.42 deg`). | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| **Using `abs(armUpY)` in Fix A `resetYaw()`** | Applies inverted-sign `-stance_dy` axial twist when resetting with arms raised overhead (`130..180 deg`, `armUpY < 0`); signed `armUpY` holds overhead at `0.0`. | [ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](../../results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md) |
| **Compensating `-O_24` (`det = -1`) reflections or reading `getAcceleration()` in calibrators** | Left-handed reflection breaks right-handed lever-arm kinematics and is non-unique in 2D planar motion; `getAcceleration()` blinds Stage 0B on pre-quarantined/pre-confirmed slots. | [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](../../results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md) |
| **Global replacement of `TrackerResetsHandler` `EulerOrder.YZX`** | Breaks stock SlimeVR upright reset parity; gate `YXZ` fallback strictly at `|sin(z)| > 0.95` and preservation at `|sin(z)| > 0.85`. | [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](../../results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md) |
| **Auto-Mount calling `legTweaks.resetFloorLevel()`** | Collided with slightly tall proportions and regressed `14` real recordings; floor ownership stays on Full Reset and Proportions (`!hasMount`). | [ARM_2CH_WAVE4_AND_REF_MOUNT_20261206.md](../../results/research/ARM_2CH_WAVE4_AND_REF_MOUNT_20261206.md) |
| **Pinning `lowerLeg` to `hmdHeight - torso - thigh` or display-only `FLOOR_OFFSET`** | Guardian floor shifts (`+0.65 m`) directly corrupted `v1` legs; upstream `SkeletonConfigManager.FLOOR_OFFSET` (`0.05f`) has zero active consumers in stock SlimeVR. | [PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md](../../results/research/PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md) |
| **Direct `zpSVF4` bone-length constraints or Conv1D neural proportions** | Slow squats (`034031`) are `~10x` under-excited; fast walks underestimate thighs (`35-39` vs `~41.8 cm`) from soft-tissue compliance; Conv1D (`1.82 cm` MAE) lost `> 2x` to 15-s closed-chain physics (`0.85 cm`). | [PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md](../../results/research/PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md), [WAVE3_VS_AUTOBONE_FLOOR_ROBUSTNESS_20261207.md](../../results/research/WAVE3_VS_AUTOBONE_FLOOR_ROBUSTNESS_20261207.md) |
| **Bare `CalibrationSig28` without `FloorDamper` inside Proportions FK** | Over-curved deep floor-touch frames (`074153` `168.1 cm` / `-9.9 cm` false floor warning; `072652` `192.1 cm`). | [PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md](../../results/research/PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md) |
| **Continuous HMD `dhy` or unconditional post-squat plateau override in Auto-Mount** | Aliased neck glances into mounts (`120851` `+42 deg` post-Stop snap; `001619` `-2.92 deg` UI glance); replaced by torso-IMU `StandLock` + two-evidence protection. | [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](../../results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md) |
| **Hardcoded 5-pair swap filter in `LiveSwapMonitor`** | Turned cross-body swaps (`CHEST <-> L_SH`) into 3-tracker scrambles; replaced by true DFS permutation cycles (`supportedCycles`). | [UX_ONBOARDING_RECOVERABILITY_STUDY.md](../../results/research/UX_ONBOARDING_RECOVERABILITY_STUDY.md), [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| **Pure planar ski squats for strap lock (Physical Wall)** | Sagittal pitch leaves lateral `u_x` in the exact kinematic nullspace (`0/8` straps locked; `18.5 s` multi-axis `R4_Optimal_18s_FullLock` locks `9/9` mounts + `8/8` straps `sg >= 0.91`). | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |

---

## 7. Phase 2B Completed Rebuild & Open Physical Walls

### 7.1 Phase 2B Complete & Shipped (`db4a69d1a`, `v21.1.3-shark-alpha-v2`)

Phase 2B replaced the `6` legacy `UnifiedCalibration*.kt` monoliths (`14,941` LOC, max `4,044 B`, `Map <-> MapPost` bidirectional cycle) with **`10` strictly acyclic clean-room `Calib*.kt` bricks + thin `UnifiedCalibrationSolver.kt` facade** (`11` core files, `15,415` LOC incl. Bug #1-#6 fixes & ktlint wrapping, `0` cycles, `100%` ABI preserved, max Phase 2B bytecode **`2,383 B`** `<init>` / **`2,226 B`** executable, max all `ik/*.class` **`2,869 B`**, `0` `Ref$*` across `254/254` classes). Full report: [PHASE2B_UNIFIED_CALIB_REBUILD_AND_CHAOS_20261213.md](../../results/research/PHASE2B_UNIFIED_CALIB_REBUILD_AND_CHAOS_20261213.md).

| File (`ik/`) | LOC | Functions | Classes / Objects | Acyclic Role & Memory / Chaos Hardening (`db4a69d1a`) |
|---|---:|---:|---:|---|
| `UnifiedCalibrationSolver.kt` | 853 | 19 | 13 | Thin facade & public/internal ABI (`max method 1,380 B`); orchestrates Memory Barriers #1 & #2. |
| `CalibPreprocess.kt` | 1,882 | 35 | 5 | Uniform `40 Hz` resampling, `C1` freshness, `C3` optical freeze/dropout padding, `<= 0.15 s` interior flicker bridging (`bridgeFlickerRuns`), `MAX_PERIOD_SAMPLES = 4096` + `SparseYSteps`. |
| `CalibPairAccelFit.kt` | 1,020 | 19 | 4 | Exact pre-factored `6x6` Cholesky `PairGramCache` (`< 10 KiB`, `5.684e-14` parity) sweeping all `48` `O_24`/`-O_24` ops in `O(1)` + 5-level yaw bisection. |
| `CalibPolarityStage0B.kt` | 551 | 10 | 4 | Stage 0B iterative sparse peeling, `-O_24` reflection quarantine, WP1 affirmative-identity survival, per-pair fallback when `m < 30`. |
| `CalibStandAndRoles.kt` | 1,616 | 37 | 7 | `StandAnchorScratch` (~1.2 MiB) split from scoped `RoleScratch` (~10.1 MiB, **Memory Barrier #1**), batch iterative `>= 3`-cycle contraction, `{HIP, WAIST}` threshold, `lrConfident` handoff (strict `>= 0.40` kept for `LiveSwapMonitor`). |
| `CalibCoresets.kt` | 1,441 | 25 | 6 | `TridiagVarPro`, exact `SO(2)`-equivariant FPS coresets (2D sample mean on rotated horizontal pairs), saturation-gated Fix B `ArmCoreset`, `computeTorsoYawTravelDeg`. |
| `CalibStage1Init.kt` | 1,193 | 26 | 2 | Coarse `S^1` basin init with circular 3-point parabolic sub-grid polish (`refineCircular3Pt`), two-evidence `StandLock` / `6T` circular `estimateRobustPsiBody0`, `FloorDamper` gain. |
| `CalibArmWristInit.kt` | 1,096 | 18 | 2 | `WristGroupGeom`, MAP-consistent `mapRmsCm` + 2-pass `estimateErgonomicGripCand`, `1-arm` `cx = 0.0` + Stage 1D/Stage 3 `shouldersWidth` parity, untethered `refineArmPhiForWrist`. |
| `CalibMapResiduals.kt` | 2,566 | 50 | 7 | Acyclic MAP state/residual layout (`MapSolveContext.<init>` `2,383 B`), `R1..R8`, gauge-invariant `evalPriorResiduals` (no `phi - phiInit` leak), compact `maxStageDim^2 <= 279.07 KiB` buffers. |
| `CalibMapOptimizer.kt` | 1,576 | 37 | 5 | Box-LM (`runBoxLm`), Cauchy IRLS, decoupled sandwich covariance, zero-gradient `+0.16` Laplace diagonal floor (`addPhiLaplacePriorFloor`), single-episode `nEp == 1` R2 clustering & `epScale` split. |
| `CalibMapExport.kt` | 1,621 | 29 | 6 | Strictly one-way post-MAP export (`applySubtreeZ2AmbiguityCheck`, `3.5-sigma` Rao-score strap verification, `applyFloorTieIn`, `assembleMapSolveOutput`). |
| **Total (`11` core files)** | **15,415** | **305** | **61** | **Max `2,383 B` `<init>` / `2,226 B` exec (`<< 8,000 B` C2), `0` cycles, `0` `Ref$*`, `-11..15 MiB` peak, `-16.9%` faster `--calib-eval`** |

- **Verified completion bar (`db4a69d1a`):** `76/76` `UnifiedCalibrationChaosAndAllFlipTest`, `984/984` clean Tier 3 JUnit (`72` suites), `21/21` real / `15/15` synth (`max_foot_closure 0.583 cm`) / `5/5` `mount_arms` / `1.07 < 6.0 MB` `-Xmx128M` ballast (`64.31 s`), `12/12` `check_user_proportions`, `27/27` CMU SIL, `12.483 / 13.830 us/tick` Tier 2 soak (`0.000000 mm` stretch), `42/42` Spark Normal + `Eq0` `0.000000` bit-exact (`0` regressions), and sharded `Model: "pro"` PR review + 2 fresh hunk re-reviews **`APPROVE (0 P0 / 0 P1 / 0 P2)`**.
- **Post-Phase-2B Two-Band Linear `R5` Upgrade (`v21.1.4-shark-alpha-v2`, `9fe70225f`, `2026-12-14`):** Replaced legacy nonlinear `R5` `LP123` (`CalibPreprocess.kt` / `CalibCoresets.kt` / `CalibMapExport.kt`) with matched **Band 1 (`3.5 Hz` linear `zpSVF4`)** for Stage 3 mounting/proportions (original `sigma_R5 = 0.70`, `spineCopl = 0.065` untouched) and **Band 2 (`2x 4.2 Hz` cascaded linear `zpButter2`, `f^-6` after `d2/dt2`)** for frozen-`phi` `6x6` SPD Cholesky strap polish and Rao/Laplace export, plus Stage 0B `O_24` interior `edgePad` re-filtering (`CalibPolarityStage0B.kt`) and role-swap sibling buffer parity (`CalibStandAndRoles.kt`). Verified at `988/988` clean Tier 3 JUnit (`73` suites, `76/76` Chaos `A3_03 = 0.0233 deg`, `4/4` `AutoMountR5LinearFilterTest`), `12.172 / 13.711 us/tick` soak, `42/42` Spark Normal + `Eq0` `0.000000` bit-exact, `21/21` / `15/15` / `5/5` (`weak = 0,0,0`) / `1.00 MB` `-Xmx128M` ballast, max bytecode `2,297 B`, `0` `Ref$*`, and `pro` `APPROVE (0/0/0)`; see [AUTOMOUNT_R5_ZPSVF4_AND_SPINE_COPL_FIX_20261214.md](../../results/research/AUTOMOUNT_R5_ZPSVF4_AND_SPINE_COPL_FIX_20261214.md).

### 7.2 Verified Open Physical Walls & Parked Engineering Items

1. **Hard 3-DOF Torso/Spine Observability Wall (`Seel`/`Laidig`/`Nowka`/`Olsson`/`Lehmann`):** Because `HIP -> WAIST -> CHEST` acts as a 3-DOF ball-and-socket chain with zero instantaneous rotational equality constraints, pure-IMU kinematics cannot separate diagonal upper-body leans from static torso mounting twist, cannot observe yaw during dead-still sitting/standing/lying (`0.02-0.07 m/s^2`), and cannot observe heading during pure vertical-axis turns in place (`w || g`) without an external world anchor (HMD `p_neck`/CoM translation or low-observability `HOLD`). See [KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md](../../results/research/KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md).
2. **Humeral STA + Scapulohumeral Clavicle-Rise `90 deg` Collinearity Wall & Placement Guidance:** Raw straight-arm abduction captures (`051622`/`073346`/`091304`) measure `k_sta = 0.727..0.812` (`~17-24 deg` T-pose droop, `dy = -5.4..-9.1 cm`, below batch `ARM_KSTA_LB = 0.91` and live `1.0`), caused by two stacked layers: scapulohumeral glenohumeral joint center rise (`+3..+7.9 cm`, **Klopcar & Lenarcic 2006/2007**, **Ludewig et al. 2009**, **de Groot & Brand 2001**) plus proximal deltoid skin lag (**Blache et al. 2017**, **Hoglund et al. 2021**), distinct from `20-48%` axial STA (**Cutti et al. 2005/2006**). Straight-arm T-pose is `O(delta_theta^2)` blind and `90 deg` T-pose has an exact vertical clavicle-vs-STA nullspace; only bent-elbow opposing sweeps (`goalpost-up` vs `scarecrow-down`, `+-0.49 cm/deg`) observe net elbow height at first order.
   - **Actionable Phase 2 guidance:** Recommend **lateral distal upper-arm strap placement** first (`0-4 deg` distal-cuff elevation in **Ludewig et al. 2002** / **Hamming et al. 2012** vs `2.5-2.7x` proximal sensitivity in **Hoglund et al. 2021**; **Zabat et al. 2019**, *Med. Biol. Eng. Comput.* 57(11):2449-2460, DOI `10.1007/s11517-019-02033-7`, PMID `31471784`, confirmed multi-posture gain holds strictly under fixed placement). Reject permanent cross-day multi-knot LUTs; any future compensation must keep upstream physics 100% raw and apply strictly downstream pure-`SO(3)` tilt combining a generic `C^1` clavicle-rise prior with a tightly clamped (`<= 8-10 deg`) session-local 1-2 parameter curve re-verified each session. See [HUMERAL_STA_AND_CLAVICLE_RISE_BRIEF_20261213.md](../../results/research/HUMERAL_STA_AND_CLAVICLE_RISE_BRIEF_20261213.md).
3. **Lying Relative-to-Chest Arm Recovery:** Motionless supine chest yaw remains unobservable behind 4 lockout layers (`up_cnt < 25`, `SFLAG_LIE`, `chestCredible = false`, `PAUSED_POSTURE`), while Fix A resolves the world-Y `resetYaw()` ribcage swing. Enabling post-reset chest-relative lying arm recovery (while chest yaw stays held) is parked for Phase 2 and explicitly requires a **body-roll + PCB-normal-vs-gravity bed-contact guard** so bed-pressed arm trackers hold rather than twist. See [ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](../../results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md).
4. **Stock `162 Hz` `LegTweaksBuffer` Foot-Sticking:** Unmasked once deterministic replay `dt` matched live `72-160 Hz` VR (`c99685053`): stock `LegTweaksBuffer` (`FLOOR_DISTANCE_CUTOFF = 0.065f`, `SKATING_VELOCITY_THRESHOLD = 2.4f`, `SKATING_DISTANCE_CUTOFF = 0.50f`) pins slow-stepping or uncalibrated room feet `10-24 cm` (`103616`, `095834`, `060149`, `004611`) and pins backward-sliding harness-treadmill feet up to `49.97 cm` (`20.47 cm` walk p95 vs `0.00 cm` when `Skating Correction = OFF`). Queued for Phase 2.
5. **Allan-SNR Deadbanded 3D PCB Gyro-Bias Learner (Box of Ideas, Parked):** Pooling sequential walking-to-walking `SVF4` anchors in 3D PCB coordinates cuts `5-10 deg/min` cold/`BMI270`/`BNO085` quiet-gap drift by `76-79%` (`7.8 -> 1.6 deg`, propped `R_SH` lying `-69%`), while an Allan-SNR deadband (`SNR > 2.5..4.0`, `~2.2 deg/min` floor) holds warm calibrated `ICM-45686` (`-0.04` gap-to-gap correlation past the Allan bathtub) at `0.00 deg`. Carry-forward rules: per-tracker gating (not global `strapAllGreen`), exact null-hypothesis `P - invPrior * P^2` directional `snrDir` so flat-lying unmeasured axes hold `0.00 deg`, multi-span zero-pull tests on `065729`/`023041`/`072652`, and optional die-temperature feedforward.
6. **Treadmill & Pole-Swing Hardening Hypotheses:** VR-treadmill preset auto-disabling `skatingCorrection`; guarding `LegTweaks` Case C upward `floorLevel` shifts (`+42.95 cm` on `+0.45 m` elevated standing swings) and allowing downward `yStand` recovery during active floor walking; adding `Cauchy-4`, lateral bounds, and high-G gating to pre-lock `uChHat` (`20.74 cm` spin absorption when not yet `8/8 GREEN`); decoupling `SeatedLyingDriftEstimator.inSeatedMode` from high-G `PAUSED_POSTURE`; and rate-normalizing `HmdRecenterGuard` `maxImuRotDeg` across `20-39 ms` hitches. See [TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md](../../results/research/TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md).
7. **Inward-`-Z` Inner-Ankle Tibial-Bow Protocol Limit:** Wire protocol carries no PCB-face bit; an inward-`-Z` inner-ankle DIY PCB is geometrically indistinguishable from an outward-`+Z` outer-ankle PCB under natural tibial bow (`isShinTibialBow` guard in `IkStatusSnapshotBuilder.kt:585-594`). Documented honestly as a protocol limit rather than patched heuristically. See [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](../../results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md).
8. **Honest Remaining `5/5` `> 1 deg` Online Boundaries vs Frozen `v1` (`ebd6b198b`):** Across the `41`-capture (`13.37 hr`) continuous Spark gate where `alpha/v2` improved Normal MAE `8.6006 -> 7.0879 deg` (`73W/5L`) and `Eq0` MAE `2.3534 -> 2.1651 deg` (`6W/5L`), all 5 remaining Normal slots and 5 remaining `Eq0` slots reflect pre-existing safety/observability boundaries (glance-HOLD protection, `0.095` arm block-Schur curvature cliff, and cold-lock strap-eigenvalue floors):

| Mode | Remaining `> 1 deg` Slots vs Frozen `v1` (`ebd6b198b` MAE / Delta vs `v1`) | Dominant Physical Boundary |
|---|---|---|
| **Normal (`5`)** | `232252:L_SH` (`6.616 / +2.258`), `120851:L_UA` (`10.696 / +2.244`), `075537:L_UA` (`12.293 / +1.484`), `232252:R_UA` (`10.567 / +1.299`), `141406_-06:L_SH` (`10.496 / +1.257`) | Glance-HOLD protection, `0.095` arm curvature cliff, cold-lock strap-eigenvalue floors. |
| **`Eq0` (`5`)** | `120851:L_UA` (`10.456 / +2.439`), `230708:R_UA` (`41.479 / +1.133`), `120851:R_SH` (`4.273 / +1.045`), `141406_-04:R_UA` (`2.436 / +1.015`), `020547:L_SH` (`4.128 / +1.011`) | Same Stage-4 safety/observability boundaries (`0` regressions introduced by Wave 2A/2B). |

   See [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) Section 4.3, alongside upcoming multi-user `6T`/`7T`/`BNO085`/`BMI270` friends beta and optional shadow-logged `BMM350` differential seated tests.

---

## 8. Cross-Links

- **Architecture Hub & Physics Guide:**
  - [System Architecture Overview](../README.md)
  - [Human Physics Guide](../HUMAN_PHYSICS_GUIDE.md)
  - [SHARK Code Map](../../CODE_MAP.md)
  - [Prior-Art & Literature Reference Index](../../references/REFERENCES.md)
  - [Engineering Lessons Learned](../../LESSONS_LEARNED.md)
  - [SHARK Development Story](../../DEVELOPMENT_STORY.md)
- **Sibling Design Chapters (`01..05`):**
  - [Chapter 01: Front-End Signal Bus, Hardware Guards & Skeleton Waterfall](01_frontend_and_guards.md)
  - [Chapter 02: Fast Observers, Shared Primitives & Online 3D Strap Estimation (OTPE)](02_fast_observers_and_straps.md)
  - [Chapter 03: Seated/Lying 3D PCB Drift & Coupled Online Mounting (OME)](03_seated_drift_and_online_mounting.md)
  - [Chapter 04: Background Reference Estimator, 2-Channel Arm HMM & Cooperative Pacer](04_background_reference_and_arms.md)
  - [Chapter 05: Heading Actuator, Yaw Gauge, Rigid 3D Cosserat Spine & Lower-Body LegTweaks](05_actuator_spine_and_skeleton_output.md)
