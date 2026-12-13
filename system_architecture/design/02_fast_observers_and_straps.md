# Design Chapter 02: Fast Causal Heading Observers, 3D Strap Learning (`OTPE`), and `YawGaugeLedger`

- **Code Truth Anchor:** `SlimeVR-Server origin/alpha/v2 @ ebd6b198b` (`v21.1.2-shark-alpha-v2`)
- **Base Package:** `server/core/src/main/java/dev/slimevr/tracking/processor/ik/` (plus `server/core/src/main/java/dev/slimevr/tracking/trackers/TrackerResetsHandler.kt`)
- **Primary Source Files:**
  - `Svf4FastObserver.kt` (`773 L`) - Causal `3.0 Hz` SVF4 + `[0.25, 0.90] Hz` CoM fast body-heading observer
  - `BodyHeading.kt` (`112 L`) - Exact 7-node (`0..6`), 7-edge (`E0..E5, E8`) tree + single 3-edge torso-triangle `S^1` Cauchy-IRLS solver and smooth strap-weight propagation
  - `OnlineTrackerPositionEstimator.kt` (`3,042 L`) - Online 3D tracker-to-joint lever-arm (`u_p`, `u_c`, `uChHat`) estimator, `Cauchy-4` poke guard, BCLS debiasing, `EB_VER` verify-instead-of-wipe, 2-bout yaw-aligned slip monitor, and `BgRef` strap Gram fusion
  - `YawGaugeLedger.kt` (`141 L`) - Lock-free seqlock single authority for `Event C` mounting (`m_hat`) and yaw-reset gauge compensation (`om_yaw_comp`)
  - Shared foundation covered here: `IkMath.kt` (`1,437 L`), `DspFilters.kt` (`669 L`), `SharedRawPoseRing.kt` (`616 L`), plus direct seams in `FrontEndSignalBus.kt`, `IkDefaults.kt`, `BackgroundStraps.kt`, `HeadingActuator.kt`, and `TrackerResetsHandler.kt`
- **Retired `alpha/v1` Components (Do Not Reintroduce):** `TinyOri` (`0` files, `0` references across `ik/*.kt`), monolithic `AutoHeadingRecovery.kt` dense `9x9` Cholesky factor graph, `HighDisturbanceTrackerFilter.kt` (`K9`), and `OtpeLegacyBatchWarmStart.kt`.

---

## 1. Architecture Role & Layer Boundaries

In SHARK `alpha/v2`, fast causal heading recovery (`0..30 s` horizon) and 3D skin-strap lever-arm identification sit cleanly between the `200 Hz` raw sensor front end (`FrontEndSignalBus` + `PostureAndStandingState`) and the downstream heading actuator (`HeadingActuator`). Every estimator in this layer is strictly **read-only with respect to raw tracker state**: it consumes unfiltered `Tracker.getPhysicsRotation()`, world-mapped linear acceleration (`TrackerResetsHandler.getWorldHeadingFix()`), and cervical neck-pivot HMD kinematics, and emits heading/strap estimates downstream without feeding IK rotations back upstream.

```text
200 Hz Pose Thread                                  Background Worker Thread
------------------                                  ------------------------
FrontEndSignalBus (3.0 Hz SVF4: aF, kF, kNorm, ahF, pNeck, wHmdEmaDegS)
  |
  +--> OnlineTrackerPositionEstimator (OTPE)
  |      - Owns [0.25, 0.90] Hz CoM LP4+HP2 filter (aComCh, ahCom, kComCh)
  |      - Learns 3D lever arms u_p, u_c (E0..E5, E8) & uChHat at 1 Hz
  |      - Runs EB_VER verification, 2-bout yaw-aligned slip monitor, M4a re-anchor
  |      - Publishes atomic leaf snapshot (uHat, uChHat, minEig, headingRevision)
  |           |
  |           +-------------------------------------+
  |                                                 v
  +--> Svf4FastObserver (25 Hz ring ingest) ===> Svf4FastObserver.solve()
  |      - 766-slot ring (30 s + 16 guard)         - Unlocked ring copy + torn check
  |      - Physical-sample dedup & impact veto     - Reads OTPE snapshot + YawGaugeLedger
  |      - Exponential uprightness & pause clock   - Measures HMD->CHEST (3 Hz + CoM)
  |      - Tracks invalidStrapRevision             - Measures E0..E5, E8 (+ shin eFwd)
  |                                                - Calls BodyHeading.solve() (7-node)
  |                                                - Computes V3 torsoLoopSupport & gains
  |                                                - Stages Result for pose thread
  |           <-------------------------------------+
  v
HeadingActuator (consumes Result via take(), fuses with BgRef 7x7 Woodbury/Cholesky)
  - Arms (slots 7..8) are NEVER solved here; owned solely by BackgroundArms (6-DoF HMM).
  - blendBody() calls BodyHeading.strapWeights(..., torsoSupport = 0.0) [V3 decoupling].
  - YawGaugeLedger supplies lock-free om_yaw_comp subtraction to observers and
    downstream Ry(+psi_AH + om_yaw_comp) * R * Ry(-m_hat) conjugation to actuator/OME.
```

### Key Layer Contracts & Boundaries

1. **Single-pass `3.0 Hz` SVF4 ownership (`FrontEndSignalBus` vs. `OTPE`):** In `alpha/v2`, `OTPE` no longer duplicates a private `3.0 Hz` body/HMD SVF4 bank. `FrontEndSignalBus` (`FrontEndSignalBus.kt:22-24, 283-286, 352, 619`) runs `DspFilters.stepSvf4ChannelRange` once per tick across all 9 body slots (`12` channels/slot: `a_world[3], R_adj[9]`) and the HMD cervical neck pivot `pNeck`. `OTPE` owns only the slower `[0.25, 0.90] Hz` `HMD p_neck <-> CHEST` CoM bandpass (`15` channels, `OnlineTrackerPositionEstimator.kt:312-330, 1718-1799`).
2. **Exact 7-node body graph vs. retired `9x9` / `TinyOri`:** `BodyHeading.kt` (`112 L`) models only body slots `0..6` (`HIP, WAIST, CHEST, L_TH, R_TH, L_SH, R_SH`) and edges `E0..E5, E8` with **zero temporal priors** and **zero neural orientation priors** (`TinyOri` is 100% retired). Upper arms (`slots 7..8`, edges `E6/E7`) are excluded from both `OTPE` online learning and `BodyHeading` because clavicle/scapula sliding injects `-16..+22 deg` of uncalibrated bias; live arm heading is owned solely by `BackgroundArms` (6-DoF VR controller circular HMM).
3. **`V3` torso-loop decoupling (`Svf4FastObserver` vs. `HeadingActuator.blendBody`):** `Svf4FastObserver` passes its computed `torsoSupport` into `BodyHeading.strapWeights(...)` to strengthen fast `HIP`/`WAIST` recovery when the `HIP-WAIST-CHEST` triangle closes cleanly (`E0, E1, E8`), whereas `HeadingActuator.blendBody()` (`HeadingActuator.kt:748`) calls `BodyHeading.strapWeights(strength, hasWaist, strapWeight)` with default `torsoSupport = 0.0` so fast torso bonuses never leak into the `7x7` background fusion matrix.
4. **CoM head-roll `rho` attenuation split (`Svf4FastObserver` vs. `BackgroundStraps`):** `Svf4FastObserver.measureNeck(slow = true)` (`Svf4FastObserver.kt:616-638`) fuses the causal `[0.25, 0.90] Hz` CoM band through strict power, info (`>= 80`/`>= 120`), coherence (`r >= 0.92`/`>= 0.95`), and `<= 10 deg` agreement gates without a `rho` factor. The `C^1` rotational head-roll `rho` attenuation (`rho = 0.03 * (rms(w_head) + rms(w_chest)) / speed`) lives in `BackgroundStraps.kt:584-614`, where the `35-40 s` smoother lag otherwise amplified slow standing head rolls `1.27-1.99x` in anti-phase.
5. **Single-authority `Event C` gauge (`YawGaugeLedger`):** `OnlineMountingEstimator` writes `mHatRad[0..6]`; tap yaw resets latch `omYawCompRad[s] = mHatRad[s]` in uncalibrated mode (`0.0` in calibrated mode). Both `Svf4FastObserver` (`L432, 555, 612, 627, 635`) and `BackgroundBody` subtract `omYawCompRad` before estimating heading, while `HeadingActuator` + `OnlineMountingEstimator` conjugate downstream bones with `Ry(+psi_AH + om_yaw_comp) * R * Ry(-m_hat)`.

---

## 2. Exact Inputs, Outputs, State Contracts & Threading Model

### 2.1 `OnlineTrackerPositionEstimator` (`OTPE`, `OnlineTrackerPositionEstimator.kt`)

| Direction | Signal / Contract | Producer / Consumer | Thread & Allocation Contract |
|---|---|---|---|
| Input | `bus.aF`, `bus.kF`, `bus.kNorm`, `bus.ahF`, `bus.pNeck`, `bus.wHmdEmaDegS`, `bus.slotFresh`, `bus.slotUsable`, `bus.slotSampleNs` | `FrontEndSignalBus` (`OTPE.stepFromBus`, `L1634-1716`) | `200 Hz` pose thread, `0 B/tick` |
| Input | `posture` (`hmdLive`, `hmdOffHead`, `uprightOtpe`, `rHipY`, `rWaistY`, `rChY`, `rLthY`, `rRthY`) | `PostureAndStandingState` (`L1686-1694, 1805-1823`) | `200 Hz` pose thread, read-only |
| Input | `TrackerResetsHandler.copyRightMountRotD(...)` (`R_right`) & `hasResetApplied` | `TrackerResetsHandler.kt:437-510` (optimistic `StampedLock`) | Reset / merge path, FP64 `0 B` |
| Input | `bgRes` (`uBg[6]`, `gBg[36]`, `rhsBg[6]`, `slipCleanBg`, `windowStrapClean`, `uWinBg`, `mountEpoch`, `solveSeq`) | `BackgroundReferenceEstimator` (`applyBackgroundStrapEstimate`, `L2770-2836`) | Pose thread, `0 B/tick` when `solveSeq` unchanged |
| Input | `mergeWarmStartPerEdgeGuarded(savedOffsets, strapGamma, skeleton, allowKeepMask, verifiedMask, shiftedMask, measuredArmMask)` | `ContinuousMountingCalibrator.mergeOtpeWarmStartFromOutcome` (`L308-356`) | Calibration apply on pose thread |
| Output | `aComCh[3]`, `ahCom[3]`, `kComCh[9]`, `@Volatile comValid` | Copied by `Svf4FastObserver.sample()` (`L292-294`) | `200 Hz` pose thread, `0 B/tick` |
| Output | `copyHeadingSnapshot(lever, neckLever, strength)` -> atomic `(uHat, uChHat, snapshotEdgeMinEigIfNotSlip, headingRevision)` | `Svf4FastObserver.solve()` (`Svf4FastObserver.kt:431`) | Leaf `synchronized(headingSnapshotLock)`, `O(1)` `System.arraycopy`, `0` `Ref$*` boxes |
| Output | `copyOnlineGreenMinEig9(dst9)` & `copyOnlineStrapSnapshot(dst54)` (returns locked mask) | `HeadingActuator.kt:739` & `IkHeadingManager.kt:936` (`BgRef`) | Pose thread, isolates `uOnlineHat` from `BgRef` self-feedback |
| Output | `consumePendingBgPriorReanchorMask()` & async `onAllGreenPersist` callback | `BgRef` `M4a` prior sync (`L740-744`) & `IkConfigPersist` (`ik_heading_config.yml`) | Pose thread handoff / async disk I/O |

### 2.2 `Svf4FastObserver` (`Svf4FastObserver.kt`) & `BodyHeading` (`BodyHeading.kt`)

| Direction | Signal / Contract | Producer / Consumer | Thread & Allocation Contract |
|---|---|---|---|
| Input | `FrontEndSignalBus` (`3.0 Hz` `aF`, `kF`, `ahF`, `rAdj`, `slotSampleNs`, `hmdSampleNs`, `hmdTurnOk`) + `OTPE` CoM outputs + `PostureAndStandingState` | `Svf4FastObserver.sample()` (`L249-318`) | `200 Hz` pose thread decimated to `25 Hz` (`PERIOD_NS = 40 ms`), `0 B/tick` |
| Input | `OTPE.copyHeadingSnapshot(...)` + `YawGaugeLedger.copyOmYawCompRad(...)` | `Svf4FastObserver.solve()` (`L431-432`) | Background worker thread under `workerLock` |
| Internal Ring | `CAP = 766` (`WINDOW = 750` = `30 s` + `16` guard slots), all primitive arrays `< 512 KiB` (G1GC humongous-safe under `-Xmx128M`, `L116-137`) | Single writer (pose thread) -> unlocked copy to `recent` on worker -> `copiedIntact(result)` validation (`L405-449`) | Lock-free copy; brief `@Synchronized snapshot()` and `@Synchronized stage(result)` only |
| Output | `Result` (`angle[9]`, `info[9]`, `accepted[9]`, `gain[7]`, `unwind[7]`, `boost[7]`, `meanR`, `motion`, `weakMotion`, `torsoSupport`, `reference`, `sampleNs`, `generation`, `revision`, `hasWaist`, `computeMs`; `Svf4FastObserver.kt:100-114`) | Consumed on pose thread via `take(now, otpe)` (`L377-394`) by `HeadingActuator` | Rejects if `generation` changed, `seated`, `sampleNs <= lastSolvedNs`, `revision < invalidStrapRevision`, or age `!in 0..3.5 s` |
| Pure Kernel | `BodyHeading.solve(chestRad, chestInfo, scale): Int` (connected bitmask) & `BodyHeading.strapWeights(strength, hasWaist, out, torsoSupport = 0.0)` | Called by `Svf4FastObserver.estimate()` (`L711-712, 729`) and `HeadingActuator.blendBody()` (`L748`) | Stateless / worker-local primitive arrays, `0 B` alloc |

### 2.3 `YawGaugeLedger` (`YawGaugeLedger.kt`)

- **State (`L18-33`):** `private val writeLock = Any()`, `@Volatile private var seq: Long = 0L`, `mHatRad = DoubleArray(9)`, `omYawCompRad = DoubleArray(9)`, `@Volatile var calibratedMode: Boolean`, `@Volatile var hasNonZeroComp: Boolean`.
- **Concurrency model (lock-free seqlock):** Writers (`setCalibratedMode`, `setMHatRad`, `onYawReset`, `onFullOrMountingReset`, `resetSlot`, `L34-92`) synchronize on `writeLock`, increment `seq` to odd before mutating arrays, and increment `seq` to even after finishing. Readers (`getMHatRad`, `getOmYawCompRad`, `copyOmYawCompRad`, `L98-140`) spin while `(s1 and 1L) != 0L`, read fields, and retry if `seq != s1`. Fast-path `getOmYawCompRad` short-circuits to `0.0` with a single volatile read when `!hasNonZeroComp`. Zero locks on the `200 Hz` pose read path and zero allocations.

---

## 3. Step-by-Step Physics & Exact Equations

### 3.0 Shared Zero-Allocation Foundation (`IkMath.kt`, `DspFilters.kt`, `SharedRawPoseRing.kt`)

All online observers, smoothers, and calibrators in `alpha/v2` share three zero-dependency, Android API 26-clean core blocks (avoiding external JVM math libraries such as `EJML`/`JOML`/`oJalGo`):

1. **`IkMath.kt` (`1,437 L`):** Flat-array FP64 primitives covering `wrapRad`/`wrapDeg`, `quatToMat3`/`mat3ToQuat` (Shepperd 4-branch), `computeGpcbFromQuat` (`L134-142`), `hmdYawRad` (`L216-229`) and zenith-safe `hmdYawRadFromMat3` (`L233-242`, `-r[5] > 0.0` guard), Frobenius `verticalYawRadFromMat3` (`L246-255`, `1e-12` guard), `svd2x2ScatterInto`/`svd2x2MountAxisInto`, `huber2dYawAlignInto` (`L399-460`, zero-alloc Huber-IRLS 2D yaw alignment), Rutishauser `cyclicJacobiSymmetric` (`L550-676`, replacing `commons-math3` on hot loops), Kabsch `projectToSo3InPlace` (`L680-794`), `solveSpdCholeskyInPlace` (`L796-915`), `inverseLeading3FromCholesky` (`L918-941`), alias-safe `woodburyInfoPredictInPlace` (`L974-1058`), singularity-free Lie maps `so3Exp` (`L1063-1094`) and `so3Log` (`L1099-1175`, FP64 `atan2` consolidating legacy `safeSo3LogVec`), and deterministic `OCTAHEDRAL_O24_MATS` (`L1357-1436`, `0..3 = I, Rx180, Ry180, Rz180`). *(Code-truth note: `zpFiltFiltQuat` does not exist in `alpha/v2`; `interpR` is `ktmath` `Quaternion.interpR`; `canonicalizeQuat` is private to `HmdRecenterGuard.kt:148`.)*
2. **`DspFilters.kt` (`669 L`):** Stateless DSP kernels separated from caller-owned primitive arrays, with `FTZ_THRESH = 1e-20` (`L68, 75`) flushing decaying IIR states to prevent `7.3x` x86 subnormal stalls: `nextDeadlineNs` (phase-preserving zero-catch-up decimation, `L63-66`), Cytomic TPT-SVF `stepButter4TptVec3` (`L82-129`, used by `OME`), `initRadix2FftTables`/`makeHannWindow`/`radix2FftInPlace` (`L136-213`, used by `SeatedLyingDriftEstimator`), `stepSvf4ChannelRange` / `stepSvf4Hp1Range` (`L221-283`), inline `sweepDamped` (`L290-321`, used by `BackgroundFilter.kt`), and variable-`dt` zero-phase `zpFiltFiltExact` / `zpSvf4AndAccel` (`L323-668`, `gapResetS = 0.15 s`, `ZpFilterScratch` `sliceW <= 3` streaming for `-Xmx128M`).
3. **`SharedRawPoseRing.kt` (`616 L`):** Single-writer, multi-consumer pre-heading `50 Hz` (`20 ms`) ring buffer (`CAP = 2048`, `~40.96 s`, static SoA footprint `907,264 B` / `886.0 KiB`, or `907,800 B` / `886.5 KiB` including the `536 B` `prevMotion*`/`scratch*` arrays at `SharedRawPoseRing.kt:79-87`; `0 B/tick` pose-thread ingest) owned by `IkHeadingManager`. Uses intrinsic `rawRingLock` (not a `StampedLock`) for fast `O(1)` `System.arraycopy` commits after packing scratch arrays off-lock (`L100-224, 367-479`), paired with `swapEpochAtomic` (`L34`) and three monotonic consumer watermarks: `ohMinSeq` (`PostureAndStandingState`, pose thread lock-free), `shiftMinSeq` (`SessionShiftDetector`, pose thread lock-free, survives pauses and yaw resets), and `swapMinSeq` (`LiveSwapMonitor` background worker via `snapshotForSwap`, `L283-302, 541-615`).

### 3.1 `3.0 Hz` SVF4 Joint-Acceleration Kinematics & Cervical Neck Pivot `p_neck`

Every body tracker `k` mounted on a rigid limb segment measures world-frame linear acceleration `a_k(t)` (mapped from un-yaw-reset sensor world coordinates via `TrackerResetsHandler.getWorldHeadingFix()`) and segment rotation matrix `R_k(t)` (from unfiltered `Tracker.getPhysicsRotation()`). If tracker `k` sits at tracker-local lever arm `u_k` relative to a shared joint center `p_J`, rigid-body kinematics gives:

```text
p_J(t) = p_k(t) + R_k(t) * u_k
a_J(t) = a_k(t) + R_ddot_k(t) * u_k
```

Differentiating noisy `R_k(t)` directly amplifies `4-8 Hz` soft-tissue strap wobble and wireless ZOH stair-steps. Instead, `FrontEndSignalBus` (`FrontEndSignalBus.kt:352, 619`) passes both `a_k(t)` and the 9 entries of `R_k(t)` through the exact same causal 4-pole critically damped State-Variable Filter (`SVF4`, `fc = 3.0 Hz`, `wc = 2 * pi * 3.0`, `DspFilters.stepSvf4ChannelRange`, `DspFilters.kt:221-250`):

```text
a_step = wc * dt,   e = exp(-a_step),   u = 0.5 * (x_prev + x_now)
e_m = y_m - u   (m = 1..4)
y1 <- u + e * e_1
y2 <- u + e * (e_2 + a_step * e_1)
y3 <- u + e * (e_3 + a_step * e_2 + (a_step^2 / 2) * e_1)
y4 <- u + e * (e_4 + a_step * e_3 + (a_step^2 / 2) * e_2 + (a_step^3 / 6) * e_1)
```

Each state `y_m` is flushed to `0.0` when `|y_m| < 1e-20` (`FTZ_THRESH`, preventing `7.3x` x86 subnormal FPU stalls). Because `SVF4` is linear time-invariant, applying it to `p_J = p_k + R_k * u_k` produces an exact, zero-phase-skew linear relation using the analytic second derivative of the 4-pole filter state:

```text
aF_k = y4(a_k)
K_k  = wc^2 * (y2(R_k) - 2 * y3(R_k) + y4(R_k))   (3x3 matrix)
aF_J(from k) = aF_k + K_k * u_k
```

For real `023041` stepping telemetry (`wobble_svf4`, `[889.0, 897.0] s`), raw `L_SH` linear acceleration exhibits `4.62 Hz` soft-tissue wobble peaking at `11.297 m/s^2` (`2.250 m/s^2` RMS), which causal `3.0 Hz` `SVF4` attenuates to `4.800 m/s^2` peak / `1.009 m/s^2` RMS while preserving rigid joint motion.

**Cervical neck pivot (`p_neck`) and head-turn gate:** Rotating the head translates the raw HMD around the cervical spine by `headShift` and `neckLength`, injecting `+8.0 deg` of false chest heading jitter. `FrontEndSignalBus.kt:284-286, 304-325` shifts the HMD anchor to the cervical pivot and gates fast head turns:

```text
p_neck = p_hmd + headShiftM * R_hmd[:, 2] - neckLengthM * R_hmd[:, 1]
         (defaults headShiftM = neckLengthM = 0.10 m, clamped [0.0, 0.25] m)

ahF = wc^2 * (y2(p_neck) - 2 * y3(p_neck) + y4(p_neck))
wHmdEmaDegS <- wHmdEmaDegS + (dt / (0.04 + dt)) * (min(2000, quatAngleDeg(q, qPrev)/dt) - wHmdEmaDegS)
hmdTurnOk = (wHmdEmaDegS <= 180.0 deg/s)
```

In real `023041` head-glance telemetry (`torso_neck_pivot`, `[254.0, 268.0] s`, `86.3 deg` glance at `226.6 deg/s` peak), shifting to `p_neck` drops horizontal translational noise from `0.954 -> 0.717 m/s^2` RMS (`4.494 -> 3.595 m/s^2` peak), and paired with `wHmd <= 180 deg/s` cuts chest heading noise `3.6x`.

### 3.2 `OnlineTrackerPositionEstimator` (`OTPE`) 3D Strap Learning

#### Edge Topology (`E0..E8`)

`OTPE` maintains 9 edge slots (`E0..E8`), separating `isEdgeActive` (reported in `nGreenEdges()` and YAML export for `8`-edge backward compatibility) from `isEdgeSolved` (actually estimated online):

| Edge | Index | Parent -> Child | `isEdgeActive` (`6T / 7T / 9T`) | `isEdgeSolved` (`6T / 7T / 9T`) | `edgeCharLen[e]` (`OnlineTrackerPositionEstimator.kt:876-884`) |
|---|---:|---|---|---|---|
| `E0` | `0` | `HIP(0) -> WAIST(1)` | `N / Y / Y` | `N / Y / Y` | `0.5 * (L_hip + L_waist)` |
| `E1` | `1` | `WAIST(1) -> CHEST(2)` | `N / Y / Y` | `N / Y / Y` | `0.5 * (L_waist + L_ch)` |
| `E2` | `2` | `HIP(0) -> L_TH(3)` | `Y / Y / Y` | `Y / Y / Y` | `L_upperLeg` |
| `E3` | `3` | `HIP(0) -> R_TH(4)` | `Y / Y / Y` | `Y / Y / Y` | `L_upperLeg` |
| `E4` | `4` | `L_TH(3) -> L_SH(5)` | `Y / Y / Y` | `Y / Y / Y` | `0.5 * (L_upperLeg + L_lowerLeg)` |
| `E5` | `5` | `R_TH(4) -> R_SH(6)` | `Y / Y / Y` | `Y / Y / Y` | `0.5 * (L_upperLeg + L_lowerLeg)` |
| `E6` | `6` | `CHEST(2) -> L_UA(7)` | `N / N / Y` | `N / N / N` | `L_upperArm` |
| `E7` | `7` | `CHEST(2) -> R_UA(8)` | `N / N / Y` | `N / N / N` | `L_upperArm` |
| `E8` | `8` | `HIP(0) -> CHEST(2)` | `Y / N / N` | `Y / Y / Y` | `0.5 * (L_hip + L_waist + L_ch)` |

In `7T`/`9T`, loop chord `E8` is always solved alongside `E0..E5` and receives `AUX_E8_POST_LOCK_GRACE_S = 5.0 s` after `E0..E5` lock GREEN (`OnlineTrackerPositionEstimator.kt:74, 1695-1703`). Upper arms `E6/E7` are never solved online because uncalibrated humeral/scapula protraction creates `-16..+22 deg` lever bias.

#### `6x6` Normal Equations, `Cauchy-4` Weighting, Co-Moving Torso SNR & Causal Quiet BCLS

For edge `e = (p -> c)` with optional re-learn 2D yaw alignment `R_y(theta_e)` (`I` normally, `OnlineTrackerPositionEstimator.kt:1896-1918`):

```text
A_e = [ K_p ,  -R_y(theta_e) * K_c ]   (3x6)
y_e = R_y(theta_e) * aF_c - aF_p        (3x1)
u_e = [ u_p ; u_c ]                     (6x1),   A_e * u_e ~= y_e
```

1. **Excitation & Co-Moving Torso SNR (`OnlineTrackerPositionEstimator.kt:80-84, 1856-1872`):**
   - Torso learning (`e in {0, 1, 8}`, `!locked && !verifying`): requires `min(k_p, k_c) >= 0.85` AND `max(k_p, k_c) >= 1.2`, weighted by quadratic ramp `snrWeight = clamp((kMax - 1.2) / (2.8 - 1.2), 0, 1)^2`.
   - Torso `EB_VER` verification: requires `kMin >= 0.85 && kMax >= 2.0`, `snrWeight = 1.0`.
   - Legs (`e in 2..5`): requires `kMax >= 4.0 && k_c >= 4.0` (`MIN_EDGE_K_FROB = 4.0`), `snrWeight = 1.0`.
2. **Pre-Lock `0.25x` Non-Upright `E0` Bootstrap (`OnlineTrackerPositionEstimator.kt:75, 1686-1694, 1805-1823`):**
   - `evaluatePostureMode` returns `0` (skip if `!hmdLive || hmdOffHead`), `2` (full upright if `posture.uprightOtpe`), or `1` (`E0` bootstrap only) when `E0` is unlocked/non-verifying and torso/thigh cosines satisfy `rHipY >= 0.40 && rWaistY >= 0.35 && rChY >= 0.50 && (max(rLthY, rRthY) >= 0.65 || min(rLthY, rRthY) >= 0.35)`.
   - Mode `1` accumulates **only `E0`** at `postureWeight = 0.25` (`E0_NON_UPRIGHT_WEIGHT`) while strictly deferring `1 Hz` solves, quiet BCLS floor accumulation, stability history, and `CHEST->HEAD` Gram updates until upright resumes.
3. **Continuous `Cauchy-4` Poke Guard (`OnlineTrackerPositionEstimator.kt:85-87, 1912-1917, 2563-2584`):**
   ```text
   d_e = max(0.30, 0.85 * edgeCharLen[e]) + 0.25 * ||y_e||
   r^2 = ||y_e - A_e * u_cur||^2
   dtW = (stepDt * snrWeight * postureWeight) / (1.0 + (r^2 / d_e^2)^2)
   gram[e] += dtW * A_e^T A_e,   rhs[e] += dtW * A_e^T y_e,   edgeWeightedDt[e] += dtW
   ```
   Scaling `d_e` strictly by observed `||y_e||` (never `||A_e u||`) ensures in-place hand pokes where `||y_e|| ~ 0` cannot inflate the outlier threshold.
4. **Causal Quiet BCLS Debiasing (`OnlineTrackerPositionEstimator.kt:97-100, 1829-1846, 2548-2690`):**
   - Upright unlocked ticks with `kFrob[t] < 0.8` accumulate `quietDt[t]` and `quietKtk[t] += stepDt * K_t^T K_t`.
   - At `1 Hz`: `SigK[t] = quietKtk[t] / quietDt[t]` if `quietDt[t] >= 2.0 s`, else `0.045 * I_3`.
   - Edge noise bias `B = diag(wDt * SigK[p], wDt * SigK[c])`. Using `IkMath.cyclicJacobiSymmetric(6, ...)`, debiasing engages **only** when `lam_min(G) > 2.0 * lam_max(B)`. When active, `G - B = V diag(lam) V^T` floors every eigenvalue at `max(lam_k, 0.35 * v_k^T G v_k)` (`BCLS_RAW_FLOOR_FRAC = 0.35`) to reconstruct SPD `bclsG6`.
5. **Regularized `6x6` Cholesky Solve, Priors & GREEN Lock (`OnlineTrackerPositionEstimator.kt:91-103, 2176-2313`):**
   ```text
   (bclsG6 + lambda_e * I_6) * u_e = rhs[e] + lambda_e * uPrior[e]
   ```
   Solved via zero-alloc `IkMath.solveSpdCholeskyInPlace` (`COLD_LAMBDA = 20.0`, `WARM_LAMBDA = 150.0`), initialized from anatomical skin-surface priors `uNominal` (`fillAnatColdPriors`, default `true`, vs. symmetric bone-midpoint `uMinimax` `fillNominal50Priors`), then anatomically clamped (`IkDefaults.clampEdgeAnatomical`: `MAX_LEVER_M = 0.45`, `15%` bone-proportional axial bounds, `E0 up.y <= boneHipLen`).
   - **GREEN Lock Gates (sorted debiased eigenvalues `eig[0..5]`):**
     - Torso (`E0, E1, E8`): `eig[0] >= 16.0 && eig[1] >= 22.0 && eig[3] >= 80.0` (`16/22/80` spectral-shape gate).
     - Legs (`E2..E5`): `eig[0] >= 40.0`.
     - Stability: `max(||u_p - u_p_old||, ||u_c - u_c_old||) < 0.008 m` (`8 mm`) against the latest `HIST_CAP = 16` snapshot `>= 9.5 s` ago.

#### `EB_VER` Verify-Instead-of-Wipe & 2-Bout Yaw-Aligned Slip Monitor (`OnlineTrackerPositionEstimator.kt:104-120, 2034-2174, 2315-2542`)

On mounting/full resets or polarity confirmation (`preservePrior = true`; role swaps use `preservePrior = false`), trusted edges enter `EB_VER` (`edgeGreen = true`, `edgeVerifying = true`, `edgeVerifiedLock = false`, `lambda = 150.0`) rather than wiping to nominal. Note that `isTorsoLegAllGreen()` (`L702-711`) explicitly excludes `edgeVerifying[e]`.

Both `EB_VER` verification and post-GREEN slip detection accumulate five `4x4` sufficient-statistic matrices (`boutPpp`, `boutPcc`, `boutBy`, `boutBxz`, `boutBjxz`) so any bout-local 2D horizontal rotation `(c, s)` evaluates `alignedY2`, `alignedR2`, `boutG6`, and `boutB6` in `O(1)` without frame buffers. `solveBoutOptimalYaw` runs `2` seeds (`uNominal`, `uCur`) x `4` alternating iterations of closed-form `(c, s)` + `solveReg6(..., 20.0, uNominal)` + anatomical clamp, picking the lower `alignedR2 + 20 * ||u - uNom||^2`. From the best yaw alignment:

```text
relRms = sqrt(alignedR2 / alignedY2)
(boutG6 + 20 * I_6) * dx = boutB6 - boutG6 * uCur
du = max(||dx_p||, ||dx_c||)
```

- **`EB_VER` pass predicate (`boutMatchesPrior`, `L2315-2317`):** requires `exc >= 3.0 s`, `alignedY2 >= 1.5`, `minEig >= 12.0`, and `du <= 0.065 m && relRms <= 0.95 && !(relRms > 0.65 && du > 0.055 m)`. While `minEig < 12.0`, bout stats are retained and if `boutMatchesPrior()` holds, `lastVerifyMinEig[e] = minEig` is published so `Svf4FastObserver` still receives smooth weak-eigenvalue confidence via `measuredStrength(e)`.
- **Bout retention into yaw-aligned re-learn (`L2355-2403`):** If `EB_VER` fails (strap moved), before clearing bout stats it solves cold fit `boutU6`; if `rrBu <= 0.95` (poke guard), it scales `boutG6`/`boutB6` by `scG = min(1.0, 12.0 / max(minEig, 12.0))` (capping seeded `minEig <= 12.0`) directly into `gram[e]`/`rhs[e]` (`edgeWeightedDt = 3.0 s`) so shifted straps re-learn immediately instead of stalling `16 s` at `uNominal`. Rolling coherence-gated cold yaw alignment (`updateColdYawAlign`, `L1989-2032`) engages at coherence `>= 0.80` (`emaDen >= 1.2`) and `rawCos < 0.97815` (`~12 deg`), disengaging at `rawCos > 0.99452` (`~6 deg`).
- **2-Bout Post-GREEN Slip Monitor (`L2095-2096`):** Requires `exc >= 3.0 s`, `alignedY2 >= 1.5`, and flags a bad bout when `(relRms >= 0.30 && du > 0.090 m) || (relRms > 0.65 && du > 0.065 m)`. Two consecutive bad bouts separated by `>= 10.0 s` set `edgeSuspectedSlip[e] = true`, clear `sessionLockedGreen`, and enter `resetEdgeForYawAlignedRelearn`.

#### Full FP64 `R_right` Transport, Cold-Boot Mask, Calibration Merge & `BgRef` Anisotropic Cap

1. **Full `R_right` transport (`TrackerResetsHandler.kt:437-510`, `OnlineTrackerPositionEstimator.kt:1290-1356`):**
   ```text
   R_right = (mountingOrientation * attachmentFix * mountRotFix * tposeDownFix).unit()
   dM = R_right_new^-1 * R_right_old   (canonicalized dw >= 0)
   mountDeltaDeg = 2 * atan2(||d_v||, d_w) * (180 / pi)
   ```
   - `max(dp, dc) <= 0.5 deg` (`MOUNT_ROT_APPLY_MIN_DEG`): keep `uHat[e]` unrotated.
   - `0.5 < max(dp, dc) <= 75.0 deg` (`MOUNT_ROT_INVALIDATE_DEG`): rotate `u_p, u_c` via `dM` and accept iff `isValidSingleEdgeGeometry && isEdgeWithinNominalDev`.
   - `> 75.0 deg` or out of bounds: invalidate edge to cold.
   - **Cold-boot unmounted slot mask (`L1290-1305`):** Before the session's first clean reset (`!hasCleanReset`), any slot with `!tr.resetsHandler.hasResetApplied` is masked (`dM = I`), stopping Day-2 Auto-Mount from diffing against random power-on VQF yaw (`0/160` next-day strap wipes).
2. **`StrapFitCode` & `autocalVerifiedMask` handshake (`ContinuousMountingCalibrator.kt:308-356`, `OnlineTrackerPositionEstimator.kt:1061-1162, 1421-1431`):**
   - `PRIOR_MISMATCH_SHIFTED(4)`: cold reset.
   - `CONVERGED_SOLVE(3)` or (`VERIFIED_PRIOR(2) && keep[e]`): immediately locks GREEN (`edgeVerifiedLock = true`, `edgeVerifying = false`) and sets the bit in `autocalVerifiedMask`, so the immediately following `onMountingOrFullReset` keeps the edge verified-locked without re-entering `EB_VER` (eliminating the `60 s` post-Auto-Mount `BgRef` lockout).
   - `REUSED_UNVERIFIED(1)`: enters the `wasTrusted && canKeep && strapGamma < 0.65` (`STRAP_GAMMA_OVERWRITE_THRESH`) path, transporting `uHat[e]` into `EB_VER`.
3. **`BgRef` Anisotropic Leg Gram Cap (`OnlineTrackerPositionEstimator.kt:2961-3041`) & Wave 4B `M4a` (`L2843-2945`):**
   - On legs `e in 2..5` already GREEN (`eigLv >= 40.0`), `BgRef` axial-Y diagonal entries can be `10-20x` larger than `minEigBg`. `fuseEdgeWithCachedBg` caps `bgScale`:
     ```text
     maxDiag = max(bgLastMinEig[e], max_{i=0..5} gBg[i, i])
     bgScale = (maxDiag > 0.5 * eigLv) ? (0.5 * eigLv) / maxDiag : 1.0
     (wOnline * I_6 + bgScale * sym(gBg) + 1e-4 * I_6) * u = wOnline * uOnlineHat + bgScale * rhsBgTerm
     ```
     (`wOnline = max(eigLv, 150)` if warm-trusted with RHS, else `max(eigLv, 15)` on `E0`, `max(eigLv, 20)` on legs). Disabling `BgRef` calls `clearBackgroundState()` (`L2948-2959`), reverting `uHat` and `edgeMinEig` cleanly to `uOnlineHat`.
   - **Wave 4B `M4a` re-anchor (`E0..E5`):** Two disjoint clean `BgRef` windows separated by `>= 300.0 - 0.05 s`, both shifting parent or child `>= 0.050 m` with cosine `>= 0.70`, overwrite `uOnlineHat`/`uPrior` with clamped `uWinBg`, floor `edgeOnlineMinEig >= 40.0`, and flag `pendingBgPriorReanchorMask`.
4. **Chest-to-neck lever `uChHat` (`OnlineTrackerPositionEstimator.kt:1921-1950, 2212-2224`):** On unlocked upright ticks (`!allLockedNow`), accumulates unweighted `3x3` normal equations `gramCh += dt * K_ch^T K_ch`, `rhsCh += dt * K_ch^T (ahF - aF_ch)` (gated on `wHmd <= 180 deg/s`, `||yh|| < 35 m/s^2`), solved at `1 Hz` with `COLD_LAMBDA = 20.0` toward `uChPrior = [0, max(0.14, 0.45 * boneLCh), 0]`, norm-clamped `<= 0.55 m` (never persisted to YAML).

### 3.3 `Svf4FastObserver` Measurements, CoM Anchor, `eFwd` Shin Gate & Pause-Clock Cap

1. **Ring ingest (`25 Hz`, `Svf4FastObserver.kt:249-318`):**
   - **One-contribution-per-physical-sample deduplication (`L277-285`):** clears slot `k` (`0..6`) if `bus.slotSampleNs[k] <= seen[k]` and HMD bit `9` if `bus.hmdSampleNs <= seen[9] || !bus.hmdTurnOk`.
   - **Chest impact rejection (`L307-310`):** zeroes the sample's mask if `||aF_ch||^2 > 3.2^2` or `|aF_ch.y| > 2.8 m/s^2`.
   - **Continuous posture & long-sit trim (`L314-374, 492-533`):** Every `200 ms`, computes exponentially weighted uprightness over `<= 6.0 s` (`w = exp(-age / 1.5)`). `seated = fillSec >= 2.0 && uprightFraction < 0.45` (`UPRIGHT_FRAC_MIN`); entering `seated` bumps `generation` and drops `pending`. Returning upright (`>= 80%` over `<= 3 s`) after `>= 15 s` sitting sets `standNs = now` and trims pre-sit history to `standNs - 2.0 s` once `>= 150` samples (`6 s`) are `>= 70%` upright. If mean upright horizontal chest accel `raw > 0.95 m/s^2`, an impact-burst filter keeps only samples whose `+-0.5 s` RMS is `<= 1.35 m/s^2` (requiring `>= 150` clean samples). `estimate()` requires `energy in [0.20, 1.25] m/s^2`.
2. **Dual-band `HMD p_neck <-> CHEST` room anchor (`Svf4FastObserver.kt:589-639`):**
   - **Primary `3.0 Hz` band (`measureNeck(false)`):** Aligns horizontal `(ahF_x, ahF_z)` against `(aF_ch + K_ch * uChHat)_xz` via zero-alloc `IkMath.huber2dYawAlignInto(deltaHub = 0.5, nIter = 6, magThresh = 0.25, nAct >= 8, m >= 25)`, outputting `roomYaw = wrapRad(angle - comp[CHEST])` and `roomInfo = solution[1]`.
   - **Secondary `[0.25, 0.90] Hz` CoM band (`measureNeck(true)`):** Consumes `OTPE`'s causal `LP4(0.90 Hz) + HP2(0.25 Hz)` outputs (`COM_WARMUP_S = 2.0 s`, no body-local EMA). Requires `m >= 75` (`3 s`), `powerA >= m * 0.15^2`, `powerB >= m * 0.12^2`, `huber2dYawAlignInto(deltaHub = 0.15, nIter = 6, magThresh = 0.10)`, `info >= 80.0`, and correlation `r >= 0.92`.
     - *Corroboration (`roomInfo >= 90.0 && |d| <= 10 deg`):* `roomYaw = wrapRad(roomYaw + (2*info / (roomInfo + 2*info)) * d)`, `roomInfo = max(roomInfo, 2.0 * info)` (uses `max`, not sum, because both bands share the same physical sensors).
     - *Solo fallback (`roomInfo < 90.0 && r >= 0.95 && info >= 120.0`):* `roomYaw = wrapRad(angle - comp[CHEST])`, `roomInfo = 2.0 * info`.
   - **`C^1` head-roll `rho` attenuation in `BackgroundStraps.kt:584-614` (sibling background smoother):**
     ```text
     speed = max(0.03, sqrt(distance / n))
     rho   = 0.03 * (sqrt(headRate / n) + sqrt(chestRate / n)) / speed
     extra = 2.0 * com.info / (1.0 + (rho / 0.15)^2)
     rotational    = 5.0 * (rho / 0.20)^3
     translational = 4.0 * (0.10 * (1.0 + 2.0 * gaze / n) / speed)^2
     info_eff = 1.0 / (1.0 / info + confidence^2 * (rotational^2 + translational^2) / 871.2)
     ```
     Gated on `com.info >= 15.0 && r >= 0.90` (solo fallback requires `r >= 0.94 && com.info >= 25.0 && rho < 0.18`), cutting `023041` `[1500..1720 s]` head-roll chest sawtooth p95 `-54.5%` (`4.56 -> 2.08 deg`).
3. **Inter-joint edges `E0..E5, E8` & Thigh-Frame Sagittal `eFwd` Shin Gate (`Svf4FastObserver.kt:296-305, 540-583`):**
   - For each edge `(p -> c)`, aligns child joint accel `a_c + K_c * u_c` to parent `a_p + K_p * u_p` via `huber2dYawAlignInto`, then subtracts `Event C` gauge compensation:
     ```text
     fit.delta[e] = wrapRad(angle - (comp[c] - comp[p]))
     ```
     In real `023041` knee telemetry (`knee_heading`, `[886.0, 897.5] s`), `L_TH` and `L_SH` drifted `15.51 deg` apart; 2D knee-acceleration alignment directly recovers `+17.72 deg`, lifting vector correlation `0.9011 -> 0.9453` and dropping residual RMS `0.585 -> 0.435 m/s^2`.
   - **Parent-thigh sagittal forward-swing share `eFwd` (`e in {4, 5}`):** `ring.forward` stores unit horizontal thigh-forward vectors `(-R[k,2], -R[k,8]) / len` for `L_TH(3)` and `R_TH(4)`. Over active samples (`px^2 + pz^2 + x^2 + z^2 > 0.25^2`), with Huber residual weight `w = 1 / max(0.5, ||a_c - a_p||)`, `a_sum = (px + x, pz + z)` is projected onto thigh forward (`f`) and lateral (`l`) axes:
     ```text
     eFwd = sum(w * f^2) / (sum(w * f^2) + sum(w * l^2))
     sagittal = smoothstep((eFwd - 0.10) / (0.26 - 0.10))
     rawInfo[e] = solution[1] * sagittal
     ```
     Rejects planted-foot lateral sway (`eFwd < 0.10`) while keeping straight walking at `sagittal = 1.0`.
4. **Pause-Clock Wall-Age Cap (`Svf4FastObserver.kt:41, 148-152, 202-220, 252-266, 641-663`):**
   - On non-reset `flush()` (tracking pause), `pauseShiftPending = true`; on resume, `resetNs += gapNs` and `pausedDuringCalNs += gapNs`, while `alignWallNs` stays pinned to wall time.
   - `canCalibrate(ref)` holds iff `!ref.fixed && elapsed <= 60.0 && wallElapsed <= 60.0 && pausedDuringCalS <= 10.0`.
   - `updateReference(ref)` requires `canCalibrate(ref) && elapsed >= 10.0` and refines edges with `rawInfo[e] >= 180.0` using `refine = ramp(35.0, 25.0, wallElapsed)` (`1.0` for `wallElapsed <= 25 s`, smoothly decaying to `0.0` at `35 s`), `gain = (old == 0) ? 1.0 : refine * min(1.0, rawInfo[e] / old)`.
   - Global edge correlation gate (`L680-693`) aborts if mean `r < 0.85`; per-edge admission (`L698-709`) requires `rawInfo[e] >= 180.0` (`MIN_EDGE_INFO`) and `r >= 0.70`, setting `fit.info[e] = 2 * info * baseline / (info + baseline)`, `agreement = 2 * (min(r, 0.999) - 0.5)`, and `fit.weight[e] = clamp(fit.info[e] / 500.0, 0.10, 3.0) * agreement^2`.

### 3.4 `BodyHeading.kt`: Exact 7-Node Tree + Torso-Triangle `S^1` Cauchy-IRLS Elimination

Contrast with retired `alpha/v1`: legacy `AutoHeadingRecovery` built and factored a dense `9x9` Cholesky matrix on every IRLS iteration with `TinyOri` temporal/orientation priors. Because the `alpha/v2` fast body graph has **one room anchor (`CHEST = 2`)**, **zero temporal priors**, **four free leg-tree edges (`E2..E5`)**, and **exactly one 3-edge cycle (`HIP(0) - WAIST(1) - CHEST(2)` via `E0, E1, E8`)**, `BodyHeading.solve(chestRad, chestInfo, scale)` (`BodyHeading.kt:47-111`, invoked via `fit.solve(...)` at `Svf4FastObserver.kt:711-712`) eliminates the entire graph algebraically in `112 L` (matching full iterative `7x7` circular Cauchy-IRLS to `4.459e-07 deg` across 500 random graphs):

1. **Anchor & validity (`L50-57`):** If `!chestRad.isFinite() || !(chestInfo > 0.0)`, return `connected = 0`. Otherwise fix `yaw[2] = wrapRad(chestRad)` and zero any invalid edge weight.
2. **Widest-path torso initialization (`L60-68`):**
   - Inherit `HIP(0)` directly from `CHEST(2)` via `E8` (`sign = -1`) and `WAIST(1)` via `E1` (`sign = -1`).
   - If `weight[0] > 0.0`, compare `direct = min(info[8], chestInfo)` vs. `waist = min(info[1], chestInfo)`. If `min(waist, info[0]) > direct`, re-inherit `HIP` via `WAIST`; if `min(direct, info[0]) > waist`, re-inherit `WAIST` via `HIP` (direct wins ties).
3. **Closed-form Cauchy-IRLS 3-edge torso loop (`closeLoop(scale)`, `L86-111`):** When `direct > 0 && waist > 0`, iterate up to `8` times (`scale = 6.0 deg` in rad):
   ```text
   r_e = wrapRad(yaw[child[e]] - yaw[parent[e]] - delta[e])
   v_e = (1.0 + (r_e / scale)^2) / weight[e]       (e in {0, 1, 8})
   flow = (r_0 + r_1 - r_8) / (v_0 + v_1 + v_8)
   hipStep   = clamp(r_8 + flow * v_8, -0.35, 0.35)
   waistStep = clamp(r_1 - flow * v_1, -0.35, 0.35)
   yaw[0] <- wrapRad(yaw[0] + hipStep)
   yaw[1] <- wrapRad(yaw[1] + waistStep)
   stop when max(|hipStep|, |waistStep|) < 1e-7
   ```
   On exit, overwrite `weight[0, 1, 8] = 1.0 / v_e` so downstream temporal consumers (`HeadingActuator.blendBody`, which solves a `7x7` Woodbury + SPD Cholesky system over slots `0..6`) receive exact Cauchy-reweighted torso precisions.
4. **Exact free leg propagation (`L71-74`):** Because `E2..E5` form leaf branches with no prior pulling them away from the measurements, `yaw[child[e]] = wrapRad(yaw[parent[e]] + delta[e])` satisfies every connected leg edge with zero residual; disconnected edges have `weight[e] = 0.0`.

### 3.5 Smooth Strap Weights, `V3` Torso Support, `nodeGain` & Unified Zero-Evidence Hold

1. **`V3` Torso-Loop Support (`Svf4FastObserver.kt:43-56, 719-729`; `BodyHeading.kt:24-38`):**
   ```text
   closureRad       = wrapRad(delta[0] + delta[1] - delta[8])
   agreementSupport = ramp(0.85, 0.95, min(agree[8], agree[0], agree[1])) / (1.0 + (closureRad / 6 deg)^2)
   yawInfo          = min(roomInfo, min(edgeInfo(8), min(edgeInfo(0), edgeInfo(1))))
   torsoSupport     = agreementSupport * ramp(180.0, 281.25, yawInfo)
   ```
   Inside `BodyHeading.strapWeights(strength, hasWaist, out, torsoSupport)`:
   ```text
   strap(x) = smoothstep((x - 3.0) / (12.0 - 3.0))
   hip      = hasWaist ? max(strength[8], min(strength[0], strength[1])) : strength[8]
   waist    = hasWaist ? max(strength[1], min(strength[8], strength[0])) : 0.0
   loop     = (hasWaist && torsoSupport > 0) ? torsoSupport * smoothstep(min(strength[8], strength[0], strength[1]) / 1.5) : 0.0
   out[2]   = 1.0
   out[0]   = max(strap(hip), loop)
   out[1]   = max(strap(waist), loop)
   out[k]   = min(out[parent[k - 1]], strap(strength[k - 1]))    for k in 3..6
   ```
   `HeadingActuator.blendBody()` (`HeadingActuator.kt:748`) calls `BodyHeading.strapWeights(strength, hasWaist, strapWeight)` with `torsoSupport = 0.0` (`V3` decoupling).
2. **Per-Node Gain & `HIP(0)` vs. `CHEST(2)` Indexing (`Svf4FastObserver.kt:62-76, 730-756`):**
   - Path info propagation: `hip = max(direct, viaWaist) + 0.5 * min(direct, viaWaist)`, `waist = (edgeInfo(1) > 0) ? edgeInfo(1) : min(edgeInfo(0), direct)`, `chest = roomInfo`, `leg[k] = min(pathInfo[parent], edgeInfo)`. `HIP(0)` is strictly indexed on its own path info (`hip`), never conflated with `CHEST(2)` room info (`roomInfo`).
   - `nodeGain(slot, local, roomInfo, strap)`: torso anchors `0, 2` use `minLocal = 135.0`, `infoScale = 1.45` (smooth knee `0 -> 0.80` over `[135.0, 180.0]`, linear above `180.0` up to `281.25`); `1, 3..6` use `minLocal = 180.0`, `infoScale = 1.0`. Capped by `absoluteCap = ramp(90.0, 281.25 / infoScale, min(roomInfo, local))`, then multiplied by `strap`.
3. **Unified Hold-on-Zero-Evidence (`Svf4FastObserver.kt:757-766`, `HeadingActuator.kt:75-87, 709-726`):**
   - `out.unwind[k]` and `out.boost[k]` are non-zero **only** when `ref.locked && straps[k] >= 1.0` (plus `straps[0] >= 1.0` for `CHEST` unwind).
   - Unaccepted or zero-evidence slots retain `onlineTarget[k] = online[k]`, and `fastTarget` holds `hold` whenever `support <= 0.0` or a zero-reducing move has `support * unwind <= 0.0`. For downstream gaze and arm chest-loss checks, `HeadingActuator.stepHeading` (`HeadingActuator.kt:964-972, 997`) calls `yawGaugeLedger.copyOmYawCompRad(compensation)` and evaluates `wrapDeg(r.psiBgDeg[2] - compensation[2] * RAD_TO_DEG)` directly for `credible`, `displayGlance`, and `shoulderReady` (`YawGaugeLedger.effectiveEstimatorYawRad` is a unit-tested ledger helper rather than the live caller).

---

## 4. Constants & Equations Table

Base code path for table below: `server/core/src/main/java/dev/slimevr/tracking/processor/ik/` (except `TrackerResetsHandler.kt` in `.../tracking/trackers/`).

| Symbol / Constant | Value | Code (`file:line` @ `ebd6b198b`) | Physical Reason / Bug Prevented | Provenance Report |
|---|---|---|---|---|
| `FC_HZ` / `FTZ_THRESH` | `3.0 Hz` / `1e-20` | `FrontEndSignalBus.kt:22-24`; `DspFilters.kt:68, 221-250` | Rejects `~6 Hz` soft-tissue strap wobble without `64 Hz` phase aliasing; FTZ stops `7.3x` x86 subnormal stall | [SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](../../results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md) |
| `pNeck` / `MAX_W_HMD_DEG_S` | `0.10 m` / `0.10 m`, `<= 180.0 deg/s` | `FrontEndSignalBus.kt:31, 40-42, 284-286, 304-325` | Eliminates `+8.0 deg` head-rotation translation arc; cuts chest heading noise `3.6x` | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| `COM_LP_FC_HZ` / `COM_HP_FC_HZ` / `COM_WARMUP_S` | `0.90 Hz` / `0.25 Hz` / `2.0 s` | `OnlineTrackerPositionEstimator.kt:68-73, 1718-1799` | Low-freq `HMD p_neck <-> CHEST` CoM cue (`LP4+HP2`, no body-local EMA -> zero curved-walk centripetal bleed) | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| CoM corroboration / solo gates | `info >= 80 / 120`, `r >= 0.92 / 0.95`, `\|d\| <= 10 deg`, `max(room, 2*info)` | `Svf4FastObserver.kt:616-638` | Prevents double-counting shared sensors while rescuing slow sway/walks where `3 Hz` band is quiet | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| CoM head-roll `rho` attenuation | `rho = 0.03*(wH+wC)/spd`, `1/(1+(rho/0.15)^2)`, `5*(rho/0.20)^3` | `BackgroundStraps.kt:584-614` | Stops anti-phase chest sawtooth (`-54.5%` p95 on `023041`) caused by stiff-stick head-roll leverage in `BgRef` | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| Sagittal shin `eFwd` ramp | `smoothstep(0.10, 0.26, fwd/(fwd+lat))` | `Svf4FastObserver.kt:296-305, 571-581` | Rejects planted-foot lateral sway without starving straight walking (`+13.8 deg` iso regression on `234658`) | [023041_HEADING_AND_STILLNESS_AUDIT_20261130.md](../../results/research/023041_HEADING_AND_STILLNESS_AUDIT_20261130.md) |
| `PERIOD_NS` / `WINDOW` / `CAP` | `40 ms` (`25 Hz`) / `750` (`30 s`) / `766` | `Svf4FastObserver.kt:27-33, 116-137` | `16`-slot overwrite guard for lock-free worker copy; all arrays `< 512 KiB` G1GC humongous threshold | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| `CAL_WINDOW_MAX_S` / `MAX_CAL_PAUSE_S` | `60.0 s` wall / `10.0 s` pause (`refine 35 -> 25 s`) | `HeadingActuator.kt:55`; `Svf4FastObserver.kt:41, 641-663` | Stops `501 s` pauses (`134932`) from baking `+10.13 deg` drift as calibrated zero (`R_TH 10.37 -> 9.24 deg`) | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| `MIN_ROOM_INFO` / `MIN_TORSO_INFO` / `MIN_EDGE_INFO` / `FULL_EDGE_INFO` | `90.0` / `135.0` / `180.0` / `281.25` (`TORSO_INFO_SCALE = 1.45`) | `Svf4FastObserver.kt:35-40, 62-76, 698-709` | Aligns limb/torso `svfConf` ramps to edge admission; keeps `HIP(0)` indexed on own path info (`234953` fix) | [TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md](../../results/research/TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md) |
| `V3` torso loop & `blendBody` decoupling | `ramp(0.0, 1.5, minEig)` * `ramp(180, 281.25, yawInfo)`; `blendBody` `torsoSupport = 0.0` | `BodyHeading.kt:16, 24-36`; `Svf4FastObserver.kt:43-56, 719-729`; `HeadingActuator.kt:748` | Boosts fast torso triangle without leaking into `BgRef` `7x7` fusion (`7W/0L` Normal Pareto win; fixes `234953`) | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| `BodyHeading.closeLoop` Cauchy IRLS | `scale = 6.0 deg`, `8` iters, step `+-0.35 rad`, tol `1e-7` | `BodyHeading.kt:86-111`; `Svf4FastObserver.kt:711-712` | Exact algebraic 2-node torso loop (`4.459e-07 deg` vs iterative IRLS) replacing dense `9x9` Cholesky | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| `MIN_STRAP_EIG` / `GREEN_MIN_EIG_BG` | `smoothstep(3.0, 12.0, node_me)` | `BodyHeading.kt:15, 38`; `BackgroundReferenceEstimator.kt:23` | Replaces hard `12.0` strap cliff with smooth `BgRef` strap-confidence fusion (`6T user1` + `39/39` `9T` win) | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| `MIN_EDGE_K_FROB` / Torso SNR | Legs `>= 4.0`; torso `kMin >= 0.85`, `kMax in [1.2, 2.8]^2` | `OnlineTrackerPositionEstimator.kt:80-84, 1856-1872` | Unlocks gentle walking torso edges without locking on quiet standing noise | [TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md](../../results/research/TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md) |
| `Cauchy-4` residual scale `d_e` | `max(0.30, 0.85*L_edge) + 0.25*\|\|y\|\|`, `1/(1+(r/d)^4)` | `OnlineTrackerPositionEstimator.kt:85-87, 1912-1917` | Rejects in-place strap pokes (`\|\|y\|\| ~ 0`) without `Cauchy-2` `-11.4 cm` leak | [AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md](../../results/research/AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md) |
| Quiet BCLS & spectral lock | `kFrob < 0.8`, `>= 2 s`, `0.045*I`, `meRaw > 2*meBias`, floor `0.35`, torso `16/22/80`, legs `40.0`, stab `< 8 mm / 9.5 s` | `OnlineTrackerPositionEstimator.kt:91-103, 2176-2313, 2548-2690` | Removes EIV attenuation bias on slow torso motion while keeping quiet stands at `0/8` | [TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md](../../results/research/TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md) |
| `E0_NON_UPRIGHT_WEIGHT` | `0.25x` (`rHipY>=0.40, rWaistY>=0.35, rChY>=0.50`) | `OnlineTrackerPositionEstimator.kt:75, 1686-1694, 1805-1823` | Cuts `065729` `E0` lock time `-123.5 s` while deferring `1 Hz` solves/BCLS until upright | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| `EB_VER` & 2-bout slip thresholds | Verify: `3 s`, `eig>=12`, `relRms<=0.95`, `du<=6.5 cm` (`5.5` if `>0.65`); Slip: `2` bouts `>=10 s`, `du>9 cm` or `(>0.65 && >6.5 cm)` | `OnlineTrackerPositionEstimator.kt:104-120, 2095-2096, 2315-2403` | Verifies warm priors without wiping; yaw-aligned bouts give `0` false slips under `+-45 deg` drift and cap re-learn seed at `minEig <= 12.0` | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| Full `R_right` & `MOUNT_ROT_INVALIDATE_DEG` | `0.5..75.0 deg` FP64 `R_right`, cold-boot unmounted mask | `TrackerResetsHandler.kt:437-510`; `OnlineTrackerPositionEstimator.kt:1290-1356` | Stops `gyroFix` room-turn leak (`< 1e-11 m`) and eliminates Day-2 cold-boot wipes (`0/160`) | [AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md](../../results/research/AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md) |
| `STRAP_GAMMA_OVERWRITE_THRESH` & `autocalVerifiedMask` | `gamE < 0.65` reuse; `VERIFIED_PRIOR`/`CONVERGED_SOLVE` bypass `EB_VER` | `ContinuousMountingCalibrator.kt:308-356`; `OnlineTrackerPositionEstimator.kt:1061-1162, 1421-1431` | Stops ski-pose Auto-Mount bone-center collapse and cuts post-Auto-Mount `BgRef` lockout `60 -> 0 s` | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| Anisotropic leg Gram cap | `maxDiag(gBg * bgScale) <= 0.5 * eigLv` (`eigLv >= 40`, `e in 2..5`) | `OnlineTrackerPositionEstimator.kt:2987-2996` | Stops `10-20x` anisotropic `BgRef` axial-Y Grams from overpowering GREEN legs (`0` strap regressions) | [BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md](../../results/research/BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md) |
| Wave 4B `M4a` re-anchor | `>= 300 - 0.05 s` disjoint, `>= 5.0 cm`, `cos >= 0.70` (`E0..E5`) | `OnlineTrackerPositionEstimator.kt:121-125, 2843-2945` | Re-anchors persistent multi-minute strap creep without touching `E6/E7/E8` or tripping on transient noise | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| `YawGaugeLedger.EPS_RAD` & seqlock | `1e-5 rad`, even/odd `@Volatile seq` | `YawGaugeLedger.kt:15, 21, 53-140` | Tear-free, `0 B` single-authority `om_yaw_comp` subtraction eliminating `2x` post-reset mount double-count | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |

---

## 5. Edge Cases, Failure Modes & Verified Invariants

1. **Strap-revision race between `OTPE` and `Svf4FastObserver` (`Result.revision`):** If a strap slips, loses GREEN, or enters `EB_VER` while the background worker is solving an in-flight `30 s` window, `observeStrapState(otpe)` bumps `invalidStrapRevision = max(invalidStrapRevision, otpe.headingRevision)` (`Svf4FastObserver.kt:223-247`), and `take(now, otpe)` discards any result with `revision < invalidStrapRevision` or age outside `0..3.5 s`.
2. **Stale/duplicate wireless packets & RF dropouts:** `Svf4FastObserver.sample()` deduplicates strictly on `slotSampleNs > seen[k]` and `hmdSampleNs > seen[9]` so `50-90 Hz` IMUs polled at `200 Hz` contribute at most once per physical packet. Chest accelerations exceeding `3.2 m/s^2` norm or `2.8 m/s^2` vertical (jumps, impacts, desk drops) zero the entire sample mask.
3. **Partial topologies (`< 6T / 6T / 7T / 9T`) & polarity confirmation:**
   - Below `6T`, SHARK defers to stock `StayAligned`.
   - In `6T`, `WAIST` is absent (`hasWaist = false`), `E8` (`HIP <-> CHEST`) becomes the sole active torso edge, and `BodyHeading.strapWeights` sets `out[1] = 0.0` while computing `hip = strength[8]`.
   - When `TrackerAccelPolarityMonitor` confirms a protocol `< 22` `Rz180` extension IMU, `OTPE.resetEdgesTouchingSlot(slot, preservePrior = true)` preserves warm straps into `EB_VER` (while keeping `isTorsoLegAllGreen() = false` until verified), whereas physical role swaps pass `preservePrior = false` so moved trackers never inherit another limb's strap offset.
4. **Reset-tier & pause invariants:**
   - Pure manual `MOUNTING_ONLY` resets (`yawResetIncluded = false`) preserve world yaw and block `< 60 s` calibration windows from baking active drift into `ref.relative[e]`.
   - Tracking pauses flush the fast-observer ring and advance `pausedDuringCalNs`; any pause exceeding `10.0 s` cumulative or `60.0 s` total wall age permanently closes `canCalibrate(ref)`.
   - `onYawReset()` in `YawGaugeLedger` latches `omYawCompRad[s] = mHatRad[s]` only when `!calibratedMode`, immediately informing both `Svf4FastObserver` and `BackgroundBody` to subtract `omYawCompRad`.
5. **Known open physical boundary (`uChHat` pre-lock pole-spin absorption):** Because `OTPE.accumulateChestHeadGram` (`L1921-1950`) is unweighted (no `Cauchy-4` or high-G gate), sustained fast upright orbital/pole spins *before* `sessionLockedGreen == true` can bias `uChHat` by `9.4-20.7 cm` (`TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md`); once `sessionLockedGreen` locks, `uChHat` freezes (`!allLockedNow`) and is immune. Likewise, clamping pelvis play to `<= 10 cm` on a rigid VR harness treadmill starves `HIP`-adjacent edges (`-65..-82%` `edge_ok`, `-70.8%` CoM), whereas realistic `<= 30 cm` play preserves `32/32 GREEN` and near-room-scale accuracy.
6. **Verified `alpha/v2 @ ebd6b198b` invariants:** `0 B/tick` pose-thread ingest, `0` hot-path `Ref$*` closure boxes, all methods `< 7,000 B` architecture budget / `8,000 B` C2 limit (max `4,043 B`), `0` non-G1-humongous arrays (`< 512 KiB`), `12.471 / 13.920 us/tick` 50k soak, `41`-capture Normal MAE `8.6006 -> 7.0879 deg` (`73W/5L`) and `Eq0` `2.3534 -> 2.1651 deg` (`6W/5L`).

---

## 6. Key Discarded `NO-GO` Alternatives & Physical Walls

| Discarded Alternative / Physical Wall | Quantitative Failure / Governing Mechanism | Provenance Report |
|---|---|---|
| **Hard 3-DOF torso/spine observability wall (Physical Wall)** | Zero instantaneous rotational equality constraints exist across `HIP -> WAIST -> CHEST`; dead-still postures (`0.02-0.07 m/s^2`), diagonal leans vs. mounting twist, and pure vertical-axis turns (`w \|\| g`) remain unobservable without an external translational anchor (`232252` `+1.905 deg` static seated waist after `TinyOri` retirement) | [KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md](../../results/research/KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md) |
| **`TinyOri` neural orientation network & dense `9x9` Cholesky (Retired)** | Orientation-only cues hit a `~3-4 deg` relative (`4-7 deg` room) observability floor from stance asymmetry and duck-foot toe-out (up to `-29 deg`); ablating `TinyOri` beat baseline across the full corpus (`-2.513 MiB`, `3T -> 2T`, `-89.7%` zero-bleed frames) | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md), [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| **Continuous post-GREEN `OTPE` `u_hat` adaptation (`Stage 3B`, `NO-GO`)** | Tested `44` candidates across `27/27` Spark captures; frozen-when-GREEN `C00` (`19.347`) beat best continuous `C35` (`20.605`, `kpi4_e_strap_p95 7.555 -> 9.006 cm`) due to `20-30 mm` soft-tissue wobble SNR floor and `(u_p, dtheta_e)` co-rotation (`up to 13.70 cm` on `072652`) | [STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md](../../results/research/STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md) |
| **2D circular isotropy on shins (`NO-GO`)** | Starved straight-line walking (`+13.8 deg` regression on `234658`); replaced by body-local sagittal forward-swing share `eFwd` (`[0.10, 0.26]`) | [023041_HEADING_AND_STILLNESS_AUDIT_20261130.md](../../results/research/023041_HEADING_AND_STILLNESS_AUDIT_20261130.md) |
| **Active-wear floor-grounded shin ZARU (`NO-GO`)** | Real standing/kneeling knee shuffles (`~6 deg`, `1..15 deg/10s`) and pivots (`~90 deg`) bury `0.1..0.4 deg/10s` gyro drift `8-50x`, worsening `023041 R_SH` `-114..-144%` and flipping sign between kneels | [023041_HEADING_AND_STILLNESS_AUDIT_20261130.md](../../results/research/023041_HEADING_AND_STILLNESS_AUDIT_20261130.md) |
| **Functional gyroscopic knee-hinge axis `w_th x w_sh` (`Track C`, `NO-GO`)** | `n = 0` valid frames across all 9 corpus squats (near-vertical shins); `6.93 deg` MAE / `20.15 deg` max sham bias on standing knee raises vs. `3.97 / 7.86 deg` `SVF4` from soft-tissue twist and screw-home | [KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md](../../results/research/KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md) |
| **Unguarded `> 0.0` torso bonus in `HeadingActuator.blendBody` (`NO-GO`)** | Leaking fast torso-loop bonus into `7x7` background fusion regressed `234953 WAIST +0.207 deg` and narrowed `085001` margin to `0.008 deg`; decoupled in `V3` (`torsoSupport = 0.0`) | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| **`< 1 Hz` `HMD <-> HIP`/`THIGHS` CoM accel & body-local EMA (`NO-GO`)** | Thighs hit `+-30..85 deg` stride bias; `HIP` hit `-175 deg` inverted-pendulum sway and `+3.4..+8.2 deg` straight-walk bias; body-local EMA bled curved-walk centripetal accel | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| **Pre-GREEN `tau = 90 s` decay, `Cauchy-2`, `\|\|y_pred\|\|` scale, unaligned slip (`NO-GO`)** | `tau = 90 s` starved `E0/E1` (`6/8 GREEN`); `Cauchy-2` leaked `-11.4 cm` on pokes; `\|\|y_pred\|\|` hid in-place pokes; unaligned slip wiped `234658` under `+-45 deg` drift (`-42.5 deg` overshoot) | [AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md](../../results/research/AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md) |
| **HMD walking-velocity alignment, ZUPT, & pure planar ski strap lock (`NO-GO`)** | VR gamers step sideways/backward (`33-72 deg` MAE, `142 deg` spikes); single-stance ZUPT pulled `3.96 deg` from `2-6 cm` sock glide; planar ski squats leave lateral `u_x` in the exact kinematic nullspace (`0/8` straps locked) | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |

---

## 7. Cross-Links

- **Architecture Hub & Physics Guide:** [System Architecture Overview](../README.md) | [Human Physics Guide](../HUMAN_PHYSICS_GUIDE.md) | [Automated Code Map](../../CODE_MAP.md)
- **Sibling Design Chapters:**
  - Chapter 01: [Front-End Signal Bus & Hardware Chaos Guards](01_frontend_and_guards.md)
  - Chapter 02 (this document): [Fast Observers, 3D Strap Learning (`OTPE`) & `YawGaugeLedger`](02_fast_observers_and_straps.md)
  - Chapter 03: [Seated/Lying 3D PCB Drift & Coupled Online Mounting](03_seated_drift_and_online_mounting.md)
  - Chapter 04: [Background Reference Estimator (`50 Hz / 5-min`), `CooperativePacer` & Live Per-Arm Circular HMM](04_background_reference_and_arms.md)
  - Chapter 05: [Heading Actuator, Reset Tiers, Rigid 3D Cosserat Spine (`M2c`) & Seated Lower-Body](05_actuator_spine_and_skeleton_output.md)
  - Chapter 06: [Unified Calibration, Live Swap, Session Shift & Phase 2 Roadmap](06_calibration_swaps_and_phase2_roadmap.md)
- **Foundational Attribution & History:** [References](../../references/REFERENCES.md) (notably Seel, Schauer & Raisch 2012/2014; Kok, Hol & Schon 2014/2017; Olsson & Halvorsen 2017; Stoica & Soderstrom 1982; Dellaert & Kaess 2017) | [Lessons Learned](../../LESSONS_LEARNED.md) | [Development Story](../../DEVELOPMENT_STORY.md)
