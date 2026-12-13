# Chapter 4: Background Reference Estimator, 2-Channel Arm HMM & Flat-Load Pacing (`alpha/v2`)

> **Target Codebase:** `SlimeVR-Server` (`origin/alpha/v2 @ ebd6b198b`, tag `v21.1.2-shark-alpha-v2`)
> **Primary Modules:** `BackgroundReferenceEstimator.kt` (`664 L`), `BackgroundSamples.kt` (`478 L`), `BackgroundFilter.kt` (`277 L`), `BackgroundWindow.kt` (`519 L`), `BackgroundStraps.kt` (`665 L`), `BackgroundBody.kt` (`683 L`), `BackgroundArms.kt` (`1,272 L`), `ShoulderMount.kt` (`302 L`), `ArmHeading.kt` (`286 L`), `ArmAcquisitionGuard.kt` (`155 L`), `CooperativePacer.kt` (`344 L`), `IkThreadSchedulerHook.kt` (`47 L`), `platform/windows/WindowsThreadScheduler.kt` (`604 L`), `platform/linux/LinuxThreadScheduler.kt` (`177 L`)
> **Cross-Links:** [Architecture Index](../README.md) | [Human Physics Guide](../HUMAN_PHYSICS_GUIDE.md) | [Ch 1: Front-End & Guards](01_frontend_and_guards.md) | [Ch 2: Fast Observers & Straps](02_fast_observers_and_straps.md) | [Ch 3: Seated Drift & Online Mounting](03_seated_drift_and_online_mounting.md) | [Ch 5: Actuator, Spine & Skeleton Output](05_actuator_spine_and_skeleton_output.md) | [Ch 6: Calibration, Swaps & Phase 2 Roadmap](06_calibration_swaps_and_phase2_roadmap.md) | [Code Map](../../CODE_MAP.md)

---

## 1. Architecture Role & Layer Boundaries

A causal real-time filter (`Svf4FastObserver`) can only infer heading from the past and must wait for immediate excitation after every quiet stretch, glance, or sit-down. The **Background Reference Estimator (`BgRef`)** brings non-causal zero-phase fixed-interval smoothing directly into live VR sessions: it continuously slides a `300.0 s` (`5-min`) `50 Hz` ring buffer every `15.0 s`, looking symmetrically before and after quiet stretches to bridge body heading (`slots 0..6`), refine 3D strap lever arms (`edges 0..8`), and solve live per-arm heading (`slots 7..8`) via a 2-channel 6-DoF VR controller circular Hidden Markov Model (HMM).

In the `alpha/v2` clean-room rewrite ([ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md)), the monolithic `v1` `BackgroundReferenceEstimator.kt` (`13,432` LOC) was decomposed into seven focused `Background*.kt` modules totaling **`4,558` LOC (`-66.1%`)**, supported by three dedicated arm-geometry companions (`ShoulderMount.kt`, `ArmHeading.kt`, `ArmAcquisitionGuard.kt`) and the shared algebraic torso solver (`BodyHeading.kt`) and DSP kernels (`DspFilters.kt`):

```text
Live 200 Hz Pose Thread (@VRServerThread)
  |
  |  ingestFromSkeleton() [0 B/tick, 12 Hz AA -> 50 Hz ring, short @Synchronized]
  v
+------------------------------------------------------------------------------+
| BackgroundReferenceEstimator.kt (664 L)                                      |
|  - Lifecycle, reset routing, epoch / armEpochLeft / armEpochRight            |
|  - Lazy BgWindow arena (0 B disabled/<6T; 5.9526 <= 6.0 MiB active)          |
|  - Dedicated daemon "BackgroundRef-Worker" (Thread.MIN_PRIORITY)             |
|    paced by CooperativePacer (0.35 ms / 12 ms) on EcoQoS / SCHED_IDLE        |
+------------------------------------------------------------------------------+
         | takeWindow() (short @Synchronized)                ^ commit()
         v                                                   | (short @Synchronized)
+------------------------------------------------------------------------------+
| BgWindow (BackgroundWindow.kt, 519 L) - Off-Pose-Thread Non-Causal Pipeline  |
|  1. BackgroundSamples.kt (478 L): 50 Hz ring, 12 Hz AA, G1 freeze, gauges    |
|  2. BackgroundFilter.kt  (277 L): sub-seg precomputed 4.2 Hz zpSVF4, CoM BP  |
|  3. BackgroundStraps.kt  (665 L): 2-pass 6x6 straps, HMD p_neck+CoM, cal.yaw |
|  4. BackgroundBody.kt    (683 L): BodyHeading spatial + 7x7 temporal + z_fb  |
|  5. BackgroundArms.kt  (1,272 L): ShoulderMount (302 L) + Ch1 sphere +       |
|                                   Ch2 plane + V_SCH25_SCL + V2_MIRAGE +      |
|                                   ArmHeading (286 L) + ArmAcquisitionGuard   |
+------------------------------------------------------------------------------+
         | Lock-free @Volatile double-buffered BackgroundReferenceResult
         v
+------------------------------------+  +--------------------------------------+
| HeadingActuator.kt (Ch 5)          |  | OnlineTrackerPositionEstimator.kt    |
|  - lsPub7x7 (7x7 body info)        |  |  - minEigBg / slipCleanBg / gBg      |
|  - armDiagPrec[2] (1D arm HMM)     |  |  - windowStrapClean[0..5]            |
+------------------------------------+  +--------------------------------------+
```

### Strict Layer Boundaries
- **Strictly upstream-read-only:** Consumes strictly pre-heading, unfiltered `FrontEndSignalBus` / `Tracker.getPhysicsRotation()` orientations and world accelerations, frozen online strap snapshots (`beforeBackgroundIngest()`), `YawGaugeLedger` `om_yaw_comp` values, and 6-DoF VR controller positions. Never mutates `Tracker` or `HumanSkeleton` bones.
- **Strictly decoupled from causal downstream observers:** Causal consumers (`OnlineMountingEstimator`, `SeatedLyingDriftEstimator`, gaze checks) NEVER read `BgRef` outputs directly; `BgRef` publishes exclusively to `HeadingActuator` (via `@Volatile latest`) and `OnlineTrackerPositionEstimator` (via `acceptBackgroundResult`).
- **Retired `v1` components absent in `alpha/v2`:** Legacy `BackgroundReferenceMounting`, dense `9x9` spatial IRLS (`lsPub9x9`), `TinyOri`, `K9` (`HighDisturbanceTrackerFilter`), and `OpticalArmAnchor` repeat-pose deltas are retired.

---

## 2. Inputs, Outputs, State Contracts & Concurrency / Memory Model

### 2.1 Inputs & Outputs
- **Pose-thread inputs (`ingestFromSkeleton`, `BackgroundReferenceEstimator.kt:478-514`):**
  - `FrontEndSignalBus` (`rAdjLatest[0..8]`, `rHmd`, `pHmd`, `worldAccel[0..6]`, freshness & polarity trust masks), `PostureAndStandingState`, `HumanSkeleton` (topology & 6-DoF controllers), `OnlineTrackerPositionEstimator` frozen online strap snapshot (`WK_SNAP_FROZEN_ONLINE_U` equivalent via `setFrozenOnlineStraps`), `YawGaugeLedger` 7-slot `om_yaw_comp`, `OnlineMountingEstimator.supportedChestMountRad`, and displayed arm state (`setAppliedArmState(applied[7], applied[8], arms[0].acquired, arms[1].acquired)`).
  - Returns `false` immediately when disabled, `< 6T`, `pausedTracking`, `pausedCalibration`, `stabilizing`, or `offHead` (`L484-499`).
- **Lock-free published output (`BackgroundReferenceResult`, `4,623 B` per buffer, double-buffered in `BgWindow.first` / `second`):**
  - Body (`slots 0..6`): `psiBgDeg[0..6]`, `sigmaBgDeg[0..6]`, `obsState[0..6]` (`OBS_UNOBSERVABLE = 0`, `OBS_BRIDGED = 1`, `OBS_OBSERVED = 2`, `BackgroundReferenceEstimator.kt:20-22`), dense symmetric `lsPub7x7` (`49` doubles, body information matrix at `tPubSec = tSolveSec - nominalLagS`), `tSolveSec`, `windowEndTSec`, `solveSeq`, `valid`.
  - Straps (`edges 0..8`): `minEigBg[0..8]`, `hasRhsBg[0..8]`, `slipCleanBg[0..8]`, `gBg`/`rhsBg` (6x6 normal equations), `windowStrapClean[0..5]`.
  - Arms (`sides 0..1` for `L_UA=7`, `R_UA=8`): `psiBgDeg[7..8]`, `sigmaBgDeg[7..8]`, `obsState[7..8]`, `armDiagPrec[0..1]`, `armCtrlDeffM[0..1]`, `armCtrlSigmaDeg[0..1]`, `armEvidenceSec[0..1]`, `armCtrlActiveMask`, `armGuardHeldMask`, `hasLeftArm`, `hasRightArm`, `mountObserved`.

### 2.2 Lazy Primitive Arena Memory Contract (`5.9526 MiB <= 6.0 MiB`)
Provenance: [BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md](../../results/research/BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md), [SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](../../results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md), [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md).

- **Hard ceiling:** `MAX_ARENA_BYTES = 6_291_456L` (`6.000000 MiB`, tightened from `6.50 MiB` in `v1`; `BackgroundReferenceEstimator.kt:24`).
- **`0 B` when disabled or `< 6T`:** `totalAllocatedBytes()` (`L233-242`) returns `0L` whenever `arena == null`. `ingestFromSkeleton` checks all 6 mandatory slots (`k in 0..6, k != 1`: `HIP, CHEST, L_TH, R_TH, L_SH, R_SH`); if any is absent or `setEnabledState(false)` is called, `releaseBuffers()` sets `arena = null` (`L462-466, L488-493`).
- **`0 B/tick` ingest & `0 B/slice` solve:** All ring buffers, filter scratch, normal-equation Grams, HMM tables, and double-buffered results allocate once when `BgWindow(epoch)` is constructed (`L501`). Verified at strictly `0 B` across `24/24` `Warm 2` runs (`7.836 s` Spark / `11.707 s` Windows).
- **G1GC `-Xmx128M` humongous safety (every array `< 512 KiB`):** Under stock SlimeVR Electron's `-Xmx128M` heap cap, G1GC uses `1 MiB` regions and classifies any array `> 512 KiB` as a humongous allocation. The largest single backing array in `BgWindow` is `w.a` / `w.b` (`7,500 * 12 * 4 = 360,000 B = 351.56 KiB`), and each per-tracker `BgSamples` array (`q[k]`, `accel[k]`, `hand[s]`) is `16,384 * 3 * 4 = 196,608 B = 192.0 KiB` (`BackgroundSamples.kt:137`).
- **Zero `kotlin.jvm.internal.Ref$*` closure boxing:** All stateful monitor sections use `@Synchronized` member methods rather than capturing local mutable `var`s inside inline `synchronized(lock) { ... }` lambdas (`BackgroundReferenceEstimator.kt:527, 557, 620` are non-capturing). Enforced automatically by `tools/check_architecture.py` (`Ref$ = 0`).
- **Stage-multiplexed scratch views (`> 1.5 MiB` saved):** `w.signal`, `w.samples`, `w.a`, `w.b`, `w.indices`, and `filter.c` are time-multiplexed across non-overlapping stages (`BackgroundWindow.kt:167-171`, `BackgroundFilter.kt:62-66`, `BackgroundStraps.kt:217-218`, `ShoulderMount.kt:21`, `BackgroundArms.kt:166-167`, `ArmHeading.kt:123`) and never retained in `BgHistory` or `BackgroundReferenceResult`.

| Owner Component | Key Arrays / Shared Views | Exact Bytes | MiB |
|---|---|---:|---:|
| `BgSamples` (`ring`) | `q[10][49152]F`, `accel[7][49152]F`, `hand[2][49152]F`, `position[49152]F`, `t[16384]D`, `flags/gaugeId[16384]I`, `measured[16384]S`, `AntiAlias(4*70D)`, `gauges[8](16D)`, scratch | `4,232,544` | `4.0365` |
| `BgWindow` direct scratch | `a/b[90000]F`, `neck[22500]F`, `signal[17080]D` (`max(15256, 610*28, 48*180)`), `samples[52500]F` (`max(30000, 6*610*7, 7500*7)`), `status[15000]I`, `posture[15000]S`, `indices[7500]I`, `span[8]`, `events[8]`, `timeGrid[610]D`, `temp[256]D` | `1,293,776` | `1.2338` |
| `BackgroundFilter` | `c[15256]D`, `d[15256]D` (`x` borrows `w.signal`, `bandSamples` borrows `w.samples`) | `244,096` | `0.2328` |
| `BackgroundBody` | `heading/strength/smoothed/randomWalk[4270]D`, `quality[4270]F`, `root/rootInfo/rootWeight/scores/shift[610]D`, `observed/confident[610]I`, `motion/canBridge[610]B`, `BodyMath`, `BodyHeading`, `BodyEstimate` x4 | `188,848` | `0.1801` |
| `BackgroundArms` + sub-blocks | `ArmHeading` (`76,320 B`: `forward[48][180]D`, 5x`180D`; `scores` borrows `w.signal`), `ArmAcquisitionGuard` (`48,696 B`: `sample[48*120]I`, `scores[63*42]D`), `ShoulderMount` (`176 B`, borrows `w.a`/`w.b`), `support[2][7500]B`, `basis[1536]D`, `tmp/distances/beta/planeWeight[256]D`, `pureOut/fusedOut` | `165,256` | `0.1576` |
| `BackgroundStraps` | `run/data/leaving[9]` (`27` Grams), `normal` `Alignment(1536)` (borrows `filter.x`), `com` `Alignment(256)`, `from/to[610]I`, `fit/system` Grams, `JointResidual` | `82,140` | `0.0783` |
| `BgHistory` x2 (`prior`, `next`) | Each `10,144 B`: `straps[9]` (`3,024 B`), `body` (`448 B`), `arms[2]` (`6,096 B`), `calibration[8]` (`576 B`) | `20,288` | `0.0193` |
| `BackgroundReferenceResult` x2 | `first`, `second` (`4,623 B` each, lock-free double buffer) | `9,246` | `0.0088` |
| **Subtotal `BgWindow.allocatedBytes`** | (`BackgroundWindow.kt:184-207`) | **`6,236,194`** | **`5.9473`** |
| Estimator outer fields | `empty` result (`4,623 B`), `geometry` (`456 B`: `neckLever[3]D` + `nominal[9][6]D`), `applied[2]D + compensation[7]D + frozen[54]D` (`504 B`) | `5,583` | `0.0053` |
| **Steady-state `totalAllocatedBytes()`** | **`<= 6,291,456 B` (`49,679 B` headroom)** | **`6,241,777`** | **`5.9526`** |
| Transient `BgGeometry` swap | `+retainedGeometryBytes` (`+456 B` until next snapshot, `BackgroundWindow.kt:210`) | `6,242,233` | `5.9531` |

### 2.3 Threading, Lock Hierarchy & Lock-Free Overwrite Guard
- **Single-producer / single-consumer:** The live `200 Hz` pose thread calls `ingestFromSkeleton`; a single dedicated daemon `"BackgroundRef-Worker"` (`Thread.MIN_PRIORITY`, `isDaemon = true`, `BackgroundReferenceEstimator.kt:516-524`) executes solves.
- **No monitor held during compute or park (`L12-13, L612-625`):** `solveLock` serializes background/replay solves. Short `@Synchronized` (`this`) handoffs occur ONLY in `takeWindow` (`L590-610`), `commit` (`L628-663`), `ingestFromSkeleton` (`L478-514`), `retireArmAuthority` (`L342-358`), and lifecycle/reset setters.
- **Lock-free publication (`L217, L583-587`):** `@Volatile private var latest = empty` swaps between `BgWindow.first` and `BgWindow.second` inside `publish()`. Deterministic replay queues delayed publication via `dueNs` (`DEFAULT_REPLAY_LATENCY_S = 0.5 s`) and `advanceReplayPublish(nowNs)` (`L562-581`).
- **Dual-check producer-overtake guard (`BackgroundSamples.kt:154, 404`, `BackgroundWindow.kt:231, 237`):** `BgSamples.writing` (`@Volatile var writing = 0L`) is incremented on every ring push. `BgWindow.overwritten()` evaluates `ring.writing - start >= CAPACITY - 64` BOTH **before and after** every `CooperativePacer.maybeYieldNow(epoch)` park, catching ring wrap during a `12 ms` OS park immediately.
- **Zero-allocation abort:** `epoch = AtomicLong()` (`BackgroundReferenceEstimator.kt:196`) + stackless singleton `object BgCancelled : RuntimeException(null, null, false, false)` (`BackgroundWindow.kt:30`).

---

## 3. Step-by-Step Physics & Exact Equations

### 3.1 `50 Hz / 5-min / 15 s-Stride` Free-Run Cadence & `12 Hz` AA
1. **Phase-preserving `50 Hz` decimation (`BackgroundSamples.kt:82-126, 389`):**
   - Incoming `160-200 Hz` ticks first step a continuous-time exact ZOH trapezoidal `12.0 Hz` 2nd-order Butterworth `AntiAlias` filter (`ZETA_BUTTER2 = 0.7071067811865476`, `DspFilters.kt:69`) across `70` channels (`7` world accels + `1` HMD position + `10` quaternions + `2` hand positions), hemisphere-aligning 4-tuples (`L110`) and flushing denormals below `1e-20` (`L120-121`).
   - Ring pushes advance strictly via `DspFilters.nextDeadlineNs(now, nextNs, 20_000_000L)` (`20 ms` / `50 Hz`, zero catch-up).
2. **Strict zero-catch-up free-run schedule (`BackgroundReferenceEstimator.kt:25-29, 503, 595-597`):**
   - `WINDOW_S = 300.0 s` (`MAX_FRAMES = 15_000`, `CAPACITY = 16_384`, `HALF = 7_500` working samples at `25 Hz`).
   - `STRIDE_S = 15.0 s` (`STRIDE_NS = 15_000_000_000L`): verified physical floor (`~2x` the arm HMM bin width). Dropping stride to `10 s` shifted `WK_ARM_PRIOR_T` on `085001` (`147.6 -> 124.0 s`) and triggered a `+7.52 deg` cold arm pull ([ARM_2CH_WAVE4_AND_REF_MOUNT_20261206.md](../../results/research/ARM_2CH_WAVE4_AND_REF_MOUNT_20261206.md)).
   - `takeWindow(paced)` requires `ring.end - ring.floor >= 25`, `!ring.interrupted`, `dueNs == Long.MAX_VALUE`, `(!paced || ring.tick >= nextWorkerNs)`, and `ring.end != a.lastSolved`. It sets `nextWorkerNs = ring.tick + STRIDE_NS` (anchored to `ring.tick`, never `nextWorkerNs + STRIDE_NS`), preventing back-to-back catch-up bursts after OS stalls.
   - Idle worker parks `LockSupport.parkNanos(200_000_000L)` (`200 ms`, woken early via `LockSupport.unpark(worker)` on dispatch or `invalidate()`, `L509-512, 554`).

### 3.2 Window Segmentation, Sub-Segment-First `zpSVF4` & Posture Classification
Inside `BgWindow.run()` (`BackgroundWindow.kt:284-322`):
1. **`split()` (`L325-404`):** Walks backwards from `end` to `target = max(next.until, t_end - 300.0)`, splitting at gauge transitions (`ring.gaugeId`) or `> 30.0 s` pauses up to `MAX_SEGMENTS = 8`. A 9th span sets `dropPrior = true` and drops oldest spans without merging gauges while preserving `shoulderSince`, `arms[0..1].retiredSeq`, and valid `lastEvidence`/`gauge` (`L349-371`).
2. **`prepareSignals()` (`L418-469`):** Applies `+-EDGE_PAD` (`18` frames = `0.36 s` @ `50 Hz`) `BAD` padding around `CUT`, `GAP = 0.15 s` gaps, HMD jumps (`> 0.25 m` or `> 30 deg`, `BackgroundSamples.kt:343`), or sensor replacements (`i + start < retired[k]`). Syncs monotone `arms[side].retiredSeq`, updates standing HMD height EMA (`alpha = 1 - exp(-elapsed * 0.0118891648)`, `tau ~ 84.1 s`), and coasts (`body.coast()`) if `< 25` valid frames exist.
3. **Sub-segment-first `4.2 Hz` `zpSVF4` (`BackgroundFilter.kt:12-14, 140-206`, `DspFilters.kt:306`):**
   - `SVF_HZ = 4.2 Hz`, `PAD = 128`, `FILTER_SIZE = 15_256`. Splits contiguous valid sub-segments at `GAP = 0.15 s`.
   - **Cached sub-segment coefficients (`BackgroundFilter.coefficients(frequency, crit)`, `BackgroundFilter.kt:101-132`):** Caches `(decay, velocity)` (`exp(-a)` and `exp(-a)*a` for critical damping, or `exp(-a)*cos(a)` and `exp(-a)*sin(a)` for Butter2) into `filter.c` / `filter.d` (`0 B` arena growth) whenever `dt != previousDt`, and skips recomputation entirely when `(frequency, critical)` is unchanged across channels. It then runs two forward-backward critically damped 2nd-order sweeps (`multiplier = 1.0`, effective 8th-order zero-phase) across all 12 channels (`a_world[3]` + `R_adj[9]`) with in-place `downTo 0` backward passes and inline 2nd derivative. This cut `Math.exp()` calls `48x/12x`, slashing `BgRef` unpaced CPU `-58.9..-66.5%` and paced wall from `102.1%` stride overrun down to `33.8-40.7%` ([SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](../../results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md)).
   - `neckAcceleration(part)` (`BackgroundFilter.kt:197-206`) computes `4.2 Hz` `zpSVF4` + non-uniform 2nd derivative on cervical pivot `p_neck = p_hmd + head * R_hmd[:,2] - neck * R_hmd[:,1]` (`BackgroundWindow.kt:278-282`).
   - `classify(part)` (`BackgroundWindow.kt:473-518`) applies `4.0 Hz` zero-phase Butter (`multiplier = 2.0`, 1 forward-backward sweep) to `R[:,1].y` across slots `0..6`, computing 80th-percentile standing height and classifying `LIE` (`y < 0.70 && ch < 0.45`), `KNEEL` (both shins `< 0.35`, one thigh `> 0.50`), `SIT` (both thighs `< 0.40 && y < 0.88`), and `UP` (`y > 0.75 && ch > 0.60 && (!valid(waist) || waist > 0.60)`).

### 3.3 2-Pass Straps, Room Anchor, Circular `S^1` Body Solve & `cal_debias`
1. **2-pass strap + body loop (`BackgroundWindow.kt:303-313`):**
   - If gap between spans `> 30.0 s`, ages strap Grams via `straps.onGap` (`tau = 1800.0 s`, `BackgroundStraps.kt:38-44`).
   - **Pass 1 (unaligned):** `straps.fit(part, aligned = false)` -> `body.estimate(s, second = false)`.
   - **Pass 2 (yaw-aligned):** `straps.fit(part, aligned = true)` rotates observations by Pass-1 smoothed yaw, measures `5-14 Hz` wobble `trackerQuality`, accumulates exiting-window Grams `leaving[e]` (`time in [w.next.until, w.exit)`), calibrates reset edge yaw `cal.yaw`, and runs `body.estimate(s, second = true)`.
2. **Room anchor (`HMD p_neck <-> CHEST`, `BackgroundStraps.kt:554-615`, `BackgroundFilter.kt:210-253`):**
   - Excludes frames with filtered HMD angular speed `> 180 deg/s` (`L563`).
   - Combines `4.2 Hz` `zpSVF4` (`normal`) with `[0.25, 0.90] Hz` zero-phase Butterworth band-pass CoM (`com`).
   - **Continuous `C^1` head-roll leverage attenuation (`L584-590`):**
     ```text
     rho = 0.03 * (rms(wHmd) + rms(wChest)) / max(0.03, rms(vNeck))
     extra_info = 2.0 * com.info / (1.0 + (rho / 0.15)^2)
     ```
     Fuses when `com.info >= 15.0 && com.corr >= 0.90` and (`normal.info >= 17.5 && |diff| <= 12 deg`), or uses standalone CoM when `normal.info < 17.5 && com.corr >= 0.94 && com.info >= 25.0 && rho < 0.18` (`L589-600`). Systematic variance floor adds `5 * (rho / 0.20)^3` rotational + `4 * (0.10 * (1 + 2 * mean(sin^2(gaze))) / speed)^2` translational variance (`L601-613`); vetoed in `BackgroundBody.room` if `>= 2` torso edges with `info >= 20` show `corr < 0.70` (`BackgroundBody.kt:284-293`).
3. **Spatial elimination + temporal `7x7` smoother (`BackgroundBody.kt:20-22, 98-144, 300-323, 427-473, 593-682`):**
   - Body time grid runs at `2 Hz` (`0.5 s` spacing, `GRID = 610`), each grid point supported by a `4.0 s` (`[t - 2.0, t + 2.0]`) window (`BackgroundStraps.kt:315-316`).
   - **Spatial step (`BodyHeading.solve`, `BodyHeading.kt:47-111`):** Admits edges with `power >= 35.0 && r >= 0.70` at weight `w = (2 * min(0.999, r) - 1)^2 / (8 * DEG_TO_RAD^2 * (1.44 + 1200 / power))` (`BackgroundBody.kt:313-314`). Runs widest-path init from `CHEST(2)` + 8-iteration circular Cauchy loop closure (`scale = 7.0 deg`, step clamp `+-0.35 rad`) over the `(E0, E1, E8)` torso triangle, followed by exact tree propagation on `E2..E5`.
   - **Temporal step (`7x7` Information Smoother):** Forward-backward Woodbury information prediction (`IkMath.woodburyInfoPredictInPlace`) + `7x7` SPD Cholesky fusion (`BodyMath.add`), with diffusion `ACTIVE_VAR = (0.70 deg)^2/s`, `IDLE_VAR = (1.50 deg)^2/s`, `SLIP_VAR = (35.0 deg)^2`.
   - **Cross-`YAW`-reset continuity (`continuity`, `L593-635`, calibrated mode):** 2-pass IRLS across contiguous `YAW` chains using exact hardware `Delta_hw` (`sigma_cont = 0.25 deg`, Cauchy scale `3.0 deg` squared past `2.2 * sqrt(noise)`, Bayesian slip-break `p_slip = 0.04` with `SLIP_VAR = (35 deg)^2`).
   - **Publication (`report`, `L247, 659-682`):** Publishes grid point `tail.nearest(r.tSolveSec - w.lag)` (`LAG_NOMINAL_S = 15.0 s`) into `lsPub7x7` (`49` doubles), `psiBgDeg[0..6]`, `sigmaBgDeg[0..6]`, and `obsState[0..6]` (`OBS_OBSERVED` if observed at publish grid; `OBS_BRIDGED` if `canBridge && sigmaBgDeg[k] <= 6.0` and observed within `+-10 s` in tail span).
4. **Reset-anchored `cal_debias` & paused `rstTSec` stamping (`BackgroundSamples.kt:56, 234-280`, `BackgroundStraps.kt:283, 300-303, 491-552`):**
   - Enum `BgReset { START, FULL, MOUNT, MOUNT_ONLY, YAW }` replaces `v1` `ResetType`.
   - **Reset tier isolation:**
     - Cold start (`arena == null` before first ingest): `newFrame` returns early (`BackgroundReferenceEstimator.kt:395`), preserving `0 B` lazy arena and leaving the initial segment as `BgReset.START` (`Span.anchor = false`, wide `120 deg` prior, no `cal_debias`).
     - `FULL` / `MOUNT` (`onMountingReset(true)`): `Span.anchor = true` (`6 deg` torso / `15 deg` leg reset prior, `cal.yaw` eligible), clears `prior` & `ring.discard()`.
     - `MOUNT_ONLY` (`onMountingReset(false)`): clears `prior` & `ring.discard()`, but sets `Span.anchor = false` so manual pure mounting resets NEVER anchor yaw to `0` or bake drift into `cal.yaw`.
     - `YAW`: keeps `prior` and ring (no `discard()`), sets `pendingYaw = true`, and measures `event.shift[k] = verticalYawRadFromMat3(rAdjLatest[k] * rawBefore[k]^T)` on first resumed tick within `150 ms` (`BackgroundSamples.kt:270-277`).
   - **Paused `rstTSec` stamping (`BackgroundSamples.kt:234-280, 378, 476`):** `reset()` writes `gauges[counter and 7]` with `sequence = -1`. On the first resumed `50 Hz` push, `stampReset()` stamps `event.sequence = end` and `event.time = time` strictly BEFORE `push()` increments `end`, eliminating the `b6df2f9d1` `rstTSec = 0.0` pre-mount Gram leak.
   - **`cal_debias` ring (`BgHistory.calibration[8]`, `BackgroundWindow.kt:96-104`):** Populated ONLY when `!w.calibrated && p.anchor` over `[p.start, p.start + clamp(0.45 * duration, 20.0, 60.0)]` requiring `n >= 40`, `info >= clamp(12.0 * n / 25.0, 120.0, 180.0)`, `corr >= 0.80`. Subtracts latched `om_yaw_comp` (`yaw[e] = wrapRad(normal.yaw - (comp[child] - comp[parent]))`, `BackgroundStraps.kt:549-550`) to prevent `Event C` 2x double-counting, and persists across sliding windows via `cal.id == p.gauge` after the reset rolls off the left edge.

### 3.4 Relative-to-Parent `z_fb` Slip Detection & Blame Attribution
Provenance: `ce01ed38f` ([DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md)).

Evaluating forward-backward forecast differences `mu_bp - mu_fp` in world frame lets noisy in-place `HMD -> CHEST` kicks drag `HIP` and legs together into false slip alerts. `BackgroundBody` eliminates common-mode room swings algebraically (`BackgroundBody.kt:120-161, 190, 240-241, 484-591`):
1. **Parent reference topology:** `reference = [1, 2, 1, 0, 0, 3, 4]` (`7T/9T`: `HIP->WAIST`, `WAIST->CHEST`, `CHEST->WAIST`, `L_TH->HIP`, `R_TH->HIP`, `L_SH->L_TH`, `R_SH->R_TH`). In `6T`, `reference[0] = 2` (`HIP->CHEST`), `reference[2] = 0` (`CHEST->HIP`), and `WAIST(1)` is skipped.
2. **Exact relative variance (`BodyMath.covariance`, `L120-144`):** Stores leave-one-out `(yaw, diag_precision, relative_variance)` in borrowed `w.samples` before assimilating grid point `g`, where `relative_variance = ||L^-1 * (e_k - e_ref[k])||_2^2` via `7x7` Cholesky forward-substitution (`0 B` extra arena).
3. **Relative `z_fb` score (`scoreShift`, `L484-512`):** Over `l = max(g0, g - 4)` to `h = min(g1 - 1, g + 4)` (`4.0 s`), requiring `past.strength > 35` and `future.strength > 35` on both `k` and `reference[k]`:
   ```text
   change = wrapDeg(self_change - ref_change)
   noise  = past.var(l, k) + future.var(h, k) + 2.0 * ACTIVE_VAR * elapsed
   z_fb   = |change| / max(2.0, sqrt(noise) * RAD_TO_DEG)
   gate:  |change| >= 4.5 deg  AND  z_fb >= 2.15
   ```
4. **Wrap-safe body-median blame attribution (`L500-511`):** Computes `deviation[j] = wrapDeg(forecastChange(l, h, j) - ref_change)` across active body slots `0..6`, `center = median(deviation)` (for `n >= 3`, else `-ref_change`), `local = wrapDeg(change - center)`. Blames slot `k` ONLY when `local * change > 0.0 && |local| >= |center|`, preventing a real parent slip from collaterally blaming clean children.
5. **Persistent slip vs reversible disturbance (`L514-591`):** Greedy NMS (`+-12 s` / `+-24` bins) followed by `persistent()` (`+-28` bins outside `|i - g| < 6`, `|median(early) - median(late)| >= 3.5 deg`). Persistent slips set `slips |= (1 shl k)`, inflate `randomWalk` across `+-5` bins by `(max(|shift|, 8.0) deg)^2 / span`, and for `k == 2` (`CHEST`) advance `chestShift = max(chestShift, timeGrid[best])` (which clears `shoulderMount` and both `ArmPrior`s). Reversible bumps (`transient()`, outer `+-44` bins `< 3.0 deg`, inner `+-5` bins `>= 5.0 deg` same-sign) inflate `randomWalk` over `+-8` bins WITHOUT setting `slips`.

### 3.5 Exiting-Window Prior Transfer
Window exit horizon (`BackgroundWindow.kt:294`):
```text
exit = max(0.0, tSolveSec + STRIDE_S - WINDOW_S)
```
Only information strictly behind `exit` (guaranteed to leave the `300 s` window on the next solve) transfers into `w.next`, preventing double-counting across overlapping windows:
- **Body (`BgHistory.body`, `BackgroundBody.kt:357-366, 386-397, 654`):** `retainForward` respects the `+-2.0 s` support (`stop = min(part.stop, timeGrid[g] + 2.0) <= w.exit`), consumed on the next solve when `!p.anchor && prior.gauge == p.gauge` via Woodbury prediction with `max(0.25, dt) * IDLE_VAR`.
- **Straps (`BgHistory.straps[0..8]`, `BackgroundStraps.kt:135-139, 617-659`):** Aged with `tau = 1800.0 s` (`30 min`) and committed ONLY when `clean` (wobble RMS `<= 0.60` torso / `1.35` legs and `<= 0.95 * max(0.15, lowRms)`), `stable` (`slips and endpoints(e) == 0`), and `m.exitMean() + n.exitMean() >= 2.4`. `finish()` computes `minEigBg[e]` via zero-alloc `6x6` `cyclicJacobiSymmetric` (`hasRhsBg[e] = minEig >= 12.0`) and `windowStrapClean[0..5]` (`windowDurSec >= 239.0 s`, `minEig(data) >= 25.0`, `rms <= 0.55` `E0` / `0.35` `E1..E5`).
- **Arms (`ArmPrior.distance` vs `ArmPrior.combined`, `ArmHeading.kt:39-41, 166-183`, `BackgroundArms.kt:241, 385, 651-686, 1182-1260`):** `makeBins` snaps any bin edge within `step / 2` (`3.75 s`) directly to `w.exit`. `ArmPrior.distance` retains strictly the **pure-Ch1** (`pureOut`) exiting posterior so Ch2 plane calibration NEVER feeds back into its own posterior, while `ArmPrior.combined` retains the fused Ch1+Ch2 (`fusedOut`) exiting posterior for final publication. `ArmPrior.gripLoss[21]` decays by `0.98^(elapsed / 30.0 s)` with weight capped at `24.0` and clears on `switched` or `> 0.055 m` grip shift.

### 3.6 Live Per-Arm 6-DoF Controller Circular HMM (`BackgroundArms`, `ShoulderMount`, `ArmHeading`, `ArmAcquisitionGuard`)
Provenance: [LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md](../../results/research/LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md), [ARM_2CH_WAVE4_AND_REF_MOUNT_20261206.md](../../results/research/ARM_2CH_WAVE4_AND_REF_MOUNT_20261206.md), [AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md](../../results/research/AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md), [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md), [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md).

1. **`chestCredible` gate & `ShoulderMount.kt` (`BackgroundArms.kt:215, 275-308`, `ShoulderMount.kt:23-302`):**
   - Arm closure aborts immediately unless `r.obsState[2] != 0 && r.sigmaBgDeg[2] <= 15.0 && (r.hasLeftArm || r.hasRightArm)`.
   - `ShoulderMount` reuses `w.a`/`w.b` post-body-smoothing to fit `shoulderMount` (`[-30, +30] deg`, 13-pass Cauchy IRLS, `6 deg` scale) from `5 Hz` full-torso forward bends (`flex >= 3`, `sigma = 3.0 deg`, `ratio in [0.52, 0.87]`, `hip/waist > 25 deg`, `chest in [20, 82] deg`, `<= 12 deg` head/hip alignment) and sustained bilateral thigh-plane walks (`gait >= 10`, `sigma = 4.5 deg`, `speed >= 0.48 m/s`, `>= 0.8 s`, `|L|,|R| <= 22 deg`, `|L - R| <= 12 deg`). Falls back to retained `w.next.shoulderMount` (`mountObserved = false`) or live `OnlineMountingEstimator.supportedChestMountRad`.
   - `sharedGeometry` filters `p_neck` and post-mount world-aligned `CHEST` axes (`4.0 Hz` Butter) to compute world shoulder pivots `p_sh(t)`.
2. **`0/1/2` IMUs x `0/1/2` controllers independence (`BackgroundArms.kt:258-267, 665-725`, `BackgroundSamples.kt:282-291`):**
   - Each side checks availability independently (`w.optical and (128 shl s) == 0`, arm IMU present, `>= 1` non-frozen `(arm_imu & hand)` sample). Unassigned 6-DoF controllers are discovered every `1.0 s` via `HighRateRecorder.resolveControllerTracker` without attaching them onto `HumanSkeleton`.
   - Cross-hand `d_eff` pooling activates ONLY when BOTH sides have `clean == true` (`>= 4` bins with `spread >= 0.04 m`), `|single_L - single_R| <= 0.035 m`, and `other.weight >= 1.0` (`combined + 0.5 * other.combined`); `0`/`1`-arm or `1`-controller setups solve completely independently. Swap checks require `valid >= 5` on the opposite controller, preventing 1-controller false swaps.
3. **Binning & Channel 1: Raised-Arm Forearm-Sphere Distance (`BackgroundArms.kt:159, 377-385, 531-663, 735-811`):**
   - Grid: `CELLS = 180` (`ANGLE_STEP = 2.0 deg`), `BINS = 48`, bin width **`step = STRIDE_S / 2 = 7.5 s`** (two equal bins per `15.0 s` stride, aligned to `w.exit`).
   - **Pythagorean 3D grip-to-palm pronation invariance:** Under arbitrary forearm pronation/supination `gamma`, a rigid controller grip offset `(r_ax, r_rad)` maintains an exact constant distance to the elbow:
     ```text
     d_eff = ||p_ctrl(gamma) - p_elbow|| = sqrt((L_la + r_ax)^2 + r_rad^2)
     ```
     Measured RMS residual across wrist twist is `0.64 mm` Left / `0.26 mm` Right (`50-200x` below the `30-60 mm` clavicle-shift floor), making scalar `d_eff` exact without wrist-twist calibration.
   - `d_eff` is profiled over `RADII = 21` (`[max(0.05, L_la - 0.06), +0.20 m]` in `0.01 m` steps, parabolic sub-grid refined, clamped `<= L_la + 0.145 m`) with a bimodal mixture prior (`L_la + 0.095 m`, `sigma = 0.025 m` controller mode vs `L_la + 0.015 m` optical-hand mode with `+2.5` penalty unless `switched`).
   - Ch1 admits poses with `tilt >= 22.0 deg`, `far - near >= 0.08 m`, `reach` inside `[max(0.10, |L_ua - d| + 0.04), sqrt(L_ua^2 + d^2 + 2*L_ua*d*cos(40 deg))]`, bin `spread >= 0.04 m`, `count >= 5` (subsampled `<= 60`). Per-cell log-likelihood:
     ```text
     ll_ch1(psi_k) = -w_bin * 0.5 * (0.055 / 0.040)^2 * mean_i[ ln(1 + ((||p_el(psi_k) - p_hand,i|| - d_eff) / 0.055)^2) ]
     w_bin = min(1.0, count / 70.0)
     ```
     Bin scores are zeroed if `bin.swap || bin.error > 0.055 m || inliers < 0.60 * n` (`inlier: |sep - d_eff| <= 0.07 m`).
4. **Channel 2: Meter-Space Bent-Elbow Plane & Carrying Angle (`BackgroundArms.kt:926-1069, 1163-1255`):**
   - **Cross-channel humeral twist (`m_ua_eff`) calibration (`calibrate`, `L952-1008`):** Trained strictly on the **pure-Ch1** HMM posterior (`pureOut`), requiring bin support `!bin.swap && bin.sigma <= 8.0 deg && bin.local >= 0.85 && bin.margin >= 3.0` (`8.0 deg` = hard physical `ARM_CH2_SIG_CAL_MAX_DEG` floor) and a Ch1 bin within `<= 60.0 s`. Sample gates: `tilt < 45 deg`, `bend >= 55.0 deg`, `z > 0.05 m`, `r >= 0.12 m` (when `cold && weakTurn()`, enforces disjoint `tilt < 22.0 deg` so Ch1 samples cannot self-corroborate).
   - **Linearly shrinking carrying angle (`L938`, Morrey & Chao 1976 / Van Roy 2005):**
     ```text
     beta(phi) = d_eff * sin(sign_side * 15 deg * max(0.0, 1.0 - phi_deg / 115.0))
     ```
     (`sign_side = -1` left, `+1` right). Clamped twist `[-35, +35] deg`, `dt`-invariant EMA capped at `dt <= 30.0 s` (`gain = 1 - 0.75^(dt/30)`).
   - **Meter-space plane likelihood (`plane`, `L1010-1069`):** Formulated in meters (eliminating the `1 / sin(phi)` shallow-bend `atan2` explosion) for `!bin.swap && spread >= 0.015 m`, `bend > 45 deg`, `gain = ramp(45, 90, phi) * (1 - ramp(22, 45, tilt)) > 0.01`, `weight >= 8.0`:
     ```text
     loss_ch2(psi_k) = sum_i w_i * ln(1 + ((x_i(psi_k) - beta_i)^2 + min(0, z_i(psi_k))^2) / (0.096)^2)
     ```
     where `0.096 m = 1.2 * 0.08 m` and `min(0, z)^2` penalizes backward elbow hyperextension.
   - **Pre-solve snapshot rollback on rejected/held cold solves (`L1163-1176, 1223, 1236-1255`):** Snapshots `(prevTwist, prevSupport, prevCalTime)` before `calibrate()`. If a cold solve with no prior twist aborts, fails `accept()`, has stale `newest <= history.lastEvidence`, or is held by `ArmAcquisitionGuard`, it restores `(prevTwist, prevSupport, prevCalTime)` and rolls `history.combined` back to `pureOut`, preventing unaccepted Ch2 bias from leaking across solves.
5. **8-Layer Optical-Fault Guard Stack (`G1..G8`), `G8_NC`, `V_SCH25_SCL`, `V2_MIRAGE` & Guard B:**

| Layer | Code Anchor (`@ ebd6b198b`) | Exact Trigger / Equation & Defect Prevented |
|---|---|---|
| **`G1` Freeze + Freshness** | `BackgroundSamples.kt:306-310, 453-464` | Requires `sendData`, `hasPosition`, `hardPacketAgeMs`, finite non-zero pos; bit-identical `d2 < 1e-12` for `>= 0.20 s` (moving/turning) or `>= 0.50 s` (still) sets `FROZEN`. Stops `004611` 6.1-min (`58,921`-frame) `age <= 7 ms` optical freezes. |
| **`G2` Despike + Pad** | `BackgroundSamples.kt:465`, `BackgroundArms.kt:354-369, 420` | Rejects `> 4.5 m/s` jumps or source switches (`JUMP`), applies `+-18`-frame (`0.36 s` @ `50 Hz`) `EDGE_PAD` around `CUT`/`JUMP`/validity edges. Eliminates `100 cm` unfreeze snapback ringing. |
| **`G3` Table / Coherence** | `BackgroundArms.kt:451-503` | Rejects `1.5 s` `< 2 mm` hand stillness with `> 3 cm` neck travel or `> 10 deg` arm turn (controller set on table), and `2.0 s` `>= 8 cm` hand shift with `< 4 deg` arm turn and `< 8 deg/s` chest/arm rate. |
| **`G4` Contrast / Reach** | `BackgroundArms.kt:531-543` | `tilt >= 22 deg`, `far - near >= 0.08 m`, `40 deg` max straight-arm reach envelope. Rejects collinear hanging/straight poses. |
| **`G5` Swap & Inliers** | `BackgroundArms.kt:689-725, 803, 1190, 1222` | Per-bin swap (`>= 60%` frames `> 15 cm` closer to opposite shoulder, or opposite-hand sphere median `< 0.04 m` when `err > 0.07 m`), inlier `>= 60%`, `err <= 0.055 m`; majority-swap window abort (`swaps > 0 && swaps >= active`, replacing `v1`'s `sb >= 2` starvation). |
| **`G6` Mode Switch** | `BackgroundArms.kt:651, 822-888` | 2-bin consecutive `> 5 cm` same-sign shift (`mad <= 0.015 m`) triggers mid-window controller <-> optical-hand `d_eff` re-solve (`> 3 cm` shift, `after < 0.035 m`, `after < before - 0.010 m`). |
| **`G7` Circular `S^1` HMM** | `ArmHeading.kt:130, 140-278` | Exact log-space Forward-Backward over `180` cells (`2 deg`), diffusion `q = 0.30 deg/sqrt(s)` (`0.0001` uniform floor), yaw-reset `0.5%` `45 deg` slip + `35 deg` prior; MAP-centered `+-30 deg` (`+-15` cells) circular mean & `sigma = clamp(sqrt(-2 ln R), 2.5, 45.0) deg`, `far` peak outside `+-44 deg`. Keeps both mirror roots alive until motion resolves them. |
| **`V_SCH25_SCL`** | `BackgroundArms.kt:1073-1151` | Cauchy-weighted global `2x2` `(psi, d_eff)` Fisher Schur ratio `globalInfo = 1 - ab^2 / (aa * bb)`. On cold unanchored Ch1-only (`plane == 0`) with `globalInfo < 0.25 && |dpsi| < 10 deg`, scales Ch1 log-likelihoods by `globalInfo` and re-runs HMM (cuts `001316` bicep-curl dip `-9.50 -> -2.98 deg`, preserves `031059` `sch_g = 0.277`). |
| **`V2_MIRAGE`** | `BackgroundArms.kt:54-79, 1096-1151` | Opposite-sign shoulder protraction across bins cancels global `I_pd` (`globalInfo >= 0.45`) while every bin stays collinear. Evaluates 8-phase staggered `8 s` block-Schur average `independent = (aa - mean_{p=0..7}(elim_p)) / aa`; when `globalInfo >= 0.45 && independent < 0.095` on cold arms, skips Ch2 cal and scales Ch1 scores by `independent` before re-running HMM. |
| **`G8` & `G8_NC`** | `ArmHeading.kt:114`, `BackgroundArms.kt:1126-1161` | Standard `G8`: `(active >= 2 || prior != null) && local >= 0.85 && sigma <= 10.0 deg && margin >= 3.0 nats`. Non-collinear Ch1-only rescue `G8_NC` (`plane == 0`): `swapped * 4 < active && active >= 4 && medErr <= 0.025 m && globalInfo >= 0.45 && independent >= 0.095 && local >= 0.92 && sigma <= 13.0 deg && margin >= 3.5 nats`. |
| **Guard B** | `ArmAcquisitionGuard.kt:48-154`, `BackgroundArms.kt:1246-1258` | Cold non-switched arms with `|delta| <= 1.6449 * sigma` (`95%` one-sided) and `slopes^2 > 0.5 * total * squares`: 3D shoulder-relative Gaussian pose-repeat discounting + `RADII_FINE = 42` (`5 mm`) marginal integration over `+-60 deg`; holds (`armGuardHeldMask`) if opposing-sign MAP mass `>= 5%` (`085001` zero-pull). |

6. **Per-hand epochs, `ArmPrior.retiredSeq`, `HAND_CARRIED` & transient RF HOLD (`BackgroundReferenceEstimator.kt:182-184, 341-372, 400-420, 635-650`, `BackgroundSamples.kt:399-428`):**
   - Single-hand replacement or `mounting.chestSlipping` bumps ONLY the affected `@Volatile armEpochLeft` / `armEpochRight` and advances monotone `arms[side].retiredSeq = maxOf(ring.retired[2], ring.retired[7 + side], ring.retired[10 + side])`, clearing only that side's prior/result while leaving body (`0..6`) and opposite arm untouched (`-15.07 deg` preservation).
   - `BgSamples.recordSupport` allows a held hand packet to carry at most 1 adjacent `50 Hz` slot (`HAND_CARRIED` bits `12..13`), pinning arm evidence timestamps to `end - 1` (`BackgroundArms.kt:176-184`).
   - Published arm precision: `armDiagPrec[side] = 1.0 / (max(3.5, nearest.sigma) * DEG_TO_RAD)^2` (`L1263-1270`). Downstream `HeadingActuator` preserves `acquired`/`evidence` across pauses (`retainAcquisition = true`) and keeps transient wireless chest/arm RF dropouts in `HOLD` rather than retiring `solveSeq` (detailed in [Ch 5](05_actuator_spine_and_skeleton_output.md)).

- **Real-signal verification (from recorded `alpha/v2` telemetry):**
  - On `023041` (`[270.0, 570.0] s`), across a quiet `100 s` stretch (`[330.0, 430.0] s`) `alpha/v2` holds `CHEST` (`~1 deg`) and `L_TH` (`~8 deg` vs `15.4 deg` Stock); when `BgRef` publishes its circular-HMM arm solve at `438.0 s`, `L_UA` drops from `+21.3 deg` to **`0.70 deg`** post-publish MAE vs **`21.10 deg`** Stock.
  - On `073346` (`[4.0, 26.0] s`, `R_UA`), bent-elbow sweeps (`4..12 s`, `bend <= 138.6 deg`) contrast cleanly against straight-arm spins (`12..24 s`, `bend >= 5.6 deg`) at stable `d_eh = 40.93 cm` median.

### 3.7 Flat-Load Cooperative Pacing & OS Low-Impact Scheduling
Provenance: `e6c547d72` ([BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md](../../results/research/BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md), [SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](../../results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md)).

- **`CooperativePacer` (`CooperativePacer.kt:22-344`):**
  - Defaults: `DEFAULT_BUDGET_NS = 350_000L` (`0.35 ms`), `DEFAULT_PARK_NS = 12_000_000L` (`12.0 ms`), `DEFAULT_CHECK_STRIDE = 64`.
  - Uses `LockSupport.parkNanos(parkNs)` exclusively (never `Thread.yield()` busy-spin, never `Thread.sleep()` which clears interrupt status) so cancellation/shutdown unparks immediately.
  - **Zero-catch-up rule (`parkAndResetSlice`, `L274-322`):** Anchors `sliceStartNs = afterParkNs` immediately after waking (`L290, 314`), so `50-120 ms` OS oversleeps never trigger catch-up bursts.
  - **Direct-clock `maybeYieldNow` (`L179-217`):** Called by `BgWindow.check()` (`BackgroundWindow.kt:234-239`) because hot loops already stride their own checkpoints (`i and 255 == 0`, `k and 63 == 0`, `DspFilters.sweepDamped` 256-sample blocks), eliminating double-striding overshoots (`0 / 2,781` slices `> 0.50 ms`, warmed `<= 0.380 ms`, `~2.2-2.5%` duty, `0 B/slice`).
  - **Abort check (`L98-109`):** Evaluates `currentEpoch != expectedEpoch || Thread.currentThread().isInterrupted` (preserving interrupt flag) before AND after every park.
- **`IkThreadSchedulerHook` (`IkThreadSchedulerHook.kt:10-47`):** Android API 26-safe `:server:core` hook (`no-op` default) with `@Volatile`/`AtomicInteger` `configGeneration` polled by `runWorker()` (`BackgroundReferenceEstimator.kt:549-553`).
- **`WindowsThreadScheduler` (`:server:desktop`, `platform/windows/WindowsThreadScheduler.kt:25-604`):**
  - Queries `GetLogicalProcessorInformationEx` (`RELATION_PROCESSOR_CORE = 0`, `RELATION_CACHE = 2`, `L256-330`) to allocate `max(2, nCores / 4)` cores for `>= 8`-core CPUs (`2` for `4..7`, `1` for `2..3`, `0` for `1`), preferring highest-indexed lowest-`efficiencyClass` E-cores on Intel hybrid or highest-indexed smaller-L3 (non-V-Cache CCD1) cores on AMD X3D, intersected with process affinity.
  - Applies (`L501-519`): (1) `SetThreadPriority(THREAD_PRIORITY_IDLE = -15)`, (2) `SetThreadAffinityMask`, (3) one-shot EcoQoS `SetThreadInformation(THREAD_POWER_THROTTLING_CLASS = 3, ControlMask = StateMask = 0x1)`. Explicitly avoids `JOB_OBJECT_CPU_RATE_CONTROL` and `THREAD_MODE_BACKGROUND_BEGIN`, which stall JVM GC and page priority (`L25-26, 503-504`). Restores `THREAD_PRIORITY_NORMAL`, full affinity, and `StateMask = 0` when `lowImpactScheduling` is turned OFF (`L462-483`).
- **`LinuxThreadScheduler` (`:server:desktop`, `platform/linux/LinuxThreadScheduler.kt:23-177`):** Calls libc `sched_setscheduler(0, SCHED_IDLE = 5, SchedParam(0))` (`L127, 165-170`), falling back cleanly to `setpriority(PRIO_PROCESS = 0, 0, NICE_LOWEST = 19)` (`L137, 172-176`) under containers/seccomp/EPERM; restores `SCHED_OTHER = 0` when OFF.

---

## 4. Constants & Equations Table

| Symbol / Constant | Value | Code (`SlimeVR-Server @ ebd6b198b`) | Physical Reason / Bug Prevented | Provenance Report |
|---|---|---|---|---|
| `MAX_ARENA_BYTES` | `6_291_456L` (`6.0 MiB`; live `6,241,777 B` = `5.9526 MiB`) | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/BackgroundReferenceEstimator.kt:24, 233-242` | Tightened lazy memory ceiling (`0 B` disabled/`< 6T`, every array `< 512 KiB` G1GC humongous threshold under `-Xmx128M`) | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| `STRIDE_S` / `WINDOW_S` / `LAG_NOMINAL_S` | `15.0 s` / `300.0 s` / `15.0 s` | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/BackgroundReferenceEstimator.kt:25-29` | True cadence floor (~`2x` arm HMM bin width); `10 s` shifted exiting arm prior on `085001` (`+7.52 deg` cold pull) | [ARM_2CH_WAVE4_AND_REF_MOUNT_20261206.md](../../results/research/ARM_2CH_WAVE4_AND_REF_MOUNT_20261206.md) |
| `AntiAlias` / `CAPACITY` / `MAX_FRAMES` | `12.0 Hz` Butter2 / `16_384` / `15_000` (`50 Hz`) | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/BackgroundSamples.kt:15, 18, 82-126, 389` | Zero-alias `50 Hz` decimation over `70` channels (`1e-20` FTZ, hemisphere-aligned quats, `< 192 KiB` per channel) | [BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md](../../results/research/BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md) |
| `SVF_HZ` / `PAD` / `GAP` / `EDGE_PAD` | `4.2 Hz` / `128` / `0.15 s` / `18` frames (`0.36 s`) | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/BackgroundFilter.kt:12-14, 101-132`; `BackgroundSamples.kt:17`; `BackgroundWindow.kt:15` | Non-causal 8th-order zero-phase joint accel via cached `BackgroundFilter.coefficients(frequency, crit)` (`-59..-67%` CPU); masks jump/gap ringing | [SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](../../results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md) |
| `rho` CoM head-roll attenuation | `rho = 0.03*(rms(wHmd)+rms(wCh))/max(0.03, rms(vNeck))`, `/ (1 + (rho/0.15)^2)` | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/BackgroundStraps.kt:584-613` | Stops stiff-stick `[0.25, 0.90] Hz` CoM from amplifying standing head rolls into anti-phase chest sawtooth (`-54.5%` p95 on `023041`) | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| `ACTIVE_VAR` / `IDLE_VAR` / `SLIP_VAR` | `(0.70 deg)^2/s` / `(1.50 deg)^2/s` / `(35.0 deg)^2` | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/BackgroundBody.kt:20-22` | Physical `7x7` temporal diffusion and Bayesian slip-break (`p_slip = 0.04`, `sigma_cont = 0.25 deg`) across pure `YAW` resets | [BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md](../../results/research/BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md) |
| Relative `z_fb` slip & blame gate | `\|change\| >= 4.5 deg && z >= 2.15`, `local * change > 0 && \|local\| >= \|center\|` | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/BackgroundBody.kt:120-144, 484-512` | Exact `\|\|L^-1 (e_k - e_p)\|\|^2` cancels common-mode room swings (`060210-03`); body-median blame protects clean children | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| `chestCredible` gate | `obsState[2] != 0 && sigmaBgDeg[2] <= 15.0` | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/BackgroundArms.kt:215` | Prevents 6-DoF arm closure from corrupting arms when anchor `CHEST` is unobservable or diverged | [LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md](../../results/research/LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md) |
| Arm HMM grid & diffusion | `CELLS = 180` (`2 deg`), `BINS = 48`, `step = 7.5 s` (`STRIDE_S / 2`), `q = 0.30 deg/sqrt(s)` | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/ArmHeading.kt:18-21, 240`; `BackgroundArms.kt:377-385` | Keeps mirror forearm-sphere roots alive until motion resolves them; snaps bin edge to `w.exit` within `+-3.75 s` | [LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md](../../results/research/LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md) |
| `ARM_CH2_SIG_CAL_MAX_DEG` & Ch2 scale | `bin.sigma <= 8.0 deg`, `scale_m = 0.096 m`, `beta = d*sin(+-15*(1 - phi/115))` | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/BackgroundArms.kt:938, 952-958, 1053-1062` | Hard physical floor for pure-Ch1 cross-channel `m_ua_eff` calibration (loosening broke `085001` `0.00 -> 9.09 deg`); meter-space avoids `1/sin(phi)` blowup | [ARM_2CH_WAVE4_AND_REF_MOUNT_20261206.md](../../results/research/ARM_2CH_WAVE4_AND_REF_MOUNT_20261206.md) |
| `V_SCH25_SCL` cold collinearity guard | `globalInfo < 0.25 && \|dpsi\| < 10.0 deg` (Cauchy-weighted) | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/BackgroundArms.kt:1073-1151` | Eliminates `001316` bicep-curl dip (`-9.50 -> -2.98 deg`) while preserving `031059` genuine cold rescue (`sch_g = 0.277`) | [AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md](../../results/research/AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md) |
| `V2_MIRAGE` & `G8_NC` | `globalInfo >= 0.45 && independent < 0.095` (8-phase `8 s` block-Schur); `G8_NC` `sigma <= 13.0 deg`, `medErr <= 0.025 m`, `local >= 0.92`, `margin >= 3.5` | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/BackgroundArms.kt:54-79, 1096-1161` | Catches cross-bin opposite-sign protraction mirage that fools global `2x2` Schur; rescues tight non-collinear Ch1-only windows | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| `G1` optical freeze threshold | `d2 < 1e-12` for `>= 0.20 s` (moving) / `>= 0.50 s` (still) | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/BackgroundSamples.kt:453-464` | Catches bit-identical Quest Pro freezes with fresh `age <= 7 ms` (`004611` 6.1-min freeze + `100 cm` snap) | [LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md](../../results/research/LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md) |
| `CooperativePacer` slice / park | `0.35 ms` budget / `12.0 ms` `LockSupport.parkNanos`, zero catch-up | `server/core/src/main/java/dev/slimevr/tracking/processor/ik/CooperativePacer.kt:274-343` | Invisible VR background compute (`<= 0.380 ms` warmed slice, `2.2-2.5%` duty, `0 B/slice`, bit-exact parity) | [SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](../../results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md) |
| OS low-impact schedulers | Win: `THREAD_PRIORITY_IDLE (-15)` + EcoQoS + non-V-Cache/E-core; Linux: `SCHED_IDLE (5)` / `nice 19` | `server/desktop/src/main/java/dev/slimevr/desktop/platform/windows/WindowsThreadScheduler.kt:501-519`; `server/desktop/src/main/java/dev/slimevr/desktop/platform/linux/LinuxThreadScheduler.kt:127-137` | Keeps background math off VR/game cores and V-Cache CCD0 without stalling JVM GC | [BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md](../../results/research/BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md) |

---

## 5. Edge Cases, Failure Modes & Verified Invariants

- **Partial topologies (`< 6T` / `6T` / `7T` / `9T`):** `< 6T` holds `0 B` arena and exits immediately. `6T` skips mirrored `E0/E1/E6/E7`, routes `HIP <-> CHEST` on `E8`, zeroes slot `1` (`WAIST`) in `lsPub7x7`, and routes `z_fb` `reference[0] = 2`, `reference[2] = 0`. Disabling `BgRef` releases the arena (`0 B`) and clears `OnlineTrackerPositionEstimator` background strap fusion (`1e-12` parity).
- **HotSpot C2 `8,000 B` `HugeMethodLimit`:** Every hot method across all `Background*.kt` modules stays well below `7,000 B` (entire `alpha/v2` codebase max `4,043 B < 7,000 B`, `231/231` classes PASS in `check_architecture.py`), guaranteeing C2 JIT compilation.
- **Paused calibration reset (`001619` thigh-spin):** Calling `onMountingReset()` while paused leaves `Gauge.sequence = -1` until the first resumed `50 Hz` push stamps exact post-mount `rstTSec` before `end++`, achieving `0.000000e+00` pre-mount spun-thigh Gram leakage while keeping cold-start `arena == null` resets as `BgReset.START`.
- **Both-controllers-in-one-hand episodes (`001316` `36 s`):** Per-bin `bin.swap` zeroes only the swapped bins while the majority-swap guard (`swaps > 0 && swaps >= active`) rejects genuinely persistent L/R controller swaps without poisoning clean bins for 5 minutes ([DEC6_7_LIVE_FORENSICS_AND_OPEN_ISSUES_20261207.md](../../results/research/DEC6_7_LIVE_FORENSICS_AND_OPEN_ISSUES_20261207.md)).
- **High-G VQF tilt-to-yaw arm drift (`062454` Contain) & close-to-chest protraction (`134932` RC=1):** High-energy dancing (`a_rms = 5.49 m/s^2`, `4.0x` normal) drives `3.3x` faster physical VQF yaw drift (`+39.7 deg`), where calm `q_arm = 0.30 deg/sqrt(s)` lags behind reference; similarly, `1-2 cm` physical shoulder/chest-recline shortening causes `~5.5-6.3 deg` close-to-chest overshoot without a clavicle or forearm tracker. Both are honest physical modeling boundaries rather than silent failures.
- **Replay-runner controller parity:** `HighRateRecorder.setFallbackTrackersOverride` exposes unassigned `.slimebin` controllers (bits `13`/`14`) to `BgSamples.resolveHands` without attaching them to `HumanSkeleton`.

---

## 6. Key Discarded `NO-GO` Alternatives & Physical Walls

| Discarded Alternative / Wall | Measured Failure & Why Rejected | Provenance Report |
|---|---|---|
| **Global Ch1 `ll *= alpha` Schur scaling (`Event B Step 2`)** | Suppressed `001316` curl bias, but regressed `7/7` other arm clips (`+1.09..+9.97 deg`) by starving cold `20-30 deg` rescues below the `G8` `10 deg` cliff. Replaced by cold-only `V_SCH25_SCL` + `V2_MIRAGE`. | [AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md](../../results/research/AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md) |
| **`HG1_8_B` high-G arm diffusion (`q_hg1 = 8.0 deg/sqrt(s)`)** | Broke cross-bin HMM smoothing and pushed posterior `sigma` (`10.4..14.7 deg`) over the `G8` `10.0 deg` cliff, collapsing `062454` `L_Arm` published solves `26/86 -> 0/86`, flat-lining `R_Arm` for `198 s`, and delaying Ch2 cal `+315 s`. Reverted cleanly. | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| **Stage 3 1-pass MM profile/Laplace arm marginalization (`sigma_prot = 45..80 mm`)** | Regressed `232252 Eq0 L_UA +2.36..+3.33 deg` and `031059 Normal R_UA +0.78..+0.99 deg` via opposite-sign reach-slope cancellation while leaving `230708 Eq0 R_UA` at `41.50 deg`. | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| **`B05V2C5R` bridged-chest speed brake** | Misfired on `6` genuine arm recoveries (`-461 / -786 deg-s` vs `Full`). | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| **Deferring cold Ch2 `calibrate()` past `accept()`** | Starved `5` hanging-arm clips and lost both `231822 R_UA` locks. Replaced by pre-solve snapshot rollback on rejected/held solves. | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| **Loosening `ARM_CH2_SIG_CAL_MAX_DEG = 8.0 deg`, `WinMarg`, `WinHier`** | Loosening to `7.5..9.0 deg` broke `085001` zero-pull (`0.00 -> 9.09 deg`); `WinMarg` regressed `3-5` arms up to `+13.6 deg`; `WinHier` regressed `141406_s07` (`+2.29`) and `232252` (`+2.53`). | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| **`P0-2a` `contraction_pull`, `M2_Prot3D` forward shift, asymmetric `dd` priors** | `P0-2a` starved `141406_LUA` (`81% -> 0%`) and `031059_LUA` (`100% -> 0%`); `M2_Prot3D` worsened `134932 RC=1` (`-17.87 -> -27.56 deg`); asymmetric `dd` blew up `085001` (`+18.2`) and `031059` (`+20.5 deg`). | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| **Wrist-twist 3D grip calibration & single-hand curl-plane SVD** | Pythagorean grip-to-elbow distance is pronation-invariant to `0.64 / 0.26 mm` RMS (`50-200x` below clavicle shift); single-hand curl SVD gave `0.0 s` strict coverage on `062454`/`075537` and `55-77 deg` false planes from moving shoulders. | [LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md](../../results/research/LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md), [ARM_2CH_WAVE4_AND_REF_MOUNT_20261206.md](../../results/research/ARM_2CH_WAVE4_AND_REF_MOUNT_20261206.md) |
| **`10 s` `BgRef` cadence & blanket `sb >= 2` swap kill** | `10 s` cadence broke `085001` cold arm hold (`+7.52 deg`); `sb >= 2` let one `36 s` episode (`001316`) poison arm recovery for 5 min. | [ARM_2CH_WAVE4_AND_REF_MOUNT_20261206.md](../../results/research/ARM_2CH_WAVE4_AND_REF_MOUNT_20261206.md), [DEC6_7_LIVE_FORENSICS_AND_OPEN_ISSUES_20261207.md](../../results/research/DEC6_7_LIVE_FORENSICS_AND_OPEN_ISSUES_20261207.md) |
| **Room-frame `z_fb` slip detection** | In-place `HMD -> CHEST` kicks (`user1 060210-03 @ 190.06 s`) dragged legs down together into false slip wipes. Replaced by relative-to-parent `z_fb` + body-median blame. | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| **Windows Job Objects / `THREAD_MODE_BACKGROUND_BEGIN` & frame-0 `FULL` reset when `arena == null`** | Job Objects / background memory mode stall JVM GC; fabricating frame-0 `FULL` breaks `0 B` lazy allocation and falsely yaw-anchors `START` (`rc = 0`) runs. | [BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md](../../results/research/BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md), [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |

---

## 7. Prior-Art Attribution & Cross-Links

- **Foundational prior art** (see [REFERENCES.md](../../references/REFERENCES.md)): Rauch, Tung & Striebel (1965) fixed-interval smoothing; Dellaert & Kaess (2017) factor graphs; Tolani, Goswami & Badler (2000) 7-DOF arm swivel circle; Morrey & Chao (1976), An, Morrey & Chao (1984), and Van Roy et al. (2005) linearly decreasing elbow carrying angle; Cutti et al. (2005/2006) `20-48%` humeral axial STA; Schmidt (1966) consider-parameter nuisance marginalization; Zhang (2005) Schur complements; Gustafsson (1996) zero-phase `filtfilt`; Rutishauser (1966) cyclic Jacobi.
- **Original SHARK engineering:** `<= 6.0 MiB` zero-alloc `50 Hz / 5-min / 15 s-stride` streaming smoother, `CooperativePacer` (`0.35 ms / 12 ms`), live 2-channel circular-HMM arm solver with `G1..G8` / `G8_NC`, Pythagorean grip-invariance proof, `V_SCH25_SCL` & `V2_MIRAGE` 8-phase block-Schur guards, independent `armEpochLeft`/`armEpochRight`, and relative-to-parent `z_fb` slip attribution.
- **Continue reading:** [Ch 5: Actuator, Spine & Skeleton Output](05_actuator_spine_and_skeleton_output.md) | [Architecture Index](../README.md) | [Human Physics Guide](../HUMAN_PHYSICS_GUIDE.md) | [Code Map](../../CODE_MAP.md)
