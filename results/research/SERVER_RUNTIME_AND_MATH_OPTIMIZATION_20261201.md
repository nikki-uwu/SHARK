# Phase 2 Server Runtime, Flat-Load & Math Optimization Report (`alpha/v1 @ 5705f9bab`)

- **Date:** `2026-12-01`
- **Target Release:** `SlimeVR-Server` branch `alpha/v1 @ 5705f9bab` (full SHA `5705f9bab56f50baf524209606dc6b14a6ca8565`, build stamp `SlimeVR Server 5705f9ba`, `GIT_CLEAN = true`, `9` commits atop tag `v21.1.0-shark-alpha1 @ 1dc83fb63`)
- **Compared Against:** Previous official stable release `SlimeVR-Server alpha/v1 @ 3708b56ab` + Offline Reference v3 (`ref_v3`, `ref_algo_hash = 5242be8aeee4`)
- **Diff Footprint:** `21` files changed (`15` `:server:core` main, `4` `:server:core` test, `1` `:server:desktop` main, `1` `:server:desktop` test), `+4,204 / -805` lines; **`0` new `:server:core` Gradle dependencies**; protected `Bone.kt` and `server/core/build.gradle.kts` completely untouched; `0` non-ASCII bytes; Android API 26 clean.
- **Test Hosts:** Windows 11 (`Ryzen 9 9950X3D`, `64 GiB` RAM, JDK `17.0.21.1+2`) and DGX Spark (`aarch64` GB10, `20` cores, `121.7 GiB` RAM, safe auto-scaling keeping `>= 2` cores free and `:8002` untouched).

---

## 1. Executive Summary & Final Release Scorecard (`5705f9bab` vs `3708b56ab`)

Phase 2 optimized the real-time `~161-200 Hz` SlimeVR pose pipeline, background online workers (`AutoHeadingRecovery`, `LiveSwapMonitor`), the streaming `50 Hz / 5-min` `BackgroundReferenceEstimator`, and shared numerical linear algebra (`IkMath`) **without changing tracking behavior or adding external dependencies**. Every optimization was driven by direct CPU/allocation profiling on real hardware `.slimebin` captures (`065729`, `023041`, `230708`), verified by independent `Model: "pro"` PR reviews, and gated against the full `28`-capture (`10.5545 hr`, `5,992,214`-frame) DGX Spark 11-KPI suite.

### Headline Gains

- **Real-Time Pose Thread (`HumanSkeleton.updatePose`, `60k` real hardware frames):**
  - Real `065729` (walk / bend / lying): **`34.71 -> 24.09 us/tick` (`-30.6%`)**, `p95` **`62.9 -> 39.0 us`**, allocations **`22,278 -> 11,966 B/tick` (`-46.3%`)**.
  - Real `023041` (active / kneeling): **`29.10 -> 21.59 us/tick` (`-25.8%`)**, `p95` **`38.6 -> 28.5 us`**, allocations **`23,126 -> 12,520 B/tick` (`-45.9%`)**.
  - Standalone 50k Soak (`PerformanceAndLeakSoakTest`): steady **`21.553 -> 17.525 us/tick` (`-18.7%`)**, active-reset **`29.736 -> 27.111 us/tick` (`-8.8%`)**, active-reset `p95` **`60.500 -> 43.400 us` (`-28.3%`)**, `p99` **`71.500 -> 48.700 us` (`-31.9%`)**, **`0.000000 mm`** max bone stretch.
- **Hot Pose-Thread Spike & Subnormal Elimination:**
  - `OnlineTrackerPositionEstimator` 1 Hz solve spike: allocations dropped **`152.55 -> 1.18 KB` (`-99.2%`)** (`0.0 B/tick` steady, **`-100%`**); CPU dropped **`97.64-123.11 -> 77.41-83.44 us`** with max spike collapsing from **`1,848.8 us -> 98.3-164.1 us`**.
  - `HighDisturbanceTrackerFilter.stepFrontend`: **`14.75 -> 4.32 us` (`-70.7%`)** on `065729` lying via `1e-20` IEEE-754 subnormal flush-to-zero (`0 B` alloc).
- **Background Online Workers Tamed:**
  - `LiveSwapMonitor.evaluateIfDue`: heap churn collapsed **`27.3-28.2 MB / 5 s -> 22.2-29.3 KB` (`-99.89%` to `-99.92%`)**, unpaced runtime dropped `-7.7%..-16.3%`, execution moved onto sub-ms `CooperativePacer` slices on `ThreadRole.BACKGROUND_SMOOTHER`, and workspace release is race-free for `-Xmx128M`.
  - `AutoHeadingRecovery` / `AutoHeadingOriKotlinNet`: per-cycle heap churn dropped **`557.7 KB` (`8.19 MB` max) -> `6.50 KB` (`7.75 KB` max, `-98.8%`)**, `p95` latency dropped **`65.96 -> 48.40 ms` (`-26.6%`)**, and Linux `AUTO_HEADING_WORKER` now runs at `SCHED_IDLE` / `nice(19)`.
- **`BackgroundReferenceEstimator` Flat-Load Overrun Eliminated:**
  - Unpaced 5-minute window CPU dropped **`-58.9%` to `-66.5%`** (`318.9-424.0 ms -> 131.0-160.7 ms`, **`0.44%-0.54%`** of 1 core averaged over the 30 s stride; `0 B` alloc across `40/40` unpaced solves).
  - Real paced wall-clock dropped **`-58.6%` to `-63.1%`**, eliminating the `230708` win2 **`102.1%` stride overrun** (**`30.62 s -> 12.20 s` = `40.66%` of 30 s stride**).
  - **`0 / 2,781` slices exceeded `0.50 ms`** (all `2,106` warmed slices across 3 warmed windows stayed **`<= 0.380 ms`**), and the lazy `Arena` shrank by `13,458 B` to **`6,800,469 B` (`6.4854 <= 6.50 MiB`; `0 B` when disabled or `< 6T`)**.

### Final Release Gate Scorecard (`alpha/v1 @ 5705f9bab`)

| Verification Gate | Result on `5705f9bab` | Comparison vs `3708b56ab` | Status |
|---|---|---|---|
| **Gradle + Spotless + Full JUnit** (`--rerun-tasks --no-daemon --max-workers=1`) | **`742 / 742` PASS** (`728` `:server:core` / `32` suites + `14` `:server:desktop` / `3` suites; `spotlessCheck` PASS; `4m 7s`) | `+8` new regression tests (`734 -> 742`), `0` failures/skips, `0` new deps | **PASS** |
| **Standalone 50k Soak** (`PerformanceAndLeakSoakTest`, `3/3`) | Steady **`17.525 us/tick`** (`0.02 MB`), Active-Reset **`27.111 us/tick`** (`p95 43.4 / p99 48.7 us`, `0.01 MB`), **`0.000000 mm`** stretch | `-18.7%` steady, `-8.8%` active-reset, `-28.3%` p95, `-31.9%` p99 | **PASS** |
| **CMU `120 Hz` SIL** (`run_cmu_sil_check.py --full`) | **`27 / 27` PASS** (`100.00%` exact passthrough, `0.000 deg` RMSE, `0.000 ms` lag, `0.000 mm` stretch, `3.53 s` wall) | Identical `100.00%` exact passthrough across all 8 regimes | **PASS** |
| **Batch Calibration & `-Xmx128M`** (`--calib-eval --heap-ballast-check`) | **`19 / 19`** real (`0` FA/FR), **`15 / 15`** synth (`max 2.645 cm`), `-Xmx128M` + `45 MB` ballast **`0.83 MB < 6.0 MB`** | **`0` numeric diffs** vs `baseline_shark_v1_calib.json`, elapsed `10.6 -> 9.63 s` (`-9.2%`) | **PASS** |
| **DGX Spark `28/28` 11-KPI Gate** (`10.5545 hr`, `5,992,214` frames, `ref_v3`) | **`6 IMPROVED / 378 UNCHANGED / 0 TRADE-OFF / 0 REGRESSED`** (`has_regression = false`, `173.292 s` wall) | `-7.0%` Spark wall (`186.27 -> 173.29 s`); `0` NaNs, `0` new anomalies, `0.000542 mm` live stretch | **PASS** |
| **Re-Frozen Baseline** (`etalon/baseline_shark_v1.json`) | **`1,420,479 B`**, SHA-256 `E84AC6DF870FF596508AF962F0669BA6E5CB29171792092FA5F695CE6C9E25DE` | **`384 / 384 UNCHANGED`** self-diff (Spark & Win), byte-exact Win == Spark | **FROZEN** |
| **Release Binaries** (`SlimeVR Server 5705f9ba`, `GIT_CLEAN = true`) | JAR `5BF69039...` (`28,906,784 B`), Win ZIP `DC43F793...` (`47.18 MiB`), Linux tar.gz `0E915DCE...` (`156.82 MiB`) | Byte-exact JAR parity across build, both repos, portables, and DGX Spark | **STAGED** |

---

## 2. Objective Open-Source Libraries vs Clean Internal Kotlin Math Trade-Off

Before writing optimization code, we audited `SlimeVR-Server/server/core/build.gradle.kts` and every linear-algebra call site in `tracking/processor/ik/` to decide objectively whether to adopt an external JVM math library (`EJML`, `JOML`, `oJalGo`) or consolidate small-matrix kernels into our internal Kotlin `IkMath.kt`.

### What `:server:core` Ships Today

Only two math packages exist in `:server:core`:
1. **`io.github.axisangles.ktmath`** (in-tree Kotlin multiplatform value classes: `Vector3`, `Quaternion`, `Matrix3`, `EulerAngles`, `Transform`): Float32 value classes tailored for 3D skeletal pose math. Unsuitable for FP64 `6x6` / `9x9` Gram matrices, eigensolvers, or zero-phase IIR filtering; additionally, nullable or non-inlined `-Xvalue-classes` returns box `32 B` on the JVM whenever C2 escape analysis cannot eliminate the wrapper.
2. **`org.apache.commons:commons-math3:3.6.1`** (upstream SlimeVR dependency): Prior to Phase 2, `ik/` called `commons-math3` `EigenDecomposition(Array2DRowRealMatrix(...))` and `SingularValueDecomposition` on hot and periodic paths (`OnlineTrackerPositionEstimator` at 1 Hz on the pose thread -> `152-156 KB/s` heap churn; `IkMath.projectToSo3` inside `LiveSwapMonitor`; `PhysicsProportionsCalibrator` batch).
- Note: `dev.romainguy.kotlin.math` is **not** a dependency of `:server:core`.

### Objective Trade-Off Matrix

| Criterion | (A) Existing Shipped (`ktmath` + `commons-math3`) | (B) External OSS Library (`EJML` / `JOML` / `oJalGo`) | (C) Clean Internal Zero-Alloc `IkMath` (Kotlin) |
|---|---|---|---|
| **Build & Protected File Impact** | `0` new deps (`build.gradle.kts` untouched) | **Breaks `server/core/build.gradle.kts` freeze**; adds `+550..700 KB` to fat JAR and mobile APK | **`0` new deps** (`server/core/build.gradle.kts` completely untouched) |
| **Small `3x3` / `6x6` / `9x9` Zero-GC Ergonomics** | **Poor:** `commons-math3` allocates `RealMatrix` + decomposition objects on every call (`156 KB/s` pose-thread spike); `ktmath` is Float32-only and boxes nullable returns | **Mixed:** `JOML` lacks `6x6`/`9x9` SPD Cholesky and symmetric eigensolvers; `EJML` (`DMatrixRMaj` + `LinearSolverDense`) requires stateful per-thread solver wrappers and adapter boilerplate to avoid per-call allocation | **Optimal:** Direct flat `DoubleArray` in-place kernels (`0 B` heap alloc, `~2 us` `6x6` Jacobi, `< 1e-12` numerical parity) |
| **Android API 26 & R8 Compatibility** | Safe | Requires R8 keep rules and bytecode/reflection audits (`MethodHandles`, `sun.misc`, `java.util.stream`) | **100% API 26 & R8 safe** (plain primitive `DoubleArray` loops, zero reflection) |
| **Upstream SlimeVR Maintainability** | Fragmented across 6 files (duplicate Jacobi, 2x2 SVD, yaw helpers) | Harder upstream PR review (new third-party dependency, license/CVE/mobile size vetting, adapter glue) | **Best:** Single self-contained textbook Kotlin file (`IkMath.kt`), MIT/Apache-2.0 clean, readable by any SlimeVR maintainer |

### Decision & Outcome: **(C) Clean Internal Zero-Alloc `IkMath` Consolidation**

We added **zero** external libraries and consolidated the shared primitives into `IkMath.kt` (`1,512 L`):
- `cyclicJacobiSymmetric(n, aFlat, outEigs, workA, outVFlat?)` (Rutishauser cyclic Jacobi with optional eigenvector output `V` for BCLS `decomposeRawMinusBias`).
- `projectToSo3InPlace(m9, out9, mtm9, workA9, v9, eigs3, tmp9)` (zero-alloc Kabsch / Procrustes `SO(3)` projection replacing `commons-math3` SVD on hot/periodic paths).
- `ZpFilterScratch` (reusable pre-sized scratch workspace for zero-phase `Crit2` / `SVF4` filtering).
- Unified `hmdYawRadFromMat3`, `verticalYawRadFromMat3`, and `svd2x2ScatterInto` shared across `OnlineMountingEstimator`, `BackgroundReferenceEstimator`, `SeatedLyingDriftEstimator`, `OnlineTrackerPositionEstimator`, `BlindTrackerAutoId`, and `PhysicsProportionsCalibrator`.

All real-time and periodic `commons-math3` allocations are now eliminated, while `server/core/build.gradle.kts` remains 100% untouched.

---

## 3. Plain-English Explanation of the Throttling, Flat-Load & Optimization Mechanics

Everything in Phase 2 uses straightforward, predictable engineering mechanisms - zero unsafe memory tricks, zero speculative threads, and zero hidden heuristics. Here is exactly how each piece works in plain language:

### 3.1 Cooperative Sub-Millisecond Micro-Slicing (`CooperativePacer`)

Instead of letting a background solver monopolize a CPU core for `50-400 ms` at a time (which steals cache, power headroom, and scheduler quanta from VR rendering and the `200 Hz` pose thread), long background loops run through `CooperativePacer`:
- **Fixed tiny work slice + voluntary sleep:** Each worker runs for a tiny budget of **`0.35 ms`** (`DEFAULT_BUDGET_NS = 350_000L`), then voluntarily sleeps for **`12 ms`** (`DEFAULT_PARK_NS = 12_000_000L`) using `LockSupport.parkNanos`. That produces a gentle **`~2.2%-2.5%` single-core duty cycle** instead of sudden CPU spikes.
- **Zero-catch-up clock reset across OS oversleeps:** On Windows or Linux under load, a `12 ms` park can wake up `15 ms` or `50 ms` late. `CooperativePacer` resets `sliceStartNs = System.nanoTime()` *after* waking up so it never tries to "catch up" with a long burst after an oversleep.
- **Direct clock check (`maybeYieldNow`) without double-striding:** Previously, inner loops checked an abort counter every N samples *and* `CooperativePacer.maybeYield` had its own internal `checkStride = 64`, multiplying the stride (`64 x 64`) or forcing redundant `nanoTime`/atomic reads on every sample. Phase 2 added zero-alloc `maybeYieldNow(...)` overloads that check the elapsed slice clock immediately once the caller's own lightweight bitmask stride (`(k and 63) == 0` or per-outer-step) fires.
- **Zero-allocation & instant abort:** `CooperativePacer` uses only primitive fields (`0 B/slice` heap allocation) and checks an atomic `solveEpoch` + `Thread.currentThread().isInterrupted` so a VR reset, disable, or shutdown aborts an in-flight solve immediately without corrupting state.

### 3.2 OS Low-Impact Scheduling (Windows & Linux Parity, Android Safe)

Cooperative slicing controls *how long* a background thread works; OS scheduling controls *where and at what priority* the operating system runs it:
- **Windows (`WindowsThreadScheduler`):** On background worker startup, applies Windows 11 **one-shot EcoQoS** (`THREAD_POWER_THROTTLING_STATE`), lowest scheduling priority (**`THREAD_PRIORITY_IDLE = -15`**), and processor affinity pinned to **non-V-Cache / efficiency cores** (dynamically discovered via `GetLogicalProcessorInformationEx`, e.g., CCD1 on a `9950X3D` or E-cores on Intel hybrid CPUs) so VR games keep the 3D V-Cache / P-cores untouched.
- **Linux (`LinuxThreadScheduler`):** Applies **`SCHED_IDLE`** via `sched_setscheduler` (falling back cleanly to `setpriority(..., nice = 19)` if `EPERM`). Phase 2 extended Linux `SCHED_IDLE` / `nice(19)` to cover **both** `ThreadRole.BACKGROUND_SMOOTHER` (`BackgroundReferenceEstimator`, `LiveSwapMonitor`) **and** `ThreadRole.AUTO_HEADING_WORKER` (`AutoHeadingRecovery`), closing the gap where Linux previously left `50 ms` `TinyOri` bursts un-deprioritized.
- **VR Pose Thread & Android Isolation:** The `~200 Hz` `VRServer` pose thread is never throttled or downgraded; `:server:core` speaks only to the tiny `IkThreadSchedulerHook` interface (`0` desktop/JNA imports), keeping Android API 26 builds completely isolated.

### 3.3 Taming `LiveSwapMonitor` (`BlindTrackerAutoId`)

Before Phase 2, `LiveSwapMonitor.evaluateIfDue` ran every 5 seconds during active VR as an unpaced `66-99 ms` burst on `BACKGROUND_IO` (`BELOW_NORMAL -1`), allocating **`27.3-28.2 MB`** of temporary arrays on every single evaluation (`~5.6 MB/s` steady GC churn):
- **`EvalWorkspace` pooling (`-99.9%` heap churn):** Extracted all recurring filter, Kabsch `SO(3)`, hand-sphere, and turning-lock scratch buffers into a single reusable `BlindTrackerAutoId.Companion.EvalWorkspace(minCap = CAP)` pre-sized to the `1,800`-frame (`45 s @ 40 Hz`) ring capacity so ring growth (`400 -> 1,800` frames) never triggers repeated reallocations. Allocations dropped from **`27.3-28.2 MB` -> `22.2-29.3 KB`** per evaluation (`-99.89%` to `-99.92%`).
- **Sub-ms cooperative slicing & `BACKGROUND_SMOOTHER` routing:** Added `CooperativePacer` (`DEFAULT_PACE_CHECK_STRIDE = 1` with inner checkpoints across `extractTrackersSubsampled`, `fitHandActiveSphere`, `solve6DofYawCoupling`, `evalLegTurningLock`, `evalArmTurningLock`, and `dfs`) and routed `swapEvalExecutor` to `ThreadRole.BACKGROUND_SMOOTHER` (`IDLE -15` + EcoQoS / `SCHED_IDLE`).
- **Race-free workspace release (`-Xmx128M` safe):** Batch one-shot calibrations (`FirstTimeSetupCalibrator`) pass `workspace = null` so they never hold a persistent ~4 MB workspace inside stock Electron's `-Xmx128M` heap. Inside `LiveSwapMonitor`, `evalWorkspace` and `workspaceReleaseRequested` are `@Volatile`: `reset()` and `dismiss()` release the workspace non-blockingly via `evalLock.tryLock()` without ever blocking the `200 Hz` pose thread, and `evaluateIfDue` checks `workspaceReleaseRequested` inside `finally` *plus* a second `tryLock()` check right after `evalLock.unlock()` to close any race between release and evaluation completion.

### 3.4 `BackgroundReferenceEstimator` `zpSVF4` Speedup & Slice Flatness

Profiling showed that `zpSVF4` zero-phase filtering consumed **`66.7%-72.9%` (`225-308 ms`)** of every 5-minute background solve, pushing paced wall-clock to **`30.62 s` (`102.1%` of the 30 s stride)** on `230708` win2 - meaning a solve could still be running when the next 30 s stride arrived:
- **Precompute `(dtC, exp(-wn * dtC))` once per sub-segment (`0 B` Arena growth):** Previously, each tracker filtered 12 channels x 4 filter sweeps independently, recomputing `Math.exp(-wn * dtC)` ~19 million times, re-scanning timestamps for gaps 624 times, and reversing arrays in-place 624 times on identical sample timestamps. Phase 2 inverted `streamTrackerToCache` and `streamHmdToCache` to process **sub-segment first**, running `precomputeCrit2SubsegDtAndExp` once per contiguous sub-segment and storing `dtC` in existing `a.filtTExt` and `exp(-wn * dtC)` in existing `a.filtFwd` (**`0 B` added to `Arena`**). That cuts `exp()` evaluations **`48x`** on 12-channel tracker streams and **`12x`** on 3-channel HMD streams.
- **Direct backward pass & inline 2:1 `d2`:** The backward filter sweeps run directly `downTo 0` using the precomputed coefficients (eliminating all in-place array reversals) and emit the 2:1 decimated second derivative `d2` inline during the final pass.
- **Strided abort checks (no double-volatile / double-stride overhead):** Tight inner arithmetic loops now check `(k and 63) == 0 && checkAbort(...)` instead of reading `solveEpoch.get()`, `writeStartSeq.get()`, and `Thread.isInterrupted` twice on every sample, cutting paced work inflation sharply.
- **Top-10 slice-overshoot yield points:** Placed direct-clock `checkAbortNow` / `checkAbortActiveNow` checkpoints at every measured loop that previously overshot `0.35 ms`: `evalArmSphereGrid` (per coarse/fine angle + inlier/median/curvature passes), `runArmControllerFixB` & `smooth1dArmChainAndInject`, `runMountingPassForLatestEpoch` (including `(i and 15) == 0` in the heavy 7-slot angular velocity loop), `solveSpatialFactorGraph`, `runFbPassesSingleSeg` / `runBackwardFuseOnlyForSeg` / `runFbPassesChain` (per grid step instead of per inner `0..8` copy), and before Step 11 `6x6` Jacobi / Step 12 final commit. Result: **`0 / 2,781` slices `> 0.50 ms`**, warmed `maxSlice <= 0.380 ms`, and `230708` win2 paced wall dropped from **`30.62 s` (`102.1%`) -> `12.20 s` (`40.66%` of 30 s stride)**.

### 3.5 Shared Zero-Alloc `IkMath` Linear Algebra

- **`cyclicJacobiSymmetric` (Rutishauser cyclic Jacobi):** Promoted into `IkMath.kt` with optional eigenvector matrix output (`outVFlat`), replacing `commons-math3` `EigenDecomposition(Array2DRowRealMatrix(...))` in `OnlineTrackerPositionEstimator` (1 Hz pose thread + BCLS `decomposeRawMinusBias`) and `PhysicsProportionsCalibrator`.
- **`projectToSo3InPlace` (Kabsch / Procrustes):** Computes exact nearest proper rotation matrix `R in SO(3)` (`det(R) = +1`) via `3x3` symmetric Jacobi on `M^T M` with sign-preserving reflection handling and degenerate fallback, replacing `commons-math3` SVD allocations in `LiveSwapMonitor` / `BlindTrackerAutoId` and `OnlineTrackerPositionEstimator`.
- **Combined 1 Hz Pose-Thread Effect:** Cut `OnlineTrackerPositionEstimator.updateFromSkeleton` 1 Hz spike allocations from **`152.55 KB -> 1.18 KB` (`-99.2%`)** (`125.80 -> 1.12 KB` on `065729`, **`-99.1%`**) and collapsed worst-case 1 Hz solve spikes from **`1,848.8 us -> 98.3-164.1 us`**.

### 3.6 Hot `200 Hz` Front-End Cleanups

- **Eliminating Kotlin `-Xvalue-classes` boxing (and catching a real `kotlinc` bug):** Unpacked tracker `Quaternion`/`Vector3` `(x, y, z, w)` primitives directly at the pose-thread boundary across `OnlineTrackerPositionEstimator`, `AutoHeadingRecovery`, `HighDisturbanceTrackerFilter`, and `HumanSkeleton` (cutting `OnlineTrackerPositionEstimator` steady allocs to **`0.0 B/tick`**, `AutoHeading.ingestPreHeading` **`-67%..-69%`**, `HumanSkeleton.updateTransforms` **`-45.5%`**, and `applyAutoHeadingDownstream` **`-46.7%..-47.8%`**). During this pass, bytecode inspection (`javap -c`) caught a genuine experimental `kotlinc` `-Xvalue-classes` local-register lowering bug when passing unboxed `Quaternion` value-class parameters alongside arrays into a helper, which emitted duplicate `aload` slots. Extracting `HumanSkeleton.applyExtendedSpineAndPelvisPrimitive(...)` using pure primitive `Float` parameters eliminated the compiler bug cleanly (verified via `javap -c` and regression test).
- **Skipping redundant 2nd `headBone.updateWithConstraints(false)`:** In `HumanSkeleton.updatePose()`, stock `headBone.updateWithConstraints(false)` costs `~6.6-7.4 us` and allocates `10,008 B/tick` inside untouched `Bone.kt`. Previously it ran before `applySpineIk` *and* again immediately after `applySpineIk` whenever spine IK was enabled - even on frames where `AnalyticalSmoothSpine` was idle/blended out and did not modify any bone rotation. Adding `IkHeadingManager.didSpineIkModifyBones()` skips the redundant 2nd walk whenever spine IK made no changes, saving **`~6.6-7.4 us/tick` and `10,008 B/tick`** (`~45%` of total pose-thread GC churn) without touching `Bone.kt` - and also eliminating a spurious 1-frame stock `Constraint.kt` `180 deg` `HIP` twist branch-cut bounce on `034031` (see Section 5).
- **`HighDisturbanceTrackerFilter` `1e-20` subnormal FTZ (`-70.7%` lying CPU):** Micro-profiling uncovered a `7.3x` slowdown in `stepFrontend` on quiet lying data (`14.75 us` on `065729` vs `2.01 us` on active `023041`). Decaying causal IIR states in `Crit2Bank` / `Svf4Bank` / `Lp1Bank` drifted into IEEE-754 subnormal (denormal) range (`~1e-308`), triggering ~10x x86 FPU microcode stalls. Flushing decaying states below `DENORMAL_FLUSH_THRESH = 1e-20` (`12+` orders of magnitude below sensor noise, `< 1e-18` output impact) cut `065729` `stepFrontend` from **`14.75 -> 4.32 us` (`-70.7%`, `p50 = 3.00 us`, `0 B`)**.
- **`AutoHeadingOriKotlinNet` one-time `capT = 600` sizing (`-98.8%` worker allocs):** Previously `ensureWorkspace(tLen)` grew its float buffers on every 3.5 s warmup step from `T = 100` to `T = 600`, churning up to `8.19 MB` per cycle (`557.7 KB` avg). Pre-sizing `capT = max(600, tLen)` once on first inference plus reusing per-cycle scratch arrays in `AutoHeadingRecovery.runInferenceCycleOnce` dropped worker allocations **`-98.8%`** (`557.7 KB -> 6.50 KB` avg, `8.19 MB -> 7.75 KB` max).
- **`HmdRecenterGuard` flat primitive `FloatArray` `snapQ4`/`prevSnapQ4`:** Replaced per-tracker quaternion object snapshots with flat primitive `FloatArray(IMU_SNAP_CAP * 4)` buffers (`System.arraycopy` on tick rollover), keeping `HmdRecenterGuard.update` at **`0.20-0.23 us/tick`** and `0.0 B` on `065729`.

---

## 4. Full Before (`3708b56ab`) vs After (`5705f9bab`) Verified Benchmark Tables

All release numbers below were measured against the clean release fat JAR `dist/slimevr.jar` (`SlimeVR Server 5705f9ba`, `28,906,784 B`, SHA-256 `5BF69039...`).

### 4.1 Standalone 50k Tick Soak (`PerformanceAndLeakSoakTest`, `3/3` PASS)

| Metric | Before (`3708b56ab`) | Release (`5705f9bab`) | Delta | Gate |
|---|---:|---:|---:|---|
| Steady 50k full pipeline (`us/tick`) | 21.553 | **17.525** (`876.2 ms`) | **-18.7%** | `< 30.0` PASS |
| Steady `StrapActive` / `StrapLockedSVF` (`us/tick`) | - | **1.765 / 1.396** | - | PASS |
| Steady `DisabledShortCircuit` (`us/tick`) | 0.024 | **0.026** | +0.002 | `< 0.25` PASS |
| Steady heap delta / max bone stretch | `0.01 MB` / `0.000000 mm` | **`0.02 MB`** / **`0.000000 mm`** | exact | PASS |
| Active-reset 50k avg (`us/tick`) | 29.736 | **27.111** (`1,390.0 ms`, `svfUpdates=54,658`) | **-8.8%** | `< 30.0` PASS |
| Active-reset `p95` / `p99` (`us/tick`) | 60.500 / 71.500 | **43.400 / 48.700** (`max 632.9`) | **-28.3% / -31.9%** | PASS |
| Active-reset heap delta / max bone stretch | `0.00 MB` / `0.000000 mm` | **`0.01 MB`** / **`0.000000 mm`** | exact | PASS |

### 4.2 Real-Time Online Front-End & Background Online Workers (50k Soak + 60k Real Frames, `-Xmx2G`)

| Workload / Entry Point | Before `3708b56ab` avg / p95 / p99 (us) | Release `5705f9bab` avg / p95 / p99 (us) | CPU Delta | Before avgB / maxB | Release avgB / maxB | Alloc Delta |
|---|---:|---:|---:|---:|---:|---:|
| Synthetic 50k Active-Reset `HumanSkeleton.updatePose` | 29.06 / 51.0 / 83.6 | **23.95 / 42.3 / 129.2** (`p50=18.1`) | **-17.6%** | 22,226.5 / 130,680 | **12,276.6 / 26,960** | **-44.8%** |
| Real `065729` `HumanSkeleton.updatePose` (walk/bend/lie) | 34.71 / 62.9 / 85.7 | **24.09 / 39.0 / 59.8** (`p50=19.8`) | **-30.6%** | 22,278.1 / 175,528 | **11,966.4 / 27,224** | **-46.3%** |
| Real `023041` `HumanSkeleton.updatePose` (active/kneel) | 29.10 / 38.6 / 57.7 | **21.59 / 28.5 / 40.1** (`p50=20.2`) | **-25.8%** | 23,126.3 / 183,568 | **12,520.0 / 92,384** | **-45.9%** |
| BG: `AutoHeading.runInferenceCycleOnce` (`023041`, active) | 53,557 / 65,958 / 66,999 | **54,413* / 48,400 / 149,793** (`p50=46,714`) | **-26.6% p95** | 557,683 / 8,186,240 | **6,499.4 / 7,752** | **-98.8%** |
| BG: `AutoHeading.runInferenceCycleOnce` (`065729`, skip) | 289.5 / 740.9 / 777.5 | **251.9 / 393.8 / 541.0** (`p50=210.1`) | **-13.0% / -46.8% p95** | 586.0 / 592 | **576.0 / 576** | -1.7% |
| BG: `LiveSwapMonitor.evaluateIfDue` (`065729`, unpaced probe) | 68,046 / 95,927 / 99,028 | **56,929 / 77,976 / 92,940** (`p50=59,293`) | **-16.3%** | 27,336,212 / 28,812,792 | **29,259.7 / 251,536** | **-99.89%** |
| BG: `LiveSwapMonitor.evaluateIfDue` (`023041`, unpaced probe) | 66,440 / 74,986 / 96,618 | **61,348 / 63,156 / 63,497** (`p50=62,303`) | **-7.7%** | 28,235,820 / 28,705,184 | **22,154.0 / 22,400** | **-99.92%** |

`*` One OS/JIT `790.3 ms` outlier inside `n = 107` calls skewed the mean while median (`46.71 ms`) and `p95` (`48.40 ms`) dropped `-26.6%`.

### 4.3 Per-Subsystem `200 Hz` Hot-Tick Breakdown & Direct Micro-Probes (`023041` / `065729`, `60k` Ticks)

| Subsystem / Micro-Probe | Before `023041` / `065729` avg (us) | Release `023041` / `065729` avg (us) | Before `023041` / `065729` avgB | Release `023041` / `065729` avgB | Notes |
|---|---:|---:|---:|---:|---|
| `HmdRecenterGuard.update` | 0.20 / 0.24 | **0.20 / 0.23** | 32.0 / 0.0 | 32.0 / **0.0** | Flat `snapQ4` (`0 B` on `065729`) |
| `AutoHeading.ingestPreHeading` | 1.49 / 1.74 | **1.44 / 1.52** | 140.5 / 141.5 | **43.2 / 46.8** | **-69% / -67% allocs** |
| `OnlineTrackerPos.updateFromSkel` (steady) | 1.05 / 0.89 | 1.26 / 1.01 | 32.0 / 32.0 | **0.0 / 0.0** | **-100% allocs** (`0 B` steady) |
| `OnlineTrackerPos.updateFromSkel` (1 Hz solve) | 97.64 / 123.11 | **77.41 / 83.44** | 152,550 / 125,795 | **1,181 / 1,120** | **-99.2% / -99.1% allocs**; max `98.3 / 164.1 us` (was `1,848.8 us`) |
| `OnlineMounting.ingestFromSkeleton` | 0.42 / 0.47 | **0.42 / 0.41** | 0.0 / 0.0 | **0.0 / 0.0** | Zero-alloc |
| `BgRef.ingestFromSkeleton` | 0.65 / 0.72 | **0.52 / 0.53** | 0.0 / 0.0 | **0.0 / 0.0** | Zero-alloc (`-19.7% / -26.3%` CPU) |
| `SessionShiftDetector.ingest` | 0.32 / 0.03 | **0.31 / 0.03** | 0.0 / 0.0 | **0.0 / 0.0** | Zero-alloc |
| `LiveSwapMonitor.ingest` | 0.08 / 0.09 | **0.08 / 0.08** | 0.0 / 0.0 | **0.0 / 0.0** | Zero-alloc |
| `HumanSkeleton.updateTransforms` | 0.57 / 0.67 | **0.53 / 0.54** | 704.0 / 704.0 | **384.0 / 384.0** | **-45.5% allocs** |
| `applyAutoHeadingDownstream` (ALL) | 5.50 / 5.98 | 5.91 / **5.61** | 375.1 / 431.4 | **200.0 / 225.4** | **-46.7% / -47.8% allocs** |
| `updateBones` + `headBone.updateWithConstraints` | 6.63 / 7.37 | **6.65 / 6.64** | 10,008 / 10,008 | 10,008 / 10,008 | Runs **1x** instead of 2x when `!didSpineIkModifyBones()` (**-10,008 B/tick** saved) |
| `AnalyticalSmoothSpine.update` | 1.87 / 1.22 | **1.85 / 1.10** | 0.0 / 0.0 | **0.0 / 0.0** | Zero-alloc, `0.000000 mm` stretch |
| `HumanSkeleton.updateComputedTrackers` | 0.65 / 0.67 | **0.64 / 0.66** | 0.0 / 0.0 | **0.0 / 0.0** | Zero-alloc |
| `LegTweaks.tweakLegs` | 1.18 / 1.29 | **1.17 / 1.19** | 752.0 / 725.2 | 752.0 / 725.2 | Stock untouched |
| *Direct:* `HighDisturbance.stepFrontend` | 2.01 / **14.75** | 2.44 / **4.32** (`p50=3.00`) | 0.0 / 0.0 | **0.0 / 0.0** | **-70.7%** on `065729` lying (subnormal FTZ `1e-20`) |
| *Direct:* `HighDisturbance.stepDobKf` | 0.86 / 0.59 | 0.86 / **0.54** | 0.0 / 0.0 | **0.0 / 0.0** | Zero-alloc |
| *Direct:* `OnlineTrackerPos.solveAndCheckGreen` | 77.00 / 100.12 | **57.08 / 56.43** | 152,782 / 155,888 | **1,200 / 1,200** | **-25.9% / -43.6% CPU**, **-99.2% allocs** |
| *Direct:* `SeatedLyingDrift.computeStftRatioDcPost(2048)` | 15.63 / 23.56 | **15.59 / 16.03** | 0.0 / 0.0 | **0.0 / 0.0** | **-32.0%** on `065729`, zero-alloc |

### 4.4 `BackgroundReferenceEstimator` Full 5-Minute Real Windows (`4` Windows, `2,781` Paced Slices, `40` Unpaced Solves)

| Window | Unpaced Before -> Release (ms) | Unpaced Delta | Paced Wall Before -> Release (ms) | % of 30 s Stride (Before -> Release) | PacerWork Before -> Release (ms) | Slice p50 / p95 / p99 / max Release (ms) | `> 0.50 ms` Slices (Before -> Release) | Unpaced / Paced Allocs | Arena (MiB) |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|
| `065729` win1 (320s) | 318.9 -> **131.00** | **-58.9%** (`0.4367%` core) | 25,481 -> **10,554.3** | 84.9% -> **35.18%** | 566.9 -> **236.88** (`Duty 2.24%`) | 0.350 / 0.354 / 0.365 / 0.459 | 1 -> **0** (`675` slices) | `0 B` / **`0.0 B/slice`** (`0/675`) | `6.4854` |
| `065729` win2 (700s) | 423.4 -> **144.06** | **-66.0%** (`0.4802%` core) | ~29,000 -> **10,611.9** | ~96.7% -> **35.37%** | ~645 -> **238.55** (`Duty 2.25%`) | 0.350 / 0.354 / 0.357 / **0.380** | 0 -> **0** (`680` slices) | `0 B` / `1.3 B/slice` (`1/680`, `896 B`*) | `6.4854` |
| `230708` win1 (350s) | 407.0 -> **136.34** | **-66.5%** (`0.4545%` core) | ~27,500 -> **10,134.4** | ~91.7% -> **33.78%** | ~615 -> **228.05** (`Duty 2.25%`) | 0.350 / 0.354 / 0.356 / **0.361** | 0 -> **0** (`650` slices) | `0 B` / **`0.0 B/slice`** (`0/650`) | `6.4854` |
| `230708` win2 (900s, 2 resets) | 424.0 -> **160.66** | **-62.1%** (`0.5355%` core) | 30,617 -> **12,198.0** | **102.1% (OVERRUN)** -> **40.66%** | 682.7 -> **272.39** (`Duty 2.23%`) | 0.351 / 0.355 / 0.357 / **0.376** | 0 -> **0** (`776` slices) | `0 B` / **`0.0 B/slice`** (`0/776`) | `6.4854` |

`*` One `896 B` allocation appeared on `1 / 2,781` paced slices (`065729` win2, first window with `obsSlots = 3`); `40 / 40` unpaced solves and `2,780 / 2,781` paced slices allocated **`0 B`**.

### 4.5 Release Artifacts & Frozen Baselines (`alpha/v1 @ 5705f9bab`)

| Artifact | Exact Size | Exact SHA-256 |
|---|---:|---|
| Release Fat JAR (`dist/slimevr.jar`, Win == Spark == Portables) | `28,906,784 B` (`27.57 MiB`) | `5BF69039863DF0AA754414CC274314D9ADD35A433D1439CB42769E147609B0BC` |
| Windows Portable (`SlimeVR_Custom_Portable_5705f9ba.zip`) | `49,476,642 B` (`47.18 MiB`) | `DC43F793B46402B79C8B0C494521D0079F518D1CF19FF55BD32F63E6118232C4` |
| Linux `x64` Portable (`SlimeVR_Custom_Portable_Linux_x64_5705f9ba.tar.gz`) | `164,442,754 B` (`156.82 MiB`) | `0E915DCE9A1AACB274FAD06050FC4147053304A2FAFADE1A9886C4DB930B39A9` |
| Bundled `app.asar` (`resources/app.asar`, 72 pure-JS packages) | `44,994,818 B` (`42.91 MiB`) | `3E77DAD6618022798DA519EF54E986CF3D7AC073E917BA51C057BE713A3C1BCB` |
| Re-Frozen `etalon/baseline_shark_v1.json` (`28/28`, `5705f9ba` + `ref_v3`) | `1,420,479 B` | `E84AC6DF870FF596508AF962F0669BA6E5CB29171792092FA5F695CE6C9E25DE` |
| Frozen `etalon/baseline_shark_v1_calib.json` (`0` numeric diffs) | `29,596 B` | `F68699F7EBE6939B30231FF8607A17907E4CAE7127836EC78FADB7A0073C0976` |

---

## 5. Independent `Model: "pro"` PR Review & `28/28` Spark Parity Audit

### 5.1 Independent PR Reviews (`3B-1`, `3B-2`, `3C`, `3D` -> **APPROVED**)

Following [REVIEWER_PLAYBOOK.md](../../engineering_review/REVIEWER_PLAYBOOK.md) and [CHECKLIST.md](../../engineering_review/CHECKLIST.md), independent read-only `Model: "pro"` reviewers audited Track A (`3B-1`) and Track B (`3B-2`) across all 5 lenses (`L1-L5`):
- **Stage 3B-2 (Track B - `BackgroundReferenceEstimator`, `CooperativePacer`, `LinuxThreadScheduler`):** **APPROVED** cleanly with zero `FIX NEEDED` defects (`0 B/slice` verified, `< 1e-12`/`< 1e-10` `zpSVF4` gap-handling parity verified, `Arena <= 6.50 MiB` verified, Android API 26 clean).
- **Stage 3B-1 (Track A) -> Stage 3C Hardening Fixes -> Stage 3D Re-Review (`APPROVED`):** Caught two subtle concurrency/dropout edge cases that were fixed cleanly in Stage 3C and verified by a fresh `Model: "pro"` hunk re-review (`3D` **APPROVED**):
  1. **Stale `rAdjLatest` cache on reset or single-tracker RF dropout (`OnlineTrackerPositionEstimator.kt`, `AutoHeadingRecovery.kt`):** Zeroed `rAdjLatest` on full reset, invalid input, and stale (`ageMs > MAX_AGE_MS`) per-slot RF dropout, and switched `AutoHeadingRecovery` to validate each slot's `SO(3)` column-2 entries (`rAdj[rOff + 2/5/8]` finite and non-zero) individually so a single dropped tracker falls back to fresh `tracker.getRotation()` on recovery tick 0 even while slot 0 remains populated. Covered by permanent regression test `Round2AuditFixesTest.testTrackA_RAdjLatestZeroedOnResetAndDropoutFallback`.
  2. **`LiveSwapMonitor` concurrent workspace release visibility & post-unlock race (`BlindTrackerAutoId.kt`):** Marked `evalWorkspace` `@Volatile`, stopped clearing `workspaceReleaseRequested` at `evaluateIfDue` entry (clearing it only once `evalWorkspace = null` actually executes in `finally`), and added a post-unlock `if (workspaceReleaseRequested && evalLock.tryLock())` check closing the narrow race where `tryReleaseWorkspaceNonBlocking()` fires just before `evalLock.unlock()`. Covered by permanent regression test `BlindTrackerAutoIdTest.testTrackA_LiveSwapMonitorConcurrentWorkspaceReleaseAndVisibility`.

### 5.2 Complete Root-Cause Audit of the `28/28` Spark 11-KPI Parity Run (`6 IMPROVED / 378 UNCHANGED / 0 REGRESSED`)

Running the final release JAR `dist/slimevr.jar` (`5BF69039...`) on DGX Spark across all `28 / 28` captures (`10.5545 hr`, `5,992,214` frames, `173.292 s` wall, `-7.0%` faster than `186.27 s` on `3708b56ab`) against the prior `3708b56ab` baseline (`4E607346...`) produced **`has_regression = false`**, **`6 IMPROVED / 378 UNCHANGED / 0 TRADE-OFF / 0 REGRESSED`** (`Core 6/123/0/0`, `Ext 0/255/0/0`), **`0/0` NaNs**, **`0.000000 mm`** max ref stretch, **`0.000542 mm`** max live stretch (`< 0.01 mm`), and **`0` new anomalies** across all structural invariants (`unexplained_flips = 1`, `lockups = 0`, `spikes = 6`, `causal_yaw = 1,362`, `top1 = 4`).

Every single one of the `6 / 384` non-zero corpus deltas improved strictly and was traced to exact frame/line cause:

| # | Corpus KPI Key | Before (`3708b56ab`) | Release (`5705f9bab`) | Delta | Affected Captures | Verified Root Cause |
|---|---|---:|---:|---:|---|---|
| 1 | `KPI-8 \| kpi8_false_alarm_count` | `89.0` | **`87.0`** | **`-2.0`** | `231106` (`4->3`), `065729` (`17->16`) | Harmless `< 1e-12` FP boundary flip in zero-alloc `IkMath.projectToSo3InPlace` vs `commons-math3` SVD inside `LiveSwapMonitor` on two borderline sofa-drop/bed-lying frames. |
| 2 | `KPI-8 \| kpi8_swap_flag_frames` | `178,412.0` | **`175,987.0`** | **`-2,425.0`** | `231106` (`-1,629`), `065729` (`-796`) | Same two borderline `LiveSwapMonitor` events above. |
| 3 | `KPI-8 \| kpi8_swap_rising_events` | `67.0` | **`65.0`** | **`-2.0`** | `231106` (`3->2`), `065729` (`17->16`) | Same two borderline `LiveSwapMonitor` events above. |
| 4 | `KPI-11 \| kpi11_c0_live_flip_ge_25deg` | `317.0` | **`309.0`** | **`-8.0`** | `034031` (`83->75`) | **Benign behavioral win (frame-verified):** Skipping redundant 2nd `headBone.updateWithConstraints(false)` when `!didSpineIkModifyBones()` (`HumanSkeleton.kt:586`) avoids a spurious 1-frame `120.01 deg` stock non-idempotent `Constraint.kt` `180 deg` `HIP` twist branch-cut bounce at `f=12762..12763` (`t=79.19 s`, `rc=0`, 4 bones x 2 frames). |
| 5 | `KPI-11 \| kpi11_c0_step_err_ge_10deg` | `506.0` | **`496.0`** | **`-10.0`** | `034031` (`93->83`) | Same single `034031` `f=12762..12763` `Constraint.kt` `HIP` bounce elimination (5 bones: `HIP`, `L_THIGH`, `R_THIGH`, `R_SHIN`, `R_FOOT` x 2 frames). |
| 6 | `KPI-11 \| kpi11_n_step_ge_40deg` | `298.0` | **`292.0`** | **`-6.0`** | `034031` (`72->66`) | Same single `034031` `f=12762..12763` `Constraint.kt` `HIP` bounce elimination (3 bones: `HIP`, `R_THIGH`, `R_SHIN` x 2 frames). |

Frame-by-frame inspection of `034031` (`34,810` frames) confirmed that **all 14 estimator state channels** (`applied_yaw_deg`, `target_yaw_deg`, `ah_state_code`, `live_flags`, `floor_gain`, `n_green`, `u_hat_live`, `edge_min_eig`, `online_mount_deg`, `seated_applied_deg`, `seated_est_dpm`, `hd_weight`, `svf_node_info`, `leg_tweaks_blend`) are **`0.000000000` bit-identical** across all `34,810` frames, and every remaining per-recording micro-delta across all 28 captures is `<= 0.0001` (`1e-4` deg/cm FP rounding).

Accordingly, `etalon/baseline_shark_v1.json` was cleanly re-frozen on `SlimeVR-Server alpha/v1 @ 5705f9bab` (`1,420,479 B`, SHA-256 `E84AC6DF870FF596508AF962F0669BA6E5CB29171792092FA5F695CE6C9E25DE`), passing **`384 / 384 UNCHANGED`** (`0` non-zero deltas) self-diff on both DGX Spark and Windows with byte-exact cross-host SHA-256 parity.
