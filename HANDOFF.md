# Master Handoff - SHARK `alpha/v1` (`2e5b10da0` + `ref_v3_1` / Live Per-Arm 6-DoF Controller Recovery)

**Date:** `2026-12-02 CET` | **Workspace:** `E:\Development\SlimeVR\` (`SlimeVR-Server` + `Inverse Kinematic Heading Recovery\`)
Read this file + [CODE_MAP.md](CODE_MAP.md) + [engineering_review/AGENT_BRIEF.md](engineering_review/AGENT_BRIEF.md) to orient fast. Full phase history (`Phase 0-35`) and falsified experiments live in [progress.md](progress.md) and [LESSONS_LEARNED.md](LESSONS_LEARNED.md).

---

## 1. Executive Snapshot (`alpha/v1 @ 2e5b10da0` + `ref_v3_1`, Official Portable Release `2e5b10da`)

- **Current `alpha/v1` Tip & Official Release:** **`SlimeVR-Server alpha/v1 @ 2e5b10da0`** (`2e5b10da04da9df6ed9d802ff81b634f05d27406`, `11` files `+5,511/-1,265` atop `1bf8bc88f`) ships live per-arm 6-DoF VR controller circular-HMM heading recovery (`ref_v3_1`) with 8-layer defensive guards (`G1..G8`), unobserved/diverged-`CHEST` gating (`chestCredible`), strict `0/1/2`x`0/1/2` per-arm independence, `armWalkReleaseZero` removal, unexcited `calEdgeYaw[6,7]` zero-lock removal, `bgLiveDiag[7,8]=0` bumpless conservation handoff + upright posture HOLD, HotSpot `< 8,000 B` `stepPacked` JIT decomposition, and the `AnalyticalSmoothSpine.kt:679` `P2` dual-chest arm-restore fix (`Model: "pro"` PR **`APPROVE`**), paired with `.slimebin` frame-flag controller prescan + `setFallbackTrackersOverride` parity in `SHARK` replay runners (`tools/EtalonReplayRunner.java`, `tools/RefSeededReplayRunner.java`). Verified green across clean Gradle/JUnit (`777/777`), standalone 50k soak (`17.615 / 24.203 us/tick`, `0.000000 mm` stretch), flat-load Arena (`6.4979 <= 6.50 MiB`, `-380 B` net shrink, `0 B/tick` ingest, `0 B/slice` solve, `maxSlice = 0.387-0.404 ms`), `-Xmx128M` `--calib-eval` (`19/19` real, `15/15` synth, `0.84 < 6.0 MB`, `0` numeric diffs), `27/27` `120 Hz` CMU SIL, Replay Viewer Equalize W1/W2 (`023041` `0.370/0.441` & `1.448/0.258 deg`), and full `28/28` (`10.5545 hr` / `5,992,214` frames) Spark 11-KPI diff (`63 IMPROVED / 260 UNCHANGED / 35 TRADE-OFF / 26 REGRESSED`, `0` genuine physical regressions; `r_lock_yaw 32.61 -> 42.83%`, `target_zero_bleed -92.8%`, `E_end_xyz p95 32.41 -> 25.73 cm`) + baseline re-freeze self-diff (`384/384 UNCHANGED`, `has_regression = false`, `max_abs_delta = 0.0`, `187.53 s` wall).
- **Repositories:**
  - `SlimeVR-Server`: `alpha/v1 @ 2e5b10da0` (`12` commits atop `v21.1.0-shark-alpha1 @ 1dc83fb63`, `53` off `v21.1.0 @ c11dc54ed`, synced with `origin/alpha/v1` `https://github.com/nikki-uwu/SlimeVR-Server`, `upstream` push disabled; `feat/unified-slimevr-v1 @ 57b4022cb` untouched). Includes Stage 2 (`1b5ab76de`), Stage 3A (`fbe730047` + `03927d204`), fast JUnit + `!pauseTracking` guard (`c99685053`), Shot-4 `AutoHeadingRecovery` fixes (`86f57c0e3`), Change #1 pre-lock `0.25x` non-upright `E0` bootstrap (`f0112dd44`), the Flat-Load Background Compute Layer (`e6c547d72`), the **Background Reference Estimator** (`3708b56ab`), **Phase 2 Server Runtime & Math Optimization** (`5705f9bab`), **Downstream Shoulder-Bone Sync & Two-Pass Arm Double-Clamp Fix** (`5f7581c44`), **Mandatory Post-Round Fix #1: 6T Waist-Slot Parity, `chestTrackerBone` Offsets & Single-Pass Spine/Lower-Body Constraints** (`1bf8bc88f`), and **Live Per-Arm 6-DoF Controller Circular-HMM Heading Recovery** (`2e5b10da0`).
  - `SHARK` (`main`): `28` curated `.slimebin` captures in `sessions_highrate/` (`10.5545 hr` / `5,992,214` frames), Offline **`Reference v3.1`** (`ref_v3_1`, `ref_algo_hash = b3afdd300501`, physical log-space 1D circular `S^1` Forward-Backward HMM arm closure), Wave 1+2 accelerated `SHARK/tools/` (`df83d9c`), `tools/EtalonReplayRunner.java` & `tools/RefSeededReplayRunner.java` wired with `.slimebin` frame-flag controller prescan + `setFallbackTrackersOverride`, `probe.bgRef`, `SwapObserverWorker`, `BgRefProducerWorker`, & `didSpineIkModifyBones()`, interactive replay/divergence viewer (`tools/shark_replay_viewer.{py,html}`, `4dd5571`), upfront attribution catalog ([references/REFERENCES.md](references/REFERENCES.md)), and permanent research reports including [LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md](results/research/LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md), [SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md), [SIMULATION_PIPELINE_SPEEDUP_20261201.md](results/research/SIMULATION_PIPELINE_SPEEDUP_20261201.md), [BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md](results/research/BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md), [TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md](results/research/TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md), [KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md](results/research/KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md), and [023041_HEADING_AND_STILLNESS_AUDIT_20261130.md](results/research/023041_HEADING_AND_STILLNESS_AUDIT_20261130.md).
- **Staged Release Artifacts (`SlimeVR Server 2e5b10da`, `GIT_CLEAN = true`):**
  - Fat JAR (`SlimeVR-Server\dist\slimevr.jar` & `Inverse Kinematic Heading Recovery\dist\slimevr.jar`, byte-exact Windows == Spark): **`28,935,051` B** (`27.59 MiB`), SHA-256 `D0D6C1EA6468441A1128DD36A111076FE70747AD805B2C6EF84CEE23539EDEFC`.
  - Windows Portable (`SlimeVR-Server\dist\SlimeVR_Custom_Portable_2e5b10da.zip`): **`49,504,876` B** (`47.21 MiB`), SHA-256 `CAAD9F8311C899F5D4A5D1CB59E0105ACE9CF1E64C7F438AFFFBDB6EA3503797`.
  - Linux `x64` Portable (`SlimeVR-Server\dist\SlimeVR_Custom_Portable_Linux_x64_2e5b10da.tar.gz`): **`164,474,568` B** (`156.86 MiB`), SHA-256 `F279053E48ED4E5DE4D385B60B248E489700BD2ADB0B11768B3D15B5C04C1EFC`.
  - Unpacked `SlimeVR_Custom_Portable\resources\app.asar`: **`44,994,818` B**, SHA-256 `3E77DAD6618022798DA519EF54E986CF3D7AC073E917BA51C057BE713A3C1BCB` (`first_time_setup_robot.gif` `7,983,771` B, unchanged).
  - Bundled weights [auto_heading_ori_weights.bin](../SlimeVR-Server/server/core/src/main/resources/ik/auto_heading_ori_weights.bin): **`2,635,036` B**, SHA-256 `7F73D3C10910FF61B97E266098A5AC1F5FA90E8003F12958F5C0BAA0CD62E674` (CMU-only, 100% MIT/Apache-2.0 clean).
- **Frozen Reference Baselines (`etalon/`):**
  - `etalon/baseline_shark_v1.json`: **`1,410,243` B**, SHA-256 `20B0D06E17FAABA60ADF65B940588E3D308F5C9FA6D7D184DB59BD6889DCF4A9` (`28/28` captures, `5,992,214` frames, `10.5545 hr`, `REF_ALGO_VERSION = "ref_v3_1"`, `ref_algo_hash = b3afdd300501d641771fc5c8a630e696695a3fcc966b86e4aa7e60be5f0d51ac`, `server_version = "2e5b10da"`, re-frozen in `190.18 s` on official release `alpha/v1 @ 2e5b10da0` `dist/slimevr.jar` `D0D6C1EA...DEFC`; live Spark self-diff **`384/384 UNCHANGED`**, `has_regression = false`, `max_abs_delta = 0.0`, `187.53 s` wall, `28/28` `.ref.npz` cache HITs in `0.007 s`, `0` NaNs, `0.000520 mm` live / `0.000000 mm` ref stretch; byte-exact Spark == Windows SHA-256 parity across `etalon/baseline_shark_v1.json`, `dist/slimevr.jar`, and `31.7772 GiB` `.ref.npz` caches).
  - `etalon/baseline_shark_v1_calib.json`: **`29,596` B**, SHA-256 `F68699F7EBE6939B30231FF8607A17907E4CAE7127836EC78FADB7A0073C0976` (`0` numeric/algorithmic diffs on `2e5b10da0`).
- **Verified Gates (`2e5b10da0` + `ref_v3_1`):**
  - **Gradle & JUnit (`spotlessCheck :server:core:test :server:desktop:test :server:desktop:shadowJar --rerun-tasks --no-daemon --max-workers=1`):** **`777/777` PASS** across `38` suites (`763` `:server:core` / `35` suites incl. `18/18` `LivePerArmControllerTrackingTest`, `25/25` `BackgroundReferenceEstimatorTest`, `21/21` `AutoHeadingRecoveryTest`, `15/15` `AnalyticalSmoothSpineTest`, `3/3` `PerformanceAndLeakSoakTest` + `14` `:server:desktop` / `3` suites, `spotlessCheck` PASS, `0` fail, `0` skip, `0` non-ASCII bytes, Android API 26 clean, `0` new `:server:core` deps, `0` hot-path boxing, all hot methods `< 8,000 B` [`stepPacked` `4,576 B`, `runArmControllerHmmV31` `7,410 B`, `evalArmBinLogLik` `4,492 B`, `stepBackgroundHeadingFusion` `3,683 B`], `Model: "pro"` PR **`APPROVE`**).
  - **Standalone 50k Soak (`PerformanceAndLeakSoakTest`, `3/3` PASS) & Flat-Load BgRef Footprint:** **`17.615 us/tick`** steady (`+0.01 MB`) / **`24.203 us/tick`** active-reset (`p95 = 27.7 us`, `p99 = 45.8 us`, `+0.01 MB`, **`0.000000 mm`** max bone stretch); `BackgroundReferenceEstimator` lazy `Arena = 6,800,029 B` / `total = 6,813,547 B` (**`6.4979 MiB <= 6.50 MiB`**, `-380 B` net shrink vs `1bf8bc88f`; `0 B` disabled or `< 6T`), `0 B/tick` ingest (`0.73-0.83 us/tick`), `0 B/slice` solve (`ThreadMXBean`), warmed `maxSlice = 0.387-0.404 ms <= 0.50 ms`.
  - **`--calib-eval --heap-ballast-check` & `-Xmx128M` (Windows JDK 17 verified on clean `2e5b10da`):** **`19/19`** real slices PASS (`0` FA/FR), **`15/15`** synthetic statures (`1.50..2.00 m`, `-0.15/+0.00/+0.15 m` floor shifts, `max = 2.645 cm`), `-Xmx128M` child JVM w/ `45.00 MB` live ballast PASS (`retainedDelta = 0.84 MB < 6.0 MB`), `0` numeric/algorithmic diffs vs `baseline_shark_v1_calib.json`.
  - **CMU `120 Hz` SIL (`run_cmu_sil_check.py --full` on clean `2e5b10da`):** **`27/27` PASS** (`100.00%` exact passthrough, `0.000 deg` RMSE, `0.000 ms` lag, `0.000 mm` stretch).
  - **Spark `28/28` Continuous 11-KPI Diff, Re-Freeze & Replay Equalize (`2e5b10da0` + `ref_v3_1`, `10.5545 hr` / `5,992,214` frames):** Against `1bf8bc88f` (`41BAAC25...`), scored **`63 IMPROVED / 260 UNCHANGED / 35 TRADE-OFF / 26 REGRESSED`** (`0` genuine physical regressions; `r_lock_yaw 32.61 -> 42.83%`, `target_zero_bleed 40,160 -> 2,910` frames `-92.8%` with `L_UA/R_UA` `0/0`, `E_end_xyz p95 32.41 -> 25.73 cm`, `unexplained_causal_yaw 1,573 -> 1,220 [-353]`, `KPI-7` sit/lie `hold_*` `100% UNCHANGED`, `074153 qstand 12.404 -> 0.000`, `023041 L_UA 20.69 -> 0.73 / R_UA -9.38 -> +0.34 / r_lock 10.6 -> 80.3%`, `072652 L_UA 35.49 -> 9.25 / R_UA -15.71 -> -3.20 / r_lock 36.3 -> 61.3%`, `103616 L_UA 34.20 -> 9.39 / R_UA -13.76 -> -5.04 / r_lock 6.7 -> 53.3%`, `004611` 6.1-min freeze `0.00 deg` pull, `105837` 0-ctrl `<= 0.0004 deg`); Equalize smoke on `023041` W1 `L_UA max 0.370 / R_UA max 0.441 deg` (was `+20.24 / -7.75 deg`), W2 `L_UA max 1.448 / R_UA max 0.258 deg` (was `+16.91 / -6.81 deg`) with `nikki_momoko.glb` & `annotations.json` bit-identical. Re-frozen in `190.18 s` wall and verified by live Spark self-diff (`187.53 s` wall): **`384/384 UNCHANGED`** (`has_regression = false`, `max_abs_delta = 0.0`, `0` NaNs, `0.000000 mm` ref / `0.000520 mm` live stretch).

---

## 2. Hardware Rig & Protected Boundaries

- **Test Rig:** 9x calibrated `ICM-45686` 6-axis IMUs (SmolBrain R4 CRC `0xA2A32BD5`, `409.6 Hz` VQF rest-bias ON / motion-bias OFF, `~2.2 deg/hr` bench bias; `BMM350` mag unused) + Meta Quest Pro 6-DoF HMD, Windows 11, Ryzen 9 `9950X3D`, RTX 5090, `64 GiB` RAM, plus symmetric DGX Spark (GB10) mirror (`/home/nikki/Inverse Kinematic Heading Recovery/`).
- **Protected Untouchables:** Do NOT modify `Bone.kt`, `server/core/build.gradle.kts`, stock `C:\Program Files (x86)\SlimeVR Server\`, real `%APPDATA%\dev.slimevr.SlimeVR\vrconfig.yml` (keeps **`Filtering = OFF` (`none / 0%`)**; SHA-256 `915BC495FD0D914F5E132C9DAE557C24EBFB95F2C5632F1F2850E26AA0BAB7AF`), `feat/unified-slimevr-v1`, Anaconda/OS drivers, or DGX Spark `speech-to-text` (`port 8002`, keep `>= 2` CPU cores free on Spark and `>= 10 GB` RAM/VRAM free on Windows).
- **Core Physics & Repo Invariants:**
  - `0.000000 mm` bone stretch (pure `SO(3)` updates via `setRotationRaw` only).
  - Strictly downstream IK: zero upstream feedback into raw sensor fusion; never train `TinyOri` on `etalon/` or `SVF4` outputs.
  - Pure ASCII (`0` bytes > 127) in code/docs; keep all scratch scripts, logs, and exploratory outputs strictly inside `to_delete/` on `E:` with zero links or runtime dependencies from retained files.

---

## 3. Active System Pipeline (`HumanSkeleton.updatePose()`)

Desktop unlocks `~161-200 Hz` via `WindowsHighResTimer`, pins background workers to CCD1 IDLE `-15` (`WindowsThreadScheduler`, plus one-shot EcoQoS for `BACKGROUND_SMOOTHER`) or Linux `SCHED_IDLE` / `nice(19)` (`LinuxThreadScheduler`) with `CooperativePacer` (`0.35 ms` / `12 ms` flat-load micro-slicing), and exposes Electron UI / status on `IkSidebandServer`. See [CODE_MAP.md](CODE_MAP.md) for exact class and line anchors.

```text
HumanSkeleton.updatePose() (~161-200 Hz in :server:core):
  1. StayAligned Gate   -> Suppressed only when autoHeading.isOperational(skeleton) (6/7/9T + weights)
  2. preUpdatePose()    -> pauseTracking freezes/flushes; HmdRecenterGuard; if !stabilizing:
                           ContinuousMountingCalibrator -> OnlineTrackerPositionEstimator ->
                           AutoHeadingRecovery.ingest (+ coupled SeatedLyingDriftEstimator) ->
                           BackgroundReferenceEstimator.ingest (50 Hz / 5-min lazy EcoQoS estimator,
                           HOLD-gated fusion into AutoHeadingRecovery & OnlineTrackerPositionEstimator) ->
                           OnlineMountingEstimator -> FirstTimeSetup/PhysicsProportionsCalibrator ->
                           SessionShiftDetector (50 Hz) -> LiveSwapMonitor (40 Hz)
  3. updateTransforms() -> Stock FK from raw IMUs (+ HIP->WAIST RF-dropout fallback)
  4. applyAutoHeading() -> Strictly downstream (!pauseTracking): clear damped state if stabilizing; else
                           applyDownstreamBonesOnly -> OnlineMountingEstimator (slots 0..6) ->
                           HighDisturbanceTrackerFilter (K9_Final V2) -> syncUpperChestDerivedArmBonesFromUpperChest ->
                           recomputeExtendedModelsPostAutoHeading
  5. updateBones()      -> Stock joint positions + savePreConstraintArmRotations + savePreConstraintSpineAndLowerBodyRotations +
                           headBone.updateWithConstraints(false) (!pauseTracking)
  6. applySpineIk()     -> AnalyticalSmoothSpine (3D M2c Cosserat + FloorDamper; pre-Pass-1 spine inputs;
                           chestTrackerBone.setRotation() preserving rotationOffset; preserves 8T+ chestTrackerBone;
                           restores pre-Pass-1 arms & lower-body before Pass 2 when didSpineIkModifyBones())
  7. updateComputed()   -> Computed trackers + posture-gated LegTweaks.tweakLegs() (lowest-foot floor-jump recovery)
  8. Capture / Snapshot -> HighRateRecorder (zero-GC 776 B SLIMEHR1) + IkHeadingManager 4 Hz snapshot (+Z n_xz visual)
```

- **Tracker Layouts & Edges:** **9T** slots `0=HIP, 1=WAIST, 2=CHEST, 3=L_THIGH, 4=R_THIGH, 5=L_SHIN, 6=R_SHIN, 7=L_UA, 8=R_UA`; **7T** omits `7..8`; **6T** omits `1,7,8` and bridges `HIP->CHEST` directly via `E8` (also simultaneous loop chord in `7T`/`9T`), plus `CHEST->HEAD` (`p_neck` + `[0.25, 0.90] Hz` CoM anchor).
- **Ports & Config:** Stock SolarXR `ws://127.0.0.1:21110`; sideband `http://127.0.0.1:21111/api/ik/status`; isolated settings in `%APPDATA%\dev.slimevr.SlimeVR\ik_heading_config.yml`. Portables (`build_portable_zip.py`) run zero-trace with `--user-data-dir`, auto-cloning `vrconfig.yml` (`Filtering = OFF` on clone only) + `ik_heading_config.yml`, and routing `[200Hz]` captures via `SLIMEVR_RECORDER_DIR`.

---

## 4. Key Commands

Run from `E:\Development\SlimeVR\Inverse Kinematic Heading Recovery\` (set `JAVA_HOME=E:\Development\SlimeVR\SlimeVR-Server\.tooling\jdk\jdk-17.0.21.1+2` for Gradle/Java):

```powershell
"E:\Development\SlimeVR\SlimeVR-Server\Run_Custom_SlimeVR.cmd"
C:\Users\manok\anaconda3\python.exe tools\build_portable_zip.py --target all
C:\Users\manok\anaconda3\python.exe tools\sync_to_spark.py --code-only
C:\Users\manok\anaconda3\python.exe tools\run_ref_spike_gate.py --all --layout 9 --workers 10
C:\Users\manok\anaconda3\python.exe tools\run_cmu_sil_check.py --full
C:\Users\manok\anaconda3\python.exe tools\compare_live_vs_reference.py sessions_highrate\rec_2026-11-30_023041.slimebin --layout 9
C:\Users\manok\anaconda3\python.exe tools\run_replay_check.py --junit-only --junit-full
```

Single heavy Gradle gate (inside `E:\Development\SlimeVR\SlimeVR-Server\`):
```powershell
./gradlew spotlessApply spotlessCheck :server:core:test :server:desktop:test :server:desktop:shadowJar --rerun-tasks --no-daemon --max-workers=1
```

---

## 5. Confirmed NO-GOs (Do Not Retry)

- **Active-wear single-bout floor-grounded shin ZARU (`023041`):** Real knee shuffles (`~6 deg`, `1..15 deg/10s`) and `~90 deg` kneeling pivots bury `0.1..0.4 deg/10s` drift `8-50x` (worsening `R_SH` `-114..-144%` on Kneel #1 and flipping `+3.7 -> -3.1 deg` between Kneel #1 and #2; see [023041_HEADING_AND_STILLNESS_AUDIT_20261130.md](results/research/023041_HEADING_AND_STILLNESS_AUDIT_20261130.md)).
- **Wrist-twist / 3D controller grip-offset calibration (`2e5b10da0`):** By Pythagorean invariance (`||p_ctrl(gamma) - p_elbow|| = sqrt((L_la + r_ax)^2 + r_rad^2)`), elbow-to-controller distance is invariant to forearm pronation/supination (`0.64 mm` L / `0.26 mm` R RMS vs `3-6 cm` anatomical clavicle floor); scalar continuous `d_eff` is exact (see [LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md](results/research/LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md)).
- **Stage 3B monolithic `5x5` ESKF, continuous post-GREEN `u_hat` adaptation, & isolated `quietStandDriftApply`/arm tweaks:** Failed `27`-capture Spark verification (see [STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md](results/research/STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md)).
- **Stock SlimeVR `PREDICTION` / `SMOOTHING`:** Causes `-24..-36 ms` lag @ `162 Hz` and `+5.7..+7.2 deg` overshoot; keep `Filtering = OFF`.
- **Vertical spine stretch (`Bone.offsetWorldY` `ClosedChain_v2_Y`) & reactive `c_sup` spine switching (`RigidAngleIK_v2`):** Produced `82-99 mm` rubber-spring stretch / side-step grabs; keep rigid `SO(3)` `AnalyticalSmoothSpine` + `FloorDamper`.
- **`M0` displacement spheres & `M5` binary `p_lying > 0.5` locks:** Spheres lag `65 cm` on sofa drops; binary locks snap `59.5 deg` / lock jump-squats `42.5 deg`; live `K9_Final` V2 (`HighDisturbanceTrackerFilter`) uses neither.
- **Direct sitting/lying heading & constant `deg/hr` walk bias slopes:** `0.02-0.07 m/s^2` accel floor makes direct yaw unobservable; drift varies with temperature/turns (use upright HOLD + coupled `SeatedLyingDriftEstimator`).
- **Standalone `2-5 s` IMU XYZ integration & online rest-accel bias learning:** VQF `tauAcc ~ 4.2 s` tilt leak causes `54-308 cm` drift, dwarfing `<= 2.1 cm` static rest-accel residual.
- **Single-pass CUDA / FP32 shortcuts, gyroscopic knee-hinge axis (`Track C`), `< 1 Hz` `HMD<->HIP/THIGH` CoM accel, direct `zpSVF4` proportion constraints, zero-lag `6-12 Hz` wobble bandpass, live `Swing-Twist` cones, end-to-end neural pose regressors, & armless chest-tilt rejection:** Empirically falsified (details in [LESSONS_LEARNED.md](LESSONS_LEARNED.md)).

---

## 6. Active Open Items (Immediate Post-Round & `alpha/v2` Queue)

0. **Immediate Post-Round Queue (Next Priority):**
   - ~~**(a) Mandatory Post-Round Fix #1 - Close the 3 remaining 6T / spine gaps from the shoulder-sync audit (plus `P2` dual-chest `else` arm-restore):**~~ **DONE in `1bf8bc88f` + `2e5b10da0`** (exact stock-FK `waistSlot` priority + true `hasSeparateWaist`, `chestTrackerBone.setRotation()` offset preservation, 12-bone pre-Pass-1 spine+lower-body save/restore, and `P2` `AnalyticalSmoothSpine.kt:679` `8T+` dual-chest `else` `syncUpperChestDerivedArmBonesFromUpperChest(restorePreConstraintArms = true)` completed in `2e5b10da0`).
   - **(b) Full `LESSONS_LEARNED.md` cross-module audit:** Per the mandatory standing rule in [LESSONS_LEARNED.md](LESSONS_LEARNED.md) Sec 18, systematically sweep every SHARK and server IK module against all recorded failure modes in `LESSONS_LEARNED.md` so known bug classes do not linger or creep back into untouched modules.
1. ~~**`023041` live `AutoHeadingRecovery` divergence:**~~ **RESOLVED in `86f57c0e3`** (sagittal shin `eFwd` gate, strap-locked `TinyOri` guard, and `CHEST` oppose/unwind fixes; `023041` full `CHEST` `19.27 -> 10.86 deg`; added interactive replay viewer `tools/shark_replay_viewer.{py,html}`, `tools/Launch_SHARK_Replay_Viewer.cmd`, and reference-seeded tools `tools/RefSeededReplayRunner.java`, `tools/plot_ref_seeded_divergence.py`).
2. **Stock `162 Hz` `LegTweaksBuffer` foot-sticking (unmasked by `c99685053`):** Fix upstream `SKATING_VELOCITY_THRESHOLD = 2.4f` / `FLOOR_DISTANCE_CUTOFF = 0.065f` pinning slow-stepping or uncalibrated feet `10-24 cm` at real-time VR `dt` (`103616`, `095834`, `060149`, `004611`).
3. ~~**Optional `0 B`-alloc `6x6` cyclic Jacobi (`2.138 us/tick` ARM64 JDK 17) & `commons-math3` hot-path cleanup:**~~ **DONE in `5705f9bab`** (consolidated `IkMath.cyclicJacobiSymmetric`, `projectToSo3InPlace`, and `ZpFilterScratch`; `152.6 -> 1.18 KB` 1 Hz pose allocs `-99.2%`; `0` new `:server:core` deps; [SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md)).
4. **Pre-existing baseline edge audits:** Inspect `074153` `f=25657` unmounted `Constraint.kt` follow-on flip + `6` `.ref.npz` smoothing boundary jumps, plus minor polish (`generateBuildConfig` `.git/HEAD` tracking, `PAUSED_POSTURE` Etalon policy for Track 1, CMU `13_04`/`142_01` shift diagnostics).
5. **Multi-user friends beta (`blind_heldout`):** Validate `6T`/`7T` rigs, `1.50-2.00 m` heights w/ stock `vrconfig.yml`, `BNO085`/`BMI270` sensors, `< 6`-tracker `StayAligned` handoff, and optional v2 shadow-logged `BMM350` mag / reset-need markers.
6. **Box of Ideas - Anchor-to-Anchor 3D PCB Gyro-Bias Learning (Allan-SNR Deadbanded) & Die-Temp Feedforward (`alpha/v2`, high-drift / cold IMUs):** Pool sequential high-confidence walking-to-walking `SVF4` heading anchors in 3D sensor PCB coordinates (without needing motionless `blk5` blocks) to learn persistent gyro bias across walking, fidgety sitting, quiet standing, kneeling, and propped postures.
   - *Verified physics & boundaries (`2026-11-30`):* Warm calibrated `ICM-45686` sits past the Allan-variance bathtub (`-0.04` gap-to-gap correlation, ~4% pure physics ceiling), so an Allan-SNR deadband (`SNR > 2.5..4.0`, rate floor `~2.2 deg/min`) MUST keep it at `0.00 deg` on clean IMUs; on `5-10 deg/min` cold/`BMI270` drifters, real Online anchors cut quiet-gap error by `76-79%` (`7.8 -> 1.6 deg`) and nailed upright `b_y` within `~0.65-1.0 deg/min` (cutting propped/flexed `R_SH` lying MAE `-69%`).
   - *Lessons to carry forward when resuming:* (a) Gate span ingestion per-tracker (own strap locked + no slip), NOT global `strapAllGreen` (waiting for all 8 straps delayed span #1 to `11-17 min` on `065729`, starving early sitting and leaving clean `065729` with only `1` span so the clean deadband was never truly multi-span stress-tested); (b) compute directional `snrDir` with exact null-hypothesis estimator variance (`P - invPrior * P^2`) so unmeasured flat-lying axes do not choke propped postures while still outputting `0.00 deg` on orthogonal flat axes; (c) always stress-test multi-span zero false pull on clean `065729`, `023041`, and `072652` before any merge; (d) pair with IMU die-temperature feedforward for cold startup warmup drift.
7. **Biomech #1 - Live Knee-Hinge Leg Mounting (`HOLD` / Parked, `2026-11-30`):** Kotlin prototype in `OnlineMountingEstimator.kt` passed `34/34` JUnit, `23.85 us/tick` soak, and single-clip `065729` (`9.70 -> 3.56 deg` RMSE, `0.000 deg` sit/kneel/lie/kick drift), but failed the `28/28` Spark live closed-loop gate (`IMPROVED=27 / UNCHANGED=278 / TRADE-OFF=14 / REGRESSED=65`: `031059` `-17.3/-19.65 deg` & `10.03 s` recovery lag, `214714` clean `R_SH` `-6.15 deg`, `004611` `L_TH` wrong-sign `-3.3 deg`, `025130` `R_SH` `18.98 deg`, `023041` `R_SH->R_FT 12.2->32.1 deg` & `d_freeze 21.1->28.3 deg`, upstream `unexplained_causal_yaw 1257->2122 [+865]`). Underlying live-vs-offline divergence cause was not further investigated after calling `HOLD`; reverted from `SlimeVR-Server` and parked pending offline Reference v3 and closed-loop decoupling analysis (see [KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md](results/research/KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md)).
8. **Phase-1/Phase-2 Completed Upgrades & Remaining `alpha/v2` Queue (`2026-12-01`):**
   - ~~**Phase 2 Server Runtime, Flat-Load & Internal `IkMath` Optimization:**~~ **DONE in `5705f9bab`** (`-25.8..-30.6%` real pose CPU, `-45.9..-46.3%` pose allocs, `-99.2%` 1 Hz allocs, `-99.9%` `LiveSwapMonitor` allocs on paced `BACKGROUND_SMOOTHER`, `-70.7%` lying subnormal FTZ, `-58.9..-66.5%` BgRef CPU eliminating `102.1%` overrun -> `40.66%` stride with `0/2,781 > 0.50 ms` slices, Linux `SCHED_IDLE` on `AUTO_HEADING_WORKER`, `742/742` JUnit, `28/28` Spark `6 IMPROVED / 378 UNCHANGED / 0 REGRESSED`; [SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md)).
   - ~~**Simulation & Checkup Pipeline Speedup Wave 1+2 (`SHARK/tools/`):**~~ **DONE in `df83d9c`** (`28/28` Spark `393.68 -> 186.27 s` [`2.11x`], now `173.29 s` with `5705f9bab`, `384/384 UNCHANGED` exact parity, single-SSH `sync_to_spark.py` `< 1 s`; [SIMULATION_PIPELINE_SPEEDUP_20261201.md](results/research/SIMULATION_PIPELINE_SPEEDUP_20261201.md)).
   - ~~**50 Hz / 5-min / 5-15 s-Lag Background Reference Estimator:**~~ **DONE in `3708b56ab`** (`BackgroundReferenceEstimator.kt`, lazy `6.4854 <= 6.50 MiB` arena, `0 B/tick` ingest, `0 B/slice` solve, `28/28` Spark `96 IMPROVED / 0` genuine physical regressions; [BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md](results/research/BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md)).
   - ~~**Flat-Load Background Compute Stack:**~~ **DONE in `e6c547d72`** (`CooperativePacer` `0.35 ms` / `12 ms` zero-alloc zero-catch-up micro-slicing + `IkThreadSchedulerHook.ThreadRole.BACKGROUND_SMOOTHER` + Windows one-shot EcoQoS / IDLE `-15` + Linux `SCHED_IDLE` / `nice(19)` fallback).
   - **Chaos / Fault-Injection Replay Testing (`alpha/v2`):** Build a deterministic fault-injection replay harness exercising `60-100 Hz` rate caps, `40%` uncorrelated per-tracker packet drop, random single/multi-tracker freezes and RF disconnects, and corrupted/NaN/non-unit quaternions across `AutoHeadingRecovery`, `BackgroundReferenceEstimator`, `OnlineTrackerPositionEstimator`, `HighDisturbanceTrackerFilter`, `OnlineMountingEstimator`, and `HmdRecenterGuard` (verifying zero NaNs, zero `0.000000 mm` stretch breaks, bounded stale hold, and clean recovery).
   - **Cross-Module Audit Findings & Treadmill/Pole-Swing Hardening:** Startup Leg Mounting and `SessionShiftDetector` improvements, plus treadmill/pole-swing hardening targets from [TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md](results/research/TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md) (pre-lock `uChHat` spin gating, elevated-swing Case C / `yStandRef` guard, treadmill `Skating Correction` preset).

---

## 7. Archive File Map

- [CODE_MAP.md](CODE_MAP.md) - Exact `:server:core`, `:server:desktop`, `gui/`, and `tools/` symbol & line map
- [progress.md](progress.md) - Full chronological engineering log (`Phase 0-35`)
- [LESSONS_LEARNED.md](LESSONS_LEARNED.md) - Hard physics laws, falsified experiments, proven pillars, and standing cross-module audit rule
- [README.md](README.md) - Upfront references link, launch, recording, Etalon / CMU SIL / spike-gate commands, and Python setup
- [references/REFERENCES.md](references/REFERENCES.md) - Categorized `291`-entry prior-art & attribution index (`232` live-verified external links)
- [DEVELOPMENT_STORY.md](DEVELOPMENT_STORY.md) - Plain-English narrative of architecture pivots and live fixes through Phase 35
- [engineering_review/AGENT_BRIEF.md](engineering_review/AGENT_BRIEF.md) - Shared team roles, scope, summary-only manager & handoff rules
- [engineering_review/CHECKLIST.md](engineering_review/CHECKLIST.md) - Permanent 5-lens IK engineering review checklist
- [engineering_review/REVIEWER_PLAYBOOK.md](engineering_review/REVIEWER_PLAYBOOK.md) - Pre-gate, PR review, Gradle/Spark speedup, and dispatch playbook
- [results/research/](results/research/) - Permanent research reports ([LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md](results/research/LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md), [SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md), [SIMULATION_PIPELINE_SPEEDUP_20261201.md](results/research/SIMULATION_PIPELINE_SPEEDUP_20261201.md), [BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md](results/research/BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md), [TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md](results/research/TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md), `KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md`, `STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md`, `PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md`, `CONTROL_THEORY_HEADING_BIAS_RESEARCH.md`, `K9_FINAL_*`, etc.), plus [etalon/README.md](etalon/README.md) & [DISCORD_FIRST_TIME_GUIDE.md](results/friend_guide/DISCORD_FIRST_TIME_GUIDE.md)
