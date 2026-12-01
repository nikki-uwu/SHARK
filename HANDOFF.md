# Master Handoff - SHARK `alpha/v1` (`5705f9bab` / Phase 2 Runtime & Math Optimization)

**Date:** `2026-12-01 CET` | **Workspace:** `E:\Development\SlimeVR\` (`SlimeVR-Server` + `Inverse Kinematic Heading Recovery\`)
Read this file + [CODE_MAP.md](CODE_MAP.md) + [engineering_review/AGENT_BRIEF.md](engineering_review/AGENT_BRIEF.md) to orient fast. Full phase history (`Phase 0-32`) and falsified experiments live in [progress.md](progress.md) and [LESSONS_LEARNED.md](LESSONS_LEARNED.md).

---

## 1. Executive Snapshot (`alpha/v1 @ 5705f9bab`, Official Portable Release `5705f9ba`)

- **Current `alpha/v1` Tip & Official Release:** **`SlimeVR-Server alpha/v1 @ 5705f9bab`** (`5705f9bab56f50baf524209606dc6b14a6ca8565`) ships the Phase 2 server runtime, flat-load & shared zero-alloc internal `IkMath` optimization pass atop the `50 Hz / 5-min / 5-15 s-lag` **Background Reference Estimator** (`3708b56ab`), verified green across Gradle/JUnit (`742/742`), standalone 50k soak (`17.525 / 27.111 us/tick`, `0.000000 mm` stretch), real `60k`-frame pose profiling (`-25.8..-30.6%` CPU, `-45.9..-46.3%` allocs), BgRef `4`-window profiling (`131-161 ms` unpaced `-58.9..-66.5%`, `10.1-12.2 s` paced eliminating the `102.1%` stride overrun, `0/2,781` slices `> 0.50 ms`, warmed `maxSlice <= 0.380 ms`, `6.4854 MiB` lazy arena), `-Xmx128M` `--calib-eval` (`19/19` real, `15/15` synth, `0.83 < 6.0 MB`, `0` numeric diffs), `27/27` `120 Hz` CMU SIL, and full `28/28` (`10.5545 hr` / `5,992,214` frames) Spark 11-KPI parity validation (`6 IMPROVED / 378 UNCHANGED / 0 TRADE-OFF / 0 REGRESSED`, `has_regression = false`, `173.292 s` wall). Full report: [SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md).
- **Repositories:**
  - `SlimeVR-Server`: `alpha/v1 @ 5705f9bab` (`9` commits atop `v21.1.0-shark-alpha1 @ 1dc83fb63`, `50` off `v21.1.0 @ c11dc54ed`, synced with `origin/alpha/v1` `https://github.com/nikki-uwu/SlimeVR-Server`, `upstream` push disabled; `feat/unified-slimevr-v1 @ 57b4022cb` untouched). Includes Stage 2 (`1b5ab76de`), Stage 3A (`fbe730047` + `03927d204`), fast JUnit + `!pauseTracking` guard (`c99685053`), Shot-4 `AutoHeadingRecovery` fixes (`86f57c0e3`), Change #1 pre-lock `0.25x` non-upright `E0` bootstrap (`f0112dd44`), the Flat-Load Background Compute Layer (`e6c547d72`), the **Background Reference Estimator** (`3708b56ab`), and **Phase 2 Server Runtime & Math Optimization** (`5705f9bab`).
  - `SHARK` (`main`): `28` curated `.slimebin` captures in `sessions_highrate/` (`10.5545 hr` / `5,992,214` frames), Offline Reference v3 (`ref_v3`, `ref_algo_hash = 5242be8aeee4`), Wave 1+2 accelerated `SHARK/tools/` (`df83d9c`: `2.11x` faster `28/28` Spark gate, `3.42x` `230708`, single-SSH `sync_to_spark.py`), `tools/EtalonReplayRunner.java` wired with `probe.bgRef` + `SwapObserverWorker` + `BgRefProducerWorker`, interactive replay/divergence viewer (`tools/shark_replay_viewer.{py,html}`, offline MIT `tools/vendor/` Three.js r170), reference-seeded runner (`tools/RefSeededReplayRunner.java`), upfront attribution catalog ([references/REFERENCES.md](references/REFERENCES.md)), and permanent research reports including [SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md), [SIMULATION_PIPELINE_SPEEDUP_20261201.md](results/research/SIMULATION_PIPELINE_SPEEDUP_20261201.md), [BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md](results/research/BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md), [TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md](results/research/TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md), [KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md](results/research/KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md), and [023041_HEADING_AND_STILLNESS_AUDIT_20261130.md](results/research/023041_HEADING_AND_STILLNESS_AUDIT_20261130.md).
- **Staged Release Artifacts (`SlimeVR Server 5705f9ba`, `GIT_CLEAN = true`):**
  - Fat JAR (`SlimeVR-Server\dist\slimevr.jar` & `Inverse Kinematic Heading Recovery\dist\slimevr.jar`, byte-exact Windows == Spark): **`28,906,784` B** (`27.57 MiB`), SHA-256 `5BF69039863DF0AA754414CC274314D9ADD35A433D1439CB42769E147609B0BC`.
  - Windows Portable (`SlimeVR-Server\dist\SlimeVR_Custom_Portable_5705f9ba.zip`): **`49,476,642` B** (`47.18 MiB`), SHA-256 `DC43F793B46402B79C8B0C494521D0079F518D1CF19FF55BD32F63E6118232C4`.
  - Linux `x64` Portable (`SlimeVR-Server\dist\SlimeVR_Custom_Portable_Linux_x64_5705f9ba.tar.gz`): **`164,442,754` B** (`156.82 MiB`), SHA-256 `0E915DCE9A1AACB274FAD06050FC4147053304A2FAFADE1A9886C4DB930B39A9`.
  - Unpacked `SlimeVR_Custom_Portable\resources\app.asar`: **`44,994,818` B**, SHA-256 `3E77DAD6618022798DA519EF54E986CF3D7AC073E917BA51C057BE713A3C1BCB` (`first_time_setup_robot.gif` `7,983,771` B).
  - Bundled weights [auto_heading_ori_weights.bin](../SlimeVR-Server/server/core/src/main/resources/ik/auto_heading_ori_weights.bin): **`2,635,036` B**, SHA-256 `7F73D3C10910FF61B97E266098A5AC1F5FA90E8003F12958F5C0BAA0CD62E674` (CMU-only, 100% MIT/Apache-2.0 clean).
- **Frozen Reference Baselines (`etalon/`):**
  - `etalon/baseline_shark_v1.json`: **`1,420,479` B**, SHA-256 `E84AC6DF870FF596508AF962F0669BA6E5CB29171792092FA5F695CE6C9E25DE` (`28/28` captures, `5,992,214` frames, `10.5545 hr`, `REF_ALGO_VERSION = "ref_v3"`, `ref_algo_hash = 5242be8aeee43286d14b6cde4ba2a06c3b7b3a9aea4f54e4be7754c648cf2918`, re-frozen on official release `alpha/v1 @ 5705f9bab` `dist/slimevr.jar` `5BF69039...9B0BC`; Spark & Windows self-diff **`384/384 UNCHANGED`**, `has_regression = false`, `28/28` `.ref.npz` cache HITs; byte-exact Spark == Windows SHA-256 parity across `etalon/baseline_shark_v1.json`, `dist/slimevr.jar`, and `31.777 GiB` `.ref.npz` caches).
  - `etalon/baseline_shark_v1_calib.json`: **`29,596` B**, SHA-256 `F68699F7EBE6939B30231FF8607A17907E4CAE7127836EC78FADB7A0073C0976` (`0` numeric/algorithmic diffs on `5705f9bab`).
- **Verified Gates (`5705f9bab` + `ref_v3`):**
  - **Gradle & JUnit (`spotlessCheck :server:core:test :server:desktop:test :server:desktop:shadowJar --rerun-tasks --no-daemon --max-workers=1`):** **`742/742` PASS** across `35` suites (`728` `:server:core` / `32` suites incl. `24/24` `BackgroundReferenceEstimatorTest`, `9/9` `BlindTrackerAutoIdTest`, `7/7` `CooperativePacerTest`, `12/12` `Round2AuditFixesTest` + `14` `:server:desktop` / `3` suites, `spotlessCheck` PASS, `0` fail, `0` skip, `0` non-ASCII bytes, Android API 26 clean, `0` new `:server:core` deps, independent `pro` PR-approved).
  - **Standalone 50k Soak (`PerformanceAndLeakSoakTest`, `3/3` PASS) & Real-Capture / BgRef Benchmarks:** **`17.525 us/tick`** steady (`-18.7%`, `DisabledShortCircuit = 0.026 us/tick`, `0.02 MB` heap delta) / **`27.111 us/tick`** active-reset (`-8.8%`, `p95 = 43.400 us` [`-28.3%`], `p99 = 48.700 us` [`-31.9%`], `< 30.0 us/tick`, `0.01 MB` heap delta), **`0.000000 mm`** max bone stretch. Real `60k`-frame `HumanSkeleton.updatePose`: `24.09 us` (`-30.6%`) / `11,966 B` (`-46.3%`) on `065729`, `21.59 us` (`-25.8%`) / `12,520 B` (`-45.9%`) on `023041`; `OnlineTrackerPositionEstimator` 1 Hz spike `152.6 -> 1.18 KB` (`-99.2%`); `HighDisturbance.stepFrontend` `14.75 -> 4.32 us` (`-70.7%` lying FTZ); `LiveSwapMonitor` `27-28 MB -> 22-29 KB` (`-99.9%`); `BackgroundReferenceEstimator` lazy arena **`6,800,469 B` (`6.4854 MiB <= 6.50 MiB`; `0 B` disabled or `< 6T`)**, `0.52-0.53 us/tick` (`0 B`) ingest, `131.0-160.7 ms` unpaced (`-58.9..-66.5%`), `10.1-12.2 s` paced (`33.8-40.7%` of 30 s stride), `0/2,781` slices `> 0.50 ms`, warmed `maxSlice <= 0.380 ms`.
  - **`--calib-eval --heap-ballast-check` & `-Xmx128M` (Windows JDK 17 verified on `5705f9bab`):** **`19/19`** real slices PASS (`0` FA/FR), **`15/15`** synthetic statures (`1.50..2.00 m`, `-0.15/+0.00/+0.15 m` floor shifts, `max = 2.645 cm`), `-Xmx128M` child JVM w/ `45.00 MB` live ballast PASS (`retainedDelta = 0.83 MB < 6.0 MB`, `ALL_128M_BATCH_STAGES_PASSED`), `0` numeric/algorithmic diffs vs `baseline_shark_v1_calib.json` (`10.6 -> 9.63 s`, `-9.2%`).
  - **CMU `120 Hz` SIL (`run_cmu_sil_check.py --full` on `5705f9bab`):** **`27/27` PASS** (`100.00%` exact passthrough, `0.000 deg` RMSE, `0.000 ms` lag, `0.000 mm` stretch in `3.53 s` wall).
  - **Spark `28/28` Continuous 11-KPI Parity Validation (`5705f9bab` vs `3708b56ab` + `ref_v3`, `10.5545 hr` / `5,992,214` frames, `173.292 s` wall `-7.0%`):** **`6 IMPROVED / 378 UNCHANGED / 0 TRADE-OFF / 0 REGRESSED`** (`Core 6/123/0/0`, `Ext 0/255/0/0`, `has_regression = false`, `0/0` NaNs, `0.000000 mm` ref / `0.000542 mm` live stretch, `0` new unexplained flips/lockups/spikes/top1; re-frozen as `E84AC6DF...9E25DE` with `384/384 UNCHANGED` self-diff).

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
                           BackgroundReferenceEstimator.ingest (50 Hz / 5-min lazy EcoQoS smoother,
                           HOLD-gated fusion into AutoHeadingRecovery & OnlineTrackerPositionEstimator) ->
                           OnlineMountingEstimator -> FirstTimeSetup/PhysicsProportionsCalibrator ->
                           SessionShiftDetector (50 Hz) -> LiveSwapMonitor (40 Hz)
  3. updateTransforms() -> Stock FK from raw IMUs (+ HIP->WAIST RF-dropout fallback)
  4. applyAutoHeading() -> Strictly downstream (!pauseTracking): clear damped state if stabilizing; else
                           applyDownstreamBonesOnly -> OnlineMountingEstimator (slots 0..6) ->
                           HighDisturbanceTrackerFilter (K9_Final V2) -> recomputeExtendedModelsPostAutoHeading
  5. updateBones()      -> Stock joint positions + headBone.updateWithConstraints(false) (!pauseTracking)
  6. applySpineIk()     -> AnalyticalSmoothSpine (3D M2c Cosserat + FloorDamper; preserves 8T+ chestTrackerBone)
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
- **Stage 3B monolithic `5x5` ESKF, continuous post-GREEN `u_hat` adaptation, & isolated `quietStandDriftApply`/arm tweaks:** Failed `27`-capture Spark verification (see [STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md](results/research/STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md)).
- **Stock SlimeVR `PREDICTION` / `SMOOTHING`:** Causes `-24..-36 ms` lag @ `162 Hz` and `+5.7..+7.2 deg` overshoot; keep `Filtering = OFF`.
- **Vertical spine stretch (`Bone.offsetWorldY` `ClosedChain_v2_Y`) & reactive `c_sup` spine switching (`RigidAngleIK_v2`):** Produced `82-99 mm` rubber-spring stretch / side-step grabs; keep rigid `SO(3)` `AnalyticalSmoothSpine` + `FloorDamper`.
- **`M0` displacement spheres & `M5` binary `p_lying > 0.5` locks:** Spheres lag `65 cm` on sofa drops; binary locks snap `59.5 deg` / lock jump-squats `42.5 deg`; live `K9_Final` V2 (`HighDisturbanceTrackerFilter`) uses neither.
- **Direct sitting/lying heading & constant `deg/hr` walk bias slopes:** `0.02-0.07 m/s^2` accel floor makes direct yaw unobservable; drift varies with temperature/turns (use upright HOLD + coupled `SeatedLyingDriftEstimator`).
- **Standalone `2-5 s` IMU XYZ integration & online rest-accel bias learning:** VQF `tauAcc ~ 4.2 s` tilt leak causes `54-308 cm` drift, dwarfing `<= 2.1 cm` static rest-accel residual.
- **Single-pass CUDA / FP32 shortcuts, gyroscopic knee-hinge axis (`Track C`), `< 1 Hz` `HMD<->HIP/THIGH` CoM accel, direct `zpSVF4` proportion constraints, zero-lag `6-12 Hz` wobble bandpass, live `Swing-Twist` cones, end-to-end neural pose regressors, & armless chest-tilt rejection:** Empirically falsified (details in [LESSONS_LEARNED.md](LESSONS_LEARNED.md)).

---

## 6. Active Open Items (`alpha/v2` Queue)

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
- [progress.md](progress.md) - Full chronological engineering log (`Phase 0-32`)
- [LESSONS_LEARNED.md](LESSONS_LEARNED.md) - Hard physics laws, falsified experiments, and proven pillars
- [README.md](README.md) - Upfront references link, launch, recording, Etalon / CMU SIL / spike-gate commands, and Python setup
- [references/REFERENCES.md](references/REFERENCES.md) - Categorized `291`-entry prior-art & attribution index (`232` live-verified external links)
- [DEVELOPMENT_STORY.md](DEVELOPMENT_STORY.md) - Plain-English narrative of architecture pivots and live fixes through Phase 32
- [engineering_review/AGENT_BRIEF.md](engineering_review/AGENT_BRIEF.md) - Shared team roles, scope, summary-only manager & handoff rules
- [engineering_review/CHECKLIST.md](engineering_review/CHECKLIST.md) - Permanent 5-lens IK engineering review checklist
- [engineering_review/REVIEWER_PLAYBOOK.md](engineering_review/REVIEWER_PLAYBOOK.md) - Pre-gate, PR review, Gradle/Spark speedup, and dispatch playbook
- [results/research/](results/research/) - Permanent research reports ([SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md), [SIMULATION_PIPELINE_SPEEDUP_20261201.md](results/research/SIMULATION_PIPELINE_SPEEDUP_20261201.md), [BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md](results/research/BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md), [TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md](results/research/TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md), `KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md`, `STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md`, `PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md`, `CONTROL_THEORY_HEADING_BIAS_RESEARCH.md`, `K9_FINAL_*`, etc.), plus [etalon/README.md](etalon/README.md) & [DISCORD_FIRST_TIME_GUIDE.md](results/friend_guide/DISCORD_FIRST_TIME_GUIDE.md)
