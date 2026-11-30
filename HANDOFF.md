# Master Handoff - SHARK `alpha/v1` (`e6c547d72` / Flat-Load Background Compute Layer atop `f0112dd44`)

**Date:** `2026-11-30 CET` | **Workspace:** `E:\Development\SlimeVR\` (`SlimeVR-Server` + `Inverse Kinematic Heading Recovery\`)
Read this file + [CODE_MAP.md](CODE_MAP.md) + [engineering_review/AGENT_BRIEF.md](engineering_review/AGENT_BRIEF.md) to orient fast. Full phase history (`Phase 0-30`) and falsified experiments live in [progress.md](progress.md) and [LESSONS_LEARNED.md](LESSONS_LEARNED.md).

---

## 1. Executive Snapshot (`alpha/v1 @ e6c547d72`, Official Portable Release `f0112dd44`)

- **Current `alpha/v1` Tip & Baseline:** **`SlimeVR-Server alpha/v1 @ e6c547d72`** adds the Flat-Load Background Compute Layer (`CooperativePacer` + Windows EcoQoS / Linux `SCHED_IDLE` hooks) cleanly atop the official portable stable baseline `f0112dd44` (`711/711` JUnit, `27.30 us/tick` active-reset soak / `23.78 us/tick` steady, bit-exact `0.000000 deg` `065729` replay parity vs `f0112dd44`, `27/27` CMU SIL, synced to DGX Spark, working tree clean).
- **Repositories:**
  - `SlimeVR-Server`: `alpha/v1 @ e6c547d72` (`7` commits atop `v21.1.0-shark-alpha1 @ 1dc83fb63`, `48` off `v21.1.0 @ c11dc54ed`, synced with `origin/alpha/v1` `https://github.com/nikki-uwu/SlimeVR-Server`, `upstream` push disabled; `feat/unified-slimevr-v1 @ 57b4022cb` untouched). Includes Stage 2 (`1b5ab76de`), Stage 3A (`fbe730047` + `03927d204`), fast JUnit + `!pauseTracking` guard (`c99685053`), Shot-4 `AutoHeadingRecovery` fixes (`86f57c0e3`), Change #1 `OnlineTrackerPositionEstimator` pre-lock `0.25x` non-upright `E0` (`HIP->WAIST`) bootstrap (`f0112dd44`), and the Flat-Load Background Compute Layer (`e6c547d72`: `CooperativePacer`, `IkThreadSchedulerHook.ThreadRole.BACKGROUND_SMOOTHER`, Windows one-shot EcoQoS + IDLE `-15`, and Linux `SCHED_IDLE` / `nice(19)` fallback).
  - `SHARK` (`main`): `28` curated `.slimebin` captures in `sessions_highrate/` (including Capture #28 `rec_2026-11-30_023041.slimebin`), Offline Reference v3 (`ref_v3`, `ref_algo_hash = 5242be8aeee4`, Fix A unified yaw-reset gauge + Fix B per-reset 6-DOF VR controller arm closure), re-frozen `28/28` `etalon/baseline_shark_v1.json` (`10.5545 hr` / `5,992,214` frames on `f0112dd44` + `ref_v3`), interactive replay/divergence viewer (`tools/shark_replay_viewer.{py,html}`, `tools/Launch_SHARK_Replay_Viewer.cmd`, offline MIT `tools/vendor/` Three.js r170), reference-seeded runner (`tools/RefSeededReplayRunner.java`, `tools/plot_ref_seeded_divergence.py`), [023041_HEADING_AND_STILLNESS_AUDIT_20261130.md](results/research/023041_HEADING_AND_STILLNESS_AUDIT_20261130.md), and [KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md](results/research/KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md).
- **Staged Artifacts:**
  - Fat JAR (`SlimeVR-Server\dist\slimevr.jar` & `Inverse Kinematic Heading Recovery\dist\slimevr.jar`, built from `e6c547d72`, bit-exact `0.000000 deg` parity vs `f0112dd44`): **`28,735,861` B**, SHA-256 `E51E083973395C9525AD907A82F25A6F022BF149E5204D347C989DE5E4ECC783`.
  - Windows Portable (`SlimeVR-Server\dist\SlimeVR_Custom_Portable_f0112dd4.zip`, `f0112dd44`): **`49,290,298` B** (`47.01 MiB`), SHA-256 `4D191894B271A7117222FED7278EF87BC2443641683EC7E0FABB4842B773F0CD`.
  - Linux `x64` Portable (`SlimeVR-Server\dist\SlimeVR_Custom_Portable_Linux_x64_f0112dd4.tar.gz`, `f0112dd44`): **`164,258,812` B** (`156.65 MiB`), SHA-256 `A792803E6E1720750F6F4F352219F2FCB561871562C480895E39A417F5DFB2A5`.
  - Unpacked `SlimeVR_Custom_Portable\resources\app.asar`: **`44,994,818` B**, SHA-256 `3E77DAD6618022798DA519EF54E986CF3D7AC073E917BA51C057BE713A3C1BCB` (`first_time_setup_robot.gif` `7,983,771` B).
  - Bundled weights [auto_heading_ori_weights.bin](../SlimeVR-Server/server/core/src/main/resources/ik/auto_heading_ori_weights.bin): **`2,635,036` B**, SHA-256 `7F73D3C10910FF61B97E266098A5AC1F5FA90E8003F12958F5C0BAA0CD62E674` (CMU-only, 100% MIT/Apache-2.0 clean).
- **Frozen Reference Baselines (`etalon/`, Exact Windows <-> Spark SHA-256 Parity):**
  - `etalon/baseline_shark_v1.json`: **`1,423,707` B**, SHA-256 `9E6C368B8DD9B54F6F30D1CAADC2A98F5823ACA3203F426D6345DD170564BD7D` (`28/28` captures, `5,992,214` frames, `10.5545 hr`, `REF_ALGO_VERSION = "ref_v3"`, `ref_algo_hash = 5242be8aeee43286d14b6cde4ba2a06c3b7b3a9aea4f54e4be7754c648cf2918`, frozen on official stable `f0112dd44` `dist/slimevr.jar`; `UNCHANGED` self-diff `384 UNCHANGED / 0 IMPROVED / 0 TRADE-OFF / 0 REGRESSED`, `has_regression = false`, `28/28` cache HITs in `2.62 s`; `28/28` `.ref.npz` caches `31.777 GiB` / `34,120,481,856 B` byte-exact Spark == Windows parity).
  - `etalon/baseline_shark_v1_calib.json`: **`29,596` B**, SHA-256 `F68699F7EBE6939B30231FF8607A17907E4CAE7127836EC78FADB7A0073C0976` (unchanged).
- **Verified Gates (`e6c547d72` + `ref_v3`):**
  - **Gradle & JUnit (`spotlessCheck :server:core:test :server:desktop:test :server:desktop:shadowJar --rerun-tasks --no-daemon --max-workers=1`):** **`711/711` PASS** (`697` `:server:core` / `31` suites + `14` `:server:desktop` / `3` suites, `+6` `CooperativePacerTest` in `0.877 s` + `+5` `WindowsEcoQosSchedulerTest` in `0.16 s`, `spotlessCheck` PASS, `0` fail, `0` skip, `0` non-ASCII diff bytes, Android API 26 clean, `0` new `:server:core` deps, `pro` PR-approved).
  - **`PerformanceAndLeakSoakTest` & Flat-Load Benchmarks (`e6c547d72`):** **`23.783 us/tick`** steady (`DisabledShortCircuit = 0.210 us/tick`, `0.01 MB` heap delta) / **`27.296 us/tick`** active-reset (`p95 = 35.101 us`, `p99 = 53.600 us`, `< 30.0 us/tick`, `0.00 MB` heap delta), **`0.000000 mm`** max bone stretch. `CooperativePacerTest`: `0 B` allocated across `900` fake slices (`800` yields) + `25` real slices (`20` real `LockSupport.parkNanos(1_000L)` parks) in `0.404 s`; 15k-frame real-clock workload bit-exact with `maxSlice = 0.379 ms`, `duty = 2.37%`. `WindowsEcoQosSchedulerTest`: `ecoQos = true`, `prio = -15`, `bgMask = 0xff000000`, `maxSlice = 0.393 ms`, `duty = 2.48%`, bit-exact checksum, JUnit runner untouched. Bit-exact `SLIMELV2` replay parity on `rec_2026-11-27_065729.slimebin` vs `f0112dd44` (`bin_exact = True`, `0.000000 deg` max diff across all `358,373` frames / `21` fields, SHA-256 `671E91A447E51B495B1E90A2A8FFF67FD522E254084421430B13354862FFCD6A`).
  - **`--calib-eval --heap-ballast-check` & `-Xmx128M` (Windows JDK 17 verified on `f0112dd44`):** **`19/19`** real slices PASS (`0` FA/FR), **`15/15`** synthetic statures (`1.50..2.00 m`, `-0.15/+0.00/+0.15 m` floor shifts, max `synth_foot_closure_cm = 2.645 cm`, `arm_ctrl_vs_optical = 0.002 cm`), and `-Xmx128M` child JVM w/ `45.00 MB` live ballast PASS (`retainedDelta = 0.83 MB < 6.0 MB`, `ALL_128M_BATCH_STAGES_PASSED`).
  - **CMU `120 Hz` SIL (`run_cmu_sil_check.py --full` on `e6c547d72`):** **`27/27` PASS** (`100.00%` exact passthrough, `0.000 deg` RMSE, `0.000 ms` lag, `0.000 mm` stretch in `3.98 s`).
  - **Offline Reference v3 (`ref_v3`, `5242be8aeee4`) & Re-Frozen `28/28` Baseline (`f0112dd44`):** Fix A unified the pure-yaw reset gauge (`use_cal_debias=False`, wide `[6, 15, 20] deg` / `120 deg` start priors, `S^1` FB smoothing across pure `"yaw"` resets with exact `Delta_hw` + Bayesian strap-slip break; `023041` Reset #1 `CHEST` 0..15 s fake ramp `-1.94 -> -0.72 deg`, `R_SH` `0.03 deg` continuity across `rc=0 -> rc=1`) and Fix B restored `rc=0` 6-DOF VR controller arm closure (`17/18` active-controller `rc=0` spans / `18/19` all frames recover `obsYaw > 0%`; `023041` `L_UA`/`R_UA` `sigma_yaw 72.55 -> 4.81/4.82 deg`, `105837` no-controller arms stay honestly `0.0%` / `72.04 deg`). Full `28/28` corpus (`5,992,214` frames, `10.5545 hr`) verified `0` live/ref NaNs, `maxRefStretch = 0.000000 mm`, `maxLiveStretch = 0.000534 mm`, `384/384 UNCHANGED` self-diff. (Prior `f0112dd44` vs `86f57c0e3` Change #1 diff on `ref_v2` scored `25 IMPROVED / 345 UNCHANGED / 11 TRADE-OFF / 3 REGRESSED`, `0` non-sentinel regressions, `065729` `E0` lock `-123.5 s` faster, `0` poke regressions.)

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
3. **Optional `0 B`-alloc `6x6` cyclic Jacobi (`2.138 us/tick` ARM64 JDK 17) & `commons-math3` cleanup:** Remove `commons-math3` allocations in `OnlineTrackerPositionEstimator` and consolidate batch decompositions.
4. **Pre-existing baseline edge audits:** Inspect `074153` `f=25657` unmounted `Constraint.kt` follow-on flip + `6` `.ref.npz` smoothing boundary jumps, plus minor polish (`generateBuildConfig` `.git/HEAD` tracking, `PAUSED_POSTURE` Etalon policy for Track 1, CMU `13_04`/`142_01` shift diagnostics).
5. **Multi-user friends beta (`blind_heldout`):** Validate `6T`/`7T` rigs, `1.50-2.00 m` heights w/ stock `vrconfig.yml`, `BNO085`/`BMI270` sensors, `< 6`-tracker `StayAligned` handoff, and optional v2 shadow-logged `BMM350` mag / reset-need markers.
6. **Box of Ideas - Anchor-to-Anchor 3D PCB Gyro-Bias Learning (Allan-SNR Deadbanded) & Die-Temp Feedforward (`alpha/v2`, high-drift / cold IMUs):** Pool sequential high-confidence walking-to-walking `SVF4` heading anchors in 3D sensor PCB coordinates (without needing motionless `blk5` blocks) to learn persistent gyro bias across walking, fidgety sitting, quiet standing, kneeling, and propped postures.
   - *Verified physics & boundaries (`2026-11-30`):* Warm calibrated `ICM-45686` sits past the Allan-variance bathtub (`-0.04` gap-to-gap correlation, ~4% pure physics ceiling), so an Allan-SNR deadband (`SNR > 2.5..4.0`, rate floor `~2.2 deg/min`) MUST keep it at `0.00 deg` on clean IMUs; on `5-10 deg/min` cold/`BMI270` drifters, real Online anchors cut quiet-gap error by `76-79%` (`7.8 -> 1.6 deg`) and nailed upright `b_y` within `~0.65-1.0 deg/min` (cutting propped/flexed `R_SH` lying MAE `-69%`).
   - *Lessons to carry forward when resuming:* (a) Gate span ingestion per-tracker (own strap locked + no slip), NOT global `strapAllGreen` (waiting for all 8 straps delayed span #1 to `11-17 min` on `065729`, starving early sitting and leaving clean `065729` with only `1` span so the clean deadband was never truly multi-span stress-tested); (b) compute directional `snrDir` with exact null-hypothesis estimator variance (`P - invPrior * P^2`) so unmeasured flat-lying axes do not choke propped postures while still outputting `0.00 deg` on orthogonal flat axes; (c) always stress-test multi-span zero false pull on clean `065729`, `023041`, and `072652` before any merge; (d) pair with IMU die-temperature feedforward for cold startup warmup drift.
7. **Biomech #1 - Live Knee-Hinge Leg Mounting (`HOLD` / Parked, `2026-11-30`):** Kotlin prototype in `OnlineMountingEstimator.kt` passed `34/34` JUnit, `23.85 us/tick` soak, and single-clip `065729` (`9.70 -> 3.56 deg` RMSE, `0.000 deg` sit/kneel/lie/kick drift), but failed the `28/28` Spark live closed-loop gate (`IMPROVED=27 / UNCHANGED=278 / TRADE-OFF=14 / REGRESSED=65`: `031059` `-17.3/-19.65 deg` & `10.03 s` recovery lag, `214714` clean `R_SH` `-6.15 deg`, `004611` `L_TH` wrong-sign `-3.3 deg`, `025130` `R_SH` `18.98 deg`, `023041` `R_SH->R_FT 12.2->32.1 deg` & `d_freeze 21.1->28.3 deg`, upstream `unexplained_causal_yaw 1257->2122 [+865]`). Underlying live-vs-offline divergence cause was not further investigated after calling `HOLD`; reverted from `SlimeVR-Server` and parked pending offline Reference v3 and closed-loop decoupling analysis (see [KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md](results/research/KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md)).
8. **Next-Phase Verified Studies Ready for `alpha/v2` (`2026-11-30`):**
   - **50 Hz / 5-min / 5-15 s-Lag Background Reference Smoother (`STRONG GO`):** Non-causal sliding-window smoother delivering `-41%` to `-68%` heading p95 reduction, `-75%` `HIP->WAIST`, and `0.000 deg` false mount pulls within `~6.5 MB` streaming RAM and `1.1-1.8%` of 1 desktop core.
   - ~~**Flat-Load Background Compute Stack:**~~ **DONE in `e6c547d72`** (`CooperativePacer` `0.35 ms` / `12 ms` zero-alloc zero-catch-up micro-slicing + `IkThreadSchedulerHook.ThreadRole.BACKGROUND_SMOOTHER` + Windows one-shot EcoQoS / IDLE `-15` + Linux `SCHED_IDLE` / `nice(19)` fallback; `711/711` JUnit, `0.000000 deg` `065729` parity vs `f0112dd44`, `27/27` CMU SIL).
   - **Cross-Module Audit Findings:** Startup Leg Mounting and `SessionShiftDetector` improvements scoped and ready for coordinated `alpha/v2` implementation (Offline Reference v3 Fix A + Fix B is now **DONE** and frozen into `etalon/baseline_shark_v1.json`).

---

## 7. Archive File Map

- [CODE_MAP.md](CODE_MAP.md) - Exact `:server:core`, `:server:desktop`, `gui/`, and `tools/` symbol & line map
- [progress.md](progress.md) - Full chronological engineering log (`Phase 0-30`)
- [LESSONS_LEARNED.md](LESSONS_LEARNED.md) - Hard physics laws, falsified experiments, and proven pillars
- [README.md](README.md) - Launch, recording, Etalon / CMU SIL / spike-gate commands, and Python setup
- [DEVELOPMENT_STORY.md](DEVELOPMENT_STORY.md) - Plain-English narrative of architecture pivots and live fixes
- [engineering_review/AGENT_BRIEF.md](engineering_review/AGENT_BRIEF.md) - Shared team roles, scope, summary-only manager & handoff rules
- [engineering_review/CHECKLIST.md](engineering_review/CHECKLIST.md) - Permanent 5-lens IK engineering review checklist
- [engineering_review/REVIEWER_PLAYBOOK.md](engineering_review/REVIEWER_PLAYBOOK.md) - Pre-gate, PR review, Gradle/Spark speedup, and dispatch playbook
- [results/research/](results/research/) - Permanent research reports (`STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md`, `PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md`, `CONTROL_THEORY_HEADING_BIAS_RESEARCH.md`, `K9_FINAL_*`, etc.), plus [etalon/README.md](etalon/README.md) & [DISCORD_FIRST_TIME_GUIDE.md](results/friend_guide/DISCORD_FIRST_TIME_GUIDE.md)
