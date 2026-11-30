# Master Handoff - SHARK `alpha/v1` (`c99685053` / Promoted Stable Release)

**Date:** `2026-11-30 CET` | **Workspace:** `E:\Development\SlimeVR\` (`SlimeVR-Server` + `Inverse Kinematic Heading Recovery\`)
Read this file + [CODE_MAP.md](CODE_MAP.md) + [engineering_review/AGENT_BRIEF.md](engineering_review/AGENT_BRIEF.md) to orient fast. Full phase history (`Phase 0-26`) and falsified experiments live in [progress.md](progress.md) and [LESSONS_LEARNED.md](LESSONS_LEARNED.md).

---

## 1. Executive Snapshot (`alpha/v1 @ c99685053`)

- **Repositories:**
  - `SlimeVR-Server`: `alpha/v1 @ c99685053` (`4` commits atop `v21.1.0-shark-alpha1 @ 1dc83fb63`, `45` off `v21.1.0 @ c11dc54ed`, pushed to `origin` `https://github.com/nikki-uwu/SlimeVR-Server`, `upstream` push disabled; `feat/unified-slimevr-v1 @ 57b4022cb` untouched). Includes Stage 2 (`1b5ab76de`: `C^1` continuous floor-closure proportions, sus-floor `>= 5 cm` detection, `LegTweaks` lowest-foot floor-jump recovery + `Double atan2` guard), Stage 3A (`fbe730047` + `03927d204`: `IkMath`/`IkCaptureBuffer` dedup, legacy v1 retired, `-534` net LOC), and fast JUnit + `!pauseTracking` constraint guard (`c99685053`, `-27.3 s`).
  - `SHARK` (`main`): `28` curated `.slimebin` captures in `sessions_highrate/` (including newly promoted Capture #28 `rec_2026-11-30_023041.slimebin`); frozen `etalon/baseline_shark_v1.json` stays at `27` captures (`9.81 hr` / `5,561,887` frames) until re-frozen.
- **Staged Artifacts (`SlimeVR Server c9968505`):**
  - Fat JAR (`SlimeVR-Server\dist\slimevr.jar` & `Inverse Kinematic Heading Recovery\dist\slimevr.jar`): **`28,714,675` B**, SHA-256 `3A7CAA99844757EAE87F9834193F109A1ED32196D107CFA82A8C22ACECB20436`.
  - Windows Portable (`SlimeVR-Server\dist\SlimeVR_Custom_Portable_c9968505.zip`): **`49,287,225` B** (`47.00 MiB`), SHA-256 `51AE29839A31D906D3CA91933A04CEC9E3DC0C5C7653AEE97ABD7D9ADA122D4D`.
  - Linux `x64` Portable (`SlimeVR-Server\dist\SlimeVR_Custom_Portable_Linux_x64_c9968505.tar.gz`): **`164,260,428` B** (`156.65 MiB`), SHA-256 `79D709FD85DC4D1D182E3ACD62328CE251523AD6E2ADCA05C8AEB7342DB78FD1`.
  - Unpacked `SlimeVR_Custom_Portable\resources\app.asar`: **`44,994,818` B**, SHA-256 `3E77DAD6618022798DA519EF54E986CF3D7AC073E917BA51C057BE713A3C1BCB` (`first_time_setup_robot.gif` `7,983,771` B).
  - Bundled weights [auto_heading_ori_weights.bin](../SlimeVR-Server/server/core/src/main/resources/ik/auto_heading_ori_weights.bin): **`2,635,036` B**, SHA-256 `7F73D3C10910FF61B97E266098A5AC1F5FA90E8003F12958F5C0BAA0CD62E674` (CMU-only, 100% MIT/Apache-2.0 clean).
- **Frozen Reference Baselines (`etalon/`, Exact Windows <-> Spark Parity):**
  - `etalon/baseline_shark_v1.json`: **`1,369,462` B**, SHA-256 `433A2F383A5DDC2DD2631A840C14D79AA23EEBA7A4A0C6BAC9BF34F2F602BBFD` (`27/27` captures, `5,561,887` frames, `9.81 hr`, `ref_algo_hash = 1831a94dcea2`, self-diff `UNCHANGED`: `384/0/0/0`).
  - `etalon/baseline_shark_v1_calib.json`: **`29,596` B**, SHA-256 `F68699F7EBE6939B30231FF8607A17907E4CAE7127836EC78FADB7A0073C0976`.
- **Verified Gates (`c99685053`):**
  - **Gradle & JUnit (`--rerun-tasks --no-daemon --max-workers=1`):** **`694/694` PASS** (`685` `:server:core` / `30` suites + `9` `:server:desktop` / `2` suites, `spotlessCheck` PASS, `0` non-ASCII, Android API 26 clean, `0` new `:server:core` deps).
  - **`PerformanceAndLeakSoakTest`:** **`22.40 us/tick`** steady (`DisabledShortCircuit = 0.029 us/tick`, `0.00 MB` heap delta) / **`22.70 us/tick`** active-reset (`p95 = 29.400 us`, `p99 = 37.000 us`, `0.00 MB` heap delta), **`0.000000 mm`** max bone stretch.
  - **`--calib-eval` & `-Xmx128M`:** **`19/19`** real slices PASS (`0` FA/FR), **`15/15`** synthetic statures (`1.50..2.00 m`, `-0.15/+0.00/+0.15 m` floor shifts, max `synth_foot_closure_cm = 2.645 cm`, `arm_ctrl_vs_optical = 0.002 cm`), and `-Xmx128M` child JVM w/ `45.00 MB` live ballast PASS (`retainedDelta = 0.82 MB < 6.0 MB`).
  - **CMU `120 Hz` SIL:** **`27/27` PASS** (`100.00%` exact passthrough, `0.000 deg` RMSE, `0.000 ms` lag, `0.000 mm` stretch).
  - **Spark `27/27` 11-KPI Continuous Diff (`ref_algo_hash = 1831a94dcea2`):** `0` NaNs, `0` unexplained lockups, `0.000536 mm` max live stretch (`0.000000 mm` ref). Diff vs `1dc83fb63` (`18 IMPROVED / 338 UNCHANGED / 13 TRADE-OFF / 15 REGRESSED` / `384` KPIs): zero KPI-1/2/3/4/6/7/8/9/11 regressions; `14` `E_end_xyz` (`L/R_KNEE`, `L/R_FOOT`) deltas are an **unmasking** of stock `162 Hz` `LegTweaksBuffer` foot-sticking once `c99685053` matched replay `stepDtOverrideS` to live VR (`0.0000 mm` pre-`LegTweaks` diff vs Stage 3A), plus `1` benign Stage 2 `095834 HIP.max` shift (`1.549 -> 2.0549 cm`).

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

Desktop unlocks `~161-200 Hz` via `WindowsHighResTimer`, pins the `AutoHeading` worker to CCD1 IDLE `-15` (`WindowsThreadScheduler`), and exposes Electron UI / status on `IkSidebandServer`. See [CODE_MAP.md](CODE_MAP.md) for exact class and line anchors.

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

- **Stage 3B monolithic `5x5` ESKF, continuous post-GREEN `u_hat` adaptation, & isolated `quietStandDriftApply`/arm tweaks:** Failed `27`-capture Spark verification (see [STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md](results/research/STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md)).
- **Stock SlimeVR `PREDICTION` / `SMOOTHING`:** Causes `-24..-36 ms` lag @ `162 Hz` and `+5.7..+7.2 deg` overshoot; keep `Filtering = OFF`.
- **Vertical spine stretch (`Bone.offsetWorldY` `ClosedChain_v2_Y`) & reactive `c_sup` spine switching (`RigidAngleIK_v2`):** Produced `82-99 mm` rubber-spring stretch / side-step grabs; keep rigid `SO(3)` `AnalyticalSmoothSpine` + `FloorDamper`.
- **`M0` displacement spheres & `M5` binary `p_lying > 0.5` locks:** Spheres lag `65 cm` on sofa drops; binary locks snap `59.5 deg` / lock jump-squats `42.5 deg`; live `K9_Final` V2 (`HighDisturbanceTrackerFilter`) uses neither.
- **Direct sitting/lying heading & constant `deg/hr` walk bias slopes:** `0.02-0.07 m/s^2` accel floor makes direct yaw unobservable; drift varies with temperature/turns (use upright HOLD + coupled `SeatedLyingDriftEstimator`).
- **Standalone `2-5 s` IMU XYZ integration & online rest-accel bias learning:** VQF `tauAcc ~ 4.2 s` tilt leak causes `54-308 cm` drift, dwarfing `<= 2.1 cm` static rest-accel residual.
- **Single-pass CUDA / FP32 shortcuts, gyroscopic knee-hinge axis (`Track C`), `< 1 Hz` `HMD<->HIP/THIGH` CoM accel, direct `zpSVF4` proportion constraints, zero-lag `6-12 Hz` wobble bandpass, live `Swing-Twist` cones, end-to-end neural pose regressors, & armless chest-tilt rejection:** Empirically falsified (details in [LESSONS_LEARNED.md](LESSONS_LEARNED.md)).

---

## 6. Active Open Items (`alpha/v2` Queue)

1. **`023041` live `AutoHeadingRecovery` divergence:** Diagnose live wear divergence in newly promoted Capture #28 (`sessions_highrate/rec_2026-11-30_023041.slimebin`).
2. **Stock `162 Hz` `LegTweaksBuffer` foot-sticking (unmasked by `c99685053`):** Fix upstream `SKATING_VELOCITY_THRESHOLD = 2.4f` / `FLOOR_DISTANCE_CUTOFF = 0.065f` pinning slow-stepping or uncalibrated feet `10-24 cm` at real-time VR `dt` (`103616`, `095834`, `060149`, `004611`).
3. **Optional `0 B`-alloc `6x6` cyclic Jacobi (`2.138 us/tick` ARM64 JDK 17) & `commons-math3` cleanup:** Remove `commons-math3` allocations in `OnlineTrackerPositionEstimator` and consolidate batch decompositions.
4. **Pre-existing baseline edge audits:** Inspect `074153` `f=25657` unmounted `Constraint.kt` follow-on flip + `6` `.ref.npz` smoothing boundary jumps, plus minor polish (`generateBuildConfig` `.git/HEAD` tracking, `PAUSED_POSTURE` Etalon policy for Track 1, CMU `13_04`/`142_01` shift diagnostics).
5. **Multi-user friends beta (`blind_heldout`):** Validate `6T`/`7T` rigs, `1.50-2.00 m` heights w/ stock `vrconfig.yml`, `BNO085`/`BMI270` sensors, `< 6`-tracker `StayAligned` handoff, and optional v2 shadow-logged `BMM350` mag / reset-need markers.

---

## 7. Archive File Map

- [CODE_MAP.md](CODE_MAP.md) - Exact `:server:core`, `:server:desktop`, `gui/`, and `tools/` symbol & line map
- [progress.md](progress.md) - Full chronological engineering log (`Phase 0-26`)
- [LESSONS_LEARNED.md](LESSONS_LEARNED.md) - Hard physics laws, falsified experiments, and proven pillars
- [README.md](README.md) - Launch, recording, Etalon / CMU SIL / spike-gate commands, and Python setup
- [DEVELOPMENT_STORY.md](DEVELOPMENT_STORY.md) - Plain-English narrative of architecture pivots and live fixes
- [engineering_review/AGENT_BRIEF.md](engineering_review/AGENT_BRIEF.md) - Shared team roles, scope, summary-only manager & handoff rules
- [engineering_review/CHECKLIST.md](engineering_review/CHECKLIST.md) - Permanent 5-lens IK engineering review checklist
- [engineering_review/REVIEWER_PLAYBOOK.md](engineering_review/REVIEWER_PLAYBOOK.md) - Pre-gate, PR review, Gradle/Spark speedup, and dispatch playbook
- [results/research/](results/research/) - Permanent research reports (`STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md`, `PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md`, `CONTROL_THEORY_HEADING_BIAS_RESEARCH.md`, `K9_FINAL_*`, etc.), plus [etalon/README.md](etalon/README.md) & [DISCORD_FIRST_TIME_GUIDE.md](results/friend_guide/DISCORD_FIRST_TIME_GUIDE.md)
