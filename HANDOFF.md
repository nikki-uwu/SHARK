# Master Handoff - SHARK `alpha/v1` (`0b6adc1a4` + `ref_v3_2` / Wave 2.5 Privacy, Safe Defaults & Support Controls)

**Date:** `2026-12-02 CET` | **Workspace:** `E:\Development\SlimeVR\` (`SlimeVR-Server` + `Inverse Kinematic Heading Recovery\`)
Read this file + [CODE_MAP.md](CODE_MAP.md) + [engineering_review/AGENT_BRIEF.md](engineering_review/AGENT_BRIEF.md) to orient fast. Full phase history (`Phase 0-38` incl. Wave 1 `ref_v3_2`, Wave 2 `73ed1f5b4`, & Wave 2.5 `0b6adc1a4`) and falsified experiments live in [progress.md](progress.md) and [LESSONS_LEARNED.md](LESSONS_LEARNED.md).

---

## 1. Executive Snapshot (`alpha/v1 @ 0b6adc1a4` + `ref_v3_2`, Official Portable Release `0b6adc1a`)

- **Current `alpha/v1` Tip & Official Release:** **`SlimeVR-Server alpha/v1 @ 0b6adc1a4`** (`0b6adc1a4f91d29a1ba416365c39284afbb9a820`, `27` files `+3,470/-571`, net prod LOC `+769` backend / `+451` GUI, atop CI-only `upstream/main` sync `09882576c` [9 commits, 0 conflicts] and Wave 2 `73ed1f5b4`; `Bone.kt` and `server/core/build.gradle.kts` untouched, Android API 26 clean, pure ASCII, `0` methods `> 8,000 B`, Pass-2 & Pass-3 fresh `Model: "pro"` PR **`APPROVE`** `0 P0 / 0 P1 / 0 P2`; synchronous `handleProportionsAction("stop")` accepted by `nikki`) ships Wave 2.5:
  1. **CI-only `upstream/main` sync** (`09882576c`, 9 Crowdin/workflow/gitignore commits, 0 conflicts).
  2. **Conservative Safe Defaults:** `IkHeadingConfig.poseDisagreementGuardEnabled = false` (`K9` default OFF; opt-in toggle intact, standalone class default preserved) and fresh-install `FiltersConfig` default `type = "none"` / `amount = 0.0f` (never overwrites existing `vrconfig.yml`).
  3. **Privacy-First Recording Metadata Cleanup (`HighRateRecorder.kt`, `SHARK-HRR-v1`):** Stripped all PII and HWIDs (MACs, IPs, OpenVR serials, 12-hex HID IDs, last-5 HWIDs, usernames, hostnames, file paths, custom board strings, firmware compile dates/hashes, arbitrary reset sources) from `.meta.json` and `_resets.jsonl`; added local random 128-bit `trackerIdSalt` + `Map<sha256(salt:origin:hwid#trackerNum), "T1"..>` in `ik_heading_config.yml` emitting `"trackerId": "T1"` & `"name": "T1"` (`""` when disconnected); strict allowlists for `osFamily`, `deviceModel`, `connectionClass`, `boardClass`, semver `firmwareVersion`, and `_resets.jsonl` `source` (`ProtobufBridge:*` -> `ProtobufBridge`, unknown -> `"Other"`).
  4. **Auto-Calibration Recording + Hard `5:00` (`300 s`) Auto-Stop + `<= 24k` `-Xmx128M` Compaction + Green UI Save Banner:** Dual-sink `HighRateRecorder` (`manualSession` `rec_*` + `calibSession` `autocalib_<proportions|mounting|setup>_*`, 1 IO thread, 1 `512x776 B` pool, `2 s` flush, `resolveOutputDirForSkeleton`, flush/close before solve & on cancel/shutdown, skipped when `server == null`); `IkCaptureBuffer.DEFAULT_MAX_FRAMES = 24_000` + zero-alloc `compactHalfInPlace()` + `doubleSampleInterval()` (`200 -> 100 -> 50 Hz`) + phase-aligned power-of-2 direct-ingest stride in `PhysicsProportionsCalibrator` & `ContinuousMountingCalibrator` + `BlindTrackerAutoId` `MAX_SUBSAMPLED_FRAMES = 6_000` (`421.9 KiB < 512 KiB` G1 humongous cliff under `-Xmx128M`) + `FirstTimeSetupCalibrator` `MAX_RETAINED_SOLVE_FRAMES = 16_000`; monotonic `calibStartNs` `300 s` auto-stop in `IkHeadingManager.preUpdatePose(nowNs)` before `!hmdStabilizing` + idempotent `stop`; shared `<CalibRecordingSavedBanner />` + `fmtBytes()` across `PhysicsProportionsModal.tsx`, `FirstTimeSetupPage.tsx`, and `SmartTrackingBar.tsx`.
  5. **3 UI Support Controls (`SmartTrackingSettingsModal.tsx`, `SmartTrackingBar.tsx`, `IkHeadingManager.kt`, `IkSidebandServer.kt`, `en/translation.ftl`):** Master SHARK ON/OFF bypass (`sharkEnabled`, vanilla SlimeVR fallback preserving saved settings/offsets + `"Bypassed"` cards + `StayAligned` & `TrackerAccelPolarityMonitor` restore), Reset All Learned State (`POST /api/ik/reset-learned`, clears learned strap/mount/live state & `tracker.accelPolarityOp` while keeping user toggles & `trackerIdSalt`/`trackerIdMap`), and sanitized Copy Support Summary (`GET /api/ik/support-summary`, pure-ASCII allowlist zero-PII).
- **Repositories:**
  - `SlimeVR-Server`: `alpha/v1 @ 0b6adc1a4` (`25` commits atop `v21.1.0-shark-alpha1 @ 1dc83fb63`, `66` off `v21.1.0 @ c11dc54ed`, synced with `origin/alpha/v1` `https://github.com/nikki-uwu/SlimeVR-Server`, `upstream` push disabled; `feat/unified-slimevr-v1 @ 57b4022cb` untouched). Includes Phases 31-38 (`e6c547d72`..`0b6adc1a4`).
  - `SHARK` (`main`): `28` curated `.slimebin` captures in `sessions_highrate/` (`10.5545 hr` / `5,992,214` frames; `sessions_users/` ignored in `.gitignore`), Offline **`Reference v3.2`** (`ref_v3_2`, `ref_algo_hash = b0019e030a70`, `tools/test_offline_ref_v32.py` `9/9 PASS`, `Model: "pro"` 2-pass PR `APPROVE`), `tools/slice_slimebin.py`, `3` additive diagnostic helpers (`tools/ik_diag_utils.py`, `tools/inspect_window.py`, `tools/gate_and_pr_check.py`), `tools/EtalonReplayRunner.java` opt-in `--trace-window <t0:t1> [--trace-hz 10] --trace-out <csv>` (63-col CSV, zero-op byte-identical when omitted), hardened `engineering_review/*`, Replay Viewer (`tools/shark_replay_viewer.{py,html}`, `EQUALIZE_SCHEMA_VERSION = 2` mid-reset fix & `_imu_slot_active_in_meta` privacy-schema compatibility), `300`-entry [references/REFERENCES.md](references/REFERENCES.md), and promoted reports incl. [MULTI_USER_HARDWARE_TELEMETRY_AND_LATENCY_20261202.md](results/research/MULTI_USER_HARDWARE_TELEMETRY_AND_LATENCY_20261202.md) and [HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md](results/research/HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md).
- **Staged Release Artifacts (`SlimeVR Server 0b6adc1a`, `GIT_CLEAN = true`, exact Win == Spark == Portable SHA-256):**
  - Fat JAR (`SlimeVR-Server\dist\slimevr.jar` & `Inverse Kinematic Heading Recovery\dist\slimevr.jar`): **`29,065,077` B** (`27.72 MiB`), SHA-256 `c1bb3e672739e197b15fbbee2e972d855eb6492d01af708123567466c7808f2c`.
  - Windows Portable (`SlimeVR-Server\dist\SlimeVR_Custom_Portable_0b6adc1a.zip`): **`49,636,016` B** (`47.34 MiB`), SHA-256 `3d3a0193d147caab2a8da4d8c877da67026f62631e84da9da23c92565b6c0cc4`.
  - Linux `x64` Portable (`SlimeVR-Server\dist\SlimeVR_Custom_Portable_Linux_x64_0b6adc1a.tar.gz`): **`164,610,214` B** (`156.98 MiB`), SHA-256 `4c47b3743fcf576626248d0457ba8aa1ed52813df5bb81c9e868a01b1ddcc300`.
  - Packed `SlimeVR_Custom_Portable\resources\app.asar`: **`45,007,462` B** (`42.92 MiB`), SHA-256 `11584c0c3d3d2cc9033b5f8d26393878ad134513442b28c74152105a4a757297` (`first_time_setup_robot.gif` `7,983,771` B, unchanged).
  - Bundled weights [auto_heading_ori_weights.bin](../SlimeVR-Server/server/core/src/main/resources/ik/auto_heading_ori_weights.bin): **`2,635,036` B**, SHA-256 `7F73D3C10910FF61B97E266098A5AC1F5FA90E8003F12958F5C0BAA0CD62E674` (CMU-only, 100% MIT/Apache-2.0 clean).
- **Frozen Reference Baselines (`etalon/`, byte-exact Windows == Spark):**
  - `etalon/baseline_shark_v1.json`: **`1,410,258` B**, SHA-256 `a9b0abd040bfeb26a349dfdb48d8c274368892b149d15e10db90e5a7ee4dad68` (`28/28` captures, `5,992,214` frames, `10.5545 hr`, `REF_ALGO_VERSION = "ref_v3_2"`, `ref_algo_hash = b0019e030a7094c505cbf95ba78c72f4ce6067ee356d8214de01017f7f2c34de`, `server_version = "0b6adc1a"`, `dist/slimevr.jar` `c1bb3e67...8f2c`; diff vs Wave 2 `73ed1f5b4`: **`27 IMPROVED / 307 UNCHANGED / 18 TRADE-OFF / 32 expected K9=OFF`** with `0` genuine non-`K9=OFF` regressions, `KPI-4`/`KPI-8`/`KPI-10` 100% UNCHANGED, `unexplainedFlips` `1==1`, `unexplained_causal_yaw` `1224->1224`; live Spark self-diff **`384/384 UNCHANGED`**, `has_regression = false`, `max_abs_delta = 0.0`, `173.15 s` wall, `28/28` `.ref.npz` cache HITs, `0/0` NaNs, `0.000534 mm` live / `0.000000 mm` ref stretch).
  - `etalon/baseline_shark_v1_calib.json`: **`29,612` B**, SHA-256 `19b156095804a21bb718b54ba10513ab07fc4afe0ea6711d848d5a402a2f3e69` (`19/19` real `0` FA/FR, `cv_prop_mean 2.672 -> 2.626%`, `15/15` synth `max = 2.685 cm`, `-Xmx128M` `45 MB` ballast `1.03 < 6.0 MB` PASS).
- **Verified Gates (`0b6adc1a4` + `ref_v3_2`):**
  - **Gradle, JUnit, GUI & PR Review:** **`820/821` JUnit PASS** (`0` fail, `0` err, `1` optional absent-`001619` skip; `805/806` `:server:core` across `38` suites incl. `6/6` `Wave25SupportAndAutoCalibTest`, `6/6` `HighRateRecorderTest`, `2/2` `BatchHeapLimit128MTest` all `9` stages incl. `300 s / 60k`-frame & `23,999`-frame `-Xmx128M` `0.00 MB` retained + `15/15` `:server:desktop` across `3` suites incl. `9/9` `IkSidebandServerTest`), Spotless clean, `0` non-ASCII bytes, Android API 26 clean, `0` new `:server:core` deps, `0` methods `> 8,000 B`, `Bone.kt` and `server/core/build.gradle.kts` untouched, GUI `pnpm run lint` & `pnpm run build` PASS, Pass-2 & Pass-3 fresh `Model: "pro"` PR **`APPROVE`** (`0 P0 / 0 P1 / 0 P2`).
  - **Standalone 50k Soak, `--calib-eval` (`-Xmx128M`) & CMU `120 Hz` SIL:** 50k soak **`12.762 us/tick`** steady (`+0.02 MB`) / **`14.958 us/tick`** active-reset (`p95 = 19.2 us`, `p99 = 32.4 us`, `+0.00 MB`, **`0.000000 mm`** bone stretch, `~2x` faster default active tick with `K9=OFF`); `--calib-eval --heap-ballast-check` **`19/19`** real (`0` FA/FR, `cv_prop_mean 2.672 -> 2.626%`) + **`15/15`** synth (`max = 2.685 cm`) + `-Xmx128M` (`1.03 < 6.0 MB`) **PASS**; `120 Hz` CMU SIL **`27/27` PASS** (`100.00%`, `0.000 deg/ms/mm`, `3.41 s`).
  - **Spark `28/28` Continuous 11-KPI Gate (`0b6adc1a4` + `ref_v3_2`, `10.5545 hr` / `5,992,214` frames):** Diff vs Wave 2 `73ed1f5b4` (`178.16 s`) scored **`27 IMPROVED / 307 UNCHANGED / 18 TRADE-OFF / 32 expected K9=OFF`** (`0` genuine non-`K9=OFF` regressions; e.g. `t_rec_w -> 0.000 s`, `023041 R_THIGH->R_SHIN.max -34.30 deg`, `R_FOOT.max -8.46 cm`) + re-frozen baseline live Spark self-diff (**`384/384 UNCHANGED`**, `has_regression = false`, `max_abs_delta = 0.0`, `173.15 s` wall).

---

## 2. Hardware Rig & Protected Boundaries

- **Test Rig:** 9x calibrated `ICM-45686` 6-axis IMUs (SmolBrain R4 CRC `0xA2A32BD5`, `409.6 Hz` VQF rest-bias ON / motion-bias OFF, `~2.2 deg/hr` bench bias; `BMM350` mag unused) + Meta Quest Pro 6-DoF HMD, Windows 11, Ryzen 9 `9950X3D`, RTX 5090, `64 GiB` RAM, plus symmetric DGX Spark (GB10) mirror (`/home/nikki/Inverse Kinematic Heading Recovery/`).
- **Protected Untouchables:** Do NOT modify `Bone.kt`, `server/core/build.gradle.kts`, stock `C:\Program Files (x86)\SlimeVR Server\`, real `%APPDATA%\dev.slimevr.SlimeVR\vrconfig.yml` (keeps **`Filtering = OFF` (`none / 0%`)**; SHA-256 `915BC495FD0D914F5E132C9DAE557C24EBFB95F2C5632F1F2850E26AA0BAB7AF`), `feat/unified-slimevr-v1`, Anaconda/OS drivers, or DGX Spark `speech-to-text` (`port 8002`, keep `>= 2` CPU cores free on Spark and `>= 10 GB` RAM/VRAM free on Windows).
- **Core Physics & Repo Invariants:**
  - `0.000000 mm` bone stretch (pure `SO(3)` updates via `setRotationRaw` only).
  - Strictly downstream IK: zero upstream feedback into raw sensor fusion; never train `TinyOri` on `etalon/` or `SVF4` outputs.
  - Pure ASCII (`0` bytes > 127) in code/docs; keep all scratch scripts, logs, and exploratory outputs strictly inside disposable scratch directories on `E:` with zero links or runtime dependencies from retained files.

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
  8. Capture / Snapshot -> HighRateRecorder (privacy-sanitized SHARK-HRR-v1 dual-sink manual+calib 776 B SLIMEHR1) + IkHeadingManager 4 Hz snapshot (+Z n_xz visual)
```

- **Tracker Layouts & Edges:** **9T** slots `0=HIP, 1=WAIST, 2=CHEST, 3=L_THIGH, 4=R_THIGH, 5=L_SHIN, 6=R_SHIN, 7=L_UA, 8=R_UA`; **7T** omits `7..8`; **6T** omits `1,7,8` and bridges `HIP->CHEST` directly via `E8` (also simultaneous loop chord in `7T`/`9T`), plus `CHEST->HEAD` (`p_neck` + `[0.25, 0.90] Hz` CoM anchor).
- **Ports, Safe Defaults & Config:** Stock SolarXR `ws://127.0.0.1:21110`; sideband `http://127.0.0.1:21111/api/ik/status` (plus `POST /api/ik/reset-learned` and zero-PII `GET /api/ik/support-summary`); isolated settings and salted `T1..Tn` tracker pseudonym map (`trackerIdSalt`/`trackerIdMap`) live in `%APPDATA%\dev.slimevr.SlimeVR\ik_heading_config.yml`. Defaults: `K9` (`poseDisagreementGuardEnabled`) OFF, fresh-install `FiltersConfig` `none / 0.0f` (never overwrites existing `vrconfig.yml`), master SHARK ON/OFF bypass (`sharkEnabled = true`). Portables (`build_portable_zip.py`) run zero-trace with `--user-data-dir`, auto-cloning `vrconfig.yml` (`Filtering = OFF` on clone only) + `ik_heading_config.yml`, and routing `[200Hz]` / `autocalib_*` captures via `SLIMEVR_RECORDER_DIR`.

---

## 4. Key Commands

Run from `E:\Development\SlimeVR\Inverse Kinematic Heading Recovery\` (using your configured Python `3.11+` interpreter; set `JAVA_HOME=E:\Development\SlimeVR\SlimeVR-Server\.tooling\jdk\jdk-17.0.21.1+2` for Gradle/Java):

```powershell
"E:\Development\SlimeVR\SlimeVR-Server\Run_Custom_SlimeVR.cmd"
python tools\build_portable_zip.py --target all
python tools\sync_to_spark.py --code-only
python tools\run_ref_spike_gate.py --all --layout 9 --workers 10
python tools\run_cmu_sil_check.py --full
python tools\compare_live_vs_reference.py sessions_highrate\rec_2026-11-30_023041.slimebin --layout 9
python tools\run_replay_check.py --junit-only --junit-full
python tools\test_offline_ref_v32.py
python tools\slice_slimebin.py --help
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
5. **Multi-user hardware/protocol compatibility & friends beta (`blind_heldout`, [HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md](results/research/HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md) & [LESSONS_LEARNED.md](LESSONS_LEARNED.md) Sec 22-23):**
   - **Wave 1 (`Reference v3.2`, DONE in `SHARK`):** Landed all 4 offline reference fixes (`ref_v3_2`, `b0019e030a70`) across `tools/offline_pose_reconstructor.py` & `tools/forensic_reconstruct.py` (`tools/test_offline_ref_v32.py` `9/9 PASS`, `42`-clip sweep, `Model: "pro"` `APPROVE`, Spark `28/28` re-freeze).
   - **Wave 2 (`SlimeVR-Server alpha/v1 @ 73ed1f5b4`, DONE):** Landed Live Drop-Ins #4/#5, Protocol P0 hardware/rate rails, urgent `6T` `K9` + `HumanSkeleton` hemisphere safety, and `StampedLock` seqlocks (`810/811` JUnit `0` fail, `29.372 us/tick` soak `0.000000 mm`, `27/27` CMU SIL, `-Xmx128M` calib `19/19+15/15`, `28/28` Spark `4 IMPROVED / 373 UNCHANGED / 6 TRADE-OFF` + `384/384` re-freeze, `pro` Pass-3 `APPROVE`).
   - **Wave 2.5 (`SlimeVR-Server alpha/v1 @ 0b6adc1a4`, DONE):** Landed CI-only `upstream/main` sync (`09882576c`), conservative safe defaults (`K9=OFF`, fresh `FiltersConfig=none/0.0f`), privacy-first `SHARK-HRR-v1` recording metadata cleanup (salted `T1..Tn` IDs, strict allowlists, zero PII/HWIDs), dual-sink automatic calibration recording + hard `5:00` (`300 s`) auto-stop + `<= 24k` `-Xmx128M` compaction (`BlindTrackerAutoId` `6_000` G1 `< 512 KiB` cliff) + green UI save banner, and 3 UI support controls (master SHARK ON/OFF bypass, Reset All Learned State, zero-PII Copy Support Summary) (`820/821` JUnit, `12.762/14.958 us/tick` soak, `27/27` CMU SIL, `-Xmx128M` `19/19+15/15`, Spark `28/28` re-freeze `a9b0abd0...` `384/384 UNCHANGED`, `pro` Pass-2/3 `APPROVE`). Follow-up Wave 2 simplification pass queued before Wave 3.
   - **Wave 3 (Next - Unified Continuous Auto-Proportions & Shared Auto-Mount):** Polish deep `6T` flat-bow spine hunch and continuous velocity-weighted foot shuffles, port zero-threshold `UnifiedCalibrationSolver` into Kotlin atop Wave 2's clean input rails, and wire explicit `Automatic Mounting` onto the same engine with fixed bone lengths, plus broader `6T`/`7T`/`BNO085`/`BMI270` beta validation.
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
   - **Cross-Module Audit Findings & Treadmill/Pole-Swing Hardening:** Startup Leg Mounting (Phase-2 upright forward-walk `SessionShiftDetector` closed in `b6df2f9d1`), plus treadmill/pole-swing hardening targets from [TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md](results/research/TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md) (pre-lock `uChHat` spin gating, elevated-swing Case C / `yStandRef` guard, treadmill `Skating Correction` preset).

---

## 7. Archive File Map

- [CODE_MAP.md](CODE_MAP.md) - Exact `:server:core`, `:server:desktop`, `gui/`, and `tools/` symbol & line map
- [progress.md](progress.md) - Full chronological engineering log (`Phase 0-38` incl. Wave 1 `ref_v3_2`, Wave 2 `73ed1f5b4`, & Wave 2.5 `0b6adc1a4`)
- [LESSONS_LEARNED.md](LESSONS_LEARNED.md) - Hard physics laws, falsified experiments, proven pillars, and standing cross-module audit rule
- [README.md](README.md) - Upfront references link, launch, recording, Etalon / CMU SIL / spike-gate commands, and Python setup
- [references/REFERENCES.md](references/REFERENCES.md) - Categorized `300`-entry prior-art & attribution index (`247` live-verified external links)
- [DEVELOPMENT_STORY.md](DEVELOPMENT_STORY.md) - Plain-English narrative of architecture pivots and live fixes through Phase 38 / Wave 2.5 (`0b6adc1a4`)
- [engineering_review/AGENT_BRIEF.md](engineering_review/AGENT_BRIEF.md) - Shared team roles, scope, summary-only manager & handoff rules
- [engineering_review/CHECKLIST.md](engineering_review/CHECKLIST.md) - Permanent 5-lens IK engineering review checklist
- [engineering_review/REVIEWER_PLAYBOOK.md](engineering_review/REVIEWER_PLAYBOOK.md) - Pre-gate, PR review, Gradle/Spark speedup, and dispatch playbook
- [results/research/](results/research/) - Permanent research reports ([HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md](results/research/HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md), [LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md](results/research/LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md), [SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md), [SIMULATION_PIPELINE_SPEEDUP_20261201.md](results/research/SIMULATION_PIPELINE_SPEEDUP_20261201.md), [BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md](results/research/BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md), [TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md](results/research/TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md), `KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md`, `STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md`, `PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md`, `CONTROL_THEORY_HEADING_BIAS_RESEARCH.md`, `K9_FINAL_*`, etc.), plus [etalon/README.md](etalon/README.md) & [DISCORD_FIRST_TIME_GUIDE.md](results/friend_guide/DISCORD_FIRST_TIME_GUIDE.md)
