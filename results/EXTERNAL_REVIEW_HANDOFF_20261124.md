# External Independent AI Engineering Review & Audit Packet (`2026-11-24`)

- **Target System:** Custom Pure-Kotlin Unified Full-Body Tracking Stack on `SlimeVR-Server` (`v21.1.0` base, branch `feat/unified-slimevr-v1`)
- **Snapshot Timestamp:** `2026-11-24 03:26 +0100` (`2026-11-24 02:26 UTC`)
- **Packet Purpose:** Self-contained, brutally honest technical dossier enabling a **completely separate, independent AI** (with zero prior conversation context) to ruthlessly evaluate our engineering process, zero-leakage experimental validity, mathematical soundness, codebase footprint (`+16,236 / -49` lines across 42 files), failure history, and missed simpler alternatives.

---

## 1. Reviewer Orientation & Executive Snapshot (`2026-11-24 03:26 +0100`)

### 1.1 Hardware, Firmware & VR Environment
- **Inertial Trackers:** `9x` physical `ICM-45686` 6-axis IMUs (no magnetometers; `3.8 mdps/sqrt(Hz)` gyro noise, `70 ug/sqrt(Hz)` accel noise, `±0.005 deg/s/C` thermal stability, `~2.2 deg/hr` bias instability). Running custom firmware build CRC `0xA2A32BD5` with per-device gyro sensitivity & cross-axis calibration, VQF at `409.6 samples/s` (~`102.4 Hz` UI bandwidth, ~`205 Hz` pose publication), VQF rest-bias learning **ON**, motion-bias learning **OFF**. Actual Wi-Fi arrival in 2-hour live play: `141.4-151.8 Hz` (`p50` queue age `1.65-2.55 ms`).
- **Physical Placements (Nikki, `1.76 m` stature):** `HIP` (back below iliac crest), `WAIST` (back), `CHEST` (front mid-sternum), `L/R_UPPER_ARM` (outer bicep), `L/R_THIGH` (front above knee), `L/R_SHIN` (lateral `±45 deg` front-left / front-right above ankle).
- **VR & Host Hardware:** Meta Quest Pro HMD + 2 Touch Pro controllers (`HEAD` 6-DoF native tracking always active; controllers intermittent/disconnected in several test runs), Windows 11, AMD Ryzen 9 `9950X3D` (`16C/32T`: CCD0 `96 MB` 3D V-Cache `0x0000FFFF` used by VRChat/SteamVR, CCD1 `32 MB` `0xFFFF0000`), NVIDIA RTX 5090 (`32 GiB` VRAM), `64 GiB` DDR5 RAM.
- **Stock Preservation & Config Isolation:** Upstream SlimeVR `v21.1.0` at `C:\Program Files (x86)\SlimeVR Server\` and stock SolarXR (`ws://localhost:21110`) remain **100% untouched**. Active `%APPDATA%\dev.slimevr.SlimeVR\vrconfig.yml` stores calibrated proportions (`vrconfig_backup_20261123_0308.yml` preserved) and **`Filtering = OFF` (`none`, `0%` prediction)**; custom toggles and warm-started `u_hat` strap offsets live in sibling `%APPDATA%\dev.slimevr.SlimeVR\ik_heading_config.yml`.

### 1.2 Exact Git, Test & Disk Deployment State (Verified Read-Only)
- **Repository & Branch:** [SlimeVR-Server](file:///E:/Development/SlimeVR/SlimeVR-Server), branch `feat/unified-slimevr-v1`, cleanly branched from exact tag `v21.1.0` (`c11dc54ed`).
- **Git HEAD:** `53e2a46a8d40bc824d7decd8a35fa9bf4a6f4099` (`2026-11-24 01:44:45 +0100`).
- **JUnit Test Suite:** **`511 / 511` PASS** across 16 test XML reports in `server/core/build/test-results/test/` (`0` failures, `0` errors, `0` skipped), executed cleanly at `0e3c3c688`.
- **CRITICAL DEPLOYMENT SPLIT ON DISK (Must Not Be Conflated):**
  - **Currently staged/running JAR (`dist\slimevr.jar`):** Commit **`1c3af3311`** (`33,111,764` bytes, built `2026-11-23 22:49:06 +0100`). Live SlimeVR `java.exe` held the file lock when the later Session 10 backend compiled.
  - **Latest compiled backend JAR awaiting swap (`server\desktop\build\libs\slimevr.jar`):** Commit **`0e3c3c688`** (`33,123,930` bytes, built `2026-11-24 01:43:01 +0100`), containing all 6 Session 10 2-hour edge-case fixes (`HMD-on-table`, `duck-foot R_SHIN`, `0.30 m` radial strap cap, bout-segmented `AutoBone`, `kneeling` gate, `gentle-walk Mermaid`). **It has NOT yet replaced `dist\slimevr.jar` or run live in VR.**
  - **Electron GUI (`gui\out\`):** Built cleanly at HEAD `53e2a46a8` (`Sidebar.tsx` 4 Hz atom re-render cleanup).

### 1.3 Nikki's Live VR Verdict vs. Offline Benchmarks (Strictly Separated)
- **Official Live VR Verdict (`2026-11-24 03:22 +0100`, post-transcript live usage on running `1c3af3311` / `53e2a46a8`):**
  - **UI:** In a reasonable working state.
  - **Butt lift (90-113 deg forward bends):** Fully solved.
  - **Springiness (walking, crouching, floor-to-stand):** Almost non-existent.
  - **Heading stability:** Improved beyond the ~15-minute baseline to **~30 minutes pretty stable**.
- **Open Live Observation (`2026-11-24 03:26 +0100`):** Nikki observed **one wrong-direction lock** live on the currently running `dist\slimevr.jar` (`1c3af3311`). Because this occurred after `chronos.txt` ended (`01:45:34 +0100`) and Session 10 ended (`01:00:53 +0100`), **no `.slimebin` recording or server log of the `03:26` incident has been captured or dissected yet**. It is kept strictly separate from verified offline benchmarks and Session 10's `1,099,623`-frame audit, and analyzed candidly in Section 6.3.

---

## 2. Exact Codebase Footprint & Complexity Audit (`v21.1.0..53e2a46a8`)

All line counts below are verified directly from `git -C "E:\Development\SlimeVR\SlimeVR-Server" diff --numstat v21.1.0..HEAD` (**42 files touched/added: `+16,236 / -49` text lines + 4 binary files**).

### 2.1 Category A - Stock SlimeVR Server Edits (`+229 / -47` across 9 files; `Bone.kt` = `0 / 0`)

| File | `+` | `-` | Exact Modification Scope |
|---|---:|---:|---|
| `server/core/build.gradle.kts` | `4` | `0` | Gradle wiring / resource configuration |
| `server/core/src/main/java/dev/slimevr/VRServer.kt` | `61` | `27` | Wire `IkHeadingManager`, `IkSidebandServer`, `WindowsThreadScheduler` ideal CPU hint, shutdown cleanup |
| `server/core/src/main/java/dev/slimevr/config/ConfigManager.java` | `4` | `0` | Expose `atomicMove` / config path visibility for sibling `ik_heading_config.yml` |
| `server/core/src/main/java/dev/slimevr/tracking/processor/skeleton/HumanSkeleton.kt` | `35` | `2` | `preUpdatePose()`, downstream `applyAutoHeadingDownstream()`, `rigidPip.update()`, post-PIP `updateWithConstraints(false)`, `HighRateRecorder` hooks |
| `server/core/src/main/java/dev/slimevr/tracking/trackers/Tracker.kt` | `16` | `13` | Add `lastDataTickNs` monotonic stamp + deduplicate `System.currentTimeMillis()` calls in `tick()` |
| `server/core/src/main/java/dev/slimevr/tracking/trackers/TrackerResetsHandler.kt` | `84` | `1` | Add `getWorldHeadingFix()`, `getWorldAdjustedAccel()`, `applyContinuousMountingFromStand()`, reset event listeners |
| `server/core/src/main/java/dev/slimevr/tracking/trackers/TrackerUtils.kt` | `14` | `1` | Zero-alloc 2..5-arg `@JvmStatic` overloads replacing `vararg` (~15k+ `Tracker[]`/s saved) |
| `server/desktop/src/main/java/dev/slimevr/desktop/Main.kt` | `2` | `0` | Invoke `WindowsHighResTimer.enable()` at startup + populate `HighRateRecorder.serverVersion` |
| `server/desktop/.../hid/DesktopHIDManager.kt` | `9` | `3` | Reuse `qScratch`, `aScratch`, `mScratch` arrays instead of per-packet `IntArray` allocs |
| **Subtotal (8 Kotlin/Java + 1 Gradle)** | **`229`** | **`47`** | **`Bone.kt` = `0 / 0`; `LegTweaks.kt` = `0 / 0` (stock behavior preserved)** |

### 2.2 Category B - 12 New Pure-Kotlin Server Modules (`+10,225 / -0`)

| File | LOC | Primary Responsibility |
|---|---:|---|
| `server/core/.../ik/ContinuousMountingCalibrator.kt` | `1,780` | `Continuous_TiltSVD` Huber-IRLS + `Fused_SVF4_WalkSwing` Mermaid-Legs walk polish + I-pose reset |
| `server/core/.../ik/AutoHeadingRecovery.kt` | `1,461` | `FusSafe_Kotlin v2`, 5 Hz / 25 Hz rings, SVF4 yaw align, HMD-off-head/kneeling/duck-foot guards, MHE |
| `server/core/.../ik/AutoHeadingOriKotlinNet.kt` | `1,189` | Hand-written zero-alloc Conv1D + Cross-Tracker Attention + iterative RAFT-style MLP (`658,759` f32) |
| `server/core/.../ik/OnlineStrapSelfID.kt` | `1,105` | 4-pole causal SVF4 (`fc=3.0 Hz`), 8-edge 6x6 Gram + Cholesky, HMD-live upright guard, GREEN lock |
| `server/core/.../ik/RigidPip9ImuV3.kt` | `991` | 50 Hz 138-dim curved-beam feature packer, SwiGLU + 3x ResGRU (`1,454,232` f32), 1000 Hz SLERP, damper |
| `server/core/.../ik/PhysicsProportionsCalibrator.kt` | `970` | `ProportionsDetector` + bout-segmented head/neck & lower-body Gauss-Newton/IRLS solver |
| `server/core/.../skeleton/HighRateRecorder.kt` | `824` | Zero-GC 512x776 B pool + `SLIMEHR1` binary writer on CCD1 IO thread (`~9.3 MB/min` @ 200 Hz) |
| `server/core/.../ik/IkHeadingManager.kt` | `663` | Coordinator across all pillars, 4 Hz `@Volatile` snapshot, 9-tracker `pcbLocalRot` visual builder |
| `server/core/.../ik/WindowsThreadScheduler.kt` | `485` | Win32 JNA `GetLogicalProcessorInformationEx` L3 topology + CCD1 affinity & `THREAD_PRIORITY_IDLE` |
| `server/core/.../ik/IkSidebandServer.kt` | `419` | JDK `HttpServer` loopback REST + 4 Hz cached-byte SSE on `127.0.0.1:21111` |
| `server/desktop/.../WindowsHighResTimer.kt` | `172` | Win32 JNA clear `PROCESS_POWER_THROTTLING` (`0x4\|0x1`) + `NtSetTimerResolution(0.5ms)` |
| `server/core/.../ik/IkHeadingConfigManager.kt` | `166` | Atomic Jackson YAML persistence in sibling `ik_heading_config.yml` (`0.30 m` radial cap) |
| **Subtotal (12 new Kotlin files)** | **`10,225`** | **11 in `server/core` (`10,053` LOC) + 1 in `server/desktop` (`172` LOC)** |

### 2.3 Category C - GUI Files (`+1,823 / -2` across 8 files)

| File | `+` | `-` | Scope |
|---|---:|---:|---|
| `gui/src/components/home/SmartTrackingBar.tsx` | `748` | `0` | Home bar toggles, `Ready` / `PAUSED_CALIB` / `UNAVAILABLE` states, `Auto Mount` banner, `200Hz` REC pill |
| `gui/src/hooks/smart-tracking.ts` | `401` | `0` | `127.0.0.1:21111` SSE + REST hook with `probeAbort` duplicate-probe guard |
| `gui/src/components/widgets/SkeletonVisualizerWidget.tsx` | `238` | `2` | 9 learned 3D PCB tracker boxes (`pcbLocalRot`), radial projection, zero-alloc sync, collapsed 0% GPU skip |
| `gui/src/components/home/PhysicsProportionsModal.tsx` | `205` | `0` | Better AutoBone 3-step capture/review/apply modal |
| `gui/src/components/home/SmartTrackingSettingsModal.tsx` | `134` | `0` | Warm-start toggle, Re-learn / Clear straps, low-impact scheduling toggle, Stay Aligned note |
| `gui/public/i18n/en/translation.ftl` | `60` | `0` | English Fluent UI strings |
| `gui/src/components/Sidebar.tsx` | `35` | `0` | Toggle 3D preview + `53e2a46a8` 4 Hz atom re-render avoidance |
| `gui/src/components/home/Home.tsx` | `2` | `0` | Mount `SmartTrackingBar` on Home |

### 2.4 Categories D & E - JUnit Tests (`+3,959 / -0`, 9 files) & Binaries (`4` files)

| File | LOC / Size | Verification Scope |
|---|---:|---|
| `server/core/.../unit/ContinuousMountingCalibratorTest.kt` | `732` | `Continuous_TiltSVD`, `bow_25deg`, `clean_0deg`, low-tilt shin skip, I-pose `resetFloorLevel` |
| `server/core/.../unit/Session10HardeningTest.kt` | `709` | HMD-on-table (`AutoHeading`, `OnlineStrapSelfID`, `RigidPip9ImuV3`), duck-foot `R_SHIN`, `0.30 m` radial reload, bout-segmented `AutoBone`, kneeling gate, gentle-walk Mermaid |
| `server/core/.../unit/AutoHeadingRecoveryTest.kt` | `588` | PyTorch parity (`0.000010 deg`), `FusSafe v2` sideways-head `0.00 deg`, `setRotationRaw` `0.0000 mm` jump, `svfRoomMed` guard, `0.5 deg/s` slew & `<0.05 deg` snap |
| `server/core/.../unit/PerformanceAndLeakSoakTest.kt` | `399` | 50,000-tick end-to-end soak (`+0.00 MB` heap), `RigidPIP` & `SelfID` latency budgets, `WindowsThreadScheduler` multi-CPU topology tests |
| `server/core/.../unit/RigidPip9ImuV3Test.kt` | `348` | PyTorch 3D FK parity (`0.00060 mm`), `0.000000 mm` bone stretch, floor-rise damper, post-PIP constraints |
| `server/core/.../unit/HighRateRecorderTest.kt` | `335` | Zero-GC ring pool, `SLIMEHR1` round-trip binary/reset/meta integrity |
| `server/core/.../unit/OnlineStrapSelfIdTest.kt` | `320` | Exact SVF4 step, 8-edge Cholesky closure, 120 s still `0/8` false-green, `waitingForReset` & corrupt-prior guard |
| `server/core/.../unit/UnifiedReplayTest.kt` | `311` | Multi-module pipeline replay consistency |
| `server/core/.../unit/IkSidebandServerTest.kt` | `217` | Loopback HTTP/SSE lifecycle, `64 KB` POST limit, SSE leak check, `pcbLocalRot` visual normal |
| `auto_heading_ori_weights.bin` + `rigid_pip_9imu_v3_50hz_weights.bin` | `2,635,036` + `5,816,928` B | Raw little-endian float32 neural weights (`8,451,964` B = `8.45 MB` decimal / `8.06 MiB`) |
| `auto_heading_parity_fixture.tsv.gz` + `rigid_pip_v3_50hz_parity_fixture.tsv.gz` | Test fixtures | PyTorch-to-Kotlin numerical parity test fixtures (`6,579` rows for PIP v3) |

### 2.5 Why `10,225` Server Lines Exist (Prime Audit Target)
We deliberately banned native C++/CUDA/ONNX Runtime/BLAS DLLs so SlimeVR ships as one pure-JVM fat JAR (`0% GPU / 0 MB VRAM`, zero native ABI crashes). Consequently, every layer of numerical machinery was written by hand in Kotlin: tiled float32 GEMM, fused SwiGLU, Cody-Waite `fastExp`, multi-head spatial attention, 3-layer GRU inference, SVF4 filters, 6x6 Cholesky, 3x3 SVD/Jacobi, Huber-IRLS, Win32 JNA calls, an HTTP/SSE server, and a binary `.slimebin` ring recorder. **Honest tradeoff & defect:** quaternion/3x3 helpers, SVF4 loops, Huber-2D yaw alignment, and SVD are partially duplicated across `OnlineStrapSelfID`, `AutoHeadingRecovery`, `ContinuousMountingCalibrator`, and `PhysicsProportionsCalibrator`. Section 6.1 flags both the zero-DLL decision and this duplication for ruthless critique.

### 2.6 Git Commit Ledger (`E:\Development\SlimeVR\SlimeVR-Server`)

| Branch | Commit | Local Time (`+0100`) | Milestone & Disposition |
|---|---|---|---|
| `v21.1.0` (tag) | `c11dc54ed` | Upstream base | Stock SlimeVR Server v21.1.0 |
| `feat/closed-chain-v2-floor-anchor` | `929825eb7` | `2026-11-23 04:47:36` | `ClosedChain_v2_Y` stretchy spine -> **REJECTED live** (`82.4-98.9 mm` stretch) |
| `feat/rigid-angle-ik-v2` | `6f05aed4a` | `2026-11-23 07:32:23` | `RigidAngleIK_v2` pure-math rigid IK -> **REJECTED live** (`c_sup` floor-switch grab) |
| `feat/rigid-pip-9imu-v2` | `3aad0b67c` | `2026-11-23 09:30:19` | `RigidPIP_9IMU_v2` zero-threshold GRU -> positive feel, `-4.7..-5.2 cm` bend over-push |
| `feat/rigid-pip-9imu-v2` | `626f5d363` | `2026-11-23 09:51:57` | Zero-GC ~200 Hz `HighRateRecorder` (`.slimebin`) |
| `feat/rigid-pip-9imu-v2` | `73264e9af` | `2026-11-23 10:26:25` | `timeBeginPeriod(1)` alone (still plateaued at `70.6 Hz`) |
| `feat/rigid-pip-9imu-v2` | `1eb6241eb` | `2026-11-23 10:47:13` | Clear Win11 `ProcessPowerThrottling` + `0.5 ms` timer -> **`161.6 Hz` live** |
| `feat/unified-slimevr-v1` | `9905475f3` | `2026-11-23 12:33:19` | Wave 2A pure-Kotlin 4 pillars + Proportions + Sideband (`489/489` JUnit) |
| `feat/unified-slimevr-v1` | `fe1e2d6f0` | `2026-11-23 12:45:36` | Wave 2B Electron GUI `SmartTrackingBar` + 3D boxes |
| `feat/unified-slimevr-v1` | `13a618d8b` | `2026-11-23 13:05:11` | Wave 3 `WindowsThreadScheduler`, `FusSafe v2`, `pcbLocalRot`, `+0.00 MB` soak (`495/495`) |
| `feat/unified-slimevr-v1` | `9c15d1404` | `2026-11-23 21:17:54` | `ContinuousMountingCalibrator` (`Continuous_TiltSVD` + Mermaid walk polish, `500/500`) |
| `feat/unified-slimevr-v1` | `1bd02a5b5` | `2026-11-23 21:22:55` | GUI `Auto Mount` Start/Stop controls |
| `feat/unified-slimevr-v1` | `1c3af3311` | `2026-11-23 22:48:02` | Session 9 5 surgical fixes (`505/505`); **currently running in `dist\slimevr.jar`** |
| `feat/unified-slimevr-v1` | `7761e7d52` | `2026-11-23 22:54:31` | GUI `PAUSED_CALIB` / `UNAVAILABLE` `autoHeading` badges |
| `feat/unified-slimevr-v1` | `0e3c3c688` | `2026-11-24 01:41:49` | Session 10 6 edge-case fixes (`511/511`); **pending in `server\desktop\build\libs\slimevr.jar`** |
| `feat/unified-slimevr-v1` (HEAD) | `53e2a46a8` | `2026-11-24 01:44:45` | GUI `Sidebar.tsx` 4 Hz atom re-render cleanup |

---

## 3. Complete Chronological Development Story (Phase 0 through Phase 9)

**Timezone Alignment Note:** The 3,863-line conversation log [chronos.txt](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/chronos.txt) logs turns in **UTC (`Z`)** (`2026-11-22T06:53:23Z` to `2026-11-24T00:45:34Z`), whereas session directories, `.slimebin` filenames, SlimeVR server logs, and git commits use **Berlin local time (`UTC+1` / `+0100`)** (e.g., Turn 28 at `2026-11-23T00:20:56Z` = `01:20:56 +0100`, matching `2026-11-23_012120_682449_readonly_play`). Local `+0100` timestamps are used below unless noted.

### Phase 0: Pre-Transcript Foundation & Rounds 1-6 (Before `2026-11-22 07:53 +0100`)
- **Starting Baseline:** Clean `ICM-45686` gyro calibration (`0xA2A32BD5`), 25 Hz SolarXR (`slime_capture.py`) + SteamVR (`steam_capture.py`) logging on a 4.5-hr play session (`2026-11-22_064316_readonly_play`: `21` audited yaw resets + `6` disjoint 2-min windows `Phys6`), plus historical BVHs (`reset-walk.bvh`, etc.). Historical CSVs recorded `raw_*` (pre-reset fused orientations, not raw gyro/accel) and lacked `linear_accel_x/y/z`.
- **Early Heuristic & Supervised Failures:**
  - *90-s personal median:* Beat zero on 4 early resets (`3.06°` vs `5.36°` hip-rel), **failed prospectively** on 13 forward resets (`3.07°` vs `2.86°` zero) and broke on floor bouts (`09:49:46`).
  - *Spark denoiser (`27,081` params) & reset-supervised MLP (`105` params):* Detected synthetic ramps yet **worsened untouched motion** (`10.71°` vs `3.57°` zero; `5.07°` vs `3.68°` zero).
  - *Single-cue geometric checks:* Functional knee hinge (`VQF/qmt`) missed static flexed-knee twists by `9.6°`; controller-to-elbow reach hit a **`+79°` false cue**; planted-foot solver broke on imperfect segment lengths; Oculus driver recenter jumped `3.72 m` in 1 frame (`09:10:07`).
  - *Round 6 9-yaw DP (`research_round6/blind_joint`):* Cut `±180°` (`96.6° -> 23.4°` room), **but** worsened `±30°` (`15.3° -> 17.1°`) and invented `16.3°` room (`10.8°` hip-rel) on untouched `0°` sham (`68.4°` in floor Window 6).

### Phase 1: Literature Review & First Neural-IK Prototypes (`2026-11-22 07:53 - 11:35 +0100`)
- **Survey:** Audited `SlimeVR StayAligned` (relies on relaxed-pose slamming, blind to arms/HMD), `dlaidig/qmt`, `TIC` (`arXiv:2506.10580`), `MagShield` (`arXiv:2506.22907`), `MOSAIC / Wear and Go` (`arXiv:2611.22894`), `MODA` (CVPR 2025 drift augmentation + hard negatives), `HMD-Poser`, and `PIP`. Rejected frame-wise angle regressors and planar arm toys.
- **Root Cause Catch (`Round 6 +23.6° Sham Bias`):** `prepare_bvh_data.py` proved `research_round6/blind_joint/profile.py` let `wrist_y` hit its `0.17 m` bound and absorb `yaw_rad = +26.2°`, creating `round6_personal sham = 14.33°`.
- **Zero-Leakage Neural Prototypes (trained strictly on disjoint BVHs + `063534`):** `NMP-TTO` (`7.28°` room / `4.66°` hip-rel on upright `Phys6`, `0%` floor harm) and `MOSAIC 9-Knob Transformer` (`14.7°` all-6, `0.7°` sham gated).

### Phase 2: LAFAN1 Rigid-Body Simulator, Orientation Wall & 25 Hz Linear Accel (`2026-11-22 11:36 - 18:18 +0100`)
- **Simulator (`sim_physical_imu.py`):** Built LAFAN1 5 Hz physical corpus (`77` clips, `4.6 hr`, `< 2.1e-4 m/s^2` transport error, `C^1` nonlinear drift).
- **Orientation Peak (`MOSAIC-v2 + NMP-v3 + 18° Agreement Gate + Median-Centered Abstention`):** Reached `5.08° R / 4.46° H` on `Phys6 ±180°` (`0.16°` sham, `0.0%` floor harm) and beat ZERO on `Real21` (`4.42° R / 4.77° H` vs `4.64° R / 4.99° H`, `1.1-2.4%` harm). **Physical Limit Found:** Orientation-only hits a `~3-4°` relative / `~5-7°` room observability floor indistinguishable from posture asymmetry (`~2-5°`).
- **Proportions & Accel Lever-Arm (`r_i`) Self-ID (`eval_proportions.py`, `verify_100hz_lever_arm_selfid.py`):**
  - Ordinary 2-min play failed on lower-body proportions (`4.66 vs 2.37 cm`), whereas a **15-s deliberate sequence** (head nods + arm reaches + 2 deep squats + bow) achieved `0.85 cm` all-6 MAE (>2x better than Conv1D `1.82 cm`).
  - Under daily shifted straps (`±6 cm` axial, `±3 cm` radial) + `2°` tilt + VQF leakage, **2-min online 3D `r_i` self-ID @ 25 Hz** recovered straps (`4.80 -> 1.68 cm`) and collapsed heading MAE to `0.29-0.39°` @ 25 Hz (`1.16-1.75°` @ 5 Hz). `summary_mosaic_v2_accel_ablation.json` showed `1.2°` dynamic VQF tilt leaks `~0.21 m/s^2` (near gentle walking `0.32 m/s^2`), proving `>= 25 Hz` + explicit `r_i` self-ID is required.

### Phase 3: 19-Hr 25 Hz Corpus, SOTA Upgrades & Audit Catches (`2026-11-22 18:23 - 2026-11-23 01:20 +0100`)
- **Corpus (`5,694` clips, `932 MB` across LAFAN1 + Bandai Namco + CMU + BVHs):** Built `PhysicsNeural25Hz` (`1.4-1.8M`), `IterMOSAIC-v3` (`10.2M ori / 10.9M ms25`), and `FlowMotionPrior-v2` (`9.8M` DiT).
- **Critical Audit Catches:**
  - *204 GB Pagefile Blowup (`PID 38260`):* `load_5hz_view` repeatedly opened `.npz` streams inside a 5.6k loop; fixed via float32 streaming + `num_workers = 0`.
  - *Soft-Tissue Wobble Blowup (`0.29° -> 2.72°`):* `6-10 Hz` wobble broke raw finite differences; adding a **`4.2 Hz` anti-wobble LP** + wobble reliability CNN restored `0.72°` (`tight_2deg`) and `1.62 cm` strap recovery.
  - *`FlowMotionPrior-v2` Negative Result:* Scored worse than `NMP-v3` (`8.23°` vs `5.08°` room on `Phys6`), confirming physical observability limits orientation-only TTO.
  - **CRITICAL Audit Catch (`audit_phase3_25hz.py`):** Caught `itermosaic_v3_ms25` reading un-wobbled `stream["w_body"]` while `physics_neural_25hz` differentiated corrupted `q_meas`. Re-scoring `itermosaic_v3_ms25` on corrupted `q_meas + 4.2 Hz LP` yielded honest parity (`0.84°` Nikki `tight_2deg`, `1.19°` LAFAN-Up, `2.75-2.84 cm` strap), marking `0.27°` strictly as hardware-gyro ceiling.

### Phase 4: First Live 25 Hz Accel Captures (Sessions 1-5) & `ClosedChain_v2_Y` Rejection #1 (`2026-11-23 01:20 - 06:00 +0100`)
- **Live 25 Hz Recordings (`sessions/`, ~75 min total):**
  - `012120` (`24.5 min`, play + mid-session chest/waist strap move + `Seg C` calibration), `022029` (`27 min` normal play), `024803` (`7.5 min` 180-deg bicep curls + squats + head turns).
  - `032025` (`3.9 min`, ground-truth Quest Pro controllers placed physically on **floor, hips, and knees** during 90-113 deg straight-leg bends).
  - `034757` (`12.4 min`, floor spins, kneeling, chair sitting, and live `Prediction 20% / 0% / 10%` A/B/C side-step test).
- **Hardware Physics Discoveries (`eval_live_accel_20261123.py`):**
  - Caught SlimeVR's right-side `B_i` mounting frame (`Y(psi_i)` from `w_adj = Y(psi_i) @ w_raw` jumped 8-edge accel correlation from `r = -0.18` naive to `+0.7705` raw / `+0.934` `HIP->WAIST`).
  - Measured `ICM-45686` still-frame gravity error (`0.000-0.017 m/s^2`), real soft-tissue wobble peaking at **`6.0 Hz` (`29.5%` thigh power)**, and isotropic reset-pose offsets (`L_ARM -19.0°, R_ARM +17.5°`).
  - Audited `Prediction 10-20%`: caused `-30..-36 ms` lag, `4.3-5.0 cm` p95 (`8.6 cm` peak) foot overshoot, 3x quiet jiggle, and `+28 ms` `adj`-vs-`raw` phase desync; **`Filtering = OFF`** gives `0.0 ms` lag.
- **Calibrated `vrconfig.yml` & Butt-Lift Smoking Gun (`032025`):** Writing 11 calibrated proportions from `024803` cut head-circle bob `-63%..-81%` and arm error `-26%..-56%`, **but `032025` exposed `+8.4..+12.6 cm` foot lift and `+3.3..+8.4 cm` hip lift on 90-113 deg bends** (50% from `headShift` pitching up, 50% from sternum pitch `93-115°` hanging straight spine sticks downward).
- **LIVE REJECTION #1 - `ClosedChain_v2_Y` (`929825eb7`):**
  - Passed 10/10 offline checks (`0.0010 mm` parity) - after fixing `slimevr.exe` swallowing `argv[1]` (`_ --path`) - **but Nikki rejected it immediately in VR**: *"feels like I have a spring integrated into me... I see it's stretching... I'm not stretchy. Am I squishy?"*
  - Cause: `Bone.offsetWorldY()` stretched spine bones by **`82.4-98.9 mm`**, creating `±2.5 cm` step bounce. Established **Hard Law #1: `0.000 mm` bone stretch EVER.**

### Phase 5: Rigid Solvers - `RigidAngleIK_v2` (Rejection #2) -> `RigidPIP_v2` -> `161.6 Hz` Timer (`2026-11-23 06:06 - 11:15 +0100`)
- **LIVE REJECTION #2 - `RigidAngleIK_v2` (`6f05aed4a`):** Assistant ported the pure-math rigid solver (`0.00018 mm` stretch, `0.00 cm` walk bounce, `4.6°` Lock-Head knee bend). Nikki **rejected it live**: reactive floor-contact `c_sup` grabbed/released during bent-over side-steps even with `LegTweaks` OFF. Retired reactive floor-contact switches for spine posture.
- **`RigidPIP_9IMU_v2` (`3aad0b67c`) + `HighRateRecorder` (`626f5d363`):** Zero-threshold GRU (`2.85 MB`, `0.172 ms/step`) earned Nikki's first positive live feel on walking/bending, while showing slight downward push on straight bends and motivating `HighRateRecorder` (`SLIMEHR1`, ~200 Hz).
- **Sessions 6-8 & Windows 11 `15.6 ms` Timer Discovery (`095834` -> `102938` -> `105837`):**
  - Session 6 (`095834`, `72.4 Hz`) caught `RigidPIP_v2`'s `-4.7..-5.2 cm` flat-bend over-push and `p50 dt = 15.42 ms`.
  - Session 7 (`102938`, `73264e9af`) added `timeBeginPeriod(1)` alone - **still stuck at `70.6 Hz`** due to Windows 11 `PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION (0x4)` + `EXECUTION_SPEED (0x1)` on child `java.exe`.
  - Session 8 (`105837`, `1eb6241eb`) cleared `ProcessPowerThrottling` + `NtSetTimerResolution(0.5ms)`, unlocking **`161.6 Hz` live** (`165.4 Hz` post-mount, `0` drops, `0.00 ms` `R_adj`-vs-`R_raw`). Nikki immediately felt snappier full-body and controller response.

### Phase 6: Unified Pure-Kotlin Stack, Blind-Spot Audits & Continuous Auto Mount (`2026-11-23 11:17 - 21:39 +0100`)
- **Wave 1/2A/2B (`9905475f3` + `fe1e2d6f0`, `489/489` JUnit):** Added `TrackerResetsHandler.getWorldHeadingFix()`, `OnlineStrapSelfID` (`71.15-73.85%` closure, `0/8` false-green), `AutoHeadingRecovery`, `RigidPip9ImuV3` (4 curved-beam scalars `r=+0.9556`, 50 Hz native), `PhysicsProportionsCalibrator`, `IkSidebandServer` (`:21111`), and Electron `SmartTrackingBar` + 3D boxes.
- **Wave 3 Critical Audit Catches (`13a618d8b`, `495/495` JUnit):**
  - **`FusSafe v1` Sideways-Head Pull (`phase4_blindspot_audit.md`):** Looking `±45/90/180°` dragged `v1` `7.25-175.61°`; fixed in **`FusSafe v2`** -> **`0.00°` (8/8)**, All-12 harm **`-68%`**. Also verified `+8.63 ms` HMD lag is negligible (`<= 0.04°`) and rejected Seel knee-hinge `omega` (`6.24-27.91°` vs `3.13°`) and HMD velocity (`33.4-72.2°`).
  - **3D PCB Orientation & `0.61 cm/deg` Shin Tilt (`phase4_t1b_strap_geometry_audit.json`):** Fixed boxes using `pcbWorldRot = getWorldHeadingFix() * getRawRotation()` + outward `+Z` visual projection (`"This actually looks good"`), and fixed walk-GIF head-slam artifact via constant `y_floor`.
  - **Compute & Leak Isolation:** Pinned background threads to `9950X3D` CCD1 `0xFF000000` (`IDLE -15`), soft `SetThreadIdealProcessor(22)` for `VRServer`, `0% GPU / 0 MB VRAM`, `+0.00 MB` 50k-tick soak, `0.243 ms/step` `RigidPIP_v3`, `0.372 us/tick` `StrapSelfID`.
- **VRChat IK Research & Continuous Auto Mount (`9c15d1404` + `1bd02a5b5`):** Verified VRChat knee bend occurs on Vive/Tundra too (`5%` leg shortfall = `~36°`). Caught `TinyOri` blindness (`-4%`) under true `mountFix^-1 * rot * mountFix` bow-legged conjugation; replaced with **`Fused_SVF4_WalkSwing`** + **`Continuous_TiltSVD`** (`0.48/0.92°` blind Ski Pose, `-91.4%` `bow_25°`, `0.00°` clean harm, `500/500` JUnit).

### Phase 7-9: Session 9 Live Bugs, Session 10 2-Hr Hardening & `03:26` Observation (`2026-11-23 21:40 - 2026-11-24 03:26`)
- **Session 9 (`214714`, `10.8 min @ 163.7 Hz`, build `9c15d1404`):** `autoHeadingEnabled: true` live exposed **5 forensic bugs** (`live_test_forensics_20261123_night.md`), fixed in **`1c3af3311`** + **`7761e7d52`** (`505/505` JUnit; staged in `dist\slimevr.jar`):
  1. `rotateBoneYaw()` called `setRotation` instead of `setRotationRaw` -> doubled `rotationOffset` (`+54.4°` upward feet at `2:05, 2:15, 2:50, 3:55`, `+3.36 cm` hip-socket lift).
  2. Unmounted `21:43:12` `OnlineStrapSelfID` persisted poisoned `12-29 cm` offsets + `svfRoomMed` `+8.03°` `else` leak + `28-47 s` MHE decay tail.
  3. `2.5 s` `ContinuousMount` soft-fallback locked while moving (`-4.95°` chest pitch, `R_UA -20.39°`), whereas 8/9 trackers matched Ski #3 to `0.45-2.61°` and floor parallel nods matched thighs to `0.00..-1.16°`.
  4. GUI lacked explicit `PAUSED_CALIB` / `UNAVAILABLE` states and needed `CHEST` / `LOWER_LEG` anchor polish.
  5. `-8.82 cm` floor-to-stand hip-lag rebound (`+26..+40%` rise speed) & missing post-PIP `headBone.updateWithConstraints(false)`.
- **Session 10 (`230708`, `1,099,623` frames, `113.75 min @ 161.1 Hz`, running `1c3af3311`):** Zero regressions (`0 / 1.10M` foot flips, `0` GRU drift, `919/919` seated `0.00°`, `0` strap slip), **but exposed 6 edge cases** fixed in **`0e3c3c688`** + **`53e2a46a8`** (`511/511` JUnit; compiled in `server\desktop\build\libs\slimevr.jar`, awaiting copy):
  1. `BUG-A1`: HMD-on-table collapsed `yStandM` (`2.167 -> 1.422 m`), waking `AutoHeading` (`+5.2° / -4.7°`) & inverting `uChHat.y` (`+17.83 -> -4.98 cm`).
  2. `BUG-A2`: Quiet-stand duck-foot `R_SHIN` oscillation (`0 -> +15 -> 0°`) when `TinyOri` ran unvetoed during stationary pauses.
  3. `BUG-A4`: `MAX_SAVED_RADIAL_M = 0.22 m` silently blocked `0.265 m` `CH->UA` strap persistence (`savedStrapOffsets: {}`).
  4. `PhysicsProportionsCalibrator`: global `meanP` pooling across room walks railed bones (`65-83 cm` residuals).
  5. `BUG-A3`: Kneeling (`4:10`) passed upright check `100%` (`3251/3250`) -> fixed with `max(rLshY, rRshY) >= 0.45`.
  6. `ContinuousMount`: passed `uNom` (`meanLegR = 0.8027 < 0.85`), missing `0/4` synthetic gentle-walk Mermaid legs -> fixed via learned `uHat` + `0.75` fallback (`4/4` `3.19°` MAE).
- **Phase 9 (`03:22 - 03:26`):** Live VR check on `1c3af3311` confirmed UI works reasonably, butt lift is solved, springiness is almost gone, and heading holds ~30 min pretty stable, while noting **one wrong-direction lock at `03:26`** awaiting `.slimebin` capture/diagnosis.

### 3.4 Complete Failure, Rejection & Bug Ledger (14 Empirical Lessons)

| # | Incident / Module | Observed Symptom | Verified Root Cause | Fix / Prevention Law |
|---|---|---|---|---|
| 1 | `round6/blind_joint` | `+23.6°` sham room bias (`14.33°` personal) | `profile.py` `wrist_y` hit `0.17 m` absorbing `yaw_rad = +26.2°` | Zero `yaw_rad`; enforce `0°` sham + harm gates |
| 2 | Phase 3 `PID 38260` | 204 GB Windows pagefile blowup | `load_5hz_view` repeatedly opened `.npz` inside 5.6k loop | Float32 streaming + `num_workers = 0` |
| 3 | Phase 3 `itermosaic_v3_ms25` | `0.27°` beat `physics_neural` (`0.72°`) | Read clean `stream["w_body"]` instead of corrupted `q_meas` | Audited `q_diff + 4.2 Hz LP` (`0.84°`); mark clean-w ceiling |
| 4 | `ClosedChain_v2_Y` (`929825eb7`) | **LIVE REJECT #1:** rubber-spine bounce (`±2.5 cm`) | `Bone.offsetWorldY()` stretched spine `82.4-98.9 mm` | **LAW: `0.000 mm` bone stretch EVER** (unit quats only) |
| 5 | `RigidAngleIK_v2` (`6f05aed4a`) | **LIVE REJECT #2:** grab/release pops on side-step | Reactive floor-contact `c_sup` toggled dynamically | Never gate spine posture on reactive floor-contact switches |
| 6 | `RigidPIP_v2` (`3aad0b67c`) | `-4.7..-5.2 cm` flat-bend & `-8 cm` cow over-push | Synthetic kyphosis prior fired blindly on chest pitch | Condition on 4 curved-beam scalars (`r=+0.9556`), `tot > 28°` |
| 7 | Stock `Prediction 10/20%` | `~5 cm` side-step overshoot (`034757`) | `-30..-36 ms` lag, `8.6 cm` peak, `+28 ms` `adj/raw` desync | Keep **`Filtering = OFF` (`none / 0%`)** (`0.00 ms` lag) |
| 8 | Win11 `15.6 ms` Timer | `VRServer` stuck at `70.6 Hz` (`timeBeginPeriod` failed) | Win11 `PROCESS_POWER_THROTTLING` (`0x4\|0x1`) on child `java.exe` | `SetProcessInformation` + `NtSetTimerResolution(0.5ms)` -> `161.6 Hz` |
| 9 | SlimeVR `getAcceleration()` | Naive `R_adj @ R_raw^T @ a` gave `r = -0.18` | Right-side `B_i` doesn't cancel; un-yawed raw world frame | `TrackerResetsHandler.getWorldHeadingFix().sandwich(a)` (`r=+0.93`) |
| 10 | `FusSafe v1` Sideways Look | Looking `±45/90/180°` pulled trackers `7.25-175.6°` | `R_hmd`-coupled `ori_room_zf` leaked on quiet/tiny `+0.35°` SVF4 | **`FusSafe v2`:** `\|ka\|>=3.2°`, isolate `ori_rel_zf` -> `0.00°` (8/8) |
| 11 | 3D Preview Boxes + GIF | Shins behind bone; walk GIF head-slam | `R_adj` vs `pcbLocalRot`; `0.61 cm/deg` shin tilt; `-min(foot_y)` | `pcbLocalRot` + outward `+Z` visual normal; constant `y_floor` |
| 12 | `TinyOri` Mermaid Blindness | `-4%` fix under real bow-legged mounting | `mountFix^-1 * rot * mountFix` conjugation invisible to `TinyOri` | `Fused_SVF4_WalkSwing` + `Continuous_TiltSVD` (`-92.5%` `bow_25°`) |
| 13 | Session 9 (`214714`) 5 Bugs | `+54.4°` feet; `+3.36 cm` hip; `-8.82 cm` rise lag | `setRotation` double-offset; unmounted `SelfID`; `+8.03°` leak; `2.5 s` fallback; missing post-PIP constraints/damper | Fixed in `1c3af3311` + `7761e7d52` (`0` foot flips in 2-hr Session 10) |
| 14 | Session 10 (`230708`) 6 Bugs | Table `yStand` drop; `R_SHIN +15°` loop; `{}` straps; `65-83 cm` AutoBone; `4:10` kneel; `0/4` gentle Mermaid | No off-head pause; quiet `else` leak; `0.22 m` radial cap; global `meanP`; missing shin-up gate; `uNom` `0.803 < 0.85` | Fixed in `0e3c3c688` (`511/511` JUnit; awaiting copy to `dist\slimevr.jar`) |

---

## 4. System Architecture & Exact Mathematical Specification

### 4.1 End-to-End Runtime Signal Flow & Compute Budget (`13a618d8b` / `0e3c3c688`)

```text
  9 Physical IMUs (~141-152 Hz live Wi-Fi) + Quest Pro HMD (SteamVR)
        |
        v  [WindowsHighResTimer (`1eb6241eb`): clear ProcessPowerThrottling (0x4|0x1)
        |   + NtSetTimerResolution(0.5ms) + timeBeginPeriod(1) -> 70.6 -> 161.6+ Hz]
        |  [WindowsThreadScheduler (`13a618d8b`): 9950X3D CCD1 0xFF000000 (CPUs 24..31)
        |   for background pool; soft SetThreadIdealProcessor(22) hint for VRServer]
        v
  VRServer Hot Loop (~161-200 Hz, Filtering = OFF, 0% GPU / 0 MB VRAM)
        |
        +--> [TrackerResetsHandler.getWorldHeadingFix()]
        |      a_world[i] = adjustToDrift(constraintFix * yawFix * mountRotFix.inv() * gyroFix)
        |                     .sandwich(tracker.getAcceleration())
        |
        +--> [OnlineStrapSelfID.kt]  (0.372 us/tick locked-GREEN; 0.022 us/tick OFF; <16 KB RAM, 0 GC)
        |      SVF4 (fc=3.0 Hz) -> a_f[9], K_f[9], ah_f -> 8-edge 6x6 Gram @ 1 Hz Cholesky
        |
        +--> [AutoHeadingRecovery.kt - FusSafe_Kotlin v2]  (Non-feedback raw pre-heading inputs)
        |      5 Hz ring (600 frames) + 25 Hz SVF4 ring (750 frames) -> AutoHeading-Worker
        |      (CCD1, Win32 THREAD_PRIORITY_IDLE -15, 3500 ms cadence, 8x15ms slices -> <0.08% CPU)
        |      AutoHeadingOriKotlinNet (658,759 f32, 2.64 MB) + SVF4 + v2 guards -> 0.5 deg/s MHE
        |      -> applyDownstreamToSkeleton() via bone.setRotationRaw() (after updateTransforms)
        |
        +--> [HumanSkeleton.updatePose() -> RigidPip9ImuV3.kt]  (0.000000 mm bone stretch)
        |      50 Hz 138-dim curved-beam step -> SwiGLU + 3x ResGRU (1,454,232 f32, 5.82 MB)
        |      0.2433 ms/step -> 12 bounded rotvecs [neck, upperChest, chest, waist] -> 1000 Hz SLERP
        |      -> headBone.updateWithConstraints(false) -> stock LegTweaks -> OpenVR -> VRChat
        |
        +--> [HighRateRecorder.kt]  (CCD1 IO thread, ~200 Hz zero-GC 512x776 B pool -> SLIMEHR1)
        +--> [IkSidebandServer.kt]  (127.0.0.1:21111 REST + 4 Hz cached SSE -> Electron GUI + 3D PCB)
```

- **Verified Resource Footprints (`phase4_wave3_perf_audit.md`):**
  - `slimevr.jar` (`PID 8304`): **`0% GPU / 0 MB VRAM`** (`nvidia-smi`), `225.54 MB` RSS; collapsed Electron GUI skips WebGL `render()` (`0%` GPU).
  - `50,000-tick` E2E soak (`IkHeadingManager + HumanSkeleton`): `76.15 us/tick`, JVM Heap `62.09 -> 62.09 MB` (`+0.00 MB`, zero leak).
  - Stock hot-loop fixes: eliminated `~15,000+` `Tracker[]/s` (`TrackerUtils`), `~1-3k` `IntArray/s` (`DesktopHIDManager`), and `4x` `currentTimeMillis/tick` (`Tracker`).

### 4.2 Exact Specifications of the 6 Working Pillars + Sideband/GUI

#### 4.2.1 `WindowsHighResTimer` & `WindowsThreadScheduler`
- **Timer Unlock:** Opts child `java.exe` out of Windows 11 `PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION (0x4)` and `EXECUTION_SPEED (0x1)` via `kernel32.SetProcessInformation`, then requests `ntdll.NtSetTimerResolution(5000, true)` (`0.5 ms`) + `winmm.timeBeginPeriod(1)`.
- **Topology-Aware Core Placement:** `computePlacementPlan()` inspects `GetLogicalProcessorInformationEx` (`RelationProcessorCore`, L3 `RelationCache`, `EfficiencyClass`) intersected with `GetProcessAffinityMask`, supporting 1C, 4C/8T, 8C/16T, 16C/32T X3D (`0xFF000000` CPUs `24..31` on `9950X3D` CCD1 + soft `SetThreadIdealProcessor(22)` hint for `VRServer`), and Intel hybrid E-cores. Live toggleable via `lowImpactScheduling: true`.

#### 4.2.2 `ProportionsDetector` & `PhysicsProportionsCalibrator`
- **`ProportionsDetector`:** Zero-alloc inspection of 7 core height bones (`defaultHeight = 1.58 m`) + `HIPS_WIDTH`: `RAW_DEFAULT` (`<= 1 mm`), `HEIGHT_SCALED_ONLY` (`<= 3 mm` uniform scale & `HIPS_WIDTH <= 5 mm`), else `CALIBRATED`.
- **Calibrated `vrconfig.yml` Delta (`024803` -> active `vrconfig.yml`, cm):**
  - `headShift`: `10.00 -> 14.27`
  - `neckLength`: `10.28 -> 7.95`
  - `shouldersDistance`: `8.00 -> 10.41` (`shouldersWidth = 35.0` kept)
  - `upperArmLength` / `lowerArmLength`: `26.73 -> 31.70` / `26.73 -> 29.42`
  - `upperChestLength` & `chestLength`: `16.45 -> 19.99` each
  - `waistLength`: `20.56 -> 18.46`
  - `upperLegLength` / `lowerLegLength`: `43.18 -> 41.78` / `51.40 -> 50.83`
  - `hmdHeight`: `162.44 -> 163.12`
- **Bout-Segmented Solver (`0e3c3c688`):** Segments captures into contiguous stationary-chest head-turn bouts (`>= 20` frames) and contiguous planted-foot stances (`v_foot < 0.25 m/s && y_foot - y_floor < 0.12 m`, `>= 0.8 s`), demeaning `p` and `J` per bout independently inside Gauss-Newton / IRLS.

#### 4.2.3 `OnlineStrapSelfID` (`fc = 3.0 Hz` 4-Pole Causal SVF4 & 8-Edge Cholesky)
- **8-Edge Kinematic Tree:** `(0) HIP->WAIST`, `(1) WAIST->CHEST`, `(2) HIP->L_TH`, `(3) HIP->R_TH`, `(4) L_TH->L_SH`, `(5) R_TH->R_SH`, `(6) CH->L_UA`, `(7) CH->R_UA` (+ 3x3 `CHEST->HEAD`).
- **Exact Kinematic Identity:** `H[a_c - a_p] = (s^2 H)[R_p] u_p - (s^2 H)[R_c] u_c` (48 floats across 8 edges).
- **Discrete Variable-`dt` SVF4 (`wc = 2*pi*3.0 = 18.849556 rad/s`, `a = wc*dt`, `e = exp(-a)`, `a2 = 0.5*a^2`, `a3 = a2*a/3`):**
  ```text
  u  = 0.5 * (x_prev + x_now)
  y1 = u + e * (y1 - u)
  y2 = u + e * ((y2 - u) + a * (y1_old - u))
  y3 = u + e * ((y3 - u) + a * (y2_old - u) + a2 * (y1_old - u))
  y4 = u + e * ((y4 - u) + a * (y3_old - u) + a2 * (y2_old - u) + a3 * (y1_old - u))
  a_f = y4[0..2];  K_f = wc^2 * (y2[3..11] - 2*y3[3..11] + y4[3..11])
  ```
- **Outlier & HMD-Live Upright Guards (`0e3c3c688`):** Skip `1.5 s` post-reset (`waitingForReset` until mount/full reset), `|a| > 35.0 m/s^2`, `||K_f||_F > 250.0 rad/s^2`, `age_ms > 50 ms`, and pause Gram updates unless `hmdLive && pHmd.y >= 0.84*yStandRef && minUpperUp >= 0.65 && maxShinUp >= 0.45`.
- **Rate-Invariant Gram & Lock:** `G[e] += dt * (A^T A)`, `b[e] += dt * (A^T y)`; 1 Hz Cholesky `(G[e] + lambda * I_6) u[e] = b[e] + lambda * u_prior[e]` (`cold lambda=20`, `warm lambda=150`, `||u|| <= 0.45 m`). Marks GREEN when `min_eig(G[e]) >= 40.0 s^-3 && max_10s_drift < 0.008 m`. Once persisted (`MAX_SAVED_RADIAL_M = 0.30 m`) and 8/8 GREEN, `isLockedGreen()` skips Gram/Cholesky (`0.372 us/tick`).

#### 4.2.4 `AutoHeadingRecovery` + `AutoHeadingOriKotlinNet` (`FusSafe_Kotlin v2`)
- **World Accel Coordinate Fix:** `aWorld = tracker.resetsHandler.getWorldHeadingFix().sandwich(tracker.getAcceleration())`, where `getWorldHeadingFix() = adjustToDrift(constraintFix * yawFix * mountRotFix.inv() * gyroFix)`.
- **Orientation Network (`658,759` f32, `2.64 MB`):** `5 Hz` rolling buffer (`100-600` frames = `20-120 s`), 12 nodes x 24 features, `d_model = 96`, 4 attention heads, `n_iters = 2`, `SiLU`, emitting `oriObsDeg`, `oriZfirmDeg`, `maskZfirm`, `roomSigDeg`, `relSigDeg[8]`. Runs every `3500 ms` on CCD1 at Win32 `IDLE (-15)` across `8x15 ms` `LockSupport.parkNanos` slices (`45.2 ms` raw / `223 ms` spread; `0.03-0.31 ms` skip when stationary/non-upright).
- **Upright, Kneeling & HMD-Off-Head Gates (`0e3c3c688`):**
  - Per frame: `yh >= 0.78*yStandM && rChY >= 0.78 && rHipY >= 0.78 && min(rLthY, rRthY) >= 0.65 && max(rLshY, rRshY) >= 0.45 && |a_ch| <= 3.2 && |a_ch_y| <= 2.8`; window requires `upFrac >= 0.45`.
  - `isHmdOffHead()` returns `PAUSED_POSTURE` (`0.00°`, `0.0 ms`) if over recent 15 s `(hmdDisp < 0.03 m && hmdRot < 2.0° && (chestAcRms >= 0.18 || bodyRot > 12°))` OR `(chestAcRms >= 0.25 && ahRms < 0.04)`. Standing `yStandM` EMA requires `hmdMovedRecently`, `max(rLshY, rRshY) > 0.85`, and `ph.y >= 0.88 * yStandM`.
- **`FusSafe_Kotlin v2` Fusion (`fuseSvf4AndTinyOri`):**
  - `svfBandOk = (calAcRms in 0.20..1.25) && (tstAcRms in 0.20..1.25) && (meanEdgeR >= 0.85)` (with conditional `ac_1s > 1.35` spike trim if raw RMS `> 0.95`).
  - *Active SVF4 branch* (`infK >= 180` and `wAcc >= 0.18`): if `agree <= 8°` or (`sameSign && min(|ka|, |oriObs|) >= 4°`), soft shrinkage above `3.2°`; else if `|ka| >= 18 && (oriSig > 12 || |oriObs| > 12)`, trust `ka`; else if `oriMzf && ka*oriZf > 0 && |ka| >= 3.2°`, trust `oriZf`.
  - *Fallback `else` branch* (weak/quiet SVF4): if `!svfBandOk || !hasSvfRoom || |oriRoomZf - svfRoomMed| > 8°`, output `0` whenever `(quietStanding && calLocked) || (!svfBandOk && vetoedK)` (`90 s` SVF4 veto memory); else emit centered `relOnly = wrapDeg(oriZf[k] - oriMedZf)` plus `baseRoom = svfRoomMed` ONLY when `svfStrongCorroborated` (`activeCount >= 2 && |svfRoomMed| >= 12° && svfRoomMed * oriRoomZf > 0`).
- **Downstream MHE:** `state = wrapDeg(state + clamp(0.12 * wrapDeg(target - state), -0.5*dt, +0.5*dt))`, `< 0.05°` snap-to-zero, applied via **`bone.setRotationRaw((qYaw * bone.getLocalRotation()).unit())`**. *(Note: `enabled` defaults to `true` -> `isApplyingLive()` applies directly without a shadow flag.)*

#### 4.2.5 `RigidPip9ImuV3` (`50 Hz` + `1000 Hz` SLERP)
- **138-Dim Yaw-Canonicalized Input (`fs = 50 Hz`, `dt = 0.02 s`, `acc_ema_tau = 0.067 s`):**
  - `[0..12)`: HMD `rot6d` + vel (`clamp5*0.5`) + body `omega` (`clamp15*0.2`).
  - `[12..96)`: 7 IMUs (`HIP, WAIST, CHEST, L/R_THIGH, L/R_SHIN`) `rot6d` + body `omega` + EMA `linacc` (`clamp20*0.1`).
  - `[96..125)`: Relative `rot6d` (`CH->HMD`, `WA->CH`, `HP->WA`), `cos_knee_LR`, chest/waist fwd & chest/waist/hip/thigh/shin up `R[1,1]`.
  - **`[125..129)` Curved-Beam Spine Scalars (`r = +0.9556` across 44 real bends):**
    `flex_thor = atan2(-R_wa_ch[2,1], R_wa_ch[1,1])`, `flex_lumb = atan2(-R_hp_wa[2,1], R_hp_wa[1,1])`, `ext_cerv = atan2(R_ch_hmd[2,1], R_ch_hmd[1,1])`, `tot_spine = flex_thor + flex_lumb`.
  - `[129..138)`: 8 bone lengths + `c7_neck_lock`.
- **Network & Output Clamps:** `Linear(138->256)->LN->SiLU -> ResSwiGLU(256) -> 3x[GRU(256)+Res+LN] -> 128 -> 12` (`1,454,232` f32, `0.2433 ms/step`). Bounded outputs (`neck (40,18,18)`, `upperChest (18,4,6)`, `chest (20,4,6)`, `waist (11,4,5)` deg) -> 1000 Hz SLERP (`tau = 0.020 s`) -> `headBone.updateWithConstraints(false)` + deep-floor stand damper (`targetGain = 0.25` when `refStandY - ph.y > 0.55 && meanCosKnee < 0.72`, `standingHmdY` EMA protected by `hmdMoving && meanCosKnee > 0.85 && ph.y >= 0.88 * standingHmdY`).

#### 4.2.6 `ContinuousMountingCalibrator`, `HighRateRecorder` & `IkSidebandServer`
- **`ContinuousMountingCalibrator` (`Continuous_TiltSVD` + `Fused_SVF4_WalkSwing`):** `SETTLING (1.0 s) -> STANDING` (`< 5 deg/s` + HMD `< 10 deg/s` for `1.0 s`, or `6.0 s` soft-fallback `< 12 deg/s`) `-> CAPTURING` (50 Hz up to `90 s`). Huber-IRLS axis SVD with peak-squat sign disambiguation, gated per tracker (`peakTilt >= 15° && planarity >= 3.0`), `resetFull` on unreset skipped trackers. When `walkFwdSamples >= 150`, optional Mermaid polish fuses `0.55*SVF4 + 0.45*WalkVelSwingSVD` (`5.5°` thigh / `12.0°` shin deadbands; uses learned `uHat` or `0.75` gentle-walk fallback in `0e3c3c688`). Applies via I-pose `applyContinuousMountingFromStand()` + `resetFloorLevel()`.
- **`HighRateRecorder` (`SLIMEHR1` v1):** `32 B` header + `776 B` frames (`nanoTime, wallMs, flags, resetCounter, 3x native, 9x IMU raw/adj/lin_acc/age, 7x pre_pos, 7x post_pos, 12x pip_deltas, seqNum, droppedFrames`), 512-slot zero-GC pool.
- **`IkSidebandServer` (`127.0.0.1:21111`):** JDK `HttpServer` serving `GET /`, `/api/ik/status`, `/api/ik/events` (4 Hz shared cached SSE), `POST /api/ik/{config,strap/reset,proportions/calibrate,recorder,mounting}`. `SkeletonVisualizerWidget.tsx` renders 9 learned boxes using `pcbWorldRot = (getWorldHeadingFix() * getRawRotation()).unit()` and visual-only outward `+Z` horizontal projection (raw `u_hat` untouched).

---

## 5. Verified Metrics & Zero-Leakage Evidence Ledger

### 5.1 Zero-Leakage Training & Evaluation Splits
- **Training Splits:** Disjoint BVHs (`40.1 min`) + closed session `2026-11-22_063534_normal_play` + LAFAN1 subjects 1-4 (`49` train / `15` val clips) + Bandai Namco & CMU MoCap (`5,007` train / `607` val clips) = `15.52 hr` train, `2.52 hr` val.
- **Strictly Held-Out Evaluation Splits:** LAFAN1 Subject 5 (`13` clips, `0.99 hr`), `2026-11-22-reset-walk.bvh`, `2026-11-22_064316_readonly_play` (`Phys6` 6x2-min windows, `Real21` resets, `Real9` 9-15 min segments), and 2026-11-23/24 live hardware captures (`012120`, `022029`, `024803`, `032025`, `034757`, `095834`, `102938`, `105837`, `214714`, `230708`).

### 5.2 Heading Drift Benchmarks (`phase3_master_comparison.json`, `phase4_t2b`, `phase4_blindspot_audit.md`)

**Orientation-Only & Phase 3 25 Hz Linear-Accel Benchmarks:**

| Regime / Method | `Phys6 ±180°` (R / H) | `Phys6 c90` | `Phys6 Sham` | `Real21` (R / H) | `Real9` MHE (H / O / MaxJ) |
|---|---:|---:|---:|---:|---:|
| `ZERO` | `94.42° / 91.70°` | `90.00°` | `0.00°` | `4.64° / 4.99°` | `6.18° / 4.69° / 0.00°` |
| `round6_personal` | `14.36° / 7.63°` | `14.33°` | `14.33°` | `14.66° / 8.16°` | `-` |
| `p2_hybrid_agree18_firm_medg` | `5.14° / 4.55°` | `5.13°` | `0.64°` | `4.42° / 4.77°` | `4.47° / 3.50° / 0.89°` |
| `flow_motion_prior_v2` (9.8M DiT) | `8.23° / 4.95°` | `8.27°` | `8.31°` | `8.74° / 4.71°` | `7.03° / 4.94° / 0.60°` |
| `p3_hybrid_agree18_mos_obs` | **`3.81° / 4.22°`** | `4.83°` | `3.67°` | `4.72° / 3.69°` | `5.70° / 4.42° / 0.45°` |
| `p3_hybrid_agree18_mos_firm` | `4.56° / 4.30°` | **`2.97°`** | **`0.10°`** | `4.90° / 4.32°` | `5.70° / 4.42° / 0.45°` |

| 25 Hz Accel Method (`tight_2deg` / `harsh_2deg`) | `Nikki ±180°` | `LAFAN-Up` | Cont. `u` Child-8 | Cont. Nonlin Drift | `Nikki Sham` |
|---|---:|---:|---:|---:|---:|
| `ZERO (Naive r_nom)` | `88.84° / 88.84°` | `94.26° / 94.26°` | `11.89 / 11.89 cm` | `8.82° / 8.82°` | `0.00° / 0.00°` |
| `p2_raw_25hz_phys` | `2.72° / 2.58°` | `2.74° / 2.87°` | `8.08 / 9.52 cm` | `3.71° / 4.34°` | `2.69° / 2.81°` |
| `p3_lp_antiwobble_25hz` | `0.90° / 1.27°` | `1.54° / 1.52°` | `2.58 / 3.99 cm` | `1.90° / 2.66°` | `0.75° / 1.37°` |
| `physics_neural_25hz` (uses `cal`) | **`0.72°`** / `1.01°` | `1.88° / 1.97°` | **`1.62 / 2.12 cm`** | `1.87° / 2.50°` | `0.67° / 1.16°` |
| `itermosaic_v3_ms25_audited_obs` (blind) | `0.84°` / **`0.86°`** | **`1.19° / 1.30°`** | `2.84 / 3.39 cm` | **`1.86° / 2.23°`** | `0.74° / 0.87°` |
| `itermosaic_v3_ms25_clean_w` *(HW-gyro ceiling)* | *`0.27° / 0.34°`* | *`1.18° / 1.25°`* | *`0.87 / 0.87 cm`* | *`1.57° / 1.77°`* | *`0.30° / 0.40°`* |

**Phase 4 `FusSafe_Kotlin v1 vs v2` & Cross-Hardware Stress Test (`phase4_t2b`, `phase4_blindspot_audit.md`):**

| Benchmark Suite | `ZERO` | `FusSafe_Kotlin v1` | `FusSafe_Kotlin v2` |
|---|---:|---:|---:|
| **All-12 Live Resets (Room / Hip / Harm%)** | `3.12° / 3.10° / 0.0%` | `2.96° / 2.77° / 2.8%` | **`2.89° / 2.78° / 0.9%`** (`-68%` harm) |
| **`Real21` (20 non-jmp R / 21 HipR)** | `4.64° / 4.99°` | `4.60° / 4.96°` | **`4.60° / 4.97°`** |
| **`105837` Scramble (`sham / ind10 / ind30 / ind180 / c90`)** | `0 / 4.09 / 14.84 / 90.03 / 90.00` | `0 / 2.78 / 4.93 / 4.72 / 1.53` | **`0 / 2.78 / 4.59 / 4.72 / 1.53`** |
| **7/7 Non-Upright/Sham Safety Windows** | `0.000° / 0.000° max` | `0.000° / 0.000° max` | **`0.000° / 0.000° max`** |
| **8/8 Sideways-Look (`±45/90/180°` on `095834` & `105837`)** | `0.00°` | `7.25°-174.33°` (`175.61°` max) | **`0.00° / 0.00° max` (8/8 eliminated)** |
| **Mixed `waist20_rth16_look45`** | `4.00° / 4.44°` | `9.25° / 8.42°` | **`3.84° / 4.32°`** |
| **Simultaneous `common90 + look45` (open edge case)** | `90.00° / 0.00°` | `22.56° / 2.88°` | `22.56° / 2.88°` *(same-sign blend)* |

| `105837 @ 50 Hz` Cross-HW Stress | `SelfID` Closure (`n_green`, `u_diff`) | `FusSafe` Scramble (`sham / ind10 / ind30 / ind180 / c90`) | Realized True Yaw (`sham / c90`) | `RigidPIP_v3` `bend_mae` |
|---|---|---|---|---|
| **`clean_50hz`** | `70.21%` (`8/8`, `0.00 cm`) | `0.00 / 3.25 / 3.75 / 4.42 / 1.54` | `0.00 / 1.54` (`0.00` drift) | `0.85 cm` |
| **`acc_only ±5%` scale** | `69.06%` (`8/8`, `0.95 cm`) | **`0.00 / 3.26 / 3.75 / 4.43 / 1.53`** | `0.00 / 1.53` (`0.00` drift) | `-` |
| **`acc + gyr ±3%` scale** | `68.77%` (`8/8`, `1.53 cm`) | `7.81 / 6.16 / 8.51 / 8.82 / 6.37` | **`7.89 / 5.24`** (`11.53` real drift) | `0.88 cm` |
| **`acc + gyr ±5%` scale** | `66.76%` (`8/8`, `2.52 cm`) | `15.64 / 9.90 / 12.47 / 12.80 / 11.07` | **`11.26 / 8.11`** (`19.18` real drift) | `0.91 cm` |
| **`noise3x` / `jit15` (`+15 ms` avg)** | `69.00%` / `70.17%` (`8/8`) | `0.00 / 3.16-3.19 / 3.79-3.81 / 4.55-5.17 / 1.59-1.65` | `0.00 / 1.59-1.65` | `0.82 / 0.80 cm` |
| **`tilt3` (`±3°` static mount tilt)** | `47.29%` noisy | `0.45 / 3.88 / 5.40 / 8.84 / 4.42` | `0.45 / 4.42` | **`1.34 cm`** |

- **Zero-Shot Live Linear-Accel Validation (Session 1 `012120` @ 25 Hz):** `Seg C` blind scramble (`ZERO = 82.92°`) -> `physics_neural_25hz_deb (+18 ms)` **`3.70° R / 4.35° H / 3.66° O`**; Real Reset #1 (`ZERO = 7.49° R / 6.79° H`) -> `p3_hybrid_ori_obs` **`2.12° R / 1.83° H`** (`r = +0.96`); Real Reset #2 (`ZERO = 3.98° R / 3.87° H`) -> 100% causal `physics_neural_25hz_causal_deb18` **`3.09° R / 2.98° H / 1.91° O`** (#1 overall).
- **HMD Latency & Rejected Cues (`phase4_blindspot_audit.md`):** On `105837`, `R_adj` vs `R_raw` = `0.00 ms`, `CHEST->HMD` = `+8.63 ms` (`1.9 ms` age + `6.7 ms` offset). Delaying HMD `+8 ms` shifted heading `<= 0.04°` and degraded `RigidPIP_v3` bend MAE (`0.858 -> 0.946 cm`). Seel knee-hinge `omega` degraded 24 live knees (`6.24-27.91°` vs `3.13° SVF4`), and HMD velocity failed on VR back/sidesteps (`33.4-72.2°` mean error, `142°` spikes).

### 5.3 Rigid-Bone IK Progression, `OnlineStrapSelfID`, Proportions & Auto Mount

| Solver | Max Stretch (`mm`) | `LAFAN5` 3D Hip / Bounce | `032025` `Ft90 / Ft113 / Kn113` | `HR3` Straight-Bend `mean` (`095834/102938/105837`) | Status |
|---|---:|---|---|---:|---|
| `Stock_SlimeVR_RawFK` | `0.000` | `3.79 / 1.22 cm` | `+8.41 / +12.60 cm / 21.6°` | `+1.12 / +3.67 / +2.88 cm` | Baseline (severe bend lift) |
| `ClosedChain_v2_Y_REF` | **`98.862`** | `6.29 / 2.15 cm` | `+0.57 / +0.92 cm / 4.9°` | `-` | **REJECTED live** (rubber spring) |
| `RigidAngleIK_v2` | `0.000` | `3.70 / 1.24 cm` | `+1.19 / +1.43 cm / 4.6°` | `-` | **REJECTED live** (`c_sup` grab) |
| `RigidPIP_9IMU_v2_C7` | `0.000` | `4.09 / 1.21 cm` | `-0.34 / +1.45 cm / 6.9°` | **`-3.98 / -2.88 / -2.60 cm`** | Superseded (over-pushed flat bends) |
| **`RigidPIP_9IMU_v3_50Hz`** | **`0.00003`** | `4.23 / 1.30 cm` | `+1.30 / +3.07 cm / 16.1°` | **`-0.75 / +0.16 / +0.51 cm`** *(all bends `-0.14 / +0.02 / +0.49`)* | **SHIPPED (`0.2433 ms/step`, `0.00060 mm` parity)** |

- **Cadence & Kneeling Cow (`phase4_t3_rigid_pip_v3_summary.json`):** `50 Hz` native cuts `105837` bend foot MAE `1.27 -> 0.84 cm` (`0.81 cm` @ `100 Hz`), and cuts kneeling cow over-push `-7.49..-7.97 -> -0.93..-1.71 cm`.
- **`OnlineStrapSelfID` (`phase4_t1_props_strap_summary.json`):** Half-split closure drop `71.62% / 71.89% / 71.05%` (`095834/102938/105837`, vs `31.0-33.6%` nominal), blind cross-session `72.61-73.85%`, `1.12-1.17 cm` median repeatability, `10 s` warm-start `72.7-72.8%`, **`0/8` false-green** across 120 s standing still (`minEig` `6.7-10.2` vs `40.0`), `0.372 us/tick` locked-GREEN.
- **`ContinuousMountingCalibrator` & `PhysicsProportionsCalibrator` (`0e3c3c688`):** Blind Ski `0.48°` (`105837`) / `0.92°` (`095834`), `1.44°` MAE vs live `22:58:40` `R_mount` on Session 10 (`R_UA +0.72°`), bow-legged `±25°` **`-92.5%`** thigh error (`4/4` legs `3.19°` MAE on `±25°` gentle walk), `0.00°` clean/sideways harm. Bout-segmented `AutoBone` on `230708` `595-740 s` solved `164.35 cm` HMD, `42.04 cm` `upperLeg`, cutting foot slide `2.12 -> 1.98 cm`.

### 5.4 Session 10 2-Hour Real-Hardware Audit (`rec_2026-11-23_230708.slimebin`, `1,099,623` Frames @ `161.115 Hz`)

| Reset (`230708`) | `t_s` (`Dur`) | Posture (`Up / Sit / Kneel`) | Room MAE | Hip MAE | Max Tracker (`deg`) | Notes |
|---|---|---|---|---|---|---|
| `rc=1` | `483.3` (`18.6 m`) | `73.1% / 9.3% / 15.9%` | `4.82°` | `5.22°` | `15.32°` (`L_UA`) | Normal play + kneel + bends |
| `rc=2` | `491.1` (`7.8 s`) | `100% / 0% / 0%` | `2.15°` | `1.01°` | `3.36°` (`R_SHIN`) | Immediate re-tap (`0.62°` Oracle-Rel) |
| `rc=3` | `1421.8` (`15.5 m`) | `41.0% / 57.3% / 0%` | `5.57°` | `6.46°` | `13.84°` (`L_UA`) | Mixed walk/sit (`BUG-A6` `+13.2°` spine break noted) |
| `rc=4` | `2169.4` (`12.5 m`) | `84.5% / 15.1% / 0%` | `5.52°` | `6.32°` | `15.79°` (`L_TH`) | Replay `L_SH` `+11.5°` vs `+14.3°` true |
| `rc=5` | `3889.3` (`28.7 m`) | `30.5% / 69.1% / 0%` | **`14.47°`** | `14.32°` | **`32.86°`** (`L_TH`) | Long seated stretch (paused by design) |
| `rc=6..8` | `4875..5609` | `0-1.6% Up / 98.4-100% Sit` | `4.12-10.34°` | `4.65-8.67°` | `10.77-27.98°` | 100% sitting -> `0.00°` false pulls across `919` cycles |
| `rc=9` | `6170.5` (`9.4 m`) | `15.7% / 83.1% / 0%` | `3.42°` | `3.81°` | `13.49°` (`L_TH`) | Post-sit walk (`app[L_TH]=+8.1°` cut `L_KNEE` `7.10->1.77 mm`) |

**Matched-Posture GRU Drift Verification (`session10_2hr_kinematics_audit.md`):**

| Posture Cohort | Window | Samples | `uChest p50/p95` | `chest p50/p95` | `waist p50/p95` | `pip_waist p50/p95` (`cm`) |
|---|---|---:|---:|---:|---:|---:|
| Upright Quiet | `0-15 min` | `13,652` | `0.56° / 1.37°` | `0.55° / 1.36°` | `0.71° / 1.55°` | `0.52 / 1.01` |
| Upright Quiet | `25-50 min` | `7,041` | `1.64° / 2.02°` | `1.62° / 2.00°` | `0.76° / 1.29°` | `1.10 / 1.37` |
| Upright Quiet | `100-111 min` | `1,195` | `1.28° / 1.84°` | `1.27° / 1.81°` | `0.73° / 1.24°` | `0.82 / 1.16` |
| Seated | `15-25 min` | `18,236` | `1.32° / 1.95°` | `1.31° / 1.92°` | `1.09° / 1.82°` | `1.18 / 1.59` |
| Seated | `50-62 min` | `9,176` | `2.39° / 2.92°` | `2.36° / 2.89°` | `0.60° / 2.03°` | `1.76 / 2.16` |
| Seated | `88-100 min` | `33,167` | `1.53° / 3.22°` | `1.54° / 3.25°` | `2.13° / 3.23°` | `1.11 / 1.81` |

- **Summary Invariants:** `0` dropped frames, `0` NaNs, **`0 / 1,099,623` foot flips** (`L/R_SHIN >= 0.49917 m` vs Session 9 `0.4657 m`), max hip socket `|dy| = 1.43 cm` (`0` frames `> 1.5 cm`), `0.0001-0.0099 mm` spine stretch, `0` GRU windup, all 7 floor-to-stand rises within `-3.0..+2.1 cm/s` (`pip_hip_y -1.53..+0.08 cm`), `0` strap slip (`<= 0.006° R_mount`, `0.81 cm` median `u_c`), and post-1hr-sit synthetic recovery `-73%` (`14.49° -> 3.91°`) once upright walking resumed.
- **JUnit Parity & Soak (`511 / 511` PASS):** `RigidPip9ImuV3` `0.00060 mm` 3D FK parity (`0.2433 ms/step`), `AutoHeadingOriKotlinNet` `0.000010°` parity (`45.18 ms` raw / `223.1 ms` paced), `50,000-tick` soak `+0.00 MB` heap (`62.09 -> 62.09 MB`).

---

## 6. Brutally Honest Self-Critique - "Where to Attack This Work"

### 6.1 Code Footprint & Engineering Duplication (`10,225` New Server LOC)
- Banning native ONNX/BLAS DLLs preserved a `0% GPU` pure-JVM JAR, **at the cost of ~10.2k lines of hand-rolled Kotlin** (manual neural-net kernels, Win32 JNA bindings, an HTTP/SSE server, a `.slimebin` recorder, and duplicated quaternion/3x3/SVF4/Huber-2D/SVD routines across `OnlineStrapSelfID`, `AutoHeadingRecovery`, `ContinuousMountingCalibrator`, and `PhysicsProportionsCalibrator`).
- *Critique Target:* Was avoiding ONNX Runtime JNI worth 2,180 lines of hand-coded ML inference, and should `HighRateRecorder` / duplicated math primitives be stripped or refactored into shared `IkMath` + `Svf4Filter` modules?

### 6.2 Training Data Licensing (Blocks Public / Upstream Distribution)
- Both bundled weight binaries (`auto_heading_ori_weights.bin` + `rigid_pip_9imu_v3_50hz_weights.bin`, `8.45 MB`) were trained on **Ubisoft LAFAN1 (`CC BY-NC-ND 4.0`)** and **Bandai Namco (`CC BY-NC 4.0`)** alongside CMU MoCap. Upstream `SlimeVR-Server` is **MIT / Apache-2.0**.
- **Consequence:** **These trained weights CANNOT be redistributed commercially or upstreamed into SlimeVR.** Public release requires retraining solely on permissive MoCap (e.g., CMU-only) or replacing the neural components with pure-math physics models.

### 6.3 Documentation Contradiction, Heading Ceiling & the Open `03:26` Lock
- **Doc-vs-Code Contradiction (Shadow Mode Never Existed!):** Wave 1/2 docs (`README.md`, `HANDOFF_20261123.md`, `ARCHITECTURE_AND_HISTORY.md`) claimed `AutoHeading` defaulted to **Shadow Mode (`autoHeadingLiveApply = false`)**, whereas `IkHeadingConfig.autoHeadingEnabled` defaults to **`true`** and `AutoHeadingRecovery.isApplyingLive()` applies directly without any shadow flag. That mismatch amplified Session 9's live failure.
- **Heading Floor & Open `BUG-A6` / `common90+look45` Defects:**
  - Real heading hits a `~1-2°` noise floor and intentionally pauses while sitting (`PAUSED_POSTURE`, `59.5%` of Session 10), so `28-33°` seated drift waits until standing/walking resumes.
  - **`BUG-A6` remains unfixed in `0e3c3c688`:** at `AutoHeadingRecovery.kt#L1254`, `roomShift = dChNet - relRad[2]` assumes `HIP->WAIST->CHEST` edges are intact; when `WAIST->CHEST` fails `MIN_EDGE_INFO` (`157.8 < 180`), `dNet[1]` zeroes while `roomShift` propagates across the broken edge (`+13.2°` false shift on `seg rc=3`), and post-1hr-sit `L_THIGH` (`+21.2°` SVF4) is suppressed for ~30 s while `TinyOri` still reads `+1.8°`.
  - Simultaneous `common90 + look45` hits `22.56°` Room residual because `TinyOri`'s `-65°` pull shares sign with `SVF4`'s `-90°`, entering the `same_sign` blend.
- **Unverified `03:26 +0100` Live Wrong-Direction Lock on `1c3af3311`:**
  - Nikki observed one wrong-direction lock live on `dist\slimevr.jar` (`1c3af3311`), which lacks `0e3c3c688`'s fixes for `BUG-A1` (table `yStandM` drop), `BUG-A2` (duck-foot `R_SHIN` pull), and `BUG-A3` (kneeling). **Because no `.slimebin` or log exists for `03:26`**, we **cannot claim** whether `03:26` came from `BUG-A1/A2/A3` (already fixed in `0e3c3c688`), from unfixed `BUG-A6` / `common90+look45`, or from `ContinuousMount` stand-lock head-vs-chest yaw (`P2`).

### 6.4 Single-User / Single-Hardware Bias & Unproven Community Generalization
- Trained on synthetic 5/25 Hz MoCap and validated live on **one user (`1.76 m`) with 9x `ICM-45686`** (rest-bias & gyro-scale calibrated, firmware `0xA2A32BD5`).
- Our own cross-hardware stress test proved uncalibrated **`±3-5%` gyro scale (`11.5-19.2°` turn drift)** and **`±3°` static mount tilt (`common90: 1.54 -> 4.42°`, `RigidPIP_v3` `0.85 -> 1.34 cm`)** degrade performance, while **5/6/7-tracker SlimeVR setups** (missing upper arms, chest, or waist) are completely untested.

### 6.5 Remaining Kinematic, Dead-Code & Downstream Gaps
- **`RigidPIP_v3` Limits:** `113°` extreme rounded bends retain `+3.07 cm` foot lift (`16.1°` simulated Lock-Head knee bend) and still ingest raw tracker `a_world` rather than `r_i`-cleaned joint-center acceleration.
- **`OnlineStrapSelfID` Dead `FORGET_TAU_S`:** Once `ik_heading_config.yml` persistence succeeds (now enabled by `0.30 m` radial cap in `0e3c3c688`), `isLockedGreen()` returns early at `OnlineStrapSelfID.kt#L744`, turning `FORGET_TAU_S = 600 s` into dead code and freezing strap offsets permanently until manual `↺ Re-learn`.
- **Untouched Stock `LegTweaks` Artifacts:** Session 10 measured **`25` seated single-frame foot unlock snaps up to `7.34 cm`** (`LegTweaks.isStanding()` `~0.99 m` stayed `true` at seated `hip_y ~ 1.08 m`, engaging `skatingCorrection` for `83.12%` of chair-sitting frames) and `+62.6 cm` foot / `+12.2 cm` hip `floorClip` distortion when HMD rested on a table.
- **External VRChat IK 2.0 Knee Bend:** VRChat's closed-source 2-bone leg IK still forces `~36-63°` knee bend on long-legged avatars unless the avatar itself is resized via Unity NDMF (`kittynXR/imscaler`, `MA Scale Adjuster`).

### 6.6 Explicit 6-Point Rubric for the Independent Reviewer AI
Score (`1-10`) and critique ruthlessly on each axis:
1. **Engineering & Scientific Process Discipline:** Did we respond rigorously to live VR rejections (`ClosedChain_v2_Y`, `RigidAngleIK_v2`, Session 9, Session 10), or did we rush ports / leave doc-code mismatches?
2. **Experimental Validity & Zero-Leakage Rigor:** Are our splits genuinely leak-free, or are subtle tuning-on-test leaks hiding in constants like `3.2°`, `0.95 m/s^2`, `4.2 Hz`, or `180.0` info?
3. **Mathematical & Physical Soundness:** Audit `SVF4` (`wc^2*(y2 - 2*y3 + y4)`), `getWorldHeadingFix()`, `Continuous_TiltSVD`, `Fused_SVF4_WalkSwing`, `FusSafe v2`, and curved-beam scalars for singularity, conjugation, or observability bugs.
4. **Code Cleanliness, Bloat & Safety:** Attack the `10,225` LOC footprint, duplicated math helpers, dead `FORGET_TAU_S`, missing shadow-mode toggle, and locking (`ringLock`, `@Volatile`).
5. **Missed Simpler Alternatives:** Could a pure-physics SVF4 + gyro-bias Kalman / factor-graph solver + tiny analytical curved-beam spine formula match live stability at ~10% of the LOC and zero NC-ND weight licensing taint?
6. **Go/No-Go & Highest-ROI Next Steps:** What exact 3-5 deletions, fixes, or verification captures should happen before relying on this daily or ever sharing any subset publicly?

---

## 7. 60-Second Fast Verification Map

| What to Verify | Exact Path / Read-Only Command |
|---|---|
| **Git diff & commit log (`v21.1.0..HEAD`)** | `git -C "E:\Development\SlimeVR\SlimeVR-Server" diff --numstat v21.1.0..HEAD` & `git -C "E:\Development\SlimeVR\SlimeVR-Server" log --oneline v21.1.0..HEAD` |
| **Compare running vs pending JARs** | `Get-Item "E:\Development\SlimeVR\SlimeVR-Server\dist\slimevr.jar", "E:\Development\SlimeVR\SlimeVR-Server\server\desktop\build\libs\slimevr.jar"` |
| **Verify `511/511` JUnit XMLs / re-run** | `E:\Development\SlimeVR\SlimeVR-Server\server\core\build\test-results\test\TEST-*.xml` (or `.\gradlew.bat :server:core:test`) |
| **Full Phase 0-9 transcript extract** | [chronos_timeline_extract.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/ik_heading_2026/results/chronos_timeline_extract.md) |
| **Pure-Kotlin IK source files (read-only)** | `E:\Development\SlimeVR\SlimeVR-Server\server\core\src\main\java\dev\slimevr\tracking\processor\ik\` (`AutoHeadingRecovery.kt`, `AutoHeadingOriKotlinNet.kt`, `OnlineStrapSelfID.kt`, `RigidPip9ImuV3.kt`, `ContinuousMountingCalibrator.kt`, `PhysicsProportionsCalibrator.kt`, `IkHeadingManager.kt`, `IkHeadingConfigManager.kt`, `IkSidebandServer.kt`, `WindowsThreadScheduler.kt`) |
| **Phase 3 & 4 benchmark JSONs** | `to_delete\ik_heading_2026\results\{phase3_master_comparison,phase4_t1_props_strap_summary,phase4_t2b_kotlin_fused_summary,phase4_t3_rigid_pip_v3_summary,phase4_blindspot_experiments}.json` |
| **Blind-spot & Wave 3 perf audits** | [phase4_blindspot_audit.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/ik_heading_2026/results/phase4_blindspot_audit.md) & [phase4_wave3_perf_audit.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/ik_heading_2026/results/phase4_wave3_perf_audit.md) |
| **Session 9 & Session 10 live forensics** | [live_test_forensics_20261123_night.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/ik_heading_2026/results/live_test_forensics_20261123_night.md), [session10_2hr_heading_audit.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/ik_heading_2026/results/session10_2hr_heading_audit.md), [session10_2hr_kinematics_audit.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/ik_heading_2026/results/session10_2hr_kinematics_audit.md), [session10_2hr_strap_mount_audit.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/ik_heading_2026/results/session10_2hr_strap_mount_audit.md) |
| **Visual plots & 3D PCB previews** | `to_delete\ik_heading_2026\results\{phase3_sota_comparison.png,phase4_t2_heading_plot.png,phase4_t3_rigid_pip_v3_plot.png,learned_trackers_3d_preview.png,learned_trackers_3d_preview_walk_smooth.gif,learned_trackers_3d_preview_bend_planted.gif}` |
| **Raw `.slimebin` decoder & A/B script** | `venv\Scripts\python.exe read_highrate_rec.py` & `venv\Scripts\python.exe eval_fus_v1_vs_v2_ab.py --slimebin "..\..\sessions_highrate\rec_2026-11-23_230708.slimebin"` |

## 8. Independent engineering review, 24 November 2026

**Decision for Nikki’s nine-tracker rig.** Keep the rigid-spine IK and strap-offset estimator. The first two repair priorities are stock tracking pause and the conditions under which AutoHeading may turn the body. Keep automatic heading opt-in pending those fixes. This review covered Git snapshot `53e2a46a8`, the saved test and experiment results, and the available recordings. The fixes below are proposals. No runtime change or new live trial was performed as part of the review.

### 8.1 Open fixes in priority order

| Priority | What the code does | Requested fix and acceptance check |
|---|---|---|
| 1. Stock tracking pause | Pausing skips the refresh of body rotations. AutoHeading and RigidPIP still multiply their full corrections into the previous tick’s corrected rotations. Even a constant heading target can make the paused body keep turning. See `HumanSkeleton.kt:560–581,617`, `AutoHeadingRecovery.kt:1403–1408`, and `RigidPip9ImuV3.kt:444–461`. | Apply each correction only to a freshly computed body pose. Seed nonzero heading and spine corrections, pause for multiple ticks, and check that body rotations hold and resume without an accumulated jump. |
| 2a. Missing heading reference | A failed edge contributes zero yaw, but a valid downstream edge can mark its child usable again. A well-observed thigh-to-shin link can therefore produce room heading for the shin even when the hip-to-thigh link is missing. The first calibration window can also lock out a weak edge until the next reset. See `AutoHeadingRecovery.kt:903–912,1217–1263`. | Track validity along the full path from the HMD anchor to each corrected segment. Keep relative observations separate from room heading. Let a weak baseline acquire enough evidence later. Check a good shin edge behind a broken thigh edge, and a quiet first window followed by strong motion. |
| 2b. Stale heading target | The stationary shortcut leaves the previous target intact, so applied yaw can continue moving after the wearer stops. Turning AutoHeading off clears output values but retains the history and its generation. A worker already in flight can publish across a mode change. See `AutoHeadingRecovery.kt:480–496,880–950,1303–1324`. | Define what happens to an outstanding turn when evidence disappears. Invalidate old worker results and incompatible history on mode changes. Start with a partially applied turn and exercise active-to-still, off/on, and calibration entry. Inspect both target and applied yaw. |
| 3. Stock StayAligned fallback | Enabling AutoHeading hides stock StayAligned even when required trackers are missing. AutoHeading requires nine body trackers plus the head. See `IkHeadingManager.kt:171`, `HumanSkeleton.kt:552–557`, and `AutoHeadingRecovery.kt:503–514`. | Preserve the user’s configured stock correction when the custom feature cannot serve the layout. Check normal startup with five or six body trackers and with unavailable heading weights. |
| 4. Proportions proposal | A capture with insufficient planted-foot evidence can return the initial dimensions, yet the proposal reports success and divides the total chest length equally. Accepting it can overwrite a calibrated unequal chest split. See `PhysicsProportionsCalibrator.kt:417–441,816–832`. | Preserve dimensions and ratios that the capture cannot constrain. Using an unequal chest split, submit a quiet capture and verify that the proposal cannot silently replace it. |

### 8.2 What to keep and what the evidence supports

- **Hip and spine IK.** Nikki’s report that deep bends feel right and the springiness is almost gone supports retaining the rigid-bone correction. Across the 13 held-out LAFAN1 subject-5 clips, average 3D hip error was about 4.2 cm with v3 and 3.8 cm with stock FK. The deep-bend improvement is specific and valuable. The 28° spine threshold was informed by recordings later used for scoring. [Saved PIP comparison](results/phase4_t3_rigid_pip_v3_summary.json) · [Training loss](phase4_t3_train_v3.py)
- **Heading and tracker offsets.** The four-pole filtered rigid-body acceleration identity and the left/world acceleration-frame correction are sound under their fixed-lever and timing assumptions. Strap estimates repeated to roughly 1 cm on this rig. GREEN measures excitation and convergence. It does not measure anatomical placement error, and a later strap move needs a relearn. Mount calibration also needs an ambiguous-motion check: opposing deep tilts can give a clear axis with little evidence for which direction along it is forward.
- **Natural heading drift.** All-12 room error improved from 3.12° to 2.89° against manual yaw resets. Session 10’s standard nine-reset mean was 6.33° with either zero correction or v2. Manual reset alignment is a proxy for body heading. The drop in the All-12 harm metric from 2.8% to 0.9% represents roughly three versus one tracker/reset observations. Nikki’s roughly 30 stable minutes is a wearer observation, not an established doubling of time to failure. [All-12 results](results/phase4_blindspot_audit.md) · [Session 10 comparisons](results/session10_2hr_heading_audit.md)
- **Evaluation scope.** The loaders support separate training splits. Reuse of live captures to choose heading guards and the bend threshold makes those captures development regressions. Real21’s original evaluation exercises the orientation network alone. One recorded window gave 10.02° in the Python evaluator and 5.03° on the Kotlin path. The historical XML confirms 511 passes, including execution of the recording-based hardening cases locally. Five such cases can silently return when the absolute recording path is absent on another machine.
- **Simpler comparison.** On the post-sit drift injection, physics alone achieved 2.72° versus 3.91° fused, while the earlier All-12 comparison favored fusion. Freeze the code and compare zero correction, SVF4 with the same gates, and fusion on fresh captures. Use an independent yaw reference for at least one segment. For spine IK, compare stock, v3, and a smooth bounded correction from torso angles on straight bends, rounded bends, and bent-over side-steps. Li et al.’s calibration-free relative-orientation filter is a relevant physics baseline. Its reported 2.61° on lower-body joints is a different endpoint from room yaw on this rig. [Li et al.](https://arxiv.org/abs/2610.31156) · [Kok et al. on observability](https://arxiv.org/abs/2102.02675)
- **Public release.** Both model training paths include LAFAN1 and Bandai data. Hold upstream distribution of the bundled weights pending rights clearance or retraining on cleared data. The dataset restrictions establish a release concern. Their application to trained weights depends on the circumstances. [LAFAN1 terms](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) · [Bandai terms](https://github.com/BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset) · [Creative Commons guidance](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/)

### 8.3 Updated evidence for the 03:26 lock and deployment

The later review located a recording from **03:26:04.645 through 04:49:57.709 Berlin time**, containing 811,605 frames on backend `1c3af331`. The server log records yaw resets at 03:23:08, 03:23:32, and 03:24:01, followed by the recording start and a reset at 03:38:20. The onset of the reported lock relative to the recording start remains unknown. The format lacks heading target, applied yaw, and per-edge validity. The defects above provide candidate mechanisms only. For the next occurrence, record those fields, anchor validity, and the gate reason alongside a wearer event marker. [Recording metadata](../../sessions_highrate/rec_2026-11-24_032604.meta.json) · [Reset sidecar](../../sessions_highrate/rec_2026-11-24_032604_resets.jsonl) · [Server log](file:///C:/Users/manok/AppData/Roaming/dev.slimevr.SlimeVR/logs/slimevr-server_2026-11-24_02-53-38_0.log)

At review time the staged and compiled JARs had identical SHA-256 hashes, the staged JAR embedded commit `0e3c3c68`, and the Java process launched that staged path at 04:53:09. The 03:26 capture therefore belongs to the older backend. The newer deployment has no wearer verdict in this review.

