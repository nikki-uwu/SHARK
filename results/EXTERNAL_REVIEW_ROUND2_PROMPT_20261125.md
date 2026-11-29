# External Independent Engineering Review Round #2 Prompt & Technical Dossier (`alpha/v1` @ `2dcd20faa`)

**Snapshot Date:** `2026-11-25`  
**Target Branch & Commit:** `E:\Development\SlimeVR\SlimeVR-Server`, branch `alpha/v1` @ `2dcd20faa3a93b4d5ec09f3ed93a271fe5641136` (off upstream `v21.1.0` `c11dc54ed`)  
**Previous Review Baseline:** Round #1 at `53e2a46a8` ([EXTERNAL_REVIEW_HANDOFF_20261124.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/results/EXTERNAL_REVIEW_HANDOFF_20261124.md) Section 8 & [independent_review_verification_20261124.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/results/independent_review_verification_20261124.md))

---

## PART A - DIRECT PROMPT FOR EXTERNAL REVIEWER AI (COPY-PASTE INTO CHATGPT PRO)

> You are acting as a **ruthless, first-principles robotics, IMU sensor-fusion, and VR full-body tracking (SlimeVR) systems reviewer**. You have zero prior loyalty to this codebase and your job is to find **mathematical flaws, silent overfitting, cross-module race/coupling bugs, multi-user failures, and testing blind spots**.
>
> This is **Round #2 Review** of our `alpha/v1` stack at commit `2dcd20faa` (branched from SlimeVR `v21.1.0`), following up on Round #1 at `53e2a46a8`. Read the entire technical dossier below carefully (code footprint, Round #1 closure matrix, Phase 0-10 decision tree, exact module math/constants, real-capture metrics, and our candid self-critique), then deliver a structured, unvarnished audit covering these 5 exact tasks:
>
> ### (a) Decision-Tree Audit (Pivots & Deliberate NO-GOs)
> Evaluate our major architectural pivots and deliberate rejections across Phases 0-10:
> - Spine IK: `ClosedChain_v2_Y` (NO-GO) -> `RigidAngleIK_v2` (NO-GO) -> `RigidPip9ImuV3` (5.82 MB NC-ND net) -> closed-form 0-weight `AnalyticalSmoothSpine`.
> - Orientation-only neural nets & LAFAN1/Bandai removal -> CMU+BVH-only `6/7/9`-tracker `AutoHeadingOriKotlinNet` + `FusSafe_v4`.
> - Heading & calibration NO-GOs: sitting/reclining auto-heading (`PAUSED_POSTURE` only), constant `deg/hr` drift slopes, online IK-fed gyro scale/cross-axis intrinsic calibration, HMD 3D position ZUPT & walk-stride odometry, unconditional `FORGET_TAU_S` decay in `OnlineStrapSelfID`, and live-pose bump freezing in `HumanSkeleton`.
> Did we make the right engineering calls? Did we **prematurely close** anything genuinely valuable, or **over-patch** something that needed a cleaner mathematical reformulation (e.g., a coupled tree yaw-bias Kalman filter / factor graph over SVF4 edges instead of heuristics)?
>
> ### (b) Deep Audit of All New `alpha/v1` Subsystems & Cross-Interactions
> Scrutinize the exact equations, thresholds, state transitions, and cross-module interactions documented in Section 4:
> 1. `AnalyticalSmoothSpine` (`Sig28` smoothstep/sigmoid/softplus curve + `FloorDamperState` `0.25x` gain + `headBone.update()`).
> 2. CMU-only `6/7/9`-tracker weights (`auto_heading_ori_weights.bin`) + `|ka| >= 3.2 || oriMzf` fix for `agree <= 8.0` leak + `imuDropMask` / `dropWaist` topology switching.
> 3. `HmdRecenterGuard` (thresholds, SO(2) projection `extractVerticalYawRad`, bit-exact velocity-silence detector, `preCutFrozenS`, `applyPlayspaceYawShift`, `SteamVRBridge.allowVelocity = isHmd`, `onPlayspaceYawShift` flushing).
> 4. `OnlineStrapSelfID`: variable-`dt` `3.0 Hz` SVF4, `MIN_EDGE_K_FROB = 4.0`, `ANAT_AXIAL_FRAC = 0.15`, continuous Cauchy-4 weighting `w = 1 / (1 + (r/d)^4)` with `d = max(0.30, 0.85 * L_edge) + 0.25 * ||y||`, and per-edge verify-instead-of-wipe (`relRms <= 0.55 && du <= 4.5 cm` over `verExcS >= 3.0 s && verSumY2 >= 1.5`).
> 5. `AutoHeading` `v5_optB_w45`: monotonic `elapsedSinceResetS <= 60.0 s` cal lock, `nodeInfo` decoupling from `calEdgeInfo`, `oriObs` vs `oriZf` in opposition vetoes, unified `oneLegStance` in `isUprightPosture`, and split post-sit tail bounds (`POST_SIT_MIN_25HZ=150`, `POST_SIT_MIN_5HZ=30`, `POST_SIT_BURST_WINDOW_S=45 s`).
> 6. `AutoHeading` `v6_clean_final`: cervical neck-pivot `p_neck` shift in `CHEST->HMD`, `wHmd <= 180 deg/s` EMA filter, `calChYaw = 0.0`, `k in {0, 2}` boost (`effInfK = 1.45 * infK`, `wAcc <= 0.80`), uncorroborated `TinyOri` clamp, `PAUSED_POSTURE` HOLD (`appliedYawDeg -> targetSafeDeg`), and split `30 s` SVF vs `75 s` 5 Hz crop.
> Hunt explicitly for sign bugs, clock/generation races, missing topology guards, threshold cliffs, and subtle multi-session state leaks!
>
> ### (c) Multi-User & 6-Tracker Generalization Risk
> What is **most likely to fail first** when users with:
> - different heights (`1.50-2.00 m`) or **uncalibrated default `vrconfig.yml` proportions** (`headShift = 0.10`, `neckLength = 0.10`, wrong chest/leg ratios),
> - **6-tracker** (`CHEST + HIP + 2 Thighs + 2 Shins`, no `WAIST`, no arms, direct `E8 HIP->CHEST`) or **7-tracker** (`+ WAIST`, no arms) layouts,
> - looser clothing/straps, couch/bed reclining, or **noisier IMUs (`BNO085`, `BMI270`, uncalibrated gyro scale / static mount tilt)**
> run `alpha/v1` out of the box?
>
> ### (d) Overnight `etalon/` Labeled Regression Suite Design Critique
> We plan to build an immutable labeled golden benchmark (`etalon/events.csv` + automated anomaly scanner across our `~6.22 hr` of raw `161-164 Hz` `.slimebin` captures plus new blind captures). Critique and specify:
> - What exact event categories, posture labels, edge cases, and failure-injection scenarios MUST be in `etalon/events.csv`?
> - What concrete pass/fail thresholds prevent regressions without overfitting?
> - What **ground-truth pitfalls** (manual yaw-reset variance `~3-6 deg`, uncalibrated human stance bias, `.slimebin` v1 missing heading/state columns, stride subsampling bias, dev-regression vs held-out blind split discipline) must be locked down?
>
> ### (e) Ranked Top 5 Actionable Findings
> Rank your Top 5 findings clearly under **`Must-Fix Before Community Beta`**, **`Worth-Checking / Simplify`**, and **`Acceptable Physical Limits`**. Explicitly separate **verified math/code flaws you can prove from this dossier** from **engineering hypotheses needing live or blind capture checks**.

---

## PART B - COMPLETE END-TO-END TECHNICAL DOSSIER (`Phase 0 -> alpha/v1 @ 2dcd20faa`)

## 1. Executive State & Exact `v21.1.0..2dcd20faa` Footprint

### 1.1 Hardware, Software & Deployment Integrity
- **Test Rig Used for Captures & Live Wear Tests:** 9x calibrated `ICM-45686` 6-axis IMUs (custom firmware CRC `0xA2A32BD5`, `~2.2 deg/hr` bench bias instability, per-device gyro scale & cross-axis calibration, VQF @ `409.6 Hz`, rest-bias ON, motion-bias OFF, `~141-164 Hz` Wi-Fi arrival), Meta Quest Pro HMD (6-DoF native SteamVR tracking, controllers intermittently off), Windows 11, Ryzen 9 `9950X3D`, `Filtering = OFF` (`none`, `0%` prediction).
- **Config Isolation:** Stock SlimeVR `v21.1.0` (`C:\Program Files (x86)\SlimeVR Server\`) and `vrconfig.yml` schema remain untouched. Active toggles and saved strap offsets reside in sibling `ik_heading_config.yml` (`IkHeadingConfigManager.kt`).
- **Staged Fat JARs (Byte-Identical at `2dcd20faa`):**
  - [dist/slimevr.jar](file:///E:/Development/SlimeVR/SlimeVR-Server/dist/slimevr.jar) and [server/desktop/build/libs/slimevr.jar](file:///E:/Development/SlimeVR/SlimeVR-Server/server/desktop/build/libs/slimevr.jar): **`28,163,562` bytes** (`26.86 MiB`), SHA-256 `C3A88FEB691A921F7EF99F659AF752CE897A884B0C0519D91999C413504E4437`, built `2026-11-25 10:17 +0100`.
- **Android Safety & Commercial Licensing (Verified Read-Only on `2dcd20faa`):**
  - `grep`/`Select-String` over `server/core/src/main`: **0** hits for `com.sun.net.httpserver`, `com.sun.jna`, `java.awt`, `javax.swing`, `NC-ND`, `Bandai`, or `lafan`.
  - [server/core/build.gradle.kts](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/build.gradle.kts): **`0` lines modified vs `v21.1.0`**; `IkMath.kt` reuses stock `commons-math3`.
  - **MIT / Apache-2.0 Asset Provenance:** `RigidPip9ImuV3` (`5.82 MB` LAFAN1/Bandai weights) was deleted from `SlimeVR-Server` and replaced by 0-weight `AnalyticalSmoothSpine.kt`. Bundled [auto_heading_ori_weights.bin](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/resources/ik/auto_heading_ori_weights.bin) (`2,635,036` B, `658,759` f32, SHA-256 `7F73D3C10910FF61B97E266098A5AC1F5FA90E8003F12958F5C0BAA0CD62E674`) was trained strictly on **CMU MoCap** (`2,266` train clips / `8.887 hr` / `159,958` 5 Hz frames + `271` disjoint val clips) + Nikki training BVHs (`9,143` frames) + `phys1_063534` (`449` frames), with **`0` LAFAN1 / `0` Bandai / `0` held-out frames** ([cmu_retrain_verdict.json](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/results/cmu_retrain_verdict.json)).

### 1.2 Exact Git Diff Footprint (`v21.1.0..2dcd20faa`, `48` Entries)

Verified directly from `git -C "E:\Development\SlimeVR\SlimeVR-Server" diff --numstat v21.1.0..HEAD` (**`48` entries: `46` text files + `2` binary files**):

- **Stock Server Edits (`10` files: `+259 / -47`; `Bone.kt` = `0/0`, `LegTweaks.kt` = `0/0`, `server/core/build.gradle.kts` = `0/0`):**
  - `VRServer.kt` (`+51/-27`), `ConfigManager.java` (`+4/0`), `HumanSkeleton.kt` (`+39/-2`), `Tracker.kt` (`+17/-13`), `TrackerResetsHandler.kt` (`+101/-1`), `TrackerUtils.kt` (`+14/-1`), `server/desktop/build.gradle.kts` (`+10/0`), `Main.kt` (`+13/0`), `SteamVRBridge.kt` (`+1/0`), `DesktopHIDManager.kt` (`+9/-3`).
- **New `:server:core` Main (`13` files, `+10,521` LOC):**
  - `AutoHeadingRecovery.kt` (`2,052`), `ContinuousMountingCalibrator.kt` (`1,801`), `OnlineStrapSelfID.kt` (`1,404`), `AutoHeadingOriKotlinNet.kt` (`1,316`), `PhysicsProportionsCalibrator.kt` (`997`), `HighRateRecorder.kt` (`883`), `IkHeadingManager.kt` (`741`), `AnalyticalSmoothSpine.kt` (`446`), `HmdRecenterGuard.kt` (`414`), `IkMath.kt` (`196`), `IkHeadingConfigManager.kt` (`188`), `IkThreadSchedulerHook.kt` (`44`), `IkDefaults.kt` (`39`).
- **New `:server:desktop` Main (`3` files, `+1,109` LOC):**
  - `WindowsThreadScheduler.kt` (`512`), `IkSidebandServer.kt` (`421`), `WindowsHighResTimer.kt` (`176`).
- **New Tests (`12` files, `+6,881` LOC):** `11` `:server:core` (`+6,555` LOC) + `1` `:server:desktop` (`IkSidebandServerTest.kt`, `+326` LOC).
- **GUI (`8` files, `+1,892 / -2` LOC):** `SmartTrackingBar.tsx` (`771`), `smart-tracking.ts` (`396`), `SkeletonVisualizerWidget.tsx` (`238/-2`), `PhysicsProportionsModal.tsx` (`219`), `SmartTrackingSettingsModal.tsx` (`170`), `translation.ftl` (`61`), `Sidebar.tsx` (`35`), `Home.tsx` (`2`).
- **Binaries (`2` files, `2,663,997` B total):** `auto_heading_ori_weights.bin` (`2,635,036` B) + `auto_heading_parity_fixture.tsv.gz` (`28,961` B).

### 1.3 Latest Build Verification (`2dcd20faa` JUnit XMLs + Soak)
- **JUnit (`2026-11-25 10:15-10:16 +0100` XMLs):** **`536 / 536` PASS** (`0` failures, `0` errors, `0` skipped) across **19 suites** (`531` `:server:core` across 18 classes + `5` `:server:desktop` in `IkSidebandServerTest`).
- **50,000-Tick Pipeline Soak (`PerformanceAndLeakSoakTest` XML at `2dcd20faa`):** **`884.2 ms` (`17.684 us/tick` full pipeline)**, heap `38.06 -> 38.07 MB` (`+0.01 MB`), `maxBoneErr = 0.000000 mm`, `StrapActive = 0.456 us/tick`, `StrapLockedSVF = 0.357 us/tick`, `DisabledShortCircuit = 0.107 us/tick`.
- **Background Neural Latency (`AutoHeadingRecoveryTest` XML at `2dcd20faa`):** CMU `9t+6t` parity `0.000010 deg` (`9t`) / `0.000017 deg` (`6t`); 1-thread `T=599 @ 5 Hz` **`46.11 ms` best / `46.18 ms` median** (`230.9 ms` cooperatively paced across `8 x 15 ms` slices).
- *Earlier branch gates (verified at `8ad36964d` / `f50819e4c`, not re-run manually here):* `spotlessCheck` PASS, `java -Xmx128M -jar dist\slimevr.jar --version` clean exit `0` (`--version` = `SlimeVR Server 2dcd20fa` logged on `2dcd20faa` staging).

---

## 2. Round #1 Engineering Review Closure Matrix (`53e2a46a8 -> 2dcd20faa`)

Every item from Round #1 (`EXTERNAL_REVIEW_HANDOFF_20261124.md` Section 8 & [independent_review_verification_20261124.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/results/independent_review_verification_20261124.md)):

| Round #1 Item | Round #1 Defect Summary | Status at `2dcd20faa` | Exact Closure & Proof |
|---|---|---|---|
| **P0: Opt-in default** | `autoHeadingEnabled = true` without shadow flag | **INTENTIONALLY OPEN (Nikki `alpha/v1`)** | `IkHeadingConfigManager.kt:20` still defaults `autoHeadingEnabled = true` for live wear testing on Nikki's rig; **must flip to opt-in (`false`) before wider beta/upstream PR.** |
| **P1: Stock `pauseTracking`** | Heading & spine multiplied onto frozen bones during pause | **FIXED & VERIFIED** | `HumanSkeleton.kt:563-578` guards both `applyAutoHeadingDownstream()` and `applySpineIk()` behind `!pauseTracking`, plus guards in `IkHeadingManager.kt:245,250`, `AutoHeadingRecovery.kt:1924`, `AnalyticalSmoothSpine.kt:254`. `AnalyticalSmoothSpineTest` proves `0.000074 deg` drift across 20 paused ticks. |
| **P2a: Broken chain & early lockout** | Broken `WST->CHS` / `HIP->LTH` shifted legs; 1st cal window locked weak edges out | **FIXED & VERIFIED** | `buildPathPropSvf4Result` (`AutoHeadingRecovery.kt:192-346`) enforces unbroken `HMD->CHEST->(WAIST)->HIP->THIGH->SHIN` path; per-edge `calEdgeLocked[e]` + `CAL_WINDOW_MAX_S = 60.0 s` (`:1410-1478`) + `nodeInfo` decoupling (`v5_optB_w45`) unlocks `17/17` segments without baking late drift; synthetic `brokenEdgeLeak = 0.000 deg`. |
| **P2b: Stale target, disable leak, worker race** | Stationary shortcut kept stale target; off/calib kept history; worker raced | **FIXED & VERIFIED** | Stationary exit & `PAUSED_POSTURE` HOLD copy `appliedYawDeg -> targetSafeDeg` (`:1316,1331,1345`); `setEnabledState(false)` & `setPausedForCalibrationState(true)` increment `ring5Gen` (`:759-826`); worker aborts/discards on `genStart != ring5Gen || !enabled || pausedForCalibration` (`:1386,1407`). |
| **P3: `StayAligned` <9t / null net** | Stock `StayAligned` hidden even when trackers or weights missing | **FIXED & VERIFIED** | `IkHeadingManager.kt:187` delegates to `AutoHeadingRecovery.isOperational(skeleton)` (`:634`), requiring `isApplyingLive() && hasRequiredTrackers(skeleton)` with `6/7/9` tracker support (`CHEST + HIP/WAIST + 4 legs + 6-DoF HEAD`). |
| **P4: Proportions unequal chest split & weak capture** | Weak captures reported `ok=true` and forced `50/50` `upperChest:chest` split | **FIXED & VERIFIED** | `PhysicsProportionsCalibrator.kt:402-415` rejects `< 40` planted stance frames (`ok=false`), and `:439-442` preserves `(curUch / curChTot).coerceIn(0.2, 0.8)`. |
| **5a / 9b: NC-ND `RigidPip9ImuV3` vs Analytical** | `RigidPip9ImuV3` used LAFAN1/Bandai NC-ND weights & had `0.5-1.8 cm` quiet bias | **CLOSED & REPLACED** | Replaced with 0-weight closed-form `AnalyticalSmoothSpine.kt` (`0.000417 mm` max stretch, `0.0034 cm` real `230708` sitting shift, `~4x` faster 50k soak, 0 NC-ND assets). |
| **6b: Strap move re-detection** | `GREEN` locked forever (`FORGET_TAU_S` dead code); moves wiped or required manual reset | **FIXED & VERIFIED** | Deleted dead `FORGET_TAU_S`; commit `0cf415590` added per-edge `verify-instead-of-wipe` across mounting resets (`relRms <= 0.55 && du <= 4.5 cm` keeps unchanged edges GREEN and drops/re-learns ONLY moved edges). |
| **6c: ContinuousMount opposing-tilt ambiguity** | High planarity `>= 3.0` could flip 180 deg when opposing tilts canceled sign | **FIXED & VERIFIED** | `ContinuousMountingCalibrator.kt:1048-1051` enforces `signClear = signCnt > 0 && signNorm >= max(0.08, 0.25 * rmsTilt)`. |
| **8a: captures became dev regressions** | Runtime constants tuned on `012120..032604` | **OPEN BY SCOPE -> `etalon/` NEXT** | Live captures `020547..072652` also served as debugging inputs; Section 7 defines strict freeze-before-score `etalon/` protocol for fresh unseen captures. |
| **8c: Silent test skips on missing paths** | 14 `if (!file.exists()) return` silent passes | **FIXED (ACTIVE SUITES)** | `AlphaFinalPolishTest`, `Session020547BugfixTest`, `OnlineStrapSelfIdTest`, `Session10HardeningTest` use JUnit `Assumptions.assumeTrue(...)`; locally all `11` `.slimebin` files are present (`0` skipped in `536/536`). |
| **9a/9c: Simpler `SVF4-Only` / EKF vs `TinyOri` fusion** | Questioned keeping `TinyOri` (`common90+look45` `22.6-32.3 deg` vs `SVF4` `1.36-3.50 deg`) | **PARTIALLY ADDRESSED (OPEN IN ROUND #2)** | In `v6_clean_final`, boosting `k={0,2}` (`wAcc<=0.80`) + uncorroborated `TinyOri` clamp sharply favors `SVF4` when active, cutting `072652` end `MAE9` `-58%` (`12.30 -> 5.21 deg`), while keeping `TinyOri` for sub-threshold drift (`All-7 harm = 0.0%`). Worth auditing `SVF4 + EKF` vs kept `TinyOri` in Round #2! |
| **10: NC / NC-ND weights licensing** | LAFAN1 (`CC BY-NC-ND 4.0`) + Bandai (`CC BY-NC 4.0`) incompatible with MIT/Apache-2.0 | **CLOSED & VERIFIED** | Replaced `RigidPip9ImuV3` with 0-weight analytical spine; retrained `auto_heading_ori_weights.bin` on CMU-only + BVH (`cmu_retrain_verdict.json`). *Residual caveat noted:* Python unmodified `FusSafe_v4` logged `NO-GO` on `2.03 deg` sideways `ori_obs` leak when `|ka| < 3.2`, closed in Kotlin `:430` (`adv8_real = 0.000 deg`). |
| **11a: `03:26` diagnosis & `.slimebin` schema** | `1c3af331` `03:26` lock traced to `R_SHIN +20.92 deg` `BUG-A2`; `.slimebin` lacked heading targets | **PARTIALLY CLOSED** | `BUG-A2/A2b` fixed (`maxRShinTgt4067 = 0.00 deg` in JUnit, `3.28/2.34` on un-cal slice in continuous stride=3); `HighRateRecorder` v1 (`776 B`) kept binary-compatible (+ controller fallback), so per-tick `targetSafeDeg`/`appliedYawDeg`/`state` are still absent from `.slimebin` (queued for `etalon/` v2 or sidecar log). |

---

## 3. Complete Chronological Decision Tree (`Phase 0 -> Phase 10`)

```text
PROBLEM: Good hardware (9x ICM-45686 @ 409.6 Hz VQF + Quest Pro) still suffers:
  (1) ~15-min heading drift (motion-dependent & sign-reversing, NOT constant deg/hr)
  (2) +8.4..+12.6 cm foot lift & +3.3..+8.4 cm hip lift on 90-113 deg bends (032025 controllers on floor/hips/knees)
  (3) Inertial side-step overshoot & Win11 70.6 Hz sleep throttle
   |
   +--[INFRASTRUCTURE & FILTERING FIXES]
   |   +-- Audit Prediction 10-20% (034757) -> -30..-36 ms lag, 4.3-8.6 cm overshoot, +28 ms adj/raw desync
   |   |    ==> LAW: Filtering = OFF (0.00 ms phase lock)
   |   +-- Win11 child java.exe pinned at 70.6 Hz despite timeBeginPeriod(1) (102938 -> 105837)
   |   |    ==> WindowsHighResTimer clears PROCESS_POWER_THROTTLING (0x4|0x1) + NtSetTimerResolution(0.5 ms) -> 161.6-200 Hz
   |   +-- World accel mismatch (r=-0.18 naive) due to SlimeVR right-side B_i mounting
   |        ==> TrackerResetsHandler.getWorldHeadingFix() -> r=+0.77..+0.93 across 8 tree edges
   |
   +--[HEADING RECOVERY BRANCHES]
   |   +-- Orientation-only cues (90 s median, Round 6 DP, MOSAIC/NMP/IterMOSAIC-v3, FlowMotionPrior-v2)
   |   |    ==> NO-GO standalone: hard ~3-4 deg rel (~5-7 deg room) asymmetry floor; naive R_hmd coupling pulled 7-176 deg on sideways looks
   |   +-- Functional knee hinge (Seel / qmt): missed flexed-knee twists (6.2-27.9 deg vs 3.1 deg SVF4) -> NO-GO
   |   +-- Controller-elbow reach (+79 deg spike) & HMD velocity heading (33-72 deg error on back/sidesteps) -> NO-GO
   |   +-- Sitting/reclining/lying recovery: horiz accel 0.018-0.066 m/s^2, 0% 8-edge closure, +5.3..+9.6 deg strap push -> NO-GO (PAUSED_POSTURE)
   |   +-- Constant deg/hr drift slope & Online IK-fed sensor intrinsics (scale/cross-axis):
   |   |    ==> NO-GO: drift flips sign with turns; IK-fed intrinsics fit solver's "algorithmic footprint" not hardware physics
   |   +-- HMD 3D ZUPT / dual-stance closure / walk-stride odometry (hmd_zupt_heading_study.md):
   |   |    ==> NO-GO: 2-6 cm sock glide pulled 3.96 deg (25.6% harm); crouch sway masked dual-stance; walk-stride tied alpha/v1 (2.92 == 2.92)
   |   |    ==> SPIN-OFF: HmdRecenterGuard (e28433f7a): clean recenter shift (-78.2/+16.9 deg live) + freeze/velocity-silence guard
   |   +-- ACCEPTED CORE: OnlineStrapSelfID (3.0 Hz SVF4 6x6 Cholesky + Cauchy-4) + FusSafe_v4 (SVF4 + CMU-only TinyOri)
   |
   +--[SPINE IK BRANCHES]
   |   +-- ClosedChain_v2_Y (929825eb7): Bone.offsetWorldY stretched spine 82-99 mm -> REJECTED LIVE ("rubber spring") -> LAW: 0.000 mm stretch
   |   +-- RigidAngleIK_v2 (6f05aed4a): 0.000 mm SO(3), reactive floor-contact c_sup grabbed/popped on side-steps -> REJECTED LIVE
   |   +-- RigidPip9ImuV3 (5.82 MB ResGRU, curved-beam scalars r=+0.9556): felt good live, BUT 0.5-1.8 cm quiet/sit bias & LAFAN/Bandai NC-ND taint
   |   +-- ACCEPTED: AnalyticalSmoothSpine (f6b7d3c25): 0 weights, ~30 scalar ops, 0.0004 mm stretch, 0.0034 cm sit shift, 100% MIT/Apache-2.0
   |
   +--[PHASE 10 LIVE WEAR POLISH ON alpha/v1 (fc208749e -> 2dcd20faa)]
       +-- Live 020547 (fc208749e): Chest preview -20 cm fix; MIN_EDGE_K_FROB=4.0 + 15% axial EIV guard; latched mount bouts + planar arm-raises
       +-- Live 025130 pokes (f50819e4c): Continuous Cauchy-4 physics residual rejects chest pokes/wiggles (15.29 -> 2.20 cm) without neural net/lag
       +-- Live 50-min 031027 (f50819e4c, v5_optB_w45): CAL_WINDOW_MAX_S=60s, nodeInfo decouple, oriObs vetoes, oneLegStance, 6s post-sit tails (15.22 -> 2.17 deg)
       +-- Live 043013 (f50819e4c + forensics): E2/E3 HIP preview preference; diagnosed untouched stock LegTweaks seated knee overshoot root causes
       +-- Reset UX fix (0cf415590): Per-edge verify-instead-of-wipe (relRms <= 0.55 && du <= 4.5 cm) across mounting resets (eliminates nominal snap)
       +-- Live 62-min 072652 (2dcd20faa, v6_clean_final): Cervical neck-pivot p_neck, wHmd<=180, calChYaw=0, k={0,2} trust, PAUSED_POSTURE HOLD, 30s/75s split crop (12.30 -> 5.21 deg)
```

---

## 4. Exact Architecture & Mathematical Specifications (`alpha/v1` @ `2dcd20faa`)

### 4.1 Runtime Loop & Strict Non-Feedback Separation (`HumanSkeleton.kt:548-592`, `IkHeadingManager.kt`)
1. **`StayAligned` Coexistence (`HumanSkeleton.kt:552-558`):** Suppressed ONLY when `autoHeading.isOperational(skeleton)` (`enabled && !pausedForCalibration && net != null && hasRequiredTrackers(skeleton)` for `6/7/9` trackers).
2. **Pre-Pose (`IkHeadingManager.preUpdatePose()`):**
   - Runs `HmdRecenterGuard.update()` FIRST; on `RECENTER_SHIFT`, shifts all physical IMUs' `yawFix`, sets `strapSelfId.onYawReset(0.25 s)`, and calls `autoHeading.onPlayspaceYawShift()` (flushes `5 Hz` / `25 Hz` step discontinuities while preserving `appliedYawDeg`, `calLocked`, and `elapsedSinceResetS`).
   - Feeds raw `tracker.getRotation()` and world-mapped `aWorld = getWorldHeadingFix().sandwich(tracker.getAcceleration())` into `OnlineStrapSelfID` and `AutoHeadingRecovery` whenever `!hmdRecenterGuard.isStabilizing`.
3. **Downstream Application (`HumanSkeleton.kt:562-578`):** `updateTransforms()` -> `if (!pauseTracking) applyAutoHeadingDownstream()` (`bone.setRotationRaw((qYaw * bone.getLocalRotation()).unit())`) -> `updateBones()` -> `headBone.updateWithConstraints(false)` -> `if (!pauseTracking) analyticalSpine.update()` (writes pure `SO(3)` local pitch rotations on `neck`, `upperChest`, `chest`, `chestTracker`, `waist`, then `headBone.update()`) -> `headBone.updateWithConstraints(false)` -> `updateComputedTrackers()` -> `if (!pauseTracking) legTweaks.tweakLegs()`.

### 4.2 `HmdRecenterGuard.kt` & `SteamVRBridge.kt`
- **Thresholds:** `JUMP_POS_M = 0.15 m`, `JUMP_ROT_DEG = 15.0 deg`, `JUMP_ACCEL_MPS2 = 50.0 m/s^2` (with `dp > 0.05` if HMD vel active, `> 0.10` fallback), `IMU_STILL_MAX_ROT_DEG = 10.0 deg`, `MAX_HMD_AGE_MS = 50.0 ms`, `PRECUT_FROZEN_S = 0.25 s`, `RETURN_DEBOUNCE_S = 0.25 s`, `HOST_STALL_DT_S = 0.10 s` (or `> 10x` 15-sample median above `0.04 s`).
- **SteamVR Dead-Reckoning Guard:** `SteamVRBridge.kt:129` passes `allowVelocity = isHmd` on the HEAD `Tracker`. Whenever non-zero velocity (`||v||^2 > 1e-10`) is bit-identical via `toRawBits()` for `>= VEL_SILENCE_S (0.10 s)`, `HmdRecenterGuard` enters `HMD_LOST` (`isStabilizing = true`).
- **Playspace Shift Math:** On clean recenter (`isJump && preCutFrozenS < 0.25 && maxImuRotDeg < 10.0`), computes vertical-only `SO(2)` delta yaw `atan2(r02 - r20, r00 + r22)` of `qNow * qPrev.inv()` and shifts `yawFix = (Quaternion.rotationAroundYAxis(deltaYawRad) * yawFix).unit()` across physical IMUs.

### 4.3 `OnlineStrapSelfID.kt` (`3.0 Hz` SVF4, Cauchy-4 & Verify-Instead-of-Wipe)
- **Topology (`IkDefaults.kt`):** Edges `0..7` = `HIP->WAIST`, `WAIST->CHEST`, `HIP->L_TH`, `HIP->R_TH`, `L_TH->L_SH`, `R_TH->R_SH`, `CH->L_UA`, `CH->R_UA`, plus `8` (`EDGE_HIP_CHEST_DIRECT` when `!hasWaist`), plus `3x3` `CHEST->HEAD`.
- **Cervical Neck-Base HMD Shift (`v6_clean_final`, `OnlineStrapSelfID.kt:858-880`):** Shifts SVF4 HMD position input to neck base `pHmdSvf = pHmdLatest + headShiftM * R_hmd[:,2] - neckLengthM * R_hmd[:,1]` when `qHmd != null` (populated by `setNominalPriorsFromSkeleton()`). Tracks `hmdInstOmegaDegS` (`tau = 40 ms` EMA); frames with `hmdInstOmegaDegS > 180 deg/s` are excluded from `gramCh`. `uChPrior[1] = max(0.14, 0.45 * (upperChest + chest))`, solved with `COLD_LAMBDA = 20.0` since `uChHat` is not persisted.
- **Exact Variable-`dt` 4-Pole SVF4 (`fc = 3.0 Hz`, `wc = 6*pi = 18.849556 rad/s`):** Over trapezoidal input `u = 0.5*(x_prev + x_now)`, propagates 4 cascaded exact ZOH poles (`e = exp(-wc*dt)`) so `a_f = y4[0..2]` and phase-matched 2nd-derivative operator `K_f = wc^2 * (y2 - 2*y3 + y4)` (`[3..11]`) satisfy `a_c - a_p = K_p u_p - K_c u_c` cleanly across uneven Wi-Fi/OS frame intervals.
- **Guards:** Skips `1.5 s` post-reset + `!hasCleanReset` + any connected `tracker.needReset`, `ageMs > 50 ms`, `|a_f| > 35 m/s^2`, `||K_f||_F > 250 rad/s^2`; live Gram accumulation pauses unless `hmdLive && pHmd.y >= 0.84*yStandRef && minUpperUp >= 0.65 && maxShinUp >= 0.45` (`yStandRef` EMA at `tau = 15 s` requires `hmdLive` + strict standing posture). Per-edge EIV excitation gate: `max(kp, kc) >= MIN_EDGE_K_FROB (4.0 rad/s^2)`, plus child `kc >= 4.0` on leg edges `2..5` to stop slow squats EIV-shrinking levers into hip/knee joints.
- **Continuous Cauchy-4 Physics Residual Weighting (`OnlineStrapSelfID.kt:1061-1087`):**
  With `y = a_c - a_p`, `y_pred = K_p u_p - K_c u_c`, and `r = ||y - y_pred||`:
  `dtW = dt / (1 + (r / d)^4)`, `d = max(0.30, 0.85 * L_edge) + 0.25 * ||y||`
  Normalizing by **observed** `||y||` (not `||y_pred||`) crushes hand pokes/wiggles (`||y|| ~ 0.06-0.11` while `||y_pred|| ~ 0.87-1.95 m/s^2` -> `w ~ 0.001-0.02`) while generalizing cleanly from `0.8x` to `1.2x` stature and `0.15L..0.85L` strap placements.
- **Solve, Bounds & Lock:** 1 Hz Cholesky `(G + lambda*I_6) u = b + lambda*u_prior` (`COLD_LAMBDA = 20.0`, `WARM_LAMBDA = 150.0`), anatomical axial bounds (`ANAT_AXIAL_FRAC = 0.15` * bone length, `E0 u_p.y <= boneHipLen`), radial norm cap `||u|| <= 0.45 m` (`MAX_SAVED_RADIAL_M = 0.30 m` on persistence). Marks `GREEN` at `minEig(G) >= 40.0` AND 10 s stability `< 0.8 cm`.
- **Per-Edge Verify-Instead-of-Wipe (`0cf415590`, `:546-574` & `:1089-1150`):** Across `onMountingOrFullReset()`, previously trusted edges (`warmStarted` for edges `0..7` or prior `hadCleanReset && edgeGreen`) keep `uHat`, `edgeGreen = true`, and `edgeLambda = 150.0`, entering verification (`edgeVerifying = true`). During Cauchy-4 weighted excitation where `||y|| >= 0.20 m/s^2` until `verExcS >= 3.0 s && verSumY2 >= 1.5`, accumulates residual RMS ratio `relRms = sqrt(verSumR2 / verSumY2)` and 6-DOF Gram innovation `duMaxM`. If `relRms <= 0.55 && duMaxM <= 0.045 m`, locks `edgeVerifiedLock = true`; otherwise resets **ONLY that moved edge** back to `uNominal` (`COLD_LAMBDA = 20.0`) to re-learn.

### 4.4 `AutoHeadingRecovery.kt` (`v6_clean_final`) & `AutoHeadingOriKotlinNet.kt`
- **Orientation Network (`2,635,036 B`, 12 sensors x 24 feats, `d_model = 96`, 4 heads, `K = 2`):** Runs at `0.29 Hz` (`3500 ms` cadence) on CCD1 `IDLE (-15)` across `8 x 15 ms` `LockSupport.parkNanos` slices over `5 Hz` ring (`T = 100..600` = `20..120 s`, post-sit `MIN = 30`). Unused arms masked cleanly via `imuDropMask`; missing `WAIST` triggers `dropWaist` topology.
- **Posture, Off-Head, Stale-Packet & Post-Sit State (`:970-1365`):**
  - Fresh packet filter: drops tick if any connected IMU or HMD has `ageMs > 50 ms`.
  - Unified upright gate (`isUprightPosture`): requires `phY >= 0.78*yStandM && rChY >= 0.78 && rHipY >= 0.78 && (bothLegs || oneLegStance)`, where `bothLegs = min(rLthY,rRthY)>=0.65 && max(rLshY,rRshY)>=0.45`, and `oneLegStance = phY >= 0.88*yStandM && ((rLthY>=0.80 && rLshY>=0.65) || (rRthY>=0.80 && rRshY>=0.65))` (passes standing knee raises `1.00`, blocks chair sitting and `230708` kneeling `0.000`).
  - `isHmdOffHead()`: triggers `PAUSED_POSTURE` if `hmdDisp < 0.03 m && hmdRot < 2 deg && (chestAcRms >= 0.18 || bodyRot > 12 deg)` OR `chestAcRms >= 0.25 && ahRms < 0.04`.
  - **`PAUSED_POSTURE` HOLD (`v6_clean_final`, `:1316,1331`):** Exiting upright (`upFrac < 0.45`) or `isHmdOffHead` copies `appliedYawDeg -> targetSafeDeg` (freezes yaw correction; zero bleed-to-zero!).
  - **Split Post-Sit Crop (`v6_clean_final`, `:1294-1365`):** `ring25` (`SVF4`) crops to upright tail (`>= 150` frames, `>= 0.70` upright) when `timeSinceUprightS <= 30.0 s`; `ring5` (`TinyOri`) crops (`>= 30` frames) **ONLY** if `lastNonUpDurS >= 75.0 s` (`SUSTAINED_5HZ_SIT_MIN_S`), keeping full `120 s` `TinyOri` context across ~63 s crouches.
- **`SVF4` Edge Yaws, Cal Window & PathProp (`:192-346`, `:1406-1479`, `:1817-1838`):**
  - Monotonic `elapsedSinceResetS` (never cleared on `onPlayspaceYawShift`) gates baseline locking to `<= 60.0 s`; unlocked edges past `60.0 s` freeze to `(0.0, 1000.0)` so late gyro drift never bakes in.
  - `calChYaw` fixed to **`0.0`** (`CHEST->NECK` needs no static yaw offset calibration). `computeRawEdgeYaws` filters `CHEST->HEAD` to `wh <= 180 deg/s` whenever `>= 25` calm upright frames exist.
  - `buildPathPropSvf4Result` propagates room yaw strictly along unbroken `HMD -> CHEST -> (WAIST or E8) -> HIP -> THIGH -> SHIN` and `CHEST -> UPPER_ARM`; sets `nodeInfo` directly from `infTst` (decoupled from `calEdgeInfo` floor).
- **`fuseSvf4AndTinyOri` (`v6_clean_final`, `:353-484`):**
  - `svfBandOk = (calAcRms in 0.20..1.25) && (tstAcRms in 0.20..1.25) && (meanEdgeR >= 0.85)` (after conditional `ac_1s > 1.35` trim if `rawAcRms > 0.95`).
  - For `k in {0, 2}` (`HIP`, `CHEST`): `effInfK = infK * 1.45`; `wAcc = 0.80 * clamp((effInfK - 180) / 450, 0, 1)`.
  - Anti-overshoot clamp: when `accValidK && wAcc >= 0.18 && agree > 8 && sameSign && |oriObs[k]| > |ka[k]|`, clamp `v = ka[k]`.
  - When `agree <= 8`: requires `(oriMzf[k] || |ka[k]| >= 3.2)` before cubic-smooth shrinkage above `3.2 deg` (`BUG` prevention for sideways look `<= 2 deg` residual). Else: handles high-`ka` override (`|ka| >= 18`), `BUG-A6` post-sit high-info rescue (`<= 60 s`, `tstInf >= 450`, `|ka| >= 15`), `90 s` SVF4-veto memory (`oriObs` opposition), and `EdgeLocalVeto` behind broken ancestor edges.
  - MHE downstream slew: `0.12 * diff` clamped to `0.5 deg/s` steady (`1.5 deg/s` bounded post-sit burst `<= 45 s` when high-info drift `>= 15 deg`).

### 4.5 `AnalyticalSmoothSpine.kt`, Calibration Modules, Recorder & Stock Lower-Body Context
- **`AnalyticalSmoothSpine.kt:60-127` (`0` weights, `0.000000 mm` stretch):**
  Computes `flexThorDeg = atan2(-R_wa_ch[2,1], R_wa_ch[1,1])`, `flexLumbDeg = atan2(-R_hp_wa[2,1], R_hp_wa[1,1])`, `extCervDeg = atan2(R_ch_hmd[2,1], R_ch_hmd[1,1])`, `totSpineDeg = flexThor + flexLumb`, pitch scalars `thChDeg, thWaDeg, thHmdDeg`, and applies smoothstep forward-lean gates `gFwd = smoothstep((thChDeg - 24)/36)`, `gWa = smoothstep((thWaDeg - 22)/36)`, roundedness sigmoid `wRound = sigmoid((totSpineDeg - 28)/7.5)`, softplus curvature -> bounded `tanh` pitch deltas (`neck <= 14`, `upperChest = chest <= 14.5`, `waist <= 5 deg`), multiplied by protected `FloorDamperState` (`0.25` gain below `0.55 m` & `meanCosKnee < 0.72`, `tau = 0.15 / 0.55 s`) and smoothed via `20 ms` SLERP.
- **`ContinuousMountingCalibrator.kt`:** `SETTLING (1 s) -> STANDING -> CAPTURING`; Huber-IRLS 2D tilt SVD (`peakTilt >= 15 deg`, `planarity >= 3.0`, `signClear`), latches confident planar bouts through later 3D arm circles/walking, falls back to independent standing planar arm-raise bouts, plus optional `Fused_SVF4_WalkSwing` leg Mermaid polish (`5.5 / 12.0 deg` deadbands; `meanLegR >= 0.75` fallback on unlearned `uNom` when `WalkVelSwingSVD` corroborates).
- **`PhysicsProportionsCalibrator.kt`:** Solves `[neckLength, headShift]` + bout-segmented `[chestTot, waist, upperLeg, hipsWidth]` via Huber-IRLS; requires `>= 40` planted stance frames (`v_foot < 0.25 m/s && y_foot - y_floor < 0.12 m`) and preserves `upperChest : chest` split ratio.
- **`HighRateRecorder.kt` (`SLIMEHR1` v1):** `32 B` header + `776 B` frames (`512`-slot zero-GC pool), with fallback capturing unassigned SteamVR Left/Right controller XYZ into `nat[1]/[2]`.
- **Untouched Stock `LegTweaks` / Extended-Knee Causes Behind Seated Knee Overshoot (Inspected on `v21.1.0` / `2dcd20faa`, Session 10 measured `25` seated snaps up to `7.34 cm` & `83.12%` seated activation):**
  1. `LegTweaks.kt:70,803-825`: `STANDING_CUTOFF_VERTICAL = 0.65f` leaves `isStanding() == true` whenever seated hip height exceeds ~`35%` of standing height above floor, running `correctSkating()` + `correctClipping()` on chair sits.
  2. `LegTweaks.kt:46,412-437,839-844`: `solveLowerBody()` propagates `KNEE_LATERAL_WEIGHT = 0.8f` of locked-foot XZ deltas directly into `leftKneePosition`/`rightKneePosition`, and `correctClipping()` lifts knees equally with floor-clamped feet.
  3. `SkeletonConfigValues.java:14-15` & `HumanSkeleton.kt:1006-1010`: `extendedKneeModel` sets `kneeTrackerAnkleAveraging = 0.85f` vs `kneeAnkleAveraging = 0.00f`, rotating `kneeTrackerBone` `85%` toward shin yaw/roll while leaving `upperLegBone` untouched during crossed/bent sits.
  4. Straight-stick HMD-down spine FK (`thChDeg <= 24 deg` in slumped sitting is below `AnalyticalSmoothSpine` activation) swings pelvis/hip sockets forward/down as torso slumps.

---

## 5. Verified Quantitative Scorecard (`6.22 hr` High-Rate Corpus + Early 25 Hz Data)

**Honest Evaluation Caveats (Critical for Round #2):**
1. **No optical MoCap on Nikki's rig:** Accuracy against play drift uses Nikki's manual triple-tap yaw resets (`~3-6 deg` human stance alignment variance).
2. **Dev-Regression Status:** Live captures `012120..072652` were used to diagnose bugs and tune runtime guards; **none are held-out blind field recordings for the full pipeline**, except CMU MoCap/BVH training splits (`auto_heading_ori_weights.bin`) and unseen synthetic stature/noise sweeps.
3. **Live Wear Status of `2dcd20faa`:** Captures `095834..032604`, `020547`, `025130`, `031027`, `043013` ran on earlier builds (`1eb6241e`..`fc208749`); `072652` ran live on `0cf415590`. **`2dcd20faa` (`v6_clean_final`) is verified offline across all 11 active high-rate captures and `536/536` JUnit, and is staged in `dist\slimevr.jar` awaiting live VR wear.**

### 5.1 High-Rate Recording Inventory (`sessions_highrate/`, `0` Dropped Frames Total)

| Recording | Duration (`s`) | Frames | Eff. Hz | Build Tag | Key Events / Purpose |
|---|---:|---:|---:|---|---|
| `095645` | `0.00` | `0` | `0.0` | `626f5d36` | Empty test capture |
| `095834` | `928.03` | `67,185` | `72.40` | `626f5d36` | Pre-Win11-timer fix, bends, 10 resets |
| `102938` | `660.54` | `46,617` | `70.57` | `73264e9a` | `timeBeginPeriod(1)` alone plateau, 6 resets |
| `105837` | `475.24` | `76,799` | `161.60` | `1eb6241e` | Win11 `161.6 Hz` unlock, skis, walks, 5 resets |
| `214714` | `648.98` | `106,245` | `163.71` | `9c15d140` | Session 9 `AutoHeading` live failure forensics |
| `230708` | `6,825.08` | `1,099,623` | `161.12` | `1c3af331` | 113.8-min Session 10: walks, long sits, kneel, HMD-on-table, 3 HMD freezes |
| `032604` | `5,033.07` | `811,605` | `161.25` | `1c3af331` | 83.9-min Session 11: microwave Wi-Fi stall, duck-foot `R_SHIN` lock, recline/lie |
| `020547` | `99.44` | `16,165` | `162.56` | `e28433f7` | Phase 10 live #1: `-78.2 deg` recenter, slow squats, 3D arm circles |
| `025130` | `778.89` | `125,879` | `161.61` | `fc208749` | Phase 10 live #2: `+16.9 deg` recenter, deliberate chest pokes & thigh wiggles |
| `031027` | `2,977.51` | `483,769` | `162.48` | `fc208749` | Phase 10 live #3: 50-min sit-heavy session, knee raises, `~20.5 deg` standup drift |
| `043013` | `232.65` | `37,774` | `162.37` | `fc208749` | Phase 10 live #4: seated knee overshoot & `HIP` preview check |
| `072652` | `3,730.27` | `604,998` | `162.19` | `0cf41559` | Phase 10 live #5: 62-min warm-start, snaps, 40-s & 28-s crouches, `13.34 deg` walk |
| **Active Total (`11`)** | **`22,389.70` (`6.22 hr`)** | **`3,476,659`** | **`~71-164`** | - | *Plus earlier Phase 0+4 25 Hz captures (`064316` 4.5 hr + 5 runs ~75 min)* |

### 5.2 Consolidated Replay & JUnit Benchmark (`baseline` vs `2dcd20faa` / `v6_clean_final`)

| Suite / Metric | Baseline / ZERO | `alpha/v1` @ `2dcd20faa` | Source / Notes |
|---|---:|---:|---|
| **`072652` (62m WarmStart, R2..R3) `calChYaw` / `dCh std`** | `-12.27 deg` / `8.01 deg` | **`0.00 deg` / `2.24 deg`** | `stride=1` (`autoheading_62m_fix_study.md`; JUnit `stride=3`: `2.19 deg`) |
| **`072652` crouches (`50m` / `59m` hold drift)** | `9.32` / `13.99 deg` (bleed) | **`1.75` / `0.91 deg`** (HOLD) | JUnit `holdPull = 0.000 deg` (c1/c2) |
| **`072652` `51m` post-crouch `minOri0`** | `-23.3 deg` | **`-1.5 deg`** (`-2.2` JUnit) | Split `75 s` 5 Hz crop preserves 120 s context |
| **`072652` `61m walk` / `62m END MAE9`** | `13.34 deg` ZERO (`9.25/12.30` base) | **`5.08 mean / 5.10 end / 5.21 END`** | JUnit `stride=3` `endMAE9 = 5.71 deg` |
| **`031027` (50m COLD / INJECT0) `finalMAE7`** | `20.45 deg` ZERO (`15.22` pre-v5) | **`2.35 / 2.50 deg`** | JUnit `stride=3`: `2.68 deg`, `wakeDt = 8.38 s` (`1.60 s` full cont.) |
| **`031027` seated `max|tgt-app|` / `kneeRaises upFrac`** | `24.62 deg` (`36` leaks) | **`0.00 deg (0 leaks)` / `1.00, 1.00`** | Pre-mid/post-mid yaw HELD cleanly at `24.1 / 28.7 deg` |
| **`230708` (2h) `rc=9_slice` / `sit/side/tbl`** | `3.42 ZERO` / leaks `0.45` | **`1.76 deg` / `0.00, 0.00, 0.00`** | Continuous `rc=3`: `maxTgt=13.31` (same `5.52 appMAE == ZERO`; `brknEdge=0.000`) |
| **`032604` (84m) `sit / qStand / recLie` pull** | `0.23 / 0.00 / 1.75 deg` | **`0.00 / 0.00 / 0.00 deg`** | JUnit `BUG-A2b 4067..4085s`: `maxRShinTgt = 0.00 deg` |
| **Short Sessions `All-7` Room / Hip & Harm%** | `2.64 / 2.66 deg` ZERO | **`2.63 / 2.65 deg`, `0.0% (0/63)`** | `095834`, `102938`, `105837`; `Incl-214714`: `2.76 vs 2.77` |
| **`8/8` Real Sideways Look (`095834 + 105837`)** | `0.000 deg` | **`0.000 deg`** | Kotlin parity + `AutoHeadingRecovery` `|ka| >= 3.2` guard |
| **`105837` Scramble (`sham0 / ind10 / ind30 / ind180 / c90` `endTgtH`)** | `0 / 10.05 / 28.68 / 164.5 / 90.0` | **`0.03 / 4.26 / 3.28 / 2.42 / 1.63`** | Note `sham0 = 0.03 deg` non-zero sliver |
| **`OnlineStrapSelfID` `025130` pokes (`CH/LT/RT` cm)** | `15.3 / 4.3 / 2.9 cm (G1=1)` | **`2.2 / 0.7 / 0.2 cm (G1=0)`** | `025130` continuous verify keeps **`8/8 GREEN`**; `105837` moved `E4` (`15 cm Y` / `12 cm Z`) drops **only E4**, re-learns `1.44 cm` |
| **`OnlineStrapSelfID` `105837` closure + `0.8x/1.2x` & `2x noise`** | `70.8%` | **`70.40-70.52%`, `8/8 GREEN`** | All 6 synthetic multi-user/noise stress cases pass `8/8` & reject `025130` pokes |
| **`AnalyticalSmoothSpine` stretch / `230708` sit shift** | Stock `0 / 0`, PIPv3 `0.5-1.8 cm` sit | **`0.000417 mm` / `0.0034 cm`** | `0` weights; matches/beats 5.82 MB ResGRU on straight bends, cat-cow, ski |
| **`ContinuousMount` All-9 Ski / Mermaid `bow25`** | - | **`0.48 / 0.92 deg` / `-92.5%` thigh** | Latency/soak `2dcd20faa`: **`17.684 us/tick`**, `+0.01 MB` heap, **`536/536` JUnit** |

---

## 6. Brutally Honest Self-Critique - "Where to Attack `alpha/v1` (`2dcd20faa`)"

1. **Single-Rig Overfitting / Dev-Regression Bias:** Every capture in `sessions_highrate/` (`095834..072652`) comes from **one user (`1.76 m`), one room, one mounting style, and 9 factory/bench-calibrated `ICM-45686`s**, and parameters across `v5_optB_w45` and `v6_clean_final` were explicitly iterated against failures in `020547..072652`. We have **zero live captures** from another user or uncalibrated rig.
2. **6-Tracker & 7-Tracker Persistence / Runtime Bugs Found in Source Audit:**
   - **Verified bug at [OnlineStrapSelfID.kt:1283](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/OnlineStrapSelfID.kt#L1283):** `onAllGreenPersist` is gated on `hasWaist && hasLeftArm && hasRightArm`, and `IkHeadingConfigManager.isValidSavedStrapOffsets()` (`IkHeadingConfigManager.kt:84`) requires all `8` edges `0..7` (ignoring `E8 HIP->CHEST`). Thus **6-tracker and 7-tracker users can NEVER persist warm-start straps and NEVER enter `isLockedGreen()`**, re-running full Cholesky/Eigen math forever across sessions.
   - Furthermore, **`6`-tracker (`E8` direct `HIP->CHEST`) and `7`-tracker modes have ZERO live VR captures** - only JUnit parity/synthetic tests.
3. **`v6_clean_final` Constant Fragility & Uncalibrated Proportion Risk:**
   - `calChYaw = 0.0` + cervical `p_neck` shift rely on the user's `vrconfig.yml` `headShift` and `neckLength` (`14.27 / 7.95 cm` calibrated on Nikki vs SlimeVR defaults `10.0 / 10.0 cm`) AND an aligned chest-to-HMD reset posture. If a user skips Better AutoBone or wears an HMD loose/tilted, `p_neck` will retain residual tangential noise during turns while `calChYaw = 0` will no longer absorb a small `CHEST` mount misalignment.
   - The `k in {0, 2}` fusion boost (`effInfK = infK * 1.45`, `wAcc = 0.80 * ... / 450.0` at `AutoHeadingRecovery.kt:410-411`) was tuned directly on `072652` to let `SVF4` dominate `TinyOri` at moderate torso excitation. Is that principled asymmetry or an ad-hoc patch hiding that `TinyOri` vs `SVF4` weighting should depend on variance/innovation across all 9 trackers?
4. **`PAUSED_POSTURE` HOLD Hazard & Seated Accumulation:**
   - Copying `appliedYawDeg -> targetSafeDeg` on `PAUSED_POSTURE` solved crouch wipes (`9.3 -> 1.75 deg`) and zeroed false pull alerts, **at the cost of freezing whatever yaw happened to be active right before sitting** - if an erroneous spike or physical strap bump occurred before a 1-hour sit, it stays locked in for the entire sit. And because torso accel while seated is `0.02-0.07 m/s^2`, multi-hour seated drift still waits until upright walking resumes.
5. **Remaining `072652` Floor, `230708 rc=3` Target & Community Safety:**
   - On `072652`, `62m END MAE9` improved `-58%` (`12.30 -> 5.21 deg`), **but substantial residuals remain** on weaker/asymmetrical nodes (`R_UA: -17.4 vs -30.0 deg`, `L_UA: +7.7 vs +15.5 deg`, `L_SH: -17.1 vs -21.1 deg`, `R_TH: -12.5 vs -18.7 deg`, `HIP: -0.1 vs -6.6 deg`).
   - On continuous `stride=3` replay of `230708 rc=3` (`WST->CHS` broken), `maxTgt` reports `13.31 deg` (was `10.86 deg` at `0cf415590`), though `appMAE = 5.52 == ZERO` and synthetic `brokenEdgeLeak = 0.000 deg` - worth checking whether a brief frame burst triggered before reset 3.
   - `IkHeadingConfigManager.kt:20` defaults **`autoHeadingEnabled = true`** (no shadow-only default yet for non-dev users), and `.slimebin` v1 omits live `targetSafeDeg`/`appliedYawDeg`/`state`/`maskObs` fields, forcing offline re-simulation for forensics.
   - Untouched stock `LegTweaks` (`STANDING_CUTOFF_VERTICAL=0.65`, `kneeTrackerAnkleAveraging=0.85`, straight chest FK) still causes **seated knee overshoot** (`83.12%` active during chair sitting in Session 10).

---

## 7. Proposed Overnight `etalon/` Labeled Regression Suite & Verification Map

### 7.1 Proposed `etalon/` Design (For Critique Before Implementation)
We intend to freeze an immutable golden benchmark under `etalon/`:
- **`etalon/events.csv` (Labeled Intervals & Resets across `~6.22 hr` + New Captures):**
  - Columns: `session, split (dev_reg | blind_heldout), t_start_s, t_end_s, rc, event_type, expected_behavior, max_pull_deg, min_rec_frac, true_reset_deltas_ref, rig_profile, notes`.
  - Required categories: `upright_walk`, `upright_sideways_look`, `quiet_stand_duckfoot`, `chair_sit`, `crossed_leg_sit`, `recline_lie`, `kneel`, `short_crouch (<60 s)`, `long_sit_to_stand (>75 s)`, `deep_bend_straight`, `standing_knee_raise`, `hmd_on_table`, `wifi_stall (>50 ms age)`, `hmd_freeze_snap`, `playspace_recenter`, `strap_poke_wiggle`, `strap_actual_move`, `mount_cal_squat_3d_circles`.
- **Automated Anomaly Scanner (`tools/scan_etalon.py`):**
  - Runs headless compiled Kotlin `2dcd20faa` logic (`strict stride=1` for edge triggers + continuous full-session replay, NEVER isolated slices alone) and checks:
    1. **Safety (`0.05 deg` hold-pull cliff):** zero non-HOLD target changes during `chair_sit`, `recline_lie`, `kneel`, `hmd_on_table`, `wifi_stall`, `quiet_stand_duckfoot`, `upright_sideways_look`.
    2. **Pause Hold Fidelity:** `max|targetSafeDeg - appliedYawDeg| <= 0.05 deg` across `short_crouch` and `PAUSED_POSTURE` spans (no bleed-to-zero).
    3. **Post-Sit Wakeup & Accuracy:** post-sit `wakeDt <= 10.0 s`, `MAE9` improves strictly vs `ZERO` on every `>= 10 deg` drifted walk segment, `0.0%` harm `> 1.5 deg` above manual reset noise on clean segments.
    4. **Strap & Mount Resilience:** `025130` poke windows stay `G1=false` and within `< 3 cm` of `Seg 0`; moved-strap injection drops **only** the moved edge; unchanged replay keeps **`8/8 GREEN`** with zero `uHat` flash.
    5. **Strict Blind Protocol:** freeze weights & constants **before** collecting 2-3 new unseen sessions (including 6-tracker, uncalibrated proportions, loose straps, noisy IMU rig) placed strictly into `split = blind_heldout`.

### 7.2 Quick Read-Only File Verification Map
- **Story & Lessons:** [DEVELOPMENT_STORY.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/DEVELOPMENT_STORY.md) | [LESSONS_LEARNED.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/LESSONS_LEARNED.md) | [progress.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/progress.md)
- **Round #1 & Phase 10 Verification Reports:** [EXTERNAL_REVIEW_HANDOFF_20261124.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/results/EXTERNAL_REVIEW_HANDOFF_20261124.md) | [independent_review_verification_20261124.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/results/independent_review_verification_20261124.md) | [alpha_v1_verification_report.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/results/alpha_v1_verification_report.md) | [hmd_zupt_heading_study.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/results/hmd_zupt_heading_study.md) | [continuous_strap_residual_study.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/results/continuous_strap_residual_study.md) | [autoheading_50m_fix_study.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/results/autoheading_50m_fix_study.md) | [autoheading_62m_fix_study.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/results/autoheading_62m_fix_study.md) | [cmu_retrain_verdict.json](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/results/cmu_retrain_verdict.json)
- **Core Kotlin Modules (`SlimeVR-Server` @ `2dcd20faa`):** [AutoHeadingRecovery.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/AutoHeadingRecovery.kt) | [OnlineStrapSelfID.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/OnlineStrapSelfID.kt) | [AnalyticalSmoothSpine.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/AnalyticalSmoothSpine.kt) | [HmdRecenterGuard.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/HmdRecenterGuard.kt) | [IkHeadingManager.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/IkHeadingManager.kt) | [ContinuousMountingCalibrator.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/ContinuousMountingCalibrator.kt) | [PhysicsProportionsCalibrator.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/PhysicsProportionsCalibrator.kt) | [HumanSkeleton.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/skeleton/HumanSkeleton.kt) | [LegTweaks.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/skeleton/LegTweaks.kt)
- **Key Unit Suites (`536/536` PASS):** [AlphaFinalPolishTest.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/test/java/dev/slimevr/unit/AlphaFinalPolishTest.kt) | [Session020547BugfixTest.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/test/java/dev/slimevr/unit/Session020547BugfixTest.kt) | [OnlineStrapSelfIdTest.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/test/java/dev/slimevr/unit/OnlineStrapSelfIdTest.kt) | [Session10HardeningTest.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/test/java/dev/slimevr/unit/Session10HardeningTest.kt) | [PerformanceAndLeakSoakTest.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/test/java/dev/slimevr/unit/PerformanceAndLeakSoakTest.kt)
