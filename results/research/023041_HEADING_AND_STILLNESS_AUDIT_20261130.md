# Capture #28 (`023041`) Heading, Standing-Sway & Stillness ZARU Audit (`alpha/v1 @ 86f57c0e3`)

- **Date:** `2026-11-30 CET`
- **Scope:** Full observability and drift dissection of Capture #28 (`rec_2026-11-30_023041`, `44.66 min`, `430,327` frames), Shot-1 -> Shot-4 online `AutoHeadingRecovery.kt` promotion (`SlimeVR-Server alpha/v1 @ 86f57c0e3`), Offline Reference yaw-reset continuity prototype findings, active-wear floor-grounded shin ZARU feasibility probe, and promoted replay/equalization tooling in `tools/`.
- **Baselines & Repos:** Evaluated against frozen `27`-capture `alpha/v1` baseline (`c99685053`, `etalon/baseline_shark_v1.json`) plus Capture #28 (`rec_2026-11-30_023041`). All code changes landed locally on `SlimeVR-Server` branch `alpha/v1 @ 86f57c0e3` (`AutoHeadingRecovery.kt` and `AutoHeadingRecoveryTest.kt` only).

---

## Executive Summary

| Workstream | Target / Scope | Verdict | Decisive Empirical Outcome |
|---|---|---|---|
| **1. Capture #28 (`023041`) Audit** | `44.66 min` (`430,327` frames), Reset #1 & #2, `1141.24 s` knee peak, `1500..1715 s` standing sway | **DIAGNOSED** | Confirmed replay fidelity (`+17.3 cm` replay vs `+17.4 cm` live VR `.slimebin post_pos` at `1141.24 s`, `+22.4 deg` `L_TH`) and isolated 3 standing-sway failure mechanisms across `1500..1715 s` with `0%` body/leg online mounting, pre-saved proportions, and `4.9-5.7%` torso straps. |
| **2. Shot-1 -> Shot-4 Online `AutoHeadingRecovery`** | `SlimeVR-Server alpha/v1 @ 86f57c0e3` | **PROMOTED** | Body-local thigh sagittal `eFwd` shin gate `[0.10..0.26]`, `strapAllGreen` pre-cal protection, `0.80 -> 1.0` `svfConf` + `CHEST` oppose-guard + gaze-immune `svfClearedZero`, unconditional `holdFloor = 0.35` & `3.0 deg` deadzone, `24 KB` 2-thigh buffer optimization. Passed `698/698` JUnit, `29.54 us/tick` active-reset soak (`0.00 MB`, `0.000000 mm`), `27/27` CMU SIL, Spark 27-rec diff (`55 IMPROVED / 245 UNCHANGED / 29 TRADE-OFF / 55 REGRESSED`), and cut `023041` full `CHEST` error `19.27 -> 10.86 deg`. |
| **3. Offline Ref Yaw-Reset Continuity Prototype** | `CHEST` `1.5 deg` `anchor_start` ramp vs `cal_debias`; `R_SH` local swing axis | **DEFERRED (REF UNTOUCHED)** | World-yaw-invariant local swing-axis check verified a `+20.5 deg` static `R_SH` shin mounting twist. Official `offline_pose_reconstructor.py` remains untouched until static mounting twist and world yaw are decoupled in the same gauge. |
| **4. Active-Wear Grounded-Shin ZARU Probe** | `023041` Quiet Stand (`1257..1408 s`), Kneel #1 (`1993..2111 s`), Kneel #2 (`2287..2406 s`) | **NO-GO** | True `0.1..0.4 deg/10s` gyro drift is buried `8-50x` under real knee shuffles (`~6 deg`, `1..15 deg/10s`) and `~90 deg` in-place pivots; sway-tolerant ZARU worsened `R_SH` `-114..-144%` on Kneel #1 and apparent `R_SH` drift flipped sign (`+3.7 -> -3.1 deg`) between Kneel #1 and Kneel #2. |
| **5. Replay & Equalization Tooling** | `tools/` permanent suite | **PROMOTED** | Promoted `RefSeededReplayRunner.java`, `plot_ref_seeded_divergence.py`, `shark_replay_viewer.{py,html}`, and `Launch_SHARK_Replay_Viewer.cmd`, fully independent of retained scratch files. |

---

## 1. Capture #28 (`rec_2026-11-30_023041`) Observability & Standing-Sway Audit

### 1.1 Session Observability Profile (Verified Facts)

- **Recording:** `rec_2026-11-30_023041` (`44.66 min`, `430,327` frames, `9T` + HMD, two manual yaw resets checked at Reset #1 and Reset #2).
- **Kinematic Observability Split:**
  - **Heading recovery bouts:** Active walking and stepping bouts provided valid multi-edge acceleration observability for online `AutoHeadingRecovery`.
  - **Online mounting (`OnlineMountingEstimator`):** `0%` body/leg mounting convergence across the session (everyday standing/conversational wear lacked the sustained indoor straight-walk and full-torso bend excitation required to commit online mounting updates).
  - **Proportions:** Session ran on pre-saved proportions from prior calibration.
  - **Torso strap adaptation (`OnlineTrackerPositionEstimator`):** Torso straps exhibited `4.9-5.7%` coverage/activity across the session.
  - **Reset #1 and Reset #2 checks:** Both manual yaw resets aligned tracker yaw cleanly at reset time, confirming that subsequent drift grew organically from post-reset heading estimation and sensor bias rather than reset corruption.

### 1.2 Left-Knee Peak Sideways Drift Cross-Check (`1141.24 s`)

- **Verified peak:** At `t = 1141.24 s`, the left knee exhibited peak lateral (sideways) displacement of **`+17.3 cm`** in replay, driven by **`+22.4 deg`** of `L_TH` heading error.
- **Live VR telemetry parity:** Direct comparison against the live VR `.slimebin` recorded `post_pos` stream measured **`+17.4 cm`** lateral knee displacement at the same instant (`0.1 cm` agreement), confirming that offline replay reproduces the exact live in-headset skeleton drift observed by the wearer.

### 1.3 Standing-Sway Diagnosis (`1500..1715 s`): Three Root Causes

Inspecting the `1500..1715 s` standing-sway segment with Reference-Seeded Equalization (starting online state equalized to the offline reference so post-`1500 s` online divergence is isolated from earlier history) identified three concrete root causes in `AutoHeadingRecovery.kt`:

1. **Planted-foot lateral sway poisoning shin SVF4 (`L_TH->L_SH`, `R_TH->R_SH`):** During standing conversational sway with feet planted on the floor, knees translate primarily side-to-side along the parent thigh's coronal axis rather than swinging forward/back along the sagittal axis. Without directional conditioning, that lateral knee acceleration accumulated spurious SVF4 edge information and pulled shin heading off-axis. (Earlier testing of 2D circular isotropy as a fix starved genuine straight walking and caused a `+13.8 deg` regression on `234658`, confirming that gating must distinguish body-local sagittal swing from coronal sway rather than demanding isotropic 2D excitation.)
2. **Weak/zero `TinyOri` tempering and micro-ramp sag under locked straps:** Even when `OnlineTrackerPositionEstimator` had locked straps (`strapAllGreen == true`), weak or near-zero `TinyOri` estimates could still temper strong SVF4 solutions back toward zero (`temperingTowardZero`, unattenuated `oriRoomW`/`oriRelW`), while small outputs near the low end of the soft-ramp curve sagged held heading instead of holding cleanly.
3. **`CHEST` unopposed fallback, sideways-gaze sensitivity, and stalled recovery:** On `CHEST`, uncorroborated `roomUncorr` / `oriZeroFirm` fallbacks lacked a moderate-SVF4 opposition guard (`nodeEdgeInfo >= 60.0`, `> 8.0 deg`) and could fire during sustained sideways head glances (`sidewaysGazeActive`), while `CHEST` recovery stalled when strong SVF4 disagreed with a near-zero or weak same-sign `TinyOri` estimate.

---

## 2. Shot-1 -> Shot-4 Online `AutoHeadingRecovery.kt` Promotion (`alpha/v1 @ 86f57c0e3`)

Four iterative refinement passes (Shot-1 through Shot-4) resolved the `023041` standing-sway failure modes while protecting pre-calibration startups, straight walking, sideways gaze, and `200 Hz` real-time CPU/memory budgets. The finalized changes landed cleanly in `SlimeVR-Server` local commit `86f57c0e3` (`AutoHeadingRecovery.kt` and `AutoHeadingRecoveryTest.kt` only).

### 2.1 Promoted Algorithmic Fixes

1. **Body-local parent-thigh sagittal `eFwd` shin gate (`[0.10..0.26]`):**
   - In `computeRawEdgeYaws`, Huber-weighted midpoint knee accelerations on shin edges (`L_TH->L_SH` and `R_TH->R_SH`, `ed.index in 4..5`) are projected onto each parent thigh's horizontal sagittal forward unit vector `(fx, fz)` (derived from `rAdjLatest`) and orthogonal lateral vector `(-fz, fx)`.
   - The sagittal energy fraction `eFwd = S_zz / (S_xx + S_zz)` (`sFwd / (sFwd + sLat)`) passes through a cubic smoothstep `condFwd` over `[0.10, 0.26]` (`tFwd = ((eFwd - 0.10) / 0.16).coerceIn(0.0, 1.0)`, midpoint `eFwd = 0.18 -> condFwd = 0.50`) and multiplies shin SVF4 edge information (`effInf *= condFwd`).
   - Straight walking and stepping maintain high sagittal share (`condFwd = 1.0`), whereas planted-foot lateral sway drops below `0.10` (`condFwd = 0.0`) without touching non-shin edges (`HIP->L_TH`, `HIP->R_TH`, torso, arms).
2. **`24 KB` 2-thigh buffer optimization (`ringFwd25` / `wsFwd25`):**
   - Instead of storing 9-tracker orientation/forward vectors (`108 KB` per buffer, `9` `sqrt` calls per `25 Hz` tick), `ringFwd25` and `wsFwd25` store only the 2 parent thigh horizontal forward vectors (`RING_25HZ_CAP * 4` doubles = `24,000 B`, `2` `sqrt` calls per tick, zero allocations).
   - Preserves bit-exact `0.000000 deg` replay parity (`bin_exact = True` on `105837` and `023041 Eq 1500`) while keeping active-reset soak strictly below `30.0 us/tick`.
3. **`strapAllGreen` pre-calibration protection:**
   - Passes `strapAllGreen = trackerPositionEstimator.isAllGreen()` into `fuseSvf4AndTinyOri` / `fuseUnifiedFactorGraph`.
   - When `strapAllGreen == true` (and `!sidewaysGazeActive` and `agreeDeg < 30.0 deg`), blocks `TinyOri` `temperingTowardZero` above `svfStrongConf >= 0.50`, attenuates `oriRoomW` (`1 - 0.75 * svfStrongConf` for `k <= 4`; `chTargetRatioW` `1 - 0.70 * svfStrongConf[CHEST]`) and `oriRelW` (`1 - 0.70 * pairStrong` for `j <= 4`), and enables high-confidence `rampConf` / `targetYaw` blending.
   - When `strapAllGreen == false` (pre-calibration / unconverged straps), preserves conservative `TinyOri` tempering and standard ramp behavior on `HIP`, `WAIST`, and thighs.
4. **`0.80 -> 1.0` `svfConf` authority + `CHEST` oppose-guard + gaze-immune `svfClearedZero`:**
   - Across Shot-1 -> Shot-4, `svfConf` reaches full `1.0` weight (up from `0.80` intermediate damping) once edge info saturates above `MIN_EDGE_INFO = 180.0`, while `CHEST` gains explicit opposition checks (`nodeEdgeInfo[CHEST] >= 60.0` with `> 8.0 deg` disagreement in `directSvfOppose`, `chestZfOppose`, and `chestCandOppose`) and blocks `roomUncorr` `CHEST` fallback during `sidewaysGazeActive`.
   - Adds a dedicated `CHEST` recovery branch when `TinyOri` is near-zero or weak same-sign (`!sidewaysGazeActive`, `!pullingTowardZero`, `strongK >= 0.60`, `nodeTestInfo >= 650.0`, `|svfYawDeg| >= 5.5 deg`, `agreeDeg < 30.0 deg`).
   - Keeps `svfClearedZero` (`strongK >= 0.35`, `|svfYawDeg| <= 2.5 deg` or sign-flip `<= 3.2 deg`) gaze-immune so strong SVF4 confirming zero heading still unwinds held `CHEST` yaw cleanly to `0.0 deg` even during a sideways head glance.
5. **Unconditional `holdFloor = 0.35` and `3.0 deg` high-confidence deadzone:**
   - `softRampHighConfDeg` applies a `3.0..6.0 deg` smoothstep whose `3.0 deg` deadzone strictly encloses the `2.5 deg` `svfClearedZero` clear band (so `2.4 deg` clears cleanly to `0.0` while `2.8 deg` outside the clear band preserves `holdYaw`).
   - Applies `holdFloor = 0.35` unconditionally in both `rampOrHold` and the `sameSign` branch, eliminating micro-ramp sag below `0.35 deg` whenever `!svfClearedZero`.

### 2.2 Verified Release Gates (`SlimeVR-Server alpha/v1 @ 86f57c0e3`)

| Gate | Scope | Verified Result |
|---|---|---|
| **Gradle + JUnit** | `spotlessCheck :server:core:test :server:desktop:test :server:desktop:shadowJar --rerun-tasks --no-daemon --max-workers=1` | **`698/698` PASS** (`689` `:server:core` across `30` suites + `9` `:server:desktop` across `2` suites, `+4` new regression tests in `AutoHeadingRecoveryTest.kt`, `0` fail/skip, `0` non-ASCII). |
| **50k Tick Soak** | `PerformanceAndLeakSoakTest` | `25.414 us/tick` steady (`DisabledShortCircuit = 0.045 us/tick`); **`29.54 us/tick`** (`29.539 us/tick`, `p95 = 37.000 us`, `p99 = 57.400 us`) active-reset soak; **`0.00 MB` heap delta**; **`0.000000 mm` max bone stretch**. |
| **`120 Hz` CMU SIL** | `tools/run_cmu_sil_check.py --full` | **`27/27` PASS** (`100.00%` exact passthrough, `0.000 deg` RMSE, `0.000 ms` lag, `0.000 mm` stretch). |
| **Spark `27`-Capture 11-KPI Diff** | Full `27`-rec corpus (`9.81 hr`, `5,561,887` frames, bit-exact to `86f57c0e3` vs `c99685053`) | **`55 IMPROVED / 245 UNCHANGED / 29 TRADE-OFF / 55 REGRESSED`**. Audit verified `23/55` regressed rows were `120851` `CHEST`-recovery unmasking and `230708` benign upstream `Constraint.kt` `180 deg` wrap. |
| **Capture #28 (`023041`) Full Replay** | Full `44.66 min` (`430,327` frames) | Full-session `CHEST` error improved **`19.27 -> 10.86 deg`**. |
| **Staged Release Artifacts** | `dist/slimevr.jar` & Windows/Linux portables (`86f57c0e`) | `dist/slimevr.jar` `28,717,248 B` (`SHA-256 A524F0AD...19DFC37`), Windows ZIP `49,289,874 B` (`47.01 MiB`), Linux x64 tarball `164,260,474 B` (`156.65 MiB`). |

---

## 3. Offline Reference Yaw-Reset Continuity Prototype Findings

To investigate whether yaw-reset transitions in `tools/offline_pose_reconstructor.py` introduce step discontinuities when comparing live tracking against offline reference `.ref.npz` trajectories, an isolated offline prototype tested boundary continuity handling:

- **Prototype Comparison (`CHEST` boundary ramp vs `cal_debias`):** Evaluated a `1.5 deg` `anchor_start` boundary ramp on `CHEST` against `cal_debias` across reset boundaries. While ramping reduces apparent boundary steps locally, altering reset anchors without separating static mounting twist shifts errors into the adjacent segment rather than eliminating gauge ambiguity.
- **Verified Static `R_SH` Mounting Twist (`+20.5 deg`):** A **world-yaw-invariant local swing-axis** check (computing the knee flexion/extension swing plane strictly in local sensor coordinates, independent of world yaw resets or world heading gauge) independently verified a **`+20.5 deg` static mounting twist on `R_SH`** in Capture #28.
- **Basis & Separation of Fact vs Hypothesis:**
  - *Verified fact:* The `+20.5 deg` static `R_SH` twist exists in world-yaw-invariant local kinematics and is not an artifact of world yaw reset alignment.
  - *Open engineering question (hypothesis for future reference v3):* Cleanly removing reset-boundary steps without absorbing static mounting twists requires decoupling static mounting offsets and time-varying world yaw drift inside the same gauge formulation.
- **Decision:** **Leave the official `tools/offline_pose_reconstructor.py` reference completely untouched.** Do not patch boundary ramps into the production reference generator until mounting twist and world yaw are decoupled in one unified gauge.

---

## 4. Active-Wear Stillness / Kneeling / Grounded-Shin ZARU Probe (`023041`) - `NO-GO`

### 4.1 Motivation & Test Segments

When standing still in conversation or kneeling with shins resting on the floor, lower legs appear visually stationary, motivating a test of whether single-bout floor-grounded shin Zero-Angular-Rate Updates (ZARU) can estimate and cancel slow IMU yaw drift on `023041`. Three real-wear segments were audited:

| Segment | Time Window (`s`) | Duration (`s`) | Posture / Activity |
|---|---|---|---|
| **Quiet Stand** | `1257..1408 s` | `151 s` | Conversational standing with weight shifts |
| **Kneel #1** | `1993..2111 s` | `118 s` | Floor-grounded kneeling bout #1 |
| **Kneel #2** | `2287..2406 s` | `119 s` | Floor-grounded kneeling bout #2 |

### 4.2 Verified Physical SNR Limit & Failure Evidence

1. **8x-50x Signal-to-Noise Inversion:** True single-bout IMU yaw drift over `10 s` is **`0.1..0.4 deg/10s`**. Across talking-stand and floor-grounded kneeling, real voluntary and micro-postural lower-leg movements - knee shuffles (`~6 deg`, `1..15 deg/10s`) and in-place kneeling pivots (`~90 deg`) - exceed the target drift rate by **`8-50x`**.
2. **Sway-Tolerant ZARU Catastrophic Over-Pull on Kneel #1:** Relaxing ZARU gating enough to admit real-wear kneeling frames caused real knee shuffles to alias directly into bias estimates, **worsening `R_SH` yaw error by `-114..-144%`** on Kneel #1.
3. **Non-Stationary Sign Flip Across Consecutive Kneels:** Apparent `R_SH` drift measured across floor-grounded windows **flipped sign from `+3.7 deg` (Kneel #1) to `-3.1 deg` (Kneel #2)**, confirming that single-bout grounded shin angular displacement is dominated by posture/contact motion rather than a stable extractable gyro bias.

### 4.3 Verdict

- **Confirmed `NO-GO`** for active-wear single-bout stillness / floor-grounded shin ZARU.
- *Scope distinction:* This verdict applies specifically to single-bout grounded shin ZARU during active wear (talking-stand and kneeling). It does **not** contradict `SeatedLyingDriftEstimator.kt`, which operates on torso/body `3D` PCB bias accumulated across multi-minute `5 s` breath-averaged blocks (`blk5`) guarded by a `2048`-pt STFT slow-turn veto and `3600 s` RLS memory.

---

## 5. Permanent Replay & Equalization Tooling Promoted to `tools/`

To make future heading/drift audits reproducible without ad-hoc scratch scripts or heavy Gradle rebuilds, five tools were finalized and promoted permanently under `Inverse Kinematic Heading Recovery/tools/`:

1. **`tools/RefSeededReplayRunner.java` (`916` L):** Zero-Gradle Java replay harness against `dist/slimevr.jar` that initializes live `AutoHeadingRecovery` and skeleton state from an offline `.ref.npz` seed JSON at any frame and writes `SLIMELV2` live pose output.
2. **`tools/plot_ref_seeded_divergence.py` (`601` L):** CLI driver that extracts a reference seed at `reset1`, `reset2`, or an arbitrary timestamp `t_s`, compiles/runs `RefSeededReplayRunner.java`, and renders post-equalization online-vs-reference divergence plots and metrics.
3. **`tools/shark_replay_viewer.py` (`1409` L), `tools/shark_replay_viewer.html` (`2930` L), and `tools/Launch_SHARK_Replay_Viewer.cmd` (`53` L):** Self-contained local interactive 3D/2D skeleton viewer, stacked jet-heatmap inspector, timestamp annotator, and one-click Reference-Seeded Equalization server with clean process-tree shutdown.

### Scratch-Directory Independence Audit

- All five promoted tools have **zero hard dependencies on pre-existing scratch files**:
  - `RefSeededReplayRunner.java`, `shark_replay_viewer.html`, and `Launch_SHARK_Replay_Viewer.cmd` contain no scratch path references at all.
  - `plot_ref_seeded_divergence.py` and `shark_replay_viewer.py` create fresh runtime cache directories on demand (`mkdir(parents=True, exist_ok=True)`), recompile `.class` runners automatically if absent, gracefully prompt/trigger `offline_pose_reconstructor.py` ("Resimulate Ref") if a cached `.ref.npz` does not exist, and fall back cleanly to running `EtalonReplayRunner.java` if no cached live replay dump is present.
  - Removing disposable scratch directories never breaks execution of any permanent tool; it only clears optional runtime caches (and cached viewer notes) that regenerate cleanly on demand.
