# Live Per-Arm 6-DoF VR Controller Circular-HMM Heading Recovery (`SlimeVR-Server alpha/v1 @ 2e5b10da0` + `ref_v3_1`)

**Date:** `2026-12-02 CET` | **Server Release:** `SlimeVR-Server alpha/v1 @ 2e5b10da0` (`2e5b10da04da9df6ed9d802ff81b634f05d27406`, `11` files `+5,511/-1,265` atop `1bf8bc88f`) | **Reference Engine:** `REF_ALGO_VERSION = "ref_v3_1"` (`b3afdd300501`)

---

## Executive Summary

Following the Phase 33 offline `ref_v3_1` circular-HMM arm closure breakthrough, Phase 35 promotes **live per-arm 6-DoF VR controller circular-HMM heading recovery** directly into `BackgroundReferenceEstimator` and `AutoHeadingRecovery`, paired with an 8-layer defensive guard stack (`G1..G8`), an unobserved/diverged-`CHEST` gate, strict `0/1/2` x `0/1/2` per-arm independence, HotSpot C2 `< 8,000 B` bytecode hygiene, and production-parity controller fallback wiring in `SHARK` replay runners.

Across the full **`28/28` (`10.5545 hr` / `5,992,214`-frame)** DGX Spark 11-KPI gate against `1bf8bc88f`, `2e5b10da0` achieves **`63 IMPROVED / 260 UNCHANGED / 35 TRADE-OFF / 26 REGRESSED`** with **`0` genuine physical regressions**:
- Global yaw lock coverage (`r_lock_yaw`) climbs **`32.61 -> 42.83%`** (`+10.22 pp`).
- `target_zero_bleed` collapses **`-92.8%`** (`40,160 -> 2,910` frames, with **`0 / 0`** `L_UA / R_UA` bleed frames).
- End-effector position accuracy (`E_end_xyz p95`) drops **`32.41 -> 25.73 cm`** (`-6.68 cm`).
- Unexplained causal yaw anomalies drop **`1,573 -> 1,220` (`-353`)**, while `KPI-7` sit/lie `hold_*` stays **`100% UNCHANGED`**.
- Flagship Equalize windows on `023041` collapse from **`+20.24 / -7.75 deg`** (W1) and **`+16.91 / -6.81 deg`** (W2) down to **`0.370 / 0.441 deg`** (W1) and **`1.448 / 0.258 deg`** (W2).
- Flat-load budgets improve simultaneously: lazy `Arena` shrinks **`-380 B`** to **`6,800,029 B`** (`total = 6,813,547 B` = **`6.4979 MiB <= 6.50 MiB`**), `0 B/tick` ingest (`0.73-0.83 us/tick`), `0 B/slice` solve, warmed `maxSlice = 0.387-0.404 ms <= 0.50 ms`, standalone 50k soak **`17.615 us/tick`** steady / **`24.203 us/tick`** active-reset, and **`777/777`** JUnit PASS (`Model: "pro"` PR **`APPROVE`**).

---

## 1. Forensic Root Causes

### 1.1 `023041` Equalize W1/W2 Live Arm Divergence
Replay-viewer equalization on `rec_2026-11-30_023041.slimebin` exposed large sustained upper-arm errors during ordinary walking windows (`W1`: `L_UA +20.24 deg / R_UA -7.75 deg`; `W2`: `L_UA +16.91 deg / R_UA -6.81 deg`) even when initialized identically to `ref_v3_1` at `t_0`. Forensic tracing in `AutoHeadingRecovery.kt` isolated four compounding defects:
1. **`armWalkReleaseZero` zero-bleed bleedout:** An obsolete arm guard (`k >= 7 && svfBandOk && !isPostSitRescue[k] && abs(oriYawDeg[k]) <= 3.2`) forced `holdYaw = 0.0` during walking whenever `TinyOri` hovered near zero, dumping held arm corrections directly to zero and driving corpus-wide arm `target_zero_bleed`.
2. **`!oriAgrees` suppression & online fighting:** Because open-chain upper arms carry weak `SVF4` observability and high posture ambiguity in `TinyOri`, `!oriAgrees[7..8]` either blocked valid recovery or allowed noisy online arm targets to fight background posteriors (`bgLiveDiag[7,8] > 0` shrunk/pumped controller-anchored posteriors during walking).
3. **Forced zero-lock on unexcited `calEdgeYaw[6,7]`:** After `CAL_WINDOW_MAX_S`, unexcited shoulder edges `E6/E7` had `calEdgeYaw[6,7]` force-locked to `0.0`, injecting `~13-22 deg` of raw uncalibrated scapula/protraction bias directly into online arm graph edges.
4. **Missing live 6-DoF VR controller arm closure:** Unlike offline `ref_v3_1`, live `BackgroundReferenceEstimator` did not consume 6-DoF controller/hand positions for forearm-sphere circular-HMM closure.

### 1.2 `004611` 6.1-Minute Bit-Identical Quest Pro Optical Freeze
Auditing `rec_2026-11-29_004611.slimebin` uncovered a severe real-world Quest Pro optical tracking failure mode:
- For **6.1 continuous minutes (`58,921` frames)**, the headset continued transmitting **bit-identical** controller world coordinates (`dp == 0.0` across all 3 axes) while refreshing packet arrival timestamps with **`age <= 7 ms`**.
- Because packet age stayed fresh (`<= 7 ms`), standard `MAX_AGE_MS` timestamp staleness checks were completely blind to the freeze.
- When optical tracking eventually re-acquired the controller, the reported hand coordinate snapped **`~100 cm`** in a single step, creating a violent impulse that would ring any unguarded zero-phase filter.

### 1.3 `103616` Mid-Window Hand-to-Controller Switch (`145.34 s`)
In `rec_2026-11-26_103616.slimebin`, the wearer transitioned mid-window at **`145.34 s`** from optical hand tracking (`d_grip ~ 1.5 cm` past the wrist) to gripping physical Quest Pro controllers (`d_grip ~ 9.5 cm`), inducing a **`> 5 cm`** step change in effective elbow-to-tracked-point radius `d_eff` inside a single `300 s` smoother window. A single fixed per-window `d_eff` fit degrades post-switch bins unless a mid-window mode switch is detected and re-solved.

### 1.4 Replay Runner Controller-Presence Parity
In production SlimeVR, SteamVR/Quest Pro controllers can stream 6-DoF positions into the server even when unassigned to `LEFT_HAND`/`RIGHT_HAND` body roles (`meta.json` `connected: false`), where `HighRateRecorder.resolveControllerTracker(...)` discovers them via fallback tracker lists without attaching them to `HumanSkeleton`. Prior replay runners skipped instantiating controllers whenever `meta.connected == false`, hiding valid `.slimebin` controller frames (bits `13`/`14`) from `BackgroundReferenceEstimator`. Prescanning `.slimebin` frame flags and routing unassigned live controllers through `HighRateRecorder.setFallbackTrackersOverride(unassignedHands)` in both `EtalonReplayRunner.java` and `RefSeededReplayRunner.java` restores exact production parity while leaving `skeleton.leftHandTracker`/`rightHandTracker`, `TinyOri` slots `0..6`, and HMD arm mode untouched.

---

## 2. Pythagorean 3D Grip-to-Palm Invariance Proof (`NO-GO` on Wrist-Twist Calibration)

A natural question before shipping scalar `d_eff` arm closure was whether forearm pronation/supination (wrist twist `gamma`) shifts the 3D controller grip point enough to require online 3D grip-vector calibration.

### 2.1 Exact Geometric Proof
Model the forearm rigid body from the elbow joint `p_elbow` along unit forearm axis `e_ax` (length `L_la`) with an arbitrary rigid controller grip offset decomposed into an axial component `r_ax` parallel to `e_ax` and a radial component `r_rad` perpendicular to `e_ax` in the pronation/supination plane. Under pure forearm axial twist by arbitrary angle `gamma`:
- `p_ctrl(gamma) - p_elbow = (L_la + r_ax) * e_ax + r_rad * (cos(gamma) * u_perp + sin(gamma) * v_perp)`
- Because `e_ax`, `u_perp`, and `v_perp` form an orthonormal triad, the Euclidean elbow-to-controller distance is strictly invariant to `gamma`:
  `||p_ctrl(gamma) - p_elbow|| = sqrt((L_la + r_ax)^2 + r_rad^2) = d_eff` (independent of `gamma`).

### 2.2 Empirical Verification & Decision
Direct empirical measurement across real wrist-pronation/supination motions confirmed:
- Left arm distance RMS variation across full wrist twist: **`0.64 mm`**.
- Right arm distance RMS variation across full wrist twist: **`0.26 mm`**.
- Anatomical shoulder-protraction / clavicle translation floor: **`30-60 mm` (`3-6 cm`)** (`50-200x` larger than any residual non-rigidity).

**Decision: `NO-GO` on wrist-twist / 3D grip-offset calibration.** Estimating a single continuous scalar `d_eff` per arm in `[max(0.05, L_la - 0.06), L_la + 0.145]` is geometrically exact under pronation/supination, zero-risk against overfitting, and keeps the state space compact and well-conditioned.

---

## 3. Live `ref_v3_1` Architecture, `G1..G8` Guard Stack & Fusion Design

### 3.1 `BackgroundReferenceEstimator` Circular-HMM Solver (`BackgroundReferenceEstimator.kt`)
- **Core Methods:** `runArmControllerHmmV31` (`L4362`, `7,410 B`), `evalArmBinLogLik` (`L5312`, `4,492 B`), and `convolveArmLog7Tap` (`L5993`) run inside the existing `CooperativePacer` (`0.35 ms / 12 ms`) worker loop.
- **Discretization & Physics:** `ARM_HMM_K = 180` cells (`2.0 deg/cell` on `S^1`), `8.0 s` time bins (`ARM_HMM_MAX_BINS = 46` across the `300 s` window), Cauchy-robust forearm-sphere log-likelihood (`delta = 0.055 m`, `sigma_geom = 0.040 m`, `tau_corr = 8.0 s`), physical arm random-walk drift `q_arm = 0.30 deg/sqrt(s)` via zero-alloc 7-tap banded log-space convolution, exact pure-yaw `Delta_hw` reset continuity (`sigma_cont = 0.50 deg`, slip mixture `p_slip = 0.005`, `sigma_slip = 45 deg`), and an exiting-window circular prior `logPExitArm` (`2 * 180` doubles).
- **Arena & Flat-Load Footprint:** All HMM scratch buffers live inside the pre-allocated lazy `Arena` (`6,800,029 B` Arena / `6,813,547 B` total = **`6.4979 MiB <= 6.50 MiB`**, a **`-380 B`** net shrink vs `1bf8bc88f`), preserving **`0 B/tick`** ingest (`0.73-0.83 us/tick`), **`0 B/slice`** solve (`ThreadMXBean`), and warmed `maxSlice = 0.387-0.404 ms <= 0.50 ms`.

### 3.2 8-Layer Defensive Guard Stack (`G1..G8`) + Unobserved-`CHEST` Gate
| Layer | Location | Mechanism & Threat Neutralized |
|---|---|---|
| **`G1`** | `L1815` | Per-hand `50 Hz` bit-identical optical freeze detector (`0 B/tick`): latches frozen on exact zero coordinate delta independent of packet age, defeating `004611` (`58,921` frames, `age <= 7 ms`) with `0.00 deg` pull. |
| **`G2`** | `L4580` | Per-segment pre-ZP despike (`> 4.5 m/s` hand velocity), `+-18`-frame transition padding around drops/freezes, and `>= 25`-sample clean sub-segment `4 Hz` zero-phase filtering: eliminates ringing from `100 cm` snap-backs. |
| **`G3`** | `L5479` | Per-frame physical geometry gate: arm reach (`d_reach` margin `0.03 m`), bent elbow (`>= 40 deg`), upper-arm tilt (`>= 22 deg`), elbow-arc span `>= 0.08 m`, and real circle-sphere intersection. |
| **`G4`** | `L5343/L5393` | Desk-rest & stomach-rest rejection (`std(p_hand_world) >= 0.04 m` and `std(p_hand - p_neck) >= 0.04 m`) plus sub-mm static-lock veto (`maxSpread < 2 mm` over `>= 1.5 s` while `deltaAng(UA) > 10 deg` or `disp(HMD) > 3 cm`). |
| **`G5`** | `L5572/L5435` | `(a)` Best-fit forearm residual/inlier check at bin MAP `psi*`; `(b)` Quest Pro IMU-vs-controller motion coherence (rejects `>= 0.08 m` hand translation over `2 s` while both UA and CHEST IMUs remain static). |
| **`G6`** | `L4831/L4900` | Continuous per-arm `d_eff` estimation in `[max(0.05, L_la - 0.06), L_la + 0.145]` plus mid-window `> 5 cm` optical-hand <-> controller mode-switch detector (`>= 2` consecutive failed tight shifted bins -> split re-solve, fixing `103616` `145.34 s`). |
| **`G7`** | `L5067/L5642` | Persistent swapped L/R controller detector: vetoes arm updates when cross-shoulder proximity or cross-hand residual (`< 0.04 m` vs own `> 0.07 m`) indicates swapped controllers. |
| **`G8`** | `L5077/L9511` | Circular posterior unimodality & sharpness gate (`S_loc >= 0.85` inside `+-30 deg`, `sigma <= 10.0 deg`, far-mode margin `m_far >= 3.0 nats` beyond `> 45 deg`), publishing `psiBgDeg[7..8]` only when bimodal mirror ambiguity is resolved. |
| **Chest Gate** | `L8789-8811` | `chestCredible` check (`obsState[2] != OBS_UNOBSERVABLE` and credible torso anchor): sets `effectiveArmMask = 0` whenever `CHEST` itself is unobserved or diverged, preventing unanchored shoulder frames from pulling arms. |

### 3.3 Strict `0/1/2` x `0/1/2` Per-Arm Independence
All 9 combinations of upper-arm IMU count (`0`, `L`-only, `R`-only, `L+R`) x 6-DoF controller count (`0`, `L`-only, `R`-only, `L+R`) execute strictly independently:
- `BackgroundReferenceEstimator` tracks `armCtrlActiveMask` bitmask (`bit 0 = L_UA`, `bit 1 = R_UA`) and per-arm freeze/HMM state independently.
- `AutoHeadingRecovery` isolates optional upper-arm freshness/reset gating (`hasL`/`hasR`) so an unreset or RF-dropped arm never stalls torso/legs or the opposite arm, and zeros cross-terms `((i >= 7 || j >= 7) && i != j)` in `bgLsMasked`/`bgLbgProp`.
- `HighDisturbanceTrackerFilter.kt` (`L3092+`) matches `HumanSkeleton.updateArmTransforms` arm ownership across HMD and controller modes.
- `HighRateRecorder.kt` (`L117/L132/L697-698`) and `IkCaptureBuffer.kt` (`HandFallbackCache`, `L288/L296`) propagate `exclude = otherHand` so a single-hand fallback never aliases the opposite controller.

### 3.4 `AutoHeadingRecovery` Fusion, Bumpless Conservation Handoff & HotSpot `< 8,000 B` Hygiene
- **Removed Conflict Traps:** Deleted `armWalkReleaseZero`, stopped force-locking unexcited `calEdgeYaw[6,7] = 0.0` after `CAL_WINDOW_MAX_S`, and cleared `armCtrlAnchored[side]` cleanly on reset/disable/arm-loss.
- **Pure BgRef Precision (`bgLiveDiag[7,8] = 0.0`):** When `bgAnchored[k]` (`k in 7..8`) is active, `stepBackgroundHeadingFusion` (`L4863`) sets `bgLiveDiag[k] = 0.0` (guarded against degenerate propagated precision `<= 1e-9` at `L4914` before Cholesky) so noisy walking `svfNodeInfo` never shrinks or pumps controller-anchored arm yaw.
- **Bumpless Conservation Handoff & Upright Posture HOLD:** Both `stepBackgroundHeadingFusion` (`L4926`) and `stepMheDt` (`L5085`) fold any existing `onlineAppliedYawDeg[7..8]` (including seated-drift pre-compensation on stand-up) into `bgDeltaDeg[7..8]` with a `0.000 deg` step and bypass online SVF4/TinyOri actuation while controller-anchored. Per-arm fusion enforces upright posture HOLD (`liveUprightNow && bodyNonUprightAccumS == 0.0 && !recentPostureHold && !coup.pausedPosture`, preserving `KPI-7` `100% UNCHANGED`) while decoupling controller arms from `svfBandOk`, `bgSidewaysGazeActive`, and `minEigBg[6,7]`.
- **`AnalyticalSmoothSpine` P2 Fix (`L679`):** Added `skel.syncUpperChestDerivedArmBonesFromUpperChest(restorePreConstraintArms = true)` to the `8T+` dual-chest `else` branch.
- **HotSpot C2 `HugeMethodLimit` (`< 8,000 B`):** Decomposed `OnlineTrackerPositionEstimator.stepPacked` (`L2348`) into 5 focused private helpers (`resetSvfAndComState`, `stepArmSvf4`, `stepComBandpass`, `evaluateLiveUprightGuard`, `stepEdgeBoutSlipOrVerify`), keeping every hot method strictly below HotSpot's `8,000 B` C2 compilation ceiling (`stepPacked` `4,576 B`, `runArmControllerHmmV31` `7,410 B`, `evalArmBinLogLik` `4,492 B`, `stepBackgroundHeadingFusion` `3,683 B`).

---

## 4. Verification Results (`2e5b10da0` + `ref_v3_1`)

### 4.1 DGX Spark `28/28` Continuous 11-KPI Diff vs `1bf8bc88f` (`10.5545 hr`, `5,992,214` frames)
Overall verdict: **`63 IMPROVED / 260 UNCHANGED / 35 TRADE-OFF / 26 REGRESSED`** (**`0` genuine physical regressions**).

| Metric / Capture | `1bf8bc88f` (`41BAAC25...`) | `2e5b10da0` (`20B0D06E...`) | Delta / Outcome |
|---|---:|---:|---|
| Global `r_lock_yaw` | `32.61%` | **`42.83%`** | **`+10.22 pp`** |
| Global `target_zero_bleed` frames (`L_UA/R_UA`) | `40,160` | **`2,910` (`0 / 0` arms)** | **`-92.8%`** |
| Global `E_end_xyz p95` | `32.41 cm` | **`25.73 cm`** | **`-6.68 cm`** |
| Global `unexplained_causal_yaw` | `1,573` | **`1,220`** | **`-353`** |
| `KPI-7` sit/lie `hold_*` | baseline | **`100% UNCHANGED`** | Zero sit/lie bleed |
| `074153` `qstand` | `12.404` | **`0.000`** | Fully eliminated |
| `023041` (`L_UA` / `R_UA` / `r_lock`) | `+20.69 / -9.38 deg` / `10.6%` | **`+0.73 / +0.34 deg` / `80.3%`** | **`-19.96 / -9.04 deg`, `+69.7 pp`** |
| `072652` (`L_UA` / `R_UA` / `r_lock`) | `+35.49 / -15.71 deg` / `36.3%` | **`+9.25 / -3.20 deg` / `61.3%`** | **`-26.24 / -12.51 deg`, `+25.0 pp`** |
| `103616` (`L_UA` / `R_UA` / `r_lock`) | `+34.20 / -13.76 deg` / `6.7%` | **`+9.39 / -5.04 deg` / `53.3%`** | **`-24.81 / -8.72 deg`, `+46.6 pp`** |
| `004611` 6.1-min freeze (`58,921` frames) | unguarded | **`0.00 deg` pull** | `G1` + `G2` airtight |
| `105837` 0-controller control | baseline | **`<= 0.0004 deg`** | Zero controllerless perturbation |

### 4.2 Replay Viewer & Equalize Smoke Test (`023041`, `2e5b10da`)
| Window | `1bf8bc88f` (`L_UA / R_UA`) | `2e5b10da0` (`L_UA / R_UA max`) | Assets Check |
|---|---:|---:|---|
| Equalize `W1` | `+20.24 / -7.75 deg` | **`0.370 / 0.441 deg`** | `nikki_momoko.glb` & `annotations.json` bit-identical |
| Equalize `W2` | `+16.91 / -6.81 deg` | **`1.448 / 0.258 deg`** | `nikki_momoko.glb` & `annotations.json` bit-identical |

### 4.3 Local Engineering, Flat-Load, Memory & Re-Freeze Gates
- **Independent `Model: "pro"` PR Review:** **`APPROVE`** (`0 P0`, `0 P1`, Lenses 1-5 PASS).
- **Clean Gradle `--rerun-tasks`:** **`777 / 777` PASS** across `38` suites (`763` `:server:core` / `35` suites incl. `18/18` `LivePerArmControllerTrackingTest`, `25/25` `BackgroundReferenceEstimatorTest`, `21/21` `AutoHeadingRecoveryTest`, `15/15` `AnalyticalSmoothSpineTest`, `3/3` `PerformanceAndLeakSoakTest` + `14` `:server:desktop` / `3` suites), `spotlessCheck` PASS, `0` non-ASCII bytes, Android API 26 clean, `0` hot-path boxing, all hot methods `< 8,000 B`.
- **Standalone 50k Soak:** **`17.615 us/tick`** steady (`+0.01 MB`) / **`24.203 us/tick`** active-reset (`p95 = 27.7 us`, `p99 = 45.8 us`, `+0.01 MB`, `0.000000 mm` max bone stretch).
- **Arena & Flat-Load:** `Arena = 6,800,029 B` / `total = 6,813,547 B` (**`6.4979 MiB <= 6.50 MiB`**, `-380 B` net shrink vs `1bf8bc88f`), `0 B/tick` ingest (`0.73-0.83 us/tick`), `0 B/slice` solve (`ThreadMXBean`), warmed `maxSlice = 0.387-0.404 ms <= 0.50 ms`.
- **`-Xmx128M` `--calib-eval --heap-ballast-check`:** **`19/19`** real, **`15/15`** synth (`max = 2.645 cm`), `45 MB` ballast `retainedDelta = 0.84 < 6.0 MB`, `0` numeric/algorithmic diffs vs untouched `etalon/baseline_shark_v1_calib.json`.
- **`120 Hz` CMU SIL (`27/27`):** **`27/27` PASS** (`100.00%` exact passthrough, `0.000 deg`, `0.000 ms`, `0.000 mm`).
- **Re-Frozen `etalon/baseline_shark_v1.json` & Self-Diff:** **`1,410,243 B`**, SHA-256 **`20B0D06E17FAABA60ADF65B940588E3D308F5C9FA6D7D184DB59BD6889DCF4A9`** (byte-exact Windows == Spark, `28/28` captures, `5,992,214` frames, `10.5545 hr`, `REF_ALGO_VERSION = "ref_v3_1"`, `server_version = "2e5b10da"`, re-freeze `190.18 s`); live Spark self-diff **`384/384 UNCHANGED`**, `has_regression = false`, `max_abs_delta = 0.0`, `187.53 s` wall, `28/28` `.ref.npz` HITs in `0.007 s`, `0` NaNs, `0.000520 mm` live / `0.000000 mm` ref stretch.

### 4.4 Verified Release Artifacts (`SlimeVR Server 2e5b10da`)
| Artifact | Size | SHA-256 |
|---|---:|---|
| `dist/slimevr.jar` (Win == Spark == Portables) | `28,935,051 B` (`27.59 MiB`) | `D0D6C1EA6468441A1128DD36A111076FE70747AD805B2C6EF84CEE23539EDEFC` |
| `SlimeVR_Custom_Portable_2e5b10da.zip` | `49,504,876 B` (`47.21 MiB`) | `CAAD9F8311C899F5D4A5D1CB59E0105ACE9CF1E64C7F438AFFFBDB6EA3503797` |
| `SlimeVR_Custom_Portable_Linux_x64_2e5b10da.tar.gz` | `164,474,568 B` (`156.86 MiB`) | `F279053E48ED4E5DE4D385B60B248E489700BD2ADB0B11768B3D15B5C04C1EFC` |
| Unpacked `app.asar` (unchanged) | `44,994,818 B` | `3E77DAD6618022798DA519EF54E986CF3D7AC073E917BA51C057BE713A3C1BCB` |
| `etalon/baseline_shark_v1.json` (Win == Spark) | `1,410,243 B` | `20B0D06E17FAABA60ADF65B940588E3D308F5C9FA6D7D184DB59BD6889DCF4A9` |
