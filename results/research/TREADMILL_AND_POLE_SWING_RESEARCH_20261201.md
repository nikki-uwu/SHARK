# SHARK (`alpha/v1 @ f0112dd44`) Physics & Replay Research: VR Harness Treadmills, Pole Dancing & Aerial/VR Swings

- **Date:** `2026-12-01`
- **Evaluated Server Binary:** Official stable pre-Background-Reference `SlimeVR-Server` `alpha/v1 @ f0112dd44` (`28,718,033 B`, SHA-256 `F18AB11553F3E5182D5F610C785BB668B95640B1265827939AD0EF7B466C2BAC`, classpath-embedded `/ik/auto_heading_ori_weights.bin`)
- **Replay & Scoring Stack:** Clean `SHARK @ 7a0fa89` `tools/EtalonReplayRunner.java`, `tools/compare_live_vs_reference.py`, and `tools/offline_pose_reconstructor.py` (`ref_v3`, `ref_algo_hash = 5242be8aeee4`) against `etalon/baseline_shark_v1.json`
- **Evaluation Scope:**
  - **Part A (Harness / Sliding-Bowl VR Treadmills):** `4` diverse real `~161 Hz` captures from `sessions_highrate/` (`85.4 min`, `824,997` frames, `784 m` walk path) replayed across `3` conditions (`orig` room-scale, `r30` `<= 30 cm` realistic hip ring, `r10` `<= 10 cm` tight rigid harness) = `12` full-rate replays (`256.2 min` total).
  - **Part B (Pole Dance, Suspended Swings, Inversions & CMU Optical Motion):** `9` full-rate `SLIMEHR1` replays (`82,204` frames total across `7` exact rigid-body analytical scenarios at `161.6 Hz` / `71.8 Hz` + `2` real `120 Hz` CMU optical captures `data/049/49_21.bvh` and `data/001/01_10.bvh` via `tools/sim_physical_imu.py`), plus a full dataset audit of `sessions_highrate/` (`28` captures) and `data/cmu_mocap/` (`2,548` clips).
- **Code Status:** Pure research & replay audit on frozen `f0112dd44`; **zero production source files modified**.

> **HONEST VALIDATION CAVEAT (READ FIRST):** Zero real physical VR treadmill captures and zero real pole-dance or aerial-swing captures exist in `sessions_highrate/` (`0 / 28`). Part A proves behavior using **physics-consistent synthetic horizontal-translation transforms applied to real VR hardware captures** (keeping real gait, orientations, vertical bounce, and real gyro drift intact), and Part B uses **exact rigid-body analytical kinematics plus real `120 Hz` CMU optical motion converted to virtual IMUs**. Accordingly, SHARK is **expected to work fine on VR harness treadmills based on physics-consistent synthetic data** (with stock `Skating Correction` turned OFF), while secondary physical effects not present in rigid-body transforms (treadmill deck vibration, mechanical harness compliance, sustained multi-G soft-tissue strap sag, and dynamic VQF tilt-leak mismatch) still warrant confirmation once real hardware `.slimebin` captures are recorded.

---

## 1. Executive Summary & Plain-English Verdict Table

### 1.1 Headline Verdicts Across All Regimes

Legend: **`FINE`** = expected to work cleanly based on synthetic/CMU replay evidence with no meaningful degradation or safety issue; **`PARTIAL LIMITS`** = safe and usable with measurable loss of observability or minor edge coupling; **`BREAKS`** = severe user-visible tracking distortion or lockout requiring a setting toggle or future code fix.

| Subsystem | Harness Treadmill (`<= 30 cm` realistic ring) | Tight Harness (`<= 10 cm` hard stress) | Pole Dance: Gentle Orbit (`< 1.25 m/s^2`, `P1`) | Pole Dance: Fast Spin (`> 3.2 m/s^2`, `P2`) | Pole Dance: Inverted (`158 deg`, `P3`) | Elevated Standing Swing (`+0.45..0.89 m`, `S1`) | Seated Swing (`S2`) & CMU (`49_21`, `01_10`) |
|---|---|---|---|---|---|---|---|
| **Heading (`AutoHeadingRecovery`)** | **`FINE`** (causal p95 `20.78` vs `20.73 deg` room; `CHEST` `3.95 deg` RMSE; `R_lock 44.3%`) | **`PARTIAL LIMITS`** (`CHEST` solid `4.28 deg` RMSE; pelvis/thighs lose ~50% gain, `R_lock 27.8%`, still beats raw) | **`FINE` (BETTER THAN WALKING)** (`-2.0..-3.9 deg` MAE vs `ctrl_walk` at `t=50 s`; `+18..33%` `SVF4` info) | **`PARTIAL LIMITS`** (`0.00 deg` wrong pull, clean HOLD; pre-lock `uChHat` bug blocked `P2` walk-out rescue) | **`FINE`** (`100%` clean `PAUSED_POSTURE` HOLD; `0.00 deg` MHE pull; recovers on walk-out) | **`BREAKS` (POST-LANDING)** (`yStandM` latches `+32.3 cm`, pausing `AHR` `61.6%` of `15 s` floor walk) | **`FINE`** (`0.00 deg` wrong pull; clean HOLD on fast swings; recovers on floor / `01_10` climbs) |
| **Strap Offsets (`OTPE`)** | **`FINE`** (`32/32 GREEN`, `0` false slips, `2.32 cm` mean err - 100% invariant) | **`FINE`** (`32/32 GREEN`, `0` false slips, `2.30 cm` mean err - 100% invariant) | **`PARTIAL LIMITS` (PRE-LOCK `uChHat`)** (`E0..E7` `0.72 cm`, `0` slips; pre-lock `uChHat` drifted `9.45 cm`) | **`BREAKS` (PRE-LOCK `uChHat` ONLY)** (`E0..E7` `0.61 cm`, `0` slips; pre-lock `uChHat` corrupted **`20.74 cm`**; frozen/safe once `8/8 GREEN`) | **`FINE`** (`E0..E7` `0.75 cm`, `0` slips, `uChHat 2.91 cm`; invert skips edges cleanly) | **`BREAKS` (POST-LANDING)** (`yStandRef` latches `+32.8 cm`, locking out `OTPE` for all `15 s` floor walk -> stuck `5/8`) | **`FINE`** (`0` false slips even at `32.5 m/s^2`; `E0..E7` `0.69..0.77 cm`; `uChHat 0.89..2.98 cm`) |
| **Online Mounting (`OnlineMountingEstimator`)** | **`PARTIAL LIMITS` (SAFE DORMANT)** (`0` Cue C/B false pulls; Zone 1A bends still lock; walk mount dormant) | **`PARTIAL LIMITS` (SAFE DORMANT)** (`0` Cue C/B false pulls; Zone 1A bends still work; walk mount dormant) | **`FINE`** (`0.0000 deg` false pull at `0.94 m/s` sideways orbit) | **`FINE`** (`0.0000 deg` false pull at `4.03 m/s` sideways orbit) | **`FINE`** (`0.0000 deg` false pull) | **`PARTIAL LIMITS`** (`0.0000 deg` false pull, but `yStandEma` latches `+35.2 cm` after landing) | **`FINE`** (`0.0000 deg` false pull across `S2`, `49_21`, `01_10`) |
| **Seated/Lying/Kneel Drift (`SeatedLyingDrift`)** | **`FINE`** (dormant upright; `0` walk bleed; `f_pull_hold <= 0.49 deg`; clean kneel/sit/lie) | **`FINE`** (dormant upright; `0` walk bleed; `f_pull_hold <= 0.38 deg`; clean kneel/sit/lie) | **`FINE`** (`0.0%` `inSeatedMode`; `0` `blk5`) | **`PARTIAL LIMITS`** (false `inSeatedMode` `77.2%` & fence armed `77.2%`; `0` `blk5`, `0` triggers) | **`PARTIAL LIMITS`** (`inSeatedMode 89.2%`; `0` `blk5`; extrapolated `+0.62..0.71 deg` with no `20 s` body/leg motion cutoff) | **`PARTIAL LIMITS`** (`inSeatedMode 80.7%` maneuver + `61.6%` landing cascade; `0` `blk5`, `0` triggers) | **`PARTIAL LIMITS`** (`inSeatedMode 33.2..90.6%` & fence armed; `0` `blk5`, `0` triggers) |
| **Downstream Rig (`LegTweaks`, `K9`, `Spine`, `Recenter`)** | **`BREAKS` (`LegTweaks` Skating)** (`4.64 -> 20.47 cm` p95 / `49.97 cm` peak foot pin; `K9`/`Spine`/`Recenter` **`FINE`**) | **`BREAKS` (`LegTweaks` Skating)** (`4.64 -> 14.69 cm` p95 / `39.09 cm` peak foot pin; `K9`/`Spine`/`Recenter` **`FINE`**) | **`FINE`** (`0` NaN, `0.0002 mm` stretch, `0%` `K9`, `0` recenter) | **`FINE`** at `162 Hz`; **`PARTIAL LIMITS`** at `72 Hz` hitch (`0` triggers, `dp 8.89 > 5 cm` + `imuRot 4.59 < 10 deg`, saved by `dv/dt 14.54 < 50`) | **`FINE`** (`0` NaN, `0.0002 mm` stretch, `0%` `K9`, `p_lying = 0` at invert, `Spine` clean passthrough) | **`BREAKS` (`LegTweaks` Case C + `FloorDamper`)** (`+42.95 cm` floating floor, `43.0 deg` knee collapse, `standingHmdY +50.9 cm`, `FloorDamper 0.25` for `4.49 s`) | **`FINE`** (`0` NaN, `<= 0.0002 mm` stretch, `0%` `K9` during real CMU; **`PARTIAL LIMITS`** `01_10` `69.8 m/s^2` `HmdRecenterGuard` live `30 ms`-hitch margin warning; `S2` `chairSit` bypass `28.9%` harmless while feet high) |

### 1.2 Practical Catch & Recommendations Today (Zero Code Changes Needed)

**For VR Harness / Sliding-Bowl Treadmill Users:**
1. **Turn OFF stock SlimeVR `Skating Correction` (`LegTweaks` foot-pinning) immediately.** This is the single critical practical catch for treadmill use: on a sliding-bowl / harness treadmill, the stance foot glides backward relative to the stationary room origin while `< 6.5 cm` above the deck, causing stock `LegTweaksBuffer` to pin the foot in world XZ until `0.50 m` stretch or `2.4 m/s` velocity. Across our 3 `skatingCorrection = true` clips, walking foot-pin error exploded from **`4.64 cm` p95 (`3.9% > 5 cm`)** to **`20.47 cm` p95 (`26.5% > 5 cm`, peak `49.97 cm`)** on `r30` and **`14.69 cm` p95 (`18.5% > 5 cm`, peak `39.09 cm`)** on `r10`, whereas `023041` (`skatingCorrection = false`) stayed at **`0.00 cm`** and pre-`LegTweaks` FK walking foot error stayed `3.63..4.63 cm` p95 on `r30`.
2. **Calibrate mounting upfront (`ContinuousMountingCalibrator` / Ski Pose / First-Time Setup) or via deliberate Zone 1A forward bends.** Walk-based online mounting (`Cue C` torso and `Cue B` legs) stays **100% safely dormant** (`0` updates, `0` false pulls) without `>= 35-59 cm` of continuous unidirectional room travel, so treadmill walking will not auto-fix initial leg mounting offsets; Zone 1A full-torso bends (`>= 28 deg` hip, `>= 25 deg` waist/chest) remain active on the treadmill.
3. **Keep `Filtering = OFF` and leave SHARK's core stack ON (`AutoHeadingRecovery`, `OnlineTrackerPositionEstimator`, `K9_Final`, `AnalyticalSmoothSpine`, `HmdRecenterGuard`).** Based on physics-consistent synthetic data, all `32/32` straps lock cleanly with `0` false slips, `CHEST` heading stays nearly identical to room-scale (`3.95 deg` RMSE on `r30`, `4.28 deg` on `r10`), `HmdRecenterGuard` triggers `0` times, and bone stretch stays `<= 0.000217 mm`.
4. **Allow realistic `~25-30 cm` hip play rather than clamping the pelvis rigidly to `< 10 cm`:** A `30 cm` ring retains near-room-scale heading recovery (`20.78` vs `20.73 deg` causal p95, `R_lock = 44.3%`), whereas a tight `<= 10 cm` harness starves pelvis-bridge chords (`E0/E1/E8/E2/E3`) by `65-82%` and cuts pelvis/thigh lock rate roughly in half (`42.4% -> 27.8%`).

**For Pole Dancers & Aerial / Elevated VR Swing Users Today:**
1. **Lock all `8/8` straps (`nGreen = 8`) with a brief room walk/bend before spinning.** Once all 8 edges are GREEN, `uChHat` freezes (`!allLockedNow` is false), completely preventing the newly discovered pre-lock `uChHat` lateral drift corruption (`20.74 cm` on `P2`).
2. **Expect clean HOLD on high-G spins (`> 3.2 m/s^2`) and inversions (`> 39 deg` tilt), and improved heading recovery on gentle upright orbits (`< 1.25 m/s^2`).** `OnlineMountingEstimator` is airtight (`0.0000 deg` false pull even at `4.03 m/s` sideways orbiting) and `K9_Final` / `AnalyticalSmoothSpine` remain numerically rock-solid through `158 deg` inversions.
3. **Avoid holding a straight-leg upright stance for `>= 1.5 s` at `>= +25 cm` elevation** (such as standing upright on an elevated swing platform or perched vertically on a pole) until `LegTweaks` Case C and the 4 `yStand` re-anchor timers are hardened; doing so shifts `floorLevel` up `+42.95 cm` and latches all 4 `yStand` trackers up `+32..+51 cm` with zero recovery across `15 s` of normal floor walking.

---

## 2. How the Experiment Was Done & Physics Exactness Audit

### 2.1 Binary Isolation, Read-Only Instrumentation & Baseline Parity
- **Server binary (`f0112dd44`):** Evaluated the exact official portable `SlimeVR-Server` `f0112dd44` JAR (`28,718,033 B`, SHA-256 `F18AB11553F3E5182D5F610C785BB668B95640B1265827939AD0EF7B466C2BAC`), pre-Background-Reference, matching `etalon/baseline_shark_v1.json`.
- **Replay harness:** Used clean `SHARK @ 7a0fa89` `tools/EtalonReplayRunner.java` (`layout = 9`, `stride = 1`) paired with read-only diagnostic probes that inspect internal module gates (`chOk`, `svfBandOk`, `E0..E8`, `OnlineMountingEstimator` cues, `uChHat`, `floorLevel`, `yStand`, `inSeatedMode`, `HmdRecenterGuard`) without mutating state.
- **Byte-exact probe & baseline verification:**
  - Treadmill diagnostic runner vs unmodified `7a0fa89` `EtalonReplayRunner` on `105837 orig`: `SLIMELV2` SHA-256 match = **`True`** (`E35F2E03583FB6014FF76C850AD54384B08D053865E088C4AF6B16D0F9A9FE5F`), `max_abs_diff = 0.0`.
  - Pole-swing diagnostic runner vs unmodified `7a0fa89` `EtalonReplayRunner` on `ctrl_walk`: `SLIMELV2` SHA-256 match = **`True`** (`D58F7B3EB699AD4DF54192B7CA60B5901413102B0D678C7C364386BF632C5FDC`).
  - All `4/4` unmodified real captures (`orig`) matched frozen `etalon/baseline_shark_v1.json` (`f0112dd44` + `ref_v3`) to **`max_abs_diff = 0.000000`**.

### 2.2 Part A Methodology: Physics-Consistent Synthetic Treadmill Transform & Empirical `s = +1` Sign Proof
Because `sessions_highrate/` contains room-scale real VR captures (`2.3..2.9 m` walk spans) rather than physical treadmill captures, we synthesized physically consistent harness-treadmill `.slimebin` streams from real captures by removing macro horizontal room translation `p_travel(t) = [p_x(t), 0, p_z(t)]^T` (with `a_travel(t) = d^2 p_travel / dt^2`) simultaneously from HMD/controller XZ positions and every IMU's proper linear acceleration, while leaving all orientations (`raw_rot`, `adj_rot`), vertical `Y` coordinates/accelerations, gait kinematics, and real sensor yaw drift strictly untouched.

#### Exact Drifted Acceleration Frame & Empirical `s = +1` Proof
In `SLIMEHR1` `.slimebin` files, `imu[j].lin_acc` stores gravity-removed linear acceleration in each IMU's raw unaligned world frame. `EtalonReplayRunner` Pass 1 recovers per-reset-segment heading angle `psi_ER[rc, j]` (`lag = 3` horizontal `omega` matching) and rotates `lin_acc` by `R_y(+psi_ER)`. Under real gyro yaw drift `theta_ref(t, j) = deg2rad(yaw_drift_deg[t, j])` from `.ref.npz`, the inverse transform into `imu[j].lin_acc` is:
```text
phi(t, j)        = psi_ER[rc(t), j] + s * theta_ref(t, j)
lin_acc_new[t,j] = lin_acc[t,j] - R_y(-phi(t, j)) * [a_travel_x(t), 0, a_travel_z(t)]^T
```
Setting `s = +1` guarantees that when `AutoHeadingRecovery` evaluates the true drift angle `theta_ref`, `R_y(+theta_ref) * R_y(+psi_ER) * lin_acc_new = a_true_orig - a_travel`, cancelling `a_travel` identically against `a_HMD_neck_new = a_HMD_neck_orig - a_travel` and across every body edge `a_true_new[p] - a_true_new[c]`. Omitting `theta_ref` (`s = 0`) would inject a spurious torque `(I - R_y(theta_ref)) * a_travel` falsely pulling drifted IMUs toward `0 deg`.

We empirically verified **`s = +1`** directly on real drifted moving frames (`||a_HMD_xz|| > 0.30 m/s^2` in `[0.25, 1.5] Hz`) spanning both positive (`+13.1 deg`) and negative (`-22..-28 deg`) drift:

| Clip | Slot (`\|yd\|` gate) | Moving Frames | `med yd` (deg) | **`s = +1`** Corr / RMS (`m/s^2`) / Res Ang | `s = 0` Corr / RMS / Res Ang | `s = -1` Corr / RMS / Res Ang |
|---|---|---:|---:|---|---|---|
| `023041` | `CHEST(2)` (`>10 deg`) | `9,246` | `+13.08` | **`+0.89914` / `0.2621` / `-3.36 deg`** | `+0.89019` / `0.2729` / `+8.40 deg` | `+0.84338` / `0.3234` / `+20.17 deg` |
| `023041` | `HIP(0)` (`>20 deg`) | `30,854` | `-27.09` | **`+0.54577` / `0.5541` / `-4.33 deg`** | `+0.46671` / `0.5999` / `-31.40 deg` | `+0.28436` / `0.6941` / `-58.45 deg` |
| `023041` | `WAIST(1)` (`>20 deg`) | `58,723` | `-28.19` | **`+0.58413` / `0.5039` / `-3.13 deg`** | `+0.49758` / `0.5533` / `-31.11 deg` | `+0.29381` / `0.6551` / `-59.08 deg` |
| `031059` | `CHEST(2)` (`>20 deg`) | `38,281` | `-22.08` | **`+0.91814` / `0.3003` / `+0.72 deg`** | `+0.85225` / `0.3984` / `-21.72 deg` | `+0.65678` / `0.6017` / `-44.15 deg` |

Two independent structural proofs corroborated `s = +1`:
1. **`.ref.npz` geodesic orientation identity (`R_imu_ref` vs `R_y(s * theta_ref) * R_adj`):** `s = +1` yields `0.0052 deg` (`023041`) and `0.5978 deg` (`031059`) max slot median error vs `23.81..28.29 deg` (`s = 0`) and `47.02..56.57 deg` (`s = -1`).
2. **Reset-boundary continuity (`023041` `36.25` & `42.16 deg` yaw resets):** `max |d(psi_ER + s * theta_ref)|` across resets is **`0.094 deg`** for `s = +1` vs `42.162 deg` (`s = 0`) and `84.327 deg` (`s = -1`).

#### `C^4` Pelvis-Anchored Belt Servo + Radial Tether Wall & Disk-Reload Proofs
- **Model:** Anchored to canonical `.ref.npz` pelvis center `p_hip_xz(t)`. Continuous `reset_counter` transitions (all `7` resets in `105837`/`023041` have `dp_hmd <= 0.10 mm`) remain `C^2`-continuous so pressing yaw-reset never injects a false HMD teleport (while `psi_ER` is computed strictly per contiguous `rc` segment). Each active segment passes through:
  1. Exact ZOH critically damped 2nd-order belt servo (`r30`: `tau = 0.55 s`, `R_wall = 0.270 m`, `fc = 2.0 Hz`; `r10`: `tau = 0.20 s`, `R_wall = 0.080 m`, `fc = 2.5 Hz`);
  2. Smooth `C^2` radial harness tether wall `d_bounded = d * (tanh(r / R_wall) / (r / R_wall))`;
  3. Zero-phase 4th-order Butterworth low-pass (`sosfiltfilt`, `padtype = "odd"`, enforcing endpoint `a <= 0.020 m/s^2`);
  4. Exact quintic (`C^4`) interpolating B-spline evaluated analytically at the exact `.slimebin` timestamps for `p_travel`, `v_travel`, `a_travel`, and `j_travel`.
- **Disk-reload self-test scorecard (`8 / 8 PASS` after `float32` `.slimebin` quantization):**
  - `max |Y_new - Y_orig| == 0.0`, `max |q_new - q_orig| == 0.0`, `max |psi_ER_new - psi_ER_orig| == 0.0` across all 8 files.
  - Pelvis confinement: `max ||p_hip_new_xz|| = 0.2748..0.2856 m` (`<= 0.305 m`, `r30`) and `0.0916..0.0996 m` (`<= 0.105 m`, `r10`).
  - Rigid-body `E0..E8` edge invariance: **`9.97e-7 .. 5.60e-6 m/s^2`** max error (`float32` rounding floor, `<< 1e-4 m/s^2`).
  - HMD-to-CHEST invariance: **`0.00008 .. 0.00029 m/s^2`** RMS in `3.0 Hz` SVF4 band, **`1.47e-6 .. 1.02e-5 m/s^2`** RMS in `[0.25, 0.90] Hz` CoM band, `0.00046 .. 0.00282 m/s^2` raw FD RMS.
  - `HmdRecenterGuard` safety: **`0`** new `dp > 0.15 m` steps and **`0`** new `accelJump` triggers across all 8 files.
  - Room-frame scoring parity: restoring `+p_travel_xz` to `SLIMELV2` world bone XZ positions prior to `tools/compare_live_vs_reference.py` restores world-XZ metrics (`pos_cm`, `D_dropout_freeze`) to bit-exact parity with unmodified `.ref.npz` caches while keeping all yaw/mount/strap/effector/floor KPIs strictly invariant.

### 2.3 Part B Methodology: Exact Analytical Rigid-Body & CMU Virtual-IMU Replay
- **Analytical scenarios (`7` clips):** Built on `rec_2026-11-23_105837.meta.json` `9T` proportions (`H_eye = 1.631 m`, `y_hip_stand = 0.926 m`), exact neck-pivot identity `p_hmd = p_neck + neckLength * R_head[:,1] - headShift * R_head[:,2]`, float64 5-point central stencil (`h = 2 ms`) directly on continuous `C^2` pose functions (supporting `161.6 Hz`, `120 Hz`, and `71.8 Hz` with `10` deterministic `28-31 ms` frame hitches), and explicit ground-truth yaw drift `R_adj = R_y(+drift) * R_true`, `lin_acc = R_y(+drift) * a_true`.
- **CMU optical captures (`2` clips):** Real `120 Hz` BVH skeletons (`data/049/49_21.bvh`, `data/001/01_10.bvh`) loaded via `tools/sim_physical_imu.py`, zero-phase Butterworth LP filtered (`8-10 Hz`) to remove optical marker jitter, and converted via exact subject-specific rigid SlimeVR FK (`0.000000 mm` stretch) with `15 s` floor walk-in and `15 s` floor landing walk-out.
- **Control validation (`ctrl_walk`, `60.0 s`, `161.6 Hz`, `+18.0 deg` drift at `t = 15..16.5 s`):** Passed `EtalonReplayRunner` with `0` NaNs, `0.000150 mm` stretch, `0` recenter triggers, `8/8 GREEN` straps (`98.58%` closure drop, `0.57 cm` mean `u16` err, `0` slips), `0.0000 deg` mounting error, and clean monotonic recovery in the exact sign (`-`) to `6.71 deg` torso / `9.43 deg` legs MAE by `t = 60 s` (`CHEST = -12.76 deg`). All `9/9` Part B files passed disk-reload rigid-body consistency checks (`binEdge <= 2.1e-6 m/s^2`, `binHmdCh <= 6.2e-7 m/s^2`).

**Physical Limits of the Synthetic/CMU Methodology (Reminder):**
- Treadmill transforms preserve real IMU noise, wear drift, and vertical step bounce from real VR sessions, but do not re-simulate second-order VQF `tauAcc ~ 4.2 s` tilt-leak differences (~`0.1-0.3 deg` on hard starts/stops), motorized belt vibration, or sliding-shoe friction mechanics.
- Pole/swing replays test exact rigid-body kinematics and real optical trajectories; real multi-G pole spins will additionally experience radial soft-tissue/strap sag and differential VQF tilt leak across parent/child radii, which could tighten slip-monitor margins relative to the `0`-slip rigid-body result.

---

## 3. Part A - Harness Treadmill (`30 cm` & `10 cm`) Quantitative Results

### 3.1 Evaluation Panel (`85.4 min`, `824,997` Frames, 4 Diverse Real Captures)
1. **`sessions_highrate/rec_2026-11-23_105837.slimebin` (`7.9 min`, `76,799` frames, `6` rc):** Brisk room walking (`2.50 x 2.65 m`, `105 m`), heaviest mounting offset (`18.7 deg` on `R_SH`), deep bend, lying, quiet stand.
2. **`sessions_highrate/rec_2026-11-30_023041.slimebin` (`44.7 min`, `430,327` frames, `3` rc):** Long-horizon wear drift (`31.0 deg p95 / 38.1 deg max`), `9.4%` kneeling (`~252 s`), `3.0%` sitting, standing sway, `284 m` walk; **`skatingCorrection = false`** (exact control for `LegTweaks` foot-pinning).
3. **`sessions_highrate/rec_2026-11-27_031059.slimebin` (`16.4 min`, `159,028` frames, `1` rc):** Continuous heavy walking & turning (`2.67 x 2.93 m`, `239 m`, `373 s` active walk), highest baseline yaw lock rate (`56.3%`, `119` windows), strong drift (`24.1 deg p95`), sofa-sit, lying, deep bends.
4. **`sessions_highrate/rec_2026-11-28_075537.slimebin` (`16.4 min`, `158,843` frames, `1` rc):** Only `161 Hz` clip in the `28`-clip corpus with active baseline `OnlineMountingEstimator` lock (`R_lock_mount = 10.0%`, Cue C + Zone 1A bends), `156 m` walk, `15` deep bends, crouch holds, kneeling.

### 3.2 Pooled 11-KPI Comparison (`orig` vs `r30` vs `r10`)

| Metric (Pooled 4 Clips, `824,997` frames, `85.4 min`) | Raw IMU (No SHARK) | `orig` (Room-Scale) | `r30` (`<= 30 cm` Treadmill) | `r10` (`<= 10 cm` Harness) |
|---|---:|---:|---:|---:|
| **Causal Walk Yaw p95** (deg) | `24.13` | `20.73` (`+14.1%`) | `20.78` (`+13.9%`) | `22.62` (`+6.2%`) |
| **Causal Walk Yaw RMSE** (deg) | `12.57` | `9.82` (`+21.9%`) | `10.13` (`+19.4%`) | `11.13` (`+11.5%`) |
| **All-Upright Yaw p95** (deg) | `27.97` | `22.77` (`+18.6%`) | `24.52` (`+12.3%`) | `25.28` (`+9.6%`) |
| **All-Upright Yaw RMSE** (deg) | `14.18` | `10.91` (`+23.1%`) | `11.71` (`+17.4%`) | `12.74` (`+10.1%`) |
| **Yaw Walk Lock Rate `R_lock_yaw`** | `0.00%` | `42.38%` (`89/210`) | `44.29%` (`93/210`) | `27.83%` (`59/212`) |
| **`unexplained_causal_yaw` windows** | `-` | `486` | `570` | `663` |
| **Root Anchor `chOk` (% of `1,277` eval cycles)** | `-` | `67.19%` (`858`) | `67.74%` (`865`) | `65.31%` (`834`) |
| **CoM `[0.25, 0.90] Hz` Anchor (`ch_com_ok`)** | `-` | `37.28%` (`476`) | `34.61%` (`442`, `-7.1%`) | **`10.89%` (`139`, `-70.8%`)** |
| **Strap Mean / p95 Error `E_strap`** (cm) | `-` | `2.34 / 4.03` | `2.32 / 4.06` | `2.30 / 4.02` |
| **Locked Straps (`4 x 8`) / False Slips** | `-` | `32/32` / `0` | `32/32` / `0` | `32/32` / `0` |
| **Mounting `E_mount` p95 / `R_lock_mount`** | `-` | `13.62 deg` / `4.55%` | `18.73 deg` / `4.55%` | `18.73 deg` / `4.55%` |
| **Max `unobs_mount_pull` / `f_pull_hold` / `f_pull_gaze`** | `-` | `6.60 / 0.69 / 2.24 deg` | `1.30 / 0.49 / 1.92 deg` | `1.30 / 0.38 / 1.92 deg` |
| **Pose `E_local_rot` / `E_end_xyz` / `E_floor` p95** | `-` | `14.39 deg / 10.49 cm / 9.41 cm` | `15.14 deg / 16.03 cm / 9.41 cm` | `15.62 deg / 13.62 cm / 9.41 cm` |
| **`LegTweaks` Walk Foot-Pin XZ p95 / max / `> 5 cm`** | `-` | `4.64 / 24.51 cm / 3.91%` | **`20.47 / 49.97 cm / 26.48%`** | **`14.69 / 39.09 cm / 18.52%`** |
| **Safety: NaNs / Flips / Lockups / Recenter / Stretch** | `-` | `0 / 0 / 0 / 0 / 0.000217 mm` | `0 / 0 / 0 / 0 / 0.000217 mm` | `0 / 0 / 0 / 0 / 0.000209 mm` |

### 3.3 Per-Clip & Per-Slot Heading Breakdown

| Clip | Cond | Raw Causal p95 | Live Causal p95 | Raw Upright p95 | Live Upright p95 | `R_lock_yaw` (`t_p50`) | `unexp_yaw` | `chOk` (`%`) | `com_ok` | `svfBandOk` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `105837` | `orig` | `10.95` | `10.95` | `9.67` | `9.67` | `7.69%` (`0.0 s`) | `21` | `79/103` (`76.7%`) | `73` | `65` (`63.1%`) |
| `105837` | `r30` | `10.95` | `10.95` | `9.67` | `9.67` | `28.57%` (`3.8 s`) | `19` | `83/103` (`80.6%`) | `70` | `73` (`70.9%`) |
| `105837` | `r10` | `10.95` | `10.68` | `9.67` | `8.88` | `14.29%` (`6.6 s`) | `22` | `87/103` (`84.5%`) | `46` | `74` (`71.8%`) |
| `075537` | `orig` | `15.38` | `15.38` | `15.71` | `15.79` | `12.12%` (`13.1 s`) | `45` | `179/262` (`68.3%`) | `126` | `165` (`63.0%`) |
| `075537` | `r30` | `15.38` | `15.49` | `15.71` | `15.80` | `12.12%` (`14.7 s`) | `47` | `182/262` (`69.5%`) | `133` | `164` (`62.6%`) |
| `075537` | `r10` | `15.38` | `15.30` | `15.71` | `15.49` | `12.12%` (`14.9 s`) | `38` | `184/262` (`70.2%`) | `30` | `140` (`53.4%`) |
| `031059` | `orig` | `25.02` | `21.73` | `25.66` | `23.85` | `56.30%` (`0.0 s`) | `108` | `240/258` (`93.0%`) | `184` | `229` (`88.8%`) |
| `031059` | `r30` | `25.02` | `22.42` | `25.66` | `24.42` | `56.30%` (`0.0 s`) | `139` | `237/258` (`91.9%`) | `168` | `227` (`88.0%`) |
| `031059` | `r10` | `25.02` | `22.54` | `25.66` | `24.40` | `31.09%` (`0.0 s`) | `217` | `234/258` (`90.7%`) | `49` | `210` (`81.4%`) |
| `023041` | `orig` | `25.59` | `21.61` | `31.21` | `24.82` | `37.78%` (`35.4 s`) | `312` | `360/654` (`55.0%`) | `93` | `331` (`50.6%`) |
| `023041` | `r30` | `25.59` | `20.91` | `31.21` | `25.28` | `40.91%` (`42.8 s`) | `365` | `363/654` (`55.5%`) | `71` | `343` (`52.4%`) |
| `023041` | `r10` | `25.59` | `25.38` | `31.21` | `26.75` | `34.78%` (`45.5 s`) | `386` | `329/654` (`50.3%`) | `14` | `287` (`43.9%`) |

**Pooled Per-Slot Yaw Error (RMSE / p95 deg across all 4 clips):**

| Slot | Causal Raw | Causal `orig` | Causal `r30` | Causal `r10` | Upright Raw | Upright `orig` | Upright `r30` | Upright `r10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`CHEST`** | `11.89 / 24.45` | **`3.96 / 9.61`** | **`3.95 / 10.26`** | **`4.28 / 8.64`** | `9.66 / 21.72` | **`4.25 / 10.39`** | **`4.42 / 12.15`** | **`5.27 / 10.77`** |
| **`HIP`** | `9.45 / 19.65` | `5.36 / 9.23` | `6.44 / 14.24` | `7.95 / 18.17` | `12.86 / 30.58` | `6.51 / 11.58` | `9.04 / 19.56` | `10.89 / 20.82` |
| **`WAIST`** | `13.25 / 28.29` | `6.86 / 16.41` | `8.35 / 18.18` | `10.48 / 19.01` | `17.10 / 34.29` | `10.25 / 20.84` | `11.36 / 22.62` | `13.08 / 23.79` |
| **`L_TH`** | `15.67 / 24.61` | `9.12 / 19.70` | `9.50 / 19.71` | `12.38 / 20.26` | `13.97 / 23.15` | `9.92 / 19.62` | `10.83 / 19.74` | `11.96 / 20.05` |
| **`R_TH`** | `8.21 / 20.01` | `6.70 / 14.99` | `6.80 / 14.81` | `8.12 / 20.01` | `12.51 / 26.32` | `8.71 / 16.29` | `10.05 / 20.22` | `12.31 / 25.50` |
| **`L_SH`** | `12.96 / 22.34` | `6.39 / 14.04` | `6.65 / 14.25` | `8.91 / 14.54` | `9.80 / 20.42` | `6.81 / 14.16` | `7.78 / 16.35` | `8.91 / 17.06` |
| **`R_SH`** | `15.75 / 30.44` | `11.59 / 25.95` | `12.10 / 26.39` | `13.05 / 27.71` | `20.43 / 32.02` | `17.21 / 30.98` | `17.82 / 31.12` | `18.61 / 31.15` |
| **`L_UA`** | `12.49 / 21.84` | `13.10 / 22.38` | `13.07 / 21.37` | `13.26 / 22.81` | `13.50 / 23.57` | `13.83 / 23.68` | `13.87 / 23.55` | `14.00 / 24.13` |
| **`R_UA`** | `12.32 / 22.67` | `12.77 / 25.89` | `13.09 / 23.26` | `13.68 / 28.72` | `14.51 / 26.01` | `14.46 / 26.22` | `15.00 / 26.07` | `15.35 / 28.28` |

### 3.4 Mechanism Discovery: Pelvis-Bridge Starvation
Static code inspection of `AutoHeadingRecovery.kt` (`L327`, `L1262`) initially suggested that confining the pelvis to `<= 10 cm` might starve the `HMD->CHEST` root anchor (`chOk`), dropping all downstream `E0..E8` edges. **Direct replay telemetry revealed a more specific physical mechanism:**

1. **`CHEST` root anchor `chOk` stayed intact (`67.2% orig -> 67.7% r30 -> 65.3% r10`):** Even when the pelvis is confined inside `<= 10 cm`, upper-body pitch/roll sway, forward leans, and step-impact chest surges occur *above* the hip ring, keeping `3.0 Hz` SVF4 `p_neck` horizontal acceleration RMS within `3.3%..26.0%` of room-scale (`0.328..0.490 m/s^2`). Consequently, **`CHEST` heading remained rock-solid across all three regimes** (`3.96 -> 3.95 -> 4.28 deg` causal RMSE vs `11.89 deg` raw).
2. **What actually degraded `r10` was Pelvis-Bridge Starvation + CoM Collapse:** Clamping the hip ring to `<= 10 cm` removed horizontal translational acceleration specifically at the pelvis, cutting `edge_ok` (`inf >= 180.0`) counts by **`-65.1%..-81.7%`** across every edge touching `HIP`, while collapsing `[0.25, 0.90] Hz` CoM anchor usage by **`-70.8%`** (`476 -> 139`, `0` solo rescues) and reducing `svfBandOk` (`61.9% -> 55.7%`):

| Kinematic Edge | `orig`: `ok` / `used` / `drop_chOk` (`%`) / `active_fus` | `r30`: `ok` / `used` / `drop_chOk` (`%`) / `active_fus` | `r10`: `ok` / `used` / `drop_chOk` (`%`) / `active_fus` | `r10` vs `orig` `edge_ok` |
|---|---:|---:|---:|---:|
| **`E0_HIP_WAIST`** | `607 / 607 / 0 (0.0%) / 591` | `503 / 503 / 0 (0.0%) / 500` | `111 / 111 / 0 (0.0%) / 111` | **`-81.7%`** |
| **`E1_WAIST_CHEST`** | `544 / 544 / 0 (0.0%) / 541` | `455 / 455 / 0 (0.0%) / 454` | `131 / 131 / 0 (0.0%) / 131` | **`-75.9%`** |
| **`E8_HIP_CHEST`** | `580 / 580 / 0 (0.0%) / 573` | `493 / 493 / 0 (0.0%) / 492` | `134 / 134 / 0 (0.0%) / 134` | **`-76.9%`** |
| **`E2_HIP_LTH`** | `717 / 715 / 2 (0.3%) / 686` | `659 / 658 / 1 (0.2%) / 647` | `250 / 250 / 0 (0.0%) / 247` | **`-65.1%`** |
| **`E3_HIP_RTH`** | `737 / 725 / 12 (1.6%) / 689` | `666 / 656 / 10 (1.5%) / 641` | `236 / 235 / 1 (0.4%) / 232` | **`-68.0%`** |
| `E4_LTH_LSH` | `1160 / 849 / 311 (26.8%) / 770` | `1169 / 853 / 316 (27.0%) / 775` | `1168 / 814 / 354 (30.3%) / 674` | `+0.7%` |
| `E5_RTH_RSH` | `1155 / 850 / 305 (26.4%) / 770` | `1161 / 856 / 305 (26.3%) / 775` | `1168 / 820 / 348 (29.8%) / 674` | `+1.1%` |
| `E6_CH_LUA` | `743 / 720 / 23 (3.1%) / 699` | `710 / 688 / 22 (3.1%) / 670` | `585 / 567 / 18 (3.1%) / 534` | `-21.3%` |
| `E7_CH_RUA` | `729 / 709 / 20 (2.7%) / 688` | `690 / 667 / 23 (3.3%) / 655` | `535 / 524 / 11 (2.1%) / 502` | `-26.6%` |

Knee edges `E4/E5` remain `100%` excited (`1168/1168` on `r10`, `dropped_by_chOk` ticking only `26.8% -> 30.3%`), yet without strong `E0/E1/E8/E2/E3` chords bridging `CHEST -> HIP -> THIGH`, the global `HMD->CHEST` room reference cannot propagate strongly into pelvis and legs on `r10`. On `r30`, those pelvis chords drop only `8-17%`, retaining near-room-scale performance.

### 3.5 Strap Offsets, Online Mounting & Posture Carry-Over
- **Strap Offsets (`OnlineTrackerPositionEstimator`):** Common-mode room translation cancels identically in `a_c - a_p = K_p u_p - K_c u_c`. All `12/12` runs locked **`32/32 GREEN`** with **`0` false slips**, `E_strap` mean/p95 **`2.34 / 4.03 cm` (`orig`)**, **`2.32 / 4.06 cm` (`r30`)**, and **`2.30 / 4.02 cm` (`r10`)**, and matching lock times across torso (`E0/E1/E8`), legs (`E2..E5`), and arms (`E6/E7`).
- **Online Mounting (`OnlineMountingEstimator`):**
  - **Zero false walking pulls (`Cue C` & `Cue B`):** Across all `8` treadmill runs (`r30` & `r10`), `Cue C` (walk torso) and `Cue B` (leg pairs) applied **`0` updates (`0` evidence updates)** vs `232` Cue C + `100` Cue B applied updates on `orig`. Brief surges never cleared the `0.45 s + 0.70 s` (`>= 34.5 cm` monotonic travel) or `0.58 s + 0.65 s` (`>= 59 cm`) gates (`max` treadmill streaks: `0.86 / 0.50 s` `r30`, `0.37 / 0.00 s` `r10`).
  - **Zone 1A bends preserved & lower spurious pull:** Zone 1A applied `273` updates (`r30`/`r10`) vs `283` (`orig`), keeping `075537` `WAIST` locked (`R_lock_mount = 10.0%`). Pooled `max unobs_mount_pull` actually improved from `6.60 deg` (`orig` `031059 R_TH` Cue B pull) to `1.30 deg` (`r30`/`r10`). Pooled `E_mount` p95 was `18.73 deg` on `r30`/`r10` vs `13.62 deg` on `orig` solely because `orig` partially corrected `105837 R_SH` (`-18.73 -> -9.50 deg`) via Cue B walking whereas `r30`/`r10` kept Cue B dormant. Two minor transient bend excursions (`075537:HIP -1.26 -> +0.12 deg` final, `031059:CHEST -1.94 -> -0.82 deg` final) were pure Zone 1A bends, identical on `r30` and `r10`.
- **Pooled Posture Breakdown (`orig` vs `r30` vs `r10`, identical room-frame posture masks):**

| Posture Segment | Total Dur (s) | Raw Yaw RMSE / p95 (deg) | `orig` RMSE / p95 (`p95 red%`) | `r30` RMSE / p95 (`p95 red%`) | `r10` RMSE / p95 (`p95 red%`) |
|---|---:|---:|---:|---:|---:|
| `upright_walk` | `721.0` | `13.81 / 25.26` | `9.04 / 20.86` (`17.4%`) | `9.82 / 21.92` (`13.2%`) | `11.00 / 23.06` (`8.7%`) |
| `standing_sway` | `3,790.1` | `14.25 / 28.39` | `11.22 / 23.28` (`18.0%`) | `12.03 / 24.78` (`12.7%`) | `13.05 / 25.45` (`10.4%`) |
| `kneeling` | `278.6` | `17.37 / 32.13` | `10.77 / 20.50` (`36.2%`) | `12.20 / 24.86` (`22.6%`) | `14.54 / 27.28` (`15.1%`) |
| `sitting` | `105.5` | `16.20 / 30.89` | `9.19 / 16.65` (`46.1%`) | `10.64 / 21.18` (`31.4%`) | `12.86 / 21.90` (`29.1%`) |
| `lying` | `44.5` | `10.93 / 22.90` | `6.00 / 12.12` (`47.1%`) | `6.97 / 16.68` (`27.2%`) | `8.50 / 20.51` (`10.4%`) |

`PAUSED_POSTURE` HOLD (`f_pull_hold <= 0.49 deg` `r30`, `<= 0.38 deg` `r10`), `SeatedLyingDriftEstimator`, `K9_Final`, `AnalyticalSmoothSpine`, and `HmdRecenterGuard` (`0` triggers across all 12 runs) operated cleanly with `0` NaNs and bit-identical `E_floor` p95 (`3.73 / 9.05 / 9.73 / 2.71 cm`).

### 3.6 Severe Quantified Treadmill Defect: Stock `LegTweaksBuffer` Foot-Pinning Explosion
On sliding-bowl / harness treadmills, the stance foot glides backward relative to the stationary room origin while `< 6.5 cm` (`FLOOR_DISTANCE_CUTOFF`) above the deck. Stock `LegTweaksBuffer.kt` treats this sliding stance foot as a planted room foot and locks its world XZ position until distance exceeds `SKATING_DISTANCE_CUTOFF = 0.50 m` or velocity exceeds `2.4 m/s`.

| Clip (`skatingCorrection`) | Cond | `LT` Walk Foot-Pin XZ p95 / Max (cm) | `% Walk > 5 cm` | Walk Foot XZ Error **Pre-LT** p95 (cm) | Walk Foot XZ Error **Post-LT** p95 (cm) |
|---|---|---:|---:|---:|---:|
| `105837` (`true`) | `orig` | `4.15 / 7.91` | `1.9%` | `3.99` | `4.76` |
| `105837` (`true`) | **`r30`** | **`14.28 / 35.83`** | **`19.5%`** | `3.69` | **`15.20`** |
| `105837` (`true`) | **`r10`** | **`11.73 / 24.65`** | **`15.2%`** | `4.27` | **`12.31`** |
| `075537` (`true`) | `orig` | `4.09 / 11.22` | `2.5%` | `4.60` | `5.18` |
| `075537` (`true`) | **`r30`** | **`24.35 / 49.97`** | **`35.4%`** | `4.63` | **`24.45`** |
| `075537` (`true`) | **`r10`** | **`16.45 / 35.42`** | **`23.6%`** | `3.63` | **`16.21`** |
| `031059` (`true`) | `orig` | `5.39 / 24.51` | `6.5%` | `4.27` | `5.58` |
| `031059` (`true`) | **`r30`** | **`22.93 / 48.71`** | **`34.0%`** | `4.31` | **`23.03`** |
| `031059` (`true`) | **`r10`** | **`17.25 / 39.09`** | **`23.9%`** | `7.85` | **`17.43`** |
| `023041` (**`false` control**) | `orig / r30 / r10` | **`0.00 / 0.00`** | **`0.0%`** | `9.48 / 10.49 / 11.56` | `9.48 / 10.49 / 11.56` |
| **POOLED (4 Clips)** | **`orig -> r30 -> r10`** | **`4.64 -> 20.47 -> 14.69` (max `49.97`)** | **`3.91% -> 26.48% -> 18.52%`** | *(FK clean)* | *(drives `E_end_xyz 10.49 -> 16.03 cm`)* |

`r30` exhibits larger peak pinning than `r10` (`20.47` vs `14.69 cm` p95, `49.97` vs `39.09 cm` peak) because the `30 cm` tether ring allows longer uninterrupted backward belt-slide excursions before hitting the harness boundary. Turning `skatingCorrection` OFF removes `100%` of this distortion immediately.

---

## 4. Part B - Pole Dancers & VR Swings (Dataset Honesty + 9 Replay Results, `82,204` Frames)

### 4.1 Honest Dataset Availability Audit
1. **`sessions_highrate/` (`28` real VR captures, `10.5545 hr`, `5,992,214` frames):** **`0 / 28`** pole-dance, swing, aerial, suspended, inverted (`R[1,1] < 0`), or treadmill captures. Every capture is bedroom/VRChat room-scale wear (closest dynamics are isolated hops `<= 9.1 m/s^2` and quick floor turns `<= 1089 deg/s`).
2. **`data/cmu_mocap/` (`2,548` commercial-safe `120 Hz` BVH clips, `113` subjects):**
   - **Literal vertical brass-pole dance:** **`0`** clips (`0` matches for `\bpole\b`).
   - **Literal harness treadmill:** **`0`** clips (only walk/turn-in-place in Subject `#69`).
   - **Authentic suspended / swinging / rope-spin / inverted optical captures on disk:** **`17` clean `<= 30 rad/s` clips** verified, including `49_21` (`20.2 s`, acrobatics rope spin/twirl), `01_10` (`27.2 s`, playground climb/swing/lean-back/drop to `+1.45 m`), `01_03` / `01_09` (`35-38 s`, elevated playground climb/hang/swing), `43_02` / `43_03` (`7.0-7.5 s`, grip bar & swing), `88_02` / `89_05` (`28-37 s`, flips/handstands/upside-down spins), and `85_05` / `85_08` / `85_14` (breakdance handstand kicks, orbital helicopter spin, flips).
   - **CMU replay screening:** `89_05` was excluded due to `8.5 cm/frame` optical root marker jumps (`acc_valid = 0.39..0.68`); `49_21` and `01_10` were selected as the two longest `100.0%` glitch-free suspended/elevated clips (`acc_valid = 1.000`, `wmax <= 15.8 rad/s`).

### 4.2 Full 9-Clip Replay Scorecard (`82,204` Verified Frames)
Every pole/swing/CMU clip runs a `15 s` brisk floor walk-in (`0 deg` drift, `y_floor = 0`), injects `+15..+18 deg` yaw drift into the maneuver (`P3` first adds a `20 s` quiet sit with physical `b_pcb = [0, +3.5, 0] dpm` to arm `SeatedLyingDriftEstimator`), and ends with a `15 s` floor landing + walk-out. Residual `= wrap(applied_yaw_deg - (-drift_deg))` (`0 deg` = exact recovery).

| Scenario | Frames (`Hz`) | Dur (s) | Drift (deg) | Man-End MAE `T / L` (deg) | Land-End MAE `T / L` (deg) | Wrong-Dir Pull (deg) | `nGreen` / Slips | `u16` / `uCh` End Err (cm) | Max `\|m_hat\|` (deg) | Floor Shift (cm) | Land Foot Lift / Knee Ang | Man `inSeated` / `dApp` | Rec `R/L` | `K9` Man / Tot Damp % | `max p_lying` | Max Stretch (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl_walk` | `9,697` (`161.6`) | `60.0` | `+18.0` | `6.71 / 9.43` *(t50: `11.27/14.39`)* | `6.71 / 9.43` | `0.00` | `8 / 0` | `0.57 / 3.25` | `0.0000` | `0.0` | `0.6 cm / 0.3 deg` | `0.0% / 0.00` | `0 / 0` | `0.0 / 0.0%` | `0.00` | `0.0002` |
| `pole_gentle_orbit` (`P1`) | `10,505` (`161.6`) | `65.0` | `+18.0` | **`9.28 / 10.50`** *(t50)* | **`6.61 / 7.24`** | `0.00` | `8 / 0` | `0.72 / 7.16` *(man: `9.45`)* | `0.0000` | `0.0` | `4.3 cm / 9.8 deg` | `0.0% / 0.00` | `0 / 0` | `0.0 / 0.0%` | `0.00` | `0.0002` |
| `pole_fast_spin` (`P2`) | `10,505` (`161.6`) | `65.0` | `+18.0` | `18.00 / 18.00` | `18.00 / 18.00`* | `0.00` | `8 / 0` | `0.61 / 18.87` *(man: **`20.74`**)* | `0.0000` | `0.0` | `4.3 cm / 2.1 deg` | `77.2% / 0.00` | `0 / 0` | `0.0 / 0.0%` | `0.00` | `0.0002` |
| `pole_fast_spin_72hz` (`P2`) | `4,670` (`71.8`) | `65.0` | `+18.0` | `18.00 / 18.00` | `9.83 / 10.72` | `0.00` | `8 / 0` | `0.61 / 18.88` *(man: **`20.75`**)* | `0.0000` | `0.0` | `4.3 cm / 3.0 deg` | `77.2% / 0.00` | `0 / 0` | `0.0 / 0.0%` | `0.00` | `0.0001` |
| `pole_inverted_spin` (`P3`) | `12,929` (`161.6`) | `80.0` | `+18.5` | `18.40 / 17.71` | `11.82 / 11.97` | `0.53`** | `7 / 0` | `0.75 / 2.91` | `0.0000` | `0.0` | `4.3 cm / 2.1 deg` | `89.2% / 0.71` | `0 / 0` | `0.0 / 0.0%` | `0.81` | `0.0002` |
| `swing_standing_elev` (`S1`) | `10,505` (`161.6`) | `65.0` | `+18.0` | `18.00 / 18.00` | `14.62 / 14.62` | `0.00` | `5 / 0` | `0.86 / 4.07` | `0.0000` | **`+42.9`** | **`42.9 cm / 43.0 deg`** | `80.7% / 0.00` | `0 / 0` | `0.0 / 0.0%` | `0.00` | `0.0002` |
| `swing_seated_elev` (`S2`) | `10,505` (`161.6`) | `65.0` | `+18.0` | `18.00 / 18.00` | `15.00 / 15.00` | `0.00` | `7 / 0` | `0.77 / 2.85` | `0.0000` | `0.0` | `4.3 cm / 2.1 deg` | `90.6% / 0.00` | `0 / 0` | `0.0 / 0.0%` | `0.00` | `0.0002` |
| `cmu_49_21_ropespin` | `6,022` (`120.0`) | `50.2` | `+15.0` | `15.00 / 15.00` | `13.24 / 13.24` | `0.00` | `7 / 0` | `0.71 / 2.98` | `0.0000` | `0.0` | `4.9 cm / 10.4 deg` | `85.3% / 0.00` | `0 / 0` | `0.0 / 6.3%`*** | `0.00` | `0.0001` |
| `cmu_01_10_climbswing` | `6,866` (`120.0`) | `57.2` | `+15.0` | `15.00 / 14.95` | `13.43 / 11.20` | `0.00` | `8 / 0` | `0.69 / 0.89` | `0.0000` | `0.0` | `4.9 cm / 10.6 deg` | `33.2% / 0.00` | `0 / 0` | `0.0 / 5.4%`*** | `0.85` | `0.0001` |

- `nan_count = 0` across all `82,204` frames (`9/9` clips).
- `*` `P2` stayed in `MONITORING` during `walk_out` due to pre-lock `uChHat` lateral corruption (`20.74 cm`; Section 4.4 #2).
- `**` On `P3`, the `+0.53 deg` cross-zero was physically right-signed `SeatedLyingDriftEstimator` tracking of inverted `b_pcb = [0, +3.5, 0] dpm` (`-1.10 deg` true world-Y drift reversal; Section 4.4 #3).
- `***` `cmu_49_21` and `cmu_01_10` had **`0.00%` `K9` damping during the entire real CMU maneuver**; `6.3% / 5.4%` global damping came strictly from a single-frame `302.8 / 219.9 m/s^2` synthetic splice impulse at the CMU-to-walk-out boundary.

### 4.3 Why Gentle Centripetal Acceleration Helps `SVF4`, High-G Cleanly HOLDs & Mounting Stays Airtight
- **Gentle orbital centripetal acceleration (`P1`, `a_c = 1.11 < 1.25 m/s^2`) HELPS `SVF4`:** At identical elapsed time `t = 50.0 s` (`35 s` post-drift), `P1` outperformed `ctrl_walk` across the board: Torso MAE **`9.28` vs `11.27 deg`** (`-2.00 deg`), Legs MAE **`10.50` vs `14.39 deg`** (`-3.89 deg`), Body7 MAE **`9.98` vs `13.06 deg`** (`-3.08 deg`), and `CHEST` applied **`-11.18` vs `-8.64 deg`**. Steady rotating horizontal centripetal acceleration stayed inside `svfBandOk` (`tst_ac_rms p50 = 1.027 / max = 1.129 m/s^2`, `9/9` full eval cycles `chOk & svfBandOk`) and excited both X and Z axes uniformly, boosting `HMD->CHEST` Fisher information (`inf_ch p50 = 2,078.6 / max = 2,500.3` vs `1,758.6 / 1,876.0`, **`+18.2%` median / `+33.3%` peak**) with `0.0%` pause and `0.00 deg` wrong pull.
- **Fast `> 3.2 m/s^2` spins, fast swings & inversions cleanly HOLD (`0` `TinyOri`-only fallback cycles):** Across `P2`, `P2_72hz`, `P3`, `S1`, `S2`, and `49_21`, `acMag > 3.2 m/s^2` (`AutoHeadingRecovery.kt:L2628`) or `rChY < 0.78` (`L2653`) routed frames directly into `PAUSED_POSTURE` HOLD (`80.8%..100.0%`) with **`0` `TinyOri`-only fallback cycles** across all `9/9` clips and **`0.0000 deg`** non-seated hold or wrong-direction pull.
- **`OnlineMountingEstimator` is 100% airtight (`0.0000 deg` across all 9/9 clips):** Even at `4.03 m/s` sideways orbital speed (`P2`), `3.05 m/s` pendulum swings (`S1`/`S2`), and `3.57 m/s` CMU climbs (`01_10`), `max |m_hat| = 0.0000 deg`, `e_mount MAE/p95 = 0.0000 deg`, `0` valid ticks, and `0` evidence/applied updates across all 7 slots (`wtStreakMax <= 0.446 < 0.45 s`, `wlStreakMax <= 0.278 < 0.58 s`). Triple-layer rejection (`dw <= 16/18 deg`, `|w| <= 24..30 deg/s`, `acCh <= 1.35/3.5`, `!ahPausedPosture`) completely blocks tangential pole/swing motion.
- **Internal 8-edge straps (`E0..E7`) had `0` false slips across all 9/9 clips:** Exact rigid orbits obey `a_c - a_p = K_p u_p - K_c u_c`; internal `u16` error stayed `0.57..0.86 cm` mean (`1.42..2.64 cm` max) with `0` post-GREEN unlocks and `0` `slipBadBouts` increments even up to `32.5 m/s^2` (`49_21`).

### 4.4 Deep-Dive on the 4 Verified Bugs / Hazards

#### 1. SEVERE (P0): Elevated Standing Swing (`S1`) `LegTweaks` Case C Floating Floor + 4x `yStandRef` Latch Cascade
- **Floating-floor landing collapse:** Holding a `2.3 s` upright straight-leg dwell on the `+0.45 m` elevated swing footboard fired `LegTweaks` Case C (`LegTweaks.kt:L596-635`) at `t = 17.364 s`, raising **`floorLevel` by `+42.95 cm`** (`0.00 -> +42.95 cm`). Upon stepping back down to the real floor at `t = 50.0 s`, `correctClipping()` clamped the avatar onto an invisible `+42.95 cm` floor for `0.77 s` (`> 5 cm`) / `2.87 s` (`> 2 cm`) until Case A re-anchored downward at `t = 50.774 / 52.277 s`:
  - Landing foot Y lift: **`+42.95 cm`** peak & p95; knee 3D/Y shift: **`+42.95 cm`**; hip Y lift: **`+8.59 cm`**; **knee flexion distortion: `43.0 deg`** peak & p95!
- **All 4 `yStand` references latched upward and NEVER recovered during `15 s` of floor walking:**
  - `AutoHeadingRecovery.yStandM`: **`+32.3 cm` peak / `+32.1 cm` at `t = 65 s`** -> forced `PAUSED_POSTURE` for **`61.6%`** of the `15 s` floor walk-out (`2/4` cycles paused), starving recovery to `-3.38 deg`.
  - `OnlineTrackerPositionEstimator.yStandRef`: **`+32.8 cm` peak / `+32.6 cm` at `t = 65 s`** (`> 0.16 * expectedEyeH = 26.1 cm`) -> blocked `OTPE` learning for the entire `15 s` floor walk-out (`nGreen` stuck at `5/8`).
  - `OnlineMountingEstimator.yStandEma`: **`+35.2 cm` peak / `+34.9 cm` at `t = 65 s`**.
  - `AnalyticalSmoothSpine.standingHmdY`: **`+50.9 cm` peak / `+48.3 cm` at `t = 65 s`** -> falsely tripped `FloorDamper` (`floor_gain` dropped `1.000 -> 0.250` for **`4.49 s`** on flat floor!).
  - **Root cause of non-recovery:** Downward step re-anchor requires `2.5 s` of uninterrupted `veryUpright` (`rThY > 0.94`, `rShY > 0.85`). Ordinary floor walking flexes thighs/shins every stride, continuously resetting the `2.5 s` timer until the user stands dead-still upright.
- **Boundary contrast (`S2`, `P3`, `cmu_01_10`):** On seated swing `S2` (`+0.50..+0.94 m`), `hipRatio > 1.09` bypassed `LegTweaks.chairSit` (`< 0.65`) for `28.9%` of the maneuver at arc bottom, but flexed thighs prevented `veryUpright`, so Case C did NOT fire (`0.0 cm` floor shift, `<= 1.7 cm` `yStand` drift). Both `P3` (`158 deg` invert) and `cmu_01_10` (`+1.45 m` dynamic climb/swing without `>= 1.5 s` straight-leg dwell) had `0.0 cm` floor shift and `<= 0.8 cm` `yStand` drift.

#### 2. SIGNIFICANT (P1 - Newly Discovered Bug): Pre-Lock Unweighted `uChHat` Corruption Under Drifted Upright Spins (`OnlineTrackerPositionEstimator.kt:L2777-2795`)
- **Mechanism:** Unlike body edges `E0..E7` (which use `Cauchy-4` residual weighting, anatomical bounds, and share common-mode drift between parent and child), `uChHat` (`CHEST->HEAD`) accumulates an **unweighted** `3x3` Gram (`yh = ahF - aF[CHEST]`) on every upright tick while `!allLockedNow` and `hmdInstOmegaDegS <= 180 deg/s`. Because `P2` spins at `143 deg/s <= 180 deg/s` and `rChY = 0.76 >= 0.65`, `uChHat` kept ingesting throughout the upright fast spin.
- **Measured corruption:** Under `+18 deg` chest yaw drift + `4.46 m/s^2` centripetal acceleration, the `4.46 * sin(18 deg) = 1.38 m/s^2` lateral mismatch between undrifted HMD and drifted `CHEST` was absorbed straight into `uChHat.x`: **`0.00 -> -19.26 cm` (`20.74 cm` 3D error at `t = 50 s`; `18.87 cm` persisting at `t = 65 s`)**. Even in gentle `P1`, `uChHat.x` shifted `-7.93 cm` (`9.45 cm` 3D at `t = 50 s`, recovering partially to `7.16 cm`).
- **Closed-loop failure (`P2` vs `P2_72hz`):** On `P2` (`161.6 Hz`), the `-19.3 cm` `uChHat.x` error biased post-spin `walk_out` `SVF4` `CHEST` readings by **`+3.14..+4.97 deg` toward zero** - reducing observed `SVF4` from `-18.00 deg` down to **`-13.03..-14.86 deg`** (`-14.61 / -13.03 / -14.86 deg` at `t = 56.0 / 59.5 / 63.0 s`). Combined with `|ori| = 2.61..2.69 < 3.0 deg`, this fell just short of `isPostSitRescue` (`AutoHeadingRecovery.kt:L1391-1399`), keeping `P2` stuck in `MONITORING` (`18.00 deg` residual at `t = 65 s`). On `P2_72hz`, finite-sample `72 Hz` weighting pushed `SVF4` to `-16.88 / -17.81 / -19.65 deg`, triggering `isPostSitRescue` at `t = 59.5 s` and recovering to `9.83 / 10.72 deg`. *(Note: once all 8 edges lock GREEN before spinning, `!allLockedNow` is false and `uChHat` freezes and is completely immune.)*

#### 3. MODERATE COUPLING (P1): `SeatedLyingDriftEstimator` Entering `inSeatedMode` During High-G / Inverted `PAUSED_POSTURE`
- **Confirmed architectural coupling:** Because `AutoHeadingRecovery` keys `inSeatedMode` directly on `PAUSED_POSTURE` (`L2403-2410`), active high-G spins, swings, and inversions triggered `inSeatedMode` **`33.2%..90.6%`** of the maneuver (`P2`/`P2_72hz`: `77.2%`; `P3`: `89.2%`; `S1`: `80.7%` + `61.6%` walk-out cascade; `S2`: `90.6%`; `49_21`: `85.3%`; `01_10`: `33.2%`), and kept `torsoSafetyFence` armed `77..91%` on upright high-G clips (`0` active triggers; `49_21` `max_fence_excess_s = 1.61 < 20.0 s`).
- **Clean `blk5` learning & pre-armed `P3` extrapolation:** `blk5` quiet gates cleanly rejected all active maneuvers (**`dBlk5 = 0`, `dVeto = 0`** across all `9/9` clips). On pre-armed `P3` (`quiet_seat_arm` learned `b_pcb_norm = 2.57..2.61 dpm` over `23` `blk5` blocks), inverted `inSeatedMode` projected `b_pcb` onto inverted gravity (`-1.65 dpm`) and extrapolated **`+0.615..+0.713 deg`** across torso/shins (`HIP +0.713`, `WAIST +0.685`, `CHEST +0.615`, `L_SH +0.680`, `R_SH +0.630 deg`). While physically right-signed for `P3`'s real `-1.10 deg` inverted `b_pcb` sign reversal, this confirms that body/leg slots (`0..6`) continue extrapolating up to `360 s` during vigorous non-upright motion because they lack the arm `20 s` high-motion cutoff (`ACTIVE_ARM_HIGH_MOTION_LIMIT_S = 20.0`).

#### 4. MARGIN WARNING (P2) & ROCK-SOLID CORE: `HmdRecenterGuard`, `K9_Final`, `AnalyticalSmoothSpine` & Bone Rigidity
- **`HmdRecenterGuard`: `0/9` false triggers, but razor-thin `72 Hz`/hitch live margin:**
  - Trigger counts (`RECENTER_SHIFT / STALL_HOLD / HMD_LOST / GLITCH_HOLD`) were **`0 / 0 / 0 / 0`** across all `9/9` clips in both exact replay (`!hasVel`) and live SteamVR (`hasVel = true`) shadow evaluation.
  - On `P2` (`161.6 Hz`), `maxDp = 2.49 cm << 5.0 cm`, `maxDvDt = 16.2 m/s^2` (completely safe).
  - On `P2_72hz` (`71.8 Hz` + `10x` `28-31 ms` hitches below `STALL_MIN_DT_S = 40 ms`), **`7/10` hitches crossed live SteamVR's `dp > 5.0 cm`** (`5.27..8.89 cm`, peak `8.89 cm` at `t = 36.024 s`, `dt = 31.0 ms`), AND **`10/10` hitches passed `maxImuRotDeg < 10.0 deg`** (`2.93..4.59 deg`!). Only `dv/dt <= 14.54 m/s^2` on `dp > 5 cm` frames (`23.05 m/s^2` overall peak; `3.31 m/s^2` at peak-`dp` hitch) staying below `50.0 m/s^2` prevented false `RECENTER_SHIFT`.
  - On real **`cmu_01_10_climbswing` (`120 Hz`)**, a real human drop/catch hit **`dv/dt = 69.78 m/s^2 > 50.0 m/s^2`** at `v = 2.13 m/s` with `imuRot = 2.71 deg < 10.0 deg`, saved solely because `8.33 ms` kept `dp = 1.56 cm < 5.0 cm`. If a single `30 ms` Quest-Link hitch landed on that drop (`dp = 2.13 * 0.030 = 6.39 cm > 5.0 cm`, `imuRot ~ 8.1 < 10.0 deg`), live SteamVR (`hasVel`) would cross all three gates and falsely rotate every tracker's `yawFix`.
- **Rock-solid `K9_Final`, `AnalyticalSmoothSpine` & numerical stability:**
  - **`0` NaNs/Infs** across all `82,204` frames; **`<= 0.0002 mm` bone stretch** (exact `SO(3)` rigid law preserved through `-158 deg` inversion and `32.5 m/s^2` CMU rope spins).
  - **`K9_Final` (`HighDisturbanceTrackerFilter`):** **`0.00%` false damping (`minW = 1.0000`)** across the maneuver phase of all `9/9` clips. `abs(R[1,1])` kept `p_lying = 0.000` throughout sustained `158 deg` inversion (`mean = 0.028`, peaking smoothly to `0.810` only when passing through horizontal; `0.845` on `01_10` lean-back) with zero binary cliffs. Even single-frame `302.8 / 219.9 m/s^2` synthetic splice impulses at the CMU-to-walk-out seam damped smoothly (`minW = 0.025`) and unwound cleanly in `~3.1 s`.
  - **`AnalyticalSmoothSpine` (`M2c`):** Clean `gNotLying = 0` passthrough (`w_sm = 0.000`, `0.00 deg`) during `P3` inversion and smooth bounded Cosserat curvature (`<= 2.96 deg` on `49_21`, `<= 6.24 deg` on `01_10`); its sole issue was `FloorDamper` dropping to `0.250` for `4.49 s` on `S1` landing due to Hazard 1's `+50.9 cm` `standingHmdY` latch.

---

## 5. Verified Evidence vs. Unimplemented Future Hardening Proposals

### 5.1 Strict Separation: Verified Findings vs. Future Proposals
Sections 1-4 document **verified replay findings** on frozen `f0112dd44` (`0` code edits). The items below are **unimplemented future hardening proposals / hypotheses only** (none implemented or tested; any future change requires full JUnit + `28/28` Spark `ref_v3` regression gating):

| Priority | Regime | Target Module (`f0112dd44`) | Proposed Future Hardening Idea (Unimplemented Hypothesis Only) |
|---|---|---|---|
| **P0** | Treadmill (`r30`/`r10`) | `LegTweaksBuffer.kt` / Config | Add a user-facing VR-treadmill preset (auto-disabling `skatingCorrection`) and/or resolve the existing `alpha/v2` stock `162 Hz` `LegTweaksBuffer` foot-sticking behavior (`SKATING_VELOCITY_THRESHOLD` / `FLOOR_DISTANCE_CUTOFF`). |
| **P0** | Elevated Swing / Pole (`S1`) | `LegTweaks.kt`, `AutoHeadingRecovery.kt`, `OnlineTrackerPositionEstimator.kt`, `OnlineMountingEstimator.kt`, `AnalyticalSmoothSpine.kt` | (a) Require non-oscillating/low-accel dwell or longer confirmation before Case C raises `floorLevel` upward; (b) allow **downward** `yStand` recovery during active floor walking (not only `2.5 s` uninterrupted `veryUpright` stance); (c) decouple `LegTweaks.chairSit` from elevated `floorLevel` using hip-to-foot/thigh geometry. |
| **P1** | Pre-Lock Pole Spins (`P1`/`P2`) | `OnlineTrackerPositionEstimator.kt` (`L2777-2795`) | Protect pre-lock `uChHat` (`CHEST->HEAD`) with `Cauchy-4` residual weighting, anatomical lateral bounds (`|uCh.x| <= 8-10 cm`), and high-G gating (`acMag <= 2.5 m/s^2`) matching `AutoHeadingRecovery`. |
| **P1** | High-G / Inverted Moves (`P2`/`P3`/`S1`/`S2`) | `AutoHeadingRecovery.kt` & `SeatedLyingDriftEstimator.kt` | Decouple `inSeatedMode` and `torsoSafetyFence` arming from high-G/high-angular-rate `PAUSED_POSTURE` (gate out when `acMag > 1.5-2.0 m/s^2` or sustained body motion is active, and extend a high-motion extrapolation cutoff to body/leg slots `0..6`). |
| **P2** | `72 Hz` Hitch + Impulsive Drop (`P2_72hz`/`01_10`) | `HmdRecenterGuard.kt` | Rate-normalize `maxImuRotDeg` (check angular speed `deg/s` instead of fixed `10 deg/tick`) and tighten `accelJump` gating across `20-39 ms` frame hitches below `STALL_MIN_DT_S = 40 ms`. |
| **P2** | Tight `<= 10 cm` Harness (`r10`) | `AutoHeadingRecovery.kt` | *Exploratory hypothesis only:* investigate whether gentle pelvis-chord (`E0/E1/E8/E2/E3`) info floor scaling or relative `E4/E5` leg-chain propagation can recover part of `r10`'s pelvis/thigh lock rate without increasing `28/28` Spark quiet-stand/sway false pulls. |

### 5.2 Tracked Reference Provenance (Self-Contained Reproducibility)
Every result in this report traces exclusively to permanent tracked assets in `SlimeVR-Server` and `SHARK`:
- **Server & Baseline:** `SlimeVR-Server` `alpha/v1 @ f0112dd44` (`SHA-256 F18AB11553F3E5182D5F610C785BB668B95640B1265827939AD0EF7B466C2BAC`), `SHARK` `main @ 7a0fa89` (`tools/EtalonReplayRunner.java`, `tools/compare_live_vs_reference.py`, `tools/offline_pose_reconstructor.py` `ref_v3` `ref_algo_hash = 5242be8aeee4`, `tools/sim_physical_imu.py`), and `etalon/baseline_shark_v1.json`.
- **Real VR Captures (Part A):** `sessions_highrate/rec_2026-11-23_105837.slimebin`, `sessions_highrate/rec_2026-11-30_023041.slimebin`, `sessions_highrate/rec_2026-11-27_031059.slimebin`, `sessions_highrate/rec_2026-11-28_075537.slimebin` (with matching `.meta.json` and `_resets.jsonl`).
- **CMU Optical Captures (Part B):** `data/cmu_mocap/data/049/49_21.bvh` (`20.2 s` rope spin/twirl) and `data/cmu_mocap/data/001/01_10.bvh` (`27.2 s` elevated climb/swing/lean-back/drop), plus catalog screening across all `2,548` clips in `data/cmu_mocap/cmu-mocap-index-text.txt`.
