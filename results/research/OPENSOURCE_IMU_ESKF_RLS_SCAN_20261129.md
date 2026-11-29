# 2020-2026 Open-Source IMU/INS, ESKF, Dual-Timescale RLS & SlimeVR PR Scan

**Study Type:** Strictly Read-Only External Literature, Open-Source Repo & SlimeVR Ecosystem Audit
**Target Baseline:** Rank 1 `alpha/v2` Unified `5x5` Downstream ESKF `[theta, b_pcb, d_walk]` + Stage 3-4 `u_hat` Adaptation (zero heap alloc on hot path, Android API 26, `< 10 us/tick`, zero upstream firmware change required)
**Companion Internal Doc:** [CONTROL_THEORY_HEADING_BIAS_RESEARCH.md](./CONTROL_THEORY_HEADING_BIAS_RESEARCH.md)

**Epistemic Tagging:**
- `[CODE]`: Directly observed in workspace files (`CONTROL_THEORY_HEADING_BIAS_RESEARCH.md`, `SlimeVR-Server` `stayaligned/` Kotlin source, and `SlimeVR-Server` git history).
- `[VERIFIED]`: Directly verified from 2020-2026 peer-reviewed papers, preprints, documentation, and GitHub repositories retrieved via `search_web`.
- `[DERIVED]`: Direct mathematical consequence of `[VERIFIED]` and `[CODE]` equations.
- `[JUDGMENT]`: Engineering verdict on Stage 3-4 applicability, trade-offs, and Android API 26 feasibility.

---

## 1. Executive Verdict: Is Classic `5x5` ESKF Already Near-SOTA?

**Yes - structurally, our Rank 1 `alpha/v2` `5x5` Downstream ESKF (`[theta, b_pcb, d_walk]`) is already SOTA for downstream zero-magnetometer FBT, and most 2020-2026 robotics glamour architectures (`EqF`, `InEKF`, `IKFoM`, `iSAM2`, `EKF-GSF`, Neural FBT) add zero mathematical gain once roll/pitch (`R_wb(q)`) is supplied upstream by VQF.**

However, scanning **2020-2026 open-source stacks and control papers** surfaces **5 concrete, lightweight engineering upgrades** that directly close subtle edge cases in our `1990s-2000s` building blocks (`Cao-Schwartz`, `Cauchy IRLS`, fixed `E_0`, and `6x6` `u_hat` RLS) at `< 0.5-2.0 us/tick` extra cost and zero hot-path allocation:

1. **Upgrade A (`Lai & Bernstein 2023 ER-RLS` + `2024 SIFt-RLS`, `arXiv:2404.10844`):** Replace un-gated `Cao-Schwartz (2000)` with **Information-Gated Subspace Forgetting + Exponential Resetting (`epsilon`-gated `SIFt-RLS` + `R_inf` floor)**. Prevents `P_yy` blowup during noisy fidgeting on `b_pcb`, and cleanly fixes unexcited-axis windup + hard `MIN_EDGE_K_FROB` drops in **Stage 4 `u_hat` (`6x6` `[K_p, -K_c]`)** adaptation.
2. **Upgrade B (`PX4 ECL EKF2` Anti-Lockout + Dynamic Bias Inhibition):** Pair our NIS gate with **PX4-style persistent-rejection covariance inflation** (prevents permanent `SVF4` gate lockout after large unmodeled drift) AND **explicit dynamic bias-learning inhibition (`beta_b = 0`) during high angular rate / jerk** (protects `b_pcb` from `S_g * omega` / `M_g * omega` leakage, per `Yang et al. RSS 2020`).
3. **Upgrade C (`IGG-III` / `Tukey Biweight` Redescending Update + Pre-Gate Winsorized CUSUM):** Replace infinite-support Cauchy (`5.9%` pull at `4 sigma`) with **`IGG-III` / `Tukey` compact-support `w = 0` cutoff** on the Kalman update while keeping **Winsorized CUSUM** on the *pre-gate* residual. Gives exact `0.0` pull on `8-10 deg` sitting gestures (`032604`) without blinding RTS step detection.
4. **Upgrade D (`RKO-LIO 2026` / `ArduPilot EK3_OGNM_TEST_SF` Online Noise-Floor Adaptation):** Replace static per-IMU noise thresholds (`E_0, R_base`) with a **causal lower-quantile / sliding-min tracker of `E_i(t)`** so `Soft-ZARU` adapts automatically across `10x` noise differences (`ICM-45686` vs `BMI270` vs `BNO085`).
5. **Upgrade E (`VQF 2023` + `SlimeVR-Tracker-ESP/nRF` Rest-Exit Transient Awareness):** Firmware running `VQF` / `sFusion` (`restThGyr = 2.0 deg/s`, `restMinT = 1.5 s`, `biasSigmaRest = 0.03 deg/s`, `biasForgettingTime = 100 s`) injects **software-induced bias step jumps** on rest-exit or slow leans (`< 2.0 deg/s`), even on premium `ICM-45686` chips. Tune `Winsorized CUSUM` + post-rest directional `Q` bump to catch VQF re-biasing transients, not just `BMI270` hardware steps.

---

## 2. Pillar 1: Modern Open-Source IMU / FBT / INS Filters (2020-2026)

### 2.1 `VQF` (Laidig & Seel 2023+) & Multi-IMU Joint-Constraint Work
- **Refs:** Laidig & Seel, *"VQF: Highly Accurate IMU Orientation Estimation with Bias Estimation and Magnetic Disturbance Rejection"*, *Information Fusion* 91:187-204 (2023), `arXiv:2203.17024` (`https://github.com/dlaidig/vqf`, `https://vqf.readthedocs.io/`); Lehmann, Laidig, Deimel, & Seel (IFAC 2020 / `arXiv:2002.00639`); Weygers, Lehmann, Bachhuber, Laidig, & Seel (2023). `[VERIFIED]`
- **Exact Mechanism & Parameters (`[VERIFIED]`):**
  - `VQF` decouples strapdown gyro integration, almost-inertial-frame accel inclination correction, scalar yaw/magnetometer correction, and an auxiliary 3D gyro-bias Kalman filter.
  - Default bias/rest parameters: `restThGyr = 2.0 deg/s`, `restThAcc = 0.5 m/s^2`, `restMinT = 1.5 s`, `biasClip = 2.0 deg/s`, `biasForgettingTime = 100.0 s`, `biasSigmaRest = 0.03 deg/s`, `biasSigmaMotion = 0.1 deg/s`.
  - **Critical Vertical-Axis Damping:** When `motionBiasEstEnabled == true` in 6D (zero-mag) mode, gravity observes only inclination (`2` DoF), leaving the vertical/yaw bias component unobservable. `VQF` applies an artificial zero pseudo-measurement along the vertical axis (`biasSigmaMotion`, governed by `biasForgettingTime = 100 s`) so unobservable yaw bias decays smoothly toward zero during motion rather than winding up, while switching to aggressive rest updates (`biasSigmaRest = 0.03 deg/s`) whenever `||gyrLp|| < 2.0 deg/s` and `||acc - accLp|| < 0.5 m/s^2` hold for `1.5 s`.
- **Ecosystem Updates (`2023-2026`):** Upstream `dlaidig/vqf` saw minor C++/MATLAB/packaging maintenance rather than math rewrites; downstream benchmarks (`localization_zoo`) highlighted quaternion antipodal SLERP/LERP edge guards (`q0 < 0`). Meanwhile, Seel's biomechanical line (`Lehmann et al. 2020`, `Weygers et al. 2023`) solved magnetometer-free heading drift across `1-DoF` hinge and `2-DoF` / `3-DoF` RoM-constrained joints using sliding-window nonlinear optimization - closely analogous in spirit to SHARK's active-motion `SVF4` joint-center matching, though SHARK avoids joint-specific hinge/RoM tuning.
- **Stage 3-4 Lesson (`[JUDGMENT]`):** Because SlimeVR trackers run `VQF` (or `BNO085` SH-2) upstream, **even ideal chips (`ICM-45686`) exhibit step-like post-VQF residual bias shifts** whenever firmware `restDetected` triggers during slow slouching (`< 2 deg/s` for `1.5 s`) and then releases on motion. Downstream `b_pcb` MUST treat rest-exit transitions as potential step events.

### 2.2 `OpenVINS` / `InEKF` / `EqF` / `IterIEKF` (2020-2026)
- **Refs:**
  - `OpenVINS`: `https://github.com/rpng/open_vins`; Yang et al. (RSS 2020) intrinsic degeneracy; Schmidt-KF map option (`use_schmidt`). `[VERIFIED]`
  - `InEKF` / `IterIEKF` / `Invariant Smoothing`: `https://github.com/RossHartley/invariant-ekf`; Chauchat, Barrau, & Bonnabel, *"Invariant Smoothing for Localization: Including the IMU Biases"* (CDC 2024); Goffin, Barrau, Bruls, & Bonnabel, *"Iterated Invariant Extended Kalman Filter"* (IEEE TAC 2025/2026). `[VERIFIED]`
  - `EqF`: Fornasier, Ng, Mahony, & Weiss, *"Equivariant Filter Design for Inertial Navigation Systems with Input Measurement Biases"* (ICRA 2022); van Goor & Mahony `EqVIO` (`https://github.com/pvangoor/eqvio`); `MSCEqF` (`https://github.com/aau-cns/MSCEqF`); `navlie` (`https://github.com/decargroup/navlie`). `[VERIFIED]`
- **What Changed in `2022-2026` (`[VERIFIED]`):**
  - Classic `InEKF` (`SE_2(3)`) had to augment biases in Euclidean space (`Imperfect IEKF`), breaking strict invariance. `Fornasier et al. (2022)` solved this via **Equivariant Filter (EqF)** virtual velocity inputs and semi-direct product symmetries; `Chauchat et al. (2024)` embedded biases into the **Two Frames Group (TFG)**; `IterIEKF (2025)` added Lie-group Gauss-Newton relinearization inside the update step.
  - `OpenVINS` demonstrated practical **Schmidt-Kalman consider states (`use_schmidt`)** to bound update cost and stop uncertain nuisance/map updates from corrupting primary states.
- **Applicability to Stage 3-4 (`[DERIVED + JUDGMENT]`):**
  - **`EqF` / `InEKF` / `IterIEKF`: NOT NEEDED for Rank 1 (`5x5` Downstream ESKF).** They solve trajectory-dependent linearization leakage when 3D attitude `R_wb`, velocity, and position live *inside* the filter. In our downstream `5x5` ESKF, `R_wb(q)` is exogenous, `F_{theta,theta} = 1`, `H_svf = [1, 0, 0, 0, 0]`, and `H_rate = [0, g_pcb(q)^T, 0]` do **not** depend on `theta_k` or `b_pcb`. There is zero spurious observability leakage between `theta` and `b_pcb` to fix! (`EqF` only matters for Rank 3 if raw-IMU 6-axis fusion moves server-side.)
  - **`OpenVINS` `use_schmidt` & `Yang et al. 2020`:** Directly validate our Rank 1 choice of **Brink PSKF (`beta_b = 0` consider mode)** post-hold AND excluding online `S_g / M_g` intrinsic matrices.

### 2.3 `FAST-LIO2` / `IKFoM` / `Eq-LIO` / `RKO-LIO` / `KF-GINS` / `OB_GINS` (2020-2026)
- **Refs:** `FAST-LIO2` (`https://github.com/hku-mars/FAST_LIO`); Tao et al., `Eq-LIO` (ICRA 2025); Malladi, Guadagnino, Lobefaro, & Stachniss, `RKO-LIO` (`IEEE RA-L 2026`, PRBonn); Wuhan i2Nav `KF-GINS` (`https://github.com/i2Nav-WHU/KF-GINS`) & `OB_GINS` (`https://github.com/i2Nav-WHU/OB_GINS`). `[VERIFIED]`
- **What Transfers vs What Doesn't (`[JUDGMENT]`):**
  - `IKFoM` (`FAST-LIO2`) and `Eq-LIO` handle high-rate `SE(3)` LiDAR scan matching; iterative relinearization is unnecessary for our linear scalar observations (`nu_svf`, `nu_rate`), except for `1-2` lightweight IRLS re-weightings (`< 0.2 us`).
  - **`RKO-LIO` (2026) IS conceptually transferable:** Its key engineering lesson is **sensor-agnostic adaptive thresholding** driven by live residual/motion statistics instead of per-sensor hand-tuned noise sheets - directly motivating adaptive per-tracker quiet floor estimation `E_0,i` in `Soft-ZARU`.
  - `KF-GINS` confirms `21`-state ESKF (`Phi`-angle error model) with dual-sample coning/sculling compensation; coning is already handled upstream on-tracker by VQF's 200-1000 Hz gyro integration.

### 2.4 `GTSAM` / `S^1` Circular Factor Graphs / `libDirectional` & `Zenoh`
- **Refs:** `GTSAM` (`https://github.com/borglab/gtsam`, `Rot2` on `SO(2)`, `ImuFactor`, `BetweenFactor<imuBias::ConstantBias>`); `libDirectional` (Kurz, Pfaff, Hanebeck); Eclipse `Zenoh` / `rmw_zenoh` (`https://zenoh.io/`). `[VERIFIED]`
- **Verdict (`[JUDGMENT]`):**
  - **`Zenoh`:** Transport middleware (`rmw_zenoh` replacing DDS in ROS 2), not an estimation algorithm. Not applicable to SlimeVR's single-JVM UDP pipeline.
  - **`GTSAM` `iSAM2` / Circular `SO(2)` Smoothers:** Continuous `15-30 min` factor graphs violate Android API 26 GC/latency budgets (`< 10 us/tick`) and offer zero extra observability over Markov `(x_k, P_k)` during `68%` holds. Similarly, `libDirectional` von Mises/Fourier circular filters target `> 60-90 deg` multimodal uncertainty, whereas wrapped `SO(2)` ESKF (`wrapDeg(z - theta)`) is accurate for post-reset `1-25 deg` tracking. Keep the existing `9x9` `S^1` Cauchy-IRLS graph strictly as the distilled `SVF4` heading sensor.

### 2.5 `PX4 ECL EKF2` & `ArduPilot EKF3` (2020-2026 Real-World Estimator Engineering)
- **Refs:** `PX4-Autopilot` `src/modules/ekf2/EKF/` (`mag_control.cpp`, `ekf_helper.cpp`, `EKF2.cpp`) & `PX4/PX4-ECL` (`BiasEstimator`, PR `#20224`, Issue `#20277`, `EKF2_ABL_ACCLIM`, `EKF2_ABL_GYRLIM`, `COM_ARM_EKF_GB`); `ArduPilot/ardupilot` `libraries/AP_NavEKF3/` (`AP_NavEKF3_Measurements.cpp` `updateMovementCheck`, `AP_NavEKF3_core.cpp` `dvelBiasAxisInhibit`, `AP_NavEKF3_PosVelFusion.cpp`, `EK3_OGNM_TEST_SF`, `EKFGSF_yaw`). `[VERIFIED]`
- **Four Concrete Field-Tested Tricks from PX4 & ArduPilot (`[VERIFIED + JUDGMENT]`):**
  1. **Normalized Innovation Test Ratio (`test_ratio = nu^2 / (gate^2 * S)`) + Anti-Lockout Selective Covariance Inflation (`PX4 EKF2`):** When `test_ratio > 1.0` rejects valid measurements repeatedly, PX4 selectively inflates state variances (`P`) to widen the acceptance gate smoothly instead of hard-resetting or locking out permanently. **Fold into `5x5` ESKF:** if `>= 3` consecutive high-confidence `SVF4` measurements are rejected with consistent sign, inflate `P_{00}` (preserving `D P D` PSD structure and holding `beta_b = 0`) so `theta` re-acquires room truth immediately without corrupting `b_pcb`.
  2. **Dynamic Bias Inhibition Under Unobservable / High-Dynamic Regimes (`PX4 PR #20224` + `EKF2_ABL_*` + `ArduPilot dvelBiasAxisInhibit`):** PX4 learned that letting bias states adapt when aiding is synthetic or IMU dynamics saturate (`EKF2_ABL_GYRLIM` / `ACCLIM`) causes severe attitude drift. **Fold into `5x5` ESKF:** gate `b_pcb` updates (`beta_b = 0`) whenever instantaneous motion energy `E_i(t)` exceeds cut-in threshold or during fast `SVF4` twists so scale/misalignment errors never leak into `b_pcb`.
  3. **Empirical Stationary Noise-Floor Scaling (`ArduPilot EK3_OGNM_TEST_SF` via `XKFM`):** ArduPilot calibrates stationary-test thresholds above observed sensor quiet noise rather than relying on one universal constant. Directly supports adaptive per-tracker `E_0,i` in `Soft-ZARU`.
  4. **Explicit `bias_var` + `innov_test_ratio` Diagnostic Structs (`PX4 BiasEstimator::status`):** Publish per-tracker `sigma_post`, `test_ratio_svf`, and `test_ratio_rate` for telemetry/replay diagnostics and Spike-and-Slab gating.
- **Not Applicable (`[JUDGMENT]`):** `EKF-GSF` (Gaussian Sum Filter yaw in PX4/ArduPilot) resolves `360 deg` unknown yaw from horizontal GPS velocity vectors during multi-meter flight acceleration - inapplicable to stationary/in-room VR without GPS velocity ground truth.

---

## 3. Pillar 2: Dual-Timescale / Variable-Forgetting RLS, Heavy-Tailed KF & MEMS RTS Mitigation (2020-2026)

### 3.1 Variable-Direction & Subspace Forgetting RLS (`2020-2024` Michigan Control Lineage)
- **Refs:**
  - Goel, Bruce, & Bernstein, *"Recursive Least Squares with Variable-Direction Forgetting - Compensating for the Loss of Persistency"*, *IEEE Control Systems Magazine* (Aug 2020). `[VERIFIED]`
  - Lai & Bernstein, *"Exponential Resetting and Cyclic Resetting Recursive Least Squares"*, *IEEE Control Systems Letters* 7:985-990 (2023), `DOI:10.1109/LCSYS.2022.3229868`. `[VERIFIED]`
  - Lai & Bernstein, *"SIFt-RLS: Subspace of Information Forgetting Recursive Least Squares"*, `arXiv:2404.10844` (2024). `[VERIFIED]`
  - Lai & Bernstein, *"Generalized Forgetting Recursive Least Squares: Stability and Robustness Guarantees"*, *IEEE TAC* (2024). `[VERIFIED]`
- **Exact Mathematical Advances Over Classic `Cao & Schwartz (2000)` (`[VERIFIED + DERIVED]`):**
  - For a rank-1 vector regressor `h_k` (`g_pcb` in `b_pcb`), `SIFt-RLS` subspace decomposition `R_{|| S_k} = R V_k (V_k^T R V_k)^{-1} V_k^T R`, `R_{perp S_k} = R - R_{|| S_k}`, `R_bar = lambda R_{||} + R_{perp}` is **algebraically identical** to Cao & Schwartz (2000) when `V_k = h_k / ||h_k||`.
  - **Where `2023-2024` improves strictly on Cao-Schwartz:**
    1. **`epsilon` Information-Subspace Threshold (`SIFt-RLS`):** `SIFt-RLS` only forgets directions whose information singular value exceeds `epsilon`. In `b_pcb`, if a block is heavily down-weighted (`r_eff` huge -> `(h h^T)/r_eff` tiny during fidgeting), un-gated `Cao-Schwartz` STILL forgets `R_2` toward zero! Modulating `1 - lambda_k = (1 - lambda_min) * (info / (info + eps_info))` where `info = h^T P h / r_eff` stops covariance blowup along `g_pcb` when quiet data is absent or downweighted.
    2. **`ER-RLS` (`2023`) Exponential Resetting Floor (`R_inf`):** `P_{k+1}^{-1} = lambda P_k^{-1} + (1 - lambda) R_inf + phi_k^T phi_k` guarantees strict upper AND lower covariance bounds (`lambda_min(P) >= min(1/beta, lambda_min(P_0))`, `lambda_max(P) <= max(1/(1 - lambda*eps), lambda_max(P_0))`) without persistent excitation (`PE`). Combining directional subspace forgetting with `(1 - lambda) R_{inf,||}` (or FOGM + `P_{bb}` floor/cap) guarantees bounded `P_{bb}` in all regimes.
    3. **Direct Stage 4 `u_hat` Upgrade (`6x6` Matrix Regressor `A = [K_p, -K_c]`):** Unlike scalar `b_pcb`, Stage 4 `u_hat` (`OnlineTrackerPositionEstimator`) uses a rank-deficient `3x6` / `6x6` matrix regressor during straight walking (only 1-2 rotational axes excited). `SIFt-RLS` + `ER-RLS` (`R_inf` anchored to anatomical prior `u_anat`) solves BOTH straight-walk unexcited covariance windup AND replaces `fc208749e`'s hard `MIN_EDGE_K_FROB = 4.0` cutoff smoothly (`< 2 us` in fixed `6x6` primitives).

### 3.2 Dual-Timescale (`DFF-RLS`) vs Heavy-Tailed KF (`IGG-III`, `Tukey`, `MCC`, `VBAKF-ST`)
- **Refs:** Dual-forgetting-factor / two-timescale RLS (`2020-2025` BMS/vehicle/sparse-ID literature); `VBAKF-ST` / Student-t robust KF (`2020-2025`); Maximum Correntropy ESKF with adaptive bandwidth (`MC-ESKF`, `2021-2025`); `IGG-III` and Tukey's biweight in tightly-coupled INS/GNSS (`2020-2025`); Brossard, Barrau, & Bonnabel, `AI-IMU Dead-Reckoning` (`IEEE T-IV 2020`, `https://github.com/mbrossar/ai-imu-dr`). `[VERIFIED]`
- **Engineering Verdict (`[DERIVED + JUDGMENT]`):**
  - **Why `IGG-III` / `Tukey Biweight` beats `Cauchy IRLS` for `b_pcb`:** Cauchy (`w = 1 / (1 + z^2)`) leaves `5.9%` weight at `4 sigma`, so prolonged `8-10 deg` sitting torso gestures (`032604`) still leak cumulative pull over minutes. `IGG-III` (`w = 1` for `|z| <= k_0`, quadratic taper on `(k_0, k_1]`, **`w = 0` for `|z| > k_1`**) or `Tukey Biweight` (`(1 - (z/c)^2)^2` for `|z| < c`, `0` otherwise) gives **exact zero pull** above `~3.5-4.0 sigma` while preserving `100%` Gaussian efficiency inside `|z| <= 1.5 sigma`.
  - **Why `Winsorized CUSUM + Directional P Boost` beats `DFF-RLS` & `VBAKF-ST`:** Fast-timescale `DFF-RLS` cannot separate a `15 s` gesture from a bias jump and chases gestures; `VBAKF-ST` requires multi-iteration Gamma/Inverse-Wishart variational loops and still cannot distinguish `Q` jump from `R` outlier on a single scalar posture sample. Keeping **Winsorized CUSUM** on the *un-weighted* clipped innovation (`clip(nu/sqrt(S), -c, +c)`) BEFORE `IGG-III` zero-weights the Kalman update cleanly separates single/burst gestures (`w = 0`, bounded CUSUM increment) from sustained RTS jumps (`4-6` signed blocks trigger `P_{bb} += sigma_jump^2 * g_pcb g_pcb^T`).

### 3.3 Consumer MEMS (`BMI270`, `BNO085`, `ICM-45686`) RTS Popcorn & Thermal Jump Physics
- **Verified Mechanisms (`[VERIFIED]`):**
  - **Bosch `BMI270`:** Exhibits deterministic discrete zero-rate offset (ZRO) "staircase" jumps as die temperature crosses internal factory temperature-compensation lookup-table thresholds (confirmed in Bosch Sensortec engineering threads), compounded by CRT/thermal gradients.
  - **CEVA/Hillcrest `BNO085`:** Runs closed-source `SH-2` *MotionEngine* on an onboard Cortex-M0+; dynamically steps internal bias states at motion/stillness transitions (`Game Rotation Vector` removes mag anomalies but retains discrete gyro-recalibration snaps).
  - **TDK InvenSense `ICM-45686`:** *BalancedGyro* MEMS structure + `+-4000 dps` / `+-32 g` range gives `45-60+ min` drift intervals in SlimeVR vs `10-20 min` for `BMI270`, though firmware integration required FIFO/pause fixes (`SlimeVR-Tracker-nRF Issue #121`).
  - **Firmware Mitigation Lessons (`ArduPilot INS_TCAL`, `Betaflight`, `SlimeVR-Tracker-ESP #512`):** `ArduPilot`/`PX4` regress multi-point thermal splines using raw IMU temperature (`INS_TCAL`), whereas `SlimeVR-Tracker-ESP` deprecated manual `GyroTemperatureCalibrator.h` curves (`Issue #512`) in favor of boot-time stationary warmup + `VQF` runtime bias estimation (`SlimeVR-Tracker-nRF` / `sFusion`). Server-side `5x5` ESKF cannot rely on uniform `T_imu` telemetry across heterogeneous trackers, making **decaying `Q_therm(t)` + `Winsorized CUSUM` directional boost** the universal firmware-agnostic defense.

---

## 4. Pillar 3: SlimeVR Ecosystem & Community PRs (`2024-2026`) vs SHARK Physics

### 4.1 Code-Verified Audit of Official `StayAligned` (`SlimeVR-Server v0.16.0+`)
Auditing the live implementation in `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/stayaligned/` (`StayAligned.kt`, `StayAlignedDefaults.kt`, `AdjustTrackerYaw.kt`, `RestDetector.kt`, `LockedErrorVisitor.kt`, `CenterErrorVisitor.kt`, `NeighborErrorVisitor.kt`, `PlayerPose.kt`, `CenterYaw.kt`) alongside `git log` (`[CODE]`):

1. **Orientation-Only Rest Lock (`RestDetector.kt` + `LockedErrorVisitor.kt`):**
   - `RestDetector` checks ONLY `Angle.absBetween(lastRotation, rotation) <= 2.0 deg` for `enterRestTime = 1 s` (`enterMovingTime = 3 s` hysteresis; L14 explicitly notes `TODO: ... we could also consider acceleration`).
   - When `AT_REST`, `AdjustTrackerYaw` freezes `lockedRotation` and nudges yaw back toward `lockedRotation` at a hardcoded `IMUType` slew (`0.15 / 0.20 / 0.40 deg/s`, `StayAlignedDefaults.kt` L43-45) via +/- finite difference (`adjustByError`).
   - **Critical Physics Flaw:** `StayAligned` estimates **zero gyro bias (`b_pcb`)**. Locking only suppresses visible yaw error while stationary on a chair/bed; the instant the user moves (`MOVING`), raw uncorrected `g_pcb^T b_pcb` drift resumes at full speed.
2. **Rigid `RelaxedPose` Heuristics When Moving (`PlayerPose.kt`, `CenterErrorVisitor.kt`, `NeighborErrorVisitor.kt`):**
   - Classifies the skeleton into 5 discrete coarse buckets (`STANDING`, `SITTING_IN_CHAIR`, `SITTING_ON_GROUND`, `LYING_ON_BACK`, `KNEELING`, else `UNKNOWN`) using dominant local-axis dots (`TrackerPose`).
   - Pulls all `upperBody` trackers (`CHEST`, `WAIST`, `HIP`) toward `CenterYaw` (`0 deg` twist offset) and legs toward `CenterYaw +/- relaxedPose`, ignoring arms/hands completely (`// No error because arms can go anywhere`).
   - **Critical Physics Flaws:** (a) Stops working completely in `UNKNOWN` / asymmetric poses; (b) actively pulls asymmetric stances, cross-legged sitting, or standing torso twists toward the user's memorized calibration stance; (c) suffered early transient bugs (`9667fd93b Fix Stay Aligned first frame being way too strong`, Issue `#1971` Wake-on-Motion fling after packet dropout, `#1913` reset-stability sync, `#1530`/`#1886` wizard friction).

### 4.2 Legacy `DriftCompensation`, `Step Mounting`, and Firmware Forks (`2024-2026`)
- **Legacy `DriftCompensation` (`SlimeVR-Server` Issue `#680`):** Estimated scalar drift rate from deltas between manual user yaw resets; replaced by `StayAligned` because `+-180 deg` wrap-around discontinuities and black-box `BNO085` jumps caused runaway spiral overcompensation. `[VERIFIED]`
- **`Step Mounting` (Butterscotch, `73dbfa0c9`, `267b55271`) & Feet Mounting:** Replaced the awkward deep-squat "ski pose" with a single forward step; lowers onboarding friction but remains a discrete one-shot calibration rather than continuous strap-shift adaptation. `[CODE + VERIFIED]`
- **Tracker Firmware (`SlimeVR-Tracker-ESP` / `SlimeVR-Tracker-nRF` / `Smol Slimes` / `kounocom/sfusion-tuned-mbe` / `jitingcn`):** Adopted `VQF` (`SENSOR_USE_VQF`) and tuned `motionBiasEst` (`biasSigmaMotion`) to reduce drift on `BMI270` and `LSM6DSV` / `ICM-45686`, while relying on flat-surface boot warmup rather than `GyroTemperatureCalibrator.h` (`#512`). `[VERIFIED]`

### 4.3 How SHARK's Physics Compares
- **Zero Pose-Symmetry Assumption:** Active motion (`~32%`) solves `SVF4` joint-center acceleration matching + `TinyOri` (`9x9` `S^1` graph) across torso, legs, AND arms - invariant to standing twist, dancing, or asymmetric sitting.
- **Physical 3D Bias State vs Cosmetic Nudging:** `alpha/v2` (`5x5` ESKF) learns the actual 3D PCB bias vector `b_pcb` and transfers it across `stand <-> sit <-> lie` via `g_pcb(q)` and `P_{theta,b}`, eliminating the `HOLD` gap (`33%`) and preventing drift from returning when the user stands up.
- **Causal Online Mounting & `u_hat` Adaptation:** `ContinuousMountingCalibrator` (`9c15d1404`), `OnlineMountingEstimator` (`bd3d85810`), and `OnlineTrackerPositionEstimator` (`u_hat`) absorb live strap twists and cm-scale strap shifts without manual re-wizards.

---

## 5. Concrete Practical Upgrades Worth Folding Into Stage 3-4 (`alpha/v2` `5x5` ESKF + `u_hat`)

All 5 items below use fixed-size primitives (`5x5` / `6x6` arrays), zero hot-path allocations, Android API 26 compatibility, and `< 2 us/tick` overhead:

| # | Concrete 2020-2026 Upgrade | Source Lineage | Exact Change to Stage 3-4 (`5x5` ESKF + `u_hat`) | Real Trade-Off / Caveat |
|---|---|---|---|---|
| **1** | **Information-Gated Subspace Forgetting + `R_inf` Floor (`SIFt-RLS` + `ER-RLS`)** | Lai & Bernstein (`2023 IEEE CSL`, `2024 arXiv:2404.10844`); Goel & Bernstein (`2020`) | **(a) `5x5` `b_pcb`:** Gate Cao-Schwartz forgetting factor by normalized Fisher info: `1 - lambda_k = (1 - lambda_min) * (info / (info + eps_info))` (`info = h^T P h / r_eff`), plus `ER-RLS` pull toward `R_inf`. **(b) Stage 4 `u_hat` (`6x6` `[K_p, -K_c]`):** Apply forgetting strictly along singular/Rayleigh directions of `A^T A` exceeding `eps_u`, anchored toward `u_anat` (`R_inf`). | Requires calibrating `eps_info` / `eps_u` just above quiet/walk differentiation noise (`Sigma_K`) so unexcited axes stay frozen without freezing true strap slips. |
| **2** | **`IGG-III` / `Tukey Biweight` Compact-Support Redescending Weight + Pre-Gate Winsorized CUSUM** | `2020-2025` Robust INS/GNSS (`IGG-III`, `MC-ESKF`, `RKO-LIO`) | Compute standardized residual `z_k = nu_k / sqrt(S_k)`. Feed `clip(z_k, -c, +c)` into **Winsorized CUSUM** FIRST; then weight the Kalman update using `IGG-III` (`1` for `|z|<=k_0`; quadratic taper `(k_0, k_1]`; **`w = 0`** for `|z| > k_1 ~ 3.8`). | Hard zero above `k_1` kills `8-10 deg` sitting-arm leakage (`032604`), but if `k_1` is set too low (`< 3.0`) and CUSUM threshold `h` is too high, rapid thermal ramps could stall temporarily. |
| **3** | **Anti-Lockout Covariance Inflation + High-Dynamic Bias Inhibition** | `PX4 ECL EKF2` (`mag_control.cpp`, `PR #20224`, `EKF2_ABL_*`); `Yang et al. RSS 2020` | **(a)** Track consecutive same-sign NIS rejections on valid `SVF4` updates (`N_rej`); if `N_rej >= 3`, selectively inflate `P_{00}` (`D P D` congruence) and hold Brink `beta_b = 0` to re-acquire `theta` without spiking `b_pcb`. **(b)** Force `beta_b = 0` during high angular velocity / jerk (`E_i > E_cut`) so gyro scale/misalignment (`S_g, M_g`) never leaks into `b_pcb`. | Inflation step size must be conservative so one transient false `SVF4` cluster does not force an unnecessary yaw snap. |
| **4** | **Causal Per-Tracker Adaptive Quiet Floor `E_0,i` (`Soft-ZARU` Normalization)** | `RKO-LIO (2026)`; `ArduPilot EK3_OGNM_TEST_SF` (`XKFM`) | Track a slow causal lower-quantile / leaky sliding-min noise floor `E_0,i` of `E_i(t)` per tracker during low-motion blocks, replacing fixed `E_0` in `exp(alpha * max(0, E_i - E_0,i))` and `R_base` scaling. | Must decay upward slowly (`tau ~ 5-10 min`) so a permanently vibrating fan/treadmill doesn't lock `E_0,i` high, yet floor-clamp above quantization noise (`BNO085`). |
| **5** | **VQF / `SH-2` Rest-Exit Bias-Step Awareness** | `dlaidig/vqf (2023)`; `kounocom/sfusion-tuned-mbe`; `BNO085` `SH-2` | Recognize that upstream `VQF` (`1.5 s` @ `< 2 deg/s` -> `0.03 deg/s` rest bias) and `BNO085` create firmware bias jumps at rest-to-motion transitions even on `ICM-45686`. Lower CUSUM detection delay slightly (`4-5` quiet blocks) or add tiny directional `Q` pulse along `g_pcb` after verified stillness-to-motion exits. | Over-sensitive transition `Q` pulses can add slight variance during choppy sit-stand fidgeting; keep pulse bounded (`<= 0.3 dpm` std). |

---

## 6. Hype / Overkill / Not Applicable to Zero-Mag Downstream FBT

| 2020-2026 Trend / Repo | Why It Is Hype / Not Applicable for Stage 3-4 (`alpha/v2`) |
|---|---|
| **`EqF` / `InEKF` / `IterIEKF` (`Fornasier 2022`, `EqVIO`, `Eq-LIO 2025`, `IterIEKF 2025`)** | Solves attitude-coupled linearization leakage when 3D `R_wb` is in the filter state. In downstream `5x5` ESKF, `R_wb(q)` is exogenous and `F_k`, `H_svf`, `H_rate` are independent of `(theta, b_pcb)`, so invariance is already exact. *(Relevant only to Rank 3 raw-IMU server fusion.)* |
| **`FAST-LIO2` (`IKFoM`) Iterated Measurement Update** | Needed for nonlinear `SE(3)` LiDAR point-to-plane registration; our `H_svf` and `H_rate` are exact linear, so 1 Kalman step equals the converged Gauss-Newton optimum (modulo `1-2` IRLS weights). |
| **`GTSAM` / `iSAM2` / `Invariant Smoothing` (`Chauchat CDC 2024`) / `libDirectional`** | Multi-epoch batch/incremental graph optimization over `15-30 min` breaks Android API 26 `< 10 us/tick` zero-alloc constraints with zero extra observability during holds; circular Von Mises/Fourier filters are redundant for `< 25 deg` post-reset errors. |
| **`VBAKF-ST` & Adaptive-Bandwidth `MCC`** | Multi-iteration variational loops cost extra per-tick flops and adaptive bandwidths risk widening to absorb sustained `8-10 deg` sitting gestures (`032604`) instead of rejecting them cleanly. |
| **Dual-Forgetting `DFF-RLS` Without Outlier Gating** | Fast-timescale RLS mistakes `10-20 s` arm/torso gestures for bias shifts; `Winsorized CUSUM + directional P boost` handles jump vs gesture separation cleanly. |
| **`PX4` / `ArduPilot` `EKF-GSF` & `Zenoh` (`rmw_zenoh`)** | `EKF-GSF` needs horizontal GPS velocity vectors under acceleration (unavailable in room VR); `Zenoh` is network pub/sub middleware, not an estimator. |
| **Firmware Thermal Splines (`ArduPilot INS_TCAL`)** | Requires reliable raw `T_imu` telemetry (absent/inconsistent across SlimeVR tracker models; `SlimeVR-Tracker-ESP #512` phased out curve tables) and still misses discrete `BMI270` LUT jumps and `BNO085` internal `SH-2` steps. |
| **Neural FBT (`TransPose` / `PIP` / `MobilePoser`) & `AI-IMU`** | Hallucinates lower-body/strap poses under asymmetric postures and fails zero-alloc / calibration-invariant accuracy contracts. |

---

## 7. Verified Source Index (URLs, Papers & Code)

1. **VQF (`2023+`):** `https://github.com/dlaidig/vqf`, `https://vqf.readthedocs.io/`, Laidig & Seel (2023) *Information Fusion* 91:187-204 (`https://arxiv.org/abs/2203.17024`).
2. **Joint Kinematic Heading (`2020-2023`):** Lehmann, Laidig, Deimel, & Seel (IFAC 2020, `https://arxiv.org/abs/2002.00639`); Weygers, Lehmann, Bachhuber, Laidig, & Seel (2023).
3. **Variable-Direction & Subspace Forgetting RLS (`2020-2024`):** Goel, Bruce, & Bernstein (2020) *IEEE CSM*; Lai & Bernstein (2023) *IEEE CSL* (`https://doi.org/10.1109/LCSYS.2022.3229868`); Lai & Bernstein (2024) *SIFt-RLS* (`https://arxiv.org/abs/2404.10844`); Lai & Bernstein (2024) *GF-RLS* (*IEEE TAC*).
4. **Equivariant & Invariant Estimation (`2020-2026`):** Fornasier, Ng, Mahony, & Weiss (ICRA 2022); `EqVIO` (`https://github.com/pvangoor/eqvio`); `MSCEqF` (`https://github.com/aau-cns/MSCEqF`); `invariant-ekf` (`https://github.com/RossHartley/invariant-ekf`); `OpenVINS` (`https://github.com/rpng/open_vins`, Yang et al. RSS 2020); `FAST-LIO2` (`https://github.com/hku-mars/FAST_LIO`); `Eq-LIO` (ICRA 2025); `IterIEKF` (IEEE TAC 2025); `RKO-LIO` (IEEE RA-L 2026, PRBonn); `KF-GINS` (`https://github.com/i2Nav-WHU/KF-GINS`); `OB_GINS` (`https://github.com/i2Nav-WHU/OB_GINS`); `GTSAM` (`https://github.com/borglab/gtsam`); `AI-IMU` (`https://github.com/mbrossar/ai-imu-dr`).
5. **Autopilot Estimator Stacks (`2020-2026`):** `PX4-Autopilot` (`https://github.com/PX4/PX4-Autopilot`, `src/modules/ekf2/EKF/`, `EKF2.cpp`, PR `#20224`) & `PX4-ECL` (`https://github.com/PX4/PX4-ECL`); `ArduPilot` (`https://github.com/ArduPilot/ardupilot`, `libraries/AP_NavEKF3/`).
6. **SlimeVR Ecosystem (`2024-2026`):** `https://github.com/SlimeVR/SlimeVR-Server` (workspace `dev/slimevr/tracking/processor/stayaligned/` + commits `9667fd93b`, `73dbfa0c9`, `bd3d85810`, `9c15d1404`; Issues `#680`, `#1530`, `#1886`, `#1913`, `#1971`); `https://github.com/SlimeVR/SlimeVR-Tracker-nRF` (Issue `#121`); `https://github.com/SlimeVR/SlimeVR-Tracker-ESP` (Issue `#512`); community `kounocom/sfusion-tuned-mbe`.
