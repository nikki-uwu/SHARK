# Pillar 1 Synthesis: Multi-Body Kinematic/Dynamics Kalman Filters, Adaptive-R(t) Observers, and Real-World GitHub Engineering Lessons

**Track:** `exp_kalman_multibody_filter` (Pillar 1: Literature + GitHub Projects/Issues Deep-Dive)
**Target System:** Strictly causal (`0.00 ms` lag during clean tracking), zero-bone-stretch (`0.000000 mm`, pure `SO(3)` unit rotations via `Bone.setRotationRaw()`), zero-sphere, non-binary-lock live pose filter for 6/7/9-IMU (`ICM-45686` @ `100 Hz` packets ZOH-sampled at `160-200 Hz`) + 6-DoF Quest Pro HMD in `SlimeVR-Server` (`Filtering = OFF`, zero-alloc Kotlin API 26, `< 30 us/tick` total pipeline budget alongside `M2c` `AnalyticalSmoothSpine`).

> **Epistemic Basis Key:**
> - `[LITERATURE]` = Peer-reviewed robotics, control theory, aerospace, or biomechanics publication verified via web search.
> - `[GITHUB]` = Real open-source repository, issue, PR, or source module (`SlimeVR`, `VQF`, `PX4`, `ArduPilot`, `robot_localization`, `LG-CEKF`, `OpenSense`, `NimblePhysics`, `invariant-ekf`).
> - `[PRIOR_VERDICT]` = Established result or hard NO-GO from `NIKKI_DISSECTION_PATTERNS.md` and `BLIND_SPOTS_AND_PRIOR_VERDICTS.md`.
> - `[DERIVATION]` = Mathematical formulation synthesized here for Round 1 testing (hypothesis until empirically verified on the 6-recording corpus).

---

## 1. Non-Negotiable Constraints Carried Over from Pillar 0 & Prior Verdicts

From `NIKKI_DISSECTION_PATTERNS.md` and `BLIND_SPOTS_AND_PRIOR_VERDICTS.md` `[PRIOR_VERDICT]`, any candidate architecture in `exp_kalman_multibody_filter` MUST respect these proven hard laws:
1. **`0.000000 mm` Bone Stretch:** Pure `SO(3)` rotations only (`setRotationRaw()`); never mutate `offsetWorldY` or call `Bone.setRotation()` post-offset.
2. **`0.00 ms` Clean Tracking Lag:** `Filtering = OFF` stays untouched; clean consistent motion MUST pass through with exact `K = I` (`0.00 ms` phase lag), never a blanket `50-125 ms` moving average or delayed HMD.
3. **Zero Double-Integrated 3D Spheres:** `2-5 s` free-run diverges `54-308 cm`; even `0.75 s` spheres (`D2_B2` in `M0`) imposed `150-250 ms` entry delay and let `pLanded` follow whipped limbs outward (`RTH_wiggle_active` worsened `46.6 -> 50.1 deg`).
4. **No Huber / No Tukey Loss:** Huber's linear `+/- k` tail drags clean bones toward a squished IMU; Tukey (`w = 0`) risks permanent unlock deadlock if the held bone drifts. Use bounded redescending smooth weights (`Student-t` / `Cauchy` / `Welsch` / `MCC`) with a small non-zero gain floor (`K_min ~ 1-5%`) or bounded `R_max`.
5. **No Naive 2nd-Derivative `R_meas` (`alpha = d(omega)/dt`):** `14 Hz Crit2` 2nd differentiation blows up on `100 Hz` ZOH packet steps (`162 Hz` server ticks) and heel-strike impacts (`105837_Walk1` spiked to `10.99 m/s^2`).
6. **Lying/Curled Posture Preservation & Zero Deadlock:** Never pull toward `rel_0 = I` or vertical HMD/gravity when lying/propped (`065729` had `HP-WA = 24 deg`, `WA-CH = 42-65 deg`, causing `poseAgreeEma = 0` and `15-33 s` locks).
7. **Wireless Dropout Hygiene & `6T`/`9T` Parity:** Enforce `~60-65 ms` post-stale cooldown after `age_ms > 20-35 ms` dropouts, check intermediate nodes (`WAIST`, `THIGHS`) on skip edges, keep `6T` (`!hasSeparateWaist`) safe from `rBody[HIP] = CHEST` corruption, and keep zero upstream feedback into `OnlineStrapSelfID` / `AutoHeadingRecovery` / `VQF`.
8. **Runtime Budget:** Baseline full pipeline at `d43de082e` is `25.995 us/tick` (including old `LivePoseDisagreementGuard` + `M2c`); replacement filter should target **`<= 10-15 us/tick`** (zero heap allocation, Android API 26 safe).

---

## 2. Academic Robotics, Biomechanics & Robust Filtering Literature

### 2.1 Articulated Multi-Body `SO(3)` / Lie-Group Kalman Filters for Sparse IMUs

1. **Sola, J. (2017).** *"Quaternion kinematics for the error-state Kalman filter."* arXiv:1711.02508. `[LITERATURE]`
   - Canonical minimal-dimension `so(3)` tangent-space Error-State Kalman Filter (ESKF / MEKF): splits true orientation `R = R_nom * Exp(dtheta)` (right-invariant / body-frame error) or `R = Exp(dtheta) * R_nom` (left-invariant / world-frame error), keeping `3x3` tangent covariances strictly minimal, singularity-free, and unit-norm preserving.
   - Crucial engineering rule: after every measurement injection `R <- R * Exp(dtheta)`, apply the reset Jacobian `G = I - 0.5 * [dtheta]_x` to `P` (or keep `P` diagonal/isotropic when `||dtheta||` is small) so covariance remains consistent on the manifold.
2. **Sy, L. W., Lovell, N. H., & Redmond, S. J. (2020).** *"Estimating Lower Limb Kinematics using a Lie Group Constrained Extended Kalman Filter with a Reduced Wearable IMU Count."* IEEE BioRob 2020 (arXiv:1910.12926). `[LITERATURE]`
   - Formulates multi-segment human limb states directly on matrix Lie groups (`SE(3)` / `SO(3)`), enforcing rigid bone lengths and anatomical joint constraints as pseudo-measurements in an iterated constrained EKF (LG-CEKF).
   - **Takeaway for SlimeVR:** Modeling states on `SO(3)` kinematic trees guarantees exact `0.000000 mm` bone stretch by construction; however, Sy's full `SE(3)` coupled state vector with ZUPT/flat-floor assumptions fails when users lie on beds/couches (`[PRIOR_VERDICT]` against flat-floor `y = 0` assumptions). Restricting the filter state purely to **parent-relative `SO(3)` rotations** eliminates position drift and flat-floor bias completely.
3. **Kok, M., Hol, J. D., & Schon, T. B. (2014).** *"An optimization-based approach to human body motion capture using inertial sensors."* IFAC World Congress 2014; and **Schepers, M., Giuberti, M., & Bellusci, G. (2018).** *"Xsens MVN: Consistent Tracking of Human Motion Using Inertial Sensing."* Xsens Technical Whitepaper. `[LITERATURE]`
   - Demonstrates that rigid-body joint-center constraints across adjacent IMUs couple segment orientations without magnetometers and reject local disturbances. Xsens MVN separates segment kinematics from contact/biomechanical constraints, but offline/windowed MAP (Kok 2014) introduces lookahead latency unacceptable for `0.00 ms` live VR.
4. **Joukov, V., Bonnet, V., Karg, M., Venture, G., & Kulic, D. (2017/2018).** *"Rhythmic Extended Kalman Filter for Gait Rehabilitation Motion Estimation and Segmentation"* / Constrained EKF for articulated chains; **Tagliapietra, L. et al. (2018)** (wearable IMU inverse kinematics & OpenSim validation). `[LITERATURE]`
   - Confirms that joint-space parameterization (`q_rel` on the kinematic tree) drastically reduces state dimensionality and automatically couples distal segments to proximal parent motion without spring-stretch artifacts.

### 2.2 Eliminating `alpha = d(omega)/dt` & 3D Spheres: Velocity-Level & Momentum-Observer Kinematic Constraints

5. **Seel, T., Raisch, J., & Schauer, T. (2014).** *"IMU-Based Joint Angle Measurement for Gait Analysis."* *Sensors*, 14(4), 6891-6909; **Olsson, F., Kok, M., Seel, T., & Halvorsen, K. (2020).** *"Robust Plug-and-Play Joint Axis Estimation Using Inertial Sensors."* *Sensors*, 20(12), 3534; **Weygers, I. et al. (2020).** *"Drift-Free Inertial Sensor-Based Joint Kinematics for Long-Term Arbitrary Movements."* *IEEE Sensors Journal*. `[LITERATURE]`
   - Exact rigid-body joint-center acceleration identity for adjacent segments `(p, c)` sharing joint `J` at lever arms `u_p = R_p r_p` and `u_c = R_c r_c`:
     `a_p + alpha_p x u_p + omega_p x (omega_p x u_p) = a_c + alpha_c x u_c + omega_c x (omega_c x u_c)`
     i.e., `(a_c - a_p) = K(omega_p, alpha_p) u_p - K(omega_c, alpha_c) u_c`, with `K(omega, alpha) = [alpha]_x + [omega]_x^2`.
   - **Critical limitation proven in literature & Pillar 0:** Computing `alpha = d(omega)/dt` directly from noisy/ZOH MEMS gyros amplifies high-frequency steps and impacts.
6. **Taetz, B. et al. (2023/2024).** *"JointTracker: Real-time inertial kinematic chain tracking with joint position estimation."* `[LITERATURE]`
   - Explicitly demonstrates that replacing offline acceleration-level joint constraints with **time-integrated velocity-level joint connection models** removes the dependence on noisy angular acceleration `alpha`, dramatically improving real-time stability.
7. **De Luca, A., & Mattone, R. (2005).** *"Sensorless Robot Collision Detection and Hybrid Force/Motion Control"* (ICRA 2005); **Haddadin, S., De Luca, A., & Albu-Schaffer, A. (2017).** *"Robot Collisions: A Survey on Detection, Isolation, and Identification."* *IEEE Trans. Robotics*, 33(6), 1292-1312. `[LITERATURE]`
   - **Generalized Momentum Observer:** Eliminates joint acceleration `q_ddot` from external-force/collision detection via a 1st-order integral observer (`r_dot = K_o (tau_ext - r)`), giving an exact 1st-order LPF of external impact torque with **zero numerical differentiation** and automatic exponential decay to zero once contact ends.
   - **Key Adaptation to Articulated IMU Chains `[DERIVATION]`:** Differentiating the rigid link vector `p_c - p_p = u_p - u_c` ONCE gives the exact velocity identity `v_c - v_p = omega_p x u_p - omega_c x u_c =: v_fk`. Integrating `a_c - a_p = d(v_fk)/dt` through a matched 1st-order leaky integrator `1 / (s + 1/tau_m)` (`tau_m ~ 40-60 ms`) yields:
     `z_acc(t) = [1 / (s + 1/tau_m)] (a_c - a_p)`
     `z_fk(t)  = [s / (s + 1/tau_m)] v_fk = v_fk(t) - LPF_tau(v_fk)(t)`
     `r_mom(t) = z_acc(t) - z_fk(t) == 0` on rigid motion!
   - **Why this is the exact "Radar Doppler vs Range-Rate" operator Nikki asked for:**
     - **Zero `alpha = d(omega)/dt`** (zero 2nd-derivative ZOH blowup).
     - **Zero double integration** (zero `O(t^2)` 3D sphere drift; a `0.7 deg` VQF tilt bias `0.12 m/s^2` saturates at `tau_m * 0.12 = 0.006 m/s`).
     - **Zero differential group delay** (both channels share exact transfer pole `1 / (s + 1/tau_m)`).
     - **Instant `10-20 ms` poke response** (a sharp hand poke jumps `omega_i` -> `z_fk` immediately while neighbor `a_p` / `v_HMD` stays flat!).
     - **Zero static lying bias** (at rest, both `z_acc` and `z_fk` decay cleanly to `0.000` in `~3 * tau_m` regardless of bed/pillow posture!).

### 2.3 Robust Adaptive-`R(t)` / Heavy-Tailed Kalman Filters & Soft-Tissue Artifact (STA) Rejection

8. **Agamennoni, G., Nieto, J. I., & Nebot, E. M. (2011/2012).** *"An Outlier-Robust Kalman Filter"* (ICRA 2011) & *"Approximate Inference in State-Space Models With Heavy-Tailed Noise"* (*IEEE Trans. Signal Processing*, 2012); **Roth, M., Ozkan, E., & Gustafsson, F. (2013).** *"A Student's t Filter for Heavy Tailed Process and Measurement Noise"* (ICASSP 2013). `[LITERATURE]`
   - Models impulsive outliers and non-Gaussian Soft-Tissue Artifacts (STA) via a Student-t normal-variance-mixture: `R_eff = R_0 / lambda`, where the auxiliary precision weight is `lambda = (nu + m) / (nu + d^2)` and `d^2 = r^T S^{-1} r` is the squared Mahalanobis distance.
   - **Behavior:** For large `d^2`, `R_eff` scales quadratically with `d` (giving a redescending influence function like Cauchy/Welsch rather than Huber's dragging linear tail!), while remaining strictly positive and smooth (`C^inf`).
9. **Huang, Y., Zhang, Y., Wu, Z., Li, N., & Chambers, J. (2017/2018).** *"A Novel Robust Student's t-Based Kalman Filter"* (*IEEE TAES*, 2017) & *"A Novel Adaptive Kalman Filter with Inaccurate Process and Measurement Noise Covariance Matrices"* (*IEEE TAC*, 2018). `[LITERATURE]`
   - Uses Variational Bayesian (VB) fixed-point updates (Inverse-Wishart / Gamma priors) to jointly track time-varying measurement covariance `R_k` and state `x_k` online.
   - **Critical practical caution:** Pure VB-AKF runs `N_iter = 5..10` iterations per tick and forgets past `R_k` via `rho in (0.9, 1.0)`. For a `< 30 us/tick` VR loop, only 1-2 scalar/diagonal VB-style updates or closed-form Student-t/Welsch covariance inflation with explicit `[R_min, R_max]` and `[P_min, P_max]` bounds are safe.
10. **Chang, G. (2014).** *"Robust Kalman filtering based on Mahalanobis distance as outlier judging criterion."* *Journal of Geodesy*, 88, 391-401. `[LITERATURE]`
    - Directly solves for an inflation factor `kappa >= 1` on `R_eff = kappa * R_0` **ONLY when** the squared Mahalanobis innovation exceeds a chi-squared deadzone threshold (`d^2 > chi^2_alpha`), leaving `kappa = 1` (untouched optimal update) inside the deadzone!
    - **Key insight for `0.00 ms` lag:** Combining Chang's chi-squared deadzone with `R_0 = 0` inside the deadzone yields **exact `K = I` (`0.00 ms` lag) on clean frames** and smooth continuous inflation `R_eff(d) > 0` above the deadzone!
11. **Chen, B., Liu, X., Zhao, H., & Principe, J. C. (2017).** *"Maximum Correntropy Kalman Filter."* *Automatica*, 76, 70-77. `[LITERATURE]`
    - Replaces MMSE with Gaussian-kernel Maximum Correntropy Criterion (`G_sigma(e) = exp(-||e||^2 / (2 sigma^2))`), naturally yielding Welsch-like redescending measurement inflation `R_eff = R_0 / G_sigma(e)`.
    - **Failure warning from literature:** Fixed tight kernel bandwidth `sigma` causes **filter freeze / kernel collapse** (`G_sigma -> 0` -> `K -> 0` permanently) after a large step maneuver unless `G_sigma` is lower-bounded (`w_min > 0`) or `sigma` adapts.
12. **Ting, J.-A., Theodorou, E., & Schaal, S. (2007).** *"A Kalman Filter for Robust Outlier Detection."* IEEE/RSJ IROS 2007. `[LITERATURE]`
    - Incremental variational EM assigning per-sample continuous trust weights `w_i in (0, 1]` without manual binary gating; highlights that continuous smooth weighting prevents binary mode-chatter near thresholds.
13. **Laidig, D., & Seel, T. (2023).** *"VQF: Highly Accurate IMU Orientation Estimation with Bias Estimation and Magnetic Disturbance Rejection."* *Information Fusion*, 91, 187-204 (arXiv:2203.17024). `[LITERATURE]`
    - Proves two architectural gems directly reusable here: (a) filtering acceleration in an **almost-inertial frame** prevents rotational motion from contaminating linear accel gravity separation; (b) **decoupling inclination (gravity-observable pitch/roll) from heading (unobservable yaw)** avoids cross-axis corruption during disturbances.

### 2.4 Zero-Lag / Loose Filtering, Rotational Impedance & Non-Linear Differentiators

14. **Casiez, G., Roussel, N., & Vogel, D. (2012).** *"1 Euro Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems."* ACM CHI 2012 (adapted to `SO(3)` via angular speed `||Log(q_{k-1}^T q_k)|| / dt` and geodesic `Slerp`). `[LITERATURE]`
    - Standard `1-Euro` raises cutoff frequency when speed increases (`f_c = f_min + beta * |omega|`), which is the **EXACT OPPOSITE** of what we want for pokes! During a sharp hand poke, `|omega|` is HIGH, so `1-Euro` would pass the poke straight through while adding lag to slow clean movements. We instead need an **Inverted Consistency-Gated 1-Euro / Deadzoned Adaptive-`R` Law**: `K = 1.0` (`0 ms` lag) whenever kinematic consistency holds (fast OR slow!), and `K` drops ONLY when `|omega|` is **uncorroborated** by neighbor IMUs/HMD (`r_mom` high)!
15. **Andrews, S., Huerta, I., Komura, T., Sigal, L., & Mitchell, K. (2016).** *"Real-time Physics-based Motion Capture with Sparse Sensors."* ACM/EG Motion in Games (MIG 2016); **Featherstone, R. (2008).** *Rigid Body Dynamics Algorithms*. `[LITERATURE]`
    - Uses physical joint-space dynamics and rotational PD impedance (`tau = k_p Log(R^T R_target) + k_d (omega_target - omega)`) so tracked segments behave like damped articulated bodies rather than teleporting kinematics. Guarantees `C^1` velocity continuity (zero angular step snaps) and respects rigid bone lengths identically.
16. **Han, J. (2009).** *"From PID to Active Disturbance Rejection Control."* *IEEE Trans. Industrial Electronics*, 56(3), 900-906 (Nonlinear Tracking Differentiator, TD); **Levant, A. (1998/2003)** Super-Twisting Observer (STO). `[LITERATURE]`
    - Useful if angular acceleration is ever needed, because Han's TD avoids linear filter overshoot on ZOH steps; however, our velocity-level Generalized Momentum residual (`r_mom`) eliminates the need for `alpha = d(omega)/dt` altogether, avoiding both HGO peaking and discrete STO chattering on `100 Hz` IMU white noise.

---

## 3. Real GitHub Repositories, Issues, PRs & Battle-Tested Engineering Pitfalls

### 3.1 Verified GitHub Repositories & Issues

| Repository / Issue | URL | Real-World Failure Mode / Lesson Extracted |
|---|---|---|
| **`SlimeVR/SlimeVR-Server` Issue #1971** ("Huge Sudden Tracker Position Flinging After Wake-on-Motion caused by Stay Aligned") | https://github.com/SlimeVR/SlimeVR-Server/issues/1971 | `[GITHUB]` Prolonged packet dropout / WOM sleep caused elapsed-time baseline & angle wrap-around failure, flinging limbs violently on wakeup. **Lesson:** Any adaptive filter MUST freeze/reset differential states during stale gaps and apply a `~60-65 ms` post-stale mute upon first resumed packet! |
| **`SlimeVR/SlimeVR-Server` Issue #1964** ("Mounting reset leaves leg pose stale + proposal for a deadzone filter") & **#1323** | https://github.com/SlimeVR/SlimeVR-Server/issues/1964 | `[GITHUB]` Users hate global lag from smoothing; deadzone/smoothstep filters were proposed specifically to avoid adding latency during normal motion while suppressing localized nuisance motion (e.g., chest breathing) without threshold snaps. |
| **`SlimeVR/SlimeVR-Server` PR/Issue #902** ("Improve tracker filtering on low TPS") & Dynamic Hybrid Rotation Filter | https://github.com/SlimeVR/SlimeVR-Server/pull/902 | `[GITHUB]` Fixed-tick filters break when trackers run at variable/lower TPS (50-100 Hz packets read on a ~162 Hz server loop). ZOH duplicate packets make naive `dR/dt` alternate between `0` and `1.6x` spikes! **Lesson:** Differentiate `R_meas` ONLY on fresh packet arrival timestamps (`dt_fresh`) or use raw gyro `omega`, and formulate all decay/integration gains as exact `exp(-dt / tau)` variable-`dt` laws! |
| **`SlimeVR/SlimeVR-Server` Issue #1306** (Lying/couch orientation & resets) | https://github.com/SlimeVR/SlimeVR-Server/issues/1306 | `[GITHUB]` Users routinely play lying on beds/couches; upright-biased heuristics or vertical gravity templates break horizontal/reclined postures. |
| **`dlaidig/vqf`** (Laidig & Seel VQF C++/Python/MATLAB) | https://github.com/dlaidig/vqf | `[GITHUB]` Proves decoupled 6D inclination + adaptive disturbance rejection runs ultra-fast (`< 1 us/sensor`) without full covariance matrices, and tracks disturbance state cleanly with asymmetric attack/recovery without permanent lockup. |
| **`lsy3/lg-cekf`** (Luke Sy Lie Group Constrained EKF) | https://github.com/lsy3/lg-cekf | `[GITHUB]` Reference implementation of `SO(3)`/`SE(3)` Lie-group kinematic-chain EKF with biomechanical joint constraints; confirms tangent-space retraction avoids quaternion drift and bone stretch. |
| **`PX4/PX4-Autopilot` `src/modules/ekf2/`** (`EKF2.cpp`, `increaseVarianceIfNeeded`, innovation `test_ratio`) | https://github.com/PX4/PX4-Autopilot/tree/main/src/modules/ekf2 | `[GITHUB]` Battle-tested aerospace EKF2 lesson: hard binary gating (`test_ratio > 1.0` -> drop measurement forever) causes **permanent filter lock-out** once the predicted state drifts outside the gate! PX4 solved this via `increaseVarianceIfNeeded` (bounded covariance inflation) + controlled graceful recovery so a temporarily rejected sensor can always re-enter without a violent snap. |
| **`ArduPilot/ardupilot` `AP_NavEKF3_PosVelFusion.cpp`** (Issues #7713, #16844, #20025, #18169, #32868) | https://github.com/ArduPilot/ardupilot | `[GITHUB]` Real field bugs: (1) prolonged idle/disarmed periods cause unmeasured covariance inflation (#18169 -> false pre-arm roll/pitch fails); (2) abrupt acceptance of a stale/recovered sensor after a glitch causes massive position jumps or emergency yaw reset loops (#7713, #16844, #20025, #32868). **Lesson:** Bound `P` strictly (`[P_min, P_max]`), never snap-reset `R_eff -> 0` in 1 tick after an outlier ends, and mute stale resumptions! |
| **`cra-ros-pkg/robot_localization`** (`mahalanobis_thresh`, covariance explosion issues) | https://github.com/cra-ros-pkg/robot_localization | `[GITHUB]` Classic covariance explosion failure: when a state variable is unmeasured or continuously rejected by Mahalanobis gating, `P` grows unboundedly (`P += Q*dt`), poisoning cross-coupled states and causing sudden violent jumps the instant a measurement passes again. **Lesson:** Use decoupled or strictly trace/diagonal-bounded `P` + directional/leaky covariance clamping! |
| **`RossHartley/invariant-ekf`** & **`artivis/kalmanif`** | https://github.com/RossHartley/invariant-ekf , https://github.com/artivis/kalmanif | `[GITHUB]` Clean C++ implementations of Lie-group InEKF / manifold EKF; highlight importance of consistent tangent-space reset when updating large rotation innovations on `SO(3)`. |
| **`opensim-org/opensim-core` (OpenSense)** & **`keenon/nimblephysics`** | https://github.com/opensim-org/opensim-core , https://github.com/keenon/nimblephysics | `[GITHUB]` Full-body nonlinear IK/physics solvers achieve ~60-90 Hz with ~50+ ms latency on desktop CPUs - **too slow** (`> 10 ms/tick`) for our `< 30 us/tick` live Kotlin budget, confirming we must use closed-form `O(N)` analytical / diagonal-block `SO(3)` observers rather than iterative full-body optimization! |

### 3.2 Six Practical Engineering Pitfalls & Mandatory Defenses

1. **Pitfall 1: Adaptive-`R` Covariance Windup & Collapse** `[LITERATURE + GITHUB]`
   - *Failure:* With `R_0 = 0` during clean frames, `K = I` collapses `P^+ = (I - K) P^- = 0`. Conversely, during a 2 s continuous wiggle (`R_eff = R_max`), `P^- = P^+ + Q*dt` grows linearly until `P^- >> R_max`, driving `K = P^-/(P^- + R_max) -> 1` and letting the wiggle leak right back in!
   - *Defense:* Enforce strict per-node/per-axis bounds `P_min <= P_i <= P_max` (or steady-state leaky covariance `P_i^- = clamp(lambda_p * P_i^+ + Q_i * dt, P_min, P_max)` with `lambda_p = exp(-dt / tau_p)`), so `K_min = P_max / (P_max + R_max)` stays predictably pinned in `[0.015, 0.05]` throughout an active wiggle, while `P_min > 0` prevents zero-covariance lockup.
2. **Pitfall 2: ZOH Packet Differentiation Staircasing (`100 Hz` IMU @ `162 Hz` Server)** `[PRIOR_VERDICT + GITHUB]`
   - *Failure:* Differentiating `R_meas` every server tick (`dt ~ 6.17 ms`) produces alternating `0` (duplicate ZOH tick) and `~1.6x` step spikes (new `10 ms` packet arrival), injecting high-frequency garbage into `v_fk = omega x u`.
   - *Defense:* Prefer IMU firmware gyro `omega_i` when available; if deriving `omega_i` from `R_meas`, update `omega_i` **ONLY on fresh packet arrivals** using exact packet delta `dt_fresh = (t_pkt - t_prev_pkt)` (clamped to `[4 ms, 40 ms]`) and hold smoothly between arrivals. Gate `r_mom,e` with a `65 ms` post-stale cooldown whenever any endpoint OR intermediate node (`WAIST`, `THIGHS`) had `age_ms > 30 ms`.
3. **Pitfall 3: 1-Tick Snap-Back Chatter When `d_phys` Drops Below Deadzone** `[PRIOR_VERDICT + GITHUB]`
   - *Failure:* If `R_eff(t)` is a purely algebraic memoryless function of instantaneous `r_mom(t)`, then at every mid-wiggle zero-crossing (`omega_i = 0`) or slow thigh lift boundary, `R_eff` drops `R_max -> 0` in 1 tick (`K: 0.02 -> 1.0`), snapping the bone `15-30 deg` in a single frame (`5-25 Hz` chatter!).
   - *Defense:* Separate the **instantaneous contradiction energy** `E_i(t)` (protected by a short `~80-120 ms` causal peak-hold/envelope across wiggle zero-crossings) from the **log-covariance inflation state** `rho_i(t) = ln(1 + R_eff,i / P_ref)` with **fast attack** (`tau_att ~ 10-20 ms`, or immediate jump when `E_i` spikes) and **smooth `C^1` relaxation** (`tau_rel ~ 120-250 ms` when consistent, capped max angular slew on recovery)! Zero binary state transitions, zero 1-tick snap-back!
4. **Pitfall 4: Orientation Drift When Attenuating Angular Velocity vs Filtering `R` Directly** `[LITERATURE]`
   - *Failure:* If a filter attenuates `omega_meas` (`omega_filt = w * omega_meas`) and open-loop integrates `R_hat <- R_hat * Exp(omega_filt * dt)`, the integrated `R_hat` accumulates a **permanent static offset** even after a brief poke ends!
   - *Defense:* Always anchor the innovation to the **measured orientation `R_meas`** (via parent-relative geodesic error `e_R = Log(R_pred^T R_meas)`), NEVER pure open-loop gyro attenuation! With non-zero floor `K_min > 0` (and smooth recovery of `R_eff -> 0` once `r_mom` quiets down), `R_hat` ALWAYS converges back to exact `R_meas` with zero permanent offset!
5. **Pitfall 5: Yaw vs Roll/Pitch Decoupling & Gravity Preservation** `[LITERATURE + PRIOR_VERDICT]`
   - *Failure:* Pulling a damped torso toward HMD vertical or mixing `HIP` roll/pitch into `51 cm` shin vectors ruins lying/propped poses (`065729` `47-65 deg` HMD rip). Conversely, IMUs already have gravity-accurate pitch/roll from VQF (`~1 deg`), whereas yaw is only neighbor-referenced.
   - *Defense:* Parent-relative prediction `R_pred,i = R_hat,p(t) * R_rel,i(t-dt)` preserves exact gravity-pinned lying/propped curvature automatically (`rel_0` is never forced to `I`, and HMD is NEVER used as a vertical gravity pull on horizontal/reclined torso!). Optionally weight the `CHEST<->HMD` velocity residual `z_acc,CHEST - HPF(v_HMD)` using only translational kinematics (valid in ALL orientations, standing or lying!).
6. **Pitfall 6: Downstream `M2c` (`AnalyticalSmoothSpine`) & `6T` Coordination** `[PRIOR_VERDICT]`
   - *Failure:* Old `LivePoseDisagreementGuard` wrote distorted linear `R_body` torso estimates into `hipBone/waistBone/chestBone` ahead of `M2c`, and in `6T` copied raw `CHEST` into `rBody[HIP]`.
   - *Defense:* In `6T` (`!hasSeparateWaist`), omit the virtual `WAIST` node from the filter graph completely (`HIP <-> CHEST` direct edge with `u_hip_to_ch` lever arm), letting `recomputeExtendedModelsPostAutoHeading` + `M2c` interpolate `waistBone` once cleanly. Keep the filter strictly downstream of `AutoHeadingRecovery` with zero upstream feedback.

---

## 4. Shared Zero-Sphere Physical Innovation Engine ("Radar Doppler vs Range-Rate")

All 5 candidate architectures (`K1..K5`) share the exact same lightweight, zero-sphere, zero-`alpha` **Generalized Momentum Kinematic Innovation** layer (cost: `~1.8 us/tick` for 9 nodes / 8 tree edges + HMD edge):

### 4.1 Per-Edge Velocity-Level Momentum Residual (Variable-`dt`)
For each active articulated tree edge `e = (p, c)` (and skip/HMD edges where intermediate nodes are fresh):
1. World lever arms from sensor to shared joint center: `u_p = R_meas,p * r_p`, `u_c = R_meas,c * r_c` (using calibrated `u_dict` offsets).
2. Relative FK joint-center velocity difference (ONLY 1st-order `omega`, ZERO `alpha`):
   `v_fk,e = (omega_p x u_p) - (omega_c x u_c)`
   For the `CHEST -> HMD` edge (anchor `HMD` position `p_hmd` has exact 6-DoF tracking):
   `v_hmd(t) - v_ch(t) = omega_ch x u_ch_to_hmd` (ignoring small neck bend, weighted by neck flexibility `sigma_neck`).
   Applying `s / (s + 1/tau_m)` to both sides yields the exact matched identity:
   `HPF_tau(v_hmd) - LeakyInt_tau(a_ch) == HPF_tau(omega_ch x u_ch_to_hmd)`
   using ZERO 2nd derivative of `p_hmd` and ZERO double integration of `a_ch`.
3. Matched 1st-order discrete update (`tau_m ~ 0.050 s`, `gamma = exp(-dt / tau_m)`):
   `z_acc,e[k] = gamma * z_acc,e[k-1] + tau_m * (1 - gamma) * (a_c - a_p)`
   `v_lpf,e[k] = gamma * v_lpf,e[k-1] + (1 - gamma) * v_fk,e[k]`
   `z_fk,e[k]  = v_fk,e[k] - v_lpf,e[k]`
   `r_mom,e[k] = z_acc,e[k] - z_fk,e[k]`  (exact `0` on rigid motion; units `m/s`)
4. **Zero-Crossing & Impact Normalization (Defeating `Walk1`/`JumpBounce`/`CleanKicks` FPs):**
   Define dynamic motion energy `M_e[k] = max(gamma_env * M_e[k-1], ||z_acc,e[k]||, ||z_fk,e[k]||)` (`tau_env ~ 0.10 s` causal peak-hold).
   Then the dimensionless normalized edge discrepancy is:
   `eta_e[k] = ||r_mom,e[k]|| / (sigma_v0 + c_rel * M_e[k])`
   where `sigma_v0 ~ 0.12-0.18 m/s` is the noise + soft-tissue floor (absorbs `+/-3 deg` skin play and resting noise) and `c_rel ~ 0.30-0.40` provides proportional tolerance during violent clean impacts (`JumpBounce`, `Walk1` heel-strikes, `CleanKicks` reversals where `M_e` is huge!).
5. **Blame Attribution to Node `i` (Without Leaf Shrinkage):**
   For each edge `e = (p, c)` incident to node `i`, compute node `i`'s share of rotational velocity energy:
   `share(i, e) = ||omega_i x u_{i,e}||^2 / (||omega_p x u_p||^2 + ||omega_c x u_c||^2 + v_min^2)`
   Node `i`'s normalized contradiction statistic `d_i[k]` aggregates its incident edges weighted by `share(i, e)` (using the min/geometric-mean across `>= 2` edges for interior nodes like `WAIST`/`CHEST`/`THIGH` so a corrupted neighbor never falsely blames a clean interior node, and leveraging `HMD` on `CHEST`!).
   If node `i` (or any edge intermediate node) is inside its `65 ms` post-stale mute window, `d_i` is muted to `0`.

---

## 5. Ranked Shortlist of 5 Candidate Mathematical Architectures (`K1..K5`)

All 5 architectures operate purely on `SO(3)` (`0.000000 mm` bone stretch), execute strictly causally with exact `0.00 ms` clean lag inside the deadzone, use zero double-integrated spheres, and avoid binary lock/unlock state machines.

---

### Rank #1 (`K1` - Primary Recommendation): Parent-Relative Deadzoned Adaptive-`R(t)` Isotropic `SO(3)` MEKF

- **Core Paradigm:** Minimal-state (`SO(3)` parent-relative orientation `R_rel,i` + bounded scalar tangent variance `P_i`) Error-State MEKF (`Sola 2017`) combined with Chang's (2014) deadzoned Mahalanobis inflation and Student-t / Welsch redescending measurement covariance (`Agamennoni 2012`, `Roth 2013`), driven by the velocity-level Generalized Momentum residual (`De Luca & Haddadin 2017`, `Taetz 2024`).
- **State per node `i`:**
  - `R_rel,i in SO(3)` (filtered orientation relative to filtered parent: `R_hat,i = R_hat,p * R_rel,i`; root `HIP` or `CHEST` uses world frame or HMD-consistent prior)
  - `P_i in [P_min, P_max]` (scalar error variance on `so(3)`, rad^2)
  - `rho_i >= 0` (smooth log-covariance inflation state preventing 1-tick zero-crossing chatter)
- **Exact Variable-`dt` `SO(3)` Update Law:**
  1. *Parent-relative measurement:*
     `R_meas_rel,i = R_hat,p^T * R_meas,i` (preserves arbitrary static/lying curvature; carries clean parent motion into child automatically!)
  2. *Prior prediction (zero-drift static-preserving random walk):*
     `R_pred_rel,i = R_rel,i[k-1]`
     `P_pred,i = clamp(exp(-dt / tau_p) * P_i[k-1] + q_i * dt, P_min, P_max)`
  3. *Smooth asymmetric covariance-inflation state `rho_i` (deadzone `d_0` -> exact `0` when clean!):*
     `u_exc = max(0, d_i - d_0)`
     Target inflation (Student-t / Welsch power law, `p_ord = 2` or `3`):
     `rho_tgt = min(rho_max, ln(1.0 + alpha_r * u_exc^2))` (or `u_exc^3` for sharper onset)
     Variable-`dt` asymmetric smooth tracking:
     - If `rho_tgt > rho_i[k-1]` (poke onset): `tau_eff = tau_att` (`~10-15 ms`, fast continuous drop!)
     - Else (recovery / quiet hold): `tau_eff = tau_rel` (`~150-250 ms`, chatter-free smooth release!)
     `rho_i[k] = rho_tgt + (rho_i[k-1] - rho_tgt) * exp(-dt / tau_eff)`
     Snap exact zero below epsilon (`if rho_i < 1e-4: rho_i = 0`) so clean tracking hits literal `0.00 ms`!
  4. *Adaptive measurement covariance & Kalman gain:*
     `R_eff,i = P_ref * (exp(rho_i) - 1.0)`  (`= 0` identically when `rho_i == 0`!)
     `K_i = P_pred,i / (P_pred,i + R_eff,i)`  (`= 1.0` exact when clean; bounded floor `K_min = P_max / (P_max + R_max) ~ 0.02..0.04` during sustained wiggles!)
  5. *Geodesic `SO(3)` innovation & update:*
     `e_i = Log(R_pred_rel,i^T * R_meas_rel,i)` (3-vector in `so(3)`)
     `R_rel,i[k] = R_pred_rel,i * Exp(K_i * e_i)`
     `P_i[k] = clamp((1.0 - K_i) * P_pred,i, P_min, P_max)`
     `R_hat,i[k] = R_hat,p[k] * R_rel,i[k]`
- **Expected CPU Cost (Kotlin, 9 nodes):** `~4-6 us/tick` (including `~1.8 us` momentum residual; zero matrix inversions, zero heap allocations).
- **Pros:**
  - Exact `0.00 ms` lag on clean motion (`R_eff = 0 => K_i = 1.0` exactly).
  - Zero lying/curled posture distortion (`R_pred_rel = R_rel[k-1]` respects any static hip/waist/chest/knee angle).
  - Zero permanent deadlock (`K_min > 0` + `rho_i` relaxes smoothly whenever `d_i <= d_0`).
  - Zero covariance windup (`P` strictly clamped `[P_min, P_max]`).
  - Tracks clean parent forward bending automatically during a child wiggle (`R_hat,i = R_hat,p * R_rel,i`).
- **Honest Cons & Failure Traps to Test in Round 1:**
  - *Trap A (Same-joint simultaneous bend + wiggle):* If the user bends forward AT the `WAIST -> CHEST` joint *while* actively wiggling `CHEST`, isotropic `K_i ~ 0.03` attenuates the voluntary `WAIST -> CHEST` bend too (only the `HIP -> WAIST` part passes freely) until the wiggle stops.
  - *Trap B (Root node `HIP` or `CHEST` poke):* If the root node itself is poked, `R_hat,root` has no parent bone; must ensure the root's attenuated world-frame update (`R_hat,root` held steady) does not corrupt clean child limbs. Because clean child measurement is `R_meas_rel,c = R_hat,p^T * R_meas,c`, clean children (`K_c = 1.0`) automatically track `R_hat,c = R_hat,p * (R_hat,p^T R_meas,c) = R_meas,c` identically with zero bleed!
  - *Trap C (First 1-2 ticks of extreme poke):* `tau_att ~ 10-15 ms` + `tau_m ~ 50 ms` means the very first `10-20 ms` of a violent poke may nudge `R_rel` slightly before `K_i` bottoms out; must measure worst-case pre-attenuation excursion on `231106_Push_B1/B2`.

---

### Rank #2 (`K2`): Anisotropic 3-Axis Jacobian-Projected Adaptive-`R(t)` `SO(3)` MEKF

- **Core Paradigm:** Extends `K1` from scalar isotropic `R_eff,i` to a **3x3 diagonal body-frame measurement covariance `R_eff,i = diag(R_x, R_y, R_z)`** (and `P_i = diag(P_x, P_y, P_z)`), projecting the 3D vector momentum residual `r_mom,e` onto the **exact rotational axes that caused the physical contradiction**!
- **Mathematical Projection (Lever-Arm Torque Axis):**
  For edge `e` with lever arm `u_i` (in world frame) and momentum residual `r_mom,e in R^3`:
  Because `v_rot,i = omega_i x u_i`, a rotational contradiction along axis `omega_err` creates a velocity residual perpendicular to both `u_i` and `omega_err`. Therefore, the **minimum-norm contradicted angular-velocity direction** in node `i`'s body frame is:
  `g_i = R_meas,i^T * (u_i x r_mom,e) / (||u_i||^2 + l_min^2)`  (units: `rad/s`, exact pseudoinverse of `-[u_i]_x`!)
  Normalize each body-axis component `a in {x, y, z}`:
  `d_{i,a} = |g_{i,a}| / (sigma_om0 + c_rel * M_om,i)`
  To handle the lever-arm nullspace (pure twist parallel to `u_i` where `u_i x r_mom = 0`), add a small isotropic cross-axis floor from multi-edge/twist energy `d_{i,iso}`:
  `d_eff_{i,a} = max(d_{i,a}, c_iso * d_{i,iso})` (with `c_iso ~ 0.15-0.25`, OR compute `u_i` across multiple non-collinear edges where available, e.g., `HIP` has `L_HIP`, `R_HIP`, `WAIST`!).
- **Exact Variable-`dt` `SO(3)` Update Law:**
  For each axis `a in {x, y, z}` independently:
  - Maintain `rho_{i,a}[k]`, `P_{i,a}[k] in [P_min, P_max]`, `R_eff_{i,a} = P_ref * (exp(rho_{i,a}) - 1)`, `K_{i,a} = P_pred_{i,a} / (P_pred_{i,a} + R_eff_{i,a})`.
  - Compute innovation vector `e_i = Log(R_pred_rel,i^T * R_meas_rel,i)` in body tangent frame.
  - Component-wise gain scaling: `dtheta_i = [K_{i,x} * e_{i,x}, K_{i,y} * e_{i,y}, K_{i,z} * e_{i,z}]^T`.
  - Retract on `SO(3)`: `R_rel,i[k] = R_pred_rel,i * Exp(dtheta_i)`.
- **Expected CPU Cost (Kotlin, 9 nodes):** `~7-10 us/tick` (3 scalar updates per node, zero 3x3 matrix inversions).
- **Pros:**
  - Directly solves **"wiggle chest laterally/roll while simultaneously bending forward in pitch"**: `K_roll` drops to `~0.02` while `K_pitch` stays `~1.0` (`0 ms` lag on the clean bend axis!).
  - Exact `0.00 ms` lag on clean motion; preserves all lying postures; zero windup; zero spheres.
- **Honest Cons & Failure Traps to Test in Round 1:**
  - *Trap A (Lever-arm nullspace on yaw/twist):* For a single collinear bone (`THIGH` or `CHEST` in `6T`), `u_i` points roughly along body `Y`, so `u_i x r_mom` has **zero `Y` component**! A pure axial twist wiggle around the bone axis would be invisible to `u_i x r_mom` unless cross-coupled via `c_iso`, distal child lever arm (bent knee/arm), or `CHEST -> HMD` forward offset!
  - *Trap B (Axis cross-talk during large rotations):* Diagonal tangent-space updates ignore the small Lie-bracket coupling `0.5 * [dtheta_1, dtheta_2]` when innovations exceed `~30-40 deg`; usually `< 1 deg` error at `160 Hz` steps, must verify on `40+ deg` violent pokes.

---

### Rank #3 (`K3`): Second-Order `SO(3)` Rotational Impedance / Virtual Ragdoll Dynamics Observer

- **Core Paradigm:** Treats each articulated joint as a **compliant physical rigid body on `SO(3)`** (`Andrews et al. 2016`, `Featherstone 2008`) with state `(R_rel,i, omega_rel,i)`, governed by a critically damped adaptive rotational spring-damper whose stiffness `k_p(t)` drops smoothly under kinematic contradiction (`r_mom`), with a clean deadzone passthrough (`0.00 ms` lag).
- **State per node `i`:**
  - `R_rel,i in SO(3)`, `omega_rel,i in R^3` (filtered parent-relative angular velocity, `rad/s`)
  - Smooth compliance factor `s_i in [s_min, 1.0]` (`s_i = 1.0` when clean, smoothly drops to `s_min ~ 0.01..0.03` when `d_i > d_0` via asymmetric variable-`dt` envelope).
- **Exact Variable-`dt` `SO(3)` Semi-Implicit Symplectic Integration Law:**
  1. *Clean deadzone (`s_i == 1.0` identically):*
     `R_rel,i[k] = R_meas_rel,i`  (**exact `0.00 ms` lag!**)
     `omega_rel,i[k] = omega_meas_rel,i` (smoothly tracked from clean relative gyro/fresh-pkt `omega` so handoff into impedance mode starts with exact physical velocity!)
  2. *Active impedance mode (`s_i < 1.0`):*
     Natural frequency `w_n(s_i) = w_min + (w_max - w_min) * s_i` (e.g., `w_min ~ 1.5-3.0 rad/s` soft recovery spring, `w_max ~ 60-90 rad/s` stiff lock-in as `s_i -> 1.0`).
     Critical damping (`zeta = 1.0` to prevent ANY ringing/overshoot!):
     `k_p = w_n^2`, `k_d = 2.0 * w_n`.
     Geodesic spring error: `e_i = Log(R_rel,i[k-1]^T * R_meas_rel,i)`.
     Target velocity gate (attenuates contradicted `omega_meas_rel` by `s_i^2` so high-freq poke velocity doesn't kick the damper!):
     `omega_tgt = (s_i^2) * omega_meas_rel,i`.
     Exact closed-form critically-damped `SO(3)` tangent propagator (unconditionally stable for any `dt`, even at `w_n = 90 rad/s`, `dt = 10 ms`):
     Let `u = w_n * dt`, `e_u = exp(-u)`, and `v_err = omega_rel,i[k-1] - omega_tgt`.
     Solving `e(t) = e_i * (1 + w_n * t) * exp(-w_n * t) - v_err * t * exp(-w_n * t)` over `[0, dt]` yields:
     `dtheta_step = (1.0 - e_u * (1.0 + u)) * e_i + e_u * dt * v_err + omega_tgt * dt`
     `omega_rel,i[k] = omega_tgt + e_u * ((1.0 - u) * v_err + w_n * u * e_i)`
     `R_rel,i[k] = R_rel,i[k-1] * Exp(dtheta_step)`
- **Expected CPU Cost (Kotlin, 9 nodes):** `~6-8 us/tick` (closed-form scalar `exp(-w_n*dt)` per node, zero instability).
- **Pros:**
  - **Guaranteed `C^1`-smooth angular velocity and bounded jerk** across entry, wiggle holds, slow thigh lifts, and unlock recovery - structurally immune to `5-25 Hz` step-velocity chatter!
  - Physical virtual inertia naturally rejects sharp impulses while the soft `w_min` spring gently follows slow voluntary bends and lying settles with zero permanent deadlock.
  - Unconditionally stable across variable `dt` (including Windows timer stalls) via exact critically-damped analytical propagator.
- **Honest Cons & Failure Traps to Test in Round 1:**
  - *Trap A (Pre-detection velocity kick):* During the `10-20 ms` before `d_i` crosses `d_0`, `omega_rel` is tracking raw `omega_meas_rel`, which already jumped to `~300 deg/s` at poke impact! On the tick `s_i` drops, that initial `omega_rel` inertia would *coast outward* (`overshoot`!) unless `omega_rel` is initialized from a `~30 ms` LPF clean velocity (or damped by `s_i` on the first transition tick!).
  - *Trap B (Seam continuity at `s_i = 1.0`):* Must make sure `w_max` is high enough that switching to exact `R_meas_rel` when `s_i > 0.99` and `||e_i|| < 0.2 deg` causes `0.00 deg` visible seam step.

---

### Rank #4 (`K4`): Tree-Structured Coupled Multi-Body Variational-Bayesian / MCKF Information Filter (`O(N)` Belief Propagation)

- **Core Paradigm:** Instead of per-node blame heuristics followed by independent node filters, solves a **joint MAP / Iterated Information ES-EKF** over all `N` nodes (`N = 6` or `9`) simultaneously on the kinematic tree (`Kok 2014`, `Sy 2020`, `Huang 2018`, `Chen 2017 MCKF`), using `O(N)` two-pass tree elimination (leaf-to-root + root-to-leaf, like Featherstone ABA) with 1-2 Variational-Bayesian / Correntropy IRLS reweighting passes!
- **Objective Minimized on `so(3)^N` at Each Active Tick (bypassed at `0.00 ms` lag when `max_e eta_e <= d_0`!):**
  Minimize over joint error-state vector `x = [dtheta_1, ..., dtheta_N]^T`:
  `J(x) = sum_i ||dtheta_i||^2_{P_i^{-1}} + sum_i w_meas,i * ||dtheta_i - e_meas,i||^2_{R_0^{-1}} + sum_{e=(p,c)} w_kin,e * ||r_mom,e + H_{e,p} dtheta_p + H_{e,c} dtheta_c||^2_{R_kin^{-1}}`
  where:
  - `H_{e,p} = -(1/dt_eff) * [u_p]_x`, `H_{e,c} = +(1/dt_eff) * [u_c]_x` linearize the velocity-level constraint `v_fk,e` with respect to incremental node rotations!
  - `w_meas,i = max(w_min, exp(-||r_node,i||^2 / (2 sigma_mc^2)))` (bounded Maximum Correntropy / Student-t weight, updated over 2 IRLS passes).
  - Because the skeleton is a **tree** (zero loops!), the `3N x 3N` block-tridiagonal-tree normal equation `(Lambda_prior + Lambda_meas + H^T W H) x = b` solves **EXACTLY in `O(N)` time** using `3x3` Cholesky eliminations from leaves (`L_SH, R_SH, L_UA, R_UA`) up to root (`CHEST/HIP`) and back down!
- **Expected CPU Cost (Kotlin, 9 nodes, 2 IRLS passes):** `~14-22 us/tick` when active (`~1.8 us/tick` when all edges are inside the clean deadzone!).
- **Pros:**
  - **Principled global blame isolation:** A poked `WAIST` contradicts BOTH `HIP-WAIST` and `WAIST-CHEST`; the coupled tree solver automatically attributes the fault to `WAIST` alone without heuristic rules (`top-2 edge mean`, `star L1`, etc.) and handles `6T` and `9T` identically!
  - **Simultaneous wiggle + bend:** Automatically lets clean neighbors (`HIP`, `WAIST`, `HMD`) pull the perturbed node smoothly along the kinematically consistent manifold while rejecting the inconsistent component.
- **Honest Cons & Failure Traps to Test in Round 1:**
  - *Trap A (Budget risk):* `14-22 us/tick` active cost + `~18 us/tick` rest of `HumanSkeleton` + `M2c` could push close to or slightly over the `30 us/tick` full-pipeline target if `2` full `3x3` tree-elimination passes run every tick!
  - *Trap B (Correntropy bandwidth / coupling bleed):* If `w_kin,e` is too stiff during a violent single-node poke before `w_meas,i` converges, the kinematic edge factor can temporarily **drag a clean neighbor bone** slightly toward the poked node (`Lin et al. 2021` contamination hazard!). Must verify clean-neighbor error `< 0.5 deg` during `231106_Push` and `025130_CHEST/THIGH` pokes.
  - *Trap C (Deadzone entry seam):* Switching between bypassed clean mode and coupled active mode needs smooth ramp-in on `w_kin,e` to avoid a 1-tick step at the boundary.

---

### Rank #5 (`K5`): Augmented-State Disturbance-Separating (`theta_true + phi_dist`) Colored-Noise `SO(3)` Kalman Filter

- **Core Paradigm:** Explicitly models external pokes, wiggles, and soft-tissue artifacts (STA) as an **additive zero-mean colored disturbance rotation `phi_dist,i in so(3)`** (`R_meas_rel,i = R_true_rel,i * Exp(phi_dist,i)`), turning fault rejection into a **2-state linear-on-tangent Kalman filter per node** (`[delta_true, phi_dist]`) where kinematic contradiction `d_i` inflates the **disturbance process variance `Q_dist,i(t)`** instead of (or in addition to) `R`!
- **Physical Intuition (Why It Handles Simultaneous Wiggle + Bend):**
  - The measured joint rotation is the sum of true skeletal joint motion `theta_true` (smooth, supported by neighbor accelerations) and external strap/poke deflection `phi_dist` (fast-changing, zero-mean Ornstein-Uhlenbeck process `phi_dist[k] = a_d * phi_dist[k-1] + w_dist`, `a_d = exp(-dt / tau_d)`).
  - When clean (`d_i <= d_0`), `Q_dist = 0` and `phi_dist` decays smoothly to `0` -> exact `0.00 ms` tracking (`R_hat = R_meas`)!
  - When a poke/wiggle hits (`d_i > d_0`), `Q_dist(t)` surges (`Q_dist >> Q_true`). The `2x2` Kalman filter AUTOMATICALLY routes the sudden high-frequency innovation into `phi_dist` (absorbing `95-98%` of the wiggle!) while `theta_true` continues advancing with `Q_true` (`2-5%` gain for simultaneous low-frequency voluntary bends!).
  - When the poke stops (or the user settles on a bed/pillow), `Q_dist -> 0` and `phi_dist` decays naturally as `exp(-dt / tau_d)` (`tau_d ~ 0.3-0.8 s`), smoothly returning `R_hat` to `R_meas` with **zero binary lock, zero permanent lying deadlock, and zero overshoot!**
- **Exact Variable-`dt` `SO(3)` Update Law (2x2 Scalar Covariance per Node `i`, closed-form!):**
  State: `R_true_rel,i in SO(3)`, disturbance vector `phi_dist,i in R^3`, symmetric `2x2` covariance `P = [[p11, p12], [p12, p22]]` (representing variances of `delta_true` and `phi_dist` along each axis).
  1. *Predict:*
     `a_d = exp(-dt / tau_d)` (`tau_d ~ 0.40 s`)
     `phi_pred = a_d * phi_dist[k-1]`
     `p11^- = clamp(p11 + q_true * dt, P1_min, P1_max)`
     `p12^- = a_d * p12`
     `p22^- = clamp(a_d^2 * p22 + q_dist(t) * dt, 0, P2_max)`
     where `q_dist(t) = q_d0 * (exp(rho_i) - 1.0)` (`= 0` identically inside deadzone `d_i <= d_0`!).
  2. *Exact `0.00 ms` clean shortcut:* If `q_dist == 0` and `||phi_pred|| < 1e-4` and `p22^- < 1e-6`: set `R_true_rel = R_meas_rel`, `phi_dist = 0` (**exact `0.00 ms` lag!**).
  3. *Innovation (`H = [1, 1]`, measurement `R_meas_rel` vs predicted `R_true_rel * Exp(phi_pred)`):*
     `y_i = Log((R_true_rel[k-1] * Exp(phi_pred))^T * R_meas_rel,i)`
     `S = p11^- + 2 * p12^- + p22^- + R_eps`  (with tiny `R_eps = 0` when clean or `1e-6` numerical floor!)
     `K_true = (p11^- + p12^-) / S`  (note: when `p22^- = p12^- = 0` and `R_eps = 0`, `K_true = 1.0` exact!)
     `K_dist = (p12^- + p22^-) / S`  (note: `K_true + K_dist = 1.0`! The residual is partitioned cleanly between true bone and strap disturbance!)
  4. *Update:*
     `R_true_rel[k] = R_true_rel[k-1] * Exp(K_true * y_i)`
     `phi_dist[k]   = phi_pred + K_dist * y_i`
     `p11 = clamp(p11^- - K_true * (p11^- + p12^-), P1_min, P1_max)`
     `p12 = p12^- - K_true * (p12^- + p22^-)`
     `p22 = clamp(p22^- - K_dist * (p12^- + p22^-), 0, P2_max)`
- **Expected CPU Cost (Kotlin, 9 nodes):** `~5-7 us/tick` (tiny closed-form `2x2` scalar algebra per node, zero allocations!).
- **Pros:**
  - Physically explicit separation of **bone rotation (`R_true_rel`)** vs **strap/skin deflection (`phi_dist`)** - directly models the real physics of a poked strap or wiggled soft tissue!
  - Smooth, monotonic, zero-overshoot recovery (`phi_dist` decays exponentially via `a_d` once `q_dist -> 0`, guaranteeing zero 1-tick snap-back and zero 33 s lying deadlock).
  - Automatically passes slow voluntary bends through `q_true` while routing sudden wiggles into `q_dist` (`K_true + K_dist = 1.0`).
- **Honest Cons & Failure Traps to Test in Round 1:**
  - *Trap A (Sustained static poke hold):* If a user pushes a chest tracker `40 deg` off-axis and HOLDS it motionless for `2 s`, `r_mom` quiets down after the initial push, so `phi_dist` decays with `tau_d ~ 0.4 s` and `R_true_rel` will gradually accept the held poke over `~1 s` (tradeoff: this exact property is what guarantees **zero** `15-33 s` lying deadlock on `065729`, whereas a sustained static poke without continued motion is physically indistinguishable from lying propped on a pillow!).
  - *Trap B (Cross-covariance `p12` sign inversion):* In `2x2` separation filters, `p12` becomes negative (`p12 < 0`) during an outlier; if `p11` and `p22` are clamped independently without checking `p12^2 <= p11 * p22`, `P` can lose positive semi-definiteness (`K_true < 0` reverse kick!). **Mandatory fix:** enforce `|p12| <= 0.98 * sqrt(p11 * p22)` and `K_true >= K_min > 0` every tick!

---

## 6. Comparative Summary Matrix & Round 1 Red-Team Test Plan

| ID | Architecture | Clean Lag | Zero Stretch | Wiggle + Same-Joint Bend | Lying Safety | Est. Cost (9T) | Key Round 1 Risk to Probe |
|---|---|---|---|---|---|---|---|
| **`K1`** | Parent-Rel Deadzoned Adaptive-`R(t)` Isotropic `SO(3)` MEKF | `0.00 ms` | Yes | Partial (parent bend OK; same-joint attenuated) | High (preserves `R_rel`) | `4-6 us` | Pre-attenuation excursion on first `10-20 ms` of violent poke (`231106_Push_B1/B2`) |
| **`K2`** | Anisotropic 3-Axis Jacobian-Projected Adaptive-`R(t)` `SO(3)` MEKF | `0.00 ms` | Yes | **Best** (cross-axis bend passes at `0 ms` lag!) | High | `7-10 us` | Lever-arm nullspace on pure axial bone-twist wiggles (`u_i x r_mom = 0`) |
| **`K3`** | 2nd-Order `SO(3)` Rotational Impedance / Virtual Ragdoll Observer | `0.00 ms` | Yes | Good (inertia blocks HF wiggle, soft spring tracks slow bend) | High | `6-8 us` | Initial `omega_rel` coasting overshoot on first tick after leaving deadzone |
| **`K4`** | Tree-Structured Coupled Multi-Body VB/MCKF Information Filter (`O(N)`) | `0.00 ms` | Yes | Good (global kinematic consistency) | High | `14-22 us` | Active CPU cost near `30 us` ceiling; neighbor drag if `w_kin` fires before `w_meas` drops |
| **`K5`** | Augmented-State Disturbance-Separating (`theta_true + phi_dist`) `SO(3)` KF | `0.00 ms` | Yes | **Very Good** (HF wiggle -> `phi_dist`, LF bend -> `theta_true`) | **Highest** (natural `tau_d` settle) | `5-7 us` | PSD clamping on `p12`; intentional drift-in on >1 s motionless held pushes |

### Round 1 Immediate Ablation Checklist (Aligned with Nikki's Adversarial Matrix)
1. **Verify `r_mom,e` SNR First (Before Tuning Any Filter Gain):** Check `eta_e` separation across `231106_Push_B1/B2`, `025130_CHEST/L_TH/R_TH`, vs `105837_Walk1/Walk2`, `102938_JumpBounce`, `102938_DeepBends`, `031027_StandHighKnees`, `065729` squat-rise (`t=162.4 s`), and `065729` `1184..1188 s` / `2128..2132 s` Wi-Fi stale bursts. Confirm `0.00%` clean false activations with `d_0` deadzone!
2. **Test Simultaneous "Wiggle + Bend" Directly:** Compare `K1`, `K2`, `K3`, and `K5` on real `025130` active thigh/chest wiggles + synthetic/recorded simultaneous torso pitch bends while wiggling chest roll/yaw.
3. **Audit Worst-Frame Metrics (No Average Illusion):** Report worst-frame `deg/frame`, `5-25 Hz` HF velocity RMS (`deg/s`), peak 2nd-diff jerk (`deg/frame^2`), `065729` lying drift (`1074..2227 s`), `6T` vs `9T` parity, and `uEarly` (`6.85 cm` lever offset) robustness.
