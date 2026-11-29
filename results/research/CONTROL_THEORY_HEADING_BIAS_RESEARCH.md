# Control & Navigation Theory Study: Unifying Intermittent Heading Recovery with Continuous 3D Gyro-Bias Estimation Across All Human Postures

**Study Type:** Strictly Read-Only Literature, Systems-Theory, and Architecture Audit
**Target Stack:** SlimeVR IK Heading Recovery (`5b1a5f328`: `AutoHeadingRecovery.kt` + `SeatedLyingDriftEstimator.kt`)
**Constraints:** Zero heap alloc on hot path, Android API 26 compatible, `< 10 us/tick` per-frame budget, zero upstream VQF/firmware modification required for Rank 1/2 paths.

**Epistemic Tagging Used Throughout:**
- `[CODE]`: Directly observed in `5b1a5f328` (`AutoHeadingRecovery.kt`, `SeatedLyingDriftEstimator.kt`, `IkHeadingManager.kt`, `HumanSkeleton.kt`, and [SEATED_LYING_DRIFT_SUBSPACE_STUDY.md](./SEATED_LYING_DRIFT_SUBSPACE_STUDY.md); see also [TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md](./TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md)).
- `[VERIFIED]`: Directly verified from textbook / peer-reviewed literature retrieved via `search_web`.
- `[DERIVED]`: Exact mathematical consequence derived from `[VERIFIED]` theory or `[CODE]` equations.
- `[JUDGMENT]`: Architectural recommendation and trade-off assessment for SlimeVR.

---

## 1. Executive Synthesis & Root-Cause Diagnosis of `5b1a5f328`

Real-world VR sessions exhibit roughly **32% dynamic motion** (where `SVF4` joint-center acceleration matching + `TinyOri` observe heading), **33% upright quiet standing** (`HOLD`), and **35% sitting/lying** (`PAUSED_POSTURE`). Auditing `5b1a5f328` `[CODE]` against established INS and adaptive-filtering theory reveals **four structural bottlenecks** behind the exposed real-session gaps (`232252` standing twist creep, `032604` `8.45 deg` sitting-arm excursion, `CHEST` `1.87 dpm` over-shrinkage, and `BMI270`/`BNO085` lag on warmup/step-jumps):

1. **Disconnected Estimators & Mode Cliffs (`HOLD` Blind Spot):**
   - `AutoHeadingRecovery.kt` `[CODE]` solves a sliding-window `9x9` circular `S^1` Cauchy-IRLS factor graph when moving, and enters `HOLD` (freezing `targetSafeDeg = appliedYawDeg`, L3085-L3099) during quiet standing (`allowStationarySkip && !hadMotion` or `!svfBandOk`) and non-upright postures (`upFrac < 0.45`, L3044).
   - `SeatedLyingDriftEstimator.kt` `[CODE]` already accumulates `blk5` quiet blocks during quiet standing whenever `hipDynamicOk` holds, yet `stepSeatedDriftAndApply` (AutoHeadingRecovery.kt L2204) only applies `outDeltaAppliedDeg` when `inSeatedMode == true`. Thus the `33%` upright quiet standing `HOLD` interval receives zero drift prediction, allowing `WAIST` and `CHEST` to drift `7-10 deg` apart every 2-3 min of standing conversation.
2. **Cumulative-Integral Regression (`phi_pcb`, `c_0`) Instead of Markov State-Space Filtering:**
   - `SeatedLyingDriftEstimator.kt` `[CODE]` (L1228, L1418-L1422) regresses total unwrapped `SVF4` drift against cumulative path integrals from `t = 0`:
     `y_svf(t) = b_pcb^T * integral_0^t g_pcb(s) ds + b_walk * integral_0^t I_walk(s) ds + c_0`.
   - When `b_pcb(t)` warms up thermally (`5-15 min`) or suffers an abrupt Random Telegraph Signal (RTS) / `BMI270` lookup-table step jump (`e.g. +0.2 -> -2.5 dpm`), `phi_pcb(t)` still carries the entire path integral from `t = 0`, forcing the new bias step to fight decades of old geometry through `c_0` `[DERIVED]`.
   - Simultaneously, uniform forgetting (`TAU_FORGET_S = 3600.0`, L75 & L866) cannot safely be shortened to `5-15 min`: under rank-1 posture observability (`g_pcb` constant while sitting upright), uniform forgetting blows up covariance along unexcited axes `bx, by` exponentially (`Bittanti et al. 1990` `[VERIFIED]`).
3. **Double-Shrinkage Bug & `5 s` Boxcar Respiration Leakage:**
   - `[CODE]` `SeatedLyingDriftEstimator.kt` computes `xCur = A^-1 c` with `A = A_prior + A_obs` (`SIGMA_PRIOR_PCB_DPM = 2.5`, L72 & L497), which ALREADY Ridge-shrinks `xCur` toward zero (`aObs / (aObs + 0.16)`), and THEN `evalShrinkageLocked` (L667-L697) applies a second garrote deadband `dbEff = max(0.6, 1.2 * sigR)` (`covBNoise = A^-1 A_obs A^-1`). For modest `aObs`, this double-shrinkage crushes real `~1.5-2.0 dpm` chest drift to `0.0 dpm` `[DERIVED]`.
   - `[CODE]` Uniform `5 s` `blk5` averaging (`BLK_SAMPLES = 125` @ `25 Hz`) has frequency response `|sinc(5 * pi * f)|`, which zeroes `0.20 Hz` and `0.40 Hz` **but leaks `~21.2%` (`-13.5 dB`) at `0.30 Hz` (18 breaths/min)** right inside normal human breathing `[DERIVED]`.
   - `[CODE]` Huber weighting (`HUBER_DELTA_BLK_DPM = 3.5`, L952) only bounds influence linearly (`+-delta`), so prolonged `8-10 deg` sitting/talking gestures still pull `b_pcb` unless caught by binary `STFT` veto.
4. **Scalar `b_walk` Collinearity & Missing Post-Hold Guard:**
   - Motion-induced errors (`S_g * omega`, `M_g * omega`, `G_g * a`, coning rectification) are vector-valued and signed `[VERIFIED]`. Scalar unsigned `b_walk * phi_walk` absorbs isotropic walk drift (`[CODE]` `031027` study), but any unmodeled asymmetric motion or direct `SVF4 -> b_pcb` coupling without a post-hold Partial-Update guard can spike `b_pcb` on the first noisy `SVF4` packet after a 20-min sit `[VERIFIED]`.

---

## 2. Pillar 1: Unifying Intermittent Heading (`SVF4`) & Continuous 3D Bias Prediction Across All Postures

### 2.1 Coordinate & Sign Convention (SlimeVR `+Y_world`)
In SlimeVR `[CODE]` (`SeatedLyingDriftEstimator.kt` L143), world-up is `y_hat_w = [0, 1, 0]^T` (whereas textbook INS papers use `z_w = [0, 0, 1]^T`). Given PCB-to-world rotation `R_wb(q) in SO(3)`, world-up in the PCB frame is row 1 of `R_wb`:

```text
g_pcb(q) = R_wb(q)^T * y_hat_w = [ R_wb[1,0], R_wb[1,1], R_wb[1,2] ]^T   (||g_pcb|| = 1)
psi_dot_drift(t) = g_pcb(q(t))^T * b_pcb(t)
```

Define `theta_k in S^1` (deg) as the **accumulated positive yaw drift** (`theta_k = -appliedYawDeg[k]`, matching `obsPos = -corDeg` in `SeatedLyingDriftEstimator.kt` L1398), and `b_pcb = [bx, by, bz]^T` in `deg/min` (`dpm`), with `dt_min = dt_s / 60.0`.

### 2.2 Established Control-Theory Formulations `[VERIFIED]`

#### A. Global-Error ESKF / Right-Invariant EKF (`SO(3) x R^3`, 6-State)
From **Sola (2017)** Table 4, **Barrau & Bonnabel (2017, 2018)** (Imperfect IEKF), and **Hartley et al. (2020)**:
- Error state: `dx = [delta_theta_w^T, delta_b_pcb^T]^T in R^6` (`q_true = exp(delta_theta_w) * q_hat`, global world-frame attitude error).
- Continuous error propagation:
  ```text
  d/dt(delta_theta_w) = -R_wb(q) * delta_b_pcb - R_wb(q) * n_omega
  d/dt(delta_b_pcb)   = -(1 / tau_b) * delta_b_pcb + n_b
  ```
- Discrete transition (Sola 2017 Table 4):
  ```text
  F_global = [  I_3   -R_wb(q)*dt  ]
             [  0_3      Phi_bb    ]
  ```
  with 2nd-order / Van Loan discrete process noise (**Farrell 2008; Groves 2013**):
  ```text
  Q_{d,theta_theta} = R_wb * Q_g * R_wb^T * dt + (1/3) * R_wb * Q_b * R_wb^T * dt^3
  Q_{d,theta_b}     = -(1/2) * R_wb * Q_b * dt^2
  Q_{d,bb}          = Q_b_d
  ```
- **Crucial structural property (`[VERIFIED]`):** Because `F_{theta,theta} = I_3` and world-yaw measurement Jacobian `H_yaw = [0, 1, 0, 0, 0, 0]` (`+Y_world` up) is constant and independent of yaw, the global/right-invariant ESKF preserves the unobservable yaw nullspace structurally during `68%` holds without the spurious observability leakage of standard local-Euler EKFs (**Huang, Mourikis & Roumeliotis 2010; Hesch et al. 2014**).

#### B. Coupled Downstream 4-State / 5-State Yaw-Bias ESKF (`[theta_k, b_x, b_y, b_z, (d_walk_k)]`) `[DERIVED from Sola 2017]`
When upstream 6-axis fusion (VQF) already maintains roll/pitch (`R_wb(q)`) and SlimeVR must operate **strictly downstream** (zero upstream feedback into VQF, `SVF4`, or `OnlineMountingEstimator`, as verified in `HumanSkeleton.kt` and `AutoHeadingRecovery.kt`), project the 6-state global ESKF onto the heading+bias subspace (note: `theta_k` here tracks accumulated positive drift `-appliedYawDeg` of the upstream VQF stream rather than true-minus-nominal `delta_theta_w`, flipping the sign of `g_pcb^T` to `+`):

```text
State: x_k = [ theta_k,  b_x,  b_y,  b_z,  d_walk_k ]^T   (theta_k in S^1 deg; rates in dpm)

Prediction (runs continuously at 25-200 Hz across ALL postures -- NO HOLD branch):
  theta_{k|k-1} = wrapDeg( theta_{k-1} + (g_pcb^T * b_{k-1} + alpha_walk(t) * d_walk_{k-1}) * dt_min )
  b_{k|k-1}     = Phi_bb * b_{k-1}
  d_walk_{k|k-1}= phi_walk * d_walk_{k-1}

  F_k = [ 1,  g_pcb^T * dt_min,  alpha_walk(t) * dt_min ]
        [ 0,       Phi_bb,                 0            ]
        [ 0,         0,                 phi_walk        ]
```
- **Observation 1 -- Intermittent `SVF4` (+ `TinyOri`) Graph Anchor (`~32%` active motion):**
  `z_svf = -corObsDeg[k]`, `H_svf = [1, 0, 0, 0, 0]`, `nu_svf = wrapDeg(z_svf - theta_{k|k-1})` (**Markovic et al. 2016/2017** `SO(2)` wrapping `[VERIFIED]`).
- **Observation 2 -- Continuous Soft-ZARU Quiet-Block Rate (`~68%` quiet stand/sit/lie):**
  `z_rate = wy_blk` (`dpm`), `H_rate = [0, g_pcb^T, 0]`, `nu_rate = z_rate - g_pcb^T * b_{k|k-1}`, with continuous variance `R_rate(t)` (Section 4).

#### "On Fingers" Intuition: Why `P_{theta, b}` and `g_pcb` Eliminate Mode Cliffs
- During any unobservable `HOLD` (standing, sitting, or lying), we simply **do not call** the `SVF4` measurement update (`R_svf = inf`). Prediction `F_k P F_k^T + Q_k` runs uninterruptedly.
- As the user shifts from upright sitting (`g_pcb ~ [0, 1, 0]`) to reclined (`[0, 0.7, 0.7]`) to side-lying (`[1, 0, 0]`), `F_k` continuously rotates which PCB axis injects variance into `P_{theta, theta}` and builds cross-covariance `P_{b, theta}` along the exact dwell-time-weighted `g_pcb` history!
- When movement excites acceleration (`32%` active), `R_svf << P_{theta, theta}` so Kalman gain `K_theta -> 1`: **`SVF4` automatically dominates** `theta_k`, while `K_b = P_{b, theta} / S` attributes residual hold error proportionally to whichever PCB axes were vertical during the preceding hold.
- Downstream output `-theta_k` slews at one continuous limit (`<= 0.5 deg/s`, `1.5 deg/s` burst) everywhere -- **no `inSeatedMode` switch, no `HOLD` gap, no `c_0` reset hacks**.

### 2.3 Why Nonlinear Complementary Observers (Mahony / Grip) Are Insufficient `[VERIFIED + DERIVED]`
**Mahony, Hamel & Pflimlin (2008)** and **Grip et al. (2012, 2013)** use fixed gains `(k_P, k_I)` with no covariance matrix `P`. **Berkane & Tayebi (2019)** proved stability under intermittent measurements requires a bounded dwell-time `t_{k+1} - t_k <= T_max` `[VERIFIED]`. During `10-30 min` holds, a fixed-gain complementary filter has zero memory of how uncertain `theta` grew or which PCB axes were vertical, so the first noisy `SVF4` packet applies the same step gain as a `2 s` pause -- either lagging terribly or winding up `b_pcb` violently.

### 2.4 Preventing Post-Hold Bias Spikes, `75% P_bb` Collapse, and Double-Counting `[VERIFIED]`
In a naive random-walk filter over hold duration `T` (`600-1800 s`), `P_{theta,theta} ~ (1/3) q_b T^3`, `P_{theta,b} ~ -(1/2) q_b T^2`, `P_{bb} ~ q_b T`, forcing the universal correlation limit `|rho_{theta,b}| -> sqrt(3)/2 = 0.866` `[VERIFIED]`. On the **very first** noisy `SVF4` packet (`R_svf << P_{theta,theta}`):
- `K_theta -> 1`, `K_b -> -1.5 / T`, and `P_bb^+ = P_bb^- (1 - rho^2) = 0.25 * P_bb^-` (`75%` variance collapse onto a single noisy sample!).
- Furthermore, **naively clamping `P_{theta,theta} <= P_max` without scaling `P_{theta,b}`** breaks `|rho| <= 1` (`P` loses positive semi-definiteness -> `NaN` / divergent `K_b` `[VERIFIED]`).

**Four Exact Literature Defenses `[VERIFIED]`:**
1. **PSD-Safe Correlation-Preserving Clamp (`D P D` congruence):** Whenever `P_{00} > P_max`, scale row/col `0` by `s = sqrt(P_max / P_{00})`: `P_{00} <- P_max`, `P_{0j} = P_{j0} <- s * P_{0j}` (`j > 0`), preserving `rho_{0j}` and `P >= 0`, paired with **Joseph-form** covariance update `P^+ = (I - K H) P^- (I - K H)^T + K R K^T` (or **Bierman 1977** `U D U^T` factorization).
2. **Brink Partial-Update Schmidt-Kalman Filter (PSKF) (Schmidt 1966; Brink 2017 JGCD, 2020 Erratum):**
   Assign per-state update fractions `beta_theta = 1.0`, `beta_b in [0, 1]` (`gamma_i = 1 - beta_i`):
   ```text
   x_i^+ = x_i^- + beta_i * K_i * nu
   P_{ij}^+ = gamma_i * gamma_j * P_{ij}^- + (1 - gamma_i * gamma_j) * P_{ij,full}^+
   ```
   Setting `beta_b = 0` (pure Schmidt "consider" update) on the first `1-2` post-hold `SVF4` updates (or scaling `beta_b` down smoothly when `P_{00}` was large / `SVF4` info is borderline) lets `SVF4` snap `theta` to room truth immediately while **provably blocking the post-hold bias spike and the 75% `P_bb` collapse** `[DERIVED]`.
3. **NIS / Mahalanobis Outlier Gate + Cauchy IRLS:** Test `d^2 = nu^2 / S <= chi^2_1(alpha)` (`S = P_{00} + R_eff`), and apply 1-3 Cauchy weights `w = 1 / (1 + (nu / (c * sqrt(R_svf)))^2)` when `P_{00}` is small (**Karlgaard & Schaub 2007; Chang et al. 2012**).
4. **No Factor-Graph / ESKF Double-Counting (`Stochastic Cloning` / Distillation, Roumeliotis & Burdick 2002; Qin et al. 2018):** Keep the `9x9` `S^1` Cauchy-IRLS graph purely as a **distilled heading-measurement sensor** (using `SVF4` bandpass accel + `TinyOri` over `ring25`, spaced `>= 8-12 s` or weighted by `1/N_overlap`), NEVER feeding `ESKF` predictions back into `SVF4` or ingesting both raw `SVF4` and fused outputs independently.
5. **Double-Bias VQF Caveat (`[VERIFIED]`):** Because `AutoHeadingRecovery` reads post-VQF quaternions (`tracker.getRawRotation()`), `b_pcb` estimates *post-VQF residual drift*. If VQF rest-bias is active on the tracker, sudden VQF firmware bias jumps appear as `RTS` steps to the server; long-term unification (Rank 3) moves 6-axis + bias into one server-side `6x6` global ESKF when raw IMU rates are available.

---

## 3. Pillar 2: Time-Varying Thermal Drift, RTS Step Jumps, and Clean `0 dpm` Noise Floor

### 3.1 Physical Hardware Mechanisms `[VERIFIED]`
- **Slow Thermal Warmup (`5-15 min`):** Self-heating creates CTE mismatch across silicon, die-attach epoxy, and PCB (`1-3 dpm` smooth drift).
- **Discrete Step Jumps (RTS / "Popcorn"):**
  - **Bosch `BMI270`:** Exhibits reproducible discrete ZRO bias steps across internal die-temperature thresholds caused by piecewise internal temperature-compensation lookup tables / digital offset quantization `[VERIFIED]`.
  - **CEVA/Hillcrest `BNO085`:** Onboard Cortex-M0+ *MotionEngine* updates internal bias vectors in discrete jumps upon motion/stillness transitions `[VERIFIED]`.
  - **CMOS Trap / Thermomechanical RTS:** Discrete level switching creates localized humps in the Allan Deviation curve (**El-Sheimy et al. 2008; IEEE Std 952** `[VERIFIED]`).

### 3.2 Stochastic Bias Models & Why Uniform Forgetting Fails `[VERIFIED + DERIVED]`
1. **First-Order Gauss-Markov (FOGM, Farrell 2008; Groves 2013):**
   `db/dt = -(1/tau) * b + w_b` with continuous PSD `q_c = 2 * sigma_ss^2 / tau`:
   ```text
   Phi_bb = exp(-dt / tau) * I_3,     Q_bb,d = sigma_ss^2 * (1 - exp(-2*dt / tau)) * I_3
   ```
   - Acts as a leaky Bayesian prior bounding `P_{bb} <= sigma_ss^2` during unexcited periods.
   - **Trade-off `[DERIVED]`:** Setting small `sigma_ss` (`0.5 dpm`) and short `tau` (`10 min`) forces `0 dpm` sensors near zero **but** induces permanent shrinkage bias `E[b_inf] = P_inf / (P_inf + R_c/tau) * b_true` on real `2-5 dpm` drifts when quiet data is sparse! Keep **long-tau generous FOGM** (`tau >= 60 min`, `sigma_ss ~ 4-5 dpm`) or `b_0 + b_fogm` internally, plus decaying warmup process noise `Q_therm(t) = Q_0 * exp(-t / tau_warm)` in the first `15 min`.

2. **Directional Forgetting (Kulhavy & Karny 1984; Bittanti et al. 1990; Cao & Schwartz 2000) `[VERIFIED]`:**
   While sitting upright (`g_pcb ~ [0, 1, 0]^T`), observations have rank-1 Fisher information `h_k h_k^T / r_k` (`bx, bz in ker(g_pcb^T)`). In **Cao & Schwartz (2000)** information-matrix decomposition (`R = P^-1`):
   ```text
   R_2 = (R * h_k * h_k^T * R) / (h_k^T * R * h_k),     R_1 = R - R_2
   R_{k+1} = R_1 + lambda_k * R_2 + (h_k * h_k^T) / r_k
   ```
   Forgetting `lambda_k` acts **strictly along the excited direction `R_2`**, leaving orthogonal unexcited axes `R_1` completely untouched (`P` stays bounded; **Bittanti et al. 1990**).
   *(Equivalent covariance-space dual: add process noise `Q_k` only along `g_pcb * g_pcb^T`, or apply **VFF** strictly to `R_2`.)*

3. **Why Fortescue VFF-RLS & IAE Fail Under Arm Gestures `[VERIFIED + INFERRED]`:**
   - **Fortescue, Kershenbaum & Ydstie (1981)** `lambda(t) = max(lambda_min, 1 - e^2(t) / (N_0 * z(t) * sigma_0^2))`: a single un-gated arm gesture (`e^2 >> sigma_0^2`) slams `lambda -> lambda_min` and erases 20 minutes of good bias history! (**Paleologu, Benesty & Ciochina 2008** mitigate steady-state noise leakage via dual-window `sigma_e / sigma_v` comparison, yet still require outlier protection.)
   - **Innovation-based Adaptive Estimation (IAE, Mehra 1970; Mohamed & Schwarz 1999):** Cannot identify `3x3` `Q` from a scalar (`r = 1`) time-varying posture projection `g_pcb^T`, and cannot distinguish elevated measurement noise (`R`, arm gesture) from a process step (`Q`, RTS jump) `[VERIFIED]`.

### 3.3 Separating Arm-Gesture Outliers from True RTS Step Jumps `[VERIFIED + DERIVED]`
In heavy-tailed Kalman filtering (**Huang et al. 2017 IEEE TAES; Huang et al. 2018 IEEE TAC; Piche et al. 2012**), Student-`t` measurement scaling `xi_k` rejects measurement outliers while process scaling `lambda_k` adapts to state jumps. At a **single scalar epoch**, a large `|nu_k|` is mathematically ambiguous between an arm gesture (`R` outlier) and an RTS jump (`Q` step). Time-scale separation resolves the ambiguity cleanly:

1. **Intra-Epoch Outlier Rejection (Arm Gestures -> Inflate `R_rate`):**
   Weight every quiet-block observation with **Huber** (`min(1, c / |s_k|)`) or **redescending Cauchy** (`w = 1 / (1 + (s_k / c)^2)`) + exogenous motion-energy inflation (Section 4). Single spikes or bursts get `R_eff -> inf`.
2. **Cross-Epoch Step Detection (RTS Jump -> Winsorized Two-Sided CUSUM + Directional Boost):**
   From **Basseville & Nikiforov (1993)** and **Gustafsson (2000)**, feed **Winsorized (clipped)** normalized quiet-block innovations `s_tilde_k = clip(nu_k / sqrt(S_k), -c, +c)` (e.g. `c = 2.5`, `delta = 0.6`, threshold `h_cusum ~ 5.0-6.0`) into:
   ```text
   g_k^+ = max(0, g_{k-1}^+ + s_tilde_k - delta)
   g_k^- = max(0, g_{k-1}^- - s_tilde_k - delta)
   ```
   - A single `+8 sigma` arm-gesture spike adds at most `c - delta = 1.9 < h_cusum` (zero false alarm!).
   - Zero-mean swaying (`+2, -2, +2, -2`) cancels in signed summation.
   - A persistent signed RTS jump (`+1.5 to +2.5 sigma` over `4-6` quiet blocks) crosses `h_cusum` and triggers a **directional covariance boost** strictly along `g_pcb`:
     ```text
     P_{b,b} <- P_{b,b} + sigma_jump^2 * (g_pcb * g_pcb^T),    g_k^+ = g_k^- = 0
     ```
   - *(Alternative: a 2-mode **IMM** (`Blom & Bar-Shalom 1988`) with low-`Q` nominal vs directional high-`Q` jump mode, **provided** mode likelihoods use Huber/Student-`t` robustified residuals rather than raw Gaussian likelihoods!)*

### 3.4 Output-Only Shrinkage vs Double-Shrinkage `[VERIFIED + DERIVED]`
Never shrink or zero the internal Kalman state `b_hat` (doing so creates artificial residuals that fight CUSUM!). Apply **Empirical-Bayes / Spike-and-Slab shrinkage** (**James & Stein 1961; Breiman 1995; Johnstone & Silverman 2004**) strictly at the **output** `r_raw = g_pcb^T b_hat` using the **true posterior variance** `sigma_post^2 = g_pcb^T P_{b,b} g_pcb`:
- **Wiener / Nonnegative Garrote on Posterior Variance:**
  `r_out = r_raw * (r_raw^2 / (r_raw^2 + kappa * sigma_post^2))` (smooth `C^inf`, `O(r^3)` near zero -> quiet `0 dpm` floor, unbiased for `|r_raw| >> sigma_post`).
- **Gaussian Spike-and-Slab Posterior Mean (`(1-w)*N(0, v_0) + w*N(0, v_1)`):**
  Closed-form posterior inclusion probability `alpha(r_raw, sigma_post)` smoothly turns on compensation once repeated breathing/quiet blocks push `sigma_post` well below `|r_raw|` (`e.g. 1.87 dpm` chest drift emerges cleanly once `sigma_post -> 0.4 dpm`, fixing the `232252` `CHEST` suppression!).

---

## 4. Pillar 3: Motion-Induced Error Separation, Quiet Standing, Respiration, and Gestures

### 4.1 Separating Static `b_pcb` from Motion-Induced Gyro Errors `[VERIFIED]`
From **Groves (2013)**, **Titterton & Weston (2004)**, and **Kok, Hol & Schon (2017)**:
```text
omega_meas = b_pcb + (I + S_g + M_g) * omega_true + G_g * f_b + n_g + 0.5 * (theta x theta_dot)_coning + 0.5 * D * A^2
```
- **Why Online `S_g / M_g` Estimation Fails in VR (`Yang et al. 2020, RSS` `[VERIFIED]`):** Scale-factor `S_g` and misalignment `M_g` are structurally unobservable when still (`omega = 0`) and degenerate under planar or 1-axis human rotations; fitting them online during unconstrained human movement causes divergence.
- **Why Scalar `b_walk` Is Helpful but Incomplete `[DERIVED]`:** Adding `d_walk` (`alpha_walk(t) * d_walk` in the `5x5` ESKF) absorbs isotropic mean walking drift (`031027` study), preventing `SVF4` walking errors from contaminating `b_pcb` **only if** quiet ZARU blocks constrain `b_pcb` directly AND ZARU measurement covariance `R_rate(t)` inflates exponentially with motion energy so dynamic turning/dancing never writes into `b_pcb`!

### 4.2 Continuous Soft-ZARU Gating Across Sitting, Lying, and Quiet Standing `[VERIFIED + INFERRED]`
Replace binary `HOLD` / `PAUSED_POSTURE` with a continuous SHOE-like (**Skog et al. 2010; Wahlstrom & Skog 2021; Mancini et al. 2012**) multi-cue instability index for tracker `i`:
```text
E_i(t) = (1/sigma_a^2)*Var_W(||a_i||) + (1/sigma_w^2)*RMS_W^2(omega_i - b_hat_i) + (1/sigma_j^2)*RMS_W^2(a_dot_i)
R_rate,i(t) = R_base(posture_i) * exp( alpha * max(0, E_i(t) - E_0) )
```
*(where `R_base(standing) ~ 4x to 16x R_base(sitting/lying)` -> gentle `60-180 s` learning in quiet standing vs `10-20 s` in sitting/lying, smoothly dropping `K -> 0` the instant movement begins - **Valenti et al. 2015** continuous attenuation).*

#### Quiet Standing: Separating Bias Drift from Sway & Slow Deliberate Turns `[VERIFIED + INFERRED]`
1. **Verified Biomechanics (`Prieto et al. 1996; Mancini et al. 2012`):** Quiet bipedal postural sway concentrates energy in **`0.1-1.0 Hz`** and is **zero-mean** over `5-15 s` windows (`|integral (wy - b_hat) dt| < 1-2 deg`), whereas deliberate standing turns (`5-20 deg/s`) produce large net yaw excursion `|Delta psi_T|` and directional consistency `|mean(wy)| / RMS(wy) -> 1`.
2. **Fundamental Indistinguishability Limit (`IEEE Std 952` Allan Variance `[VERIFIED + DERIVED]`):** A steady whole-body standing rotation of `1 deg/min` (`0.0167 deg/s`) with zero step vibration lies in the exact same DC subspace as gyro bias `b_z`. **No single-IMU causal filter can separate them without an external reference.**
3. **Multi-Tracker Architectural Defense (`Bancroft & Lachapelle 2011; Weygers et al. 2020; Skog et al. 2010` `[INFERRED]`):**
   - **Foot / Shin `SHOE` Anchor:** Feet remain planted during standing conversation (`SHOE` quietness far stricter than torso), signaling foot pivots immediately to inflate torso `R_rate`.
   - **Common-Mode vs. Differential Torso ZARU (`WAIST` vs `CHEST`):** Real quiet-standing drift (`7-10 deg` in `2-3 min` = `~3.2 dpm` differential) moves `CHEST` relative to `WAIST` while tilt/foot cues are calm, whereas a slow whole-body turn rotates `CHEST`, `WAIST`, and `THIGHS` in common-mode! Weighting `R_rate` up when upper/lower trackers exhibit correlated unidirectional yaw rate (and gating standing ZARU via excursion + foot quietness) eliminates `WAIST`/`CHEST` standing split without absorbing intentional whole-body turns.

### 4.3 Respiration (`0.2-0.4 Hz`) & Arm/Talk Gestures (`8-10 deg`) `[VERIFIED + DERIVED]`
1. **Respiration Rejection (`Bates et al. 2010; Cesareo et al. 2018`):**
   - Uniform `5 s` boxcar (`blk5`) leaks `21.2%` (`-13.5 dB`) at `0.30 Hz` (`18 breaths/min`).
   - Switching to a **`10-15 s` Hann-tapered window** (evaluated with `5 s` stagger hop, still zero-alloc!) pushes sidelobes **`< -31 dB` everywhere above `0.20 Hz`**, cancelling the entire `0.2-0.4 Hz` breathing band regardless of breath-rate variability `[DERIVED]`.
2. **Sitting Gesture Rejection (`Chang 2014; IRLS`):**
   - Exogenous high-pass (`> 0.5 Hz`) gyro/jerk energy inflates `R_rate(t)` immediately at gesture onset (preventing gradual-ramp masking).
   - **Redescending Cauchy IRLS** (`w_Cauchy = 1 / (1 + (nu / (c * sqrt(S)))^2)`) replaces Huber on quiet-block updates so sustained `8-10 deg` sitting torso twists collapse toward `w -> 0` instead of exerting constant `+-c*sigma` pull `[DERIVED]`.

---

## 5. Ranked Top 3 Concrete Architectural Upgrades Over `5b1a5f32` `[JUDGMENT]`

| Rank | Upgrade Name | Complexity & Budget (`API 26`, `<10 us`) | Core Physical Intuition ("On Fingers") | What Gets Better | Remaining Irreducible Compromises / Failure Modes |
|---|---|---|---|---|---|
| **1 (Recommended)** | **Unified `5x5` Downstream ESKF `[theta, b_pcb, d_walk]`** + Soft-ZARU (`12 s` Hann + Cauchy + `R_stand`) + **Brink PSKF** + **Winsorized CUSUM Directional Boost** + **Output-Only Spike-Slab** | **Medium.** `9` trackers x `5x5` Joseph ESKF (`~1.5-3.0 us/tick`, zero alloc). Keeps `9x9` `S^1` `SVF4`+`TinyOri` graph as pure measurement sensor. | One continuous state `[theta, b_pcb, d_walk]` and covariance `P` runs everywhere. During holds (`68%`), `P` rotates `b_pcb` uncertainty through `g_pcb(q)` across stand/sit/lie; when `SVF4` fires (`32%`), `SVF4` snaps `theta` and `PSKF` protects `b_pcb` from post-hold spikes. | Eliminates `HOLD` cliff (`33%` standing drift fixed); fixes `t=0` `phi_pcb` lag on thermal/RTS jumps; ends double-shrinkage on `1.87 dpm` chest; cuts `0.30 Hz` breath leakage & `8.45 deg` arm-gesture pull. | `1 deg/min` whole-body standing turn with planted/sliding feet remains unobservable without HMD/mag; `b_walk` vs `b_z` still needs occasional quiet ZARU if user walks nonstop; post-VQF residual bias still depends on firmware VQF behavior. |
| **2 (Low-Risk Surgical)** | **Drop-in `5b1a5f32` RLS Patch:** Enable Standing Soft-ZARU Output + **Cao-Schwartz Directional Forgetting** + **Winsorized CUSUM** + **`12 s` Hann + Cauchy** + **Single Output Shrinkage** | **Low.** Keeps `AutoHeadingRecovery` MHE + `SeatedLyingDriftEstimator` structure (`< 1 us/tick` delta). | Patches the four sharpest leaks in the current RLS without rewriting the `AutoHeadingRecovery` target pipeline. | Fixes quiet standing creep, `1.87 dpm` double-shrinkage, `0.30 Hz` breath leakage, and cross-axis covariance windup under shorter `tau`. | Still suffers `t=0` cumulative `phi_pcb`/`c_0` history smearing on RTS step jumps, and lacks true `P_{theta,b}` cross-covariance / PSKF post-hold spike protection. |
| **3 (Long-Term North Star)** | **Unified `6x6` Global-Error ESKF / Imperfect IEKF (`SO(3) x R^3`)** Replacing On-Tracker VQF Yaw/Bias | **High.** Requires raw un-biased gyro/accel streams or disabling VQF rest-bias across tracker firmwares. | Single physics-exact estimator for tilt, yaw, and 3D bias (`R_wb` + `b_pcb`): gravity continuously calibrates `b_x, b_y` (`g_pcb` perp), `SVF4`/ZARU calibrate `b_z`. | Eliminates VQF double-bias fighting, VQF Firmware jumps, and upstream tilt-filter lag leakage into yaw. | Violates current zero-upstream-VQF-change contract; sensitive to accelerometer vibration/linear-accel leakage into tilt if `R_acc` gating is loose. |

---

## 6. Verified Bibliography (Retrieved via `search_web`)

1. **Sola, J. (2017).** *Quaternion kinematics for the error-state Kalman filter.* `arXiv:1711.02508` (`https://arxiv.org/abs/1711.02508`).
2. **Sola, J., Deray, J., & Atchuthan, D. (2018/2021).** *A micro Lie theory for state estimation in robotics.* `arXiv:1812.01537` (`https://arxiv.org/abs/1812.01537`).
3. **Barrau, A., & Bonnabel, S. (2017).** *The Invariant Extended Kalman Filter as a Stable Observer.* IEEE TAC 62(4):1797-1812 (`arXiv:1410.1465`, `https://arxiv.org/abs/1410.1465`).
4. **Barrau, A., & Bonnabel, S. (2018).** *Invariant Kalman Filtering.* Annu. Rev. Control Robot. Auton. Syst. 1:237-257 (`DOI: 10.1146/annurev-control-060117-105010`).
5. **Hartley, R., Ghaffari, M., Eustice, R. M., & Grizzle, J. W. (2020).** *Contact-aided invariant extended Kalman filtering for robot state estimation.* IJRR 39(4):402-430 (`https://arxiv.org/abs/1904.09251`).
6. **Groves, P. D. (2013).** *Principles of GNSS, Inertial, and Multisensor Integrated Navigation Systems* (2nd ed.). Artech House (`https://www.artechhouse.com/Principles-of-GNSS-Inertial-and-Multisensor-Integrated-Navigation-Systems-Second-Edition-P1532.aspx`).
7. **Farrell, J. A. (2008).** *Aided Navigation: GPS with High Rate Sensors.* McGraw-Hill.
8. **Titterton, D. H., & Weston, J. L. (2004).** *Strapdown Inertial Navigation Technology* (2nd ed.). AIAA / IET.
9. **Kok, M., Hol, J. D., & Schon, T. B. (2017).** *Using Inertial Sensors for Position and Orientation Estimation.* Found. Trends Signal Process. 11(1-2).
10. **Noureldin, A., Karamat, T. B., & Georgy, J. (2013).** *Fundamentals of Inertial Navigation, Satellite-based Positioning and their Integration.* Springer (`https://link.springer.com/book/10.1007/978-3-642-30466-8`).
11. **Huang, G. P., Mourikis, A. I., & Roumeliotis, S. I. (2010).** *Observability-based Rules for Designing Consistent EKF SLAM Estimators.* IJRR 29(5):502-528.
12. **Hesch, J. A., Kottas, D. G., Bowman, S. L., & Roumeliotis, S. I. (2014).** *Consistency Analysis and Improvement of Vision-aided Inertial Navigation.* IEEE T-RO 30(1):158-176 (`https://ieeexplore.ieee.org/document/6604169`).
13. **Schmidt, S. F. (1966).** *Applications of State-space Methods to Navigation Problems.* Advances in Control Systems, Vol. 3, pp. 293-340.
14. **Brink, K. M. (2017, 2020).** *Partial-Update Schmidt-Kalman Filter.* JGCD 40(9):2214-2228 & Erratum JGCD 43(11):2191 (`https://arc.aiaa.org/doi/10.2514/1.G002808`).
15. **Bierman, G. J. (1977).** *Factorization Methods for Discrete Sequential Estimation.* Academic Press.
16. **Markovic, I., Cesic, J., & Petrovic, I. (2016/2017).** *On wrapping the Kalman filter and estimating with the SO(2) group.* FUSION 2016 / `arXiv:1708.05551` (`https://arxiv.org/abs/1708.05551`).
17. **Mahony, R., Hamel, T., & Pflimlin, J.-M. (2008).** *Nonlinear Complementary Filters on the Special Orthogonal Group.* IEEE TAC 53(5):1203-1218 (`https://ieeexplore.ieee.org/document/4524058`).
18. **Grip, H. F., Fossen, T. I., Johansen, T. A., & Saberi, A. (2012, 2013).** *Attitude Estimation Using Biased Gyro and Vector Measurements...* IEEE TAC 57(5):1332-1338; ACC 2013:272-279.
19. **Berkane, S., & Tayebi, A. (2019).** *Attitude Estimation with Intermittent Measurements.* Automatica 105:415-421.
20. **Laidig, D., & Seel, T. (2023).** *VQF: Highly Accurate IMU Orientation Estimation with Bias Estimation and Magnetic Disturbance Rejection.* Information Fusion 91:187-204 (`https://arxiv.org/abs/2203.17024`).
21. **Roumeliotis, S. I., & Burdick, J. W. (2002).** *Stochastic cloning: A generalized framework for processing relative state measurements.* IEEE ICRA 2002:1788-1795.
22. **Qin, T., Li, P., & Shen, S. (2018).** *VINS-Mono: A Robust and Versatile Monocular Visual-Inertial State Estimator.* IEEE T-RO 34(4):1004-1020.
23. **El-Sheimy, N., Hou, H., & Niu, X. (2008).** *Analysis and Modeling of Inertial Sensors Using Allan Variance.* IEEE Trans. Instrum. Meas.; **IEEE Std 952-1997**.
24. **Quinchia, A. G., Falco, G., Falletti, E., Dovis, F., & Ferrer, C. (2013).** *A Comparison between Different Error Modeling of MEMS Applied to GPS/INS Integrated Systems.* Sensors.
25. **Fortescue, T. R., Kershenbaum, L. S., & Ydstie, B. E. (1981).** *Implementation of self-tuning regulators with variable forgetting factors.* Automatica 17(6):831-835.
26. **Paleologu, C., Benesty, J., & Ciochina, S. (2008).** *A Robust Variable Forgetting Factor RLS Algorithm for System Identification.* IEEE SPL 15:597-600 (`DOI: 10.1109/LSP.2008.2001559`).
27. **Kulhavy, R., & Karny, M. (1984); Bittanti, S., Bolzern, P., & Campi, M. (1990); Cao, L., & Schwartz, H. (2000).** *Directional Forgetting under Incomplete Excitation & Information-Matrix Decomposition.* Automatica 26(5):929-932; Automatica 36(11):1725-1731.
28. **Basseville, M., & Nikiforov, I. V. (1993); Gustafsson, F. (2000); Willsky, A. S., & Jones, H. L. (1976).** *Detection of Abrupt Changes (CUSUM / GLR).* Prentice Hall / Wiley / IEEE TAC AC-21(1):108-112.
29. **Blom, H. A. P., & Bar-Shalom, Y. (1988).** *The interacting multiple model algorithm for systems with Markovian switching coefficients.* IEEE TAC 33(8):780-783.
30. **Mehra, R. K. (1970); Mohamed, A. H., & Schwarz, K. P. (1999).** *Innovation-based Adaptive Kalman Filtering.* IEEE TAC AC-15(2):175-184; J. Geodesy 73(4):193-203.
31. **Huang, Y., Zhang, Y., Wu, Z., Li, N., & Chambers, J. A. (2017, 2018); Piche, R., Sarkka, S., & Hartikainen, J. (2012).** *Student-t Robust & Adaptive Kalman Filtering.* IEEE TAES 53(3):1545-1554; IEEE TAC 63(2):594-601.
32. **Karlgaard, C. D., & Schaub, H. (2007); Chang, G. (2014).** *Huber Divided Difference & Mahalanobis-Gated Robust Kalman Filtering.* JGCD 30(3):885-891; J. Geodesy 2014.
33. **James, W., & Stein, C. (1961); Breiman, L. (1995); Johnstone, I. M., & Silverman, B. W. (2004).** *Shrinkage & Empirical-Bayes Needles-and-Straw Thresholding.* Annals of Statistics 32(4):1594-1649.
34. **Yang, Y., Geneva, P., Zuo, X., & Huang, G. (2020).** *Online IMU Intrinsic Calibration: Is It Necessary?* RSS 2020.
35. **Skog, I., Handel, P., Nilsson, J.-O., & Rantakokko, J. (2010); Wahlstrom, J., & Skog, I. (2021).** *Zero-Velocity Detection (SHOE) & Fifteen Years of Progress at Zero Velocity.* IEEE TBME 2010; IEEE Sensors J. 21(2):1139-1151.
36. **Valenti, R. G., Dryanovski, I., & Xiao, J. (2015); Bancroft, J. B., & Lachapelle, G. (2011); Weygers, I. et al. (2020).** *Continuous Accel Gain Attenuation & Multi-IMU / Joint Kinematic Drift-Free Fusion.* Sensors 15(8), 11(7); IEEE Sensors J. 20(14).
37. **Prieto, T. E. et al. (1996); Mancini, M. et al. (2012); Bates, A. et al. (2010); Cesareo, A. et al. (2018).** *Postural Sway Band (`0.1-1.0 Hz`), ISway Jerk/RMS Metrics, and Thoracic Respiration (`0.2-0.4 Hz`) IMU Cancellation.*
