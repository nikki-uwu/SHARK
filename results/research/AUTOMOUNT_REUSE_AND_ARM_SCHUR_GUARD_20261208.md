# Auto-Mount OTPE Reuse, `resetYaw` Conjugation & Cold Ch1 Arm Schur Guard (2026-12-08)

Consolidated permanent research and verification report covering the Dec 7-8, 2026 live-recording diagnostics, corpus crossing-point study, honest `NO-GO` verdicts, Track 1 (Step 1 `Event C` + Track A Auto-Mount OTPE reuse), `ref_v4_1` head-roll forensics, and Track 2 (`Event B` cold Ch1-only 2D Fisher Schur arm collinearity guard `V_SCH25_SCL`).

**Shipped Commit Ledger (Verified Python + 1-to-1 Kotlin Parity):**

| Track / Milestone | `SHARK` (`origin/main`) | `SlimeVR-Server` (`origin/alpha/v1`) | Scope |
|---|---|---|---|
| Viewer Stock Overlay & Cache Migration | `b9cb12a` | `6158423a9` | Viewer pure-Stock (`SHARK OFF`) mode & 3rd overlay, `33/33` caches |
| Step 1 (`Event C`, Python) + Viewer `Tau EMA` | `4e1bea8` | - | `resetYaw()` <-> `OnlineMountingEstimator` conjugation (Python), Viewer `Tau EMA` live preview, Steps 2-3 `NO-GO` verdicts |
| Track 1 (`Track A` + `Event C` Kotlin) | `682905d` (`a22af8e` docs) | `34f611d6b` | All-edge MAP priors, single shrinkage, per-edge `strap_gamma < 0.65` OTPE reuse, full `R_right` strap transport (`75 deg`), Kotlin `Event C` parity |
| Track 2 (`Event B`, `V_SCH25_SCL`) | `c6c33f1` (`65be9bb` docs) | `3a108e326` | Cold Ch1-only Cauchy-weighted 2D Fisher Schur arm guard (`sch_g < 0.25 && |dpsi| < 10 deg`) |

---

## 1. Three-Screenshot Live-Replay Forensics (`001316` & `023041`)

Three concrete visual anomalies spotted by `nikki` in the 3D Replay Viewer (`ref_v4_1` offline baseline) were triaged strictly signal-first before any production math edit:

| Event | Capture & Window | Observed Symptom | Physical Triage Classification | Outcome |
|---|---|---|---|---|
| **Event A** | `rec_2026-12-07_001316` Chest `@ 457 s` | `+4.0 deg` apparent Chest yaw wiggle during T-pose + sharp head turns | **Offline Ref (`ref_v4_1`) artifact** (not SHARK) | Confirmed SHARK `applied_yaw` was flat (`+2.02 deg`, `0.00 deg` move, identical to Stock `+3.95 deg`); no live edit |
| **Event B** | `rec_2026-12-07_001316` `R_Arm @ 610-650 s` | `-9.5 deg` false right-arm yaw dip during bicep curls | **Real live physics bug** (`BgRef Ch1` `d_eff` overconfidence) | Fixed in Track 2 (`V_SCH25_SCL`, `c6c33f1` / `3a108e326`; Sec. 5) |
| **Event C** | `rec_2026-11-30_023041` `R_Shin @ R1 = 1150 s` (`~25 min`) | Instant `+16..18 deg` `R_Shin` bone jump immediately after tap yaw reset | **Real live architectural bug** (`resetYaw()` <-> `OnlineMountingEstimator`) | Fixed in Step 1 (`4e1bea8` Python / `34f611d6b` Kotlin; below) |

### 1.1 Event A (`001316` Chest `+4.0 deg @ 457 s`)
- Raw signal audit proved SHARK held Chest `applied_yaw = +2.02 deg` completely flat (`0.00 deg` excursion) throughout the T-pose and rapid head-turn burst, matching Stock SlimeVR (`+3.95 deg` flat).
- The `+4.0 deg` jump on the `Online - Ref` plot came 100% from offline `ref_v4_1` responding to sharp head turns during T-pose.

### 1.2 Event B (`001316` `R_Arm -9.5 deg @ 610-650 s`)
- During bicep curls, effective elbow-to-controller distance `d_eff` shortened by `-1.5 cm` relative to the earlier T-pose (`0.3857 m` from T-pose vs `0.371 m` during curls).
- Because the upper arm stayed nearly stationary along a single collinear geometry, the `-1.5 cm` lever-arm shift projected directly onto arm heading at `~0.85 deg/mm` (`~-12 deg` bias).
- The Ch1 1D circular HMM treated `d_eff` as known with zero cross-covariance (a textbook Schmidt-Kalman "consider" parameter failure), barely cleared the G8 uncertainty gate (`sig = 9.23 deg <= 10.0 deg`), and published with full authority (`ld[8] = 0.0`, `tau = 2.0 s`), driving identical dips in Full (`-9.28 deg`) and Equalized (`-9.49/-9.50 deg`) replays while `Ch2` had `0` solves.

### 1.3 Event C (`023041` `R_Shin +16..18 deg @ R1 = 1150 s`) & Shipped Fix (`4e1bea8` / `34f611d6b`)
- **Root Cause:** `OnlineMountingEstimator` (`OME`) held a large learned right-shin mounting offset (`m_hat = -18.05 deg`) prior to manual tap yaw reset `R1 = 1150.0 s`. `resetYaw()` (`TrackerResetsHandler.kt` / `HumanSkeleton`) reset raw `R_adj` without accounting for downstream `online_mount_deg`, while `om_reset_yaw_njit()` kept `m_hat = -18.05 deg` active across the yaw reset. Immediately after `R1`, the bone received an instant `+17.85 deg` double-applied jump that stayed invisible to `AutoHeadingRecovery` and `BgRef` (both of which debias `rc=1` relative to raw `R_adj(R1)`).
- **Shipped Conjugation Fix:**
  - **Uncalibrated mode:** On `onYawReset`, latch `omYawComp` and compose downstream conjugation `Ry(psi_AH + om_yaw_comp) * R_adj * Ry(-m_hat)` across `OnlineMountingEstimator`, `IkHeadingManager`, `AutoHeadingRecovery`, `HighDisturbanceTrackerFilter`, `AnalyticalSmoothSpine`, and replay runners (`effLeftYaw = ahYaw + omYawComp`, Zone 1A/1B `+yawComp`, `onYawOrRecenterPause` preservation, clean clearing on `resetFull` / `resetMounting` / disable).
  - **Calibrated mode:** Pass `extraYawOffsetRad` into `TrackerResetsHandler` / `HumanSkeleton` so physical mounting and `yawResetOffsetRad` are preserved without `TinyOri` prior conflict.
- **Verified Impact (`4e1bea8` Python + `34f611d6b` Kotlin):**
  - `023041 Eq@0s`: `R_SHIN` yaw median `13.80 -> 3.86 deg` (`-9.94 deg`), `R_KNEE` joint `9.83 -> 1.25 deg` (`-8.58 deg`), `L_SHIN` `4.61 -> 1.93 deg`, `KPI-10` anomalies `214 -> 71` (`-67%`).
  - Stage 2 (all 5 multi-reset clips): every clip improved (`102938 -1.17 deg`, `230708 LT -1.09 deg`).
  - Stage 3 (`33`-clip Etalon + `085001`): **`0 / 34` regressions `> +1.0 deg`** (`26/34` exact `0.00 deg`).
  - Tests & parity: `6` regression tests in `shark_py/tests/test_reset_yaw_online_mounting.py` + `5/5` in `ResetYawOnlineMountingTest.kt`; Python-vs-Kotlin parity on `023041 Eq@0s` (`430,327` frames) verified `omYawComp = 0.000000 deg` at both resets and `online_mount = 0.000000 deg` on all frames.

---

## 2. 33-Clip (`11.5 hr`) Crossing-Point Study, Viewer Previews & Honest `NO-GO` Verdicts

### 2.1 Real Drift Rates & Real-vs-Equalized Crossing Points (`33` Clips, `11.5 hr`)
- **Measured real gyro wear drift:**
  - Legs + torso: median **`0.50 deg/min`** (`p90 = 1.38 deg/min`; `WAIST` exceeded `1.5 deg/min` in `20%` of spans).
  - Upper arms: median **`0.14 deg/min`** (`100% < 0.5 deg/min`).
- **Initial human reset error:** Real user resets start **`3.55 deg`** off on legs/torso (shins **`5.8 deg`**) and **`23.1 deg`** off on upper arms.
- **SHARK vs Stock SlimeVR Crossing Points:**
  - **Real user resets:** **Minute 0** (SHARK `4.31 deg` vs Stock `7.85 deg` overall; `3.73 deg` vs `12.63 deg` at `15 min+`).
  - **Clean resets (`<= 3 deg` initial error):** **Minute 2.0**.
  - **Hypothetical `0.0 deg` perfect Equalize:** **`~3-4 min`** (legs/torso) and **`~20-30 min`** (upper arms).

### 2.2 Replay Viewer Stock (`SHARK OFF`) Overlay & Interactive `Tau EMA` Preview
- **Pure Stock Overlay (`b9cb12a`):** Added `shark_enabled=False` / `--no-shark` (byte-exact identical when `shark_enabled=True`) as both a `Ref + Stock` mode switch and a simultaneous 3rd `Ref + SHARK + Stock` amber overlay (3D viewport + dashed amber yaw-error curves) synced with Equalize (`001316` Equalized Stock `0.00000 deg` init error in `1.62 s`; full `001316` SHARK `1.63 deg` vs Stock `2.34 deg` mean).
- **Interactive `Tau EMA` Live Preview (`4e1bea8`):** Added browser-side `Off / 15s / 30s / 45s / 60s / 120s` post-smoothing preview (`13-22 ms` compute, `< 1 ms` cached) in `tools/shark_replay_viewer.{py,html}` to inspect temporal stiffness directly on plots without altering live tracking outputs.

### 2.3 Honest Tier 4 `NO-GO` Verdicts (4-Tier `+-1 deg` Bar)
Both initial candidate interventions for jitter and Event B were evaluated across the full corpus and honestly rejected as **Tier 4 NO-GO** (fixing one artifact while regressing broader clips):

1. **Step 2 (`NO-GO`) - Global `BgRef Ch1` `ll *= alpha` Schur Discount:**
   - Suppressed `001316` collinear bicep-curl bias (`-9.49 -> -2.98 deg`), **but regressed `7 / 7` other ref-backed arm clips (`+1.09..+9.97 deg`)** by pushing legitimate cold `20-30 deg` arm acquisitions below the hard G8 `sig <= 10.0 deg` publication gate cliff.
   - Directly motivated Track 2's gated cold-only small-step design (`V_SCH25_SCL`, Sec. 5).
2. **Step 3 (`NO-GO`) - Unconditional Output Post-EMA (`tau = 15..60 s`):**
   - In open-loop stiffness exploration, pure EMA (`tau = 30..60 s`) dominated deadband and 2-speed switching on the Pareto frontier (cutting RMS wander `5.52 -> 1.4..1.9 deg/min`, cutting `0-5 min` worse-than-Stock fraction `5.5% -> 1.8%`, improving clean-reset `0-5 min` p95 `5.21 -> 4.95 deg`, and halving `001316` `R_Arm` dip `-9.1 -> -4.6 deg` at `+0.18..+0.35 deg` mean cost).
   - However, applied unconditionally across the full corpus, `tau = 15..60 s` monotonically worsened every MAE metric (**`+0.14..+0.47 deg` overall**, **`2..6` clips `> +1.0 deg`**) by lagging genuine acquisition ramps, and cannot correct systematic biases such as Event C (`R_Shin +18 deg`).
   - Kept strictly as a Replay Viewer preview slider; any future production output stiffness must be steady-state / post-acquisition gated.

---

## 3. Track A: Auto-Mount Bone-Center Jump & OTPE Reuse (`682905d` / `34f611d6b`)

### 3.1 Four Verified Root Causes
Forensic code inspection of `ContinuousAutoMount`, `UnifiedCalibrationSolver`, `OnlineTrackerPositionEstimator` (`OTPE`), and `IkHeadingManager` identified four stacked defects causing calibrated straps to jump to the exact bone midpoint (`48.5-49%`) and wipe to gray unlearned state after running Auto-Mount:

1. **Dead Prior Wiring (`uNomPriors` / `usingLearnedU` unread):** Callers populated `uNomPriors` and `usingLearnedU` (for leg edges `2..5` only) and passed them into `UnifiedCalibrationSolver.SolveConfig`, where both fields were **never read** in Kotlin (`UnifiedCalibrationSolver.kt`) or Python (`calib_unified_map.py`).
2. **Zero-Centered MAP Prior + Double Shrinkage + `nom50` Midpoint Clamp:** `evalPriorResiduals` anchored every edge's strap prior at `(0, 0, 0)` (the joint center), shrinking `nikki`'s `31.4 cm` thigh to `11.5-13.4 cm` on ski-pose Auto-Mount slices (`strapGamma ~ 0.50-0.57`). `projectStrapEdgeWarmStart` then multiplied by `g` a **second time** (`g6` double shrinkage) and clamped near `nom50Priors` (`0.5 * L`), pinning thigh straps to **`19.4-19.6 cm` on a `40 cm` femur (`48.5-49%` dead midpoint)**.
3. **Blind Overwrite + 3 s Verification Wipe:** `buildStrapWarmStart` emitted every edge regardless of observability (even at `g = 0.03`) and blindly overwrote converged GREEN `OTPE` straps and `ik_heading_config.yml` on disk (`IkHeadingManager.kt`). Three seconds of subsequent walking produced `du ~ 11 cm > 6.5 cm`, failed `OTPE` verification, and wiped the straps to gray unlearned (`-0.5 * L` in the 3D visualizer).
4. **`25 deg` Wipe Cliff + `gyroFix` Room-Turn Leak (plus Online Leg Excitation Gate):** Transporting `OTPE` strap vectors using only `mountRotFix * tposeDownFix` omitted `mountingOrientation * attachmentFix` and leaked room-turn `gyroFix` deltas into `mountRotFix`. Turning `> 25 deg` in the room tripped `OTPE`'s `25.0 deg` hard-wipe cliff instead of rotating `uHat` cleanly by `R_new^-1 * R_old` (while online `OTPE` legs still require `MIN_EDGE_K_FROB = 4.0` + upright posture, blocking rapid re-learning during squats/ski-poses).

### 3.2 Shipped Architecture (`SHARK @ 682905d`, `SlimeVR-Server @ 34f611d6b`)
1. **All-Edge `0..8` MAP Priors:** Wired `u_nom_priors` / `anat_cold` across all edges `0..8` into `eval_prior_residuals` / `evalPriorResiduals` so unexcited edges anchor to learned or anatomical cold priors, never `(0, 0, 0)`.
2. **Single Shrinkage & Clean Physical Bounds:** Removed double `g6` shrinkage and the `15 cm` `nom50_priors` midpoint clamp in `projectStrapEdgeWarmStart`, replacing them with clean radial bounds, `[0.10 * L, 0.95 * L]` axial bounds, and `0.44 m` norm bounds. Aligned cylindrical `_within_nom_njit` / `isEdgeWithinNominalDev` identically in Python and Kotlin so valid `32-36 cm` straps load cleanly while corrupted radial YAML outliers stay rejected.
3. **Per-Edge `strap_gamma < 0.65` OTPE Reuse & Selective Persistence:** Added `mergeWarmStartPerEdgeGuarded` / `load_warm_start_per_edge_guarded` with `allowKeepMask` across all three calibrators (`ContinuousAutoMount`, `PhysicsProportionsCalibrator`, `FirstTimeSetupCalibrator`). Edges below `strap_gamma = 0.65` keep their existing converged `OTPE` strap estimate; `edgeKeptInLastMerge` drives selective `ik_heading_config.yml` persistence (surviving `onMountingReset()` promotion), and per-edge `isEdgeWarmTrusted` keeps the 3D skin visualizer trust indicator honest.
4. **Full Right-Side `R_right` Strap Transport (`75.0 deg`):** Switched `OTPE` strap transport to full FP64 zero-alloc right-side rotation `R_right = mountingOrientation * attachmentFix * mountRotFix * tposeDownFix` (`copyRightMountRotD` in Kotlin, `tracker_get_right_mount_rot_s_njit` in Python), eliminating the `gyroFix` room-turn leak, and raised `MOUNT_ROT_INVALIDATE_DEG` from `25.0` to `75.0 deg`.

### 3.3 Track 1 Verification Metrics (Track A + Kotlin Event C)
- **Ski-Pose vs Full-Walk Behavior (`044516 [10.9..52 s]`, `225832 [0..42 s]`, `001800 [0..42 s]`):** Pre-seeded `31.4 / 35.7 cm` straps preserved with **`0.00 cm` collapse** on ski-pose Auto-Mount slices; full walking captures (`strap_gamma = 0.80..0.95`) update straps cleanly; `+65 / +80 / +125 deg` room turns preserve **`8 / 8` edges GREEN (`< 1e-11 m` transport error)**.
- **Python Suite (`682905d`):** `pytest shark_py/tests/ -q` **`162 passed, 17 skipped, 0 failed`** (`test_automount_otpe_reuse.py` `13/13`), `tools/gate_and_pr_check.py --pr-check` **PASS**.
- **Kotlin Suite (`34f611d6b`):** Clean retained-XML (`:server:core:cleanTest :server:core:test -PexcludeSoak -PtestForks=4`): **`44` XMLs, `858` tests, `857` passed, `0` failed, `0` errors, `1` optional `001619` skip** (`AutoMountOtpeReuseTest 6/6`, `ResetYawOnlineMountingTest 5/5`, `OvernightUnifiedIntegrationTest 8/8`).
- **Tier 2 Quiet-CPU Soak & JVM Hygiene:** `PerformanceAndLeakSoakTest`: **`12.726 us/tick` steady / `14.846 us/tick` active-reset** (`p95 = 19.0 us`, `p99 = 31.7 us`, **`0.000000 mm` stretch**); `javap` **`0 / 3,296` methods `>= 8,000 B`** (max `7,590 B`), `0` hot-path `Ref$*` boxes, `copyRightMountRotD` `0` allocations; Spotless `0` violations.
- **Python-vs-Kotlin Parity:**
  - `023041 Eq@0s` (`430,327` f): `omYawComp = 0.000000 deg` at both resets, `online_mount = 0.000000 deg` all frames.
  - `001316` (`124,152` f): `applied_yaw max = 0.000607 deg`, `strap max = 0.000003 cm`.
  - `044516` ski: `E0..E5 = 0.000000 cm`, `strapGamma <= 0.000003`.
- **Independent `Model: "pro"` PR Review:** Pass 1 (`0 P0 / 1 P1 / 2 P2`) -> fixed -> Pass 2 hunk re-review **`APPROVE (0 P0 / 0 P1 / 0 P2)`**.

---

## 4. `023041` Chest `+5 deg` Head-Roll `ref_v4_1` Artifact (`450..1020 s`)

Visual inspection of `rec_2026-11-30_023041` flagged a recurring `+5 deg` Chest yaw sawtooth between `450` and `1020 s`. Signal-first correlation analysis proved it is **100% an offline `ref_v4_1` pose-dependent artifact** - neither physical chest-strap twist nor a SHARK solver bug:

- **Physical Independence Proof:**
  - `Waist -> Chest` correlation with the sawtooth: **`corr = -0.004`**.
  - `Hip -> Chest` correlation: **`corr = -0.095`**.
  - Raw `Chest - Waist` IMU relative angle correlation: **`corr = -0.007`**.
  - All 6 remaining body trackers stay flat throughout `450..1020 s`.
- **Driving Mechanism:** Gentle left head-roll (`-2..-9 deg`, **`corr = +0.462`**) flexes the upper spine relative to `ref_v4_1`'s rigid **`2x`-weighted `d_com` Chest -> Neck lever arm**, pulling offline Chest yaw whenever the user tilts their head left.
- **Parked Hypothesis (Untested - Do Not Treat as Verified Result):** Downweighting `d_com` (`2.0x -> 1.0x`) in a future `ref_v4_2` offline reference rebuild is parked as an **untested hypothesis** to reduce head-roll coupling without touching live SHARK code.

---

## 5. Track 2: Event B Cold Ch1-Only 2D Fisher Schur Arm Guard (`V_SCH25_SCL`, `c6c33f1` / `3a108e326`)

### 5.1 Why `Ch2` Did Not Fire & Why Loosening `m_ua_eff` (`8 -> 10 deg`) Is Harmful
- Forensic replay of `001316` and `232252` showed `Ch2` passed **`96-100%`** of bicep-curl geometry gates (`21-27` bins), yet stayed inactive (`0` solves) solely because of the Pass-1 `m_ua_eff` calibration gate (`ARM_CH2_SIG_CAL_MAX_DEG = 8.0 deg` on `001316`; hardcoded `use_ep = False` on `232252`).
- **Why loosening `8.0 -> 10.0 deg` is `NO-GO`:** Allowing higher-uncertainty Ch1 bins to calibrate `m_ua_eff` injects `-6..-8 deg` systematic bias directly into the calibrated `Ch2` offset, poisoning downstream `Ch2` solves rather than fixing the underlying Ch1 collinearity.

### 5.2 Dimensionless Physics of `V_SCH25_SCL`
For each active non-swapped Ch1 bin `m` (`ch1_weff[m] > 0`), let `r_i = sqrt(max(1e-12, c_i - 2 * l_ua * (a_i * cos(psi_m) + b_i * sin(psi_m))))` be the modeled elbow-to-hand distance at smoothed bin heading `psi_m`, residual `res_i = r_i - d_m`, and angular sensitivity:

$$g_i = \frac{\partial r_i}{\partial \psi} = \frac{l_{\mathrm{ua}}\,(a_i \sin\psi_m - b_i \cos\psi_m)}{r_i}$$

Accumulating the Cauchy-IRLS-weighted 2D `(psi, d_eff)` Fisher information matrix over the sampled observations `nu` in each bin with `w_i = (w_m / nu) / (1 + res_i^2 / delta^2)` (`delta = 0.055 m`):

$$I_{\psi\psi} = \sum w_i g_i^2, \qquad I_{\psi d} = -\sum w_i g_i, \qquad I_{dd} = \sum w_i$$

yields the dimensionless Schur-complement observability ratio:

$$\mathrm{sch}_g = \frac{I_{\psi\psi} - I_{\psi d}^2 / I_{dd}}{I_{\psi\psi}} = 1 - \frac{I_{\psi d}^2}{I_{\psi\psi} I_{dd}} = 1 - R^2 \in [0, 1]$$

- **Scale Invariance:** Because any uniform user-height or limb-length scaling factors out identically from `I_pp`, `I_pd^2`, and `I_dd`, `sch_g = 1 - R^2` is strictly dimensionless and invariant across tall and short users.
- **Exact Guard Trigger (`ARM_CH1_SCHUR_GUARD_MAX = 0.25`, `ARM_CH1_SCHUR_GUARD_DPSI_DEG = 10.0`):**
  - Evaluated strictly when **`ch2_bins_used == 0`**, **`ab_ch1 >= 1`**, **`!is_anch`** (cold unanchored arm), the initial Ch1 candidate would pass G8, **`|wrap_deg(psi_cand - psi_prev)| < 10.0 deg`**, and **`sch_g < 0.25`**.
  - When triggered, scales non-swapped Ch1 bin log-likelihoods by **`ll *= sch_g`** and re-runs the 1D circular HMM, inflating posterior uncertainty cleanly across the G8 gate without arbitrary hard blocking of genuinely excited arcs.
- **Why Cauchy Weighting and `0.25` Matter:**
  - Cauchy IRLS weighting keeps `001316` collinear bicep curls tightly in **`sch_g = 0.192..0.222`** (unweighted Fisher drifted to `0.297`).
  - `031059` `R_Arm @ 510 s` (a genuine small cold rescue) sits at exact Cauchy **`sch_g = 0.277`**: a `0.30` threshold blocked `031059` by `+1.74 deg` MAE / `+7.48 deg` Max, whereas **`0.25`** preserves `031059` to **`+0.00 deg` exact** while blocking `001316` curls cleanly until `Ch2` rescues at `675 s`.
- **Rejected Variants (Tested on Spark & Declined):**
  - Steady-state guarding (`arm_ctrl_anchored == True`) -> minor regressions on `234953`.
  - `arm_acquisition.py:228` Bayes-factor margin (`> 0.0 nat`) -> minor regressions on `234953`; `arm_acquisition.py` left untouched.
- **Zero-Footprint Integration & Concurrency Hygiene:**
  - **Zero extra arena bytes** in `BackgroundReferenceEstimator` (`6,815,510 B <= 6,815,744 B` / `6.50 MiB` cap).
  - Exact Kotlin volatile publication order: `setAppliedArmState` publishes `appliedArmPair` before `appliedArmStateFlags`; `clearAppliedArmState` clears `appliedArmStateFlags = 0` before `appliedArmPair = 0L` on disable/reset; readers acquire `flags` before `pair`; legacy 2-arg `setAppliedArmHeading(double, double)` retained for `EtalonReplayRunner.java:227` reflection.

### 5.3 Track 2 Verification Metrics (`33/33` Etalon + `085001` + Parity + Soak)
- **Spark 3-Stage Verification vs `4e1bea8` Baseline (`33` Etalon Clips):**
  - **`001316 Eq@417.3s`:** `R_Arm` peak dip **`-9.50 -> -2.98 deg`** (**`-6.52 deg`** peak reduction), `AR MAE 2.11 -> 0.94 deg`, `RA MAE 3.20 -> 1.40 deg`.
  - **`001316 Full`:** `R_Arm` peak dip **`-9.28 -> -3.34 deg`**, `RA MAE -0.541 deg`.
  - **Stage 2 (all `7` other ref-backed arm clips that regressed in Step 2):** **`0 / 7` regressions** (`+0.00 deg` max delta across all `7` clips; `062454` `-0.01 deg`).
  - **Stage 3 (all `33` Etalon clips):** **`30 / 33` bit-exact `0.00 deg`**, **`2 / 33` improved** (`001316`, `062454`), `1 / 33` noise-level delta (`075537`: `OV +0.012`, `AR +0.072`, `RA +0.128 deg`), **`0 / 33` regressions `> +0.5` or `> +1.0 deg`**, `0 / 33` `LT` / `L_Arm` changes, `0` NaNs.
- **`085001` Elbow-Pull Control & Python-vs-Kotlin Parity:**
  - `rec_2026-12-03_085001` (`85,336` frames): `R_Arm` = **`0.000000 deg` exact** in both Python and Kotlin (worst slot diff across all 9 slots `0.000235 deg`).
  - `001316 Eq@417.3s` (`56,795` frames): worst slot diff **`0.000060 deg`** (`R_Arm 0.000037 deg`, peak dip **`-2.9776 deg`** identical in Python and Kotlin).
- **4 Closed-Form Synthetic Unit Tests (`test_arm_ch1_schur_guard.py` / `ArmCh1SchurGuardTest.kt`):**
  - Closed-form exact Cauchy Fisher Schur identity (`test_schur_fisher_closed_form_exact`) plus 4 behavioral cases: (1) collinear curl blocks publication and widens posterior (`test_case1_collinear_curl_blocks_and_widens_prior`), (2) non-collinear small rescue preserved (`test_case2_non_collinear_small_rescue_preserved`), (3) large cold rescue `>= 10 deg` and circular wraparound bypass guard (`test_case3_large_cold_rescue_and_wraparound`), and (4) `Ch2`-active / anchored bypass and invalid-state fallback (`test_case4_bypass_and_fallback`).
- **Full Suites, Tier 2 Soak & PR Gate:**
  - Python `pytest shark_py/tests/`: **`167 passed, 17 skipped, 0 failed`** (`verify-clean PASS`).
  - Kotlin `:server:core:cleanTest :server:core:test -PexcludeSoak -PtestForks=6`: **`45` suites / `862` tests / `0` fail / `1` optional skip** (`ArmCh1SchurGuardTest 4/4`, `ArmAcquisitionGuardTest 3/3`, `BackgroundReferenceEstimatorTest 27/27`, `AutoHeadingRecoveryTest 21/21`), Spotless clean.
  - Tier 2 quiet-CPU `PerformanceAndLeakSoakTest`: **`3 / 3 PASS`** (`13.307 us/tick` steady `+0.01 MB`, `16.831 us/tick` active-reset `p95 = 22.8 us` / `p99 = 38.8 us` `+0.00 MB`, **`0.000000 mm` stretch**, `BgRef 6,815,510 B <= 6,815,744 B`, `0 B/tick` ingest, `0 B/slice` solve, `maxSlice = 0.430 ms`, `duty = 2.26%`).
  - `tools/gate_and_pr_check.py --pr-check` **PASS** on both repos (`0` non-ASCII, `0` API-26, `0` methods `> 8,000 B`, `0` new `Ref$*` boxes); independent `Model: "pro"` Pass-2 Hunk Re-Review: **`APPROVE (0 P0 / 0 P1 / 0 P2)`**.

---

## 6. Transparent Attribution: Established Prior Art vs Original SHARK Engineering

To keep scientific and engineering credit unambiguous (matching [references/REFERENCES.md](../../references/REFERENCES.md)):

| Category | Established Prior Foundations | Original `nikki` / SHARK Findings & System Engineering |
|---|---|---|
| **Uncertain Nuisance Parameters & Information Discounting** | Schmidt-Kalman "consider" filter concept for unestimated nuisance parameters (Schmidt 1966; Brink 2017/2020); Schur-complement / Fisher-information nuisance marginalization (`I_pp - I_pd^2 / I_dd`, Zhang 2005) | Identifying `001316` bicep-curl `d_eff` shortening (`-1.5 cm` -> `-9.5 deg`) as a collinearity overconfidence failure, proving global Ch1 `ll *= alpha` fails `7/7` arm clips (`NO-GO`), and formulating the dimensionless cold Ch1-only Cauchy-weighted 2D Fisher Schur + magnitude guard (`V_SCH25_SCL`, `sch_g = 1 - R^2 < 0.25 && |dpsi| < 10 deg`) with zero extra arena bytes and exact `0.25` empirical separation from `031059` (`0.277`) |
| **Circular Robust Estimation & Arm Geometry** | Circular `S^1` Forward-Backward HMM; Cauchy M-estimation / IRLS (Huber 1964, Barron 2019); 7-DOF elbow-sphere closure (Tolani, Goswami & Badler 2000) | Diagnosing why `Ch2` stayed starved on `001316`/`232252` and proving `8 -> 10 deg` `m_ua_eff` loosening poisons `Ch2` (`-6..-8 deg`); integrating the Cauchy-weighted Schur guard into `BackgroundReferenceEstimator` with acquire/release volatile arm state publication and bit-exact Python/Kotlin parity |
| **Regularized MAP Calibration & `SO(3)` Frame Conjugation** | MAP / Tikhonov prior regularization; standard `SO(3)` similarity/conjugation transforms | Root-causing the 4-layer Auto-Mount bone-midpoint (`48.5-49%`) jump and 3 s wipe (unread `uNomPriors`, `(0,0,0)` anchor + double `g6` shrinkage + `nom50` clamp, blind overwrite, `gyroFix` leak into `25 deg` wipe cliff); designing per-edge `strap_gamma < 0.65` OTPE reuse, `edgeKeptInLastMerge` selective YAML persistence, full FP64 `R_right` strap transport (`75 deg`), and `resetYaw()` <-> `OnlineMountingEstimator` downstream conjugation (`omYawComp` + calibrated `extraYawOffsetRad`) |
| **Empirical Forensics & Corpus Evaluation** | Standard time-series replay and EMA filtering | `33`-clip (`11.5 hr`) real-vs-Equalized SHARK-vs-Stock crossing-point measurement (Minute 0 real / Minute 2.0 clean / `3-4 min` legs & `20-30 min` arms perfect Equalize); honest Tier 4 `NO-GO` proof on unconditional post-EMA (`tau = 15..60 s`); Replay Viewer simultaneous Stock overlay & live `Tau EMA` preview; isolating `001316` Event A and `023041` `+5 deg` head-roll `d_com` (`corr = +0.462`) as offline `ref_v4_1` artifacts |
