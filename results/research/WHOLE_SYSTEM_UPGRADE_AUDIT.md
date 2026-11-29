# Whole-System Cross-Module Upgrade Audit (`alpha/v1` @ `f83a98393`)

**Date:** 2026-11-28 | **Scope:** Pure architectural & SOTA research audit across all 6 integrated modules (ZERO production edits).  
**Verified Baseline:** `SlimeVR-Server` `alpha/v1` (`f83a98393`), `584/584` JUnit PASS, `26.1 us/tick` soak (`< 30 us/tick` API 26 budget, leaving `3.9 us/tick` hot-loop headroom), `0.000000 mm` bone stretch, `0.00 ms` clean lag, full Etalon `322P/18W/12F` (`0` regressions), `27/27` clean `120 Hz` CMU SIL pass.

---

## 1. Executive Synthesis: Where Real Headroom Remains vs. Physical Ceiling

The `alpha/v1` stack already hits physical observability or mathematical optimality ceilings in several blocks (`M2c` 3D Cosserat spine, `SVF4` linear-operator identity for 2nd-derivative matching, zero-phase `160-200 Hz` `zpFiltFiltExact`/`zpSVF4` batch calibration, and `HmdRecenterGuard` given existing OpenVR pipe telemetry). However, inspecting the assembled 6-module codebase together reveals **four concrete, high-ROI structural gaps** across DSP packet handling, Errors-in-Variables lever-arm estimation, recursive `S^1` heading fusion, and `K9_Final` posture/resonance adaptation - plus **missing cross-module gating** between `HighDisturbanceTrackerFilter`'s causal contradiction detection and upstream `OnlineTrackerPositionEstimator` / `AutoHeadingRecovery` ingestion.

**Hard Laws & Constraints Governing Every Candidate:**
1. **Law #1:** `0.000000 mm` bone-length stretch forever (`SO(3)` `setRotationRaw` only).
2. **Law #3:** `0.00 ms` clean pose phase lock (`Filtering = OFF`, exact deadzone pass-through).
3. **Law #4 & #6:** ZERO upstream self-feedback from post-`AutoHeading` / post-IK outputs into raw trackers, `OnlineTrackerPositionEstimator`, `AutoHeadingRecovery`, or `TinyOri`.
4. **CPU Budget:** Current full hot-loop soak is `26.1 us/tick` vs `< 30 us/tick` Android API 26 limit (`3.9 us/tick` margin). Hot-loop upgrades must be budget-neutral (`<= 0` net `us/tick` via ZOH skip savings); heavier graph/covariance math must run on the `1 Hz` (`PositionEstimator`) or `0.29 Hz` CCD1 (`AutoHeading`) workers.

---

## 2. Cross-Module Audit & Literature Comparison (Module by Module)

### 2.1 DSP / Filtering & Vibration Rejection (`SVF4`, `Crit2`, `VelHPF`, `Fossen phi_osc`, `zpSVF4`)

| Block & Current Mechanism | Adjacent-Field SOTA Checked | Code Reality & Verdict |
|---|---|---|
| `SVF4 (3.0 Hz)` in `OnlineTrackerPositionEstimator` (`L1132-1217`) | Savitzky-Golay, Bessel, Elliptic (Cauer), Chebyshev-II, Laguerre | **Already optimal for 2nd-deriv matching, EXCEPT ZOH & stale gating.** Applying the identical linear filter $L = (\omega_c / (s+\omega_c))^4$ to $a_w$ and $R$ gives $L[a_c - a_p] = K_{f,p} u_p - K_{f,c} u_c$ with zero relative phase error and $C^2$ impulse smoothness ($h(0)=h'(0)=h''(0)=0$). Elliptic warps phase; causal SG rings asymmetrically; Bessel needs noisy finite diff. **Bug found (`L1138-1291`):** `SVF4` & `CoM` steps execute BEFORE `agesMs[t] > MAX_AGE_MS` (`50 ms`), integrating frozen packets during wireless stutters. |
| `14 Hz / 8 Hz Crit2` + `VelHPF` in `HighDisturbanceTrackerFilter` (`L1520-1626`) | Betaflight/ArduPilot PT1/PT2/PT3/RPM dynamic notch, OOSM / packet-sync differentiation, TKEO, lifting wavelets | **Vulnerable to ZOH packet repeats (`7-10%` orient, `10-25%` accel at `165 Hz`).** `stepFrontend()` advances `fastR.step(curRmeas)` on every `VRServer` poll even when `tracker.lastDataTickNs` did not change (`ageMs < 20 ms`), turning repeated samples into `0`-slope + `2x`-jump sawtooth in `om14` and `rmomFast`. Event-gating or predictive angular advance on `ldt == prevLdt[k]` eliminates ZOH staircase noise and saves ~1-2 us/tick. |
| `Fossen phi_osc` (`6.2 Hz, zeta = 0.38`) & `oscRatio` (`L64-68`, `L1579-1584`) | Betaflight Dynamic FFT / RPM adaptive harmonic notch, Vold-Kalman, causal band-energy / TKEO | **Pinned frequency & single-cue reversal.** Loose thigh/waist straps with battery packs resonate near `4.5-5.5 Hz`, while tight shin straps buzz at `8-11 Hz`. Meanwhile `oscRatio` (`arc14Lp - 1.15 * ||net14Lp||`) also fires on rapid `2.5-3.5 Hz` hardstyle reversals. Adapting `w0[k]` inside `[4.5, 11.0] Hz` via Rayleigh quotient on active disturbances + gating by `sFast / sAcc` band ratio separates `6-10 Hz` wobble from `2-4 Hz` dance with zero `81.8 ms` bandpass lag on clean frames (`allClean` untouched). |
| Batch `zpFiltFiltExact` / `zpSVF4` in `IkMath` (`L378-681`) | Bidirectional zero-phase IIR, Sommer `SO(3)` spline derivatives | **At ceiling.** Continuous-state ZOH trapezoidal forward-backward with reflection padding (`0.000 ms` lag across `25-200 Hz`) hits the biomechanical soft-tissue floor on `3-30 s` bouts. |

### 2.2 Joint / Graph Estimation (`OnlineTrackerPositionEstimator`, `AutoHeadingRecovery`, `9x9` `S^1` Graph)

| Block & Current Mechanism | Adjacent-Field SOTA Checked | Code Reality & Verdict |
|---|---|---|
| `OnlineTrackerPositionEstimator` OLS `6x6` Cholesky (`L1454-1579`) | Halvorsen (2003) Bias-Compensated LS (`BCLS`), Ehrig `SCoRE`/`SARA`, Errors-in-Variables (`EIV`) Regularized TLS | **Genuine upgrade (`T1-B`).** Regressor $A = [K_p, -K_c]$ contains differentiation noise $\Sigma_K$, causing $\mathbb{E}[A^T A] = A_{\text{true}}^T A_{\text{true}} + N \Sigma_K$ to shrink `u_hat` toward zero on moderate excitation (`fc208749e` patched this via hard `MIN_EDGE_K_FROB = 4.0`). That hard cliff drops `100%` of gentle-walk frames (`kFrob in [1.8, 4.0]`), directly contributing to the `5` remaining `9T`-only gentle-walk/seated `HIP->WAIST` FAILs (`230708`, `025130`, `031027`). Quiet-calibrated `BCLS` subtraction + smooth SNR weighting lowers the gate safely. |
| `gramCh` (`L1525-1544`) & `accumulateBoutStats` (`L1325-1388`, `L1806-1839`) | Aerospace FDIR (NIS + CUSUM), `Cauchy-4` / `DCS` / `Max-Mixture` | **Unprotected cross-module holes (`T1-A`).** Unlike the `6x6` body edges (`Cauchy-4`), `gramCh` (`CHEST->HEAD`) and post-GREEN `verify`/`slip` bout accumulators use **unweighted `dt`** (`1.0`). Chest pokes directly bias `uChHat` (corrupting `AutoHeading`'s `HMD<->CHEST` anchor and CoM cue!), and sustained pokes/squishes feed raw into `slipBadBouts`. |
| `AutoHeadingRecovery` `30 s` ring + `60 s` baseline lock + `6`-iter `Cauchy` IRLS (`L288-470`, `L1173`, `L2386`) | `GTSAM` `FixedLagSmoother` / `iSAM2` marginalization, `Yang et al. (2020)` `GNC-TLS`, `Barron (2019)` adaptive loss, `AI-IMU`/`TLIO` heteroscedastic $R(t)$ | **Genuine upgrade (`T1-C`).** (1) Throwing away `SVF4` data past `30 s` loses walk certainty during `40 s` quiet VR chat; propagating a `9x9` recursive information prior on `S^1` with motion-proportional diffusion $Q_k \propto \sigma_{\text{rw}}^2 \Delta t + \sigma_{\text{turn}}^2 \int \|\omega_k\| dt$ preserves static certainty while adapting smoothly on turns (honoring motion-induced `ICM-45686` drift physics). (2) `6`-iter single-seed `Cauchy(6 deg)` can trap under large drift; 3-stage `GNC-Cauchy` (`30 -> 12 -> 6 deg`) escapes local minima on the `0.29 Hz` worker. (3) Replacing `8 deg` / `svfStrongConf` cliffs with continuous `TinyOri` OOD gaze/excitation variance inflation removes discontinuous jumps without NN retraining. |
| Cross-Module Coupling (`K9_Final` <-> `PositionEstimator` / `AutoHeading`) | Modular FDIR & sensor-fault quarantine (`Pronto`, `VILENS`, `InEKF` Mahalanobis gate) | **Critical Law #4 Trap Identified (`T1-A`).** `HighDisturbanceTrackerFilter` runs *post-`AutoHeading`* (`packSlotFromTracker` applies `ah.getAppliedYawRad`!). Feeding `K9_Final.sNode[k]` upstream would feed AH yaw differences back into `AutoHeading` (violating Law #4: `20 deg` drift looks like an accel mismatch during brisk turns!). **Safe solution:** compute a **100% pre-AH yaw-invariant raw fault weight** (single-tracker `6-14 Hz` jerk/TKEO + rotation-invariant `||a_p+K_p u_p|| - ||a_c+K_c u_c||` + Cauchy-4) in `preUpdatePose` and share it across `PositionEstimator`, `AutoHeading` (`25 Hz` & `5 Hz` rings), AND `HighDisturbanceTrackerFilter`. |

### 2.3 Spine, Pose Filter & Kinematics (`K9_Final` V2, `M2c`, `Mounting`, `Proportions`, `LegTweaks`, `HmdRecenterGuard`)

| Block & Current Mechanism | Adjacent-Field SOTA Checked | Code Reality & Verdict |
|---|---|---|
| `HighDisturbanceTrackerFilter` (`K9_Final` V2) `p_lying` & `P2_Kneel2` (`L1740-1751`) | Multi-regime FDIR / IMM smooth posture conditioning | **Concrete open real-corpus gap (`T1-D`).** `p_lying` checks `hpY`, `chY`, `thY`, ignoring shins (`shY`). Upright floor kneeling (`P2_Kneel2`: `10.46 s`, `35.6 deg` max) keeps `p_lying = 0` while horizontal calves squish `4-10 deg`. Borrowing `M2c`'s shin-aware `shUp` (`AnalyticalSmoothSpine.kt:672`) for a smooth `p_kneel` factor relaxes `DEADZONE_MED`/`TAU_HOLD_UP` on knees/shins during static kneeling without blunting `14 Hz` poke rejection. |
| `AnalyticalSmoothSpine` (`M2c` 3D Cosserat Hermite, `L720-1015`) | `Kim-Shin` `Squad`, `Sommer (2020)` `SO(3)` cumulative B-splines, `PIP`/`PNP` Euler-Lagrange QP | **At physical ceiling (`Tier 3`).** Spine translational arc-length depends solely on tangent field $u(s) \in S^2$ (not time-trajectory $\dot{R}, \ddot{R}$), and axial twist already comes directly from the 3 spinal IMUs via `qKnot`. Switching to `SO(3)` B-splines adds cost for zero positional benefit; neural/QP `PIP`/`PNP` add `16 ms` lag and flat-floor `y=0` couch failures. |
| `ContinuousMounting` & `PhysicsProportions v2` | `Seel` functional calibration, `JointTracker` (2024), `Halvorsen` `BCLS` | **Near ceiling (`Tier 3` core, `Tier 2` minor polish).** `160-200 Hz` `zpSVF4` + SmartStand v3.1 + 21-D pose-diversity IRLS + `FloorDamper` + belly-pinch mask (`COV = 1.45%`) already match hardware STA limits; only `sig28 -> M2c` alignment or disturbance masking during capture remains minor. |
| Stock `LegTweaks.kt` (`L70`, `L803-863`) | Biomechanical contact-aware IK / posture switching | **Untouched in `alpha/v1`, clear `Tier 2` v2 fix.** `STANDING_CUTOFF_VERTICAL = 0.65f` keeps `skatingCorrection` active during `83%` of seated frames (`+5..+8 cm` knee lift). Conditioning `isStanding()` on thigh/shin pitch + posture regime fixes seated knees cleanly at the end of the DAG. |
| `HmdRecenterGuard` (`L27-492`) | OOSM / SteamVR driver event integration | **At telemetry ceiling (`Tier 2` driver hook only).** Already handles `-78/+17 deg` recenters, `62 ms` bit-freezes, and velocity-silence stalls; `< 15 cm / < 15 deg` recenters require OpenVR `801/804/808` forwarding in `SteamVRBridge`. |

---

## 3. Cross-Module Interaction & Propagation Matrix

```text
  [Raw IMUs + HMD (161-200 Hz, ZOH repeats)]
        |
        +---> HmdRecenterGuard (Step 2) ---> yawFix shifts + warmup triggers (PosEst, AutoHeading, K9_Final)
        |
        +---> [PROPOSED T1-A] Raw ZOH-Aware Hygiene + Yaw-Invariant 14Hz/Norm Shock Detector
        |        |                                   |                              |
        |        v                                   v                              v
        |   OnlineTrackerPositionEstimator    AutoHeadingRecovery        HighDisturbanceTrackerFilter
        |   (T1-B BCLS + weighted gramCh/    (T1-C Recursive S^1 prior   (T1-A ZOH derivative fix +
        |    slip bouts -> cleaner uHat,      + 3-stage GNC-Cauchy +      T1-D adaptive phi_osc w0[k]
        |    uChHat -> better Edge info)      OOD TinyOri cov inflation)  + smooth p_kneel)
        |        |                                   |                              |
        |        +-----> uHat/uChHat --------------->|                              |
        |        +-----> uEdge/uChTop --------------------------------------------->|
        |                                            |                              |
        +---> updateTransforms() -------------------> applyDownstreamBonesOnly() -->| (Step 4)
                                                                                    |
                                                     recomputeExtendedModelsPostAH<-+
                                                                                    |
                                                     AnalyticalSmoothSpine (M2c) <--+ (Step 6)
                                                                                    |
                                                     LegTweaks (T2-C v2 seated fix) (Step 7)
```

| If You Change Module X ... | Direct Propagation to Modules Y & Z | Law / Budget Risk & Mitigation |
|---|---|---|
| **1. `OnlineTrackerPositionEstimator` (`T1-A/B`: ZOH-clean `SVF4`, `BCLS`, weighted `gramCh` & `slip`)** | - **`AutoHeadingRecovery`:** Cleaner `uChHat` improves `HMD<->CHEST` & CoM anchor; `BCLS` accelerates `E0/E1` `9T` `HIP->WAIST` `calOk` & raises `infTst`, reducing `9T`-only gentle-walk FAILs.<br>- **`HighDisturbanceTrackerFilter`:** `loadEdgeLeversFromEstimator` receives un-shrunk `uEdge`/`uChTop`, improving lever-arm velocity/accel subtraction in `computeVelBandEdges`/`computeAccBandEdges`.<br>- **`PhysicsProportionsCalibrator`:** Cleaner `uNomPriors` passed on `"stop"`. | **Risk:** Over-subtracting `Sigma_K` in `BCLS` when `minEig(G)` is tiny blows up `uHat`.<br>**Mitigation:** Floor corrected `G >= 0.35 * G_raw`, gate on `minEig > 2 * sigma_K^2`, retain `15%` axial clamps. Zero hot-loop CPU increase (`1 Hz` solve). |
| **2. `AutoHeadingRecovery` (`T1-A/C`: shock-muted `5/25 Hz` rings, `S^1` recursive prior, `GNC-Cauchy`, OOD `TinyOri` inflation)** | - **`HighDisturbanceTrackerFilter`:** Fewer yaw spikes & faster post-walk/post-sit heading lock keep parent-child world acceleration frames aligned inside `stepFrontend` (`etaFast`/`etaAcc`), preventing false disturbance holds.<br>- **`AnalyticalSmoothSpine` & `HumanSkeleton`:** Smoother `qChYaw` / `qHpYaw` / `recomputeExtendedModelsPostAutoHeading`. | **Risk:** Recursive prior could bleed `appliedYawDeg` toward `0` during quiet sits/stands (violating `d43de082e` HOLD fix!).<br>**Mitigation:** Freeze/hold prior mean on `appliedYawDeg` whenever `PAUSED_POSTURE` or `quietStanding` is active; run `GNC` on `0.29 Hz` CCD1 thread (`0 us/tick` hot loop). |
| **3. `HighDisturbanceTrackerFilter` (`T1-A/D`: ZOH-aware `Crit2` diffs, adaptive `phi_osc w0[k]`, `p_kneel`, `6-12 vs 2-4 Hz` band ratio)** | - **`HumanSkeleton` (`L1057`) & `AnalyticalSmoothSpine` (`L473`):** `M2c` reads `pg` (`packImu7Rot`) and `recomputeExtendedModelsPostAutoHeading` reads `slotDamped`; `p_kneel` eliminates `35.6 deg` false knee/shin locks propagating into `extendedKnee` and `M2c` `shUp`.<br>- **Upstream (`PosEst`/`AutoHeading`):** **MUST NOT** read post-AH `sNode[k]` (Law #4!); only pre-AH yaw-invariant raw flags share upward. | **Risk:** `26.1 -> >30 us/tick` budget overflow if extra filters run every tick.<br>**Mitigation:** Adaptive `w0[k]` only executes when `!inDz[k]`; ZOH-skip on `fastR`/`medR` *saves* `~1-2 us/tick` on repeated packets, staying `< 27 us/tick`. |
| **4. `LegTweaks.kt` (`T2-C`: v2 seated knee fix)** | - **Terminal step (`Step 7`, `L590`)**: Zero propagation into `OnlineTrackerPositionEstimator`, `AutoHeadingRecovery`, `K9_Final`, or `M2c` (`updateComputedTrackers` is purely downstream). | **Risk:** Untouched in `alpha/v1`; keep separate from `alpha/v1` core until v2 opt-in review. |

---

## 4. Ranked Candidate Upgrade Roadmap

### Tier 1 - High-ROI Genuine Upgrades Worth Testing Next

1. **`T1-A`: ZOH-Aware Packet Hygiene + Shared Pre-AH Raw Disturbance Muting (`OnlineTrackerPositionEstimator` + `AutoHeadingRecovery` + `HighDisturbanceTrackerFilter`)**
   - **Mechanism:** (a) Check `agesMs[t] > MAX_AGE_MS` *before* stepping `SVF4`/`CoM` in `OnlineTrackerPositionEstimator` (`L1138` vs `L1291`) and skip/extrapolate `fastR`/`medR` derivative updates on ZOH-repeated packets (`ldt == prevLdt[k]`); (b) compute a 100% pre-AH yaw-invariant shock/norm weight (`||omega_14 - omega_3||` + `||a_p+K_p u_p|| - ||a_c+K_c u_c||` + Cauchy-4) and apply it to `gramCh`, `accumulateBoutStats` (`verify`/`slip`), `AutoHeading` `25 Hz` edge/CoM yaws, and `5 Hz` `TinyOri` ring gating.
   - **Expected Win:** Eliminates `50-80 Hz` ZOH derivative sawtooth in `K9_Final` (sharpening `143_24` kick / `CH1_Poke` / `LTH_Wig` SNR while saving `~1-2 us/tick` hot-loop CPU), protects `uChHat` from chest pokes, and prevents transient pokes/squishes from poisoning `TinyOri`'s `120 s` buffer.
   - **Verification:** `etalon/` (`322P/18W/12F` zero-regression gate + `025130`/`231106`/`065729`/`102938` `64 Hz`), `compare_live_vs_reference.py`, `27/27` `120 Hz` CMU SIL + synthetic packet-repeat/poke sweep, `PerformanceAndLeakSoakTest` (`< 26.5 us/tick`).

2. **`T1-B`: Quiet-Calibrated Bias-Compensated Least Squares (`BCLS`) in `OnlineTrackerPositionEstimator`**
   - **Mechanism:** Measure per-tracker `K_f` noise floor $\hat{\sigma}_{K,t}^2$ during quiet standing (`hmdSpd < 0.02 m/s`, `kFrob < 0.8`), lower `MIN_EDGE_K_FROB` from hard `4.0` to soft SNR weighting down to `~1.8-2.2`, and apply clamped diagonal EIV bias compensation (`G_corr = max(0.35*G_raw, G_raw - alpha * T_eff * Sigma_K)`) inside the `1 Hz` Cholesky solve (`L1563`).
   - **Expected Win:** Eliminates EIV shrinkage toward joint centers during gentle motion and unlocks `9T` `HIP->WAIST` (`E0/E1`) convergence on the `5` gentle-walk/seated Etalon FAILs (`230708 E081/E087`, `025130 E128/E131`, `031027 E141`) at zero per-tick CPU cost.
   - **Verification:** Full `etalon/` `9T` vs `6T` (`HIP->WAIST` PASS count & closure %), `OnlineTrackerPositionEstimatorTest` (`0.8x/1.2x` scales, `2x` noise), `120 Hz` CMU SIL.

3. **`T1-C`: Recursive `S^1` Motion-Diffused Prior + 3-Stage `GNC-Cauchy` + Continuous OOD `TinyOri` Covariance Inflation (`AutoHeadingRecovery`)**
   - **Mechanism:** On the `0.29 Hz` CCD1 worker: (a) retain a marginalized `9x9` Gaussian information prior `(H_prior, theta_prior)` across cycles diffused by motion-induced turn integral $Q_k \propto \sigma_{\text{rw}}^2 \Delta t + \sigma_{\text{turn}}^2 \int \|\omega_k\| dt$ (frozen at `appliedYawDeg` during `PAUSED_POSTURE`/`quietStanding`); (b) run 3-stage `GNC-Cauchy` (`delta = 30 -> 12 -> 6 deg`) in `buildFactorGraphSvf4Result` & `fuseUnifiedFactorGraph`; (c) inflate `oriSigmaEff^2` continuously with `|HMD - CHEST|` gaze angle and low `acRms` instead of hard `8 deg` / `svfStrongConf` switches.
   - **Expected Win:** Retains heading confidence across `> 30 s` walk->chat->walk cycles, escapes multi-limb `S^1` local minima on large post-sit/recovery drift, and smooths `TinyOri`-vs-`SVF4` handoffs with zero hot-loop cost (`0.0 us/tick`) and zero NN retraining.
   - **Verification:** Full `18`-capture `etalon/` (`7.64 hr`, verify `0` zero-bleed regressions on `072652`/`031027`/`065729`, check `230708 E104` `wakeDt` & `043013 E150`), `AutoHeadingRecoveryTest`.

4. **`T1-D`: Adaptive `Fossen phi_osc` Frequency (`4.5-11.0 Hz`) + Smooth Shin-Aware `p_kneel` Conditioning (`HighDisturbanceTrackerFilter`)**
   - **Mechanism:** (a) Track active disturbance oscillation frequency $\hat{\omega}_k \in 2\pi[4.5, 11.0]\text{ rad/s}$ via Rayleigh quotient when `oscRatio[k] > 0.35`, updating `phi_osc` resonator coefficients on active disturbed nodes only; (b) add smoothstepped shin-aware `p_kneel` (`shUp < 0.45`, `rHipY > 0.70`, `yHmd < 0.78 * yStand`) to relax `DEADZONE_MED` and `TAU_HOLD_UP` on legs during static floor kneeling; (c) ratio-gate `oscRatio` using `sFast / sAcc` band separation for `2-4 Hz` dance vs `6-10 Hz` wobble.
   - **Expected Win:** Directly addresses `K9_Final`'s #1 open real-corpus item (`P2_Kneel2`: `10.46 s`, `35.6 deg` max) and tightens `6-10 Hz` loose-strap vs `2-4 Hz` hardstyle separation while keeping `0.00 ms` clean deadzone and `< 27 us/tick` CPU budget.
   - **Verification:** Full `K9_Final` bake-off (`P2_Kneel2`, `T1..T4`, `065729` lying, `12` clean, unseen `031059`/`003453`), `27/27` `120 Hz` CMU SIL, synthetic `2.5-3.5 Hz` dance + `4.5-10 Hz` wobble sweep, `PerformanceAndLeakSoakTest`.

---

### Tier 2 - Moderate / v2 Optional Upgrades

- **`T2-A` (`BMM350` Differential & Gradient-Gated Magnetometer):** Shadow-log `||B||` + dip-angle gated `VQF`-style magnetic disturbance rejection for: (1) broad `+/-15-20 deg` walk tie-breaking, and (2) stationary differential seated-still snapshots `m_i(t_sit)` to bound long sitting drift (`AutoHeadingRecovery`).
- **`T2-B` (Arm-Pose-Aware Chest-Strap Tilt Compensation):** Subtract expected `3.4-10.7 deg` elastic pectoral roll conditioned on unilateral arm/controller elevation (`HighDisturbanceTrackerFilter` / `M2c`), since physical disagreement alone cannot distinguish it from intentional leans.
- **`T2-C` (v2 `LegTweaks.kt` Seated Knee Overshoot Patch):** Replace/augment `STANDING_CUTOFF_VERTICAL = 0.65f` in `LegTweaks.isStanding()` with thigh/shin pitch + `p_lying`/`p_sit` conditioning so `skatingCorrection` & `KNEE_LATERAL_WEIGHT = 0.8f` disengage cleanly on chairs.
- **`T2-D` (Opt-in `25-35 ms` `6-12 Hz` Wobble Post-Filter Mode):** Buffered `SO(3)` dance-jiggle damper strictly as an optional non-zero-lag mode (preserving `0.00 ms` default VR tracking).
- **`T2-E` (OpenVR `801/804/808` Forwarding):** Forward SteamVR recenter/tracking events in `SteamVRBridge` so `HmdRecenterGuard` catches sub-`15 cm / 15 deg` micro-recenters.

---

### Tier 3 - Already at Physical Ceiling / Diminishing Returns / Do Not Chase

- **Replacing `M2c` 3D Cosserat Spine with `SO(3)` Lie-Algebra Cubic/Cumulative B-Splines (`Kim-Shin`, `Sommer 2020`) or Neural Spines:** Spine centerline position depends strictly on $u(s) \in S^2$ tangents integrated under `0.000000 mm` arc-length constraints; axial twist already comes directly from spinal IMUs. `SO(3)` cumulative B-splines add runtime math with zero accuracy gain; neural/QP `PIP`/`PNP` add `16 ms` lag and flat-floor couch failures.
- **Replacing `SVF4 (3.0 Hz)` / `zpSVF4` Linear Filters with Savitzky-Golay, Elliptic, Chebyshev, Bessel, or Laguerre:** `SVF4` is uniquely $C^2$ smooth with zero overshoot and identical $L[a]$ vs $L[R'']$ phase response; other classical filters break derivative smoothness or warp phase for zero SNR gain.
- **End-to-End Neural Pose / RL Torque Controllers (`TransPose`, `UIP`, `MobilePoser`, `QuestSim`, `PHC`) or Black-Box `KalmanNet` Gains:** Lack single-tracker FDIR fault isolation (`S_k`), fail on couches/low-accel lying, or require unavailable UWB anchors.
- **Confirmed Physical NO-GOs (Do Not Retry):** `2-5 s` standalone IMU XYZ integration (`tauAcc ~ 4.2 s` tilt leak + `65 cm` sofa-drop miss), online rest-accel bias learning (`0.01-0.17 mg` absorbed by VQF), gyroscopic knee-hinge (`w_th x w_sh`), `< 1 Hz` leg CoM, HMD 3D ZUPT, constant `deg/hr` yaw drift slopes, and stock SlimeVR `PREDICTION`/`SMOOTHING`.
