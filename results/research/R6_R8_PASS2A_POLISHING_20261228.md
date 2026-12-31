# SHARK Polishing Report: R6-R7 and R8 Pass 1 / Pass 2A (Isolated R67 Working Base)

> **Scope & Snapshot Banner**
> - **Status:** Archived Pass-2A polishing research (later promoted into `SHARK v4.0` / `unified_proportions_and_mounting/`, and carried forward into `v4.1` `4570bbb` / `SlimeVR-Server b1d67eef8`).
> - **Historical base at time of writing:** Isolated `R67` Python `v3.5` working snapshot (`final/`), selected as the active Python research base after `R5` closed on `origin/main` (`093cc88`).
> - **Historical snapshot manifest:** `final.sha` SHA-256 `8e1c67a9a31a6fb610e6b38e85504ceedb7f3799e8f2574d066a118b1502ad0e` (24/24 Python modules, pure ASCII, mirrored identically on Windows and DGX Spark).
> - **Historical frozen baselines at time of writing:** `origin/main` at `093cc88` (`R1-R5` committed, `v3.4` `R6-R12` intact) and live VR Kotlin (`SlimeVR-Server/`, `alpha/v2 @ a8ccfce53`).
> - **Continuation plan:** Append subsequent sections (or add a companion closure report) once `R8` Pass 2B and `R9-R12` settle and merge.

---

## Part 1 - Narrative Arc (Plain Physics First)

After closing the signal-plumbing and movement-regime foundations (`R1-R5`), the project shifted to a single isolated Python `v3.5` working base (`R67`) so both research teams could audit, fix, and compare `R6` through `R8` against the same code without prematurely disturbing committed `R1-R5` history or live VR. The guiding question throughout stayed unchanged: **"Is it true?"** -- not whether residuals shrink or avatars look smoother, but whether each equation matches the actual mechanics of a human body wearing strapped IMUs and optical trackers.

### Pose Balancing and Pair Survival (R6)

The earlier pose balancer mixed two distinct jobs: deciding whether an individual equation has clean physical evidence, and stopping long pauses from outvoting rare movements in least squares. As a result, slow arm acceleration-filter tails leaked onto unfiltered optical arm positions, stillness weighting starved walking and hip-circle evidence inside the shared head cloud, and healthy non-hip joint pairs were unnecessarily masked out whenever the hip sensor went through a bridged wireless gap.

The reconciled `R6` keeps every healthy movement alive by separating per-equation eligibility from statistical balancing. Non-hip joint pairs survive independently across bridged hip gaps; arm acceleration pairs require observed upper-arm support without dragging slow filter tails onto optical position equations; and a short reconnect guard blocks corrupted controller reacquisitions before they pollute the solve. Hip circles remain active because dropping them weakens pelvis mounting yaw and dynamic pelvis-to-thigh coupling. Restoring healthy early frames also surfaced downstream sensitivities outside `R6` itself -- notably bin-origin timing in `R10` and correlation sampling near a hard confidence cliff in `R12` -- which were logged cleanly as downstream work rather than masked inside `R6`.

### Full-Circle Coarse Heading and Forward-Bend Front (R7)

The earlier coarse heading initializer trusted calm gaze too heavily. Sustained sideways glances, such as looking toward an overlay menu, could pull the initial yaw estimate off-axis or even reverse body front in synthetic checks. At the same time, removing the brittle single-frame glance veto opened a blind spot for sudden common optical yaw jumps or room recenters, and the lying-flat gate allowed a lying-only capture to slip through as valid standing motion.

The reconciled `R7` separates three physical questions: recovering full-circle relative IMU-to-IMU yaw purely from shared-joint accelerations independent of movement order, rotating that rigid constellation into the room using optical translation, and establishing rough body front. A yaw-invariant, sequence-free, three-sensor forward-bend cue -- chest inclination moving opposite both thighs during a bend -- takes priority over gaze and resists sideways overlay glances. When a clip lacks usable bends, a circular mode-plus-median fallback replaces the fragile calm mean while explicitly flagging weak gaze fallback. A conditional native-time optical jump check guards against sudden room recenters without reinstating the brittle glance veto, and the lying-flat gate now requires both horizontal path travel and spatial box span while still allowing turning in place.

### Joint-Acceleration Alignment and Right-Ankle Strap Forensics (R8 Pass 1)

With `R6` and `R7` settled, attention moved into `R8` Pass 1 joint-acceleration alignment. The first audit uncovered a subtle weighting bug in the robust Cauchy loss: multiplying the residual scale with the correlation weight diluted the robust downweighting of genuine outliers, making transient spikes act much stiffer than intended. Separating correlation weights from isotropic robust factors restored genuine outlier resistance without discarding healthy motion. Pass 1 also tightened the local head-to-chest link using SteamVR lead alignment with Pass-1-only rotation scaling, and fixed long-clip drift gating by closing bridged gaps and relaxing the solve prior where empirical drift information is genuinely present.

A prominent lateral acceleration spike on the right ankle during forward bends raised the question of whether the solver had a geometry bug or was missing a smooth tendon-driven ankle curve. Bilateral forensics comparing right and left ankles across repeated bends on both recording days ruled out both hypotheses. Smooth quasi-static roll and twist with ankle dorsiflexion occur symmetrically on both ankles and represent normal anatomy, not the source of the lateral spike. Instead, the right-ankle spike is a fast, repeatable, elastic strap catch-and-snap during mid-descent or push-off roll recoil at the bottom of the squat: the strap rotates rapidly inward over a brief moment while ankle pitch itself stays nearly frozen, whipping the sensor's lever arm sideways with zero permanent slip. Because the phenomenon is an impulsive transient rather than a monotonic function of dorsiflexion, Pass 1's corrected robust Cauchy weighting handles it naturally, alongside a physical reminder to keep the right-ankle strap off the moving tendon ridge.

### Bias-Invariant High-Rate Vertical Acceleration Bias Compensation

Pass 1 and the subsequent all-sensor bias audit revealed a persistent vertical baseline offset on specific VQF-based IMUs -- most visibly on the left ankle board across multiple captures and days. Physics cleanly separated vertical and horizontal rest offsets. Because firmware VQF continuously aligns its estimated gravity direction against the measured accelerometer vector, any constant horizontal sensor bias is slowly absorbed into a tiny residual tilt while resting still, settling over seconds as pose holds steady. A scalar gravity-magnitude error, however, cannot be absorbed into tilt at all: it projects permanently onto world vertical up.

That physical split explains why subtracting a rest-estimated horizontal vector helps only when a wearer stays at nearly the exact same yaw and pose, and actively degrades accuracy once the wearer turns or tilts to a new pose. By contrast, world vertical offset repeats reliably across separated quiet bouts and across large tilts, matching the measured gravity-norm error directly.

To remove that vertical error cleanly without ever corrupting raw measurements or assuming small bias magnitude, compensation moved upstream to the polarity-corrected high-rate preconditioned stream before final filtering:

- **Arbitrary-offset-invariant quiet-tick selection:** Quiet ticks are selected using adjacent-tick acceleration differences paired with frame-to-frame angular velocity. Because differencing cancels any constant offset regardless of its size, even a large vertical bias cannot lock out its own quiet mask.
- **Robust sub-quantization estimation:** Within those quiet ticks, Tukey interquartile fencing trims transient bumps and outliers, and taking the mean of the surviving inliers preserves sub-quantization resolution rather than snapping to discrete sensor steps.
- **Vertical-only application and raw preservation:** Only the scalar world-vertical bias is subtracted, exactly once, after polarity verification and before final band filtering. Horizontal components are never subtracted, and raw native traces remain completely untouched for inspection and viewer ground truth.

Across BNO085 control recordings, firmware calibration already holds gravity-norm error near zero, confirming that the observed vertical offset originates from board-level VQF accelerometer magnitude bias rather than the pipeline. Nikki also noted the clean separation could later support a lightweight real-time vertical acceleration-bias filter inside live SHARK if needed.

### Deep-Flexion Leg Mounting and Upright Standing Reference (R8 Pass 2A)

Pass 2A audited the torso initialization, standing reference, and `P8` leg-mounting geometry before touching downstream bone and floor equations.

On `P8` leg mounting, a common suspicion was that the empirical `cos^2` taper shutting off above ninety degrees existed to dodge a mathematical singularity at ninety degrees of knee flexion. Checking the geometry disproved that: yaw leverage from knee flexion and system conditioning actually peak at ninety degrees, not at shallow angles. Instead, the positive-only `cos^2` taper works as an empirical operating compromise that suppresses an irreducible biomechanical conflict between closed-chain deep squats and open-chain walking. During closed-chain bends, the wearer's ankles rotate monotonically inward relative to the thigh, whereas during open-chain walking at the very same flexion angle they stay nearly flat on Nikki and swing outward on a comparison wearer. No single flexion-coupled knee-twist curve can reconcile both regimes at once, and extrapolating a fitted twist curve back into a rigid mounting export severely harms bend accuracy. Restoring the exact `SO(3)` common-roll Jacobian at deep angles was also dangerous: it hands the solver an unphysical degree of freedom to tilt the standing thigh and ankle sideways just to absorb deep-squat ankle twist. Likewise, an alternative unbounded restoration above deep flexion introduced a non-monotonic U-shaped weighting that breaks hyperflexion, multiplies same-wear repeatability error, and degrades walking.

On the torso and standing reference side, Pass 2A proved that torso initialization itself is well-decoupled and confirmed locking standing torso tilt as the right constraint. However, precisely because torso tilt is locked, nearly all snapshot sensitivity in recovered lower-leg length traces back to tiny pitch and roll differences at the single chosen standing frame -- standing yaw contributes essentially nothing. Local averaging around the legacy frame barely helps when the wearer stays mildly slouched across that bout, and switching to the cleaner single-frame `R5` anchor still inherits single-bout posture lottery. Replacing single-frame tilt pickup with Gaussian Mean Shift on the unit sphere `S^2` over calm upright ticks -- initialized from a spherical median, anchored to the clean `R5` yaw frame, gated to the active non-slip segment, and guarded for lying-only clips -- collapses the single-instant lottery onto the wearer's true dominant upright mode without touching standing yaw.

---

## Part 2 - Decisions, Rejected Approaches & Verification Strategy

### Key Decisions Made by Nikki and Accepted Changes

| Area | Decision | Reason / Basis |
|---|---|---|
| Working base | `R67` `final/` adopted as single Python `v3.5` working base | Holds agreed `R1-R5`, reconciled `R6`, combined `R7`, and `v3.5` `R8-R12` identically on Windows and Spark while keeping `origin/main` and Kotlin frozen. |
| `R6` pose balancing | Keep reconciled `R6` (`807c1a43`) | Independent non-hip pair survival across bridged `HIP` gaps, decoupled arm positions vs slow tails, reconnect guard, and observed upper-arm requirement. |
| `R7` coarse search | Keep combined `R7` (`5a5eba64`) | Corroborated three-sensor forward-bend front cue, circular mode+median fallback, conditional native-time optical jump check, and lying-flat gate fix. |
| `R8` Pass 1 weighting | Fix Cauchy correlation-weight dilution | Keeps correlation weight (`w_bal`) separate from isotropic robust Cauchy factor (`rw`) so transient spikes are genuinely downweighted. |
| `R8` Pass 1 head & drift | Keep `R8`-local `HEAD-CHEST` SteamVR lead + Pass-1-only rotation scaling + long-clip drift bridge closure + relaxed solve prior | Cuts long-clip drift error substantially on `user1_060210` without disturbing short clips. |
| Accel bias compensation | Keep pose-free `100 Hz` vertical-only (`+Y`) bias compensation post-`R4`, pre-`R3` | Differential quiet gate (`da <= 0.12 m/s^2`, `omega <= 5.0 deg/s`), Tukey `1.5 * IQR` fencing, inlier mean, vertical-only subtraction; raw `Native` untouched. |
| `P8` leg mounting | Keep `B1_safe_cos2pos` (`max(0, cos)^2`) with `approxJ` | Best rigid operating point for walking accuracy and same-wear repeatability; avoids hyperflexion blow-up and fake coronal roll. |
| `R_stand` upright ref | Adopt yaw-invariant Gaussian Mean Shift on `S^2` (`sigma = 2.0 deg`) | Removes single-bout posture lottery (99.5-100% of `R_stand` bone variance is tilt, ~0% is yaw), improves repeatability on both same-wear pairs, keeps `lying_only_clip` guard. |
| Live Kotlin & `origin/main` | Stay frozen | No `git commit`, `git push`, or Kotlin port until `R8` Pass 2B and `R9-R12` settle. |
| Future live-SHARK note | Queue vertical accel-bias filtering as a future live option | Nikki noted the clean physics split could inform a lightweight real-time vertical bias filter later; not implemented yet. |

### Rejected Approaches (and Why)

| Candidate | Verdict | Why Rejected |
|---|---|---|
| Parametric `R_SH` dorsiflexion strap-rotation curve `delta_R(dorsi)` | **NO-GO** | Right-ankle lateral spike is impulsive elastic snap / push-off roll recoil (`100-350 ms`, zero permanent slip), not a monotonic dorsiflexion function; smooth cubic fit fails/worsens 3/7 bends. |
| `M3` (`sensor_xyz`) bias subtraction | **HARD NO-GO** | Actively degrades horizontal rest after pose turns/tilts (`+23%..+56%` worse XZ) and corrupts sparse-arm `R9` (`up to 15.0 mm`) and `R8` (`up to 4.2 mm`). |
| `M2` (`world_xyz`) bias subtraction | **NO-GO** (diagnostic only) | Horizontal `(X, Z)` is slow VQF residual tilt settling that decorrelates completely (`r = +0.04..+0.07`) under `>= 25 deg` tilts or `>= 90 deg` yaw turns; degrades rest XZ (`+17%..+47%`) and sparse-arm `R9` (`6.9-8.6 mm` shoulder offset). |
| `M1` (`world_y` only) as a separate priority Pass 2A/R9 patch | **DEFER / integrated cleanly at `100 Hz` pre-`R3`** | Physically clean and zero-harm, but `R9`/`R8` sensitivity to small `R_UA` Y bias is negligible (`<= 0.34 mm` FTS, `0.000000` AM); Pass 2A folded the clean `100 Hz` vertical-only compensator directly into `pipeline_r1_r4.py` once. |
| Single-parameter flexion-coupled knee-twist curve `tau(theta)` | **HARD NO-GO** (rigid export) / **NO-GO** (runtime) | Opposite-sign divergence between closed-chain bends and open-chain walking at identical flexion angles (e.g., `15.6 deg` split on `user2` R at `75-90 deg`); breaks rigid bend export (`10.5-14.9 deg` error), `user1` bends, and `user2` walks. |
| Exact `SO(3)` common-roll Jacobian (`exactJ`) at deep flexion | **HARD NO-GO** | Lets the solver cheat by adding `+3.3..+7.8 deg` fake coronal roll `dz` to standing thigh and ankle to absorb deep-squat ankle twist. |
| `gpt_deep_only_20261228` (`> 75 deg` unbounded plane-only restoration) | **NO-GO** | Non-monotonic U-shaped weight kernel (`0.75` at `30 deg` -> `0.067` at `75 deg` -> `1.000` at `>= 90 deg` uncapped); fails `S2` hyperflexion (`13.03 deg` err), worsens repeatability `5.2x` (`0.31 -> 1.62 deg`), degrades `223204 -> 225949` L walk (`3.26 -> 7.00 deg`). |
| Unlocking torso `dxz` in `p2a_torso` | **NO-GO** | Cannot recover standing sagittal pitch (`|dx| <= 0.04 deg` on 6/7 clips) and slightly worsens repeatability (`042358/042708` `bRMS 1.60 -> 1.67 cm`, `user2` `pRMS6 1.08 -> 1.24 cm`). |
| Local `+/-0.5 s` averaging around legacy `i0` | **Insufficient** | Barely moves `pRMS6` (`<= 0.02 cm`) because a single slouched bout stays slouched across its local window. |
| Blindly removing `R6` motion weighting on shared head cloud | **Rejected in R6 reconciliation** | Shifted `223204` legs/neck and weakened `005400` prefix check; targeted moving-neck evidence restored where `R7` needs it instead. |

*(Note: `P8_cos1_approxJ`, `max(0, cos)^1`, remains documented as the cleanest mild rigid compromise if Nikki ever wants slightly more bend weight without breaking hyperflexion or repeatability, though `B1_safe_cos2pos` remains kept.)*

### Verification Strategy

All changes were checked on DGX Spark first (pinned cores, single-thread BLAS/OMP/MKL), mirrored cleanly to Windows, and verified across independent axes:

1. **Same-wear repeatability & transfer:** `042358 <-> 042708` (Dec 27, Setup <-> Auto-Mount) and `223204 <-> 225949` (Dec 26, Setup <-> Auto-Mount), covering both Setup-vs-Setup (`fts_vs_fts`) and Setup-vs-Auto-Mount (`fts_vs_am`) bone RMS and physical torso/leg mount repeatability.
2. **Cross-hardware & cross-wearer controls:** `user1` (`134508`, `060210`) and `user2` (`235908`, `001549`) BNO085 recordings (confirming near-zero vertical bias and testing long-clip drift gating and strap-slip robustness).
3. **Lying-only negative control:** `rec_100657` confirming `R_stand` cleanly falls back to `lying_only_clip` with `0.00 deg` tilt correction across all slots.
4. **Unit suite & parity checks:** All 6 unit suites run against `final/` (66/67 PASS; 0 new regressions; 1 pre-existing Gate 4 failure identical to backup; 0 `prototype_v3_5` import leaks), plus `py_compile` (24/24), pure ASCII check (24/24), and `final.sha` parity on Windows and Spark.
5. **Zero double-subtraction & single-shift proof:** Across all 14 clip runs, verified `max|a_S - body| = 0.00e+00`, `max|imu_yb - app_y| = 0.00e+00`, `raw_all_eq = True`, `raw_L_SH_eq = True`, `max|geom_XZ| = 0.00e+00`, and `max|d_geom_Y + app_y| <= 2.96e-15`.
6. **Viewer & exporter verification:** Pass 1 `evidence_viewer` regeneration chain (`capture.py` -> `pack.py` -> `check_evidence.py` -> `data/export_offsets.py`) passed on all 4 viewer captures (`042358`, `223204`, `042708`, `225949`) with verified float32 Cauchy spot-check (`042358` `R_SH` tick `4344`), verified `Body_3_5Hz - anklePred == residual == kneeLowerAnkle - kneeUpperAnkle` (`042358` `L_SH` tick `1509`), and raw unmodified display baselines preserved. Note: the viewer's `Constrained model` and `movement-data.js` still reflect the older pre-Pass-1 export, and Pass 2A viewer payloads have not yet been regenerated.

---

## Part 3 - Verified Technical Summary, Snapshot Hashes & Open Continuation Items

### 3.1 Snapshot Manifest (`final.sha`)

- **Manifest file SHA-256 (Windows == Spark):** `8e1c67a9a31a6fb610e6b38e85504ceedb7f3799e8f2574d066a118b1502ad0e`
- **File count:** 24 `.py` files in `final/` (`py_compile` 24/24 PASS, pure ASCII 24/24 PASS).
- **Revision progression:** `r8_pass1_backup` -> Pass 1 (`final.sha` `66ff10cf...`) -> Pass 2A (`final.sha` `8e1c67a9...`).

| Module (`final/`) | SHA-256 | Stage / Role |
|---|---|---|
| `pipeline_r1_r4.py` | `ad854613be7bc6576d02295e01764c683d4f7a63a96efd02935f913e879360af` | Pass 2A (+161/-4): `100 Hz` vertical-only accel bias comp |
| `r5_regimes_autoid.py` | `9c59558b149879e3338500eb06bdf2e8b35a994402d64e1d782b68c9ee070611` | `R67` base (unchanged since `R5` closure) |
| `r6_pose_balance.py` | `807c1a43ff34a42531ef1d7e6aba61924dd2d54ee38c1efae6b80c735e1d9a5b` | `R67` base (`R6` reconciled) |
| `r7_coarse_search.py` | `5a5eba648e88133cc7110497f21d1f949fa5f1fe143078eed3d9f477a5d2f41e` | `R67` base (`R7` combined) |
| `pipeline_r1_r7.py` | `9a6ad1ac3b708b9fb7afb773518d7a9eca421c26f833b81880c88d9da264aded` | Pass 2A (+1/-0): wires `accel_bias` passthrough |
| `pipeline_r1_r12.py` | `d9f624538c5cd53c3ef23f788d502714522a5dfddaeee04306c103a7f80a60c2` | Pass 1 (`1da45561...`) + Pass 2A (+1/-0) |
| `r8_body_legs_solve.py` | `46b504a9a36eb114d297e98dbc3ae017a8b63ab5a52ea60f1c0cb90f43761973` | Pass 1 (`b719fae7...`) + Pass 2A (+290/-40): `S^2` Mean Shift `R_stand` & bias handoff |
| `floor_sensitivity.py` | `6f392eeb25608d302c351ee0cd3553a237b63a155117c6bbfdc1449d6a31f148` | Pass 1 (unchanged in Pass 2A) |
| `r12_strap_offsets_obs.py` | `775209a4da64fdd18e05806ff0460b5f3caa80454f37f5d8c9b8b5a75cf2f2e6` | Pass 1 (unchanged in Pass 2A) |

*(Other 15 modules remain byte-identical to `r8_pass1_backup` and `r8_pass2a_backup`, verified 24/24 against `final.sha`.)*

### 3.2 Pass 1 Highlights (11-Clip Verification vs `r8_pass1_backup`)

| Check | Result |
|---|---|
| `L_TH-L_SH` world-Y RMS (`042358`, `223204`, `042708`, `225949`) | `042358` stand `-47.7%` / all `-23.9%`; `223204` all `-22.7%`; `042708` stand `-57.9%` / all `-12.1%`; `225949` stand `-38.1%` / all `-14.7%` |
| `user1_134508` Squat #1 `R_TH` strap slip | `u_rms` all `20.93 -> 17.74 mm`; `IMU-IMU` `21.92 -> 18.57 mm`; `dphi_relCH(R_SH)` `+1.650 -> +0.658 deg` |
| Short-clip SVF drift gating (8 clips, 55 slots) | Backup unlocked `0/55`, Fixed unlocked `0/55` |
| `user1_060210` long-clip drift (`446.99 s`) | Mean/Max `|Q3_err|` `4.06/6.04 deg -> 1.00/2.16 deg` (`R_TH` unlocked by bridge) |
| `user2_001549` long-clip drift (`792.01 s`) | Mean/Max `|Q3_err|` `0.65/1.19 deg -> 1.19/1.51 deg` (all 6 slots unlocked) |
| Viewer Cauchy spot-check (`042358` `SVF_R_TH_R_SH` tick `4344`) | `pre = 0.03333333`, `rw = 0.99994276`, `eff = 0.03333143`, exported `w = 0.03333142` (PASS `< 1e-6`) |
| Viewer Y-bias spot-check (`042358` `L_SH` tick `1509`) | `by_th = +0.003174`, `by_sh = +0.050038`, `Body_3_5Hz - anklePred = residual = +0.003477 m/s^2` (PASS `< 1e-5`) |
| Same-wear 3D native PCB offsets | `042358_vs_042708`: `HEAD-CHEST` `63.73 -> 51.24 mm`, `HIP-L_TH` `19.65 -> 48.01 mm`, `IMU-IMU` RMS `25.33 -> 30.82 mm`; `223204_vs_225949`: `IMU-IMU` RMS `14.67 -> 13.76 mm`, `Lower-Leg` RMS `16.62 -> 15.48 mm` |

### 3.3 Pass 2A Verification Summary (`step1_verify.md`, `r8_pass2a_microscope/README.md`)

#### Unit Test Suites Against `final/` (66/67 PASS, 0 New Regressions)

| Suite | Pass / Total | Status |
|---|---:|---|
| `run_unit_invariants` | `14 / 14` | PASS |
| `test_final_gate` | `18 / 18` | PASS |
| `test_pillar3_contracts` | `9 / 10` | 1 pre-existing FAIL (`test_floor_guard_shifted_captures`, also FAIL on backup) |
| `test_pillar4_contracts` | `12 / 12` | PASS |
| `test_pillar12_contracts` | `5 / 5` | PASS |
| `test_p8_back_hemisphere` | `8 / 8` | PASS |

#### `100 Hz` Vertical-Only Accel-Bias Constants & BNO085 Control

- Constants in `pipeline_r1_r4.py`: `ACCEL_BIAS_DA_THRESH_MPS2 = 0.12`, `ACCEL_BIAS_OMEGA_THRESH_DPS = 5.0`, `ACCEL_BIAS_MIN_INLIERS_Y = 150`, `ACCEL_BIAS_MAX_ABS_Y_MPS2 = 0.50`.
- Zero double-subtraction proof: **14/14 runs PASS** (`max|a_S - body| = 0.00e+00`, `max|imu_yb - app_y| = 0.00e+00`, `max|geom_XZ| = 0.00e+00`, `max|d_geom_Y + app_y| <= 2.96e-15`).
- Representative `applied_y` (`m/s^2`): `L_SH` is `+0.0498` (`042358`), `+0.0494` (`042708`), `+0.0541` (`005400`), `+0.0194` (`075400`), `+0.0079` (`040823`); BNO085 controls (`user1`/`user2`, 24 slot-runs) stay within `[-0.0028, +0.0031]`.
- `L_SH` Pass 1 vs Pass 2A consistency check: Pass 1 `imu_y_bias_mps2` (`042358`: `+0.05004`, `042708`: `+0.05040`, `223204`: `+0.05464`, `225949`: `+0.05037`) aligns closely with Pass 2A `100 Hz` `applied_y` (`042358`: `+0.0498`, `042708`: `+0.0494`).

#### `P8` Leg Mounting Comparison (Summary)

| Model | Nikki4 bend / deep / walk / wHi (deg) | U1+U2 bend / walk (deg) | `max|dz|` (deg) | Same-wear `sh_dy` rep (deg) | `S1 / S2 / S3` err (deg) |
|---|---|---|---:|---:|---|
| `P8_cur_cos2` (kept) | `7.27 / 8.36 / 4.41 / 3.60` | `5.91 / 6.62` | `1.24` | `0.31` | `0.02 / 0.02 / 0.31` |
| `P8_cos1_approxJ` | `6.64 / 7.57 / 4.46 / 3.59` | `5.23 / 7.03` | `1.82` | `0.62` | `0.02 / 0.02 / 0.33` |
| `GPT_cand_75_unbounded` | `4.93 / 5.09 / 5.50 / 4.58` | `5.10 / 7.34` | `1.24` | `1.62` | `0.02 / 13.03 / 0.31` |
| `P8_taper105_exactJ` | `3.54 / 3.29 / 5.17 / 4.58` | `5.53 / 7.92` | `6.45` | `1.26` | `-` |
| `Screw_lin_t105_appJ` | `2.35 / 1.90 / 4.85 / 4.33` | `5.94 / 7.71` | `2.36` | `1.25` | rigid export: `10.8 / 6.1` |

#### `R_stand` & Same-Wear Bone / Physical Mount Repeatability (Pass 2A vs `r8_pass2a_backup`)

| Pair | Variant | Bone RMS (cm) | Torso max tot/tilt (deg) | Leg max tot/tilt (deg) |
|---|---|---:|---:|---:|
| `dec27_fts_vs_fts` (`042358/042708`) | backup -> new | `1.476 -> 1.278` | `2.21/2.06 -> 2.18/1.86` | `2.65/2.63 -> 1.29/1.22` |
| `dec27_fts_vs_am` (`042358/042708`) | backup -> new | `2.582 -> 2.557` | `2.21/2.06 -> 2.18/1.86` | `2.65/2.63 -> 1.29/1.22` |
| `dec26_fts_vs_fts` (`223204/225949`) | backup -> new | `2.122 -> 1.629` | `4.96/4.71 -> 2.93/2.27` | `1.77/1.39 -> 2.05/1.74` |
| `dec26_fts_vs_am` (`223204/225949`) | backup -> new | `1.013 -> 0.971` | `4.96/4.71 -> 2.93/2.27` | `1.77/1.39 -> 2.05/1.74` |

- `rec_100657` lying-only control: `stand_anchor(i0=1774, ly=True)`, `0.00 deg` tilt correction, all 7 IMU slots flagged `lying_only_clip`.
- `user1_060210` floor status shifted `FLOOR_HEIGHT_SUSPECT -> FLOOR_MOVEMENT_DISAGREEMENT` (`y_fl -8.61 -> 0.00 cm`), `LL 49.32 -> 43.61 cm` (flagged for Pass 2B floor audit).
- `R_stand` implementation constants: `_R_STAND_MEAN_SHIFT_SIGMA_DEG = 2.0`, `_R_STAND_MEAN_SHIFT_ITERS = 10`, `_R_STAND_MEDIAN_ITERS = 10`, `_R_STAND_MIN_CALM_S = 1.0`.

### 3.4 Honest Pass 1 Follow-Up Flags (Unresolved, Untouched per Scope)

1. **`042358` `R10` bout-6 (`SVF_HIP_L_TH`, `57.76..70.21 s`) hair-trigger rejection:** Backup `z = 4.157` (not rejected) vs Fixed `z = 4.224` (rejected; `z_score_min = 3.5`, backup `med_rms = 0.1259`, fixed `med_rms = 0.1198`).
2. **FTS Pass 2B `u_CH` overwrite:** Pass 2B flexion-ICR overwrites Pass 1 walking-ICR `u_CH`; logged for Pass 2B follow-up.
3. **`user2_235908` `CHEST` drift unlock:** Backup kept `CHEST` locked (`Q3_err = +7.82 deg`); Fixed unlocked `CHEST` (`ems/span = +5.37/5.37`, `Q3_err = +11.86 deg`).

### 3.5 Queued Continuation Items

- **`R8` Pass 2B:**
  - Replace legacy `planted_L/R_w` coupling with flat-foot stationary ankle pins (`R2_LEG` fixed-ankle pin and `R3_FLOOR` constant ankle height strictly during flat-foot stationary ankle; internal hinge/joint equations use 100% of every movement).
  - Audit `hipsWidth` height-prior dominance.
  - Fix pre-existing Gate 4 (`test_floor_guard_shifted_captures` / `enforce_floor_zero` leg-length span during floor sweeps) and review `user1_060210` `FLOOR_MOVEMENT_DISAGREEMENT`.
  - Address FTS Pass 2B `u_CH` overwrite flag.
  - Regenerate viewer `evidence`/`offsets`/`Constrained model`/`movement-data.js` payloads once Pass 2B lands.
- **`R9-R12`:**
  - Clean up `R9` `cloud | safe` / `sqrt(w_bal)` workarounds once clean `R6` settles.
  - **`223204` controller loss (3DoF forearm-pivot arm model attached to `HEAD` translation + translation-only S-curve glide-backs):** `R_CTRL ~34.95-35.68 s` (peak `~0.86 m/s`), `L_CTRL ~44.36-44.88 s` (peak `~2.52 m/s`); missed by `R2B` and leaked by `R6_R7.patch`; detect cleanly via `HEAD`-coupling + `UA` IMU accel disagreement in `R10` (or Velocity-vs-`dp/dt` strictly as a hygiene fault flag, keeping solver kinematics velocity-free).
  - Move `R10` half-second bin origins onto a fixed recording clock and review `042358` bout-6 cliff.
  - Fix `R12` compacted-list `acf` sampling, hard confidence cliff (`075400`), and weak `PROVISIONAL_HOLD` standing-gaze fallback.
  - Check `R8` Pass 1 `042358_vs_042708` `HIP-L_TH` offset delta (`19.65 -> 48.01 mm`) once Pass 2B settles.
- **Viewer & Diagnostics:**
  - Add per-quantity learning time-zone heatmap tab (Nikki request) showing when each offset/mount/bone is actively learned.
  - Physical check of `R_SH` strap placement off the moving tendon/muscle ridge.
- **Future Live-SHARK Enhancement:**
  - Evaluate lightweight real-time vertical (`+Y`) accelerometer bias filtering in live `SlimeVR-Server/` using the same gravity-norm differential insight (strictly after Python `v3.5` settles and promotes).
