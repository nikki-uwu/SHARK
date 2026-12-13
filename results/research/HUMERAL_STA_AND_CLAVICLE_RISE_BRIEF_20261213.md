# Humeral Soft-Tissue Artifact (STA) & Scapulohumeral Clavicle-Rise Brief (`2026-12-13`)

- **Date:** `2026-12-13`
- **Scope:** Permanent biomechanics literature synthesis, raw-capture verification (`051622`, `073346`, `091304`), first-principles kinematic identifiability proofs, rejected alternatives, and phased downstream engineering path for upper-arm elevation compression (`~66-73 deg` tracked IMU elevation at true `90 deg` T-pose) on a rigid-chest 1-IMU-per-upper-arm + 6-DoF-controller VR skeleton.

---

## 1. Problem Statement & Current SHARK Baseline

In live VR wear with elastic upper-arm straps, raising both arms to a true horizontal `90 deg` T-pose often renders the virtual upper arms at only `~66-73 deg` (`17-24 deg` apparent droop, `5.4-9.1 cm` downward elbow offset). Because the effect steepens toward horizontal and overhead poses (analogous to phased-array endfire beam compression where sensitivity `d(theta_imu)/d(theta_bone)` drops toward end-range), a natural question is whether SHARK should learn and apply a personal nonlinear `0..100%` upper-arm elevation transfer curve.

### 1.1 What Current SHARK Code Actually Implements
SHARK already contains a linear scalar `k_sta` inside batch `UnifiedCalibrationSolver`, but **never applies it live**:
- **Code Locations:**
  - Python: `shark_py/shark/calib_unified_types.py`, `shark_py/shark/calib_unified_map.py`, `shark_py/shark/calib_unified_map_kernels.py`.
  - Kotlin: `SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/UnifiedCalibrationSolver.kt`, `UnifiedCalibrationMap.kt`, `UnifiedCalibrationMapPost.kt`.
- **Exact Batch Formula:** One scalar `k_sta` shared across left and right upper arms, regularized by Gaussian prior `ARM_KSTA_PRIOR_MU = 0.955`, `ARM_KSTA_PRIOR_SIG = 0.025`, hard box bounds **`ARM_KSTA_LB = 0.91`**, **`ARM_KSTA_UB = 1.04`**, active only on `BIT_R4 | BIT_PRIOR`. Given upper-arm `+Y` axis `u_ua = r_ua[:, 1]` and curved-spine upper-chest up axis `u_cy`:
  ```text
  theta_imu = arccos(clamp(dot(u_ua, u_cy), -1.0, 1.0))
  theta_e   = min(3.08 rad, theta_imu / k_sta)
  u_ua_corr = cos(theta_e) * u_cy
              + (sin(theta_e) / ||u_ua - cos(theta_imu) * u_cy||) * (u_ua - cos(theta_imu) * u_cy)
  ```
- **Three Structural Limits of the Current Implementation:**
  1. Even at its hard lower bound `k_sta = 0.91`, `theta_imu = 70 deg` maps only to `76.9 deg` (`+6.9 deg`), nowhere near `90 deg` (which requires `k_sta = 0.778`). At the prior mean `0.955`, a `90 deg` bone maps to `86.0 deg` IMU (`4.5%` linear lag).
  2. `k_sta` tilts only the elbow-position axis `u_ua` for `p_el = p_sh - L_ua * u_ua` (`R4a` distance), leaving `r_ua[:, 0]` (`R4b_orth`) and `-r_ua[:, 2]` (`R4b_fwd`) un-tilted.
  3. `k_sta` is **not exported** in `SolveResult`, **not saved** in `ik_heading_config.yml`, and **not applied** at live runtime (`HumanSkeleton` locks `shoulderBone` rigidly to `upperChestBone` and drives `upperArmBone` at `k_sta = 1.0`, while `AutoHeadingRecovery` and `BackgroundReferenceEstimator` apply pure gravity-axis `Ry(psi)` yaw only).

---

## 2. Raw-Data Verification (`051622`, `073346`, `091304`)

Direct raw-IMU versus geometric `p_shoulder -> p_hand` measurements on three `9T` `ICM-45686` + Quest Pro continuous Auto-Mount captures (`autocalib_mounting_2026-12-13_051622`, `073346`, `091304`; `0` frame drops, `Filtering = OFF`, `100%` live 6-DoF controllers, canonical `d_eff = 41.59 cm` matching measured `40.2..43.0 cm`) quantified the true elevation compression on straight abducted arms (`flex <= 35 deg`, `d >= 45 cm`):

| Capture & Side | Elevation Regime | `th_true` (deg) | `th_imu(raw0)` / `(new)` | Lag `raw0 - true` (deg) | Measured `k_sta` | Chest-Frame 3D Elbow Error (`th_true >= 65 deg`) |
|---|---|---:|---:|---:|---:|---|
| `051622 L_UA` | T-pose (`34.1..34.2 s`) | `81.4` | `63.7` / `68.6` | `-17.7` | **`0.783`** | `dy = -5.4 cm` droop, `dz = +3.7 cm` back (`3D = 6.7 cm`) |
| `051622 R_UA` | T-pose (`34.1..36.1 s`) | `103.0` | `82.6` / `84.2` | `-20.4` | **`0.801`** | `dy = -8.5 cm` droop, `dz = +6.3 cm` back (`3D = 11.0 cm`) |
| `073346 L_UA` | Side Abduct top-25% | `68.7` | `-` / `55.8` | `-13.1` | **`0.812`** | `dy = -6.2 cm` droop, `dz = +7.7 cm` back (`3D = 10.1 cm`) |
| `073346 R_UA` | Side Abduct top-25% | `61.8` | `-` / `44.9` | `-17.3` | **`0.727`** | `dy = -9.1 cm` droop, `dz = +8.3 cm` back (`3D = 13.4 cm`) |
| `091304 L / R` | Side Abduct top-25% | `42.9 / 55.3` | `-` / `34.7 / 41.2` | `-8.5 / -14.1` | **`0.810 / 0.745`** | Interpolated `90 deg` T-pose: **`~66-73 deg`** |

**Observed downstream consequence:** Across `051622`, `073346`, and `091304`, true effective `k_sta` sits at **`0.73..0.81`** (`0.727..0.812`), far below the hard calibration floor `ARM_KSTA_LB = 0.91` (batch fitted `k_sta = 0.9588`, `0.9341`, `0.9624`). Because `k_sta` cannot absorb the `17-24 deg` droop, batch mounting pushes `-2.3..-4.1 deg` (L) / `+3.8..+6.4 deg` (R) static outward tilt into `slouch_dz` and leaves a residual `+7..+13 deg` (L) / `-9..-12 deg` (R) upright curl yaw bias. Over ~5 minutes of live VR movement, `BackgroundReferenceEstimator` arm HMM (`Ch1` + `Ch2`) optimizes directly against rendered `k_sta = 1.0` geometry (`d_eff ~ 41.6 cm`), pulling `L_UA`/`R_UA` by those exact `+7..+12 / -5..-12 deg` (cutting forearm RMS to `0.91..1.60 cm`), after which a VRChat avatar recalibration locks onto the converged heading and bakes out the static `~18 deg` T-pose droop.

---

## 3. The Two Stacked Physical Layers (& Distinct Axial STA)

Combining the raw-capture measurements with live-verified biomechanics literature proves that the observed `~17-24 deg` T-pose droop is **not** one single sensor distortion; it is the sum of two comparable, physically distinct elevation layers, sitting alongside a third axial-twist layer:

1. **Layer 1 - Scapulohumeral Clavicle Rise / GHJC Translation `Delta_p_sh(theta_e, phi_az)`:**
   - During `0..150 deg` arm elevation, real clavicle elevation (`~10-15 deg` above its `~6 deg` resting angle), retraction, and posterior axial rotation (`~31 deg`) translate the glenohumeral joint center (GHJC) relative to the thorax by up to **`+7.9 cm` (`79 mm`) vertically** and **`+-3.5 cm` (`35 mm`) AP/ML** (`3-6+ cm` in everyday VR raises).
   - On a rigid-chest VR skeleton with zero clavicle tracker, an unmodeled `+5 cm` vertical shoulder rise alone drops the virtual elbow `5 cm` below the true elbow - geometrically indistinguishable at `L_ua = 28 cm` from `arcsin(5 / 28) = 10.3 deg` of upper-arm elevation lag (`4.5 deg` across a `64 cm` straight arm).
2. **Layer 2 - Proximal Deltoid Skin-Lag `theta_imu = f(theta_bone)`:**
   - Bone-pin studies reveal a **sharp strap-placement split**: a rigid **distal** humeral cuff (away from the deltoid belly) suffers only **`0-4 deg`** elevation error and **`0-2 deg`** plane-of-elevation error, whereas an elastic VR strap worn **higher on the deltoid or mid-biceps** rides on contracting/bulging deltoid muscle and bunching acromial skin.
   - Roughly **`~85%`** of upper-limb STA energy manifests as rigid cluster translation + rotation (pose-dependent tilt/shift rather than random noise), steepening nonlinearly past `~60-120 deg` abduction (`~5-12 deg` depending on strap height and BMI).
3. **Layer 3 (Distinct, Not Fixable by 1D Elevation) - Humeral Axial Rotation STA (`20-48%`):**
   - Humeral axial rotation on skin lags true bone rotation by **`20-48%`** (`5 deg` during elevation up to `~30 deg` at max internal/external rotation), rotating the IMU's local elbow bend plane (`m_ua_eff` spread of `-19.6..+22.3 deg` measured in SHARK; `232252` `+26..+28 deg`). This twists the apparent elbow hinge axis during bent-elbow moves rather than compressing pure abduction elevation, and cannot be fixed by a 1D elevation transfer curve.

---

## 4. Live-Verified Peer-Reviewed Literature Synthesis

All citations below were live-verified via PubMed / DOI records:

| Paper (Verified Authors, Year, Venue, ID) | Method / Ground Truth | Verified Quantitative Findings Relevant to SHARK |
|---|---|---|
| **Ludewig, Cook & Shields (2002)**, *J. Appl. Biomech.*, 18(2), 163-170 | Surface humeral cuff vs intracortical bone pins across elevation planes | Plane-of-elevation error `0-2 deg`, humeral elevation error **`0-4 deg`**, axial rotation error **`5 deg` (elevation) up to `~30 deg`** (max internal/external rotation). |
| **Hamming, Braman, Phadke, LaPrade & Ludewig (2012)**, *J. Biomech.*, DOI `10.1016/j.jbiomech.2012.02.003`, PMID `22387119` (`PMC3327809`) | Rigid thermoplastic distal humeral cuff vs transcortical bone pins | Confirms low elevation error **`0-4 deg`** and plane-of-elevation error **`0-2 deg`** on a rigid distal cuff vs **`5` to `~30 deg`** axial rotation error; significantly higher STA for `BMI > 25`. |
| **Cutti, Paolini, Troncossi, Cappello & Davalli (2005)**, *Gait & Posture*, 21(3), 341-349, DOI `10.1016/j.gaitpost.2004.04.001`; **Cutti, Cappello & Davalli (2006)**, *Clin. Biomech.*, 21(S1), S13-S19, DOI `10.1016/j.clinbiomech.2005.09.018` | In-vivo humeral axial rotation STA assessment & `H1`/`H2` compensation | Humeral axial rotation STA attenuates true bone rotation by **`20-48%`**, varying nonlinearly with humeral elevation, plane of elevation, and elbow flexion. |
| **Blache, Dumas, Lundberg & Begon (2017)**, *J. Biomech.*, 62, 39-46, DOI `10.1016/j.jbiomech.2016.10.019` | Intracortical bone pins in clavicle, scapula & humerus across functional/daily/sport tasks | **Rigid cluster translation + rotation accounts for `~85%` of total upper-limb STA energy** (non-rigid deformation `~15%`), showing skin/muscle sliding acts primarily as a pose-dependent rigid tilt/shift of a strapped sensor. |
| **Cereatti, Bonci, Begon, Dal Maso, Camomilla et al. (2017)**, *J. Biomech.*, 62, 5-13, DOI `10.1016/j.jbiomech.2017.02.004`; **Camomilla, Dumas & Cappozzo (2017)**, *J. Biomech.*, 62, 1-4, DOI `10.1016/j.jbiomech.2017.09.001` | ISB-aligned STA standardization consensus & special issue | Standardized bone-pin/fluoroscopy STA benchmarks; confirms STA is strongly **task-, pose-, and subject-dependent** (non-stationary), so static single-pose alignment cannot remove it. |
| **Ludewig, Phadke, Braman, Hassett, Cieminski & LaPrade (2009)**, *J. Bone Joint Surg. Am.*, PMID `19181982` | 3D in-vivo transcortical bone pins across SC, AC, ST, GH joints during multiplanar elevation | Clavicle starts at `~6 deg` elevation / `~19 deg` retraction and undergoes **`~10-15 deg` further elevation**, retraction, and **`~31 deg` posterior axial rotation** (with `~19 deg` AC posterior tilt and ~2:1 overall scapulohumeral rhythm). |
| **Klopcar & Lenarcic (2006)**, *Clin. Biomech.*, 21(S1), S20-S26, DOI `10.1016/j.clinbiomech.2005.09.009`; **Klopcar, Tomsic & Lenarcic (2007)**, *J. Biomech.*, 40(1), 86-91, DOI `10.1016/j.jbiomech.2005.11.010`; **de Groot & Brand (2001)**, *Clin. Biomech.*, 16(9), 735-743, DOI `10.1016/s0268-0033(01)00065-1`, PMID `11714550` | 3D shoulder-girdle elevation datasets & 3D regression shoulder-rhythm model | GHJC translates relative to thorax up to **`~7.9 cm` (`79 mm`) vertically** and **`~3.5 cm` (`35 mm`) AP/ML** over `0..135-150 deg` elevation (`3-6+ cm` in everyday VR raises). |
| **Hoglund, Grip & Ohberg (2021)**, *Med. Eng. Phys.*, DOI `10.1016/j.medengphy.2021.03.010`, PMID `34167702` | Upper-limb IMU placement study (`N = 11`, 9 tasks, proximal vs distal arm & scapula) | Shifting IMU placement on the same limb significantly changes measured kinematics (**placement regression slopes up to `2.5` flexion, `2.7` abduction, `1.8` forearm PS**). Explicitly recommends wearing the upper-arm IMU **laterally on the distal part of the upper arm** (off the deltoid belly). |
| **Bouvier, Duprey, Claudon, Dumas & Savescu (2015)**, *Sensors*, 15(8), 18813-18833, DOI `10.3390/s150818813`, PMID `26263993` | Upper-limb MIMU sensor-to-segment calibration comparison | Typical upper-limb IMU RMSE sits around **`5-10 deg`** across protocols; experimental repeatability and placement consistency dominate method differences. |
| **Zabat, Ababou, Ababou & Dumas (2019)**, *Med. Biol. Eng. Comput.*, 57(11), 2449-2460, DOI **`10.1007/s11517-019-02033-7`**, PMID `31471784` (building on **Cappello et al. 2005**, *IEEE TBME*, DOI `10.1109/TBME.2005.846728`, PMID `15977729`) | Multi-posture IMU sensor-to-segment calibration with linear interpolation across postures | Across `0..90 deg` elbow flexion / shoulder rotation, single-pose alignment hit **`20.7 deg` max / `8.3 deg` RMSE**, cut by `> 50%` to **`6.1 deg` max / `2.2 deg` RMSE** via multi-posture interpolation - strictly **requiring fixed sensor placement** (no re-donning between calibration and use). |

---

## 5. First-Principles Kinematic Observability & Identifiability Proofs

For one upper-arm IMU (`R_ua`) plus one 6-DoF hand controller (`p_hand`) on a rigid-chest skeleton (`p_sh` fixed to `upperChestBone`), the forward arm chain at frame `t` is:

```text
p_hand(t) = p_sh(q_ch, shW, shD) + Delta_p_sh(theta_e, phi_az) - L_ua * u_ua(R_ua, f_elev) + v_fa(t)
```

Because forearm orientation `R_fa(t)` is unmeasured (no forearm IMU) and the wrist adds 2-DOF flex/deviation (`~+-70 / +-30 deg`) plus 1-DOF forearm pronation/supination (`~150 deg`), controller orientation `R_hand` provides zero hard elbow constraints. Each frame supplies at most two scalar constraints:
- **1 scalar sphere-distance constraint:** `d_pred(t) = ||p_hand(t) - p_el(t)|| = d_eff` (pronation-invariant to `0.64 / 0.26 mm` RMS by SHARK's Pythagorean grip-offset invariance proof).
- **1 scalar bent-elbow plane constraint (`phi_el in [65, 135] deg`):** `(p_hand - p_el) . x_ua = d_eff * sin(beta(phi_el))` (constrains axial twist `psi` / `m_ua_eff`, not elevation `theta_e`, and carries `Cutti 20-48%` axial STA).

Evaluating the unknowns (`shW`, `shD`, `L_ua`, `d_eff`, 3-DOF `R_right_ua`, 2-3 DOF `Delta_p_sh`, and 1-3 DOF elevation curve `f_elev`) against these constraints establishes **four exact identifiability results**:

### 5.1 Result 1: Straight-Arm T-Pose Is Quadratically Blind (`O(delta_theta^2)`) & Sign-Ambiguous
When the arm is straight (`R = ||p_hand - p_sh|| = L_ua + d_eff`), an elevation lag `delta_theta` perturbs the predicted forearm sphere distance only at second order:
```text
d_pred = sqrt(d_eff^2 + R * L_ua * delta_theta^2 + O(delta_theta^4))
```
At `L_ua = 0.28 m`, `R = 0.64 m`, and `delta_theta = 15 deg` (`0.262 rad`):
- `d_pred` grows by only **`+1.67 cm`**.
- `+15 deg` lag and `-15 deg` overshoot produce the **exact same sign**, aliasing 100% into `d_eff`, `L_ua`, or `shW`.
- Treating a straight arm as a direct pointing vector (`u_bone = (p_sh - p_hand) / ||p_sh - p_hand||`) breaks immediately under slight relaxed elbow flexion (`15 deg` bend shifts the hand `9.3 cm` -> `8.3 deg` angle error) and aliases `shD + Delta_p_sh,y` directly into `theta_bone`.

### 5.2 Result 2: Bent-Elbow (`~90 deg`) Opposing Sweeps Achieve First-Order Observability of Net Elbow Height
The exact Jacobian of sphere distance `d_pred` with respect to elevation `theta_e` is:
```text
partial(d_pred) / partial(theta_e) = L_ua * dot(f_hat, e_theta)
```
where `f_hat = (p_hand - p_el) / d_eff` and `e_theta = partial(u_ua) / partial(theta_e)`.
- At T-pose (`90 deg` abduction) with the elbow bent `90 deg` in the coronal plane - comparing **forearm UP ("goalpost / W-pose")** against **forearm DOWN ("scarecrow")** - `dot(f_hat, e_theta) = +1` vs `-1`.
- This delivers **`+-0.49 cm/deg`** sensitivity (**`14.6 cm` peak-to-peak** difference for a `15 deg` lag) while **algebraically cancelling `d_eff` and `L_ua`**, which shift both opposing poses with the same sign.

### 5.3 Result 3: Exact `90 deg` T-Pose Clavicle-vs-STA Collinearity Nullspace
At horizontal T-pose (`theta_e = 90 deg`), the humerus is horizontal so `e_theta` points strictly **vertically (`+Y`)** - exactly collinear with vertical clavicle rise `Delta_p_sh,y(90 deg)`:
```text
Delta_p_el,y = Delta_p_sh,y(theta_e) + L_ua * delta_theta_e(theta_e)
```
With one upper-arm IMU, one 6-DoF hand controller, and a rigid chest, **`+5 cm` clavicle lift and `+10.2 deg` deltoid elevation lag are 100% mathematically unidentifiable from each other at `90 deg`**, and remain strongly correlated through `135-150 deg` (where both `e_theta` and clavicle shift point upward and medially). On a rigid-chest avatar, solving the combined net elbow-height deficit places the virtual elbow at the right height relative to the hand, at the trade-off of slightly over-tilting the rendered upper arm (`+5..10 deg`) and slightly compressing horizontal elbow reach.

### 5.4 Result 4: Why Permanent Cross-Day Multi-Knot LUTs Fail (`2.5-2.7x` Placement Shift)
- `Hoglund et al. (2021)` demonstrated `2.5-2.7x` slope sensitivity across proximal-vs-distal upper-arm IMU placements (`Zabat et al. 2019` likewise requires fixed sensor placement with zero re-donning).
- A personal multi-knot `0..100%` LUT learned on Day 1 with the strap over the deltoid belly (`k_sta ~ 0.75-0.80`) will **overshoot by `+10..+17 deg`** on Day 2 if strapped `3-4 cm` lower near the distal biceps/epicondyle (`Hamming 2012`: `0-4 deg` true lag).
- Optical hand tracking also loses headset FOV beside and above the head (precisely where `theta_e >= 90 deg` compression occurs), and controller-less setups have zero observability for any elevation curve.

---

## 6. Discarded & `NO-GO` Alternatives

| Alternative | Status | Why Rejected (Verified Physics / Corpus Evidence) |
|---|---|---|
| **Permanent cross-day multi-knot `0..100%` personal LUT / spline** | **NO-GO** | Day-2 `3-4 cm` strap shift (`2.5-2.7x` slope change) causes `+10..+17 deg` overshoot; `100%` collinear with clavicle rise at `90 deg`; unobservable without controllers or outside optical hand FOV. |
| **Straight-arm T-pose elevation calibration** | **NO-GO** | Sphere distance is quadratically blind (`O(delta_theta^2)`, `+1.67 cm` at `15 deg`) and sign-ambiguous; slight `15 deg` relaxed elbow bend injects `8.3 deg` error. |
| **Fixing axial `Cutti 20-48%` STA with a 1D elevation curve** | **NO-GO** | Axial STA twists the elbow bend plane orthogonal to pure abduction elevation; requires a forearm IMU or raised-`Ch1` cross-calibration (`m_ua_eff`). |
| **Constant forward shoulder shift (`M2_Prot3D`)** | **NO-GO** *(prior SHARK test)* | Because `el -> hand` points forward, shifting the shoulder forward shortened predicted distance and worsened `134932 RC=1` (`-17.87 -> -27.56 deg`). |
| **Fixed `Morrey & Chao` carrying angle in `R4b_orth`** | **NO-GO** *(prior SHARK test)* | Inflated `clean4` `upper_arm` CV from `3.57% -> 5.00%`, degraded `7/8` real sessions, and worsened L/R `stance_dy` symmetry (`58.71 -> 71.42 deg`). |
| **Wrist-twist 3D controller grip calibration** | **NO-GO** *(prior SHARK proof)* | Pythagorean grip-to-elbow distance is invariant to forearm pronation/supination (`0.64 / 0.26 mm` RMS), `50-200x` smaller than the `30-60 mm` clavicle-shift floor. |
| **Single-hand curl-plane SVD** | **NO-GO** *(prior SHARK test)* | Achieved `0.0 s` strict coverage on Contain / `075537` and generated `55-77 deg` false planes on horizontal/frontal gestures due to moving shoulders. |

---

## 7. Safe Phased Downstream Engineering Path

1. **Phase 0 - Placement Guidance First (Immediate, Zero Runtime Risk):**
   - Recommend wearing upper-arm trackers **laterally on the distal half of the upper arm** (above the lateral epicondyle, off the deltoid belly and clear of the elbow crease), directly matching `Hoglund et al. (2021)` and `Hamming et al. (2012)` (`0-4 deg` true elevation error).
2. **Phase 1 - Controlled Raw Decomposition Before Any Runtime Curve:**
   - Capture one short coached distal-vs-proximal comparison containing bent-elbow **goalpost-up** vs **scarecrow-down** at `90 deg` plus overhead raises, explicitly quantifying how much of the `051622`/`073346`/`091304` `k_sta = 0.73..0.81` deficit disappears under distal placement versus what remains as true clavicle rise (`3-7.9 cm`).
3. **Phase 2 - Strict Downstream Architecture (Only If `> 5-8 deg` Reproducible Residual Remains):**
   - **Keep upstream physics 100% raw:** `Tracker.getPhysicsRotation()`, `OTPE`, `SVF4`, `K9`, and `AutoHeadingRecovery` remain unwarped with zero upstream self-feedback.
   - **Separate the two physical layers:** Pair a **generic smooth `C^1` vertical/medial clavicle-rise prior** `Delta_p_sh,y(theta_e)` (strictly vertical/medial with elevation per `Ludewig 2009` / `Klopcar 2006`, never constant-forward `M2_Prot3D`) with a **tightly clamped (`<= ~8-10 deg` max lift) session-local 1-2 parameter monotonic curve** (`k_sta` or `theta_e = theta_imu / k_1 + k_2 * sin^2(theta_imu)`).
   - **Session-local verification & full-corpus gating:** Any live curve must be re-verified per session during Auto-Mount (via bent-elbow opposing sweeps, never blindly persisted across days), applied strictly downstream as a pure `SO(3)` rotation on `upperArmBone` (`0.000000 mm` stretch), and matched in `BackgroundReferenceEstimator` `Ch1` only after passing the full `41/41` Normal + `Eq0` continuous regression gate.
