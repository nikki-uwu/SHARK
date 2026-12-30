# SHARK v4.0: Knee Hinge Decoupling, Axial Twist (`Untwist + Refit`), Standalone `10 Hz` Knee Solver, and Microscope Viewer (2026-12-30)

> **Status & Scope Banner**
> - **Status:** Promoted to `unified_proportions_and_mounting/` (`SHARK v4.0`, `knee_solver.py` integrated into `R8` Pass 1, Microscope viewer promoted under `unified_proportions_and_mounting/viewer/` with caches gitignored under `to_delete/`).
> - **Baseline Lineage:** `v3.4` (`R1-R12 + P8`) -> `R5` zero-drift -> `R6-R7` (`R67`) -> `R8` Pass 1/2A -> `final_solved_v2` (Dec 29 active inspection base, `75e95a89...2d71`) -> `Untwist + Refit` (`leg_evidence.py`, `e864941b...9cc`) -> standalone `10 Hz` `knee_solver.py` (`27d8b7c1...`).
> - **Cohort Scope:** Primary subject Setup-12 (`12` First-Time Setup Proportions clips, `24` knees) for knee/proportion checks; `user1` (`060210`) and `user2` (`235908`) as independent 6-tracker cross-wearer checks; Dec 30 same-wear leg-only captures (`042432`, `043146`, `043617`) for multi-stance physics; Auto-Mount (`223204`, `225949`) for transfer auditing. Sitting/lying clips are out of scope for upright v4.0 validation.
> - **Privacy & Formatting:** Pure ASCII, zero embedded images, neutral labels (`primary subject`, `user1`, `user2`), zero personal tape measurements or local paths.

---

## 1. From `v3.4` to `v4.0`: Why We Stopped to Dissect One Knee

Live `v3.4` calibration produced persistent real-world symptoms on the primary subject: a long waist, short lower legs, narrow shoulders, and an inward-turning right leg. Rather than continuing to tune coupled whole-body weights, work moved into an offline Python Microscope to inspect and validate one physical block at a time.

The progression leading into the Dec 30 knee breakthrough followed four clean milestones:

1. **`R1-R5` (signal prep & movement recognition, accepted):** Replaced irregular working grids with a localized `100 Hz` resampling pipeline (`PCHIP`/`SLERP`, timestamp-only deduplication, bridged ticks flagged derivative-unsafe) and added zero-drift `Ankle still` / foot-contact signals decoupled from legacy rigid ankle weighting, with bounded posture gap interpolation (`<= 0.35 s`) and hardened optional Auto-ID.
2. **`R6-R7` (pose balance & coarse heading, reconciled in `R67`):** Separated per-equation eligibility from statistical pose balancing (non-hip pairs survive bridged `HIP` gaps, hip circles retained for pelvis dynamics, reconnect guard against controller loss) and decoupled relative IMU-to-IMU yaw, optical room rotation, and body front (corroborated 3-sensor forward-bend front cue over gaze, circular mode+median fallback, native-time jump guard).
3. **`R8` Pass 1 / Pass 2A and Dec 29 `final_solved_v2` rebuild:**
   - **Vertical-only (`+Y`) accel bias compensation (`100 Hz`, post-`R4`, pre-`R3`):** Because VQF slowly absorbs constant horizontal bias into residual tilt while scalar gravity-magnitude error stays permanently on world `+Y`, subtracting a Tukey-fenced quiet-frame `+Y` mean removed `+0.049..+0.054 m/s^2` `L_SH` bias (`BNO085` controls stayed within `[-0.0028, +0.0031] m/s^2`) with zero XZ distortion.
   - **Smooth standing upright (`R_stand`):** Replaced brittle single-frame tilt pickup with yaw-invariant Gaussian Mean Shift on `S^2` (`sigma = 2.0 deg`), cutting same-wear bone RMS (`dec27_fts_vs_fts 1.476 -> 1.278 cm`, `dec26_fts_vs_fts 2.122 -> 1.629 cm`, leg max tilt `2.63 -> 1.22 deg`).
   - **Origin-invariant free floor:** Eliminated hidden floor-origin pull (`0.00000 mm` shift sensitivity), though across-recording floor vs lower-leg coupling remained open.
   - **Velocity-free headset timing:** Removed OpenVR predicted `lin_vel` from solver kinematics (Quest Pro velocity leads pose by `-30..-35 ms` and sits `~5.1-5.2 cm` off `native_pos`).
   - **Zero forced priors:** Seeded only eye height (`x0`), removing hidden height/bone priors.
   - **Full-3D shoulders & hips:** Restored full 3D matched-filter bilateral shoulders (`~35.7 cm` Setup-12, `~4 cm` lift, dropped the `0.91` upper-arm skin-lag floor) and unnotched full-3D bilateral pelvis hips with Beaton-Tukey weighting (`~21.4 cm` median Setup-12, removing the hardcoded `[1.5, 2.8] Hz` notch).
4. **Pivot to first principles:** Downstream proportions beyond the knees were intentionally left unapproved. On Dec 30, instead of tuning `R8` further, we pulled out **one knee** (two rigid IMUs, zero other body parts) to verify what can and cannot be observed from physics alone.

---

## 2. Dissecting One Knee in Isolation (2-IMU Physics)

A single knee needs no headset, no pelvis, no floor, and no avatar. Modeling both straps as rigid attachments on each tracker's native chip axes gives the shared-joint acceleration identity:

```text
a_knee(t) = a_thigh(t) + R_thigh''(t) * u_thigh
          = a_ankle(t) + R_ankle''(t) * u_ankle
```

Rotating both predictions into a shared relative heading and subtracting cancels the unknown linear acceleration of the knee joint. Key structural consequences verified during dissection:

- **Offsets are 100% independent of mounting and axial twist:** Because full 3D rotation matrices `R_thigh(t)` and `R_ankle(t)` already include axial spin and arbitrary sensor orientation, joint offsets (`u_thigh`, `u_ankle`) and relative yaw can be solved directly in chip frames with zero twist subtraction and zero room-heading assumption.
- **5-of-6 offset observability:** For rich ideal-hinge motion, the equation recovers **5 of 6** offset coordinates plus relative yaw. One common sideways shift along the infinite hinge pin stays unobservable (a locked straight leg also allows thigh/ankle length trade, and a completely motionless thigh supplies zero rotational evidence for its own vector).
- **Ankle vs thigh parabola symmetry:** The 3D residual magnitude `knee_from_ankle - knee_from_thigh` is identical in `m/s^2` on both sides. The thigh plot looks fuzzier only because its lever (`~12-14 cm`) swings far less signal above the same noise floor than the longer ankle lever (`~35-36 cm`).
- **Floating-clock geometry (pure orientation):** Even without gravity, room front, or a straight pose, relative 3D orientation `R_rel = R_thigh^T R_ankle` recovers the **bend plane / hinge pin (2 of 3 mounting angles per bone)** and **angle changes** (`Delta theta`). Only the single "12 o'clock" zero mark (`0 deg` straight bend and neutral twist) is missing inside the bend plane.
  - Testing whether `180 deg` opposite offset vectors (`knee->thigh` vs `knee->ankle`) can detect straight leg **failed physically**: soft-tissue thickness pushes the thigh strap forward (`~25-30 deg` off bone) and the ankle strap forward (`~10 deg`), so the arrows oppose at `~35-40 deg` bend, not `0 deg`.
  - The knee's **mechanical straight end-stop** (if the leg actually straightens during the recording) locks `0 deg` bend and neutral twist regardless of strap placement. Gravity alone cannot distinguish `0 deg` from `45 deg` on a bent leg; it pairs only with a straight pose or walking's horizontal hinge pin.
- **Missing raw gyro, `f^2` noise, and `1/f` velocity integration:** Dec 30 SlimeVR UDP/HID captures deliver fused VQF quaternion `q` and gravity-subtracted linear accel `a` with **no raw gyroscope**. Because `TrackerResetsHandler.kt` rotates device-frame `a` using the same VQF quaternion, a single tracker cannot detect its own yaw drift (`1 deg` tilt error injects `~0.17 m/s^2` false horizontal accel); only a second tracker or headset exposes it. Missing raw gyro loses zero directional or plane information, but forces double differentiation `q -> R' -> R''`, amplifying high-frequency noise as **`f^2`**. Integrating once over short windows with linear detrending (`V_th + R_th' u_th = V_an + R_an' u_an + c0 + c1*t`) acts as a `1/f` filter and recovers `~35.5-35.7 cm` on `2 s` raw `100 Hz` walk chunks (`27-31 cm` on slow bends) without a cutoff knob, trading off sensitivity to accel bias and mid-window tilt leak.
- **True `-3 dB` filter cutoffs discovered in `final_solved_v2`:** Auditing all 24 active modules revealed that `final_solved_v2` never actually ran knees at `10 Hz`:

| Stage / Display | Filter Implementation | Nominal Label | True `-3 dB` Cutoff |
|---|---|---:|---:|
| `R8` Pass 1 offsets + heading | `svf4` (`body_3_5hz`) | `3.5 Hz` | **`1.06 Hz`** |
| `R12` strap offset polish | `butter2x2` (`strap_4_2hz`) | `4.2 Hz` | **`2.78 Hz`** |
| `R8` `hipsWidth` | `butter2x2` | `4.5 Hz` | **`2.98 Hz`** |
| Microscope viewer knee display | `svf4` | `10 Hz` | **`3.10 Hz`** |
| `R8` knee mounting (`leg_evidence.py`) | Unfiltered orientations | `50 Hz` | `50 Hz` grid |

- **Parabola zero-crossing bug & complex I/Q structure:** In `export_evidence_offsets.py`, multiplying unsigned room speed by a hard `+1/-1` bend-direction sign flip caused a teleport jump across zero (`043617` R at `59.65-59.66 s`: `+2.93 -> -3.10 rad/s`). Projecting angular velocity onto the hinge pin removed it (`14.4x` smoother on `042432` Walk CW: `30.3` vs `436.1 deg/s` max step). Complex I/Q representation `Z(t) = a_inward + j*a_perp` showed `R^2(Z) = 0.940` (Walk CW), `0.988` (Heel kicks), and `0.546` (Front bends). The Walk CW peel-up near zero speed was `~70%` rapid hip/thigh turnaround + strap transient (plus heel-strike burst) and `~26%` 3D off-hinge circle turning (not twist). All `11/11` backward-to-forward swing reversals on `043617` R showed measured inward pull exceeding the matched rigid prediction (logged as an open physics note).

---

## 3. Literature, Simulation/Fisher-Info, and Multi-Stance Validation

Key biomechanical and inertial-calibration literature guided each test:

- **Seel et al.** (functional joint-axis and joint-center identification from inertial sensors).
- **Laidig, Weygers, and Seel (2022) / Laidig (2017)** (`2DoFKnee` / bend-plane decoupling separating flexion from axial rotation and yaw drift).
- **Favre et al. (2008)** (2-DOF hinge + axial spin geometry leaves ankle axial-stripe zero unobservable from knee motion alone).
- **Olsson, Kok, Seel, and Halvorsen (2020), `SEQAD`** (MDPI Sensors 20(12), 3534): plug-and-play mechanical hinge calibration reporting `~2 deg` axis accuracy on a rigid 1-DOF metal hinge with raw gyro using 125-1,000 informative, spike-suppressed, complementary samples plus uncertainty tracking. (Does not prove human anatomical mounting accuracy.)
- **Wechsler (2025)** and **Martin-Sosa (2026)** (referenced in the prior-art recovery frame for modern knee/segment mounting comparisons).

### Why All Clean 3D Samples Beat Hard-Cutting the Steepest 25%

Planar distance sensitivity scales as `S(t) = sqrt(alpha(t)^2 + omega(t)^4)`, with Fisher information proportional to `S(t)^2 / sigma^2`. On `043617` R ankle, the steepest quarter of forward swing-rate changes held **`71-72%`** of squared 1-cm ankle-distance sensitivity (with other parameters fixed). Yet when offsets and relative yaw co-fit and were evaluated on **held-out walks** of the other two same-wear recordings, keeping all clean 3D samples won cleanly:

| Sample Selection Subset | Held-Out `4.2 Hz` RMS (`m/s^2`) | Cross-Recording Hinge Axis Diff (`deg`) |
|---|---:|---:|
| **All clean samples (100%)** | **`0.662`** | **`~1.04`** |
| Evenly spaced quarter (25%) | `0.662` | `~1.04` |
| Steepest 25% (`alpha` peaks) | `0.712` | `~6.57` |
| Fastest 25% (`omega` peaks) | `0.759` | `~1.52` |

Under white noise, least squares (`A \ b`) already acts as a matched filter weighting by `||K(t)||^2`. On `042432` L ankle (`10 Hz`), rotational drive peaked at `54 s^-2` (walk), `79 s^-2` (heel kicks), and `5.1 s^-2` (front bends); keeping 100% down to the top 5% left walk (`35.4 -> 35.7 cm`) and heel kicks (`34.0 -> 34.0 cm`) rock flat while low-drive front bends collapsed (`21.8 -> 12.5 cm`). Steepest-only subsets starve complementary directions that prevent thigh offset, ankle offset, and relative yaw from trading off.

### Same-Wear Multi-Stance Tests (`042432`, `043146`, `043617`)

Three Dec 30 leg-only captures with identical strap wear tested whether walking recovers upright mounting across deliberately bad starting postures:

- `042432`: normal stand, planted bends, knee raises, heel kicks, swings, walking circles.
- `043146`: wide opening stance (`~14 deg` splay per leg, `27.7 deg` total) and wide squats before normal standing/walking.
- `043617`: inward knees-touching bends (`+5.4..+5.7 deg` inward vs `-10.5..-15.4 deg` normal flare) before normal bends and walking.

Results agreed closely across both independent analyses (`~0.1-0.5 cm` / `0.1-1 deg`): ankle lever `~35.6-36.1 cm`, thigh lever `~12.5-13.1 cm`. Initial-stand frames differed across captures by up to **`17.68 deg`**, whereas walking-derived horizontal bend axes agreed within **`1.90 deg`** (and walking axes plus slow-ankle moments within `~4 deg`). **Important distinction:** `1.90-4 deg` demonstrates **repeatability across bad starting poses**, not proven absolute `0.0 deg` anatomical vertical (two reconstructions can agree on additional inward knee travel while disagreeing on initial inclination).

---

## 4. Axial Twist & `Untwist + Refit`: The Core Breakthrough

In thigh-fixed coordinates (`T = A^T B`, `+Y` up bone, `+X` right = bend-plane normal, `+Z` back), relative knee motion decomposes cleanly into two orthogonal rotations:

- **Out of bend plane (`T[0,1]`):** thigh-side check - measures sideways buckling out of the flat hinge wall. **Immune to pure axial spin** of the ankle around its own correctly estimated long axis.
- **Axial twist (`T[1,0]` and spin around lower-leg shaft):** pure quaternion rotation `R_rel = R_thigh^T R_ankle`, requiring zero acceleration and zero derivatives.

For `10 deg` of world yaw drift around vertical `+Y` when the hinge pin is horizontal, error splits by lower-leg tilt `beta` from vertical: `out_of_plane = 10 * sin(beta)` and `axial_twist = 10 * cos(beta)` (at `beta = 0 deg` upright squat, yaw drift mimics twist 100%; at `beta = 90 deg` horizontal leg, it appears cleanly out of plane). Note the geometric caveat: lying sideways with a vertical hinge pin turns yaw drift into ordinary bending.

### Why `final_solved_v2` Got Corrupted by Squat Twist

Auditing `final_solved_v2/leg_evidence.py` exposed a compounding error:

- **5 of 6 mounting angles** are twist-immune; **only 1 angle** (ankle axial yaw / "painted stripe") feels twist.
- `v2` evaluated both `T[0,1]` and the twist-sensitive 1-DOF checks (`T[1,0]` + `Obs A1`), and multiplied **both** by `cos^2(bend)`, zeroing weight at `90 deg`.
- Concrete viewer example (`Dec 27`, L knee at `25.10 s`): bend `90.08 deg`, ankle only `1.05 deg` from thigh plane, axial twist `10.64 deg`, thigh `10.64 deg` from ankle plane - and `v2` assigned **zero plane weight** because pre-final bend hit `90.53 deg`.
- Prior naive deep-bend restoration (`24`-knee trial) confirmed the conflict: restoring both checks above `75 deg` made held-out walking worse on `22/24` knees (median `+0.30 deg`); restoring only thigh-side `T[0,1]` above `75 deg` improved deep bend `24/24` (median `-0.22 deg`) while walking stayed flat (`11` better / `13` worse, median `+0.008 deg`). Freeing a second passive axial axis (`j2`) failed on ordinary squats (`6/6` knees), and Bend-1-to-Bend-2 twist curves did not generalize universally (`042358` L at `59-61 deg`: `~5.3 deg` descending vs `~2.5 deg` ascending).

### Ground-Truth Synthetic & Real-Bend Replay (`Untwist + Refit`)

Nikki's **`Untwist + Refit`** insight broke the circularity that an independent review had rightly flagged (unwinding twist freely in a closed loop without an anchor collapses to `A + B -> 2A`):

1. **Pass 1 (twist-free plane + straight-pose zero):** Fit the twist-free thigh bend plane across the full `0..90 deg` range (no `90 deg` `cos^2` fadeout) and anchor `0 deg` bend and `0 deg` neutral twist at relaxed straight standing (**I-pose**), never at mid-bend or deep squat.
2. **Pass 2 (unwind & refit):** Measure axial twist around the lower-leg shaft, unwind it from the calibration samples, and refit cleanly with the rotation-axis constraint restored (leaving original runtime rotations untouched).

Ground-truth replay results (`knee_twist_real_prototype_20261230/results.json`, `042358` L synthetic linear twist and mirrored real 3-angle bends incl. real sideways drift across primary subject `042358`, `user1` `060210`, and `user2` `235908`):

| Synthetic `042358 L` Test | `Current v2` | `v2` (no `cos^2` taper) | `Plane + Straight` | `Untwist + Refit` |
|---|---:|---:|---:|---:|
| `bends12` thigh / ankle err (`deg`) | `2.33 / 3.09` | `2.48 / 7.84` | `0.00 / 0.00` | **`0.02 / 0.05`** |
| `bends12` Bend-2 twist RMS (`deg`) | `1.87` | `6.08` | `0.00` | **`0.04`** |
| `bend2_only` ankle yaw err (`deg`) | `-45.00` (collapse) | `7.79` | `0.00` | **`0.10`** |
| `bend2_only` Bend-2 twist RMS (`deg`) | `45.00` (collapse) | `6.25` | `0.00` | **`0.08`** |

When real recorded sideways drift (`-2.8..+2.1 deg` on `042358` L Bend 2; `-3.5..+3.4 deg` on `user1`; `-2.3..+1.9 deg` on `user2`) was preserved in the interactive demo, stripe error remained `0.0 deg` (`Plane + Straight`) and `+0.2 deg` (`Untwist + Refit`), isolating the remaining `~0.8-1.7 deg` overall tilt to real sideways knee drift rather than twist leakage.

### Setup-12 (`24`-Knee) Held-Out Walking Verification

With walking excluded from mounting refit (`n_walk = 517-1,450` frames/knee, `n = 24` knees, `v2` reproduction residual `3.82e-6 deg`):

| Metric (`n = 24` knees, `deg`) | `Current v2` | `Plane + Straight` | `Untwist + Refit` |
|---|---:|---:|---:|
| Deep-bend (`>= 60 deg`) `T[0,1]` RMS median (IQR) | `1.74` (`1.40-2.87`) | `1.23` (`1.08-1.64`) | **`1.25`** (`1.12-1.67`) |
| Deep-bend (`>= 60 deg`) `T[0,1]` RMS mean (range) | `2.09` (`1.08-3.84`) | `1.34` (`0.85-2.09`) | **`1.41`** (`0.90-2.31`) |
| Held-out walk `T[0,1]` RMS median (IQR) | `2.16` (`1.88-2.44`) | `2.39` (`2.00-2.68`) | **`1.97`** (`1.77-2.43`) |
| Held-out walk `T[0,1]` RMS mean (range) | `2.21` (`1.72-2.97`) | `2.42` (`1.44-4.34`) | **`2.12`** (`1.25-3.68`) |
| Held-out walk `T[1,0]` RMS median | `2.30` | `2.52` | **`2.21`** |
| Observability (`obs_dyn = 1.0` knees) | `0.008-0.999` range | `20/24` at `1.0` | `20/24` at `1.0` |

- **Physically consistent L/R sign:** `12/12` Left knees showed negative deep-bend twist (`-6.62..-11.58 deg`) and `12/12` Right knees positive (`+2.53..+8.60 deg`).
- **Opposite L/R yaw shifts (`Untwist + Refit` vs `v2`):** Left ankle shifted negative on **`11/12`** knees (median `-3.15 deg`, range `-4.77..+1.15`), Left thigh negative on **`11/12`** (median `-1.73 deg`); Right ankle shifted positive on **`10/12`** knees (median `+1.08 deg`, range `-0.35..+3.94`).
- `Plane + Straight` and `Untwist + Refit` agreed within `0.64 deg` median ankle yaw (single knee `> 1.5 deg`: `045455` R at `1.66 deg`).
- Promoted into `leg_evidence.py` (`e864941b...9cc`), Wave 2 (`15` clips, `30` jobs, `129.8 s`) passed `0` flagged, `0` crashes, `0` NaN/Inf, `0` `R11` regressions, Setup-12 proportion shifts `<= 0.08 cm`, `user1` ankle shifts `-3.0 deg` L / `+8.2 deg` R, `user2` `-6.2 deg` L / `-3.0 deg` R.

---

## 5. Decoupled Standalone `10 Hz` Knee Block (`knee_solver.py`) & Microscope Viewer

Patching `leg_evidence.py` alone still left knees split across a `1.06 Hz` effective whole-body Pass 1 and a `50 Hz` mounting stage. To make each knee a true self-contained, testable block, we promoted **`knee_solver.py`** (`56` lines total, `44`-line `solve_knee_offsets_10hz`):

- **Self-contained 2-IMU `10 Hz` solver:** Takes only the thigh and ankle `10 Hz` streams (`svf4`, true `-3 dB` = `3.10 Hz`), solves `u_thigh`, `u_ankle`, and relative yaw `dphi` jointly with uniform weights across all valid clean frames and Cauchy outlier damping (static frames contribute zero automatically because `R'' = 0`).
- **Frozen plug-in to `R8` Pass 1:** `r8_body_legs_solve.py` freezes each knee's internal relative geometry (`u_thigh`, `u_ankle`, `dphi`) and allows the body solver only to rotate the whole leg's room yaw (`phi_TH`). `final.sha` moved to `27d8b7c1...`.
- **Exact synthetic check:** Rigid hinge with `+30 deg` twist recovered `< 1e-10 mm` lever error and `< 1e-11 deg` yaw error.
- **Microscope viewer promoted (`unified_proportions_and_mounting/viewer/`, cache gitignored under `to_delete/`):**
  - `Knee analysis` tab with 2x2 L+R grid, shared scales, dark skeleton panel, Movement/Time colorings, and **4 synchronized scrollable rows**: acceleration parabola, axial twist, out-of-plane (shared limits with twist), and rotatable 3D fitted bend planes (thigh-fixed and ankle-fixed).
  - **`10 Hz | 20 Hz | Full` band switcher** updated to drive **all three** plots together (parabola, axial twist, and out-of-plane - previously only parabola switched). On `042358`, parabola scatter scales cleanly with band (`10 -> 20 -> 100 Hz`: ankle `0.15 -> 0.23 -> 0.65` L / `0.13 -> 0.18 -> 0.64` R; thigh `0.19 -> 0.41 -> 1.59` L / `0.18 -> 0.39 -> 1.62 m/s^2` R).
  - Includes `user1` (`060210`) and `user2` (`235908`) 6-tracker Proportions clips alongside Setup-12 (`225949` kept on previous publish due to the `R10` mismatch noted below).

---

## 6. Verification Summary & Open Items

### Upright Wave 2 Verification (`knee_standalone_v2_20261230/wave2_table.txt`)

Ran uncached across **`14` upright clips** (`12` Setup-12 + `user1` `060210` + `user2` `235908`; `28` jobs, `110.0 s`; lying-only `100657` intentionally excluded per upright scope):

- **Health:** **`14/14 OK/OK`**, **`0` flagged**, **`0` crashes**, **`0` NaN/Inf**, **`0` `R11` regressions** (`e=0,ok -> e=0,ok` on all `14/14`).
- **Exact board-frame lever invariance:** max `|u_board_ks - u_board_final|` = **`1.6e-16` to `6.7e-16 m`** (machine precision across all `14` clips).
- **Lever shifts from `1.06 Hz` -> `3.10 Hz` (`10 Hz` nominal):** thigh levers shortened `~1-3 cm` (`8.3-14.0 -> 7.3-12.3 cm` Setup-12, vector delta `1.1-3.6 cm`); ankle levers `~0.3-2.3 cm` (`34.6-36.5 -> 33.5-36.4 cm` Setup-12).
- **Max relative yaw shift `|dphi|`:** `0.12-2.42 deg` (peak `2.42 deg` on `073402`).
- **Max proportion shifts:** `<= 1.2 cm` across all `14` clips (`005400`: `dLL -1.2 / dFlr +1.0 cm`; `223204`: `-1.0 / +0.9 cm`; `232440`: `-0.6 / +0.6 cm`; `042358`: `dTh +0.0 / dLL +0.1 / dFlr -0.1 cm`; `user1` and `user2`: `0.0 cm` across all 5 metrics).

| Representative Clip | `L |uT|` `B>A` (`cm`) | `L |uA|` `B>A` (`cm`) | `R |uT|` `B>A` (`cm`) | `R |uA|` `B>A` (`cm`) | `Inv` (`m`) | `max|dphi|` (`deg`) | `dLL / dFlr` (`cm`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `042358` (Setup-12) | `13.3>11.9` | `35.5>34.9` | `14.0>12.3` | `35.6>34.6` | `2.9e-16` | `0.69` | `+0.1 / -0.1` |
| `005400` (Setup-12, max prop shift) | `12.2>10.0` | `35.3>35.2` | `12.6>11.2` | `35.9>35.2` | `1.6e-16` | `1.44` | `-1.2 / +1.0` |
| `073402` (Setup-12, max `dphi`) | `11.6>9.8` | `34.9>34.8` | `12.3>9.9` | `34.6>33.9` | `6.7e-16` | `2.42` | `-0.3 / +0.2` |
| `060210` (`user1`) | `11.2>10.2` | `37.6>35.4` | `7.9>6.7` | `34.9>32.9` | `5.7e-16` | `0.42` | `+0.0 / -0.0` |
| `235908` (`user2`) | `4.8>5.6` | `29.8>28.2` | `7.4>6.3` | `30.1>27.7` | `2.6e-16` | `1.06` | `+0.0 / +0.0` |

- **Intra-leg alignment tightened on `042358`:** Standing right-leg yaw relative to body front moved `5.9 / 6.6 deg` -> **`6.4 / 6.1 deg` inward** (thigh-vs-ankle gap tightened to **`0.3 deg`**); left leg moved `4.6 / 3.0 deg` -> **`6.2 / 5.0 deg` inward** (`1.2 deg` gap).

### Honest Open Items

1. **`R12` `4.2 Hz` uncoupled strap polish still un-upgraded:** Intentionally untouched during v4.0 knee promotion. Fits `hip->thigh` and `knee->thigh` independently without rigid bone-length coupling, leaks walking heel-strike shocks (`user2` walk 3D RMSE `0.419-0.427 m/s^2` at `4.2 Hz` vs `0.196-0.221 m/s^2` at `3.5 Hz` - nearly `2x` worse), keeps legacy `w_bal` / diluted loss, and applies the `-0.10 * L_th` vertical clamp. On `user2` (`235908`), this explains both the **`6.4 cm` thigh box display split** (R12 shoves L thigh up `1.7 cm` and R down `2.9 cm` vs `1.8 cm` `R8` symmetry; L `u_ht_c.x - u_ts_p.x = -7.31 cm`, R `u_ts_c.x - u_ts_p.x = +6.05 cm` via common-mode X SVD sensitivity) and the clamped **`u_p.y = -3.684 cm`** on both knees (`~3.7 cm`).
2. **`225949` Auto-Mount `R10` band mismatch:** `R10` still scores `10 Hz`-fitted knee levers at `3.5 Hz`. On `225949`, walking `bout 2` (`15.1-30.7 s`) residual rose `0.55 -> 0.66-0.70 m/s^2`, driving neighbor z-scores past `2.0` (`1.35 -> 2.60` L, `1.17 -> 2.32` R), deleting `bout 2` on both hip-thigh edges and collapsing `HIP` yaw observability. `225949` stays on the previous viewer publish until `R10` matches bands.
3. **Remaining whole-leg `~5-6 deg` inward yaw on `042358`:** Solving the knee hinge tightened intra-leg thigh-vs-ankle alignment (`0.3 deg` R, `1.2 deg` L) without removing the shared `6.4/6.1 deg` R and `6.2/5.0 deg` L inward yaw relative to body front (Setup-12 median is `0.2 deg` R thigh / `1.4 deg` R ankle). That residual sits upstream of the knee (hip / body front / whole-leg yaw).
4. **`user2` (`235908`) quiet-stand gap-cluster discard bars:** Startup packet rates dipped to `30-79 Hz` (`0..23 s`, zero faults, max single native gap `162.32 ms`), yet back-to-back `age > 50 ms` bursts merged into pink `gap_gt_350ms` discard blocks (`1..5 s` `disc%`: `22-54%` across pelvis/legs), corrupting `R5`'s display anchor (`t = 2.98 s`, `R8` anchored cleanly at `55.90 s`). Bridging interior gaps rescued `+49%` frames (`4,733 -> 7,034` L, `4,709 -> 7,034` R) and dropped `3.5 Hz` RMSE (`0.135 -> 0.113` L, `0.129 -> 0.108 m/s^2` R), while leaving `user2` ankles `5.4-6.7 cm` inward (`hipsWidth = 12.5 cm`, slow-bend `R^2 = 0.03-0.10` L, `0.21-0.48` R).
5. **Downstream proportions & parked items still under review:** Setup-12 proportions beyond the knees are not yet signed off. Open upstream items remain queued: wide-stance walking-axis rejection not yet wired into `final_solved_v2` (leaving `10-16 deg` ramp guards in `leg_evidence.py`), Pass 2B `~13.7 cm` lower-leg-vs-floor split + Gate 4 `enforce_floor_zero` span + `user1` floor flag + FTS `u_CH` overwrite, pre-existing `042358` `9.44 s` shared-height viewer notice, parked `10 deg` synthetic yaw-drift tilt test, and the `11/11` `043617` swing-reversal residual.
