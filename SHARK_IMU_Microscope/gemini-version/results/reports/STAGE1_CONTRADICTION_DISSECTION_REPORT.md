# Microscope v2 - Stage 1 Physical Contradiction Dissection Synthesis

- **Stage:** 1 of Microscope v2 (pure raw `.slimebin` physics dissection; zero Auto-Mount outputs, zero `ref_v5` outputs, zero `t=0` HMD anchor, zero production edits, zero `.ref.npz` rebuilds).
- **Locked proportions:** Canonical `nikki` profile (`etalon/user_proportions.json`).
- **Workers (kept parked idle for Stage 2 reuse):**
  - `w1-shin` (`63b31661-223d-4e1b-8518-5755a4740b6e`): 6 recs / 12 shins (`062741`, `011126`, `040657`, `040823`, `074143`, `051622`).
  - `w2-arm` (`ad8a73df-f7cc-4b05-9a1e-5e6a543ea722`): 5 recs / 10 arms (`074143`, `062741`, `011126`, `040657`, `040823`).
  - `w3-closure` (`430e5838-36f5-4375-9d83-f070d35c1bd9`): 6 recs / 11 clean bends (`062741`, `011126`, `074143`, `040657`, `040823`, `072519`).

---

## 0. Two Critical Verified Contracts Discovered in Stage 1

1. **`.slimebin` accel/rotation pairing contract (verified 10/10 arms & 12/12 shins):**
   - `imu_lin_acc` (`getRawAcceleration()`) **MUST** be paired with **`imu_raw_rot`** (plus a single constant `Ry(+psi)` applied to both), **NOT** `imu_adj_rot`.
   - Pairing `imu_lin_acc` with `imu_adj_rot` flips upper-arm `u_ua2el.y` from `-10.2..-18.6 cm` to `+1.0..+12.3 cm` (`1.5 Hz` 3D RMS `0.33-0.58 -> 0.47-0.80 m/s^2`) and blows up shin walking RMS from `0.31-0.35 -> 2.18-2.23 m/s^2`.
2. **`SlimeVR-Server` `hipLength` FK contract correction (verified directly in Kotlin source):**
   - `Bone.kt:14-36,122-164`, `TransformNode.kt:41-63`, `HumanSkeleton.kt:309,2149-2185`: `hipLength = 0.04 m` sits on `hipBone.tailNode.localTransform.translation = (0, -hipLength, 0)` with `localRotation = false`, so it is rotated by **`hipBone` (`R_hp`)**, **NOT** parent `waistBone` (`R_wa`).
   - `microscope_v2_kb_brief.md:98,162` misread `HumanSkeleton.kt:309`. Using erroneous `R_wa` falsely raises BOTH ankles by **`+1.67..+2.07 cm` (med `+1.85 cm`)** on deep bends.
   - Related verified notes: `HumanSkeleton.kt:348-351` parents shoulders to `neckBone` (`R_hmd`), dropping them `5.80-6.61 cm` in gaze-holding deep bends vs `CHEST`-parented shoulders. `CalibMapResiduals.kt:2342-2344` omits `footShift` (`-0.05 m`, i.e., `+0.05 m` `+Z` posterior) in its ankle residual. (Zero production code touched.)

---

## 1. Shins (`w1-shin`) - Planted-vs-Walking-Swing Contradiction

### Verified Quantitative Findings
- **Hardware:** Custom SmolBrain HID `ICM45686`, `magStatus="DISABLED"`, `filterType="none"`. `lowerLegLength = 0.4949 m` is knee-to-FLOOR (ankle joint sits ~7-8 cm up -> ~42 cm knee-to-ankle-joint).
- **12/12-shin contradiction in frame-free raw PCB coords (`p_imu - p_joint` in `[R, U, F]` cm):**
  - **Planted ski bends (ankle pivot):** `L [-5.0..-1.9, +0.4..+5.5, +3.4..+4.2]`, `R [+1.0..+3.6, +4.2..+7.4, +1.6..+4.6]` (matches Nikki's outer-front ankle wear). On `062741` bend 1, `v_sh_U` correlates `+0.87` L / `+0.97` R with `F = +3.8/+2.9 cm`; moving to `F = -8.7/-6.8 cm` inverts the sign.
  - **Walking knee accel (`R^2 = 0.946-0.988`, `0.181-0.279 m/s^2` at 3.5 Hz):** `L [+0.4..+8.0, -35.4..-33.5, -9.5..-6.8]`, `R [-5.7..-1.7, -35.1..-33.4, -8.2..-6.6]`. Both `alpha x r` and `omega x (omega x r)` agree to `3.8-5.3 deg`. Even on **planted bends alone** (`v_th == v_sh`, `u_th` locked to walk), `p_imu - p_knee` lands at `F = -3.1..-8.6 cm` (8/8 legs).
  - **Implied `p_knee - p_ankle` shaft:** length `37.6-43.7 cm` (mean `40.2 cm`), tilted **`+11.9..+20.8 deg F` (`+8.2..+13.5 cm`)** and **`L -4.2..-15.9 deg / R +4.8..+12.2 deg R` (`-/+ 2.7..9.9 cm`)** on 12/12 shins. Same pipeline on `p_hip - p_knee` stays nearly upright (`R +/-0.3..+/-2.6 deg`, `F +1.9..+5.9 deg`, len `35.6-40.7 cm`).
- **Ruled-out pipeline causes:**
  - Packet async / ZOH during motion: `0/~3000` repeats (`1` in `040657 L`) -> **0 cm**.
  - Internal `rot`-vs-`lin_acc` lag `tau_int`: best `0..+4 ms` on 12/12 (`~1.0-1.6 cm/10 ms`, would need ~120 ms) -> **`< 0.6 cm`**.
  - Inter-tracker shin-vs-thigh lag `tau_rel`: best `-8..+4 ms` (`< 3%` RMS gain) -> **`< 0.5 cm`**.
  - Filter cutoff (`10 / 6 / 4.2 / 3.5 / 1.5 Hz` linear zero-phase before `d2`): all keep `F = -5.0..-9.7 cm`, `L.R > 0`, `R.R < 0` (unfiltered `raw` `d2` fails ZOH noise `R^2 = 0.01`) -> **`< 1-2 cm`**.
  - Full `SO(3)` tilt (`0.59-2.12 deg`, RMS gain `0.001 m/s^2`), thigh-side leak (`u_th` locked keeps `F = -7.3..-10.5 cm`), and accel scale (`0.9-1.1` shifts `F` by `0.7 cm`) -> **`< 1-2 cm`**.
- **Real partial effects found:**
  - `bend` vs `walk` turnout (`L +3.1..+8.6 deg`, `R -3.4..-9.4 deg`): `~0.5-1.0 cm`.
  - **`FWD` vs `BWD` walking swing coupling:** `F` is invariant (`-8.4 vs -8.5 cm`), while `R` shifts outward in `FWD` and inward in `BWD` by **`3-11 cm`** on 8/8 legs (`062741 L: -1.0 vs +10.3 cm`) via `null6` lateral coupling (`J[0,0] = 0.58-0.74`).
  - **`R_SH` asymmetry (verified spectral signature):** broadband `3-6 Hz` angular velocity jitter during calm deep ski holds is **`2.0-5.6x` `L_SH`** on 6/6 recs (`074143 1.41->7.84`, `011126 2.09->6.64`, `062741 3.45->6.98 dps`). Walking `R_SH` RMS is actually *lower* than `L_SH`. `L` shaft is `1.6-4.7 cm` shorter than `R` on 6/6 recs.
- **Single-mount verdict:**
  - Vertical shaft (`42 / 49.5 cm`): **NO** (walk RMS `+13..+71%`, bend vel RMS `+53..+116%`, drags tracker behind `F = -3.7..-6.7 cm` and inward).
  - Fixed outer-ankle + tilted shaft (`dF ~ +11 cm`, `dR ~ -/+ 3..6 cm`, `L_U ~ 39 cm`): **YES mathematically** (keeps bend optimal, drops walk RMS `0.45-0.76 -> 0.18-0.34 m/s^2`), **but physically unresolved**.
  - On `062741` swing (`16.98 s` R / `17.77 s` L), vertical outer-ankle misses thigh `a_knee_y` by `2.25-2.71 m/s^2` at swing reversal (`17.08-17.13 / 17.88-17.98 s`); free shin tracks tightly.
- **Open hypothesis (cannot be resolved from recordings alone):** Combined with `p_hip - p_knee` (`+2..+6 deg F`), the `+12..+21 deg F` shaft implies `9.1-15.7 deg` calm-stand knee hyperextension if treated as a literal vertical-stand bone line. Because the **same** `ICM45686` hardware on upper arms (`w2-arm`) shows NO `+16 deg` pitch error (10/10 land cleanly back/outside), either there is a lower-leg-specific geometric/kinematic effect (effective pivot offset + bowed knee + walking knee instant center + posture) or a subtle `lower_leg` firmware/fusion dynamic term. A 5-second bench rigid-pendulum test on one `ICM45686` shin tracker cleanly separates hardware/fusion from anatomy.

---

## 2. Arms (`w2-arm`) - Full-Chain & Elbow-Camera Contradiction

### Verified Quantitative Findings
- **All 10/10 upper-arm trackers** (paired `imu_lin_acc` + `imu_raw_rot` + `Ry(psi)`) hit `r_xz = 0.925-0.973` at `1.5 Hz` and sit in the **back/outside quadrant** (`back = +3.3..+9.1 cm`, `outward = -1.8..+5.8 cm`, `U = +8.8..+18.2 cm`), matching Nikki's ground truth.
- **Quantitative root cause of off-center / diagonal GoPro elbow-camera lines:**
  1. **Tangential arc geometry (dominant on constant-flex `~90 deg` sweeps):** fixed `flex ~ 88-108 deg` + humeral twist (`17-67 deg`) sweeps a `~30-34 cm` circular arc around `(0,0)`, so PCA misses `(0,0)` by `R` (`074143 L pocket_90deg` `d0 = 33.7 cm`, `040823 R arm_sweeps_w` `d0 = 30.6 cm`). True flexion collapses straight to `(0,0)` (`074143 L/R bend_all`: `1.2 / 0.1 cm`; `062741 L bend_1`: `0.7 cm`; `040823 L/R arm_curls_w`: `2.0 / 3.3 cm`).
  2. **Forward clavicle slide / offset (`+8..+22 cm` parallel shift):** forward `chest -> sh -> el` misses `p_el_ctrl` (`074143 L bend_all`: `13.2 -> 1.2 cm`; `040823 R walk_fast`: `29.1 -> 6.7 cm`). Dynamic shoulder slide correlates strongly with arm elevation (`r = +0.60..+0.76` up on `062741`/`074143 R`, `+0.61..+0.70` fwd on `074143`, RMS `6.8-14.8 cm`).
  3. **Natural humeral azimuth vs chest:** fixed `UA-bone` beats twist-removed chest frame on `7/10` arms (`4.32-7.30` vs `5.45-12.10 deg` out-of-plane RMS); HMD-aligned stand yaw leaves `~18-32 deg` diagonal hinge tilt (`L ~ +28..+32`, `R ~ -18..-20 deg`).
  4. **Prior `d_eff = 41.94 cm`** is `+3..+8 cm` longer than fitted `33.6-38.7 cm` (`+0.19..+0.41 m/s^2` RMS cost).
  5. **`1.5 Hz` linear-vector chord shortening:** shrinks rotating lever `1.8-6.0 cm` on fast curls (`040823 R arm_curls_w` `d0` `15.6 -> 37.8 cm`).
  6. **`tau` ruled out as line-offset cause:** shifts `d0` by only `0.07-1.09 cm`.
- **Optical velocity-guard false positives & filter ablation:**
  - `062741` `25.15-27.33 s`: **5/5** recording-wide `v > 4.5 m/s` frames are benign Quest optical batch-quantization (all 3 optical devices jump `2.4-3.0x` together at `26.5112 s` and `26.7585 s`; lin-interp dev `0.98-1.26 cm`).
  - `074143` `25.17-26.14 s`: `1` frame (`f=4109`, `25.2803 s`, `vL = 4.71 m/s`, `age = 0.03 ms`) is continuous monotonic onset accel (dev `0.81 cm`).
  - **Filter ablation (mean L/R 3D RMS):** `raw` 200 Hz `36.9-83.9 m/s^2` (`r_xz = -0.02..+0.06`), `6.0 Hz` `1.42-2.39`, `3.5 Hz` `0.74-1.26`, `1.5 Hz` Butter == `zpSVF4` (`0.33-0.58`, `r_xz = 0.925-0.973`), buggy `proj(LP(R))` **2-2.5x worse** (`0.54-1.12`).
- **Timing sweep (`tau`, `optical_aligned(t) = optical_raw(t + tau)`):**
  - `062741 / 011126 / 040657 / 040823`: near zero (`CH-HMD -6..0 ms`, arms `0..+12 ms`).
  - **`074143` has real optical lead:** `CH-HMD -44 ms (1.5 Hz) / -50 ms (3.5 Hz, RMS -38%)`, `L_UA -22 ms`, `R_UA -32 ms`.
- **Single-mount verdict:** **YES.** One fixed `(psi, u_ua2el, u_ctrl2el)` per recording gives `r_xz = 0.89-0.98` across active walk, sweeps, and curls (`0.12-0.43 m/s^2` quiet bends). **Frozen transfer `040657 -> 040823`:** L `dpsi = +0.02 deg` (`r_xz = 0.962` vs `0.973` self), R `dpsi = +1.80 deg` (`r_xz = 0.953` vs `0.964` self).
- **Open for Stage 2:** Cross-day `d_eff` (`33.6-38.7 cm`) grip variation and `040823 R bend_3` residual twist/skin lag (`tw_sp = 43 deg`).

---

## 3. Legs, Torso, Neck & Shoulders (`w3-closure`)

### Verified Quantitative Findings
- **Recording integrity:** `max |geo_raw - geo_adj| = 0.038-1.137 deg` across all 9 trackers x 6 files (zero hidden resets).
- **Exact cm decomposition of repeatable L-vs-R leg bend lift (11/11 clean bends, 3 days):**
  - Total raw `dy_ank (L - R)` = **`+2.65..+5.28 cm` (med `+4.17 cm`)**, Left higher on 11/11 bends:
    - **Thigh flexion (L-R, mount-invariant):** **`+2.17..+3.70 cm` (med `+3.41 cm`, ~82%)** (`L_TH` tilts `+3.3..+5.7 deg` deeper than `R_TH`).
    - **Shin flexion (L-R, mount-invariant):** **`+0.35..+1.21 cm` (med `+0.83 cm`, ~18%)** (`L_SH` tilts `+1.0..+3.6 deg` deeper than `R_SH`).
    - `footShift = -0.05` L-R diff: `+0.08..+0.29 cm` (med `+0.19 cm`).
    - Raw `R_hp` pelvis roll: `-0.30..+0.52 cm` (med `+0.07 cm`).
  - **Scaling proof:** `d_phi_TH` grows monotonically with bend depth (`0.6-1.6 deg` at `10 deg` -> `3.7-5.8 deg` at `65-70 deg`; `d_phi_SH` `-0.5..+1.4 -> +1.4..+3.2 deg`), zero hysteresis (`0.2-0.8 deg` descent vs ascent), identical under `pre_ref` and `post_ref` stand gravity. Walking stance `ank_y p05` L vs R agrees to `0.09-0.80 cm` (med `0.22 cm`).
  - **Vertical closure vs `HMD y-drop`:** Right FK chain matches `HMD y-drop` to **`-1.66..+0.01 cm` (med `-0.25 cm`)**; Left overshoots **`+2.50..+4.26 cm` (med `+3.76 cm`)**. `011126 ADJ` appeared smaller only because `ADJ` baked a `2.03 deg` static L/R stand pitch offset (`-0.23 vs -2.26 deg`).
  - `footShift = -0.05 m` raises **both** ankles `+1.80..+2.25 cm` at ~24 deg bend vs `0.00 m`. Erroneous `R_wa` parent raises **both** ankles another `+1.67..+2.07 cm` (med `+1.85 cm`).
- **Bilateral knees & 3D swing-twist:** Zero mermaid crossing (deep-bend knee width `27.4-32.9 cm`, ankle width `29.6-38.1 cm > hipsWidth 25.74 cm`). Left knee sits **`+1.0..+2.3 cm` forward** of Right on 11/11 bends (matches `49.49*(sin25 - sin22.8) = +1.74 cm` from `L_SH` tilt). Floor-projected yaw IQR blows up **`1.98-3.93x` on `CHEST`** and up to **`5.63x` on `L_TH`** (`072519`) at ~65-72 deg pitch, matching `sec(phi)`.
- **Hinged neck-on-chest mechanics:** Gaze slope `d(HMD_pitch)/d(CHEST_pitch) = -0.024..+0.173` (83-100% horizontal gaze-holding). `headShift` sweep minimizes `a_ch` vs `a_nck` RMS at canon `12.65 cm` on 4/6 captures. Including the chest-to-neck lever `L*d2(y_ch)` (`L = 19..37.9 cm`) jumps bend correlation `0.39-0.78 -> 0.85-0.96` and collapses `bend-walk` yaw gap `-4.8..-19.4 -> 0.4-4.9 deg`.
- **`072519`:** Clean `Bend 1` (`4.22-8.60 s`, `dy = +4.17 cm`) vs asymmetric diagonal reach (`15.10-17.40 s`, max chest tilt `94.26 deg`, roll `-19.84 deg`, hand `dy -19.8..+45.3 cm`, shin `a_y` RMS `L 1.234 / R 2.207 m/s^2`); optical jump confirmed at `21.3666 s` (`fr 3503`).
- **Rightward shoulder-to-shoulder cue (`+ = RIGHT`):** `CH_L19` sits `-1.0..-4.3 deg` LEFT of HMD (5/6 bends); hand line sits **`+0.7..+3.6 deg` RIGHT of `CH_L19`** (5/6 bends, 4/6 stand). Hand midpoint shifts **`+0.44..+2.34 cm` RIGHT** (6/6 bends) and **Left hand sits `-0.42..-3.20 cm` lower on 18/18 conditions** (stand, bend, walk).
- **Hypothesis (connecting Left leg + Left hand!):** Verified that ~4.2 cm L-vs-R bend asymmetry is real mount-invariant `L_TH + L_SH` deeper tilt with `~0 deg` raw `HIP` roll, paired with `+1.0..+2.3 cm` forward Left knee and `-0.4..-3.2 cm` lower Left hand across 18/18 conditions. Likely genuine asymmetric posture/squat mechanics (left-side loading / subtle heel unweighting / soft-tissue shift below `HIP` tracker) rather than mounting error.

---

## 4. Recommended Unified Single-Mount Model for Stage 2 (All 17 + 1 Recordings)

1. **Mandatory raw contracts (non-negotiable):**
   - Pair `imu_lin_acc` strictly with `imu_raw_rot` + constant `Ry(+psi)`.
   - Use exact `HumanSkeleton.kt` FK (`hipLength = 0.04 m` rotated by **`hipBone` `R_hp`**, NOT `R_wa`; `footShift = -0.05 m` posterior; shoulders parented to `neckBone` or explicitly report clavicle-relative vs `neckBone`-parented).
   - Filter linearly (zero-phase Butterworth/SVF) **before** `d2/dt2` (NEVER `proj(LP(R))` before `d2`).
   - Replace the old `4.5 m/s` + `1.15 s` dilation optical guard with a narrow single-frame spike detector (3-device batch-quantization vs isolated optical jump like `072519` `fr 3503`).
   - Allow per-recording **reported/diagnostic** `tau` check (do NOT auto-enable live `tau`, but flag optical lead recordings like `074143` `-44..-50 ms` `CH-HMD` / `-22..-32 ms` arms explicitly).
   - Always use **3D swing-twist** (never floor-projected azimuth at deep pitch) and **chest-to-neck lever** (`L = 19..37.9 cm`) when comparing `CHEST` to `HMD`.
2. **Per-chain single static mount + offset solver:**
   - **Arms:** Solve one static `(psi, u_ua2el, u_ctrl2el)` per recording at `1.5 Hz` linear `zp` (fitting `d_eff`, not hardcoding `41.94 cm`); use GoPro elbow camera centered at **reverse controller elbow** (`ctrl -> el`) to avoid masking true arm calibration with clavicle elevation/protraction (`r = +0.68..+0.77`, `8-15 cm`).
   - **Torso / Head:** One static `psi_ch` using `HMD -> neck -> chest` lever-compensated accel + separate `psi_hp`, `psi_wa` with locked canonical `nikki` proportions.
   - **Legs (explicitly dual-reported until `+11 cm F` is settled):** Fit ONE fixed outer-ankle shin offset + mounting across bends and walk, AND report side-by-side: (a) constrained vertical shaft (`42 cm`) residual penalty, vs (b) unconstrained/tilted-shaft residual + implied `dF`, `dR` and calm-stand knee angle. Explicitly flag the `FWD`/`BWD` lateral coupling (`3-11 cm` R swing), `R_SH` `3-6 Hz` calm-bend jitter (`2.0-5.6x`), and real ~4.2 cm L-vs-R mount-invariant squat tilt asymmetry (`R` matches `HMD y-drop` to `-0.25 cm`).
3. **Quarantine / special flags for Stage 2:** Mask `051622` `t = 23.0771 s` mechanical spike, `072519` `21.3666 s` jump & separate `Bend 1` from `15.10-17.40 s` diagonal reach, flag `074143` optical lead, and keep `040657 -> 040823` frozen-mount transfer as a benchmark.
4. **Irreducible physical limits to report honestly:** Clavicle slide (`6.8-14.8 cm` RMS), `R_SH` `3-6 Hz` calm-bend tremor, genuine L-vs-R squat/posture asymmetry (`~4.2 cm` leg, `~2 cm` lower Left hand), cross-day `d_eff` variation (`33.6-38.7 cm`), and the unresolved `+10..+13 cm F` shin offset (recommend optional 5-s bench rigid-pendulum test on one `ICM45686` tracker).

---

## 5. Artifacts Index (All PNGs Visually Inspected)

- **`w1_shin/`**: `w1_shin_report.md`, `w1_shin_results.json`, `shin_pcb_and_timing_sweep.png`, `shin_swing_vs_bend_accel_overlay.png`, `shin_position_body_map.png`
- **`w2_arm/`**: `w2_arm_report.md`, `w2_arm_results.json`, `arm_elbow_camera_dissection.png`, `arm_raw_vs_filtered_and_tau.png`, `arm_bidirectional_chain_closure.png`
- **`w3_closure/`**: `w3_closure_report.md`, `step{1,2,3,4}_*.json`, `closure_lr_leg_asymmetry_breakdown.png`, `closure_bilateral_knees_and_twist3d.png`, `closure_neck_chest_and_shoulders.png`

*(Minor cosmetic note from visual review: two `d0` text boxes in `arm_elbow_camera_dissection.png` graze data points; all other panels and labels are clean and overlap-free.)*
