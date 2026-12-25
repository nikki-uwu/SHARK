# SHARK IMU Mounting & Proportions Microscope Handbook

- **Version:** Microscope v2 - Gemini Standalone Edition (2026-12-22)
- **Locked body profile:** Canonical `nikki` (`etalon/user_proportions.json`, full height `1.7139 m`, `9T_with_controllers`, `Quest_Pro`)
- **Corpus covered:** All `17` canonical `autocalib_mounting_*` recordings + paired `rec_2026-12-14_040823` (`18` total files, zero dropped frames, zero resets)
- **Auto-Mount comparison binary:** `SlimeVR-Server/dist/slimevr.jar` (commit `82cbc6d84`, SHA-256 `D2CB041691A367613224CE88646A18D27FD5E33FE9F124DF47543E2514BB44B6`)
- **Scope:** Pure offline raw-signal diagnostic procedure. Zero production edits, zero `.ref.npz` rebuilds, zero Auto-Mount priors inside the independent physics dissection.

---

## Table of Contents

- [0. Chronological Story of How We Got Here](#0-chronological-story-of-how-we-got-here)
- [1. Plain-English Executive Summary (Start Here)](#1-plain-english-executive-summary-start-here)
  - [Nikki's Physical Notes (Confirmed Observations)](#nikkis-physical-notes-confirmed-observations)
  - [Three Final Reconsiderations (Scope and Caveats)](#three-final-reconsiderations-scope-and-caveats)
- [2. Visual Diagnostics (All 5 Final Figures Visually Verified)](#2-visual-diagnostics-all-5-final-figures-visually-verified)
- [3. Verified Data & Skeleton Contracts (Non-Negotiable)](#3-verified-data--skeleton-contracts-non-negotiable)
- [3A. Hardcoded Values & Assumptions Table](#3a-hardcoded-values--assumptions-table)
- [4. Step-by-Step Repeatable Microscope Procedure](#4-step-by-step-repeatable-microscope-procedure)
- [4A. Cross-Angle Diagnostic Checks ("Look This Way / Look Another Way")](#4a-cross-angle-diagnostic-checks-look-this-way--look-another-way)
- [5. Complete 17 + 1 Per-Recording Tables (Microscope v2)](#5-complete-17--1-per-recording-tables-microscope-v2)
  - [5.1 Lower Body, 3-Model Shin Comparison & Asymmetry (All 18 Files)](#51-lower-body-3-model-shin-comparison--asymmetry-all-18-files)
  - [5.2 Upper Body, Arms, Optical Lead `tau` & Shoulder Asymmetry (All 18 Files)](#52-upper-body-arms-optical-lead-tau--shoulder-asymmetry-all-18-files)
  - [5.3 Component-Wise Confidence Budgets & Evidence Tags](#53-component-wise-confidence-budgets--evidence-tags)
- [6. Independent Auto-Mount Comparison (`dist/slimevr.jar` @ `82cbc6d84`)](#6-independent-auto-mount-comparison-distslimevrjar--82cbc6d84)
  - [6.1 Corpus Summary Across 17 Primary Captures](#61-corpus-summary-across-17-primary-captures)
  - [6.2 Per-Recording Heading & Full-Movement Comparison (All 18 Files)](#62-per-recording-heading--full-movement-comparison-all-18-files)
  - [6.3 Spotlight Synthesis](#63-spotlight-synthesis)
- [7. Proven Traps & NO-GO List](#7-proven-traps--no-go-list)
- [7A. Complete Experiment & Failed-Test Ledger](#7a-complete-experiment--failed-test-ledger)
  - [7A.1 Full Experiment & Verification Ledger](#7a1-full-experiment--verification-ledger)
  - [7A.2 Verified Reconciliation Checks A, B, and C](#7a2-verified-reconciliation-checks-a-b-and-c)
  - [7A.3 Provenance Note on Raw Chat Log Search](#7a3-provenance-note-on-raw-chat-log-search)
- [7B. Nikki's Design & Backlog Questions (Plain-English Answers)](#7b-nikkis-design--backlog-questions-plain-english-answers)
- [8. Appendix: Optional Future Experiments & Backlog (Non-Blocking)](#8-appendix-optional-future-experiments--backlog-non-blocking)
- [9. Reproducible Artifacts Index](#9-reproducible-artifacts-index)

---

## 0. Chronological Story of How We Got Here

This standalone edition is the end of a step-by-step physics investigation. Each stage corrected an earlier guess before moving to the next:

1. **Initial placement check (single static mount per recording):** We started by asking whether trackers slip or "converge" during walking. Sliding `4 s` windows and the blind paired transfer (`12-14_040657` frozen onto `12-14_040823` taken `30.4 s` later) showed that one static mounting rotation and one static 3D offset per tracker explains the whole capture.
2. **The shin contradiction (outside-ankle vs inside-knee):** Early plots placed the shin tracker on the **outside-front of the ankle** during planted ski bends, yet seemingly **inside the knee line** during walking swing. Checking timing repeats, internal lags, filter cutoffs, thigh-side leak, and accel scale ruled out software/timing bugs (`< 0.5-2 cm` each).
3. **Bowed legs + `footShift` + backward-ankle reconciliation:** Plotting both joints in true equal-aspect proportions resolved the apparent contradiction. Nikki's confirmed bowed legs (`genu varum`) place the knee outward of the ankle, so one tracker strapped on the outside-front of the ankle naturally sits medial (inside) of the vertical line dropped from the knee. Sagittally, SlimeVR's canonical `footShift = -5 cm` (`+5 cm` posterior ankle pivot) accounts for roughly half of the walking knee-over-ankle forward offset (`+9..+11 cm`) and sharply cuts both walking and bend residuals; the remaining **`+5.0 cm` median** (`+2.4..+8.4 cm`) stays explicitly flagged as `Unresolved`.
4. **Non-negotiable data & skeleton contract catches:** Dissection exposed two critical traps that silently corrupt offline physics checks: (a) `imu_lin_acc` MUST pair with **`imu_raw_rot` + one `Ry(+psi)`**, never `imu_adj_rot`, and (b) `hipLength = 0.04 m` is rotated by **`hipBone` (`R_hp`)**, never `waistBone` (`R_wa`). Filtering quaternions before differentiating (`proj(LP(R))`) was likewise flagged as a `2.0-2.5x` error trap.
5. **Arm GoPro elbow camera & fast curls:** Putting a twist-compensated camera at the elbow looking down the upper arm showed why early forward views looked "broken": circular tangential sweeps around `~90 deg`, `8-15 cm` shoulder/clavicle slide, natural humeral rotation, an over-long `41.94 cm` grip prior (vs fitted `~37 cm`), and `1.5 Hz` chord shortening on fast curls (`062741` `25.15-27.33 s`, mixed with walking and turning). Reversing to `ctrl -> el` collapsed clean elbow bends to `(0, 0)`.
6. **Locked-proportion `18/18` corpus & L-vs-R asymmetry:** Locking canonical `nikki` proportions across all `17` primary captures plus paired `040823` confirmed consistent left-deeper ski bends on **`18/18`** files (`L - R` thigh tilt med `+4.55 deg`, shin tilt `+2.05 deg`, ankle lift `+3.93 cm`, hand height `-1.8..-5.0 cm`) alongside right-shin calm-bend `3-6 Hz` jitter (`2.65x` `R/L`, `17/18 > 1x`).
7. **Independent Auto-Mount comparison (`dist/slimevr.jar` @ `82cbc6d84`):** Only after locking Microscope results did we run Auto-Mount independently with the same locked `nikki` proportions. All `7` torso/leg trackers match within **`2.3-4.0 deg`** full 3D `SO(3)` median, knee-to-shin offsets match within **`2.00 / 1.85 cm`**, and Auto-Mount lands rightward of the calm-stand HMD anchor on `11/17` primary captures (med `+1.705 deg`, peaking at `+5.566 deg` on `072519`'s diagonal reach).
8. **What remains open (optional, non-blocking):** An optional 5-second rigid-pendulum bench check on one `ICM45686` shin tracker plus a stationary-ankle multi-direction bend/ruler capture (Section 8, `O1`-`O3`) would fully settle whether the remaining `+5.0 cm` forward shin offset beyond `footShift` is pure stance/pivot biomechanics or hides any subtle dynamic sensor term.

---

## 1. Plain-English Executive Summary (Start Here)

This handbook gives one reproducible, physically honest way to tell where each IMU tracker actually sits on the body, how it is rotated relative to the bone, and how tightly the entire recording agrees - from the first standing moment through every squat/ski bend, turn, arm sweep, and walking stride.

### Direct Answers to Nikki's Core Questions

1. **Do trackers move or 'converge' while walking? No.**
   One single static mounting rotation and one static 3D offset per tracker per recording explains the entire capture. Sliding 4-second windows across every file show zero systematic drift (`WAIST-HIP` median forward-minus-backward change `-0.2 deg`, knees `-0.3..-0.4 deg`, hips `-0.3..-0.8 deg`). On the blind paired transfer (`12-14_040657` frozen onto `12-14_040823` taken `30.4 s` later), all five lower-body joints match self-fit within `0.8%-8.0%`, chest heading matches to `+1.55 deg`, and upper arms match to `+0.11 deg` (L) / `+1.73 deg` (R).

2. **Why did shins look 'inside' the knee in walking while sitting 'outside-front' of the ankle in bends? Bowed legs plus a forward knee offset - NOT a teleporting tracker.**
   - **Side-to-side (frontal plane):** Nikki's legs are bowed (`genu varum`). Across all `18/18` files, the knee sits outward of the ankle (`L` median `-7.0 cm`, `R` median `+6.9 cm`; total bowed width median `+12.9 cm`, positive on `18/18`; **exact cm tempered by `3-11 cm` `FWD/BWD` lateral coupling**, see Reconsideration 1). One physical tracker strapped on the **outside-front of the ankle** (`L` median `(-3.3, +1.4, +3.0) cm`, `R` median `(+2.4, +5.6, +2.2) cm`) therefore automatically sits **medial (inside) of the vertical line dropped down from the knee** (`L (+3.4, -34.3, -8.0) cm`, `R (-3.7, -34.4, -6.9) cm`).
   - **Front-to-back (sagittal plane):** Relative to the ankle, the walking knee sits forward (`L` median `+10.8 cm`, `R` median `+9.1 cm`). Placing ankle at `(0, 0)`, knee at `(+10, 38)`, and hip at `(+13, 76)` puts the knee `+4.2 cm` (L) / `+3.4 cm` (R) **in front of the ankle-hip line** - corresponding to **`12.6` / `10.1 deg` of natural standing flexion**. SlimeVR's own `footShift = -5 cm` (`+5 cm` anterior knee-over-ankle) explains roughly **half** of that forward offset and cuts both walking error (`0.271 -> 0.249 m/s^2`) and bend velocity error (`1.50 -> 1.16 cm/s` all 36 shins; `1.55 -> 1.19 cm/s` on 35 clean shins, matching Fig 2). The remaining **`+5.0 cm` median (`+2.4..+8.4 cm`)** beyond `footShift` is cleanly flagged as **Unresolved** (relaxed stance, heel-ward effective pivot during flat-sole bends, walking knee instant-center shift, or an optional 5-second bench pendulum check on one `ICM45686` tracker to rule out any hidden driver term).
   - **Ruled out definitively:** packet timing mismatch (`0 cm`), internal rotation-vs-accel lag (`0..+4 ms`, `< 0.6 cm`), shin-vs-thigh lag (`-8..+4 ms`, `< 0.5 cm`), filter cutoff (`< 1-2 cm`), thigh-side leak (`< 1-2 cm`), and accelerometer scale (`0.7 cm`).

3. **Why is it always the right knee/shin showing larger spread?**
   Two separate real effects: (a) during calm deep ski holds, the right shin carries **`2.65x` higher `3-6 Hz` rotational jitter** than the left shin (`17/18` files `> 1x`, peak `6.73x` on `072519`), while during walking the right shin error is actually slightly *lower* than the left; and (b) across all `18/18` captures, the **left** leg bends deeper (`L - R` thigh tilt median `+4.6 deg`, shin tilt `+2.0 deg`, ankle height difference `+3.9 cm`), with the **right** leg matching measured headset drop to **`-0.25 cm` median** (`L` overshoots `+3.76 cm`).

4. **Why did the arm elbow-camera show off-center vertical or diagonal lines ('broken arm')?**
   Not skin lag in I-pose, and not a bad strap. Five concrete causes were isolated quantitatively:
   1. **Circular tangential sweep:** Holding the elbow near `~90 deg` and twisting the upper arm traces a `30-34 cm` circle around the elbow; fitting a straight line to that arc misses the pivot by the radius (`d0 = 30-36 cm`). Pure elbow bending collapses straight to `(0, 0)` (`0.1-3.3 cm`).
   2. **Forward shoulder chain (`neckBone` parent + clavicle motion):** Forward `chest -> shoulder -> elbow` mixes `neckBone`-parented shoulder offset (`HumanSkeleton.kt:348-351`), `8-15 cm` of real shoulder elevation/protraction (`r = +0.60..+0.77` with arm raise), and grip geometry, shifting the line by `8-22 cm`. Measuring from the **controller backward to the elbow** (`ctrl -> el`) avoids the shoulder chain.
   3. **Natural humeral rotation (~18-32 deg):** Using headset stand facing as 'arm front' tilts the natural bending plane slightly diagonal.
   4. **Too-long prior controller-to-elbow grip length:** The old `41.94 cm` fallback was `3-8 cm` longer than fitted `33.2-41.2 cm` (median `37.2` / `37.0 cm`).
   5. **Smooth low-frequency chord shortening:** On very fast curls, heavy smoothing pulls a curved arc inward by `1.8-6.0 cm`.
   Across all `18/18` files, recovered upper-arm trackers sit on the **back/outside** of the arm (`L_UA` back `+5.2 cm` on `18/18`, out `+2.4 cm`; `R_UA` back `+3.6 cm` on `17/18`, out `+2.9 cm`), matching Nikki's ground truth.

5. **Why did raw vs smoothed plots differ, and what about optical time delay?**
   Unfiltered 200 Hz second-differentiation of optical controller positions contains `37-84 m/s^2` of quantization noise, so a **linear zero-phase low-pass filter (smooth slow-motion band around `1.5 Hz` for arms to reject wrist wobble; `3.5 Hz` for legs to keep walking stride crisp) applied strictly BEFORE differentiating** is required (filtering a rotation quaternion and re-normalizing before differentiating doubles error!). Across the 18 captures, optical-vs-IMU timing is **bimodal**: `10/18` show a real `-22..-50 ms` headset/optical lead (`CH-HMD` at `3.5 Hz`, including `074143` at `-50 ms` and `072519` at `-34 ms`), while `8/18` sit near zero (`-6..+4 ms`, including `011126`, `062741`, `040657`, `040823`). Also, `63` of `77` fast-velocity (`> 4.5 m/s`) optical frames across all 18 files are harmless 3-device Quest batch-quantization ticks (only `2` frames are true isolated optical jumps: both `072519` frame `3503`, `t = 21.3666 s`).

6. **Who wins: Microscope or Auto-Mount (`dist/slimevr.jar` @ `82cbc6d84`)?**
   **They agree astonishingly closely on the real body!** Across all `17` primary captures, full 3D local mounting rotation agrees to **`2.3-4.0 deg` median** on all 7 torso/leg trackers (`HIP 2.75`, `WAIST 2.40`, `CHEST 2.30`, `L_TH 2.92`, `R_TH 3.17`, `L_SH 3.35`, `R_SH 4.03 deg`), and local knee-to-shin offsets agree to **`2.00 cm` (L) / `1.85 cm` (R)**. Upper-arm elbow offsets agree to **`4.41 cm` (L) / `4.60 cm` (R)**, with modest tilt differences (`L_UA` scalar tilt med `+2.14 deg`, 3D `up_axis_diff` `4.30 deg`; `R_UA` scalar tilt med `+4.69 deg`, 3D `up_axis_diff` `7.15 deg`); the larger `33-39 deg` axial upper-arm yaw difference reflects hanging I-pose carrying-angle definition versus body-side reference. Auto-Mount tilts `11/17` captures slightly **rightward** of headset calm-stand anchor (median `+1.705 deg`, range `-2.038..+5.566 deg`, peaking at `072519` `+5.566 deg` during its asymmetric diagonal reach). Meanwhile, independent raw cues show the chest slightly **left** of headset while the **left hand sits `-1.8..-5.0 cm` lower on `18/18` bends**, matching the real left-side bend asymmetry (`L_TH +4.6 deg`, `L_SH +2.0 deg`). **Microscope wins** on diagnosing *why* something moved (explicit single-tracker residual isolation, bowed-leg/flexion transparency, timing-lead detection, and quarantine of spikes/reaches); **Auto-Mount wins** on fast automated 9-tracker live estimation (all `18/18` solve in `~3.5 s` each with `9/9` trackers).
   - **Quick clarifications on earlier puzzles (`R2.2`, `R2.3`, `R2.6`, `R2.9`, `R2.10`):**
     - *Turnout, turns & crossed ("mermaid") legs:* Natural outward foot turnout adds only `0.5-1.0 cm` to shin offset, and all `11/11` deep bends show zero crossed legs (`knee` width `27.4-32.9 cm`, `ankle` width `29.6-38.1 cm > hipsWidth 25.74 cm`); apparent deep-bend crossing came from floor-projected yaw blow-up or heading error, not physical leg crossing.
     - *Why bending-only looked ambiguous vs walking:* Planted bends lock the ankle pivot cleanly (`v_sh_U` proves outer-front ankle) and measure tilt/depth asymmetry, while walking swing adds high-acceleration tangential/centripetal knee excitation; combining both with locked proportions resolves both ends of the bone without letting segment lengths drift.
     - *Hip bend vs 3D twist & bilateral knees:* Using 3D swing-twist (never floor-projected azimuth) prevents deep hip pitch from inventing fake yaw twist; across `11/11` clean bends the left knee sits `+1.0..+2.3 cm` further forward than the right, matching the deeper left shin tilt (`+2.0 deg`).
     - *Torso height compression (`5-10 cm`) & S-curve limit:* Combining erroneous `waistBone` hip rotation (`+1.85 cm`), omitted `footShift` (`+1.80..+2.25 cm`), and `neckBone`-parented shoulders (`-5.80..-6.61 cm` in gaze bends) accounts for most apparent `5-10 cm` height shifts; individual spine S-curve distribution across `CHEST`/`WAIST`/`HIP` remains weakly identifiable (3-DOF spine wall).
     - *Why Stock zero-offset looked falsely competitive:* A zero-offset Stock model can appear competitive on short-clip foot-drift metrics without testing local tracker offsets, local mounting tilts, or multi-movement drift recovery.

### Nikki's Physical Notes (Confirmed Observations)

- **Bowed legs (`genu varum`):** Confirmed physically by Nikki. Consistent with Microscope recovering `dR_L` median `-7.02 cm` (`18/18 < 0`), `dR_R` median `+6.94 cm` (`18/18 > 0`), and positive knee-minus-ankle bow width on `18/18` captures (median `+12.92 cm`, range `+6.91..+24.09 cm`).
- **Right-shin `3-6 Hz` calm-bend jitter (`2.65x` `R/L`):** Matches Nikki's observation of conscious muscle vibration / balancing flex during deep ski holds (`17/18 > 1x`, peak `6.73x` on `072519`).
- **Optional future checks (non-blocking):** Optional seated leg-kick / rigid-pendulum bench check on one `ICM45686` shin tracker and physical ruler sanity check are parked cleanly in Section 8 (`O1`-`O3`) and are NOT blockers for current conclusions.

### Three Final Reconsiderations (Scope and Caveats)

1. **Temper exact sideways bow cm (`FWD/BWD` lateral coupling):** The **sign** of bowed legs is rock-solid (`dR_L < 0` and `dR_R > 0`, positive bow width on `18/18` captures, matching Nikki's physical note). However, treat the **exact centimeter figure** (med `12.92 cm`, range `6.91..24.09 cm`) as approximate rather than caliper-grade because `FWD/BWD` stance/flexion uncertainty couples laterally into `dR` at `~3-11 cm` across recordings (also noted in Table 5.3).
2. **Forward-vs-reverse elbow camera gap is a mixed effect:** Comparing forward (`chest -> shoulder -> elbow`) against reverse (`ctrl -> elbow`) does **not** isolate clavicle slide alone. In SlimeVR's FK, shoulders are parented to **`neckBone`** (`HumanSkeleton.kt:348-351`, adding `5.80-6.61 cm` vertical drop in gaze-holding deep bends vs `CHEST`-parented shoulders), and the gap simultaneously mixes **shoulder motion** (`8-15 cm` elevation/protraction), **grip geometry** (fitted `d_eff ~ 37.0-37.2 cm` vs `41.90/41.94 cm` prior), and any **natural humeral rotation**.
3. **Yaw sweep proves tight relative consistency, not absolute room forward:** The `-10..+10 deg` global-yaw sweep strictly bottoming at `0 deg` verifies internal **relative consistency** between the legs, hip, and upper chain once locked together. It does **not** by itself establish an absolute room-forward reference (which remains distinct from local tracker mounting and local 3D offsets, and is never anchored to `t = 0` HMD gaze).

---

## 2. Visual Diagnostics (All 5 Final Figures Visually Verified)

1. ![True-proportion body map: 011126 spotlight and 17-recording repeatability](results/plots/fig1_body_map_011126_and_17rec.png)
   *(Note on Panels C vs D: shins in C are anchored at the planted outer-ankle pivot; shins in D are anchored at Auto-Mount's knee joint center. Both show identical outward PCB normal arrows within `0.6-5.2 deg` on `011126`; 17-primary shin `SO(3)` range is `0.48-12.49 deg`.)*
2. ![Shin planted-bend vs walking-swing reconciliation and 3-6 Hz FFT](results/plots/fig2_shin_planted_vs_swing_reconciliation.png)
3. ![Arms compensated GoPro elbow camera, raw vs filtered, and bimodal optical lead](results/plots/fig3_arms_gopro_and_raw_vs_filtered.png)
4. ![Legs and torso closure, 3D twist, neck-on-chest lever, 072519 reach, and shoulder cues](results/plots/fig4_legs_torso_closure_and_072519.png)
5. ![All 17+1 cross-session consistency and Microscope vs Auto-Mount comparison](results/plots/fig5_all17_consistency_and_automount.png)

---

## 3. Verified Data & Skeleton Contracts (Non-Negotiable)

Before running any check - even from scratch without helper scripts - enforce these verified contracts:

| Contract | Exact Verified Rule | Source / Consequence if Violated |
|---|---|---|
| Coordinate frame | Y-up right-handed: `+X` Right, `+Y` Up, `-Z` Forward. `Ry(+theta)` rotates `-Z` toward `-X` (CCW/left). Quaternions are `xyzw`. | Sign flip reverses every yaw and azimuth comparison. |
| `.slimebin` accel pairing | **`imu_lin_acc` (`getRawAcceleration()`, world m/s^2, gravity removed) MUST pair with `imu_raw_rot` + one constant `Ry(+psi)`.** NEVER pair with `imu_adj_rot`. | Verified `10/10` arms and `12/12` shins; `imu_adj_rot` blows up shin RMS `0.31 -> 2.2 m/s^2` and flips `u_ua.y` positive. |
| `hipLength` FK rotation | `hipLength = 0.04 m` sits on `hipBone.tailNode` (`localRotation = false`) and is rotated by **`hipBone` (`R_hp`)**, NOT `waistBone` (`R_wa`). | Verified `Bone.kt:14-36,122-164`, `TransformNode.kt:41-63`, `HumanSkeleton.kt:309,2149-2185`. Wrong `R_wa` falsely lifts both ankles `+1.67..+2.07 cm` (med `+1.85 cm`). |
| `footShift` FK offset | `LOWER_LEG` applies `(0, -lowerLegLength, -footShift)` with `lowerLegLength = 0.4949 m` (knee-to-FLOOR) and `footShift = -0.05 m` -> **`+0.05 m` posterior (`+Z`)**. | Raises both ankles `+1.80..+2.25 cm` at `~24 deg` bend vs `0.00 m`. Note `CalibMapResiduals.kt:2342-2344` omits `footShift`. |
| Shoulder parent | `HumanSkeleton.kt:348-351` parents shoulders to `neckBone` (`R_hmd`). | Lowers shoulders `5.80-6.61 cm` on gaze-holding deep bends vs `CHEST`-parented shoulders. |
| Linear filter order | Zero-phase linear Butterworth (or matched `zpSVF4`) on `(p, R, a)` **BEFORE** differentiating `d2/dt2`. | Filtering `R` and re-normalizing (`proj(LP(R))`) before `d2` spikes error `2.0-2.5x` on fast curls. |
| Optical timing sign | `optical_aligned(t) = optical_raw(t + tau)` (negative `tau` = optical leads IMU). | Do NOT enable auto-`tau` live; report `tau` diagnostically per capture. |
| Global zero yaw | NEVER anchor zero yaw to initial calm-stand HMD gaze (`t = 0`). | Headset gaze at `t = 0` is soft context only (e.g. `040823` UI glance is `-31.6 deg`). |
| Twist decomposition | Always use **3D swing-twist**, never floor-projected azimuth at deep pitch. | At `65-72 deg` bend pitch, `sec(phi)` blows up yaw IQR `1.98-3.93x` (`CHEST`) and up to `5.63x` (`L_TH`). |
| Locked proportions | Canonical `nikki` offsets from `etalon/user_proportions.json` (never resized inside mounting solve). | Key lengths (m): `headShift=0.1265`, `neck=0.0804`, `uChest=0.1896`, `chest=0.1896`, `waist=0.1952`, `hip=0.04`, `hipsW=0.2574`, `uLeg=0.4145`, `lLeg=0.4949`, `footShift=-0.05`, `shW=0.3282`, `shDist=0.1084`, `uArm=0.3143`, `lArm=0.2844`, `handY=0.035`, `handZ=0.13`. |
| `SO(3)` comparison | Ensure `det(R) = +1`. Leg `M_pcb_to_ruf` maps PCB(`RUB`) -> bone(`RUF`, `det = -1`), so compare `S_ruf_to_rub @ M_pcb_to_ruf` against `R_am.T`; upper body `M_s2b` (`scipy` extrinsic `xyz`) compares directly to `R_am`. | Prevents fake `90 deg` or `180 deg` frame-convention mismatches. |

---

## 3A. Hardcoded Values & Assumptions Table

Path prefixes used below:
- `SRV` = `E:\Development\SlimeVR\SlimeVR-Server\server\core\src\main\java\dev\slimevr\tracking\processor\`
- `SHK` = `e:\Development\SlimeVR\Inverse Kinematic Heading Recovery\`

| # | Constant / Assumption | Exact Value | Source (`path:line`) | Physical Assumption | Measured Impact (18 captures / 17 primary) | Recommendation |
|---:|---|---|---|---|---|---|
| 1 | `footShift` (and omission in CalibMap) | `-0.05f` m (`+0.05 m` `+Z` posterior knee-over-ankle) | `SRV\config\SkeletonConfigOffsets.java:83-88`; `SRV\config\SkeletonConfigManager.kt:243-248` `(0, -lowerLegLength, -footShift)`; `SHK\tools\offline_pose_reconstructor.py:154,2446,2992`; `SHK\etalon\user_proportions.json:39` (`unsolved_slimevr_defaults` `:82`). **Omitted** in `SRV\ik\CalibMapResiduals.kt:2342-2344` (`pxAnk`, `pSoleSide`, `pzAnk` subtract only `lTh * rTh` and `lTi * rSh`). | Fixed 5 cm posterior ankle-pivot shift from knee line; CalibMap omits it during ankle residual projection. | `free_rigid` total `dF`: L med `10.79 cm` (`8.48..13.40`, `18/18 > 0`), R med `9.08 cm` (`7.44..12.33`, `18/18 > 0`). Residual `dF - 5` med **`+5.79 cm L / +4.08 cm R`**. Raises both ankles `+1.80..+2.25 cm` at `~24 deg` bend vs `0.00 m`; cuts walk RMS `0.271 -> 0.249 m/s^2` and bend vel RMS `1.50 -> 1.16 cm/s` (all 36 shins). | **Estimate per user** (and add `footShift` to CalibMap) |
| 2 | Straight-leg / zero-bow (`dR = 0`) | `X = 0f` (zero lateral knee offset) | `SRV\config\SkeletonConfigManager.kt:229-234,243-248` (`UPPER_LEG` & `LOWER_LEG`); `SRV\ik\CalibMapResiduals.kt:2342-2344` (pure `rTh[:,1]` / `rSh[:,1]` axes). No lateral knee/Q-angle/bow offset exists in `SkeletonConfigOffsets.java`, `SkeletonConfigManager.kt`, `etalon\user_proportions.json`, or `CalibMapResiduals.kt`. | Assumes knee sits vertically above ankle with zero frontal bow (`genu varum`/`valgum`). | `dR_L` med **`-7.02 cm`** (`-10.88..-2.63`, `18/18 < 0`), `dR_R` med **`+6.94 cm`** (`+1.97..+13.21`, `18/18 > 0`). Knee-minus-ankle width `dR_R - dR_L` med **`+12.92 cm`** (IQR `5.05`, range `6.91..24.09`). | **Estimate per user** |
| 3 | L-R bone-length & posture symmetry | Shared L/R enums (`HIPS_WIDTH=0.26f`, `UPPER_LEG=0.42f`, `LOWER_LEG=0.50f`, `FOOT_LENGTH=0.05f`, `FOOT_SHIFT=-0.05f`, `SHOULDERS_DISTANCE=0.08f`, `SHOULDERS_WIDTH=0.35f`, `UPPER_ARM=0.26f`, `LOWER_ARM=0.26f`, `HAND_Y=0.035f`, `HAND_Z=0.13f`) | `SRV\config\SkeletonConfigOffsets.java:59-138`; `SRV\ik\CalibMapResiduals.kt:2335-2338` (shared `x[5]=hipsWidth`, `x[6]=lTh`, `x[7]=lTi`, `x[8]=hAnk`, `halfW = (-/+0.5)*x[5]`); `SHK\etalon\user_proportions.json:26-48` (single shared L/R dict; no separate L/R bone lengths). | Assumes left and right bones are identical in length and neutral posture. | `d_phi_TH (L-R)` med **`+4.55 deg`** (`18/18 > 0`, `2.40..7.60`); `d_phi_SH (L-R)` med **`+2.05 deg`** (`18/18 > 0`, `0.70..3.70`); `dy_ank (L-R)` bend med **`+3.93 cm`** (`18/18 > 0`, `0.10..6.39`) vs stand med `+0.03 cm`; `w_3_6hz R/L` med **`2.65x`** (`0.75..6.73`); thigh-shaft len `L-R` med `-0.30 cm` (`9/18` each sign, `-4.94..+8.43`). | **Backlog** (keep shared lengths by default; report L-R posture asymmetry separately) |
| 4 | Forearm / controller grip (`0.4194 m` & `0.1346 m` derived) | `lower + 0.135` (`0.4194 m` for `nikki`); `handDistanceY=0.035f`, `handDistanceZ=0.13f` (`hypot = 0.134629 m`). *Neither `0.4194` nor `0.1346` appears as a literal in `SRV` or `tools/`; both derive from these formulas.* | `SRV\ik\BackgroundArmV2.kt:563` `(w.geometry.lower + 0.135).coerceIn(0.25, 0.50)`; `SRV\config\SkeletonConfigOffsets.java:121-132`; `SHK\tools\offline_pose_reconstructor.py:161`; `SHK\tools\arm_hmm_v4_4.py:385` `r_prior = d_eff * [0, 0.48, -0.877268]`. Also legacy archived `run_multipass_arms.py:749` computes `d_eff_m = hypot(la_len_m + hand_z_m, hand_y_m)` (`0.41588 m`). | Assumes fixed wrist-to-controller grip offset along forearm shaft. | Canonical `lowerArm + hypot(3.5, 13.0) = 41.90 cm` (`41.94 cm` prior). Stage 2 accel-fitted `d_eff` (18 captures) med **`37.21 cm L`** (`34.53..41.17`), **`37.00 cm R`** (`33.16..39.62`); AM grip (17 primary) med **`40.02 cm L`** (`16/17` nonzero; `133451` = `0.00 cm`), **`38.77 cm R`** (`37.89..40.77`). Prior over-length adds `+0.19..+0.41 m/s^2` RMS cost (Stage 1). | **Estimate per user** |
| 5 | Shoulders on `neckBone` + rigid clavicle | Fixed `(-/+ shouldersWidth/2, -shouldersDistance, 0)` (no clavicle slide/protraction) | `SRV\skeleton\HumanSkeleton.kt:348-351` (`neckBone.attachChild({left,right}UpperShoulderBone)` -> `{left,right}ShoulderBone`); `SRV\config\SkeletonConfigManager.kt:271-283`. **KB nuance:** `HumanSkeleton.kt:1910-1917` `syncUpperChestDerivedArmBonesFromUpperChest()` explicitly sets upper-shoulder/untracked-shoulder orientation from `upperChestBone` (stripping `rotationOffset`), NOT `R_hmd`, though shoulder position hangs off `neckBone`'s tail. | Assumes rigid clavicle hanging off `neckBone` tail with zero elevation or protraction. | `NECK`-parented shoulders sit **`5.80-6.61 cm` lower** (`11.0-13.7 cm` 3D offset) than `CHEST`-parented shoulders during deep bends with horizontal gaze (`stage1/w3_closure`). Forward elbow-camera shifts **`8-22 cm`** off `(0, 0)` from clavicle slide/offset (`r = +0.60..+0.77`, `6.8-14.8 cm` RMS, Stage 1). | **Backlog** (use reverse `ctrl -> el` in Microscope; revisit clavicle/parent coupling) |
| 6 | Fixed `hipLength = 0.04 m` / spine pivot split | `0.04f` m (`nikki` `gamma=0.000`; `offline_pose_reconstructor.py` default `0.041122817`) | `SRV\config\SkeletonConfigOffsets.java:47-52`; `SRV\skeleton\HumanSkeleton.kt:309,2149-2185` + `SRV\Bone.kt:14-36,158-164` + `SRV\TransformNode.kt:41-63` = `(0, -hipLength, 0)` on `hipBone.tailNode` rotated by `hipBone` (`R_hp`), NOT `waistBone`; `SHK\etalon\user_proportions.json:33,89`; `SHK\tools\offline_pose_reconstructor.py:148`. | Fixed 4 cm hip tail offset under `R_hp`; waist+hip length conserved. | Using erroneous `R_wa` parent instead of `R_hp` falsely raises both ankles **`+1.67..+2.07 cm`** (med **`+1.85 cm`**) on deep bends (`stage1/w3_closure`). | **Keep exact `R_hp` FK**; Backlog for `gamma`/spine split |
| 7 | `headShift` / `neckLength` & legacy `1.62 m` / `alphaFl` | Defaults `headShift=0.1f`, `neckLength=0.1f`, `sigHead=0.020`, height fallback `1.62 m` (`coerceIn(1.25, 2.05)`), `alphaFl = om * om`; `nikki` canonical `headShift=0.1265`, `neckLength=0.0804` | `SRV\config\SkeletonConfigOffsets.java:11-22`; `SRV\ik\CalibMapResiduals.kt:1355-1357,1538-1539,1373,1422,1483,1537`; `SRV\ik\CalibMapExport.kt:1589,1628,1635`; `SHK\etalon\user_proportions.json:27-28`. | Fixed head/neck lever offsets; fallback nominal height `1.62 m`; post-solve `alphaFl` floor tie-in. | Canonical `headShift = 12.65 cm` minimizes `a_ch` vs `a_nck` RMS on `4/6` Stage 1 captures. Including chest-to-neck lever (`L_ch = 23.0-28.6 cm` Stage 2, `CHEST` `1.5 Hz` `r_xyz` med **`0.9747`**) collapses bend-walk yaw gap `-4.8..-19.4 -> 0.4-4.9 deg`. | **Estimate per user** (keep locked canonical values when profiled) |
| 8 | `4.5 m/s` + `1.15 s` opt guard & `ref_v5` `is_lying` | `max_speed_mps = 4.5`, `pad_s = 1.15` (`1.5 Hz`); `is_lying`: `(chest_y < 0.45) & (hmd_rel < 0.70)`; `_V44_DEAD_POST_PAD_S = 2.0` s | **`4.5 m/s` & `1.15 s` live ONLY in the legacy archived microscope helper `osc_common.py:123,830,1019`** (NOT in `SRV` or `tools/`). `is_lying`: `SHK\tools\forensic_reconstruct.py:1647`; `SHK\tools\offline_pose_reconstructor.py:7165-7166` (`propped_lie`). `dead_post` pad: `SHK\tools\arm_hmm_v4_4.py:49,211`. | Wide velocity-spike dilation intended to catch tracking drops; height-threshold heuristic for lying pose. | `63` of `77` `v > 4.5 m/s` frames across 18 captures are benign 3-device Quest batch-quantization ticks (only `2` true isolated jump frames: both `072519` fr `3503`, `t = 21.3666 s`). Wide `1.15 s` dilation wipes clean fast-curl windows; `is_lying` falsely flags deep ski bends. | **Backlog** (narrow `+-0.07 s` jump mask; fix `is_lying` in `ref_v5`) |
| 9 | `1.5 Hz` / `3.5 Hz` / `4.2 Hz` filter bands | `3.5 Hz` (`DEFAULT_R5_SVF_FC_HZ`), `4.2 Hz` (`DEFAULT_STRAP_BUTTER2_FC_HZ`, `passes=2`), `1.5 Hz` (`SVF_ARM_HZ`, `_V44_FC_HZ`); `sigma=0.70 m/s^2`, `spine_copl=0.065 rad` | `SRV\ik\UnifiedCalibrationSolver.kt:127-128,132-134`; `SRV\ik\BackgroundArmV2.kt:42`; `SHK\tools\arm_hmm_v4_4.py:43`; legacy archived microscope helper `osc_common.py:105,113,121`. | Linear zero-phase low-pass strictly before `d2/dt2` to reject optical quantization noise and wrist wobble (`f^2` scaling). | Across 36 arms (18 captures): **`1.5 Hz` `r_xz` med `0.9625`** (`0.8665..0.9853`), `rms_xyz` med `0.4262 m/s^2` vs **`3.5 Hz` `r_xz` med `0.8572`** (`0.6911..0.9377`), `rms_xyz` med `1.1000 m/s^2`. Unfiltered 200 Hz optical `d2`: `36.9-83.9 m/s^2` (`r_xz = -0.02..+0.06`). | **Keep as filter band** (`1.5 Hz` arms, `3.5 Hz` legs; never filter quaternion before `d2`) |

---

## 4. Step-by-Step Repeatable Microscope Procedure

Any engineer can repeat this exact procedure on any `.slimebin` capture:

1. **Ingest & integrity check:** Read `SLIMEHR1` v1 records (`HEADER_BYTES=32`, `RECORD_BYTES=776`, `imu_order`: `HIP, WAIST, CHEST, L_TH, R_TH, L_SH, R_SH, L_UA, R_UA`; `native_order`: `HEAD, L_HAND, R_HAND`). Check `dropped_frames`, `reset_counter`, `update_mask`, and `imu_age_ms`. Record `t_stand` (calm standing window, `|omega| < 10 deg/s`). Flag stale RF packets (e.g. `043928` `HIP` `1.53-1.92 s`, `055348` `HIP` `rc=[1]`) and mechanical impacts (e.g. `051622` `t = 23.0771 s`).
2. **Narrow optical spike classification (no wide dilation):** Inspect frames where `v_ctrl > 4.5 m/s` or `v_hmd > 2.5 m/s`. Classify each frame individually as: (a) **batch-quantization** (all 3 optical devices jump `2-3x` together, linear-interp dev `< 1.5 cm` - benign, keep), (b) **isolated optical jump** (single-frame discontinuity `> 5 cm` dev, e.g. `072519` fr `3503`, `t = 21.3666 s` - mask narrowly `+-0.07 s`), or (c) **real fast motion** (continuous monotonic accel - keep).
3. **Movement segmentation (whole recording, never drop walking):** Identify all clean standing windows, all ski bends (both descent and ascent), single-leg kicks, arm curls/sweeps (~90 deg pockets), and walking bouts (separating forward and reverse strides using circular yaw, NEVER pooling `+-180 deg` wraps in a median). Quarantine asymmetric diagonal reaches (e.g. `072519` `15.10-17.40 s`) from symmetric ski bends.
4. **Diagnostic timing check (reported only, not applied live):** Sweep `tau` from `-60` to `+60 ms` (`optical_aligned(t) = optical_raw(t + tau)`) between `CHEST` and `HMD` and between `L/R_UA` and controllers at `1.5` and `3.5 Hz`. Flag any capture with `|tau| > 15 ms` (`10/18` in this corpus). Also check shin internal `rot`-vs-`lin_acc` lag (should sit within `0..+4 ms`).
5. **Linear zero-phase filtering before differentiation:** Apply 4th-order zero-phase Butterworth (identical to matched `zpSVF4` to `3` decimals) to `p`, `R`, and `a_world` independently. Use smooth **`1.5 Hz`** band on upper arms (rejects wrist compliance that scales as `f^2`), **`3.5 Hz`** band on torso/legs (preserves walking swing mechanics). Always keep raw unfiltered overlays visible in plots.
6. **Closed-loop multi-pass single-mount solve (Pass 0 -> convergence):**
   - **Torso/Head (`CHEST`):** Solve static `psi_ch` and chest-to-neck lever `L_ch in [19, 37.9] cm` by matching `L[a_ch] + d2(L[R_ch] * u_ch2nk)` to `d2(L[p_neck])`. Always include the lever arm (raises bend `r` from `0.39-0.78` to `0.85-0.96` and collapses bend-walk yaw gap from `-4.8..-19.4` to `0.4-4.9 deg`).
   - **Arms (`L_UA`, `R_UA`):** Fit twist-invariant forearm shaft `u_ctrl2el = d_eff * cHat` with free `d_eff` (`30-45 cm`) and upper-arm lever `u_ua2el` jointly with `psi_ua` via `Ry(+psi) * (a_ua + R_ua'' u_ua2el) = p_ctrl'' + R_ctrl'' u_ctrl2el`. Iterate coupled with `CHEST` until `max_d_deg < 0.05 deg` and `max_d_cm < 0.1 cm` (4-5 passes). Check GoPro elbow-camera frame (**origin at elbow, looking down upper-arm axis, Z up, Y front, X L/R, twist-compensated**) using **reverse `ctrl -> el`**.
   - **Lower body (`WAIST`, `HIP`, `L/R_TH`, `L/R_SH`):** Solve pairwise joint-acceleration constraints (`WA-HP`, `HP-LTH`, `HP-RTH`, `LTH-LSH`, `RTH-RSH`) across walking + planted bends using locked canonical `nikki` lengths (`R_hp` FK, `footShift = -0.05 m`). Compare all 3 shin models (`vert_dF0`, `footShift_5cm`, `free_rigid`) under ONE fixed tracker per recording. Check `L-R` bend tilt asymmetry (`d_phi_TH`, `d_phi_SH`, `dy_ank`, `HMD y-drop`), bowed leg widths, and `R_SH/L_SH` `3-6 Hz` calm-bend gyro jitter.
7. **Static-vs-drift & global-yaw sanity checks:** Check `4 s` sliding windows (`fwd - bwd` half-recording delta). Run `-10..+10 deg` global-yaw sweep verifying **tight relative consistency** (whole-body invariance and strict `0 deg` minimum on `legs_vs_hip` and individual knees, not absolute room forward). Keep global room yaw strictly separated from local mounting and local offsets.
8. **Perturbation confidence budgets & evidence tags:** Perturb each tracker's offset (`cm`) and yaw/mount (`deg`) until multi-movement RMS rises `+20%`. Tag every component as **`Observed`** (well-constrained across movements), **`Inferred`** (weak/coupled axis, e.g. arm `d_eff` prior/cross-axis), **`Held`** (locked canonical proportion), or **`Unresolved`** (e.g. residual `+5.0 cm` shin `dF` beyond `footShift`).
9. **Independent Auto-Mount comparison (AFTER locking Microscope):** Run `dist/slimevr.jar` with locked canonical `nikki` proportions and compare local offsets, `det=+1` `SO(3)` mountings, global heading `alpha`, and full-movement agreement. Never mix Auto-Mount outputs back into Steps 1-8.

*Cross-reference:* Before locking any Microscope verdict or scoring any offline/online solver against Microscope outputs, run all eleven complementary cross-angle checks in [Section 4A](#4a-cross-angle-diagnostic-checks-look-this-way--look-another-way) so pooled events, frame-definition mismatches, window spillover, nullspaces, hidden bias cancellations, uncalibrated floor cues, pitch/roll strap shifts, multi-minute branch bypasses, or coupled bugs cannot masquerade as physical truth.

---

## 4A. Cross-Angle Diagnostic Checks ("Look This Way / Look Another Way")

A single diagnostic lens can look completely consistent while hiding a physical shift, a definitional mismatch, or an unobservable nullspace. Every Microscope dissection and solver audit MUST pair two complementary angles ("Check A vs Check B") across all eleven checks below.

### 1. Headset-Reseat Split (`hands-near-HMD` + `PRE` vs `POST` `u_hmd2nk`)
- **Check A (one way):** Pool all head-turn segments into one global `u_hmd2nk` fit and label high-elevation hand holds purely from hand height (which mislabels a `~20 cm` hands-near-HMD adjustment as a high arm curl and blends pre- and post-reseat skull offsets).
- **Check B (another way):** Explicitly detect controller-to-HMD proximity (`< 25 cm`), split the recording at any physical headset-touch event, and compare calm standing `y_hmd` and head-turn `u_hmd2nk` strictly `PRE` vs `POST` (which directly exposes `~1-2 cm` vertical shifts, `~2+ deg` implied skull-yaw shifts, and high-elevation clavicle/grip contamination).
- **What each reveals & Mandatory Microscope Rule:** Pooling hides physical headset adjustments on the skull and contaminates arm-closure and vertical-stature fits. **Rule:** Always flag controller-to-HMD proximity (`< 25 cm`), compare standing `y_hmd` and head-turn `u_hmd2nk` before vs after every headset touch, never pool `PRE` and `POST` head turns into one average, exclude headset-adjustment holds from arm-closure averages, and align stand-anchor references on the same side of any reseat.

### 2. Standing-Zero (`stand_zero` / `open_ipose`) vs Functional-Hinge (`w_rel` / `B1..B5` / `P8`) Mounts
- **Check A (one way):** Define local mounts as `M_local = I` at calm standing (`stand_zero` / `open_ipose`), treating natural standing posture as zero local rotation.
- **Check B (another way):** Extract local mounts from functional dynamic joint axes (`w_rel` knee hinges / `P8` 3D leg mounts, `B1..B5` sagittal pitch hinges, and dynamic elbow-flexion planes).
- **What each reveals & Mandatory Microscope Rule:** `stand_zero` bakes natural standing toe-out (`~4.5-6 deg`) and resting arm hang/carrying twist (`~12+ deg`) into "zero" mount error, whereas functional dynamic hinges align directly to biomechanical joint axes. Scoring a dynamic-hinge solver against a `stand_zero` table falsely penalizes real standing posture as solver error. **Rule:** Always report standing-frame (`stand_zero`) and functional-hinge local mounts as two separate, explicitly labeled views; never score a dynamic-hinge solver against a `stand_zero` mount table without accounting for standing posture.

### 3. Standing-Anchor Window Spillover Check (`|omega_hmd|` + `|omega_body|` gating)
- **Check A (one way):** Take a standing anchor over nominal or hand-picked start/end timestamps (e.g., an opening nominal window assumed quiet).
- **Check B (another way):** Hard-gate every standing-anchor frame on both `|omega_hmd|` and `|omega_body|` quiet thresholds and inspect boundary angular velocity profiles before averaging.
- **What each reveals & Mandatory Microscope Rule:** Even `~0.55 s` of early head-turn bleed into a nominal standing window skews the opening HMD yaw anchor by several degrees (`3-4+ deg`), creating phantom disagreement between independent Microscopes and solvers. **Rule:** Hard-gate every standing-anchor window on both `|omega_hmd|` and `|omega_body|` (plus gaze-stability checks), and verify zero turn/sway bleed at both window edges.

### 4. Standing Tables vs Bone-Frame Bend Hinges (`B1..B5`) + Walking Toe-Splay Rel-`HIP` + `dC/d(param)` Torque Audits + Nullspace Probes
- **Check A (one way):** Judge a calibration solely from standing-window yaw tables (`stand_open`, `stand_late`, `ancR`) and cross-capture parameter repeatability.
- **Check B (another way):** Pair standing tables with (i) bone-frame sagittal bend-hinge RMS (`B1..B5`), (ii) walking thigh/shin heading splay measured **relative to `HIP`** (exposing symmetric vs left/right-biased gait alignment), (iii) per-block `dC/d(param)` torque audits on every active residual group, and (iv) explicit parameter perturbation / nullspace observability probes.
- **What each reveals & Mandatory Microscope Rule:** Standing-only tables hide torso S-spine dipoles, asymmetric walking shin splay relative to `HIP`, hidden cross-block solver torque bridges (e.g., knee or sagittal-roll terms torquing global heading), and vacuous parameter nullspaces (for example, `dy_UA -> 0` appearing artificially "tight" across blind transfers simply because no active residual observes resting humeral rotation once `raw_orth` is removed). **Rule:** Always pair standing tables with bone-frame bend-hinge RMS, walking thigh/shin splay relative to `HIP`, `dC/d(param)` torque audits, and explicit perturbation/nullspace observability probes before claiming a parameter is accurately solved.

### 5. Frozen-`p_hmd` vs Orbiting-`p_hmd` Sideways-Gaze Test + Single `tau` Sign + `Slerp`/`R_lin` Contract
- **Check A (one way):** Test sideways-gaze immunity by rotating `R_hmd` while freezing `p_hmd`, allow mixed `tau` sign conventions across tools, or interpolate rotation matrices component-wise and project `R_lin` onto `SO(3)` before `d^2/dt^2`.
- **Check B (another way):** Orbit `p_hmd` around `p_neck` when testing pure sideways-gaze immunity, enforce one optical-lead sign everywhere (`negative tau = optical leads IMU`), use vectorized `Slerp` for `R_so3` time shifts with optical dropout gap masking (`> 0.15 s`) before finite differencing, and keep `R_lin` strictly unprojected before `d^2/dt^2`.
- **What each reveals & Mandatory Microscope Rule:** Rotating `R_hmd` with frozen `p_hmd` artificially swings the `~15 cm` skull-to-neck lever (`~87%` of the apparent heading shift is rigid lever kinematics rather than true gaze locking); mixed `tau` signs reverse lead/lag diagnostics; component interpolation or `SO(3)` projection of `R_lin` before `d^2/dt^2` distorts dynamic acceleration residuals. **Rule:** Orbit `p_hmd` around `p_neck` for pure sideways-gaze tests (reporting frozen-`p_hmd` lever pull separately if run); enforce one optical-lead sign (`negative tau = optical leads IMU`), vectorized `Slerp` for `R_so3` shifts, `0.15 s` optical dropout masking before differencing, and strictly unprojected `R_lin` before `d^2/dt^2`.

### 6. Controlled Single-Toggle A/B vs Coupled Attribution (`r1_curved_bones` / Block-Coupling Trap)
- **Check A (one way):** Attribute a proportion, floor, or waist-split error in a multi-change build to an upstream heading shift by visual correlation across different solver architectures.
- **Check B (another way):** Isolate the candidate constraint via a controlled single-toggle A/B on a pinned, clean-heading host and assert exact `0.0` cached-vs-rebuilt residual and FIM parity in downstream observability (`R12`).
- **What each reveals & Mandatory Microscope Rule:** Coupled attribution can misdiagnose direct stiffness-dumping defects as upstream heading errors (for example, stiff curved-spine head-position closure `R1_HEAD` dumping small torso-pitch sway directly into the spine split `d_spl` / `waistLength` even when global heading is clean). **Rule:** Always verify candidate constraints via a controlled single-toggle A/B on a clean-heading host, and assert exact `0.0` cached-vs-rebuilt parity in downstream observability (`R12`).

### 7. Full Body+Arm Mirror Symmetry (`X -> -X`), Long-Session Drift & Slip Attribution Check
- **Check A (one way):** Verify `X -> -X` mirror symmetry on body slots only, test only short `30-100 s` clips, and accept a slip detector's "resolved" flag without checking *which* sensor was blamed.
- **Check B (another way):** Enforce `< 0.01 deg` `X -> -X` mirror symmetry across BOTH body and arm slots, test unsliced multi-minute (`5-15 min`) captures alongside short clips, and verify physical slip-slot attribution directly against raw inter-IMU angular/acceleration jumps.
- **What each reveals & Mandatory Microscope Rule:** Body-only mirror checks miss arm-solver optimization asymmetries (`> 0.01 deg`); short clips hide multi-minute spline-knot aliasing, arm drift blindness, and slow-drift gate dilution; accepting a slip count without checking the blamed slot hides systematic wrong-slot attribution (e.g., blaming `HIP` near clip end instead of an earlier physical `R_TH` strap slip). **Rule:** Always enforce `< 0.01 deg` `X -> -X` mirror symmetry on BOTH body and arms, include unsliced multi-minute captures in every drift audit, and verify physical slip-slot attribution directly against raw signals.

### 8. Controller-on-Floor Touch vs Independent Stature/FK Floor Truth
- **Check A (one way):** Treat raw VR controller-on-floor touches (minimum controller `y` during floor taps) as an exact mm-accurate ground-truth floor height anchor.
- **Check B (another way):** Establish physical floor truth independently from raw quiet standing HMD height vs verified canonical eye height, head-pitch-corrected standing canonical FK sole height (`fkSt`), sister captures from the same Guardian session, and locked-bone `AM_canon` floor solves, treating controller floor touches only as a coarse cm-scale sanity cue.
- **What each reveals & Mandatory Microscope Rule:** A controller's shell-to-tracking-origin offset varies by controller model and grip orientation (tip vs ring/body vs grip center) and is unknown without a per-controller CAD model, introducing cm-scale offset ambiguity. **Rule:** Never use raw controller-on-floor touches as an exact floor anchor in Microscope truth tables or solver acceptance proofs; rely on independent standing-stature/canonical-FK and locked-bone cross-checks.

### 9. Isolated Approximation Fix vs Hidden Bias-Cancellation Audit Across Coupled Constraints
- **Check A (one way):** Judge a single physical approximation fix (for example, damping curved-spine `Sig28` squat over-curving) only on the outlier capture it repairs, under locked-bone replays (`AM_canon`), or in fast pre-`R10` single-stage ablations.
- **Check B (another way):** Run Gauss-Newton force decomposition (`-H^{-1} g`) and full end-to-end (`R8 + R10`) ablations across ALL coupled constraint blocks (`R2_LEG`, `R3_FLOOR`, `R1_HEAD`, `PRIOR_BONES`) on clean free-bone (`FTS`) captures alongside locked-bone (`AM`) captures.
- **What each reveals & Mandatory Microscope Rule:** Baseline free-bone solutions can stay near zero error on normal captures through hidden cancellation between two opposing physical biases (such as negative `Sig28` squat over-curving cancelling positive rigid-contact `R2_LEG` floor pull), and skipping `R10` can hide multi-cm re-solve shifts (e.g., `+2.06 cm` on `225542`). Fixing only one end unmasks the other bias and degrades clean normal setups (`6/9..9/9` degraded). **Rule:** Whenever auditing a physical-model fix inside a coupled block, decompose forces on both ends of the constraint pair and verify full end-to-end (`R8 + R10`) locked-bone and free-bone clean corpora before accepting or rejecting the change.

### 10. Yaw-Only SVF Slip Detection vs Pitch/Roll Upright `g_pcb` Tilt-Slip Detection
- **Check A (one way):** Rely solely on yaw-plane dynamic `SVF` changepoint / GLR detectors to catch mid-capture strap slips.
- **Check B (another way):** Pair yaw-plane `SVF` slip checks (properly gated on both `min_glr` and `cusum` with verified drift-reinjection sign) with yaw-invariant upright board-local gravity (`g_pcb`) tilt-step detection isolated against contralateral and other body slots.
- **What each reveals & Mandatory Microscope Rule:** Real strap shifts during squats or bends frequently occur in pitch/roll (`g_pcb` tilt, such as `user1_134508` Squat #1 `R_TH` `11.8 deg` tilt with only `+1.3 deg` yaw shift and `< 1%` pre-slip SVF excitation), leaving yaw-only SVF detectors completely blind while ungated noise hunters falsely chop clean tail segments. **Rule:** Always check BOTH yaw-plane `SVF` and yaw-invariant upright `g_pcb` tilt traces when diagnosing or validating strap slips, and verify `0` false alarms across clean calibration captures.

### 11. Short-Clip vs Multi-Minute (`> 150 s`) Drift-Gate Verification on BOTH Body and Arms
- **Check A (one way):** Verify zero-drift rejection only on short (`<= 150 s`) linear-drift calibration clips or on body slots (`R8`) alone, assuming longer spline branches inherit the same gate.
- **Check B (another way):** Test BOTH zero-drift rejection (on clean multi-minute captures such as `363.7 s` `083107` and synthetic zero-drift splines) AND real/injected drift unlock (such as `reg_023041` and synthetic injected drift) on BOTH body (`R8`) and arm (`R9`) multi-minute (`> 150 s` `spline_t0`) branches.
- **What each reveals & Mandatory Microscope Rule:** Multi-minute `spline_t0` solver branches can silently bypass short-clip linear drift gates and fabricate large spurious drift (e.g., `14.3 / 18.9 deg` fake arm drift on clean `363.7 s` `083107`) while appearing spotless on every `<= 150 s` test. **Rule:** Every drift-gate audit MUST verify zero-drift blocking and genuine-drift unlock on BOTH short (`linear`) and multi-minute (`> 150 s` `spline_t0`) branches across BOTH body and arm solvers.

---

## 5. Complete 17 + 1 Per-Recording Tables (Microscope v2)

### 5.1 Lower Body, 3-Model Shin Comparison & Asymmetry (All 18 Files)

*Compact glossary for Tables 5.1 and 5.2:* `dR/L_U/dF` = knee-minus-ankle Right/Up/Forward offset (cm); `v0/f5/fr` = `vert_dF0` / `footShift_5cm` / `free_rigid` shin models; `d_phi_TH` = mount-invariant `L-R` thigh tilt (deg); `dy_ank` = `L-R` deep-bend ankle lift (cm); `L_ch` = chest-to-neck lever (cm); `d_eff` = fitted controller-to-elbow grip length (cm); `r_xyz/r_xz` = smooth `1.5 Hz` acceleration correlation; `tau` = diagnostic optical-minus-IMU timing shift (ms, negative = optical leads); `B/J/R` = batch-quantization / isolated-jump / real-fast optical frames (`v > 4.5 m/s`).

| Rec ID | `t_st` (s) | Pass | `free_rigid` L `(dR, L_U, dF)` cm | `free_rigid` R `(dR, L_U, dF)` cm | `dF-5` L/R | Walk RMS `v0/f5/fr` (L,R) | Bend RMS `v0/f5/fr` (L,R) | Flex L/R (deg) | Bow (cm) | `R/L` 3-6Hz | `d_phi_TH` | `dy_ank` |
|---|---:|---:|---|---|---|---|---|---|---:|---:|---:|---:|
| `12-08_133451` | 2.4 | 5 | (-5.0,35.8,+9.4) | (+5.5,35.3,+7.4) | +4.4/+2.4 | 0.28/0.28/0.28 | 0.82/0.72/0.64 | 8.7/10.0 | +10.6 | 4.83x | +3.4 | +2.3 |
| `12-08_140054` | 6.2 | 5 | (-10.9,36.9,+9.7) | (+13.2,40.5,+8.9) | +4.7/+3.9 | 0.29/0.27/0.27 | 1.66/1.15/1.01 | 10.2/9.7 | +24.1 | 3.14x | +4.7 | +3.0 |
| `12-13_051622` | 2.4 | 5 | (-10.6,34.8,+10.7) | (+7.6,38.5,+7.5) | +5.7/+2.5 | 0.29/0.27/0.25 | 1.54/1.29/1.19 | 12.6/9.7 | +18.3 | 2.72x | +5.9 | +4.2 |
| `12-13_073346` | 2.9 | 5 | (-7.1,35.7,+12.1) | (+9.7,39.8,+10.2) | +7.1/+5.2 | 0.26/0.25/0.24 | 1.88/1.28/0.93 | 14.4/13.4 | +16.8 | 2.06x | +6.3 | +6.4 |
| `12-13_091304` | 1.9 | 5 | (-5.3,34.6,+13.4) | (+7.1,39.9,+10.4) | +8.4/+5.4 | 0.33/0.28/0.24 | 1.72/1.33/1.07 | 16.5/11.6 | +12.3 | 1.21x | +7.6 | +5.2 |
| `12-14_040657` | 4.8 | 5 | (-10.3,36.1,+11.5) | (+7.5,39.6,+10.1) | +6.5/+5.1 | 0.26/0.21/0.18 | 1.48/1.08/0.83 | 13.7/12.3 | +17.7 | 1.98x | +5.6 | +4.5 |
| `12-18_075400` | 2.1 | 5 | (-5.4,36.6,+11.6) | (+7.0,40.9,+9.1) | +6.6/+4.0 | 0.27/0.21/0.17 | 1.21/1.00/0.89 | 12.6/6.6 | +12.4 | 2.13x | +2.9 | +2.9 |
| `12-19_052646` | 2.4 | 5 | (-6.4,36.5,+10.4) | (+4.9,41.4,+8.5) | +5.4/+3.5 | 0.25/0.22/0.21 | 1.30/1.09/0.99 | 15.8/9.6 | +11.3 | 2.66x | +4.3 | +4.6 |
| `12-19_055348` | 1.9 | 5 | (-7.3,35.3,+10.7) | (+6.9,40.1,+8.5) | +5.7/+3.5 | 0.27/0.25/0.23 | 1.30/0.97/0.80 | 11.1/12.8 | +14.2 | 2.63x | +4.0 | +2.8 |
| `12-19_064238` | 2.1 | 5 | (-6.9,33.6,+9.9) | (+2.0,39.9,+9.4) | +4.9/+4.4 | 0.25/0.24/0.23 | 1.52/1.27/1.08 | 14.1/10.1 | +8.9 | 4.49x | +2.4 | +0.1 |
| `12-19_064538` | 2.7 | 5 | (-8.4,36.8,+9.4) | (+5.5,40.3,+8.8) | +4.4/+3.8 | 0.28/0.26/0.25 | 1.63/1.33/1.20 | 11.2/12.3 | +13.9 | 0.75x | +4.4 | +4.0 |
| `12-19_074143` | 3.3 | 5 | (-2.6,35.1,+8.5) | (+4.3,40.4,+8.9) | +3.5/+3.9 | 0.28/0.27/0.27 | 1.48/1.12/0.91 | 7.9/11.7 | +6.9 | 5.57x | +5.4 | +4.0 |
| `12-20_011126` | 2.2 | 5 | (-10.1,35.6,+12.9) | (+8.5,40.1,+8.2) | +7.9/+3.2 | 0.29/0.27/0.26 | 1.50/1.14/0.91 | 14.1/8.7 | +18.6 | 3.18x | +3.9 | +3.5 |
| `12-20_043807` | 4.1 | 5 | (-5.5,35.4,+12.8) | (+7.3,39.5,+9.9) | +7.8/+4.9 | 0.30/0.28/0.26 | 1.48/1.23/1.04 | 13.2/8.8 | +12.8 | 4.12x | +5.1 | +5.1 |
| `12-20_043928` | 2.4 | 5 | (-7.6,37.6,+10.9) | (+7.0,38.7,+9.1) | +5.9/+4.1 | 0.28/0.26/0.24 | 1.50/1.07/0.83 | 10.7/9.0 | +14.6 | 1.92x | +3.7 | +3.9 |
| `12-20_062741` | 2.1 | 5 | (-5.1,36.0,+11.9) | (+3.8,40.8,+10.3) | +6.9/+5.3 | 0.28/0.24/0.22 | 1.53/1.20/0.95 | 12.9/10.3 | +8.9 | 2.02x | +4.2 | +3.5 |
| `12-20_072519` | 1.9 | 5 | (-5.6,36.1,+10.1) | (+5.5,41.0,+9.6) | +5.1/+4.6 | 0.28/0.26/0.25 | 1.56/1.20/1.01 | 11.3/8.2 | +11.2 | 6.73x | +4.8 | +4.5 |
| `12-14_040823*` | 1.7 | 5 | (-7.9,38.2,+11.7) | (+5.1,40.6,+12.3) | +6.7/+7.3 | 0.27/0.24/0.23 | 2.45/1.69/1.12 | 11.7/13.5 | +13.0 | 1.18x | +5.2 | +3.7 |

*Note: `*` = paired `rec_2026-12-14_040823` (`30.4 s` after `040657`). `v0` = `vert_dF0`, `f5` = `footShift_5cm`, `fr` = `free_rigid`. `133451 R` bend epoch rejected by stationary guard (`b_R = 0.00`). `043928` dynamic `[33.1, 36.9] s` rejected cleanly from bends.*

### 5.2 Upper Body, Arms, Optical Lead `tau` & Shoulder Asymmetry (All 18 Files)

| Rec ID | Pass | `CH` `r_xyz`/`L_ch` | `CH` drft | `L_UA` `(out,back,up)` cm / `d_eff` / `r_xz` | `R_UA` `(out,back,up)` cm / `d_eff` / `r_xz` | `tau` CH/L/R (3.5Hz ms) | `L-R` hand y (bend) | Spikes B/J/R |
|---|---:|---|---:|---|---|---|---|---|
| `12-08_133451` | 4 | 0.971/28.1 | +0.0 | (+1.1,+7.1,+16.4)/37.1/0.953 | (-0.5,+2.2,+20.1)/37.1/0.966 | -38/-34/-30 * | -3.49 cm | 0/0/0 |
| `12-08_140054` | 3 | 0.973/23.0 | +0.0 | (+2.7,+5.1,+14.6)/39.7/0.982 | (+2.3,+3.4,+17.8)/36.8/0.965 | -2/+2/+10 | -2.50 cm | 1/0/2 |
| `12-13_051622` | 4 | 0.984/23.3 | +0.0 | (+2.3,+1.7,+13.0)/41.2/0.960 | (+2.0,+3.2,+16.9)/38.7/0.965 | -22/-22/-14 * | -4.02 cm | 2/0/0 |
| `12-13_073346` | 4 | 0.974/24.4 | +0.0 | (+2.4,+4.8,+17.5)/35.7/0.985 | (+1.2,+6.9,+15.3)/37.6/0.979 | -34/-18/-18 * | -2.81 cm | 0/0/0 |
| `12-13_091304` | 4 | 0.979/24.5 | +0.0 | (-1.8,+7.4,+6.7)/38.1/0.957 | (+5.1,+0.4,+13.7)/39.4/0.966 | -30/-16/-20 * | -3.12 cm | 0/0/0 |
| `12-14_040657` | 4 | 0.977/26.1 | +0.0 | (+2.5,+5.6,+15.3)/37.3/0.966 | (+1.2,+4.2,+18.0)/37.1/0.948 | -4/+4/+4 | -1.86 cm | 0/0/0 |
| `12-18_075400` | 4 | 0.978/24.9 | +0.0 | (+1.5,+5.2,+11.8)/38.8/0.951 | (-0.2,+2.0,+14.1)/37.5/0.954 | -26/-26/-20 * | -3.40 cm | 0/0/0 |
| `12-19_052646` | 3 | 0.971/28.3 | +0.0 | (+4.9,+2.8,+15.0)/37.6/0.976 | (+3.4,-0.0,+11.6)/37.3/0.941 | +4/+14/+14 | -4.89 cm | 0/0/1 |
| `12-19_055348` | 3 | 0.984/28.2 | +0.0 | (+4.3,+2.9,+14.1)/36.8/0.964 | (+4.6,+1.0,+12.7)/38.0/0.978 | -2/+12/-2 | -5.02 cm | 1/0/0 |
| `12-19_064238` | 4 | 0.969/25.1 | +0.0 | (+3.4,+4.4,+14.3)/39.7/0.972 | (-0.0,+2.9,+14.7)/36.8/0.963 | -40/-26/-26 * | -2.86 cm | 0/0/1 |
| `12-19_064538` | 4 | 0.976/25.1 | +0.0 | (+7.9,+4.2,+14.7)/39.7/0.915 | (+5.6,+2.5,+11.3)/39.6/0.918 | +2/+8/+14 | -2.97 cm | 26/0/0 |
| `12-19_074143` | 4 | 0.964/28.6 | +0.0 | (+0.4,+8.1,+10.0)/35.2/0.963 | (+2.7,+4.1,+15.4)/36.5/0.962 | -50/-22/-28 * | -2.35 cm | 1/0/2 |
| `12-20_011126` | 4 | 0.984/25.3 | +0.0 | (+4.3,+4.3,+11.5)/38.8/0.962 | (+4.6,+4.2,+14.8)/36.9/0.949 | -6/+8/+6 | -2.44 cm | 3/0/1 |
| `12-20_043807` | 4 | 0.970/28.3 | +0.0 | (+1.4,+10.0,+11.0)/35.2/0.975 | (+2.7,+5.2,+13.3)/34.8/0.952 | -34/-16/-18 * | -2.37 cm | 0/0/0 |
| `12-20_043928` | 4 | 0.970/27.6 | +0.0 | (+1.5,+8.6,+12.5)/34.5/0.963 | (+5.0,+3.8,+15.9)/34.5/0.931 | -36/-20/-22 * | -1.79 cm | 0/0/0 |
| `12-20_062741` | 4 | 0.981/23.5 | +0.0 | (+6.3,+2.5,+13.5)/35.7/0.951 | (+5.0,+6.2,+15.1)/34.2/0.919 | -4/+2/+4 | -3.02 cm | 5/0/0 |
| `12-20_072519` | 4 | 0.958/24.9 | +0.0 | (+5.5,+10.3,+12.8)/36.3/0.946 | (+3.5,+7.5,+10.6)/33.2/0.867 | -34/-2/-8 * | -2.70 cm | 22/2/0 |
| `12-14_040823*` | 3 | 0.980/26.6 | +0.0 | (-1.9,+9.2,+14.6)/34.5/0.973 | (+3.1,+7.4,+16.1)/35.0/0.964 | -4/+6/+6 | -1.91 cm | 2/0/5 |

*Note: `*` after `tau` flags `|tau| > 15 ms` (`10/18` captures, diagnostic only). Spikes legend: `B` = batch-quantization, `J` = isolated optical jump, `R` = real fast motion.*

### 5.3 Component-Wise Confidence Budgets & Evidence Tags

| Tracker | Local Offset `sigma` (med) | Local Yaw/Mount `sigma` (med) | Evidence Tag | Primary Weak Axis / Caveat |
|---|---:|---:|---|---|
| `WAIST` | `5.5 cm` (`4.0-7.0`) | `5.0 deg` (`4.5-6.0`) | `Observed` | Tightly anchored to `HIP` |
| `HIP` | `4.0 cm` (`3.5-5.5`) | `5.0 deg` (`4.5-6.0`) | `Observed` | Flag RF stale in `043928` (`42 fr`), `055348` (`rc=[1]`) |
| `CHEST` | `10.5 cm` (`L_ch`) | `10.0 deg` | `Observed` (10) / `Inferred` (8) | Requires chest-to-neck lever `L_ch` (`23.0-28.6 cm`) |
| `L_TH` | `7.5 cm` (`5.5-9.0`) | `10.0 deg` (`7.0-12.0`) | `Observed` | Mount-invariant bend tilt `+4.6 deg` deeper than `R_TH` |
| `R_TH` | `8.0 cm` (`5.5-10.0`) | `10.5 deg` (`8.0-13.0`) | `Observed` | Flag `075400` post-slip note |
| `L_SH` | `6.0 cm` (`4.5-9.0`) | `10.0 deg` (`7.0-12.0`) | `Observed` (walk) / `Unresolved` (`+5 cm F`) | Bowed leg `dR -7.0 cm`; `FWD/BWD` lateral coupling `3-11 cm` |
| `R_SH` | `5.0 cm` (`4.5-7.5`) | `10.5 deg` (`8.0-13.0`) | `Observed` (walk) / `Unresolved` (`+5 cm F`) | Bowed leg `dR +6.9 cm`; `3-6 Hz` calm-bend jitter `2.65x` `L_SH` |
| `L_UA` | `7.0 cm` (`d_eff 4.0 cm`) | `12.8 deg` | `Observed` (4) / `Inferred` (14) | Axial humeral skin lag `~65%` during fast twists |
| `R_UA` | `7.2 cm` (`d_eff 4.2 cm`) | `14.0 deg` | `Observed` (2) / `Inferred` (16) | Cross-day `d_eff` `33.2-39.6 cm`; `040823` bend 3 twist |
| Proportions | `0.0 cm` | - | `Held` | Canonical `nikki` locked throughout |

---

## 6. Independent Auto-Mount Comparison (`dist/slimevr.jar` @ `82cbc6d84`)

Float32-level parity was verified against prior decoded outputs (`bit_exact_match: false`, `max |d_quat| = 1.34e-7`, `max |psi_body0| = 4.44e-16 deg`, `max |strap RUB| = 0.0 m`, `max |arm_rms| = 0.0 cm`). All `18/18` runs solved `9/9` trackers with `valid=true`, `stand_locked=true`, `arms_solved=true`, `strap_shifted_edges=[]`, and `has_chest_sag_roll_eligible=true` using identical locked canonical `nikki` proportions.

### 6.1 Corpus Summary Across 17 Primary Captures

| Tracker | Full 3D `SO(3)` Diff (med) | Azimuth `MC - AM` (med) | 3D Offset Diff (med) | Physical Interpretation |
|---|---:|---:|---:|---|
| `HIP` | **`2.75 deg`** | `-0.52 deg` | - | Tight full-3D match |
| `WAIST` | **`2.40 deg`** | `+0.81 deg` | - | Tight full-3D match |
| `CHEST` | **`2.30 deg`** | `-1.91 deg` | - | Tight full-3D match |
| `L_TH` | **`2.92 deg`** | `+0.72 deg` | - | Tight full-3D match |
| `R_TH` | **`3.17 deg`** | `+2.11 deg` | - | Tight full-3D match |
| `L_SH` | **`3.35 deg`** | `+1.01 deg` | **`2.00 cm`** | Both find identical bowed/posterior knee-to-shin vector |
| `R_SH` | **`4.03 deg`** | `+3.16 deg` | **`1.85 cm`** | Both find identical bowed/posterior knee-to-shin vector |
| `L_UA` | `39.38 deg` | `-39.32 deg` | **`4.41 cm`** | Scalar tilt diff med `+2.14 deg` (`-1.02..+5.12`), 3D `up_axis_diff` `4.30 deg`; axial yaw reflects I-pose carrying angle vs body-side |
| `R_UA` | `33.39 deg` | `+32.87 deg` | **`4.60 cm`** | Scalar tilt diff med `+4.69 deg` (`+0.35..+7.40`), 3D `up_axis_diff` `7.15 deg`; axial yaw reflects I-pose carrying angle vs body-side |

### 6.2 Per-Recording Heading & Full-Movement Comparison (All 18 Files)

| Rec ID | AM Body R of Anc (deg) | AM Arm RMS (cm) | MC `CH` `r_xyz` | MC `L/R_UA` `r_xz` | MC `L_SH`/`R_SH` `SO(3)` (deg) | MC `L_SH`/`R_SH` off diff (cm) | MC `L/R_UA` off diff (cm) | Note |
|---|---:|---:|---:|---|---|---|---|---|
| `12-08_133451` | -1.042 | 1.45 | 0.971 | 0.953/0.966 | 0.8/7.8 | 2.3/3.1 | 3.6/4.7 |  |
| `12-08_140054` | -0.996 | 1.38 | 0.973 | 0.982/0.965 | 2.1/5.8 | 1.8/0.9 | 3.0/3.1 |  |
| `12-13_051622` | +4.432 | 1.41 | 0.984 | 0.960/0.965 | 1.3/4.3 | 3.8/1.0 | 4.3/2.8 | Spike 23.08s masked |
| `12-13_073346` | +2.180 | 1.77 | 0.974 | 0.985/0.979 | 9.2/12.5 | 1.6/2.9 | 3.5/4.6 |  |
| `12-13_091304` | +3.351 | 1.74 | 0.979 | 0.957/0.966 | 0.6/6.5 | 1.5/1.1 | 11.5/5.5 | Bidir walk 34.6% rev |
| `12-14_040657` | -0.807 | 1.55 | 0.977 | 0.966/0.948 | 3.0/7.0 | 2.0/2.1 | 3.5/3.5 |  |
| `12-18_075400` | +2.449 | 1.36 | 0.978 | 0.951/0.954 | 1.3/2.9 | 3.3/2.1 | 5.0/6.9 | R_TH post-slip |
| `12-19_052646` | +0.770 | 1.28 | 0.971 | 0.976/0.941 | 6.7/0.5 | 1.8/1.9 | 3.8/7.1 |  |
| `12-19_055348` | -0.942 | 1.56 | 0.984 | 0.964/0.978 | 2.0/2.7 | 2.0/1.3 | 4.0/5.8 | HIP stale rc=[1] |
| `12-19_064238` | -2.038 | 1.97 | 0.969 | 0.972/0.963 | 8.5/7.2 | 3.9/1.5 | 2.0/3.9 |  |
| `12-19_064538` | -0.386 | 1.47 | 0.976 | 0.915/0.918 | 3.9/3.2 | 3.2/2.4 | 5.5/4.7 |  |
| `12-19_074143` | +0.603 | 2.08 | 0.964 | 0.963/0.962 | 1.6/2.3 | 1.5/2.2 | 7.3/4.4 | Optical lead -50ms |
| `12-20_011126` | +1.705 | 1.35 | 0.984 | 0.962/0.949 | 0.6/5.2 | 1.6/1.8 | 4.3/3.7 |  |
| `12-20_043807` | +2.859 | 1.72 | 0.970 | 0.975/0.952 | 7.4/3.8 | 3.6/2.2 | 8.2/6.5 |  |
| `12-20_043928` | +2.714 | 1.82 | 0.970 | 0.963/0.931 | 6.0/4.9 | 1.7/1.2 | 5.5/3.0 | HIP stale 42fr |
| `12-20_062741` | +2.733 | 1.21 | 0.981 | 0.951/0.919 | 3.7/1.6 | 2.3/1.9 | 4.5/4.0 |  |
| `12-20_072519` | +5.566 | 2.35 | 0.958 | 0.946/0.867 | 4.8/0.5 | 1.3/1.5 | 6.7/6.5 | Diag reach + jump 21.37s |
| `12-14_040823` | -31.647 | 1.48 | 0.980 | 0.973/0.964 | 4.4/1.0 | 3.4/1.2 | 7.3/5.3 | Paired + opening UI glance |

*No single `disp_xz` Stock SlimeVR scoreboard is used here: a rigid zero-offset model can hide systematic leg tilt and ankle-height errors behind a low horizontal displacement score during flat stance.*

### 6.3 Spotlight Synthesis

- **`011126` (Nikki's reference capture):** Converges cleanly in `4` arm / `5` leg passes; `tau` near zero (`-6 ms` CH-HMD); `CHEST r_xyz = 0.984`; `L_SH` agrees with Auto-Mount to **`0.61 deg` full 3D `SO(3)`** (`HIP 1.82`, `WAIST 2.27`, `CHEST 1.83`, `L_TH 2.00`, `R_TH 4.56`, `R_SH 5.20 deg`); AM body right of anchor `+1.705 deg`; `-10..+10 deg` yaw sweep bottoms strictly at `0 deg`.
- **`062741`:** Clean `tau` (`-4 ms`); `5/5` `v > 4.5 m/s` frames in `25.15-27.33 s` confirmed benign 3-device batch-quantization (`dev 0.98-1.26 cm`); Right FK matches `HMD y-drop` (`-0.5 cm`) while Left overshoots `+3.6 cm`; AM `+2.733 deg`.
- **`072519`:** Lone clean `Bend 1` (`4.22-8.60 s`, `dy = +4.17 cm`) cleanly separated from asymmetric diagonal reach (`15.10-17.40 s`, max tilt `94.26 deg`, hand split `-45.3 cm`) and isolated optical jump (`fr 3503`, `t = 21.3666 s`); `R_SH/L_SH` `3-6 Hz` jitter peaks at `6.73x`; AM shows largest rightward shift (`+5.566 deg`) and arm RMS (`2.348 cm`); `tau` `-34 ms`.
- **`040657` + paired `040823`:** Best cross-capture frozen-mount benchmark. Freezing `040657` onto `040823` yields `WA_HP 1.017x`, `HP_LTH 1.008x`, `HP_RTH 1.016x`, `LTH_LSH 1.027x`, `RTH_RSH 1.080x`, `CHEST dpsi +1.55 deg`, `L_UA +0.11 deg`, `R_UA +1.73 deg`; AM local mountings also agree within **`1.35-3.74 deg`** across all 9 trackers! `040823`'s `-31.647 deg` AM body-vs-anchor is the opening UI glance (`0.0-3.5 s`), NOT mounting drift.
- **`091304`:** Bidirectional walking (`34.6%` reverse) handled via circular wrapping without `+-180 deg` median fold; yaw sweep bottoms strictly at `0 deg`; `tau = -30 ms`; AM `+3.351 deg`.
- **`074143`:** Strongest optical lead in corpus (`CH-HMD -50 ms` at `3.5 Hz`, `L_UA -22 ms`, `R_UA -28 ms`); frame `4109` (`25.2803 s`) confirmed real monotonic onset; `R_SH/L_SH` jitter `5.57x`; AM `+0.603 deg`.

---

## 7. Proven Traps & NO-GO List

- **NO** `imu_lin_acc` + `imu_adj_rot` pairing (use `imu_raw_rot` + `Ry(+psi)` only).
- **NO** `waistBone` rotation of `hipLength` (use `hipBone` `R_hp`).
- **NO** `proj(LP(R))` before `d2/dt2` (filter linearly before differentiating).
- **NO** `4.5 m/s` + `1.15 s` dilation optical guard (wipes benign batch-quantization windows).
- **NO** `t = 0` HMD gaze as global zero yaw anchor.
- **NO** floor-projected azimuth at deep bend pitch (use 3D swing-twist).
- **NO** reversing-walk `+-180 deg` median fold.
- **NO** pooling asymmetric reaches (`072519` `15.10-17.40 s`) into ski bends.
- **NO** `fit_torso_tilt = True` (3-DOF spine wall) or rigid head-on-chest without neck lever.
- **NO** online skin-lag compensation (~65% humeral lag couples chest heading error into arm yaw).
- **NO** claiming bone resizing inside mounting calibration, and **NO** unmasked mechanical spikes (`051622`).
- **NO** HTML / web-viewer deliverables inside this handbook, and **NO** single `disp_xz` Stock scoreboard.
- **NO** single-angle Microscope or solver verdicts: always enforce all eleven cross-angle checks in [Section 4A](#4a-cross-angle-diagnostic-checks-look-this-way--look-another-way) (headset-reseat split, `stand_zero` vs functional-hinge separation, quiet-gated standing anchors, bend/splay/torque/nullspace audits, orbiting-`p_hmd` gaze + `tau`/`Slerp`/`R_lin` contracts, single-toggle A/B with `0.0` `R12` parity, body+arm mirror / long-session drift / physical slip-slot verification, plus the four Phase-2 traps below).
- **NO** raw controller-on-floor touch as an exact floor anchor (shell-to-tracking-origin offset varies by controller model and grip orientation and is unknown without a per-controller CAD model; floor touches are only a coarse cm-scale sanity cue, never a mm-accurate floor reference).
- **NO** isolated approximation fixes without a hidden bias-cancellation audit (e.g., removing `Sig28` squat over-curving unmasks opposing rigid-contact `R2_LEG` floor pull in free-bone FTS; always inspect both coupled ends before accepting or rejecting a partial fix).
- **NO** yaw-only SVF slip/drift checks without upright `g_pcb` pitch/roll tilt-slip checks (yaw-only detectors are blind to pitch/roll strap shifts such as `user1_134508` Squat #1 `R_TH`; pair yaw-plane SVF with yaw-invariant upright `g_pcb` tilt-slip detection).
- **NO** short-clip-only or body-only drift-gate verification (multi-minute `> 150 s` `spline_t0` branches can silently bypass short-clip gates and fabricate `14-19 deg` fake arm drift as on `083107`; always verify zero-drift blocking and genuine-drift unlock on BOTH body and arm multi-minute branches).

---

## 7A. Complete Experiment & Failed-Test Ledger

### 7A.1 Full Experiment & Verification Ledger

All checks tested across Stage 1, Stage 2, Stage 3, and reconciliation checks (`scripts/update_checks/`) are recorded honestly - including ruled-out hypotheses, low-impact terms, traps, and partial/reconciled outcomes.

| Experiment / Test | Status | Key Quantitative Result | Conclusion / Action |
|---|---|---|---|
| `imu_adj_rot` vs `imu_raw_rot` pairing | `TRAP / NO-GO` (`imu_adj_rot`) / `WIN` (`imu_raw_rot`) | `imu_adj_rot` blows up shin walk RMS `0.31-0.35 -> 2.18-2.23 m/s^2` and flips `u_ua2el.y` `-10.2..-18.6 -> +1.0..+12.3 cm` (`10/10` arms, `12/12` shins). | Always pair `imu_lin_acc` with `imu_raw_rot + Ry(+psi)`. |
| `R_wa` vs `R_hp` on `hipLength = 0.04 m` | `TRAP / NO-GO` (`R_wa`) / `WIN` (`R_hp`) | Erroneous `R_wa` falsely raises both ankles `+1.67..+2.07 cm` (med `+1.85 cm`) on deep bends (`stage1/w3_closure`). | Rotate `-hipLength` by `hipBone` (`R_hp`) per `Bone.kt:14-36,158-164`. |
| ZOH async timing (packet repeats during motion) | `RULED OUT` | `0/~3000` repeats (`1` in `040657 L`) -> **`0 cm`**. | Cannot explain shin forward offset. |
| Shin internal `tau_int` / inter-tracker `tau_rel` | `RULED OUT` / `LOW IMPACT` | `tau_int`: `0..+4 ms` on `12/12` (`< 0.6 cm`); `tau_rel`: `-8..+4 ms` (`< 3%` RMS gain, `< 0.5 cm`). | Cannot explain `~10-13 cm` shin forward offset. |
| Filter cutoffs `1.5-10 Hz` (linear zp before `d2`) | `WIN` | All cutoffs keep shin `F = -5.0..-9.7 cm`, `L.R > 0`, `R.R < 0` (`< 1-2 cm` shift). 36 arms: `1.5 Hz` `r_xz` med **`0.9625`** (`rms 0.4262 m/s^2`) vs `3.5 Hz` `0.8572` (`rms 1.1000 m/s^2`); raw 200 Hz `36.9-83.9 m/s^2`. | Use `1.5 Hz` for arms, `3.5 Hz` for legs; never drop raw overlays. |
| `proj(LP(R))` (filter quaternion & renorm before `d2`) | `TRAP / NO-GO` | **`2.0-2.5x` worse** arm 3D RMS (`0.54-1.12` vs `0.33-0.58 m/s^2`). | Filter `p`, `R`, `a` linearly before differentiating. |
| Thigh-side leak into shin offset | `RULED OUT` / `LOW IMPACT` | Locking `u_th` keeps shin `F = -7.3..-10.5 cm` (`< 1-2 cm` shift). | Not the cause of shin forward offset. |
| Accelerometer scale `0.9-1.1` | `LOW IMPACT` | Shifts shin `F` by only `0.7 cm`. | Minor; not the primary forward-offset driver. |
| `12-DOF vs 2-DOF fixed-ankle` | `RECONCILED` (no separate `12-DOF` run in `microscope_v2/`) | Within `microscope_v2/`, no standalone `12-DOF vs 2-DOF` artifact exists. Tested instead: `vert_dF0` vs `footShift_5cm` vs `free_rigid` (`walk 0.271/0.249/0.241 m/s^2`, `bend 1.50/1.16/0.91 cm/s`) and `4-DOF` bilateral ankle closure vs `1-DOF` symmetric `dF` (Check A: `4-DOF` ill-conditioned on `stand | bend`). | Do NOT cite unverified `12-DOF`/`2-DOF` numbers; rely on `vert_dF0 / footShift_5cm / free_rigid` + Check A closure test. |
| Floating floor pushing knees off thighs | `RECONCILED` | Varying `dF` `0..10 cm` moves `dy_ank (L-R)` by only `0.23-0.38 cm` and ankle sep `1.0-2.2 cm`; common-floor vs free-Y differs `<= 0.3 cm` in `dF` (`0.00 cm` `rms_3d`). | Floating floor does **NOT** create `dF`; it only masks the persistent `+3.45..+4.45 cm` L/R bend asymmetry. |
| Stock `disp_xz` (horizontal drift metric) trap | `TRAP / NO-GO` | Short-clip zero-offset Stock model hides leg tilt and ankle-height errors behind low horizontal foot drift. | Strictly ruled out as a headline or comparison scoreboard. |
| Hardcoded `41.94 cm` forearm/controller grip | `TRAP / NO-GO` (fixed literal) / `WIN` (fitted `d_eff`) | Canonical `lowerArm + hypot(3.5, 13.0) = 41.90 cm` (`41.94 cm` prior) is `+3..+8 cm` longer than 18-rec med accel-fitted `d_eff = 37.21 cm L / 37.00 cm R` (`+0.19..+0.41 m/s^2` RMS cost). | Fit `d_eff` per user/capture instead of hardcoding `41.94 cm`. |
| `1.5 Hz` fast-curl chord shortening | `PARTIAL` (known trade-off) | On `062741` `25.15-27.33 s`, `1.5 Hz` chord cut hits **`2.16 / 2.23 cm` p95** (`-2.21 / -2.46 cm` signed min) vs **`0.27-0.38 cm`** calm (`Bend 1` / `9.50 s`, **`~6x`** larger); Stage 1 notes `1.8-6.0 cm` on fast curls. | Keep `1.5 Hz` for calm/general arm calibration; flag fast curls separately. |
| Floor-projected yaw at deep bend pitch | `TRAP / NO-GO` / `WIN` (3D swing-twist) | At `65-72 deg` pitch, `sec(phi)` blows up yaw IQR `1.98-3.93x` (`CHEST`) and up to `5.63x` (`L_TH`). | Use 3D swing-twist everywhere. |
| `072519` diagonal reach (`15.10-17.40 s`) | `WIN` (quarantine) | Max chest tilt **`94.26 deg`**, hand `dy -19.8..+45.3 cm`. AM body heading hits **`+5.566 deg`** (highest of all `17` primary), AM chest `az(AM - MC) = +5.02 deg`. | Always quarantine asymmetric reaches from symmetric ski bends. |
| `051622` `9.13 g` mechanical spike | `WIN` (quarantine) | Raw `.slimebin` frame **`3749`**, `t = 23.0771 s`, `R_SH` **`89.54 m/s^2`** (`9.13 g`), packet `age_ms = 3.31 ms` (passes freshness). | Mask `[22.7, 23.6] s` explicitly; freshness checks alone miss impacts. |
| `w-verify` Check A (`062741` ankle-pivot-back & thigh-free knee) | `RECONCILED` | `dF - 5 = +6.87 L / +5.34 R cm` on `062741` (mean `+6.11 cm`), matching `6.0-6.6 cm` (`6.4-6.8 deg`); same residual on `011126` & `040657`. `0 -> 5 cm` cuts walk RMS `~34-37%`. | Total `dF` vs `dF - 5` convention split; residual `+5-6 cm` stays `Unresolved`. |
| `w-verify` Check B (`011126` pelvis local vs room yaw) | `PARTIAL` | `011126`: AM room `+1.705 deg`, `HIP` `MC - AM = +1.01 deg` (raw `AM - MC = +1.13 deg`) - no exact `3.5 deg` cancellation. Opposite-sign cancel DOES occur on `051622`, `091304`, `062741`. | Rightward AM tendency confirmed (`11/17`, med `+1.705 deg`); `L_UA/R_UA` `+40.63/-32.56 deg` is pure `+Y` axial yaw ref mismatch. |
| `w-verify` Check C (`062741` `~90 deg` bent-elbow reach) | `WIN` (`CONFIRMED`) | `17 cm` vs `13.46 cm` -> `55.25` vs `52.38 cm` bent-elbow reach (`+2.87 cm`). `25.15-27.33 s` fast curls mix `122.8 cm` walk, `81.7 deg` turn, and `~6x` chord cut vs `Bend 1` / `9.50 s`. | Origin mismatch + walk/turn contamination + `1.5 Hz` chord cut explain messy fast curls. |

### 7A.2 Verified Reconciliation Checks A, B, and C

#### Check A: `062741` Ankle-Pivot-Back & Thigh-Free Knee (+ `011126`, `040657`) - `RECONCILED`

Stage 2 `free_rigid` reports **total** `dF` (which includes canonical `footShift = -5.0 cm`). Subtracting `footShift` leaves `dF - 5` of `+6.87 L / +5.34 R cm` on `062741` (mean `+6.11 cm`), matching `6.0-6.6 cm` (`atan2(5.34..6.87, 49.49) = 6.16..7.90 deg`).

| Rec | Side | `free_rigid` `dF` (cm) | `dR` (cm) | `L_U` (cm) | `dF - 5` (cm) | `atan2(rem5, 49.49)` (deg) | `atan2(dF, 42)` (deg) | Walk RMS `v0 / fs5 / free` (m/s^2) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `062741` | L | 11.87 | -5.07 | 35.95 | +6.87 | 7.90 | 15.78 | 0.3002 / 0.2695 / 0.2401 |
| `062741` | R | 10.34 | +3.83 | 40.82 | +5.34 | 6.16 | 13.83 | 0.2591 / 0.2184 / 0.2036 |
| `011126` | L | 12.90 | -10.05 | 35.57 | +7.90 | 9.07 | 17.07 | 0.3122 / 0.2941 / 0.2773 |
| `011126` | R | 8.23 | +8.50 | 40.13 | +3.23 | 3.73 | 11.09 | 0.2723 / 0.2461 / 0.2420 |
| `040657` | L | 11.52 | -10.29 | 36.08 | +6.52 | 7.51 | 15.34 | 0.2612 / 0.2163 / 0.1817 |
| `040657` | R | 10.07 | +7.45 | 39.62 | +5.07 | 5.85 | 13.48 | 0.2602 / 0.2023 / 0.1812 |

- **Walk RMS drop (`~37%`):** With planted-bend `u_ank` fixed on `062741`: at `(L_U=42, dR=0)`, `0 -> 5 cm` drops `29.1% L / 38.8% R` (mean `34.0%`), `0 -> 6 cm` drops `34.1% L / 45.3% R` (mean `39.7%`); at `(L_fr, dR_fr)`, `0 -> 5 cm` drops `34.9% L / 39.8% R` (mean `37.4%`), and `5 -> 8.5 cm` drops another `30.7% L / 34.0% R`. Joint-refit `v0 -> free` drops `20.0% / 21.4%` (`062741`), `11.2% / 11.1%` (`011126`), `30.4% / 30.4%` (`040657`).
- **Closure & floor caveat:** A `4-DOF` bilateral ankle-separation closure fit over `stand | bend` is **ill-conditioned** (`062741`: `34.67 / 45.31 cm`; `040657`: `-0.52 / +8.44 cm`), and even a `1-DOF` symmetric `dF` fit swings widely (`062741 +21.31`, `011126 +13.17`, `040657 +3.71 cm`). Common-floor vs free-Y differs `<= 0.3 cm` in `dF` (`0.00 cm` `rms_3d`). Under canonical `dF = 5.0 cm`, `dy_ank (L-R)` is `+3.45 cm` (`062741`), `+3.46 cm` (`011126`), `+4.45 cm` (`040657`); varying `dF` `0..10 cm` changes `dy_LmR` by only `0.23-0.38 cm`. Unconstrained walk accel alone recovers the same `dF = 10-13 cm`.

#### Check B: `011126` Pelvis Local-Mount vs Room-Yaw + 17-Primary AM Tendency - `PARTIAL`

- **`011126` pelvis breakdown:** AM `stand_anchor_hmd_yaw_right = +0.609 deg`, `psi_body0_right = +2.314 deg`, **`fitted_body_right_of_anchor = +1.705 deg`**. `HIP` local geodesic diff `1.82 deg`; `MC - AM = +1.01 deg` (stage3; raw stand `R_raw_st @ R_mount`: `MC 59.10` vs `AM 60.22 deg`, `AM - MC = +1.13 deg`). `MC CHEST - HMD`: stand `-0.06`, bend `+3.73`, walk `+10.61 deg`. Exact `~3.5 deg` cancellation does **NOT** occur on `011126` (`+1.71` vs `+1.01`, sum `+0.70 deg`); opposite-sign cancellation **does** occur on `051622` (`+4.43` vs `-2.82`), `091304` (`+3.35` vs `-2.17`), and `062741` (`+2.73` vs `-4.18`).
- **17 primary captures (excl. `040823`):** AM room heading `11/17` rightward (`6/17` left), mean **`+1.362 deg`**, med **`+1.705 deg`**, IQR **`3.540 deg`** (`[-0.807, +2.733]`), range **`[-2.038, +5.566] deg`**. Per-bone local `az(AM - MC)` (`+ = AM more right`):

| Bone | `n+` (of 17) | Mean (deg) | Median (deg) | Min (deg) | Max (deg) | Geo `SO(3)` med (deg) |
|---|---:|---:|---:|---:|---:|---:|
| `HIP` | 9 | +0.79 | +0.32 | -3.82 | +10.16 | 2.75 |
| `WAIST` | 7 | -0.60 | -0.99 | -6.28 | +6.89 | 2.27 |
| `CHEST` | 16 | +2.03 | +1.94 | -0.30 | +5.02 | 2.26 |
| `L_TH` | 5 | -1.23 | -0.73 | -7.82 | +9.33 | 2.56 |
| `R_TH` | 5 | -1.87 | -2.38 | -10.94 | +8.14 | 3.19 |
| `L_SH` | 7 | -1.63 | -1.50 | -8.98 | +8.46 | 3.04 |
| `R_SH` | 4 | -3.09 | -3.25 | -12.72 | +7.15 | 4.27 |
| `L_UA` * | 17 | +39.67 | +40.63 | +33.78 | +49.83 | 40.61 |
| `R_UA` * | 0 | -32.47 | -32.56 | -42.75 | -25.84 | 33.12 |

*\* `L_UA/R_UA` note: `up_axis_in_bone` matches closely on `011126` (`L_UA: [0.011, 0.991, 0.134]` AM vs `[0.017, 0.993, 0.115]` MC). The `33-41 deg` gap is pure axial yaw around `+Y` (`rotvec_mc_to_am`: `L_UA [-1.58, -41.04, -5.50]`, `R_UA [-5.58, +33.59, +8.97] deg`) from a humeral neutral yaw reference mismatch, not board tilt.*

#### Check C: `062741` `~90 deg` Bent-Elbow Reach & Fast-Curl Distortion - `CONFIRMED`

- **Reach geometry (`nikki`):** `upperArm=31.43`, `lowerArm=28.44`, `handY=3.50`, `handZ=13.00 cm` -> `hypot(3.50, 13.00) = 13.46 cm`, `lowerArm + 13.46 = 41.90 cm` (`41.94 cm` prior). A `17.0 cm` offset exceeds `13.46 cm` by `+3.54 cm` (`lowerArm + 17 = 45.44 cm`), giving `90 deg` bent-elbow shoulder-to-controller reach **`55.25 cm`** vs **`52.38 cm`** (`+2.87 cm`; straight-arm canonical `73.33 cm` vs `062741` calm-stand `72.54 L / 71.87 R cm`). Stage 2 accel-fitted `d_eff` on `062741` is **`35.68 L / 34.22 R cm`** (18-rec med `37.21 L / 37.00 R cm`).

| Window (s) | HMD disp / path XZ (cm) | HMD yaw span (deg) | HMD `v_xz` max (m/s) | Hand `v` max L/R (m/s) | Ctrl `w` max L/R (deg/s) | `1.5 Hz` chord cut p95 L/R (cm) | Elbow flex L/R (deg, `41.9 cm`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `stand` (0.5-3.5) | 0.6 / 6.5 | 1.3 | 0.08 | 0.44 / 2.58 | 265.8 / 455.3 | 0.31 / 1.46 | - |
| `bend_1` (4.75-8.88) | 2.8 / 44.8 | 2.6 | 0.82 | 0.60 / 0.67 | 224.6 / 429.4 | 0.33 / 0.36 | 73-144 / 74-147 |
| `around 9.50` (9.0-10.0) | 13.5 / 13.6 | 1.1 | 0.79 | 0.49 / 0.32 | 107.6 / 240.7 | 0.38 / 0.27 | 16-63 / 30-63 |
| `bend_2` (11.57-15.44) | 10.6 / 37.4 | 1.7 | 0.67 | 0.67 / 0.63 | 186.0 / 116.0 | 0.17 / 0.20 | 63-137 / 75-140 |
| `fast_curl` (25.15-27.33) | **122.8 / 131.0** | **81.7** | **1.42** | **3.61 / 4.24** | **593.8 / 542.1** | **2.16 / 2.23** | 24-136 / 24-140 |

- In `25.15-27.33 s`, raw unique-update hand speed peaks at `4.51 L / 5.63 R m/s` (`1 L / 2 R` frames `> 4.5 m/s`, `dt` `5.00-9.66 ms`), and `1.5 Hz` LP chord shortening hits **`-2.21 / -2.46 cm` signed min** (**`~6x`** `Bend 1` / `9.50 s`).

### 7A.3 Provenance Note on Raw Chat Log Search

Searching the archived raw ChatGPT transcript (`167,359 B`, `502 lines`) returned zero exact hits for `thigh-free`, `floating floor`, `13.46`, `9.50`, `25.15`, `37%`, and `6.6` (earlier `6.0`, `6.8`, `Bend 1`, and `3.5 deg` hits refer to prior Dec 13/14 rounds). All three checks (A, B, and C) were therefore independently verified directly from the raw `.slimebin` recordings and Stage 1/2/3 JSON outputs.

---

## 7B. Nikki's Design & Backlog Questions (Plain-English Answers)

1. **Should feet be planted as a real constraint in Auto-Mount / proportions / reference? (Backlog)**
   Current `CalibMapResiduals.kt:2342-2344` omits `footShift` and applies `alphaFl` only as a post-solve floor tie-in, rather than enforcing a rigid planted-sole constraint during estimation. As Check A showed, a floating floor does **not** cause the forward `dF` offset; it masks the persistent `+3.45..+4.45 cm` L/R deep-bend ankle height asymmetry (`dy_ank`). Adding a genuine planted-foot constraint is a clean future backlog item, **provided** it accounts for `footShift`, bowed `dR`, and real L/R posture asymmetry instead of forcing symmetric ankle heights on an asymmetric squat.

2. **Is walking necessary to expose leg shape (`footShift` + bow `dR`), or is ski pose alone enough?**
   **Walking is needed** for reliable `dR` and `dF` identification. On static `stand | bend` windows alone (Check A), bilateral hip-thigh ankle-separation closure is ill-conditioned for 4-DOF `(dR, dF)` (`062741: 34.67 / 45.31 cm`, `040657: -0.52 / +8.44 cm`), and even 1-DOF symmetric `dF` swings wildly (`+21.31`, `+13.17`, `+3.71 cm`). Unconstrained walking acceleration consistently recovers both `dF` (`10-13 cm`) and bowed `dR` (`-7.0 / +6.9 cm` med), while planted ski bends anchor the outer-front ankle pivot and measure L/R depth asymmetry.

3. **Why do fast curls look messy in the elbow camera?**
   Three effects stack together on `062741` `25.15-27.33 s` (Check C): (a) **walking and turning contamination** (`122.8 cm` HMD displacement, `81.7 deg` yaw span, `1.42 m/s` max HMD speed), (b) **controller origin / grip length mismatch** (`41.90/41.94 cm` prior or `45.44 cm` at `17 cm` vs fitted `d_eff = 35.68 / 34.22 cm`, plus clavicle slide in forward view), and (c) **`1.5 Hz` low-pass chord shortening** (`2.16 / 2.23 cm` p95, **`~6x`** calm bends at `0.27-0.38 cm`).

4. **What about the global Auto-Mount vs Microscope rightward tendency across the 17 primary captures?**
   Auto-Mount's fitted body heading lands rightward of the calm-stand HMD anchor on **`11/17`** primary captures (`6/17` left): mean **`+1.362 deg`**, median **`+1.705 deg`**, IQR **`3.540 deg`** (`[-0.807, +2.733]`), range **`[-2.038, +5.566] deg`**, peaking on `072519` (`+5.566 deg`, asymmetric diagonal reach). Locally, `CHEST` shifts `+1.94 deg` right of Microscope median (`16/17` positive). Exact optimizer root-cause debugging inside Auto-Mount is explicitly reserved for the next phase.

---

## 8. Appendix: Optional Future Experiments & Backlog (Non-Blocking)

- **O1 (High-value 5-s bench check):** Rigid-pendulum swing test on one SmolBrain `ICM45686` shin tracker to conclusively confirm whether the residual `+5.0 cm` forward shin offset beyond `footShift = -5 cm` is pure human biomechanics/pivot geometry or contains any subtle firmware/driver dynamic term.
- **O2 (Optional capture):** Stationary-ankle multi-direction ski-bend recording (outward, forward, inward, one leg still / one down) to directly observe ankle rocker and right-shin `3-6 Hz` tremor.
- **O3 (Optional capture):** Wide-knee ('horse yoga') and intentional inward-knee ski bend; locked-spine vs horizontal-gaze vs chin-tuck bend; fresh T-pose to expose resting shoulder-to-shoulder offset directly; physical ruler check of knee-tracker-to-ankle-pivot distance (~42 cm).
- **O4 (Backlog only, outside Microscope scope):** `ref_v5` `is_lying` predicate (`tools/offline_pose_reconstructor.py:7165-7177`) triggers during deep ski bends; logged for future `ref_v5` maintenance only.

## 9. Reproducible Artifacts Index

All packaged outputs live self-contained inside this `gemini-version/` directory:

- **Reports (`results/reports/`):**
  - [STAGE1_CONTRADICTION_DISSECTION_REPORT.md](results/reports/STAGE1_CONTRADICTION_DISSECTION_REPORT.md)
  - [FINAL_COMPLIANCE_AUDIT.md](results/reports/FINAL_COMPLIANCE_AUDIT.md)
  - [NIKKI_REQUIREMENTS_CHECKLIST.md](results/reports/NIKKI_REQUIREMENTS_CHECKLIST.md)
  - [verify_checks_abc.md](results/reports/verify_checks_abc.md)
- **Data JSONs (`results/data/`):**
  - [stage1_summary.json](results/data/stage1_summary.json)
  - [all17_unified_results.json](results/data/all17_unified_results.json), [legs_all17.json](results/data/legs_all17.json), [arms_torso_all17.json](results/data/arms_torso_all17.json)
  - [all17_vs_automount.json](results/data/all17_vs_automount.json), [automount_all17_raw.json](results/data/automount_all17_raw.json), [am_parity_check.json](results/data/am_parity_check.json)
  - [verify_checks_abc.json](results/data/verify_checks_abc.json)
  - Supporting Stage 1 JSONs in `results/data/stage1/` (`w1_shin_results.json`, `w2_arm_results.json`, `step1_segments.json` .. `step4_edges.json`)
- **Final Figures (`results/plots/`):**
  - [fig1_body_map_011126_and_17rec.png](results/plots/fig1_body_map_011126_and_17rec.png)
  - [fig2_shin_planted_vs_swing_reconciliation.png](results/plots/fig2_shin_planted_vs_swing_reconciliation.png)
  - [fig3_arms_gopro_and_raw_vs_filtered.png](results/plots/fig3_arms_gopro_and_raw_vs_filtered.png)
  - [fig4_legs_torso_closure_and_072519.png](results/plots/fig4_legs_torso_closure_and_072519.png)
  - [fig5_all17_consistency_and_automount.png](results/plots/fig5_all17_consistency_and_automount.png)
- **Stage 1 Diagnostic Figures (`results/plots/stage1/`):**
  - Shin: `shin_pcb_and_timing_sweep.png`, `shin_position_body_map.png`, `shin_swing_vs_bend_accel_overlay.png`
  - Arms: `arm_bidirectional_chain_closure.png`, `arm_elbow_camera_dissection.png`, `arm_raw_vs_filtered_and_tau.png`
  - Closure: `closure_bilateral_knees_and_twist3d.png`, `closure_lr_leg_asymmetry_breakdown.png`, `closure_neck_chest_and_shoulders.png`
- **Scripts (`scripts/`):** See [README.md](README.md) for the complete script-to-output table, including [AmRunner.java](scripts/am_runner/AmRunner.java) (SHA-256 verified against `SlimeVR-Server/dist/slimevr.jar` @ `82cbc6d84`).
- **Archived legacy viewer (`viewer/`):** Offline HTML oscilloscope viewer kept separately as a legacy archive and not part of this Markdown handbook.
