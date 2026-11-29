# Zero-Setup Full Auto-Discovery Feasibility Study (Blind Tracker ID, Mounting, Proportions & Heading)

**Corpus & Experimental Scope:** Evaluated across all `21` curated real high-rate recordings in `sessions_highrate/` (`4,536,773` frames, `28,960.45 s` / `8.04 hr`, `70.6-163.7 Hz`, `0` dropped frames; see [etalon/README.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/etalon/README.md)) plus a `30`-run cross-check across diverse body sizes (`133.3-229.6 cm` ankle-to-head, `L_sn/L_th` `0.92-1.29`) using `120 Hz` CMU MoCap BVH clips via [sim_physical_imu.py](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/tools/sim_physical_imu.py). Ground truth comes from calibrated `.meta.json` `boneOffsets` (`19/21` valid sessions; excluding unfinished default `095645` and un-reset railed `034031`) and [offline_pose_reconstructor.py](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/tools/offline_pose_reconstructor.py) `L_mount` + `.ref.npz` yaw polish. All blind trials inject fresh Haar-random `SO(3)` strap rotations, uniform `[-180, +180) deg` independent tracker world yaw offsets, and random slot permutations, with zero changes to `SlimeVR-Server/`.

---

## Executive Decision Summary

| Question | Empirical Verdict | Hard Physical Limits & Numbers |
|---|---|---|
| **1. 100% Blind Tracker Auto-ID (`6T/7T/9T`)?** | **YES for any active/mixed movement >= 60 s (`98.8-100.0%`), NO while remaining purely seated (`28-38%`)** | `A_walk`/`D_guided`/`C_bend`: **`99-100%` exact full-body ID** across `9T`, `9T_nohands`, `7T`, `6T`. Excluding `B_sit_only`, Hybrid Physics+AI reaches **`98.8%` exact (`100%` bone tier)** at `60 s`. Fails during motionless/pure sitting (`28-38%` exact) and when hip yaw RMS `< 2 deg/s` (`33.9%` L/R leg). |
| **1b. Does Lightweight ML/AI Help Blind Auto-ID?** | **YES for bone tiers in `15-30 s` & calm play (`+7..16 pp`), NO for breaking L/R mirror symmetry** | A `35,241`-param Set-MLP + `5,889`-param Edge-Net (`21`-fold LOSO-CV) lifts **`A_calm` bone-tier ID from `77.0%` -> `93.4%`** (`9T`), **`15 s` `6T` tier ID from `69.9%` -> `80.8%`** (`n=73` incl. sitting; active `n=57`: `87.7% -> 94.7%`), using `SO(3)`-invariant gravity posture changes and correlations. However, without physics `w_signed` lever arm, symmetric neural ID gets **`52.2%` L/R leg** (and unmirrored training collapses **`58.7% -> 24.9%`** under L/R mirror flip). |
| **2. Skip Manual Proportions & Mounting ("just move freely for 2 min")?** | **NO for lower-body lengths & torso without a floor-drop bend/squat; YES for floor-calibrated HMD prior + progressive refinement** | Casual walking (`Regime A`) has `sv2 = 5.4 < 20`: forcing ungated proportions IRLS shrinks eye height by **`15.8-24.2 cm`** (`med`) due to heel-to-toe roll. With conditioning gate (`cond_ok`), `Regime A` only updates **arms** (`L_ua 2.7-3.4 cm`, `L_la 2.2-3.2 cm`) and **head/neck** (`1.1-2.1 cm`). Furthermore, **`12/21` (`57%`) raw VR sessions have `+56.7 to +78.7 cm` Guardian floor offsets**, breaking naive `t=0` HMD height scaling by `+57-79 cm` if floor is uncalibrated. **One 10-15 s squat/bow + 3 steps (`Regime D`)** drops `cond_ok` torso error from `4.9-7.5 cm` (`9.5 cm` CMU) -> `2.3 cm` (`1.3 cm` w/ `strict_shin`), `L_th` -> `1.5-1.8 cm`, and core mounting yaw from `5.9-13.0 deg` across `A/B` -> `2.6-8.7 deg` (`0.48-0.57 deg` MAE with dedicated `ContinuousMountingCalibrator` Ski-squat). |
| **3. Persistent Calibration Friction Eliminated?** | **Minimal 10-15 s Guided Move replaces 3 separate calibration flows** | Users can drop right in at `t = 0 s` with floor-corrected priors, auto-ID all trackers silently as soon as `SNR_LR >= 15` (`99.7-99.8%` exact!), or run **1 single `10-15 s` guided move** (`3 steps + 1 bow/squat + bend elbows`) that solves **all 3 simultaneously (Tracker ID + Mounting + Proportions)**. |

---

## Pillar 1: Blind Auto-Body-Part Identification (`9T`, `9T_nohands`, `7T`, `6T`)

### 1.1 Pure-Physics `SVF4` + HMD + Arm-Sphere Sweep (`1,833` Blind Trials, `30-180 s`)

Across `532` stratified windows from all `21` recordings (`30 s`, `60 s`, `120 s`, `180 s`; tested across `9T`, `7T`, `6T`, and `237` `9T_nohands` windows where SteamVR controllers were active so controller usage can be ablated), the rotation-invariant `zpSVF4` (`4.2 Hz`) + HMD neck-pivot coupling + active-motion elbow sphere + tree DFS solver achieved:

**Table 1: Exact Full-Body ID `%` / Left-Right Leg Separation `%` (Pure Physics, `n = 1,833` trials)**

| Regime | Config | `30 s` | `60 s` | `120 s` | `180 s` | Overall (`ex / LR`) |
|---|---|---:|---:|---:|---:|---|
| **`A_walk`** (casual walk/turns, no squats) | `9T` | `100% / 100%` | `100% / 100%` | `100% / 100%` | `100% / 100%` | **`100.0% / 100.0%`** (`n=93`) |
| `A_walk` | `9T_nohands` | `100% / 100%` | `100% / 100%` | `100% / 100%` | `100% / 100%` | **`100.0% / 100.0%`** (`n=56`) |
| `A_walk` | `7T` / `6T` | `100% / 100%` | `100% / 100%` | `100% / 100%` | `100% / 100%` | **`100.0% / 100.0%`** (`n=93`) |
| **`C_bend`** (casual + bends/raises) | `9T` / `7T` | `96% / 100%` | `100% / 100%` | `100% / 100%` | `100% / 100%` | **`99.0% / 100.0%`** (`n=100`) |
| `C_bend` | `6T` / `9T_nohands` | `100% / 100%` | `100% / 100%` | `100% / 100%` | `100% / 100%` | **`100.0% / 100.0%`** (`n=100/60`) |
| **`D_guided`** (squat + walk + arms) | `All 4` | `100% / 100%` | `100% / 100%` | `100% / 100%` | `100% / 100%` | **`100.0% / 100.0%`** (`n=100`) |
| **`B_sit_stand`** (chair sit + stand) | `9T` | `77% / 82%` | `96% / 96%` | `100% / 100%` | `100% / 100%` | **`91.5% / 93.0%`** (`n=71`) |
| `B_sit_stand` | `7T` / `6T` | `82% / 82-91%` | `96% / 96%` | `100% / 100%` | `100% / 100%` | **`93.0% / 93.0-95.8%`** (`n=71`) |
| **`A_calm`** (standing talk/weight-shift) | `9T` | `68% / 72%` | `92% / 92%` | `77% / 77%` | `80% / 80%` | **`79.4% / 80.9%`** (`n=68`) |
| **`B_sit_only`** (entirely seated) | `9T` / `7T` / `6T` | `16% / 16-20%` | `20-36% / 20-36%` | `32-56% / 32-56%` | `44-60% / 44-64%` | **`28.0% / 37-38%`** (`n=100`) |

Key findings on tree discovery & `9T_nohands`:
- **Per-bone accuracy excluding `B_sit_only` (`n=432` active/mixed windows):**
  - `9T`: `HIP 97.7%`, `WAIST 98.1%`, `CHEST 98.8%`, `L_TH 96.3%`, `R_TH 98.1%`, `L_SH 96.5%`, `R_SH 98.1%`, `L_UA 99.1%`, `R_UA 98.6%`. Top rare confusions are `L_SH <-> L_TH` (`1.9%`) and `L_TH <-> HIP` (`1.2%`) in ultra-quiet `30 s` `A_calm` clips.
  - `7T`: `96.3%` (`L_SH`) to `99.5%` (`CHEST`). `6T`: `97.5%` (`L/R_TH`, `L_SH`) to `99.8%` (`CHEST`).
  - Including `B_sit_only` (`n=532`), per-bone `9T` accuracy drops to `86.1-88.0%` on legs (`L_TH<->R_TH 6.0%`, `L_SH<->R_SH 5.8%`, `HIP 89.1%`, `CHEST 96.8%`).
- **Optical / Zero-Controller `9T_nohands` (`A_walk`/`C_bend`/`D_guided`):** Removing both hand controllers still yielded **`100.0%` exact full-body ID** because `CHEST -> L_UA` vs `CHEST -> R_UA` shoulder lateral lever arms (`~35.5 cm` wide) break upper-arm L/R symmetry when torso rotates (`snr_ua >= 6`). Notice an earlier bug caught during development: subsampling stationary 120s windows uniformly diluted brief 10-12s arm gestures; active-motion filtering (`speed > 0.15 m/s` or `> 9 cm` from median) plus prioritizing chest-shoulder lever arm over sub-cm noisy sphere residuals eliminated the `L_UA/R_UA` swaps cleanly.

### 1.2 What Physically Breaks Left vs. Right Leg Symmetry?

In pure straight standing, stationary sitting, or purely symmetric forward/back squats, left and right legs are exact sagittal mirrors (`a_L = a_R`, `u_{hip->L} = (0, -y, z)` up to lateral spacing). Across all `1,833` trials, Left vs. Right leg separation depends exclusively on **hip yaw rotation / lateral lever-arm acceleration (`a_R - a_L = alpha_hip x (r_R - r_L) + omega_hip x (omega_hip x (r_R - r_L))`)**:

| Hip Yaw Speed RMS `omega_hip_y` | Trials (`n`) | Leg L/R Exact `%` | Median `|w_signed|` (True `~22-26 cm`) | Median `SNR_LR` | Physical Interpretation |
|---|---:|---:|---:|---:|---|
| `0.0 - 2.0 deg/s` | `357` | **`33.9%`** | `4.5 cm` | `1.0` | **Symmetric / dead zone** (pure sitting or frozen standing; `L<->R` indistinguishable) |
| `2.0 - 5.0 deg/s` | `300` | **`91.3%`** | `20.9 cm` | `15.3` | **Transition band** (1-2 casual head/hip turns or slight weight shift) |
| `5.0 - 10.0 deg/s` | `563` | **`98.9%`** | `22.2 cm` | `36.5` | **Normal VR room motion / turning** (fully separates hip width) |
| `10.0 - 20.0 deg/s` | `457` | **`99.8%`** | `22.3 cm` | `52.0` | **Active walking / turning** |
| `>= 20.0 deg/s` | `156` | **`100.0%`** | `20.0-21.4 cm` | `60.2-70.5` | **Crisp rapid turns** |

Self-gating via `SNR_LR`: **`SNR_LR < 3.0`** (`n=312`) -> **`24.7%` L/R** (`100%` unreliable); **`8.0 - 15.0`** (`n=159`) -> **`93.1%`**; **`SNR_LR >= 15.0`** (`n=1,252`) -> **`99.7%` (`15-30`) to `99.8%` (`>= 30`)**. Thus **blind auto-ID knows with >99.7% certainty when Left/Right is physically locked versus when it must wait or ask for a step/turn.**

### 1.3 Pure Physics vs. Lightweight Neural/ML vs. Hybrid (`21`-Fold LOSO-CV, `15-120 s`)

To evaluate Nikki's question on whether a tiny ML model can speed up `15-30 s` ID, assist on low-accel posture changes, or break L/R symmetry, we ran strict **21-Fold Leave-One-Session-Out CV** (`358` windows across `15 s, 30 s, 60 s, 120 s` -> `1,230` blind trials across `9T, 9T_nohands, 7T, 6T`) comparing:
1. **Pure Physics (`SVF4` Tree + HMD + Hand Sphere + `w_signed`)**
2. **Standalone `SetRoleClassifier`** (`35,241` params, `< 0.2 ms` CPU inference: `SO(3)`-invariant single-tracker dynamics, gravity posture excursion relative to quiet & tall-HMD frames, tilt/spin ratio, HMD/hand correlations, set z-scores -> Hungarian 1-to-1 assignment, zero `SVF4` edge tree)
3. **Standalone `SetRoleClassifier` + `PairEdgeClassifier`** (`5,889` edge params scoring pairwise correlations + `SVF4` edge features -> local 2-swap assignment)
4. **Hybrid Physics + AI** (fuses `SVF4` tree log-likelihoods with Neural Set-MLP/Edge-Net posture scores weighted down when `SVF4` is active, plus physics `w_signed` L/R symmetry breaking)

**Table 2: Active/Casual Windows Excluding `B_sit_only` (`21`-Fold LOSO-CV: `Exact% / Bone-Tier%`)**

| Config | Method | `15 s` (`n=57/26`) | `30 s` (`n=80/40`) | `60 s` (`n=80/38`) | `120 s` (`n=77/34`) |
|---|---|---|---|---|---|
| **`9T`** | Pure Physics | `86.0% / 86.0%` | **`92.5%`** / `92.5%` | `96.2% / 96.2%` | `96.1% / 96.1%` |
| `9T` | Standalone `SetRoleClassifier` (Tier only) | `- / 73.7%` | `- / 90.0%` | `- / 97.5%` | `- / 89.6%` |
| `9T` | Neural Graph (`Set` + `PairEdge`) Tier | `- / 87.7%` | `- / 95.0%` | `- / 98.8%` | `- / 97.4%` |
| `9T` | **Hybrid (Physics + AI)** | `84.2% /` **`91.2%`** | `88.8% /` **`95.0%`** | **`98.8% / 100.0%`** | **`97.4% / 98.7%`** |
| **`6T`** | Pure Physics | `87.7% / 87.7%` | `93.8% / 93.8%` | `98.8% / 98.8%` | `98.7% / 98.7%` |
| `6T` | **Hybrid (Physics + AI)** | `84.2% /` **`94.7%`** | `90.0% /` **`97.5%`** | **`98.8% / 100.0%`** | `97.4% / 98.7%` |
| **`9T_nohands`** | Pure Physics | `84.6% / 84.6%` | `90.0% / 92.5%` | `100.0% / 100.0%` | `100.0% / 100.0%` |
| `9T_nohands` | **Hybrid (Physics + AI)** | `80.8% /` **`88.5%`** | `87.5% / 92.5%` | **`100.0% / 100.0%`** | **`100.0% / 100.0%`** |

*(Note on `Hybrid` exact `%` at `15-30 s` above: our prototype gated `w_signed` L/R transfer at `snr_lr >= 6.0`, falling back to the neural net's 50/50 guess on symmetric squats in `C_bend`, whereas Pure Physics still recovered `L/R` using weak `w_signed` down to `2 <= SNR < 6`. In deployment, decoupling Tier ID = Hybrid from L/R ID = Physics `w_signed` captures the higher **`91.2-94.7%`** tier score at `15 s` without losing Physics L/R.)*

Where ML helps vs. where physics stops both:
- **Massive ML win on calm upright motion (`A_calm`) & short bursts (`15 s`):**
  On `9T` `A_calm` (`n=61`), Pure Physics achieves **`77.0%`** tier (`62%` at `15 s`, `81%` at `30 s`, `88%` at `60 s`) because low-acceleration talking starves second-derivative `SVF4`. **Hybrid raises `9T` `A_calm` tier ID to `93.4%` (`+16.4 pp`; `81%` at `15 s`, `100%` at `30 s` and `60 s`; `exact 77.0% -> 83.6%`)**, and **`9T_nohands` `A_calm` tier from `83.3% -> 95.8%`**!
- **Limited rescue on pure motionless sitting (`B_sit_only`):** Hybrid lifts `9T` bone tier only `23.4% -> 28.1%` (`6T`: `32.8% -> 39.1%`, Neural Graph `40.6%`; `9T_nohands`: `27.8% -> 44.4%`). Once seated without any stand-up or active kicking under unknown `SO(3)` strap rotations, legs and waist produce almost indistinguishable low-amplitude noise.
- **Standalone ML cannot break L/R leg mirror symmetry on general users (`n=358` `9T` check):**
  - Mirror-symmetric training (`L <-> R` augmented): **`52.2%` L/R leg** overall, **`10.3%` exact L/R pair** when `omega_hip_y < 2 deg/s` (vs. Physics **`83.0%`** overall / **`26.9%`** when `< 2 deg/s`, `99.8%` when `SNR_LR >= 15`).
  - Unmirrored training (raw session habits): `58.7%` L/R on held-out original sessions, **collapsing to `24.9%` L/R when evaluated on sagitally mirrored (`L <-> R`) unseen subjects!** Single-tracker ML only overfits subject-specific stance asymmetry and fails on mirror-opposite users.

---

## Pillar 2: Zero-Input Proportions & Mounting Accuracy

### 2.1 Guardian Floor Pitfall & `t = 0` Anthropometric Baseline

Across our real corpus (`check_floor_and_optical.py`), **raw SteamVR Guardian floor height shifts massively across sessions**:
- `12/21` (`57%`) sessions (`095645..072652`) have `foot_floor_y = +0.567 to +0.787 m` (raw HMD `p92 = 2.056-2.420 m`, floor-corrected `1.435-1.656 m`).
- `9/21` (`43%`) sessions (`034031..103616`) have `foot_floor_y = -0.071 to +0.091 m` (raw HMD `p92 = 1.561-1.636 m`, corrected `1.545-1.674 m`).

**Implication:** Naive `t = 0` scaling from raw HMD `y` without floor calibration fails by **`+57 to +79 cm` (`~40%` stature error)** on over half of real sessions! Even **with** calibrated Guardian floor (`err_t0`), scaling SlimeVR defaults `[neck=10, uChest+chest=32, waist=20, hip=4, L_th=42, L_sn=50, L_ua=26, L_la=26]` (`1.58 m` eye) by `h_eye_est / 1.58` assumes fixed human limb ratios:
- On Nikki (`eye = 163.1-164.5 cm`, longer torso `62.6-63.3 cm` and `L_ua = 31.7-32.2 cm`, near-default legs `41.3-41.8 / 50.8-53.7 cm`), `err_t0` gets `1.0-4.5 cm` on `eye`, **`4.9-7.8 cm` on `torso` (`6.6-8.5 cm` `chest`)**, and **`5.0-6.1 cm` on `L_ua`**.
- On **diverse CMU body morphologies** (`30` clips across `long_mixed`, `squat_bend`, `sit_stand`, `walk`, where torsos are shorter and `L_sn/L_th` spans `0.92-1.29`), **`err_t0` suffers `7.0-9.5 cm` median (`18.1 cm` `p90`) error on `torso`, `19.0-23.3 cm` on `chest`, `5.4-8.3 cm` on `L_th`, and `8.2-10.9 cm` on `L_ua`!**

### 2.2 Proportions Accuracy Across Regimes `A, B, C, D` (`399` Windows, `30-300 s`)

Evaluated `pure_physics` (weak `30 cm` Tikhonov only), `prior_ungated` (running `PhysicsProportionsCalibrator.kt` IRLS unconditionally even when `cond_ok=False`), `prior_gated` (exact `PhysicsProportionsCalibrator` gating: only applies lower-body solve when `stand_found` and `cond_ok`, and arm solve when `arm_ok`), and `strict_shin` (`sv3 >= 11.5` ablation vs. `8.0`).

**Table 3: Proportions Absolute Error `median / p90` (`cm`) by Regime (`n = 391` props-GT-valid windows)**

| Regime (`n`) | Method (`cond% / arm%`) | `eye` | `torso` | `chest` | `waist` | `L_th` | `L_sn` | `hipsW` | `neck` | `L_ua` | `L_la` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A_walk`** (`60`) | `t0_floor_cal` | `3.2/9.3` | `6.0/7.9` | `7.0/8.7` | `2.2/6.8` | `1.4/2.4` | `1.8/2.8` | `0.0/0.9` | `2.4/4.1` | `5.5/6.3` | `2.9/4.0` |
| `sv2_med = 5.4` | `pure_physics` | **`15.8/35.2`** | `7.1/20.5` | `5.3/10.6` | `6.6/16.2` | `5.3/9.8` | `5.5/17.2` | `8.0/8.9` | `2.1/4.0` | `3.4/8.4` | `2.2/8.6` |
| | `prior_ungated` | **`19.9/29.7`** | `11.8/15.5` | `7.1/11.7` | `3.0/10.2` | `3.7/5.9` | `7.3/10.9` | `2.7/4.9` | `2.1/4.0` | `3.4/8.4` | `2.2/8.6` |
| | **`prior_gated`** (`8% / 42%`) | **`4.7/10.2`** | `6.1/8.0` | `6.9/8.8` | `2.2/6.8` | `1.4/2.5` | `1.9/3.2` | `0.0/0.9` | `2.1/4.0` | **`3.4/8.4`** | **`2.2/8.6`** |
| **`A_calm`** (`49`) | `t0_floor_cal` | `4.5/20.8` | `6.6/12.1` | `7.2/11.2` | `2.0/6.9` | `1.5/4.0` | `2.0/5.8` | `0.0/0.9` | `2.3/4.0` | `5.8/8.3` | `3.3/6.0` |
| `sv2_med = 4.1` | `prior_ungated` | **`22.7/45.4`** | `13.1/20.5` | `10.0/15.8` | `3.7/11.9` | `4.3/9.8` | `7.4/16.5` | `3.4/7.0` | `1.1/3.9` | `2.7/5.1` | `3.2/11.4` |
| | **`prior_gated`** (`8% / 31%`) | **`8.0/21.4`** | `6.9/12.2` | `7.8/11.2` | `2.1/7.0` | `1.8/4.0` | `2.4/5.9` | `0.0/0.9` | **`1.1/3.9`** | **`2.7/5.1`** | **`3.2/11.4`** |
| **`B_sit_only`** (`67`) | `t0_floor_cal` | `5.1/6.5` | `6.6/7.2` | `8.0/8.0` | `1.5/4.0` | `0.2/0.7` | `0.8/2.4` | `0.0/0.4` | `2.0/2.8` | `5.7/6.1` | `3.4/3.4` |
| `stand = 3%` | `prior_ungated` | **`27.7/43.1`** | `14.1/20.6` | `12.3/16.6` | `3.8/7.0` | `6.4/9.8` | `10.1/14.8` | `3.9/6.3` | `2.0/2.8` | `5.7/12.6` | `3.4/5.3` |
| | **`prior_gated`** (`3% / 0%`) | `5.1/6.5` | `6.6/7.2` | `8.0/8.0` | `1.5/7.0` | `0.2/0.5` | `0.8/2.1` | `0.0/0.9` | `2.0/2.8` | `5.7/6.1` | `3.4/3.4` |
| **`B_sit_stand`** (`58`) | `t0_floor_cal` | `7.8/11.6` | `7.5/8.9` | `8.5/9.3` | `1.2/1.9` | `0.9/1.7` | `1.7/2.9` | `0.0/0.0` | `1.9/2.2` | `6.1/6.8` | `3.9/4.5` |
| `sv2_med = 8.5` | `prior_ungated` | `10.1/24.0` | `5.0/11.0` | `6.1/10.7` | `2.7/5.3` | `2.6/7.2` | `5.0/9.6` | `1.3/3.4` | `1.9/3.2` | `8.8/13.3` | `5.3/15.6` |
| | **`prior_gated`** (`47% / 29%`) | `7.5/13.2` | `6.5/8.5` | `7.8/9.1` | `1.6/4.6` | **`0.9/2.7`** | `2.0/4.8` | `0.0/1.6` | `1.9/3.2` | `8.8/13.3` | `5.3/15.6` |
| **`C_bend`** (`77`) | `t0_floor_cal` | `1.9/10.0` | `5.4/8.4` | `6.6/8.7` | `2.4/6.6` | `1.8/2.7` | `1.4/3.0` | `0.0/0.9` | `2.5/4.2` | `5.3/6.6` | `2.7/4.1` |
| `sv2_med = 12.1` | `pure_physics` | `6.8/20.1` | **`3.9/10.5`** | `5.6/11.2` | `4.9/11.7` | `2.8/6.4` | `5.0/14.8` | `8.0/8.9` | `2.3/4.1` | `2.5/4.3` | `2.4/13.4` |
| | **`prior_gated`** (`43% / 55%`) | **`3.9/10.9`** | `5.4/8.2` | `4.9/8.7` | `4.1/6.8` | **`1.2/3.6`** | `2.3/7.4` | `0.5/1.2` | `2.3/4.1` | **`2.5/4.3`** | **`2.4/13.4`** |
| **`D_guided`** (`80`) | `t0_floor_cal` | `1.0/4.8` | `4.9/6.6` | `6.8/7.5` | `2.3/6.5` | `1.8/2.4` | `1.1/2.3` | `0.0/0.9` | `2.4/4.1` | `5.0/5.7` | `2.6/3.3` |
| `sv2_med = 17.8` | `pure_physics` | `5.9/16.7` | **`3.3/9.2`** | **`3.9/10.9`** | `3.1/12.7` | **`2.1/7.1`** | `4.6/14.8` | `7.6/8.9` | `2.3/4.0` | `2.4/4.5` | `2.7/5.5` |
| | **`prior_gated`** (`66% / 40%`) | **`3.2/8.7`** | **`3.5/5.8`** | **`3.1/6.7`** | `4.4/6.5` | **`1.8/2.6`** | **`2.8/7.7`** | `0.6/1.0` | `2.3/4.0` | **`2.4/4.5`** | **`2.7/5.5`** |

**Table 3b: Proportions Time Horizon `30 s / 60 s / 120 s / 300 s` (`prior_gated` `med / p90` `cm`, `[cond_ok%]`, `eye / torso / L_th / L_sn`)**

| Regime | `30 s` | `60 s` | `120 s` | `300 s` |
|---|---|---|---|---|
| **`A_walk`** | `[0%]` `3.4/8.3 \| 6.1/7.7 \| 1.5/2.4 \| 1.7/2.8` (`n=19`) | `[20%]` `5.3/13.7 \| 5.7/8.4 \| 1.3/3.1 \| 2.1/5.4` (`n=20`) | `[5%]` `7.5/9.8 \| 6.2/8.0 \| 1.4/2.6 \| 1.9/2.8` (`n=20`) | `[0%]` `4.2 \| 6.0 \| 0.6 \| 0.4` (`n=1`) |
| **`A_calm`** | `[11%]` `4.6/27.6 \| 6.3/14.8 \| 1.9/5.9 \| 2.3/8.7` (`n=18`) | `[11%]` `8.3/25.9 \| 6.9/12.8 \| 1.8/5.3 \| 2.9/7.9` (`n=18`) | `[0%]` `10.8/21.0 \| 7.9/12.1 \| 1.1/4.0 \| 2.4/5.8` (`n=13`) | `--` |
| **`B_sit_stand`** | `[55%]` `6.9/13.2 \| 6.5/8.0 \| 0.7/2.6 \| 1.4/4.6` (`n=20`) | `[45%]` `7.8/13.3 \| 5.7/8.9 \| 1.2/3.1 \| 2.0/4.8` (`n=20`) | `[38%]` `8.1/14.2 \| 6.6/8.7 \| 0.9/2.1 \| 2.5/4.2` (`n=16`) | `[50%]` `5.7/7.5 \| 4.7/7.0 \| 0.5 \| 2.5/3.1` (`n=2`) |
| **`B_sit_only`** | `[5%]` `5.1/6.5 \| 6.6/7.2 \| 0.2/0.7 \| 0.8/3.7` (`n=20`) | `[0%]` `5.1/6.5 \| 6.6/7.2 \| 0.2/0.7 \| 0.8/3.7` (`n=20`) | `[5%]` `5.1/5.1 \| 6.6/6.6 \| 0.2/0.2 \| 0.8/0.8` (`n=20`) | `[0%]` `5.1/5.1 \| 6.6/6.6 \| 0.2/0.2 \| 0.8/0.8` (`n=7`) |
| **`C_bend`** | `[63%]` `6.0/11.6 \| 5.0/8.2 \| 1.1/5.6 \| 3.5/8.3` (`n=19`) | `[63%]` `2.8/8.8 \| 4.2/7.5 \| 1.6/3.6 \| 2.5/7.9` (`n=19`) | `[42%]` `3.5/8.9 \| 4.8/7.1 \| 1.5/3.2 \| 2.1/5.1` (`n=19`) | `[5%]` `4.1/10.3 \| 5.6/8.4 \| 1.3/2.6 \| 1.9/4.5` (`n=20`) |
| **`D_guided`** | `[75%]` `3.4/8.8 \| 2.5/6.2 \| 1.4/3.2 \| 3.1/8.7` (`n=20`) | `[80%]` `3.0/6.9 \| 3.3/5.7 \| 1.6/2.2 \| 4.5/7.9` (`n=20`) | `[80%]` `3.5/7.8 \| 2.9/5.4 \| 1.6/2.3 \| 3.4/7.0` (`n=20`) | `[30%]` `3.4/7.5 \| 4.8/5.9 \| 2.0/2.6 \| 1.7/2.4` (`n=20`) |

**When conditioning gate passes (`cond_ok = True`):**
- `D_guided` (`n=53`): `prior` -> **`torso = 2.3/5.4 cm`**, `chest = 4.1/5.9 cm`, **`L_th = 1.5/2.6 cm`**, `L_sn = 4.3/9.1 cm`, `hipsW = 0.5/1.2 cm`, `eye = 3.9/8.8 cm`. With `strict_shin` (`sv3 >= 11.5`): **`torso = 1.3/4.4 cm`, `L_th = 1.5/2.8 cm`, `L_sn = 4.5/7.2 cm` (`p90` drops `9.1 -> 7.2 cm`!)**.
- `C_bend` (`n=33`): `prior` -> **`torso = 2.6/6.8 cm`**, **`L_th = 1.6/4.5 cm`**, `L_sn = 4.1/9.4 cm` (`strict_shin`: `torso = 2.1/5.4`, `L_th = 1.0/4.4`, `L_sn = 4.4/8.1 cm`).
- `B_sit_stand` (`n=27`): `prior` -> `torso = 4.1/6.0 cm`, **`L_th = 1.1/3.7 cm`**, `L_sn = 2.0/7.5 cm`, `eye = 5.2/13.9 cm`.

**CMU `120 Hz` Diverse-Stature Cross-Check (`30` clips, `133-230 cm`, shorter-torso anatomy):**
- In `long_mixed` (`n=18`), `t0_floor_cal` errs by **`9.5 / 18.1 cm` (`torso`), `8.3 / 12.9 cm` (`L_th`), `9.4 / 12.7 cm` (`L_ua`)**.
- **`pure_physics` cuts `torso` `9.5 -> 2.1 cm` and `L_th` `8.3 -> 3.6 cm`**, and arms solve **`L_ua 9.4 -> 4.0 cm`**, **`L_la 4.7 -> 3.8 cm`**.
- However, on `sit_stand` (`n=3`, where shins remain nearly vertical while thighs flex `~85 deg`), **`pure L_sn = 14.9 / 20.0 cm`** (`err_prior = 7.8 cm` vs. `t0` bias because CMU `L_sn/L_th` is ~1.05 rather than SlimeVR's `1.18` prior!).

**EXPOSED PHYSICAL WALLS & `1-2 cm` vs `5-15 cm` CONVERGENCE MAP:**
1. **Why Pure Casual Walking (`Regime A`) Hits a `-16 to -24 cm` Shrinkage Wall:**
   During walking stance, the foot is only roughly stationary (`vel < 0.25 m/s`) while rolling from **heel strike -> flat foot -> toe-off** (~`15-20 cm` anterior contact shift while the shin pitches forward `15-25 deg`). Without knee flexion/hip flexion (`sv2 = 4.1-5.4 < 20`), equating `p_foot` across changing shin angle biases `L_sn` and `L_sp` short by **`16-24 cm`**. **`cond_ok` (`sv2 >= 20`, `peak_tilt >= 22 deg`) is strictly mandatory** to avoid degrading `t=0` proportions.
2. **Why `L_sn` (Shin Length) Has a `-5 to -12 cm` Bias Outside Clean Deep Squats (`sv3` Boundary):**
   Direct GT-rotation tests (`test_gt_irls.py`) show clean deep stationary squats (`102938 [0..120]` `sv3=13.9`, `231106 [85..170]` `sv3=14.3`) achieve **`L_sp = 0.9-2.0 cm`, `L_th = 0.0-1.5 cm`, `L_sn = 0.4-2.1 cm`**. Conversely, shallow straight-leg bends mixed with walking steps (`060149 [50..99]` `sv3=9.3`, `103616 [230..340]` `sv3=8.1`) barely cross `sv3 >= 8.0` ([PhysicsProportionsCalibrator.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/PhysicsProportionsCalibrator.kt#L1351)), turning down the `1.18 * L_th` anatomical prior (`0.35 -> 0.04`) while walking stance roll still contaminates the bouts -- pulling **`L_sn` short by `-5.2 to -13.6 cm`**. Raising `shin_sv3_thresh` to `11.5` drops `060149` `L_sn` error from `-10.7 cm` to `-1.6 cm` (`check_nonwalk.py`, where real squats at `13.9-14.3` still pass, though `103616` shallow `25 deg` Ski `sv3=4.5` stays on `1.18 * L_th`).
3. **Torso Split (`chest` vs `waist`), `hipsWidth`, `neck/headShift`, `arms`:**
   - **Total torso (`L_ch + L_wa + L_hip`) converges to `1.3-2.6 cm`** from a single `>= 25 deg` bend/squat (`D_guided` / `C_bend`), whereas **internal chest/waist split (`4-7 cm`)** stays weakly observable unless chest and waist articulate independently (curved-spine `AnalyticalSmoothSpine`), and **`hipsWidth` (`8 cm` error without prior)** requires lateral turn/pelvis-tilt excitation so `PhysicsProportionsCalibrator` rightly anchors `w_hip` (`0.5 cm`) and `d_spl`.
   - **Neck/HeadShift (`1.1-2.3 cm`)** and **Arms (`2.2-3.4 cm`)** converge **even in `Regime A`** (`42%` of `A_walk` windows had enough elbow bending for `arm_ok=True`), but require knowing **controller grip (`0.13 m` in `103616 [150..300]` -> `L_ua=-1.10, L_la=+0.24 cm`) vs. optical wrist tracking (`0.0 m` -> `+10 cm` shift if mismatched; see [ARM_CONTROLLER_HANDTRACK_MOUNTING_103616.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/results/research/ARM_CONTROLLER_HANDTRACK_MOUNTING_103616.md))** and `>= 65 deg` elbow flexion (`56-89 deg` blowup on straight arms).

### 2.3 Zero-Input Mounting Accuracy Across Regimes `A, B, C, D` (`374` `mount_gt_valid` Windows)

**Table 4: Blind Zero-Input Mounting Error `median / p90` (`deg` Yaw & Tilt) Across All 9 IMUs**

| Regime (`n`) | `HIP` (`tilt / yaw`) | `WAIST` (`tilt / yaw`) | `CHEST` (`tilt / yaw`) | `L_TH` (`tilt / yaw`) | `R_TH` (`tilt / yaw`) | `L_SH` (`tilt / yaw`) | `R_SH` (`tilt / yaw`) | `L_UA` (`tilt / yaw`) | `R_UA` (`tilt / yaw`) |
|---|---|---|---|---|---|---|---|---|---|
| **`A_walk`** (`60`) | `3.0/8.8 \| 8.3/14.9` | `3.2/11 \| 6.4/22.0` | `4.0/7.4 \| 4.2/22.4` | `5.0/9.6 \| 9.4/13.4` | `9.1/22.6 \| 4.6/176*` | `4.5/8.9 \| 7.3/12.0` | `6.6/26 \| 13.7/172*` | `5.4/21 \| 8.7/25.0` | `10.2/27 \| 12.1/23.1` |
| **`A_calm`** (`49`) | `4.2/19 \| 9.0/35.8` | `6.0/12 \| 16.8/80.4` | `4.1/6.4 \| 5.1/24.0` | `4.5/31 \| 9.7/104` | `13.1/40 \| 12.1/172` | `3.8/28 \| 11.1/122` | `8.7/35 \| 22.0/168` | `9.7/38 \| 10.8/30.1` | `11.5/42 \| 19.2/41.6` |
| **`B_sit_stand`** (`58`) | `4.6/22 \| 10.9/18.2` | `5.3/20 \| 14.5/38.3` | `5.0/28 \| 6.4/11.6` | `4.9/43 \| 25.3/44.3` | `14.4/89 \| 17.3/32.7` | `4.9/63 \| 12.1/84.4` | `9.6/27 \| 8.4/42.8` | `10.6/37 \| 12.1/39.3` | `11.2/28 \| 18.3/43.8` |
| **`B_sit_only`** (`57`) | `48.0/66 \| 26.8/174` | `21.6/50 \| 17.3/75.9` | `18.1/30 \| 9.0/21.5` | **`84.2/101 \| 54/167`** | **`91.0/106 \| 68/161`** | `44.8/93 \| 64.6/162` | `35.0/95 \| 78.2/167` | `31.2/68 \| 13.6/36.8` | `31.8/69 \| 15.1/48.6` |
| **`C_bend`** (`77`) | `2.2/5.7 \| 5.7/14.4` | `3.3/7.1 \| 6.1/20.6` | `2.9/6.0 \| 3.0/21.1` | `3.5/6.9 \| 7.6/20.2` | `9.1/20 \| 5.2/21.5` | `2.7/7.1 \| 5.2/12.4` | `4.7/13 \| 7.4/14.5` | `3.6/21 \| 10.4/16.9` | `6.6/23 \| 8.6/26.4` |
| **`D_guided`** (`73`) | **`1.6/5.0 \| 8.7/16.3`** | **`1.5/6.8 \| 5.3/14.5`** | **`1.4/3.4 \| 2.6/15.5`** | **`1.6/6.0 \| 7.2/10.6`** | **`2.0/15 \| 5.8/10.5`** | **`1.2/6.0 \| 4.8/9.8`** | **`1.3/12 \| 7.1/13.9`** | `5.2/22 \| 9.1/18.1` | `7.5/23 \| 9.2/22.5` |

*(Asterisk `172-176 deg` `p90` in `A_walk` occurs on ~10% of `A_walk` windows where sidesteps/low-flexion `cue_knee_hinge` or `walk_dir` flips 180 deg when walking backward/sideways; benchmark ceiling from [ContinuousMountingCalibrator.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/ContinuousMountingCalibrator.kt) using dedicated `SmartStand` + `TiltSVD` Ski-squat reaches **`0.48-0.57 deg` MAE** on `105837` / `003453`, `<= 1.5 deg` target in `etalon/`.)*

**Table 4b: Core (`0..6`) Mounting Time Horizon `30 s / 60 s / 120 s / 300 s` (`core_yaw med/p90 | core_tilt med | ua_yaw med` `deg`)**

| Regime | `30 s` | `60 s` | `120 s` | `300 s` |
|---|---|---|---|---|
| **`A_walk`** | `8.5/51.2 \| t=3.8 \| ua=15.4` | `5.9/20.9 \| t=5.3 \| ua=9.2` | `8.7/58.9 \| t=5.0 \| ua=9.0` | `8.9/26.3 \| t=5.8 \| ua=13.9` (`n=1`) |
| **`A_calm`** | `9.8/148.4 \| t=2.8 \| ua=14.5` | `9.5/134.9 \| t=5.0 \| ua=14.9` | `11.4/159.9 \| t=6.9 \| ua=9.6` | `--` |
| **`B_sit_stand`** | `12.0/72.3 \| t=5.6 \| ua=18.0` | `11.1/27.6 \| t=5.4 \| ua=16.3` | `12.7/32.0 \| t=5.9 \| ua=13.9` | `13.0/23.8 \| t=4.5 \| ua=25.0` (`n=2`) |
| **`B_sit_only`** | `55.5/168.4 \| t=48.3 \| ua=13.7` | `28.9/155.2 \| t=50.7 \| ua=14.0` | `36.0/138.6 \| t=43.7 \| ua=17.3` | `20.6/155.2 \| t=25.4 \| ua=10.6` (`n=6`) |
| **`C_bend`** | `5.5/15.1 \| t=2.4 \| ua=8.5` | `5.3/19.1 \| t=2.1 \| ua=10.1` | `5.5/13.4 \| t=3.5 \| ua=9.0` | `6.9/17.2 \| t=5.0 \| ua=10.7` |
| **`D_guided`** | **`5.5/14.0 \| t=1.4 \| ua=9.4`** | **`5.6/12.5 \| t=1.3 \| ua=7.8`** | **`5.6/12.1 \| t=1.3 \| ua=10.0`** | **`5.4/13.5 \| t=2.7 \| ua=10.1`** |

By physical cue source (`n = 2,853` non-sit-only IMU estimates):
- **`cue_chest_lat`** (`n=153`): `4.0/8.0 deg` tilt, **`4.3/10.3 deg` yaw** (zero bends needed when `9T` arms move!).
- **`cueA_bend`** (`n=329`): **`2.4/6.9 deg` tilt, `4.8/23.8 deg` yaw**.
- **`cue_knee_hinge`** (`n=1,098`): **`3.9/16.5 deg` tilt, `7.7/25.4 deg` yaw** (resolves thighs + shins cleanly on bends/walks/sits once knee bend `>= 32 deg`).
- **`cue_hip_lat`** (`n=296`): **`2.4/8.0 deg` tilt, `7.9/15.8 deg` yaw** (`60/60` in `A_walk`, zero bends needed!).
- **`cue_walk_dir`** (`n=139`): `3.6/11.3 deg` tilt, `9.9/47.0 deg` yaw (`p90` spike comes from sidestepping/off-axis gaze `-27 to -62 deg` in `075537`).
- **`cue_elbow_plane`** (`n=304`): `5.3/23.0 deg` tilt, **`12.0/30.8 deg` yaw** (improves to `1-4 deg` when curls >= 70 deg; straight arms hang/wiggle fall back to HMD gaze `13.1/69.2 deg`).
- **`B_sit_only` tilt failure wall:** Without a single standing moment (`stand=3%`), `L_tilt` averages seated thigh angle (`84.2-91.0 deg` tilt error!) and `48.0 deg` hip slouch.

### 2.4 Progressive Background Convergence (`t = 0 -> 15 -> 30 -> 60 -> 120 -> 300 s`)

From `10` cumulative prefix trajectories (`pillar2_progressive.py`), we directly observe how errors evolve from `t = 0`:
- **`t = 0 s` (floor-calibrated prior):** `eye = -2.3 to +2.0 cm`, `torso = -4.1 to -6.6 cm`, `L_th = 0.2-3.0 cm`, `L_ua = -4.6 to -5.7 cm`. Mounting uninitialized.
- **`A_walk` (`003453@120`):** `t = 15 s`: arms not excited, core mounting `yaw = 6.9 deg`, `tilt = 7.9 deg`. By **`t = 30 s`**: `arm_ok=1` (`L_ua` jumps `-5.9 -> +0.8 cm`), `core_yaw = 3.1 deg`. Lower-body `cond_ok` stays `0` (`0..300 s`), safely holding `L_th = +1.9, L_sn = -2.3 cm` (`t=300 s: L_ua=+0.4, L_la=-1.0 cm`)!
- **`B_sit_st` (`031027@780`):** `t = 15-30 s` seated (`tilt = 48 deg`, `cond=0` holds `t=0`). At **`t = 60 s`** user stands briefly -> `tilt` snaps `48.0 -> 2.1 deg`, `cond=1`, and by **`t = 120-180 s`** `torso` converges from `-6.6 cm -> +0.2..+0.7 cm` (`core_yaw = 4.2 deg`)!
- **`D_guided` (`102938@36`, `231106@80`):** By **`t = 15-30 s`**, squat triggers `cond=1`: **`torso` drops `-4.1..-5.8 cm -> +0.3..-0.5 cm` (`< 1 cm`!), core `tilt = 0.5-1.3 deg`, `yaw = 4.7-6.4 deg`**. By **`t = 60-120 s`** with arm raises, **`L_ua` drops `-5.5 -> -0.8 cm`, `L_la = +1.4 cm`, core `tilt = 0.5 deg`, `yaw = 2.1-4.7 deg`**!

---

## Pillar 3: Concrete Decision Map & Optimal Zero-Friction Onboarding UX

### Decision Matrix: What Needs User Action vs. What Is 100% Automatic

1. **Tracker Auto-Assignment (`6T/7T/9T`):** **Automate 100% by default** (no tapping or manual slot picking!). Use the Hybrid (`SVF4` tree + HMD/controller + `35k`-param Set-MLP posture/edge scorer) running continuously on a rolling window:
   - Lock **bone tiers** as soon as hybrid confidence crosses threshold (~`15-30 s` upright play: `91-98%`; `60 s`: **`100%`**).
   - Lock **Left vs Right leg** strictly via the `SNR_LR >= 15.0` gate (**`99.7-99.8%`** exact!). If user sits motionless or stands frozen (`SNR_LR < 15`), show one single light micro-prompt: *"Take 2 walking steps or turn slightly to finish Left/Right detection."* (Takes ~2-3 seconds, `omega_hip_y >= 5 deg/s` -> `98.9-100%` lock.)
2. **Proportions & Mounting:** **Do NOT replace guided calibration with "just play casually for 2 min" for lower-body lengths & tight mounting.** On `Regime A` free walking/calm play alone:
   - Lower-body proportions are **physically unobservable (`92%` reject `cond_ok`)** or collapse by **`15.8-24.2 cm`**.
   - Waist/leg mounting stays noisy (`10-22 deg p90`, up to `170 deg p90` if user walks sideways or stays still), and pure sitting fails thigh `L_tilt` by **`84-91 deg`**.
   - **Instead, use progressive background calibration AFTER a single ultra-short `10-15 s` unified move (`Regime D`):**

### Optimal Zero-Friction User Flow (`< 15 s` Total User Time, Zero Separate Wizards)

```
t = 0 s   [Strap trackers anywhere in ANY orientation -> click "All trackers are on me"]
          - Floor-calibrated HMD prior initializes eye_height (~1-4 cm on average ratio; 7-10 cm torso variance on outliers).
          - Trackers remain un-assigned or provisional until brief motion starts.

t = 0-15 s [ONE Single Unified 10-15 s Move (replaces Auto-ID + Mounting + Proportions)]
          Prompt: "Stand tall for 1 sec, take 3 steps & turn slightly, do 1 squat (or deep bow + bend elbows)."
          - Auto-ID: 100.0% full-body assignment including 99.8-100% L/R symmetry lock (SNR_LR >> 30).
          - Mounting: All 9 IMUs lock (`~1.2-2.0 deg` tilt, `~2.6-8.7 deg` blind; `0.5-1.5 deg` w/ SmartStand).
          - Proportions: Torso (`1.3-3.5 cm`), Thigh (`1.5-1.8 cm`), Neck (`~2 cm`), Arms (`~2.4 cm` once bent >65 deg).
          - Note: Ask for a real knee-flex squat (not stiff-legged bow or slow steps mixed into the squat window)
            if exact Shin length (~1-2 cm instead of 4-10 cm) is desired on unusual leg ratios!

t = 15 s -> 2 min+ [Silent Progressive Background Polish]
          - OnlineMountingEstimator + PhysicsProportionsCalibrator gated workers keep refining:
            * Arms converge to ~1-2.5 cm & 1-4 deg as soon as user reaches/reloads/curls (>65 deg elbow flex).
            * Torso & hip width tighten as clean `sv2 >= 20, sv3 >= 11.5` deep squats occur, while strict gating
              prevents walking heel-roll (A_walk) or chair lounging (B_sit_only) from corrupting proportions or L_tilt.
```
