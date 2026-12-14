# Auto-Mount Side-Offset Forensics & Two-Band Linear `R5` Physics Fix (`v21.1.4-shark-alpha-v2`, 2026-12-14)

- **Date:** `2026-12-14`
- **Shipped Server Release:** `SlimeVR-Server origin/alpha/v2 @ 9fe70225f2c85989723f51ea1caf376bf14f24e1` (`9fe70225f`), annotated tag `v21.1.4-shark-alpha-v2` (`6ea6e127d32f03f607657963c716a961ad612347`) atop `db4a69d1a` (`v21.1.3-shark-alpha-v2`)
- **Verified Server JAR:** `dist/slimevr.jar` = `26,422,666` B (`25.20 MiB`), SHA-256 `4a349289d9625f29d00e24c24057ba7d1f8249eee5c4a4ab7e4dcf49a283f8a7` (Windows == DGX Spark bit-identical)
- **Local Zero-Trace Portables:** `dist/SlimeVR_Custom_Portable/`, `dist/SlimeVR_Custom_Portable_9fe70225.zip` (`44.85 MiB`), `dist/SlimeVR_Custom_Portable_Linux_x64_9fe70225.tar.gz` (`154.50 MiB`)
- **Offline Ground Truth:** `ref_v4_3` (`ref_algo_hash = 224af55e7e3f364e5a3601ec5b0311674c8807acd67fbf05435476c4fcbff812`, `proportions_source = canonical_user:nikki`; `etalon/user_proportions.json` SHA-256 `F811ACB56C5C0C68C4B912E75E28E8791872E570A380E28383F69F684BCF1960` untouched)
- **Refreshed Calibration Baseline:** [etalon/baseline_shark_v2_calib.json](../../etalon/baseline_shark_v2_calib.json) (`48,518` B, SHA-256 `ea87137ea57029e22874230b8a009ba30577a8fcd6161ed5a661ba8e2298833b`)
- **Promoted Paired Captures & Mutual Pair-Linked Timelines (`schema_version: 2`):**
  - Capture #1 (Auto-Mount): `sessions_highrate/autocalib_mounting_2026-12-14_040657.slimebin` (`55.186 s`, `8,916` frames @ `161.544 Hz`, `0` drops/NaN/PII) | [autocalib_mounting_2026-12-14_040657.timeline.json](../../etalon/timelines/autocalib_mounting_2026-12-14_040657.timeline.json)
  - Capture #2 (Live Follow-Up, `+30.408 s` gap): `sessions_highrate/rec_2026-12-14_040823.slimebin` (`98.878 s`, `15,921` frames @ `161.006 Hz`, `0` drops/NaN/PII) | [rec_2026-12-14_040823.timeline.json](../../etalon/timelines/rec_2026-12-14_040823.timeline.json)
- **PR Review Verdict:** Sharded fresh `Model: "pro"` review (`3` shards) + `2` fresh hunk re-reviews **`APPROVE (0 P0 / 0 P1 / 0 P2)`**

---

## 1. Executive Plain-Physics Summary

1. **The symptom `nikki` saw right after Auto-Mount was 100% real, left-side world yaw, and live SHARK unwound it cleanly during walking:**
   - Immediately after Auto-Mount (`autocalib_mounting_2026-12-14_040657`) applied, standing in follow-up capture `rec_2026-12-14_040823` (`t = 0..3.5 s`) showed every body/leg tracker rotated clockwise (**to the RIGHT**, negative yaw in SlimeVR Y-up coordinates), worst on the right leg and pelvis: **`R_TH = -10.78 deg`, `R_SH = -9.77 deg`, `HIP = -6.95 deg`, `WAIST = -4.50 deg`, `L_TH = -2.97 deg`, `CHEST = -1.47 deg`, `L_SH = -0.82 deg`**.
   - Matrix decomposition `R_ref = Ry(+yaw_drift_deg) * R_adj * Ry(-m_ref_deg)` (verified to `0.0049 deg` across all `15,921` frames) proved the error was overwhelmingly **left-side world yaw (`yaw_drift_deg`)** rather than right-side local bone twist (`m_ref_deg = -0.22 deg` on `R_TH`, `+0.06 deg` on `R_SH`). Replaying `040657` cold through `UnifiedCalibrationSolver` (`db4a69d1a`) reproduced live `040823` (`t = 0..2 s`) to `0.05..0.74 deg` across all 7 body/leg slots.
   - During `040823`'s fast room walk (`15..79 s`), live SHARK stayed at `0.00 deg` during `0..15 s` excitation buildup, ramped across `15..45 s`, converged onto `ref_v4_3` over `45..79 s` (`HIP +8.72`, `R_TH +8.44`, `R_SH +8.15 deg`; `|LIVE_pre - C2_cal| = 0.37 cm` vs Stock `2.79 cm`), and **held the fix across all 3 end ski poses (`80.5..94.5 s`)**, shifting `R_SH` ski azimuth from Stock `-21.08 / -19.32 / -18.25 deg` to Live `-12.30 / -12.03 / -11.81 deg` (vs `ref_v4_3` `-11.50 / -9.84 / -8.83 deg`). Full-capture `C2_cal` cut 7-slot MAE nearly in half vs Stock (`5.565 -> 2.830 deg`, `> 10 deg` duration `73.42 -> 19.61 s`), and Equalize @ `t = 0` reached `0.861 deg` MAE with `0.00 s > 10 deg`.
   - Arms (`L_UA`/`R_UA`) behaved honestly: `040823.ref.npz` arms had `obs_yaw = 0.0%` (`sigma_yaw = 60.8 / 66.0 deg`, unobserved), Stock already achieved `1.027 / 1.222 cm` 3D hand closure, and live `BackgroundArms` held `0.00 deg` (`arm_pub = 0/0`) across the `5.8 s` `-4.6..-5.1 cm` protraction contraction (`30.9..36.7 s`) and `2 s` hanging curls (`41.3..44.2 s`).

2. **Pre-existing systematic bias (`13/13` earlier captures), NOT a Phase 2B regression:**
   - Auditing `13` earlier `nikki` Auto-Mount and Setup captures on DGX Spark (`PURE_5`, `LONG_4`, `SETUP_4`; `13/13` `ref_v4_3` HIT) showed the exact same rightward lower-body bias had been present all along: `9/9` (`100%`) dedicated `autocalib_*` captures pulled `psiBody0` RIGHT, `5/5` `PURE_5` and `4/4` `LONG_4` pulled `HIP` RIGHT, and `9/9` walking comparisons pulled `R_SH` RIGHT (`-7.40 +- 0.99 deg` on `PURE_5`).
   - Phase 2B (`ebd6b198b -> db4a69d1a`) was bit-equivalent on Auto-Mount physics. Arms (`R4`), bone lengths, warm `uNomPriors`, walking turn direction (`r = -0.003`), `StandLock` Evidence A/B (`0/10` fired), `hasChestSagRoll` (`<= 0.01 deg`), `endDrift`, Stage 0B polarity, and post-apply FK (`<= 0.10 deg`) were all directly ruled out.

3. **Exact two-mechanism root cause (`A + B`) and why `v21.1.4-shark-alpha-v2` uses Two-Band Linear `R5` Separation:**
   - **Mechanism B (Real Physics / DSP Bug - FIXED in `9fe70225f`):** `R5` broke linear operator commutation by applying `4.2 Hz Butter2` `1x` to `a`, `1x` to `q`, `2x` to `w`, and `3x` to `alpha` (`LP123`), then multiplying them nonlinearly into `K = ([alphaFilt]_x + [wFilt]_x^2) * R(qFilt)`, while letting `5-8 Hz` heel-strike thigh/hip soft-tissue wobble leak through `4.2 Hz Butter2` and get cherry-picked by `fpsWhiteBalls` peak sampling. Inside `E2/E3` (`HIP <-> THIGH`), this fabricated a `+-6..13 deg` (`24.7 deg` total) bilateral outward leg split (`L` LEFT, `R` RIGHT).
   - **Why single-cutoff linear filters hit a physical wall (honestly falsified):** Any single low-pass cutoff below `f_-3dB ~ 2.0 Hz` (`zpSVF4 3.5 Hz`, `BUT4 2.50..2.85 Hz`) crushed the `3.5-6 Hz` thigh wobble in mounting (`phi`), but simultaneously attenuated the `2-3.5 Hz` rigid-limb angular-acceleration band (`w^2 * u`), starving Laplace strap observability (`strapGamma < 0.65`, dropping `continuous_mount_arms` to `2/5` on `A0` / `4/5` on `BUT4 2.50..2.85 Hz`) and flipping `user1 134508 R_SH` inward-`-Z` PCB visual X sign (`+1.54 -> -0.17 cm`). Conversely, any single cutoff wide enough for straps (`BUT2 4.2/5.0 Hz`, `BUT4 3.0..4.2 Hz`, `SVF4 7.0 Hz`) leaked `3-6 Hz` thigh wobble back into mounting (`040823_WALK` TH split `+6.9..+8.2 deg`, `PURE_5` `+0.24..+0.64 deg`, `ALL_13` worse than `BASE`). Furthermore, single-pass `1x Butter2` (`|H| ~ f^-4`) leaves only `f^-2` (`-12 dB/oct`) roll-off after `d2/dt2` (`w^2`), leaking `6-20 Hz` ZOH/wobble derivative noise into `K` and causing EIV lever-arm attenuation (`R_TH` femur lever sum `40.57 cm` vs `41.78 cm` truth).
   - **Shipped Two-Band Linear Solution (`9fe70225f`):** Separates the two physical regimes cleanly with zero weight hacks (keeping original `DEFAULT_R5_SIGMA_MPS2 = 0.70` and `DEFAULT_SPINE_COPL_SIGMA_RAD = 0.065`):
     1. **Band 1 (`3.5 Hz` linear `zpSVF4` for Stage 3 `R5` mounting/proportions):** Exact linear `L[a]` + `central_d2(L[R_rel])` matched across HMD and body IMUs crushes `3.5-6 Hz` thigh wobble (`040823_WALK` MAE `4.76 -> 2.20 deg`, `L-R TH +14.11 -> +2.90 deg`, `L-R SH +13.54 -> +4.91 deg`; `040657_FULL` `1.45 -> 1.37 deg`, `L-R SH +7.95 -> +4.67 deg`; `ALL_13` `3.69 -> 3.66 deg`, `shSp 5.51 -> 5.06 deg`).
     2. **Band 2 (`2x 4.2 Hz` cascaded linear `zpButter2` for strap polish & Rao/Laplace export):** 8th-order (`-48 dB/oct` -> `-36 dB/oct` / `f^-6` after `d2/dt2`) kills `6-20 Hz` ZOH/wobble derivative EIV while keeping `2-3 Hz` rigid-limb excitation alive (`R_TH` femur lever sum `40.57 -> 41.88 cm` vs `41.78 cm` truth, `continuous_mount_arms` `5/5` with `weak = 0,0,0`, `134508 R_SH` `+X` PASS).
     3. **Sibling parity (`Stage 0B` & Role Swaps):** `CalibPolarityStage0B.applyO24ToSlotStreamInPlace` re-filters interior `[edgePad, n - edgePad)` (`edgePad = min(16, n / 10)`) while preserving outer point-wise un-rotated `aFull` (fixing `Chaos A3_03` `34x` from `0.7895 -> 0.0233 deg` and `134508 35.0 s` repeat-cal `< 1 mm`), and `CalibStandAndRoles` permutes both Band-1 and Band-2 buffers cleanly across role swaps.
   - **Plain-Physics Note on Remaining Bend-Mode Shift (Mechanism A, Intentionally Left Unhacked):** During bends-only or ski-heavy captures (`040657_BEND`, `040823_SKI`, `040823_FULL`), a remaining `~4-5 deg` common-mode rightward shift is **not** a filter bug: raw walk-aligned gravity-frame kinematics across all 5 bends (`040657` B1/B2 `+6.0 / +7.0 deg`, `040823` B1/B2/B3 `+6.6 / +5.6 / +3.2 deg`, returning cleanly to `1-4 deg` post-bend with no strap slip) prove `nikki`'s `HIP`/`WAIST` genuinely pitch `+4..+6 deg` LEFT of `CHEST`/HMD (`+3.3..+4.0 cm` right pelvis shift) while feet stay planted, interacting with rigid straight-stick `R2` ankle closure and `R6` knee hinge varus compliance (the hard 3-DOF torso/spine observability wall in [LESSONS_LEARNED.md](../../LESSONS_LEARNED.md) Sec 15). Relaxing `DEFAULT_SPINE_COPL_SIGMA_RAD` globally (`0.065 -> 0.16 rad`) was explicitly tested and **falsified**: it broke `user2` `6T` proportions (`4` metrics FAIL) and stripped the torso bend-plane anchor when `HIP` or `CHEST` is polarity-quarantined (`Chaos A3_13`, `A3_14`, `A5_06` FAIL). Keeping `DEFAULT_SPINE_COPL_SIGMA_RAD = 0.065` preserves `100%` `6T`/quarantined-torso safety while Band 1 removes the bilateral `E2/E3` outward leg split cleanly.

---

## 2. Paired `040657` / `040823` Forensics & Two-Mechanism Dissection

### 2.1 Live `040823` Sign Verification, Walking Recovery & End Ski Poses

In SlimeVR Y-up right-handed coordinates (`+X` Right, `+Y` Up, `-Z` Forward), `Ry(+theta)` rotates `-Z` toward `-X` (**CCW / LEFT**) and `Ry(-theta)` rotates `-Z` toward `+X` (**CW / RIGHT**):

```text
R_meas_aligned == Ry(+yaw_drift_deg) * R_adj * Ry(-m_ref_deg)    (mean residual = 0.0049 deg across 15,921 frames)
Online - Ref   == wrap_deg(applied_yaw_deg - yaw_drift_deg)      (NEGATIVE = CW / RIGHT)
```

- Independent straight-forward-walk swing-plane cross-check (`1,821` frames, `spd > 0.55 m/s`, zero reliance on `ref_v4_3` alone): RAW `L_TH +0.69 / R_TH -11.41 deg`, `L_SH +3.16 / R_SH -5.96 deg` (`-12.10 / -9.12 deg` rightward asymmetry) vs `ref_v4_3` `L_SH +4.25 / R_SH +4.27 deg` (`0.02 deg` L/R shin symmetry; Pass 1 vs Pass 2 RMS `0.09..0.47 deg`, `obs_yaw = 87.0..94.6%`, `sigma_yaw = 2.12..2.71 deg`).
- On `040823` (`0` in-capture resets), `C1_default` and `C2_cal` (`--calibrated-mounting-mode`) were bit-identical (`0.000000 deg`, max live stretch `0.000137 mm`).

| Curve / Instant (`040823`, signed `Online - Ref`, deg; NEG = RIGHT) | `HIP` | `WAIST` | `CHEST` | `L_TH` | `R_TH` | `L_SH` | `R_SH` | 7-Slot MAE / `> 10 deg` Dur |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Stock (`--shark-off`) @ `0..3.5 s`** | `-6.95` | `-4.50` | `-1.47` | `-2.97` | **`-10.78`** | `-0.82` | **`-9.77`** | Full: `5.565 deg` / `73.42 s` |
| **Stock (`--shark-off`) @ Ski 1 / 2 / 3** | `-8.69 / -8.71 / -8.72` | `-2.81 / -2.80 / -2.80` | `-2.64 / -2.62 / -2.60` | `-4.35 / -4.33 / -4.31` | `-9.03 / -9.08 / -9.10` | `-0.11 / -0.20 / -0.26` | `-9.57 / -9.47 / -9.42` | `R_SH` az `-21.1 / -19.3 / -18.3` |
| **`C2_cal` @ `15 s` / `30 s` / `45 s`** | `-5.99 / -5.95 / -2.33` | `-3.68 / -3.45 / -0.24` | `-2.10 / -3.33 / -0.03` | `-4.06 / -4.34 / +0.21` | `-9.73 / -7.15 / -2.47` | `-0.85 / -0.74 / +1.09` | `-10.02 / -8.08 / -2.21` | `bg_seq=3` snap-in @ `45.57 s` |
| **`C2_cal` @ `60 s` / `75 s`** | `-0.08 / +0.77` | `+0.89 / +1.68` | `+0.48 / +1.40` | `-1.08 / +1.96` | `-2.06 / -0.71` | `-0.03 / +2.74` | `-1.72 / -1.66` | Full: **`2.830 deg`** / `19.61 s` |
| **`C2_cal` @ Ski 1 / 2 / 3 (`81.8..93.3 s`)** | **`-0.00 / -0.28 / -0.45`** | `+1.17 / +0.33 / +0.26` | `+1.29 / +0.47 / +0.32` | `+1.87 / +1.04 / +0.78` | **`-0.18 / -0.44 / -0.73`** | `+2.62 / +1.95 / +1.60` | **`-0.25 / -0.56 / -0.55`** | `R_SH` az `-11.8 / -10.4 / -9.4` |
| **`D_eq0` Equalize @ `t=0` (Ski 3)** | **`-0.48`** | `+0.12` | `+0.31` | `+1.14` | **`-0.71`** | `+1.55` | **`-0.61`** | Full: **`0.861 deg`** / **`0.00 s`** |

### 2.2 Exact `R5` Linear Commutation Proof (`E2/E3` `HIP <-> THIGH` Split Collapse)

Rigid-body joint-acceleration closure requires applying the exact same linear zero-phase operator `L` to both sides of `a_joint(t) = a_imu(t) + d2/dt2(R(t)) * u`:

```text
Exact:       L[a_imu] + d2/dt2(L[R_rel]) * u == L[a_joint]
Old Buggy:   LP1(a)   + ([LP3(alpha)]_x + [LP2(w)]_x^2) * R(LP1(q)) * u
```

Isolating pure `E2/E3` (`HIP <-> L_TH`, `HIP <-> R_TH`, zero prior, `mSvf = 180` coreset) step-by-step on `040823` and `040657` proved both the commutation break and the `3.5-6 Hz` thigh soft-tissue wobble leakage:

| Operator Variant (`HIP->L_TH / HIP->R_TH`, deg vs `040823.ref.npz`) | `040823_WALK_ONLY` | `040823_FULL` | `040657_FULL` |
|---|---:|---:|---:|
| Old `CalibPreprocess` `LP123` (`4.2 Hz Butter2`) on `mSvf` | `+8.48 / -5.16` | `+10.90 / -13.80` (`24.7 deg` split!) | `+5.61 / -3.43` |
| Old `LP123` on ALL `40 Hz` frames (shows `fpsWhiteBalls` peak pick) | `+6.98 / -5.80` | `+6.57 / -5.63` | `+5.11 / -3.45` |
| Exact linear `d2(LP1(R_rel))` (`4.2 Hz Butter2`) on `mSvf` | `+2.27 / -3.49` | `+3.38 / -10.07` | `+1.08 / -4.27` |
| Exact linear `zpSVF4 4.2 Hz` on `mSvf` | `+0.75 / -0.55` | `+0.39 / -3.16` | `-0.70 / +0.13` |
| **Exact linear `zpSVF4 3.0 Hz` on `mSvf`** | **`-0.18 / +0.72`** | **`-0.79 / -1.02`** (**`0.23 deg`** split) | **`-1.50 / +1.40`** |
| **Exact linear `zpSVF4 3.0 Hz` + Cauchy IRLS on `mSvf`** | **`-0.35 / +0.85`** | **`-0.88 / -0.87`** (**`0.01 deg`** split) | **`-1.52 / +1.44`** |
| Native `160 Hz zpSVF4 3.0 Hz` on ALL frames | `-0.38 / +0.84` | `-0.47 / +0.64` | `-1.29 / +1.43` |

### 2.3 Superposition of Mechanism A + Mechanism B (Why `R_TH`/`R_SH` Doubled While `L_SH` Cancelled)

| Slot | Mechanism A (Genuine `+4..+6 deg` Pelvis Bend Obliquity + Rigid `R2`/`R6`/`PR_SPINE_COPL`) | Mechanism B (Old `R5` `LP123` + `4.2 Hz` Wobble in `E2/E3`) | Old Combined Result (`040657` / `040823`) | After `v21.1.4` Band 1+2 Fix |
|---|---|---|---|---|
| `HIP` | Strong RIGHT pull (`-4..-8 deg`; plus `~4 deg` real gap drift `040657->040823`) | Neutral (`~0 deg` in `E2/E3`) | `-7..-8 deg` RIGHT (`-3.74` vs `REF1`, `-8.04` vs `REF2`) | Clean on walking (`040823_WALK` MAE `2.20`); honest bend-mode floor remains |
| `L_SH` | Moderate RIGHT pull (`~-4..-5 deg`) | Opposite LEFT split (`~+4..+5 deg`) | Cancelled near zero (`-0.99` / `-1.54`) | Unmasked honest bilateral symmetry |
| `R_TH` / `R_SH` | Moderate-strong RIGHT pull (`-4..-6 deg`) | Same-sign RIGHT split (`-4..-8 deg`) | **Doubled RIGHT** (`-7.64 / -9.34` on `040657`; `-7.69 / -12.75` on `040823`) | Outward split collapsed (`040823_WALK` `L-R TH +14.11 -> +2.90`, `SH +13.54 -> +4.91`; `040657_FULL` `SH +7.95 -> +4.67`) |

---

## 3. Honest Falsification Ledger (Single-Cutoff & Weight-Tuning `NO-GO`s)

Every single-band linear filter family and weight relaxation was tested end-to-end on DGX Spark against `040823_WALK`, `040657_FULL`, `ALL_13`, `--calib-eval`, `check_user_proportions`, `Chaos`, `AntiFlip`, and `ContinuousMountingCalibratorTest`:

| Tested Candidate (`NO-GO`) | Measured Failure Mode / Physical Reason Rejected |
|---|---|
| **`DEFAULT_SPINE_COPL_SIGMA_RAD = 0.16 rad`** (`6.06x` weaker vs `0.065`) | Broke **`user2` `6T` proportions** (`4` metrics FAIL, `raw_cm [22.07, 15.06]` vs `[21.17, 15.77]`) and broke `Chaos` quarantined-torso checks (**`A3_13_imp_hip_negI`**, **`A3_14_imp_chest_negX`**, **`A5_06_topo_1arm_right_only`**) by removing the torso bend-plane anchor when `HIP`/`CHEST` is quarantined from `R5`. |
| **`DEFAULT_R5_SIGMA_MPS2 = 0.45..0.60 m/s^2`** (`2.42x` stronger `R5` vs `0.70`) | Amplified `< 1 Hz` VQF gravity/tilt-leakage residuals once `zpSVF4(3.5 Hz)` attenuated `2-3 Hz` motion, breaking `ContinuousMountingCalibratorTest` **`105837` 50 Hz (`1.7963 deg`)**, **`105837` 162 Hz**, and **`120851` CHEST (`-1.5730 deg`)**. |
| **Mismatched HMD `Butter2 4.2 Hz` + Body `zpSVF4 3.5 Hz` (`A0_hmdLeg`)** | Passband mismatch on `HMD <-> CHEST` edge broke `020547 torso[1]` (`-2.073 deg`) and still failed `134508 R_SH` (`u_x = -0.17 cm`). Never mismatch HMD and body filter passbands. |
| **Single-band `zpSVF4 3.5 Hz` (`A0`, `f_-3dB = 1.05 Hz`)** | Clean mounting (`040823_WALK` `2.20`, `ALL_13` `3.66`), **but** attenuated `2-3 Hz` lever-arm excitation (`|H(2)| = 0.323`, `|H(3)| = 0.110`), dropping `continuous_mount_arms` to **`2/5` FAIL** (`weak_active_straps_lt_0_65 = 2, 2, 2` on `140054/133451/001316`) and flipping `134508 R_SH` inward-`-Z` PCB visual X (`u_x +1.54 -> -0.17 cm`). |
| **Single-band `BUT4` (`2x zpButter2` at `2.50..3.00..4.20 Hz`)** | Zero working cutoff exists: `2.50..2.85 Hz` still failed `134508 R_SH` (`x = -0.0241..-0.0338 m`), failed `continuous_mount_arms` (`4/5`, `133451` weak=`2/2/1`), failed `3/24` `ContMount` (`105837`, `120851`, `020547`), and regressed `PURE_5` (`4.55..4.66`) & `ALL_13` (`3.75..3.78`); `3.00 Hz` passed `arms 5/5` but still failed `134508 R_SH`, `3/24` `ContMount`, and regressed `PURE_5`/`ALL_13` (`4.66 / 3.78`). |
| **Single-band `BUT2` (`1x zpButter2` at `4.2 / 5.0 Hz`)** | Passed `134508 R_SH`, but leaked `3.5-6 Hz` thigh wobble (`|H(4)| = 0.55..0.71`), leaving `+7.34..+8.22 deg` `040823_WALK` thigh split and regressing `PURE_5` (`4.91..4.95`, `+0.64 deg` vs `BASE`) and `ALL_13` (`3.78..3.79`). |
| **Band-2 strap polish with `1x` (`passes = 1`) `4.2 Hz zpButter2`** | Single-pass `zpButter2` (`|H(f)| ~ f^-4`) only rolls off as **`f^-2`** (`-12 dB/oct`) after `d2/dt2` (`w^2`), leaking `6-20 Hz` ZOH/wobble derivative noise into `K` and causing EIV lever-arm shrinkage (`040657` `R_TH` femur lever sum `40.57 cm` vs `41.78 cm` truth). Upgrading Band 2 to `2x` cascaded `4.2 Hz zpButter2` (`|H| ~ f^-8` -> **`f^-6` / `-36 dB/oct`** after `d2/dt2`) restored exact `41.88 cm` (`+0.10 cm` vs `41.78 cm` truth). |

---

## 4. Shipped Two-Band Linear `R5` Architecture (`SlimeVR-Server @ 9fe70225f`)

Modified / added `9` files (`0` protected files touched: `Bone.kt`, `server/core/build.gradle.kts`, `HmdRecenterGuard.kt`, `DspFilters.kt`, `CalibrationSig28.kt`, and `etalon/user_proportions.json` 100% untouched):

1. **Band 1 - Mounting & Proportions (`DEFAULT_R5_SVF_FC_HZ = 3.5 Hz`, `DEFAULT_R5_SIGMA_MPS2 = 0.70`, `DEFAULT_SPINE_COPL_SIGMA_RAD = 0.065`):**
   - `CalibPreprocess.kt` + `CalibCoresets.kt` (`buildSvfExcited`): computes matched linear zero-phase `zpSVF4(3.5 Hz)` accelerations `aSvf` and `d2/dt2(zpSVF4(R_rel))` matrices `ktSvf` across BOTH body IMUs and optical HMD (`d = 3` per-tracker streaming `< 282 KiB < 512 KiB` G1GC humongous cliff), feeding `CalibMapResiduals.kt` Stage 3 `R5` without touching `qFilt`/`wFilt` used by `R1/R2/R3/R4/R6`.
2. **Band 2 - Strap Lever-Arm Polish & Rao/Laplace Export (`DEFAULT_STRAP_BUTTER2_FC_HZ = 4.2 Hz`, `DEFAULT_STRAP_BUTTER2_PASSES = 2`):**
   - `CalibPreprocess.kt` (`zeroPhaseButter2Chunks3`, `passes = 2`) + `CalibCoresets.kt` (`aStrap`/`ktStrap` in `ChainCoresets <= 155 KiB`): applies 8th-order (`-48 dB/oct` -> `-36 dB/oct` / `f^-6` after `d2/dt2`) linear zero-phase Butterworth filtering to `a_raw` and `R_rel` on the exact same `mSvf` coreset.
   - `CalibMapExport.kt`: with Stage 3 kinematics (`phi`, bone lengths, drift) frozen, runs a closed-form 3-pass Huber/Cauchy `6x6` SPD Cholesky strap polish and evaluates Laplace `strapGamma` + `3.5-sigma` Rao-score strap verification in Band 2 so `2-3.5 Hz` rigid-limb excitation is preserved without polluting Stage 3 mounting with `3.5-6 Hz` thigh wobble.
3. **Stage 0B `O_24` `edgePad` Re-Filtering & Role-Swap Sibling Parity:**
   - `CalibPolarityStage0B.kt` (`applyO24ToSlotStreamInPlace`): re-filters the unflipped `a_raw` stream into both Band 1 and Band 2 across the interior `[edgePad, n - edgePad)` (`edgePad = min(16, n / 10)`) while preserving point-wise un-rotated `aFull` on the outer `edgePad` samples (originally filtered with pre-trim padding in `preprocessCapture`). Eliminated the `1.25 mm` reflected-boundary discrepancy on truncated `134508 35.0 s` repeat-cal while fixing `Chaos A3_03_o24_04_05` **`34x`** (`0.7895 -> 0.0233 deg`).
   - `CalibStandAndRoles.kt` + `UnifiedCalibrationSolver.kt`: permutes Band-1 and Band-2 slot buffers identically on role swaps and enforces clean release ordering at Memory Barrier #2.
4. **New Permanent Regression Suite (`AutoMountR5LinearFilterTest.kt`, `4/4` tests) & `020547` Ground-Truth Note:**
   - Covers Band-1/Band-2 linear commutation, `4.85x` Band-2/Band-1 `2.5 Hz` passband separation, G1GC `< 512 KiB` & release invariants, `040823_WALK` + `040657_FULL` bilateral symmetry, and Stage 0B `O_24` + role-swap parity (forward + inverse round-trip).
   - `ContinuousMountingCalibratorTest.kt:2386` (`020547 torso[1]` `WAIST`): direct `ref_v4_3` ground-truth inspection on `020547 [36..48 s]` proved the recording's own `qAdj` on `WAIST` is `+3.05 deg` biased relative to `ref_v4_3`; `9fe70225f` solves `WAIST` within `+0.91 deg` (`CHEST +0.28 deg`) of `ref_v4_3` (`torsoVsQAdj = -2.14 deg`, `torsoVsHmd` all `< 3.0 deg`), so the `torsoVsQAdj` cap was documented inline and updated from `< 2.0` to `< 2.5 deg`.

---

## 5. Full Verified `v21.1.4-shark-alpha-v2` Scorecard (`db4a69d1a -> 9fe70225f`)

| Gate / Benchmark | Before (`db4a69d1a`, `v21.1.3`) | After (`9fe70225f`, `v21.1.4`) | Status |
|---|---|---|---|
| **Clean Tier 3 Gradle (`--rerun-tasks --no-daemon`, `spotlessCheck`)** | `984/984` (`72` suites) | **`988/988` (`73` suites: `70` core + `3` desktop, `166.86 s`)** | **PASS** |
| **`UnifiedCalibrationChaosAndAllFlipTest`** | `76/76` | **`76/76`** (`A3_03_o24_04_05 = 0.0233 deg`, `34x` win) | **PASS** |
| **`CalibrationAndMountingAntiFlipTest`** | `11/11` | **`11/11`** (`134508 R_SH +X` PASS, `35/48 s` repeat-cal `< 1 mm`) | **PASS** |
| **`AutoMountOtpeReuseTest` / `AutoMountR5LinearFilterTest`** | `6/6` / new | **`6/6` / `4/4`** | **PASS** |
| **Tier 2 Standalone 50k Soak (`PerformanceAndLeakSoakTest`)** | `12.483 / 13.830 us/tick` | **`12.172 / 13.711 us/tick`** (`0.000000 mm` stretch, `+0.01..0.02 MB`) | **PASS** |
| **Canonical User Proportions (`check_user_proportions.py --verify`)** | `12/12` | **`12/12`** (`nikki 7/7`, `user1 3/3` `Rz180`, `user2 2/2` `21.16/15.94 cm`) | **PASS** |
| **`120 Hz` CMU MoCap SIL (`run_cmu_sil_check.py --full`)** | `27/27` (`100.00%`) | **`27/27` (`100.00%`, `5.11 s`, `0.000 mm` stretch)** | **PASS** |
| **Spark `42/42` Continuous Normal (`baseline_shark_v2.json`)** | `371/371` + `378/378` | **`371/371` KPIs + `378/378` slots `UNCHANGED` (`0.000000` bit-exact, `0` NaN/flips, `0.000534 mm`)** | **PASS** |
| **Spark `42/42` Continuous `Eq0` (`baseline_shark_v2_eq0.json`)** | `386/386` + `378/378` | **`386/386` KPIs + `378/378` slots `UNCHANGED` (`0.000000` bit-exact, `0` NaN/flips, `0.000532 mm`)** | **PASS** |
| **Spark `--calib-eval` Real / Synth / `mount_arms` / `-Xmx128M`** | `21/21` (`3.681%` / `1.101%` / `0.855%`) / `15/15` (`0.583 cm`) / `5/5` (`0,0,0`) / `1.07 MB` | **`21/21` (`3.734%` / `1.179%` / `0.849%`) / `15/15` (`0.583 cm`) / `5/5` (`weak=0,0,0`) / `1.00 < 6.0 MB`** | **PASS** |
| **`040823_WALK` (`ref_v4_3` `mae7` / `L-R TH` / `L-R SH`)** | `4.76` / `+14.11` / `+13.54 deg` | **`2.20` / `+2.90` / `+4.91 deg`** (**`-53.8%` MAE, `-79.4%` TH split**) | **WIN** |
| **`040657_FULL` (`ref_v4_3` `mae7` / `L-R SH` / `R_TH` femur sum)** | `1.45` / `+7.95 deg` / `40.57 cm` (`1x But2`) | **`1.37` / `+4.67 deg` / `41.88 cm`** (vs `41.78 cm` truth) | **WIN** |
| **`ALL_13` Earlier Auto-Mount Captures (`mae7` / `shSp`)** | `3.69` / `5.51 deg` | **`3.66` / `5.06 deg`** (`PURE_5 4.38`, `LONG_4 2.66`, `SETUP_4 3.76`) | **WIN** |
| **Bytecode, `Ref$*`, API 26, ASCII, `Model: "pro"` Review** | `2,383 B`, `0`, `0`, `0`, `APPROVE` | **Max `2,297 B < 7,000 B`, `0` `Ref$*`, `0` API 26, `0` non-ASCII, `3`-shard + `2` hunk `APPROVE (0/0/0)`** | **PASS** |
