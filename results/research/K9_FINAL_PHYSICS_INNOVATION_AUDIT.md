# Pillar 3: Real-Data Physics & Kinematic Innovation Audit for Multi-Body Adaptive-R(t) Observer / Kalman Filter

**Bottom-Line Verdict (GO with Exact Physical Design Laws):**
A **zero-sphere, non-binary-lock, loose Adaptive-`R(t)` Multi-Body Observer / Kalman Filter** CAN achieve **`0.00 ms` clean lag** and catch **7/7 real pokes, wiggles, and waist adjustments** using purely **edge-local rigid-body kinematics** (zero global FK tree, zero sphere disagreement, zero 2nd derivative of `R_meas`), **provided it obeys 4 hard physical laws measured directly on our 6 real `.slimebin` recordings (`105837`, `102938`, `231106`, `025130`, `065729`, `031059`):**

1. **Use 1st-Derivative Edge-Local Velocity-Space HPF (`VelHPF_Local_14Hz`) - NEVER 2nd-Derivative High-`fc` `alpha` or 3rd-Derivative Jerk:**
   Raw `4-sample` finite-diff / Savitzky-Golay `alpha` (`SG4`) and jerk (`FD4`) suffer catastrophic ZOH stair-step and real heel-strike amplification (`SNR_Max = 0.34 - 0.38`; clean walk explodes to `307 m/s^2` and `192,589 m/s^3` vs poke medians `118 m/s^2` and `65,824 m/s^3`). Even **packet-deduplicated** 4-unique-packet derivatives (`Pkt4_dedup`) only halve the blowup (`SNR_Max = 0.68` accel, `0.43` jerk). By contrast, **Edge-Local 1st-Derivative `VelHPF_Local_14Hz`** (`Crit2 14 Hz` + `60 ms` leaky HPF on `d/dt(R_p u_p - R_c u_c)` vs `leaky_int(a_c - a_p)`) matches global FK `VelHPF_FK` to 3 decimals, stays phase-locked at both `64 Hz` (`102938`) and `165 Hz` (`r = 0.95 - 0.97`, lag `< 2 ms`), and with **common-mode `min(|a_p|, |a_c|)` `140 ms` peak-hold normalization** separates **7/7 pokes/wiggles/waist-adj (`0.173 - 0.476`)** cleanly above **all 13 upright/sofa clean clips (`<= 0.1093` on core-5 middle nodes, `<= 0.1312` including distal shins)**!
2. **Differential (`omega`) Neighbor Coupling Crushes Absolute `SLERP` on Trunk - With 2 Topology Rules:**
   - **Trunk (`WAIST <-> CHEST`, `WAIST <-> HIP`):** Differential coupling eliminates the `11 - 44 deg` static lying bias (`0.00 deg` static error!) and tracks bends, walks, sofa falls, and bed rolls with **`R^2 = 0.78 - 0.95`** and **`1.3 - 10.3 deg` `1.0 s` blindfold p95 drift** (vs `27 - 76 deg` world freeze).
   - **Rule A (`CHEST`):** NEVER feed raw `omega_HMD` into `CHEST`'s process model (head turns give `R^2 = -1.66` and `44.9 deg` `1 s` drift during lying!). Couple `CHEST` differentially to **`WAIST` only** (`3.0 deg` `1 s` drift on `065729_P7_SideRoll`, `5.6 deg` on `102938_DeepBends`, `R^2 = 0.952`), and use HMD ONLY for translational `p_c7` innovation.
   - **Rule B (`THIGHS`):** Bilateral `0.5 * (omega_HIP + omega_SHIN)` **FAILS** on thighs during bends (`R^2 = -0.64`, `26.1 deg` `1 s` drift), sofa sits (`R^2 = 0.24 - 0.35`, `60 - 87 deg` `1 s` drift), and walks (`R^2 = 0.31`, `46 deg`), because hip+knee DOFs let the thigh pitch `90 deg` while both `HIP` and `SHIN` remain vertical (`AbsCal` fails by `80 - 102 deg`!). Thighs require high angular process noise `Q_omega` (damped inertia + weak `HIP` coupling + translational joint-center constraints), NOT bilateral `SLERP` or `0.5 * (omega_HIP + omega_SHIN)`.
3. **Timing Skew & Strap Compliance Floor (`~2 - 12 ms`) Sets the Exact Loose Deadzone:**
   Median pairwise IMU packet age skew is `1.5 - 2.4 ms` (`p95 = 5.4 - 8.1 ms` at `165 Hz`; `p95 = 11.5 - 15.6 ms` at `64 Hz`). Mechanical/compliance lag between kinematic velocity and IMU velocity is **`-0.2 to +2.6 ms`** on knees (`L_TH->L_SH`), **`+3.4 to +12.2 ms`** on hips (`HIP->THIGH`), and **`+3.6 to +12.5 ms`** on `HMD_c7->CHEST_imu` (at `165 Hz`; `+27.2 ms` on `64 Hz` `102938_DeepBends`). Because velocity-space skew error scales linearly as `r_vel_skew ~ |a| * tau_skew` (`~0.01 s * |a|`), normalizing by **`1 + 0.45 * min(a_hold_p, a_hold_c) + 3.0 * min(v_hold_p, v_hold_c)`** absorbs clean timing/compliance lag without self-attenuating single-tracker pokes, establishing a **`0.115` (core-5) / `0.135` (shins) loose deadzone** for guaranteed `0.00 ms` clean lag.
4. **Lying/Floor Contact Physics (`065729_P1_SqRise162` & `231106_Prone`):**
   - `065729_P1_SqRise162` (`t = 162.466 s`) is actually a **floor-prone-to-kneel push-up** (`hy = 0.36 m, hpY = +0.22`) where BOTH thighs press against the floor (`HIP->L_TH = 0.677 m/s`, `HIP->R_TH = 0.516 - 0.765 m/s`) while `HIP->WAIST = 0.004 - 0.008 m/s` (perfect zero!). Naive 3-edge `top2` aggregation on `HIP` wrongly blamed `HIP` (`0.222`) even though `HIP->WAIST` was zero; a Multi-Body Factor Graph / EKF naturally blames BOTH thighs (or relaxes prone contact) when `HIP->WAIST ~ 0`!
   - Physical bed/floor presses (`231106_Prone5_FlPress`, `Prone6_Sausage`) and chest reset taps (`065729_P8/P9`) genuinely inject `0.22 - 0.39` normalized `VelHPF` impulses; clean lying rolls (`065729_P7_SideRoll 354 s`, `P3`, `P4`, `P6`) stay **`<= 0.1094`** (strictly inside the clean deadzone!).

---

## Reproducible Audit Artifacts
All scripts and raw JSON dumps live strictly inside `archived scratch directory`:
- Main analysis script: `analyze_kinematic_innovations.py` -> `physics_audit_results.json`
- Deep-dive cadence / onset / `P1` script: `analyze_deepdive.py` -> `physics_deepdive_results.json`
- `P1` floor-rise & lying peak-hold check: `check_p1_and_lying_norm.py`
- Common-mode `min` vs `max` denominator SNR verification: `verify_min_denom_snr.py`

---

## 1. Real Hardware ZOH Packet Cadence & Derivative-Order Noise Audit

### 1.1 True Packet Update Rates on `.slimebin` Hardware (ICM-45686 + Meta Quest Pro)
Direct inspection of consecutive-frame bit changes in `imu_raw_rot`, `imu_adj_rot`, `imu_lin_acc`, and `native_pos` reveals the true sampling structure:

| Recording | Stream FPS (`dt`) | `raw_rot` Update (`Hz`) | `lin_acc` Update (`Hz`) | HMD Pos Update (`Hz`) | `raw_rot` Inter-Packet Gap (`1 / 2 / 3 / 4+` ticks) |
|---|---:|---:|---:|---:|---|
| `105837` (Walk1) | `165.56 Hz` (`6.04 ms`) | `90.3%` (`149.6 Hz`) | `81.5%` (`135.0 Hz`) | `100.0%` (`165.5 Hz`) | `89.8% / 9.8% / 0.4% / 0.0%` |
| `102938` (JumpB) | **`64.32 Hz` (`15.55 ms`)** | `94.0%` (`60.5 Hz`) | `92.6%` (`59.6 Hz`) | `100.0%` (`64.3 Hz`) | `93.7% / 6.2% / 0.0% / 0.0%` |
| `231106` (SofaSit) | `165.64 Hz` (`6.04 ms`) | `89.6%` (`148.5 Hz`) | `74.5%` (`123.4 Hz`) | `100.0%` (`165.6 Hz`) | `89.8% / 9.4% / 0.7% / 0.2%` |
| `025130` (Kicks) | `164.91 Hz` (`6.06 ms`) | `91.6%` (`151.1 Hz`) | `90.2%` (`148.8 Hz`) | `100.0%` (`164.9 Hz`) | `91.4% / 8.2% / 0.3% / 0.1%` |
| `065729` (Walk) | `164.64 Hz` (`6.07 ms`) | `92.7%` (`152.6 Hz`) | `86.8%` (`142.9 Hz`) | `100.0%` (`164.6 Hz`) | `92.6% / 7.0% / 0.4% / 0.1%` |
| `031059` (Walk) | `164.96 Hz` (`6.06 ms`) | `91.1%` (`150.3 Hz`) | `85.0%` (`140.2 Hz`) | `100.0%` (`165.0 Hz`) | `90.9% / 8.6% / 0.5% / 0.1%` |

**Physical Consequence:** Even on `~150 Hz` ICM-45686 streams sampled at `165 Hz`, **`7.0 - 9.8%` of ticks are ZOH repeats** (`12 ms` stair-steps) and `lin_acc` repeats on `10 - 25%` of ticks (and up to `47.6%` during calmer torso intervals like `Push_B1`). On any 2nd (`1/dt^2`) or 3rd (`1/dt^3`) finite difference, a single `[x, x, y, y]` ZOH step creates a massive `[0, +2, -2, 0]` impulse! Moreover, any filter deployed in SlimeVR MUST remain phase-consistent across **both `64 Hz` (`dt = 15.6 ms`) and `165 Hz` (`dt = 6.0 ms`)**!

### 1.2 Head-to-Head Causal Innovation Channel Comparison (34 Real Clips)
All channels below are **strictly causal** with `65 ms` post-stale muting (`fresh & age <= 20 ms`), evaluated via incident-edge `top2` node aggregation across trunk+legs (nodes `0..6`, edges `0..5` + `HMD p_c7 <-> CHEST`). Acute pokes = `[Push_B1, Push_B2, LTH_Wig, RTH_Wig, CH1_Poke]`.

| Innovation Channel (Deriv Order) | Units | Quiet Stand P99 | Clean Dyn P99 | Clean Dyn Max (`Worst Clip`) | Lying (`065729 P3..P9`) Max | Prone (`231106`) Max | Acute Poke Med | `SNR_P99` (`Poke/ClnP99`) | `SNR_Max` (`Poke/ClnMax`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SVF4_acc_3Hz`** (2nd, 4-pole) | `m/s^2` | `0.210` | `0.933` | `2.089` (`P1_SqRise162`)* | `1.80` | `2.67` | `2.688` | `2.88` | **`1.29`** |
| `SVF4_acc_6Hz` (2nd, 4-pole) | `m/s^2` | `0.274` | `2.113` | `7.800` (`P1_SqRise162`) | `8.53` | `7.63` | `5.812` | `2.75` | `0.75` |
| `SVF4_acc_10Hz` (2nd, 4-pole) | `m/s^2` | `0.349` | `9.037` | `14.979` (`102938_JumpB`) | `26.60` | `12.40` | `9.496` | `1.05` | `0.63` |
| `SVF4_acc_14Hz` (2nd, 4-pole) | `m/s^2` | `0.468` | `23.973` | `36.332` (`102938_JumpB`) | `45.65` | `18.96` | `16.345` | `0.68` | `0.45` |
| `Crit2_acc_3Hz` (2nd, 2-pole) | `m/s^2` | `0.236` | `2.597` | `5.322` (`P1_SqRise162`) | `8.89` | `6.48` | `4.454` | `1.72` | `0.84` |
| `Crit2_acc_10Hz` (2nd, 2-pole) | `m/s^2` | `0.564` | `18.557` | `31.848` (`105837_Walk1`) | `37.96` | `27.78` | `12.026` | `0.65` | `0.38` |
| `Crit2_acc_14Hz` (2nd, 2-pole) | `m/s^2` | `0.901` | `30.240` | `53.091` (`105837_Walk1`) | `48.88` | `43.66` | `21.748` | `0.72` | `0.41` |
| **`VelHPF_Local_10Hz_norm`** (1st) | `m/s*` | `0.016` | `0.102` | `0.458` (`P1_SqRise162`)* | `0.77` | `0.50` | `0.397` | **`3.90`** | `0.87` |
| **`VelHPF_Local_14Hz_norm`** (1st) | `m/s*` | `0.017` | `0.120` | `0.499` (`P1_SqRise162`)* | `1.02` | `0.54` | `0.432` | **`3.59`** | `0.87` |
| `VelHPF_FK_14Hz_norm` (1st, FK) | `m/s*` | `0.017` | `0.118` | `0.500` (`P1_SqRise162`)* | `1.02` | `0.54` | `0.432` | `3.67` | `0.86` |
| `SG4_raw161_acc` (2nd, 4-samp) | `m/s^2` | `2.967` | `70.859` | `307.14` (`231106_CW`) | `463.39` | `241.60` | `118.24` | `1.67` | **`0.38`** |
| `Pkt4_dedup_acc` (2nd, 4-pkt) | `m/s^2` | `2.185` | `51.809` | `158.97` (`231106_CW`) | `192.22` | `246.16` | `108.09` | `2.09` | `0.68` |
| `SG7_raw161_acc` (2nd, 7-samp) | `m/s^2` | `1.024` | `20.642` | `66.94` (`231106_Sq`) | `140.80` | `109.55` | `56.65` | `2.74` | `0.85` |
| `FD4_raw161_jerk` (3rd, 4-samp) | `m/s^3` | `2026.6` | `49091` | `192589` (`105837_Walk1`) | `264008` | `136463` | `65824` | `1.34` | **`0.34`** |
| `Pkt4_dedup_jerk` (3rd, 4-pkt) | `m/s^3` | `1219.1` | `32140` | `114641` (`231106_CW`) | `87996` | `142345` | `49244` | `1.53` | **`0.43`** |
| `SVF4_jerk_6Hz` (3rd, 4-pole) | `m/s^3` | `4.151` | `43.833` | `172.39` (`P1_SqRise162`) | `476.92` | `215.11` | `151.02` | `3.45` | `0.88` |
| `SVF4_jerk_10Hz` (3rd, 4-pole) | `m/s^3` | `11.208` | `154.14` | `624.14` (`105837_Walk1`) | `1525.3` | `777.61` | `468.43` | `3.04` | `0.75` |

*\*Note on `065729_P1_SqRise162`: Excluding floor-prone push-up `P1_SqRise162` (Section 1.4), `SVF4_acc_3Hz` upright/sofa clean max is `1.515 m/s^2` (`105837_SideSteps`) and `VelHPF_Local_14Hz_norm` upright/sofa clean max is `0.318` (`105837_Walk1`).*

### 1.3 Verdict on Nikki's "4-Sample / Changing Force (Jerk)" Intuition vs 1st-Derivative Velocity-Space HPF
1. **Why raw 4-sample `alpha` and jerk fail:** Differentiating `R_meas` twice (`SG4`) or thrice (`FD4`) over 4 ticks (`18 ms` at `165 Hz`) amplifies ZOH stair-step noise by `1/dt^2` (`~27,400 s^-2`) and `1/dt^3` (`~4.5e6 s^-3`):
   - Quiet standing P99 jumps from `0.017 m/s` (`VelHPF`) -> `2.97 m/s^2` (`SG4`) -> **`2,027 m/s^3`** (`FD4_jerk`).
   - Packet deduplication (`Pkt4_dedup`, fitting strictly over 4 unique packet arrival timestamps) cuts `SG4` clean explosion almost in half (`307.1 -> 159.0 m/s^2`, `FD4_jerk` `192,589 -> 114,641 m/s^3`), proving **~40-50% of the blowup is pure ZOH repeat aliasing**.
   - **However, the remaining ~50% is real biomechanics!** Heel strikes, kicks, and rapid sofa sits create sharper genuine `2nd`/`3rd`-derivative accelerations (`159 m/s^2`, `114,641 m/s^3`) than a hand pushing a chest or thigh tracker (`108 m/s^2`, `49,244 m/s^3`), leaving even deduplicated `Pkt4` inverted (`SNR_Max = 0.68` accel, `0.43` jerk).
2. **Why `SVF4_acc` degrades above `3 - 6 Hz` (and breaks at `64 Hz`):**
   - Increasing `SVF4` bandwidth from `3 -> 6 -> 10 -> 14 Hz` grows clean peaks by **`17.4x`** (`2.09 -> 36.33 m/s^2`) while poke peaks only grow **`6.1x`** (`2.69 -> 16.35 m/s^2`), driving `SNR_Max` monotonically down (`1.29 -> 0.75 -> 0.63 -> 0.45`).
   - Worse, on `64.3 Hz` capture `102938_JumpBounce` (`dt = 15.55 ms`), `causal_svf4_exact_with_d1_d2`'s discrete `a2_out` develops severe phase lead relative to `y2` once `wn * dt >= 0.6`: lag shifts from **`-3.8 ms` (`r = 0.997`) at `3 Hz`** to **`-25.4 ms` at `6 Hz`** to **`-84.8..-107.8 ms` (`r = 0.57`) at `10 Hz`**!
3. **Why Edge-Local 1st-Derivative `VelHPF_Local_14Hz` + Common-Mode `min` Peak-Hold Normalization WINS:**
   For any rigid bone edge `(p, c)` with learned lever arms `(u_p, u_c)`, differentiating joint-center equality `p_p + R_p u_p = p_c + R_c u_c` **once** gives:
   ```text
   (v_c - v_p) - d/dt(R_p u_p - R_c u_c) = 0
   ```
   Applying exact phase-matched `Crit2(14 Hz)` + `60 ms` leaky HPF (`H(s) = s / (s + 1/0.060)`) to both sides turns `(v_c - v_p)` into `leaky_int(a_c_f - a_p_f, 0.060)` (ZERO double integration, ZERO unknown `v_0`, ZERO global FK tree, ZERO 2nd derivative of `R`!).
   Normalizing each edge residual by **common-mode `140 ms` causal peak-held motion** `D_min = 1 + 0.45 * min(a_hold_p, a_hold_c) + 3.0 * min(v_hold_p, v_hold_c)` suppresses whole-body dynamic noise (where BOTH ends accelerate) while preserving **100% of single-tracker poke SNR** (where neighbors stay quiet, unlike `max(a_p, a_c)` which lets the poked node's own whip self-attenuate the poke!):

| Regime / Clip | `VelHPF_Local_14Hz` (`min` Common-Mode Denom) | `VelHPF_Local_14Hz` (`max` Denom) | Zero-FP Margin (`minD / 0.1378` all; `minD / 0.115` core-5) | `minD` Latency @ `0.1378` (`0FP`) |
|---|---:|---:|---:|---:|
| **All 13 Upright/Sofa Clean Clips (Core-5 max)** | **`<= 0.1093`** (`031059_SofaSitFall`) | `<= 0.095` | `< 1.00x` (`0.00%` FP) | - |
| **All 13 Upright/Sofa Clean Clips (incl. Shins)** | **`<= 0.1312`** (`102938_JumpBounce L_SH`) | `<= 0.1145` (`231106_CW R_SH`) | `< 1.00x` (`0.00%` FP) | - |
| `105837_Walk1` / `025130_CleanKicks` (Core-5 / All) | `0.0729 / 0.1154` ; `0.0987 / 0.1280` | `0.1060` ; `0.1069` | clean | - |
| `031059_HighKnees` / `031059_SofaSitFall` (Core-5 / All) | `0.0780 / 0.1310` ; `0.1093 / 0.1253` | `0.0939` ; `0.1020` | clean | - |
| **POKE `231106_Push_B1`** (`CHEST`, `t_on=375.205s`) | **`0.3702`** | `0.3124` | **`2.69x`** (`3.22x` core-5) | **`70.3 ms`** *(22 ms from surge)* |
| **POKE `231106_Push_B2`** (`CHEST`, `t_on=385.431s`) | **`0.4759`** | `0.4388` | **`3.45x`** (`4.14x` core-5) | **`14.8 ms`** |
| **POKE `025130_CH1_Poke`** (`CHEST`, slow start `529.33s`) | **`0.4348`** | `0.3566` | **`3.16x`** (`3.78x` core-5) | `1171.7 ms` *(catches main snap)* |
| **POKE `025130_CH2_Poke`** (`CHEST`, gentle `604.42s`) | **`0.2714`** | `0.2398` | **`1.97x`** (`2.36x` core-5) | `1273.3 ms` *(catches snap)* |
| **POKE `025130_LTH_Wig`** (`L_TH`, `392.93s`) | **`0.3074`** | `0.2265` | **`2.23x`** (`2.67x` core-5) | `1143.5 ms` *(slow start -> rapid wig)* |
| **POKE `025130_RTH_Wig`** (`R_TH`, `383.40s`) | **`0.1728`** | `0.1401` | **`1.25x`** (`1.50x` core-5) | `514.7 ms` |
| **POKE `025130_WAIST_Adj`** (`WAIST`, gentle `681.87s`) | **`0.1772`** | `0.1235` | **`1.29x`** (`1.54x` core-5) | `5718.5 ms` *(catches main tug)* |

**Crucial Multi-Timescale Conclusion:** `VelHPF_Local_14Hz` (`min` denom) catches **7/7 pokes/wiggles/waist-adj** with **0 false triggers across all 13 upright/sofa clean clips**, reacting in **`15 - 70 ms`** on sharp impulses (`Push_B1/B2`). However, because `tau_hp = 60 ms` attenuates slow `< 1.5 Hz` pushes (`CH1/CH2` gentle pre-push, `WAIST_Adj`, sustained holds), the Adaptive-`R(t)` observer should combine **fast `VelHPF_Local_14Hz` (impulse inflation)** with **slow `SVF4_acc_3Hz` (`<= 1.52 m/s^2` upright clean max vs `1.52 - 3.19 m/s^2` pokes)** plus leaky `R(t)` persistence!

### 1.4 Lying, Prone & `065729_P1_SqRise162` Physics Forensics
- **`065729_P1_SqRise162` (`t = 162.466 s`) Dissection:** At `t = 162.466 s`, HMD height is **`hy = 0.36 m`** and pelvis up-vector is **`hpY = +0.22`** (horizontal prone push-up off the floor, NOT an upright squat!). The edge innovations are **`HIP->WAIST = 0.004 - 0.008 m/s`** (zero!) while **`HIP->L_TH = 0.677 m/s`** (`0.333` norm) and **`HIP->R_TH = 0.516 - 0.765 m/s`** (`0.222 - 0.333` norm). Both thighs simultaneously experience floor-contact torque while `HIP` and `WAIST` move rigidly together. A naive 3-edge `top2` heuristic falsely blamed `HIP` (`0.222`); a factor-graph/EKF sees `HIP->WAIST ~ 0` and isolates the floor contact to `L_TH`/`R_TH`!
- **`065729 P3..P9` Lying (with Peak-Held `VelHPF_Local_14Hz`):**
  - Clean bed lying & rolls stay strictly inside the upright deadzone: `P3_RTH_PrWiFi = 0.1094`, `P4_RSH_BedHit = 0.0794`, `P6_CH_FlatPrs = 0.0794`, **`P7_SideRoll` (`354 s`) = `0.0924` (`p99 = 0.0159`)**!
  - Only flat-prone floor thighs (`P5_FlatPrLegs = 0.1373`) and actual hand-taps on the chest tracker (`P8_PropTapR1 = 0.3483`, `P9_SupineR2 = 0.3923`, which physically ARE chest pokes for TapDetection!) exceed `0.131`.
- **`231106 Prone1..7`:** `Prone4_KickBh` stays clean (`0.0836`), while hard floor contact on prone chest/hips produces genuine external-torque innovations (`Prone1_2 = 0.1445`, `Prone4b = 0.1356`, `Prone5_FlPress = 0.2543`, `Prone6_Sausage = 0.2195`). Posture-aware relaxation of `R(t)` inflation sensitivity when `hpY < 0.35` (prone/supine) keeps lying natural while letting standing pokes trigger instantaneously.

---

## 2. Neighbor Coupling Observability: Absolute `SLERP` vs Differential (`omega`) Coupling

We evaluated how accurately each middle bone (`CHEST`, `WAIST`, `HIP`, `L_TH`, `R_TH`) is predicted when its own sensor is treated as absent/untrusted (`R_meas -> inf`), comparing:
- **`AbsCal`:** Calibrated neutral-offset absolute `SLERP(R_parent_cal, R_child_cal, 0.5)`
- **Differential propagation (`R_hat(t+dt) = exp(omega_pred * dt) @ R_hat(t)`):** World freeze (`omega = 0`), Parent-only (`omega_p`), Child-only (`omega_c`), and Bilateral (`0.5 * (omega_p + omega_c)`), evaluated over `0.5 s`, `1.0 s`, and `2.0 s` blindfold windows.

### 2.1 Master Observability Table (`p95` Blindfold Drift & Active-Motion `R^2`)

| Bone (`Par + Ch`) | Clip | `AbsCal` `p50 / p95` (`deg`) | `AbsCal` Static `p95` (`deg`) | `1.0 s` Drift `p95`: `Frz / Par / Ch / Bi` (`deg`) | `0.5 s` / `2.0 s` Best Diff `p95` (`deg`) | Active `R^2`: `Par / Ch / Bi` | Winning Coupling Law |
|---|---|---:|---:|---|---|---|----|
| **`WAIST`** (`CH+HP`) | `102938_DeepBends` | `10.1 / 22.3` | `22.5` | `63.3 / 5.6 / 27.9 / 13.7` | `4.1 / 20.8` (`Par` / `Bi`) | `0.953 / 0.791 / 0.917` | **Bilateral `0.5*(CH+HP)`** |
| **`WAIST`** (`CH+HP`) | `105837_Walk1` | `3.6 / 6.4` | `7.1` | `27.2 / 9.7 / 8.0 /` **`5.1`** | **`6.0 / 5.2`** (`Bi`) | `0.579 / 0.803 /` **`0.866`** | **Bilateral `0.5*(CH+HP)`** |
| **`WAIST`** (`CH+HP`) | `231106_SofaSit` | `9.1 / 13.2` | `11.0` | `63.8 / 17.8 / 30.4 /` **`10.3`** | **`7.5 / 10.5`** (`Bi`) | `0.806 / 0.725 /` **`0.894`** | **Bilateral `0.5*(CH+HP)`** |
| **`WAIST`** (`CH+HP`) | `031059_SofaSitFall` | `4.6 / 8.8` | `8.9` | `73.0 / 20.0 / 25.0 /` **`8.6`** | **`7.4 / 9.2`** (`Bi`) | `0.799 / 0.778 /` **`0.878`** | **Bilateral `0.5*(CH+HP)`** |
| **`WAIST`** (`CH+HP`) | `065729_P7_SideRoll` | `10.1 / 11.5` | **`11.5`** | `1.6 / 3.0 / 1.3 /` **`1.5`** | **`1.1 / 2.0`** (`Bi`) | `0.494 / 0.855 /` **`0.840`** | **Bilateral (`0.00 deg` static!)** |
| **`WAIST`** (`CH+HP`) | `065729_P8_PropTap` | `9.0 / 11.2` | `13.8` | `20.0 / 13.8 / 12.1 /` **`8.7`** | **`8.1`** / - (`Bi`) | `-0.23 / -0.84 /` **`0.627`** | **Bilateral `0.5*(CH+HP)`** |
| **`CHEST`** (`HMD+WA`) | `102938_DeepBends` | `4.6 / 10.5` | `9.4` | `61.8 / 17.1 /` **`5.6`** `/ 7.6` | **`4.1`** (`WA`) / `9.8` (`Bi`) | `0.909 /` **`0.952`** `/ 0.965` | **`WAIST`-only (`Ch`)!** |
| **`CHEST`** (`HMD+WA`) | `105837_Walk1` | `11.6 / 21.0` | `20.8` | `25.5 / 35.7 /` **`9.7`** `/ 18.0` | `12.2` (`WA`) / `18.4` (`Bi`) | `-0.274 /` **`0.617`** `/ 0.522` | **`WAIST`-only (NO `om_HMD`!)** |
| **`CHEST`** (`HMD+WA`) | `231106_SofaSit` | `22.3 / 37.8` | `34.7` | `62.5 / 52.3 /` **`17.8`** `/ 27.8` | **`11.7`** (`WA`) / `26.7` (`Bi`) | `-0.038 /` **`0.809`** `/ 0.664` | **`WAIST`-only (NO `om_HMD`!)** |
| **`CHEST`** (`HMD+WA`) | `031059_SofaSitFall` | `16.8 / 31.1` | `33.0` | `65.8 / 62.2 /` **`20.0`** `/ 33.7` | **`13.9`** (`WA`) / `40.6` (`Bi`) | `0.127 /` **`0.777`** `/ 0.693` | **`WAIST`-only (NO `om_HMD`!)** |
| **`CHEST`** (`HMD+WA`) | `065729_P6_FlatPrs` | `30.0 / 40.0` | **`40.0`** | `22.8 / 32.7 / 23.6 / 22.2` | `18.8 / 26.1` (`Bi`) | `-0.135 / -0.071 / 0.049` | *Mattress flex; `0 deg` static* |
| **`CHEST`** (`HMD+WA`) | `065729_P7_SideRoll` | `22.0 / 43.7` | **`43.7`** | `3.4 / 44.9 /` **`3.0`** `/ 22.0` | **`1.9`** (`WA`) / `31.3` (`Bi`) | **`-1.656`** `/ 0.436 / 0.240` | **`WAIST`-only (HMD ruins it!)** |
| **`HIP`** (`WA+THm`) | `102938_DeepBends` | `12.0 / 18.9` | `18.4` | `36.4 / 27.9 / 46.3 /` **`13.7`** | **`7.4 / 17.6`** (`Bi`) | `0.475 / -0.821 /` **`0.826`** | `WA` + light `THm` |
| **`HIP`** (`WA+THm`) | `105837_Walk1` | `5.8 / 11.6` | `11.8` | `29.2 /` **`8.0`** `/ 19.3 / 11.2` | **`6.6`** (`WA`) / `12.6` (`Bi`) | **`0.814`** `/ -0.324 / 0.600` | **`WAIST`-dominant** |
| **`HIP`** (`WA+THm`) | `231106_SofaSit` | `13.2 / 19.8` | `15.1` | `60.0 / 30.4 / 45.8 /` **`14.6`** | **`11.2 / 14.2`** (`Bi`) | `0.722 / 0.123 /` **`0.771`** | `WA` + light `THm` |
| **`HIP`** (`WA+THm`) | `065729_P7_SideRoll` | `14.0 / 15.2` | **`15.2`** | `1.5 /` **`1.3`** `/ 3.3 / 1.6` | **`1.0`** (`WA`/`Bi`) / `2.2` | **`0.828`** `/ 0.367 / 0.780` | **`WAIST`-dominant** |
| **`L_TH`** (`HP+LSH`) | `102938_DeepBends` | `19.1 / 34.0` | `34.1` | `15.6 / 46.8 /` **`8.5`** `/ 26.1` | `6.2` (`SH`) / `37.5` (`Bi`) | **`-3.086`** `/ 0.408 / -0.639` | **NO `om_HIP`! High `Q_omega`** |
| **`L_TH`** (`HP+LSH`) | `105837_Walk1` | `7.8 / 42.5` | `8.1` | `38.5 / 35.4 / 68.4 / 46.0` | `32.0` (`HP`) / `37.9` (`Bi`) | `0.146 / -0.158 / 0.306` | **Weak coupling; high `Q_omega`** |
| **`L_TH`** (`HP+LSH`) | `231106_SofaSit` | `61.1 / 86.0` | **`72.3`** | `92.5 / 48.2 / 66.6 / 59.9` | `33.7` (`HP`) / `64.3` (`Bi`) | `0.270 / 0.063 / 0.347` | **High `Q_omega`; use `p_hip/p_kn`** |
| **`L_TH`** (`HP+LSH`) | `031059_SofaSitFall` | `81.7 / 102.3` | **`104.2`** | `99.9 / 75.0 / 98.1 / 87.3` | `53.9` (`HP`) / `93.3` (`Bi`) | `0.137 / -0.059 / 0.236` | **High `Q_omega`; use `p_hip/p_kn`** |
| **`R_TH`** (`HP+RSH`) | `065729_P7_SideRoll` | `77.5 / 80.0` | **`80.0`** | `6.2 / 5.7 / - /` **`4.5`** | **`2.7 / 5.9`** (`Bi`) | `0.297` (`Bi`) | **Diff `0.00 deg` static!** |

### 2.2 Direct Verification of the Static-Lying Hypothesis & Kalman Process-Model Implications
1. **Static lying hypothesis CONFIRMED:** During `065729_P7_SideRoll` (`354 s` of real bed lying & rolling), `AbsCal` `SLERP` suffers **`43.7 deg`** static error on `CHEST`, **`11.5 deg`** on `WAIST`, **`15.2 deg`** on `HIP`, and **`80.0 deg`** on `R_TH` (`104.2 deg` on `031059_SofaSitFall` `L_TH`). By contrast, differential/velocity coupling has **`0.00 deg` static error** (`1.0 s` blindfold p95 drift = **`1.45 deg` `WAIST`**, **`1.29 deg` `HIP`**, **`3.01 deg` `CHEST <- WAIST`**, **`1.53 deg` `L_TH <- HIP`**!).
2. **Exact Process-Model Coupling Matrix for Round 1 Kalman/Observer:**
   - `WAIST` predicted from `0.5 * (omega_CHEST + omega_HIP)`: tight process noise (`sigma_omega ~ 12 - 18 deg/s`, `R^2 = 0.84 - 0.92`).
   - `CHEST` predicted from **`1.0 * omega_WAIST`** (and `0.0 * omega_HMD`!): moderate process noise (`sigma_omega ~ 18 - 25 deg/s`, `R^2 = 0.62 - 0.95` on active trunk motion; zero head-turn contamination!). Use HMD strictly via translational `p_c7` innovation.
   - `HIP` predicted from **`0.8 * omega_WAIST + 0.2 * omega_TH_MID`** (or `1.0 * omega_WAIST` during gait/supine): moderate process noise (`sigma_omega ~ 15 - 24 deg/s`, `R^2 = 0.72 - 0.91`).
   - `L_TH` / `R_TH`: **DO NOT** use strong `0.5 * (omega_HIP + omega_SHIN)` coupling (`R^2 = -0.64..+0.35`). Use gentle damped-inertia / low-gain `HIP` coupling (`alpha_HIP ~ 0.3 - 0.5` only when `HIP` is calm or rolling, zero when `HIP` pitches into a bend) with large angular process noise (`sigma_omega ~ 45 - 65 deg/s`), relying on translational joint-center velocity innovation to keep `R_thigh` tight during clean motion and briefly hold pre-poke local pose during `0.2 - 1.0 s` thigh wiggles.

---

## 3. Packet Arrival Skew & Strap Compliance Phase Lag (The Loose-Deadzone Floor)

### 3.1 Measured Packet Arrival Skew (`age_ms`) and Kinematic-vs-IMU Cross-Correlation Lag
Positive `lag_ms` in `kin -> imu` means IMU acceleration/velocity lags kinematic rotation (`R_meas`); positive `HMD_c7 -> CHEST_imu` means `CHEST` IMU lags Quest Pro HMD optical `p_c7`.

| Clip (`fps`) | Pairwise `|age_c - age_p|` `med / p95` (`ms`) | `Vel14Hz` `kin->imu` Lag (`ms`, `r`, `rmsDrop%`) | `Acc10Hz` `kin->imu` Lag (`ms`, `r`) | `HMD_c7 -> CHEST_imu` `Vel14Hz` Lag (`ms`, `r`) |
|---|---|---|---|---|
| `025130_CleanKicks` (`165 Hz`) | `LT-LS: 2.0/6.3`, `HP-LT: 2.4/6.6`, `HMD-CH: 1.7/5.6` | `LT-LS: +0.6ms (r=0.95)`, `RT-RS: +1.1ms (r=0.95)`, `HP-LT: +3.4ms (r=0.93)` | `LT-LS: -12.7ms (r=0.92)`* | **`+3.6 ms`** `(r=0.75)` |
| `231106_Clean3_Sk` (`166 Hz`) | `LT-LS: 2.1/7.0`, `HP-LT: 2.1/7.5`, `HMD-CH: 1.9/5.6` | `LT-LS: +0.7ms (r=0.97)`, `RT-RS: -0.2ms (r=0.96)`, `HP-LT: +9.2ms (r=0.84, -2%)`, `HP-RT: +11.0ms (r=0.85, -3%)` | `LT-LS: -8.5ms (r=0.94)`* | **`+6.5 ms`** `(r=0.65)` |
| `105837_Walk1` (`166 Hz`) | `LT-LS: 2.0/6.6`, `HP-LT: 2.1/7.0`, `HMD-CH: 2.1/6.5` | `LT-LS: +1.3ms (r=0.96)`, `RT-RS: +1.9ms (r=0.96)`, `HP-LT: +7.3ms (r=0.88, -2%)`, `HP-RT: +10.1ms (r=0.83, -2%)`, `WA-CH: +2.1ms (r=0.86)` | `LT-LS: -7.7ms (r=0.94)`* | **`+3.9 ms`** `(r=0.93)` |
| `065729_CleanWalk` (`165 Hz`) | `LT-LS: 2.0/6.1`, `HP-LT: 1.5/6.1`, `HMD-CH: 1.5/5.5` | `LT-LS: +1.0ms (r=0.97)`, `RT-RS: -0.2ms (r=0.94)`, `HP-LT: +8.1ms (r=0.87, -2%)`, `HP-RT: +9.6ms (r=0.87, -3%)`, `WA-CH: +4.0ms (r=0.84)` | `LT-LS: -5.7ms (r=0.95)`* | **`+6.6 ms`** `(r=0.85)` |
| `031059_HighKnees` (`165 Hz`) | `LT-LS: 1.6/6.0`, `HP-LT: 2.1/7.3`, `HMD-CH: 1.5/5.5` | `LT-LS: +2.6ms (r=0.96)`, `RT-RS: +1.8ms (r=0.96)`, `HP-LT: +12.2ms (r=0.87, -4%)`, `HP-RT: +9.8ms (r=0.86, -3%)`, `WA-CH: +9.8ms (r=0.79)` | `LT-LS: -5.1ms (r=0.93)`* | **`+12.5 ms`** `(r=0.66)` |
| `102938_DeepBends` (`64 Hz`) | `WA-CH: 0.1/15.6`, `HMD-CH: 0.03/10.6` | `WA-CH: +7.5ms (r=0.74)`, `HP-LT: +0.1ms (r=0.60)`, `LT-LS: +2.0ms (r=0.71)` | *(discrete `SVF4` alias)* | **`+27.2 ms`** `(r=0.92, -4%)` |
| `102938_JumpBounce` (`64 Hz`) | `WA-CH: 0.1/15.6`, `HMD-CH: 0.04/11.6` | `WA-CH: -2.0ms (r=0.96)`, `HP-LT: -0.3ms (r=0.96)`, `LT-LS: -1.1ms (r=0.92)` | *(`-84.8..-107.8ms` alias!)* | **`-9.6 ms`** `(r=0.68)` |

*\*Note: Systematic `-5.1 to -12.7 ms` negative lags in `Acc10Hz` are an artifact of `causal_svf4_exact_with_d1_d2`'s discrete `a2_out` phase lead (`wn * dt = 0.38` at `165 Hz`, `0.98` at `64 Hz`), NOT physical IMU lead. `Vel14Hz` (`Crit2` 1st-deriv + exact leaky integral) eliminates this discrete phase error (`r = 0.95 - 0.97`!).*

### 3.2 Individual Kick/Stride Burst Onset Analysis (`THIGH` -> `SHIN`)
Evaluating individual dynamic kicks (`omega_TH > 180 deg/s`, local `+/- 150 ms` non-wrapping windows):
- **`025130_CleanKicks` (`n = 39` bursts):** Rigid-body `v_kin -> v_imu` median lag = **`+0.96 ms`**, `p90 |lag|` = **`11.5 ms`**.
- **`105837_Walk1` (`n = 32` bursts):** Rigid-body `v_kin -> v_imu` median lag = **`+0.88 ms`**, `p90 |lag|` = **`6.32 ms`**.
- **Anatomical asymmetry (Hip vs Knee):**
  - Across **knees (`THIGH -> SHIN`)**, bone/strap transmission is extremely tight: **`0.6 - 2.6 ms`** median lag (`r = 0.95 - 0.97`), and removing optimal lag only reduces residual RMS by `0 - 1%`.
  - Across **pelvis/hip soft tissue (`HIP -> THIGH`)**, soft-tissue + strap compliance lag is **`+7.3 to +12.2 ms`** during high-dynamic walks, skates, and high knees (removing optimal lag cuts residual RMS by `2 - 4%`, `r = 0.83 - 0.88`).
  - Across **`HMD_c7 -> CHEST_imu`**, SlimeVR IMU lags Quest Pro HMD optical `p_c7` by **`+3.6 to +12.5 ms`** at `165 Hz` (`+27.2 ms` on `64 Hz` `102938_DeepBends`), reflecting ~`5 - 12 ms` Wi-Fi + on-board VQF latency vs OpenVR predicted HMD pose!

### 3.3 Exact Physical Floor for the Loose Adaptive-`R(t)` Deadzone
From Sections 1 and 3, clean motion generates a baseline velocity-space innovation floor governed by two physical terms:
1. **Static noise + ZOH floor:** `sigma_0 ~ 0.017 m/s` (`p99` quiet standing).
2. **Timing-skew + soft-tissue compliance floor (`tau_skew ~ 6 - 12 ms`):** `r_vel_skew ~ |a_body| * tau_skew + epsilon_u * |v_body|`, where `tau_skew ~ 0.010 s` (`10 ms`) and lever-arm / tissue-shift fraction `epsilon_u ~ 0.05 - 0.10`.
   - At `|a_body| = 15 m/s^2` (brisk walk/kick/jump), `|a| * 0.010 s = 0.15 m/s` - matching our measured unnormalized clean peaks (`0.16 - 0.32 m/s`)!
   - Dividing by `D_min = 1.0 + 0.45 * min(a_hold_p, a_hold_c) + 3.0 * min(v_hold_p, v_hold_c)` collapses ALL 13 upright/sofa clean clips to **`<= 0.1093`** on core-5 nodes and **`<= 0.1312`** on shins!

**Recommended Loose Deadzone & Adaptive-`R(t)` Law for Round 1 Candidates:**
- Define dimensionless innovation `z_k(t) = VelHPF_Local_14Hz_minDenom_top2(k)` (plus slow `z_slow(k) = SVF4_acc_3Hz_top2(k) / 1.65`).
- **Strict `0.00 ms` clean deadzone:** For `z_k <= z_dead` (`z_dead = 0.120` core-5, `0.140` shins) and `z_slow <= 1.0`, set Kalman measurement noise `R_k(t) -> R_min` (gain `K -> I`, exact `0.00 ms` pass-through!).
- **Smoothly inflating `R_k(t)` (zero binary lock):** Above `z_dead`, inflate `R_k(t) = R_min * (1 + gamma * max(0, z_k - z_dead)^p)` with leaky decay when `z_k < z_dead`, while propagating the state via **topology-specific differential coupling** (`WAIST <- 0.5*(CH+HP)`, `CHEST <- WAIST`, `HIP <- 0.8*WA+0.2*THm`, `THIGHS <- damped inertia + weak HIP`)!
