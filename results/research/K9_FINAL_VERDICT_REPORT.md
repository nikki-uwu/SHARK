# Full-Corpus Bake-Off & Final Champion Verdict

**Executive Verdict:** **PORT ANALOG CHAMPION (`K9_Final`)**
**Champion Implementation:** `archived scratch artifact` (`run_k9_final`)
**Complete Results JSON:** `archived scratch artifact`

---

## 1. Decision Matrix: `PORT K9_Final` vs `PORT M5` vs `DROP GUARD (RAW)`

| Option | Verdict | Decisive Evidence (Full Suite + Unseen `031059` / `003453`) |
|---|---|---|
| **`PORT K9_Final`** | **RECOMMENDED** | Zero false triggers on all 12 clean clips (`0.00 ms` lag, `0.000 deg` worst exc), `0.00 s` across all `1,527 s` of `065729` lying, `0.000%` on `Prone1..7` & `FloorLie`, `0.000% > 1.5d` (`0.08 deg` max) across `1,455 s` of unseen `031059` (incl. sofa falls #1-#4) & `003453`. Suppresses `T3` cushion ankle lift by `13.80 cm` (`74.2%`, `2.53 d` step), `T1` wiggle by `92.9%` (`1.63 d` bend RMSE), `T2` bounce by `61.7%` (`5.61 d` lag), `T4` entry by `90.5%` (`0.58 d` rel step), and acute pokes by `42.9%` (`50-63%` on `Push_B1/B2`, `LTH_Wig`, `CH2_Poke`) at `~11.5 us/tick` active (`~2.4 us/tick` clean). |
| `PORT M5` | Reject | Binary `p_lying > 0.5` cliff fails `T3` (`+0.75 cm`, **`59.50 deg` single-frame snap**, `jerk2=59.52`); binary lock stalls `T2` squat (**`16.78 d` RMSE / `42.48 d` max lag** on `L_TH`); **`19.93 deg` false lock** on unseen `031059_CasualWalkStand_A`; higher cost (`~17.5 us/tick`, 3D spheres + IRLS + IK). |
| `DROP GUARD (RAW)` | Fallback only if zero-intervention preferred | `0.0 us/tick` and `0.00 s` on `P2_Kneel2` / `StandHighKnees`, but leaves `18.58 cm` `T3` cushion lift, `19.05 d` `T1` chest wiggle, `146.2 d/s` `T2` landing bounce jitter, `55.0 d` `T4` squish, and `15-43 d` unmitigated pokes (`Push_B1/B2`, `LTH_Wig`, `CH1/CH2`). |
| Keep `M0` (`d43de082`) | Reject | `20.96 d` false clean excursion, `54.89 d` `StandHighKnees`, `22.77 s` `065729` lying, `23.31%` `Prone`, `-3.35 cm` (worsens!) `T3`, and `14.9-32.4 d` false locks on unseen `031059` / `003453`. |

---

## 2. Why `K9_Final` Was Synthesized & Verified Over `K6`, `K7`, and `K8`

Diagnostic ablation on `--mode fast` established three concrete root causes behind the Round 2 split between `K6` (`8.5 us`), `K7` (`9.5 us`), and `K8` (`12.5 us`):
1. **`FloorLie` (`K8 0.62%` / `K6 0.90%` vs `K7 0.00%`):** `K8` tightened `DEADZONE_ACC[WAIST]` to `1.000` (vs `K6/K7 1.050`), causing a `2.09 deg` `WAIST` graze while standing up from `102938_FloorLie`. Harmonizing `DEADZONE_FAST` (`0.115` on `WAIST/CHEST/THIGHS`) and `DEADZONE_ACC` (`1.050` on `WAIST/THIGHS`) restores **`0.000%` `FloorLie`** (`1.26 deg` max).
2. **`LTH_Wig` & `CH1_Poke` (`K8 33.2% / 32.0%` vs `K6 59.8% / 31.8%`) without losing `RTH_Wig` / `WAIST_Adj`:** `K8`'s clean-ring entry pull (`anc_bias`) and return-cosine unlatch (`ret_f`) pulled `L_TH` outward on slow pre-lock drift and prematurely dumped `phi_hold` during reversal, while `K8`'s `osc_ratio` alone prevented `K6/K7`'s negative overshoot on `WAIST_Adj` (`-13.1% / -40.2% -> +0.5%`). Removing `anc_bias` + `ret_f` and setting `TAU_HOLD_UP = 2.40 s` lifted `LTH_Wig` `33.2% -> 51.5%`, `CH1_Poke` `32.0% -> 39.3%`, `T3` `12.90 -> 13.80 cm`, and lowered `T4` release step `0.94 -> 0.58 deg`, while removing 32-slot quaternion ring overhead (`160.1 -> 142.8 us` Python, `~12.5 -> ~11.5 us/tick` Kotlin).
3. **`T2` & `T3` Trunk-Gated Jump Proxy:** Gating `p_jump` by trunk vertical acceleration (`max(pj[HIP], pj[CHEST]) > 0.40`) prevents localized limb hits from disarming holds while preserving full squat absorption on `T2` (**`61.7%` bounce rej, `5.61 deg` max lag RMSE** -- best of all 7 architectures).

---

## 3. Full-Corpus Scorecard (`--mode full`, incl. ALL `1,527 s` of `065729` Lying)

### 3.1 Hard Laws, Speed, Clean Controls & Full Lying/Prone/6T Audit

| Metric | `RAW` | `M0` | `M5` | `K6` | `K7` | `K8` | **`K9_Final`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Est. Kotlin API 26 (`us/tick` active / clean) | `0.0` | `14.5` | `17.5` | `8.5` | `9.5` | `12.5` | **`11.5` (`~2.4`)** |
| Python runtime (`us/tick`) | `2.2` | `130.6` | `184.8` | `169.6` | `152.6` | `160.1` | **`142.8`** |
| Law 1: Max `SO(3)` stretch (`mm`) / ortho err | `0.000 / 2e-15` | `0.000 / 6e-13` | `0.000 / 2e-15` | `0.000 / 2e-15` | `0.000 / 2e-15` | `0.000 / 2e-15` | **`0.000 / 2e-15`** |
| Law 2: `0 ms` causality leak (`deg`) | `0.000 (True)` | `0.000 (True)` | `0.000 (True)` | `0.000 (True)` | `0.000 (True)` | `0.000 (True)` | **`0.000 (True)`** |
| Law 3: Mutation / `v_anchor` FB (`m/s`) | `0.000 (True)` | `0.000 (True)` | `0.000 (True)` | `0.000 (True)` | `0.000 (True)` | `0.000 (True)` | **`0.000 (True)`** |
| **Clean Lag Max (`ms`)** | `0.00` | `0.01` | `0.00` | `0.00` | `0.00` | `0.00` | **`0.00`** |
| **Clean `>1.5d` (`%`) / Worst Exc (`deg`)** | `0.000 / 0.00` | `0.085 / 20.96` | `0.000 / 0.00` | `0.000 / 0.00` | `0.000 / 0.00` | `0.000 / 0.00` | **`0.000 / 0.00`** |
| `adv8_real` / `M2c` DeepBend diff (`deg`) | `0.00 / 0.00` | `0.00 / 0.00` | `0.00 / 0.00` | `0.00 / 0.00` | `0.00 / 0.00` | `0.00 / 0.00` | **`0.00 / 0.00`** |
| `031027_StandHighKnees` (`%>1.5d / max d`) | `0.000 / 0.00` | `2.885 / 54.89` | `0.837 / 27.25` | **`0.039`** `/ 13.69` | `0.047 / 14.01` | `0.178 /` **`12.17`** | `0.141 / 12.51` |
| `P1_SqRise162` dist (`s / max d`) | `0.00 / 0.0` | `1.35 / 20.2` | `0.00 / 0.0` | `0.00 / 0.0` | `0.00 / 0.0` | `0.00 / 0.0` | **`0.00 / 0.0`** |
| **`065729` Full Lying (`1527s`: `dist_s / % / max`)** | `0 / 0 / 0` | `22.77 / 1.49 / 41.9` | `0 / 0 / 0` | `0.00 / 0.00 / 0.0` | `0.00 / 0.00 / 0.0` | `0.00 / 0.00 / 0.0` | **`0.00 / 0.00 / 0.0`** |
| `065729_uEarly` (`dist_s / max d`) | `0.00 / 0.0` | `9.30 / 38.5` | `0.00 / 0.0` | `0.00 / 0.0` | `0.00 / 0.0` | `0.00 / 0.0` | **`0.00 / 0.0`** |
| `065729 P3..P9` (`dist_s` max across all 7) | `0.00` | `8.52 (41.9d)` | `0.00` | `0.00` | `0.00` | `0.00` | **`0.00`** |
| `231106_Prone_All` (`Prone1..7` `dist%`) | `0.000%` | `23.305%` | `0.000%` | `0.000%` | `0.000%` | `0.000%` | **`0.000%`** |
| **`102938_FloorLie` (`dist%`)** | `0.000%` | `0.796%` | `0.000%` | `0.900%` | **`0.000%`** | `0.623%` | **`0.000%`** |
| Reset Extra Snap (`deg`) | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | **`0.000`** |
| `6T`: `Push_B1` (`rej%`) / `PrePostR2` (`d`) | `0.0 / 0.0` | `26.6 / 15.0` | `73.0 / 0.0` | `58.7 / 0.0` | `59.7 / 0.0` | `53.0 / 0.0` | **`52.1 / 0.0`** |
| `P2_Kneel2` dist (`s / max d`) | `0.00 / 0.0` | `13.00 / 31.9` | `12.92 / 34.7` | `11.53 / 29.9` | `11.09 / 38.9` | `10.46 / 35.5` | **`10.46 / 35.6`** |

### 3.2 Real Pokes (`7` Clips) & Torture Probes (`T1..T4`)

| Metric / Probe | `RAW` | `M0` | `M5` | `K6` | `K7` | `K8` | **`K9_Final`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Acute Pokes (`lat15 med ms / mean rej%`)** | `- / 0.0%` | `129 / 44.0%` | `49 / 66.6%` | **`109 / 43.2%`** | `116 / 38.5%` | `105 / 38.5%` | **`118 / 42.9%`** |
| Acute Poke `step_max / jerk2` | `3.91 / 3.48` | `15.39 / 15.43` | `2.02 / 2.02` | **`1.73 / 1.30`** | **`1.73 / 1.30`** | **`1.73 / 1.30`** | **`1.73 / 1.30`** |
| - `231106_Push_B1` (`rej% / lat15`) | `0.0% / -` | `59.1% / 98ms` | `82.9% / 42ms` | `59.0% / 64ms` | `51.3% / 64ms` | `62.1% / 64ms` | **`63.1% / 64ms`** |
| - `231106_Push_B2` (`rej% / lat15`) | `0.0% / -` | `68.2% / 66ms` | `69.9% / 21ms` | `67.2% / 21ms` | `53.4% / 21ms` | `56.9% / 21ms` | **`57.8% / 21ms`** |
| - `025130_RTH_Wig` (`rej% / lat15`) | `0.0% / -` | `-15.1% / 554ms` | `36.6% / 141ms` | `-15.9% / 561ms` | `-18.8% / 554ms` | **`-3.2% / 567ms`** | `-4.2% / 567ms` |
| - `025130_LTH_Wig` (`rej% / lat15`) | `0.0% / -` | `52.0% / 161ms` | `51.6% / 57ms` | **`59.8% / 155ms`** | **`59.8% / 168ms`** | `33.2% / 146ms` | **`51.5% / 173ms`** |
| - `025130_CH1_Poke` (`rej% / lat15`) | `0.0% / -` | `51.9% / 46ms` | `75.7% / 12ms` | `31.8% / 6ms` | `33.7% / 6ms` | `32.0% / 12ms` | **`39.3% / 12ms`** |
| - `025130_CH2_Poke` (`rej% / lat15`) | `0.0% / -` | `47.9% / 650ms` | `83.0% / 643ms` | `57.3% / 261ms` | `51.5% / 272ms` | `50.0% / 281ms` | `50.0% / 281ms` |
| - `025130_WAIST_Adj` (`rej% / lat15`) | `0.0% / -` | `0.0% / 5801ms` | `0.1% / 4808ms` | `-13.1% / 4816ms` | `-40.2% / 4816ms` | `+0.4% / 4816ms` | **`+0.5% / 4816ms`** |
| **`T1` (`wig% / bendRMSE / bendMax`)** | `0 / 0.23 / 0.9` | `86.5 / 11.45 / 14.1` | `97.5 / 4.17 / 6.2` | `90.1 / 2.41 / 5.3` | `88.7 / 1.72 / 4.3` | **`92.9 / 1.61 / 3.5`** | **`92.9 / 1.63 / 3.6`** |
| **`T2` (`bnc% / lagRMSE / max / post`)** | `0 / 0.60 / 1.5 / 0.1` | `22.1 / 6.61 / 17.8 / 2.5` | `19.7 / 16.78 / 42.5 / 0.2` | `63.5 / 11.17 / 26.1 / 0.6` | `52.0 / 9.57 / 28.5 / 0.2` | `57.6 / 5.99 / 19.8 / 0.1` | **`61.7 / 5.61 / 19.8 / 0.2`** |
| `T2` per-node (`CH` / `L_TH` `bnc% / lag`) | `0 / 0.6` | `27 / 6.6` ; `17 / 6.6` | `32 / 6.1` ; `7 / 16.8` | `69 / 11.2` ; `58 / 8.5` | `53 / 9.6` ; `51 / 4.7` | `78 / 2.1` ; `37 / 6.0` | **`79 / 2.1` ; `44 / 5.6`** |
| **`T3` (`ankSupp cm / est cm / step / jk2`)** | `0 / 18.58 / 4.7 / 2.2` | `-3.35 / 21.93 / 4.7 / 2.7` | `0.75 / 17.83 / 59.5 / 59.5` | **`14.30 / 4.29 / 2.5 / 1.4`** | `12.26 / 6.32 / 2.5 / 1.4` | `12.90 / 5.68 / 2.5 / 1.6` | **`13.80 / 4.79 / 2.5 / 1.6`** |
| **`T4` (`entRej% / 1s / 3s / rStp / ov / end`)** | `0 / 55 / 55 / 4.4 / 0 / 0` | `67.1 / 1.9 / 2.8 / 0.5 / 0 / 0` | `97.5 / 0 / 0 / 0 / 0 / 0` | **`94.5 / 4.1 / 25.8 / 0.51 / 0 / 0`** | `90.9 / 8.0 / 25.1 / 0.42 / 0 / 0` | `89.9 / 6.8 / 28.9 / 0.94 / 0 / 0` | **`90.5 / 6.4 / 27.4 / 0.58 / 0 / 0`** |

---

## 4. Unseen Multi-Recording Stress Check (`031059` & `003453`)

Zero tuning was performed on `rec_2026-11-27_031059.slimebin` (`982.6 s`) or `rec_2026-11-27_003453.slimebin` (`629.9 s`, `rc=1` calibrated).

| Unseen Recording Window | `RAW` | `M0` | `M5` | `K6` | `K7` | `K8` | **`K9_Final`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `031059_CasualWalkStand_A` (`20..615 s`, `>1.5d% / max`) | `0 / 0.00d` | `0.114% / 14.90d` | `0.013% / 19.93d` | `0.002% / 1.71d` | `0.001% / 2.43d` | **`0.000% / 0.08d`** | **`0.000% / 0.08d`** |
| `031059_SofaFalls_1to4` (`622..682 s`, `dist_s / max / stp / rec`) | `0 / 0 / 2.46 / 0` | `0.49s / 10.1d / 2.46 / 0` | `0.00s / 0.0d / 2.46 / 0` | `0.13s / 1.8d / 2.46 / 0` | `0.00s / 0.9d / 2.46 / 0` | **`0.00s / 0.9d / 2.46 / 0`** | **`0.00s / 0.9d / 2.46 / 0`** |
| `031059_CasualWalkStand_B` (`690..975 s`, `>1.5d% / max`) | `0 / 0.00d` | `0.334% / 32.43d` | `0.000% / 0.00d` | `0.000% / 0.00d` | `0.000% / 0.00d` | **`0.000% / 0.00d`** | **`0.000% / 0.00d`** |
| `003453_CasualWalkGaze` (`46..546 s`, `>1.5d% / max`) | `0 / 0.00d` | `0.050% / 18.09d` | `0.000% / 0.00d` | `0.000% / 0.00d` | `0.000% / 0.00d` | **`0.000% / 0.00d`** | **`0.000% / 0.00d`** |
| `003453_CrouchRecover` (`550..625 s`, `>1.5d% / max`) | `0 / 0.00d` | `0.037% / 4.89d` | `0.000% / 0.00d` | `0.000% / 0.00d` | `0.000% / 0.00d` | **`0.000% / 0.00d`** | **`0.000% / 0.00d`** |

`K9_Final` achieves `0.00 ms` lag and `0.000% > 1.5 deg` across **all `1,455 s` of unseen walking, sideways gaze, crouching, and deep sofa falls #1-#4** (eliminating `M0`'s `32.43 d` and `M5`'s `19.93 d` false locks).

---

## 5. Honest Residual Limitations (Zero Hype)

1. **`P2_Kneel2` (`10.46 s`, `35.6 deg` max):** Upright torso kneeling produces real multi-tracker hip/thigh/chest kinematic mismatches while `p_lying ~ 0`. `K9_Final` reduces distortion vs `M0` (`13.00 s`) and `M5` (`12.92 s`), but cannot match `RAW` (`0.00 s`) on upright kneeling transitions without losing `Push_B1`/`T3`.
2. **Slow Sub-Deadzone Ramps (`RTH_Wig = -4.2%`, `WAIST_Adj = +0.5%`, `LTH_Wig` `19.5 d` pre-lock jump):** Without double-integrated 3D spheres, gradual drift below `~15-20 deg/s` moves before crossing `VelHPF_Fast/Med`, making `M5`'s sphere-assisted acute mean (`66.6%`) higher than `K9_Final` (`42.9%`).
3. **Long Motionless Holds `> 2.5 s` (`T4` `27.4 d @ 3s`, `T3` `0.0 d @ 4s`, `CH1_Poke` `39.3%`):** `TAU_HOLD_UP = 2.40 s` intentionally trades infinite static holds for zero multi-second lockups.
4. **`StandHighKnees` (`0.141% > 1.5 d / 12.51 d`):** Brief high-knee landing peaks touch the deadzone (`20x` lower than `M0` `2.89%`, `6x` lower than `M5` `0.84%`; clip tail `2955.5+ s` contains a real chest slap).

---

## 6. Android API 26 Kotlin Implementation Spec (`< 15 us/tick`, `0` Heap Allocs)

**Placement:** Causal `SO(3)` pre-filter sitting between IMU world-aligned bone orientations `R_meas[0..8]` (plus `a_world[0..8]`, `p_c7`, `u_dict[0..9]` from `OnlineStrapSelfID`, `fresh`, `age_ms`, `reset_counter`, `dt`) and downstream `M2c` 3D spine / `setRotationRaw()`. **Strictly zero bone-length mutation.**

### 6.1 Zero-Alloc Pre-Allocated State (Instance Fields Only)
- **Fixed primitive buffers (`0` object allocation per tick, `0` `ArrayDeque` boxing):**
  - `DoubleArray(27)` / `DoubleArray(81)` filter states (`y, v` for 2x Crit2 `14 Hz / 8 Hz`, `y1, v1, y2, v2` for SVF4 `3 Hz`, `Crit2 2.2 Hz` for `om_lf`, `LP1` states for `v_imu`, `dR_hp`, `om_clean`, `p_lying`, `a_lp`, `vy_lp`, `arc14`, `net14`).
  - Fixed circular max ring buffers: `ringT = DoubleArray(9 * 64)`, `ringV = DoubleArray(9 * 64)`, `ringHead = IntArray(9)`, `ringTail = IntArray(9)` (`CAP = 64` covers `300 ms` at `165 Hz` with monotonic deque indices).
  - `lastBadTime = DoubleArray(9)`, `lastResetTime = 0.0`, `cMed = DoubleArray(9)`.
  - Per-node (`9` slots x `3` axes flattened as `slot * 3 + a`): `RTrue` (`DoubleArray(9 * 9)`), `omTrue`, `phiHold`, `phiOsc`, `vOsc`, `phiLp`, `p11`, `p12`, `p22`, `rhoOsc`, `rhoHold`, `wStPrev` (`DoubleArray(27)`), `inDz = BooleanArray(9)`.
  - Pre-allocated Schur workspace: `A = DoubleArray(9 * 9)`, `b = DoubleArray(9 * 3)`, `zMsg = DoubleArray(9 * 3)`, `mMsg = DoubleArray(9 * 9)`, `xSol = DoubleArray(9 * 3)`.

### 6.2 Per-Tick Execution Flow & Timing Budget (`~11.5 us/tick` active, `~2.4 us/tick` clean)
1. **Hygiene & Reset (`~0.1 us`):** On `dt <= 0` or `dt > 0.15` or `rc != prevRc`: reset filter states, set `lastBad[:] = t`, `lastReset = t`; on `rc` jump with `ply < 0.5 && !inDz[k]`, apply `R_true[k] = (R_meas[k] * R_meas_prev[k]^T) * R_true[k]` and cap `rho <= 1.5`. Mute node `k` if `(t - lastReset < 0.250)` or `(t - lastBad[k] <= 0.065)`.
2. **Frontend (`~2.2 us`):** Update `14 Hz` & `8 Hz` Crit2 + leaky `tau_hp` (`0.060 s`, `0.300 s`) + `3 Hz` SVF4 + ring sliding max + 10-edge residuals (`0..9`) + 3-pass branchless L1 star CD (`mode_6t` skips node `1` & edges `0,1`) -> `d_fast, d_med, d_acc`, leaky CUSUM `c_med`, `p_lying`, `g_lie_torso`, `tau_scale_lie`, `u_waist_spin`, trunk-gated `p_jump`, `osc_ratio`, and body-frame `u_axis[9*3]`.
3. **Envelope & Exact Clean Bypass (`~0.2 us` clean / `~1.0 us` active):** Update `rhoOsc`, `rhoHold` (`ALPHA_R = 26.0`, `TAU_ATT = 8 ms`, `TAU_REL_OSC = 160 ms`, `TAU_REL_HOLD = 280 ms`). If `all_clean`: copy `R_meas -> R_true` (`R_est`), set `w = 1.0`, **return immediately (`~2.4 us/tick` clean)**.
4. **1-Pass Tree Schur Solve & DOB-KF Retraction (`~8.1 us` active):**
   - Propagate `R_tp` (coupled `om_true` + `p_jump * osc_ratio * om_lf` on limbs), `phi_osc` (`6.2 Hz, zeta=0.38`), `phi_hold` (`TAU_HOLD_UP = 2.40 s` modulated by `tau_scale_lie`, `calm_hold`, `osc_ratio`, `p_jump`, `85 deg/s` unwind cap), and `2x2` covariance `(p11, p12, p22)` with `w_st_prev` Student-t precision.
   - Populate `A[k], b[k]` (`3x3` SPD), add `edge_w_eff[c]` along `TREE_PAR_9T/6T`, sweep leaf-to-root via unrolled 3x3 Cholesky (`_solve_spd3_vec_and_mat`), back-substitute root-to-leaf.
   - Apply `C^1` velocity smoothing (`tau_v = 14 ms`), retract `R_new = Exp(om_upd * dt) * R_true`, apply `osc_bleed`, split `phi_tot` between `phi_osc` and `phi_hold`, update `2x2` covariances and `w_st_next`.
   - For `mode_6t`: `R_est[1] = slerpSO3(R_est[2], R_est[0], 0.30)`.
