# 03. Silent Multi-Hypothesis Shadow Observer (Channels A/B/C), Detachable Architecture & Next-Step Prototype Spec

This report documents the Silent Multi-Hypothesis Shadow Observer investigation across **Channel A** (weak sub-threshold joint acceleration -> `NO-GO`), **Channel B** (motionless `blk5` Student-t `df = 4` 3-way `{H1, H0, H_wrong}` CUSUM -> **`GO` Prototype**), and **Channel C** (post-bout cross-bout validation -> `NO-GO` standalone). It also provides the direct architectural answer to Nikki's **detachable-module design** and the concrete **Phase-Next Closed-Loop Prototype & Synthetic Higher-Drift + Thermal-Curve Stress Test Plan**.

> **Epistemic Honesty Notice:** All Channel A, B, and C metrics below come from **offline causal trace/replay reconstructions** on the `13` canonical-proportion `bf8715616` captures (`22,356.8 s` / `6.21 hr`; `8` Nikki `ICM-45686`, `3` `user1` `BNO085`, `2` `user2` `BNO085`). Channel B has **NOT** yet been compiled or run in closed-loop Kotlin `SlimeVR-Server` on the `42/42` Spark Normal + `Eq0` gate, and several key sub-strata (`n = 10` VQF-lock episodes, `n = 6` eligible genuine drifters, `46/316` `M3_3D_LOOSE` sits) have modest sample counts. Closed-loop verification and higher-drift stress testing (Section 5) are mandatory before any merge decision.

---

## 1. Channel A: Weak Sub-Threshold `3.0 Hz SVF4` Joint Acceleration (`NO-GO`, Tier 4)

Channel A tested Nikki's Exchange-3 hypothesis: during a `PAUSED_POSTURE` / HOLD bout (e.g., sitting, lying, or kneeling), run a silent non-invasive observer accumulating `200 Hz` `3.0 Hz SVF4` joint-center acceleration residuals across `H0 = 0 dpm`, `H1 = previously learned drift`, and an opposite-sign decoy `H_wrong = -r_1` across `1,071` HOLD gaps (`>= 15 s`: `140` with `|drift| >= 3 deg`, `62` with `>= 5 deg`, `295` `user1+user2`).

### 1.1 Bimodal Signal-vs-Clutter Physics Budget
Trace parity (`13/13` `max |dt| = 0.000000 s`, `max |d_app| <= 0.000004 deg`), `8/8` edge sign parity (`0.48..1.32 deg` on `023041` walks), and warm `uChHat` (`z == 0` `< 0.3%`) were verified before scoring. Per-second horizontal `SVF4` acceleration splits sharply into dead-quiet frames vs brief fidget/kneel bursts:

| Regime (`Gaps`, `Total s`) | Whole `a_rms / r0_rms` (`m/s^2`) | Per-Sec `a_rms` `p25 / p50 / p75 / p95` | Time Share `<0.15 / 0.15-0.40 / >=0.40` | Clean-Nbr `Delta_J` Share `<0.15 / 0.15-0.40 / >=0.40` |
|---|---|---|---|---|
| Active Walk Baseline (`a >= 0.45`) | `1.010 / 0.355` (`r0/a = 0.351`) | `Delta_r_sig(5 deg) = 0.0881` (`SNR_amp = 0.248`) | `-` | `-` |
| `023041` Kneels (`19`, `3,600 s`) | `0.465 / 0.134` | `0.080 / 0.190 / 0.421 / 0.941` | `39% / 35% / 26%` | `+2.9% / +22.9% / +74.1%` |
| `031027` Sits (`76`, `18,960 s`) | `0.399 / 0.121` | `0.005 / 0.017 / 0.076 / 0.615` | `83% / 9% / 9%` | `+0.8% / +3.4% / +93.3%` |
| `230708` Sits (`244`, `40,588 s`) | `0.393 / 0.114` | `0.012 / 0.046 / 0.135 / 0.695` | `78% / 14% / 8%` | `+0.4% / +15.0% / +41.1%` |
| `065729` Lying (`66`, `14,346 s`) | `0.303 / 0.109` | `0.015 / 0.045 / 0.138 / 0.735` | `80% / 9% / 11%` | `+1.9% / -2.4% / +38.8%` |

`78-83%` of sitting/lying seconds sit at `p50 a_rms = 0.017..0.046 m/s^2` (`r0/a >= 1.0`) and contribute `< 2%` of `Delta_J`; **`+38.8%..+93.3%`** of all heading information lives in the `8-26%` of seconds with `>= 0.40 m/s^2` fidget/kneel bursts dropped by `!upright` / `PAUSED_POSTURE`.

### 1.2 Oracle Discriminability & Three-Mechanism Decoy Poisoning Breakdown

Bandwidth-calibrated `LLR` uses `N_indep = N_200Hz / 50` (`4` independent 2D samples/s per edge).

| Stratum / Mode (`N`) | Argmin `H_TRUE / H0 / Decoy` | `LLR > 1` `H_TRUE / Decoy` | `LLR > 5` `H_TRUE / Decoy` |
|---|---:|---:|---:|
| `ALL_13` (`1,071`) Live-Nbr Cauchy | `55.7% / 15.0% / 29.2%` | `26.5% / 9.0%` | `12.1% / 2.7%` |
| `ALL_13` (`1,071`) Clean-Nbr+EZ Cauchy | `61.4% / 15.5% / 23.1%` | `27.8% / 2.8%` | `14.8% / 0.4%` |
| `|drift| >= 3 deg` (`140`) Live-Nbr Cauchy | `53.6% / 36.4% / 10.0%` | `50.7% / 10.0%` | `45.0% / 8.6%` |
| `|drift| >= 3 deg` (`140`) Clean-Nbr Cauchy | `75.0% / 17.9% / 7.1%` | `73.6% / 7.1%` | `67.9% / 5.7%` |
| `|drift| >= 3 deg` (`140`) Clean-Nbr+EZ Cauchy | `76.4% / 21.4% / 2.1%` | `75.0% / 1.4%` | `65.7% / 0.7%` |
| `|drift| >= 5 deg` (`62`) Live-Nbr Cauchy | `50.0% / 41.9% / 8.1%` | `48.4% / 8.1%` | `46.8% / 8.1%` |
| `|drift| >= 5 deg` (`62`) Clean-Nbr+EZ Cauchy | `74.2% / 25.8% / 0.0%` | `74.2% / 0.0%` | `71.0% / 0.0%` |
| Friends `u1+u2` (`295`) Live-Nbr Cauchy | `49.8% / 8.8% / 41.4%` | `18.6% / 9.2%` | `6.1% / 1.7%` |
| **`CHEST |drift| >= 3 deg` (`20`) `HMD<->CH` Live-C** | **`85.0% / 15.0% / 0.0% (0/20)`** | **`75.0% / 0.0%`** | `-` |
| `CHEST |drift| >= 3 deg` (`19`) Body-Only `E1,E8` Live-C | `57.9% / 26.3% / 15.8%` | `52.6% / 10.5%` | `-` |

Three physical mechanisms poison single-slot Channel A (`93%` of Live-Nbr decoys are Mechanisms 1 + 2):
1. **Co-drifting live neighbors (`8/14 = 57.1%` of `|drift| >= 3 deg` Live-Nbr decoys):** On `023041 HIP` Kneel #1 (`1955..2265 s`, `-9.91 deg`), `WAIST` co-drifted `-8.70 deg`; tight `e0` (`r0 = 0.066` vs `0.135-0.158 m/s^2`, `LLR_L = -186.4`) overwhelmed all other incident edges and forced single-slot Live-Nbr Cauchy to reject true `-9.91 deg` `HIP` drift at `LLR = -42.95` (vs Clean-Nbr `+172.60`) and reject `WAIST` at `-17.15` (vs Clean `+123.2`).
2. **Pre-existing gap-entry offset `e0` (`5/14 = 35.7%`):** Joint accel observes *total* angle `e0 + drift(t)`, not incremental rate; same-sign entry errors (`+5.5..+14.7 deg` on `230708 R_TH`, `065729 L_SH`, `user2 HIP/R_TH`) invert rate preference until `Clean-Nbr+EZ` zeroes `e0` (`0.0%` decoy on `|drift| >= 5 deg`).
3. **Chair/bed `HIP <-> TH` cushion squish (`29.2%-40.0%` decoy `LLR > 1` even with Clean Neighbors):** On `230708` Sit `HIP <-> TH` hits `33.3%` decoy (`29.2%` `LLR > 1`), and `065729` Lying hits `40.0%` decoy (`40.0%` `LLR > 1`), because cushions/beds deform thigh/hip straps independently of gyro drift.

### 1.3 Closed-Loop Gating Collapse & The `HMD <-> CHEST` Bright Spot
- Gating `M2_KDE_VARBW_L2` with Live-Nbr Cauchy `LLR > 1.0` slashed its already tiny gain `7x` (`-0.093 -> -0.014 deg` on `H0` MAE `3.775`), rejecting true `230708 L_TH` (`-8.26 deg` win rejected at `LLR = -552.4` vs Clean `+78.2`) and `023041 WAIST` (`-3.60 deg` win rejected at `-17.2`) while **approving** wrong-sign `031027 WAIST` (`+2.25 deg` FP at `LLR = +40.1` vs Clean `-123.1`). Multi-hypothesis banks (`m in {-1, 0, +0.5, +1.0, +1.5}`) collapsed bimodally to endpoints (`32-41%` on `-1.0`, `36-38%` on `+1.5`, only `6-9%` on `+1.0`).
- **Sole Bright Spot Retained for Future Research:** `HMD <-> CHEST` (`85.0%` `H_TRUE`, **`0.0%` (`0/20`) decoy** on `|drift| >= 3 deg`; `1.2%` decoy `LLR > 1` across all `169` `CHEST` gaps) is anchored to the zero-drift optical HMD and unaffected by chair cushion squish. Any future revisit must be a **joint HMD-anchored multi-slot `S^1` `>= 0.40 m/s^2` burst graph** solving total heading directly (excluding `HIP <-> TH` cushion squish), never a single-slot slope test.

---

## 2. Channel B: Motionless `blk5` Student-t (`df = 4`) 3-Way Shadow Observer (`GO` Prototype)

Channel B tests the exact opposite question: during motionless sitting/lying (`wxz_rms <= 1.2 dps`, `wy_rms <= 0.9 dps`), use the direct `5 s` breath-cycle gyro rate `y_b` (`blk5`) to continuously verify whether a predicted drift rate `r_1` (`H1`) is actually happening right now against `H0 = 0 dpm` (VQF rest-bias lock) and `H_wrong = -r_1` (posture/sign flip).

### 2.1 Empirical `5 s` `blk5` Noise & `3x-5x` Leg-vs-Torso Asymmetry (`13` Captures)

| Slot Group | `cand5` `MAD_zero` (dpm) | `live_blk5` `MAD_diff` | `std_diff` | `MAD_zero` | `p90 |e|` | Calibrated `sigma_b` |
|---|---:|---:|---:|---:|---:|---:|
| `HIP / WAIST` | `1.83 / 1.77` | `1.38 / 2.09` | `2.90 / 3.10` | `1.76 / 2.38` | `5.74 / 6.45` | **`2.0 dpm`** |
| `CHEST` | `1.05` | `3.41` | `4.24` | `4.12` | `8.56` | **`2.0 dpm`** |
| `L_TH / R_TH` | `0.33 / 0.58` | `0.76 / 0.75` | `2.31 / 2.48` | `0.45 / 0.74` | `3.28 / 2.53` | **`1.0 dpm`** |
| `L_SH / R_SH` | `0.75 / 0.81` | `1.29 / 1.00` | `3.27 / 2.59` | `0.93 / 0.87` | `4.45 / 3.52` | **`1.0 dpm`** |

Legs are `3-5x` quieter than torso (`CHEST` suffers `0.25 Hz` breathing leakage through the `5 s` boxcar), and all slots are heavy-tailed (`std ~ 2x MAD`), mandating a **Student-t (`df = 4`)** log-likelihood rather than Gaussian LLR so isolated breath/fidget outliers never trip false kills.

### 2.2 Exact Student-t (`df = 4`) 3-Way CUSUM Equations & Strict Polarity Law

On each motionless `5 s` block `b` with measured rate `y_b` and candidate rate `r_1`, the Student-t (`df = 4`) log-likelihood (up to an additive constant that cancels identically in log-likelihood ratios) is:
```text
ll(y_b; mu, sigma_b) = -((df + 1) / 2) * ln(1 + ((y_b - mu) / sigma_b)^2 / df)
                     = -2.5 * ln(1 + 0.25 * ((y_b - mu) / sigma_b)^2)

ll_1     = ll(y_b; +r_1, sigma_b)    // H1: predicted drift active
ll_0     = ll(y_b;  0.0, sigma_b)    // H0: VQF rest-bias lock / zero drift
ll_wrong = ll(y_b; -r_1, sigma_b)    // H_wrong: posture / sign flip

S_kill   = max(0.0, S_kill + max(ll_0, ll_wrong) - ll_1)
S_H1     = max(0.0, S_H1   + ll_1 - max(ll_0, ll_wrong))
```
Cost: `~15` scalar FP64 ops per `5 s` block, `0 B` heap allocation.

Testing both polarities across `316` seated/lying bouts (`66,390` slot-s) proved a **strict polarity law**:

1. **Shipping `BASE_LIVE` (`SeatedLyingDriftEstimator` prior) MUST use `Start-ON -> Kill-on-H0/H_wrong` (`LIVE+K2_3W`, kill `S_kill >= 2.0`, re-enable `S_H1 >= 3.0`):**
   - **VQF-lock kills (`n = 10` episodes):** `LIVE+K2_3W` catches **`4/10`** at **`63.0 s` median / `118.5 s` p90** (`57x` faster than `TAU_FORGET_S = 3600 s`; 2-way `K2` catches `3/10` at `87.0 s`). Specific kills: `031027 L_TH rc=0` (`+0.54` vs `+0.04 dpm`, `7.39 -> 5.78 deg`, killed in `132 s`), `230708 L_SH rc=2` (`+1.85` vs `+0.28 dpm`, `3.51 -> 3.03 deg`, killed in `87 s`; `L_TH` in `11 s`, `R_SH` in `39 s`). The `6/10` missed episodes had tiny `|sd_est| = 0.12..0.22 dpm` below `1-2 dpm` block noise.
   - **Sign-flip kills:** Catches `232252 R_SH rc=0` (`+0.59` vs `-3.15 dpm`) in **`29 s`** (2-way `K2` missed it completely!) and `230708 L_SH rc=2` (`+0.73` vs `-2.61 dpm`) in **`43 s`** (vs `73 s` for 2-way `K2`).
   - **Zero false kills on genuine drifters (`n = 6` eligible bouts with `blk5 >= 4`):** `K2` / `K3` / `K2_3W` = **`0/6 (0.0%)`** false rejections (`232252 WAIST` untouched at `4.71 / 7.94 deg`). By contrast, `CONFIRM_FIRST` falsely kills **`4/6 (66.7%)`** and `BAYES3` attenuates `3/6 (50.0%)`. **Never use Confirm-First on shipping `BASE_LIVE`.**
2. **Anchor-to-Anchor Carry-In (`M3_3D_LOOSE`, `SNR >= 1.2`, no `LOAO`) MUST use `Confirm-First` (`M3LO+CNF`, unlock `S_H1 >= 2.0`, 3-way revoke `S_kill >= 2.5`):**
   - Across `46` `M3_3D_LOOSE`-active sits (`8,878` slot-s out of `316` bouts):

| Variant (`46` `M3`-Active Sits, `8,878` slot-s) | `W_MAE` (deg) | `U_MAE` (deg) | `FPR > 1 deg` | `MaxR vs HOLD` (deg) | Behavior on Key Bouts |
|---|---:|---:|---:|---:|---|
| `BASE_HOLD` | `5.807` | `4.091` | `0.0%` | `+0.000` | Baseline hold |
| `BASE_LIVE` | `5.115` | `4.032` | `0.0%` | `+0.459` | Misses `230708 L_TH rc=4` (`10.39 deg`, shrinkage kept `sd_est ~ 0`) |
| `M3LO_UNGATED` | `9.008` | `4.357` | `17.4%` | `+17.802` | Wrecks `031027 R_SH` (`8.62 -> 26.42`), `065729 L_SH` (`1.57 -> 11.21`) |
| `M3LO_K3W` (start ON) | `4.072` | `3.701` | `10.9%` | `+2.488` | Leaks before kill triggers |
| `M3LO_BAY` (3-state HMM) | `3.841` | `3.681` | `4.3%` | `+1.301` | Soft early pull leaks `> 1 deg` |
| **`M3LO+CNF` (Confirm-First + 3-way revoke)** | **`4.273`** | **`3.859`** | **`0.0%`** | **`+0.485`** (`+0.348` all `316`) | Rescues `230708 L_TH rc=4` (`10.39 -> 3.89`, `-6.50 deg`), `031027 R_SH` (`5.48 -> 4.65`), blocks `031027 WAIST` (`0.00`) |

### 2.3 Combined Multi-Clip Seated Table (`316` Bouts, `66,390` Slot-s, Offline Reconstruction)

| Subset (`N_bouts`, `Slot-s`) | `BASE_HOLD` | `BASE_LIVE` | `LIVE+K2_3W` | `M3LO+CNF` | `LIVE+K2_3W+M3CNF` |
|---|---:|---:|---:|---:|---:|
| `ALL_13` (`316`, `66,390 s`) `W_MAE / p90` | `4.856 / 8.258` | `4.835 / 8.035` | `4.795 / 8.035` | `4.678 / 7.979` | **`4.693 / 7.888`** |
| `NIKKI_8` (`238`, `62,160 s`) `W_MAE / p90` | `4.851 / 7.451` | `4.829 / 7.196` | `4.785 / 6.961` | `4.660 / 6.988` | **`4.676 / 6.859`** |
| `031027` (`21`, `14,770 s`) | `7.035` | `6.936` | `6.747` | `6.567` | `6.601` |
| `230708` (`98`, `29,092 s`) | `5.531` | `5.567` | `5.578` | `5.348` | `5.407` |
| `232252` (`21`, `1,680 s`) | `2.335` | `1.912` | `1.908` | `2.335` | `1.908` |
| `065729 / 134932 / 023041 / 231106` | `1.91/2.84/2.30/1.04` | `1.88/2.81/2.30/1.17` | exact `LIVE` | neutral `HOLD` | exact `LIVE` |
| `user1_*` (`30`, `1,476 s`) / `user2_*` (`48`, `2,754 s`) | `3.719 / 5.587` | `3.719 / 5.587` | `3.719 / 5.587` | `3.719 / 5.587` | `3.719 / 5.587` (`0.000` delta) |

### 2.4 Explicit Channel B Caveats (Must Be Checked in Closed-Loop Prototype)
1. **Offline-only reconstruction:** Not yet implemented in live Kotlin `SlimeVR-Server` or verified on `42/42` Spark Normal + `Eq0`.
2. **Modest sample counts in sub-strata:** `n = 10` VQF-lock episodes (`4/10` caught; `6/10` had `|sd_est| <= 0.22 dpm`), `n = 6` eligible genuine drifters (`blk5 >= 4`), and `46/316` `M3_3D_LOOSE`-active sits.
3. **Hard stillness boundary:** Strictly requires motionless `blk5` (`wxz <= 1.2`, `wy <= 0.9 dps`). Zero effect on active kneels (`023041`: `27` `blk5`), dancing (`062454`: `0`), or fidgety `BNO085` clips (`user1`: `2-9` `blk5`; `user2`: `2-4` `blk5`).

---

## 3. Channel C: Post-Bout Cross-Bout Shadow Validation (`NO-GO` Standalone)

Evaluated across `659` strictly causal unobservable bouts (`>= 15 s`, same `rc`, no pause), requiring silent Bout #1 confirmation (`|realized| >= 2.0 deg`, same sign, `|pred - realized| < 0.75 * |realized|`, `revoke_on_miss = True`):
- **Safety filter works on tight priors:** Cuts `M3_3D_SNR20` `FPR > 1 deg` from `8.3%` (`MaxR +1.64`, `user1 +1.64` FP) to **`0.0%` (`MaxR +0.03`, `0/74` Friends)** and generalizes to `232252` (`8/554` on `OTHER_12`, `2.31 -> 1.68`, `MaxR -0.28`).
- **Two Fatal Standalone Walls:**
  1. *Coverage collapse:* Activates `0/480` on `11/13` clips (`0/26` `user1`, `0/48` `user2`), leaves All-Gap MAE flat (`1.88 == 1.88 LIVE`), and on `023041` Kneel #1 -> #2 forfeits `WAIST`'s Kneel #1 `-3.6 deg` win while blocking `HIP` Kneel #2 (`M3_SNR20` OFF on K1).
  2. *Posture/VQF shift between Bout #1 and Bout #2:* Looser priors still fail *after* passing Bout #1 (`031027 WAIST` sign flip `pred +4.82` vs `true -1.21` -> `+2.29 deg`; `231106 HIP/WAIST` rate collapse `pred +17.6/+18.9` vs `true +2.8/+3.6` -> `+6.05..+7.24 deg`).
- **Verdict:** `NO-GO` standalone; retain strictly as an optional safety filter if parked `M4` is ever activated for `3-10 dpm` cold / `BMI270` IMUs.

---

## 4. Direct Architectural Answer: Detachable-Module Design

Nikki asked whether a gyroscopic bias observer can be architected as a **cleanly detachable external module** that sits alongside SHARK's base tracking stack without entangling core heading state. Based on every verified bug and closed-loop causality rule (`CHECKLIST.md` L1.6, L1.11, L2.3, L4.3), the architectural answer is a sharp split:

### 4.1 YES on a Strictly Detachable Output Boundary (`delta_obs[slot]`)
- **Isolated additive offset state:** The observer owns its own per-slot integrated offset `delta_obs[slot]` (kept strictly separate from `BodyHeading`, `BackgroundReferenceEstimator`, and `SeatedLyingDriftEstimator`'s base RLS state).
- **Bounded smooth unwind / detach:** When the observer is disabled by the user, revoked by Channel B `S_kill >= h`, or superseded by a fresh active `DIRECT` solve / reset, `delta_obs[slot]` either hands off cleanly at the reset boundary (zeroing `delta_obs` on `FULL` / `YAW` / `MOUNTING(true)` reset) or unwinds smoothly back to `0.0 deg` at a bounded rate (`<= 0.50 dps`, or holds cleanly during `PAUSED_POSTURE` and unwinds only on active motion / explicit detach) so **turning the module OFF restores bit-identical base SHARK behavior with zero poisoned state**.
- **Zero-allocation & zero-arena footprint:** Fixed primitive arrays (`<= 1 KiB`, `0 B/tick` allocation, `0 B` `BgRef` arena growth), disabled bypass `< 0.05 us/tick`.

### 4.2 NO on Feeding Final Displayed Rate-Limited Yaw -> Strictly Pre-Correction / Un-Rate-Limited Physical Inputs ONLY
Feeding final displayed `appliedYawDeg` into an external bias observer is **physically invalid** for three verified reasons:
1. **Conflates actuator lag with sensor drift:** As `023041 [2266..2287 s]` proved, `appliedYawDeg` embeds `0.50 dps` slewing limits, `displayGlance` freezes, and `-3.47 deg` unfinished pre-hold backlogs - none of which are IMU gyro drift.
2. **Closed-loop self-feedback (`CHECKLIST.md` L1.6, L1.11):** Any offset `delta_obs` injected into displayed yaw would feed straight back into the observer's next slope estimate unless strictly decoupled.
3. **Gauge & tilt blindness:** Displayed 1D yaw loses `om_yaw_comp` (`yc`) provenance, `bg_obs == 2` (`DIRECT`) vs `obs == 1` (`BRIDGED`) distinction, per-slot `strap_w`, and 3D chip-frame gravity `g_pcb(t)`.

**Exact Clean Input Contract for Any Detachable Observer Module:**
- **Raw / Pre-Correction Physical Streams:** Staggered `5 s` `blk5` gyro rates (`wyBlkMean`, `wxzRms`, `wySubRmsDps`, `slotFreshThisTick`), raw chip-frame gravity `g_pcb(t)`, and angular speed `omega_rms`.
- **Un-Rate-Limited Estimator Outputs (Gauge-Aligned):** Fresh `BackgroundReferenceEstimator` `bg_obs == 2` (`OBS_OBSERVED` direct `bg_psi` already in `+yc` gauge, `bg_sigma`, `bg_win_end_s`, `bg_new_solve`), fresh `Svf4FastObserver` `wrap(svf_obs + yc)` (`svf_new`), per-slot `strap_w` (never `bg_strap_clean_mask` bit 8), and reset/pause epochs (`rc`, `pausedForCalibration`).
- **Strictly Forbidden Inputs:** Final rate-limited `appliedYawDeg`, `displayGlance`-frozen targets, `OBS_BRIDGED` (`bg_obs == 1`) interpolations, or post-BgRef yaw fed back into causal `SeatedLyingDriftEstimator` / `OnlineMountingEstimator`.

---

## 5. Phase-Next Closed-Loop Prototype & Synthetic Higher-Drift + Thermal-Curve Stress Test Plan

Because warm calibrated `ICM-45686` sits at Wall Type A (`11-14 dB`), verifying whether Channel B (`LIVE+K2_3W` + optional detachable `M3LO+CNF`) and parked `M4` truly rescue higher-drift consumer hardware requires a **closed-loop Kotlin prototype** tested across **both** real captures AND a synthetic higher-drift + thermal-curve torture suite.

### 5.1 Phased Implementation Order (Isolated Working Clone First)
1. **Stage 1 (Core Channel B VQF-Lock & Sign-Flip Killer):** Add the `0 B`-alloc 3-way Student-t (`df = 4`) CUSUM (`LIVE+K2_3W`, `sigma_b = 2.0` torso / `1.0` legs, `h_kill = 2.0`, `h_reenable = 3.0`) directly inside `SeatedLyingDriftEstimator.kt`'s staggered `5 s` `blk5` update (`~15` scalar FP64 ops/block).
2. **Stage 2 (Optional Detachable `M3LO+CNF` Carry-In):** Implement behind a strictly detachable `delta_obs[slot]` boundary fed solely by the Section 4.2 pre-correction/un-rate-limited contract (`M3_3D_PCB` `Cov_null` prior carried into motionless sits under `Confirm-First` `S_H1 >= 2.0`, 3-way revoke `S_kill >= 2.5`, bounded unwind/detach on reset or disable).

### 5.2 Synthetic Higher-Drift + Thermal-Curve Stress Matrix (Requested by Nikki)
Inject synthetic chip-frame gyro bias `b_inj_pcb(t)` directly into the raw IMU orientation/gyro stream *prior* to replay (never by fudging output curves), preserving exact 3D `g_pcb(t)^T b_inj_pcb(t)` posture projection across real `nikki` (`023041`, `031027`, `230708`, `232252`, `065729`, `134932`) and `user1`/`user2` `BNO085` captures:

| Stress Family | Injected Physical Profile | What It Proves | Pass / Acceptance Gate |
|---|---|---|---|
| **S1. Clean Warm `ICM-45686` Zero-Harm Control** | `b_inj = 0` across full `42/42` Spark Normal + `Eq0` corpus | Zero regression on already-calibrated low-drift hardware | `0` unaccepted KPI regressions (`+-1 deg` bar), `0` false kills on `232252 WAIST`, `0.000000 mm` stretch, `< 30 us/tick` soak |
| **S2. Constant Higher-Drift Steps (Cold / `BMI270` Proxy)** | `b_inj in {+2, +3, +5, +10 dpm}` and negative mirrors on torso (`HIP`/`WAIST`/`CHEST`) & legs (`TH`/`SH`) | Tests Wall Type A SNR lift (`+6..+16 dB` above `1-2 dpm` `blk5` floor) | Monotonic seated/lying MAE cut `>= 50-75%` at `5-10 dpm`, fast Confirm-First lock (`< 30-60 s` legs, `< 90 s` torso), `0` sign-flip blowups |
| **S3. Gently Curved Thermal Warmup Ramps** | `b_inj(t) = b_inf + (b_0 - b_inf) * exp(-t / tau_th)` (`b_0 = 6..10 dpm -> b_inf = 1 dpm`, `tau_th in {5, 10, 20 min}`) | Tests tracking of realistic cold-boot die warmup without over-shooting once warm | Smoothly tracks decay without lagging into opposite-sign overshoot after `2 * tau_th` (`MaxR <= 1.0 deg` vs `BASE_LIVE`) |
| **S4. Mid-Sit VQF Rest-Bias Lock-On & RTN Popcorn Steps** | Step drop `b_inj: +3/+5 dpm -> 0 dpm` mid-sit (VQF lock-on) and step flip `+3 -> -3 dpm` (RTN step) | Tests Channel B 3-way `{H1, H0, H_wrong}` kill latency in closed loop | VQF lock killed in `<= 45-90 s` legs / `<= 120 s` torso; sign flip killed in `<= 30-45 s`; `delta_obs` detaches cleanly with `0` runaway |
| **S5. 3D Posture Tilts (`Stand -> Recline -> Supine/Side-Lie`)** | Known 3D `b_inj_pcb = [bx, by, bz]` across `065729` / `231106` / `072652` reclines and rolls | Verifies `Cov_null` orthogonal-axis protection when `g_pcb` tilts `90-168 deg` | `0.0 deg` fabricated pull on unexcited horizontal PCB axes prior to lying; clean sign adaptation once `blk5` observes the new axis |
| **S6. Multi-Hardware `BNO085` + Wireless Drop / Noise Torture** | Real `user1`/`user2` `BNO085` + `50-100 Hz` packet-drop / noise torture on Nikki sits | Confirms wireless gap resilience and zero false triggers on fidgety `BNO085` | `0` false pulls (`<= 0.5 deg`) on active `BNO085`; clean `blk5` admission under `1-2%` drops; `0` NaN, `0 B/tick` alloc |

**Closed-Loop Verification Guardrails (ChatGPT `AUDIT.md` + `CHECKLIST.md`):** Every stress run must enforce matched canonical `ref_v4_3` proportions, report both **change-error** and **final-error**, check `023041`-excluded sensitivity, verify clean `delta_obs` detach parity (`disabled == bit-exact baseline`), and pass independent `Model: "pro"` architectural PR review before any merge.
