# 02. Recurring-Slope Forecasting, Smooth Variable-Bandwidth KDE, Radar CFAR Operating Curve & Physical Oracle Decomposition

This report consolidates the complete `bf8715616` canonical-proportion recurring-slope benchmark (`13 x 3 = 39` causal Spark traces), comparing simple 2-point baselines, Theil-Sen, WLS, unweighted histograms, Nikki's smooth variable-bandwidth uncertainty-propagated KDE + 2nd-level `LOAO` confidence, and 3D PCB bias models (`Cov_null = P - invPrior * P^2`) across the full `6 -> 20 dB` Radar CFAR operating curve. It also documents the 3-wall physical Oracle decomposition, `023041` Kneel #2 & `[2122..2287 s]` starvation forensics, synchronized cross-tracker stagger confirmation, the old `track3` `V3` Simpson's paradox post-mortem, and the exact parked `M4` specification for higher-drift (`3-10 dpm`) cold / `BMI270` IMUs.

---

## 1. Canonical Dataset, Gauge Parity & Cold-Strap Hygiene (`bf8715616`)

### 1.1 Corpus & Replay Modes (`Verified Facts`)
- **Build & Ground Truth:** `SlimeVR-Server alpha/v2 @ bf8715616` (`dist/slimevr.jar` SHA-256 `2ca73888574fb0693733f8f45ed83a8a647da5b3c391260fa7334673373093f7`, bit-identical Windows == DGX Spark, `0.0001 deg` cross-host parity), invoking live 4-arg `stepHeading(..., lyingRes)` with lying arms ON. Offline reference: `ref_v4_3` (`ref_algo_hash = 224af55e7e3f`) with all `21` canonical `bone_offsets` injected across `13/13` captures (`--require-seed-proportions`, closing the legacy `9fe70225f` harness omission).
- **Corpus (`13` captures x `3` modes = `39` causal `1 Hz` trace bundles, `22,356.8 s` / `6.21 hr`, `0` NaNs):**
  - `8` Nikki `9T` `ICM-45686` (`19,368.5 s` / `5.38 hr`): `230708` (`6825 s`), `031027` (`2978 s`), `023041` (`2679 s`), `065729` (`2227 s`), `134932` (`1403 s`), `062454` (`1291 s`), `232252` (`1208 s`), `231106` (`758 s`).
  - `3` `user1` `6T` `BNO085` (`1,647.0 s`): `060210_01` (`600 s`), `060210_02` (`600 s`), `060210_03` (`447 s`).
  - `2` `user2` `6T+2FT` `BNO085` (`1,341.2 s`): `000218` (`549 s`), `001549` (`792 s`).
- **Three Replay Modes:** `eq0_live` (`SeatedDrift` ON, warm straps, lying arms ON), `eq0_hold` (`-Dprobe.seated=false`), and `eq0_cold` (`-Dprobe.coldStraps=true`, unseeded cold straps, `SeatedDrift` ON).

### 1.2 Exact Gauge, Latched-Flag & Cold-Strap Contracts (`Verified Facts`)
- **Sign Convention:** `err_deg = wrapDeg(applied_yaw - ref_yaw_deg)` (matching `tools/continuous_curve_eval.py:1031`), where `applied_yaw` includes latched `yc` (`om_yaw_comp`). Pure-New-Drift MAE is `|pred_delta - (ref(t) - ref(t_entry))|`.
- **Exact `yc` Gauge Parity (rows with `|yc| > 3 deg`):**
  - `bg_psi` is **already** in applied (`+yc`) gauge: `med |bg_psi - ref| = 1.04 deg` vs `5.27 deg` if `+yc` is erroneously added (`n = 5,586`; Nikki `1.03..1.74 deg`, Friends `0.80..0.96` vs `4.86..6.29 deg`).
  - `svf_obs` is in internal (`-yc`) gauge and **requires** `wrap(svf_obs + yc)`: `med |svf_obs - ref| = 6.04 deg` raw vs `1.41 deg` with `+yc` (`n = 14,025`; Nikki `3.64..9.17 -> 1.24..2.03 deg`, Friends `4.94..6.01 -> 0.89..1.63 deg`).
- **Direct Anchor Admission & Thinning:** `BackgroundReferenceEstimator.kt:20-22` encodes `0 = OBS_UNOBSERVABLE`, `1 = OBS_BRIDGED`, `2 = OBS_OBSERVED` (`DIRECT`). Admitting `bg_obs == 2`, `bg_new_solve == 1`, `bg_win_end_s <= t_entry`, `bg_tpub <= t_entry`, and per-slot `strap_w >= 0.9` matches `ref_v4_3(bg_win_end_s)` to `1.244 deg` MAE. Because `svf_acc` and `bg_obs` stay latched between updates (e.g., `031027` froze `svf_upd = 204` for `29 min` while `svf_acc == 1`), anchors must gate on fresh update flags (`bg_new_solve == 1` / `svf_new == 1`), thin at `>= 20-30 s`, and flush completely on every `rc` transition.
- **Cold-Strap (`eq0_cold`) OTPE Convergence Leakage (`7` active cold-convergence clips: `134932`, `231106`, all `5` Friends):**
  - Unguarded converging strap anchors (`n = 429` pairs) fabricate `1.32 / 5.79 dpm` (med/p90) fake slopes (`1.01 / 4.64 dpm` error vs ref; `33.3%` wrong-sign on `HIP`, `38.7%` on `L_SH`), causing false `M3_3D_PCB` pulls on `R_TH` (`+4.28 deg`) and `R_SH` (`+5.36 / +5.60 deg`).
  - Gating per-slot on `strap_w >= 0.9` (or `strap_w >= 0.9 && me >= 12.0`, trimming `-22.3%` / `-31.2%` of cold anchors) eliminates `100%` of OTPE convergence leakage on `M3_3D_PCB` and `VARBW_GATED`: **`0.0%` false pulls (`0.00 deg` max harm) across all 7 slots** (`3.38 == 3.38 deg` `BASE_HOLD`). Residual harm in ungated `P2` (`3.76`, `+12.90 deg`) and `VARBW_RAW` (`3.65`, `+17.10 deg`) comes from non-persistent `BNO085` drift, not OTPE.

---

## 2. Complete Estimator Comparison (Simple 2-Point vs Theil-Sen vs WLS vs Smooth KDE vs 3D PCB)

### 2.1 Nikki `ICM-45686` (`8` Captures, `776` Unobservable Bouts `>= 15 s`, `108,193` Gap Slot-s)

| Method | All MAE (deg) | Gap MAE (deg) | Gap p90 (deg) | Exit MAE (deg) | `> 10 deg` | Post-Gap Anc | Pure NewD (deg) | Worse% | Qual Gaps | MaxR (deg) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BASE_HOLD` (`SeatedDrift` OFF) | `3.28` | `3.65` | `8.81` | `2.46` | `7.8%` | `2.02` | `1.90` | `0.0%` | `0.0%` | `0.00` |
| `BASE_LIVE` (`bf8715616` `SeatedDrift` ON) | `3.26` | `3.62` | `8.17` | `2.46` | `7.4%` | `2.01` | `1.95` | `41.2%` | `16.6%` | `3.84` |
| `FINISH_PREHOLD` (zero slope, slew backlog) | `3.39` | `3.78` | `8.87` | `2.63` | `8.0%` | `2.19` | `2.13` | `60.1%` | `31.8%` | `7.42` |
| `P2_OLDEST_NEWEST` (`600 s`, `dt >= 60 s`) | `3.54` | `3.96` | `9.68` | `2.91` | `9.4%` | `2.57` | `2.75` | `52.5%` | `51.7%` | `13.20` |
| `P2_OLDEST_NEWEST_HALF` (`0.5x`) | `3.17` | `3.51` | `7.74` | `2.54` | `6.0%` | `2.14` | `2.02` | `46.6%` | `51.7%` | `6.17` |
| `P2_LATEST2` (`dt >= 60 s`) | `4.39` | `5.00` | `13.02` | `3.32` | `13.6%` | `2.84` | `3.65` | `57.7%` | `51.7%` | `34.43` |
| `WLS_10M` (indep anchors, `SNR >= 2.0`) | `3.24` | `3.60` | `8.76` | `2.46` | `7.7%` | `2.00` | `1.90` | `33.5%` | `7.5%` | `9.23` |
| `M1_TS_UNW` (Theil-Sen, IQR gate) | `3.24` | `3.60` | `8.33` | `2.54` | `7.6%` | `2.12` | `2.07` | `47.6%` | `20.4%` | `9.81` |
| `M1_TS_FISHER` (Fisher TS + Allan `>= 2.5`) | `3.27` | `3.63` | `8.81` | `2.48` | `7.8%` | `2.04` | `1.89` | `34.7%` | `4.0%` | `3.85` |
| `M2_UNW_HIST` (`+1` `0.5 dpm` bins) | `3.28` | `3.64` | `8.45` | `2.53` | `7.8%` | `2.07` | `2.08` | `48.3%` | `26.4%` | `9.27` |
| `M2_KDE_FISHER_FIX_PR20` (`h = 0.35`, `PR >= 2`) | `3.25` | `3.61` | `8.35` | `2.54` | `7.4%` | `2.10` | `2.12` | `43.8%` | `22.7%` | `9.28` |
| `M2_KDE_CONFT_PR20` (`conf_i * conf_j * dt`) | `3.21` | `3.56` | `8.17` | `2.47` | `7.1%` | `2.03` | `2.07` | `41.5%` | `19.7%` | `9.30` |
| `M2_KDE_VARBW_RAW` (var-BW, `PR >= 1.5`) | `3.27` | `3.64` | `8.67` | `2.57` | `7.7%` | `2.12` | `2.22` | `49.7%` | `43.9%` | `9.21` |
| `M2_KDE_VARBW_CC` (`C_i * C_j`, `PR >= 2`) | `3.31` | `3.68` | `8.98` | `2.48` | `7.8%` | `2.01` | `2.01` | `46.6%` | `11.7%` | `9.24` |
| `M2_KDE_VARBW_L2` (`LOAO` + Disjoint + `Z`) | `3.19` | `3.54` | `8.69` | `2.42` | `7.4%` | `1.98` | `1.83` | `20.5%` | `4.4%` | `2.25` |
| `M2_KDE_VARBW_L2_HALF` (`0.5x L2`) | `3.22` | `3.58` | `8.70` | `2.43` | `7.4%` | `1.99` | `1.83` | `13.9%` | `4.4%` | `1.08` |
| `M3_3D_PCB_SNR20` (`Cov_null`, `snr >= 2.0`) | `3.28` | `3.64` | `8.84` | `2.45` | `8.0%` | `1.97` | `1.90` | `34.0%` | `9.4%` | `7.35` |
| `M3_3D_PCB_SNR25` (`Cov_null`, `snr >= 2.5`) | `3.24` | `3.60` | `8.81` | `2.42` | `7.8%` | `1.96` | `1.85` | `16.9%` | `6.1%` | `1.19` |
| `PCB_OP2b_8dB_LOAO` (`snr >= 2.51` + `LOAO`) | `-` | `3.60` | `-` | `-` | `-` | `-` | `-` | `23.8%` (gaps) | `5.4%` | `0.61` |
| `M3_3D_PCB_SNR35` (`snr >= 3.5`, `11 dB`) | `3.26` | `3.62` | `8.81` | `2.43` | `7.8%` | `1.98` | `1.88` | `18.2%` | `2.7%` | `0.36` |
| `M4_3D_PCB_MOV_10` (on `LIVE`, moving only) | `3.23` | `3.58` | `8.13` | `2.42` | `7.4%` | `1.95` | `1.92` | `18.1%` | `6.1%` | `3.84*` |
| `ORACLE_1D` (noise-free past `600 s` 1D) | `2.90` | `3.18` | `7.59` | `2.31` | `6.1%` | `1.92` | `2.04` | `36.5%` | `65.5%` | `5.45` |
| `ORACLE_3D_PCB_MOVING_ONLY` (on `LIVE`) | `3.09` | `3.42` | `7.82` | `2.35` | `6.9%` | `1.93` | `2.15` | `39.2%` | `55.2%` | `5.29` |
| `ORACLE_3D_PCB_FULL_RC` (hindsight 3D) | `2.40` | `2.57` | `6.08` | `1.90` | `4.5%` | `1.66` | `0.72` | `34.8%` | `100.0%` | `3.00` |
| `ORACLE_IN_GAP_UPPER_BOUND` (hindsight 1D) | `2.39` | `2.56` | `5.88` | `1.80` | `4.4%` | `1.52` | `0.35` | `34.4%` | `100.0%` | `3.12` |

*\*`3.84 deg` on `M4_*` is inherited unchanged from `BASE_LIVE` on `031027 L_TH [1548..2850 s]` motionless sit, not from the moving-only overlay.*

### 2.2 Key Lessons From Smooth Variable-Bandwidth KDE & 2nd-Level `LOAO` (`gaps >= 45 s`)
- **Raw ungated KDE does not beat simple baselines:** Ungated `M2_KDE_VARBW` (`r = +0.354`, slope MAE `0.897 dpm`) barely edged 2-point (`0.976`), Theil-Sen (`0.913`), or WLS (`1.063`), while raw `M3_3D_PCB` (`r = +0.489`, slope MAE `0.704 dpm`) beat every ungated 1D method.
- **2nd-level `LOAO` + Disjoint-Span Confidence drives the entire 1D safety jump:**
  - `SNR < 6 dB` (`n = 191`): `r = +0.259`, sign `61.2%`, slope MAE `0.812` vs `0.732 dpm` zero-base (worse than holding `0`).
  - `LOAO_FAIL` (`n = 134`): `r = +0.274`, slope MAE `0.986` vs `0.690 dpm` (single-anchor `N*(N-1)/2` pair inflation artifacts).
  - `LOAO_PASS` (`n = 89`): `r = +0.593`, slope MAE `0.762` vs `0.960` (`-20.6%`).
  - `L2_GATED_ALL` (`LOAO` + Disjoint + `Z`, `n = 17`): `r = +0.842`, sign `93.3%`, slope MAE `0.617` vs `1.387` (`-55.5%`), slashing `Worse%` `49.7% -> 20.5%` and `MaxR` `9.21 -> 2.25 deg`.
  - `L2_GATED_MOV` (`n = 13`): `r = +0.877`, sign `100.0%` (`13/13`), slope MAE `0.548` vs `1.570` (`-65.1%`).
- **Why 3D PCB `Cov_null + LOAO` beats 1D `M2_KDE_VARBW_L2`:** Using chip-frame projection `g_pcb(t)^T b_pcb` with exact null-hypothesis covariance `Cov_null = P - invPrior * P^2` automatically zeros unexcited horizontal lying axes (`031027 CHEST` `9.28 -> 0.00 deg`, `065729` lying `2.44 -> 1.73 deg`), delivering higher coverage (`5.4%` vs `4.4%`), zero `> 1 deg` FPs (`0/42`, `MaxR = 0.61` vs `2.25 deg`), and rescuing `023041 HIP [1955..2265 s]` (`4.71 -> 1.92 deg` MAE, Exit `7.95 -> 2.36 deg`) where `M2_KDE_VARBW_L2` missed (`z = 1.44 < 1.5`).

### 2.3 Friends `BNO085` (`user1`: `137` Gaps; `user2`: `136` Gaps; `strap_w >= 0.9`)
- **Live `bf8715616` `blk5` Admission Fix Verified:** `19` `blk5` blocks admitted across the `5` Friend captures (`7, 4, 2, 2, 4`), up from `0` previously, with `max |sd_applied| = 0.000 deg` because active Friends accumulate at most `1-2` quiet blocks/slot (below `MIN_BLK5_APPLY`).
- **Why Friends Produce Zero Qualified Slope Forecasts:** Continuous motion (`med omega_rms = 16.9-30.6 dps` vs Nikki `1.4-8.9 dps`, `97.6-100%` moving gaps), frequent resets (`4-10` in `7.5-13.2 min`, max `rc` `172-339 s` vs Nikki `1,075-2,959 s`), and non-persistent drift (`1.8x-3.5x` larger magnitude `2.06-2.73 dpm`, yet `user2` flips sign like a random walk `47.4%` at `30 s`, `r = +0.06..+0.14`, while `user1` has `r = -0.01..-0.13`).
- **Estimator Verdict on Friends:** Ungated 1D slopes hurt (`user2` `BASE_HOLD 5.61` -> `P2_OLDEST_NEWEST 6.24` [`MaxH +21.42`], `P2_LATEST2 6.86` [`+24.19`], `M2_KDE_VARBW_RAW 6.41` [`+21.69`]), whereas gated `M2_KDE_VARBW_GATED` and `M3_3D_PCB` remain cleanly dormant (`0.0%` coverage, `0.00 deg` harm). On `user2`, `FINISH_PREHOLD` (`5.61 -> 4.83 deg`) actually beat `ORACLE_IN_GAP_UB` (`5.30 deg`) because entry backlog (`5.047 deg`) is `4.25x` larger than in-gap new drift (`1.186 deg`).

---

## 3. Full `6 -> 20 dB` Radar CFAR / Sidelobe-Margin Operating Curve

### 3.1 Nikki (`ICM-45686`, `776` Gaps, `BASE_HOLD` All-Gap MAE = `3.65 deg`)

| Operating Point | Cov (`n/776`) | `FP > 0%` | `FP > 1%` | MaxR (deg) | Qual MAE vs HOLD | All-Gap MAE | Moving (`q / fp>1`) | `031027` Sit (`q / fp>1`) | `065729` Lie (`q / fp>1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `VB_OP1_LOOSE_6dB` (`SNR>=6, SLR>=3, ZR>=1.5`) | `49 (6.3%)` | `34.7%` | `10.2%` | `9.21` | `3.52 / 4.42` | `3.59` | `43 / 3` | `4 / 2` | `0 / 0` |
| `VB_OP2_MOD_9dB` (`SNR>=9, SLR>=6, ZR>=3.0`) | `28 (3.6%)` | `25.0%` | `10.7%` | `2.25` | `1.90 / 2.89` | `3.62` | `25 / 2` | `2 / 1` | `0 / 0` |
| `VB_OP3_RADAR_11dB` (`+LOAO+Disj`) | `8 (1.0%)` | `25.0%` | `12.5%` | `2.25` | `1.42 / 2.45` | `3.64` | `6 / 0` | `1 / 1` | `0 / 0` |
| `VB_OP4..OP6` (`15 / 18 / 20 dB`) | `0 (0.0%)` | `0.0%` | `0.0%` | `0.00` | `-` | `3.65` | `0 / 0` | `0 / 0` | `0 / 0` |
| `PCB_OP1_LOOSE_6dB` (`snrDir >= 2.0`) | `73 (9.4%)` | `38.4%` | `4.1%` | `7.35` | `3.58 / 3.59` | `3.64` | `60 / 1` | `5 / 1` | `0 / 0` |
| `PCB_OP2_MOD_8dB` (`snrDir >= 2.51`) | `46 (5.9%)` | `28.3%` | `4.3%` | `1.19` | `3.23 / 4.08` | `3.60` | `38 / 1` | `3 / 0` | `0 / 0` |
| `PCB_OP2b_8dB_LOAO` (`snrDir >= 2.51 + LOAO`) | `42 (5.4%)` | `23.8%` | **`0.0%`** | **`0.61`** | `3.34 / 4.28` | `3.60` | `36 / 0` | `3 / 0` | `0 / 0` |
| `PCB_OP3_RADAR_11dB` (`snrDir >= 3.55`) | `19 (2.4%)` | `21.1%` | **`0.0%`** | **`0.36`** | `1.48 / 2.64` | `3.63` | `16 / 0` | `2 / 0` | `0 / 0` |
| `PCB_OP4_STRICT_14dB` (`snrDir >= 5.01`) | `5 (0.6%)` | `40.0%` | **`0.0%`** | **`0.32`** | `1.48 / 1.61` | `3.64` | `3 / 0` | `1 / 0` | `0 / 0` |
| `PCB_OP5..OP6` (`17 / 20 dB`, `snr >= 7.08 / 10`) | `0 (0.0%)` | `0.0%` | `0.0%` | `0.00` | `-` | `3.65` | `0 / 0` | `0 / 0` | `0 / 0` |

### 3.2 Friends `BNO085` Operating Curve Summary (`user1`: `137`, `user2`: `136`)
- `user1`: `M2_VARBW OP0_RAW` hits `67.0%` worse (`+1.76` gap / `+3.45` frame); `OP3_STRICT` (`1/137`, `0.0%` worse); `OP4..OP5` (`0/137`). `M3_PCB OP2..OP5` (`snr >= 1.5..10`) stays `0/137 (0.0%)`.
- `user2`: `M2_VARBW OP0_RAW / OP1_LOOSE` hit `66.9% / 78.2%` worse (`+9.46` gap / `+21.64` peak); `OP2..OP5` stay `0/136`. `M3_PCB OP1/OP2` (`1.0/1.5`) hit `55.4/55.6%` worse (`+1.69/+1.18` gap); `OP3..OP5` (`snr >= 2.5..10`, `8..20 dB`) stay `0/136 (0.0%)` (`0.00 deg` harm).

### 3.3 Radar-Theory Interpretation (Wall Type A Warm-Hardware Floor)
1. **Empirical `11-14 dB` ceiling on warm `ICM-45686` (`0%` at `15-20 dB`):** Given `0.8-1.9 dpm` wear drift over `5-10 min` CPIs, `2-3 deg` anchor sigma, and `~0.75 deg/sqrt(min)` random walk, `15-20 dB` hits `0/776` Nikki and `0/273` Friends (`max snrDir = 2.16` / `~6.7 dB` on active Friends). As emphasized in [01_PHYSICAL_LIMITS_AND_LITERATURE.md](01_PHYSICAL_LIMITS_AND_LITERATURE.md), this is a **Wall Type A empirical floor on warm calibrated hardware**, NOT a proof that `3-10 dpm` cold / `BMI270` IMUs cannot cross `8-14 dB` cleanly.
2. **Post-CPI Doppler Shift for 1D CFAR:** Even at `11 dB`, 1D CFAR only certifies the *past* CPI; a post-entry VQF rest-bias lock or posture tilt changes the in-gap rate, so `VB_OP3_RADAR_11dB` still false-pulls on `031027 WAIST` (`+2.25 deg`).
3. **Sweet Spot (`PCB_OP2b_8dB_LOAO` / `PCB_OP3_11dB`):** Pairing 3D `Cov_null` + `LOAO` + moving-only at `8-11 dB` yields `0/42` (`MaxR 0.61 deg`) / `0/19` (`MaxR 0.36 deg`) `> 1 deg` FPs on Nikki and `0/273` (`0.00 deg`) on Friends.

---

## 4. Exact 3-Wall Physical Oracle Decomposition (`108,193` Nikki Gap Slot-s)

Of Nikki's `1.90 deg` Pure-New-Drift MAE across `776` gaps, **`0.35 deg` (`18%`)** is irreducible intra-gap curvature (`ORACLE_IN_GAP_UB`), and **`1.55 deg` (`82%`)** is linear in-gap drift blocked from causal past prediction by three distinct physical walls:

| Regime Split (`N` slot-s) | `BASE_HOLD` (NewD) | `BASE_LIVE` (NewD) | `ORACLE_1D` Past (NewD) | `ORACLE_3D_PAST_SNR20` (NewD) | `ORACLE_3D_MOV_ONLY` (NewD) | `ORACLE_3D_FULL_RC` Hindsight (NewD) | `ORACLE_IN_GAP_UB` Hindsight (NewD) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ALL GAPS` (`108,193`) | `3.65 (1.90)` | `3.62 (1.95)` | `3.18 (2.04)` | `3.82 (2.54)` | `3.42 (2.15)` | `2.57 (0.72)` | `2.56 (0.35)` |
| `MOVING` (`omega > 1.2`, `83,555`) | `3.16` | `3.13` | `2.86` | `3.15` | `2.96` | `2.32` | `2.26` |
| `STILL` (`omega <= 1.2`, `24,638`) | `5.30` | `5.28` | `4.27` | `6.06 (MaxR 13.05)` | `5.00 (MaxR 5.29)` | `3.41` | `3.58` |
| `MOV_BOUTS` (`54,146`) | `2.83 (1.56)` | `2.79 (1.52)` | `2.56 (1.30)` | `2.63 (1.36)` | `2.64 (1.52)` | `2.20 (0.59)` | `2.10 (0.33)` |
| `STILL_SIT` (`10,962`) | `5.47 (2.46)` | `5.43 (2.53)` | `5.24 (2.39)` | `5.40 (2.45)` | `5.31 (2.46)` | `4.37 (0.85)` | `3.98 (0.25)` |
| `RECLINE_LIE` (`40,972`) | `4.30 (2.27)` | `4.30 (2.42)` | `3.49 (2.99)` | `5.03 (4.22)` | `4.01 (2.96)` | `2.57 (0.87)` | `2.77 (0.40)` |
| `DANCE_062454` (`2,113`) | `2.37 (0.67)` | `2.38 (1.02)` | `2.37 (0.67)` | `2.36 (0.65)` | `2.36 (1.00)` | `2.49 (0.39)` | `2.61 (0.20)` |

1. **Wall 1 - 3D PCB Posture Tilt (`RECLINE_LIE`, `40,972` slot-s):** Hindsight 3D `ORACLE_3D_FULL_RC` (`2.57 deg`) beats hindsight 1D (`2.77 deg`), confirming chip-frame `g_pcb(t)^T b_pcb` physics. Yet upright pre-gap walking excites `g_pcb` only inside a `5-20 deg` cone, leaving `(b_x, b_z)` unobservable before lying (`ORACLE_1D r = +0.079`; `065729` regresses `1.73 -> 2.38 deg`). `Cov_null` guarantees safety (`1.73 -> 1.73`), not pre-lie observability.
2. **Wall 2 - VQF Rest-Bias Stillness Lock (`STILL`, `omega_rms <= 1.2 dps`, `24,638` slot-s):** On vertical legs during motionless sitting (`031027 R_SH [1085..2850 s]`), `g_pcb` never tilts so `snrDir` stays high while onboard VQF rest-bias locks and collapses drift (`+0.85 -> -0.06 dpm`), causing `ORACLE_3D_PAST_SNR20` to regress `5.30 -> 6.06 deg` (`MaxR 13.05 deg`). Yielding to `SeatedLyingDriftEstimator` (`blk5`) during stillness (`ORACLE_3D_MOV_ONLY`) cuts `STILL` MAE `-1.06 deg` (`6.06 -> 5.00`) and `MaxR` `13.05 -> 5.29 deg`.
3. **Wall 3 - `79%` Irreducible Non-Stationary Moving-Wear & High-G Drift (`MOV_BOUTS` `54,146` + `DANCE` `2,113` slot-s):** In upright moving bouts (zero tilt, zero VQF lock), linear drift is `1.56 - 0.33 = 1.23 deg`. Even noise-free past `ORACLE_1D` captures only `0.26 deg` (`21%`, `1.56 -> 1.30 deg`), leaving **`79%` (`0.97 deg`)** as activity-dependent wear-rate non-stationarity (`023041 R_TH [247..615 s]` `MaxR 5.45 deg`; `062454` high-G dance `r = +0.182`).

---

## 5. `023041` Kneel #2 Backlog & Active-Window `[2122..2287 s]` Starvation Forensics

### 5.1 `023041 HIP [1985..2480 s]` Exact Sub-Window Breakdown (`bf8715616`)
Across `[1985..2480 s]`, `eq0_live == eq0_hold` within `0.0069 deg`, `sd_applied == 0.000000 deg`, and `delta(sd_blk5) == 0` throughout both kneels (2 blocks appear only in the brief `2412..2441 s` sit-still pause after Kneel #2):
1. **Kneel #1 `[1988..2121 s]` (`133 s`):** Error `+2.20 -> +4.81 deg`; pre-hold backlog `0.00 deg`; pure new moving drift `-2.61 deg` (`-1.18 dpm`, `100.0%` `om_rms > 1.2 dps`, med `9.85 dps`, `g_pcb` tilt `5.8 deg`, `blk5 = 0`).
2. **Inter-Kneel `[2122..2286 s]` (`164 s`):** Error `+4.79 -> +3.71 deg` (peak `+8.41 deg @ 2222 s`), `-4.06 deg` new drift (`-1.49 dpm`), `dApp = -5.15 deg`. Breakdown from raw `160.72 Hz` `.slimebin` (`32,145` frames, `0` drops) + live Kotlin audit:
   - `StandUp (2122..2145, 23 s)`: brief turn (`rotPen = 34.7`), below `Svf4FastObserver.kt:701` `MIN_EDGE_INFO = 180`.
   - `InterK_Quiet1 (2145..2222, 77 s)`: quiet standing + R-knee bends (`27..71 deg`, `a_3xz = 0.146-0.153 m/s^2`), gated by `Svf4FastObserver.kt:666-670` (`E30 < 0.20`) and `BackgroundStraps.kt:352-355, 584-613` (`100 s` `DIRECT` starvation `2122..2222 s`).
   - `LegCross (2222..2250, 28 s)`: `E919` leg crosses (`v/h = 2.7..5.0 > 4.0`, `rotPen = 62.4`, `sideGaze 73%`); `BgRef seq=150` (`wEnd = 2249.99 s`) misses the `2250 s` walk by `0.01 s`.
   - `Step_Walk (2250..2266, 16 s)`: clean walk (`aH_3xz = 0.551 m/s^2`, `obs = 100%`); `seq=151` (`STRIDE_S = 15.0 s`, `t = 2266.00 s`) publishes exact `DIRECT HIP = -27.27 deg` (`bg - ref = +0.13 deg`).
   - `SlewWin (2266..2287, 21 s)`: `displayGlance` (`HeadingActuator.kt:59-60, 645-649, 1148`, `|gaze_bg| > 18 deg` on `47.5%` frames + `0.40 s` debounce) froze slewing for `14.07 / 20.99 s` (`67.0%`). In the remaining `6.92 s`, slewing stayed at `0.480 dps` (`MAX_SLEW_DEG_PER_S = 0.50 dps`, `IkDefaults.kt:49`, moving `-3.32` of `-7.70 deg`) because `blendBody` (`HeadingActuator.kt:845, 868-881`) shrunk `fused` `+1.62 deg` toward stale `online`, dropping `magnitude/sigma` from `7.70 / 3.76 = 2.05 > 2.0` to `6.09 / 3.76 = 1.62 < 2.0` (`HeadingActuator.kt:981-987`, suppressing the `+1.25..+3.00 dps` boost).
   - **Exact cutoff instant:** `PostureAndStandingState.kt:601-605` dropped `upright_ahr` `1.00 -> 0.00` at **`t = 2287.00 s`** (`2 s` before `in_seat_flag` flipped `0 -> 1` at `2289.01 s`), freezing `applied = -22.88 deg` and snapping `target` from `-26.35` to `-22.88 deg` (matching ChatGPT's `-3.47 deg` finding to `0.01 deg`).
3. **Kneel #2 `[2287..2406 s]` (`119 s`):** Error `+3.32 -> +6.48 deg` splits into **`~55%` unfinished pre-hold backlog (`DIR -4.38 / tgt -3.47 deg`) + `~45%` new moving drift (`-3.16 deg`, `-1.59 dpm`, `93.3% > 1.2 dps`)**. Simultaneously, `L_SH`/`R_SH` tilted `88.6-90.3 deg` and `R_SH` flipped drift sign (`-1.29 -> +1.24 dpm`) between Kneel #1 and Kneel #2.
4. **Post-Kneel `[2407..2480 s]` (`73 s`):** `seq=164 DIRECT -30.82 deg` arrives at `2461 s`, catching error rapidly down to `+0.96 deg`.

### 5.2 Why Blanket `FINISH_PREHOLD` and Loosening `displayGlance` / `0.50 dps` Are `NO-GO`
- **Blanket `FINISH_PREHOLD` (`310` `HARD_HOLD_15S` gaps):** Worsens Nikki `nikki_all8` (`4.824 -> 4.827..4.875 deg`, `50-73%` worse, `MaxR +2.06..+4.30 deg`; across `776` unobs bouts `3.65 -> 3.78 deg`, `60.1%` worse, `MaxR +7.42 deg`) via three verified failure modes: (1) bypassing `sideways_gaze` blocks (`+4.30..+10.70 deg`), (2) stale `DIRECT` overriding newer converged `obs == 1` solves (`230708 L_SH @ 5667 s` `+4.01 deg`), and (3) `15-45 s` `bg_win_end_s` sit-down transition lag frozen across hold (`+2.06..+3.14 deg`).
- **Active-window corpus prevalence (`71,732` active upright slot-s, `275` `HARD_HOLD_15S` gaps):**
  - `displayGlance` `CHEST` (`DIRECT |bl| >= 2`, `N = 180`): **`43.9% W / 43.9% L`** coin flip -> hard `NO-GO` on weakening `displayGlance`.
  - Unblocked `DIRECT |bl| in [2, 4)` (`N = 337` Nikki): **`54.0% W / 40.4% L`** -> hard `NO-GO` on raising the `0.50 dps` base cap.
  - Across `275` `HARD_HOLD_15S` gaps, only `3` unblocked `ACTIVE_SLEW_BOTTLENECK` entries existed (`0/203` Nikki wins, `1` `-4.04 deg` loss on `230708 L_SH`). Even infinitely fast unblocked slewing caps corpus active body MAE gain at **`+0.058 deg`** (`2.274 -> 2.216 deg`). A narrow optional tweak (`HeadingActuator.kt:986` unshrunk `|bg_psi - applied| / sigma >= 2.0` strictly for `OBS_OBSERVED |bl| >= 4 deg`) is recorded as deprioritized low priority only.

---

## 6. Synchronized Cross-Tracker Stagger Confirmation (`NO-GO` for Forecasting)

Verified across all `13` `bf8715616` captures (`100%` convergence with ChatGPT's `1.12 s` stagger finding):
1. **Stagger Corruption:** `SeatedLyingDriftEstimator.kt:370` staggers `HIP` and `CHEST` `blk5` clocks by `28 x 40 ms = 1.12 s`, corrupting quiet `5 s` relative pairs by `0.33..2.11 dpm` med / `1.54..4.28 dpm` p90 (`4.8-40.3%` sign flips) and moving pairs by `15.5..24.9 dpm` med / `197..223 dpm` p90 (`25-41%` flips).
2. **Zero Forecasting Gain Even When Synchronized:** Common-mode subtraction adds independent noises in quadrature (`med |rate|` rises `1.07 -> 1.41 dpm` Nikki, `2.35 -> 2.98 dpm` Friends) and does not raise lag-1 correlation (`30 s` ref: `+0.031` relative vs `-0.015` single Nikki; `-0.218` vs `+0.135` Friends; `10 s` quiet raw: `+0.386` vs `+0.479`). `14/15` eligible 5-min quiet pair-minutes come from `031027` alone (`n = 1` outside `031027`, where `fit6d` worsens RMS `1.137 -> 1.370 dpm`).
3. **Algebraic Rank & Blame Wall:** SVD of `X = [g_A, -g_B]` gives `100.0%` of quiet 5-min windows at effective `rank <= 2` (`med eig2/eig1 = 0.00624`, `eig4/eig1 = 3.95e-7`), and `(psi_A + d) - (psi_B + d)` cancels common-mode drift identically. On `9T` `HIP-WAIST-CHEST` `60 s` windows (`>= 1.5 dpm`, `n = 77`), only **`15.6%` (`12/77`)** are clean single-tracker outliers (`13.0%` all-same-sign common-mode, `71.4%` multi-tracker mixed).

---

## 7. Forensic Post-Mortem: Old `track3` `V3` Simpson's Paradox & Overlapping `r = 0.929`

Reproducing the older `track3_trend_test.py` analysis on `bf8715616` confirmed **100% of ChatGPT's audit catches**:
1. **Overlapping cross-`rc` `r = 0.929` vs strictly disjoint same-`rc` persistence (`step = 2W`):** The old `600 s` `r = 0.929` (`n = 437`, `97.0%` sign) came `100%` (`437/437`) from cross-`rc` overlapping windows with `87.2%` (`381/437`) from `023041`. Strictly disjoint same-`rc` active `600 -> 600 s` pairs have **`n = 0`** across the entire 13-clip corpus; disjoint same-`rc` `120 s` drops to `r = 0.476` (`n = 108`; `0.394` without `023041`), and `60 s` drops to `r = 0.082` (`n = 326`; `0.061` for `obs > 0`).
2. **Three Verified Bugs in Old `track3_trend_test.py`:**
   - Filtered `bg_obs == 1` (`OBS_BRIDGED`), discarding all `1,328` `OBS_OBSERVED` (`state == 2`) direct publications (`162 HIP / 219 CHEST` direct Nikki pubs).
   - Checked `bg_strap_clean_mask` bit 8 (`E8`), which `BackgroundStraps.kt:640` (`if (e >= 6) continue`) **never sets** (`0 / 1,433` pubs across Nikki + Friends), forcing exact zero slope on `HIP`/`CHEST` and all `BNO085` clips.
   - Double-counted `+yc` onto `bg_psi` (`track3_trend_test.py:358`), injecting up to `22.5 deg` step corruption into mixed `V1`.
3. **Exact Simpson's Paradox Table (`eq0_hold` base):** Evaluating `V3_OLD_EXACT` on its *own* expanded gap mask (`112,308` rows vs `100,010` fixed V1 rows on `nikki_old6`, diluting with `+12,298` easy observable walking frames) created the illusory Gap MAE drop (`3.848 -> 3.645`), while `HOLD` itself scored `3.566` on those exact `112,308` rows! Fixing all 3 bugs (`V3_DIRECT_ALL7`) makes performance **worse**, because undamped 1D extrapolation hits still VQF locks (`65.7%` worse, `+0.672 deg`) and reclines (`51.7%` worse, `+1.050 deg`):

| Cohort / Variant | All MAE | OwnGap N | `HOLD` on OwnGap | Variant on OwnGap | Fixed V1 Gap MAE | `Worse > 0.5%` |
|---|---:|---:|---:|---:|---:|---:|
| `nikki_old6` `BASE_HOLD` | `3.465` | `100,010` | `3.848` | `3.848` | `3.848` | `0.0%` |
| `nikki_old6` `V3_OLD_EXACT` (`obs=1, E8, +yc`) | `3.541` | `112,308` | `3.566` | `3.645 (+0.079)` | `3.888 (+0.040)` | `47.8%` |
| `nikki_old6` `V3_DIRECT_ALL7` (3 bugs fixed) | `3.851` | `108,882` | `3.644` | `4.062 (+0.418)` | `4.282 (+0.434)` | `55.5%` |
| `nikki_all8` `BASE_HOLD` | `3.279` | `106,955` | `3.717` | `3.717` | `3.717` | `0.0%` |
| `nikki_all8` `V3_DIRECT_ALL7` (3 bugs fixed) | `3.684` | `120,883` | `3.461` | `3.904 (+0.443)` | `4.195 (+0.478)` | `56.7%` |
| `nikki_all8` `V3_DIRECT_ALL7_DAMP5M` (`+SNR2.5+5m`) | `3.248` | `120,883` | `3.461` | `3.428 (-0.033)` | `3.681 (-0.036)` | `44.4%` |

---

## 8. Exact Parked `M4` Specification (Cold / `BMI270` / `3-10 dpm` Niche) & Epistemic Status

### 8.1 Parked `M4` Blueprint (Do NOT Ship for Warm `ICM-45686`; Revive Only for Higher-Drift IMUs)
- **Model:** Chip-frame 3D bias `g_pcb(t)^T b_pcb` with exact null-hypothesis covariance `Cov_null = P - invPrior * P^2`.
- **Gate:** Directional SNR `snrDir >= 2.51` (`~8 dB`, or `3.55` / `11 dB` ultra-tight) + Leave-One-Anchor-Out (`LOAO`) stability check.
- **Anchor & Gauge Contract:** Strictly `bg_obs == 2` (`OBS_OBSERVED` direct, `bg_new_solve == 1`, `bg_win_end_s <= t_entry`, `bg_tpub <= t_entry`) in applied (`+yc`) gauge + `wrap(svf_obs + yc)` (`svf_new == 1`), thinned `>= 20-30 s`, flushed on every `rc` transition.
- **Strap Gate:** Per-slot `strap_w >= 0.9` on active body slots (`0..6` on `9T`, `[0, 2, 3, 4, 5, 6]` on `6T`; optionally paired with `edgeMinEig >= 12.0`), NEVER `bg_strap_clean_mask` bit 8.
- **Stillness Handoff:** Moving-only (`omega_rms > 1.2 dps`), yielding to `SeatedLyingDriftEstimator` (`blk5`) during stillness (`omega_rms <= 1.2 dps`).
- **Verified Safety:** `0/42` `> 1 deg` FP on Nikki (`MaxR 0.61 deg` at `8 dB`, `0.36 deg` at `11 dB`), `0/273` FP on Friends `BNO085`, `0.0%` (`0.00 deg`) on cold-strap `eq0_cold`. Parked because warm `ICM-45686` yields only `-0.05 deg` All-Gap (`5.4%` coverage, Tier 3).

### 8.2 Epistemic Separation (Verified vs Offline-Only vs Open)
- **Verified Facts:** All `NO-GO` verdicts (`1D` slopes, `FINISH_PREHOLD`, `SYNC_CROSS_TRACKER`, `V3_DIRECT_ALL7`), exact `+yc` gauge parity, `eq0_cold` leakage immunization (`0.0%`), `6 -> 20 dB` CFAR curve, 3-wall Oracle decomposition, `023041` Kneel #2 & `[2122..2287 s]` starvation forensics, and old `track3` `V3` Simpson's paradox proof.
- **Conditional / Offline-Only:** All `M1-M5`, CFAR, and `M4` metrics ran strictly causally offline on `1 Hz` traces (not live closed-loop Kotlin); `M4`'s higher-drift (`3-10 dpm`) benefit is a SNR projection requiring empirical testing on real or synthetic higher-drift/cold/`BMI270` streams; `ref_v4_3` Stage 5 attachment refinement added `+0.62` and `-0.35 dpm` to Stage 2 interior kneel slopes on `023041`.
- **Open Questions:** Closed-loop validation of `M4` / Channel B under `3-10 dpm` synthetic thermal curves (see [03_SHADOW_OBSERVER_AND_ARCHITECTURE_PROPOSAL.md](03_SHADOW_OBSERVER_AND_ARCHITECTURE_PROPOSAL.md)) and real `BMI270` field captures.
