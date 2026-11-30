# Stage 3B Offline Sweep Verdict: 5x5 Downstream ESKF & Continuous Post-GREEN u_hat Adaptation

- **Date:** `2026-11-29`
- **Decision:** **NO-GO** on both monolithic Stage 4 replacements (`5x5` Downstream ESKF and continuous post-GREEN `u_hat` adaptation). Adopt only two isolated fixes (`quietStandDriftApply` evaluated on the existing unshrunk baseline RLS, and fixing the upstream `is_post_sit` arm trigger) plus the reusable `0 B`-alloc `6x6` cyclic Jacobi kernel and bit-exact offline sweep methodology.
- **Frozen Evaluation Corpus:** `27` real `.slimebin` captures (`5,561,887` frames, `35,316.7 s` = `9.81 hr`) compared against [etalon/baseline_shark_v1.json](../../etalon/baseline_shark_v1.json) (`ref_algo_hash = 1831a94dcea2dbc770996d25cc123122410766a5a7e392e05043012b621c1c78`, generated from `dist/slimevr.jar` at `1dc83fb63` / `2223b8294`), plus the Track A synthetic stress suite.

---

## 1. Executive Summary

Prior control-theory analysis hypothesized two major Stage 4 upgrades over the `alpha/v1` baseline:
1. **Track A (`SeatedLyingDriftEstimator` + `AutoHeadingRecovery`):** Replace the `5 s` boxcar `3D_PCB_RLS_2comp` (`3600 s` scalar decay + garrote shrinkage) with a unified `5x5` downstream ESKF (`[theta, bx, by, bz, d_walk]`) featuring Hann-windowed quiet blocks, `RKO-LIO` Soft-ZARU variance scaling, Winsorized CUSUM + VQF rest-exit jumps, `IGG-III` / Tukey outlier rejection, `ER-RLS` directional forgetting, `PX4` anti-lockout + Brink PSKF updates, output-only Spike-and-Slab shrinkage, quiet-stand drift output, and `targetZeroBleed` hysteresis.
2. **Track B (`OnlineTrackerPositionEstimator`):** Replace the frozen-when-GREEN lever-arm model with continuous post-GREEN `6x6` `SIFt-RLS` (active-subspace forgetting) + `ER-RLS` prior anchoring + noise-gated `BCLS` debiasing (`6x6` cyclic Jacobi), continuous 2D yaw alignment, poke energy-ratio gating, Ski Pose relaxation, and a tighter `-2.50 cm` thigh knee-proximity clamp (`THIGH_KNEE_PROX_FRAC = 0.06`).

To avoid blind multi-thousand-line Kotlin rewrites, both full proposals were implemented in C99/C11 against bit-exact binary state/cycle streams extracted from `dist/slimevr.jar`, verified to match `C00` baseline parity across all `27` captures, and swept across `36` Track A candidates and `44` Track B candidates on DGX Spark (`19` CPU cores).

| Workstream | Best Candidate | Verdict | Decisive Empirical Outcome Across All 27 Captures (`9.81 hr`) |
|---|---|---|---|
| **Track A: Unified `5x5` Downstream ESKF** | **`M04`** (`8 s` unweighted Hann, `az=2.2`, `IGG(1.2, 3.4)`, `cusum(4.0)`, `pi0=0.45`) & **`M07`** (`ks=4.0`) | **NO-GO** (monolithic swap) | Halved false sit hold pulls (`fp_hold_app 10.886 -> 6.338 deg`, `032604 10.886 -> 3.641 deg`, `031027 9.484 -> 6.338 deg`), cut synthetic RTS jump `t90` (`240.0 -> 66.375 s`), trimmed `bpcb_err_p95` (`5.136 -> 4.984 dpm`) and `zb_frames` (`46,944 -> 44,325`) at `2.757 us/tick` (`0 B` alloc). **However**, every ESKF candidate regressed yaw accuracy: `eyaw_causal_p95 41.555 -> 43.804 deg` (`+2.25 deg`), `eyaw_upright_p95 37.262 -> 40.130 deg` (`+2.87 deg`), `rlock_yaw_pct 22.80 -> 22.18%`, `b_bias45_vec_rmse_dpm 2.436 -> 3.342 dpm`, and `c_walk50_d_walk_dpm 4.828 -> 3.329 dpm`. |
| **Track B: Continuous Post-GREEN `u_hat`** | **`C35`** (`H_cap=600/350`, `D_cap=120`, `beta_min=0.70`, `lam_inf=5.0`, `eng=30 deg`, `armH=1`, `dirty=1`) | **NO-GO** (monolithic swap; `C00` wins score `19.347` vs `20.605`) | Unlocked `004611` thigh slide (`E4/E5 u[1] -6.189 -> -3.783/-4.541 cm`, mean `1.724 -> 1.485 cm`), fixed `+46 deg` drifted walk `234658` (`12.364 -> 6.908 cm`, `ax_max 9.938 -> 5.509 cm`), lifted `kpi6_r_lock_strap_pct` (`0.0 -> 12.50%`), and ran at `2.138 us/tick` amortized (`0 B` alloc). **However**, `C00` beat all `43` candidates (`score 19.347` vs `20.605`): `kpi4_e_strap_p95_cm` regressed `+1.451 cm` (`7.555 -> 9.006 cm` on `230708 max 7.731 -> 10.377 cm` and `105837 max 8.032 -> 9.942 cm`), `004611 max` rose (`5.841 -> 7.066 cm`), and `kpi7_poke_strap_pull_max_cm` worsened (`2.055 -> 2.299 cm`). |
| **Isolated Positive #1: `quietStandDriftApply`** | `M04` vs `M10` ablation | **ADOPT (on baseline RLS)** | Toggling `stand_apply_enabled` `0 -> 1` strictly improved `232252_p95` (`44.337 -> 43.804 deg`), `eyaw_upright_p95` (`41.128 -> 40.130 deg`), `eyaw_high_omega_p95` (`35.021 -> 34.354 deg`), and synthetic `qstand_chest_err_deg` (`5.610 -> 5.020 deg`), with `0.000 deg` false hip/control pull (`234953_qstand_app = 0.000`, `sit_stand_c0_max = 0.05003 deg`). |
| **Isolated Positive #2: Arm `targetZeroBleed` Fix** | Upstream `is_post_sit` audit | **FIX UPSTREAM** | Suppressing `armWalkReleaseZero` downstream trapped `GT = 0` arms with false `is_post_sit` pulls (`232252 L_UA 12.09 -> 20.16 deg`). Fixing the upstream `AutoHeadingRecovery` `is_post_sit` arm trigger removes the bleed without trapping false pulls. |
| **Reusable Engineering** | `6x6` Jacobi + Sweep Harness | **REUSE** | `0 B`-alloc `6x6` cyclic Jacobi (`2.138 us/tick` amortized, `< 1e-12` error on ARM64 JDK 17) eliminates `commons-math3` allocations in `OnlineTrackerPositionEstimator`; two-stage stream extraction + `C00`-gated C sweeps cut `27`-capture multi-candidate experiments to `36-118 s`. |

---

## 2. Track A Verdict: Unified `5x5` Downstream ESKF (`NO-GO`)

### 2.1 Physical Failure Mechanism: Forgetting Real Slow Waist Drift Hurts Upright Walking Yaw

In real hardware wear, PCB thermal/mounted gyro drift on torso trackers is small (`~1.5-2.5 dpm`), smooth, and observed intermittently whenever the wearer pauses between walking bouts. The existing baseline (`C00`) uses a long `3600 s` scalar decay on its cumulative 3D information matrix (`exp(-blk_dt_s / 3600.0)`). Even though its `5 s` boxcar block leaks `0.30 Hz` chest breathing (`10.886 deg` sit hold pull on `032604`), that long `3600 s` memory allows `C00` to accumulate weak real bias observations across minutes and retain them through walking intervals. On `232252`, `C00` successfully learned `WAIST +2.12 dpm`, keeping waist yaw aligned during subsequent standing and walking.

In the `5x5` ESKF (`C01..C32`, `M04`, `M07`, `M10`), three individually well-motivated design choices combined to suppress genuine sub-threshold bias:
1. **Six-fold faster directional forgetting (`ER-RLS` `tau_dir = 600 s` vs `3600 s`):** Along the active gravity axis `g_bar`, information decayed with a `10 min` time constant, discarding older quiet-block evidence whenever posture shifted or walking intervened.
2. **Upright and Soft-ZARU variance inflation (`R_rate` scaling):** Multiplying block measurement variance by `kappa_stand` (`2.5` in `M04`, `8.0` in `C01`) and `exp(alpha_zaru * (E_i - E_0))` during upright posture shrank Kalman gain during standing blocks and kept posterior bias uncertainty `sigma_post^2 = g_pcb^T P_bb g_pcb` elevated.
3. **Output-only Spike-and-Slab double-shrinkage:** Evaluating Spike-and-Slab (`sigma_spike = 0.25 dpm`, `pi_0 = 0.45`, `sigma_slab = 2.3 dpm` in `M04`) on top of an already damped, higher-variance posterior estimate pushed real `1.5-2.2 dpm` biases into the spike regime, attenuating `r_out` toward zero.

The consequence appeared directly in `232252` and across the corpus:
- On `232252`, `M04` and `C32` suppressed `WAIST` drift down to `+0.12..+1.28 dpm` (vs `+2.12 dpm` in `C00`). Leaving real waist drift uncompensated during standing and subsequent walking raised `232252` causal `p95` from `41.555` to `43.804 deg` (`44.337 deg` in `M10`, `45.352 deg` in `C32`), upright `p95` from `37.26` to `40.13 deg`, and high-omega `p95` from `30.73` to `33.73 deg`.
- Across all `27` captures, **every single one of the 35 ESKF configurations** regressed `eyaw_causal_p95` (`+2.25` to `+3.94 deg`), `eyaw_upright_p95` (`+2.87` to `+6.05 deg`), and `rlock_yaw_pct` (`22.80% -> 22.11-22.18%`).
- In the Track A synthetic suite, `ER-RLS` forgot previously learned PCB axes during posture changes (`b_bias45_vec_rmse_dpm 2.436 -> 3.342 dpm`), and `tau_walk = 600 s` plus Brink PSKF walk gating (`beta_w = alpha_walk * beta_b`) under-learned true `+5.0 dpm` walking drift (`c_walk50_d_walk_dpm 4.828 -> 3.329 dpm`).

### 2.2 Positive Finding Inside Track A: Unweighted Motion Gating in Hann Windows

Early Track A Hann prototypes (`C33..C38` development variants) weighted `wxz`, `acc`, and `jerk` motion variance by the Hann window `w_H[m]`. Because `w_H < 0.25` at both window edges, small edge fidgets during `032604` passed stationarity gating, causing `032604` sit hold pulls of `24-27 deg` and false CUSUM triggers. Evaluating unweighted `[0..hann_len-1]` RMS motion (`wxz_rms < 1.20 deg/s`, `acc_rms < 0.30 m/s^2`, `max_tilt_deg < 6.0 deg`) while keeping the `8.0 s` (`200`-sample) Hann taper strictly for `wy_dpm` and `g_pcb` averaging, paired with `alpha_zaru = 2.2` and `IGG-III(1.2, 3.4)`, eliminated those false triggers and cut `032604_hold_app` from `10.886` (`C00`) to `3.641 deg` (`M04`).

### 2.3 Measured Before vs After (`36` Track A Candidates, `27` Captures)

#### Corpus Aggregates & Synthetic Stress Suite

| Candidate | Loss | `eyaw_c95` / `max` (deg) | `eyaw_up95` (deg) | `eyaw_hw95` / `ch95` (deg) | `edrift_rms` / `bpcb95` (dpm) | `rlock_yaw` (%) | `zb_frames` (`ev`) | `fp_hold_app` / `ah` (deg) | `fp_qstand_app` / `ah` (deg) | `b45_rmse` (dpm) | `walk50_dw` (dpm) | `rts_t90` (`n`) | `qs_ch` / `hip` (deg) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **`C00` (Baseline)** | `208.27` | **`41.55`** / `51.69` | **`37.26`** | **`34.35`** / `19.74` | **`2.591`** / `5.136` | **`22.80`** | `46,944 (52)` | `10.89` / `0.79` | `3.08` / `0.00` | **`2.436`** | **`4.828`** | `240.0 (0)` | `5.61` / `0.00` |
| **`M04` (Best ESKF)** | **`191.02`** | `43.80` / **`51.03`** | `40.13` | `34.35` / `19.74` | `2.648` / **`4.984`** | `22.18` | `44,325 (46)` | **`6.34`** / `0.79` | `4.14` / `0.00` | `3.342` | `3.329` | **`66.4 (1)`** | **`5.02`** / `0.00` |
| **`M10` (`M04`, `stand=0`)** | `191.24` | `44.34` / `51.69` | `41.13` | `35.02` / `19.74` | `2.648` / `4.984` | `22.18` | **`44,215 (45)`** | `6.34` / `0.79` | `4.14` / `0.00` | `3.342` | `3.329` | `66.4 (1)` | `5.61` / `0.00` |
| **`M07` (`LowQS` `ks=4.0`)** | `192.29` | `44.79` / `51.69` | `41.97` | `35.82` / `19.74` | `2.633` / `5.012` | `22.18` | `44,235 (45)` | `6.45` / `0.79` | `1.70` / `0.00` | `3.343` | `3.327` | `71.4 (1)` | `5.61` / `0.00` |
| **`C32` (`L12[--------]`)** | `199.26` | `45.35` / `51.69` | `43.05` | `36.68` / `21.17` | `2.606` / `5.042` | `22.11` | `44,780 (45)` | `8.69` / `0.79` | `0.57` / `0.00` | `3.398` | `3.210` | `201.4 (0)` | `5.61` / `0.00` |
| **`C01` (Nominal ESKF)** | `201.34` | `45.46` / `51.69` | `43.24` | `36.97` / `21.85` | `2.605` / `5.063` | `22.11` | `44,977 (45)` | `8.31` / `0.79` | `0.71` / `0.00` | `3.401` | `3.164` | `240.0 (0)` | `5.61` / `0.00` |

*(Across all `36` Track A candidates: `nans = 0`, `fp_gaze_ah = 4.037 deg`, `sit_stand_c0_max = 0.05003 deg`, `d_slowturn_max_excursion_deg = 0.000..0.334 deg` with `8-9` STFT vetoes. Legend: `eyaw_c95`/`max` = causal yaw error p95/max; `eyaw_up95` = upright yaw error p95; `eyaw_hw95`/`ch95` = high-omega yaw error p95 / chest; `edrift_rms`/`bpcb95` = drift-rate RMS / PCB bias p95; `rlock_yaw` = yaw lock recall; `zb_frames (ev)` = target-zero-bleed frames and events; `fp_hold_app`/`ah` and `fp_qstand_app`/`ah` = applied vs AutoHeading-only unobservable pull during sit holds and quiet stands; `b45_rmse`, `walk50_dw`, `rts_t90 (n)`, `qs_ch/hip` = synthetic 3D PCB bias RMSE, walking drift estimate, +3 dpm RTS step 90% recovery time (CUSUM count), and quiet-stand chest/hip error.)*

#### Key Captures (`causal_p95 / hold_app / qstand_app` in deg, `zb` in frames)

| Recording | `C00` (Baseline) | `M04` (Best ESKF) | `M10` (`M04` `stand=0`) | `M07` (`LowQS`) |
|---|---|---|---|---|
| `232252` (Quiet-stand creep) | **`41.55`** / `2.94` / `1.29` / `4,954` | `43.80` / `1.13` / `0.54` / `4,538` | `44.34` / `1.13` / `0.54` / `4,428` | `44.79` / `0.73` / `0.27` / `4,428` |
| `031027` (Zero-bleed sit/turn) | `10.52` / `9.48` / `0.00` / `9,171` | `10.34` / `6.34` / `0.00` / `10,361` | `10.34` / `6.34` / `0.00` / `10,361` | `10.35` / `6.45` / `0.00` / `10,587` |
| `032604` (56-min sit breathing) | `11.06` / `10.89` / `2.64` / `421` | `11.05` / **`3.64`** / `1.33` / `421` | `11.05` / **`3.64`** / `1.33` / `421` | `11.06` / `4.58` / `1.12` / `421` |
| `065729` (Lying locks + arms) | `9.20` / `5.74` / `0.00` / `12,433` | `8.76` / `2.28` / `0.00` / `11,322` | `8.76` / `2.28` / `0.00` / `11,322` | `8.82` / `2.05` / `0.00` / `11,322` |
| `072652` (Neck pivot + hold) | `9.24` / `2.56` / `0.01` / `3,699` | `9.17` / `1.51` / `0.00` / `3,285` | `9.17` / `1.51` / `0.00` / `3,285` | `9.17` / `1.33` / `0.00` / `3,284` |
| `230708` | `27.05` / `4.21` / `0.80` / `194` | `27.07` / `2.09` / `1.42` / `467` | `27.07` / `2.09` / `1.42` / `467` | `27.07` / `1.66` / `1.36` / `467` |
| `234953` (Clean stand control) | `8.04` / `0.00` / `0.00` / `171` | `8.04` / `0.00` / `0.00` / `0` | `8.04` / `0.00` / `0.00` / `0` | `8.04` / `0.00` / `0.00` / `0` |
| `004611` | `4.97` / `8.82` / `3.08` / `0` | `4.58` / `2.86` / `4.14` / `0` | `4.58` / `2.84` / `4.14` / `0` | `4.62` / `1.87` / `1.70` / `0` |

*(For completeness, the `M04` reference configuration used: `hann_len = 200`, `kappa_overlap = 1.25`, `sigma_blk_base = 1.7`, `igg_k0 = 1.2`, `igg_k1 = 3.4`, `rko_eta_down = 0.15`, `rko_eta_up = 0.016`, `rko_e0_min = 0.05`, `rko_e0_max = 1.5`, `alpha_zaru = 2.2`, `c_cusum = 2.5`, `delta_cusum = 0.45`, `h_cusum = 4.0`, `sigma_jump = 3.2`, `sigma_rest_exit = 0.25`, `q_warm0 = 0.03`, `tau_warm = 300.0`, `tau_b = 14400.0`, `tau_walk = 600.0`, `sigma_ss_b = 0.2`, `sigma_ss_w = 1.0`, `sigma_arw = (0.22, 0.50, 1.80)`, `a_walk = [0.35, 0.70]`, `tau_dir = 600.0`, `eps_info = 0.1`, `sigma_max_b = 5.0`, `p_hold_thresh = 25.0`, `p_hold_soft = 6.25`, `p_hold_ref = 12.5`, `n_consider = 1`, `e_cut = 2.0`, `gate_svf = 3.5`, `n_rej_antilock = 2`, `inf_antilock = 250.0`, `stand_apply_enabled = 1`, `kappa_stand = 2.5`, `c_cm = 2.0`, `p_stand_min = 0.45`, `min_blk_stand = 2`, `p_arm_hold = 0.5`, `sigma_spike = 0.25`, `pi_0 = 0.45`, `sigma_slab = 2.3`, `svf_strong_conf_min = 0.7`, `svf_clear_streak = 2`.)*

---

## 3. Track B Verdict: Continuous Post-GREEN `u_hat` Adaptation (`NO-GO`)

### 3.1 Physical Failure Mechanism: Soft-Tissue Wobble SNR Floor & Unresolvable Yaw-Engage Coupling

In the existing baseline (`C00`), once an edge passes `verify-instead-of-wipe`, `u_hat` is locked and stops accumulating ordinary motion. Only extreme multi-bout mismatches (`> 9 cm` across two `10 s`-separated bouts) trigger re-learning. While that freeze prevents `004611` (`~2-4 cm` gradual thigh shifts) from adapting, it guarantees that soft-tissue compliance noise never erodes an already calibrated `u_hat`.

Opening `u_hat` to continuous `1 Hz` post-GREEN `SIFt-RLS + ER-RLS` updates across all `43` Track B variants (`C01..C43`) exposed two coupled physical limits:
1. **Soft-tissue wobble SNR floor drags healthy straps off target:** Once a strap is within `~1-3 cm` of truth, the physical signal from a gradual `2-4 cm` shift sits inside the same dynamic residual band as flesh/clothing strap wobble (`105837` `8 Hz` side-steps, `004611`, `072652`) and moderate impact transients (`072652`, `102938`, `095834`). Continuous adaptation absorbed those unmodeled dynamics into `u_hat`:
   - `kpi4_e_strap_p95_cm` regressed `+1.451 cm` (`7.555 -> 9.006 cm` in `C35`).
   - On `105837` (reference `E4/E5 u1 = -10.003 / -12.432 cm`), `C35` pulled thigh `u1` *away* from truth (`-8.937 / -10.242` in `C00` -> `-8.515 / -9.125 cm` in `C35`; `105837 max 8.032 -> 9.942 cm`).
   - `004611 max` worsened (`5.841 -> 7.066 cm`), and `kpi7_poke_strap_pull_max_cm` degraded (`2.055 -> 2.299 cm` on `072652`, target `<= 0.5 cm`, while `102938` rose `0.00 -> 1.13 cm` and `095834` rose `0.00 -> 1.83 cm`).
   - Earlier unbounded variants (`C01..C25`) also demonstrated how easily `1 s` excitation spikes (`d_S ~ 2000`) wipe out memory (`beta_j -> 0.05`, erasing `95%` of `H_e` in 1 s at `072652 @ 3235.2 s`, `PokeMx = 3.92..6.78 cm`), and adding `use_1hz_bout_yaw_gate = 1` (`C29, C30, C32..C34`) misfired on `072652 @ 3236 s` (`PokeMx = 5.85..6.30 cm`). Bounding `d_epoch_cap = 120.0`, `beta_min_sift = 0.70`, `H_cap = 600/350`, and `lambda_inf = 5.0` fixed the catastrophic memory wipe (`PokeMx -> 2.299 cm`), yet still failed to beat `C00`.
2. **Unresolvable `yaw_engage_deg` coupling under single-threshold alignment:** Continuous post-GREEN `u_hat` estimation and continuous 2D yaw alignment (`dtheta_e`) trade one failure for another across every tested engagement threshold:
   - **Low `yaw_engage_deg = 6..22 deg` (`C04`, `C24`, `C36..C39`, `C42..C43`):** Soft-tissue compliance residuals trigger spurious `(u_p, dtheta_e)` co-rotation, twisting the aligned plane and overwriting healthy straps (`072652 max` jumped from `6.22 cm` to `11.78..13.70 cm`, `075537` up to `7.22 cm`, corpus `K4_p95` `10.86..11.52 cm`).
   - **High `yaw_engage_deg = 30.0 deg` (`C35`):** Shields `072652` (`5.936 cm`) and `075537` (`4.579 cm`) and aligns `+46 deg` drifted `234658` (`12.364 -> 6.908 cm`), **but** ignores real `15..29 deg` yaw mismatches (`dtheta_e = 0`). Continuous `SIFt-RLS` then projects `15..29 deg`-rotated horizontal accelerations directly into radial/lateral `u_hat`, pulling healthy straps off target (`230708` Euclidean `p95` jumped `5.823 -> 9.006 cm` and `max` jumped `7.731 -> 10.377 cm`, even as `axial max` dropped `5.022 -> 4.122 cm`). Lowering `yaw_engage_deg` to `10 deg` (`C36`) immediately dropped `230708 p95` back to `4.672 cm`, confirming the yaw-coupling diagnosis while breaking `072652` (`11.778 cm`).
   - **Pre-GREEN isolation (`yaw_post_green_only = 1` in `C36..C39`, `strict_pregreen_c00 = 1..2` in `C40..C43`):** Immediately broke `+46 deg` drifted `234658` back to `12.323..12.511 cm`.

### 3.2 Measured Before vs After (`44` Track B Candidates, `27` Captures)

#### Corpus KPIs

| CID | Description | Score | `K4_mu` (cm) | `K4_p95` (cm) | `K4_max` (cm) | `Ax_p95` (cm) | `Ax_max` (cm) | `AvgMu` (cm) | `AvgMx` (cm) | `R_lock%` (`n`) | `PkMx` (cm) | `SlpU` | `Dirty` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **`C00`** | Baseline parity (`2223b8294`) | **`19.347`** | `4.631` | **`7.555`** | `12.364` | `5.152` | `9.938` | `2.451` | `6.395` | `0.0% (0/6)` | **`2.055`** | `0` | `0` |
| **`C35`** | Best continuous (`H600/350 D120 B0.70 eng30`) | `20.605` | `4.516` | `9.006` | **`11.078`** | `4.656` | **`6.086`** | `2.290` | **`6.277`** | `12.5% (1/5)` | `2.299` | `0` | `20` |
| **`C28`** | `H200/120 D60 B0.80 lam3 Hi250` | `21.983` | **`4.486`** | `9.036` | `11.660` | `4.688` | `6.078` | `2.392` | `6.400` | **`16.7% (1/4)`** | `2.299` | `0` | `0` |
| **`C42`** | `C35 + strictPG_C00 + yawPG=1 eng=14` | `22.428` | `4.569` | `10.900` | `12.323` | **`4.265`** | `9.925` | `2.253` | `6.662` | `12.5% (1/5)` | `2.225` | `0` | `20` |
| **`C40`** | `C35 + strictPG_C00 (pokePre=0)` | `22.468` | `4.569` | `9.054` | `12.323` | `4.618` | `9.925` | `2.292` | `6.586` | `12.5% (1/5)` | `2.225` | `0` | `22` |
| **`C36`** | `C35 + yawPG=1 eng=10` | `24.283` | `4.516` | `10.906` | `12.511` | `4.931` | `10.113` | **`2.241`** | `6.735` | `16.7% (1/4)` | `2.299` | `0` | `19` |
| **`C04`** | `H120/70 lam3 Hi120 eng=8` | `62.896` | `4.556` | `11.499` | `13.172` | `4.312` | `6.098` | `2.474` | `6.770` | `0.0% (0/3)` | `3.915` | `0` | `0` |
| **`C24`** | Unified `eng=8` + `1HzYaw` | `106.201` | `4.387` | `11.464` | `13.701` | `4.346` | `6.690` | `2.656` | `6.930` | `0.0% (0/4)` | `5.602` | `0` | `63` |

#### Key Targets & Outliers (cm)

| CID | `004611` (`mu`/`mx`, `e4u1`/`e5u1`) | `025130` (`pk`) | `020547` (`mu`/`mx`) | `234658` (`mu`/`mx`, `ax`) | `214714` (`mu`/`mx`) | `105837` (`p95`/`mx`) | `230708` (`mu`/`p95`/`mx`) | `072652` (`mx`/`pk`) | `075537` (`mx`) |
|---|---|---|---|---|---|---|---|---|---|
| **`C00`** | `1.72`/`5.84`, `-6.19`/`-6.19` | `0.000` | `1.71`/`3.02` | `3.37`/`12.36`, `9.94` | `1.96`/`5.80` | `7.55`/`8.03` | `2.69`/`5.82`/`7.73` | `6.22`/`2.06` | `4.54` |
| **`C35`** | `1.49`/`7.07`, `-3.78`/`-4.54` | `0.018` | `1.70`/`3.06` | **`1.80`/`6.91`, `5.51`** | `1.91`/`6.15` | `6.23`/`9.94` | `2.49`/`9.01`/`10.38` | **`5.94`**/`2.30` | `4.58` |
| **`C36`** | `1.50`/`7.07`, `-4.23`/`-4.54` | `0.013` | `1.69`/`2.92` | `2.25`/`12.51`, `10.11` | `1.91`/`6.15` | `6.23`/`9.43` | `2.09`/`4.67`/`8.18` | `11.78`/`2.30` | `4.58` |
| **`C40`** | `1.48`/`7.07`, `-3.78`/`-4.55` | `0.017` | `1.68`/`3.05` | `2.09`/`12.32`, `9.93` | `1.89`/`5.63` | `6.22`/`9.09` | `2.55`/`9.05`/`10.42` | `5.89`/`2.23` | `4.54` |

*(Reference checks: in `004611`, offline `e4_ref_u1 = -5.281 cm`, `e5_ref_u1 = -5.824 cm`; in `074153`, `e4u1 = -10.712` in `C00` vs `-10.678 cm` in `C35` against reference `-12.484 cm`, with zero EIV collapse. Legend: `K4_mu`/`p95`/`max` = corpus max across recordings of per-recording KPI-4 Euclidean strap error mean/p95/max; `Ax_p95`/`Ax_max` = corpus axial lever-arm error p95/max; `AvgMu`/`AvgMx` = cross-recording average of per-recording KPI-4 mean/max; `R_lock% (n)` = strap re-lock recall (`>= 2.5 cm` shift windows locked / total windows); `PkMx` = `kpi7_poke_strap_pull_max_cm`; `SlpU` = unmatched false slip triggers; `Dirty` = 30 s cooldown dirty YAML persists; `e4u1`/`e5u1` = final left/right thigh axial `u_hat[1]`.)*

---

## 4. Two Clean Isolated Positive Findings Worth Adopting

Even though both monolithic architectural rewrites failed their global accuracy gates, the ablation design isolated two surgical improvements worth taking forward independently:

### 4.1 `quietStandDriftApply` Handoff on the Existing Unshrunk Baseline RLS

Comparing **`M04`** (`stand_apply_enabled = 1`) against **`M10`** (`stand_apply_enabled = 0`, identical ESKF parameters everywhere else) isolated the exact effect of applying learned drift during verified upright quiet standing (`!inSeatedMode && !hipWalkActive && (!svfBandOk || tstAcRms < 0.20)`, gated by quiet-stand dwell, minimum admitted blocks, and `targetSafeDeg` sync on exit):
- **`232252_p95`:** `44.337 -> 43.804 deg` (`-0.533 deg`) and **`232252_max`:** `51.694 -> 51.035 deg` (`-0.659 deg`).
- **Corpus `eyaw_upright_p95`:** `41.128 -> 40.130 deg` (`-0.998 deg`).
- **Corpus `eyaw_high_omega_p95`:** `35.021 -> 34.354 deg` (`-0.667 deg`).
- **Synthetic `qstand_chest_err_deg`:** `5.610 -> 5.020 deg`.
- **Clean control safety:** `234953_qstand_app = 0.000 deg`, `234953_zb = 0`, `qstand_hip_false_pull_deg = 0.000 deg`, `sit_stand_c0_max = 0.05003 deg` (`7e-5 deg` synthetic step).

**Recommended follow-up:** Pair `quietStandDriftApply` with the **existing unshrunk `3600 s` baseline RLS** (no `ER-RLS` fast forgetting, no Spike-and-Slab suppression), so `232252 WAIST +2.12 dpm` and `CHEST` drift are retained across walking and applied cleanly during quiet standing.

### 4.2 Upstream False `is_post_sit` Arm Pull Root Cause (`065729` / `232252` `targetZeroBleed`)

In `AutoHeadingRecovery`, `armWalkReleaseZero` (`k >= 7 && svf_band_ok && !is_post_sit && |ori_yaw| <= 3.2`) releases stale arm `SVF4` excursions back to zero during normal walking when orientation priors indicate low drift. In Track A, gating `armWalkReleaseZero` downstream with `armDriftBacked` trapped `GT = 0` arms that had picked up false upstream `is_post_sit` pulls (`!ori_agrees && cal_locked && svf_edge_valid && time_since_up_s <= 60.0 && t_info >= 340.0 && |svf_yaw| >= 15.0`), causing `232252 L_UA` to worsen from `12.09` to `20.16 deg`.

**Recommended follow-up:** Resolving arm `targetZeroBleed` (`065729` `11,322` frames, `232252` `4,428` frames, `031027` `5,066` frames) requires fixing the upstream `AutoHeadingRecovery` `is_post_sit` arm pull rather than suppressing the `60 s` walk release downstream.

---

## 5. Reusable Engineering Takeaways

### 5.1 Verified `0 B`-Alloc `6x6` Cyclic Jacobi Eigensolver (and `5x5` ESKF) on ARM64 JDK 17

Standalone JDK 17 microbenchmarks on DGX Spark ARM64 (`ThreadMXBean.getThreadAllocatedBytes` over `10,000 ticks x 9 edges/IMUs` after `20,000`-tick JIT warmup) proved that both dense small-matrix pipelines execute inside the `200 Hz` pose budget with strictly zero heap allocation:

- **Track B `6x6` Kernel (`jacobiSymmetricEigenN` + `solveSpdCholeskyInPlace` + `200 Hz` edge accumulators + `50 x 1 Hz` `BCLS + SIFt-RLS + ER-RLS` solves):**
  - **Allocation:** `allocDelta = 0 B` (PASS across `10,000` ticks x `9` edges + `50` 1 Hz solves).
  - **Fast-rate (`200 Hz`, `9` edges):** `mean = 1,840.0 ns/tick` (`1.840 us/tick`), `p95 = 1,792.0 ns`, `max = 101,760.0 ns`.
  - **Slow-rate (`1 Hz`, `9` edges `BCLS + Jacobi + SIFt + Cholesky`):** `mean = 59.58 us`, `max = 117.15 us`.
  - **Amortized & Peak:** `2.138 us/tick` amortized, peak 1 Hz tick `218.91 us`, total wall `22.90 ms`.
  - **Numerical Accuracy:** Matrix reconstruction (`V D V^T - A`), eigenvector orthogonality (`V^T V - I`), and Cholesky solve residuals all verified `< 1e-12`.
- **Track A `5x5` ESKF Kernel (`5x5` ESKF + generalized Joseph PSKF + Hann + `2048`-pt STFT + Spike-and-Slab):**
  - **Allocation & Latency:** `bytesAllocated = 0 B`, `nsPerTick = 2,757.4`, `usPerTick = 2.757` (`< 5.0 us/tick` gate).

**Direct adoption:** The flat-array `6x6` cyclic Jacobi kernel (`jacobiSymmetricEigenN` using pre-allocated `DoubleArray(36)` buffers) can cleanly replace allocating `commons-math3` `Array2DRowRealMatrix`, `EigenDecomposition`, and `CholeskyDecomposition` calls inside `OnlineTrackerPositionEstimator` without adopting `SIFt-RLS`.

### 5.2 Bit-Exact Offline Sweep Harness Parity Methodology

Evaluating `36` Track A candidates and `44` Track B candidates across `5.56M` hardware frames (`9.81 hr`) in minutes rather than hours relied on a strict two-stage parity protocol:

1. **Single-Pass JVM Cache Extraction:** Replay all `27` `.slimebin` captures once through `dist/slimevr.jar` (`198.0 s` total across `19` Spark workers, `0` failures, `108` binary/JSON cache files totaling `9.2 GB`), serializing fixed-stride `472 B/frame` Track A inputs + baseline states, `3.5 s` inference cycle inputs, `1280 B/frame` Track B `(a_f, K_f, ah_f, HMD)` inputs + baseline states, and skeleton metadata.
   - *Replay edge case uncovered:* `AutoHeadingRecovery.clearAutoHeadingCoreLocked()` in `dist/slimevr.jar` (`1dc83fb63`) does not zero `lastWorkerInferMs` on reset. Zeroing `lastWorkerInferMs = 0.0` immediately before `runInferenceCycleOnce` was required so `PAUSED_POSTURE` and `stationarySkip` (`inferMs <= 0.0`) classified identically during extraction.
2. **Parallel C99/C11 Shared-Library Sweeps with Mandatory `C00` Baseline Parity Gate:** Compile candidate evaluators (`gcc -O3 -shared -fPIC -Wall -Wextra`) and execute across `19` Spark cores (`118.41 s` for all `36` Track A candidates + synthetic suite; `35.76 s` for all `44` Track B candidates), enforcing exact `C00` parity against both the cached JVM streams and [etalon/baseline_shark_v1.json](../../etalon/baseline_shark_v1.json) before trusting any candidate delta:
   - **Track A `C00` Parity:** `max_frame_app_diff_deg = 4e-6 deg`; exact `0.0000` corpus diff on `eyaw_causal_p95` (`41.5549`), `eyaw_causal_max` (`51.6936`), `eyaw_high_omega_p95` (`34.3535`), `eyaw_high_omega_ch_p95` (`19.7365`), `edrift_rms` (`2.5907`), `bpcb_err_p95` (`5.1356`), `rlock_yaw_pct` (`22.801%`), `fp_hold_app` (`10.886`), `fp_hold_ah` (`0.794`), `fp_qstand_app` (`3.083`), and `fp_gaze_ah` (`4.037`); `0.0001` diff on `eyaw_upright_p95` (`37.2623` vs `37.2622`); and only expected `3.5-5 s` lazy-snapshot timing deltas on `zb_frames` (`46,944 (52 ev)` vs `48,725 (50 ev)`) and `fp_qstand_ah` (`0.000` vs `0.028`).
   - **Track B `C00` Parity:** `max_du_cm = 0.000000 cm` (`0` green/slip frame mismatches) against the cached JVM stream, and `max_per_rec_abs_diff = 0.000000` across every per-recording and corpus `kpi4`, `kpi6`, `kpi7`, and `kpi8` metric in `baseline_shark_v1.json`.

> **Live Spark Verification Addendum (`2026-11-30`):** Subsequent live Spark `27/27` 11-KPI SIL diff verification of the isolated Kotlin `quietStandDriftApply` + `isPostSitRescue` arm guard port also hit `37` live regressions (`065729` `+8.5 deg`, `103616 L_KNEE +8.3 cm`, `102938` new `R_TH` zero-bleed, and `074153`/`234953` quiet-stand false pulls). Both uncommitted edits were therefore reverted cleanly before shipping `alpha/v1 @ c99685053`.

## Live Spark Verification Addendum (2026-11-30)

- Implementing and running the two isolated Track A candidates (`quietStandDriftApply` + `k <= 6` `isPostSitRescue` arm guard) inside the real coupled Java server JAR on Spark (`27/27`, `9.81 hr`, `5,561,887` frames) produced `37` live regressions (`065729` reset error `+8.5 deg`, `120851` walking yaw `+3.0 deg`, `103616` `L_KNEE +8.3 cm`, `102938` new `R_TH` zero-bleed, and `074153`/`234953` quiet-stand false pulls). Both tweaks were therefore reverted cleanly and excluded from `alpha/v1 @ c99685053`.
