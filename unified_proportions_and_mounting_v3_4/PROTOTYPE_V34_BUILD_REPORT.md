# Prototype v3.4 Build & Verification Report

- **Date:** 2026-12-25
- **Scope:** Promoted offline calibration prototype (`unified_proportions_and_mounting_v3_4/`), spanning the evolution from `v3.1` (`Impl A/B/C`) -> `v3.3` (Phase 1) -> `v3.4` (Phase 2).
- **Environment:** Windows PC (`C:\Users\manok\anaconda3\python.exe`, `OMP=OPENBLAS=MKL=NUMEXPR=1`).
- **Final Independent `Model: "pro"` Review Verdict:** **`APPROVE`** (`0` blockers, `0` `FIX NEEDED`, `6` `ACCEPTED`, `L1/L4/L5 = PASS`, `14/14` unit invariants PASS, `70/70` cold end-to-end sweep `0` errors).
- **Companion Docs:** [README.md](README.md) (CLI, file inventory, parameter rationale), [UNIFIED_PROPORTIONS_AND_MOUNTING_V34_20261225.md](../results/research/UNIFIED_PROPORTIONS_AND_MOUNTING_V34_20261225.md), and [SHARK_IMU_MICROSCOPE_GEMINI.md](../SHARK_IMU_Microscope/gemini-version/SHARK_IMU_MICROSCOPE_GEMINI.md).

---

## 1. Evolution Summary (`v3.1 -> v3.3 -> v3.4`)

Prototype `v3.4` consolidates two disciplined engineering phases atop the `v3.1`/`v3.2` decoupled solver family (`Impl A`: `decoupled_v32 + p8_3d`; `Impl B`: `decoupled_v31_final`; `Impl C`: `prototype_v3_1_decoupled`), keeping every verified gain while honestly rejecting tempting ideas that broke clean recordings.

### Phase 1 (`v3.1 -> v3.3`: Consolidation, Speed & Arm/Drift Hygiene)
- **Zero-math-change speed & RAM hygiene:** Profiling overturned the assumption that `P8` was the bottleneck (`P8` was `< 1.5%` of runtime). Eliminating `74-94x` redundant `build_ctx` calls in `r11_flip_check.py` (caused by empty `{}` `segment_mask` defeating `is None` cache checks), skipping redundant Step-2 scans on `0` escapes, and removing dead `_build_jac_sparsity` in `r8_body_legs_solve.py` cut `R11` wall time by **`-64% to -76%`**, halved peak RSS on `447 s` captures (**`-50.6%`**, `4,035 -> 1,990 MB`), and passed `0.000000` bit-exact parity before any physics change.
- **Drift & zero-evidence hardening (`FIX-2`, `FIX-3`, `hc_yaw_obs`):** Removed the duplicate end-to-end linear rate row in `spline_t0` `PRIOR_DRIFT` (`FIX-2`), switched `SVF` drift gating to strict per-slot marginal `dc_val >= dc_thresh` (`FIX-3`), raised `_DEFAULT_P1_MIN_HC_YAW_INFO` to `5.0` with Bartlett inflation + `PRIOR_U_ISO`, wired `hc_yaw_obs` into `R12` (`PROVISIONAL_HOLD` on dead-still captures), disabled dead `PT_copl` when `p2a_lock_torso_tilt = True`, and switched Cycle `>= 1` FTS Pass A1 to direct `cauchy (2.5)` polish (`005400` FTS still runs 2 outer cycles because Cycle-0 Pass-2B updates `(l_head, l_neck)` and shifts `u_ch` by `8.27 mm > 2.0 mm`).
- **`R9` arm polish & mirror symmetry:** Preserved balanced sigmas (`0.50 / 0.045 / 0.75 / 0.16`), central-FD Jacobians, strict `pos_scale = 1.0` final pose polish in both `AM` and `FTS` (closing `Impl B`'s `pos_scale = 0.50` AM exit bug: `005400` AM `el3d` `6.41/6.86 -> 6.01/6.20 cm`, `091304` `l_ua` healthy at `31.3 / 32.0 cm`), and strictly-descent orthogonal-invariant collinear Aitken extrapolation (halving quiet `r9` down to `6.12 s` FTS / `3.64 s` AM with `0` `max_iter = 40` stalls). Dropped `X -> -X` arm mirror error from `Impl A`'s `0.1129 deg` (`FTS`) / `0.0175 deg` (`AM`) FAIL to **`0.0017 / 0.0040 deg` PASS** and tightened `040657 -> 040823` blind-transfer arm `dy_R` **`64x`** (`+0.383 / -0.574` -> **`+0.003 / +0.009 deg`**).
- **Opt-in OpenVR `tau` Slerp (`use_openvr_pose_lead_tau = False` default):** Zero-op (`0.0` diff) by default and on `SLIMEHR1`; when opted in on `SLIMEHR2` `005400` (`5 ms` scan grid with `> 0.15 s` dropout masking `+-2*dt2`), detects `HEAD = -35 ms, L/R_CTRL = -30 ms`, cuts `SVF_HEAD_CHEST` RMS **`-44.8%`**, tightens `ancR` `+2.18 -> +1.52 deg`, maintains `SO(3)` orthogonality `8.88e-16` over `246,840` matrices, tracks `max_abs_optical_tau_s` across all 3 optical slots for honest `r12["tau_locked_zero"]`, and keeps `R_lin` unprojected.

### Phase 2 (`v3.3 -> v3.4`: Observability Parity, Physical Slip Attribution & Long-Session Drift)
- **Step 2.1 (`R11`/`R12` `P8` + `w_S_unif` Parity & Shared Masked Bartlett):**
  - Closed the `dy = 180 deg` thigh-flip blind spot in `R11` via precomputed `build_p8_fast_scan_cache` / `eval_p8_dynamic_pair` (`54x` faster, `+973.8` normalized gain on `005400 L_TH` and up to `+5,652` across limbs, `<= 1.1e-13` parity vs exact `P8`, `0.0` upstream mutation).
  - Replaced legacy 1D `R6_KNEE` in `R12` with `P8`'s `6x6` dynamic Fisher matrix (`H_dyn`, Obs A1+A2+B) and froze both static mount blocks (`dy_cols | dxz_cols`) inside `sigma_global_deg`: unbent standing `005400_0_32s` now honestly reports `0/4` observed legs and `sigG = 281,712 deg` (`PROVISIONAL_HOLD`) instead of false `6/9` / `13.88 deg`, while active captures report `5/5 OBSERVED` (`1.60-3.22 deg`; `005400` tightens `2.4168 -> 2.0884 deg`, gauge nullspace `4.31e-18`, mirror parity `0.000109 deg`).
  - Unified `R8` and `R12` on one shared masked `bartlett_lag2_inflation` helper (`r8 is r12 = True`).
- **Step 2.2 (`R10` Physical Slip Attribution):**
  - Fixed three bugs in `_detect_svf_strap_slips`: gated on `min_glr >= 1.5` and `max_cusum >= cusum_h` with `_SLIP_MIN_WEIGHT_FRAC = 0.10` (removing the ungated `argmax(min_abs)` noise hunter that falsely chopped clean `HIP@85.13 s` on `user1_134508`), fixed inverted non-linear drift re-injection sign (`+np.degrees(dpsi_nl)`), and clamped excitation weight `w_d = min(a2_act, 25.0)` while keeping exact `a2_act` in the `dphi_raw` denominator.
  - Added yaw-invariant upright `_detect_gpcb_strap_slips` (`step >= 7.5 deg`, `within_med <= 2.5 deg`, `SNR >= 4.0`, peer + contralateral isolation `>= 4.5 deg`) using channel-isolated keys (`LEG_L/R`, `KNEE_L/R`, `SVF_*`) propagated into `p8_inputs["seg_ok_full"]`.
  - On `user1_134508`, eliminates `HIP@85.13 s` and cleanly attributes Squat #1 `R_TH` tilt slip (`11.38 deg`, SNR `11.59`, `t = 32.5 s`, `mask_side = pre`), improving FTS `rawFl` **`+8.0 cm`** (`-20.4 -> -12.39 cm`, pre-R10 `-21.6 -> -12.39 cm`) and `ancR` **`-0.55 deg`** (`+5.65 -> +5.10 deg`); also catches `user1_060210_sliced` late `+10.1 deg` `R_TH` shift, leaves static-mount `075400` (`z = 3.41`) cleanly unflagged (`NO-TRIGGER`), and holds **`0/28`** false slip alarms across `am18 + props10` (max clean `4.58 deg`).
- **Step 2.3 (Empirical Active-Noise Drift Gate, Brownian Knots, Jacobian Pruning & `R9` `083107` Bugfix):**
  - Added active-motion empirical noise gating (`sig_floor = 0.15 m/s^2`, shared masked Bartlett `g_ac`, `h_ratio >= 1.0`, `dC >= 0.75`, plus `2.5 deg` 1-step MAP span guard): resolves `user2_235908`'s fixed `0.25 m/s^2` noise overstatement (`0.151..0.156 m/s^2` active torso noise + `T^3` scaling at `184 s` causing `2.1-2.3x` Fisher deflation), recovering strictly `HIP` drift (`3.05 deg`, `ancR +0.59 deg` better in both FTS `-3.68 -> -3.09` and AM `-4.12 -> -3.53`) with **`0/30`** false unlocks across clean captures (high-G `040823` is a permanent sentinel: `h_ratio = 4.40`, `dC = 1.31`, blocked solely by `est_span = 2.404 < 2.5 deg`, `0.096 deg` margin).
  - Fixed a real `R9` bug that bypassed the `ARM_CHA` drift gate whenever `dur > 150 s`: extending the Fisher-ratio (`>= 2.0`) + `cha_dC` (`>= 1.5`) gate to `spline_t0` via `e_rate` projection eliminates fake `14.29 / 18.94 deg` arm drift on clean `363.7 s` `083107` (**`0.00 / 0.00 deg`**, FR `1.17 / 1.08`) while preserving genuine `82.26 / 26.44 deg` arm drift on `300 s` `reg_023041` (FR `3.46 / 3.77`, `cha_dC 4.98 / 3.23`).
  - Scaled Brownian spline knots smoothly with duration (`n_knots = clip(round(dur_s / 40.0) + 1, 2, 21)`, `sig_qbi * sqrt(mid_dt / 40.0)`, `3.0x` low-info curvature damping rather than `10x` rate damping so `FIX-2` holds to `4.44e-16`), improving `user2_001549` `792 s` (`nk = 21`) `ancR` `-1.31 -> -1.01 deg`.
  - Added bit-exact (`rel_err_H = 1.20e-16`, `max|dg| = 0.0`) pinned-drift Jacobian column pruning, speeding up quiet `447 s` by **`1.41x`** vs `v3.3` (`92.95 -> 65.93 s`).

---

## 2. Honest Falsifications & Deliberate Holds

1. **`r1_curved_bones = True` (`045455 waistLength` Falsification -> Default `False`):**
   - Earlier speculation attributed `Impl B`'s `+8.64 cm` `045455 waistLength` blowup to `Impl B`'s `-6.94 deg` `psi0` shift. Controlled live A/B on clean `v3.3` (`ancR = -0.92 / -0.96 deg`) disproved that hypothesis: enabling `bone_cols`-only `r1_curved_bones = True` directly blew up `045455 waistLength` **`+1.91 -> +7.98 cm` (`+6.07 cm`)** and `d_spl` `-0.14 -> -5.99 cm`, degrading `pRMS` on `4/4` `FTS` captures because stiff `R1_HEAD` (`sigma = 0.014 m`) absorbs small torso-pitch sway into `d_spl`. The switch remains clean with `0.0` `R12` parity, defaulted strictly to `False`.
2. **Step 2.4 Block-3 Crouch Damper (`g_min`) & Floor Balance -> Cleanly HELD (`Keep Opt0_base`):**
   - **Independent floor-truth proof (`225542` is genuinely negative `-3.5..-4.7 cm`):** Raw standing HMD height (`157.37 cm` vs Nikki `eye_canon = 160.42 cm`), head-pitch-corrected `pSole` (`-4.05 cm`), exact standing canonical FK (`fkSt = -3.46 cm`), sister capture `225832` (`fkSt = -4.36 cm`, `AM_canon = -5.59 cm`), and locked-bone `AM_canon` on `225542` (`-4.72 cm`) independently establish that the Dec-6 Guardian floor sat too high.
   - **Controller-on-floor shell-to-origin physical limit (logged):** Raw VR controller-on-floor touches are excluded as exact physical floor anchors because the tracked controller origin offset relative to the resting shell contact point (tip vs body vs grip center) is unknown and orientation-dependent.
   - **Hidden bias cancellation (`Case 2`):** Under locked bones (`AM`), damping `Sig28` squat over-curving (`g_min < 1.0`) improves floor accuracy on `28/28` captures (`10/10 props10` + `18/18 am18`). In free-bone `FTS`, however, baseline `Opt0_base` (`damper_gain = 1.0`) stays near zero floor error on normal captures via hidden cancellation between negative `Sig28` squat over-curving and `R2_LEG`'s positive rigid-pivot floor pull (`fix_fts_foot_shift_m = -0.05`). Damping `Sig28` alone unmasks `R2_LEG`'s pull, degrading **`6/9`** (`g_min = 0.85`) to **`9/9`** (`g_min <= 0.75`) clean non-`074619` `props10` setups and pushing `225542` further away from its true negative floor (`+0.32 -> +2.38 cm` at `g_min = 0.65`, error vs `fkSt(-3.46)` rising `3.78 -> 5.84 cm`). Fast pre-R10 ablations hid `225542`'s real post-R10 `+2.06 cm` degradation, reinforcing the rule to always evaluate full `R8+R10`.
   - **Per-recording FTS `g_min` optimization = `NO-GO`:** Sweeping `g_min in [0.15, 1.00]` (`0.15` being an empirical SHARK lower-bound constant) proved `g_min` is collinear with free bones and `y_floor` in `FTS`: `7/12` captures run away to boundary `0.15` or `1.00`, creating `3` false floor alarms (including clean `005400` jumping to `+8.38* cm`).
   - **Knee flexion invariance verified:** `cosK = dot(u_th, u_sh)` is `100%` `SO(3)` rotation-invariant to knees-in, knees-out, varus, and valgus stance geometry with a `19.9 deg` standing deadband (`cosK >= 0.94`).

---

## 3. Verification Scorecard (`14/14` Invariants, `70/70` Cold Sweep, Quiet Speedups)

### 3.1 Unit Invariants (`tests/run_unit_invariants.py` - `14/14 PASS`)

| # | Invariant | Status | Measured Proof |
|---:|---|---|---|
| 1 | `FIX-2` body & arm `PRIOR_DRIFT` at 1 sigma | **PASS** | body `err = 0.00e+00`; arms L/R `err = 2.22e-16` |
| 2 | `P8` `Ry` & `u_rt` invariance + `_p8_cache` | **PASS** | `Ry(37 deg) max = 2.83e-14 deg`; `u_rt = 0.0`; cache parity `0.0` |
| 3 | `FIX-1` `005400` `R1_HEAD` + `R9` cached vs rebuilt | **PASS** | `R1_HEAD max_diff = 0.0` (`False`/`True`), `R12 d_sigG = 0.0`, `R9 = 0.0` |
| 4 | Dead-still `hc_yaw_obs=False` pin & `005400_0_32s` | **PASS** | Dead-still `PROVISIONAL_HOLD` (`drift = 0.0`); `0_32s sigG = 281,712 deg` |
| 5 | `Slerp` `SO(3)` ortho, unproj `R_lin`, `SLIMEHR1` fallback | **PASS** | `246,840` mats `max|R^T R - I| = 8.88e-16`; `225542` fallback diff `0.0` |
| 6 | Strict import isolation (`16/16` core modules) | **PASS** | `0` violations, `0` forbidden imports pre- & post-run |
| 7 | `R11` synthetic 180-deg flip + active `segment_mask` | **PASS** | `L_SH` & `L_UA` `n_escapes = 1/1`, mut `0.0`, rec `0.0007 / 0.0003 deg` |
| 8 | `R9` arm active-set `lb`/`ub` symmetry | **PASS** | `n_iter = 3/3`, `ub_err = 0.0`, `lb_err = 0.0`, `sym_err = 0.0` |
| 9 | Step 2.1 shared masked Bartlett parity | **PASS** | `r8 is r12 = True`, 0%/70% white `1.9611 / 2.0804`, all-zero `1.0` |
| 10 | Step 2.1 `R11` `P8` `dy = 180` thigh flip & fast cache | **PASS** | fast vs exact `P8` `5.68e-14`, `L_TH` `n_escapes = 1`, gain `+973.8`, mut `0.0` |
| 11 | Step 2.1 `R12` `P8` FIM gauge & `005400_0_32s` | **PASS** | nullspace `4.31e-18`, `005400` `4/4` legs, `0_32s` `0/4` legs, mirror `0.000109 deg` |
| 12 | Step 2.2 `R10` synthetic slips + `p8_inputs["seg_ok_full"]` | **PASS** | 15-deg yaw `L_TH` (`13.91 deg`, GLR `28.0`); 12-deg tilt `R_TH` (`12.59 deg`, SNR `8.52`, `4,750` frames excluded in `P8`, `L_TH/L_SH/HIP/CHEST` 100% unmasked); const 10-deg `0` FA |
| 13 | Step 2.3 multi-knot `FIX-2` (`nk = 6..21`) & Jac pruning | **PASS** | `FIX-2 max_err = 4.44e-16`, rebuild `0.0`, Jac `rel_err_H = 1.20e-16`, `dg = 0.0` |
| 14 | Step 2.3 `R9` `spline_t0` `ChA` Fisher/dC gate | **PASS** | Zero-drift 1.5/6.0 dpm blocked (`0.0 deg`); injected 60-deg `L_UA` unlocked (`27.2 / 0.0 deg`) |

### 3.2 Cold `70/70` End-to-End Verification (`22` Stage-1 + `48` Stage-2, `0` Errors, Zero Cache)

| Cohort / Gate | Impl A | Impl B | Impl C | v3.3 P1 | **v3.4 P2** |
|---|---:|---:|---:|---:|---:|
| `005400` FTS `tau=0` `psi0_R` / `ancR` (deg) | +1.105 / +2.179 | +1.382 / +2.456 | +3.480 / +4.554 | +1.105 / +2.179 | **+1.105 / +2.179** |
| `005400` FTS `tau=0` `B1-5 RMS` / `pRMS` | 0.985 deg / 1.958 cm | 2.974 / 2.047 | 2.193 / 1.918 | 0.985 / 1.958 | **0.985 / 1.958** |
| `005400` FTS `tau=0` `geoNR B7 / A9` (deg) | 2.978 / 4.211 | 2.494 / 3.396 | 1.909 / 5.616 | 2.978 / 4.169 | **2.978 / 4.169** |
| `005400` FTS `tau=0` `R12 sigG` (deg) | 2.4168 | 2.4110 | 1.5885 | 2.4168 | **2.0884** |
| `005400` FTS `tau_openvr` `psi0_R` / `ancR` (deg) | +0.485 / +1.543 | +0.884 / +1.958 | +3.335 / +4.393 | +0.467 / +1.525 | **+0.467 / +1.525** |
| Mirror `X -> -X` FTS Body / Arm (deg) | 0.0002 / 0.1129 FAIL | 0.0002 / 0.0054 | 0.0000 / 0.0016 | 0.0002 / 0.0017 | **0.0002 / 0.0017 PASS** |
| Mirror `X -> -X` AM Body / Arm (deg) | 0.0002 / 0.0175 FAIL | 0.0002 / 0.0019 | 0.0000 / 0.0012 | 0.0002 / 0.0040 | **0.0002 / 0.0040 PASS** |
| Gaze `+-15 deg` max `|d_psi0|` (deg) | 1.4919 | 2.0628 | 0.2374 | 1.4919 | **1.4919** |
| Floor `-10..+10 cm` slope / `psi0_R` span | 0.9960 / 0.002 deg | 0.9974 / 0.147 | 0.9961 / 0.019 | 0.9960 / 0.002 | **0.9960 / 0.002 deg** |
| `005400_0_32s` `AM_canon` (`R12`) | HOLD (`13.88`, `6/9`) | HOLD (`11.84`, `6/9`) | HOLD (`21.48`, `2/9`) | HOLD (`13.88`, `6/9`) | **HOLD (`281,712`, `2/9`)** |
| `props10` FTS `med |ancR|` / `pRMS` / `|waE|` | 1.829 / 1.804 / 1.893 | 4.300 / 1.954 / 3.610 | 2.971 / 1.774 / 2.129 | 1.829 / 1.804 / 1.893 | **1.829 / 1.804 / 1.893** |
| `props10` AM `med |ancR|` / `el3d` | 1.902 / 5.013 | 4.564 / 5.278 | 2.928 / 5.189 | 1.902 / 5.011 | **1.902 / 5.011** |
| `am18` `med |ancR|` / `|hipCh|` / `el3d` | 0.933 / 1.402 / 4.473 | 2.222 / 1.277 / 4.731 | 1.909 / 0.608 / 4.662 | 0.933 / 1.402 / 4.474 | **0.933 / 1.402 / 4.474** |
| Transfer `040657->040823` `B7 az` / `arm dy_R` L,R | 4.633 / +0.383, -0.574 | 6.718 / +0.022, -0.019 | 6.836 / +0.024, -0.037 | 4.633 / +0.003, +0.009 | **4.633 / +0.003, +0.009** |
| `user1_134508` FTS `ancR` / `rawFl` | +5.65 / -20.4 cm | +12.07 / -21.2 cm | -3.71 / -7.4 cm | +5.65 / -20.4 cm | **+5.10 / -12.4 cm** |
| `user1_134508` AM `ancR` / `rawFl` | +5.20 / -8.1 cm | +12.30 / -9.7 cm | -3.93 / -6.6 cm | +5.20 / -8.1 cm | **+4.66 / -7.5 cm** |
| `user1_060210` `447 s` AM `ancR` / `maxDr` | -4.03 / 14.60 | -4.34 / 15.72 | -5.36 / 16.64 | -3.56 / 15.69 | **-3.59 / 15.63** |
| `user2_235908` FTS `ancR` / `maxDr` | -3.68 / 0.00 | +0.50 / 0.00 | -1.08 / 4.03 | -3.68 / 0.00 | **-3.09 / 3.05 (HIP)** |
| `user2_235908` AM `ancR` / `maxDr` | -4.12 / 0.00 | +1.12 / 0.00 | -1.12 / 4.03 | -4.12 / 0.00 | **-3.53 / 3.05 (HIP)** |
| `user2_001549` `792 s` AM `ancR` / `maxDr` | -1.42 / 22.16 | -6.98 / 22.88 | -1.96 / 22.90 | -1.31 / 22.86 | **-1.01 / 22.43 (`nk=21`)** |

Additional long-session `R9` checks: `083107` (`363.7 s` clean 9T wear) drops from fake `14.3 / 18.9 deg` arm drift to **`0.00 / 0.00 deg`**, while `reg_023041` (`300 s` genuine drift) retains **`82.26 / 26.44 deg`**. Full 14-worker LPT cold sweep wall-clock: **`217.55 s` (`3.63 min`)** vs `v3.3 P1` `247.28 s` (`4.12 min`) and the earlier 3-way 4-worker sweep `1,687.18 s` (`28.12 min`, **`7.76x`**).

### 3.3 Quiet 1-Worker Cold Latency & Peak RSS

| Benchmark | Impl A (s) | Impl C (s) | v3.3 P1 (s) | **v3.4 P2 (s)** | vs Impl A | vs v3.3 P1 | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `005400` FTS | 28.30 | 29.36 | 18.45 | **16.87** | **1.68x** | **1.09x** | 825 |
| `005400` AM_canon | 23.89 | 26.29 | 13.77 | **12.78** | **1.87x** | **1.08x** | 823 |
| `user1_060210` `447 s` AM_meta | 137.05 | 94.66 | 92.95 | **65.93** | **2.08x** | **1.41x** | 2,026 (`-50.6%` vs S0 `4,035 MB`) |
| `user2_001549` `792 s` AM_meta (`nk=21`) | 193.20 | 129.85 | - | **128.59** | **1.50x** | - | 3,465 |

---

## 4. Independent `Model: "pro"` Audit Catches

Three real defects were caught by independent `Model: "pro"` reviews across Phases 1 and 2, each fixed surgically and locked down with a permanent unit invariant:

1. **`R9` flat-valley LM stall (Phase 1):** Initial `decoupled_r9` hit `max_iter = 40` on `005400 AM` along a 1D curved `(dy, dx, dz)` valley where `H_gn` overestimated curvature `~4.5x`. Fixed via strictly-descent collinear Aitken extrapolation, projected `g_inf` + `flat_streak >= 3`, `_eval_arm_carry_vec` caching, and skipping redundant `pass_final_pose` when `max_d_bone_mm <= 0.25 mm` (`0` stalls, mirror `0.0017 / 0.0040 deg PASS`).
2. **1-character `at_ub` sign typo (Phase 1 hunk re-review):** Caught `at_ub = (x >= ub + 1e-12)` instead of `ub - 1e-12` in `r9_arms_solve.py`. Fixed immediately and locked down with Invariant #8 (`lb_ub_symmetry_err = 0.0`).
3. **Cross-step `R10 -> P8` leg-mask leak (Phase 2 review, `L1.6`/`L4.2`/`L5.1`):** Because `R10` intentionally omits raw sensor keys (`"R_TH"`) to avoid wiping `ok_lower_base` on the contralateral leg, `p8_inputs["seg_ok_full"]` in `_build_problem_context` (`r8_body_legs_solve.py`) missed `LEG_L/R` and `KNEE_L/R` masks during `R8` re-solve, `R11`, and `R12`. Intersected `_seg_ok("LEG_L") & _seg_ok("KNEE_L")` for `L_TH`/`L_SH` and `_seg_ok("LEG_R") & _seg_ok("KNEE_R")` for `R_TH`/`R_SH` at that single site, added Invariant #12 Case B (`4,750` masked frames excluded in `P8`, `100%` unmasked on contralateral/torso), and cold re-verified all `22/22` `resolved_r8 = 1` jobs plus clean `005400` (`16/23` `0.000000` bit-identical; `7/23` leg-masked jobs updated cleanly, `props10`/`am18`/`transfer` aggregates `0.0000` unchanged) -> Final `Model: "pro"` verdict: **`APPROVE 0/0`**.

---

## 5. Remaining Physical Limits & Parked Phase-3 / Kotlin-Port Items

- **Step 2.4 Joint Fix (Phase 3):** Pair the dimensionless 3D knee-flexion `Sig28` crouch damper (`g_min`) with replacing `R2_LEG`'s rigid horizontal contact pivot with a soft random-walk pivot (`TridiagVarPro`, `c_xz(t)`). Removing both cancelling biases together targets `074619`'s false floor alarm and `waistLength` bias without degrading normal clean `props10` setups or pushing `225542` away from its true negative floor.
- **Confirmed Physical Limits (Not Buggy Code):**
  - **3-DOF torso/spine tilt wall:** Pure-IMU kinematics have zero instantaneous rotational equality across `HIP -> WAIST -> CHEST`, so torso tilt stays gravity-locked (`p2a_lock_torso_tilt = True`).
  - **Floor-free stature anchor & controller-on-floor shell offset:** Exact standing height cannot be recovered floor-free without an explicit height or floor anchor, and controller floor touches carry unknown shell-to-origin offsets.
  - **`dy_UA` standing nullspace:** Straight-hanging upper arms lack axial-roll observability until bent-elbow motion occurs.
  - **Bend-free walking fallback:** Clean fallback path when a calibration capture contains walking without sagittal torso bends (`R8`/`R12`).
- **Production Port to Kotlin `SlimeVR-Server` (`alpha/v2`):** Port the verified `v3.4` architecture (`R1..R12`, `P8` leg solver + `R11`/`R12` parity, `R10` `g_pcb` + `SVF` attribution, Step 2.3 drift gating + `R9` `ARM_CHA` Fisher gate + Jacobian pruning) into `SlimeVR-Server`'s acyclic `Calib*.kt` bricks under `-Xmx128M` heap bounds and full Tier-3 JUnit + Spark continuous gates.
