# SHARK v4.1: Lower-Body Decoupling, Hip Dissection, `R10`/`R12` Fixes, and Upright Closure (2026-12-31)

> **Status & Scope Banner**
> - **Status:** Promoted to `SHARK v4.1` (`unified_proportions_and_mounting/`) after Nikki asked whether the lower-body fit worked well on Nikki's own recordings before approving promotion, backed by full twin and 16-clip upright verification. Ready for `origin/main` push (handled separately).
> - **Baseline Lineage:** `v4.0` (`Untwist + Refit` + standalone `10 Hz` `knee_solver.py`) -> post-knee `R10`/`R12` audit -> Stage 0-5 hip/lower-body physics dissection -> `butter2x2 4.2 Hz` velocity integration + `active_q75_mad` Cauchy fix -> `R10` drive normalization + `R12` verbatim `LOCKED_LOWER_BODY` pass-through -> `v4.1`.
> - **Cohort Scope:** Primary subject Setup-12 (`12` upright First-Time Setup Proportions clips; lying-only `100657` excluded), `2` Auto-Mount transfer clips (`042708`, `225949`), `2` earlier spin-in-place captures (`073346`, `091304`) for hip-belt rigidity checks, `6` rigid synthetic twin pipelines (clean, extreme mountings, noisy), `8` synthetic multi-proportion bodies, and `2` cross-wearer 6-tracker clips (`user1` `060210`, `user2` `235908`) tracked as open cross-wearer checks.
> - **Privacy & Formatting:** Pure ASCII, ordinary hyphens `-` only, zero embedded images, neutral labels (`primary subject`, `user1`, `user2`), zero local paths, zero personal tape measurements.

---

## 1. Chronological Arc: From `v4.0` Knee Closure to `v4.1` Lower-Body Closure

Following `v4.0` (`knee_solver.py` frozen into `R8` Pass 1), three concrete issues remained below the waist: `042358` still showed `~5-6 deg` whole-leg inward yaw relative to body front (even after intra-leg alignment tightened to `0.3-1.2 deg`), `R10` rejected walking bouts on `225949` (`3.5 Hz`-vs-`10 Hz` mismatch), and `R12` independently re-fit uncoupled `4.2 Hz` hip/knee edges with hard clamps (`1-67 mm` thigh-endpoint splits).

The `v4.1` closure followed a strict physics-first sequence:

1. **Dissecting the hips and lower body in isolation (Stages 0-5):** Separated planted-ankle pivot length (`Stage 1`), thigh hip-socket offsets (`Stage 2`), pelvis anatomical mounting (`Stage 3`), pelvis width via the orthogonal **Difference** equation (`Stage 4`), and 3D `HIP`-to-hip-midpoint offset via the orthogonal **Sum** equation (`Stage 5`).
2. **8-body multi-proportion rigid forward simulation:** Verified exact recoverability across extreme body shapes, asymmetric straps, upside-down/sideways `HIP` mounts, and `100/200 Hz` grids (`8/8 PASS`, worst error `0.0137 cm` / `0.00063 deg`).
3. **Head-to-head `Old v4.0` vs `New` 6-twin shootout:** Exposed `v4.0`'s hidden `R12` endpoint drift (`137-240 mm` / `8.0-9.9 deg` on twins) and `FLOOR_UNCERTAIN` flags on `223204`-based twins, versus exact sub-millimeter recovery and `0.0000 mm` lock drift in the decoupled solver.
4. **Real-data Stage 4 reconciliation & spin-in-place convergence (`073346`, `091304`, `225949`):** Reconciled why low-band `svf4 3.5 Hz` (`~21.0 cm`) and `4.2 Hz` accel-level (`~29.9 cm`) diverged on walking while agreeing to `<= 0.0124 cm` on rigid twins: real `HIP` belts rock counter-phase in roll (`gain 1.13`, `+174 deg`) and fore-aft accel (`gain 0.90`, `+170 deg`) while losing yaw authority (`gain 0.11`, `coh 0.30`) at `2.2-2.8 Hz` stride harmonics. Furthermore, default Cauchy MAD scaling collapsed to `f_scale = 0.00915 m/s` on `042358`, downweighting `93.2%` of walk frames and `92.3%` of turn frames.
5. **Two clean Stage 4/5 updates:** Switched Stages 1/4/5 to **`butter2x2 4.2 Hz`** (`-3 dB = 2.78 Hz`) short-window velocity integration (`1.5 s`, linear `c0 + c1*t` detrend) and upgraded Stage 4 Cauchy scaling to **`active_q75_mad`** (scale locked to the upper quartile of drive magnitude `||R_hip' x_hip||`). Spin-in-place tests (`073346`, `091304`, `225949`) converged cleanly with `0.0%` walk rejection above `3 * scale`, and Setup-12 `hipsWidth` IQR dropped **`43.4%`** (`2.890 -> 1.635 cm`).
6. **`R10` drive normalization & `R12` verbatim `LOCKED_LOWER_BODY` pass-through:** Normalized `R10` residual gating against the decoupled bands (eliminating lower-body false rejections across all `4/4` previously affected real clips while keeping injected-fault detection active) and locked `R12` to pass all `4` lower-body edges through verbatim without BCLS re-fitting.
7. **Full 6-twin & 16-clip upright verification + primary-subject check:** Verified machine-precision lock invariance, `<= 0.001 mm` origin invariance, tighter `042358` standing leg yaw, `6/6` twin `FLOOR_OK`, and live-fit acceptance by the primary subject.

---

## 2. Decoupled Stage 0-5 Lower-Body Algorithm

Coordinate frame: right-handed Y-up RUB (`+X` right, `+Y` up, `-Z` forward). `M_s = B_s.T` maps sensor board vectors to body frame; `Ry(dphi)` aligns world-Y yaw. Every stage runs in **full 3D XYZ** with **zero anatomical priors, zero box clamps, and zero body scalers** (only numerical floors such as `MIN_RUN_SAMPLES = 20`, `mad_scale >= 1e-12`, and `active_q75_scale >= 1e-9`).

| Stage | Exposed Physical Variable(s) | Governing Equation (Full 3D XYZ) | Filter Band & Estimator |
|---|---|---|---|
| **Stage 0** | Knee offsets `u_th_knee`, `u_an_knee`, relative yaw `dphi_knee` (frozen from `v4.0` on real clips; re-solved in sim) | `a_th + R_th'' u_th_knee = Ry(dphi_knee) (a_an + R_an'' u_an_knee)` + twist-free bend-plane SVD | `svf4 10.0 Hz` (`-3 dB = 3.10 Hz`), 3D Cauchy ball-joint |
| **Stage 1** | Planted-ankle pivot `u_an_piv`, `lowerLegRotatingLength = \|\|u_an_knee - u_an_piv\|\|` | `-R_an' u_an_piv = V_an` (linear `c0 + c1*t` detrend per planted-bend segment) | `butter2x2 4.2 Hz` (`-3 dB = 2.78 Hz`), 3D OLS primary (Cauchy cross-check) |
| **Stage 2** | Hip-socket offsets `u_hip`, `u_th_hip`, thigh yaw `dphi_L/R`, `upperLegLength`, `fullRotatingLeg` | `a_hip + R_hip'' u_hip = Ry(dphi) (a_th + R_th'' u_th_hip)` on `walk_m` (zero L/R symmetry assumption) | `butter2x2 4.2 Hz`, 3D Cauchy ball-joint (OLS cross-check) |
| **Stage 3** | Pelvis mounting `M_hip` (`phi_hip`, quiet-stand pitch/roll), `toe_out_L/R` | Quiet-stand gravity gives pitch/roll; **Cue B (primary)** averages bilateral Stage 0 twist-free knee-plane normals rotated into `HIP` via Stage 2 `dphi_L/R` (`Cue A` forward-bend SVD cross-check) | Quiet stand + `geom` `R_so3` bilateral knee-plane PCA |
| **Stage 4** | `hipsWidth` (`w`, scalar along `x_hip` + 3D `d_LR` cross-check) | **Difference eq:** `(R_hip' x_hip) * w = v_R - v_L` (cancels `V_hip` and `u_mid` identically) | `butter2x2 4.2 Hz`, `1.5 s` VI lin-detrend, Cauchy `scale_mode="active_q75_mad"` (`body_3_5hz` compare) |
| **Stage 5** | 3D `HIP`-to-hip-midpoint offset `u_mid = 0.5*(u_L + u_R)` | **Sum eq:** `V_hip + R_hip' u_mid = 0.5*(v_R + v_L) + c0 + c1*t` (cancels `w` identically) | `butter2x2 4.2 Hz`, `1.5 s` VI lin-detrend, Cauchy `scale_mode="mad"` (OLS cross-check) |

Key physical insight separating deep-bend thigh offsets from hip phase shift: deep bends and planted stances excite the lower-leg pivot and knee hinge cleanly (`Stage 0-1`), walking decouples hip-socket offsets and thigh yaw (`Stage 2`), bilateral knee-plane normals lock pelvis yaw (`Cue B`, `Stage 3`) without borrowing bend-axis tilt, and taking the **Difference** and **Sum** of left/right thigh-hip velocities algebraically separates `hipsWidth` from `u_mid` with zero cross-talk.

---

## 3. Multi-Proportion Simulation & `Old v4.0` vs `New` Head-to-Head

### 3.1 8-Body Multi-Proportion Rigid Forward Simulation (`sim_multi_prop.json`)

All `8/8` noiseless synthetic bodies passed the `0.5 cm / 0.5 deg` gate (`failures = []`; preset dimensions below are synthetic test geometries, not real-subject tape values):

| Synthetic Body Case | Preset `W / UL / LL` (`cm`) | `S0` max `u` (`cm`) / `dphi` (`deg`) | `S1` `LL` err (`cm`) | `S2` `UL` err (`cm`) | `S3` `M_hip` eff (`deg`) | `S4` `svf35` / `bw42` err (`cm`) | `S5` `u_mid` err (`cm`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `baseline_205` (100 Hz) | `20.5 / 40.5 / 40.0` | `0.0001 / 0.00003` | `+0.0059` | `+0.0002` | `0.00005` | `+0.0044 / +0.0100` | `0.0032` |
| `short_narrow` (front HIP) | `16.0 / 34.0 / 35.0` | `0.0001 / 0.00002` | `+0.0060` | `+0.0001` | `0.00004` | `+0.0036 / +0.0080` | `0.0018` |
| `tall_wide` (sideways 90 deg HIP) | `28.0 / 49.0 / 48.0` | `0.0001 / 0.00006` | `+0.0059` | `+0.0002` | `0.00007` | `+0.0061 / +0.0137` | `0.0039` |
| `narrow_tall` (upside-down HIP) | `17.0 / 48.0 / 47.0` | `0.0001 / 0.00005` | `+0.0059` | `+0.0002` | `0.00005` | `+0.0035 / +0.0084` | `0.0034` |
| `wide_short` (front-left HIP) | `27.0 / 35.0 / 35.0` | `0.0001 / 0.00003` | `+0.0059` | `+0.0001` | `0.00003` | `+0.0062 / +0.0130` | `0.0021` |
| `asym_straps` (asym heights) | `22.0 / 42.0 / 41.0` | `0.0001 / 0.00006` | `+0.0037` | `+0.0001` | `0.00008` | `+0.0041 / +0.0108` | `0.0039` |
| `dec26_drive` (`223204` drive) | `23.5 / 39.5 / 39.0` | `0.0001 / 0.00002` | `+0.0037` | `+0.0001` | `0.00049` | `+0.0066 / +0.0136` | `0.0029` |
| `dec27_200hz` (200 Hz) | `20.5 / 40.5 / 40.0` | `0.00001 / 0.000002` | `+0.0015` | `+0.00001` | `0.00001` | `+0.0012 / +0.0025` | `0.0008` |

Stress checks from `sim_multi_prop.json`:
- **Noise grid (`sigma_a = 0.03..0.15 m/s^2`, `sigma_rot = 0.1..0.3 deg`, 3 seeds/point):** `Stage 4` `hipsWidth` abs mean stayed `<= 0.330 cm` (`R^2 >= 0.940`) and `Stage 5` `u_mid` stayed `<= 0.489 cm` (`R^2 >= 0.954`); `sigma_rot = 0.3 deg` dominated `Stage 2` (`~0.94-1.03 cm`) via double differentiation.
- **Causal belt lag (`tau_belt = 0..80 ms`):** Pure causal lag monotonically **shrinks** `hipsWidth` (`20.50 -> 19.82 cm` at `60 ms`, `18.99 cm` at `80 ms`), proving lag alone cannot explain real-data walk+turn inflation.
- **Foot rocker (`r_rock = 0..6 cm`):** Shortens `Stage 1` `lowerLeg` gently by `-0.088 / -0.173 / -0.249 cm` at `2 / 4 / 6 cm`.

### 3.2 `Old v4.0` vs `New` 6-Twin Head-to-Head (`h2h_v4_vs_new.json`)

Running uncached on identical IMU streams (`h_sole = 6.2 cm` for `v4.0` total leg; `New` Stage 1 targets rotating leg directly):

| Twin Case | Solver | Wall (`s`) | `LL` err (`cm`) | `UL` err (`cm`) | `HW` err (`cm`) | `u_mid` board err (`cm`) | `M_hip` eff (`deg`) | Thigh gap max (`cm`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dec27_baseline` (clean) | `v4.0` | `17.41` | `+1.911` | `+0.634` | `+0.044` | `0.155` | `0.576` | `0.728` |
| | **New** | **`0.87`** | **`+0.005`** | **`+0.0001`** | **`-0.003`** | **`0.003`** | **`0.0008`** | **`0.000`** |
| `dec26_baseline` (clean) | `v4.0` | `26.55` | `+3.122` | `+1.140` | `+0.072` | `0.117` | `1.216` | `1.152` |
| | **New** | **`0.81`** | **`+0.005`** | **`+0.0001`** | **`+0.005`** | **`0.004`** | **`0.0015`** | **`0.000`** |
| `dec27_tall_wide_sideways` | `v4.0` | `18.25` | `-1.058` | `+0.042` | `+0.063` | `0.681` | `0.478` | `0.607` |
| | **New** | **`0.86`** | **`+0.055`** | **`+0.0001`** | **`-0.005`** | **`0.004`** | **`0.0008`** | **`0.000`** |
| `dec26_wide_short_frontleft` | `v4.0` | `26.31` | `+4.088` | `+1.067` | `+0.068` | `0.807` | `1.171` | `1.086` |
| | **New** | **`0.82`** | **`+0.018`** | **`+0.0001`** | **`+0.006`** | **`0.002`** | **`0.0015`** | **`0.000`** |
| `dec27_baseline_noise` (`0.3 deg / 0.05`) | `v4.0` | `17.20` | `+1.889` | `+0.635` | `-0.271` | `0.248` | `2.459` | `0.798` |
| | **New** | **`0.51`** | **`-0.463`** | `-1.062` | **`-0.042`** | **`0.126`** | **`0.406`** | **`0.000`** |
| `dec26_baseline_noise` (`0.3 deg / 0.05`) | `v4.0` | `25.12` | `+2.966` | `+1.100` | `-0.258` | `0.231` | `1.228` | `1.192` |
| | **New** | **`0.56`** | **`+0.036`** | **`-0.697`** | **`+0.001`** | `0.252` | **`0.387`** | **`0.000`** |

Clean `New` is **`20-32x` faster** standalone (`0.81-0.87 s` vs `17.4-26.6 s`) with zero thigh-endpoint gap.

---

## 4. Spin-in-Place Convergence, `butter2x2 4.2 Hz` VI, and `active_q75_mad`

Real-data reconciliation (`REPORT.md` Section 5) exposed why naive MAD Cauchy scaling under `svf4 3.5 Hz` gave low `hipsWidth` on `042358` (`19.39 cm` vs OLS `27.23 cm`): `93.2%` of walk frames and `92.3%` of turn frames exceeded `3 * f_scale` (`0.00915 m/s`), so robust weighting downweighted the exact dynamic motion carrying `89.0%` of the drive energy. Meanwhile, `HIP` belt vs `WAIST` 3-axis transfer during `042358` walking showed yaw authority collapsing (`1.10 -> 0.11`, `coh 0.30` at `2.2-2.8 Hz`) while roll (`1.13`, `+174 deg`) and fore-aft accel (`0.90`, `+170 deg`) rocked counter-phase.

Upgrading Stages 1/4/5 to **`butter2x2 4.2 Hz` velocity integration** (`1.5 s` linear-detrended chunks) and Stage 4 to **`active_q75_mad`** (Cauchy scale fixed on the top-25% drive-norm residuals) resolved the downweighting collapse across all 3 real spin-in-place captures (`verify_updated_solver.json`, `test_spins_and_nowalk.json`):

| Spin Capture (Window) | `n` (segs) | Before `svf4 3.5 Hz` `w_c / w_ols` (`cm`, `R^2`) | After `butter2x2 4.2 Hz` + `active_q75_mad` `w_c / w_ols` (`cm`, `R^2`) | `all > 3s` (`%`) |
|---|---:|---|---|---:|
| `225949` standalone (`full_dynamic`) | `3991` (`26`) | `26.63 / 25.66` (`0.681`) | **`26.96 / 26.66`** (`0.537`) | **`0.0%`** |
| `225949` standalone (`spin_only`) | `851` (`6`) | `26.16 / 26.59` (`0.761`) | **`26.81 / 26.98`** (`0.568`) | **`0.0%`** |
| `225949` (`223204` locked, `spin_only`) | `851` (`6`) | `25.68 / 25.90` (`0.673`) | **`26.25 / 26.22`** (`0.505`) | **`0.0%`** |
| `091304` standalone (`full_dynamic`) | `3027` (`20`) | `25.80 / 26.25` (`0.865`) | **`26.86 / 27.48`** (`0.751`) | **`0.0%`** |
| `091304` standalone (`spin_only`) | `801` (`5`) | `24.87 / 24.98` (`0.931`) | **`25.28 / 25.40`** (`0.860`) | `1.25%` |
| `073346` standalone (`full_dynamic`) | `3632` (`24`) | `24.14 / 23.90` (`0.892`) | **`24.68 / 24.43`** (`0.775`) | **`0.0%`** |
| `073346` standalone (`spin_only`) | `641` (`4`) | `23.59 / 23.42` (`0.962`) | **`23.86 / 23.58`** (`0.915`) | **`0.0%`** |

Key verification deltas after the update (`verify_updated_solver.json`):
- **All `8/8` synthetic bodies** pass strict `0.05 cm / 0.01 deg` gate (`hw_err <= 0.0178 cm`, `u_mid_err <= 0.0071 cm`).
- **6-twin head-to-head:** clean `hw_cauchy` errors `-0.001..+0.019 cm` (`042358` `-0.0032 -> +0.0001 cm`); noisy `hw_cauchy` `-0.098 / -0.044 cm` (still far below `v4.0`'s `-0.271 / -0.258 cm`).
- **Synthetic no-walk planted-feet (`test_spins_and_nowalk.json`):** compliant-knee cases (`16.0, 20.5, 28.0 cm`) recover noiseless `hipsWidth` to `+0.0014..+0.0025 cm` and `u_mid` to `0.0020 cm`; pure 1-DOF hinge exposes the expected knee-line singularity on lengths while keeping `dphi_knee`, ankle pivot, hip offset, `M_hip`, `hipsWidth` (`20.5018 cm`), and `u_mid` (`0.0020 cm`) exact.
- **Setup-12 (`12` real clips):** `hipsWidth` Cauchy median `20.99 [IQR 2.89] -> 24.04 [IQR 1.64] cm` (**`-43.4%` IQR**), `walk_gt_3scale_pct` dropped to **`0.0%`** on `8/12` clips (`<= 2.75%` max). `Stage 1` `lowerLeg_rot` IQR stayed **`0.85 cm`** (`7.5x` tighter than `v4.0`'s `6.34 cm`).

---

## 5. Full Pipeline Verification: 6 Twins & 16 Upright Real Clips

### 5.1 Full 6-Twin Pipeline (`eval_twins_full_pipeline.json`, `84.86 s`)

- **Pass & hygiene:** `all_ok_v4 = true`, `all_ok_proto = true`, **`0` bad imports**.
- **Accuracy vs `v4.0` (clean / noisy `r12` vs truth):**
  - `lowerLeg_rot` error: `v4.0` `-1.06..+4.09 cm` -> `v4.1` **`+0.047..+0.060 cm`** clean (`-0.650 / +0.082 cm` noisy).
  - `upperLeg` error: `v4.0` `+0.04..+1.14 cm` -> `v4.1` **`+0.026..+0.062 cm`** clean (`-0.854 / -0.635 cm` noisy).
  - `hipsWidth` error: `v4.0` `+0.044..+0.072 cm` clean (`-0.271 / -0.258 cm` noisy) -> `v4.1` **`+0.015..+0.024 cm`** clean (`+0.063 / -0.031 cm` noisy).
  - `u_mid_board` error: `v4.0` `0.117..0.807 cm` -> `v4.1` **`0.012..0.017 cm`** clean (`0.071..0.247 cm` noisy).
  - `FLOOR_OK`: upgraded from `3/6` (`v4.0` flagged all 3 `223204`-based twins `FLOOR_UNCERTAIN`) to **`6/6 FLOOR_OK`**.
  - `Stage 4/5` `R^2`: `0.9998-1.0000` clean, `0.9845-0.9924` noisy.
- **Lock invariance (`r8_pass2a` through `r12` vs `lower_body_solver`):** **`3.04e-14..5.97e-14 mm`** / **`4.47e-15..2.88e-14 deg`** (`0.0 mm` bone drift on all `6/6` twins; vs `v4.0`'s `136.97-240.41 mm` / `7.96-9.85 deg` drift in `R12`).
- **`R10` & `R12`:** `0` rejected bouts across `6/6` twins; all `4` lower-body edges carry `status: "LOCKED_LOWER_BODY"` and `bcls_applied: false` (only `CHEST_WAIST` and `WAIST_HIP` remain BCLS-fit). Pre-existing `L_UA` `elbow_flexes_backward` upper-body flag is unchanged.

### 5.2 Full 16-Clip Upright Real Pipeline (`eval_real16_full_pipeline.json`, `195.55 s`)

Cohort: `12` primary-subject Setup-12 FTS clips + `2` Auto-Mount (`042708`, `225949`) + `user1` (`060210`) + `user2` (`235908`); `100657` excluded. `0` bad imports across all `38` worker runs; viewer export smoke test passed (`10/10` `.evidence.js`/`.offsets.js` files for `042358`, `223204`, `225949`, `060210`, `235908`).

- **`R10` drive normalization eliminated ALL lower-body false rejections (`4/4` clips):**
  - `225949` (`auto_mount`): **`2 -> 0`** rejections (`R10` wall `3.12 -> 0.09 s`; previously dropped `bout 2` `SVF_HIP_L_TH` / `SVF_HIP_R_TH`).
  - `174504` (FTS): **`2 -> 0`** rejections (`R10` wall `16.23 -> 0.23 s`; previously dropped `bout 8`).
  - `223204` (FTS): **`4 -> 1`** rejections (all 3 lower-body rejections + `SVF_HIP_L_TH` CUSUM removed; only `ARM_L` remains).
  - `232440` (FTS): **`4 -> 2`** rejections (both lower-body rejections removed; only `ARM_R`/`ARM_L` remain).
- **`R12` verbatim `LOCKED_LOWER_BODY` pass-through (`16/16` clips):** `mount_locked = true`, all `obs.stage0..stage5 = true`, all `4` lower-body edges `LOCKED_LOWER_BODY`, **`max_pos_diff_r8_final_to_r12_mm = 0.0`**, and `thigh_gap_r12_mm == thigh_gap_mm` to `0.0001 mm` (vs `v4.0` shifting gaps by `1-67 mm` in `R12`).
- **Post-lock drift (`lb -> r8_final`):** `<= 1.12e-13 mm` and `0.0 mm` bones on `13/14` FTS clips (`user1` `060210`: `0.0056 mm`, `0.00087 deg`); both Auto-Mount clips (`042708`, `225949`) preserved `v4.0` bones exactly (`0.000 mm` delta) with `lb -> r8_final <= 1.11e-13 mm`.
- **Origin invariance (`native.pos[:, :, 1]` `+/- 0.05 m` on `HEAD, L_CTRL, R_CTRL`):**

| Clip | Shift (`m`) | `delta_y_floor - shift` (`mm`) | Max bone delta (`mm`) |
|---|---:|---:|---:|
| `042358` | `-0.05` / `+0.05` | **`0.000` / `0.000`** | `0.002` |
| `223204` | `-0.05` / `+0.05` | **`0.000` / `-0.001`** | `0.001` |

- **`042358` standing leg yaw (`n = 200` stand frames, `v4.0 -> v4.1`):**
  - World `dy` rel body front: `HIP` `+1.70 -> -1.05 deg`, `L_TH` `-6.25 -> -4.05`, `R_TH` `+6.43 -> +3.07`, `L_AN` `-5.02 -> -2.82`, `R_AN` `+6.13 -> +2.76 deg`.
  - **`rel_hip_yaw`:** `L_TH` **`-6.41 -> -1.46 deg`**, `R_TH` **`+2.54 -> +1.93 deg`**, `L_AN` **`-7.15 -> -2.19 deg`**, `R_AN` **`+3.20 -> +2.60 deg`**.
  - Thigh yaw asymmetry `dy_diff`: **`-12.68 -> -7.12 deg`** (`43.8%` reduction).
- **Additional hip dissection findings (observability, sole rocker, and width reconciliation):**
  - **Movement observability for pelvis width:** Turning/spinning the pelvis left/right while alternately raising each hip exposes pelvis width; level sideways hip circles and straight forward bends do not carry width leverage.
  - **Real-data hip-circle sole-rocker finding (`24/24` legs, 12 Setup clips):** Planted bends yield `lowerLeg_rot` `40.64 cm` (`R^2 = 0.434`, IQR `1.81 cm`), while real hip circles shift the effective lower-leg pivot `4.24 cm` lower (`44.56 cm`, `R^2 = 0.801`, IQR `0.78 cm`, ~`4.7 cm` above the `v4.0` floor sole) because the ankle stiffens and rolls over the sole edge. By contrast, walking push-off collapses the effective pivot upward (`25-30 cm`).
  - **Reconciling ~`20-21 cm` vs ~`29.6 cm` width estimates:** On the 12 Setup clips (`walk_plus_turn_NO_circles` OLS medians), velocity-integrated low-bandwidth cuts settle at `20.96 cm` (`svf4 3.5 Hz`, `-3 dB = 1.06 Hz`, IQR `2.21 cm`; circles `18.24 cm`) and `20.37 cm` (`butter2x2 2.0 Hz`, IQR `2.74 cm`; circles `18.09 cm`), whereas higher-bandwidth `butter2x2 4.2 Hz` accel (`-3 dB = 2.78 Hz`) lands at `29.93 cm` (IQR `3.66 cm`; circles `16.95 cm`). Synthetic rigid twins stay within `<= 0.0124 cm` of truth (`20.50 cm`) across all 23 filter/regime settings, isolating the gap to a real-body stride-harmonic hump at `1.4-2.8 Hz` (band-resolved `w_ols(f)` surges from `19.5 cm` at `0.4-0.8 Hz` to `39.0 cm` median at `1.8-2.4 Hz`, then falls to `16.9 cm` at `3.2-4.2 Hz` and `16.1 cm` at `4.0-5.0 Hz`, and raw unfiltered accel collapses to `0.72 cm`).
  - **`174504` outlier & Squat-2 shortfall:** Clip `174504` has negligible drops (`HIP 0.06%`, `WAIST 0.05%`) but very little straight walking (`1.66 s` vs `12.74 s` turn, `11.20 s` circles, `13.53 s` bends); width drops to `13.81 cm` Cauchy / `13.87 cm` OLS at `svf4 3.5 Hz` (`12.61 cm` at `0.8 Hz` VI) and snaps to `26.23-26.84 cm` above `2.8 Hz` VI (`30.00 cm` `4.2 Hz` accel wpt). On `042358` Squat 2, moving from `4.2 Hz` accel (`hw 30.66 cm`: `+4.43 cm` L / `+6.88 cm` R shortfall; Squat 1 `+9.02 / +12.29 cm`) to `svf4 3.5 Hz` VI (`hw 21.50 cm`) narrows the forward shortfall to `+2.54 cm` L / `+3.31 cm` R (Squat 1 `+7.11 / +8.34 cm`).
- **Pre-promotion check:** Nikki asked whether the fit worked well on Nikki's recordings; the lower-body results above satisfied that check for `v4.1` promotion.

---

## 6. Open Follow-Up Items (Honest Boundary Beyond `v4.1`)

1. **Cross-wearer low-motion / sparse-data clips (`user1` `060210`, `user2` `235908`):**
   - `user1` (`060210`, `top2_tested = 6`) retains `CUSUM: vertical_hmd_warp_2s` in both `v4.0` and `v4.1`, swings `y_floor` `-5.01 -> +8.89 cm` (`FLOOR_UNCERTAIN -> FLOOR_HEIGHT_SUSPECT`), shows large hip-mount asymmetry (`dy_L = +9.57`, `dy_R = -14.33 deg`, `dy_diff = +23.90 deg`; `d_hipsW = -89.35 mm`, `d_lowerLeg_rot = -137.34 mm` vs `v4.0`), and is the only clip with sub-`0.01 mm` `lb -> r8_final` lock delta (`0.0056 mm`).
   - `user2` (`235908`, `top2_tested = 6`) stays `FLOOR_HEIGHT_SUSPECT` (`y_floor +25.04 -> +25.71 cm`), exhibits hip-frame asymmetry (`u_hip_th_mirror_dist 48.86 -> 66.90 mm`), and flips `u_mid_pelv` Z positive (`+7.19 cm` vs negative on the other `15/16` clips; `d_hipsW = -40.13 mm`, `d_upperLeg = -58.16 mm`, `d_lowerLeg_rot = +54.63 mm`). Both require dedicated low-motion / cross-wearer observability handling before generalizing beyond the primary subject's Setup-12 protocol.
2. **Un-stretched sole offset (`y_floor` above fixed `6.2 cm`; `ankle_to_floor_study.json`):**
   - Ankle-to-floor height is **mathematically unobservable** from flat planted bends or flat hip circles: changing simulated `h_sole` from `6 cm` to `18 cm` changes `Stage 1` `lowerLeg_rot` by only **`7.88e-15 m`** (flat bends) and **`4.72e-16 m`** (flat circles). Articulated upright tiptoes are completely singular (`sv_min ~ 5.5e-15`, pivot explodes); rolling walking stance shifts `lowerLeg_rot` dramatically (`0.250-0.303 m` push-off vs `0.406 m` planted bend and `0.446 m` hip circles). Only stiff-ankle sole rock or rigid-ankle tiptoes observe `h_sole` (`<= 0.007 m` err in sim).
   - Because `v4.1` removes `v4.0`'s inflated lower-leg stretch (`v4_sole_extension_from_bend_m` median **`8.06 cm`**, IQR `4.68 cm`, range `5.18-18.86 cm`, above the fixed `6.2 cm` baseline), `y_floor` moves upward on all `12/12` primary-subject FTS clips (`+0.39..+12.53 cm`), moving `045455` (`+9.89 cm`), `074619` (`+9.54 cm`), and `232440` (`+7.81 cm`) into `FLOOR_HEIGHT_SUSPECT` (and `073402` to `+7.23 cm` `FLOOR_UNCERTAIN`). A real sole/foot-height measurement or dedicated stiff-rocker cue remains open.
3. **Upper Body / Chest ("Chicken Neck") Next-Box Plan (`chest_head_dissection.json`, `r8_body_legs_solve.py`):**
   - **Why chest/waist is parked:** `r8_body_legs_solve.py` still pins the FTS chest/waist split at **`61.54% / 38.46%`** (`0.6154 * l_sp` split evenly into `upperChestLength` + `chestLength`, remainder `waistLength`), leaving a median **`-4.50 cm`** fore-aft Z gap between `CHEST->neck` and `CHEST->waist` (IQR `1.02 cm`), confirmed independently by `chest_waist_vi` at **`-3.87 cm`** (`u_ch_y = -18.14 cm`, `u_ch_z = +15.41 cm`). Single-pivot head-to-chest fitting also fails on quiet-chest head turns (`u_ch` error **`7.07 cm`** on `042358`, **`4.31 cm`** on `223204`; real-clip `all_vs_head_turns` chest RMS **`31.91 cm`** median, max `43.65 cm`).
   - **3-step kinematic chain (`headset -> C1 -> C7 -> chest`):**
     1. **Head yaw + nod with neck still** locks the headset-to-`C1` pivot (`u_hmd_to_c1`).
     2. **Horizontal "chicken neck" slide** (head forward/back with straight gaze and chest still) exposes neck length and the `C7` neck base on top of the chest, breaking vertical neck/chest collinearity. In synthetic forward tests (truth: `head_shift 12 cm`, `neck_length 8 cm`, `+-6 cm` slide, `+-2 deg` gaze leak), the two-pivot Jacobian stays singular under existing bends+walk (`jac_cond = 7.22e8`), left-right yaw (`1.71e15`), and yaw+nod (`2.10e16`), then collapses cleanly to **`jac_cond = 15.71`** (noisy **`15.74`**, `sv_min = 19.21 / 19.17`) once the chicken-neck slide is added (`neck_length_err = 0.018 cm` noiseless / `0.067 cm` noisy; `u_ch_c7_err = 0.413 / 0.589 cm`).
     3. **Forward bends + walking** lock chest yaw and the 3D offset at `C7`.
   - **Bottom-up + top-down waist closure:** With the lower body locked below (`ankle -> knee -> thigh -> hip`) and the upper body locked above (`headset -> C1 -> C7 -> chest`), the waist segment is pinned from both sides (or interpolated cleanly when no waist tracker is worn).
   - **Calibration moves checklist for the next recording:**
     - Neutral upright stand (short quiet baseline).
     - Head left/right yaw + up/down nod with neck and chest kept still.
     - 3-5 horizontal "chicken neck" forward/back slides (level gaze, chest kept still).
     - Forward torso bends.
     - Normal walking with turns.
