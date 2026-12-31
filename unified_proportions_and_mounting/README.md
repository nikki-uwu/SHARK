# Unified Proportions & Mounting Calibration (`v4.1`)

Offline Python reference implementation of SHARK's decoupled multi-pass calibration solver (`R1..R12`, standalone `10 Hz` `knee_solver.py`, decoupled Stages `0-5` `lower_body_solver.py`, and two-pass `Untwist + Refit` `P8` 3D leg mounting) for joint body proportions (`FTS`), mounting azimuth/tilt (`AM`), 3D strap lever arms, mid-session slip rejection, flip verification, and Fisher observability export.

This folder (`unified_proportions_and_mounting/`, renamed from `_v3_4`) contains the `26`-module `v4.1` solver verified by `final.sha`. For prior `v3.4` evolution history, verification tables, honest falsifications, and independent review trail, see [PROTOTYPE_V34_BUILD_REPORT.md](PROTOTYPE_V34_BUILD_REPORT.md), the research report [UNIFIED_PROPORTIONS_AND_MOUNTING_V34_20261225.md](../results/research/UNIFIED_PROPORTIONS_AND_MOUNTING_V34_20261225.md), and the companion offline forensic workbook [SHARK_IMU_MICROSCOPE_GEMINI.md](../SHARK_IMU_Microscope/gemini-version/SHARK_IMU_MICROSCOPE_GEMINI.md).

## What Changed in `v4.1`

- **Decoupled lower-body closure (`lower_body_solver.py`):** Stages `0-5` solve and lock `lowerLegRotatingLength` (Stage 1 planted-ankle pivot velocity integration), `upperLegLength` and thigh hip-socket offsets/relative yaws (Stage 2), pelvis `M_hip` (Stage 3 using `p8` thigh `+X` bend axes with pure knee-flexion purity sign voting plus `Cue A` and Stage 4 `w > 0` sign guards), `hipsWidth` via the orthogonal difference equation (Stage 4), and 3D `u_mid` via the orthogonal sum equation (Stage 5). `p8` (`leg_evidence.py`) stays intact for `M_th` and `M_an`.
- **Rigid lower-body locking (`r8_body_legs_solve.py`, `r12_strap_offsets_obs.py`):** `R8` locks `hipsWidth`, `upperLegLength`, `lowerLegRotatingLength`, `M_hip`, shared relative yaws, and the four board-frame lower-body offsets when observed. `R12` passes the locked lower-body offsets verbatim with status `LOCKED_LOWER_BODY`.
- **Energy-gated `R10` slip check (`r10_bad_segment_reject.py`) & viewer parity (`viewer/`):** Drive-energy metadata exported from `R8` improves `R10` segment attribution; `viewer/viewer_pipeline.py` and `viewer/export_evidence_offsets.py` export locked lower-body metadata cleanly.

## What Changed in `v4.0`

- **Standalone `10 Hz` knee solver (`knee_solver.py`):** Solves thigh/ankle board-frame levers `(u_th_board, u_an_board)` and relative boot yaw `dphi_rad` directly on all valid paired `10 Hz` (`svf4`) frames via global 24-angle linear-LS scan plus Cauchy `least_squares` refinement. Wired into `r8_body_legs_solve.py` Pass 1 only (keeping `SVF_{TH}_{SH}` scaled off and ankle heading/drift/levers synced from `knee_solver.py`).
- **Two-pass `Untwist + Refit` leg mounting (`leg_evidence.py`):** Pass 1 fits the twist-immune thigh-side bend plane plus upright gravity with ankle axial yaw frozen, locks ankle axial yaw from quiet standing (or straightest valid non-seated frames when standing support is sparse), unwinds ankle axial twist frame-by-frame around the Pass 1 ankle shaft (`+Y`), and runs Pass 2 full 1-DOF refit starting from Pass 1. `COS_POWER = 2.0` stays unchanged as `motion()`'s default for `R11`/`R12` parity.
- **Additional promoted solver modules:** `calibration_bones.py` (merged bone helper), `floor_sensitivity.py` (read-only free-floor diagnostic), `pelvis_motion.py` (moving-pelvis helper), and `shoulder_inertia.py` (arm inertia helper).

---

## Sign Conventions & Coordinate Frame

- **Coordinate frame:** Right-handed Y-up RUB (`+X` right, `+Y` up, `+Z` back, `-Z` forward).
- **`psi0_ccw_deg` / `psi0_R_deg`:** `psi0_ccw_deg` is `+LEFT` (CCW around `+Y`); `psi0_R_deg = -psi0_ccw_deg` (`+RIGHT` CW).
- **`ancR_deg`:** `wrap(psi0_R_deg - hmd_stand_R_deg)` (`+RIGHT` relative to the `R5` standing-anchor HMD forward heading).
- **`dy_R_deg` / `hipCh_L_deg`:** `dy_R_deg = -dy_ccw_deg` (`+RIGHT`); `hipCh_L_deg = wrap(dy_ccw(HIP) - dy_ccw(CHEST))` (`+LEFT`).
- **`raw_y_floor_cm`:** Positive means the physical floor sits above nominal VR `y = 0` (VR Guardian floor too low); negative means the physical floor sits below VR `y = 0` (VR Guardian floor too high).

---

## Quick Start & CLI Usage

Requires Python `3.11+` (`python` or `py -3` on Windows) with `numpy` and `scipy`, plus the two permanent repository dependencies [offline_leg_mount_3d.py](../tools/offline_leg_mount_3d.py) and [user_proportions.json](../etalon/user_proportions.json).

### Run Calibration (`run_calibration.py`)

```powershell
# First-Time Setup (FTS): solve bone proportions + mounting + straps + observability
python unified_proportions_and_mounting\run_calibration.py <path\to\capture.slimebin> --mode fts

# Auto-Mount (AM): hold bone proportions fixed and solve mounting + straps + observability
python unified_proportions_and_mounting\run_calibration.py <path\to\capture.slimebin> --mode am [--props-json <bones.json> | --canonical --user nikki] [--tau] [--out-json <result.json>]
```

CLI options:
- `--mode {fts,am}` (default `fts`): `fts` solves proportions, mounting, and straps jointly; `am` holds bone proportions fixed.
  - Fixed-bone resolution precedence in `--mode am`: `--props-json <bones.json>` > `--canonical --user <name>` > companion `.meta.json` `boneOffsets` > canonical [user_proportions.json](../etalon/user_proportions.json) for `--user` (default `nikki`).
- `--tau`: opt-in `use_openvr_pose_lead_tau=True` for `SLIMEHR2` captures with native OpenVR velocities (default `False`; safely falls back to `0.0 s` on `SLIMEHR1`).
- `--out-json <path>`: optional JSON summary dump (disabled by default; zero files are written unless passed).

### Run Unit Invariants (`tests/run_unit_invariants.py`)

```powershell
py -3 unified_proportions_and_mounting\tests\run_unit_invariants.py [--out-json <invariants.json>]
```

Runs all 14 algebraic, geometric, numerical, and import-isolation invariants (`14/14 PASS` when local `sessions_highrate/` captures are present; gracefully `SKIP`s capture-dependent checks on a fresh clone without local captures; writes no files unless `--out-json` is passed).

---

## Pipeline Map (`R1..R12`, `P8`, and Decoupled `A1 -> B1/B2 -> C1`)

`pipeline_r1_r12.py` orchestrates 12 additive stages without mutating upstream `R1..R7` arrays:

```text
R1 (load SLIMEHR1/2) -> R2 (hygiene & 100 Hz Kaiser resample) -> R3 (4-band zero-phase filter bank)
  -> R4 (O_24 / -O_24 accel polarity) -> R5 (continuous regimes & blind Auto-ID)
  -> R6 (DenseWeight pose balance & tail masks) -> R7 (72-bin S^1 coarse heading search)
  -> R8 (decoupled body+legs solve: A1 -> B1/B2 -> C1)
  -> R9 (decoupled L/R arms solve, zero leakage into R8)
  -> R10 (bad-segment rejection + SVF GLR & g_pcb tilt slip detection + optional re-solve)
  -> R11 (180-deg flip basin check & escape with P8 fast scan)
  -> R12 (Band-2 4.2 Hz strap polish + BCLS/Rao + decoupled Fisher observability & PROVISIONAL_HOLD)
```

Inside **Stage R8** (`schedule_mode="decoupled_v32"`, `_solve_ctx_decoupled_v32`), the coupled body/leg problem is decomposed into three clean passes (up to `decoupled_max_passes=3` cycles in `FTS`, strictly 1 acyclic cycle in `AM` where `lock_cal_bones=True`):

1. **Pass A1 (`Pass 1` / `p1_heading`, pure SVF dynamics):** Pins `psi0` and solves sensor headings `phi`, drift splines (after `SVF` drift gating), and `u_rt` under uniform dynamics weights (`w_S_unif`) and an isotropic `SO(3)` lever-arm ridge (`PRIOR_U_ISO`, `p1_iso_u_ridge_m=0.25`). Computes `hc_yaw_obs` (`p1_min_hc_yaw_info=5.0`) and pins `CHEST` heading/drift when `HEAD-CHEST` yaw is unobservable.
2. **Pass B1/B2 (`Pass 2A` / `p2a_torso` + `P8` legs, mounts at fixed `u_rt`):** Locks `u_rt` bit-exact (`_capture_u_rt` / `_restore_u_rt`) so local mounts cannot corrupt dynamic heading:
   - **B1 (Torso):** Solves torso `dy` with gravity-locked torso tilt (`p2a_lock_torso_tilt=True`), `b2_w_cap=2.5` capped lower weights, `PT_twist` + `PT_sag` + pure-pitch-guarded `PT_whinge`, and torso-only zero-sum heading gauge (`PRIOR_DY_TORSO_ZERO`).
   - **B2 (Legs, `p2a_leg_mode="p8_3d"`):** Pre-rotates legs by `Ry(psi0 - phi_s)` and calls `solve_leg_mounts_p8` (`leg_mount_p8_adapter.py` -> `../tools/offline_leg_mount_3d.py`) for exact `Ry`-invariant 3D `SO(3)` leg mounting (`Ry(alpha) @ exp([dx, 0, dz])`), completely decoupled from torso `psi0`.
3. **Pass C1 (`Pass 2B` / `p2b_bones`, proportions & 2-step floor gate):** Solves bones (`R1_HEAD`, `R2_LEG_L/R`, `R3_FLOOR_L/R`, `PRIOR_BONES`, `PRIOR_GAUGE_BONES`) with `r1_head_coupled=False` and `p2b_r1_head_coupled=False`. On cycle 0 in `FTS` (`enforce_floor_zero=True`), estimates free `raw_y_floor_m`; if `|raw_y_floor_m| < floor_warn_thresh_m` (`0.075 m`), re-solves with `y_floor = 0` (`FLOOR_OK`), else leaves floor free and emits `FLOOR_HEIGHT_SUSPECT`. Subsequent cycles (`cycle_idx >= 1`) run a direct `cauchy (2.5)` polish in Pass A1 (replacing two-stage `soft_l1` knock along weak hinge axes; e.g., `005400` FTS takes 2 outer cycles because Cycle-0 Pass-2B updates `(l_head, l_neck)` and shifts `u_ch` by `8.27 mm > 2.0 mm`) and exit early once Pass A1 converges (`max_d_phi_deg <= 0.10 deg`, `max_d_u_mm <= 2.0 mm`) or bones converge (`max_d_bone_mm <= 2.0 mm`).

---

## File Inventory

| File | Role |
|---|---|
| [README.md](README.md) | This file: overview, CLI usage, pipeline map, and parameter rationale |
| [PROTOTYPE_V34_BUILD_REPORT.md](PROTOTYPE_V34_BUILD_REPORT.md) | Engineering build, `70/70` cold verification scorecard, honest falsifications, and review trail |
| [run_calibration.py](run_calibration.py) | Standalone CLI wrapper for `--mode fts` and `--mode am` |
| [tests/run_unit_invariants.py](tests/run_unit_invariants.py) | 14-invariant algebraic, geometric, numerical, and import-isolation test suite |
| [pipeline_r1_r12.py](pipeline_r1_r12.py) | End-to-end `R1..R12` orchestrator, opt-in OpenVR `tau` Slerp alignment, bone loaders |
| [pipeline_r1_r7.py](pipeline_r1_r7.py) | Additive `R1..R7` orchestrator stopping before `R8` |
| [pipeline_r1_r4.py](pipeline_r1_r4.py) | Shared `R1..R4` preprocessing orchestrator and data contract |
| [r1_loader.py](r1_loader.py) | Lean NumPy `SLIMEHR1` (`776 B`) / `SLIMEHR2` (`884 B`) binary reader with true sample timestamps |
| [r2_precond.py](r2_precond.py) | Input hygiene (`R2A`: age, freeze, impact, optical jumps) and `100 Hz` Kaiser resampling (`R2B`) |
| [r3_filter_bank.py](r3_filter_bank.py) | Four-copy uniform `100 Hz` zero-phase 8-pole filter bank (`geom`, `3.5`, `1.5`, `4.2 Hz`) |
| [r4_polarity.py](r4_polarity.py) | Vectorized 48-element `O_24` / `-O_24` accelerometer polarity verification on unprojected `R_lin''` |
| [r5_regimes_autoid.py](r5_regimes_autoid.py) | Scale-free continuous motion regimes (`stand_anchor`, stillness, drop fraction) and blind Auto-ID |
| [r6_pose_balance.py](r6_pose_balance.py) | DenseWeight `cKDTree` pose-space balancing and band-specific filter-tail / derivative masks |
| [r7_coarse_search.py](r7_coarse_search.py) | Scale-free 72-bin full-circle `S^1` coarse heading initialization and excitation check |
| [r8_body_legs_solve.py](r8_body_legs_solve.py) | Decoupled body/legs NLLS solver (`decoupled_v32`), Pass 1 `knee_solver.py` + `lower_body_solver.py` lock wiring, `p8` leg mounts kept intact, `SVF` drift gate, shared `bartlett_lag2_inflation` |
| [knee_solver.py](knee_solver.py) | Standalone `10 Hz` two-tracker knee offset and relative-yaw solver (24-angle global scan + Cauchy refinement) |
| [lower_body_solver.py](lower_body_solver.py) | Decoupled Stages `0-5` lower-body closure (`lowerLegRotatingLength`, `upperLegLength`, `M_hip`, `hipsWidth`, 3D `u_mid`) |
| [leg_evidence.py](leg_evidence.py) | Two-pass `Untwist + Refit` 3D leg mounting solver with mandatory safety guards and `COS_POWER = 2.0` default |
| [leg_mount_p8_adapter.py](leg_mount_p8_adapter.py) | Read-only adapter to [offline_leg_mount_3d.py](../tools/offline_leg_mount_3d.py) (`P8` solve via `leg_evidence.py`, fast `R11` cache, `R12` `6x6` `H_dyn`) |
| [calibration_bones.py](calibration_bones.py) | Shared helper for merging calibrated/solved bone dictionaries |
| [floor_sensitivity.py](floor_sensitivity.py) | Read-only free-floor movement sensitivity diagnostic |
| [pelvis_motion.py](pelvis_motion.py) | Moving-pelvis helper used by `r8_body_legs_solve.py` |
| [shoulder_inertia.py](shoulder_inertia.py) | Shoulder/arm inertia helper used by `r9_arms_solve.py` |
| [autoid_optional.py](autoid_optional.py) | Optional Auto-ID helper module |
| [gap_filler.py](gap_filler.py) | Local Whittaker / rotation gap interpolation on the `100 Hz` preconditioning grid |
| [final.sha](final.sha) | Alphabetical SHA-256 manifest of all `26` top-level `.py` modules (LF line endings) |
| [r9_arms_solve.py](r9_arms_solve.py) | Decoupled L/R arm solver (`1.5 Hz` `ARM_CHA`, `pos_scale=1.0` polish, central-FD, `ARM_CHA` Fisher drift gate) |
| [r10_bad_segment_reject.py](r10_bad_segment_reject.py) | Bout outlier rejection plus `SVF` GLR/CUSUM yaw-slip and upright `g_pcb` tilt-slip attribution |
| [r11_flip_check.py](r11_flip_check.py) | 180-deg basin flip audit and escape with `P8` + `w_S_unif` parity and cached contexts |
| [r12_strap_offsets_obs.py](r12_strap_offsets_obs.py) | Band-2 `4.2 Hz` strap polish (quiet BCLS + Rao check), `LOCKED_LOWER_BODY` passthrough, and decoupled Fisher observability / `PROVISIONAL_HOLD` |

---

## Plain-English Rationale for Key Parameters & Variables

Every identifier and default below is verified verbatim against the promoted source modules.

### 1. Input Hygiene & `100 Hz` Kaiser Resampling (`r2_precond.py`)

- **`GRID_HZ = 100.0`, `FS_MID_DEFAULT = 1000.0`, `PRECOND_FC_HZ = 40.0`, `KAISER_BETA = 8.0`, `HALF_WIN_S = 0.25`:** Wireless SlimeVR streams arrive with uneven jitter (`50-200 Hz`) and repeated ZOH packets. `precond_resample_100hz` deduplicates strict timestamps (`MIN_DT_S = 5e-4`), upsamples onto a `1000 Hz` intermediate grid, applies a linear-phase `40 Hz` Kaiser-windowed anti-alias FIR (`beta = 8.0`, `0.25 s` half-window), and samples cleanly onto the universal `100 Hz` grid so every downstream derivative and zero-phase filter is rate-invariant.
- **`MAX_AGE_MS = 50.0`, `MAX_BRIDGE_S = 0.15`, `FREEZE_MIN_S = 0.15`, `QUAT_NORM_TOL = 0.05`:** Drops stale wireless packets, bridges brief `<= 0.15 s` gaps without poisoning derivatives (`compute_deriv_observed_mask`), catches bit-identical freezes, and rejects non-unit corrupted quaternions, impact spikes (`IMU_IMPACT_MPS2 = 45.0`), and optical teleports (`OPT_JUMP_V_HEAD = 3.5 m/s`, `OPT_JUMP_V_HAND = 10.0 m/s`).

### 2. Zero-Phase Four-Band Filter Bank (`r3_filter_bank.py`)

- **`_BAND_SPECS` (`BANDS = ["geom", "body_3_5hz", "arm_1_5hz", "strap_4_2hz"]`):**
  - `geom`: unfiltered `100 Hz` `SO(3)` geometry (`R_so3`) for upright posture, standing anchors, and `g_pcb` tilt checks.
  - `body_3_5hz`: `3.5 Hz` `"svf4"` (2x critically damped 2nd-order `sosfiltfilt` = 8-pole zero-phase, `0.50 s` edge tail). Suppresses `~6 Hz` soft-tissue wobble and heel strikes while keeping squat/walk kinematics sharp for body `SVF` heading and mounting.
  - `arm_1_5hz`: `1.5 Hz` `"svf4"` (8-pole zero-phase, `1.10 s` tail). Natural wrist compliance pollutes double-differentiated controller acceleration at `2-4 Hz`; `1.5 Hz` isolates rigid elbow kinematics cleanly.
  - `strap_4_2hz`: `4.2 Hz` `"butter2x2"` (2x 2nd-order Butterworth `sosfiltfilt` = 8-pole zero-phase, `0.50 s` tail). Preserves higher-frequency rotational acceleration needed to locate 3D strap lever arms (`u_b`) in `R12` without letting strap wobble bias mounting.
- **Unprojected `R_lin` vs `R_so3`:** Double-differentiating a rotation matrix (`R''`) for `SVF` kinematics (`R4`, `R8`, `R9`) requires linear component filtering (`R_lin`) rather than `SO(3)` re-projection so `d^2(R u)/dt^2` stays consistent with filtered linear acceleration.

### 3. Curved-Spine `R1_HEAD` Default (`r8_body_legs_solve.py`)

- **`r1_curved_bones = False`, `r1_head_coupled = False`, `p2b_r1_head_coupled = False`:** `r1_curved_bones` is kept as an explicit `bone_cols`-only switch with exact `R12` parity (`0.0` diff for both `False` and `True`), but defaults strictly to `False`. Live A/B testing proved that enabling curved-spine `R1_HEAD` (`sigma = 0.014 m`, `5,102 m^-2`, `4-5x` stiffer than `R2/R3`) dumps small torso-pitch sway directly into `d_spl`, blowing up `045455 waistLength` by `+6.07 cm` (`+1.91 -> +7.98 cm`, `d_spl -0.14 -> -5.99 cm`) and worsening `pRMS` on `4/4` `FTS` captures even with clean heading.

### 4. Torso Mounts, `PT_whinge` Pure-Pitch Guards & Zero-Sum Gauge (`r8_body_legs_solve.py`)

- **`b2_w_cap = 2.5` (`_DEFAULT_B2_W_CAP = 2.5`):** Caps `DenseWeight` lower-body/torso pose weights in Pass 2A so a handful of sparse extreme transition frames cannot hijack torso mounting azimuths.
- **`p2a_lock_torso_tilt = True`, `p2a_torso_hinge_mode = "pt_sag_plus_whinge"`:** Honors the confirmed 3-DOF torso observability wall by keeping torso tilt locked to standing gravity (preventing 3-DOF S-spine dipoles and disabling dead `PT_copl` at `0.0`, which has identically zero gradient when torso tilt is locked), while pairing sagittal bend planes (`PT_sag`) with angular-velocity hinge consistency (`PT_whinge`). Block-1 `psi0` stays pinned (never a zero-Schur-curvature free `psi0`).
- **`PT_whinge` pure-pitch guards (`g_pure_wy`, `g_pure_dir`):** Pure torso yaw twists violate planar sagittal hinging. `PT_whinge` multiplies its excitation ramp (`w_xz` over `12..22 deg/s`) by two smoothstep guards:
  - `g_pure_wy = 1.0 - _smoothstep((w_wy - 10 deg/s) / 10 deg/s)` suppresses frames with vertical yaw rate above `10..20 deg/s`.
  - `g_pure_dir = _smoothstep((w_xz_w / hypot(w_xz_w, w_wy) - 0.85) / 0.12)` requires the horizontal tilt-rate fraction to sit above `0.85..0.97`.
- **Torso-only zero-sum heading gauge (`PRIOR_DY_TORSO_ZERO`):** Applies `mean(wrap(dy[TORSO_IMUS])) / 1e-3` inside Pass 2A so relative torso bend alignment (`CHEST`, `WAIST`, `HIP`) cannot pump the global `[-1 on psi0, +1 on dy]` gauge direction or absorb leg torque (since `P8` legs are strictly `Ry`-invariant to `2.83e-14 deg`).

### 5. `P8` 3D Leg Kinematics & `R11`/`R12` Parity (`leg_mount_p8_adapter.py`, `r11_flip_check.py`, `r12_strap_offsets_obs.py`)

- **`p2a_leg_mode = "p8_3d"`:** Adapts [offline_leg_mount_3d.py](../tools/offline_leg_mount_3d.py) with exact `Ry`-invariant dual-spin kinematics (`P8_TAU_EFF_S = TAU_EFF_S`, `_CAUCHY_C = 2.5`):
  - **Obs A1 (`SIGMA_TW_RAD`):** Knee hinge twist axis alignment.
  - **Obs A2 (`SIGMA_DROLL_RAD`):** Screw-home-canceling differential thigh/ankle roll.
  - **Obs B (`SIGMA_PLANE_TH_RAD`, `SIGMA_PLANE_SH_RAD`):** 3D knee flexion plane.
  - **Obs C:** Bilateral calm straight-stance gravity gauge (`Ry(alpha) @ exp([dx, 0, dz])`, with `clip_refit_alpha` refitting yaw if tilt hits bounds).
- **`R11` & `R12` parity with `P8` + `w_S_unif`:** Under `decoupled_v32 + p8_3d`, `R11` uses precomputed `build_p8_fast_scan_cache` / `eval_p8_dynamic_pair` (`54x` faster, `<= 1.1e-13` parity vs exact `P8`) plus `w_S_unif` (closing the `dy = 180 deg` thigh-flip blind spot that legacy `R6_KNEE` and `SVF` missed), while `R12` injects `P8`'s `6x6` dynamic Fisher matrix (`H_dyn`, Obs A1+A2+B) for honest leg local observability (`0/4` on unbent standing captures) and freezes both static local mount blocks (`dy_cols | dxz_cols`) when computing dynamic `sigma_global_deg`.
- **Shared masked Bartlett lag-2 helper (`bartlett_lag2_inflation`):** Defined once in `r8_body_legs_solve.py` and imported directly by `r12_strap_offsets_obs.py`, computing Newey-West lag-1 (`2/3`) and lag-2 (`1/3`) autocorrelation inflation over strictly active (non-zero) rows with `n / (n - lag)` scaling.
- **Dual observability & `PROVISIONAL_HOLD` (`run_r12_strap_offsets_obs`):** Local S2S mount observability requires `local_sigma_deg <= sigma_local_thresh_deg` (`18.0 deg`), `local_gamma >= gamma_local_min` (`0.35`), and non-ambiguous `R11` `Z_2` status; global room yaw requires `R7` travel/turn excitation, `r8` `hc_yaw_obs = True`, and dynamic `sigma_global_deg <= sigma_global_thresh_deg` (`9.0 deg`). When global yaw fails, `R12` emits `PROVISIONAL_HOLD`, holds `psi_body0_export_rad = hmd_yaw_stand_rad`, and shifts exported `phi_rad` by `d_psi_hold` so `r_right` and local contrasts stay exact. `R12` also reports `tau_locked_zero` from `max_abs_optical_tau_s` across all three optical slots (`HEAD`, `L_CTRL`, `R_CTRL`). Band-2 strap polish uses quiet-window BCLS (`_BCLS_QUIET_W_MIN = 0.50`, `_BCLS_RAW_FLOOR_FRAC = 0.35`) and Rao verification (`rao_z_thresh = 3.5`).

### 6. Decoupled Arms (`r9_arms_solve.py`)

- **Balanced residual sigmas & clavicle-shrug guard:** `_SIG_CHA_MPS2 = 0.50` (`1.5 Hz` shoulder-independent `ARM_CHA`), `_SIG_EL_CLOSURE_M = 0.045` (`ARM_pos`), `_SIG_CARRY_BASE_RPS = 0.75` (`ARM_CARRY`), `_SIG_FWD_BASE = 0.16` (`ARM_PLANE`), tilt priors `_SIG_DX_RAD = _SIG_DZ_RAD = 0.025`, and FTS humeral-STA bounds `_ARM_KSTA_LB = 0.91`, `_ARM_KSTA_UB = 1.04` (`_ARM_KSTA_MU = 0.955`, `_ARM_KSTA_SIG = 0.025`). Clavicle-shrug attenuation (`w_elev_G`, starting at `_ELEV_SHRUG_START_DEG = 45.0`, span `45.0 deg`, `_ELEV_SHRUG_ATTEN = 0.90`) applies ONLY to rigid-shoulder terms (`ARM_pos`, `ARM_PLANE`, `ARM_CARRY`) and NEVER to `1.5 Hz` `ARM_CHA`.
- **Strict `pos_scale = 1.0` final polish (`decoupled_r9 = True`):** Outer iteration `0` softens `ARM_pos` via `_PASS1_POS_SCALE = 0.50` when `n_clean_cha >= 10` so dynamics seed pose cleanly; outer iterations `>= 1` and the final pose polish ALWAYS run at exact `pos_scale = 1.0` in both `AM` and `FTS` (zero trailing `ARM_POS = 0` pass), closing the `AM` early-exit bug (`005400` AM `el3d` `6.41/6.86 -> 6.01/6.20 cm`) and keeping `091304` `l_ua` healthy (`31.3 / 32.0 cm`).
- **Central-FD mirror symmetry & Aitken acceleration:** Pose, `ARM_CARRY`, and bone Jacobians use symmetric central finite differences paired with strictly-descent orthogonal-invariant collinear Aitken extrapolation, projected `g_inf` + `flat_streak >= 3`, relaxed `1e-6` tolerance on the discarded intermediate `outer = 0` `pos_scale = 0.50` pass, bit-exact `_eval_arm_carry_vec` (cutting 6 redundant full evals/iter), and skipping redundant `pass_final_pose` when `max_d_bone_mm <= 0.25 mm` on `outer >= 1`. This eliminates `max_iter = 40` stalls and brings `X -> -X` mirror error to `0.0017 deg` (`FTS`) / `0.0040 deg` (`AM`).
- **`ARM_CHA` Fisher drift gate (`_DRIFT_CHA_FISHER_RATIO_MIN = 2.0`, `_DRIFT_CHA_DC_MIN = 1.5`):** Applies to both short-capture `linear` drift (`<= 150 s`) and multi-minute `spline_t0` drift (`> 150 s`, `r9_drift_model = "linear_short"`, `r9_drift_short_max_s = 150.0`, `r9_drift_rate_prior_dpm = 1.5`), projecting spline curvature onto `e_rate` so clean long captures (like `363.7 s` `083107`) stay pinned at `0.00 deg` while genuine multi-minute arm drift unlocks cleanly.

### 7. Drift Priors, Empirical Active-Noise Gate, Brownian Knots & Jacobian Pruning (`r8_body_legs_solve.py`, `r9_arms_solve.py`)

- **`FIX-2` / `FIX-3` drift priors:** `r8_drift_model = "linear_short"`, `r8_drift_short_max_s = 150.0`, `r8_drift_rate_prior_dpm = 1.5` (identical defaults for `r9`). `FIX-2` removes the redundant end-to-end rate row in `spline_t0` `PRIOR_DRIFT` (exact 1-sigma calibration `sum(PRIOR_DRIFT^2) == 1.000000`, err `<= 4.44e-16`); `FIX-3` gates each slot strictly on its own marginal cost drop `dc_val >= dc_thresh` without cross-slot unlocking.
- **Empirical active-noise `SVF` drift gate (`_compute_svf_drift_gate`):** Estimates each slot's active-weighted empirical SVF residual noise floored at `_DEFAULT_DRIFT_EMP_SIG_FLOOR_MPS2 = 0.15` (with shared masked `bartlett_lag2_inflation`), then requires Fisher ratio `>= _DEFAULT_DRIFT_GATE_H_RATIO` (`1.0`), marginal cost drop `>= _DEFAULT_DRIFT_GATE_DC` (`0.75`), and a 1-step MAP drift span `>= _DEFAULT_DRIFT_GATE_MIN_SPAN_DEG` (`2.5 deg`). Recovers genuine slow `BNO085` drift (e.g., `user2_235908` `HIP` at `184 s`, where fixed `0.25 m/s^2` overstated active torso noise `0.151..0.156 m/s^2` and `T^3` scaling deflated Fisher info `2.1-2.3x`) while keeping `0/30` false unlocks on clean captures (high-G `040823` is a permanent sentinel: `h_ratio = 4.40`, `dC = 1.31`, blocked strictly by `est_span = 2.404 < 2.5 deg`).
- **Duration-scaled Brownian spline knots:** For `spline_t0` captures (`> 150 s`), knot count scales smoothly as `n_knots = clip(round(dur_s / 40.0) + 1, 2, 21)` (`_DEFAULT_DRIFT_KNOT_SPACING_S = 40.0`, `_DEFAULT_DRIFT_KNOT_MAX = 21`, `_DEFAULT_DRIFT_QBI_DT_REF_S = 40.0`, `_DEFAULT_DRIFT_LOW_INFO_REL_FRAC = 0.30`, `_DEFAULT_DRIFT_LOW_INFO_CURV_DAMP = 3.0`; matching `_DEFAULT_R9_*` constants in `r9_arms_solve.py`), preserving Brownian curvature scaling `sqrt(mid_dt / 40.0)`. Low-info damping applies `3.0x` strictly to curvature (never `10x` to rate, which breaks `FIX-2`).
- **Pinned-drift Jacobian column pruning:** Excludes pinned drift columns (`ub - lb <= 1e-12`) before allocating Jacobian work buffers (`rel_err_H = 1.20e-16`, `max|dg| = 0.0`), giving `1.08x-1.41x` quiet speedups on multi-minute captures.

### 8. Bad-Segment & Physical Strap-Slip Attribution (`r10_bad_segment_reject.py`)

- **Gated `SVF` yaw-slip detector (`_detect_svf_strap_slips`):** Requires incident-edge same-sign consensus with `_SLIP_MIN_STEP_DEG = 5.0`, `_SLIP_MIN_MEAN_STEP_DEG = 7.0`, `_SLIP_MIN_WEIGHT_FRAC = 0.10`, `_SLIP_MIN_EDGE_GLR = 1.5`, block two-sided `cusum_stat >= cusum_h` (`6.0`, `cusum_k = 0.5`), clamped excitation weight `w_d = min(a2_act, _SLIP_MAX_A2_W_MPS4)` (`25.0`, while keeping exact `a2_act` in the `dphi_raw` denominator), and fixed positive non-linear drift re-injection (`+np.degrees(dpsi_nl)`, clamping removed linear gyro drift to `0.07 deg/s`).
- **Yaw-invariant upright `g_pcb` tilt-slip detector (`_detect_gpcb_strap_slips`):** Catches pitch/roll strap shifts invisible to yaw-only SVF (such as `user1_134508` Squat #1 `R_TH` and `user1_060210_sliced` late `R_TH`, while cleanly leaving static-mount `075400` unflagged) across calm upright `_GPCB_BLOCK_S = 0.50 s` stand blocks using `_GPCB_MIN_STEP_DEG = 7.5`, `_GPCB_MAX_WITHIN_MED_DEG = 2.5`, `_GPCB_MIN_SNR = 4.0`, contralateral + peer isolation `_GPCB_MIN_ISOLATION_DEG = 4.5`, and `_GPCB_MIN_STAND_BLOCKS_SIDE = 2`. Masks strictly via channel-isolated keys (`LEG_L/R`, `KNEE_L/R`, `SVF_*`) and propagates `LEG_L/R & KNEE_L/R` into `p8_inputs["seg_ok_full"]` without touching the contralateral leg or torso.

### 9. Opt-In OpenVR Pose-Lead `tau` (`pipeline_r1_r12.py`)

- **`use_openvr_pose_lead_tau = False` (default), `optical_tau_s = 0.0`:** Strictly zero-op (`0.0` diff) by default and on `SLIMEHR1` captures. When opted in (`--tau`) on `SLIMEHR2` captures with native OpenVR velocities, scans optical lead on a `5 ms` grid (masking `> 0.15 s` optical dropout gaps `+-2*dt2` before finite differencing), time-shifts proper rotation matrices (`R_so3`, `R_raw`, `R_world`, `rot_mat`) via vectorized `scipy.spatial.transform.Slerp` (`_nan_safe_slerp_mat3`, orthogonality `8.88e-16`), tracks `max_abs_optical_tau_s` across all three optical slots (`HEAD`, `L_CTRL`, `R_CTRL`) for `r12["tau_locked_zero"]`, and strictly keeps `R_lin` unprojected (`_nan_safe_spline_interp`).

### 10. Why Step 2.4 Crouch Damper Remains Held at Baseline (`Opt0_base`)

- **`_curved_spine_deltas_rad(..., damper_gain=1.0)`, `_DEFAULT_R3_COM_SINTH = 0.02`, `fix_fts_foot_shift_m = -0.05` (`_DEFAULT_FOOT_SHIFT_M = -0.045`), uncapped Block-3 `w_L_bal`:** Counterfactual ablations across `g_min in [0.15, 1.00]` (`0.15` being the empirical SHARK lower-bound constant) proved that while damping `Sig28` squat over-curving helps locked-bone `AM` (`28/28`), in free-bone `FTS` it unmasks `R2_LEG`'s opposing rigid-contact positive floor pull and degrades `6/9..9/9` clean normal setups (and optimizing `g_min` per recording in `FTS` hits bounds on `7/12` captures). Note also that pre-R10-only ablations masked `225542`'s real post-R10 `+2.06 cm` degradation, so floor-balance work must always evaluate the full `R8+R10` pipeline. Holding `Opt0_base` preserves zero degradation on normal setups until Phase 3 pairs the crouch damper with a soft random-walk `R2_LEG` pivot (`TridiagVarPro`).

---

## External Dependencies

- **Python packages:** `numpy`, `scipy` (no `torch`, `numba`, or `shark_py` required).
- **Repository files (read-only imports/data):**
  - [tools/offline_leg_mount_3d.py](../tools/offline_leg_mount_3d.py) - `P8` 3D `SO(3)` leg mounting kernel imported by `leg_mount_p8_adapter.py`.
  - [etalon/user_proportions.json](../etalon/user_proportions.json) - Canonical user proportions loaded by `pipeline_r1_r12.py` and `run_calibration.py`.
- **Related reports:**
  - [PROTOTYPE_V34_BUILD_REPORT.md](PROTOTYPE_V34_BUILD_REPORT.md)
  - [UNIFIED_PROPORTIONS_AND_MOUNTING_V34_20261225.md](../results/research/UNIFIED_PROPORTIONS_AND_MOUNTING_V34_20261225.md)
  - [SHARK_IMU_MICROSCOPE_GEMINI.md](../SHARK_IMU_Microscope/gemini-version/SHARK_IMU_MICROSCOPE_GEMINI.md)
