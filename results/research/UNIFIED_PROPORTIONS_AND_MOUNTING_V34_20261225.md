# Unified Proportions, Mounting & Strap Observability Prototype v3.4 (2026-12-21 to 2026-12-25)

- **Date:** 2026-12-25
- **Scope:** Complete chronological research record from live `SlimeVR-Server alpha/v2` (`82cbc6d84`) and the monolithic `v3.1` offline calibration wall, through independent `005400` Microscope forensics, three parallel decoupled investigations (`Impl A`, `Impl B`, `Impl C`), the `210/210`-run 3-way shootout, **Prototype `v3.3` Phase 1** (`8/8` invariants, `70/70` cold runs, `Model: "pro"` `APPROVE 0/0`), **Prototype `v3.4` Phase 2** (`14/14` invariants, `70/70` cold runs, `Model: "pro"` `APPROVE 0/0`), and the **Step `2.4` (`g_min`)** clean-data investigation and `HOLD` verdict.
- **Promoted Offline Reference:** [unified_proportions_and_mounting_v3_4/README.md](../../unified_proportions_and_mounting_v3_4/README.md) | [PROTOTYPE_V34_BUILD_REPORT.md](../../unified_proportions_and_mounting_v3_4/PROTOTYPE_V34_BUILD_REPORT.md)
- **Companion Microscope Handbook:** [SHARK_IMU_MICROSCOPE_GEMINI.md](../../SHARK_IMU_Microscope/gemini-version/SHARK_IMU_MICROSCOPE_GEMINI.md) (updated with permanent Cross-Angle Checks `1..11` in Section `4A` and Phase-2 NO-GO entries in Section `7`)
- **Live Server Baseline (Untouched):** `SlimeVR-Server alpha/v2 @ 82cbc6d84` (`dist/slimevr.jar` SHA-256 `D2CB041691A367613224CE88646A18D27FD5E33FE9F124DF47543E2514BB44B6`); see [UNIFIED_CALIBRATION_5IN_AND_SIGNAL_FORENSICS_20261221.md](./UNIFIED_CALIBRATION_5IN_AND_SIGNAL_FORENSICS_20261221.md).

### Sign Conventions (Enforced Throughout)

- **World coordinate frame:** Right-handed Y-up RUB (`+X` right, `+Y` up, `+Z` back, `-Z` forward).
- **`+LEFT` (CCW around `+Y`):** `psi0_ccw`, `phi_ccw`, `ref_v5`, `IkMath.rotYMat3`, `hipCh_L` (`hChL`).
- **`+RIGHT` (CW around `+Y` = `-CCW`):** `psi0_R = -psi0_ccw`, `ancR = wrap(psi0_R - hmd_stand_R)`, `dy_R`, `facing_R`. On `005400`, `R5` selects `t0_s = 97.50 s` (`hmd_yaw_stand_ccw = +1.074 deg`, i.e., `-1.074R`), so `ancR = psi0_R + 1.074 deg`.
- **`raw_y_floor_cm`:** Positive means the physical floor sits above nominal VR `y = 0` (VR floor too low, e.g., `user2` Steam Frame `+15.5..+16.4 cm`); negative means the physical floor sits below VR `y = 0` (VR floor too high, e.g., `225542` / `225832` `-3.5..-4.7 cm`).
- **Optical `tau`:** `optical_aligned(t) = optical_raw(t + tau)` (negative `tau` = optical leads IMU; e.g., `005400` `HEAD = -35 ms`, `L/R_CTRL = -30 ms`).

---

## 1. Live `alpha/v2` (`82cbc6d84`) Rightward Heading Offset & the Monolithic `v3.1` Wall

### 1.1 Residual Calibration Failure Modes After `82cbc6d84`

After fixing crossed X-legs offline (`ref_v5`) and live (`V4r`) and consolidating the 5-IN unified calibration cleanup in `SlimeVR-Server alpha/v2 @ 82cbc6d84` ([UNIFIED_CALIBRATION_5IN_AND_SIGNAL_FORENSICS_20261221.md](./UNIFIED_CALIBRATION_5IN_AND_SIGNAL_FORENSICS_20261221.md), [REFERENCE_REVISION_3D_MOUNTING_STORY_20261218.md](./REFERENCE_REVISION_3D_MOUNTING_STORY_20261218.md), [THIGH_ROLL_AND_UNSEEDED_REPLAY_20261219.md](./THIGH_ROLL_AND_UNSEEDED_REPLAY_20261219.md)), real VR wear still exhibited three repeatable calibration defects after Auto-Mount or First-Time Setup:

1. **Systematic rightward standing heading offset:** Across `17` canonical Nikki Auto-Mount captures, live `alpha/v2` landed rightward of the calm-stand HMD anchor on `11/17` files (median `+1.705 deg`, mean `+1.362 deg`, peaking at `+5.566 deg` on `072519`'s asymmetric diagonal reach), with local `CHEST` shifted `+1.94 deg` right of Microscope median (`16/17` positive).
2. **Manufactured intra-clip gyro drift:** On clean `~100 s` captures where true `ICM-45686` drift is `~0.45 deg/100 s`, the joint optimizer absorbed modeling mismatch into `3..9 deg` of fake linear drift.
3. **Outward upper-arm twist and floor/stature fragility:** Upper arms splayed `+-20..30 deg` outward (`dy_R`), while `6T` or off-nominal Guardian floor setups remained sensitive to proportions/floor coupling.

Instead of tuning heuristic weights blindly inside live Kotlin, we built an offline raw-signal diagnostic workflow - the **SHARK IMU Microscope** ([SHARK_IMU_MICROSCOPE_GEMINI.md](../../SHARK_IMU_Microscope/gemini-version/SHARK_IMU_MICROSCOPE_GEMINI.md)) - and constructed a clean-room flat NumPy/SciPy offline reference solver (`R1..R12`) enforcing three hard physical laws: **zero hidden `1.62 m` nominal-height priors**, **zero silent `alphaFl` VR-floor pull**, and **zero `t = 0` HMD gaze locking**.

### 1.2 Clean `R1..R7` + `R11` Front End (Shared Unchanged Across All Downstream Branches)

Raw-byte inspection under the Microscope first eliminated upstream hardware and signal bugs that no downstream optimizer could mask:

- **Firmware zeroing catch:** `smolBrain_v4_firmware` (`sensor.c`) zeroed `lin_acc` to `(0, 0, 0)` mid-motion under small deltas; fixing this in firmware yielded the clean `SLIMEHR2` reference capture `autocalib_setup_2026-12-24_005400.slimebin` (`19,832` frames, `102.84 s`, `0` drops, `0` resets).
- **SteamVR velocity offset & lead:** Quest Pro OpenVR `native_lin_vel` is referenced `~5.1..5.2 cm` away from reported `native_pos` and leads pose by `-30..-35 ms`. Removing SteamVR `lin_vel` from kinematics (`R3`) cut elbow residual RMS `2.5-2.8x`.
- **Unprojected `R_lin` before `d^2/dt^2`:** Projecting low-pass-filtered rotation matrices onto `SO(3)` before double differentiation (`proj(LP(R))`) inflated dynamic acceleration RMS `2.0-5.6x`.

The resulting `R1..R7` + `R11` pipeline proved rock-solid and remained **bit-identical** across all three parallel back-end repair efforts that followed:

- **`R1..R4`:** True arrival timestamps (`t_sample_s`, `t_sample_acc_s`), non-mutating raw hygiene (`R2A`), one universal `100 Hz` (`40 Hz BW`) Kaiser polyphase FIR resampler (`R2B`, `-82..-88 dB` stopband), zero SteamVR `lin_vel` (`R3`), strictly unprojected `R_lin` before `d^2/dt^2`, and pre-filter raw `lin_acc` polarity unflipping (`R4`, cleanly unflipping `user1` `HIP = Rz180`).
- **`R5..R7` + `R11`:** Seated/lying shin gating, `chest_sag_guard_w`, glance-safe `StandAnchor`, boot-yaw/`SO(2)`-invariant pose balancing (`R6`), scale-free `0..360 deg` `S^1` VarPro initialization (`R7`), and full-body `bodyMask` Cauchy deviance flip auditing (`R11`).

### 1.3 Why Monolithic Weighted-Soup `v3.1` (`R8`) Still Pulled Heading Rightward

Even with clean `R1..R7` inputs, verified Jacobians, and **Option B (strictly one flat physical floor `y_floor`, deleting per-side stepped floor slack)**, monolithic `v3.1` (`R8` optimizing global yaw, local mounts, straps, drift, bones, and floor in one Levenberg-Marquardt soup) still failed on `005400`:

- **Measured failure on `005400`:** `psi0_R = +7.05R` (FTS) / `+6.20R` (AM), `ancR = +8.13R`, `3.14 deg` fake drift, and `+23.7..-29.6 deg` arm `dy_R` splay.
- **Curvature hijack (`~77-80%`):** In one combined objective, bone-dependent planted-leg position closure (`R2_LEG` + `R3_FLOOR`) carried **`76.7..79.2%`** of total global-yaw curvature, outvoting bone-free dynamic `SVF_HEAD_CHEST` (`~1.05 /deg^2`) by **`~4:1`**.
- **Cross-block leakage:** `R2_LEG` deep-bend asymmetry and `R6_KNEE` torque twisted global heading `psi0`, stretched FTS `chest_tot`/`l_ti` while collapsing `h_ank`, and bought `3..6 deg` of fake `HIP`/`R_TH` linear drift. Meanwhile, `ARM_PLANE`'s `raw_orth` residual twisted upper arms `+-23..30 deg` outward.
- **Falsification of naive global reweighting (`s4fix`):** Swapping `w_bal` for uniform `1/corr_n` across the monolithic soup amplified `85 s` of quiet standing `11.5x` on `user1_060210-03` (collapsing FTS eye height `164.5 -> 149.8 cm` along `eye_h + y_floor = const`) and doubled fake `005400` `HIP` drift (`3.0 -> 5.0..6.2 deg`). Shifting `R9` variance `136x` into `1.5 Hz` `ARM_CHA` (`_SIG_CHA 0.70 -> 0.18`, `_SIG_EL 0.035 -> 0.105`) drove `+-15..18 deg` arm `dz` tilt and shrank `091304` `l_ua` (`32.2 -> 25.6 cm`).

**Conclusion:** Weights alone cannot separate conflicting physical observables. Dynamic room alignment (`phi`), local 3D torso/leg/arm mounts (`psi0, dy, dx, dz`), and proportions/floor (`bones, y_floor`) had to be **algebraically decoupled into separate solver blocks**.

---

## 2. Independent `005400` Microscope Forensics & Nikki's `t = 22.50-22.62 s` Headset-Reseat Discovery

### 2.1 Convergence and Reconciliation of Two Independent Microscopes

Two independent raw-signal `005400` Microscopes (Microscope A and Microscope B) were run before comparing solvers. Direct cross-check established what was physical ground truth versus what was a definitional convention:

- **Verified convergence:** Raw 7-body dynamic `phi_ccw` agreed to **`<= 0.397 deg`** at `tau = 0` (`<= 0.482 deg` at `tau_opt`), with exact agreement on the optical-lead shift (`+0.624` vs `+0.618 deg` CCW). Both confirmed `HEAD <-> CHEST` closure (`-0.32 deg`), zero physical body strap slip or gyro drift during `005400`, `L_SH +5.6..+5.7 mg` bias, `R_SH 3-6 Hz` tremor in `B1..B4` resetting in `B5`, `+-90 deg` true upper-arm mounts, and `-34/-30 ms` OpenVR optical lead.
- **Three reconciled Microscope discrepancies:**
  1. **Standing-window spillover (Microscope A bug):** Microscope A's `hmd_stand_open` (`0.61..3.05 s`) spilled `0.55 s` into `head_turns_1` (`2.50..15.50 s`), inflating opening HMD yaw by **`3.565 deg`** (`+5.026L` vs Microscope B's clean `1.00..2.50 s` `+1.461L`).
  2. **Incompatible `M_local` definitions (`4.5..12.3 deg` gap) & arm `phi` divergence:** Microscope B defined `M_local = I` at `open_ipose` (`stand_zero`, baking natural standing toe-out and resting arm hang into zero mount error: `L_TH -2.56, L_SH -70.69, L_UA -91.14 deg R`), whereas Microscope A extracted functional dynamic hinges (`L_TH -7.1, L_SH -76.5, L_UA -103.4 deg R`). Scoring a dynamic-hinge leg solver (`P8` `L_SH = -76.57 deg`) against Microscope B's `stand_zero` falsely penalized real toe-out as `6.20 deg` of error when it matched Microscope A to `0.07 deg`. Raw upper-arm `phi_ccw` also diverged (`+2.52 / -3.22 deg`) between coupled `1.5 Hz` arm fits (Microscope A) and 5-pass pairwise `CTRL <-> UA` fits (Microscope B).
  3. **Opposite `tau` sign conventions & mixed heading signs:** Microscope A and the solver used negative `tau` (`-34 ms`) for optical lead, whereas Microscope B metadata stored positive `lead_ms = +34/+30/+30 ms`. Parallel chats also mixed `+LEFT` (CCW) vs `+RIGHT` (CW) headline yaw metrics against different baselines until reconciled on one unified sign contract.

### 2.2 Nikki's `t = 22.50-22.62 s` Physical Headset-Reseat Discovery

Inspecting raw `.slimebin` telemetry around `19.5..24.5 s` on `005400` uncovered a physical event that **both Microscopes had missed**:

- **Raw physical observation:** From `t = 20.00 s` to `22.50 s`, both controllers hovered **`19.8..21.4 cm`** from the HMD origin (`L_y = 166.5 cm`, `R_y = 163.9 cm`, `y_hmd = 161.5 cm`) while Nikki physically reseated the Quest Pro on her skull, then began lowering her hands at **`t = 22.50-22.62 s`** (completing by `23.00 s`) and tilted her head up (`pitch +42.9 deg`) before `head_nod_pitch` (`23.5..25.0 s`) and `head_turns_2` (`25.0..29.5 s`). Both Microscopes had mislabeled `19.70..23.20 s` as `"arm_high_curl_hold"`, pooled `PRE` and `POST` head turns, and anchored `open_ipose` (`1.0-2.5 s`) pre-shift while all three solvers anchored post-shift (`t0_s = 97.50 s`).
- **Measured physical shift across `t = 22.5 s`:**
  - Standing `y_hmd`: `161.65 cm` (`open_ipose 1.0-2.5 s`, `PRE`) -> `162.90 cm` (`stand_late 96.5-98.0 s`, `POST`) = **`+1.25 cm`** vertical jump (`p_nk_y +0.75 cm`, pitch `+6.59 -> +9.09 deg`, roll `-2.08 -> -2.83 deg`).
  - HMD-on-skull lever `u_hmd2nk`: `head_turns_1` (`2.5-15.5 s`, `PRE`) = `[+0.33, -3.15, +11.88] cm` -> `head_turns_2` (`25.0-29.5 s`, `POST`) = `[-0.14, -2.71, +11.40] cm`, a **`du = [-0.47, +0.44, -0.48] cm`** shift (**`+2.29 deg`** implied skull-yaw rotation).
- **Controlled `post22.5s - full` sensitivity (`t >= 22.5 s`, `80.34 s`, `15,506` frames; `tau = 0`):**
  - **Body heading stayed virtually invariant (`A -0.07`, `B -0.15`, `C +0.004 deg`; `|dPhi7| <= 0.049 deg`, `|d_u_head| <= 0.11 cm`)** because `R5` selected `t0_s = 97.50 s` (`POST`) and nearly all dynamic energy sits after `22.5 s`, proving the `psi0_R` spread across the three solvers (`A +1.11R | B +1.38R | C +3.48R`) was pure solver physics rather than reseat contamination.
  - **FTS `waistLength` bias dropped `-1.09..-1.19 cm`** (`rawFl` shifted `-1.61..-1.94 cm` closer to zero) once the `PRE`-reseat `+1.25 cm` vertical conflict disappeared from the `71.8 s` `R2_LEG` episode.
  - **Arm `el3d` dropped `-0.55..-1.46 cm`** (`4.38..5.50 cm` post-reseat) once the high-elevation hands-on-head adjustment hold was removed.

---

## 3. Three Parallel Decoupled Investigations (`Impl A`, `Impl B`, `Impl C`)

Three independent branches forked from the same verified `R1..R7` + `R11` seed, modifying only `3..6` back-end files (`r8`, `r9`, `r12`, `pipeline_r1_r12`, plus `r10` and `leg_mount_p8_adapter` in Impl A).

### 3.1 Summary of Convergence and Divergence

| Block / Axis | Impl A (`decoupled_v32 + P8`) | Impl B (`decoupled_v31_final`) | Impl C (`prototype_v3_1_decoupled`) |
|---|---|---|---|
| **Dynamic `phi` (Block 1)** | Pure `SVF + PRIOR_U_ISO`, `psi0` pinned (`0.00 deg` `CHEST dPhiA`, `use_ch_rot_scale = False`). | Freed `psi0` alongside `u_edges`: hit `Schur(H_SVF; psi0 \| u_edges) = 0.000000`, pinning `psi0` via cold `PRIOR_U` (`23.98 rad^-2`) + `PRIOR_GAUGE` (`0.444 rad^-2`). | `SVF + ch_rot_scale_S` (`+0.46 deg` `005400` bias) + strong `hc_yaw_obs` zero-evidence pin + `CHEST` drift zeroing. |
| **Drift Gating (`dpsi`)** | `FIX-3` absent (`max(dc, dc_joint)` cross-unlock), pre-`FIX-2` spline prior, `7`-knot cap, `r9 = zero`, over-gated `user2_235908` (`0.00 deg`). | **`FIX-2`** (exact `1.0000` spline prior) + **`FIX-3`** (marginal `svf_dC_s`), `7`-knot cap, over-gated `user2_235908`; `pipeline_r1_r12.py` silently forced `r9 = zero`. | `2.5-sigma` Wald gate **silently bypassed** for all `dur > 150 s` (`spline_t0`), pre-`FIX-2` prior, `7`-knot cap, `r9 = zero`. |
| **Torso (`psi0, dy`)** | **Pure-pitch-gated `PT_whinge` (`g_pure_wy`, `g_pure_dir`) + locked torso tilt + torso-only gauge** (`005400 B1-5 = 0.99 deg`, `072519 +1.36R`). | 7-slot `PRIOR_DY_MEAN_GAUGE` fought Block 1 `PRIOR_U` -> 3-6 pass oscillation (`B1-5 = 2.97 deg`, `045455 -6.94R`, `user1_134508 +12.30R`). | Split Block 2a/2b (`0.0000` `R6_KNEE` torque), tight `0.008 rad` upright lock (`hipCh_L 0.20/0.61`), **broken `Q_walk` `1/sqrt(max(1.0, sum_w))`** (`225542 -11.80/-11.94R` from `0.57 s` stepping). |
| **3D Legs** | **`P8` 3D `SO(3)` leg adapter** (`Ry(psi0 - phi_s)` pre-rotation, vector `w_rel` hinge + flexion plane + gravity roll gauge; `1.61 deg` TH splay, sym SH rel-`HIP` `-2.20/+2.60`). | Legacy 1D `R6_KNEE` (`olsson_sym`, tight `sig_dz = 1.26 deg`; TH `5.33` / SH `6.90 deg` splay). | Legacy `R6_KNEE` in Block 2b with `PRIOR_DY = 0` (asymmetric SH rel-`HIP` `-4.57/-0.77 deg`). |
| **Arms (`R9`)** | Coupled `decoupled_r9 = False`, clean `am18 el3d` (`4.47 cm`) & FTS `l_ua` (`30.87/31.02 cm`), **FAILED arm `X -> -X` mirror (`0.1129 FTS / 0.0175 AM`)**. | Balanced sigmas (`0.50/0.045/0.75/0.16`), central-FD pose (**mirror PASS `0.0054/0.0019`**), `w_elev_G`; **AM `_PASS1_POS_SCALE = 0.50` exit bug** (`el3d 6.41/6.86 cm`, `+2.5..3.0 deg` `phi`). | Cleanest mirror (`0.0016/0.0012`), `1e-8` tol, no trailing A1; **Pass A1 `ARM_POS = 0` + `_SIG_CHA = 0.18` blew up `dxz +-16.5 deg`, `geoNR 19.63/17.55 deg`, `l_ua 34.13/34.49 cm`**. |
| **Props / Floor & `R10..R12`** | Best `props10` `waistE 1.89 cm`, `dSplE 0.64 cm`, `0.01 deg` floor-sweep `psi0` span, explicit `h_ank` in AM, `r10` GLR sort; `R11/R12` still graded `R6_KNEE`/`w_S_bal`. | `bone_cols`-only `r1_curved_bones` + `FIX-1` `R12` parity + Jacobi `R12`; `045455 waist +8.64 cm`, slowest (`255.8 s` on `792 s`). | Standalone `r8_block3_wbal = True` caused `25-29 cm` 6T floor swings (`user1_060210-03 -11.18 cm SUSP`); `block_mode = None` broke `R11/R12` parity; opt-in `SLIMEHR2` `tau`. |

### 3.2 Four Shared Defects & Key Self-Reported-vs-Code Mismatches Caught by Audit

1. **`R9` standing `dy_UA` nullspace:** Deleting `raw_orth` cured the `+-23..30 deg` banana-arm splay in all three branches, but left `ARM_CHA`, `ARM_CARRY`, and `ARM_POS` dependent only on the humerus axis once `(dx, dz)` are free, pinning `dy_UA -> ~0.00 deg` on `16/18` `am18` captures (making Impl C's `0.02 deg` `040657 -> 040823` arm `dy_R` transfer vacuous).
2. **Shared `waistLength` positive bias & `074619` `FLOOR_HEIGHT_SUSPECT`:** All three biased Nikki `props10` `waistLength` positive on `10/10` captures (`+1.89..+3.61 cm` median, `+5.17..+5.59 cm` on `005400`) and tripped `FLOOR_HEIGHT_SUSPECT` on clean `074619` (`-8.23..-9.70 cm`).
3. **`user1_134508` `R10` misattribution:** All three cleanly unflipped `R4 HIP = Rz180`, yet all three blamed `HIP` at `t ~ 85.13 s` (`-8.09..-8.12 deg`) instead of the documented physical Squat #1 `R_TH` strap slip (`25-33 s`).
4. **Long-session drift limits:** All three capped `spline_t0` at `7` knots (`132 s` spacing on `792 s`) and ran `r9_drift_model = "zero"` in full pipeline runs.
5. **Critical self-reported-vs-code mismatches caught before trusting any branch's self-report:**
   - Impl A's branch notes claimed `PLANE_ORTH` (`raw_orth`) was active, whereas `r9_arms_solve.py` had actually inherited Impl B's deletion of `raw_orth` (leaving only `raw_fwd`).
   - Impl B's AM path exited after Pass 1 (`if ctx["lock_bones"]: break`) while `_PASS1_POS_SCALE = 0.50` was still active, and `pipeline_r1_r12.py` silently forced `r9_drift_model = "zero"`, disabling Impl B's own `ARM_CHA` drift gate.
   - Impl C's `r8:3357` `else` branch silently bypassed the `2.5-sigma` drift gate on every `dur > 150 s` `spline_t0` capture (explaining why Impl C accidentally preserved `user2_235908`'s `3.44/3.47 deg` `HIP` drift while unleashing `10 deg` unverified drift shear on `user1_060210-03`).

---

## 4. Apples-to-Apples 3-Way Shootout (`210/210` Runs) & Best-of-3 Blueprint

### 4.1 Disk Overwrite Catch, Canonical Impl B Reconstruction & Subprocess Isolation (`210/210` PASS)

Before running a single benchmark, a provenance audit caught two silent harness hazards that would have invalidated a naive comparison:

- **Shared-tree overwrite catch & exact Impl B reconstruction:** Branch A had copied the shared working tree *after* Branch B had promoted into it, built `decoupled_v32` on top, and promoted back - silently overwriting Branch B's live tree (`34/35` `.py` files SHA-256 identical, sole 1-char diff `parents[4]` vs `parents[2]` in `leg_mount_p8_adapter.py`). Impl B was therefore canonically reconstructed from its post-`FIX-1` backup plus `decoupled_v31_final.diff` (`3` files: `r8`, `r9`, `r12`, `0` rejects) and verified to **exact 6-decimal baseline parity (`0.000000` diff)** (`psi0_R = +1.381812`, `eye = 160.787522`, `rawFl = +1.450247`, `R12 = OBSERVED 7/9 sigG = 2.411029`, `el3d = 6.217/6.457 cm`).
- **Defeating the `sys.path` import-hijack trap (`210/210` isolated subprocesses):** Code audit found an earlier helper script prepending the shared tree onto `sys.path`. All `210` shootout jobs (`66` Stage 1 + `144` Stage 2) were therefore executed in fresh isolated Python subprocesses asserting that every imported solver module's `__file__` resolved inside that implementation's exact root, alongside verified zero hidden `1.62 m` priors, zero silent `alphaFl`, and zero user-name branching across all three branches.

| Benchmark Suite / Gate | Impl A (`decoupled_v32 + P8`) | Impl B (`decoupled_v31_final`) | Impl C (`prototype_v3_1_decoupled`) |
|---|---:|---:|---:|
| `005400` FTS `tau=0` `psi0_R` / `ancR` (deg) | **`+1.11 / +2.18`** | `+1.38 / +2.46` | `+3.48 / +4.55` |
| `005400` `B1..B5` pitch-hinge RMS (deg) | **`0.99`** | `2.97` | `2.19` |
| `005400` walk splay `TH / SH` (deg) | **`1.61`** / `4.51` (sym rel-HIP) | `5.33 / 6.90` | `2.16` / **`3.51`** (biased rel-HIP) |
| `005400` FTS `l_ua` L / R (cm, canon `31.43`) | **`30.87 / 31.02`** | `30.03 / 29.95` | `34.13 / 34.49` |
| Mirror `X -> -X` FTS Body / Arm (deg) | `0.0002` / **`0.1129 FAIL`** | `0.0002 / 0.0054 PASS` | **`0.0000 / 0.0016 PASS`** |
| `props10` FTS `med \|ancR\|` / `\|waistE\|` / `pRMS` | **`1.83`** / **`1.89`** / `1.80` | `4.30 / 3.61 / 1.95` | `2.97 / 2.13` / **`1.77`** |
| `am18` `med \|ancR\|` / `el3d` (deg / cm) | **`0.93 / 4.47`** (`18/18 <= 3 deg`) | `2.22 / 4.73` | `1.91 / 4.66` |
| Blind transfer `040657 -> 040823` `B7 az` max / `dy` max | **`4.63 / 4.27`** | `6.72 / 6.19` | `6.84 / 9.40` |
| `user1_134508` FTS / AM `ancR` (deg) | `+5.65 / +5.20` | `+12.07 / +12.30` | `-3.71 / -3.93` |
| `user1_060210-03` sliced FTS `ancR` / `rawFl` | **`-4.41 / -4.2 OK`** | `-4.54 / -4.1 OK` | `-9.45 / -11.2 SUSP` |
| `user2_235908` FTS `ancR` / `maxDr` (deg) | `-3.68 / 0.00` | `+0.50 / 0.00` | `-1.08 / 4.03` *(gate bypassed)* |
| `user2_001549` `792 s` AM `ancR` / wall (deg / s) | **`-1.42`** / `193.2 s` | `-6.98 / 255.8 s` | `-1.96` / **`129.8 s`** |

*Note on synthetic `+-15 deg` sideways gaze:* Rotating `R_hmd` with frozen `p_hmd` produced `d_psi0 = +-1.48 deg` in Impl A (`d_phi = 1.48`, `d_dy = 0.0008 deg`) and `+-2.05 deg` in Impl B (`d_dy = 0.51 deg`). Decomposition proved **`87.3%`** of the shift came from rotating the `13.3 cm` `l_head` neck lever in `SVF_HC` without orbiting `p_hmd` around `p_neck`, while Impl B's extra `+0.57 deg` was genuine `PRIOR_GAUGE` gaze leak.

### 4.2 Why Impl A Was Selected as Host & Exact Best-of-3 Harvest

**Host architecture: Impl A (`decoupled_v32 + P8`).** Impl A was the only branch with algebraically clean Pass 1 (`SVF + PRIOR_U_ISO`, `psi0` pinned) -> Pass 2A (`PT_whinge` + torso-only gauge + full 3D `P8` legs) -> Pass 2B (proportions + single flat floor + `<= 5.55e-17 m` `u_rt` lock + 1-pass AM), winning `005400 B1..B5`, `props10`, `am18`, blind transfer, and `user1`/`user2` `447/792 s` with zero catastrophic outliers.

- **Harvested from Impl B:** `FIX-1` (`R12` rebuild parity), `FIX-2` (single-counted `spline_t0` `PRIOR_DRIFT`), `FIX-3` (marginal `svf_dC_s` drift gate), balanced `R9` sigmas (`0.50/0.045/0.75/0.16`) + central-FD pose + `w_elev_G` + `ARM_CHA` linear drift gate, and `R12` Jacobi diagonal preconditioning.
- **Harvested from Impl C:** Strong `hc_yaw_obs` zero-evidence pin + `CHEST` drift zeroing wired into `R12`, tight `R9` tolerances (`1e-8`) + no trailing Pass A1 polish, and opt-in `5 ms`-grid `SLIMEHR2` OpenVR `tau` (upgraded from component `CubicSpline`+SVD to vectorized `Slerp`).
- **Rejected cleanly:** Impl B's Block-1 free `psi0` and `R9` AM `pos_scale = 0.50` bug; Impl C's `Q_walk` normalization bug, Pass A1 `ARM_POS = 0` blowup, standalone `r8_block3_wbal`, `> 150 s` drift-gate bypass, and `ch_rot_scale_S`; Impl A's coupled `R9` mirror failure, `dc_joint` cross-unlock, and `r9_drift_model = "zero"`.

---

## 5. Phase 1 (`v3.3`): Profiling Myth-Bust, Injections 1-4 & Live Falsifications

Phase 1 copied Impl A's `16` core runtime modules into an isolated workspace and modified only `7` of them (`0` non-ASCII bytes).

### 5.1 Step-0 Profiling Busts the `P8` Speed Myth (`1.47x-1.73x` Bit-Exact Speedup, `-50.6%` Peak RAM)

Per-stage cold profiling BEFORE any physics edits overturned the assumption that `P8` caused Impl A's runtime cost: **`P8` took `< 1.5%` of wall time** (`0.18-0.33 s` on `005400`, `0.89 s` on `447 s`). Two zero-math bugs dominated runtime and RAM:

1. **`R11` cache-defeat bug (`74-94x` redundant context rebuilds):** `R10` returned an empty dict `{}` for `segment_mask`, defeating `segment_mask is None` cache checks in `evaluate_r8_residuals` / `evaluate_r9_residuals` and rebuilding solver contexts `94` times on `005400` and `74` times on `447 s`, while `R11` unconditionally ran Step-2 body/arm scans even on `0` escapes. Adding `_has_active_segment_mask`, `build_r8_eval_ctx` / `build_r9_eval_ctx`, single-build `scan_base_ctx` reuse, and skipping redundant Step-2 scans cut `R11` **`-64%..-76%`** (`10.30 -> 1.81 s` on `005400`, `23.33 -> 8.46 s` on `447 s`) and halved `447 s` peak RSS (`4,035 -> 1,970 MB`).
2. **Dead `_build_jac_sparsity` call in `r8_body_legs_solve.py`:** Confirmed zero callers across all `16` modules; deleting it saved `0.55 s` on `005400` and `5.21 s` on `447 s`.

Verified **bit-exact (`0.000000` diff)** on `005400` FTS/AM and `user1_060210-03 447 s` (with active `R10` re-solve): quiet cold wall time dropped **`1.53x`** on `005400` FTS (`28.30 -> 18.45 s`), **`1.73x`** on `005400` AM (`23.89 -> 13.77 s`), and **`1.47x`** on `447 s` (`137.05 -> 92.95 s`, peak RSS **`-50.6%`**: `4,035 -> 1,990 MB`).

### 5.2 Injections 1-4 & Two Key Surprises Resolved

1. **Injection 1 (`FIX-2`, `FIX-3`, `hc_yaw_obs`, `P8` hygiene):**
   - `FIX-2` (`PRIOR_DRIFT` 1-sigma `sum_sq = 1.000000000000000`, err `2.22e-16`) and `FIX-3` (marginal per-slot drift gate) immediately tightened `user1_060210-03` (`-4.41 -> -2.86 deg` FTS, `-4.12 -> -2.70` AM) and `user2_001549` (`-1.10 -> -0.76` FTS, `-1.05 -> -0.65` AM).
   - `hc_yaw_obs` (`_DEFAULT_P1_MIN_HC_YAW_INFO = 5.0` + Bartlett lag-2 + `PRIOR_U_ISO` ridge + monotonic post-Step-1a pin + `CHEST` drift zeroing) wired into `R12` `global_room_yaw_obs`.
   - Disabled dead `PT_copl` when `p2a_lock_torso_tilt = True`, replaced hardcoded parent-index walks with dynamic repo-root discovery + immutable `_p8_cache` (`Ry` invariance `2.83e-14 deg`), and switched cycle `>= 1` FTS to direct `cauchy (2.5)` polish.
2. **Injection 2 - Live Falsification of `r1_curved_bones = True`:**
   - The 3-way shootout had hypothesized that Impl B's `+8.64 cm` `045455` `waistLength` blowup came from Impl B's `-6.94 deg` heading shift. Single-toggle Canary-2 A/B on clean-heading `v3.3` (`045455 ancR = -0.92 / -0.96 deg`) **falsified that hypothesis**: turning `r1_curved_bones = True` on directly blew up `045455 waistLength` **`+1.91 -> +7.98 cm` (`+6.07 cm`)**, shifted `d_spl` `-0.14 -> -5.99 cm`, and degraded `pRMS` on **`4/4` FTS captures** (`045455`, `005400`, `user1_060210`, `074619`) because stiff `R1_HEAD` (`sigma = 0.014 m`, `5,102 m^-2`, `4-5x` stiffer than `R2/R3`) dumps small torso-pitch sway directly into `d_spl`.
   - **Action:** Retained the clean `bone_cols`-only switch and verified `0.0` `FIX-1` `R12` parity, with **`r1_curved_bones = False`** as the safe default.
3. **Injection 3 (`R9` synthesis + fresh `Model: "pro"` catches):**
   - Combined balanced sigmas (`0.50/0.045/0.75/0.16`), `w_elev_G` off `ARM_CHA`, central-FD pose/carry/bone Jacobians, sibling `FIX-2` `PRIOR_ARM_DRIFT` (`err = 1.11e-16`), strict **`pos_scale = 1.0`** final polish in BOTH FTS and AM, and `r9_drift_model = "linear_short"` wired end-to-end.
   - Arm `X -> -X` mirror dropped from `0.1129 / 0.0175 deg` (**FAIL**) to **`0.0017 / 0.0040 deg` (`PASS < 0.01 deg`)**, and `040657 -> 040823` arm `dy_R` tightened **`64x`** (`+0.383/-0.574 -> +0.003/+0.009 deg`).
   - **Fresh `Model: "pro"` catches:** (i) Flagged a `FIX NEEDED` curvature stall (`pass1_pose_polish` hitting `max_iter = 40` on `005400 AM` where `H_gn` overestimated 1D curved `(dy, dx, dz)` curvature `~4.5x`), resolved cleanly with strictly-descent orthogonal-invariant collinear Aitken extrapolation, bit-exact `_eval_arm_carry_vec`, and `max_d_bone_mm <= 0.25 mm` polish skip (halving quiet `r9` down to `6.80 s` FTS / `4.07 s` AM in `v3.3` and `6.12 s` FTS / `3.64 s` AM in `v3.4`, with `0` stalls); (ii) Hunk re-review caught a 1-character sign typo (`at_ub = (x >= ub + 1e-12)` -> `ub - 1e-12`), fixed and locked with Unit Invariant #8 (`lb_ub_symmetry_err = 0.0`).
4. **Injection 4 (Opt-in `SLIMEHR2` `Slerp` `tau`):**
   - Ported `use_openvr_pose_lead_tau = False` default (`5 ms` grid, `SLIMEHR2`-only, `> 0.15 s` optical gap mask before finite differencing, automatic `tau = 0.0` fallback on `SLIMEHR1`).
   - Upgraded `R_so3`/`R_raw`/`R_world`/`rot_mat` shifts to vectorized `scipy.spatial.transform.Slerp` (`max |R^T R - I| = 8.88e-16` across `246,840` matrices), keeping `R_lin` strictly unprojected and tracking `max_abs_optical_tau_s` across `HEAD`, `L_CTRL`, and `R_CTRL` for `r12["tau_locked_zero"]`. When enabled on `005400`, detects `HEAD = -35 ms, L/R_CTRL = -30 ms`, cuts `SVF_HEAD_CHEST` RMS **`-44.8%`**, and tightens `ancR` `+2.18 -> +1.52 deg`.

**Phase-1 sign-off:** `8/8` unit invariants PASS, `70/70` cold runs PASS (`0` errors, `0` regressions vs Impl A, `4.12 min` 14-worker LPT sweep), `Model: "pro"` **`APPROVE (0/0)`**.

---

## 6. Phase 2 (`v3.4`): Four-Track Forensic Audit, Steps `2.1-2.3` & Final Verification

Guided by Nikki's **clean-calibration-first mandate** (proper `~1-1.5 min` calibration captures are priority #1; messy sessions are only fixed with principled, zero-risk physics that never compromise clean data), Wave 1 ran a 4-track read-only forensic audit against frozen `v3.3`, followed by sequential verified injections (`Steps 2.1 -> 2.2 -> 2.3`) and a dedicated clean-data audit for `Step 2.4`.

### 6.1 Step `2.1`: `R11`/`R12` `P8` + `w_S_unif` Parity & Shared Masked Bartlett Helper

- **Root cause:** `R8` (`decoupled_v32 + p8_3d`) solved legs via `P8` and dynamics via `w_S_unif`, while `R11` and `R12` still graded legs via legacy `R6_KNEE` and `w_S_bal`; `R8`'s local Bartlett helper included zero-masked rows and omitted `n / (n - lag)` scaling relative to `R12`.
- **Three hidden traps resolved:**
  1. **Trap A (`R12` blind `R6_KNEE` removal):** Zeroing `R6_KNEE` without injecting `P8`'s `6x6` dynamic Fisher matrix (`H_dyn`, Obs A1+A2+B) exploded leg `local_sigma_deg` to `3,819..28,511 deg` (`0/4` legs obs) and tripped false `PROVISIONAL_HOLD` on `5/5` active captures because free `SVF` `u_c` absorbs `r_right`.
  2. **Trap B (`R12` `P8` static tilt-nullspace leak):** Injecting `P8` `H_dyn` fixed leg observability (`4/4` obs on active captures, and corrected a real bug on `005400_0_32s` where static `R6_KNEE` had hallucinated `4/4` unbent legs as observed, whereas `P8` honestly reports `0/4`), but leaving static leg tilts `dxz` free inside `H_dyn_phys` leaked `1..3.5 deg` static tilts into `sigma_global_deg` (`9.7..18.4 deg`). Freezing both static local mount blocks (`dy_cols | dxz_cols`) inside `sigma_global_deg` yielded `5/5 OBSERVED` (`1.60..3.22 deg`, `2.0884 deg` on `005400`), `281,712 deg` on `005400_0_32s` (`PROVISIONAL_HOLD`), gauge nullspace `4.31e-18`, and `X -> -X` mirror local sigma parity `0.000109 deg`.
  3. **Trap C (`R11` `dy = 180 deg` thigh-flip blind spot):** Both `R6_KNEE` ON and OFF were `100%` blind (`0.000` deviance delta) to a co-rotated `dy = 180 deg` thigh flip. Precomputed fast `P8` dynamic deviance (`build_p8_fast_scan_cache` / `eval_p8_dynamic_pair`, **`54x` faster** than uncached, `<= 5.68e-14` parity vs exact `P8`, `0.0` `ctx` mutation) closed the blind spot (`+973.8` normalized seed gain on `005400 L_TH`, `+974..+5,652` across active captures, `n_escapes = 1`, `0` false escapes).
- **Guardrail:** `r8_out["residuals"]` (`R6_KNEE_L/R`) stays intact for `R10` bout diagnostics; `w_S_unif + R6_KNEE = 0 + P8` applies strictly inside `R11`/`R12` under `decoupled_v32 + p8_3d`. `R8` and `R12` now share one masked Bartlett lag-2 helper (`r8 is r12 = True`).

### 6.2 Step `2.2`: `R10` Physical Slip Attribution (`min_glr`/`cusum`, Drift Sign Fix & Upright `g_pcb` Tilt-Slip)

- **Root causes:**
  1. **`user1_134508` `HIP@85.13 s` was a `100%` software artifact:** Raw `85..89 s` signals are the cleanest `SVF_CHEST_HIP` window in the file (`r = 0.99`, `g_pcb` shift `1.74 deg`). `_detect_svf_strap_slips` computed `glrs = [0.51, 0.16, 0.33]` and `cusum_stat`, never gated on either, and used `argmax(min_abs)` to chop the `8%` tail cliff (worsening `ancR` by `+0.54 deg`).
  2. **Squat #1 `R_TH` slip was a pitch/roll tilt slip:** `R_TH` shifted `11.80 deg` in board-local gravity `g_pcb` at `25..30 s` with only `+1.3 deg` yaw shift rel `CHEST` and `0.5%` pre-slip SVF excitation - invisible to yaw-only SVF detectors.
  3. **Two sibling bugs in `_detect_svf_strap_slips`:** Inverted drift re-injection sign (`-dpsi_nl` instead of `+np.degrees(dpsi_nl)`) and unclamped `w_d`.
- **Fixes:** Gate `_detect_svf_strap_slips` on `min_glr >= 1.5`, `max_cusum >= cusum_h`, and `_SLIP_MIN_WEIGHT_FRAC = 0.10`, clamp `w_d = min(a2, 25.0)`, fix `+np.degrees(dpsi_nl)`, and add yaw-invariant upright `_detect_gpcb_strap_slips` (`step >= 7.5 deg`, `within_med <= 2.5 deg`, `SNR >= 4.0`, contralateral + other-slot isolation `>= 4.5 deg`). Use strictly channel-isolated mask keys (`LEG_R`, `KNEE_R`, `SVF_HIP_R_TH`, `SVF_R_TH_R_SH`) rather than raw `"R_TH"` so contralateral `L_TH` is never wiped via `ok_lower_base`.
- **Measured proof:**
  - `user1_134508`: Eliminates false `HIP@85.13 s`, catches Squat #1 `R_TH` (`11.38 deg`, SNR `11.59`, `t = 32.5 s`, `mask_side = pre`), improves FTS `rawFl` **`-20.4 -> -12.39 cm`** (pre-`R10` `-21.6 -> -12.39 cm`, `+8.0 cm`) and `ancR` **`+5.65 -> +5.10 deg`** (`-0.55 deg`), and improves `AM_meta` `ancR` `+5.20 -> +4.66 deg`.
  - `user1_060210-03_sliced`: Catches late physical `R_TH` shift (`10.08 deg`, `t = 280.5 s`, `post`) with `0` regression on full `447 s`.
  - Clean specificity: **`0/28` false alarms** across all `am18 (18) + props10 (10)` (max clean `g_pcb` step `4.58 deg`), including `075400` (`z = 3.41`, honest pre-existing static mount -> `NO-TRIGGER`) and `051622` (`0` alarms).

### 6.3 Step `2.3`: Active-Noise Drift Gate, `R9` `> 150 s` Fix, Brownian Knots & Pinned-Jacobian Speedup

- **Wave-1 falsifications & empirical active-motion `SVF` drift gate (`EMP_GAC` + `2.5 deg` 1-step MAP span):** Wave 1 first falsified three intuitive guesses about why `user2_235908` (`184.3 s`) was over-gated (`w_S_unif` is constant `1/30`, not `1/N`; `spline_t0` did not dilute vs 1-DOF linear; Cauchy did not starve it). The real cause was fixed nominal `sig_r5 = 0.25 m/s^2` overstating active torso SVF noise (`0.151..0.156 m/s^2`, `g_ac = 1.18..1.21`), deflating Fisher information `2.1-2.3x` on top of `T^3` rate-Fisher scaling. Scanning all `30` clean/short captures caught a crucial sentinel (`040823` high-G walk, `h_ratio = 1.71/2.20`, `dC = 1.28/1.31`, MAP span `2.404 < 2.5 deg`, a tight `0.096 deg` margin). Pairing `EMP_GAC` (`sig_floor = 0.15`, shared masked Bartlett `g_ac`, `h_ratio >= 1.0`, `dC >= 0.75`) with a zero-cost `est_span_deg >= 2.5 deg` 1-step MAP span guard unlocks strictly `HIP` (`3.05 deg`) on `user2_235908` (`ancR +0.59 deg` better in both FTS `-3.68 -> -3.09` and AM `-4.12 -> -3.53`) with **`0/30` false unlocks** (`0.000 deg` diff vs `v3.3` on every clean capture).
- **`R9` `> 150 s` gate-bypass fix (`083107`):** `r9_arms_solve.py` previously bypassed `_eval_linear_drift_cha_gate` whenever `dur > 150 s`, fabricating **`14.29 / 18.94 deg` of fake arm drift on Nikki's clean `363.7 s` `083107`**! Extending the `ARM_CHA` Fisher-ratio + `cha_dC` gate to `spline_t0` via `e_rate` projection zeroed `083107` fake arm drift (**`0.00 / 0.00 deg`**) while cleanly unlocking genuine arm drift on `300 s` `reg_023041` (**`82.26 / 26.44 deg`**).
- **Duration-scaled Brownian spline knots (`~40 s`, `nk in [2, 21]`):** `n_knots = clip(round(dur_s / 40.0) + 1, 2, 21)` with Brownian curvature scaling (`sig_qbi * sqrt(mid_dt / 40.0)`) and scale-invariant `3.0x` low-info curvature damping preserves `FIX-2` to `<= 4.44e-16` across `nk = 6..21` and improves `792 s` `user2_001549` `ancR` `-1.31 -> -1.01 deg`.
- **Bit-exact pinned-Jacobian speedup:** Pruning pinned drift columns (`ub - lb <= 1e-12`) before allocating `J_low`/`J_e` matches dense normal equations to `rel_err_H = 1.20e-16`, `max|dg| = 0.0`, delivering **`1.50x-2.08x`** quiet cold speedup vs Impl A (`1.08x-1.41x` vs `v3.3`).

### 6.4 Fresh `Model: "pro"` Cross-Step `R10 -> P8` Mask Catch & Final `v3.4` Scorecard

During independent `Model: "pro"` review of `v3.4`, the reviewer caught one genuine cross-step bug (`L1.6` / `L4.2` / `L5.1`): `p8_inputs["seg_ok_full"]` queried `_seg_ok(s)` only by raw sensor key (`L_TH`, `R_TH`, `L_SH`, `R_SH`), missing `R10`'s channel-isolated `LEG_L/R & KNEE_L/R` masks so slipped leg samples could still reach `P8`'s 50 Hz cache. Intersecting `_seg_ok("LEG_L") & _seg_ok("KNEE_L")` (and right-side equivalent) inside `_build_problem_context` fixed `R8` re-solve, `R11`, and `R12` from one site without touching `ok_lower_base` or the contralateral leg. We added Unit Invariant #12 Case B (`4,750` frames excluded on synthetic 12-deg `R_TH` tilt slip, `L_TH/L_SH/HIP/CHEST` `100%` unmasked), cold-reverified all `23` affected/control jobs (`16/23` exact `0.000000`, `7/23` leg-masked jobs cleanly updated), and received final `Model: "pro"` **`APPROVE (0/0)`** (`L1/L4/L5 = PASS`).

#### Final `v3.4` Cold Verification Scorecard (`14/14` Unit Invariants, `70/70` Cold Runs, `0` Errors)

| Metric / Benchmark | Impl A | v3.3 P1 | **v3.4 P2 (Final)** | Delta vs v3.3 / Impl A |
|---|---:|---:|---:|---|
| Unit Invariants Suite | - | `8 / 8 PASS` | **`14 / 14 PASS`** | `+6` Phase-2 invariants (`#9..#14`) |
| Cold End-to-End Sweep (`14` LPT workers) | *(3-way: 28.12 m)* | `70/70` (`4.12 m`) | **`70/70` (`3.63 m`)** | `7.76x` vs old 3-way, `1.14x` vs v3.3 |
| `005400` FTS `psi0_R` / `B1-5` / `R12 sigG` | `+1.11 / 0.99 / 2.42` | `+1.11 / 0.99 / 2.42` | **`+1.11 / 0.99 / 2.09`** | `0.0000` heading/B1-5; honest `P8` FIM |
| `005400_0_32s` Negative Gate (`R12`) | `HOLD (13.9, 6/9)` | `HOLD (13.9, 6/9)` | **`HOLD (281,712, 2/9)`** | Honest `0/4` unbent legs |
| Mirror `X -> -X` FTS / AM Arm max (deg) | `0.1129 / 0.0175 FAIL` | `0.0017 / 0.0040` | **`0.0017 / 0.0040 PASS`** | `< 0.01 deg` PASS |
| `props10` FTS `med \|ancR\|` / `pRMS` / `\|waE\|` | `1.83 / 1.80 / 1.89` | `1.83 / 1.80 / 1.89` | **`1.83 / 1.80 / 1.89`** | `0.0000` zero regression |
| `am18` `med \|ancR\|` / `el3d` / `R10` FA | `0.93 / 4.47 / 0` | `0.93 / 4.47 / 0` | **`0.93 / 4.47 / 0`** | `0/28` FA across `am18 + props10` |
| Transfer `040657 -> 040823` `B7 az` / arm `dy_R` | `4.63 / +0.38,-0.57` | `4.63 / +0.003,+0.009` | **`4.63 / +0.003,+0.009`** | `64x` arm tightening preserved |
| `user1_134508` FTS `ancR` / `rawFl` / `R10` | `+5.65 / -20.4 / HIP` | `+5.65 / -20.4 / HIP` | **`+5.10 / -12.4 / R_TH`** | `-0.55 deg`, `+8.0 cm`, physical slot |
| `user2_235908` FTS `ancR` / `maxDr` | `-3.68 / 0.00` | `-3.68 / 0.00` | **`-3.09 / 3.05 (HIP)`** | `+0.59 deg` better, `0/30` clean FA |
| `083107` (`363.7 s` 9T) `R9` fake arm drift | *(bypassed)* | `14.29 / 18.94 deg` | **`0.00 / 0.00 deg`** | `R9 > 150 s` bypass bug fixed |
| `user2_001549` `792 s` AM `ancR` (`nk = 21`) | `-1.42` (`nk = 7`) | `-1.31` (`nk = 7`) | **`-1.01`** (`nk = 21`) | `+0.30 deg` better, `3.3x` finer knots |
| Quiet Cold Timings (`005400` FTS / AM) | `28.30 / 23.89 s` | `18.45 / 13.77 s` | **`16.87 / 12.78 s`** | **`1.68x / 1.87x`** vs Impl A |
| Quiet Cold Timings (`447 s` / `792 s` AM) | `137.05 / 193.20 s` | `92.95 s / -` | **`65.93 / 128.59 s`** | **`2.08x / 1.50x`** vs Impl A (`2.0 / 3.4 GB` RSS) |

---

## 7. Step `2.4` (`g_min`) Forensic Investigation & Decision to HOLD

### 7.1 Why `074619` Tripped `-8.23* cm` and Why `Opt0_base` Hid a Bias Cancellation

Exact Gauss-Newton force decomposition (`-H^{-1} g` at canonical bones) isolated why clean Nikki capture `074619` (physical floor `fkSt = +1.73 cm`, identical to sister capture `073402` `+1.86 cm` recorded `12 min` earlier) tripped `FLOOR_HEIGHT_SUSPECT` (`-8.23* cm`, a `-9.96 cm` error):

1. **Undamped `Sig28` spine arch during deep squats:** Live `v2` (`CalibStage1Init.kt:1115-1198`) damps `Sig28` spine curvature smoothly as knees bend (`cosK in [0.70, 0.94]`, knee bend `19.9..45.6 deg`) down to `g_min = 0.15`, whereas `v3.3`/`v3.4` hardcoded `damper_gain = 1.0`. At `dg = 1.0`, `074619`'s static deep-squat canonical sole slammed **`-4.81 cm` underground** (vs **`+0.04 cm`** at `dg = 0.0`).
2. **Uncapped Pass-2B `w_L_bal` (`32.1x..361.3x` max/median) + Quest Pro descent hysteresis:** Just `2.28 s` of `074619` squat descent received `31.5%` of all `R3_FLOOR` weight vs `9.1%` for ascent, amplifying `-38 ms` optical-lead descent drop (`-4.40 cm`).
3. **Extra `_DEFAULT_R3_COM_SINTH = 0.02`:** Cut deep-squat `R3` common-mode precision `2.92x` relative to `R2_LEG`.

Crucially, however, force decomposition across all `12` captures exposed a **hidden bias cancellation** in free-bone `FTS`:

- On **every** capture, undamped `Sig28` (`R3_FLOOR` at `dg = 1.0`) pulled `y_floor` negative (`-4.6..-12.0 cm`), while rigid-contact `R2_LEG` (coupled with `footShift = -0.05 m`) pulled `y_floor` positive (`+2.5..+13.7 cm`) by shrinking `l_th + l_ll`.
- On `005400`, `045455`, `174504`, `073402`, and `225542`, those two biases partially cancelled in `Opt0_base`; on `074619`, weak `R2_LEG` pull (`+2.82 cm`) left `-12.02 cm` of `R3_FLOOR` pull uncancelled.
- **Result of 9-option full-pipeline (`R8 + R10`) ablation:** With locked bones (`AM_canon` / `AM_meta`), damping `Sig28` (`g_min < 1.0`) improved floor accuracy on **`28/28` captures**. In free-bone `FTS`, however, **every** option that cleared `074619`'s alarm unmasked `R2_LEG`'s positive floor pull and degraded **`6/9`** (`Opt2a_g85`) to **`9/9`** (`Opt2b_g75`, `Opt2c_g65`, `Opt2d_g55`) clean non-`074619` `props10` captures by `>= 0.5 cm` on floor or `lLeg`, pushing `225542` further positive (`+0.32 -> +2.38 cm` at `g_min = 0.65`) away from its independently verified negative physical floor (`-3.5..-4.7 cm`, established strictly from non-controller evidence: standing HMD height `157.37` vs `160.42 cm`, head-pitch-corrected `pSole = -4.05 cm` / exact standing canonical FK `fkSt = -3.46 cm`, sister capture `225832` `-4.36 cm` `fkSt` / `-5.59 cm` locked-bone `AM_canon`, and `225542` locked-bone `AM_canon = -4.72 cm`).
- **Pre-`R10` ablation blind-spot catch:** Early fast pre-`R10` ablations had hidden `225542`'s `+2.06 cm` post-`R10` shift (`7/10` `props10` FTS captures trigger `R10` re-solves, moving `225542` `Opt0` `rawFl` from `-2.46` pre-`R10` to `+0.32 cm` post-`R10`), confirming that coupled floor/proportions ablations must always run the full `R8 + R10` pipeline.

### 7.2 Three Physical Proofs & Nikki's Controller-on-Floor Correction

1. **Free-bone FTS `g_min` optimization = `NO-GO` (`7/12` boundary runaway):** Sweeping `g_min in [0.15..1.00]` proved that when bones are free (`FTS`), `g_min` is collinear with `(l_th, l_ll, l_sp, y_floor)`: **`7/12` captures ran away to the boundaries (`0.15` or `1.00`)**, tripping `3` false floor alarms including clean `005400` (`+8.38* cm`) while leaving `074619` broken (`-8.74* cm`). (Under locked canonical bones `AM_canon`, `9/12` show a sharp `19-96%` interior minimum in `0.30..0.65`, recovering `fkSt` within `0.06..0.65 cm`.)
2. **Knees-in / knees-out (valgus / varus) invariance = `100%` VERIFIED:** Both live `v2` (`CalibStage1Init.kt:1165-1174`) and the Python port compute `cosK = dot(u_th, u_sh)` (pure 3D Euclidean dot product of thigh and shin up-axes with a `19.9 deg` standing deadband `cosK >= 0.94`), which is strictly `SO(3)` rotation-invariant to knees-in, knees-out, varus, valgus, and turnout.
3. **Origin of `g_min = 0.15`:** Confirmed `g_min = 0.15` is an **empirical SHARK constant** tuned inside live `v2`'s `CalibStage1Init.kt` rather than a published biomechanics parameter.
4. **Nikki's physical correction (controller-on-floor touches are NOT an exact floor anchor):** Raw VR controller-on-floor touches cannot serve as a mm-accurate physical floor reference because the shell-to-tracking-origin offset varies by controller model and grip orientation (tip vs body vs grip center) and is unknown without a per-controller CAD model. Floor touches are at most a coarse cm-scale sanity cue, and all final Step-2.4 floor proofs strictly excluded controller-on-floor assumptions.

**Verdict: HOLD Step `2.4` (`Keep Opt0_base` in `v3.4`).** Honoring Nikki's hard law of zero degradation on clean normal setups, we leave `Opt0_base` untouched in `v3.4` and defer the joint zero-compromise fix - pairing the dimensionless `Sig28` crouch damper with `R2_LEG` `TridiagVarPro` (soft random-walk foot-contact pivot `c_xz(t)`) to remove both cancelling biases together - to Phase 3.

---

## 8. Complete Decision & NO-GO Ledger + Cross-References

### 8.1 Promoted in Prototype v3.4 vs Held/Parked vs Permanent NO-GO

| Category | Item | Exact Basis / Measured Proof |
|---|---|---|
| **PROMOTED (`v3.4`)** | Decoupled `R8` (`Pass 1 SVF` -> `Pass 2A PT_whinge + P8 3D legs` -> `Pass 2B` flat floor + `u_rt` lock) | `props10 med\|ancR\| 1.83 deg`, `am18 0.93 deg`, `005400 B1-5 0.99 deg`, blind transfer `4.63 deg` max Az |
| **PROMOTED (`v3.4`)** | `R11` cache & dead-sparsity fix + pinned-Jacobian column pruning | `1.50x-2.08x` quiet cold speedup vs Impl A (`16.87 / 12.78 / 65.93 / 128.59 s`), `-50.6%` peak RSS on `447 s`, bit-exact (`<= 1.20e-16`) |
| **PROMOTED (`v3.4`)** | `FIX-1` (`R12` parity), `FIX-2` (`PRIOR_DRIFT`), `FIX-3` (marginal drift), `hc_yaw_obs` pin | `FIX-2` `<= 4.44e-16` across `nk = 6..21`; `005400_0_32s` honest `PROVISIONAL_HOLD` (`281,712 deg`, `0/4` legs) |
| **PROMOTED (`v3.4`)** | Synthesized `R9` (`0.50/0.045/0.75/0.16`, central-FD, `pos_scale=1.0`, Aitken, `>150 s` `ChA` gate) | Arm mirror `0.1129 -> 0.0017 / 0.0040 deg` (`PASS < 0.01`), `083107` fake `14.3/18.9 -> 0.00 deg`, `reg_023041` real drift unlocked |
| **PROMOTED (`v3.4`)** | Opt-in `SLIMEHR2` `Slerp` `tau` (`use_openvr_pose_lead_tau = False` default) | `max \|R^T R - I\| = 8.88e-16` (`246,840` mats), unprojected `R_lin`, `0.0` diff when OFF / `SLIMEHR1`; `-44.8%` `SVF_HC` RMS on `005400` when ON |
| **PROMOTED (`v3.4`)** | Step `2.1` `R11`/`R12` `P8` + `w_S_unif` parity & shared masked Bartlett | Closes `R11` `dy=180` thigh-flip blind spot (`+973.8` gain); honest `R12` leg FIM (`005400_0_32s` `0/4` legs); gauge nullspace `4.31e-18` |
| **PROMOTED (`v3.4`)** | Step `2.2` `R10` `min_glr`/`cusum`/`+dpsi_nl` fixes + upright `g_pcb` tilt-slip + `R10 -> P8` mask | `user1_134508` blames `R_TH` (`11.38 deg`, `rawFl +8.0 cm`, `ancR -0.55 deg`), `0/28` clean FA, `4,750` masked `P8` frames verified |
| **PROMOTED (`v3.4`)** | Step `2.3` `EMP_GAC` + `2.5 deg` MAP span gate + Brownian spline knots (`nk in [2, 21]`) | `user2_235908` `HIP 3.05 deg` (`ancR +0.59 deg`), `792 s` `ancR -1.31 -> -1.01 deg`, `0/30` clean false unlocks |
| **HOLD (Phase 3)** | Step `2.4` joint crouch damper (`g_min`) + `R2_LEG` `TridiagVarPro` soft contact pivot `c_xz(t)` | Isolated `g_min` unmasks `R2_LEG` pull, degrading `6/9..9/9` clean FTS setups; must fix both cancelling biases together |
| **PARKED (Open Physics)** | Standing `dy_UA` humeral-roll observability without `raw_orth` distortion | Deleting `raw_orth` left `dy_UA -> 0` unobservable without elbow hyperextension; needs `P8`-analogous elbow-hinge model |
| **PARKED (Open Physics)** | Duration-floored bend-free `Q_walk` fallback + sagittal-vs-coronal lateral-lean guard | Needed only for bend-free walking or pure non-turning side-bends; must scale strictly by `sum_w` |
| **PARKED (Next Port)** | Production Kotlin `SlimeVR-Server` (`alpha/v2`) port of `v3.4` (`Calib*.kt`, `-Xmx128M`) | Awaiting Phase-3 closure & Nikki decision on default `use_openvr_pose_lead_tau` policy |
| **NO-GO (Permanent)** | Monolithic weighted-soup `R8` & naive global reweighting (`s4fix`) | `R2/R3` `77-79%` curvature hijack; `s4fix` collapsed `user1` eye height `164.5 -> 149.8 cm` & doubled fake drift |
| **NO-GO (Permanent)** | Block-1 free `psi0` (`PRIOR_U`-pinned room yaw, Impl B) | `Schur(H_SVF; psi0 \| u_edges) = 0`; caused `+12.30R` (`user1_134508`), `-6.94R` (`045455`), `+-2.05 deg` gaze leak, oscillation |
| **NO-GO (Permanent)** | `Q_walk` `1/sqrt(max(1.0, sum_w))` (Impl C) & `R9` Pass A1 `ARM_POS=0` / AM `pos_scale=0.50` | Blew up `225542` to `-11.94R` on `0.57 s` steps; blew up arm `dxz +-16.5 deg` / `l_ua 34.3 cm`; degraded AM `el3d` |
| **NO-GO (Permanent)** | `r1_curved_bones = True` default & standalone `r8_block3_wbal = True` | Live A/B blew up clean `045455 waistLength` `+1.91 -> +7.98 cm`; standalone `wbal` caused `25-29 cm` 6T floor swings |
| **NO-GO (Permanent)** | Per-recording FTS `g_min` optimization & controller-on-floor exact floor anchor | `7/12` FTS boundary runaway (`005400 +8.38* cm` FA); unknown shell-to-tracking-origin offset without per-controller CAD |
| **NO-GO (Permanent)** | Bandai Namco Research Motiondataset (`CC BY-NC 4.0`) & `@WulltKlas` ("Core Chaos Fourier") | Non-commercial license (`CHECKLIST.md L5.6`); debunked physics claims |

### 8.2 Permanent Cross-References

- **Promoted Offline Prototype v3.4 Package:** [unified_proportions_and_mounting_v3_4/README.md](../../unified_proportions_and_mounting_v3_4/README.md) and [PROTOTYPE_V34_BUILD_REPORT.md](../../unified_proportions_and_mounting_v3_4/PROTOTYPE_V34_BUILD_REPORT.md)
- **SHARK IMU Microscope Handbook:** [SHARK_IMU_MICROSCOPE_GEMINI.md](../../SHARK_IMU_Microscope/gemini-version/SHARK_IMU_MICROSCOPE_GEMINI.md) (Sections `4A` and `7` updated with all 11 Cross-Angle Checks and Phase-2 traps)
- **Preceding Research Reports:**
  - [UNIFIED_CALIBRATION_5IN_AND_SIGNAL_FORENSICS_20261221.md](./UNIFIED_CALIBRATION_5IN_AND_SIGNAL_FORENSICS_20261221.md)
  - [THIGH_ROLL_AND_UNSEEDED_REPLAY_20261219.md](./THIGH_ROLL_AND_UNSEEDED_REPLAY_20261219.md)
  - [REFERENCE_REVISION_3D_MOUNTING_STORY_20261218.md](./REFERENCE_REVISION_3D_MOUNTING_STORY_20261218.md)
  - [UPPER_ARM_PHYSICS_AND_FOREARM_IMU_STORY_20261217.md](./UPPER_ARM_PHYSICS_AND_FOREARM_IMU_STORY_20261217.md)
  - [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](./CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md)
- **Engineering Governance & Limits:** [LESSONS_LEARNED.md](../../LESSONS_LEARNED.md), [CHECKLIST.md](../../engineering_review/CHECKLIST.md), [SIGNAL_DEBUG_PROTOCOL.md](../../engineering_review/SIGNAL_DEBUG_PROTOCOL.md)
