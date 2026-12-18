# Offline Reference Revision (`ref_v5`): Full 3D `SO(3)` Leg Mounting, Slice Proportions Cross-Check & Full-Corpus Validation (2026-12-18)

- **Date:** 2026-12-18
- **Offline Reference Version:** `REF_ALGO_VERSION = "ref_v5"`, `compute_ref_algo_hash() = 9825a1852e698eed0072c62918e72a04901ef99ed6524197a527c4d95ccd13d4` (short `9825a1852e69`)
- **Companion Live Server Baseline (Untouched):** `SlimeVR-Server origin/alpha/v2 @ e21ba3e23` (`dist/slimevr.jar` = `26,537,409 B`, SHA-256 `12fed36057891b609223c14cd71edcef8b3638b3c678f30ff9b5435d2cebfdd8`)
- **Promoted Production Modules:** `tools/offline_leg_mount_3d.py`, `tools/offline_proportions_crosscheck.py`, Pass 1 <-> Pass 2 integration in `tools/offline_pose_reconstructor.py` and `tools/offline_attachment.py`, and permanent Tier-1 regression suite `tools/tests/test_ref_v5_leg_mount_3d.py` (`14` tests; `126/126` full `tools/` pytest PASS)

---

## 1. First-Principles Vision and the `083107` Contradiction

While inspecting `rec_2026-12-18_083107` (a 6-minute post-calibration wear session containing continuous walking, squats, calm standing, and held-out 6-DoF VR controllers placed on top of both knees) in the 3D Replay Viewer, Nikki spotted an unmistakable physical contradiction: **both the live avatar and the `ref_v4_4` offline reference showed her legs crossed inward like an X** (`R_TH` rolled `-8.91 deg` inward, collapsing standing knee width to `17.48 cm` vs `25.91 cm` hip width), and the right knee failed to follow the controller sitting directly on top of it.

At the same time, the Replay Viewer's **Reference Inspector** displayed `Local Mounting on Bone (twist, pitch, roll)`, `Local Position on Bone`, and `World Yaw Drift` (Pass 1 dashed vs Pass 2 solid) as if full 3D bone mounting were already being solved.

Before touching code, Nikki laid out the first-principles architecture of what an honest offline reference solver should be:
1. **No magic ("garbage in, garbage out"), but use all motion across the entire recording non-causally:** When a recording genuinely lacks motion on a joint, nothing can invent information. When it does contain walking, squats, bends, kneels, and standing, the offline solver sees both past and future across the entire timeline.
2. **Respect priors without letting a bad initial state permanently break the skeleton:** Use verified canonical proportions for known users (and cross-check them against the recording rather than trusting them blindly), and recover true mounting over time whenever real motion contradicts the saved initial mounting `L_0_init`.
3. **Natural physics order across iterative Pass 1 <-> Pass 2 closure:**
   - Map high-observability motion quality per joint across the whole timeline.
   - Solve 3D PCB-frame strap positions `u_c(t)` from joint-center linear acceleration.
   - Solve full 3D bone mounting (`twist`, `pitch`, `roll`) over time using joint kinematics and closed-chain geometry, smoothly tracking strap slips and correcting bad initial mounts.
   - Cross-check proportions on balanced high-quality motion slices (flagging mismatch or bad Guardian floor; recovering only when no canonical profile exists and excitation passes).
   - Solve world yaw drift / heading and feed refined Pass 1 estimates back into Pass 2 until physical closure holds.

---

## 2. Code Audit: What `ref_v4_4` Actually Solved vs. Why `083107` Starved

Auditing `tools/offline_pose_reconstructor.py`, `tools/offline_attachment.py`, `tools/offline_knee_attachment.py`, and `rec_2026-12-18_083107.ref.npz` confirmed that the contradiction was 100% real:

### A. Gap Matrix (`ref_v4_4` Reality)

| Requirement | `ref_v4_4` Reality | Verdict |
|---|---|---|
| Time-varying 3D PCB strap offsets `u_c(t)` across Pass 1 -> Pass 2 | Solved on 10 s knots for all 9 slots (`3 Hz` joint-center accel) with DCS wobble weights | Matched |
| Non-causal forward-backward world yaw drift (Pass 1 -> Pass 2) | Solved on `9x9 S^1` graph + `1.5 Hz` arm circular HMM (`arm_hmm_v4_4.py`) | Matched |
| Full 3D bone mounting (`twist`, `pitch`, `roll`) recovered from the recording | Pitch and roll were locked to `0.00 deg` on ALL 9 slots (`offline_attachment.py` allocated only 4 dims `u_xyz + extra_world_yaw` on legs; `fit_torso_tilt = False` hardcoded on torso); `obs_mount = 0.00` across all 4 legs in `083107` | Missing / Starved |
| Motion-slice proportions cross-check / recovery | Assumed injected `etalon/user_proportions.json` (or `.meta.json`) as fixed truth with zero verification | Missing |
| Coupled Pass 1 <-> Pass 2 3D mounting + heading closure | Fixed 2-pass loop over `u_c(t)` and 1D yaw only | Partial |

### B. Physical Equation Separation (Which Observable Governs Which DOF)

- **Why 3D joint acceleration alone cannot detect a constant `-9 deg` thigh roll:** The joint-center acceleration identity `a_knee = a_th + K_th * u_th` is algebraically invariant to any constant 3D rotation of the bone frame once `u_th` co-rotates in bone coordinates. Acceleration determines **3D PCB strap offsets `u_c(t)`** and **world yaw drift**, not constant bone pitch or roll.
- **What directly observes `-9 deg` thigh roll across walking and squats:**
  1. **Vector knee flexion hinge (`omega_rel` across `20-50 deg` steps and squats):** A `-9 deg` relative thigh-shin roll produces a direct `~9.5 deg` out-of-plane hinge residual on every knee bend (`-9.47 deg` walking, `-10.99 deg` squatting on `083107`).
  2. **3D sagittal flexion plane vs dynamic hinge:** The static flexion-plane twist `m_B1` amplifies relative roll by `cot(phi)` (`(m_B1 - m_w) / cot(phi) = -9.9..-10.1 deg` Right, `+4.1..+4.4 deg` Left on `083107`).
  3. **Bilateral calm upright standing gravity alignment:** Across 4 calm upright bouts on `083107`, raw standing roll measured `R_TH = -8.91 deg`, `R_SH = +0.18 deg` (`R_TH - R_SH = -9.09 deg`, agreeing with the dynamic walking hinge to `0.38 deg`).
  4. **Held-out blind 6-DoF controllers on knees (never fed to the solver):** Clean Left knee sat `-11.73 cm` medial / `+13.96 deg` outward azimuth while Right knee under `ref_v4_4` sat `-5.99 cm` / `+5.33 deg` - a `+5.75 cm / -8.63 deg` L/R mirror asymmetry.

### C. Step 1 Root Cause: The `q_ab` Roll-Error Paradox

`083107` (`363.67 s`, `59,113` frames, `0` drops/resets) had `65.63 s` of calm upright stance, `155.0 s` of walking (`21.29 s` Left / `22.90 s` Right clean `20-50 deg` knee flexion at `|omega_flex| > 30 deg/s`), and `5.55 s` of deep squats - more clean upright flexion (`1,769 L / 1,964 R` 50 Hz frames) than `001619` (`1,456 L / 1,298 R`).

Three 1D-only gates cascaded to complete starvation when `R_TH` carried `-9.12 deg` initial roll:
1. **`q_twist`:** Penalized `max(|w_rel_th.y|, |w_rel_sh.y|) / ||w_rel||` over `[0.05, 0.30]`. Roll projects pure flexion angular velocity onto bone-Y, killing `-79.4%` Left (`1,769 -> 365`) and `-88.8%` Right (`1,964 -> 220`).
2. **`q_ab` Roll-Error Paradox (fatal blow):** Static flexion-plane `m_B1` amplified relative roll by `cot(phi)` to `16-29 deg >> 12 deg` over `phi in [22, 46] deg`, killing `93%` of remaining Right frames (`220 -> 16`).
3. **RTS bin floor (`dt_sum >= 0.08 s`) + 4th-power zero-prior shrinkage:** Right had `0` passing bins (`max_dt = 0.055 s`, `obs_mount = 0.0000`), and Left had `1` bin (`prior_ratio = 269.7`, `obs_mount <= 0.0037`), crushing a real `~8.6 deg` `L_SH` twist down to `+0.05 deg`.

### D. Confirmed `NO-GO`: Why `fit_torso_tilt` Remains Locked `False`

Testing `fit_torso_tilt = True` on `083107` confirmed the known 3-DOF torso observability wall: freeing torso pitch/roll reduced the acceleration objective by only `-0.20%` (`3539.7 -> 3532.7`) with unobservable local data-only uncertainties (`HIP [57.0, 14.2]`, `WAIST [17.5, 17.6]`, `CHEST [10.0, 11.6] deg`), while fabricating an S-spine curvature dipole (`HIP +4.42 pitch / +5.61 roll`, `WAIST +2.32 pitch`, `CHEST -2.17 pitch`) and leaking `R_TH`'s `-9 deg` roll into fake `HIP` roll. Torso pitch/roll therefore remains strictly locked at `0.000000 deg` (`fit_torso_tilt = False`).

---

## 3. Promoted `ref_v5` Architecture & Geometric Traps Solved

### A. Full 3D `SO(3)` Leg Mounting Solver (`tools/offline_leg_mount_3d.py`)

Plumbed cleanly through Pass 1 <-> Pass 2 of `tools/offline_pose_reconstructor.py` and `tools/offline_attachment.py` (`K_pcb` invariant, arms `7..8` untouched, zero Replay Viewer schema changes because `_snapshot_inspector_pass` already exports `YXZ` `[Twist, Pitch, Roll]` of `L_0_init^T @ L_mount_ref`):

- **State & Smoothness:** Coupled 6-DOF `M_th(t), M_sh(t) in SO(3)` per leg on 10 s knots solved via block-tridiagonal `so(3)` Cauchy-IRLS Gauss-Newton with per-tracker strap-spin changepoint loosening (`offline_knee_attachment.py` `>= 35 deg` preserved for `001619`).
- **Obs A1/A2 (Vector `omega_rel` Knee Hinge, `phi in [20, 50] deg`, `|w_rel| > 30 deg/s`):** Uses yaw-aligned `w_rel_W = w_sh_W - w_th_W` to constrain bone-Y twist directly and differential roll via `u_th.y - cos(phi) * u_sh.y`.
- **Obs B (3D Sagittal Flexion Plane):** Turns the old `q_ab` roll-error paradox into a positive observable (`b_th x b_sh` co-planar with `e_x`), constraining both twist and differential roll.
- **Obs C (Bilateral Calm Upright Standing Gravity Gauge):** Anchors sagittal pitch and common-mode roll ONLY when **both Left and Right legs simultaneously** are valid, upright (`ry_min_all4 > 0.955`), calm (`|w| < 10 deg/s`), and straight (`phi_L, phi_R` tapered `[10, 13] deg`), with precision normalized to dynamic `obs_dyn` so zero flexion produces exact `M = I` (`max|M - I| = 0.00e+00`, `obs_mount = 0.0000`).

#### Four Real Geometric Traps Caught and Solved Before Promotion
1. **Seel Pure-Scalar EIV Bias:** Shin wobble inflates `||w_sh|| > ||w_th||`, biasing scalar Seel to `-21.9 deg` on `083107` -> solved by vector `w_rel`.
2. **Pitch Nullspace Cheat (`Obs A/B`):** Unconstrained Gauss-Newton pitched thighs `-12 deg` / shins `+14 deg` to shrink `phi` and cheat `sin(phi)` in `Obs B` -> solved by zeroing pitch Jacobian columns in dynamic hinge terms.
3. **Biological Screw-Home Common-Mode Roll Leak (`174741`):** `1.5 deg` tibial rotation amplified by `1 / (1 - cos(phi))` into `+-5.4 deg` fake common-mode roll -> solved via `u_th.y - cos(phi) * u_sh.y` and projecting `Obs A2/B` roll Jacobians strictly onto differential roll (`r_th - r_sh`).
4. **Single-Leg Contrapposto Stance Bias:** Per-leg standing gating admitted `65-85%` single-leg weight-shifted stance frames (`+3.8..+5.6 deg` inward planted-leg bias, widening `085001`/`023041` `KNEE_W` by `+4.0..+4.8 cm`) -> solved by requiring simultaneous bilateral L+R calm standing, cutting `085001` `ANK_W` widening `-75%` (`31.40 -> 25.88 cm`), `023041` `ANK_W` widening `-96%` (`34.48 -> 28.94 cm`), and tightening `083107` blind-GT L/R symmetry (`+2.11 -> +1.81 cm`).

### B. Slice-Based Proportions Cross-Check (`tools/offline_proportions_crosscheck.py`)

Reuses production Kotlin `UnifiedCalibrationSolver` via `EtalonReplayRunner --calib-windows` (all 9 torture captures in ONE parallel JVM batch in `5.74 s`), with mount-invariant ~10 Hz squat/bend harvesting (`max_drop >= 0.36 m`, round-trip upright anchors, sitting/kneeling/lying/stairs rejection) and a 3D-mount-invariant coupled-pair strap-spin detector (`>= 30 deg` step across calm upright 3 s bins -> caught `001619` `[118.03..121.74 s]` `71.4 deg` and `[144.32..151.09 s]` `67.6 deg` with `0/8` false triggers).

Policy: **Verify First, Recover Only When Missing and Excited:**
- **Verify First (Canonical Provided):** `VERIFIED_MATCH` on `083107`, `001619`, `174741`, `062454`, `user1_060210-03`, and `user1_060210-01` (`1.06..3.98 cm` max diff); cleanly flags Steam Frame bad floor on `user2` (`+20.55..+30.13 cm`, `LL` within `0.41 cm` of tape) and wrong-user mismatch (`12.12 cm`); skips low-excitation or stair-walking clips honestly (`023041`, `085001`, `user2_000218`).
- **Blind Recovery (Canonical Withheld):** Recovers Nikki (`174741` `2.17 cm` max err), `user1` (`1.05 cm`), and `user2_235908` (`LL 40.44` vs `40.78 cm` tape). Under combined upside-down thighs + free floor + shallow flat bends (`user2_234905`), blind mode shrinks `eyeHeight` `-12.97 cm` (matching the known calibration excitation floor), confirming why verified canonical proportions remain locked for known users.

---

## 4. Independent Sharded `Model: "pro"` PR Review & Hardening

Following promotion into production `tools/`, an independent two-shard `Model: "pro"` engineering review (Shard A: geometry, `SO(3)` math, and signal processing; Shard B: integration, numerical guards, proportions cross-check, and tests) caught **9 real `FIX NEEDED` items**, all fixed and regression-tested:

1. **`0.0 * NaN` / block-tridiagonal solve fallback & `L_off` cleanup:** Guarded NaN propagation in weighted linear algebra and cleaned up unused `L_off` bookkeeping.
2. **`_so3_log` near `pi`:** Added robust near-`pi` axis extraction to prevent singular `sin(theta)` division near 180-deg rotations.
3. **`Obs A1` `> 90 deg` global basin:** Prevented local-minimum trapping when initial mounting twist exceeds 90 deg.
4. **In-bin spin bracketing + merge sort:** Fixed changepoint bin bracketing and deterministic merge ordering when spin intervals fall inside a knot bin.
5. **`_enclosing_clean` spin fallback drop:** Removed a stale fallback path that could bridge across an unbracketed spin boundary.
6. **Zero-quat / `NaN` `g_stand` and arm guards:** Added finiteness and unit-norm guards before transforming standing gravity and arm quantities.
7. **`_guess_user_for_path` parity:** Aligned user-guessing rules across `offline_proportions_crosscheck.py` and existing `tools/` loaders.
8. **Unused `BONE_KEYS_13` import:** Cleaned dead import in `offline_leg_mount_3d.py`.
9. **6 new Tier-1 regression tests:** Added targeted tests covering near-`pi` log map, `> 90 deg` basin recovery, zero-quat/`NaN` guards, in-bin spin bracketing, zero-flexion exact identity hold, and `ref_v5` parity (`tools/tests/test_ref_v5_leg_mount_3d.py`: `14` tests total; `6` existing test files updated from hardcoded `ref_v4_4` to `ref_v5`/`REF_ALGO_VERSION`; full `tools/` pytest **`126/126` PASS**).

A fresh `< 4 min` `Model: "pro"` Hunk Re-Reviewer audited the fix diff and returned **`APPROVE (0 FIX NEEDED)`**.

---

## 5. Final Verified `083107`, Torture-9, `66/66` Rebuild & `45/45` Continuous Gate

### A. Final Promoted `083107` Sanity (`ref_v4_4 -> ref_v5`)

| Metric | `ref_v4_4` | `ref_v5` (Promoted) | Outcome |
|---|---:|---:|---|
| Max bone stretch / physics NaN | `0.000000 mm` / `0` | **`0.000000 mm` / `0`** | Exact `SO(3)` |
| Torso `0..2` pitch/roll | `0.000000 deg` | **`0.000000 deg`** | `fit_torso_tilt = False` preserved |
| Standing `R_TH` roll | **`-8.91 deg`** | **`-0.14 deg`** | `P1/P2` solved roll `+8.84 / +8.86 deg` |
| Standing `KNEE_W` (`HIP_W = 25.74 cm`) | **`17.48 cm`** | **`25.87 cm`** | X-leg collapse cured |
| Leg `obs_mount` | **`0.000`** | **`0.358`** | Starvation cured |
| Held-out blind controller-on-knee GT | `+5.75 cm / -8.63 deg` | **`-68.5%` inward / `-65.7%` azimuth** | Independent optical validation |
| Arm `7..8` world-yaw delta | ref | **`<= 0.039 deg`** | Zero arm bleed |
| Live-vs-ref Normal MAE (`dur10`) | `4.4134 deg` (`426.8 s`) | **`4.3829 deg` (`408.3 s`, `-18.5 s`)** | Clean improvement |
| Live-vs-ref `Eq0` MAE (clean exc) | `1.0291 deg` (`0/0/0`) | **`0.9617 deg` (`0/0/0`)** | Clean improvement |

Across the 9-capture torture suite (`083107`, `001619`, `174741`, `023041`, `062454`, `085001`, `user1_060210-03`, `user2_234905`, `user2_235908`): `9/9` achieved `0.000000 mm` stretch, `0` physics NaNs, `0` flips, exact `0.000000 deg` torso P/R, zero arm regression (`<= 0.039 deg`), clean `001619` `103.5 deg` thigh-spin tracking, preserved `user1` `O_24 HIP=Rz180`, and recovered `user2_234905` `-31.0 / -69.7 deg` inner-ankle shin twists (`R_SH` hinge OOP RMS `47.3 -> 21.6 deg`).

### B. Parallel `66/66` `.ref.npz` Cache Rebuild & Mirror (`Win == Spark`)

- **Split execution:** Windows (`13` captures, `15.037 GB`, `min_avail = 11.70 GB`) + DGX Spark (`53` captures, `35.105 GB`, `taskset -c 1-9,11-19`, `min_avail = 22.08 GB`, STT `:8002` HTTP `200`).
- **Verification (`66/66` PASS):** Total `50.143 GB`, **`66/66` SHA-256 bit-identical (`Win == Spark`)**, **`66/66` `ref_cache_lookup.py` HIT**, `0` NaN/Inf across all 25 float arrays, max meta & computed bone stretch **`4.33e-12 mm` (`0.000000 mm`)**.
- **Cleanup:** Obsolete `processing_cache/ref_cache/ref_v4_4/` deleted cleanly on both Windows and Spark (`50.143 GB` / `46.7 GiB` freed on each host).

### C. Full `45/45` (`14.42 hr`, `8,251,877` Frames) Spark Continuous Gate & Baseline Re-Freeze

Executed on DGX Spark (`--mode both --max-speed`, `taskset -c 1-9,11-19`) against untouched `SlimeVR-Server @ e21ba3e23` (`dist/slimevr.jar` SHA-256 `12fed360...fdd8`, `45/45` instant `ref_v5` cache HITs in `2.73 s`, total wall `317.17 s`):

- **Normal (`all_sessions`, re-frozen `etalon/baseline_shark_v2.json`, `3,867,948 B`, SHA-256 `ba8d3b318e6baf1a372256c7e7b44642e997e70edebee52cb77fc65a3878d69c`, Win == Spark):**
  - Overall MAE: `6.2294 -> 6.2050 deg` (`375` scored slots; matched `375`: `6.2077 -> 6.2050 deg`, `0W/0L >= 0.5 deg`; `230708 L_UA` borderline `0.55%` sliver `sigma_min = 16.39 deg` masked honestly).
  - Body `0..6`: `6.1114 -> 6.1087 deg` (`308` slots). Arm `7..8`: `6.7637 -> 6.6479 deg` (matched `67`: `6.6503 -> 6.6479 deg`).
  - Mount MAE: `4.1838 -> 5.4575 deg` (`264 -> 272` scored slots, `+8` newly unmasked leg slots: `083107 R_TH/R_SH`, `095645` all 4 legs, `004611 L_TH/L_SH`).
  - Clean excursions (`2/5/10 s`): `470/416/359 -> 459/413/358` (`dur10` `13,422.7 -> 13,367.3 s`).
  - Stop gate: `0` NaN, `0` lockups, `0` flips, `maxLiveStretch = 0.000520 mm`, `maxRefStretch = 0.000000 mm`, self-diff `0/13,830` rec KPI cells changed (`0.000000 EXACT MATCH`).
- **`Eq0` (`all_sessions_eq0`, `ref_canonical`, re-frozen `etalon/baseline_shark_v2_eq0.json`, `3,591,994 B`, SHA-256 `9dbdd6ba15aad57b8df20c26328fe1a67f78d10fb87dd59ea6aa44d04a102c41`, Win == Spark):**
  - Overall MAE: `1.8988 -> 1.9000 deg` (`375` scored slots; matched `375`: `1.8656 -> 1.9000 deg`).
  - Body `0..6`: `1.5362 -> 1.5799 deg` (`308` slots). Arm `7..8`: `3.5412 -> 3.3712 deg` (matched `67`: `3.3796 -> 3.3712 deg`).
  - Mount MAE: `1.3386 -> 2.5931 deg` (`264 -> 272` slots).
  - Clean excursions (`2/5/10 s`): `157/131/102 -> 155/134/103`.
  - Stop gate: `0` NaN, `0` lockups, `0` new flips (`095645` unchanged `28`, `0` across all other `44/45`), `maxLiveStretch = 0.000490 mm`, `maxRefStretch = 0.000000 mm`, self-diff `0/14,081` rec KPI cells changed (`0.000000 EXACT MATCH`).
- **Top-1/2/3 `Eq0` Yaw Delta Audit (Honest Unmasking Proof):**
  - Top-1 `043013 L_SH (+5.85 deg)`, Top-2 `231822 R_SH (+4.05 deg)`, and Top-3 `043013 L_TH (+3.07 deg)` occur cleanly at manual yaw resets where `ref_v4_4` had starved to `0 deg` mounting while `ref_v5` recovered the true `5-9 deg` 3D leg mount. Crucially, live SHARK actively converged toward `ref_v5` after manual resets (e.g. `231822 rc=5: -12.87 -> -3.28 deg`, `+9.67 deg` applied convergence), proving `ref_v5` is physically closer to reality than `ref_v4_4`.
- **Notable Per-Capture Wins:** `083107` Normal `4.4134 -> 4.3829` (`dur10 -18.5 s`) and `Eq0` `1.0291 -> 0.9617` (`0/0/0` exc); `001619` `R_SH` Normal mount MAE `12.60 -> 6.16 deg` (`-6.44 deg`); `085001` `Eq0` `2.2338 -> 2.0664` (`dur10 -24.5 s`).

---

## 6. Honest Physical Limits Retained

1. **Natural Human Q-Angle (~1-3 deg) vs Zero-Roll Standing Target:** `Obs A2/B/C` target `0 deg` relative thigh-shin roll and vertical standing legs without a per-person anatomical Q-angle prior, gently straightening mild `~1-2.5 deg` natural valgus to `KNEE_W ~ HIP_W`. Without optical knee markers, `~2 deg` is the honest pure-IMU biomechanics floor.
2. **Torso 3-DOF Observability Wall (`fit_torso_tilt = False`):** Remains strictly locked to `0.000000 deg` to avoid S-spine curvature dipoles and hip-to-thigh roll leakage.
3. **Blind Proportions Under Combined `invthigh + floor_free + shallow bends`:** Step 3 remains strictly **Verify First** (flagging mismatch or bad floor without mutating verified canonical profiles) and **Recover Only When Missing and Excited**.
