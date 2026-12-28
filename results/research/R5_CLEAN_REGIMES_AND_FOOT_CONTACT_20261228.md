# R5 Clean Shank-Pendulum Foot Contact, Ankle Stillness & Posture Regimes (2026-12-28)

- **Promoted Files (SHA-256 matched across `unified_proportions_and_mounting_v3_4/`, `to_delete/prototype_v3_5/`, and `to_delete/r5_clean_gemini/` on Windows & DGX Spark):**
  - `r5_regimes_autoid.py`: `bcedc27ceb3c838fcb190a3960697c481e42e18894fd3e0bb26e2f4ff06630a5`
  - `autoid_optional.py`: `9723934553a870079f6d916f77eb0f659ca5d76e5c49d509300270ff89cdfb4e`
- **Supersedes (R5 movement recognition, StandAnchor, posture & runtime only):** Prior `R5` implementation documented in `R5_R7_REGIMES_BALANCE_SEARCH_CLOSURE_20261224.md`. Legacy calibration weights `planted_L/R_w` and `walk_swing_w` remain strictly isolated for zero-regression `R6/R8` compatibility until `R8` is revisited.
- **Viewer Updated:** `to_delete/shark_microscope_raw_viewer/` (`export_movement.py`, `index.html`, `movement.js`, `movement-data.js`, `README.md`), regenerated on DGX Spark (`10,418,093` B, `node --check` PASS, schema parity verified across `042358`, `042708`, `223204`, `225949`).

---

## 1. Root Cause Found in Legacy `R5` (Microscope Audit Across 20 Captures)

Visual inspection of Nikki's **Movement - R5** tab exposed `planted_L/R_w` dropping during forward bends, hip circles, and walking mid-stance even while both feet remained planted. Four root causes stacked:
1. **Foot-SHOE applied to a shank IMU + broken `in_place_bend` patch:** Standard SHOE expects a frozen foot, whereas a shin pivots smoothly over a planted ankle during bends, squats, and hip circles. Forward bends also move the HMD horizontally past `v3.5`'s `0.18 m/s` gate (turning the patch off during descent/rise), and hip circles stay below its `10%` drop gate.
2. **Broken 1D log-space EM GMM:** Mapping SHOE energy into log-space split "dead-still sensor noise" from "all movement" on 12/19 captures, collapsing `gmm_p = 0` during dynamic planted motion and leaving only a harsh hardcoded fallback.
3. **Mixing two distinct physical questions:** `R5` entangled *"is the foot physically on the floor?"* (movement recognition) with *"how rigidly should `R8` pin a fixed ankle pivot?"* (calibration weighting).
4. **Additional defects & waste:** Duplicate world-`omega` pass (58-78% of runtime), `60+` unused output fields, ~700 lines of unused default `auto_id` (with a leg-scrambling `_lr_penalty` bug on `225949`), `StandAnchor` `6.0 s` yaw window misfiring `223204` into raised-arm curls, `body_still_w`/`quiet_stand_w` double-smoothing and `0.832` cap, `walk_swing_w` `0.35` static floor leaking onto head turns, world-Y `chest_sag_guard_w` dropping on pure 90-deg bends, and `non_seated_w` failing on upright chair sits, kneeling, idle lying sleep gaps (`user2_001549`), and lying-only clips (`rec_100657`).

---

## 2. Clean Merged `R5` Design (Gemini Clean `R5` + ChatGPT RC1)

### Kept / Built in Gemini Clean `R5`
- **Single-pass `omega_w` on `chunk_ok`:** Zero duplicate gyro pass, zero `99.0` sentinel bleed (`1,730 ms` total across 20 captures).
- **Monotonic Gaussian shank-pendulum curves (zero EM, zero bend hack, per-side `non_seated_L/R_w` gate):**
  - `foot_contact_L/R_w` (`0.85 m/s^2`, `0.90 rad/s`): physical foot support through standing, bends, squats, hip circles, and walking mid-stance (`0.00` on swing, chair sits, kneeling, lying).
  - `ankle_still_L/R_w` (`0.35 m/s^2`, `0.30 rad/s`): tighter stationary ankle-pivot stillness.
  - `support_with_motion_L/R_w = clip(foot_contact - ankle_still, 0, 1)`.
- **Posture-grounded `non_seated_w` / `non_seated_L/R_w`:** Linearly interpolates `cos_tilt` across sleep gaps, anchors `u_stand` to standing frames, suppresses upright chair sits (chest-pitch gap), couch/recline, kneeling (horizontal shins), and lying-only clips.
- **Clean `StandAnchor`, `body_still_w`, `quiet_stand_w`, `bend_exc_w` & `chest_sag_guard_w`:**
  - `StandAnchor`: `3.5 s` yaw-whip window, unmasked `cov_035` (`np.ones(n)`), floor-shift-invariant `hand_min_ratio` (fixes `223204` -> `21.40 s` calm stand; `040823` -> `85.30 s` skipping UI glance).
  - `chest_sag_guard_w`: `max(|dot(omega, R @ u_stand)|, |omega_y|)` guards both body-axial twist (catching two real alternating one-handed floor reaches on `225542`) and 90-deg horizontal world-Y sweeps while staying high on pure sagittal bends.
- **Decoupled optional `autoid_optional.py` (`run_autoid=False` default):** Fixes `_lr_penalty` (`lr_th` primary / `lr_sh` fallback, penalizes non-coherent swaps).

### Adopted From ChatGPT RC1 (`to_delete/gpt_r5_final_042358/`)
- **Local velocity-canceling support curves (`support_L/R_w`, `pivot_fixed_L/R_w`, `rolling_L/R_w`, `shank_still_L/R_w`, `swing_L/R_w`, `pivot_valid_L/R`):** Integrates `lin_acc` within contiguous valid runs subtracting a low-motion-weighted `+/-0.5 s` reference velocity (`486/490` fast ankle-rotation peaks vs `442/490` shank-pendulum).
- **Bilateral `stance_posture_w` and zero-floor `walk_motion_w` / `walk_motion_valid`.**
- **Strict calibration/recognition separation:** Restored exact legacy `v3.5` `planted_L/R_w` and `walk_swing_w` formulas as the calibration weights consumed by `R6/R8`, eliminating downstream shifts caused by `R8` implicitly relying on legacy bend attenuation.

---

## 3. Verification & Independent Review Summary

- **Independent Code Review (`APPROVE` — `0` BLOCKER, `3` non-blocking MINOR):**
  - Verified all 3 prior minor fixes applied (`chest_sag_guard_w` `max(axial, |om_y|)`, per-side `non_seated_L/R_w` on `foot_contact`/`ankle_still`, unmasked `cov_035`).
  - Verified zero leakage into legacy `planted_L/R_w` / `walk_swing_w`, zero `NaN`/index bugs on degenerate synthetic inputs, and exact viewer schema compatibility (including graceful fallback when optional `gpt_r5_final_042358` geometry helpers are absent).
  - Non-blocking minor notes preserved for future cleanup: (1) `stance_posture_w` inherits bilateral `0.5 * (ns_L + ns_R)` dip during single-leg knee lifts (Gemini `foot_contact` and legacy `planted` stay unaffected), (2) `walk_motion_valid` requires accel-enabled shins on 3-DOF captures (calibration `walk_swing_w` unaffected).
- **DGX Spark Unit Invariants:**
  - `to_delete/prototype_v3_5/tests/run_unit_invariants.py`: **`14/14 PASS, 0 SKIP, 0 FAIL`** (`117.49 s`).
  - `unified_proportions_and_mounting_v3_4/tests/run_unit_invariants.py`: **`14/14 PASS, 0 SKIP, 0 FAIL`** (`112.85 s`).
- **20-Capture Movement Recognition & `042358 @ 22.08 s` Planted Bend:**
  - `042358 @ 22.08 s`: legacy `planted=[0.239, 0.226]`, Gemini `foot_contact=[0.815, 0.806]`, `ankle_still=[0.175, 0.158]`, `support_with_motion=[0.640, 0.648]`, RC1 `support=[0.995, 0.995]`, `pivot_fixed=[0.738, 0.725]`, `rolling=[0.222, 0.234]`.
  - `001619` real single-leg lifts: `foot_contact` cleanly distinguishes gentle low lifts (`[0.863, 0.081]`), `stance_posture = 0.997-0.999`.
  - `223130` chair sit (`946-967 s`): `ns_med = 0.100`, `rc1_sup_med = [0.100, 0.100]`.
  - `225949` (`run_autoid=True`): `7/9` (4/4 leg trackers exact, `identified=False` honestly declines `WAIST<->HIP` tie `margin=0.00211`).
- **End-to-End `v3.5` Regression vs `eval/final_v35_phase2b.json` (33 jobs, 0 errors, `151.4 s`):**
  - `005400_fts`: `pRMS6 1.101 -> 1.105 cm (+0.00 cm)`, `LL -0.01 cm`, `floor 4.19 -> 4.14 cm`.
  - `042358_fts`: `pRMS6 1.130 -> 1.128 cm (-0.00 cm)`, `LL -0.02 cm`, `floor 2.13 -> 2.12 cm`.
  - `user2_235908_fts`: `pRMS6 0.723 -> 0.499 cm (-0.22 cm)`, `floor 19.03 -> 17.03 cm`.
  - `user1_060210_fts`: `3.075 -> 2.608 cm (-0.47 cm)`; `user1_134508_fts`: `5.869 -> 4.911 cm (-0.96 cm)`; `user2_001549_fts`: `3.575 -> 2.580 cm (-1.00 cm)`.
  - `040823_fts`: `2.522 -> 2.480 cm`; `040657_fts` (`1.615 -> 1.963 cm`) and `223204_fts` (`1.670 -> 2.093 cm`) reflect the corrected `StandAnchor` (`223204` moved off raised-arm curls onto calm stand `21.40 s`).
  - Gates: `gate1` PASS (`PROVISIONAL_HOLD`), `gate2_mirror_x` PASS (`0.0 cm, 0.0 deg`), `gate4_floor_sweep` `slope=0.9934/0.9930`, `gate5` all 5 fault checks clean.
