# R5 Zero-Drift Closure: Clean Movement Recognition, Posture Isolation, Optional Auto-ID & Restored Viewer Geometry (2026-12-28)

## Status & Exact File Identity

This closure supersedes the earlier `40bb00b` promotion notes after independent verification identified three integration defects (loss of the viewer's second-pass geometry, unintended calibration drift on both `v3.4` and `v3.5`, and loose Gate 4 summary wording). All three defects and both secondary static-review findings are now resolved with **exact zero calibration drift** on both tracked `v3.4` and mirrored `v3.5`.

- **Promoted Git files (`unified_proportions_and_mounting_v3_4/`):**
  - `r5_regimes_autoid.py` (`_LEGACY_IN_PLACE_BEND_RELAXATION = False`, matching Git parent `f5a1e52`): SHA-256 `8ba9df5cf0be398a29cc04e56725ec846ecca5bfed4eb82b6f5aabbbfab56b32` (Windows == Spark).
  - `autoid_optional.py`: SHA-256 `54438efb4e1222100bfe159fe9ef8c3a22d1b7afa96db3150e6961b41e6e47ef` (identical across `v3.4`, `v3.5`, Windows, and Spark).
- **Research mirror (`prototype_v3_5/`, outside this Git commit):**
  - `r5_regimes_autoid.py` (`_LEGACY_IN_PLACE_BEND_RELAXATION = True`, matching pre-`40bb00b` `v3.5` Fix B): SHA-256 `9c59558b149879e3338500eb06bdf2e8b35a994402d64e1d782b68c9ee070611` (Windows == Spark).
  - `diff -u` between `v3.4` and `v3.5` `r5_regimes_autoid.py` is **strictly 1 line** (`_LEGACY_IN_PLACE_BEND_RELAXATION = False` vs `True`), eliminating the unintended bleed of `v3.5`'s in-place bend relaxation into `v3.4`.
- **Viewer (`shark_microscope_raw_viewer/`, outside this Git commit, synced Windows == Spark):**
  - `export_movement.py`: `0a6e4cc3016700a1128c5ec805c5b01ceb26be1a973472405bec3762ef660ab`
  - `movement.js` (including 1-line startup TDZ fix moving `let active=null, request=0;` above initial `makeTracks()`): `3973f753b92dc9d218bf81b5c00ab001cae31ccea5990f7a559489782f9c8e57`
  - `movement-data.js`: `865f28cfbaff0d5d82018b55f15e68f96f4fec91d2738222522f69a33e64f3e6` (`10,419,634` bytes)

---

## 1. Root Causes Resolved Since `40bb00b`

1. **Zero-drift mechanical calibration contract (`REVIEW.md` Finding 1 & 2):**
   - In `40bb00b`, keeping new contact signals under separate names did not keep the legacy calibration inputs unchanged: `stand_anchor` moved `223204` from `50.57 s` onto `21.40 s` (a `1.2 s` inter-squat breather where `WAIST` was still tilted `4.91 deg` relative to genuine calm stands), legacy `planted_L/R_w` drifted due to changed upstream gyro/posture inputs (triggering `v3.4` `R10` `R1_HEAD` bout-3 rejection over `26.10-41.42 s`, collapsing `HIP` local observability and shortening `LL` by `4.18 cm`), and `v3.4` unintentionally inherited `v3.5`'s Fix B bend relaxation (`0.22 -> 0.55 rad/s`).
   - **Fix:** Preserved all 8 legacy calibration arrays (`planted_L_w`, `planted_R_w`, `walk_swing_w`, `quiet_stand_w`, `body_still_w`, `bend_exc_w`, `chest_sag_guard_w`, `non_seated_w`) plus `stand_anchor` bit-exact against `f5a1e52` (`v3.4`) and pre-`40bb00b` `v3.5`, gated by the single explicit 1-line `_LEGACY_IN_PLACE_BEND_RELAXATION` constant.
   - All improved movement-recognition curves live strictly under non-colliding keys: Gemini shank-pendulum (`foot_contact_L/R_w`, `ankle_still_L/R_w`, `support_with_motion_L/R_w`), ChatGPT RC1 local support (`stance_posture_w`, `pivot_valid_L/R`, `support_L/R_w`, `pivot_fixed_L/R_w`, `rolling_L/R_w`, `shank_still_L/R_w`, `swing_L/R_w`, `walk_motion_w`, `walk_motion_valid`), and clean diagnostics (`non_seated_clean_w`/`L`/`R`, `body_still_clean_w`, `quiet_stand_clean_w`, `bend_exc_clean_w`, `chest_sag_guard_clean_w`, `stand_anchor_clean`).

2. **Explicit Pass-2 architectural boundary (`REVIEW.md` Finding 3):**
   - Pass 2 (`pivot_motion.py` and `stance.py`) requires post-`R10`/`R11` `pipe["r8_final"]` and `v3.5` `R12` hip-socket observability. It cannot run at Stage `R5` itself and is explicitly documented as a **post-`v3.5`-fit offline diagnostic** invoked by the SHARK Microscope viewer exporter until `v3.5` `R8..R12` is audited and promoted to `main`.

3. **Optional Auto-ID hardening (`REVIEW.md` Finding 4):**
   - `_compute_lr_penalty` now checks BOTH thigh (`lr_th`) AND shin (`lr_sh`) coherence independently whenever observable (identity `0.0`, ankle-only swap `0.35`, thigh-only swap `0.35`, both `0.70`), fixing the ankle-swap blind spot when thighs are observable.
   - Fixed the 2-movable-sensor tie edge case to require `len(scored) > 1 and margin > 0.0` instead of forcing `identified = True` on an exact tie (verified with synthetic tie test: `identified = False`, `margin = 0.0`).
   - Direct `run_r5_regimes_and_autoid()` calls default `run_autoid = False`; the full pipeline/CLI retains its historical advisory default `True`.

4. **Bounded posture gap interpolation (`REVIEW.md` Finding 5):**
   - `_interp_across_gaps_bounded` in `non_seated_clean_*` bounds linear interpolation strictly to gaps `<= 0.35 s` (`round(0.35 * grid_hz)`, matching `R2B`). Longer gaps nearest-hold valid posture without unbounded ramping across sleep dropouts (verified synthetically and on `user2_001549` `10,623` unobserved `L_TH` ticks).

5. **Restored viewer 2nd-pass geometry & startup TDZ fix:**
   - `export_movement.py` now imports exclusively from `prototype_v3_5` (asserting 1-line `r5` diff & `autoid_optional.py` SHA-256), runs Setup mode (`none`) on `042358`/`223204` and Auto-Mount mode (`meta` `.meta.json` `boneOffsets`) on `042708`/`225949`, calls `pm.run_pivot_motion(pipe, pipe["r8_final"])`, prints per-clip coverage, and asserts `> 90%` finite 2nd-pass geometry coverage.
   - `movement.js` displays actual geometry coverage, shades `shared_height_disagreement > 0.5` intervals amber with a calm cursor note and summary tag, and shows an optional `Clean ref` row when `stand_anchor_clean` differs from legacy `stand_anchor`. Independent scheduled browser review caught a TDZ startup error (`makeTracks()` -> `updateFootHelp()` reading `active` before `let active=null`); fixed by moving the declaration directly above the initial `makeTracks()` call (`node --check` PASS, bit-exact match with the Firefox-verified fix).

---

## 2. True Paired Verification Summary (DGX Spark)

- **Unit invariants:**
  - `unified_proportions_and_mounting_v3_4/tests/run_unit_invariants.py`: **`14/14 PASS, 0 SKIP, 0 FAIL`** (`130.7 s`).
  - `prototype_v3_5/tests/run_unit_invariants.py`: **`14/14 PASS, 0 SKIP, 0 FAIL`** (`161.1 s`).
- **True paired `R5`-only zero-drift parity (swapping both `pipeline_r1_r7.run_r5_regimes_and_autoid` and `pipeline_r1_r12.run_r5_regimes_and_autoid`, asserting `calls == 1` per run):**
  - **Tracked `v3.4` (`f5a1e52` `parent_r5.py` vs finalized `v3.4`, 6 clips: `042358`, `223204`, `073402`, `074619` Setup; `042708`, `225949` AM `meta`):**
    - **6/6 exact zero:** `0.000000 cm` max bone diff, `0.000000 deg` max heading/arm diff, `0` mask diffs, identical floor flags (`FLOOR_OK` / `FREE_FLOOR_AM`), `0.000e+00` max diff across all 8 legacy arrays.
    - `223204` hip circles (`26.10-41.42 s`): `0` rejected `R1_HEAD` ticks, `HIP_local_s2s_obs = True` restored.
  - **Mirrored `v3.5` (pre-`40bb00b` snapshot vs finalized `v3.5`, 14 clips: `042358`, `223204`, `005400`, `040823`, `073402`, `074619`, `174504`, `user1_060210`, `user1_134508`, `user2_001549`, `user2_235908` Setup; `042708`, `225949`, `040657` AM `meta`):**
    - **14/14 exact zero:** `0.000000 cm` max bone diff, `0.000000 deg` max heading/arm diff, `0` mask diffs, identical floor flags (including `073402` and `074619` `FLOOR_HEIGHT_SUSPECT` restored), `0.000e+00` max diff across all 8 legacy arrays.
- **Movement recognition & clean diagnostics:**
  - `042358 @ 22.08 s`: `foot_contact_L/R = 0.813 / 0.806`, `ankle_still_L/R = 0.174 / 0.158`, `support_with_motion_L/R = 0.639 / 0.648`; bit-exact `0.0` max diff vs RC1 `support_motion.py` across all 10 local-support arrays.
  - `stand_anchor_clean` (sustained upright, torso tilt + hand ratio + bounded `yaw_r_250`): `223204` selects **`10.03 s`** (`WAIST 0.11 deg`, `CHEST 0.18 deg`, `HIP 0.20 deg`, skipping both `50.57 s` curls and `21.40 s` inter-squat breather); `040823` selects **`84.93 s`** (skipping opening UI glance).
  - `223130` chair sit (`946-967 s`): `ns_clean_mean = 0.101`, `stance_posture_mean = 0.101`, `fc_L/R_mean = 0.014 / 0.178` (vs legacy `ns_mean = 0.227`).
  - `rec_100657` (lying-only): `lying_only_clip = True`, `non_seated_clean_w` max = `0.0`.
  - `225949` (`run_autoid = True`): `identified = False`, `n_active = 9`, `n_exact_match = 5`, `margin = 0.002115`, `lr_th = True`, `lr_sh = True`.
  - Independent `Model: "pro"` engineering review: **`APPROVE WITH NOTES`** (zero code blockers; verified 1-line diff, zero legacy leakage, short/zero-IMU/all-NaN HEAD edge cases, `autoid_optional.py` fixes, `movement.js` TDZ fix, zero XSS sinks, `15/15` DOM IDs).

---

## 3. Restored Viewer 2nd-Pass Coverage

| Clip | Mode | `geo_L / N` | `geo_R / N` | `shared_height_disagreement` |
|---|---|---|---|---|
| `042358` | `setup/none` | `7520 / 7643` (`98.4%`) | `7545 / 7643` (`98.7%`) | `0` ticks |
| `042708` | `am/meta` | `3944 / 3964` (`99.5%`) | `3944 / 3964` (`99.5%`) | `59` ticks (`9.21-9.79 s`) |
| `223204` | `setup/none` | `7353 / 7621` (`96.5%`) | `7326 / 7621` (`96.1%`) | `0` ticks |
| `225949` | `am/meta` | `4508 / 4579` (`98.4%`) | `4503 / 4579` (`98.3%`) | `0` ticks |
| **Total** | | **`46,643 / 47,614` (`97.96%`)** | | |

- `042708 @ 9.78 s`: combined `support_L/R = 0.468 / 0.679` (local `0.996 / 0.996`, `source = 2/2`, amber disagreement shading over `9.21-9.79 s`).
- `042358 @ 22.08 s`: combined `support_L/R = 0.933 / 0.979`, `shank_still_L/R = 0.135 / 0.129`.

---

## 4. Safety Gates & Honest Pre-Existing Gate 4 Status

- Gates 1 (`005400_0_32s`), 2 (mirror symmetry on `042358` / `005400`), and 5 (fault injections) all completed cleanly (`aborted = False`, all `gate5_*` `OBSERVED`).
- **Gate 4 (`gate4_floor_sweep`): pre-existing `pass: false` (unchanged by `R5`).**
  - `042358`: `raw_y_floor` linearity `slope = 0.9940` passes, while `enforce_floor_zero = True` produces `LL` span **`8.13 cm`** (`46.05..54.18 cm`, exceeding `< 0.20 cm` limit).
  - `005400`: `raw_y_floor` linearity `slope = 0.9950` passes, while `enforce_floor_zero = True` produces `LL` span **`5.01 cm`** (`41.75..46.76 cm`, exceeding `< 0.20 cm` limit).

---

## 5. Open Watch-Items Logged for Future Stages (Not Fixed in `R5`)

1. **`R8` single-frame `R_stand[WAIST]` sensitivity:** On `223204`, selecting a single-frame anchor with `WAIST` tilted `4.91 deg` (`21.40 s`) alone shifted `v3.5` `LL` by `-2.24 cm` (`pRMS6 1.671 -> 2.093 cm`). `R8` should not depend critically on a single-frame waist snapshot.
2. **`R8` anchor-driven floor flips:** On `073402` and `074619`, moving `stand_anchor` alone flipped floor status (`FLOOR_HEIGHT_SUSPECT` -> `FLOOR_MOVEMENT_DISAGREEMENT` / `FLOOR_OK`) and shifted `LL` by `+4.13..+6.28 cm`.
3. **`R8` legacy `planted_L/R_w` coupling & Gate 4 `enforce_floor_zero`:** `R8` still relies on legacy `planted` bend attenuation rather than clean `R5` `foot_contact` / `ankle_still`, and Gate 4's `LL` span under forced floor clamping belongs in `R8`.
4. **Minor non-blocking `R5` / viewer notes from Pro review:**
   - `_select_stand_anchor_clean` does not exclude `lying_only_clip` from `primary_cand` (`rec_100657` reports `used_fallback = False` at `17.67 s` even though `non_seated_clean_w == 0`).
   - `ch_tilt_clean` substitutes `0.0 deg` on rare ticks where `observed_mask` is True and `chunk_ok` is False.
   - `autoid_optional.py` 2-movable-sensor tie uses strict `margin > 0.0` (a tiny float-noise epsilon can be added if symmetric roundoff ties appear).
   - `movement.js` minor defensive guards (`Number.isFinite(cleanAnchor.t0_s)`, `control.width <= 0`, `span > 0`).
   - Repackaged `verify_r5_zero_drift.json` `001619` single-leg-lift probe used `th_l < 0.45 & th_r > 0.85` (`0` ticks matched); re-check probe threshold when running future `R5` corpus checks.
