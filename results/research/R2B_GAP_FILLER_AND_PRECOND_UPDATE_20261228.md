# R2B Preconditioning & Local 100 Hz Gap-Filler Selection Report (2026-12-28)

- **Promoted Commit:** `1ab15c0` on `origin/main` (`unified_proportions_and_mounting_v3_4/gap_filler.py`, `unified_proportions_and_mounting_v3_4/r2_precond.py`)
- **Prototype Parity:** Byte-identical (SHA-256 matched) in `to_delete/prototype_v3_5/` and `unified_proportions_and_mounting_v3_4/` on Windows and DGX Spark.
- **Supersedes (R2B only):** `R2B` `CubicSpline` gap-spanning and bitwise value deduplication in `SIGNAL_PRECONDITIONING_100HZ_AND_R1_R4_CLOSURE_20261224.md`. `R1`, `R2A`, `R3`, `R4`, and `R7` remain untouched.

---

## 1. Problem Trigger (2026-12-27 / 2026-12-28)

Visual inspection of Nikki's recent post-driver (`SLIMEHR2`) recordings revealed repeated `HIP` dropouts during deep forward bends:
- **`042358` (Dec 27 Setup) Bend 1:** `215.0 ms` true RF blackout (`20.593-20.808 s`) followed immediately by an `87.2 ms` micro-drop (`20.818-20.905 s`).
- **`223204` (Dec 26 Setup) Bends 1 & 2:** `227.1 ms` (`16.965-17.193 s`, plus `59.7 ms` blip) and `288.0 ms` (`23.381-23.669 s`).
- All 11 other sensors remained healthy during every `HIP` blackout; both `quat` and `lin_acc` froze bitwise with `updated=0` while `connected=1` (consistent with 2.4 GHz body-fold RF shadowing at peak bend depth).

Because old `R2B` split `chunk_ok` at `MAX_BRIDGE_S = 0.15 s`, each `0.21-0.29 s` blackout triggered `R3`'s symmetric zero-phase filter edge trims on both sides of the break, discarding:
- **`1.20-1.27 s`** in `body_3_5hz` and `strap_4_2hz` (`+/-0.50 s` per side)
- **`2.41-2.48 s`** in `arm_1_5hz` (`+/-1.10 s` per side)

Inspection surfaced two additional defects inside old `R2B`:
1. **`CubicSpline` boundary-noise overshoot:** Fitting one `not-a-knot` `CubicSpline` across noisy ~200 Hz raw `lin_acc` shot 5 ms edge-noise slopes across wide gaps (`0.9-2.5 m/s^2` overshoot even inside `<= 150 ms`, and `3.3-9.6 m/s^2` across `215-288 ms`).
2. **Bitwise value deduplication:** Deduplicating consecutive identical values rather than sample timestamps turned calm stillness into fake packet gaps - causing 3 false bridges on `042358` `R_SH` (`quat` unchanged while `lin_acc` updated) and discarding 26-37% of `geom` (and up to 48-55% of `body`/`arm`) on pre-fix `SLIMEHR1` captures (`001800`).

---

## 2. Algorithm Selection (Joint Zero-Leakage Benchmarks on `042358`)

Gemini (`2,240` runs on DGX Spark) and ChatGPT (`2,907` runs) independently benchmarked gap recovery across all 12 sensors of `042358` (solid `50-1000 ms`, dashed/stuttered, and synthetic returning-tick spikes) with raw packets dropped strictly *before* `R2B` (zero data leakage) and evaluated through unchanged `R3` filters.

### Locked Design
1. **`R2B` raw resampling (`r2_precond.py`):**
   - Replace `CubicSpline` with **`Slerp`** (rotations) and **`PchipInterpolator`** (positions and accelerations) so micro-gaps cannot overshoot before `100 Hz`.
   - Switch `dedup_strict_time` (plus v1 optical repeat stripping and IMU rail checks) to **timestamp-only deduplication** (`t_sample_s >= MIN_DT_S`).
2. **Local `100 Hz` gap filler (`gap_filler.py::fill_gap`):**
   - Context window: **`+/-0.50 s` (`CONTEXT_TICKS = 50`)** on the uniform `100 Hz` grid; no global FFT, never extrapolates recording boundaries (`0` / `N-1`).
   - Gap caps: **`MAX_GAP_TICKS = 35` (`<= 0.35 s` per individual native gap)** and **`MAX_CLUSTER_MISSING_TICKS = 50` (`<= 0.50 s` total missing ticks per merged cluster)**.
   - Pastes **only** into missing ticks; every observed sample stays bitwise untouched.
   - Channel-specific method:
     - **IMU & optical rotation:** Plain order-2 Whittaker (`D = [1, -2, 1]`, `WHITTAKER_LAMBDA = 431.0`, `fc = 3.50 Hz`) on **continuous sign-unwrapped unit quaternions (`S^3`)**, renormalized back to `SO(3)`.
     - **Optical position:** Plain order-2 Whittaker (`WHITTAKER_LAMBDA = 431.0`).
     - **IMU linear acceleration:** Plain **Linear interpolation (`np.interp`)** - strictly bounded, cannot bow/overshoot, and beat every Whittaker variant on real non-spike motion across both benchmarks (edge RMS `0.163` vs `0.202 m/s^2` in ChatGPT's 2,261-case `<= 500 ms` sweep; matched or beat Whittaker on `0.15-0.50 s` bleed across all non-spike patterns A/B/C/E in Gemini's sweep).

### Rejected Alternatives
- **MATLAB-style localized Burg AR (`fillgaps`):** Designed for stationary ringing sinusoids; sags toward the local mean on non-stationary human bends (`0.6-1.6 deg` error at `215-288 ms`, `5.7 deg` at `500 ms`).
- **Density weighting & Huber IRLS (`smoothn(..., 'robust')`):** Helped only on synthetic isolated `+1.0/+2.5 m/s^2` returning-tick spikes, while cutting across real sharp peaks during fast dashed walking swings (`L_SH`/`L_TH`, `~200-250 deg/s`) and adding extra complexity. `R2A` already strips real hard impacts (`> 45 m/s^2`).
- **Replacing `R3` directly with Whittaker:** Diverges from `R3`'s 8-pole `2x zpSVF4` roll-off everywhere outside the gap (`0.48-0.65 deg` on `body_3_5hz`, `1.23-2.01 deg` on `arm_1_5hz`).
- **3D rotation-vector (`so(3)`) unwrap around outer anchors:** Replaced during code review due to `2*pi` chart singularities (see Section 4).

---

## 3. DSP Principle: `R3` Filtering vs. `R4..R12` Least Squares

- **Why bridging helps `R3` (convolution / FFT intuition):** A zero-phase filter slides a continuous convolution kernel across time. Leaving an empty hole or zero-fill creates a step discontinuity whose ringing leaks across `0.50-1.10 s` of healthy neighboring samples. Bridging smoothly before `R3` eliminates that edge-window artifact.
- **Why `bridged` ticks and `+/-1` derivative borders stay excluded in `R4..R12` (least-squares / NUDFT intuition):** Downstream calibration solves weighted least squares over observed timestamps, not uniform FFTs. Omitting a missing row creates **zero discontinuity** (analogous to NUDFT / Lomb-Scargle). Including guessed rows adds **zero new physical Fisher information**, can bias acceleration equations (`R_lin''`, `d2p/dt2`), and would artificially inflate `R12` confidence bounds.
- **Permanently masked (never un-masked on later passes):** `obs_ok` permanently skips `bridged` ticks (keeping `+/-1` borders for non-differentiated FK/pose checks); `deriv_ok` / `deriv_observed_mask` permanently skips `bridged` and `+/-1` borders (`+/-10 ms`) for centered derivatives (`R_lin''`, `d2p/dt2`, `omega`). Across all 12 sensors, this costs only **`0.07%`** of `042358` and **`0.24%`** of `223204`.

---

## 4. Code-Review Hardening & Verification (`1ab15c0`)

Independent read-only review caught 2 blockers and 3 minors in the initial implementation; all 5 were fixed before promotion and re-reviewed to **`VERDICT: APPROVE (0 BLOCKER, 0 MINOR)`**:
1. **Blocker 1 (`gap_filler.py::_rotation_fill`):** Outer-anchor rotation-vector unwrapping hit `2*pi` singularities on fast 3D spins and stutter clusters (`16-52 deg` error at `250-420 deg/s`; `177 deg` at `700 deg/s`). Fixed with singularity-free **continuous sign-unwrapped unit quaternion Whittaker (`dot < 0` flip)** + degenerate-norm guard + `assume_valid=False` (repro errors dropped: `52.5 -> 0.027 deg`, `20.0 -> 0.036 deg`, `690 dps / 179.4 deg -> 2.485 deg`, `SO(3)` ortho `<= 1.17e-15`).
2. **Blocker 2 (`r2_precond.py::precond_resample_100hz`):** `hard_fault` rows with `t_raw = NaN` (e.g. brief disconnect/pause) could leave adjacent spans fused across `chunk_ok`. Fixed via `pending_hard_break` and `hard_break_ticks` forcing a clean break even across skipped tiny islands (`0.00` leak verified).
3. **Minor 1 (`r2_precond.py`):** Tiny-island snapping now uses `t_grid[0]`-relative coordinates, skips double-hard-break trapped islands, and refuses to overwrite already-observed anti-aliased ticks.
4. **Minor 2 (`gap_filler.py`):** Added `MAX_CLUSTER_MISSING_TICKS = 50` to reject multi-second repeating stutter chains (`50` bridged, `51` rejected).
5. **Minor 3 (`r2_precond.py::_missing_timestamp_only`):** Protected `IMPACT_PAD_S` neighbor rows with `t_sample_s = NaN` and finite `lin_acc <= 45 m/s^2` from being un-masked as `clock_loss`.

### Verification Summary (DGX Spark)
- **Unit invariants:** **`14/14 PASS`** in both `to_delete/prototype_v3_5` (`112.03 s`) and `unified_proportions_and_mounting_v3_4` (`114.22 s`).
- **`042358` (Dec 27 Setup):** **`0` interior discarded ticks across all 12 sensors** (`8/12` spotless; `49` bridged ticks across 6 short runs; `60` interior `~deriv_observed` ticks == exact `bridged +/- 1`).
- **`223204` (Dec 26 Setup):** `HIP` Bends 1 & 2 bridged continuously (`0` `R3` wipeouts); all 15 optical bridged runs smooth (`step x0.11-1.07`); long `L_CTRL` / `R_CTRL` SLAM blackouts remain honestly unbridged (`chunk_ok=False`).
- **`001800` (pre-fix `SLIMEHR1`):** All 9 IMUs recovered to **`99.7-100.0%` `geom` observed** (`0` interior breaks).
- **`user1_134508` & `user2_001549`:** `user1` `R4` `HIP = Rz180` auto-repair intact (`r2 = 0.800 vs 0.365`); `user2` max single bridged run `0.33 s <= 0.35 s` with long Wi-Fi dropouts honestly unbridged.
- **Downstream `v3.5` regression check (`042358`, `223204`, `005400`, `042708`, `225949` vs `eval/final_v35_phase2b.json`):** Zero regressions (max bone shift `<= 0.07 cm`, max mount shift `<= 0.065 deg`, max floor shift `<= 0.01 cm`, all `R10`/`R12` statuses unchanged).
