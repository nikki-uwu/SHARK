# Prototype v3.1-v3.4 Stages R5, R6, and R7: Microscope Verification & Closure Report

- **Date:** 2026-12-24 (promoted to permanent `results/research/` alongside `unified_proportions_and_mounting_v3_4/` on 2026-12-25)
- **Scope:** Stages **R5** (Continuous Motion Regimes & Blind Auto-ID), **R6** (Pose-Space Balancing & Band-Specific Tail Masks), **R7** (Coarse Full-Circle `S^1` Search & Dual Observability Gate), and additive [pipeline_r1_r7.py](../../unified_proportions_and_mounting_v3_4/pipeline_r1_r7.py) - stopping cleanly before `R8`.
- **Promoted Ground-Truth Code (verified byte-identical between Dec 24 `v3.1` closure and promoted `v3.4`):**
  - [r5_regimes_autoid.py](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py)
  - [r6_pose_balance.py](../../unified_proportions_and_mounting_v3_4/r6_pose_balance.py)
  - [r7_coarse_search.py](../../unified_proportions_and_mounting_v3_4/r7_coarse_search.py)
  - [pipeline_r1_r7.py](../../unified_proportions_and_mounting_v3_4/pipeline_r1_r7.py)
- **Companion Reports:** Upstream `R1..R4` closure [SIGNAL_PRECONDITIONING_100HZ_AND_R1_R4_CLOSURE_20261224.md](./SIGNAL_PRECONDITIONING_100HZ_AND_R1_R4_CLOSURE_20261224.md) | Prior-art survey [UNIFIED_CALIB_V3_LITERATURE_AND_PRIOR_ART_SURVEY_20261223.md](./UNIFIED_CALIB_V3_LITERATURE_AND_PRIOR_ART_SURVEY_20261223.md) | Downstream Prototype `v3.4` research record [UNIFIED_PROPORTIONS_AND_MOUNTING_V34_20261225.md](./UNIFIED_PROPORTIONS_AND_MOUNTING_V34_20261225.md) | [unified_proportions_and_mounting_v3_4/README.md](../../unified_proportions_and_mounting_v3_4/README.md) | [PROTOTYPE_V34_BUILD_REPORT.md](../../unified_proportions_and_mounting_v3_4/PROTOTYPE_V34_BUILD_REPORT.md)
- **Baseline / Reference:** Shipped live `alpha/v2` (`SlimeVR-Server/dist/slimevr.jar`, Dec 24 build SHA-256 `93EAD34F58505AFC5F4AED71DBDFDCDCD7D66D5E08A686F8F5E78A1CCDC41BC4`, verified zero diff under `tracking/processor/ik/` vs `82cbc6d84`). Extracted `24/24` clean stage-by-stage dumps (`errors=0`, `nf=0`, `solve_ok=True`) during the historical verification run.

---

## 1. Files, Sizes, Runtime, and Scope Integrity

The four `R5..R7` modules promoted into [unified_proportions_and_mounting_v3_4/](../../unified_proportions_and_mounting_v3_4/README.md) are byte-for-byte identical to the verified Dec 24 closure build, consuming the upstream `R1..R4` `100 Hz` contract additively without mutating any `R1..R4` arrays (`BANDS == ['geom', 'body_3_5hz', 'arm_1_5hz', 'strap_4_2hz']`, full `40 Hz BW` `geom` preserved intact; `hmd_yaw_rad` follows right-handed Y-up SteamVR (OpenVR driver API) forward `-Z`).

| File | Total Lines | Non-Empty | Top-Level / Total Functions | Non-ASCII Bytes |
|---|---:|---:|---:|---:|
| [r5_regimes_autoid.py](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py) | 1573 | 1406 | 25 / 31 | 0 |
| [r6_pose_balance.py](../../unified_proportions_and_mounting_v3_4/r6_pose_balance.py) | 762 | 678 | 15 / 17 | 0 |
| [r7_coarse_search.py](../../unified_proportions_and_mounting_v3_4/r7_coarse_search.py) | 991 | 888 | 15 / 20 | 0 |
| [pipeline_r1_r7.py](../../unified_proportions_and_mounting_v3_4/pipeline_r1_r7.py) | 64 | 55 | 1 / 1 | 0 |

End-to-end [pipeline_r1_r7.py](../../unified_proportions_and_mounting_v3_4/pipeline_r1_r7.py#L15-L64) (`run_pipeline_r1_r7`) smoke run (all stages additive over `R1..R4`):
- `005400` (`102.8 s`, `10,285` ticks @ `100 Hz`, 9T+2H `SLIMEHR2`): **`4.18 s` total** (`R1-R4 = 2.37 s`, `R5 = 0.16 s`, `R6 = 1.08 s`, `R7 = 0.38 s` in initial smoke; post-fix `R7 = 0.40 s`).
- `user1_134508` (`91.2 s`, `9,123` ticks @ `100 Hz`, 6T+2H UDP `BNO085`, `HIP Rz180`): **`2.75 s` total**.
- Stress `user1_060210-03` (`447.0 s`, `44,700` ticks @ `100 Hz`): `R5 = 0.35-0.45 s`, `R6 = 1.28 s`.
- Post-fix historical Microscope verification suite wall times (`ProcessPoolExecutor`, single-threaded BLAS): `R5 = 11.57 s`, `R6 = 38.23 s`, `R7 = 46.09 s`.
- Commercial-safe standard libraries only (`numpy 2.4.2`, `scipy 1.17.1`; zero `sklearn`, zero `gaitmap_mad`, zero `OA-LICalib`). Zero legacy `1.62 m` nominal-height, `0.55 m` hand-drop, `0.24 m` walk-drop, `MIN_FILTER_RUN = 12`, `+1.5` raw-frame, or `MAX_ALL_*_FRAMES = 2400` constants (note: `_AUTOID_U_CAP_M = 0.55` at [r5_regimes_autoid.py](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py#L37) is a VarPro lever-arm sanity cap, and `0.55` at [r5_regimes_autoid.py](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py#L652) is a dimensionless shin cosine-tilt threshold).

---

## 2. Stage R5: Continuous Motion Regimes & Blind Auto-ID

**Physical target:** Emit smooth `[0, 1]` motion-regime weights at `100 Hz` without discrete cliffs or user-height assumptions (`_compute_hmd_kinematics` [L204-L294](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py#L204-L294), `_fit_shoe_posterior_1d` [L428-L518](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py#L428-L518), `_compute_motion_regimes` [L521-L801](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py#L521-L801)), pick a glance-safe standing anchor (`_select_stand_anchor` [L300-L422](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py#L300-L422)), and recover IMU-to-slot assignments blindly using orientation-invariant rigid-body kinematics (`_run_blind_autoid` [L1141-L1495](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py#L1141-L1495), `run_r5_regimes_and_autoid` [L1511-L1573](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py#L1511-L1573)).

**Verified improvements vs. live v2 (`82cbc6d84`):**
- **Seated-shin confound eliminated:** Standing-relative `u_stand` posture gates (`_estimate_stand_local_up` [L161-L183](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py#L161-L183), `_smooth_non_seated_leg` [L588-L610](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py#L588-L610)) + relative `drop_frac` suppress `planted_{L,R}_w` during chair sitting and lying while keeping grounded squats high (live v2 `lower_sp_l` spikes to `0.9-1.0` during chair sit/lie):
  - `user1_060210-03` sit (`n=4,443`): `planted_max` med=`0.00054`, p90=`0.104` (`30-60 s` med=`0.00028`); quiet stand `90-120 s` `planted_min` med=`0.981`.
  - `user2_235908` sit/lie (`1.494 m` eye height + `+15.5 cm` Steam Frame floor, inverted thighs): `planted_max` med=`1.3e-6`, p90=`0.072` (`155-184 s` med=`1.5e-7`); standing `0-45 s` `planted_min` med=`0.995`; squat `48-57 s` `planted_min` med=`0.822`.
- **Turning-reach guard selectivity (`072519`):** With Reviewer `FIX 3` applied (`torso_yaw_frac` matched `max(CHEST, HIP)` envelope/denominator at [r5_regimes_autoid.py](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py#L748-L760), strictly in `[0, 0.9715]`, `0.000% > 1.0`):
  - `072519` diagonal turning reach `[15.10, 17.40] s`: `chest_sag_guard_w` `min=0.0035`, `med=0.1464`.
  - Symmetric bends stay clean: `072519 [4.50, 8.50] s` `med=0.9192` (`min=0.8846`); `062741` `med=0.8997` (`min=0.8560`); `011126` `med=0.9103` (`min=0.8480`); `005400` `med=0.8810` (`min=0.7499` on bend `> 35 deg`).
- **Glance-safe `StandAnchor` (`040823`):** `6.0 s` neighborhood gaze-stability gate ([r5_regimes_autoid.py](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py#L334-L344)) rejects the opening `-28..-31 deg` UI glance (`[0, 3.5] s`, whip-back `60 dps` at `t=3.3 s`) and picks `t0 = 90.36 s` (`yaw = -0.7 deg`, `yawR = 0.49 dps`, `hand_drop_frac = 0.554`; live v2 picks `84.90 s` / `-2.5 deg`).
- **Single-filtered, R4-aware Blind Auto-ID (`body_3_5hz` `R_lin''` + `lin_acc`, `linear_sum_assignment` + beam search + `_estimate_lr_width_irls` [L943-L1021](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py#L943-L1021)):**
  - Normal 9-capture results (unchanged after `FIX 4`): `005400 9/9`, `011126 9/9`, `040823 9/9`, `062741 9/9`, `072519 9/9`, `user1_134508 6/6` (despite `HIP Rz180` + `R_TH` slip), `user1_060210-03 6/6`, `user2_235908 6/6`.
  - Pinned-IMU regression (`FIX 4`, `_movable_tree_cost` [L1261-L1265](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py#L1261-L1265), `005400`, `shuffle_seed=7`): `pin=None` (`9/9`, `cost=0.1512`, `margin=0.0223`), `pin=R_UA` (`8/8` movable, `cost=0.1133`, `margin=0.0223`), `pin=WAIST` (`8/8` movable, `cost=0.1402`, `margin=0.1153`) - zero `+1.25` ghost penalties.
  - **Confirmed physical limits:**
    - `062741` sagittal-only slice `[3.9, 16.5] s`: `lr_observable = False` (`SNR = 4.34`, `identified = False`) - honest L/R mirror wall without torso turning.
    - `091304` (`35 s` clip, `7/9`, `margin = 0.007`): narrow `WAIST <-> HIP` tie (small spine flexion makes torso tube nearly rigid; legs are exact).
    - `005400` squat holds have lower `planted_min` median (`0.402` vs `0.82..0.91` on `062741`/`user2`) due to rapid squatting weight shifts and minor shin tremor between holds.

*Historical diagnostic plots inspected during the Dec 24 verification run (not retained in permanent repo):* `072519` vs `062741` turning-reach guard curves, `040823` opening-glance anchor selection, `005400`/`091304` continuous regime traces, `user1`/`user2` seated-confound suppression, and the 9-capture Auto-ID summary matrix.

---

## 3. Stage R6: Pose-Space Balancing & Band-Specific Tail Masks

**Physical target:** Retain all clean unaveraged frames across all 6 subsystems (`lower`, `head`, `arm_L`, `arm_R`, `svf_body`, `strap`) with rate-invariant, `SO(2)`- and boot-yaw-invariant inverse-density weights (`denseweight_ckdtree` [L359-L457](../../unified_proportions_and_mounting_v3_4/r6_pose_balance.py#L359-L457), `dt`-weighted seconds mass, `_DEFAULT_RHO_FLOOR_S = 0.0375` = `1.5 / 40 Hz`) and exact band-specific SOS tail masks (`compute_sos_tail_radii_s` [L52-L84](../../unified_proportions_and_mounting_v3_4/r6_pose_balance.py#L52-L84), `build_band_masks` [L140-L286](../../unified_proportions_and_mounting_v3_4/r6_pose_balance.py#L140-L286), `run_r6_pose_balance` [L698-L762](../../unified_proportions_and_mounting_v3_4/r6_pose_balance.py#L698-L762)).

**Verified improvements vs. live v2 (`82cbc6d84`):**
- **Independent per-IMU boot-yaw & global `SO(2)` invariance (`FIX 2`):** Replacing pre-R7 cross-frame relative skew features with per-sensor gravity-aligned local-up `R[:, 1, :]` across `_build_lower_cloud` ([L467-L509](../../unified_proportions_and_mounting_v3_4/r6_pose_balance.py#L467-L509)), `_build_head_cloud` ([L512-L547](../../unified_proportions_and_mounting_v3_4/r6_pose_balance.py#L512-L547)), `_build_arm_cloud` ([L550-L604](../../unified_proportions_and_mounting_v3_4/r6_pose_balance.py#L550-L604)), `_build_svf_body_cloud` ([L607-L642](../../unified_proportions_and_mounting_v3_4/r6_pose_balance.py#L607-L642)), and `_build_strap_cloud` ([L645-L692](../../unified_proportions_and_mounting_v3_4/r6_pose_balance.py#L645-L692)) yielded:
  - Random independent per-IMU boot yaws on `005400`: **`max |dw_bal| = 4.20e-15`** (`arm_L = 0.0`, `arm_R = 0.0`, `head = 1.63e-16`, `svf_body = 3.96e-16`, `strap = 2.78e-17`, `lower = 4.20e-15`; target `< 1e-12`).
  - Global `SO(2)` rotation on `062741` (`37, 143, 251 deg`): **`max |dw_bal| = 7.15e-16`**.
- **Walking representation restored (`NOTE 1`):** Switching `lower` thigh features from flat-top `cos_tilt` to `arccos(cos_tilt)` radians ([r6_pose_balance.py](../../unified_proportions_and_mounting_v3_4/r6_pose_balance.py#L494-L495)) lifted walking weight share dramatically without dropping bends:
  - `005400`: raw `{stand 5.4%, bend 14.2%, walk 20.9%}` -> **R6 `{stand 1.0%, bend 59.2%, walk 23.6%}`** (up from `~3.8%`).
  - `062741`: **R6 `{bend 68.3%, walk 21.1%}`**; `091304`: **`{bend 66.1%, walk 17.3%}`**; `051622`: **`{bend 67.7%, walk 14.3%}`**.
- **`073346` (`1,268 deg` straight-arm spin) saturation cliff eliminated:** Zero greedy `maxBalls = 160` dropping. Using R7-aligned elbow bend angles for evaluation:
  - `arm_L > 45 deg`: raw `17.8%` | live v2 `13.6%` | **R6 `42.0%`** (`> 35 deg`: `44.8%` vs v2 `17.8%`; `> 30 deg`: `51.1%` vs v2 `23.9%`).
  - `arm_R > 45 deg`: raw `29.4%` | live v2 `21.2%` | **R6 `64.3%`** (`> 35 deg`: `69.7%` vs v2 `29.6%`; `> 30 deg`: `71.1%` vs v2 `32.4%`).
- **Rate invariance (`40 / 100 / 200 Hz` on `062741`):** max `N_eff_time` spread `2.05%` (from `40 Hz` nearest-neighbor snapping on `head`), max normalized weight CDF diff `0.0102`, max bent-elbow `> 35 deg` share shift `0.333 pp`.
- **Mask hygiene & 1-tick blip immunity:**
  - Exact 8-pole 2-pass `sosfiltfilt` impulse-response tails @ `100 Hz`: `geom` `0.00 s`, `body_3_5hz` `1%=0.41 s / spec=0.50 s`, `strap_4_2hz` `1%=0.29 s / spec=0.50 s`, `arm_1_5hz` `1%=0.97 s / spec=1.10 s`.
  - Injected 1-tick `L_CTRL` blip on `062741` (`t=22.21 s`): `filt_ok` lost `0 samp (0.00 s)`, `arm_L_ch_a_ok` lost `1 samp (0.01 s)`, `arm_L_ch_a_deriv_ok` lost `3 samp (0.03 s)` (vs live v2 wiping `+-1.10 s` = `2.20 s`), guaranteed because paired masks are combined point-wise strictly after tail trimming ([r6_pose_balance.py](../../unified_proportions_and_mounting_v3_4/r6_pose_balance.py#L239-L278)).
  - Real `0.40 s` break trims exact `50 / 50 / 110` samples (`0.50 / 0.50 / 1.10 s`).
  - `strip_isolated_islands` ([L87-L105](../../unified_proportions_and_mounting_v3_4/r6_pose_balance.py#L87-L105)) stripped `13-207` isolated 1-sample `deriv_ok` islands on captures with dropouts (`user2_235908`: `207`, `232440`: `104`, `095834`: `55`, `user1_134508`: `54`).

*Historical diagnostic plots inspected during the Dec 24 verification run (not retained in permanent repo):* `073346` arm-spin balancing comparison, cross-capture pose-coverage comparison, band tail-mask & 1-tick blip immunity check, and `40/100/200 Hz` `N_eff` rate-invariance check.

---

## 4. Stage R7: Coarse Full-Circle `S^1` Search & Dual Observability Gate

**Physical target:** Scale-free `0..360 deg` VarPro initialization on unprojected `R_lin''` (`_precompute_varpro_moments` [L177-L235](../../unified_proportions_and_mounting_v3_4/r7_coarse_search.py#L177-L235), `_eval_varpro_angles` [L238-L283](../../unified_proportions_and_mounting_v3_4/r7_coarse_search.py#L238-L283), `_solve_edge_s1_varpro` [L286-L434](../../unified_proportions_and_mounting_v3_4/r7_coarse_search.py#L286-L434)) + weighted Hermitian `S^1` circular synchronization (`_sync_s1_graph` [L443-L552](../../unified_proportions_and_mounting_v3_4/r7_coarse_search.py#L443-L552)), zero `1.62 m` nominal-height leaks, and decoupled `local_s2s_obs` vs `global_room_yaw_obs` (`run_r7_coarse_search` [L705-L991](../../unified_proportions_and_mounting_v3_4/r7_coarse_search.py#L705-L991)).

**Post-fix yaw-convention & exact invariance verification:**
- Convention verified exact right-handed Y-up `R_world = R_y(phi_init) @ R_raw` (`_P_Y`, `_P_XZ`, `_Q_XZ` [L32-L34](../../unified_proportions_and_mounting_v3_4/r7_coarse_search.py#L32-L34), `_rot_y_mat` [L437-L440](../../unified_proportions_and_mounting_v3_4/r7_coarse_search.py#L437-L440), matching `CalibStage1Init.kt`).
- `FIX 1` (`R_y(phi_p) @ Rt_rel @ R_y(-phi_p)` conjugation in `_estimate_psi_body0_and_yaw_travel` [L618-L624](../../unified_proportions_and_mounting_v3_4/r7_coarse_search.py#L618-L624)): synthetic `25/15/40 deg` rotated by `phi_p in {+45, -45, +137 deg}` dropped from `-1.439 / -5.476 / -5.237 deg` to **`0.000e+00 deg`**.
- `062741` rigid `SO(2)` room-yaw invariance (`37, 143, 251 deg`): `phi_init` error `<= 4.66e-12 deg` (`opt_rot_rel_max_err <= 7.96e-13 deg`, `opt_rot_edge_max_err <= 2.27e-13 deg`, `psi_body0_shift_err <= 0.147 deg` from benign 1-sample `StandAnchor` tie-breaking).
- Random `0..360 deg` per-IMU mount-yaw perturbation recovery (improved by `FIX 2`): `062741` **`max_abs_err = 0.0092 deg` (`0` flips)**, `user1_134508` **`max_abs_err = 0.0127 deg` (`0` flips)**.

### Post-Fix 15-Capture Comparison vs. Live v2 (`solve.phi_world_deg` & `s1_init.phi_init_deg`)

| Capture | Dur (s) | tR7 (s) | Local | Global | psi0 R7 (deg) | psi0 v2 (deg) | Gmed | Gmax | Lmed | Lmax | s1 Gmed | Flips | Weak Edges |
|---|---:|---:|:-:|:-:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `005400` | 102.8 | 0.40 | Y | Y | +1.35 | -5.29 | 1.9 | 7.6 | 3.4 | 5.9 | 2.0 | 0 | - |
| `005400_0_32s` | 32.0 | 0.10 | Y | **N** | -1.43 | -0.69 | 3.8 | 28.4 | 2.6 | 31.2 | 21.8 | 0 | HEAD-CHEST, R_CTRL-R_UA, CHEST-WAIST |
| `011126` | 51.0 | 0.17 | Y | Y | -8.03 | -3.03 | 3.3 | 6.0 | 2.7 | 7.3 | 5.8 | 0 | - |
| `040657` | 55.2 | 0.18 | Y | Y | -5.88 | -4.45 | 3.8 | 9.1 | 2.3 | 8.8 | 5.9 | 0 | - |
| `040823` | 98.9 | 0.37 | Y | Y | -5.67 | -6.43 | 3.7 | 7.8 | 2.7 | 6.5 | 3.9 | 0 | - |
| `062741` | 38.4 | 0.10 | Y | Y | -0.69 | -3.12 | 1.8 | 4.5 | 2.4 | 7.0 | 5.4 | 0 | - |
| `072519` | 31.5 | 0.13 | Y | Y | +0.24 | -4.82 | 3.0 | 5.4 | 2.4 | 5.1 | 3.3 | 0 | - |
| `091304` | 35.3 | 0.14 | Y | Y | -1.93 | -5.20 | 3.9 | 8.5 | 3.0 | 7.4 | 8.4 | 0 | - |
| `051622` | 42.1 | 0.17 | Y | Y | -1.70 | -5.03 | 4.6 | 12.8 | 5.0 | 10.3 | 9.4 | 0 | - |
| `073346` | 41.8 | 0.12 | Y | Y | -7.43 | -4.86 | 2.5 | 9.9 | 4.9 | 7.8 | 9.1 | 0 | - |
| `225542` | 91.6 | 0.27 | Y | Y | +4.95 | +1.95 | 1.3 | 12.9 | 4.3 | 9.9 | 4.5 | 0 | - |
| `095834` (`105-210s`) | 105.0 | 0.22 | Y | Y | -39.28 | -40.79 | 2.7 | 5.9 | 3.0 | 8.8 | 2.8 | 0 | - |
| `user1_134508` (6T Rz180) | 91.2 | 0.19 | Y | Y | -11.74 | -12.83 | 5.5 | 13.9 | 2.5 | 8.6 | 4.5 | 0 | - |
| `user2_235908` (6T 1.494m) | 184.3 | 0.24 | Y | Y | -165.85 | -154.07 | 1.9 | 17.7 | 2.5 | 18.8 | 8.2 | 0 | - |
| `user2_001549` (0-295s back HIP) | 295.0 | 0.54 | Y | Y | -168.00 | -173.51 | 5.0 | 10.3 | 3.7 | 9.1 | 4.7 | 0 | - |

- **14/14 full captures `L=Y, G=Y`**, **0 flips across all 15**, **`weak_edges = []` on all 14 full captures** (including `user2_001549` back-mounted tilted `HIP 180 deg` clearing `HIP-R_TH` after `FIX 1`/`FIX 2`).
- **`005400_0_32s` short-prefix trap honestly flagged `L=Y, G=N`** (`weak_head_chest_horiz_excitation`, optical anchor spread `173.7 deg`, flat `HEAD-CHEST` curve vs sharp full-clip curve).

### Isolated Shared Optical-vs-IMU `tau` A/B Check (NOT baked into `R7`)

Evaluating optical at `t + tau` vs IMU at `t` (`tau < 0` means optical leads IMU):

| Capture | `tau_SHARED` (ms) | Comb Gain | `HEAD-CHEST` (`dR2`, `dphi`) | `L_CTRL-L_UA` (`dR2`, `dphi`) | `R_CTRL-R_UA` (`dR2`, `dphi`) |
|---|---:|---:|---|---|---|
| `005400` (`SLIMEHR2`) | `-26` | `+0.0053` | `-34 ms` (`+0.0073`, `-0.24 deg`) | `-26 ms` (`+0.0050`, `-0.07 deg`) | `-21 ms` (`+0.0036`, `-0.19 deg`) |
| `011126` (`SLIMEHR1`) | `+5` | `+0.0002` | `-12 ms` (`+0.0017`, `+0.01 deg`) | `+16 ms` (`+0.0018`, `+0.37 deg`) | `+13 ms` (`+0.0012`, `-0.68 deg`) |
| `074143` (`SLIMEHR1`) | `-59` | `+0.0213` | `-61 ms` (`+0.0577`, `+1.52 deg`) | `-48 ms` (`+0.0022`, `+3.97 deg`) | `-44 ms` (`+0.0021`, `-3.89 deg`) |
| `062741` (`SLIMEHR1`) | `+3` | `+0.0001` | `-17 ms` (`+0.0041`, `-0.50 deg`) | `+13 ms` (`+0.0025`, `+0.29 deg`) | `+10 ms` (`+0.0006`, `+0.65 deg`) |
| `072519` (`SLIMEHR1`) | `-47` | `+0.0175` | `-68 ms` (`+0.0953`, `+3.51 deg`) | `-3 ms` (`+0.0000`, `+0.06 deg`) | `-27 ms` (`+0.0035`, `-0.47 deg`) |

**Verdict:** One fixed global `tau` is **not** consistent across captures (`-59 ms` to `+5 ms`), so default auto-`tau` stays **OFF** (`optical_tau_s = 0.0`). Two physical patterns stood out clearly: (1) on `5/5` captures, `HEAD-CHEST` optimal `tau` is `15-65 ms` more negative than `CTRL-UA`; (2) a per-capture optical shift is negligible on `011126`/`062741`, cleanly aligned across all 3 edges on `005400` (`-34/-26/-21 ms`), and strongly improves `HEAD-CHEST` residual on `074143` (`-61 ms`, `+0.0577 R^2`) and `072519` (`-68 ms`, `+0.0953 R^2`, `+3.51 deg` yaw shift). In promoted Prototype `v3.4`, [pipeline_r1_r12.py](../../unified_proportions_and_mounting_v3_4/pipeline_r1_r12.py) exposes this strictly as an **opt-in** `--tau` (`use_openvr_pose_lead_tau=True`) SteamVR (OpenVR driver API) pose-lead alignment on `SLIMEHR2` captures (default `False`, zero-op on `SLIMEHR1`).

*Historical diagnostic plots inspected during the Dec 24 verification run (not retained in permanent repo):* 15-capture coarse-vs-v2 comparison, `S^1` VarPro `R^2` profiles, `005400_0_32s` short-prefix observability diagnostic, and shared optical-`tau` A/B curves.

---

## 5. Single-Pass Review Summary & Downstream Resolution of `R7 -> R8` Interface Decisions

Independent review of `R5..R7` issued **`PASS WITH FIXES`** (`4 FIX`, `5 NOTE`). All `4 FIX` items plus `NOTE 1` were fixed and verified directly in the promoted code with zero regressions:
- `FIX 1` ([r7_coarse_search.py](../../unified_proportions_and_mounting_v3_4/r7_coarse_search.py#L618-L624), `Rt_rel` `SO(2)` conjugation): `-5.48 deg -> 0.000 deg`.
- `FIX 2` ([r6_pose_balance.py](../../unified_proportions_and_mounting_v3_4/r6_pose_balance.py#L489-L681), per-sensor gravity-aligned local-up replacing pre-R7 cross-frame relative skew): boot-yaw `max |dw_bal| = 4.20e-15`; `R7` random-yaw error dropped `0.423 -> 0.0127 deg` (`user1_134508`).
- `FIX 3` ([r5_regimes_autoid.py](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py#L748-L760), `torso_yaw_frac` matched `max(CHEST, HIP)` envelope/denominator): `max = 3.34 -> 0.9715`, `0.000% > 1.0`.
- `FIX 4` ([r5_regimes_autoid.py](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py#L1261-L1265), `_movable_tree_cost`): pinned-IMU costs comparable without `+1.25` ghost penalty.
- `NOTE 1` ([r6_pose_balance.py](../../unified_proportions_and_mounting_v3_4/r6_pose_balance.py#L494-L495), `arccos` thigh tilt radians): `005400` `lower` walking share `~3.8% -> 23.6%`.

**Parked `NOTE` items (verified intact and non-blocking in promoted `v3.4`):**
- `NOTE 2`: `tau` sign convention independently verified (`optical_aligned(t) = optical_raw(t + tau)`); `0.05-0.15 deg` `SO(2)` `psi_body0_deg` jitter is benign 1-sample `StandAnchor` tie-breaking.
- `NOTE 3`: `_lr_penalty` ([r5_regimes_autoid.py](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py#L1395-L1421)) gives `0.0` to near-tied cross-swap (`L_TH <-> R_SH`) candidates.
- `NOTE 4`: Minor redundant `strap_4_2hz` omega computation (~20 ms across `run_r5_regimes_and_autoid` [L1528-L1538](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py#L1528-L1538) and `_compute_motion_regimes` [L563](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py#L563)) and one unreachable `else` branch at [r5_regimes_autoid.py](../../unified_proportions_and_mounting_v3_4/r5_regimes_autoid.py#L275-L276).
- `NOTE 5`: `R7b` (`_optional_fk_confirmation` [L666-L702](../../unified_proportions_and_mounting_v3_4/r7_coarse_search.py#L666-L702)) logs calibrated proportions cleanly as an explicit stub pending `R8`.

### 4 Explicit `R7 -> R8` Interface Decisions (`r7["interface_contract"]`, [r7_coarse_search.py:959-967](../../unified_proportions_and_mounting_v3_4/r7_coarse_search.py#L959-L967)) & Promoted `v3.4` Resolution

1. **`scale_source`:** Uncalibrated `FTS` runs purely scale-free `R7a` (`scale_source = "none"`, `zero_nominal_162_used = True`); `AM` holds fixed proportions (`lock_cal_bones = True`) resolved strictly via CLI/meta/canonical proportions with zero hidden `1.62 m` nominal-height priors.
2. **`arm_ctrl_origin_mode` (`openxr_grip_pending_r8`):** Resolved downstream in [r9_arms_solve.py](../../unified_proportions_and_mounting_v3_4/r9_arms_solve.py) via decoupled L/R arm solving (`1.5 Hz` `ARM_CHA` + `pos_scale = 1.0` `ARM_pos` final polish + fitted effective forearm/grip geometry) without contaminating `R7` or `R8`.
3. **`global_yaw_gauge_mode` (`weak_prior_or_tsvd_pending_r8`):** Resolved downstream across [r8_body_legs_solve.py](../../unified_proportions_and_mounting_v3_4/r8_body_legs_solve.py) (`hc_yaw_obs` gating `p1_min_hc_yaw_info = 5.0` pinning `CHEST` heading/drift when unobservable) and [r12_strap_offsets_obs.py](../../unified_proportions_and_mounting_v3_4/r12_strap_offsets_obs.py) (decoupled Fisher observability combining `R7` travel/turn excitation, `r8` `hc_yaw_obs`, and dynamic `sigma_global_deg <= 9.0 deg` to emit `PROVISIONAL_HOLD` while preserving exact `r_right` and local mount contrasts).
4. **`multi_basin_handoff` / `lower_damper_gain_hint`:** Resolved downstream in [r11_flip_check.py](../../unified_proportions_and_mounting_v3_4/r11_flip_check.py) (180-deg basin flip audit and escape with `P8` + `w_S_unif` parity) and [r8_body_legs_solve.py](../../unified_proportions_and_mounting_v3_4/r8_body_legs_solve.py), where crouch `damper_gain` remains held at `1.0` (`Opt0_base`) following the Step `2.4` (`g_min`) counterfactual `HOLD` verdict documented in [UNIFIED_PROPORTIONS_AND_MOUNTING_V34_20261225.md](./UNIFIED_PROPORTIONS_AND_MOUNTING_V34_20261225.md).
