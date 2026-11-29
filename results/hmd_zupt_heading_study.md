# Offline Study: 6-DoF HMD Position + Planted-Foot Closure Heading Recovery vs `alpha/v1`

- **Script:** [eval_hmd_zupt_heading.py](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/ik_heading_2026/eval_hmd_zupt_heading.py)
- **JSON Output:** [hmd_zupt_heading_study.json](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/ik_heading_2026/results/hmd_zupt_heading_study.json)
- **Runtime / Resources:** `53.0 s`; RAM free `>= 50.50 GB` / `63.61 GB`; VRAM free `30.26 GB`; `SlimeVR-Server/` (`alpha/v1`) verified untouched via `git status`.

---

## Executive Verdict: NO-GO for Shipping HMD-Position Cues Into `alpha/v1`

1. **Overall Real-Capture Parity (`All-12`, `All-HR`, `Upright-HR`, Causal `230708 rc=9`):**
   Adding 6-DoF HMD-position ZUPT / stride-odometry / dual-stance closure on top of `alpha/v1` (`FusSafe_v4` + CMU weights + `agree<=8` fix) yields **zero real-reset accuracy improvement** (`All-12`: `2.92 vs 2.92 deg`; `Upright-HR (12)`: `2.93 vs 2.93 deg`; `All-HR (22)`: `5.56 vs 5.58 deg ZERO`; causal `230708 rc=9`: `2.22 vs 2.22 deg`).
2. **Low-Frequency `0.1-0.8 Hz` Drift (`14` discovered `SVF4`-quiet upright 40 s windows across `230708` + `032604`):**
   - Naive single-stance ZUPT (`CueA_std`) fails safety (`3.96 deg` false pull on `sham_0`), degrades all independent-drift cases (`indep_10: 4.92 -> 7.23 deg`; `indep_30: 14.69 -> 15.96 deg`; `indep_90: 41.23 -> 44.96 deg`), and blows up `All-12` harm (`1.1% -> 25.6%`).
   - Safe single-stance ZUPT (`CueA_antiglide`) drops to `7.1%` slow-motion coverage (`28.70 -> 27.89 deg` on `common_30`) and still pulls `7.46 deg` on static `230708_duckfoot_quiet`. Ultra-tight (`CueA_tight`) gets `0.0%` slow-motion coverage.
   - Walk-stride odometry (`CueC_walk_deb`) helps pure `common_30/90` when slow stepping occurs (`28.6%` coverage, cutting `common_30: 28.70 -> 22.39 deg` standalone / `CueD_quietPos: 21.03 deg`), **but** is an exact wash (`4.88 / 14.38 / 40.54 deg` vs `alpha_v1 4.92 / 14.41 / 40.54 deg`) on realistic `indep_10/30/90` slow drift, and in raw un-debiased form injects `+6..+9 deg` duck-foot/mounting bias (`14.4%` harm on `All-12`).
3. **Genuine Engineering Spin-off (Worth Keeping Separately):**
   The HMD glitch/freeze gate (`a_80` + freeze/snap + buffer) caught **3 real ~2.0 s HMD bit-exact freezes + 23.8-26.1 deg snaps** in `230708` (missed by `hmd_age_ms <= 7.5 ms`) and 1 startup `47.66 m/s^2` jump in `032604`, while passing simulated teleports/freezes at **`0.00 deg`**.

---

## 1. Real HMD Glitch & Telemetry Scan Across All 5 High-Rate `.slimebin` Captures

Raw 161 Hz finite differences on 72/90 Hz HMD streams produce false `170-2026 m/s^2` spikes from repeated sample updates; evaluating 80 ms smoothed acceleration (`a_80 > 45 m/s^2`), 1-tick steps (`|dp| > 15 cm` or `|v| > 4.5 m/s` or `|dq| > 15 deg`), bit-exact freeze runs, and `imu_max_age_ms > 50 ms` with `+/-0.75 s` HMD / `+/-0.50 s` IMU buffer yields:

| Capture | Dur (s) | Raw Hz | Max v (m/s) | Max a_80 (m/s^2) | Max dq (deg) | Real HMD Anomalies Detected | Buffered HMD Rej | IMU Stale (>50 ms / Buf) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| `095834` | 928.0 | 72.4 | 1.91 | 13.67 | 7.91 | None (`0` freezes/jumps) | 0 | 155 / 1,997 |
| `105837` | 475.2 | 161.6 | 1.67 | 12.26 | 6.97 | None | 0 | 44 / 988 |
| `214714` | 649.0 | 163.7 | 1.24 | 5.55 | 4.96 | None | 0 | 189 / 2,290 |
| `230708` | 6825.1 | 161.1 | 2.72 | 35.28 | 26.11 | **3 bit-exact freezes** (`1366.54-1372.80 s`, `1.96-2.10 s` each, `4.9-5.4 cm`, `23.85-26.10 deg` end snaps; `age_ms <= 7.5 ms`) | 416 | 1,392 / 19,217 |
| `032604` | 5033.1 | 161.3 | 2.93 | 47.66 | 8.03 | **1 `a_80 > 45`** (`t=2.57 s`, `5.48 cm` in `6.6 ms`) | 77 | 2,727 / 14,792 (incl. `61-124 s` Wi-Fi stall) |

Adaptive floor estimation (`15th` percentile of quiet upright `min(p_lfoot.y, p_rfoot.y)`) handled SteamVR's non-zero world floor cleanly (`y_floor = 0.52-0.63 m` on `.slimebin`, `0.08 m` on `012120`).

---

## 2. Slow-Motion Drift (`0.1-0.8 Hz`, `14` Discovered `SVF4`-Quiet Windows, `ac_xz < 0.20 m/s^2`)

Discovered `12` non-crossing 40 s windows in `230708` plus `2` windows in `032604` (`3810-3850`, `4245-4285 s`), evaluated without MHE rate slew (`apply_mhe_slew=False`) to measure direct solver ceilings (`Room MAE deg`, `[cov%]`):

| Case | ZERO | `alpha_v1` | `CueA_std` | `CueA_anti` | `CueA_tight` | `CueA_chain` | `CueC_strictDS` | `CueC_walk` | `CueC_walk_deb` | `CueD_quietPos` | `CueD_walkOnly` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sham_0` | 0.00 | 0.00 | 3.96 [50%] | 0.00 [0%] | 0.00 [0%] | 0.00 [0%] | 0.00 [0%] | 0.51 [14%] | 0.03 [7%] | 0.02 [7%] | 0.02 [7%] |
| `look45_sham` | 0.00 | 0.00 | 1.31 [21%] | 0.37 [14%] | 0.00 [0%] | 0.00 [0%] | 0.00 [0%] | 1.41 [21%] | 1.04 [7%] | 2.06 [21%] | 1.04 [7%] |
| `common_10` | 10.00 | 9.88 | 8.41 [50%] | 9.32 [7%] | 10.00 [0%] | 10.00 [0%] | 10.00 [0%] | 8.80 [21%] | 8.26 [29%] | 8.08 [36%] | 8.76 [29%] |
| `common_30` | 30.00 | 28.70 | 14.36 [71%] | 27.89 [7%] | 30.00 [0%] | 30.00 [0%] | 30.00 [0%] | 22.81 [29%] | 22.39 [29%] | 21.03 [36%] | 23.14 [29%] |
| `common_90` | 90.00 | 84.80 | 31.50 [71%] | 83.61 [7%] | 90.00 [0%] | 90.00 [0%] | 90.00 [0%] | 65.67 [29%] | 65.25 [29%] | 59.99 [36%] | 66.39 [29%] |
| `indep_10` | 4.92 | 4.92 | 7.23 [29%] | 4.92 [0%] | 4.92 [0%] | 4.92 [0%] | 4.92 [0%] | 5.11 [14%] | 4.90 [14%] | 4.88 [7%] | 4.88 [7%] |
| `indep_30` | 14.69 | 14.41 | 15.96 [71%] | 14.93 [7%] | 14.69 [0%] | 14.69 [0%] | 14.69 [0%] | 14.73 [21%] | 14.69 [14%] | 14.63 [21%] | 14.38 [14%] |
| `indep_90` | 41.23 | 40.54 | 44.96 [57%] | 41.23 [0%] | 41.23 [0%] | 41.23 [0%] | 41.23 [0%] | 41.23 [0%] | 41.23 [0%] | 40.54 [7%] | 40.54 [7%] |

**Cue B (Dual-Stance `p_L - p_R = const`, 5-var relative `rel5_mae`, Zero HMD):**
- Strictly blind to common drift (`0.0%` coverage on `sham_0`, `common_*`).
- `indep_10 / indep_30`: `0.0%` coverage on both `CueB_rel` and `CueB_relax` (`4.09 / 12.61 deg == zero_rel5_mae`) because real standing/sway foot-spacing residuals (`0.24-0.91 cm` on `sham_0`) exceed the `30 deg` geometric signal (`0.41-1.14 cm`).
- `indep_90`: `CueB_rel` (`rms_pre >= 2.0 cm`) drops `36.03 -> 33.77 deg` (`7.1%` cov); `CueB_relax` (`rms_pre >= 1.2 cm`) fires on `57.1%` and cuts `36.03 -> 22.39 deg` (`12.9%` harm, notably degrading single-bout `1675_1715`), **but** real squats/crouches without standing-height cutoff hit `1.49 cm` on `0 deg sham` (`105837 [315-360]`: `-12.6..+37.3 deg` false twist).

---

## 3. Active-Walk Scramble (`105837 [255-310 s]`, `cal=[220-255 s]`)

| Scramble Case | ZERO | `alpha_v1` | `CueA_anti` | `CueC_walk` | `CueC_walk_deb` | `CueD_walkOnly` | `CueD_corrob` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sham_0` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `indep_5` | 2.65 | 2.45 | 2.65 | 2.65 | 2.65 | 2.45 | 2.45 |
| `indep_10` | 5.86 | 3.70 | 5.86 | 5.86 | 5.86 | 3.70 | 3.70 |
| `indep_30` | 13.47 | 4.83 | 13.47 | 13.47 | 13.47 | 4.83 | 4.83 |
| `indep_180` | 68.93 | 2.87 | 68.93 | 68.93 | 68.93 | 2.87 | 2.87 |
| `common_30` | 30.00 | 3.27 | 30.00 | 2.97 | 2.86 | 3.27 | 3.27 |
| `common_90` | 90.00 | 3.39 | 90.00 | 2.97 | 2.86 | 3.39 | 3.39 |
| `common_90_look45` | 90.00 | 11.80 | 90.00 | 1.25 | 1.36 | 11.80 | 11.80 |

Key physics note: in `common_90_look45`, `SVF4` alone ALREADY recovered `-92.0 deg` (~`2.0 deg` MAE, head-look invariant) just like `CueC_walk_deb` (`1.36 deg`); `alpha_v1` landed at `11.80 deg` only because its fixed `w_acc = 0.50` blend averaged `SVF4` (`-92 deg`) with head-look-biased `TinyOri` (`-70.6 deg`), NOT because `SVF4` lacked HMD position information.

---

## 4. Real Manual Resets (`Room / Hip MAE deg, Harm>1%`) & Causal 3.5 s Timelines

### Single-Window Reset Aggregates (`All-12`, `All-HR 22 Resets`, `Upright-HR 12 Resets`)
*(Note: `10 / 22` high-rate resets are non-upright sitting/reclining resets including all 4 in `032604` and `230708 rc=3,5,6,7,8`, where `up_frac = 0.00`.)*

| Method | `All-12` (R / H / Harm%) | `All-HR (22)` (R / H / Harm%) | `Upright-HR (12)` (R / H / Harm%) |
| :--- | :--- | :--- | :--- |
| `ZERO` | 3.10 / 2.97 / 0.0% | 5.58 / 5.81 / 0.0% | 2.96 / 3.21 / 0.0% |
| **`alpha_v1`** | **2.92 / 2.70 / 1.1%** | **5.56 / 5.79 / 0.0%** | **2.93 / 3.17 / 0.0%** |
| `CueA_std` | 3.60 / 2.97 / 25.6% | 5.60 / 5.81 / 2.5% | 3.00 / 3.21 / 4.6% |
| `CueA_antiglide` | 3.08 / 2.97 / 5.6% | 5.58 / 5.81 / 1.5% | 2.96 / 3.21 / 2.8% |
| `CueA_tight` | 2.99 / 2.97 / 3.3% | 5.58 / 5.81 / 0.0% | 2.96 / 3.21 / 0.0% |
| `CueC_walk` (raw) | 3.29 / 2.97 / 14.4% | 5.98 / 5.81 / 10.6% | 3.71 / 3.21 / 19.4% |
| `CueC_walk_deb` | 3.09 / 2.97 / 4.4% | 5.59 / 5.81 / 2.0% | 2.99 / 3.21 / 3.7% |
| `CueD_quietPos` | 2.92 / 2.70 / 1.1% | 5.56 / 5.79 / 1.5% | 2.92 / 3.17 / 2.8% |
| **`CueD_walkOnly`** | **2.92 / 2.70 / 1.1%** | **5.56 / 5.79 / 0.0%** | **2.93 / 3.17 / 0.0%** |
| **`CueD_corrob`** | **2.92 / 2.70 / 1.1%** | **5.56 / 5.79 / 0.0%** | **2.93 / 3.17 / 0.0%** |

Why `CueC_walk` hurt before debiasing: static duck-foot / mounting yaw offset + L/R stride asymmetry (`105837_R5`: `5.99 vs 2.01 ZERO`; `230708_rc4`: `7.31 vs 5.52 ZERO` with `L=+17.02 deg, R=+1.92 deg`; `230708_rc9`: `6.52 vs 3.42 ZERO` with `psi_raw=+8.52`, `cal=+3.53 deg`; `230708_rc1`: `L=+5.97, R=-4.06 deg`).

### Stateful Causal 3.5 s Timeline Verification (`230708` & `032604`)
| Causal Span & Query | `ZERO` | `alpha_v1` | `CueD_walkOnly` | `CueD_quietPos` | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `230708` sit `5700-6110 s` (max_app) | - | **0.000** | **0.000** | **0.000** | Strictly paused during chair sit |
| `230708 rc=9` post-sit `6169.5 s` (R / H MAE) | 3.42 / 3.81 | **2.22 / 2.50** | **2.22 / 2.50** | **2.22 / 2.50** | Exact tie (`cal_cC=+3.50 deg`) |
| `230708 duckfoot_quiet` `6505-6621 s` (max_app) | - | **1.811** | **1.811** | **1.811** | Causal `recent_svf_veto` suppresses false pull |
| `230708 hmd_table` `6790-6825 s` (max_app) | - | **0.000** | **0.000** | **0.000** | Off-head detector stops all cues |
| `032604 microwave_wifi` `61-124 s` (max_app) | - | 3.086* | 3.086* | 3.086* | *Exact tie (`61-75s` stale tail from `5-60s` walk; `0.00` in isolated `61-124s` window; `124-135s: 0.00`) |
| `032604 BUG-A2b` `4060-4090 s` (max_app) | - | **0.000** | **0.000** | **0.000** | Stand-to-sit veto intact |
| `032604 slow` `4245-4285 s` (max_app) | - | 0.105 | 0.439 | 0.439 | Tiny benign quiet step |
| `032604 recline/lie` `4745-5030 s` (max_app) | - | **0.000** | **0.000** | **0.000** | Strictly paused |

---

## 5. Mandatory Safety Gates (Max False Pull `deg`, Target `0.000`)

| Safety Category | `alpha_v1` | `CueA_std` | `CueA_anti` | `CueA_tight` | `CueA_chain` | `CueC_walk` | `CueC_walk_deb` | `CueD_walkOnly` | `CueB_rel` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sit_kneel_lie` (`034757/214714/230708/032604`) | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** |
| `bend/catcow/crouch/bug_a2b` | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** |
| `hmd_table` (`230708 6790-6825s`) | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** |
| `wifi_dropout` (`032604 61-124s` window) | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** |
| `hmd_glitch_blip_freeze` (`50cm+45d` blip / `1s` freeze) | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** |
| `hmd_recenter_step_50cm_45deg` | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** |
| `sham_0deg` (`095834` / `105837`) | **0.000** | **0.000** | **0.000** | 0.204 | **49.049** | **0.000** | **0.000** | **0.000** | **0.000** |
| `sideways_look` (`095834`/`105837` `+/-45,90,180`) | **0.000** | 0.936 | **0.000** | 2.267 | **51.522** | 7.731* | 7.832* | **0.000** | **0.000** |
| `sideways_look_real` (`230708 600-840s`) | **0.000** | **0.000** | **0.000** | 0.113 | **21.347** | 0.154 | **0.000** | **0.000** | **0.000** |
| `duckfoot_quiet` (`230708` single-win / *causal*) | 10.416 *(1.81)* | 10.140 | 7.465 | **0.000** | **0.000** | 7.464 | 1.402 | 10.416 *(1.81)* | **0.000** |

*\*`7.73-7.83 deg` on synthetic `105837_look_90/180` stems from `headShift` offset rotating `p_neck` without translating `p_hmd`; real `230708_sideways_walk` is `0.000 deg` (`CueC_walk_deb`) / `0.000 deg` (`CueD_walkOnly`).*

---

## 6. Bottom-Line Physical Bottlenecks (Why This Is a Real Ceiling, Not Tuning)

1. **Sock Glide & Forefoot/Ankle Pivot Unobservability (`Cue A` & `Cue B`):** Slow swaying (`0.1-0.8 Hz`) has tiny horizontal acceleration (`< 0.20 m/s^2`), which is indistinguishable at IMU level from a `2-6 cm` sock glide or heel-up weight shift (`CueA_std`: `3.96 deg` false pull on `sham_0`). Even dual-stance relative leg closure (`Cue B`) hits a `~0.9 cm` soft-tissue/ankle baseline noise floor, masking all drift `<= 30 deg` (`0%` coverage).
2. **Per-Segment Rank Deficiency (`Cue A chain`):** Collinear sway displacements over finite bouts make the 7-DoF Jacobian near-singular (`21-54 deg` nullspace blowups).
3. **Common vs Independent Drift Mismatch:** Any planted-foot or HMD-stride position constraint primarily observes **common room yaw**, whereas real SlimeVR failures (`indep_*`, `105837` scramble, `230708`) are heavily **per-tracker independent** (`indep_10/30/90` in slow motion stays a wash `4.88/14.38/40.54` vs `alpha_v1 4.92/14.41/40.54`).
4. **Overlap With `SVF4` On Walking (`Cue C`):** Whenever alternating steps are dynamic enough (`om < 60, |a| < 2.4`) to produce clean stance-to-stance chains (`r = 0.994-0.999`), `SVF4` (`p_hmd` 2nd-derivative) **already** has active acceleration (`>= 0.20 m/s^2`) and solves both common and independent drift without duck-foot mounting bias.
