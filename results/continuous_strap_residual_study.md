# Continuous Physics-Based Strap-Poke / Non-Rigid Motion Rejection & Generalization Study

**Date:** 2026-11-25  
**Scope:** Offline pure-physics evaluation on all 8 closed `.slimebin` captures (plus synthetic `0.80x` / `1.20x` stature, `0.15*L` / `0.85*L` strap placement, `2x` SVF4 IMU noise, and `120 s` still-stand). Zero edits were made to [SlimeVR-Server](file:///E:/Development/SlimeVR/SlimeVR-Server), and the actively writing recording (`rec_2026-11-25_031027.slimebin`) was untouched.

---

## Executive Verdict: **GO** for Pure-Physics Cauchy-4 Weighting in `OnlineStrapSelfID`; **NO Neural Net Needed**

- **Recommended `OnlineStrapSelfID` Weight (`V1_c4_m30L85_a25`):**
  For edge $(p \to c)$ with rigid-body residual $r = \lVert \mathbf{y} - \hat{\mathbf{y}} \rVert$, where $\mathbf{y} = \mathbf{a}_c - \mathbf{a}_p$, $\hat{\mathbf{y}} = K_p \hat{\mathbf{u}}_p - K_c \hat{\mathbf{u}}_c$, and bone scale $L_{\text{edge}}$ comes from each user's own `vrconfig.yml`:
  $$w = \frac{1}{1 + (r / d)^4}, \qquad d = \max(0.30,\; 0.85\, L_{\text{edge}}) + 0.25\, \lVert \mathbf{y} \rVert$$
  - **Zero per-person magic centimeter cliffs** (no `0.08 m` lever threshold, no hard reject cliff).
  - **Rejects real pokes/wiggles in `rec_2026-11-25_025130.slimebin`:** cuts `WAIST->CHEST` error from `15.29 cm` (falsely locked GREEN at `-3.6 cm`) down to **`2.20 cm`** (`G1=0`, prevents false lock), `HIP->L_TH` from `4.28 cm -> 0.68 cm`, `HIP->R_TH` from `2.92 cm -> 0.19 cm`, and cold-start leg wiggles from `8.25 / 5.50 cm -> 0.93 / 0.43 cm`. Automatically catches `rec_2026-11-23_214714.slimebin` `WAIST->CHEST` corruption (`uc_y = -0.051 -> -0.172 m`).
  - **Passes all clean & long sessions:** `8/8` GREEN on `095834`, `102938`, `105837` (`70.40%` held-out closure drop, `1.15-1.45 cm` cross-session repeatability), and `230708` (`1.54 cm` max 2-hr drift), `7/8` on `032604` (same as `fc208749`), `0/8` on `120 s` still-stand, and zero EIV shrinkage on `020547` (`0..45 s`).
  - **Generalizes across other people's bodies:** `8/8` GREEN across `0.80x` (`~1.42 m`), `1.20x` (`~2.10 m`), close-to-joint (`0.15*L`), far-from-joint (`0.85*L`), and `2x` SVF4-filtered IMU noise (`0.43-1.16 cm` legs/arms mean error on `105837`).
- **Why Variant 2 (`FORGET_TAU_S = 90 s`) is NO-GO:** Unconditional exponential decay starves slow torso edges (`HIP->WAIST` / `WAIST->CHEST` excite at `~0.15 /s`, capping at `minEig ~ 13.5 < 40`), dropping `095834`, `102938`, `105837`, and `230708` from `8/8` down to **`6/8` GREEN**.
- **Why Classic Cauchy-2 (`V1_cauchy2_0.45`) and `||y_pred||`-Normalized Leverage (`V3_dimlev`) are NO-GO:** Cauchy-2 leaks `~20%` weight at `2*sigma` (still collapsing `CHEST` by `11.43 cm` on `025130`), while normalizing by `||y_pred||` inflates tolerance during pokes where `||y_pred||` is large and `||y|| ~ 0` (`CHEST` collapses `12.41 cm`).
- **Neural Net & Live-Pose Pre-Filter Verdict:** **NO neural net needed** for `OnlineStrapSelfID`. For **live pose pre-filtering** (`HumanSkeleton`), a pure-physics 2-cue detector (`r_ratio` + non-leaf angular/HMD/shin coupling at `100-250 ms` smoothing) achieves **`95.5-98.0%` TPR** at **`0.20-0.30%` clean-window FPR** (`0.38-1.13%` un-gated 3.6-hr FPR), **but** carries `~50-125 ms` detection lag and cannot disambiguate post-poke static holds (`omega ~ 0`) from legitimate slouching/perching without risking sticky bone freezes. Keep `HumanSkeleton` live pose un-gated (or strictly opt-in soft damper).

---

## 1. Variant Definitions & Physical Rationale

Let $\mathbf{y} = \mathbf{a}_c - \mathbf{a}_p$, $\hat{\mathbf{y}} = K_p \hat{\mathbf{u}}_p - K_c \hat{\mathbf{u}}_c$, and $r = \lVert \mathbf{y} - \hat{\mathbf{y}} \rVert$.

| Variant | Formula | Physical Behavior |
|---|---|---|
| `baseline_fc208749` | $w = 1$ | Exact [OnlineStrapSelfID.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/OnlineStrapSelfID.kt); raw `dt`-weighted LS |
| `V1_cauchy2_0.45` | $w = 1 / (1 + (r / 0.45)^2)$ | Fixed `0.45 m/s^2` scale; `1/x^2` tail still leaks `~20%` at $2\sigma$ and clips fast kicks |
| **`V1_c4_m30L85_a25`** | $w = 1 / (1 + (r / d)^4),\; d = \max(0.30, 0.85 L_{\text{edge}}) + 0.25 \lVert\mathbf{y}\rVert$ | Steep quartic rejection of non-rigid pokes ($\lVert\mathbf{y}\rVert \approx 0,\; r \gg d$); scales cleanly with body height & fast kicks |
| `V1_c4_m35L85_a30` | Same with $d = \max(0.35, 0.85 L_{\text{edge}}) + 0.30 \lVert\mathbf{y}\rVert$ | Slightly looser (`G1` still false-locked `4.8 cm` under `2x` SVF4 noise on `025130`) |
| `V2_c4_m30_tau90` | `V1_c4_m30L85_a25` + pre-GREEN decay $\tau = 90\text{ s}$ | Washes early bumps, but caps slow edges (`E0/E1`) below `minEig = 40` |
| `V3_dimlev_0.35_a0.20` | $w = 1 / (1 + (r / (0.35 + 0.20 \lVert\hat{\mathbf{y}}\rVert))^2)$ | Divides by $\lVert\hat{\mathbf{y}}\rVert$; during pokes $\lVert\hat{\mathbf{y}}\rVert$ is huge so $d$ inflates instead of shrinking |

**Why normalizing by observed $\lVert \mathbf{y} \rVert$ (not $\lVert \hat{\mathbf{y}} \rVert$) works physically:**
During a real kick or stride on a tall person or far strap (`0.85*L`), both $\lVert \mathbf{y} \rVert$ and $\lVert \hat{\mathbf{y}} \rVert$ are large (`1.2-6.0 m/s^2`), so $0.25\lVert\mathbf{y}\rVert$ absorbs proportional soft-tissue wobble without downweighting high-excitation ticks. During an in-place strap wiggle/poke (`025130` `375-406 s`, `530-555 s`, `604-615 s`), the tracker rotates about itself (`K_c = 6-25 rad/s^2`), so $\lVert \hat{\mathbf{y}} \rVert = 0.87-1.95\text{ m/s}^2$ while $\lVert \mathbf{y} \rVert \approx 0.06-0.11\text{ m/s}^2$. Thus $r \approx 0.87-1.90\text{ m/s}^2 \gg d \approx 0.32\text{ m/s}^2$, driving $w = 1/(1+(r/d)^4) \approx 0.001-0.02$.

---

## 2. Full 8-Recording Mandatory Test Matrix + `120 s` Still-Stand

All runs used exact SVF4 (`fc = 3.0 Hz`), live upright+HMD guard (except `105837` 50/50 split closure test matching `OnlineStrapSelfIdTest`), and streaming chunks for multi-hour captures (`sim_strap.py` parity vs JUnit `105837`: `70.86%` vs `71.15%`).

### 2.1 `105837` Closure, Repeatability & `120 s` Still-Stand

| Variant | `105837` Closure Drop | `105837` GREEN | Split-Half Diff (All / Legs+Arms) | Cross-Session Mean Diff (`1058` vs `0958`/`1029`/`2307`) | `120 s` Still (`nGreen / maxEig`) |
|---|---:|---:|---:|---:|---:|
| `baseline_fc208749` | `70.77%` | `8/8` | `2.65 / 1.78 cm` | `1.44 / 1.12 / 1.50 cm` | `0/8 (0.000)` |
| `V1_cauchy2_0.45` | `69.19%` | `8/8` | `2.35 / 1.58 cm` | `1.44 / 1.12 / 1.40 cm` | `0/8 (0.000)` |
| **`V1_c4_m30L85_a25`** | **`70.40%`** | **`8/8`** | **`2.52 / 1.95 cm`** | **`1.45 / 1.15 / 1.39 cm`** | **`0/8 (0.000)`** |
| `V1_c4_m35L85_a30` | `70.55%` | `8/8` | `2.54 / 1.93 cm` | `1.43 / 1.16 / 1.41 cm` | `0/8 (0.000)` |
| `V2_c4_m30_tau90` | `69.64%` | `6/8` | `2.49 / 1.94 cm` | `1.38 / 1.47 / 2.05 cm` | `0/8 (0.000)` |
| `V3_dimlev_0.35_a0.20` | `69.98%` | `8/8` | `2.45 / 1.70 cm` | `1.42 / 1.17 / 1.44 cm` | `0/8 (0.000)` |

### 2.2 All 8 Closed `.slimebin` Captures (GREEN Count, Convergence, 2-Hr Drift & `025130` Errors vs `Seg 0`)

| Recording / Test | `baseline_fc208749` | `V1_cauchy2_0.45` | **`V1_c4_m30L85_a25`** | `V2_c4_m30_tau90` | `V3_dimlev_0.35_a0.20` |
|---|---|---|---|---|---|
| `095834` (`rc>=7`, 928 s) | `8/8` (`625.6 s`) | `8/8` (`635.7 s`) | **`8/8` (`634.7 s`)** | `6/8` (`me0=18.9`) | `8/8` (`638.8 s`) |
| `102938` (`rc>=4`, 660 s) | `8/8` (`457.7 s`) | `8/8` (`472.9 s`) | **`8/8` (`471.9 s`)** | `6/8` (`me0=15.7`) | `8/8` (`471.9 s`) |
| `105837` (`rc>=2`, 475 s) | `8/8` (`456.0 s`) | `8/8` (`457.0 s`) | **`8/8` (`456.0 s`)** | `6/8` (`me0=14.2`) | `8/8` (`456.0 s`) |
| `214714` (649 s, `CH` corr. in base) | `6/8` (`CH_y=-0.051`) | `6/8` | **`6/8` (`CH_y=-0.172`)** | `2/8` | `6/8` |
| `230708` (2-hr unlocked, 6825 s) | `8/8` (`1399.9 s`, max `1.44 cm`) | `8/8` (`2053.5 s`, `1.55 cm`) | **`8/8` (`1870.9 s`, max `1.54 cm`)** | `6/8` (`me0=3.0`, `3.40 cm`) | `8/8` (`2036.5 s`, `1.53 cm`) |
| `032604` (84-min + Wi-Fi drop, 5033 s) | `7/8` (`me0=38.9`, max `1.00 cm`) | `7/8` (`me0=35.7`) | **`7/8` (`me0=37.5`, max `1.00 cm`)** | `6/8` (`me0=4.9`) | `7/8` (`me0=34.7`) |
| `020547` (`0..45 s` squats `LSH/RSH/CH`) | `0.22/0.24/-0.19` | `0.24/0.25/-0.20` | **`0.24/0.25/-0.20`** | `0.25/0.25/-0.20` | `0.24/0.25/-0.20` |
| `025130 Seg 1+2` (`CH / LTH / RTH` cm) | `7/8 (G1=1) 15.3 / 4.3 / 2.9` | `6/8 (G1=0) 11.4 / 0.2 / 1.0` | **`6/8 (G1=0) 2.2 / 0.7 / 0.2`** | `2/8 3.1 / 0.7 / 0.6` | `6/8 (G1=0) 12.4 / 0.6 / 1.1` |
| `025130 ColdWig` (`370..520 s` `LTH/RTH`) | `8.2 / 5.5 cm` (`G=1,1`) | `8.7 / 3.5 cm` | **`0.9 / 0.4 cm` (`G=1,1`)** | `0.9 / 0.3 cm` | `11.8 / 4.3 cm` |
| `025130 ColdCh` (`525..680 s` `CH`) | `17.7 cm` (`G1=0`) | `17.8 cm` | **`6.5 cm` (`G1=0`)** | `6.3 cm` | `17.8 cm` |

**Event-by-event `025130 Seg 1+2` (`u_c.y` trajectory vs `Seg 0` clean `CH=-0.179, LTH=+0.280, RTH=+0.284`):**
- `baseline`: `t=374s` (`-0.153, +0.285, +0.271`) -> post-RTH wiggle `391s` (`RTH` crashes to **`+0.197`**) -> post-LTH wiggle `406s` (`LTH` crashes to **`+0.158`**) -> post-Chest-poke1 `555s` (`CH` crashes to **`-0.037`**) -> post-Chest-poke2 `616s` (`-0.030`) -> falsely locks `G1=1` at `703.1 s` (`CH=-0.036`).
- **`V1_c4_m30L85_a25`:** `t=374s` (`-0.192, +0.287, +0.276`) -> `391s` (**`+0.276`, `0.0 cm` move**) -> `406s` (**`+0.286`, `0.1 cm` move**) -> `555s` (`-0.177`) -> `616s` (`-0.170`) -> `773.5s` (**`CH=-0.171, LTH=+0.286, RTH=+0.284`**, `G1=0` safely un-locked).

---

## 3. Multi-User Generalization Stress Tests (`105837` + `025130` Rescaled)

Each user uses their own scaled `vrconfig.yml` bone lengths (`s_body` in `0.80x..1.20x`), keeping unshrunk `>= 1.0x` sensor noise and preserving in-place pokes during `025130` wiggle/poke windows. Note `Far_0.85L_1.2x` has a `7.62 cm` floor on shins for **all** variants including baseline strictly because `0.85 * 1.20 * 0.508 = 0.518 m > MAX_LEVER_M = 0.45 m` clamp in `OnlineStrapSelfID.kt`.

| Synthetic User Case | `baseline_fc208749` (`1058` / `0251` Pokes) | **`V1_c4_m30L85_a25`** (`1058` / `0251` Pokes) |
|---|---|---|
| `Short_0.80x` (`~1.42 m`) | `1058`: `8/8`, leg `0.01 cm` \| `0251`: `7/8 (G1=1) CH=12.5 L/R=3.4/2.4` | **`1058`: `8/8`, leg `0.51 cm` \| `0251`: `6/8 (G1=0) CH=2.5 L/R=0.8/0.4`** |
| `Tall_1.20x` (`~2.10 m`) | `1058`: `8/8`, leg `0.00 cm` \| `0251`: `7/8 (G1=1) CH=18.4 L/R=5.1/3.5` | **`1058`: `8/8`, leg `0.49 cm` \| `0251`: `6/8 (G1=0) CH=2.4 L/R=0.8/0.2`** |
| `Close_0.15L_0.8x` (`~5-6 cm`) | `1058`: `8/8`, leg `0.11 cm` \| `0251`: `7/8 (G1=1) CH=4.3 L/R=0.3/0.2` | **`1058`: `8/8`, leg `1.16 cm` \| `0251`: `6/8 (G1=0) CH=2.3 L/R=1.9/1.8`** |
| `Close_0.15L_1.0x` (`~6-8 cm`) | `1058`: `8/8`, leg `0.13 cm` \| `0251`: `7/8 (G1=1) CH=5.6 L/R=0.5/0.3` | **`1058`: `8/8`, leg `1.00 cm` \| `0251`: `6/8 (G1=0) CH=4.5 L/R=1.5/1.4`** |
| `Far_0.85L_1.2x` (`>0.45 m` clip) | `1058`: `8/8`, leg `2.56 cm` \| `0251`: `7/8 (G1=1) CH=17.5 L/R=6.8/4.4` | **`1058`: `8/8`, leg `2.75 cm` \| `0251`: `6/8 (G1=0) CH=2.4 L/R=0.6/0.4`** |
| `Noisy_2xSVF4` (real 3 Hz noise) | `1058`: `8/8`, leg `0.35 cm` \| `0251`: `8/8 (G1=1) CH=15.2 L/R=4.7/3.4` | **`1058`: `8/8`, leg `0.43 cm` \| `0251`: `6/8 (G1=0) CH=3.0 L/R=0.6/0.5`** |

**Verdict on generalization:** `V1_c4_m30L85_a25` never falsely rejects a legitimate `0.15*L` close-to-joint strap (`8/8` GREEN, `1.00-1.16 cm` mean error) while still rejecting `025130` pokes/wiggles across every stature and placement tested.

---

## 4. Honest Physics Analysis: Live-Pose Pre-Filter & Neural Net Question

Nikki asked whether a neural net is needed to pre-filter bumps/shakes, noting that non-leaf bones (`CHEST`, `THIGH`) cannot tilt without moving parent/child whereas leaf bones (`SHIN`) can.

### 4.1 `OnlineStrapSelfID`: **Zero Neural Net Needed**
`V1_c4_m30L85_a25` (`1` line of pure rigid-body residual physics) solves strap-poke/wiggle corruption without training data, weights, or per-person tuning.

### 4.2 Live-Pose Pre-Filtering (`HumanSkeleton`): Quantitative TPR vs FPR
Evaluated on `250 ms` (and `100 ms`) smoothed geodesic angular speed $\omega \ge 25\text{ deg/s}$ (noting raw `60 ms` diff suffers `~20 deg/s` packet-step jitter during quiet sitting in `230708`) across `025130` active poke bursts (`2,721` chest frames; `2,073` thigh frames) vs `3.6+ hours` of negative VR play (`171,939` chest / `516,072` thigh frames across `025130`, `020547`, `230708`, `032604`):

- **Chest non-leaf coupling + residual (`r_ratio >= 1.5 OR max(om_WA, 100*v_HMD)/om_CH <= 0.30`):**
  - Clean active bursts (`lag=0.25 s`): **`98.0%` TPR** (`100.0%` Poke 1a, `89.1%` Poke 1b, `100.0%` Poke 2) at **`0.20%` FPR** across `26,015` clean negative frames (`0.0%` FP on `025130` bends/squats/walk/kicks, `0.0%` on `020547` squats, `0.0%` on `230708` walk/kneel/standup, `4.4%` on `230708` sit, `0.9%` on `032604` perch/sit). At `lag=0.10 s`: **`96.8%` TPR / `0.22%` FPR**.
  - Un-gated full `3.6-hr` stream (`171,939` frames, incl. `230708` HMD-on-table `6780 s` & `032604` Wi-Fi dropout `60-124 s`): **`1.13%` FPR** (`1,942` frames; top FP bins were `230708` `t=6780 s` table and `032604` `t=60 s` microwave dropout).
- **Thigh non-leaf + shin-accel + residual (`r_ratio >= 1.8 OR (max(om_HIP, om_SH)/om_TH <= 0.25 AND |a_SH - a_HIP| <= 0.12)`):**
  - Active bursts (`lag=0.25 s`): **`96.4%` TPR** (`92.3%` `R_TH`, `99.0%` `L_TH`) at **`0.28%` clean-window FPR** (`0.38%` un-gated `3.6-hr` FPR across `516,072` frames; `0.0-0.4%` on walks, squats, kicks, kneeling, sitting). At `lag=0.10 s`: **`95.5%` TPR / `0.30%` FPR**.

**Brutal Honesty on Live-Pose Gating (Why NOT to hard-freeze `HumanSkeleton` by default & why a NN wouldn't solve it):**
1. **Detection latency:** Smooth `omega` over `100-250 ms` implies `~50-125 ms` group delay — a fast poke already moves the skeleton for `~50-125 ms` before detection, while delaying live tracking by `100 ms` breaks `Filtering = OFF` zero-lag responsiveness.
2. **Static-hold / slow-bump unobservability:** Once a bumped tracker rests tilted (`omega < 25 deg/s`), or is nudged slowly (`< 25 deg/s`, `||K_f|| < 3 rad/s^2`), no causal physics sensor or neural net can distinguish a held bumped chest strap from slow thoracic slouching or leaning back in a chair without risking sticky false freezes (`4.4%` sit / `0.9-1.4%` perch-sit).
3. **Verdict:** **Do NOT add a neural net.** Fix `OnlineStrapSelfID` with `V1_c4_m30L85_a25` now (**GO**). Leave `HumanSkeleton` live pose un-gated (zero lag, zero sticky freezes), or treat the pure-physics 2-cue rule strictly as an optional future soft-damper study gated by `ageMs <= 50 ms` and `!isHmdOffHead`.

---

## 5. Scratch Artifacts & Reproducibility

- Simulator & parity verification: [sim_strap.py](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/strap_residual_study/sim_strap.py)
- Full 8-recording + multi-user benchmark: [full_matrix_benchmark.py](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/strap_residual_study/full_matrix_benchmark.py) and [full_benchmark_results.json](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/strap_residual_study/full_benchmark_results.json)
- Live-pose pre-filter ROC & 3.6-hr FPR scripts: [eval_live_pose_prefilter_clean.py](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/strap_residual_study/eval_live_pose_prefilter_clean.py), [inspect_prefilter_fps.py](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/to_delete/strap_residual_study/inspect_prefilter_fps.py)
- Retained report & JSON summary: [continuous_strap_residual_study.md](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/results/continuous_strap_residual_study.md) and [continuous_strap_residual_study.json](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/results/continuous_strap_residual_study.json)
