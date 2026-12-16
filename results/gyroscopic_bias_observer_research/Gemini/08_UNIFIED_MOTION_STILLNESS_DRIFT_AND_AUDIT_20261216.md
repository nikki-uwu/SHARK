# 08. Unified Motion-Stillness Drift Research, Independent Forensic Audit & Live `alpha/v2` Prototype (2026-12-15 - 2026-12-16)

- **Date:** 2026-12-16
- **Baseline Audited:** `SlimeVR-Server alpha/v2 @ c9c2a4aef` (`c9c2a4aefcae6cb02ca1b8362cf053fa222eea5c`, tag `v21.1.5-shark-alpha-v2`, `dist/slimevr.jar` = `26,447,865 B`, SHA-256 `ee17ff913a4d476d7b2b3c4fd1f5e7068878f9f114cf6e5c25125e5e6d6662f9`), `SHARK` (`ref_v4_3`, `ref_algo_hash = 224af55e7e3f`, canonical per-user proportions `etalon/user_proportions.json`).
- **Scope Reviewed:** Complete 2026-12-15 to 2026-12-16 dual-team (ChatGPT & Gemini) motion-and-stillness gyroscopic drift research arc: Method B joint-acceleration phase-slope proof, cold-start stillness acquisition, outside physical & spectral experiments, Gemini dual-track convergence (`M6c+` -> `F4d` -> `Lego` -> `C3`/`C4 Gentle`) & Risk Lab (`Balanced`, `Strict`), 3D posture-projection forensics, cross-disciplinary scientific field sweep, independent forensic audit of both scoreboards and shipping Kotlin source, and Iteration-1 live Kotlin `alpha/v2` prototype evaluation.
- **Production Status:** Main `SlimeVR-Server` (`alpha/v2 @ c9c2a4aef`) remains **100% untouched** (`0`-byte production diff). All prototype work ran in an isolated clone pending Iteration-2 fixes, full `43/43` continuous `Eq0` + `Normal` validation, JUnit/soak verification, and independent `Model: "pro"` review.

---

## 1. Executive Verdict Summary

The December 15-16 campaign started from a single question: can body tracking extract repeatable residual post-VQF gyro drift across both quiet sits and gentle movement without creating wrong-way avatar pulls? By the end of the independent forensic audit and Iteration-1 live Kotlin prototype, the work converged on a clear architectural verdict: **keep SHARK's single-actuator `alpha/v2` architecture, remove the self-imposed rate and gating handicaps inside `SeatedLyingDriftEstimator.kt`, fuse Method B strictly as a rate-only motion observable alongside upstream sway-screened stillness blocks, and gate delivery in the output displacement domain under `Equalize @ t=0` evaluation.**

| Track / Mechanism | Verdict | Key Verified Evidence |
|---|---|---|
| **Parallel 4-class sidecar (`Angle + rate` emitting `D` beside SHARK `S`)** | **NO-GO (Rejected)** | Direct decomposition of all `120,183` directly supported seconds proved **`93.9%`** of `Angle + rate`'s Normal-mode win (`3.347 -> 2.626 deg`) came from a `useCalDebias` policy mismatch on `rc >= 1` (`-1.029 deg`), not active-motion superiority (`-0.043 deg` vs FIFO on `rc == 0`; **`+0.246 deg` worse** on post-reset drift only `2.932` vs `2.686 deg`). |
| **In-place `alpha/v2` unified single-actuator drift architecture** | **GO (Validated; Iter-2 Open)** | Isolated 4-file Kotlin prototype (`0` deps, `0` `Ref$*`, max bytecode `2,293 B`, `V0_Parity = 0.000000 deg`) across `5` flagship captures (`122/122` replays, `0` NaN): **`V3_Motion_ProtMed`** strictly beat baseline (`Eq0` DirSup `2.222 -> 2.186 deg`, AllValid `4.553 -> 4.372 deg`, **`219W / 39L`**, **zero** moments `>= 2.0 deg` worse anywhere); **`V4_Full_ProtLoose`** reached `2.000 deg` (`P95 6.93 -> 6.20`, AllValid `4.085`), with all `3-5 deg` setbacks isolated 100% to `V1_UnclogOnly`. |
| **Method B joint-accel phase-slope rate (`rate-only`)** | **GO (Rate Observable)** | Reconstructs `21`-component board-frame drift from `8` shared joints over `10-15 min` rolling motion history, carrying `+1.1 dpm` into moving kneels where `blk5 = 0` (`023041 HIP`: Full `+1.137 / +1.178`, Before-entry `+1.120 / +1.186`, Starting-at-entry `+0.088 / +0.059 dpm`). Must enter as rate + variance only, never as an un-debiased angle override. |
| **Upstream B2 sway screening + `15 s` Hann Benesty DTD** | **GO (Upstream of KF)** | Rescued `031027 CHEST` (`+13.11 / +13.41 deg` in Risk Lab Balanced vs `+23.85 / +24.28 deg` in `C4`) by dropping `12/31` negative sway blocks *before* poisoning the filter; output-only braking acts too late. Direct sway subtraction (`steer`) is **`NO-GO`** (cancels real drift/turns). |
| **Output-Domain Protection Level (`PL`) & single-actuator HOLD** | **GO (Iter-2 Split Needed)** | Replaces both shipping `SeatedLyingDriftEstimator`'s permanent `0.60 dpm` rate-killer floor (`69.4%-100%` suppression of `-0.72 dpm` sits) and fixed `+-6 deg` ceilings. Iteration 2 must split corroborated **diffusive (`sqrt(T)`)** vs coasting **ballistic (`T`)** integral uncertainty and unwind post-reversal latches. |
| **Rigid constant 3D `b_pcb` cross-posture projection & blanket `P_perp` erasure** | **NO-GO (Falsified)** | On warm calibrated `ICM-45686`, LOPO 3D projection scored **`0.823 dpm`** vs **`0.376`** scalar vs **`0.283`** zero (`023041 R_SH` flipped `+1.29 -> -1.25 dpm` at `< 2 deg` tilt diff). Blanket `> 35 deg` erasure halved anchored losses (`12 -> 5`) but also halved wins (`13 -> 7`, `1.287 -> 1.312 deg`) and hurt `HD7x3`. Separate memory retention from unmeasured-axis authority via `obs_proj`. |
| **Multiplicative confidence stacking, `U2` IMM, `U4b` FOGM, `H3_RawOppFidget`, `A3_SoftTurn`** | **NO-GO (Falsified)** | Multiplicative stacking collapsed `HD7x3` `-10.7%` (`84.1% -> 73.4%`); `U2` IMM collapsed `HiDrift 5m` to `18.7%`; `U4b` FOGM dropped `HiDrift 5m` to `47.2%`; `H3_RawOppFidget` collapsed thermal `031027` to `-143%`; `A3_SoftTurn` collapsed `HIP_HD` `85.7 -> 61.1%`. |
| **Rotary spectra, couch-contact chord, differential tilt graph, neural `q08`** | **Diagnostic / Parked** | Rotary spectra fixed synthetic `20 ms` delay (`1.728 -> 0.292 deg`) but tied plain on natural replay (`2.635 vs 2.630 deg`); couch-contact had `0` directly observed torso seconds (`376` quiet horizontal s) and `> 100%` worst false pivot response; differential tilt gained `-0.00074 deg` on supported samples; neural `q08` (`2.518 deg`, `322L`) remains a single-wearer exploratory trust challenger. |
| **Open Iteration-2 & Hardware Boundary (Wall Type B)** | **OPEN** | (1) Diffusive (`sqrt(T)`) vs ballistic (`T`) protection-level split + `031027 CHEST` reversal unwind; (2) separating `V1_UnclogOnly`'s 3 bundled edits (`WAIST` `nodeGain()` + post-cal guard vs `energy=0.10`/deadzone drop); (3) firmware exposure of VQF rest-lock / bias-update events (and optional `T_die`) to break exact `0.000000 deg` Wall Type B post-VQF ambiguity. |

---

## 2. Method B Joint-Acceleration Phase-Slope Proof & Physical Ablations

### 2.1 Shared-Joint Phase-Slope Formulation

Rather than waiting for downstream heading controllers to settle, **Method B** operates directly on native fused board quaternions `R_i`, unaligned world linear accelerations `a_i`, and 6-DoF HMD pose `p_hmd, R_hmd` across **7 body trackers** (`HIP, WAIST, CHEST, L_TH, R_TH, L_SH, R_SH`; upper arms excluded), **21 board-frame drift components**, and **8 physical links** (`CHEST <-> HMD neck`, `HIP <-> CHEST`, `WAIST <-> CHEST`, `HIP <-> WAIST`, `L_TH/R_TH <-> HIP`, and `L_SH/R_SH <-> TH`):

1. **Operator-Commuting Causal Filtering & Moment Summarization:** Inputs are sampled onto a `125 Hz` grid and passed through six identical causal 1st-order `4 Hz` poles applied identically to `R_i` components and `a_i`. Joint acceleration `a_i + d2(R_i u_i)/dt2` (with generic headset neck offset `[0, -0.085, +0.120] m` for `CHEST <-> HMD`) is computed via centered backward 2nd differences, sampled at `25 Hz`, and aggregated into non-overlapping `1 s` second-moment Gram matrices on mutually valid instants.
2. **Horizontal Complex Phase & Rolling History:** Representing horizontal acceleration as complex `x - i z` maps a positive world-up yaw rotation to a positive complex phase angle. Unknown board-fixed lever arms `u_i` are initialized from yaw-invariant vertical motion and refitted every `120 s` over the preceding `900 s` (`15 min`, requiring `>= 60 s` post-reset history; pure yaw resets preserve physical motion history while non-yaw resets segment it). Every `5 s`, one robust complex cross-product block is formed with weight `(coherence^6) * smooth_energy(0.5 m/s^2)`.
3. **21-State Board-Frame Bias Regression:** Let `g_i(t)` be world-up in tracker `i`'s PCB coordinates and `X_i(t) = integral g_i(tau) d tau` (in elapsed minutes). Over up to `15 min` of rolling `5 s` blocks, Method B solves all 21 board-frame drift components jointly (with optical drift fixed to `0` and a `1.0 deg/min` per-axis ridge prior regularizing unobserved axes):

```text
phase_ij(t) ~ c_ij - X_i(t) * b_i + X_j(t) * b_j
current_rate_i(now) = g_i(now) * b_i
```

Weighted mean subtraction profiles out each link's unknown constant phase `c_ij`. The inverse normal matrix yields projected rate variance, while a separate companion gauge/residual pass estimates remaining angular error `e` from the same underlying joint-phase observations (so `e` and `rate` share evidence and are not independent sensors). Original Method B projected rates at `10 Hz`; shared downstream evaluations acted at `1 Hz`. Causal prefix truncation tests verified exact prefix invariance, and constant world/board frame rotations agreed to `<= 1.25e-6 deg`.

### 2.2 Decisive `023041` HIP History Ablation

On `023041`, both `HIP` kneels (`Kneel 1: 1993..2111 s`, `Kneel 2: 2287..2407 s`) had real movement and `0` qualifying stillness blocks (`blk5 = 0`), yet Method B produced accurate `+1.1 dpm` rates (`+1.1083 / +1.1315 dpm` at inspection cursors `2044.09 / 2052.40 s` vs `~+1.18 dpm` long-fit slope). Removing history before or after kneel entry isolated the exact physical source of that signal:

| Joint History Available (`023041 HIP`) | Mean Rate, Kneel 1 (dpm) | Mean Rate, Kneel 2 (dpm) | Interpretation |
|---|---:|---:|---|
| **Full rolling history (up to `15 min`)** | `+1.137` | `+1.178` | Baseline Method B output |
| **Before kneel entry only** | `+1.120` | `+1.186` | Earlier active walking carries virtually all signal |
| **Starting at kneel entry only** | `+0.088` | `+0.059` | In-kneel motion alone has near-zero immediate slope leverage |
| **Unexpected `+3.0 dpm` injected at entry (first `60 s` response)** | `+0.012` | - | Long persistence helps steady drift but masks abrupt onset |

This ablation proved a core physical duality: Method B's rolling motion-phase regression genuinely solves the `blk5 = 0` moving-kneel blind spot by transporting motion-observed drift across quiet/slow transitions, **but** its long inertia cannot react quickly to sudden bias jumps or VQF re-locks without pairing a local stillness/changepoint observer.

### 2.3 Cold-Start Stillness & Motion Acquisition (`3,610` Stretches vs `625` HOLD Episodes)

To test acquisition with zero prior memory (analogous to starting already seated or lying down), ChatGPT cleared all prior quiet-observer history across **`3,610` slow per-tracker intervals (`>= 15 s`)** spanning all `57` recordings (retaining native fused IMU streams and ordinary SHARK as recorded). Gemini ran a complementary zero-memory sweep across **`625` uninterrupted `>= 90 s` HOLD episodes** (`158` `Quiet-Still` with `>= 2` agreeing `blk5` blocks + `467` `Moving-Slow/Sway` with `0-1` blocks).

| Elapsed Age (ChatGPT `3,610` Stretches) | Estimate Available / Surviving Stretches | Right Sign / Meaningful Reports (`|r| > 0.25 dpm`) | Signed Rate Within `+/-0.5 dpm` / Reports |
|---|---:|---:|---:|
| `30 s` | `100 / 1,643` | `35 / 52` (`67.3%`) | `55 / 100` (`55.0%`) |
| `60 s` (`1 min`) | `165 / 713` (`23.1%`) | `56 / 92` (`60.9%`) | `86 / 165` (`52.1%`) |
| `120 s` (`2 min`) | `143 / 297` (`48.1%`) | `55 / 74` (`74.3%`) | `95 / 143` (`66.4%`) |
| `180 s` (`3 min`) | `66 / 159` (`41.5%`) | `31 / 37` (`83.8%`, of `93` total meaningful) | `43 / 66` (`65.2%`) |
| `300 s` (`5 min`) | `48 / 81` (`59.3%`) | `22 / 24` (`91.7%`) | `29 / 48` (`60.4%`) |
| `600 s` (`10 min`) | `10 / 16` (`62.5%`) | `6 / 7` (`85.7%`) | `8 / 10` (`80.0%`) |

Key verified cold-start laws:
1. **No universal elapsed-time timer survives:** At `3 min`, only `37 / 93` meaningful stretches even received a report (`31/37` right sign), and in the fixed `159`-stretch cohort lasting `3 min`, availability rose then fell (`56 -> 79 -> 66`) as fresh quiet evidence expired. On `187,776` cold tracker-seconds (ordinary MAE `5.352 deg`), `Wait 60 s` (`5.320 deg`, `770` loss-s `> 1 deg`) was no safer than gradual confidence weighting (`5.316 deg`, `776` loss-s), whereas capping early cold sign correction at `0.25 dpm` yielded `5.334 deg` with `0` loss-s (while warm history averaged `4.804 deg`).
2. **Sign confidence improves faster than magnitude; synthetic sensitivity does not certify absolute sign:** At `2 min`, reports with `|rate|/sigma >= 2` reached `20/22` right sign (`14/22` within `+/-0.5 dpm`) vs `5/9` (`2/9`) at `1 min`. Injecting `+1` or `+2 dpm` shifted 1-min estimates cleanly by `+0.823` and `+1.650 dpm` on eligible pairs, testing incremental sensitivity only without certifying natural baseline sign.
3. **Tracker-dependent cold spotlights & strict stillness/motion complementarity:**
   - `031027 HIP` first emitted near-zero at `85 s` and reached **`-0.662` vs `-0.827 dpm` at `115 s`** (`031027 CHEST` took `565 s` and later flipped sign; `065729 WAIST` first reported at `246 s`).
   - Neither moving `023041 HIP` kneel produced qualifying quiet evidence (`0` quiet blocks); `231822 HIP` likewise produced `0` quiet blocks while cold Method B recovered `-0.810` vs `-0.813 dpm` by `5 min`.
   - External `user1`/`user2` captures had `360` starts but only `16` lasting `60 s`, with `0/16` admitting an eligible quiet observation under strict stillness thresholds (natural fidget loss remains an open field issue).
   - Gemini's `625`-episode split confirmed exact cold complementarity: on `Quiet-Still` (`158` ep), `Best_M6c_Plus`/`F3a`/`F3b`/`F4a` reached `72.0%` sign accuracy (`c >= 0.25`) by `180 s` and `83.3-84.6%` (`100.0%` at `c >= 0.70`, `n=6`) by `600 s` (`031027 HIP` `-8.52 -> -3.45 deg`) while cold `B` stayed blind; on `Moving-Slow/Sway` (`467` ep), `Best_M6c_Plus` stayed `100%` silent (`0.00 deg` harm) while cold `B` and `F4a` achieved `85.3-100%` at `180 s` and `92.3-93.3%` at `300 s`.

### 2.4 Outside Physical, Spectral, Contact & Dual-Memory Experiments

Four independent physical/algorithmic probes tested whether overlooked signals could further separate true gyro drift from motion or turns across the `23` long recordings (`>= 600 s`, `286,150` valid body tracker-seconds, `120,183` directly supported):

- **Rotary Spectra (`+f` vs `-f` Timing Skew vs Heading Rotation):** A constant yaw offset rotates CCW (`+f`) and CW (`-f`) horizontal spectral components identically, whereas a fixed timing delay shifts them oppositely. On `4 s` joint-acceleration windows with an imposed `20 ms` delay, paired rotary spectra cut mean phase error from **`1.728 deg -> 0.292 deg`** while preserving a `7 deg` imposed rotation. On natural replay, however, paired vs plain scored **`2.635 deg vs 2.630 deg`** - proving fixed inter-sensor timing skew does not explain most real residual error.
- **Two-Contact Couch Friction & Optical Neck-Chord Geometry:** If pelvis and upper back rest stationary against a couch, a rigid horizontal pivot of angle `theta` at lever radius `R = 0.40 m` requires neck chord displacement `2 R sin(|theta|/2)` (`~7 mm/deg`). Across all 23 recordings, only **`376` distinct near-horizontal seconds** with quiet pelvis and chest occurred (`072652` `220 s`, `065729` `108 s`, `032604` `48 s`), with **`0` direct torso yaw observations**. On `072652` (`709-716 s` vs `777-784 s`), median torso bearing changed `1.64 deg` (requiring `11.47 mm` rigid travel at `40 cm`), while measured optical neck travel was `4.53 mm` (`2.09 mm` head-turn allowance, permitting `~0.95 deg` rigid turn); however, `5 mm` of cushion flex/slip removes the contradiction and intermediate neck travel spanned a `48 mm` box. On a synthetic `+/-3 dpm` challenge (`21` overlapping intervals, `42` drift / `168` pivot trials), mean drift response vs mean (worst) false turn response was `34.4%` vs `8.1%` (`114.9%` worst) at `0 mm` extra allowance, `18.9%` vs `2.3%` (`87.3%`) at `5 mm`, and `10.6%` vs `0.8%` (`59.8%`) at `10 mm`. Verdict: conditional diagnostic check only; cannot steer or identify which tracker drifted.
- **Differential Paired Yaw with Linear Tilt Regression (`21` pairs):** Subtracting vertical rates cancels common-mode turns, and regressing out linear tilt changes across `12 s` blocks improved all-valid MAE from `3.89825 -> 3.88952 deg` (`3,426 -> 3,319` losses), while adding only **`-0.00074 deg`** on the `120,183` directly supported seconds (`-0.00006 deg` outside the `9` familiar recordings). Removing the geometric shortest-swing phase term had zero cost (`3.88981 deg`).
- **Classic Reserve, Dual Memory (`10` Recent + `14` Older) & Learned Quantile (`q08`):**
  - *Dual memory (`10` recent + `14` older diverse directions):* On all `286,150` valid seconds, guarded FIFO scored `3.8983 deg` (`3,426` losses), preselected guarded dual + extra joint check scored `3.8923 deg` (`4,082` losses), exploratory agreement supplement scored `3.8891 deg` (`3,443` losses, vs matched `F5` `3.8825 deg` / `7,587` losses). Removing `230708 R_SH` shrank the supplement advantage to `0.00005 deg`, and the extra slow-delivery joint validator reached the optical neck on only `~5%` of enabled seconds (hurting `4,056` vs helping `3,061` immediate steps).
  - *Classic reserve:* Transporting the previous angular observation through actual ordinary steps + supported drift achieved **`3.151 deg`** (`7,635W / 119L`, vs ordinary `3.347` and FIFO `3.201`) on `120,183` supported seconds (`3.8213 deg` all-valid), providing a clean conservative baseline.
  - *Learned trust model (`q08`):* `60` small networks across `10` held-session groups predicted how much of a proposed signed angle to trust, reaching `2.518 deg` (`29,487W / 322L`) on `120,183` supported seconds (`3.4758 deg` all-valid), with more large losses than `Angle + rate` (`224`) and weaker familiar HIP exits on single-wearer reused sessions.

---

## 3. Gemini Dual-Track Convergence (`M6c+`, `F4d`, `Lego`, `C3`, `C4 Gentle`) & Risk Lab (`Balanced`, `Strict`)

### 3.1 Evolution From `M6c` Through `F4d` to `C4 Gentle` & `Risk Lab`

In parallel with Method B, Gemini evolved a 3D chip-frame stillness/Markov Kalman filter across `57` frozen captures (`43` primary + `14` `user1`/`user2` `6T`) and an adversarial stress suite (`Swivel`, `VQF-Lock`, `SignRev`, `HiDrift 5m/10m`, `YawRst`, `PhaseStep10deg`):

1. **`Best M6c+` Textbook Ablations (`57/57`, `6/6` Gate PASS):** Adding `U1a` Soft-PDA (`maxPull 4.85 -> 1.30 deg`; two-sign `+/-3 dpm` true turn-chasing leakage `(sw+ - sw-)/2` cut **`7.8x`** from `2.02 -> 0.26 deg`), `U1b` parallel-reset 3D Page-CUSUM, `U1c` pre-update GLR (`+10 deg` phase-step false rate cut **`8.3x`** from `1.58 -> 0.19 dpm`), `U3` Bryson-Henrikson AR(1) 5th lock-noise state, and `U4a` directional information forgetting yielded `Best M6c+` (`test_in_user 1.042 deg`, `all43 1.983 deg`). Honest `NO-GO` ablations rejected `U2` 3-mode IMM (spread-of-means covariance collapse: `HiDrift 5m = 18.7%`) and `U4b` unconditional `40 min` FOGM decay (`HiDrift 5m = 47.2%`, eroded `023041 K1 0.06 -> 0.59 deg`).
2. **Combining `Best M6c+` + `ChatGPT B` (Rate-Only):**
   - `F3a` (single unified KF, `6/6 PASS`): `test_in_user = 0.953 deg (+19.3%)`, `all43 = 1.870 deg (+16.3%)`, `Swivel = 1.37 deg`, `VQF/SRev = 1.09/1.44 deg`, `YawRst = 1.7%`.
   - `F3b` (non-recursive 3D Covariance Intersection, `6/6 PASS`): `test = 0.953 deg`, cleanest `corr(conf, |err|) = -0.488`, `031027 CHEST = 7.72 deg`, `HiDrift = 84.9%/84.7%`, `PhaseStep = 0.01 dpm`.
   - `F4d` (selective authority: `B`-primary + `M6c+` stillness & 3D Page-CUSUM override + `SingleRamp(0.25, 0.40, 0.55)`): matched standalone `B` on held-out motion (`test = 0.932` vs `0.931 deg`) while retaining `M6c+` quiet sit/stress strength (`all43 = 1.811 deg (+18.9%)`, `HiDrift = 84.8%/85.0%`, `VQF/SRev = 1.07/1.40`, `PhaseStep = 0.00`).
3. **Part 1 Hygiene (`Conv_Part1_Best`) & Part 2 Convergence (`C3`, `C4 Gentle`):**
   - Forensic dissection of `F5 V8` exposed why it passed constant-rate `HD7x3` (`82.3%`) yet collapsed on `HIP_HD` (`51.2/59.2%`, `031027_thermal_8to1 = -121.6%`): `still_clean_cusum`, `H3_RawOppFidget` (alone `-143%` thermal and `2x` VQF/SignRev), and `QuietBrake` double-shrinkage. Keeping only clean non-overlapping pieces (`H1_AcqGuard` + `CleanSig(0.44)` + `18 s` pre-reset median `YawRst`) produced `Part 1` (`F4d_Hygiene_Clean`: `HIP_HD = 85.7/85.2%`, `YawRst = 2.0%`).
   - Part 2 dropped harmful `A3_SoftTurn` (which had crashed `HIP_HD` `85.7 -> 61.1%`), kept `StepA_Clean = A1_PostSlew` (fixing `120851 WAIST 6.624 -> 4.720`) + `A2_SeatedLegB` (cutting `032604 L_TH 5.803 -> 5.579`), gated `LegoMemoryBuffer` (`B1_F4d_Lego_Fwd`, MAE `4.0043 -> 4.0017`) on `cusum_epoch` without destructive `P_perp` erasure, fixed symmetric peer+HMD swivel vetoing in `_measure_fwl_blocks` (`Swiv True 0.65 -> 0.12 deg`), and removed `ConsGuard`'s blind-mode `75%` penalty (`blind_floor = 0.40`), yielding **`C4 Gentle`** (`3.9710 deg`, lowest MAE across all `32` models, `+24,306 s` net vs `C0`, `0` `user1`/`user2` slot regressions `>= 1.0 deg`).

### 3.2 Verified `23`-Recording (`286,150` Valid Tracker-Seconds, Orig-Ref-Zero vs `C0`) Scorecard

All rows below use Gemini's matched `23`-recording (`>= 600 s`, `286,150` valid body tracker-seconds) Original-Reference-Zero evaluator against `C0` (SHARK without shipping seated drift; shipping `C2` scored `4.3412 deg` on the standard reader vs ChatGPT's forward-only ordinary `4.3386 deg`). `HD7x3` 10m reports the mean 10-minute reduction across `21` single-slot constant injections (`7` slots x `+3/-3/+5 dpm`) on `031027 [1200..1800 s]` re-zeroed at `1200 s` (a sensitivity test distinct from original-zero natural error).

| Native Gemini Method | 23-Rec MAE (deg) | P95 (deg) | Wins / Losses vs `C0` (`>= 1 deg` s) | Net vs `C0` (s) | `HD7x3` 10m Cut | `HIP_HD` 5m / 10m | `Swiv` True / Max (deg) | `VQF / SRev` (deg) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C0` (SHARK Only)** | `4.3395` | `13.764` | `0 / 0` | `0` | - | - | `0.00 / 0.00` | `0.00 / 0.00` |
| **`C2` (Shipping Seated)** | `4.3412` | `13.687` | `5,442 / 5,524` | `-82` | - | - | - | - |
| **`F5 V8`** | `4.0008` | `11.618` | `36,315 / 18,926` | `+17,389` | `82.3%` | `51.2% / 59.2%` | `0.06 / 5.80` | `1.50 / 1.02` |
| **`Part 1` (`F4d_Hygiene_Clean`)** | `4.0072` | `11.940` | `36,733 / 16,904` | `+19,829` | `83.4%` | `85.7% / 85.2%` | `0.19 / 6.94` | `1.07 / 1.40` |
| **`Risk Lab Balanced` (`Part 1 + B1_B2_bal`)** | `4.0046` | **`11.603`** | `30,125 / 10,067` | `+20,058` | **`85.3%`** | - | **`0.05 / 6.84`** | - |
| **`Risk Lab Strict` (`Part 1 + B1_B2_blk_cov`)** | `4.0985` | `12.046` | `24,073 / 4,712` | `+19,361` | `84.8%` | - | `0.06 / 5.86` | - |
| **`Convergence C3` (`C3_F4d_Conv_Min`)** | `3.9922` | `12.020` | `27,127 / 5,573` | `+21,554` | `82.5%` | `85.7% / 85.2%` | `0.10 / 6.32` | `1.01 / 1.34` |
| **`Convergence C4 Gentle`** | **`3.9710`** | `11.986` | `30,933 / 6,627` | **`+24,306`** | `82.5%` | `85.7% / 85.2%` | `0.12 / 6.25` | `1.02 / 1.34` |

*(Note: `Risk Lab Balanced`'s exact `85.27%` `HD7x3` 10m mean had a worst single-slot case of `36.74%`. `Risk Lab Balanced` cut `>= 1 deg` losses `-40.4%` vs `Part 1` / `-46.8%` vs `F5 V8` while beating `Part 1`'s MAE and P95; `Risk Lab Strict` cut losses `-72.1%` vs `Part 1` (`5.91% -> 1.65%` all-valid harm). `C4 + Risk Lab` was never run together.)*

### 3.3 Seven-Clip Spotlight Head-to-Head (`Ordinary` vs `C4` vs `Balanced` vs `Angle + rate`)

Comparing delivered Normal trajectories across the `7` recordings with saved full `C4` curves (`023041, 032604, 031027, 120851, 065729, 230708, 004611`, `37,120` directly supported tracker-seconds; aggregate means: Ordinary `3.744`, Balanced `3.641`, `C4` `3.617`, Guarded FIFO `3.487`, Classic reserve `3.426`, `Angle + rate` `2.747`, `q08` `2.609 deg` - unraveled in Section 5.1) revealed the exact physical trade-offs at key cursors (signed Normal error in `deg`; closer to `0` is better):

| Recording, Tracker, Time | Ordinary SHARK | Gemini `C4` | Gemini `Balanced` | ChatGPT `Angle + rate` | Physical Diagnosis |
|---|---:|---:|---:|---:|---|
| **`031027 HIP`, `2834 s`** | `-24.12` | **`-7.15`** | **`-5.89`** | `-18.36` | `110` quiet `blk5` (`~ -0.72 dpm`); `C4` accumulated `+17.41 deg`, `Angle + rate` hit fixed `+-6 deg` cap (`20 s` post-exit abs mean: `Balanced 6.66`, `C4 7.87`, `Angle + rate 18.14`). |
| **`031027 CHEST`, `2838 s`** | `+23.68` | `+24.28` (`+23.85`*) | **`+13.41`** (`+13.11`*) | `+17.91` | Only `31` `blk5` blocks (`45%` negative sway). `Balanced` dropped `12/31` negative sway blocks **upstream of KF**; `C4` output-only braking acted too late. |
| **`023041 HIP`, `2122 s`** | `+2.43` | **`-0.05`** | `-0.39` | `+0.54` | Kneel 1 exit (sparse first supported second; `B` carryover). |
| **`023041 HIP`, `2407 s`** | `+3.21` | `+1.03` | **`+1.02`** | `+1.58` | Kneel 2 exit (`B` carryover; `0` quiet blocks). |
| **`023041 R_TH`, `2463 s`** | **`+0.42`** | `+0.46` | `+0.46` | `+3.46` | Largest supported loss for `Angle + rate` (`+3.04 deg` worse while ordinary stayed near `0`; `sigma_ref = 4.52 deg`). |
| **`120851 WAIST`, `1148 s`** | **`-5.62`** | `-5.69` | `-7.97` | `-5.90` | Post-NYR couch sit (`A1_PostSlew` kept `C4` clean; `Part 1 + Balanced` still carried post-NYR `B` slew leak). |
| **`004611 WAIST`, `2097 s`** | `-6.18` | `-6.18` | `-6.18` | **`-0.20`** | **Not active-motion recovery:** `rc = 5` `useCalDebias` policy mismatch (`ref` already sat at `+5.94 deg` at `rst+2 s`; see Sec 5.1). |

*(`+23.85` / `+13.11 deg` reflect Gemini's native `C0` alignment; `+24.28` / `+13.41 deg` reflect ChatGPT's aligned Normal comparator.)*

### 3.4 Risk Lab Architecture Laws: 3-Confidence Separation, Anti-Stacking & Upstream Screening

Three architectural findings from Risk Lab governed the final Kotlin design:

1. **Explicit 3-Confidence Separation (Zero Double-Shrinkage):** Risk Lab cleanly separated (i) **Confidence 1 (`cov_3d_axis`)** integrating chip-frame sensitivity `C_vec` and projecting `C^T P_eff C`, (ii) **Confidence 2 (`rate_stationarity / DTD`)** merging filter `sigma_dir` with B2 Benesty-DTD `sigma_inflate` and upstream block screening *before* B1 (verified exact non-overlap `<= 1.15e-7 < 1e-6`), and (iii) **Confidence 3 (`PL_angle`, `sigma_0`, `sigma_Delta`, `P_harm`)** gating output pulls in heading-angle space. `P_harm` showed monotonic empirical harm calibration across `166,247` active-rate hold steps in `[0.30, 0.60]` (predicted `0.355 / 0.452 / 0.583` vs empirical instantaneous harm `0.330 / 0.463 / 0.529`; 5-min harm remained `<= 36.3%` below `P_harm = 0.50`, explaining why centering `entry_hypotheses` at `[0.45, 0.64]` eliminated Phase 1's MAE tax).
2. **Why Multiplicative Confidence Stacking Fails:** Multiplying B2's `conf_brake_mult` after B1 with overlapping decay (`F5_V8__naive_stack`) collapsed `HD7x3` 10m **`84.1% -> 73.4%` (`-10.7%`)**, cut net wins `+17,890 -> +13,995`, and degraded MAE `4.098 -> 4.172 deg`. Uncertainty must inflate variance into **one** final decision gate rather than stacking multiplicative dampers.
3. **Why Upstream B2 Sway Screening Beats Output-Only Braking & Direct Subtraction:** On `031027 CHEST` (`[1500..2830 s]`), `12/31` blocks were negative sway outliers. `C4` braked outward output steps only *after* the KF absorbed those blocks (`+23.85 / +24.28 deg`), whereas `Risk Lab Balanced` applied B2's `15 s` Hann Benesty DTD **upstream of the KF** (`apply_to_block_observations`), discarding contaminated blocks before state update (`+13.11 / +13.41 deg`). Meanwhile, **direct sway subtraction** (`gentle_attenuated_cancel` / `steer`) strictly lost to `warning_brake` on both `F5_V8` (MAE `4.1259 vs 4.1121`, `YawRstWipe 21.34% vs 2.0%`) and `W2_FB_F4d` (`4.1618 vs 4.1493`, `YawRstWipe 26.42% vs 6.27%`) and nearly doubled wrong-way harm in the independent tilt-regression study (`7,080` vs `4,235` s) because subtracting collinear sway cancels genuine drift and turns.

### 3.5 3D Posture-Projection Audit: Disproving Constant Rigid 3D `b_pcb` on Warm `ICM-45686`

A dedicated read-only audit across `065729`, `031027`, `032604`, and `023041` directly tested whether cross-posture yaw-drift changes obey a constant rigid 3D chip-frame bias `drift_yaw(t) = b_pcb * g_pcb(t)`:

- **Rigid 3D LOPO Falsification (`8` multi-cluster `(capture, slot)` pairs, `>= 25 deg` separation):** Fitting 3D `b_pcb` on clean motionless `blk5` blocks explained only `R^2_vs_1d = -0.002..+0.307` beyond a constant scalar, and **Leave-One-Posture-Out (LOPO) cross-posture prediction failed catastrophically**: 8-case mean LOPO MAE was **`0.823 dpm` (3D)** vs **`0.376 dpm` (1D scalar)** vs **`0.283 dpm` (predicting zero)**, with blind 3D extrapolations blowing up to `-1.95 dpm` (`065729 R_SH`, `59.5 deg` flip vs `+0.29` true), `+2.07 dpm` (`031027 R_SH`, `53.2 deg` vs `-0.44`), and `+1.86 dpm` (`032604 HIP`, `51.4 deg` vs `+0.13`).
- **Non-Stationarity at Fixed Gravity:** Even at virtually identical `g_pcb` (`< 2 deg` tilt change), `023041 R_SH` flipped **`+1.29 -> -1.25 dpm`** between Kneel 1 and Kneel 2 (`023041 R_TH` shifted `+2.55 -> +0.07 dpm` at `< 3 deg`), and constant-posture `blk5` `std` spanned `0.44..1.65 dpm` across long sits (`031027 R_SH` shifted `[-0.97, -0.42, -0.23 dpm]` across thirds) due to internal VQF rest-bias re-locks, thermal drift, and motion-induced tilt-leakage hysteresis.
- **Anchored Transition Counterfactual (`n = 81` anchored transitions, `>= 20 deg` flip or `>= 30 deg` internal):**
  - `C0 = 1.327`, `C2 = 1.369 (0W/76N/5L)`, `M6c = 1.287 (13W/56N/12L)`, `F5_V8 = 1.293 (16W/53N/12L)`, `W2_FB = 1.351 (14W/51N/16L)`.
  - **Blanket perpendicular erasure (`M6c_1D_Forget` zeroing `b_perp` on `> 35 deg` flips):** Cut anchored losses by more than half (**`12 -> 5`**), **but** simultaneously halved anchored wins (**`13 -> 7`**, worsening mean error `1.287 -> 1.312 deg`) and later degraded constant-3D synthetic recovery (`031027_const_3dpm 89.8 -> 58.0%`, `L_TH+3 95.2 -> 73.7%`).
- **Architectural Law:** Separate **keeping old 3D information** from **granting authority on newly exposed unmeasured axes**. Keep prior-posture memory alive (for returning postures) while widening orthogonal covariance `P_perp` on large tilts and gating projection authority through `obs_proj = 1 - (g^T P g) / sigma_prior^2`, so `2+` fresh in-posture `blk5` blocks immediately dominate Posture B without blindly projecting narrow-cone Posture A noise.

---

## 4. Cross-Disciplinary Deep Field Sweep Takeaways

A live-verified cross-disciplinary literature and open-source sweep mapped SHARK's empirical findings onto five mature scientific fields, providing four concrete algorithmic transfers plus the exact hardware boundary:

| Mechanism | Scientific Discipline & Key Verified References | Concrete Engineering Transfer to SHARK |
|---|---|---|
| **Output-Domain Integrity & Limited-Translation Control (Mech. C)** | Aerospace `ARAIM` / `KF-RAIM` / `DIA` & Innovation Projection (**Nam, Min, Kim & Lee 2026**, *NAVIGATION* 73(1):e769; **Joerger & Pervan 2013, 2016**; **Blanch et al. 2015**; **Teunissen 2018**); **Baranchik (1970)**; **Efron & Morris (1971, 1972)** limited-translation shrinkage; **Vickers & Elkin (2006)** Net Benefit (`MAAST`, `RTKLIB`, `PX4 EKF2`). | Rate certainty (`sigma_dir`) misses integrated angle uncertainty `sigma_Delta = sqrt(C^T P_bb C)` and unknown entry offset `e_0`. Under `e_before ~ N(Delta_hat, sigma_tot^2)`, full pull `Delta = Delta_hat` incurs harm odds `P_harm = Phi(-|Delta_hat| / (2 * sigma_tot))` (`42.1%` for a `1 deg` pull at `sigma_0 = 2.5 deg`). Replace rate-domain floors and hard `+-6 deg` ceilings with an **Output-Domain Integrated-Displacement Protection Level** + limited-translation / soft-threshold ramp. |
| **Directional Forgetting & Observability Gating (Mech. E)** | Robotics `OC-EKF` / `FEJ` (**Huang, Mourikis & Roumeliotis 2008, 2010**, `OpenVINS`), **Cao & Schwartz (2000)** directional forgetting, borehole `MWD MSA` (**Brooks et al. 1998**), **Julier & Uhlmann (1997)** Covariance Intersection. | Cap precision and inject bounded directional process noise `Q_b` strictly along excited gravity axis `g` while re-inflating orthogonal `P_perp = I - g g^T` via Ornstein-Uhlenbeck decay and gating query projection by `obs_proj = 1 - (g^T P g) / sigma_0^2` - preventing `tr(A_obs) -> 94,137` orthogonal collapse without erasing standing memory. |
| **Sway-Tilt Partial Regression & Double-Talk Detection (Mech. D)** | Econometric `FWL` & `VIF` (**Frisch & Waugh 1933**; **Lovell 1963**), biomedical `ANC` (**Widrow et al. 1975**; **Lee et al. 2022**), acoustic `GSC` & `DTD` (**Griffiths & Jim 1982**; **Benesty, Morgan & Cho 2000**), aerospace parity `FDI` (**Chow & Willsky 1984**). | Partialing tilt out of yaw is `FWL`, where `1 / ratio` is `VIF`. When `VIF -> inf`, direct subtraction (`steer`) suffers Widrow target-signal cancellation. Pair adaptive witness selection with **Benesty double-talk detection (`DTD`)** to inflate observation variance or drop contaminated blocks upstream of the KF rather than subtracting sway. |
| **Robust Trailing Reweighting & Two-Tier Selective Memory (Mechs. A & B)** | Robust Kalman smoothing / SLAM `GNC` (**Rauch, Tung & Striebel 1965**; **Aravkin et al. 2017**; **Yang et al. 2020**; **Chen & Liu 1993** `AO`/`LS`; `GTSAM`, `Kimera-RPGO`); VIO keyframe culling & D-optimal coresets (**Leutenegger et al. 2015** `OKVIS`; **Pukelsheim 2006**; **Campbell & Broderick 2019**). | Fixed-weight RTS cannot alter `t = now` (linear time-reversal theorem), whereas non-quadratic trailing IRLS (`AO` via `R_k` vs `LS` via directional `Q_k`) scrubs poisoned early locks causally. A compact **two-tier posture-indexed Lego buffer** (`10` recent + `10-14` angularly diverse backbone, fenced by `cusumEpoch`) prevents long single-posture sits from evicting orthogonal history. |
| **Wall Type B (Hardware / Firmware Boundary)** | Post-VQF observability identity established across [05_POST_RESEARCH_SILENT_OBSERVER_AND_STATIC_MATH_AUDIT.md](05_POST_RESEARCH_SILENT_OBSERVER_AND_STATIC_MATH_AUDIT.md) and Dec 16 audits. | An internal VQF rest-lock (`+b -> 0`) and an opposing slow turn (`+b` + `-b`) produce an **exact `0.000000 deg` algebraic identity** in post-VQF quaternions, as does a steady `w || g` chair swivel. Pure post-VQF server software cannot break Wall Type B; exposing **VQF rest-lock / bias-update events** (and optionally **`T_die`** or differential `BMM350`) from tracker firmware is the clean hardware path. |

---

## 5. Independent Dec 16 Forensic Audit (Unraveling BOTH Scoreboards)

Before writing a single line of Kotlin, an independent fresh-session forensic audit cross-examined ChatGPT's 23-recording archive, Gemini's 23-recording Orig-Ref-Zero archive, and the live `SlimeVR-Server alpha/v2 @ c9c2a4aef` source code. Four decisive root causes emerged that unraveled both teams' scoreboards and dictated the unified in-place architecture.

### 5.1 `Angle + rate` `useCalDebias` Policy Mismatch (`93.9%` of Normal Win)

Auditing the `Angle + rate` prototype (`blend_lean_prior_slew45`), Method B's joint-phase/gauge/residual pipeline, and the `23`-recording evaluation protocol directly against the saved `120,183` directly supported seconds (`valid & obs_yaw & sigma_yaw <= 6.0 deg`) decomposed `Angle + rate`'s `3.347 -> 2.626 deg` headline gain by reset segment:

| Slice of `120,183` Directly Supported Seconds | Count (s) | Ordinary SHARK | Guarded FIFO | `Angle + rate` | Delta vs Ordinary |
|---|---:|---:|---:|---:|---:|
| **`rc == 0`** (shipping SHARK `useCalDebias = false`, apples-to-apples) | `41,092` | `3.071 deg` | `2.986 deg` | `2.942 deg` | `-0.129 deg` (`-0.043` vs FIFO) |
| **`rc == 0`, active locked motion** (`hold == 0 & sg == 1`) | `20,989` | `1.729 deg` | - | `1.677 deg` | **`-0.052 deg`** |
| **`rc >= 1`** (shipping SHARK `useCalDebias = true` vs un-debiased `B` / `ref`) | `79,091` | `3.491 deg` | `3.313 deg` | `2.462 deg` | **`-1.029 deg` (`93.9%` of total gain)** |
| **`rc >= 1`, post-reset drift only** (`err - err@rst+2`) | `79,091` | **`2.686 deg`** | - | **`2.932 deg`** | **`+0.246 deg` WORSE** |

Two headline cases verified directly on the raw traces prove the exact mechanism:
- **`025130 HIP @ 469 s`** (`rc = 2`, reset at `278 s`, `svf = 351`, `hold = 0`, `sg = 1`): `ref_v4_3` already sat at **`+7.86 deg`** at `rst + 2 s` (`280 s`, static human reset/stance offset). True gyro drift from `280 -> 469 s` was **`-1.03 deg`**; shipping SHARK (with `useCalDebias = true`, respecting the user's reset stance) applied **`-1.68 deg`** (within `0.65 deg` of true post-reset drift). Method B omitted `calEdgeYaw`, saw the un-debiased `-7.47 deg` static reset offset, and pushed `+5.89 deg` against it (near its `6 deg` cap).
- **`004611 WAIST @ 2097 s`** (`rc = 5`, reset at `1684 s`, `svf = 393`, `hold = 0`, `sg = 1`): `ref_v4_3` already sat at **`+5.94 deg`** at `1686 s`. True post-reset drift was **`-2.88 deg`**; shipping SHARK applied **`-3.13 deg`** (within `0.25 deg`). Method B slammed `+5.99 deg` against the static reset offset (creating the apparent `-6.18 -> -0.20 deg` win in Section 3.3).

**Architectural Verdict:** This audit decisively **rejected** building a 4-class parallel sidecar (`D` emitted beside ordinary SHARK `S`). Overriding `useCalDebias` conflicts with SHARK's verified post-reset stance contract ([LESSONS_LEARNED.md](../../../LESSONS_LEARNED.md) Sec 16.3) and degrades true post-reset drift tracking by `+0.246 deg`. Method B's real physical asset - its 15-min rolling joint-acceleration phase-slope **rate** - belongs inside SHARK's own drift observer behind a single `applied[]` actuator.

### 5.2 Shipping `SeatedLyingDriftEstimator.kt` Self-Handicaps (`c9c2a4aef`)

Direct inspection of `SlimeVR-Server @ c9c2a4aef` (`BackgroundBody.kt` uses pure 7-slot heading + zero-mean Brownian random walk `ACTIVE_VAR = 0.70^2`, `IDLE_VAR = 1.50^2 deg^2/s`, with zero drift-rate state) exposed why shipping `SeatedLyingDriftEstimator.kt` scored `-82` net seconds (`4.3412` vs `C0 4.3395 deg`) despite already owning 3D PCB RLS + `blk5` + STFT infrastructure:

1. **Hardcoded `DB_FLOOR_DPM = 0.60` Quadratic James-Stein Rate Killer (`SeatedLyingDriftEstimator.kt:523-545`):** `evalShrinkageLocked` computes `dbEff = max(0.60, 1.20 * sqrt(varPost))` and `rShrunk = rRaw * (1 - (dbEff / |rRaw|)^2)`. Even in the asymptotic limit `N = infinity` (`varPost = 0`), a steady `-0.72 dpm` quiet sit like `031027 HIP` retains at most `1 - (0.60 / 0.72)^2 = 0.3056` (**`>= 69.4%` permanently destroyed**). Combined with hardcoded `SIGMA_BLK_DPM = 2.5`, ridge prior, and `TAU_FORGET_S = 3600 s`, **`87-100%`** of a steady `-0.72 dpm` sit is crushed to zero even after `110` clean `blk5` blocks.
2. **Whole-Body `inSeat` Application Lockout (`HeadingActuator.kt:659-671`, `SeatedLyingDriftEstimator.kt:1251`):** Delivery is locked exclusively to whole-body seated/lying posture, outputting `0.000 deg` during upright HOLD, kneeling, or slouched-upright sits.
3. **Whole-Body `hipDynamicOk` Learning Gate (`SeatedLyingDriftEstimator.kt`):** Gates `blk5` admission across all 9 slots on whole-body pelvis stillness, preventing quiet legs or torso trackers from learning independently when another segment moves.

### 5.3 Shipping `Svf4FastObserver.kt` & `HeadingActuator.kt` Choke Points

Three localized legacy choke points were identified in the fast causal heading loop:
1. **`WAIST (slot 1)` Omitted from Torso Knee (`Svf4FastObserver.kt:62-76`):** `nodeGain()` defines `val torso = slot == 0 || slot == CHEST`, silently excluding `WAIST (slot 1)` from the `[135, 180]` / `1.45x` torso observability knee.
2. **Retired `TinyOri`-Era Deadzone in `HeadingActuator.fastTarget()` (`L78-90`):** Retained a `[3.2..13.5 deg]` deadzone (`<= 3.2 deg -> 0.0`, `5.0 -> 1.23`, `6.0 -> 2.70`, `7.7..13.5 -> |obs| - 1.2 deg`) plus harsh `unwind` gating, leaving already-observed errors undelivered right before entering kneels (e.g., `023041 HIP @ 2286 s`).
3. **Hard `energy` & `meanR` Cliffs (`Svf4FastObserver.kt`):** Aborting all 7 slots whenever `energy !in 0.20..1.25 m/s^2` or `out.meanR < 0.85` discarded gentle-motion updates across every body segment at once.

### 5.4 Reference `obs_yaw` Distortion & Why `Equalize @ t=0` Is the Primary Physical Microscope

Comparing both teams' evaluation masks exposed complementary blind spots:
- **ChatGPT's `strong` mask (`obs_yaw & sigma_yaw <= 6 deg`, `120,183 s`):** **`97.25%`** of surviving seconds are moving (`only 3,304 / 55,269 = 6.0%` of quiet seconds survive). Optimizing on `strong` in Normal mode overwhelmingly rewards moving overrides (like the `rc >= 1` `useCalDebias` discrepancy) while hiding long quiet sits (`031027 HIP`, `032604 L_TH`, `065729`).
- **Gemini's all-valid mask (`286,150 s`):** **`~91%`** of counted wins and losses fall on `obs_yaw == False` (`165,967` weaker seconds: `80,601` bracketed between strong observations inside a valid reset span + `85,366` unbracketed), mixing legitimate bracketed sits (`031027`) with unverifiable open tails (`065729 t > 1071 s`, `ref_sigma_yaw1 = 19..49 deg`; `032604 t > 4741 s`, `21..28 deg`).
- **`Equalize @ t=0` as Primary Microscope:** Quiet `blk5` rate is algebraically invariant to body proportions and constant mounting, whereas motion phase-slope (`OTPE` lever bounds + HMD neck pivot), motion heading, `useCalDebias` resets, and inherited entry-offset harm (`e_0`) all suffer startup/calibration leakage in Normal mode. Primary physics development and A/B comparisons therefore belong in **`Equalize @ t=0`** (`RefSeededReplayRunner`, canonical `ref_v4_3` proportions + reference mounting from `t = 0`), reporting both `DirSup` (`obs_yaw & sigma <= 6 deg`) and `AllValid` (with bracketed vs open-tail awareness), while reserving `Normal` strictly for deployment sanity checks.

---

## 6. Live Kotlin In-Place `alpha/v2` Prototype (Iteration 1) & Open Iteration-2 Fixes

### 6.1 Isolated 4-File Kotlin Architecture

To test the unified single-actuator design inside the real live engine (zero Python proxies, zero production repo edits), an isolated clone of `SlimeVR-Server alpha/v2 @ c9c2a4aef` was modified across strictly **4 Kotlin files** (`0` new dependencies, pure ASCII, Android API 26 clean, **`0` `Ref$*` boxes**, max method bytecode **`2,293 B << 8,000 B`**, compiled to one parameterized JAR `26,489,619 B`, SHA-256 `516ac29825b001716a9fdc8256b109eb6e63de70a341c79303c45ce1a334b6a6`):

1. **`Svf4FastObserver.kt`** (`773 -> 798 L`, `-Dprobe.u_unclog`): Adds `WAIST (slot 1)` to `nodeGain()` torso knee (`slot in 0..2`), softens `energy` lower bound (`0.20 -> 0.10 m/s^2` with smooth confidence scaling), and replaces global `meanR < 0.85` aborts with per-edge weighting.
2. **`UnifiedMotionDriftRate.kt`** (`NEW`, `1,036 L`, `-Dprobe.u_motion_rate`, `-Dprobe.u_motion_w`): Causal `125 -> 25 Hz` operator-commuting filter + `5 s` pooled shared-joint horizontal phase blocks over rolling `10-15 min` history reusing `OnlineTrackerPositionEstimator` lever arms `u_hat` and reset gauge (continuous across pure yaw resets, segmented at non-yaw resets). Solves `phase_ij(t) ~ c_ij - X_i*b_i + X_j*b_j` via `21x21` ridge Cholesky every `15-30 s` and emits **rate + variance only** `(g_now * b_motion, var_motion)` into `SeatedLyingDriftEstimator` (never an angle override, preserving `useCalDebias` 100%).
3. **`SeatedLyingDriftEstimator.kt`** (`1,608 -> 2,330 L`, `-Dprobe.u_quiet`, `-Dprobe.u_qb`, `-Dprobe.u_cusum_k`): Decouples `blk5` admission per tracker (removing whole-body `hipDynamicOk`); adds **upstream sway/tilt witness + `15 s` solo-vs-peer double-talk protection** (inflating `sigma_blk` or dropping contaminated blocks upstream of the KF, never subtracting sway); replaces hardcoded `SIGMA_BLK_DPM = 2.5` + `TAU_FORGET_S = 3600 s` + `DB_FLOOR_DPM = 0.60` with empirical within-block noise, **bounded directional process noise `Q_b`**, orthogonal variance inflation on `> 35 deg` tilts, **3D vector CUSUM fencing (`cusumEpoch`)**, compact **posture-indexed Lego memory** (`10` recent + `10` angularly diverse nodes per slot) + `obs_proj`, raises `STFT_CONST_BIAS_MAX_DPM` (`10 -> 15 dpm`), and fuses Block 3 motion rate conservatively via variance/CI fusion when fresh `blk5` blocks are absent (overridden by `>= 2` fresh quiet blocks).
4. **`HeadingActuator.kt`** (`1,472 -> 1,818 L`, `-Dprobe.u_unclog`, `-Dprobe.u_prot_k`, `-Dprobe.u_shrink`, `-Dprobe.u_hold_all`): Softens `fastTarget()` `[3.2..13.5 deg]` deadzone when `u_unclog = true`; applies per-tracker drift during **any per-tracker HOLD** (upright, kneeling, or seated) through the **single** `applied[]` trajectory with bumpless absorption on motion resume (keeping `online[]` decoupled from `BgRef`); and replaces both the `0.60 dpm` floor and fixed `+-6 deg` ceiling with the **Output-Domain Protection Level** (`Delta_raw` vs `prot = u_prot_k * hypot(sigma_entry, sigma_rate_integ)`, abstaining for `|Delta_raw| <= prot`, then soft-thresholding or Efron-Morris `js` ramping at `<= 0.15 deg/s` under a generous `35 deg` safety rail).

All `10` runtime flags: `probe.u_mode`, `probe.u_unclog`, `probe.u_quiet`, `probe.u_motion_rate`, `probe.u_motion_w`, `probe.u_prot_k`, `probe.u_shrink`, `probe.u_qb`, `probe.u_cusum_k`, `probe.u_hold_all`.

### 6.2 Iteration-1 Five-Flagship Verification Scorecard (`122/122` Replays, `0` NaN)

Swept in `5m 20s` across Windows (`14` JVMs) + DGX Spark (`18` JVMs) on the `5` flagship recordings (`023041, 031027, 032604, 120851, 004611`, all `7` body joints `HIP..R_SH`). **`V0_Parity`** (`-Dprobe.u_mode=off`) matched shipping `Baseline` (`alpha/v2 @ c9c2a4aef`) to **`0.000000 deg`** in both `Eq0` and `Normal`.

| Variant | Key Flags (`u_mode=on`) | `Eq0` DirSup Mean (`dBase`) | `Eq0` P95 | `Eq0` DirSup W/L (`>= 1 deg` s) | `Eq0` AllValid (`dBase`) | `Norm` DirSup Mean (`dBase`) | `Norm` AllValid (`dBase`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Baseline`** | shipping `alpha/v2 @ c9c2a4aef` | `2.222 (+0.000)` | `6.93` | `0 / 0` | `4.553 (+0.000)` | `3.982 (+0.000)` | `5.636 (+0.000)` |
| **`V0_Parity`** | `u_mode=off` (`023041` check) | `0.000000 diff` | - | `0 / 0` | `0.000000 diff` | `0.000000 diff` | `0.000000 diff` |
| **`Stock`** | `--shark-off` | `8.272 (+6.050)` | `24.61` | `1,756 / 15,863` | `8.712 (+4.159)` | `10.666 (+6.683)` | `10.552 (+4.916)` |
| **`V1_UnclogOnly`** | `unclog=T, quiet=F, mot=F` | `2.057 (-0.166)` | `6.50` | `2,654 / 1,311` | `4.498 (-0.056)` | `3.726 (-0.257)` | `5.506 (-0.130)` |
| **`V2_Quiet_ProtMed`** | `unclog=F, quiet=T, mot=F, k=1.0` | `2.189 (-0.033)` | `6.77` | **`200 / 11`** | `4.408 (-0.145)` | `3.950 (-0.033)` | `5.518 (-0.118)` |
| **`V3_Motion_ProtMed`** | `unclog=F, quiet=T, mot=T, k=1.0` | **`2.186 (-0.037)`** | **`6.76`** | **`219 / 39`** | **`4.372 (-0.182)`** | **`3.950 (-0.033)`** | **`5.515 (-0.121)`** |
| **`V4_Full_ProtLoose`** | `unclog=T, quiet=T, mot=T, k=0.5` | **`2.000 (-0.222)`** | **`6.20`** | **`2,996 / 1,384`** | **`4.085 (-0.468)`** | **`3.682 (-0.300)`** | **`5.188 (-0.448)`** |
| **`V5_Full_ProtMed`** | `unclog=T, quiet=T, mot=T, k=1.0` | `2.024 (-0.198)` | `6.29` | `2,866 / 1,322` | `4.307 (-0.246)` | `3.698 (-0.285)` | `5.386 (-0.250)` |
| **`V6_Full_ProtHigh`** | `unclog=T, quiet=T, mot=T, k=1.5` | `2.037 (-0.185)` | `6.39` | `2,792 / 1,322` | `4.391 (-0.163)` | `3.705 (-0.277)` | `5.432 (-0.204)` |
| **`V7_Full_ProtStrict`** | `unclog=T, quiet=T, mot=T, k=2.0` | `2.040 (-0.183)` | `6.39` | `2,792 / 1,349` | `4.415 (-0.138)` | `3.708 (-0.275)` | `5.455 (-0.181)` |
| **`V8_Full_JS_Med`** | `unclog=T, quiet=T, mot=T, k=1.2, js` | `2.023 (-0.199)` | `6.33` | `2,872 / 1,322` | `4.326 (-0.227)` | `3.697 (-0.285)` | `5.388 (-0.248)` |
| **`V9_Full_FastForget`** | `V5 + qb=2.0, cusum_k=0.65` | `2.027 (-0.195)` | `6.29` | `2,847 / 1,322` | `4.322 (-0.231)` | `3.700 (-0.283)` | `5.401 (-0.235)` |
| **`V10_Full_SeatOnly`** | `V5 + hold_all=false` | `2.030 (-0.192)` | `6.36` | `2,828 / 1,349` | `4.357 (-0.196)` | `3.702 (-0.281)` | `5.424 (-0.212)` |

**Episode Wins & Exact Setback Attribution (`Eq0`):**
- **Clean Drift Observer Alone (`V3_Motion_ProtMed`):** Strictly improved baseline on every aggregate metric with **zero moments `>= 2.0 deg` worse than baseline anywhere across all 5 recordings** (worst single second: `+1.91 deg` on `032604 L_SH @ 398 s`, `+1.49 deg` on `031027 L_TH @ 2876 s`, `+1.42 deg` on `031027 CHEST @ 2834 s`; worst slot DirSup mean delta `+0.064 deg`). All-HOLD (`V5`) beat Seated-Only (`V10`) on every metric with identical max setback.
- **Flagship Visual Wins (`V4`):** `032604 CHEST` (`AllValid -2.961 deg`, `DirSup -0.657 deg`, holding `CHEST` near `0..2 deg` across two `+10 deg` sits); `031027 HIP @ 2834 s` verified exit **`-23.99 -> -14.81 deg`** (`+9.18 deg` recovered on `V4`, `-19.56 deg` on `V5`); `031027 L_TH` (`-1.937 deg`) & `R_SH` (`-1.563 deg`); `023041 HIP` (`+4.79 / +7.87 / +3.71 / +6.51 -> +3.10 / +5.26 / +1.48 / +4.08 deg` at `2122 / 2207 / 2286 / 2407 s`), `023041 WAIST` (`DirSup -1.244 deg`), `023041 R_SH` flat across same-tilt sign flip, and `023041 R_TH @ 2463 s` clean (`+3.51 -> +2.91 deg`); `004611 WAIST/R_TH` `20-40 s` faster post-reset recovery and `L_TH` (`DirSup -0.812` / `AllValid -1.375 deg`); `032604 L_TH` fidget trap `[2930..3777 s]` had **`0` wrong-way runaway** (`5.35 -> 5.35 deg` on all variants).
- **Honest Setback Attribution (`100%` Traced to `V1_UnclogOnly`):** Every localized `3-5 deg` setback in `V4` reproduced identically in `V1_UnclogOnly`: `031027 L_SH @ 413-414 s` (`0.07/-0.01 -> 5.06/4.52 deg`, `130` DirSup s `>= 2 deg`, slot mean `+0.691 deg`), `031027 L_TH @ 410-414 s` (`1.09/1.51 -> 5.10/4.93 deg`), `032604 HIP @ 4242 s` (`0.00 -> 3.09/3.21 deg`), `120851 R_TH` (`AllValid +1.751`, `V1 = +1.756 deg`) & `R_SH` (`DirSup +0.499 deg`), plus Normal-only `023041 WAIST @ 1189 s` (`+4.7 deg`, sitting directly inside the `1150..1210 s` post-R1 `CAL_WINDOW_MAX_S` window). Meanwhile, `031027 CHEST @ 2838 s` stayed slightly worse (`+23.37 -> +25.26 V4` / `+24.30 V5`) instead of rescuing like Risk Lab Balanced.

### 6.3 Two Exact Open Iteration-2 Fixes (Before Any Production Promotion)

Iteration-1 telemetry isolated the exact two fixes needed in Iteration 2 (followed by a full `43/43` continuous `Eq0` + `Normal` validation gate and independent `Model: "pro"` PR review before touching production `SlimeVR-Server alpha/v2 @ c9c2a4aef`):

1. **Fix 1 - Ballistic (`T`) vs Diffusive (`sqrt(T)`) Integral Protection Uncertainty & Reversal Unwinding (`HeadingActuator.kt`):**
   - Iteration 1 integrated `sigma_rate_integ = sqrt(C_vec^T P_bb C_vec)` linearly (`~ T * sigma_b ~ 12.5 deg` over `25 min`) as if steady-state filter uncertainty `P_ss` remained 100% time-coherent even while `110` fresh `blk5` blocks continuously corroborated `-0.72 dpm`. That over-conservative linear wall choked `031027 HIP` at `k >= 1.0` (`-19.56` / `-24 deg` on `V5..V7`) and blocked `031027 CHEST`.
   - Physically, an actively updated filter with process noise `Q_b` and observation noise `R` has finite correlation time `tau_c ~ sqrt(R / Q_b)`: corroborated in-place integral variance grows **diffusively** (`~ 2 * tau_c * P_ss * T`, i.e., `sigma ~ sqrt(T)`), whereas **open-loop coasting** (zero fresh blocks) grows **ballistically** (`sigma ~ T_coast * sigma_b`). Splitting corroborated diffusive vs coasting ballistic uncertainty - and allowing clean reversal unwinding so an early `800..1200 s` opposite-sign offset on `031027 CHEST` releases after the post-`1200 s` reversal - enables `V3`-class drift observers (`unclog = false`, zero `V1` setbacks) to recover `15-18 deg` on `031027 HIP` and rescue `031027 CHEST` at strict `k = 1.0..1.5`.
2. **Fix 2 - Decompose `V1_UnclogOnly` & Audit Kotlin Motion-Rate SNR:**
   - Separate `V1_UnclogOnly`'s three bundled changes into individual ablations: (a) `WAIST (slot 1)` parity in `Svf4FastObserver.nodeGain()` + a post-`CAL_WINDOW_MAX_S` guard, vs (b) aggressive `energy = 0.10` / soft-`meanR` relaxation, vs (c) `fastTarget()` deadzone removal - isolating the clean `023041`/`004611` gains from the `031027 L_SH @ 414 s` and `120851 R_TH` false pulls.
   - Audit `UnifiedMotionDriftRate.kt` against Python Method B (`OTPE` `u_hat` reuse and phase-block weighting) to check whether additional motion-rate SNR on `023041` kneels (`V3` vs `V2` gained `~0.4-0.8 deg` at `k = 1.0`) remains recoverable.

---

## 7. Related Permanent Documentation

- [Gemini Research Archive Index](README.md) & [ChatGPT Research Archive Index](../ChatGPT/README.md)
- [05_POST_RESEARCH_SILENT_OBSERVER_AND_STATIC_MATH_AUDIT.md](05_POST_RESEARCH_SILENT_OBSERVER_AND_STATIC_MATH_AUDIT.md) - Silent Observer closed-loop `NO-GO` audit, Wall Type B `0.000000 deg` identity, and shipping `SeatedLyingDriftEstimator` `76.0%-93.5%` steady high-drift proof.
- [06_IMMEDIATE_IMPROVEMENTS_A1_A4_AUDIT.md](06_IMMEDIATE_IMPROVEMENTS_A1_A4_AUDIT.md) - Track A1 `NO-GO` & Track A2 + A3 shipped patch (`c9c2a4aef`).
- [Engineering Review Checklist](../../../engineering_review/CHECKLIST.md) & [Signal Debug Protocol](../../../engineering_review/SIGNAL_DEBUG_PROTOCOL.md).
