# Zero-Latency Lock-On, Jitter-Free Unlock, and Posture-Aware Lying Intelligence for `LivePoseDisagreementGuard` (`d43de082`)

**Final Architectural Verdict:** Replace the `d43de082` algebraic `3 Hz SVF4` + un-hysteretic `w = 1/(1 + S_eff/Phi)^2` + unconditioned `solveRBody` guard with **`M5` (`M5_phase2_posture_hybrid`: Posture-Conditioned Schmitt-Dwell-CUSUM + Dead-Blend `C^2` Entry + Outward-Clamped `Crit2` `S^3` Unlock)** (`~17.5 us/tick` estimated Kotlin API 26, zero per-tick allocations). Across all 6 high-rate target recordings (`065729`, `231106`, `025130`, `105837`, `102938`, `031027`), `M5` satisfies all 4 Hard Engineering Laws, preserves **100.00% bit-exact pass-through (`0.00 ms` lag)** across all 16 clean windows, cuts acute poke median latency by **3.0x (`126.4 -> 42.5 ms`)**, raises acute P95 rejection to **`66.59%` (#1 overall)**, eliminates **100% of `065729` lying and `231106` prone false locks (`23.45 s` / `33.42 s` -> `0.00 s`)**, removes the `21.47-28.64 deg/f` shin IK snaps and `40.1 deg` pre-reset chest collapse, and releases a `+55 deg` motionless squish with **`0.47 deg/f` peak step, `0.14 deg/f^2` jerk2, and `0.00 deg` overshoot/end-error** (where `M0` fails stuck at `10.34 deg`).

### Primary Visual Proof & Research Artifacts
- **4-Panel Grand Bake-Off Diagnostic Chart:** `grand_bakeoff_comparison.png`
- **Side-by-Side 3D Slow-Motion Comparison (`M0` vs `M5`, `20 fps`, `0.25x-0.29x`):** `smooth_guard_slowmo_3d.gif`
- **Pillar Source Reports & Benchmarks:**
  - Pillar 0 Prior Audit: `BLIND_SPOTS_AND_PRIOR_VERDICTS.md`
  - Pillar 0 Nikki Dissection Playbook: `NIKKI_DISSECTION_PATTERNS.md`
  - Pillar 1 Literature Synthesis: `LITERATURE_SYNTHESIS.md`
  - Pillar 2 Root-Cause Forensics: `FORENSICS_REPORT.md`
  - Pillar 3 Bake-Off Report & Raw JSON: `FINAL_BAKEOFF_REPORT.md` | `final_bakeoff_results.json`
  - Winning Implementation Modules: `phase2_primitives.py` | `arch_m5_posture_hybrid.py` | `arch_m6_adaptive_drift.py`
  - Target Baseline Code: [LivePoseDisagreementGuard.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/LivePoseDisagreementGuard.kt)

---

## 1. Executive Summary & Cross-Disciplinary Diagnosis

What appeared in VR testing as three separate usability defects in [LivePoseDisagreementGuard.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/LivePoseDisagreementGuard.kt) (`d43de082`) turns out to be a classic multi-discipline **switched observer and fault-reconfiguration problem**. Mapping each symptom to established literature reveals exact structural solutions:

| Cross-Disciplinary Field | Formal Mechanism & Primary Citations | Exact Role in Upgraded Guard (`M5`) |
|---|---|---|
| **Control Theory** | **Conditioning Technique & Bumpless Transfer** (Hanus, Kinnaert, & Henrotte 1987; Astrom & Wittenmark 1984/1997; Kothare et al. 1994; Zaccarian & Teel 2011) | Keeps standby fallback `R_anc` conditioned on clean pre-poke pose via `75 ms` gated local-parent ring and remaps active error smoothly across `reset_counter` jumps (`0.00 deg` extra reset snap). |
| **Hybrid Systems** | **Dwell-Time & Average Dwell-Time Hysteresis Switching** (Morse 1996; Hespanha & Morse 1999; Liberzon 2003; Goebel, Sanfelice, & Teel 2012) | Replaces zero-hysteresis continuous `w(t)` blending with asymmetric Schmitt thresholds (`E_on` vs `E_off = 0.32`) and timers (`tau_dwell_L = 0.16 s`, `tau_dwell_U = 0.05 s`, `tau_clear = 0.12 s`), mathematically excluding Zeno chatter. |
| **Aerospace FDIR** | **Analytic Redundancy & Page CUSUM** (Willsky 1976; Chow & Willsky 1984; Wald 1945; Page 1954) | Combines parity-space acceleration/sphere residuals with leaky CUSUM (`tau_cusum = 0.060 s`, `C_thresh = 0.0080`) + fast `14 Hz` 1st-derivative HPF velocity trigger for `15-43 ms` impulse detection without 1-tick noise trips. |
| **AAA Game Animation & Neuroscience** | **Minimum-Jerk Quintic, Bollo Inertialization, Holden `Crit2` Offset-Decay & `Dead Blending`** (Flash & Hogan 1985; Bollo GDC 2018; Holden 2020, 2023) | Uses `Dead Blending` (`C^2` quintic `Slerp` + decaying momentum) on entry (`0.00 deg` overshoot) and Markovian outward-clamped `Crit2` (`zeta = 1`) offset-decay on unlock (`0.47 deg/f`, `0.00 ms` lag once settled). |
| **Robotics & Biomechanics** | **Geometric `SO(3)` Tracking, Impedance Release, & Posture-Regime Conditioning** (Mahony et al. 2008; Lee-Leok-McClamroch 2010; Sola et al. 2018; Hogan 1985; Caccavale et al. 1999; Roetenberg 2009; Bledt 2018; Hartley 2020) | Uses singularity-free quaternion `atan2` `Log`/`Exp`, multi-segment shin/pelvis/HMD `p_lying` conditioning to relax torso/spine priors on bed/floor, and decoupled continuous IK fallback without branch discontinuities. |

### Direct Answers to Nikki's Three Live Complaints

1. **Complaint #1: "`150-250 ms` late entry on fast pokes (`60-656 ms` measured) allowing big pre-lock jumps."**
   - *Why `d43de082` lagged:* Four multiplicative bottlenecks in `d43de082`: (a) double-critically-damped `SVF4_FC_HZ = 3.0 Hz` has true `-3 dB` cutoff **`1.305 Hz`** and **`212.2 ms`** DC group delay, crushing a `13.32 m/s^2` push by `5.7x` to `2.33 m/s^2`; (b) DCS deadzone `A_0 = 1.10, A_S = 0.55` requires `r_acc >= 1.260 m/s^2` just to reach `w < 0.85`; (c) `D2_B2` uses a `0.75 s` (`0.375 s` half-step) window so `z_d = 0.00` at trigger; and (d) IRLS star-graph L1 shrinkage (`regLam = 0.35`) attenuates `r_acc / max_edge_res` to `0.799-0.819`. Worse, while `w ~ 1.0` for `100+ ms`, `p_landed` (`tau_pos = 0.25 s`) follows the whipped limb outward.
   - *How `M5` fixes it:* Adds a `14 Hz` 1st-derivative rotational-velocity HPF (`r_fast_eff`, avoiding raw 2nd-derivative ZOH spikes) paired with `140 ms` peak-hold denominators, `g_kick` distal-shin attenuation, `65 ms` post-stale mute, Page CUSUM (`C_thresh = 0.0080`), and a `75 ms` gated clean-ring parent-relative anchor (`q_local_anchor`) + `Dead Blending` `C^2` entry. Acute poke median latency drops from **`126.4 ms` to `42.5 ms`** (`231106_Push_B1`: `98.0 -> 41.7 ms`, pre-jump `16.3 -> 6.6 deg`, P95 rejection **`59.1% -> 82.9%`**; `025130_LTH_Wig`: `154.7 -> 43.3 ms`; `025130_CH1_Poke`: `56.5 -> 6.1 ms`, P95 rejection **`51.9% -> 75.7%`**).

2. **Complaint #2: "Thigh-lift / 'sausage-roll' jitter (`5-25 Hz` chatter and violent snaps)."**
   - *Why `d43de082` chattered & snapped:* Variance-decomposition ablations proved two root causes: (a) raw unsmoothed `w(t)` with instant `0 ms` downward snaps (`min dw = -0.562`) vs `TAU_UP = 0.08 s` sawtooth multiplied across `ang(R_body, R_meas)` in `slerpMat3ToEst` accounts for **`97.8-100%`** of added `5-25 Hz` HF velocity RMS on `HIP`, `CHEST`, `L_TH`, and `R_TH`; and (b) binary threshold toggles inside `solveLegTwoBoneIk` (`wSh >= 0.35`, `use_sh_hint`, and `poleDot < -0.2`) jump `R_body[SH]` by `32.4-46.9 deg` (`R_est[SH]` **`21.47 deg/f`** on `231106 L_SH` and **`28.64 deg/f`** on `065729 R_SH`).
   - *How `M5` fixes it:* Eliminates continuous `w(t)` flutter via Schmitt-Dwell-CUSUM discrete latching, replaces all binary `solveLegTwoBoneIk` branches with continuous `_smoothstep`/`slerp` transitions, breaks `wChain^3` global ankle freezing, and performs unlock via Markovian outward-clamped `Crit2` (`1.73 deg/f` raw-level on `LTH_Wig` vs `15.39 deg/f` in `M0`; `2.93 deg/f` raw-level across `231106_Prone_All` vs `21.47 deg/f` in `M0`).

3. **Complaint #3: "Unnatural locking on hips/chest/thighs while lying (`065729`), `15-33 s` traps, and `40.1 deg` pre-reset chest fold."**
   - *Why `d43de082` locked while lying:* Across the `37.1 min` `065729` session, `d43de082` triggered **`44` locks `< 0.85`** (and `slotDamped` tails up to **`33.07 s`**). During chair sitting and propped side/hip lying (`stand_torso = 0.00`), natural spinal curl (`HP-WA = 24 deg`, `WA-CH = 42 deg`) violates `solveRBody`'s identity spine assumption (`R_HIP == R_WAIST == R_CHEST`, blindly copying `CHEST -> HIP` in `6T`), leaving `28-50 deg` latent `ang_body_deg` error. Any soft bed disturbance or TapDetection chest tap snaps `CHEST` **`40.1 deg / 21.7 cm`** toward the flat hips (`2081.5 s`), drives `pose_agree = exp(-(ang/11)^2) -> 0.000`, and traps `m_shock` at `TAU_MEM_C = 4.0 s`. Unprotected Wi-Fi stale recovery (`1182..1188 s`, `95-310 ms`) and `uEarly` (`6.85 cm`) lever shift further trigger `8-33 s` false leg locks.
   - *How `M5` fixes it:* Introduces shin/pelvis/HMD-aware `p_lying` conditioning (`stand_torso * (1 - p_lying)`, relaxed lying `a_0_eff`/`d_0_eff`/`z_cone`/`z_sp`, torso lying suppression, and `0.85 * p_lying * exp(-E_inst^2)` motionless memory clearance), `65 ms` post-stale mute + intermediate `SPH_EDGE_M` freshness checks (`E8, E10, E11, E12`), and bumpless `reset_counter` handling. Across all `1527.0 s` of `065729` lying/reclining, **`M5` locks for `0.00 s` (`0.000%`, `<= 3.19e-6 deg`)** - including `0.00 s` under `uEarly` drift and `0.00 deg` extra snap across `R1`/`R2`!

---

## 2. Forensic Root Causes of `d43de082` & Hard Laws / `NO-GO` Boundaries

Every forensic figure below was cross-verified in `FORENSICS_REPORT.md` with `0.000e+00` replay mismatch against `solver_core.py` and `<= 0.0125-0.0847 deg` parity against live `.slimebin` `imu_adj_rot` (`<= 0.0005 cm` torso FK match):

| Root-Cause Failure Mode | Verified Code Location (`LivePoseDisagreementGuard.kt`) | Verified Quantitative Evidence (`M0`) | Fixed Mechanism in `M5` |
|---|---|---|---|
| **Cascaded `SVF4` + `0.75 s D2_B2` + IRLS shrinkage delay** | [`stepSvf4`](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/LivePoseDisagreementGuard.kt#L1370-L1402), [`evalD2SphereEdges`](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/LivePoseDisagreementGuard.kt#L1781-L1862), [`solveStarNodeAccFault`](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/LivePoseDisagreementGuard.kt#L1477-L1531) | `f_3dB = 1.305 Hz`, `212.2 ms` delay; `60.2-154.7 ms` pokes (`Push_B1 98 ms`), `533.1 ms` `RTH_Wig` (`23.4 deg`), `656.3 ms` `CH2_Poke` | `14 Hz` 1st-deriv HPF `r_fast_eff` + `g_kick` + `140 ms` peak holds + Page CUSUM (`42.5 ms` med lat) |
| **Raw `w(t)` chatter x `ang(R_body, R_meas)`** | [`slerpMat3ToEst`](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/LivePoseDisagreementGuard.kt#L2424-L2438), `L2104` | `|dw|*ang` up to `6.61 deg/f`; causes **`97.8-100%`** of excess HF vel RMS on `HIP/CHEST/THIGHS`; `15.39 deg/f` on `LTH_Wig` | Schmitt-Dwell-CUSUM discrete latching + `DeadBlend` / `Crit2` `S^3` shaping (`1.73 deg/f`) |
| **Binary `solveLegTwoBoneIk` discontinuities** | [`solveLegTwoBoneIk`](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/LivePoseDisagreementGuard.kt#L2287-L2385) (`wSh >= 0.35`, `hpN > 0.03`, `poleDot < -0.2`) | **`21.47 deg/f`** (`231106 L_SH`, `34.25 deg` `R_body`) & **`28.64 deg/f`** (`065729 R_SH`, `41.49 deg` `R_body`, `185.7 deg/s` HF vel) | Continuous `slerp(R_est_0, R_sh_m, w_sh)` + smooth `_smoothstep` knee hint & pole (`2.40-3.45 deg/f` raw) |
| **`solveRBody` identity spine + `poseAgree=0` deadlock + `wChain^3`** | [`solveRBody`](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/LivePoseDisagreementGuard.kt#L2161-L2211), `L2086`, `L2115-L2136` | `28-50 deg` latent curl error (`HP-WA=24`, `WA-CH=42 deg`); `40.1 deg / 21.7 cm` collapse at `2081.5 s`; `TAU_MEM_C=4.0 s` + `slotDamped` `33.07 s` lock | Multi-segment `p_lying`, `0.85*p_lying*exp(-E_inst^2)` clear, decoupled `w_land`, `75 ms` local anchor |
| **Zero post-stale cooldown & missing `SPH_EDGE_M` check** | [`isFreshTracker`](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/LivePoseDisagreementGuard.kt#L756-L760), `L1813-L1816` | `114` `R_TH` stalls (`95-310 ms`) -> `15.13 s` lock (`1182..1197 s`); `WAIST` `1314 ms` stall corrupts `E8` | `65 ms` post-stale mute (`age <= 20 ms`) + `SPH_EDGE_M` (`E8->1`, `E10->2`, `E11->3`, `E12->4`) |
| **Pre-reset / reset jump & `6T` `CHEST->HIP` copy** | `L2209` (`curRmeas[CHEST] -> rBody[HIP]`), `onYawOrRecenterReset` | `38.74 deg/f` snap on `2171.80 s`; `39.11 deg` `6T_SideR1`; `15.92 deg` `6T_Push_B1` (`26.6%` rej) | `mode_6t` uses `HIP(0)` parent for `CHEST` + bumpless `rc` error remapping (`0.00 deg` extra snap) |

### Hard Engineering Laws & Confirmed `NO-GO` Dead-Ends (From Pillar 0)
- **Hard Law 1 (`0.000000 mm` bone stretch):** Emit pure `SO(3)` unit quaternions via `Bone.setRotationRaw()` only (never touch `Bone.offsetWorldY` or call `Bone.setRotation()` post-offset).
- **Hard Law 2 (`0.00 ms` normal pose lag):** Keep `Filtering = OFF` (`0%` prediction, `vrconfig.yml` untouched) and pass raw `R_meas` unmodified whenever clean/unlocked (`M5` verified `100.00%` exact pass-through).
- **Hard Law 3 (`0.000 m/s` self-feedback):** Guard sits strictly downstream of `OnlineStrapSelfID`, `AutoHeadingRecovery`, `HmdRecenterGuard`, and `PhysicsProportionsCalibrator`, and strictly upstream of `AnalyticalSmoothSpine` (`M2c`) and `LegTweaks`.
- **Hard Law 4 (`< 30 us/tick`, zero alloc, Android API 26):** No per-tick heap allocations, zero external dependencies or Java >8 APIs, zero edits to `Bone.kt`, `LegTweaks.kt`, `build.gradle.kts`, or `vrconfig.yml`.
- **Confirmed `NO-GO` Paths Never Re-Entered:** Live ROM cones (`15.27%` lounge FPs at `45/35/60`, `0%` small-squish catch at `66/51/87`), naive `12-15 Hz` 2nd-derivative `Crit2` (`30.94 m/s^2` ZOH clean explosion), `2-5 s` standalone XYZ (`54-132 cm` VQF drift), Huber/Tukey outlier weights, and reactive `c_sup` floor-contact spine switching.

---

## 3. Head-to-Head Bake-Off: Why `M5` Won Over All 7 Rivals

All 8 strictly causal architectures (`M0`, `M_UPG` from `exp_smooth_dcs_feel`, and `M1..M6` sharing the `phase2_primitives.py` frontend) were evaluated in `final_bakeoff_results.json` (`elapsed_s = 623.24 s`). Visual proof of the trace dynamics and 3D joint behavior is shown in `grand_bakeoff_comparison.png` and `smooth_guard_slowmo_3d.gif`.

### 3.1 Master 8-Architecture Scorecard

| Metric (Verified from `final_bakeoff_results.json`) | `M0` (`d43`) | `M_UPG` | `M1` (`Crit2`) | `M2` (`DeadB`) | `M3` (`Bollo`) | `M4` (`BumpOm`) | **`M5` (`Hybrid`)** | `M6` (`Adapt`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Law 1: Max FK Stretch (`mm`)** | `8.01e-10` | `5.55e-13` | `5.55e-13` | `5.55e-13` | `5.55e-13` | `5.55e-13` | **`5.55e-13`** | `5.55e-13` |
| **Law 2: Clean Lag Max (`ms`)** | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | **`0.0`** | `0.0` |
| **Law 2: Min Clean Pass-Through (`%`)** | `81.60%` | `99.97%` | `100.00%` | `100.00%` | `100.00%` | `100.00%` | **`100.00%`** | `100.00%` |
| **Law 3: Upstream Self-FB (`m/s`)** | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | **`0.000`** | `0.000` |
| **Law 4: Est Kotlin API 26 (`us/tick`)** | `14.5` | `16.5` | `16.5` | `16.0` | `16.0` | `16.5` | **`17.5`** | `19.5` |
| Clean Agg `<0.85%` / Worst Exc (`deg`) | `0.076 / 21.0` | `0.007 / 19.3` | `0.000 / 0.0` | `0.000 / 0.0` | `0.000 / 0.0` | `0.000 / 0.0` | **`0.000 / 0.0`** | `0.000 / 0.0` |
| `065729` Lying (`1527 s`, `s` / `max deg`) | `23.45s / 41.9d` | `9.68s / 30.5d` | `0.00s / 0.0d` | `0.00s / 0.0d` | `0.00s / 0.0d` | `0.00s / 0.0d` | **`0.00s / 0.0d`** | `0.00s / 0.0d` |
| `P1_SqRise162` (`162.4 s`, `s` / `deg`) | `1.36s / 20.2d` | `2.12s / 47.6d` | `0.00s / 0.0d` | `0.00s / 0.0d` | `0.00s / 0.0d` | `0.00s / 0.0d` | **`0.00s / 0.0d`** | `0.00s / 0.0d` |
| `uEarly(10..75 s)` `2165..2207 s` (`s` / `deg`) | `9.53s / 38.5d` | `3.95s / 44.6d` | `0.00s / 0.0d` | `0.00s / 0.0d` | `0.00s / 0.0d` | `0.00s / 0.0d` | **`0.00s / 0.0d`** | `0.00s / 0.0d` |
| `231106_Prone_All` Lock (`%`) / `L_SH` Step | `23.76% / 21.47` | `4.36% / 2.93` | `0.00% / 2.93` | `0.00% / 2.93` | `0.00% / 2.93` | `0.00% / 2.93` | **`0.00% / 2.93`** | `0.00% / 2.93` |
| `065729_FloorLie2a` `R_SH` Step (`deg/f`) | `26.47` | `3.45` | `3.45` | `3.45` | `3.45` | `3.45` | **`3.45`** | `3.45` |
| `102938_FloorLie` (`45.0 s`, `%` / `deg`) | `0.80% / 3.1d` | `2.77% / 18.0d` | `0.00% / 0.0d` | `0.00% / 0.0d` | `0.00% / 0.0d` | `0.00% / 0.0d` | **`0.00% / 0.0d`** | `0.00% / 0.0d` |
| `031027_StandHighKnees` (`%` / `max deg`) | `24.57% / 54.9d` | `9.24% / 66.1d` | `8.49% / 20.8d` | `8.16% / 27.3d` | `7.83% / 27.8d` | `9.62% / 46.8d` | **`8.41% / 27.3d`** | `5.97% / 19.4d` |
| Acute Poke Lat Med (`<0.85` / `15%`, `ms`) | `126.4 / 129.4` | `84.3 / 124.0` | `39.2 / 55.4` | `42.5 / 49.3` | `39.2 / 45.8` | `39.2 / 68.9` | **`42.5 / 49.3`** | `42.5 / 49.3` |
| Acute Poke Mean P95 Rejection (`%`) | `43.98%` | `58.10%` | `66.51%` | `66.29%` | `66.28%` | `64.52%` | **`66.59%`** | `66.59%` |
| Acute Poke Step Max / Jerk2 (`deg/f`, `/f^2`) | `15.39 / 15.43` | `2.02 / 2.12` | `2.02 / 2.17` | `2.02 / 2.02` | `4.36 / 3.87` | `6.12 / 6.12` | **`2.02 / 2.02`** | `2.02 / 2.02` |
| `+55d` Squish Step / Jerk2 / EndErr (`deg`) | `0.03 / 0.01 / 10.3d` | `0.05 / 0.02 / 0.0d` | `0.47 / 0.14 / 0.0d` | `0.99 / 0.30 / 0.0d` | `1.15 / 0.35 / 0.0d` | `1.66 / 0.70 / 0.0d` | **`0.47 / 0.14 / 0.0d`** | `0.50 / 0.21 / 0.0d` |
| `adv8_real` Gaze / `M2c` Spine Diff (`deg`) | `0.00 / 0.00` | `0.00 / 0.00` | `0.00 / 0.00` | `0.00 / 0.00` | `0.00 / 0.00` | `0.00 / 0.00` | **`0.00 / 0.00`** | `0.00 / 0.00` |

*Note:* All `+55 deg` squish overshoot values equal `0.0000 deg`; `M1..M6` reach `0.0000 deg` end error while `M0` fails to release (`10.3448 deg` end error). Clean worst excursions in `M1..M6` are quaternion-matrix roundtrip precision noise (`<= 3.62e-6 deg`).

### 3.2 Why `M5` Outperforms `M1..M4` and `M6` (Design Rationale)

1. **`M5` vs `M1` (`Crit2` Only) & `M2` (`Dead Blending` Only):**
   `M5` picks the exact mathematical winner for each transition boundary:
   - **On entry (`IDLE -> LOCKED`):** `M5` uses `M2`'s **`Dead Blending`** (`C^2` quintic `Slerp` onto decaying impact momentum `tau_dec = 10 ms`), cutting acute poke angular jerk2 down to **`2.02 deg/f^2`** (matching `M2` and beating `M1`'s `2.17 deg/f^2` on `Push_B1` because `Crit2` absorbs sudden impact velocity less gracefully than `Dead Blending`).
   - **On unlock (`LOCKED -> IDLE`):** `M5` uses `M1`'s Markovian **`Crit2`** (`S^3` offset-decay with outward `v_0` projection clamp), achieving **`0.47 deg/f` step / `0.14 deg/f^2` jerk2** on the `+55 deg` squish release - **`2.1x` smoother** than `M2 Dead Blending` (`0.99 deg/f` / `0.30 deg/f^2`)!
2. **`M5` vs `M3` (`Bollo Quintic`) & `M4` (`Bumpless Omega`):**
   - `M3` projects offsets onto a single scalar axis `u_ax`, leaving transverse `omega_perp` unsmoothed at transitions (`4.36 deg/f` step and `3.87 deg/f^2` jerk2 on `025130_CH1_Poke`, plus `1.15 deg/f` on Squish).
   - `M4` resets restoring gain `k_rest = 0` on mode flips and ramps velocity feedforward, lagging behind abrupt reversals (`6.12 deg/f` on `CH1_Poke`, `4.22 deg/f` on `LTH_Wig`, `5.90 deg/f` on `RTH_Wig`, `1.66 deg/f` on Squish, `4.85 s` unlock delay, and `46.8 deg` on `031027_StandHighKnees`).
3. **Honest `M5` vs `M6` (`Adaptive Drift Hybrid`) Tradeoff:**
   On long, drifted upright high-knee raises (`031027_StandHighKnees`, `127.0 s`), **`M6`** cuts total locking from **`8.41%` (`10.63 s`, `max = 27.25 deg`; `WAIST = 6.51%`, `p95 = 5.64 deg`)** down to **`5.97%` (`7.55 s`, `max = 19.40 deg`; `WAIST = 4.16%`, `p95 = 0.075 deg`)** via two additions: (a) a stateless `z_d_gate in [0.35, 1.0]` requiring accel/rotational corroboration (`corr_acc`, `corr_rot`), and (b) slow online parent-relative coupling `q_adapt` (`tau = 3.5 s`, `0.45` blend during upright slow locks). However, `q_adapt` introduces stateful posture-adaptation coupling and `+2 us/tick` overhead (`19.5` vs `17.5 us`). **`M5` is recommended as the clean, zero-drift-risk production core**, with `M6`'s stateless `z_d_gate` factor available as an optional 5-line drop-in if drifted `WAIST` raises require tighter gating without `q_adapt`.

### 3.3 Per-Event Pokes, All 9 Pinned `065729` Windows, `6T` Parity, & `231106_Prone` Breakdown

#### Upright Acute Pokes & Manual Waist Test (`pokes` in `final_bakeoff_results.json`)

| Event (`Node`, `raw_p95` / `raw_step`) | `M0` (`lat / rej / step / jk2`) | `M_UPG` (`lat / rej / step / jk2`) | `M3` (`step / jk2`) | `M4` (`step / jk2`) | **`M5` (`lat / rej / step / jk2`)** |
|---|---|---|---|---|---|
| `231106_Push_B1` (`CHEST`, `24.5d` / `3.12`) | `98ms / 59.1% / 5.31 / 3.27` | `50ms / 81.5% / 2.02 / 2.12` | `2.07 / 3.12` | `3.06 / 3.06` | **`42ms / 82.9% / 2.02 / 2.02`** |
| `231106_Push_B2` (`CHEST`, `34.5d` / `3.91`) | `60ms / 68.2% / 5.03 / 5.02` | `15ms / 69.4% / 2.02 / 2.12` | `2.02 / 2.41` | `4.92 / 4.91` | **`21ms / 69.9% / 2.02 / 2.02`** |
| `025130_RTH_Wig` (`R_TH`, `33.7d` / `1.69`) | `533ms / -15.1% / 1.63 / 0.92` | `119ms / 35.5% / 0.89 / 0.99` | `1.45 / 1.67` | `5.90 / 5.93` | **`130ms / 36.6% / 1.43 / 0.89`** |
| `025130_LTH_Wig` (`L_TH`, `42.0d` / `3.11`) | `155ms / 52.0% / 15.39 / 15.43` | `126ms / 59.0% / 1.73 / 1.27` | `1.73 / 1.27` | `4.22 / 4.24` | **`43ms / 51.6% / 1.73 / 1.27`** |
| `025130_CH1_Poke` (`CHEST`, `34.4d` / `2.60`) | `57ms / 51.9% / 3.35 / 2.67` | `6ms / 51.9% / 1.61 / 1.66` | `4.36 / 3.87` | `6.12 / 6.12` | **`6ms / 75.7% / 1.78 / 0.86`** |
| `025130_CH2_Poke` (`CHEST`, `22.0d` / `1.71`) | `656ms / 47.9% / 2.70 / 1.61` | `610ms / 51.4% / 1.00 / 0.93` | `3.45 / 3.20` | `3.89 / 3.89` | **`628ms / 83.0% / 1.52 / 0.78`** |
| `025130_WAIST_Adj` (`WAIST`, `14.2d` / `3.68`) | `5807ms / 0.0% / 3.68` | `4793ms / -3.3% / 2.44` | `4.87 / 4.31` | `8.45 / 8.47` | `4822ms / 0.1% / 2.79 / 2.44` |

#### All 9 Pinned `065729` Episodes, `uEarly`, `231106_Prone1..7`, & `6T` Topology Parity

| Scenario / Window | `M0` (`lock_s` / `max deg` / `step`) | `M_UPG` (`lock_s` / `max deg` / `step`) | **`M5`** (`lock_s` / `max deg` / `step`) |
|---|---|---|---|
| `P1_SqRise162` (`159..165 s`, `L/R_TH`) | `1.36s / 20.20d / 2.45` | `2.12s / 47.64d / 3.19` | **`0.00s / 0.00d / 3.98 (raw)`** |
| `P2_Kneel2` (`165..198 s`, intentional pokes) | `13.39s / 31.91d / 4.17` (`hfV 18.5`) | `12.06s / 34.63d / 2.22` (`hfV 8.5`) | **`13.45s / 34.67d / 2.22` (`hfV 10.0`)** |
| `P3_RTH_ProneWiFi` (`1180..1199 s`, `R_TH`) | `8.73s / 18.15d / 15.43` | `5.35s / 20.25d / 10.58` | **`0.00s / 0.00d / 10.58 (raw)`** |
| `P4_RSH_BedHit` (`1202..1206.5 s`, `R_SH`) | `1.33s / 41.95d / 26.47` | `0.00s / 0.00d / 3.17` | **`0.00s / 0.00d / 3.17 (raw)`** |
| `P5_FlatProneLegs` (`1238.5..1246 s`, `L/R_TH`) | `3.16s / 25.61d / 3.63` | `2.46s / 21.79d / 3.22` | **`0.00s / 0.00d / 3.22 (raw)`** |
| `P6_CHEST_FlatPress` (`1664..1679 s`, `CHEST`) | `2.94s / 8.26d / 1.23` | `0.00s / 0.00d / 1.48` | **`0.00s / 0.00d / 1.48 (raw)`** |
| `P7_SideRoll_Lie` (`1726..2080 s`, `HIP/CH/RTH`) | `1.32s / 21.39d / 6.17` | `0.00s / 0.00d / 1.76` | **`0.00s / 0.00d / 1.76 (raw)`** |
| `P8_Reset1_Tap` (`2080..2083.5 s`, `CHEST`) | `2.19s / 41.01d / 13.15` | `0.00s / 0.00d / 5.06` | **`0.00s / 0.00d / 5.06 (raw)`** |
| `P9_PrePostR2_Supine` (`2165.5..2207.5 s`) | `3.03s / 18.79d / 5.64` | `1.25s / 30.53d / 10.00` | **`0.00s / 0.00d / 10.00 (raw)`** |
| `uEarly(10..75 s)` Drift (`2165.5..2207.5 s`) | `9.53s / 38.50d / 6.51` | `3.95s / 44.64d / 10.00` | **`0.00s / 0.00d / 10.00 (raw)`** |
| `231106_Prone1..7` (`474..615 s`) | `33.42s / 37.72d / 21.47` (`Prone4 L_SH`) | `6.14s / 24.72d / 2.93` | **`0.00s / 0.00d / 2.93 (raw)`** |
| `065729_6T_CleanWalk` (`!hasSeparateWaist`) | `0.73s / 7.49d` | `0.00s / 0.00d` | **`0.00s / 0.00d`** |
| `065729_6T_SideR1` / `PrePostR2` (`6T`) | `2.27s (39.11d)` / `2.59s (8.35d)` | `0.00s` / `0.00s` | **`0.00s / 0.00s`** |
| `231106_6T_Push_B1` (`lat / rej / step / jk2`) | `98ms / 26.6% / 3.69 / 3.10` | `42ms / 43.0% / 2.02 / 2.02` | **`42ms / 73.0% / 1.88 / 1.30`** |

*(Clean controls: `M5` achieves `0.000%` `< 0.85` and `0.00 ms` lag across all 16 clean views, eliminating `M0` excursions on `102938_JumpBounce` [`20.96 deg`, `81.6%` PT], `031027_SitOnset1` [`18.90 deg`], `065729_Walks` [`18.05 deg`], and `105837_Walk2` [`17.27 deg`], as well as `M_UPG`'s `19.26 deg` residual on `065729_Walks`.)*

---

## 4. Exact Variable-`dt` Mathematical Specification of `M5`

All rotations operate in world frame (`v_world = R * v_local`, unit quaternion `q = (w, x, y, z)`). Every filter and transition uses exponential exact-step discretization (unconditionally stable for any `dt > 0`).

### 4.1 Numerically Safe `S^3 <-> so(3)` Primitives (`phase2_primitives.py`)
Given scaled angle-axis vector `phi = (phi_x, phi_y, phi_z) in R^3` and half-vector `h = 0.5 * phi`, `ha2 = ||h||^2`:
```text
Exp_q(phi):
  if ha2 < 1e-8:  c = 1 - 0.5*ha2 + ha2^2/24;  s = 1 - ha2/6 + ha2^2/120;  q = normalize(c, s*hx, s*hy, s*hz)
  else:           ha = sqrt(ha2);  q = (cos(ha), (sin(ha)/ha)*hx, (sin(ha)/ha)*hy, (sin(ha)/ha)*hz)

Log_q(q):
  if qw < 0: (qw, qx, qy, qz) <- (-qw, -qx, -qy, -qz)   // shortest hemisphere
  s2 = qx^2 + qy^2 + qz^2
  if s2 < 1e-12:  sc = 2 * (1 + s2 / 6)
  else:           s = sqrt(s2);  sc = 2 * atan2(s, qw) / s   // singularity-free at theta -> pi
  return (sc*qx, sc*qy, sc*qz)
```

### 4.2 Bug-Fixed Core Signals (`compute_fixed_core_signals`)
1. **`65 ms` Stale-Packet Cooldown + `SPH_EDGE_M` Intermediate Freshness:**
   Node `k` is marked bad at time `t` if `!fresh[k] || age_ms[k] > 20.0`, or if frame step `dt > 0.15 s` or `dt <= 0` (global gap reset). Maintain `last_bad_t[k]`:
   ```text
   fresh_ok[i, k] = (t[i] - last_bad_t[k] >= 0.065)
   ```
   - `SVF4` (`fc = 3.0 Hz`) joint-center acceleration edges `edge_res[:, ei]` require `fresh_ok[p] & fresh_ok[c]`, PLUS `fresh_ok[1]` (`WAIST`) on skip-edge `E8 (HIP->CHEST)`. Solve node residuals `r_acc` via IRLS L1 star-graph (`reg_lam = 0.35`, `12` iters).
   - `D2_B2` (`w_s = 0.75 s`, `B2` VQF observer `tau_acc = 4.2 s`) checks `fresh_ok` across all 3 central-difference samples `(ia, ib, ic)` for BOTH endpoints `(p, c)` AND intermediate `SPH_EDGE_M = {8: 1, 10: 2, 11: 3, 12: 4}` (`WAIST` on `E8`, `CHEST` on `E10`, `L_TH` on `E11`, `R_TH` on `E12`).
   - In `6T` mode (`!hasSeparateWaist`), synthesize slot `1` via `Slerp(R_meas[CHEST], R_meas[HIP], 0.30)`, `aw[1] = 0.70*aw[2] + 0.30*aw[0]`, `fresh[1] = fresh[2] & fresh[0]`, `age_ms[1] = max(age_ms[2], age_ms[0])`.

2. **Fast `14 Hz` 1st-Derivative Rotational-Led Channel + `g_kick` Attenuation:**
   Compute `14 Hz` `Crit2` filtered FK velocity high-pass (`v_fk_hp = v_fk_14 - LP1(v_fk_14, tau_hp=0.060)`) and phase-matched leaky-integrated `14 Hz` IMU accel (`v_imu_hp`, `a_f10`), plus `14 Hz` `Crit2` rotational speed `om_deg_14[k]`. Compute causal exponential peak-holds (`tau_dec = 0.140 s` for `a_hold`, `v_im_hold`; `tau_dec = 0.100 s` for `om_hold`). For each edge `ei = (p, c)` (with `sc_e = 1.75` on arms `6, 7`, `1.0` otherwise, and `ok` gated by `fresh_ok` + `WAIST` on `E8`):
   ```text
   err_v = ||(v_fk_hp[c] - v_fk_hp[p]) - (v_imu_hp[c] - v_imu_hp[p])|| / sc_e
   n_im  = ||v_imu_hp[c] - v_imu_hp[p]||
   r_e   = ok ? max(0, err_v - 0.45*n_im - 0.15*im_h) / (1.0 + 1.7*n_im + 0.9*im_h + 0.45*a_h + 0.012*om_min_h) : 0
   node_edge[k, ei] = r_e * (om_k^2 / max(om_p^2 + om_c^2, 1.0)) * clamp((om_k - 18.0)/22.0, 0, 1)
   ```
   Apply distal-shin kick attenuation to thighs `(th, sh) in {(3,5), (4,6)}`:
   ```text
   g_kick = 1.0 / (1.0 + 0.14*max(0, a_hold[sh] - 1.5) + 0.012*max(0, om_hold[sh] - 40.0))
   node_edge[th, :] *= g_kick
   ```
   Aggregate per node: `r_fast_eff[0..6] = 0.5 * (s_top1 + s_top2)` (mean of top-2 incident edges), `r_fast_eff[7..8] = s_top1` (arms have 1 edge).

### 4.3 Multi-Segment Shin-Aware `p_lying` & Jump Proxy (`compute_posture_lying_regime`)
Let `hp_y = |R[0,1,1]|`, `ch_y = |R[2,1,1]|`, `th_y = 0.5*(|R[3,1,1]| + |R[4,1,1]|)`, `sh_y = 0.5*(|R[5,1,1]| + |R[6,1,1]|)`, and `ss(u) = clamp(u,0,1)^2 * (3 - 2*clamp(u,0,1))`:
```text
h_hip  = ss((0.58 - hp_y) / 0.25);   h_ch = ss((0.88 - ch_y) / 0.35)
h_legs = ss((0.72 - min(th_y, sh_y)) / 0.28);   h_low = ss((0.75 - ph_y) / 0.28)
lying_geom   = max(h_hip * max(h_ch, 0.85 * max(h_legs, h_low)), ss((0.45 - hp_y)/0.22) * ss((0.65 - ch_y)/0.30))
upright_veto = ss((hp_y - 0.65)/0.15) * ss((th_y - 0.65)/0.15)
a_lin        = EMA(||aw_fresh||, tau = 0.10 s);   a_torso_dyn = 0.5*(a_lin[0] + a_lin[2])
p_lying      = clamp(EMA(lying_geom * (1 - upright_veto) * exp(-(a_torso_dyn/4.5)^2), tau = 0.25 s), 0, 1)
hmd_vert_act = PeakHold(ss((|EMA(d(ph_y)/dt, 0.05 s)| - 0.45) / 0.55), tau_dec = 0.180 s)
```

### 4.4 Regime-Conditioned Score & Schmitt-Dwell-CUSUM Switcher (`compute_schmitt_dwell_cusum`)
```text
d_0_eff = 0.105 + 0.055*hmd_vert_act + 0.145*p_lying
d_agree = exp(-(d_node / max(d_0_eff, 0.05))^2)
a_0_eff = 1.10 + 0.12*a_lin*d_agree + 0.15*hmd_vert_act + 2.10*p_lying
z_d     = max(0, d_node - d_0_eff) / 0.055
z_a     = max(0, r_acc - a_0_eff) / (0.55 + 0.45*p_lying)
z_cone  = z_cone_raw * (1 - 0.90*p_lying);   z_sp = z_sp_raw * (1 - 0.95*p_lying)
S_slow  = z_d^2 + z_a^2 + z_cone^2 + z_sp^2
torso_supp = 1 - ss((p_lying - 0.35)/0.20);   S_slow[:, :3] *= torso_supp

thr_fast = (0.0825 for 0..6, 0.135 for 7..8) + 0.22*p_lying
e_fast   = (r_fast_eff / thr_fast);   e_fast[:, :3] *= torso_supp
E_fast   = (e_fast >= 0.98) ? (1.80 * e_fast) : (0.70 * e_fast)
E_inst   = max(S_slow / 0.60, E_fast)
```
Compute `clear_eff` from `mot_agree` (`tau=0.22`), `pose_agree` (`tau=0.35`), and **lying settlement bypass** `0.85 * p_lying * exp(-E_inst^2)` so motionless lying clears `m_shock` (`inv_tau = 1/3.2 + clear_eff^2 / 0.065`) in `~0.35 s`. Update `m_shock = max(min(S_slow/0.60, 12.0), m_shock * exp(-dt * inv_tau))`, `E_eff = max(E_inst, 0.85 * m_shock)`, and discrete latch `engaged[k]` (cleared on `reset_counter` change or gap `> 0.15 s`):
```text
if not engaged[k]:
    c_on = max(0, c_on * exp(-dt/0.060) + (E_inst - 0.85)*dt)
    tau_imp = (e_fast >= 1.38 or E_inst >= 2.60) ? (tau_imp + dt) : 0
    if (c_on >= 0.0080 and tau_mode >= 0.05) or (e_fast >= 1.38) or (tau_imp >= 0.012):
        engaged[k] = true;  was_fast = (e_fast >= 0.96)
        if was_fast and m_shock < 1.60: m_shock = 1.60
        reset tau_mode, tau_clean, tau_imp, c_on = 0
else:
    tau_clean = (E_eff <= 0.32) ? (tau_clean + dt) : max(0, tau_clean - 2.0*dt)
    if tau_mode >= 0.16 and tau_clean >= 0.12:
        engaged[k] = false;  was_fast = false;  reset timers = 0
```

### 4.5 Decoupled `R_body` & `75 ms` Gated `q_local_anchor` (`compute_fixed_r_body` + `build_hybrid_anchor`)
1. **`w_rbody = EMA(engaged ? 0.0 : 1.0, tau = 0.06 s)`** drives `compute_fixed_r_body` (zero chatter feedback!).
2. **`w_land` decoupling:** Each node uses `w_rbody[k] * (0.45 + 0.55 * w_parent)` (`0.40 + 0.60 * w_th` on shins) so a locked `CHEST` never freezes ankles.
3. **Continuous `solveLegTwoBoneIk`:** Replace `wSh >= 0.35` with `R_sh_ref = Slerp(R_est_0, R_sh_m, w_sh)` and replace `use_sh_hint`/`poleDot < -0.2` with `alpha_hint = ss((w_sh-0.15)/0.45) * ss((hint_norm-0.015)/0.035) * ss((dot_sh_fwd+0.35)/0.30)`.
4. **Lying HMD suppression:** `stand_torso = ss((u_low_ch.y - 0.35)/0.30) * (1.0 - p_lying)`.
5. **`75 ms` gated clean-ring local anchor (`R_anc`):** Update ring eligibility `clean_ring = (~engaged) & (S_slow < 0.25) & (e_fast < 0.70) & (ang_body_deg < 12.0)`. On new lock (if `t_since_rel >= 1.2 s`), pick clean ring entry `<= t - 0.075 s` and freeze `q_frozen[k] = R_meas[ib, par_eff]^T * R_meas[ib, k]` (where in `6T`, `par_eff[2] = 0` (`HIP`) so synthetic `WAIST` never pulls `CHEST`!). In `9T`, `CHEST` blends `R_meas[1] * q_frozen[2]` toward `R_body[2]` smoothly via `w_rbody[1]`. Blend `R_loc` -> `R_body` with `alpha_anc = 1.0` when `p_lying > 0.5 or was_fast`, else `exp(-t_locked / 3.5)`.

### 4.6 `M5` Hybrid Executor (`Dead-Blend C^2 Entry` + `Crit2 Markovian Unlock` + Bumpless Reset)
Per bone `k` with mode in `{0: CLEAN, 1: DEAD_BLEND_ENTRY, 2: HOLD_ANCHOR, 3: CRIT2_UNLOCK}` (`omm` lightly smoothed `tau=0.012 s` purely for continuity snapshots; `om_prev` maintained causally):
- **Fast Clean Path (`95%+` of ticks):** When `!any(engaged)` and `all(mode == 0)`, update `(q_prev, om_prev) = (q_meas, om_meas)` and return `R_meas` unmodified (`0.00 ms` lag).
- **Entry (`IDLE/CRIT2 -> DEAD_BLEND`, `engaged[k]` becomes `true`):**
  ```text
  q_ext = q_prev;   om_ext = cap_norm(om_prev, 5.0 rad/s)
  ang_d = ||Log_q(conj(q_anc) * q_prev)|| * 180/pi
  T_in  = clamp(ang_d / 120.0, 0.024, 0.18);   t_in = 0;   mode = 1
  ```
  Each tick `t_in += dt`, `u = t_in / T_in`: if `u >= 1`, enter `mode = 2` (`q_cur = q_anc`); else:
  ```text
  dec = exp(-dt / 0.010)
  q_ext = Exp_q(0.5 * om_ext * (1 + dec) * dt) * q_ext;   om_ext *= dec
  alpha = 1.0 - u^3 * (10 + u * (-15 + 6*u))     // C^2 Flash-Hogan monotone quintic
  q_cur = Slerp(q_anc, q_ext, alpha)               // 0.00 deg overshoot guaranteed
  ```
- **Unlock (`DEAD_BLEND/HOLD -> CRIT2`, `engaged[k]` becomes `false`):**
  ```text
  phi = Log_q(conj(q_meas) * q_prev);   th = ||phi||
  om_loc = rotate(conj(q_meas), om_prev - om_meas)
  if th > 1e-5:
      u_hat = phi / th;   rad = dot(om_loc, u_hat)
      if rad > 0.0: om_loc -= rad * u_hat          // outward velocity clamp -> 0.00 deg overshoot!
  om_loc = cap_norm(om_loc, 5.0 rad/s)
  x_off = phi;  v_off = om_loc;  tau_rel = max(0.068, (th*180/pi) / 165.0);  mode = 3
  ```
  Each tick (`wn = 1 / tau_rel`, `ex = exp(-wn * dt)`):
  ```text
  c2    = v_off + wn * x_off
  x_off = (x_off + c2 * dt) * ex;   v_off = (v_off - wn * c2 * dt) * ex
  if ||x_off||*180/pi < 0.03 and ||v_off|| < 0.02: mode = 0; return q_meas
  q_cur = q_meas * Exp_q(x_off);   om_prev = om_meas + rotate(q_meas, v_off)
  ```
- **Bumpless TapDetection / Yaw Reset Remapping (`rc[i] != rc[i-1]`):**
  If `mode[k] != 0`, remap residual error into the new reset frame `q_err_old = conj(q_meas[i-1]) * q_prev`, `qp_mapped = q_meas[i] * q_err_old`, and enter `CRIT2_UNLOCK` toward `q_meas[i]` (zero `38.74 deg/f` snap).

---

## 5. Nikki Red-Team Audit & Honest Residual Limits

Checking every torture probe in `NIKKI_DISSECTION_PATTERNS.md` without hiding edge cases:

### What `M5` Solves 100%
- **All 16 clean controls (`0.00 ms` lag, `100.00%` pass-through):** Zero trips on `JumpBounce`, `SitOnset1/2`, `Walk1/2`, `CleanKicks`, `DeepBends` (`M2c` diff `0.00 deg`), and fixed neck-pivot `adv8_real` (`0.00 deg` leak).
- **All `065729` lying (`1527 s`), `231106_Prone_All` (`141 s`), `102938_FloorLie` (`45 s`), `P1_SqRise162`, `uEarly` (`6.85 cm`), and `6T` lying:** **`0.00 s` false locking (`<= 3.19e-6 deg`)**, eliminating `15-33 s` locks, `21.47-28.64 deg/f` shin IK toggles, `40.1 deg` pre-R1 chest collapse, and `38.74 deg/f` reset snaps.
- **Acute pokes & `+55 deg` squish:** `42.5 ms` median latency, `66.59%` mean P95 rejection, `2.02 deg/f` worst step (`1.73 deg/f` on `LTH_Wig`), `0.47 deg/f` squish release with `0.00 deg` overshoot and `0.00 deg` end error.

### Honest Physically Bounded / Open Residual Cases
1. **Slow `< 15 deg/s` inside-ROM bumps (`025130_WAIST_Adj` `681.5..724.5 s`, `raw_p95 = 14.24 deg`):**
   - `M5` triggers at `4822 ms` (`0.1%` P95 rejection), virtually identical to `M0` (`5807 ms`, `0.0%`) and `M_UPG` (`4793 ms`, `-3.3%`). A slow inside-ROM manual strap shift produces sub-threshold `r_acc` and `r_fast` and is kinematically indistinguishable from deliberate waist slouching without an external camera/proximity reference.
2. **Pre-wiggle slow ramp before fast wiggle onset (`025130_RTH_Wig` `382.5..391.2 s`):**
   - `M5` locks in `129.9 ms` (`36.6%` P95 rejection, `26.65 deg` pre-jump) vs `M0` `533.1 ms` (`-15.1%`, `42.97 deg`). The initial `~120 ms` excursion is a slow outward pre-ramp below clean-kick noise floors (`om_deg_14` `[18..40] deg/s` ramp + `g_kick` margin), setting a physical trade-off floor against false trips on `CleanKicks` and `Walk`.
3. **Long-duration drifted standing high knees (`031027_StandHighKnees` `2832..2959 s`):**
   - `M5` reduces total lock time 2.9x vs `M0` (`24.57% / 54.9 deg -> 8.41% / 27.3 deg`), with residual locking concentrated on **`WAIST` (`6.51%` / `8.21 s`, `p95 = 5.64 deg`, `max = 27.25 deg`)** and **`CHEST` (`1.89%` / `2.42 s`, `max = 14.66 deg`)** from accumulated VQF heading/tilt drift inflating `d_node` during repeated upright high-knee swings. `M6` further cuts this to **`5.97%` (`7.55 s`, `WAIST = 4.16%`, `p95 = 0.075 deg`, `max = 19.40 deg`; `CHEST = 1.81%`)** via `z_d_gate` + `q_adapt`, at the cost of slow adaptive coupling.
4. **Deliberate upright chest pokes (`P2_Kneel2` `165..198 s`) & TapDetection physical taps (`065729` `R1`/`R2`):**
   - `P2_Kneel2` experiences real external chest pokes while kneeling (`upright_veto = 1`, `p_lying = 0`), so `M5` intentionally engages (`13.45 s` / `34.67 deg`, matching `M0` `13.39 s` while cutting `CHEST` step from `4.17` to `2.22 deg/f` and HF velocity from `18.5` to `10.0 deg/s`). At `R1`/`R2` yaw resets, `M5` preserves `0.00 deg` extra guard snap (`reset_step_est = reset_step_raw = 29.50 deg`).
5. **Slow unilateral arm-lift chest-strap tilt (`072652` / `034031`):**
   - Pure physical disagreement (`th_thor <= 16.0 deg`, `r_acc <= 0.54 m/s^2`) sits strictly inside clean side-leans (`24.8 deg`) and remains out of scope without arm-elevation conditioning (Pillar 0 Section 1B).

---

## 6. Pure-Kotlin Android API 26 Implementation Blueprint (`~17.5 us/tick`, `0` Heap Allocs)

Integrate strictly inside [LivePoseDisagreementGuard.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/LivePoseDisagreementGuard.kt) downstream of `applyDownstreamBonesOnly()` and upstream of `recomputeExtendedModelsPostAutoHeading(poseGuard)` and `AnalyticalSmoothSpine.update()` (`HumanSkeleton.kt#L562-L593`). Leave `Bone.kt`, `LegTweaks.kt`, `build.gradle.kts`, and `vrconfig.yml` untouched.

### Pre-Allocated Slot Buffers (Allocated Once in Constructor, `0` Per-Tick `new`)
- **Frontend state (~`7.0 KB`):**
  `lastBadTimeS = DoubleArray(9)`, `freshOk = BooleanArray(9)`, `cOn = DoubleArray(9)`, `mShock = DoubleArray(9)`, `tauMode = DoubleArray(9)`, `tauClean = DoubleArray(9)`, `tauImp = DoubleArray(9)`, `engaged = BooleanArray(9)`, `wasFast = BooleanArray(9)`, `wRbody = DoubleArray(9)`, plus circular clean ring `qRing = DoubleArray(24 * 9 * 4)`, `tRing = DoubleArray(24)`, `cleanRing = BooleanArray(24 * 9)` (`24` slots cover `75 ms` up to `300 Hz`), `aHold14 = DoubleArray(9)`, `vImHold14 = DoubleArray(9)`, `omHold14 = DoubleArray(9)`, and `14 Hz` `Crit2` + `HPF1` scalar state arrays (`3`/`9` slots).
- **`M5` Executor state (~`1.5 KB`):**
  `mode = IntArray(9)`, `qExt = DoubleArray(36)`, `omExt = DoubleArray(27)`, `tIn = DoubleArray(9)`, `tInDur = DoubleArray(9)`, `xOff = DoubleArray(27)`, `vOff = DoubleArray(27)`, `tauRel = DoubleArray(9)`, `qPrev = DoubleArray(36)`, `omPrev = DoubleArray(27)` (zero `Quaternion`/`Vector3` allocations inside `stepCore`!).

### Execution Pipeline & Runtime Budget
1. **Signal + Posture Frontend (`~13-15 us/tick`):** Update `lastBadTimeS`/`freshOk` (`65 ms` mute, `20 ms` age), `SVF4 (3 Hz)` + `D2_B2` (checking `SPH_EDGE_M`), `14 Hz` `HPF1`/`Crit2` fast channel w/ `g_kick`, `p_lying`, `Schmitt-Dwell-CUSUM`, continuous `solveLegTwoBoneIk`, and `cleanRing` circular push.
2. **Zero-Lag Executor Fast Path (`<= 2 us/tick`, `95%+` of ticks):** When `!anyEngaged && allModeZero`, copy `(qMeas, omMeas)` into `(qPrev, omPrev)` scalars and write raw `R_meas` directly via `Bone.setRotationRaw()`.
3. **Active `DeadBlend` / `Crit2` Path (`~2-3 us/tick`):** Run scalar `qMul`/`qConj`/`qLog`/`qExp`/`qSlerp` inline loops on active slots (`mode[k] != 0`) and apply `rc` error remapping on `resetCount != prevResetCount`.
4. **Total Estimated Android API 26 Runtime:** **`~17.5 us/tick`** (vs `14.5 us` baseline `M0` guard inside the `25.995 us/tick` full-pipeline soak), safely below the `< 30 us/tick` budget with `0` GC pressure.
