# Cross-Disciplinary SOTA Synthesis: Squish-Resilient Inertial-Kinematic Tracking for SlimeVR

**Scope:** Unified synthesis across Neural Inertial/Sparse-IMU Pose (Pillar 1), Physics & Robust Factor Graphs (Pillar 2), Legged Robotics / FDIR / Character Physics (Pillar 3), and Hybrid Stack Mapping (Pillar 4), grounded in Nikki's `alpha/v1` (`abedbed48`) rig (`6-9` `ICM-45686` 6-axis IMUs at `160-200 Hz`, `mag off`, `6-DoF` Quest Pro HMD, `0.000 mm` stretch).

> **Epistemic Tagging:** `[Paper]` = verified literature mechanism/metric; `[Stack]` = verified in `HANDOFF.md` / `LESSONS_LEARNED.md`; `[Proposal]` = architectural synthesis for `alpha/v1` / offline MoCap.

---

## 1. Direct Answer to Nikki's Core Intuition

Your intuition matches the mathematical consensus across robotics, aerospace FDIR, and inertial MoCap almost step for step, with **one critical architectural caveat**:

1. **You cannot teleport a limb from Pose A to Pose B without physical acceleration or support (`PIP`, `PNP`, `InEKF`):**
   - `[Paper]` Physics-based trackers (`PIP` CVPR 2022, `PNP` SIGGRAPH 2024) enforce Euler-Lagrange dynamics (`M(q)ddq + C(q,dq) + g(q) = tau + J_c^T f_c`) via Dual-PD + QP and penalize virtual root forces (`tau_{0:6}`), blocking limb jumps without matching forces/accelerations. `PNP` explicitly removes non-inertial root fictitious forces (linear, centrifugal, Coriolis, Euler), which is essential when kicking legs while lying or spinning.
   - `[Paper]` On `ICM-45686` (`3.8 mdps/sqrt(Hz)` gyro, `70 ug/sqrt(Hz)` accel), `Forster et al. (2017)` on-manifold IMU preintegration (`SO(3) x R^3 x R^3`) has sub-millimeter white-noise drift over `0.5-1 s`.
2. **The Gravity-Tilt Trap (Why you MUST decouple bone state from squished sensor residuals):**
   - `[Paper + Calc]` Over `0.5-1.0 s`, inertial drift is dominated by orientation error leaking gravity (`g * sin(delta_theta)`): `1 deg` tilt leaks `~0.17 m/s^2` (`~2.1 cm` at `0.5 s`, `~8.6 cm` at `1.0 s`), and a `30 deg` cushion/kneel squish injects `~4.9 m/s^2` (`~61 cm` in `0.5 s`) if rotated into world frame via the squished tracker quaternion.
   - `[Proposal]` Therefore, graph nodes must represent **bone state** `(R_b, p_b, v_b)` constrained by `0.000 mm` skeletal closure, Quest Pro `Pose3`, and uncorrupted neighbors - while each IMU attaches as a **down-weightable observation factor**. Dropping a squished tracker's weight cuts off both its corrupted angle and its rotated gravity phantom.
3. **Why "Neural Trust Gate + Physics Backbone" beats End-to-End Neural Pose:**
   - `[Paper]` End-to-end pose regressors (`TransPose`, `DynaIP`, `HMD-Poser`, `BoDiffusion`) hallucinate missing joints for `0-6` IMUs, have no fault gate (one squished tracker twists the predicted body), and fail under low-acceleration lying/sitting (`UIP-DB`: pure-IMU `TIP`/`PIP` exceed `36 deg` SIP error when `||a|| <= 1.0 m/s^2`) or `y=0` flat-floor assumptions (`PIP`/`PNP`).
   - `[Paper]` Across `AI-IMU` (Brossard et al. 2020), `TLIO` (Liu et al. 2020), `AirIMU`/`AirIO` (2023-2025), and legged robotics (`Lin et al. 2021`), SOTA keeps an **analytic geometric filter/graph** and uses a small neural network *only* to predict **bounded observation covariance** `R_k(t) = sigma_0^2 * 10^(beta * tanh(z_k))` and **support/contact probability** `c_i(t)`.
4. **How Smooth Hold & Automatic Release Work Without Deadlock or Snap:**
   - `[Paper]` **Huber** fails (constant tail `+/- k` keeps dragging the bone toward the squished tracker). **Tukey** risks deadlock (`w=0` past `k` prevents re-lock if the held bone drifts slightly). **Switchable Constraints** (Sunderhauf 2012) add extra variables and shallow local minima.
   - `[Paper]` **DCS (`s_i^2`, Agarwal 2013)**, **Welsch**, **Max-Mixture (Olson 2013)**, and offline **GNC-TLS/GM (Yang & Carlone 2020)** require zero extra primal variables and continuously test the tracker against the kinematic consensus - cleanly holding on spike and **automatically re-admitting** once strap residuals re-enter agreement. In causal filtering, pairing snapshot **NIS (`chi^2`)** (pokes) + **CUSUM/SPRT** (slow squish) + **IMM Markov mode mixing** (`Blom 1988`) prevents permanent lockout ("MMAE washout") and threshold chattering.

---

## 2. Cross-Disciplinary Landscape: What Transfers vs. What Breaks

| Field / Family | Representative SOTA | Core Mechanism | Fit for Lying + Kicking + 9-IMU + HMD |
| :--- | :--- | :--- | :--- |
| **Neural Inertial Odometry** | `RoNIN`, `TLIO`, `EqNIO`, `AI-IMU`, `AirIMU`/`AirIO` | `TLIO`: 1D ResNet `d_hat` + `diag(exp(2u))` -> `20 Hz` SC-EKF; `AI-IMU`: 1D CNN adapts `10^(beta*tanh(z))` into InEKF | **Do not run `RoNIN`/`TLIO` on limbs** (upright gait prior breaks when lying/kicking). **Transfer `AI-IMU` bounded `R_i(t)` gate** into physics graph. |
| **Sparse-IMU + HMD Posers** | `TransPose`, `PIP`, `PNP`, `TIP`, `DynaIP`, `HMD-Poser`, `UIP`/`UDP`, `GRIP`, `LIP`/`GaIP`, `MagShield` | `PNP`: non-inertial fictitious forces + `y=0` QP (`16 ms`); `TIP`: 5 non-foot SBPs; `MagShield`: multi-IMU detect-then-correct (`>23.4%` cut) | **Avoid SMPL regression & `y=0` feet-only QP.** **Transfer `PNP` fictitious-force consistency + `TIP` pelvis/thigh support + `MagShield` topological fault gate.** |
| **Offline Inertial-Kinematic MAP** | `Xsens MVN / HD`, `Kok (2014/17)`, `SIP (2017)`, `Forster (2017)`, `GNC` / `Max-Mixture` | Forward-backward skeletal closure + `SO(3)xR^3xR^3` preintegration + `GNC-TLS` / `Max-Mixture` outlier rejection | **Direct match for Offline MoCap.** Eliminates magnetic/strap corruption around dynamic windows; quasi-static flat segments still need pre/post keyframes. |
| **Legged Robotics & FDIR** | `Hartley InEKF`, `Bledt Cheetah`, `Pronto`/`VILENS`, `NIS + CUSUM + IMM` | Generalized momentum (`4-5 ms`), velocity-bias slip states, `chi^2` + `CUSUM`, `IMM` Markov mode mixing + shadow dwell | **Exact template for real-time hold/release.** Note `Lin (2021)` asymmetry: false-positive contact locks break InEKFs far worse than false negatives. |
| **Character Physics / VR RL** | `QuestSim`, `QuestEnvSim`, `PHC`, `MaskedMimic` | Torque-actuated PD/RL ragdolls inside rigid-body simulators (`F=ma`, contact cones) | **Poor fit for 9-IMU live VR:** adds causal PD/actuator lag, floor chatter, and upright MoCap prior bias during lying/floor poses. |

---

## 3. Concrete Architecture for Nikki's Stack (Offline vs. Real-Time)

### A. Best Offline Reference Architecture (`tools/offline_pose_reconstructor.py` Next-Gen)

Upgrade the current `SO(3) + zpSVF4 + 66/51/87/130/165` prototype into a **full-clip non-causal `SE(3)`/`SO(3)` MAP factor graph with learned trust + support**:

- `[Proposal]` **1. Gravity-Invariant Bone Graph (`160-200 Hz`):** Graph variables are rigid `0.000 mm` bone poses `(R_b, p_b, v_b)` anchored to Quest Pro `Pose3` (+ rigid controller forearm aim). Couple adjacent joints via zero-stretch closure, short-horizon bidirectional **Forster preintegration** (bounded to `~0.5-1.0 s` segments), and **`PNP`-style non-inertial parent-child acceleration consistency** (`a_child` must match `a_parent + [alpha + omega x omega x] r`, catching mid-air ankle kicks accurately while upside down).
- `[Proposal]` **2. Learned Bidirectional Trust & Contact Gate (`alpha_i(t), c_i(t)`):** Train a compact bidirectional `1D-TCN` (differentiable `SO(3)` MAP loss `PyPose`/`Theseus`-style) strictly on **gravity-invariant local inter-IMU features** (specific-force discrepancy `||a_meas - a_kin||`, angular-velocity/hinge discrepancy, `zp_svf4 [5, 14] Hz` wobble band, raw `||a||, ||omega||`) - never world-up angles. It outputs per-tracker trust `alpha_i(t) in [0, 1]` and support probability `c_i(t)` (extending `TIP` SBPs to pelvis/thighs/chest so lying pins torso/thighs while kicking shins swing cleanly).
- `[Proposal]` **3. Global GNC-TLS / Max-Mixture Solver:** Feed `alpha_i(t)` into **GNC-TLS/GNC-GM** (`GncOptimizer`) or **Max-Mixture** over tracker orientation + accel factors. This catches slow quasi-static couch/pillow squishes *inside* normal human ROM (`<= 52 deg`, `[Stack]`) that fixed `66/51/87` Swing-Twist cones miss, holds the bone on pre/post inertial+kinematic anchors, and releases symmetrically without step jumps.

### B. What Is Genuinely Viable Real-Time (`0.00 ms` vs. `15-30 ms`)

| Latency Tier | What Survives & Why | What Fails / Must Be Rejected |
| :--- | :--- | :--- |
| **`0.00 ms` Strict Causal** *(Live VR `SlimeVR-Server` `:server:core`)* | **Yes:** Keep `AnalyticalSmoothSpine` (`0.000 mm`) + `OnlineStrapSelfID` + `9x9` `S^1` factor graph (`[Stack]`). Add: **(1)** causal `NIS (chi^2)` + `CUSUM` + **DCS (`s_i^2`) / 3-mode IMM** (`Nominal / Squished / Pinned`) against gyro-predicted bone kinematics with asymmetric slow recovery slew (`50-150 ms` ramp-up); **(2)** a tiny causal `1D-TCN` (`100 ms` past window, `0 ms` lookahead) implemented in **pure Kotlin floats** inside `:server:core` (mirroring `AutoHeadingOriKotlinNet.kt` for Android API 26 safety, `< 0.5 ms`/tick) modulating `AI-IMU`-style bounded `10^(beta * tanh(z))` weights on both `AutoHeading` and live per-bone `SO(3)` hold/release. | **No `15-30 ms` VR frame buffer** (breaks `<15-20 ms` MTP comfort budget and repeats `[Stack]` Prediction overshoot). **No `200 Hz` `iSAM2` graph steps** (`2-6 ms` marginalization spikes exceed `5 ms` budget; `iSAM2` requires `20-50 Hz` keyframes). **No `[5, 14] Hz` causal bandpass** (`81.8 ms` diff lag, `[Stack]`). |
| **`15-30 ms` Micro-Lookahead** *(`3-6` frames @ `200 Hz`)* | **Yes ONLY for non-VR live streaming / optional v2 jiggle-damper mode:** `15-30 ms` spans one half-cycle of `[5, 14] Hz` soft-tissue bounce to separate elastic poke rebound from true kick onset (vs. `81.8 ms` causal bandpass lag), and allows `20-50 Hz` keyframed `IncrementalFixedLagSmoother` (`0.2-1.5 ms` avg). | **Do NOT enable on live VR avatar pose** unless user explicitly opts into latency over `0.00 ms` phase lock. |

### C. Honest Limits & Traps (What Even SOTA Cannot Fully Solve)

1. **The Lying / Squish Dataset Gap (OOD Trap):** `[Paper]` `AMASS` (`>40 hr`) has zero IMU noise/squish; `DIP-IMU` & `TotalCapture` lack prolonged prone/supine kicking and thigh kneeling (`DynaIP` proved AMASS-only baselines break on sitting); `RICH`/`PROX`/`SAMP` have lying/contact without IMUs; `Nymeria` (`300 hr`) includes sitting/lying flat with tighter Xsens straps and no labeled squish events; `LIP`/`GaIP` simulate cloth swing drag rather than **quasi-static normal-force squish** (pressing a thigh tracker into floor/knees). *Mitigation:* train only on gravity-invariant inter-IMU residuals using `Nymeria` + non-`etalon` IMU data augmented with synthetic single-tracker `SO(3)` squishes + `[5, 14] Hz` ring-down, strictly respecting `[Stack]` Hard Law #6 (zero `etalon/` or `SVF4` leakage).
2. **Motionless Inside-ROM Ambiguity:** `[Paper + Stack]` When `||a|| <= 1.0 m/s^2` (`UIP-DB` collapse zone) and a pillow/cushion shifts a strap `<= 52 deg` slowly (`< 15-20 deg/s`) while resting stationary, *no* causal sensor channel separates strap squish from natural posture slouch until the limb accelerates (`Xsens HD` hits the identical observability wall).
3. **Contact False-Positive Collapse & Feedback Loops:** `[Paper + Stack]` `Lin et al. (2021)` showed false-positive contact locks destroy kinematic filters far worse than false negatives, and overconfident wrong `TLIO`/`AI-IMU` covariances corrupt upstream gyro biases. Therefore, keep **Hard Law #4** absolute: trust/hold gates must sit strictly **downstream** of raw IMU fusion and never modify sensor bias states.

---

## 4. Recommended Next Concrete Experiments (Priority Order)

1. **Offline First (`tools/offline_pose_reconstructor.py`):** Implement a **classical DCS/GNC-TLS + bidirectional Forster/PNP-accel consistency check** (zero ML first!) on Nikki's existing floor-lie/kneel/poke `.slimebin` captures as the physics baseline, then add a **gravity-invariant bidirectional `1D-TCN` trust+support gate** (`alpha_i(t), c_i(t)`) to fix the subtle slow-squish cases inside `66/51/87` ROM.
2. **Live `0.00 ms` Prototype (`AutoHeading` + Causal `SO(3)` Hold/Release):** Before any neural network, verify **per-tracker NIS (`chi^2`) + CUSUM + DCS (`s_i^2`) with asymmetric recovery slew** on `etalon/` (`6.24 hr`), then distill the offline trust gate into a pure-Kotlin causal `1D-TCN` (`AI-IMU` bounded `10^(beta*tanh(z))` multiplier) keeping `0.00 ms` clean-limb phase lock intact.

---

*Detailed pillar reports in sibling folders: [pillar1_neural/report.md](pillar1_neural/report.md) | [pillar2_physics/report.md](pillar2_physics/report.md) | [pillar3_adjacent/report.md](pillar3_adjacent/report.md) | [pillar4_stack_mapping/report.md](pillar4_stack_mapping/report.md)*
