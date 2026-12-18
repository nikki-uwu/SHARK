# Upper-Arm Heading Physics & The Controller-as-Forearm-IMU Breakthrough (`2026-12-17` - `2026-12-18`)

**Status:** Permanent Research Story & Shipped Engineering Record  
**Offline Reference Promotion:** `SHARK main @ 7f35757` (`ref_v4_4`, `tools/arm_hmm_v4_4.py`, `65/65` `.ref.npz` rebuilt & SHA-256 mirrored)  
**Live Server Promotion:** `SlimeVR-Server alpha/v2 @ 33dd4330c` (`BackgroundArmV2.kt`) & `SHARK main @ 13620d2` (`43/43` re-frozen `baseline_shark_v2*.json`)  
**Primary Discovery Session:** `rec_2026-12-16_174741` (55 min, zero resets, paired with preceding `autocalib_setup_2026-12-16_174504`), validated blind across `062454` (Contain high-G dance), `023041` (45-min walk/sit/kneel), `085001` (hanging-arm conversation trap), `105837` (no-controller control), and the full `43`-capture (`13.40 hr` / `7,657,457`-frame) continuous regression corpus.

---

## 1. Executive Summary

Between `2026-12-17` and `2026-12-18`, a first-principles physical dissection of why upper-arm heading recovery still starved or jumped in VR completely transformed SHARK's arm tracking - both in the offline ground-truth solver (`ref_v4_4`) and in the live `200 Hz` Kotlin server (`Live Server Arm v2`).

Instead of patching the old position-only shoulder-to-hand triangle solver with more thresholds or sliders, Nikki stripped the problem back to rigid-body physics and asked what information the system was throwing away. That line of questioning unlocked a new physical framework:

1. **A 6-DoF VR controller is a zero-drift forearm IMU** riding past a wobbling ball-joint wrist. Applying SHARK's proven leg joint-center acceleration law across the **rigid elbow** (rather than the sliding clavicle/shoulder) removes chest heading error, clavicle slide, strap twist, and biceps axial skin lag simultaneously.
2. **Matched `1.5 Hz zpSVF4` filtering eliminates `2-4 Hz` wrist-compliance amplification:** Double-differentiating controller orientation (`d2/dt2 ~ f^2`) at `3.0-4.2 Hz` amplified natural wrist flexion (`8.9..12.3 deg` median) into `0.5..1.0 m/s^2` noise and `2..5 deg` mirror bias. Dropping both streams to a matched linear `1.5 Hz zpSVF4` jumped elbow-acceleration correlation from `0.66..0.83` to `0.90..0.97` and removed the bias cleanly.
3. **Real calibrated hinges reveal `~65%` humeral axial skin lag and a true Calibrated Neutral Safe Pocket:** Even with exact calibrated elbow hinges, twisting the humerus `31..41 deg` externally away from resting neutral (such as pointing forearms straight ahead for standing curls) leaves the upper-arm strap lagging behind by `~65%` (`14..37%` axial transmission), producing `+18/-16` to `+21/-25 deg` mirror offsets. Inside the calibrated neutral safe pocket (`|twist from neutral| <= 15 deg`, moderate bend, straight wrist, real arc sweep, non-seated), stationary bends carry genuine heading information with `0.00 deg` false pull on Couch Sit, PC Desk Sit, and the `085001` hanging-conversation trap.
4. **Independent four-way triangulation exposed four real arm biases in offline `ref_v4_3`:** Much of the apparent `6..25 deg` disagreement between high-SNR elbow acceleration and `ref_v4_3` turned out to be real desk-lock pinning, startup seed bias, high-G diffusion lag, and inward protraction bias in the old position-only offline reference itself.

Shipping these findings in two clean stages delivered:
- **Offline `ref_v4_4` (`SHARK @ 7f35757`):** Cut arm heading error against independent verified truth by **`-80%`** (`9.73 -> 1.98 deg` 56-checkpoint MAE; `10.74 -> 2.07 deg` continuous Equalized MAE, `8/8` arm wins), eliminated all four `ref_v4_3` failure modes, improved 3D hand closure (`3.458 -> 2.971 cm`), kept body slots `0..6` invariant (`<= 0.000004 deg`), maintained `0.000000 mm` bone stretch, and unmasked `19` newly observable arm slots (`46 -> 64`) across the `43`-capture corpus.
- **Live Server Arm v2 (`SlimeVR-Server @ 33dd4330c`, `SHARK @ 13620d2`):** Cut `43/43` arm MAE by **`-51.9%`** in Normal (`15.4528 -> 7.4352 deg`, `51W/1L >= 1 deg`, `dur10 -15,873.9 s` / `-73.5%`, starvation `20 -> 3`) and **`-42.5%`** in `Equalize @ t=0` (`7.0457 -> 4.0514 deg`, `29W/11L >= 1 deg`, `dur10 -7,590.3 s` / `-71.8%`, starvation `7 -> 1`), with **`0.000000 deg` exact body `0..6` invariance**, **`5.9289 <= 6.0 MiB`** lazy `BackgroundReferenceEstimator` arena (`0 B/tick`, `0 B/slice`), **`12.212 / 14.749 us/tick`** 50k soak, **`1,117/1,117`** JUnit PASS, and `Model: "pro"` **`APPROVE (0/0)`**.

---

## 2. How Nikki Unraveled the Arm Problem From First Principles

This section preserves the exact step-by-step logical arc that turned a frustrating Replay Viewer symptom into a clean, general physical architecture.

### Step 1: Fix the Microscope Before Diagnosing Live Tracking
The investigation started right after the `2026-12-16` 55-minute zero-reset wear capture (`rec_2026-12-16_174741`). Before touching live arm estimators, Nikki insisted on separating confirmed harness/reference bugs from experimental ideas and fixing the measurement microscope first:
- **Equalize lever-frame bug (`tools/RefSeededReplayRunner.java`):** Seeded post-mount strap levers were being injected into the pre-mount solver without rotating by `Ry(-m)`.
- **Offline arm reference freeze & mirror-peak leverage bugs (`tools/offline_pose_reconstructor.py`):** Optical controller freezes were slipping into zero-phase filtering, and Schur leverage was being evaluated across jumping mirror peaks.

Fixing both microscope bugs first ensured that Replay Viewer Equalize curves told the truth before any new arm math was judged.

### Step 2: Challenging Why Calibrated Arms Stayed Starved
Opening `174741` in the Replay Viewer, Nikki saw her left arm stay starved for most of the session even though she performed clean standing elbow bends and bent-elbow ski poses right at the beginning. When told that the live arm solver deliberately kept bent-elbow tracking locked off until a raised-arm forearm-distance cue unlocked it from scratch, Nikki immediately called out the architectural contradiction:
- Unified Calibration (Proportions, First-Time Setup, Auto-Mount) already solved her upper-arm mounting and strap offsets - and **Equalize** is supposed to start with calibrated geometry already known. Throwing away calibrated arm hinges and waiting for cold raised-arm discovery starved the exact poses users actually perform.
- Cold uncalibrated sessions still need safe fallback protection, but calibrated sessions must not cripple themselves by pretending calibration never happened.

In the same exchange, Nikki also caught a subtle biomechanical contradiction when asked what calibration movement arms need. When a raised shoulder-twisting motion ("goalpost-to-scarecrow") was suggested, she pushed back immediately: twisting the humerus around its own long axis is **where upper-arm skin lags the most** - and Unified Calibration already solved her existing captures without it. Bending the elbow sticks the forearm out sideways and breaks axial symmetry cleanly; moving bent arms naturally (curls, neutral-shoulder lifts, bent-elbow ski pose, short walk) excites 3D geometry without forcing axial biceps skin lag.

### Step 3: Spotting the 5-Minute Diffusion Bug & Structural Traps
A quick early prototype that blindly seeded zero arm twist immediately showed its flaws under visual inspection: pre-Wave-3 `023041` blew up and stayed stuck for minutes, and `174741` Right Arm exhibited two sharp post-sit/kneel spikes. Demanding fast raw-signal dissection exposed both a real shipping bug in `ArmHeading.kt` (an artificial `300 s` diffusion cap across long sits/kneels that caused both spikes) and three structural traps in the legacy arm path:
1. Unverified-plane erasure wiping seeded bend calibration whenever weak distance bins arrived;
2. `BackgroundArms` stalling whenever `BackgroundBody` chest heading went blind, ignoring live chest state;
3. Hardcoding `twist = 0` instead of carrying real calibrated strap twist.

Running an open-loop "measure-always" trace then exposed a striking visual clue: within any single relaxed posture, raw bent-elbow points clustered tightly, yet switching to straight-ahead curls produced sudden mirror-symmetric `+27 / -29 deg` jumps.

### Step 4: Peeling Away Code to 3D Triangle Geometry & 1D Matched Filtering
Looking at those posture jumps, Nikki asked two foundational questions:
1. **Is SHARK's chest correction causing the jumps?** Toggling Live SHARK Chest against Raw Stock Chest changed high-confidence points by `< 1 deg`, immediately ruling out chest corrections and pointing straight at raw upper-arm **biceps skin lag** (forearms rotating `~28 deg` externally while upper-arm straps moved only `~5 deg` relative to the chest).
2. **Forget the code - what is the actual 3D geometry during one clean elbow bend?**

Peeling every layer of code away left pure triangle geometry: a 3D shoulder point, a 3D controller point, known upper-arm and forearm lengths, and an upper-arm IMU whose gravity vector already pins tilt - leaving only **one unknown horizontal yaw (`0..360 deg`)** around vertical gravity. Nikki immediately recognized the 360-degree residual scan as a **1D matched filter / template fit**: sliding one unknown yaw phase across stacked frame snapshots until residuals cancel cleanly.

She also probed two subtle limits of that position-only triangle:
- **Why two mirror peaks survive (unlike GPS):** In GPS, one mirror intersection lies inside the Earth and is discarded instantly; on a human arm, both elbow-outward and elbow-inward poses are physically valid on a single frame, so distinct motion across poses is what shifts the mirror twin away while the true peak stays put.
- **Wrist twist vs. wrist tucking:** Forearm pronation/supination ("looking at your watch") preserves elbow-to-grip distance to `< 1 mm` by Pythagoras, whereas sideways wrist tucking or flexion acts like a ball joint with limits that position-only bend planes had no real way to detect beyond hoping it averaged out.

### Step 5: Pushing Back on Position-Only & Deriving the "GoPro / Crane Camera" Local Frame
At that point Nikki challenged the core premise of the old solver: **why was it throwing away controller 3D rotation and acceleration altogether?**

When initially told that controller rotation couldn't be used, Nikki pushed back cleanly. The historical reason arm code had stayed position-only was bare-hand optical hand tracking (whose wrist rotations were noisy/corrupted) - not a law of physics against 6-DoF VR controllers. That pushback triggered three linked first-principles insights:

1. **`omega = 0` IS still a signal:** Zero upper-arm angular velocity is not missing information; it tells you explicitly that zero rotation propagates down the humerus, so any controller motion you see is pure elbow or wrist motion.
2. **The "GoPro / crane camera mounted on the upper arm" local frame:** Picture strapping a camera onto the upper arm looking straight down at the elbow. In that local frame, constant whole-body translation cancels out, and the forearm + controller behaves like **a crane arm with a ball hanging on a string** (the wobbling wrist ball joint).
3. **Unlocking the 6-DoF controller as a zero-drift forearm IMU across the rigid elbow:** The classic two-IMU elbow physics (`Seel 2012/2014`, `Muller 2017`, `Laidig 2022`) and SHARK's own leg joint-acceleration law (`thigh <-> shin`) apply directly to VR - moved **off the shifting shoulder onto the rigid elbow**:
   - You do **not** need the wrist to stay permanently rigid. Comparing upper-arm and controller angular speed (`omega`) and acceleration tells you automatically *when* they move rigidly together vs. when the wrist wobbles independently.
   - Comparing upper-arm elbow acceleration (`a_arm` transported down to the elbow) against controller elbow acceleration (`a_ctrl` transported back along the forearm to the elbow) removes **chest yaw error, clavicle slide, shoulder protraction, strap twist, and biceps skin lag** in one stroke.
   - Because OpenVR optical streams stair-step and pose-predict (`30-45 Hz` velocity sawtooth spiking raw finite-diff acceleration above `300 m/s^2`), applying the **exact same linear zero-phase filter** to both streams crushes the sawtooth with `0.000 ms` relative phase lag (while hemisphere-aligning raw IMU quaternions before filtering eliminates `-q` double-cover sign flips).
   - Viewed like a **radar SNR trace**, the signal sits in chaotic noise when still or wobbling, then snaps onto one sharp heading line whenever clean motion produces high physical agreement.

### Step 6: Three Additional Physical Tools Derived Out Loud
From that same local-frame picture, Nikki derived three more physical mechanisms:

1. **The yaw-invariant "pen" wrist check (`f_ctrl`):** Imagine a pen sticking straight out of the controller back along the forearm centerline toward the elbow. Spinning the pen around its own shaft (pronation/supination - "looking at your watch") leaves that ray completely unchanged. If the wearer tucks or bends their wrist sideways, the pen points off-axis and immediately violates upper-arm length and gravity-tilt height checks - **detecting bad wrist posture even when arm yaw is wrong** (strictly yaw-drift-invariant), and acting as a mirror-free tie-breaker on raised poses without being misused as a standalone heading pull.
2. **Local `ZY` arc-sweep & bird's-eye top-down point-cloud projection:** Transform controller positions into the upper-arm local elbow frame (`(0, 0, 0)` at the elbow, neutral hinge plane `ZY`). Looking straight down along the humerus (**bird's-eye view**), a clean elbow bend projects onto a **single straight line** whose angle is the yaw error and whose perpendicular width ("thinness") measures wrist wobble. Requiring a real bend sweep (`phi_span`) inside the window immediately eliminates `95.5-99.7%` of static seated/desk noise.
3. **Non-sequential oscilloscope accumulation:** Inside that projection, time order does not matter. Like a triggered oscilloscope, you can score high-SNR vs. low-SNR regions across a rolling window, discard the low-SNR regions, and pool the surviving high-SNR points non-sequentially so consecutive windows converge smoothly even during slow step-by-step bends.

Nikki also predicted from physical intuition that **raising elbows high physically pulls the chest strap** and should be checked directly as a nuisance coupling - which measurements immediately confirmed (unilateral/high arm raises pull the chest strap and bias chest-anchored arm cues, while chest-free elbow acceleration stays completely immune).

### Step 7: Rejecting Ad-Hoc Sliders & Demanding Honest Quality Proof
When early exploratory labs returned a 15-slider multi-cue dashboard and then a jumpy bare-bones 1-second filter, Nikki pushed back cleanly:
- No hand-tuned magic sliders and no jumpy raw step filters - legs stay smooth because they use rolling multi-window smoothing, while a 5-minute smoother smears genuine fast drift (like Contain dancing).
- Test every physical quality signal cleanly on strictly **Equalized (`Eq0`, starting at exact `0.0 deg`)** sessions matching the Replay Viewer, prove in plain physics what actually separates high quality from low quality, and **explain the large (`5..25 deg`) disagreement against `ref_v4_3`** honestly before trusting any curve.

---

## 3. Four-Way Ground-Truth Dissection & Physical Discoveries

Auditing every equation, sign, coordinate frame, and filter operator - then triangulating **four completely independent physical yardsticks** in exact Viewer `Eq0` coordinates across `174741`, `062454`, `023041`, and `085001`:
1. **`psi_aSh`:** Controller-free upper-arm IMU vs. HMD/chest shoulder acceleration closure (zero controller input),
2. **`psi_C2`:** Chest- and shoulder-free elbow acceleration closure between upper-arm IMU and VR controller (zero chest input),
3. **3D Forearm-Sphere Closure:** Raw 3D geometry (zero acceleration, zero controller orientation),
4. **Real Kotlin `UnifiedCalibrationSolver` / `ContinuousMountingCalibrator`** on 27 sub-windows plus forward-walk arm-swing plane direction,

proved that the `5..25 deg` gap was **not** a sign, coordinate-frame, or filter-commutation error. It resolved cleanly into four foundational physical findings.

### Discovery 1: `3.0 / 4.2 Hz -> 1.5 Hz zpSVF4` Wrist-Compliance Amplification
Transporting controller acceleration backward along the `36-39 cm` forearm lever arm uses `K_ctrl = d2/dt2(F[R_ctrl])`. Because a human wrist is not rigidly bolted to the radius/ulna, wrist flexion/deviation and grip compliance inject `8.9..12.3 deg` median (`17.2..26.9 deg` p90) angular noise. Taking two time derivatives multiplies frequency noise by `f^2`, so `3.0-4.2 Hz` filters amplified `2-4 Hz` wrist wobble to `0.5..1.0 m/s^2` RMS, dragging correlation `r_xz` down to `0.66..0.83` and creating a `2..5 deg` mirror-symmetric bias (`+L / -R`).

Dropping both streams to a matched linear **`1.5 Hz zpSVF4`** filter rejected `2-4 Hz` wrist compliance while keeping voluntary arm translation intact - lifting `r_xz` monotonically across every single arm to **`0.90..0.97`** and cutting the wrist-flexion bias by `2.0..4.8 deg`:

| Session / Arm | `1.5 Hz zpSVF4` (`ctr->el` / `r_xz`) | `3.0 Hz zpSVF4` (`ctr->el` / `r_xz`) | `3.5 Hz 2xBut2` (`ctr->el` / `r_xz`) | `4.2 Hz 2xBut2` (`ctr->el` / `r_xz`) |
|---|---:|---:|---:|---:|
| `174741 L` | **`+0.02` / `0.960`** | `+1.16` / `0.922` | `+2.67` / `0.829` | `+2.92` / `0.794` |
| `174741 R` | **`-2.09` / `0.954`** | `-3.98` / `0.917` | `-5.39` / `0.833` | `-5.54` / `0.800` |
| `023041 L` | **`+5.16` / `0.931`** | `+6.50` / `0.880` | `+7.99` / `0.797` | `+8.20` / `0.760` |
| `023041 R` | **`-6.58` / `0.904`** | `-8.86` / `0.829` | `-10.96` / `0.711` | `-11.33` / `0.665` |
| `062454 L` | **`+2.99` / `0.941`** | `+5.08` / `0.891` | `+7.00` / `0.783` | `+7.26` / `0.742` |
| `062454 R` | **`-1.07` / `0.941`** | `-2.88` / `0.880` | `-3.53` / `0.762` | `-3.26` / `0.719` |

*(Optical-vs-IMU time lag was also directly tested via `-50..+50 ms` Y-acceleration sweeps and falsified as a root cause: global lag sits at `-2..+4 ms` on 6/8 arms and shifts yaw by only `0.00..0.37 deg`.)*

### Discovery 2: Three Causal Physical Guards (VQF Circling Lag, Deep In-Place Gestures, Pre-Sit Holdoff)
Visual auditing of continuous `Eq0` curves uncovered three clean physical edge cases, each solved with a principled causal guard and zero blind-clip regressions:
1. **Sustained-turn VQF `tauAcc` circling guard:** Continuous unidirectional room circling creates sustained centripetal acceleration that leaks into VQF's `~4.2 s` gravity estimator and tilts the upper-arm virtual vertical. A causal `4.2 s` centripetal EMA paired with a `6.0 s` recovery envelope cut `174741` `0:45-2:00` circling peaks (`11.1 / 9.5 -> 4.9 / 6.1 deg`) while sparing `062454` Contain alternating dance.
2. **Deeply-bent in-place gesture guard:** When the body is nearly stationary (`1 s` and `4 s` translation speed low) and the elbow is deeply bent (`> 75 deg`), small forearm gestures lack translational SNR. Gating them eliminated the `023041` `~10:00` Right Arm dip (`MAE 4.83 -> 1.17 deg` in prototype; `10.61 -> 2.25 deg` in live Java, `-78.8%`) without touching bent-elbow walking or raises.
3. **Zero-lag `2.0 s` pre-sit confirmation holdoff:** Pruning the trailing `2.0 s` unconfirmed pre-latch target only when seated/lying confirms eliminated the `174741` `466..482 s` pre-sit couch jump (`+2.41 L / +6.48 R -> 0.00 / 0.00 deg` in prototype) and held `0.00 deg` across Couch Sit, PC Desk Sit, and `085001` hanging conversation.

### Discovery 3: `~65%` Humeral Axial Skin Lag & The Calibrated Neutral Safe Pocket
Nikki pushed back on early bend-plane tests that assumed elbows bend strictly along tracker `+Z`: never judge stationary bends without reconstructing the wearer's real calibrated upper-arm hinge, and never compare against an unfairly uncalibrated old arm solver.

Re-running clean committed Java calibration (`c6108798a`) on Nikki's real preceding setup capture (`autocalib_setup_2026-12-16_174504`, recorded 61 s before `174741`) proved two decisive facts:
- **`174741` Equalized (`t = 0`) already carried `174504`'s real calibrated upper-arm hinge** within `+0.87 deg L / -0.23 deg R`. Even with the exact calibrated hinge applied, `309..313 s` (two standing bends) still read `+18.17 L / -16.32 R deg` and `390..417 s` (bicep curls) still read `+21.39 L / -25.20 R deg`, while wrists stayed straight (`4.3..12.3 deg`).
- **The physical cause is humeral external rotation under `~65%` axial skin lag:** Nikki's calibrated resting neutral elbow plane points `+33.25 deg` inward (L) / `+22.59 deg` inward (R) in chest frame. During both `309..313 s` and `390..417 s`, her forearms pointed straight forward/slightly outward (`31..41 deg` external humeral rotation from neutral). Across all 8 arms in all 4 sessions, upper-arm skin IMUs transmitted only **`14..37%`** (`34.8% L / 34.1% R` on `174741`) of axial humeral rotation (**`~65%` axial skin lag**). That `65%` lag over `31..41 deg` predicts `+26.5 / -20.3 deg` (`309..313 s`) and `+21.0 / -20.9 deg` (`390..417 s`) directly from first principles.
- **Why causal skin-lag compensation was rejected (`NO-GO`):** While a causal skin-lag term collapsed `309..313 s` and `390..417 s` errors, it coupled `~66%` of chest heading error directly into arm yaw and broke the `085001` hanging-conversation trap (`0.00 -> 7.39 deg` pull).
- **The Calibrated Neutral Safe Pocket (`GO`):** Inside `|rotation from calibrated neutral| <= 15 deg` (paired with low elevation `<= 40 deg`, moderate bend `48..108 deg`, straight wrist `<= 22 deg`, thin arc `<= 0.12`, moderate sweep `18..75 deg`, active non-seated posture, and multi-sample coherence), rigid-hinge bend error collapses to `3.5..7.0 deg` with **exact `0.00 deg` pull** on Couch Sit, PC Desk Sit, and `085001`.

In a strictly fair calibrated 5-method comparison (giving the Old Arm Method the exact same causal calibrated hinge, which cut Old Arm error nearly in half from `11.93` to `6.37 deg`), **New Combined (`1.5 Hz` Guarded Moving + Calibrated Safe-Pocket Stationary, `60 s` rolling pool)** beat even the Fairly Calibrated Old Arm Method on **`8/8` arms across all 4 captures**: **`4.39 deg`** overall MAE (vs `6.37 deg`), **`5.05 deg`** blind MAE (vs `7.50 deg`), **`3.58 deg`** checkpoint MAE (`p90 = 5.79` vs `14.52 deg`), **`0.00 / 0.00 / 0.00 deg`** settled trap pulls, and **`0`** worsened jumps.

### Discovery 4: Four Real `ref_v4_3` Arm Biases (and Legacy `AccTr`'s `2x` Self-Cancellation Bug)
Earlier diagnostic checks had partially hid the truth because legacy `AccTr` compared `a_imu` against `d2(p_sh + R_ref_b @ v_sh2imu)` - leaving `v_sh2imu` rotated by `ref_v4_3`'s own yaw and damping true error toward `ref_v4_3` by `~2x`. Moving the lever arm onto the IMU side (`Ry(psi_aSh) @ (F[a_imu] - d2(F[R_arm]) @ v_sh2imu) == d2(F[p_sh])`) gave an unbiased, controller-free shoulder-acceleration yardstick that snapped onto chest-free `1.5 Hz` `psi_C2` within `0.18..1.91 deg` on 7/8 arms - and proved four distinct failures in offline `ref_v4_3`:
1. **`174741` Late `R_Arm` PC-Desk Pinning (`~10-14 deg` wrong):** During the 8.4-min PC desk sit (`2664..3165 s`), `ref_v4_3` had an unobserved chest (`3.0% obs`, `sig = 14.9 deg`) yet trusted static desk-resting controller triangles (`96.4% obs`), pinning `R_Arm` flat near `+0.4 deg` while five independent checks proved `-7..-14 deg` real drift by Bracket #3.
2. **`062454` (Contain) Wrong `t = 0` `L_Arm` Seed (`+13..+18 deg`) & High-G `R_Arm` Lag (`-12..-15 deg`):** `ref_v4_3` seeded `L_Arm` at `-6.0 deg` instead of `-19..-21 deg`, and its calm static diffusion (`q_arm = 0.30 deg/sqrt(s)`) lagged `-12..-15 deg` behind real high-G VQF drift during `15-20 min` dancing.
3. **`023041` Mirror-Symmetric Inward Protraction Bias (`~5-9 deg`):** Rigid-shoulder 3D closure pulled `ref_v4_3` inward (`L` too `+`, `R` too `-`) across both `rc = 0` and `rc = 1`.
4. **`085001` Complete Arm Blindness (`0.0% obs_yaw`):** `ref_v4_3` stayed blind near `0 deg` and missed the genuine `-22..-24 deg` pre-Fix-F `stance_dy` yaw-reset offset at `rc = 1` (`8.272 s`) - confirmed independently by both unbiased `psi_aSh` (`-20.5..-26.8 deg`, `r = 0.97..0.99`) and `1.5 Hz` `psi_C2` (`-19.6..-30.7 deg`, `r = 0.91..0.97`).

---

## 4. Shipped Results: Offline `ref_v4_4` & Live Server Arm v2

### 4.1 Offline Reference `ref_v4_4` (`SHARK main @ 7f35757`)
Promoted `tools/arm_hmm_v4_4.py` into Pass 2 of `tools/offline_pose_reconstructor.py` (`REF_ALGO_VERSION = "ref_v4_4"`, `ref_algo_hash = 03ee2324bf19`) alongside the `pro`-approved Bug #2 (`RefSeededReplayRunner.java` `Ry(-m)` lever frame) and Bug #3 (`offline_pose_reconstructor.py` freeze/leverage) fixes:
- **Three pure-physics upgrades (slots `7..8` only; Pass 1 arms and Pass 2 body `0..6` untouched):**
  1. Guarded `1.5 Hz zpSVF4` elbow-acceleration observations (`4.0 s` bins, `2.0 s / 0.5 s` micro-windows) with zero-hardcoding 2-pass `r_el_ctrl` calibration (Pass A pure yaw-invariant vertical-`Y` Cauchy IRLS recovering `c_hat` blindly, Pass B full-3D refinement), fused as the primary chest-free anchor inside the circular `S^1` Forward-Backward HMM with non-collinear forearm-sphere closure as a reduced supplement.
  2. High-G motion-aware arm diffusion `q_bin = hypot(0.30, 5.0 * ex1g_rms)` - preserving exact `0.30 deg/sqrt(s)` on calm clips while smoothly lifting to `1.3..3.3 deg/sqrt(s)` during high-G dancing (`062454`).
  3. Static desk / parked posture / low-speed / collinear gating so dead-still gaps (`174741` Couch & PC Desk) stay honestly at `0.00%` `obs_yaw` with widening `+-1 sigma` uncertainty ribbons.
- **Verified scorecard (`SHARK @ 7f35757`, `Model: "pro"` `APPROVE 0/0`):**
  - **Accuracy vs. Verified Truth (4 controller clips, `8/8` wins):** 56-checkpoint MAE **`9.73 -> 1.98 deg` (`-79.6%`)**, `p90` **`21.26 -> 4.14 deg`**; continuous `Eq0` MAE **`10.74 -> 2.07 deg` (`-80.7%`)**; unwrapped reset-free MAE **`3.67 -> 1.95 deg` (`-46.9%`)**; 3D hand closure median **`3.458 -> 2.971 cm`**.
  - **All four `ref_v4_3` failure modes eliminated:** `174741` PC Desk `obs_yaw` `96.01% -> 0.00%` & Bracket #3 MAE `12.29 -> 1.10 deg`; `062454` `t = 0..40 s` `L_Arm` MAE `20.65 -> 1.14 deg` & `15-20 min` `R_Arm` MAE `9.48 -> 2.74 deg`; `023041` signed bias `+7.31 L / -9.30 R -> +0.21 L / -0.19 R deg`; `085001` `obs_yaw` `0.0/0.0% -> 72.1/47.1%` & MAE `22.14/23.62 -> 2.20/2.38 deg` (with `0.06 / 0.00 deg` drift span during the hanging conversation trap).
  - **Invariance, No-Controller Safety & Full Cache Mirror:** Body `0..6` max diff `<= 0.000004 deg` (Normal body MAE `6.2481 == 6.2481 deg` across `294` slots); `105837` no-controller control `0.0% / 0.0%` `obs_yaw`; `65/65` `.ref.npz` rebuilt & SHA-256 mirrored identically across Windows and DGX Spark (`49.80 GB`, `0` NaN/Inf, `0.000000 mm` stretch), unmasking `19` newly observable arm slots (`46 -> 64`) across the `43/43` corpus; `112/112` `tools/` pytest PASS.

### 4.2 Live Server Arm v2 (`SlimeVR-Server alpha/v2 @ 33dd4330c`, `SHARK main @ 13620d2`)
Implemented the complete live Kotlin/JVM engine (`BackgroundArmV2.kt` + `BackgroundArms.kt` / `BackgroundReferenceEstimator.kt` / `ArmHeading.kt` / `HeadingActuator.kt` + `UnifiedCalibration` `c_hat` / `armCalMask` / `u_arm` handoff & persistence):
- **Channel A (`1.5 Hz zpSVF4` Guarded Elbow Acceleration):** Zero-phase matched filtering of upper-arm IMU and `G1/G2`-despiked 6-DoF VR controller streams inside a `4,096`-slot (`81.92 s @ 50 Hz`) ring, protected by Guard 1 (VQF circling EMA), Guard 2 (deeply-bent in-place gesture guard), and Guard 3 (zero-lag `2.0 s` pre-sit holdoff & sit park), plus optical-jitter and stride-invariant burst-decay fixes.
- **Channel B (Calibrated Neutral Safe-Pocket Stationary Bend Plane):** Uses the real calibrated upper-arm hinge (`armCalMask` from `UnifiedCalibration`, or causal online calibration after confident moving bent frames - never blind `twist = 0`) strictly inside the neutral safe pocket (`|ax_twist_cal| <= 15 deg`, `ua_tilt_max <= 40 deg`, `48 <= phi_med <= 108 deg`, `wrist_err <= 22 deg`, `18 <= phi_span <= 75 deg`, `thinness <= 0.12`, active non-seated, rigid 6-DoF controller).
- **Short `60 s` Rolling Non-Sequential High-SNR Pool & Delivery:** `60 s` (`tau_forget = 40.2 s`) 4-iteration Cauchy-IRLS pool replacing 5-minute smearing, paired with the `ArmHeading.kt` `300 -> 3600 s` diffusion-cap fix and smooth steady-state slew limiting (`<= 1.8 deg/s` locked, prompt high-`z` cold acquisition).
- **Clean Fallbacks & Strict Isolation:** Optical bare-hand tracking falls back cleanly to legacy position-only Ch1 (`V_SCH25_SCL` + `V2_MIRAGE`); lying-down mode keeps shipped `LyingArmResult` untouched; `0/1/2` arm IMU x `0/1/2` controller independence and `armEpochLeft`/`armEpochRight` remain intact.
- **Verified `43/43` Release Scorecard (`33dd4330c` / `13620d2`, `ref_v4_4`, `7,657,457` frames / `13.40 hr`):**
  - **Normal (`etalon/baseline_shark_v2.json`):** Overall `43`-cap MAE `7.8936 -> 6.4603 deg` across `358` slots; **body `0..6` exact unchanged `6.2481 deg`** (`0.000000 deg` invariance across `294` slots); **arm `7..8` MAE `15.4528 -> 7.4352 deg` (`-8.0175 deg` / `-51.9%`, `51W/1L >= 1 deg`)**, arm `dur10` **`-15,873.9 s` (`-73.5%`)**, arm starvation **`20 -> 3`**, `0` NaN/lockups/flips, `maxLiveStretch = 0.000520 mm`.
  - **`Equalize @ t=0` (`etalon/baseline_shark_v2_eq0.json`, `ref_canonical`):** Overall `43`-cap MAE `2.5365 -> 2.0012 deg` across `358` slots; **body `0..6` exact unchanged `1.5550 deg`** (`0.000000 deg` invariance across `294` slots); **arm `7..8` MAE `7.0457 -> 4.0514 deg` (`-2.9943 deg` / `-42.5%`, `29W/11L >= 1 deg`)**, arm `dur10` **`-7,590.3 s` (`-71.8%`)**, arm starvation **`7 -> 1`**, `0` NaN/lockups/new flips, `maxLiveStretch = 0.000463 mm`.
  - **Runtime, Memory, Hygiene & Review:** Lazy `BackgroundReferenceEstimator` arena **`5.9289 <= 6.0 MiB`** (`6,216,889 B`, `0 B/tick` ingest, `0 B/slice` solve, max array `360,000 B < 512 KiB` G1 humongous cap); standalone Tier-2 50k soak **`12.212 / 14.749 us/tick`** (`0 B/tick`, `0.000000 mm` stretch); **`85` JUnit suites (`1,117/1,117` PASS)** incl. `ArmV2ElbowAccelAndPocketTest.kt`, `spotlessCheck` PASS; `check_architecture.py --check-codemap` PASS (`259/259` classes, max `2,869 B < 7,000 B`, `Ref$ = 0`, `API 26 = 0`, `CODE_MAP.md 494/494` fresh); `--calib-eval` bit-exact (`-Xmx128M` `0.07 < 6.0 MB`); `27/27` CMU SIL PASS; `12/12` `check_user_proportions` PASS; independent `Model: "pro"` PR review + hunk re-review **`APPROVE (0/0)`**.

---

## 5. Confirmed Physical Walls & Closed `NO-GO`s (Do Not Repeat)

- **2-DOF `Muller`/`Laidig` `omega` as a primary controller arm cue (`NO-GO`):** Real 2-DOF wrist flexion/deviation lives directly perpendicular to the forearm bone axis (`14.2-20.3 deg` MAE) and inherits 1-for-1 biceps skin lag (`+16.7 / -13.7 deg` on `309..313 s`). Rigid 3D `omega` agreement works only as an opportunistic rigid-swing quality/bonus signal, never as a primary bent-elbow solver.
- **Standalone "pen" ray heading pull (`NO-GO`):** Fitting controller grip axis from random startup poses is too noisy for standalone heading updates (`17-25 deg` MAE at shallow tilt). Keep the pen ray strictly as a yaw-invariant soft wrist-straightness quality gate and raised-arm mirror tie-breaker.
- **Online causal biceps skin-lag compensation (`NO-GO`):** Compensating axial skin lag across wide external humeral twists couples `~66%` of chest heading error straight into arm yaw and breaks the `085001` hanging-conversation trap (`0.00 -> 7.39 deg`). Use the calibrated neutral safe pocket (`|twist| <= 15 deg`) instead.
- **Stationary-elbow curls & overhead clavicle-rise blind spots (honest `HOLD` walls):** During stationary-elbow curls (`174741` `309..313 s`), wrist acceleration noise exceeds true elbow acceleration (`a_wrist_err / a_el = 1.43 L / 1.24 R`), and during `140..153 deg` overhead raises (`023041 W6 R`), clavicle rise + deltoid STA break rigid-shoulder geometry. Both are genuine observability boundaries that must hold cleanly rather than force updates.
- **Blind `twist = 0` arm seeding & rigid chest-to-shoulder acceleration (`NO-GO`):** Hardcoding zero twist destroys uncalibrated sessions, and rigid chest-to-upper-arm acceleration inherits `-16..+22 deg` clavicle-slide bias. Always require real calibrated hinges for Channel B and keep arm acceleration anchored across the rigid elbow (`Channel A`), not the shoulder.

---

## 6. Prior Art Attribution

The underlying rigid-body, elbow, and upper-arm biomechanics laws referenced and built upon in this work belong to their original authors (see [references/REFERENCES.md](../../references/REFERENCES.md) for full verified citations): `Seel, Schauer & Raisch (2012/2014)` (magnetometer-free joint-center acceleration & hinge kinematics), `Muller et al. (2017)` and `Laidig, Weygers & Seel (2022)` (2-DOF elbow IMU kinematics), `Tolani, Goswami & Badler (2000)` (analytical upper-limb inverse kinematics), `Wu et al. (2005)` (ISB upper-limb conventions), `Morrey & Chao (1976)`, `An et al. (1984)`, and `Van Roy et al. (2005)` (elbow carrying angle), and `Cutti et al. (2005/2006)` (humeral axial soft-tissue artifact).
