# Upper-Arm Mounting & Proportions Dissection: Hand Tracking vs. Controllers (`rec_2026-11-28_103616.slimebin`)

**Capture:** `sessions_highrate/rec_2026-11-28_103616.slimebin` (`366.697 s` / `6.1 min`, `58,895` frames, `160.61 Hz`, `0` drops, `0` resets, build `009ea195`).
**Purpose:** Evaluate upper-arm (`L_UA`, `R_UA`) yaw mounting observability and arm bone-length calibration across Quest Pro optical hand tracking (`0..147 s`) versus Quest Pro Touch Pro controllers (`147..367 s`), including clean Ski Pose, deep biceps curls, chicken-dance flaps, and straight/half-bent exclusion boundaries.

---

## 1. Input Stream Characteristics: Hand Tracking vs. Controllers

- **Quest Pro Optical Hand Tracking (`0..147 s`, switch at `145.319..145.343 s`):** Streams hand XYZ at `~165 Hz` with `~5 mm` position jitter and `~50` transient tracking jumps `> 5 cm`, while hand/wrist rotations are frequently corrupted or discontinuous. Arm kinematics from hand tracking MUST treat the hand input as **XYZ position-only** and gate out jumps using predicted/calibrated forearm length.
- **Quest Pro Controllers (`147..367 s`):** Streams inside-out tracked 6-DoF poses with `0.6 mm` position jitter and `0` tracking jumps across the controller window.

---

## 2. Bent-Elbow Plane (`p_shoulder -> p_elbow -> p_hand`, Pure XYZ)

Using strictly pure XYZ geometry over the triangle `p_shoulder -> p_elbow -> p_hand` (zero hand-rotation dependency):
- **Clean Ski Pose (`4:50..5:15` / `~290..316 s`):** Bent elbows yield clean sagittal-arm plane observability with `std 1.1..3.4 deg`.
- **Deep Biceps Curls (`70-130 deg` elbow flexion):** Reliable plane orientation with `std ~4 deg`.
- **Chicken Dance Flaps:** Preserves the same mean plane orientation while carrying higher `~10 deg` flapping jitter.
- **Synthetic Mounting Recovery Check (`+15 deg` `L_UA` / `-15 deg` `R_UA`):** Recovers to `0.01 deg` differential accuracy on both Quest Pro controllers and optical hand tracking once the forearm-length gate drops optical `> 5 cm` tracking jumps.

---

## 3. Hard Physical Exclusions & Failure Boundaries

1. **Straight / Low-Flexion Arms (`< 50-60 deg` elbow flexion):** The elbow vertex becomes nearly collinear with shoulder and hand (`56..89 deg` yaw blow-up); pure XYZ triangle geometry cannot resolve humeral axial roll.
2. **Half-Bent Palm-Up Curls (`45-60 deg` flexion):** Anatomical elbow carrying angle plus forearm pronation/supination shifts the apparent wrist/hand plane, injecting `25-35 deg` systematic yaw bias.
3. **Unaligned Arm World Yaw Drift (`AutoHeading` pre-convergence):** Without world yaw alignment on the upper arm tracker (`psi_L = -29 deg` observed in `103616`), world yaw drift aliases directly into perceived mounting offset.

---

## 4. Ground-Truth Strap Offset & Arm Proportions Verification

- **`OnlineTrackerPositionEstimator` Ground-Truth `L_UA` vs. `R_UA` Asymmetry:** Confirmed `L_UA` sits `1.5-1.7 cm` closer to the elbow than `R_UA` (`CH->L_UA uc_y = +15.49 cm` vs `CH->R_UA uc_y = +13.81 cm` in `etalon/README.md`), matching Nikki's physical strap placement notes.
- **Arm Bone Proportions Calibration:** Solved cleanly on both **controllers** (`rms 2.1-2.6 cm`) and **optical hand tracking** (`rms 1.8-2.2 cm`, reflecting the expected `+10 cm` wrist-center vs. controller-grip offset).

---

## 5. Verdict & Integration Path (`alpha/v1+`)

- **Immediate High-Value Win (`ContinuousMountingCalibrator`):** Adding a dedicated Ski Pose bent-elbow upper-arm solve (`L_UA` / `R_UA` lock) works identically with both Touch Pro controllers and optical hand tracking (`XYZ`-only + forearm-length jump gate).
- **Online Adaptation (`OnlineMountingEstimator` Future Queue):** Viable for continuous `L_UA` / `R_UA` mounting updates only when strictly gated simultaneously on:
  1. Elbow flexion inside `70-130 deg` (excluding `< 60 deg` collinearity and carrying-angle zone),
  2. Forearm-length consistency filter (rejecting optical hand-tracking jumps), and
  3. Settled `AutoHeadingRecovery` arm world yaw (eliminating `psi_L` drift aliasing).
