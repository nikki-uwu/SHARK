# Unified Calibration V3 | One body through the whole recording

[Isolated Kotlin trial](TRIAL.md) | [Microscope checks and negative results](DIAGNOSTICS.md) | [Earlier Auto-Mount study](../auto-mount/README.md)

**A tracker strapped to a shin has one place on that shin. The leg can move differently in a squat and in a step.** The calibration should find one attachment that explains both. When the evidence conflicts, we need to see where the discrepancy came from before letting a brief movement turn the hip or change the apparent shape of both legs.

I would keep walking in the calibration. I would also keep the saved proportions fixed throughout calibrated Auto-Mount. The useful change is to separate what the tracker measures from what we assume about a pose. A turning reach can reveal the position of a chest board even when it tells us very little about whether the chest should be level.

This is a design proposal. The [four-way test](TRIAL.md) changes two terms in the existing solver. Everything below that requires a new state, estimator or application path remains a proposal. The earlier microscope's **fixed-attachment revision 3** is an offline comparison and has a different purpose from Unified Calibration V3.

## Why start here?

- **Two similar-looking bends carry different information.** In 072519 the opening bend lowered the headset 69.6 cm and turned the hip about 2 degrees. The 15.10-17.40 s reach lowered it 74.6 cm and turned the hip about 95 degrees. The old chest-level assumption treated both as persuasive. Removing just the reach's contribution to that assumption shifted the applied hip 2.98 degrees left. On 062741 the fitted body was 2.73 degrees right of headset direction, yet only 0.04 degree from the direction the estimated neck traveled into the bends. A fixed yaw subtraction would treat these cases alike. [Motion and timing](../auto-mount/README.md#the-turning-reach)
- **The legs present another problem.** In all 17 ordinary fits the right thigh pointed farther right than the left. The median difference was 2.99 degrees. During travel, removing the knee alignment term narrowed the difference in all 17. Removing the off-axis angular velocity terms widened it in all 17. The solver is reconciling two competing descriptions of the same movement. A smaller difference alone cannot establish a better mounting. [Paired controls](../auto-mount/README.md#hip-and-leg-comparisons)
- **A perfectly fixed ankle can turn the pelvis.** With the recovered shin geometry, the unadjusted left ankle was 3.60 cm higher than the right in deep bends. Turning the whole body about vertical cannot change height. Turning the pelvis's local axes while it tips forward changes the socket heights. Under exact contact the fit turned those axes 5.26 degrees right while its room correction moved 1.62 degrees left. The resulting hip pointed farther right in every file than in ordinary Auto-Mount. [Height decomposition](../auto-mount/shin-lock/README.md#why-it-turns)

## What is allowed to move?

| Scope | Quantities | Rule |
|---|---|---|
| Person | Segment lengths, socket span, head and shoulder geometry | Load the calibrated profile before initialization. Hold all 13 dimensions fixed in Auto-Mount. Record which were measured, assumed or weakly constrained. |
| Stable wearing | One local board center and rotation per tracker, with one effective grip vector per stable hand-controller grip | Use the same values through standing, bends, steps, turns and reaches. Start a new interval only for a supported physical change. A software reset changes frames. |
| Recording | Initial yaw into the optical room for each sensor, uncertainty in timing and floor | Use native timestamps. Default to the observed clocks. Challenge a proposed shift on other movements before accepting it. |
| Over time | Connected segment orientations, root path, slow sensor yaw drift and small temporary deviations from measured pose | Use actual elapsed time. Start drift at zero so it cannot silently duplicate initial yaw. Charge every deviation against measurement uncertainty. |
| Contact interval | Position and height of a supported point, separately for each side | Estimate horizontal stationarity, vertical loading, heel motion and release separately. A slow shin alone cannot establish a stationary sole. |

In **Proportions**, let motion estimate well-supported dimensions. Solve a total before releasing its subdivisions. A change to ankle height can trade against unknown floor elevation in the vertical contact equation. Preserve a documented scale or height reference where needed. Keep a weak dimension at its supplied value and say why. First-time setup can use the same physical fit after tracker roles and polarity are resolved. It needs explicit branches for ambiguous assignments and missing devices.

## One geometric prediction per sensor

In room axes positive X is right, positive Y up and negative Z forward. Let U map sensor axes to that device's raw world, Y be a yaw rotation from that world to the room, C map sensor axes to its segment, and b be the board center in segment coordinates. A point v on that segment then has the following sensor-frame lever and measured segment orientation.

    W(t) = Y(initial yaw + drift(t)) U(t)
    observed segment rotation = W(t) transpose(C)
    board-to-point lever u = transpose(C) (v - b)
    point acceleration = smooth(Y(initial yaw + drift(t)) a_raw(t)) + D2(W(t)) u

Here a_raw is gravity-removed acceleration already expressed in the device's raw world. D2 applies the same linear smoothing band as the acceleration comparison, then takes a second time derivative. If yaw changes appreciably, differentiate the whole aligned rotation. Break the operation at data discontinuities. Geometry uses unit rotations.

For a shin, write p for pivot-to-board and E for pivot-to-knee in board coordinates. The two levers are -p and E - p. Contact, transport to the knee, and conversion for export should agree on these vectors. A fast-band lever that better predicts acceleration but contradicts the static offset is evidence about the model. Keep it as a separate diagnostic until it can predict new motion.

The full proposal fits a connected trajectory with fixed lengths. Predict each board position and compare its filtered acceleration with the measured acceleration. Penalize the small 3D rotation needed to reconcile each segment pose with the board observation. Alternatively, a smaller first prototype can match the transported joint acceleration from neighboring boards. These are two calculations using the same measurements. Adding their costs as independent observations would give those measurements extra weight.

## Order of the fit

1. **Keep the signal chain that is already understood.** Preserve tracker role and polarity checks, raw packet times, repeated sample detection, full optical rotations, validity by channel, reset boundaries and the quiet stand. Keep the existing 3.5 Hz body, two-pass 4.2 Hz lever and 1.5 Hz arm bands as controls. Mask only affected equations and their filter tails. A bad controller interval need not lose both legs.
2. **Estimate geometry in each board's own axes.** For a short interval with convincing pivot support, compare native filtered acceleration with D2(U) p. Rotating around only one axis leaves the lever along that axis weak. Use swings and turns to excite the other directions. Fit the complementary joint from the other end of each segment. Enforce the configured length between them. Use independent bend and step checks before trusting either endpoint.
3. **Connect pelvis and trunk to the room.** Estimate neck position from the optical headset plus its rotated neck offset. Nikki's canonical vector in meters is [0, -0.0804, +0.1265]. Allow chest, waist and pelvis to bend in different planes, with weak smoothness between links. Separate twist about the local up axis from the heading projected on the floor, especially in a deep lean. Use dynamic neck and socket evidence for yaw. Keep the headset direction as an explicit starting convention.
4. **Fit functional joint axes with their uncertainty.** Use repeated flexion in each board frame. Test the relative angular velocity and orientation residuals together across flexion, loading, movement direction and speed. A fault that repeats only during turns first widens that phase's model uncertainty. Add a shared flexion-dependent correction only if it transfers to omitted bouts. The attachment stays fixed. Near extension the knee's bend direction is poorly determined. Keep the continuous solution branch and expose the uncertainty.
5. **Add contacts without allowing height alone to calibrate twist.** For a first controlled test, hold the accepted pelvis attachment, socket vectors and yaw history fixed during vertical refinement. Compare free and protected fits, with and without separate height terms. Report actual site errors before projection, the angular correction and displacement needed to close, and the error again after export. A projected pose can satisfy its constraint by construction. The price paid by the rest of the body is the test.
6. **Bring in both arms.** Start each shoulder at its chest-rotated offset from the same neck. Use one shoulder and elbow path for both position and acceleration. Estimate the elbow again from controller position plus controller rotation times an effective grip-to-elbow vector. Test vertical separation between arms first because common yaw cancels. Use bent-elbow sweeps to refine supported directions. A wrist, shoulder and upper-arm strap can all move. Release one at a time and require predictions on another gesture before allowing arm evidence to turn the torso. A controller center is not a measured wrist.
7. **Refit together and revisit early poses.** Use the whole recording for the final fit, including walking. Let later motion refine the mounting used at the opening stand. Preserve alternative sign branches until an observation separates them. If a direction remains ambiguous, retain a verified same-wear value or mark the estimate provisional. Report the specific missing observation and affected tracker.

### What would identify the pelvis?

The first new diagnostic I would build is the vector between the hip sockets. Estimate acceleration at the two sockets from the respective thigh boards. In the pelvis board's axes, let c point from left socket to right socket.

    right socket acceleration - left socket acceleration = D2(W_pelvis) c + error
    length(c) = configured socket span

Translation cancels. Rotations around different axes can constrain the direction of c. Translation alone cannot, and a single rotation axis can leave a component undetermined. The configured span of 25.74 cm is a profile assumption. Recheck sensitivity to it. This equation is the difference of the socket equations and carries no extra independent evidence on top of them. Fit on some movements and test on others, with no reuse of the test turns to align the thigh yaws. A transverse axis still needs an up or pitch convention.

## How to set the weights and tell when the answer is uncertain

Estimate short-term measurement noise from repeated valid quiet and moving samples. Separately estimate how much the ideal body model misses on independent repetitions matched by pose and speed. Express each error in its physical unit first. Scale by the combined uncertainty of its contributing signals, including shared board or controller errors. Estimate cross-component covariance from training bouts, and fall back to a simpler common model if there is too little data. Keep robust loss for isolated outliers. Balance repeated poses by effective independent time and report how much weight each motion actually received. A thousand filtered samples of one hold are not a thousand independent measurements.

With rotations, timing and robust weights fixed, solve the genuinely linear least-squares variables such as unconstrained contact positions analytically or by QR. Keep lengths, unit-vector constraints, active bounds and rotation updates in the constrained problem. Eliminate local trajectory increments in a sparse, time-ordered solve. Recompute robust weights between fits. Compare several plausible starts. This applies [variable projection](https://www.nist.gov/publications/variable-projection-nonlinear-least-squares-problems) only to separable variables.

Move each disputed angle or offset across a range while allowing the other quantities to refit. Plot how much the **data alone** object, then add prior costs separately. Check weak directions of the reduced Jacobian and repeat after withholding whole movements. Flat costs, multiple branches, a change that migrates into end drift, or inconsistent estimates across bouts all limit confidence. Report resolution per component in degrees or centimeters. The 17 correlated recordings cannot calibrate a population-wide confidence interval.

## What reaches the skeleton?

Keep the existing isolated capture, asynchronous solve, binding and confidence checks, polarity and swap handling, and per-tracker fallback. Export the accepted physical orientation as a left room correction and a right local mount. Translate it through the existing stand convention and verify the reconstructed product at the opening frame, a bend and a later step. Include the skeleton's local shin pitch. Use compatible physical lever arms for the position estimator and report any difference from its retained or polished estimates. Verify fallback flags, prior ownership and reset transport.

Compare fitted board geometry, applied bone rotations, post-processed joint positions and displayed board location separately. A calibration recording ends before application unless a second recorder covers it. In this set two historical live captures actually contain the transition. They used different builds and profiles. [Recorded-pose checks](../auto-mount/kb/NOTES.md)

## Relevant precedents

[Taetz, Bleser and Miezal](https://arxiv.org/abs/1606.03754) combined attachment and movement estimation in a sliding-window lower-body study. [Kok and colleagues](https://arxiv.org/abs/2102.02675) studied relative pose observability in moving inertial chains. [Hinge-axis identification](https://www.mdpi.com/1424-8220/20/12/3534) and [two-axis joint calibration](https://www.mdpi.com/1424-8220/22/24/9850) offer useful comparisons. The latter was tested on elbow motion. These results motivate the checks. They do not establish Nikki's anatomical heading, foot contact or sensor positions.

[Return to the study](README.md) | [Diagnostic protocol](DIAGNOSTICS.md) | [Compare the tested changes](TRIAL.md)

