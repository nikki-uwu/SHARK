# What worked on people wearing sensors?

[Answers by observation](answers.md) | [Legs](legs.md) | [Arms](arms.md) | [Sensor location and uncertainty](inference.md)

**Yes, people have measured improvements on human volunteers.** The most transferable result for the legs comes from asking the wearer to move a straight leg sideways, then using a different movement to identify the bend direction. For the arm, researchers can separate bending and rolling without a magnetometer when they measure the forearm directly. A handheld controller adds the wrist to that chain. For estimating where a sensor sits on the body, the clearest controlled improvement here required video of the moving body.

The figures below belong to the cited experiments. None compared against SHARK. RMSE means root mean square error. A mean offset, an error in range of motion and a repeatability difference have different meanings.

## 1. Which calibration movements have improved knee angles?

[OpenIMUs, sections 2-4](https://www.mdpi.com/1424-8220/22/9/3259) used 11 adults wearing 17 Xsens Awinda units at 60 Hz. Ten Vicon cameras followed 54 markers on anatomical landmarks at 120 Hz. Both methods used a musculoskeletal model allowing three knee rotations. Each task started with five seconds standing, sitting, extending and bending each knee, standing again for three seconds, then three sideways swings per leg while keeping knee and ankle still. Tasks included a barefoot 10 m walk, 10 s treadmill running and stairs.

| Calibration | Walking knee flexion RMSE | Adduction | Internal rotation |
|---|---:|---:|---:|
| M0. Static, sensors assumed aligned with the pelvis | 7.8 deg | 7.4 deg | 8.4 deg |
| M1. Use sideways swings to align adjoining sensors | 4.1 | 2.8 | 6.3 |
| M2. Use dominant rotation axes from rising and walking | **2.3** | 6.1 | 4.6 |
| M3. Combine the two | 3.9 | **2.1** | **4.3** |

[Table 1, walking rows](https://lirias.kuleuven.be/retrieve/dc783c7e-20d1-466f-9ef6-04b13873f8ee#page=7). The paper separately summarizes the **average offset** in frontal and transverse knee angles during walking as 8, 6, 4 and 2 degrees. M3 did not win every comparison. For running adduction it gave 5.6 degrees versus M1's 4.7. Reattaching the sensors was not tested.

**The calculation.** In M1, a nearly stationary knee lets the thigh and shin turn together. Find their relative rotation around gravity by matching angular velocities. For horizontal shin and thigh rates s and t, an equivalent least-squares angle taking s to t is

    yaw = atan2(sum(up dot (s cross t)), sum(s dot t))

This is a right-handed mathematical rotation about up. In SHARK's right, up, back axes, negate it when reporting right-positive yaw. Reversing the source and target also reverses the sign. Small horizontal rates or a moving knee invalidate this shortcut. M2 uses principal component analysis to align the dominant rotation with the side-to-side axis, using sit-to-stand for torso and pelvis and walking for the thigh. Initial tilts use gravity. Common facing in the stand remains an assumption.

**Difference from SHARK.** The existing [R6 calculation](../../scripts/unified-v3/runner/CalibMapResiduals.kt) uses relative angular-rate components and a cross-axis test as the knee bends. The isolated V3 change adds a flexion-dependent second projection. The human study gets a distinct relative yaw observation while the knee barely moves. Its controlled swings cannot simply be presumed in Nikki's ski and turning rows. The observation alone leaves common room yaw free.

The [public alignment routine](https://raw.githubusercontent.com/GiacomoDR25/OpenIMUs/ae7a348fdfb2a3898a06aedde56aad651636e58c/OpenIMUs_FC/OpenIMUs_AngAlign_v3.m) instead averages normalized directions around a rate peak and tests the two possible signs and zero. The formula above is our compact alternative. The [data builder](https://raw.githubusercontent.com/GiacomoDR25/OpenIMUs/ae7a348fdfb2a3898a06aedde56aad651636e58c/Data_Structure/OpenIMUs_CreateSensStruct_MVN_v3.m) derives rates from quaternion differences, possible with the recorded SHARK orientations. The paper describes walking for thigh PCA, but the [M2 thigh script](https://raw.githubusercontent.com/GiacomoDR25/OpenIMUs/ae7a348fdfb2a3898a06aedde56aad651636e58c/SegmentsCalibration/Femur_right_alignment_15.m) uses the sit interval. The [M3 driver](https://raw.githubusercontent.com/GiacomoDR25/OpenIMUs/ae7a348fdfb2a3898a06aedde56aad651636e58c/OpenIMUs_FC/OpenIMUs_FC_M3_v1.m) and [full-body placer](https://raw.githubusercontent.com/GiacomoDR25/OpenIMUs/ae7a348fdfb2a3898a06aedde56aad651636e58c/OpenIMUs_FC/OpenIMUs_Placer_v8.m) start with a shared pelvis correction before pairwise alignment. Treat the published protocol and the public snapshot separately.

## 2. How much does skin or fixation matter?

[The KneeKG comparison, sections 2.1-2.4 and Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC11505205/) enrolled 30 asymptomatic volunteers. After unusable recordings were excluded, 40 knees remained, 20 per side. The final count of distinct people is unspecified. Two pairs of 60 Hz Xsens DOT sensors tracked the same thigh and shin. One pair used elastic bands, the other the optical harness. Two 45 s treadmill intervals were bracketed by neutral poses. The comparison used ten cycles per knee against harness-based optical motion.

| Frame choice | Flexion RMSE | Side bending | Axial rotation |
|---|---:|---:|---:|
| Skin-mounted, original frames | 4.8 deg | 3.9 deg | 6.5 deg |
| Skin-mounted, constant frame corrections fitted to the optical answer | 1.9 | 1.5 | **4.1** |
| Harness-mounted, same reference-assisted procedure | 1.1 | 0.6 | **0.9** |

The best reference-assisted frame adjustment still left a much larger axial disagreement on skin. Its fit used the answer and is unavailable in standalone VR. A separate method minimized secondary angle excursions and initial flexion in each stream, including the reference, giving skin values 2.7 / 1.7 / 4.0 degrees. That changes the comparison axes. Neither comparison proves that the underlying knee had zero axial rotation. In SHARK, rewarding smaller secondary angles can similarly hide an error shifted to the shin.

## 3. Can the forearm roll while the upper arm bends?

[Laidig et al., equations 7 and 17 and sections 5.1-5.2](https://www.mdpi.com/1424-8220/22/24/9850) put Xsens MTw sensors on the upper arm near the elbow and the forearm near the wrist. Five adults supplied repeated axis estimates from ten-second windows. Limited upper-arm rotation allowed joint-axis direction and relative sensor yaw to trade places. Angle accuracy used **two adults**, 16 slow or fast trials of placing boxes or simulated drinking. Vicon anatomical landmarks supplied angle signs and zero offsets.

Their rate method fits two local axes and a relative yaw by driving the following residual toward zero, with all vectors in one frame.

    e = (upper-arm angular velocity - forearm angular velocity)
        dot unit(bend axis cross forearm roll axis)

Bend and roll are both allowed. Only movement outside their span is penalized. Near-parallel axes make the calculation unreliable. Their separate **rotation-based** six-axis method gave mean trial RMSE of 2.1 degrees for bending and 3.7 for forearm rotation, compared with 2.3 and 3.6 using carefully calibrated nine-axis sensors with magnetic heading. This shows comparable accuracy without magnetic input in those trials. The formula above is the angular-rate alternative.

SHARK uses a held controller beyond the wrist. [The calibration code](../../scripts/unified-v3/runner/CalibMapResiduals.kt) already estimates a 3D controller-to-elbow vector at lines 2019-2028. It does not have a dedicated forearm sensor. The two-axis relation transfers only while the wrist and grip make a reliable rigid link. Use relative orientation to test the axis and optical position to check whether the point traces the predicted arc. A moving wrist can violate that model.

## 4. Does changing where we track the upper arm help?

[Warner and Heller, sections 2-4](https://eprints.soton.ac.uk/505073/2/1-s2.0-S0021929025004051-main.pdf#page=1) studied 13 wheelchair users, 26 arms. With the arm raised sideways and elbow bent at 90 degrees, participants rotated inward three times. Twelve upper-arm skin markers per side and wrist markers were tracked optically at 100 Hz.

A rigid fit to all the skin markers measured 76.0 degrees of rotation range against 124.7 using the upper-arm and forearm plane. Restricting the fit to markers near the elbow gave 98.5 against 124.4. The range shortfall fell from **48.7 to 25.9 degrees**. The first part of the movement still disagreed. The comparison used an indirect forearm-plane reference, with no bone pins or handheld controllers.

This supports testing lower lateral or posterior placement while retaining a stable attachment. It does not justify a universal skin multiplier. In [SHARK's earlier arm study](../../../../results/research/UPPER_ARM_PHYSICS_AND_FOREARM_IMU_STORY_20261217.md), a causal skin correction imported chest error and pulled a quiet arm 7.39 degrees on 085001. The guarded elbow-acceleration and neutral bend cues reduced four-clip mean absolute error from 6.37 to 4.39 degrees against an offline model. Those are different quantities.

## 5. Can we recover where the board is, in centimeters?

**With an external view, approximately.** [VAIC, Tables 1 and 4, Appendix C](https://arxiv.org/pdf/2612.35134) fits a moving surface, local mount and sensor world alignment. [TotalCapture](https://cvssp.org/projects/totalcapture/TotalCapture/TrumbleBMVC2017.pdf#page=7) contains five people wearing 13 Xsens units. The authors retained 478 ten-second calibration sequences from selected camera views. The location reference was manually annotated from multiple views, expressed as a point on the neutral body mesh.

| Input to the video-assisted fit | Sensor position RMSE | Correct segment |
|---|---:|---:|
| Orientation | 14.5 cm | 90.1% |
| Add agreement of sensor facing with the surface normal | 7.6 cm | 93.5% |
| Use orientation and acceleration without that prior | 10.7 cm | 91.6% |
| Use all three | 6.0 cm | 95.5% |

This measures blind localization anywhere on a mesh. SHARK already knows most tracker roles and lacks those videos. A weak casing-normal constraint is a plausible extra observation only if the housing really follows the local surface. The 6 cm result is no accuracy bound on Nikki's board.

**From inertial data, repeatability has been demonstrated.** [JointTracker, section 3.3, Tables 2-3](https://ore.eu/article/view/556) studied 25 adults on two walking visits with seven 60 Hz Xsens MTw Awinda units and 12 optical cameras. Its estimator matched adjacent joint positions and velocities, using zero-velocity detections. With board position x, velocity v, rotation W and fixed sensor-to-joint lever u, match x + W u and v + W' u from both sides. SHARK already matches joint accelerations. These lower-order constraints provide another way to check a model where trajectories can be estimated.

At sample 2,000 the estimated lengths differed between visits by 0.16 and 0.91 cm RMSE for the lower legs and 1.43 and 1.88 cm for the thighs. The optically estimated mounting positions themselves differed by 1.92 cm on average between visits. Repeated length estimates cannot establish absolute location of a particular board. That distinction is why matching a standing pose alone is insufficient.

[Full answers](answers.md) | [Source and assumption checks](coverage.md)
