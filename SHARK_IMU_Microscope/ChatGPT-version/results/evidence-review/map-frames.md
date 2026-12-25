# Why the tracker heights differ in 011126

[Gemini figure 1](../../../gemini-version/results/plots/fig1_body_map_011126_and_17rec.png) | [ChatGPT placement figure](../figures/01_011126_board_placement.png) | [Both sets of estimates](../../SHARK_IMU_MICROSCOPE.md#recording-011126)

**Both maps are drawings of a neutral body. They answer different questions.** The Gemini drawing uses an effective vector from a selected nearby joint. The ChatGPT microscope fits one board location through both ends of a segment under fixed-length and posture constraints. Even within Auto-Mount, using the other end of the same board's estimated links can move a dot several centimeters. The biggest avoidable discrepancy I found in the drawing itself affects the **chest**. It does not explain the left-right difference between either the upper arms or the shins.

## Put the same zeros on both drawings

The following values are centimeters along a **straight, upright chain**. These are arithmetic conversions of the published 011126 vectors, rounded here to show their scale. No recording was refitted. The leg midpoints of both neutral drawings use knee 49.49, socket 90.94, hip-waist joint 94.94, waist-chest joint 114.46, upper chest 152.38 and head-height point 160.42. Shoulder 141.54 minus upper arm length 31.43 gives elbow 110.11.

Gemini labels zero as the ankle, draws a floor at -4 and uses the full 49.49 lower-leg length for the knee. ChatGPT labels zero as the modeled sole and places its mechanical ankle pivot 7.49 above it. The identical numbers for the knee hide these different endpoints. A constant shift of the entire figure cannot reconcile every joint.

| Board | Gemini diagram height | ChatGPT microscope height | What accounts for the difference? |
|---|---:|---:|---|
| Hip | 90.37 | 98.64 | Gemini takes 94.94 - 4.57 from the hip-waist pair. Its two socket estimates independently give 90.94 + 7.17 and 90.94 + 7.03, averaging **98.04**. Nearly all of this difference changes with the chosen lever. |
| Waist | 99.93 | 108.64 | Gemini takes 94.94 + 4.99. The microscope uses 17.7 above the socket midpoint. Compare the opposite joint and inspect how the waist moves relative to both neighbors before treating either height as measured. |
| Chest | 127.80 as drawn | 133.18 | The diagram combines a raw board vector with a body frame and a different reference point. Mapping the same vector to its intended point gives **138.24** under the upright convention. Neither number is physical ground truth. |
| Upper arms L / R | 121.57 / 124.90 | 123.84 / 125.94 | Gemini adds 11.46 / 14.79 to the elbow. This is 19.97 / 16.64 below the shoulder, versus 17.7 / 15.6 below it in the other fit. A smaller side difference remains after changing origins. |
| Thighs L / R | 60.21 / 61.88 | 60.09 / 59.59 | Gemini subtracts 30.73 / 29.06 from each socket height. Its own knee route gives 59.20 / 56.92. A consistent rigid thigh must reconcile both ends. |
| Shins L / R | 0.23 / 5.95 | 11.79 / 12.19 | Relative to their own pivots the offsets are 0.23 / 5.95 versus 4.3 / 4.7. The remaining 7.49 cm is the different drawn pivot level. That common shift cannot change the side-to-side difference. |

Gemini's upper-arm elbows are drawn 4 cm farther out and 2 cm back relative to each shoulder. This changes their horizontal coordinates. It does not change their height. The arm and leg chapters discuss the remaining differences in the measurements and fits.

**A check that holds the solver fixed.** Take Auto-Mount alone. Its 011126 hip board is 4.00 cm below the hip-waist joint on that edge. Converting to the socket-midpoint height gives zero. The two hip-to-thigh edges put that board 9.4 cm above the socket midpoint on average. Its waist board is 5.34 cm above the hip-waist joint on one edge and 5.88 below the waist-chest joint on the other. The same stored solve therefore places the waist at 100.28 or 108.58 on the straight chain. These are different effective vectors within one solution. Nobody has measured the board traveling those 8.30 cm.

The [Gemini plotting routine](../../../gemini-version/scripts/plots/make_stage4_plots.py) lines 92-177 and 211-216 takes the lower joint for both. [Its Auto-Mount conversion](../../../gemini-version/scripts/merge_and_compare_all17.py) lines 66-90 shows the two waist sources. [The other comparison](../../scripts/tree/scratch/nikki_scope_22/scope17/cross_am/compare.py) lines 47-58 uses the socket mean vertically for the hip and the upper pair for the waist. The hip depth differs for the same reason. Auto-Mount gives 5.4 cm behind through the spine edge versus 12.7 cm through the sockets, near the fixed fit's 13.4. The useful diagnostic is the disagreement among endpoints in the same board frame.

## Recheck the chest dot in both directions

The current [Gemini package README](../../../gemini-version/README.md) points to the Stage 4 plotting path. Its figure 1 front and side panels use the microscope, and the two overhead panels show microscope and Auto-Mount separately. The following issue applies to the **microscope chest position** in the drawing. It does not by itself invalidate the raw joint-acceleration fit, the numerical rotation comparison or the arm positions.

1. In [Stage 2](../../../gemini-version/scripts/stage2/run_stage2_arms_torso_all18.py) lines 688-693, the head-side point is the optical headset position plus the headset-rotated vector [0, 0, +12.65] cm, in right/up/back coordinates. The chest term uses the second derivative of the **board** rotation. Its fitted lever u therefore points from the board to that point in **board axes**. Lines 864 and 887 apply the neck length and shoulder drop afterward. The [ChatGPT torso estimate](../../SHARK_IMU_MICROSCOPE.md#what-the-bends-tell-us-about-the-torso) instead uses the lower point H + O [0, -8.04, +12.65] in its direct neck chain. H and O are the headset position and rotation.
2. Stage 2 lines 325-343 and 758-759 construct the bone rotation as the board rotation times M. Despite the label on the saved Euler angles, M takes vectors **from bone coordinates into board coordinates**. The map needs the inverse. The reference horizontal axes inherit quiet headset yaw through make_upright_mount, so this forward comparison is conditional. That yaw convention does not change neutral height. The supplied extrinsic xyz angles [164.91, -2.79, -177.75] degrees define M = Rz Ry Rx. The [published values](../../../gemini-version/results/data/all17_unified_results.json) for 12-20_011126 give u = [-0.85, 24.58, -6.03] cm.
3. [The plotted calculation](../../../gemini-version/scripts/plots/make_stage4_plots.py) lines 157-159 subtracts u directly from UC, the upper chest. This gives right/up/forward [+0.85, -24.58, +6.03] about UC. It skips both the frame conversion and the reference-height distinction. The drawing therefore shows 152.38 - 24.58 = **127.80 cm**.

For a reproducible direction check, the rotation matrix from the stored angles is approximately

    M =  -0.998045  -0.025244  -0.057182
         -0.039213  +0.965271  +0.258290
         +0.048675  +0.260027  -0.964374

| Calculation | Coordinates in cm |
|---|---|
| Transpose(M) times u, board to upper point, in bone right/up/back | [-0.409, +22.180, +12.213] |
| Negate to start at the upper point and change back to forward | [+0.409, -22.180, +12.213] |
| Arithmetic round trip, M times rounded [-0.41, +22.18, +12.21] | [-0.849, +24.580, -6.028], recovering the input to 0.003 cm |

On this ideal neutral skeleton the corresponding height is 160.42 - 22.18 = **138.24 cm**. Of the 10.44 cm change, 8.04 comes from changing the named origin and 2.40 from the coordinate conversion. The plotted forward depth of 6.03 becomes 12.21, compared with 11.8 for the other microscope. The vertical difference between these two fitted interpretations remains about 5 cm and has changed sign. This conversion assumes an upright chest and the named target in the fit. During a real bend the headset and chest rotate separately.

There is an additional physical limit. A second derivative identifies motion. A constant vertical displacement in room coordinates differentiates to zero. A rotating attachment vector can affect the acceleration, but its projection onto a poorly excited axis can remain uncertain. The numerical round trip checks units, sign and axes only. There is **no corresponding millimeter or centimeter confidence bound on the actual chest location**. The same applies to the two arm and shin heights. The honest comparison should name the endpoints, rotation and support model before treating any disagreement as anatomical.

**A decisive check using existing results.** For each joint, express both proposed centers in the same board axes and test whether a physically possible, fixed-length chord connects them. Freeze the same board vector and compare its predicted joint motion on a rise, a turn and a later swing. If just re-expressing an identical vector changes that prediction, the coordinate conversion is wrong. If both representations agree but the prediction changes with the movement, look for insufficient rotation, missing flexibility or attachment motion. A separate optical marker on the casing and matched anatomical references would be needed to bound the absolute location independently.

[Published Gemini Auto-Mount offsets](../../../gemini-version/results/data/all17_vs_automount.json) | [Upper limbs](arms.md) | [Legs](legs.md) | [Torso and heading](torso.md)
