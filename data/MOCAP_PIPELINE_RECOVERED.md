# Recovered CMU MoCap Virtual-IMU & Training Data Pipeline

Permanent technical specification reconstructed strictly from verified Phase 1-4 logs, `tools/train_auto_heading_cmu_only.py`, and restored scripts `tools/sim_physical_imu.py` and `tools/build_cmu_mocap_npz.py`.

---

## 1. CMU MoCap Source, Format, Native FPS & Geometry

- **Clone / Download URL (originally cloned with):**
  `git clone --depth 1 https://github.com/una-dinosauria/cmu-mocap.git`
- **Local Permanent Path:** `data/cmu_mocap/` (`data/cmu_mocap/data/<001..144>/*.bvh`).
- **Provenance & Conversion:** Converted from the original Carnegie Mellon University Graphics Lab ASF/AMC database (`http://mocap.cs.cmu.edu`, NSF grant EIA-0196217) by Bruce Hahne (`cgspeed`, `cmuconvert-mb2`, `READMEFIRST.txt` v1.1, June 26, 2010) using `amc2bvh` plus a joint-renaming and frame-0 T-pose script for Autodesk MotionBuilder.
- **License:** Explicitly free for research and commercial use worldwide (attribution requested to CMU Graphics Lab Motion Capture Database / `mocap.cs.cmu.edu` and Bruce Hahne). **100% commercial-safe**: zero LAFAN1 (`CC BY-NC-ND 4.0`) and zero Bandai Namco (`CC BY-NC 4.0`) files are permitted or used.
- **Skeleton Representation (Bone-Only vs Mesh):** **Bone-only BVH** (`31` joints + `End Site` leaves, **`0` mesh triangles/vertices**). Virtual SlimeVR trackers are placed analytically onto rigid segment frames using calibrated 3D lever-arm offset vectors `r_offset_body` rather than deformable surface meshes.
- **Native Sample Rate & Count:** **120 Hz** (`Frame Time: .0083333`) across **2,548 `.bvh` files** covering **113 subjects** (`001` through `144`).
- **CRITICAL Frame-0 Artifact:** Frame `0` in every Bruce Hahne CMU BVH file is a synthetic MotionBuilder T-pose prepended before the real capture. Frame `0` **MUST be dropped (`arr = arr[1:]`)** prior to kinematics computation.
- **Scale & Euler Conventions:**
  - World/position scale: `CMU_TO_METERS = (1.0 / 0.45) * 0.0254` (~`0.0564444` m per BVH unit).
  - Rotation convention: SciPy intrinsic Euler `"".join(c[0].upper() for c in rot_chs)` in degrees (`Hips` root uses 6 channels `Xposition Yposition Zposition Zrotation Yrotation Xrotation`; child joints use 3 channels `Zrotation Xrotation Yrotation`).
- **SO(3) Skeleton Alignments to SlimeVR Right-Handed Y-Up Body Frame:**
  - World frame: right-handed Y-up (`+Y = up`, `GRAVITY_WORLD = [0.0, -9.80665, 0.0]` m/s^2).
  - Segment body frame in neutral standing pose: `+X = right`, `+Y = up (proximal)`, `-Z = forward (anterior)`, `+Z = back (posterior)`. Quaternions follow SciPy `(x, y, z, w)` storing world-from-body `R_i(t)`.
  - Per-joint right-multiplied alignment `wR[joint] @ C`:
    - **Torso & Head** (`Hips -> HIP`, `Spine -> WAIST`, `Spine1 -> CHEST`, `Head -> HEAD_TRACKER`): `C_CMU_TORSO = diag([-1, 1, -1])`.
    - **Legs** (`LeftUpLeg -> LeftLeg`, `RightUpLeg -> RightLeg`, `LeftLeg -> LeftFoot`, `RightLeg -> RightFoot`): `cmu_leg_align_from_child_offset(off)` sets `-Y_slime` along the child `OFFSET` vector `off` and projects `-Z_cmu` orthogonal to `Y_slime`, eliminating CMU's ~20 deg subject-specific A-frame leg splay.
    - **Arms & Native Hands** (`LeftArm`, `RightArm`, `LeftHand`, `RightHand`): `C_CMU_LARM = [[0,-1,0],[-1,0,0],[0,0,-1]] @ Ry(+25 deg)` and `C_CMU_RARM = [[0,1,0],[1,0,0],[0,0,-1]] @ Ry(-25 deg)`.
- **Filtering & Subject-Disjoint Splits:**
  - Reject clips with `< 30` raw frames, invalid/non-human thigh bone lengths outside `(0.20, 0.70)` m, `< 15` 25 Hz frames (`< 0.6 s`), or hip RMS acceleration `> 150.0` m/s^2.
  - Original Phase 3 CMU harvest kept **2,537 / 2,548** clips (`4,261,807` raw 120 Hz frames, ~9.87 hr).
  - **Train / Val split:** Last `8` numerically sorted subjects (`cmu_subs[-8:]`) -> `'val'` (`271` clips, `18,818` frames @ 5 Hz); remaining `105` subjects -> `'train'` (`2,266` clips, `159,958` frames @ 5 Hz = `8.887` hr).

---

## 2. Exact `extra_mocap_25hz_kin.npz` Schema (`tools/train_auto_heading_cmu_only.py`)

Note: Historically Phase 3 packed both `bandai_namco` (`3,077` clips) and `cmu_mocap` (`2,537` clips) into `extra_mocap_25hz_kin.npz`, and `tools/train_auto_heading_cmu_only.py` strictly filtered `(clip_splits == split_name) & (clip_sources == "cmu_mocap")` to exclude Bandai Namco. Reconstructed `tools/build_cmu_mocap_npz.py` packs **only commercial-safe `cmu_mocap` clips** into the exact 21-key schema below (`T` = total concatenated 25 Hz frames across `C` clips):

| Key | Shape | Dtype | Description & Units |
|---|---|---|---|
| `q` | `(T, 9, 4)` | `float32` | World-from-body unit quaternions `(x,y,z,w)` for the 9 `roles` |
| `v` | `(T, 3, 7)` | `float32` | Native 6-DoF devices `[pos_m(3), quat_xyzw(4)]` for `native_roles` |
| `v_acc` | `(T, 3, 3)` | `float32` | Gravity-subtracted world linear acceleration of native devices (m/s^2) |
| `a_joint_body` | `(T, 9, 3)` | `float32` | Gravity-subtracted proximal-joint origin accel in body frame (m/s^2) |
| `w_body` | `(T, 9, 3)` | `float32` | 4th-order body-frame angular velocity (rad/s) |
| `alpha_body` | `(T, 9, 3)` | `float32` | 4th-order body-frame angular acceleration (rad/s^2) |
| `acc_valid` | `(T,)` | `bool` | Excludes teleport/discontinuity windows (`+-0.35 s`) and optical spikes (`+-0.20 s`) |
| `t` | `(T,)` | `float64` | Per-clip monotonic timestamps starting at `0.0` (`dt = 0.04 s`) |
| `bone_len` | `(C, 9)` | `float32` | Per-clip median anatomical segment lengths (m) |
| `nominal_r` | `(9, 3)` | `float64` | Nominal tracker attachment vectors `SENSOR_OFFSETS_BODY` (m) |
| `clip_starts` | `(C,)` | `int64` | Inclusive start index into frame-axis arrays for clip `i` |
| `clip_ends` | `(C,)` | `int64` | Exclusive end index into frame-axis arrays for clip `i` |
| `clip_names` | `(C,)` | `str` | `"<sub_dir>/<file>.bvh"`, e.g. `"001/01_01.bvh"` |
| `clip_subjects` | `(C,)` | `str` | `"cmu_<sub_dir>"`, e.g. `"cmu_001"` |
| `clip_splits` | `(C,)` | `str` | `"train"` or `"val"` |
| `clip_sources` | `(C,)` | `str` | Strictly `"cmu_mocap"` |
| `roles` | `(9,)` | `str` | `HIP, WAIST, CHEST, LEFT_UPPER_LEG, RIGHT_UPPER_LEG, LEFT_LOWER_LEG, RIGHT_LOWER_LEG, LEFT_UPPER_ARM, RIGHT_UPPER_ARM` |
| `native_roles` | `(3,)` | `str` | `HEAD_TRACKER, LEFT_HAND_TRACKER, RIGHT_HAND_TRACKER` |
| `fs_hz` | `()` | `float64` | `25.0` |
| `lp_cutoff_hz` | `()` | `float64` | `8.0` |
| `licenses` | `()` | `str` | Provenance and commercial-safe CMU license string |

**Loader Invariants Enforced by `CommercialSafeCorpus5Hz` (`tools/train_auto_heading_cmu_only.py`):**
1. Both `split == "train"` and `split == "val"` with `clip_sources == "cmu_mocap"` MUST be non-empty.
2. Every kept `clip_subjects[cid]` MUST start with `"cmu_"`.
3. Every kept `clip_names[cid]` MUST satisfy `"/" in nm and nm.split("/")[0].isdigit()`.
4. None of `("bandai", "lafan", "dataset-", "reset-walk", "readonly", "subject")` may appear in `clip_names[cid].lower()`.
5. Training/validation 5 Hz streams are sliced deterministically with `[s0:e0:5]`.

---

## 3. Virtual Tracker Attachment & Physics Simulation (`tools/sim_physical_imu.py`)

### 3.1 Nominal Strap Placements (`SENSOR_OFFSETS_BODY`, meters)

Body coordinates in upright neutral standing (`+X = right`, `+Y = proximal/up`, `-Z = forward`, `+Z = back`):

| Idx | Role | Anatomical Placement | `x` (m) | `y` (m) | `z` (m) |
|---|---|---|---|---|---|
| 0 | `HIP` | Back, slightly below iliac crest | `0.000` | `-0.040` | `+0.110` |
| 1 | `WAIST` | Back waist | `0.000` | `0.000` | `+0.100` |
| 2 | `CHEST` | Front mid-sternum | `0.000` | `+0.050` | `-0.110` |
| 3 | `LEFT_UPPER_LEG` | Front thigh above knee | `0.000` | `-0.280` | `-0.070` |
| 4 | `RIGHT_UPPER_LEG` | Front thigh above knee | `0.000` | `-0.280` | `-0.070` |
| 5 | `LEFT_LOWER_LEG` | Lateral-anterior shin (~45 deg) | `-0.045` | `-0.320` | `-0.045` |
| 6 | `RIGHT_LOWER_LEG` | Lateral-anterior shin (~45 deg) | `+0.045` | `-0.320` | `-0.045` |
| 7 | `LEFT_UPPER_ARM` | Outer mid-humerus | `-0.050` | `-0.140` | `0.000` |
| 8 | `RIGHT_UPPER_ARM` | Outer mid-humerus | `+0.050` | `-0.140` | `0.000` |

### 3.2 Daily Strap Cylindrical Randomization (`sample_daily_strap_offsets`)

Nominal `r_nom = (x, y, z)` is mapped to limb cylindrical coordinates `(rho_nom = hypot(x, z), theta_nom = atan2(z, x), y_nom)`:
- Axial offset shift: `dy ~ U(-0.06, +0.06)` m (`+-6 cm` along bone `+Y`)
- Radial thickness shift: `drho ~ U(-0.03, +0.03)` m (`+-3 cm`), clamped `rho = clip(rho_nom + drho, 0.025, 0.165)` m
- Strap azimuth: `theta ~ U(-pi, +pi)` (full 360 deg random placement around limb circumference in evaluation presets; in `IterMOSAIC-v3` GPU batches, 90% full `[-pi, +pi]` and 10% `theta_nom + U(-0.35, +0.35)` rad)
- Resulting `r_true = [rho * cos(theta), y_nom + dy, rho * sin(theta)]` (also matching the unknown 3D lever arm `u_i = -r_i` recovered analytically online).

### 3.3 Kinematics Differentiation, Resampling & Rigid-Body Transport

- **Discontinuity & Spike Mask (`acc_valid`):**
  - Root jump breaks where `||p_hip[k+1] - p_hip[k]|| > max(0.10, 12.0 * dt)` padded `+-0.35 s`.
  - Optical mocap glitch guard masking `|w_body| > 30 rad/s`, `|alpha_body| > 350 rad/s^2`, or `|a_joint_body| > 100 m/s^2`, dilated `+-0.20 s`.
- **High-Rate Derivatives (`compute_joint_kinematics`):**
  - Linear acceleration: 4th-order central 2nd difference `_diff2_central` of joint world positions `seg_p` and native device positions `nat_p` within each continuous span.
  - Angular velocity & acceleration (`compute_body_omega_and_alpha_highrate`): SO(3) half-step log map `rv[k] = log(R[k]^T R[k+1]) / dt`, then 4th-order midpoint interpolation for `w_body` and 4th-order centered difference for `alpha_body`.
  - Filtering / Sampling:
    - **25 Hz (`tools/build_cmu_mocap_npz.py`):** 4th-order zero-phase Butterworth LP (`8.0 Hz`) + C^2 natural cubic spline resampling & hemisphere-aligned unit quaternion interpolation from `120 Hz` to `25.0 Hz` (`exact ::4` decimation when `fs_in = 100 Hz`).
    - **Native High-Rate (`120 Hz`, `target_fs=None`, `lp_cutoff_hz=None`):** Preserves exact `120 Hz` native frames (or optional user LP cutoff) for Kalman / high-rate dance testing in `tools/sim_physical_imu.py`.
- **Exact Rigid-Body Transport (`mesh_accel_transport`):**
  - `a_sensor_body = a_joint_body + (alpha_body x r_true) + w_body x (w_body x r_true)`
  - `a_sensor_world = R_bone @ a_sensor_body` (gravity already subtracted).

### 3.4 Physical Corruption Stack (Wobble, Mount Tilt, VQF Tilt Leak, Noise, Drift)

Ordered exactly in sensor physics sequence (`corrupt_imu_stream` / `corrupt_25hz_stream`):

1. **6-10 Hz Soft-Tissue / Strap Wobble** (strictly `0` at rest; two modes in recovered codebase):
   - *High-Fidelity Analytical ZOH 2nd-Order ODE (`simulate_soft_tissue_wobble`):*
     `x'' + 2 * zeta * wn * x' + wn^2 * x = f(t)` driven by `f(t) = -0.08 * (a_body_true + 0.5 * (alpha_body x r_true))`, with per-tracker `f_n ~ U(6.0, 10.0) Hz`, `zeta ~ U(0.08, 0.20)`. Unconditionally stable at both `25 Hz` and `120 Hz`. Produces resonant translational accel `a_wobble` plus tangential strap surface rocking `rv_wobble = clip(0.50 * (r_unit x x) / max(rho, 0.04), max=2.5 deg)`, applied via `E_wob = exp([rv_wobble]_x)` (`R_wob = R_bone @ E_wob`, `a_body_wob = E_wob^T @ (a_body_true + a_wobble)`).
   - *Fast Causal Conv1d Kernel (`simulate_mesh_imu` for GPU batches):*
     Zero-DC L1-normalized damped sine impulse (`7.0 Hz`, `zeta=0.45`, `gain=0.08`, `k_len=15`; randomized `6-10 Hz`, `zeta=0.10..0.28`, `gain=0.06..0.16`, `k_len=21` in `IterMOSAIC-v3` training) convolved with delta-accel `a[k] - a[k-1]`.
2. **Fixed Daily Mounting Roll/Pitch Misalignment (`E_mount`):**
   `rv_m = [rx, 0, rz]` applied in body X/Z (`+-2 deg` uniform in `tight_2deg` / `harsh_2deg`; `+-10 deg` in `large_mount_10deg`; `std=2.0 deg` in `simulate_mesh_imu`). Rotates orientation (`R_tilted = R_wob @ E_mount`), accel (`E_mount^T @ a_body_wob`), and gyro (`E_mount^T @ w_body`).
3. **VQF Dynamic Gravity-Tilt Leakage (`E_dyn(t)`):**
   Smoothly correlated 2-axis world X/Z OU process (`tau = 1.0 s`, `std = 0.5 deg` tight or `1.2 deg` harsh; `tau = 0.6 s, std = 0.45 deg` in `simulate_mesh_imu`; `0.35..1.40 deg` in `IterMOSAIC-v3`). Leaks mis-subtracted gravity into body linear accel via `a_body_meas += R_tilted^T @ (E_dyn^T @ GRAVITY_WORLD - GRAVITY_WORLD)` and `R_tilted = E_dyn @ R_tilted`.
4. **White Accelerometer Noise:** `N(0, sigma_a^2)` (`0.08 m/s^2` in `CORRUPTION_PRESETS`; `0.06` in `simulate_mesh_imu`; `0.04` in `simulate_imu_stream`; `0.04..0.12` in GPU training).
5. **World-+Y Yaw Drift / Scrambles (`Y_drift`):**
   - `generate_nonlinear_drift`: motion-burst gated (`tau=1.5 s`, `burst / (1 + burst / 3)`) + `45 s` OU drift (`0.5..2.0 deg/min`, 60% monotonic / 40% wander).
   - `generate_nonmonotonic_motion_drift`: motion-burst gated + slow sinusoid + `60 s` OU normalized to `8..20 deg` excursion.
   - Applied as left-multiplication `R_meas = Y_drift @ R_tilted`, `a_world_meas = R_meas @ a_body_meas`.

### 3.5 What `TinyOri` Actually Trained On vs 25 Hz Accel Models

- **`TinyOri` (`AutoHeadingOriKotlinNet` in `tools/train_auto_heading_cmu_only.py`, 658,759 floats):**
  - Operates at **5 Hz** (`::5` slice of `extra_mocap_25hz_kin.npz` + user training BVHs, `T` in `{100, 150, 225, 300, 450, 599}` frames / 20..120 s; temporal Conv1d `stride=4` + `stride=2` stem, `n_iters=2`) on **orientations + angular velocity + gravity + native 6-DoF HMD/controller poses & XZ velocity ONLY**.
  - **NEVER uses linear acceleration (`a_joint_body`, `alpha_body`, `v_acc`), strap offsets `r_offset_body`, soft-tissue wobble, or VQF gravity leak.**
  - Exact 24-dim per-node input (`12 nodes = 9 IMUs + 3 native`):
    - **9 IMU tokens (`24 dims`):** `rot6 (6)` + world finite-diff angular velocity `ww_i (3)` from `R(t)R(t-1)^T` + body angular velocity `wb_i (3)` + gravity/up vector `R[:, 1, :] (3)` + `6` XZ alignment scalars (`dot, cross` of `-Z_fwd` vs HIP fwd, vs HMD fwd, and vs HMD XZ travel velocity) + `up_diff (1)` + `iter_idx / 2.0 (1)` + `hmd_ok (1)`.
    - **3 Native tokens (`24 dims`):** `rot6 (6)` + `ww_n (3)` + `vel_n = 5*(p[t]-p[t-1])` clipped `[-4, 4]` `(3)` + `grav_n (3)` + `rel_pos` to HMD zeroed if `> 1.15 m` `(3)` + `4` XZ alignment scalars vs CHEST fwd + `iter_idx / 2.0 (1)` + `hmd_ok (1)`.
  - **On-the-fly `TinyOri` augmentations:** L/R mirroring (`p=0.5`), global Y rotation (`+-180 deg`), static clip freeze (`p=0.05`), roll/pitch mounting tilt (`std=1.1 deg`, clipped `+-6 deg`, `p=0.45`), controller park (`p=0.12`), random HMD neck-look `+-115 deg` (`p=0.15` when HMD XZ RMS `>= 0.38 m/s`), HMD mask (`p=0.08`), structured 6/7/8/9-tracker dropout (`40% 9T`, `30% 6T` with `WAIST <- HIP` copy & zeroed `L/R_UA`, `15% 7T`, `10% 8T`, `5% single-arm`), and 6-tier yaw curriculum (`14% sham 0`, `12% common +-180`, `16% +-6`, `20% +-20`, `18% +-45`, `20% +-180` independent with `p=0.35` sparse `2..4`-node subset leaving others within `+-2 deg`).
- **25 Hz Accel Models (`IterMOSAIC-v3_ms25`, `PhysicsNeural25HzNet`, online `SVF4`):**
  Consume the full 25 Hz fields `(q, v, v_acc, a_joint_body, w_body, alpha_body, acc_valid, bone_len)` plus cylindrical strap offset randomization, 6-10 Hz wobble, mount tilt, and VQF tilt leak (`corrupt_imu_stream` / `simulate_mesh_imu`), solving 3D strap offset `u_i = -r_i` online via joint-center acceleration identity.
