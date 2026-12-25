# Signal Preconditioning (`100 Hz`), SteamVR (OpenVR Driver API) Velocity Audit & `R1..R4` Closure (2026-12-23 to 2026-12-24)

- **Date:** 2026-12-24 (promoted and code-verified against `unified_proportions_and_mounting_v3_4/` on 2026-12-25)
- **Scope:** Permanent engineering closure report for SHARK's calibration front end (`R1..R4`): upstream firmware and transport forensics (`smolBrain_v4_firmware`, ESB, USB HID, Wi-Fi/UDP, SteamVR (OpenVR driver API), `SLIMEHR1` vs `SLIMEHR2`), the SteamVR (OpenVR driver API) velocity-origin and timing audit, universal `100 Hz` (`40 Hz BW`) Kaiser polyphase FIR resampling and four-band zero-phase filtering, pre-filter `O_24` / `-O_24` polarity correction, verified promoted code map (`r1_loader.py` through `pipeline_r1_r4.py`), Microscope A/B and unit verification closure (`005400` + `011126` + curated edge cases), and locked `NO-GO` rules for the future Kotlin `alpha/v2` port.
- **Promoted Offline Reference:** [unified_proportions_and_mounting_v3_4/README.md](../../unified_proportions_and_mounting_v3_4/README.md) | [PROTOTYPE_V34_BUILD_REPORT.md](../../unified_proportions_and_mounting_v3_4/PROTOTYPE_V34_BUILD_REPORT.md)
- **Companion Research & Microscope Reports:** [UNIFIED_PROPORTIONS_AND_MOUNTING_V34_20261225.md](./UNIFIED_PROPORTIONS_AND_MOUNTING_V34_20261225.md) | [SHARK_IMU_MICROSCOPE_GEMINI.md](../../SHARK_IMU_Microscope/gemini-version/SHARK_IMU_MICROSCOPE_GEMINI.md) | [UNIFIED_CALIBRATION_5IN_AND_SIGNAL_FORENSICS_20261221.md](./UNIFIED_CALIBRATION_5IN_AND_SIGNAL_FORENSICS_20261221.md) | [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](./CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md) | [HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md](./HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md)
- **Terminology Note:** Every reference to **SteamVR (OpenVR driver API)** in this report refers exclusively to SteamVR's `IVRSystem` / `IVRServerDriverHost` pose and velocity APIs (`TrackedDevicePose_t`, `DriverPose_t`, `ProtobufBridge.kt`), never to the separate failed standalone playspace-drag experiment (OVR Advanced Settings).

---

## 1. Executive Summary & Locked Front-End Contract (`R1..R4`)

### 1.1 What Was Broken Before `R1..R4` Closure

Inspecting raw `.slimebin` captures frame-by-frame under the SHARK IMU Microscope exposed four compounding front-end signal defects that no downstream nonlinear optimizer could fix with weight tuning:

1. **Firmware zeroing of `lin_acc` mid-motion:** `smolBrain_v4_firmware` (`jitingcat/src/sensor/sensor.c:3741-3764`) cleared linear acceleration to exact `(0, 0, 0)` whenever consecutive tick-to-tick deltas fell below `0.001 rad` (`0.0573 deg`) and `0.04 m/s^2` - even during sustained `2.0-2.7 m/s^2` motion - before snapping back on the next tick.
2. **Server-emit timestamps masking irregular arrival times:** `SLIMEHR1` logged server emit timestamps (`nano_time`) plus a single packet age `age_ms`, dropping separate acceleration freshness (`lastAccelTickNs`) and SteamVR (OpenVR driver API) velocities. Resampling on irregular server ticks or naive `200 Hz` grids leaked wireless ZOH repeats, micro-gaps, and high-frequency aliasing (`+2.84..+3.31 dB` walking shin Nyquist folding) into calibration derivatives.
3. **SteamVR (OpenVR driver API) velocity-origin and timing mismatch:** On Quest Pro via Virtual Desktop, `TrackedDevicePose_t.vVelocity` on both controllers is referenced `~5.1-5.2 cm` away from the `mDeviceToAbsoluteTracking` origin and sits `~22-34 ms` behind forward-predicted pose. Feeding SteamVR (OpenVR driver API) `lin_vel` into `R3` mixed unpredicted velocity with forward-predicted `R_lin''`, inflating arm-sweep elbow residual RMS by `2.4-2.5x` and shifting controller lever arms by `~4.8-5.0 cm`.
4. **Nonlinear rotation filtering and post-filter polarity hazards:** Early prototypes filtered canonicalized 4-vector quaternions with renormalization (or SVD-projected filtered rotation matrices onto `SO(3)` before taking `d^2/dt^2`), breaking the matched linear-operator identity `L[a_joint] = L[a] + L[R]'' u` and blowing up dynamic acceleration residuals by `1.7-5.6x`. Similarly, applying a discrete local polarity flip (`O_24`) after world-frame low-pass filtering is mathematically invalid because `R(t) O R(t)^T` varies with time and does not commute with linear filtering.

### 1.2 What We Proved and the Locked `R1..R4` Rule Set

Fixing the firmware bug and adding the `SLIMEHR2` (`884 B/frame`) recording format produced the clean reference capture `autocalib_setup_2026-12-24_005400.slimebin` (`19,832` frames, `102.84 s`, `192.83 Hz`, `0` drops, `0` resets). Microscope A/B verification across `005400` (`SLIMEHR2`) and `011126` (`SLIMEHR1`) plus unit verification across `12` curated captures locked the permanent four-stage front-end contract promoted in [unified_proportions_and_mounting_v3_4/](../../unified_proportions_and_mounting_v3_4/README.md):

1. **`R1` Load (True Arrival Clocks, Zero Pre-Load Shifts):** Unpack `SLIMEHR1` (`776 B`) or `SLIMEHR2` (`884 B`) without mutating raw height or coordinates. Reconstruct true host arrival timestamps `t_sample_s = t_record_s - age_ms * 1e-3` and `t_sample_acc_s = t_record_s - accel_age_ms * 1e-3` (accepting `-0.00 ms` thread-race float zero via `age_ms > -0.5` while mapping `-1.0` no-packet sentinels to `NaN`).
2. **`R2A` Raw Binary Hygiene (Pre-Filter, Non-Mutating):** Run strictly on raw arrival-time data before any resampling or filtering so 1-sample impacts (`> 45 m/s^2`), rail clips (`> 7.8 g` or 3-sample flat rail `> 7.0 g`), freezes (`> 0.15 s`), and optical teleports never smear into clean neighbors. Raw arrays are never mutated. Emit separate `valid_mask` and `artifact_bad` masks (distinguishing real faults from benign repeated polls or stale rows). On `SLIMEHR2` optical streams, SteamVR (OpenVR driver API) `lin_vel` / `ang_vel` are checked **only** here for finiteness alongside `updated` as a raw update gate.
3. **`R2B` Universal `100 Hz` (`40 Hz BW`) Kaiser Polyphase Resampling:** Every valid stream (optical `pos`/`rot` and IMU `raw_rot`/`lin_acc`) passes through one identical linear operator: bitwise dedup + strictly increasing time enforcement (`min_dt_s = 5e-4 s`), split on gaps `> 0.15 s`, quaternion-to-`3x3` `R` conversion (`9` linear channels, zero `+q/-q` hemisphere or `+/-180 deg` wrap artifacts), `CubicSpline` (`bc_type="not-a-knot"`) onto an oversampled uniform grid (`>= 1000 Hz` and `>= 2 * fs_raw`), and single-step linear-phase Kaiser polyphase FIR decimation (`fc = 40.0 Hz`, slow-stream cap `0.44 * fs_raw` when `fs_raw < 60 Hz`, `beta = 8.0`, `half_win = 0.25 s`, `padtype="line"`) onto the synchronized `100 Hz` grid. Emit disjoint `(observed_mask, bridged_mask, discarded_mask)`, intersected `chunk_ok = ckq & ckv`, and `deriv_observed_mask` excluding bridged interiors, discarded samples, and `+/-1` adjacent endpoints.
4. **`R3` Pure Uniform `100 Hz` Four-Copy Filter Bank:** Zero `200 Hz` arrays leave `R2`, and zero SteamVR (OpenVR driver API) velocities enter `R3`. `geom` uses `R2`'s `40 Hz BW` `100 Hz` output directly; `body_3_5hz` (`3.5 Hz zpSVF4`, `0.50 s` tail), `arm_1_5hz` (`1.5 Hz zpSVF4`, `1.10 s` tail), and `strap_4_2hz` (`4.2 Hz 2x Butter2`, `0.50 s` tail) apply the exact same 8-pole zero-phase SOS operator (`2` cascaded `sosfiltfilt` passes, `padtype="odd"`) to packed `(R_lin, pos)` or `(R_lin, lin_acc)`. **`R_lin` stays strictly unprojected** for all `d^2/dt^2` rigid-body equations; polar SVD projection (`R_so3`) is used only for pure orientations and `omega`. Optical `lin_acc` is derived strictly via centered `d^2/dt^2` of filtered `pos`.
5. **`R4` Pre-Filter Discrete `O_24` / `-O_24` Polarity Correction:** Score all `48` proper/improper axis permutations on `body_3_5hz` using unprojected `d^2(R_lin)/dt^2` strictly on `deriv_observed_mask`. For confirmed improper (`det = -1`) or ambiguous flips, quarantine the sensor. For confirmed proper flips (`det = +1`, e.g., `user1 134508` `HIP = Rz180`), rotate a **copy of raw pre-filter `lin_acc`** (`a_corr = R_raw O R_raw^T a_raw`), re-run `R2B` (`update_imu_lin_acc_100hz`, preserving `ck = ckq & cka`) and `body_3_5hz`, and only then build the remaining `R3` bands (`geom`, `arm_1_5hz`, `strap_4_2hz`).

---

## 2. Upstream Hardware & Transport Forensics

### 2.1 Root Cause of Exact `(0, 0, 0)` `lin_acc` in `smolBrain_v4_firmware`

A read-only audit of `smolBrain_v4_firmware/jitingcat/src/sensor/sensor.c:3741-3764` (with `util.c:114-142`) isolated the exact cause of intermittent zero-acceleration dropouts in HID / `ICM-45686` captures:

- `sensor.c:3741`: `bool send_quat_data = !q_epsilon(q, last_q, 0.001f);` checks `2 * acosf(|dot(x, y)|) < 0.001 rad` (`0.0573 deg` per IMU tick).
- `sensor.c:3742`: `bool send_lin_accel_data = !v_epsilon(lin_a, last_lin_a, 0.04f);` checks **tick-to-tick delta** `||lin_a - last_lin_a||_2 < 0.04 m/s^2`, **not** acceleration magnitude relative to zero.
- `sensor.c:3746-3764`: Inside `if (fresh_pose)`, firmware saves the unzeroed `last_q` and `last_lin_a` (`:3753-3754`), rotates `lin_a` into device frame (`:3758`), and then executes:
  ```c
  if (!send_quat_data && !send_lin_accel_data) {
      memset(lin_a, 0, sizeof(lin_a)); // zero out linear acceleration when no motion detected
  }
  connection_update_sensor_data(reported_quat, lin_a);
  ```

**Physical failure mechanism:** During smooth sustained acceleration (`2.0-2.7 m/s^2`), whenever a tick happens to have small incremental change (`dq < 0.0573 deg` and `||da|| < 0.04 m/s^2`), firmware overwrites `lin_a` with exact `(0, 0, 0)` while still transmitting `reported_quat`. Because `last_lin_a` retains the unzeroed `2.0-2.7 m/s^2` value, the very next tick that crosses either threshold snaps `lin_acc` immediately back from `0` to `2.0-2.7 m/s^2`.

**Verified exclusions:**
- Compact ESB packet encoding (`connection.c:478-480,249-278,1975-1980`) uses `q_epsilon(..., 0.005f)` only to select `SUB_PACKET_COMPACT_QUAT` vs `SUB_PACKET_QUAT_ACCEL`; both paths encode `a[0..2]` via `TO_FIXED_7`.
- On-tracker fusion (`vqf_get_lin_a` at `vqf.c:1665-1679`, `eqf_get_lin_a` at `eqf.c:1464-1472`) always computes `a - g * vec_gravity` with no zeroing.
- Server HID decoding (`HIDCommon.kt:304-316,397-450`) never synthesizes `(0, 0, 0)` acceleration on valid packets.
- Wi-Fi / UDP `BNO085` captures (`user1`, `user2`) showed `0.0%` exact-zero `lin_acc` because they do not run `smolBrain_v4_firmware/jitingcat`.

Fixing this zeroing branch in tracker firmware eliminated the `(0, 0, 0)` mid-motion dropouts cleanly in `autocalib_setup_2026-12-24_005400.slimebin`.

### 2.2 Transport Timestamps, Sequence Counters & Packet Audit

| Transport | Sequence / Packet Counter | Hardware / Dongle Timestamp | What Reaches `SlimeVR-Server` & `.slimebin` |
|---|---|---|---|
| **ESB RF (`jitingcat` -> receiver)** | Trailing 1-byte `uint8_t packet_sequence` (`connection.c:67,1544,1555`; `esb.c:2552-2554,2780-2781`) | None on pose packets (`32768 Hz` `receiver_ticks` sync is PING/PONG only, `esb.h:106-112,226-233`) | Receiver uses `packet_sequence` to compute Type `3` interval counts `status_received`/`status_lost`, then **strips** it before USB HID (`esb.c:2598-2608`; `hid.c:821-844`). |
| **USB HID (receiver -> server)** | **None** on any 16 B LE pose subpacket (`HIDCommon.kt:198-300,397-449`) | **None** | Types: `0` info, `1` Q15 quat + Q7 accel (`1/128 m/s^2`), `2` batt/temp + 32-bit exp-map quat (`10/11/11`) + Q7 accel + rssi, `3` status (`packets_received`/`packets_lost` u8 interval counts), `4` Q15 quat + Q10 mag (**no accel**; `hasAccel = false` leaves prior `_acceleration` stale, NOT zeroed), `5` runtime us, `6` button/timeout/rssi, `7` button/timeout + exp-map quat + Q7 accel + rssi. |
| **ESB raw-collection (`0x13`)** | Packet seq present | `imu_tick` (mod `2^24`) + receiver ticks | CSV bench-research mode only; inactive in normal HID tracking. |
| **Wi-Fi / UDP (`BNO085`, etc.)** | 12 B BE header: `i32 packetId` + `i64 packetNumber` monotonic seq (`UDPProtocolParser.kt:9-21,24-62`; `UDPDevice.kt:46,85-95` drops out-of-order via `isNextPacket`) | **None** on pose packets | `UDPPacket23` = atomic Q15 quat + Q7 accel; `UDPPacket17` (float quat) + `UDPPacket4` (standalone accel, calls `accelTick()` without advancing `lastDataTickNs`, `TrackersUDPServer.kt:497`); `UDPPacket10PingPong` calls `heartbeat()` only (`:505-506`). Bundles: `100`, `101`. `packetNumber` is discarded after ordering check. |
| **SteamVR (OpenVR driver API) (`ProtobufBridge.kt`)** | **Not in proto schema** (`ProtobufMessages.java:1290-1507`) | **Not in proto schema** (`poseTimeOffset` absent) | `Position` carries `tracker_id, x/y/z, qx/qy/qz/qw, data_source, vx/vy/vz` only. **Absent from schema:** capture timestamp, seq num, `poseTimeOffset`, `vAngularVelocity`, `vecAcceleration`, `bPoseIsValid`, `eTrackingResult`, `bDeviceIsConnected`. `ProtobufBridge.kt:164-200` stamps `VRServer` dequeue time via `dataTick()` and drops `data_source`; `SteamVRBridge.kt:207-247` originally set `allowVelocity = isHmd` (dropping controller velocity). |

*(Hardware context confirmed in prior SHARK audits: Quest Link / Steam Link / Virtual Desktop introduce `20-65 ms` streaming latency and occasional bit-identical optical freezes, while `BNO085`/UDP exhibits `~+8..10 ms` internal `lin_acc` lag relative to `raw_rot`; see [HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md](./HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md).)*

### 2.3 `SLIMEHR1` (`776 B`) vs `SLIMEHR2` (`884 B`) & True Arrival Timestamps

In `SLIMEHR1` (`HighRateRecorder.kt:1220-1244,1296-1489`, `776 B/frame`, `5 ms` min / `40 ms` max idle emit), each native slot stored `(pos, rot, age_ms)` and each IMU slot stored `(raw_rot, adj_rot, lin_acc, age_ms)`. Critically, `SLIMEHR1` dropped `lastAccelTickNs` (so standalone `UDPPacket4` acceleration arrivals had no separate timestamp) and dropped native optical velocities.

Commit `SlimeVR-Server @ 489197227` (`SHARK @ a28f888`) introduced **`SLIMEHR2` (`884 B/frame`)** alongside `OpenVrPoseReader.kt` / `ProtobufBridge.kt` / `SteamVRBridge.kt` updates while remaining fully backward-compatible with `SLIMEHR1`:

- **Native slots (`HEAD`, `L_CTRL`, `R_CTRL`):** Adds `lin_vel` (`<f4[3]`, `m/s`), `ang_vel` (`<f4[3]`, `rad/s`), and `flags` bits `26..28` (`openvr_active`).
- **IMU slots (`9` slots):** Adds `accel_age_ms` (`<f4`, derived from `Tracker.lastAccelTickNs`).
- **True arrival-timestamp reconstruction (`r1_loader.py:109-118`):**
  - `t_sample_s = t_record_s - age_ms * 1e-3` (orientation and optical pose arrival time on the monotonic host clock).
  - `t_sample_acc_s = t_record_s - accel_age_ms * 1e-3` on `SLIMEHR2` (falling back to `t_sample_s` on `SLIMEHR1`).
  - `age_ms > -0.5` preserves benign `-0.00 ms` thread-race float zeros (caught on `051622` `HIP` frame `3749`) while mapping `-1.0` no-packet sentinels and non-finite entries to `NaN`.
  - **Hard contract:** `t_record_s` (server recorder emit time) never enters `R2..R4` resampling or differentiation math.

---

## 3. SteamVR (OpenVR Driver API) Velocity-Origin & Timing Audit

### 3.1 Primary-Source Spec Audit (`openvr.h` & `openvr_driver.h`)

Inspecting the vendored SteamVR (OpenVR driver API) headers (`SlimeVR-Server/bindings-provider/openvr/headers/{openvr.h,openvr_driver.h}` and `Driver_API_Documentation.md`) established three structural facts:

1. **No unpredicted or timestamp-exposed pose API exists:** Both `IVRSystem::GetDeviceToAbsoluteTrackingPose(eOrigin, 0.0f, ...)` (`openvr.h:2372-2389`) and `IVRServerDriverHost::GetRawTrackedDevicePoses(0.0f, ...)` (`openvr_driver.h:3888-3892`) evaluate at `"now"` (`0 s` future prediction), but the runtime still extrapolates up to `100 ms` past driver submission using constant linear/angular velocity (`Driver_API_Documentation.md:2916-2926,2950-2952`). `Prop_DoNotApplyPrediction_Bool = 2054` (`openvr.h:533`) is explicitly documented as `"currently no effect"`, and neither `TrackedDevicePose_t` nor `DriverPose_t` exposes a capture timestamp, sequence counter, or `"new sample"` flag.
2. **Velocity reference point is NOT guaranteed to match `mDeviceToAbsoluteTracking`:** `DriverPose_t` (`openvr_driver.h:2856-2899`; `Driver_API_Documentation.md:2867-2869,2916-2924`) defines `vecPosition`, `vecVelocity`, `qRotation`, and `vecAngularVelocity` at the driver's internal tracking reference (e.g., internal IMU / ring / body origin), then shifts to head/grip/aim via `qDriverFromHeadRotation` / `vecDriverFromHeadTranslation` or controller render components (`openvr.h:4600-4607`). **No SteamVR (OpenVR driver API) header or specification requires transforming `vecVelocity` by `omega x r`** when shifting from the driver's tracking reference to the reported pose origin.
3. **Pose-vs-velocity timing split:** SteamVR extrapolates `vecPosition` and `qRotation` forward over elapsed time since `poseTimeOffset` using `vecVelocity` and `vecAngularVelocity`, while leaving `vVelocity` and `vAngularVelocity` unshifted. Whenever a streaming driver submits poses with forward `poseTimeOffset` or internal prediction, finite-differenced `dp/dt` leads reported `vVelocity`.

*(Closed-source `vrserver.exe`, Virtual Desktop, and Meta/Oculus driver internals are not publicly documented; therefore SHARK treats both the lever offset and the timing split as directly measured runtime properties rather than hardcoded headset assumptions.)*

### 3.2 Direct Empirical Proof on `005400` (`SLIMEHR2`, Quest Pro / Virtual Desktop)

Solving `v_pos(t - T) - v_lin(t) = omega x (R dr)` (where `dr = p_pos - p_vel` in controller local frame) directly on `005400` confirmed both mechanisms quantitatively:

| Optical Device | Pose-vs-Velocity Lead `T_vel` | Rotation Lead `T_rot` | Measured Origin Offset `dr = p_pos - p_vel` (cm) | `||dr||` (cm) | `dv` RMS Before -> After `dr` Fit (`m/s`) |
|---|---:|---:|---|---:|---|
| `HEAD` | `32 ms` | `29 ms` | `[+0.01, +0.11, +0.14]` | `0.18` (negligible) | - |
| `L_CTRL` | `29 ms` | `24 ms` | `[+0.10, +3.52, +3.82]` | **`5.20`** | `0.1415 -> 0.0841` |
| `R_CTRL` | `29 ms` | `22 ms` | `[-0.23, +3.48, +3.76]` | **`5.13`** | `0.1461 -> 0.0904` |

*(Independent `005400` Microscope Step-3 acceleration lag bowls confirmed the exact same pure shift: `HEAD +34 ms` [`0.16 cm`], `L_CTRL +30 ms` [`5.23 cm`], `R_CTRL +30 ms` [`5.14 cm`], matching `-33.84 / -36.62 / -31.22 ms` optical-vs-IMU bowls at `1.5 Hz`.)*

When Pipeline `A` (`Prev v3.1`) differentiated SteamVR (OpenVR driver API) `lin_vel` (`d1/dt`) and paired it with `R_lin''` derived from `mDeviceToAbsoluteTracking`, two distinct physical errors collided:

1. **Spatially shifted acceleration point:** Fitted controller-to-elbow lever `u_CTRL(A) - u_CTRL(C)` on `005400` `full` (`tau = 0`) shifted by `[+0.72, +3.39, +3.52] cm` (`4.94 cm` L) and `[-0.90, +2.77, +3.75] cm` (`4.75 cm` R), inflating `|u_CTRL|` from `39.45 / 38.69 cm` up to `43.94 / 43.03 cm`.
2. **Contradictory internal clock inside one rigid body:** Mixing unpredicted `lin_vel(t)` with forward-predicted `R_lin(t)''` tore the controller's linear and rotational acceleration apart in time, driving opposite-sign lag bowls (`HEAD +5 ms` vs `L_CTRL -26 ms`, `R_CTRL -33 ms`, slamming `-60 ms` sweep limits on walking) and inflating arm-sweep elbow residual RMS by **`2.4-2.5x`** (`L`: `0.3151 -> 0.1329 m/s^2`, `R`: `0.3337 -> 0.1386 m/s^2` at `tau = 0`).

### 3.3 Finalized Optical Velocity Contract

- **Excluded from `R3` kinematics completely:** SteamVR (OpenVR driver API) `lin_vel` and `ang_vel` NEVER enter `R2B` resampling or `R3` acceleration/omega kinematics.
- **Used strictly in `R2A` as a raw update gate:** On `SLIMEHR2`, `detect_raw_valid_mask` (`r2_precond.py:181-185`) checks `st["updated"] & isfinite(ang_vel_rps) & isfinite(lin_vel_mps)` strictly to gate real SteamVR frame arrivals versus repeated poll rows. (Separately, in `pipeline_r1_r12.py`, opt-in `--tau` diagnostic alignment - OFF by default - can compare `dp/dt` against native `lin_vel` purely for `SLIMEHR2` pose-lead estimation without feeding `lin_vel` into kinematics.)
- **Self-consistent optical derivatives:** Optical `omega` is computed from SVD-projected `R_so3` (`compute_omega_from_R`), and optical `lin_acc` is derived strictly via centered second difference `d2_uniform_chunked(p_out, cok)` of filtered `pos`. This locks position, rotation, velocity, and acceleration to **one physical origin and one clock**, collapsing all three optical devices onto one unified `+22..+35 ms` SteamVR pose forward-prediction bowl on `005400`.

---

## 4. Universal `100 Hz` (`40 Hz BW`) Resampling & Filtering Architecture

### 4.1 Why 1-Step Polyphase Fails and Why Oversampled `CubicSpline` + Kaiser FIR Won

Standard 1-step polyphase, sinc, and Farrow resamplers (`scipy.signal.resample_poly`, `libsamplerate`, `libsoxr`, hardware ASRCs) require strictly uniform input spacing `t_n = n T_s`. Wireless SlimeVR ESB/HID (`~170-200 Hz` with jitter and micro-gaps), Wi-Fi/UDP (`50-100 Hz`), and SteamVR (`~90-95 Hz`) streams violate constant spacing, breaking fixed polyphase branch indexing.

We evaluated four established cross-domain methods against SHARK's front-end requirements (matched linear operator across all sensors, zero phase lag, high stopband anti-aliasing, smooth micro-gap handling, simple fast implementation):

| Candidate Method | Strengths | Why Selected / Not Selected for `R2B` |
|---|---|---|
| **1. Oversampled `CubicSpline` + single Kaiser polyphase FIR *(MATLAB `resample(x, tx, fs)` pattern)*** | Exact same linear operator for every sensor; exact zero phase lag (`0.00053 ms` at `5 Hz`); `> 80 dB` stopband attenuation (`45-50 Hz`); smooth micro-gap bridging without Runge oscillation; `67`-line reference kernel | **SELECTED.** Cleanly unifies `50-200 Hz` irregular streams onto one synchronized `100 Hz` (`40 Hz BW`) grid with lossless parity vs `200 Hz` native processing. |
| **2. Raw linear + SLERP (no anti-aliasing)** | Simple; respects `SO(3)` geodesics | **REJECTED.** `C^0` piecewise-linear kinks corrupt derivatives; zero anti-aliasing folds `50-55 Hz` walking shin impacts into `45-50 Hz` (`+2.84..+3.31 dB`); SLERP is nonlinear and breaks `L[R]''`. |
| **3. Direct irregular gridding / NUFFT (`FINUFFT`, Kaiser-Bessel / Lanczos)** | Avoids dense intermediate grid | **REJECTED.** Arrival-time holes require density compensation (`DCF`) tuning to avoid ripple or sag; higher complexity with zero accuracy gain over Method 1 at `100 Hz`. |
| **4. Cumulative `SO(3)`/`SE(3)` B-splines (`Kalibr`/`Basalt`) or async EKF/RTS** | Exact `C^2` Lie-group geometry without chord shortening | **REJECTED for `R2B` front end.** Heavier nonlinear optimization than needed for a `100 Hz` front end; unnecessary once `R_lin` stays unprojected through linear filtering. |

**Exact `R2B` mathematical recipe (`precond_resample_100hz`, `r2_precond.py:251-334`):**
1. Deduplicate consecutive identical raw values and enforce strictly increasing timestamps `dt >= 5e-4 s` (`MIN_DT_S`).
2. Split into gap-free stretches where `0 < dt_u <= 0.15 s` (`MAX_BRIDGE_S`).
3. Convert orientations (`is_quat=True`) into `3x3` rotation matrices `R` (`9` linear channels: unique per orientation, zero `+q/-q` sign jumps, zero `+/-180 deg` wrap-around).
4. Choose dense uniform intermediate rate `fs_m = M * 100 Hz` where `M = max(1, round(1000 / 100), ceil(2 * fs_raw / 100))` (`M = 10`, `fs_m = 1000 Hz` for standard `<= 500 Hz` streams).
5. Build a cached symmetric Kaiser-windowed FIR (`scipy.signal.firwin`, `beta = 8.0`, `taps = 2 * round(0.25 * fs_m) + 1 = 501` at `1000 Hz`) with cutoff `fc_eff = 40.0 Hz`, automatically capped to `min(fc_hz, 0.44 * fs_raw)` for slow `< 60 Hz` streams (clamped to `[0.5, 49.0] Hz`) to avoid imaging above a slow stream's own Nyquist.
6. Interpolate each stretch onto `t_m` via `CubicSpline(..., bc_type="not-a-knot")` (falling back to linear `np.interp` for `2-3` sample chunks) and decimate in one fused polyphase step via `scipy.signal.resample_poly(x_m, 1, M, axis=0, window=h_fir, padtype="line")`.
7. For orientations, return **both** unprojected `R_lin` and polar-SVD-projected `R_so3` (`project_so3_mat_and_rot`, enforcing `det = +1`).

### 4.2 Why `3x3` Rotations (`R_lin`) Are NEVER SVD-Projected Before `d^2/dt^2`

The rigid-body joint-acceleration identity is linear in the sensor's `3x3` rotation matrix `R(t)` and world linear acceleration `a(t)`:

```text
a_joint(t) = a(t) + R''(t) u
```

Applying the **exact same linear time-invariant operator `L`** (Kaiser FIR + zero-phase SOS filter) to both sides preserves the equation identically:

```text
L[a_joint] = L[a] + L[R''] u = L[a] + (L[R])'' u = L[a] + R_lin'' u
```

Because low-pass filtering linearly averages rotation matrices across changing orientations, `L[R]` shrinks slightly inside the convex hull of `SO(3)` (singular values `< 1`). Re-projecting `R_lin` back onto `SO(3)` via polar SVD **before** differentiating (`R_proj = polar(L[R])`) applies a nonlinear time-varying rescaling that destroys `L[R''] = (L[R])''`. As proven in Section 6.2, differentiating `R_proj''` instead of `R_lin''` inflates residual RMS by **`5.2-5.6x`** on `1.5 Hz` arms (`||R_lin'' - R_proj''||_F` reaches `173%`!) and **`1.7-2.6x`** on `3.5 Hz` walking knees.

**Locked rule:** Keep `R_lin` strictly unprojected for every `d^2/dt^2` kinematic term (`R4`, `R7`, `R8`, `R9`, `R12`). Use SVD-projected `R_so3` strictly for pure orientations, angular velocity `omega`, standing geometry, and visualization.

### 4.3 Exact `R3` Uniform `100 Hz` Four-Copy Filter Bank & `R4` Pre-Filter Polarity Order

`r3_filter_bank.py` builds four explicit bands directly on `R2`'s synchronized `100 Hz` output (zero `2:1` decimation):

| Band | Filter Operator (`fs = 100 Hz`) | Nominal Cutoff | Poles / Phase | Edge Tail (`tail_s`) | Physical Role |
|---|---|---:|---|---:|---|
| `geom` | Direct pass-through of `R2` `40 Hz BW` output (no extra SOS) | `40.0 Hz` | Linear-phase FIR | `0.00 s` | Alias-free upright posture, standing anchors, `g_pcb` tilt checks, full-band inspection |
| `body_3_5hz` | 2x cascaded critically damped 2nd-order bilinear `sosfiltfilt` (`zpSVF4`) | `3.5 Hz` | 8-pole zero-phase (`f^-8`) | `0.50 s` (`50` smp) | Body/leg `SVF` kinematics, `R4` polarity, `R7`/`R8` heading & mounting (suppresses `~6 Hz` wobble & heel strikes) |
| `arm_1_5hz` | 2x cascaded critically damped 2nd-order bilinear `sosfiltfilt` (`zpSVF4`) | `1.5 Hz` | 8-pole zero-phase (`f^-8`) | `1.10 s` (`110` smp) | Rigid elbow `ARM_CHA` kinematics (rejects `2-4 Hz` wrist compliance; effective `-3 dB` `~0.49 Hz`) |
| `strap_4_2hz` | 2x cascaded 2nd-order Butterworth `sosfiltfilt` (`butter2x2`) | `4.2 Hz` | 8-pole zero-phase (`f^-8`) | `0.50 s` (`50` smp) | Band-2 `R12` 3D strap lever-arm (`u_b`) polish & quiet-window BCLS without biasing mounting |

Each filtered band packs `[R_lin (9 ch), pos/lin_acc (3 ch)]` into one contiguous array per `chunk_ok` run and applies `_apply_sos_chunked` (`padtype="odd"`, `want_pad = max(12, round(3 / (2*pi*fc) * 100))`, skipping chunks `< 12` samples). Chunks shorter than `max(12, 2 * tail_n + 4)` are discarded; longer chunks fold `tail_n` edge samples on both sides into `discarded_mask` and recompute `deriv_observed_mask` with `pad_samples = 1` so derivatives never cross bridged or discarded edges.

**Why `R4` polarity correction MUST run pre-filter (`pipeline_r1_r4.py:174-187`):**
A hardware accelerometer axis flip `O in O_24` acts in the sensor's **local PCB frame**: `a_corr_world(t) = R(t) O R(t)^T a_raw_world(t)`. Because `R(t) O R(t)^T` rotates with the body, it does **not** commute with world-frame resampling or low-pass filtering (`L[R O R^T a] != R O R^T L[a]`). Therefore:
1. `pipeline_r1_r4.py` builds `body_3_5hz` first.
2. `r4_polarity.py` (`verify_and_fix_polarity`) evaluates all `48` matrices (`24` proper `O_24` `det = +1` + `24` improper `-O_24` `det = -1`, matching `IkMath.kt` index ordering `0: I, 1: Rx180, 2: Ry180, 3: Rz180`) using vectorized closed-form `6x6` ridge-LS (`RIDGE = 0.05`, `U_CAP = 0.45 m`, `N_YAW = 12` coarse + `15`-point `+/-15 deg` fine refinement) on unprojected `d^2(R_lin)/dt^2` strictly inside `deriv_observed_mask`.
3. Any confirmed improper (`det = -1`) or ambiguous flip is **quarantined** (never flipped).
4. Any confirmed proper flip (`det = +1`) rotates a **copy** of raw `st["lin_acc"]` via `R_raw @ (O @ (R_raw^T @ a_raw))`, calls `update_imu_lin_acc_100hz` (`R2B`, preserving `ck = ckq & cka`), and re-filters `body_3_5hz` for that single sensor (`< 5 ms`).
5. Only after `R4` completes does `pipeline_r1_r4.py` build `geom`, `arm_1_5hz`, and `strap_4_2hz` from the polarity-corrected preconditioned streams.

---

## 5. Verified Code Map (`unified_proportions_and_mounting_v3_4/`)

Every module, line count, function, constant, and mask below was verified directly against the committed promoted Python reference in [unified_proportions_and_mounting_v3_4/](../../unified_proportions_and_mounting_v3_4/README.md) (zero bugs or unintended discrepancies found vs the finalized `100 Hz` design).

| Stage | Promoted File | Lines | Verified Symbols, Constants, Masks & Line Anchors |
|---|---|---:|---|
| **`R1`** | [r1_loader.py](../../unified_proportions_and_mounting_v3_4/r1_loader.py) | `380` | `MAGIC = b"SLIMEHR1"` (`776 B`, `L12-15`), `MAGIC_V2 = b"SLIMEHR2"` (`884 B`, `L13-16`), `OPTICAL_SENSORS`, `IMU_SENSORS`, `SENSORS` (`L18-20`), `SENSOR_TO_IMU_IDX` / `SENSOR_TO_OPT_IDX` / `SENSOR_TO_FLAG_BIT` (`L23-48`), `_compute_sample_time_s` (`age_ms > -0.5`, `L109-118`), `rot_to_cum_rotvec_deg` (`L121-162`), `compute_omega_from_R` (`L165-185`), `load_slimebin_raw` (`L188-280`, outputs `t_sample_s`, `t_sample_acc_s`, raw `pos_xyz_m` with zero height offset), `list_curated_recordings` (`13` captures incl. `005400`, `L283-380`). |
| **`R2`** | [r2_precond.py](../../unified_proportions_and_mounting_v3_4/r2_precond.py) | `503` | Constants (`L15-36`): `GRID_HZ = 100.0`, `DT_GRID = 0.01`, `FS_MID_DEFAULT = 1000.0`, `PRECOND_FC_HZ = 40.0`, `KAISER_BETA = 8.0`, `HALF_WIN_S = 0.25`, `MAX_AGE_MS = 50.0`, `MAX_BRIDGE_S = 0.15`, `FREEZE_MIN_S = 0.15`, `MIN_DT_S = 5e-4`, `QUAT_NORM_TOL = 0.05`, `IMU_IMPACT_MPS2 = 45.0`, `IMU_FLATCLIP_MPS2 = 7.8 * 9.80665`, `IMU_RAIL_MPS2 = 7.0 * 9.80665`, `IMPACT_PAD_S = 0.015`, `OPT_JUMP_PAD_S = 0.020`, `OPT_JUMP_V_HEAD = 3.5`, `OPT_JUMP_OM_HEAD_DPS = 550.0`, `OPT_JUMP_V_HAND = 10.0`, `OPT_JUMP_OM_HAND_DPS = 2000.0`. Helpers: `contiguous_runs` (`L39-46`), `project_so3_mat_and_rot` (`L49-71`), `_pad_mask_time` (`L74-92`), `dedup_strict_time` (`L95-120`), `compute_deriv_observed_mask` (`pad_samples = 1`, `L123-134`), `_kaiser_fir` (`L138-141`). Core stages: `detect_raw_valid_mask` (`R2A`, SteamVR (OpenVR driver API) velocities gated only at `L181-185`, `L145-248`), `precond_resample_100hz` (`R2B`, slow-stream cap `0.44 * fs_raw` for `fs_raw < 60.0` at `L267`, `L251-334`), `_merge_channel_masks` (`ck = ckq & ckv`, `L337-351`), `update_imu_lin_acc_100hz` (`L354-374`), `precondition_imu_stream` (`L377-420`), `precondition_streams` (`L423-503`). |
| **`R3`** | [r3_filter_bank.py](../../unified_proportions_and_mounting_v3_4/r3_filter_bank.py) | `233` | `BANDS = ["geom", "body_3_5hz", "arm_1_5hz", "strap_4_2hz"]` (`L31`), `_BAND_SPECS` (`L34-39`), `_build_band_sos` (`L42-48`, exact bilinear critically damped `svf4` and `butter(2)`), `_BAND_SOS` (`L51-55`), `_apply_sos_chunked` (`2` cascaded `sosfiltfilt` passes, `padtype="odd"`, `L58-72`), `d2_uniform_chunked` (`L75-87`), `filter_single_sensor_band` (`L90-221`, exports `R_so3`, `R_raw`, unprojected `R_lin`, `lin_acc`, `pos_xyz_m`, `chunk_ok`, `observed_mask`, `bridged_mask`, `discarded_mask`, `deriv_observed_mask`), `build_band_copy` (`L224-233`). |
| **`R4`** | [r4_polarity.py](../../unified_proportions_and_mounting_v3_4/r4_polarity.py) | `392` | Constants (`L13-19`): `N_YAW = 12`, `RIDGE = 0.05`, `U_CAP = 0.45`, `EXC_THRESH = 0.35`, `MIN_EXC = 30`, `MAX_EXC = 220`, `FALLBACK_TOP = 120`. Functions: `build_o24_tables` (`ALL48_MATS`, `ALL48_LABELS`, `ALL48_DETS`, `L22-59`), `_eval_ops_on_yaws` (factored BLAS Gram contractions, `L65-124`), `_score_pair` (`L127-212`), `_apply_proper_flip_to_raw_and_refilter` (rotates copy of raw `lin_acc`, calls `update_imu_lin_acc_100hz` + `filter_single_sensor_band`, `L215-242`), `verify_and_fix_polarity` (uses unprojected `body_band[s]["R_lin"]` on `deriv_observed_mask`, `L245-392`). |
| **Orch** | [pipeline_r1_r4.py](../../unified_proportions_and_mounting_v3_4/pipeline_r1_r4.py) | `211` | `_raw_omega_and_opt_acc` (`L21-59`), `_build_raw_rot_refs` (`L62-89`), `_build_raw_outputs` (viewer-facing raw display mask preserving rejected faults without repeated-poll dashes, `L92-167`), `run_pipeline_r1_r4` (`R1 -> R2A/R2B -> body_3_5hz -> R4 -> remaining R3 bands -> raw_out`, `L170-211`). |

### 5.1 Evolution & Code-vs-History Reconciliation

Comparing early `v3.1` notes against promoted `v3.4` code confirms every change was an intentional upgrade rather than an accidental divergence:

- **Pre-`100 Hz` early `v3.1` -> Finalized `100 Hz` `v3.4`:** Early `v3.1` initially loaded `SLIMEHR1` only, used linear+SLERP with an experimental `_optical_const_step_mask`, ran `Butter2`/`Butter3` directly on canonicalized 4-vector quaternions with renormalization, and did not exclude bridged endpoints from derivatives. An intermediate iteration briefly used a `200 Hz` chunked cubic working grid and fed SteamVR (OpenVR driver API) `lin_vel` into `R3` on `005400`. All of those were explicitly retired and replaced by the finalized `100 Hz` Kaiser polyphase `R2B` + 8-pole linear-`R_lin` `R3` + pre-filter `R4` code now committed in `unified_proportions_and_mounting_v3_4/`.
- **Exact slow-stream cutoff constant:** Earlier handoff prose noted capping slow streams (`< 60 Hz`) `"below 0.45 * fs_raw"`; the exact promoted code constant at `r2_precond.py:267` is `0.44 * fs_raw` (clamped to `[0.5, 0.49 * fs_out]`).
- **`r1_loader.py` line count:** `380` lines in promoted `v3.4` vs `376` in early `v3.1` due to robust `sessions_highrate/` parent-directory discovery in `list_curated_recordings()` (`L285-289`).

---

## 6. Microscope A/B & Unit Verification Closure

To preserve strict audit provenance, verification results below are explicitly separated into three cohorts: **(A)** Post-`100 Hz` synthetic and front-end sanity checks, **(B)** Post-`100 Hz` exact-intersection Microscope A/B proof (`005400` + `011126`), and **(C)** Pre-`100 Hz` `R1..R4` unit verification suite plus post-`100 Hz` promoted `v3.4` confirmation.

### 6.1 Post-`100 Hz` Synthetic & Real Front-End Sanity Checks

- **Synthetic irregular `~170 Hz` jittered stream -> `100 Hz` (`fc = 40 Hz`, `501`-tap Kaiser FIR `beta = 8.0`):**
  - Passband (`5 + 25 Hz`) zero-phase lag: **`0.00053 ms`** (`5 Hz`), **`0.00006 ms`** (`25 Hz`).
  - Aliasing test (`5 + 25 + 70 Hz`): passband gain error `0.00003` (`5 Hz`), `0.00114` (`25 Hz`); `70 Hz -> 30 Hz` alias rejection **`71.98 dB`**. With `2%` `25 ms` random holes on `5 + 25 Hz`, amplitude error stays `0.00026` (`5 Hz`) and `0.029` (`25 Hz`).
- **Real `005400` (`SLIMEHR2`, `102.82 s`, `10,283` grid samples @ `100 Hz`, `0` NaNs):**
  - Time-domain fidelity at `40 Hz BW`: `HEAD pos` RMS `0.05 mm` (median `0.02 mm`), `HEAD rot` median `0.006 deg`, `CHEST rot` median `0.007 deg`, `CHEST acc` median `0.043 m/s^2` (removed `> 40 Hz` noise).
  - Discarded fraction (`HEAD` `94.7 Hz`, `L_CTRL` `94.6 Hz`, `CHEST` `182.1/182.2 Hz`): `0.00%` (`geom` `40 Hz BW`), `0.97%` (`3.5 Hz` `0.50 s` tails), `2.14%` (`1.5 Hz` `1.10 s` tails).
- **Edge-capture fault masking (`072519`, `051622`, `0` NaNs):** `072519` flagged `13` optical fault rows on `HEAD` and `L_CTRL` (`disc 0.29% / 3.46% / 7.28%`, `CHEST 4.35% / 16.62% / 20.43%`); `051622` `CHEST` `disc 2.83% / 11.56% / 17.17%`.

### 6.2 Post-`100 Hz` Exact-Intersection Microscope A/B Proof (`005400` + `011126`)

Three front-end pipelines were compared strictly on the **exact intersection of `deriv_observed_mask`** (`n_A == n_B == n_C == n_common` on every row; max `10,181` on `005400`, `4,723` on `011126`, zero outlier or dropout inflation; `R4` polarity verified identity `I` on all `9` IMUs for both captures and both pipelines):

- **Pipeline A (`Prev v3.1`):** Intermediate `200 Hz` chunked cubic -> `sosfiltfilt` -> `2:1` decimate to `100 Hz`; on `005400` optical slots uses SteamVR (OpenVR driver API) `lin_vel` (`d1/dt`); on `011126` uses `pos` `d2/dt2`.
- **Pipeline B (`Prev v3.1 + Pose-Deriv Only`):** Same `200 Hz` `v3.1` front end, switching `005400` optical acceleration strictly to filtered `pos` `d2/dt2` and unprojected `R_lin''` (isolating SteamVR velocity vs pose derivative; on `011126`, `A == B` to exact machine zero `0.0`).
- **Pipeline C (`Final Universal 100 Hz Precond`):** `R2A` + `precond_resample_100hz(..., fc_hz=40.0)` -> uniform `100 Hz` 8-pole zero-phase `R3`, optical `lin_acc` strictly from filtered `pos` `d2/dt2`, unprojected `R_lin''`, `ck = ckq & cka` (catching `17-162` quiet-hold `ckq` vs `cka` diffs on `011126`, `0` on `005400`).

#### Finding 1: Dropping SteamVR (OpenVR Driver API) `lin_vel` (`A -> B/C`) Cuts Elbow RMS `2.4-2.5x` & Removes `~5 cm` Lever Bias

`005400` (`SLIMEHR2`) `1.5 Hz` elbow link (`L_CTRL <-> L_UA`, `R_CTRL <-> R_UA`; `opt_lead_ms > 0` means optical leads IMU):

| Link / Phase | `n` | `tau=0` RMS A / B / C (`m/s^2`) | Opt RMS (lead ms) A / B / C | Opt `cos_3d` A / C | `tau=0` `|uO|` A -> C (cm) | Opt `|uI|` A / C (cm) |
|---|---:|---|---|---|---|---|
| `L` `full` | `10,061` | `0.2205 / 0.1518 / 0.1519` | `0.2140 (-26) / 0.1418 (+28) / 0.1419 (+29)` | `0.9444 / 0.9744` | `43.94 -> 39.45` | `16.23 / 16.02` |
| `L` `squats` | `2,081` | `0.1487 / 0.1219 / 0.1220` | `0.1486 (-1) / 0.1185 (+25) / 0.1186 (+26)` | `0.9339 / 0.9574` | `47.23 -> 41.55` | `15.17 / 14.96` |
| `L` `hip_circles` | `1,101` | `0.1101 / 0.0896 / 0.0896` | `0.1035 (+34) / 0.0755 (+36) / 0.0755 (+35)` | `0.9622 / 0.9858` | `48.48 -> 42.34` | `10.04 / 12.08` |
| `L` `walk` | `401` | `0.2059 / 0.0995 / 0.0995` | `0.1579 (-60*) / 0.0995 (+1) / 0.0995 (+1)` | `0.9853 / 0.9940` | `45.47 -> 36.61` | `26.11 / 11.31` |
| `L` `turns` | `1,551` | `0.2834 / 0.1694 / 0.1694` | `0.2233 (-56) / 0.1552 (+25) / 0.1552 (+24)` | `0.9818 / 0.9914` | `40.77 -> 37.43` | `24.50 / 16.30` |
| **`L` `arms`** | **`1,051`** | **`0.3151 / 0.1328 / 0.1329`** | **`0.2893 (-31) / 0.1171 (+17) / 0.1172 (+17)`** | **`0.9670 / 0.9937`** | **`46.39 -> 42.91`** | **`18.97 / 16.85`** |
| `R` `full` | `10,054` | `0.2177 / 0.1543 / 0.1544` | `0.2090 (-33) / 0.1486 (+24) / 0.1486 (+22)` | `0.9454 / 0.9713` | `43.03 -> 38.69` | `17.64 / 17.99` |
| `R` `squats` | `2,081` | `0.1540 / 0.1152 / 0.1152` | `0.1534 (+14) / 0.1062 (+45) / 0.1063 (+46)` | `0.9081 / 0.9532` | `45.19 -> 40.22` | `15.71 / 15.26` |
| `R` `hip_circles` | `1,101` | `0.0930 / 0.0655 / 0.0656` | `0.0930 (+3) / 0.0616 (+21) / 0.0616 (+21)` | `0.9690 / 0.9871` | `45.63 -> 43.55` | `14.89 / 13.25` |
| `R` `walk` | `401` | `0.1979 / 0.0699 / 0.0700` | `0.1138 (-60*) / 0.0695 (+5) / 0.0695 (+5)` | `0.9945 / 0.9978` | `50.88 -> 37.03` | `18.31 / 7.00` |
| `R` `turns` | `1,551` | `0.2734 / 0.1939 / 0.1939` | `0.2435 (-55) / 0.1902 (+19) / 0.1902 (+19)` | `0.9723 / 0.9846` | `42.09 -> 37.10` | `16.98 / 19.16` |
| **`R` `arms`** | **`1,044`** | **`0.3337 / 0.1386 / 0.1386`** | **`0.3086 (-34) / 0.1192 (+20) / 0.1193 (+20)`** | **`0.9615 / 0.9932`** | **`44.44 -> 40.88`** | **`19.43 / 18.94`** |

*(`*` Pipeline `A` hit the `-60 ms` sweep boundary on `walk` due to internal `lin_vel` vs `R_lin''` timing contradiction. Arm-sweep RMS drops **`2.37x` (L)** and **`2.41x` (R)** at `tau = 0`, **`2.47x` / `2.59x`** at matched optimal lead, and up to **`2.69x` / `2.80x`** from `A(tau=0)` to `C(opt)`. Fitted `|u_CTRL|` `39.45 / 38.69 cm` aligns cleanly with `011126` `full` `40.95 / 38.46 cm`.)*

On `005400` `HEAD <-> CHEST` (`3.5 Hz`, `n = 10,181` full): because `HEAD` has negligible velocity-origin offset (`0.18 cm`), Pipeline `A`'s unpredicted `lin_vel` looked lower at `tau = 0` (`0.1205` vs `B/C` `0.1537 / 0.1540 m/s^2`) solely because raw pose leads IMU by `+32..+37 ms`. Once that single unified SteamVR pose lead is compensated (`+35 ms`), `B/C` strictly beats `A` in every dynamic phase (`full`: **`0.1053` vs `0.1195 m/s^2`**, `-11.8%`; `squats`: `0.0628` vs `0.0684`; `walk`: `0.1067` vs `0.1115`; `turns`: `0.1545` vs `0.1683`; cross-phase `u_CHEST` `maxPW` tightens to `5.37 cm` vs `A`'s `6.45 cm`). On `011126` (`SLIMEHR1`), `HEAD <-> CHEST` sits at `0..+1 ms` (`0.1053 m/s^2`, `u_CHEST` `maxPW = 5.09 cm`), while both controllers show a real upstream `~13 ms` optical lag (`-12..-14 ms`, `R_CTRL` turns `-26 ms`).

#### Finding 2: `-81.95..-87.60 dB` High-Band Anti-Aliasing (`40 Hz BW` vs Unfiltered `geom`)

Welch PSD band RMS (`lin_acc` 3D norm) across `005400` and `011126`:
- **Passband preservation:** `0-10 Hz` is **`0.00 dB`** lossless (`<= -0.07 dB` quiet); `10-20 Hz` is `-0.01..-0.24 dB`; `20-35 Hz` is `-0.04..-1.24 dB`.
- **Stopband rejection:** `35-45 Hz` drops `-3.24..-5.86 dB`; **`45-50 Hz` drops `-81.95` to `-87.60 dB`** (to `~0.0000 m/s^2`).
- **Direct Nyquist alias-fold proof (`005400` `walk`, `45-50 Hz`):**
  - `R_SH`: `nat200 = 0.2092`, `src(50-55 Hz) = 0.1719`, `pred_alias = 0.2707`, old unfiltered `geom = 0.3062` (**`+3.31 dB`** fold above `nat200`), `bw40 = 0.0000` (**`-87.60 dB`**).
  - `L_SH`: `nat200 = 0.1854`, `src(50-55 Hz) = 0.1570`, `pred_alias = 0.2430`, old unfiltered `geom = 0.2571` (**`+2.84 dB`** fold above `nat200`), `bw40 = 0.0000` (**`-86.45 dB`**).

#### Finding 3: Proof of the `1.7-5.6x` `R_proj''` Error Trap

| Link / Band / Phase | Recording | Unprojected `R_lin''` RMS (`m/s^2`) | SVD-Projected `R_proj''` RMS (`m/s^2`) | Penalty / Impact |
|---|---|---:|---:|---|
| `L_CTRL-L_UA` (`1.5 Hz`, `arms`, `tau=0`) | `005400` | **`0.1329`** | `0.7429` | **`5.6x` worse** (`|uO|` collapses `42.9 -> 26.9 cm`, `|uI|` `17.0 -> 31.7 cm`) |
| `R_CTRL-R_UA` (`1.5 Hz`, `arms`, `tau=0`) | `005400` | **`0.1386`** | `0.7202` | **`5.2x` worse** |
| `L_TH-L_SH` (`3.5 Hz`, `walk`) | `005400` | **`0.2485`** | `0.6032` | **`2.4x` worse** (`+0.355 m/s^2`) |
| `R_TH-R_SH` (`3.5 Hz`, `walk`) | `005400` | **`0.2310`** | `0.6070` | **`2.6x` worse** (`+0.376 m/s^2`) |
| `L_TH-L_SH` (`3.5 Hz`, `walk`) | `011126` | **`0.2485`** | `0.4249` | **`1.7x` worse** (`+0.176 m/s^2`) |
| `R_TH-R_SH` (`3.5 Hz`, `walk`) | `011126` | **`0.2201`** | `0.4538` | **`2.1x` worse** (`+0.234 m/s^2`) |
| `L_TH-L_SH` / `R_TH-R_SH` (`4.2 Hz`, `walk`) | `005400` | **`0.6161 / 0.6106`** | `0.8450 / 0.9315` | `1.4-1.5x` worse |
| `L_TH-L_SH` / `R_TH-R_SH` (`4.2 Hz`, `walk`) | `011126` | **`0.6081 / 0.5440`** | `0.6568 / 0.6493` | `1.1-1.2x` worse |

*(Note: Using unprojected `R_lin''` also brings `3.5 Hz` walking distal shin `|u_SH|` [`35.4-36.8 cm`] into clean agreement with `4.2 Hz` [`34.1-36.7 cm`], whereas `R_proj''` artificially compressed it to `30.1-32.7 cm`.)*

#### Finding 4: Lossless `100 Hz` (`C`) vs `200 Hz` (`B`) Parity & Biomechanical Preservation

- **Optics & arms:** RMS matches within **`<= 0.0004 m/s^2`** across every phase of `005400` and `011126`; levers match within `0.00-0.09 cm`.
- **Internal IMU-IMU (`6` joints across `3.5 Hz` and `4.2 Hz`):** Matched-operator RMS matches within **`+0.04%..+0.32%`** (`0.0001-0.002 m/s^2`, verified to come solely from bilinear frequency pre-warping at `fs = 100` vs `200 Hz`: `+0.035 dB` at `2 Hz`, `-0.31 dB` at `6 Hz`); Pearson correlation agrees to `<= 0.0003`; inter-IMU lag agrees to **`0.00-0.05 ms`**; lever arms agree within **`0.001-0.029 cm`** on `59/60` joint-phase pairs (the lone `0.226 cm` pair on `011126` `4.2 Hz` `HIP-L_TH` traced to a `1.0 deg` fine-grid yaw snap).
- **Real biomechanics intact:** Knee-hinge 3D swing-twist (`3.5 Hz`, `|omega_rel| > 30 deg/s`) matches to **`0.001-0.010 deg`** (`dYaw = 0.000 deg` on all `4` knees), preserving real squat-vs-walk knee-hinge shift (`~8.7-11.3 deg`), squat-vs-walk strap shifts (`0.00-0.02 cm` parity), and early-vs-late bend repeatability (`0.2-1.4 deg` on `005400`, `3.0-5.1 deg` on `011126`).

### 6.3 `R1..R4` Masking & `O_24` Polarity Verification (Provenance Explicitly Separated)

**Cohort A - Pre-`100 Hz` `R1..R4` Unit Verification Suite (`VERIFY_R1_R4`, early `v3.1` on `12` curated `SLIMEHR1` captures, `11 s` total, exit `0`):**

| Check | Result | Measured Metrics (Pre-`100 Hz` `VERIFY_R1_R4`) |
|---|---|---|
| Curated runtime & NaN/Inf (`12` captures) | **PASS** | `0.300-0.718 s/capture`, `0` NaN/Inf across all `12` |
| Clean false flips / quarantines (`9` Dec 18-20 captures) | **PASS** | **`0/9` false flips, `0/9` quarantines** |
| `051622` `9.13 g` `R_SH` impact (fr `3749`, `t = 23.0771 s`) | **PASS** | `raw_peak = 89.54 m/s^2`, `raw_valid = False`, `grid_disc = (True, True)`, all `6` neighbors `OK`; motivated `age_ms > -0.5` fix for `HIP` `-0.00 ms` float race |
| `072519` optical jump (fr `3503`, `t = 21.3666 s`) | **PASS** | `raw_bad = True` & `geom_disc = True` on `HEAD/L_CTRL/R_CTRL`; **`99.73%`** of `1,459` benign 3-device batch ticks survive |
| Synthetic `HIP Rz180` (`idx = 3`, proper) | **PASS** | `det = +1`, `op = Rz180`, `inv_ok = True`, `flip = True`, `r2: 0.620 -> 0.985` |
| Synthetic `CHEST Rx90` (`idx = 6`, proper) | **PASS** | `det = +1`, `op = p021s++-` (`Rx90^-1`), `inv_ok = True`, `flip = True`, `r2: 0.663 -> 0.966` |
| Synthetic `R_TH Rz180` (`idx = 3`, proper) | **PASS** | `det = +1`, `op = Rz180`, `inv_ok = True`, `flip = True`, `r2: 0.637 -> 0.958` |
| Synthetic `HIP -I` (`idx = 24`, improper) | **PASS** | `det = -1`, `op = -I`, `flip = False`, `quar = True`, `r2: 0.661 -> 0.986` |
| Synthetic `L_SH -Rz180` (`idx = 27`, improper) | **PASS** | `det = -1`, `op = -Rz180`, `flip = False`, `quar = True`, `r2: 0.036 -> 0.890` |
| Real `user1_134508` 6T `HIP Rz180` | **PASS** | `det = +1`, `op = Rz180` (`idx = 3`), `flip = True`, `quar = False`, `r2: 0.456 -> 0.648`, `margin = +0.191` |
| No pre-load height offset | **PASS** | `HEAD max |raw_out - file_raw| = 0.000000e+00 m` |

*(During that pre-`100 Hz` verification, factoring 3-operand einsums into BLAS matmuls in `r4_polarity.py` also cut `R4` time from `2.46 s` to `~0.25 s`, a `~6.5x` end-to-end speedup.)*

**Cohort B - Post-`100 Hz` Promoted `v3.4` Confirmation:**
After upgrading `R1..R4` to universal `100 Hz` Kaiser preconditioning and unprojected `R_lin''`, the promoted `unified_proportions_and_mounting_v3_4/` stack re-confirmed end-to-end across **`14/14` unit invariants** and **`70/70` cold multi-user runs (`0` errors)** (see [PROTOTYPE_V34_BUILD_REPORT.md](../../unified_proportions_and_mounting_v3_4/PROTOTYPE_V34_BUILD_REPORT.md) and [UNIFIED_PROPORTIONS_AND_MOUNTING_V34_20261225.md](./UNIFIED_PROPORTIONS_AND_MOUNTING_V34_20261225.md)):
- `005400` and `011126` verified `R4 = I` (`det = +1`, `flipped = False`, `quarantined = False`) on all `9/9` IMUs.
- `user1_134508` cleanly unflipped `HIP = Rz180` pre-filter (`R4`) across every decoupled branch and in promoted `v3.4` (`FTS` `ancR = +5.10 deg`, `rawFl = -12.4 cm` after `R10` `R_TH` tilt-slip attribution).
- `Invariant #5` confirmed `SLIMEHR2` opt-in `Slerp` orthogonality (`max |R^T R - I| = 8.88e-16` over `246,840` matrices), unprojected `R_lin`, and exact `0.0` `SLIMEHR1` `tau = 0` fallback on `225542`.
- `Invariant #6` confirmed `16/16` core modules resolve strictly inside `unified_proportions_and_mounting_v3_4/` with zero scratch imports.

---

## 7. Locked `NO-GO` Rules for Future Front-End & Kotlin `alpha/v2` Port

Any future Phase-3 Python work or Kotlin port into `SlimeVR-Server` (`CalibPreprocess.kt` / `DspFilters.kt` / `CalibCoresets.kt`) MUST uphold these locked front-end invariants:

1. **NEVER mix SteamVR (OpenVR driver API) `lin_vel` / `ang_vel` with `R_lin''` in kinematics:** Controller `vVelocity` sits `~5.1-5.2 cm` off the `mDeviceToAbsoluteTracking` origin and `~22-34 ms` out of time sync with forward-predicted pose (`2.4-2.5x` elbow RMS penalty). Use SteamVR velocities strictly as an `R2A` arrival gate (or offline diagnostic pose-lead indicator), never as kinematic acceleration.
2. **NEVER SVD-project (or quaternion-renormalize) `R_lin` before `d^2/dt^2`:** Projecting low-pass-filtered rotation matrices onto `SO(3)` before double differentiation breaks `L[a_joint] = L[a] + L[R]'' u` and inflates residuals **`1.7-5.6x`**. Keep `R_lin` strictly unprojected for all second-derivative rigid-body terms; use `R_so3` only for pure orientations and `omega`.
3. **NEVER mutate raw arrays or differentiate across bridged/discarded masks:** Raw hygiene (`R2A`) runs strictly before resampling/filtering on true arrival timestamps (`t_sample_s`, `t_sample_acc_s`), never `t_record_s`. Always intersect channel chunk masks (`ck = ckq & ckv`) and gate every derivative on `deriv_observed_mask` (excluding bridged interiors, discarded samples, and `+/-1` adjacent endpoints). Never add undivided second-difference constant-velocity rejectors (like retired `_optical_const_step_mask`).
4. **NEVER run `R4` `O_24` polarity flips post-filter:** Local axis flips `R(t) O R(t)^T` do not commute with world-frame linear filtering. Always rotate a copy of raw pre-filter `lin_acc`, re-run `R2B` resampling (`ck = ckq & cka`), and re-filter `R3` bands for the flipped tracker only; always quarantine `det = -1` reflections and ambiguous winners.
5. **NEVER downsample without anti-aliasing or resurrect the `200 Hz` working grid:** Use one shared `100 Hz` (`40 Hz BW`) linear-phase preconditioning operator (`-82..-88 dB` stopband at `45-50 Hz`, slow-stream cap `0.44 * fs_raw` below `60 Hz`), and never leave unfiltered `geom` exposed to `50-55 Hz` walking Nyquist folding.
6. **Keep online IMU-to-HMD auto-`tau` OFF by default (`NO-GO #4`):** Cross-capture IMU-vs-HMD lag varies widely and noisy online cross-correlation adds fragility without solving floor-free stature observability (see [UNIFIED_CALIBRATION_5IN_AND_SIGNAL_FORENSICS_20261221.md](./UNIFIED_CALIBRATION_5IN_AND_SIGNAL_FORENSICS_20261221.md) Section 6). Keep `use_openvr_pose_lead_tau = False` (`tau = 0.0`) as the default contract unless Nikki explicitly authorizes an opt-in SteamVR-only `pose-vs-vel` experiment on `SLIMEHR2` captures.
7. **Zero pre-load height shifts and zero raw floor-contact shortcuts:** Never shift raw optical heights during `R1` load, never reintroduce hidden `1.62 m` height priors or silent `alphaFl` pulls, and never treat raw VR controller-on-floor touches as an exact physical floor anchor.
