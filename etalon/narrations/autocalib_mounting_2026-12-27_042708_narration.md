# Sensor-Verified Movement Timeline & Signal Summary: `autocalib_mounting_2026-12-27_042708`

- **Recording:** `sessions_highrate/autocalib_mounting_2026-12-27_042708.slimebin` (`SLIMEHR2` v2, `7,595` frames, `39.640 s` / `0:39.64` frame span, `meta durationS = 39.645 s`, `191.599 Hz`, `0` dropped frames, `0` `pauseTracking` frames, `0` resets inside this file; live `reset_counter = 2` throughout)
- **Cohort & Hardware:** `next_gen_v1`, `9T` custom SmolBrain `ICM-45686` (`HID`, `Filtering = none / 0.0`), Meta Quest Pro HMD + both 6-DoF controllers (`100%` connected, `100%` OpenVR optical active, `100%` nonzero velocity, full `89.96 Hz` optical update rate), `SlimeVR-Server a8ccfce53` (`slimevr.jar` SHA-256 `57CFC1D2AC5490CBB38BC350A5C23482FDDF8C94D0229BEE7F35639E3A0C0A04`).
- **Physical Tracker Placement Note (Nikki):** Waist tracker was intentionally mounted `~1.5 cm` left toward the left shoulder (about half a tracker width); chest ok, hip ok, legs/arms/ankles normal.
- **Session Context:** Dual-sink parallel Continuous Auto-Mount capture recorded inside `rec_2026-12-27_042342` (`t = 205.626..245.267 s` on the `042342` clock; exact `7,595 / 7,595` `nano_time` frame match with `0.0 m` HEAD diff and `0.0` IMU diff), starting `3.673 s` after the `HmdRecenterGuard` `recenter_shift` (`t = 201.953 s` in `042342`) and inheriting `042358`'s applied `boneOffsets`. `ContinuousAutoMount` applied `1.545 s` after this capture ended (`rc=3`, `type="mounting"`, at `t = 246.812 s` in `042342`), reproducing the **same right-leg inward/left bias** (`R_TH +6.4 deg`, `R_SH +10.1 deg` CCW vs HMD).
- **Privacy & Hygiene:** Pure ASCII (`0` bytes > 127), plain hyphens `-`, zero PII.

---

## 1. Nikki's Account vs. Raw-Signal Reconciliation

Nikki's verbal summary:
- Auto-Mount (`042708`): 1 ski pose, walk both ways, stand still, apply - which reproduced the **same right-leg bias** seen after initial Setup (`042358`).

Raw `SLIMEHR2` kinematics match every phase cleanly and confirm zero optical glitches and zero IMU RF bursts across the entire `39.64 s` capture.

---

## 2. Chronological Timeline (`0.000..39.640 s`, `S01..S07`)

| `t_start..t_end` (s) | Seg | Sensor-Verified Movement (`042708` Clock) | Raw Kinematics & Signal Quality Notes |
|---|---|---|---|
| `0.00..5.45` | `S01` | **Opening quiet stand** (`0:00-0:05.5`) | Right hand lowers from UI (`1.03 -> 0.72 m` in `0.0..1.4 s`), then long gyro-gated quiet stand (`1.41..5.45 s`, `4.04 s`, `hmdY = 1.6195 m +- 2.6 mm`, `yaw = +0.4 deg`, `pitch = +4.6 deg`, `|w_hmd| = 0.9-3.3 dps`, `|w_body| = 0.7-1.7 dps`). |
| `5.45..10.77` | `S02` | **Deep ski pose #1** (`0:05.5-0:10.8`) | Single deep forward bend (`hmdY < 1.30 m` `6.66..9.57 s`, min `0.9619 m` at `8.83 s`, `CHEST 66.0 deg`, `L_TH 71.6 deg`, `R_TH 67.5 deg`, `L/R_SH 24.9/22.0 deg`, `L/R_UA 76.5/75.6 deg`). |
| `10.77..13.50` | `S03` | **Quiet stand after ski pose** (`0:10.8-0:13.5`) | Gyro-gated upright stand (`2.73 s`, `hmdY = 1.6260 m +- 1.6 mm`, `yaw = -0.7 deg`, `pitch = +5.2 deg`). |
| `13.50..17.68` | `S04` | **Walk way #1 (clockwise / right arc)** (`0:13.5-0:17.7`) | Brisk turning walk (`2.23 m` XZ path, `0.53 m/s` med, `0.85 m/s` max) sweeping `-180.0 deg` CW (`yaw +0.1 -> -180.0 deg`). |
| `17.68..26.80` | `S05` | **Walk way #2 (counter-clockwise / left reversal & return)** (`0:17.7-0:26.8`) | Reversing immediately CCW (`17.68..21.10 s`, `1.95 m`, `0.60 m/s` med, `1.00 m/s` max, yaw `-180.0 -> +31.6 deg`, `+211.6 deg` CCW) and looping back to center (`21.10..26.80 s`, `2.61 m`, yaw `+31.6 -> -85.6 -> -15.0 deg`). Total walk block `13.5..26.8 s`: `6.80 m` path. |
| `26.80..35.00` | `S06` | **Re-position shuffle & downward check** (`0:26.8-0:35.0`) | Small centering steps (`1.18 m`, `yaw -15.0 -> -36.5 -> -1.1 deg`) and brief downward glance (`33..34 s`, `pitch = -25.6 deg`), raising right hand to `1.07-1.14 m` for UI. |
| `35.00..39.64` | `S07` | **Stand still & Apply UI** (`0:35.0-0:39.6`) | Calm upright hold (`35.57..36.93 s`, `hmdY = 1.6267 m +- 0.3 mm`, `yaw = -0.8 deg`), brief downward glance (`37.5..38.8 s`, `pitch = -13.1 deg`), and closing quiet stand (`39.10..39.64 s`, `hmdY = 1.6183 m`, `yaw = +1.3 deg`) with right hand at `1.15 m` to trigger Apply (`rc=3` fires `1.545 s` later at `t = 246.812 s` in `042342`). |

---

## 3. Signal Quality Verdict

- **Cleanest possible signal profile:** Full `89.96 Hz` unique-pose optical rate across `HEAD`, `L_HAND`, and `R_HAND` (`dt p50 = 10.49 ms`, max `age_ms = 19.52 ms`, **`0` optical freezes**, **`0` optical jumps**).
- **RF & Reseat:** `0` dropped frames, `0` `pauseTracking`, **`0` IMU RF staleness bursts > 100 ms**, `0` floor touches (`min hand Y = 0.590 m`, `L 0.5895 m` / `R 0.6085 m`), and **zero headset reseat** (`hmdY = 1.618-1.627 m` across matched-pitch stands).
