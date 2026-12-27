# Sensor-Verified Movement Timeline & Signal Summary: `autocalib_setup_2026-12-27_042358`

- **Recording:** `sessions_highrate/autocalib_setup_2026-12-27_042358.slimebin` (`SLIMEHR2` v2, `14,653` frames, `76.421 s` / `1:16.42` frame span, `meta durationS = 76.428 s`, `191.740 Hz`, `0` dropped frames, `0` `pauseTracking` frames, `0` resets)
- **Cohort & Hardware:** `next_gen_v1`, `9T` custom SmolBrain `ICM-45686` (`HID`, `Filtering = none / 0.0`), Meta Quest Pro HMD + both 6-DoF controllers (`100%` connected, `100%` OpenVR optical active, `100%` nonzero velocity, full `90.01 Hz` optical update rate), `SlimeVR-Server a8ccfce53` (`slimevr.jar` SHA-256 `57CFC1D2AC5490CBB38BC350A5C23482FDDF8C94D0229BEE7F35639E3A0C0A04`).
- **Physical Tracker Placement Note (Nikki):** Waist tracker was intentionally mounted `~1.5 cm` left toward the left shoulder (about half a tracker width); chest ok, hip ok, legs/arms/ankles normal.
- **Session Context:** Dual-sink parallel First-Time Setup capture recorded inside `rec_2026-12-27_042342` (`t = 15.465..91.887 s` on the `042342` clock; exact `14,653 / 14,653` `nano_time` frame match with `0.0 m` HEAD diff and `0.0` IMU diff). `PhysicsProportionsV2` applied `9.795 s` after this capture ended (`rc=1`, `type="mounting"`, at `t = 101.681 s` in `042342`).
- **Privacy & Hygiene:** Pure ASCII (`0` bytes > 127), plain hyphens `-`, zero PII.

---

## 1. Nikki's Account & Proportions Feedback

Nikki's verbal choreography summary:
- Head circles, look left, look right, ski pose 1, ski pose 2, stand up, arm movements in front / curls / elbows up, T-pose, hip moves, walk circles both ways, stop.

Nikki's post-Apply proportions and calibration impression:
- Calibration looked better overall, EXCEPT **right leg angled left/inward** (`R_TH +7.2 deg` / `R_SH +9.9 deg` CCW relative to HMD during post-Apply standing `126..133 s` in `042342`).
- Proportions feel: body/waist feels too long (`waistLength = 0.2589 m`), hips feel wider than usual (`hipsWidth = 0.2631 m` vs `shouldersWidth = 0.2677 m`), arms look best (`upperArmLength = 0.3136 m`, `lowerArmLength = 0.3040 m`).

---

## 2. Chronological Timeline (`0.000..76.421 s`, `S01..S12`)

Movements below reconcile Nikki's account with raw `SLIMEHR2` kinematics (headset pose, controller poses, and raw IMU angular rates and gravity-axis tilts).

| `t_start..t_end` (s) | Seg | Sensor-Verified Movement (`042358` Clock) | Raw Kinematics & Signal Quality Notes |
|---|---|---|---|
| `0.00..1.46` | `S01` | **Opening quiet stand** (`0:00-0:01.5`) | Gyro-gated upright stand (`hmdY = 1.6242 m +- 0.7 mm`, `yaw = +2.2 deg`, `pitch = +7.4 deg`, `|w_hmd| = 1.6 dps`, `|w_body| = 1.4 dps`). Right hand lowers from UI (`0.91 -> 0.73 m`). |
| `1.46..13.20` | `S02` | **Head circles** (`0:01.5-0:13.2`) | Continuous standing head circles (`yaw -29.5..+25.2 deg`, `pitch -10.0..+41.1 deg`, `roll -10.9..+9.4 deg`, `|w_hmd| = 61-91 dps`) while torso and legs stay still (`|w_body| < 6 dps`). |
| `13.20..17.76` | `S03` | **Look left, look right** (`0:13.2-0:17.8`) | Wide horizontal head yaw sweeps (`133.1 deg` total span, pitch flat `-1.5..+6.5 deg`): look left peaking `+67.5 deg` at `14.54 s`, return through center (`15.5 s`), look right peaking `-65.6 deg` at `16.75 s`. |
| `17.76..18.61` | `S04` | **Quiet stand before ski pose #1** (`0:17.8-0:18.6`) | Gyro-gated upright stand (`hmdY = 1.6179 m +- 1.3 mm`, `yaw = +4.3 deg`, `pitch = +4.2 deg`). |
| `18.61..23.16` | `S05` | **Deep ski pose #1** (`0:18.6-0:23.2`) | Deep forward bend (`hmdY < 1.30 m` `19.60..21.90 s`, min `0.9840 m` at `21.07 s`, `CHEST 62.8 deg`, `L_TH 71.9 deg`, `R_TH 68.1 deg`, `L/R_SH 20.5/19.6 deg`). Single brief `HIP` RF staleness burst at `20.695..20.806 s` (max `213.0 ms`, `0` drops). |
| `23.16..23.55` | `S06` | **Brief upright stand between squats** (`0:23.2-0:23.6`) | Gyro-gated upright stand (`hmdY = 1.6242 m +- 0.5 mm`, `yaw = +1.3 deg`). |
| `23.55..28.25` | `S07` | **Deep ski pose #2** (`0:23.6-0:28.3`) | Second deep forward bend (`hmdY < 1.30 m` `24.57..26.97 s`, min `0.9953 m` at `25.99 s`, `CHEST 61.1 deg`, `L_TH 73.0 deg`, `R_TH 68.8 deg`, `L/R_SH 22.9/19.7 deg`). |
| `28.25..29.40` | `S08` | **Stand up after ski poses** (`0:28.3-0:29.4`) | Calm upright stand (`hmdY = 1.624 m`, `yaw = +0.9 deg`, hands neutral at `0.74-0.76 m`). |
| `29.40..43.20` | `S09` | **Arm movements in front / curls / elbows up & T-poses** (`0:29.4-0:43.2`) | Bilateral curls and high elbow raises (`29.4..35.0 s`, hands reaching `1.81 m` at `30.5 s` and `33.5 s`, upper-arm tilt `108-111 deg`, passing `16.4-25.3 cm` from HMD with zero reseat), two clean lateral **T-poses** (`35.47..36.93 s`, `dHxz_max = 1.660 m`, and `38.15..39.59 s`, `dHxz_max = 1.672 m`, `L/R_UA 74-77 deg`), and a final bilateral curl/raise (`40.2..43.2 s`, hands `1.80 m`). |
| `43.20..57.50` | `S10` | **Standing hip & torso moves** (`0:43.2-0:57.5`) | Sustained upright pelvic/waist/torso circles and sways (`CHEST 12-18 deg`, `WAIST 13-21 deg`, `HIP 10-17 deg`, `|w_torso| = 33-60 dps`, hands held together in front at `1.20-1.34 m`, `dHxz = 0.19-0.25 m`, legs mostly planted `4-10 deg`). |
| `57.50..71.00` | `S11` | **Walk circles both ways** (`0:57.5-1:11.0`) | Continuous room walking (`6.90 m` XZ path, `0.56 m/s` med, `0.88 m/s` max): first a clockwise (right) full circle (`58.0..65.07 s`, `3.93 m`, unwrapped yaw `-0.7 -> -340.4 deg`, `-339.7 deg` CW), immediately reversing into a counter-clockwise (left) full circle (`65.07..71.00 s`, `2.94 m`, unwrapped yaw `-340.4 -> +18.6 -> -2.6 deg`, `+337.7 deg` CCW). |
| `71.00..76.42` | `S12` | **Stop, UI glance & closing quiet stand** (`1:11.0-1:16.4`) | Decelerating to stop with brief downward glance (`71..72 s`, `pitch = -31.4 deg`), raising right hand (`0.96-0.98 m`) for UI stop, and closing gyro-gated stand (`75.17..76.42 s`, `hmdY = 1.629-1.631 m`, `yaw = +0.1..+0.9 deg`). |

---

## 3. Signal Quality & Applied Proportions Summary

- **Exceptionally clean optical & IMU streams:** Full `90.01 Hz` unique-pose optical update rate across `HEAD`, `L_HAND`, and `R_HAND` (`dt p50 = 10.46 ms`, max `age_ms = 16.10 ms`, **`0` freezes**, **`0` jumps**). Zero dropped frames, zero `pauseTracking`, zero floor touches (`min hand Y = 0.589 m`), zero headset reseat (`hmdY = 1.618-1.631 m` across quiet stands), and only one brief `HIP` RF staleness burst (`213.0 ms` at `20.70..20.81 s`).
- **Solved `boneOffsets` applied at `rc=1` (`t = 101.681 s` in `042342`, verified in `vrconfig.yml` & post-Apply metas):** `headShift = 0.1268 m`, `neckLength = 0.0595 m`, `upperChestLength = 0.1993 m`, `chestLength = 0.1993 m`, `waistLength = 0.2589 m`, `hipLength = 0.0383 m`, `hipsWidth = 0.2631 m`, `upperLegLength = 0.4076 m`, `lowerLegLength = 0.4526 m`, `shouldersDistance = 0.1234 m`, `shouldersWidth = 0.2677 m`, `upperArmLength = 0.3136 m`, `lowerArmLength = 0.3040 m` (`hmdHeight = 1.6155 m`).
