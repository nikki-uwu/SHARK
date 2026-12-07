# Dec 6-7, 2026 Live Portable Corpus Labels and Narration

Permanent ground-truth narration, event logs, and corpus metadata for Nikki's Dec 6-7, 2026 live portable recordings (`serverVersion=37cc03d4`, 9T ICM-45686 layout + HMD + L/R controllers) promoted into the Etalon corpus (`sessions_highrate/` on both Windows and DGX Spark).

All original source files remain untouched in `C:\Users\manok\Downloads\test\recordings\`. The 67-minute session `rec_2026-12-07_003517.slimebin` (508 MB) is intentionally left in `C:\Users\manok\Downloads\test\recordings\` pending Track 1 forensic review before any slicing or promotion decision.

---

## 1. Promoted Captures Summary

| Recording Stem | Start (UTC) | Duration | Frames | Eff. Hz | Layout | Resets | SHA-256 (`.slimebin`, 16 hex) | `ref_v4_1` Cache (`d5a61c7b...`) |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| `autocalib_setup_2026-12-06_225832` | `2026-12-06 21:58:32.133Z` | `89.64 s` (`1:30`) | `14,535` | `162.14` | `9T + 3` | `0` | `80b1d1b52eede1d7` | Setup capture (not required) |
| `rec_2026-12-06_231822` | `2026-12-06 22:18:22.170Z` | `1320.82 s` (`22:01`) | `215,379` | `163.06` | `9T + 3` | `5` | `d29442d13fabb3d4` | Built & verified (Win == Spark, `5d209f2a793470e58554`) |
| `rec_2026-12-07_001316` | `2026-12-06 23:13:16.327Z` | `767.74 s` (`12:48`) | `124,152` | `161.71` | `9T + 3` | `2` | `172b14c6e049bcb3` | Built & verified (Win == Spark, `619bdc6ea8d86cf5e90f`) |
| `autocalib_setup_2026-12-07_001800` | `2026-12-06 23:18:00.950Z` | `116.83 s` (`1:57`) | `18,958` | `162.27` | `9T + 3` | `0` | `ad681234b2105aef` | Setup capture (not required) |

Common hardware across all four captures (`droppedFrames=0` in all four):
- **9 IMU trackers:** `HIP`, `WAIST`, `CHEST`, `LEFT_UPPER_LEG`, `RIGHT_UPPER_LEG`, `LEFT_LOWER_LEG`, `RIGHT_LOWER_LEG`, `LEFT_UPPER_ARM`, `RIGHT_UPPER_ARM`
- **3 native optical devices:** `HEAD`, `LEFT_HAND`, `RIGHT_HAND`
- **Recorder build:** `serverVersion=37cc03d4`, `format=SLIMEHR1` (`version=1`)

---

## 2. `rec_2026-12-07_001316` - Controlled Narrated Test (12.8 min)

Single clean narrated diagnostic capture (`<= 15 min`, `767.74 s`, `124,152` frames at `161.71 Hz` effective / `165.5 Hz` nominal ref rate) spanning pre-calibration baseline checks, a live Wave 3 calibration dance (`001800`) + Apply, T-pose elbow-bow inspection, a 36 s dual-controller-in-one-hand swap-bin stress test, and an ending arm-kinematics battery.

### Exact Reset Log (`rec_2026-12-07_001316_resets.jsonl`)

| `rc` | Time (`t_s`) | `mm:ss` | Type | Source | Context |
| ---: | ---: | --- | --- | --- | --- |
| `1` | `234.27 s` | `03:54.27` | `yaw` | `TapDetection` | Mid-session chest-tap yaw reset prior to Wave 3 floor-reset dance |
| `2` | `409.54 s` | `06:49.54` | `mounting` | `PhysicsProportionsV2` | Wave 3 Apply (`eyeHeight=159.75 cm`, `fullHeight=170.68 cm`, 9/9 mountings) |

### Narrated Ground-Truth Timeline

| Window (`mm:ss`) | Seconds (`t_s`) | Narrated Activity / Ground-Truth Label |
| --- | --- | --- |
| `00:00 - 01:30` | `0.0 - 90.0` | **Controlled intro checks:** knee-to-knee touch, forward bend, tucked elbows, and bicep curls. |
| `01:30 - 02:30` | `90.0 - 150.0` | **Walking with left chest tilt:** walking sequence where wearer observed left chest tilt (forensic raw/live CHEST roll check spans `t=75..125 s`, dip around `t=85..90 s`). |
| `03:54` | `234.27` | **Yaw reset (`rc=1`):** `TapDetection` yaw reset. |
| `04:44 - 06:41` | `284.62 - 401.45` | **Floor-reset Wave 3 calibration dance (`001800`):** concurrent with `autocalib_setup_2026-12-07_001800.slimebin` (`startWallMs` offset `+284.623 s`, duration `116.83 s`). |
| `06:49` | `409.54` | **Wave 3 Apply (`rc=2`):** `PhysicsProportionsV2` mounting + proportions apply (`160/170 cm`: `eyeHeight=159.75 cm`, `fullHeight=170.68 cm`). |
| `07:35 - 08:54` | `455.0 - 534.0` | **T-pose elbow bow:** post-Apply T-pose check showing elbow bow / upper-arm yaw geometry. |
| `07:37 - 08:00` | `457.0 - 480.0` | **`[ref_v4_1]` Known Chest +4 deg ref wiggle:** during T-pose + sharp head turns (raw CH-WA gyro stable `<0.6 deg`; SHARK held `0.00 deg`). |
| `08:54 - 09:30` | `534.0 - 570.0` | **Both controllers in left hand (36 s) -> swap-bin kill:** deliberate 36 s single-hand dual-controller hold testing hand-swap ambiguity / swap-bin kill behavior. |
| `09:32 - 10:45` | `572.0 - 645.0` | **Bicep curls with -1.5 cm wrist-grip shortening:** high `d_eff` lever-arm sensitivity stress test for `BgRef` Ch1. |
| `10:35 - 12:48` | `635.0 - 767.74` | **Arm stress battery & ending T-poses:** bicep curls -> chicken dance -> 4x locked-wrist curls -> ending normal T-pose vs tucked T-pose comparison. |

### `ref_v4_1` Offline Reference Summary (`d5a61c7b9620fac5`)
- **Sub-spans:** `3` (`rc=0: 0.00..234.26 s`, `rc=1: 234.26..409.53 s`, `rc=2: 409.55..767.73 s`), `strap_shifts=0`, `yaw_slips=0`, `bumps=0`
- **Bone stretch:** `max_bone_stretch=0.000000 mm`
- **Floor & standing height:** `y_floor=-0.053 m`, `stand_hmd_y=1.614 m`
- **Cache tag (Win == Spark):** `619bdc6ea8d86cf5e90f` (`710,156,105` B, SHA-256 `185d59b0d2d06d6d...`)

---

## 3. `autocalib_setup_2026-12-07_001800` - Floor-Reset Wave 3 Calibration Dance (117 s)

Dedicated Wave 3 auto-calibration setup capture recorded concurrently inside `rec_2026-12-07_001316` from `t=284.62 s` (`4:44.62`) to `t=401.45 s` (`6:41.45`).

- **Duration / frames:** `116.83 s` (`18,958` frames at `162.27 Hz`, `0` dropped, `0` resets)
- **Purpose:** Floor-reset Wave 3 unified SysID calibration dance (standing reference, head turns, squats/bends, walking, and arm calibration), applied to live config at `001316` `t=409.54 s` (`6:49.54`, `rc=2`).
- **Verified Wave 3 solve summary (from Spark replay):**
  - Converged in `66` LM iterations (`branch=floor_free`, `chi2/dof=0.0984`)
  - `eyeHeight=159.75 cm` (`sigma=1.68 cm`, `gamma=0.999`), `fullHeight=170.68 cm`, `hmd_stand_y=159.71 cm`
  - `y_floor=0.44 cm` (`sigma=1.66 cm`, `mismatch=False`), foot slide `1.11 -> 0.83 cm`
  - `arms_solved=True` (`9,284` arm frames, `arm_rms=1.68 cm`), `9/9` slot mountings solved

---

## 4. `autocalib_setup_2026-12-06_225832` - Wave 3 Re-Calibration T-Pose Capture (90 s)

Pre-event Wave 3 re-calibration capture recorded 20 minutes before the Dec 6 live event (`rec_2026-12-06_231822`).

- **Duration / frames:** `89.64 s` (`14,535` frames at `162.14 Hz`, `0` dropped, `0` resets)
- **Purpose:** Wave 3 re-calibration T-pose and setup verification capture preceding the Dec 6 live portable event session.

---

## 5. `rec_2026-12-06_231822` - Live Portable Event Capture (22 min)

Real-world live portable event session (`1320.82 s` / `22:00.82`, `215,379` frames at `163.06 Hz` effective / `165.1 Hz` nominal ref rate) featuring 5 HDTF chest-tap yaw resets (`0.2 s` tap-detection delay) and a `+2.4 cm` Guardian floor offset (`ref y_floor=-0.024 m`).

### Exact Reset Log (`rec_2026-12-06_231822_resets.jsonl`)

All 5 resets are HDTF chest-tap yaw resets (`type=yaw`, `source=TapDetection`, `0.2 s` tap-detection delay):

| `rc` | Time (`t_s`) | `mm:ss` | Type | Source | Sub-Span Following Reset |
| ---: | ---: | --- | --- | --- | --- |
| `1` | `207.37 s` | `03:27.37` | `yaw` | `TapDetection` | `207.37 .. 337.43 s` |
| `2` | `337.44 s` | `05:37.44` | `yaw` | `TapDetection` | `337.44 .. 569.47 s` |
| `3` | `569.47 s` | `09:29.47` | `yaw` | `TapDetection` | `569.47 .. 735.64 s` |
| `4` | `735.64 s` | `12:15.64` | `yaw` | `TapDetection` | `735.64 .. 1171.45 s` |
| `5` | `1171.46 s` | `19:31.46` | `yaw` | `TapDetection` | `1171.46 .. 1320.81 s` |

### Key Environment & Session Notes
- **Guardian floor offset:** `+2.4 cm` (`ref_v4_1` `y_floor=-0.024 m`, `stand_hmd_y=1.584 m`).
- **Tap-detection delay:** `0.2 s` HDTF chest-tap reset delay across all 5 resets.
- **`ref_v4_1` Offline Reference Summary (`d5a61c7b9620fac5`):**
  - **Sub-spans:** `6` (`rc=0..5`), `strap_shifts=0`, `yaw_slips=0`, `bumps=0`
  - **Bone stretch:** `max_bone_stretch=0.000000 mm`
  - **Cache tag (Win == Spark):** `5d209f2a793470e58554` (`1,231,936,783` B, SHA-256 `b64e3de85234dce1...`)

---

## 6. Viewer Annotations & Cache Parity

- **Replay Viewer annotations:** Appended 16 timestamped entries (8 for `001316`, 1 for `001800`, 1 for `225832`, 6 for `231822`) into `to_delete/viewer_cache/annotations.json` while preserving all prior entries; `processing_cache/viewer_cache/annotations.json` now holds 19 entries (+2 for `001316` at `457.0 - 480.0 s` and `572.0 - 645.0 s`, +1 cross-reference for `023041`).
- **Cross-reference (`rec_2026-11-30_023041 @ 1150.0 s`):** R1 manual yaw reset while `R_SH` has `-18 deg` physical mounting offset (tests `resetYaw <-> OnlineMounting` preservation).
- **Exact Win == Spark parity:** All 12 promoted files (`4 x {.slimebin, .meta.json, _resets.jsonl}`) carry identical SHA-256 and 100 ns-aligned `mtime_ns` between Windows and DGX Spark so both hosts share identical `ref_v4_1` cache tags (`619bdc6ea8d86cf5e90f` for `001316` and `5d209f2a793470e58554` for `231822`) with instant Cache HITs.
