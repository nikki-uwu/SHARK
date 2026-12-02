# Multi-User Hardware Telemetry, Latency Physics & Capture Quality Audit (`Nikki` vs `user1` vs `user2`)

- **Date:** `2026-12-02`
- **Scope:** Strictly read-only hardware telemetry, timing/latency physics, slice/segment HQ audit, and raw-stream red-flag sweep across **19 `.slimebin` captures** (`3.38 hr` total analyzed):
  - **Nikki (`9T` `ICM-45686` BLE/HID + `Quest Pro` wired, `filter=none`):** `5` representative captures (`sessions_highrate/rec_2026-11-30_023041`, `rec_2026-11-25_031027`, `rec_2026-11-27_065729`, plus `sessions_users/nikki_2h_staged/rec_2026-12-02_050129_-01` and `_-04`; `151.40 min`).
  - **`user1` (`6T` Wi-Fi `BNO085` + `Quest Pro` via Linux Steam Link + `Quest Pro` controllers, `filter=none`):** ALL `8` local slices (`42.30 min`, `468,647` frames; `HIP` slot 0 is `hash_A` with pre-protocol-22 `R_z(180)` accel inversion, always reported separately from the `5` healthy `BNO085` trackers). *(Hardware note: `user1` runs a Quest Pro via Linux Steam Link, which reports as Quest 2 in SteamVR metadata.)*
  - **`user2` (`6T` recorded Wi-Fi `BNO085` + `2` live unrecorded physical feet + `Steam Frame` HMD + `Roy` controllers):** ALL `6` local slices (`36.82 min`, `359,420` frames; `5` captures at `filter=none(0.0)` and `003607` at `smoothing(0.2)`, reported separately where `imu_adj_rot` is involved).
- **Privacy & Isolation:** Strictly anonymized (`user1`, `user2` only; zero personal friend names, handles, or raw archive paths). Measured strictly read-only from local `.slimebin` captures and `.ref.npz` caches.

---

## Executive Summary

1. **Hardware Telemetry Gap (`ICM-45686` vs `BNO085`):**
   - **Yaw Drift:** Across all 3 independent methods (quiet `5 s` `blk5`, quiet `>= 15 s` spans, active standing resets, and `.ref.npz` `ref_v3_2`), Wi-Fi `BNO085` drifts **~2x-5x faster** than calibrated `ICM-45686` (`Nikki 0.31-0.89 dpm` / `19-54 dph` vs `user2 0.95-2.63 dpm` / `57-158 dph` vs `user1` healthy-5 `1.67-4.24 dpm` / `100-255 dph`). **Zero** `BNO085` magnetometer / ARVR heading snaps occurred across all `14` friend captures (consistent with 6-DoF `GAME_ROTATION_VECTOR`).
   - **Noise Floor & Quantization:** In `[0, 10] Hz`, physiological sway (`0.70-0.94 deg/s`) dominates both IMUs equally; above `10 Hz`, `BNO085` gyro noise density is **1.8-2.0x** higher (`0.223-0.251` vs `0.126 deg/s/rtHz`) with **6.5-9.0x** coarser min quaternion step (`0.0097-0.0135` vs `0.0015 deg`). Sensor-local linear acceleration uses exact **Q8 `1/256 m/s^2`** (`0.00391 m/s^2`, BMA280 mode step `10/256`) on `BNO085` vs exact **Q7 `1/128 m/s^2`** (`0.00781 m/s^2`, `86.5%` quiet zero-clamp) on Nikki nRF `ICM-45686`. Rest accel bias is sub-mg on all three rigs (`0.31` vs `0.59` vs `0.61 mg`).
   - **Rates, ZOH & Wi-Fi Dropouts:** Active unique IMU update rate is `144.7 Hz` (`10.1%` ZOH) on Nikki vs `89.2 Hz` (`51.5%` ZOH) on `user1` and `81.0 Hz` (`50.2%` ZOH) on `user2`. Active RF/Wi-Fi gaps `> 50 ms` (excluding server hitches and bed sleep) occur **3.0x (`user1`, `2.94%`) to 5.5x (`user2`, `5.32%`)** more often than on Nikki (`0.97%`), with `10x` higher back-to-back packet burst rate on `user2` (`1.75%` vs `0.17%`).
2. **HMD-vs-IMU Latency & Plain-Physics Verdict:**
   - Primary `HMD p_neck_y` vs `CHEST_y` (`[0.5, 4.0] Hz`, `lag_ms = t_imu - t_hmd`): **Nikki `+8.15 ms`** (IQR `5.98 ms`), **`user1` `+28.33 ms`** (IQR `6.17 ms`), **`user2` `+31.89 ms`** (IQR `5.64 ms`). All 9 long/stitched time series (`25-78 min`) are **stationary constant offsets with zero runaway clock drift**.
   - **New Hardware Discovery:** `~+8 ms` of the `+20..+24 ms` BNO085 lag gap is **internal to BNO085 SH-2 firmware**: using the exact HMD-free vertical rigid-body edge equation (`r = 0.95-0.97`), BNO085 `imu_lin_acc` lags its own `imu_raw_rot` by **`+9.0..+10.0 ms`** on `13/13` clean captures (vs `+1.3..+2.3 ms` on `ICM-45686`).
   - **Verdict:** **LEAVE HMD UN-DELAYED** across live tracking (`AutoHeading`/`OTPE`/`K9`), `BgRef`/Offline `Reference`, and batch calibration (`Proportions`/`AutoMount`) - counterfactual shifting proves `+28..+32 ms` causes only `0.47-0.79 deg` `SVF4` yaw shift (`5x` below the `3-4 deg` observability floor) and `< 0.62 cm` calibration shift, while `BNO085`'s internal `lin_acc - raw_rot` split makes single-lag HMD delaying physically inconsistent. The **one** timing fault that MUST be fixed is stock `SMOOTHING` (`user2 003607`: exact **`+15.60..+15.87 ms`** `adj_rot - raw_rot` lag), already solved in Wave 1 via `Tracker.getPhysicsRotation()`.
3. **HQ vs Stress vs Low-Q Audit (14 slices, 361 contiguous segments, `79.12 min`):**
   - **Slice-level:** `HQ_CLEAN = 5` (`38.76 min`: 4 `user1` clean post-`O_24` fix + 1 `user2` `000218`), `HQ_STRESS = 6` (`33.26 min`: 2 `user1` + 4 `user2`), `LOW_Q_CUTOUT = 3` (`7.10 min`: `user1/051724-02`, `user1/054027-02`, `user2/235518`).
   - **Segment-level:** `HQ_CLEAN = 158` (`37.36 min`), `HQ_STRESS = 116` (`25.76 min`), `LOW_Q_CUTOUT = 87` (`16.00 min`).
4. **"Did We Miss Anything Immediate?" Red-Flag Verdict:**
   - **FOUND - 3 genuine new findings + 1 hardware insight + 1 minor hygiene note beyond Waves 1-3:**
     1. **[P0 LIVE BUG]** `6T` `HumanSkeleton.kt` `extendedSpineModel` `interpQ`/`lerpQ` missing quaternion hemisphere alignment (`L1033, L1038, L1056, L1068` & `L1413, L1417, L1442, L1467`) caused **`8,792` `pre_pos` / `7,829` live `post_pos` upright waist-flip frames (`82.5..125.4 deg` sideways snaps in 1 tick)** across `5/14` `6T` captures (`4.04%` of `user1/060210-01`, `3.72%` of `user2/000218`, `0` on Nikki `9T`).
     2. **[P1 HARDWARE]** BNO085 internal **`+9.0..+10.0 ms`** `imu_lin_acc` vs `imu_raw_rot` phase lag across `13/13` clean BNO085 captures.
     3. **[P1 RUNTIME]** **`490..1013.5 ms`** `VRServer` main-loop freezes during synchronous `PhysicsProportionsV2` solve via `IkSidebandServer.kt:392-394` `runOnServerThread(...)` (`user1` x4, `user2` x4 vs Nikki max `13.98 ms`).
     4. **[P2 HARDWARE]** BNO085 quiet-window dynamic rate throttling (`81-90 -> 50.6-62.2 Hz`) + `6-14 Hz` shin RF shadowing + `3.0-5.5x` higher `> 50 ms` active RF gaps.
     5. **[MINOR]** Pre-mount unnormalized `L_SH`/`R_SH` `adj_rot` (`||q|| = 1.00023` / `0.99987`, `~2e-4`, benign).

---

## 1. Apples-to-Apples Hardware & Telemetry Comparison

### 1.1 Master Side-by-Side Table (`Nikki` vs `user1` vs `user2`)

All metrics were measured directly from raw `.slimebin` (plus existing read-only `.ref.npz` caches where noted). For `user1`, `HIP` (`hash_A`, `R_z(180)` accel inversion) is separated from the `5` healthy `BNO085` trackers (`CHEST, L_TH, R_TH, L_SH, R_SH`). For `user2`, `003607` (`smoothing 0.2`) is separated from the `5` `none(0.0)` clips wherever `imu_adj_rot` is affected (and `001549` bed stillness sleep `408..412.5 s` & `550..586 s` is separated from active wear).

| Metric | Nikki (`9T` `ICM-45686` + `Quest Pro` wired) | `user1` Healthy 5 (`6T` `BNO085` + `Quest Pro` Linux Steam Link) | `user1` `HIP` (`hash_A` `R_z(180)`) | `user2` `none(0.0)` (5 clips, `6T+2ft` `BNO085` + `Steam Frame`) | `user2` `003607` (`smoothing 0.2`) |
|---|---|---|---|---|---|
| **Captures / Duration** | `5` clips / `151.40 min` | `8` slices / `42.30 min` | same `8` slices | `5` slices / `31.24 min` | `1` slice / `5.58 min` |
| **Yaw Drift - Quiet `blk5` (`5 s` blocks) `|wy|` med (`dpm` / `dph`)** | **0.89 / 53.5** (`IQR 1.86, p95 6.64, n=2973`) | **4.24 / 254.6** (`IQR 8.20, p95 21.52, n=149`) | **6.60 / 396.1** (`IQR 14.19, p95 38.79, n=36`) | **2.52 / 151.3** (`IQR 4.34, p95 16.52, n=139`) | **2.67 / 160.0** (`IQR 6.00, p95 15.66, n=95`) |
| **Yaw Drift - Quiet `>= 15 s` net spans `|rate|` med (`dpm` / `dph`)** | **0.53 / 32.0** (`IQR 0.86, p95 2.39, n=351`) | **1.67 / 100.4** (`IQR 1.20, p95 4.77, n=8`) | **4.79 / 287.4** (`n=3`) | **0.95 / 57.2** (`IQR 0.88, p95 2.97, n=12`) | **2.02 / 121.0** (`IQR 3.11, p95 5.06, n=17`) |
| **Yaw Drift - Active reset-to-reset (`>= 15 s` standing) (`dpm` / `dph`)** | **0.71 / 42.8** (`IQR 1.06, p95 7.40, n=54`) | **1.91 / 114.7** (`IQR 2.79, p95 10.32, n=55`) | **1.62 / 97.1** (`IQR 2.11, n=11`) | **1.21 / 72.8** (`IQR 1.75, p95 5.50, n=42`) | **2.20 / 131.7** (`IQR 2.17, n=30`) |
| **Yaw Drift - Active `.ref.npz` `ref_v3_2` (`>= 30 s`, `obs>=0.5`) (`dpm` / `dph`)** | **0.31 / 18.8** (`3f`; `blk30 0.96/57.3`) | **1.74 / 104.6** (`3f` `O_24`; `blk30 2.70/161.9`) | **0.73 / 43.8** (`3f` `O_24`; `blk30 1.34/80.2`) | **1.97 / 118.3** (`4f`; `blk30 1.44/86.2`) | **3.28 / 197.0** (`1f`; `blk30 2.98/178.7`) |
| **BNO085 Mag / ARVR Snaps (`|d_yaw| > 5 deg`, calm `prev_om < 10 deg/s`)** | `2` (physical tap `0.18 s` pre-reset on `023041`) | **`0`** (`0` `>10 deg`) | **`0`** (`0` `>10 deg`) | **`0`** (`0` `>10 deg`) | **`0`** (`0` `>10 deg`) |
| **Quiet Gyro Noise RMS (raw unique-pkt / `10 Hz LPF` / `[1-10] Hz`) (`deg/s`)** | `1.107` / `0.915` / `0.678` (`fs_q=155.3 Hz`) | `1.354` / `0.936` / `0.725` (`fs_q=62.2 Hz`) | `1.237` / `0.790` / `0.648` (`fs_q=50.6 Hz`) | `1.385` / `0.831` / `0.700` (`fs_q=54.4 Hz`, all 6) | (pooled in `user2` raw) |
| **Quiet Gyro Noise Density (`RMS / sqrt(fs_eff / 2)`) (`deg/s/rtHz`)** | **`0.126`** | **`0.223`** (`1.77x` Nikki) | **`0.228`** (`1.81x` Nikki) | **`0.251`** (`1.99x` Nikki, all 6 raw) | (raw unfiltered) |
| **Quaternion Step Floor (min non-zero / quiet med) (`deg`)** | `0.0015` / `0.0077` | `0.0135` (`9.0x`) / `0.0232` (`3.0x`) | `0.0135` / `0.024` | `0.0097` (`6.5x`) / `0.0226` (`2.9x`) | (raw unfiltered) |
| **Quiet Linear Accel AC RMS (`m/s^2`) / Static Rest Bias (`mg`)** | `0.0270` (`86.5%` zero-clamp; unclamped `0.1086`) / `0.311 mg` | `0.0563` (`0%` clamp, `LPF10 0.0394`) / `0.585 mg` | `0.059` / `0.60 mg` | `0.0524` (`0%` clamp, `LPF10 0.0366`) / `0.605 mg` | (raw unfiltered) |
| **Sensor-Local Accel Quantization Grid (`R_raw^T @ a_world`)** | Exact **Q7 `1/128`** (`0.00781 m/s^2`, `mode=1/128`) | Exact **Q8 `1/256`** (`0.00391 m/s^2`, `mode=10/256`) | Exact **Q8 `1/256`** | Exact **Q8 `1/256`** (`0.00391 m/s^2`, `mode=10/256`) | Exact **Q8 `1/256`** |
| **HMD Quiet `>2 Hz` Optical Jitter (`mm` / `deg`)** | `0.102 mm` / `0.038 deg` | `0.150 mm` / `0.057 deg` | - | `0.142 mm` / `0.055 deg` | (pooled in `user2`) |
| **L/R Controller Quiet `>2 Hz` Optical Jitter (`mm` / `deg`)** | `0.167 / 0.089 mm`; `0.044 / 0.028 deg` | `0.194 / 0.220 mm`; `0.052 / 0.045 deg` | - | `0.300 / 0.314 mm`; `0.068 / 0.080 deg` | (pooled in `user2`) |
| **Server Tick Rate (`Hz` med / `p5..p95` / `dt std` / max hitch)** | `161.9` (`160.7..162.4`) / `0.84 ms` / **`13.98 ms`** (`0 >50 ms`) | `184.4` (`183.3..186.3`) / `1.27 ms` / **`1013.5 ms`** (`6 >50 ms`) | same | `162.7` (`162.4..162.8`) / `1.26 ms` / **`579.9 ms`** (`4 >50 ms`) | `162.8` / `0.83 ms` / `31.0 ms` (`0 >50 ms`) |
| **Active Unique IMU Rate `rot` med `[min..max]` (`Hz`)** | **`144.7`** `[111.8..152.2]` (`acc 123.8` clamp) | **`89.2`** `[57.2..96.4]` (`acc 89.2`) | `87.8` | **`81.0`** `[64.1..93.0]` (`acc 81.1`; all 6 active) | `70.5` `[64.6..84.0]` |
| **Active ZOH Repeat `%` (`quat` med `[min..max]`)** | **`10.1%`** `[5.3..31.2%]` (`acc 23.4%`) | **`51.5%`** `[47.8..69.2%]` (`acc 51.5%`) | `52.4%` | **`50.2%`** `[42.8..60.6%]` (`acc 50.2%`, all 6) | `56.7%` |
| **Packet Inter-Arrival `dt_pkt` `p50 / p90 / p99 / std` (`ms`) & `CV`** | `6.18 / 10.11 / 14.19 / 2.37` (`CV 0.340`) | `10.81 / 16.15 / 32.58 / 7.86` (`CV 0.699`) | `11.1 / 16.5 / 34.1` | `11.50 / 18.84 / 48.36 / 9.47` (`CV 0.755`, all 6) | (pooled in `user2`) |
| **Back-to-Back Burst `%` / Multi-Tracker Bunching (`>=3`/tick obs/exp)** | `0.17%` / `0.999` (`99.91% vs 100%`) | `0.78%` (`4.6x`) / `0.992` (`60.6% vs 61.6%`) | - | `1.75%` (`10.3x`) / `0.909` (`57.9% vs 63.7%`) | (pooled in `user2`) |
| **Active RF/Wi-Fi Dropouts (`>50 ms` share / `>200 ms` / `>1 s` / worst)** | `0.97%` (`11,031` in `22.7 t-hr`) / `79` / `1` / `1320.6 ms` | `2.94%` (`5,052` in `3.52 t-hr`) / `29` / `0` / `634.2 ms` | `1,010` / `3` / `0` / `248.3 ms` | `5.32%` (`9,532` in `3.62 t-hr`, all 6 active) / `40` / `0` / `503.0 ms` *(bed sleep `7212.7 ms`)* | `2,868` / `13` / `0` / `503.0 ms` |
| **Primary Latency `HMD p_neck_y` vs `CHEST_y` (`t_imu - t_hmd`)** | **`+8.15 ms`** (`mean +7.79, IQR 5.98, n=334`) | **`+28.33 ms`** (`mean +27.38, IQR 6.17, n=125`) | `HIP +24.89 ms` (post-`R_z(180)` undo) | **`+31.89 ms`** (`mean +31.45, IQR 5.64, n=85`) | **`+32.23 ms`** (`mean +35.87, IQR 4.91, n=7`) |
| **Internal `t_lin_acc - t_raw_rot` (`L_TH-L_SH` / `R_TH-R_SH`)** | **`+2.26 / +1.27 ms`** (`5/5` caps) | **`+9.86 / +9.05 ms`** (`8/8` caps) | same chip family | **`+10.00 / +9.33 ms`** (`5/5` caps) | **`+7.40 / +7.84 ms`** (`HIP-CH +10.00`) |
| **Direct Filter Lag `t_adj_rot - t_raw_rot` (`CHEST omega_y`)** | **`0.000 ms`** (`5/5`) | **`0.000 ms`** (`8/8`) | **`0.000 ms`** | **`0.000 ms`** (`5/5`) | **`+15.87 ms`** (all 6 `+15.60..+15.87 ms`) |
| **Clock / Latency Drift Over Session (`ms/min`, long spans)** | `-0.08..+0.03 ms/min` (**CONSTANT**) | `+0.09..+0.21 ms/min` (**CONSTANT**) | constant | `-0.06 ms/min` stitched (**CONSTANT**) | constant |

### 1.2 Per-Tracker Quiet Drift (`blk5` `5 s` Blocks, Pooled Median `|wy|` in `deg/min` / `deg/hr`)

- **Nikki (`9T` `ICM-45686`):** `L_TH 0.41 / 24.8`, `R_TH 0.55 / 32.7`, `L_SH 0.55 / 33.3`, `R_SH 0.76 / 45.6`, `HIP 1.10 / 65.8`, `L_UA 1.38 / 82.7`, `WAIST 1.40 / 83.8`, `CHEST 2.15 / 128.7`, `R_UA 2.48 / 148.9`.
- **`user1` (`6T` `BNO085`):** `L_SH 3.00 / 180.2`, `R_SH 3.42 / 204.9`, `R_TH 5.89 / 353.4`, `L_TH 6.29 / 377.4`, `HIP (hash_A) 6.60 / 396.1` (`n=36`), `CHEST 17.16 / 1029.3` (`n=3` only - breathing-dominated short sample).
- **`user2` (`6T` `BNO085`, all 6 raw):** `L_SH 1.72 / 103.2`, `R_TH 1.97 / 118.4`, `R_SH 2.63 / 157.8`, `L_TH 2.85 / 171.1`, `HIP 6.00 / 359.8`, `CHEST 7.68 / 461.0` (`n=10`).
- **Quiet-gating methodological note:** Raw unique-packet `||omega_tilt||` on motionless `BNO085` sits at `~1.1-1.2 deg/s` solely from `3x` coarser quaternion quantization jitter (which would reject motionless bed lying under a naive `< 0.8 deg/s` single-packet gate). Using a `0.5 s` net tilt rate `< 0.8 deg/s` + `||a_lin|| p90 < 0.35 m/s^2` restores matched quiet detection across both IMU families.

### 1.3 Complete 19-Capture Telemetry, Rate, Latency & Waist-Flip Breakdown

| Cohort | Capture Stem | Dur (s) | Srv (Hz) | Max Hitch (ms) | IMU `rot` Med `[min..max]` (Hz) | ZOH Med (%) | Active `>50 ms` / `>200 ms` (max ms) | `HMD->CH` Lag (ms, `n`) | `6T` Waist Flips `pre` / `post` (max deg) |
|---|---|---:|---:|---:|---|---:|---|---|---|
| `nikki` | `rec_2026-11-30_023041` | 2679.3 | 160.6 | 13.3 | `151.5` `[143.5..152.1]` | 5.7 | `277` / `8` (`450.9`) | `+6.99` (`n=126`) | `0` / `0` |
| `nikki` | `rec_2026-11-25_031027` | 2977.5 | 162.5 | 12.0 | `122.8` `[111.8..142.2]` | 24.4 | `8141` / `31` (`751.2`) | `+8.55` (`n=49`) | `0` / `0` |
| `nikki` | `rec_2026-11-27_065729` | 2227.2 | 160.9 | 14.0 | `141.1` `[121.6..146.1]` | 12.3 | `2533` / `38` (`1320.5`) | `+7.55` (`n=54`) | `0` / `0` |
| `nikki` | `rec_2026-12-02_050129_-01` | 600.0 | 161.9 | 10.9 | `149.7` `[144.4..152.2]` | 7.5 | `48` / `2` (`393.6`) | `+10.23` (`n=52`) | `0` / `0` |
| `nikki` | `rec_2026-12-02_050129_-04` | 600.0 | 162.1 | 11.5 | `148.5` `[142.7..151.5]` | 8.4 | `32` / `0` (`98.3`) | `+8.91` (`n=53`) | `0` / `0` |
| `user1` | `user1_2026-12-02_051724-01` | 181.2 | 184.3 | **823.0** | `83.5` `[77.1..91.4]` | 54.7 | `473` / `0` (`193.6`) | `+26.05` (`n=2`) | `0` / `0` |
| `user1` | `user1_2026-12-02_051724-02` | 193.0 | 185.9 | 18.9 | `65.5` `[57.2..82.9]` | 64.7 | `1278` / `13` (`418.8`) | `+26.40` (`n=2`) | `0` / `0` |
| `user1` | `user1_2026-12-02_054027-01` | 258.5 | 186.5 | **638.0** | `81.9` `[75.3..90.6]` | 56.1 | `901` / `12` (`634.2`) | `+18.40` (`n=9`) | `0` / `0` |
| `user1` | `user1_2026-12-02_054027-02` | 128.9 | 182.8 | **1013.5** | `89.0` `[84.6..92.1]` | 51.3 | `158` / `0` (`140.8`) | `+25.73` (`n=4`) | `0` / `0` |
| `user1` | `user1_2026-12-02_060210-01` | 600.0 | 184.3 | **801.5** | `86.5` `[82.9..92.5]` | 53.1 | `1414` / `4` (`290.5`) | `+27.32` (`n=22`) | **`4472` / `4439`** (`120.0`) |
| `user1` | `user1_2026-12-02_060210-02` | 600.0 | 184.4 | 7.5 | `92.1` `[90.1..95.2]` | 50.0 | `481` / `0` (`162.4`) | `+28.94` (`n=50`) | `0` / `0` |
| `user1` | `user1_2026-12-02_060210-03` | 447.0 | 184.6 | 27.4 | `92.5` `[89.4..96.4]` | 49.9 | `275` / `0` (`163.0`) | `+29.49` (`n=28`) | `0` / `0` |
| `user1` | `user1_2026-12-02_063513-01` | 129.4 | 184.4 | 7.1 | `91.5` `[89.7..95.8]` | 50.4 | `72` / `0` (`118.8`) | `+23.83` (`n=8`) | `0` / `0` |
| `user2` | `user2_2026-12-01_234905_init_prop_invthigh-01` | 244.6 | 162.3 | **552.9** | `77.9` `[72.5..88.3]` | 52.0 | `1247` / `9` (`491.7`) | `+23.23` (`n=6`) | `0` / `0` |
| `user2` | `user2_2026-12-01_235518_prop_dance_unapplied-01` | 104.3 | 162.7 | **67.9** | `70.8` `[64.1..86.7]` | 56.5 | `815` / `7` (`415.0`) | `+33.44` (`n=5`) | `0` / `0` |
| `user2` | `user2_2026-12-01_235908_prop_good_sit_lie-01` | 184.3 | 162.6 | **579.9** | `79.1` `[76.1..88.4]` | 51.4 | `917` / `5` (`321.9`) | `+34.23` (`n=8`) | **`438` / `223`** (`118.9`) |
| `user2` | `user2_2026-12-02_000218_walk_sit_stairs_kneel-01` | 549.2 | 162.7 | 13.7 | `89.1` `[86.9..93.0]` | 45.2 | `1093` / `1` (`203.4`) | `+32.35` (`n=30`) | **`3325` / `2946`** (`125.4`) |
| `user2` | `user2_2026-12-02_001549_hip_back_prop_lie_walk-01` | 792.0 | 162.7 | **490.2** | `84.9` `[84.1..88.5]` | 47.8 | `2592` / `5` (`247.0`) | `+30.10` (`n=36`) | **`101` / `101`** (`112.2`) |
| `user2` | `user2_2026-12-02_003607_smooth20_bend_sit-01` | 335.0 | 162.8 | 31.0 | `70.5` `[64.6..84.0]` | 56.7 | `2868` / `13` (`503.0`) | `+32.23` (`n=7`) | **`456` / `120`** (`119.9`) |

*(Note: Nikki `031027` and `065729` contain long motionless lying/sitting stretches where SmolBrain nRF stillness throttling reduced median `rot` rate to `122.8-141.1 Hz`, whereas active standing/walking captures `023041` and `050129_-01/-04` hold `148.5-151.5 Hz` with `5.7-8.4%` ZOH and only `32-277` gaps `>50 ms`. `user2 001549` active gaps exclude bed sleep `408..412.5 s` & `550..586 s`, which reached `7212.7 ms`.)*

---

## 2. HMD-vs-IMU Latency Physics, Stability & Engineering Verdict

### 2.1 Sign Convention & Synthetic Self-Test (`PASS`)

- **Convention:** `lag_ms = t_imu - t_ref` (`+ms` means the IMU arrives AFTER the HMD/reference, i.e., **IMU lags HMD**; `-ms` means HMD lags IMU).
- **Method:** Uniform `200 Hz` resampling, exact zero-phase symmetric central differences (`d^2/dt^2` on `p_neck` and `q[k+1]*conj(q[k-1])`), identical zero-phase Butterworth `sosfiltfilt` applied to BOTH channels so zero filter skew is injected, parabolic sub-sample peak inside `[-120, +120] ms`, strict unimodality (`secondary < 0.85 * primary`), `10 s` windows stepped `5 s`.
- **Mandatory Synthetic Self-Test (`+-20.0 ms` ground truth, threshold `+-0.2 ms`):** ALL PASSED within `<= 0.02 ms`: `direct_1d` `+20.0001 / -19.9998 ms`, `pos_d2_vs_acc` `+19.9999 / -20.0000 ms`, `complex_2d (+137 deg drift)` `+20.0006 / -19.9986 ms`, `quat_omega` `+20.0071 / -20.0184 ms`, `internal_rot_vs_acc` `+19.9961 / -20.0028 ms`, periodic rejection `True`.

### 2.2 Exact 3-Term Decomposition of BNO085 (`+28..+32 ms`) vs ICM-45686 (`+8.2 ms`)

Why does `HMD p_neck_y` vs `CHEST_y` sit `+20..+24 ms` higher on both `user1` (`+28.33 ms`) and `user2` (`+31.89 ms`) than on Nikki (`+8.15 ms`)? Every millisecond closes cleanly:

1. **ZOH Polling Rate (`+4..+5 ms`):** `mean(age_CH - age_HMD)` is `+5.55 ms` on `user1` (`~92 Hz` CH) and `+6.52 ms` on `user2` (`~89 Hz` CH) vs `+1.65 ms` on Nikki (`~150 Hz` CH).
2. **BNO085 Internal `imu_lin_acc` vs `imu_raw_rot` Lag (`~+8 ms` delta - MAJOR NEW HARDWARE FINDING):** Using the exact HMD-free, yaw-invariant vertical rigid-body edge equation `a_{c,y} - a_{p,y} = K_{p,row1} u_p - K_{c,row1} u_c` (`mean r = 0.95-0.97`), BOTH `user1` (`8/8` caps: `L_TH-L_SH +9.86 ms`, `R_TH-R_SH +9.05 ms`) and `user2_clean` (`5/5` caps: `+10.00 ms`, `+9.33 ms`) prove that **BNO085 SH-2 linear acceleration (`0x04`) lags its own Game Rotation Vector (`0x08`) by `~+9.5 ms`** (despite both arriving in the same UDP packet `>99.98%` of ticks), vs only `+2.26 / +1.27 ms` on Nikki's `ICM-45686` VQF. This also explains why `axz + K_ch*u_ch` (which blends `raw_rot` with `lin_acc`) lands intermediate at `+16.57 ms` (`user1`) and `+21.78 ms` (`user2`): BNO085 `raw_rot` lags HMD by `~+19..+22 ms`, while BNO085 `lin_acc` lags HMD by `~+28..+32 ms`.
3. **Remaining `+8..+11 ms`:** BNO085 SH-2 onboard fusion delay + Wi-Fi UDP transport + Steam Link / Steam Frame HMD pose prediction pipeline.

Additional cross-channel verifications:
- **Wired Extension `HIP` (`sensorId=1`) Adds `0 ms` Extra Lag:** On `user2` (`board01/0` + `board01/1`), `HIP` and `CHEST` arrive in the exact same server tick `93.3%` of the time (`med_dt = 0.00 ms`), and `HIP - CHEST` `a_y` is `-6.9..-7.8 ms` on both `user1` (post-`R_z(180)` undo) and `user2` (normal lower-body heel-strike lead on walking/stairs, matching `L_TH/R_TH/L_SH/R_SH` at `-3..-8 ms`).
- **`user2 003607` (`smoothing 0.2`) Exact Desync:** Sub-sample `[0.5-4.0 Hz]` `omega_y` cross-correlation measures **`t_adj_rot - t_raw_rot = +15.60..+15.87 ms`** across all 6 IMUs (`CHEST +15.87 ms`, `std 0.26 ms`; discrete `6.02 ms` tick peak = `2 ticks = +12.03 ms`). This flips `t_acc - t_adj_rot` from `+7.4..+10.0 ms` to `-5.5..-7.3 ms` and shifts `CH2` `HMD omega_y` vs `CHEST omega_y` by `+15.95 ms` (`+93.35 -> +109.30 ms`) - exact arithmetic closure.
- **Channel 2 (`omega_y`) & Channel 3 (Controllers):** `HMD omega_y` vs `CHEST omega_y` (`+45..+62 ms` on all 3 rigs) reflects human vestibulocollic head-lead anticipation (`~40-50 ms`), not hardware transport lag. Controller-vs-HMD `a_y` has wide biomechanical arm-swing spread (`std 10-48 ms`); `user1` Quest Pro self-tracked controllers over Steam Link show `L/R_HAND - HMD = +28.2 / +48.8 ms` (consistent triangle closure `CHEST - L/R_HAND = -1.0 / -22.5 ms`), `user2` Roy controllers sit near `L/R_HAND - HMD = -10.2 / +0.9 ms`, and Nikki wired Quest Pro shows `+14.2 / +28.4 ms`.

### 2.3 Timing Stability & Clock-Drift Check (`CONSTANT` on 9/9 Long Time Series)

| Time Series (`CH1 HMD p_neck_y` vs `CHEST_y`) | Span (min) | Windows (`n`) | Slope (`ms/min`) | `R^2` | `p`-val | Half-Delta (ms) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `user1` stitched `060210-01/02/03` | 24.9 | 100 | `+0.211 +- 0.088` | 0.056 | 0.018 | `+0.99` | **CONSTANT** |
| `user1` all-8 wall span | 77.8 | 125 | `+0.088 +- 0.036` | 0.046 | 0.016 | `+2.87` | **CONSTANT** |
| `user2 001549` | 12.4 | 36 | `+0.390 +- 0.456` | 0.021 | 0.40 | `+0.03` | **CONSTANT** |
| `user2 000218` | 7.9 | 30 | `-1.022 +- 0.657` | 0.080 | 0.13 | `-0.54` | **CONSTANT** |
| `user2` stitched clean-5 | 39.1 | 85 | `-0.060 +- 0.093` | 0.005 | 0.52 | `-2.34` (tot) | **CONSTANT** |
| `Nikki 023041` | 40.3 | 126 | `-0.079 +- 0.037` | 0.035 | 0.035 | `-1.4` | **CONSTANT** |
| `Nikki 031027` | 48.4 | 49 | `+0.032 +- 0.042` | 0.012 | 0.45 | `+0.6` | **CONSTANT** |
| `Nikki 065729` | 17.7 | 54 | `-0.059 +- 0.172` | 0.002 | 0.73 | `-0.3` | **CONSTANT** |
| `Nikki 050129_-01/-04` | 39.4 | 105 | `-0.025 +- 0.029` | 0.007 | 0.39 | `-0.4` | **CONSTANT** |

Latency jitter (`IQR = 5.64-6.17 ms` across all 3 rigs) is stationary Wi-Fi/polling quantization noise with **zero runaway clock drift**.

### 2.4 Counterfactual Sensitivity (`0 ms` Uncompensated vs Exact `-lag` Compensated)

Evaluated directly on real walking/turning/squat/bow bouts with SHARK's exact filter bands:

| Capture (measured lag) | `SVF4 3.0 Hz` `|dpsi|` med (`p90`) / `r(0->opt)` / `du` | `CoM [0.25-0.9]` `|dpsi|` med / `r` | `zpSVF4 4.2 Hz` `|dpsi|` med / `du` / `res` infl | `K9` `14 Hz` / `8 Hz` RMS infl (norm `p95` infl) | `Cal 0.3-1.2 Hz` Prop `dL` / Bow / Walk |
|---|---|---|---|---|---|
| `Nikki 023041` (`+6.99 ms`) | `0.16` (`0.29`) deg / `0.900->0.899` / `0.15 cm` | `0.22` deg / `0.940->0.939` | `0.11` deg / `0.16 cm` / `-0.9%` | `+2.1%` / `-0.3%` (`+2.9%` / `-1.6%`) | `0.45 cm` / `0.08 deg` / `0.17 deg` |
| `Nikki 031027` (`+8.55 ms`) | `0.26` (`0.67`) deg / `0.877->0.876` / `0.26 cm` | `0.27` deg / `0.928->0.929` | `0.22` deg / `0.27 cm` / `+1.0%` | `+2.7%` / `+0.5%` (`+1.7%` / `+0.1%`) | `0.35 cm` / `0.06 deg` / `0.21 deg` |
| `user1 060210-02` (`+28.94 ms`, `46` bouts) | **`0.47` (`1.44`) deg** / `0.878->0.878` / `0.52 cm` | **`0.55` deg** / `0.927->0.928` | **`0.46` deg** / `0.47 cm` / `+10.8%` | **`+9.9%` / `+5.2%`** (`+10.1%` / `+0.6%`) | `0.03 cm` / `0.24 deg` / `0.56 deg` |
| `user1 054027-01` (`+18.40 ms`) | `0.36` (`0.87`) deg / `0.784->0.779` / `1.69 cm` | `0.46` deg / `0.900->0.895` | `0.42` deg / `1.79 cm` / `+0.2%` | `+1.7%` / `-0.4%` (`-0.4%` / `-1.6%`) | `0.49 cm` / `0.09 deg` / `0.35 deg` |
| `user2 000218` (`+32.35 ms`, `51` bouts) | **`0.67` (`1.57`) deg** / `0.868->0.864` / `0.55 cm` | **`0.47` deg** / `0.935->0.930` | **`0.68` deg** / `0.53 cm` / `+20.3%` | **`+23.1%` / `+13.9%`** (`+14.2%` / `+6.5%`) | `0.62 cm` / `0.16 deg` / `1.07 deg` |
| `user2 001549` (`+30.10 ms`, `67` bouts) | **`0.79` (`2.41`) deg** / `0.851->0.848` / `0.73 cm` | **`0.61` deg** / `0.922->0.921` | **`0.86` deg** / `0.70 cm` / `+13.0%` | **`+9.9%` / `+8.2%`** (`+7.3%` / `+6.2%`) | `0.05 cm` / `0.26 deg` / `0.86 deg` |
| `user2 003607` (`+32.23 ms`, `smooth 0.2`) | `1.23` (`1.81`) deg / `0.772->0.789` / `0.55 cm` | `1.32` deg / `0.831->0.868` | `1.04` deg / `0.52 cm` / `+23.6%` | `+8.9%` / `+12.5%` (`+7.5%` / `+1.2%`) | `0.01 cm` / `0.23 deg` / `0.89 deg` |

**Why 2D heading yaw stays `< 0.8 deg` even at `+32 ms`:** A scalar time delay `dt` shifts `a_x(t)` and `a_z(t)` identically (attenuating correlation without rotating `a_x` into `a_z`). Only curved trajectories couple `dt` into yaw by `omega_path * dt`, which has zero mean across left and right turns. By contrast, at `14 Hz` (`phi = 360 * 14 * 0.030 = 151.2 deg`), `+30 ms` pushes `HMD p_c7` and `CHEST` nearly out of phase, inflating `K9` `14 Hz` `VelHPF_Fast` normalized `p95` by `+7.3..+14.2%` (`8 Hz` `+0.6..+6.5%`).

### 2.5 Direct Engineering Verdict on Latency (Compensate vs Leave Alone)

1. **Live Tracking (`AutoHeadingRecovery`, `OTPE`, `K9_Final`): LEAVE HMD UN-DELAYED (`do NOT delay HMD`, directly upholding `LESSONS_LEARNED.md` Sec 2 even at `+28..+32 ms`).**
   - Uncompensated `SVF4 3.0 Hz` yaw error is only `0.36-0.79 deg` (`CoM` `0.46-0.61 deg`, `u_hat` `0.52-0.73 cm`) - `5x` below the `~3-4 deg` observability floor.
   - Because `BNO085`'s own `lin_acc` (`+30 ms`) and `raw_rot` (`+20 ms`) differ internally by `~+9.5 ms`, a single HMD delay cannot even align both terms in `a_hmd - a_ch = K_ch * u_ch` simultaneously, and a fixed delay would hurt wired `ICM-45686` rigs (`+8 ms`).
   - For `K9_Final`, handle the `+7.3..+14.2%` `14 Hz` `VelHPF_Fast` inflation via the planned Wave 2 `< 100 Hz` rate/ZOH-aware `K9` bandwidth/deadzone adjustment rather than delaying HMD.
2. **Live `BackgroundReferenceEstimator` & Offline `Reference` (`4.2 Hz zpSVF4`): LEAVE ALONE by default.**
   - Non-causal shifting cuts `zpSVF4` residual RMS `11-20%` on `user1`/`user2`, but changes heading by only `0.46-0.86 deg` and `u_hat` by `0.47-0.70 cm`, while requiring two separate per-rig lags (`dt_rot`, `dt_acc`) to avoid worsening `K * u`. Revisit only if a future wireless/standalone rig exceeds `> 50-60 ms` lag (Wave 3).
3. **Batch `Proportions` & `ContinuousAutoMount` (`0.3-1.2 Hz`): LEAVE ALONE (100% immune).**
   - At `0.3-1.2 Hz`, `30 ms` is only `3.2-13.0 deg` of phase (`cos >= 0.975`), shifting solved lengths by `<= 0.62 cm`, bow mounting by `<= 0.26 deg`, and walk mounting by `<= 1.07 deg`.
4. **Mandatory Fix (Wave 1, Already Designed):** Stock `SMOOTHING` (`user2 003607`) injects **`+15.60..+15.87 ms`** of internal `adj_rot - raw_rot` desync across all 6 IMUs. Bypassing it via `Tracker.getPhysicsRotation()` restores exact `0.000 ms` `rot`-vs-`raw_rot` lock without touching HMD timing.

---

## 3. High-Quality (`HQ_CLEAN`) vs Stress (`HQ_STRESS`) vs `LOW_Q / CUTOUT` Audit

Audit scope: `14` multi-user slices partitioned into `361` contiguous segments (`privacy_verified = true`, mapped against `tools/shark_replay_viewer.py` `DEFAULT_TAG_CATALOG` + `tier_*` and stress tags).

### 3.1 Summary Counts (`79.12 min` Total Across `user1` & `user2`)

| User | Level | `HQ_CLEAN` | `HQ_STRESS` | `LOW_Q_CUTOUT` | Total |
|---|---|---:|---:|---:|---:|
| **`user1`** *(all carry `hash_A R_z(180)` raw; `HQ_CLEAN` = clean post-`O_24` fix)* | **Slices** | **4** (`29.61 min`) | **2** (`7.33 min`) | **2** (`5.36 min`) | **8** (`42.30 min`) |
| **`user1`** | **Segments** | **109** (`27.95 min`) | **31** (`5.62 min`) | **51** (`8.73 min`) | **191** (`42.30 min`) |
| **`user2`** *(all 6 body IMUs `M=I`; wild-rig traits explicitly tagged)* | **Slices** | **1** (`9.15 min`) | **4** (`25.93 min`) | **1** (`1.74 min`) | **6** (`36.82 min`) |
| **`user2`** | **Segments** | **49** (`9.42 min`) | **85** (`20.14 min`) | **36** (`7.26 min`) | **170** (`36.82 min`) |
| **Combined** | **Slices** | **5** (`38.76 min`) | **6** (`33.26 min`) | **3** (`7.10 min`) | **14** (`79.12 min`) |
| **Combined** | **Segments** | **158** (`37.36 min`) | **116** (`25.76 min`) | **87** (`16.00 min`) | **361** (`79.12 min`) |

### 3.2 Slice-by-Slice Audit & Keep/Cutout Recommendations

#### `user1` (`8` Slices, `6T` Wi-Fi `BNO085`, `filter=none(0.0)`, `0 cm` real floor, `hash_A R_z(180)` on HIP)

| # | Slice (`user1/...`) | Dur (m) | Ref (`obs_yaw`) | Tier | Action | Recommended Keep / Cut Intervals & Rationale |
|---|---|---:|---|---|---|---|
| 1 | `060210-02` | 10.00 | `v3_2` (`40.1%`) | **`HQ_CLEAN`** | `keep_full` | **Keep all (`0..600 s`)** - purest `user1` flagship post-`O_24` (`0` cutout; 1-min walk, 2.35-min bed lounge, 3 sits, mount, 180-deg turns, `0` waist flips, max hitch `7.5 ms`). |
| 2 | `060210-01` | 10.00 | `v3_2` (`48.2%`) | **`HQ_CLEAN`** | `keep_full` | **Keep all** (`8.80 m` `HQ_CLEAN` `[0..27]`, `[99..600 s]` + `1.20 m` `HQ_STRESS` `[27..99 s]` deep `97 deg` bow `183 cm` overshoot & `801.5 ms` solve hitch; also #1 live `6T interpQ` waist-flip reproducer). |
| 3 | `060210-03` | 7.45 | `v3_1` (`12.0%`*) | **`HQ_CLEAN`** | `trim_subsegments` | **Keep `[0..419.5 s]`** (`6.99 m` `HQ_CLEAN` walk/sit/kicks); **cut `[419.5..447.0 s]`** (`27.5 s` manual proportions `-8` click fiddling + controllers-off tail). |
| 4 | `063513-01` | 2.16 | `v3_1` (`9.2%`*) | **`HQ_CLEAN`** | `keep_full` | **Keep all (`0..129.4 s`)** - ONLY `user1` slice with exact `163.4 cm` `PropV2` solve (`[0..45 s]`) + sits/figure-8 walk (`max hitch 7.1 ms`). |
| 5 | `051724-01` | 3.02 | `v3_2` (`24.9%`) | **`HQ_STRESS`** | `trim_subsegments` | **Keep `[0..170.0 s]`** (`2.83 m` reproduces all `6` false `HIP<->CHEST` swap alerts + `174 cm` overshoot + `823 ms` hitch); **cut `[170.0..181.2 s]`** (`11.2 s` pre-swap UI scrap). |
| 6 | `054027-01` | 4.31 | `v3_1` (`10.3%`) | **`HQ_STRESS`** | `trim_subsegments` | **Keep ONLY `[126.0..190.5 s]`** (`1.07 m` cold-boot unmounted onboarding/overshoot stress); **cut `[0..126.0]` & `[190.5..258.5 s]`** (`3.23 m` unmounted wander + 34%-stale UI tail). Never use for live heading KPIs. |
| 7 | `051724-02` | 3.22 | `v3_1` (`5.7%`) | **`LOW_Q_CUTOUT`** | `archive_or_drop` | 0 walking, `74%` static UI stand, `0%` leg yaw obs, `12.9%` `age>50 ms`, controllers off in kneel/tail; fully superseded by `060210` & `user2/000218`. |
| 8 | `054027-02` | 2.15 | `v3_1` (`13.1%`) | **`LOW_Q_CUTOUT`** | `archive_or_drop` | `+17 cm` broken proportions (`-20.6 cm` buried feet), `1013.5 ms` server stall, `0%` leg yaw obs, ends `0.5 s` before `L_SH` power-off; superseded by `060210`/`063513`. |

*(\*`user1/060210-03` and `063513-01` currently have `ref_v3_1` caches without `O_24`; rebuilding on `ref_v3_2` raises leg `obs_yaw` from `9-12%` to `~40%+`.)*

#### `user2` (`6` Slices, `6T` recorded `BNO085` + `2` unrecorded feet, `+15 cm` floor, upside-down thighs, inner-ankle shins)

| # | Slice (`user2/...`) | Dur (m) | Ref (`obs_yaw`) | Tier | Action | Recommended Keep / Cut Intervals & Rationale |
|---|---|---:|---|---|---|---|
| 1 | `000218` | 9.15 | `v3_2` (**`57.0%`**) | **`HQ_CLEAN`** | `trim_subsegments` | **Keep `[0..129.0]`, `[147.8..400.0]`, `[452.0..549.2 s]`** (`7.97 m` `HQ_CLEAN` highest `obs_yaw` in friend corpus, `5/5 GREEN`, exact `1.496 m`) + **`[400.0..452.0 s]`** (`0.87 m` `HQ_STRESS` flagship stairs x2 `-1.27 m`); **cut `[129.0..147.8 s]`** (`18.8 s` accidental `-84 deg` sideways double-tap `rc1/2`; keep full file for `M<=1` parser check). |
| 2 | `235908` | 3.07 | `v3_2` (`21.9%`) | **`HQ_STRESS`** | `trim_subsegments` | **Keep `[15.9..97.7 s]`** (`1.36 m` `HQ_STRESS` golden deep-squat `PropV2 #3` solving `149.59 cm` / `0.07 cm` shin accuracy + `+15 cm` floor warning + fixing inverted thighs) + **`[97.7..184.3 s]`** (`1.44 m` `HQ_CLEAN` post-cal walk/sit/recline); **cut `[0..15.9 s]`** (`15.9 s` pre-cal lead-in). |
| 3 | `001549` | 13.20 | `v3_2` (`36.7%`) | **`HQ_STRESS`** | `trim_subsegments` | **Keep `12.01 m` `HQ_STRESS`** (`[22.1..86.0]` back-HIP `PropV2 #4`, `[120..222]` real `+42.6 deg` `R_SH` shift positive control, `[236..495.6]` & `[497..792 s]` back-HIP `5/5 GREEN`, flagship `BNO085` bed sleep `[404..412]` & `[552..584 s]`, `R_FOOT` split walk, high kicks/tuck-jumps); **cut `71.4 s`** (`[0..22.1]`, `[86..120]`, `[222..236]`, `[495.6..497.0 s]`). |
| 4 | `003607` | 5.58 | `v3_2` (`19.1%`) | **`HQ_STRESS`** | `trim_subsegments` | **Keep `[0..172.0]`** (`2.87 m` `smoothing 0.2` desync + `605 deg/s` shake) & **`[246.0..324.0 s]`** (`1.30 m` nadir seated fold + 40 s sit) to validate `getPhysicsRotation()`; **cut `[172.0..246.0]`** (`74.0 s` manual bone-slider fiddling) & **`[324.0..335.0 s]`** (`11.0 s` tail). |
| 5 | `234905` | 4.08 | `v3_1` (`22.5%`) | **`HQ_STRESS`** | `trim_subsegments` | **Keep ONLY `[74.4..140.0 s]`** (`1.09 m` cold-boot inverted-thigh `PropV2 #1` capture/apply); **cut `[0..74.4]` & `[140.0..244.6 s]`** (`2.98 m` uncal wander + broken `130.8 cm` / `70 deg`-wrong `R_SH` post-apply checks). |
| 6 | `235518` | 1.74 | `v3_2` (`10.6%`) | **`LOW_Q_CUTOUT`** | `trim_subsegments` / archive | **Cut `[0..36.3]` & `[74.8..104.3 s]`** (`1.10 m` static backwards-thigh scraps); retain ONLY **`[36.3..74.8 s]`** (`38.5 s` `HQ_STRESS`) as straight-leg `sv=[13.3, 7.6]` calibration negative control. |

---

## 4. "Did We Miss Anything Immediate?" Red-Flag Sweep Verdict

### Verdict: **FOUND - 3 Genuinely New Issues Beyond Waves 1-3 (`1 P0`, `2 P1`) + `1 P2` Hardware Insight + `1` Minor Hygiene Note**

#### Genuinely NEW Findings (NOT Covered by Waves 1-3)

1. **[P0 - CRITICAL LIVE `6T` BUG] `HumanSkeleton.kt` `extendedSpineModel` `interpQ`/`lerpQ` Quaternion Hemisphere-Flip Waist Break (`8,792` `pre_pos` / `7,829` live `post_pos` frames across `5/14` `6T` captures; `0` on Nikki `9T`):**
   - **Observed Symptom:** While the user stands completely upright (`HIP` & `CHEST` tilt `< 12 deg`, `dot(adjH, adjC) = +0.995..+0.999`), `waistBone` (`WAIST - CHEST`) instantaneously snaps **`82.5..125.4 deg` sideways/upward in a single `5.5 ms` tick**, jumping `WAIST`, `HIP`, `KNEES`, and `FEET` by `20-35 cm` with zero IMU movement for `0.12-3.22 s` runs:
     - `user1/060210-01`: **`4,472` `pre_pos` / `4,439` live `post_pos` frames (`4.04%`, `37` runs, max `120.0 deg`, e.g. `t=143.02 s`, `201.46 s`)**
     - `user2/000218`: **`3,325` `pre_pos` / `2,946` live `post_pos` frames (`3.72%`, `27` runs, max `125.4 deg`, e.g. `t=73.30..74.76 s`)**
     - `user2/003607`: **`456` `pre_pos` / `120` `post_pos` frames (`0.84%`, max `119.9 deg`)**
     - `user2/235908`: **`438` `pre_pos` / `223` `post_pos` frames (`1.46%`, max `118.9 deg`)**
     - `user2/001549`: **`101` `pre_pos` / `101` `post_pos` frames (`0.08%`, max `112.2 deg`)**
     - `Nikki 9T`: **`0 / 1,452,000` frames (`0.00%`)** because `wTr != null` skips the `6T` `extendedSpineModel` branch.
   - **Verified Root Cause (`HumanSkeleton.kt:1033, 1038, 1056, 1068` & `1413, 1417, 1442, 1467`):** Both `applyExtendedSpineAndPelvis()` and `applyExtendedSpineAndPelvisPrimitive()` call `chestRot.interpQ(hipRot, waistFromChestHipAveraging)` and `leftLegRot.lerpQ(rightLegRot, 0.5f)` (8 total callsites). Unlike `interpR` (used right below in `extendedPelvisModel` `L1102/L1509` and `extendedKneeModel` `L1168-1169/L1586-1587`), `interpQ`/`lerpQ` intentionally does NOT align quaternion hemispheres (`dot < 0`, per `HumanSkeleton.kt:2014`). Whenever `chestRot` and `hipRot` receive opposite quaternion signs (e.g., `HighDisturbanceTrackerFilter.getEffectiveSlotQuat()` canonicalizing one damped slot while the neighbor has `w < 0`, `qYaw * raw` crossing `w = 0`, or a raw BNO085 hemisphere flip), `interpQ` slerps the long way (`~180 deg` upside-down) and `Constraint.kt` clamps the waist to `85-125 deg` sideways.
   - **Recommended Immediate Fix:** Replace `interpQ` / `lerpQ` with `interpR` (or explicitly hemisphere-align `q1` when `q0.dot(q1) < 0` before interpolating) across all 8 `extendedSpineModel` callsites (`L1033, L1038, L1056, L1068, L1413, L1417, L1442, L1467`; keep finger extrapolation `L2026-2054` untouched). Add a `6T` opposite-hemisphere unit test (`dot(chestRot, hipRot) < 0`).

2. **[P1 - NEW HARDWARE DISCOVERY] BNO085 Internal `+9.0..+10.0 ms` `imu_lin_acc` vs `imu_raw_rot` Lag:**
   - Verified across `13/13` clean BNO085 captures (`user1` `8/8`: `+9.86 / +9.05 ms`; `user2` `5/5`: `+10.00 / +9.33 ms`, `r = 0.95-0.97`) vs `+2.26 / +1.27 ms` on Nikki `ICM-45686`. Explains `~+8 ms` of the BNO085 HMD lag gap, accounts for why single-lag HMD delaying cannot align both `a_ch` and `K_ch`, and reinforces keeping `K9_Final` `< 100 Hz` `14 Hz` `VelHPF_Fast` ZOH-adapted (Wave 2).

3. **[P1 - NEW RUNTIME FINDING] `0.49-1.01 s` `VRServer` Main-Loop Stalls During Synchronous `PhysicsProportionsV2` Solve:**
   - Verified in `IkSidebandServer.kt:392-394`: `handleProportions()` calls `runOnServerThread(...) { managerProvider().handleProportionsAction(action, applyMounting) }`, executing batch `stopAndSolve()` synchronously on the `180 Hz` `VRServer` pose thread. This produced **`823.0, 638.0, 1013.5, 801.5 ms`** single-tick stalls on `user1` and **`552.9, 67.9, 579.9, 490.2 ms`** stalls on `user2` (`3.9-18.3 s` before `rc 0->1` Apply; `dropped_frames = 0` because the pose loop itself froze, vs Nikki's non-calibration clips `max_hitch = 13.98 ms`). Offloading batch `stopAndSolve()` compute off the pose thread (snapshotting `IkCaptureBuffer` on pose thread, solving on background executor, publishing result back) removes the `0.5-1.0 s` live VR tracking freeze during calibration Stop.

4. **[P2 - NEW HARDWARE INSIGHT] BNO085 Quiet-Window Rate Throttling (`81-90 -> 50.6-62.2 Hz`) + `6-14 Hz` Shin RF Shadowing:**
   - Even outside `user2/001549` deep bed sleep (`21-41 Hz`, `7.2 s` gaps), both `user1` and `user2` `BNO085` units throttle down to `50.6-62.2 Hz` during ordinary `5 s` quiet stands/sits, and shin trackers run `6-14 Hz` slower than chest (`user1`: `83.7 vs 92.3 Hz`; `user2`: `74.3 vs 88.3 Hz`) with `3.0-5.5x` more active `>50 ms` gaps (`2.94%` / `5.32%` vs `0.97%` Nikki). Reinforces Wave 1 `tps`-adaptive freshness and Wave 2 `< 100 Hz` `K9` tuning.

5. **[MINOR HYGIENE] Pre-Mount Unnormalized Shin `adj_rot` (`~2e-4`):**
   - `user1/054027-01` (`96,428` frames, `||q|| = 1.00023`) and `user2/234905` (`44,364` pre-Apply frames, `||q|| = 0.99987`) show `| ||q|| - 1 | > 1e-4` strictly on `L_SH`/`R_SH` before first mounting reset (`raw_rot` norm error `<= 5.4e-5`). Numerically benign (`~2e-4`), likely an unnormalized default shin `mountRotFix` in `vrconfig.yml`.

#### Already Covered by Waves 1-3 (Quantified Directly Here)

- **PingPong `dataTick()` spoof (Wave 1):** Confirmed exact `500 ms` / `1000 ms` periodic signature on **100% of `user1` & `user2` clips** (`0.65-1.38 Hz`, `0.96-1.42%` of `update_mask` ticks, `dt_p50 = 505-1004 ms`, spoofing `age_p50 = 2.7-3.9 ms` on bit-identical `raw_rot` + `lin_acc`).
- **`user1` `HIP` `hash_A` `R_z(180)` accel inversion (Wave 1 `TrackerAccelHealthMonitor` + `ref_v3_2` `O_24`):** Confirmed negative `HIP` vs `HMD` `a_y` correlation (`-0.24..-0.49`) on `8/8` `user1` slices (`6/6` positive on `user2`).
- **`user2 003607` `smoothing(0.2)` desync (Wave 1 `Tracker.getPhysicsRotation()`):** Confirmed exact `+15.60..+15.87 ms` `adj_rot - raw_rot` lag and `46.6%` `adj` changes without `raw` change.
- **Quest Pro controller optical freezes (Phase 35 `G1`/`G2`):** Confirmed `119 s` (L) / `141 s` (R) of fresh-timestamp bit-identical freezes up to `34.75 s` on Nikki `Quest Pro` controllers, vs **`0` freezes `>= 50 ms`** on `user1` controllers and **`0` freezes `>= 30 ms`** on `user2` Steam Frame HMD & controllers.

#### Confirmed CLEAN (Zero Hidden Anomalies)

- **BNO085 Magnetometer / ARVR Snaps:** `0` across all `14` friend captures.
- **Orient-only vs Accel-only UDP Splits:** `99.99%` arrive together on `user1` & `user2` (`rot_only = 0.000%`, `acc_only = 0.007-0.013%`).
- **Sensor Saturation / Clipping / Numerical Corruption:** `0` NaN/Inf, `0` zero-quats, `0` accel/gyro rail clipping across all `19` captures.
- **Timestamp / Counter Integrity:** `0` `dt <= 0`, `0` `seq_num` gaps, `0` `dropped_frames`, `0` `nano_time`-vs-`wall_ms` jumps `> 50 ms` (`-4..+1 ppm`). *(Benign cross-thread microsecond read race: `imu_age_ms` dips to `-0.4..-38.5 us` on `0.007-0.45%` of connected frames.)*
- **Wired Extension `HIP` Extra Lag:** `0.00 ms` median skew vs `CHEST` (`93.3%` same-tick arrival on `user2`).
- **Wireless HMD Freezes:** `user1` Quest Pro (Linux Steam Link, reported as Quest 2 in SteamVR metadata) had only `1` fresh freeze `>= 50 ms` (`55.1 ms`), `0` teleports; `user2` Steam Frame had **`0` freezes `>= 30 ms`** (max `25.5 ms`), `0` HMD teleports.

---

## 5. Methodology & Reproducibility Summary

- All telemetry, quiet-drift, rate/ZOH, cross-channel lag, counterfactual sensitivity, and capture-quality metrics above were computed strictly read-only from raw `SLIMEHR1` `.slimebin` captures (plus existing `ref_v3_2` `.ref.npz` caches where noted) using pure-NumPy/SciPy analysis scripts with synthetic `+-20.0 ms` cross-correlation self-tests (`<= 0.02 ms` error).
- Multi-user raw recordings remain local-only under `.gitignore` (`sessions_users/`) and are never committed to git.
