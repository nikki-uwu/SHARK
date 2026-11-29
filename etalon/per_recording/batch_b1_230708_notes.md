# Wave 2B-1 Audit Notes: `rec_2026-11-23_230708.slimebin` (9T & 6T, stride=1)

- **Server baseline:** `f322ccf0d` (capture server `1c3af331`), `EtalonReplayRunner` `--stride 1`
- **Recording:** `rec_2026-11-23_230708.slimebin` (`1,099,623` frames, `6825.074 s` / `1.90 hr`, `9` resets `rc=0..9`, `27` events `E081..E107`)
- **Outputs:**
  - [rec_2026-11-23_230708_audit_9t.json](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/etalon/per_recording/rec_2026-11-23_230708_audit_9t.json)
  - [rec_2026-11-23_230708_audit_6t.json](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/etalon/per_recording/rec_2026-11-23_230708_audit_6t.json)

## 1. Run Summary (9T vs 6T)

| Metric | 9-Tracker (`layout=9`) | 6-Tracker (`layout=6`, slots `[0,2,3,4,5,6]`) |
| --- | --- | --- |
| Elapsed / Throughput | `66.966 s` (`16420.5 fps`) | `84.429 s` (`13024.2 fps`) |
| Events (`n=27`) | `PASS=18, WARN=2, FAIL=7` | `PASS=19, WARN=3, FAIL=5` |
| Flagged Anomalies | `17` (3 clusters, all `SUDDEN_TARGET_JUMP`) | `6` (2 clusters, all `SUDDEN_TARGET_JUMP`) |
| Final Strap Green / Locked | `8/8` (`all_green=true, locked=true`) at `1870.92 s` | `5/5` (`all_green=true, locked=true`) at `1077.54 s` |
| Strap Closure / Slips | `mean_closure_drop_pct=64.35%`, `n_slip_events=0` | `mean_closure_drop_pct=70.81%`, `n_slip_events=0` |
| Recenter / HMD Lost / Glitch Hold | `0 / 0 / 3` | `0 / 0 / 3` |
| Stall Hold / Max Stretch / NaNs | `0 / 0.000194 mm / 0` | `0 / 0.000210 mm / 0` |
| Max Applied Yaw | `13.635 deg` (`L_UPPER_LEG` @ `rc=9`) | `16.064 deg` (`L_UPPER_LEG` @ `rc=9`) |

---

## 2. Cleanly Passing Coverage (`18` Common PASS Events + `E104` 6T PASS)

All safety gates held without false recenters, stale slews, sitting drift, or broken-edge leaks:
- **Walking & Automount (`E082`, `E085`, `E086`, `E088`, `E089`):** `E082` `walkUpFrac=0.909`, `19` cycles; `E085` `rc=0->1` `dMAE=-0.33` (9T) / `-0.01` (6T); `E086` `rc=1->2` `dMAE=+0.00`; `E088` sideways-look max delta `0.06` (9T) / `0.07 deg` (6T); `E089` automount `9/9` `bow25=4/4 mae=3.21 deg` (9T) and `6/6` `mae=3.43 deg` (6T) with `cleanMermaid=0.000 deg`.
- **HMD Freeze, Wi-Fi Dropout, Manual Resets (`E092`, `E093`, `E094`, `E096`, `E098`, `E099`, `E100`, `E101`, `E102`, `E105`, `E107`):**
  - `E092` (4 real Quest Pro HMD freezes `1365.36..1372.81 s`): `0` recenter triggers, `0.0000 deg` slew in both.
  - `E099` (`4069.21..4076.39 s` Wi-Fi dropout, `114` / `111` stale frames): `0.0000 deg` stale slew, `staleSvfInc=0` in both.
  - All `9` manual resets zeroed `applied` and `target` cleanly (`<= 0.0000 deg` post-reset); seated resets (`E098`, `E100`, `E101`) preserved `PAUSED_POSTURE`.
  - `E107` (`6788..6825.074 s`, HMD on `1.37 m` table): `isHmdOffHead` held `PAUSED_POSTURE` with `holdLat=0.00 s`, `holdExc=0.000 deg` in both.
- **Broken Edge Attribution (`E095`, `rc=3`, `1421.801..2169.421 s`):** Zero harm (`0` slots harmed, `dMAE=-0.08 deg` 9T / `-0.41 deg` 6T). Peak `11.235 deg` pull in 9T was physical `LEFT_LOWER_LEG` recovery after `WAIST->CHEST` turned green at `1870.92 s` (`trueRc4[5]=+14.26 deg`); see Cluster A below.
- **Duck-Foot Quiet Stand (`E106`, `6465..6622 s`):** `quietRShinTgt=0.000 deg` during quiet windows in BOTH 9T and 6T, though 6T had `windowAppDelta=8.931 deg` (vs `3.665 deg` in 9T) from a pre-quiet transient at `6447..6474 s` (Cluster E below).

---

## 3. Deep Investigation & Classification of Every `WARN`, `FAIL`, and Anomaly

### Item 1: `E081` (`0..225 s`) & `E087` (`530..640 s`) `calib_strap_learn`
- **Observed:** 9T `FAIL` (`E081`: `nGreen=4/8`, `E087`: `6/8`); 6T `WARN` (`E081`: `4/5`, `E087`: `4/5`); `slips=0` in both.
  - Leg and arm edges turned green promptly in both topologies: `R_TH->R_SH` (`32.92 s`), `L_TH->L_SH` (`51.99 s`), `HIP->R_TH` (`204.98 s`), `HIP->L_TH` (`212.01 s`); arms in 9T `CH->R_UA` (`399.50 s`), `CH->L_UA` (`485.02 s`).
  - Only spine edges remained below `SIGMA_MIN_THRESH=40.0` at `640.0 s`: in 9T `HIP->WAIST minEig=11.08` (`stabCm=0.000`), `WAIST->CHEST minEig=10.36` (`stabCm=0.000`), turning green later at `1554.01 s` (`tAccum=832.19 s`) and `1870.92 s` (`tAccum=1028.61 s`, `final minEig=43.88 / 40.06`, `stabCm=0.022 / 0.040 cm`); in 6T `HIP->CHEST minEig=27.12`, turning green at `1077.54 s` (`tAccum=637.20 s`, `final minEig=40.13`, `stabCm=0.157 cm`).
- **9T vs 6T Parity:** Same physical cause; 6T scores `WARN` instead of `FAIL` solely because merging `WAIST` leaves `1` spine edge below `actE` vs `2` in 9T (`EtalonReplayRunner.java:2263`).
- **Classification:** **`SENSOR_OR_ENV_LIMIT`** - Short spine levers (`|u_p|, |u_c|` ~ `4..20 cm`) during predominantly upright walking provide ~10x less cross-joint rotational Fisher information than `42..51 cm` leg segments. Note that `E081`/`E087` (`events.csv`) evaluate strict `225 s` and `640 s` wall windows, whereas once converged at `1870.92 s` (9T) / `1077.54 s` (6T), spine offsets remain locked green for the full `2 hr` session with `< 0.16 cm` stability and `0` slips.

### Item 2: `E084` (`352..413 s`) `kinematics_floor_rise`
- **Observed:** `WARN` in BOTH 9T (`minFloorGain=1.000`, `stretch=0.000148 mm`, `maxSpineDelta=2.08 deg`, `maxPull=1.09 deg`) and 6T (`minFloorGain=1.000`, `stretch=0.000169 mm`, `maxSpineDelta=2.19 deg`, `maxPull=1.814 deg`).
- **Root Cause:** From [AnalyticalSmoothSpine.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/AnalyticalSmoothSpine.kt#L427-L429), `floorDropThresh = (0.33f * refStandY).coerceIn(0.42f, 0.60f) = 0.600 m`. Across `E084` (`timeline.csv` `S0048..S0064`), these 5 rises start from chair height (`hmd_y_rel=0.736..0.774`), giving `minHy=1.568 m` and `maxDrop=0.593 m < 0.600 m` threshold. Real deep crouches engage `FloorDamper` cleanly (observed `globalMinFg=0.250` at `t=641.89 s`, `S0093` `hmd_y_rel=0.740`, `hy < 1.56 m`).
- **9T vs 6T Parity:** Identical `minFloorGain=1.000`, `minHy=1.568 m`, zero stretch (`< 0.0002 mm`).
- **Classification:** **`HARMLESS_EXPECTED`** - Chair rises sit `7 mm` shy of the intentional `0.60 m` floor-crouch threshold; spine continuity and bone lengths are clean (`< 0.0002 mm`).

### Item 3: `E083` (`228..329 s` kneel) & `E090`, `E091`, `E097`, `E103` (`safety_sit` bouts)
- **Observed (`FAIL` in BOTH 9T & 6T):**
  - Post-entry HOLD was **spotless** across all 5 bouts in both 9T and 6T: `holdExc=0.000 deg`, `tgtDiff=0.000 deg` (including `E097` 45-min sit across `rc=5..7`).
  - Every `FAIL` came from two pre-HOLD metrics during the transition into kneel/sit:
    - `E083` (`228..329 s` kneel): `holdLat=20.73 s` (`> 10.0 s` FAIL in 9T & 6T); `onsetExc=0.937 deg` (9T, `HIP` decaying `1.675->0.738`, with `R_TH` briefly target-pulled to `0.60 deg`) / `0.662 deg` (6T, `HIP` decaying `0.999->0.337` while `R_TH` reached `0.78 deg`).
    - `E090` (`838..1076 s` sit): `holdLat=17.40 s` in both; `onsetExc=0.000 deg` in both.
    - `E091` (`1127..1365 s` sit): `holdLat=12.16 s` in both (shorter only because pre-sit bend `S0127` at `1117.5..1121.5 s` pre-loaded non-upright frames); `onsetExc=0.514 deg` in 9T (`CHEST` `0.021->0.535`), **`1.571 deg` (`> 1.50` FAIL!) in 6T (`R_UPPER_LEG` `0.000->1.571 deg` at `1139.150 s`, `tgt=+3.6 deg`, `L_UPPER_LEG` `0.00->1.46`)**.
    - `E097` (`2906..5604 s` sit): `holdLat=20.10 s` in both; `onsetExc=0.000 deg` in both.
    - `E103` (`5666..6133 s` sit): `holdLat=16.95 s` in both; **`onsetExc=1.693 deg` (`> 1.50` FAIL!) in 9T (`WAIST` `-1.011->-2.704 deg` at `5682.942 s`, `tgt=-3.2 deg`, `L_UA` `-0.28->-1.33 deg`)** vs `0.181 deg` in 6T (`R_UPPER_LEG` `-0.087->-0.268`, since `WAIST` is inactive/mirrored to `HIP` in 6T).
- **Root Cause (Two Separate Mechanisms):**
  1. **Unweighted `30 s` Pause Ring (`AutoHeadingRecovery.kt`):** Posture pause triggers when `upFrac < 0.45` across the full `750`-frame (`30 s` @ `25 Hz`) ring. Starting from `upFrac=1.00`, draining `55%` of a full ring requires `16.5 s` plus up to `3.5 s` worker cadence, yielding a structural `16.95..20.73 s` pause latency (vs `10.0 s` FAIL gate).
  2. **Pre-HOLD `ori` Bias Driven by Hand/Controller Telemetry:** Because pause takes `12..21 s`, `AutoHeadingOriKotlinNet` runs 3-5 cycles *while sitting* (`t=1128..1139 s`, `t=5661..5683 s`). Controller drops/reconnects (`t=1132.82` left hand disconnects to `(0,0,0)` world origin `age=-1`) and seated hand poses amplify `ori` (`6T E091` `ori=+8..+12.6 deg`, `svf[4]=+4.5` -> `R_TH=1.571 deg`; `9T E103` `ori=-7..-8.6 deg` while `WAIST` lacked strong SVF4 edge constraint -> `WAIST` pulled `-1.01->-2.70 deg`).
- **Classification:** **`REAL_EDGE_CASE_OR_BUG`** - Adding a fast recent-tail gate (e.g., `frac3s < 0.20` after `>= 3 s` non-upright) would cut sit/kneel pause latency from `17..21 s` to `~3..6 s`, simultaneously eliminating the `1.57..1.69 deg` pre-pause excursions in `E091`/`E103`. (Controller disconnect gating is addressed under Item 6 below.)

### Item 4: `E104` (`6133..6170.518 s`, `rc=8->9`) `recovery_post_sit`
- **Observed:** `9T=WARN` (`wakeDt=8.87 s`, `mae=3.39->1.89 deg`, `cut=44.4%`); `6T=PASS` (`wakeDt=8.87 s`, `mae=3.29->1.37 deg`, `cut=58.4%`, `maxPull=16.064 deg`).
- **Root Cause (9T vs 6T Comparison):**
  - True drift at `rc=9`: `[+0.27, -2.77, +0.27, +13.49, -0.97, +4.57, -0.17, +6.39, -1.63] deg`.
  - In **9T**, `L_UPPER_LEG` recovered `+13.63 deg` (`-0.14 deg` error vs `+13.49 deg` true), harming `0` slots and cutting active MAE9 by `-1.51 deg`. However, it falls `5.6%` short of the `50%` `WARN` cutoff (`EtalonReplayRunner.java:2331`) because unrecovered `WAIST` (`-2.77`), `L_LOWER_LEG` (`+4.57`), and `L_UPPER_ARM` (`+6.39`) stay in 9T's 9-slot denominator, whereas 6T omits `WAIST` and arms and ends at `1.37 deg` (`cut=58.4%`, `L_TH=16.06 deg` slight overshoot from `svf[3]=19.1 deg`).
  - Subtle wake-timing quirk in 9T: at `t=6141.87 s` (`8.87 s`), 6T genuinely woke `L_TH` (`svf[3]=15.0 >= 15.0` -> `tgt[3]=+4.4`), whereas 9T had `svf[3]=13.1 < 15.0` due to spine path offset (`HIP->WAIST` minus) and kept `tgt[3]=0.0` until `t=6145.37 s` (`+12.37 s`, helped by Cluster C's hand-induced `ori` spike); 9T still logged `wakeDt=8.87 s` only because stale pre-sit targets (`WAIST -2.7`, `L_UA -1.3`) reset to `0` at `6141.87 s`.
- **Classification:** **`REAL_EDGE_CASE_OR_BUG`** (subtle; 9T `L_TH` wake waited until `12.37 s` and relied on `ori` `+33.6 deg` surge before `svf[3]` crossed `15 deg` at `6159.39 s`).

### Item 5: 9T Anomaly Clusters A, B, C (`17` Hits Total - All `SUDDEN_TARGET_JUMP`)
First, note a measurement property in [EtalonReplayRunner.java](file:///E:/Development/SlimeVR/Inverse%20Kinematic%20Heading%20Recovery/tools/EtalonReplayRunner.java#L1402-L1415): `ring1Hz` samples every `~1.003 s`, so 10 intervals span `10.03 s`. Normal `0.50 deg/s` rate-limited slewing moves `5.002..5.020 deg` in `10.03 s`, triggering `SUDDEN_TARGET_JUMP` (`d10 > 5.0` when `!postSitBurst`) during completely smooth slews (zero discontinuous target-to-applied steps occurred anywhere in 9T or 6T). Underlying causes split into:

- **Cluster A (9T only, `9` hits `2056.4..2072.5 s` & `2090.5..2101.6 s`, `LEFT_LOWER_LEG`, `5.008..5.016 deg`):**
  - Inside `E095` (`rc=3`) AFTER `WAIST->CHEST` had turned green (`1870.92 s`), with genuine `L_SH` drift (`trueRc4[5]=+14.26 deg`). At `2055.83..2083.86 s`, corroborated `svf[5]=16.0..18.4` and `ori[5]=5.2..7.4` legimately drove `tgt[5]=10.9..14.6 deg` (`0 -> 11.23 deg` peak at `2087.36 s`); when walking stopped (`S0278`), `svf[5]` dropped to `0` and `app[5]` smoothly decayed back at `-0.50 deg/s`, tripping `d10=5.01..5.02 deg`. In 6T, `ori[5]` peaked at `3.6 deg < 4.0` (`tgt[5]=0.4..0.5`, `app=0.34`).
  - **Classification:** **`HARMLESS_EXPECTED`** (legitimate smooth recovery + decay triggering `10.03 s * 0.5 deg/s > 5.0` detector boundary; `0` harm, `E095` `dMAE=-0.08 deg`).

- **Cluster B (9T only, `4` hits `2772.6..2785.7 s`, `LEFT_LOWER_LEG`, `5.005..5.020 deg`):**
  - Post-sit (`S0350..S0355`) `L_SH` burst (`postSitBurst[5]=true`, `svf[5]=15.5..15.6 >= 15`) slewed `app[5]` up `0 -> 10.68 deg` (`2761..2771.96 s`). At `2771.96 s` `svf[5]` cleared to `0` (`postSitBurst[5]` became `false`), so smooth return toward `0` at `-0.50 deg/s` tripped `d10 > 5.0` on 4 steps (6T had `svf[5]=13.3..14.3 < 15`, so no burst started).
  - **Classification:** **`HARMLESS_EXPECTED`** (normal post-burst smooth decay crossing `5.005..5.020 deg` in `10.03 s`; `> 5.0` check with `!curBurst` catches decay from an immediately preceding `burst` window).

- **Cluster C (9T only, `4` hits `6145.4..6158.5 s`, `LEFT_UPPER_LEG`, `5.015..5.018 deg`):**
  - Inside `E104` right after stand-up: at `6145.37 s`, `ori` spiked to `+27.0..+35.3 deg` while left hand was disconnected (`hand=(false,true)`, `lc=0`, left hand at `(0,0,0)`). This coincided in sign with real `svf[3]=+13.0 deg` (`< 15.0`, so `burst=false`), ramping `tgt[3]=11.8->12.4 deg` (`d10=5.015..5.018 deg`) until `svf[3]` reached `15.7` (`burst=true`) at `6159.39 s`.
  - **Classification:** **`REAL_EDGE_CASE_OR_BUG`** (triggered by controller-disconnect `ori` excursion at `6145.37 s`, though physically helpful for `+13.49 deg` `L_TH` drift here).

### Item 6: 6T Anomaly `1083.362..1093.398 s` (`LEFT_LOWER_LEG`, `5.018 deg`) + `fuseSvf4AndTinyOri` & Disconnected Controller Root Cause
- **Observed:** Immediately after `E090` sit stand-up (`1076.5 s`, `nonUp=223.7 s >= 75 s`), during short post-sit context (`tUp=4.0..11.0 s`), `AutoHeadingOriKotlinNet` exploded to **`ori = +81.5..+89.0 deg` across all 9 slots** at `1083.11..1090.11 s`, then flipped `-21.2..-12.3 deg` at `1093.62 s` before settling.
  - **In 6T (`1083.11..1090.11 s`):** `tgt[5]` (`LEFT_LOWER_LEG`) locked onto `+86.8 -> +82.4 -> +83.5 deg` (and `tgt[6]=+86.8 -> +82.4`), slewing `app[5]` `0 -> 5.26 deg` and triggering `SUDDEN_TARGET_JUMP` (`5.018 deg` at `1083.362..1093.398 s`).
  - **In 9T (`1090.11 s`):** `tgt[4]` (`RIGHT_UPPER_LEG`) spiked to `+82.8 deg` for one worker cycle (`app[4]` slewed to `1.91 deg`, staying below the `5.0 deg` anomaly threshold).
- **Exact Two-Part Code Root Cause:**
  1. **`fuseSvf4AndTinyOri` Clamp Bypass ([AutoHeadingRecovery.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/AutoHeadingRecovery.kt#L434-L460)):** Line 434 clamps `fusedYawDeg = svfYawDeg[k]` whenever `agreeDeg > 8 && sameSign && |ori| > |svf|`. For `L_TH/R_TH` (`svf=4.9..5.9 >= 4.0`), line 443 used that safe clamped value (`tgt=1.1..3.1`). However, for `L_SH/R_SH` in 6T (`svf=3.6..3.8`) and `R_TH` in 9T (`svf=3.8`), `3.2 <= |svf| < 4.0` failed line 443 (`min(|svf|, |ori|) >= 4.0`) and fell into **line 458**, which assigns `fusSafe[k] = oriZeroFirmDeg[k]` (`+86.8` / `+82.8 deg`) directly with **no clamp to `svfYawDeg` and no ramp**!
  2. **Native Controller Input Sensitivity ([AutoHeadingRecovery.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/AutoHeadingRecovery.kt#L941-L944), [AutoHeadingOriKotlinNet.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/AutoHeadingOriKotlinNet.kt#L356-L418)):** Replaying identical inputs with `lHandTracker/rHandTracker` disabled keeps `ori` at `+3.6..+5.4 deg` at `1083..1090 s`, `-1.3..-0.7 deg` at `6145 s`, `+1.2..+3.6 deg` during `6T E091`, and `-1.5 deg` during `9T E103`. With controllers enabled, two unguarded effects destabilize `AutoHeadingOriKotlinNet`: (a) `push5HzFrame` reads `lHand?.position ?: ph` without checking connection/status, so controller dropouts (`lc=0` at `1132.8..1142 s`, `6140.5..6156.4 s`, `6446 s`) feed world origin `(0,0,0)` + `IDENTITY` quaternion and saturate `velNat` to `+/-4 m/s`; and (b) controller pickup/motion (`1078.5 s` brief drop followed by cross-room hand swings) during cropped `4..11 s` post-sit windows produces `+85..+89 deg` `ori` spikes.
- **Classification:** **`REAL_EDGE_CASE_OR_BUG`**.

### Item 7: 6T Anomaly Cluster E (`6447.4..6474.5 s`, `5` Hits `RIGHT_LOWER_LEG`, `5.002..5.017 deg`) & `6503.31 s` Veto Clear (`E106` Pre-Quiet Window)
- **Observed:** Right before `E106` quiet standing windows (`6505..6558 s`, `6599..6621 s`), `RIGHT_LOWER_LEG` (`ori[6]=+10.8..+12.5 deg` while `trueRc9[6]=-0.17 deg`, `svf[6]=-4.1 deg` duck-foot opposing sign):
  - **At `6447..6457 s`:** Torso ancestor info dropped (`svf` cleared `R_SH` `svfEdgeValid=false`), `recentSvfVeto[6]` was `false`, and `hasSvfRoom=false` (`activeCount=1` in 6T; chest median weak). Fallback line 476 (`AutoHeadingRecovery.kt:467-483`) computed `relOnly = oriZeroFirmDeg[6] - oriMedianZeroFirmDeg = +14.0 deg` in **6T** (`tgt[6]=14.0->13.6`, slewing `app[6]` up to **`10.76 deg`** at `6461.28 s`), vs `+5.2..+6.8 deg` (`app[6]` peak `5.46 deg`) in **9T**. When walking resumed at `6461.28 s`, `svf[6]=-4.1` vetoed `tgt[6]=0.0`, slewing `app[6]` down `10.76 -> 4.18 deg` (`5` anomalies in 6T, `E106` `windowAppDelta=8.931 deg` vs `3.665 deg` in 9T).
  - **At `6503.31 s`:** When `HIP->WAIST` (9T) dropped again (`svf[6]=0`), [AutoHeadingRecovery.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/AutoHeadingRecovery.kt#L1567-L1569) `else if (!svf.maskObs[ed.child]) lastSvfVetoClockS[ed.child] = -1e9` **wiped `recentSvfVeto[6]`** (`true -> false` between `6499.80 s` and `6503.31 s` in 9T) despite `svf.edgeOk[R_TH->R_SH]` still being locally valid and `relOri - relSvf` transiently `<= 8 deg`, causing a `10.2 deg` (`1.75 deg` applied) pull spike in 9T (whereas 6T had `eopp[6]=true` at `6503.31 s` and held `tgt[6]=0.0`). During the subsequent quiet duck-foot periods (`6525..6558 s`, `6608..6621 s`), both 9T and 6T held `quietRShinTgt=0.000 deg` (`E106 PASS`).
- **Classification:** **`REAL_EDGE_CASE_OR_BUG`** - Both the line 1567 veto reset when an ancestor edge weakens (`!svf.maskObs[child]`) and the un-damped `relOnly` fallback (`lines 476-483`) allow `+10..+14 deg` asymmetric shin pulls prior to quiet stand (`6T 8.931 deg` / `9T 3.665 deg`).

---

## 4. Actionable Edge-Case / Bug Takeaways Summary

1. **[AutoHeadingRecovery.kt:458](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/AutoHeadingRecovery.kt#L458) Fuser Clamp Bypass (`3.2 <= |svf| < 4.0`):** Unbounded assignment of `oriZeroFirmDeg[k]` allows `+82.8..+86.8 deg` model outliers directly into `targetSafeDeg` (caused `6T 1083 s` `LEFT_LOWER_LEG` anomaly). Should at least respect line 434's `svfYawDeg[k]` clamp/ramp.
2. **[AutoHeadingRecovery.kt:941-944](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/AutoHeadingRecovery.kt#L941-L944) Disconnected Controller Telemetry + Post-Sit `ori` Stability:** Disconnected hands (`lc=0` / `rc=0`) inject `(0,0,0)` / `IDENTITY` and `+/-4 m/s` velocity transients into `AutoHeadingOriKotlinNet`, amplifying `+86.8 deg` (`1083 s`), `+35.3 deg` (`6145 s`, Cluster C), and seated `ori` bias (`E091` 6T / `E103` 9T).
3. **[AutoHeadingRecovery.kt](file:///E:/Development/SlimeVR/SlimeVR-Server/server/core/src/main/java/dev/slimevr/tracking/processor/ik/AutoHeadingRecovery.kt#L1567) Sit/Kneel Pause Latency (`12..21 s`) & Line 1567 Veto Reset:** `upFrac < 0.45` over `30 s` yields `16.95..20.73 s` kneel/sit `holdLat` (`5` FAILs in both 9T & 6T) and exposes pre-HOLD windows to `ori` excursions (`6T E091`, `9T E103`); line 1567 wiping `lastSvfVetoClockS[child]` + line 476 `relOnly` drives pre-duck-foot `R_SH` pulls (`6T Cluster E`, `9T 6503 s`).
