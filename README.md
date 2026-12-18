# SHARK - State-space Heading, Alignment & Rigid Kinematics (`alpha/v2`)

## References

SHARK is built using publicly available scientific research, open-source projects, and open information on the internet alongside our own original system design and engineering ideas. All shipped runtime dependencies and training weights are open and commercial-safe (zero proprietary or paid code, and zero non-commercial `NC` / `NC-ND` datasets or weights).

To keep attribution completely clear and transparent, see [references/REFERENCES.md](references/REFERENCES.md) for the full categorized reference index (open-source projects, libraries and datasets, algorithm and physics foundations, OS scheduling and runtime references, biomechanics literature, and surveyed papers), and see [progress.md](progress.md) (alongside [LESSONS_LEARNED.md](LESSONS_LEARNED.md) and [DEVELOPMENT_STORY.md](DEVELOPMENT_STORY.md)) for the full chronological build log, dates, experiments, and engineering trail.

## Introduction

Hi, meow meow everyone :3

This is my personal, completely open-source project for SlimeVR trackers and SlimeVR Server *(though since it's mostly inverse kinematics and IMU physics, you can adapt it to other IMU setups if you want)* to reduce - or maybe even get rid of - yaw drift during VR sessions.

As a side effect of chasing drift recovery, a whole set of other things ended up getting built or improved along the way:
- **Much better proportions estimation** (consistent closed-chain calibration)
- **Automatic tracker placement recognition** (blind auto-ID of which tracker is where, plus live left/right swap detection)
- **Much better auto-mounting** (plus continuous online mounting alignment)
- **Real 3D tracker/strap position estimation on your body** (figuring out where each tracker actually sits and how it's turned, feeding that straight into yaw-drift estimation and IK, plus detecting when straps shift on your body)
- **Rigid smooth spine & seated fixes** (removed floating feet / leg lift on deep bends with zero bone stretch, plus seated knee-overshoot fixes)
- **Seated and lying drift pre-compensation** (tracks 3D chip-frame drift while sitting or lying still)
- **High-disturbance tracker filtering** *(for bumps, pokes, and loose-strap wobble - though I still need to see how well it handles extreme moves; breakdancers and hardstyle dancers, I remember about you, I'll get the datasets and try to take care of you!)*
- **Playspace recenter guard & high-rate Windows timer fix** (keeps recenters and headset glitches from breaking tracker heading)

**Full transparency on AI:** This project is heavily AI-supported, and there are parts of the code I haven't even read myself. If you dislike AI-assisted projects, this is definitely one of them. Still, AI is a tool like any other - it depends on how you use it. I'm bringing over a decade of experience in R&D, radar, and embedded systems processing to push for the best quality I can with the time and energy I have: good runtime, low memory usage, solid compatibility, testing and validation, and real physics underneath.

If you want to see how a project like this actually gets built - with dates, walls I hit, and all the mistakes along the way - feel free to read the progress files (or let an AI summarize them for you). *(Feel free to tell me my diploma should be burned - some early decisions were pretty stupid and don't look like good engineering up front, and I'm not claiming it's great, but keeping the full trail open might still be useful as a reference for anyone trying something similar.)*

*This is just v1 of the intro. Later I'll also add plain-language explanations of the physics behind each block so you can understand why it works in simple terms without digging through formulas.*

**Why I built this:** Before jumping into server-side IK, I spent an insane amount of time squeezing everything I could out of my own custom SmolBrain trackers *(you can find v3 on my GitHub; v4, which I'm using right now, isn't pushed yet because I'm lazy, though the IMU and noise properties are basically the same)* - checking raw accelerometer, gyroscope, and magnetometer data and calibrating them to datasheet limits. Even then, consumer-grade IMUs still accumulate motion-induced drift coming from intrinsic sensor imperfections and the VQF processing sitting on top. Magnetometers didn't help either: even at knee height in a normal room, indoor magnetic field distortions swung by more than `+-5` to `+-10` degrees - worse than what multi-tracker kinematics can estimate without one.

Once I couldn't push a single sensor any further, the next obvious solution was using multiple trackers together - using your own body's physical limits and movement dependencies to recover heading. The idea isn't new (people have talked about it here and there and there are existing works you can find - it's pretty obvious once you think about it). I just didn't try it before because I was trying to stay away from all the coding and processing - I knew it would take an insane amount of time, so I figured I'd put my best effort into the PCBs and squeezing a single sensor. Once I hit that wall and got my vacation, I decided to jump in and try - and it worked *(I'm scared to say it worked because every day I make a recording, find a new bug, and it looks awful, yet at the same time instead of resetting every 15 minutes I now go roughly an hour - sometimes it's still unstable and something stupid happens, so I'm saying it worked, but I'm scared :'3)*.

If you try it and it helps your tracking, I'm super happy. If you have suggestions, want to report a problem, want to work on it, or just want to yap, the easiest way to reach me is on the SlimeVR Discord server - just search for **nikki**, feel free to ping me or send a message. Again, it's open source, so do whatever you want with it.

---

## Instructions & Technical Overview

Companion server fork: [nikki-uwu/SlimeVR-Server (`alpha/v2`)](https://github.com/nikki-uwu/SlimeVR-Server/tree/alpha/v2) (active `alpha/v2` @ `e21ba3e23`, latest release tag `v21.1.4-shark-alpha-v2` @ `9fe70225f`; frozen `alpha/v1` fallback at `496bcd9ca` / `v21.1.2-shark-alpha-v1`, with immutable `SHARK` `v1` bookmarks `v21.1.2-shark-alpha-v1 @ f7d8b2b` and `alpha-v1-final @ f78ad51`).

SHARK `alpha/v2` is a clean-room, single-engine Kotlin/JVM online & calibration tracking stack (`55` `ik/*.kt`, `50,833` LOC; `TinyOri`, `HighDisturbanceTrackerFilter`/`K9`, legacy `AutoHeadingRecovery`/`BlindTrackerAutoId`, and the `v1` `shark_py/` Python engine mirror retired; `UnifiedCalibration` rebuilt into `10` acyclic `Calib*.kt` bricks + thin `UnifiedCalibrationSolver.kt` with Two-Band Linear `R5` separation):
- **Online Heading & `BackgroundReferenceEstimator`:** Clean-room `BodyHeading` `S^1` factor graph + `Svf4FastObserver` (`V3` `blendBody`-decoupled torso loop, `S1_FastWaist` `WAIST` torso knee, coherence-tapered `partialTorsoMask` with read-only `rawInfo`/tapered `effInfo`, `60 s` wall-age / `10 s` pause-cap calibration clock) + `HeadingActuator` (pure horizontal forward-axis gaze projection with fail-closed vertical hold/release, `S1_FastWaist` settled small-angle delivery, seated carry-to-HOLD handoff with covariance intersection, bounded Stage-2-rate delivery, dual `online[2]`/`applied[2]` seated chest glance guard, `confirmedForHold` `firstSign` + opposing `fastOk`/`bg` stale-obs clear, and single-path Stage-2 HOLD accounting) + `YawGaugeLedger`, fused with the `50 Hz / 5-min / 15 s-stride` flat-load `BackgroundReferenceEstimator` (`CooperativePacer` `0.35 ms / 12 ms` micro-slicing on Windows EcoQoS / Linux `SCHED_IDLE`, independent `armEpochLeft`/`armEpochRight`, live per-arm 6-DoF VR controller circular-HMM `BackgroundArms` + `BackgroundArmV2` Circular-KF v3 [non-overlapping `v2Grip` `2000` cap + pure linear 1D circular KF with causal `latestSampleT -> fuse -> tEnd` ordering, `rLevC` variance scaling, high-G `q_hg` diffusion, Channel A `1.5 Hz zpSVF4` elbow-accel + calibrated Channel B safe-pocket bend-plane + 3 causal guards, alongside `V_SCH25_SCL` + `V2_MIRAGE` block-Schur guards], `0/1/2` x `0/1/2` per-arm independence, and per-arm anchored lying-down arm recovery with independent binary prone/side-lying gating, lazy `5.9289 <= 6.0 MiB` [`6,216,889 B`] total footprint, `0 B/tick` ingest, `0 B/slice` solve).
- **Rigid Spine, Seated/Lying Drift, Straps & Online Mounting:** `0.000000 mm` rigid 3D Cosserat smooth spine IK (`AnalyticalSmoothSpine` `M2c` with single-pass `Constraint.kt` equivalence), joint `4x4` quiet-drift observer (`SeatedLyingDriftEstimator` + `Stage2QuietObserver` with exact integrated `Q_d`, `Delta_theta` separated from HOLD entry error `e_0`, synchronized `5 s` `blk5` peer-sway screening + `15 s` Hann Benesty DTD + stationarity probability, deduplicated directional posture memory + 3D CUSUM changepoint fencing, `k = 1.25` uncertainty-interval clamp, actual-time `40 ms` binning, `BNO085`/wireless `107/125` gap-tolerant `blk5`, `0.20 s` `wySubRmsDps` pure-Y twist guard, `20 s` quiet-gated slow-slouch gate, STFT slow-turn veto, and stateless one-way `boundedTorsoDelta`), `OnlineTrackerPositionEstimator` (anatomical cold priors, full FP64 `R_right` transport, cold-boot unmounted slot masking, and `VA_Decouple` independent spin/poke-guarded chest-to-neck `u_ch` learning), and coupled `OnlineMountingEstimator` (`slots 0..6`, arms excluded, with `calibratedMountingMode` lock/clear lifecycle, stale saved mounting-offset provenance cleanup, and `!hasObs` OME slew unwind).
- **Hardware Normalization, Calibration & Safety Rails:** Unfiltered `Tracker.getPhysicsRotation()` + `StampedLock` seqlocks + independent `lastAccelTickNs` freshness contract (`-80.1%` trimmed `Tracker.kt` diff), heartbeat no-spoof & rate-adaptive `50 Hz` packet age, `HmdRecenterGuard` `90 ms` gravity-aligned `SE(2)` optical-hold filter, `TrackerAccelPolarityMonitor` (`4-op R_z` live + `24/24` `O_24` batch handoff + WP1 repeat-cal survival), `8T` physical foot alignment + per-slot `StayAligned`, `LegTweaks` seated knee guard & lowest-foot floor-jump recovery, `TrackerResetsHandler` sideways `YZX` gimbal-lock fix & supine/UI-reach `armUpY` Fix A, unified `CalibLifecycle` + `UnifiedCalibration*.kt` (`D2a` deep-squat `R4` attenuation + Auto-Mount `k_sta = 1.0`, saturation-gated `ArmCoreset`, `720 deg` torso-travel arm-drift gate, post-proportions frozen-bone `polishMountingWithDyCoherence` bilateral leg-mounting polish & pure-yaw `hmdW` `standLock`, `-Xmx128M`-safe `<= 24k` `IkCaptureBuffer` + `5:00` auto-stop), `IkStatusSnapshotBuilder` outer-shin tibial-bow & `HIP - WAIST` depth display parity, `LiveSwapMonitor`, `SessionShiftDetector`, UI support controls (master SHARK ON/OFF bypass, Reset All Learned State, zero-PII Copy Support Summary), and privacy-first `~200 Hz` `SHARK-HRR-v1` recording.

Stock SlimeVR (`C:\Program Files (x86)\SlimeVR Server\`), `%APPDATA%\dev.slimevr.SlimeVR\vrconfig.yml`, and SolarXR (`ws://localhost:21110`) remain untouched by default; custom UI toggles and learned 3D strap/mounting offsets live in sibling `%APPDATA%\dev.slimevr.SlimeVR\ik_heading_config.yml`.

> **Confirmed Physical Limits & Biomechanics Prior Art ([LESSONS_LEARNED.md](LESSONS_LEARNED.md) | [74-Citation Survey](results/research/KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md)):** Pure-IMU kinematics hit a **hard 3-DOF torso/spine observability wall** - zero instantaneous rotational equality constraints exist across `HIP -> WAIST -> CHEST`, so diagonal torso leans vs. mounting twist, dead-still sitting/lying, and pure vertical-axis turning in place (`w || g`) remain unobservable without an external anchor (HMD neck-pivot/CoM translation or low-observability `HOLD`). SHARK's magnetometer-free kinematic leads build directly on foundational TU Berlin and biomechanics literature by **Seel, Schauer & Raisch (2012/2014)**, **Laidig et al. (2017/2019/2021/2022)**, **Nowka, Kok & Seel (2019)**, **Olsson et al. (2020)**, **Weygers et al. (2021)**, **Muller et al. (2017)**, **Lehmann, Laidig, Deimel & Seel (2020)**, **Ancillao et al. (2021)**, and **McGrath & Stirling (2020/2022)**.

---

## Folder Layout

| Path | Purpose | Size |
|---|---|---:|
| [sessions_highrate/](sessions_highrate/) | Preserved `~200 Hz` `.slimebin` + `.meta.json` + `_resets.jsonl` hardware captures (`64+` captures on disk; `45`-capture curated `14.42-hr` / `8,251,877`-frame continuous regression corpus incl. `#44` `rec_2026-12-16_174741` + `#45` `rec_2026-12-18_083107`) | Local dataset |
| [data/cmu_mocap/](data/cmu_mocap/README.md) | **Permanent retained dataset**: commercial-safe **CMU Graphics Lab Motion Capture Database** in `120 Hz` BVH format (`2,548` skeletal clips across `113` subjects, `~9.87 hr`, Bruce Hahne 2010 `cmuconvert-mb2` via [una-dinosauria/cmu-mocap](https://github.com/una-dinosauria/cmu-mocap), unrestricted research & commercial use) | ~3.01 GiB |
| [etalon/](etalon/README.md) | Golden `14.42-hr` continuous regression suite (`45` curated captures, `8,251,877` frames, `0` drops; re-frozen `baseline_shark_v2.json` & `baseline_shark_v2_eq0.json` on `ref_canonical` `Eq0` at `alpha/v2 @ e21ba3e23` + `ref_v4_4`, `baseline_shark_v2_calib.json`, alongside archived `baseline_shark_v1*.json`, canonical `user_proportions.json`, `timelines/`, `narrations/`, and historical baselines) | ~14 MiB |
| [engineering_review/](engineering_review/REVIEWER_PLAYBOOK.md) | Shared team card ([AGENT_BRIEF.md](engineering_review/AGENT_BRIEF.md), Regression-vs-Unmasking rule), permanent 5-lens IK audit checklist ([CHECKLIST.md](engineering_review/CHECKLIST.md)), Builder -> fresh `Model: "pro"` Reviewer playbook ([REVIEWER_PLAYBOOK.md](engineering_review/REVIEWER_PLAYBOOK.md)), & [SIGNAL_DEBUG_PROTOCOL.md](engineering_review/SIGNAL_DEBUG_PROTOCOL.md) | ~38 KB |
| [tools/](tools/) | Java-only Replay Viewer (`shark_replay_viewer.{py,html}`), Java replay runners (`EtalonReplayRunner.java` with `--shark-off` & `--calib-windows`, `RefSeededReplayRunner.java` with canonical `ref_v4_4` proportions & `--shark-off`), offline `ref_v4_4` ground-truth solver (`offline_pose_reconstructor.py` + `arm_hmm_v4_4.py`), continuous `45/45` Normal + `Eq0` gates, CMU SIL, `run_suite.py`, `check_architecture.py`, all `tools/` tests (`112/112` PASS across `tools/tests/` & `tools/test_*.py`), dashboards, and portable packaging | ~4 MiB |
| [results/](results/) | Dark-theme `1800x1050` verification dashboards (`viz_*.png`), permanent [results/research/](results/research/) audits & verdicts and [results/gyroscopic_bias_observer_research/](results/gyroscopic_bias_observer_research/Gemini/README.md) dual-team archive, [results/friend_guide/](results/friend_guide/DISCORD_FIRST_TIME_GUIDE.md), showcase GIFs & plots | ~41 MiB |
| `backups/` | Gitignored local backups (`analytical_smooth_spine_1d_sig28/`, `rigid_pip_9imu_v3/`, `vrconfig_backup_*.yml`, preserved staging backups) | Local only |
| `processing_cache/` | Gitignored local rebuildable caches: `viewer_cache/` (Replay Viewer bins, avatar, annotations, tags), `ref_cache/` (active `ref_v4_4` `.ref.npz`), and `electron_linux_cache/` | Local only |
| [references/](references/REFERENCES.md) | Categorized attribution index covering open-source projects, datasets, algorithm/physics foundations, OS scheduling/runtime references, biomechanics literature, and surveyed papers ([REFERENCES.md](references/REFERENCES.md)) | ~158 KB |
| [CODE_MAP.md](CODE_MAP.md) | Automated symbol & line-number anchor map across `SlimeVR-Server alpha/v2` (`55` `ik/*.kt`, Desktop, Android, GUI, `86` JUnit suites: `83` `:server:core` + `3` `:server:desktop`) and `SHARK` (`tools/`, `tools/tests/`, `engineering_review/`, `results/research/`) verified via `check_architecture.py --check-codemap` (`494/494` fresh) | - |
| [DEVELOPMENT_STORY.md](DEVELOPMENT_STORY.md) | Plain-English chronological history from `v21.1.0` through `alpha/v1`, `ref_v4_3`, and the clean-room single-engine `alpha/v2` Java-only cutover | - |
| [LESSONS_LEARNED.md](LESSONS_LEARNED.md) | Physical limits, experiments, failure diagnoses and engineering lessons from replay and live tracking | - |
| [progress.md](progress.md) | Chronological project log and verification results | - |

---

## 1. Launch Custom `SlimeVR-Server` (`alpha/v2`)

The active live server is `SlimeVR-Server alpha/v2 @ e21ba3e23` (`dist\slimevr.jar` = `26,537,409` B / `25.31 MiB`, SHA-256 `12fed36057891b609223c14cd71edcef8b3638b3c678f30ff9b5435d2cebfdd8`). See [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md), [AUTOMOUNT_R5_ZPSVF4_AND_SPINE_COPL_FIX_20261214.md](results/research/AUTOMOUNT_R5_ZPSVF4_AND_SPINE_COPL_FIX_20261214.md), and [DISCORD_FIRST_TIME_GUIDE.md](results/friend_guide/DISCORD_FIRST_TIME_GUIDE.md):

1. Close any running stock SlimeVR Server (port `21110` must be free).
2. Run the custom launcher (native local Electron GUI + custom `dist\slimevr.jar`):
   ```bat
   "E:\Development\SlimeVR\SlimeVR-Server\Run_Custom_SlimeVR.cmd"
   ```
   Optional stock-GUI fallback (sideband status/toggle API still served at `http://127.0.0.1:21111/`):
   ```bat
   "E:\Development\SlimeVR\SlimeVR-Server\Run_Custom_SlimeVR.cmd" --stock-gui
   ```
   Or build/share zero-trace Windows ZIP and/or Linux `x64` tar.gz portable packages (isolating Electron + Java via `portable.mjs` and `--user-data-dir`, routing recordings via `SLIMEVR_RECORDER_DIR` into `<unpacked_portable_folder>\recordings\`, and leaving host `%APPDATA%` untouched):
   ```powershell
   # Build zero-trace Windows ZIP and/or Linux x64 tar.gz portable packages
   C:\Users\manok\anaconda3\python.exe tools\build_portable_zip.py --target all

   # Mirror unified codebase + datasets to DGX Spark (/home/nikki/Inverse Kinematic Heading Recovery/)
   C:\Users\manok\anaconda3\python.exe tools\sync_to_spark.py --full --status
   ```
3. Recommended SlimeVR setting: keep **`Filtering = OFF` (`none / 0%`)** (fresh-install `FiltersConfig` default, never overwriting existing `vrconfig.yml`) so tracker orientations and `linear_accel` stay `0.00 ms` phase-locked without prediction overshoot (the UI alerts automatically in `Sidebar` `PreviewAlerts` if tracker filtering is enabled). Master SHARK ON/OFF bypass, Reset All Learned State, and zero-PII Copy Support Summary are available in Smart Tracking Settings.

---

## 2. Record `~200 Hz` `.slimebin` Sessions (`SHARK-HRR-v1`, Privacy-First)

`HighRateRecorder` writes zero-GC privacy-sanitized `SLIMEHR1` / `SHARK-HRR-v1` captures into `SLIMEVR_RECORDER_DIR` / `sessions_highrate\` / `<vrconfig_dir>/recordings`:
- **From the SlimeVR UI:** Click the **`[200Hz]`** pill on the Home `SmartTrackingBar`, or start any calibration (Proportions, Continuous Auto-Mount, First-Time Setup), which automatically runs a dual-sink `autocalib_*` recording capped at `5:00` (`300 s`) and displays a green save banner on pass or fail.
- **From Windows scripts (no restart needed):**
  - Start: `E:\Development\SlimeVR\SlimeVR-Server\Start_HighRate_Record.cmd`
  - Stop: `E:\Development\SlimeVR\SlimeVR-Server\Stop_HighRate_Record.cmd`

Each capture saves `rec_YYYY-MM-DD_HHMMSS.slimebin` (or `autocalib_<proportions|mounting|setup>_*.slimebin`, `32 B` header + `776 B/frame`), privacy-sanitized `.meta.json` (zero PII/HWIDs: strict allowlists for `osFamily`/`deviceModel`/`connectionClass`/`boardClass`/semver `firmwareVersion` and local salted SHA-256 `T1..Tn` tracker IDs), and allowlisted `_resets.jsonl`.

---

## 3. Verification Gates (`alpha/v2` Java-Only), `etalon/` Replay & CMU Suites

Use `tools/run_suite.py`, `tools/check_architecture.py`, `tools/run_ref_spike_gate.py`, `tools/run_cmu_sil_check.py`, `tools/check_user_proportions.py`, and `tools/EtalonReplayRunner.java --calib-eval` to verify `SlimeVR-Server alpha/v2 @ e21ba3e23` (`dist\slimevr.jar`, SHA-256 `12fed360...fdd8`) against the `45`-capture (`14.42 hr`, `8,251,877` frames, incl. `#44` `rec_2026-12-16_174741` + `#45` `rec_2026-12-18_083107`, `ref_v4_4`, `ref_algo_hash = 03ee2324bf19`) baselines (`etalon/baseline_shark_v2.json`, `etalon/baseline_shark_v2_eq0.json` on `ref_canonical` `Eq0`, and `etalon/baseline_shark_v2_calib.json`; archived `etalon/baseline_shark_v1*.json` preserved alongside):

```powershell
# Standard SHARK test suite runner (fast / full / release; tools/ pytest + Gradle)
C:\Users\manok\anaconda3\python.exe tools\run_suite.py --tier fast
C:\Users\manok\anaconda3\python.exe tools\run_suite.py --tier full --host auto

# Fast <2 s architecture, C2 method-size, Ref$, API 26, and CODE_MAP.md check
C:\Users\manok\anaconda3\python.exe tools\check_architecture.py --check-codemap

# Permanent 45/45 (14.42 hr) continuous Normal + Eq0 diff gate (--engine java default)
C:\Users\manok\anaconda3\python.exe tools\run_ref_spike_gate.py --all --layout 9 --engine java --mode both --max-speed --diff-baseline etalon\baseline_shark_v2.json

# Permanent 120 Hz CMU MoCap Software-in-the-Loop (SIL) regression gate (27 clips <= 30 rad/s)
C:\Users\manok\anaconda3\python.exe tools\run_cmu_sil_check.py --full --max-speed

# Canonical per-user proportions verification (EtalonReplayRunner --calib-windows)
C:\Users\manok\anaconda3\python.exe tools\check_user_proportions.py --verify

# Fast 4-session flagship smoke replay or full Etalon replay
C:\Users\manok\anaconda3\python.exe tools\run_etalon_check.py --quick
C:\Users\manok\anaconda3\python.exe tools\run_etalon_check.py --all --layout both --max-speed

# Single-capture live-vs-reference comparison & dashboards
C:\Users\manok\anaconda3\python.exe tools\compare_live_vs_reference.py sessions_highrate\rec_2026-11-30_023041.slimebin --layout 9 --engine java
C:\Users\manok\anaconda3\python.exe tools\render_verification_dashboard.py --out-dir results
```

### Verified `alpha/v2` Scorecard (`SlimeVR-Server @ e21ba3e23`, `ref_v4_4`)

- **Server Build, JUnit & Architecture:** `55` `ik/*.kt` (`50,833` LOC; `10` files `+1,397 / -111` across Track 1 visualizer parity, Track 2 calibration hip-leg parity, and Track 3 OME calibrated lock & unwind); `dist\slimevr.jar` = `26,537,409` B (`25.31 MiB`, SHA-256 `12fed36057891b609223c14cd71edcef8b3638b3c678f30ff9b5435d2cebfdd8`, Win == Spark bit-identical); **`86` JUnit suites** (`83` `:server:core` [`82` non-soak `1,108` + `1` standalone soak `3` = `1,111`] + `3` `:server:desktop` [`15`]; **`1,126/1,126` PASS**, `0` fail/err/skip, `spotlessCheck` PASS); `check_architecture.py --check-codemap` PASS (`256/256` classes, max `2,869 B < 7,000 B`, `Ref$ = 0`, `API 26 = 0`, `CODE_MAP.md 494/494` fresh).
- **50k Tick Soak & BgRef Footprint:** **`12.260 / 14.655 us/tick`** standalone Tier-2 50k soak (`0 B/tick`, `0.000000 mm` max bone stretch, `0.01 / 0.00 MB` heap delta); `BackgroundReferenceEstimator` lazy footprint **`5.9289 <= 6.0 MiB`** (`6,216,889 B`, `0 B` disabled or `< 6T`, `0 B/tick` ingest, `0 B/slice` solve).
- **`45/45` Continuous Normal + `Eq0` Gate (`ref_v4_4`, `ref_algo_hash = 03ee2324bf19`, `8,251,877` frames / `14.42 hr`, incl. `#44` `rec_2026-12-16_174741` + `#45` `rec_2026-12-18_083107`; `43/43` common apples-to-apples vs `cc095cd68`; re-frozen `baseline_shark_v2*.json` on `e21ba3e23` + `ref_canonical` `Eq0`):**
  - Re-frozen `etalon/baseline_shark_v2.json` (Normal, `mode = "all_sessions"`): `45`-cap overall mean MAE **`6.2294 deg`** across `376` scored slots (body `0..6` **`6.1114 deg`** across `308` slots; arm `7..8` **`6.7637 deg`** across `68` slots; Mount MAE **`4.1838 deg`** across `264` slots; `470/416/359` clean excursions); `43`-cap parity vs `cc095cd68`: All `6.3958 -> 6.3952 deg` (`-0.0006`), Body `6.2481 -> 6.2473` (`-0.0008`), Arm `7.0745 -> 7.0745`, Mount `4.2617 -> 4.2596`, `0W/0L`, `1 IMP / 386 UNCH / 0 REG`, `dur10 -28.7 s`; `0` NaN, `0` lockups, `0` IK flips, `maxLiveStretch = 0.000520 mm`, `maxRefStretch = 0.000000 mm`; file `3,804,659` B, SHA-256 `5bc8f227...bcf3` (Win == Spark), self-diff `371/371` KPIs + `405/405` slots `UNCHANGED` (`0/13,705` rec KPI cells changed, `max_abs_delta = 0.0`).
  - Re-frozen `etalon/baseline_shark_v2_eq0.json` (`Eq0`, `mode = "all_sessions_eq0"`, `eq0_seed_proportions = "ref_canonical"`): `45`-cap overall mean MAE **`1.8988 deg`** across `376` scored slots (body `0..6` **`1.5362 deg`** across `308` slots; arm `7..8` **`3.5412 deg`** across `68` slots; Mount MAE **`1.3386 deg`** across `264` slots; `157/131/102` clean excursions); `43`-cap parity vs `cc095cd68`: All `1.9375 -> 1.9352 deg` (`-0.0022`), Body `1.5550 -> 1.5545` (`-0.0004`), Arm `3.6946 -> 3.6841` (`-0.0105`), `0W/0L >= 1.0 deg`, `2W/0L >= 0.5 deg`, Mount MAE **`1.9517 -> 1.3741 deg` (`-29.6%`, `43W/4L`)**, `kpi7_unobs_mount_pull_max_deg` `13.384 -> 9.132`, `kpi11_unexplained_causal_yaw` `672 -> 510` (`-24.1%`); `0` NaN, `0` lockups, `0` new flips (`095645` unchanged `28` flips, `0` across all other `44/45`), `maxLiveStretch = 0.000454 mm`, `maxRefStretch = 0.000000 mm`; file `3,563,313` B, SHA-256 `c865c524...23b9` (Win == Spark), self-diff `383/383` KPIs + `405/405` slots `UNCHANGED` (`0/13,932` rec KPI cells changed, `max_abs_delta = 0.0`).
  - Captures `#44` & `#45`: `#44` (`rec_2026-12-16_174741`, `3,291.1 s` / `535,307` frames reset-free wear) has `0` NaN, `0` lockups, `0` flips, `0` clean `> 10 deg` excursions (Normal MAE `1.4499 deg` / `Eq0` `1.3191 deg`, `0.000343` / `0.000372 mm` stretch); `#45` (`rec_2026-12-18_083107`, `363.7 s` / `59,113` frames post-calib wear) has `0` NaN, `0` lockups, `0` flips (Normal MAE `4.4134 deg` / `Eq0` `1.0291 deg` with `0` `Eq0` clean excursions, `0.000278` / `0.000271 mm` stretch).
- **Batch Calibration & `-Xmx128M` (`--calib-eval --heap-ballast-check`, re-frozen `etalon/baseline_shark_v2_calib.json`, `48,518` B, SHA-256 `f7d18069...2e05`, Win == Spark):** **`21/21`** real bit-exact (`cv_prop_mean = 3.734%`, `upper_arm_cv = 1.179%`, `eye_height_cv = 0.849%`), **`15/15`** synthetic statures (`max_foot_closure = 0.583 cm`, `synth_cases[9..14].mounting_applied: 5 -> 8`), **`5/5`** `mount_arms` bit-exact, `073402` `HP-avgL` `+6.59 -> +2.57 deg` (`-61%`), and `-Xmx128M` ballast **`1.08 < 6.0 MB`**.
- **Other Gates:** **`27/27`** `120 Hz` CMU SIL PASS (`100.00%`, `0.000 mm` stretch), `check_user_proportions.py --verify` PASS (`12/12`, `etalon/user_proportions.json` SHA-256 `F811ACB5...1960` untouched), `tools/timeline_labels.py --validate` PASS (incl. promoted `073402`, `074619`, `075400`, `083107` timelines & `083107` narration), and pure-`tools/` Python test suite **`112/112` PASS** (`tools/run_suite.py --tier full --python-only`, `tools/tests/` + `tools/test_*.py`, pure ASCII).

---

## 4. Python Environment and Replay Viewer (Java-Only `alpha/v2`)

SHARK `alpha/v2` retired the `v1` `shark_py/` Python engine mirror and requires **zero `shark_py` or `numba`**. All live/replay physics execute directly against the real Kotlin `dist/slimevr.jar` via JDK 17 (`EtalonReplayRunner.java` and `RefSeededReplayRunner.java`), while standard Python (`3.11+`, base Anaconda `C:\Users\manok\anaconda3\python.exe` on Windows or `.venv` on DGX Spark) powers the Replay Viewer, offline `ref_v4_4` ground truth, and continuous evaluation tools:

```powershell
# Optional clean Python environment for SHARK tools/ (no shark_py or numba needed)
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r tools\requirements.txt
```

Launch `tools\Launch_SHARK_Replay_Viewer.cmd` to inspect any recording in 3D/2D. The launcher picks base Anaconda (or active Conda / system Python), auto-detects JDK 17 (`JAVA_HOME`), pins `OMP/OPENBLAS/MKL/TORCH_NUM_THREADS=1`, and runs the Kotlin `alpha/v2` engine by default alongside:
- **Pure Java Stock Overlay (`--shark-off`):** Runs stock SlimeVR forward kinematics directly in `EtalonReplayRunner` / `RefSeededReplayRunner` for apples-to-apples comparison without Python engine code.
- **Reference-Seeded Equalize (`RefSeededReplayRunner.java`):** Seeds live tracking from the offline `ref_v4_4` pose at any chosen timestamp `t_0` to inspect clean post-seed divergence and convergence.
- **Reference Inspector, Calibration Inspector, Tag Filters & Segment Jumps:** Inspects full-3D `ref_v4_4` attachment curves, Pass 1 vs Pass 2 residuals, anonymized timeline labels, and calibration diagnostics.

Standalone comparison and corpus gate CLIs (`compare_live_vs_reference.py`, `run_ref_spike_gate.py`, `run_etalon_check.py`) default to Java (`--engine java`) and require JDK 17 plus [tools/requirements.txt](tools/requirements.txt), while `run_cmu_sil_check.py` runs the self-contained `120 Hz` CMU MoCap SIL gate (`27/27` clips, `100.00%`, `0.000 mm` stretch) directly in Python (`--target raw` default since `K9` is retired).

## 5. Governance, Dashboards, Reports & Next Queued Upgrades

- **Engineering Governance ([engineering_review/](engineering_review/REVIEWER_PLAYBOOK.md)):** [AGENT_BRIEF.md](engineering_review/AGENT_BRIEF.md) (shared team brief & Regression-vs-Unmasking rule), [CHECKLIST.md](engineering_review/CHECKLIST.md) (5-lens audit checklist), & [REVIEWER_PLAYBOOK.md](engineering_review/REVIEWER_PLAYBOOK.md) (Builder -> fresh `Model: "pro"` Reviewer protocol, `< 4 min` final hunk re-review, SHA-256 JAR verification).
- **System Architecture & Interactive Explorer ([system_architecture/README.md](system_architecture/README.md)):** Code-verified `alpha/v2` design chapters (`01..06`), plain-English [HUMAN_PHYSICS_GUIDE.md](system_architecture/HUMAN_PHYSICS_GUIDE.md), and offline 11-module animated [explorer/index.html](system_architecture/explorer/index.html) driven by real recorded telemetry.
- **Dark-Theme Verification Dashboards (`results/`, rendered by [tools/render_verification_dashboard.py](tools/render_verification_dashboard.py)):**
  - [viz_track1_seated_drift.png](results/viz_track1_seated_drift.png) - Track 1 live `232252` trace + `26`-scenario suite
  - [viz_bugs_and_latency.png](results/viz_bugs_and_latency.png) - `200 Hz` latency collapse (`68.5 -> 0.16 ms`) + live VR catches + `234953` stall
  - [viz_track2_onboarding_shift.png](results/viz_track2_onboarding_shift.png) - `SessionShiftDetector` convergence limit + Track 2 scorecard
  - [viz_corpus_spike_gate.png](results/viz_corpus_spike_gate.png) - Continuous live-vs-reference spike gate comparison
- **Permanent `results/research/` & `results/gyroscopic_bias_observer_research/` Archive:**
  - [Upper-arm heading physics and the controller-as-forearm-IMU story (2026-12-17 - 2026-12-18)](results/research/UPPER_ARM_PHYSICS_AND_FOREARM_IMU_STORY_20261217.md) - First-principles walkthrough from calibrated arm starvation and 3D matched-filter geometry to the 6-DoF controller as a zero-drift forearm IMU across the rigid elbow (`1.5 Hz zpSVF4` wrist-compliance fix, `~65%` axial skin lag + calibrated neutral safe pocket, 3 causal guards, 4 `ref_v4_3` biases), culminating in offline `ref_v4_4` (`SHARK @ 7f35757`, `-80%` arm error) and Live Server Arm v2 (`SlimeVR-Server @ 33dd4330c` / `SHARK @ 13620d2`, `-51.9%` Normal / `-42.5%` Eq0 arm MAE across `43/43` at `0.000000 deg` body invariance).
  - [Heading evidence and seated drift (2026-12-16)](results/research/HEADING_EVIDENCE_AND_SEATED_DRIFT_20261216.md) - Why a hip correction stopped mid-turn, what changed in `alpha/v2`, and what a long sit can tell us about drift.
  - [results/gyroscopic_bias_observer_research/Gemini/README.md](results/gyroscopic_bias_observer_research/Gemini/README.md) & sibling [results/gyroscopic_bias_observer_research/ChatGPT/README.md](results/gyroscopic_bias_observer_research/ChatGPT/README.md) - Dual-team `2026-12-14 -> 2026-12-16` Gyroscopic Bias Observer, Chest-to-Neck (`u_ch`), Silent Observer, Immediate-Improvements (`A1..A4`), Neural Drift Observer, and Unified Motion-Stillness research archive (`SlimeVR-Server @ bf8715616 -> c9c2a4aef`, `ref_v4_3`): documents shipped `VA_Decouple` (`c022b153c`) and `A2 + A3` (`c9c2a4aef`, `0.000000 deg` `43/43` parity) alongside Track A1 `NO-GO`, the Silent Observer `NO-GO` & `76-93.5%` static high-drift proof (`05`), the **neural drift observer campaign & postponement (`07_NEURAL_DRIFT_OBSERVER_RESEARCH_20261215.md`: standalone regressors `POSTPONED / NO-GO` for shipping after 9 verified failure modes; narrow `q08`-class "FPGA-style" trust judge parked)**, and the **Dec 15-16 motion-stillness convergence, independent forensic audit (`93.9%` `useCalDebias` mismatch in sidecar `Angle + rate`, shipping `DB_FLOOR_DPM = 0.60` / `WAIST` `nodeGain` / `fastTarget` choke points, `Equalize @ t=0` microscope), and isolated 4-file Iteration-1 Kotlin `alpha/v2` prototype (`08_UNIFIED_MOTION_STILLNESS_DRIFT_AND_AUDIT_20261216.md`: `V3_Motion_ProtMed` strictly better with `0` s `>= 2.0 deg` worse; Iteration-2 diffusive-vs-ballistic protection wall & `V1` split queued; production `c9c2a4aef` untouched)**.
  - [SEATED_LYING_DRIFT_BGREF_AND_CROSS_DISCIPLINARY_STUDY_20261214.md](results/research/SEATED_LYING_DRIFT_BGREF_AND_CROSS_DISCIPLINARY_STUDY_20261214.md) - Unified 3-wave seated/lying drift, `BackgroundReferenceEstimator` (`BgRef`), and cross-disciplinary observability study (`147` live-verified citations across biomechanics, biomedical signal separation, geodesy/GNSS/atomic clocks/radar CRLB, and multi-IMU/spacecraft arrays, with `2026-12-14` independent audit errata & addendum; `v21.1.4-shark-alpha-v2` / `9fe70225f` + `ref_v4_3` + multi-user `ICM-45686`/`BNO085`): documents proven `GO` upgrades (`10 s` overlapping Hann + `30-60 s` consensus `CHEST 3.84 -> 0.40 dpm` [`n=5/9`] / `0.21-0.32 dpm` [`n=3/9`], `BNO085` `0.0%` admission bugfix + `wyRms` cancellation guard, `30-35 s` LOO body-chair parity veto `-43.4%` torso RMSE with 2-peer midpoint & `min_blocks >= 4` fixes, unequal-spacing Hadamard `sigma_H^2` + `15-30 s` slouch gate + `fenceLockedOut` fix, supine `projectedYaw() -> NaN` fix via 3D chest-relative gaze, `CHEST`-only `2 s` sit-to-stand lunge + yaw-invariant vertical `A_y - C_y = K_y u` chest-neck lever, chest-anchored lying arms + independent pressed-side/prone gate, and future `BMM350` differential mag hold) alongside permanently closed `NO-GO` physical walls (1D 10-min trend, retroactive undo on current HW, sub-breath `1/sqrt(N)` turntable gate, global 9-tracker sitting LS, single-channel `EMD`/`VMD`/`SSA`/`ICA`, 6-DoF controller-pair chair-turn veto, and `200 Hz` vs `< 0.5 Hz` biological clutter CRLB).
  - [AUTOMOUNT_R5_ZPSVF4_AND_SPINE_COPL_FIX_20261214.md](results/research/AUTOMOUNT_R5_ZPSVF4_AND_SPINE_COPL_FIX_20261214.md) - `v21.1.4-shark-alpha-v2` (`SlimeVR-Server origin/alpha/v2 @ 9fe70225f`, JAR `4a349289...3f8a7`) paired `040657`/`040823` post-Auto-Mount side-offset forensics (`13/13` earlier Auto-Mount audit, live SHARK walking recovery proof) and two-band linear `R5` physics separation (`3.5 Hz zpSVF4` mounting + `2x 4.2 Hz` linear `zpButter2` `f^-6` strap polish, Stage 0B `O_24` `edgePad` re-filter, role-swap parity, honest single-cutoff & `PR_SPINE_COPL` falsifications, `040823_WALK` MAE `4.76 -> 2.20 deg`, `040657_FULL` `1.45 -> 1.37 deg` / `R_TH` femur sum `40.57 -> 41.88 cm`, `ALL_13` `3.69 -> 3.66`, `988/988` Tier 3 JUnit, `76/76` Chaos `A3_03=0.0233 deg`, `12.172 / 13.711 us/tick` soak, `42/42` Spark Normal + `Eq0` `0.000000` bit-exact, `21/21` / `15/15` / `5/5` / `1.00 MB` `-Xmx128M`, `pro` `APPROVE 0/0/0`).
  - [PHASE2B_UNIFIED_CALIB_REBUILD_AND_CHAOS_20261213.md](results/research/PHASE2B_UNIFIED_CALIB_REBUILD_AND_CHAOS_20261213.md) - `v21.1.3-shark-alpha-v2` (`SlimeVR-Server origin/alpha/v2 @ db4a69d1a`, JAR `94d89ffb...c190`) Phase 2B clean-room modular `UnifiedCalibration` rebuild (`6` monoliths -> `10` acyclic `Calib*.kt` bricks + thin `UnifiedCalibrationSolver.kt`, max bytecode `4,044 -> 2,383 B`, `Ref$*` `1 -> 0`, `-11..15 MiB` peak heap, `-16.9%` faster `--calib-eval`) and chaos hardening (6 Phase 2A bugs + 2 bonus latent fixes, `76/76` `UnifiedCalibrationChaosAndAllFlipTest`, `984/984` clean Tier 3 JUnit, `12.483 / 13.830 us/tick` soak, `42/42` Spark Normal + `Eq0` `0.000000` bit-exact, `pro` `APPROVE 0/0/0`).
  - [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) - `v21.1.2-shark-alpha-v2` (`SlimeVR-Server origin/alpha/v2 @ ebd6b198b`, JAR `189a55f3...5ae0`) clean-room single-engine Kotlin `alpha/v2` online architecture (`48` `ik/*.kt` = `43,115 L`, `-40.7%` vs `v1`, `TinyOri`/`K9`/legacy retired, `BodyHeading`, `Svf4FastObserver`, `HeadingActuator`, `BackgroundReferenceEstimator <= 6.0 MiB`, `LiveSwapMonitor`, `CalibLifecycle`, `UnifiedCalibration*.kt` kept separate for Phase 2), proven audit & physics fixes (per-hand/shoulder generations, `134932` pause-clock baseline protection `10.37 -> 9.24 deg`, `SeatedDrift` `40 ms` hitch/clock/arm-cutoff fixes, `-80.1%` `Tracker.kt` Architectural Root-Cause Placement trim, `V3` `blendBody`-decoupled torso loop, folded `v21.1.2` `WP1`/`Fix A`/`Fixes B/C/D2a`), 7 discarded `NO-GO` alternatives, full release scorecard (`979/979` JUnit, `5/5` brick, `5.95 <= 6.0 MiB`, `12.47/13.92 us/tick` soak, `41/41` Normal `8.6006 -> 7.0879 deg` `73W/5L`, `Eq0` `2.3534 -> 2.1651 deg` `6W/5L`, `pro` `APPROVE 0/0/0`), and remaining `5/5` physical boundaries.
  - [ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md](results/research/ELBOW_AUTOMOUNT_LYING_RESET_AND_POLARITY_20261213.md) - `v21.1.2-shark-alpha-v1` (`496bcd9ca` / `722fc69`) supine lying (`100657`), Auto-Mount elbow (`051622`/`073346`/`091304`), and WP1 polarity-hardening (`134508`) report: Fix A signed `armUpY` `smoothstep(0.50, 0.85)` lying/UI-reach `resetYaw()` (`L_UA -23.74 -> +5.01 deg`), Fix B saturation-gated stratified `ArmCoreset` + capped `reqBent` (`073346 armsSolved = True`), Fix C `720 deg` torso-travel `< 60 s` arm-drift gate, Fix D `D0..D3b` -> `D2a` winner (`upper_arm` CV `-49.1%` `2.089 -> 1.063%`, `cv_prop_mean 3.741 -> 3.645%`), and WP1 affirmative-identity polarity survival / reflection rebind / `hwGen` / master bypass (`41/41` Java-vs-Java `0` reg, Pro `APPROVE 0/0/0`).
  - [HUMERAL_STA_AND_CLAVICLE_RISE_BRIEF_20261213.md](results/research/HUMERAL_STA_AND_CLAVICLE_RISE_BRIEF_20261213.md) - Humeral soft-tissue artifact & scapulohumeral clavicle-rise brief: raw `k_sta = 0.73..0.81` (`051622`/`073346`/`091304`) vs batch `ARM_KSTA_LB = 0.91` / live `1.0`, two stacked elevation layers (`+3..+7.9 cm` GHJC rise + proximal deltoid lag), 10 live-verified citations (`Ludewig`, `Hamming`, `Cutti`, `Blache`, `Cereatti`, `Klopcar`, `Hoglund`, `Bouvier`, `Zabat`), `O(delta_theta^2)` straight-arm blindness vs bent-elbow opposing-sweep observability, exact `90 deg` T-pose collinearity nullspace, `NO-GO` on permanent cross-day multi-knot LUTs (`2.5-2.7x` Day-2 placement overshoot), and safe phased downstream path.
  - [CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md](results/research/CALIB_AND_MOUNTING_ANTI_FLIP_20261213.md) - `user1` `134508` `Rz180` calibration/mounting anti-flip forensics & all-direction fixes (`SlimeVR-Server v21.1.1-shark-alpha-v1 @ a6f63a489`, `SHARK @ 29171b5`): falsified Stage-0B discard hypothesis, verified `R_TH` Squat #1 slip, compensated-strap export (`quarantinedForSolver`), live `O_24` `0..23` polarity handoff & verified `IkMath <-> IkDefaults` `24/24` bijection, raw `getRawAcceleration()` calibrator ingest, `-O_24` (`det = -1`) reflection quarantine, `6T` `+-PI` yaw-wrap fix, `TrackerResetsHandler` `EulerOrder.YZX` sideways gimbal-lock fix (`90.0 -> < 0.05 deg`), inward `-Z` PCB 3D preview + `6T` `E8` / thigh `E4/E5` coverage, GUI antipodal `similarQuaternions(q, -q)`, verified scorecards, and honest inward-`-Z` inner-ankle tibial-bow limit.
  - [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) - Dec 8-9 five-workstream `shark_py/` physics overhaul & `023041` full-session audit: capture/harness blind-spot closure & cross-machine `.ref.npz` lookup (`tools/ref_cache_lookup.py`), continuous timer-free chest observability & arm physics (`0 B` net `_Arena` growth, `085001` exact zero), Auto-Mount arm-drift + cross-day strap persistence (`0/160` cold-boot wipes, `3.5-sigma` Rao-score check, `18.5 s` choreography), `023041` 65-episode audit (`-24.4%` 9-slot MAE, leg `TinyOri` hold & `om_yaw_comp` parity) + parallel Viewer Equalize, Spark `31/31` scan, and `NO-GO` ledger.
  - [NUMBA_BUILD_AND_SEAMS_OPTIMIZATION_20261208.md](results/research/NUMBA_BUILD_AND_SEAMS_OPTIMIZATION_20261208.md) - Compiled `shark_py/` Numba `0.65.1` build & seams overhaul (`e606b6b` / `58086a2`): transitive AST cache locator, `Literal[int]` specialization collapse, 6-subsystem pinned `@cfunc` `SeamRuntime` ABI, `_dispatch_reset` / readonly-memmap pre-warming, `-45.1%` cache size (`152.90 MiB`), `1.33 s` relocated copy reuse, `0` post-build compiles, and `3/3` SHA-256 byte-identical parity.
  - [AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md](results/research/AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md) - Dec 7-8 forensics, Auto-Mount OTPE reuse, & arm Schur guard (`4e1bea8`, `682905d` / `34f611d6b`, `c6c33f1` / `3a108e326`): 3-screenshot forensics (Event A/B/C), 33-clip crossing-point & Viewer Stock/Tau EMA preview + honest Step 2/3 NO-GO verdicts, Track A 4-cause Auto-Mount bone-center fix & `R_right` strap transport, `023041` Chest `+5 deg` head-roll `ref_v4_1` diagnosis, and Track 2 cold-Ch1 dimensionless 2D Fisher Schur arm guard (`V_SCH25_SCL`, `0/33` Etalon regressions + `085001` exact zero).
  - [Server port and Spark validation](results/research/OPTICAL_ARM_SERVER_PORT_20261205.md) compares the live JVM implementation with Python on 28 ordinary recordings, the original elbow pull and six signed drift controls.
  - [LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md](results/research/LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md) - Phase 35 live per-arm 6-DoF VR controller circular-HMM heading recovery (`2e5b10da0` + `ref_v3_1`): `023041` Equalize W1/W2 & `004611` 6.1-min freeze forensics, Pythagorean 3D grip-to-palm invariance proof (`0.64/0.26 mm` RMS -> `NO-GO` on wrist-twist cal), 8-layer `G1..G8` + unobserved-`CHEST` guard stack, `0/1/2`x`0/1/2` per-arm independence, `bgLiveDiag[7,8]=0` bumpless conservation handoff, HotSpot `< 8,000 B` `stepPacked` split, and `28/28` Spark validation (`63 IMPROVED / 0` genuine physical regressions, `r_lock_yaw 32.61 -> 42.83%`, `target_zero_bleed -92.8%`).
  - [SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md](results/research/SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md) - Phase 32 server runtime, flat-load & internal `IkMath` optimization report (`5705f9bab`): OSS library vs internal `IkMath` trade-off (`0` new deps), plain-English throttling/flat-load mechanics, full before/after benchmarks (`-25.8..-30.6%` real pose CPU, `-99.2%` 1 Hz allocs, `-99.9%` `LiveSwapMonitor` allocs, `-58.9..-66.5%` BgRef CPU eliminating `102.1%` overrun -> `40.66%` stride, `-70.7%` lying FTZ), independent `pro` PR review, and `28/28` Spark parity (`6 IMPROVED / 378 UNCHANGED / 0 REGRESSED`).
  - [SIMULATION_PIPELINE_SPEEDUP_20261201.md](results/research/SIMULATION_PIPELINE_SPEEDUP_20261201.md) - Phase 31B Wave 1+2 pure-`SHARK/tools/` simulation & checkup speedup audit (`28/28` Spark `393.68 -> 186.27 s` [`2.11x`], `230708` `3.42x`, `384/384 UNCHANGED` exact parity, `sync_to_spark` `< 1 s`).
  - [BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md](results/research/BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md) - Phase 31 `50 Hz / 5-min / 5-15 s-lag` **Background Reference Estimator** (`3708b56ab`): architecture, `6.4983 MiB` lazy arena / `0 B` allocs / `0.383 ms` cooperative pacing, Round 1 -> Round 3 closed-loop wiring fixes, `PR-1..PR-5` hardening, and full `28/28` (`10.5545 hr`) Spark 11-KPI validation (`96 IMPROVED / 0` genuine physical regressions).
  - [TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md](results/research/TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md) - VR harness treadmill (`<= 30 cm` vs `<= 10 cm` pelvis-bridge starvation, stock `Skating Correction` pinning up to `49.97 cm`), pole dance, and elevated VR swing physics & replay research (`f0112dd44`).
  - [KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md](results/research/KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md) - `74`-citation magnetometer-free biomechanics survey & `065729` knee-hinge mounting proof: documents the confirmed **3-DOF torso/spine observability wall**, upright `20-50 deg` twist-gated knee-hinge mounting, and prior-art attribution to **Seel, Laidig, Nowka, Olsson, Weygers, Muller, Lehmann, Ancillao, and McGrath & Stirling** (summarized in [LESSONS_LEARNED.md](LESSONS_LEARNED.md)).
  - [STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md](results/research/STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md) - Honest `NO-GO` verdict for monolithic `5x5` ESKF, continuous post-GREEN `u_hat` adaptation, & isolated Stage 3B tweaks (live Spark addendum + reusable `0 B`-alloc `6x6` cyclic Jacobi kernel).
  - [PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md](results/research/PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md) - Proportions v2 `1dc83fb63` Jacobian SVD nullspace proof, `27`-capture Guardian floor forensics, `1,495`-run corpus sweep, `503`-case CMU `148..198 cm` audit, and Sus-Floor ROC design.
  - [CONTINUOUS_KALMAN_KPI_EVAL_DESIGN_20261129.md](results/research/CONTINUOUS_KALMAN_KPI_EVAL_DESIGN_20261129.md) - `11`-KPI continuous Radar/Kalman evaluation & frozen-baseline diff gate blueprint (`SLIMELV2` + `IkHeadingManager` parity + `.ref.npz` v2 fixes).
  - [OPENSOURCE_IMU_ESKF_RLS_SCAN_20261129.md](results/research/OPENSOURCE_IMU_ESKF_RLS_SCAN_20261129.md) - `2020-2026` open-source IMU/INS ESKF & RLS repo scan.
  - [TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md](results/research/TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md) - Consolidated `f6d456dfc..2223b8294` verification, runtime optimization, PR review, and Spark gate report.
  - [CONTROL_THEORY_HEADING_BIAS_RESEARCH.md](results/research/CONTROL_THEORY_HEADING_BIAS_RESEARCH.md), [SEATED_LYING_DRIFT_SUBSPACE_STUDY.md](results/research/SEATED_LYING_DRIFT_SUBSPACE_STUDY.md), [UX_ONBOARDING_RECOVERABILITY_STUDY.md](results/research/UX_ONBOARDING_RECOVERABILITY_STUDY.md), [ZERO_SETUP_FEASIBILITY_STUDY.md](results/research/ZERO_SETUP_FEASIBILITY_STUDY.md), [ARM_CONTROLLER_HANDTRACK_MOUNTING_103616.md](results/research/ARM_CONTROLLER_HANDTRACK_MOUNTING_103616.md), plus `K9_FINAL_*`, `M5_*`, `SOTA_*`, `WHOLE_SYSTEM_UPGRADE_AUDIT.md`, `SPARK_OFFLOAD_REPORT.md`, and `PACKAGING_OPTIONS.md`.
- **Legacy Audits & Showcase GIFs (`results/`):** [alpha_v1_verification_report.md](results/alpha_v1_verification_report.md), [independent_review_verification_20261124.md](results/independent_review_verification_20261124.md), [slimevr_pr_style_guide.md](results/slimevr_pr_style_guide.md), [offline_pose_reconstruction_strap_wobble.gif](results/offline_pose_reconstruction_strap_wobble.gif), [cmu_mocap_2x4_showcase.gif](results/cmu_mocap_2x4_showcase.gif), [system_architecture_signal_flow.png](results/system_architecture_signal_flow.png), [demo_heading_knobs_recovery.gif](results/demo_heading_knobs_recovery.gif), [showcase_4moves_3d_trackers.gif](results/showcase_4moves_3d_trackers.gif).
- **Next Queued Upgrades (Post-`e21ba3e23`):**
  1. **Stage 3 Moving-Hold (`023041` Kneels) & Higher-Drift (`2x-10x` / Thermal / `BMI270`) Path:** Parked Stage 3 moving-kneel `linkSegId`-break + non-overlapping entry-only fusion design, plus motion-bracketed two-anchor Allan-SNR (`~2.2 dpm` floor) and optional firmware VQF rest-lock / `T_die` telemetry for Wall Type B (`w || g` swivels).
  2. **Optional Phase-2 `u_ch` Export & Hardware `BMM350` Differential Mag Path:** Optional session-only Band-2 `VB_CalibExport` atop `VA_Decouple`, plus stationary differential indoor `BMM350` magnetometer hold for Wall Type B (`w || g` chair swivels & motionless drift).
  3. **Physical Boundaries & Friends Beta:** Multi-user `6T`/`7T`/`BNO085`/`BMI270` friends beta, portable rebuilds, and remaining physical boundaries tracked in [LESSONS_LEARNED.md](LESSONS_LEARNED.md) and [BACKLOG.md](BACKLOG.md).

---

## Terminology Updates

- `OnlineStrapSelfID` -> `OnlineTrackerPositionEstimator` (`OnlineTrackerPositionEstimator.kt`).
- `LivePoseDisagreementGuard` -> `HighDisturbanceTrackerFilter` (`K9`, retired in `alpha/v2` along with `TinyOri`, legacy `AutoHeadingRecovery`, `BlindTrackerAutoId`, and the `v1` `shark_py/` Python engine mirror).
- Historical logs in `progress.md` / `DEVELOPMENT_STORY.md` and backward-compatible YAML/JSON keys (`savedStrapOffsets`, `strapAdaptationEnabled`, `poseDisagreementGuardEnabled`, `strapSelfId`, `poseDisagreementGuard`, `strap_self_id`) retain their original names for existing saved configs and baseline compatibility.

---

## Building & Running Live VR Server (`SlimeVR-Server`, `alpha/v2`) on Linux

Note that this repository (`SHARK`) is the Replay Viewer, offline `ref_v4_4` ground truth, and continuous verification workbench. To compile and run the live SlimeVR server with SHARK on Linux, build the companion server fork ([nikki-uwu/SlimeVR-Server](https://github.com/nikki-uwu/SlimeVR-Server/tree/alpha/v2), branch `alpha/v2`):

### Prerequisites
- **Git**
- **JDK 17** (Temurin / OpenJDK 17 - verify `java -version` shows 17, not 21+)
- **Node.js 20+** and **pnpm** (`corepack enable` or `npm install -g pnpm`)

### Build & Run
```bash
git clone --recursive -b alpha/v2 https://github.com/nikki-uwu/SlimeVR-Server.git
cd SlimeVR-Server

# 1. Build the server JAR -> server/desktop/build/libs/slimevr.jar
./gradlew :server:desktop:shadowJar

# 2. Install & build the Electron GUI
pnpm install
pnpm run update-solarxr
pnpm run build

# 3. Launch GUI + server (or package via: cd gui && pnpm run package:build)
pnpm run gui
```

### Linux Tips
- Keep SlimeVR tracker **Filtering = OFF (`none / 0%`)** so SHARK receives phase-locked sensor streams.
- **NVIDIA + Wayland (drivers >= 580):** If Electron opens a blank window on Wayland, launch with `ELECTRON_OZONE_PLATFORM_HINT=x11 pnpm run gui`.
- **Headless server only:** `java -Xmx128M -jar server/desktop/build/libs/slimevr.jar run`
