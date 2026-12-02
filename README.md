# SHARK - State-space Heading, Alignment & Rigid Kinematics (`alpha/v1`)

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

Companion server fork: [nikki-uwu/SlimeVR-Server (`alpha/v1`)](https://github.com/nikki-uwu/SlimeVR-Server/tree/alpha/v1)

Custom physics-based heading recovery, `50 Hz / 5-min / 5-15 s-lag` flat-load **Background Reference Estimator** (`BackgroundReferenceEstimator`, cooperative `CooperativePacer` `0.35 ms / 12 ms` micro-slicing with direct-clock `maybeYieldNow` on Windows EcoQoS / Linux `SCHED_IDLE`, live per-arm 6-DoF VR controller circular-HMM heading recovery `ref_v3_1` with 8-layer `G1..G8` guards & `0/1/2`x`0/1/2` per-arm independence, calibration-pause `rstTSec` stamping & `MOUNTING_ONLY` / cold-start `START` isolation, lazy `6.4979 <= 6.50 MiB` total footprint, `0 B/tick` ingest `0.609 us`, `0 B/slice` solve), shared zero-alloc internal FP64 `IkMath` (`cyclicJacobiSymmetric`, `projectToSo3InPlace`, `ZpFilterScratch`; `0` new `:server:core` deps), `0.000000 mm` rigid 3D Cosserat smooth spine IK (`M2c`, skipping redundant 2nd `headBone.updateWithConstraints(false)` when idle, idempotent downstream `upperChest`-derived shoulder/arm sync and zero-alloc pre-Pass-1 spine/lower-body/arm save/restore ensuring exact single-pass `Constraint.kt` equivalence), coupled seated and lying 3D PCB yaw-drift pre-compensation (`SeatedLyingDriftEstimator`), causal `0 ms` `K9_Final` V2 multi-body `SO(3)` disturbance-observer Kalman filter (`HighDisturbanceTrackerFilter` with `1e-20` subnormal FTZ), coupled causal online mounting adaptation (`OnlineMountingEstimator`), online yaw-aligned 3D tracker position estimator (`OnlineTrackerPositionEstimator` with anatomical cold strap priors, `zpSVF4` warm-start, co-moving torso SNR + causal quiet BCLS noise debiasing, pre-lock `0.25x` non-upright `E0` bootstrap, and `(mountRotFix * tposeDownFix).unit()` `TPOSE_DOWN` `uHat` transport), unified `200 Hz` First-Time Setup onboarding (`FirstTimeSetupCalibrator`, `BlindTrackerAutoId`, cooperatively paced `EvalWorkspace`-pooled `LiveSwapMonitor` on `BACKGROUND_SMOOTHER`, `FirstTimeSetupPage.tsx`), active-motion + Phase-2 upright forward-walk `loc_hinge` strap-shift detector (`SessionShiftDetector` + `PreviewAlerts`), `LegTweaks` seated knee overshoot guard (`isNonStandingPosture()`) and lowest-foot floor-jump recovery (`Cases A/B/C` + zero-alloc `Double` `quatAngDeg` table guard), true 3D skin preview offsets (`IkHeadingManager.makeVisual()`), continuous auto mounting reset (`160-200 Hz` zero-phase `filtfilt` + `zpSVF4` + two-evidence `StandLock` anchor + guarded walk, planar thigh fallback, and bent-elbow `p_hand` XYZ arm mounting), Stage 2 continuous floor-closure Proportions v2 (`>= 5 cm` sus-floor detection & calibrated `SHOULDERS_WIDTH` preservation), `-Xmx128M`-safe shared `IkCaptureBuffer` + `d = 9` streaming, playspace recenter guard, `!pauseTracking` head constraint guard, and `~200 Hz` zero-GC recording stack for `SlimeVR-Server` (`alpha/v1 @ b6df2f9d1`, branched cleanly off `v21.1.0`).

Stock SlimeVR (`C:\Program Files (x86)\SlimeVR Server\`), `%APPDATA%\dev.slimevr.SlimeVR\vrconfig.yml`, and SolarXR (`ws://localhost:21110`) remain untouched by default; custom UI toggles and learned 3D strap/mounting offsets live in sibling `%APPDATA%\dev.slimevr.SlimeVR\ik_heading_config.yml`.

> **Confirmed Physical Limits & Biomechanics Prior Art ([LESSONS_LEARNED.md](LESSONS_LEARNED.md) | [74-Citation Survey](results/research/KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md)):** Pure-IMU kinematics hit a **hard 3-DOF torso/spine observability wall** - zero instantaneous rotational equality constraints exist across `HIP -> WAIST -> CHEST`, so diagonal torso leans vs. mounting twist, dead-still sitting/lying, and pure vertical-axis turning in place (`w || g`) remain unobservable without an external anchor (HMD neck-pivot/CoM translation or low-observability `HOLD`). SHARK's magnetometer-free kinematic leads build directly on foundational TU Berlin and biomechanics literature by **Seel, Schauer & Raisch (2012/2014)**, **Laidig et al. (2017/2019/2021/2022)**, **Nowka, Kok & Seel (2019)**, **Olsson et al. (2020)**, **Weygers et al. (2021)**, **Muller et al. (2017)**, **Lehmann, Laidig, Deimel & Seel (2020)**, **Ancillao et al. (2021)**, and **McGrath & Stirling (2020/2022)**.

---

## Folder Layout

| Path | Purpose | Size |
|---|---|---:|
| [sessions_highrate/](sessions_highrate/) | Preserved `~200 Hz` `.slimebin` + `.meta.json` + `_resets.jsonl` hardware captures (`28` curated `10.5545-hr` / `5,992,214`-frame captures `095645`..`023041`) | ~4.33 GiB |
| [data/cmu_mocap/](data/cmu_mocap/README.md) | **Permanent retained dataset**: commercial-safe **CMU Graphics Lab Motion Capture Database** in `120 Hz` BVH format (`2,548` skeletal clips across `113` subjects, `~9.87 hr`, Bruce Hahne 2010 `cmuconvert-mb2` via [una-dinosauria/cmu-mocap](https://github.com/una-dinosauria/cmu-mocap), unrestricted research & commercial use) | ~3.01 GiB |
| [etalon/](etalon/README.md) | Golden `10.5545-hr` labeled regression suite (`28` curated captures `095645`..`023041`, `5,992,214` frames, `0` drops; frozen `baseline_shark_v1.json` at `alpha/v1 @ b6df2f9d1` + `ref_v3_1` & `baseline_shark_v1_calib.json`, plus historical `baseline_9fd1c1ca.json`, `baseline_7760ee69.json`, `baseline_f322ccf0.json`, `MORNING_REPORT_20261125.md`, `proposals/`) | ~5.95 MiB |
| [engineering_review/](engineering_review/REVIEWER_PLAYBOOK.md) | Shared team card ([AGENT_BRIEF.md](engineering_review/AGENT_BRIEF.md), Regression-vs-Unmasking rule), permanent 5-lens IK audit checklist ([CHECKLIST.md](engineering_review/CHECKLIST.md)), & two-stage Builder -> fresh `Model: "pro"` Reviewer playbook ([REVIEWER_PLAYBOOK.md](engineering_review/REVIEWER_PLAYBOOK.md)) | ~34 KB |
| [tools/](tools/) | Replay, `120 Hz` CMU SIL gate, floor-invariant offline 18-bone Reference v3.1 (`ref_v3_1`, `ref_algo_hash = b3afdd300501`, unified yaw-reset gauge + physical log-space circular `S^1` HMM VR controller arm closure), `EtalonReplayRunner` (`SLIMELV2` + `--calib-eval`), interactive 3D/2D replay viewer (`shark_replay_viewer.{py,html}`), whole-skeleton `11`-KPI comparator & `28/28` baseline diff gate (`run_ref_spike_gate.py`), dark-theme verification dashboard generator (`render_verification_dashboard.py`), forensic X-ray, MoCap simulator, Windows/Linux portable packager (`--target windows|linux|all`), DGX Spark mirror, visuals & training tools | ~3.5 MiB |
| [results/](results/) | Four dark-theme `1800x1050` verification dashboards (`viz_track1_seated_drift.png`, `viz_bugs_and_latency.png`, `viz_track2_onboarding_shift.png`, `viz_corpus_spike_gate.png`), permanent [results/research/](results/research/) audits & verdicts (incl. `LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md`, `SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md`, `STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md`), [results/friend_guide/](results/friend_guide/DISCORD_FIRST_TIME_GUIDE.md), showcase GIFs & plots | ~40.8 MiB |
| [backups/](backups/) | SHA256-verified `analytical_smooth_spine_1d_sig28/` (SHA-256 `645d9c2f...34dd`) + `rigid_pip_9imu_v3/` + `vrconfig_backup_20261123_0308.yml` | ~7.28 MiB |
| [references/](references/REFERENCES.md) | Categorized attribution index covering open-source projects, datasets, algorithm/physics foundations, OS scheduling/runtime references, biomechanics literature, and surveyed papers ([REFERENCES.md](references/REFERENCES.md)) | ~154 KB |
| [HANDOFF.md](HANDOFF.md) | 60-second master technical handoff for official stable `alpha/v1 @ b6df2f9d1` + `ref_v3_1` (state, architecture, decision tree, scorecards, artifacts, post-round & `alpha/v2` open items) | - |
| [CODE_MAP.md](CODE_MAP.md) | Exact symbol & line-number anchor map across `:server:core` / `:server:desktop` / `gui/` / `tools/` / `engineering_review/` / `results/` verified at `b6df2f9d1` + `ref_v3_1` | - |
| [DEVELOPMENT_STORY.md](DEVELOPMENT_STORY.md) | Plain-English narrative of how `alpha/v1` evolved through Phase 36 | - |
| [LESSONS_LEARNED.md](LESSONS_LEARNED.md) | Hard engineering laws, failed experiments, physical limits, working pillars, and standing cross-module audit rule through `b6df2f9d1` | - |
| [progress.md](progress.md) | Chronological project log from Phase 0 through `alpha/v1 @ b6df2f9d1` + `ref_v3_1` | - |

---

## 1. Launch Custom `SlimeVR-Server` (`alpha/v1 @ b6df2f9d1`)

Official current stable release `b6df2f9d1` (`SlimeVR Server b6df2f9d`, `13` commits atop tag `v21.1.0-shark-alpha1` @ `1dc83fb63`) ships Phase 36 mounting-reset isolation, two-evidence `StandLock` anchor protection, paused-calibration `BackgroundReferenceEstimator` `rstTSec` stamping (preserving cold-start `arena == null` `ResetType.START`), `OTPE` `(mountRotFix * tposeDownFix).unit()` `TPOSE_DOWN` `uHat` transport, and Phase-2 upright forward-walk `loc_hinge` `SessionShiftDetector` atop `2e5b10da0`, verified green across Gradle/JUnit (`790/790`), standalone 50k soak (`18.102 / 26.380 us/tick`), `-Xmx128M` `--calib-eval` (`continuous_mount_120851.chest_err_55s_deg 0.842 -> 0.110 deg`), `27/27` CMU SIL, real `rec_2026-12-02_001619` forensic verification (`+0.0000 deg` `StandLock`, `rstTSec 186.300 s`, `8.76 / 9.88 s` Phase-2 catch with `0/28` Phase-2 FA), and `28/28` Spark continuous 11-KPI diff vs `2e5b10da0` (`384/384 UNCHANGED`, `8,435/8,435` cells bit-exact) + re-freeze self-diff (`384/384 UNCHANGED` on `ref_v3_1`), and is ready for live VR and friend testing (see [DISCORD_FIRST_TIME_GUIDE.md](results/friend_guide/DISCORD_FIRST_TIME_GUIDE.md)):

1. Close any running stock SlimeVR Server (port `21110` must be free).
2. Run the custom launcher (native local Electron GUI + custom `dist\slimevr.jar`):
   ```bat
   "E:\Development\SlimeVR\SlimeVR-Server\Run_Custom_SlimeVR.cmd"
   ```
   Optional stock-GUI fallback (sideband status/toggle API still served at `http://127.0.0.1:21111/`):
   ```bat
   "E:\Development\SlimeVR\SlimeVR-Server\Run_Custom_SlimeVR.cmd" --stock-gui
   ```
   Or launch/share the zero-trace portable Windows (`SlimeVR-Server\dist\SlimeVR_Custom_Portable\Start_SlimeVR_Beta.cmd` / `SlimeVR_Custom_Portable_b6df2f9d.zip`, `47.22 MiB`, `49,513,694` B, SHA-256 `25B7E935A07F1FA7D5E446D54038F496DE6C8D6C527D6065B582345D86CC665C`) or Linux `x64` CachyOS/Arch (`SlimeVR_Custom_Portable_Linux_x64_b6df2f9d.tar.gz`, `156.87 MiB`, `164,488,768` B, SHA-256 `B972F0793A6F9BF4D744AAEE82ADC1736A27A23BAB534CE655581677D02A38E1`) builds. Both isolate Electron + Java via `portable.mjs` and `--user-data-dir`, auto-clone `vrconfig.yml` (proportions preserved, `Filtering = OFF` only on the clone) and `ik_heading_config.yml` (if present), bundle `first_time_setup_robot.gif` (`7,983,771` B) and the `/first-time-setup` wizard inside `app.asar` (`44,994,818` B, SHA-256 `3E77DAD6618022798DA519EF54E986CF3D7AC073E917BA51C057BE713A3C1BCB`), route `[200Hz]` `HighRateRecorder` captures via `SLIMEVR_RECORDER_DIR` into `<unpacked_portable_folder>\recordings\`, connect to SteamVR automatically, and leave host `%APPDATA%` untouched:
   ```powershell
   # Build zero-trace Windows ZIP and/or Linux x64 tar.gz portable packages
   C:\Users\manok\anaconda3\python.exe tools\build_portable_zip.py --target all

   # Mirror unified codebase + datasets to DGX Spark (/home/nikki/Inverse Kinematic Heading Recovery/)
   C:\Users\manok\anaconda3\python.exe tools\sync_to_spark.py --full --status
   ```
3. Recommended SlimeVR setting: keep **`Filtering = OFF` (`none / 0%`)** so tracker orientations and `linear_accel` stay `0.00 ms` phase-locked without prediction overshoot (the UI alerts automatically in `Sidebar` `PreviewAlerts` if tracker filtering is enabled).

---

## 2. Record `~200 Hz` `.slimebin` Sessions

`HighRateRecorder` writes zero-GC `SLIMEHR1` v1 binary captures into `sessions_highrate\`:
- **From the SlimeVR UI:** Click the **`[200Hz]`** pill on the Home `SmartTrackingBar`.
- **From Windows scripts (no restart needed):**
  - Start: `E:\Development\SlimeVR\SlimeVR-Server\Start_HighRate_Record.cmd`
  - Stop: `E:\Development\SlimeVR\SlimeVR-Server\Stop_HighRate_Record.cmd`

Each capture saves `rec_YYYY-MM-DD_HHMMSS.slimebin` (`32 B` header + `776 B/frame`), `.meta.json` (server version, config, bone offsets, tracker roster), and `_resets.jsonl`.

---

## 3. Verification Gates (`SHARK` 11-KPI SIL Bench), `etalon/` Replay & CMU Suites

Use `tools/run_ref_spike_gate.py`, `tools/run_cmu_sil_check.py`, `tools/EtalonReplayRunner.java --calib-eval`, and `tools/run_etalon_check.py` to verify the `28`-capture (`10.5545-hr`, `5,992,214`-frame) corpus against the re-frozen `etalon/baseline_shark_v1.json` (`1,410,243` B, SHA-256 `0957161325FFF8D7A343F405C8605870E954881F25D7F8B39CCFD2339808F2EE`, diff vs `2e5b10da0` & live Spark self-diff `384/384 UNCHANGED`, `has_regression = false`, `max_abs_delta = 0.0`, byte-exact Windows == Spark parity) and `etalon/baseline_shark_v1_calib.json` (`29,596` B, SHA-256 `6C9D8A63D9C2331A29C1DBB3CB2ACCF792FB326AFDE1FEC69BC73DFD50642270`, `continuous_mount_120851.chest_err_55s_deg 0.842 -> 0.110 deg`, `0` metric diffs post-install) on official stable `alpha/v1 @ b6df2f9d1` + `ref_v3_1`:

```powershell
# Fast 4-session flagship smoke replay (9T + 6T, stride=1)
C:\Users\manok\anaconda3\python.exe tools\run_etalon_check.py --quick

# Full Etalon replay (auto-scales CPU/RAM safely by default; add --max-speed when idle)
C:\Users\manok\anaconda3\python.exe tools\run_etalon_check.py --all --layout both
C:\Users\manok\anaconda3\python.exe tools\run_etalon_check.py --all --layout both --max-speed
C:\Users\manok\anaconda3\python.exe tools\run_etalon_check.py --all --layout both --jvm-prop probe.seated=false --jvm-prop probe.anatCold=true --jvm-prop probe.logSeated=false

# Permanent 120 Hz CMU MoCap Software-in-the-Loop (SIL) regression gate (27 clean clips <= 30 rad/s)
C:\Users\manok\anaconda3\python.exe tools\run_cmu_sil_check.py --quick
C:\Users\manok\anaconda3\python.exe tools\run_cmu_sil_check.py --full

# Permanent 28/28 (10.5545-hr) .ref.npz v3.1 verifier & 11-KPI continuous SIL diff gate (auto-scales CPU/RAM by default; add --max-speed when idle)
C:\Users\manok\anaconda3\python.exe tools\run_ref_spike_gate.py --all --layout 9
C:\Users\manok\anaconda3\python.exe tools\run_ref_spike_gate.py --all --layout 9 --max-speed
# DGX Spark commands (auto-scaled default or --max-speed):
# .venv/bin/python tools/run_ref_spike_gate.py --all --layout 9 --diff-baseline etalon/baseline_shark_v1.json
# .venv/bin/python tools/run_ref_spike_gate.py --all --layout 9 --diff-baseline etalon/baseline_shark_v1.json --max-speed

# Render dark-theme 1800x1050 verification dashboards into results/
C:\Users\manok\anaconda3\python.exe tools\render_verification_dashboard.py --out-dir results
```

### Summary Scorecard at `alpha/v1 @ b6df2f9d1` + `ref_v3_1` (Official Current Stable Release)

- **Gradle + JUnit + Packaging:** `./gradlew spotlessCheck :server:core:test :server:desktop:test :server:desktop:shadowJar --rerun-tasks --no-daemon --max-workers=1` PASS (**`790 / 790`** JUnit tests = `776` `:server:core` across `36` suites incl. `13/13` `MountingResetFixesTest`, `18/18` `LivePerArmControllerTrackingTest`, `25/25` `BackgroundReferenceEstimatorTest`, `14/14` `SessionShiftDetectorTest`, `21/21` `AutoHeadingRecoveryTest`, `15/15` `AnalyticalSmoothSpineTest`, `3/3` `PerformanceAndLeakSoakTest` + `14` `:server:desktop` across `3` suites, `0` failures/errors/skips, `0` non-ASCII, Android API 26 clean, `0` hot-path boxing, all hot methods `< 8,000 B`, `Model: "pro"` 3-pass PR `APPROVE`); `dist\slimevr.jar` = `28,943,300` B (`SlimeVR Server b6df2f9d`, SHA-256 `B38A954A90BAD3A4DFB8D0CE5DE634F0BE6068323A3114B39F705D795020A2B8`).
- **50k Tick Soak (`PerformanceAndLeakSoakTest`), Real-Capture Runtime & BgRef Footprint:** **`18.102 us/tick`** steady (`+0.01 MB`) / **`26.380 us/tick`** active-reset (`p95 = 39.1 us`, `p99 = 54.2 us`, `+0.00 MB`, `0.000000 mm` max bone stretch), `BackgroundReferenceEstimator` lazy `Arena = 6,800,029 B` / `total = 6,813,547 B` (**`6.4979 MiB <= 6.50 MiB`**, `0 B` growth; `0 B` disabled or `< 6T`), `0 B/tick` ingest (`0.609 us/tick`), and `0 B/slice` solve (`ThreadMXBean`).
- **Batch Calibration & `-Xmx128M` (`--calib-eval --heap-ballast-check`):** **`19 / 19`** real slices PASS (`0` false accepts, `0` false rejects; `continuous_mount_120851.chest_err_55s_deg` improved `0.842 -> 0.110 deg`), **`15 / 15`** synthetic statures PASS (`1.50..2.00 m` across `-0.15/+0.00/+0.15 m` floor shifts, max `synth_foot_closure_cm = 2.645 cm`), `0` metric diffs post-install vs `etalon/baseline_shark_v1_calib.json` (`6C9D8A63...2270`), and `-Xmx128M` child JVM with `45.00 MB` live ballast PASS (`retainedDelta = 0.83 MB < 6.0 MB`).
- **CMU `120 Hz` SIL (`run_cmu_sil_check.py --full`):** **`27 / 27` PASS** (`100.00%` exact passthrough, `0.000 deg` RMSE, `0.000 ms` lag, `0.000 mm` stretch).
- **Real `rec_2026-12-02_001619` Forensic Gate & Spark `28/28` Continuous 11-KPI Gate (`10.5545 hr`, `5,992,214` frames, `REF_ALGO_VERSION = "ref_v3_1"`, `ref_algo_hash = b3afdd300501`):** On real capture `rec_2026-12-02_001619`, `worldYawStand` improved `-2.9242 -> -0.4366 deg` (`+0.0000 deg` exact `StandLock`), `rstTSec` fixed `0.0 -> 186.300 s` (`0` pre-mount Gram leak, `calEY[5] = -0.18 deg`, `R_SH` clean recovery), and Phase-2 `SessionShiftDetector` caught the mid-session `103.5 deg` thigh spin in `8.76 / 9.88 s @ 72.62 deg` with `0/28` Phase-2 FA across `5.99M` frames. Full `28/28` Spark diff vs `2e5b10da0` (`20B0D06E...`) scored **`384/384 UNCHANGED`** (`8,435/8,435` per-recording cells bit-exact, `KPI-8 12/12 UNCHANGED`), cleanly re-frozen as `etalon/baseline_shark_v1.json` (`1,410,243 B`, SHA-256 `09571613...F2EE`, `193.13 s`; live Spark self-diff **`384/384 UNCHANGED`**, `has_regression = false`, `max_abs_delta = 0.0`, `190.65 s` wall, `28/28` `.ref.npz` HITs in `0.007 s`, `0` NaNs, `0.000520 mm` live / `0.000000 mm` ref stretch).
- **Historical `2223b8294` Reference (Pre-Stage 2/3A):** Prior `alpha/v1 @ 2223b8294` also passed `25`-capture Etalon Track 1 OFF (`1522P/47W/47F`, `0` `NON_UPRIGHT_PULL`) & Track 1 ON (`1433P/67W/116F`), `81/81` full-pipeline CMU athletic stress, Track 1 `26/26` (`vecRMSE 1.272..2.550 dpm`), and Track 2 live-JAR suites (`0/9` walk FPR, `84/84` Auto-ID, `45/45` live swaps, `26/26` Mod B GREEN, `32/33` Live E2E).

For single-capture inspection or Gradle Kotlin JUnit suites in `SlimeVR-Server`, use `tools/run_replay_check.py`, `read_highrate_rec.py`, `forensic_reconstruct.py`, `offline_pose_reconstructor.py`, or `compare_live_vs_reference.py`:
```powershell
C:\Users\manok\anaconda3\python.exe tools\run_replay_check.py --latest
C:\Users\manok\anaconda3\python.exe tools\run_replay_check.py --junit-only --junit-full
C:\Users\manok\anaconda3\python.exe tools\compare_live_vs_reference.py sessions_highrate\rec_2026-11-29_004611.slimebin --layout 9
```

---

## 4. Python Environment Setup (`tools/requirements.txt`)

- `run_etalon_check.py` requires only Python `3.11+` standard library (plus JDK 17 from `SlimeVR-Server/.tooling/jdk`).
- `read_highrate_rec.py`, `run_replay_check.py`, and `forensic_reconstruct.py` require only Python `3.11+` and `numpy` (`render_verification_dashboard.py` uses `numpy` + `matplotlib`).
- `offline_pose_reconstructor.py`, `compare_live_vs_reference.py`, and `train_auto_heading_cmu_only.py` also use `scipy` (`train_auto_heading_cmu_only.py` also uses `torch`).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r tools\requirements.txt
```

---

## 5. Governance, Dashboards, Reports & Next Queued Upgrades

- **Engineering Governance ([engineering_review/](engineering_review/REVIEWER_PLAYBOOK.md)):** [AGENT_BRIEF.md](engineering_review/AGENT_BRIEF.md) (shared team brief & Regression-vs-Unmasking rule), [CHECKLIST.md](engineering_review/CHECKLIST.md) (5-lens audit checklist), & [REVIEWER_PLAYBOOK.md](engineering_review/REVIEWER_PLAYBOOK.md) (Builder -> fresh `Model: "pro"` Reviewer protocol, `< 4 min` final hunk re-review, SHA-256 JAR verification).
- **Dark-Theme Verification Dashboards (`results/`, rendered by [tools/render_verification_dashboard.py](tools/render_verification_dashboard.py)):**
  - [viz_track1_seated_drift.png](results/viz_track1_seated_drift.png) - Track 1 live `232252` trace + `26`-scenario suite
  - [viz_bugs_and_latency.png](results/viz_bugs_and_latency.png) - `200 Hz` latency collapse (`68.5 -> 0.16 ms`) + live VR catches + `234953` stall
  - [viz_track2_onboarding_shift.png](results/viz_track2_onboarding_shift.png) - `SessionShiftDetector` convergence limit + Track 2 scorecard
  - [viz_corpus_spike_gate.png](results/viz_corpus_spike_gate.png) - Continuous live-vs-reference spike gate comparison
- **Permanent `results/research/` Archive:**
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
- **Next Queued Upgrades (`alpha/v2`):**
  1. **Stock `162 Hz` `LegTweaksBuffer` Foot-Sticking Fix:** Unmasked in `c99685053` once replay `dt` matched live `72-160 Hz` VR (`10-24 cm` pins on slow-stepping/uncalibrated segments in `103616`, `095834`, `060149`, `004611`).
  2. ~~**Zero-Alloc `6x6` Cyclic Jacobi & `commons-math3` Hot-Path Consolidation:**~~ **DONE in `5705f9bab`** (`IkMath.cyclicJacobiSymmetric` + `projectToSo3InPlace` + `ZpFilterScratch`, `-99.2%` 1 Hz pose allocs, `0` new `:server:core` deps).
  3. **Pre-Existing Baseline Cleanups & Friends Beta (`blind_heldout`):** Inspect `074153` `Constraint.kt` follow-on flip / `.ref.npz` boundary jumps, check optional Etalon slimming, and run multi-user `6T`/`7T`/`BNO085`/`BMI270` friends beta.

---

## Terminology Updates

- `OnlineStrapSelfID` -> `OnlineTrackerPositionEstimator` (`OnlineTrackerPositionEstimator.kt`, `OnlineTrackerPositionEstimatorTest.kt`).
- `LivePoseDisagreementGuard` -> `HighDisturbanceTrackerFilter` (`HighDisturbanceTrackerFilter.kt`, `HighDisturbanceTrackerFilterTest.kt`).
- Historical logs in `progress.md` / `DEVELOPMENT_STORY.md` and backward-compatible YAML/JSON keys (`savedStrapOffsets`, `strapAdaptationEnabled`, `poseDisagreementGuardEnabled`, `strapSelfId`, `poseDisagreementGuard`, `strap_self_id`) retain their original names for existing saved configs and baseline compatibility.
