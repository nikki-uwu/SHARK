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

Custom physics-based heading recovery, `50 Hz / 5-min / 5-15 s-lag` flat-load **Background Reference Estimator** (`BackgroundReferenceEstimator`, cooperative `CooperativePacer` `0.35 ms / 12 ms` micro-slicing with direct-clock `maybeYieldNow` on Windows EcoQoS / Linux `SCHED_IDLE`, live per-arm 6-DoF VR controller circular-HMM heading recovery `ref_v3_1` with 8-layer `G1..G8` guards & `0/1/2`x`0/1/2` per-arm independence, calibration-pause `rstTSec` stamping & `MOUNTING_ONLY` / cold-start `START` isolation, lazy `6.4979 <= 6.50 MiB` total footprint, `0 B/tick` ingest `0.609 us`, `0 B/slice` solve), shared zero-alloc internal FP64 `IkMath` (`cyclicJacobiSymmetric`, `projectToSo3InPlace`, `ZpFilterScratch`; `0` new `:server:core` deps), `0.000000 mm` rigid 3D Cosserat smooth spine IK (`M2c`, skipping redundant 2nd `headBone.updateWithConstraints(false)` when idle, idempotent downstream `upperChest`-derived shoulder/arm sync and zero-alloc pre-Pass-1 spine/lower-body/arm save/restore ensuring exact single-pass `Constraint.kt` equivalence), coupled seated and lying 3D PCB yaw-drift pre-compensation (`SeatedLyingDriftEstimator`), opt-in causal `0 ms` `K9_Final` V2 multi-body `SO(3)` disturbance-observer Kalman filter (`HighDisturbanceTrackerFilter`, conservative default OFF in `IkHeadingConfig.poseDisagreementGuardEnabled = false` with `1e-20` subnormal FTZ and zero-snap display residual), coupled causal online mounting adaptation (`OnlineMountingEstimator`), online yaw-aligned 3D tracker position estimator (`OnlineTrackerPositionEstimator` with anatomical cold strap priors, `zpSVF4` warm-start, co-moving torso SNR + causal quiet BCLS noise debiasing, pre-lock `0.25x` non-upright `E0` bootstrap, and `(mountRotFix * tposeDownFix).unit()` `TPOSE_DOWN` `uHat` transport), Wave 2 Protocol P0 hardware normalization rails (unfiltered `Tracker.getPhysicsRotation()` + `StampedLock` seqlocks, heartbeat no-spoof & rate-adaptive `50 Hz` packet age, `500-950 Hz` wall-clock HMD freeze/recenter guards, `6T` hemisphere-safe blending & `!status.sendData` isolation, `TrackerAccelPolarityMonitor`, `8T` physical foot alignment + per-slot `StayAligned`, and mixed optical 6-DoF isolation), unified `200 Hz` First-Time Setup onboarding (`FirstTimeSetupCalibrator`, `BlindTrackerAutoId`, cooperatively paced `EvalWorkspace`-pooled `LiveSwapMonitor` on `BACKGROUND_SMOOTHER`, `FirstTimeSetupPage.tsx`), active-motion + Phase-2 upright forward-walk `loc_hinge` strap-shift detector (`SessionShiftDetector` + `PreviewAlerts`), `LegTweaks` seated knee overshoot guard (`isNonStandingPosture()`) and lowest-foot floor-jump recovery (`Cases A/B/C` + zero-alloc `Double` `quatAngDeg` table guard), true 3D skin preview offsets (`IkHeadingManager.makeVisual()`), continuous auto mounting reset (`160-200 Hz` zero-phase `filtfilt` + `zpSVF4` + two-evidence `StandLock` anchor + guarded walk, planar thigh fallback, and bent-elbow `p_hand` XYZ arm mounting), Stage 2 continuous floor-closure Proportions v2 (`>= 5 cm` sus-floor detection, calm `solveHeadNeckClean()`, & calibrated `SHOULDERS_WIDTH` preservation), `-Xmx128M`-safe shared `IkCaptureBuffer` (`<= 24k` in-place compaction + hard `5:00` / `300 s` auto-stop + automatic calibration recording with green UI save banner) + `d = 9` streaming, playspace recenter guard, `!pauseTracking` head constraint guard, UI support controls (master SHARK ON/OFF vanilla bypass, Reset All Learned State, zero-PII Copy Support Summary), and privacy-first `~200 Hz` zero-GC `SHARK-HRR-v1` recording stack for `SlimeVR-Server` (`alpha/v1 @ 0b6adc1a4`, branched cleanly off `v21.1.0` + CI-only `upstream/main` sync `09882576c`).

Stock SlimeVR (`C:\Program Files (x86)\SlimeVR Server\`), `%APPDATA%\dev.slimevr.SlimeVR\vrconfig.yml`, and SolarXR (`ws://localhost:21110`) remain untouched by default; custom UI toggles and learned 3D strap/mounting offsets live in sibling `%APPDATA%\dev.slimevr.SlimeVR\ik_heading_config.yml`.

> **Confirmed Physical Limits & Biomechanics Prior Art ([LESSONS_LEARNED.md](LESSONS_LEARNED.md) | [74-Citation Survey](results/research/KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md)):** Pure-IMU kinematics hit a **hard 3-DOF torso/spine observability wall** - zero instantaneous rotational equality constraints exist across `HIP -> WAIST -> CHEST`, so diagonal torso leans vs. mounting twist, dead-still sitting/lying, and pure vertical-axis turning in place (`w || g`) remain unobservable without an external anchor (HMD neck-pivot/CoM translation or low-observability `HOLD`). SHARK's magnetometer-free kinematic leads build directly on foundational TU Berlin and biomechanics literature by **Seel, Schauer & Raisch (2012/2014)**, **Laidig et al. (2017/2019/2021/2022)**, **Nowka, Kok & Seel (2019)**, **Olsson et al. (2020)**, **Weygers et al. (2021)**, **Muller et al. (2017)**, **Lehmann, Laidig, Deimel & Seel (2020)**, **Ancillao et al. (2021)**, and **McGrath & Stirling (2020/2022)**.

---

## Folder Layout

| Path | Purpose | Size |
|---|---|---:|
| [sessions_highrate/](sessions_highrate/) | Preserved `~200 Hz` `.slimebin` + `.meta.json` + `_resets.jsonl` hardware captures (`28` curated `10.5545-hr` / `5,992,214`-frame captures `095645`..`023041`) | ~4.33 GiB |
| [data/cmu_mocap/](data/cmu_mocap/README.md) | **Permanent retained dataset**: commercial-safe **CMU Graphics Lab Motion Capture Database** in `120 Hz` BVH format (`2,548` skeletal clips across `113` subjects, `~9.87 hr`, Bruce Hahne 2010 `cmuconvert-mb2` via [una-dinosauria/cmu-mocap](https://github.com/una-dinosauria/cmu-mocap), unrestricted research & commercial use) | ~3.01 GiB |
| [etalon/](etalon/README.md) | Golden `10.5545-hr` labeled regression suite (`28` curated captures `095645`..`023041`, `5,992,214` frames, `0` drops; frozen `baseline_shark_v1.json` at `alpha/v1 @ 0b6adc1a4` + `ref_v3_2` & `baseline_shark_v1_calib.json`, plus historical `baseline_9fd1c1ca.json`, `baseline_7760ee69.json`, `baseline_f322ccf0.json`, `MORNING_REPORT_20261125.md`, `proposals/`) | ~5.95 MiB |
| [engineering_review/](engineering_review/REVIEWER_PLAYBOOK.md) | Shared team card ([AGENT_BRIEF.md](engineering_review/AGENT_BRIEF.md), Regression-vs-Unmasking rule), permanent 5-lens IK audit checklist ([CHECKLIST.md](engineering_review/CHECKLIST.md)), & two-stage Builder -> fresh `Model: "pro"` Reviewer playbook ([REVIEWER_PLAYBOOK.md](engineering_review/REVIEWER_PLAYBOOK.md)) | ~34 KB |
| [shark_py/](shark_py/PORTING_MAP.md) | Python research baseline derived from the Kotlin engine at `0b6adc1a4`, with optical arm heading in normal replay. The compiled loop also provides reference-seeded Equalize, batch calibration, CMU SIL and spike-gate evaluation. | About 40k lines of Python |
| [tools/](tools/) | Interactive Replay Viewer, Java replay runners, offline pose reconstruction, live-versus-reference comparison, CMU SIL and corpus gates, diagnostics, dashboards and portable packaging. | ~3.5 MiB |
| [results/](results/) | Four dark-theme `1800x1050` verification dashboards (`viz_track1_seated_drift.png`, `viz_bugs_and_latency.png`, `viz_track2_onboarding_shift.png`, `viz_corpus_spike_gate.png`), permanent [results/research/](results/research/) audits & verdicts (incl. `MULTI_USER_HARDWARE_TELEMETRY_AND_LATENCY_20261202.md`, `HARDWARE_PROTOCOL_COMPATIBILITY_20261202.md`, `LIVE_PER_ARM_CONTROLLER_RECOVERY_20261202.md`, `SERVER_RUNTIME_AND_MATH_OPTIMIZATION_20261201.md`, `STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md`), [results/friend_guide/](results/friend_guide/DISCORD_FIRST_TIME_GUIDE.md), showcase GIFs & plots | ~40.8 MiB |
| [backups/](backups/) | Gitignored local backups: `analytical_smooth_spine_1d_sig28/`, `rigid_pip_9imu_v3/`, `vrconfig_backup_20261123_0308.yml`, preserved session staging/master backups, and session handoffs | Local only |
| `processing_cache/` | Gitignored local rebuildable caches: `viewer_cache/` (Replay Viewer bins, avatar, annotations, tags), `ref_cache/` (active `ref_v4_1`, `user1`, `user2` `.ref.npz`), `parity_goldens/`, and `electron_linux_cache/` | Local only |
| [references/](references/REFERENCES.md) | Categorized attribution index covering open-source projects, datasets, algorithm/physics foundations, OS scheduling/runtime references, biomechanics literature, and surveyed papers ([REFERENCES.md](references/REFERENCES.md)) | ~158 KB |
| [HANDOFF.md](HANDOFF.md) | 60-second master technical handoff for official stable `alpha/v1 @ 0b6adc1a4` + `ref_v3_2` + Phase 39 canonical Python reference `shark_py/` (state, architecture, decision tree, scorecards, artifacts, post-round & `alpha/v2` open items) | - |
| [CODE_MAP.md](CODE_MAP.md) | Exact symbol & line-number anchor map across `:server:core` / `:server:desktop` / `gui/` / `shark_py/` / `tools/` / `engineering_review/` / `results/` verified at `0b6adc1a4` + `ref_v3_2` | - |
| [DEVELOPMENT_STORY.md](DEVELOPMENT_STORY.md) | Plain-English history of the live tracker, Python replay and optical arm-heading research | - |
| [LESSONS_LEARNED.md](LESSONS_LEARNED.md) | Physical limits, experiments, failure diagnoses and engineering lessons from replay and live tracking | - |
| [progress.md](progress.md) | Chronological project log and verification results | - |

---

## 1. Launch Custom `SlimeVR-Server` (`alpha/v1`)

The optical arm-heading implementation is in server source revision `091b27aec`. The Java viewer uses the JAR you supply; the older Wave 2.5 packages listed below contain `0b6adc1a4`. [Server port and Spark validation](results/research/OPTICAL_ARM_SERVER_PORT_20261205.md)

The packaged Wave 2.5 release `0b6adc1a4` (`SlimeVR Server 0b6adc1a`, `25` commits atop tag `v21.1.0-shark-alpha1` @ `1dc83fb63` incl. CI-only `upstream/main` sync `09882576c`) ships Wave 2.5 atop Wave 2 (`73ed1f5b4`): privacy-first `SHARK-HRR-v1` recording metadata cleanup (zero PII/HWIDs, strict allowlists, local salted SHA-256 `T1..Tn` tracker IDs), conservative safe defaults (`K9` `poseDisagreementGuardEnabled = false` opt-in, fresh-install `FiltersConfig` `type = "none"` / `amount = 0.0f` without overwriting existing `vrconfig.yml`), dual-sink automatic calibration recording with hard `5:00` (`300 s`) auto-stop + `<= 24k` `-Xmx128M` compaction + green UI save banner, and 3 UI support controls (master SHARK ON/OFF vanilla bypass, Reset All Learned State, zero-PII Copy Support Summary), verified green across Gradle/JUnit (`820/821` PASS, `0` fail), GUI lint/build, standalone 50k soak (`12.762 / 14.958 us/tick`), `-Xmx128M` `--calib-eval` (`19/19` real `cv_prop_mean 2.672 -> 2.626%`, `15/15` synth `max = 2.685 cm`, `45 MB` ballast `1.03 < 6.0 MB`), `27/27` CMU SIL, and `28/28` Spark continuous 11-KPI gate + re-frozen baseline (`384/384 UNCHANGED` self-diff on `ref_v3_2`), and is ready for live VR and friend testing (see [DISCORD_FIRST_TIME_GUIDE.md](results/friend_guide/DISCORD_FIRST_TIME_GUIDE.md)):

1. Close any running stock SlimeVR Server (port `21110` must be free).
2. Run the custom launcher (native local Electron GUI + custom `dist\slimevr.jar`):
   ```bat
   "E:\Development\SlimeVR\SlimeVR-Server\Run_Custom_SlimeVR.cmd"
   ```
   Optional stock-GUI fallback (sideband status/toggle API still served at `http://127.0.0.1:21111/`):
   ```bat
   "E:\Development\SlimeVR\SlimeVR-Server\Run_Custom_SlimeVR.cmd" --stock-gui
   ```
   Or launch/share the zero-trace portable Windows (`SlimeVR-Server\dist\SlimeVR_Custom_Portable\Start_SlimeVR_Beta.cmd` / `SlimeVR_Custom_Portable_0b6adc1a.zip`, `47.34 MiB`, `49,636,016` B, SHA-256 `3d3a0193d147caab2a8da4d8c877da67026f62631e84da9da23c92565b6c0cc4`) or Linux `x64` CachyOS/Arch (`SlimeVR_Custom_Portable_Linux_x64_0b6adc1a.tar.gz`, `156.98 MiB`, `164,610,214` B, SHA-256 `4c47b3743fcf576626248d0457ba8aa1ed52813df5bb81c9e868a01b1ddcc300`) builds. Both isolate Electron + Java via `portable.mjs` and `--user-data-dir`, auto-clone `vrconfig.yml` (proportions preserved, `Filtering = OFF` only on the clone) and `ik_heading_config.yml` (if present), bundle `first_time_setup_robot.gif` (`7,983,771` B) and the `/first-time-setup` wizard inside `app.asar` (`45,007,462` B / `42.92 MiB`, SHA-256 `11584c0c3d3d2cc9033b5f8d26393878ad134513442b28c74152105a4a757297`), route `[200Hz]` and automatic calibration `HighRateRecorder` captures via `SLIMEVR_RECORDER_DIR` into `<unpacked_portable_folder>\recordings\`, connect to SteamVR automatically, and leave host `%APPDATA%` untouched:
   ```powershell
   # Build zero-trace Windows ZIP and/or Linux x64 tar.gz portable packages
   C:\Users\manok\anaconda3\python.exe tools\build_portable_zip.py --target all

   # Mirror unified codebase + datasets to DGX Spark (/home/nikki/Inverse Kinematic Heading Recovery/)
   C:\Users\manok\anaconda3\python.exe tools\sync_to_spark.py --full --status
   ```
3. Recommended SlimeVR setting: keep **`Filtering = OFF` (`none / 0%`)** (now the fresh-install `FiltersConfig` default, while never overwriting existing `vrconfig.yml`) so tracker orientations and `linear_accel` stay `0.00 ms` phase-locked without prediction overshoot (the UI alerts automatically in `Sidebar` `PreviewAlerts` if tracker filtering is enabled). `HighDisturbanceTrackerFilter` (`K9`) defaults to OFF (`poseDisagreementGuardEnabled = false`) and can be enabled per preference in Smart Tracking Settings alongside Master SHARK ON/OFF bypass, Reset All Learned State, and Copy Support Summary.

---

## 2. Record `~200 Hz` `.slimebin` Sessions (`SHARK-HRR-v1`, Privacy-First)

`HighRateRecorder` writes zero-GC privacy-sanitized `SLIMEHR1` / `SHARK-HRR-v1` captures into `SLIMEVR_RECORDER_DIR` / `sessions_highrate\` / `<vrconfig_dir>/recordings`:
- **From the SlimeVR UI:** Click the **`[200Hz]`** pill on the Home `SmartTrackingBar`, or start any calibration (Proportions, Continuous Auto-Mount, First-Time Setup), which automatically runs a dual-sink `autocalib_*` recording capped at `5:00` (`300 s`) and displays a green save banner on pass or fail.
- **From Windows scripts (no restart needed):**
  - Start: `E:\Development\SlimeVR\SlimeVR-Server\Start_HighRate_Record.cmd`
  - Stop: `E:\Development\SlimeVR\SlimeVR-Server\Stop_HighRate_Record.cmd`

Each capture saves `rec_YYYY-MM-DD_HHMMSS.slimebin` (or `autocalib_<proportions|mounting|setup>_*.slimebin`, `32 B` header + `776 B/frame`), privacy-sanitized `.meta.json` (zero PII/HWIDs: strict allowlists for `osFamily`/`deviceModel`/`connectionClass`/`boardClass`/semver `firmwareVersion` and local salted SHA-256 `T1..Tn` tracker IDs), and allowlisted `_resets.jsonl`.

---

## 3. Verification Gates (`SHARK` 11-KPI SIL Bench), `etalon/` Replay & CMU Suites

Use `tools/run_ref_spike_gate.py`, `tools/run_cmu_sil_check.py`, `tools/EtalonReplayRunner.java --calib-eval`, and `tools/run_etalon_check.py` to verify the `28`-capture (`10.5545-hr`, `5,992,214`-frame) corpus against the re-frozen `etalon/baseline_shark_v1.json` (`1,410,258` B, SHA-256 `a9b0abd040bfeb26a349dfdb48d8c274368892b149d15e10db90e5a7ee4dad68`, live Spark self-diff `384/384 UNCHANGED`, `has_regression = false`, `max_abs_delta = 0.0`, byte-exact Windows == Spark parity) and `etalon/baseline_shark_v1_calib.json` (`29,612` B, SHA-256 `19b156095804a21bb718b54ba10513ab07fc4afe0ea6711d848d5a402a2f3e69`, `cv_prop_mean 2.672 -> 2.626%`) on official stable `alpha/v1 @ 0b6adc1a4` + `ref_v3_2`:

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

# Permanent 28/28 (10.5545-hr) .ref.npz v3.2 verifier & 11-KPI continuous SIL diff gate (auto-scales CPU/RAM by default; add --max-speed when idle)
C:\Users\manok\anaconda3\python.exe tools\run_ref_spike_gate.py --all --layout 9
C:\Users\manok\anaconda3\python.exe tools\run_ref_spike_gate.py --all --layout 9 --max-speed
# DGX Spark, from the project directory with its existing .venv
# OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 TORCH_NUM_THREADS=1 .venv/bin/python tools/run_ref_spike_gate.py --all --layout 9 --engine python --max-speed --diff-baseline etalon/baseline_shark_v1.json

# Render dark-theme 1800x1050 verification dashboards into results/
C:\Users\manok\anaconda3\python.exe tools\render_verification_dashboard.py --out-dir results

# Python reference on Windows. Set up and activate the shark_py environment in section 4.
conda activate shark_py
python -m shark_py verify-clean
python -m shark_py calib-eval --sessions-dir sessions_highrate
python -m shark_py cmu-sil --full
python -m shark_py replay --slimebin sessions_highrate\rec_2026-11-30_023041.slimebin --layout 9
python tools\compare_live_vs_reference.py sessions_highrate\rec_2026-11-30_023041.slimebin --layout 9 --engine python
python tools\run_ref_spike_gate.py --all --layout 9 --engine python --max-speed --diff-baseline etalon\baseline_shark_v1.json
```

### Wave 2.5 benchmark at `alpha/v1 @ 0b6adc1a4` + `ref_v3_2`

- **Python replay history.** At `c97d071`, the 97,005-line reference ran the 28-capture Spark corpus in 12.07 minutes, down from 43.80 minutes at `cefc24c`. The next compact array implementation reached 16,281 lines. Compiling the frame loop added explicit module states, reusable work arrays, and replay I/O. See the [porting map](shark_py/PORTING_MAP.md) for the current source layout and the [handoff](HANDOFF.md) for verification results.

- **Gradle + JUnit + GUI + Packaging:** `./gradlew spotlessCheck :server:core:test :server:desktop:test :server:desktop:shadowJar --rerun-tasks --no-daemon --max-workers=1` PASS (**`820 / 821`** JUnit tests = `805/806` `:server:core` across `38` suites incl. `6/6` `Wave25SupportAndAutoCalibTest`, `6/6` `HighRateRecorderTest`, `2/2` `BatchHeapLimit128MTest` all `9` stages incl. `300 s / 60,000`-frame & `23,999`-frame `-Xmx128M` `0.00 MB` retained, `19/19` `Wave2DropInsAndProtocolP0Test`, `18/18` `LivePerArmControllerTrackingTest`, `25/25` `BackgroundReferenceEstimatorTest`, `14/14` `SessionShiftDetectorTest`, `21/21` `AutoHeadingRecoveryTest`, `15/15` `AnalyticalSmoothSpineTest`, `3/3` `PerformanceAndLeakSoakTest` + `15/15` `:server:desktop` across `3` suites incl. `9/9` `IkSidebandServerTest`; `0` fail, `0` err, `1` optional absent-`001619` skip, `0` non-ASCII, Android API 26 clean, `0` hot-path boxing, `0` methods `> 8,000 B`, GUI `pnpm run lint` & `pnpm run build` PASS, Pass-2 & Pass-3 fresh `Model: "pro"` PR `APPROVE` `0 P0 / 0 P1 / 0 P2`); `dist\slimevr.jar` = `29,065,077` B (`27.72 MiB`, `SlimeVR Server 0b6adc1a`, SHA-256 `c1bb3e672739e197b15fbbee2e972d855eb6492d01af708123567466c7808f2c`).
- **50k Tick Soak (`PerformanceAndLeakSoakTest`), Real-Capture Runtime & BgRef Footprint:** **`12.762 us/tick`** steady (`+0.02 MB`) / **`14.958 us/tick`** active-reset (`p95 = 19.2 us`, `p99 = 32.4 us`, `+0.00 MB`, **`0.000000 mm`** max bone stretch - `~2x` faster default active tick with `K9=OFF`), `BackgroundReferenceEstimator` lazy `Arena = 6,800,029 B` / `total = 6,813,547 B` (**`6.4979 MiB <= 6.50 MiB`**, `0 B` growth; `0 B` disabled or `< 6T`), `0 B/tick` ingest (`0.609 us/tick`), and `0 B/slice` solve (`ThreadMXBean`).
- **Batch Calibration & `-Xmx128M` (`--calib-eval --heap-ballast-check`):** **`19 / 19`** real slices PASS (`0` false accepts, `0` false rejects; `cv_prop_mean 2.672 -> 2.626%`), **`15 / 15`** synthetic statures PASS (`1.50..2.00 m` across `-0.15/+0.00/+0.15 m` floor shifts, max `synth_foot_closure_cm = 2.685 cm`), re-frozen as `etalon/baseline_shark_v1_calib.json` (`29,612` B, SHA-256 `19b15609...3e69`), and `-Xmx128M` child JVM with `45.00 MB` live ballast PASS (`1.03 < 6.0 MB`).
- **CMU `120 Hz` SIL (`run_cmu_sil_check.py --full --max-speed`):** **`27 / 27` PASS** (`100.00%` exact passthrough, `0.000 deg` RMSE, `0.000 ms` lag, `0.000 mm` stretch, `3.41 s`).
- **Spark `28/28` Continuous 11-KPI Gate (`10.5545 hr`, `5,992,214` frames, `REF_ALGO_VERSION = "ref_v3_2"`, `ref_algo_hash = b0019e030a70`):** Full `28/28` Spark diff vs Wave 2 (`73ed1f5b4`, `178.16 s`) scored **`27 IMPROVED / 307 UNCHANGED / 18 TRADE-OFF / 32 expected K9=OFF`** (`0` genuine non-`K9=OFF` regressions; `KPI-4`/`KPI-8`/`KPI-10` 100% UNCHANGED, `unexplainedFlips` `1==1`, `unexplained_causal_yaw` `1224->1224`, e.g. `t_rec_w -> 0.000 s`, `023041 R_THIGH->R_SHIN.max -34.30 deg`, `R_FOOT.max -8.46 cm`), cleanly re-frozen as `etalon/baseline_shark_v1.json` (`1,410,258 B`, SHA-256 `a9b0abd0...ad68`; live Spark self-diff **`384/384 UNCHANGED`**, `has_regression = false`, `max_abs_delta = 0.0`, `173.15 s` wall, `28/28` `.ref.npz` HITs, `0` NaNs, `0` lockups, `0.000534 mm` live / `0.000000 mm` ref stretch).
- **Historical `2223b8294` Reference (Pre-Stage 2/3A):** Prior `alpha/v1 @ 2223b8294` also passed `25`-capture Etalon Track 1 OFF (`1522P/47W/47F`, `0` `NON_UPRIGHT_PULL`) & Track 1 ON (`1433P/67W/116F`), `81/81` full-pipeline CMU athletic stress, Track 1 `26/26` (`vecRMSE 1.272..2.550 dpm`), and Track 2 live-JAR suites (`0/9` walk FPR, `84/84` Auto-ID, `45/45` live swaps, `26/26` Mod B GREEN, `32/33` Live E2E).

For single-capture inspection or Gradle Kotlin JUnit suites in `SlimeVR-Server`, use `tools/run_replay_check.py`, `read_highrate_rec.py`, `forensic_reconstruct.py`, `offline_pose_reconstructor.py`, or `compare_live_vs_reference.py`:
```powershell
C:\Users\manok\anaconda3\python.exe tools\run_replay_check.py --latest
C:\Users\manok\anaconda3\python.exe tools\run_replay_check.py --junit-only --junit-full
C:\Users\manok\anaconda3\python.exe tools\compare_live_vs_reference.py sessions_highrate\rec_2026-11-29_004611.slimebin --layout 9
```

---

## 4. Python environment and Replay Viewer

Create the dedicated Windows environment once from the repository root. Its specification selects Python 3.11, Numba and MKL NumPy. Activate it for the Python examples above. DGX Spark uses its existing `.venv` and prebuilt ARM64 wheels. [Windows environment](shark_py/environment.yml) | [Spark requirements](shark_py/requirements.txt)

```powershell
conda env create -f shark_py\environment.yml
conda activate shark_py
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '1'
$env:TORCH_NUM_THREADS = '1'
```

Launch `tools\Launch_SHARK_Replay_Viewer.cmd` to view a recording. The launcher prefers the dedicated environment, sets the library thread limits, and opens the Python engine by default. Select Java in the Viewer to compare against the released JAR. Equalize starts from an offline reference pose at the selected time. The CLI equivalent takes `--slimebin`, `--seed-json` and `--dump-live-pose`.

A normal Python replay uses three threads for one recording. The frame loop runs on the first, the background reference solve runs on the second, and TinyOri inference and swap checks share the third. The library limits above also apply to each process in a Spark `--max-speed` run. Numba uses the package's regular `__pycache__` directories across runs.

The default Python viewer now checks whether a first single-arm heading correction explains the measured hand path better than holding. On full-rate 9-tracker replays with background tracking and recorded arm geometry, it also uses repeated optical hand poses to carry an established arm heading through gaps. The **Signed Yaw Error (Online - Ref)** plot compares the result with the offline reference. On recording `085001` the old right-arm correction reached +11.11 deg; the new replay holds it at 0 deg. [Optical arm-anchor results and limits](results/research/OPTICAL_ARM_ANCHOR_20261205.md)

The standalone comparison and gate tools default to Java. Use `--engine python` for Python, or `--engine diff` in `compare_live_vs_reference.py` for both. Its `--replay-threads` and `--num-threads` options accept 1 or 3 for Python and 1, 2 or 3 for Java. The CLI `python -m shark_py cmu-sil` uses Python by default.

The Java replay tools require JDK 17. Standalone plotting and research tools have additional dependencies in [tools/requirements.txt](tools/requirements.txt).

## 5. Governance, Dashboards, Reports & Next Queued Upgrades

- **Engineering Governance ([engineering_review/](engineering_review/REVIEWER_PLAYBOOK.md)):** [AGENT_BRIEF.md](engineering_review/AGENT_BRIEF.md) (shared team brief & Regression-vs-Unmasking rule), [CHECKLIST.md](engineering_review/CHECKLIST.md) (5-lens audit checklist), & [REVIEWER_PLAYBOOK.md](engineering_review/REVIEWER_PLAYBOOK.md) (Builder -> fresh `Model: "pro"` Reviewer protocol, `< 4 min` final hunk re-review, SHA-256 JAR verification).
- **Dark-Theme Verification Dashboards (`results/`, rendered by [tools/render_verification_dashboard.py](tools/render_verification_dashboard.py)):**
  - [viz_track1_seated_drift.png](results/viz_track1_seated_drift.png) - Track 1 live `232252` trace + `26`-scenario suite
  - [viz_bugs_and_latency.png](results/viz_bugs_and_latency.png) - `200 Hz` latency collapse (`68.5 -> 0.16 ms`) + live VR catches + `234953` stall
  - [viz_track2_onboarding_shift.png](results/viz_track2_onboarding_shift.png) - `SessionShiftDetector` convergence limit + Track 2 scorecard
  - [viz_corpus_spike_gate.png](results/viz_corpus_spike_gate.png) - Continuous live-vs-reference spike gate comparison
- **Permanent `results/research/` Archive:**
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
- **Next Queued Upgrades (`alpha/v2`):**
  1. **Stock `162 Hz` `LegTweaksBuffer` Foot-Sticking Fix:** Unmasked in `c99685053` once replay `dt` matched live `72-160 Hz` VR (`10-24 cm` pins on slow-stepping/uncalibrated segments in `103616`, `095834`, `060149`, `004611`).
  2. ~~**Zero-Alloc `6x6` Cyclic Jacobi & `commons-math3` Hot-Path Consolidation:**~~ **DONE in `5705f9bab`** (`IkMath.cyclicJacobiSymmetric` + `projectToSo3InPlace` + `ZpFilterScratch`, `-99.2%` 1 Hz pose allocs, `0` new `:server:core` deps).
  3. **Pre-Existing Baseline Cleanups & Friends Beta (`blind_heldout`):** Inspect `074153` `Constraint.kt` follow-on flip / `.ref.npz` boundary jumps, check optional Etalon slimming, and run multi-user `6T`/`7T`/`BNO085`/`BMI270` friends beta.

---

## Terminology Updates

- `OnlineStrapSelfID` -> `OnlineTrackerPositionEstimator` (`OnlineTrackerPositionEstimator.kt`, `OnlineTrackerPositionEstimatorTest.kt`).
- `LivePoseDisagreementGuard` -> `HighDisturbanceTrackerFilter` (`HighDisturbanceTrackerFilter.kt`, `HighDisturbanceTrackerFilterTest.kt`).
- Historical logs in `progress.md` / `DEVELOPMENT_STORY.md` and backward-compatible YAML/JSON keys (`savedStrapOffsets`, `strapAdaptationEnabled`, `poseDisagreementGuardEnabled`, `strapSelfId`, `poseDisagreementGuard`, `strap_self_id`) retain their original names for existing saved configs and baseline compatibility.

---

## Building & Running Live VR Server (`SlimeVR-Server`, `alpha/v1`) on Linux

Note that this repository (`SHARK`) is the Python research, replay viewer, and verification workbench. To compile and run the live SlimeVR server with SHARK on Linux, build the companion server fork ([nikki-uwu/SlimeVR-Server](https://github.com/nikki-uwu/SlimeVR-Server/tree/alpha/v1), branch `alpha/v1`):

### Prerequisites
- **Git**
- **JDK 17** (Temurin / OpenJDK 17 - verify `java -version` shows 17, not 21+)
- **Node.js 20+** and **pnpm** (`corepack enable` or `npm install -g pnpm`)

### Build & Run
```bash
git clone --recursive -b alpha/v1 https://github.com/nikki-uwu/SlimeVR-Server.git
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
