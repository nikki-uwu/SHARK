# SHARK - State-space Heading, Alignment & Rigid Kinematics (`alpha/v1`)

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

If you try it and it helps your tracking, I'm super happy. If you have suggestions, want to report a problem, want to work on it, or just want to yap, the easiest way to reach me is on the SlimeVR Discord server - just search for **Nikki**, feel free to ping me or send a message. Again, it's open source, so do whatever you want with it.

---

## Instructions & Technical Overview

Companion server fork: [nikki-uwu/SlimeVR-Server (`alpha/v1`)](https://github.com/nikki-uwu/SlimeVR-Server/tree/alpha/v1)

Custom physics-based heading recovery, `0.000000 mm` rigid 3D Cosserat smooth spine IK (`M2c`), coupled seated and lying 3D PCB yaw-drift pre-compensation (`SeatedLyingDriftEstimator`), causal `0 ms` `K9_Final` V2 multi-body `SO(3)` disturbance-observer Kalman filter (`HighDisturbanceTrackerFilter`), coupled causal online mounting adaptation (`OnlineMountingEstimator`), online yaw-aligned 3D tracker position estimator (`OnlineTrackerPositionEstimator` with anatomical cold strap priors, `zpSVF4` warm-start, co-moving torso SNR + causal quiet BCLS noise debiasing), unified `200 Hz` First-Time Setup onboarding (`FirstTimeSetupCalibrator`, `BlindTrackerAutoId`, `LiveSwapMonitor`, `FirstTimeSetupPage.tsx`), active-motion strap-shift detector (`SessionShiftDetector` + `PreviewAlerts`), `LegTweaks` seated knee overshoot guard (`isNonStandingPosture()`), true 3D skin preview offsets (`IkHeadingManager.makeVisual()`), continuous auto mounting reset (`160-200 Hz` zero-phase `filtfilt` + `zpSVF4` + guarded walk, planar thigh fallback, and bent-elbow `p_hand` XYZ arm mounting), zero-prereq Proportions v2, playspace recenter guard, and `~200 Hz` zero-GC recording stack for `SlimeVR-Server` (`alpha/v1`, branched cleanly off `v21.1.0`).

Stock SlimeVR (`C:\Program Files (x86)\SlimeVR Server\`), `%APPDATA%\dev.slimevr.SlimeVR\vrconfig.yml`, and SolarXR (`ws://localhost:21110`) remain untouched by default; custom UI toggles and learned 3D strap/mounting offsets live in sibling `%APPDATA%\dev.slimevr.SlimeVR\ik_heading_config.yml`.

---

## Folder Layout

| Path | Purpose | Size |
|---|---|---:|
| [sessions_highrate/](sessions_highrate/) | Preserved `~200 Hz` `.slimebin` + `.meta.json` + `_resets.jsonl` hardware captures (`25` curated `9.70-hr` / `5,495,696`-frame `etalon/` captures + extra captures) | ~4.01 GiB |
| [data/cmu_mocap/](data/cmu_mocap/README.md) | **Permanent retained dataset**: commercial-safe **CMU Graphics Lab Motion Capture Database** in `120 Hz` BVH format (`2,548` skeletal clips across `113` subjects, `~9.87 hr`, Bruce Hahne 2010 `cmuconvert-mb2` via [una-dinosauria/cmu-mocap](https://github.com/una-dinosauria/cmu-mocap), unrestricted research & commercial use) | ~3.01 GiB |
| [etalon/](etalon/README.md) | Golden `9.70-hr` labeled regression suite (`25` curated captures `095645`..`004611`, `5,495,696` frames, `0` drops, `66` resets; `events.csv` `808` events `E001..E808`, `events_extended.csv` `1,384` events `E001..E1384`, `timeline_all.csv` `3,498` segments; `baseline_9fd1c1ca.json`, `baseline_7760ee69.json`, `baseline_f322ccf0.json`, `MORNING_REPORT_20261125.md`, `proposals/`) | ~4.5 MiB |
| [engineering_review/](engineering_review/REVIEWER_PLAYBOOK.md) | Permanent 5-lens IK audit checklist ([CHECKLIST.md](engineering_review/CHECKLIST.md)) & two-stage Builder -> fresh `Model: "pro"` Reviewer playbook ([REVIEWER_PLAYBOOK.md](engineering_review/REVIEWER_PLAYBOOK.md)) | ~21 KB |
| [tools/](tools/) | Replay, `120 Hz` CMU SIL gate, offline 18-bone reference (`ref_algo_hash = 22aad7e7f5c1`), whole-skeleton comparator, continuous `25/25` spike gate, dark-theme verification dashboard generator (`render_verification_dashboard.py`), forensic X-ray, MoCap simulator, Windows/Linux portable packager (`--target windows|linux|all`), DGX Spark mirror, visuals & training tools | ~2.3 MiB |
| [results/](results/) | Four dark-theme `1800x1050` verification dashboards (`viz_track1_seated_drift.png`, `viz_bugs_and_latency.png`, `viz_track2_onboarding_shift.png`, `viz_corpus_spike_gate.png`), permanent [results/research/](results/research/) consolidation & control-theory roadmap reports, [results/friend_guide/](results/friend_guide/DISCORD_FIRST_TIME_GUIDE.md), showcase GIFs & plots | ~40.6 MiB |
| [backups/](backups/) | SHA256-verified `analytical_smooth_spine_1d_sig28/` (SHA-256 `645d9c2f...34dd`) + `rigid_pip_9imu_v3/` + `vrconfig_backup_20261123_0308.yml` | ~7.3 MiB |
| [HANDOFF.md](HANDOFF.md) | 60-second master technical handoff for `alpha/v1 @ 2223b8294` (state, architecture, decision tree, scorecards, artifacts, next queued upgrades) | - |
| [CODE_MAP.md](CODE_MAP.md) | Exact symbol & line-number anchor map across `:server:core` / `:server:desktop` / `gui/` / `tools/` / `engineering_review/` / `results/` verified at `2223b8294` | - |
| [DEVELOPMENT_STORY.md](DEVELOPMENT_STORY.md) | Plain-English narrative of how `alpha/v1` evolved | - |
| [LESSONS_LEARNED.md](LESSONS_LEARNED.md) | Hard engineering laws, failed experiments, physical limits, and working pillars through `2223b8294` | - |
| [progress.md](progress.md) | Chronological project log from Phase 0 through Phase 26 (`2223b8294`) | - |

---

## 1. Launch Custom `SlimeVR-Server` (`alpha/v1 @ 2223b8294`)

Released HEAD `2223b8294` (`SlimeVR Server 2223b829`) is verified green across all local and DGX Spark gates and ready for live VR and friend testing (see [DISCORD_FIRST_TIME_GUIDE.md](results/friend_guide/DISCORD_FIRST_TIME_GUIDE.md)):

1. Close any running stock SlimeVR Server (port `21110` must be free).
2. Run the custom launcher (native local Electron GUI + custom `dist\slimevr.jar`):
   ```bat
   "E:\Development\SlimeVR\SlimeVR-Server\Run_Custom_SlimeVR.cmd"
   ```
   Optional stock-GUI fallback (sideband status/toggle API still served at `http://127.0.0.1:21111/`):
   ```bat
   "E:\Development\SlimeVR\SlimeVR-Server\Run_Custom_SlimeVR.cmd" --stock-gui
   ```
   Or launch/share the zero-trace portable Windows (`SlimeVR-Server\dist\SlimeVR_Custom_Portable\Start_SlimeVR_Beta.cmd` / `SlimeVR_Custom_Portable_2223b829.zip`, `46.97 MiB`, `49,248,431` B, SHA-256 `C73BBB9D002A7DCE1EBBE792B7EEFE5C5D997C5B5314CEC4502407EF788DFA97`) or Linux `x64` CachyOS/Arch (`SlimeVR_Custom_Portable_Linux_x64_2223b829.tar.gz`, `156.62 MiB`, `164,223,516` B, SHA-256 `0FCC35BD4F049BD0B4CC0096519277E0918F51F5A609C01A09426000FB763203`) builds. Both isolate Electron + Java via `portable.mjs` and `--user-data-dir`, auto-clone `vrconfig.yml` (proportions preserved, `Filtering = OFF` only on the clone) and `ik_heading_config.yml` (if present), bundle `first_time_setup_robot.gif` (`7,983,771` B) and the `/first-time-setup` wizard inside `app.asar` (`44,989,766` B), route `[200Hz]` `HighRateRecorder` captures via `SLIMEVR_RECORDER_DIR` into `<unpacked_portable_folder>\recordings\`, connect to SteamVR automatically, and leave host `%APPDATA%` untouched:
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

## 3. Verification Gates (`SHARK` Stage 1 SIL Bench), `etalon/` Replay & CMU Suites

Use `tools/run_etalon_check.py`, `tools/run_ref_spike_gate.py`, and `tools/run_cmu_sil_check.py` to verify the `27`-capture (`9.81-hr`, `5,561,887`-frame) corpus against frozen `etalon/baseline_shark_v1.json` + `etalon/baseline_shark_v1_calib.json` (`alpha/v1` froze at `1dc83fb63` / `v21.1.0-shark-alpha1`; `SHARK` `main @ c472e58` Stage 1 is complete, while `alpha/v2` Stage 2 is currently uncommitted and NOT FIXED / blocked at the Spark `27/27` 11-KPI diff gate):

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

# Permanent 27/27 (9.81-hr) .ref.npz v2 verifier & 11-KPI continuous SIL diff gate (auto-scales CPU/RAM by default; add --max-speed when idle)
C:\Users\manok\anaconda3\python.exe tools\run_ref_spike_gate.py --all --layout 9
C:\Users\manok\anaconda3\python.exe tools\run_ref_spike_gate.py --all --layout 9 --max-speed
# DGX Spark commands (auto-scaled default or --max-speed):
# .venv/bin/python tools/run_ref_spike_gate.py --all --layout 9 --diff-baseline
# .venv/bin/python tools/run_ref_spike_gate.py --all --layout 9 --diff-baseline --max-speed

# Render dark-theme 1800x1050 verification dashboards into results/
C:\Users\manok\anaconda3\python.exe tools\render_verification_dashboard.py --out-dir results
```

> **Note (`2026-11-29`):** Historical scorecard below reflects `alpha/v1 @ 2223b8294` (`25`-capture run). `alpha/v1` subsequently froze at `1dc83fb63` (`v21.1.0-shark-alpha1`) with `27`-capture `etalon/baseline_shark_v1.json` + `etalon/baseline_shark_v1_calib.json` (`19/19` real, `15/15` synth, `-Xmx128M` PASS).

### Summary Scorecard at `alpha/v1 @ 2223b8294` (Historical)

- **Gradle + JUnit + GUI:** `./gradlew spotlessApply spotlessCheck :server:core:test :server:desktop:test :server:desktop:shadowJar --rerun-tasks --no-daemon --max-workers=1` PASS (`678 / 678` JUnit tests, `0` failures/errors/skips, `0` non-ASCII diff bytes); `dist\slimevr.jar` = `28,675,168` B (`SlimeVR Server 2223b829`, SHA-256 `890969B5FC4D2F2A2DC7391EC2BA6908FABBF338F9A5CB77E3D205C289791A3B`); `pnpm run lint && pnpm run build` PASS (`0` warnings).
- **50k Tick Soak (`PerformanceAndLeakSoakTest`):** **`24.022 us/tick`** steady (`0.00 MB`) / **`26.124 us/tick`** active-reset (`+0.01 MB`) inside single-JVM `678`-test run; **`21.518 us/tick`** steady (`DisabledShortCircuit = 0.037 us/tick`) / **`25.910 us/tick`** active-reset standalone (`5b1a5f328`), `0.000000 mm` max bone stretch.
- **Spark `25/25` Continuous Spike Gate (`9.70 hr`, `5,495,696` frames):** **`orig22 = 5,577`** anom (`-56` vs `f6d456dfc` `5,633`, `-22` vs `5b1a5f328` `5,599`), **`all25 = 6,405`** anom, `0` NaNs, `0` IK flips, `0` lockups, `0` unexplained Top-1 spikes, `0.000541 mm` max live stretch (`4` unchanged `060149 E360` spikes, `48` stock `Constraint.kt` flips).
- **Spark `25`-Capture (`50`-Run, `1,616`-Event) Etalon Gate:**
  - **Track 1 OFF (`probe.seated=false`):** **`1522 PASS / 47 WARN / 47 FAIL`** (`9T: 760/24/24`, `6T: 762/23/23`), **`NON_UPRIGHT_PULL = 0`**, `0` NaNs/slips/recenters, max stretch `0.000292 mm` (`shared12`: `324P/16W/12F` vs `baseline_9fd1c1ca` `320P/20W/12F`).
  - **Track 1 ON (default):** **`1433 PASS / 67 WARN / 116 FAIL`** (`9T: 716/32/60`, `6T: 717/35/56`), **`NON_UPRIGHT_PULL = 65`** (expected `0.2..6.1 deg` Track 1 seated/lying pre-compensation under Etalon's legacy `|dApp| <= 0.5 deg` upright assertion), `0` NaNs/slips/recenters, max stretch `0.000292 mm`.
- **Spark `120 Hz` CMU SIL (`27/27`) & Full-Pipeline CMU Athletic Stress (`81/81`):** `27 / 27` SIL PASS (`100.00%` exact passthrough, `0.000 deg` RMSE, `0.000 ms` lag, `0.000 mm` stretch); `81 / 81` athletic safety PASS (`0` crashes, `0` NaNs across `54` bones, `<= 0.000176 mm` stretch, `0/81` `LiveSwap` FP, `0.000 deg` `SeatedDrift` & `OnlineMounting`, `<= 1.101 deg` `AutoHeading`; `2` non-blocking `SessionShiftDetector` diagnostics on `13_04` `24.6..26.6 deg` & `142_01` Reg C `18.5 deg`).
- **Spark Track 1 (`26/26`) & Track 2 Live-JAR Suites:** Track 1 **`26 / 26` PASS** (`vecRMSE 1.272..2.550 dpm`, `C^0` sit-stand `<= 0.0501 deg`, `<= 0.000275 mm` stretch, `25/26` end `8/8` GREEN); Track 2: `0/9` clean-walk `SessionShiftDetector` FPR, `84/84` `BlindTrackerAutoId`, `0/18` batch + `0/9` live swap FP & `45/45` live swap exact, `26/26` Module B GREEN at Apply (`060149` `4.37 -> 1.54 deg`), `0/48` clean-walk transl FPR, `103616 p_hand` `3.83 / 4.33 deg`, `32/33` Live E2E (`0.000151 mm` stretch).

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

- **Engineering Governance ([engineering_review/](engineering_review/REVIEWER_PLAYBOOK.md)):** [CHECKLIST.md](engineering_review/CHECKLIST.md) (5-lens audit checklist) & [REVIEWER_PLAYBOOK.md](engineering_review/REVIEWER_PLAYBOOK.md) (Builder -> fresh `Model: "pro"` Reviewer protocol & `< 4 min` final hunk re-review).
- **Dark-Theme Verification Dashboards (`results/`, rendered by [tools/render_verification_dashboard.py](tools/render_verification_dashboard.py)):**
  - [viz_track1_seated_drift.png](results/viz_track1_seated_drift.png) - Track 1 live `232252` trace + `26`-scenario suite
  - [viz_bugs_and_latency.png](results/viz_bugs_and_latency.png) - `200 Hz` latency collapse (`68.5 -> 0.16 ms`) + live VR catches + `234953` stall
  - [viz_track2_onboarding_shift.png](results/viz_track2_onboarding_shift.png) - `SessionShiftDetector` convergence limit + Track 2 scorecard
  - [viz_corpus_spike_gate.png](results/viz_corpus_spike_gate.png) - Continuous live-vs-reference spike gate comparison
- **Permanent `results/research/` Archive:**
  - [TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md](results/research/TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md) - Consolidated `f6d456dfc..2223b8294` verification, runtime optimization, PR review, and `25`-capture Spark gate report.
  - [CONTROL_THEORY_HEADING_BIAS_RESEARCH.md](results/research/CONTROL_THEORY_HEADING_BIAS_RESEARCH.md) - Control-theory audit & Rank 1 `Unified 5x5 ESKF` roadmap.
  - [PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md](results/research/PROPORTIONS_FLOOR_OBSERVABILITY_AUDIT_20261129.md) - Proportions v2 `1dc83fb63` Jacobian SVD nullspace proof, `27`-capture Guardian floor forensics, `1,495`-run corpus sweep, `503`-case CMU `148..198 cm` audit, and Sus-Floor ROC design.
  - [CONTINUOUS_KALMAN_KPI_EVAL_DESIGN_20261129.md](results/research/CONTINUOUS_KALMAN_KPI_EVAL_DESIGN_20261129.md) - `11`-KPI continuous Radar/Kalman evaluation & frozen-baseline diff gate blueprint (`SLIMELV2` + `IkHeadingManager` parity + `.ref.npz` v2 fixes).
  - [SEATED_LYING_DRIFT_SUBSPACE_STUDY.md](results/research/SEATED_LYING_DRIFT_SUBSPACE_STUDY.md), [UX_ONBOARDING_RECOVERABILITY_STUDY.md](results/research/UX_ONBOARDING_RECOVERABILITY_STUDY.md), [ZERO_SETUP_FEASIBILITY_STUDY.md](results/research/ZERO_SETUP_FEASIBILITY_STUDY.md), [ARM_CONTROLLER_HANDTRACK_MOUNTING_103616.md](results/research/ARM_CONTROLLER_HANDTRACK_MOUNTING_103616.md), plus `K9_FINAL_*`, `M5_*`, `SOTA_*`, `WHOLE_SYSTEM_UPGRADE_AUDIT.md`, `SPARK_OFFLOAD_REPORT.md`, and `PACKAGING_OPTIONS.md`.
- **Legacy Audits & Showcase GIFs (`results/`):** [alpha_v1_verification_report.md](results/alpha_v1_verification_report.md), [independent_review_verification_20261124.md](results/independent_review_verification_20261124.md), [slimevr_pr_style_guide.md](results/slimevr_pr_style_guide.md), [offline_pose_reconstruction_strap_wobble.gif](results/offline_pose_reconstruction_strap_wobble.gif), [cmu_mocap_2x4_showcase.gif](results/cmu_mocap_2x4_showcase.gif), [system_architecture_signal_flow.png](results/system_architecture_signal_flow.png), [demo_heading_knobs_recovery.gif](results/demo_heading_knobs_recovery.gif), [showcase_4moves_3d_trackers.gif](results/showcase_4moves_3d_trackers.gif).
- **Next Queued Upgrades:**
  1. **Unified `5x5` Downstream ESKF (`[theta, b_pcb, d_walk]`):** Replace cumulative `phi_pcb`/`c_0` regression with Cao-Schwartz directional forgetting, `10-15 s` Hann quiet blocks + Cauchy IRLS, Brink PSKF post-hold spike protection, Winsorized CUSUM directional jump boost, and output-only Spike-and-Slab shrinkage (`HOLD` + seated continuity; see [CONTROL_THEORY_HEADING_BIAS_RESEARCH.md](results/research/CONTROL_THEORY_HEADING_BIAS_RESEARCH.md)).
  2. **Continuous Post-GREEN `u_hat` Strap Adaptation:** Informed by `004611` mid-session strap placement shifts (`+1.34 cm` thigh, `+1.13/+2.30 cm` left arm).
  3. **Batch `commons-math3` Consolidation:** Cleanly unify offline/calibration matrix decomposition paths.

---

## Terminology Updates

- `OnlineStrapSelfID` -> `OnlineTrackerPositionEstimator` (`OnlineTrackerPositionEstimator.kt`, `OnlineTrackerPositionEstimatorTest.kt`).
- `LivePoseDisagreementGuard` -> `HighDisturbanceTrackerFilter` (`HighDisturbanceTrackerFilter.kt`, `HighDisturbanceTrackerFilterTest.kt`).
- Historical logs in `progress.md` / `DEVELOPMENT_STORY.md` and backward-compatible YAML/JSON keys (`savedStrapOffsets`, `strapAdaptationEnabled`, `poseDisagreementGuardEnabled`, `strapSelfId`, `poseDisagreementGuard`, `strap_self_id`) retain their original names for existing saved configs and baseline compatibility.
