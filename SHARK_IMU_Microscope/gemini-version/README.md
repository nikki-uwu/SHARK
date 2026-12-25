# SHARK IMU Microscope - Gemini Edition

Self-contained offline diagnostic package for Microscope v2 across all `17` canonical `autocalib_mounting_*` captures plus paired `rec_2026-12-14_040823` (`18` recordings total, locked canonical `nikki` proportions, zero production edits).

## Where to Start

1. Read [SHARK_IMU_MICROSCOPE_GEMINI.md](SHARK_IMU_MICROSCOPE_GEMINI.md) - start at Section 0 (*Chronological Story of How We Got Here*) and Section 1 (*Plain-English Executive Summary*).
2. Open the 5 final verified figures in `results/plots/`:
   - [fig1_body_map_011126_and_17rec.png](results/plots/fig1_body_map_011126_and_17rec.png) - `011126` spotlight and 17-recording repeatability body map
   - [fig2_shin_planted_vs_swing_reconciliation.png](results/plots/fig2_shin_planted_vs_swing_reconciliation.png) - shin planted-bend vs walking-swing reconciliation and `3-6 Hz` FFT
   - [fig3_arms_gopro_and_raw_vs_filtered.png](results/plots/fig3_arms_gopro_and_raw_vs_filtered.png) - twist-compensated elbow camera, raw vs filtered, and bimodal optical lead
   - [fig4_legs_torso_closure_and_072519.png](results/plots/fig4_legs_torso_closure_and_072519.png) - leg/torso closure, 3D twist, neck-on-chest lever, `072519` reach, shoulder cues
   - [fig5_all17_consistency_and_automount.png](results/plots/fig5_all17_consistency_and_automount.png) - all `17+1` consistency and independent Auto-Mount comparison
3. Stage 1 diagnostic figures live under `results/plots/stage1/`; full reports live under `results/reports/`; JSON outputs live under `results/data/`.

## Directory Layout

- `SHARK_IMU_MICROSCOPE_GEMINI.md` - complete standalone handbook (chronological story, contracts, hardcoded values table, 18-file tables, Auto-Mount comparison, experiment ledger, checks A/B/C, future backlog)
- `scripts/` - clean Python/Java Microscope v2 scripts rewired to write/read inside this folder via relative paths
- `results/plots/` - 5 final PNGs (`fig1`..`fig5`) and `results/plots/stage1/` (9 Stage 1 diagnostic PNGs)
- `results/data/` - 8 core JSON datasets (`results/data/stage1/` holds the 6 small Stage 1 JSONs used by scripts)
- `results/reports/` - `STAGE1_CONTRADICTION_DISSECTION_REPORT.md`, `FINAL_COMPLIANCE_AUDIT.md`, `NIKKI_REQUIREMENTS_CHECKLIST.md`, `verify_checks_abc.md`
- `viewer/` - **archived/legacy** offline HTML oscilloscope viewer (`microscope_oscilloscope_viewer.html` + `build_oscilloscope_viewer.py`); kept strictly separate from the Markdown handbook

## Script-to-Result Map

| Script (`scripts/...`) | What It Computes | Primary Outputs |
|---|---|---|
| `stage1/w1_shin/shin_common.py` | Shared loader, resampling, and geometry helpers for shin dissection | Imported by Stage 1/2/update leg scripts |
| `stage1/w1_shin/run_stage1_shin.py` | Frame-free raw PCB shin test, timing sweep, filter ablation, thigh-leak & `3-6 Hz` jitter | `results/data/stage1/w1_shin_results.json` |
| `stage1/w1_shin/make_plots.py` | Stage 1 shin diagnostic figures | `results/plots/stage1/shin_pcb_and_timing_sweep.png`, `shin_position_body_map.png`, `shin_swing_vs_bend_accel_overlay.png` |
| `stage1/w2_arm/arm_physics_common.py` | Shared loader, linear filter, and frame helpers for arm dissection | Imported by Stage 1/2/update arm scripts |
| `stage1/w2_arm/run_stage1_w2_arm.py` | Full arm-chain & elbow-camera physics dissection (`imu_raw_rot` contract, `tau`, chord cut) | `results/data/stage1/w2_arm_results.json` (+ regenerates excluded `w2_arm_traces.npz`) |
| `stage1/w2_arm/make_plots_w2_arm.py` | Stage 1 arm diagnostic figures (requires `w2_arm_traces.npz`) | `results/plots/stage1/arm_elbow_camera_dissection.png`, `arm_raw_vs_filtered_and_tau.png`, `arm_bidirectional_chain_closure.png` |
| `stage1/w3_closure/step1_inspect_and_segment.py` | Raw contract check and movement segmentation on 5+1 Stage 1 captures | `results/data/stage1/step1_segments.json` |
| `stage1/w3_closure/step2_full_closure_dissection.py` | Full SlimeVR FK closure (`R_hp`, `footShift`, `neckBone` shoulders, 3D swing-twist) | `results/data/stage1/step2_closure_results.json` |
| `stage1/w3_closure/step3_deep_causes.py` | L-vs-R bend asymmetry, vertical budget, neck-on-chest lever, shoulder cues | `results/data/stage1/step3_deep_causes.json` |
| `stage1/w3_closure/step4_verify_edges.py` | Upper-torso lever, lateral roll, single-leg kick scale, raw-vs-adj constancy | `results/data/stage1/step4_edges.json` |
| `stage1/w3_closure/make_plots.py` | Stage 1 closure diagnostic figures | `results/plots/stage1/closure_lr_leg_asymmetry_breakdown.png`, `closure_bilateral_knees_and_twist3d.png`, `closure_neck_chest_and_shoulders.png` |
| `stage2/run_stage2_legs.py` | Closed-loop all-18 lower-body multi-pass solver (3 shin models, asymmetry, paired transfer) | `results/data/legs_all17.json` |
| `stage2/run_stage2_arms_torso_all18.py` | Closed-loop all-18 upper-body & arms solver (free `d_eff`, `L_ch`, diagnostic `tau`, spikes) | `results/data/arms_torso_all17.json`, `results/reports/stage2_arms_torso_summary.md` |
| `stage2/make_fig2_final.py` | Final shin reconciliation figure | `results/plots/fig2_shin_planted_vs_swing_reconciliation.png` |
| `stage2/make_fig3_arms.py` | Final arms GoPro & raw-vs-filtered figure (requires `w2_arm_traces.npz`) | `results/plots/fig3_arms_gopro_and_raw_vs_filtered.png` |
| `am_runner/AmRunner.java` | Standalone Java runner calling `SlimeVR-Server/dist/slimevr.jar` (`82cbc6d84`) with locked `nikki` proportions | `results/data/automount_all17_raw.json` (passed output path on CLI) |
| `stage3/verify_am_parity.py` | Float32 parity check of `automount_all17_raw.json` against prior external AM reference dumps | `results/data/am_parity_check.json` |
| `merge_and_compare_all17.py` | Merges Stage 2 legs + arms/torso and computes apples-to-apples Stage 3 vs Auto-Mount metrics | `results/data/all17_unified_results.json`, `results/data/all17_vs_automount.json` |
| `plots/make_stage4_plots.py` | Final publication-grade body map, closure, and all-17 consistency figures | `results/plots/fig1_body_map_011126_and_17rec.png`, `fig4_legs_torso_closure_and_072519.png`, `fig5_all17_consistency_and_automount.png` |
| `update_checks/check_a_ankle_knee.py` | Check A: ankle-pivot-back, `footShift`, floating-floor, and thigh-free knee reconciliation | `results/data/check_a_results.json` |
| `update_checks/check_b_011126_pelvis_verify.py` | Check B detail: `011126` pelvis local-mount vs room-yaw matrix check | `results/data/check_b_011126_pelvis_verify.json` |
| `update_checks/check_b_and_table.py` | Check B corpus: 17-primary AM rightward tendency and upper-arm axial yaw ref check | `results/data/check_b_and_table.json` |
| `update_checks/check_c_062741_arms.py` | Check C: `062741` bent-elbow reach (`17` vs `13.46 cm`) and fast-curl chord cut | `results/data/check_c_results.json` |
| `update_checks/check_followup.py` | Follow-up precision checks locking Checks A, B, C, `051622` spike, and `072519` reach | `results/data/check_followup.json` |

## How to Re-Run

Use the `shark_py` conda environment (has `numpy`, `scipy`, `matplotlib`). Scripts read the original `.slimebin` captures and `etalon/user_proportions.json` plus `tools/read_highrate_rec.py` from their existing workspace locations (never modified), and read/write all Microscope outputs inside this `gemini-version/` folder:

```powershell
$py = "<conda_dir>\envs\shark_py\python.exe"
# Stage 1 (optional - JSONs are already packaged in results/data/stage1/)
& $py scripts/stage1/w1_shin/run_stage1_shin.py
& $py scripts/stage1/w2_arm/run_stage1_w2_arm.py   # also regenerates w2_arm_traces.npz (excluded for size)
& $py scripts/stage1/w3_closure/step1_inspect_and_segment.py
& $py scripts/stage1/w3_closure/step2_full_closure_dissection.py
& $py scripts/stage1/w3_closure/step3_deep_causes.py
& $py scripts/stage1/w3_closure/step4_verify_edges.py

# Stage 2 (closed-loop all 18 recordings)
& $py scripts/stage2/run_stage2_legs.py
& $py scripts/stage2/run_stage2_arms_torso_all18.py

# Merge + Stage 3 comparison (uses packaged results/data/automount_all17_raw.json)
& $py scripts/merge_and_compare_all17.py

# Final figures
& $py scripts/stage2/make_fig2_final.py
& $py scripts/stage2/make_fig3_arms.py   # run run_stage1_w2_arm.py first to generate w2_arm_traces.npz
& $py scripts/plots/make_stage4_plots.py
```

Notes:
- `w2_arm_traces.npz` (~19 MB) is intentionally excluded to keep this package lean; re-running `scripts/stage1/w2_arm/run_stage1_w2_arm.py` regenerates it at `results/data/stage1/w2_arm_traces.npz`.
- `stage2/run_stage2_legs.py` and `stage2/run_stage2_arms_torso_all18.py` keep the original disk paths of all 18 `.slimebin` captures unchanged (3 captures reside under external archive capture folders outside this package).
- `stage3/verify_am_parity.py` compares `results/data/automount_all17_raw.json` against historical external Auto-Mount reference dumps on disk.
- `viewer/` contains the archived legacy offline HTML oscilloscope viewer (`microscope_oscilloscope_viewer.html` is self-contained and opens directly in any browser) and its original builder script (`build_oscilloscope_viewer.py`); it is separate from `SHARK_IMU_MICROSCOPE_GEMINI.md`.
