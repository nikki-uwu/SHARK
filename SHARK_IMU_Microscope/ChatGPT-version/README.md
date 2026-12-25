# SHARK IMU microscope · ChatGPT edition

**Start with the [complete handbook](SHARK_IMU_MICROSCOPE.md).** It follows one fixed mounting and one sensor center per tracker through 17 Auto-Mount recordings, then tests alternative explanations. It includes all 153 board comparisons, the later knee and arm studies, the full methods and the rejected trials.

The study uses December 2026 recordings, the revision 3 fixed-attachment reconstruction, offline reference `ref_v5` (source hash prefix `52de526ffc6b`) and companion server `alpha/v2` at `82cbc6d84`. This folder is the ChatGPT edition. The sibling Gemini investigation uses some different assumptions and coordinate frames.

**Private source material.** Keep `results/data/source-captures/` local. It contains recovery copies of the five non-library recording triplets. The repository excludes `.slimebin` recordings from Git. That rule alone does not exclude the adjacent metadata and reset logs. Review all personal inputs and derived motion before any future publication. Do not share the private folder.

## 23 December 2026 | What the motion can tell us

**[23 practical answers by observation](results/evidence-review/answers.md)** | **[What worked on human volunteers](results/evidence-review/human-results.md)**

[Read the complete evidence review](results/evidence-review/SHARK_MICROSCOPE_EVIDENCE_REVIEW.md) | [Choose a chapter](results/evidence-review/README.md) | [Follow the investigation from 21 December](results/evidence-review/HANDOFF.md)

Why does the left leg appear higher? Can a rigid grip still move the controller sideways? Why can every tracker pass while room direction is uncertain? The review compares both microscope reports with published work and separates the observations from proposals for independent checks.

## Unified Calibration V3

[See what worked in the isolated Kotlin trial](results/unified-v3/README.md) | [Read the proposed design](results/unified-v3/DESIGN.md) | [Inspect the diagnostics](results/unified-v3/DIAGNOSTICS.md) | [Reproduce the experiment](scripts/unified-v3/README.md)

The chest change reduced the rightward turn during one diagonal reach. The knee change brought most thigh headings closer together but increased the shin difference in 11 of 17 recordings. The study also shows why all nine trackers can pass calibration after one bend while heading remains uncertain.

## 22 December 2026 · Auto-Mount follow-up

After fixing one mounting per tracker in the microscope, we replayed the same 17 recordings to trace where the apparent rightward turn entered calibration. The fitted body was right of the quiet headset in 11 recordings. Relative to the resting hands or the direction of the bend, that tendency was much less consistent. One difference repeated in every file. The right thigh pointed farther right than the left. The follow-up separates the common turn from that split, shows how the bend and travel influenced each and checks what was recorded after calibration where the data allow it.

[Open the Auto-Mount report](results/auto-mount/README.md) · [Compare the 17 recordings](results/auto-mount/kb/reference.png) · [Read the recorded-pose checks](results/auto-mount/kb/NOTES.md) · [Open the study ZIP](results/auto-mount/SHARK_AUTO_MOUNT_STUDY.zip) · [Reproduce the diagnostics](scripts/auto-mount/README.md)

The Auto-Mount chapter and its ZIP are separate from the original handbook. The 17 baseline records, earlier reading ZIP and historical display data are unchanged. That ZIP contains the first Auto-Mount report, figures, selected tables and reference notes. Extract it as a complete folder before opening `README.md`.

**Follow-up contact test.** On the same 17 recordings, recovering the shins and requiring exact ankle contact during the verified bends turned the hip farther right in every file. The median thigh split remained close to the ordinary calibration. [Open the report](results/auto-mount/shin-lock/README.md) · [See the paired plot](results/auto-mount/shin-lock/paired.png) · [Compare the trials](results/auto-mount/shin-lock/TRIALS.md) · [Both Auto-Mount studies](results/auto-mount/INDEX.md)

## Open a file directly

The links here open ordinary files from the beginning. They work without a section jump. In the complete handbook, use Find for the exact text in the last column if your reader does not follow internal links.

| What you want | Open | Find in the handbook |
|---|---|---|
| Inspect signals and poses in the earlier interactive display | [Open the HTML file](viewer/SHARK_IMU_Microscope_17_Constrained.html) | The historical display predates revision 3. |
| A new recording, step by step | [Operator procedure](results/OPERATOR_PROCEDURE.md) | `Start with a new recording` |
| Everything tried, including small effects and failed checks | [Method and test ledger](results/METHOD_AND_TEST_LEDGER.md) | `Method and test ledger` |
| Constants, sources, assumptions and how to challenge them | [Numerical assumptions and controls](results/NUMERICAL_ASSUMPTIONS_AND_CONTROLS.md) | `What the three implementations assume` or `Offline reconstruction settings` |
| A specific calibration | [Complete handbook](SHARK_IMU_MICROSCOPE.md) | `Recording 011126` or another six-digit ID |
| The full illustrated text on another machine | [Reading ZIP](results/SHARK_IMU_MICROSCOPE.zip) | Extract the whole ZIP, then open `SHARK_IMU_MICROSCOPE.md` |

### Start with the pictures

| Question | Figure | Find in the handbook |
|---|---|---|
| Where did each tracker sit in 011126? | [Nine-board map](results/figures/01_011126_board_placement.png) | `Placement on 011126` |
| If the shin offset is fixed, where should the knee be? | [Side view](results/figures/02_062741_knee_sites.png) and [thigh reserved for comparison](results/figures/05_062741_common_height.png) | `Recovering the knee on 062741` |
| How far forward and how far outward? | [Two projections of the same stance](results/figures/06_knee_directions_17.png) | `Knee direction across recordings` |
| When do the shin predictions separate? | [First swings and reverse test](results/figures/07_062741_shin_transfer.png) | `Where the offset fails on 062741` |
| What did the diagonal reach change? | [Head, chest, waist and hip](results/figures/10_072519_diagonal_reach.png) | `What the bends tell us about the torso` |
| Why does a controller return along a vertical line? | [Two views of one arm](results/figures/11_062741_elbow_return.png) and [native acceleration](results/figures/14_arm_native_acceleration.png) | `Read the vertical return on 062741` |
| Does speed change the observed arc? | [Slow rise and fast curl](results/figures/15_074143_curl_speed.png) | `Why a fast curl can look less radial` |

## What survives in this folder

The handbook and its three separate chapter copies are readable with any text editor. A Markdown reader with tables and local images provides the intended layout. The reading ZIP contains these four documents and the 15 figures under their relative paths. It excludes the separate analysis collections and the interactive display.

**Revision 3 is the baseline.** The 17 individual records keep their original reported positions and rotations. The later alternatives test other possible shaft directions, starting ankle sites, filters and controller assumptions. A small fitted residual cannot independently establish exactly where a case touched skin. The quiet headset, the chosen room axes and anatomical forward are distinct references. A fixed ankle pivot in a verified bend is an imposed condition above the sole. In a new recording identify each actual contact before imposing it.

| Collection | What it contains |
|---|---|
| [Numerical results](results/data/README.md) and [inventory](results/data/inventory.csv) | Per-recording tables, movement windows, residuals, fit alternatives and stored numerical outputs. Use the inventory to locate a logical filename mentioned in the handbook. |
| [Analysis sources and restoration guide](scripts/README.md) | Experimental scripts, [source inventory](scripts/manifest.csv), dependencies and the procedure for rebuilding the working layout in a fresh directory. |
| [Open the interactive display](viewer/SHARK_IMU_Microscope_17_Constrained.html) | The single HTML file opens directly in a browser in dark mode. Use **Light** in the recording bar to switch. Its physical pane predates the fixed-attachment revision and its later knee-direction checks. Use the saved handbook figures and results for those estimates. |

### Open the measurements

For the baseline, see [all 153 paired mounting and position estimates](results/data/tree/scratch/nikki_scope_22/scope17/fixed/body/slots.csv), [the 17 standing-heading comparisons](results/data/tree/scratch/nikki_scope_22/scope17/fixed/geometry/heading.csv) and [the matched pose checks](results/data/tree/scratch/nikki_scope_22/scope17/fixed/body/fair.csv). Keep the six-digit recording ID as text when opening CSVs. The table columns use different coordinate frames, documented in the handbook under **Reading the tables**.

For the additional tests, see [062741 fitted knee and pivot directions](results/data/tree/scratch/nikki_scope_22/scope17/fixed/knee062741/places.csv), [comparison without fitting the thigh direction](results/data/tree/scratch/nikki_scope_22/scope17/fixed/knee_independent/common.csv), [the 17-file geometry alternatives](results/data/tree/scratch/nikki_scope_22/scope17/fixed/geometry/summary.csv), [fast and slow arm matches](results/data/tree/scratch/nikki_scope_22/scope17/fixed/fastarms/pairs.csv) and [the separate contact checks](results/data/tree/scratch/nikki_scope_22/scope17/fixed/assumptions/contacts.csv).

### Which analysis family produced a result?

Within the archived study, recording IDs use the original six-digit times. Search the inventories by the short path or by the time including any leading zero. The research project was `nikki_scope_22`. Its final study root is `scope17/fixed`. For example, the first place to look for the nine boards is `body/slots.csv` in that study root.

| Family | Role |
|---|---|
| `latest`, `withheld`, `joint22` | Establish raw inputs and anchors, run the matching calibration, hold out whole movements, and distinguish mounting from room alignment. |
| `scope17/model`, `signal`, `legs`, `arms` | Assemble the earlier all-motion initialization, native signal checks, functional axes, contact candidates and local sensor vectors. |
| `physicallegs`, `physicalarms`, `lowerfollowup`, `armfollowup`, `cross_*` | Reconstruct the earlier planted and reverse paths, compare motion and timing, and expose alternative lever conventions. These are historical steps. |
| `fixed/body`, `fixed/arm`, `fixed/arm/native` | Fit one board position and rotation per wear, audit acceleration and pose residuals, and compare the matched Auto-Mount exports. |
| `fixed/editor`, `fixed/independent` | Cross-check shin offsets across gestures and dates, compare native signals, inspect the board-normal sign without room yaw, and assemble figures and chapters. |
| `fixed/knee062741`, `fixed/knee_independent` | Solve the knee direction with locked lengths, compare one fitted body against the thigh, and challenge the result with a separate hip-distance calculation. |
| `fixed/geometry`, `fixed/fastarms`, `fixed/assumptions` | Extend geometry checks to 17 wearings, match fast and slow arm passages, and audit implemented constraints and numerical settings. |

## Reading and reproducing are separate tasks

No server, Python installation or original working directory is needed for the handbook. Open [the HTML file](viewer/SHARK_IMU_Microscope_17_Constrained.html) directly in a browser to inspect the historical display. To work with the analysis code, first read the [script guide](scripts/README.md) and [data index](results/data/README.md). Restore into a new workspace. The saved tree maps the old disposable working path to `scratch` inside the package.

The single HTML file is 193,406,331 bytes, over 100 MiB. Keep that size in mind before any future remote publication. The display is self-contained, and it may take a moment to load.

To verify the analysis collection on Nikki’s Windows workstation, run this PowerShell command from the `ChatGPT-version` directory. It checks the archive against the manifests without restoring a workspace.

```powershell
& "<python.exe>" scripts/restore.py --verify-only
```

Numerical work uses the SHARK Python environment, including NumPy, SciPy, pandas and Matplotlib. The project tools list their dependencies in `tools/requirements.txt`. Replaying the original calibration needs the matching SHARK source, the companion server build and Java 17. Individual historical trials can also require the original high-rate input recordings, their metadata and the calibrated profile, or the identified external comparison inputs. The archive preserves the work without relying on the old research directory remaining in place. A restored calculation must still have its stated inputs.

The package-local `.gitattributes` file preserves the original bytes of the archived script and data trees, inventory tables, HTML display, figures, reading documents and compressed payloads. Its rules prevent Git line-ending conversion from invalidating the archived SHA-256 checks and apply only inside `ChatGPT-version`.

For a full native replay, use the [recording inventory](scripts/recordings.csv) to match the originals by name and SHA-256. The private recovery folder contains 052646, 055348, 064238, 062741 and 072519, each with a recording, metadata and reset log. The other 12 calibration recordings and both follow-up recordings, 040823 and 012334, are in the separate SHARK recording library. Supply those originals when an experiment needs them. Preserve the private folder independently of Git. The reading ZIP contains none of those raw files.

The full numerical collection and historical display contain recording-derived motion, and some files retain original local paths. Treat them as private. The reading ZIP contains worked examples and figures, without the numerical archive or historical display.

For another wearer or device, start from the direct [operator procedure](results/OPERATOR_PROCEDURE.md). Identify the real movements and the strongest independent check for each quantity. Keep the recording’s actual geometry and provenance distinct from the numerical examples in this study.
