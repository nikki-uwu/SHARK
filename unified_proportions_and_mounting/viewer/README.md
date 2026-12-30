# SHARK Microscope

Open [index.html](index.html) directly for the four Dec 26–27 recordings and the
two six-tracker Proportions clips from User 1 and User 2.
Run [Launch_Raw_Viewer.cmd](Launch_Raw_Viewer.cmd) for the full library. It opens a
loopback-only server in the default browser. Keep the launcher window open and
press Ctrl+C there to stop. "Other Setup recordings" adds the ten remaining
Setup clips from Nikki. The full library has 14 Setup and two Auto-Mount recordings.

## Proportions · 6 trackers

These clips use the [dedicated calibration intervals](../../etalon/user_proportions_segments.json)
from longer sessions. Each starts at zero in the viewer. Hover over the recording
button for the original interval. **Copy to agent** includes both clocks.

| Clip | Original recording | Source interval | Bend presets |
|---|---|---|---|
| User 1 | 2 Dec 2026, 06:02:10, part 1 | 27.0–79.0 s | Bend 1 shows the first dip. Bend 2 covers the alternating reaches after a partial rise within the same squat sequence. |
| User 2 | 1 Dec 2026, 23:59:08, part 1 | 15.9–87.8 s | Two squats with a return to standing between them. The second includes a floor reach. |

Both clips have chest, hip, thigh and ankle trackers plus the headset and
controllers. V2 infers the waist orientation from the chest and hip. The viewer
hides the missing waist and upper-arm sensors and shows the recorded controllers
without an arm prediction. Only Raw FK is available. User 2's tracker identification
is inconclusive, so read the original labels as recorded. The estimated floor in
that clip is higher than the documented physical floor. Check the estimated floor
by hovering over **Unpinned** before interpreting foot height.

## Skeleton comparison

- **Canonical** uses the selected wearer's saved dimensions. **Estimated** uses the free
  proportions from the selected Setup recording. The highlighted row is active.
  Hover over the strip for the remaining measurements in cm. Auto-Mount estimates
  no proportions. Its fit uses the recording's saved bone offsets, and the viewer
  offers only the canonical display.
- **Raw FK** is the default. A single unified_proportions_and_mounting calibration supplies the
  orientations, headings, tracker offsets and any solved grip for both sets of dimensions.
  The same time, camera and estimated floor are retained when switching.
  The gold dot marks the recorded controller and the cyan ring its prediction.
  The dashed gap between them shows disagreement. Toe direction is inferred.
- **Foot pin** is an optional illustration. It adjusts display rotations and
  headset position separately per dimension set to hold both foot pivots.
  Its floor is fitted to the display. Switch back to Raw FK to judge slide,
  floor contact or controller error. It changes no signal, score or fit.
  Annotated planted intervals are used when available. Otherwise the display
  uses sustained bilateral R5 support with a quiet stance. The button is disabled
  if no usable fit exists. Missing poses are interpolated only for display.
- **Used samples** and **Offsets** come from the same V2 solve as the skeleton.
  Offsets shows the final R8 Pass 1 knee fits. Switching display dimensions does
  not refit those measurements. The bias checkbox affects processed traces only.

**What to inspect first.** Choose 27 Dec, Proportions, then **None** under Sensors. Select Hip and **Bend 1**, then drag across the plot near 20.7 seconds. On the 100 Hz grid, amber spans show the two interruptions at 20.60-20.80 s and 20.82-20.90 s. The observed tick between them at 20.81 s is excluded for derivatives. Change the band to inspect how the filters use this continuous input.

- Move across any plot to scrub all sensors and the skeleton together. Press Space to play or pause and use the arrow keys to advance by one grid step (Shift for ten).
- Drag a plot or the bottom strip to select an interval. Ctrl + wheel zooms a plot around the pointer. Double-click or press Escape to return to the full recording. Ordinary scrolling moves only the plots.
- The faint traces show native measurements and speeds derived from native poses. Zoom in to resolve individual packet times as dots. Repeated polls of the same timestamp are omitted. New arrivals with unchanged values remain visible. Uncheck **Native samples** to isolate the processed data. Readouts refer to the selected 100 Hz copy.
- **Observed** means observed and usable for derivatives. **Derivative unsafe** marks an observed sample where that extra condition fails. **Bridged** marks estimates used to keep the filters continuous. The solver excludes these ticks from observations and derivative checks. **Discarded** is specific to the selected copy. Both plots on a given IMU share the selected band's combined mask. Some excluded samples still have calculated values. A blank readout means the displayed quantity has no finite value.
- Drag the model to orbit, Shift + drag to pan, and scroll to zoom. **Poses** and **Trail** use the current interval. **Follow plot** follows the most recently hovered sensor. **Copy to agent** copies the time, selected interval, recording, filter and visible sensor statuses to the clipboard.

## Knee analysis

Left and right knees appear side by side. Ankle and Thigh switch both upper
plots together. Distances and relative heading stay fixed at the full
recording's R8 Pass 1 fit. Hover near a point to see the same instant on
the other plots and the skeleton.

Movement colors match the timeline. Time colors follow the gradient under
the timeline across the entire recording. Selecting a shorter interval
preserves each point's original color.

The upper plot uses both trackers at the paired times used by Offsets.
The 10 Hz display filter acts on rotation matrices and accelerations alike.
The selected tracker measures acceleration. The other tracker estimates the
motion of the knee. Their difference projected toward the knee gives each
dot's height. The horizontal distance from zero is how fast the line from
knee to tracker turns in the room. Bending puts dots on the right and
straightening puts them on the left. The dashed curve is the ideal inward
acceleration for that fitted distance, r times angular speed squared.

The next two rows use V2's mounted rotations before display foot pinning.
Both plot angles against knee bend. Axial twist measures rotation around the
lower leg's length. Out of plane measures how far its direction departs from
the thigh's bend plane. Positive values mean inward on both legs. All four
angle plots share the same scales. The angles describe the current mounting.
Checking anatomical straightness requires an independent reference.

### Fitted bend planes

Scroll down or use **See fitted plane**. Each dot is the end of a unit
direction from the knee at a paired 50 Hz sample. The shaded sector lies
in the fitted segment's local YZ plane. Its normal is that segment's X axis.
The viewer uses the full recording's V2 mounting throughout. Selecting a time
interval changes which samples appear and keeps the reference plane fixed.

- **Thigh fixed** follows the knee-to-ankle direction. Spinning the lower leg
  around its own length leaves that direction unchanged.
- **Ankle fixed** follows the knee-to-hip direction in the lower leg frame.
  Ankle twist rotates this frame and can change the reverse plane error.
- **Face-on** shows the arc. **Edge-on** collapses the fitted plane to the
  zero line. Height is the sine of the departure angle, labeled in degrees.
  Positive is inward for both legs. **3D** restores the oblique view.
  Drag either plot to rotate both together.

Filled dots have positive plane weight before robust fitting. Hollow dots
have paired rotations but zero plane weight. Hover over the angle readout
to see separate input weights for the plane and relative rotation axis.
Between successive 50 Hz samples the marker holds for one 100 Hz tick,
showing the sample's own time.

## Movement - R5

The default combined stance uses R5 ankle motion and posture, plus a second
check of the unpinned V2 sole trajectory after R10/R11. The latter is computed
by viewer_stance.py, the local copy of the pivot_motion and stance helpers.
Dashed sections use first-pass evidence only. If the floor, alignment or
tracking lacks support, the geometry check stays unavailable. For example,
005400 has an uncertain fitted floor. No score measures pressure.
The Movement menu also exposes local support, pendulum likelihoods, geometry
alone and original R5 calibration weights.

## Signal source

The caches come directly from SHARK v4.0 Python through R4. The 100 Hz button uses the anti-aliased geometry copy. To support filtering across short gaps, the pipeline uses local Whittaker interpolation of optical position and rotation in tangent space for orientations. Measured IMU acceleration uses linear interpolation. Body, Arms and Strap apply their own low-pass filters. All four copies share the 100 Hz grid. The viewer reads each band's actual values and masks without refitting missing samples.

XYZ axes follow the solver's native order. Optical Y is up. Rotation shows the solver's cumulative rotation components in degrees, not Euler angles. The acceleration traces are the IMUs' reported linear acceleration. Optical angular speed uses the pipeline's `omega_mag_dps`. For optical linear speed, `export_signals.py` applies SHARK v4.0's own chunk-aware position derivative to each selected copy and takes its length. The faint native linear speed uses the centered difference on actual acquisition times. No saved OpenVR velocity is plotted.

## Ankle markers

Select **Left ankle** or **Right ankle** from the model's **Follow plot** menu. The case and hollow orange point show two independent estimates on the same skeleton for the four original clips. Extra clips have no corresponding independent bend study and display the R12 marker only.

- **Pivot fit** uses the first-bend estimate from the earlier [leg study](../microscope_recovery_20261227/solve/legs/LEGS.md). Its [fit.py](../microscope_recovery_20261227/solve/legs/fit.py) stores a vector from the planted pivot to the sensor in local board coordinates. The viewer rotates that complete vector by the displayed board orientation and adds it to the canonical pivot.
- **R12 - knee fit** marks the acceleration lever used in the constrained pose calculation. SHARK v4.0 R12 estimates the vector from the sensor to the knee in the segment frame. Its negative, rotated by that segment and added to the knee, locates the hollow point. Changing the displayed case position does not change this fit.

The Dec 27 clips share wear 042342. Dec 26 Setup belongs to 223130, while
225949 has its own measurement. The model stores the source vectors and original
rotating lengths in ankleSources. The separation includes the selected pivot
length. Neither marker directly measures anatomical placement.

## Local payloads and regeneration

The launcher locates Python 3 (PATH `python`, `py -3`, or `%USERPROFILE%\anaconda3\python.exe`) with bytecode writing
disabled. GET /api/recordings returns the library. GET /api/load/<id> returns
a clip-specific asset base, the solver manifest digest and a cached boolean.
On a miss one isolated solve feeds all tabs. Cache directories under `to_delete/shark_microscope_viewer_cache/`
are keyed by recording, the digest of `final.sha` (or solver `*.py` files if absent), input file
metadata and viewer Python code. A second request for the same recording
waits for the first export. All caches contain personal motion data.

Run the following commands from this directory using the same interpreter.

- `python -B serve_viewer.py --build-defaults` publishes skeletons, sample
  weights and offsets for all six offline clips. It also publishes signals,
  bias data and movement scores for User 1 and User 2. Each six-tracker clip
  uses the same source rows for all tabs. The viewer copies the selected
  records into a temporary input for V2 and preserves their packet ages.
- `python -B export_movement.py` refreshes `movement-data.js` for the
  four Dec 26–27 recordings.
- `python -B export_evidence_offsets.py` refreshes evidence and offsets
  for those four recordings. The exporter observes the solver's intermediate weights in
  the current process. Changes to V2's internal variables can require a
  corresponding exporter update.
- The four shipped signal files and bias tables are preserved. For additional
  recordings export_signals.py prepares native and uncompensated plots plus
  the bias table and histograms in the clip's signal script. The UI applies
  the vertical correction exactly once. Missing labels show as Unannotated.
