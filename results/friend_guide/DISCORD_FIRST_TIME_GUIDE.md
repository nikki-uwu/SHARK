# SlimeVR Custom Beta (9e2a5d31) - Discord Friend Guide

Copy-paste the Discord message(s) below and drag in the matching images/GIF from `results/friend_guide/`.

---

## Which Files to Attach in Discord

- **Post 1 (Before Starting + Section 1: First-Time Setup):**
  - `step1_home_proportions.png` (Home Smart Tracking bar -> `Calibrate Proportions`)
  - `step2_proportions_modal.png` (Physics Proportions modal -> 3 clicks)
  - `autobone_calibration_robot.gif` (Stock calibration robot movement loop, 7.6 MB - Discord safe)
- **Post 2 (Section 2: Everyday Use):**
  - `step3_everyday_automount.png` (Everyday `Yaw Reset` vs 10 s `Auto Mount` -> `Stop & Apply`)
  - `mounting_ski_pose.png` (Optional ski-pose visual reference)
- **Optional (only if asked about settings):**
  - `step4_smart_tracking_settings.png` (Shows all 4 smart toggles are ON by default)

---

## Copy-Paste for Discord - Post 1 (Launch + First-Time Setup)

```text
Hey! Here is the custom SlimeVR portable build (9e2a5d31). Zero risk to your normal install.

**Before starting:**
1. Unpack `SlimeVR_Custom_Portable_9e2a5d31.zip` (Windows) or `SlimeVR_Custom_Portable_Linux_x64_9e2a5d31.tar.gz` (Linux / CachyOS).
2. Close stock SlimeVR completely (check the system tray).
3. Run `Start_SlimeVR_Beta.cmd` on Windows (or `./Start_SlimeVR_Beta.sh` on Linux).
   - It automatically copies your existing trackers/settings into its own folder and leaves your real SlimeVR 100% untouched.

---

**1) First-Time Setup (only do this once!)**
Put your trackers on, open SlimeVR Home, and look at the **Smart Tracking** bar (all smart toggles are already ON by default):
1. Click **`Calibrate Proportions`** on the yellow banner *(or click the **Gear icon -> Calibrate Proportions** if you hit `Skip`)*.
2. Click **`Start Capture`** *(no Full Reset or Mounting Reset needed first!)*.
3. Stand still upright briefly (`~1-2 s`), then do the moves in the **robot GIF** below (turn/nod head + 2-3 slow squats and bends with feet planted).
4. Click **`Stop & Compute`**.
5. Make sure **`Also apply Mounting Reset`** is checked, then click **`Apply Proportions`**!
```

*(Attach: `step1_home_proportions.png`, `step2_proportions_modal.png`, `autobone_calibration_robot.gif`)*

---

## Copy-Paste for Discord - Post 2 (Everyday Use)

```text
**2) Everyday Use (every session after)**
- **Straps sitting roughly the same as last time?**
  Skip Proportions and skip Auto Mount - just hit **`Yaw Reset`** and play!
- **Put your straps on differently today?**
  No need to redo Proportions - just run a **10-second `Auto Mount`**:
  1. Click **`Auto Mount`** (ski icon at the top-right of the **Smart Tracking** bar).
  2. Stand straight and still (`~1 s`) while it says **`Settling... (1s)`** -> **`Stand still upright facing forward...`** until the dot turns green.
  3. Facing straight front, do **1 slow ski pose + 1 step forward + 1 step back** *(works even in a tiny room!)*.
  4. Click **`Stop & Apply`**!

From there, **Auto Heading** + **Online Mounting Adaptation** + **Strap Adaptation** handle yaw drift and strap shifts automatically while you play.
```

*(Attach: `step3_everyday_automount.png`, `mounting_ski_pose.png` - and `step4_smart_tracking_settings.png` if anyone asks where settings live)*
