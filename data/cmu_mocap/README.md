# CMU Graphics Lab Motion Capture Database (BVH)

**Permanent Retained Dataset** - Do **NOT** move this folder to `to_delete/`.

## Overview & Provenance

- **Official Dataset Name:** CMU Graphics Lab Motion Capture Database (MotionBuilder-friendly BVH conversion `cmuconvert-mb2` / 2010 v1.1 by Bruce Hahne)
- **Original Source Portal (ASF/AMC):** <http://mocap.cs.cmu.edu/>
- **BVH Conversion Page (`cgspeed`):** <https://sites.google.com/a/cgspeed.com/cgspeed/motion-capture/cmu-bvh-conversion>
- **Exact Download Mirror URL:** <https://github.com/una-dinosauria/cmu-mocap>
- **Archive Downloaded:** `https://github.com/una-dinosauria/cmu-mocap/archive/refs/heads/master.zip`

## License & Commercial-Use Policy

- **Status:** Commercial-safe, unrestricted worldwide use (ZERO LAFAN1 `CC BY-NC-ND 4.0`, ZERO Bandai Namco `CC BY-NC 4.0`).
- **Terms (from `READMEFIRST.txt`):**
  - Carnegie Mellon University places no restrictions on use of the original dataset: *"Use this data! This data is free for use in research and commercial projects worldwide."*
  - Bruce Hahne places no additional restrictions on the BVH conversion.
- **Requested Acknowledgment (`mocap.cs.cmu.edu`):**
  > "The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217."

## Technical Specifications (Verified on Local Corpus)

- **Native Frame Rate:** `120 Hz` (`Frame Time: .0083333` s across all `2,548` BVH files)
- **Skeleton Type:** Pure articulated **bones / joints** (`HIERARCHY` + `MOTION`), **zero mesh geometry**
  - `31` joints (+ `End Site` leaves), `96` channels per frame (`Hips` 6-DOF `Xposition Yposition Zposition Zrotation Yrotation Xrotation` + `30` child joints with `Zrotation Yrotation Xrotation` Euler angles)
  - MotionBuilder-compatible joint naming (`Hips`, `LHipJoint`, `LeftUpLeg`, `LeftLeg`, `LeftFoot`, `LeftToeBase`, `RHipJoint`, `RightUpLeg`, `RightLeg`, `RightFoot`, `RightToeBase`, `LowerBack`, `Spine`, `Spine1`, `Neck`, `Neck1`, `Head`, `LeftShoulder`, `LeftArm`, `LeftForeArm`, `LeftHand`, `LeftFingerBase`, `LFingers`, `LThumb`, `RightShoulder`, `RightArm`, `RightForeArm`, `RightHand`, `RightFingerBase`, `RFingers`, `RThumb`)
  - Note: per CMU, finger/thumb joints (`LFingers`, `LThumb`, `RFingers`, `RThumb`) are uncaptured convenience nodes and carry no real finger motion.
- **Scale & Frame-0 T-Pose Note:**
  - Standard CMU units (`1` BVH unit ~ `2.222 inches` = `0.0564444 m`).
  - Frame `0` is an added +Z-facing MotionBuilder T-pose; frames `1 .. N-1` are the raw `120 Hz` CMU capture frames. When slicing clips (e.g., for `tools/render_mocap_grid_gif.py`), starting at `t0 >= 0.2 s` cleanly skips the Frame-0 T-pose jump.
- **Total Clips & Disk Size:**
  - `2,548` `.bvh` clips across `113` subjects (`data/001/` through `data/144/`)
  - `4,264,355` total frames (`~9.87` hours of capture; `1,610` clips `>= 5.0 s`, `1,529` clips `>= 5.5 s`)
  - `0` parse errors across full line-by-line validation of all `2,548` files
  - `5` upstream documentation/index files: `READMEFIRST.txt`, `cmu-mocap-index-text.txt`, `cmu-mocap-index-text.rtf`, `cmu-mocap-index-spreadsheet.ods`, `cmu-mocap-index-spreadsheet.xls`
  - Disk size: `~3.009 GiB` (`3.23 GB`, `2,554` files total including this `README.md`; `3,230,745,237` bytes for the `2,548` BVHs + `5` upstream index/doc files)

## Directory Layout

```text
data/cmu_mocap/
  README.md                         # This dataset card
  READMEFIRST.txt                   # Bruce Hahne 2010 conversion notes & license quote
  cmu-mocap-index-text.txt          # Plain-text index of subjects and clip descriptions
  cmu-mocap-index-text.rtf          # RTF index
  cmu-mocap-index-spreadsheet.ods   # OpenDocument spreadsheet index
  cmu-mocap-index-spreadsheet.xls   # Excel index
  data/<subject>/<clip>.bvh         # 113 subject folders (001..144), 2,548 BVH clips @ 120 Hz
```

## How to Re-Download (Without Git LFS / Heavy Files in Repo)

If you cloned the repository without `data/cmu_mocap/data/`, re-populate the dataset from the upstream mirror using PowerShell + Python (from `Inverse Kinematic Heading Recovery/`):

```powershell
# Option A: Download master.zip with curl and extract (no .git history overhead)
mkdir to_delete -Force | Out-Null
curl.exe -L https://github.com/una-dinosauria/cmu-mocap/archive/refs/heads/master.zip -o to_delete\cmu_mocap_master.zip
python -c "import pathlib, shutil, zipfile; z = zipfile.ZipFile('to_delete/cmu_mocap_master.zip'); [((lambda dst: (dst.parent.mkdir(parents=True, exist_ok=True), shutil.copyfileobj(z.open(i), dst.open('wb'))))(pathlib.Path('data/cmu_mocap') / i.filename[len('cmu-mocap-master/'):])) for i in z.infolist() if not i.is_dir() and i.filename != 'cmu-mocap-master/README.md']"
del to_delete\cmu_mocap_master.zip

# Option B: Shallow git clone into a temp folder and copy data + index files
git clone --depth 1 https://github.com/una-dinosauria/cmu-mocap.git to_delete/cmu_mocap_tmp
robocopy to_delete\cmu_mocap_tmp\data data\cmu_mocap\data /E
copy to_delete\cmu_mocap_tmp\READMEFIRST.txt data\cmu_mocap\
copy to_delete\cmu_mocap_tmp\cmu-mocap-index-* data\cmu_mocap\
rmdir /s /q to_delete\cmu_mocap_tmp
```

## Diverse Verified Clips (`>= 5.0 s`, `120 Hz`, Ready for `tools/render_mocap_grid_gif.py`)

| Category | Relative Path | Duration | Description (`cmu-mocap-index-text.txt`) |
|---|---|---:|---|
| Walk | `data/cmu_mocap/data/143/143_38.bvh` | `10.97 s` | Walk Digital/Figure 8 |
| Walk (turns) | `data/cmu_mocap/data/091/91_01.bvh` | `22.81 s` | Walk digital figure eight |
| Run | `data/cmu_mocap/data/139/139_12.bvh` | `8.15 s` | Run in Circles |
| Run (turns) | `data/cmu_mocap/data/143/143_04.bvh` | `9.04 s` | Run Figure 8 |
| Jump | `data/cmu_mocap/data/118/118_14.bvh` | `6.38 s` | Jump |
| Jump (sequence) | `data/cmu_mocap/data/142/142_20.bvh` | `12.78 s` | Singing in the rain jump |
| Fast Dance | `data/cmu_mocap/data/060/60_01.bvh` | `18.68 s` | Salsa dance |
| Breakdance | `data/cmu_mocap/data/085/85_04.bvh` | `21.29 s` | Breakdance FancyFootWork |
| Martial Arts | `data/cmu_mocap/data/135/135_07.bvh` | `12.27 s` | Karate Mawashigeri (roundhouse kick) |
| Martial Arts | `data/cmu_mocap/data/144/144_20.bvh` | `18.92 s` | Punch Sequence |
| Sit | `data/cmu_mocap/data/143/143_18.bvh` | `6.27 s` | Sit Down And Get Up |
| Turn | `data/cmu_mocap/data/104/104_27.bvh` | `20.28 s` | RegularWalkRightAngleTurns |
| Acrobatics | `data/cmu_mocap/data/090/90_01.bvh` | `6.57 s` | Backward somersault |
| Acrobatics | `data/cmu_mocap/data/090/90_02.bvh` | `6.51 s` | Cartwheel |
