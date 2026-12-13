# Design Chapter 03: Seated & Lying 3D PCB Drift (`SeatedLyingDriftEstimator`) and Coupled Online Mounting (`OnlineMountingEstimator`)

- **Code Truth Anchor:** `SlimeVR-Server origin/alpha/v2 @ ebd6b198b` (`v21.1.2-shark-alpha-v2`)
- **Base Package:** `server/core/src/main/java/dev/slimevr/tracking/processor/ik/`
- **Primary Source Files:**
  - `SeatedLyingDriftEstimator.kt` (`1,460 L`) - Staggered `5 s` breath-cycle integration + paired `10 s` leakage combiner, 5-state `3D_PCB_RLS_2comp`, Loewner-dominant `varPost`, `B2` `6.0 min` `phi_pcb` rollover, `2048`-pt STFT slow-turn veto, two-boundary `40 ms` hitch binning, and accel-independent arm cutoff
  - `OnlineMountingEstimator.kt` (`1,727 L`) - Coupled causal online mounting (`slots 0..6`, arms excluded), Zone 1A full-torso bends, Cue C conservative common-sign walking torso, Cue B indoor walking leg pairs, private `50 Hz` Butterworth Cytomic TPT-SVF, and `Event C` `om_yaw_comp` downstream conjugation
  - Shared seams referenced here: `YawGaugeLedger.kt` (`141 L`), `HeadingActuator.kt`, `IkHeadingManager.kt`, `IkMath.kt` (`1,437 L`), and `DspFilters.kt` (`669 L`)
- **Retired `alpha/v1` Components (Do Not Reintroduce):** `BackgroundReferenceMounting` (retired in `alpha/v2`), `HighDisturbanceTrackerFilter` (`K9`), and `TinyOri`.

---

## 1. Architecture Role & Layer Boundaries

`SeatedLyingDriftEstimator` and `OnlineMountingEstimator` (`OME`) solve two complementary low-frequency bias problems that dynamic `3.0 Hz` joint-acceleration heading (`Svf4FastObserver`) cannot solve alone:

1. **Seated / lying stationary gyro drift (`SeatedLyingDriftEstimator`):** During sitting, reclining, or lying still, horizontal joint acceleration drops to `0.02-0.07 m/s^2` (`0%` 8-edge kinematic closure), so `Svf4FastObserver` enters `HOLD`. Meanwhile, uncompensated gyro bias integrated in raw chip coordinates (`b_pcb`) drifts continuously and flips projection onto world vertical `+Y` whenever the wearer changes posture (`Stand -> Sit -> Supine -> Side-Lie`). `SeatedLyingDriftEstimator` learns the 3D chip-frame bias vector `b_pcb = [bx, by, bz]^T` from full `5 s` breath-cycle stillness blocks (`blk5`) and upright `SVF4` anchors, then pre-compensates yaw drift strictly during `HOLD` / seated / lying postures with `C^0` sit-stand continuity (`<= 0.0501 deg`).
2. **Continuous mounting alignment (`OnlineMountingEstimator`):** Even when trackers are worn without a full calibration dance - or after a strap rotates subtly mid-session - persistent sensor-to-segment yaw misalignment `m_hat` biases limb swing planes and bends. `OnlineMountingEstimator` continuously estimates `m_hat` across core body and leg slots `0..6` (upper arms `7..8` are permanently excluded) while staying **strictly decoupled from `BackgroundReferenceEstimator`** via pre-BgRef `getOnlineAppliedYawDeg()`, and preserving `m_hat` across manual tap yaw resets via `Event C` downstream conjugation (`YawGaugeLedger`).

```text
200 Hz Pose Thread
------------------
FrontEndSignalBus + Tracker (raw chip quat, unfiltered physics quat, accel receipt ns)
  |
  +--> HeadingActuator.predictSeated()  [pre-BgRef online[0..6] ONLY]
  |      |
  |      +--> SeatedLyingDriftEstimator (25 Hz exact 40 ms grid, staggered (slot*14)%125)
  |             - Actual-time weighted bin integration (2-boundary hitch safe)
  |             - 5 s blk5 admission + paired 10 s breathing-leakage combiner
  |             - 2048-pt packed real-pair radix-2 STFT slow-turn veto (<= 0.40)
  |             - 5-state 3D_PCB_RLS_2comp [bx, by, bz, b_walk, c_0] + Loewner varPost
  |             - Upright SVF4 anchor feed -> B2 6.0 min phi_pcb rollover
  |             - Outputs seated delta yaw -> HeadingActuator (C^0 <= 0.0501 deg)
  |
  +--> OnlineMountingEstimator (50 Hz private Butterworth TPT-SVF, 5 Hz Kalman/servo)
  |      - Reads pre-BgRef autoHeading.getOnlineAppliedYawDeg(0..6) (NEVER post-BgRef!)
  |      - Reads OTPE isEdgeSolved & PostureAndStandingState
  |      - Zone 1A (full-torso bends) | Cue C (walk torso) | Cue B (indoor walk legs)
  |      - 1D Cauchy-robust Kalman -> writes mHatRad[0..6] into YawGaugeLedger
  |
  v
Downstream Bone Apply (after HumanSkeleton.updateTransforms())
  1. HeadingActuator.rotateBones(): left-multiply Ry(+psi_AH)
  2. OnlineMountingEstimator.applyDownstreamToBones():
       qOut = ((Ry(+om_yaw_comp) * (qWorld * Ry(-m_hat))) * rotOff)  via setRotationRaw
  3. HumanSkeleton.recomputeExtendedModelsPostAutoHeadingPrimitive(yc + psi_AH)
```

### Critical Decoupling & Non-Merge Boundaries

- **Pre-BgRef causal decoupling (`getOnlineAppliedYawDeg`):** Both `OnlineMountingEstimator.syncCouplingFromModules` (`OnlineMountingEstimator.kt:480-504`) and `HeadingActuator.predictSeated` (`HeadingActuator.kt:569-571`) consume **pure pre-background causal yaw** (`HeadingActuator.getOnlineAppliedYawDeg(k)` -> `online[k]`, `HeadingActuator.kt:306`), never post-BgRef `applied[k]`. Feeding post-BgRef yaw into `OME` Cue C previously closed an unintended feedback loop (`234658` `unobs_mount_pull_max 2.247 -> 3.838 deg`).
- **`B2.2` Butterworth non-merge:** `OnlineMountingEstimator` owns private 4th-order Butterworth Cytomic TPT-SVF states (`DspFilters.stepButter4TptVec3`: `4.2 Hz` chest, `3.0 Hz` HMD) rather than reusing `FrontEndSignalBus`'s `3.0 Hz` `Crit4` SVF4. At `2.0 Hz` stride cadence, Butterworth passes `|H(2 Hz)| = 0.999` whereas `Crit4` attenuates to `0.480` - a `2.08x` passband mismatch that would distort walking-leg and torso-bend axis fits (`OnlineMountingEstimator.kt:46-49, 652-717`).
- **Arm exclusion in `OME`:** Upper arms (`slots 7..8`) are never estimated by `OnlineMountingEstimator` (`NUM_SLOTS = 7`) because humeral axial carry, `20-48%` axial soft-tissue artifact, and roll ambiguity are unobservable causally without forearm/wrist trackers.

---

## 2. Exact Inputs, Outputs, State Contracts & Threading Model

### 2.1 `SeatedLyingDriftEstimator` (`SeatedLyingDriftEstimator.kt`)

| Direction | Signal / Contract | Producer / Consumer | Thread & Allocation Contract |
|---|---|---|---|
| Input | Per-slot raw chip quaternion `qChip` (WXYZ), `|acc|`, bracketed receipt timestamps, `adjUpY`, `inSeatedMode`, pre-BgRef `curAppliedYawDeg[0..6]`, `hasWaist`, `opticalMask` | `HeadingActuator.predictSeated()` (`HeadingActuator.kt:533-575`) | `200 Hz` pose thread, `0 B/tick` steady state (`blk5`/STFT run inline staggered across slots) |
| Input | Upright `SVF4` anchors `(corDeg, svfChInfo, infK, minEdgeInfo)` | `HeadingActuator.acceptFast()` (`HeadingActuator.kt:728-730`) when `seatedEnabled && upright && !sidewaysGaze && ref.locked` | Pose thread, `>= 8.0 s` spacing (`MIN_SVF_ANCHOR_SPACING_S`) |
| Input | Lifecycle hooks: `onYawReset()`, `onMountingReset()`, `onRecenterShift()`, `resetSlot(k)`, `onSensorBindingsChanged(changed)` | `IkHeadingManager.kt:903-914`, `HeadingActuator.kt:537-545, 594-601` | Pose thread; `onSensorBindingsChanged` preserves `lastChipTickNs` (`resetChipClock = false`) |
| State | Per-slot `5x5` RLS `(A, c, x, L)`, leading `3x3` `aInv3x3`, `phiPcb[3]`, `phiWalk`, `blk5` accumulators, `pendingWy`/`pendingG`/`pendingSigma`/`pendingRms` (`10 s` combiner; `SeatedLyingDriftEstimator.kt:208-211`), `stftWyRing[1500]`, `highMotionSinceBlk5S[9]`, precomputed `stftHann1500` + `fftCos`/`fftSin` (`2048`-pt) | Owned privately by `SeatedLyingDriftEstimator` (flat primitive arrays) | Single-threaded pose ownership; `0 B` per-FFT and per-RLS solve via `IkMath` & `DspFilters` |
| Output | Per-slot `appliedSeatedDeg[9]` & drift-rate diagnostics (`estDpm`, `learnedAxes`, `stftVetoed`) | Consumed by `HeadingActuator` during seated/lying `HOLD` + status snapshot | `C^0` continuous sit-stand handoff (`<= 0.0501 deg`) |

### 2.2 `OnlineMountingEstimator` (`OnlineMountingEstimator.kt`)

| Direction | Signal / Contract | Producer / Consumer | Thread & Allocation Contract |
|---|---|---|---|
| Input | `FrontEndSignalBus` (`rAdj`, `aWorld`, `pHmd`, `rHmd`, `slotFresh`, `slotOpticalMask`, `hmdLive`) + `PostureAndStandingState` | `OME.stepFromBus()` (`50 Hz` decimated, `PERIOD_NS = 20 ms`, `DT_GAP_RESET_S = 0.25 s`) | `200 Hz` pose thread, `0 B/tick` |
| Input | Pre-BgRef `getOnlineAppliedYawDeg(0..6)`, `ahSvfObsDeg9`, `ahSvfNodeInfo9`, `ahSvfBandOk`, `ahCalLocked`, `ahPausedPosture`, `ahSidewaysGaze`, `otpe.isEdgeSolved` | `OME.syncCouplingFromModules()` (`OnlineMountingEstimator.kt:480-504`) | Pose thread, strict pre-BgRef read |
| Input | Reset hooks: `onYawReset(latchYawComp = !sharkMountingCalibrated)`, `onFullOrMountingReset(clearMHat)` | `IkHeadingManager.kt:1241`, `OnlineMountingEstimator.kt:456-467` | Updates `YawGaugeLedger` atomically |
| Output | `mHatRad[0..6]` written to `YawGaugeLedger.setMHatRad(slot, rad)` + throttled YAML persistence (`>= 5.0 s`, `>= 0.5 deg`) | `YawGaugeLedger` -> `Svf4FastObserver`, `BackgroundBody`, `HeadingActuator` | Seqlock write (`0 B`), async YAML persist |
| Output | Downstream bone conjugation `applyDownstreamToBones(skeleton)` | Called by `HeadingActuator.applyDownstream()` (`HeadingActuator.kt:1061-1088`) | Pose thread, pure `SO(3)` `setRotationRaw`, `0.000000 mm` stretch |

---

## 3. Step-by-Step Physics & Exact Equations

### 3.1 `SeatedLyingDriftEstimator`: Breathing Collider, `blk5` & Paired `10 s` Combiner

#### Why Frame-Level Stillness Fails (The Breathing Collider)

In quiet chair sitting or supine lying, human thoracic respiration oscillates at `0.2-0.4 Hz` (`~12-24 breaths/min`) with asymmetric inhalation/exhalation angular velocity (`corr(wy, wz) = +0.467` measured on `CHEST`). Applying a naive frame-level stillness gate (`|omega_xz| < 1.5 deg/s`) selectively clips one phase of the breathing cycle, turning symmetric zero-mean respiration into a statistical **collider** that fabricates `-3.20..-6.52 deg/min` (`dpm`) of spurious yaw drift on zero-drift controls (`SEATED_LYING_DRIFT_SUBSPACE_STUDY.md`).

Instead, `SeatedLyingDriftEstimator` integrates `wy` continuously across **complete `5.0 s` breathing cycles** (`BLK_SAMPLES = 125` bins at `SAMPLE_HZ = 25.0 Hz`, `SAMPLE_DT_S = 0.04 s`; `L53-57`). In real `031027` seated telemetry (`seated_breathing`, `[1525.0, 1585.0] s`), `0.28 Hz` chest breathing produces `1.353 deg/s` raw `wy` std; `5 s` `blk5` integration cuts breathing ripple `7.3x` down to `0.185 deg/s`, holding 10-minute seated `CHEST` MAE to `2.71 deg` vs. Stock's `18.82 deg`.

To eliminate periodic pose-thread spikes, `blk5` boundaries are staggered across slots (`L30, 311, 1056`):

```text
initialBlkSampleIdx(slot) = (slot * 14) % 125     (when staggerBlocks = true)
```

This spreads block closes and STFT FFTs uniformly across the `125`-bin cycle, cutting peak `blk5` runtime cost `11.3x`.

#### Two-Boundary `40 ms` Hitch Binning (`L55, 626-763, 1079-1097`)

When a wireless or OS hitch delays a tick past one `40 ms` bin (`0.04 < dt <= MAX_STEP_DT_S = 0.25 s`), naive single-step accumulation drops bins and under-counts `125`-sample blocks or `500`-sample STFT windows (allowing slow-turn vetoes to be bypassed). `HeadingActuator.predictSeated` (`HeadingActuator.kt:554-560`) first verifies bracketed distinct receipts (`previous > 0 && stamp > previous` within `IkDefaults.hardPacketAgeMs(tracker)`). Then `measureInterval` (`L641-672`) computes one shortest-arc `IkMath.quatDeltaOmegaDps` and uses conservative `max(previousAcc[k], |acc|)` whenever `dt > 0.04 s`. `integrateBins` (`L728-763`) splits `dt` cleanly across every `0.04 s` grid boundary:

```text
while remaining > 0:
    part = min(remaining, 0.04 - binAccumDtS)
    addInterval(part, omega, acc)       // weights omega, acc^2, supportS by actual elapsed part
    if grid boundary reached:
        finishHipBinLocked()            // exactly ONCE per 40 ms bin
        finishBin(k, pushGravity = isLastBoundary)
```

This preserves exact `125` hip / `500` STFT bin counts across `42 ms` two-boundary hitches without duplicating gravity samples on intermediate boundaries. If `dt > 0.04 s && !anyOmega`, transient rings clear cleanly without applying prediction (`L1082-1097`).

#### `blk5` Admission & Paired `10 s` Breathing-Leakage Combiner (`L58-62, 81-86, 787-879`)

A `5 s` block is admitted for slot `k` iff:
- Full `125/125` fresh `HIP` bins with `hipAccRms <= 0.55 m/s^2` (`BLK_DYN_HIP_ACC_MAX_MPS2`; if `HIP` is an optical 6-DoF tracker, falls back to the first physical IMU in `[WAIST, CHEST, max(L_TH, R_TH)]`, `L567-581`).
- Full `125/125` fresh slot bins (`nFresh == 125`, `nG > 0`), `maxTiltDeg < 6.0 deg`, `wxzRms < 1.20 deg/s`, `accRms < 0.30 m/s^2`, `|wyBlkMean| < 18.0 dpm`, and `!isStftSlowTurnVetoedLocked(k, wyBlkMean)`.

Because a uniform `5 s` boxcar still leaks `LEAK_5S = 0.3072` (`sqrt(2) * max |sinc(pi * f * 5)|` for `f > 0.2 Hz`) at `0.30 Hz` respiration, `accumulateStaticBias` (`L787-823`) computes `sigma = 2.5 * (1.0 + 0.35 * (wxzRms / 1.5))` (`SIGMA_BLK_DPM = 2.5 dpm`) and pairs high-respiration blocks across `10 s` (`LEAK_10S = 0.1816`):

```text
if pendingWy[k] is finite AND dot(g, pendingG) >= cos(6.0 deg):
    rate  = 0.5 * (wy + pendingWy)
    var10 = 0.25 * (sigma^2 + pendingSigma[k]^2)
    g10   = 0.5 * (g + pendingG)
    delta = sqrt(3.5^2 + LEAK_10S^2 * 0.5 * (wyRms^2 + pendingRms^2))
    w     = min(1.0, delta / max(|rate - pred|, 1e-6)) / var10
    update RLS with (g10, rate, w), clear pendingWy[k] = NaN
else if LEAK_5S * wyRms > sigma:
    buffer (wy, g, sigma, wyRms) into pending*[k]   // wait for adjacent 5 s half-cycle
else:
    update RLS directly with 5 s block (HUBER_DELTA_BLK_DPM = 3.5)
```

Any rejected block, gap, or deactivation resets `pendingWy[k] = NaN`.

### 3.2 5-State `3D_PCB_RLS_2comp`, Loewner-Dominant `varPost` & `B2` `6.0 min` Rollover

#### State Model & Gravity Projection

A gyroscope's static bias vector `b_pcb = [bx, by, bz]^T` is fixed in the physical sensor PCB frame. Its instantaneous contribution to world yaw drift around gravity is the dot product `g_pcb^T * b_pcb`, where `g_pcb` is row `Y` of the raw chip rotation matrix computed directly without building a `3x3` matrix via `IkMath.computeGpcbFromQuat` (`IkMath.kt:134-142`):

```text
g_pcb = [ s*(x*y + z*w),  1 - s*(x^2 + z^2),  s*(y*z - x*w) ],   s = 2 / ||q||^2
```

To separate posture-invariant 3D PCB bias from motion-induced walking drift (`b_walk`) and per-segment yaw offset (`c_0`), each slot maintains a 5-state recursive least-squares system (`RLS_DIM = 5`, `L49, 72-79, 260-266`):

```text
x = [ bx, by, bz, b_walk, c_0 ]^T
A_prior = diag( 1/2.5^2, 1/2.5^2, 1/2.5^2, 1/6.0^2, 1e-4 )
```

On each `blk5`, exponential forgetting decays `A - A_prior` and `c` with `alpha = exp(-blkDtS / 3600.0)` (`TAU_FORGET_S = 3600.0 s`, `L827-833`).

#### Loewner-Dominant `varPost` & Empirical-Bayes Shrinkage (`L92-95, 377-402, 448-471`)

Solving `A * x = c` via `IkMath.solveSpdCholeskyInPlace(5, A, c, x, L, 1e-12)` produces the `5x5` Cholesky factor `L`. Because `A = A_prior + A_obs` with `A_prior >= 0` implies:

```text
A^-1  >=  A^-1 * A_obs * A^-1      (in Loewner PSD order)
```

the posterior variance `varPost = g_pcb^T * (A^-1)_{0..2,0..2} * g_pcb` algebraically dominates `varNoise` unconditionally. `alpha/v2` extracts only the leading `3x3` covariance block `(A^-1)_{0..2,0..2}` via 3 forward substitutions on `L` (`IkMath.inverseLeading3FromCholesky`, `IkMath.kt:918-941`), eliminating the `5x5` matrix inverse and `Cov_b_noise` completely. Empirical-Bayes James-Stein-style shrinkage then yields the applied seated drift rate:

```text
rRaw  = dot(g_pcb, b_pcb)
dbEff = max(0.60, 1.20 * sqrt(max(0.0, varPost)))     (DB_FLOOR_DPM = 0.60, Z_DB = 1.20)
rate  = (|rRaw| > dbEff) ? sign(rRaw) * min(12.0, |rRaw| * (1 - (dbEff / |rRaw|)^2)) : 0.0
```

Unobserved orthogonal axes (`g_perp`) retain large `varPost` from `A_prior`, keeping `dbEff` wide and preventing false extrapolation after a posture flip (`Stand -> Supine -> Side-Lie`). Learned axes are counted via `IkMath.cyclicJacobiSymmetric(3, A_obs_3x3)` with `eigenvalue >= 0.50` (`LEARNED_AXIS_INFO_THRESH`).

#### Upright `SVF4` Anchors, `B2` `6.0 min` Rollover & Reset Marginalization (`L76-79, 87-90, 404-446, 1155-1291`)

When upright, not sideways-gazing, and `result.reference.locked`, `HeadingActuator.acceptFast()` feeds `SVF4` heading anchors (`>= 8.0 s` apart, `svfChInfo >= 90.0`, `infK >= 180.0`) into the 5-state RLS with regressor `h = [phi_pcb(0..2), phi_walk, 1.0]^T`, where `phi_pcb = integral g_pcb dt` (in minutes):

```text
baseSig = 3.5 deg (torso 0..2), 5.0 deg (legs 3..6), 7.0 deg (arms 7..8)
sigEff  = baseSig * max(1.0, sqrt(300.0 / infK))
varEff  = sigEff^2 + 2.25 * max(||phi_pcb||, 1.0)         (q_rw = 1.5 deg/sqrt(min))
huber   = min(1.0, 6.0 / |res|)                          (SVF_HUBER_DELTA_DEG = 6.0)
wSvf    = huber / varEff
```

- **Why `B2` `6.0 min` rollover is mandatory:** Unbounded `phi_pcb` accumulation grows `A_obs` quadratically (`O(t^2)`), reaching `tr(A_obs[:3,:3]) = 94,137` on 2-hr wear and `26,834` on `141406_74m` - over-trusting stale axes and fabricating `-11.0 deg` reclined chest pulls after yaw resets. Whenever `||phi_pcb|| >= 6.0 min` (`PHI_SVF_SPAN_MAX_MIN`, `L1228-1233`), `B2` calls `schurMarginalizeC0Only(k)` (marginalizing axis `4` `c_0` and zeroing `phi_pcb`/`phi_walk` while **explicitly preserving `b_walk`**) and re-anchors `c_0` with `w0 = huber / sigEff^2`.
- **Yaw / mounting reset (`L1246-1277`):** Calls `schurResetC0(k)` and `schurMarginalizeBWalk(k)` (axis `3`), then caps `trObs = tr(A_obs[:3,:3]) <= 15.0` (`YAW_RESET_A_OBS_TRACE_CAP`, guarded on `trObs.isFinite()`), scaling both `A_obs[:3,:3]` and `c[:3]` by `15.0 / trObs`.
- **Playspace recenter (`onRecenterShift`, `L1280-1291`):** Marginalizes `c_0` only, preserving `b_pcb`, `b_walk`, and `appliedSeatedDeg`.

### 3.3 `2048`-Pt Packed Real-Pair STFT Slow-Turn Veto & Accel-Independent Arm Cutoff

1. **Packed real-pair `2048`-pt STFT veto (`L64-70, 473-559, 765-785`):**
   - Buffers `wy * 60.0` (dpm) at `25 Hz` in `stftWyRing[slot]` (`STFT_WIN_CAP = 1500` = `60 s`; clears to `0` on any non-`accFull` bin hole so spectra never stitch across dropouts).
   - Fast early exit: skips FFT whenever `|wyBlkMean| <= 2.0 dpm` (`STFT_WY_ABS_MIN_DPM`) or `stftCount < 500` (`20 s`).
   - Packs `re[i] = s[i] * w[i]` and `im[i] = (s[i] - dcSigned) * w[i]` (Hann window) into **one** `2048`-pt `DspFilters.radix2FftInPlace` call (`0 B` alloc), separating the two real spectra via conjugate symmetry:
     ```text
     pDc   = power(s * w,           f < 0.03 Hz)
     pDcAc = power((s - dc) * w,    f < 0.03 Hz)
     pPost = power((s - dc) * w,    0.05 <= f < 0.30 Hz)
     ratioDcPost   = pDc   / (pPost + 1.0)
     ratioDcAcPost = pDcAc / (pPost + 1.0)
     ```
   - **Stationary constant-bias exemption (`L775-784`):** Genuine constant sensor bias has steady DC with flat low-frequency AC (`|dcSigned| <= 10 dpm && |wyBlkMean| <= 10 dpm && halfDiffDpm <= 3.5 dpm && ratioDcAcPost <= 0.40`). Otherwise, any block with `ratioDcPost > 0.40` (`STFT_RATIO_VETO`) is vetoed as an intentional slow chair/head turn.
2. **Accel-independent arm high-motion cutoff (`L108-115, 685-701, 1114-1127`):**
   - Inside `finishBin(k)`, angular high-motion (`wx^2 + wy^2 + wz^2 > 100.0` = `10 deg/s`) is evaluated whenever `omegaSupport > 1e-9` - **completely independent of `accSupport` or `accFull`** (so an arm waving during an accelerometer dropout still increments `highMotionSinceBlk5S`). If `accSupport > 1e-9`, `acc^2 > 0.35^2` can also flag `highMotion`.
   - `highMotionSinceBlk5S[k]` accumulates `motionDt` capped at `40.0 s` and resets to `0.0` only on an admitted `blk5` (never prematurely zeroed by `onYawReset()`).
   - Seated extrapolation gates (`L1114-1127`): arms (`k >= 7`) require `blk5AdmittedCount >= 8` (`MIN_BLK5_APPLY_ARM`), staleness `<= 240.0 s`, and `highMotionSinceBlk5S <= 20.0 s` (`ACTIVE_ARM_HIGH_MOTION_LIMIT_S`, cutting `032604` sitting-arm excursion `-55%` `18.92 -> 8.45 deg`); body/legs (`0..6`) require `>= 0` blocks and `<= 360.0 s` staleness.
3. **Relaxed torso consensus safety fence (`L97-102, 916-974`) & `6T` mirroring (`L890-897, 1137-1144`):** On seated `7T/9T` (`adjUpY[0,1] > 0.35 && adjUpY[2] > 0.50`), arms only if initial 3-slot torso spread `<= 25.0 deg`, pulling any non-optical torso slot exceeding `25.0 deg` from the 3-slot circular median for `>= 20.0 s` back at `0.25 deg/s` (`24.0 deg` hysteresis reset). In `6T`, `WAIST` mirrors `HIP`.

### 3.4 `OnlineMountingEstimator` (`OME`): Coupled Cues, Butterworth Filter & `Event C` Conjugation

#### Front-End `50 Hz` Butterworth Filter, Lag Ring & Numerical Guards

`OME` steps at `50 Hz` (`PERIOD_NS = 20 ms`, `DT_GAP_RESET_S = 0.25 s`) and runs Kalman/servo updates at `5 Hz` (`DT_UPDATE_S = 0.20 s`). It runs two private 4th-order Butterworth Cytomic TPT-SVF filters (`DspFilters.stepButter4TptVec3`, `DspFilters.kt:82-129`):
- **Stream 1 (`4.2 Hz`):** `CHEST` linear accel (falling back `WAIST -> HIP` if `CHEST` is optical or accel-untrusted), driving `acChXzEma` (`tau = 0.50 s`).
- **Stream 2 (`3.0 Hz`):** HMD position with DC steady-state initialization and immediate `hmdSvfInit = false` + lag-ring reset on HMD outage (`L558-562, 694-713`).
- **`0.40 s` lagged HMD ring (`LAG_CAP = 64`, `dtL in [0.39, 1.0] s`, `L769-809`):** computes horizontal speed `tickSpd = hypot(vx, vz)`, walk azimuth `tickWdir = atan2(-vx, -vz)`, vertical rate `tickVyH`, HMD yaw rate `tickWHyDeg`, and HIP vertical yaw rate `tickWHpDeg` (from `oy[0]`; `OnlineMountingEstimator.kt:78-79, 791-792`).
- **Zenith `-r[5] > 0.0` & Frobenius `1e-12` guards (`IkMath.kt:233-251, 274-295`):**
  - `IkMath.hmdYawRadFromMat3` (`OnlineMountingEstimator.kt:610`): uses horizontal forward `(-r[2], -r[8])` when `hypot >= 0.25`; near HMD zenith (`hypot < 0.25`), branches on `-r[off + 5] > 0.0` (`atan2(r[1], r[7])` vs. `atan2(-r[1], -r[7])`) to eliminate `180 deg` pitch-through-zenith flips.
  - `IkMath.verticalYawRadFromMat3` (`OnlineMountingEstimator.kt:642`): `s = r[2] - r[6]`, `c = r[0] + r[8]`; returns `0.0` when `!finite || s^2 + c^2 < 1e-12` before `atan2(s, c)`.
  - `IkMath.svd2x2MountAxisInto`: floors `l2 = max(1e-12, 0.5*tr - disc)` and guards `nrm > 1e-12 && l1 > 1e-12`.

#### Three Coupled Observation Cues (`slots 0..6`, optical 6-DoF slots zeroed)

1. **Zone 1A: Strict Full-Torso Forward Bends (`slots 0..2`, `L62-64, 892-949, 1315-1362`):**
   - **Diagonal-lean rejection:** Requires simultaneous full-torso flexion (`ry[k] in (cos(82 deg), cos(28/25 deg))`, i.e., `ry[HIP] < cos(28 deg)`, `ry[WAIST] < cos(25 deg)` if `!is6T`, `ry[CHEST] < cos(25 deg)`, and tilt `< 82 deg` at `OnlineMountingEstimator.kt:931`), recently upright (`<= 5.0 s`), upright shins (`ry[5,6] > 0.84`), non-seated thighs (`ry[3,4] > 0.45`), `hRatio in [0.52, 0.87]`, `|wHy| <= 30`, `|wHp| <= 35 deg/s`, `omMag <= 150`, `edgeDiff <= 55`.
   - **Co-aligned azimuth:** Includes pre-BgRef `ahAppliedYawDeg9[k]` + `yawCompRad(k)`, requiring `|azCh - azHp| <= 12 deg`, `|azCh - hy| <= 12 deg`, `|azHp - hy| <= 12 deg`, and per-slot `|azK - hy| <= 12 deg` (`20 deg` for `WAIST`).
   - **SVD fit (`WIN_A_CAP = 160`, `2.52 s`):** `nA >= 4`, `IkMath.svd2x2MountAxisInto`, `planA >= 2.5`, `hypot(mxA, mzA) >= 0.20`, `|mA| <= 40 deg`, `sigRad = (2.0 or 3.0 deg) / max(0.40, meanSin)`, `TORSO_MIN_EV_S = 0.60 s`, `NORMAL_SLEW_DEG_S = 3.0 deg/s`.
2. **Zone 1B (Cue C): Conservative Common-Sign Walking Torso (`slots 0..2`, `L76-88, 950-1016, 1363-1388`):**
   - **Base gate:** Upright walking (`hRatio >= 0.82`, `vyH in [-0.15, 0.20]`, `spd >= 0.30 m/s`, bidirectional `min(dwFwd, dwBwd) <= 18.0 deg`, `|wHy| <= 30`, `|wHp| <= 30 deg/s`, `ry[0..2] >= 0.86`, `!ahPausedPosture`, `!ahSidewaysGaze`, `walkTorsoStreak >= 0.45 s`).
   - **Pre-BgRef `SVF4` settlement gate (`L985-991`):** Requires `ahCouplingActive && ahCalLocked && ahSvfBandOk && ahSvfNodeInfo9[k] >= minInfo` (`90.0` `CHEST`, `180.0` `HIP/WAIST`) and `|wrapDeg(ahSvfObsDeg9[k] - ahAppliedYawDeg9[k])| <= 3.5 deg`.
   - **Conservative common-sign residual (`L992-1003`):**
     ```text
     resApp = wrap(oy[k] + ahApplied + yc - hy)
     resSvf = wrap(oy[k] + ahSvf     + yc - hy)
     require |resApp| <= 35 deg AND |resSvf| <= 35 deg   (OnlineMountingEstimator.kt:995)
     res    = (resApp * resSvf > 0) ? sign(resApp) * min(|resApp|, |resSvf|) : 0.0
     ```
     Eliminates `< 3.5 deg` world-yaw drift bleed into persistent torso mounting.
   - **Fit (`WIN_TW_CAP = 128`, `2.52 s`):** `nTw >= 20`, `durTw >= 0.70 s`, `iqrDeg <= 5.5 deg`, `|med| <= 32 deg`, ramp deadband `2.2 deg` / ramp `3.0 deg`, `sigRad = (3.2 + 0.4 * iqrDeg) deg`, `TORSO_WALK_SLEW_DEG_S = 1.5 deg/s`, `TORSO_WALK_MIN_EV_S = 0.55 s`.
3. **Zones 2 & 3 (Cue B): Indoor Walking Leg Pairs (`slots 3..6`, `L54-56, 65-74, 1031-1290, 1389-1395`):**
   - **Base gate:** Forward walking (`spd >= 0.48 m/s`, `hRatio >= 0.80`, `vyH in [-0.12, 0.20]`, `dwHy <= 16.0 deg`, `|wHy| <= 24`, `|wHp| <= 28 deg/s`, `ry[HIP] >= 0.82`, `ry[CHEST] >= 0.80`, `acChXzEma in [0.12, 1.35]`, `|acChY| <= 2.8`, `|acCh| <= 3.5`, `!ahPausedPosture`).
   - **Per-leg pair (`WIN_B_CAP = 192`, `3.02 s`):** `ry[TH] >= 0.58`, `ry[SH] >= 0.65`, `walkStreak >= 0.58 s`, `dur >= 0.65 s`, `n >= 14`, plus `>= 1` sagittal thigh `omLoc_x` sign reversal over `>= 3` samples with `|omLoc_x| >= 0.35`.
   - **Dual-SVD axis fusion & deadband (`L1210-1288`):** Fuses `0.70 * angOm + 0.30 * angVown` (`planOm >= sqrt(4.5)`, `l1Sqrt >= 1.00 (TH) / 1.35 (SH)`, `wyRat <= 1.35 / 0.55`, `planV >= 2.2`, `|angVown - angOm| <= 12 deg`, shin world swing-plane agreement `|zoneWorldAng[sh] - zoneWorldAng[th]| <= 18.0 deg`), then applies continuous deadband `IkMath.rampDeadbandRad(mRawLeg, dbUse, 4.0)` with **`DB_TH_DEG = 5.5`**, **`DB_SH_DEG = 10.0`**, `DEADBAND_RAMP_DEG = 4.0`, `sigB = 3.8 * sqrt(6.0 / min(planOm^2, 25.0)) deg`, `LEG_MIN_EV_S = 0.55 s`, `NORMAL_SLEW_DEG_S = 3.0 deg/s`.
4. **1D Cauchy-Robust Kalman Update & Slip Boost (`L57-60, 90-91, 109-110, 1405-1466`):**
   - `INIT_VAR = (20 deg)^2`, `SLIP_VAR = (12 deg)^2`, `qProc = (0.6 deg)^2 * dtUpd`, Cauchy scale `10 deg` (`35 deg` during `slipActive`), weight floor `0.05`, clamped `|mHat| <= 30.0 deg`.
   - Same-sign innovation `|innov| > 6.0 deg` with `evidenceS >= 1.0 s` sustained `>= 1.8 s` activates slip boost (`stateVar >= SLIP_VAR`, slew `>= 6.0 deg/s` until `|mEst - mHat| < 1.5 deg`). Persistence throttles at `>= 5.0 s` and `>= 0.5 deg`.

#### `Event C` `om_yaw_comp` Downstream Conjugation Across Tap Yaw Resets

When a user triggers a tap `resetYaw()` while `OME` holds a non-zero mounting estimate `m_hat` (e.g., `R_SH = -18 deg` on `023041 @ 1150.0 s`):
- **Calibrated mode (`calibratedMode == true`):** `resetYaw()` directly composes `m_hat` into `yawFix` (`extraYawOffsetRad`); `YawGaugeLedger.onYawReset()` sets `omYawCompRad[s] = 0.0`.
- **Uncalibrated mode (`calibratedMode == false`):** `resetYaw()` zeroes raw `R_adj` without knowing `m_hat`, so applying `R_adj * Ry(-m_hat)` alone would jump the bone by `-m_hat`. Instead, `YawGaugeLedger.onYawReset()` latches `omYawCompRad[s] = mHatRad[s]`, and downstream apply (`HeadingActuator.kt:1061-1088`, `OnlineMountingEstimator.kt:1539-1677`) performs exact conjugation:

```text
qWorld_after_heading = Ry(+psi_AH) * qWorld_raw
qOut = ((Ry(+om_yaw_comp) * (qWorld_after_heading * Ry(-m_hat))) * rotOff)
     = Ry(psi_AH + om_yaw_comp) * R_adj * Ry(-m_hat) * rotOff
```

Applied strictly via `Bone.setRotationRaw` (`0.000000 mm` stretch, preserving `Bone.rotationOffset`, matching stock `waistSlot` / `HIP -> WAIST` dropout fallback, syncing upper-chest derived arm bones, and skipping dedicated foot trackers), followed by `skeleton.recomputeExtendedModelsPostAutoHeadingPrimitive` with combined left yaw `om_yaw_comp + psi_AH`. Because both `Svf4FastObserver` and `BackgroundBody` subtract `om_yaw_comp` from measured deltas (`Chapter 02`), estimators converge cleanly to true drift with **zero `2x` double-counting** (cutting `023041` post-R1 `L_TH` MAE `8.98 -> 2.26 deg`).

---

## 4. Constants & Equations Table

Base code path: `server/core/src/main/java/dev/slimevr/tracking/processor/ik/`.

| Symbol / Constant | Value | Code (`file:line` @ `ebd6b198b`) | Physical Reason / Bug Prevented | Provenance Report |
|---|---|---|---|---|
| `SAMPLE_HZ` / `BLK_SAMPLES` / stagger | `25 Hz` (`40 ms`) / `125` (`5 s`) / `(slot*14) % 125` | `SeatedLyingDriftEstimator.kt:30, 53-57, 311, 1056` | Integrates complete `0.2-0.4 Hz` breath cycles (cuts collider `-3.2..-6.5 dpm`, `7.3x` `wy` std); stagger cuts peak cost `11.3x` | [SEATED_LYING_DRIFT_SUBSPACE_STUDY.md](../../results/research/SEATED_LYING_DRIFT_SUBSPACE_STUDY.md), [TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md](../../results/research/TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md) |
| `LEAK_5S` / `LEAK_10S` / `HUBER_DELTA_BLK_DPM` | `0.3072` -> `0.1816`, `<= 6 deg` pair, `3.5 dpm` | `SeatedLyingDriftEstimator.kt:81-86, 787-823` | Pairs adjacent same-pose `5 s` blocks into `10 s` update when `0.30 Hz` boxcar respiration leakage exceeds `sigma` | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| `blk5` admission gates | `hipAcc<=0.55`, `tilt<6 deg`, `wxz<1.20 deg/s`, `acc<0.30`, `\|wy\|<18 dpm` | `SeatedLyingDriftEstimator.kt:58-62, 567-581, 839-879` | Rejects active motion and Vive-HIP optical blind spots (`WAIST -> CHEST -> max TH` fallback) | [SEATED_LYING_DRIFT_SUBSPACE_STUDY.md](../../results/research/SEATED_LYING_DRIFT_SUBSPACE_STUDY.md) |
| `3D_PCB_RLS_2comp` priors & forgetting | `sigma_pcb=2.5`, `sigma_walk=6.0 dpm`, `lam_c0=1e-4`, `tau=3600 s` | `SeatedLyingDriftEstimator.kt:49, 72-79, 260-266, 827-833` | Separates 3D PCB bias from walking drift and per-reset offset across `Stand -> Sit -> Supine -> Side-Lie` | [SEATED_LYING_DRIFT_SUBSPACE_STUDY.md](../../results/research/SEATED_LYING_DRIFT_SUBSPACE_STUDY.md) |
| Loewner `varPost` & shrinkage | `inverseLeading3FromCholesky`, `db=max(0.60, 1.20*sqrt(varPost))`, `cap=12 dpm` | `IkMath.kt:918-941`; `SeatedLyingDriftEstimator.kt:92-95, 382, 448-471` | `A^-1 >= A^-1 A_obs A^-1` eliminates `5x5` inverse & `Cov_b_noise`; keeps unmeasured `g_perp` axes quiet | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| `B2` rollover & yaw-reset cap | `PHI_SVF_SPAN_MAX_MIN=6.0`, `q_rw^2=2.25`, `huber=6 deg`, `tr<=15.0` | `SeatedLyingDriftEstimator.kt:76-79, 87-90, 1204-1277` | Prevents `O(t^2)` `A_obs` blowup (`94,137` on 2-hr wear) and `-11 deg` post-reset reclined chest pull; `schurMarginalizeC0Only` preserves `b_walk` | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| `STFT_NFFT` / `STFT_RATIO_VETO` | `2048`-pt packed (`1500` cap, `>= 500`), `\|wy\|>2 dpm`, `<= 0.40` | `SeatedLyingDriftEstimator.kt:64-70, 473-559, 765-785` | Vetoes intentional slow chair/body turns while exempting steady constant sensor bias (`<= 10 dpm`, `halfDiff <= 3.5`) | [SEATED_LYING_DRIFT_SUBSPACE_STUDY.md](../../results/research/SEATED_LYING_DRIFT_SUBSPACE_STUDY.md) |
| `MAX_STEP_DT_S` two-boundary hitch fix | `<= 0.25 s`, `integrateBins` (`0.04 s` grid), `max(prevAcc, \|acc\|)` | `SeatedLyingDriftEstimator.kt:55, 626-763`; `HeadingActuator.kt:554-560` | Preserves exact `125` hip / `500` STFT counts across `42 ms` hitches (stops `+1.49 deg` hip veto bypass) | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md) |
| `ARM_HIGH_MOTION_OMEGA_DPS_SQ` / limit | `100.0` (`10 deg/s`) accel-independent, `20.0 s` limit (`40 s` cap), `MIN_BLK5=8` | `SeatedLyingDriftEstimator.kt:108-115, 685-701, 1114-1127` | Cuts `032604` sitting-arm excursion `-55%` (`18.92 -> 8.45 deg`) even during accel dropouts | [ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md](../../results/research/ALPHA_V2_ONLINE_CLEAN_ROOM_AND_AUDIT_20261213.md), [TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md](../../results/research/TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md) |
| `OME` private `50 Hz` Butterworth | `4.2 Hz` chest, `3.0 Hz` HMD, `20 ms` / `0.20 s` update | `OnlineMountingEstimator.kt:25-27, 46-49, 652-717`; `DspFilters.kt:82-129` | Preserves `\|H(2 Hz)\| = 0.999` vs. `FrontEndSignalBus` `Crit4` `0.480` (`2.08x` passband mismatch) | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| Zone 1A full-torso bends | `HIP >= 28`, `WAIST/CHEST >= 25 deg` (`<= 82`), az `<= 12 deg` (`20` waist), `planA >= 2.5` | `OnlineMountingEstimator.kt:62-64, 892-949, 1315-1362` | Rejects diagonal upper-body leans/twists (`075537 @ 11.3 min`) via bilateral torso flexion + azimuth co-alignment | [KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md](../../results/research/KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md) |
| Cue C walking torso | `spd >= 0.30 m/s`, `\|svf - app\| <= 3.5 deg`, `minInfo 90/180`, common-sign min, `db 2.2 / ramp 3.0`, `1.5 deg/s` | `OnlineMountingEstimator.kt:76-88, 950-1016, 1363-1388` | Solves torso mounting during normal room walking while blocking `< 3.5 deg` yaw-drift bleed and `BgRef` feedback | [BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md](../../results/research/BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md) |
| Cue B indoor walking leg pairs | `spd >= 0.48 m/s`, `dwHy <= 16 deg`, `DB_TH=5.5`, `DB_SH=10.0`, `ramp=4.0 deg`, `D_SWING<=18 deg`, `0.70/0.30` dual-SVD | `OnlineMountingEstimator.kt:54-56, 65-74, 1031-1290` | Tolerates natural duck-foot toe-out and indoor shuffling while cleanly solving gross leg mounting errors | [TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md](../../results/research/TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md) |
| Zenith `-r[5] > 0` & Frobenius `1e-12` | `hypot < 0.25 -> -r[5] > 0`; `s^2+c^2 < 1e-12 -> 0` | `IkMath.kt:233-251, 274-295`; `OnlineMountingEstimator.kt:610, 642` | Prevents `180 deg` overhead zenith pitch flips and near-zero Frobenius sign chatter | [TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md](../../results/research/TRACK1_TRACK2_VERIFICATION_AND_OPTIMIZATION_20261129.md) |
| `Event C` `om_yaw_comp` conjugation | `Ry(psi_AH + om_yaw_comp) * R_adj * Ry(-m_hat)` | `YawGaugeLedger.kt:53-81`; `HeadingActuator.kt:1061-1088`; `OnlineMountingEstimator.kt:1539-1677` | Eliminates `+10..+18 deg` post-reset shin jumps (`023041 @ 1150 s`) and `2x` mount double-counting | [AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md](../../results/research/AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md), [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |

---

## 5. Edge Cases, Failure Modes & Verified Invariants

1. **Tracker replacement & `lastChipTickNs` preservation (`onSensorBindingsChanged`):** Replacing or reconnecting one tracker (e.g., an arm) previously reset the shared chip-interval clock, hiding `> 250 ms` dropouts on `HIP` and other untouched slots. In `alpha/v2`, `IkHeadingManager.kt:903-914` calls `seatedLyingDrift.resetSlot(k)` strictly for changed bits, and `HeadingActuator.onSensorBindingsChanged(changed)` zeroes `chipReceipt[k]` only for changed bits while calling `reset(clearYaw = false, fixed = true, resetChipClock = false)` (`HeadingActuator.kt:537-545, 594-601`).
2. **Sit-stand `C^0` continuity (`<= 0.0501 deg`):** Transitioning between seated `HOLD` and active upright walking hands off applied seated drift smoothly into `HeadingActuator` without jumps (`26/26` Track 1 scenarios PASS, `<= 0.0501 deg` max discontinuity).
3. **Optical 6-DoF trackers & mixed setups:** In `SeatedLyingDriftEstimator`, if `HIP` is an optical 6-DoF tracker (`hasAcceleration == false`), the `blk5` whole-body quiet check falls back to the first physical IMU in `[WAIST, CHEST, max(L_TH, R_TH)]`. In `OnlineMountingEstimator`, optical 6-DoF slots are explicitly zeroed (`zeroOpticalSlot`, `L319-331, 621-623`) so zero-drift optical trackers never receive mounting offsets, while the `4.2 Hz` chest stream falls back `WAIST -> HIP` if `CHEST` is optical or accel-untrusted.
4. **HMD outages, pauses, treadmills & pole spins:**
   - On HMD outage or `pauseTracking`, `OME` resets `hmdSvfInit = false` and clears its `0.40 s` lag ring so `(0, 0, 0)` dummy poses never fabricate walk speed spikes (`L558-562, 694-713`).
   - On VR harness treadmills (`TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md`), Cue C and Cue B stay safely dormant (`0` false pulls) while Zone 1A bends remain active; on high-G pole spins (`up to 4.03 m/s` sideways), `OME` stays airtight (`0.0000 deg` false pull).
   - **Known open boundary:** Because `SeatedLyingDriftEstimator.inSeatedMode` keys on `PAUSED_POSTURE`, extreme high-G/inverted aerial moves can arm `inSeatedMode` (`33.2..90.6%` with `blk5 = 0`), and body/leg slots `0..6` do not carry the arm `20 s` high-motion extrapolation cutoff (`TREADMILL_AND_POLE_SWING_RESEARCH_20261201.md`).
5. **Downstream `Bone.rotationOffset` & extended-model order:** `OME.applyDownstreamToBones` preserves `Bone.rotationOffset`, mirrors stock `waistSlot` / `HIP -> WAIST` dropout fallback, syncs upper-chest derived arm bones, skips dedicated physical foot trackers, and runs strictly **before** `recomputeExtendedModelsPostAutoHeadingPrimitive(yc + yawRad)` so `85%`-shin-blended knees never receive `100%` thigh yaw (`0.000000 mm` bone stretch).

---

## 6. Key Discarded `NO-GO` Alternatives & Physical Walls

| Discarded Alternative / Physical Wall | Quantitative Failure / Governing Mechanism | Provenance Report |
|---|---|---|
| **Frame-level stillness gate (`\|omega_xz\| < 1.5 deg/s`) on seated chest (`NO-GO`)** | Asymmetric `0.2-0.4 Hz` respiration (`corr(wy, wz) = +0.467`) creates a statistical collider fabricating `-3.20..-6.52 dpm` fake drift on zero-drift controls | [SEATED_LYING_DRIFT_SUBSPACE_STUDY.md](../../results/research/SEATED_LYING_DRIFT_SUBSPACE_STUDY.md) |
| **Monolithic `5x5` Downstream ESKF (`ER-RLS` + Spike-and-Slab + `IGG-III` + `PSKF` + `CUSUM`, `Stage 3B`, `NO-GO`)** | All `36` variants failed `27/27` Spark: double-shrinkage suppressed genuine slow `WAIST` drift (`232252 +2.12 -> +0.12..+1.28 dpm`) and regressed `eyaw_causal_p95` (`41.55 -> 43.80 deg`), `eyaw_upright_p95` (`37.26 -> 40.13 deg`), and `b_bias45_vec_rmse` (`2.436 -> 3.342 dpm`) | [STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md](../../results/research/STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md), [CONTROL_THEORY_HEADING_BIAS_RESEARCH.md](../../results/research/CONTROL_THEORY_HEADING_BIAS_RESEARCH.md) |
| **Isolated `quietStandDriftApply` & arm post-sit tweaks (`NO-GO`)** | Regressed live on Spark (`STAGE3B` live addendum); upright `HOLD` remains cleanly decoupled from seated bias extrapolation | [STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md](../../results/research/STAGE3B_ESKF_AND_UHAT_VERDICT_20261129.md) |
| **Unbounded `phi_pcb` without rollover + dropping `varPost` when `blk5 >= 1` (`NO-GO`)** | `O(t^2)` `A_obs` leverage explosion (`tr = 94,137` on 2-hr wear) collapsed orthogonal `b_perp` variance and fabricated `-11.0 deg` reclined chest pulls; fixed by `B2` `6.0 min` rollover + Loewner `varPost` | [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| **Rank-1 single-attitude 3D bias wall (Physical Wall)** | A single stationary gravity vector `g_pcb` observes only scalar `g_pcb^T b_pcb`; separating all 3 PCB axes requires `K >= 3` non-coplanar attitudes (`Tedaldi et al. 2014`), and DC bias vs. `~1 dpm` ultra-slow turning is indistinguishable without spectral/kinematic cues | [SEATED_LYING_DRIFT_SUBSPACE_STUDY.md](../../results/research/SEATED_LYING_DRIFT_SUBSPACE_STUDY.md) |
| **Online rest-accelerometer bias learning (`NO-GO`)** | VQF already absorbs static accel bias down to `0.01-0.17 mg` (`<= 2.1 cm` over `5 s` vs. `140-190 cm` VQF `tauAcc ~ 4.2 s` tilt leak) | [LESSONS_LEARNED.md](../../LESSONS_LEARNED.md) |
| **`Biomech #1` live knee-hinge leg mounting (`HOLD` / Parked, reverted)** | Single-clip `065729` win (`9.70 -> 3.56 deg`) failed closed-loop `28/28` Spark (`65` regressions, `unexplained_causal_yaw 1257 -> 2122 [+865]`, wrong-sign shin pulls up to `-19.65 deg` on `031059`) because live leg-mount updates twisted hip/waist heading | [KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md](../../results/research/KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md) |
| **Uncoupled bow-only mounting, diagonal chest-only bends & slow bidirectional legs (`NO-GO`)** | Bow-only hid walking torso error and leaked `< 3.5 deg` drift into mounts; chest-only bends aliased diagonal leans (`075537 @ 11.3 min`); slow bidirectional walking (`Change #2`) let indoor shuffling and toe-out drag leg mounts off travel axis | [KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md](../../results/research/KNEE_HINGE_MOUNTING_AND_BIOMECHANICS_SURVEY_20261130.md) |
| **Online upper-arm mounting (`slots 7..8`) (`NO-GO`)** | Humeral axial carry, `20-48%` axial STA (`Cutti 2005/2006`), and roll ambiguity make causal IMU-only online arm mounting unobservable without forearm/wrist trackers | [HUMERAL_STA_AND_CLAVICLE_RISE_BRIEF_20261213.md](../../results/research/HUMERAL_STA_AND_CLAVICLE_RISE_BRIEF_20261213.md) |
| **Reading post-BgRef yaw in `OME` Cue C & merging `OME` Butterworth into `FrontEndSignalBus` (`NO-GO`)** | Post-BgRef read closed a mounting-heading loop (`234658` `2.247 -> 3.838 deg`); `Crit4` vs. Butterworth creates a `2.08x` passband mismatch at `2 Hz` | [BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md](../../results/research/BACKGROUND_REFERENCE_ESTIMATOR_DESIGN_AND_VALIDATION_20261201.md), [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |
| **Uncompensated `resetYaw()` with non-zero `m_hat` (`NO-GO`)** | Either snapped bones `+10..+18 deg` (`023041 R_SH`) or doubled `om_yaw_comp` across `17/59` yaw resets until downstream conjugation and estimator subtraction landed together | [AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md](../../results/research/AUTOMOUNT_REUSE_AND_ARM_SCHUR_GUARD_20261208.md), [DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md](../../results/research/DEC8_OVERNIGHT_PHYSICS_AND_023041_AUDIT_20261209.md) |

---

## 7. Cross-Links

- **Architecture Hub & Physics Guide:** [System Architecture Overview](../README.md) | [Human Physics Guide](../HUMAN_PHYSICS_GUIDE.md) | [Automated Code Map](../../CODE_MAP.md)
- **Sibling Design Chapters:**
  - Chapter 01: [Front-End Signal Bus & Hardware Chaos Guards](01_frontend_and_guards.md)
  - Chapter 02: [Fast Observers, 3D Strap Learning (`OTPE`) & `YawGaugeLedger`](02_fast_observers_and_straps.md)
  - Chapter 03 (this document): [Seated/Lying 3D PCB Drift & Coupled Online Mounting](03_seated_drift_and_online_mounting.md)
  - Chapter 04: [Background Reference Estimator (`50 Hz / 5-min`), `CooperativePacer` & Live Per-Arm Circular HMM](04_background_reference_and_arms.md)
  - Chapter 05: [Heading Actuator, Reset Tiers, Rigid 3D Cosserat Spine (`M2c`) & Seated Lower-Body](05_actuator_spine_and_skeleton_output.md)
  - Chapter 06: [Unified Calibration, Live Swap, Session Shift & Phase 2 Roadmap](06_calibration_swaps_and_phase2_roadmap.md)
- **Foundational Attribution & History:** [References](../../references/REFERENCES.md) (notably Kok, Hol & Schon 2017; Tedaldi, Pretto & Menegatti 2014; Bates et al. 2010; Tadi et al. 2017; Cooley & Tukey 1965; Di Raimondo et al. 2022; Nazarahari & Rouhani 2019; Seel, Schauer & Raisch 2012/2014; Ancillao et al. 2021; Weygers et al. 2021) | [Lessons Learned](../../LESSONS_LEARNED.md) | [Development Story](../../DEVELOPMENT_STORY.md)
