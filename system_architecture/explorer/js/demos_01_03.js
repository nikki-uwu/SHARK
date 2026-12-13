/* SHARK alpha/v2 Interactive Physics Explorer - Modules 1, 2, 3
 * Module 1: 1-Frame Signal Waterfall (HumanSkeleton.updatePose @ ebd6b198b)
 * Module 2: Front-End & Chaos Guards (Polarity Rz180, HmdRecenterGuard, Pause, lastAccelTickNs)
 * Module 3: 6 Hz Wobble (SVF4) & 3D Strap Lever Arm (OTPE + Cauchy-4)
 * Pure classic IIFE: zero ES modules, zero fetch, zero external URLs, 100% pure ASCII.
 */
(function () {
  'use strict';

  var E = window.SHARK_EXPLORER;
  if (!E || typeof E.registerDemo !== 'function') {
    return;
  }

  var P = E.palette;
  var M = E.math;
  var D = E.draw;

  var FONT_SANS = 'system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif';
  var FONT_MONO = 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace';

  function fmtSigned(v, dec) {
    if (!isFinite(v)) return '0';
    var d = dec !== undefined ? dec : 2;
    return (v >= 0 ? '+' : '') + v.toFixed(d);
  }

  function jumpLabelFor(modId, fallbackTitle) {
    var d = E.demos && E.demos[modId];
    var title = (d && (d.shortTitle || d.title)) ? (d.shortTitle || d.title) : fallbackTitle;
    return 'Open Module ' + modId + ': ' + title + ' ->';
  }

  function fitText(ctx, text, maxW) {
    var s = String(text || '');
    if (maxW <= 12) return '';
    if (ctx.measureText(s).width <= maxW) return s;
    var ell = '..';
    var ew = ctx.measureText(ell).width;
    var lo = 0;
    var hi = s.length;
    while (lo < hi) {
      var mid = (lo + hi + 1) >> 1;
      if (ctx.measureText(s.slice(0, mid)).width + ew <= maxW) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    return lo > 0 ? s.slice(0, lo) + ell : '';
  }

  function drawPulseDot(ctx, x, y, color, r) {
    var rad = r || 4;
    ctx.save();
    ctx.beginPath();
    ctx.arc(x, y, rad * 2.1, 0, Math.PI * 2);
    ctx.fillStyle = D.alphaColor(color, 0.28);
    ctx.fill();
    ctx.beginPath();
    ctx.arc(x, y, rad, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.beginPath();
    ctx.arc(x, y, rad * 0.45, 0, Math.PI * 2);
    ctx.fillStyle = P.white;
    ctx.fill();
    ctx.restore();
  }

  function samplePolyline(pts, u) {
    if (!pts || pts.length === 0) return { x: 0, y: 0 };
    if (pts.length === 1) return pts[0];
    var segLens = [];
    var total = 0;
    var i;
    for (i = 0; i < pts.length - 1; i++) {
      var l = Math.hypot(pts[i + 1].x - pts[i].x, pts[i + 1].y - pts[i].y);
      segLens.push(l);
      total += l;
    }
    if (total < 1e-6) return pts[0];
    var target = M.clamp(u, 0, 1) * total;
    var acc = 0;
    for (i = 0; i < segLens.length; i++) {
      if (acc + segLens[i] >= target || i === segLens.length - 1) {
        var frac = segLens[i] > 1e-6 ? (target - acc) / segLens[i] : 0;
        return {
          x: M.lerp(pts[i].x, pts[i + 1].x, frac),
          y: M.lerp(pts[i].y, pts[i + 1].y, frac)
        };
      }
      acc += segLens[i];
    }
    return pts[pts.length - 1];
  }

  function drawPolyEdge(ctx, pts, opts) {
    if (!pts || pts.length < 2) return;
    var o = opts || {};
    var col = o.color || P.cyan;
    var lw = isFinite(o.width) ? o.width : 1.7;
    var alpha = isFinite(o.alpha) ? o.alpha : 0.75;
    var dash = o.dash || null;

    ctx.save();
    ctx.strokeStyle = D.alphaColor(col, alpha);
    ctx.lineWidth = lw;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    if (dash && dash.length > 0) ctx.setLineDash(dash);

    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (var i = 1; i < pts.length; i++) {
      ctx.lineTo(pts[i].x, pts[i].y);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    var p0 = pts[pts.length - 2];
    var p1 = pts[pts.length - 1];
    var dx = p1.x - p0.x;
    var dy = p1.y - p0.y;
    var len = Math.hypot(dx, dy);
    if (len > 1) {
      var ux = dx / len;
      var uy = dy / len;
      var hl = o.headLen || 7;
      var hw = hl * 0.48;
      var bx = p1.x - ux * hl;
      var by = p1.y - uy * hl;
      ctx.fillStyle = D.alphaColor(col, Math.min(1, alpha + 0.15));
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(bx - uy * hw, by + ux * hw);
      ctx.lineTo(bx + uy * hw, by - ux * hw);
      ctx.closePath();
      ctx.fill();
    }

    if (o.pulseActive && isFinite(o.pulsePhase)) {
      var u = ((o.pulsePhase % 1) + 1) % 1;
      var pt = samplePolyline(pts, u);
      drawPulseDot(ctx, pt.x, pt.y, col, o.pulseRadius || 3.4);
    }
    ctx.restore();
  }

  /* ==========================================================================
   * MODULE 1: 1-Frame Signal Waterfall (HumanSkeleton.updatePose @ ebd6b198b)
   * ========================================================================== */

  var M1_BLOCKS = [
    {
      id: 's0',
      step: 'STEP 0',
      title: '0. StayAligned & Tap',
      sub: 'Per-slot arb + userHeight',
      zone: 'raw',
      color: P.cyan,
      jumpMod: 2,
      jumpFallback: 'Front-End & Chaos Guards',
      timing: '0 B/tick | 200 Hz',
      summary: 'Runs TapDetection, UserHeightCalibration, and per-slot StayAligned arbitration before SHARK touches any sensor stream.',
      decision: 'SHARK claims slots 0..8 only when >= 6T IMU operational; physical feet, forearms, and external 6-DoF optical trackers keep StayAligned + SHARK downstream yaw feed.',
      kv: [
        { k: 'Code Anchor', v: 'HumanSkeleton.kt:587-613' },
        { k: '8T Foot Ownership', v: 'isTrackerControlledByShark*' },
        { k: 'Foot Yaw Feed', v: 'getDownstreamYawRadForTracker' },
        { k: 'Bypass Mode', v: 'sharkEnabled=false restores all' }
      ],
      bullets: [
        'Fixes user2 3-layer physical foot bug: feet track SHARK shin yaw instead of twisting backward.',
        'External 6-DoF optical trackers (Vive/Tundra/OSC) are isolated from IMU drift and StayAligned suppression.',
        'Master SHARK OFF bypass deduplicates all trackers via IdentityHashMap and restores vanilla SlimeVR.'
      ]
    },
    {
      id: 's1a',
      step: 'STEP 1a',
      title: '1a. preUpdatePose',
      sub: 'HmdGuard + Bus + Posture',
      zone: 'raw',
      color: P.cyan,
      jumpMod: 2,
      jumpFallback: 'Front-End & Chaos Guards',
      timing: '0 B/tick | 0.00 ms lag',
      summary: 'Canonical Layer 0-1 entry inside IkHeadingManager.preUpdatePose(nowNs): freezes on pauseTracking, runs HmdRecenterGuard, updates 3.0 Hz SVF4 FrontEndSignalBus, SharedRawPoseRing (50 Hz), and acyclic PostureAndStandingState.',
      decision: 'All estimators ingest unfiltered Tracker.getPhysicsRotation() and independent lastAccelTickNs freshness (-80.1% trimmed Tracker.kt contract) with zero stock smoothing lag.',
      kv: [
        { k: 'Code Anchor', v: 'IkHeadingManager.kt:720-795' },
        { k: 'HMD Guard', v: '90 ms SE(2) + 55 ms optical hold' },
        { k: 'Signal Bus', v: '3.0 Hz SVF4 (1e-20 FTZ) + p_neck' },
        { k: 'Off-Head Gate', v: 'Acyclic PostureState.hmdOffHead' }
      ],
      bullets: [
        'pauseTracking freezes every module immediately and flushes rings on unpause (even < 0.15 s).',
        'SharedRawPoseRing (50 Hz, 886 KiB SoA) feeds PostureState, SessionShiftDetector, and LiveSwapMonitor.',
        'p_neck = p_hmd + headShift*R[:,2] - neckLength*R[:,1] with wHmd <= 180 deg/s cuts chest noise 3.6x.'
      ]
    },
    {
      id: 's1b',
      step: 'STEP 1b',
      title: '1b. Polarity & OTPE',
      sub: '4-op Rz + 3D Straps + CoM',
      zone: 'raw',
      color: P.cyan,
      jumpMod: 3,
      jumpFallback: 'SVF4 Wobble & OTPE Straps',
      timing: '0 B/tick | 1 Hz 6x6 solve',
      summary: 'TrackerAccelPolarityMonitor (50 Hz 4-op R_z + lazy 21-ch Stage 2) isolates protocol <22 Rz180 aux IMUs, then OTPE learns 3D skin-strap lever arms u_hat (E0..E5, E8) and runs the [0.25, 0.90] Hz CoM LP4+HP2 filter.',
      decision: 'Continuous Cauchy-4 residual weighting w = 1 / (1 + (r / d_e)^4) rejects in-place pokes while quiet BCLS debiasing and 16/22/80 spectral gates lock torso straps without quiet-stand false locks.',
      kv: [
        { k: 'Polarity Guard', v: '4-op Rz live | 24/24 O_24 batch' },
        { k: 'OTPE Lock Gates', v: 'Torso 16/22/80 | Legs minEig>=40' },
        { k: 'R_right Transport', v: 'FP64 0.5..75 deg + cold-boot mask' },
        { k: 'Arms E6/E7', v: 'Excluded (-16..+22 deg scapula)' }
      ],
      bullets: [
        'EB_VER verifies warm strap priors across resets and polarity confirmation instead of wiping.',
        'Cold-boot unmounted slot mask eliminates Day-2 Auto-Mount strap wipes (0/160 corrupted).',
        'Publishes atomic leaf copyHeadingSnapshot() with zero Ref$* boxes for Svf4FastObserver.'
      ]
    },
    {
      id: 's1c',
      step: 'STEP 1c',
      title: '1c. FastObs, OME & Act',
      sub: 'BodyHeading + Seated + HOLD',
      zone: 'raw',
      color: P.cyan,
      jumpMod: 5,
      jumpFallback: 'Neck Pivot & 3-DOF Wall',
      timing: 'Async IkAux-Worker | 0 B/tick',
      summary: 'Ingests 25 Hz ring samples for async Svf4FastObserver (BodyHeading exact 7-node + 3-edge torso triangle), steps OnlineMountingEstimator (pre-BgRef online[7]), SeatedLyingDriftEstimator (5 s blk5 + STFT), HeadingActuator.stepHeading(), and Shift/Swap monitors.',
      decision: 'Unified hold-on-zero-evidence across chest, legs, and arms (TinyOri retired) prevents zero-bleed; V3 keeps fast torsoSupport decoupled from HeadingActuator.blendBody().',
      kv: [
        { k: 'BodyHeading', v: '112 L algebraic 2-node loop (4.5e-7 deg)' },
        { k: 'Pause-Clock Cap', v: '<= 60 s wall / <= 10 s pause' },
        { k: 'Event C Gauge', v: 'YawGaugeLedger lock-free seqlock' },
        { k: 'Shift / Swap', v: '20 s upright / 5 s paced EcoQoS' }
      ],
      bullets: [
        'Causal downstream consumers (OME, SeatedDrift, gaze) read strictly pre-BgRef getOnlineAppliedYawDeg().',
        'SeatedLyingDriftEstimator integrates full 5 s breath cycles + B2 6-min phi_pcb rollover.',
        'HeadingActuator arbitrates live Svf4FastObserver, BgRef hindsight, SeatedDrift, and HOLD.'
      ]
    },
    {
      id: 'bg',
      step: 'ECOQOS LANE',
      title: 'BgRef 50 Hz / 5-min',
      sub: 'Smoother + 6-DoF Arm HMM',
      zone: 'bg',
      color: P.violet,
      jumpMod: 8,
      jumpFallback: 'Background Hindsight',
      timing: '0.35 ms / 12 ms | 5.95 MiB',
      summary: 'Flat-load non-causal 50 Hz / 5-minute / 15 s-stride smoother running off the pose thread via CooperativePacer (Windows EcoQoS / Linux SCHED_IDLE) inside a lazy 5.9526 <= 6.0 MiB primitive arena.',
      decision: 'Bridges quiet stretches with 4.2 Hz zero-phase zpSVF4, solves body heading + straps, and runs independent per-arm 7.5 s circular S1 Forward-Backward HMMs (V_SCH25_SCL + V2_MIRAGE block-Schur + G1..G8).',
      kv: [
        { k: 'Lazy Footprint', v: '5.9526 <= 6.0 MiB (0 B if <6T/OFF)' },
        { k: 'Alloc Contract', v: '0 B/tick ingest | 0 B/slice solve' },
        { k: 'Arm Epochs', v: 'Independent armEpochLeft / Right' },
        { k: 'C2 JIT Safety', v: 'Max method 4,043 B < 7,000 B' }
      ],
      bullets: [
        'Zero-catch-up LockSupport.parkNanos pacing eliminates VR frame-pacing sawtooth bursts.',
        'Transient chest RF dropout stays HOLD rather than permanently retiring valid arm solves.',
        'Publishes atomic snapshot consumed by HeadingActuator and OTPE (anisotropic leg cap <= 0.5*eigLv).'
      ]
    },
    {
      id: 's2',
      step: 'STEP 2',
      title: '2. updateTransforms()',
      sub: 'Stock FK + HIP->WAIST',
      zone: 'fk',
      color: P.muted,
      jumpMod: 2,
      jumpFallback: 'Front-End & Chaos Guards',
      timing: 'Stock FK Baseline',
      summary: 'Computes the baseline SlimeVR forward kinematics pose from tracker display rotations before crossing the SHARK Downstream Firewall.',
      decision: 'Includes HIP -> WAIST RF-dropout fallback when hipTracker.status.sendData == false and shortest-hemisphere interpR/lerpR blending to prevent 6T 108-180 deg waist flips.',
      kv: [
        { k: 'Code Anchor', v: 'HumanSkeleton.kt:617, 927-935' },
        { k: 'RF Dropout Fix', v: 'HIP offline -> live WAIST fallback' },
        { k: 'Hemisphere Safe', v: 'interpR / twinNearest (no interpQ)' },
        { k: 'Firewall Rule', v: 'Raw Zone never reads post-Step-2' }
      ],
      bullets: [
        'HIP -> WAIST display fallback never mutates FrontEndSignalBus slot 0 history.',
        'Resolves waistSlot in stock-FK priority (waist -> chest -> hip -> upperChest).',
        'Separates upstream estimation cleanly from downstream skeletal mutation.'
      ]
    },
    {
      id: 's3',
      step: 'STEP 3',
      title: '3. applyAutoHeading()',
      sub: 'Yaw + OME + ExtRecompute',
      zone: 'down',
      color: P.emerald,
      jumpMod: 5,
      jumpFallback: 'Neck Pivot & 3-DOF Wall',
      timing: 'Post-Firewall | Pure SO(3)',
      summary: 'First block past the Downstream Firewall: applies HeadingActuator yaw and OME Event C conjugation Ry(psi_AH + om_yaw_comp) * R * Ry(-m_hat), syncs upper-chest derived shoulder bones, and recomputes extended knee/pelvis/spine models.',
      decision: 'Skipped completely when pauseTracking is true (preventing >100 deg in 50 ms delta compounding). Runs recomputeExtendedModelsPostAutoHeadingPrimitive() so 85%-shin knees never twist.',
      kv: [
        { k: 'Code Anchor', v: 'HeadingActuator.kt:1082' },
        { k: 'Bone Mutation', v: 'setRotationRaw / setRotation(offset)' },
        { k: 'Shoulder Sync', v: 'syncUpperChestDerivedArmBones()' },
        { k: 'Value-Class Fix', v: 'Primitive Float params (kotlinc)' }
      ],
      bullets: [
        'Zero upstream self-feedback: mutated bones are never fed back into raw tracker estimators.',
        'Syncs upperChest-derived shoulder/untracked arm bones immediately after chest rotation.',
        'Primitive Float helper avoids kotlinc -Xvalue-classes duplicate-aload register bug.'
      ]
    },
    {
      id: 's4',
      step: 'STEP 4',
      title: '4. updateBones() Save',
      sub: 'Save Arm[8] + Spine[12]',
      zone: 'down',
      color: P.emerald,
      jumpMod: 9,
      jumpFallback: 'Rigid 3D Smooth Spine',
      timing: 'Zero-Alloc Snapshot',
      summary: 'Walks the FK bone tree and saves all 20 pre-Pass-1 constrained bone local quaternions (8 arm + 12 spine/lower-body) into pre-allocated flat FloatArrays before Pass-1 constraints run.',
      decision: 'Guarantees that if M2c Spine IK modifies spine bones in Step 6, Pass 2 sees exact pre-Pass-1 orientations rather than double-clamping Constraint.kt TWIST_SWING holonomy.',
      kv: [
        { k: 'Code Anchor', v: 'HumanSkeleton.kt:621-624' },
        { k: 'Arm Save', v: 'preConstraintArmLocalRots[8*4]' },
        { k: 'Spine/Leg Save', v: 'preConstraintSpineLower[12*4]' },
        { k: 'Allocations', v: '0 B/tick flat primitive buffers' }
      ],
      bullets: [
        'Eliminated up to 157.08 deg / 23.67 cm two-pass constraint holonomy divergence.',
        'Eliminated 85 deg shoulder teleports on >90 deg head look-backs.',
        'Restores exact single-pass ground-truth equivalence (<= 0.052 deg FP32 floor).'
      ]
    },
    {
      id: 's5',
      step: 'STEP 5',
      title: '5. Pass-1 Constraints',
      sub: 'updateWithConstraints + Rec',
      zone: 'down',
      color: P.emerald,
      jumpMod: 9,
      jumpFallback: 'Rigid 3D Smooth Spine',
      timing: 'Guarded: !pauseTracking',
      summary: 'Executes Pass-1 headBone.updateWithConstraints(false) (guarded by enforceConstraints && !pauseTracking) and captures the pre-spine telemetry frame via highRateRecorder.capturePrePip().',
      decision: 'Skipping Pass 1 during pauseTracking prevents head/neck constraint clamping from mutating frozen poses.',
      kv: [
        { k: 'Code Anchor', v: 'HumanSkeleton.kt:622-627' },
        { k: 'Pause Guard', v: 'enforceConstraints && !pauseTracking' },
        { k: 'Telemetry Hook', v: 'highRateRecorder.capturePrePip()' },
        { k: 'Privacy Format', v: 'SHARK-HRR-v1 (776 B/frame, 0 PII)' }
      ],
      bullets: [
        'Guarded against pauseTracking so frozen bones never drift through constraint clamps.',
        'Records raw pre-spine pose for offline ref_v4_3 and Replay Viewer inspection.',
        'Feeds cleanly into M2c Spine IK without double-clamping when spine IK is active.'
      ]
    },
    {
      id: 's6',
      step: 'STEP 6',
      title: '6. applySpineIk (M2c)',
      sub: '3D Cosserat + Restore',
      zone: 'down',
      color: P.emerald,
      jumpMod: 9,
      jumpFallback: 'Rigid 3D Smooth Spine',
      timing: '0.000000 mm Stretch',
      summary: 'Evaluates zero-weight AnalyticalSmoothSpine M2c (3D constant-arc-length Cosserat spline combining sagittal S-bow and lateral C-lean) using pre-Pass-1 spine orientations and pure SO(3) rotations.',
      decision: 'Eliminates +7.27 cm floating feet and +6.62 cm hip lift on deep forward bows with 0.000000 mm bone stretch; when active, restores pre-Pass-1 arm/lower-body rotations and flags didSpineIkModifyBones() = true.',
      kv: [
        { k: 'Code Anchor', v: 'AnalyticalSmoothSpine.kt | L629' },
        { k: 'Hard Law #1', v: '0.000000 mm bone stretch (SO(3))' },
        { k: 'Offset Bones', v: 'Bone.setRotation() on chestTracker' },
        { k: 'Dual-Chest 8T+', v: 'Preserves dedicated upperChestBone' }
      ],
      bullets: [
        'Replaces rejected 82-99 mm vertical-stretch and reactive floor-contact switches.',
        'Uses shin-aware gNotLying and FloorDamper so sitting/lying stays undisturbed.',
        'Sets didSpineIkModifyBones() = false during quiet upright poses to skip Pass 2 completely.'
      ]
    },
    {
      id: 's7',
      step: 'STEP 7',
      title: '7. Gated Pass-2',
      sub: 'if didSpineIkModifyBones()',
      zone: 'down',
      color: P.amber,
      jumpMod: 9,
      jumpFallback: 'Rigid 3D Smooth Spine',
      timing: 'Skip saves ~7 us & 10 KB/tick',
      summary: 'Conditionally runs a second headBone.updateWithConstraints(false) ONLY when enforceConstraints && !pauseTracking && didSpineIkModifyBones() is true.',
      decision: 'When M2c Spine IK is idle (quiet standing/sitting), bypassing Pass 2 saves ~6.6-7.4 us and 10,008 B/tick without touching Bone.kt and prevents stock Constraint.kt 180 deg HIP twist bounces.',
      kv: [
        { k: 'Code Anchor', v: 'HumanSkeleton.kt:630-635' },
        { k: 'Gate Condition', v: 'enforce && !pause && spineMod' },
        { k: 'Idle Savings', v: '~6.6-7.4 us & 10,008 B/tick' },
        { k: 'Parity Guard', v: 'Mirrored in EtalonReplayRunner' }
      ],
      bullets: [
        'Toggle didSpineIkModifyBones() above to watch this gate open or bypass live!',
        'Because Step 6 restored pre-Pass-1 rotations, Pass 2 acts as an exact single constraint pass.',
        'Prevented stock non-idempotent 180 deg HIP twist bounce on 034031 (KPI-11 -8/-10/-6).'
      ]
    },
    {
      id: 's8',
      step: 'STEP 8',
      title: '8. LegTweaks & Output',
      sub: 'Computed + Floor + 4Hz UI',
      zone: 'down',
      color: P.emerald,
      jumpMod: 10,
      jumpFallback: 'Unified Auto-Proportions',
      timing: '12.47 / 13.92 us/tick total',
      summary: 'Updates computed trackers, runs LegTweaks (seated knee disengagement + 0.25 s standingBlend + lowest-foot floor-jump recovery) and localizer when !pauseTracking, then calls capturePostPose() and postUpdatePose(nowNs) (4 Hz UI snapshot).',
      decision: 'Returns cleanly before LegTweaks/localizer when pauseTracking is true, while still publishing safe 4 Hz immutable @Volatile IkStatusSnapshot for the GUI.',
      kv: [
        { k: 'Code Anchor', v: 'HumanSkeleton.kt:637-649' },
        { k: 'Seated Fix', v: 'isNonStandingPosture() -> 0.000 skate' },
        { k: 'Floor Recovery', v: 'min(L,R) >= 0.25 m / 1.5 s dwell' },
        { k: '50k Tick Soak', v: '12.471 / 13.920 us/tick (0.000mm)' }
      ],
      bullets: [
        'Zeroes seated knee kicks while keeping walking, high knee raises, and squats untouched.',
        'postUpdatePose() publishes immutable 4 Hz IkStatusSnapshot off the hot path.',
        'Total 200 Hz frame budget stays < 14 us/tick with +0.01 MB soak heap.'
      ]
    }
  ];

  var M1_EDGES = [
    { from: 's0', to: 's1a', gate: 'always', color: P.cyan },
    { from: 's1a', to: 's1b', gate: 'notPaused', color: P.cyan },
    { from: 's1b', to: 's1c', gate: 'notPaused', color: P.cyan },
    { from: 's1a', to: 'bg', gate: 'notPaused', color: P.violet, label: '50Hz Ring' },
    { from: 'bg', to: 's1c', gate: 'bgPublish', color: P.violet, label: 'Publish' },
    { from: 's1c', to: 's2', gate: 'notPaused', color: P.cyan },
    { from: 's1a', to: 's2', gate: 'pausedOnly', color: P.amber, bypass: true },
    { from: 's2', to: 's3', gate: 'notPaused', color: P.emerald, firewall: true },
    { from: 's3', to: 's4', gate: 'notPaused', color: P.emerald },
    { from: 's4', to: 's5', gate: 'notPaused', color: P.emerald },
    { from: 's5', to: 's6', gate: 'notPaused', color: P.emerald },
    { from: 's6', to: 's7', gate: 'pass2', color: P.amber },
    { from: 's7', to: 's8', gate: 'pass2', color: P.emerald },
    { from: 's6', to: 's8', gate: 'pass2Skip', color: P.emerald, bypass: true },
    { from: 's2', to: 's8', gate: 'pausedOnly', color: P.amber, bypass: true }
  ];

  function m1FindBlock(id) {
    for (var i = 0; i < M1_BLOCKS.length; i++) {
      if (M1_BLOCKS[i].id === id) return M1_BLOCKS[i];
    }
    return M1_BLOCKS[1];
  }

  function m1ComputeLayout(w, h) {
    var padX = 12;
    var topY = 38;
    var rawH = 158;
    var gap = 10;
    var bgW = Math.round(M.clamp(w * 0.25, 208, 285));
    var rawW = w - padX * 2 - gap - bgW;

    var rawBox = { x: padX, y: topY, w: rawW, h: rawH };
    var bgBox = { x: padX + rawW + gap, y: topY, w: bgW, h: rawH };

    var fwY = topY + rawH + 7;
    var fwH = 22;

    var downY = fwY + fwH + 7;
    var downH = h - downY - 10;
    var downBox = { x: padX, y: downY, w: w - padX * 2, h: downH };

    var rects = {};

    // 2x2 grid inside Raw Zone
    var rPadX = 12;
    var rTop = rawBox.y + 26;
    var rGapX = 24;
    var rGapY = 14;
    var rbW = (rawBox.w - rPadX * 2 - rGapX) * 0.5;
    var rbH = (rawBox.h - 36 - rGapY) * 0.5;

    rects.s0 = { x: rawBox.x + rPadX, y: rTop, w: rbW, h: rbH };
    rects.s1a = { x: rawBox.x + rPadX + rbW + rGapX, y: rTop, w: rbW, h: rbH };
    rects.s1b = { x: rawBox.x + rPadX, y: rTop + rbH + rGapY, w: rbW, h: rbH };
    rects.s1c = { x: rawBox.x + rPadX + rbW + rGapX, y: rTop + rbH + rGapY, w: rbW, h: rbH };

    // BgRef Lane single tall card
    rects.bg = { x: bgBox.x + 10, y: bgBox.y + 28, w: bgBox.w - 20, h: bgBox.h - 38 };

    // Downstream Zone: Row 1 (Steps 2, 3, 4, 5) + Row 2 (Steps 6, 7, 8)
    var dPadX = 12;
    var dTop = downBox.y + 28;
    var dGapX = 20;
    var dGapY = 26;
    var rowH = Math.min(82, (downBox.h - 40 - dGapY) * 0.5);
    var r1W = (downBox.w - dPadX * 2 - dGapX * 3) / 4;

    rects.s2 = { x: downBox.x + dPadX, y: dTop, w: r1W, h: rowH };
    rects.s3 = { x: downBox.x + dPadX + (r1W + dGapX) * 1, y: dTop, w: r1W, h: rowH };
    rects.s4 = { x: downBox.x + dPadX + (r1W + dGapX) * 2, y: dTop, w: r1W, h: rowH };
    rects.s5 = { x: downBox.x + dPadX + (r1W + dGapX) * 3, y: dTop, w: r1W, h: rowH };

    var r2Y = dTop + rowH + dGapY;
    var r2GapX = 28;
    var r2W = (downBox.w - dPadX * 2 - r2GapX * 2) / 3;
    rects.s6 = { x: downBox.x + dPadX, y: r2Y, w: r2W, h: rowH };
    rects.s7 = { x: downBox.x + dPadX + (r2W + r2GapX) * 1, y: r2Y, w: r2W, h: rowH };
    rects.s8 = { x: downBox.x + dPadX + (r2W + r2GapX) * 2, y: r2Y, w: r2W, h: rowH };

    return {
      rawBox: rawBox,
      bgBox: bgBox,
      fwBox: { x: padX, y: fwY, w: w - padX * 2, h: fwH },
      downBox: downBox,
      rects: rects
    };
  }

  function m1EdgeActive(edge, paused, spineMod, bgReady) {
    if (edge.gate === 'always') return true;
    if (edge.gate === 'notPaused') return !paused;
    if (edge.gate === 'pausedOnly') return paused;
    if (edge.gate === 'bgPublish') return !paused && bgReady;
    if (edge.gate === 'pass2') return !paused && spineMod;
    if (edge.gate === 'pass2Skip') return !paused && !spineMod;
    return true;
  }

  function m1BlockDimmed(id, paused, spineMod, bgReady) {
    if (paused && (id === 's1b' || id === 's1c' || id === 'bg' || id === 's3' || id === 's4' || id === 's5' || id === 's6' || id === 's7')) {
      return true;
    }
    if (!paused && id === 's7' && !spineMod) {
      return true;
    }
    if (!paused && id === 'bg' && !bgReady) {
      return false;
    }
    return false;
  }

  function m1EdgePoints(edge, rects, layout) {
    var a = rects[edge.from];
    var b = rects[edge.to];
    if (!a || !b) return [];

    // Raw zone internal routing
    if (edge.from === 's0' && edge.to === 's1a') {
      return [{ x: a.x + a.w, y: a.y + a.h * 0.5 }, { x: b.x, y: b.y + b.h * 0.5 }];
    }
    if (edge.from === 's1a' && edge.to === 's1b') {
      var midY = (a.y + a.h + b.y) * 0.5;
      return [
        { x: a.x + a.w * 0.35, y: a.y + a.h },
        { x: a.x + a.w * 0.35, y: midY },
        { x: b.x + b.w * 0.65, y: midY },
        { x: b.x + b.w * 0.65, y: b.y }
      ];
    }
    if (edge.from === 's1b' && edge.to === 's1c') {
      return [{ x: a.x + a.w, y: a.y + a.h * 0.5 }, { x: b.x, y: b.y + b.h * 0.5 }];
    }
    if (edge.from === 's1a' && edge.to === 'bg') {
      return [{ x: a.x + a.w, y: a.y + a.h * 0.5 }, { x: b.x, y: a.y + a.h * 0.5 }];
    }
    if (edge.from === 'bg' && edge.to === 's1c') {
      return [{ x: a.x, y: b.y + b.h * 0.5 }, { x: b.x + b.w, y: b.y + b.h * 0.5 }];
    }
    if (edge.from === 's1c' && edge.to === 's2') {
      var midDrop = layout.fwBox.y + layout.fwBox.h * 0.5;
      return [
        { x: a.x + a.w * 0.25, y: a.y + a.h },
        { x: a.x + a.w * 0.25, y: midDrop },
        { x: b.x + b.w * 0.5, y: midDrop },
        { x: b.x + b.w * 0.5, y: b.y }
      ];
    }
    if (edge.from === 's1a' && edge.to === 's2') {
      var midDropP = layout.fwBox.y + layout.fwBox.h * 0.5;
      var s1bR = rects.s1b;
      var s1cR = rects.s1c;
      var gapX = (s1bR && s1cR) ? ((s1bR.x + s1bR.w + s1cR.x) * 0.5) : (a.x - 10);
      var turnY = s1cR ? ((a.y + a.h + s1cR.y) * 0.5) : (a.y + a.h + 7);
      return [
        { x: a.x + a.w * 0.2, y: a.y + a.h },
        { x: a.x + a.w * 0.2, y: turnY },
        { x: gapX, y: turnY },
        { x: gapX, y: midDropP },
        { x: b.x + b.w * 0.5, y: midDropP },
        { x: b.x + b.w * 0.5, y: b.y }
      ];
    }
    // Downstream Row 1 horizontal
    if ((edge.from === 's2' && edge.to === 's3') ||
        (edge.from === 's3' && edge.to === 's4') ||
        (edge.from === 's4' && edge.to === 's5')) {
      return [{ x: a.x + a.w, y: a.y + a.h * 0.5 }, { x: b.x, y: b.y + b.h * 0.5 }];
    }
    // Step 5 -> Step 6 step-down channel
    if (edge.from === 's5' && edge.to === 's6') {
      var chanY = (a.y + a.h + b.y) * 0.5;
      return [
        { x: a.x + a.w * 0.5, y: a.y + a.h },
        { x: a.x + a.w * 0.5, y: chanY },
        { x: b.x + b.w * 0.5, y: chanY },
        { x: b.x + b.w * 0.5, y: b.y }
      ];
    }
    // Downstream Row 2 horizontal
    if ((edge.from === 's6' && edge.to === 's7') || (edge.from === 's7' && edge.to === 's8')) {
      return [{ x: a.x + a.w, y: a.y + a.h * 0.5 }, { x: b.x, y: b.y + b.h * 0.5 }];
    }
    // Pass-2 skip bypass (6 -> 8 under 7)
    if (edge.from === 's6' && edge.to === 's8') {
      var byY = a.y + a.h + 11;
      return [
        { x: a.x + a.w * 0.75, y: a.y + a.h },
        { x: a.x + a.w * 0.75, y: byY },
        { x: b.x + b.w * 0.25, y: byY },
        { x: b.x + b.w * 0.25, y: b.y + b.h }
      ];
    }
    // Paused bypass (2 -> 8)
    if (edge.from === 's2' && edge.to === 's8') {
      var pChan = (a.y + a.h + b.y) * 0.5;
      return [
        { x: a.x + a.w * 0.5, y: a.y + a.h },
        { x: a.x + a.w * 0.5, y: pChan },
        { x: b.x + b.w * 0.5, y: pChan },
        { x: b.x + b.w * 0.5, y: b.y }
      ];
    }
    return [
      { x: a.x + a.w * 0.5, y: a.y + a.h * 0.5 },
      { x: b.x + b.w * 0.5, y: b.y + b.h * 0.5 }
    ];
  }

  function m1HitTest(x, y, rects) {
    if (!rects) return null;
    for (var i = 0; i < M1_BLOCKS.length; i++) {
      var id = M1_BLOCKS[i].id;
      var r = rects[id];
      if (r && x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h) {
        return id;
      }
    }
    return null;
  }

  function m1ConnectedSet(focusId) {
    var set = {};
    if (!focusId) return set;
    set[focusId] = 'self';
    for (var i = 0; i < M1_EDGES.length; i++) {
      var ed = M1_EDGES[i];
      if (ed.to === focusId) set[ed.from] = 'up';
      if (ed.from === focusId) set[ed.to] = 'down';
    }
    return set;
  }

  E.registerDemo({
    id: 1,
    slug: 'mod-1',
    shortTitle: '1-Frame Signal Waterfall',
    title: '1. 1-Frame Signal Waterfall (ebd6b198b)',
    subtitle: 'Clickable 200 Hz HumanSkeleton.updatePose(nowNs) 12-block pipeline: Strictly Raw Zone, Downstream Firewall, Gated Pass-2, and parallel 50 Hz BgRef EcoQoS lane.',
    badge: 'Architecture',
    hasRealCapture: false,
    hasSandbox: true,
    defaultMode: 'sandbox',
    autoPlay: true,
    durationSec: 12.0,
    controls: [
      {
        id: 'pauseTracking',
        type: 'toggle',
        label: 'pauseTracking',
        default: false,
        onLabel: 'PAUSED',
        offLabel: 'LIVE'
      },
      {
        id: 'spineModified',
        type: 'toggle',
        label: 'didSpineIkModifyBones()',
        default: true,
        onLabel: 'MODIFIED',
        offLabel: 'IDLE (SKIP)'
      },
      {
        id: 'bgReady',
        type: 'toggle',
        label: 'BgRef Publish Ready',
        default: true,
        onLabel: 'PUBLISH',
        offLabel: 'PACING'
      }
    ],
    explainer: {
      physics: [
        'Every 200 Hz live pose tick enforces a strict one-way downstream firewall. All estimators inside preUpdatePose(nowNs) ingest unfiltered Tracker.getPhysicsRotation() and world-mapped acceleration, never reading back mutated downstream bones.',
        'After updateTransforms() computes the stock FK baseline (with HIP->WAIST RF-dropout fallback and hemisphere-safe interpR), downstream heading, OME conjugation, and M2c 3D Cosserat Spine IK apply pure SO(3) rotations with 0.000000 mm bone stretch.',
        'Saving pre-Pass-1 arm and spine/lower-body local rotations before Pass-1 updateWithConstraints(false) and gating Pass-2 strictly on didSpineIkModifyBones() guarantees exact single-pass constraint equivalence while saving ~7 us and 10 KB/tick whenever the spine is idle.'
      ],
      whatToWatch: [
        'Click any of the 12 blocks to highlight its upstream/downstream edges, inspect its ebd6b198b invariants in the decision card below, and jump directly to its deep-dive module.',
        'Toggle pauseTracking ON to watch all Raw Zone estimators, downstream heading, constraints, and LegTweaks freeze immediately while pulses reroute straight to safe output.',
        'Toggle didSpineIkModifyBones() to IDLE to watch Step 7 (Gated Pass-2) close and route along the zero-cost bypass straight into Step 8.',
        'Toggle BgRef Publish Ready to compare active 15 s-stride hindsight publication against quiet EcoQoS micro-slicing (0.35 ms / 12 ms).'
      ],
      codeRefs: [
        'HumanSkeleton.kt:587-649',
        'IkHeadingManager.kt:720-901',
        'HeadingActuator.kt:1082',
        'AnalyticalSmoothSpine.kt',
        'BackgroundReferenceEstimator.kt',
        'CooperativePacer.kt'
      ],
      links: [
        { label: 'System Architecture Overview', href: '../README.md' },
        { label: 'Chapter 01: Front-End & Guards', href: '../design/01_frontend_and_guards.md' },
        { label: 'Chapter 02: Fast Observers & Straps', href: '../design/02_fast_observers_and_straps.md' }
      ]
    },
    init: function () {
      return {
        selectedId: 's1a',
        hoverId: null,
        lastLayout: null
      };
    },
    onReset: function (state) {
      state.selectedId = 's1a';
      state.hoverId = null;
    },
    onPointerMove: function (x, y, state, api) {
      var hit = state.lastLayout ? m1HitTest(x, y, state.lastLayout.rects) : null;
      state.hoverId = hit;
      api.setCursor(hit ? 'pointer' : 'default');
    },
    onPointerLeave: function (state, api) {
      state.hoverId = null;
      api.setCursor('default');
    },
    onPointerDown: function (x, y, state) {
      var hit = state.lastLayout ? m1HitTest(x, y, state.lastLayout.rects) : null;
      if (hit) {
        state.selectedId = hit;
      }
    },
    render: function (ctx, w, h, t, dt, state, api) {
      D.clear(ctx, w, h);

      var paused = Boolean(api.getControl('pauseTracking'));
      var spineMod = Boolean(api.getControl('spineModified'));
      var bgReady = Boolean(api.getControl('bgReady'));

      var layout = m1ComputeLayout(w, h);
      state.lastLayout = layout;
      var rects = layout.rects;

      // Top status banner
      ctx.save();
      ctx.font = '700 12px ' + FONT_SANS;
      ctx.fillStyle = P.text;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText('200 Hz Pose Thread: HumanSkeleton.updatePose(nowNs)', 14, 19);

      var bx = Math.min(w - 310, 358);
      if (bx > 300) {
        var b1 = D.drawBadge(ctx, bx, 10, paused ? 'PAUSED (HOLD)' : '200 Hz LIVE', paused ? P.amber : P.emerald, 'left');
        var b2 = D.drawBadge(ctx, b1.x + b1.w + 6, 10, (!paused && spineMod) ? 'Pass-2: OPEN' : 'Pass-2: SKIP', (!paused && spineMod) ? P.amber : P.muted, 'left');
        D.drawBadge(ctx, b2.x + b2.w + 6, 10, bgReady ? 'BgRef: PUBLISH' : 'BgRef: PACING', bgReady ? P.violet : P.muted, 'left');
      }

      ctx.font = '500 10.5px ' + FONT_MONO;
      ctx.fillStyle = P.muted;
      ctx.textAlign = 'right';
      ctx.fillText('Click any block to inspect & jump', w - 14, 19);
      ctx.restore();

      // Zone containers
      function drawZoneBox(box, title, color, dashed) {
        ctx.save();
        D.roundRect(ctx, box.x, box.y, box.w, box.h, 8);
        ctx.fillStyle = D.alphaColor(color, 0.055);
        ctx.fill();
        ctx.strokeStyle = D.alphaColor(color, 0.42);
        ctx.lineWidth = 1.2;
        if (dashed) ctx.setLineDash([5, 4]);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.font = '700 10px ' + FONT_MONO;
        ctx.fillStyle = color;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(fitText(ctx, title, box.w - 18), box.x + 10, box.y + 13);
        ctx.restore();
      }

      drawZoneBox(layout.rawBox, 'STRICTLY RAW ZONE  |  preUpdatePose(nowNs) - Unfiltered Physics Rotation + World Accel', P.cyan, true);
      drawZoneBox(layout.bgBox, '50 Hz / 5-min BgRef EcoQoS LANE', P.violet, true);
      drawZoneBox(layout.downBox, 'DOWNSTREAM SKELETON & CONSTRAINTS  |  Pure SO(3) (0.000000 mm stretch)', P.emerald, false);

      // Horizontal Downstream Firewall bar
      ctx.save();
      var fw = layout.fwBox;
      D.roundRect(ctx, fw.x, fw.y, fw.w, fw.h, 5);
      ctx.fillStyle = D.alphaColor(P.amber, 0.14);
      ctx.fill();
      ctx.strokeStyle = D.alphaColor(P.amber, 0.65);
      ctx.lineWidth = 1.1;
      ctx.setLineDash([6, 4]);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.font = '700 10px ' + FONT_MONO;
      ctx.fillStyle = P.amber;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(
        fitText(ctx, 'ONE-WAY DOWNSTREAM FIREWALL (after Step 2 updateTransforms)  |  ZERO ESTIMATION-ON-ESTIMATION FEEDBACK', fw.w - 20),
        fw.x + fw.w * 0.5,
        fw.y + fw.h * 0.5 + 0.5
      );
      ctx.restore();

      // Vertical firewall accent between Step 2 (Stock FK) and Step 3 (applyAutoHeading)
      var r2 = rects.s2;
      var r3 = rects.s3;
      var vFwX = (r2.x + r2.w + r3.x) * 0.5;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(vFwX, r2.y - 6);
      ctx.lineTo(vFwX, r2.y + r2.h + 6);
      ctx.strokeStyle = D.alphaColor(P.amber, 0.8);
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.restore();

      var focusId = state.hoverId || state.selectedId;
      var conn = m1ConnectedSet(focusId);

      // Draw directed edges with animated pulses
      for (var ei = 0; ei < M1_EDGES.length; ei++) {
        var ed = M1_EDGES[ei];
        var isAct = m1EdgeActive(ed, paused, spineMod, bgReady);
        if (ed.gate === 'pausedOnly' && !paused) continue;
        if (ed.gate === 'pass2Skip' && (paused || spineMod)) continue;

        var pts = m1EdgePoints(ed, rects, layout);
        var touchesFocus = focusId && (ed.from === focusId || ed.to === focusId);
        var eColor = isAct ? ed.color : P.axis;
        var eAlpha = isAct ? (touchesFocus ? 0.98 : 0.62) : 0.22;
        var eWidth = touchesFocus && isAct ? 2.5 : (isAct ? 1.8 : 1.1);
        var pulsePhase = (t * 0.55 - ei * 0.085);

        drawPolyEdge(ctx, pts, {
          color: eColor,
          alpha: eAlpha,
          width: eWidth,
          dash: (!isAct || ed.bypass) ? [4, 3] : null,
          pulseActive: isAct,
          pulsePhase: pulsePhase,
          pulseRadius: touchesFocus ? 4.0 : 3.1
        });
      }

      // Draw all 12 clickable blocks
      for (var bi = 0; bi < M1_BLOCKS.length; bi++) {
        var blk = M1_BLOCKS[bi];
        var rc = rects[blk.id];
        if (!rc) continue;

        var isSel = state.selectedId === blk.id;
        var isHov = state.hoverId === blk.id;
        var rel = conn[blk.id];
        var dimmed = m1BlockDimmed(blk.id, paused, spineMod, bgReady);

        var accent = blk.color;
        if (paused && dimmed) accent = P.amber;
        else if (!paused && blk.id === 's7' && !spineMod) accent = P.muted;

        ctx.save();
        D.roundRect(ctx, rc.x, rc.y, rc.w, rc.h, 7);
        var fillAlpha = isSel ? 0.22 : (isHov ? 0.16 : (rel ? 0.12 : 0.06));
        if (dimmed && !isSel) fillAlpha = 0.03;
        ctx.fillStyle = P.panel;
        ctx.fill();
        D.roundRect(ctx, rc.x, rc.y, rc.w, rc.h, 7);
        ctx.fillStyle = D.alphaColor(accent, fillAlpha);
        ctx.fill();

        ctx.strokeStyle = isSel ? accent : (isHov ? P.white : (rel ? D.alphaColor(accent, 0.78) : D.alphaColor(accent, dimmed ? 0.28 : 0.48)));
        ctx.lineWidth = isSel ? 2.2 : (isHov ? 1.8 : 1.2);
        if (dimmed && !isSel) ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);

        // Left accent bar
        ctx.fillStyle = D.alphaColor(accent, dimmed ? 0.35 : 0.95);
        ctx.fillRect(rc.x + 1, rc.y + 6, 3, rc.h - 12);

        // Text content inside block
        var tx = rc.x + 10;
        var maxTW = rc.w - 16;

        // Top tag + status pill on right
        ctx.font = '700 9.5px ' + FONT_MONO;
        ctx.fillStyle = D.alphaColor(accent, dimmed ? 0.55 : 0.95);
        ctx.textAlign = 'left';
        ctx.textBaseline = 'top';
        ctx.fillText(blk.step, tx, rc.y + 6);

        var statusTxt = '';
        var statusCol = accent;
        if (paused && dimmed) {
          statusTxt = 'PAUSED';
          statusCol = P.amber;
        } else if (blk.id === 's7') {
          statusTxt = spineMod ? 'OPEN' : 'SKIPPED';
          statusCol = spineMod ? P.amber : P.muted;
        } else if (blk.id === 'bg') {
          statusTxt = bgReady ? 'PUBLISH' : 'PACING';
          statusCol = bgReady ? P.emerald : P.amber;
        } else if (rel === 'up') {
          statusTxt = 'UP';
          statusCol = P.cyan;
        } else if (rel === 'down') {
          statusTxt = 'DOWN';
          statusCol = P.emerald;
        }
        if (statusTxt) {
          ctx.font = '700 9px ' + FONT_MONO;
          ctx.fillStyle = statusCol;
          ctx.textAlign = 'right';
          ctx.fillText(statusTxt, rc.x + rc.w - 7, rc.y + 6);
        }

        // Main title
        ctx.font = '700 11.5px ' + FONT_SANS;
        ctx.fillStyle = dimmed ? P.muted : P.text;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        var titleY = blk.id === 'bg' ? rc.y + 34 : rc.y + rc.h * 0.52;
        ctx.fillText(fitText(ctx, blk.title, maxTW), tx, titleY);

        // Subtitle
        ctx.font = '500 10px ' + FONT_MONO;
        ctx.fillStyle = P.muted;
        ctx.textBaseline = 'bottom';
        if (blk.id === 'bg') {
          ctx.textBaseline = 'top';
          ctx.fillText(fitText(ctx, '50 Hz / 5-min / 15 s stride', maxTW), tx, rc.y + 48);
          ctx.fillText(fitText(ctx, 'Body S1 + 6-DoF Arm HMM', maxTW), tx, rc.y + 64);
          ctx.fillText(fitText(ctx, '0.35 ms / 12 ms EcoQoS', maxTW), tx, rc.y + 80);
          ctx.fillStyle = P.violet;
          ctx.fillText(fitText(ctx, '5.95 MiB | 0 B/slice', maxTW), tx, rc.y + 96);
        } else {
          ctx.fillText(fitText(ctx, blk.sub, maxTW), tx, rc.y + rc.h - 6);
        }

        ctx.restore();
      }
    },
    getDynamicCard: function (state, api) {
      var blk = m1FindBlock(state.selectedId);
      var paused = Boolean(api.getControl('pauseTracking'));
      var spineMod = Boolean(api.getControl('spineModified'));
      var bgReady = Boolean(api.getControl('bgReady'));

      var liveGateNote = blk.decision;
      if (paused && m1BlockDimmed(blk.id, paused, spineMod, bgReady)) {
        liveGateNote = 'LIVE GATE = PAUSED: pauseTracking is ON, so this block is frozen/bypassed to prevent delta compounding (>100 deg/50 ms).';
      } else if (blk.id === 's7' && !spineMod) {
        liveGateNote = 'LIVE GATE = SKIPPED: didSpineIkModifyBones() is false, saving ~6.6-7.4 us and 10,008 B/tick while avoiding non-idempotent constraint re-clamping.';
      } else if (blk.id === 'bg' && !bgReady) {
        liveGateNote = 'LIVE GATE = PACING: CooperativePacer is micro-slicing (0.35 ms / 12 ms EcoQoS); HeadingActuator holds previous hindsight until next 15 s publish.';
      }

      return {
        title: blk.title + ' (' + blk.step + ')',
        subtitle: blk.timing + '  |  Selected Frame-t Pipeline Block',
        badge: blk.zone === 'bg' ? 'EcoQoS Async' : (blk.zone === 'raw' ? 'Raw Zone' : 'Downstream'),
        accent: blk.color,
        summary: blk.summary,
        decision: liveGateNote,
        kv: blk.kv,
        bullets: blk.bullets,
        jumpToModule: blk.jumpMod,
        jumpLabel: jumpLabelFor(blk.jumpMod, blk.jumpFallback)
      };
    },
    getMetrics: function (state, api) {
      var paused = Boolean(api.getControl('pauseTracking'));
      var spineMod = Boolean(api.getControl('spineModified'));
      var bgReady = Boolean(api.getControl('bgReady'));
      return [
        { label: '50k Tick Soak', value: '12.47 / 13.92 us', note: '0 B/tick hot loop, +0.01 MB heap', color: P.cyan },
        { label: 'Bone Stretch', value: '0.000000 mm', note: 'Pure SO(3) rotations (corpus max 0.000534 mm)', color: P.emerald },
        { label: 'BgRef Arena', value: '5.9526 MiB', note: '<= 6.0 MiB lazy; ' + (bgReady ? 'Publish Ready' : 'EcoQoS Pacing'), color: P.violet },
        { label: 'Active Gate State', value: paused ? 'PAUSED' : (spineMod ? 'Pass-2 OPEN' : 'Pass-2 SKIP'), note: '48 ik/*.kt | 43,115 LOC (-40.7% vs v1)', color: paused ? P.amber : P.emerald }
      ];
    }
  });

  /* ==========================================================================
   * MODULE 2: Front-End & Chaos Guards
   * ========================================================================== */

  function m2ComputeSandboxCurves(scenario, snapAngle) {
    var dur = 6.0;
    var n = 241;
    var ts = new Array(n);
    var y1 = new Array(n);
    var y2 = new Array(n);
    var y3 = new Array(n);
    var b1 = new Array(n);
    var b2 = new Array(n);
    var i;

    for (i = 0; i < n; i++) {
      var t = (i / (n - 1)) * dur;
      ts[i] = t;

      if (scenario === 'link_freeze') {
        // Real-style 56.3 ms Quest Link freeze during active body turn
        var snapJump = Math.abs(snapAngle) < 12 ? -15.15 : snapAngle;
        var baseTurn = -22.0 * M.smoothstep(1.0, 4.5, t);
        var hmdYaw;
        if (t < 2.00) {
          hmdYaw = baseTurn;
        } else if (t < 2.22) {
          hmdYaw = -22.0 * M.smoothstep(1.0, 4.5, 2.00);
        } else {
          var bodyAtEnd = -22.0 * M.smoothstep(1.0, 4.5, 2.22) + snapJump;
          hmdYaw = bodyAtEnd - 14.0 * M.smoothstep(2.22, 4.8, t);
        }
        var bodyCont = -22.0 * M.smoothstep(1.0, 4.5, t) + snapJump * M.smoothstep(1.75, 2.35, t) - 14.0 * M.smoothstep(2.22, 4.8, t);
        var preHoldMs = (t >= 2.00 && t < 2.22) ? ((t - 2.00) / 0.22) * 56.3 : (t >= 2.22 && t < 2.65 ? 56.3 : 0);
        var imuDelta = Math.abs(snapJump) * M.smoothstep(1.85, 2.30, t);
        y1[i] = hmdYaw;
        y2[i] = bodyCont;
        y3[i] = 0.0;
        b1[i] = preHoldMs;
        b2[i] = Math.min(45, imuDelta);
      } else if (scenario === 'genuine_recenter') {
        var isLarge = Math.abs(snapAngle) >= 15.0;
        var hmdY = 4.0 * Math.sin(t * 0.8);
        var bodyY = 4.0 * Math.sin(t * 0.8);
        var yawFix = 0.0;
        if (t >= 2.00) {
          hmdY += snapAngle;
        }
        if (isLarge && t >= 2.09) {
          yawFix = snapAngle;
        }
        // SE(2) cone residual (deg) and cone ceiling (6 + 35*dt)
        var coneErr = 0.0;
        var coneMax = 6.0;
        if (t >= 2.00 && t <= 2.45) {
          var el = (t - 2.00) * 0.2; // maps 0.45s visual span -> 0.090 s physical cone
          coneMax = 6.0 + 35.0 * el;
          coneErr = 1.4 + 0.8 * Math.sin((t - 2.00) * 18.0);
        }
        y1[i] = hmdY;
        y2[i] = bodyY + yawFix;
        y3[i] = yawFix;
        b1[i] = coneErr;
        b2[i] = coneMax;
      } else if (scenario === 'tracking_pause') {
        var appliedHold = 14.0;
        var naiveCompound = 14.0;
        if (t < 1.80) {
          appliedHold = 14.0 * M.smoothstep(0.2, 1.5, t);
          naiveCompound = appliedHold;
        } else if (t <= 3.80) {
          appliedHold = 14.0;
          var dtP = t - 1.80;
          naiveCompound = Math.min(135.0, 14.0 + dtP * 115.0);
        } else {
          appliedHold = 14.0 + 2.5 * Math.sin((t - 3.80) * 1.4);
          naiveCompound = 135.0;
        }
        var pauseFlag = (t >= 1.80 && t <= 3.80) ? 1.0 : 0.0;
        var flushPulse = (t > 3.80 && t < 3.98) ? 1.0 : 0.0;
        y1[i] = appliedHold;
        y2[i] = naiveCompound;
        y3[i] = 14.0;
        b1[i] = pauseFlag;
        b2[i] = flushPulse;
      } else {
        // stale_accel: rotation packets stay fresh (6 ms), accel drops out 1.8..3.8 s
        var rotAge = 6.0 + 1.2 * Math.sin(t * 14.0);
        var accAge = rotAge;
        if (t >= 1.80 && t <= 3.80) {
          accAge = Math.min(180.0, 6.0 + (t - 1.80) * 140.0);
        } else if (t > 3.80 && t < 4.05) {
          accAge = 6.0;
        }
        var gateOn = accAge <= 50.0 ? 1.0 : 0.0;
        var naivePull = (t >= 1.80 && t <= 3.80) ? (12.0 * M.smoothstep(1.9, 3.7, t)) : (t > 3.80 ? 12.0 * Math.exp(-(t - 3.80) * 1.6) : 0.0);
        y1[i] = rotAge;
        y2[i] = accAge;
        y3[i] = 50.0;
        b1[i] = gateOn;
        b2[i] = naivePull;
      }
    }
    return { ts: ts, y1: y1, y2: y2, y3: y3, b1: b1, b2: b2 };
  }

  E.registerDemo({
    id: 2,
    slug: 'mod-2',
    shortTitle: 'Front-End & Chaos Guards',
    title: '2. Front-End & Chaos Guards',
    subtitle: 'Protocol <22 Rz180 polarity unflip (user1_134508), HmdRecenterGuard 90 ms SE(2) wireless-hitch filter (072652 E169), pause HOLD, and independent lastAccelTickNs freshness.',
    badge: 'Safety',
    hasRealCapture: true,
    hasSandbox: true,
    defaultMode: 'real',
    autoPlay: true,
    durationSec: { real: 10.0, sandbox: 6.0 },
    controls: [
      {
        id: 'applyUnflip',
        type: 'toggle',
        label: 'Apply O_24 Rz180 Unflip',
        default: true,
        onLabel: 'UNFLIPPED (r=+0.920)',
        offLabel: 'RAW <22 (r=-0.920)',
        modes: ['real']
      },
      {
        id: 'polarityFrame',
        type: 'select',
        label: 'Polarity Axis',
        default: 'chip_x',
        options: [
          { value: 'chip_x', label: 'Chip X (r=+-0.920)' },
          { value: 'world_z', label: 'World Z (-0.528/+0.667)' }
        ],
        modes: ['real']
      },
      {
        id: 'scenario',
        type: 'select',
        label: 'Chaos Scenario',
        default: 'link_freeze',
        options: [
          { value: 'link_freeze', label: '56 ms Link Freeze' },
          { value: 'genuine_recenter', label: 'Genuine Playspace Recenter' },
          { value: 'tracking_pause', label: 'Tracking Pause (HOLD)' },
          { value: 'stale_accel', label: 'Stale Accel (lastAccelTickNs)' }
        ],
        modes: ['sandbox']
      },
      {
        id: 'snapAngle',
        type: 'slider',
        label: 'HMD Snap Angle',
        min: -90,
        max: 90,
        step: 5,
        default: -45,
        unit: 'deg',
        modes: ['sandbox']
      }
    ],
    explainer: {
      physics: [
        'Pre-PR#480 UDP trackers (protocol < 22) apply one hardcoded R_z(-90 deg) regardless of sensorId, flipping official wired extension IMUs (sensorId = 1) by an exact R_z(180 deg) = diag(-1, -1, +1) horizontal inversion. TrackerAccelPolarityMonitor detects this yaw-invariantly via g_pcb^T * (M_op * a_sens) in Stage 1 (4-op R_z) and confirms it against healthy 3D peers in Stage 2 before handing off 24/24 O_24 ops cleanly.',
        'Wireless Quest Link / VRLink hitches freeze the HMD pose for 50-172 ms while the user keeps turning, ending in a sharp catch-up snap. HmdRecenterGuard pairs a pre-cut optical-hold integrator (BIT_FREEZE_STALL_S = 0.05 s, DR_HOLD_STALL_S = 0.055 s) with a 90 ms gravity-aligned rigid SE(2) settlement cone (ang <= 6 + 35*t deg) and body-IMU still check (< 10 deg) so wireless hitches trigger 0 false recenter shifts.',
        'At the Tracker.kt transport boundary (-80.1% diff trim), independent lastAccelTickNs / accelReceiptTickNs() with lock-free rotNs2 double-read ensures rotation-only UDP/HID packets never spoof stale accelerometers as fresh.'
      ],
      whatToWatch: [
        'In Real Capture mode, flip the O_24 Rz180 toggle OFF and ON to watch user1_134508 HIP sensor-X correlation snap from r = -0.920 (exact anti-phase) to r = +0.920 against CHEST.',
        'On the right real capture (072652 E169), watch the 56.3 ms violet freeze span where HMD sits flat at -78.45 deg while CHEST angular rate stays active, proving the -15.15 deg snap is a wireless hitch rather than a recenter.',
        'Switch to Interactive Sandbox and test all 4 chaos scenarios (Link Freeze, Genuine Recenter with HMD Snap Angle < 15 deg vs >= 15 deg, Tracking Pause HOLD, and Stale Accel lastAccelTickNs).'
      ],
      codeRefs: [
        'TrackerAccelPolarityMonitor.kt',
        'HmdRecenterGuard.kt:51-975',
        'Tracker.kt:400-477',
        'IkDefaults.kt:179-192',
        'IkHeadingManager.kt:735-750'
      ],
      links: [
        { label: 'Chapter 01: Front-End & Guards', href: '../design/01_frontend_and_guards.md' },
        { label: 'Human Physics Guide', href: '../HUMAN_PHYSICS_GUIDE.md' }
      ]
    },
    init: function () {
      return { cacheKey: '', cache: null };
    },
    render: function (ctx, w, h, t, dt, state, api) {
      D.clear(ctx, w, h);
      var mode = api.getMode();

      if (mode === 'real') {
        var sigAll = api.signals && api.signals.polarity_recenter;
        var pol = sigAll && sigAll.polarity_flip;
        var rec = sigAll && sigAll.recenter_hitch_guard;
        var unflip = Boolean(api.getControl('applyUnflip'));
        var frame = api.getControl('polarityFrame') || 'chip_x';

        var gap = 10;
        var halfW = Math.floor((w - 20 - gap) * 0.5);
        var leftInner = D.panel(
          ctx, 10, 10, halfW, h - 20,
          'Polarity Monitor: user1_134508 [78..88 s]',
          'HIP <22 aux Rz180'
        );
        var rightInner = D.panel(
          ctx, 10 + halfW + gap, 10, w - 20 - halfW - gap, h - 20,
          'HmdRecenterGuard: 072652 E169',
          '56.3 ms Quest Link Freeze'
        );

        // ---- LEFT PANEL: Polarity Flip ----
        if (pol && pol.t_s && pol.t_s.length > 0) {
          var isChip = frame === 'chip_x';
          var xsP = pol.t_s;
          var chY = isChip ? pol.chest_in_hip_chip_x : pol.chest_world_z;
          var hipY = isChip
            ? (unflip ? pol.hip_unflipped_chip_x : pol.hip_raw_chip_x)
            : (unflip ? pol.hip_unflipped_world_z : pol.hip_raw_world_z);
          var rVal = isChip
            ? (unflip ? pol.stats.corr_chip_x_unflipped : pol.stats.corr_chip_x_raw)
            : (unflip ? pol.stats.corr_world_z_unflipped : pol.stats.corr_world_z_raw);

          var hipCol = unflip ? P.emerald : P.coral;
          var tPol = xsP[0] + (t / 10.0) * (xsP[xsP.length - 1] - xsP[0]);

          D.drawLegend(ctx, leftInner.x + 2, leftInner.y + 1, [
            { label: isChip ? 'CHEST in HIP X' : 'CHEST World Z', color: P.cyan },
            { label: unflip ? 'HIP Unflipped (O_24)' : 'HIP Raw (<22)', color: hipCol }
          ], { maxW: leftInner.w - 110, fontSize: 10 });

          D.drawBadge(
            ctx, leftInner.x + leftInner.w, leftInner.y,
            'r = ' + fmtSigned(rVal, 3),
            unflip ? P.emerald : P.coral,
            'right'
          );

          var plotBoxL = {
            x: leftInner.x,
            y: leftInner.y + 22,
            w: leftInner.w,
            h: leftInner.h - 122
          };
          var yLim = isChip ? 1.0 : 1.5;
          var axL = D.axes(ctx, plotBoxL, {
            xMin: 78.0,
            xMax: 88.0,
            yMin: -yLim,
            yMax: yLim,
            xTicks: 5,
            yTicks: 4,
            yZeroLine: true,
            xLabel: 'Recording Time (s)',
            yLabel: '3 Hz SVF4 (m/s^2)',
            fmtX: function (v) { return v.toFixed(0) + 's'; }
          });

          D.plotCurve(ctx, axL, xsP, chY, { color: P.cyan, width: 2.0 });
          D.plotCurve(ctx, axL, xsP, hipY, { color: hipCol, width: 2.1, fillAlpha: 0.08 });
          D.drawPlayhead(ctx, axL, tPol, tPol.toFixed(2) + 's', P.white);

          // Bottom chip-frame 180 deg horizontal vector indicator
          var vecBox = {
            x: leftInner.x,
            y: plotBoxL.y + plotBoxL.h + 8,
            w: leftInner.w,
            h: leftInner.h - (plotBoxL.h + 30)
          };
          ctx.save();
          D.roundRect(ctx, vecBox.x, vecBox.y, vecBox.w, vecBox.h, 6);
          ctx.fillStyle = 'rgba(8, 13, 25, 0.55)';
          ctx.fill();
          ctx.strokeStyle = P.grid;
          ctx.lineWidth = 1;
          ctx.stroke();

          var chNow = M.sampleSeries(xsP, chY, tPol);
          var chXNow = M.sampleSeries(xsP, pol.chest_in_hip_chip_x, tPol);
          var chZNow = M.sampleSeries(xsP, pol.chest_world_z, tPol);
          var hipRawXNow = M.sampleSeries(xsP, pol.hip_raw_chip_x, tPol);
          var hipUnfXNow = M.sampleSeries(xsP, pol.hip_unflipped_chip_x, tPol);
          var hipRawZNow = M.sampleSeries(xsP, pol.hip_raw_world_z, tPol);
          var hipUnfZNow = M.sampleSeries(xsP, pol.hip_unflipped_world_z, tPol);
          var hipXNow = unflip ? hipUnfXNow : hipRawXNow;
          var hipZNow = unflip ? hipUnfZNow : hipRawZNow;
          var hipShowNow = isChip ? hipXNow : hipZNow;

          var rad = Math.min(34, vecBox.h * 0.36);
          var cyV = vecBox.y + vecBox.h * 0.54;
          var cx1 = vecBox.x + rad + 22;
          var cx2 = vecBox.x + rad * 3.4 + 46;

          function drawMiniCompass(cx, cy, label, vx, vy, col, ghostVx, ghostVy) {
            ctx.save();
            ctx.beginPath();
            ctx.arc(cx, cy, rad, 0, Math.PI * 2);
            ctx.fillStyle = D.alphaColor(col, 0.07);
            ctx.fill();
            ctx.strokeStyle = P.panelBorder;
            ctx.lineWidth = 1;
            ctx.stroke();

            ctx.beginPath();
            ctx.moveTo(cx - rad, cy);
            ctx.lineTo(cx + rad, cy);
            ctx.moveTo(cx, cy - rad);
            ctx.lineTo(cx, cy + rad);
            ctx.strokeStyle = P.grid;
            ctx.stroke();

            var sc = rad / 1.1;
            if (isFinite(ghostVx)) {
              var gdx = M.clamp(ghostVx * sc, -rad + 3, rad - 3);
              var gdy = M.clamp(-ghostVy * sc, -rad + 3, rad - 3);
              D.drawArrow(ctx, cx, cy, cx + gdx, cy + gdy, D.alphaColor(P.coral, 0.45), 1.6, 6);
            }
            var dx = M.clamp(vx * sc, -rad + 3, rad - 3);
            var dy = M.clamp(-vy * sc, -rad + 3, rad - 3);
            D.drawArrow(ctx, cx, cy, cx + dx, cy + dy, col, 2.5, 7);

            ctx.font = '700 9.5px ' + FONT_MONO;
            ctx.fillStyle = col;
            ctx.textAlign = 'center';
            ctx.textBaseline = 'bottom';
            ctx.fillText(label, cx, cy - rad - 3);
            ctx.restore();
          }

          drawMiniCompass(cx1, cyV, 'CHEST', chXNow, chZNow, P.cyan, NaN, NaN);
          drawMiniCompass(cx2, cyV, unflip ? 'HIP Rz180' : 'HIP RAW', hipXNow, hipZNow, hipCol, unflip ? hipRawXNow : NaN, unflip ? hipRawZNow : NaN);

          // Text readout on right of mini-compasses
          var infoX = cx2 + rad + 18;
          var infoW = vecBox.x + vecBox.w - infoX - 8;
          if (infoW > 80) {
            ctx.font = '700 10.5px ' + FONT_MONO;
            ctx.fillStyle = hipCol;
            ctx.textAlign = 'left';
            ctx.textBaseline = 'top';
            ctx.fillText(fitText(ctx, unflip ? 'O_24 Rz180 = diag(-1,-1,+1)' : 'INVERTED: 180 deg HORIZ FLIP', infoW), infoX, vecBox.y + 10);

            ctx.font = '500 10px ' + FONT_MONO;
            ctx.fillStyle = P.text;
            ctx.fillText(fitText(ctx, 'CHEST: ' + fmtSigned(chNow, 2) + ' m/s^2', infoW), infoX, vecBox.y + 29);
            ctx.fillText(fitText(ctx, 'HIP:   ' + fmtSigned(hipShowNow, 2) + ' m/s^2', infoW), infoX, vecBox.y + 45);
            ctx.fillStyle = P.muted;
            ctx.fillText(fitText(ctx, 'Stage 1: 4-op R_z -> Stage 2: 21-ch', infoW), infoX, vecBox.y + 64);
            ctx.fillText(fitText(ctx, 'WP1: survives short repeat cals', infoW), infoX, vecBox.y + 79);
          }
          ctx.restore();
        }

        // ---- RIGHT PANEL: Recenter Hitch Guard ----
        if (rec && rec.t_s && rec.t_s.length > 0) {
          var xsR = rec.t_s;
          var t0R = xsR[0];
          var t1R = xsR[xsR.length - 1];
          var tRec = t0R + (t / 10.0) * (t1R - t0R);
          var f0 = rec.markers.freeze_span_s[0];
          var f1 = rec.markers.freeze_span_s[1];
          var snapT = rec.markers.snap_t_s;

          D.drawLegend(ctx, rightInner.x + 2, rightInner.y + 1, [
            { label: 'HMD Yaw (deg)', color: P.cyan },
            { label: 'CHEST omega (deg/s)', color: P.amber }
          ], { maxW: rightInner.w - 135, fontSize: 10 });

          var inFreeze = tRec >= f0 && tRec <= f1;
          var postSnap = tRec >= snapT && tRec <= snapT + 0.090;
          var statusLbl = inFreeze ? 'FREEZE (56.3 ms)' : (postSnap ? 'STALL_HOLD: VETO' : '0 FALSE SHIFTS');
          var statusCol = inFreeze ? P.violet : (postSnap ? P.coral : P.emerald);
          D.drawBadge(ctx, rightInner.x + rightInner.w, rightInner.y, statusLbl, statusCol, 'right');

          var topPlotR = {
            x: rightInner.x,
            y: rightInner.y + 22,
            w: rightInner.w,
            h: Math.floor((rightInner.h - 32) * 0.54)
          };
          var axRT = D.axes(ctx, topPlotR, {
            xMin: t0R,
            xMax: t1R,
            yMin: -158,
            yMax: -68,
            xTicks: 4,
            yTicks: 4,
            yLabel: 'HMD Yaw (deg)',
            fmtX: function (v) { return (v - t0R).toFixed(2) + 's'; }
          });

          D.drawSpanV(ctx, axRT, f0, f1, '56.3 ms FREEZE', P.violet, { alpha: 0.22, yOffset: 2 });
          D.drawMarkerV(ctx, axRT, snapT, '-15.15 deg / 3.12 cm', P.coral, { yOffset: 28 });
          D.plotCurve(ctx, axRT, xsR, rec.hmd_yaw_deg, { color: P.cyan, width: 2.2 });
          D.drawPlayhead(ctx, axRT, tRec, '+' + (tRec - t0R).toFixed(2) + 's', P.white);

          var botPlotR = {
            x: rightInner.x,
            y: topPlotR.y + topPlotR.h + 8,
            w: rightInner.w,
            h: rightInner.h - (topPlotR.h + 30)
          };
          var axRB = D.axes(ctx, botPlotR, {
            xMin: t0R,
            xMax: t1R,
            yMin: 0,
            yMax: 45,
            xTicks: 4,
            yTicks: 3,
            xLabel: 'Window Offset from 2504.304 s',
            yLabel: 'CHEST (deg/s)',
            fmtX: function (v) { return '+' + (v - t0R).toFixed(2) + 's'; }
          });

          D.drawSpanV(ctx, axRB, f0, f1, 'CHEST STILL TURNING', P.amber, { alpha: 0.14, yOffset: 2 });
          D.drawSpanV(ctx, axRB, snapT, Math.min(t1R, snapT + 0.090), 'STALL_HOLD (VETO)', P.emerald, { alpha: 0.12, yOffset: 16 });
          D.plotCurve(ctx, axRB, xsR, rec.chest_omega_deg_s, { color: P.amber, width: 2.1, fillAlpha: 0.14 });
          D.drawPlayhead(ctx, axRB, tRec, '', P.white);
        }
      } else {
        // ---- INTERACTIVE SANDBOX MODE ----
        var scen = api.getControl('scenario') || 'link_freeze';
        var snapAng = Number(api.getControl('snapAngle'));
        if (!isFinite(snapAng)) snapAng = -45;

        var cKey = scen + ':' + snapAng;
        if (state.cacheKey !== cKey || !state.cache) {
          state.cache = m2ComputeSandboxCurves(scen, snapAng);
          state.cacheKey = cKey;
        }
        var sc = state.cache;

        var gapS = 10;
        var leftW = Math.floor((w - 20 - gapS) * 0.58);
        var rightW = w - 20 - gapS - leftW;

        var scenTitles = {
          link_freeze: ['Sandbox: 56 ms Quest Link Freeze', 'preHoldS >= 50 ms -> STALL_HOLD'],
          genuine_recenter: ['Sandbox: Genuine Playspace Recenter', '90 ms SE(2) Cone Settlement'],
          tracking_pause: ['Sandbox: pauseTracking HOLD', 'Zero Delta Compounding + Ring Flush'],
          stale_accel: ['Sandbox: Independent lastAccelTickNs', '-80.1% Trimmed Tracker.kt Contract']
        };
        var stPair = scenTitles[scen] || scenTitles.link_freeze;

        var lp = D.panel(ctx, 10, 10, leftW, h - 20, stPair[0], stPair[1]);
        var rp = D.panel(ctx, 10 + leftW + gapS, 10, rightW, h - 20, 'Guard State Machine & Physical Proof', 'ebd6b198b');

        var topBox = { x: lp.x, y: lp.y + 22, w: lp.w, h: Math.floor((lp.h - 32) * 0.56) };
        var botBox = { x: lp.x, y: topBox.y + topBox.h + 8, w: lp.w, h: lp.h - (topBox.h + 30) };

        if (scen === 'link_freeze') {
          D.drawLegend(ctx, lp.x + 2, lp.y + 1, [
            { label: 'HMD Yaw', color: P.cyan },
            { label: 'Body IMU Yaw', color: P.amber, dash: [4, 3] },
            { label: 'Applied yawFix (0)', color: P.emerald }
          ], { maxW: lp.w, fontSize: 10 });

          var ax1 = D.axes(ctx, topBox, {
            xMin: 0, xMax: 6, yMin: -115, yMax: 95, xTicks: 6, yTicks: 4, yZeroLine: true,
            yLabel: 'Yaw (deg)', fmtX: function (v) { return v.toFixed(0) + 's'; }
          });
          D.drawSpanV(ctx, ax1, 2.00, 2.22, '56.3 ms FREEZE', P.violet, { alpha: 0.22 });
          D.drawMarkerV(ctx, ax1, 2.22, 'Catch-up Snap', P.coral, { yOffset: 18 });
          D.plotCurve(ctx, ax1, sc.ts, sc.y2, { color: P.amber, width: 1.8, dash: [4, 3] });
          D.plotCurve(ctx, ax1, sc.ts, sc.y1, { color: P.cyan, width: 2.2 });
          D.plotCurve(ctx, ax1, sc.ts, sc.y3, { color: P.emerald, width: 2.2 });
          D.drawPlayhead(ctx, ax1, t, t.toFixed(2) + 's', P.white);

          var ax2 = D.axes(ctx, botBox, {
            xMin: 0, xMax: 6, yMin: 0, yMax: 70, xTicks: 6, yTicks: 3,
            xLabel: 'Sandbox Time (s)', yLabel: 'Freeze (ms) / IMU', fmtX: function (v) { return v.toFixed(0) + 's'; }
          });
          D.plotCurve(ctx, ax2, [0, 6], [50, 50], { color: P.coral, width: 1.3, dash: [4, 3] });
          D.plotCurve(ctx, ax2, sc.ts, sc.b1, { color: P.violet, width: 2.2, fillAlpha: 0.16 });
          D.plotCurve(ctx, ax2, sc.ts, sc.b2, { color: P.amber, width: 1.8 });
          D.drawPlayhead(ctx, ax2, t, '', P.white);

          ctx.save();
          ctx.font = '600 9.5px ' + FONT_MONO;
          ctx.fillStyle = P.coral;
          ctx.textAlign = 'right';
          ctx.fillText('BIT_FREEZE_STALL_S = 50 ms', ax2.plot.x + ax2.plot.w - 4, ax2.ty(50) - 4);
          ctx.restore();
        } else if (scen === 'genuine_recenter') {
          var largeEnough = Math.abs(snapAng) >= 15.0;
          D.drawLegend(ctx, lp.x + 2, lp.y + 1, [
            { label: 'HMD Yaw', color: P.cyan },
            { label: 'Shifted Body Yaw', color: P.emerald },
            { label: 'yawFix Step', color: P.amber, dash: [4, 3] }
          ], { maxW: lp.w, fontSize: 10 });

          var axG1 = D.axes(ctx, topBox, {
            xMin: 0, xMax: 6, yMin: -105, yMax: 105, xTicks: 6, yTicks: 4, yZeroLine: true,
            yLabel: 'Yaw (deg)', fmtX: function (v) { return v.toFixed(0) + 's'; }
          });
          D.drawSpanV(ctx, axG1, 2.00, 2.45, largeEnough ? '90 ms SE(2) SETTLE' : '< 15 deg WALL', largeEnough ? P.emerald : P.amber, { alpha: 0.16 });
          D.plotCurve(ctx, axG1, sc.ts, sc.y1, { color: P.cyan, width: 2.2 });
          D.plotCurve(ctx, axG1, sc.ts, sc.y2, { color: P.emerald, width: 2.2 });
          D.plotCurve(ctx, axG1, sc.ts, sc.y3, { color: P.amber, width: 1.7, dash: [4, 3] });
          D.drawPlayhead(ctx, axG1, t, t.toFixed(2) + 's', P.white);

          var axG2 = D.axes(ctx, botBox, {
            xMin: 0, xMax: 6, yMin: 0, yMax: 12, xTicks: 6, yTicks: 3,
            xLabel: 'Sandbox Time (s)', yLabel: 'Cone Err (deg)', fmtX: function (v) { return v.toFixed(0) + 's'; }
          });
          D.plotCurve(ctx, axG2, sc.ts, sc.b2, { color: P.amber, width: 1.5, dash: [4, 3] });
          D.plotCurve(ctx, axG2, sc.ts, sc.b1, { color: P.emerald, width: 2.2, fillAlpha: 0.15 });
          D.drawPlayhead(ctx, axG2, t, '', P.white);

          ctx.save();
          ctx.font = '600 9.5px ' + FONT_MONO;
          ctx.fillStyle = P.amber;
          ctx.textAlign = 'right';
          ctx.fillText('Cone Limit: 6.0 + 35*t deg', axG2.plot.x + axG2.plot.w - 4, axG2.plot.y + 12);
          ctx.restore();
        } else if (scen === 'tracking_pause') {
          D.drawLegend(ctx, lp.x + 2, lp.y + 1, [
            { label: 'SHARK HOLD (0 deg drift)', color: P.emerald },
            { label: 'Naive Compounding (>100 deg!)', color: P.coral, dash: [4, 3] }
          ], { maxW: lp.w, fontSize: 10 });

          var axP1 = D.axes(ctx, topBox, {
            xMin: 0, xMax: 6, yMin: -5, yMax: 145, xTicks: 6, yTicks: 4, yZeroLine: true,
            yLabel: 'Applied Yaw (deg)', fmtX: function (v) { return v.toFixed(0) + 's'; }
          });
          D.drawSpanV(ctx, axP1, 1.80, 3.80, 'pauseTracking = TRUE', P.amber, { alpha: 0.18 });
          D.drawMarkerV(ctx, axP1, 3.80, 'Ring Flush (<0.15s safe)', P.cyan, { yOffset: 18 });
          D.plotCurve(ctx, axP1, sc.ts, sc.y2, { color: P.coral, width: 2.0, dash: [4, 3] });
          D.plotCurve(ctx, axP1, sc.ts, sc.y1, { color: P.emerald, width: 2.4, fillAlpha: 0.1 });
          D.drawPlayhead(ctx, axP1, t, t.toFixed(2) + 's', P.white);

          var axP2 = D.axes(ctx, botBox, {
            xMin: 0, xMax: 6, yMin: -0.1, yMax: 1.25, xTicks: 6, yTicks: 2,
            xLabel: 'Sandbox Time (s)', yLabel: 'Gate / Flush', fmtX: function (v) { return v.toFixed(0) + 's'; }
          });
          D.plotCurve(ctx, axP2, sc.ts, sc.b1, { color: P.amber, width: 2.0, fillAlpha: 0.16 });
          D.plotCurve(ctx, axP2, sc.ts, sc.b2, { color: P.cyan, width: 2.2, fillAlpha: 0.25 });
          D.drawPlayhead(ctx, axP2, t, '', P.white);
        } else {
          // stale_accel
          D.drawLegend(ctx, lp.x + 2, lp.y + 1, [
            { label: 'lastDataTickNs (rot 6ms)', color: P.cyan },
            { label: 'lastAccelTickNs (STALE)', color: P.coral }
          ], { maxW: lp.w, fontSize: 10 });

          var axA1 = D.axes(ctx, topBox, {
            xMin: 0, xMax: 6, yMin: 0, yMax: 195, xTicks: 6, yTicks: 4,
            yLabel: 'Packet Age (ms)', fmtX: function (v) { return v.toFixed(0) + 's'; }
          });
          D.drawSpanV(ctx, axA1, 1.80, 3.80, 'ROT-ONLY PACKETS (NO ACCEL)', P.coral, { alpha: 0.14 });
          D.plotCurve(ctx, axA1, [0, 6], [50, 50], { color: P.amber, width: 1.4, dash: [4, 3] });
          D.plotCurve(ctx, axA1, sc.ts, sc.y1, { color: P.cyan, width: 2.0 });
          D.plotCurve(ctx, axA1, sc.ts, sc.y2, { color: P.coral, width: 2.3, fillAlpha: 0.12 });
          D.drawPlayhead(ctx, axA1, t, t.toFixed(2) + 's', P.white);

          var axA2 = D.axes(ctx, botBox, {
            xMin: 0, xMax: 6, yMin: 0, yMax: 15, xTicks: 6, yTicks: 3,
            xLabel: 'Sandbox Time (s)', yLabel: 'False Pull (deg)', fmtX: function (v) { return v.toFixed(0) + 's'; }
          });
          D.plotCurve(ctx, axA2, sc.ts, sc.b2, { color: P.coral, width: 2.0, dash: [4, 3] });
          D.plotCurve(ctx, axA2, [0, 6], [0, 0], { color: P.emerald, width: 2.4 });
          D.drawPlayhead(ctx, axA2, t, '', P.white);

          ctx.save();
          ctx.font = '600 9.5px ' + FONT_MONO;
          ctx.fillStyle = P.emerald;
          ctx.textAlign = 'right';
          ctx.fillText('alpha/v2 lastAccelTickNs: 0.00 deg pull', axA2.plot.x + axA2.plot.w - 4, axA2.plot.y + 13);
          ctx.restore();
        }

        // ---- RIGHT PANEL: Live State Machine / Physical Diagram ----
        ctx.save();
        if (scen === 'link_freeze' || scen === 'genuine_recenter') {
          var isRec = scen === 'genuine_recenter';
          var isLargeR = Math.abs(snapAng) >= 15.0;
          var curState = 0; // 0: NORMAL, 1: PRE-HOLD/FREEZE, 2: SE(2) 90ms, 3: OUTCOME
          if (!isRec) {
            if (t >= 2.00 && t < 2.22) curState = 1;
            else if (t >= 2.22 && t < 3.60) curState = 3;
          } else {
            if (t >= 2.00 && t < 2.45) curState = isLargeR ? 2 : 0;
            else if (t >= 2.45) curState = isLargeR ? 3 : 0;
          }

          var states = [
            { title: '1. NORMAL TRACKING', sub: 'Rolling 0.15 s HMD/IMU snapshot', col: P.cyan },
            { title: '2. PRE-CUT OPTICAL HOLD', sub: 'Freeze >= 50 ms / VRLink >= 55 ms', col: P.violet },
            { title: '3. 90 ms SE(2) SETTLEMENT', sub: 'ang <= 6 + 35*t deg | <250 deg/s', col: P.amber },
            {
              title: !isRec ? '4. STALL_HOLD (REJECTED)' : (isLargeR ? '4. COMMIT yawFix SHIFT' : '4. BELOW 15 deg WALL'),
              sub: !isRec ? '0 false RECENTER_SHIFT triggers' : (isLargeR ? 'applyPlayspaceYawShift(' + fmtSigned(snapAng, 0) + ' deg)' : 'Small <15 deg recenter unobservable'),
              col: !isRec ? P.emerald : (isLargeR ? P.emerald : P.amber)
            }
          ];

          var boxH = 44;
          var boxGap = 10;
          var sy = rp.y + 4;
          for (var si = 0; si < states.length; si++) {
            var act = curState === si;
            var stObj = states[si];
            D.roundRect(ctx, rp.x + 6, sy, rp.w - 12, boxH, 7);
            ctx.fillStyle = D.alphaColor(stObj.col, act ? 0.22 : 0.05);
            ctx.fill();
            ctx.strokeStyle = act ? stObj.col : D.alphaColor(stObj.col, 0.32);
            ctx.lineWidth = act ? 2.1 : 1.0;
            ctx.stroke();

            ctx.font = '700 11px ' + FONT_MONO;
            ctx.fillStyle = act ? P.text : P.muted;
            ctx.textAlign = 'left';
            ctx.textBaseline = 'top';
            ctx.fillText(fitText(ctx, stObj.title, rp.w - 32), rp.x + 16, sy + 7);

            ctx.font = '500 10px ' + FONT_MONO;
            ctx.fillStyle = act ? stObj.col : P.muted;
            ctx.fillText(fitText(ctx, stObj.sub, rp.w - 32), rp.x + 16, sy + 24);

            if (si < states.length - 1) {
              D.drawArrow(ctx, rp.x + rp.w * 0.5, sy + boxH + 1, rp.x + rp.w * 0.5, sy + boxH + boxGap - 1, P.axis, 1.4, 5);
            }
            sy += boxH + boxGap;
          }

          // Top-down SE(2) compass dial below state machine
          var dialCy = sy + (rp.y + rp.h - sy) * 0.52;
          var dialR = Math.min(62, (rp.y + rp.h - sy) * 0.42);
          var dialCx = rp.x + rp.w * 0.5;
          if (dialR > 26) {
            ctx.beginPath();
            ctx.arc(dialCx, dialCy, dialR, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(8, 13, 25, 0.65)';
            ctx.fill();
            ctx.strokeStyle = P.panelBorder;
            ctx.lineWidth = 1.2;
            ctx.stroke();

            var hYawNow = M.sampleSeries(sc.ts, sc.y1, t);
            var bYawNow = M.sampleSeries(sc.ts, sc.y2, t);
            var aH = M.deg2rad(hYawNow - 90);
            var aB = M.deg2rad(bYawNow - 90);

            D.drawArrow(ctx, dialCx, dialCy, dialCx + Math.cos(aH) * (dialR - 10), dialCy + Math.sin(aH) * (dialR - 10), P.cyan, 2.5, 8);
            D.drawArrow(ctx, dialCx, dialCy, dialCx + Math.cos(aB) * (dialR - 18), dialCy + Math.sin(aB) * (dialR - 18), P.emerald, 2.5, 8);

            ctx.font = '600 10px ' + FONT_MONO;
            ctx.fillStyle = P.cyan;
            ctx.textAlign = 'left';
            ctx.fillText('HMD: ' + fmtSigned(hYawNow, 1) + ' deg', rp.x + 10, dialCy - 10);
            ctx.fillStyle = P.emerald;
            ctx.fillText('BODY: ' + fmtSigned(bYawNow, 1) + ' deg', rp.x + 10, dialCy + 8);
          }
        } else if (scen === 'tracking_pause') {
          var isP = t >= 1.80 && t <= 3.80;
          var isFlush = t > 3.80 && t < 4.05;
          var holdV = M.sampleSeries(sc.ts, sc.y1, t);
          var badV = M.sampleSeries(sc.ts, sc.y2, t);

          D.drawBadge(ctx, rp.x + rp.w * 0.5, rp.y + 8, isP ? 'PAUSE ACTIVE: ALL MODULES FROZEN' : (isFlush ? 'UNPAUSE: FLUSHING RINGS (<0.15s)' : 'LIVE 200 Hz TRACKING'), isP ? P.amber : (isFlush ? P.cyan : P.emerald), 'center');

          var cards = [
            { k: 'SHARK Applied Yaw (HOLD)', v: fmtSigned(holdV, 2) + ' deg', col: P.emerald, desc: 'targetSafeDeg = appliedYawDeg; 0.00 deg bleed' },
            { k: 'Naive Unpaused Compounding', v: fmtSigned(badV, 1) + ' deg', col: P.coral, desc: 'Re-applying delta onto un-refreshed bones >100 deg/50ms' },
            { k: 'Pause Calibration Clock Cap', v: '<= 60 s wall / <= 10 s pause', col: P.cyan, desc: 'Svf4FastObserver closes calibration window on long pause' },
            { k: 'Unpause Hygiene', v: 'onUnpauseTracking() Flush', col: P.violet, desc: 'Clears Bus, Ring, Posture, HmdGuard, OTPE even <0.15 s' }
          ];
          var cyP = rp.y + 40;
          for (var ci = 0; ci < cards.length; ci++) {
            D.roundRect(ctx, rp.x + 6, cyP, rp.w - 12, 76, 7);
            ctx.fillStyle = D.alphaColor(cards[ci].col, 0.08);
            ctx.fill();
            ctx.strokeStyle = D.alphaColor(cards[ci].col, 0.45);
            ctx.lineWidth = 1.2;
            ctx.stroke();

            ctx.font = '700 10.5px ' + FONT_MONO;
            ctx.fillStyle = P.muted;
            ctx.textAlign = 'left';
            ctx.textBaseline = 'top';
            ctx.fillText(cards[ci].k, rp.x + 16, cyP + 10);

            ctx.font = '700 15px ' + FONT_MONO;
            ctx.fillStyle = cards[ci].col;
            ctx.fillText(cards[ci].v, rp.x + 16, cyP + 28);

            ctx.font = '500 10px ' + FONT_SANS;
            ctx.fillStyle = P.text;
            ctx.fillText(fitText(ctx, cards[ci].desc, rp.w - 32), rp.x + 16, cyP + 52);
            cyP += 86;
          }
        } else {
          // stale_accel diagram
          var rAge = M.sampleSeries(sc.ts, sc.y1, t);
          var aAge = M.sampleSeries(sc.ts, sc.y2, t);
          var aStale = aAge > 50.0;

          D.drawBadge(ctx, rp.x + rp.w * 0.5, rp.y + 8, aStale ? 'ACCEL STALE (>50 ms) -> GATED TO HOLD' : 'ROT + ACCEL FRESH (PHASE-LOCKED)', aStale ? P.coral : P.emerald, 'center');

          var rows = [
            { k: 'lastDataTickNs (Rotation UDP/HID)', v: rAge.toFixed(1) + ' ms (FRESH)', col: P.cyan, note: 'Rotation-only packets call dataTick(hasAccel=false)' },
            { k: 'lastAccelTickNs (accelReceiptTickNs)', v: aAge.toFixed(1) + ' ms (' + (aStale ? 'STALE' : 'FRESH') + ')', col: aStale ? P.coral : P.emerald, note: 'Stamped ONLY on dataTick(true) / accelTick() / setAccel' },
            { k: 'JMM Lock-Free Double-Read', v: 'rotNs2 == rotNs guard', col: P.violet, note: 'Zero lock contention; -80.1% trimmed Tracker.kt diff' },
            { k: 'Rate-Adaptive Ceiling (50-1000 Hz)', v: 'soft 20..55 ms | hard 50..120 ms', col: P.amber, note: 'EMA nominalDataIntervalMs keeps 50 Hz BNO085 alive' }
          ];
          var cyA = rp.y + 40;
          for (var ai = 0; ai < rows.length; ai++) {
            D.roundRect(ctx, rp.x + 6, cyA, rp.w - 12, 76, 7);
            ctx.fillStyle = D.alphaColor(rows[ai].col, 0.08);
            ctx.fill();
            ctx.strokeStyle = D.alphaColor(rows[ai].col, 0.45);
            ctx.lineWidth = 1.2;
            ctx.stroke();

            ctx.font = '700 10.5px ' + FONT_MONO;
            ctx.fillStyle = P.muted;
            ctx.textAlign = 'left';
            ctx.textBaseline = 'top';
            ctx.fillText(rows[ai].k, rp.x + 16, cyA + 10);

            ctx.font = '700 14px ' + FONT_MONO;
            ctx.fillStyle = rows[ai].col;
            ctx.fillText(rows[ai].v, rp.x + 16, cyA + 28);

            ctx.font = '500 10px ' + FONT_SANS;
            ctx.fillStyle = P.text;
            ctx.fillText(fitText(ctx, rows[ai].note, rp.w - 32), rp.x + 16, cyA + 52);
            cyA += 86;
          }
        }
        ctx.restore();
      }
    },
    getDynamicCard: function (state, api) {
      var mode = api.getMode();
      if (mode === 'real') {
        var unflip = Boolean(api.getControl('applyUnflip'));
        return {
          title: 'Real Hardware Chaos Defended (user1_134508 & 072652 E169)',
          subtitle: '100% Real Telemetry | alpha/v2 @ ebd6b198b',
          badge: unflip ? 'Rz180 Unflipped' : 'Raw <22 Fault',
          accent: unflip ? P.emerald : P.coral,
          summary: 'Side-by-side real proof of SHARK front-end hardware normalization: protocol <22 extension accelerometer Rz180 inversion on HIP (left) and a real 56.3 ms Quest Link wireless freeze + catch-up snap (right).',
          decision: unflip
            ? 'O_24 Rz180 unflip active: HIP-to-CHEST sensor-X correlation flips from r = -0.920 to r = +0.920 (world Z -0.528 -> +0.667), while HmdRecenterGuard rejects E169 with 0 false RECENTER_SHIFT triggers.'
            : 'Raw <22 accel un-corrected: HIP anti-correlates at r = -0.920, poisoning all 3 edges touching HIP in 6T until TrackerAccelPolarityMonitor isolates and confirms Rz180.',
          kv: [
            { k: 'Polarity Flip', v: 'r: -0.920 -> +0.920 (user1_134508)' },
            { k: 'E169 Link Freeze', v: '56.3 ms freeze | -15.15 deg snap' },
            { k: 'False Shifts', v: '0 / 41 captures (13.38 hr corpus)' },
            { k: 'WP1 Survival', v: '6 / 6 repeat-cal paths preserved' }
          ]
        };
      }

      var scen = api.getControl('scenario') || 'link_freeze';
      var snapAng = Number(api.getControl('snapAngle')) || -45;
      var descMap = {
        link_freeze: {
          title: 'Scenario: 56 ms Quest Link Wireless Freeze',
          badge: 'STALL_HOLD',
          accent: P.violet,
          decision: 'preHoldS reaches 56.3 ms (>= 50 ms BIT_FREEZE_STALL_S) while body IMUs continue rotating. HmdRecenterGuard classifies the catch-up snap as a wireless hitch and keeps yawFix = 0.00 deg.',
          kv: [{ k: 'Freeze Gate', v: '>= 50 ms bit / >= 55 ms screw' }, { k: 'Body IMU Gate', v: '< 10.0 deg required for recenter' }]
        },
        genuine_recenter: {
          title: 'Scenario: Genuine Playspace Recenter (' + fmtSigned(snapAng, 0) + ' deg)',
          badge: Math.abs(snapAng) >= 15 ? 'SE(2) COMMIT' : '< 15 deg WALL',
          accent: Math.abs(snapAng) >= 15 ? P.emerald : P.amber,
          decision: Math.abs(snapAng) >= 15
            ? 'Clean HMD cut with 0 ms pre-freeze and still body IMUs (< 10 deg) settles inside the 90 ms SE(2) cone (6 + 35*t deg) and commits applyPlayspaceYawShift(' + fmtSigned(snapAng, 0) + ' deg).'
            : 'Physical Wall: |snapAngle| < 15.0 deg stays below JUMP_ROT_DEG while SteamVR omits OpenVR 801/804/808 recenter events.',
          kv: [{ k: 'Confirm Window', v: '90 ms rigid gravity-aligned SE(2)' }, { k: 'Snapback Veto', v: '> 250 deg/s (> 1.5 deg) -> GLITCH_HOLD' }]
        },
        tracking_pause: {
          title: 'Scenario: Tracking Pause (HOLD & Ring Flush)',
          badge: 'PAUSE HOLD',
          accent: P.amber,
          decision: 'Freezing all estimators on pauseTracking prevents >100 deg / 50 ms bone-delta compounding; onUnpauseTracking() flushes filter rings even across < 0.15 s pauses.',
          kv: [{ k: 'Pause Drift', v: '0.000 deg HOLD' }, { k: 'Calib Pause Cap', v: '<= 10.0 s pause / <= 60.0 s wall' }]
        },
        stale_accel: {
          title: 'Scenario: Independent lastAccelTickNs Freshness',
          badge: 'TRACKER CONTRACT',
          accent: P.cyan,
          decision: 'Rotation-only packets call dataTick(hasAccel=false), leaving accelReceiptTickNs() aging cleanly past 50 ms so FrontEndSignalBus gates stale accel to HOLD.',
          kv: [{ k: 'Tracker.kt Diff', v: '-80.1% trim (532 -> 106 L pre-WP1)' }, { k: 'Rate-Adaptive', v: '50-1000 Hz safe (44/80 ms @ 50 Hz)' }]
        }
      };
      var info = descMap[scen] || descMap.link_freeze;
      return {
        title: info.title,
        subtitle: 'Interactive Front-End Guard Sandbox',
        badge: info.badge,
        accent: info.accent,
        decision: info.decision,
        kv: info.kv
      };
    },
    getMetrics: function (state, api) {
      var mode = api.getMode();
      if (mode === 'real') {
        var unflip = Boolean(api.getControl('applyUnflip'));
        return [
          { label: 'HIP-CHEST Chip X', value: unflip ? 'r = +0.920' : 'r = -0.920', note: 'user1_134508 [78..88 s] Rz180', color: unflip ? P.emerald : P.coral },
          { label: 'E169 Link Freeze', value: '56.3 ms', note: 'Snap -15.15 deg / 3.12 cm rejected', color: P.violet },
          { label: 'False Recenter Shifts', value: '0 / 41', note: '13.38 hr corpus | 90 ms SE(2) filter', color: P.emerald },
          { label: 'Tracker.kt Trim', value: '-80.1%', note: 'Independent lastAccelTickNs seqlock', color: P.cyan }
        ];
      }
      var scen = api.getControl('scenario') || 'link_freeze';
      var snapAng = Number(api.getControl('snapAngle')) || -45;
      return [
        { label: 'Active Scenario', value: scen.replace('_', ' '), note: 'Switch above to test all 4 guards', color: P.cyan },
        { label: 'SE(2) Settle Window', value: '90 ms', note: 'Cone <= 6.0 + 35*t deg | <250 deg/s', color: P.emerald },
        { label: 'Snap Angle', value: fmtSigned(snapAng, 0) + ' deg', note: 'Threshold: >= 15.0 deg or >= 0.15 m', color: P.amber },
        { label: 'Packet Age Bounds', value: '20-55 / 50-120 ms', note: 'Rate-adaptive 50-1000 Hz safe', color: P.violet }
      ];
    }
  });

  /* ==========================================================================
   * MODULE 3: 6 Hz Wobble (SVF4) & 3D Strap Lever Arm (OTPE)
   * ========================================================================== */

  function m3SimulateSandbox(wobbleAmp, useCauchy, pokeTimes) {
    var dur = 14.0;
    var hz = 50.0;
    var dt = 1.0 / hz;
    var n = Math.floor(dur * hz) + 1;

    var ts = new Array(n);
    var thetaArr = new Array(n);
    var wobbleArr = new Array(n);
    var uxHatArr = new Array(n);
    var uzHatArr = new Array(n);
    var errCmArr = new Array(n);
    var wArr = new Array(n);
    var resArr = new Array(n);
    var pokeArr = new Array(n);

    // True strap lever arm u_true in local limb frame (meters): 5.8 cm radial, 4.2 cm anterior
    var uxTrue = 0.058;
    var uzTrue = 0.042;
    // Start cold prior at nominal center (0.015, 0.010) -> initial error ~5.35 cm
    var uxPrior = 0.015;
    var uzPrior = 0.010;

    // 2x2 Gram matrix G + RHS b (OTPE style with COLD_LAMBDA regularization)
    var lam = 8.0;
    var g00 = 0.0, g01 = 0.0, g11 = 0.0;
    var b0 = 0.0, b1 = 0.0;
    var uxCur = uxPrior;
    var uzCur = uzPrior;

    // Causal 3.0 Hz SVF4 state (4-pole on 2 accel channels + 4 orientation channels)
    var wc = 2.0 * Math.PI * 3.0;
    var aStep = wc * dt;
    var eStep = Math.exp(-aStep);
    var a2 = 0.5 * aStep * aStep;
    var a3 = (aStep * aStep * aStep) / 6.0;

    // 4 channels: ax_meas, az_meas, cos(th), sin(th)
    var y1 = [0, 0, 1, 0];
    var y2 = [0, 0, 1, 0];
    var y3 = [0, 0, 1, 0];
    var y4 = [0, 0, 1, 0];
    var xPrev = [0, 0, 1, 0];

    var dBase = Math.max(0.30, 0.85 * 0.42); // 0.357 m/s^2 base scale

    var i, p;
    for (i = 0; i < n; i++) {
      var t = i * dt;
      ts[i] = t;

      // Gentle 2-harmonic limb swing (0.48 Hz + 0.85 Hz) matching normal walking K_k (~6-12 s^-2)
      var w1 = 2.0 * Math.PI * 0.48;
      var w2 = 2.0 * Math.PI * 0.85;
      var th = 0.50 * Math.sin(w1 * t) + 0.22 * Math.sin(w2 * t + 0.7);
      var dth = 0.50 * w1 * Math.cos(w1 * t) + 0.22 * w2 * Math.cos(w2 * t + 0.7);
      var ddth = -0.50 * w1 * w1 * Math.sin(w1 * t) - 0.22 * w2 * w2 * Math.sin(w2 * t + 0.7);

      var c = Math.cos(th);
      var s = Math.sin(th);

      // True rigid lever acceleration: a_joint - a_imu = R_ddot * u_true
      var r00dd = -c * dth * dth - s * ddth;
      var r01dd = s * dth * dth - c * ddth;
      var r10dd = -s * dth * dth + c * ddth;
      var r11dd = -c * dth * dth - s * ddth;

      var yTrueX = r00dd * uxTrue + r01dd * uzTrue;
      var yTrueZ = r10dd * uxTrue + r11dd * uzTrue;

      // Soft-tissue ~6.0 Hz wobble modulated by angular velocity
      var wobEnv = 0.35 + 0.65 * Math.min(1.0, Math.abs(dth) / 2.5);
      var wobX = wobbleAmp * wobEnv * Math.sin(2.0 * Math.PI * 5.8 * t + 0.3);
      var wobZ = wobbleAmp * wobEnv * Math.cos(2.0 * Math.PI * 6.2 * t - 0.5);

      // In-place hand poke impulses: whips strap IMU orientation sharply while bone stays calm
      // (large K_k with small observed ||y_e|| -> exact physical test of OTPE Cauchy-4!)
      var pokeMag = 0.0;
      var pokeAng = 0.0;
      for (p = 0; p < pokeTimes.length; p++) {
        var dp = t - pokeTimes[p];
        if (dp >= 0 && dp < 0.65) {
          var env = Math.sin(Math.PI * Math.min(1, dp / 0.28)) * Math.exp(-dp * 3.0);
          pokeAng += 1.45 * Math.sin(2.0 * Math.PI * 4.2 * dp) * env;
          pokeMag += 20.0 * env;
        }
      }

      var cImu = Math.cos(th + pokeAng);
      var sImu = Math.sin(th + pokeAng);
      var xNow = [yTrueX + wobX, yTrueZ + wobZ, cImu, sImu];
      for (var ch = 0; ch < 4; ch++) {
        var uIn = 0.5 * (xPrev[ch] + xNow[ch]);
        var e1 = y1[ch] - uIn;
        var e2 = y2[ch] - uIn;
        var e3 = y3[ch] - uIn;
        var e4 = y4[ch] - uIn;
        y1[ch] = uIn + eStep * e1;
        y2[ch] = uIn + eStep * (e2 + aStep * e1);
        y3[ch] = uIn + eStep * (e3 + aStep * e2 + a2 * e1);
        y4[ch] = uIn + eStep * (e4 + aStep * e3 + a2 * e2 + a3 * e1);
        xPrev[ch] = xNow[ch];
      }

      // Filtered y_e and analytic 2nd derivative K_k = wc^2 * (y2 - 2*y3 + y4)
      var yfX = y4[0];
      var yfZ = y4[1];
      var cdd = wc * wc * (y2[2] - 2.0 * y3[2] + y4[2]);
      var sdd = wc * wc * (y2[3] - 2.0 * y3[3] + y4[3]);

      // K_f = [[cdd, -sdd], [sdd, cdd]]
      var k00 = cdd, k01 = -sdd;
      var k10 = sdd, k11 = cdd;
      var kFrob = Math.sqrt(k00 * k00 + k01 * k01 + k10 * k10 + k11 * k11);

      // Residual against current estimate
      var predX = k00 * uxCur + k01 * uzCur;
      var predZ = k10 * uxCur + k11 * uzCur;
      var rx = yfX - predX;
      var rz = yfZ - predZ;
      var r2 = rx * rx + rz * rz;
      var rNorm = Math.sqrt(r2);

      // Observed ||y|| scaling (never ||A*u|| -> in-place pokes cannot inflate d_e!)
      var yNorm = Math.hypot(yfX, yfZ);
      var dScale = dBase + 0.25 * yNorm;
      var ratio2 = r2 / (dScale * dScale);
      var wCauchy = 1.0 / (1.0 + ratio2 * ratio2);
      var wEff = useCauchy ? wCauchy : 1.0;

      // Accumulate normal equations after 0.35 s SVF4 warmup when excited (kFrob >= 4.0)
      if (t >= 0.35 && kFrob >= 4.0) {
        var dtW = dt * wEff;
        g00 += dtW * (k00 * k00 + k10 * k10);
        g01 += dtW * (k00 * k01 + k10 * k11);
        g11 += dtW * (k01 * k01 + k11 * k11);
        b0 += dtW * (k00 * yfX + k10 * yfZ);
        b1 += dtW * (k01 * yfX + k11 * yfZ);

        // Regularized 2x2 SPD solve (G + lam*I)*u = b + lam*u_prior
        var m00 = g00 + lam;
        var m01 = g01;
        var m11 = g11 + lam;
        var det = m00 * m11 - m01 * m01;
        if (det > 1e-9) {
          var rhs0 = b0 + lam * uxPrior;
          var rhs1 = b1 + lam * uzPrior;
          uxCur = M.clamp((m11 * rhs0 - m01 * rhs1) / det, -0.22, 0.22);
          uzCur = M.clamp((-m01 * rhs0 + m00 * rhs1) / det, -0.22, 0.22);
        }
      }

      thetaArr[i] = th;
      wobbleArr[i] = Math.hypot(wobX, wobZ);
      uxHatArr[i] = uxCur;
      uzHatArr[i] = uzCur;
      errCmArr[i] = Math.hypot(uxCur - uxTrue, uzCur - uzTrue) * 100.0;
      wArr[i] = useCauchy ? wCauchy : 1.0;
      resArr[i] = rNorm;
      pokeArr[i] = pokeMag;
    }

    return {
      ts: ts,
      theta: thetaArr,
      wobble: wobbleArr,
      uxHat: uxHatArr,
      uzHat: uzHatArr,
      uxTrue: uxTrue,
      uzTrue: uzTrue,
      errCm: errCmArr,
      weight: wArr,
      resid: resArr,
      poke: pokeArr
    };
  }

  E.registerDemo({
    id: 3,
    slug: 'mod-3',
    shortTitle: 'SVF4 Wobble & OTPE Straps',
    title: '3. 6 Hz Wobble (SVF4) & 3D Strap Lever Arm (OTPE)',
    subtitle: 'Causal 3.0 Hz SVF4 attenuates 4-6 Hz shin strap wobble (023041 L_SH), isolating rigid joint dynamics so OTPE converges 3D lever arm u_hat under Cauchy-4 poke rejection.',
    badge: 'DSP & Straps',
    hasRealCapture: true,
    hasSandbox: true,
    defaultMode: 'real',
    autoPlay: true,
    durationSec: { real: 8.0, sandbox: 14.0 },
    controls: [
      {
        id: 'vecMode',
        type: 'select',
        label: 'Signal View',
        default: 'mag',
        options: [
          { value: 'mag', label: 'Horiz Mag ||a||' },
          { value: 'axes', label: 'Ax / Az Components' }
        ],
        modes: ['real']
      },
      {
        id: 'wobbleAmp',
        type: 'slider',
        label: 'Wobble Amplitude',
        min: 0,
        max: 8,
        step: 0.5,
        default: 3.5,
        unit: 'm/s^2',
        modes: ['sandbox']
      },
      {
        id: 'cauchyGuard',
        type: 'toggle',
        label: 'Cauchy-4 Guard',
        default: true,
        onLabel: 'CAUCHY-4 ON',
        offLabel: 'UNPROTECTED L2',
        modes: ['sandbox']
      },
      {
        id: 'triggerPoke',
        type: 'button',
        label: 'Trigger Strap Poke',
        accent: 'coral',
        modes: ['sandbox'],
        onClick: function (state, api) {
          var nowT = api.getTime();
          if (!state.pokeTimes) state.pokeTimes = [6.5];
          var dup = false;
          for (var i = 0; i < state.pokeTimes.length; i++) {
            if (Math.abs(state.pokeTimes[i] - nowT) < 0.45) {
              dup = true;
              break;
            }
          }
          if (!dup) {
            state.pokeTimes.push(nowT);
            state.pokeTimes.sort(function (a, b) { return a - b; });
            if (state.pokeTimes.length > 6) {
              state.pokeTimes.shift();
            }
          }
          state.simDirty = true;
        }
      }
    ],
    explainer: {
      physics: [
        'Trackers sit on skin and elastic straps, not inside bone centers, so rotating a limb adds lever-arm acceleration R_ddot * u_k plus ~4-6 Hz soft-tissue jiggle. Differentiating raw orientation amplifies both skin wobble and wireless ZOH steps.',
        'FrontEndSignalBus passes both world linear acceleration a_k and the 9 entries of rotation matrix R_k through the exact same causal 3.0 Hz 4-pole critically damped SVF4 (with 1e-20 FTZ subnormal flush). Because SVF4 is LTI, the analytic second derivative K_k = wc^2 * (y2 - 2*y3 + y4) stays 0.00 ms phase-locked to filtered acceleration aF_k.',
        'OnlineTrackerPositionEstimator (OTPE) then solves A_e * u_e = y_e using continuous Cauchy-4 residual weights w = 1 / (1 + (r / d_e)^4), where d_e = max(0.30, 0.85 * L_edge) + 0.25 * ||y_e|| scales strictly by observed ||y_e|| so hand pokes drop w near 0 instead of collapsing u_hat.'
      ],
      whatToWatch: [
        'In Real Capture mode (023041 L_SH), watch the 894.5-896.5 s stepping burst: raw accel peaks at 11.297 m/s^2 (2.250 RMS, 4.62 Hz wobble) while causal 3.0 Hz SVF4 tracks the rigid joint at 4.800 peak / 1.009 RMS.',
        'Switch to Interactive Sandbox and toggle Cauchy-4 Guard OFF vs ON across the 6.5 s poke (or click Trigger Strap Poke at any moment): Cauchy-4 plunges w -> 0.00 and holds u_hat rock-steady, whereas unprotected L2 collapses u_hat across the limb.',
        'Drag Wobble Amplitude from 0 to 8 m/s^2 to see 3.0 Hz SVF4 strip high-frequency skin vibration before it reaches the 6x6 normal equations.'
      ],
      codeRefs: [
        'DspFilters.kt:221-250',
        'FrontEndSignalBus.kt:352, 619',
        'OnlineTrackerPositionEstimator.kt:85-103, 1912-1917',
        'IkMath.kt:550-676, 796-915'
      ],
      links: [
        { label: 'Chapter 02: Fast Observers & Straps', href: '../design/02_fast_observers_and_straps.md' },
        { label: 'Chapter 01: Front-End & Guards', href: '../design/01_frontend_and_guards.md' }
      ]
    },
    init: function () {
      return {
        pokeTimes: [6.5],
        simDirty: true,
        simKey: '',
        sim: null
      };
    },
    onReset: function (state) {
      state.pokeTimes = [6.5];
      state.simDirty = true;
    },
    onControlChange: function (id, val, state) {
      if (id === 'wobbleAmp' || id === 'cauchyGuard') {
        state.simDirty = true;
      }
    },
    render: function (ctx, w, h, t, dt, state, api) {
      D.clear(ctx, w, h);
      var mode = api.getMode();

      if (mode === 'real') {
        var sig = api.signals && api.signals.wobble_svf4;
        var vecMode = api.getControl('vecMode') || 'mag';

        var gap = 10;
        var leftW = Math.floor((w - 20 - gap) * 0.62);
        var rightW = w - 20 - gap - leftW;

        var lp = D.panel(
          ctx, 10, 10, leftW, h - 20,
          'Real Capture: 023041 L_SH [889.0..897.0 s]',
          '25 Hz | 4.62 Hz Wobble'
        );
        var rp = D.panel(
          ctx, 10 + leftW + gap, 10, rightW, h - 20,
          'Shin Cross-Section & SVF4 Lever',
          'aF_J = aF_k + K_k * u_k'
        );

        if (sig && sig.t_s && sig.t_s.length > 0) {
          var xs = sig.t_s;
          var t0 = 889.0;
          var t1 = 897.0;
          var tCur = t0 + M.clamp(t, 0, 8.0);

          if (vecMode === 'mag') {
            D.drawLegend(ctx, lp.x + 2, lp.y + 1, [
              { label: 'Raw ||a_xz|| (2.250 RMS / 11.297 peak)', color: P.coral },
              { label: '3.0 Hz SVF4 (1.009 RMS / 4.800 peak)', color: P.cyan }
            ], { maxW: lp.w, fontSize: 10 });
          } else {
            D.drawLegend(ctx, lp.x + 2, lp.y + 1, [
              { label: 'Raw Ax', color: P.coral, width: 1.4 },
              { label: 'SVF4 Ax', color: P.cyan, width: 2.3 },
              { label: 'Raw Az', color: P.amber, width: 1.4 },
              { label: 'SVF4 Az', color: P.emerald, width: 2.3 }
            ], { maxW: lp.w, fontSize: 10 });
          }

          var plotBox = { x: lp.x, y: lp.y + 22, w: lp.w, h: lp.h - 24 };
          var ax = D.axes(ctx, plotBox, {
            xMin: t0,
            xMax: t1,
            yMin: vecMode === 'mag' ? 0 : -10,
            yMax: vecMode === 'mag' ? 12 : 10,
            xTicks: 8,
            yTicks: 5,
            yZeroLine: vecMode !== 'mag',
            xLabel: 'Recording Time (s)',
            yLabel: 'Horiz Accel (m/s^2)',
            fmtX: function (v) { return v.toFixed(0) + 's'; }
          });

          D.drawSpanV(ctx, ax, 894.5, 896.6, '4.62 Hz STEPPING BURST', P.amber, { alpha: 0.11, yOffset: 2 });

          if (vecMode === 'mag') {
            D.plotCurve(ctx, ax, xs, sig.raw_horiz_mag, { color: P.coral, width: 1.6, fillAlpha: 0.10 });
            D.plotCurve(ctx, ax, xs, sig.svf4_horiz_mag, { color: P.cyan, width: 2.4, fillAlpha: 0.14 });
          } else {
            D.plotCurve(ctx, ax, xs, sig.raw_ax, { color: D.alphaColor(P.coral, 0.72), width: 1.3 });
            D.plotCurve(ctx, ax, xs, sig.raw_az, { color: D.alphaColor(P.amber, 0.72), width: 1.3 });
            D.plotCurve(ctx, ax, xs, sig.svf4_ax, { color: P.cyan, width: 2.3 });
            D.plotCurve(ctx, ax, xs, sig.svf4_az, { color: P.emerald, width: 2.3 });
          }
          D.drawPlayhead(ctx, ax, tCur, tCur.toFixed(2) + 's', P.white);

          // ---- RIGHT PANEL: Animated Shin Cross-Section ----
          var rawAx = M.sampleSeries(xs, sig.raw_ax, tCur);
          var rawAz = M.sampleSeries(xs, sig.raw_az, tCur);
          var svfAx = M.sampleSeries(xs, sig.svf4_ax, tCur);
          var svfAz = M.sampleSeries(xs, sig.svf4_az, tCur);
          var rawMag = M.sampleSeries(xs, sig.raw_horiz_mag, tCur);
          var svfMag = M.sampleSeries(xs, sig.svf4_horiz_mag, tCur);
          var wobX = rawAx - svfAx;
          var wobZ = rawAz - svfAz;
          var wobMag = Math.hypot(wobX, wobZ);

          var cx = rp.x + rp.w * 0.5;
          var cy = rp.y + (rp.h - 106) * 0.50 + 8;
          var limbR = Math.min(72, Math.min(rp.w, rp.h - 120) * 0.31);

          // Gentle rigid bone translation driven by SVF4
          var boneOffX = M.clamp(svfAx * 4.5, -18, 18);
          var boneOffY = M.clamp(-svfAz * 4.5, -18, 18);
          var bx = cx + boneOffX;
          var by = cy + boneOffY;

          // Wobble offset of strap IMU relative to skin ring
          var jiggleX = M.clamp(wobX * 3.8, -22, 22);
          var jiggleY = M.clamp(-wobZ * 3.8, -22, 22);

          ctx.save();
          // Reference grid ring
          ctx.beginPath();
          ctx.arc(cx, cy, limbR + 28, 0, Math.PI * 2);
          ctx.strokeStyle = P.grid;
          ctx.lineWidth = 1;
          ctx.setLineDash([4, 4]);
          ctx.stroke();
          ctx.setLineDash([]);

          // Soft tissue sleeve (outer skin ring)
          ctx.beginPath();
          ctx.arc(bx + jiggleX * 0.35, by + jiggleY * 0.35, limbR, 0, Math.PI * 2);
          ctx.fillStyle = D.alphaColor(P.cyan, 0.08);
          ctx.fill();
          ctx.strokeStyle = D.alphaColor(P.amber, 0.55);
          ctx.lineWidth = 2;
          ctx.stroke();

          // Rigid tibia bone core
          ctx.beginPath();
          ctx.arc(bx, by, limbR * 0.34, 0, Math.PI * 2);
          ctx.fillStyle = D.alphaColor(P.cyan, 0.25);
          ctx.fill();
          ctx.strokeStyle = P.cyan;
          ctx.lineWidth = 2;
          ctx.stroke();

          // Strap IMU PCB on outer anterior-lateral surface
          var imuAngle = -Math.PI * 0.28;
          var imuBaseX = bx + Math.cos(imuAngle) * (limbR + 6);
          var imuBaseY = by + Math.sin(imuAngle) * (limbR + 6);
          var imuX = imuBaseX + jiggleX;
          var imuY = imuBaseY + jiggleY;

          // Lever arm u_hat vector from IMU to bone center
          D.drawArrow(ctx, imuBaseX, imuBaseY, bx, by, P.emerald, 2.2, 7);

          // Wobble displacement tether (coral)
          if (wobMag > 0.25) {
            ctx.beginPath();
            ctx.moveTo(imuBaseX, imuBaseY);
            ctx.lineTo(imuX, imuY);
            ctx.strokeStyle = P.coral;
            ctx.lineWidth = 2;
            ctx.setLineDash([3, 2]);
            ctx.stroke();
            ctx.setLineDash([]);
          }

          // Draw IMU PCB rectangle
          ctx.save();
          ctx.translate(imuX, imuY);
          ctx.rotate(imuAngle + Math.PI * 0.5);
          D.roundRect(ctx, -12, -7, 24, 14, 3);
          ctx.fillStyle = P.panel;
          ctx.fill();
          ctx.strokeStyle = wobMag > 1.8 ? P.coral : P.emerald;
          ctx.lineWidth = 2;
          ctx.stroke();
          ctx.restore();

          // SVF4 rigid acceleration vector from bone center
          if (svfMag > 0.15) {
            var vScale = 14.0;
            D.drawArrow(
              ctx, bx, by,
              bx + M.clamp(svfAx * vScale, -65, 65),
              by + M.clamp(-svfAz * vScale, -65, 65),
              P.cyan, 2.6, 8
            );
          }

          // Labels
          ctx.font = '700 10px ' + FONT_MONO;
          ctx.fillStyle = P.cyan;
          ctx.textAlign = 'center';
          ctx.fillText('TIBIA', bx, by + 3);
          ctx.fillStyle = P.emerald;
          ctx.fillText('u_hat', (bx + imuBaseX) * 0.5 + 14, (by + imuBaseY) * 0.5 + 12);
          ctx.fillStyle = wobMag > 1.8 ? P.coral : P.text;
          ctx.fillText('L_SH IMU', imuX, imuY - 12);

          // Bottom telemetry card inside right panel
          var cardY = rp.y + rp.h - 94;
          D.roundRect(ctx, rp.x + 2, cardY, rp.w - 4, 92, 6);
          ctx.fillStyle = 'rgba(8, 13, 25, 0.62)';
          ctx.fill();
          ctx.strokeStyle = P.grid;
          ctx.lineWidth = 1;
          ctx.stroke();

          var attnPct = rawMag > 0.25 ? M.clamp((1.0 - svfMag / rawMag) * 100.0, 0, 99) : 0;
          var rLines = [
            ['Raw ||a_xz||:', rawMag.toFixed(2) + ' m/s^2', P.coral],
            ['3.0 Hz SVF4:', svfMag.toFixed(2) + ' m/s^2', P.cyan],
            ['Wobble Resid:', wobMag.toFixed(2) + ' m/s^2', P.amber],
            ['Spike Cut / RMS:', attnPct.toFixed(0) + '% now | -55% RMS', P.emerald]
          ];
          ctx.font = '600 10.5px ' + FONT_MONO;
          ctx.textBaseline = 'top';
          for (var li = 0; li < rLines.length; li++) {
            var ry = cardY + 9 + li * 20;
            ctx.fillStyle = P.muted;
            ctx.textAlign = 'left';
            ctx.fillText(rLines[li][0], rp.x + 12, ry);
            ctx.fillStyle = rLines[li][2];
            ctx.textAlign = 'right';
            ctx.fillText(rLines[li][1], rp.x + rp.w - 12, ry);
          }
          ctx.restore();
        }
      } else {
        // ---- INTERACTIVE SANDBOX MODE ----
        var wobAmp = Number(api.getControl('wobbleAmp'));
        if (!isFinite(wobAmp)) wobAmp = 3.5;
        var useCauchy = Boolean(api.getControl('cauchyGuard'));
        if (!state.pokeTimes) state.pokeTimes = [6.5];

        var sKey = wobAmp.toFixed(1) + ':' + (useCauchy ? '1' : '0') + ':' + state.pokeTimes.join(',');
        if (state.simDirty || state.simKey !== sKey || !state.sim) {
          state.sim = m3SimulateSandbox(wobAmp, useCauchy, state.pokeTimes);
          state.simKey = sKey;
          state.simDirty = false;
        }
        var sim = state.sim;

        var gapS = 10;
        var leftWS = Math.floor((w - 20 - gapS) * 0.42);
        var rightWS = w - 20 - gapS - leftWS;

        var lpS = D.panel(
          ctx, 10, 10, leftWS, h - 20,
          'Rotating Limb Cross-Section',
          useCauchy ? 'Cauchy-4 Protected' : 'Unprotected L2'
        );
        var rpS = D.panel(
          ctx, 10 + leftWS + gapS, 10, rightWS, h - 20,
          'OTPE u_hat Convergence & Cauchy-4 Weight',
          'w = 1 / (1 + (r / d_e)^4)'
        );

        var thNow = M.sampleSeries(sim.ts, sim.theta, t);
        var uxNow = M.sampleSeries(sim.ts, sim.uxHat, t);
        var uzNow = M.sampleSeries(sim.ts, sim.uzHat, t);
        var errNow = M.sampleSeries(sim.ts, sim.errCm, t);
        var wNow = M.sampleSeries(sim.ts, sim.weight, t);
        var resNow = M.sampleSeries(sim.ts, sim.resid, t);
        var pokeNow = M.sampleSeries(sim.ts, sim.poke, t);
        var wobNow = M.sampleSeries(sim.ts, sim.wobble, t);

        // ---- LEFT PANEL: Rotating Limb Cross-Section + Cauchy-4 Gauge ----
        var cxS = lpS.x + lpS.w * 0.5;
        var cyS = lpS.y + (lpS.h - 102) * 0.48 + 4;
        var limbRS = Math.min(76, Math.min(lpS.w, lpS.h - 125) * 0.34);

        ctx.save();
        // Reference compass
        ctx.beginPath();
        ctx.arc(cxS, cyS, limbRS + 24, 0, Math.PI * 2);
        ctx.strokeStyle = P.grid;
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 4]);
        ctx.stroke();
        ctx.setLineDash([]);

        // Rotating soft tissue + limb
        ctx.save();
        ctx.translate(cxS, cyS);
        ctx.rotate(thNow);

        // Wobble deformation of soft tissue ring
        var deform = M.clamp(wobNow * 0.9, 0, 8);
        ctx.beginPath();
        ctx.ellipse(0, 0, limbRS + deform * Math.sin(t * 36), limbRS - deform * Math.sin(t * 36) * 0.6, 0, 0, Math.PI * 2);
        ctx.fillStyle = D.alphaColor(P.cyan, 0.08);
        ctx.fill();
        ctx.strokeStyle = D.alphaColor(P.amber, 0.5);
        ctx.lineWidth = 2;
        ctx.stroke();

        // Bone center
        ctx.beginPath();
        ctx.arc(0, 0, limbRS * 0.30, 0, Math.PI * 2);
        ctx.fillStyle = D.alphaColor(P.cyan, 0.25);
        ctx.fill();
        ctx.strokeStyle = P.cyan;
        ctx.lineWidth = 2;
        ctx.stroke();

        // Map local meters -> pixels
        var m2px = limbRS / 0.072;
        var txTrue = sim.uxTrue * m2px;
        var tzTrue = -sim.uzTrue * m2px;
        var txHat = M.clamp(uxNow * m2px, -limbRS * 1.45, limbRS * 1.45);
        var tzHat = M.clamp(-uzNow * m2px, -limbRS * 1.45, limbRS * 1.45);

        // True lever arm (emerald dashed)
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.lineTo(txTrue, tzTrue);
        ctx.strokeStyle = P.emerald;
        ctx.lineWidth = 2.2;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);

        // Estimated lever arm u_hat (cyan when close, coral if collapsed)
        var hatCol = errNow < 1.2 ? P.cyan : (errNow < 2.8 ? P.amber : P.coral);
        D.drawArrow(ctx, 0, 0, txHat, tzHat, hatCol, 2.8, 8);

        // Strap IMU PCB at true skin position (+ poke shock offset)
        var pokeDisp = M.clamp(pokeNow * 0.65, 0, 14);
        D.roundRect(ctx, txTrue - 11 + pokeDisp, tzTrue - 7 - pokeDisp * 0.5, 22, 14, 3);
        ctx.fillStyle = P.panel;
        ctx.fill();
        ctx.strokeStyle = pokeNow > 2.0 ? P.coral : P.emerald;
        ctx.lineWidth = 2;
        ctx.stroke();

        // Poke impact flash ring
        if (pokeNow > 1.5) {
          ctx.beginPath();
          ctx.arc(txTrue + pokeDisp, tzTrue - pokeDisp * 0.5, 16 + pokeNow * 0.6, 0, Math.PI * 2);
          ctx.strokeStyle = D.alphaColor(P.coral, M.clamp(pokeNow / 18.0, 0.2, 0.95));
          ctx.lineWidth = 2.5;
          ctx.stroke();
        }
        ctx.restore();

        // Top badges on cross-section
        D.drawLegend(ctx, lpS.x + 4, lpS.y + 2, [
          { label: 'u_true (7.2 cm)', color: P.emerald, dash: [4, 3] },
          { label: 'u_hat est', color: hatCol }
        ], { maxW: lpS.w - 8, fontSize: 10 });

        if (pokeNow > 1.5) {
          D.drawBadge(ctx, cxS, cyS - limbRS - 22, 'STRAP POKE IMPULSE!', P.coral, 'center');
        }

        // Bottom Cauchy-4 Weight Meter bar
        var meterY = lpS.y + lpS.h - 86;
        D.roundRect(ctx, lpS.x + 2, meterY, lpS.w - 4, 84, 6);
        ctx.fillStyle = 'rgba(8, 13, 25, 0.65)';
        ctx.fill();
        ctx.strokeStyle = P.grid;
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.font = '700 10px ' + FONT_MONO;
        ctx.fillStyle = P.muted;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'top';
        ctx.fillText(useCauchy ? 'CAUCHY-4 WEIGHT w(t)' : 'UNPROTECTED L2 WEIGHT', lpS.x + 12, meterY + 9);

        var wCol = !useCauchy ? P.coral : (wNow < 0.15 ? P.coral : (wNow < 0.70 ? P.amber : P.emerald));
        ctx.fillStyle = wCol;
        ctx.textAlign = 'right';
        ctx.fillText('w = ' + wNow.toFixed(3), lpS.x + lpS.w - 12, meterY + 9);

        // Bar track
        var barX = lpS.x + 12;
        var barY = meterY + 28;
        var barW = lpS.w - 24;
        var barH = 14;
        D.roundRect(ctx, barX, barY, barW, barH, 4);
        ctx.fillStyle = P.grid;
        ctx.fill();
        D.roundRect(ctx, barX, barY, Math.max(4, barW * M.clamp(wNow, 0, 1)), barH, 4);
        ctx.fillStyle = wCol;
        ctx.fill();

        ctx.font = '600 10px ' + FONT_MONO;
        ctx.fillStyle = P.text;
        ctx.textAlign = 'left';
        ctx.fillText('||u_hat - u_true||: ' + errNow.toFixed(2) + ' cm', barX, meterY + 50);
        ctx.fillStyle = P.muted;
        ctx.textAlign = 'right';
        ctx.fillText('resid r: ' + resNow.toFixed(2) + ' m/s^2', barX + barW, meterY + 50);

        ctx.fillStyle = errNow < 0.8 ? P.emerald : (pokeNow > 1.5 && useCauchy ? P.emerald : P.muted);
        ctx.textAlign = 'left';
        var footNote = pokeNow > 1.5
          ? (useCauchy ? 'POKE REJECTED: w -> 0, u_hat held!' : 'POKE ABSORBED: u_hat collapsing!')
          : (errNow < 0.8 ? 'CONVERGED (< 0.8 cm GREEN lock)' : 'Learning 3D lever arm from SVF4..');
        ctx.fillText(fitText(ctx, footNote, barW), barX, meterY + 66);
        ctx.restore();

        // ---- RIGHT PANEL: Convergence Plot + Weight/Residual Plot ----
        D.drawLegend(ctx, rpS.x + 2, rpS.y + 1, [
          { label: '||u_hat - u_true|| (cm)', color: useCauchy ? P.cyan : P.coral },
          { label: '8 mm Conv. Target', color: P.emerald, dash: [4, 3] }
        ], { maxW: rpS.w, fontSize: 10 });

        var topBoxS = { x: rpS.x, y: rpS.y + 22, w: rpS.w, h: Math.floor((rpS.h - 32) * 0.54) };
        var botBoxS = { x: rpS.x, y: topBoxS.y + topBoxS.h + 8, w: rpS.w, h: rpS.h - (topBoxS.h + 30) };

        var maxErrY = 7.5;
        for (var eiS = 0; eiS < sim.errCm.length; eiS++) {
          if (sim.errCm[eiS] > maxErrY - 0.8) maxErrY = Math.ceil(sim.errCm[eiS] + 1.2);
        }
        maxErrY = Math.min(20, maxErrY);

        var axS1 = D.axes(ctx, topBoxS, {
          xMin: 0, xMax: 14, yMin: 0, yMax: maxErrY, xTicks: 7, yTicks: 4,
          yLabel: 'u_hat Err (cm)', fmtX: function (v) { return v.toFixed(0) + 's'; }
        });

        D.plotCurve(ctx, axS1, [0, 14], [0.8, 0.8], { color: P.emerald, width: 1.4, dash: [4, 3] });
        for (var pi = 0; pi < state.pokeTimes.length; pi++) {
          D.drawMarkerV(ctx, axS1, state.pokeTimes[pi], pi === 0 ? 'POKE' : '', P.coral, { yOffset: 24 });
        }
        D.plotCurve(ctx, axS1, sim.ts, sim.errCm, { color: useCauchy ? P.cyan : P.coral, width: 2.3, fillAlpha: 0.12 });
        D.drawPlayhead(ctx, axS1, t, t.toFixed(2) + 's', P.white);

        var axS2 = D.axes(ctx, botBoxS, {
          xMin: 0, xMax: 14, yMin: 0, yMax: 1.15, xTicks: 7, yTicks: 3,
          xLabel: 'Sandbox Time (s) - Click "Trigger Strap Poke" to inject disturbance',
          yLabel: 'Weight w(t)',
          fmtX: function (v) { return v.toFixed(0) + 's'; }
        });
        for (var pi2 = 0; pi2 < state.pokeTimes.length; pi2++) {
          D.drawSpanV(ctx, axS2, state.pokeTimes[pi2], Math.min(14, state.pokeTimes[pi2] + 0.35), '', P.coral, { alpha: 0.18 });
        }
        D.plotCurve(ctx, axS2, sim.ts, sim.weight, { color: useCauchy ? P.emerald : P.coral, width: 2.2, fillAlpha: 0.14 });
        D.drawPlayhead(ctx, axS2, t, '', P.white);

        ctx.save();
        ctx.font = '600 9.5px ' + FONT_MONO;
        ctx.fillStyle = useCauchy ? P.emerald : P.coral;
        ctx.textAlign = 'right';
        ctx.fillText(
          useCauchy ? 'Cauchy-4 drops w -> 0 during pokes' : 'L2 holds w = 1.0 (zero outlier rejection)',
          axS2.plot.x + axS2.plot.w - 6,
          axS2.plot.y + 12
        );
        ctx.restore();
      }
    },
    getDynamicCard: function (state, api) {
      var mode = api.getMode();
      if (mode === 'real') {
        return {
          title: 'Causal 3.0 Hz SVF4 Soft-Tissue Wobble Attenuation (023041 L_SH)',
          subtitle: 'Real Capture [889.0..897.0 s] | FrontEndSignalBus + DspFilters',
          badge: '4.62 Hz -> Filtered',
          accent: P.cyan,
          summary: 'Active stepping excites sharp 4.62 Hz soft-tissue shin wobble peaking at 11.297 m/s^2 (2.250 m/s^2 RMS). Passing both a_k and R_k through the identical 3.0 Hz 4-pole SVF4 cuts peak spikes to 4.800 m/s^2 (1.009 RMS) while keeping K_k phase-locked to aF_k.',
          decision: 'Single-pass FrontEndSignalBus ownership eliminates duplicate SVF4 banks and flushes decaying states < 1e-20 (FTZ) to avoid 7.3x x86 subnormal stalls.',
          kv: [
            { k: 'Raw RMS / Peak', v: '2.250 / 11.297 m/s^2' },
            { k: 'SVF4 RMS / Peak', v: '1.009 / 4.800 m/s^2 (-55%)' },
            { k: 'Wobble Residual', v: '2.593 m/s^2 @ 4.62 Hz' },
            { k: 'Phase Skew (aF vs K)', v: '0.00 ms (identical LTI SVF4)' }
          ]
        };
      }

      var useCauchy = Boolean(api.getControl('cauchyGuard'));
      var wobAmp = Number(api.getControl('wobbleAmp')) || 0;
      var t = api.getTime();
      var errNow = state.sim ? M.sampleSeries(state.sim.ts, state.sim.errCm, t) : 0;
      var wNow = state.sim ? M.sampleSeries(state.sim.ts, state.sim.weight, t) : 1;
      return {
        title: useCauchy ? 'OTPE Cauchy-4 Poke Protection ACTIVE' : 'Unprotected L2 Strap Learning (No Outlier Guard)',
        subtitle: 'Interactive Strap Lever Sandbox | Pokes: ' + (state.pokeTimes ? state.pokeTimes.length : 1),
        badge: useCauchy ? 'Cauchy-4' : 'L2 Vulnerable',
        accent: useCauchy ? P.emerald : P.coral,
        summary: 'Continuous 4th-order Cauchy weighting scales d_e by observed ||y_e|| (never ||A_e * u||), rejecting in-place strap pokes cleanly without centimeter threshold cliffs or Cauchy-2 leakage (-11.4 cm).',
        decision: useCauchy
          ? 'Weight w = ' + wNow.toFixed(3) + ' | Current lever error = ' + errNow.toFixed(2) + ' cm (holds steady across pokes at wobble = ' + wobAmp.toFixed(1) + ' m/s^2).'
          : 'Unprotected L2 (w = 1.000): hand pokes inject massive bogus normal-equation leverage, pulling ||u_hat - u_true|| to ' + errNow.toFixed(2) + ' cm!',
        kv: [
          { k: 'Cauchy-4 Law', v: 'w = 1 / (1 + (r / d_e)^4)' },
          { k: 'Residual Scale d_e', v: 'max(0.30, 0.85*L) + 0.25*||y||' },
          { k: 'GREEN Stability', v: '< 8 mm over >= 9.5 s' },
          { k: 'Stage 3B Lesson', v: 'Freeze when GREEN (NO-GO continuous)' }
        ]
      };
    },
    getMetrics: function (state, api) {
      var mode = api.getMode();
      if (mode === 'real') {
        var sig = api.signals && api.signals.wobble_svf4;
        var tCur = 889.0 + M.clamp(api.getTime(), 0, 8.0);
        var rawM = sig ? M.sampleSeries(sig.t_s, sig.raw_horiz_mag, tCur) : 0;
        var svfM = sig ? M.sampleSeries(sig.t_s, sig.svf4_horiz_mag, tCur) : 0;
        return [
          { label: 'Raw L_SH Now', value: rawM.toFixed(2) + ' m/s^2', note: 'Window RMS 2.250 | peak 11.297', color: P.coral },
          { label: 'SVF4 3.0 Hz Now', value: svfM.toFixed(2) + ' m/s^2', note: 'Window RMS 1.009 | peak 4.800', color: P.cyan },
          { label: 'Dominant Wobble', value: '4.62 Hz', note: 'Resid RMS 2.593 m/s^2 stripped', color: P.amber },
          { label: 'FTZ / Phase Lock', value: '1e-20 / 0 ms', note: 'Avoids 7.3x x86 subnormal stall', color: P.emerald }
        ];
      }

      var t = api.getTime();
      var useCauchy = Boolean(api.getControl('cauchyGuard'));
      var errNow = state.sim ? M.sampleSeries(state.sim.ts, state.sim.errCm, t) : 0;
      var wNow = state.sim ? M.sampleSeries(state.sim.ts, state.sim.weight, t) : 1;
      var endErr = state.sim ? state.sim.errCm[state.sim.errCm.length - 1] : 0;
      return [
        { label: 'Lever Err Now', value: errNow.toFixed(2) + ' cm', note: 'Stability gate: < 8 mm / 9.5 s', color: errNow < 0.8 ? P.emerald : (useCauchy ? P.cyan : P.coral) },
        { label: 'Cauchy-4 Weight', value: wNow.toFixed(3), note: useCauchy ? 'Drops ~0.00 on strap pokes' : 'Disabled (L2 w = 1.000)', color: useCauchy ? P.emerald : P.coral },
        { label: 'Final Converged Err', value: endErr.toFixed(2) + ' cm', note: 'After ' + (state.pokeTimes ? state.pokeTimes.length : 1) + ' strap poke(s)', color: endErr < 1.0 ? P.emerald : P.coral },
        { label: 'OTPE Lock Gates', value: '16/22/80 | 40', note: 'Torso spectral | Leg minEig', color: P.violet }
      ];
    }
  });
})();
