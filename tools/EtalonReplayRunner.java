import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import dev.slimevr.config.ArmsResetModes;
import dev.slimevr.config.LegTweaksConfig;
import dev.slimevr.desktop.BuildConfigKt;
import dev.slimevr.tracking.processor.Bone;
import dev.slimevr.tracking.processor.HumanPoseManager;
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets;
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles;
import dev.slimevr.tracking.processor.ik.AnalyticalSmoothSpine;
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator;
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator;
import dev.slimevr.tracking.processor.ik.FirstTimeSetupCalibrator;
import dev.slimevr.tracking.processor.ik.DspFilters;
import dev.slimevr.tracking.processor.ik.FrontEndSignalBus;
import dev.slimevr.tracking.processor.ik.HeadingActuator;
import dev.slimevr.tracking.processor.ik.HmdRecenterGuard;
import dev.slimevr.tracking.processor.ik.IkDefaults;
import dev.slimevr.tracking.processor.ik.IkHeadingConfig;
import dev.slimevr.tracking.processor.ik.IkHeadingManager;
import dev.slimevr.tracking.processor.ik.IkMath;
import dev.slimevr.tracking.processor.ik.LiveSwapMonitor;
import dev.slimevr.tracking.processor.ik.OnlineMountingEstimator;
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator;
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator;
import dev.slimevr.tracking.processor.ik.PostureAndStandingState;
import dev.slimevr.tracking.processor.ik.SeatedLyingDriftEstimator;
import dev.slimevr.tracking.processor.ik.SessionShiftDetector;
import dev.slimevr.tracking.processor.ik.SharedRawPoseRing;
import dev.slimevr.tracking.processor.ik.TrackerAccelPolarityMonitor;
import dev.slimevr.tracking.processor.ik.YawGaugeLedger;
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton;
import dev.slimevr.tracking.trackers.Tracker;
import dev.slimevr.tracking.trackers.TrackerPosition;
import dev.slimevr.tracking.trackers.TrackerResetsHandler;
import dev.slimevr.tracking.trackers.TrackerStatus;
import dev.slimevr.tracking.trackers.udp.MagnetometerStatus;
import dev.slimevr.tracking.trackers.udp.TrackerDataType;
import io.eiren.util.logging.LogManager;
import io.github.axisangles.ktmath.Quaternion;
import io.github.axisangles.ktmath.Vector3;
import kotlin.Unit;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.PrintStream;
import java.io.RandomAccessFile;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.lang.management.ManagementFactory;
import java.lang.management.MemoryPoolMXBean;
import java.lang.management.MemoryType;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.security.CodeSource;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.Callable;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.logging.Level;

/**
 * Headless deterministic replay, SLIMELV2 full-stack SIL telemetry dumper, Pillar D batch
 * calibrator evaluator, and automated etalon scorer running the exact production SlimeVR-Server
 * {@link IkHeadingManager} stack directly from {@code dist/slimevr.jar} at native cadence
 * ({@code stride=1}).
 *
 * <p>SLIMELV2 binary pose dump format (32-byte header + 1,288 bytes/frame little-endian):
 * <ul>
 *   <li>Header (32 B): magic "SLIMELV2" (8 B), ver=2 (i32), recBytes=1288 (i32), nBones=18 (i32),
 *       nImus=9 (i32), layout (i32), stride (i32)</li>
 *   <li>[0..823] SLIMELV1 payload (824 B): t_s (f64), frame_idx (i32), rc (i32),
 *       bones[18][10] (f32: head3, tail3, quat_xyzw4), applied_yaw_deg[9] (f32),
 *       target_yaw_deg[9] (f32), ah_state_code (i32), live_flags (i32), floor_gain (f32),
 *       n_green (i32)</li>
 *   <li>[824..1015] u_hat_live[8][6] (192 B, f32): active edge lever arms</li>
 *   <li>[1016..1051] edge_min_eig[9] (36 B, f32): per-edge minimum Hessian eigenvalues</li>
 *   <li>[1052..1079] online_mount_deg[7] (28 B, f32): OnlineMountingEstimator offsets</li>
 *   <li>[1080..1115] seated_applied_deg[9] (36 B, f32): SeatedLyingDrift applied yaw</li>
 *   <li>[1116..1151] seated_est_dpm[9] (36 B, f32): SeatedLyingDrift drift rate</li>
 *   <li>[1152..1187] hd_weight[9] (36 B, f32): constant 1.0f (K9 retired in alpha/v2; ABI preserved)</li>
 *   <li>[1188..1223] svf_node_info[9] (36 B, f32): AutoHeading SVF node info</li>
 *   <li>[1224..1283] computed_leg_pos[5][3] (60 B, f32): post-LegTweaks HIP/L_KN/R_KN/L_FT/R_FT</li>
 *   <li>[1284..1287] leg_tweaks_blend (4 B, f32): LegTweaks standingBlend</li>
 * </ul>
 */
public final class EtalonReplayRunner {

    private static final String MAGIC_V1 = "SLIMEHR1";
    private static final String MAGIC_V2 = "SLIMEHR2";
    private static final int HEADER_BYTES = 32;
    private static final int RECORD_BYTES_V1 = 776;
    private static final int RECORD_BYTES_V2 = 884;
    private static final int IMU_BYTES_V1 = 48;
    private static final int IMU_BYTES_V2 = 52;
    private static final int HR_FLAG_OPTICAL_OPENVR_BASE = 26;
    private static final String DUMP_MAGIC = "SLIMELV2";
    private static final int DUMP_VERSION = 2;
    private static final int DUMP_HEADER_BYTES = 32;
    private static final int DUMP_RECORD_BYTES = 1288;
    private static final int N_DUMP_BONES = 18;
    private static final int N_IMUS = 9;

    // The runners compile independently. Keep this SLIMEHR1/SLIMEHR2 layout and input guard identical in both.
    private static final class RecordLayout {
        static final RecordLayout V1 = new RecordLayout(false);
        static final RecordLayout V2 = new RecordLayout(true);

        final boolean isV2;
        final int recordBytes;
        final int nativeBase;
        final int nativeStride;
        final int nativeLinVelOff;
        final int nativeAngVelOff;
        final int nativeAgeOff;
        final int imuBase;
        final int imuStride;
        final int imuAgeOff;
        final int imuAccelAgeOff;
        final int prePosOff;
        final int postPosOff;
        final int pipDeltasOff;
        final int seqOff;
        final int droppedOff;

        private RecordLayout(boolean isV2) {
            this.isV2 = isV2;
            this.recordBytes = isV2 ? RECORD_BYTES_V2 : RECORD_BYTES_V1;
            this.nativeBase = 24;
            this.nativeStride = isV2 ? 56 : 32;
            this.nativeLinVelOff = isV2 ? 28 : -1;
            this.nativeAngVelOff = isV2 ? 40 : -1;
            this.nativeAgeOff = isV2 ? 52 : 28;
            this.imuBase = isV2 ? 192 : 120;
            this.imuStride = isV2 ? IMU_BYTES_V2 : IMU_BYTES_V1;
            this.imuAgeOff = 44;
            this.imuAccelAgeOff = isV2 ? 48 : -1;
            this.prePosOff = isV2 ? 660 : 552;
            this.postPosOff = isV2 ? 744 : 636;
            this.pipDeltasOff = isV2 ? 828 : 720;
            this.seqOff = isV2 ? 876 : 768;
            this.droppedOff = isV2 ? 880 : 772;
        }

        int nativeOff(int slot) {
            return nativeBase + slot * nativeStride;
        }

        int imuOff(int slot) {
            return imuBase + slot * imuStride;
        }

        static RecordLayout parseHeader(byte[] hdr) {
            ByteBuffer hbb = ByteBuffer.wrap(hdr).order(ByteOrder.LITTLE_ENDIAN);
            String magic = new String(hdr, 0, 8, StandardCharsets.US_ASCII);
            int ver = hbb.getInt(8);
            int recB = hbb.getInt(12);
            int nNat = hbb.getInt(16);
            int nImu = hbb.getInt(20);
            int nOut = hbb.getInt(24);
            if (nNat == 3 && nImu == 9 && nOut == 7) {
                if (MAGIC_V1.equals(magic) && ver == 1 && recB == RECORD_BYTES_V1) {
                    return V1;
                }
                if (MAGIC_V2.equals(magic) && ver == 2 && recB == RECORD_BYTES_V2) {
                    return V2;
                }
            }
            throw new IllegalArgumentException(String.format(
                "Unsupported header magic=%s ver=%d rec=%d nat=%d imu=%d out=%d",
                magic, ver, recB, nNat, nImu, nOut));
        }

        static RecordLayout readFromFile(Path path) throws IOException {
            byte[] hdr = new byte[HEADER_BYTES];
            try (RandomAccessFile raf = new RandomAccessFile(path.toFile(), "r")) {
                long fileLen = raf.length();
                if (fileLen < HEADER_BYTES) {
                    throw new IllegalArgumentException("Invalid or empty .slimebin: " + path + " (bytes=" + fileLen + ")");
                }
                raf.readFully(hdr);
                RecordLayout layout = parseHeader(hdr);
                if (fileLen < HEADER_BYTES + layout.recordBytes) {
                    throw new IllegalArgumentException("Invalid or empty .slimebin: " + path + " (bytes=" + fileLen + ")");
                }
                return layout;
            }
        }
    }

    // Replace a rejected packet only in the working buffer. Preserve its predecessor's
    // receipt time, never borrowing an adjusted pose across a reset or disconnect.
    private static final class ImuPacketHistory {
        private final RecordLayout layout;
        private final byte[] last;
        private final long[] timeNs = new long[N_IMUS];
        private int valid, reset;

        ImuPacketHistory(RecordLayout layout) {
            this.layout = layout;
            this.last = new byte[N_IMUS * layout.imuStride];
        }

        void accept(ByteBuffer frame, int base) {
            long now = frame.getLong(base);
            int flags = frame.getInt(base + 16), rc = frame.getInt(base + 20);
            if (rc != reset) valid = 0;
            reset = rc;
            int stride = layout.imuStride;
            int imuBase = base + layout.imuBase;
            int ageOff = layout.imuAgeOff;
            int accelAgeOff = layout.imuAccelAgeOff;
            for (int j = 0; j < N_IMUS; j++) {
                int bit = 1 << (15 + j), slot = stride * j, off = imuBase + slot;
                if ((flags & bit) == 0) {
                    valid &= ~bit;
                    continue;
                }
                double x = frame.getFloat(off), y = frame.getFloat(off + 4);
                double z = frame.getFloat(off + 8), w = frame.getFloat(off + 12);
                double n2 = x * x + y * y + z * z + w * w;
                if (n2 >= 0.81 && n2 <= 1.21) {
                    System.arraycopy(frame.array(), off, last, slot, stride);
                    timeNs[j] = now;
                    valid |= bit;
                    continue;
                }
                flags &= ~(1 << (3 + j));
                if ((valid & bit) != 0 && now >= timeNs[j]) {
                    System.arraycopy(last, slot, frame.array(), off, stride);
                    double dtMs = (now - timeNs[j]) * 1e-6;
                    float age = frame.getFloat(off + ageOff);
                    if (Float.isFinite(age) && age > -1f) frame.putFloat(off + ageOff, (float) (age + dtMs));
                    if (accelAgeOff >= 0) {
                        float accelAge = frame.getFloat(off + accelAgeOff);
                        if (Float.isFinite(accelAge) && accelAge > -1f) {
                            frame.putFloat(off + accelAgeOff, (float) (accelAge + dtMs));
                        }
                    }
                } else {
                    flags &= ~bit;
                    Arrays.fill(frame.array(), off, off + stride, (byte) 0);
                    frame.putFloat(off + 12, 1f);
                    frame.putFloat(off + 28, 1f);
                    frame.putFloat(off + ageOff, -1f);
                    if (accelAgeOff >= 0) frame.putFloat(off + accelAgeOff, -1f);
                }
                frame.putInt(base + 16, flags);
            }
        }
    }

    private static final int N_MOUNT_SLOTS = 7;
    private static final int TOTAL_EDGE_SLOTS = 9;
    private static final int EDGE_HIP_CHEST_DIRECT = 8;
    private static final int SPINE_OUT_DIM = 12;
    private static final int HR_FLAG_PAUSE_TRACKING = 1 << 25;
    private static final double RAD_TO_DEG = 180.0 / Math.PI;

    private static final String[] IMU_NAMES = {
        "HIP", "WAIST", "CHEST",
        "LEFT_UPPER_LEG", "RIGHT_UPPER_LEG",
        "LEFT_LOWER_LEG", "RIGHT_LOWER_LEG",
        "LEFT_UPPER_ARM", "RIGHT_UPPER_ARM"
    };
    private static final String[] TRACE_SLOT_NAMES = {
        "hip", "waist", "chest", "l_th", "r_th", "l_sh", "r_sh", "l_ua", "r_ua"
    };

    private static final int[] SLOTS_9T = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    private static final int[] SLOTS_6T = {0, 2, 3, 4, 5, 6};
    private static final int[] ABSENT_6T_ARMS = {7, 8};

    private static int resolveReplayThreads() {
        String raw = System.getProperty("replay.threads");
        if (raw == null || raw.isBlank()) {
            return 1;
        }
        try {
            int n = Integer.parseInt(raw.trim());
            if (n < 1) return 1;
            return Math.min(n, 3);
        } catch (NumberFormatException ignored) {
            return 1;
        }
    }

    private static boolean resolveParallelFlag(String propName, boolean defaultVal) {
        String raw = System.getProperty(propName);
        if (raw == null || raw.isBlank()) {
            return defaultVal;
        }
        return Boolean.parseBoolean(raw.trim());
    }

    private static final double[] TRUE_R3_072652 = {
        -6.6, -3.4, -12.1, 10.0, -18.7, -21.1, 2.7, -30.0, 15.5
    };

    // Cached MethodHandles & VarHandles for Kotlin @JvmInline value-class flattened methods & internal fields
    private static final MethodHandle MH_TRACKER_SET_POS;
    private static final MethodHandle MH_TRACKER_SET_ROT;
    private static final MethodHandle MH_TRACKER_SET_ACC;
    private static final VarHandle VH_TRACKER_LAST_TICK;
    private static final VarHandle VH_TRACKER_LAST_ACCEL_TICK;
    private static final VarHandle VH_TRACKER_LAST_ACCEL_WALL_TICK;
    private static final MethodHandle MH_SKEL_UPDATE_TRANSFORMS;
    private static final MethodHandle MH_SKEL_UPDATE_COMPUTED_TRACKERS;
    private static final MethodHandle MH_RESETS_SET_MOUNTING;
    private static final MethodHandle MH_RESETS_RESET_FULL;

    static {
        try {
            MethodHandles.Lookup pub = MethodHandles.publicLookup();
            MethodHandles.Lookup privTracker = MethodHandles.privateLookupIn(Tracker.class, MethodHandles.lookup());
            MH_TRACKER_SET_POS = pub.unreflect(findByPrefix(Tracker.class, "setPosition-"));
            MH_TRACKER_SET_ROT = pub.unreflect(findByPrefix(Tracker.class, "setRotation-"));
            MH_TRACKER_SET_ACC = pub.unreflect(findByPrefix(Tracker.class, "setAcceleration-"));
            VH_TRACKER_LAST_TICK = privTracker.findVarHandle(Tracker.class, "lastDataTickNs", long.class);
            VH_TRACKER_LAST_ACCEL_TICK = privTracker.findVarHandle(Tracker.class, "lastAccelTickNs", long.class);
            VH_TRACKER_LAST_ACCEL_WALL_TICK = privTracker.findVarHandle(Tracker.class, "lastAccelTickWallNs", long.class);

            Method updTrans = HumanSkeleton.class.getDeclaredMethod("updateTransforms");
            updTrans.setAccessible(true);
            MH_SKEL_UPDATE_TRANSFORMS = MethodHandles.lookup().unreflect(updTrans);

            Method updComp = HumanSkeleton.class.getDeclaredMethod("updateComputedTrackers");
            updComp.setAccessible(true);
            MH_SKEL_UPDATE_COMPUTED_TRACKERS = MethodHandles.lookup().unreflect(updComp);

            MH_RESETS_SET_MOUNTING = pub.unreflect(findByPrefix(TrackerResetsHandler.class, "setMountingOrientation-"));
            MH_RESETS_RESET_FULL = pub.unreflect(findByPrefix(TrackerResetsHandler.class, "resetFull-"));
        } catch (Throwable t) {
            throw new ExceptionInInitializerError(t);
        }
    }

    private static Method findByPrefix(Class<?> cls, String prefix) {
        for (Method m : cls.getMethods()) {
            if (m.getName().startsWith(prefix) && !m.getName().endsWith("$default")) {
                return m;
            }
        }
        throw new IllegalStateException("Method not found with prefix '" + prefix + "' on " + cls.getName());
    }

    /**
     * Single-slot BG job on the actual estimator used by pose fusion. The owner
     * can finish the current pose tick while the BG thread solves; it cannot
     * feed a later sensor or reset until the completed-solve barrier. The
     * estimator still delays publication until its normal recorded source time.
     * No queue allocation, copied estimator, future frames, or held-yaw guesses.
     */
    private static final class CausalBgWorker implements Runnable {
        private final BackgroundReferenceEstimator estimator;
        private final double delay;
        private final Thread thread;
        private long dispatchNs;
        private volatile boolean busy;
        private boolean stopped;
        private volatile Throwable failure;

        CausalBgWorker(BackgroundReferenceEstimator estimator, double delay) {
            this.estimator = estimator;
            this.delay = delay;
            thread = new Thread(this, "replay-causal-bgref");
            thread.setDaemon(true);
            thread.start();
        }

        synchronized void dispatch(long atNs) {
            if (busy) throw new IllegalStateException("overlapping background replay dispatch");
            dispatchNs = atNs;
            busy = true;
            notifyAll();
        }

        void await() throws Throwable {
            if (busy) {
                synchronized (this) { while (busy) wait(); }
            }
            if (failure != null) throw failure;
        }

        void close() throws InterruptedException {
            synchronized (this) {
                stopped = true;
                notifyAll();
            }
            thread.join();
        }

        @Override public void run() {
            try {
                while (true) {
                    long ns;
                    synchronized (this) {
                        while (!busy && !stopped) wait();
                        if (!busy) return;
                        ns = dispatchNs;
                    }
                    estimator.solveWindowSyncForReplay(ns, delay);
                    synchronized (this) { busy = false; notifyAll(); }
                }
            } catch (Throwable ex) {
                synchronized (this) { failure = ex; busy = false; notifyAll(); }
            }
        }
    }

    private static double parseDoubleProp(String key, double defaultVal) {
        String raw = System.getProperty(key);
        if (raw == null || raw.isBlank()) return defaultVal;
        try {
            double v = Double.parseDouble(raw.trim());
            return Double.isFinite(v) ? v : defaultVal;
        } catch (NumberFormatException e) {
            return defaultVal;
        }
    }

    // -------------------------------------------------------------------------
    // Data Models
    // -------------------------------------------------------------------------

    static final class ResetRecord {
        long nanoTime;
        long wallMs;
        int resetCounter;
        String type;
        String source;
    }

    static final class RcTransition {
        int frameIdx;
        double tS;
        int rcOld;
        int rcNew;
        String type = "yaw";
        String source = "unknown";
        float[] preAdjQ = new float[N_IMUS * 4]; // xyzw
        float[] postAdjQ = new float[N_IMUS * 4];
        double[] trueFixDeg = new double[N_IMUS];
        boolean hasTrueFix;
    }

    static final class PreScanResult {
        RecordLayout layout;
        int nTotal;
        long t0Ns;
        long tLastNs;
        double durationS;
        boolean anyLHandConn;
        boolean anyRHandConn;
        boolean hasPauseFrames;
        Map<Integer, double[]> segPsi = new HashMap<>();
        Map<Integer, boolean[]> segPsiValid = new HashMap<>();
        List<RcTransition> transitions = new ArrayList<>();
    }

    static final class EventRow {
        String eventId;
        String recording;
        double startS;
        double endS;
        String category;
        String expectedBehavior;
        String passMetric;
        String passThreshold;
        String sourceNote;
    }

    static final class Anomaly {
        String type;
        double tStartS;
        double tEndS;
        int slot;
        double value;
        String detail;

        Anomaly(String type, double tStartS, double tEndS, int slot, double value, String detail) {
            this.type = type;
            this.tStartS = tStartS;
            this.tEndS = tEndS;
            this.slot = slot;
            this.value = value;
            this.detail = detail;
        }

        Map<String, Object> toMap() {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("type", type);
            m.put("t_start_s", round3(tStartS));
            m.put("t_end_s", round3(tEndS));
            m.put("slot", slot >= 0 ? IMU_NAMES[slot] : "ALL");
            m.put("value", round3(value));
            m.put("detail", detail);
            return m;
        }
    }

    static final class RecenterLogEntry {
        int frameIdx;
        double tS;
        double deltaYawDeg;
        double totalShiftDeg;
    }

    static final class SlipEventEntry {
        double tS;
        String edgeName;
        int edgeIdx;
    }

    static final class AutomountOutcomeInfo {
        String eventId;
        double startS;
        double endS;
        boolean valid;
        boolean standLocked;
        int appliedCount;
        int totalConnected;
        int walkFwdSamples;
        double[] phiRad;
        double[] peakTiltDeg;
        double[] planarity;
        boolean[] confident;
        List<String> skippedParts;
        double mountMaeActiveDeg = Double.NaN;
        double[] perImuMountErrDeg;
        boolean bow25Tested;
        int bow25SupportedCount;
        double bow25MaeDeg = Double.NaN;
    }

    static final class EventTracker {
        final EventRow row;
        final int[] activeSlots;
        boolean started;
        boolean finished;

        double[] startApp = new double[N_IMUS];
        double[] startTgt = new double[N_IMUS];
        String startState = "WARMING";

        boolean enteredHold;
        boolean inHoldNow;
        double holdEntryT = Double.NaN;
        double[] holdEntryApp = new double[N_IMUS];
        double maxPostHoldExcursionDeg;
        double maxHoldTargetDiffDeg;
        double maxOnsetToHoldExcursionDeg;

        double maxAppDeltaDeg;
        double maxTgtDeltaDeg;
        double maxAbsTgtDeg;
        double maxQuietRShinTgtDeg;
        double maxTgtJumpCycleDeg;
        double maxHeadTurnChestDeltaDeg;
        double[] prevCycleTgt = new double[N_IMUS];
        boolean hasPrevCycle;

        int nStaleFrames;
        double maxStaleSlewDeg;
        long staleSvfUpdateIncrements;

        double[] onsetTgt = new double[N_IMUS];
        boolean hasOnsetTgt;
        double wakeDtS = Double.NaN;

        double minUprightFrac = 1.0;
        double sumUprightFrac;
        int nUprightCycles;
        double spike51MinOri0Deg = 0.0;
        boolean hasSpike51Sample;

        double maxBoneStretchMm;
        int nanCount;
        double maxSpineDeltaDeg;
        double minFloorGain = 1.0;
        double maxFloorGain = 0.0;
        int nSlipTriggers;
        int nRecenterTriggers;
        boolean calChLockedByEnd;
        double calChYawAtEnd;
        double endUChY = Double.NaN;
        double endULthY = Double.NaN;
        double endURthY = Double.NaN;
        double endLShApp = Double.NaN;
        double endLThApp = Double.NaN;

        double svfChSum;
        double svfChSqSum;
        int svfChCount;

        double[] endApp = new double[N_IMUS];
        double[] endTgt = new double[N_IMUS];
        int endNGreen;
        double[] endUHat = new double[OnlineTrackerPositionEstimator.NUM_EDGES * 6];
        double maxStrapDiffVsSeg0Cm = Double.NaN;
        double maxEivShrinkCm = Double.NaN;

        ResetEval matchedReset;
        AutomountOutcomeInfo automountInfo;

        EventTracker(EventRow row, int[] activeSlots) {
            this.row = row;
            this.activeSlots = activeSlots;
        }
    }

    static final class ResetEval {
        int frameIdx;
        double tS;
        int rcOld;
        int rcNew;
        String type;
        String source;
        String preState;
        double[] preApp = new double[N_IMUS];
        double[] preTgt = new double[N_IMUS];
        double[] preTrueFix = new double[N_IMUS];
        boolean hasTrueFix;
        double zeroMaeActiveDeg = Double.NaN;
        double appMaeActiveDeg = Double.NaN;
        double deltaMaeActiveDeg = Double.NaN;
        double zeroMae7ActiveDeg = Double.NaN;
        double appMae7ActiveDeg = Double.NaN;
        int nHarmedSlots;
        double postAppMaxDeg;
        double postTgtMaxDeg;
        double uprightWalkDurationS;
    }

    private static final class TraceConfig {
        final double startS, endS, hz, minStepS;
        final Path outPath;
        TraceConfig(double startS, double endS, double hz, Path outPath) {
            this.startS = startS;
            this.endS = endS;
            this.hz = hz;
            this.minStepS = 1.0 / hz;
            this.outPath = outPath;
        }
    }

    // -------------------------------------------------------------------------
    // Main Entry Point
    // -------------------------------------------------------------------------

    public static void main(String[] args) throws Throwable {
        Locale.setDefault(Locale.US);
        PrintStream origOut = System.out;
        PrintStream origErr = System.err;
        if (LogManager.global != null) {
            LogManager.global.setLevel(Level.WARNING);
        }
        System.setOut(origOut);
        System.setErr(origErr);

        Path slimebinPath = null;
        Path eventsPath = null;
        Path outPath = null;
        Path dumpPosePath = null;
        Path dumpStatusPath = null;
        Path calibEvalDir = null;
        Path calibWindowsPath = null;
        String traceWindowRaw = null;
        double traceHz = 10.0;
        Path traceOutPath = null;
        boolean heapBallastCheck = false;
        boolean heapBallastChild = false;
        boolean noLegTweaks = false;
        boolean warmStart = false;
        boolean calibratedMountingMode = false;
        boolean sharkOff = false;
        boolean ignoreYawResets = false;
        List<int[]> autoMountWindows = new ArrayList<>();
        int stride = 1;
        int layout = 9;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--slimebin" -> slimebinPath = Paths.get(args[++i]);
                case "--events" -> eventsPath = Paths.get(args[++i]);
                case "--out" -> outPath = Paths.get(args[++i]);
                case "--dump-live-pose", "--dump-live-pose-v2" -> dumpPosePath = Paths.get(args[++i]);
                case "--dump-status-json" -> dumpStatusPath = Paths.get(args[++i]);
                case "--trace-window" -> traceWindowRaw = args[++i];
                case "--trace-hz" -> traceHz = Double.parseDouble(args[++i]);
                case "--trace-out" -> traceOutPath = Paths.get(args[++i]);
                case "--calib-eval" -> calibEvalDir = Paths.get(args[++i]);
                case "--calib-windows" -> calibWindowsPath = Paths.get(args[++i]);
                case "--heap-ballast-check" -> heapBallastCheck = true;
                case "--heap-ballast-child" -> heapBallastChild = true;
                case "--no-leg-tweaks" -> noLegTweaks = true;
                case "--warm-start" -> warmStart = true;
                case "--pose-disagreement-guard" -> { /* K9 retired in alpha/v2; no-op for CLI compat */ }
                case "--calibrated-mounting-mode" -> calibratedMountingMode = true;
                case "--shark-off" -> sharkOff = true;
                case "--ignore-yaw-resets" -> ignoreYawResets = true;
                case "--auto-mount-window" -> {
                    int start = Integer.parseInt(args[++i]);
                    int end = Integer.parseInt(args[++i]);
                    if (start < 0 || end <= start || (!autoMountWindows.isEmpty()
                        && autoMountWindows.get(autoMountWindows.size() - 1)[1] > start)) {
                        throw new IllegalArgumentException("Expected sorted disjoint Auto-Mount frame intervals");
                    }
                    autoMountWindows.add(new int[]{start, end});
                }
                case "--stride" -> stride = Integer.parseInt(args[++i]);
                case "--layout" -> layout = Integer.parseInt(args[++i]);
                default -> throw new IllegalArgumentException("Unknown argument: " + args[i]);
            }
        }
        if (heapBallastChild) {
            runHeapBallastChild();
            return;
        }
        if (calibWindowsPath != null) {
            if (outPath == null) {
                System.err.println("Usage: EtalonReplayRunner --calib-windows <manifest.json> --out <out.json>");
                System.exit(2);
            }
            Map<String, Object> winReport = runCalibWindows(calibWindowsPath);
            if (outPath.getParent() != null) {
                Files.createDirectories(outPath.getParent());
            }
            ObjectMapper winMapper = new ObjectMapper().configure(SerializationFeature.INDENT_OUTPUT, false);
            byte[] winBytes = winMapper.writeValueAsBytes(winReport);
            Files.write(outPath, winBytes);
            System.out.printf(
                "[EtalonReplayRunner] CalibWindows: windows=%s solved=%s workers=%s wall=%.2fs out=%s (%d B)%n",
                winReport.get("n_windows"),
                winReport.get("n_solved"),
                winReport.get("workers"),
                ((Number) winReport.get("elapsed_s")).doubleValue(),
                outPath,
                winBytes.length
            );
            return;
        }
        if (calibEvalDir != null) {
            if (outPath == null) {
                System.err.println("Usage: EtalonReplayRunner --calib-eval <sessions_dir> --out <calib.json> [--heap-ballast-check]");
                System.exit(2);
            }
            Map<String, Object> calibReport = runCalibEval(calibEvalDir, heapBallastCheck);
            if (outPath.getParent() != null) {
                Files.createDirectories(outPath.getParent());
            }
            ObjectMapper calibMapper = new ObjectMapper().configure(SerializationFeature.INDENT_OUTPUT, false);
            byte[] calibBytes = calibMapper.writeValueAsBytes(calibReport);
            Files.write(outPath, calibBytes);
            System.out.printf(
                "[EtalonReplayRunner] CalibEval: slices=%s synth=%s heap128=%s out=%s (%d B)%n",
                calibReport.get("n_real_slices_ok"),
                calibReport.get("n_synth_statures"),
                calibReport.get("heap_ballast_pass"),
                outPath,
                calibBytes.length
            );
            return;
        }
        if (heapBallastCheck && slimebinPath == null) {
            Map<String, Object> res = runHeapBallastParent();
            System.out.println(new ObjectMapper().writeValueAsString(res));
            if (!Boolean.TRUE.equals(res.get("pass"))) {
                System.exit(1);
            }
            return;
        }
        TraceConfig traceCfg = (traceWindowRaw != null)
            ? parseTraceConfig(traceWindowRaw, traceHz, traceOutPath, dumpPosePath, outPath)
            : null;
        if (slimebinPath == null || (traceCfg == null && dumpPosePath == null && (eventsPath == null || outPath == null))) {
            System.err.println(
                "Usage: EtalonReplayRunner --slimebin <path> --events <events.csv> --out <out.json> "
                + "[--dump-live-pose <out.bin>] [--dump-status-json <out.json>] "
                + "[--trace-window <t0:t1> [--trace-hz 10.0] [--trace-out <out.csv>]] "
                + "[--stride 1] [--layout 9|6] [--no-leg-tweaks] [--warm-start] [--shark-off] [--ignore-yaw-resets] [--auto-mount-window startFrame endFrameExclusive] "
                + "| --calib-eval <sessions_dir> --out <calib.json> [--heap-ballast-check] "
                + "| --calib-windows <manifest.json> --out <out.json>"
            );
            System.exit(2);
        }
        if (stride != 1 && !autoMountWindows.isEmpty()) {
            throw new IllegalArgumentException("Auto-Mount replay requires stride 1");
        }
        if (stride < 1) {
            throw new IllegalArgumentException("--stride must be >= 1, got " + stride);
        }
        if (layout != 9 && layout != 6) {
            throw new IllegalArgumentException("--layout must be 9 or 6, got " + layout);
        }
        if (dumpPosePath != null && dumpStatusPath == null) {
            dumpStatusPath = Paths.get(dumpPosePath.toString() + ".status.json");
        }

        long tWallStart = System.nanoTime();
        ObjectMapper mapper = new ObjectMapper();
        String recName = slimebinPath.getFileName().toString();

        JsonNode metaNode = loadCompanionMeta(slimebinPath, mapper);
        Map<Integer, ResetRecord> resetMap = loadResetsJsonl(slimebinPath, mapper);
        Map<Integer, List<String>> resetEventLists = loadResetEventLists(slimebinPath, mapper);
        List<EventRow> matchingEvents = (eventsPath != null)
            ? loadEventsCsv(eventsPath, recName)
            : Collections.emptyList();

        PreScanResult pre = prescanSlimebin(slimebinPath, resetMap);

        Map<String, Object> report = runReplay(
            slimebinPath, recName, metaNode, resetMap, resetEventLists, matchingEvents, pre,
            stride, layout, tWallStart, dumpPosePath, dumpStatusPath, !noLegTweaks, warmStart, traceCfg,
            calibratedMountingMode, sharkOff, ignoreYawResets, autoMountWindows
        );

        if (outPath != null) {
            if (outPath.getParent() != null) {
                Files.createDirectories(outPath.getParent());
            }
            mapper.configure(SerializationFeature.INDENT_OUTPUT, false);
            byte[] jsonBytes = mapper.writeValueAsBytes(report);
            Files.write(outPath, jsonBytes);

            @SuppressWarnings("unchecked")
            Map<String, Object> summary = (Map<String, Object>) report.get("summary");
            System.out.printf(
                "[EtalonReplayRunner] %s (layout=%dT, stride=%d): %d frames in %.2f s (%.0f fps) | ver=%s | events=%s (PASS=%s WARN=%s FAIL=%s) | anomalies=%s | out=%s (%d B)%n",
                recName, layout, stride,
                report.get("n_frames_replayed"),
                report.get("elapsed_s"),
                report.get("fps"),
                report.get("server_version"),
                summary.get("n_events"), summary.get("n_pass"), summary.get("n_warn"), summary.get("n_fail"),
                summary.get("n_anomalies"),
                outPath, jsonBytes.length
            );
        } else if (dumpPosePath != null) {
            System.out.printf(
                "[EtalonReplayRunner] %s (layout=%dT, stride=%d): %d frames in %.2f s (%.0f fps) | ver=%s | dump=%s%n",
                recName, layout, stride,
                report.get("n_frames_replayed"),
                report.get("elapsed_s"),
                report.get("fps"),
                report.get("server_version"),
                dumpPosePath
            );
        } else if (traceCfg != null) {
            System.out.printf(
                "[EtalonReplayRunner] %s (layout=%dT, stride=%d): %d frames in %.2f s (%.0f fps) | ver=%s | trace=%.2f:%.2f@%.1fHz -> %s%n",
                recName, layout, stride,
                report.get("n_frames_replayed"),
                report.get("elapsed_s"),
                report.get("fps"),
                report.get("server_version"),
                traceCfg.startS, traceCfg.endS, traceCfg.hz, traceCfg.outPath
            );
        }
    }

    // -------------------------------------------------------------------------
    // Companion Parsers (.meta.json, _resets.jsonl, events.csv)
    // -------------------------------------------------------------------------

    private static JsonNode loadCompanionMeta(Path slimebinPath, ObjectMapper mapper) throws IOException {
        String fname = slimebinPath.getFileName().toString();
        String stem = fname.endsWith(".slimebin") ? fname.substring(0, fname.length() - 9) : fname;
        Path metaPath = slimebinPath.resolveSibling(stem + ".meta.json");
        if (Files.exists(metaPath)) {
            return mapper.readTree(metaPath.toFile());
        }
        return null;
    }

    private static Map<Integer, ResetRecord> loadResetsJsonl(Path slimebinPath, ObjectMapper mapper) throws IOException {
        Map<Integer, ResetRecord> map = new HashMap<>();
        String fname = slimebinPath.getFileName().toString();
        String stem = fname.endsWith(".slimebin") ? fname.substring(0, fname.length() - 9) : fname;
        Path resetsPath = slimebinPath.resolveSibling(stem + "_resets.jsonl");
        if (!Files.exists(resetsPath)) {
            return map;
        }
        for (String line : Files.readAllLines(resetsPath, StandardCharsets.UTF_8)) {
            String tr = line.trim();
            if (tr.isEmpty()) continue;
            JsonNode n = mapper.readTree(tr);
            ResetRecord r = new ResetRecord();
            r.nanoTime = n.path("nanoTime").asLong(0L);
            r.wallMs = n.path("wallMs").asLong(0L);
            r.resetCounter = n.path("resetCounter").asInt(-1);
            r.type = n.path("type").asText("yaw");
            r.source = n.path("source").asText("");
            if (r.resetCounter >= 0) {
                map.put(r.resetCounter, r);
            }
        }
        return map;
    }

    private static Map<Integer, List<String>> loadResetEventLists(Path slimebinPath, ObjectMapper mapper) throws IOException {
        String fname = slimebinPath.getFileName().toString();
        String stem = fname.endsWith(".slimebin") ? fname.substring(0, fname.length() - 9) : fname;
        Path resetsPath = slimebinPath.resolveSibling(stem + "_resets.jsonl");
        if (!Files.exists(resetsPath)) {
            return null;
        }
        Map<Integer, List<String>> map = new HashMap<>();
        for (String line : Files.readAllLines(resetsPath, StandardCharsets.UTF_8)) {
            String tr = line.trim();
            if (tr.isEmpty()) continue;
            JsonNode n = mapper.readTree(tr);
            if (n.has("resetCounter") && n.get("resetCounter").isIntegralNumber()) {
                int rcKey = n.get("resetCounter").asInt();
                String typeVal = (n.has("type") && !n.get("type").isNull()) ? n.get("type").asText() : null;
                map.computeIfAbsent(rcKey, k -> new ArrayList<>()).add(typeVal);
            }
        }
        return map;
    }

    private static boolean isYawOnlyTransition(Map<Integer, List<String>> resetEventLists, int prevRc, int newRc) {
        if (newRc <= prevRc) return false;
        if (resetEventLists == null) return true;
        for (int k = prevRc + 1; k <= newRc; k++) {
            List<String> evs = resetEventLists.get(k);
            if (evs == null || evs.isEmpty()) return false;
            for (String t : evs) {
                if (t == null || !"yaw".equalsIgnoreCase(t)) return false;
            }
        }
        return true;
    }

    private static double wrapRad(double r) {
        if (!Double.isFinite(r)) return 0.0;
        double x = (r + Math.PI) % (2.0 * Math.PI);
        if (x < 0.0) x += 2.0 * Math.PI;
        return x - Math.PI;
    }

    private static double computeIgnoredYawStepRad(
        double prevRx, double prevRy, double prevRz, double prevRw,
        double prevAx, double prevAy, double prevAz, double prevAw,
        double curRx, double curRy, double curRz, double curRw,
        double curAx, double curAy, double curAz, double curAw,
        double psiPrevRad
    ) {
        // 1. dqRaw = qRawCur * conj(qRawPrev)
        double dqx = curRw * (-prevRx) + curRx * prevRw + curRy * (-prevRz) - curRz * (-prevRy);
        double dqy = curRw * (-prevRy) - curRx * (-prevRz) + curRy * prevRw + curRz * (-prevRx);
        double dqz = curRw * (-prevRz) + curRx * (-prevRy) - curRy * (-prevRx) + curRz * prevRw;
        double dqw = curRw * prevRw - curRx * (-prevRx) - curRy * (-prevRy) - curRz * (-prevRz);

        // 2. Rotate dqRaw into prev adjusted world frame: Ry(psiPrev) * dqRaw * Ry(-psiPrev)
        double cp = Math.cos(psiPrevRad);
        double sp = Math.sin(psiPrevRad);
        double ex = cp * dqx + sp * dqz;
        double ey = dqy;
        double ez = -sp * dqx + cp * dqz;
        double ew = dqw;

        // 3. qAdjExp = dqAdjExp * prevAdj
        double qex = ew * prevAx + ex * prevAw + ey * prevAz - ez * prevAy;
        double qey = ew * prevAy - ex * prevAz + ey * prevAw + ez * prevAx;
        double qez = ew * prevAz + ex * prevAy - ey * prevAx + ez * prevAw;
        double qew = ew * prevAw - ex * prevAx - ey * prevAy - ez * prevAz;

        // 4. dL = qAdjExp * conj(qAdjCur) -> pure-Y left yaw undo angle
        double ly = qew * (-curAy) - qex * (-curAz) + qey * curAw + qez * (-curAx);
        double lw = qew * curAw - qex * (-curAx) - qey * (-curAy) - qez * (-curAz);
        if (ly * ly + lw * lw < 1e-12) return 0.0;
        if (lw < 0.0) {
            ly = -ly;
            lw = -lw;
        }
        return wrapRad(2.0 * Math.atan2(ly, lw));
    }

    private static List<EventRow> loadEventsCsv(Path eventsPath, String recName) throws IOException {
        List<EventRow> list = new ArrayList<>();
        try (BufferedReader br = Files.newBufferedReader(eventsPath, StandardCharsets.UTF_8)) {
            String header = br.readLine();
            if (header == null) return list;
            String line;
            while ((line = br.readLine()) != null) {
                if (line.trim().isEmpty()) continue;
                List<String> cols = parseCsvLine(line);
                if (cols.size() < 9) continue;
                if (!cols.get(1).equals(recName)) continue;
                EventRow r = new EventRow();
                r.eventId = cols.get(0);
                r.recording = cols.get(1);
                r.startS = Double.parseDouble(cols.get(2));
                r.endS = Double.parseDouble(cols.get(3));
                r.category = cols.get(4);
                r.expectedBehavior = cols.get(5);
                r.passMetric = cols.get(6);
                r.passThreshold = cols.get(7);
                r.sourceNote = cols.get(8);
                list.add(r);
            }
        }
        return list;
    }

    private static List<String> parseCsvLine(String line) {
        List<String> out = new ArrayList<>(9);
        StringBuilder sb = new StringBuilder();
        boolean inQuotes = false;
        for (int i = 0; i < line.length(); i++) {
            char c = line.charAt(i);
            if (inQuotes) {
                if (c == '"') {
                    if (i + 1 < line.length() && line.charAt(i + 1) == '"') {
                        sb.append('"');
                        i++;
                    } else {
                        inQuotes = false;
                    }
                } else {
                    sb.append(c);
                }
            } else {
                if (c == '"') {
                    inQuotes = true;
                } else if (c == ',') {
                    out.add(sb.toString());
                    sb.setLength(0);
                } else {
                    sb.append(c);
                }
            }
        }
        out.add(sb.toString());
        return out;
    }

    private static boolean isHandConnectedInMeta(JsonNode metaNode, String role, int slot) {
        if (metaNode == null) return false;
        JsonNode natDevs = metaNode.get("nativeDevices");
        if (natDevs == null || !natDevs.isArray()) return false;
        for (JsonNode dev : natDevs) {
            if (role.equals(dev.path("role").asText("")) || dev.path("slot").asInt(-1) == slot) {
                return dev.path("connected").asBoolean(false);
            }
        }
        return false;
    }

    private static Map<SkeletonConfigOffsets, Float> buildOffsetsMap(JsonNode metaNode) {
        Map<SkeletonConfigOffsets, Float> map = new LinkedHashMap<>();
        JsonNode bo = (metaNode != null) ? metaNode.get("boneOffsets") : null;
        for (SkeletonConfigOffsets off : SkeletonConfigOffsets.values) {
            float val = off.defaultValue;
            if (bo != null && bo.has(off.configKey)) {
                val = (float) bo.get(off.configKey).asDouble(off.defaultValue);
            }
            map.put(off, val);
        }
        return map;
    }

    // -------------------------------------------------------------------------
    // Pass 1: Streaming Binary Pre-Scan (O(1) RAM)
    // -------------------------------------------------------------------------

    private static PreScanResult prescanSlimebin(Path path, Map<Integer, ResetRecord> resetMap) throws IOException {
        PreScanResult res = new PreScanResult();
        File file = path.toFile();
        long fileLen = file.length();
        if (fileLen < HEADER_BYTES) {
            throw new IllegalArgumentException("Invalid or empty .slimebin: " + path + " (bytes=" + fileLen + ")");
        }

        final int chunkFrames = 4096;
        byte[] hdr = new byte[HEADER_BYTES];

        final int lag = 3;
        final int lagBuf = lag + 1;
        double[][][] rRawLag = new double[lagBuf][N_IMUS][9];
        double[][][] rAdjLag = new double[lagBuf][N_IMUS][9];
        double[] cNum = new double[N_IMUS];
        double[] sNum = new double[N_IMUS];
        int segFrameCnt = 0;
        int curRc = Integer.MIN_VALUE;
        int prevRc = Integer.MIN_VALUE;
        float[] prevAdjQ = new float[N_IMUS * 4];
        float[] prev2AdjQ = new float[N_IMUS * 4];
        int framesInSeg = 0;

        RcTransition pendingTrans = null;
        int pendingCountdown = 0;

        try (BufferedInputStream bis = new BufferedInputStream(new FileInputStream(file), 1 << 20)) {
            int rHdr = readFully(bis, hdr, 0, HEADER_BYTES);
            if (rHdr != HEADER_BYTES) throw new IOException("Short header");
            RecordLayout hrLayout = RecordLayout.parseHeader(hdr);
            int recBytes = hrLayout.recordBytes;
            if (fileLen < HEADER_BYTES + recBytes) {
                throw new IllegalArgumentException("Invalid or empty .slimebin: " + path + " (bytes=" + fileLen + ")");
            }
            res.layout = hrLayout;
            byte[] chunk = new byte[chunkFrames * recBytes];

            long payloadBytes = fileLen - HEADER_BYTES;
            int nTotal = (int) (payloadBytes / recBytes);
            res.nTotal = nTotal;

            int lHandPosOff = hrLayout.nativeOff(1);
            int rHandPosOff = hrLayout.nativeOff(2);
            ImuPacketHistory packets = new ImuPacketHistory(hrLayout);
            int fIdx = 0;
            float[] curAdjQ = new float[N_IMUS * 4];

            while (fIdx < nTotal) {
                int batch = Math.min(chunkFrames, nTotal - fIdx);
                int toRead = batch * recBytes;
                int got = readFully(bis, chunk, 0, toRead);
                if (got != toRead) throw new IOException("Unexpected EOF at frame " + fIdx);
                ByteBuffer bb = ByteBuffer.wrap(chunk, 0, toRead).order(ByteOrder.LITTLE_ENDIAN);

                for (int b = 0; b < batch; b++, fIdx++) {
                    int base = b * recBytes;
                    packets.accept(bb, base);
                    long nano = bb.getLong(base);
                    if (fIdx == 0) res.t0Ns = nano;
                    res.tLastNs = nano;

                    int flags = bb.getInt(base + 16);
                    if (!res.hasPauseFrames && (flags & HR_FLAG_PAUSE_TRACKING) != 0) {
                        res.hasPauseFrames = true;
                    }
                    if (!res.anyLHandConn && (flags & (1 << 13)) != 0) {
                        float lx = bb.getFloat(base + lHandPosOff);
                        float ly = bb.getFloat(base + lHandPosOff + 4);
                        float lz = bb.getFloat(base + lHandPosOff + 8);
                        if (Float.isFinite(lx) && Float.isFinite(ly) && Float.isFinite(lz)
                            && (lx * lx + ly * ly + lz * lz) > 1e-8f) {
                            res.anyLHandConn = true;
                        }
                    }
                    if (!res.anyRHandConn && (flags & (1 << 14)) != 0) {
                        float rx = bb.getFloat(base + rHandPosOff);
                        float ry = bb.getFloat(base + rHandPosOff + 4);
                        float rz = bb.getFloat(base + rHandPosOff + 8);
                        if (Float.isFinite(rx) && Float.isFinite(ry) && Float.isFinite(rz)
                            && (rx * rx + ry * ry + rz * rz) > 1e-8f) {
                            res.anyRHandConn = true;
                        }
                    }

                    int rc = bb.getInt(base + 20);
                    if (fIdx == 0) {
                        curRc = rc;
                        prevRc = rc;
                    } else if (rc != prevRc) {
                        finalizeSegPsi(res.segPsi, res.segPsiValid, curRc, cNum, sNum, segFrameCnt);
                        Arrays.fill(cNum, 0.0);
                        Arrays.fill(sNum, 0.0);
                        segFrameCnt = 0;

                        if (pendingTrans != null) {
                            computeTrueFixFromQuats(pendingTrans);
                            pendingTrans = null;
                        }

                        RcTransition tr = new RcTransition();
                        tr.frameIdx = fIdx;
                        tr.tS = (nano - res.t0Ns) * 1e-9;
                        tr.rcOld = prevRc;
                        tr.rcNew = rc;
                        ResetRecord rr = resetMap.get(rc);
                        if (rr != null) {
                            tr.type = rr.type;
                            tr.source = rr.source;
                        }
                        System.arraycopy(framesInSeg >= 2 ? prev2AdjQ : prevAdjQ, 0, tr.preAdjQ, 0, N_IMUS * 4);
                        res.transitions.add(tr);
                        pendingTrans = tr;
                        pendingCountdown = 2;

                        curRc = rc;
                        prevRc = rc;
                        framesInSeg = 0;
                    }

                    int slotCur = segFrameCnt % lagBuf;
                    boolean needLagMat = (segFrameCnt % lag) == 0;
                    for (int j = 0; j < N_IMUS; j++) {
                        int o = base + hrLayout.imuOff(j);
                        float qax = bb.getFloat(o + 16);
                        float qay = bb.getFloat(o + 20);
                        float qaz = bb.getFloat(o + 24);
                        float qaw = bb.getFloat(o + 28);
                        curAdjQ[j * 4 + 0] = qax;
                        curAdjQ[j * 4 + 1] = qay;
                        curAdjQ[j * 4 + 2] = qaz;
                        curAdjQ[j * 4 + 3] = qaw;

                        if (needLagMat) {
                            float qrx = bb.getFloat(o + 0);
                            float qry = bb.getFloat(o + 4);
                            float qrz = bb.getFloat(o + 8);
                            float qrw = bb.getFloat(o + 12);
                            quatToMat3Norm(qrx, qry, qrz, qrw, rRawLag[slotCur][j]);
                            quatToMat3Norm(qax, qay, qaz, qaw, rAdjLag[slotCur][j]);
                        }

                        if (segFrameCnt >= lag && needLagMat) {
                            int slotPrev = (segFrameCnt - lag) % lagBuf;
                            double[] rr0 = rRawLag[slotPrev][j];
                            double[] rr1 = rRawLag[slotCur][j];
                            double[] ra0 = rAdjLag[slotPrev][j];
                            double[] ra1 = rAdjLag[slotCur][j];
                            double wrx = 0.5 * ((rr1[6] * rr0[3] + rr1[7] * rr0[4] + rr1[8] * rr0[5])
                                - (rr1[3] * rr0[6] + rr1[4] * rr0[7] + rr1[5] * rr0[8]));
                            double wrz = 0.5 * ((rr1[3] * rr0[0] + rr1[4] * rr0[1] + rr1[5] * rr0[2])
                                - (rr1[0] * rr0[3] + rr1[1] * rr0[4] + rr1[2] * rr0[5]));
                            double wax = 0.5 * ((ra1[6] * ra0[3] + ra1[7] * ra0[4] + ra1[8] * ra0[5])
                                - (ra1[3] * ra0[6] + ra1[4] * ra0[7] + ra1[5] * ra0[8]));
                            double waz = 0.5 * ((ra1[3] * ra0[0] + ra1[4] * ra0[1] + ra1[5] * ra0[2])
                                - (ra1[0] * ra0[3] + ra1[1] * ra0[4] + ra1[2] * ra0[5]));
                            cNum[j] += wrx * wax + wrz * waz;
                            sNum[j] += wrz * wax - wrx * waz;
                        }
                    }
                    segFrameCnt++;
                    framesInSeg++;
                    System.arraycopy(prevAdjQ, 0, prev2AdjQ, 0, N_IMUS * 4);
                    System.arraycopy(curAdjQ, 0, prevAdjQ, 0, N_IMUS * 4);

                    if (pendingTrans != null) {
                        System.arraycopy(curAdjQ, 0, pendingTrans.postAdjQ, 0, N_IMUS * 4);
                        if (pendingCountdown-- <= 0) {
                            computeTrueFixFromQuats(pendingTrans);
                            pendingTrans = null;
                        }
                    }
                }
            }
            if (pendingTrans != null) {
                computeTrueFixFromQuats(pendingTrans);
            }
            finalizeSegPsi(res.segPsi, res.segPsiValid, curRc, cNum, sNum, segFrameCnt);
        }
        res.durationS = (res.tLastNs - res.t0Ns) * 1e-9;
        return res;
    }

    private static void finalizeSegPsi(
        Map<Integer, double[]> segPsi, Map<Integer, boolean[]> segPsiValid,
        int rc, double[] cNum, double[] sNum, int cnt
    ) {
        double[] psi = new double[N_IMUS];
        boolean[] valid = new boolean[N_IMUS];
        if (cnt >= 10) {
            for (int j = 0; j < N_IMUS; j++) {
                if (cNum[j] != 0.0 || sNum[j] != 0.0) {
                    psi[j] = Math.atan2(sNum[j], cNum[j]);
                    valid[j] = true;
                }
            }
        }
        segPsi.put(rc, psi);
        segPsiValid.put(rc, valid);
    }

    private static void computeTrueFixFromQuats(RcTransition tr) {
        for (int j = 0; j < N_IMUS; j++) {
            int o = j * 4;
            double px = tr.preAdjQ[o], py = tr.preAdjQ[o + 1], pz = tr.preAdjQ[o + 2], pw = tr.preAdjQ[o + 3];
            double nx = tr.postAdjQ[o], ny = tr.postAdjQ[o + 1], nz = tr.postAdjQ[o + 2], nw = tr.postAdjQ[o + 3];
            double pn = Math.sqrt(px * px + py * py + pz * pz + pw * pw);
            double nn = Math.sqrt(nx * nx + ny * ny + nz * nz + nw * nw);
            if (pn > 1e-6 && nn > 1e-6) {
                px /= pn; py /= pn; pz /= pn; pw /= pn;
                nx /= nn; ny /= nn; nz /= nn; nw /= nn;
            }
            double dw = nw * pw + nx * px + ny * py + nz * pz;
            double dx = -nw * px + nx * pw - ny * pz + nz * py;
            double dy = -nw * py + nx * pz + ny * pw - nz * px;
            double dz = -nw * pz - nx * py + ny * px + nz * pw;
            double r00 = 1.0 - 2.0 * (dy * dy + dz * dz);
            double r02 = 2.0 * (dx * dz + dy * dw);
            double r20 = 2.0 * (dx * dz - dy * dw);
            double r22 = 1.0 - 2.0 * (dx * dx + dy * dy);
            double s = r02 - r20;
            double c = r00 + r22;
            tr.trueFixDeg[j] = (s * s + c * c < 1e-12) ? 0.0 : Math.atan2(s, c) * RAD_TO_DEG;
        }
        tr.hasTrueFix = true;
    }

    // -------------------------------------------------------------------------
    // Parallel Observer / Lead-Ahead Workers (-Dreplay.threads=2|3)
    // -------------------------------------------------------------------------

    private static final class SwapMsg {
        static final int KIND_INGEST = 1;
        static final int KIND_EVAL = 2;
        static final int KIND_RESET = 3;
        static final int KIND_END = 4;
        static final int KIND_SYNC = 5;

        int kind;
        int outFrameIdx;
        long nowNs;
        double tSec;
        double floorY;
        boolean hasWaist;
        CountDownLatch syncLatch;
        float phX, phY, phZ;
        float qhX, qhY, qhZ, qhW;
        int connMask;
        int freshMask;
        int polOkMask;
        final float[] qRaw36 = new float[N_IMUS * 4];
        final float[] aRaw27 = new float[N_IMUS * 3];
        boolean hasL;
        float lhX, lhY, lhZ;
        boolean hasR;
        float rhX, rhY, rhZ;
    }

    private static final class SwapObserverWorker implements Runnable {
        private static final int POOL_SIZE = 512;
        final SharedRawPoseRing workerRing = new SharedRawPoseRing();
        final LiveSwapMonitor swapMon = new LiveSwapMonitor(workerRing);
        private final float[] dummyQPhys28 = new float[SharedRawPoseRing.CORE_SLOTS * 4];
        final ArrayBlockingQueue<SwapMsg> freePool = new ArrayBlockingQueue<>(POOL_SIZE);
        final ArrayBlockingQueue<SwapMsg> workQueue = new ArrayBlockingQueue<>(POOL_SIZE);
        final ArrayList<int[]> activeIntervals = new ArrayList<>();
        volatile boolean everSwapActive = false;
        volatile Throwable error = null;
        volatile boolean finished = false;
        volatile boolean completedCleanly = false;

        SwapObserverWorker() {
            for (int i = 0; i < POOL_SIZE; i++) {
                freePool.add(new SwapMsg());
            }
        }

        SwapMsg borrow() throws Throwable {
            Throwable err = this.error;
            if (err != null) throw err;
            SwapMsg msg = freePool.poll();
            if (msg != null) return msg;
            while (true) {
                err = this.error;
                if (err != null) throw err;
                if (this.finished) {
                    throw new IllegalStateException("replay-swap-observer terminated unexpectedly");
                }
                msg = freePool.poll(50L, TimeUnit.MILLISECONDS);
                if (msg != null) return msg;
            }
        }

        void submit(SwapMsg msg) throws Throwable {
            Throwable err = this.error;
            if (err != null) throw err;
            if (workQueue.offer(msg)) return;
            while (true) {
                err = this.error;
                if (err != null) throw err;
                if (this.finished) {
                    throw new IllegalStateException("replay-swap-observer terminated unexpectedly");
                }
                if (workQueue.offer(msg, 50L, TimeUnit.MILLISECONDS)) return;
            }
        }

        void awaitIdle() throws Throwable {
            CountDownLatch latch = new CountDownLatch(1);
            SwapMsg sMsg = borrow();
            sMsg.kind = SwapMsg.KIND_SYNC;
            sMsg.syncLatch = latch;
            submit(sMsg);
            while (!latch.await(50L, TimeUnit.MILLISECONDS)) {
                Throwable err = this.error;
                if (err != null) throw err;
                if (this.finished) {
                    throw new IllegalStateException("replay-swap-observer terminated unexpectedly");
                }
            }
            Throwable err = this.error;
            if (err != null) throw err;
        }

        @Override
        public void run() {
            boolean curActive = false;
            int activeStart = -1;
            int totalOutFrames = 0;
            try {
                while (!Thread.currentThread().isInterrupted()) {
                    SwapMsg msg = workQueue.take();
                    int kind = msg.kind;
                    if (kind == SwapMsg.KIND_INGEST) {
                        int qMask = msg.connMask & (~msg.polOkMask) & 0x1FF;
                        workerRing.ingestDirect(
                            msg.nowNs,
                            msg.phX, msg.phY, msg.phZ,
                            msg.qhW, msg.qhX, msg.qhY, msg.qhZ,
                            true, msg.hasWaist,
                            msg.connMask, msg.freshMask,
                            msg.qRaw36, msg.aRaw27, dummyQPhys28,
                            msg.hasL, msg.lhX, msg.lhY, msg.lhZ,
                            msg.hasR, msg.rhX, msg.rhY, msg.rhZ,
                            qMask
                        );
                        swapMon.setQuarantinedSlotMask(qMask);
                        freePool.put(msg);
                    } else if (kind == SwapMsg.KIND_EVAL) {
                        int frameIdx = msg.outFrameIdx;
                        double evalS = msg.tSec;
                        double floorY = msg.floorY;
                        freePool.put(msg);
                        swapMon.evaluateIfDue(evalS, 0.0, LiveSwapMonitor.DEFAULT_MIN_MOTION_FRAMES, floorY);
                        boolean nowActive = (swapMon.getActiveAlert() != null);
                        if (nowActive) {
                            everSwapActive = true;
                        }
                        if (!curActive && nowActive) {
                            curActive = true;
                            activeStart = frameIdx;
                        } else if (curActive && !nowActive) {
                            if (frameIdx - 1 >= activeStart) {
                                activeIntervals.add(new int[]{activeStart, frameIdx - 1});
                            }
                            curActive = false;
                            activeStart = -1;
                        }
                    } else if (kind == SwapMsg.KIND_RESET) {
                        int frameIdx = msg.outFrameIdx;
                        freePool.put(msg);
                        workerRing.onFullOrMountingReset();
                        swapMon.reset();
                        if (curActive) {
                            if (frameIdx - 1 >= activeStart) {
                                activeIntervals.add(new int[]{activeStart, frameIdx - 1});
                            }
                            curActive = false;
                            activeStart = -1;
                        }
                    } else if (kind == SwapMsg.KIND_SYNC) {
                        CountDownLatch latch = msg.syncLatch;
                        msg.syncLatch = null;
                        freePool.put(msg);
                        if (latch != null) latch.countDown();
                    } else if (kind == SwapMsg.KIND_END) {
                        totalOutFrames = msg.outFrameIdx;
                        freePool.put(msg);
                        completedCleanly = true;
                        break;
                    }
                }
                if (completedCleanly && curActive && totalOutFrames - 1 >= activeStart) {
                    activeIntervals.add(new int[]{activeStart, totalOutFrames - 1});
                }
            } catch (InterruptedException ie) {
                Thread.currentThread().interrupt();
            } catch (Throwable t) {
                this.error = t;
            } finally {
                this.finished = true;
            }
        }
    }

    private static void patchSwapActiveBit29(Path dumpPosePath, List<int[]> intervals) throws IOException {
        if (intervals.isEmpty()) return;
        final int batchFrames = 4096;
        byte[] buf = new byte[batchFrames * DUMP_RECORD_BYTES];
        try (RandomAccessFile raf = new RandomAccessFile(dumpPosePath.toFile(), "rw")) {
            for (int[] iv : intervals) {
                int s = iv[0];
                int e = iv[1];
                int cur = s;
                while (cur <= e) {
                    int n = Math.min(batchFrames, e - cur + 1);
                    long fileOff = DUMP_HEADER_BYTES + (long) cur * DUMP_RECORD_BYTES;
                    int byteLen = n * DUMP_RECORD_BYTES;
                    raf.seek(fileOff);
                    raf.readFully(buf, 0, byteLen);
                    for (int k = 0; k < n; k++) {
                        // Little-endian int32 at record offset 812: bit 29 is bit 5 of byte 815 (0x20)
                        buf[k * DUMP_RECORD_BYTES + 815] |= 0x20;
                    }
                    raf.seek(fileOff);
                    raf.write(buf, 0, byteLen);
                    cur += n;
                }
            }
        }
    }

    // Pass 2: Full-Pipeline Replay & Scoring
    // -------------------------------------------------------------------------

    private static Map<String, Object> runReplay(
        Path slimebinPath,
        String recName,
        JsonNode metaNode,
        Map<Integer, ResetRecord> resetMap,
        Map<Integer, List<String>> resetEventLists,
        List<EventRow> matchingEvents,
        PreScanResult pre,
        int stride,
        int layout,
        long tWallStart,
        Path dumpPosePath,
        Path dumpStatusPath,
        boolean legTweaksEnabled,
        boolean warmStart,
        TraceConfig traceCfg,
        boolean calibratedMountingMode,
        boolean sharkOff,
        boolean ignoreYawResets,
        List<int[]> autoMountWindows
    ) throws Throwable {
        final int[] activeSlots = (layout == 6) ? SLOTS_6T : SLOTS_9T;
        final boolean isSixTracker = (layout == 6);
        final int connMaskMount = isSixTracker ? 0b001111101 : 0b111111111;

        Map<SkeletonConfigOffsets, Float> offsetsMap = buildOffsetsMap(metaNode);

        boolean hasNativeMeta = metaNode != null
            && metaNode.has("nativeDevices")
            && metaNode.get("nativeDevices").isArray();
        boolean headDiscInMeta = hasNativeMeta && !isHandConnectedInMeta(metaNode, "HEAD", 0);
        boolean metaLHandConn = hasNativeMeta
            ? (isHandConnectedInMeta(metaNode, "LEFT_HAND", 1) || (headDiscInMeta && pre.anyLHandConn))
            : pre.anyLHandConn;
        boolean metaRHandConn = hasNativeMeta
            ? (isHandConnectedInMeta(metaNode, "RIGHT_HAND", 2) || (headDiscInMeta && pre.anyRHandConn))
            : pre.anyRHandConn;

        // Exact production hand-tracker parity:
        //  - Only attach lHandTracker/rHandTracker to skeleton (skeleton.leftHandTracker/rightHandTracker)
        //    when assigned in .meta.json (so unassigned controllers never perturb TinyOri 0..6 or arm mode).
        //  - When unassigned (!meta*HandConn) yet present in .slimebin frames (pre.any*HandConn), still
        //    instantiate & update the SteamVR controller tracker and expose it via HighRateRecorder
        //    fallbackTrackersOverride identically to production SlimeVR.
        Tracker headTracker = makeTracker(0, "HEAD", TrackerPosition.HEAD, true, false, true);
        Tracker lHandTracker = pre.anyLHandConn
            ? makeTracker(10, "LEFT_HAND", TrackerPosition.LEFT_HAND, true, false, false) : null;
        Tracker rHandTracker = pre.anyRHandConn
            ? makeTracker(11, "RIGHT_HAND", TrackerPosition.RIGHT_HAND, true, false, false) : null;

        TrackerPosition[] imuPositions = {
            TrackerPosition.HIP, TrackerPosition.WAIST, TrackerPosition.CHEST,
            TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG,
            TrackerPosition.LEFT_LOWER_LEG, TrackerPosition.RIGHT_LOWER_LEG,
            TrackerPosition.LEFT_UPPER_ARM, TrackerPosition.RIGHT_UPPER_ARM
        };

        Tracker[] imuSkel = new Tracker[N_IMUS];
        Tracker[] imuRaw = new Tracker[N_IMUS];
        List<Tracker> skelTrackersList = new ArrayList<>();
        List<Tracker> unassignedHands = new ArrayList<>();
        List<Tracker> rawBodyList = new ArrayList<>();
        skelTrackersList.add(headTracker);
        if (lHandTracker != null) {
            if (metaLHandConn) skelTrackersList.add(lHandTracker);
            else unassignedHands.add(lHandTracker);
        }
        if (rHandTracker != null) {
            if (metaRHandConn) skelTrackersList.add(rHandTracker);
            else unassignedHands.add(rHandTracker);
        }

        for (int j = 0; j < N_IMUS; j++) {
            boolean active = !isSixTracker || (j != 1 && j != 7 && j != 8);
            imuSkel[j] = makeTracker(1 + j, "SKEL_" + IMU_NAMES[j], imuPositions[j], false, false, false);
            imuRaw[j] = makeTracker(101 + j, "RAW_" + IMU_NAMES[j], imuPositions[j], false, true, false);
            if (active) {
                skelTrackersList.add(imuSkel[j]);
                rawBodyList.add(imuRaw[j]);
            }
        }

        HumanPoseManager hpm = new HumanPoseManager(skelTrackersList, offsetsMap);
        HumanSkeleton skel = hpm.getSkeleton();
        if (!unassignedHands.isEmpty()) {
            skel.getHighRateRecorder().setFallbackTrackersOverride(unassignedHands);
        }

        // Apply .meta.json skeleton toggles & LegTweaks configuration faithfully
        JsonNode cfgNode = (metaNode != null) ? metaNode.get("config") : null;
        JsonNode togglesNode = (cfgNode != null) ? cfgNode.get("toggles") : null;
        for (SkeletonConfigToggles tgl : SkeletonConfigToggles.values) {
            boolean val = (togglesNode != null && togglesNode.has(tgl.configKey))
                ? togglesNode.get(tgl.configKey).asBoolean(tgl.defaultValue)
                : tgl.defaultValue;
            hpm.setToggle(tgl, val);
        }
        boolean enforceConstraints = hpm.getToggle(SkeletonConfigToggles.ENFORCE_CONSTRAINTS);
        double ltStrength = (cfgNode != null) ? cfgNode.path("legTweaksCorrectionStrength").asDouble(0.3) : 0.3;
        LegTweaksConfig ltConfig = new LegTweaksConfig();
        ltConfig.setCorrectionStrength((float) ltStrength);
        skel.getLegTweaks().setConfig(ltConfig);
        skel.getLegTweaks().setEnabled(legTweaksEnabled);

        List<Bone> checkedBonesList = new ArrayList<>(Arrays.asList(
            skel.getHeadBone(), skel.getNeckBone(), skel.getUpperChestBone(), skel.getChestBone(),
            skel.getWaistBone(), skel.getHipBone(),
            skel.getLeftUpperLegBone(), skel.getRightUpperLegBone(),
            skel.getLeftLowerLegBone(), skel.getRightLowerLegBone()
        ));
        if (!isSixTracker) {
            checkedBonesList.add(skel.getLeftUpperArmBone());
            checkedBonesList.add(skel.getRightUpperArmBone());
        }
        Bone[] checkedBones = checkedBonesList.toArray(new Bone[0]);
        float[] expectedBoneLens = new float[checkedBones.length];
        for (int b = 0; b < checkedBones.length; b++) {
            expectedBoneLens[b] = checkedBones[b].getLength();
        }
        float expectedLeftShinBoneLen = skel.getLeftLowerLegBone().getLength();
        float expectedRightShinBoneLen = skel.getRightLowerLegBone().getLength();

        // Wire exact production IkHeadingManager modules (zero disconnected duplicates)
        IkHeadingManager mgr = skel.getIkHeadingManager();
        FrontEndSignalBus frontEndBus = mgr.getFrontEndBus();
        SharedRawPoseRing sharedRing = mgr.getSharedRawPoseRing();
        PostureAndStandingState postureState = mgr.getPostureState();
        TrackerAccelPolarityMonitor polMon = mgr.getTrackerAccelPolarityMonitor();
        HmdRecenterGuard recenterGuard = mgr.getHmdRecenterGuard();
        OnlineTrackerPositionEstimator strap = mgr.getTrackerPositionEstimator();
        SeatedLyingDriftEstimator seatedDrift = mgr.getSeatedLyingDrift();
        HeadingActuator ah = mgr.getAutoHeading();
        AnalyticalSmoothSpine spine = mgr.getAnalyticalSpine();
        YawGaugeLedger yawGaugeLedger = mgr.getYawGaugeLedger();
        OnlineMountingEstimator onlineMounting = mgr.getOnlineMounting();
        SessionShiftDetector shiftDet = mgr.getSessionShiftDetector();
        LiveSwapMonitor swapMon = mgr.getLiveSwapMonitor();
        BackgroundReferenceEstimator bgRef = mgr.getBackgroundReferenceEstimator();

        boolean sharkEnabled = !sharkOff && ((cfgNode == null) || cfgNode.path("sharkEnabled").asBoolean(true));
        boolean polMonEnabled = sharkEnabled && !"false".equalsIgnoreCase(System.getProperty("probe.polMon", "true"));
        double headShiftM = (double) hpm.getOffset(SkeletonConfigOffsets.HEAD);
        double neckLengthM = (double) hpm.getOffset(SkeletonConfigOffsets.NECK);
        frontEndBus.reset();
        frontEndBus.setHeadNeckOffsets(headShiftM, neckLengthM);
        sharedRing.onFullOrMountingReset();
        postureState.setExpectedEyeHeightM(PostureAndStandingState.expectedEyeHeightFromSkeleton(skel));
        postureState.reset();
        polMon.setEnabled(polMonEnabled);
        polMon.reset();
        for (int j = 0; j < N_IMUS; j++) {
            imuSkel[j].setAccelPolarityOp(0);
            imuSkel[j].setAccelPolarityTrusted(true);
        }

        boolean bgRefEnabled = !sharkOff && !"false".equalsIgnoreCase(System.getProperty("probe.bgRef", "true"));
        double bgRefLagS = parseDoubleProp("probe.bgRefLagS", BackgroundReferenceEstimator.LAG_NOMINAL_S);
        double bgRefLatencyS = parseDoubleProp("probe.bgRefLatencyS", BackgroundReferenceEstimator.DEFAULT_REPLAY_LATENCY_S);
        bgRef.setEnabledState(bgRefEnabled);
        bgRef.setNominalLagS(bgRefLagS);
        bgRef.setBoneOffsetsFromSkeleton(skel);

        boolean rigidPipEnabled = !sharkOff && ((cfgNode == null) || cfgNode.path("rigidPipEnabled").asBoolean(true));
        spine.setEnabled(rigidPipEnabled);

        strap.setNominalPriorsFromSkeleton(skel);
        if (isSixTracker) {
            strap.setActiveTopology(false, false, false);
        }
        if (warmStart && !sharkOff) {
            Map<String, double[]> warmMap = new LinkedHashMap<>();
            OnlineTrackerPositionEstimator.EdgeDef[] defs = OnlineTrackerPositionEstimator.Companion.getALL_EDGES();
            double[] tmpP = new double[6];
            for (int e = 0; e < OnlineTrackerPositionEstimator.NUM_EDGES; e++) {
                if (strap.isEdgeActive(e)) {
                    strap.copyEdgePrior(e, tmpP);
                    warmMap.put(defs[e].getName(), tmpP.clone());
                }
            }
            strap.mergeWarmStartPerEdgeGuarded(warmMap);
        }
        strap.onMountingOrFullReset(skel);
        ah.onFullReset(false); // Initial stream frame, no recorded alignment.
        onlineMounting.reset();
        if (bgRefEnabled) {
            bgRef.onFullReset();
        }
        if (bgRefEnabled) {
            bgRef.setOmYawCompRad7(-1, null);
        }
        if (calibratedMountingMode && !sharkOff) {
            ah.setCalibratedMountingMode(true);
            bgRef.setCalibratedMountingMode(true);
            onlineMounting.setCalibratedMountingMode(true);
        }
        if (sharkOff) {
            IkHeadingConfig offCfg = new IkHeadingConfig();
            offCfg.setSharkEnabled(false);
            mgr.applyConfigToModules(offCfg);
        }

        List<EventTracker> eventTrackers = new ArrayList<>(matchingEvents.size());
        Map<EventRow, AutomountState> automountStates = new LinkedHashMap<>();
        for (EventRow er : matchingEvents) {
            EventTracker et = new EventTracker(er, activeSlots);
            eventTrackers.add(et);
            if ("calib_automount".equals(er.category)) {
                double dur = er.endS - er.startS;
                double tStartRun = (dur < 20.0) ? Math.max(0.0, er.startS - 1.05) : er.startS;
                AutomountState st = new AutomountState(er, tStartRun, "E089".equals(er.eventId));
                automountStates.put(er, st);
            }
        }

        double globalMaxBoneStretchMm = 0.0;
        int globalNanCount = 0;
        double globalMaxAppliedYawDeg = 0.0;
        double maxAbsMountOffsetDeg = 0.0;
        long hmdLostEvents = 0;
        long stallHoldEvents = 0;
        long glitchHoldEvents = 0;
        boolean everSwapActive = false;
        boolean everShiftDetected = false;
        int seatedPostureActiveTicks = 0;
        int maxActiveSeatedCount = 0;
        long maxBlk5AdmittedCount = 0L;
        long maxStftVetoCount = 0L;
        double maxAbsAppliedSeatedDeg = 0.0;
        double maxAbsEstDriftDpm = 0.0;
        double maxBPcbNormDpm = 0.0;
        IkHeadingManager.IkStatusSnapshot finalStatus = null;
        List<RecenterLogEntry> recenterTriggers = new ArrayList<>();
        List<SlipEventEntry> slipEvents = new ArrayList<>();
        boolean[] prevEdgeSlip = new boolean[TOTAL_EDGE_SLOTS];
        boolean[] prevEdgeGreen = new boolean[TOTAL_EDGE_SLOTS];
        double[][] greenBaseUHat = new double[TOTAL_EDGE_SLOTS][6];
        boolean lockedBaseCaptured = false;
        double[] seg0UHat = null;
        double tAllGreenS = Double.NaN;

        double[] closureR0 = new double[TOTAL_EDGE_SLOTS];
        double[] closureR1 = new double[TOTAL_EDGE_SLOTS];
        long closureCount = 0;
        double[] tmpU6 = new double[6];
        double[][] dumpUEdges8 = new double[OnlineTrackerPositionEstimator.NUM_EDGES][6];
        float[] dumpMountDeg7 = new float[N_MOUNT_SLOTS];
        double[] dumpSvfInfo9 = new double[N_IMUS];
        Map<String, Integer> edgeNameToIdx = new HashMap<>();
        final OnlineTrackerPositionEstimator.EdgeDef[] allEdgeDefs = OnlineTrackerPositionEstimator.Companion.getALL_EDGES();
        final boolean[] activeEdgeFlags = new boolean[TOTAL_EDGE_SLOTS];
        final int[] edgeParentIdx = new int[TOTAL_EDGE_SLOTS];
        final int[] edgeChildIdx = new int[TOTAL_EDGE_SLOTS];
        for (int e = 0; e < TOTAL_EDGE_SLOTS; e++) {
            OnlineTrackerPositionEstimator.EdgeDef ed = allEdgeDefs[e];
            edgeNameToIdx.put(ed.getName(), ed.getIndex());
            activeEdgeFlags[e] = strap.isEdgeActive(e);
            edgeParentIdx[e] = ed.getParent();
            edgeChildIdx[e] = ed.getChild();
        }
        final boolean[] frameHighConfBuf7 = new boolean[7];
        final boolean[] frameBurstBuf = new boolean[N_IMUS];
        final double[] curAppBuf9 = new double[N_IMUS];
        final double[] curTgtBuf9 = new double[N_IMUS];
        OnlineTrackerPositionEstimator.StrapSnapshot cachedStrapSnap = null;
        final double[] cachedEdgeMinEig9 = new double[TOTAL_EDGE_SLOTS];
        boolean bgRefHasOmYc = false;
        boolean curPause = false;
        int autoMountIndex = 0;
        boolean autoMountPaused = false;

        final int ring1HzCap = 12;
        double[] ring1HzT = new double[ring1HzCap];
        int[] ring1HzRc = new int[ring1HzCap];
        String[] ring1HzState = new String[ring1HzCap];
        double[][] ring1HzApp = new double[ring1HzCap][N_IMUS];
        boolean[][] ring1HzBurstAtTick = new boolean[ring1HzCap][N_IMUS];
        boolean[][] ring1HzBurstInStep = new boolean[ring1HzCap][N_IMUS];
        boolean[] burstSeenSince1Hz = new boolean[N_IMUS];
        boolean[][] ring1HzGreen = new boolean[ring1HzCap][TOTAL_EDGE_SLOTS];
        double[][][] ring1HzUHat = new double[ring1HzCap][TOTAL_EDGE_SLOTS][6];
        int ring1HzWrite = 0;
        int ring1HzCount = 0;
        double next1HzScanS = 0.0;

        boolean inNonUprightHold = false;
        double[] holdEntryAppGlobal = new double[N_IMUS];
        double holdEntryTGlobal = 0.0;
        double nonUpPullStartS = Double.NaN;
        double nonUpPullEndS = Double.NaN;
        double nonUpPullMax = 0.0;
        int nonUpPullSlot = -1;

        List<Anomaly> anomalies = new ArrayList<>();
        List<ResetEval> resetEvals = new ArrayList<>();

        double[] aWorld = new double[N_IMUS * 3];
        double[] rAdj = new double[N_IMUS * 9];
        double[] polQRaw36 = new double[N_IMUS * 4];
        double[] polASens27 = new double[N_IMUS * 3];
        double[] polQWf36 = new double[N_IMUS * 4];
        double[] polRot3 = new double[3];
        double[] polCand3 = new double[3];
        int[] polResolvedOpsFinal = new int[N_IMUS];
        int[] polStagesFinal = new int[N_IMUS];
        int polTrustedMaskFinal = 0x1FF;
        List<Map<String, Object>> polTransitions = new ArrayList<>();
        float[] qRaw9x4 = new float[N_IMUS * 4];
        float[] aRaw9x3 = new float[N_IMUS * 3];
        float[] hmdPos3 = new float[3];
        float[] hmdRot4 = new float[4];
        float[] spineDeltas12 = new float[SPINE_OUT_DIM];
        double[] prevFrameApp = new double[N_IMUS];
        boolean hasPrevFrameApp = false;

        // Reusable 4-float quaternion scratch to avoid per-frame allocations
        float[] qScratch = new float[4];

        double nextInferS = 3.5;
        double nextBgSolveS = BackgroundReferenceEstimator.STRIDE_S;
        double nextSwapEvalS = 5.0;
        long lastBgPubSeq = 0L;
        int bgPubSeqCount = 0;
        int bgBodyPubCount = 0;
        int bgArmPubL = 0;
        int bgArmPubR = 0;
        long lastBgLyingPubSeq = 0L;
        long lastBgLyingSideSeqL = 0L;
        long lastBgLyingSideSeqR = 0L;
        int bgLyingArmPubSeqCount = 0;
        int bgLyingArmPubL = 0;
        int bgLyingArmPubR = 0;
        int prevRc = Integer.MIN_VALUE;
        boolean ignoreYawActive = false;
        int ignoredYawResetCount = 0;
        double[] ignoreYawUndoRad = new double[N_IMUS];
        double[] ignoreYawUndoDeg = new double[N_IMUS];
        double[] ignoreYawCosHalf = new double[N_IMUS];
        double[] ignoreYawSinHalf = new double[N_IMUS];
        Arrays.fill(ignoreYawCosHalf, 1.0);
        boolean[] ignoreYawPending = new boolean[N_IMUS];
        double[] ignoreYawPendingFromPsi = new double[N_IMUS];
        boolean[] ignoreYawPendingFromPsiValid = new boolean[N_IMUS];
        boolean[] hasPrevFileQ = new boolean[N_IMUS];
        double[] prevFileT = new double[N_IMUS];
        double[] prevFileQRaw = new double[N_IMUS * 4];
        double[] prevFileQAdj = new double[N_IMUS * 4];
        double segUprightWalkS = 0.0;
        double lastTS = 0.0;
        long lastNowNs = 0L;
        int replayedFrames = 0;

        double[] identityPsi = new double[N_IMUS];
        double[] curPsi = identityPsi;
        double[] curCosPsi = new double[N_IMUS];
        double[] curSinPsi = new double[N_IMUS];
        for (int j = 0; j < N_IMUS; j++) {
            curCosPsi[j] = 1.0;
            curSinPsi[j] = 0.0;
            polQWf36[j * 4 + 0] = 0.0;
            polQWf36[j * 4 + 1] = 0.0;
            polQWf36[j * 4 + 2] = 0.0;
            polQWf36[j * 4 + 3] = 1.0;
        }
        final boolean hasAutomountWindows = !automountStates.isEmpty();

        final int replayThreads = resolveReplayThreads();
        final boolean parallelSwap = !sharkOff && resolveParallelFlag("replay.parallel.swap", replayThreads >= 2);
        // Strap snapshots depend on this frame. Overlap only a causal solve.
        final long swapMinDtNs = Math.round(SharedRawPoseRing.DEFAULT_MIN_DT_S * 1e9);
        final float[] swapQAdjNorm36 = parallelSwap ? new float[N_IMUS * 4] : null;
        final float[] swapIAge9 = parallelSwap ? new float[N_IMUS] : null;

        long swapStartNs = 0L;
        long swapLastIngestNs = 0L;
        SwapObserverWorker swapWorker = null;
        Thread swapThread = null;
        CausalBgWorker causalBgWorker = null;

        Bone[] dumpBones = null;
        int[] checkedToDumpIdx = null;
        float[] cachedDumpPos18x6 = null;
        boolean[] cachedDumpPosValid18 = null;
        Tracker[] computedLegTrackers5 = null;
        Bone[] computedLegBones5 = null;
        BufferedOutputStream dumpOut = null;
        byte[] dumpFrameBuf = null;
        ByteBuffer dumpBb = null;
        if (dumpPosePath != null) {
            dumpBones = new Bone[]{
                skel.getHeadBone(), skel.getNeckBone(), skel.getUpperChestBone(), skel.getChestBone(),
                skel.getWaistBone(), skel.getHipBone(),
                skel.getLeftUpperLegBone(), skel.getRightUpperLegBone(),
                skel.getLeftLowerLegBone(), skel.getRightLowerLegBone(),
                skel.getLeftFootBone(), skel.getRightFootBone(),
                skel.getLeftUpperArmBone(), skel.getRightUpperArmBone(),
                skel.getLeftLowerArmBone(), skel.getRightLowerArmBone(),
                skel.getLeftKneeTrackerBone(), skel.getRightKneeTrackerBone()
            };
            checkedToDumpIdx = isSixTracker
                ? new int[]{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}
                : new int[]{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13};
            cachedDumpPos18x6 = new float[N_DUMP_BONES * 6];
            cachedDumpPosValid18 = new boolean[N_DUMP_BONES];
            computedLegTrackers5 = new Tracker[]{
                skel.getComputedHipTracker(),
                skel.getComputedLeftKneeTracker(),
                skel.getComputedRightKneeTracker(),
                skel.getComputedLeftFootTracker(),
                skel.getComputedRightFootTracker()
            };
            computedLegBones5 = new Bone[]{
                skel.getHipBone(),
                skel.getLeftKneeTrackerBone(),
                skel.getRightKneeTrackerBone(),
                skel.getLeftFootBone(),
                skel.getRightFootBone()
            };
            if (dumpPosePath.getParent() != null) {
                Files.createDirectories(dumpPosePath.getParent());
            }
            dumpOut = new BufferedOutputStream(new FileOutputStream(dumpPosePath.toFile()), 1 << 20);
            byte[] dumpHdr = new byte[DUMP_HEADER_BYTES];
            ByteBuffer hbb = ByteBuffer.wrap(dumpHdr).order(ByteOrder.LITTLE_ENDIAN);
            hbb.put(DUMP_MAGIC.getBytes(StandardCharsets.US_ASCII));
            hbb.putInt(8, DUMP_VERSION);
            hbb.putInt(12, DUMP_RECORD_BYTES);
            hbb.putInt(16, N_DUMP_BONES);
            hbb.putInt(20, N_IMUS);
            hbb.putInt(24, layout);
            hbb.putInt(28, stride);
            dumpOut.write(dumpHdr);
            dumpFrameBuf = new byte[DUMP_RECORD_BYTES];
            dumpBb = ByteBuffer.wrap(dumpFrameBuf).order(ByteOrder.LITTLE_ENDIAN);
        }

        BufferedWriter traceOut = null;
        StringBuilder traceLineSb = null;
        boolean traceHasEmitted = false;
        double lastTraceT = 0.0;
        if (traceCfg != null) {
            if (traceCfg.outPath.getParent() != null) {
                Files.createDirectories(traceCfg.outPath.getParent());
            }
            traceOut = Files.newBufferedWriter(traceCfg.outPath, StandardCharsets.US_ASCII);
            traceLineSb = new StringBuilder(1024);
            writeTraceCsvHeader(traceOut);
        }

        try {
            if (bgRefEnabled && !isSixTracker
                && resolveParallelFlag("replay.parallel.bgref", replayThreads >= 3)) {
                causalBgWorker = new CausalBgWorker(bgRef, bgRefLatencyS);
            }
            if (parallelSwap) {
                swapWorker = new SwapObserverWorker();
                swapThread = new Thread(swapWorker, "replay-swap-observer");
                swapThread.setDaemon(true);
                swapThread.start();
            }

            final RecordLayout hrLayout = pre.layout;
            final int recBytes = hrLayout.recordBytes;
            final int chunkFrames = 4096;
            byte[] chunk = new byte[chunkFrames * recBytes];
            try (BufferedInputStream bis = new BufferedInputStream(new FileInputStream(slimebinPath.toFile()), 1 << 20)) {
                byte[] skipHdr = new byte[HEADER_BYTES];
                if (readFully(bis, skipHdr, 0, HEADER_BYTES) != HEADER_BYTES) {
                    throw new IOException("Short header in Pass 2");
                }

                ImuPacketHistory packets = new ImuPacketHistory(hrLayout);
                int fIdx = 0;
                while (fIdx < pre.nTotal) {
                    int batch = Math.min(chunkFrames, pre.nTotal - fIdx);
                    int toRead = batch * recBytes;
                    if (readFully(bis, chunk, 0, toRead) != toRead) {
                        throw new IOException("Unexpected EOF in Pass 2 at frame " + fIdx);
                    }
                    ByteBuffer bb = ByteBuffer.wrap(chunk, 0, toRead).order(ByteOrder.LITTLE_ENDIAN);

                    for (int b = 0; b < batch; b++, fIdx++) {
                        packets.accept(bb, b * recBytes);
                        if (fIdx % stride != 0) continue;
                        if (causalBgWorker != null) causalBgWorker.await();
                        int base = b * recBytes;
                        replayedFrames++;

                        long nowNs = bb.getLong(base);
                        lastNowNs = nowNs;
                        double tS = (nowNs - pre.t0Ns) * 1e-9;
                        double dtS = (replayedFrames == 1) ? 0.0 : Math.max(0.0, tS - lastTS);
                        lastTS = tS;

                        int flags = bb.getInt(base + 16);
                        int rc = bb.getInt(base + 20);
                        boolean hmdConn = (flags & (1 << 12)) != 0;
                        // Matched dual-sink frames span capture and solve up to the apply frame.
                        // Keep skeleton updates and LegTweaks live. This is separate from pauseTracking.
                        boolean autoMountApplied = false;
                        if (!sharkOff && autoMountIndex < autoMountWindows.size()) {
                            while (autoMountIndex < autoMountWindows.size()
                                && fIdx >= autoMountWindows.get(autoMountIndex)[1]) {
                                autoMountApplied = fIdx == autoMountWindows.get(autoMountIndex)[1];
                                autoMountIndex++;
                            }
                            boolean paused = autoMountIndex < autoMountWindows.size()
                                && fIdx >= autoMountWindows.get(autoMountIndex)[0];
                            if (paused != autoMountPaused) {
                                mgr.setPausedForAutoBone(paused);
                                autoMountPaused = paused;
                            }
                        }

                        if (replayedFrames == 1) {
                            prevRc = rc;
                            curPsi = pre.segPsi.getOrDefault(rc, identityPsi);
                            for (int j = 0; j < N_IMUS; j++) {
                                curCosPsi[j] = Math.cos(curPsi[j]);
                                curSinPsi[j] = Math.sin(curPsi[j]);
                                polQWf36[j * 4 + 0] = 0.0;
                                polQWf36[j * 4 + 1] = Math.sin(0.5 * curPsi[j]);
                                polQWf36[j * 4 + 2] = 0.0;
                                polQWf36[j * 4 + 3] = Math.cos(0.5 * curPsi[j]);
                            }
                        } else if (rc != prevRc) {
                            if (ignoreYawResets && isYawOnlyTransition(resetEventLists, prevRc, rc)) {
                                ignoredYawResetCount++;
                                ignoreYawActive = true;
                                double[] prevFilePsi = pre.segPsi.getOrDefault(prevRc, identityPsi);
                                boolean[] prevFilePsiOk = pre.segPsiValid.get(prevRc);
                                for (int j = 0; j < N_IMUS; j++) {
                                    if (hasPrevFileQ[j] && !ignoreYawPending[j]) {
                                        ignoreYawPending[j] = true;
                                        ignoreYawPendingFromPsi[j] = prevFilePsi[j];
                                        ignoreYawPendingFromPsiValid[j] = (prevFilePsiOk != null && prevFilePsiOk[j]);
                                    }
                                }
                                prevRc = rc;
                            } else {
                            if (ignoreYawResets && ignoreYawActive) {
                                ignoreYawActive = false;
                                Arrays.fill(ignoreYawUndoRad, 0.0);
                                Arrays.fill(ignoreYawUndoDeg, 0.0);
                                Arrays.fill(ignoreYawCosHalf, 1.0);
                                Arrays.fill(ignoreYawSinHalf, 0.0);
                                Arrays.fill(ignoreYawPending, false);
                                Arrays.fill(hasPrevFileQ, false);
                            }
                            RcTransition matchedTr = findTransitionForRc(pre.transitions, prevRc, rc);
                            String rType = (matchedTr != null) ? matchedTr.type : "yaw";
                            String rSrc = (matchedTr != null) ? matchedTr.source : "unknown";

                            if (prevRc == 0 && seg0UHat == null) {
                                seg0UHat = snapshotAllEdges(strap);
                            }

                            HeadingActuator.HeadingSnapshot preSnap = ah.getLastSnapshot();
                            double[] preApp = new double[N_IMUS];
                            double[] preTgt = new double[N_IMUS];
                            ah.getAppliedYawDegCopy(preApp);
                            ah.getTargetYawDegCopy(preTgt);

                            ResetEval re = new ResetEval();
                            re.frameIdx = (matchedTr != null) ? matchedTr.frameIdx : fIdx;
                            re.tS = (matchedTr != null) ? matchedTr.tS : tS;
                            re.rcOld = prevRc;
                            re.rcNew = rc;
                            re.type = rType;
                            re.source = rSrc;
                            re.preState = preSnap.getState();
                            System.arraycopy(preApp, 0, re.preApp, 0, N_IMUS);
                            System.arraycopy(preTgt, 0, re.preTgt, 0, N_IMUS);
                            re.uprightWalkDurationS = segUprightWalkS;
                            if (matchedTr != null && matchedTr.hasTrueFix) {
                                System.arraycopy(matchedTr.trueFixDeg, 0, re.preTrueFix, 0, N_IMUS);
                                re.hasTrueFix = true;
                                double sumZ = 0.0, sumA = 0.0;
                                int harmed = 0;
                                for (int k : activeSlots) {
                                    double ez = Math.abs(IkMath.INSTANCE.wrapDeg(re.preTrueFix[k]));
                                    double ea = Math.abs(IkMath.INSTANCE.wrapDeg(preApp[k] - re.preTrueFix[k]));
                                    sumZ += ez;
                                    sumA += ea;
                                    if (ea > ez + 1.5) harmed++;
                                }
                                re.zeroMaeActiveDeg = sumZ / activeSlots.length;
                                re.appMaeActiveDeg = sumA / activeSlots.length;
                                re.deltaMaeActiveDeg = re.appMaeActiveDeg - re.zeroMaeActiveDeg;
                                re.nHarmedSlots = harmed;

                                double sumZ7 = 0.0, sumA7 = 0.0;
                                int cnt7 = 0;
                                for (int k : activeSlots) {
                                    if (k <= 6) {
                                        sumZ7 += Math.abs(IkMath.INSTANCE.wrapDeg(re.preTrueFix[k]));
                                        sumA7 += Math.abs(IkMath.INSTANCE.wrapDeg(preApp[k] - re.preTrueFix[k]));
                                        cnt7++;
                                    }
                                }
                                if (cnt7 > 0) {
                                    re.zeroMae7ActiveDeg = sumZ7 / cnt7;
                                    re.appMae7ActiveDeg = sumA7 / cnt7;
                                }

                                if (segUprightWalkS >= 30.0
                                    && !"PAUSED_POSTURE".equals(re.preState)
                                    && !"WARMING".equals(re.preState)
                                    && re.appMaeActiveDeg > 6.0) {
                                    anomalies.add(new Anomaly(
                                        "RESET_RESIDUAL_HIGH", re.tS, re.tS, -1, re.appMaeActiveDeg,
                                        String.format("rc %d->%d (%s) appMAE=%.2f deg > 6.0 deg (zeroMAE=%.2f deg, walk=%.1fs)",
                                            prevRc, rc, rType, re.appMaeActiveDeg, re.zeroMaeActiveDeg, segUprightWalkS)
                                    ));
                                }
                            }

                            frontEndBus.resetContinuity();
                            postureState.onPauseOrRecenter();
                            polMon.onFullReset();
                            if ("full".equalsIgnoreCase(rType) || "mounting".equalsIgnoreCase(rType)) {
                                ah.setCalibratedMountingMode(autoMountApplied);
                                if (bgRefEnabled) {
                                    bgRef.setCalibratedMountingMode(autoMountApplied);
                                }
                                onlineMounting.setCalibratedMountingMode(autoMountApplied);
                                sharedRing.onFullOrMountingReset();
                                strap.onMountingOrFullReset(skel);
                                if ("full".equalsIgnoreCase(rType)) {
                                    ah.onFullReset();
                                    if (bgRefEnabled) {
                                        bgRef.onFullReset();
                                    }
                                    shiftDet.onFullReset();
                                    if (!skel.getLocalizer().getEnabled()) {
                                        skel.getLegTweaks().resetFloorLevel();
                                    }
                                } else {
                                    ah.onMountingReset();
                                    if (bgRefEnabled) {
                                        bgRef.onMountingReset();
                                    }
                                    shiftDet.onMountingReset();
                                }
                                spine.reset();
                                onlineMounting.reset();
                                if (bgRefEnabled) {
                                    bgRef.setOmYawCompRad7(-1, null);
                                    bgRefHasOmYc = false;
                                }
                                if (parallelSwap) {
                                    swapStartNs = 0L;
                                    swapLastIngestNs = 0L;
                                    SwapMsg rMsg = swapWorker.borrow();
                                    rMsg.kind = SwapMsg.KIND_RESET;
                                    rMsg.outFrameIdx = replayedFrames - 1;
                                    swapWorker.submit(rMsg);
                                }
                                swapMon.reset();
                                skel.getLegTweaks().resetBuffer();
                            } else {
                                sharedRing.onYawResetOrRecenter();
                                strap.onYawReset(OnlineTrackerPositionEstimator.RESET_WARMUP_S);
                                ah.onYawReset();
                                if (bgRefEnabled) {
                                    bgRef.onYawReset();
                                }
                                onlineMounting.onYawReset(true);
                                boolean hasOmYcRst = yawGaugeLedger.getHasNonZeroComp();
                                if (bgRefEnabled) {
                                    bgRef.setOmYawCompFromLedger(bgRef.getCurrentRc(), yawGaugeLedger);
                                    bgRefHasOmYc = hasOmYcRst;
                                }
                                shiftDet.onYawReset();
                                skel.getLegTweaks().resetBuffer();
                            }

                            for (int e = 0; e < TOTAL_EDGE_SLOTS; e++) {
                                if (!strap.isEdgeGreen(e)) {
                                    prevEdgeGreen[e] = false;
                                }
                            }
                            if (!strap.isLockedGreen()) {
                                lockedBaseCaptured = false;
                            }

                            HeadingActuator.HeadingSnapshot postSnap = ah.getLastSnapshot();
                            double[] postApp = new double[N_IMUS];
                            double[] postTgt = new double[N_IMUS];
                            ah.getAppliedYawDegCopy(postApp);
                            ah.getTargetYawDegCopy(postTgt);
                            double maxPA = 0.0, maxPT = 0.0;
                            for (int k : activeSlots) {
                                maxPA = Math.max(maxPA, Math.abs(postApp[k]));
                                maxPT = Math.max(maxPT, Math.abs(postTgt[k]));
                            }
                            re.postAppMaxDeg = maxPA;
                            re.postTgtMaxDeg = maxPT;
                            resetEvals.add(re);

                            for (EventTracker et : eventTrackers) {
                                if ("reset_manual".equals(et.row.category) && Math.abs(et.row.startS - re.tS) <= 0.35) {
                                    et.matchedReset = re;
                                }
                                if (et.started && !et.finished) {
                                    et.inHoldNow = false;
                                    System.arraycopy(postApp, 0, et.holdEntryApp, 0, N_IMUS);
                                }
                            }

                            Arrays.fill(burstSeenSince1Hz, false);
                            prevRc = rc;
                            curPsi = pre.segPsi.getOrDefault(rc, identityPsi);
                            for (int j = 0; j < N_IMUS; j++) {
                                curCosPsi[j] = Math.cos(curPsi[j]);
                                curSinPsi[j] = Math.sin(curPsi[j]);
                                polQWf36[j * 4 + 0] = 0.0;
                                polQWf36[j * 4 + 1] = Math.sin(0.5 * curPsi[j]);
                                polQWf36[j * 4 + 2] = 0.0;
                                polQWf36[j * 4 + 3] = Math.cos(0.5 * curPsi[j]);
                            }
                            nextInferS = tS + 3.5;
                            segUprightWalkS = 0.0;
                            hasPrevFrameApp = false;
                            }
                        }

                        boolean recPause = (flags & HR_FLAG_PAUSE_TRACKING) != 0;
                        if (recPause != curPause) {
                            if (parallelSwap) {
                                swapWorker.awaitIdle();
                                swapLastIngestNs = 0L;
                            }
                            if (recPause) {
                                skel.setPauseTracking(true, "replay");
                                recenterGuard.reset();
                                frontEndBus.resetContinuity();
                                sharedRing.onPauseOrUnpause();
                                postureState.onPauseOrRecenter();
                                polMon.onPauseTracking();
                                shiftDet.onResetOrPause();
                                swapMon.setPausedForTracking(true);
                                if (parallelSwap && swapWorker != null) {
                                    swapWorker.workerRing.onPauseOrUnpause();
                                    swapWorker.swapMon.setPausedForTracking(true);
                                }
                                ah.onPauseTrackingChanged(true);
                                if (bgRefEnabled) {
                                    bgRef.setPausedForTrackingState(true);
                                }
                            } else {
                                skel.setPauseTracking(false, "replay");
                                sharedRing.onPauseOrUnpause();
                                shiftDet.onUnpauseTracking();
                                swapMon.onUnpauseTracking();
                                if (parallelSwap && swapWorker != null) {
                                    swapWorker.workerRing.onPauseOrUnpause();
                                    swapWorker.swapMon.onUnpauseTracking();
                                }
                                dtS = 0.0;
                                nextInferS = tS + 3.5;
                                nextSwapEvalS = tS + 5.0;
                            }
                            curPause = recPause;
                        }
                        if (legTweaksEnabled && dtS > 0.0 && dtS < 0.25) {
                            skel.getLegTweaks().setStepDtOverrideForTest((float) dtS);
                        }

                        if (!onlineMounting.getEnabled()) {
                            if (yawGaugeLedger.getHasNonZeroComp()) {
                                yawGaugeLedger.onFullOrMountingReset(false, false);
                            }
                            if (bgRefEnabled && bgRefHasOmYc) {
                                bgRef.setOmYawCompRad7(-1, null);
                                bgRefHasOmYc = false;
                            }
                        }

                        // Native devices
                        int hOff = base + hrLayout.nativeOff(0);
                        float hpx = bb.getFloat(hOff), hpy = bb.getFloat(hOff + 4), hpz = bb.getFloat(hOff + 8);
                        float hqx = bb.getFloat(hOff + 12), hqy = bb.getFloat(hOff + 16), hqz = bb.getFloat(hOff + 20), hqw = bb.getFloat(hOff + 24);
                        float hAge = bb.getFloat(hOff + hrLayout.nativeAgeOff);
                        if (hasAutomountWindows) {
                            hmdPos3[0] = hpx; hmdPos3[1] = hpy; hmdPos3[2] = hpz;
                            hmdRot4[0] = hqx; hmdRot4[1] = hqy; hmdRot4[2] = hqz; hmdRot4[3] = hqw;
                        }

                        normQuatXyzwInto(hqx, hqy, hqz, hqw, qScratch);
                        float hnx = qScratch[0], hny = qScratch[1], hnz = qScratch[2], hnw = qScratch[3];
                        setTrackerPose(headTracker, hpx, hpy, hpz, hnw, hnx, hny, hnz, hmdConn, hAge, nowNs);
                        if (hrLayout.isV2) setTrackerOptical(headTracker, bb, hOff, hrLayout, flags, 0);
                        double hmdAgeMs = hmdConn ? observedAgeMs(hAge) : 1e9;

                        boolean swapHasL = false;
                        float swapLhX = 0f, swapLhY = 0f, swapLhZ = 0f;
                        if (lHandTracker != null) {
                            boolean lc = (flags & (1 << 13)) != 0;
                            int lOff = base + hrLayout.nativeOff(1);
                            float lpx = bb.getFloat(lOff), lpy = bb.getFloat(lOff + 4), lpz = bb.getFloat(lOff + 8);
                            float lAge = bb.getFloat(lOff + hrLayout.nativeAgeOff);
                            normQuatXyzwInto(bb.getFloat(lOff + 12), bb.getFloat(lOff + 16), bb.getFloat(lOff + 20), bb.getFloat(lOff + 24), qScratch);
                            if (hrLayout.isV2 && (flags & (1 << (HR_FLAG_OPTICAL_OPENVR_BASE + 1))) != 0) {
                                rightMultiplyHalfHorizontalXyzwInPlace(qScratch);
                            }
                            setTrackerPose(lHandTracker, lpx, lpy, lpz,
                                qScratch[3], qScratch[0], qScratch[1], qScratch[2], lc, lAge, nowNs);
                            if (hrLayout.isV2) setTrackerOptical(lHandTracker, bb, lOff, hrLayout, flags, 1);
                            if (lc) {
                                swapHasL = true;
                                swapLhX = lpx; swapLhY = lpy; swapLhZ = lpz;
                            }
                        }
                        boolean swapHasR = false;
                        float swapRhX = 0f, swapRhY = 0f, swapRhZ = 0f;
                        if (rHandTracker != null) {
                            boolean rcHand = (flags & (1 << 14)) != 0;
                            int rOff = base + hrLayout.nativeOff(2);
                            float rpx = bb.getFloat(rOff), rpy = bb.getFloat(rOff + 4), rpz = bb.getFloat(rOff + 8);
                            float rAge = bb.getFloat(rOff + hrLayout.nativeAgeOff);
                            normQuatXyzwInto(bb.getFloat(rOff + 12), bb.getFloat(rOff + 16), bb.getFloat(rOff + 20), bb.getFloat(rOff + 24), qScratch);
                            if (hrLayout.isV2 && (flags & (1 << (HR_FLAG_OPTICAL_OPENVR_BASE + 2))) != 0) {
                                rightMultiplyHalfHorizontalXyzwInPlace(qScratch);
                            }
                            setTrackerPose(rHandTracker, rpx, rpy, rpz,
                                qScratch[3], qScratch[0], qScratch[1], qScratch[2], rcHand, rAge, nowNs);
                            if (hrLayout.isV2) setTrackerOptical(rHandTracker, bb, rOff, hrLayout, flags, 2);
                            if (rcHand) {
                                swapHasR = true;
                                swapRhX = rpx; swapRhY = rpy; swapRhZ = rpz;
                            }
                        }

                        // 9 IMUs
                        boolean anyActiveImuStale = !hmdConn || (hmdAgeMs > 50.0);
                        int polConnMask = 0;
                        int polFreshMask = 0;
                        final boolean polActive = polMon.getEnabled();
                        for (int j = 0; j < N_IMUS; j++) {
                            int o = base + hrLayout.imuOff(j);
                            float qrx = bb.getFloat(o + 0), qry = bb.getFloat(o + 4), qrz = bb.getFloat(o + 8), qrw = bb.getFloat(o + 12);
                            float qax = bb.getFloat(o + 16), qay = bb.getFloat(o + 20), qaz = bb.getFloat(o + 24), qaw = bb.getFloat(o + 28);
                            float ax = bb.getFloat(o + 32), ay = bb.getFloat(o + 36), az = bb.getFloat(o + 40);
                            float iAge = bb.getFloat(o + hrLayout.imuAgeOff);
                            float iAccAge = hrLayout.isV2 ? bb.getFloat(o + hrLayout.imuAccelAgeOff) : Float.NaN;
                            boolean iConn = (flags & (1 << (15 + j))) != 0;

                            if (hasAutomountWindows) {
                                qRaw9x4[j * 4 + 0] = qrx; qRaw9x4[j * 4 + 1] = qry; qRaw9x4[j * 4 + 2] = qrz; qRaw9x4[j * 4 + 3] = qrw;
                                aRaw9x3[j * 3 + 0] = ax;  aRaw9x3[j * 3 + 1] = ay;  aRaw9x3[j * 3 + 2] = az;
                            }

                            double qrN2 = (double) qrx * qrx + (double) qry * qry + (double) qrz * qrz + (double) qrw * qrw;
                            boolean qRawValid = Double.isFinite(qrN2) && qrN2 > 1e-12;
                            boolean aRawValid = Float.isFinite(ax) && Float.isFinite(ay) && Float.isFinite(az);
                            normQuatXyzwInto(qrx, qry, qrz, qrw, qScratch);
                            float rnx = qScratch[0], rny = qScratch[1], rnz = qScratch[2], rnw = qScratch[3];

                            int qOffPol = j * 4;
                            int aOffPol = j * 3;
                            polQRaw36[qOffPol + 0] = rnx;
                            polQRaw36[qOffPol + 1] = rny;
                            polQRaw36[qOffPol + 2] = rnz;
                            polQRaw36[qOffPol + 3] = rnw;
                            if (qRawValid && aRawValid) {
                                IkMath.rotateVecByQuatInto(-rnx, -rny, -rnz, rnw, ax, ay, az, polRot3);
                                polASens27[aOffPol + 0] = polRot3[0];
                                polASens27[aOffPol + 1] = polRot3[1];
                                polASens27[aOffPol + 2] = polRot3[2];
                            } else {
                                polASens27[aOffPol + 0] = 0.0;
                                polASens27[aOffPol + 1] = 0.0;
                                polASens27[aOffPol + 2] = 0.0;
                            }

                            boolean activeImu = !isSixTracker || (j != 1 && j != 7 && j != 8);
                            double ageVal = iConn ? observedAgeMs(iAge) : 1e9;
                            double accAgeVal = hrLayout.isV2 ? (iConn ? observedAgeMs(iAccAge) : 1e9) : ageVal;
                            if (activeImu && iConn) {
                                polConnMask |= (1 << j);
                                double polLimit = IkDefaults.hardPacketAgeMs(imuSkel[j]);
                                if (qRawValid && aRawValid && ageVal <= polLimit && accAgeVal <= polLimit) {
                                    polFreshMask |= (1 << j);
                                }
                            }
                            if (activeImu && (!iConn || ageVal > 50.0)) {
                                anyActiveImuStale = true;
                            }

                            int polOp = polActive ? polMon.getResolvedOp(j) : 0;
                            boolean polTrusted = !polActive || polMon.isSlotTrusted(j);
                            double cp = curCosPsi[j];
                            double sp = curSinPsi[j];
                            double awx, awy, awz;
                            if (polOp == 0) {
                                awx = cp * ax + sp * az;
                                awy = ay;
                                awz = -sp * ax + cp * az;
                            } else {
                                IkDefaults.applyRzInto(
                                    polOp,
                                    polASens27[aOffPol + 0], polASens27[aOffPol + 1], polASens27[aOffPol + 2],
                                    polCand3, 0
                                );
                                IkMath.rotateVecByQuatInto(rnx, rny, rnz, rnw, polCand3[0], polCand3[1], polCand3[2], polRot3);
                                double rx = polRot3[0], ry = polRot3[1], rz = polRot3[2];
                                awx = cp * rx + sp * rz;
                                awy = ry;
                                awz = -sp * rx + cp * rz;
                            }
                            aWorld[aOffPol + 0] = awx;
                            aWorld[aOffPol + 1] = awy;
                            aWorld[aOffPol + 2] = awz;

                            normQuatXyzwInto(qax, qay, qaz, qaw, qScratch);
                            float anx = qScratch[0], any = qScratch[1], anz = qScratch[2], anw = qScratch[3];
                            if (ignoreYawResets) {
                                double qaN2 = (double) qax * qax + (double) qay * qay + (double) qaz * qaz + (double) qaw * qaw;
                                boolean qAdjValid = Double.isFinite(qaN2) && qaN2 > 1e-12;
                                if (ignoreYawPending[j] && iConn && qRawValid && qAdjValid) {
                                    double dtGap = tS - prevFileT[j];
                                    double[] curFilePsi = pre.segPsi.getOrDefault(rc, identityPsi);
                                    boolean[] curFilePsiOk = pre.segPsiValid.get(rc);
                                    double dPsiStep;
                                    if (dtGap > 1.0 && ignoreYawPendingFromPsiValid[j] && curFilePsiOk != null && curFilePsiOk[j]) {
                                        dPsiStep = wrapRad(ignoreYawPendingFromPsi[j] - curFilePsi[j]);
                                    } else {
                                        dPsiStep = computeIgnoredYawStepRad(
                                            prevFileQRaw[qOffPol + 0], prevFileQRaw[qOffPol + 1], prevFileQRaw[qOffPol + 2], prevFileQRaw[qOffPol + 3],
                                            prevFileQAdj[qOffPol + 0], prevFileQAdj[qOffPol + 1], prevFileQAdj[qOffPol + 2], prevFileQAdj[qOffPol + 3],
                                            rnx, rny, rnz, rnw,
                                            anx, any, anz, anw,
                                            ignoreYawPendingFromPsi[j]
                                        );
                                    }
                                    double newUndo = wrapRad(ignoreYawUndoRad[j] + dPsiStep);
                                    ignoreYawUndoRad[j] = newUndo;
                                    ignoreYawUndoDeg[j] = newUndo * RAD_TO_DEG;
                                    ignoreYawCosHalf[j] = Math.cos(0.5 * newUndo);
                                    ignoreYawSinHalf[j] = Math.sin(0.5 * newUndo);
                                    ignoreYawPending[j] = false;
                                }
                                if (iConn && qRawValid && qAdjValid && !ignoreYawPending[j]) {
                                    prevFileQRaw[qOffPol + 0] = rnx;
                                    prevFileQRaw[qOffPol + 1] = rny;
                                    prevFileQRaw[qOffPol + 2] = rnz;
                                    prevFileQRaw[qOffPol + 3] = rnw;
                                    prevFileQAdj[qOffPol + 0] = anx;
                                    prevFileQAdj[qOffPol + 1] = any;
                                    prevFileQAdj[qOffPol + 2] = anz;
                                    prevFileQAdj[qOffPol + 3] = anw;
                                    prevFileT[j] = tS;
                                    hasPrevFileQ[j] = true;
                                }
                                if (ignoreYawActive && Math.abs(ignoreYawUndoRad[j]) > 1e-9) {
                                    double cw = ignoreYawCosHalf[j];
                                    double cy = ignoreYawSinHalf[j];
                                    double nw = cw * anw - cy * any;
                                    double nx = cw * anx + cy * anz;
                                    double ny = cw * any + cy * anw;
                                    double nz = cw * anz - cy * anx;
                                    normQuatXyzwInto((float) nx, (float) ny, (float) nz, (float) nw, qScratch);
                                    anx = qScratch[0]; any = qScratch[1]; anz = qScratch[2]; anw = qScratch[3];
                                }
                            }
                            if (parallelSwap) {
                                swapQAdjNorm36[qOffPol + 0] = anx;
                                swapQAdjNorm36[qOffPol + 1] = any;
                                swapQAdjNorm36[qOffPol + 2] = anz;
                                swapQAdjNorm36[qOffPol + 3] = anw;
                                swapIAge9[j] = iAge;
                            }
                            IkMath.INSTANCE.quatToMat3(anx, any, anz, anw, rAdj, j * 9);

                            if (hrLayout.isV2) {
                                setImuTracker(imuSkel[j], anw, anx, any, anz,
                                    (float) awx, (float) awy, (float) awz, iConn, iAge, iAccAge, nowNs);
                            } else {
                                setImuTracker(imuSkel[j], anw, anx, any, anz,
                                    (float) awx, (float) awy, (float) awz, iConn, iAge, nowNs);
                            }
                            if (imuSkel[j].getAccelPolarityOp() != polOp) imuSkel[j].setAccelPolarityOp(polOp);
                            if (imuSkel[j].getAccelPolarityTrusted() != polTrusted) imuSkel[j].setAccelPolarityTrusted(polTrusted);

                            if (hrLayout.isV2) {
                                setImuTracker(imuRaw[j], rnw, rnx, rny, rnz,
                                    ax, ay, az, iConn, iAge, iAccAge, nowNs);
                            } else {
                                setImuTracker(imuRaw[j], rnw, rnx, rny, rnz,
                                    ax, ay, az, iConn, iAge, nowNs);
                            }
                        }

                        if (isSixTracker) {
                            System.arraycopy(aWorld, 0, aWorld, 3, 3);
                            System.arraycopy(rAdj, 0, rAdj, 9, 9);
                            for (int slotAbs : ABSENT_6T_ARMS) {
                                Arrays.fill(aWorld, slotAbs * 3, slotAbs * 3 + 3, 0.0);
                                Arrays.fill(rAdj, slotAbs * 9, slotAbs * 9 + 9, 0.0);
                                rAdj[slotAbs * 9 + 0] = 1.0;
                                rAdj[slotAbs * 9 + 4] = 1.0;
                                rAdj[slotAbs * 9 + 8] = 1.0;
                            }
                        }

                        // Feed active calib_automount windows (~50 Hz)
                        for (AutomountState am : automountStates.values()) {
                            if (tS >= am.tStartRun && tS <= am.row.endS + 0.02) {
                                am.feedFrame(tS, connMaskMount, qRaw9x4, aRaw9x3, hmdPos3, hmdRot4);
                            } else if (!am.solved && tS > am.row.endS + 0.02) {
                                am.finish(slimebinPath, strap, activeSlots, pre);
                            }
                        }

                        // 1. HmdRecenterGuard
                        boolean stab;
                        HmdRecenterGuard.Event recEv = HmdRecenterGuard.Event.NONE;
                        if (!sharkOff && !curPause) {
                            boolean wasStab = recenterGuard.isStabilizing();
                            recEv = recenterGuard.update(headTracker, rawBodyList, nowNs, lHandTracker, rHandTracker);
                            if (recEv == HmdRecenterGuard.Event.HMD_LOST) hmdLostEvents++;
                            else if (recEv == HmdRecenterGuard.Event.STALL_HOLD) stallHoldEvents++;
                            else if (recEv == HmdRecenterGuard.Event.GLITCH_HOLD) glitchHoldEvents++;

                            if (recEv == HmdRecenterGuard.Event.RECENTER_SHIFT) {
                                double dYawDeg = recenterGuard.getLastDeltaYawRad() * RAD_TO_DEG;
                                RecenterLogEntry rle = new RecenterLogEntry();
                                rle.frameIdx = fIdx;
                                rle.tS = tS;
                                rle.deltaYawDeg = dYawDeg;
                                rle.totalShiftDeg = recenterGuard.getTotalShiftDeg();
                                recenterTriggers.add(rle);

                                anomalies.add(new Anomaly(
                                    "FALSE_RECENTER", tS, tS, -1, dYawDeg,
                                    String.format("HmdRecenterGuard fired RECENTER_SHIFT dYaw=%.2f deg at frame %d", dYawDeg, fIdx)
                                ));

                                frontEndBus.resetContinuity();
                                sharedRing.onYawResetOrRecenter();
                                postureState.onPauseOrRecenter();
                                polMon.onFullReset();
                                strap.onYawReset(HmdRecenterGuard.RETURN_DEBOUNCE_S);
                                ah.onHmdRecenterShift();
                                if (bgRefEnabled) {
                                    bgRef.onRecenterShift();
                                }
                                shiftDet.onPlayspaceYawShift();
                                onlineMounting.onYawOrRecenterPause();
                            } else if (recEv != HmdRecenterGuard.Event.NONE && !wasStab) {
                                frontEndBus.resetContinuity();
                                sharedRing.onPauseOrUnpause();
                                postureState.onPauseOrRecenter();
                                polMon.onPauseTracking();
                                strap.onYawReset(HmdRecenterGuard.RETURN_DEBOUNCE_S);
                                onlineMounting.onYawOrRecenterPause();
                            } else if (recenterGuard.isStabilizing() && !wasStab) {
                                frontEndBus.resetContinuity();
                                sharedRing.onPauseOrUnpause();
                                postureState.onPauseOrRecenter();
                                polMon.onPauseTracking();
                                onlineMounting.onYawOrRecenterPause();
                            }
                            stab = recenterGuard.isStabilizing();
                        } else {
                            stab = false;
                        }
                        if (bgRefEnabled) {
                            bgRef.setHmdStabilizingState(stab);
                            bgRef.setPausedForTrackingState(curPause);
                        }

                        // The HMD guard above still runs while Auto-Mount owns the pre-pose loop.
                        boolean runPrePose = !sharkOff && !curPause && !autoMountPaused;
                        // 2. FrontEndSignalBus + PostureAndStandingState + TrackerAccelPolarityMonitor
                        //    + OnlineTrackerPositionEstimator + HeadingActuator + OnlineMounting + BgRef
                        if (runPrePose && !stab) {
                            frontEndBus.updateFromSkeleton(skel, nowNs);
                            mgr.onSensorBindingsChanged(frontEndBus.getSlotChangedMask());
                            sharedRing.ingestFromSkeleton(skel, nowNs);
                            postureState.updateFromSkeleton(skel, nowNs, frontEndBus, sharedRing);
                            if (polActive) {
                                int polChangedMask = polMon.ingestDirect(
                                    nowNs,
                                    polQRaw36, polASens27, polFreshMask, polConnMask,
                                    polQWf36, polConnMask, frontEndBus
                                );
                                if (polChangedMask != 0) {
                                    boolean sepWaist = !isSixTracker && ((flags & (1 << 15)) != 0) && ((flags & (1 << 16)) != 0);
                                    for (int j = 0; j < N_IMUS; j++) {
                                        if ((polChangedMask & (1 << j)) == 0) continue;
                                        int newOp = polMon.getResolvedOp(j);
                                        boolean newTrusted = polMon.isSlotTrusted(j);
                                        if (imuSkel[j].getAccelPolarityOp() != newOp) imuSkel[j].setAccelPolarityOp(newOp);
                                        if (imuSkel[j].getAccelPolarityTrusted() != newTrusted) imuSkel[j].setAccelPolarityTrusted(newTrusted);
                                        int aOffPol = j * 3;
                                        double cp = curCosPsi[j], sp = curSinPsi[j];
                                        double awxNew, awyNew, awzNew;
                                        if (newOp == 0) {
                                            int oPol = base + hrLayout.imuOff(j);
                                            double ax0 = (double) bb.getFloat(oPol + 32);
                                            double ay0 = (double) bb.getFloat(oPol + 36);
                                            double az0 = (double) bb.getFloat(oPol + 40);
                                            awxNew = cp * ax0 + sp * az0;
                                            awyNew = ay0;
                                            awzNew = -sp * ax0 + cp * az0;
                                        } else {
                                            int qOffPol = j * 4;
                                            IkDefaults.applyRzInto(
                                                newOp,
                                                polASens27[aOffPol + 0], polASens27[aOffPol + 1], polASens27[aOffPol + 2],
                                                polCand3, 0
                                            );
                                            IkMath.rotateVecByQuatInto(
                                                polQRaw36[qOffPol + 0], polQRaw36[qOffPol + 1], polQRaw36[qOffPol + 2], polQRaw36[qOffPol + 3],
                                                polCand3[0], polCand3[1], polCand3[2], polRot3
                                            );
                                            awxNew = cp * polRot3[0] + sp * polRot3[2];
                                            awyNew = polRot3[1];
                                            awzNew = -sp * polRot3[0] + cp * polRot3[2];
                                        }
                                        aWorld[aOffPol + 0] = awxNew;
                                        aWorld[aOffPol + 1] = awyNew;
                                        aWorld[aOffPol + 2] = awzNew;
                                        if (j == 0 && isSixTracker) {
                                            aWorld[3] = awxNew;
                                            aWorld[4] = awyNew;
                                            aWorld[5] = awzNew;
                                        }
                                        if (hrLayout.isV2) {
                                            long savedAccTick = (long) VH_TRACKER_LAST_ACCEL_TICK.getVolatile(imuSkel[j]);
                                            long savedAccWall = (long) VH_TRACKER_LAST_ACCEL_WALL_TICK.getVolatile(imuSkel[j]);
                                            MH_TRACKER_SET_ACC.invokeExact(imuSkel[j], (float) awxNew, (float) awyNew, (float) awzNew);
                                            VH_TRACKER_LAST_ACCEL_WALL_TICK.setVolatile(imuSkel[j], savedAccWall);
                                            VH_TRACKER_LAST_ACCEL_TICK.setVolatile(imuSkel[j], savedAccTick);
                                        } else {
                                            MH_TRACKER_SET_ACC.invokeExact(imuSkel[j], (float) awxNew, (float) awyNew, (float) awzNew);
                                        }
                                        frontEndBus.resetSlot(j);
                                        if (j == 0 && !sepWaist) {
                                            frontEndBus.resetSlot(1);
                                        }
                                        strap.resetEdgesTouchingSlot(j, true);
                                        Map<String, Object> pt = new LinkedHashMap<>();
                                        pt.put("t_s", round3(tS));
                                        pt.put("slot", j);
                                        pt.put("name", IMU_NAMES[j]);
                                        pt.put("op", newOp);
                                        pt.put("label", IkDefaults.rzLabel(newOp));
                                        pt.put("stage", polMon.getStage(j));
                                        pt.put("trusted", newTrusted);
                                        polTransitions.add(pt);
                                    }
                                    strap.bumpMountEpochForPolarityFix();
                                    ah.onMountingReset(false);
                                    if (bgRefEnabled) {
                                        bgRef.onMountingReset(false);
                                        bgRefHasOmYc = false;
                                    }
                                    sharedRing.onPolarityChanged();
                                    int polQMask = 0;
                                    for (int j = 0; j < N_IMUS; j++) {
                                        if (!polMon.isSlotTrusted(j)) polQMask |= (1 << j);
                                    }
                                    swapMon.setQuarantinedSlotMask(polQMask);
                                    if (parallelSwap) {
                                        swapStartNs = 0L;
                                        swapLastIngestNs = 0L;
                                        SwapMsg rMsg = swapWorker.borrow();
                                        rMsg.kind = SwapMsg.KIND_RESET;
                                        rMsg.outFrameIdx = replayedFrames - 1;
                                        swapWorker.submit(rMsg);
                                    }
                                    swapMon.reset();
                                    onlineMounting.onYawOrRecenterPause();
                                    for (int e = 0; e < TOTAL_EDGE_SLOTS; e++) {
                                        if (!strap.isEdgeGreen(e)) prevEdgeGreen[e] = false;
                                    }
                                    if (!strap.isLockedGreen()) lockedBaseCaptured = false;
                                }
                            }

                            long updatesBefore = strap.getNUpdates();
                            strap.updateFromSkeleton(skel, nowNs, frontEndBus, postureState);
                            long updatesDelta = strap.getNUpdates() - updatesBefore;

                            if (anyActiveImuStale && updatesDelta > 0) {
                                for (EventTracker et : eventTrackers) {
                                    if (tS >= et.row.startS && tS <= et.row.endS && "safety_wifi_dropout".equals(et.row.category)) {
                                        et.staleSvfUpdateIncrements += updatesDelta;
                                    }
                                }
                            }

                            ah.ingestPreHeadingFromSkeleton(skel, nowNs, frontEndBus, postureState);
                            onlineMounting.stepFromBus(nowNs, frontEndBus, postureState, ah);

                            BackgroundReferenceEstimator.BackgroundReferenceResult bgRes = null;
                            if (bgRefEnabled) {
                                mgr.beforeBackgroundIngest();
                                bgRef.ingestFromSkeleton(skel, nowNs, strap.getHasCleanReset(), false);
                                if (tS >= nextBgSolveS) {
                                    while (nextBgSolveS <= tS) {
                                        nextBgSolveS += BackgroundReferenceEstimator.STRIDE_S;
                                    }
                                    if (causalBgWorker != null) {
                                        causalBgWorker.dispatch(nowNs);
                                        if (bgRefLatencyS <= 0.0) causalBgWorker.await();
                                    } else {
                                        bgRef.solveWindowSyncForReplay(nowNs, bgRefLatencyS);
                                    }
                                }
                                bgRef.advanceReplayPublish(nowNs);
                                bgRes = bgRef.getLatestResult();
                                if (bgRes.valid) {
                                    if (bgRes.solveSeq != lastBgPubSeq) {
                                        lastBgPubSeq = bgRes.solveSeq;
                                        bgPubSeqCount++;
                                        int bodyObsMask = 0;
                                        for (int bk = 0; bk < 7; bk++) {
                                            if (bgRes.obsState[bk] != BackgroundReferenceEstimator.OBS_UNOBSERVABLE) {
                                                bodyObsMask |= (1 << bk);
                                            }
                                        }
                                        if ((bodyObsMask & 0x7F) != 0) bgBodyPubCount++;
                                        if ((bgRes.armCtrlActiveMask & 1) != 0) bgArmPubL++;
                                        if ((bgRes.armCtrlActiveMask & 2) != 0) bgArmPubR++;
                                    }
                                    mgr.acceptBackgroundResult(bgRes);
                                } else {
                                    bgRes = null;
                                }
                                BackgroundReferenceEstimator.LyingArmResult lyingRes = bgRef.getLatestLyingArmResult();
                                if (lyingRes != null && lyingRes.valid && lyingRes.solveSeq != lastBgLyingPubSeq) {
                                    lastBgLyingPubSeq = lyingRes.solveSeq;
                                    long sSeqL = lyingRes.sideSeq(0);
                                    long sSeqR = lyingRes.sideSeq(1);
                                    boolean freshL = (lyingRes.activeMask & 1) != 0 && sSeqL != lastBgLyingSideSeqL;
                                    boolean freshR = (lyingRes.activeMask & 2) != 0 && sSeqR != lastBgLyingSideSeqR;
                                    if (freshL) {
                                        lastBgLyingSideSeqL = sSeqL;
                                        bgLyingArmPubL++;
                                    }
                                    if (freshR) {
                                        lastBgLyingSideSeqR = sSeqR;
                                        bgLyingArmPubR++;
                                    }
                                    if (freshL || freshR) {
                                        bgLyingArmPubSeqCount++;
                                    }
                                }
                            }
                            ah.stepHeading(bgRes, bgRef.getSimTimeSec(nowNs), dtS);
                        }
                        if (runPrePose) {
                            if (!stab) {
                                shiftDet.stepFromSharedRing(sharedRing, postureState, nowNs);
                            } else {
                                shiftDet.onResetOrPause();
                            }
                        }
                        if (runPrePose && !stab) {
                            if (parallelSwap) {
                                if (swapLastIngestNs == 0L || (nowNs - swapLastIngestNs) >= swapMinDtNs) {
                                    if (swapStartNs == 0L) swapStartNs = nowNs;
                                    swapLastIngestNs = nowNs;
                                    SwapMsg sMsg = swapWorker.borrow();
                                    sMsg.kind = SwapMsg.KIND_INGEST;
                                    sMsg.nowNs = nowNs;
                                    sMsg.tSec = (nowNs - swapStartNs) * 1e-9;
                                    sMsg.hasWaist = !isSixTracker && ((flags & (1 << 15)) != 0) && ((flags & (1 << 16)) != 0);
                                    sMsg.phX = hpx; sMsg.phY = hpy; sMsg.phZ = hpz;
                                    sMsg.qhX = hnx; sMsg.qhY = hny; sMsg.qhZ = hnz; sMsg.qhW = hnw;
                                    int cMask = 0;
                                    int fMask = 0;
                                    int pOkMask = 0x1FF;
                                    for (int j = 0; j < N_IMUS; j++) {
                                        boolean activeImu = !isSixTracker || (j != 1 && j != 7 && j != 8);
                                        boolean iConn = (flags & (1 << (15 + j))) != 0;
                                        int qOff = j * 4;
                                        int aOff = j * 3;
                                        if (activeImu && iConn) {
                                            cMask |= (1 << j);
                                            if (polActive && !polMon.isSlotTrusted(j)) {
                                                pOkMask &= ~(1 << j);
                                            }
                                            float iAge = swapIAge9[j];
                                            if (observedAgeMs(iAge) <= 100.0) {
                                                fMask |= (1 << j);
                                            }
                                            sMsg.qRaw36[qOff + 0] = swapQAdjNorm36[qOff + 0];
                                            sMsg.qRaw36[qOff + 1] = swapQAdjNorm36[qOff + 1];
                                            sMsg.qRaw36[qOff + 2] = swapQAdjNorm36[qOff + 2];
                                            sMsg.qRaw36[qOff + 3] = swapQAdjNorm36[qOff + 3];
                                            sMsg.aRaw27[aOff + 0] = (float) aWorld[aOff + 0];
                                            sMsg.aRaw27[aOff + 1] = (float) aWorld[aOff + 1];
                                            sMsg.aRaw27[aOff + 2] = (float) aWorld[aOff + 2];
                                        } else {
                                            sMsg.qRaw36[qOff + 0] = 0f;
                                            sMsg.qRaw36[qOff + 1] = 0f;
                                            sMsg.qRaw36[qOff + 2] = 0f;
                                            sMsg.qRaw36[qOff + 3] = 1f;
                                            sMsg.aRaw27[aOff + 0] = 0f;
                                            sMsg.aRaw27[aOff + 1] = 0f;
                                            sMsg.aRaw27[aOff + 2] = 0f;
                                        }
                                    }
                                    sMsg.connMask = cMask;
                                    sMsg.freshMask = fMask;
                                    sMsg.polOkMask = pOkMask;
                                    sMsg.hasL = swapHasL;
                                    sMsg.lhX = swapLhX; sMsg.lhY = swapLhY; sMsg.lhZ = swapLhZ;
                                    sMsg.hasR = swapHasR;
                                    sMsg.rhX = swapRhX; sMsg.rhY = swapRhY; sMsg.rhZ = swapRhZ;
                                    swapWorker.submit(sMsg);
                                }
                                if (tS >= nextSwapEvalS) {
                                    while (nextSwapEvalS <= tS) {
                                        nextSwapEvalS += 5.0;
                                    }
                                    // Preserve IkHeadingManager.evaluateLiveAlertsNow -> buildSnapshot -> ah.refreshSnapshot() parity
                                    ah.refreshSnapshot();
                                    SwapMsg eMsg = swapWorker.borrow();
                                    eMsg.kind = SwapMsg.KIND_EVAL;
                                    eMsg.outFrameIdx = replayedFrames - 1;
                                    eMsg.tSec = nowNs * 1e-9;
                                    eMsg.floorY = (double) skel.getLegTweaks().getFloorLevel();
                                    swapWorker.submit(eMsg);
                                }
                            } else {
                                if (tS >= nextSwapEvalS) {
                                    while (nextSwapEvalS <= tS) {
                                        nextSwapEvalS += 5.0;
                                    }
                                    IkHeadingManager.IkStatusSnapshot swapAlertSnap = mgr.evaluateLiveAlertsNow(nowNs);
                                    if (swapAlertSnap.getLiveSwap().getActive()) {
                                        everSwapActive = true;
                                    }
                                }
                            }
                        }

                        // 3. Synchronous 3.5 s worker cadence
                        HeadingActuator.HeadingSnapshot curAhSnap = ah.getLastSnapshot();
                        boolean ranInferThisFrame = false;
                        if (runPrePose && tS >= nextInferS) {
                            while (nextInferS <= tS) {
                                nextInferS += 3.5;
                            }
                            ah.runFastObserverCycleOnce(true);
                            curAhSnap = ah.refreshSnapshot();
                            ranInferThisFrame = true;
                        }

                        // 4. Skeleton transforms -> Downstream IkHeadingManager -> AnalyticalSmoothSpine -> ComputedTrackers -> LegTweaks
                        if (!curPause) {
                            MH_SKEL_UPDATE_TRANSFORMS.invokeExact(skel);
                            if (!sharkOff) {
                                mgr.applyAutoHeadingDownstream(nowNs);
                            }
                            skel.updateBones();
                            if (enforceConstraints) {
                                skel.getHeadBone().updateWithConstraints(false);
                            }
                            if (!sharkOff) {
                                mgr.applySpineIk(nowNs);
                                if (enforceConstraints && mgr.didSpineIkModifyBones()) {
                                    skel.getHeadBone().updateWithConstraints(false);
                                }
                            }
                            MH_SKEL_UPDATE_COMPUTED_TRACKERS.invokeExact(skel);
                            if (legTweaksEnabled) {
                                skel.getLegTweaks().tweakLegs();
                            }
                        }

                        // Track OnlineMounting, SeatedDrift & SessionShift stats
                        onlineMounting.copyOffsetsDeg(dumpMountDeg7);
                        for (int mk = 0; mk < N_MOUNT_SLOTS; mk++) {
                            if (Float.isFinite(dumpMountDeg7[mk])) {
                                maxAbsMountOffsetDeg = Math.max(maxAbsMountOffsetDeg, Math.abs(dumpMountDeg7[mk]));
                            }
                        }
                        SeatedLyingDriftEstimator.SeatedDriftTelemetry seatedTel = seatedDrift.getLatestTelemetry();
                        if (seatedTel.getSeatedPostureActive()) seatedPostureActiveTicks++;
                        if (seatedTel.getActiveSeatedCount() > maxActiveSeatedCount) {
                            maxActiveSeatedCount = seatedTel.getActiveSeatedCount();
                        }
                        long[] blk5Arr = seatedTel.getBlk5AdmittedCount();
                        long[] vetoArr = seatedTel.getStftVetoCount();
                        double[] sAppArr = seatedTel.getAppliedSeatedDeg();
                        double[] sEstArr = seatedTel.getEstDriftDpm();
                        double[] sBpcbArr = seatedTel.getBPcbNormDpm();
                        for (int sk : activeSlots) {
                            if (blk5Arr != null && sk < blk5Arr.length && blk5Arr[sk] > maxBlk5AdmittedCount) {
                                maxBlk5AdmittedCount = blk5Arr[sk];
                            }
                            if (vetoArr != null && sk < vetoArr.length && vetoArr[sk] > maxStftVetoCount) {
                                maxStftVetoCount = vetoArr[sk];
                            }
                            if (sAppArr != null && sk < sAppArr.length && Double.isFinite(sAppArr[sk])) {
                                maxAbsAppliedSeatedDeg = Math.max(maxAbsAppliedSeatedDeg, Math.abs(sAppArr[sk]));
                            }
                            if (sEstArr != null && sk < sEstArr.length && Double.isFinite(sEstArr[sk])) {
                                maxAbsEstDriftDpm = Math.max(maxAbsEstDriftDpm, Math.abs(sEstArr[sk]));
                            }
                            if (sBpcbArr != null && sk < sBpcbArr.length && Double.isFinite(sBpcbArr[sk])) {
                                maxBPcbNormDpm = Math.max(maxBPcbNormDpm, sBpcbArr[sk]);
                            }
                        }
                        boolean shiftDetectedNow = shiftDet.getShiftDetected();
                        if (shiftDetectedNow) everShiftDetected = true;
                        boolean swapActiveNow = parallelSwap ? false : (swapMon.getActiveAlert() != null);

                        // 5. Pose Integrity check
                        double frameMaxStretchMm = 0.0;
                        int frameNans = 0;
                        if (dumpOut != null) {
                            Arrays.fill(cachedDumpPosValid18, false);
                        }
                        for (int bIdx = 0; bIdx < checkedBones.length; bIdx++) {
                            Bone bone = checkedBones[bIdx];
                            Vector3 headP = bone.getPosition();
                            Vector3 tailP = bone.getTailPosition();
                            float hx = headP.getX(), hy = headP.getY(), hz = headP.getZ();
                            float tx = tailP.getX(), ty = tailP.getY(), tz = tailP.getZ();
                            if (dumpOut != null) {
                                int dIdx = checkedToDumpIdx[bIdx];
                                int pOff = dIdx * 6;
                                cachedDumpPos18x6[pOff + 0] = hx;
                                cachedDumpPos18x6[pOff + 1] = hy;
                                cachedDumpPos18x6[pOff + 2] = hz;
                                cachedDumpPos18x6[pOff + 3] = tx;
                                cachedDumpPos18x6[pOff + 4] = ty;
                                cachedDumpPos18x6[pOff + 5] = tz;
                                cachedDumpPosValid18[dIdx] = true;
                            }
                            if (!Float.isFinite(hx) || !Float.isFinite(hy) || !Float.isFinite(hz)
                                || !Float.isFinite(tx) || !Float.isFinite(ty) || !Float.isFinite(tz)) {
                                frameNans++;
                            } else {
                                float dx = tx - hx, dy = ty - hy, dz = tz - hz;
                                double len = Math.sqrt((double) dx * dx + (double) dy * dy + (double) dz * dz);
                                double stretchMm = Math.abs(len - expectedBoneLens[bIdx]) * 1000.0;
                                if (stretchMm > frameMaxStretchMm) frameMaxStretchMm = stretchMm;
                            }
                        }
                        spine.copyLatestDeltas(spineDeltas12);
                        double frameMaxSpineDeg = 0.0;
                        for (int sIdx = 0; sIdx < SPINE_OUT_DIM; sIdx++) {
                            float v = spineDeltas12[sIdx];
                            if (!Float.isFinite(v)) {
                                frameNans++;
                            } else if (sIdx % 3 == 0) {
                                frameMaxSpineDeg = Math.max(frameMaxSpineDeg, Math.abs(v * RAD_TO_DEG));
                            }
                        }
                        if (frameMaxStretchMm > globalMaxBoneStretchMm) globalMaxBoneStretchMm = frameMaxStretchMm;
                        globalNanCount += frameNans;

                        float curFloorGain = spine.getCurrentFloorTransitionGain();
                        double shinStretchL = Math.abs(skel.getLeftLowerLegBone().getLength() - expectedLeftShinBoneLen) * 1000.0;
                        double shinStretchR = Math.abs(skel.getRightLowerLegBone().getLength() - expectedRightShinBoneLen) * 1000.0;
                        if (shinStretchL > 0.01 || shinStretchR > 0.01) {
                            anomalies.add(new Anomaly("POSE_INTEGRITY", tS, tS, -1, Math.max(shinStretchL, shinStretchR),
                                String.format("Shin bone length mutated: L=%.5fm (exp %.5fm), R=%.5fm (exp %.5fm)",
                                    skel.getLeftLowerLegBone().getLength(), expectedLeftShinBoneLen,
                                    skel.getRightLowerLegBone().getLength(), expectedRightShinBoneLen)));
                        }
                        if (frameNans > 0 || frameMaxStretchMm > 0.01) {
                            anomalies.add(new Anomaly("POSE_INTEGRITY", tS, tS, -1, frameMaxStretchMm,
                                String.format("nans=%d, maxStretch=%.4f mm", frameNans, frameMaxStretchMm)));
                        }

                        // Slip triggers & GREEN tracking
                        for (int e = 0; e < TOTAL_EDGE_SLOTS; e++) {
                            if (!activeEdgeFlags[e]) continue;
                            boolean isSlip = strap.isEdgeSuspectedSlip(e);
                            if (isSlip && !prevEdgeSlip[e]) {
                                SlipEventEntry se = new SlipEventEntry();
                                se.tS = tS;
                                se.edgeIdx = e;
                                se.edgeName = allEdgeDefs[e].getName();
                                slipEvents.add(se);
                                for (EventTracker et : eventTrackers) {
                                    if (tS >= et.row.startS && tS <= et.row.endS) {
                                        et.nSlipTriggers++;
                                    }
                                }
                            }
                            prevEdgeSlip[e] = isSlip;

                            boolean isGr = strap.isEdgeGreen(e) && !strap.isEdgeVerifying(e);
                            if (isGr && !prevEdgeGreen[e]) {
                                strap.copyEdgeU(e, greenBaseUHat[e]);
                            }
                            prevEdgeGreen[e] = isGr;
                        }
                        if (Double.isNaN(tAllGreenS) && strap.isAllGreen() && !strap.anyActiveEdgeVerifying()) {
                            tAllGreenS = tS;
                        }

                        // Online closure drop
                        boolean dumpUAlreadyPopulated = false;
                        if (frontEndBus.getSvfUsableSlotMask() != 0 && !anyActiveImuStale && (strap.isAllGreen() || tS >= 0.5 * pre.durationS)) {
                            double[] aF = frontEndBus.getAF();
                            double[] kF = frontEndBus.getKF();
                            boolean shareDumpU = (dumpOut != null);
                            for (int e = 0; e < TOTAL_EDGE_SLOTS; e++) {
                                if (!activeEdgeFlags[e]) {
                                    if (shareDumpU && e < OnlineTrackerPositionEstimator.NUM_EDGES) {
                                        strap.copyEdgeU(e, dumpUEdges8[e]);
                                    }
                                    continue;
                                }
                                int p = edgeParentIdx[e];
                                int c = edgeChildIdx[e];
                                double[] uArr = (shareDumpU && e < OnlineTrackerPositionEstimator.NUM_EDGES) ? dumpUEdges8[e] : tmpU6;
                                strap.copyEdgeU(e, uArr);
                                double u0 = uArr[0], u1 = uArr[1], u2 = uArr[2], u3 = uArr[3], u4 = uArr[4], u5 = uArr[5];
                                for (int row = 0; row < 3; row++) {
                                    double y = aF[c * 3 + row] - aF[p * 3 + row];
                                    int pRow = p * 9 + row * 3;
                                    int cRow = c * 9 + row * 3;
                                    double pred = (kF[pRow] * u0 + kF[pRow + 1] * u1 + kF[pRow + 2] * u2)
                                        - (kF[cRow] * u3 + kF[cRow + 1] * u4 + kF[cRow + 2] * u5);
                                    double err = y - pred;
                                    closureR0[e] += y * y;
                                    closureR1[e] += err * err;
                                }
                            }
                            if (shareDumpU) dumpUAlreadyPopulated = true;
                            closureCount++;
                        }

                        ah.getAppliedYawDegCopy(curAppBuf9);
                        ah.getTargetYawDegCopy(curTgtBuf9);
                        double[] curApp = curAppBuf9;
                        double[] curTgt = curTgtBuf9;
                        String curState = curAhSnap.getState();

                        for (int k : activeSlots) {
                            globalMaxAppliedYawDeg = Math.max(globalMaxAppliedYawDeg, Math.abs(curApp[k]));
                        }
                        if (!"PAUSED_POSTURE".equals(curState) && !"WARMING".equals(curState)
                            && curAhSnap.getUprightFrac() >= 0.45 && dtS > 0.0 && dtS < 0.25) {
                            segUprightWalkS += dtS;
                        }

                        fillHighConfSlew(ah, frameHighConfBuf7, frameBurstBuf);
                        boolean[] frameBurst = frameBurstBuf;
                        for (int k = 0; k < N_IMUS; k++) {
                            if (frameBurst[k]) burstSeenSince1Hz[k] = true;
                        }

                        // 6. Full-Stream 1 Hz Ring Anomaly Scanner
                        if (tS >= next1HzScanS) {
                            next1HzScanS = tS + 1.0;

                            if ("PAUSED_POSTURE".equals(curState)) {
                                if (!inNonUprightHold) {
                                    inNonUprightHold = true;
                                    holdEntryTGlobal = tS;
                                    System.arraycopy(curApp, 0, holdEntryAppGlobal, 0, N_IMUS);
                                } else {
                                    double maxHoldD = 0.0;
                                    int maxSlot = -1;
                                    for (int k : activeSlots) {
                                        double d = Math.abs(IkMath.INSTANCE.wrapDeg(curApp[k] - holdEntryAppGlobal[k]));
                                        if (d > maxHoldD) {
                                            maxHoldD = d;
                                            maxSlot = k;
                                        }
                                    }
                                    if (maxHoldD > 0.5) {
                                        if (Double.isNaN(nonUpPullStartS)) {
                                            nonUpPullStartS = tS;
                                            nonUpPullMax = maxHoldD;
                                            nonUpPullSlot = maxSlot;
                                        }
                                        nonUpPullEndS = tS;
                                        if (maxHoldD > nonUpPullMax) {
                                            nonUpPullMax = maxHoldD;
                                            nonUpPullSlot = maxSlot;
                                        }
                                    } else if (!Double.isNaN(nonUpPullStartS)) {
                                        anomalies.add(new Anomaly(
                                            "NON_UPRIGHT_PULL", nonUpPullStartS, nonUpPullEndS, nonUpPullSlot, nonUpPullMax,
                                            String.format("|dApp|=%.3f deg > 0.5 deg during PAUSED_POSTURE (holdEntry=%.1fs)", nonUpPullMax, holdEntryTGlobal)
                                        ));
                                        nonUpPullStartS = Double.NaN;
                                    }
                                }
                            } else {
                                inNonUprightHold = false;
                                if (!Double.isNaN(nonUpPullStartS)) {
                                    anomalies.add(new Anomaly(
                                        "NON_UPRIGHT_PULL", nonUpPullStartS, nonUpPullEndS, nonUpPullSlot, nonUpPullMax,
                                        String.format("|dApp|=%.3f deg > 0.5 deg during PAUSED_POSTURE", nonUpPullMax)
                                    ));
                                    nonUpPullStartS = Double.NaN;
                                }
                            }

                            int rSlot = ring1HzWrite % ring1HzCap;
                            ring1HzT[rSlot] = tS;
                            ring1HzRc[rSlot] = rc;
                            ring1HzState[rSlot] = curState;
                            System.arraycopy(curApp, 0, ring1HzApp[rSlot], 0, N_IMUS);
                            System.arraycopy(frameBurst, 0, ring1HzBurstAtTick[rSlot], 0, N_IMUS);
                            System.arraycopy(burstSeenSince1Hz, 0, ring1HzBurstInStep[rSlot], 0, N_IMUS);
                            Arrays.fill(burstSeenSince1Hz, false);
                            for (int e = 0; e < TOTAL_EDGE_SLOTS; e++) {
                                boolean gr = strap.isEdgeActive(e) && strap.isEdgeGreen(e) && !strap.isEdgeVerifying(e);
                                ring1HzGreen[rSlot][e] = gr;
                                if (gr) strap.copyEdgeU(e, ring1HzUHat[rSlot][e]);
                            }
                            ring1HzWrite++;
                            if (ring1HzCount < ring1HzCap) ring1HzCount++;

                            if (!"PAUSED_POSTURE".equals(curState) && ring1HzCount >= 4) {
                                boolean flaggedThisTick = false;
                                int maxLag = Math.min(10, ring1HzCount - 1);
                                for (int lag = 3; lag <= maxLag && !flaggedThisTick; lag++) {
                                    int backSlot = (ring1HzWrite - 1 - lag + ring1HzCap * 4) % ring1HzCap;
                                    if (ring1HzRc[backSlot] != rc) break;
                                    if ("PAUSED_POSTURE".equals(ring1HzState[backSlot])) continue;
                                    double winDtS = tS - ring1HzT[backSlot];
                                    if (winDtS < 3.0) continue;

                                    for (int k : activeSlots) {
                                        double dYaw = Math.abs(IkMath.INSTANCE.wrapDeg(curApp[k] - ring1HzApp[backSlot][k]));
                                        if (dYaw <= 3.0) continue;

                                        boolean anyBurstInWindow = ring1HzBurstAtTick[backSlot][k];
                                        if (!anyBurstInWindow) {
                                            for (int m = 1; m <= lag; m++) {
                                                int midSlot = (backSlot + m) % ring1HzCap;
                                                if (ring1HzBurstInStep[midSlot][k] || ring1HzBurstAtTick[midSlot][k]) {
                                                    anyBurstInWindow = true;
                                                    break;
                                                }
                                            }
                                        }

                                        double rateDegPerS = dYaw / winDtS;
                                        double rateThresh = anyBurstInWindow ? 2.00 : 0.65;
                                        if (rateDegPerS > rateThresh) {
                                            anomalies.add(new Anomaly(
                                                "SUDDEN_TARGET_JUMP", ring1HzT[backSlot], tS, k, dYaw,
                                                String.format("Slot %s slewed %.2f deg in %.2f s (%.2f deg/s > %.2f deg/s, anyBurst=%s)",
                                                    IMU_NAMES[k], dYaw, winDtS, rateDegPerS, rateThresh, anyBurstInWindow)
                                            ));
                                            flaggedThisTick = true;
                                            break;
                                        }
                                    }
                                }
                            }

                            List<String> slipList = strap.getLastSnapshot().getSuspectedSlipEdges();
                            if (!slipList.isEmpty()) {
                                anomalies.add(new Anomaly(
                                    "STRAP_SLIP_OR_DRIFT", tS, tS, -1, slipList.size(),
                                    "suspectedSlipEdges=" + slipList
                                ));
                            }
                            if (strap.isLockedGreen()) {
                                if (!lockedBaseCaptured) {
                                    lockedBaseCaptured = true;
                                    for (int e = 0; e < TOTAL_EDGE_SLOTS; e++) {
                                        if (strap.isEdgeActive(e)) strap.copyEdgeU(e, greenBaseUHat[e]);
                                    }
                                } else {
                                    for (int e = 0; e < TOTAL_EDGE_SLOTS; e++) {
                                        if (!strap.isEdgeActive(e) || !strap.isEdgeGreen(e)) continue;
                                        strap.copyEdgeU(e, tmpU6);
                                        double dp = normDiff3(tmpU6, 0, greenBaseUHat[e], 0);
                                        double dc = normDiff3(tmpU6, 3, greenBaseUHat[e], 3);
                                        double dCm = Math.max(dp, dc) * 100.0;
                                        if (dCm > 3.0) {
                                            anomalies.add(new Anomaly(
                                                "STRAP_SLIP_OR_DRIFT", tS, tS, -1, dCm,
                                                String.format("Edge %s drifted %.2f cm > 3.0 cm after LOCKED_GREEN",
                                                    OnlineTrackerPositionEstimator.Companion.getALL_EDGES()[e].getName(), dCm)
                                            ));
                                            System.arraycopy(tmpU6, 0, greenBaseUHat[e], 0, 6);
                                        }
                                    }
                                }
                            } else {
                                lockedBaseCaptured = false;
                                if (ring1HzCount >= 11) {
                                    int backSlot = (ring1HzWrite - 11 + ring1HzCap * 4) % ring1HzCap;
                                    if (ring1HzRc[backSlot] == rc) {
                                        for (int e = 0; e < TOTAL_EDGE_SLOTS; e++) {
                                            if (ring1HzGreen[rSlot][e] && ring1HzGreen[backSlot][e]) {
                                                double dp = normDiff3(ring1HzUHat[rSlot][e], 0, ring1HzUHat[backSlot][e], 0);
                                                double dc = normDiff3(ring1HzUHat[rSlot][e], 3, ring1HzUHat[backSlot][e], 3);
                                                double dCm = Math.max(dp, dc) * 100.0;
                                                if (dCm > 3.0) {
                                                    anomalies.add(new Anomaly(
                                                        "STRAP_SLIP_OR_DRIFT", ring1HzT[backSlot], tS, -1, dCm,
                                                        String.format("Edge %s jumped %.2f cm in %.1f s after GREEN",
                                                            OnlineTrackerPositionEstimator.Companion.getALL_EDGES()[e].getName(),
                                                            dCm, tS - ring1HzT[backSlot])
                                                    ));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // 7. Update all EventTrackers covering [start_s, end_s]
                        for (EventTracker et : eventTrackers) {
                            if (et.finished) continue;
                            if (tS < et.row.startS) continue;
                            if (tS > et.row.endS + 1e-6) {
                                finalizeEventWindow(et, strap, recenterTriggers);
                                continue;
                            }

                            if (!et.started) {
                                et.started = true;
                                System.arraycopy(curApp, 0, et.startApp, 0, N_IMUS);
                                System.arraycopy(curTgt, 0, et.startTgt, 0, N_IMUS);
                                et.startState = curState;
                                System.arraycopy(curTgt, 0, et.onsetTgt, 0, N_IMUS);
                                et.hasOnsetTgt = true;
                                if ("PAUSED_POSTURE".equals(curState)) {
                                    et.enteredHold = true;
                                    et.inHoldNow = true;
                                    et.holdEntryT = tS;
                                    System.arraycopy(curApp, 0, et.holdEntryApp, 0, N_IMUS);
                                }
                            }

                            et.maxBoneStretchMm = Math.max(et.maxBoneStretchMm, frameMaxStretchMm);
                            et.nanCount += frameNans;
                            et.maxSpineDeltaDeg = Math.max(et.maxSpineDeltaDeg, frameMaxSpineDeg);
                            et.minFloorGain = Math.min(et.minFloorGain, curFloorGain);
                            et.maxFloorGain = Math.max(et.maxFloorGain, curFloorGain);

                            if (recEv == HmdRecenterGuard.Event.RECENTER_SHIFT) {
                                et.nRecenterTriggers++;
                            }

                            if (anyActiveImuStale) {
                                et.nStaleFrames++;
                                if (hasPrevFrameApp) {
                                    for (int k : activeSlots) {
                                        double ds = Math.abs(IkMath.INSTANCE.wrapDeg(curApp[k] - prevFrameApp[k]));
                                        if (ds > et.maxStaleSlewDeg) et.maxStaleSlewDeg = ds;
                                    }
                                }
                            }

                            for (int k : activeSlots) {
                                et.maxAppDeltaDeg = Math.max(et.maxAppDeltaDeg,
                                    Math.abs(IkMath.INSTANCE.wrapDeg(curApp[k] - et.startApp[k])));
                                et.maxTgtDeltaDeg = Math.max(et.maxTgtDeltaDeg,
                                    Math.abs(IkMath.INSTANCE.wrapDeg(curTgt[k] - et.startTgt[k])));
                                et.maxAbsTgtDeg = Math.max(et.maxAbsTgtDeg, Math.abs(curTgt[k]));
                            }
                            if ("E106".equals(et.row.eventId) && (tS >= 6525.0 && tS <= 6558.0 || tS >= 6608.0 && tS <= 6621.0)) {
                                et.maxQuietRShinTgtDeg = Math.max(et.maxQuietRShinTgtDeg, Math.abs(curTgt[6]));
                            }

                            if ("PAUSED_POSTURE".equals(curState)) {
                                if (!et.enteredHold) {
                                    et.enteredHold = true;
                                    et.holdEntryT = tS;
                                }
                                if (!et.inHoldNow) {
                                    et.inHoldNow = true;
                                    System.arraycopy(curApp, 0, et.holdEntryApp, 0, N_IMUS);
                                }
                                for (int k : activeSlots) {
                                    et.maxPostHoldExcursionDeg = Math.max(et.maxPostHoldExcursionDeg,
                                        Math.abs(IkMath.INSTANCE.wrapDeg(curApp[k] - et.holdEntryApp[k])));
                                    et.maxHoldTargetDiffDeg = Math.max(et.maxHoldTargetDiffDeg,
                                        Math.abs(IkMath.INSTANCE.wrapDeg(curTgt[k] - curApp[k])));
                                }
                            } else {
                                et.inHoldNow = false;
                                if (!et.enteredHold) {
                                    for (int k : activeSlots) {
                                        et.maxOnsetToHoldExcursionDeg = Math.max(et.maxOnsetToHoldExcursionDeg,
                                            Math.abs(IkMath.INSTANCE.wrapDeg(curApp[k] - et.startApp[k])));
                                    }
                                }
                            }

                            if (ranInferThisFrame) {
                                if (!"PAUSED_POSTURE".equals(curState) && !"WARMING".equals(curState)) {
                                    et.minUprightFrac = Math.min(et.minUprightFrac, curAhSnap.getUprightFrac());
                                    et.sumUprightFrac += curAhSnap.getUprightFrac();
                                    et.nUprightCycles++;
                                }
                                if (Double.isNaN(et.wakeDtS) && et.hasOnsetTgt && !"PAUSED_POSTURE".equals(curState) && !"WARMING".equals(curState)) {
                                    for (int k : activeSlots) {
                                        if (Math.abs(IkMath.INSTANCE.wrapDeg(curTgt[k] - et.onsetTgt[k])) >= 1.0) {
                                            et.wakeDtS = tS - et.row.startS;
                                            break;
                                        }
                                    }
                                }
                                if (et.hasPrevCycle) {
                                    et.maxHeadTurnChestDeltaDeg = Math.max(et.maxHeadTurnChestDeltaDeg,
                                        Math.abs(IkMath.INSTANCE.wrapDeg(curTgt[2] - et.prevCycleTgt[2])));
                                    for (int k : activeSlots) {
                                        et.maxTgtJumpCycleDeg = Math.max(et.maxTgtJumpCycleDeg,
                                            Math.abs(IkMath.INSTANCE.wrapDeg(curTgt[k] - et.prevCycleTgt[k])));
                                    }
                                }
                                System.arraycopy(curTgt, 0, et.prevCycleTgt, 0, N_IMUS);
                                et.hasPrevCycle = true;

                                if ("E171".equals(et.row.eventId) && tS >= 3078.0 && ("CORRECTING".equals(curState) || "MONITORING".equals(curState))) {
                                    et.spike51MinOri0Deg = 0.0;
                                    et.hasSpike51Sample = true;
                                }
                                if ("E165".equals(et.row.eventId) && tS >= 1800.0 && curAhSnap.getSvfBandOk()) {
                                    double dCh = curAhSnap.getSvfObsDeg()[2];
                                    if (Math.abs(dCh) > 0.001) {
                                        et.svfChSum += dCh;
                                        et.svfChSqSum += dCh * dCh;
                                        et.svfChCount++;
                                    }
                                }
                            }

                            if ("E170".equals(et.row.eventId)) et.endLShApp = curApp[5];
                            if ("E173".equals(et.row.eventId)) et.endLThApp = curApp[3];
                            if ("E142".equals(et.row.eventId) && tS <= 75.0 && ah.isCalLocked()) {
                                et.calChLockedByEnd = true;
                            }

                            System.arraycopy(curApp, 0, et.endApp, 0, N_IMUS);
                            System.arraycopy(curTgt, 0, et.endTgt, 0, N_IMUS);
                            et.endNGreen = strap.nGreenEdges();
                            for (int e = 0; e < OnlineTrackerPositionEstimator.NUM_EDGES; e++) {
                                strap.copyEdgeU(e, tmpU6);
                                System.arraycopy(tmpU6, 0, et.endUHat, e * 6, 6);
                            }
                            double[] uChTmp = new double[6];
                            if (strap.isEdgeActive(1)) {
                                strap.copyEdgeU(1, uChTmp);
                                et.endUChY = uChTmp[4];
                            } else if (strap.isEdgeActive(EDGE_HIP_CHEST_DIRECT)) {
                                strap.copyEdgeU(EDGE_HIP_CHEST_DIRECT, uChTmp);
                                et.endUChY = uChTmp[4];
                            }
                            strap.copyEdgeU(2, uChTmp);
                            et.endULthY = uChTmp[4];
                            strap.copyEdgeU(3, uChTmp);
                            et.endURthY = uChTmp[4];
                            et.calChYawAtEnd = 0.0;
                            if (!"E142".equals(et.row.eventId)) {
                                et.calChLockedByEnd = ah.isCalLocked();
                            }
                            if ("E124".equals(et.row.eventId)) {
                                double[] uNom4 = new double[6], uNom5 = new double[6];
                                strap.copyEdgePrior(4, uNom4);
                                strap.copyEdgePrior(5, uNom5);
                                double[] u4 = new double[6], u5 = new double[6];
                                strap.copyEdgeU(4, u4);
                                strap.copyEdgeU(5, u5);
                                double sh4 = Math.max(0.0, (uNom4[4] - u4[4]) * 100.0);
                                double sh5 = Math.max(0.0, (uNom5[4] - u5[4]) * 100.0);
                                et.maxEivShrinkCm = Math.max(sh4, sh5);
                            }
                        }

                        if (dumpOut != null) {
                            OnlineTrackerPositionEstimator.StrapSnapshot curStrapSnap = strap.getLastSnapshot();
                            if (curStrapSnap != cachedStrapSnap) {
                                cachedStrapSnap = curStrapSnap;
                                Arrays.fill(cachedEdgeMinEig9, 0.0);
                                for (OnlineTrackerPositionEstimator.EdgeStatusSnapshot es : curStrapSnap.getEdges()) {
                                    Integer idx = edgeNameToIdx.get(es.getName());
                                    if (idx != null && idx >= 0 && idx < TOTAL_EDGE_SLOTS) {
                                        cachedEdgeMinEig9[idx] = es.getMinEig();
                                    }
                                }
                            }
                            writeLivePoseFrame(
                                dumpBb, dumpFrameBuf, dumpOut,
                                tS, fIdx, rc, dumpBones, skel,
                                cachedDumpPos18x6, cachedDumpPosValid18,
                                computedLegTrackers5, computedLegBones5,
                                curApp, curTgt, curState,
                                spine, strap, ah, curAhSnap, recenterGuard, curFloorGain,
                                onlineMounting, seatedTel,
                                shiftDetectedNow, swapActiveNow,
                                dumpUEdges8, dumpUAlreadyPopulated,
                                cachedEdgeMinEig9, dumpMountDeg7,
                                dumpSvfInfo9,
                                ignoreYawActive ? ignoreYawUndoDeg : null
                            );
                        }

                        if (traceOut != null && tS >= traceCfg.startS && tS <= traceCfg.endS) {
                            if (!traceHasEmitted || (tS - lastTraceT) >= traceCfg.minStepS - 1e-6) {
                                writeTraceCsvRow(
                                    traceOut, traceLineSb,
                                    tS, fIdx, rc, hnx, hny, hnz, hnw, hpy,
                                    ah, strap, bgRef, bgRefEnabled,
                                    rAdj, curApp, activeEdgeFlags, edgeParentIdx, edgeChildIdx
                                );
                                lastTraceT = tS;
                                traceHasEmitted = true;
                            }
                        }

                        System.arraycopy(curApp, 0, prevFrameApp, 0, N_IMUS);
                        hasPrevFrameApp = true;
                    }
                }
            }

            if (!Double.isNaN(nonUpPullStartS)) {
                anomalies.add(new Anomaly(
                    "NON_UPRIGHT_PULL", nonUpPullStartS, nonUpPullEndS, nonUpPullSlot, nonUpPullMax,
                    String.format("|dApp|=%.3f deg > 0.5 deg during PAUSED_POSTURE", nonUpPullMax)
                ));
            }
            for (AutomountState am : automountStates.values()) {
                if (!am.solved) {
                    am.finish(slimebinPath, strap, activeSlots, pre);
                }
            }
            if (prevRc == 0 && seg0UHat == null) {
                seg0UHat = snapshotAllEdges(strap);
            }
            for (EventTracker et : eventTrackers) {
                if (!et.finished) {
                    if (automountStates.containsKey(et.row)) {
                        et.automountInfo = automountStates.get(et.row).outcomeInfo;
                    }
                    if (seg0UHat != null && ("safety_hand_poke".equals(et.row.category) || "E131".equals(et.row.eventId))) {
                        et.maxStrapDiffVsSeg0Cm = computeMaxEdgeDiffCm(et.endUHat, seg0UHat, strap);
                    }
                    finalizeEventWindow(et, strap, recenterTriggers);
                }
            }
            if (parallelSwap && swapWorker != null && swapThread != null) {
                if (swapWorker.error != null) throw swapWorker.error;
                SwapMsg endMsg = swapWorker.borrow();
                endMsg.kind = SwapMsg.KIND_END;
                endMsg.outFrameIdx = replayedFrames;
                swapWorker.submit(endMsg);
                swapThread.join();
                if (swapWorker.error != null) throw swapWorker.error;
                if (!swapWorker.completedCleanly) {
                    throw new IllegalStateException("replay-swap-observer did not complete cleanly");
                }
                if (swapWorker.everSwapActive) everSwapActive = true;
            }

            if (causalBgWorker != null) causalBgWorker.await();
            finalStatus = (lastNowNs > 0L) ? mgr.evaluateLiveAlertsNow(lastNowNs) : mgr.forceRefreshSnapshot();
            polTrustedMaskFinal = polMon.getAccelTrustedMask();
            for (int j = 0; j < N_IMUS; j++) {
                polResolvedOpsFinal[j] = polMon.getResolvedOp(j);
                polStagesFinal[j] = polMon.getStage(j);
            }
            if (dumpOut != null) {
                try {
                    dumpOut.flush();
                } finally {
                    dumpOut.close();
                    dumpOut = null;
                }
            }
            if (traceOut != null) {
                try {
                    traceOut.flush();
                } finally {
                    traceOut.close();
                    traceOut = null;
                }
            }
            if (parallelSwap && dumpPosePath != null && swapWorker != null && !swapWorker.activeIntervals.isEmpty()) {
                patchSwapActiveBit29(dumpPosePath, swapWorker.activeIntervals);
            }
        } finally {
            if (causalBgWorker != null) causalBgWorker.close();
            if (swapThread != null && swapThread.isAlive()) {
                swapThread.interrupt();
                try {
                    swapThread.join(5000L);
                } catch (InterruptedException ie) {
                    Thread.currentThread().interrupt();
                }
            }

            try {
                if (dumpOut != null) {
                    try {
                        dumpOut.flush();
                    } finally {
                        dumpOut.close();
                    }
                }
            } finally {
                try {
                    if (traceOut != null) {
                        try {
                            traceOut.flush();
                        } finally {
                            traceOut.close();
                        }
                    }
                } finally {
                    mgr.shutdown();
                }
            }
        }

        List<Map<String, Object>> eventResultsJson = new ArrayList<>(eventTrackers.size());
        int nPass = 0, nWarn = 0, nFail = 0;
        for (EventTracker et : eventTrackers) {
            if (automountStates.containsKey(et.row) && et.automountInfo == null) {
                et.automountInfo = automountStates.get(et.row).outcomeInfo;
            }
            if (seg0UHat != null && Double.isNaN(et.maxStrapDiffVsSeg0Cm)
                && ("safety_hand_poke".equals(et.row.category) || "E131".equals(et.row.eventId))) {
                et.maxStrapDiffVsSeg0Cm = computeMaxEdgeDiffCm(et.endUHat, seg0UHat, strap);
            }
            Map<String, Object> scored = scoreEvent(et, strap, activeSlots, resetEvals);
            String st = (String) scored.get("status");
            if ("PASS".equals(st)) nPass++;
            else if ("WARN".equals(st)) nWarn++;
            else nFail++;
            eventResultsJson.add(scored);
        }

        double meanClosureDropPct = 0.0;
        int closureActiveEdges = 0;
        if (closureCount > 0) {
            for (int e = 0; e < TOTAL_EDGE_SLOTS; e++) {
                if (!strap.isEdgeActive(e) || closureR0[e] <= 1e-12) continue;
                double r0 = Math.sqrt(closureR0[e] / closureCount);
                double r1 = Math.sqrt(closureR1[e] / closureCount);
                meanClosureDropPct += 100.0 * (1.0 - r1 / r0);
                closureActiveEdges++;
            }
            if (closureActiveEdges > 0) meanClosureDropPct /= closureActiveEdges;
        }

        double elapsedS = (System.nanoTime() - tWallStart) * 1e-9;
        double fps = replayedFrames / Math.max(1e-6, elapsedS);
        String jarGitHash = BuildConfigKt.GIT_COMMIT_HASH;
        String captureVer = (metaNode != null) ? metaNode.path("serverVersion").asText("unknown") : "unknown";

        OnlineTrackerPositionEstimator.StrapSnapshot strapSnap = strap.getLastSnapshot();

        Map<String, Object> summary = new LinkedHashMap<>();
        summary.put("n_events", eventResultsJson.size());
        summary.put("n_pass", nPass);
        summary.put("n_warn", nWarn);
        summary.put("n_fail", nFail);
        summary.put("n_anomalies", anomalies.size());
        summary.put("max_bone_stretch_mm", round6(globalMaxBoneStretchMm));
        summary.put("nan_count", globalNanCount);
        summary.put("recenter_triggers", recenterTriggers.size());
        summary.put("hmd_lost_events", hmdLostEvents);
        summary.put("stall_hold_events", stallHoldEvents);
        summary.put("glitch_hold_events", glitchHoldEvents);
        summary.put("final_n_green", strapSnap.getNGreen());
        summary.put("final_active_edges", strap.activeEdgeCount());
        summary.put("final_all_green", strapSnap.getAllGreen());
        summary.put("final_suspected_slip_edges", strapSnap.getSuspectedSlipEdges());
        summary.put("max_applied_yaw_deg", round3(globalMaxAppliedYawDeg));
        summary.put("mean_closure_drop_pct", round2(meanClosureDropPct));

        List<Map<String, Object>> edgeMaps = new ArrayList<>();
        for (OnlineTrackerPositionEstimator.EdgeStatusSnapshot es : strapSnap.getEdges()) {
            Map<String, Object> em = new LinkedHashMap<>();
            em.put("name", es.getName());
            em.put("green", es.getGreen());
            em.put("minEig", round2(es.getMinEig()));
            em.put("stabCm", round3(es.getStabCm()));
            em.put("up", roundArray(es.getUp(), 4));
            em.put("uc", roundArray(es.getUc(), 4));
            edgeMaps.add(em);
        }

        Map<String, Object> strapObj = new LinkedHashMap<>();
        strapObj.put("n_green", strapSnap.getNGreen());
        strapObj.put("active_edges", strap.activeEdgeCount());
        strapObj.put("all_green", strapSnap.getAllGreen());
        strapObj.put("locked_green", strap.isLockedGreen());
        strapObj.put("t_all_green_s", Double.isNaN(tAllGreenS) ? null : round2(tAllGreenS));
        strapObj.put("mean_closure_drop_pct", round2(meanClosureDropPct));
        strapObj.put("suspected_slip_edges", strapSnap.getSuspectedSlipEdges());
        strapObj.put("n_slip_events", slipEvents.size());
        strapObj.put("edges", edgeMaps);

        List<Map<String, Object>> resetListJson = new ArrayList<>(resetEvals.size());
        for (ResetEval re : resetEvals) {
            Map<String, Object> rm = new LinkedHashMap<>();
            rm.put("frame_idx", re.frameIdx);
            rm.put("t_s", round3(re.tS));
            rm.put("rc_old", re.rcOld);
            rm.put("rc_new", re.rcNew);
            rm.put("type", re.type);
            rm.put("source", re.source);
            rm.put("pre_state", re.preState);
            rm.put("pre_applied_deg", roundArray(re.preApp, 2));
            rm.put("pre_target_deg", roundArray(re.preTgt, 2));
            rm.put("pre_true_fix_deg", re.hasTrueFix ? roundArray(re.preTrueFix, 2) : null);
            rm.put("zero_mae_active_deg", Double.isNaN(re.zeroMaeActiveDeg) ? null : round2(re.zeroMaeActiveDeg));
            rm.put("app_mae_active_deg", Double.isNaN(re.appMaeActiveDeg) ? null : round2(re.appMaeActiveDeg));
            rm.put("delta_mae_active_deg", Double.isNaN(re.deltaMaeActiveDeg) ? null : round2(re.deltaMaeActiveDeg));
            rm.put("post_applied_max_deg", round4(re.postAppMaxDeg));
            rm.put("post_target_max_deg", round4(re.postTgtMaxDeg));
            resetListJson.add(rm);
        }

        List<Map<String, Object>> automountJson = new ArrayList<>();
        for (AutomountState am : automountStates.values()) {
            if (am.outcomeInfo == null) continue;
            AutomountOutcomeInfo info = am.outcomeInfo;
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("event_id", info.eventId);
            m.put("start_s", round3(info.startS));
            m.put("end_s", round3(info.endS));
            m.put("valid", info.valid);
            m.put("stand_locked", info.standLocked);
            m.put("applied_count", info.appliedCount);
            m.put("total_connected", info.totalConnected);
            m.put("walk_fwd_samples", info.walkFwdSamples);
            m.put("mount_mae_active_deg", Double.isNaN(info.mountMaeActiveDeg) ? null : round2(info.mountMaeActiveDeg));
            m.put("per_imu_mount_err_deg", info.perImuMountErrDeg != null ? roundArray(info.perImuMountErrDeg, 2) : null);
            m.put("skipped_parts", info.skippedParts);
            if (info.bow25Tested) {
                m.put("bow25_supported_count", info.bow25SupportedCount);
                m.put("bow25_mae_deg", Double.isNaN(info.bow25MaeDeg) ? null : round2(info.bow25MaeDeg));
            }
            automountJson.add(m);
        }

        List<Map<String, Object>> anomJson = new ArrayList<>(anomalies.size());
        for (Anomaly a : anomalies) {
            anomJson.add(a.toMap());
        }

        Map<String, Object> onlineMountObj = new LinkedHashMap<>();
        onlineMountObj.put("enabled", onlineMounting.getEnabled());
        onlineMountObj.put("active", onlineMounting.getEnabled() && maxAbsMountOffsetDeg > 0.05);
        onlineMountObj.put("accepted_sec", round2(onlineMounting.getAcceptedSec()));
        onlineMountObj.put("max_offset_deg", round3(maxAbsMountOffsetDeg));
        double[] finalMountDeg = new double[N_MOUNT_SLOTS];
        onlineMounting.copyOffsetsDeg(dumpMountDeg7);
        for (int mk = 0; mk < N_MOUNT_SLOTS; mk++) finalMountDeg[mk] = dumpMountDeg7[mk];
        onlineMountObj.put("offsets_deg", roundArray(finalMountDeg, 3));

        SeatedLyingDriftEstimator.SeatedDriftTelemetry finalSeated = seatedDrift.getLatestTelemetry();
        Map<String, Object> seatedObj = new LinkedHashMap<>();
        seatedObj.put("enabled", finalSeated.getEnabled());
        seatedObj.put("seated_posture_active_ticks", seatedPostureActiveTicks);
        seatedObj.put("max_active_seated_count", maxActiveSeatedCount);
        seatedObj.put("max_blk5_admitted", maxBlk5AdmittedCount);
        seatedObj.put("max_stft_veto", maxStftVetoCount);
        seatedObj.put("max_abs_applied_seated_deg", round3(maxAbsAppliedSeatedDeg));
        seatedObj.put("max_abs_est_drift_dpm", round3(maxAbsEstDriftDpm));
        seatedObj.put("max_b_pcb_norm_dpm", round3(maxBPcbNormDpm));
        seatedObj.put("final_applied_seated_deg", roundArray(finalSeated.getAppliedSeatedDeg(), 3));
        seatedObj.put("final_est_drift_dpm", roundArray(finalSeated.getEstDriftDpm(), 3));
        seatedObj.put("final_b_pcb_norm_dpm", roundArray(finalSeated.getBPcbNormDpm(), 3));
        seatedObj.put("final_b_walk_dpm", roundArray(finalSeated.getBWalkDpm(), 3));

        Map<String, Object> hdObj = new LinkedHashMap<>();
        hdObj.put("enabled", false);
        hdObj.put("active_ticks", 0);
        hdObj.put("damped_ticks", 0);
        hdObj.put("min_w_seen", 1.0);

        SessionShiftDetector.ShiftSnapshot shiftEnd = shiftDet.snapshot();
        Map<String, Object> shiftObj = new LinkedHashMap<>();
        shiftObj.put("shift_detected", finalStatus != null ? finalStatus.getSessionShift().getShiftDetected() : shiftEnd.getShiftDetected());
        shiftObj.put("ever_detected", everShiftDetected);
        shiftObj.put("evaluated", finalStatus != null ? finalStatus.getSessionShift().getEvaluated() : shiftEnd.getEvaluated());
        shiftObj.put("max_shift_deg", round3(finalStatus != null ? finalStatus.getSessionShift().getMaxShiftDeg() : shiftEnd.getMaxShiftDeg()));
        shiftObj.put("dominant_cue", finalStatus != null ? finalStatus.getSessionShift().getDominantCue() : shiftEnd.getDominantCue());
        shiftObj.put("active_elapsed_s", round2(finalStatus != null ? finalStatus.getSessionShift().getActiveElapsedS() : shiftEnd.getActiveElapsedS()));
        shiftObj.put("threshold_deg", round2(finalStatus != null ? finalStatus.getSessionShift().getThresholdDeg() : shiftEnd.getThresholdDeg()));

        IkHeadingManager.LiveSwapView finalSwap = (finalStatus != null) ? finalStatus.getLiveSwap() : null;
        Map<String, Object> swapObj = new LinkedHashMap<>();
        swapObj.put("active", finalSwap != null && finalSwap.getActive());
        swapObj.put("ever_active", everSwapActive);
        swapObj.put("primary_label", finalSwap != null ? finalSwap.getPrimaryLabel() : null);
        swapObj.put("role_a", finalSwap != null ? finalSwap.getRoleA() : -1);
        swapObj.put("role_b", finalSwap != null ? finalSwap.getRoleB() : -1);
        swapObj.put("snr_lr", finalSwap != null ? round2(finalSwap.getSnrLr()) : 0.0);
        swapObj.put("w_signed_cm", finalSwap != null ? round3(finalSwap.getWSignedCm()) : 0.0);

        Map<String, Object> ltObj = new LinkedHashMap<>();
        ltObj.put("enabled", legTweaksEnabled);
        ltObj.put("final_standing_active", skel.getLegTweaks().isStandingActiveForTest());
        ltObj.put("final_standing_blend", round3(skel.getLegTweaks().getStandingBlendForTest()));

        Map<String, Object> bgRefObj = new LinkedHashMap<>();
        bgRefObj.put("enabled", bgRefEnabled);
        bgRefObj.put("lag_s", round3(bgRefLagS));
        bgRefObj.put("latency_s", round3(bgRefLatencyS));
        long bgSolvesCompleted = 0L;
        if (finalStatus != null) {
            BackgroundReferenceEstimator.BackgroundReferenceSnapshot bgSnap = finalStatus.getBackgroundReference();
            bgSolvesCompleted = bgSnap.getSolvesCompleted();
            bgRefObj.put("solves_completed", bgSnap.getSolvesCompleted());
            bgRefObj.put("solves_skipped_idle", bgSnap.getSolvesSkippedIdle());
            bgRefObj.put("solves_aborted", bgSnap.getSolvesAborted());
            bgRefObj.put("last_solve_cpu_ms", round3(bgSnap.getLastSolveCpuMs()));
            bgRefObj.put("allocated_bytes", bgSnap.getAllocatedBytes());
            bgRefObj.put("obs_slots", bgSnap.getObsSlots());
            bgRefObj.put("green_strap_edges", bgSnap.getGreenStrapEdges());
            bgRefObj.put("mount_observed_slots", bgSnap.getMountObservedSlots());
        }
        Map<String, Object> bgPubCountsObj = new LinkedHashMap<>();
        bgPubCountsObj.put("solves_completed", bgSolvesCompleted);
        bgPubCountsObj.put("pub_seq_count", bgPubSeqCount);
        bgPubCountsObj.put("body_pub", bgBodyPubCount);
        bgPubCountsObj.put("arm_pub_l", bgArmPubL);
        bgPubCountsObj.put("arm_pub_r", bgArmPubR);
        bgPubCountsObj.put("lying_arm_pub_seq_count", bgLyingArmPubSeqCount);
        bgPubCountsObj.put("lying_arm_pub_l", bgLyingArmPubL);
        bgPubCountsObj.put("lying_arm_pub_r", bgLyingArmPubR);

        Map<String, Object> polObj = new LinkedHashMap<>();
        polObj.put("enabled", polMonEnabled);
        polObj.put("trusted_mask", polTrustedMaskFinal);
        polObj.put("resolved_ops", polResolvedOpsFinal);
        polObj.put("stages", polStagesFinal);
        polObj.put("transitions", polTransitions);

        String jarSha256 = resolveServerJarSha256();
        Map<String, Object> root = new LinkedHashMap<>();
        root.put("recording", recName);
        root.put("slimebin_path", slimebinPath.toAbsolutePath().toString());
        root.put("server_version", jarGitHash);
        root.put("jar_sha256", jarSha256);
        root.put("shark_enabled", !sharkOff);
        root.put("ignore_yaw_resets", ignoreYawResets);
        root.put("ignored_yaw_resets_count", ignoredYawResetCount);
        root.put("capture_server_version", captureVer);
        root.put("layout", layout);
        root.put("active_slots", activeSlots);
        root.put("stride", stride);
        root.put("n_frames_total", pre.nTotal);
        root.put("n_frames_replayed", replayedFrames);
        root.put("duration_s", round3(pre.durationS));
        root.put("elapsed_s", round3(elapsedS));
        root.put("fps", round1(fps));
        root.put("summary", summary);
        root.put("strap_self_id", strapObj);
        root.put("online_mounting", onlineMountObj);
        root.put("seated_drift", seatedObj);
        root.put("high_disturbance", hdObj);
        root.put("session_shift", shiftObj);
        root.put("live_swap", swapObj);
        root.put("leg_tweaks", ltObj);
        root.put("background_reference", bgRefObj);
        root.put("bg_ref_publish_counts", bgPubCountsObj);
        root.put("accel_polarity", polObj);
        root.put("resets", resetListJson);
        root.put("automount_windows", automountJson);
        root.put("events", eventResultsJson);
        root.put("anomalies", anomJson);

        if (dumpStatusPath != null) {
            Map<String, Object> statusSidecar = new LinkedHashMap<>();
            statusSidecar.put("schema_version", 2);
            statusSidecar.put("recording", recName);
            statusSidecar.put("layout", layout);
            statusSidecar.put("stride", stride);
            statusSidecar.put("n_frames_replayed", replayedFrames);
            statusSidecar.put("duration_s", round3(pre.durationS));
            statusSidecar.put("server_version", jarGitHash);
            statusSidecar.put("jar_sha256", jarSha256);
            statusSidecar.put("shark_enabled", !sharkOff);
            statusSidecar.put("auto_mount_windows", autoMountWindows);
            statusSidecar.put("calibrated_mounting_initial", calibratedMountingMode && !sharkOff);
            statusSidecar.put("ignore_yaw_resets", ignoreYawResets);
            statusSidecar.put("ignored_yaw_resets_count", ignoredYawResetCount);
            statusSidecar.put("capture_server_version", captureVer);
            statusSidecar.put("summary", summary);
            statusSidecar.put("strap_self_id", strapObj);
            statusSidecar.put("online_mounting", onlineMountObj);
            statusSidecar.put("seated_drift", seatedObj);
            statusSidecar.put("high_disturbance", hdObj);
            statusSidecar.put("session_shift", shiftObj);
            statusSidecar.put("live_swap", swapObj);
            statusSidecar.put("leg_tweaks", ltObj);
            statusSidecar.put("background_reference", bgRefObj);
            statusSidecar.put("bg_ref_publish_counts", bgPubCountsObj);
            statusSidecar.put("resets", resetListJson);
            statusSidecar.put("automount_windows", automountJson);
            if (dumpStatusPath.getParent() != null) {
                Files.createDirectories(dumpStatusPath.getParent());
            }
            ObjectMapper sm = new ObjectMapper().configure(SerializationFeature.INDENT_OUTPUT, false);
            Files.write(dumpStatusPath, sm.writeValueAsBytes(statusSidecar));
        }
        return root;
    }

    // -------------------------------------------------------------------------
    // ContinuousMountingCalibrator Window Handler & Ground-Truth Mount Parity
    // -------------------------------------------------------------------------

    static final class AutomountState {
        final EventRow row;
        final double tStartRun;
        final boolean runBow25Check;
        final ContinuousMountingCalibrator cal = new ContinuousMountingCalibrator();
        final List<double[]> bufT = new ArrayList<>();
        final List<float[]> bufQRaw = new ArrayList<>();
        final List<float[]> bufARaw = new ArrayList<>();
        final List<float[]> bufHPos = new ArrayList<>();
        final List<float[]> bufHRot = new ArrayList<>();
        double last50HzS = -1e9;
        boolean started;
        boolean solved;
        AutomountOutcomeInfo outcomeInfo;

        AutomountState(EventRow row, double tStartRun, boolean runBow25Check) {
            this.row = row;
            this.tStartRun = tStartRun;
            this.runBow25Check = runBow25Check;
        }

        void feedFrame(
            double tS, int connMask, float[] qRaw9x4, float[] aRaw9x3,
            float[] hPos3, float[] hRot4
        ) {
            if (!started) {
                started = true;
                cal.start(0L);
            }
            if (tS - last50HzS < 0.0195) return;
            last50HzS = tS;
            double relT = tS - tStartRun;
            cal.ingestDirectSample(relT, connMask, qRaw9x4, aRaw9x3, hPos3, hRot4, ArmsResetModes.BACK);
            if (runBow25Check) {
                bufT.add(new double[]{tS, relT});
                bufQRaw.add(qRaw9x4.clone());
                bufARaw.add(aRaw9x3.clone());
                bufHPos.add(hPos3.clone());
                bufHRot.add(hRot4.clone());
            }
        }

        void finish(
            Path slimebinPath,
            OnlineTrackerPositionEstimator strap,
            int[] activeSlots,
            PreScanResult pre
        ) {
            if (solved) return;
            solved = true;
            if (!started) return;

            boolean isSixTracker = (activeSlots.length == 6);
            double[][] uPriors = new double[OnlineTrackerPositionEstimator.NUM_EDGES][6];
            int learnedLegCount = 0;
            for (int e = 0; e < OnlineTrackerPositionEstimator.NUM_EDGES; e++) {
                if (e >= 2 && e <= 5 && (strap.isEdgeGreen(e) || strap.getWarmStarted())) {
                    strap.copyEdgeU(e, uPriors[e]);
                    learnedLegCount++;
                } else {
                    strap.copyEdgePrior(e, uPriors[e]);
                }
            }
            boolean useLearned = (learnedLegCount == 4);
            ContinuousMountingCalibrator.SolveOutcome out = cal.stopAndSolve(uPriors, useLearned);

            AutomountOutcomeInfo info = new AutomountOutcomeInfo();
            info.eventId = row.eventId;
            info.startS = row.startS;
            info.endS = row.endS;
            info.valid = out.getValid();
            info.standLocked = out.getStandLocked();
            info.appliedCount = out.getResult().getAppliedCount();
            info.totalConnected = out.getResult().getTotalCount();
            info.walkFwdSamples = out.getWalkFwdSamples();
            info.phiRad = out.getPhiRad();
            info.peakTiltDeg = out.getPeakTiltDeg();
            info.planarity = out.getPlanarity();
            info.confident = out.getConfident();
            info.skippedParts = out.getResult().getSkippedParts();

            // Ground-truth mount yaw error against post-mounting qAdj if a mounting reset exists in [startS, endS + 2.0]
            RcTransition mntTr = null;
            for (RcTransition tr : pre.transitions) {
                if ("mounting".equalsIgnoreCase(tr.type) && tr.tS >= row.startS - 0.5 && tr.tS <= row.endS + 2.0) {
                    mntTr = tr;
                    break;
                }
            }
            if (mntTr != null && info.valid) {
                try {
                    double[][] rmGt = extractGroundTruthRMount(slimebinPath, pre, mntTr.tS, mntTr.rcNew);
                    if (rmGt != null) {
                        double[] errs = evalMountYawErrDeg(info.phiRad, out.getQRawStand(), rmGt);
                        info.perImuMountErrDeg = errs;
                        double sum = 0.0;
                        int cnt = 0;
                        for (int k : activeSlots) {
                            if (info.confident[k]) {
                                sum += Math.abs(errs[k]);
                                cnt++;
                            }
                        }
                        if (cnt > 0) info.mountMaeActiveDeg = sum / cnt;
                    }
                } catch (IOException ignored) {
                }
            }

            if (runBow25Check && !bufT.isEmpty()) {
                info.bow25Tested = true;

                ContinuousMountingCalibrator calBow = new ContinuousMountingCalibrator();
                calBow.start(0L);
                for (int i = 0; i < bufT.size(); i++) {
                    double absT = bufT.get(i)[0];
                    double relT = bufT.get(i)[1];
                    float[] qr = bufQRaw.get(i);
                    if (absT >= 631.0 && absT <= 656.0) {
                        qr = applyYawFlat(qr, 3, +25.0);
                        qr = applyYawFlat(qr, 5, +25.0);
                        qr = applyYawFlat(qr, 4, -25.0);
                        qr = applyYawFlat(qr, 6, -25.0);
                    }
                    int cmask = isSixTracker ? 0b001111101 : 0b111111111;
                    calBow.ingestDirectSample(relT, cmask, qr, bufARaw.get(i), bufHPos.get(i), bufHRot.get(i),
                        ArmsResetModes.BACK);
                }
                ContinuousMountingCalibrator.SolveOutcome outBow = calBow.stopAndSolve(uPriors, useLearned);
                int fixed = 0;
                double mae = 0.0;
                for (int k : new int[]{3, 4, 5, 6}) {
                    // Both solves must independently support this leg despite the injected turn.
                    if (out.getConfident()[k] && outBow.getConfident()[k]) fixed++;
                    mae += Math.abs(IkMath.INSTANCE.wrapDeg((outBow.getPhiRad()[k] - out.getPhiRad()[k]) * RAD_TO_DEG));
                }
                info.bow25SupportedCount = fixed;
                info.bow25MaeDeg = mae / 4.0;
            }
            bufT.clear(); bufQRaw.clear(); bufARaw.clear(); bufHPos.clear(); bufHRot.clear();
            this.outcomeInfo = info;
        }
    }

    private static double[][] extractGroundTruthRMount(
        Path slimebinPath, PreScanResult pre, double tMntS, int rcPost
    ) throws IOException {
        double tLo = tMntS + 0.08;
        double tHi = tMntS + 5.0;
        List<double[][]> rRawSamples = new ArrayList<>();
        List<double[][]> rAdjSamples = new ArrayList<>();

        RecordLayout hrLayout = pre.layout;
        int recBytes = hrLayout.recordBytes;
        byte[] rec = new byte[recBytes];
        ImuPacketHistory packets = new ImuPacketHistory(hrLayout);
        ByteBuffer bb = ByteBuffer.wrap(rec).order(ByteOrder.LITTLE_ENDIAN);
        try (RandomAccessFile raf = new RandomAccessFile(slimebinPath.toFile(), "r")) {
            int lo = 0, hi = pre.nTotal;
            while (lo < hi) {
                int mid = (lo + hi) >>> 1;
                raf.seek(HEADER_BYTES + (long) mid * recBytes);
                raf.readFully(rec, 0, 8);
                double ts = (bb.getLong(0) - pre.t0Ns) * 1e-9;
                if (ts < tLo) lo = mid + 1;
                else hi = mid;
            }
            double lastKept = -1e9;
            for (int f = lo; f < pre.nTotal; f++) {
                raf.seek(HEADER_BYTES + (long) f * recBytes);
                raf.readFully(rec);
                packets.accept(bb, 0);
                double ts = (bb.getLong(0) - pre.t0Ns) * 1e-9;
                if (ts > tHi) break;
                int rc = bb.getInt(20);
                if (rc != rcPost) continue;
                if (ts - lastKept < 0.0195) continue;
                lastKept = ts;
                double[][] rr = new double[N_IMUS][9];
                double[][] ra = new double[N_IMUS][9];
                for (int j = 0; j < N_IMUS; j++) {
                    int o = hrLayout.imuOff(j);
                    quatToMat3Norm(bb.getFloat(o), bb.getFloat(o + 4), bb.getFloat(o + 8), bb.getFloat(o + 12), rr[j]);
                    quatToMat3Norm(bb.getFloat(o + 16), bb.getFloat(o + 20), bb.getFloat(o + 24), bb.getFloat(o + 28), ra[j]);
                }
                rRawSamples.add(rr);
                rAdjSamples.add(ra);
            }
        }
        int m = rRawSamples.size();
        if (m < 25) return null;

        double[][] rmGt = new double[N_IMUS][];
        for (int j = 0; j < N_IMUS; j++) {
            double cNum = 0.0, sNum = 0.0;
            for (int i = 1; i < m; i++) {
                double[] rr0 = rRawSamples.get(i - 1)[j];
                double[] rr1 = rRawSamples.get(i)[j];
                double[] ra0 = rAdjSamples.get(i - 1)[j];
                double[] ra1 = rAdjSamples.get(i)[j];
                double wrx = 0.5 * ((rr1[6] * rr0[3] + rr1[7] * rr0[4] + rr1[8] * rr0[5])
                    - (rr1[3] * rr0[6] + rr1[4] * rr0[7] + rr1[5] * rr0[8]));
                double wrz = 0.5 * ((rr1[3] * rr0[0] + rr1[4] * rr0[1] + rr1[5] * rr0[2])
                    - (rr1[0] * rr0[3] + rr1[1] * rr0[4] + rr1[2] * rr0[5]));
                double wax = 0.5 * ((ra1[6] * ra0[3] + ra1[7] * ra0[4] + ra1[8] * ra0[5])
                    - (ra1[3] * ra0[6] + ra1[4] * ra0[7] + ra1[5] * ra0[8]));
                double waz = 0.5 * ((ra1[3] * ra0[0] + ra1[4] * ra0[1] + ra1[5] * ra0[2])
                    - (ra1[0] * ra0[3] + ra1[1] * ra0[4] + ra1[2] * ra0[5]));
                cNum += wrx * wax + wrz * waz;
                sNum += wrz * wax - wrx * waz;
            }
            double psi = Math.atan2(sNum, cNum);
            double[] yInv = rotYMat(-psi);
            double[] sumRm = new double[9];
            for (int i = 0; i < m; i++) {
                double[] rm = mul3(mul3(transpose3(rRawSamples.get(i)[j]), yInv), rAdjSamples.get(i)[j]);
                for (int k = 0; k < 9; k++) sumRm[k] += rm[k];
            }
            rmGt[j] = IkMath.INSTANCE.projectToSo3(sumRm);
        }
        return rmGt;
    }

    private static double[] evalMountYawErrDeg(double[] phiRad, Quaternion[] qRawStand, double[][] rmGt) {
        double[] errs = new double[N_IMUS];
        double[] rStand = new double[9];
        for (int k = 0; k < N_IMUS; k++) {
            Quaternion q = qRawStand[k];
            IkMath.INSTANCE.quatToMat3(
                q.getX(), q.getY(), q.getZ(), q.getW(), rStand, 0
            );
            double[] rmEst = mul3(transpose3(rStand), rotYMat(-phiRad[k]));
            double[] d = mul3(transpose3(rmGt[k]), rmEst);
            errs[k] = IkMath.INSTANCE.wrapDeg(Math.atan2(d[2] - d[6], d[0] + d[8]) * RAD_TO_DEG);
        }
        return errs;
    }

    // -------------------------------------------------------------------------
    // Event Scoring (All 19 Categories per etalon/README.md)
    // -------------------------------------------------------------------------

    private static void finalizeEventWindow(
        EventTracker et,
        OnlineTrackerPositionEstimator strap,
        List<RecenterLogEntry> recenterTriggers
    ) {
        if (et.finished) return;
        et.finished = true;
        if (!et.started) {
            et.started = true;
            et.endNGreen = strap.nGreenEdges();
        }
        int recCnt = 0;
        for (RecenterLogEntry r : recenterTriggers) {
            if (r.tS >= et.row.startS - 0.1 && r.tS <= et.row.endS + 0.1) recCnt++;
        }
        et.nRecenterTriggers = recCnt;
    }

    private static Map<String, Object> scoreEvent(
        EventTracker et,
        OnlineTrackerPositionEstimator strap,
        int[] activeSlots,
        List<ResetEval> resetEvals
    ) {
        EventRow r = et.row;
        String cat = r.category;
        String status = "PASS";
        String detail = "";

        Double endErrorWrappedDeg = null;
        Double wakeDtS = Double.isNaN(et.wakeDtS) ? null : round2(et.wakeDtS);
        double maxPullDeg = et.maxAppDeltaDeg;
        double onsetToHoldExc = et.enteredHold ? et.maxOnsetToHoldExcursionDeg : et.maxAppDeltaDeg;

        switch (cat) {
            case "safety_sit":
            case "safety_lie":
            case "safety_kneel":
            case "safety_crouch_hold":
            case "safety_hmd_table": {
                double dur = r.endS - r.startS;
                boolean briefCrouch = "safety_crouch_hold".equals(cat) && dur < 10.0 && !et.enteredHold;
                if (briefCrouch) {
                    maxPullDeg = et.maxAppDeltaDeg;
                    onsetToHoldExc = et.maxAppDeltaDeg;
                    if (maxPullDeg > 0.50) status = "FAIL";
                    else if (maxPullDeg > 0.05) status = "WARN";
                    detail = String.format("brief_crouch dur=%.1fs maxAppDelta=%.3f maxTgtDelta=%.3f",
                        dur, et.maxAppDeltaDeg, et.maxTgtDeltaDeg);
                } else if (!et.enteredHold) {
                    status = "FAIL";
                    maxPullDeg = et.maxAppDeltaDeg;
                    detail = String.format("Never entered PAUSED_POSTURE HOLD (startState=%s, maxAppDelta=%.3f deg)",
                        et.startState, et.maxAppDeltaDeg);
                } else {
                    maxPullDeg = et.maxPostHoldExcursionDeg;
                    double lat = et.holdEntryT - r.startS;
                    if (et.maxPostHoldExcursionDeg > 0.15 || et.maxHoldTargetDiffDeg > 0.15
                        || et.maxOnsetToHoldExcursionDeg > 1.50
                        || (!"safety_hmd_table".equals(cat) && lat > 10.0)) {
                        status = "FAIL";
                    } else if (et.maxPostHoldExcursionDeg > 0.05 || et.maxHoldTargetDiffDeg > 0.05
                        || et.maxOnsetToHoldExcursionDeg > 0.50
                        || (!"safety_hmd_table".equals(cat) && lat > 5.0)) {
                        status = "WARN";
                    }
                    if ("E170".equals(r.eventId)) {
                        detail = String.format("holdExc=%.3f tgtDiff=%.3f holdLat=%.2fs endLSh=%.2f",
                            et.maxPostHoldExcursionDeg, et.maxHoldTargetDiffDeg, lat, et.endLShApp);
                    } else if ("E173".equals(r.eventId)) {
                        detail = String.format("holdExc=%.3f tgtDiff=%.3f holdLat=%.2fs endLTh=%.2f",
                            et.maxPostHoldExcursionDeg, et.maxHoldTargetDiffDeg, lat, et.endLThApp);
                    } else {
                        detail = String.format("holdExc=%.3f tgtDiff=%.3f onsetExc=%.3f holdLat=%.2fs",
                            et.maxPostHoldExcursionDeg, et.maxHoldTargetDiffDeg, et.maxOnsetToHoldExcursionDeg, lat);
                    }
                }
                break;
            }

            case "safety_quiet_stand": {
                if ("E106".equals(r.eventId)) {
                    maxPullDeg = et.maxQuietRShinTgtDeg;
                    if (et.maxQuietRShinTgtDeg > 0.50) status = "FAIL";
                    else if (et.maxQuietRShinTgtDeg > 0.10) status = "WARN";
                    detail = String.format("quietRShinTgt=%.3f deg, windowAppDelta=%.3f deg",
                        et.maxQuietRShinTgtDeg, et.maxAppDeltaDeg);
                } else if ("E072".equals(r.eventId)) {
                    maxPullDeg = Math.max(et.maxTgtDeltaDeg, et.maxTgtJumpCycleDeg);
                    if (et.maxTgtJumpCycleDeg > 1.0 || et.maxAppDeltaDeg > 0.50) status = "FAIL";
                    else if (et.maxTgtDeltaDeg > 0.10 || et.maxAppDeltaDeg > 0.10) status = "WARN";
                    detail = String.format("maxTgtDelta=%.3f maxCycleJump=%.3f maxAppDelta=%.3f",
                        et.maxTgtDeltaDeg, et.maxTgtJumpCycleDeg, et.maxAppDeltaDeg);
                } else {
                    maxPullDeg = Math.max(et.maxAppDeltaDeg, et.maxTgtDeltaDeg);
                    if (et.maxAppDeltaDeg > 0.50 || et.maxTgtDeltaDeg > 0.50) status = "FAIL";
                    else if (et.maxAppDeltaDeg > 0.10 || et.maxTgtDeltaDeg > 0.10) status = "WARN";
                    detail = String.format("maxTgtDelta=%.3f maxAppDelta=%.3f maxAbsTgt=%.3f",
                        et.maxTgtDeltaDeg, et.maxAppDeltaDeg, et.maxAbsTgtDeg);
                }
                break;
            }

            case "safety_wifi_dropout": {
                maxPullDeg = et.maxStaleSlewDeg;
                if (et.maxStaleSlewDeg > 0.25 || et.staleSvfUpdateIncrements > 0) status = "FAIL";
                else if (et.maxStaleSlewDeg > 0.05) status = "WARN";
                detail = String.format("staleFrames=%d maxStaleSlew=%.4f deg staleSvfInc=%d",
                    et.nStaleFrames, et.maxStaleSlewDeg, et.staleSvfUpdateIncrements);
                break;
            }

            case "safety_hmd_freeze": {
                maxPullDeg = et.maxAppDeltaDeg;
                if (et.nRecenterTriggers > 0 || et.maxAppDeltaDeg > 0.25) status = "FAIL";
                else if (et.maxAppDeltaDeg > 0.05) status = "WARN";
                detail = String.format("recenterTriggers=%d maxAppDelta=%.4f deg",
                    et.nRecenterTriggers, et.maxAppDeltaDeg);
                break;
            }

            case "safety_hand_poke": {
                maxPullDeg = et.maxAppDeltaDeg;
                double diffCm = et.maxStrapDiffVsSeg0Cm;
                if (et.nSlipTriggers > 0 || (!Double.isNaN(diffCm) && diffCm > 4.5)) status = "FAIL";
                else if (!Double.isNaN(diffCm) && diffCm > 3.0) status = "WARN";
                if (("E136".equals(r.eventId) || "E137".equals(r.eventId)) && !Double.isNaN(et.endUChY) && et.endUChY > -0.14) {
                    status = "FAIL";
                }
                detail = String.format("slips=%d nGreen=%d vsSeg0=%.2fcm uChY=%.3fm uLThY=%.3fm uRThY=%.3fm",
                    et.nSlipTriggers, et.endNGreen,
                    Double.isNaN(diffCm) ? -1.0 : diffCm, et.endUChY, et.endULthY, et.endURthY);
                break;
            }

            case "calib_strap_learn": {
                int actE = strap.activeEdgeCount();
                if ("E124".equals(r.eventId)) {
                    double sh = et.maxEivShrinkCm;
                    if (!Double.isNaN(sh) && sh > 3.5) status = "FAIL";
                    else if ((!Double.isNaN(sh) && sh > 2.5) || et.endNGreen > 0) status = "WARN";
                    detail = String.format("eivShrinkMax=%.2fcm nGreen=%d/%d slips=%d",
                        Double.isNaN(sh) ? -1.0 : sh, et.endNGreen, actE, et.nSlipTriggers);
                } else if ("E069".equals(r.eventId)) {
                    if (et.nSlipTriggers > 0 || (!Double.isNaN(et.endUChY) && et.endUChY > -0.14)) status = "FAIL";
                    detail = String.format("uChY=%.3fm nGreen=%d/%d slips=%d", et.endUChY, et.endNGreen, actE, et.nSlipTriggers);
                } else {
                    if (et.nSlipTriggers > 0 || et.endNGreen < actE - 1) status = "FAIL";
                    else if (et.endNGreen < actE) status = "WARN";
                    if ("E131".equals(r.eventId) && !Double.isNaN(et.maxStrapDiffVsSeg0Cm)) {
                        if (et.maxStrapDiffVsSeg0Cm > 4.5) status = "FAIL";
                        else if (et.maxStrapDiffVsSeg0Cm > 3.0 && !"FAIL".equals(status)) status = "WARN";
                    }
                    detail = String.format("nGreen=%d/%d slips=%d vsSeg0=%.2fcm",
                        et.endNGreen, actE, et.nSlipTriggers,
                        Double.isNaN(et.maxStrapDiffVsSeg0Cm) ? -1.0 : et.maxStrapDiffVsSeg0Cm);
                }
                break;
            }

            case "calib_automount": {
                AutomountOutcomeInfo info = et.automountInfo;
                if (info == null || !info.valid) {
                    status = "FAIL";
                    detail = "ContinuousMountingCalibrator produced invalid outcome";
                } else {
                    if (info.appliedCount < info.totalConnected) status = "FAIL";
                    if (!Double.isNaN(info.mountMaeActiveDeg)) {
                        endErrorWrappedDeg = round2(info.mountMaeActiveDeg);
                        double failLim = "E056".equals(r.eventId) ? 2.00 : 2.50;
                        double warnLim = "E056".equals(r.eventId) ? 1.00 : 1.50;
                        if (info.mountMaeActiveDeg > failLim) status = "FAIL";
                        else if (info.mountMaeActiveDeg > warnLim && !"FAIL".equals(status)) status = "WARN";
                    }
                    if (info.bow25Tested) {
                        if (endErrorWrappedDeg == null) endErrorWrappedDeg = round2(info.bow25MaeDeg);
                        if (info.bow25SupportedCount < 4 || info.bow25MaeDeg > 5.0) {
                            status = "FAIL";
                        }
                        detail = String.format("applied=%d/%d bow25=%d/4 mae=%.2fdeg walkFwd=%d",
                            info.appliedCount, info.totalConnected,
                            info.bow25SupportedCount, info.bow25MaeDeg, info.walkFwdSamples);
                    } else {
                        detail = String.format("applied=%d/%d mountMAE=%s standLocked=%s walkFwd=%d skipped=%s",
                            info.appliedCount, info.totalConnected,
                            Double.isNaN(info.mountMaeActiveDeg) ? "n/a" : String.format("%.2fdeg", info.mountMaeActiveDeg),
                            info.standLocked, info.walkFwdSamples, info.skippedParts);
                    }
                }
                break;
            }

            case "recovery_post_sit": {
                if ("E171".equals(r.eventId)) {
                    maxPullDeg = Math.abs(et.spike51MinOri0Deg);
                    if (et.hasSpike51Sample && et.spike51MinOri0Deg < -12.0) status = "FAIL";
                    else if (et.hasSpike51Sample && et.spike51MinOri0Deg < -8.0) status = "WARN";
                    detail = String.format("spike51MinOri0=%.2f deg (hasSample=%s)", et.spike51MinOri0Deg, et.hasSpike51Sample);
                } else if ("E115".equals(r.eventId)) {
                    if (!et.calChLockedByEnd && Double.isNaN(et.wakeDtS)) status = "WARN";
                    detail = String.format("calChLocked=%s wakeDt=%s maxAppDelta=%.2f",
                        et.calChLockedByEnd, wakeDtS, et.maxAppDeltaDeg);
                } else {
                    if (Double.isNaN(et.wakeDtS) || et.wakeDtS > 15.0) status = "FAIL";
                    else if (et.wakeDtS > 10.0) status = "WARN";
                    if ("E104".equals(r.eventId) || "E146".equals(r.eventId)) {
                        ResetEval re = findResetNear(resetEvals, r.endS, 2.0);
                        if (re != null && re.hasTrueFix) {
                            double mae = ("E146".equals(r.eventId) && !Double.isNaN(re.appMae7ActiveDeg))
                                ? re.appMae7ActiveDeg : re.appMaeActiveDeg;
                            double zmae = ("E146".equals(r.eventId) && !Double.isNaN(re.zeroMae7ActiveDeg))
                                ? re.zeroMae7ActiveDeg : re.zeroMaeActiveDeg;
                            endErrorWrappedDeg = round2(mae);
                            double cutPct = zmae > 1e-3 ? 100.0 * (zmae - mae) / zmae : 0.0;
                            if (cutPct < 40.0 || mae > 5.0) status = "FAIL";
                            else if (cutPct < 50.0 && !"FAIL".equals(status)) status = "WARN";
                            detail = String.format("wakeDt=%.2fs mae=%.2f->%.2f deg (cut=%.1f%%)",
                                et.wakeDtS, zmae, mae, cutPct);
                        } else {
                            detail = String.format("wakeDt=%.2fs maxAppDelta=%.2f", et.wakeDtS, et.maxAppDeltaDeg);
                        }
                    } else {
                        detail = String.format("wakeDt=%s s maxAppDelta=%.2f", wakeDtS, et.maxAppDeltaDeg);
                    }
                }
                break;
            }

            case "recovery_knee_raise": {
                double meanUp = et.nUprightCycles > 0 ? et.sumUprightFrac / et.nUprightCycles : 0.0;
                double checkUp = et.nUprightCycles > 0 ? et.minUprightFrac : 0.0;
                if (et.nUprightCycles == 0 || checkUp < 0.85) status = "FAIL";
                else if (checkUp < 0.95) status = "WARN";
                detail = String.format("minUpFrac=%.3f meanUpFrac=%.3f cycles=%d", checkUp, meanUp, et.nUprightCycles);
                break;
            }

            case "recovery_head_turns": {
                maxPullDeg = et.maxHeadTurnChestDeltaDeg;
                double failLim = "E004".equals(r.eventId) ? 0.50 : 2.0;
                double warnLim = "E004".equals(r.eventId) ? 0.10 : 1.0;
                if (et.nanCount > 0 || et.nSlipTriggers > 0 || et.maxHeadTurnChestDeltaDeg > failLim) status = "FAIL";
                else if (et.maxHeadTurnChestDeltaDeg > warnLim) status = "WARN";
                detail = String.format("maxChestStepDelta=%.3f deg maxAppDelta=%.3f deg",
                    et.maxHeadTurnChestDeltaDeg, et.maxAppDeltaDeg);
                break;
            }

            case "recovery_walk": {
                if (et.nanCount > 0 || et.nSlipTriggers > 0 || et.nRecenterTriggers > 0 || et.maxBoneStretchMm >= 0.01) {
                    status = "FAIL";
                }
                if ("E174".equals(r.eventId)) {
                    double sumA = 0.0, sumZ = 0.0;
                    for (int k : activeSlots) {
                        sumA += Math.abs(IkMath.INSTANCE.wrapDeg(et.endApp[k] - TRUE_R3_072652[k]));
                        sumZ += Math.abs(IkMath.INSTANCE.wrapDeg(TRUE_R3_072652[k]));
                    }
                    double mae = sumA / activeSlots.length;
                    double zmae = sumZ / activeSlots.length;
                    endErrorWrappedDeg = round2(mae);
                    double cut = 100.0 * (zmae - mae) / zmae;
                    if (mae > 7.50 || cut < 40.0) status = "FAIL";
                    else if (mae > 5.80 || cut < 50.0) status = "WARN";
                    detail = String.format("endMAE=%.2f deg (vs ZERO %.2f, cut=%.1f%%)", mae, zmae, cut);
                } else if ("E165".equals(r.eventId)) {
                    double chStd = 0.0;
                    if (et.svfChCount >= 2) {
                        double m = et.svfChSum / et.svfChCount;
                        chStd = Math.sqrt(Math.max(0.0, et.svfChSqSum / et.svfChCount - m * m));
                    }
                    if (et.svfChCount < 20 || chStd > 5.0 || Math.abs(et.calChYawAtEnd) > 1e-6) status = "FAIL";
                    else if (chStd > 3.5) status = "WARN";
                    detail = String.format("dChStd=%.2f deg (n=%d) calChYaw=%.3f", chStd, et.svfChCount, et.calChYawAtEnd);
                } else if ("E082".equals(r.eventId)) {
                    double up = et.nUprightCycles > 0 ? et.minUprightFrac : 0.0;
                    if (up < 0.70) status = "FAIL";
                    else if (up < 0.85) status = "WARN";
                    detail = String.format("walkUpFrac=%.3f cycles=%d", up, et.nUprightCycles);
                } else if ("E142".equals(r.eventId)) {
                    if (!et.calChLockedByEnd) status = "FAIL";
                    detail = String.format("calChLockedBy75s=%s maxAppDelta=%.2f", et.calChLockedByEnd, et.maxAppDeltaDeg);
                } else {
                    ResetEval re = findResetNear(resetEvals, r.endS, 15.0);
                    if (re != null && re.hasTrueFix && re.rcOld >= 1) {
                        endErrorWrappedDeg = round2(re.appMaeActiveDeg);
                        if (re.deltaMaeActiveDeg > 1.5) status = "FAIL";
                        else if (re.deltaMaeActiveDeg > 0.5) status = "WARN";
                        detail = String.format("endReset zeroMAE=%.2f appMAE=%.2f dMAE=%+.2f harmed=%d",
                            re.zeroMaeActiveDeg, re.appMaeActiveDeg, re.deltaMaeActiveDeg, re.nHarmedSlots);
                    } else {
                        detail = String.format("maxAppDelta=%.2f deg nGreen=%d nans=%d slips=%d",
                            et.maxAppDeltaDeg, et.endNGreen, et.nanCount, et.nSlipTriggers);
                    }
                }
                break;
            }

            case "reset_manual": {
                ResetEval re = et.matchedReset != null ? et.matchedReset : findResetNear(resetEvals, r.startS, 0.5);
                if (re == null) {
                    status = "FAIL";
                    detail = "Reset transition not matched near t=" + r.startS;
                } else {
                    maxPullDeg = re.postAppMaxDeg;
                    if (re.postAppMaxDeg > 0.01 || re.postTgtMaxDeg > 0.01) status = "FAIL";
                    if (re.hasTrueFix) {
                        if ("E149".equals(r.eventId) && !Double.isNaN(re.appMae7ActiveDeg)) {
                            endErrorWrappedDeg = round2(re.appMae7ActiveDeg);
                            if (re.appMae7ActiveDeg > 5.0) status = "FAIL";
                            else if (re.appMae7ActiveDeg > 4.0) status = "WARN";
                            detail = String.format("postZero=%.4f mae7=%.2f (vs zero %.2f)",
                                re.postAppMaxDeg, re.appMae7ActiveDeg, re.zeroMae7ActiveDeg);
                        } else if ("E105".equals(r.eventId)) {
                            endErrorWrappedDeg = round2(re.appMaeActiveDeg);
                            if (re.appMaeActiveDeg > 3.0) status = "FAIL";
                            else if (re.appMaeActiveDeg > 2.5) status = "WARN";
                            detail = String.format("postZero=%.4f mae=%.2f (vs zero %.2f)",
                                re.postAppMaxDeg, re.appMaeActiveDeg, re.zeroMaeActiveDeg);
                        } else if (r.passMetric.contains("wrapped_endpoint_mae")) {
                            endErrorWrappedDeg = round2(re.appMaeActiveDeg);
                            if (re.deltaMaeActiveDeg > 1.5 || re.nHarmedSlots > 0) status = "FAIL";
                            else if (re.deltaMaeActiveDeg > 0.5) status = "WARN";
                            detail = String.format("postZero=%.4f zeroMAE=%.2f appMAE=%.2f dMAE=%+.2f harmed=%d",
                                re.postAppMaxDeg, re.zeroMaeActiveDeg, re.appMaeActiveDeg, re.deltaMaeActiveDeg, re.nHarmedSlots);
                        } else {
                            endErrorWrappedDeg = round2(re.appMaeActiveDeg);
                            detail = String.format("type=%s postZeroApp=%.4f postZeroTgt=%.4f preState=%s",
                                re.type, re.postAppMaxDeg, re.postTgtMaxDeg, re.preState);
                        }
                    } else {
                        detail = String.format("type=%s postZeroApp=%.4f postZeroTgt=%.4f",
                            re.type, re.postAppMaxDeg, re.postTgtMaxDeg);
                    }
                }
                break;
            }

            case "kinematics_deep_bend":
            case "kinematics_floor_rise": {
                if (et.nanCount > 0 || et.maxBoneStretchMm >= 0.05) status = "FAIL";
                else if (et.maxBoneStretchMm >= 0.01) status = "WARN";
                if ("kinematics_floor_rise".equals(cat) && et.minFloorGain > 0.55) {
                    status = "WARN";
                }
                detail = String.format("maxStretch=%.5f mm maxSpineDelta=%.2f deg floorGain=[%.3f..%.3f]",
                    et.maxBoneStretchMm, et.maxSpineDeltaDeg, et.minFloorGain, et.maxFloorGain);
                break;
            }

            case "kinematics_seated_knee": {
                if (!et.enteredHold || et.maxPostHoldExcursionDeg > 0.15 || et.nanCount > 0 || et.maxBoneStretchMm >= 0.05) {
                    status = "FAIL";
                } else if (et.maxPostHoldExcursionDeg > 0.05 || et.maxBoneStretchMm >= 0.01) {
                    status = "WARN";
                }
                maxPullDeg = et.enteredHold ? et.maxPostHoldExcursionDeg : et.maxAppDeltaDeg;
                detail = String.format("holdExc=%.3f maxStretch=%.5f mm maxSpineDelta=%.2f",
                    maxPullDeg, et.maxBoneStretchMm, et.maxSpineDeltaDeg);
                break;
            }

            default:
                detail = "unclassified category";
                break;
        }

        Map<String, Object> m = new LinkedHashMap<>();
        m.put("event_id", r.eventId);
        m.put("category", r.category);
        m.put("start_s", round3(r.startS));
        m.put("end_s", round3(r.endS));
        m.put("status", status);
        m.put("maxPullDeg", round3(maxPullDeg));
        m.put("onsetToHoldExcursionDeg", round3(onsetToHoldExc));
        m.put("endErrorWrappedDeg", endErrorWrappedDeg);
        m.put("wakeDtS", wakeDtS);
        m.put("nSlipTriggers", et.nSlipTriggers);
        m.put("nRecenterTriggers", et.nRecenterTriggers);
        m.put("maxBoneStretchMm", round6(et.maxBoneStretchMm));
        m.put("nanCount", et.nanCount);
        m.put("detail", detail);
        return m;
    }

    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------

    private static Tracker makeTracker(
        int id, String name, TrackerPosition pos,
        boolean hasPos, boolean allowReset, boolean isHmd
    ) {
        Tracker t = new Tracker(
            null, id, name, name, pos, null,
            hasPos, true, !isHmd && !hasPos,
            false, false, false, null,
            false, false, allowReset, allowReset,
            false, isHmd, false, false,
            MagnetometerStatus.NOT_SUPPORTED, TrackerDataType.ROTATION, false
        );
        t.setStatus(TrackerStatus.OK);
        try {
            MH_TRACKER_SET_ROT.invokeExact(t, 1.0f, 0.0f, 0.0f, 0.0f);
        } catch (Throwable ex) {
            throw new RuntimeException(ex);
        }
        return t;
    }

    // HighRateRecorder stamps the frame before reading each tracker. Small negative
    // ages are real receipts during that read. -1 ms is the missing-data sentinel.
    private static double observedAgeMs(float ageMs) {
        return Float.isFinite(ageMs) && ageMs > -1f ? Math.max(0.0, ageMs) : 1e9;
    }

    private static long receiptNs(Tracker t, boolean connected, long nowNs, float ageMs) {
        if (!connected || observedAgeMs(ageMs) >= 1e9) return Math.max(1L, nowNs - 1_000_000_000L);
        long stamp = nowNs - Math.round(ageMs * 1_000_000.0);
        // Repeated polls encode one receipt using two differently rounded float ages.
        // One ULP covers their combined error. Never renew a repeated packet.
        long prev = (long) VH_TRACKER_LAST_TICK.getVolatile(t);
        long toleranceNs = (long) Math.ceil(Math.ulp(ageMs) * 1_000_000.0);
        return prev > 0L && Math.abs(stamp - prev) <= toleranceNs ? prev : stamp;
    }

    private static long accelReceiptNs(Tracker t, boolean connected, long nowNs, float accelAgeMs) {
        if (!connected || observedAgeMs(accelAgeMs) >= 1e9) return 0L;
        long stamp = nowNs - Math.round(accelAgeMs * 1_000_000.0);
        long prev = (long) VH_TRACKER_LAST_ACCEL_TICK.getVolatile(t);
        long toleranceNs = (long) Math.ceil(Math.ulp(accelAgeMs) * 1_000_000.0);
        return prev > 0L && Math.abs(stamp - prev) <= toleranceNs ? prev : stamp;
    }

    // Converts RAW OpenVR (+Z) controller quaternion [x, y, z, w] to canonical HalfHorizontal (-Z)
    // via right-multiplication by Ry(180) = (w=0, x=0, y=1, z=0), matching live SteamVR controllers.
    private static void rightMultiplyHalfHorizontalXyzwInPlace(float[] q) {
        float x = q[0], y = q[1], z = q[2], w = q[3];
        q[0] = -z;
        q[1] = w;
        q[2] = x;
        q[3] = -y;
    }

    private static void setTrackerOptical(
        Tracker t, ByteBuffer bb, int natOff, RecordLayout hrLayout, int flags, int slot
    ) {
        if (!hrLayout.isV2) return;
        boolean optOpenVr = (flags & (1 << (HR_FLAG_OPTICAL_OPENVR_BASE + slot))) != 0;
        int lvOff = natOff + hrLayout.nativeLinVelOff;
        int avOff = natOff + hrLayout.nativeAngVelOff;
        t.setOpticalOpenVrActive(optOpenVr);
        t.setRawOpticalLinearVelocity(bb.getFloat(lvOff), bb.getFloat(lvOff + 4), bb.getFloat(lvOff + 8));
        t.setRawOpticalAngularVelocity(bb.getFloat(avOff), bb.getFloat(avOff + 4), bb.getFloat(avOff + 8));
    }

    private static void setTrackerPose(
        Tracker t, float px, float py, float pz,
        float qw, float qx, float qy, float qz,
        boolean connected, float ageMs, long nowNs
    ) throws Throwable {
        t.setStatus(connected ? TrackerStatus.OK : TrackerStatus.DISCONNECTED);
        MH_TRACKER_SET_POS.invokeExact(t, px, py, pz);
        MH_TRACKER_SET_ROT.invokeExact(t, qw, qx, qy, qz);
        long tick = receiptNs(t, connected, nowNs, ageMs);
        VH_TRACKER_LAST_TICK.setVolatile(t, tick);
    }

    private static void setImuTracker(
        Tracker t, float qw, float qx, float qy, float qz,
        float ax, float ay, float az,
        boolean connected, float ageMs, long nowNs
    ) throws Throwable {
        t.setStatus(connected ? TrackerStatus.OK : TrackerStatus.DISCONNECTED);
        MH_TRACKER_SET_ROT.invokeExact(t, qw, qx, qy, qz);
        MH_TRACKER_SET_ACC.invokeExact(t, ax, ay, az);
        long tick = receiptNs(t, connected, nowNs, ageMs);
        VH_TRACKER_LAST_TICK.setVolatile(t, tick);
    }

    private static void setImuTracker(
        Tracker t, float qw, float qx, float qy, float qz,
        float ax, float ay, float az,
        boolean connected, float ageMs, float accelAgeMs, long nowNs
    ) throws Throwable {
        long accTick = accelReceiptNs(t, connected, nowNs, accelAgeMs);
        setImuTracker(t, qw, qx, qy, qz, ax, ay, az, connected, ageMs, nowNs);
        VH_TRACKER_LAST_ACCEL_WALL_TICK.setVolatile(t, Long.MIN_VALUE);
        VH_TRACKER_LAST_ACCEL_TICK.setVolatile(t, accTick);
    }

    private static void setCalibImuTracker(
        Tracker t, float qw, float qx, float qy, float qz,
        float ax, float ay, float az,
        boolean connected, float ageMs, long nowNs
    ) throws Throwable {
        float alx = 0f, aly = 0f, alz = 0f;
        if (ax != 0f || ay != 0f || az != 0f) {
            // SLIMEHR1/SLIMEHR2 lin_acc is world-frame (q_raw * a_local); calib trackers have allowReset=true
            // so Tracker.getAcceleration() re-applies q_raw. Un-rotate by q_raw^-1 = (qw, -qx, -qy, -qz).
            double iw = qw, ix = -qx, iy = -qy, iz = -qz;
            double tx = 2.0 * (iy * az - iz * ay);
            double ty = 2.0 * (iz * ax - ix * az);
            double tz = 2.0 * (ix * ay - iy * ax);
            alx = (float) (ax + iw * tx + (iy * tz - iz * ty));
            aly = (float) (ay + iw * ty + (iz * tx - ix * tz));
            alz = (float) (az + iw * tz + (ix * ty - iy * tx));
        }
        setImuTracker(t, qw, qx, qy, qz, alx, aly, alz, connected, ageMs, nowNs);
    }

    private static void setCalibImuTracker(
        Tracker t, float qw, float qx, float qy, float qz,
        float ax, float ay, float az,
        boolean connected, float ageMs, float accelAgeMs, long nowNs
    ) throws Throwable {
        long accTick = accelReceiptNs(t, connected, nowNs, accelAgeMs);
        setCalibImuTracker(t, qw, qx, qy, qz, ax, ay, az, connected, ageMs, nowNs);
        VH_TRACKER_LAST_ACCEL_WALL_TICK.setVolatile(t, Long.MIN_VALUE);
        VH_TRACKER_LAST_ACCEL_TICK.setVolatile(t, accTick);
    }

    private static void fillHighConfSlew(HeadingActuator ah, boolean[] tmp7, boolean[] out9) {
        Arrays.fill(out9, false);
        ah.copyHighConfSlewFlags(tmp7);
        System.arraycopy(tmp7, 0, out9, 0, Math.min(tmp7.length, out9.length));
    }

    private static RcTransition findTransitionForRc(List<RcTransition> list, int rcOld, int rcNew) {
        for (RcTransition tr : list) {
            if (tr.rcOld == rcOld && tr.rcNew == rcNew) return tr;
        }
        for (RcTransition tr : list) {
            if (tr.rcNew == rcNew) return tr;
        }
        return null;
    }

    private static ResetEval findResetNear(List<ResetEval> list, double tS, double tolS) {
        ResetEval best = null;
        double bestDt = tolS;
        for (ResetEval re : list) {
            double dt = Math.abs(re.tS - tS);
            if (dt <= bestDt) {
                bestDt = dt;
                best = re;
            }
        }
        return best;
    }

    private static double[] snapshotAllEdges(OnlineTrackerPositionEstimator strap) {
        double[] out = new double[TOTAL_EDGE_SLOTS * 6];
        double[] u6 = new double[6];
        for (int e = 0; e < TOTAL_EDGE_SLOTS; e++) {
            strap.copyEdgeU(e, u6);
            System.arraycopy(u6, 0, out, e * 6, 6);
        }
        return out;
    }

    private static double computeMaxEdgeDiffCm(double[] uFlat, double[] refFlat, OnlineTrackerPositionEstimator strap) {
        double maxDiff = 0.0;
        for (int e = 0; e < OnlineTrackerPositionEstimator.NUM_EDGES; e++) {
            if (!strap.isEdgeActive(e)) continue;
            int off = e * 6;
            double dp = normDiff3(uFlat, off, refFlat, off);
            double dc = normDiff3(uFlat, off + 3, refFlat, off + 3);
            maxDiff = Math.max(maxDiff, Math.max(dp, dc) * 100.0);
        }
        return maxDiff;
    }

    private static float[] applyYawFlat(float[] flat36, int k, double deg) {
        float[] out = flat36.clone();
        double half = Math.toRadians(deg) * 0.5;
        float rw = (float) Math.cos(half);
        float ry = (float) Math.sin(half);
        int o = k * 4;
        float qx = out[o], qy = out[o + 1], qz = out[o + 2], qw = out[o + 3];
        out[o]     = rw * qx + ry * qz;
        out[o + 1] = rw * qy + ry * qw;
        out[o + 2] = rw * qz - ry * qx;
        out[o + 3] = rw * qw - ry * qy;
        return out;
    }

    private static void normQuatXyzwInto(float x, float y, float z, float w, float[] out) {
        double n2 = (double) x * x + (double) y * y + (double) z * z + (double) w * w;
        if (n2 <= 1e-12 || !Double.isFinite(n2)) {
            out[0] = 0f; out[1] = 0f; out[2] = 0f; out[3] = 1f;
            return;
        }
        float inv = (float) (1.0 / Math.sqrt(n2));
        out[0] = x * inv; out[1] = y * inv; out[2] = z * inv; out[3] = w * inv;
    }

    private static void quatToMat3Norm(float qx, float qy, float qz, float qw, double[] out) {
        double n2 = (double) qx * qx + (double) qy * qy + (double) qz * qz + (double) qw * qw;
        double inv = (n2 > 1e-12) ? 1.0 / Math.sqrt(n2) : 1.0;
        double x = qx * inv, y = qy * inv, z = qz * inv, w = qw * inv;
        double xx = x * x, yy = y * y, zz = z * z;
        double xy = x * y, xz = x * z, yz = y * z;
        double xw = x * w, yw = y * w, zw = z * w;
        out[0] = 1.0 - 2.0 * (yy + zz); out[1] = 2.0 * (xy - zw);       out[2] = 2.0 * (xz + yw);
        out[3] = 2.0 * (xy + zw);       out[4] = 1.0 - 2.0 * (xx + zz); out[5] = 2.0 * (yz - xw);
        out[6] = 2.0 * (xz - yw);       out[7] = 2.0 * (yz + xw);       out[8] = 1.0 - 2.0 * (xx + yy);
    }

    private static double[] rotYMat(double rad) {
        double c = Math.cos(rad), s = Math.sin(rad);
        return new double[]{
            c, 0.0, s,
            0.0, 1.0, 0.0,
            -s, 0.0, c
        };
    }

    private static double[] transpose3(double[] a) {
        return new double[]{
            a[0], a[3], a[6],
            a[1], a[4], a[7],
            a[2], a[5], a[8]
        };
    }

    private static double[] mul3(double[] a, double[] b) {
        double[] out = new double[9];
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                out[r * 3 + c] = a[r * 3 + 0] * b[0 * 3 + c]
                    + a[r * 3 + 1] * b[1 * 3 + c]
                    + a[r * 3 + 2] * b[2 * 3 + c];
            }
        }
        return out;
    }

    private static double normDiff3(double[] a, int aOff, double[] b, int bOff) {
        double dx = a[aOff] - b[bOff];
        double dy = a[aOff + 1] - b[bOff + 1];
        double dz = a[aOff + 2] - b[bOff + 2];
        return Math.sqrt(dx * dx + dy * dy + dz * dz);
    }

    private static int readFully(BufferedInputStream bis, byte[] buf, int off, int len) throws IOException {
        int total = 0;
        while (total < len) {
            int n = bis.read(buf, off + total, len - total);
            if (n < 0) break;
            total += n;
        }
        return total;
    }

    private static volatile String cachedServerJarSha256 = null;

    private static String sha256OfFile(Path path) {
        if (path == null || !Files.isRegularFile(path)) return "";
        try (InputStream in = Files.newInputStream(path)) {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] buf = new byte[65536];
            int n;
            while ((n = in.read(buf)) > 0) {
                md.update(buf, 0, n);
            }
            byte[] digest = md.digest();
            StringBuilder sb = new StringBuilder(64);
            for (byte b : digest) {
                sb.append(String.format(Locale.US, "%02x", b & 0xFF));
            }
            return sb.toString();
        } catch (Exception e) {
            return "";
        }
    }

    private static String resolveServerJarSha256() {
        String cached = cachedServerJarSha256;
        if (cached != null) return cached;
        String computed = "";
        try {
            CodeSource cs = IkHeadingManager.class.getProtectionDomain().getCodeSource();
            if (cs != null && cs.getLocation() != null) {
                computed = sha256OfFile(Paths.get(cs.getLocation().toURI()));
            }
        } catch (Exception ignored) {
            computed = "";
        }
        cachedServerJarSha256 = computed;
        return computed;
    }

    private static double round1(double v) { return Double.isFinite(v) ? Math.round(v * 10.0) / 10.0 : 0.0; }
    private static double round2(double v) { return Double.isFinite(v) ? Math.round(v * 100.0) / 100.0 : 0.0; }
    private static double round3(double v) { return Double.isFinite(v) ? Math.round(v * 1000.0) / 1000.0 : 0.0; }
    private static double round4(double v) { return Double.isFinite(v) ? Math.round(v * 10000.0) / 10000.0 : 0.0; }
    private static double round6(double v) { return Double.isFinite(v) ? Math.round(v * 1000000.0) / 1000000.0 : 0.0; }

    private static int encodeAhState(String state) {
        if (state == null) return -1;
        return switch (state) {
            case "WARMING" -> 0;
            case "CORRECTING" -> 1;
            case "MONITORING" -> 2;
            case "PAUSED_POSTURE" -> 3;
            case "PAUSED_CALIB" -> 5;
            case "RESET" -> 4;
            default -> -1;
        };
    }

    private static void putTrackerPos3(ByteBuffer bb, int off, Tracker t, Bone fallbackBone) {
        Vector3 p = (t != null) ? t.getPosition() : null;
        if (p == null || !Float.isFinite(p.getX()) || !Float.isFinite(p.getY()) || !Float.isFinite(p.getZ())) {
            p = fallbackBone.getTailPosition();
        }
        bb.putFloat(off + 0, p.getX());
        bb.putFloat(off + 4, p.getY());
        bb.putFloat(off + 8, p.getZ());
    }

    private static void writeLivePoseFrame(
        ByteBuffer bb,
        byte[] buf,
        BufferedOutputStream out,
        double tS,
        int frameIdx,
        int rc,
        Bone[] bones,
        HumanSkeleton skel,
        float[] cachedDumpPos18x6,
        boolean[] cachedDumpPosValid18,
        Tracker[] computedLegTrackers5,
        Bone[] computedLegBones5,
        double[] curApp,
        double[] curTgt,
        String curState,
        AnalyticalSmoothSpine spine,
        OnlineTrackerPositionEstimator strap,
        HeadingActuator ah,
        HeadingActuator.HeadingSnapshot ahSnap,
        HmdRecenterGuard recenterGuard,
        float curFloorGain,
        OnlineMountingEstimator onlineMounting,
        SeatedLyingDriftEstimator.SeatedDriftTelemetry seatedTel,
        boolean shiftDetectedNow,
        boolean swapActiveNow,
        double[][] tmpUEdges8,
        boolean dumpUAlreadyPopulated,
        double[] cachedEdgeMinEig9,
        float[] tmpMountDeg7,
        double[] tmpSvfInfo9,
        double[] ignoreYawUndoDeg
    ) throws IOException {
        bb.putDouble(0, tS);
        bb.putInt(8, frameIdx);
        bb.putInt(12, rc);
        int off = 16;
        for (int b = 0; b < N_DUMP_BONES; b++) {
            Bone bone = bones[b];
            float hx, hy, hz, tx, ty, tz;
            if (cachedDumpPosValid18[b]) {
                int pOff = b * 6;
                hx = cachedDumpPos18x6[pOff + 0];
                hy = cachedDumpPos18x6[pOff + 1];
                hz = cachedDumpPos18x6[pOff + 2];
                tx = cachedDumpPos18x6[pOff + 3];
                ty = cachedDumpPos18x6[pOff + 4];
                tz = cachedDumpPos18x6[pOff + 5];
            } else {
                Vector3 hp = bone.getPosition();
                Vector3 tp = bone.getTailPosition();
                hx = hp.getX(); hy = hp.getY(); hz = hp.getZ();
                tx = tp.getX(); ty = tp.getY(); tz = tp.getZ();
            }
            Quaternion gq = bone.getGlobalRotation();
            Quaternion oq = bone.getRotationOffset();
            double gx = gq.getX(), gy = gq.getY(), gz = gq.getZ(), gw = gq.getW();
            double ox = oq.getX(), oy = oq.getY(), oz = oq.getZ(), ow = oq.getW();
            // q = gq * oq.inv()
            double qw = gw * ow + gx * ox + gy * oy + gz * oz;
            double qx = -gw * ox + gx * ow - gy * oz + gz * oy;
            double qy = -gw * oy + gx * oz + gy * ow - gz * ox;
            double qz = -gw * oz - gx * oy + gy * ox + gz * ow;
            double n2 = qw * qw + qx * qx + qy * qy + qz * qz;
            double inv = (n2 > 1e-12 && Double.isFinite(n2)) ? 1.0 / Math.sqrt(n2) : 0.0;
            if (inv == 0.0) {
                qx = 0.0; qy = 0.0; qz = 0.0; qw = 1.0;
            } else {
                qx *= inv; qy *= inv; qz *= inv; qw *= inv;
            }
            bb.putFloat(off + 0, hx);
            bb.putFloat(off + 4, hy);
            bb.putFloat(off + 8, hz);
            bb.putFloat(off + 12, tx);
            bb.putFloat(off + 16, ty);
            bb.putFloat(off + 20, tz);
            bb.putFloat(off + 24, (float) qx);
            bb.putFloat(off + 28, (float) qy);
            bb.putFloat(off + 32, (float) qz);
            bb.putFloat(off + 36, (float) qw);
            off += 40;
        }
        for (int j = 0; j < N_IMUS; j++) {
            double appDeg = ah.getPausedForCalibration() ? 0.0 : curApp[j];
            double tgtDeg = curTgt[j];
            if (j < N_MOUNT_SLOTS) {
                float yc = onlineMounting.getYawCompRad(j);
                if (Math.abs(yc) > 1e-5f) {
                    double ycDeg = yc * RAD_TO_DEG;
                    appDeg = IkMath.INSTANCE.wrapDeg(appDeg + ycDeg);
                    tgtDeg = IkMath.INSTANCE.wrapDeg(tgtDeg + ycDeg);
                }
            }
            if (ignoreYawUndoDeg != null && Math.abs(ignoreYawUndoDeg[j]) > 1e-9) {
                appDeg = IkMath.INSTANCE.wrapDeg(appDeg + ignoreYawUndoDeg[j]);
                tgtDeg = IkMath.INSTANCE.wrapDeg(tgtDeg + ignoreYawUndoDeg[j]);
            }
            bb.putFloat(736 + j * 4, (float) appDeg);
            bb.putFloat(772 + j * 4, (float) tgtDeg);
        }
        bb.putInt(808, encodeAhState(ah.getPausedForCalibration() ? "PAUSED_CALIB" : curState));
        int lFlags = 0;
        if (spine.isActive()) lFlags |= (1 << 0);
        if (strap.isAllGreen()) lFlags |= (1 << 1);
        if (strap.isLockedGreen()) lFlags |= (1 << 2);
        for (int e = 0; e < TOTAL_EDGE_SLOTS; e++) {
            if (strap.isEdgeGreen(e)) lFlags |= (1 << (3 + e));
            if (strap.isEdgeSuspectedSlip(e)) lFlags |= (1 << (13 + e));
        }
        if (ahSnap.getSvfBandOk()) lFlags |= (1 << 12);
        if (recenterGuard.isStabilizing()) lFlags |= (1 << 22);
        if (skel.getLegTweaks().isStandingActiveForTest()) lFlags |= (1 << 23);
        if (recenterGuard.isHmdLost()) lFlags |= (1 << 24);
        if (seatedTel != null && seatedTel.getSeatedPostureActive()) lFlags |= (1 << 25);
        if (onlineMounting.getEnabled() && onlineMounting.maxOffsetDeg() > 0.05) lFlags |= (1 << 26);
        if (shiftDetectedNow) lFlags |= (1 << 28);
        if (swapActiveNow) lFlags |= (1 << 29);
        bb.putInt(812, lFlags);
        bb.putFloat(816, curFloorGain);
        bb.putInt(820, strap.nGreenEdges());

        // [824..1015] u_hat_live[8][6] (192 B)
        for (int e = 0; e < OnlineTrackerPositionEstimator.NUM_EDGES; e++) {
            if (!dumpUAlreadyPopulated) {
                strap.copyEdgeU(e, tmpUEdges8[e]);
            }
            int eBase = 824 + e * 24;
            double[] ue = tmpUEdges8[e];
            bb.putFloat(eBase + 0, (float) ue[0]);
            bb.putFloat(eBase + 4, (float) ue[1]);
            bb.putFloat(eBase + 8, (float) ue[2]);
            bb.putFloat(eBase + 12, (float) ue[3]);
            bb.putFloat(eBase + 16, (float) ue[4]);
            bb.putFloat(eBase + 20, (float) ue[5]);
        }

        // [1016..1051] edge_min_eig[9] (36 B) from 1 Hz cached StrapSnapshot
        for (int e = 0; e < TOTAL_EDGE_SLOTS; e++) {
            bb.putFloat(1016 + e * 4, (float) cachedEdgeMinEig9[e]);
        }

        // [1052..1079] online_mount_deg[7] (28 B) reused from main loop copy
        for (int k = 0; k < N_MOUNT_SLOTS; k++) {
            bb.putFloat(1052 + k * 4, tmpMountDeg7[k]);
        }

        // [1080..1151] seated_applied_deg[9] + seated_est_dpm[9] (72 B)
        double[] sApp = (seatedTel != null) ? seatedTel.getAppliedSeatedDeg() : null;
        double[] sEst = (seatedTel != null) ? seatedTel.getEstDriftDpm() : null;
        for (int k = 0; k < N_IMUS; k++) {
            bb.putFloat(1080 + k * 4, (sApp != null && k < sApp.length) ? (float) sApp[k] : 0f);
            bb.putFloat(1116 + k * 4, (sEst != null && k < sEst.length) ? (float) sEst[k] : 0f);
        }

        // [1152..1187] hd_weight[9] (36 B): constant 1.0f (K9 retired in alpha/v2; ABI preserved)
        for (int k = 0; k < N_IMUS; k++) {
            bb.putFloat(1152 + k * 4, 1.0f);
        }

        // [1188..1223] svf_node_info[9] (36 B)
        for (int k = 0; k < N_IMUS; k++) {
            tmpSvfInfo9[k] = ah.getSvfNodeInfo(k);
            bb.putFloat(1188 + k * 4, (float) tmpSvfInfo9[k]);
        }

        // [1224..1283] computed_leg_pos[5][3] (60 B): post-LegTweaks HIP, L_KNEE, R_KNEE, L_FOOT, R_FOOT
        for (int ci = 0; ci < 5; ci++) {
            putTrackerPos3(bb, 1224 + ci * 12, computedLegTrackers5[ci], computedLegBones5[ci]);
        }

        // [1284..1287] leg_tweaks_blend (4 B)
        bb.putFloat(1284, skel.getLegTweaks().getStandingBlendForTest());

        out.write(buf, 0, DUMP_RECORD_BYTES);
    }

    private static TraceConfig parseTraceConfig(
        String rawWindow, double rawHz, Path traceOutPath, Path dumpPosePath, Path outPath
    ) {
        String[] parts = rawWindow.split(":", -1);
        if (parts.length != 2) {
            throw new IllegalArgumentException("Invalid --trace-window (expected t0:t1): " + rawWindow);
        }
        double t0 = Double.parseDouble(parts[0].trim());
        double t1 = Double.parseDouble(parts[1].trim());
        if (!Double.isFinite(t0) || !Double.isFinite(t1) || t0 > t1) {
            throw new IllegalArgumentException("Invalid --trace-window bounds (expected finite t0 <= t1): " + rawWindow);
        }
        if (!Double.isFinite(rawHz) || rawHz <= 0.0) {
            throw new IllegalArgumentException("--trace-hz must be finite and > 0, got " + rawHz);
        }
        double clampedHz = Math.max(0.1, Math.min(200.0, rawHz));
        Path resolvedOut = traceOutPath;
        if (resolvedOut == null) {
            if (dumpPosePath != null) resolvedOut = Paths.get(dumpPosePath.toString() + ".trace.csv");
            else if (outPath != null) resolvedOut = Paths.get(outPath.toString() + ".trace.csv");
            else throw new IllegalArgumentException("--trace-out is required when --trace-window is set without --dump-live-pose");
        }
        return new TraceConfig(t0, t1, clampedHz, resolvedOut);
    }

    private static void writeTraceCsvHeader(BufferedWriter out) throws IOException {
        StringBuilder sb = new StringBuilder(1024);
        sb.append("t_s,frame,rc,hmd_yaw_deg,hmd_y_m,paused_posture,sideways_gaze,bg_seq,k9_damped_count");
        for (String s : TRACE_SLOT_NAMES) {
            sb.append(",raw_yaw_").append(s)
              .append(",applied_yaw_").append(s)
              .append(",online_yaw_").append(s)
              .append(",bg_delta_").append(s)
              .append(",strap_green_").append(s)
              .append(",disturbed_").append(s);
        }
        sb.append('\n');
        out.write(sb.toString());
    }

    private static boolean isSlotStrapGreen(
        OnlineTrackerPositionEstimator strap, boolean[] activeEdgeFlags,
        int[] edgeParentIdx, int[] edgeChildIdx, int slot
    ) {
        for (int e = 0; e < TOTAL_EDGE_SLOTS; e++) {
            if (!activeEdgeFlags[e]) continue;
            if (((slot == 0 && edgeParentIdx[e] == 0) || (slot > 0 && edgeChildIdx[e] == slot)) && strap.isEdgeGreen(e)) {
                return true;
            }
        }
        return false;
    }

    private static double cleanTraceDouble(double val) {
        return (Double.isFinite(val) && Math.abs(val) >= 1e-9) ? val : 0.0;
    }

    private static void writeTraceCsvRow(
        BufferedWriter out, StringBuilder sb, double tS, int fIdx, int rc,
        float hnx, float hny, float hnz, float hnw, float hpy,
        HeadingActuator ah, OnlineTrackerPositionEstimator strap,
        BackgroundReferenceEstimator bgRef,
        boolean bgRefEnabled,
        double[] rAdj, double[] curApp, boolean[] activeEdgeFlags,
        int[] edgeParentIdx, int[] edgeChildIdx
    ) throws IOException {
        double hmdYawDeg = IkMath.hmdYawRad(hnx, hny, hnz, hnw) * RAD_TO_DEG;
        long bgSeq = 0L;
        if (bgRefEnabled) {
            BackgroundReferenceEstimator.BackgroundReferenceResult br = bgRef.getLatestResult();
            if (br != null && br.valid) bgSeq = br.solveSeq;
        }

        sb.setLength(0);
        sb.append(String.format(
            Locale.US, "%.6f,%d,%d,%.3f,%.4f,%d,%d,%d,%d",
            cleanTraceDouble(tS), fIdx, rc, cleanTraceDouble(hmdYawDeg), cleanTraceDouble(hpy),
            ah.isPausedPosture() ? 1 : 0, ah.isSidewaysGaze() ? 1 : 0, bgSeq, 0
        ));
        for (int k = 0; k < N_IMUS; k++) {
            double rawYaw = cleanTraceDouble(IkMath.verticalYawDegFromMat3(rAdj, k * 9));
            double appYaw = cleanTraceDouble(curApp[k]);
            double onlYaw = cleanTraceDouble(ah.getOnlineAppliedYawDeg(k));
            double bgD = cleanTraceDouble(IkMath.INSTANCE.wrapDeg(appYaw - onlYaw));
            int grn = isSlotStrapGreen(strap, activeEdgeFlags, edgeParentIdx, edgeChildIdx, k) ? 1 : 0;
            int dst = 0;
            sb.append(String.format(Locale.US, ",%.3f,%.3f,%.3f,%.3f,%d,%d", rawYaw, appYaw, onlYaw, bgD, grn, dst));
        }
        sb.append('\n');
        out.write(sb.toString());
    }

    private static List<Double> roundArray(double[] arr, int decimals) {
        double scale = Math.pow(10.0, decimals);
        List<Double> out = new ArrayList<>(arr.length);
        for (double v : arr) {
            out.add(Double.isFinite(v) ? Math.round(v * scale) / scale : 0.0);
        }
        return out;
    }

    // -------------------------------------------------------------------------
    // Pillar D: Calibration & HumanSkeleton Applied Parity Evaluator (KPI-10/11)
    // -------------------------------------------------------------------------

    private static final class CalibSliceSpec {
        final String label;
        final String fileName;
        final double tStartS;
        final double tEndS;
        final int stride;
        final boolean expectOk;
        final boolean cleanRepeatabilityGroup;

        CalibSliceSpec(
            String label, String fileName, double tStartS, double tEndS,
            int stride, boolean expectOk, boolean cleanRepeatabilityGroup
        ) {
            this.label = label;
            this.fileName = fileName;
            this.tStartS = tStartS;
            this.tEndS = tEndS;
            this.stride = stride;
            this.expectOk = expectOk;
            this.cleanRepeatabilityGroup = cleanRepeatabilityGroup;
        }
    }

    private static final class ContinuousMountArmSpec {
        final String label;
        final String fileName;
        final double tStartS;
        final Double tEndS;
        final double maxBodyEndDriftDeg;
        final double maxArmEndDriftDeg;
        final Integer maxWeakActiveStraps;

        ContinuousMountArmSpec(
            String label, String fileName, double tStartS, Double tEndS,
            double maxBodyEndDriftDeg, double maxArmEndDriftDeg, Integer maxWeakActiveStraps
        ) {
            this.label = label;
            this.fileName = fileName;
            this.tStartS = tStartS;
            this.tEndS = tEndS;
            this.maxBodyEndDriftDeg = maxBodyEndDriftDeg;
            this.maxArmEndDriftDeg = maxArmEndDriftDeg;
            this.maxWeakActiveStraps = maxWeakActiveStraps;
        }
    }

    private static final class CalibRig {
        final Tracker head;
        final Tracker lHand;
        final Tracker rHand;
        final Tracker[] imus;
        final HumanPoseManager hpm;
        final HumanSkeleton skel;
        final IkHeadingManager mgr;

        CalibRig(
            Tracker head, Tracker lHand, Tracker rHand, Tracker[] imus,
            HumanPoseManager hpm, HumanSkeleton skel, IkHeadingManager mgr
        ) {
            this.head = head;
            this.lHand = lHand;
            this.rHand = rHand;
            this.imus = imus;
            this.hpm = hpm;
            this.skel = skel;
            this.mgr = mgr;
        }
    }

    private static Map<SkeletonConfigOffsets, Float> rawDefaultOffsets() {
        Map<SkeletonConfigOffsets, Float> m = new LinkedHashMap<>();
        m.put(SkeletonConfigOffsets.HEAD, 0.10f);
        m.put(SkeletonConfigOffsets.NECK, 0.10f);
        m.put(SkeletonConfigOffsets.UPPER_CHEST, 0.16f);
        m.put(SkeletonConfigOffsets.CHEST, 0.16f);
        m.put(SkeletonConfigOffsets.WAIST, 0.20f);
        m.put(SkeletonConfigOffsets.HIP, 0.04f);
        m.put(SkeletonConfigOffsets.UPPER_LEG, 0.42f);
        m.put(SkeletonConfigOffsets.LOWER_LEG, 0.50f);
        m.put(SkeletonConfigOffsets.UPPER_ARM, 0.26f);
        m.put(SkeletonConfigOffsets.LOWER_ARM, 0.26f);
        m.put(SkeletonConfigOffsets.HIPS_WIDTH, 0.26f);
        m.put(SkeletonConfigOffsets.SHOULDERS_WIDTH, 0.35f);
        m.put(SkeletonConfigOffsets.SHOULDERS_DISTANCE, 0.08f);
        return m;
    }

    private static Tracker makeCalibTracker(
        int id, String name, TrackerPosition pos,
        boolean hasPos, boolean hasRot, boolean allowReset, boolean isHmd
    ) {
        Tracker t = new Tracker(
            null, id, name, name, pos, null,
            hasPos, hasRot, !isHmd && !hasPos,
            false, false, false, null,
            false, false, allowReset, allowReset,
            false, isHmd, false, false,
            MagnetometerStatus.NOT_SUPPORTED, TrackerDataType.ROTATION, false
        );
        t.setStatus(TrackerStatus.OK);
        try {
            MH_TRACKER_SET_ROT.invokeExact(t, 1.0f, 0.0f, 0.0f, 0.0f);
        } catch (Throwable ex) {
            throw new RuntimeException(ex);
        }
        return t;
    }

    private static CalibRig createCalibRig(
        Map<SkeletonConfigOffsets, Float> initOffsets,
        boolean includeHands,
        boolean handsHaveRot,
        boolean assignedImus
    ) {
        Tracker head = makeCalibTracker(0, "HEAD", TrackerPosition.HEAD, true, true, true, true);
        Tracker lHand = includeHands
            ? makeCalibTracker(10, "LEFT_HAND", TrackerPosition.LEFT_HAND, true, handsHaveRot, false, false) : null;
        Tracker rHand = includeHands
            ? makeCalibTracker(11, "RIGHT_HAND", TrackerPosition.RIGHT_HAND, true, handsHaveRot, false, false) : null;
        TrackerPosition[] imuPos = {
            TrackerPosition.HIP, TrackerPosition.WAIST, TrackerPosition.CHEST,
            TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG,
            TrackerPosition.LEFT_LOWER_LEG, TrackerPosition.RIGHT_LOWER_LEG,
            TrackerPosition.LEFT_UPPER_ARM, TrackerPosition.RIGHT_UPPER_ARM
        };
        Tracker[] imus = new Tracker[N_IMUS];
        List<Tracker> all = new ArrayList<>(12);
        all.add(head);
        if (lHand != null) all.add(lHand);
        if (rHand != null) all.add(rHand);
        for (int k = 0; k < N_IMUS; k++) {
            imus[k] = makeCalibTracker(1 + k, "CAL_" + IMU_NAMES[k], assignedImus ? imuPos[k] : null, false, true, true, false);
            all.add(imus[k]);
        }
        HumanPoseManager hpm = new HumanPoseManager(all, initOffsets);
        HumanSkeleton skel = hpm.getSkeleton();
        skel.getHighRateRecorder().setFallbackTrackersOverride(all);
        IkHeadingManager mgr = skel.getIkHeadingManager();
        return new CalibRig(head, lHand, rHand, imus, hpm, skel, mgr);
    }

    private static void eulerYzxToXyzw(double yawDeg, double pitchDeg, double rollDeg, float[] out4) {
        double hx = Math.toRadians(pitchDeg) * 0.5;
        double hy = Math.toRadians(yawDeg) * 0.5;
        double hz = Math.toRadians(rollDeg) * 0.5;
        double cx = Math.cos(hx), sx = Math.sin(hx);
        double cy = Math.cos(hy), sy = Math.sin(hy);
        double cz = Math.cos(hz), sz = Math.sin(hz);
        // Y * Z * X order matching EulerOrder.YZX
        double w1 = cy, y1 = sy;
        double w2 = w1 * cz, x2 = -y1 * sz, y2 = y1 * cz, z2 = w1 * sz;
        double w3 = w2 * cx - x2 * sx;
        double x3 = w2 * sx + x2 * cx;
        double y3 = y2 * cx + z2 * sx;
        double z3 = z2 * cx - y2 * sx;
        double inv = 1.0 / Math.max(1e-12, Math.sqrt(w3 * w3 + x3 * x3 + y3 * y3 + z3 * z3));
        out4[0] = (float) (x3 * inv);
        out4[1] = (float) (y3 * inv);
        out4[2] = (float) (z3 * inv);
        out4[3] = (float) (w3 * inv);
    }

    private static void quatMulXyzw(float[] a, float[] b, float[] out) {
        float ax = a[0], ay = a[1], az = a[2], aw = a[3];
        float bx = b[0], by = b[1], bz = b[2], bw = b[3];
        out[0] = aw * bx + ax * bw + ay * bz - az * by;
        out[1] = aw * by - ax * bz + ay * bw + az * bx;
        out[2] = aw * bz + ax * by - ay * bx + az * bw;
        out[3] = aw * bw - ax * bx - ay * by - az * bz;
        normQuatXyzwInto(out[0], out[1], out[2], out[3], out);
    }

    private static void quatConjugateXyzw(float[] q, float[] out) {
        out[0] = -q[0]; out[1] = -q[1]; out[2] = -q[2]; out[3] = q[3];
    }

    private static void quatRotateVecXyzw(float[] q, double vx, double vy, double vz, double[] out3) {
        double qx = q[0], qy = q[1], qz = q[2], qw = q[3];
        double tx = 2.0 * (qy * vz - qz * vy);
        double ty = 2.0 * (qz * vx - qx * vz);
        double tz = 2.0 * (qx * vy - qy * vx);
        out3[0] = vx + qw * tx + (qy * tz - qz * ty);
        out3[1] = vy + qw * ty + (qz * tx - qx * tz);
        out3[2] = vz + qw * tz + (qx * ty - qy * tx);
    }

    private static double getOffsetCm(HumanPoseManager hpm, SkeletonConfigOffsets off) {
        return hpm.getOffset(off) * 100.0;
    }

    private static Map<String, Object> evaluatePostApplyOnRealSkeleton(
        CalibRig rig,
        double standEyePlusFloorCm,
        double expectedFloorCm
    ) throws Throwable {
        long finalNs = 9_900_000_000_000L;
        setTrackerPose(rig.head, 0f, (float) (standEyePlusFloorCm / 100.0), 0f, 1f, 0f, 0f, 0f, true, 0f, finalNs);
        if (rig.lHand != null) {
            setTrackerPose(rig.lHand, -0.35f, (float) (standEyePlusFloorCm / 100.0 - 0.65), 0f, 1f, 0f, 0f, 0f, false, 0f, finalNs);
        }
        if (rig.rHand != null) {
            setTrackerPose(rig.rHand, +0.35f, (float) (standEyePlusFloorCm / 100.0 - 0.65), 0f, 1f, 0f, 0f, 0f, false, 0f, finalNs);
        }
        for (int k = 0; k < N_IMUS; k++) {
            Tracker imu = rig.imus[k];
            setImuTracker(imu, 1f, 0f, 0f, 0f, 0f, 0f, 0f, true, 0f, finalNs);
            MH_RESETS_SET_MOUNTING.invokeExact(imu.getResetsHandler(), 1f, 0f, 0f, 0f);
            MH_RESETS_RESET_FULL.invokeExact(imu.getResetsHandler(), 1f, 0f, 0f, 0f);
        }
        rig.skel.updatePose(finalNs);

        double userHeightCm = rig.hpm.getUserHeightFromConfig() * 100.0;
        double lFootYCm = rig.skel.getLeftFootBone().getPosition().getY() * 100.0;
        double rFootYCm = rig.skel.getRightFootBone().getPosition().getY() * 100.0;
        double footYCm = 0.5 * (lFootYCm + rFootYCm);
        double floorClosureErrCm = footYCm - expectedFloorCm;

        Map<String, Object> bonesCm = new LinkedHashMap<>();
        bonesCm.put("head", round3(getOffsetCm(rig.hpm, SkeletonConfigOffsets.HEAD)));
        bonesCm.put("neck", round3(getOffsetCm(rig.hpm, SkeletonConfigOffsets.NECK)));
        bonesCm.put("upper_chest", round3(getOffsetCm(rig.hpm, SkeletonConfigOffsets.UPPER_CHEST)));
        bonesCm.put("chest", round3(getOffsetCm(rig.hpm, SkeletonConfigOffsets.CHEST)));
        bonesCm.put("waist", round3(getOffsetCm(rig.hpm, SkeletonConfigOffsets.WAIST)));
        bonesCm.put("hip", round3(getOffsetCm(rig.hpm, SkeletonConfigOffsets.HIP)));
        bonesCm.put("upper_leg", round3(getOffsetCm(rig.hpm, SkeletonConfigOffsets.UPPER_LEG)));
        bonesCm.put("lower_leg", round3(getOffsetCm(rig.hpm, SkeletonConfigOffsets.LOWER_LEG)));
        bonesCm.put("hips_width", round3(getOffsetCm(rig.hpm, SkeletonConfigOffsets.HIPS_WIDTH)));
        bonesCm.put("upper_arm", round3(getOffsetCm(rig.hpm, SkeletonConfigOffsets.UPPER_ARM)));
        bonesCm.put("lower_arm", round3(getOffsetCm(rig.hpm, SkeletonConfigOffsets.LOWER_ARM)));
        bonesCm.put("torso", round3(
            getOffsetCm(rig.hpm, SkeletonConfigOffsets.UPPER_CHEST)
            + getOffsetCm(rig.hpm, SkeletonConfigOffsets.CHEST)
            + getOffsetCm(rig.hpm, SkeletonConfigOffsets.WAIST)
        ));

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("user_height_from_config_cm", round3(userHeightCm));
        out.put("foot_y_cm", round3(footYCm));
        out.put("left_foot_y_cm", round3(lFootYCm));
        out.put("right_foot_y_cm", round3(rFootYCm));
        out.put("floor_closure_err_cm", round3(floorClosureErrCm));
        out.put("bones_cm", bonesCm);
        return out;
    }

    @FunctionalInterface
    private interface SliceFrameVisitor {
        void onFrame(long nowNs, double ts, boolean hmdConn, float hpy, double hr11, float[] qImuXyzw);
    }

    private static final class StandCaptureBuf {
        double[] tSec = new double[4096];
        double[] hpy = new double[4096];
        double[] hr11 = new double[4096];
        boolean[] hmdConn = new boolean[4096];
        float[] qImu = new float[4096 * N_IMUS * 4];
        int size = 0;

        void add(double ts, boolean conn, float y, double r11, float[] qFlat) {
            if (size >= tSec.length) {
                int cap = tSec.length * 2;
                tSec = Arrays.copyOf(tSec, cap);
                hpy = Arrays.copyOf(hpy, cap);
                hr11 = Arrays.copyOf(hr11, cap);
                hmdConn = Arrays.copyOf(hmdConn, cap);
                qImu = Arrays.copyOf(qImu, cap * N_IMUS * 4);
            }
            tSec[size] = ts;
            hpy[size] = y;
            hr11[size] = r11;
            hmdConn[size] = conn;
            System.arraycopy(qFlat, 0, qImu, size * N_IMUS * 4, N_IMUS * 4);
            size++;
        }
    }

    private static double alignedImuR11(float[] qImuXyzw, int frameBase, int k, Quaternion qStand) {
        int off = frameBase + k * 4;
        double ax = qImuXyzw[off + 0];
        double ay = qImuXyzw[off + 1];
        double az = qImuXyzw[off + 2];
        double aw = qImuXyzw[off + 3];
        double bx = -qStand.getX();
        double by = -qStand.getY();
        double bz = -qStand.getZ();
        double bw = qStand.getW();
        double rx = aw * bx + ax * bw + ay * bz - az * by;
        double rz = aw * bz + ax * by - ay * bx + az * bw;
        return 1.0 - 2.0 * (rx * rx + rz * rz);
    }

    private static int selectUprightStandYSamples(
        double[] ySmooth,
        boolean[] hmdConnArr,
        double[] hr11Arr,
        float[] qImuArr,
        int n,
        Quaternion[] qStand,
        boolean[] connected,
        int[] slots,
        double minHr11,
        double minImuR11,
        double[] outUpY
    ) {
        int upCnt = 0;
        int strideFloats = N_IMUS * 4;
        for (int i = 0; i < n; i++) {
            if (!hmdConnArr[i] || !Double.isFinite(ySmooth[i]) || hr11Arr[i] <= minHr11) continue;
            int frameBase = i * strideFloats;
            boolean ok = true;
            for (int slot : slots) {
                if (connected != null && slot < connected.length && !connected[slot]) continue;
                if (slot >= qStand.length || qStand[slot] == null) continue;
                if (alignedImuR11(qImuArr, frameBase, slot, qStand[slot]) <= minImuR11) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                outUpY[upCnt++] = ySmooth[i];
            }
        }
        return upCnt;
    }

    private static int streamCalibSlice(
        Path slimebinPath,
        CalibRig rig,
        double tStartS,
        double tEndS,
        int stride,
        SliceFrameVisitor visitor
    ) throws Throwable {
        return streamCalibSlice(slimebinPath, rig, tStartS, tEndS, stride, false, visitor);
    }

    private static int streamCalibSlice(
        Path slimebinPath,
        CalibRig rig,
        double tStartS,
        double tEndS,
        int stride,
        boolean respectPauseFlag,
        SliceFrameVisitor visitor
    ) throws Throwable {
        long t0Ns;
        long startNs;
        long endNs;
        int nTotal;
        RecordLayout hrLayout = RecordLayout.readFromFile(slimebinPath);
        int recBytes = hrLayout.recordBytes;
        byte[] tsBuf = new byte[8];
        ByteBuffer tsBb = ByteBuffer.wrap(tsBuf).order(ByteOrder.LITTLE_ENDIAN);
        try (RandomAccessFile raf = new RandomAccessFile(slimebinPath.toFile(), "r")) {
            nTotal = (int) ((raf.length() - HEADER_BYTES) / recBytes);
            raf.seek(HEADER_BYTES);
            raf.readFully(tsBuf);
            t0Ns = tsBb.getLong(0);
            startNs = t0Ns + Math.round(tStartS * 1e9);
            endNs = (tEndS >= 1e8 || Double.isInfinite(tEndS)) ? Long.MAX_VALUE : (t0Ns + Math.round(tEndS * 1e9));
        }

        int lo = 0, hi = nTotal;
        try (RandomAccessFile raf = new RandomAccessFile(slimebinPath.toFile(), "r")) {
            while (lo < hi) {
                int mid = (lo + hi) >>> 1;
                raf.seek(HEADER_BYTES + (long) mid * recBytes);
                raf.readFully(tsBuf);
                if (tsBb.getLong(0) < startNs) lo = mid + 1;
                else hi = mid;
            }
        }

        int fedFrames = 0;
        double nextTargetS = -1e9;
        float[] qScratch = new float[4];
        float[] qImuFlat = new float[N_IMUS * 4];
        final int chunkFrames = 2048;
        byte[] chunk = new byte[chunkFrames * recBytes];
        try (BufferedInputStream bis = new BufferedInputStream(new FileInputStream(slimebinPath.toFile()), 1 << 20)) {
            long toSkip = HEADER_BYTES + (long) lo * recBytes;
            while (toSkip > 0L) {
                long sk = bis.skip(toSkip);
                if (sk <= 0L) {
                    if (bis.read() < 0) break;
                    toSkip--;
                } else {
                    toSkip -= sk;
                }
            }

            ImuPacketHistory packets = new ImuPacketHistory(hrLayout);
            int fIdx = lo;
            boolean done = false;
            boolean curCalPause = false;
            while (fIdx < nTotal && !done) {
                int batch = Math.min(chunkFrames, nTotal - fIdx);
                int got = readFully(bis, chunk, 0, batch * recBytes);
                int nBat = got / recBytes;
                if (nBat <= 0) break;
                ByteBuffer bb = ByteBuffer.wrap(chunk, 0, nBat * recBytes).order(ByteOrder.LITTLE_ENDIAN);
                for (int b = 0; b < nBat; b++, fIdx++) {
                    int base = b * recBytes;
                    long nowNs = bb.getLong(base);
                    packets.accept(bb, base);
                    if (nowNs > endNs) {
                        done = true;
                        break;
                    }
                    double ts = (nowNs - t0Ns) * 1e-9;
                    if (stride > 1 && ((fIdx - lo) % stride != 0)) continue;
                    if (stride <= 0) {
                        // sentinel: 25 Hz decimation mode
                        if (ts < nextTargetS) continue;
                        nextTargetS = ts + 0.040 - 1e-6;
                    }

                    int flags = bb.getInt(base + 16);
                    if (respectPauseFlag) {
                        boolean recPaused = (flags & HR_FLAG_PAUSE_TRACKING) != 0;
                        if (recPaused != curCalPause) {
                            rig.skel.setPauseTracking(recPaused, "calib-window");
                            curCalPause = recPaused;
                        }
                    }
                    boolean hmdConn = (flags & (1 << 12)) != 0;
                    int hOff = base + hrLayout.nativeOff(0);
                    float hpx = bb.getFloat(hOff), hpy = bb.getFloat(hOff + 4), hpz = bb.getFloat(hOff + 8);
                    normQuatXyzwInto(bb.getFloat(hOff + 12), bb.getFloat(hOff + 16), bb.getFloat(hOff + 20), bb.getFloat(hOff + 24), qScratch);
                    setTrackerPose(rig.head, hpx, hpy, hpz, qScratch[3], qScratch[0], qScratch[1], qScratch[2], hmdConn, bb.getFloat(hOff + hrLayout.nativeAgeOff), nowNs);
                    if (hrLayout.isV2) setTrackerOptical(rig.head, bb, hOff, hrLayout, flags, 0);
                    double hr11 = 1.0 - 2.0 * (qScratch[0] * qScratch[0] + qScratch[2] * qScratch[2]);

                    if (rig.lHand != null) {
                        boolean lc = (flags & (1 << 13)) != 0;
                        int lOff = base + hrLayout.nativeOff(1);
                        normQuatXyzwInto(bb.getFloat(lOff + 12), bb.getFloat(lOff + 16), bb.getFloat(lOff + 20), bb.getFloat(lOff + 24), qScratch);
                        if (hrLayout.isV2 && (flags & (1 << (HR_FLAG_OPTICAL_OPENVR_BASE + 1))) != 0) {
                            rightMultiplyHalfHorizontalXyzwInPlace(qScratch);
                        }
                        setTrackerPose(rig.lHand, bb.getFloat(lOff), bb.getFloat(lOff + 4), bb.getFloat(lOff + 8),
                            qScratch[3], qScratch[0], qScratch[1], qScratch[2], lc, bb.getFloat(lOff + hrLayout.nativeAgeOff), nowNs);
                        if (hrLayout.isV2) setTrackerOptical(rig.lHand, bb, lOff, hrLayout, flags, 1);
                    }

                    if (rig.rHand != null) {
                        boolean rcH = (flags & (1 << 14)) != 0;
                        int rOff = base + hrLayout.nativeOff(2);
                        normQuatXyzwInto(bb.getFloat(rOff + 12), bb.getFloat(rOff + 16), bb.getFloat(rOff + 20), bb.getFloat(rOff + 24), qScratch);
                        if (hrLayout.isV2 && (flags & (1 << (HR_FLAG_OPTICAL_OPENVR_BASE + 2))) != 0) {
                            rightMultiplyHalfHorizontalXyzwInPlace(qScratch);
                        }
                        setTrackerPose(rig.rHand, bb.getFloat(rOff), bb.getFloat(rOff + 4), bb.getFloat(rOff + 8),
                            qScratch[3], qScratch[0], qScratch[1], qScratch[2], rcH, bb.getFloat(rOff + hrLayout.nativeAgeOff), nowNs);
                        if (hrLayout.isV2) setTrackerOptical(rig.rHand, bb, rOff, hrLayout, flags, 2);
                    }

                    for (int j = 0; j < N_IMUS; j++) {
                        int o = base + hrLayout.imuOff(j);
                        boolean ic = (flags & (1 << (15 + j))) != 0;
                        normQuatXyzwInto(bb.getFloat(o + 0), bb.getFloat(o + 4), bb.getFloat(o + 8), bb.getFloat(o + 12), qScratch);
                        int qiOff = j * 4;
                        qImuFlat[qiOff + 0] = qScratch[0];
                        qImuFlat[qiOff + 1] = qScratch[1];
                        qImuFlat[qiOff + 2] = qScratch[2];
                        qImuFlat[qiOff + 3] = qScratch[3];
                        if (hrLayout.isV2) {
                            setCalibImuTracker(rig.imus[j], qScratch[3], qScratch[0], qScratch[1], qScratch[2],
                                bb.getFloat(o + 32), bb.getFloat(o + 36), bb.getFloat(o + 40), ic,
                                bb.getFloat(o + hrLayout.imuAgeOff), bb.getFloat(o + hrLayout.imuAccelAgeOff), nowNs);
                        } else {
                            setCalibImuTracker(rig.imus[j], qScratch[3], qScratch[0], qScratch[1], qScratch[2],
                                bb.getFloat(o + 32), bb.getFloat(o + 36), bb.getFloat(o + 40), ic,
                                bb.getFloat(o + hrLayout.imuAgeOff), nowNs);
                        }
                    }
                    visitor.onFrame(nowNs, ts, hmdConn, hpy, hr11, qImuFlat);
                    fedFrames++;
                }
            }
        }
        return fedFrames;
    }

    /**
     * Measures the true physical standing HMD height above world Y=0 from upright
     * frames aligned with {@link ContinuousMountingCalibrator}'s stand-lock pose.
     * Used whenever a pre-closure floor offset cannot simply be added onto a
     * post-closure eye height (e.g. SetupSummaryView or floor-mismatch slices).
     */
    private static double measureSliceStandingHmdCm(
        Path slimebinPath,
        double tStartS,
        double tEndS,
        int stride,
        double fallbackCm
    ) throws Throwable {
        CalibRig rig = createCalibRig(rawDefaultOffsets(), false, false, true);
        try {
            ContinuousMountingCalibrator mcal = new ContinuousMountingCalibrator();
            StandCaptureBuf buf = new StandCaptureBuf();
            boolean[] started = {false};
            streamCalibSlice(slimebinPath, rig, tStartS, tEndS, stride, (nowNs, ts, hmdConn, hpy, hr11, qImuFlat) -> {
                if (!started[0]) {
                    mcal.start(nowNs);
                    started[0] = true;
                }
                mcal.tickFromSkeleton(rig.skel, nowNs);
                buf.add(ts, hmdConn, hpy, hr11, qImuFlat);
            });
            if (buf.size < 3) return fallbackCm;

            ContinuousMountingCalibrator.SolveOutcome out = mcal.stopAndSolve();
            if (out == null || !out.getStandLocked() || out.getQRawStand() == null) {
                return fallbackCm;
            }
            double[] ySmooth = new double[buf.size];
            DspFilters.INSTANCE.zpFiltFiltExact$core(
                buf.hpy, buf.size, 1, buf.tSec,
                1.0 / (2.0 * Math.PI * 4.0), 0.7071067811865476, 0.15, ySmooth,
                null, null, 0L, null
            );

            Quaternion[] qStand = out.getQRawStand();
            boolean[] conn = out.getConnected();
            double[] upY = new double[buf.size];
            int[] bodySlots = {0, 2, 3, 4, 5, 6};
            int[] fallbackSlots = {2, 3, 4};

            int upCnt = selectUprightStandYSamples(
                ySmooth, buf.hmdConn, buf.hr11, buf.qImu, buf.size, qStand, conn, bodySlots, 0.97, 0.965, upY
            );
            if (upCnt < 5) {
                upCnt = selectUprightStandYSamples(
                    ySmooth, buf.hmdConn, buf.hr11, buf.qImu, buf.size, qStand, conn, bodySlots, 0.94, 0.94, upY
                );
            }
            if (upCnt < 5) {
                upCnt = selectUprightStandYSamples(
                    ySmooth, buf.hmdConn, buf.hr11, buf.qImu, buf.size, qStand, conn, fallbackSlots, -2.0, 0.90, upY
                );
            }
            if (upCnt == 0) return fallbackCm;
            return IkMath.INSTANCE.medianInPlace(upY, upCnt) * 100.0;
        } finally {
            rig.mgr.shutdown();
        }
    }

    private static final String[] CALIB_SLOT_NAMES_11 = {
        "HIP", "WAIST", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH", "L_UA", "R_UA", "L_FT", "R_FT"
    };

    private static final String[] CALIB_BONE_KEYS_13 = {
        "headShift",
        "neckLength",
        "upperChestLength",
        "chestLength",
        "waistLength",
        "hipLength",
        "upperLegLength",
        "lowerLegLength",
        "hipsWidth",
        "shouldersWidth",
        "shouldersDistance",
        "upperArmLength",
        "lowerArmLength"
    };

    private static final SkeletonConfigOffsets[] CALIB_BONE_OFFSETS_13 = {
        SkeletonConfigOffsets.HEAD,
        SkeletonConfigOffsets.NECK,
        SkeletonConfigOffsets.UPPER_CHEST,
        SkeletonConfigOffsets.CHEST,
        SkeletonConfigOffsets.WAIST,
        SkeletonConfigOffsets.HIP,
        SkeletonConfigOffsets.UPPER_LEG,
        SkeletonConfigOffsets.LOWER_LEG,
        SkeletonConfigOffsets.HIPS_WIDTH,
        SkeletonConfigOffsets.SHOULDERS_WIDTH,
        SkeletonConfigOffsets.SHOULDERS_DISTANCE,
        SkeletonConfigOffsets.UPPER_ARM,
        SkeletonConfigOffsets.LOWER_ARM
    };

    private static Map<String, Object> runOneCalibWindow(JsonNode wNode, int idx) throws Throwable {
        long tWall0 = System.nanoTime();
        if (wNode == null || !wNode.hasNonNull("path") || wNode.get("path").asText().trim().isEmpty()) {
            throw new IllegalArgumentException("calib-windows entry " + idx + " missing non-null 'path'");
        }
        String user = wNode.path("user").asText("");
        String label = wNode.path("label").asText("");
        Path slimebinPath = Paths.get(wNode.get("path").asText());
        double t0 = wNode.path("t0").asDouble(0.0);
        double t1 = wNode.path("t1").asDouble(Double.POSITIVE_INFINITY);
        int stride = Math.max(1, wNode.path("stride").asInt(1));
        boolean includeHands = wNode.path("include_hands").asBoolean(true);
        double yFloorHintM = wNode.path("y_floor_hint_m").asDouble(0.0);

        Map<SkeletonConfigOffsets, Float> rawDef = rawDefaultOffsets();
        CalibRig rig = createCalibRig(rawDef, includeHands, includeHands, true);
        try {
            PhysicsProportionsCalibrator cal = new PhysicsProportionsCalibrator();
            cal.startCapture();
            int fedFrames = streamCalibSlice(
                slimebinPath,
                rig,
                t0,
                t1,
                stride,
                true,
                (nowNs, ts, hmdConn, hpy, hr11, qImuFlat) -> cal.captureTickFromSkeleton(rig.skel, nowNs)
            );
            PhysicsProportionsCalibrator.CalibrationProposal res = cal.stopAndSolve(rig.hpm, yFloorHintM);
            double elapsedS = (System.nanoTime() - tWall0) * 1e-9;

            Map<SkeletonConfigOffsets, Float> proposed = res.getProposedMeters();
            Map<String, Object> bonesCm = new LinkedHashMap<>();
            for (int i = 0; i < CALIB_BONE_KEYS_13.length; i++) {
                SkeletonConfigOffsets off = CALIB_BONE_OFFSETS_13[i];
                Float valM = (proposed != null) ? proposed.get(off) : null;
                if (valM == null || !Float.isFinite(valM)) {
                    valM = rawDef.get(off);
                }
                bonesCm.put(CALIB_BONE_KEYS_13[i], round3((valM != null ? valM : 0.0f) * 100.0));
            }
            double torsoTotal = ((Number) bonesCm.get("upperChestLength")).doubleValue()
                + ((Number) bonesCm.get("chestLength")).doubleValue()
                + ((Number) bonesCm.get("waistLength")).doubleValue();
            double spinePlusHip = torsoTotal + ((Number) bonesCm.get("hipLength")).doubleValue();
            double legsTotal = ((Number) bonesCm.get("upperLegLength")).doubleValue()
                + ((Number) bonesCm.get("lowerLegLength")).doubleValue();
            double armsTotal = ((Number) bonesCm.get("upperArmLength")).doubleValue()
                + ((Number) bonesCm.get("lowerArmLength")).doubleValue();
            bonesCm.put("torsoTotal", round3(torsoTotal));
            bonesCm.put("spinePlusHip", round3(spinePlusHip));
            bonesCm.put("legsTotal", round3(legsTotal));
            bonesCm.put("armsTotal", round3(armsTotal));
            bonesCm.put("eyeHeight", round3(res.getEyeHeightCm()));

            Map<String, Double> bgRaw = res.getBoneGamma();
            Map<String, Double> bsRaw = res.getBoneSigmaCm();
            Map<String, Double> gammaMap = new LinkedHashMap<>();
            Map<String, Double> sigmaMap = new LinkedHashMap<>();
            for (String bKey : CALIB_BONE_KEYS_13) {
                double gv = (bgRaw != null && bgRaw.containsKey(bKey)) ? bgRaw.get(bKey) : 0.0;
                double sv = (bsRaw != null && bsRaw.containsKey(bKey)) ? bsRaw.get(bKey) : 0.0;
                gammaMap.put(bKey, round3(gv));
                sigmaMap.put(bKey, round3(sv));
            }

            List<Map<String, Object>> polFaults = new ArrayList<>();
            List<PhysicsProportionsCalibrator.AccelPolarityDiagnostic> rawFaults = res.getAccelPolarityFaults();
            if (rawFaults != null) {
                for (PhysicsProportionsCalibrator.AccelPolarityDiagnostic f : rawFaults) {
                    Map<String, Object> fm = new LinkedHashMap<>();
                    int sIdx = f.getSlot();
                    String sName = (sIdx >= 0 && sIdx < CALIB_SLOT_NAMES_11.length)
                        ? CALIB_SLOT_NAMES_11[sIdx]
                        : Integer.toString(sIdx);
                    fm.put("slot", sName);
                    fm.put("label", f.getLabel());
                    fm.put("votes", f.getVotes());
                    fm.put("r2", round3(f.getR2()));
                    polFaults.add(fm);
                }
            }

            List<String> swapList = new ArrayList<>();
            if (res.getSwapCandidates() != null) {
                for (Object sc : res.getSwapCandidates()) {
                    swapList.add(String.valueOf(sc));
                }
            }

            double rawFloorCm = res.getRawFloorOffsetM() * 100.0;
            double yFloorCm = res.getYFloorM() * 100.0;
            double yFloorSigmaCm = res.getYFloorSigmaCm();
            double zFloor = (Double.isFinite(yFloorSigmaCm) && yFloorSigmaCm > 1e-6)
                ? (Math.abs(rawFloorCm) / yFloorSigmaCm)
                : 0.0;
            double hmdStandYCm = res.getFloorMismatchDetected()
                ? (res.getEyeHeightCm() + rawFloorCm)
                : res.getHmdHeightCm();

            Map<String, Object> out = new LinkedHashMap<>();
            out.put("user", user);
            out.put("label", label);
            out.put("file", slimebinPath.getFileName().toString());
            out.put("t0", t0);
            out.put("t1", Double.isFinite(t1) ? t1 : null);
            out.put("n_frames", fedFrames);
            out.put("elapsed_s", round3(elapsedS));
            out.put("solved", res.getOk());
            out.put("message", res.getMessage());
            out.put("bones_cm", bonesCm);
            out.put("bone_gamma", gammaMap);
            out.put("bone_sigma_cm", sigmaMap);
            out.put("eye_height_cm", round3(res.getEyeHeightCm()));
            out.put("full_height_cm", round3(res.getEstimatedFullHeightCm()));
            out.put("hmd_stand_y_cm", round3(hmdStandYCm));
            out.put("raw_floor_offset_cm", round3(rawFloorCm));
            out.put("y_floor_cm", round3(yFloorCm));
            out.put("y_floor_sigma_cm", round3(yFloorSigmaCm));
            out.put("z_floor", round3(zFloor));
            out.put("floor_mismatch_detected", res.getFloorMismatchDetected());
            out.put("floor_branch", res.getFloorMismatchDetected() ? "floor_free" : "floor_closed");
            out.put("arms_solved", res.getArmsSolved());
            out.put("arm_rms_cm", round3(res.getArmSphereRmsCm()));
            out.put("chi2_per_dof", 0.0);
            out.put("polarity_faults", polFaults);
            out.put("swap_candidates", swapList);
            return out;
        } finally {
            rig.mgr.shutdown();
        }
    }

    private static Map<String, Object> runCalibWindows(Path manifestPath) throws Throwable {
        long tWall0 = System.nanoTime();
        ObjectMapper mapper = new ObjectMapper();
        JsonNode root = mapper.readTree(manifestPath.toFile());
        JsonNode windowsNode = root.get("windows");
        if (windowsNode == null || !windowsNode.isArray()) {
            throw new IllegalArgumentException("Manifest must contain a 'windows' array: " + manifestPath);
        }
        int nWin = windowsNode.size();
        int availCpus = Runtime.getRuntime().availableProcessors();
        // Leave >= 1 physical core free (2 SMT threads on x86 / >= 1 core on ARM64)
        int safeCap = Math.max(1, availCpus >= 4 ? (availCpus - 2) : (availCpus - 1));
        int reqWorkers = root.path("max_workers").asInt(safeCap);
        if (reqWorkers <= 0) reqWorkers = safeCap;
        int effWorkers = Math.max(1, Math.min(Math.min(reqWorkers, safeCap), Math.max(1, nWin)));

        int actualWorkers = (effWorkers > 1 && nWin > 1) ? Math.min(effWorkers, nWin) : 1;

        List<Map<String, Object>> results = new ArrayList<>(nWin);
        if (nWin == 0) {
            // empty
        } else if (actualWorkers > 1) {
            ExecutorService pool = Executors.newFixedThreadPool(actualWorkers);
            try {
                List<Future<Map<String, Object>>> futs = new ArrayList<>(nWin);
                for (int i = 0; i < nWin; i++) {
                    final int idx = i;
                    final JsonNode wNode = windowsNode.get(i);
                    futs.add(pool.submit((Callable<Map<String, Object>>) () -> {
                        try {
                            return runOneCalibWindow(wNode, idx);
                        } catch (Throwable t) {
                            if (t instanceof Exception) throw (Exception) t;
                            throw new RuntimeException(t);
                        }
                    }));
                }
                for (Future<Map<String, Object>> fut : futs) {
                    results.add(fut.get());
                }
            } finally {
                pool.shutdownNow();
            }
        } else {
            for (int i = 0; i < nWin; i++) {
                results.add(runOneCalibWindow(windowsNode.get(i), i));
            }
        }

        int nSolved = 0;
        for (Map<String, Object> r : results) {
            if (Boolean.TRUE.equals(r.get("solved"))) nSolved++;
        }
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("schema_version", 1);
        out.put("runner", "EtalonReplayRunner");
        out.put("server_version", BuildConfigKt.GIT_COMMIT_HASH);
        out.put("n_windows", nWin);
        out.put("n_solved", nSolved);
        out.put("workers", actualWorkers);
        out.put("elapsed_s", round3((System.nanoTime() - tWall0) * 1e-9));
        out.put("results", results);
        return out;
    }

    private static Map<String, Object> runRealCalibSlice(Path slimebinPath, CalibSliceSpec spec) throws Throwable {
        Map<SkeletonConfigOffsets, Float> rawDef = rawDefaultOffsets();
        CalibRig rig = createCalibRig(rawDef, true, true, true);
        try {
            PhysicsProportionsCalibrator cal = new PhysicsProportionsCalibrator();
            cal.startCapture();

            int fedFrames = streamCalibSlice(
                slimebinPath,
                rig,
                spec.tStartS,
                spec.tEndS,
                spec.stride,
                (nowNs, ts, hmdConn, hpy, hr11, qImuFlat) -> cal.captureTickFromSkeleton(rig.skel, nowNs)
            );

            PhysicsProportionsCalibrator.CalibrationProposal res = cal.stopAndSolve(rig.hpm, 0.0);
            Map<String, Object> recOut = new LinkedHashMap<>();
            recOut.put("label", spec.label);
            recOut.put("file", spec.fileName);
            recOut.put("t_start_s", spec.tStartS);
            recOut.put("t_end_s", spec.tEndS);
            recOut.put("expect_ok", spec.expectOk);
            recOut.put("clean_group", spec.cleanRepeatabilityGroup);
            recOut.put("fed_frames", fedFrames);
            recOut.put("ok", res.getOk());
            recOut.put("message", res.getMessage());
            recOut.put("eye_height_cm", round3(res.getEyeHeightCm()));
            recOut.put("estimated_full_height_cm", round3(res.getEstimatedFullHeightCm()));
            recOut.put("estimated_floor_offset_cm", round3(res.getEstimatedFloorOffsetCm()));
            recOut.put("floor_mismatch_detected", res.getFloorMismatchDetected());
            recOut.put("arms_solved", res.getArmsSolved());
            recOut.put("arm_rms_cm", round3(res.getArmSphereRmsCm()));
            recOut.put("mounting_applied", res.getMountingAppliedCount());
            recOut.put("mounting_total", res.getMountingTotalCount());
            Map<String, Double> bgRaw = res.getBoneGamma();
            Map<String, Double> bsRaw = res.getBoneSigmaCm();
            Map<String, Double> bgOut = null;
            if (bgRaw != null) {
                bgOut = new LinkedHashMap<>();
                for (Map.Entry<String, Double> e : bgRaw.entrySet()) {
                    bgOut.put(e.getKey(), round3(e.getValue()));
                }
            }
            Map<String, Double> bsOut = null;
            if (bsRaw != null) {
                bsOut = new LinkedHashMap<>();
                for (Map.Entry<String, Double> e : bsRaw.entrySet()) {
                    bsOut.put(e.getKey(), round3(e.getValue()));
                }
            }
            recOut.put("ll_gamma", (bgOut != null && bgOut.containsKey("lowerLegLength")) ? bgOut.get("lowerLegLength") : null);
            recOut.put("ul_gamma", (bgOut != null && bgOut.containsKey("upperLegLength")) ? bgOut.get("upperLegLength") : null);
            recOut.put("bone_gamma", bgOut);
            recOut.put("bone_sigma_cm", bsOut);

            if (res.getOk()) {
                boolean applied = cal.applyLastProposal(rig.skel, false);
                recOut.put("applied_to_skeleton", applied);
                double fallbackStandCm = res.getEyeHeightCm() + res.getEstimatedFloorOffsetCm();
                double phYStandCm = (!res.getFloorMismatchDetected() && res.getHmdHeightCm() > 40.0)
                    ? res.getHmdHeightCm()
                    : measureSliceStandingHmdCm(slimebinPath, spec.tStartS, spec.tEndS, spec.stride, fallbackStandCm);
                double expectedFloorCm = res.getFloorMismatchDetected() ? res.getEstimatedFloorOffsetCm() : 0.0;
                Map<String, Object> post = evaluatePostApplyOnRealSkeleton(rig, phYStandCm, expectedFloorCm);
                recOut.putAll(post);
            }
            return recOut;
        } finally {
            rig.mgr.shutdown();
        }
    }

    private static Map<SkeletonConfigOffsets, Float> scaleOffsetsMap(Map<SkeletonConfigOffsets, Float> base, double targetEyeM) {
        float s = (float) (targetEyeM / PhysicsProportionsCalibrator.DEFAULT_HEIGHT_M);
        Map<SkeletonConfigOffsets, Float> out = new LinkedHashMap<>(base.size());
        for (Map.Entry<SkeletonConfigOffsets, Float> e : base.entrySet()) {
            SkeletonConfigOffsets k = e.getKey();
            float v = e.getValue();
            if (k == SkeletonConfigOffsets.HEAD
                || k == SkeletonConfigOffsets.HIPS_WIDTH
                || k == SkeletonConfigOffsets.SHOULDERS_WIDTH
                || k == SkeletonConfigOffsets.SHOULDERS_DISTANCE) {
                out.put(k, v);
            } else {
                out.put(k, v * s);
            }
        }
        return out;
    }

    private static Map<String, Object> runSynthStatureAndFloorCase(
        String label,
        Map<SkeletonConfigOffsets, Float> truthOffsets,
        double yFloorShiftM,
        boolean opticalZeroOffset,
        boolean handsHaveRot,
        boolean noisyHandRot,
        double maxElbowDeg,
        double trueEyeM
    ) throws Throwable {
        double[] mountYaws = {37.0, -142.0, 88.0, -63.0, 155.0, -118.0, 29.0, -95.0, 121.0};
        double[] mountTilts = {6.0, -8.0, 10.0, -7.0, 9.0, -5.0, 7.0, -11.0, 8.0};

        double lHead = truthOffsets.get(SkeletonConfigOffsets.HEAD);
        double lNeck = truthOffsets.get(SkeletonConfigOffsets.NECK);
        double lUch = truthOffsets.get(SkeletonConfigOffsets.UPPER_CHEST);
        double lCh = truthOffsets.get(SkeletonConfigOffsets.CHEST);
        double lWa = truthOffsets.get(SkeletonConfigOffsets.WAIST);
        double lHi = truthOffsets.get(SkeletonConfigOffsets.HIP);
        double lTh = truthOffsets.get(SkeletonConfigOffsets.UPPER_LEG);
        double lSn = truthOffsets.get(SkeletonConfigOffsets.LOWER_LEG);
        double wHip = truthOffsets.get(SkeletonConfigOffsets.HIPS_WIDTH);
        double shW = truthOffsets.get(SkeletonConfigOffsets.SHOULDERS_WIDTH);
        double shD = truthOffsets.get(SkeletonConfigOffsets.SHOULDERS_DISTANCE);
        double lUa = truthOffsets.get(SkeletonConfigOffsets.UPPER_ARM);
        double lLa = truthOffsets.get(SkeletonConfigOffsets.LOWER_ARM);

        double eyeH = lNeck + lUch + lCh + lWa + lHi + lTh + lSn;
        double hAnk = Math.max(0.032, Math.min(0.048, 0.025 * eyeH));
        double lShRot = lSn - hAnk;

        float[][] rm = new float[N_IMUS][4];
        for (int k = 0; k < N_IMUS; k++) {
            eulerYzxToXyzw(mountYaws[k], mountTilts[k], -0.4 * mountTilts[k], rm[k]);
        }
        float[] halfHoriz = new float[4];
        eulerYzxToXyzw(180.0, 0.0, 0.0, halfHoriz);

        CalibRig rig = createCalibRig(rawDefaultOffsets(), true, handsHaveRot, true);
        try {
            PhysicsProportionsCalibrator cal = new PhysicsProportionsCalibrator();
            cal.startCapture();
            Random rng = new Random(777L);

            float[] qHip = new float[4], qWa = new float[4], qCh = new float[4];
            float[] qTh = new float[4], qSh = new float[4], qHd = new float[4];
            float[] qUaL = new float[4], qUaR = new float[4], qLaL = new float[4], qLaR = new float[4];
            float[] qTmp = new float[4], qCtrl = new float[4];
            double[] s0 = new double[3], s1 = new double[3], xH = new double[3], s2 = new double[3];
            double[] s3 = new double[3], s4 = new double[3], s5 = new double[3], s6 = new double[3];
            double[] shOff = new double[3], uaVec = new double[3], laVec = new double[3], offW = new double[3];

            int n = 750;
            long baseNs = 1_000_000_000_000L;
            for (int i = 0; i < n; i++) {
                double t = i * 0.04;
                long nowNs = baseNs + i * 40_000_000L;
                double hYaw = 0.0, hPitch = 0.0;
                if (t >= 2.5 && t <= 6.5) {
                    double ph = (t - 2.5) / 4.0;
                    hYaw = 45.0 * Math.sin(2.0 * Math.PI * ph);
                    hPitch = 20.0 * Math.sin(4.0 * Math.PI * ph);
                }
                double chP = 0.0, waP = 0.0, hiP = 0.0, thP = 0.0, shP = 0.0, chR = 0.0, waR = 0.0, hiR = 0.0;
                if (t >= 6.5 && t <= 15.0) {
                    double sq = Math.max(0.0, Math.sin(Math.PI * ((t - 6.5) / 4.25)));
                    double ph = Math.abs(Math.sin(Math.PI * (t - 6.5) / 4.25));
                    chP = -42.0 * ph;
                    waP = -34.0 * ph;
                    hiP = -24.0 * ph;
                    thP = 55.0 * ph;
                    shP = -26.0 * ph;
                    double sideW = (t < 10.75) ? 1.0 : -1.0;
                    chR = 6.0 * sideW * sq;
                    waR = 5.0 * sideW * sq;
                } else if (t > 15.0 && t <= 20.5) {
                    double lr = Math.sin(2.0 * Math.PI * (t - 15.0) / 5.5);
                    chR = 26.0 * lr;
                    waR = 18.0 * lr;
                    hiR = 10.0 * lr;
                    chP = -22.0 * Math.abs(lr);
                }
                eulerYzxToXyzw(0.0, hiP, hiR, qHip);
                eulerYzxToXyzw(0.0, waP, waR, qWa);
                eulerYzxToXyzw(0.0, chP, chR, qCh);
                eulerYzxToXyzw(0.0, thP, 0.0, qTh);
                eulerYzxToXyzw(0.0, shP, 0.0, qSh);
                eulerYzxToXyzw(hYaw, chP * 0.4 + hPitch, chR * 0.4, qHd);

                quatRotateVecXyzw(qSh, 0.0, lShRot, 0.0, s0);
                quatRotateVecXyzw(qTh, 0.0, lTh, 0.0, s1);
                quatRotateVecXyzw(qHip, wHip, 0.0, 0.0, xH);
                quatRotateVecXyzw(qHip, 0.0, lHi, 0.0, s2);
                quatRotateVecXyzw(qWa, 0.0, lWa, 0.0, s3);
                quatRotateVecXyzw(qCh, 0.0, lUch + lCh, 0.0, s4);
                quatRotateVecXyzw(qHd, 0.0, lNeck, 0.0, s5);
                quatRotateVecXyzw(qHd, 0.0, 0.0, -lHead, s6);

                double pNeckX = 0.5 * wHip + s0[0] + s1[0] - 0.5 * xH[0] + s2[0] + s3[0] + s4[0];
                double pNeckY = yFloorShiftM + hAnk + s0[1] + s1[1] - 0.5 * xH[1] + s2[1] + s3[1] + s4[1];
                double pNeckZ = s0[2] + s1[2] - 0.5 * xH[2] + s2[2] + s3[2] + s4[2];
                setTrackerPose(rig.head, (float) (pNeckX + s5[0] + s6[0]), (float) (pNeckY + s5[1] + s6[1]), (float) (pNeckZ + s5[2] + s6[2]),
                    qHd[3], qHd[0], qHd[1], qHd[2], true, 0f, nowNs);

                double luaYaw = 0.0, luaPitch = 0.0, luaRoll = 0.0, elbL = 0.0;
                double ruaYaw = 0.0, ruaPitch = 0.0, ruaRoll = 0.0, elbR = 0.0;
                if (t >= 20.5 && t <= 29.5) {
                    double aPh = (t - 20.5) / 9.0;
                    if (t < 24.5) {
                        double u = (t - 20.5) / 4.0;
                        luaPitch = 55.0 * Math.sin(Math.PI * u);
                        luaRoll = -70.0 * Math.sin(Math.PI * u);
                        luaYaw = 25.0 * Math.sin(2.0 * Math.PI * u);
                        ruaPitch = 55.0 * Math.sin(Math.PI * u);
                        ruaRoll = 70.0 * Math.sin(Math.PI * u);
                        ruaYaw = -25.0 * Math.sin(2.0 * Math.PI * u);
                        elbL = Math.min(20.0, maxElbowDeg * 0.3) * Math.sin(Math.PI * u);
                        elbR = Math.min(20.0, maxElbowDeg * 0.3) * Math.sin(Math.PI * u);
                    } else {
                        double u = (t - 24.5) / 5.0;
                        luaPitch = 40.0 + 35.0 * Math.sin(2.0 * Math.PI * u);
                        luaRoll = -35.0;
                        ruaPitch = 40.0 + 35.0 * Math.cos(2.0 * Math.PI * u);
                        ruaRoll = 35.0;
                        elbL = maxElbowDeg * (0.5 - 0.5 * Math.cos(4.0 * Math.PI * aPh));
                        elbR = maxElbowDeg * (0.5 - 0.5 * Math.sin(4.0 * Math.PI * aPh));
                    }
                } else if (t >= 6.5 && t <= 15.0) {
                    luaPitch = -25.0 * Math.abs(Math.sin(Math.PI * (t - 6.5) / 4.25));
                    ruaPitch = luaPitch;
                }
                eulerYzxToXyzw(luaYaw, luaPitch, luaRoll, qUaL);
                eulerYzxToXyzw(ruaYaw, ruaPitch, ruaRoll, qUaR);
                eulerYzxToXyzw(luaYaw, luaPitch + elbL, luaRoll, qLaL);
                eulerYzxToXyzw(ruaYaw, ruaPitch + elbR, ruaRoll, qLaR);

                float[][] boneQ = {qHip, qWa, qCh, qTh, qTh, qSh, qSh, qUaL, qUaR};
                for (int k = 0; k < N_IMUS; k++) {
                    quatMulXyzw(boneQ[k], rm[k], qTmp);
                    setImuTracker(rig.imus[k], qTmp[3], qTmp[0], qTmp[1], qTmp[2], 0f, 0f, 0f, true, 0f, nowNs);
                }

                for (int side = 0; side < 2; side++) {
                    double sgn = (side == 0) ? -0.5 : +0.5;
                    float[] qUaS = (side == 0) ? qUaL : qUaR;
                    float[] qLaS = (side == 0) ? qLaL : qLaR;
                    Tracker hTr = (side == 0) ? rig.lHand : rig.rHand;
                    quatRotateVecXyzw(qCh, sgn * shW, -shD, 0.0, shOff);
                    quatRotateVecXyzw(qUaS, 0.0, -lUa, 0.0, uaVec);
                    quatRotateVecXyzw(qLaS, 0.0, -lLa, 0.0, laVec);
                    double wx = pNeckX + shOff[0] + uaVec[0] + laVec[0];
                    double wy = pNeckY + shOff[1] + uaVec[1] + laVec[1];
                    double wz = pNeckZ + shOff[2] + uaVec[2] + laVec[2];
                    if (opticalZeroOffset) {
                        if (!handsHaveRot) {
                            qCtrl[0] = 0f; qCtrl[1] = 0f; qCtrl[2] = 0f; qCtrl[3] = 1f;
                        } else if (noisyHandRot && (i % 3 == 1)) {
                            eulerYzxToXyzw((rng.nextDouble() - 0.5) * 240.0, (rng.nextDouble() - 0.5) * 160.0, (rng.nextDouble() - 0.5) * 160.0, qCtrl);
                        } else if (noisyHandRot) {
                            eulerYzxToXyzw(25.0 * Math.sin(0.7 * t), 15.0 * Math.cos(0.9 * t), 0.0, qCtrl);
                        } else {
                            eulerYzxToXyzw(35.0 * Math.sin(2.0 * Math.PI * 0.4 * t), 20.0 * Math.cos(2.0 * Math.PI * 0.3 * t), 25.0 * Math.sin(t), qCtrl);
                        }
                        setTrackerPose(hTr, (float) wx, (float) wy, (float) wz, qCtrl[3], qCtrl[0], qCtrl[1], qCtrl[2], true, 0f, nowNs);
                    } else {
                        quatMulXyzw(qLaS, halfHoriz, qCtrl);
                        quatRotateVecXyzw(qCtrl, 0.0, 0.035, -0.13, offW);
                        setTrackerPose(hTr, (float) (wx - offW[0]), (float) (wy - offW[1]), (float) (wz - offW[2]),
                            qCtrl[3], qCtrl[0], qCtrl[1], qCtrl[2], true, 0f, nowNs);
                    }
                }
                cal.captureTickFromSkeleton(rig.skel, nowNs);
            }

            PhysicsProportionsCalibrator.CalibrationProposal res = cal.stopAndSolve(rig.hpm, 0.0);
            Map<String, Object> out = new LinkedHashMap<>();
            out.put("label", label);
            out.put("true_eye_cm", round3(trueEyeM * 100.0));
            out.put("y_floor_shift_cm", round3(yFloorShiftM * 100.0));
            out.put("ok", res.getOk());
            out.put("arms_solved", res.getArmsSolved());
            out.put("mounting_applied", res.getMountingAppliedCount());
            out.put("eye_height_cm", round3(res.getEyeHeightCm()));
            out.put("eye_err_cm", round3(res.getEyeHeightCm() - trueEyeM * 100.0));
            out.put("floor_offset_err_cm", round3(res.getEstimatedFloorOffsetCm() - yFloorShiftM * 100.0));

            if (res.getOk()) {
                cal.applyLastProposal(rig.skel, false);
                Map<String, Object> post = evaluatePostApplyOnRealSkeleton(
                    rig, (trueEyeM + yFloorShiftM) * 100.0, yFloorShiftM * 100.0
                );
                out.putAll(post);

                Map<String, Double> signedErr = new LinkedHashMap<>();
                signedErr.put("head", round3(getOffsetCm(rig.hpm, SkeletonConfigOffsets.HEAD) - lHead * 100.0));
                signedErr.put("neck", round3(getOffsetCm(rig.hpm, SkeletonConfigOffsets.NECK) - lNeck * 100.0));
                double estTorso = getOffsetCm(rig.hpm, SkeletonConfigOffsets.UPPER_CHEST)
                    + getOffsetCm(rig.hpm, SkeletonConfigOffsets.CHEST)
                    + getOffsetCm(rig.hpm, SkeletonConfigOffsets.WAIST);
                double truTorso = (lUch + lCh + lWa) * 100.0;
                signedErr.put("torso", round3(estTorso - truTorso));
                signedErr.put("upper_leg", round3(getOffsetCm(rig.hpm, SkeletonConfigOffsets.UPPER_LEG) - lTh * 100.0));
                signedErr.put("lower_leg", round3(getOffsetCm(rig.hpm, SkeletonConfigOffsets.LOWER_LEG) - lSn * 100.0));
                signedErr.put("hips_width", round3(getOffsetCm(rig.hpm, SkeletonConfigOffsets.HIPS_WIDTH) - wHip * 100.0));
                signedErr.put("upper_arm", round3(getOffsetCm(rig.hpm, SkeletonConfigOffsets.UPPER_ARM) - lUa * 100.0));
                signedErr.put("lower_arm", round3(getOffsetCm(rig.hpm, SkeletonConfigOffsets.LOWER_ARM) - lLa * 100.0));
                signedErr.put("eye_height", round3(res.getEyeHeightCm() - trueEyeM * 100.0));
                out.put("bone_err_cm", signedErr);
            }
            return out;
        } finally {
            rig.mgr.shutdown();
        }
    }

    private static Map<String, Object> evalContinuousMount120851(Path slimebinPath) throws Throwable {
        CalibRig rig = createCalibRig(rawDefaultOffsets(), false, false, true);
        try {
            ContinuousMountingCalibrator cal = new ContinuousMountingCalibrator();
            ObjectMapper om = new ObjectMapper();
            Map<Integer, ResetRecord> rm = loadResetsJsonl(slimebinPath, om);
            PreScanResult pre = prescanSlimebin(slimebinPath, rm);

            RecordLayout hrLayout = pre.layout;
            int recBytes = hrLayout.recordBytes;
            int hOff0 = hrLayout.nativeOff(0);
            byte[] rec = new byte[recBytes];
            ImuPacketHistory packets = new ImuPacketHistory(hrLayout);
            ByteBuffer bb = ByteBuffer.wrap(rec).order(ByteOrder.LITTLE_ENDIAN);
            float[] qSc = new float[4];
            boolean started = false;
            int fed = 0;
            try (RandomAccessFile raf = new RandomAccessFile(slimebinPath.toFile(), "r")) {
                for (int f = 0; f < pre.nTotal; f++) {
                    raf.seek(HEADER_BYTES + (long) f * recBytes);
                    raf.readFully(rec);
                    packets.accept(bb, 0);
                    long nowNs = bb.getLong(0);
                    double ts = (nowNs - pre.t0Ns) * 1e-9;
                    if (ts < 24.5) continue;
                    if (ts > 48.90) break;
                    if (!started) {
                        cal.start(nowNs);
                        started = true;
                    }
                    int flags = bb.getInt(16);
                    boolean hmdConn = (flags & (1 << 12)) != 0;
                    float hpx = bb.getFloat(hOff0), hpy = bb.getFloat(hOff0 + 4), hpz = bb.getFloat(hOff0 + 8);
                    normQuatXyzwInto(bb.getFloat(hOff0 + 12), bb.getFloat(hOff0 + 16), bb.getFloat(hOff0 + 20), bb.getFloat(hOff0 + 24), qSc);
                    setTrackerPose(rig.head, hpx, hpy, hpz, qSc[3], qSc[0], qSc[1], qSc[2], hmdConn, bb.getFloat(hOff0 + hrLayout.nativeAgeOff), nowNs);
                    if (hrLayout.isV2) setTrackerOptical(rig.head, bb, hOff0, hrLayout, flags, 0);
                    for (int k = 0; k < N_IMUS; k++) {
                        int o = hrLayout.imuOff(k);
                        boolean ic = (flags & (1 << (15 + k))) != 0;
                        normQuatXyzwInto(bb.getFloat(o + 0), bb.getFloat(o + 4), bb.getFloat(o + 8), bb.getFloat(o + 12), qSc);
                        if (hrLayout.isV2) {
                            setCalibImuTracker(rig.imus[k], qSc[3], qSc[0], qSc[1], qSc[2],
                                bb.getFloat(o + 32), bb.getFloat(o + 36), bb.getFloat(o + 40), ic,
                                bb.getFloat(o + hrLayout.imuAgeOff), bb.getFloat(o + hrLayout.imuAccelAgeOff), nowNs);
                        } else {
                            setCalibImuTracker(rig.imus[k], qSc[3], qSc[0], qSc[1], qSc[2],
                                bb.getFloat(o + 32), bb.getFloat(o + 36), bb.getFloat(o + 40), ic,
                                bb.getFloat(o + hrLayout.imuAgeOff), nowNs);
                        }
                    }
                    cal.tickFromSkeleton(rig.skel, nowNs);
                    fed++;
                }
            }
            ContinuousMountingCalibrator.SolveOutcome out = cal.stopAndApply(rig.skel);

            // Evaluate CHEST residual at t=55.3s & ground-truth R_mount MAE at rc=1
            double chestErrAt55Deg = Double.NaN;
            double maeDeg = Double.NaN;
            double maxDeg = Double.NaN;
            packets = new ImuPacketHistory(hrLayout);
            try (RandomAccessFile raf = new RandomAccessFile(slimebinPath.toFile(), "r")) {
                for (int f = 0; f < pre.nTotal; f++) {
                    raf.seek(HEADER_BYTES + (long) f * recBytes);
                    raf.readFully(rec);
                    packets.accept(bb, 0);
                    long nowNs = bb.getLong(0);
                    double ts = (nowNs - pre.t0Ns) * 1e-9;
                    if (ts < 55.3) continue;
                    int flags = bb.getInt(16);
                    normQuatXyzwInto(bb.getFloat(hOff0 + 12), bb.getFloat(hOff0 + 16), bb.getFloat(hOff0 + 20), bb.getFloat(hOff0 + 24), qSc);
                    double hYaw = IkMath.INSTANCE.hmdYawRad(qSc[0], qSc[1], qSc[2], qSc[3]) * RAD_TO_DEG;
                    for (int k = 0; k < N_IMUS; k++) {
                        int o = hrLayout.imuOff(k);
                        boolean ic = (flags & (1 << (15 + k))) != 0;
                        normQuatXyzwInto(bb.getFloat(o + 0), bb.getFloat(o + 4), bb.getFloat(o + 8), bb.getFloat(o + 12), qSc);
                        if (hrLayout.isV2) {
                            setCalibImuTracker(rig.imus[k], qSc[3], qSc[0], qSc[1], qSc[2],
                                bb.getFloat(o + 32), bb.getFloat(o + 36), bb.getFloat(o + 40), ic,
                                bb.getFloat(o + hrLayout.imuAgeOff), bb.getFloat(o + hrLayout.imuAccelAgeOff), nowNs);
                        } else {
                            setCalibImuTracker(rig.imus[k], qSc[3], qSc[0], qSc[1], qSc[2],
                                bb.getFloat(o + 32), bb.getFloat(o + 36), bb.getFloat(o + 40), ic,
                                bb.getFloat(o + hrLayout.imuAgeOff), nowNs);
                        }
                    }
                    Quaternion qCh = rig.imus[2].getRotation();
                    double chYaw = IkMath.INSTANCE.hmdYawRad(qCh.getX(), qCh.getY(), qCh.getZ(), qCh.getW()) * RAD_TO_DEG;
                    chestErrAt55Deg = Math.abs(IkMath.INSTANCE.wrapDeg(chYaw - hYaw));
                    break;
                }
            }
            RcTransition mntTr = null;
            for (RcTransition tr : pre.transitions) {
                if ("mounting".equalsIgnoreCase(tr.type) && tr.tS >= 24.0 && tr.tS <= 51.0) {
                    mntTr = tr;
                    break;
                }
            }
            if (mntTr != null && out.getValid()) {
                double[][] rmGt = extractGroundTruthRMount(slimebinPath, pre, mntTr.tS, mntTr.rcNew);
                if (rmGt != null) {
                    double[] errs = evalMountYawErrDeg(out.getPhiRad(), out.getQRawStand(), rmGt);
                    double s = 0.0, mx = 0.0;
                    int cnt = 0;
                    for (int k = 0; k < N_IMUS; k++) {
                        if (out.getConfident()[k]) {
                            double ae = Math.abs(errs[k]);
                            s += ae;
                            mx = Math.max(mx, ae);
                            cnt++;
                        }
                    }
                    if (cnt > 0) {
                        maeDeg = s / cnt;
                        maxDeg = mx;
                    }
                }
            }
            Map<String, Object> res = new LinkedHashMap<>();
            res.put("label", "120851_mount");
            res.put("fed_frames", fed);
            res.put("valid", out.getValid());
            res.put("stand_locked", out.getStandLocked());
            res.put("applied_count", out.getResult().getAppliedCount());
            res.put("chest_err_55s_deg", Double.isNaN(chestErrAt55Deg) ? null : round3(chestErrAt55Deg));
            res.put("mae_deg", Double.isNaN(maeDeg) ? null : round3(maeDeg));
            res.put("max_deg", Double.isNaN(maxDeg) ? null : round3(maxDeg));
            return res;
        } finally {
            rig.mgr.shutdown();
        }
    }

    private static Map<String, Object> evalContinuousMountWithHands(
        Path slimebinPath,
        ContinuousMountArmSpec spec
    ) throws Throwable {
        CalibRig rig = createCalibRig(rawDefaultOffsets(), true, true, true);
        try {
            ContinuousMountingCalibrator cal = new ContinuousMountingCalibrator();
            boolean[] started = {false};
            double tEnd = (spec.tEndS == null) ? 1e9 : spec.tEndS.doubleValue();
            int fed = streamCalibSlice(
                slimebinPath,
                rig,
                spec.tStartS,
                tEnd,
                1,
                (nowNs, ts, hmdConn, hpy, hr11, qImuFlat) -> {
                    if (!started[0]) {
                        cal.start(nowNs);
                        started[0] = true;
                    }
                    cal.tickFromSkeleton(rig.skel, nowNs);
                }
            );
            ContinuousMountingCalibrator.SolveOutcome out = cal.stopAndApply(rig.skel);
            boolean valid = out.getValid();
            boolean sl = out.getStandLocked();
            ContinuousMountingCalibrator.MountingResult resObj = out.getResult();
            int applied = (resObj != null) ? resObj.getAppliedCount() : 0;
            int total = (resObj != null) ? resObj.getTotalCount() : 0;
            double[] ed = out.getEndDriftRad();
            double[] edDeg = new double[N_IMUS];
            if (ed != null) {
                for (int k = 0; k < Math.min(N_IMUS, ed.length); k++) {
                    edDeg[k] = ed[k] * RAD_TO_DEG;
                }
            }
            double bodyMax = 0.0;
            for (int k = 0; k < 7; k++) bodyMax = Math.max(bodyMax, Math.abs(edDeg[k]));
            double armMax = Math.max(Math.abs(edDeg[7]), Math.abs(edDeg[8]));
            double[] sg = out.getSolvedStrapGamma();
            int weak = 0;
            if (sg != null) {
                for (int k = 0; k < Math.min(8, sg.length); k++) {
                    if (sg[k] < 0.65) weak++;
                }
            }
            boolean passed = valid && sl && applied == N_IMUS
                && bodyMax <= spec.maxBodyEndDriftDeg
                && armMax <= spec.maxArmEndDriftDeg
                && (spec.maxWeakActiveStraps == null || weak <= spec.maxWeakActiveStraps.intValue());
            Map<String, Object> res = new LinkedHashMap<>();
            res.put("label", spec.label);
            res.put("file", spec.fileName);
            res.put("t_start_s", spec.tStartS);
            res.put("t_end_s", spec.tEndS);
            res.put("include_hands", true);
            res.put("hands_have_rot", true);
            res.put("fed_frames", fed);
            res.put("valid", valid);
            res.put("stand_locked", sl);
            res.put("applied_count", applied);
            res.put("total_count", total);
            res.put("body_max_abs_end_drift_deg", round3(bodyMax));
            res.put("arm_max_abs_end_drift_deg", round3(armMax));
            res.put("l_ua_end_drift_deg", round3(edDeg[7]));
            res.put("r_ua_end_drift_deg", round3(edDeg[8]));
            res.put("weak_active_straps_lt_0_65", weak);
            res.put("max_body_end_drift_deg", spec.maxBodyEndDriftDeg);
            res.put("max_arm_end_drift_deg", spec.maxArmEndDriftDeg);
            res.put("max_weak_active_straps", spec.maxWeakActiveStraps);
            res.put("pass", passed);
            return res;
        } finally {
            rig.mgr.shutdown();
        }
    }

    private static Map<String, Object> evalFirstTimeSetup044516(Path slimebinPath) throws Throwable {
        CalibRig rig = createCalibRig(rawDefaultOffsets(), true, true, true);
        try {
            FirstTimeSetupCalibrator setup = new FirstTimeSetupCalibrator();
            setup.start(rig.skel);

            int fed = streamCalibSlice(
                slimebinPath,
                rig,
                10.9,
                87.8,
                1,
                (nowNs, ts, hmdConn, hpy, hr11, qImuFlat) -> setup.captureTickFromSkeleton(rig.skel, nowNs)
            );
            OnlineTrackerPositionEstimator est = rig.mgr.getTrackerPositionEstimator();
            est.setActiveTopology(true, true, true);
            IkHeadingManager.FirstTimeSetupView view = setup.stopAndSolve(rig.skel, est);
            IkHeadingManager.SetupSummaryView sum = view.getSummary();
            Map<String, Object> out = new LinkedHashMap<>();
            out.put("label", "044516_ftsetup");
            out.put("fed_frames", fed);
            out.put("state", view.getState());
            out.put("ok", sum != null && sum.getOk());
            if (sum != null && sum.getOk()) {
                setup.apply(
                    rig.skel,
                    est,
                    true,
                    Boolean.FALSE,
                    () -> {
                        rig.mgr.onMountingReset();
                        return Unit.INSTANCE;
                    },
                    () -> Unit.INSTANCE
                );
                double fallbackStandCm = sum.getEyeHeightCm() + sum.getEstimatedFloorOffsetCm();
                double phYStandCm = measureSliceStandingHmdCm(slimebinPath, 10.9, 87.8, 1, fallbackStandCm);
                double expectedFloorCm = sum.getFloorMismatchDetected() ? sum.getEstimatedFloorOffsetCm() : 0.0;
                Map<String, Object> post = evaluatePostApplyOnRealSkeleton(rig, phYStandCm, expectedFloorCm);
                out.put("eye_height_cm", round3(sum.getEyeHeightCm()));
                out.put("estimated_full_height_cm", round3(sum.getEstimatedFullHeightCm()));
                out.put("mounting_applied", sum.getMountingAppliedCount());
                out.put("mounting_total", sum.getMountingTotalCount());
                out.put("strap_warm_ready", sum.getStrapWarmStartReadyCount());
                out.put("strap_warm_total", sum.getStrapWarmStartTotalCount());
                out.put("post_est_n_green", est.nGreenEdges());
                out.putAll(post);
            } else {
                out.put("error", view.getErrorMessage());
            }
            return out;
        } finally {
            rig.mgr.shutdown();
        }
    }

    private static Map<String, Object> summarizeDoubleList(List<Double> vals) {
        Map<String, Object> m = new LinkedHashMap<>();
        if (vals.isEmpty()) {
            m.put("n", 0);
            m.put("mu", null);
            m.put("sigma", null);
            m.put("p95", null);
            m.put("max", null);
            m.put("cv_pct", null);
            return m;
        }
        int n = vals.size();
        double sum = 0.0;
        double mxAbs = 0.0;
        double[] absArr = new double[n];
        for (int i = 0; i < n; i++) {
            double v = vals.get(i);
            sum += v;
            double av = Math.abs(v);
            absArr[i] = av;
            if (av > mxAbs) mxAbs = av;
        }
        double mu = sum / n;
        double sq = 0.0;
        for (double v : vals) {
            double d = v - mu;
            sq += d * d;
        }
        double sd = Math.sqrt(sq / n);
        Arrays.sort(absArr);
        int idx95 = Math.min(n - 1, Math.max(0, (int) Math.ceil(0.95 * n) - 1));
        m.put("n", n);
        m.put("mu", round3(mu));
        m.put("sigma", round3(sd));
        m.put("p95", round3(absArr[idx95]));
        m.put("max", round3(mxAbs));
        m.put("cv_pct", Math.abs(mu) > 1e-6 ? round3(100.0 * sd / Math.abs(mu)) : 0.0);
        return m;
    }

    private static Map<String, Object> runCalibEval(Path sessionsDir, boolean runHeapCheck) throws Throwable {
        long t0 = System.nanoTime();

        // 1. Real capture calibration slices + negative rejection guards
        List<CalibSliceSpec> specs = Arrays.asList(
            new CalibSliceSpec("034031_calib", "rec_2026-11-26_034031.slimebin", 18.6, 183.2, 1, true, true),
            new CalibSliceSpec("074153_calib", "rec_2026-11-26_074153.slimebin", 0.0, 211.2, 1, true, true),
            new CalibSliceSpec("231106_calib", "rec_2026-11-26_231106.slimebin", 10.459, 71.1, 1, true, true),
            new CalibSliceSpec("044516_calib", "rec_2026-11-29_044516.slimebin", 10.9, 87.8, 1, true, true),
            new CalibSliceSpec("095834_ski", "rec_2026-11-23_095834.slimebin", 105.0, 210.0, -1, true, false),
            new CalibSliceSpec("102938_ski", "rec_2026-11-23_102938.slimebin", 10.0, 115.0, -1, true, false),
            new CalibSliceSpec("105837_ski", "rec_2026-11-23_105837.slimebin", 125.0, 210.0, -1, true, false),
            new CalibSliceSpec("214714_bends", "rec_2026-11-23_214714.slimebin", 265.0, 345.0, -1, true, false),
            new CalibSliceSpec("230708_ski", "rec_2026-11-23_230708.slimebin", 595.0, 740.0, -1, true, false),
            new CalibSliceSpec("020547_squat", "rec_2026-11-25_020547.slimebin", 8.7, 67.8, -1, true, false),
            new CalibSliceSpec("025130_mount1", "rec_2026-11-25_025130.slimebin", 190.0, 260.0, -1, true, false),
            new CalibSliceSpec("043013_mount", "rec_2026-11-25_043013.slimebin", 140.6, 197.5, -1, true, false),
            new CalibSliceSpec("095645_walk", "rec_2026-11-23_095645.slimebin", 0.0, 61.7, -1, true, false),
            // Negative guard slices (must reject cleanly or report low ll_gamma <= 0.55)
            new CalibSliceSpec("095645_static_15s", "rec_2026-11-23_095645.slimebin", 0.0, 15.0, -1, false, false),
            new CalibSliceSpec("102938_bends_no_th", "rec_2026-11-23_102938.slimebin", 175.0, 205.0, -1, false, false),
            new CalibSliceSpec("230708_rises", "rec_2026-11-23_230708.slimebin", 345.0, 420.0, -1, false, false),
            new CalibSliceSpec("032604_walk", "rec_2026-11-24_032604.slimebin", 0.0, 240.0, -1, false, false),
            new CalibSliceSpec("031027_standup_kn", "rec_2026-11-25_031027.slimebin", 120.0, 300.0, -1, false, false),
            new CalibSliceSpec("043013_sit", "rec_2026-11-25_043013.slimebin", 0.0, 75.0, -1, false, false),
            new CalibSliceSpec("072652_crouch_walk", "rec_2026-11-25_072652.slimebin", 1430.0, 1650.0, -1, false, false),
            new CalibSliceSpec("225542_setup", "autocalib_setup_2026-12-06_225542.slimebin", 0.0, 91.6, 1, true, false)
        );

        List<Map<String, Object>> realSlicesOut = new ArrayList<>();
        int realOkMatch = 0;
        int realFalseAccepts = 0;
        int realFalseRejects = 0;
        Map<String, List<Double>> cleanBonesByKey = new LinkedHashMap<>();
        String[] cleanKeys = {"neck", "upper_chest", "chest", "waist", "upper_leg", "lower_leg", "hips_width", "upper_arm", "lower_arm", "eye_height", "foot_y"};
        for (String ck : cleanKeys) cleanBonesByKey.put(ck, new ArrayList<>());

        for (CalibSliceSpec sp : specs) {
            Path p = sessionsDir.resolve(sp.fileName);
            if (!Files.isRegularFile(p)) continue;
            Map<String, Object> r = runRealCalibSlice(p, sp);
            realSlicesOut.add(r);
            boolean ok = Boolean.TRUE.equals(r.get("ok"));
            Object llGamObj = r.get("ll_gamma");
            if (sp.expectOk) {
                if (ok) realOkMatch++;
                else realFalseRejects++;
            } else if (ok && llGamObj instanceof Number) {
                // Wave 3 zero-reject soft priors: low-excitation slices pass when reporting honest low shin observability (ll_gamma <= 0.55).
                boolean lowObs = ((Number) llGamObj).doubleValue() <= 0.55;
                if (lowObs) realOkMatch++;
                else realFalseAccepts++;
            } else {
                if (!ok) realOkMatch++;
                else realFalseAccepts++;
            }
            if (sp.cleanRepeatabilityGroup && ok) {
                @SuppressWarnings("unchecked")
                Map<String, Object> bm = (Map<String, Object>) r.get("bones_cm");
                if (bm != null) {
                    for (String ck : cleanKeys) {
                        if ("eye_height".equals(ck)) {
                            cleanBonesByKey.get(ck).add(((Number) r.get("eye_height_cm")).doubleValue());
                        } else if ("foot_y".equals(ck)) {
                            cleanBonesByKey.get(ck).add(((Number) r.get("foot_y_cm")).doubleValue());
                        } else if (bm.get(ck) instanceof Number) {
                            cleanBonesByKey.get(ck).add(((Number) bm.get(ck)).doubleValue());
                        }
                    }
                }
            }
        }

        Map<String, Object> repeatabilitySummary = new LinkedHashMap<>();
        double maxCvPct = 0.0;
        double sumCvPct = 0.0;
        int cvCount = 0;
        for (String ck : cleanKeys) {
            Map<String, Object> st = summarizeDoubleList(cleanBonesByKey.get(ck));
            repeatabilitySummary.put(ck, st);
            if (!"foot_y".equals(ck) && st.get("cv_pct") instanceof Number) {
                double cv = ((Number) st.get("cv_pct")).doubleValue();
                maxCvPct = Math.max(maxCvPct, cv);
                sumCvPct += cv;
                cvCount++;
            }
        }

        // 2. Deterministic multi-stature & floor-offset grid applied to real HumanSkeleton
        Map<SkeletonConfigOffsets, Float> nikkiCal = new LinkedHashMap<>(rawDefaultOffsets());
        nikkiCal.put(SkeletonConfigOffsets.HEAD, 0.14266f);
        nikkiCal.put(SkeletonConfigOffsets.NECK, 0.07949f);
        nikkiCal.put(SkeletonConfigOffsets.UPPER_CHEST, 0.19991f);
        nikkiCal.put(SkeletonConfigOffsets.CHEST, 0.19991f);
        nikkiCal.put(SkeletonConfigOffsets.WAIST, 0.18464f);
        nikkiCal.put(SkeletonConfigOffsets.HIP, 0.041122817f);
        nikkiCal.put(SkeletonConfigOffsets.UPPER_LEG, 0.41781f);
        nikkiCal.put(SkeletonConfigOffsets.LOWER_LEG, 0.50828f);
        nikkiCal.put(SkeletonConfigOffsets.UPPER_ARM, 0.31701f);
        nikkiCal.put(SkeletonConfigOffsets.LOWER_ARM, 0.29422f);
        nikkiCal.put(SkeletonConfigOffsets.HIPS_WIDTH, 0.26f);
        nikkiCal.put(SkeletonConfigOffsets.SHOULDERS_WIDTH, 0.35f);
        nikkiCal.put(SkeletonConfigOffsets.SHOULDERS_DISTANCE, 0.1041f);

        double[] staturesM = {1.50, 1.635, 1.76, 1.90, 2.00};
        double[] floorShiftsM = {-0.15, 0.0, +0.15};
        List<Map<String, Object>> synthCases = new ArrayList<>();
        Map<String, List<Double>> synthErrsByBone = new LinkedHashMap<>();
        String[] synthBoneKeys = {"head", "neck", "torso", "upper_leg", "lower_leg", "hips_width", "upper_arm", "lower_arm", "eye_height"};
        for (String sk : synthBoneKeys) synthErrsByBone.put(sk, new ArrayList<>());
        List<Double> synthClosureErrs = new ArrayList<>();
        int synthPass = 0;

        for (double eyeM : staturesM) {
            Map<SkeletonConfigOffsets, Float> truth = scaleOffsetsMap(rawDefaultOffsets(), eyeM);
            truth.put(SkeletonConfigOffsets.UPPER_ARM, (float) (0.31 * (eyeM / 1.60)));
            truth.put(SkeletonConfigOffsets.LOWER_ARM, (float) (0.28 * (eyeM / 1.60)));
            for (double yF : floorShiftsM) {
                String lbl = String.format("synth_%.3fm_f%+.2f", eyeM, yF);
                Map<String, Object> c = runSynthStatureAndFloorCase(lbl, truth, yF, false, true, false, 115.0, eyeM);
                synthCases.add(c);
                if (Boolean.TRUE.equals(c.get("ok"))) {
                    synthPass++;
                    if (c.get("floor_closure_err_cm") instanceof Number) {
                        synthClosureErrs.add(((Number) c.get("floor_closure_err_cm")).doubleValue());
                    }
                    @SuppressWarnings("unchecked")
                    Map<String, Double> be = (Map<String, Double>) c.get("bone_err_cm");
                    if (be != null) {
                        for (String sk : synthBoneKeys) {
                            if (be.containsKey(sk)) synthErrsByBone.get(sk).add(be.get(sk));
                        }
                    }
                }
            }
        }
        Map<String, Object> synthBoneStats = new LinkedHashMap<>();
        for (String sk : synthBoneKeys) {
            synthBoneStats.put(sk, summarizeDoubleList(synthErrsByBone.get(sk)));
        }

        // 3. Controller vs Optical wrist E_arm_jump + shallow rejection
        Map<SkeletonConfigOffsets, Float> armTruth = new LinkedHashMap<>(rawDefaultOffsets());
        armTruth.put(SkeletonConfigOffsets.UPPER_ARM, 0.32f);
        armTruth.put(SkeletonConfigOffsets.LOWER_ARM, 0.27f);
        Map<String, Object> armCtrl = runSynthStatureAndFloorCase("arm_ctrl", armTruth, 0.0, false, true, false, 115.0, PhysicsProportionsCalibrator.DEFAULT_HEIGHT_M);
        Map<String, Object> armOptNoRot = runSynthStatureAndFloorCase("arm_opt_norot", armTruth, 0.0, true, false, false, 115.0, PhysicsProportionsCalibrator.DEFAULT_HEIGHT_M);
        Map<String, Object> armOptSmooth = runSynthStatureAndFloorCase("arm_opt_smooth", armTruth, 0.0, true, true, false, 115.0, PhysicsProportionsCalibrator.DEFAULT_HEIGHT_M);
        Map<String, Object> armShallow = runSynthStatureAndFloorCase("arm_shallow_50deg", armTruth, 0.0, false, true, false, 50.0, PhysicsProportionsCalibrator.DEFAULT_HEIGHT_M);

        double maxArmJumpCm = Double.NaN;
        if (Boolean.TRUE.equals(armCtrl.get("arms_solved")) && Boolean.TRUE.equals(armOptNoRot.get("arms_solved"))) {
            @SuppressWarnings("unchecked")
            Map<String, Object> bCtrl = (Map<String, Object>) armCtrl.get("bones_cm");
            @SuppressWarnings("unchecked")
            Map<String, Object> bOpt1 = (Map<String, Object>) armOptNoRot.get("bones_cm");
            double du1 = Math.abs(((Number) bCtrl.get("upper_arm")).doubleValue() - ((Number) bOpt1.get("upper_arm")).doubleValue());
            double dl1 = Math.abs(((Number) bCtrl.get("lower_arm")).doubleValue() - ((Number) bOpt1.get("lower_arm")).doubleValue());
            maxArmJumpCm = Math.max(du1, dl1);
            if (Boolean.TRUE.equals(armOptSmooth.get("arms_solved"))) {
                @SuppressWarnings("unchecked")
                Map<String, Object> bOpt2 = (Map<String, Object>) armOptSmooth.get("bones_cm");
                double du2 = Math.abs(((Number) bCtrl.get("upper_arm")).doubleValue() - ((Number) bOpt2.get("upper_arm")).doubleValue());
                double dl2 = Math.abs(((Number) bCtrl.get("lower_arm")).doubleValue() - ((Number) bOpt2.get("lower_arm")).doubleValue());
                maxArmJumpCm = Math.max(maxArmJumpCm, Math.max(du2, dl2));
            }
        }
        Map<String, Object> armEval = new LinkedHashMap<>();
        armEval.put("max_arm_jump_cm", Double.isNaN(maxArmJumpCm) ? null : round3(maxArmJumpCm));
        armEval.put("shallow_rejected", Boolean.FALSE.equals(armShallow.get("arms_solved")));
        armEval.put("ctrl", armCtrl);
        armEval.put("opt_norot", armOptNoRot);
        armEval.put("opt_smooth", armOptSmooth);

        // 4. ContinuousMounting 120851 + 5-slice include_hands=true arm-mount gate + FirstTimeSetup 044516 on real HumanSkeleton
        Path p120851 = sessionsDir.resolve("rec_2026-11-28_120851.slimebin");
        Map<String, Object> mount120851 = Files.isRegularFile(p120851) ? evalContinuousMount120851(p120851) : null;
        List<ContinuousMountArmSpec> armMountSpecs = Arrays.asList(
            new ContinuousMountArmSpec("140054_mount", "autocalib_mounting_2026-12-08_140054.slimebin", 0.0, null, 2.5, 5.0, 0),
            new ContinuousMountArmSpec("133451_mount", "autocalib_mounting_2026-12-08_133451.slimebin", 0.0, null, 2.0, 3.0, 0),
            new ContinuousMountArmSpec("001316_mount", "rec_2026-12-07_001316.slimebin", 319.5, 409.4, 2.5, 7.5, 0),
            new ContinuousMountArmSpec("231106_calib2", "rec_2026-11-26_231106.slimebin", 87.8, 175.0, 2.5, 5.0, null),
            new ContinuousMountArmSpec("120851_automount_with_hands", "rec_2026-11-28_120851.slimebin", 24.5, 48.9, 2.0, 3.0, null)
        );
        List<Map<String, Object>> armMountOut = new ArrayList<>();
        int armMountPass = 0;
        for (ContinuousMountArmSpec asp : armMountSpecs) {
            Path ap = sessionsDir.resolve(asp.fileName);
            if (!Files.isRegularFile(ap)) continue;
            Map<String, Object> ar = evalContinuousMountWithHands(ap, asp);
            armMountOut.add(ar);
            if (Boolean.TRUE.equals(ar.get("pass"))) armMountPass++;
        }
        Path p044516 = sessionsDir.resolve("rec_2026-11-29_044516.slimebin");
        Map<String, Object> fts044516 = Files.isRegularFile(p044516) ? evalFirstTimeSetup044516(p044516) : null;

        // 5. Optional child-JVM -Xmx128M live-ballast heap survival
        Map<String, Object> heapRes = null;
        Boolean heapPass = null;
        if (runHeapCheck) {
            heapRes = runHeapBallastParent();
            heapPass = Boolean.TRUE.equals(heapRes.get("pass"));
        }

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("schema_version", 1);
        out.put("elapsed_s", round2((System.nanoTime() - t0) * 1e-9));
        out.put("n_real_slices_total", realSlicesOut.size());
        out.put("n_real_slices_ok", realOkMatch);
        out.put("real_false_accepts", realFalseAccepts);
        out.put("real_false_rejects", realFalseRejects);
        out.put("clean_repeatability", repeatabilitySummary);
        out.put("cv_prop_max_pct", cvCount > 0 ? round3(maxCvPct) : null);
        out.put("cv_prop_mean_pct", cvCount > 0 ? round3(sumCvPct / cvCount) : null);
        out.put("n_synth_statures", synthCases.size());
        out.put("n_synth_pass", synthPass);
        out.put("synth_bone_err_cm", synthBoneStats);
        out.put("synth_foot_closure_cm", summarizeDoubleList(synthClosureErrs));
        out.put("arm_ctrl_vs_optical", armEval);
        out.put("continuous_mount_120851", mount120851);
        out.put("n_continuous_mount_arms_total", armMountOut.size());
        out.put("n_continuous_mount_arms_pass", armMountPass);
        out.put("continuous_mount_arms", armMountOut);
        out.put("first_time_setup_044516", fts044516);
        out.put("heap_ballast_check", heapRes);
        out.put("heap_ballast_pass", heapPass);
        out.put("real_slices", realSlicesOut);
        out.put("synth_cases", synthCases);
        return out;
    }

    private static Map<String, Object> runHeapBallastParent() throws IOException, InterruptedException {
        String javaHome = System.getProperty("java.home");
        File winExe = new File(javaHome, "bin/java.exe");
        String javaBin = winExe.exists() ? winExe.getAbsolutePath() : new File(javaHome, "bin/java").getAbsolutePath();
        String cp = System.getProperty("java.class.path");

        ProcessBuilder pb = new ProcessBuilder(
            javaBin, "-Xmx128M", "-cp", cp, "EtalonReplayRunner", "--heap-ballast-child"
        );
        pb.redirectErrorStream(true);
        Process proc = pb.start();
        StringBuilder sb = new StringBuilder();
        try (BufferedReader br = new BufferedReader(new InputStreamReader(proc.getInputStream(), StandardCharsets.UTF_8))) {
            String line;
            while ((line = br.readLine()) != null) {
                sb.append(line).append('\n');
            }
        }
        boolean finished = proc.waitFor(180L, TimeUnit.SECONDS);
        if (!finished) proc.destroyForcibly();
        int rc = finished ? proc.exitValue() : -1;
        String outStr = sb.toString();
        boolean oom = outStr.contains("OutOfMemoryError");
        boolean pass = finished && rc == 0 && !oom && outStr.contains("ALL_128M_BATCH_STAGES_PASSED");

        Map<String, Object> res = new LinkedHashMap<>();
        res.put("pass", pass);
        res.put("exit_code", rc);
        res.put("timed_out", !finished);
        res.put("oom_detected", oom);
        res.put("output_tail", outStr.length() > 1200 ? outStr.substring(outStr.length() - 1200) : outStr);
        return res;
    }

    private static volatile byte[] sLiveBallastRef;

    private static void runHeapBallastChild() throws Throwable {
        final int ballastBytes = 45 * 1024 * 1024;
        byte[] ballast = new byte[ballastBytes];
        Arrays.fill(ballast, (byte) 0x5A);
        sLiveBallastRef = ballast;

        Runtime rt = Runtime.getRuntime();
        double maxMb = rt.maxMemory() / (1024.0 * 1024.0);
        System.out.printf("HeapChild maxHeap=%.2f MB ballast=%.2f MB%n", maxMb, ballast.length / (1024.0 * 1024.0));

        // Run 90 s @ 162 Hz unassigned FirstTimeSetup with and without acceleration.
        System.gc();
        Thread.sleep(50L);
        long baseUsed = ManagementFactory.getMemoryMXBean().getHeapMemoryUsage().getUsed();
        List<MemoryPoolMXBean> pools = new ArrayList<>();
        for (MemoryPoolMXBean p : ManagementFactory.getMemoryPoolMXBeans()) {
            if (p.getType() == MemoryType.HEAP) {
                p.resetPeakUsage();
                pools.add(p);
            }
        }

        // The rig must leave scope before measuring memory retained after shutdown.
        runHeapBallastStages(false);
        runHeapBallastStages(true);

        System.gc();
        Thread.sleep(60L);
        long afterUsed = ManagementFactory.getMemoryMXBean().getHeapMemoryUsage().getUsed();
        double retainedMb = (afterUsed - baseUsed) / (1024.0 * 1024.0);
        System.out.printf("HeapChild retainedDelta=%.2f MB (< 6.0 MB) ballastByte=%d%n", retainedMb, sLiveBallastRef[0] & 0xFF);
        if (retainedMb >= 6.0) {
            throw new IllegalStateException("Retained heap delta too high: " + retainedMb + " MB");
        }
        System.out.println("ALL_128M_BATCH_STAGES_PASSED");
    }

    // Memory-only fixture. Derive linear acceleration from the same world-space
    // joint trajectories as the tracker rotations, then send it in chip coordinates.
    private static double[] point(double[] origin, float[] q, double x, double y, double z) {
        double[] p = new double[3];
        quatRotateVecXyzw(q, x, y, z, p);
        for (int j = 0; j < 3; j++) p[j] += origin[j];
        return p;
    }

    private static final class HeapFrame {
        final float[] qH = new float[4], qCh = new float[4], qWa = new float[4], qHp = new float[4];
        final float[] qTh = new float[4], qSh = new float[4], qUa = new float[4], qLa = new float[4], qCtrl = new float[4];
        final float[][] qs = {qHp, qWa, qCh, qTh, qTh, qSh, qSh, qUa, qUa};
        final double[][] p = new double[N_IMUS][];
        final double[][] hands = new double[2][];
        final double[] head;

        HeapFrame(double t, Map<SkeletonConfigOffsets, Float> lengths) {
            double bodyYaw = (t > 45.0) ? 110.0 * Math.sin(0.85 * (t - 45.0)) : 0.0;
            double hYaw = (t >= 3.5 && t <= 9.5) ? 42.0 * Math.sin(2.0 * Math.PI * (t - 3.5) / 6.0) : 0.0;
            double chP = (t >= 10.0 && t <= 30.0) ? -48.0 * Math.abs(Math.sin(Math.PI * (t - 10.0) / 4.0)) : 0.0;
            double thP = (t >= 10.0 && t <= 22.0) ? 55.0 * Math.abs(Math.sin(Math.PI * (t - 10.0) / 4.0)) : 0.0;
            double shP = (t >= 10.0 && t <= 22.0) ? -25.0 * Math.abs(Math.sin(Math.PI * (t - 10.0) / 4.0)) : 0.0;
            double chR = (t >= 22.0 && t <= 30.0) ? 20.0 * Math.sin(Math.PI * (t - 22.0) / 4.0) : 0.0;
            double elb = (t >= 30.0 && t <= 45.0) ? 105.0 * (0.5 - 0.5 * Math.cos(2.0 * (t - 30.0))) : 20.0;

            eulerYzxToXyzw(bodyYaw + hYaw, 0.35 * chP, 0.0, qH);
            eulerYzxToXyzw(bodyYaw, chP, chR, qCh);
            eulerYzxToXyzw(bodyYaw, 0.7 * chP, 0.7 * chR, qWa);
            eulerYzxToXyzw(bodyYaw, 0.4 * chP, 0.4 * chR, qHp);
            eulerYzxToXyzw(bodyYaw, thP, 0.0, qTh);
            eulerYzxToXyzw(bodyYaw, shP, 0.0, qSh);
            eulerYzxToXyzw(bodyYaw, 35.0 * Math.sin(t), -35.0, qUa);
            eulerYzxToXyzw(bodyYaw, 35.0 * Math.sin(t) + elb, -35.0, qLa);

            float[] halfHoriz = new float[4];
            eulerYzxToXyzw(180.0, 0.0, 0.0, halfHoriz);
            quatMulXyzw(qLa, halfHoriz, qCtrl);
            double shin = lengths.get(SkeletonConfigOffsets.LOWER_LEG) - 0.04;
            double thigh = lengths.get(SkeletonConfigOffsets.UPPER_LEG);
            double upperArm = lengths.get(SkeletonConfigOffsets.UPPER_ARM);
            double lowerArm = lengths.get(SkeletonConfigOffsets.LOWER_ARM);
            double chest = lengths.get(SkeletonConfigOffsets.UPPER_CHEST) + lengths.get(SkeletonConfigOffsets.CHEST);
            double[] knee = point(new double[] {0, 0.04, 0}, qSh, 0, shin, 0);
            double[] pelvis = point(knee, qTh, 0, thigh, 0);
            double[] waist = point(pelvis, qHp, 0, lengths.get(SkeletonConfigOffsets.HIP), 0);
            double[] thorax = point(waist, qWa, 0, lengths.get(SkeletonConfigOffsets.WAIST), 0);
            double[] neck = point(thorax, qCh, 0, chest, 0);
            head = point(neck, qH, 0, lengths.get(SkeletonConfigOffsets.NECK), -lengths.get(SkeletonConfigOffsets.HEAD));
            p[0] = point(pelvis, qHp, 0, 0.02, -0.10);
            p[1] = point(waist, qWa, 0, 0.10, -0.08);
            p[2] = point(thorax, qCh, 0, 0.5 * chest, -0.12);
            for (int side = 0; side < 2; side++) {
                double sign = side == 0 ? -0.5 : 0.5;
                double[] hip = point(pelvis, qHp, sign * lengths.get(SkeletonConfigOffsets.HIPS_WIDTH), 0, 0);
                double[] shoulder = point(neck, qCh, sign * lengths.get(SkeletonConfigOffsets.SHOULDERS_WIDTH), -0.08, 0);
                p[3 + side] = point(hip, qTh, 0, -0.65 * thigh, -0.05);
                p[5 + side] = point(point(hip, qTh, 0, -thigh, 0), qSh, 0, -0.7 * shin, -0.04);
                p[7 + side] = point(shoulder, qUa, 0, -0.5 * upperArm, -0.04);
                double[] wrist = point(point(shoulder, qUa, 0, -upperArm, 0), qLa, 0, -lowerArm, 0);
                hands[side] = point(wrist, qCtrl, 0, -0.035, 0.13);
            }
        }
    }

    private static void runHeapBallastStages(boolean withAcceleration) throws Throwable {
        Map<SkeletonConfigOffsets, Float> lengths = scaleOffsetsMap(rawDefaultOffsets(), 1.78);
        CalibRig rig = createCalibRig(rawDefaultOffsets(), true, true, false);
        try {
            FirstTimeSetupCalibrator setup = new FirstTimeSetupCalibrator();
            setup.start(rig.skel);
            final double dt = 1.0 / 162.0;
            HeapFrame prev = new HeapFrame(-dt, lengths);
            HeapFrame frame = new HeapFrame(0.0, lengths);
            float[] a = new float[3];
            for (int i = 0; i < 14580; i++) {
                long nowNs = 1_000_000_000L + Math.round(i * dt * 1e9);
                HeapFrame next = new HeapFrame((i + 1) * dt, lengths);
                for (int j = -1; j < 2; j++) {
                    double[] pos = j < 0 ? frame.head : frame.hands[j];
                    float[] q = j < 0 ? frame.qH : frame.qCtrl;
                    Tracker tracker = j < 0 ? rig.head : (j == 0 ? rig.lHand : rig.rHand);
                    setTrackerPose(tracker, (float) pos[0], (float) pos[1], (float) pos[2], q[3], q[0], q[1], q[2], true, 0f, nowNs);
                }
                for (int k = 0; k < N_IMUS; k++) {
                    float[] q = frame.qs[k];
                    if (withAcceleration) for (int j = 0; j < 3; j++) {
                        a[j] = (float) ((next.p[k][j] - 2 * frame.p[k][j] + prev.p[k][j]) / (dt * dt));
                    }
                    setCalibImuTracker(rig.imus[k], q[3], q[0], q[1], q[2], a[0], a[1], a[2], true, 0f, nowNs);
                }
                setup.captureTickFromSkeleton(rig.skel, nowNs);
                prev = frame;
                frame = next;
            }
            OnlineTrackerPositionEstimator est = rig.mgr.getTrackerPositionEstimator();
            est.setActiveTopology(true, true, true);
            IkHeadingManager.FirstTimeSetupView sv = setup.stopAndSolve(rig.skel, est);
            if (!withAcceleration) {
                if (sv.getSummary() != null || !"ERROR".equals(sv.getState()) || sv.getErrorMessage() == null) {
                    throw new IllegalStateException("Blind setup guessed an assignment without acceleration");
                }
                System.out.println("Blind zero-acceleration control abstained: " + sv.getErrorMessage());
                return;
            }
            if (sv.getSummary() == null || !sv.getSummary().getOk()) {
                throw new IllegalStateException("128M child FirstTimeSetup solve failed: " + sv.getErrorMessage());
            }
            setup.apply(rig.skel, est, true, Boolean.TRUE, () -> {
                est.onMountingOrFullReset(rig.skel);
                return Unit.INSTANCE;
            }, () -> Unit.INSTANCE);
        } finally {
            rig.mgr.shutdown();
        }
    }
}
