import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import dev.slimevr.config.ArmsResetModes;
import dev.slimevr.desktop.BuildConfigKt;
import dev.slimevr.tracking.processor.Bone;
import dev.slimevr.tracking.processor.HumanPoseManager;
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets;
import dev.slimevr.tracking.processor.ik.AnalyticalSmoothSpine;
import dev.slimevr.tracking.processor.ik.AutoHeadingOriKotlinNet;
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery;
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator;
import dev.slimevr.tracking.processor.ik.HighDisturbanceTrackerFilter;
import dev.slimevr.tracking.processor.ik.HmdRecenterGuard;
import dev.slimevr.tracking.processor.ik.IkMath;
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator;
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton;
import dev.slimevr.tracking.trackers.Tracker;
import dev.slimevr.tracking.trackers.TrackerPosition;
import dev.slimevr.tracking.trackers.TrackerStatus;
import dev.slimevr.tracking.trackers.udp.MagnetometerStatus;
import dev.slimevr.tracking.trackers.udp.TrackerDataType;
import io.eiren.util.logging.LogManager;
import io.github.axisangles.ktmath.Quaternion;
import io.github.axisangles.ktmath.Vector3;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.io.RandomAccessFile;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.logging.Level;

/**
 * Headless deterministic replay and automated etalon scorer running the exact production
 * SlimeVR-Server IK, Tracker Position Estimator, High-Disturbance Tracker Filter, Auto-Heading, HMD Recenter Guard, and Continuous
 * Mounting classes directly from {@code dist/slimevr.jar} at native cadence ({@code stride=1}).
 *
 * <p>Usage:
 * <pre>
 * java -Xmx512M -cp "&lt;classes&gt;;&lt;dist/slimevr.jar&gt;" EtalonReplayRunner \
 *     --slimebin &lt;path&gt; --events &lt;etalon/events.csv&gt; --out &lt;out.json&gt; [--stride 1] [--layout 9|6]
 * </pre>
 */
public final class EtalonReplayRunner {

    private static final String MAGIC = "SLIMEHR1";
    private static final int HEADER_BYTES = 32;
    private static final int RECORD_BYTES = 776;
    private static final String DUMP_MAGIC = "SLIMELV1";
    private static final int DUMP_HEADER_BYTES = 32;
    private static final int DUMP_RECORD_BYTES = 824;
    private static final int N_DUMP_BONES = 18;
    private static final int N_IMUS = 9;
    private static final int TOTAL_EDGE_SLOTS = 9;
    private static final int EDGE_HIP_CHEST_DIRECT = 8;
    private static final int SPINE_OUT_DIM = 12;
    private static final double RAD_TO_DEG = 180.0 / Math.PI;

    private static final String[] IMU_NAMES = {
        "HIP", "WAIST", "CHEST",
        "LEFT_UPPER_LEG", "RIGHT_UPPER_LEG",
        "LEFT_LOWER_LEG", "RIGHT_LOWER_LEG",
        "LEFT_UPPER_ARM", "RIGHT_UPPER_ARM"
    };

    private static final int[] SLOTS_9T = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    private static final int[] SLOTS_6T = {0, 2, 3, 4, 5, 6};

    private static final double[] TRUE_R3_072652 = {
        -6.6, -3.4, -12.1, 10.0, -18.7, -21.1, 2.7, -30.0, 15.5
    };

    // Cached MethodHandles & VarHandles for Kotlin @JvmInline value-class flattened methods & internal fields
    private static final MethodHandle MH_TRACKER_SET_POS;
    private static final MethodHandle MH_TRACKER_SET_ROT;
    private static final MethodHandle MH_TRACKER_SET_ACC;
    private static final VarHandle VH_TRACKER_LAST_TICK;
    private static final MethodHandle MH_STRAP_STEP_GUARDED;
    private static final MethodHandle MH_SKEL_UPDATE_TRANSFORMS;
    private static final Field FLD_AH_LIVE_CONTROL;
    private static final Field FLD_CTRL_POST_SIT_BURST;

    static {
        try {
            MethodHandles.Lookup pub = MethodHandles.publicLookup();
            MethodHandles.Lookup privTracker = MethodHandles.privateLookupIn(Tracker.class, MethodHandles.lookup());
            MH_TRACKER_SET_POS = pub.unreflect(findByPrefix(Tracker.class, "setPosition-"));
            MH_TRACKER_SET_ROT = pub.unreflect(findByPrefix(Tracker.class, "setRotation-"));
            MH_TRACKER_SET_ACC = pub.unreflect(findByPrefix(Tracker.class, "setAcceleration-"));
            VH_TRACKER_LAST_TICK = privTracker.findVarHandle(Tracker.class, "lastDataTickNs", long.class);
            MH_STRAP_STEP_GUARDED = pub.unreflect(findByPrefixExactArgs(OnlineTrackerPositionEstimator.class, "stepDirectGuarded-", 10));

            Method updTrans = HumanSkeleton.class.getDeclaredMethod("updateTransforms");
            updTrans.setAccessible(true);
            MH_SKEL_UPDATE_TRANSFORMS = MethodHandles.lookup().unreflect(updTrans);

            Field fLive = null;
            Field fBurst = null;
            try {
                fLive = AutoHeadingRecovery.class.getDeclaredField("liveControl");
                fLive.setAccessible(true);
                Class<?> ctrlCls = Class.forName(AutoHeadingRecovery.class.getName() + "$ControlTarget");
                fBurst = ctrlCls.getDeclaredField("postSitBurst");
                fBurst.setAccessible(true);
            } catch (Throwable ignored) {
                fLive = null;
                fBurst = null;
            }
            FLD_AH_LIVE_CONTROL = fLive;
            FLD_CTRL_POST_SIT_BURST = fBurst;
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

    private static Method findByPrefixExactArgs(Class<?> cls, String prefix, int paramCount) {
        for (Method m : cls.getMethods()) {
            if (m.getName().startsWith(prefix) && !m.getName().endsWith("$default") && m.getParameterCount() == paramCount) {
                return m;
            }
        }
        throw new IllegalStateException("Method not found: " + prefix + " (args=" + paramCount + ") on " + cls.getName());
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
        int nTotal;
        long t0Ns;
        long tLastNs;
        double durationS;
        boolean anyLHandConn;
        boolean anyRHandConn;
        Map<Integer, double[]> segPsi = new HashMap<>();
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
        boolean mermaidRefined;
        double[] mermaidDeltaDeg;
        int walkFwdSamples;
        double[] phiRad;
        double[] peakTiltDeg;
        double[] planarity;
        boolean[] confident;
        List<String> skippedParts;
        double mountMaeActiveDeg = Double.NaN;
        double[] perImuMountErrDeg;
        boolean bow25Tested;
        int bow25FixedCount;
        double bow25MaeDeg = Double.NaN;
        double cleanMermaidMaxDeg = Double.NaN;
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
        int stride = 1;
        int layout = 9;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--slimebin" -> slimebinPath = Paths.get(args[++i]);
                case "--events" -> eventsPath = Paths.get(args[++i]);
                case "--out" -> outPath = Paths.get(args[++i]);
                case "--dump-live-pose" -> dumpPosePath = Paths.get(args[++i]);
                case "--stride" -> stride = Integer.parseInt(args[++i]);
                case "--layout" -> layout = Integer.parseInt(args[++i]);
                default -> throw new IllegalArgumentException("Unknown argument: " + args[i]);
            }
        }
        if (slimebinPath == null || (dumpPosePath == null && (eventsPath == null || outPath == null))) {
            System.err.println("Usage: EtalonReplayRunner --slimebin <path> --events <events.csv> --out <out.json> [--dump-live-pose <out.bin>] [--stride 1] [--layout 9|6]");
            System.exit(2);
        }
        if (stride < 1) {
            throw new IllegalArgumentException("--stride must be >= 1, got " + stride);
        }
        if (layout != 9 && layout != 6) {
            throw new IllegalArgumentException("--layout must be 9 or 6, got " + layout);
        }

        long tWallStart = System.nanoTime();
        ObjectMapper mapper = new ObjectMapper();
        String recName = slimebinPath.getFileName().toString();

        JsonNode metaNode = loadCompanionMeta(slimebinPath, mapper);
        Map<Integer, ResetRecord> resetMap = loadResetsJsonl(slimebinPath, mapper);
        List<EventRow> matchingEvents = (eventsPath != null)
            ? loadEventsCsv(eventsPath, recName)
            : Collections.emptyList();

        PreScanResult pre = prescanSlimebin(slimebinPath, resetMap);

        Map<String, Object> report = runReplay(
            slimebinPath, recName, metaNode, resetMap, matchingEvents, pre, stride, layout, tWallStart, dumpPosePath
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
        if (fileLen < HEADER_BYTES + RECORD_BYTES) {
            throw new IllegalArgumentException("Invalid or empty .slimebin: " + path + " (bytes=" + fileLen + ")");
        }

        final int chunkFrames = 4096;
        byte[] hdr = new byte[HEADER_BYTES];
        byte[] chunk = new byte[chunkFrames * RECORD_BYTES];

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
            ByteBuffer hbb = ByteBuffer.wrap(hdr).order(ByteOrder.LITTLE_ENDIAN);
            String magic = new String(hdr, 0, 8, StandardCharsets.US_ASCII);
            int ver = hbb.getInt(8);
            int recB = hbb.getInt(12);
            int nNat = hbb.getInt(16);
            int nImu = hbb.getInt(20);
            int nOut = hbb.getInt(24);
            if (!MAGIC.equals(magic) || ver != 1 || recB != RECORD_BYTES || nNat != 3 || nImu != 9 || nOut != 7) {
                throw new IllegalArgumentException(String.format(
                    "Unsupported header magic=%s ver=%d rec=%d nat=%d imu=%d out=%d", magic, ver, recB, nNat, nImu, nOut));
            }

            long payloadBytes = fileLen - HEADER_BYTES;
            int nTotal = (int) (payloadBytes / RECORD_BYTES);
            res.nTotal = nTotal;

            int fIdx = 0;
            float[] curAdjQ = new float[N_IMUS * 4];

            while (fIdx < nTotal) {
                int batch = Math.min(chunkFrames, nTotal - fIdx);
                int toRead = batch * RECORD_BYTES;
                int got = readFully(bis, chunk, 0, toRead);
                if (got != toRead) throw new IOException("Unexpected EOF at frame " + fIdx);
                ByteBuffer bb = ByteBuffer.wrap(chunk, 0, toRead).order(ByteOrder.LITTLE_ENDIAN);

                for (int b = 0; b < batch; b++, fIdx++) {
                    int base = b * RECORD_BYTES;
                    long nano = bb.getLong(base);
                    if (fIdx == 0) res.t0Ns = nano;
                    res.tLastNs = nano;

                    int flags = bb.getInt(base + 16);
                    if ((flags & (1 << 13)) != 0) res.anyLHandConn = true;
                    if ((flags & (1 << 14)) != 0) res.anyRHandConn = true;

                    int rc = bb.getInt(base + 20);
                    if (fIdx == 0) {
                        curRc = rc;
                        prevRc = rc;
                    } else if (rc != prevRc) {
                        finalizeSegPsi(res.segPsi, curRc, cNum, sNum, segFrameCnt);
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
                    for (int j = 0; j < N_IMUS; j++) {
                        int o = base + 120 + j * 48;
                        float qrx = bb.getFloat(o + 0);
                        float qry = bb.getFloat(o + 4);
                        float qrz = bb.getFloat(o + 8);
                        float qrw = bb.getFloat(o + 12);
                        float qax = bb.getFloat(o + 16);
                        float qay = bb.getFloat(o + 20);
                        float qaz = bb.getFloat(o + 24);
                        float qaw = bb.getFloat(o + 28);
                        curAdjQ[j * 4 + 0] = qax;
                        curAdjQ[j * 4 + 1] = qay;
                        curAdjQ[j * 4 + 2] = qaz;
                        curAdjQ[j * 4 + 3] = qaw;

                        quatToMat3Norm(qrx, qry, qrz, qrw, rRawLag[slotCur][j]);
                        quatToMat3Norm(qax, qay, qaz, qaw, rAdjLag[slotCur][j]);

                        if (segFrameCnt >= lag && (segFrameCnt % lag) == 0) {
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
            finalizeSegPsi(res.segPsi, curRc, cNum, sNum, segFrameCnt);
        }
        res.durationS = (res.tLastNs - res.t0Ns) * 1e-9;
        return res;
    }

    private static void finalizeSegPsi(
        Map<Integer, double[]> segPsi, int rc, double[] cNum, double[] sNum, int cnt
    ) {
        double[] psi = new double[N_IMUS];
        if (cnt >= 10) {
            for (int j = 0; j < N_IMUS; j++) {
                if (cNum[j] != 0.0 || sNum[j] != 0.0) {
                    psi[j] = Math.atan2(sNum[j], cNum[j]);
                }
            }
        }
        segPsi.put(rc, psi);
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
    // Pass 2: Full-Pipeline Replay & Scoring
    // -------------------------------------------------------------------------

    private static Map<String, Object> runReplay(
        Path slimebinPath,
        String recName,
        JsonNode metaNode,
        Map<Integer, ResetRecord> resetMap,
        List<EventRow> matchingEvents,
        PreScanResult pre,
        int stride,
        int layout,
        long tWallStart,
        Path dumpPosePath
    ) throws Throwable {
        final int[] activeSlots = (layout == 6) ? SLOTS_6T : SLOTS_9T;
        final boolean isSixTracker = (layout == 6);
        final int connMaskMount = isSixTracker ? 0b001111101 : 0b111111111;

        Map<SkeletonConfigOffsets, Float> offsetsMap = buildOffsetsMap(metaNode);

        boolean hasNativeMeta = metaNode != null
            && metaNode.has("nativeDevices")
            && metaNode.get("nativeDevices").isArray();
        boolean metaLHandConn = hasNativeMeta
            ? isHandConnectedInMeta(metaNode, "LEFT_HAND", 1)
            : pre.anyLHandConn;
        boolean metaRHandConn = hasNativeMeta
            ? isHandConnectedInMeta(metaNode, "RIGHT_HAND", 2)
            : pre.anyRHandConn;

        Tracker headTracker = makeTracker(0, "HEAD", TrackerPosition.HEAD, true, false, true);
        Tracker lHandTracker = (metaLHandConn && pre.anyLHandConn)
            ? makeTracker(10, "LEFT_HAND", TrackerPosition.LEFT_HAND, true, false, false) : null;
        Tracker rHandTracker = (metaRHandConn && pre.anyRHandConn)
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
        List<Tracker> rawBodyList = new ArrayList<>();
        skelTrackersList.add(headTracker);
        if (lHandTracker != null) skelTrackersList.add(lHandTracker);
        if (rHandTracker != null) skelTrackersList.add(rHandTracker);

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
        skel.getLegTweaks().setEnabled(false);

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

        // Exact production f322ccf0d classes
        HmdRecenterGuard recenterGuard = new HmdRecenterGuard();
        OnlineTrackerPositionEstimator strap = new OnlineTrackerPositionEstimator();
        strap.setNominalPriorsFromSkeleton(skel);
        if (isSixTracker) {
            strap.setActiveTopology(false, false, false);
        }
        strap.onMountingOrFullReset(skel);

        AutoHeadingOriKotlinNet net = AutoHeadingOriKotlinNet.Companion.loadFromClasspath(AutoHeadingOriKotlinNet.RESOURCE_PATH);
        AutoHeadingRecovery ah = new AutoHeadingRecovery(strap, net);
        if (isSixTracker) {
            ah.setActiveTopologyForTest$core(false, false, false);
        }
        HighDisturbanceTrackerFilter poseGuard = new HighDisturbanceTrackerFilter();
        AnalyticalSmoothSpine spine = new AnalyticalSmoothSpine(skel, () -> ah, () -> poseGuard);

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
        long hmdLostEvents = 0;
        long stallHoldEvents = 0;
        long glitchHoldEvents = 0;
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
        double[] pHmd3 = new double[3];
        double[] ageMs9 = new double[N_IMUS];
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
        long prevPreUpdateNs = 0L;
        int prevRc = Integer.MIN_VALUE;
        double segUprightWalkS = 0.0;
        double lastTS = 0.0;
        int replayedFrames = 0;

        double[] identityPsi = new double[N_IMUS];
        double[] curPsi = identityPsi;

        Bone[] dumpBones = null;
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
            if (dumpPosePath.getParent() != null) {
                Files.createDirectories(dumpPosePath.getParent());
            }
            dumpOut = new BufferedOutputStream(new FileOutputStream(dumpPosePath.toFile()), 1 << 20);
            byte[] dumpHdr = new byte[DUMP_HEADER_BYTES];
            ByteBuffer hbb = ByteBuffer.wrap(dumpHdr).order(ByteOrder.LITTLE_ENDIAN);
            hbb.put(DUMP_MAGIC.getBytes(StandardCharsets.US_ASCII));
            hbb.putInt(8, 1);
            hbb.putInt(12, DUMP_RECORD_BYTES);
            hbb.putInt(16, N_DUMP_BONES);
            hbb.putInt(20, N_IMUS);
            hbb.putInt(24, layout);
            hbb.putInt(28, stride);
            dumpOut.write(dumpHdr);
            dumpFrameBuf = new byte[DUMP_RECORD_BYTES];
            dumpBb = ByteBuffer.wrap(dumpFrameBuf).order(ByteOrder.LITTLE_ENDIAN);
        }

        try {
            final int chunkFrames = 4096;
            byte[] chunk = new byte[chunkFrames * RECORD_BYTES];
            try (BufferedInputStream bis = new BufferedInputStream(new FileInputStream(slimebinPath.toFile()), 1 << 20)) {
                byte[] skipHdr = new byte[HEADER_BYTES];
                if (readFully(bis, skipHdr, 0, HEADER_BYTES) != HEADER_BYTES) {
                    throw new IOException("Short header in Pass 2");
                }

                int fIdx = 0;
                while (fIdx < pre.nTotal) {
                    int batch = Math.min(chunkFrames, pre.nTotal - fIdx);
                    int toRead = batch * RECORD_BYTES;
                    if (readFully(bis, chunk, 0, toRead) != toRead) {
                        throw new IOException("Unexpected EOF in Pass 2 at frame " + fIdx);
                    }
                    ByteBuffer bb = ByteBuffer.wrap(chunk, 0, toRead).order(ByteOrder.LITTLE_ENDIAN);

                    for (int b = 0; b < batch; b++, fIdx++) {
                        if (fIdx % stride != 0) continue;
                        int base = b * RECORD_BYTES;
                        replayedFrames++;

                        long nowNs = bb.getLong(base);
                        double tS = (nowNs - pre.t0Ns) * 1e-9;
                        double dtS = (replayedFrames == 1) ? 0.0 : Math.max(0.0, tS - lastTS);
                        lastTS = tS;

                        int flags = bb.getInt(base + 16);
                        int rc = bb.getInt(base + 20);
                        boolean hmdConn = (flags & (1 << 12)) != 0;

                        if (replayedFrames == 1) {
                            prevRc = rc;
                            curPsi = pre.segPsi.getOrDefault(rc, identityPsi);
                        } else if (rc != prevRc) {
                            RcTransition matchedTr = findTransitionForRc(pre.transitions, prevRc, rc);
                            String rType = (matchedTr != null) ? matchedTr.type : "yaw";
                            String rSrc = (matchedTr != null) ? matchedTr.source : "unknown";

                            if (prevRc == 0 && seg0UHat == null) {
                                seg0UHat = snapshotAllEdges(strap);
                            }

                            AutoHeadingRecovery.HeadingSnapshot preSnap = ah.getLastSnapshot();
                            double[] preApp = ah.getAppliedYawDegCopy();
                            double[] preTgt = preSnap.getTargetSafeDeg();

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

                            if ("full".equalsIgnoreCase(rType) || "mounting".equalsIgnoreCase(rType)) {
                                strap.onMountingOrFullReset(skel);
                                ah.onUserReset();
                                poseGuard.reset();
                                spine.reset();
                            } else {
                                strap.onYawReset(OnlineTrackerPositionEstimator.RESET_WARMUP_S);
                                ah.onUserReset();
                                poseGuard.onYawOrRecenterReset();
                            }

                            for (int e = 0; e < TOTAL_EDGE_SLOTS; e++) {
                                if (!strap.isEdgeGreen(e)) {
                                    prevEdgeGreen[e] = false;
                                }
                            }
                            if (!strap.isLockedGreen()) {
                                lockedBaseCaptured = false;
                            }

                            AutoHeadingRecovery.HeadingSnapshot postSnap = ah.getLastSnapshot();
                            double[] postApp = ah.getAppliedYawDegCopy();
                            double[] postTgt = postSnap.getTargetSafeDeg();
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
                            nextInferS = tS + 3.5;
                            prevPreUpdateNs = 0L;
                            segUprightWalkS = 0.0;
                            hasPrevFrameApp = false;
                        }

                        // Native devices
                        float hpx = bb.getFloat(base + 24), hpy = bb.getFloat(base + 28), hpz = bb.getFloat(base + 32);
                        float hqx = bb.getFloat(base + 36), hqy = bb.getFloat(base + 40), hqz = bb.getFloat(base + 44), hqw = bb.getFloat(base + 48);
                        float hAge = bb.getFloat(base + 52);
                        hmdPos3[0] = hpx; hmdPos3[1] = hpy; hmdPos3[2] = hpz;
                        hmdRot4[0] = hqx; hmdRot4[1] = hqy; hmdRot4[2] = hqz; hmdRot4[3] = hqw;
                        pHmd3[0] = hpx; pHmd3[1] = hpy; pHmd3[2] = hpz;

                        normQuatXyzwInto(hqx, hqy, hqz, hqw, qScratch);
                        float hnx = qScratch[0], hny = qScratch[1], hnz = qScratch[2], hnw = qScratch[3];
                        setTrackerPose(headTracker, hpx, hpy, hpz, hnw, hnx, hny, hnz, hmdConn, hAge, nowNs);
                        double hmdAgeMs = hmdConn ? (hAge >= 0f ? (double) hAge : 0.0) : 1e9;

                        if (lHandTracker != null) {
                            boolean lc = (flags & (1 << 13)) != 0;
                            float lAge = bb.getFloat(base + 84);
                            normQuatXyzwInto(bb.getFloat(base + 68), bb.getFloat(base + 72), bb.getFloat(base + 76), bb.getFloat(base + 80), qScratch);
                            setTrackerPose(lHandTracker, bb.getFloat(base + 56), bb.getFloat(base + 60), bb.getFloat(base + 64),
                                qScratch[3], qScratch[0], qScratch[1], qScratch[2], lc, lAge, nowNs);
                        }
                        if (rHandTracker != null) {
                            boolean rcHand = (flags & (1 << 14)) != 0;
                            float rAge = bb.getFloat(base + 116);
                            normQuatXyzwInto(bb.getFloat(base + 100), bb.getFloat(base + 104), bb.getFloat(base + 108), bb.getFloat(base + 112), qScratch);
                            setTrackerPose(rHandTracker, bb.getFloat(base + 88), bb.getFloat(base + 92), bb.getFloat(base + 96),
                                qScratch[3], qScratch[0], qScratch[1], qScratch[2], rcHand, rAge, nowNs);
                        }

                        // 9 IMUs
                        boolean anyActiveImuStale = !hmdConn || (hmdAgeMs > 50.0);
                        for (int j = 0; j < N_IMUS; j++) {
                            int o = base + 120 + j * 48;
                            float qrx = bb.getFloat(o + 0), qry = bb.getFloat(o + 4), qrz = bb.getFloat(o + 8), qrw = bb.getFloat(o + 12);
                            float qax = bb.getFloat(o + 16), qay = bb.getFloat(o + 20), qaz = bb.getFloat(o + 24), qaw = bb.getFloat(o + 28);
                            float ax = bb.getFloat(o + 32), ay = bb.getFloat(o + 36), az = bb.getFloat(o + 40);
                            float iAge = bb.getFloat(o + 44);
                            boolean iConn = (flags & (1 << (15 + j))) != 0;

                            qRaw9x4[j * 4 + 0] = qrx; qRaw9x4[j * 4 + 1] = qry; qRaw9x4[j * 4 + 2] = qrz; qRaw9x4[j * 4 + 3] = qrw;
                            aRaw9x3[j * 3 + 0] = ax;  aRaw9x3[j * 3 + 1] = ay;  aRaw9x3[j * 3 + 2] = az;

                            double cp = Math.cos(curPsi[j]);
                            double sp = Math.sin(curPsi[j]);
                            double awx = cp * ax + sp * az;
                            double awy = ay;
                            double awz = -sp * ax + cp * az;
                            aWorld[j * 3 + 0] = awx;
                            aWorld[j * 3 + 1] = awy;
                            aWorld[j * 3 + 2] = awz;

                            normQuatXyzwInto(qax, qay, qaz, qaw, qScratch);
                            float anx = qScratch[0], any = qScratch[1], anz = qScratch[2], anw = qScratch[3];
                            IkMath.INSTANCE.quatToMat3(anx, any, anz, anw, rAdj, j * 9);

                            boolean activeImu = !isSixTracker || (j != 1 && j != 7 && j != 8);
                            double ageVal = iConn ? (iAge >= 0f ? (double) iAge : 0.0) : 1e9;
                            ageMs9[j] = activeImu ? ageVal : 0.0;
                            if (activeImu && (!iConn || ageVal > 50.0)) {
                                anyActiveImuStale = true;
                            }

                            setImuTracker(imuSkel[j], anw, anx, any, anz,
                                (float) awx, (float) awy, (float) awz, iConn, iAge, nowNs);

                            normQuatXyzwInto(qrx, qry, qrz, qrw, qScratch);
                            setImuTracker(imuRaw[j], qScratch[3], qScratch[0], qScratch[1], qScratch[2],
                                ax, ay, az, iConn, iAge, nowNs);
                        }

                        if (isSixTracker) {
                            System.arraycopy(aWorld, 0, aWorld, 3, 3);
                            System.arraycopy(rAdj, 0, rAdj, 9, 9);
                            ageMs9[1] = ageMs9[0];
                            for (int slotAbs : new int[]{7, 8}) {
                                Arrays.fill(aWorld, slotAbs * 3, slotAbs * 3 + 3, 0.0);
                                Arrays.fill(rAdj, slotAbs * 9, slotAbs * 9 + 9, 0.0);
                                rAdj[slotAbs * 9 + 0] = 1.0;
                                rAdj[slotAbs * 9 + 4] = 1.0;
                                rAdj[slotAbs * 9 + 8] = 1.0;
                                ageMs9[slotAbs] = 0.0;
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
                        boolean wasStab = recenterGuard.isStabilizing();
                        HmdRecenterGuard.Event recEv = recenterGuard.update(headTracker, rawBodyList, nowNs);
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

                            strap.onYawReset(HmdRecenterGuard.RETURN_DEBOUNCE_S);
                            ah.onPlayspaceYawShift();
                            poseGuard.onYawOrRecenterReset();
                        } else if (recEv != HmdRecenterGuard.Event.NONE && !wasStab) {
                            strap.onYawReset(HmdRecenterGuard.RETURN_DEBOUNCE_S);
                            poseGuard.onYawOrRecenterReset();
                        } else if (recenterGuard.isStabilizing() && !wasStab) {
                            poseGuard.onYawOrRecenterReset();
                        }

                        // 2. OnlineTrackerPositionEstimator + AutoHeadingRecovery ingestion
                        if (!recenterGuard.isStabilizing()) {
                            double strapDt = (prevPreUpdateNs == 0L) ? 0.0 : (nowNs - prevPreUpdateNs) * 1e-9;
                            prevPreUpdateNs = nowNs;

                            long updatesBefore = strap.getNUpdates();
                            boolean ignored = (boolean) MH_STRAP_STEP_GUARDED.invokeExact(
                                strap, strapDt, aWorld, rAdj, pHmd3,
                                hnw, hnx, hny, hnz,
                                hmdAgeMs, ageMs9
                            );
                            long updatesDelta = strap.getNUpdates() - updatesBefore;

                            if (anyActiveImuStale && updatesDelta > 0) {
                                for (EventTracker et : eventTrackers) {
                                    if (tS >= et.row.startS && tS <= et.row.endS && "safety_wifi_dropout".equals(et.row.category)) {
                                        et.staleSvfUpdateIncrements += updatesDelta;
                                    }
                                }
                            }

                            ah.ingestPreHeadingFromSkeleton(skel, nowNs);
                        }

                        // 3. Synchronous 3.5 s worker cadence
                        AutoHeadingRecovery.HeadingSnapshot curAhSnap = ah.getLastSnapshot();
                        boolean ranInferThisFrame = false;
                        if (tS >= nextInferS) {
                            nextInferS = tS + 3.5;
                            curAhSnap = ah.runInferenceCycleOnce(0L, true);
                            ranInferThisFrame = true;
                        }

                        // 4. Skeleton transforms -> Downstream AutoHeading + HighDisturbanceTrackerFilter -> AnalyticalSmoothSpine
                        MH_SKEL_UPDATE_TRANSFORMS.invokeExact(skel);
                        ah.applyDownstreamWithDisturbanceFilter(skel, poseGuard, strap, nowNs, !recenterGuard.isStabilizing());
                        skel.updateBones();
                        skel.getHeadBone().updateWithConstraints(false);
                        spine.update(nowNs);
                        if (spine.isActive()) {
                            skel.getHeadBone().updateWithConstraints(false);
                        }

                        // 5. Pose Integrity check
                        double frameMaxStretchMm = 0.0;
                        int frameNans = 0;
                        for (int bIdx = 0; bIdx < checkedBones.length; bIdx++) {
                            Bone bone = checkedBones[bIdx];
                            Vector3 headP = bone.getPosition();
                            Vector3 tailP = bone.getTailPosition();
                            float hx = headP.getX(), hy = headP.getY(), hz = headP.getZ();
                            float tx = tailP.getX(), ty = tailP.getY(), tz = tailP.getZ();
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
                        if (skel.getLeftLowerLegBone().getLength() < 0.45f || skel.getRightLowerLegBone().getLength() < 0.45f) {
                            anomalies.add(new Anomaly("POSE_INTEGRITY", tS, tS, -1, skel.getLeftLowerLegBone().getLength(),
                                "Shin length collapse < 0.45 m"));
                        }
                        if (frameNans > 0 || frameMaxStretchMm > 0.01) {
                            anomalies.add(new Anomaly("POSE_INTEGRITY", tS, tS, -1, frameMaxStretchMm,
                                String.format("nans=%d, maxStretch=%.4f mm", frameNans, frameMaxStretchMm)));
                        }

                        // Slip triggers & GREEN tracking
                        for (int e = 0; e < TOTAL_EDGE_SLOTS; e++) {
                            if (!strap.isEdgeActive(e)) continue;
                            boolean isSlip = strap.isEdgeSuspectedSlip(e);
                            if (isSlip && !prevEdgeSlip[e]) {
                                SlipEventEntry se = new SlipEventEntry();
                                se.tS = tS;
                                se.edgeIdx = e;
                                se.edgeName = OnlineTrackerPositionEstimator.Companion.getALL_EDGES()[e].getName();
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
                        if (strap.getSvfValid() && !anyActiveImuStale && (strap.isAllGreen() || tS >= 0.5 * pre.durationS)) {
                            double[] aF = strap.getAF();
                            double[] kF = strap.getKF();
                            for (int e = 0; e < TOTAL_EDGE_SLOTS; e++) {
                                if (!strap.isEdgeActive(e)) continue;
                                OnlineTrackerPositionEstimator.EdgeDef ed = OnlineTrackerPositionEstimator.Companion.getALL_EDGES()[e];
                                int p = ed.getParent(), c = ed.getChild();
                                strap.copyEdgeU(e, tmpU6);
                                for (int row = 0; row < 3; row++) {
                                    double y = aF[c * 3 + row] - aF[p * 3 + row];
                                    int pRow = p * 9 + row * 3;
                                    int cRow = c * 9 + row * 3;
                                    double pred = (kF[pRow] * tmpU6[0] + kF[pRow + 1] * tmpU6[1] + kF[pRow + 2] * tmpU6[2])
                                        - (kF[cRow] * tmpU6[3] + kF[cRow + 1] * tmpU6[4] + kF[cRow + 2] * tmpU6[5]);
                                    double err = y - pred;
                                    closureR0[e] += y * y;
                                    closureR1[e] += err * err;
                                }
                            }
                            closureCount++;
                        }

                        double[] curApp = ah.getAppliedYawDegCopy();
                        double[] curTgt = curAhSnap.getTargetSafeDeg();
                        String curState = curAhSnap.getState();

                        for (int k : activeSlots) {
                            globalMaxAppliedYawDeg = Math.max(globalMaxAppliedYawDeg, Math.abs(curApp[k]));
                        }
                        if (!"PAUSED_POSTURE".equals(curState) && !"WARMING".equals(curState)
                            && curAhSnap.getUprightFrac() >= 0.45 && dtS > 0.0 && dtS < 0.25) {
                            segUprightWalkS += dtS;
                        }

                        boolean[] frameBurst = getPostSitBurst(ah);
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
                                    et.spike51MinOri0Deg = Math.min(et.spike51MinOri0Deg, curAhSnap.getOriObsDeg()[0]);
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
                            if ("E142".equals(et.row.eventId) && tS <= 75.0 && ah.isCalChLockedForTest$core()) {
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
                            et.calChYawAtEnd = ah.getCalChYawForTest$core();
                            if (!"E142".equals(et.row.eventId)) {
                                et.calChLockedByEnd = ah.isCalChLockedForTest$core();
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
                            writeLivePoseFrame(
                                dumpBb, dumpFrameBuf, dumpOut,
                                tS, fIdx, rc, dumpBones,
                                curApp, curTgt, curState,
                                spine, strap, curAhSnap, recenterGuard, curFloorGain
                            );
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
        } finally {
            if (dumpOut != null) {
                try {
                    dumpOut.flush();
                } finally {
                    dumpOut.close();
                }
            }
            skel.getIkHeadingManager().shutdown();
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
            m.put("mermaid_refined", info.mermaidRefined);
            m.put("walk_fwd_samples", info.walkFwdSamples);
            m.put("mount_mae_active_deg", Double.isNaN(info.mountMaeActiveDeg) ? null : round2(info.mountMaeActiveDeg));
            m.put("per_imu_mount_err_deg", info.perImuMountErrDeg != null ? roundArray(info.perImuMountErrDeg, 2) : null);
            m.put("skipped_parts", info.skippedParts);
            if (info.bow25Tested) {
                m.put("clean_mermaid_max_deg", round3(info.cleanMermaidMaxDeg));
                m.put("bow25_fixed_count", info.bow25FixedCount);
                m.put("bow25_mae_deg", Double.isNaN(info.bow25MaeDeg) ? null : round2(info.bow25MaeDeg));
            }
            automountJson.add(m);
        }

        List<Map<String, Object>> anomJson = new ArrayList<>(anomalies.size());
        for (Anomaly a : anomalies) {
            anomJson.add(a.toMap());
        }

        Map<String, Object> root = new LinkedHashMap<>();
        root.put("recording", recName);
        root.put("slimebin_path", slimebinPath.toAbsolutePath().toString());
        root.put("server_version", jarGitHash);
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
        root.put("resets", resetListJson);
        root.put("automount_windows", automountJson);
        root.put("events", eventResultsJson);
        root.put("anomalies", anomJson);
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
            info.mermaidRefined = out.getMermaidRefined();
            info.mermaidDeltaDeg = out.getMermaidDeltaDeg();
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
                double maxCleanM = 0.0;
                for (int k : new int[]{3, 4, 5, 6}) {
                    maxCleanM = Math.max(maxCleanM, Math.abs(out.getMermaidDeltaDeg()[k]));
                }
                info.cleanMermaidMaxDeg = maxCleanM;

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
                    if (Math.abs(outBow.getMermaidDeltaDeg()[k]) > 10.0) fixed++;
                    mae += Math.abs(IkMath.INSTANCE.wrapDeg((outBow.getPhiRad()[k] - out.getPhiRad()[k]) * RAD_TO_DEG));
                }
                info.bow25FixedCount = fixed;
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

        byte[] rec = new byte[RECORD_BYTES];
        ByteBuffer bb = ByteBuffer.wrap(rec).order(ByteOrder.LITTLE_ENDIAN);
        try (RandomAccessFile raf = new RandomAccessFile(slimebinPath.toFile(), "r")) {
            int lo = 0, hi = pre.nTotal;
            while (lo < hi) {
                int mid = (lo + hi) >>> 1;
                raf.seek(HEADER_BYTES + (long) mid * RECORD_BYTES);
                raf.readFully(rec, 0, 8);
                double ts = (bb.getLong(0) - pre.t0Ns) * 1e-9;
                if (ts < tLo) lo = mid + 1;
                else hi = mid;
            }
            double lastKept = -1e9;
            for (int f = lo; f < pre.nTotal; f++) {
                raf.seek(HEADER_BYTES + (long) f * RECORD_BYTES);
                raf.readFully(rec);
                double ts = (bb.getLong(0) - pre.t0Ns) * 1e-9;
                if (ts > tHi) break;
                int rc = bb.getInt(20);
                if (rc != rcPost) continue;
                if (ts - lastKept < 0.0195) continue;
                lastKept = ts;
                double[][] rr = new double[N_IMUS][9];
                double[][] ra = new double[N_IMUS][9];
                for (int j = 0; j < N_IMUS; j++) {
                    int o = 120 + j * 48;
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
            List<double[]> rmList = new ArrayList<>(m);
            for (int i = 0; i < m; i++) {
                double[] rm = mul3(mul3(transpose3(rRawSamples.get(i)[j]), yInv), rAdjSamples.get(i)[j]);
                rmList.add(rm);
            }
            rmGt[j] = ContinuousMountingCalibrator.Companion.meanRotationSo3(rmList);
        }
        return rmGt;
    }

    private static double[] evalMountYawErrDeg(double[] phiRad, Quaternion[] qRawStand, double[][] rmGt) {
        double[] errs = new double[N_IMUS];
        double[] rStand = new double[9];
        for (int k = 0; k < N_IMUS; k++) {
            Quaternion q = qRawStand[k];
            ContinuousMountingCalibrator.Companion.quatToMat3(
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
                        if (info.cleanMermaidMaxDeg > 0.05 || info.bow25FixedCount < 4 || info.bow25MaeDeg > 5.0) {
                            status = "FAIL";
                        }
                        detail = String.format("applied=%d/%d cleanMermaid=%.3f bow25=%d/4 mae=%.2fdeg walkFwd=%d",
                            info.appliedCount, info.totalConnected, info.cleanMermaidMaxDeg,
                            info.bow25FixedCount, info.bow25MaeDeg, info.walkFwdSamples);
                    } else {
                        detail = String.format("applied=%d/%d mountMAE=%s standLocked=%s mermaid=%s walkFwd=%d skipped=%s",
                            info.appliedCount, info.totalConnected,
                            Double.isNaN(info.mountMaeActiveDeg) ? "n/a" : String.format("%.2fdeg", info.mountMaeActiveDeg),
                            info.standLocked, info.mermaidRefined, info.walkFwdSamples, info.skippedParts);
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

    private static void setTrackerPose(
        Tracker t, float px, float py, float pz,
        float qw, float qx, float qy, float qz,
        boolean connected, float ageMs, long nowNs
    ) throws Throwable {
        t.setStatus(connected ? TrackerStatus.OK : TrackerStatus.DISCONNECTED);
        MH_TRACKER_SET_POS.invokeExact(t, px, py, pz);
        MH_TRACKER_SET_ROT.invokeExact(t, qw, qx, qy, qz);
        long tick = connected
            ? (ageMs >= 0f ? nowNs - Math.round(ageMs * 1_000_000.0) : 0L)
            : Math.max(1L, nowNs - 1_000_000_000L);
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
        long tick = connected
            ? ((ageMs >= 0f) ? (nowNs - Math.round(ageMs * 1_000_000.0)) : 0L)
            : Math.max(1L, nowNs - 1_000_000_000L);
        VH_TRACKER_LAST_TICK.setVolatile(t, tick);
    }

    private static boolean[] getPostSitBurst(AutoHeadingRecovery ah) {
        boolean[] out = new boolean[N_IMUS];
        if (FLD_AH_LIVE_CONTROL == null || FLD_CTRL_POST_SIT_BURST == null) return out;
        try {
            Object ctrl = FLD_AH_LIVE_CONTROL.get(ah);
            if (ctrl != null) {
                boolean[] b = (boolean[]) FLD_CTRL_POST_SIT_BURST.get(ctrl);
                if (b != null) System.arraycopy(b, 0, out, 0, Math.min(N_IMUS, b.length));
            }
        } catch (IllegalAccessException ignored) {
        }
        return out;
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
            case "RESET" -> 4;
            default -> -1;
        };
    }

    private static void writeLivePoseFrame(
        ByteBuffer bb,
        byte[] buf,
        BufferedOutputStream out,
        double tS,
        int frameIdx,
        int rc,
        Bone[] bones,
        double[] curApp,
        double[] curTgt,
        String curState,
        AnalyticalSmoothSpine spine,
        OnlineTrackerPositionEstimator strap,
        AutoHeadingRecovery.HeadingSnapshot ahSnap,
        HmdRecenterGuard recenterGuard,
        float curFloorGain
    ) throws IOException {
        bb.putDouble(0, tS);
        bb.putInt(8, frameIdx);
        bb.putInt(12, rc);
        int off = 16;
        for (int b = 0; b < N_DUMP_BONES; b++) {
            Bone bone = bones[b];
            Vector3 hp = bone.getPosition();
            Vector3 tp = bone.getTailPosition();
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
            bb.putFloat(off + 0, hp.getX());
            bb.putFloat(off + 4, hp.getY());
            bb.putFloat(off + 8, hp.getZ());
            bb.putFloat(off + 12, tp.getX());
            bb.putFloat(off + 16, tp.getY());
            bb.putFloat(off + 20, tp.getZ());
            bb.putFloat(off + 24, (float) qx);
            bb.putFloat(off + 28, (float) qy);
            bb.putFloat(off + 32, (float) qz);
            bb.putFloat(off + 36, (float) qw);
            off += 40;
        }
        for (int j = 0; j < N_IMUS; j++) {
            bb.putFloat(736 + j * 4, (float) curApp[j]);
            bb.putFloat(772 + j * 4, (float) curTgt[j]);
        }
        bb.putInt(808, encodeAhState(curState));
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
        bb.putInt(812, lFlags);
        bb.putFloat(816, curFloorGain);
        bb.putInt(820, strap.nGreenEdges());
        out.write(buf, 0, DUMP_RECORD_BYTES);
    }

    private static List<Double> roundArray(double[] arr, int decimals) {
        double scale = Math.pow(10.0, decimals);
        List<Double> out = new ArrayList<>(arr.length);
        for (double v : arr) {
            out.add(Double.isFinite(v) ? Math.round(v * scale) / scale : 0.0);
        }
        return out;
    }
}
