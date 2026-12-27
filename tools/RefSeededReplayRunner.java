import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import dev.slimevr.config.LegTweaksConfig;
import dev.slimevr.desktop.BuildConfigKt;
import dev.slimevr.tracking.processor.Bone;
import dev.slimevr.tracking.processor.HumanPoseManager;
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets;
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles;
import dev.slimevr.tracking.processor.ik.AnalyticalSmoothSpine;
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator;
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
import dev.slimevr.tracking.processor.ik.PostureAndStandingState;
import dev.slimevr.tracking.processor.ik.SeatedLyingDriftEstimator;
import dev.slimevr.tracking.processor.ik.SessionShiftDetector;
import dev.slimevr.tracking.processor.ik.SharedRawPoseRing;
import dev.slimevr.tracking.processor.ik.TrackerAccelPolarityMonitor;
import dev.slimevr.tracking.processor.ik.YawGaugeLedger;
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton;
import dev.slimevr.tracking.trackers.Tracker;
import dev.slimevr.tracking.trackers.TrackerPosition;
import dev.slimevr.tracking.trackers.TrackerStatus;
import dev.slimevr.tracking.trackers.udp.MagnetometerStatus;
import dev.slimevr.tracking.trackers.udp.TrackerDataType;
import io.github.axisangles.ktmath.Quaternion;
import io.github.axisangles.ktmath.Vector3;

import java.io.BufferedOutputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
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
import java.security.CodeSource;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Reference-Seeded Production SlimeVR Replay Runner (zero Gradle build required).
 *
 * Jumps directly to {@code f_start} in a {@code .slimebin}, seeds the production
 * {@link OnlineTrackerPositionEstimator}, {@link OnlineMountingEstimator},
 * {@link HeadingActuator}, and {@link SeatedLyingDriftEstimator} from the exact
 * offline Reference state extracted at {@code f_start}, steps the real production
 * {@link HumanSkeleton} + {@link IkHeadingManager} stack forward to {@code f_end},
 * and dumps {@code SLIMELV2} (1288 B/frame).
 *
 * Pure ASCII.
 */
public final class RefSeededReplayRunner {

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
    private static final int HR_FLAG_PAUSE_TRACKING = 1 << 25;
    private static final double RAD_TO_DEG = 180.0 / Math.PI;

    private static final String[] IMU_NAMES = {
        "HIP", "WAIST", "CHEST",
        "LEFT_UPPER_LEG", "RIGHT_UPPER_LEG",
        "LEFT_LOWER_LEG", "RIGHT_LOWER_LEG",
        "LEFT_UPPER_ARM", "RIGHT_UPPER_ARM"
    };

    private static final MethodHandle MH_TRACKER_SET_POS;
    private static final MethodHandle MH_TRACKER_SET_ROT;
    private static final MethodHandle MH_TRACKER_SET_ACC;
    private static final VarHandle VH_TRACKER_LAST_TICK;
    private static final VarHandle VH_TRACKER_LAST_ACCEL_TICK;
    private static final VarHandle VH_TRACKER_LAST_ACCEL_WALL_TICK;
    private static final MethodHandle MH_SKEL_UPDATE_TRANSFORMS;
    private static final MethodHandle MH_SKEL_UPDATE_COMPUTED_TRACKERS;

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

    private static Field getField(Class<?> cls, String name) throws NoSuchFieldException {
        Field f = cls.getDeclaredField(name);
        f.setAccessible(true);
        return f;
    }

    private static double parseDoubleProp(String key, double defaultVal) {
        String raw = System.getProperty(key);
        if (raw == null || raw.isEmpty()) return defaultVal;
        try {
            double v = Double.parseDouble(raw.trim());
            return Double.isFinite(v) ? v : defaultVal;
        } catch (NumberFormatException ignored) {
            return defaultVal;
        }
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

    private static double round3(double v) {
        return Double.isFinite(v) ? Math.round(v * 1000.0) / 1000.0 : 0.0;
    }

    private static double round4(double v) {
        return Double.isFinite(v) ? Math.round(v * 10000.0) / 10000.0 : 0.0;
    }

    private static double[] readDoubleArray(JsonNode node, int len, double fallback) {
        double[] out = new double[len];
        Arrays.fill(out, fallback);
        if (node != null && node.isArray()) {
            for (int i = 0; i < Math.min(len, node.size()); i++) {
                double v = node.get(i).asDouble(fallback);
                out[i] = Double.isFinite(v) ? v : fallback;
            }
        }
        return out;
    }

    private static Map<Integer, double[]> readPsiByRcMap(JsonNode node) {
        Map<Integer, double[]> map = new HashMap<>();
        if (node != null && node.isObject()) {
            Iterator<String> it = node.fieldNames();
            while (it.hasNext()) {
                String k = it.next();
                try {
                    int rcKey = Integer.parseInt(k.trim());
                    map.put(rcKey, readDoubleArray(node.get(k), N_IMUS, 0.0));
                } catch (NumberFormatException ignored) {
                    // ignore non-integer keys
                }
            }
        }
        return map;
    }

    private static void quatToMat3Norm(float qx, float qy, float qz, float qw, double[] out) {
        double n2 = (double) qx * qx + (double) qy * qy + (double) qz * qz + (double) qw * qw;
        double inv = (n2 > 1e-12 && Double.isFinite(n2)) ? 1.0 / Math.sqrt(n2) : 1.0;
        double x = qx * inv, y = qy * inv, z = qz * inv, w = qw * inv;
        double xx = x * x, yy = y * y, zz = z * z;
        double xy = x * y, xz = x * z, yz = y * z;
        double xw = x * w, yw = y * w, zw = z * w;
        out[0] = 1.0 - 2.0 * (yy + zz); out[1] = 2.0 * (xy - zw);       out[2] = 2.0 * (xz + yw);
        out[3] = 2.0 * (xy + zw);       out[4] = 1.0 - 2.0 * (xx + zz); out[5] = 2.0 * (yz - xw);
        out[6] = 2.0 * (xz - yw);       out[7] = 2.0 * (yz + xw);       out[8] = 1.0 - 2.0 * (xx + yy);
    }

    private static void finalizeSegPsi(
        Map<Integer, double[]> segPsi,
        Map<Integer, boolean[]> segPsiValid,
        int rc,
        double[] cNum,
        double[] sNum,
        int cnt
    ) {
        double[] psi = new double[N_IMUS];
        boolean[] valid = new boolean[N_IMUS];
        if (cnt >= 10) {
            for (int j = 0; j < N_IMUS; j++) {
                if (cNum[j] != 0.0 || sNum[j] != 0.0) {
                    double v = Math.atan2(sNum[j], cNum[j]);
                    if (Double.isFinite(v)) {
                        psi[j] = v;
                        valid[j] = true;
                    }
                }
            }
        }
        segPsi.put(rc, psi);
        segPsiValid.put(rc, valid);
    }

    private static double[] resolvePostResetPsi(
        int rc,
        Map<Integer, double[]> binSegPsi,
        Map<Integer, boolean[]> binSegPsiValid,
        Map<Integer, double[]> seedPsiByRc
    ) {
        double[] out = new double[N_IMUS];
        double[] binPsi = binSegPsi.get(rc);
        boolean[] binValid = binSegPsiValid.get(rc);
        double[] seedPsi = seedPsiByRc.get(rc);
        for (int j = 0; j < N_IMUS; j++) {
            if (binPsi != null && binValid != null && binValid[j] && Double.isFinite(binPsi[j])) {
                out[j] = binPsi[j];
            } else if (seedPsi != null && Double.isFinite(seedPsi[j])) {
                out[j] = seedPsi[j];
            } else {
                out[j] = 0.0;
            }
        }
        return out;
    }

    private static Map<Integer, List<String>> loadResetEventLists(Path slimebinPath, ObjectMapper mapper) throws IOException {
        String fn = slimebinPath.getFileName().toString();
        String stem = fn.endsWith(".slimebin") ? fn.substring(0, fn.length() - 9) : fn;
        Path resetsPath = slimebinPath.resolveSibling(stem + "_resets.jsonl");
        if (!Files.exists(resetsPath)) return null;
        Map<Integer, List<String>> map = new HashMap<>();
        for (String line : Files.readAllLines(resetsPath, StandardCharsets.UTF_8)) {
            String t = line.trim();
            if (t.isEmpty()) continue;
            JsonNode n = mapper.readTree(t);
            if (n.has("resetCounter") && n.get("resetCounter").isIntegralNumber()) {
                int rcKey = n.get("resetCounter").asInt();
                String typeVal = (n.has("type") && !n.get("type").isNull()) ? n.get("type").asText() : null;
                map.computeIfAbsent(rcKey, k -> new ArrayList<>()).add(typeVal);
            }
        }
        return map;
    }

    private static boolean isSingleYawEvent(Map<Integer, List<String>> resetEventLists, int rc) {
        if (resetEventLists == null) return false;
        List<String> evs = resetEventLists.get(rc);
        return evs != null && evs.size() == 1 && "yaw".equals(evs.get(0));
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
        double dqx = curRw * (-prevRx) + curRx * prevRw + curRy * (-prevRz) - curRz * (-prevRy);
        double dqy = curRw * (-prevRy) - curRx * (-prevRz) + curRy * prevRw + curRz * (-prevRx);
        double dqz = curRw * (-prevRz) + curRx * (-prevRy) - curRy * (-prevRx) + curRz * prevRw;
        double dqw = curRw * prevRw - curRx * (-prevRx) - curRy * (-prevRy) - curRz * (-prevRz);

        double cp = Math.cos(psiPrevRad);
        double sp = Math.sin(psiPrevRad);
        double ex = cp * dqx + sp * dqz;
        double ey = dqy;
        double ez = -sp * dqx + cp * dqz;
        double ew = dqw;

        double qex = ew * prevAx + ex * prevAw + ey * prevAz - ez * prevAy;
        double qey = ew * prevAy - ex * prevAz + ey * prevAw + ez * prevAx;
        double qez = ew * prevAz + ex * prevAy - ey * prevAx + ez * prevAw;
        double qew = ew * prevAw - ex * prevAx - ey * prevAy - ez * prevAz;

        double ly = qew * (-curAy) - qex * (-curAz) + qey * curAw + qez * (-curAx);
        double lw = qew * curAw - qex * (-curAx) - qey * (-curAy) - qez * (-curAz);
        if (ly * ly + lw * lw < 1e-12) return 0.0;
        if (lw < 0.0) {
            ly = -ly;
            lw = -lw;
        }
        return wrapRad(2.0 * Math.atan2(ly, lw));
    }

    private static Map<Integer, String> loadResetTypes(Path slimebinPath, ObjectMapper mapper) throws IOException {
        Map<Integer, String> map = new HashMap<>();
        String fn = slimebinPath.getFileName().toString();
        String stem = fn.endsWith(".slimebin") ? fn.substring(0, fn.length() - 9) : fn;
        Path resetsPath = slimebinPath.resolveSibling(stem + "_resets.jsonl");
        if (!Files.exists(resetsPath)) return map;
        for (String line : Files.readAllLines(resetsPath, StandardCharsets.UTF_8)) {
            String t = line.trim();
            if (t.isEmpty()) continue;
            JsonNode n = mapper.readTree(t);
            if (n.has("resetCounter")) {
                map.put(n.get("resetCounter").asInt(), n.path("type").asText("yaw"));
            }
        }
        return map;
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

    private static Map<SkeletonConfigOffsets, Float> buildOffsetsMap(JsonNode metaNode, JsonNode seedNode) {
        Map<SkeletonConfigOffsets, Float> map = new LinkedHashMap<>();
        JsonNode metaBo = (metaNode != null) ? metaNode.get("boneOffsets") : null;
        JsonNode seedBo = (seedNode != null && seedNode.has("bone_offsets") && seedNode.get("bone_offsets").isObject())
            ? seedNode.get("bone_offsets")
            : null;
        for (SkeletonConfigOffsets off : SkeletonConfigOffsets.values) {
            float val = off.defaultValue;
            if (metaBo != null && metaBo.has(off.configKey)) {
                double mv = metaBo.get(off.configKey).asDouble(off.defaultValue);
                if (Double.isFinite(mv)) {
                    val = (float) mv;
                }
            }
            if (seedBo != null && seedBo.has(off.configKey)) {
                double sv = seedBo.get(off.configKey).asDouble(Double.NaN);
                if (Double.isFinite(sv)) {
                    val = (float) sv;
                }
            }
            map.put(off, val);
        }
        return map;
    }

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

    private static void normQuatXyzwInto(float x, float y, float z, float w, float[] out) {
        double n2 = (double) x * x + (double) y * y + (double) z * z + (double) w * w;
        if (n2 <= 1e-12 || !Double.isFinite(n2)) {
            out[0] = 0f; out[1] = 0f; out[2] = 0f; out[3] = 1f;
            return;
        }
        float inv = (float) (1.0 / Math.sqrt(n2));
        out[0] = x * inv; out[1] = y * inv; out[2] = z * inv; out[3] = w * inv;
    }

    private static void mulQuatXyzw3Into(
        double[] qL, float rx, float ry, float rz, float rw, double[] qR, float[] out
    ) {
        double lx = qL[0], ly = qL[1], lz = qL[2], lw = qL[3];
        double tx = lw * rx + lx * rw + ly * rz - lz * ry;
        double ty = lw * ry - lx * rz + ly * rw + lz * rx;
        double tz = lw * rz + lx * ry - ly * rx + lz * rw;
        double tw = lw * rw - lx * rx - ly * ry - lz * rz;

        double rrx = qR[0], rry = qR[1], rrz = qR[2], rrw = qR[3];
        double px = tw * rrx + tx * rrw + ty * rrz - tz * rry;
        double py = tw * rry - tx * rrz + ty * rrw + tz * rrx;
        double pz = tw * rrz + tx * rry - ty * rrx + tz * rrw;
        double pw = tw * rrw - tx * rrx - ty * rry - tz * rrz;

        double n2 = px * px + py * py + pz * pz + pw * pw;
        if (n2 <= 1e-12 || !Double.isFinite(n2)) {
            out[0] = 0f; out[1] = 0f; out[2] = 0f; out[3] = 1f;
            return;
        }
        double inv = 1.0 / Math.sqrt(n2);
        out[0] = (float) (px * inv);
        out[1] = (float) (py * inv);
        out[2] = (float) (pz * inv);
        out[3] = (float) (pw * inv);
    }

    private static void mulQuatXyzwD(double[] a, double[] b, double[] out) {
        double ax = a[0], ay = a[1], az = a[2], aw = a[3];
        double bx = b[0], by = b[1], bz = b[2], bw = b[3];
        out[0] = aw * bx + ax * bw + ay * bz - az * by;
        out[1] = aw * by - ax * bz + ay * bw + az * bx;
        out[2] = aw * bz + ax * by - ay * bx + az * bw;
        out[3] = aw * bw - ax * bx - ay * by - az * bz;
    }

    private static boolean normQuatXyzwD(double x, double y, double z, double w, double[] out) {
        double n2 = x * x + y * y + z * z + w * w;
        if (!Double.isFinite(n2) || n2 <= 1e-10) {
            out[0] = 0.0; out[1] = 0.0; out[2] = 0.0; out[3] = 1.0;
            return false;
        }
        double inv = 1.0 / Math.sqrt(n2);
        out[0] = x * inv; out[1] = y * inv; out[2] = z * inv; out[3] = w * inv;
        return true;
    }

    private static double[][] readQuatArrayXyzw(JsonNode node, int nSlots, boolean[] validOut) {
        double[][] out = new double[nSlots][4];
        for (int j = 0; j < nSlots; j++) {
            out[j][3] = 1.0;
            if (validOut != null) validOut[j] = false;
            if (node != null && node.isArray() && j < node.size() && node.get(j).isArray() && node.get(j).size() >= 4) {
                JsonNode qn = node.get(j);
                double x = qn.get(0).asDouble(Double.NaN);
                double y = qn.get(1).asDouble(Double.NaN);
                double z = qn.get(2).asDouble(Double.NaN);
                double w = qn.get(3).asDouble(Double.NaN);
                double n2 = x * x + y * y + z * z + w * w;
                if (n2 > 1e-10 && Double.isFinite(n2)) {
                    double inv = 1.0 / Math.sqrt(n2);
                    out[j][0] = x * inv;
                    out[j][1] = y * inv;
                    out[j][2] = z * inv;
                    out[j][3] = w * inv;
                    if (validOut != null) validOut[j] = true;
                }
            }
        }
        return out;
    }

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

    static void seedOnlineFromReference(
        HumanSkeleton skel,
        OnlineTrackerPositionEstimator strap,
        OnlineMountingEstimator onlineMounting,
        HeadingActuator ah,
        BackgroundReferenceEstimator bgRef,
        AnalyticalSmoothSpine spine,
        boolean isSixTracker,
        double[] yawDriftDeg,
        double[][] uHatRef9x6,
        double[] uMinEig9,
        double[] uChVec3,
        double[] mRefDeg9,
        double standHmdY,
        boolean isUprightStart,
        double spineWSm,
        double spineFloorGain
    ) throws Exception {
        // 1. OnlineTrackerPositionEstimator: nominal priors + warmStart + converged locked-GREEN Gram/RHS
        strap.setNominalPriorsFromSkeleton(skel);
        if (isSixTracker) {
            strap.setActiveTopology(false, false, false);
        }

        // Ref u_hat_ref & u_ch_vec live in post-mount R_post = R_pre * Ry(-m); OTPE runs in pre-mount R_pre.
        // Physical endpoint identity R_pre * u_seed == R_post * u_ref requires u_seed = Ry(-m) * u_ref.
        seedStrapsFromPostMountReference(strap, uHatRef9x6, uMinEig9, uChVec3, mRefDeg9);

        // 2. OnlineMountingEstimator: slots 0..6 in deg (same sign & units as m_ref_deg)
        List<Double> mList7 = new ArrayList<>(N_MOUNT_SLOTS);
        for (int k = 0; k < N_MOUNT_SLOTS; k++) {
            mList7.add(finiteOrZero(mRefDeg9, k));
        }
        onlineMounting.loadSavedOffsetsDeg(mList7);

        // 3. HeadingActuator: exact appliedYawDeg & targetYawDeg = yaw_drift_deg(f_start),
        //    calLocked=true (0.0 baseline post-reset), elapsed past cal window.
        ah.clearBackgroundDelta();
        ah.setCalibratedMountingMode(true);
        onlineMounting.setCalibratedMountingMode(true);
        if (bgRef != null) {
            bgRef.setCalibratedMountingMode(true);
            int calArmMask = 0;
            if (!isSixTracker) {
                if (skel.getLeftUpperArmTracker() != null) calArmMask |= 1;
                if (skel.getRightUpperArmTracker() != null) calArmMask |= 2;
            }
            bgRef.setCalibratedArmContext(calArmMask, null);
        }
        ah.seedRefEqualizeState(yawDriftDeg, isUprightStart, HeadingActuator.CAL_WINDOW_MAX_S + 10.0);
        ah.refreshSnapshot();

        // 4. AnalyticalSmoothSpine & PostureAndStandingState: seed standing HMD height + steady-state 1st-order EMA state at t_0
        //    so Frame 0 starts warm without cold-start lag or crouched standingHmdY corruption.
        if (Double.isFinite(standHmdY) && standHmdY > 0.25) {
            PostureAndStandingState ps = skel.getIkHeadingManager().getPostureState();
            getField(PostureAndStandingState.class, "yStandM").setDouble(ps, standHmdY);
            getField(PostureAndStandingState.class, "yStandSamples").setInt(ps, 100);
        }
        if (Double.isFinite(spineWSm)) {
            double clampedW = Math.max(0.0, Math.min(1.0, spineWSm));
            getField(AnalyticalSmoothSpine.class, "wSm").setDouble(spine, clampedW);
        }
        if (Double.isFinite(spineFloorGain)) {
            float clampedG = (float) Math.max(0.25, Math.min(1.0, spineFloorGain));
            getField(AnalyticalSmoothSpine.class, "floorTransitionGain").setFloat(spine, clampedG);
        }
    }

    public static void main(String[] args) throws Throwable {
        Path slimebinPath = null;
        Path seedJsonPath = null;
        Path dumpPosePath = null;
        boolean legTweaksEnabled = true;
        boolean sharkOff = false;
        boolean ignoreYawResets = false;
        List<int[]> autoMountWindows = new ArrayList<>();

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--slimebin" -> slimebinPath = Paths.get(args[++i]);
                case "--seed-json" -> seedJsonPath = Paths.get(args[++i]);
                case "--dump-live-pose" -> dumpPosePath = Paths.get(args[++i]);
                case "--no-leg-tweaks" -> legTweaksEnabled = false;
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
                default -> throw new IllegalArgumentException("Unknown argument: " + args[i]);
            }
        }
        if (slimebinPath == null || seedJsonPath == null || dumpPosePath == null) {
            throw new IllegalArgumentException(
                "Usage: RefSeededReplayRunner --slimebin <path> --seed-json <path> --dump-live-pose <path> [--no-leg-tweaks] [--shark-off] [--ignore-yaw-resets] [--auto-mount-window startFrame endFrameExclusive]"
            );
        }

        ObjectMapper mapper = new ObjectMapper();
        JsonNode seedNode = mapper.readTree(seedJsonPath.toFile());
        int fStart = seedNode.get("f_start").asInt();
        int fEnd = seedNode.get("f_end").asInt();
        int layout = seedNode.path("layout").asInt(9);
        boolean isSixTracker = (layout == 6);
        double standHmdY = seedNode.path("stand_hmd_y").asDouble(1.70);
        boolean isUprightStart = seedNode.path("is_upright_start").asBoolean(true);
        double spineWSm = seedNode.path("spine_w_sm").asDouble(0.0);
        double spineFloorGain = seedNode.path("spine_floor_gain").asDouble(1.0);
        boolean useRawMountOverride = seedNode.path("use_raw_mount_override").asBoolean(false);
        int rawMountOverrideRc = seedNode.path("raw_mount_override_rc").asInt(seedNode.path("rc_start").asInt(-1));
        boolean[] rawMountLeftValid = new boolean[N_IMUS];
        boolean[] rawMountRightValid = new boolean[N_IMUS];
        double[][] rawMountLeftXyzw = readQuatArrayXyzw(seedNode.get("raw_mount_left_xyzw"), N_IMUS, rawMountLeftValid);
        double[][] rawMountRightXyzw = readQuatArrayXyzw(seedNode.get("raw_mount_right_xyzw"), N_IMUS, rawMountRightValid);

        double[] yawDriftDeg = readDoubleArray(seedNode.get("yaw_drift_deg"), N_IMUS, 0.0);
        double[] uMinEig9 = readDoubleArray(seedNode.get("u_min_eig"), TOTAL_EDGE_SLOTS, 60.0);
        double[] uChVec3 = readDoubleArray(seedNode.get("u_ch_vec"), 3, 0.0);
        double[] mRefDeg9 = readDoubleArray(seedNode.get("m_ref_deg"), N_IMUS, 0.0);
        double[] curPsi = readDoubleArray(seedNode.get("psi_seg_rad"), N_IMUS, 0.0);
        double[] curCosPsi = new double[N_IMUS];
        double[] curSinPsi = new double[N_IMUS];
        for (int j = 0; j < N_IMUS; j++) {
            curCosPsi[j] = Math.cos(curPsi[j]);
            curSinPsi[j] = Math.sin(curPsi[j]);
        }
        Map<Integer, double[]> seedPsiByRc = readPsiByRcMap(seedNode.get("psi_seg_rad_by_rc"));
        double[][] uHatRef9x6 = new double[TOTAL_EDGE_SLOTS][6];
        JsonNode uHatNode = seedNode.get("u_hat_ref");
        for (int e = 0; e < TOTAL_EDGE_SLOTS; e++) {
            uHatRef9x6[e] = readDoubleArray(uHatNode != null ? uHatNode.get(e) : null, 6, 0.0);
        }

        // Load companion .meta.json and _resets.jsonl
        String fn = slimebinPath.getFileName().toString();
        String stem = fn.endsWith(".slimebin") ? fn.substring(0, fn.length() - 9) : fn;
        Path metaPath = slimebinPath.resolveSibling(stem + ".meta.json");
        JsonNode metaNode = Files.exists(metaPath) ? mapper.readTree(metaPath.toFile()) : null;
        Map<Integer, String> resetTypes = loadResetTypes(slimebinPath, mapper);
        Map<Integer, List<String>> resetEventLists = loadResetEventLists(slimebinPath, mapper);

        // Read t0Ns from frame 0 and prescan [fStart, fLast] for:
        //  1. real VR controller presence (mirrors EtalonReplayRunner instead of trusting meta.json connected:false)
        //  2. per-rc world-heading gauge segPsi for any post-start rc segments (mirrors EtalonReplayRunner so
        //     mid-clip resets update curPsi to the true post-reset hardware heading gauge).
        final RecordLayout hrLayout = RecordLayout.readFromFile(slimebinPath);
        final int recBytes = hrLayout.recordBytes;
        long fileLen = Files.size(slimebinPath);
        int nTotal = (int) ((fileLen - HEADER_BYTES) / recBytes);
        if (fStart < 0 || fStart >= nTotal) {
            throw new IllegalArgumentException("f_start=" + fStart + " out of bounds [0, " + nTotal + ")");
        }
        int fLast = Math.min(nTotal - 1, Math.max(fStart, fEnd));
        long t0Ns;
        boolean anyLHandConn = false;
        boolean anyRHandConn = false;
        Map<Integer, double[]> binSegPsi = new HashMap<>();
        Map<Integer, boolean[]> binSegPsiValid = new HashMap<>();
        try (RandomAccessFile raf = new RandomAccessFile(slimebinPath.toFile(), "r")) {
            raf.seek(HEADER_BYTES);
            byte[] b8 = new byte[8];
            raf.readFully(b8);
            t0Ns = ByteBuffer.wrap(b8).order(ByteOrder.LITTLE_ENDIAN).getLong(0);

            final int scanChunkFrames = 4096;
            final int psiLag = 3;
            final int psiLagBuf = psiLag + 1;
            int lHandPosOff = hrLayout.nativeOff(1);
            int rHandPosOff = hrLayout.nativeOff(2);
            byte[] scanBuf = new byte[scanChunkFrames * recBytes];
            double[][][] rRawLag = new double[psiLagBuf][N_IMUS][9];
            double[][][] rAdjLag = new double[psiLagBuf][N_IMUS][9];
            double[] psiCNum = new double[N_IMUS];
            double[] psiSNum = new double[N_IMUS];
            int scanSegFrameCnt = 0;
            int scanStartRc = Integer.MIN_VALUE;
            int scanCurRc = Integer.MIN_VALUE;
            boolean scanFirstFrame = true;

            raf.seek(HEADER_BYTES + (long) fStart * recBytes);
            ImuPacketHistory packets = new ImuPacketHistory(hrLayout);
            int rem = (fLast - fStart) + 1;
            while (rem > 0) {
                int batch = Math.min(scanChunkFrames, rem);
                int toRead = batch * recBytes;
                raf.readFully(scanBuf, 0, toRead);
                ByteBuffer sbb = ByteBuffer.wrap(scanBuf, 0, toRead).order(ByteOrder.LITTLE_ENDIAN);
                for (int b = 0; b < batch; b++) {
                    int base = b * recBytes;
                    packets.accept(sbb, base);
                    int fl = sbb.getInt(base + 16);
                    if (!anyLHandConn && (fl & (1 << 13)) != 0) {
                        float lx = sbb.getFloat(base + lHandPosOff);
                        float ly = sbb.getFloat(base + lHandPosOff + 4);
                        float lz = sbb.getFloat(base + lHandPosOff + 8);
                        if (Float.isFinite(lx) && Float.isFinite(ly) && Float.isFinite(lz)
                            && (lx * lx + ly * ly + lz * lz) > 1e-8f) {
                            anyLHandConn = true;
                        }
                    }
                    if (!anyRHandConn && (fl & (1 << 14)) != 0) {
                        float rx = sbb.getFloat(base + rHandPosOff);
                        float ry = sbb.getFloat(base + rHandPosOff + 4);
                        float rz = sbb.getFloat(base + rHandPosOff + 8);
                        if (Float.isFinite(rx) && Float.isFinite(ry) && Float.isFinite(rz)
                            && (rx * rx + ry * ry + rz * rz) > 1e-8f) {
                            anyRHandConn = true;
                        }
                    }

                    int scanRc = sbb.getInt(base + 20);
                    if (scanFirstFrame) {
                        scanStartRc = scanRc;
                        scanCurRc = scanRc;
                        scanFirstFrame = false;
                    } else if (scanRc != scanCurRc) {
                        if (scanCurRc != scanStartRc) {
                            finalizeSegPsi(binSegPsi, binSegPsiValid, scanCurRc, psiCNum, psiSNum, scanSegFrameCnt);
                        }
                        Arrays.fill(psiCNum, 0.0);
                        Arrays.fill(psiSNum, 0.0);
                        scanSegFrameCnt = 0;
                        scanCurRc = scanRc;
                    }

                    if (scanRc != scanStartRc) {
                        int slotCur = scanSegFrameCnt % psiLagBuf;
                        boolean needLagMat = (scanSegFrameCnt % psiLag) == 0;
                        if (needLagMat) {
                            for (int j = 0; j < N_IMUS; j++) {
                                int o = base + hrLayout.imuOff(j);
                                quatToMat3Norm(
                                    sbb.getFloat(o + 0), sbb.getFloat(o + 4), sbb.getFloat(o + 8), sbb.getFloat(o + 12),
                                    rRawLag[slotCur][j]
                                );
                                quatToMat3Norm(
                                    sbb.getFloat(o + 16), sbb.getFloat(o + 20), sbb.getFloat(o + 24), sbb.getFloat(o + 28),
                                    rAdjLag[slotCur][j]
                                );
                                if (scanSegFrameCnt >= psiLag) {
                                    int slotPrev = (scanSegFrameCnt - psiLag) % psiLagBuf;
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
                                    psiCNum[j] += wrx * wax + wrz * waz;
                                    psiSNum[j] += wrz * wax - wrx * waz;
                                }
                            }
                        }
                        scanSegFrameCnt++;
                    }
                }
                rem -= batch;
            }
            if (!scanFirstFrame && scanCurRc != scanStartRc) {
                finalizeSegPsi(binSegPsi, binSegPsiValid, scanCurRc, psiCNum, psiSNum, scanSegFrameCnt);
            }
        }

        // Build HumanSkeleton + Trackers with exact production hand-tracker parity:
        //  - Only attach lHandTracker/rHandTracker to skeleton when assigned in .meta.json
        //    (so unassigned controllers never perturb TinyOri 0..6 or arm mode).
        //  - When unassigned (!meta*HandConn) yet present in .slimebin frames (any*HandConn), still
        //    instantiate & update the SteamVR controller tracker and expose it via HighRateRecorder
        //    fallbackTrackersOverride so BackgroundReferenceEstimator consumes live controllers.
        Map<SkeletonConfigOffsets, Float> offsetsMap = buildOffsetsMap(metaNode, seedNode);
        boolean hasNativeMeta = metaNode != null && metaNode.has("nativeDevices") && metaNode.get("nativeDevices").isArray();
        boolean headDiscInMeta = hasNativeMeta && !isHandConnectedInMeta(metaNode, "HEAD", 0);
        boolean metaLHandConn = hasNativeMeta
            ? (isHandConnectedInMeta(metaNode, "LEFT_HAND", 1) || (headDiscInMeta && anyLHandConn))
            : anyLHandConn;
        boolean metaRHandConn = hasNativeMeta
            ? (isHandConnectedInMeta(metaNode, "RIGHT_HAND", 2) || (headDiscInMeta && anyRHandConn))
            : anyRHandConn;

        Tracker headTracker = makeTracker(0, "HEAD", TrackerPosition.HEAD, true, false, true);
        Tracker lHandTracker = anyLHandConn
            ? makeTracker(10, "LEFT_HAND", TrackerPosition.LEFT_HAND, true, false, false) : null;
        Tracker rHandTracker = anyRHandConn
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
        // Zero any pre-t0 buffers/priors while keeping currentRc=0 & currentMountEpoch=0 aligned with seeded modules
        bgRef.releaseBuffers();

        boolean rigidPipEnabled = !sharkOff && ((cfgNode == null) || cfgNode.path("rigidPipEnabled").asBoolean(true));
        spine.setEnabled(rigidPipEnabled);

        if (!sharkOff) {
            // Seed exact Reference state BEFORE first frame (NO onYawReset wipe!)
            seedOnlineFromReference(
                skel, strap, onlineMounting, ah, bgRef, spine, isSixTracker,
                yawDriftDeg, uHatRef9x6, uMinEig9, uChVec3, mRefDeg9,
                standHmdY, isUprightStart, spineWSm, spineFloorGain
            );
        } else {
            if (isSixTracker) {
                strap.setActiveTopology(false, false, false);
            }
            IkHeadingConfig offCfg = new IkHeadingConfig();
            offCfg.setSharkEnabled(false);
            mgr.applyConfigToModules(offCfg);
        }

        Bone[] dumpBones = new Bone[]{
            skel.getHeadBone(), skel.getNeckBone(), skel.getUpperChestBone(), skel.getChestBone(),
            skel.getWaistBone(), skel.getHipBone(),
            skel.getLeftUpperLegBone(), skel.getRightUpperLegBone(),
            skel.getLeftLowerLegBone(), skel.getRightLowerLegBone(),
            skel.getLeftFootBone(), skel.getRightFootBone(),
            skel.getLeftUpperArmBone(), skel.getRightUpperArmBone(),
            skel.getLeftLowerArmBone(), skel.getRightLowerArmBone(),
            skel.getLeftKneeTrackerBone(), skel.getRightKneeTrackerBone()
        };

        Map<String, Integer> edgeNameToIdx = new HashMap<>();
        for (OnlineTrackerPositionEstimator.EdgeDef ed : OnlineTrackerPositionEstimator.Companion.getALL_EDGES()) {
            edgeNameToIdx.put(ed.getName(), ed.getIndex());
        }

        if (dumpPosePath.getParent() != null) {
            Files.createDirectories(dumpPosePath.getParent());
        }

        byte[] dumpFrameBuf = new byte[DUMP_RECORD_BYTES];
        ByteBuffer dumpBb = ByteBuffer.wrap(dumpFrameBuf).order(ByteOrder.LITTLE_ENDIAN);
        double[][] tmpUEdges8 = new double[OnlineTrackerPositionEstimator.NUM_EDGES][6];
        double[] tmpEdgeMinEig9 = new double[TOTAL_EDGE_SLOTS];
        double[] curAppBuf9 = new double[N_IMUS];
        double[] curTgtBuf9 = new double[N_IMUS];
        boolean bgRefHasOmYc = false;
        boolean curPause = false;
        int autoMountIndex = 0;
        boolean autoMountPaused = false;
        float[] tmpMountDeg7 = new float[N_MOUNT_SLOTS];
        double[] tmpSvfInfo9 = new double[N_IMUS];
        double[] polQRaw36 = new double[N_IMUS * 4];
        double[] polASens27 = new double[N_IMUS * 3];
        double[] polQWf36 = new double[N_IMUS * 4];
        double[] polRot3 = new double[3];
        double[] polCand3 = new double[3];
        List<Map<String, Object>> polTransitions = new ArrayList<>();
        for (int j = 0; j < N_IMUS; j++) {
            polQWf36[j * 4 + 0] = 0.0;
            polQWf36[j * 4 + 1] = Math.sin(0.5 * curPsi[j]);
            polQWf36[j * 4 + 2] = 0.0;
            polQWf36[j * 4 + 3] = Math.cos(0.5 * curPsi[j]);
        }
        float[] qScratch = new float[4];
        // A confirmed yaw-only tap replaces room heading. Keep each seeded local
        // mount (including leg tilt) in the same frame as the retained strap levers.
        boolean carryArmed = false;
        boolean carryHalted = false;
        boolean carryActiveNow = false;
        boolean[] carrySlotValid = new boolean[N_IMUS];
        double[][] carryCorrXyzw = new double[N_IMUS][4];
        double[] carryTmpA = new double[4];
        double[] carryTmpB = new double[4];
        double[] carryTmpC = new double[4];
        double[] carryTmpD = new double[4];

        // Stock Equalize (--shark-off): bake initial Ref yaw (+yawDriftDeg left) and local mount
        // (-mRefDeg9 right, slots 0..6) onto the starting segment rc0 only, then let raw drift run.
        int stockRc0 = Integer.MIN_VALUE;
        double[] stockAppliedYawDeg = new double[N_IMUS];
        double[] stockZero9 = new double[N_IMUS];
        double[] stockYawSinHalf = new double[N_IMUS];
        double[] stockYawCosHalf = new double[N_IMUS];
        double[] stockMountSinHalf = new double[N_IMUS];
        double[] stockMountCosHalf = new double[N_IMUS];
        boolean[] stockHasYaw = new boolean[N_IMUS];
        boolean[] stockHasMount = new boolean[N_IMUS];
        if (sharkOff) {
            for (int j = 0; j < N_IMUS; j++) {
                stockAppliedYawDeg[j] = yawDriftDeg[j];
                double yr = Math.toRadians(yawDriftDeg[j]);
                if (Math.abs(yr) > 1e-7) {
                    stockHasYaw[j] = true;
                    stockYawSinHalf[j] = Math.sin(0.5 * yr);
                    stockYawCosHalf[j] = Math.cos(0.5 * yr);
                } else {
                    stockYawCosHalf[j] = 1.0;
                }
                if (j < N_MOUNT_SLOTS) {
                    double mr = Math.toRadians(-mRefDeg9[j]);
                    if (Math.abs(mr) > 1e-7) {
                        stockHasMount[j] = true;
                        stockMountSinHalf[j] = Math.sin(0.5 * mr);
                        stockMountCosHalf[j] = Math.cos(0.5 * mr);
                    } else {
                        stockMountCosHalf[j] = 1.0;
                    }
                } else {
                    stockMountCosHalf[j] = 1.0;
                }
            }
        }

        long tWall0 = System.nanoTime();
        int nFramesOut = 0;
        int prevRc = -1;
        int effectiveRc = -1;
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
        double[] fileCurPsi = curPsi.clone();
        boolean[] fileCurPsiValid = new boolean[N_IMUS];
        Arrays.fill(fileCurPsiValid, true);
        boolean[] hasPrevFileQ = new boolean[N_IMUS];
        double[] prevFileT = new double[N_IMUS];
        double[] prevFileQRaw = new double[N_IMUS * 4];
        double[] prevFileQAdj = new double[N_IMUS * 4];
        int psiUpdatesMidclip = 0;
        double lastTS = 0.0;
        double nextInferS = 0.0;
        double nextBgSolveS = 0.0;
        double nextSwapEvalS = 0.0;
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
        double firstFrameMaxErr = Double.NaN;

        try (
            RandomAccessFile raf = new RandomAccessFile(slimebinPath.toFile(), "r");
            BufferedOutputStream dumpOut = new BufferedOutputStream(new FileOutputStream(dumpPosePath.toFile()), 1 << 20)
        ) {
            byte[] dumpHdr = new byte[DUMP_HEADER_BYTES];
            ByteBuffer hbb = ByteBuffer.wrap(dumpHdr).order(ByteOrder.LITTLE_ENDIAN);
            hbb.put(DUMP_MAGIC.getBytes(StandardCharsets.US_ASCII));
            hbb.putInt(8, DUMP_VERSION);
            hbb.putInt(12, DUMP_RECORD_BYTES);
            hbb.putInt(16, N_DUMP_BONES);
            hbb.putInt(20, N_IMUS);
            hbb.putInt(24, layout);
            hbb.putInt(28, 1);
            dumpOut.write(dumpHdr);

            raf.seek(HEADER_BYTES + (long) fStart * recBytes);
            final int chunkFrames = 4096;
            byte[] chunk = new byte[chunkFrames * recBytes];
            ImuPacketHistory packets = new ImuPacketHistory(hrLayout);
            int fIdx = fStart;

            while (fIdx <= fLast) {
                int batch = Math.min(chunkFrames, (fLast - fIdx) + 1);
                int toRead = batch * recBytes;
                raf.readFully(chunk, 0, toRead);
                ByteBuffer bb = ByteBuffer.wrap(chunk, 0, toRead).order(ByteOrder.LITTLE_ENDIAN);

                for (int b = 0; b < batch; b++, fIdx++) {
                    int base = b * recBytes;
                    packets.accept(bb, base);
                    nFramesOut++;

                    long nowNs = bb.getLong(base);
                    double tS = (nowNs - t0Ns) * 1e-9;
                    double dtS = (nFramesOut == 1) ? 0.0 : Math.max(0.0, tS - lastTS);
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

                    if (nFramesOut == 1) {
                        prevRc = rc;
                        effectiveRc = rc;
                        stockRc0 = rc;
                        nextInferS = tS + 3.5;
                        nextBgSolveS = tS + BackgroundReferenceEstimator.STRIDE_S;
                        nextSwapEvalS = tS + 5.0;
                        if (!sharkOff && useRawMountOverride && rawMountOverrideRc == rc && resetEventLists != null) {
                            carryArmed = true;
                            for (int cj = 0; cj < N_IMUS; cj++) {
                                if ((flags & (1 << (15 + cj))) == 0) continue;
                                if (!rawMountLeftValid[cj] || !rawMountRightValid[cj]) continue;
                                int co = base + hrLayout.imuOff(cj);
                                boolean rawOk = normQuatXyzwD(
                                    bb.getFloat(co + 0), bb.getFloat(co + 4), bb.getFloat(co + 8), bb.getFloat(co + 12),
                                    carryTmpA
                                );
                                boolean adjOk = normQuatXyzwD(
                                    bb.getFloat(co + 16), bb.getFloat(co + 20), bb.getFloat(co + 24), bb.getFloat(co + 28),
                                    carryTmpB
                                );
                                if (!rawOk || !adjOk) continue;
                                // recorded_mount = (world * raw)^-1 * recorded; correction = recorded_mount^-1 * seeded_mount
                                mulQuatXyzwD(rawMountLeftXyzw[cj], carryTmpA, carryTmpC);
                                carryTmpC[0] = -carryTmpC[0]; carryTmpC[1] = -carryTmpC[1]; carryTmpC[2] = -carryTmpC[2];
                                mulQuatXyzwD(carryTmpC, carryTmpB, carryTmpD);
                                carryTmpD[0] = -carryTmpD[0]; carryTmpD[1] = -carryTmpD[1]; carryTmpD[2] = -carryTmpD[2];
                                mulQuatXyzwD(carryTmpD, rawMountRightXyzw[cj], carryTmpC);
                                if (normQuatXyzwD(carryTmpC[0], carryTmpC[1], carryTmpC[2], carryTmpC[3], carryCorrXyzw[cj])) {
                                    carrySlotValid[cj] = true;
                                }
                            }
                        }
                        if (sharkOff && useRawMountOverride && rawMountOverrideRc == rc) {
                            // Bake initial Ref yaw (+yawDriftDeg left) and mount (-mRefDeg9 right) into rc0 override
                            for (int j = 0; j < N_IMUS; j++) {
                                if (stockHasYaw[j]) {
                                    double[] ly = new double[]{0.0, stockYawSinHalf[j], 0.0, stockYawCosHalf[j]};
                                    mulQuatXyzwD(ly, rawMountLeftXyzw[j], carryTmpC);
                                    if (normQuatXyzwD(carryTmpC[0], carryTmpC[1], carryTmpC[2], carryTmpC[3], carryTmpD)) {
                                        System.arraycopy(carryTmpD, 0, rawMountLeftXyzw[j], 0, 4);
                                    }
                                }
                                if (stockHasMount[j]) {
                                    double[] rm = new double[]{0.0, stockMountSinHalf[j], 0.0, stockMountCosHalf[j]};
                                    mulQuatXyzwD(rawMountRightXyzw[j], rm, carryTmpC);
                                    if (normQuatXyzwD(carryTmpC[0], carryTmpC[1], carryTmpC[2], carryTmpC[3], carryTmpD)) {
                                        System.arraycopy(carryTmpD, 0, rawMountRightXyzw[j], 0, 4);
                                    }
                                }
                            }
                        }
                    } else if (rc != prevRc) {
                        if (ignoreYawResets && isYawOnlyTransition(resetEventLists, prevRc, rc)) {
                            ignoredYawResetCount++;
                            ignoreYawActive = true;
                            for (int j = 0; j < N_IMUS; j++) {
                                if (hasPrevFileQ[j] && !ignoreYawPending[j]) {
                                    ignoreYawPending[j] = true;
                                    ignoreYawPendingFromPsi[j] = fileCurPsi[j];
                                    ignoreYawPendingFromPsiValid[j] = fileCurPsiValid[j];
                                }
                            }
                            fileCurPsi = resolvePostResetPsi(rc, binSegPsi, binSegPsiValid, seedPsiByRc);
                            boolean[] bv = binSegPsiValid.get(rc);
                            boolean hasSeedPsi = seedPsiByRc.containsKey(rc);
                            for (int j = 0; j < N_IMUS; j++) {
                                fileCurPsiValid[j] = (bv != null && bv[j]) || hasSeedPsi;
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
                        if (carryArmed && !carryHalted) {
                            if (rc == prevRc + 1 && isSingleYawEvent(resetEventLists, rc)) {
                                carryActiveNow = true;
                            } else {
                                carryHalted = true;
                                carryActiveNow = false;
                            }
                        }
                        if (sharkOff) {
                            Arrays.fill(stockAppliedYawDeg, 0.0);
                            skel.getLegTweaks().resetBuffer();
                        } else {
                            String rType = resetTypes.getOrDefault(rc, "yaw");
                            frontEndBus.resetContinuity();
                            postureState.onPauseOrRecenter();
                            polMon.onFullReset();
                            if ("full".equalsIgnoreCase(rType) || "mounting".equalsIgnoreCase(rType)) {
                                // Keep ah/bgRef calibratedMountingMode(true) across mid-session resets:
                                // loadResetTypes() reads only type (not source), so SHARK Auto-Mount applies
                                // cannot be separated from manual resets, and Eq0 evaluates post-reset heading
                                // without uncalibrated 60s b_0 re-learning. Matched Auto-Mount keeps the lock.
                                sharedRing.onFullOrMountingReset();
                                strap.onMountingOrFullReset(skel);
                                if ("full".equalsIgnoreCase(rType)) {
                                    ah.onFullReset();
                                    if (bgRefEnabled) {
                                        bgRef.onFullReset();
                                        bgRef.setCalibratedArmContext(0, null);
                                    }
                                    shiftDet.onFullReset();
                                } else {
                                    ah.onMountingReset();
                                    if (bgRefEnabled) {
                                        bgRef.onMountingReset();
                                        bgRef.setCalibratedArmContext(0, null);
                                    }
                                    shiftDet.onMountingReset();
                                }
                                spine.reset();
                                onlineMounting.setCalibratedMountingMode(autoMountApplied);
                                onlineMounting.reset();
                                if (bgRefEnabled) {
                                    bgRef.setOmYawCompRad7(-1, null);
                                    bgRefHasOmYc = false;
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
                        }
                        prevRc = rc;
                        effectiveRc = rc;
                        curPsi = resolvePostResetPsi(rc, binSegPsi, binSegPsiValid, seedPsiByRc);
                        fileCurPsi = curPsi;
                        boolean[] bvReset = binSegPsiValid.get(rc);
                        boolean hasSeedPsiReset = seedPsiByRc.containsKey(rc);
                        for (int j = 0; j < N_IMUS; j++) {
                            fileCurPsiValid[j] = (bvReset != null && bvReset[j]) || hasSeedPsiReset;
                            curCosPsi[j] = Math.cos(curPsi[j]);
                            curSinPsi[j] = Math.sin(curPsi[j]);
                            polQWf36[j * 4 + 0] = 0.0;
                            polQWf36[j * 4 + 1] = Math.sin(0.5 * curPsi[j]);
                            polQWf36[j * 4 + 2] = 0.0;
                            polQWf36[j * 4 + 3] = Math.cos(0.5 * curPsi[j]);
                        }
                        psiUpdatesMidclip++;
                        nextInferS = tS + 3.5;
                        }
                    }

                    boolean recPause = (flags & HR_FLAG_PAUSE_TRACKING) != 0;
                    if (recPause != curPause) {
                        if (sharkOff) {
                            skel.setPauseTracking(recPause, "replay");
                            if (!recPause) {
                                dtS = 0.0;
                            }
                        } else if (recPause) {
                            skel.setPauseTracking(true, "replay");
                            recenterGuard.reset();
                            frontEndBus.resetContinuity();
                            sharedRing.onPauseOrUnpause();
                            postureState.onPauseOrRecenter();
                            polMon.onPauseTracking();
                            shiftDet.onResetOrPause();
                            swapMon.setPausedForTracking(true);
                            ah.onPauseTrackingChanged(true);
                            if (bgRefEnabled) {
                                bgRef.setPausedForTrackingState(true);
                            }
                        } else {
                            skel.setPauseTracking(false, "replay");
                            sharedRing.onPauseOrUnpause();
                            shiftDet.onUnpauseTracking();
                            swapMon.onUnpauseTracking();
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

                    normQuatXyzwInto(hqx, hqy, hqz, hqw, qScratch);
                    float hnx = qScratch[0], hny = qScratch[1], hnz = qScratch[2], hnw = qScratch[3];
                    setTrackerPose(headTracker, hpx, hpy, hpz, hnw, hnx, hny, hnz, hmdConn, hAge, nowNs);
                    if (hrLayout.isV2) setTrackerOptical(headTracker, bb, hOff, hrLayout, flags, 0);

                    if (lHandTracker != null) {
                        boolean lc = (flags & (1 << 13)) != 0;
                        int lOff = base + hrLayout.nativeOff(1);
                        float lAge = bb.getFloat(lOff + hrLayout.nativeAgeOff);
                        normQuatXyzwInto(bb.getFloat(lOff + 12), bb.getFloat(lOff + 16), bb.getFloat(lOff + 20), bb.getFloat(lOff + 24), qScratch);
                        if (hrLayout.isV2 && (flags & (1 << (HR_FLAG_OPTICAL_OPENVR_BASE + 1))) != 0) {
                            rightMultiplyHalfHorizontalXyzwInPlace(qScratch);
                        }
                        setTrackerPose(lHandTracker, bb.getFloat(lOff), bb.getFloat(lOff + 4), bb.getFloat(lOff + 8),
                            qScratch[3], qScratch[0], qScratch[1], qScratch[2], lc, lAge, nowNs);
                        if (hrLayout.isV2) setTrackerOptical(lHandTracker, bb, lOff, hrLayout, flags, 1);
                    }
                    if (rHandTracker != null) {
                        boolean rcHand = (flags & (1 << 14)) != 0;
                        int rOff = base + hrLayout.nativeOff(2);
                        float rAge = bb.getFloat(rOff + hrLayout.nativeAgeOff);
                        normQuatXyzwInto(bb.getFloat(rOff + 12), bb.getFloat(rOff + 16), bb.getFloat(rOff + 20), bb.getFloat(rOff + 24), qScratch);
                        if (hrLayout.isV2 && (flags & (1 << (HR_FLAG_OPTICAL_OPENVR_BASE + 2))) != 0) {
                            rightMultiplyHalfHorizontalXyzwInPlace(qScratch);
                        }
                        setTrackerPose(rHandTracker, bb.getFloat(rOff), bb.getFloat(rOff + 4), bb.getFloat(rOff + 8),
                            qScratch[3], qScratch[0], qScratch[1], qScratch[2], rcHand, rAge, nowNs);
                        if (hrLayout.isV2) setTrackerOptical(rHandTracker, bb, rOff, hrLayout, flags, 2);
                    }

                    // 9 IMUs
                    boolean rawMountOverrideNow = useRawMountOverride && (effectiveRc == rawMountOverrideRc);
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

                        if (ignoreYawResets) {
                            double qaN2 = (double) qax * qax + (double) qay * qay + (double) qaz * qaz + (double) qaw * qaw;
                            boolean qAdjValid = Double.isFinite(qaN2) && qaN2 > 1e-12;
                            normQuatXyzwInto(qax, qay, qaz, qaw, qScratch);
                            float fax = qScratch[0], fay = qScratch[1], faz = qScratch[2], faw = qScratch[3];
                            if (ignoreYawPending[j] && iConn && qRawValid && qAdjValid) {
                                double dtGap = tS - prevFileT[j];
                                double dPsiStep;
                                if (dtGap > 1.0 && ignoreYawPendingFromPsiValid[j] && fileCurPsiValid[j]) {
                                    dPsiStep = wrapRad(ignoreYawPendingFromPsi[j] - fileCurPsi[j]);
                                } else {
                                    dPsiStep = computeIgnoredYawStepRad(
                                        prevFileQRaw[qOffPol + 0], prevFileQRaw[qOffPol + 1], prevFileQRaw[qOffPol + 2], prevFileQRaw[qOffPol + 3],
                                        prevFileQAdj[qOffPol + 0], prevFileQAdj[qOffPol + 1], prevFileQAdj[qOffPol + 2], prevFileQAdj[qOffPol + 3],
                                        rnx, rny, rnz, rnw,
                                        fax, fay, faz, faw,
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
                                prevFileQAdj[qOffPol + 0] = fax;
                                prevFileQAdj[qOffPol + 1] = fay;
                                prevFileQAdj[qOffPol + 2] = faz;
                                prevFileQAdj[qOffPol + 3] = faw;
                                prevFileT[j] = tS;
                                hasPrevFileQ[j] = true;
                            }
                        }

                        if (rawMountOverrideNow) {
                            // Reconstruct exact Reference R_meas_0 = Ry(psi_seg) * R_raw * L_mount
                            // in the seed epoch. After a yaw tap the file supplies the new room heading.
                            mulQuatXyzw3Into(rawMountLeftXyzw[j], rnx, rny, rnz, rnw, rawMountRightXyzw[j], qScratch);
                        } else if (carryActiveNow && carrySlotValid[j]) {
                            if (normQuatXyzwD(qax, qay, qaz, qaw, carryTmpA)) {
                                mulQuatXyzwD(carryTmpA, carryCorrXyzw[j], carryTmpB);
                                if (normQuatXyzwD(carryTmpB[0], carryTmpB[1], carryTmpB[2], carryTmpB[3], carryTmpC)) {
                                    qScratch[0] = (float) carryTmpC[0];
                                    qScratch[1] = (float) carryTmpC[1];
                                    qScratch[2] = (float) carryTmpC[2];
                                    qScratch[3] = (float) carryTmpC[3];
                                } else {
                                    normQuatXyzwInto(qax, qay, qaz, qaw, qScratch);
                                }
                            } else {
                                normQuatXyzwInto(qax, qay, qaz, qaw, qScratch);
                            }
                            if (ignoreYawActive && Math.abs(ignoreYawUndoRad[j]) > 1e-9) {
                                double qw = qScratch[3], qx = qScratch[0], qy = qScratch[1], qz = qScratch[2];
                                double cw = ignoreYawCosHalf[j], cy = ignoreYawSinHalf[j];
                                double nw = cw * qw - cy * qy;
                                double nx = cw * qx + cy * qz;
                                double ny = cw * qy + cy * qw;
                                double nz = cw * qz - cy * qx;
                                normQuatXyzwInto((float) nx, (float) ny, (float) nz, (float) nw, qScratch);
                            }
                        } else {
                            normQuatXyzwInto(qax, qay, qaz, qaw, qScratch);
                            if (ignoreYawActive && Math.abs(ignoreYawUndoRad[j]) > 1e-9) {
                                double qw = qScratch[3], qx = qScratch[0], qy = qScratch[1], qz = qScratch[2];
                                double cw = ignoreYawCosHalf[j], cy = ignoreYawSinHalf[j];
                                double nw = cw * qw - cy * qy;
                                double nx = cw * qx + cy * qz;
                                double ny = cw * qy + cy * qw;
                                double nz = cw * qz - cy * qx;
                                normQuatXyzwInto((float) nx, (float) ny, (float) nz, (float) nw, qScratch);
                            }
                            if (sharkOff && effectiveRc == stockRc0 && (stockHasYaw[j] || stockHasMount[j])) {
                                double qw = qScratch[3], qx = qScratch[0], qy = qScratch[1], qz = qScratch[2];
                                if (stockHasYaw[j]) {
                                    double cw = stockYawCosHalf[j], cy = stockYawSinHalf[j];
                                    double nw = cw * qw - cy * qy;
                                    double nx = cw * qx + cy * qz;
                                    double ny = cw * qy + cy * qw;
                                    double nz = cw * qz - cy * qx;
                                    qw = nw; qx = nx; qy = ny; qz = nz;
                                }
                                if (stockHasMount[j]) {
                                    double mw = stockMountCosHalf[j], my = stockMountSinHalf[j];
                                    double nw = qw * mw - qy * my;
                                    double nx = qx * mw - qz * my;
                                    double ny = qy * mw + qw * my;
                                    double nz = qz * mw + qx * my;
                                    qw = nw; qx = nx; qy = ny; qz = nz;
                                }
                                normQuatXyzwInto((float) qx, (float) qy, (float) qz, (float) qw, qScratch);
                            }
                        }
                        float anx = qScratch[0], any = qScratch[1], anz = qScratch[2], anw = qScratch[3];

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

                    // 1. HmdRecenterGuard
                    boolean stab;
                    if (!sharkOff && !curPause) {
                        boolean wasStab = recenterGuard.isStabilizing();
                        HmdRecenterGuard.Event recEv = recenterGuard.update(headTracker, rawBodyList, nowNs, lHandTracker, rHandTracker);
                        if (recEv == HmdRecenterGuard.Event.RECENTER_SHIFT) {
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
                    // 2. FrontEndSignalBus + PostureAndStandingState + TrackerAccelPolarityMonitor + Online estimators + BgRef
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
                                        int aOffPol = j * 3;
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
                                swapMon.reset();
                                onlineMounting.onYawOrRecenterPause();
                            }
                        }
                        strap.updateFromSkeleton(skel, nowNs, frontEndBus, postureState);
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
                                bgRef.solveWindowSyncForReplay(nowNs, bgRefLatencyS);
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
                        if (tS >= nextSwapEvalS) {
                            while (nextSwapEvalS <= tS) nextSwapEvalS += 5.0;
                            mgr.evaluateLiveAlertsNow(nowNs);
                        }
                    }

                    // 3. Synchronous 3.5 s worker cadence
                    HeadingActuator.HeadingSnapshot curAhSnap = ah.getLastSnapshot();
                    if (runPrePose && tS >= nextInferS) {
                        while (nextInferS <= tS) nextInferS += 3.5;
                        ah.runFastObserverCycleOnce(true);
                        curAhSnap = ah.refreshSnapshot();
                    }

                    // 4. Full production skeleton + downstream IK pipeline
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

                    double[] curApp;
                    double[] curTgt;
                    if (sharkOff) {
                        curApp = stockAppliedYawDeg;
                        curTgt = stockZero9;
                    } else {
                        ah.getAppliedYawDegCopy(curAppBuf9);
                        ah.getTargetYawDegCopy(curTgtBuf9);
                        curApp = curAppBuf9;
                        curTgt = curTgtBuf9;
                    }
                    String curState = curAhSnap.getState();
                    if (nFramesOut == 1) {
                        double maxE = 0.0;
                        for (int k = 0; k < N_IMUS; k++) {
                            maxE = Math.max(maxE, Math.abs(IkMath.INSTANCE.wrapDeg(curApp[k] - yawDriftDeg[k])));
                        }
                        firstFrameMaxErr = maxE;
                    }

                    SeatedLyingDriftEstimator.SeatedDriftTelemetry seatedTel = seatedDrift.getLatestTelemetry();
                    boolean shiftDetectedNow = shiftDet.snapshot().getShiftDetected();
                    boolean swapActiveNow = (swapMon.getActiveAlert() != null);
                    float curFloorGain = spine.getCurrentFloorTransitionGain();

                    // Write exact SLIMELV2 record (1288 B)
                    dumpBb.putDouble(0, tS);
                    dumpBb.putInt(8, fIdx);
                    dumpBb.putInt(12, rc);
                    int off = 16;
                    for (int bi = 0; bi < N_DUMP_BONES; bi++) {
                        Bone bone = dumpBones[bi];
                        Vector3 hp = bone.getPosition();
                        Vector3 tp = bone.getTailPosition();
                        Quaternion gq = bone.getGlobalRotation();
                        Quaternion oq = bone.getRotationOffset();
                        double gx = gq.getX(), gy = gq.getY(), gz = gq.getZ(), gw = gq.getW();
                        double ox = oq.getX(), oy = oq.getY(), oz = oq.getZ(), ow = oq.getW();
                        double qw = gw * ow + gx * ox + gy * oy + gz * oz;
                        double qx = -gw * ox + gx * ow - gy * oz + gz * oy;
                        double qy = -gw * oy + gx * oz + gy * ow - gz * ox;
                        double qz = -gw * oz - gx * oy + gy * ox + gz * ow;
                        double n2 = qw * qw + qx * qx + qy * qy + qz * qz;
                        double inv = (n2 > 1e-12 && Double.isFinite(n2)) ? 1.0 / Math.sqrt(n2) : 0.0;
                        if (inv == 0.0) { qx = 0; qy = 0; qz = 0; qw = 1; }
                        else { qx *= inv; qy *= inv; qz *= inv; qw *= inv; }
                        dumpBb.putFloat(off + 0, hp.getX());
                        dumpBb.putFloat(off + 4, hp.getY());
                        dumpBb.putFloat(off + 8, hp.getZ());
                        dumpBb.putFloat(off + 12, tp.getX());
                        dumpBb.putFloat(off + 16, tp.getY());
                        dumpBb.putFloat(off + 20, tp.getZ());
                        dumpBb.putFloat(off + 24, (float) qx);
                        dumpBb.putFloat(off + 28, (float) qy);
                        dumpBb.putFloat(off + 32, (float) qz);
                        dumpBb.putFloat(off + 36, (float) qw);
                        off += 40;
                    }
                    for (int j = 0; j < N_IMUS; j++) {
                        double appDeg = ah.getPausedForCalibration() ? 0.0 : curApp[j];
                        double tgtDeg = curTgt[j];
                        if (!sharkOff && j < N_MOUNT_SLOTS) {
                            float yc = onlineMounting.getYawCompRad(j);
                            if (Math.abs(yc) > 1e-5f) {
                                double ycDeg = yc * RAD_TO_DEG;
                                appDeg = IkMath.INSTANCE.wrapDeg(appDeg + ycDeg);
                                tgtDeg = IkMath.INSTANCE.wrapDeg(tgtDeg + ycDeg);
                            }
                        }
                        if (ignoreYawActive && Math.abs(ignoreYawUndoDeg[j]) > 1e-9) {
                            appDeg = IkMath.INSTANCE.wrapDeg(appDeg + ignoreYawUndoDeg[j]);
                            tgtDeg = IkMath.INSTANCE.wrapDeg(tgtDeg + ignoreYawUndoDeg[j]);
                        }
                        dumpBb.putFloat(736 + j * 4, (float) appDeg);
                        dumpBb.putFloat(772 + j * 4, (float) tgtDeg);
                    }
                    dumpBb.putInt(808, encodeAhState(ah.getPausedForCalibration() ? "PAUSED_CALIB" : curState));
                    int lFlags = 0;
                    if (spine.isActive()) lFlags |= (1 << 0);
                    if (strap.isAllGreen()) lFlags |= (1 << 1);
                    if (strap.isLockedGreen()) lFlags |= (1 << 2);
                    for (int e = 0; e < TOTAL_EDGE_SLOTS; e++) {
                        if (strap.isEdgeGreen(e)) lFlags |= (1 << (3 + e));
                        if (strap.isEdgeSuspectedSlip(e)) lFlags |= (1 << (13 + e));
                    }
                    if (curAhSnap.getSvfBandOk()) lFlags |= (1 << 12);
                    if (recenterGuard.isStabilizing()) lFlags |= (1 << 22);
                    if (skel.getLegTweaks().isStandingActiveForTest()) lFlags |= (1 << 23);
                    if (recenterGuard.isHmdLost()) lFlags |= (1 << 24);
                    if (seatedTel != null && seatedTel.getSeatedPostureActive()) lFlags |= (1 << 25);
                    if (onlineMounting.getEnabled() && onlineMounting.maxOffsetDeg() > 0.05) lFlags |= (1 << 26);
                    if (shiftDetectedNow) lFlags |= (1 << 28);
                    if (swapActiveNow) lFlags |= (1 << 29);
                    dumpBb.putInt(812, lFlags);
                    dumpBb.putFloat(816, curFloorGain);
                    dumpBb.putInt(820, strap.nGreenEdges());

                    for (int e = 0; e < OnlineTrackerPositionEstimator.NUM_EDGES; e++) {
                        strap.copyEdgeU(e, tmpUEdges8[e]);
                        int eBase = 824 + e * 24;
                        for (int c = 0; c < 6; c++) {
                            dumpBb.putFloat(eBase + c * 4, (float) tmpUEdges8[e][c]);
                        }
                    }
                    Arrays.fill(tmpEdgeMinEig9, 0.0);
                    for (OnlineTrackerPositionEstimator.EdgeStatusSnapshot es : strap.getLastSnapshot().getEdges()) {
                        Integer idx = edgeNameToIdx.get(es.getName());
                        if (idx != null && idx >= 0 && idx < TOTAL_EDGE_SLOTS) {
                            tmpEdgeMinEig9[idx] = es.getMinEig();
                        }
                    }
                    for (int e = 0; e < TOTAL_EDGE_SLOTS; e++) {
                        dumpBb.putFloat(1016 + e * 4, (float) tmpEdgeMinEig9[e]);
                    }
                    onlineMounting.copyOffsetsDeg(tmpMountDeg7);
                    for (int k = 0; k < N_MOUNT_SLOTS; k++) {
                        dumpBb.putFloat(1052 + k * 4, tmpMountDeg7[k]);
                    }
                    double[] sApp = (seatedTel != null) ? seatedTel.getAppliedSeatedDeg() : null;
                    double[] sEst = (seatedTel != null) ? seatedTel.getEstDriftDpm() : null;
                    for (int k = 0; k < N_IMUS; k++) {
                        dumpBb.putFloat(1080 + k * 4, (sApp != null && k < sApp.length) ? (float) sApp[k] : 0f);
                        dumpBb.putFloat(1116 + k * 4, (sEst != null && k < sEst.length) ? (float) sEst[k] : 0f);
                    }
                    for (int k = 0; k < N_IMUS; k++) {
                        dumpBb.putFloat(1152 + k * 4, 1.0f);
                    }
                    for (int k = 0; k < N_IMUS; k++) {
                        tmpSvfInfo9[k] = ah.getSvfNodeInfo(k);
                        dumpBb.putFloat(1188 + k * 4, (float) tmpSvfInfo9[k]);
                    }
                    putTrackerPos3(dumpBb, 1224, skel.getComputedHipTracker(), skel.getHipBone());
                    putTrackerPos3(dumpBb, 1236, skel.getComputedLeftKneeTracker(), skel.getLeftKneeTrackerBone());
                    putTrackerPos3(dumpBb, 1248, skel.getComputedRightKneeTracker(), skel.getRightKneeTrackerBone());
                    putTrackerPos3(dumpBb, 1260, skel.getComputedLeftFootTracker(), skel.getLeftFootBone());
                    putTrackerPos3(dumpBb, 1272, skel.getComputedRightFootTracker(), skel.getRightFootBone());
                    dumpBb.putFloat(1284, skel.getLegTweaks().getStandingBlendForTest());
                    dumpOut.write(dumpFrameBuf, 0, DUMP_RECORD_BYTES);
                }
            }
        }

        double wallS = (System.nanoTime() - tWall0) * 1e-9;
        String jarGitHash = BuildConfigKt.GIT_COMMIT_HASH;
        String captureVer = (metaNode != null) ? metaNode.path("serverVersion").asText("unknown") : "unknown";
        BackgroundReferenceEstimator.BackgroundReferenceSnapshot bgSnap = bgRef.getSnapshot();

        Map<String, Object> bgRefObj = new LinkedHashMap<>();
        bgRefObj.put("enabled", bgRefEnabled);
        bgRefObj.put("lag_s", round3(bgRefLagS));
        bgRefObj.put("latency_s", round3(bgRefLatencyS));
        bgRefObj.put("solves_completed", bgSnap.getSolvesCompleted());
        bgRefObj.put("solves_skipped_idle", bgSnap.getSolvesSkippedIdle());
        bgRefObj.put("solves_aborted", bgSnap.getSolvesAborted());
        bgRefObj.put("last_solve_cpu_ms", round3(bgSnap.getLastSolveCpuMs()));
        bgRefObj.put("allocated_bytes", bgSnap.getAllocatedBytes());
        bgRefObj.put("obs_slots", bgSnap.getObsSlots());
        bgRefObj.put("green_strap_edges", bgSnap.getGreenStrapEdges());
        bgRefObj.put("mount_observed_slots", bgSnap.getMountObservedSlots());

        Map<String, Object> bgPubCountsObj = new LinkedHashMap<>();
        bgPubCountsObj.put("solves_completed", bgSnap.getSolvesCompleted());
        bgPubCountsObj.put("pub_seq_count", bgPubSeqCount);
        bgPubCountsObj.put("body_pub", bgBodyPubCount);
        bgPubCountsObj.put("arm_pub_l", bgArmPubL);
        bgPubCountsObj.put("arm_pub_r", bgArmPubR);
        bgPubCountsObj.put("lying_arm_pub_seq_count", bgLyingArmPubSeqCount);
        bgPubCountsObj.put("lying_arm_pub_l", bgLyingArmPubL);
        bgPubCountsObj.put("lying_arm_pub_r", bgLyingArmPubR);

        int[] polResolvedOps = new int[N_IMUS];
        int[] polStages = new int[N_IMUS];
        for (int j = 0; j < N_IMUS; j++) {
            polResolvedOps[j] = polMon.getResolvedOp(j);
            polStages[j] = polMon.getStage(j);
        }
        Map<String, Object> polObj = new LinkedHashMap<>();
        polObj.put("enabled", polMonEnabled);
        polObj.put("trusted_mask", polMon.getAccelTrustedMask());
        polObj.put("resolved_ops", polResolvedOps);
        polObj.put("stages", polStages);
        polObj.put("transitions", polTransitions);

        String jarSha256 = resolveServerJarSha256();
        String seedSha256 = sha256OfFile(seedJsonPath);
        JsonNode seedBoNode = seedNode.get("bone_offsets");
        boolean seedHasBoneOffsets = seedBoNode != null && seedBoNode.isObject() && seedBoNode.size() > 0;
        String seedProportionsSource = seedNode.path("seed_proportions_source").asText("");
        Path dumpStatusPath = Paths.get(dumpPosePath.toString() + ".status.json");
        Map<String, Object> statusSidecar = new LinkedHashMap<>();
        statusSidecar.put("schema_version", 2);
        statusSidecar.put("runner", "RefSeededReplayRunner");
        statusSidecar.put("recording", fn);
        statusSidecar.put("layout", layout);
        statusSidecar.put("f_start", fStart);
        statusSidecar.put("f_end", fLast);
        statusSidecar.put("n_frames_replayed", nFramesOut);
        statusSidecar.put("t0_max_err_deg", round4(firstFrameMaxErr));
        statusSidecar.put("raw_mount_override", useRawMountOverride);
        statusSidecar.put("raw_mount_override_rc", rawMountOverrideRc);
        statusSidecar.put("psi_updates_midclip", psiUpdatesMidclip);
        statusSidecar.put("server_version", jarGitHash);
        statusSidecar.put("jar_sha256", jarSha256);
        statusSidecar.put("seed_sha256", seedSha256);
        statusSidecar.put("seed_has_bone_offsets", seedHasBoneOffsets);
        statusSidecar.put("seed_proportions_source", seedProportionsSource);
        statusSidecar.put("shark_enabled", !sharkOff);
        statusSidecar.put("auto_mount_windows", autoMountWindows);
        statusSidecar.put("ignore_yaw_resets", ignoreYawResets);
        statusSidecar.put("ignored_yaw_resets_count", ignoredYawResetCount);
        statusSidecar.put("capture_server_version", captureVer);
        statusSidecar.put("background_reference", bgRefObj);
        statusSidecar.put("bg_ref_publish_counts", bgPubCountsObj);
        statusSidecar.put("accel_polarity", polObj);
        ObjectMapper sm = new ObjectMapper().configure(SerializationFeature.INDENT_OUTPUT, false);
        Files.write(dumpStatusPath, sm.writeValueAsBytes(statusSidecar));

        System.out.printf(
            Locale.US,
            "REF_SEEDED_OK frames=%d range=[%d..%d] layout=%dT t0_max_err=%.4f deg psi_updates=%d ignored_yaw=%d strap_locked=%s n_green=%d bg_ref=%s bg_solves=%d server=%s wall=%.2fs%n",
            nFramesOut, fStart, fLast, layout, firstFrameMaxErr, psiUpdatesMidclip, ignoredYawResetCount, strap.isLockedGreen(), strap.nGreenEdges(),
            bgRefEnabled, bgSnap.getSolvesCompleted(), jarGitHash, wallS
        );
    }

    private static double finiteOrZero(double[] arr, int idx) {
        if (arr == null || idx < 0 || idx >= arr.length) return 0.0;
        double v = arr[idx];
        return Double.isFinite(v) ? v : 0.0;
    }

    private static void rotatePostMountVec3ToPreMount(
        double x,
        double y,
        double z,
        double mDeg,
        double[] dst,
        int dstOff
    ) {
        if (Math.abs(mDeg) <= 1e-12) {
            dst[dstOff + 0] = x;
            dst[dstOff + 1] = y;
            dst[dstOff + 2] = z;
            return;
        }
        // R_post = R_pre * Ry(-m) => R_pre * u_seed == R_post * u_ref iff u_seed = Ry(-m) * u_ref.
        double a = Math.toRadians(-mDeg);
        double c = Math.cos(a);
        double s = Math.sin(a);
        dst[dstOff + 0] = c * x + s * z;
        dst[dstOff + 1] = y;
        dst[dstOff + 2] = -s * x + c * z;
    }

    /**
     * Converts post-mount Reference strap lever arms ({@code u_hat_ref[0..8][0..5]}) from the
     * post-mount bone frame {@code R_post = R_pre * Ry(-m)} into the pre-mount {@code R_pre}
     * frame used by {@link OnlineTrackerPositionEstimator}, {@code Svf4FastObserver}, and
     * {@link BackgroundReferenceEstimator}:
     * {@code R_pre * u_seed == R_post * u_ref} iff {@code u_seed = Ry(-m) * u_ref}.
     * Always returns a defensive {@code [9][6]} copy without mutating caller inputs.
     */
    static double[][] convertPostMountStrapsToPreMount(double[][] uHatRef9x6, double[] mRefDeg9) {
        double[][] preMountU9x6 = new double[TOTAL_EDGE_SLOTS][6];
        OnlineTrackerPositionEstimator.EdgeDef[] allEdges = OnlineTrackerPositionEstimator.Companion.getALL_EDGES();
        int nEdges = Math.min(TOTAL_EDGE_SLOTS, allEdges.length);
        for (int i = 0; i < nEdges; i++) {
            OnlineTrackerPositionEstimator.EdgeDef ed = allEdges[i];
            int e = ed.getIndex();
            if (e < 0 || e >= TOTAL_EDGE_SLOTS) continue;
            double[] src = (uHatRef9x6 != null && e < uHatRef9x6.length) ? uHatRef9x6[e] : null;
            double upx = finiteOrZero(src, 0);
            double upy = finiteOrZero(src, 1);
            double upz = finiteOrZero(src, 2);
            double ucx = finiteOrZero(src, 3);
            double ucy = finiteOrZero(src, 4);
            double ucz = finiteOrZero(src, 5);
            double mParentDeg = finiteOrZero(mRefDeg9, ed.getParent());
            double mChildDeg = finiteOrZero(mRefDeg9, ed.getChild());
            rotatePostMountVec3ToPreMount(upx, upy, upz, mParentDeg, preMountU9x6[e], 0);
            rotatePostMountVec3ToPreMount(ucx, ucy, ucz, mChildDeg, preMountU9x6[e], 3);
        }
        return preMountU9x6;
    }

    /**
     * Converts post-mount Reference chest-to-neck lever ({@code u_ch_vec[0..2]}, CHEST slot 2)
     * from {@code R_post = R_pre * Ry(-m[2])} into the pre-mount {@code R_pre} frame:
     * {@code u_ch_seed = Ry(-m[2]) * u_ch_ref}.
     * Always returns a defensive {@code [3]} copy without mutating caller inputs.
     */
    static double[] convertPostMountUChToPreMount(double[] uChVec3, double[] mRefDeg9) {
        double[] preMountUCh3 = new double[3];
        double ux = finiteOrZero(uChVec3, 0);
        double uy = finiteOrZero(uChVec3, 1);
        double uz = finiteOrZero(uChVec3, 2);
        double mChestDeg = finiteOrZero(mRefDeg9, 2);
        rotatePostMountVec3ToPreMount(ux, uy, uz, mChestDeg, preMountUCh3, 0);
        return preMountUCh3;
    }

    /**
     * Converts post-mount Reference strap levers ({@code E0..E8}) and chest-to-neck vector
     * ({@code u_ch_vec}, slot 2) into the pre-mount {@code R_pre} frame and seeds
     * {@link OnlineTrackerPositionEstimator}.
     */
    static void seedStrapsFromPostMountReference(
        OnlineTrackerPositionEstimator strap,
        double[][] uHatRef9x6,
        double[] uMinEig9,
        double[] uChVec3,
        double[] mRefDeg9
    ) {
        double[][] preMountU9x6 = convertPostMountStrapsToPreMount(uHatRef9x6, mRefDeg9);
        double[] preMountUCh3 = convertPostMountUChToPreMount(uChVec3, mRefDeg9);
        double[] safeMinEig9 = (uMinEig9 != null) ? uMinEig9 : new double[TOTAL_EDGE_SLOTS];
        strap.seedConvergedStrapsForReplay(preMountU9x6, safeMinEig9, preMountUCh3);
    }
}
