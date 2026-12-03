"""Permanent Track-B online core differential parity, lifecycle, and hygiene tests.

Covers all 10 Track-B online SHARK modules in ``shark_py/shark/`` against the
compiled Kotlin ``0b6adc1a4`` oracle (``SlimeVR-Server/dist/slimevr.jar``):

1. ``analytical_smooth_spine.py`` (Sig28 scalar & batch, stepDirect + FloorDamper + M2c 9T/6T,
   live HumanSkeleton ``chestTrackerBone.setRotation()`` with non-zero SKELETON_OFFSET)
2. ``hmd_recenter_guard.py`` (9-phase recenter, debounce, bit-freeze, 500 Hz turning stall,
   pre-cut freeze, HMD lost/return, host stall, SteamVR dead-reckoning)
3. ``tracker_accel_polarity.py`` (O_24 Rz(180) fault quarantine, Stage-2 peer confirmation,
   healthy stream, real 023041 5 s slice)
4. ``tiny_ori.py`` (exact 658,759-float weights.bin on 023041 5 Hz windows, FP32 & FP64 parity,
   single-vs-batch exact parity, lazy-torch zero-import invariant)
5. ``seated_lying_drift.py`` (real 065729 seated/lying slice, synthetic 4.0 dpm + SVF anchors +
   ``onYawReset()`` Schur marginalization + STFT rfft veto)
6. ``otpe.py`` (real 023041 5 s + active slice + 065729 5 s, streaming batch warm-start 8/8 keys,
   TPOSE_DOWN ``(mountRotFix * tposeDownFix).unit()`` transport)
7. ``auto_heading_recovery.py`` (9x9 S^1 Cauchy-IRLS factor graph + CoM anchor,
   ``fuseSvf4AndTinyOri``, ``woodburyInfoPredict9x9``, ``stepMheDt``, ``getOnlineAppliedYawDeg``,
   BgRef ``bgDelta`` conservation handoff, ``applyDownstreamBonesOnly`` +
   ``recomputeExtendedModelsPostAutoHeading`` zero bone stretch, real 023041 w/ exact TinyOri weights)
8. ``online_mounting.py`` (real 023041 active slice uncoupled & coupled, synthetic Zone 1A bend +
   Cue C walk + Cue B leg pairs 7/7 slots active, pre-BgRef coupling check, zero bone stretch)
9. ``high_disturbance_filter.py`` (real 120 Hz CMU MoCap clip ``143/143_04.bvh`` clean + 55 deg poke
   w/ antipodal sign flips, real 065729 lying slice, opt-in OFF default, 1e-20 FTZ, zero bone stretch)
10. ``session_shift_detector.py`` (real 023041 active walk slice, synthetic Phase-1 & Phase-2
    2-hit and gross-spin upright forward-walk ``loc_hinge``)
11. Clean start/shutdown 5-cycle RSS leak check (<= 2.0 MB), lazy-torch check, zero child zombies
12. Track-B pure ASCII and zero scratch-path / real-name hygiene check

Execution tier: Tier 1 data/logic differential parity suite (parallel-safe, zero shared mutable
state across tests, single-threaded BLAS via OMP/OPENBLAS/MKL_NUM_THREADS=1).

Optional environment variable overrides:
- ``SHARK_PY_JAR_PATH``: path to ``slimevr.jar``
- ``SHARK_PY_JDK_HOME``: path to JDK 17+ home (falls back to ``JAVA_HOME`` or repo ``.tooling`` JDK)
- ``SHARK_PY_RECORDINGS_DIR``: path to ``sessions_highrate/`` recordings directory
- ``SHARK_PY_GOLDEN_DIR``: optional golden artifacts directory (for compatibility with Stage-0 env)
- ``SHARK_PY_WEIGHTS_PATH``: path to ``auto_heading_ori_weights.bin``
- ``SHARK_PY_CMU_DIR``: path to CMU MoCap BVH root directory (containing ``143/143_04.bvh``)
"""
from __future__ import annotations

import gc
import json
import math
import os
import pathlib
import struct
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

# Enforce single-threaded BLAS for deterministic, low-overhead Tier-1 execution.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import psutil
import pytest
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation as SciRot

import shark_py
from shark_py.io import load_slimebin
from shark_py.io.slimebin_feeder import HR_FLAG_IMU_CONN_BASE, HR_FLAG_PAUSE_TRACKING
from shark_py.shark.analytical_smooth_spine import AnalyticalSmoothSpine, Sig28
from shark_py.shark.auto_heading_recovery import AutoHeadingRecovery, woodburyInfoPredict9x9
from shark_py.shark.bg_reference_estimator import BackgroundReferenceResult
from shark_py.shark.high_disturbance_filter import (
    DEFAULT_POSE_DISAGREEMENT_GUARD_ENABLED,
    DENORMAL_FLUSH_THRESH,
    HighDisturbanceTrackerFilter,
    flush_denormal,
)
from shark_py.shark.hmd_recenter_guard import Event, HmdRecenterGuard
from shark_py.shark.ik_math import quatToMat3
from shark_py.shark.online_mounting import OnlineMountingEstimator
from shark_py.shark.otpe import (
    OnlineTrackerPositionEstimator,
    solveBatchZpSvf4WarmStartStreaming,
)
from shark_py.shark.seated_lying_drift import SeatedLyingDriftEstimator
from shark_py.shark.session_shift_detector import SessionShiftDetector
from shark_py.shark.tiny_ori import AutoHeadingOriKotlinNet, InferenceResult
from shark_py.shark.tracker_accel_polarity import TrackerAccelPolarityMonitor
from shark_py.slimevr.human_skeleton import (
    HumanPoseManager,
    HumanSkeleton,
    SkeletonConfigOffsets,
)
from shark_py.slimevr.math_quat import Quaternion, Vector3
from shark_py.slimevr.tracker import IMUType, Tracker, TrackerPosition, TrackerStatus


# ---------------------------------------------------------------------------
# Path & Environment Resolution
# ---------------------------------------------------------------------------

_THIS_FILE = pathlib.Path(__file__).resolve()
_SHARK_PY_ROOT = _THIS_FILE.parent.parent
_PROJECT_ROOT = _SHARK_PY_ROOT.parent
_WORKSPACE_ROOT = _PROJECT_ROOT.parent

TRACK_B_MODULE_FILES: tuple[str, ...] = (
    "analytical_smooth_spine.py",
    "hmd_recenter_guard.py",
    "tracker_accel_polarity.py",
    "tiny_ori.py",
    "seated_lying_drift.py",
    "otpe.py",
    "auto_heading_recovery.py",
    "online_mounting.py",
    "high_disturbance_filter.py",
    "session_shift_detector.py",
)


def _resolve_jar_path() -> pathlib.Path | None:
    env = os.environ.get("SHARK_PY_JAR_PATH", "").strip()
    if env:
        p = pathlib.Path(env)
        return p if p.is_file() else None
    cand = _WORKSPACE_ROOT / "SlimeVR-Server" / "dist" / "slimevr.jar"
    return cand if cand.is_file() else None


def _resolve_jdk_home() -> pathlib.Path | None:
    exe_suffix = ".exe" if os.name == "nt" else ""
    candidates: list[pathlib.Path] = []
    for var in ("SHARK_PY_JDK_HOME", "JAVA_HOME"):
        val = os.environ.get(var, "").strip()
        if val:
            candidates.append(pathlib.Path(val))
    candidates.append(
        _WORKSPACE_ROOT / "SlimeVR-Server" / ".tooling" / "jdk" / "jdk-17.0.21.1+2"
    )
    for c in candidates:
        if (c / "bin" / f"javac{exe_suffix}").is_file() and (
            c / "bin" / f"java{exe_suffix}"
        ).is_file():
            return c
    return None


def _resolve_recordings_dir() -> pathlib.Path | None:
    for var in ("SHARK_PY_RECORDINGS_DIR", "SHARK_PY_GOLDEN_DIR"):
        val = os.environ.get(var, "").strip()
        if val:
            p = pathlib.Path(val)
            if p.is_dir() and (p / "rec_2026-11-30_023041.slimebin").is_file():
                return p
    cand = _PROJECT_ROOT / "sessions_highrate"
    return cand if cand.is_dir() else None


def _resolve_weights_path() -> pathlib.Path | None:
    for var in ("SHARK_PY_WEIGHTS_PATH", "SHARK_TINY_ORI_WEIGHTS"):
        val = os.environ.get(var, "").strip()
        if val:
            p = pathlib.Path(val)
            return p if p.is_file() else None
    cand = (
        _WORKSPACE_ROOT
        / "SlimeVR-Server"
        / "server"
        / "core"
        / "src"
        / "main"
        / "resources"
        / "ik"
        / "auto_heading_ori_weights.bin"
    )
    return cand if cand.is_file() else None


def _resolve_cmu_dir() -> pathlib.Path | None:
    env = os.environ.get("SHARK_PY_CMU_DIR", "").strip()
    if env:
        p = pathlib.Path(env)
        return p if p.is_dir() else None
    cand = _PROJECT_ROOT / "data" / "cmu_mocap" / "data"
    return cand if cand.is_dir() else None


# ---------------------------------------------------------------------------
# Unified Self-Contained Kotlin 0b6adc1a4 Differential Oracle Source
# ---------------------------------------------------------------------------

_ONLINE_CORE_ORACLE_JAVA = r"""
import dev.slimevr.tracking.processor.Bone;
import dev.slimevr.tracking.processor.HumanPoseManager;
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets;
import dev.slimevr.tracking.processor.ik.AnalyticalSmoothSpine;
import dev.slimevr.tracking.processor.ik.AutoHeadingOriKotlinNet;
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery;
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator;
import dev.slimevr.tracking.processor.ik.HighDisturbanceTrackerFilter;
import dev.slimevr.tracking.processor.ik.HmdRecenterGuard;
import dev.slimevr.tracking.processor.ik.OnlineMountingEstimator;
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator;
import dev.slimevr.tracking.processor.ik.SeatedLyingDriftEstimator;
import dev.slimevr.tracking.processor.ik.SessionShiftDetector;
import dev.slimevr.tracking.processor.ik.TrackerAccelPolarityMonitor;
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton;
import dev.slimevr.tracking.trackers.Tracker;
import dev.slimevr.tracking.trackers.TrackerPosition;
import dev.slimevr.tracking.trackers.TrackerStatus;
import dev.slimevr.tracking.trackers.udp.IMUType;
import dev.slimevr.tracking.trackers.udp.MagnetometerStatus;
import dev.slimevr.tracking.trackers.udp.TrackerDataType;
import io.github.axisangles.ktmath.Quaternion;
import io.github.axisangles.ktmath.Vector3;
import kotlin.Unit;
import kotlin.jvm.functions.Function4;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileWriter;
import java.io.IOException;
import java.io.InputStream;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

public class OnlineCoreKotlinOracle {
    static Method M_QUAT_BOX;
    static Method M_STEP_DIRECT_SPINE;
    static Method M_TR_SET_POS;
    static Method M_TR_SET_ROT;
    static Method M_TR_SET_VEL;
    static Method M_YF_W, M_YF_X, M_YF_Y, M_YF_Z;
    static Field F_TR_LAST_TICK;

    static void initReflection() throws Exception {
        M_QUAT_BOX = Quaternion.class.getDeclaredMethod(
            "box-impl", float.class, float.class, float.class, float.class
        );
        M_QUAT_BOX.setAccessible(true);
        M_STEP_DIRECT_SPINE = AnalyticalSmoothSpine.class.getDeclaredMethod(
            "stepDirect-nvi4ss8",
            float.class, float.class, float.class,
            float.class, float.class, float.class, float.class,
            Quaternion[].class, double.class, boolean.class, boolean.class,
            float.class, boolean.class, double[].class
        );
        M_STEP_DIRECT_SPINE.setAccessible(true);
        M_TR_SET_POS = Tracker.class.getDeclaredMethod(
            "setPosition-1s-5YWc", float.class, float.class, float.class
        );
        M_TR_SET_POS.setAccessible(true);
        M_TR_SET_ROT = Tracker.class.getDeclaredMethod(
            "setRotation-oS71L7k", float.class, float.class, float.class, float.class
        );
        M_TR_SET_ROT.setAccessible(true);
        M_TR_SET_VEL = Tracker.class.getDeclaredMethod(
            "setVelocity-1s-5YWc", float.class, float.class, float.class
        );
        M_TR_SET_VEL.setAccessible(true);
        Class<?> rhCls = dev.slimevr.tracking.trackers.TrackerResetsHandler.class;
        M_YF_W = rhCls.getDeclaredMethod("getYawFix-w");
        M_YF_X = rhCls.getDeclaredMethod("getYawFix-x");
        M_YF_Y = rhCls.getDeclaredMethod("getYawFix-y");
        M_YF_Z = rhCls.getDeclaredMethod("getYawFix-z");
        F_TR_LAST_TICK = Tracker.class.getDeclaredField("lastDataTickNs");
        F_TR_LAST_TICK.setAccessible(true);
    }

    static Quaternion boxQuat(float w, float x, float y, float z) throws Exception {
        return (Quaternion) M_QUAT_BOX.invoke(null, w, x, y, z);
    }

    static ByteBuffer readLE(String path) throws IOException {
        byte[] bytes = Files.readAllBytes(Path.of(path));
        return ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
    }

    static void writeBytes(String path, ByteArrayOutputStream baos) throws IOException {
        Files.write(Path.of(path), baos.toByteArray());
    }

    static void putIntLE(ByteArrayOutputStream o, int v) {
        o.write(v & 0xFF);
        o.write((v >>> 8) & 0xFF);
        o.write((v >>> 16) & 0xFF);
        o.write((v >>> 24) & 0xFF);
    }

    static void putLongLE(ByteArrayOutputStream o, long v) {
        for (int i = 0; i < 8; i++) o.write((int) ((v >>> (8 * i)) & 0xFF));
    }

    static void putFloatLE(ByteArrayOutputStream o, float v) {
        putIntLE(o, Float.floatToRawIntBits(v));
    }

    static void putDoubleLE(ByteArrayOutputStream o, double v) {
        putLongLE(o, Double.doubleToRawLongBits(v));
    }

    static double[] readDoubles(ByteBuffer bb, int n) {
        double[] a = new double[n];
        for (int i = 0; i < n; i++) a[i] = bb.getDouble();
        return a;
    }

    static boolean[] readBools(ByteBuffer bb, int n) {
        boolean[] a = new boolean[n];
        for (int i = 0; i < n; i++) a[i] = bb.get() != 0;
        return a;
    }

    static String dArrJson(double[] a) {
        StringBuilder s = new StringBuilder("[");
        for (int i = 0; i < a.length; i++) {
            double v = a[i];
            if (Double.isNaN(v) || Double.isInfinite(v)) s.append("null");
            else s.append(String.format(Locale.US, "%.12g", v));
            if (i + 1 < a.length) s.append(",");
        }
        s.append("]");
        return s.toString();
    }

    static String bArrJson(boolean[] a) {
        StringBuilder s = new StringBuilder("[");
        for (int i = 0; i < a.length; i++) {
            s.append(a[i]);
            if (i + 1 < a.length) s.append(",");
        }
        s.append("]");
        return s.toString();
    }

    static void setQuatField(Object obj, String name, Quaternion q) throws Exception {
        String setter = "set" + Character.toUpperCase(name.charAt(0)) + name.substring(1);
        for (Method m : obj.getClass().getDeclaredMethods()) {
            if (m.getName().startsWith(setter) && m.getParameterCount() == 4) {
                m.setAccessible(true);
                m.invoke(obj, q.getW(), q.getX(), q.getY(), q.getZ());
                return;
            }
        }
        throw new RuntimeException("Setter not found for " + name);
    }

    // -----------------------------------------------------------------------
    // 1a. Sig28
    // -----------------------------------------------------------------------
    static void runSig28(String inPath, String outPath) throws Exception {
        ByteBuffer in = readLE(inPath);
        int n = in.getInt();
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        putIntLE(out, n);
        double[] rHmd = new double[9];
        double[] rSl = new double[27];
        double[] out4 = new double[4];
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < 9; k++) rHmd[k] = in.getDouble();
            for (int k = 0; k < 27; k++) rSl[k] = in.getDouble();
            AnalyticalSmoothSpine.Companion.computeRawDeltasRad(rHmd, rSl, out4);
            for (int k = 0; k < 4; k++) putDoubleLE(out, out4[k]);
        }
        writeBytes(outPath, out);
    }

    // -----------------------------------------------------------------------
    // 1b. AnalyticalSmoothSpine stepDirect (9T & 6T)
    // -----------------------------------------------------------------------
    static void runSpine(String inPath, String outPath) throws Exception {
        ByteBuffer in = readLE(inPath);
        int nSlices = in.getInt();
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        putIntLE(out, nSlices);
        for (int s = 0; s < nSlices; s++) {
            int n = in.getInt();
            double[] dtArr = new double[n];
            float[][] pArr = new float[n][3];
            float[][] qhArr = new float[n][4];
            Quaternion[][] qImuArr = new Quaternion[n][7];
            for (int i = 0; i < n; i++) {
                dtArr[i] = in.getDouble();
                pArr[i][0] = in.getFloat(); pArr[i][1] = in.getFloat(); pArr[i][2] = in.getFloat();
                qhArr[i][0] = in.getFloat(); qhArr[i][1] = in.getFloat();
                qhArr[i][2] = in.getFloat(); qhArr[i][3] = in.getFloat();
                for (int j = 0; j < 7; j++) {
                    float w = in.getFloat(), x = in.getFloat(), y = in.getFloat(), z = in.getFloat();
                    qImuArr[i][j] = boxQuat(w, x, y, z);
                }
            }
            putIntLE(out, n);
            for (int m6 = 0; m6 < 2; m6++) {
                boolean mode6t = (m6 == 1);
                AnalyticalSmoothSpine spine = new AnalyticalSmoothSpine(null, null, null);
                double[] q16 = new double[16];
                for (int i = 0; i < n; i++) {
                    float[] deltas = (float[]) M_STEP_DIRECT_SPINE.invoke(
                        spine,
                        pArr[i][0], pArr[i][1], pArr[i][2],
                        qhArr[i][0], qhArr[i][1], qhArr[i][2], qhArr[i][3],
                        qImuArr[i], dtArr[i], true, true, 0.0f, mode6t, null
                    );
                    spine.copyLastSolvedQuats(q16);
                    for (int k = 0; k < 12; k++) putFloatLE(out, deltas[k]);
                    putFloatLE(out, spine.getFloorTransitionGain());
                    putDoubleLE(out, spine.getWsmForTest$core());
                    putFloatLE(out, spine.getStandingHmdYForTest$core());
                    for (int k = 0; k < 16; k++) putDoubleLE(out, q16[k]);
                }
            }
        }
        writeBytes(outPath, out);
    }

    // -----------------------------------------------------------------------
    // 1c. AnalyticalSmoothSpine live HumanSkeleton with non-zero SKELETON_OFFSET
    // -----------------------------------------------------------------------
    static void runSpineSkel(String inPath, String outPath) throws Exception {
        ByteBuffer skIn = readLE(inPath);
        int nSk = skIn.getInt();
        Tracker head = new Tracker(null, 0, "head", "head", TrackerPosition.HEAD, null,
            true, true, false, false, false, false, null, false, false, false, false, false, true, false, false);
        head.setStatus(TrackerStatus.OK);
        TrackerPosition[] imuPos = new TrackerPosition[] {
            TrackerPosition.HIP, TrackerPosition.WAIST, TrackerPosition.CHEST,
            TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG,
            TrackerPosition.LEFT_LOWER_LEG, TrackerPosition.RIGHT_LOWER_LEG
        };
        List<Tracker> trackers = new ArrayList<>();
        trackers.add(head);
        Tracker[] imus = new Tracker[7];
        for (int j = 0; j < 7; j++) {
            Tracker tr = new Tracker(null, j + 1, "imu" + j, "imu" + j, imuPos[j], null,
                false, true, false, false, false, false, IMUType.BMI270, false, false, true, false, false, false, false, false);
            tr.setStatus(TrackerStatus.OK);
            imus[j] = tr;
            trackers.add(tr);
        }
        HumanPoseManager hpm = new HumanPoseManager(trackers);
        hpm.setOffset(SkeletonConfigOffsets.SKELETON_OFFSET, 0.05f);
        hpm.updateNodeOffsetsInSkeleton();
        HumanSkeleton skel = hpm.getSkeleton();
        AnalyticalSmoothSpine sp = skel.getAnalyticalSpine();

        ByteArrayOutputStream skOut = new ByteArrayOutputStream();
        putIntLE(skOut, nSk);
        Quaternion cOff = skel.getChestTrackerBone().getRotationOffset();
        putFloatLE(skOut, cOff.getW()); putFloatLE(skOut, cOff.getX());
        putFloatLE(skOut, cOff.getY()); putFloatLE(skOut, cOff.getZ());

        float[] d12 = new float[12];
        double maxStretchMm = 0.0;
        for (int i = 0; i < nSk; i++) {
            long nowNs = skIn.getLong();
            float px = skIn.getFloat(), py = skIn.getFloat(), pz = skIn.getFloat();
            float hw = skIn.getFloat(), hx = skIn.getFloat(), hy = skIn.getFloat(), hz = skIn.getFloat();
            M_TR_SET_POS.invoke(head, px, py, pz);
            M_TR_SET_ROT.invoke(head, hw, hx, hy, hz);
            F_TR_LAST_TICK.setLong(head, nowNs);
            for (int j = 0; j < 7; j++) {
                float w = skIn.getFloat(), x = skIn.getFloat(), y = skIn.getFloat(), z = skIn.getFloat();
                M_TR_SET_ROT.invoke(imus[j], w, x, y, z);
                F_TR_LAST_TICK.setLong(imus[j], nowNs);
            }
            skel.updatePose(nowNs);
            boolean didMod = sp.getDidModifyBonesLastTick();
            sp.copyLatestDeltas(d12);
            putIntLE(skOut, didMod ? 1 : 0);
            for (int k = 0; k < 12; k++) putFloatLE(skOut, d12[k]);
            Bone[] chk = new Bone[] {
                skel.getNeckBone(), skel.getUpperChestBone(), skel.getChestBone(),
                skel.getWaistBone(), skel.getChestTrackerBone()
            };
            for (Bone b : chk) {
                Quaternion gr = b.getGlobalRotation();
                putFloatLE(skOut, gr.getW()); putFloatLE(skOut, gr.getX());
                putFloatLE(skOut, gr.getY()); putFloatLE(skOut, gr.getZ());
                Vector3 bp = b.getPosition();
                Vector3 bt = b.getTailPosition();
                double dx = bt.getX() - bp.getX(), dy = bt.getY() - bp.getY(), dz = bt.getZ() - bp.getZ();
                double dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
                double stretchMm = Math.abs(dist - Math.abs(b.getLength())) * 1000.0;
                if (stretchMm > maxStretchMm) maxStretchMm = stretchMm;
            }
        }
        putDoubleLE(skOut, maxStretchMm);
        writeBytes(outPath, skOut);
    }

    // -----------------------------------------------------------------------
    // 2. HmdRecenterGuard
    // -----------------------------------------------------------------------
    static void runRecenter(String inPath, String outPath) throws Exception {
        ByteBuffer in = readLE(inPath);
        int n = in.getInt();
        Tracker head = new Tracker(null, 0, "head", "head", TrackerPosition.HEAD, null,
            true, true, false, false, false, false, null, false, false, false, false, true, true, false, false);
        head.setStatus(TrackerStatus.OK);
        List<Tracker> body = new ArrayList<>();
        TrackerPosition[] pos3 = new TrackerPosition[] {
            TrackerPosition.HIP, TrackerPosition.CHEST, TrackerPosition.WAIST
        };
        for (int i = 0; i < 3; i++) {
            Tracker t = new Tracker(null, i + 1, "imu" + i, "imu" + i, pos3[i], null,
                false, true, false, false, false, false, IMUType.BMI270, false, false, true, false, false, false, false, false);
            t.setStatus(TrackerStatus.OK);
            body.add(t);
        }
        HmdRecenterGuard guard = new HmdRecenterGuard();
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        putIntLE(out, n);
        for (int i = 0; i < n; i++) {
            long nowNs = in.getLong();
            int flags = in.getInt();
            long ldt = in.getLong();
            float px = in.getFloat(), py = in.getFloat(), pz = in.getFloat();
            float qw = in.getFloat(), qx = in.getFloat(), qy = in.getFloat(), qz = in.getFloat();
            float vx = in.getFloat(), vy = in.getFloat(), vz = in.getFloat();
            int nImu = in.getInt();

            boolean conn = (flags & 1) != 0;
            boolean hasVel = (flags & 8) != 0;
            head.setStatus(conn ? TrackerStatus.OK : TrackerStatus.DISCONNECTED);
            M_TR_SET_POS.invoke(head, px, py, pz);
            M_TR_SET_ROT.invoke(head, qw, qx, qy, qz);
            if (hasVel) M_TR_SET_VEL.invoke(head, vx, vy, vz);
            F_TR_LAST_TICK.setLong(head, ldt);

            for (int j = 0; j < nImu; j++) {
                in.getInt(); // tid
                int ic = in.getInt();
                long ildt = in.getLong();
                float iw = in.getFloat(), ix = in.getFloat(), iy = in.getFloat(), iz = in.getFloat();
                Tracker bt = body.get(j);
                bt.setStatus(ic != 0 ? TrackerStatus.OK : TrackerStatus.DISCONNECTED);
                M_TR_SET_ROT.invoke(bt, iw, ix, iy, iz);
                F_TR_LAST_TICK.setLong(bt, ildt);
            }

            HmdRecenterGuard.Event ev = guard.update(head, body, nowNs);
            putIntLE(out, ev.ordinal());
            putIntLE(out, guard.isStabilizing() ? 1 : 0);
            putIntLE(out, guard.isHmdLost() ? 1 : 0);
            putFloatLE(out, guard.getLastDeltaYawRad());
            putLongLE(out, guard.getRecenterCount());
            putDoubleLE(out, guard.getTotalShiftDeg());
            Object rh0 = body.get(0).getResetsHandler();
            putFloatLE(out, (Float) M_YF_W.invoke(rh0));
            putFloatLE(out, (Float) M_YF_X.invoke(rh0));
            putFloatLE(out, (Float) M_YF_Y.invoke(rh0));
            putFloatLE(out, (Float) M_YF_Z.invoke(rh0));
        }
        writeBytes(outPath, out);
    }

    // -----------------------------------------------------------------------
    // 3. TrackerAccelPolarityMonitor
    // -----------------------------------------------------------------------
    static void runPolarity(String inPath, String outPath) throws Exception {
        ByteBuffer in = readLE(inPath);
        int nStreams = in.getInt();
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        putIntLE(out, nStreams);
        for (int s = 0; s < nStreams; s++) {
            int n = in.getInt();
            TrackerAccelPolarityMonitor mon = new TrackerAccelPolarityMonitor();
            putIntLE(out, n);
            double[] ph3 = new double[3];
            double[] qh4 = new double[4];
            double[] qr36 = new double[36];
            double[] as27 = new double[27];
            double[] qwf36 = new double[36];
            for (int i = 0; i < n; i++) {
                long nowNs = in.getLong();
                for (int k = 0; k < 3; k++) ph3[k] = in.getDouble();
                for (int k = 0; k < 4; k++) qh4[k] = in.getDouble();
                boolean hf = in.getInt() != 0;
                for (int k = 0; k < 36; k++) qr36[k] = in.getDouble();
                for (int k = 0; k < 27; k++) as27[k] = in.getDouble();
                int fm = in.getInt();
                int cm = in.getInt();
                for (int k = 0; k < 36; k++) qwf36[k] = in.getDouble();
                int wfm = in.getInt();
                int chg = mon.ingestDirect(nowNs, ph3, qh4, hf, qr36, as27, fm, cm, qwf36, wfm);
                putIntLE(out, chg);
                putIntLE(out, mon.getAccelTrustedMask());
                for (int j = 0; j < 9; j++) {
                    putIntLE(out, mon.getStage(j));
                    putIntLE(out, mon.getResolvedOp(j));
                    putIntLE(out, mon.getCandidateOp(j));
                    putDoubleLE(out, mon.getLastIdentityCorr(j));
                }
            }
        }
        writeBytes(outPath, out);
    }

    // -----------------------------------------------------------------------
    // 4. TinyOri (AutoHeadingOriKotlinNet)
    // -----------------------------------------------------------------------
    static void runTinyOri(String inPath, String weightsPath, String outPath) throws Exception {
        AutoHeadingOriKotlinNet net;
        try (InputStream is = Files.newInputStream(Path.of(weightsPath))) {
            net = AutoHeadingOriKotlinNet.Companion.loadFromStream(is);
        }
        ByteBuffer in = readLE(inPath);
        int nCases = in.getInt();
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        putIntLE(out, nCases);
        for (int c = 0; c < nCases; c++) {
            int tLen = in.getInt();
            boolean maskHmd = in.getInt() != 0;
            boolean dropWaist = in.getInt() != 0;
            int dmBits = in.getInt();
            boolean[] dropMask = null;
            if (dmBits != 0) {
                dropMask = new boolean[9];
                for (int j = 0; j < 9; j++) dropMask[j] = ((dmBits >> j) & 1) != 0;
            }
            float[] qImu = new float[tLen * 36];
            float[] vNat = new float[tLen * 21];
            for (int i = 0; i < qImu.length; i++) qImu[i] = in.getFloat();
            for (int i = 0; i < vNat.length; i++) vNat[i] = in.getFloat();
            AutoHeadingOriKotlinNet.InferenceResult res =
                net.infer(qImu, vNat, tLen, maskHmd, 0L, null, dropMask, dropWaist);
            for (int j = 0; j < 9; j++) putDoubleLE(out, res.getCorObsDeg()[j]);
            for (int j = 0; j < 9; j++) putDoubleLE(out, res.getCorZfirmDeg()[j]);
            for (int j = 0; j < 9; j++) putIntLE(out, res.getMaskZfirm()[j] ? 1 : 0);
            for (int j = 0; j < 8; j++) putDoubleLE(out, res.getRelSigDeg()[j]);
            putDoubleLE(out, res.getRoomSigDeg());
            for (int j = 0; j < 9; j++) putIntLE(out, res.getActiveMask()[j] ? 1 : 0);
        }
        writeBytes(outPath, out);
    }

    // -----------------------------------------------------------------------
    // 5. SeatedLyingDriftEstimator
    // -----------------------------------------------------------------------
    static void runSeated(String inPath, String outPath, boolean isSynth) throws Exception {
        ByteBuffer in = readLE(inPath);
        int n = in.getInt();
        SeatedLyingDriftEstimator est = new SeatedLyingDriftEstimator(false);
        ByteArrayOutputStream out = new ByteArrayOutputStream();

        double[] rx = new double[9], ry = new double[9], rz = new double[9], rw = new double[9];
        double[] an = new double[9], ayaw = new double[9], aupy = new double[9];
        boolean[] fm = new boolean[9];
        double[] curApp = new double[9];
        double[] outDelta = new double[9];

        List<Integer> snapIdx = new ArrayList<>();
        for (int i = 499; i < n; i += 500) snapIdx.add(i);
        if (snapIdx.isEmpty() || snapIdx.get(snapIdx.size() - 1) != n - 1) snapIdx.add(n - 1);
        Set<Integer> snapSet = new HashSet<>(snapIdx);
        putIntLE(out, snapIdx.size());

        for (int i = 0; i < n; i++) {
            double dtS = in.getDouble();
            boolean seated = in.getInt() != 0;
            for (int j = 0; j < 9; j++) rx[j] = in.getDouble();
            for (int j = 0; j < 9; j++) ry[j] = in.getDouble();
            for (int j = 0; j < 9; j++) rz[j] = in.getDouble();
            for (int j = 0; j < 9; j++) rw[j] = in.getDouble();
            for (int j = 0; j < 9; j++) an[j] = in.getDouble();
            int fmBits = in.getInt();
            for (int j = 0; j < 9; j++) fm[j] = ((fmBits >> j) & 1) != 0;
            for (int j = 0; j < 9; j++) ayaw[j] = in.getDouble();
            for (int j = 0; j < 9; j++) aupy[j] = in.getDouble();

            est.stepTick(dtS, seated, true, true, true, rx, ry, rz, rw, an, fm, ayaw, aupy, curApp, outDelta, 0);
            for (int j = 0; j < 9; j++) curApp[j] += outDelta[j];

            if (isSynth) {
                if (i == 1000 || i == 1750 || i == 2500) {
                    double[] svfYaw = new double[9];
                    boolean[] svfValid = new boolean[9];
                    double[] svfSig = new double[9];
                    double t = (i + 1) * 0.02;
                    double[] trueDpm = {4.0, 1.5, -3.2, 2.5, -1.8, 0.5, -0.5, 3.0, -2.0};
                    for (int j = 0; j < 9; j++) {
                        svfYaw[j] = -trueDpm[j] * (t / 60.0);
                        svfValid[j] = true;
                        svfSig[j] = 2.0;
                    }
                    est.feedSvfAnchors(svfYaw, svfValid, svfSig, 2.0, 2.0, true, true, true, 0);
                }
                if (i == 2750) {
                    est.onYawReset();
                }
            }

            if (snapSet.contains(i)) {
                SeatedLyingDriftEstimator.SeatedDriftTelemetry tel = est.getTelemetry(true);
                putIntLE(out, i);
                for (int j = 0; j < 9; j++) putDoubleLE(out, tel.getEstDriftDpm()[j]);
                for (int j = 0; j < 9; j++) putDoubleLE(out, tel.getAppliedSeatedDeg()[j]);
                for (int j = 0; j < 9; j++) putLongLE(out, tel.getBlk5AdmittedCount()[j]);
                for (int j = 0; j < 9; j++) putLongLE(out, tel.getStftVetoCount()[j]);
                for (int j = 0; j < 9; j++) putLongLE(out, tel.getSvfAnchorCount()[j]);
                for (int j = 0; j < 9; j++) putDoubleLE(out, est.getEstimatedBWalk(j));
                for (int j = 0; j < 9; j++) {
                    double[] bp = est.getEstimatedBpcb(j);
                    putDoubleLE(out, bp[0]); putDoubleLE(out, bp[1]); putDoubleLE(out, bp[2]);
                }
                for (int j = 0; j < 9; j++) putDoubleLE(out, est.getThetaPredDeg(j));
            }
        }

        if (isSynth) {
            int nStft = in.getInt();
            double[] sig = new double[nStft];
            for (int i = 0; i < nStft; i++) sig[i] = in.getDouble();
            double ratio = est.computeStftRatioDcPost(sig, nStft);
            putDoubleLE(out, ratio);
        }
        writeBytes(outPath, out);
    }

    // -----------------------------------------------------------------------
    // 6. OnlineTrackerPositionEstimator (OTPE)
    // -----------------------------------------------------------------------
    static void runOtpe(String inPath, String outPath) throws Exception {
        ByteBuffer bb = readLE(inPath);
        int nCases = bb.getInt();
        StringBuilder sb = new StringBuilder();
        sb.append("{\n  \"cases\": [\n");

        double[] lastBatchT = null;
        int[] lastBatchFresh = null;
        double[][] lastBatchR = null;
        double[][] lastBatchA = null;
        int lastBatchN = 0;

        for (int c = 0; c < nCases; c++) {
            int nFrames = bb.getInt();
            boolean saveForBatch = bb.get() != 0;
            OnlineTrackerPositionEstimator est = new OnlineTrackerPositionEstimator(null);
            est.setEnabled(true);
            est.setNominalPriors(0.16, 0.16, 0.16, 0.04, 0.42, 0.40, 0.26, 0.26, 0.36, false);
            if (saveForBatch) est.onMountingOrFullReset(null);

            double[] aW = new double[27];
            double[] rAdj = new double[81];
            double[] pHmd = new double[3];
            double[] age9 = new double[9];

            if (saveForBatch) {
                lastBatchN = nFrames;
                lastBatchT = new double[nFrames];
                lastBatchFresh = new int[nFrames];
                lastBatchR = new double[9][nFrames * 9];
                lastBatchA = new double[9][nFrames * 3];
            }

            double tAccum = 0.0;
            for (int f = 0; f < nFrames; f++) {
                double dt = bb.getDouble();
                tAccum += (f > 0 ? dt : 0.0);
                for (int i = 0; i < 27; i++) aW[i] = bb.getDouble();
                for (int i = 0; i < 81; i++) rAdj[i] = bb.getDouble();
                for (int i = 0; i < 3; i++) pHmd[i] = bb.getDouble();
                for (int i = 0; i < 9; i++) age9[i] = bb.getDouble();

                est.stepDirect(dt, aW, rAdj, pHmd, age9);
                if (saveForBatch && f > 0 && (f % 160 == 0)) est.solveAndCheckGreen();

                if (saveForBatch) {
                    lastBatchT[f] = tAccum;
                    int mask = 0;
                    for (int k = 0; k < 9; k++) {
                        if (age9[k] <= 100.0) mask |= (1 << k);
                        System.arraycopy(rAdj, k * 9, lastBatchR[k], f * 9, 9);
                        System.arraycopy(aW, k * 3, lastBatchA[k], f * 3, 3);
                    }
                    lastBatchFresh[f] = mask;
                }
            }
            OnlineTrackerPositionEstimator.StrapSnapshot snap = est.solveAndCheckGreen();
            double[] uch = est.getUChHat();
            sb.append("    {\n");
            sb.append("      \"nGreen\": ").append(snap.getNGreen()).append(",\n");
            sb.append("      \"allGreen\": ").append(snap.getAllGreen()).append(",\n");
            sb.append("      \"comValid\": ").append(est.getComValid()).append(",\n");
            sb.append("      \"comUch\": [").append(String.format(Locale.US, "%.12g,%.12g,%.12g", uch[0], uch[1], uch[2])).append("],\n");
            sb.append("      \"edges\": [");
            List<OnlineTrackerPositionEstimator.EdgeStatusSnapshot> edges = snap.getEdges();
            for (int e = 0; e < edges.size(); e++) {
                OnlineTrackerPositionEstimator.EdgeStatusSnapshot es = edges.get(e);
                double[] up = es.getUp();
                double[] uc = es.getUc();
                sb.append(String.format(Locale.US,
                    "{\"name\":\"%s\",\"green\":%b,\"minEig\":%.12g,\"up\":[%.12g,%.12g,%.12g],\"uc\":[%.12g,%.12g,%.12g]}",
                    es.getName(), es.getGreen(), es.getMinEig(),
                    up[0], up[1], up[2], uc[0], uc[1], uc[2]));
                if (e + 1 < edges.size()) sb.append(",");
            }
            sb.append("]\n    }").append(c + 1 < nCases ? ",\n" : "\n");
        }
        sb.append("  ],\n");

        final double[][] fR = lastBatchR;
        final double[][] fA = lastBatchA;
        final int[] fMask = lastBatchFresh;
        final int fN = lastBatchN;
        Map<String, double[]> batchRes = OnlineTrackerPositionEstimator.Companion.solveBatchZpSvf4WarmStartStreaming$core(
            fN, lastBatchT, fMask,
            new Function4<Integer, double[], double[], boolean[], Unit>() {
                @Override
                public Unit invoke(Integer kObj, double[] outR9, double[] outA3, boolean[] outFresh) {
                    int k = kObj.intValue();
                    System.arraycopy(fR[k], 0, outR9, 0, fN * 9);
                    System.arraycopy(fA[k], 0, outA3, 0, fN * 3);
                    for (int i = 0; i < fN; i++) outFresh[i] = ((fMask[i] & (1 << k)) != 0);
                    return Unit.INSTANCE;
                }
            },
            true, true, true,
            0.16, 0.16, 0.16, 0.04, 0.42, 0.40, 0.26, 0.26, 0.36,
            null
        );
        sb.append("  \"batchWarmStart\": {\n");
        List<String> keys = new ArrayList<>(batchRes.keySet());
        Collections.sort(keys);
        for (int i = 0; i < keys.size(); i++) {
            String k = keys.get(i);
            double[] v = batchRes.get(k);
            sb.append("    \"").append(k).append("\": ").append(dArrJson(v)).append(i + 1 < keys.size() ? ",\n" : "\n");
        }
        sb.append("  },\n");

        OnlineTrackerPositionEstimator estTpose = new OnlineTrackerPositionEstimator(null);
        estTpose.setEnabled(true);
        Map<String, List<Double>> ws = new HashMap<>();
        String[] edgeNames = {"HIP->WAIST", "WAIST->CHEST", "HIP->L_TH", "HIP->R_TH", "L_TH->L_SH", "R_TH->R_SH", "CH->L_UA", "CH->R_UA"};
        for (int e = 0; e < edgeNames.length; e++) {
            ws.put(edgeNames[e], Arrays.asList(0.05 + 0.01 * e, 0.12 - 0.01 * e, -0.07, -0.04, -0.14, 0.06));
        }
        estTpose.loadWarmStart(ws);
        List<Tracker> trackers = new ArrayList<>();
        TrackerPosition[] tps = {
            TrackerPosition.HIP, TrackerPosition.WAIST, TrackerPosition.CHEST,
            TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG,
            TrackerPosition.LEFT_LOWER_LEG, TrackerPosition.RIGHT_LOWER_LEG,
            TrackerPosition.LEFT_UPPER_ARM, TrackerPosition.RIGHT_UPPER_ARM
        };
        for (int k = 0; k < 9; k++) {
            Tracker tr = new Tracker(null, k + 1, "t" + k, "t" + k, tps[k], k + 1,
                false, true, true, false, false, false, null, false, false, true, true, false, false, false, true,
                MagnetometerStatus.NOT_SUPPORTED, TrackerDataType.ROTATION, false);
            tr.setStatus(TrackerStatus.OK);
            double angM = Math.toRadians(15.0 * (k - 4));
            Quaternion qm = boxQuat((float) Math.cos(0.5 * angM), 0f, (float) Math.sin(0.5 * angM), 0f);
            double angT = (k == 7) ? Math.toRadians(90.0) : ((k == 8) ? Math.toRadians(-90.0) : 0.0);
            Quaternion qt = boxQuat((float) Math.cos(0.5 * angT), 0f, 0f, (float) Math.sin(0.5 * angT));
            setQuatField(tr.getResetsHandler(), "mountRotFix", qm);
            setQuatField(tr.getResetsHandler(), "tposeDownFix", qt);
            trackers.add(tr);
        }
        HumanPoseManager hpm = new HumanPoseManager(trackers);
        HumanSkeleton skel = hpm.getSkeleton();
        estTpose.captureCurrentMountRotFix(skel);
        for (int k = 0; k < 9; k++) {
            Tracker tr = trackers.get(k);
            double angM2 = Math.toRadians(15.0 * (k - 4) + 35.0);
            Quaternion qm2 = boxQuat((float) Math.cos(0.5 * angM2), 0f, (float) Math.sin(0.5 * angM2), 0f);
            double angT2 = (k == 7) ? Math.toRadians(45.0) : ((k == 8) ? Math.toRadians(-45.0) : Math.toRadians(10.0));
            Quaternion qt2 = boxQuat((float) Math.cos(0.5 * angT2), 0f, 0f, (float) Math.sin(0.5 * angT2));
            setQuatField(tr.getResetsHandler(), "mountRotFix", qm2);
            setQuatField(tr.getResetsHandler(), "tposeDownFix", qt2);
        }
        estTpose.onMountingOrFullReset(skel);
        OnlineTrackerPositionEstimator.StrapSnapshot snapTpose = estTpose.refreshSnapshot$core();
        sb.append("  \"tposeTransport\": [");
        List<OnlineTrackerPositionEstimator.EdgeStatusSnapshot> tEdges = snapTpose.getEdges();
        for (int e = 0; e < tEdges.size(); e++) {
            double[] up = tEdges.get(e).getUp();
            double[] uc = tEdges.get(e).getUc();
            sb.append(String.format(Locale.US,
                "{\"name\":\"%s\",\"up\":[%.12g,%.12g,%.12g],\"uc\":[%.12g,%.12g,%.12g]}",
                tEdges.get(e).getName(), up[0], up[1], up[2], uc[0], uc[1], uc[2]));
            if (e + 1 < tEdges.size()) sb.append(",");
        }
        sb.append("]\n}\n");
        try (FileWriter fw = new FileWriter(outPath)) { fw.write(sb.toString()); }
    }

    // -----------------------------------------------------------------------
    // 7. AutoHeadingRecovery (Parts A, B, C, Downstream Skeleton, Part D)
    // -----------------------------------------------------------------------
    static void runAhr(String inPath, String weightsPath, String outPath) throws Exception {
        ByteBuffer bb = readLE(inPath);
        Method ingestDirect = AutoHeadingRecovery.class.getMethod(
            "ingestDirect5HzAnd25Hz-N4SCQh4",
            Quaternion[].class,
            float.class, float.class, float.class,
            float.class, float.class, float.class, float.class,
            float.class, float.class, float.class,
            float.class, float.class, float.class, float.class,
            float.class, float.class, float.class,
            float.class, float.class, float.class, float.class,
            boolean.class, boolean.class, double.class,
            Quaternion[].class, double[].class, boolean.class, boolean[].class
        );
        AutoHeadingOriKotlinNet net;
        try (FileInputStream fis = new FileInputStream(weightsPath)) {
            net = AutoHeadingOriKotlinNet.Companion.loadFromStream(fis);
        }

        StringBuilder sb = new StringBuilder();
        sb.append("{\n");

        // Part A: buildFactorGraphSvf4Result
        int nGraph = bb.getInt();
        sb.append("  \"partA\": [\n");
        AutoHeadingRecovery.Svf4HeadingResult[] savedSvf = new AutoHeadingRecovery.Svf4HeadingResult[nGraph];
        for (int g = 0; g < nGraph; g++) {
            int nEdges = bb.getInt();
            double[] dTst = readDoubles(bb, nEdges);
            double[] infTst = readDoubles(bb, nEdges);
            double[] rTst = readDoubles(bb, nEdges);
            double dChTst = bb.getDouble();
            double infChTst = bb.getDouble();
            boolean calLocked = bb.get() != 0;
            boolean[] calEdgeLocked = readBools(bb, nEdges);
            double[] calEdgeYaw = readDoubles(bb, nEdges);
            double[] calEdgeInfo = readDoubles(bb, nEdges);
            boolean calChLocked = bb.get() != 0;
            double calChYaw = bb.getDouble();
            double calChInfo = bb.getDouble();
            double upFrac = bb.getDouble();
            double tstAcRms = bb.getDouble();
            boolean dropW = bb.get() != 0;
            boolean dropLA = bb.get() != 0;
            boolean dropRA = bb.get() != 0;
            double dChComRad = bb.getDouble();
            double infChCom = bb.getDouble();
            double rChCom = bb.getDouble();
            boolean chComOk = bb.get() != 0;

            AutoHeadingRecovery.Svf4HeadingResult res = AutoHeadingRecovery.Companion.buildFactorGraphSvf4Result$core(
                dTst, infTst, rTst, dChTst, infChTst,
                calLocked, calEdgeLocked, calEdgeYaw, calEdgeInfo,
                calChLocked, calChYaw, calChInfo,
                upFrac, tstAcRms, dropW, dropLA, dropRA,
                dChComRad, infChCom, rChCom, chComOk
            );
            savedSvf[g] = res;
            sb.append("    {\"corObsDeg\":").append(dArrJson(res.getCorObsDeg()));
            sb.append(",\"maskObs\":").append(bArrJson(res.getMaskObs()));
            sb.append(",\"nodeInfo\":").append(dArrJson(res.getNodeInfo()));
            sb.append(",\"testNodeInfo\":").append(dArrJson(res.getTestNodeInfo()));
            sb.append(String.format(Locale.US,
                ",\"chInfo\":%.12g,\"graphSolved\":%b,\"chComOk\":%b,\"chComYawDeg\":%.12g,\"chComInfo\":%.12g}",
                res.getChInfo(), res.getGraphSolved(), res.getChComOk(), res.getChComYawDeg(), res.getChComInfo()));
            sb.append(g + 1 < nGraph ? ",\n" : "\n");
        }
        sb.append("  ],\n");

        // Part B: fuseSvf4AndTinyOri
        int nFuse = bb.getInt();
        sb.append("  \"partB\": [\n");
        for (int b = 0; b < nFuse; b++) {
            int svfIdx = bb.getInt();
            double[] oriCor = readDoubles(bb, 9);
            double[] oriZf = readDoubles(bb, 9);
            boolean[] oriMaskZf = readBools(bb, 9);
            double[] oriRelSig = readDoubles(bb, 9);
            double oriRoomSig = bb.getDouble();
            boolean[] oriActive = readBools(bb, 9);
            AutoHeadingOriKotlinNet.InferenceResult ori = new AutoHeadingOriKotlinNet.InferenceResult(
                oriCor, oriZf, oriMaskZf, oriRelSig, oriRoomSig, oriActive
            );
            double upFrac = bb.getDouble();
            double calAcRms = bb.getDouble();
            double tstAcRms = bb.getDouble();
            boolean calLocked = bb.get() != 0;
            boolean[] recentVeto = readBools(bb, 9);
            double timeSinceUprightS = bb.getDouble();
            boolean[] edgeOpp = readBools(bb, 8);
            boolean dropW = bb.get() != 0;
            boolean dropLA = bb.get() != 0;
            boolean dropRA = bb.get() != 0;
            double[] appliedYawDeg = readDoubles(bb, 9);
            boolean sidewaysGaze = bb.get() != 0;
            boolean strapAllGreen = bb.get() != 0;

            AutoHeadingRecovery.FusedHeadingResult fres = AutoHeadingRecovery.Companion.fuseSvf4AndTinyOri(
                savedSvf[svfIdx], ori, upFrac, calAcRms, tstAcRms,
                calLocked, recentVeto, timeSinceUprightS, edgeOpp,
                dropW, dropLA, dropRA, appliedYawDeg, sidewaysGaze, strapAllGreen
            );
            sb.append("    {\"fusObsDeg\":").append(dArrJson(fres.getFusObsDeg()));
            sb.append(",\"fusSafeDeg\":").append(dArrJson(fres.getFusSafeDeg()));
            sb.append(",\"maskSafe\":").append(bArrJson(fres.getMaskSafe()));
            sb.append(",\"svfBandOk\":").append(fres.getSvfBandOk()).append("}");
            sb.append(b + 1 < nFuse ? ",\n" : "\n");
        }
        sb.append("  ],\n");

        // Part C: woodburyInfoPredict9x9 + MHE + BgRef conservation handoff + downstream skeleton
        double[] lPost81 = readDoubles(bb, 81);
        double[] qDiag9 = readDoubles(bb, 9);
        double[] lPred81 = new double[81];
        BackgroundReferenceEstimator.Companion.woodburyInfoPredict9x9(
            lPost81, qDiag9, lPred81, new double[81], new double[81], new double[81]
        );
        OnlineTrackerPositionEstimator otpeC = new OnlineTrackerPositionEstimator(null);
        AutoHeadingRecovery ahrC = new AutoHeadingRecovery(otpeC, net);
        ahrC.setEnabled(true);
        double[] initApp = readDoubles(bb, 9);
        double[] initTgt = readDoubles(bb, 9);
        double[] svfInfo = readDoubles(bb, 9);
        ahrC.setAppliedYawDegForTest$core(initApp);
        ahrC.setTargetSafeDegForTest$core(initTgt);
        ahrC.setCouplingForBgTest$core(true, false, svfInfo, 0.95, false, false, false, false);
        for (int s = 0; s < 50; s++) ahrC.stepMheDtForTest$core(0.02);
        double[] afterMheApp = ahrC.getAppliedYawDegCopy();
        double[] afterMheOnl = ahrC.getOnlineAppliedYawDegCopyForTest$core();

        BackgroundReferenceEstimator.BackgroundReferenceResult bgRes =
            new BackgroundReferenceEstimator.BackgroundReferenceResult();
        bgRes.valid = true;
        bgRes.solveSeq = 1L;
        bgRes.rc = ahrC.getCurrentRc();
        bgRes.mountEpoch = 0;
        bgRes.tPubSec = 10.0;
        bgRes.tSolveSec = 9.5;
        bgRes.topologyMode6T = false;
        bgRes.hasLeftArm = true;
        bgRes.hasRightArm = true;
        double[] psiBg = readDoubles(bb, 9);
        double[] sigBg = readDoubles(bb, 9);
        System.arraycopy(psiBg, 0, bgRes.psiBgDeg, 0, 9);
        System.arraycopy(lPost81, 0, bgRes.lsPub9x9, 0, 81);
        System.arraycopy(sigBg, 0, bgRes.sigmaBgDeg, 0, 9);
        for (int k = 0; k < 9; k++) bgRes.obsState[k] = 2;

        boolean bgChangedAny = false;
        for (int s = 0; s < 30; s++) {
            double nowSec = 10.1 + s * 0.2;
            bgChangedAny |= ahrC.stepBackgroundHeadingFusion(bgRes, nowSec, 0.2, ahrC.getCurrentRc());
        }

        // Downstream applyDownstreamToSkeleton (= applyDownstreamBonesOnly + recomputeExtendedModelsPostAutoHeading)
        // on a 6T skeleton (no waist tracker -> exercises extended spine + pelvis model!)
        Tracker headSk = new Tracker(null, 0, "head", "head", TrackerPosition.HEAD, null,
            true, true, false, false, false, false, null, false, false, false, false, false, true, false, false);
        headSk.setStatus(TrackerStatus.OK);
        M_TR_SET_POS.invoke(headSk, 0.0f, 1.65f, 0.0f);
        M_TR_SET_ROT.invoke(headSk, 1.0f, 0.0f, 0.0f, 0.0f);
        TrackerPosition[] pos6t = {
            TrackerPosition.HIP, TrackerPosition.CHEST,
            TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG,
            TrackerPosition.LEFT_LOWER_LEG, TrackerPosition.RIGHT_LOWER_LEG
        };
        float[][] rot6t = {
            {0.993f, 0.05f, 0.10f, 0.02f},
            {0.996f, 0.03f, -0.08f, 0.02f},
            {0.987f, 0.15f, 0.05f, -0.02f},
            {0.990f, -0.12f, -0.06f, 0.03f},
            {0.979f, 0.20f, 0.04f, 0.01f},
            {0.982f, -0.18f, -0.05f, -0.01f}
        };
        List<Tracker> skTrackers = new ArrayList<>();
        skTrackers.add(headSk);
        for (int k = 0; k < pos6t.length; k++) {
            Tracker tr = new Tracker(null, k + 1, "t" + k, "t" + k, pos6t[k], null,
                false, true, false, false, false, false, IMUType.BMI270, false, false, true, false, false, false, false, false);
            tr.setStatus(TrackerStatus.OK);
            float[] r = rot6t[k];
            float nrm = (float) Math.sqrt(r[0]*r[0] + r[1]*r[1] + r[2]*r[2] + r[3]*r[3]);
            M_TR_SET_ROT.invoke(tr, r[0]/nrm, r[1]/nrm, r[2]/nrm, r[3]/nrm);
            skTrackers.add(tr);
        }
        HumanPoseManager hpm6 = new HumanPoseManager(skTrackers);
        HumanSkeleton skel6 = hpm6.getSkeleton();
        Method mUpdTr = HumanSkeleton.class.getDeclaredMethod("updateTransforms");
        mUpdTr.setAccessible(true);
        Method mUpdBn = HumanSkeleton.class.getDeclaredMethod("updateBones");
        mUpdBn.setAccessible(true);
        mUpdTr.invoke(skel6);
        mUpdBn.invoke(skel6);
        ahrC.applyDownstreamToSkeleton(skel6);
        Bone[] chkBones = {
            skel6.getChestBone(), skel6.getWaistBone(), skel6.getHipBone(),
            skel6.getLeftUpperLegBone(), skel6.getRightUpperLegBone(),
            skel6.getLeftLowerLegBone(), skel6.getRightLowerLegBone()
        };
        double[] downstreamQuats = new double[chkBones.length * 4];
        for (int bi = 0; bi < chkBones.length; bi++) {
            Quaternion gr = chkBones[bi].getGlobalRotation();
            downstreamQuats[bi * 4 + 0] = gr.getW();
            downstreamQuats[bi * 4 + 1] = gr.getX();
            downstreamQuats[bi * 4 + 2] = gr.getY();
            downstreamQuats[bi * 4 + 3] = gr.getZ();
        }

        sb.append("  \"partC\": {\n");
        sb.append("    \"woodburyLPred81\": ").append(dArrJson(lPred81)).append(",\n");
        sb.append("    \"afterMheApplied\": ").append(dArrJson(afterMheApp)).append(",\n");
        sb.append("    \"afterMheOnline\": ").append(dArrJson(afterMheOnl)).append(",\n");
        sb.append("    \"bgChangedAny\": ").append(bgChangedAny).append(",\n");
        sb.append("    \"afterBgApplied\": ").append(dArrJson(ahrC.getAppliedYawDegCopy())).append(",\n");
        sb.append("    \"afterBgOnline\": ").append(dArrJson(ahrC.getOnlineAppliedYawDegCopyForTest$core())).append(",\n");
        sb.append("    \"afterBgDelta\": ").append(dArrJson(ahrC.getBgDeltaDegCopyForTest$core())).append(",\n");
        sb.append("    \"afterBgCombinedTarget\": ").append(dArrJson(ahrC.getCombinedTargetYawDegCopy())).append(",\n");
        sb.append("    \"downstream6tQuats\": ").append(dArrJson(downstreamQuats)).append("\n");
        sb.append("  },\n");

        // Part D: Real 023041 5s + active slice w/ exact TinyOri weights
        int nRealCases = bb.getInt();
        sb.append("  \"partD\": [\n");
        for (int rc = 0; rc < nRealCases; rc++) {
            int nFrames = bb.getInt();
            int inferEvery = bb.getInt();
            boolean loadWs = bb.get() != 0;
            OnlineTrackerPositionEstimator otpe = new OnlineTrackerPositionEstimator(null);
            otpe.setEnabled(true);
            otpe.setNominalPriors(0.16, 0.16, 0.16, 0.04, 0.42, 0.40, 0.26, 0.26, 0.36, false);
            if (loadWs) {
                Map<String, List<Double>> ws = new HashMap<>();
                String[] en = {"HIP->WAIST", "WAIST->CHEST", "HIP->L_TH", "HIP->R_TH", "L_TH->L_SH", "R_TH->R_SH", "CH->L_UA", "CH->R_UA"};
                for (String s : en) ws.put(s, Arrays.asList(0.0, 0.08, 0.0, 0.0, -0.08, 0.0));
                otpe.loadWarmStart(ws);
            }
            AutoHeadingRecovery ahr = new AutoHeadingRecovery(otpe, net);
            ahr.setEnabled(true);

            double[] aW = new double[27];
            double[] rAdj = new double[81];
            double[] pHmdD = new double[3];
            double[] age9 = new double[9];
            Quaternion[] qImu9 = new Quaternion[9];
            Quaternion[] qRaw9 = new Quaternion[9];
            boolean[] fresh9 = new boolean[9];

            StringBuilder snapsSb = new StringBuilder("[");
            boolean firstSnap = true;
            for (int f = 0; f < nFrames; f++) {
                double dt = bb.getDouble();
                boolean push5 = bb.get() != 0;
                boolean push25 = bb.get() != 0;
                for (int i = 0; i < 27; i++) aW[i] = bb.getDouble();
                for (int i = 0; i < 81; i++) rAdj[i] = bb.getDouble();
                for (int i = 0; i < 9; i++) age9[i] = bb.getDouble();
                float hpx = bb.getFloat(), hpy = bb.getFloat(), hpz = bb.getFloat();
                float hqw = bb.getFloat(), hqx = bb.getFloat(), hqy = bb.getFloat(), hqz = bb.getFloat();
                float lpx = bb.getFloat(), lpy = bb.getFloat(), lpz = bb.getFloat();
                float lqw = bb.getFloat(), lqx = bb.getFloat(), lqy = bb.getFloat(), lqz = bb.getFloat();
                float rpx = bb.getFloat(), rpy = bb.getFloat(), rpz = bb.getFloat();
                float rqw = bb.getFloat(), rqx = bb.getFloat(), rqy = bb.getFloat(), rqz = bb.getFloat();
                for (int k = 0; k < 9; k++) {
                    qImu9[k] = boxQuat(bb.getFloat(), bb.getFloat(), bb.getFloat(), bb.getFloat());
                }
                for (int k = 0; k < 9; k++) {
                    qRaw9[k] = boxQuat(bb.getFloat(), bb.getFloat(), bb.getFloat(), bb.getFloat());
                }
                boolean hmdFresh = bb.get() != 0;
                for (int k = 0; k < 9; k++) fresh9[k] = bb.get() != 0;

                pHmdD[0] = hpx; pHmdD[1] = hpy; pHmdD[2] = hpz;
                otpe.stepDirect(dt, aW, rAdj, pHmdD, age9);
                ingestDirect.invoke(
                    ahr, qImu9,
                    hpx, hpy, hpz, hqw, hqx, hqy, hqz,
                    lpx, lpy, lpz, lqw, lqx, lqy, lqz,
                    rpx, rpy, rpz, rqw, rqx, rqy, rqz,
                    push5, push25, dt, qRaw9, aW, hmdFresh, fresh9
                );
                if ((f > 0 && f % inferEvery == 0) || f == nFrames - 1) {
                    AutoHeadingRecovery.HeadingSnapshot snap = ahr.runInferenceCycleOnce(0L, false);
                    double[] svfInfoSnap = new double[9];
                    for (int k = 0; k < 9; k++) svfInfoSnap[k] = ahr.getSvfNodeInfo(k);
                    if (!firstSnap) snapsSb.append(",");
                    firstSnap = false;
                    snapsSb.append("{\"f\":").append(f);
                    snapsSb.append(",\"state\":\"").append(snap.getState()).append("\"");
                    snapsSb.append(String.format(Locale.US, ",\"svfBandOk\":%b", snap.getSvfBandOk()));
                    snapsSb.append(",\"appliedYawDeg\":").append(dArrJson(snap.getAppliedYawDeg()));
                    snapsSb.append(",\"targetSafeDeg\":").append(dArrJson(snap.getTargetSafeDeg()));
                    snapsSb.append(",\"oriObsDeg\":").append(dArrJson(snap.getOriObsDeg()));
                    snapsSb.append(",\"svfObsDeg\":").append(dArrJson(snap.getSvfObsDeg()));
                    snapsSb.append(",\"svfNodeInfo\":").append(dArrJson(svfInfoSnap)).append("}");
                }
            }
            snapsSb.append("]");
            sb.append("    {\"snaps\": ").append(snapsSb).append("}").append(rc + 1 < nRealCases ? ",\n" : "\n");
        }
        sb.append("  ]\n}\n");
        try (FileWriter fw = new FileWriter(outPath)) { fw.write(sb.toString()); }
    }

    // -----------------------------------------------------------------------
    // 8. OnlineMountingEstimator
    // -----------------------------------------------------------------------
    static void runOm(String inPath, String weightsPath, String outPath) throws Exception {
        AutoHeadingOriKotlinNet net;
        try (FileInputStream fis = new FileInputStream(weightsPath)) {
            net = AutoHeadingOriKotlinNet.Companion.loadFromStream(fis);
        }
        ByteBuffer bb = readLE(inPath);
        int nCases = bb.getInt();
        StringBuilder sb = new StringBuilder();
        sb.append("{\n  \"cases\": [\n");
        for (int c = 0; c < nCases; c++) {
            int nFrames = bb.getInt();
            boolean is6T = bb.get() != 0;
            boolean coupled = bb.get() != 0;
            boolean withBgDelta = bb.get() != 0;

            OnlineMountingEstimator est = new OnlineMountingEstimator();
            est.setEnabled(true);
            OnlineTrackerPositionEstimator otpe = coupled ? new OnlineTrackerPositionEstimator(null) : null;
            AutoHeadingRecovery ahr = coupled ? new AutoHeadingRecovery(otpe, withBgDelta ? net : null) : null;
            HighDisturbanceTrackerFilter hdf = coupled ? new HighDisturbanceTrackerFilter() : null;
            if (coupled && withBgDelta) {
                ahr.setEnabled(true);
                double[] initApp = {4.0, -3.0, 5.0, -2.0, 3.0, -4.0, 2.0, 0.0, 0.0};
                double[] svfInf = {12.0, 10.0, 14.0, 9.0, 11.0, 13.0, 12.0, 8.0, 8.0};
                ahr.setAppliedYawDegForTest$core(initApp);
                ahr.setTargetSafeDegForTest$core(initApp);
                ahr.setCouplingForBgTest$core(true, false, svfInf, 0.95, false, false, false, false);
                BackgroundReferenceEstimator.BackgroundReferenceResult bgRes =
                    new BackgroundReferenceEstimator.BackgroundReferenceResult();
                bgRes.valid = true;
                bgRes.solveSeq = 1L;
                bgRes.rc = ahr.getCurrentRc();
                bgRes.tPubSec = 10.0;
                bgRes.tSolveSec = 9.5;
                for (int k = 0; k < 9; k++) {
                    bgRes.psiBgDeg[k] = initApp[k] + 15.0;
                    bgRes.lsPub9x9[k * 9 + k] = 0.08;
                    bgRes.sigmaBgDeg[k] = 3.5;
                    bgRes.obsState[k] = 2;
                }
                for (int s = 0; s < 10; s++) {
                    ahr.stepBackgroundHeadingFusion(bgRes, 10.1 + s * 0.2, 0.2, ahr.getCurrentRc());
                }
            }

            float[] hmdPos = new float[3];
            float[] hmdRot = new float[4];
            float[] bodyRots9 = new float[36];
            float[] bodyAccs9 = new float[27];
            float[] bodyAges9 = new float[9];
            boolean[] bodyValid9 = new boolean[9];

            for (int f = 0; f < nFrames; f++) {
                double nowSec = bb.getDouble();
                for (int i = 0; i < 3; i++) hmdPos[i] = bb.getFloat();
                for (int i = 0; i < 4; i++) hmdRot[i] = bb.getFloat();
                boolean hmdValid = bb.get() != 0;
                for (int i = 0; i < 36; i++) bodyRots9[i] = bb.getFloat();
                for (int i = 0; i < 27; i++) bodyAccs9[i] = bb.getFloat();
                for (int i = 0; i < 9; i++) bodyAges9[i] = bb.getFloat();
                for (int i = 0; i < 9; i++) bodyValid9[i] = bb.get() != 0;
                if (coupled) {
                    est.ingestPreHeadingCoupled(nowSec, hmdPos, hmdRot, hmdValid,
                        bodyRots9, bodyAccs9, bodyAges9, bodyValid9, is6T, ahr, hdf, otpe);
                } else {
                    est.ingestPreHeading(nowSec, hmdPos, hmdRot, hmdValid,
                        bodyRots9, bodyAccs9, bodyAges9, bodyValid9, is6T);
                }
            }
            float[] off = new float[7];
            est.copyOffsetsDeg(off);
            float[] outW = new float[7];
            float[] outY = new float[7];
            int mask = est.copyMountSinCos7$core(outW, outY);
            double[] offD = new double[7], wD = new double[7], yD = new double[7];
            for (int k = 0; k < 7; k++) { offD[k] = off[k]; wD[k] = outW[k]; yD[k] = outY[k]; }

            sb.append("    {\n");
            sb.append("      \"acceptedSec\": ").append(String.format(Locale.US, "%.12g", est.getAcceptedSec())).append(",\n");
            sb.append("      \"activeStandingSec\": ").append(String.format(Locale.US, "%.12g", est.getActiveStandingSec())).append(",\n");
            sb.append("      \"yStandEma\": ").append(String.format(Locale.US, "%.12g", est.getYStandEmaForTest$core())).append(",\n");
            sb.append("      \"activeMask\": ").append(mask).append(",\n");
            sb.append("      \"offsetsDeg\": ").append(dArrJson(offD)).append(",\n");
            sb.append("      \"mountW\": ").append(dArrJson(wD)).append(",\n");
            sb.append("      \"mountY\": ").append(dArrJson(yD)).append("\n");
            sb.append("    }").append(c + 1 < nCases ? ",\n" : "\n");
        }
        sb.append("  ]\n}\n");
        try (FileWriter fw = new FileWriter(outPath)) { fw.write(sb.toString()); }
    }

    // -----------------------------------------------------------------------
    // 9. HighDisturbanceTrackerFilter
    // -----------------------------------------------------------------------
    static void runHdf(String inPath, String outPath) throws Exception {
        ByteBuffer bb = readLE(inPath);
        Method stepDirect = HighDisturbanceTrackerFilter.class.getMethod(
            "stepDirect-oxc-0Z4",
            double.class,
            float.class, float.class, float.class,
            float.class, float.class, float.class, float.class,
            Quaternion[].class, double[].class, boolean[].class,
            boolean.class, boolean.class, boolean.class, boolean.class,
            OnlineTrackerPositionEstimator.class, double[].class, double[].class, Integer.class
        );
        int nCases = bb.getInt();
        StringBuilder sb = new StringBuilder();
        sb.append("{\n  \"cases\": [\n");
        for (int c = 0; c < nCases; c++) {
            int nFrames = bb.getInt();
            int sampleStride = bb.getInt();
            boolean hasProps = bb.get() != 0;
            double[] props = hasProps ? readDoubles(bb, 12) : null;

            HighDisturbanceTrackerFilter hdf = new HighDisturbanceTrackerFilter();
            hdf.setEnabled(true);
            Quaternion[] qImu9 = new Quaternion[9];
            double[] aWorld27 = new double[27];
            boolean[] fresh9 = new boolean[9];
            double[] ageMs9 = new double[9];
            double[] w9 = new double[9];
            double[] d9 = new double[9];
            double[] r9 = new double[9];
            float[] qEff4 = new float[4];

            StringBuilder samplesSb = new StringBuilder("[");
            boolean firstSample = true;
            for (int f = 0; f < nFrames; f++) {
                double dtS = bb.getDouble();
                float px = bb.getFloat(), py = bb.getFloat(), pz = bb.getFloat();
                float hqw = bb.getFloat(), hqx = bb.getFloat(), hqy = bb.getFloat(), hqz = bb.getFloat();
                for (int k = 0; k < 9; k++) {
                    qImu9[k] = boxQuat(bb.getFloat(), bb.getFloat(), bb.getFloat(), bb.getFloat());
                }
                for (int i = 0; i < 27; i++) aWorld27[i] = bb.getDouble();
                for (int k = 0; k < 9; k++) fresh9[k] = bb.get() != 0;
                boolean hmdFresh = bb.get() != 0;
                for (int k = 0; k < 9; k++) ageMs9[k] = bb.getDouble();

                stepDirect.invoke(
                    hdf, dtS, px, py, pz, hqw, hqx, hqy, hqz,
                    qImu9, aWorld27, fresh9, hmdFresh,
                    true, true, true,
                    null, props, ageMs9, Integer.valueOf(0)
                );
                if ((f % sampleStride == 0) || (f == nFrames - 1)) {
                    hdf.copyWeights(w9);
                    hdf.copyDNodes(d9);
                    hdf.copyRAccs(r9);
                    if (!firstSample) samplesSb.append(",");
                    firstSample = false;
                    samplesSb.append("{\"f\":").append(f);
                    samplesSb.append(String.format(Locale.US,
                        ",\"lyingProb\":%.12g,\"dampedCount\":%d,\"active\":%b",
                        hdf.getLyingProb(), hdf.getLatestDampedCount(), hdf.isActive()));
                    samplesSb.append(",\"w\":").append(dArrJson(w9));
                    samplesSb.append(",\"d\":").append(dArrJson(d9));
                    samplesSb.append(",\"r\":").append(dArrJson(r9));
                    samplesSb.append(",\"qEff\":[");
                    for (int k = 0; k < 9; k++) {
                        hdf.copyEffectiveSlotQuatWxyz$core(k, qEff4);
                        samplesSb.append(String.format(Locale.US, "[%.9g,%.9g,%.9g,%.9g]",
                            qEff4[0], qEff4[1], qEff4[2], qEff4[3]));
                        if (k < 8) samplesSb.append(",");
                    }
                    samplesSb.append("]}");
                }
            }
            samplesSb.append("]");
            sb.append("    {\"samples\": ").append(samplesSb).append("}").append(c + 1 < nCases ? ",\n" : "\n");
        }
        sb.append("  ]\n}\n");
        try (FileWriter fw = new FileWriter(outPath)) { fw.write(sb.toString()); }
    }

    // -----------------------------------------------------------------------
    // 10. SessionShiftDetector
    // -----------------------------------------------------------------------
    static void runSsd(String inPath, String outPath) throws Exception {
        ByteBuffer bb = readLE(inPath);
        int nCases = bb.getInt();
        StringBuilder sb = new StringBuilder();
        sb.append("{\n  \"cases\": [\n");
        for (int c = 0; c < nCases; c++) {
            int nFrames = bb.getInt();
            double thrDeg = bb.getDouble();
            double horS = bb.getDouble();
            SessionShiftDetector det = new SessionShiftDetector(thrDeg, horS);
            float[] hmdPos = new float[3];
            float[] hmdRot = new float[4];
            float[] bodyRots = new float[28];
            boolean[] bodyValid = new boolean[7];
            float[] bodyAges = new float[7];
            for (int f = 0; f < nFrames; f++) {
                double nowSec = bb.getDouble();
                for (int i = 0; i < 3; i++) hmdPos[i] = bb.getFloat();
                for (int i = 0; i < 4; i++) hmdRot[i] = bb.getFloat();
                boolean hmdValid = bb.get() != 0;
                for (int i = 0; i < 28; i++) bodyRots[i] = bb.getFloat();
                for (int i = 0; i < 7; i++) bodyValid[i] = bb.get() != 0;
                boolean hasWaist = bb.get() != 0;
                double hmdAgeMs = bb.getDouble();
                for (int i = 0; i < 7; i++) bodyAges[i] = bb.getFloat();
                boolean pauseTracking = bb.get() != 0;
                boolean hmdStabilizing = bb.get() != 0;
                det.ingestSample(nowSec, hmdPos, hmdRot, hmdValid, bodyRots, bodyValid,
                    hasWaist, hmdAgeMs, bodyAges, pauseTracking, hmdStabilizing);
            }
            SessionShiftDetector.ShiftSnapshot snapPre = det.snapshot();
            SessionShiftDetector.ShiftSnapshot snapEval = det.evaluateWindowNow();
            sb.append("    {\"pre\": ").append(ssdSnapJson(snapPre));
            sb.append(", \"eval\": ").append(ssdSnapJson(snapEval)).append("}");
            sb.append(c + 1 < nCases ? ",\n" : "\n");
        }
        sb.append("  ]\n}\n");
        try (FileWriter fw = new FileWriter(outPath)) { fw.write(sb.toString()); }
    }

    static String ssdSnapJson(SessionShiftDetector.ShiftSnapshot s) {
        return String.format(Locale.US,
            "{\"shiftDetected\":%b,\"maxShiftDeg\":%.12g,\"dominantCue\":\"%s\",\"dismissed\":%b,\"evaluated\":%b," +
            "\"torWalkDeg\":%.12g,\"interTorDeg\":%.12g,\"locHingeDeg\":%.12g,\"yrHingeDeg\":%.12g," +
            "\"tLocoS\":%.12g,\"activeElapsedS\":%.12g,\"locoFound\":%b,\"thresholdDeg\":%.12g,\"windowHorizonS\":%.12g}",
            s.getShiftDetected(), s.getMaxShiftDeg(), s.getDominantCue(), s.getDismissed(), s.getEvaluated(),
            s.getTorWalkDeg(), s.getInterTorDeg(), s.getLocHingeDeg(), s.getYrHingeDeg(),
            s.getTLocoS(), s.getActiveElapsedS(), s.getLocoFound(), s.getThresholdDeg(), s.getWindowHorizonS());
    }

    public static void main(String[] args) throws Exception {
        initReflection();
        String mode = args[0];
        if ("sig28".equals(mode)) runSig28(args[1], args[2]);
        else if ("spine".equals(mode)) runSpine(args[1], args[2]);
        else if ("spine_skel".equals(mode)) runSpineSkel(args[1], args[2]);
        else if ("recenter".equals(mode)) runRecenter(args[1], args[2]);
        else if ("polarity".equals(mode)) runPolarity(args[1], args[2]);
        else if ("tiny_ori".equals(mode)) runTinyOri(args[1], args[2], args[3]);
        else if ("seated_real".equals(mode)) runSeated(args[1], args[2], false);
        else if ("seated_synth".equals(mode)) runSeated(args[1], args[2], true);
        else if ("otpe".equals(mode)) runOtpe(args[1], args[2]);
        else if ("ahr".equals(mode)) runAhr(args[1], args[2], args[3]);
        else if ("om".equals(mode)) runOm(args[1], args[2], args[3]);
        else if ("hdf".equals(mode)) runHdf(args[1], args[2]);
        else if ("ssd".equals(mode)) runSsd(args[1], args[2]);
        else throw new IllegalArgumentException("Unknown mode: " + mode);
    }
}
"""


# ---------------------------------------------------------------------------
# Session-Scoped Fixtures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KotlinOracleRunner:
    java_exe: pathlib.Path
    jar_path: pathlib.Path
    oracle_dir: pathlib.Path

    def run(self, mode: str, *args: str | pathlib.Path) -> None:
        cp = f"{self.oracle_dir}{os.pathsep}{self.jar_path}"
        cmd = [
            str(self.java_exe),
            "-Xmx1g",
            "-cp",
            cp,
            "OnlineCoreKotlinOracle",
            mode,
            *(str(a) for a in args),
        ]
        res = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if res.returncode != 0:
            raise AssertionError(
                f"Kotlin oracle mode={mode} failed (rc={res.returncode}):\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )


@pytest.fixture(scope="session")
def kotlin_oracle(tmp_path_factory: pytest.TempPathFactory) -> KotlinOracleRunner:
    jar_path = _resolve_jar_path()
    jdk_home = _resolve_jdk_home()
    if jar_path is None:
        pytest.skip("slimevr.jar not found (set SHARK_PY_JAR_PATH)")
    if jdk_home is None:
        pytest.skip("JDK 17+ not found (set SHARK_PY_JDK_HOME or JAVA_HOME)")

    exe_suffix = ".exe" if os.name == "nt" else ""
    javac_exe = jdk_home / "bin" / f"javac{exe_suffix}"
    java_exe = jdk_home / "bin" / f"java{exe_suffix}"

    oracle_dir = tmp_path_factory.mktemp("kotlin_online_oracle")
    java_src = oracle_dir / "OnlineCoreKotlinOracle.java"
    java_src.write_text(_ONLINE_CORE_ORACLE_JAVA, encoding="ascii")

    res = subprocess.run(
        [str(javac_exe), "-cp", str(jar_path), str(java_src)],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if res.returncode != 0:
        raise AssertionError(
            f"Failed to compile OnlineCoreKotlinOracle.java:\n{res.stderr}"
        )
    return KotlinOracleRunner(java_exe=java_exe, jar_path=jar_path, oracle_dir=oracle_dir)


@pytest.fixture(scope="session")
def rec_023041() -> tuple[np.ndarray, np.ndarray]:
    rdir = _resolve_recordings_dir()
    if rdir is None:
        pytest.skip("Recordings directory not found (set SHARK_PY_RECORDINGS_DIR)")
    p = rdir / "rec_2026-11-30_023041.slimebin"
    if not p.is_file():
        pytest.skip(f"Missing capture: {p.name}")
    rec = load_slimebin(p)
    data = rec.records
    t_s = (data["nano_time"].astype(np.int64) - int(data["nano_time"][0])) * 1e-9
    return data, t_s


@pytest.fixture(scope="session")
def rec_065729() -> tuple[np.ndarray, np.ndarray]:
    rdir = _resolve_recordings_dir()
    if rdir is None:
        pytest.skip("Recordings directory not found (set SHARK_PY_RECORDINGS_DIR)")
    p = rdir / "rec_2026-11-27_065729.slimebin"
    if not p.is_file():
        pytest.skip(f"Missing capture: {p.name}")
    rec = load_slimebin(p)
    data = rec.records
    t_s = (data["nano_time"].astype(np.int64) - int(data["nano_time"][0])) * 1e-9
    return data, t_s


@pytest.fixture(scope="session")
def tiny_ori_weights_path() -> pathlib.Path:
    p = _resolve_weights_path()
    if p is None:
        pytest.skip("auto_heading_ori_weights.bin not found (set SHARK_PY_WEIGHTS_PATH)")
    return p


@pytest.fixture(scope="session")
def cmu_143_04_bvh() -> pathlib.Path:
    cdir = _resolve_cmu_dir()
    if cdir is None:
        pytest.skip("CMU MoCap directory not found (set SHARK_PY_CMU_DIR)")
    p = cdir / "143" / "143_04.bvh"
    if not p.is_file():
        pytest.skip(f"Missing CMU clip: {p}")
    return p


# ---------------------------------------------------------------------------
# Pure-NumPy/SciPy Math & CMU BVH Helpers (Zero torch imports)
# ---------------------------------------------------------------------------


def _euler_yxz_to_quat_wxyz(
    yaw_deg: float, pitch_deg: float, roll_deg: float
) -> tuple[float, float, float, float]:
    hy = math.radians(yaw_deg) * 0.5
    hp = math.radians(pitch_deg) * 0.5
    hr = math.radians(roll_deg) * 0.5
    cy, sy = math.cos(hy), math.sin(hy)
    cp, sp = math.cos(hp), math.sin(hp)
    cr, sr = math.cos(hr), math.sin(hr)
    w = cy * cp * cr + sy * sp * sr
    x = cy * sp * cr + sy * cp * sr
    y = sy * cp * cr - cy * sp * sr
    z = cy * cp * sr - sy * sp * cr
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return (w / n, x / n, y / n, z / n)


def _quat_wxyz_to_mat3(w: float, x: float, y: float, z: float) -> list[float]:
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    xw, yw, zw = x * w, y * w, z * w
    return [
        1.0 - 2.0 * (yy + zz), 2.0 * (xy - zw), 2.0 * (xz + yw),
        2.0 * (xy + zw), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - xw),
        2.0 * (xz - yw), 2.0 * (yz + xw), 1.0 - 2.0 * (xx + yy),
    ]


def _quat_mul_wxyz(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _quat_mul_xyzw(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _quat_from_axis_angle_xyzw(
    ax: float, ay: float, az: float, rad: float
) -> tuple[float, float, float, float]:
    s = math.sin(0.5 * rad)
    c = math.cos(0.5 * rad)
    return (ax * s, ay * s, az * s, c)


def _rot_vec_by_quat_inv_wxyz(
    q_wxyz: tuple[float, float, float, float], v: tuple[float, float, float]
) -> tuple[float, float, float]:
    m = _quat_wxyz_to_mat3(*q_wxyz)
    vx, vy, vz = v
    return (
        m[0] * vx + m[3] * vy + m[6] * vz,
        m[1] * vx + m[4] * vy + m[7] * vz,
        m[2] * vx + m[5] * vy + m[8] * vz,
    )


def _quat_ang_deg_wxyz(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    na = math.sqrt(sum(v * v for v in a))
    nb = math.sqrt(sum(v * v for v in b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    aw, ax, ay, az = (v / na for v in a)
    bw, bx, by, bz = (v / nb for v in b)
    rw = abs(aw * bw + ax * bx + ay * by + az * bz)
    rx = aw * bx - ax * bw - ay * bz + az * by
    ry = aw * by + ax * bz - ay * bw - az * bx
    rz = aw * bz - ax * by + ay * bx - az * bw
    return 2.0 * math.degrees(math.atan2(math.sqrt(rx * rx + ry * ry + rz * rz), rw))


def _max_list_diff(a: Any, b: Any) -> float:
    return max(abs(float(x) - float(y)) for x, y in zip(a, b))


def _measure_bone_lengths(skel: HumanSkeleton) -> dict[Any, float]:
    lens: dict[Any, float] = {}
    for b in skel.allHumanBones:
        p = b.getPosition()
        t = b.getTailPosition()
        dx, dy, dz = t.x - p.x, t.y - p.y, t.z - p.z
        lens[b.boneType] = math.sqrt(dx * dx + dy * dy + dz * dz)
    return lens


def _load_cmu_120hz_bvh_clean(
    bvh_path: pathlib.Path,
) -> tuple[list[float], float, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy/SciPy 120 Hz CMU BVH parser & rigid-body acceleration synthesizer."""
    lines = bvh_path.read_text(encoding="utf-8", errors="ignore").splitlines(keepends=True)
    joints: list[dict[str, Any]] = []
    stack: list[int] = []
    chan_cursor = 0
    frame_time = 1.0 / 120.0
    motion_idx = 0
    for idx, raw in enumerate(lines):
        s = raw.strip()
        if s.startswith("ROOT ") or s.startswith("JOINT "):
            parent = stack[-1] if stack else -1
            joints.append(
                {
                    "name": s.split()[1],
                    "parent": parent,
                    "offset": np.zeros(3, dtype=np.float64),
                    "channels": [],
                    "ch_start": chan_cursor,
                }
            )
            stack.append(len(joints) - 1)
        elif s.startswith("End Site"):
            stack.append(-999)
        elif s.startswith("OFFSET "):
            if stack and stack[-1] >= 0:
                joints[stack[-1]]["offset"] = np.array(
                    [float(x) for x in s.split()[1:4]], dtype=np.float64
                )
        elif s.startswith("CHANNELS "):
            parts = s.split()
            nch = int(parts[1])
            joints[stack[-1]]["channels"] = parts[2 : 2 + nch]
            joints[stack[-1]]["ch_start"] = chan_cursor
            chan_cursor += nch
        elif s == "}":
            if stack:
                stack.pop()
        elif s.startswith("Frame Time:"):
            frame_time = float(s.split(":")[1].strip())
            motion_idx = idx + 1
            break

    arr = np.fromstring("".join(lines[motion_idx:]), sep=" ", dtype=np.float64)
    n_tot = arr.size // chan_cursor
    arr = arr[: n_tot * chan_cursor].reshape(n_tot, chan_cursor)[1:]  # drop T-pose frame 0
    dt = 1.0 / 120.0 if abs(frame_time - 1.0 / 120.0) < 1e-4 else float(frame_time)

    cmu_to_m = (1.0 / 0.45) * 0.0254
    needed_names = [
        "Hips", "Spine", "Spine1", "Neck1", "Head",
        "LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg", "LeftFoot", "RightFoot",
        "LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand",
    ]
    n2i = {j["name"]: i for i, j in enumerate(joints)}
    needed: set[int] = set()
    for nm in needed_names:
        cur = n2i[nm]
        while cur >= 0:
            needed.add(cur)
            cur = joints[cur]["parent"]

    t_len = len(arr)
    w_rot: dict[int, np.ndarray] = {}
    w_pos: dict[int, np.ndarray] = {}
    for jid in sorted(needed):
        j = joints[jid]
        par = j["parent"]
        chs = j["channels"]
        c0 = j["ch_start"]
        has_pos = len(chs) == 6
        if par < 0:
            pos = arr[:, c0 : c0 + 3] * cmu_to_m if has_pos else np.zeros((t_len, 3))
        else:
            if has_pos:
                pos = w_pos[par] + np.einsum("nij,nj->ni", w_rot[par], arr[:, c0 : c0 + 3] * cmu_to_m)
            else:
                pos = w_pos[par] + np.einsum("nij,j->ni", w_rot[par], j["offset"] * cmu_to_m)
        rc0 = c0 + 3 if has_pos else c0
        rchs = chs[3:] if has_pos else chs
        if len(rchs) == 3:
            order = "".join(c[0].upper() for c in rchs)
            loc_r = SciRot.from_euler(order, arr[:, rc0 : rc0 + 3], degrees=True).as_matrix()
        else:
            loc_r = np.broadcast_to(np.eye(3, dtype=np.float64), (t_len, 3, 3)).copy()
        w_rot[jid] = loc_r if par < 0 else (w_rot[par] @ loc_r)
        w_pos[jid] = pos

    c_torso = np.diag([-1.0, 1.0, -1.0])
    c_larm = (
        np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        @ SciRot.from_euler("y", 25.0, degrees=True).as_matrix()
    )
    c_rarm = (
        np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        @ SciRot.from_euler("y", -25.0, degrees=True).as_matrix()
    )

    def leg_align(off: np.ndarray) -> np.ndarray:
        nrm = float(np.linalg.norm(off))
        if nrm < 1e-8:
            return c_torso.copy()
        y = -off / nrm
        z0 = np.array([0.0, 0.0, -1.0])
        z = z0 - np.dot(z0, y) * y
        zn = float(np.linalg.norm(z))
        if zn < 1e-8:
            return c_torso.copy()
        z /= zn
        x = np.cross(y, z)
        return np.stack([x, y, z], axis=-1)

    role_map = [
        ("Hips", c_torso),
        ("Spine", c_torso),
        ("Spine1", c_torso),
        ("LeftUpLeg", leg_align(joints[n2i["LeftLeg"]]["offset"])),
        ("RightUpLeg", leg_align(joints[n2i["RightLeg"]]["offset"])),
        ("LeftLeg", leg_align(joints[n2i["LeftFoot"]]["offset"])),
        ("RightLeg", leg_align(joints[n2i["RightFoot"]]["offset"])),
        ("LeftArm", c_larm),
        ("RightArm", c_rarm),
    ]
    nat_map = [("Head", c_torso), ("LeftHand", c_larm), ("RightHand", c_rarm)]
    seg_r_raw = np.stack([w_rot[n2i[nm]] @ c for nm, c in role_map], axis=1)
    seg_p_raw = np.stack([w_pos[n2i[nm]] for nm, _ in role_map], axis=1)
    nat_r_raw = np.stack([w_rot[n2i[nm]] @ c for nm, c in nat_map], axis=1)
    nat_p_raw = np.stack([w_pos[n2i[nm]] for nm, _ in nat_map], axis=1)

    sos = butter(4, 16.0, btype="low", fs=1.0 / dt, output="sos")

    def smooth_r(r_arr: np.ndarray) -> np.ndarray:
        out = np.empty_like(r_arr)
        for k in range(r_arr.shape[1]):
            q = SciRot.from_matrix(r_arr[:, k]).as_quat()
            for i in range(1, len(q)):
                if float(np.dot(q[i], q[i - 1])) < 0.0:
                    q[i:] *= -1.0
            qf = sosfiltfilt(sos, q, axis=0)
            qf /= np.maximum(np.linalg.norm(qf, axis=-1, keepdims=True), 1e-12)
            out[:, k] = SciRot.from_quat(qf).as_matrix()
        return out

    seg_p = sosfiltfilt(sos, seg_p_raw, axis=0)
    nat_p = sosfiltfilt(sos, nat_p_raw, axis=0)
    seg_r = smooth_r(seg_r_raw)
    nat_r = smooth_r(nat_r_raw)

    # Central 2nd derivative of joint position + body omega/alpha sensor transport
    a_joint_w = np.zeros_like(seg_p)
    a_joint_w[1:-1] = (seg_p[2:] - 2.0 * seg_p[1:-1] + seg_p[:-2]) / (dt * dt)
    a_joint_w[0] = a_joint_w[1]
    a_joint_w[-1] = a_joint_w[-2]

    d_r = np.einsum("tnji,tnjk->tnik", seg_r[:-1], seg_r[1:])
    rv = SciRot.from_matrix(d_r.reshape(-1, 3, 3)).as_rotvec().reshape(t_len - 1, 9, 3) / dt
    w_body = np.zeros((t_len, 9, 3), dtype=np.float64)
    w_body[1:-1] = 0.5 * (rv[:-1] + rv[1:])
    w_body[0] = rv[0]
    w_body[-1] = rv[-1]
    alpha_body = np.zeros_like(w_body)
    alpha_body[1:-1] = (w_body[2:] - w_body[:-2]) / (2.0 * dt)

    sensor_off = np.array(
        [
            [0.000, 0.000, -0.100],
            [0.000, 0.060, -0.100],
            [0.000, 0.140, -0.110],
            [0.000, -0.280, -0.070],
            [0.000, -0.280, -0.070],
            [-0.045, -0.320, -0.045],
            [0.045, -0.320, -0.045],
            [-0.050, -0.140, 0.000],
            [0.050, -0.140, 0.000],
        ],
        dtype=np.float64,
    )
    a_joint_b = np.einsum("tnji,tnj->tni", seg_r, a_joint_w)
    a_sens_b = (
        a_joint_b
        + np.cross(alpha_body, sensor_off[None, :, :])
        + np.cross(w_body, np.cross(w_body, sensor_off[None, :, :]))
    )
    aw_world = np.einsum("tnij,tnj->tni", seg_r, a_sens_b)

    sl = slice(15, -15)
    seg_r = seg_r[sl]
    nat_r = nat_r[sl]
    nat_p = nat_p[sl]
    aw_world = aw_world[sl]
    n_out = len(seg_r)
    q_seg = SciRot.from_matrix(seg_r.reshape(-1, 3, 3)).as_quat().reshape(n_out, 9, 4).astype(np.float32)
    q_nat = SciRot.from_matrix(nat_r.reshape(-1, 3, 3)).as_quat().reshape(n_out, 3, 4).astype(np.float32)
    v_nat = np.concatenate([nat_p.astype(np.float32), q_nat], axis=-1)

    jmap = {j["name"]: j for j in joints}
    l_ch = float(np.linalg.norm(jmap["Neck1"]["offset"] * cmu_to_m))
    l_nk = float(np.linalg.norm(jmap["Head"]["offset"] * cmu_to_m))
    l_wa = float(np.linalg.norm(jmap["Spine"]["offset"] * cmu_to_m))
    l_th = float(np.median(np.linalg.norm(w_pos[n2i["LeftLeg"]] - w_pos[n2i["LeftUpLeg"]], axis=-1)))
    l_sh = float(np.median(np.linalg.norm(w_pos[n2i["LeftFoot"]] - w_pos[n2i["LeftLeg"]], axis=-1)))
    l_ua = float(np.median(np.linalg.norm(w_pos[n2i["LeftForeArm"]] - w_pos[n2i["LeftArm"]], axis=-1)))
    props12 = [0.0, l_nk, 0.5 * l_ch, 0.5 * l_ch, l_wa, 0.05, 0.26, 0.35, 0.05, l_th, l_sh, l_ua]
    return props12, dt, q_seg, v_nat, aw_world


# ---------------------------------------------------------------------------
# 1. AnalyticalSmoothSpine (Sig28 + stepDirect 9T/6T + live HumanSkeleton)
# ---------------------------------------------------------------------------


def test_analytical_smooth_spine_kotlin_parity(
    kotlin_oracle: KotlinOracleRunner,
    rec_023041: tuple[np.ndarray, np.ndarray],
    rec_065729: tuple[np.ndarray, np.ndarray],
    tmp_path: pathlib.Path,
) -> None:
    d023041, t023041 = rec_023041
    d065729, t065729 = rec_065729

    # 1a. Sig28 scalar & batch (<= 1e-12 rad)
    rng = np.random.default_rng(20261203)
    n_sig = 200
    r_hmd_all = np.empty((n_sig, 9), dtype=np.float64)
    r_sl_all = np.empty((n_sig, 27), dtype=np.float64)
    buf = bytearray(struct.pack("<i", n_sig))
    for i in range(n_sig):
        frac = i / max(1, n_sig - 1)
        yaw = float(rng.uniform(-180.0, 180.0))
        hp_p = -10.0 + 55.0 * frac + float(rng.uniform(-8.0, 8.0))
        wa_p = hp_p + float(rng.uniform(-10.0, 30.0))
        ch_p = wa_p + float(rng.uniform(-10.0, 45.0))
        hd_p = ch_p - float(rng.uniform(-15.0, 50.0))
        r_hmd = _quat_wxyz_to_mat3(
            *_euler_yxz_to_quat_wxyz(yaw + float(rng.uniform(-25, 25)), hd_p, float(rng.uniform(-20, 20)))
        )
        r_hp = _quat_wxyz_to_mat3(*_euler_yxz_to_quat_wxyz(yaw, hp_p, float(rng.uniform(-15, 15))))
        r_wa = _quat_wxyz_to_mat3(
            *_euler_yxz_to_quat_wxyz(yaw + float(rng.uniform(-10, 10)), wa_p, float(rng.uniform(-15, 15)))
        )
        r_ch = _quat_wxyz_to_mat3(
            *_euler_yxz_to_quat_wxyz(yaw + float(rng.uniform(-15, 15)), ch_p, float(rng.uniform(-15, 15)))
        )
        r_hmd_all[i] = r_hmd
        r_sl_all[i] = r_hp + r_wa + r_ch
        buf.extend(struct.pack("<9d27d", *r_hmd, *(r_hp + r_wa + r_ch)))

    sig_in = tmp_path / "sig28_in.bin"
    sig_out = tmp_path / "sig28_out.bin"
    sig_in.write_bytes(buf)
    kotlin_oracle.run("sig28", sig_in, sig_out)

    ko_b = sig_out.read_bytes()
    assert struct.unpack_from("<i", ko_b, 0)[0] == n_sig
    k_out = np.frombuffer(ko_b, dtype="<f8", offset=4).reshape(n_sig, 4)

    out4 = [0.0, 0.0, 0.0, 0.0]
    p_scalar = np.empty((n_sig, 4), dtype=np.float64)
    for i in range(n_sig):
        Sig28.computeRawDeltasRad(r_hmd_all[i], r_sl_all[i], out4)
        p_scalar[i] = out4
    p_batch = Sig28.computeRawDeltasRadBatch(r_hmd_all, r_sl_all)
    assert float(np.max(np.abs(p_scalar - k_out))) <= 1e-12
    assert float(np.max(np.abs(p_batch - k_out))) <= 1e-12

    # 1b. stepDirect + FloorDamper + M2c (9T & 6T) on real 023041 5s + active bend + 065729 bend
    idx1 = np.flatnonzero((t023041 >= 0.0) & (t023041 <= 5.0))
    idx2 = np.flatnonzero((t023041 >= 700.0) & (t023041 <= 708.0))
    idx3 = np.flatnonzero((t065729 >= 640.0) & (t065729 <= 648.0))
    slices = [(d023041, t023041, idx1), (d023041, t023041, idx2), (d065729, t065729, idx3)]

    sp_buf = bytearray(struct.pack("<i", len(slices)))
    parsed_slices: list[list[tuple[float, Vector3, Quaternion, list[Quaternion]]]] = []
    for d, t, idxs in slices:
        sp_buf.extend(struct.pack("<i", len(idxs)))
        frames = []
        for k_i, idx in enumerate(idxs):
            dt_s = float(t[idx] - t[idxs[k_i - 1]]) if k_i > 0 else 0.006
            dt_s = max(0.0005, min(0.10, dt_s))
            p = d["native"]["pos"][idx, 0]
            qh = d["native"]["rot"][idx, 0]
            qimu = d["imu"]["adj_rot"][idx, :7]
            px, py, pz = float(np.float32(p[0])), float(np.float32(p[1])), float(np.float32(p[2]))
            hw, hx, hy, hz = (
                float(np.float32(qh[3])),
                float(np.float32(qh[0])),
                float(np.float32(qh[1])),
                float(np.float32(qh[2])),
            )
            sp_buf.extend(struct.pack("<d3f4f", dt_s, px, py, pz, hw, hx, hy, hz))
            q7 = []
            for j in range(7):
                q = qimu[j]
                qw, qx, qy, qz = (
                    float(np.float32(q[3])),
                    float(np.float32(q[0])),
                    float(np.float32(q[1])),
                    float(np.float32(q[2])),
                )
                sp_buf.extend(struct.pack("<4f", qw, qx, qy, qz))
                q7.append(Quaternion(qw, qx, qy, qz))
            frames.append((dt_s, Vector3(px, py, pz), Quaternion(hw, hx, hy, hz), q7))
        parsed_slices.append(frames)

    sp_in = tmp_path / "spine_in.bin"
    sp_out = tmp_path / "spine_out.bin"
    sp_in.write_bytes(sp_buf)
    kotlin_oracle.run("spine", sp_in, sp_out)

    ko_sp = sp_out.read_bytes()
    off_k = 0
    assert struct.unpack_from("<i", ko_sp, off_k)[0] == len(slices)
    off_k += 4
    max_delta_diff = 0.0
    max_wsm_diff = 0.0
    max_fg_diff = 0.0
    peak_wsm = 0.0
    for frames in parsed_slices:
        n_f = struct.unpack_from("<i", ko_sp, off_k)[0]
        off_k += 4
        assert n_f == len(frames)
        for m6 in (False, True):
            sp = AnalyticalSmoothSpine()
            q16_p = [0.0] * 16
            for dt_s, p, qh, q7 in frames:
                d_p = sp.stepDirect(p, qh, q7, dt_s, True, True, 0.0, m6, None)
                sp.copyLastSolvedQuats(q16_p)
                d_k = struct.unpack_from("<12f", ko_sp, off_k); off_k += 48
                fg_k = struct.unpack_from("<f", ko_sp, off_k)[0]; off_k += 4
                wsm_k = struct.unpack_from("<d", ko_sp, off_k)[0]; off_k += 8
                sy_k = struct.unpack_from("<f", ko_sp, off_k)[0]; off_k += 4
                q16_k = struct.unpack_from("<16d", ko_sp, off_k); off_k += 128

                peak_wsm = max(peak_wsm, wsm_k)
                max_delta_diff = max(max_delta_diff, max(abs(d_p[c] - d_k[c]) for c in range(12)))
                max_fg_diff = max(max_fg_diff, abs(sp.floorTransitionGain - fg_k))
                max_wsm_diff = max(max_wsm_diff, abs(sp.getWsmForTest() - wsm_k))
                assert abs(sp.getStandingHmdYForTest() - sy_k) <= 1e-5
                for b in range(4):
                    assert _quat_ang_deg_wxyz(
                        tuple(q16_p[b * 4 : (b + 1) * 4]),
                        tuple(q16_k[b * 4 : (b + 1) * 4]),
                    ) <= 1e-4

    assert peak_wsm > 0.9, "Active bend slices must excite smooth-spine wSm > 0.9"
    assert max_delta_diff <= 1e-6
    assert max_fg_diff <= 1e-6
    assert max_wsm_diff <= 1e-6

    # 1c. Live HumanSkeleton with non-zero SKELETON_OFFSET (0.05 m), chestTrackerBone.setRotation()
    idxs_sk = idx2[::5][:200]
    sk_buf = bytearray(struct.pack("<i", len(idxs_sk)))
    t_base_ns = 1_000_000_000_000
    sk_frames = []
    for idx in idxs_sk:
        now_ns = t_base_ns + int(round((t023041[idx] - t023041[idxs_sk[0]]) * 1e9))
        p = d023041["native"]["pos"][idx, 0]
        qh = d023041["native"]["rot"][idx, 0]
        qimu = d023041["imu"]["adj_rot"][idx, :7]
        px, py, pz = float(np.float32(p[0])), float(np.float32(p[1])), float(np.float32(p[2]))
        hw, hx, hy, hz = (
            float(np.float32(qh[3])),
            float(np.float32(qh[0])),
            float(np.float32(qh[1])),
            float(np.float32(qh[2])),
        )
        sk_buf.extend(struct.pack("<q3f4f", now_ns, px, py, pz, hw, hx, hy, hz))
        q7 = []
        for j in range(7):
            q = qimu[j]
            qw, qx, qy, qz = (
                float(np.float32(q[3])),
                float(np.float32(q[0])),
                float(np.float32(q[1])),
                float(np.float32(q[2])),
            )
            sk_buf.extend(struct.pack("<4f", qw, qx, qy, qz))
            q7.append(Quaternion(qw, qx, qy, qz))
        sk_frames.append((now_ns, Vector3(px, py, pz), Quaternion(hw, hx, hy, hz), q7))

    sk_in = tmp_path / "spine_skel_in.bin"
    sk_out = tmp_path / "spine_skel_out.bin"
    sk_in.write_bytes(sk_buf)
    kotlin_oracle.run("spine_skel", sk_in, sk_out)

    ko_sk = sk_out.read_bytes()
    off_sk = 0
    assert struct.unpack_from("<i", ko_sk, off_sk)[0] == len(sk_frames)
    off_sk += 4
    chest_off_k = struct.unpack_from("<4f", ko_sk, off_sk)
    off_sk += 16

    head = Tracker(
        id=0, name="head", displayName="head", trackerPosition=TrackerPosition.HEAD,
        hasPosition=True, hasRotation=True, isHmd=True, trackRotDirection=False,
    )
    head.status = TrackerStatus.OK
    imu_pos = [
        TrackerPosition.HIP, TrackerPosition.WAIST, TrackerPosition.CHEST,
        TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG,
        TrackerPosition.LEFT_LOWER_LEG, TrackerPosition.RIGHT_LOWER_LEG,
    ]
    imus = []
    for j in range(7):
        tr = Tracker(
            id=j + 1, name=f"imu{j}", displayName=f"imu{j}", trackerPosition=imu_pos[j],
            hasRotation=True, imuType=IMUType.BMI270, allowReset=True, trackRotDirection=False,
        )
        tr.status = TrackerStatus.OK
        imus.append(tr)
    hpm = HumanPoseManager(trackers=[head] + imus)
    hpm.setOffset(SkeletonConfigOffsets.SKELETON_OFFSET, 0.05)
    hpm.updateNodeOffsetsInSkeleton()
    skel = hpm.skeleton
    assert skel is not None
    sp_live = AnalyticalSmoothSpine(skel)

    class _SpineOnlyIkMgr:
        def __init__(self, spine: AnalyticalSmoothSpine) -> None:
            self.analyticalSpine = spine
            self.hmdRecenterGuard = None
        def isTrackerControlledByShark(self, t: Any) -> bool: return False
        def getDownstreamYawRadForTracker(self, t: Any) -> float: return 0.0
        def shouldPauseStockStayAligned(self) -> bool: return False
        def preUpdatePose(self, t_ns: int) -> None: pass
        def applyAutoHeadingDownstream(self, t_ns: int) -> None: pass
        def applySpineIk(self, t_ns: int) -> None: self.analyticalSpine.update(t_ns)
        def didSpineIkModifyBones(self) -> bool: return self.analyticalSpine.didSpineIkModifyBones()
        def postUpdatePose(self, t_ns: int) -> None: pass

    skel.ikHeadingManager = _SpineOnlyIkMgr(sp_live)
    c_off_p = skel.chestTrackerBone.rotationOffset
    assert _quat_ang_deg_wxyz((c_off_p.w, c_off_p.x, c_off_p.y, c_off_p.z), chest_off_k) < 1e-4

    mod_count = 0
    max_stretch_mm = 0.0
    for now_ns, p, qh, q7 in sk_frames:
        head.setPosition(p)
        head.setRotation(qh)
        head.lastDataTickNs = now_ns
        for j in range(7):
            imus[j].setRotation(q7[j])
            imus[j].lastDataTickNs = now_ns
        skel.updatePose(now_ns)
        did_mod_p = 1 if sp_live.didSpineIkModifyBones() else 0
        mod_count += did_mod_p
        d12_p = [0.0] * 12
        sp_live.copyLatestDeltas(d12_p)

        did_mod_k = struct.unpack_from("<i", ko_sk, off_sk)[0]; off_sk += 4
        d12_k = struct.unpack_from("<12f", ko_sk, off_sk); off_sk += 48
        assert did_mod_p == did_mod_k
        assert max(abs(d12_p[c] - d12_k[c]) for c in range(12)) <= 1e-6

        for b in (
            skel.neckBone, skel.upperChestBone, skel.chestBone,
            skel.waistBone, skel.chestTrackerBone,
        ):
            qk = struct.unpack_from("<4f", ko_sk, off_sk); off_sk += 16
            gp = b.getGlobalRotation()
            assert _quat_ang_deg_wxyz((gp.w, gp.x, gp.y, gp.z), qk) <= 1e-3
            bp, bt = b.getPosition(), b.getTailPosition()
            dist = math.sqrt((bt.x - bp.x) ** 2 + (bt.y - bp.y) ** 2 + (bt.z - bp.z) ** 2)
            max_stretch_mm = max(max_stretch_mm, abs(dist - abs(b.length)) * 1000.0)

    assert mod_count > 100, "Spine IK must actively modify bones during bend slice"
    assert max_stretch_mm < 1e-4


# ---------------------------------------------------------------------------
# 2. HmdRecenterGuard (9-phase sequence)
# ---------------------------------------------------------------------------


def test_hmd_recenter_guard_kotlin_parity(
    kotlin_oracle: KotlinOracleRunner,
    tmp_path: pathlib.Path,
) -> None:
    ticks = []
    t_ns = 10_000_000_000
    hmd_yaw = 0.0
    hmd_pos = [0.0, 1.60, 0.0]
    imu_yaw = [0.0, 5.0, -5.0]

    def add_tick(
        dt_ns: int,
        *,
        conn: bool = True,
        has_vel: bool = True,
        age_ms: float = 2.0,
        pos: list[float] | None = None,
        yaw_deg: float | None = None,
        vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        nonlocal t_ns
        t_ns += dt_ns
        p = list(hmd_pos if pos is None else pos)
        y = hmd_yaw if yaw_deg is None else yaw_deg
        q = _euler_yxz_to_quat_wxyz(y, 2.0, -1.0)
        ldt = t_ns - int(round(age_ms * 1e6))
        im = [
            (i + 1, True, t_ns - 2_000_000, _euler_yxz_to_quat_wxyz(imu_yaw[i], 0.0, 0.0))
            for i in range(3)
        ]
        ticks.append((t_ns, conn, True, True, has_vel, ldt, p, q, list(vel), im))

    # Phase 1: steady live ticks @ 5 ms
    for k in range(20):
        hmd_pos[0] = 0.001 * k
        hmd_yaw = 0.05 * k
        add_tick(5_000_000, vel=(0.02 + 0.0001 * k, 0.0, 0.0))
    # Phase 2: clean +90 deg recenter
    hmd_yaw += 90.0
    hmd_pos[0] += 0.25
    add_tick(5_000_000, vel=(0.02, 0.0, 0.0))
    # Phase 3: 0.25 s debounce
    for k in range(55):
        hmd_pos[0] += 0.0008; hmd_yaw += 0.03
        add_tick(5_000_000, vel=(0.01 + 0.0002 * k, 0.0, 0.0))
    # Phase 4: 55 ms bit-identical freeze stall + jump -> STALL_HOLD
    fp, fy = list(hmd_pos), hmd_yaw
    for _ in range(11):
        add_tick(5_000_000, pos=fp, yaw_deg=fy, vel=(0.0, 0.0, 0.0))
    hmd_yaw += 45.0; hmd_pos[0] += 0.30
    add_tick(5_000_000, vel=(0.02, 0.0, 0.0))
    for k in range(55):
        hmd_pos[0] += 0.0008; hmd_yaw += 0.03
        add_tick(5_000_000, vel=(0.01 + 0.0002 * k, 0.0, 0.0))
    # Phase 5: 500 Hz 38 ms turning stall + jump -> STALL_HOLD
    fp, fy = list(hmd_pos), hmd_yaw
    for _ in range(19):
        for i in range(3):
            imu_yaw[i] += 14.0 / 19.0
        add_tick(2_000_000, pos=fp, yaw_deg=fy, vel=(0.0, 0.0, 0.0))
    hmd_yaw += 40.0; hmd_pos[0] += 0.25
    add_tick(2_000_000, vel=(0.02, 0.0, 0.0))
    for k in range(55):
        hmd_pos[0] += 0.0008; hmd_yaw += 0.03
        add_tick(5_000_000, vel=(0.01 + 0.0002 * k, 0.0, 0.0))
    # Phase 6: 260 ms pre-cut freeze + jump -> GLITCH_HOLD
    fp, fy = list(hmd_pos), hmd_yaw
    for _ in range(52):
        add_tick(5_000_000, pos=fp, yaw_deg=fy, vel=(0.0, 0.0, 0.0))
    hmd_yaw += 60.0; hmd_pos[0] += 0.35
    add_tick(5_000_000, vel=(0.02, 0.0, 0.0))
    for k in range(55):
        hmd_pos[0] += 0.0008; hmd_yaw += 0.03
        add_tick(5_000_000, vel=(0.01 + 0.0002 * k, 0.0, 0.0))
    # Phase 7: HMD lost (disconnected + stale) then return
    for _ in range(4):
        add_tick(5_000_000, conn=False)
    for _ in range(4):
        add_tick(5_000_000, conn=True, age_ms=75.0)
    hmd_yaw += 30.0
    add_tick(5_000_000, conn=True, age_ms=2.0, vel=(0.02, 0.0, 0.0))
    for k in range(55):
        hmd_pos[0] += 0.0008; hmd_yaw += 0.03
        add_tick(5_000_000, vel=(0.01 + 0.0002 * k, 0.0, 0.0))
    # Phase 8: Host stall (120 ms)
    hmd_pos[0] += 0.01; hmd_yaw += 1.0
    add_tick(120_000_000, vel=(0.02, 0.0, 0.0))
    for k in range(55):
        hmd_pos[0] += 0.0008; hmd_yaw += 0.03
        add_tick(5_000_000, vel=(0.01 + 0.0002 * k, 0.0, 0.0))
    # Phase 9: SteamVR dead-reckoning (bit-identical non-zero velocity >= 0.10 s)
    for _ in range(25):
        hmd_pos[0] += 0.5 * 0.005
        add_tick(5_000_000, vel=(0.5, -0.1, 0.2))

    buf = bytearray(struct.pack("<i", len(ticks)))
    for tn, conn, hp, hr, hv, ldt, p, q, v, im in ticks:
        flags = (1 if conn else 0) | (2 if hp else 0) | (4 if hr else 0) | (8 if hv else 0)
        buf.extend(
            struct.pack(
                "<qiq3f4f3fi",
                tn, flags, ldt, p[0], p[1], p[2], q[0], q[1], q[2], q[3], v[0], v[1], v[2], len(im),
            )
        )
        for tid, ic, ildt, iq in im:
            buf.extend(struct.pack("<iiq4f", tid, 1 if ic else 0, ildt, iq[0], iq[1], iq[2], iq[3]))

    rc_in = tmp_path / "recenter_in.bin"
    rc_out = tmp_path / "recenter_out.bin"
    rc_in.write_bytes(buf)
    kotlin_oracle.run("recenter", rc_in, rc_out)

    ko_b = rc_out.read_bytes()
    assert struct.unpack_from("<i", ko_b, 0)[0] == len(ticks)
    off_k = 4

    head = Tracker(
        id=0, name="head", displayName="head", trackerPosition=TrackerPosition.HEAD,
        hasPosition=True, hasRotation=True, allowVelocity=True, isHmd=True, trackRotDirection=False,
    )
    head.status = TrackerStatus.OK
    body = []
    for i, tp in enumerate((TrackerPosition.HIP, TrackerPosition.CHEST, TrackerPosition.WAIST)):
        t = Tracker(
            id=i + 1, name=f"imu{i}", displayName=f"imu{i}", trackerPosition=tp,
            hasRotation=True, imuType=IMUType.BMI270, allowReset=True, trackRotDirection=False,
        )
        t.status = TrackerStatus.OK
        body.append(t)

    guard = HmdRecenterGuard()
    ev_order = [Event.NONE, Event.RECENTER_SHIFT, Event.HMD_LOST, Event.STALL_HOLD, Event.GLITCH_HOLD]
    seen_events: set[Event] = set()
    max_dyaw_deg = 0.0
    max_shift_deg = 0.0
    max_yf_deg = 0.0

    in_raw = bytes(buf)
    off_i = 4
    hdr_sz = struct.calcsize("<qiq3f4f3fi")
    for _ in range(len(ticks)):
        now_ns, flags, ldt, px, py, pz, qw, qx, qy, qz, vx, vy, vz, n_imu = struct.unpack_from(
            "<qiq3f4f3fi", in_raw, off_i
        )
        off_i += hdr_sz
        head.status = TrackerStatus.OK if (flags & 1) != 0 else TrackerStatus.DISCONNECTED
        head.setPosition(Vector3(px, py, pz))
        head.setRotation(Quaternion(qw, qx, qy, qz))
        if (flags & 8) != 0:
            head.setVelocity(Vector3(vx, vy, vz))
        head.lastDataTickNs = ldt
        for j in range(n_imu):
            _, ic, ildt, iw, ix, iy, iz = struct.unpack_from("<iiq4f", in_raw, off_i)
            off_i += 32
            body[j].status = TrackerStatus.OK if ic != 0 else TrackerStatus.DISCONNECTED
            body[j].setRotation(Quaternion(iw, ix, iy, iz))
            body[j].lastDataTickNs = ildt

        ev = guard.update(head, body, now_ns)
        seen_events.add(ev)
        k_ev, k_stab, k_lost, k_dyaw, k_cnt, k_tot, kyfw, kyfx, kyfy, kyfz = struct.unpack_from(
            "<iiifqd4f", ko_b, off_k
        )
        off_k += 48

        assert ev_order.index(ev) == k_ev
        assert (1 if guard.isStabilizing else 0) == k_stab
        assert (1 if guard.isHmdLost else 0) == k_lost
        assert guard.recenterCount == k_cnt
        max_dyaw_deg = max(max_dyaw_deg, math.degrees(abs(guard.lastDeltaYawRad - k_dyaw)))
        max_shift_deg = max(max_shift_deg, abs(guard.totalShiftDeg - k_tot))
        yf = body[0].resetsHandler.yawFix
        max_yf_deg = max(max_yf_deg, _quat_ang_deg_wxyz((yf.w, yf.x, yf.y, yf.z), (kyfw, kyfx, kyfy, kyfz)))

    assert seen_events == set(ev_order), f"All 5 guard Event types must fire; got {seen_events}"
    assert max_dyaw_deg <= 1e-4
    assert max_shift_deg <= 1e-4
    assert max_yf_deg <= 1e-4


# ---------------------------------------------------------------------------
# 3. TrackerAccelPolarityMonitor (O_24 fault quarantine + Stage-2 + real 023041)
# ---------------------------------------------------------------------------


def test_tracker_accel_polarity_kotlin_parity(
    kotlin_oracle: KotlinOracleRunner,
    rec_023041: tuple[np.ndarray, np.ndarray],
    tmp_path: pathlib.Path,
) -> None:
    d023041, t023041 = rec_023041

    def build_synth_stream(fault_slot: int, fault_op: int, n_ticks: int) -> list[tuple[Any, ...]]:
        rows = []
        dt_s = 0.02
        t0_ns = 1_000_000_000
        base_yaws = [0.0, 15.0, -20.0, 30.0, -35.0, 40.0, -45.0, 60.0, -60.0]
        base_pitches = [5.0, -5.0, 8.0, 10.0, -8.0, 6.0, -6.0, 12.0, -12.0]
        base_rolls = [3.0, -4.0, 6.0, -5.0, 7.0, -3.0, 4.0, -8.0, 8.0]
        q_raw_list = [_euler_yxz_to_quat_wxyz(base_yaws[j], base_pitches[j], base_rolls[j]) for j in range(9)]
        q_wf_list = [_euler_yxz_to_quat_wxyz(-base_yaws[j], 0.0, 0.0) for j in range(9)]
        q_world_list = [_quat_mul_wxyz(q_wf_list[j], q_raw_list[j]) for j in range(9)]

        for i in range(n_ticks):
            t = i * dt_s
            now_ns = t0_ns + int(round(t * 1e9))
            amp = 1.0 if ((1.0 <= t <= 4.5) or (7.0 <= t <= 10.5) or (13.0 <= t <= 27.0)) else 0.0
            wx, wy, wz = 2.0 * math.pi * 1.1, 2.0 * math.pi * 1.4, 2.0 * math.pi * 0.9
            px = 0.06 * amp * math.sin(wx * t)
            py = 1.60 + 0.08 * amp * math.sin(wy * t)
            pz = 0.05 * amp * math.cos(wz * t)
            ax_w = -0.06 * amp * (wx ** 2) * math.sin(wx * t)
            ay_w = -0.08 * amp * (wy ** 2) * math.sin(wy * t)
            az_w = -0.05 * amp * (wz ** 2) * math.cos(wz * t)
            qr36, as27, qwf36 = [], [], []
            for j in range(9):
                ax_s, ay_s, az_s = _rot_vec_by_quat_inv_wxyz(q_world_list[j], (ax_w, ay_w, az_w))
                if j == fault_slot and fault_op == 2:
                    ax_s, ay_s, az_s = -ax_s, -ay_s, az_s
                qr, qwf = q_raw_list[j], q_wf_list[j]
                qr36.extend([qr[1], qr[2], qr[3], qr[0]])
                as27.extend([ax_s, ay_s, az_s])
                qwf36.extend([qwf[1], qwf[2], qwf[3], qwf[0]])
            rows.append((now_ns, [px, py, pz], [0.0, 0.0, 0.0, 1.0], 1, qr36, as27, 0x1FF, 0x1FF, qwf36, 0x1FF))
        return rows

    idx_real = np.flatnonzero((t023041 >= 0.0) & (t023041 <= 5.0))
    stream_real = []
    t0_ns = int(d023041["nano_time"][idx_real[0]])
    for idx in idx_real:
        now_ns = int(d023041["nano_time"][idx]) - t0_ns + 1_000_000_000
        p = d023041["native"]["pos"][idx, 0]
        qh = d023041["native"]["rot"][idx, 0]
        qr36, as27, qwf36 = [], [], []
        flags = int(d023041["flags"][idx])
        conn_mask = fresh_mask = 0
        for j in range(9):
            qr = d023041["imu"]["raw_rot"][idx, j]
            qa = d023041["imu"]["adj_rot"][idx, j]
            aw = d023041["imu"]["lin_acc"][idx, j]
            as_xyz = _rot_vec_by_quat_inv_wxyz(
                (float(qa[3]), float(qa[0]), float(qa[1]), float(qa[2])),
                (float(aw[0]), float(aw[1]), float(aw[2])),
            )
            qr36.extend([float(qr[0]), float(qr[1]), float(qr[2]), float(qr[3])])
            as27.extend(as_xyz)
            qwf = _quat_mul_wxyz(
                (float(qa[3]), float(qa[0]), float(qa[1]), float(qa[2])),
                (float(qr[3]), -float(qr[0]), -float(qr[1]), -float(qr[2])),
            )
            qwf36.extend([qwf[1], qwf[2], qwf[3], qwf[0]])
            if (flags >> (HR_FLAG_IMU_CONN_BASE + j)) & 1:
                conn_mask |= 1 << j
                if float(d023041["imu"]["age_ms"][idx, j]) <= 50.0:
                    fresh_mask |= 1 << j
        stream_real.append(
            (
                now_ns,
                [float(p[0]), float(p[1]), float(p[2])],
                [float(qh[0]), float(qh[1]), float(qh[2]), float(qh[3])],
                1, qr36, as27, fresh_mask, conn_mask, qwf36, fresh_mask,
            )
        )

    streams = [
        build_synth_stream(fault_slot=2, fault_op=2, n_ticks=1400),
        build_synth_stream(fault_slot=-1, fault_op=0, n_ticks=1000),
        stream_real,
    ]
    buf = bytearray(struct.pack("<i", len(streams)))
    for st in streams:
        buf.extend(struct.pack("<i", len(st)))
        for now_ns, ph3, qh4, hf, qr36, as27, fm, cm, qwf36, wfm in st:
            buf.extend(struct.pack("<q3d4di", now_ns, *ph3, *qh4, hf))
            buf.extend(struct.pack("<36d27dii36di", *qr36, *as27, fm, cm, *qwf36, wfm))

    pol_in = tmp_path / "polarity_in.bin"
    pol_out = tmp_path / "polarity_out.bin"
    pol_in.write_bytes(buf)
    kotlin_oracle.run("polarity", pol_in, pol_out)

    ko_b = pol_out.read_bytes()
    off_k = 0
    assert struct.unpack_from("<i", ko_b, off_k)[0] == len(streams)
    off_k += 4
    max_r0_diff = 0.0
    for s_idx, st in enumerate(streams):
        assert struct.unpack_from("<i", ko_b, off_k)[0] == len(st)
        off_k += 4
        mon = TrackerAccelPolarityMonitor()
        for now_ns, ph3, qh4, hf, qr36, as27, fm, cm, qwf36, wfm in st:
            p_chg = mon.ingestDirect(now_ns, ph3, qh4, hf != 0, qr36, as27, fm, cm, qwf36, wfm)
            k_chg, k_mask = struct.unpack_from("<ii", ko_b, off_k)
            off_k += 8
            assert p_chg == k_chg
            assert mon.accelTrustedMask == k_mask
            for j in range(9):
                k_stg, k_op, k_cand, k_r0 = struct.unpack_from("<iiid", ko_b, off_k)
                off_k += 20
                assert mon.getStage(j) == k_stg
                assert mon.getResolvedOp(j) == k_op
                assert mon.getCandidateOp(j) == k_cand
                p_r0 = mon.getLastIdentityCorr(j)
                assert math.isnan(p_r0) == math.isnan(k_r0)
                if not math.isnan(p_r0):
                    max_r0_diff = max(max_r0_diff, abs(p_r0 - k_r0))
        if s_idx == 0:
            # Slot 2 must resolve to op=2 (Rz(180)) with 0 neighbor contagion
            assert mon.getStage(2) == 2
            assert mon.getResolvedOp(2) == 2
            for j in range(9):
                if j != 2:
                    assert mon.getStage(j) == 0 and mon.getResolvedOp(j) == 0
        elif s_idx == 1:
            assert mon.accelTrustedMask == 0x1FF

    assert max_r0_diff <= 1e-12


# ---------------------------------------------------------------------------
# 4. TinyOri (exact 658,759 floats + FP32/FP64 + single-vs-batch + lazy torch)
# ---------------------------------------------------------------------------


def test_tiny_ori_weights_kotlin_parity_and_lazy_torch(
    kotlin_oracle: KotlinOracleRunner,
    rec_023041: tuple[np.ndarray, np.ndarray],
    tiny_ori_weights_path: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    assert AutoHeadingOriKotlinNet.EXPECTED_FLOATS == 658_759
    assert tiny_ori_weights_path.stat().st_size == 658_759 * 4

    d023041, t023041 = rec_023041
    idx_600 = np.clip(np.searchsorted(t023041, np.arange(600) * 0.2 + 10.0), 0, len(t023041) - 1)
    q_imu_600 = np.ascontiguousarray(d023041["imu"]["adj_rot"][idx_600], dtype="<f4")
    v_nat_600 = np.zeros((600, 3, 7), dtype="<f4")
    v_nat_600[:, :, :3] = d023041["native"]["pos"][idx_600]
    v_nat_600[:, :, 3:7] = d023041["native"]["rot"][idx_600]

    idx_150 = np.clip(np.searchsorted(t023041, np.arange(150) * 0.2 + 880.0), 0, len(t023041) - 1)
    q_imu_150 = np.ascontiguousarray(d023041["imu"]["adj_rot"][idx_150], dtype="<f4")
    v_nat_150 = np.zeros((150, 3, 7), dtype="<f4")
    v_nat_150[:, :, :3] = d023041["native"]["pos"][idx_150]
    v_nat_150[:, :, 3:7] = d023041["native"]["rot"][idx_150]

    cases = [
        (600, False, False, None, q_imu_600, v_nat_600),
        (600, True, True, None, q_imu_600, v_nat_600),
        (150, False, False, None, q_imu_150, v_nat_150),
        (150, False, True, [False, False, False, False, False, False, False, True, True], q_imu_150, v_nat_150),
    ]
    buf = bytearray(struct.pack("<i", len(cases)))
    for t_len, mh, dw, dm, qi, vn in cases:
        dm_bits = 0
        if dm is not None:
            for j, b in enumerate(dm):
                if b:
                    dm_bits |= 1 << j
        buf.extend(struct.pack("<iiii", t_len, 1 if mh else 0, 1 if dw else 0, dm_bits))
        buf.extend(qi.tobytes())
        buf.extend(vn.tobytes())

    to_in = tmp_path / "tiny_ori_in.bin"
    to_out = tmp_path / "tiny_ori_out.bin"
    to_in.write_bytes(buf)
    kotlin_oracle.run("tiny_ori", to_in, tiny_ori_weights_path, to_out)

    ko_b = to_out.read_bytes()
    off_k = 0
    assert struct.unpack_from("<i", ko_b, off_k)[0] == len(cases)
    off_k += 4

    net32 = AutoHeadingOriKotlinNet.load(tiny_ori_weights_path, dtype=np.float32)
    net64 = AutoHeadingOriKotlinNet.load(tiny_ori_weights_path, dtype=np.float64)
    single_600: list[InferenceResult] = []
    single_150: list[InferenceResult] = []

    for c_idx, (t_len, mh, dw, dm, qi, vn) in enumerate(cases):
        k_obs = np.array(struct.unpack_from("<9d", ko_b, off_k)); off_k += 72
        k_zf = np.array(struct.unpack_from("<9d", ko_b, off_k)); off_k += 72
        k_mzf = np.array([x != 0 for x in struct.unpack_from("<9i", ko_b, off_k)], dtype=bool); off_k += 36
        k_rsig = np.array(struct.unpack_from("<8d", ko_b, off_k)); off_k += 64
        k_room = struct.unpack_from("<d", ko_b, off_k)[0]; off_k += 8
        k_act = np.array([x != 0 for x in struct.unpack_from("<9i", ko_b, off_k)], dtype=bool); off_k += 36

        r32 = net32.infer(qi.reshape(-1), vn.reshape(-1), t_len, maskHmd=mh, imuDropMask=dm, dropWaist=dw)
        r64 = net64.infer(qi.reshape(-1), vn.reshape(-1), t_len, maskHmd=mh, imuDropMask=dm, dropWaist=dw)

        for r in (r32, r64):
            assert float(np.max(np.abs(r.corObsDeg - k_obs))) <= 1e-4
            assert float(np.max(np.abs(r.corZfirmDeg - k_zf))) <= 1e-4
            assert float(np.max(np.abs(r.relSigDeg - k_rsig))) <= 1e-4
            assert abs(r.roomSigDeg - k_room) <= 1e-4
            assert np.array_equal(r.maskZfirm, k_mzf)
            assert np.array_equal(r.activeMask, k_act)

        if t_len == 600:
            single_600.append(r32)
        else:
            single_150.append(r32)

    # Single-vs-batch exact parity on CPU
    batch_600 = net32.infer_batch(
        np.stack([q_imu_600, q_imu_600], axis=0),
        np.stack([v_nat_600, v_nat_600], axis=0),
        mask_hmd=[False, True],
        drop_waist=[False, True],
        device="cpu",
    )
    batch_150 = net32.infer_batch(
        np.stack([q_imu_150, q_imu_150], axis=0),
        np.stack([v_nat_150, v_nat_150], axis=0),
        mask_hmd=[False, False],
        drop_waist=[False, True],
        imu_drop_mask=np.array(
            [
                [False] * 9,
                [False, False, False, False, False, False, False, True, True],
            ],
            dtype=bool,
        ),
        device="cpu",
    )
    for s_res, b_res in list(zip(single_600, batch_600)) + list(zip(single_150, batch_150)):
        assert float(np.max(np.abs(s_res.corObsDeg - b_res.corObsDeg))) <= 1e-5
        assert float(np.max(np.abs(s_res.corZfirmDeg - b_res.corZfirmDeg))) <= 1e-5
        assert float(np.max(np.abs(s_res.relSigDeg - b_res.relSigDeg))) <= 1e-5
        assert abs(s_res.roomSigDeg - b_res.roomSigDeg) <= 1e-5
        assert np.array_equal(s_res.maskZfirm, b_res.maskZfirm)
        assert np.array_equal(s_res.activeMask, b_res.activeMask)

    # In-memory ZIP/JAR fallback loading must match loose weights bit-for-bit
    net_jar = AutoHeadingOriKotlinNet.load(kotlin_oracle.jar_path, dtype=np.float32)
    assert np.array_equal(net_jar._w_raw_f32, net32._w_raw_f32)

    # Default CPU run must never import torch
    assert "torch" not in sys.modules


# ---------------------------------------------------------------------------
# 5. SeatedLyingDriftEstimator (real 065729 + synthetic 4.0 dpm + SVF + STFT)
# ---------------------------------------------------------------------------


def test_seated_lying_drift_kotlin_parity(
    kotlin_oracle: KotlinOracleRunner,
    rec_065729: tuple[np.ndarray, np.ndarray],
    tmp_path: pathlib.Path,
) -> None:
    d065729, t065729 = rec_065729

    # Real 065729 seated/lying active slice (255-315 s)
    idxs = np.flatnonzero((t065729 >= 255.0) & (t065729 <= 315.0))
    buf_real = bytearray(struct.pack("<i", len(idxs)))
    for k_i, idx in enumerate(idxs):
        dt_s = float(t065729[idx] - t065729[idxs[k_i - 1]]) if k_i > 0 else 0.006
        dt_s = max(0.0005, min(0.25, dt_s))
        seated = 1 if float(d065729["native"]["pos"][idx, 0, 1]) < 1.30 else 0
        flags = int(d065729["flags"][idx])
        raw_q = d065729["imu"]["raw_rot"][idx]
        adj_q = d065729["imu"]["adj_rot"][idx]
        acc = d065729["imu"]["lin_acc"][idx]
        age = d065729["imu"]["age_ms"][idx]
        rx = [float(raw_q[j, 0]) for j in range(9)]
        ry = [float(raw_q[j, 1]) for j in range(9)]
        rz = [float(raw_q[j, 2]) for j in range(9)]
        rw = [float(raw_q[j, 3]) for j in range(9)]
        an = [math.sqrt(float(acc[j, 0]) ** 2 + float(acc[j, 1]) ** 2 + float(acc[j, 2]) ** 2) for j in range(9)]
        fm_bits = 0
        ayaw, aupy = [], []
        for j in range(9):
            if ((flags >> (HR_FLAG_IMU_CONN_BASE + j)) & 1) != 0 and float(age[j]) <= 50.0:
                fm_bits |= 1 << j
            m = _quat_wxyz_to_mat3(float(adj_q[j, 3]), float(adj_q[j, 0]), float(adj_q[j, 1]), float(adj_q[j, 2]))
            aupy.append(m[4])
            ayaw.append(math.degrees(math.atan2(m[2] - m[6], m[0] + m[8])))
        buf_real.extend(struct.pack("<di9d9d9d9d9di9d9d", dt_s, seated, *rx, *ry, *rz, *rw, *an, fm_bits, *ayaw, *aupy))

    # Synthetic 4.0 dpm + SVF anchors + onYawReset (schurMarginalizeBWalk) + STFT veto
    n_syn = 4500
    dt_syn = 0.02
    buf_syn = bytearray(struct.pack("<i", n_syn))
    drift_dpm = (4.0, 1.5, -3.2, 2.5, -1.8, 0.5, -0.5, 3.0, -2.0)
    for i in range(n_syn):
        t = i * dt_syn
        rx, ry, rz, rw, an, ayaw, aupy = [], [], [], [], [], [], []
        for j in range(9):
            if j == 4:
                w_sw = 2.0 * math.pi * 0.015
                yaw_deg = (6.0 * t / 60.0) + (12.0 / (60.0 * w_sw)) * (1.0 - math.cos(w_sw * t))
            else:
                yaw_deg = drift_dpm[j] * (t / 60.0)
            q = _euler_yxz_to_quat_wxyz(yaw_deg, 5.0 * ((j % 3) - 1), 3.0 * ((j % 2) * 2 - 1))
            rx.append(q[1]); ry.append(q[2]); rz.append(q[3]); rw.append(q[0])
            an.append(0.02); ayaw.append(yaw_deg); aupy.append(0.98)
        buf_syn.extend(struct.pack("<di9d9d9d9d9di9d9d", dt_syn, 1, *rx, *ry, *rz, *rw, *an, 0x1FF, *ayaw, *aupy))
    n_stft = 1000
    stft_sig = [
        8.0 * math.sin(2.0 * math.pi * 0.02 * (i / 25.0)) + 0.5 * math.sin(2.0 * math.pi * 0.15 * (i / 25.0))
        for i in range(n_stft)
    ]
    buf_syn.extend(struct.pack("<i", n_stft))
    buf_syn.extend(struct.pack(f"<{n_stft}d", *stft_sig))

    row_fmt = "<di9d9d9d9d9di9d9d"
    row_sz = struct.calcsize(row_fmt)

    for mode, raw_in, is_synth in (("seated_real", bytes(buf_real), False), ("seated_synth", bytes(buf_syn), True)):
        p_in = tmp_path / f"{mode}_in.bin"
        p_out = tmp_path / f"{mode}_out.bin"
        p_in.write_bytes(raw_in)
        kotlin_oracle.run(mode, p_in, p_out)

        ko_b = p_out.read_bytes()
        off_i = 4
        n = struct.unpack_from("<i", raw_in, 0)[0]
        n_snaps = struct.unpack_from("<i", ko_b, 0)[0]
        off_k = 4
        snap_indices = list(range(499, n, 500))
        if not snap_indices or snap_indices[-1] != n - 1:
            snap_indices.append(n - 1)
        assert len(snap_indices) == n_snaps
        snap_set = set(snap_indices)

        est = SeatedLyingDriftEstimator(staggerBlocks=False)
        cur_app = [0.0] * 9
        out_delta = [0.0] * 9
        max_est = max_app = max_bpcb = max_bwalk = max_theta = 0.0

        for i in range(n):
            vals = struct.unpack_from(row_fmt, raw_in, off_i)
            off_i += row_sz
            fm_bits = vals[47]
            fm = [((fm_bits >> j) & 1) != 0 for j in range(9)]
            est.stepTick(
                vals[0], vals[1] != 0, True, True, True,
                vals[2:11], vals[11:20], vals[20:29], vals[29:38], vals[38:47],
                fm, vals[48:57], vals[57:66], cur_app, out_delta, 0,
            )
            for j in range(9):
                cur_app[j] += out_delta[j]
            if is_synth:
                if i in (1000, 1750, 2500):
                    t = (i + 1) * 0.02
                    svf_yaw = [-drift_dpm[j] * (t / 60.0) for j in range(9)]
                    est.feedSvfAnchors(svf_yaw, [True] * 9, [2.0] * 9, 2.0, 2.0, True, True, True, 0)
                if i == 2750:
                    est.onYawReset()

            if i in snap_set:
                tel = est.getTelemetry(True)
                assert struct.unpack_from("<i", ko_b, off_k)[0] == i; off_k += 4
                k_est = struct.unpack_from("<9d", ko_b, off_k); off_k += 72
                k_app = struct.unpack_from("<9d", ko_b, off_k); off_k += 72
                k_blk = struct.unpack_from("<9q", ko_b, off_k); off_k += 72
                k_veto = struct.unpack_from("<9q", ko_b, off_k); off_k += 72
                k_svf = struct.unpack_from("<9q", ko_b, off_k); off_k += 72
                k_bw = struct.unpack_from("<9d", ko_b, off_k); off_k += 72
                k_bp = struct.unpack_from("<27d", ko_b, off_k); off_k += 216
                k_th = struct.unpack_from("<9d", ko_b, off_k); off_k += 72
                for j in range(9):
                    assert int(tel.blk5AdmittedCount[j]) == k_blk[j]
                    assert int(tel.stftVetoCount[j]) == k_veto[j]
                    assert int(tel.svfAnchorCount[j]) == k_svf[j]
                    max_est = max(max_est, abs(float(tel.estDriftDpm[j]) - k_est[j]))
                    max_app = max(max_app, abs(float(tel.appliedSeatedDeg[j]) - k_app[j]))
                    max_bwalk = max(max_bwalk, abs(est.getEstimatedBWalk(j) - k_bw[j]))
                    bp = est.getEstimatedBpcb(j)
                    for c in range(3):
                        max_bpcb = max(max_bpcb, abs(float(bp[c]) - k_bp[j * 3 + c]))
                    max_theta = max(max_theta, abs(est.getThetaPredDeg(j) - k_th[j]))

        assert max_est <= 1e-9
        assert max_app <= 1e-9
        assert max_bpcb <= 1e-9
        assert max_bwalk <= 1e-9
        assert max_theta <= 1e-9
        if is_synth:
            ft = est.getTelemetry(True)
            assert int(ft.svfAnchorCount[0]) == 3
            assert int(ft.stftVetoCount[4]) > 0
            k_ratio = struct.unpack_from("<d", ko_b, off_k)[0]
            p_ratio = est.computeStftRatioDcPost(np.asarray(stft_sig, dtype=np.float64), n_stft)
            assert abs(p_ratio - k_ratio) <= 1e-9


# ---------------------------------------------------------------------------
# 6. OnlineTrackerPositionEstimator (OTPE)
# ---------------------------------------------------------------------------


def test_otpe_kotlin_parity(
    kotlin_oracle: KotlinOracleRunner,
    rec_023041: tuple[np.ndarray, np.ndarray],
    rec_065729: tuple[np.ndarray, np.ndarray],
    tmp_path: pathlib.Path,
) -> None:
    d023041, t023041 = rec_023041
    d065729, t065729 = rec_065729

    def load_otpe_slice(d: np.ndarray, t: np.ndarray, i0: int, i1: int) -> list[tuple[Any, ...]]:
        frames = []
        t_prev = float(t[i0])
        mat_buf = [0.0] * 9
        for i in range(i0, i1):
            t_cur = float(t[i])
            dt = max(1e-4, t_cur - t_prev) if i > i0 else 0.0062
            t_prev = t_cur
            a27 = [float(x) for x in d["imu"]["lin_acc"][i, :9].reshape(-1)]
            r81 = []
            for k in range(9):
                qx, qy, qz, qw = (float(x) for x in d["imu"]["adj_rot"][i, k])
                quatToMat3(qx, qy, qz, qw, mat_buf, 0)
                r81.extend(mat_buf)
            p3 = [float(x) for x in d["native"]["pos"][i, 0]]
            ag9 = [float(x) for x in d["imu"]["age_ms"][i, :9]]
            frames.append((dt, a27, r81, p3, ag9))
        return frames

    cases = [
        ("023041_5s", False, load_otpe_slice(d023041, t023041, 0, 805)),
        ("023041_active", True, load_otpe_slice(d023041, t023041, 221000, 227400)),
        ("065729_5s", False, load_otpe_slice(d065729, t065729, 0, 805)),
    ]
    buf = bytearray(struct.pack("<i", len(cases)))
    for _, save_batch, frames in cases:
        buf.extend(struct.pack("<iB", len(frames), 1 if save_batch else 0))
        for dt, a27, r81, p3, ag9 in frames:
            buf.extend(struct.pack("<d27d81d3d9d", dt, *a27, *r81, *p3, *ag9))

    otpe_in = tmp_path / "otpe_in.bin"
    otpe_out = tmp_path / "otpe_out.json"
    otpe_in.write_bytes(buf)
    kotlin_oracle.run("otpe", otpe_in, otpe_out)
    kt_all = json.loads(otpe_out.read_text(encoding="utf-8"))

    batch_frames: list[tuple[Any, ...]] | None = None
    for idx, (_, save_batch, frames) in enumerate(cases):
        if save_batch:
            batch_frames = frames
        est = OnlineTrackerPositionEstimator(None)
        est.enabled = True
        est.setNominalPriors(0.16, 0.16, 0.16, 0.04, 0.42, 0.40, 0.26, 0.26, 0.36, False)
        if save_batch:
            est.onMountingOrFullReset(None)
        for f_i, (dt, a27, r81, p3, ag9) in enumerate(frames):
            est.stepDirect(dt, a27, r81, p3, ag9)
            if save_batch and f_i > 0 and (f_i % 160 == 0):
                est.solveAndCheckGreen()
        snap = est.solveAndCheckGreen()
        kt = kt_all["cases"][idx]
        assert snap.nGreen == kt["nGreen"]
        assert snap.allGreen == kt["allGreen"]
        assert est.comValid == kt["comValid"]
        assert max(abs(est.uChHat[j] - kt["comUch"][j]) for j in range(3)) <= 1e-9
        for e_idx, py_e in enumerate(snap.edges):
            kt_e = kt["edges"][e_idx]
            assert py_e.green == kt_e["green"]
            assert abs(py_e.minEig - kt_e["minEig"]) <= 1e-9
            for j in range(3):
                assert abs(py_e.up[j] - kt_e["up"][j]) <= 1e-9
                assert abs(py_e.uc[j] - kt_e["uc"][j]) <= 1e-9

    # Streaming batch warm-start (8/8 keys)
    assert batch_frames is not None
    n_b = len(batch_frames)
    t_sec = np.zeros(n_b, dtype=np.float64)
    fresh_mask = np.zeros(n_b, dtype=np.int64)
    all_r = [np.zeros(n_b * 9, dtype=np.float64) for _ in range(9)]
    all_a = [np.zeros(n_b * 3, dtype=np.float64) for _ in range(9)]
    t_acc = 0.0
    for f_i, (dt, a27, r81, _, ag9) in enumerate(batch_frames):
        if f_i > 0:
            t_acc += dt
        t_sec[f_i] = t_acc
        m = 0
        for k in range(9):
            if ag9[k] <= 100.0:
                m |= 1 << k
            all_r[k][f_i * 9 : (f_i + 1) * 9] = r81[k * 9 : (k + 1) * 9]
            all_a[k][f_i * 3 : (f_i + 1) * 3] = a27[k * 3 : (k + 1) * 3]
        fresh_mask[f_i] = m

    def extract_tr(k: int, out_r9: Any, out_a3: Any, out_fresh: Any) -> None:
        out_r9[: n_b * 9] = all_r[k]
        out_a3[: n_b * 3] = all_a[k]
        for i in range(n_b):
            out_fresh[i] = bool(fresh_mask[i] & (1 << k))

    py_batch = solveBatchZpSvf4WarmStartStreaming(
        n_b, t_sec, fresh_mask, extract_tr,
        True, True, True, 0.16, 0.16, 0.16, 0.04, 0.42, 0.40, 0.26, 0.26, 0.36, None,
    )
    kt_batch = kt_all["batchWarmStart"]
    assert sorted(py_batch.keys()) == sorted(kt_batch.keys())
    assert len(py_batch) == 8
    for k in kt_batch:
        assert _max_list_diff(py_batch[k], kt_batch[k]) <= 1e-9

    # TPOSE_DOWN (mountRotFix * tposeDownFix).unit() transport parity
    est_tp = OnlineTrackerPositionEstimator(None)
    est_tp.enabled = True
    edge_names = [
        "HIP->WAIST", "WAIST->CHEST", "HIP->L_TH", "HIP->R_TH",
        "L_TH->L_SH", "R_TH->R_SH", "CH->L_UA", "CH->R_UA",
    ]
    est_tp.loadWarmStart(
        {en: [0.05 + 0.01 * e, 0.12 - 0.01 * e, -0.07, -0.04, -0.14, 0.06] for e, en in enumerate(edge_names)}
    )
    tps = [
        TrackerPosition.HIP, TrackerPosition.WAIST, TrackerPosition.CHEST,
        TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG,
        TrackerPosition.LEFT_LOWER_LEG, TrackerPosition.RIGHT_LOWER_LEG,
        TrackerPosition.LEFT_UPPER_ARM, TrackerPosition.RIGHT_UPPER_ARM,
    ]
    trackers = []
    for k in range(9):
        tr = Tracker(id=k + 1, trackerPosition=tps[k], hasRotation=True, hasAcceleration=True, status=TrackerStatus.OK)
        ang_m = math.radians(15.0 * (k - 4))
        tr.resetsHandler.mountRotFix = Quaternion(
            float(np.float32(math.cos(0.5 * ang_m))), 0.0, float(np.float32(math.sin(0.5 * ang_m))), 0.0
        )
        ang_t = math.radians(90.0) if k == 7 else (math.radians(-90.0) if k == 8 else 0.0)
        tr.resetsHandler.tposeDownFix = Quaternion(
            float(np.float32(math.cos(0.5 * ang_t))), 0.0, 0.0, float(np.float32(math.sin(0.5 * ang_t)))
        )
        trackers.append(tr)
    skel = HumanSkeleton()
    skel.setTrackersFromList(trackers)
    est_tp.captureCurrentMountRotFix(skel)
    for k in range(9):
        tr = trackers[k]
        ang_m2 = math.radians(15.0 * (k - 4) + 35.0)
        tr.resetsHandler.mountRotFix = Quaternion(
            float(np.float32(math.cos(0.5 * ang_m2))), 0.0, float(np.float32(math.sin(0.5 * ang_m2))), 0.0
        )
        ang_t2 = math.radians(45.0) if k == 7 else (math.radians(-45.0) if k == 8 else math.radians(10.0))
        tr.resetsHandler.tposeDownFix = Quaternion(
            float(np.float32(math.cos(0.5 * ang_t2))), 0.0, 0.0, float(np.float32(math.sin(0.5 * ang_t2)))
        )
    est_tp.onMountingOrFullReset(skel)
    py_tp = est_tp.refreshSnapshot()
    for e_idx, py_e in enumerate(py_tp.edges):
        kt_e = kt_all["tposeTransport"][e_idx]
        for j in range(3):
            assert abs(py_e.up[j] - kt_e["up"][j]) <= 1e-6
            assert abs(py_e.uc[j] - kt_e["uc"][j]) <= 1e-6


# ---------------------------------------------------------------------------
# 7. AutoHeadingRecovery (Factor Graph, Fusion, MHE, BgRef, Downstream, 023041)
# ---------------------------------------------------------------------------


def test_auto_heading_recovery_kotlin_parity(
    kotlin_oracle: KotlinOracleRunner,
    rec_023041: tuple[np.ndarray, np.ndarray],
    tiny_ori_weights_path: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    d023041, t023041 = rec_023041

    part_a = [
        dict(
            nEdges=9,
            dTst=[math.radians(x) for x in (12.0, -8.0, 22.0, -19.0, 15.0, -11.0, 30.0, -25.0, 4.0)],
            infTst=[45.0, 55.0, 38.0, 42.0, 60.0, 52.0, 28.0, 31.0, 20.0],
            rTst=[0.92, 0.94, 0.89, 0.91, 0.95, 0.93, 0.86, 0.88, 0.90],
            dChTst=math.radians(172.0), infChTst=35.0, calLocked=True,
            calEdgeLocked=[True] * 9,
            calEdgeYaw=[math.radians(x) for x in (2.0, -1.5, 3.0, -2.5, 1.0, -1.0, 4.0, -3.0, 0.5)],
            calEdgeInfo=[80.0] * 9, calChLocked=True, calChYaw=math.radians(-178.0), calChInfo=65.0,
            upFrac=0.95, tstAcRms=0.55, dropW=False, dropLA=False, dropRA=False,
            dChComRad=math.radians(-8.5), infChCom=22.0, rChCom=0.88, chComOk=True,
        ),
        dict(
            nEdges=9,
            dTst=[math.radians(x) for x in (0.0, 0.0, 95.0, -14.0, 18.0, -16.0, 25.0, 0.0, 11.0)],
            infTst=[0.0, 0.0, 30.0, 44.0, 50.0, 48.0, 32.0, 0.0, 62.0],
            rTst=[0.0, 0.0, 0.84, 0.91, 0.92, 0.90, 0.87, 0.0, 0.94],
            dChTst=math.radians(-18.0), infChTst=28.0, calLocked=True,
            calEdgeLocked=[False, False, True, True, True, True, True, False, True],
            calEdgeYaw=[0.0] * 9,
            calEdgeInfo=[0.0, 0.0, 40.0, 50.0, 60.0, 55.0, 45.0, 0.0, 70.0],
            calChLocked=True, calChYaw=math.radians(2.0), calChInfo=50.0,
            upFrac=0.88, tstAcRms=0.42, dropW=True, dropLA=False, dropRA=True,
            dChComRad=0.0, infChCom=0.0, rChCom=0.0, chComOk=False,
        ),
    ]

    ori_clean = dict(
        oriCor=[14.0, 10.0, -9.0, 21.0, -17.0, 16.0, -12.0, 28.0, -22.0],
        oriZf=[13.5, 9.8, -8.5, 20.0, -16.0, 15.5, -11.5, 26.0, -20.0],
        oriMaskZf=[True] * 9,
        oriRelSig=[4.5, 5.0, 4.2, 6.0, 5.8, 5.5, 5.2, 7.5, 7.2],
        oriRoomSig=3.8,
        oriActive=[True] * 9,
    )
    part_b = [
        dict(svfIdx=0, **ori_clean, upFrac=0.95, calAcRms=0.45, tstAcRms=0.55, calLocked=True,
             recentVeto=[False] * 9, timeSinceUprightS=999.0, edgeOpp=[False] * 8,
             dropW=False, dropLA=False, dropRA=False,
             appliedYawDeg=[5.0, 4.0, -3.0, 8.0, -6.0, 7.0, -5.0, 10.0, -8.0],
             sidewaysGaze=False, strapAllGreen=True),
        dict(svfIdx=0, **ori_clean, upFrac=0.95, calAcRms=0.45, tstAcRms=0.55, calLocked=True,
             recentVeto=[False] * 9, timeSinceUprightS=999.0, edgeOpp=[False] * 8,
             dropW=False, dropLA=False, dropRA=False,
             appliedYawDeg=[5.0, 4.0, -3.0, 8.0, -6.0, 7.0, -5.0, 10.0, -8.0],
             sidewaysGaze=False, strapAllGreen=False),
        dict(svfIdx=0, **ori_clean, upFrac=0.30, calAcRms=0.45, tstAcRms=0.55, calLocked=True,
             recentVeto=[False] * 9, timeSinceUprightS=999.0, edgeOpp=[False] * 8,
             dropW=False, dropLA=False, dropRA=False,
             appliedYawDeg=[12.0, -8.0, 6.0, -14.0, 11.0, -9.0, 7.0, -15.0, 13.0],
             sidewaysGaze=False, strapAllGreen=True),
        dict(svfIdx=1, **ori_clean, upFrac=0.88, calAcRms=0.40, tstAcRms=0.42, calLocked=True,
             recentVeto=[False, False, False, True, False, False, True, False, False],
             timeSinceUprightS=2.5, edgeOpp=[False, False, True, False, False, True, False, False],
             dropW=True, dropLA=False, dropRA=True,
             appliedYawDeg=[6.0, 0.0, -4.0, 9.0, -7.0, 8.0, -6.0, 11.0, 0.0],
             sidewaysGaze=True, strapAllGreen=True),
    ]

    l_mat = np.zeros((9, 9), dtype=np.float64)
    for k in range(9):
        l_mat[k, k] = 0.04 + 0.005 * k
    for i, (u, v) in enumerate(((0, 1), (1, 2), (0, 3), (0, 4), (3, 5), (4, 6), (2, 7), (2, 8))):
        w = 0.08 + 0.01 * i
        l_mat[u, u] += w; l_mat[v, v] += w; l_mat[u, v] -= w; l_mat[v, u] -= w
    l81 = l_mat.reshape(-1).tolist()
    q9 = [0.25 + 0.05 * k for k in range(9)]
    init_app = [6.0, 5.0, -4.0, 10.0, -8.0, 9.0, -7.0, 12.0, -11.0]
    init_tgt = [16.0, 12.0, -10.0, 24.0, -18.0, 20.0, -15.0, 26.0, -22.0]
    svf_info = [12.0, 10.0, 15.0, 9.0, 11.0, 14.0, 13.0, 8.0, 9.5]
    psi_bg = [22.0, 18.0, -14.0, 30.0, -24.0, 26.0, -20.0, 32.0, -28.0]
    sig_bg = [3.5, 4.0, 3.2, 4.5, 4.2, 3.8, 4.0, 5.0, 4.8]

    def load_real_ahr(i0: int, i1: int, drift_deg: float = 0.0) -> list[tuple[Any, ...]]:
        frames = []
        t0 = float(t023041[i0])
        t_prev = t0
        next5 = next25 = 0.0
        mat_buf = [0.0] * 9
        rad_d = math.radians(drift_deg)
        q_drift = (math.cos(0.5 * rad_d), 0.0, math.sin(0.5 * rad_d), 0.0)
        c_d, s_d = math.cos(rad_d), math.sin(rad_d)
        for i in range(i0, i1):
            t_cur = float(t023041[i])
            t_rel = t_cur - t0
            dt = max(1e-4, t_cur - t_prev) if i > i0 else 0.0062
            t_prev = t_cur
            push5 = t_rel + 1e-9 >= next5
            if push5:
                next5 += 0.2
            push25 = t_rel + 1e-9 >= next25
            if push25:
                next25 += 0.04
            a27 = [float(x) for x in d023041["imu"]["lin_acc"][i, :9].reshape(-1)]
            if drift_deg != 0.0:
                for k in range(9):
                    ax, az = a27[k * 3], a27[k * 3 + 2]
                    a27[k * 3] = c_d * ax + s_d * az
                    a27[k * 3 + 2] = -s_d * ax + c_d * az
            r81, q_imu, q_raw = [], [], []
            for k in range(9):
                qx, qy, qz, qw = (float(np.float32(x)) for x in d023041["imu"]["adj_rot"][i, k])
                if drift_deg != 0.0:
                    qw, qx, qy, qz = (float(np.float32(v)) for v in _quat_mul_wxyz(q_drift, (qw, qx, qy, qz)))
                q_imu.append((qw, qx, qy, qz))
                quatToMat3(qx, qy, qz, qw, mat_buf, 0)
                r81.extend(mat_buf)
                rqx, rqy, rqz, rqw = (float(np.float32(x)) for x in d023041["imu"]["raw_rot"][i, k])
                if drift_deg != 0.0:
                    rqw, rqx, rqy, rqz = (float(np.float32(v)) for v in _quat_mul_wxyz(q_drift, (rqw, rqx, rqy, rqz)))
                q_raw.append((rqw, rqx, rqy, rqz))
            ag9 = [float(x) for x in d023041["imu"]["age_ms"][i, :9]]
            nat_p = [[float(np.float32(x)) for x in d023041["native"]["pos"][i, j]] for j in range(3)]
            nat_q = []
            for j in range(3):
                qx, qy, qz, qw = (float(np.float32(x)) for x in d023041["native"]["rot"][i, j])
                nat_q.append((qw, qx, qy, qz))
            flags = int(d023041["flags"][i])
            hmd_fr = bool(flags & 1)
            body_fr = [bool((flags >> (HR_FLAG_IMU_CONN_BASE + k)) & 1) for k in range(9)]
            frames.append((dt, push5, push25, a27, r81, ag9, nat_p, nat_q, q_imu, q_raw, hmd_fr, body_fr))
        return frames

    part_d = [
        ("023041_5s", 400, False, load_real_ahr(0, 805)),
        ("023041_active_25s", 800, False, load_real_ahr(225600, 229600)),
        ("023041_active_drift25deg", 800, True, load_real_ahr(96000, 100800, drift_deg=25.0)),
    ]

    buf = bytearray()
    buf.extend(struct.pack("<i", len(part_a)))
    for c in part_a:
        n = c["nEdges"]
        buf.extend(struct.pack("<i", n))
        buf.extend(struct.pack(f"<{n}d{n}d{n}d", *c["dTst"], *c["infTst"], *c["rTst"]))
        buf.extend(struct.pack("<ddB", c["dChTst"], c["infChTst"], 1 if c["calLocked"] else 0))
        buf.extend(struct.pack(f"<{n}B", *(1 if x else 0 for x in c["calEdgeLocked"])))
        buf.extend(struct.pack(f"<{n}d{n}d", *c["calEdgeYaw"], *c["calEdgeInfo"]))
        buf.extend(
            struct.pack(
                "<BddddBBBdddB",
                1 if c["calChLocked"] else 0, c["calChYaw"], c["calChInfo"],
                c["upFrac"], c["tstAcRms"],
                1 if c["dropW"] else 0, 1 if c["dropLA"] else 0, 1 if c["dropRA"] else 0,
                c["dChComRad"], c["infChCom"], c["rChCom"], 1 if c["chComOk"] else 0,
            )
        )
    buf.extend(struct.pack("<i", len(part_b)))
    for b in part_b:
        buf.extend(struct.pack("<i", b["svfIdx"]))
        buf.extend(struct.pack("<9d9d", *b["oriCor"], *b["oriZf"]))
        buf.extend(struct.pack("<9B", *(1 if x else 0 for x in b["oriMaskZf"])))
        buf.extend(struct.pack("<9dd", *b["oriRelSig"], b["oriRoomSig"]))
        buf.extend(struct.pack("<9B", *(1 if x else 0 for x in b["oriActive"])))
        buf.extend(struct.pack("<dddB", b["upFrac"], b["calAcRms"], b["tstAcRms"], 1 if b["calLocked"] else 0))
        buf.extend(struct.pack("<9B", *(1 if x else 0 for x in b["recentVeto"])))
        buf.extend(struct.pack("<d", b["timeSinceUprightS"]))
        buf.extend(struct.pack("<8B", *(1 if x else 0 for x in b["edgeOpp"])))
        buf.extend(struct.pack("<BBB", 1 if b["dropW"] else 0, 1 if b["dropLA"] else 0, 1 if b["dropRA"] else 0))
        buf.extend(struct.pack("<9d", *b["appliedYawDeg"]))
        buf.extend(struct.pack("<BB", 1 if b["sidewaysGaze"] else 0, 1 if b["strapAllGreen"] else 0))
    buf.extend(struct.pack("<81d9d9d9d9d9d9d", *l81, *q9, *init_app, *init_tgt, *svf_info, *psi_bg, *sig_bg))
    buf.extend(struct.pack("<i", len(part_d)))
    for _, infer_every, load_ws, frames in part_d:
        buf.extend(struct.pack("<iiB", len(frames), infer_every, 1 if load_ws else 0))
        for dt, p5, p25, a27, r81, ag9, nat_p, nat_q, q_imu, q_raw, hfr, bfr in frames:
            buf.extend(struct.pack("<dBB27d81d9d", dt, 1 if p5 else 0, 1 if p25 else 0, *a27, *r81, *ag9))
            for j in range(3):
                buf.extend(struct.pack("<3f4f", *nat_p[j], *nat_q[j]))
            for q in q_imu:
                buf.extend(struct.pack("<4f", *q))
            for q in q_raw:
                buf.extend(struct.pack("<4f", *q))
            buf.extend(struct.pack("<B9B", 1 if hfr else 0, *(1 if x else 0 for x in bfr)))

    ahr_in = tmp_path / "ahr_in.bin"
    ahr_out = tmp_path / "ahr_out.json"
    ahr_in.write_bytes(buf)
    kotlin_oracle.run("ahr", ahr_in, tiny_ori_weights_path, ahr_out)
    kt_all = json.loads(ahr_out.read_text(encoding="utf-8"))

    # Verify Part A
    py_svfs = []
    for idx, c in enumerate(part_a):
        res = AutoHeadingRecovery.buildFactorGraphSvf4Result(
            c["dTst"], c["infTst"], c["rTst"], c["dChTst"], c["infChTst"],
            c["calLocked"], c["calEdgeLocked"], c["calEdgeYaw"], c["calEdgeInfo"],
            c["calChLocked"], c["calChYaw"], c["calChInfo"],
            c["upFrac"], c["tstAcRms"], c["dropW"], c["dropLA"], c["dropRA"],
            c["dChComRad"], c["infChCom"], c["rChCom"], c["chComOk"],
        )
        py_svfs.append(res)
        kt = kt_all["partA"][idx]
        assert list(res.maskObs) == kt["maskObs"]
        assert res.graphSolved == kt["graphSolved"]
        assert res.chComOk == kt["chComOk"]
        assert _max_list_diff(res.corObsDeg, kt["corObsDeg"]) <= 1e-8
        assert _max_list_diff(res.nodeInfo, kt["nodeInfo"]) <= 1e-8
        assert _max_list_diff(res.testNodeInfo, kt["testNodeInfo"]) <= 1e-8
        assert abs(res.chInfo - kt["chInfo"]) <= 1e-8
        assert abs(res.chComYawDeg - kt["chComYawDeg"]) <= 1e-8

    # Verify Part B
    for idx, b in enumerate(part_b):
        ori = InferenceResult(
            np.array(b["oriCor"], dtype=np.float64),
            np.array(b["oriZf"], dtype=np.float64),
            np.array(b["oriMaskZf"], dtype=bool),
            np.array(b["oriRelSig"], dtype=np.float64),
            float(b["oriRoomSig"]),
            np.array(b["oriActive"], dtype=bool),
        )
        fres = AutoHeadingRecovery.fuseSvf4AndTinyOri(
            py_svfs[b["svfIdx"]], ori, b["upFrac"], b["calAcRms"], b["tstAcRms"],
            b["calLocked"], b["recentVeto"], b["timeSinceUprightS"], b["edgeOpp"],
            b["dropW"], b["dropLA"], b["dropRA"], b["appliedYawDeg"], b["sidewaysGaze"], b["strapAllGreen"],
        )
        kt = kt_all["partB"][idx]
        assert list(fres.maskSafe) == kt["maskSafe"]
        assert fres.svfBandOk == kt["svfBandOk"]
        assert _max_list_diff(fres.fusObsDeg, kt["fusObsDeg"]) <= 1e-8
        assert _max_list_diff(fres.fusSafeDeg, kt["fusSafeDeg"]) <= 1e-8

    # Verify Part C: woodburyInfoPredict9x9 + stepMheDt + BgRef conservation handoff + downstream 6T bones
    py_lpred = np.zeros(81, dtype=np.float64)
    woodburyInfoPredict9x9(np.array(l81, dtype=np.float64), np.array(q9, dtype=np.float64), py_lpred)
    kt_c = kt_all["partC"]
    assert _max_list_diff(py_lpred.tolist(), kt_c["woodburyLPred81"]) <= 1e-9

    py_net = AutoHeadingOriKotlinNet.load(tiny_ori_weights_path)
    ahr_c = AutoHeadingRecovery(OnlineTrackerPositionEstimator(None), py_net)
    ahr_c.enabled = True
    ahr_c.setAppliedYawDegForTest(init_app)
    ahr_c.setTargetSafeDegForTest(init_tgt)
    ahr_c.setCouplingForBgTest(True, False, svf_info, 0.95, False, False, False, False)
    for _ in range(50):
        ahr_c.stepMheDtForTest(0.02)
    assert _max_list_diff(ahr_c.getAppliedYawDegCopy(), kt_c["afterMheApplied"]) <= 1e-9
    assert _max_list_diff(ahr_c.getOnlineAppliedYawDegCopyForTest(), kt_c["afterMheOnline"]) <= 1e-9

    bg_res = BackgroundReferenceResult()
    bg_res.valid = True
    bg_res.solveSeq = 1
    bg_res.rc = ahr_c.currentRc
    bg_res.mountEpoch = 0
    bg_res.tPubSec = 10.0
    bg_res.tSolveSec = 9.5
    bg_res.topologyMode6T = False
    bg_res.hasLeftArm = True
    bg_res.hasRightArm = True
    bg_res.psiBgDeg[:] = psi_bg
    bg_res.lsPub9x9[:] = l81
    bg_res.sigmaBgDeg[:] = sig_bg
    bg_res.obsState[:] = 2

    py_bg_changed = False
    for s in range(30):
        py_bg_changed |= ahr_c.stepBackgroundHeadingFusion(bg_res, 10.1 + s * 0.2, 0.2, ahr_c.currentRc)
    assert py_bg_changed == kt_c["bgChangedAny"] and py_bg_changed is True
    assert _max_list_diff(ahr_c.getAppliedYawDegCopy(), kt_c["afterBgApplied"]) <= 1e-9
    assert _max_list_diff(ahr_c.getOnlineAppliedYawDegCopyForTest(), kt_c["afterBgOnline"]) <= 1e-9
    assert _max_list_diff(ahr_c.getBgDeltaDegCopyForTest(), kt_c["afterBgDelta"]) <= 1e-9
    assert _max_list_diff(ahr_c.getCombinedTargetYawDegCopy(), kt_c["afterBgCombinedTarget"]) <= 1e-9
    # Verify per-slot pre-BgRef getter matches array copy
    for k in range(9):
        assert abs(ahr_c.getOnlineAppliedYawDeg(k) - kt_c["afterBgOnline"][k]) <= 1e-9

    # Downstream applyDownstreamBonesOnly + recomputeExtendedModelsPostAutoHeading on 6T skeleton
    head_sk = Tracker(
        id=0, name="head", displayName="head", trackerPosition=TrackerPosition.HEAD,
        hasPosition=True, hasRotation=True, isHmd=True, trackRotDirection=False, status=TrackerStatus.OK,
    )
    head_sk.setPosition(Vector3(0.0, 1.65, 0.0))
    head_sk.setRotation(Quaternion.IDENTITY)
    pos6t = (
        (TrackerPosition.HIP, (0.993, 0.05, 0.10, 0.02)),
        (TrackerPosition.CHEST, (0.996, 0.03, -0.08, 0.02)),
        (TrackerPosition.LEFT_UPPER_LEG, (0.987, 0.15, 0.05, -0.02)),
        (TrackerPosition.RIGHT_UPPER_LEG, (0.990, -0.12, -0.06, 0.03)),
        (TrackerPosition.LEFT_LOWER_LEG, (0.979, 0.20, 0.04, 0.01)),
        (TrackerPosition.RIGHT_LOWER_LEG, (0.982, -0.18, -0.05, -0.01)),
    )
    sk_trackers = [head_sk]
    for k, (tp, r) in enumerate(pos6t):
        tr = Tracker(
            id=k + 1, name=f"t{k}", displayName=f"t{k}", trackerPosition=tp,
            hasRotation=True, imuType=IMUType.BMI270, allowReset=True, trackRotDirection=False, status=TrackerStatus.OK,
        )
        nrm = math.sqrt(sum(v * v for v in r))
        tr.setRotation(Quaternion(r[0] / nrm, r[1] / nrm, r[2] / nrm, r[3] / nrm))
        sk_trackers.append(tr)
    hpm6 = HumanPoseManager(trackers=sk_trackers)
    skel6 = hpm6.skeleton
    assert skel6 is not None
    skel6.updateTransforms()
    skel6.updateBones()
    pre_lens = _measure_bone_lengths(skel6)
    assert ahr_c.applyDownstreamBonesOnly(skel6) is True
    skel6.recomputeExtendedModelsPostAutoHeading(
        qHipYaw=ahr_c.getYawQuat(0),
        qWaistYaw=ahr_c.getYawQuat(0),
        qChestYaw=ahr_c.getYawQuat(2),
        qLeftThighYaw=ahr_c.getYawQuat(3),
        qRightThighYaw=ahr_c.getYawQuat(4),
        qLeftShinYaw=ahr_c.getYawQuat(5),
        qRightShinYaw=ahr_c.getYawQuat(6),
    )
    post_lens = _measure_bone_lengths(skel6)
    assert max(abs(post_lens[k] - pre_lens[k]) * 1000.0 for k in pre_lens) < 1e-4

    chk_bones = (
        skel6.chestBone, skel6.waistBone, skel6.hipBone,
        skel6.leftUpperLegBone, skel6.rightUpperLegBone,
        skel6.leftLowerLegBone, skel6.rightLowerLegBone,
    )
    kt_dq = kt_c["downstream6tQuats"]
    for bi, b in enumerate(chk_bones):
        gr = b.getGlobalRotation()
        kq = tuple(kt_dq[bi * 4 : (bi + 1) * 4])
        assert _quat_ang_deg_wxyz((gr.w, gr.x, gr.y, gr.z), kq) <= 1e-3

    # Verify Part D: real 023041 5s + active slices with exact TinyOri weights
    for idx, (_, _, load_ws, frames) in enumerate(part_d):
        otpe = OnlineTrackerPositionEstimator(None)
        otpe.enabled = True
        otpe.setNominalPriors(0.16, 0.16, 0.16, 0.04, 0.42, 0.40, 0.26, 0.26, 0.36, False)
        if load_ws:
            en = [
                "HIP->WAIST", "WAIST->CHEST", "HIP->L_TH", "HIP->R_TH",
                "L_TH->L_SH", "R_TH->R_SH", "CH->L_UA", "CH->R_UA",
            ]
            otpe.loadWarmStart({k: [0.0, 0.08, 0.0, 0.0, -0.08, 0.0] for k in en})
        ahr = AutoHeadingRecovery(otpe, py_net)
        ahr.enabled = True
        kt_snaps = {s["f"]: s for s in kt_all["partD"][idx]["snaps"]}

        for f_i, (dt, p5, p25, a27, r81, ag9, nat_p, nat_q, q_imu, q_raw, hfr, bfr) in enumerate(frames):
            otpe.stepDirect(dt, a27, r81, nat_p[0], ag9)
            ahr.ingestDirect5HzAnd25Hz(
                [Quaternion(*q) for q in q_imu],
                Vector3(*nat_p[0]), Quaternion(*nat_q[0]),
                Vector3(*nat_p[1]), Quaternion(*nat_q[1]),
                Vector3(*nat_p[2]), Quaternion(*nat_q[2]),
                p5, p25, dt, [Quaternion(*q) for q in q_raw], a27, hfr, bfr,
            )
            if f_i in kt_snaps:
                snap = ahr.runInferenceCycleOnce(0, False)
                ks = kt_snaps[f_i]
                assert snap.state == ks["state"]
                assert snap.svfBandOk == ks["svfBandOk"]
                assert _max_list_diff(snap.appliedYawDeg, ks["appliedYawDeg"]) <= 1e-3
                assert _max_list_diff(snap.targetSafeDeg, ks["targetSafeDeg"]) <= 1e-3
                assert _max_list_diff(snap.oriObsDeg, ks["oriObsDeg"]) <= 1e-3
                assert _max_list_diff(snap.svfObsDeg, ks["svfObsDeg"]) <= 1e-3
                assert _max_list_diff([ahr.getSvfNodeInfo(k) for k in range(9)], ks["svfNodeInfo"]) <= 1e-3


# ---------------------------------------------------------------------------
# 8. OnlineMountingEstimator
# ---------------------------------------------------------------------------


def test_online_mounting_kotlin_parity(
    kotlin_oracle: KotlinOracleRunner,
    rec_023041: tuple[np.ndarray, np.ndarray],
    tiny_ori_weights_path: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    d023041, t023041 = rec_023041
    i0, i1 = 225600, 229600
    t0 = float(t023041[i0])
    real_frames = []
    for i in range(i0, i1):
        t = float(t023041[i]) - t0
        hp = [float(np.float32(x)) for x in d023041["native"]["pos"][i, 0]]
        hr = [float(np.float32(x)) for x in d023041["native"]["rot"][i, 0]]
        flags = int(d023041["flags"][i])
        hv = bool(flags & 1)
        br = [float(np.float32(x)) for x in d023041["imu"]["adj_rot"][i, :9].reshape(-1)]
        ba = [float(np.float32(x)) for x in d023041["imu"]["lin_acc"][i, :9].reshape(-1)]
        bag = [float(np.float32(x)) for x in d023041["imu"]["age_ms"][i, :9]]
        bv = [bool((flags >> (HR_FLAG_IMU_CONN_BASE + k)) & 1) for k in range(9)]
        real_frames.append((t, hp, hr, hv, br, ba, bag, bv))

    # Synthetic Zone 1A bend + Cue C walk + Cue B leg pairs (all 7/7 slots active)
    offs_deg = (15.0, -12.0, 14.0, 18.0, -16.0, 20.0, -15.0)
    synth_frames = []
    t = 0.0
    pz = 0.0
    dt = 0.02
    for _ in range(2000):
        if t < 2.0:
            py, torso_pitch, hmd_pitch, l_pitch, r_pitch = 1.70, 0.0, 0.0, 0.0, 0.0
        elif t < 20.0:
            s = 0.5 - 0.5 * math.cos(2.0 * math.pi * 0.35 * (t - 2.0))
            py = 1.70 - 0.38 * s
            torso_pitch, hmd_pitch, l_pitch, r_pitch = -0.68 * s, -0.55 * s, 0.12 * s, 0.12 * s
        else:
            pz += -0.85 * dt
            py = 1.70 + 0.008 * math.sin(2.0 * math.pi * 1.9 * t)
            ph = 2.0 * math.pi * 1.05 * (t - 20.0)
            torso_pitch, hmd_pitch = 0.05 * math.sin(ph), 0.02 * math.sin(ph)
            l_th_p, r_th_p = 0.50 * math.sin(ph), -0.50 * math.sin(ph)
            l_sh_p, r_sh_p = 0.65 * math.sin(ph - 0.65) - 0.25, -0.65 * math.sin(ph - 0.65) - 0.25
        hp = [0.0, float(np.float32(py)), float(np.float32(pz))]
        hr = [float(np.float32(x)) for x in _quat_from_axis_angle_xyzw(1.0, 0.0, 0.0, hmd_pitch)]
        br, ba = [], []
        for k in range(9):
            if k < 3:
                pitch = torso_pitch
            elif k == 3:
                pitch = l_th_p if t >= 20.0 else l_pitch
            elif k == 4:
                pitch = r_th_p if t >= 20.0 else r_pitch
            elif k == 5:
                pitch = l_sh_p if t >= 20.0 else l_pitch
            elif k == 6:
                pitch = r_sh_p if t >= 20.0 else r_pitch
            else:
                pitch = 0.0
            q_phys = _quat_from_axis_angle_xyzw(1.0, 0.0, 0.0, pitch)
            q_off = _quat_from_axis_angle_xyzw(0.0, 1.0, 0.0, math.radians(offs_deg[k] if k < 7 else 0.0))
            br.extend(float(np.float32(x)) for x in _quat_mul_xyzw(q_phys, q_off))
            if t >= 20.0:
                ba.extend(
                    [
                        float(np.float32(0.25 * math.cos(ph))),
                        float(np.float32(0.35 * math.sin(2.0 * ph))),
                        float(np.float32(0.55 * math.sin(ph))),
                    ]
                )
            else:
                ba.extend([0.0, 0.0, 0.0])
        synth_frames.append((t, hp, hr, True, br, ba, [0.0] * 9, [True] * 9))
        t += dt

    cases = [
        ("real_uncoupled", False, False, False, real_frames),
        ("real_coupled_pre_bgref", False, True, True, real_frames),
        ("synth_zone1A_cueBC", False, False, False, synth_frames),
    ]
    buf = bytearray(struct.pack("<i", len(cases)))
    for _, is6t, coupled, with_bg, frames in cases:
        buf.extend(struct.pack("<iBBB", len(frames), 1 if is6t else 0, 1 if coupled else 0, 1 if with_bg else 0))
        for tf, hp, hr, hv, br, ba, bag, bv in frames:
            buf.extend(struct.pack("<d3f4fB36f27f9f9B", tf, *hp, *hr, 1 if hv else 0, *br, *ba, *bag, *(1 if x else 0 for x in bv)))

    om_in = tmp_path / "om_in.bin"
    om_out = tmp_path / "om_out.json"
    om_in.write_bytes(buf)
    kotlin_oracle.run("om", om_in, tiny_ori_weights_path, om_out)
    kt_cases = json.loads(om_out.read_text(encoding="utf-8"))["cases"]

    py_net = AutoHeadingOriKotlinNet.load(tiny_ori_weights_path)
    last_est: OnlineMountingEstimator | None = None
    for idx, (_, is6t, coupled, with_bg, frames) in enumerate(cases):
        est = OnlineMountingEstimator()
        est.enabled = True
        otpe = OnlineTrackerPositionEstimator(None) if coupled else None
        ahr = AutoHeadingRecovery(otpe, py_net if with_bg else None) if coupled else None
        hdf = HighDisturbanceTrackerFilter(enabled=False) if coupled else None
        if coupled and with_bg:
            assert ahr is not None
            ahr.enabled = True
            init_app = [4.0, -3.0, 5.0, -2.0, 3.0, -4.0, 2.0, 0.0, 0.0]
            svf_inf = [12.0, 10.0, 14.0, 9.0, 11.0, 13.0, 12.0, 8.0, 8.0]
            ahr.setAppliedYawDegForTest(init_app)
            ahr.setTargetSafeDegForTest(init_app)
            ahr.setCouplingForBgTest(True, False, svf_inf, 0.95, False, False, False, False)
            bg_res = BackgroundReferenceResult()
            bg_res.valid = True
            bg_res.solveSeq = 1
            bg_res.rc = ahr.currentRc
            bg_res.tPubSec = 10.0
            bg_res.tSolveSec = 9.5
            for k in range(9):
                bg_res.psiBgDeg[k] = init_app[k] + 15.0
                bg_res.lsPub9x9[k * 9 + k] = 0.08
                bg_res.sigmaBgDeg[k] = 3.5
                bg_res.obsState[k] = 2
            for s in range(10):
                ahr.stepBackgroundHeadingFusion(bg_res, 10.1 + s * 0.2, 0.2, ahr.currentRc)
            # Confirm BgRef delta is non-zero so pre-BgRef vs post-BgRef yaw truly differ
            assert abs(ahr.getAppliedYawDeg(0) - ahr.getOnlineAppliedYawDeg(0)) > 0.01

        for tf, hp, hr, hv, br, ba, bag, bv in frames:
            if coupled:
                est.ingestPreHeadingCoupled(tf, hp, hr, hv, br, ba, bag, bv, is6t, ahr, hdf, otpe)
            else:
                est.ingestPreHeading(tf, hp, hr, hv, br, ba, bag, bv, is6t)

        if coupled and with_bg:
            assert ahr is not None
            # Verify OnlineMountingEstimator strictly consumed pre-BgRef online yaw
            for k in range(9):
                assert abs(est._ahAppliedYawDeg9[k] - ahr.getOnlineAppliedYawDeg(k)) <= 1e-12
            assert abs(est._ahAppliedYawDeg9[0] - ahr.getAppliedYawDeg(0)) > 0.01

        py_off = [0.0] * 7
        py_w = [0.0] * 7
        py_y = [0.0] * 7
        est.copyOffsetsDeg(py_off)
        py_mask = est.copyMountSinCos7(py_w, py_y)
        kt = kt_cases[idx]
        assert py_mask == kt["activeMask"]
        assert _max_list_diff(py_off, kt["offsetsDeg"]) <= 1e-5
        assert _max_list_diff(py_w, kt["mountW"]) <= 1e-5
        assert _max_list_diff(py_y, kt["mountY"]) <= 1e-5
        assert abs(est.acceptedSec - kt["acceptedSec"]) <= 1e-6
        assert abs(est.activeStandingSec - kt["activeStandingSec"]) <= 1e-6
        assert abs(est.getYStandEmaForTest() - kt["yStandEma"]) <= 1e-6
        if idx == 2:
            assert py_mask == 0x7F, f"Expected all 7/7 mounting slots active, got mask=0x{py_mask:x}"
        last_est = est

    # Zero bone stretch check on applyDownstreamToBones
    assert last_est is not None
    skel = HumanSkeleton()
    pos_map = (
        (TrackerPosition.HIP, (0.05, 0.10, 0.02, 0.993)),
        (TrackerPosition.WAIST, (-0.04, 0.12, 0.01, 0.992)),
        (TrackerPosition.CHEST, (0.03, -0.08, 0.02, 0.996)),
        (TrackerPosition.LEFT_UPPER_LEG, (0.15, 0.05, -0.02, 0.987)),
        (TrackerPosition.RIGHT_UPPER_LEG, (-0.12, -0.06, 0.03, 0.990)),
        (TrackerPosition.LEFT_LOWER_LEG, (0.20, 0.04, 0.01, 0.979)),
        (TrackerPosition.RIGHT_LOWER_LEG, (-0.18, -0.05, -0.01, 0.982)),
    )
    trackers = []
    for idx, (tp, qxyzw) in enumerate(pos_map):
        tr = Tracker(id=idx + 1, trackerPosition=tp, hasRotation=True, status=TrackerStatus.OK)
        tr.setRotation(Quaternion(qxyzw[3], qxyzw[0], qxyzw[1], qxyzw[2]).unit())
        trackers.append(tr)
    skel.setTrackersFromList(trackers)
    skel.updatePose()
    pre = _measure_bone_lengths(skel)
    assert last_est.applyDownstreamToBones(skel) is True
    post = _measure_bone_lengths(skel)
    assert max(abs(post[k] - pre[k]) * 1000.0 for k in pre) < 1e-4


# ---------------------------------------------------------------------------
# 9. HighDisturbanceTrackerFilter (CMU 143_04.bvh clean + 55 deg poke + 065729 lying)
# ---------------------------------------------------------------------------


def test_high_disturbance_filter_cmu_and_lying_kotlin_parity(
    kotlin_oracle: KotlinOracleRunner,
    cmu_143_04_bvh: pathlib.Path,
    rec_065729: tuple[np.ndarray, np.ndarray],
    tmp_path: pathlib.Path,
) -> None:
    # Opt-in OFF default & 1e-20 FTZ invariants
    assert DEFAULT_POSE_DISAGREEMENT_GUARD_ENABLED is False
    assert DENORMAL_FLUSH_THRESH == 1e-20
    assert flush_denormal(5e-21) == 0.0
    assert flush_denormal(-5e-21) == 0.0
    assert flush_denormal(2e-20) == 2e-20

    props12, dt_cmu, q_seg, v_nat, aw_clean = _load_cmu_120hz_bvh_clean(cmu_143_04_bvh)

    def build_cmu_frames(poke_slot: int | None, poke_deg: float) -> list[tuple[Any, ...]]:
        frames = []
        for i in range(len(q_seg)):
            p = (float(v_nat[i, 0, 0]), float(v_nat[i, 0, 1]), float(v_nat[i, 0, 2]))
            hq = (float(v_nat[i, 0, 6]), float(v_nat[i, 0, 3]), float(v_nat[i, 0, 4]), float(v_nat[i, 0, 5]))
            a27 = [float(x) for x in aw_clean[i].reshape(-1)]
            qs = []
            for k in range(9):
                qx, qy, qz, qw = (float(x) for x in q_seg[i, k])
                if poke_slot is not None and (i % 13 == 5) and k == 2:
                    qw, qx, qy, qz = -qw, -qx, -qy, -qz
                if poke_slot is not None and k == poke_slot and (180 <= i <= 260):
                    ramp = min(1.0, (i - 180) / 10.0)
                    ang = math.radians(poke_deg * ramp)
                    qp = (math.cos(0.5 * ang), math.sin(0.5 * ang), 0.0, 0.0)
                    qw, qx, qy, qz = (float(np.float32(v)) for v in _quat_mul_wxyz(qp, (qw, qx, qy, qz)))
                    a27[k * 3 + 0] += 18.0 * ramp
                    a27[k * 3 + 2] -= 14.0 * ramp
                qs.append((qw, qx, qy, qz))
            frames.append((dt_cmu, p, hq, qs, a27, [True] * 9, True, [0.0] * 9))
        return frames

    d065729, t065729 = rec_065729
    i0, i1 = 224000, 226000
    t_prev = float(t065729[i0])
    lie_frames = []
    for i in range(i0, i1):
        t_cur = float(t065729[i])
        dt = max(1e-4, t_cur - t_prev) if i > i0 else 0.0062
        t_prev = t_cur
        p = tuple(float(np.float32(x)) for x in d065729["native"]["pos"][i, 0])
        h = d065729["native"]["rot"][i, 0]
        hq = (float(np.float32(h[3])), float(np.float32(h[0])), float(np.float32(h[1])), float(np.float32(h[2])))
        qs = [
            (
                float(np.float32(d065729["imu"]["adj_rot"][i, k, 3])),
                float(np.float32(d065729["imu"]["adj_rot"][i, k, 0])),
                float(np.float32(d065729["imu"]["adj_rot"][i, k, 1])),
                float(np.float32(d065729["imu"]["adj_rot"][i, k, 2])),
            )
            for k in range(9)
        ]
        a27 = [float(x) for x in d065729["imu"]["lin_acc"][i, :9].reshape(-1)]
        flags = int(d065729["flags"][i])
        fr9 = [bool((flags >> (HR_FLAG_IMU_CONN_BASE + k)) & 1) for k in range(9)]
        hfr = bool(flags & 1)
        ag9 = [float(x) for x in d065729["imu"]["age_ms"][i, :9]]
        lie_frames.append((dt, p, hq, qs, a27, fr9, hfr, ag9))

    cases = [
        ("cmu_clean", 20, props12, build_cmu_frames(None, 0.0)),
        ("cmu_poke55", 10, props12, build_cmu_frames(5, 55.0)),
        ("real_065729_lying", 40, None, lie_frames),
    ]
    buf = bytearray(struct.pack("<i", len(cases)))
    for _, stride, props, frames in cases:
        buf.extend(struct.pack("<iiB", len(frames), stride, 1 if props is not None else 0))
        if props is not None:
            buf.extend(struct.pack("<12d", *props))
        for dt, p, hq, qs, a27, fr9, hfr, ag9 in frames:
            buf.extend(struct.pack("<d3f4f", dt, *p, *hq))
            for q in qs:
                buf.extend(struct.pack("<4f", *q))
            buf.extend(struct.pack("<27d9BB9d", *a27, *(1 if x else 0 for x in fr9), 1 if hfr else 0, *ag9))

    hdf_in = tmp_path / "hdf_in.bin"
    hdf_out = tmp_path / "hdf_out.json"
    hdf_in.write_bytes(buf)
    kotlin_oracle.run("hdf", hdf_in, hdf_out)
    kt_cases = json.loads(hdf_out.read_text(encoding="utf-8"))["cases"]

    damped_hdf: HighDisturbanceTrackerFilter | None = None
    for idx, (_, _, props, frames) in enumerate(cases):
        hdf = HighDisturbanceTrackerFilter(enabled=True)
        kt_samples = {s["f"]: s for s in kt_cases[idx]["samples"]}
        py_w, py_d, py_r, py_q4 = [0.0] * 9, [0.0] * 9, [0.0] * 9, [0.0] * 4
        max_damped = 0
        max_lie = 0.0

        for f_idx, (dt, p, hq, qs, a27, fr9, hfr, ag9) in enumerate(frames):
            hdf.stepDirect(
                dt,
                Vector3(*p),
                Quaternion(*hq),
                [Quaternion(*q) for q in qs],
                a27, fr9, hfr, True, True, True, None, props, ag9, 0,
            )
            if f_idx in kt_samples:
                ks = kt_samples[f_idx]
                hdf.copyWeights(py_w)
                hdf.copyDNodes(py_d)
                hdf.copyRAccs(py_r)
                assert _max_list_diff(py_w, ks["w"]) <= 1e-9
                assert _max_list_diff(py_d, ks["d"]) <= 1e-9
                assert _max_list_diff(py_r, ks["r"]) <= 1e-9
                assert abs(hdf.getLyingProb() - ks["lyingProb"]) <= 1e-9
                assert hdf.latestDampedCount == ks["dampedCount"]
                assert hdf.isActive == ks["active"]
                max_damped = max(max_damped, hdf.latestDampedCount)
                max_lie = max(max_lie, hdf.getLyingProb())
                for k in range(9):
                    hdf.copyEffectiveSlotQuatWxyz(k, py_q4)
                    kq = ks["qEff"][k]
                    assert _quat_ang_deg_wxyz(tuple(py_q4), tuple(kq)) <= 1e-4
                    assert sum(py_q4[j] * kq[j] for j in range(4)) >= 0.0
                if idx == 1 and hdf.latestDampedCount > 0 and damped_hdf is None:
                    damped_hdf = hdf

        if idx == 1:
            assert max_damped > 0, "55 deg poke must trigger active disturbance damping"
        elif idx == 2:
            assert max_lie > 0.95, f"Real 065729 lying slice must drive lyingProb -> 1.0, got {max_lie}"

    # Zero bone stretch check on damped skeleton application
    assert damped_hdf is not None
    skel = HumanSkeleton()
    pos_map = (
        (TrackerPosition.HEAD, (0.0, 0.0, 0.0, 1.0)),
        (TrackerPosition.HIP, (0.05, 0.10, 0.02, 0.993)),
        (TrackerPosition.WAIST, (-0.04, 0.12, 0.01, 0.992)),
        (TrackerPosition.CHEST, (0.03, -0.08, 0.02, 0.996)),
        (TrackerPosition.LEFT_UPPER_LEG, (0.15, 0.05, -0.02, 0.987)),
        (TrackerPosition.RIGHT_UPPER_LEG, (-0.12, -0.06, 0.03, 0.990)),
        (TrackerPosition.LEFT_LOWER_LEG, (0.20, 0.04, 0.01, 0.979)),
        (TrackerPosition.RIGHT_LOWER_LEG, (-0.18, -0.05, -0.01, 0.982)),
        (TrackerPosition.LEFT_UPPER_ARM, (0.10, 0.08, -0.03, 0.991)),
        (TrackerPosition.RIGHT_UPPER_ARM, (-0.10, -0.08, 0.03, 0.991)),
    )
    trs = []
    for idx, (tp, qxyzw) in enumerate(pos_map):
        tr = Tracker(
            id=idx + 1, trackerPosition=tp, hasRotation=True,
            hasPosition=(tp == TrackerPosition.HEAD), status=TrackerStatus.OK,
        )
        tr.setRotation(Quaternion(qxyzw[3], qxyzw[0], qxyzw[1], qxyzw[2]).unit())
        if tp == TrackerPosition.HEAD:
            tr.position = Vector3(0.0, 1.65, 0.0)
        trs.append(tr)
    skel.setTrackersFromList(trs)
    skel.updatePose()
    pre = _measure_bone_lengths(skel)
    damped_hdf._apply_to_skeleton_bones(skel, None)
    post = _measure_bone_lengths(skel)
    assert max(abs(post[k] - pre[k]) * 1000.0 for k in pre) < 1e-4


# ---------------------------------------------------------------------------
# 10. SessionShiftDetector (real 023041 walk + Phase-1 + Phase-2 2-hit & gross)
# ---------------------------------------------------------------------------


def test_session_shift_detector_kotlin_parity(
    kotlin_oracle: KotlinOracleRunner,
    rec_023041: tuple[np.ndarray, np.ndarray],
    tmp_path: pathlib.Path,
) -> None:
    d023041, t023041 = rec_023041

    def make_walk_frames(
        n_frames: int, dt: float, yaw_offs: list[float],
        leg_spin_after_s: float | None = None, leg_spin_deg: float = 0.0,
    ) -> list[tuple[Any, ...]]:
        frames = []
        t = 0.0
        for _ in range(n_frames):
            hmd_pos = [0.0, float(np.float32(1.65 + 0.02 * math.sin(2.0 * math.pi * 1.8 * t))), float(np.float32(-0.75 * t))]
            hmd_rot = [0.0, 0.0, 0.0, 1.0]
            body_rots = []
            phase = 2.0 * math.pi * 1.1 * t
            for k in range(7):
                pitch = 0.08 * math.sin(phase) if k < 3 else (0.45 * math.sin(phase) if k in (3, 5) else -0.45 * math.sin(phase))
                q_phys = _quat_from_axis_angle_xyzw(1.0, 0.0, 0.0, pitch)
                off_deg = yaw_offs[k]
                if leg_spin_after_s is not None and t >= leg_spin_after_s and k in (3, 5):
                    off_deg += leg_spin_deg
                q_off = _quat_from_axis_angle_xyzw(0.0, 1.0, 0.0, math.radians(off_deg))
                body_rots.extend(float(np.float32(x)) for x in _quat_mul_xyzw(q_phys, q_off))
            frames.append((t, hmd_pos, hmd_rot, True, body_rots, [True] * 7, True, 0.0, [0.0] * 7, False, False))
            t += dt
        return frames

    i0, i1 = 225600, 229600
    t0 = float(t023041[i0])
    real_frames = []
    for i in range(i0, i1):
        t = float(t023041[i]) - t0
        hp = [float(np.float32(x)) for x in d023041["native"]["pos"][i, 0]]
        hr = [float(np.float32(x)) for x in d023041["native"]["rot"][i, 0]]
        flags = int(d023041["flags"][i])
        hv = bool(flags & 1)
        br = [float(np.float32(x)) for x in d023041["imu"]["adj_rot"][i, :7].reshape(-1)]
        bv = [bool((flags >> (HR_FLAG_IMU_CONN_BASE + k)) & 1) for k in range(7)]
        ha = float(d023041["native"]["age_ms"][i, 0])
        ba = [float(np.float32(x)) for x in d023041["imu"]["age_ms"][i, :7]]
        pt = bool(flags & HR_FLAG_PAUSE_TRACKING)
        real_frames.append((t, hp, hr, hv, br, bv, bv[1], ha, ba, pt, False))

    cases = [
        ("real_023041_walk", 16.0, 20.0, real_frames),
        ("synth_phase1", 16.0, 20.0, make_walk_frames(1250, 0.02, [24.0, 0.0, 24.0, 24.0, 0.0, 24.0, 0.0])),
        ("synth_phase2_2hit", 16.0, 20.0, make_walk_frames(3500, 0.02, [0.0] * 7, leg_spin_after_s=22.0, leg_spin_deg=36.0)),
        ("synth_phase2_gross", 16.0, 20.0, make_walk_frames(2250, 0.02, [0.0] * 7, leg_spin_after_s=22.0, leg_spin_deg=52.0)),
    ]
    buf = bytearray(struct.pack("<i", len(cases)))
    for _, thr, hor, frames in cases:
        buf.extend(struct.pack("<idd", len(frames), thr, hor))
        for t, hp, hr, hv, br, bv, hw, ha, ba, pt, hs in frames:
            buf.extend(
                struct.pack(
                    "<d3f4fB28f7BBd7fBB",
                    t, *hp, *hr, 1 if hv else 0, *br,
                    *(1 if x else 0 for x in bv), 1 if hw else 0,
                    ha, *ba, 1 if pt else 0, 1 if hs else 0,
                )
            )

    ssd_in = tmp_path / "ssd_in.bin"
    ssd_out = tmp_path / "ssd_out.json"
    ssd_in.write_bytes(buf)
    kotlin_oracle.run("ssd", ssd_in, ssd_out)
    kt_cases = json.loads(ssd_out.read_text(encoding="utf-8"))["cases"]

    fields_eq = ("shiftDetected", "dominantCue", "dismissed", "evaluated", "locoFound")
    fields_num = (
        "maxShiftDeg", "torWalkDeg", "interTorDeg", "locHingeDeg", "yrHingeDeg",
        "tLocoS", "activeElapsedS", "thresholdDeg", "windowHorizonS",
    )

    for idx, (_, thr, hor, frames) in enumerate(cases):
        det = SessionShiftDetector(shiftThresholdDeg=thr, windowHorizonS=hor)
        for t, hp, hr, hv, br, bv, hw, ha, ba, pt, hs in frames:
            det.ingestSample(t, hp, hr, hv, br, bv, hw, ha, ba, pt, hs)
        py_pre = det.snapshot()
        py_eval = det.evaluateWindowNow()
        kt_case = kt_cases[idx]
        for py_s, kt_s in ((py_pre, kt_case["pre"]), (py_eval, kt_case["eval"])):
            for k in fields_eq:
                assert getattr(py_s, k) == kt_s[k]
            for k in fields_num:
                pv, kv = float(getattr(py_s, k)), float(kt_s[k])
                if not (math.isnan(pv) and math.isnan(kv)):
                    assert abs(pv - kv) <= 1e-8
        if idx in (1, 2, 3):
            assert py_eval.shiftDetected is True


# ---------------------------------------------------------------------------
# 11. Clean Start/Shutdown 5-Cycle RSS Leak, Lazy Torch, & Zero-Zombie Check
# ---------------------------------------------------------------------------


_CLEAN_START_SHUTDOWN_RSS_CHILD_SCRIPT = r"""
import gc
import json
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import psutil

from shark_py.shark.analytical_smooth_spine import AnalyticalSmoothSpine
from shark_py.shark.auto_heading_recovery import AutoHeadingRecovery
from shark_py.shark.high_disturbance_filter import HighDisturbanceTrackerFilter
from shark_py.shark.hmd_recenter_guard import HmdRecenterGuard
from shark_py.shark.online_mounting import OnlineMountingEstimator
from shark_py.shark.otpe import OnlineTrackerPositionEstimator
from shark_py.shark.seated_lying_drift import SeatedLyingDriftEstimator
from shark_py.shark.session_shift_detector import SessionShiftDetector
from shark_py.shark.tiny_ori import AutoHeadingOriKotlinNet
from shark_py.shark.tracker_accel_polarity import TrackerAccelPolarityMonitor
from shark_py.slimevr.human_skeleton import HumanPoseManager
from shark_py.slimevr.math_quat import Quaternion, Vector3
from shark_py.slimevr.tracker import IMUType, Tracker, TrackerPosition, TrackerStatus

weights_path = sys.argv[1]
proc = psutil.Process()
rss_mb = []

q_win = np.zeros((16, 9, 4), dtype=np.float32)
q_win[:, :, 3] = 1.0
v_win = np.zeros((16, 3, 7), dtype=np.float32)
v_win[:, 0, 1] = 1.65
v_win[:, :, 6] = 1.0
q7 = [Quaternion.IDENTITY] * 7
q9 = [Quaternion.IDENTITY] * 9
r81 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] * 9
a27 = [0.0] * 27
ag9 = [2.0] * 9
fr9 = [True] * 9

for _cycle in range(5):
    head = Tracker(
        id=0, name="head", displayName="head", trackerPosition=TrackerPosition.HEAD,
        hasPosition=True, hasRotation=True, allowVelocity=True, isHmd=True, status=TrackerStatus.OK,
    )
    head.setPosition(Vector3(0.0, 1.65, 0.0))
    head.setRotation(Quaternion.IDENTITY)
    body_pos = (
        TrackerPosition.HIP, TrackerPosition.WAIST, TrackerPosition.CHEST,
        TrackerPosition.LEFT_UPPER_LEG, TrackerPosition.RIGHT_UPPER_LEG,
        TrackerPosition.LEFT_LOWER_LEG, TrackerPosition.RIGHT_LOWER_LEG,
    )
    body = []
    for idx, tp in enumerate(body_pos):
        tr = Tracker(
            id=idx + 1, name=f"imu{idx}", displayName=f"imu{idx}", trackerPosition=tp,
            hasRotation=True, hasAcceleration=True, imuType=IMUType.BMI270,
            allowReset=True, status=TrackerStatus.OK,
        )
        tr.setRotation(Quaternion.IDENTITY)
        body.append(tr)
    hpm = HumanPoseManager(trackers=[head] + body)
    skel = hpm.skeleton
    assert skel is not None

    spine = AnalyticalSmoothSpine(skel)
    guard = HmdRecenterGuard()
    pol = TrackerAccelPolarityMonitor()
    net = AutoHeadingOriKotlinNet.load(weights_path, dtype=np.float32)
    seated = SeatedLyingDriftEstimator(staggerBlocks=False)
    otpe = OnlineTrackerPositionEstimator(skel)
    otpe.enabled = True
    ahr = AutoHeadingRecovery(otpe, net)
    ahr.enabled = True
    om = OnlineMountingEstimator()
    om.enabled = True
    hdf = HighDisturbanceTrackerFilter(enabled=True)
    ssd = SessionShiftDetector()

    ahr.startWorker()
    worker_thread = ahr._workerThread

    cur_app = [0.0] * 9
    out_delta = [0.0] * 9
    br36 = [0.0, 0.0, 0.0, 1.0] * 9
    br28 = [0.0, 0.0, 0.0, 1.0] * 7
    for step in range(30):
        now_ns = 1_000_000_000 + step * 20_000_000
        head.lastDataTickNs = now_ns
        for b in body:
            b.lastDataTickNs = now_ns
        skel.updatePose(now_ns)
        spine.stepDirect(Vector3(0.0, 1.65, 0.0), Quaternion.IDENTITY, q7, 0.02, True, True, 0.0, False, None)
        guard.update(head, body[:3], now_ns)
        pol.ingestDirect(now_ns, [0.0, 1.65, 0.0], [0.0, 0.0, 0.0, 1.0], True, br36, a27, 0x1FF, 0x1FF, br36, 0x1FF)
        seated.stepTick(
            0.02, False, True, True, True,
            [0.0] * 9, [0.0] * 9, [0.0] * 9, [1.0] * 9, [0.0] * 9,
            fr9, [0.0] * 9, [1.0] * 9, cur_app, out_delta, 0,
        )
        otpe.stepDirect(0.02, a27, r81, [0.0, 1.65, 0.0], ag9)
        ahr.ingestDirect5HzAnd25Hz(
            q9,
            Vector3(0.0, 1.65, 0.0), Quaternion.IDENTITY,
            Vector3(-0.2, 1.2, -0.2), Quaternion.IDENTITY,
            Vector3(0.2, 1.2, -0.2), Quaternion.IDENTITY,
            (step % 10 == 0), (step % 2 == 0), 0.02, q9, a27, True, fr9,
        )
        om.ingestPreHeadingCoupled(
            step * 0.02, [0.0, 1.65, 0.0], [0.0, 0.0, 0.0, 1.0], True,
            br36, a27, [2.0] * 9, fr9, False, ahr, hdf, otpe,
        )
        hdf.stepDirect(
            0.02, Vector3(0.0, 1.65, 0.0), Quaternion.IDENTITY, q9,
            a27, fr9, True, True, True, True, otpe, None, ag9, 0,
        )
        ssd.ingestSample(
            step * 0.02, [0.0, 1.65, 0.0], [0.0, 0.0, 0.0, 1.0], True,
            br28, [True] * 7, True, 2.0, [2.0] * 7, False, False,
        )
    _ = net.infer(q_win.reshape(-1), v_win.reshape(-1), 16)
    _ = otpe.solveAndCheckGreen()
    _ = ssd.evaluateWindowNow()

    ahr.stopWorker()
    if worker_thread is not None:
        worker_thread.join(timeout=2.0)
        assert not worker_thread.is_alive()
    ahr.reset()
    spine.reset()
    guard.reset()
    pol.reset()
    seated.reset()
    otpe.resetCold(None)
    om.reset()
    hdf.reset()
    ssd.resetSession()

    del worker_thread, ssd, hdf, om, ahr, otpe, seated, net, pol, guard, spine, skel, hpm, body, head
    gc.collect()
    rss_mb.append(proc.memory_info().rss / (1024.0 * 1024.0))

steady_delta_mb = max(rss_mb[1:]) - rss_mb[1]
payload = {
    "rss_mb": rss_mb,
    "steady_delta_mb": steady_delta_mb,
    "torch_loaded": "torch" in sys.modules,
    "children_count": len(proc.children(recursive=True)),
}
print(json.dumps(payload))
"""


def test_online_core_clean_start_shutdown_rss_and_zero_zombies(
    tiny_ori_weights_path: pathlib.Path,
) -> None:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{_PROJECT_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(_PROJECT_ROOT)
    )

    cp = subprocess.run(
        [sys.executable, "-c", _CLEAN_START_SHUTDOWN_RSS_CHILD_SCRIPT, str(tiny_ori_weights_path)],
        cwd=str(_PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert cp.returncode == 0, (
        f"Isolated RSS child failed (rc={cp.returncode}):\n"
        f"stdout:\n{cp.stdout}\nstderr:\n{cp.stderr}"
    )
    out_lines = [ln.strip() for ln in cp.stdout.splitlines() if ln.strip()]
    assert out_lines, f"Isolated RSS child emitted no output:\nstderr:\n{cp.stderr}"
    data = json.loads(out_lines[-1])

    rss_mb = [float(x) for x in data["rss_mb"]]
    assert len(rss_mb) == 5, f"Expected 5 RSS samples, got {rss_mb}"
    steady_delta_mb = float(data["steady_delta_mb"])
    assert steady_delta_mb <= 2.0, (
        f"RSS leak across cycles 2..5: delta={steady_delta_mb:.3f} MB, trace={rss_mb}"
    )
    assert data["torch_loaded"] is False
    assert int(data["children_count"]) == 0
    assert "torch" not in sys.modules
    assert psutil.Process().children(recursive=True) == []


# ---------------------------------------------------------------------------
# 12. Track-B Hygiene (pure ASCII, zero scratch paths, zero real names)
# ---------------------------------------------------------------------------


def test_track_b_hygiene_pure_ascii_and_no_scratch_paths() -> None:
    shark_dir = pathlib.Path(shark_py.__file__).resolve().parent / "shark"
    files_to_scan = [shark_dir / name for name in TRACK_B_MODULE_FILES] + [_THIS_FILE]

    forbidden_scratch = "to_" + "delete"
    # Construct any sensitive real-name tokens dynamically so this file stays clean
    forbidden_names = (
        "mar" + "cus",
        "ni" + "kki",
        "man" + "ok",
    )

    for path in files_to_scan:
        assert path.is_file(), f"Missing Track-B file: {path}"
        raw = path.read_bytes()
        non_ascii = [i for i, b in enumerate(raw) if b > 127]
        assert not non_ascii, f"Non-ASCII bytes in {path.name}: offsets={non_ascii[:5]}"
        lower = raw.decode("ascii").lower()
        assert forbidden_scratch not in lower, f"Forbidden scratch path token found in {path.name}"
        for bad_name in forbidden_names:
            assert bad_name not in lower, f"Forbidden real-name token found in {path.name}"
