"""Tier 1 regression tests for RefSeededReplayRunner pre-mount lever conversion.

Invariant:
  1. Offline Reference (.ref.npz / seed_json) stores u_hat_ref[0..8][0..5] and
     u_ch_vec[0..2] in the post-mount bone frame R_post = R_pre * Ry(-m), while
     live OnlineTrackerPositionEstimator (OTPE), Svf4FastObserver, and
     BackgroundReferenceEstimator operate in the pre-mount R_pre frame.
     Physical endpoint identity R_pre * u_seed == R_post * u_ref requires
     u_seed = Ry(-m) * u_ref across all 9 edges (E0..E8, including E8 HIP<->CHEST
     and E6/E7 arms) and chest-to-neck u_ch_vec (slot 2), for 9T/6T/7T
     topologies, unclamped |m| > 30 deg, zero-mount bit-identity, and defensive
     null/short/NaN/Inf handling without mutating caller arrays.
  2. Real end-to-end RefSeededReplayRunner CLI subprocess replay on synthetic
     SLIMEHR1 captures produces frame-0 SLIMELV2 u_hat_live satisfying
     ||R_pre * u_live - R_post * u_ref|| < 1e-5 m and matching
     compare_live_vs_reference u_ref_common within < 1e-4 cm for both 9T and 6T,
     while --shark-off Stock overlay outputs remain bit-exact identical when
     u_hat_ref and u_ch_vec vary.
Tier:
  Tier 1 (parallel-safe, isolated tmp_path / tmp_path_factory, zero shared
  mutable state; 4-case CLI batch runs in parallel and collects by index).
Headroom budget:
  Up to 4 short -Xmx128m child JVMs capped by max(1, cpu_count - 2),
  < 512 MB combined RAM, < 8 s wall.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_TOOLS_DIR = _REPO_ROOT / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import compare_live_vs_reference as _clvr  # noqa: E402
import read_highrate_rec as _rhr  # noqa: E402
import run_etalon_check as _rec  # noqa: E402

# Edge topology matching OnlineTrackerPositionEstimator.ALL_EDGES:
# (edge_idx, parent_slot, child_slot)
_EDGES_9: tuple[tuple[int, int, int], ...] = (
    (0, 0, 1),  # HIP -> WAIST
    (1, 1, 2),  # WAIST -> CHEST
    (2, 0, 3),  # HIP -> L_TH
    (3, 0, 4),  # HIP -> R_TH
    (4, 3, 5),  # L_TH -> L_SH
    (5, 4, 6),  # R_TH -> R_SH
    (6, 2, 7),  # CH -> L_UA
    (7, 2, 8),  # CH -> R_UA
    (8, 0, 2),  # HIP -> CHEST (direct loop chord)
)


def _resolve_slimevr_server_and_jar() -> tuple[Path, Path] | None:
    """Locate sibling/ancestor SlimeVR-Server directory and dist/slimevr.jar."""
    env_dir = os.environ.get("SLIMEVR_SERVER_DIR")
    if env_dir:
        cand = Path(env_dir)
        jar = cand / "dist" / "slimevr.jar"
        if jar.is_file():
            return cand, jar
    for anc in (_REPO_ROOT, *_REPO_ROOT.parents):
        cand = anc / "SlimeVR-Server"
        jar = cand / "dist" / "slimevr.jar"
        if jar.is_file():
            return cand, jar
        local_jar = anc / "dist" / "slimevr.jar"
        if local_jar.is_file():
            return anc, local_jar
    return None


@pytest.fixture(scope="module")
def java_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Compile RefSeededReplayRunner.java once per worker into an isolated temp dir."""
    found = _resolve_slimevr_server_and_jar()
    if found is None:
        pytest.skip("SlimeVR-Server/dist/slimevr.jar not present")
    slimevr_dir, jar_path = found
    try:
        javac_path, java_path, _ = _rec.find_jdk_tools(slimevr_dir)
    except FileNotFoundError:
        pytest.skip("JDK 17 javac/java not present")

    runner_java = _TOOLS_DIR / "RefSeededReplayRunner.java"
    assert runner_java.is_file(), f"Missing runner source: {runner_java}"
    classes_dir = tmp_path_factory.mktemp("eq0_lever_runner_classes")
    _rec.ensure_java_runner_compiled(
        runner_java=runner_java,
        main_class="RefSeededReplayRunner",
        jar_path=jar_path,
        class_cache_dir=classes_dir,
        javac_path=javac_path,
    )
    return {
        "slimevr_dir": slimevr_dir,
        "jar_path": jar_path,
        "javac_path": javac_path,
        "java_path": java_path,
        "classes_dir": classes_dir,
    }


def _ry_mat3(angle_rad: float) -> np.ndarray:
    """Right-handed Y-up rotation matrix Ry(angle_rad)."""
    c = float(np.cos(angle_rad))
    s = float(np.sin(angle_rad))
    return np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ],
        dtype=np.float64,
    )


def _euler_xyz_quat_xyzw(rx: float, ry: float, rz: float) -> np.ndarray:
    """Build unit quaternion (x, y, z, w) for Rz(rz) * Rx(rx) * Ry(ry)."""
    cx, sx = np.cos(0.5 * rx), np.sin(0.5 * rx)
    cy, sy = np.cos(0.5 * ry), np.sin(0.5 * ry)
    cz, sz = np.cos(0.5 * rz), np.sin(0.5 * rz)

    def _qmul(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        ax, ay, az, aw = a
        bx, by, bz, bw = b
        return (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        )

    qz = (0.0, 0.0, float(sz), float(cz))
    qx = (float(sx), 0.0, 0.0, float(cx))
    qy = (0.0, float(sy), 0.0, float(cy))
    q = np.array(_qmul(_qmul(qz, qx), qy), dtype=np.float64)
    q /= float(np.linalg.norm(q))
    return q


def _quat_xyzw_to_mat3(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion (x, y, z, w) to 3x3 rotation matrix."""
    x, y, z, w = [float(v) for v in q]
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _write_synthetic_slimebin(
    path: Path,
    *,
    n_frames: int,
    imu_quats_xyzw: np.ndarray,
    layout: int,
) -> None:
    """Write a minimal valid 200 Hz SLIMEHR1 binary capture."""
    assert imu_quats_xyzw.shape == (9, 4)
    header = struct.pack("<8s6i", _rhr.MAGIC, 1, _rhr.RECORD_BYTES, 3, 9, 7, 0)
    recs = np.zeros(n_frames, dtype=_rhr.REC_DTYPE)

    t0_ns = 1_000_000_000_000
    dt_ns = 5_000_000  # 200 Hz
    active_imus = (0, 2, 3, 4, 5, 6) if layout == 6 else tuple(range(9))

    flags = np.uint32(0)
    flags |= np.uint32(1 << 0)   # HEAD updated
    flags |= np.uint32(1 << 12)  # HEAD connected
    for j in active_imus:
        flags |= np.uint32(1 << (3 + j))   # IMU updated
        flags |= np.uint32(1 << (15 + j))  # IMU connected

    recs["nano_time"] = t0_ns + np.arange(n_frames, dtype=np.int64) * dt_ns
    recs["wall_ms"] = 1_700_000_000_000 + np.arange(n_frames, dtype=np.int64) * 5
    recs["flags"] = flags
    recs["reset_counter"] = 0
    recs["seq_num"] = np.arange(n_frames, dtype=np.int32)
    recs["dropped_frames"] = 0

    # Upright calm HMD at y = 1.65 m
    recs["native"]["pos"][:, 0, :] = np.array([0.0, 1.65, 0.0], dtype=np.float32)
    recs["native"]["rot"][:, 0, :] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    recs["native"]["age_ms"][:, 0] = np.float32(2.0)
    recs["native"]["age_ms"][:, 1] = np.float32(-1.0)
    recs["native"]["age_ms"][:, 2] = np.float32(-1.0)

    # Constant calm unit quaternions on IMUs so OTPE stays locked-GREEN on frame 0..19
    for j in range(9):
        q32 = imu_quats_xyzw[j].astype(np.float32)
        recs["imu"]["raw_rot"][:, j, :] = q32
        recs["imu"]["adj_rot"][:, j, :] = q32
        recs["imu"]["lin_acc"][:, j, :] = np.float32(0.0)
        recs["imu"]["age_ms"][:, j] = np.float32(2.0 if j in active_imus else -1.0)

    path.write_bytes(header + recs.tobytes())


_JAVA_HARNESS_SRC = r"""
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator;
import java.util.Arrays;

public final class Eq0LeverFrameHarness {
    private static final double TOL_M = 1e-12;

    private static double[] ryMat3(double rad) {
        double c = Math.cos(rad);
        double s = Math.sin(rad);
        return new double[]{
            c, 0.0, s,
            0.0, 1.0, 0.0,
            -s, 0.0, c
        };
    }

    private static double[] rxMat3(double rad) {
        double c = Math.cos(rad);
        double s = Math.sin(rad);
        return new double[]{
            1.0, 0.0, 0.0,
            0.0, c, -s,
            0.0, s, c
        };
    }

    private static double[] rzMat3(double rad) {
        double c = Math.cos(rad);
        double s = Math.sin(rad);
        return new double[]{
            c, -s, 0.0,
            s, c, 0.0,
            0.0, 0.0, 1.0
        };
    }

    private static double[] mulMat3(double[] a, double[] b) {
        double[] out = new double[9];
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                out[r * 3 + c] =
                    a[r * 3 + 0] * b[0 * 3 + c] +
                    a[r * 3 + 1] * b[1 * 3 + c] +
                    a[r * 3 + 2] * b[2 * 3 + c];
            }
        }
        return out;
    }

    private static double[] mulMat3Vec3(double[] m, double x, double y, double z) {
        return new double[]{
            m[0] * x + m[1] * y + m[2] * z,
            m[3] * x + m[4] * y + m[5] * z,
            m[6] * x + m[7] * y + m[8] * z
        };
    }

    private static double endpointErr(
        double[] rPre,
        double sx, double sy, double sz,
        double[] rPost,
        double rx, double ry, double rz
    ) {
        double[] pLive = mulMat3Vec3(rPre, sx, sy, sz);
        double[] pRef = mulMat3Vec3(rPost, rx, ry, rz);
        double dx = pLive[0] - pRef[0];
        double dy = pLive[1] - pRef[1];
        double dz = pLive[2] - pRef[2];
        return Math.sqrt(dx * dx + dy * dy + dz * dz);
    }

    private static void check(boolean cond, String msg) {
        if (!cond) {
            throw new AssertionError("FAIL: " + msg);
        }
    }

    private static double[][] makeRPre9() {
        double[][] rPre = new double[9][];
        double[] rolls =  { 0.17, -0.23,  0.31, -0.19,  0.29, -0.41,  0.13, -0.37,  0.22 };
        double[] pitches = { -0.28, 0.14, -0.35,  0.42, -0.16,  0.25, -0.33,  0.19, -0.27 };
        double[] yaws =   { 0.61, -0.84,  1.12, -0.53,  0.97, -1.31,  0.44, -0.76,  1.45 };
        for (int s = 0; s < 9; s++) {
            rPre[s] = mulMat3(mulMat3(rzMat3(rolls[s]), rxMat3(pitches[s])), ryMat3(yaws[s]));
        }
        return rPre;
    }

    private static double[][] makeRPost9(double[][] rPre, double[] mDeg9) {
        double[][] rPost = new double[9][];
        for (int s = 0; s < 9; s++) {
            rPost[s] = mulMat3(rPre[s], ryMat3(Math.toRadians(-mDeg9[s])));
        }
        return rPost;
    }

    private static double[][] sampleUHatRef9x6() {
        return new double[][]{
            {  0.025,  0.045, -0.092, -0.018, -0.085, -0.064 }, // E0: HIP->WAIST
            { -0.014,  0.105, -0.071,  0.031, -0.142,  0.118 }, // E1: WAIST->CHEST
            { -0.115, -0.055, -0.088, -0.036,  0.245,  0.062 }, // E2: HIP->L_TH
            {  0.112, -0.058, -0.091,  0.039,  0.251,  0.057 }, // E3: HIP->R_TH
            { -0.029, -0.135,  0.074, -0.022,  0.278, -0.061 }, // E4: L_TH->L_SH
            {  0.033, -0.138,  0.069,  0.026,  0.282, -0.058 }, // E5: R_TH->R_SH
            { -0.155,  0.078,  0.112,  0.052,  0.128, -0.044 }, // E6: CH->L_UA
            {  0.158,  0.081,  0.109, -0.049,  0.131, -0.047 }, // E7: CH->R_UA
            {  0.022,  0.125, -0.084,  0.028, -0.176,  0.109 }  // E8: HIP->CHEST
        };
    }

    private static double[][] deepCopy(double[][] a) {
        double[][] c = new double[a.length][];
        for (int i = 0; i < a.length; i++) {
            c[i] = (a[i] != null) ? a[i].clone() : null;
        }
        return c;
    }

    private static void assertAllFiniteOtpe(OnlineTrackerPositionEstimator strap, String tag) {
        double[] u6 = new double[6];
        double[] snap54 = new double[54];
        strap.copyOnlineStrapSnapshot(snap54);
        double[][] headEdges = new double[9][6];
        double[] headUCh = new double[3];
        double[] headEig = new double[9];
        strap.copyHeadingSnapshot(headEdges, headUCh, headEig);
        double[] uCh = strap.getUChHat();
        for (int e = 0; e < 9; e++) {
            strap.copyEdgeU(e, u6);
            for (int c = 0; c < 6; c++) {
                check(Double.isFinite(u6[c]), tag + ": uHat non-finite e=" + e + " c=" + c);
                check(Double.isFinite(snap54[e * 6 + c]), tag + ": uOnlineHat non-finite e=" + e + " c=" + c);
                check(Double.isFinite(headEdges[e][c]), tag + ": headingEdges non-finite e=" + e + " c=" + c);
            }
            check(Double.isFinite(headEig[e]), tag + ": headingEig non-finite e=" + e);
        }
        for (int c = 0; c < 3; c++) {
            check(Double.isFinite(uCh[c]), tag + ": uChHat non-finite c=" + c);
            check(Double.isFinite(headUCh[c]), tag + ": headUCh non-finite c=" + c);
        }
    }

    private static void verify9T(double[][] rPre) {
        OnlineTrackerPositionEstimator strap = new OnlineTrackerPositionEstimator();
        strap.setActiveTopology(true, true, true);
        double[] mDeg9 = { 17.25, -34.5, 90.0, -90.0, 48.75, -132.5, 65.0, -42.5, 118.25 };
        double[][] rPost = makeRPost9(rPre, mDeg9);
        double[][] uRef = sampleUHatRef9x6();
        double[] uMinEig = { 75.0, 82.0, 91.0, 88.0, 110.0, 105.0, 60.0, 60.0, 95.0 };
        double[] uChRef = { 0.042, 0.215, -0.088 };

        double[][] uRefOrig = deepCopy(uRef);
        double[] uMinEigOrig = uMinEig.clone();
        double[] uChOrig = uChRef.clone();
        double[] mDegOrig = mDeg9.clone();

        RefSeededReplayRunner.seedStrapsFromPostMountReference(strap, uRef, uMinEig, uChRef, mDeg9);

        // Non-mutation of caller inputs
        for (int e = 0; e < 9; e++) {
            for (int c = 0; c < 6; c++) {
                check(Double.doubleToRawLongBits(uRef[e][c]) == Double.doubleToRawLongBits(uRefOrig[e][c]),
                    "9T: mutated uHatRef9x6");
            }
            check(Double.doubleToRawLongBits(uMinEig[e]) == Double.doubleToRawLongBits(uMinEigOrig[e]),
                "9T: mutated uMinEig9");
            check(Double.doubleToRawLongBits(mDeg9[e]) == Double.doubleToRawLongBits(mDegOrig[e]),
                "9T: mutated mRefDeg9");
        }
        for (int c = 0; c < 3; c++) {
            check(Double.doubleToRawLongBits(uChRef[c]) == Double.doubleToRawLongBits(uChOrig[c]),
                "9T: mutated uChVec3");
        }

        check(strap.isLockedGreen(), "9T: expected isLockedGreen=true");
        check(strap.nGreenEdges() == 8, "9T: expected nGreenEdges=8, got " + strap.nGreenEdges());
        check(strap.isUChLocked(), "9T: expected isUChLocked=true");

        double[] snap54 = new double[54];
        int lockedMask = strap.copyOnlineStrapSnapshot(snap54);
        int expectedMask9T = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 8);
        check(lockedMask == expectedMask9T, "9T: unexpected lockedMask=" + lockedMask);

        double[][] headEdges = new double[9][6];
        double[] headUCh = new double[3];
        double[] headEig = new double[9];
        strap.copyHeadingSnapshot(headEdges, headUCh, headEig);

        OnlineTrackerPositionEstimator.EdgeDef[] allEdges = OnlineTrackerPositionEstimator.Companion.getALL_EDGES();
        check(allEdges.length == 9, "expected 9 edges in ALL_EDGES");
        double[] uEdge = new double[6];
        double[] uPrior = new double[6];
        for (OnlineTrackerPositionEstimator.EdgeDef ed : allEdges) {
            int e = ed.getIndex();
            int p = ed.getParent();
            int ch = ed.getChild();
            check(strap.isEdgeGreen(e), "9T: edge not green e=" + e);
            strap.copyEdgeU(e, uEdge);
            strap.copyEdgePrior(e, uPrior);
            for (int c = 0; c < 6; c++) {
                check(Double.doubleToRawLongBits(uEdge[c]) == Double.doubleToRawLongBits(uPrior[c]),
                    "9T: uPrior mismatch e=" + e);
                check(Double.doubleToRawLongBits(uEdge[c]) == Double.doubleToRawLongBits(snap54[e * 6 + c]),
                    "9T: uOnlineHat mismatch e=" + e);
            }
            double ep = endpointErr(rPre[p], uEdge[0], uEdge[1], uEdge[2], rPost[p], uRef[e][0], uRef[e][1], uRef[e][2]);
            double ec = endpointErr(rPre[ch], uEdge[3], uEdge[4], uEdge[5], rPost[ch], uRef[e][3], uRef[e][4], uRef[e][5]);
            check(ep < TOL_M, "9T: parent endpoint err e=" + e + " err=" + ep);
            check(ec < TOL_M, "9T: child endpoint err e=" + e + " err=" + ec);
            if (e != 6 && e != 7) {
                double hep = endpointErr(rPre[p], headEdges[e][0], headEdges[e][1], headEdges[e][2],
                    rPost[p], uRef[e][0], uRef[e][1], uRef[e][2]);
                double hec = endpointErr(rPre[ch], headEdges[e][3], headEdges[e][4], headEdges[e][5],
                    rPost[ch], uRef[e][3], uRef[e][4], uRef[e][5]);
                check(hep < TOL_M && hec < TOL_M, "9T: headingSnapshot err e=" + e);
            }
        }

        double[] uChGot = strap.getUChHat();
        double eUCh = endpointErr(rPre[2], uChGot[0], uChGot[1], uChGot[2], rPost[2], uChRef[0], uChRef[1], uChRef[2]);
        double eHeadUCh = endpointErr(rPre[2], headUCh[0], headUCh[1], headUCh[2], rPost[2], uChRef[0], uChRef[1], uChRef[2]);
        check(eUCh < TOL_M, "9T: uChHat endpoint err=" + eUCh);
        check(eHeadUCh < TOL_M, "9T: headUCh endpoint err=" + eHeadUCh);
        // Non-triviality check: m[2] = +90 deg must meaningfully rotate uChVec3
        double diffCh = Math.hypot(uChGot[0] - uChRef[0], uChGot[2] - uChRef[2]);
        check(diffCh > 0.05, "9T: expected non-trivial uCh rotation, diff=" + diffCh);
    }

    private static void verify6T(double[][] rPre) {
        OnlineTrackerPositionEstimator strap = new OnlineTrackerPositionEstimator();
        strap.setActiveTopology(false, false, false);
        double[][] preInitU = new double[9][6];
        double[] preInitSnap = new double[54];
        for (int e = 0; e < 9; e++) {
            strap.copyEdgeU(e, preInitU[e]);
        }
        strap.copyOnlineStrapSnapshot(preInitSnap);

        double[] mDeg9 = { -28.5, 19.0, 54.25, -73.0, 41.5, -90.0, 112.75, 25.0, -35.0 };
        double[][] rPost = makeRPost9(rPre, mDeg9);
        double[][] uRef = sampleUHatRef9x6();
        double[] uMinEig = { 70.0, 70.0, 85.0, 85.0, 95.0, 95.0, 70.0, 70.0, 90.0 };
        double[] uChRef = { -0.031, 0.195, -0.077 };

        RefSeededReplayRunner.seedStrapsFromPostMountReference(strap, uRef, uMinEig, uChRef, mDeg9);

        double[] snap54 = new double[54];
        int lockedMask = strap.copyOnlineStrapSnapshot(snap54);
        int expectedMask6T = (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 8);
        check(lockedMask == expectedMask6T, "6T: unexpected lockedMask=" + lockedMask);
        check(strap.isLockedGreen(), "6T: expected isLockedGreen=true");
        check(strap.nGreenEdges() == 5, "6T: expected nGreenEdges=5, got " + strap.nGreenEdges());

        double[][] headEdges = new double[9][6];
        double[] headUCh = new double[3];
        double[] headEig = new double[9];
        strap.copyHeadingSnapshot(headEdges, headUCh, headEig);

        OnlineTrackerPositionEstimator.EdgeDef[] allEdges = OnlineTrackerPositionEstimator.Companion.getALL_EDGES();
        double[] uEdge = new double[6];
        for (OnlineTrackerPositionEstimator.EdgeDef ed : allEdges) {
            int e = ed.getIndex();
            boolean isActive6T = (e == 2 || e == 3 || e == 4 || e == 5 || e == 8);
            strap.copyEdgeU(e, uEdge);
            if (isActive6T) {
                check(strap.isEdgeGreen(e), "6T: active edge not green e=" + e);
                int p = ed.getParent();
                int ch = ed.getChild();
                double ep = endpointErr(rPre[p], uEdge[0], uEdge[1], uEdge[2], rPost[p], uRef[e][0], uRef[e][1], uRef[e][2]);
                double ec = endpointErr(rPre[ch], uEdge[3], uEdge[4], uEdge[5], rPost[ch], uRef[e][3], uRef[e][4], uRef[e][5]);
                double hep = endpointErr(rPre[p], headEdges[e][0], headEdges[e][1], headEdges[e][2],
                    rPost[p], uRef[e][0], uRef[e][1], uRef[e][2]);
                double hec = endpointErr(rPre[ch], headEdges[e][3], headEdges[e][4], headEdges[e][5],
                    rPost[ch], uRef[e][3], uRef[e][4], uRef[e][5]);
                check(ep < TOL_M && ec < TOL_M && hep < TOL_M && hec < TOL_M, "6T: endpoint err e=" + e);
            } else {
                check(!strap.isEdgeGreen(e), "6T: inactive edge falsely green e=" + e);
                for (int c = 0; c < 6; c++) {
                    check(Double.doubleToRawLongBits(uEdge[c]) == Double.doubleToRawLongBits(preInitU[e][c]),
                        "6T: inactive edge uHat corrupted e=" + e);
                    check(Double.doubleToRawLongBits(snap54[e * 6 + c]) == Double.doubleToRawLongBits(preInitSnap[e * 6 + c]),
                        "6T: inactive edge uOnlineHat corrupted e=" + e);
                }
            }
        }
        double[] uChGot = strap.getUChHat();
        check(endpointErr(rPre[2], uChGot[0], uChGot[1], uChGot[2], rPost[2], uChRef[0], uChRef[1], uChRef[2]) < TOL_M,
            "6T: uChHat endpoint err");
        check(endpointErr(rPre[2], headUCh[0], headUCh[1], headUCh[2], rPost[2], uChRef[0], uChRef[1], uChRef[2]) < TOL_M,
            "6T: headUCh endpoint err");
    }

    private static void verify7T(double[][] rPre) {
        OnlineTrackerPositionEstimator strap = new OnlineTrackerPositionEstimator();
        strap.setActiveTopology(true, false, false);
        double[][] preInitU = new double[9][6];
        double[] preInitSnap = new double[54];
        for (int e = 0; e < 9; e++) {
            strap.copyEdgeU(e, preInitU[e]);
        }
        strap.copyOnlineStrapSnapshot(preInitSnap);

        double[] mDeg9 = { 33.5, -48.0, -61.25, 22.0, -39.5, 81.0, -55.75, 0.0, 0.0 };
        double[][] rPost = makeRPost9(rPre, mDeg9);
        double[][] uRef = sampleUHatRef9x6();
        Arrays.fill(uRef[6], 0.0);
        Arrays.fill(uRef[7], 0.0);
        double[] uMinEig = { 80.0, 80.0, 80.0, 80.0, 80.0, 80.0, 0.0, 0.0, 80.0 };
        double[] uChRef = { 0.051, 0.222, -0.066 };

        RefSeededReplayRunner.seedStrapsFromPostMountReference(strap, uRef, uMinEig, uChRef, mDeg9);

        double[] snap54 = new double[54];
        int lockedMask = strap.copyOnlineStrapSnapshot(snap54);
        int expectedMask7T = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 8);
        check(lockedMask == expectedMask7T, "7T: unexpected lockedMask=" + lockedMask);
        check(strap.isLockedGreen(), "7T: expected isLockedGreen=true");
        check(strap.nGreenEdges() == 6, "7T: expected nGreenEdges=6, got " + strap.nGreenEdges());

        double[][] headEdges = new double[9][6];
        double[] headUCh = new double[3];
        double[] headEig = new double[9];
        strap.copyHeadingSnapshot(headEdges, headUCh, headEig);

        OnlineTrackerPositionEstimator.EdgeDef[] allEdges = OnlineTrackerPositionEstimator.Companion.getALL_EDGES();
        double[] uEdge = new double[6];
        for (OnlineTrackerPositionEstimator.EdgeDef ed : allEdges) {
            int e = ed.getIndex();
            strap.copyEdgeU(e, uEdge);
            if (e == 6 || e == 7) {
                check(!strap.isEdgeGreen(e), "7T: inactive arm edge falsely green e=" + e);
                for (int c = 0; c < 6; c++) {
                    check(Double.doubleToRawLongBits(uEdge[c]) == Double.doubleToRawLongBits(preInitU[e][c]),
                        "7T: inactive arm uHat corrupted e=" + e);
                    check(Double.doubleToRawLongBits(snap54[e * 6 + c]) == Double.doubleToRawLongBits(preInitSnap[e * 6 + c]),
                        "7T: inactive arm uOnlineHat corrupted e=" + e);
                }
            } else {
                check(strap.isEdgeGreen(e), "7T: active/loop edge not green e=" + e);
                int p = ed.getParent();
                int ch = ed.getChild();
                double ep = endpointErr(rPre[p], uEdge[0], uEdge[1], uEdge[2], rPost[p], uRef[e][0], uRef[e][1], uRef[e][2]);
                double ec = endpointErr(rPre[ch], uEdge[3], uEdge[4], uEdge[5], rPost[ch], uRef[e][3], uRef[e][4], uRef[e][5]);
                double hep = endpointErr(rPre[p], headEdges[e][0], headEdges[e][1], headEdges[e][2],
                    rPost[p], uRef[e][0], uRef[e][1], uRef[e][2]);
                double hec = endpointErr(rPre[ch], headEdges[e][3], headEdges[e][4], headEdges[e][5],
                    rPost[ch], uRef[e][3], uRef[e][4], uRef[e][5]);
                check(ep < TOL_M && ec < TOL_M && hep < TOL_M && hec < TOL_M, "7T: endpoint err e=" + e);
            }
        }
        double[] uChGot = strap.getUChHat();
        check(endpointErr(rPre[2], uChGot[0], uChGot[1], uChGot[2], rPost[2], uChRef[0], uChRef[1], uChRef[2]) < TOL_M,
            "7T: uChHat endpoint err");
        check(endpointErr(rPre[2], headUCh[0], headUCh[1], headUCh[2], rPost[2], uChRef[0], uChRef[1], uChRef[2]) < TOL_M,
            "7T: headUCh endpoint err");
    }

    private static void verifyZeroMountBitIdentity() {
        double[][] uRef = sampleUHatRef9x6();
        double[] uMinEig = { 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0 };
        double[] uChRef = { 0.037, 0.211, -0.093 };
        double[][] zeroCases = {
            new double[9],
            new double[]{ 1e-13, -1e-13, 5e-13, -9e-13, 0.0, -0.0, 1e-12, -1e-12, 0.0 }
        };
        for (int ci = 0; ci < zeroCases.length; ci++) {
            OnlineTrackerPositionEstimator strap = new OnlineTrackerPositionEstimator();
            strap.setActiveTopology(true, true, true);
            RefSeededReplayRunner.seedStrapsFromPostMountReference(strap, uRef, uMinEig, uChRef, zeroCases[ci]);
            double[] uEdge = new double[6];
            for (int e = 0; e < 9; e++) {
                strap.copyEdgeU(e, uEdge);
                for (int c = 0; c < 6; c++) {
                    check(Double.doubleToRawLongBits(uEdge[c]) == Double.doubleToRawLongBits(uRef[e][c]),
                        "ZeroMount case=" + ci + " bit mismatch e=" + e + " c=" + c);
                }
            }
            double[] uChGot = strap.getUChHat();
            for (int c = 0; c < 3; c++) {
                check(Double.doubleToRawLongBits(uChGot[c]) == Double.doubleToRawLongBits(uChRef[c]),
                    "ZeroMount case=" + ci + " uCh bit mismatch c=" + c);
            }
        }
    }

    private static void verifyNullShortAndNonFiniteSafety(double[][] rPre) {
        // 1. All-null inputs
        OnlineTrackerPositionEstimator sNull = new OnlineTrackerPositionEstimator();
        sNull.setActiveTopology(true, true, true);
        RefSeededReplayRunner.seedStrapsFromPostMountReference(sNull, null, null, null, null);
        assertAllFiniteOtpe(sNull, "all-null");
        double[] uEdge = new double[6];
        for (int e = 0; e < 9; e++) {
            sNull.copyEdgeU(e, uEdge);
            for (int c = 0; c < 6; c++) {
                check(uEdge[c] == 0.0, "all-null expected 0.0 e=" + e + " c=" + c);
            }
        }
        double[] uChNull = sNull.getUChHat();
        check(uChNull[0] == 0.0 && uChNull[1] == 0.0 && uChNull[2] == 0.0, "all-null expected zero uCh");

        // 2. Short arrays with null and short rows
        OnlineTrackerPositionEstimator sShort = new OnlineTrackerPositionEstimator();
        sShort.setActiveTopology(true, true, true);
        double[][] shortU = new double[][]{
            { 0.03, 0.05, -0.07, -0.02, -0.08, 0.04 }, // E0 complete
            null,                                       // E1 null row
            { 0.09, -0.04 }                             // E2 short row (only x, y)
        };
        double[] shortM = { 45.0, -30.0, 90.0 }; // slots 0..2 only; slots 3..8 missing -> 0 deg
        double[] shortUCh = { 0.06 };            // y, z missing -> 0.0
        double[] shortEig = { 75.0 };
        RefSeededReplayRunner.seedStrapsFromPostMountReference(sShort, shortU, shortEig, shortUCh, shortM);
        assertAllFiniteOtpe(sShort, "short-arrays");

        double[] rPost0 = mulMat3(rPre[0], ryMat3(Math.toRadians(-45.0)));
        double[] rPost1 = mulMat3(rPre[1], ryMat3(Math.toRadians(30.0)));
        double[] rPost2 = mulMat3(rPre[2], ryMat3(Math.toRadians(-90.0)));
        sShort.copyEdgeU(0, uEdge);
        check(endpointErr(rPre[0], uEdge[0], uEdge[1], uEdge[2], rPost0, 0.03, 0.05, -0.07) < TOL_M, "short E0 parent");
        check(endpointErr(rPre[1], uEdge[3], uEdge[4], uEdge[5], rPost1, -0.02, -0.08, 0.04) < TOL_M, "short E0 child");
        double[] uChShort = sShort.getUChHat();
        check(endpointErr(rPre[2], uChShort[0], uChShort[1], uChShort[2], rPost2, 0.06, 0.0, 0.0) < TOL_M, "short uCh");

        // 3. Mixed NaN / +Inf / -Inf
        OnlineTrackerPositionEstimator sNan = new OnlineTrackerPositionEstimator();
        sNan.setActiveTopology(true, true, true);
        double[][] nanU = sampleUHatRef9x6();
        nanU[0][0] = Double.NaN;
        nanU[2][5] = Double.POSITIVE_INFINITY;
        nanU[8][2] = Double.NEGATIVE_INFINITY;
        double[] nanM = { Double.NaN, 30.0, Double.POSITIVE_INFINITY, -45.0, Double.NEGATIVE_INFINITY, 0.0, 60.0, Double.NaN, 15.0 };
        double[] nanUCh = { Double.NaN, 0.21, Double.NEGATIVE_INFINITY };
        double[] nanEig = { Double.NaN, 80.0, Double.POSITIVE_INFINITY, 70.0, 70.0, 70.0, 70.0, 70.0, Double.NEGATIVE_INFINITY };
        RefSeededReplayRunner.seedStrapsFromPostMountReference(sNan, nanU, nanEig, nanUCh, nanM);
        assertAllFiniteOtpe(sNan, "nan-inf");

        // E0 parent had m[0]=NaN -> 0 deg and upx=NaN -> 0.0, so up=(0.0, upy, upz) exact
        sNan.copyEdgeU(0, uEdge);
        check(uEdge[0] == 0.0 && uEdge[1] == nanU[0][1] && uEdge[2] == nanU[0][2], "nan-inf E0 parent sanitize");
        // uCh had m[2]=+Inf -> 0 deg, x=NaN -> 0.0, z=-Inf -> 0.0, y=0.21 preserved
        double[] uChNan = sNan.getUChHat();
        check(uChNan[0] == 0.0 && uChNan[1] == 0.21 && uChNan[2] == 0.0, "nan-inf uCh sanitize");
    }

    public static void main(String[] args) {
        double[][] rPre = makeRPre9();
        verify9T(rPre);
        verify6T(rPre);
        verify7T(rPre);
        verifyZeroMountBitIdentity();
        verifyNullShortAndNonFiniteSafety(rPre);
        System.out.println("EQ0_LEVER_HARNESS_OK");
    }
}
"""


def test_real_otpe_pre_mount_lever_seeding_all_topologies_and_guards(
    java_env: dict[str, Path],
    tmp_path: Path,
) -> None:
    """Invariant: Real compiled RefSeededReplayRunner converts E0..E8 and u_ch_vec via Ry(-m) before seeding real OTPE across 9T/6T/7T, zero mounts, and null/short/NaN/Inf inputs.
    Tier: Tier 1 (parallel-safe, isolated tmp_path).
    Budget: 1 short -Xmx128m JVM, < 128 MB RAM, < 3 s.
    """
    harness_java = tmp_path / "Eq0LeverFrameHarness.java"
    harness_java.write_text(_JAVA_HARNESS_SRC, encoding="ascii")
    harness_classes = tmp_path / "harness_classes"
    harness_classes.mkdir(parents=True, exist_ok=True)

    cp_compile = os.pathsep.join([str(java_env["jar_path"]), str(java_env["classes_dir"])])
    cp_run = os.pathsep.join([str(harness_classes), cp_compile])

    comp = subprocess.run(
        [
            str(java_env["javac_path"]),
            "-cp",
            cp_compile,
            "-d",
            str(harness_classes),
            str(harness_java),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, f"Harness javac failed:\n{comp.stderr}\n{comp.stdout}"

    run = subprocess.run(
        [
            str(java_env["java_path"]),
            "-Xmx128m",
            "-cp",
            cp_run,
            "Eq0LeverFrameHarness",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, f"Harness JVM failed:\n{run.stderr}\n{run.stdout}"
    assert "EQ0_LEVER_HARNESS_OK" in (run.stdout + run.stderr)


def test_cli_end_to_end_replay_and_shark_off_invariance(
    java_env: dict[str, Path],
    tmp_path: Path,
) -> None:
    """Invariant: Real RefSeededReplayRunner CLI dumps frame-0 u_hat_live satisfying R_pre*u_live == R_post*u_ref (<1e-5 m) and u_ref_common (<1e-4 cm) for 9T/6T, while --shark-off is bit-exact invariant to u_hat_ref and u_ch_vec.
    Tier: Tier 1 (parallel-safe, isolated tmp_path, 4 child JVMs executed in parallel and collected by index).
    Budget: <= 4 short -Xmx128m JVMs capped by max(1, cpu_count - 2), < 512 MB RAM, < 5 s.
    """
    n_frames = 20
    euler_slots = (
        (0.05, 0.25, -0.04),   # HIP
        (-0.04, 0.20, 0.06),   # WAIST
        (0.06, -0.18, -0.05),  # CHEST
        (-0.08, 0.30, 0.07),   # L_TH
        (0.07, -0.28, -0.06),  # R_TH
        (-0.05, 0.15, 0.04),   # L_SH
        (0.05, -0.14, -0.05),  # R_SH
        (0.09, 0.35, -0.08),   # L_UA
        (-0.09, -0.33, 0.08),  # R_UA
    )
    imu_quats = np.stack([_euler_xyz_quat_xyzw(*e) for e in euler_slots], axis=0)
    r_pre_all = np.stack([_quat_xyzw_to_mat3(imu_quats[j]) for j in range(9)], axis=0)

    m_ref_deg = np.array([18.5, -24.0, 36.25, -44.5, 29.75, -52.0, 61.5, -33.25, 47.0], dtype=np.float64)
    yaw_drift_deg = np.array([3.5, -2.0, 4.2, -6.1, 5.4, -3.8, 7.2, -1.5, 2.8], dtype=np.float64)
    u_hat_ref = np.array(
        [
            [0.032, 0.042, -0.095, -0.025, -0.082, -0.068],  # E0
            [-0.028, 0.102, -0.074, 0.036, -0.138, 0.115],   # E1
            [-0.112, -0.052, -0.086, -0.041, 0.242, 0.064],  # E2
            [0.116, -0.056, -0.089, 0.043, 0.248, 0.059],    # E3
            [-0.034, -0.132, 0.078, -0.029, 0.274, -0.065],  # E4
            [0.037, -0.136, 0.072, 0.031, 0.279, -0.061],    # E5
            [-0.152, 0.075, 0.108, 0.048, 0.125, -0.046],    # E6
            [0.156, 0.079, 0.104, -0.051, 0.129, -0.049],    # E7
            [0.026, 0.122, -0.088, 0.033, -0.172, 0.112],    # E8
        ],
        dtype=np.float64,
    )
    u_ch_vec = np.array([0.038, 0.212, -0.094], dtype=np.float64)

    bin_9t = tmp_path / "synth_9t.slimebin"
    bin_6t = tmp_path / "synth_6t.slimebin"
    _write_synthetic_slimebin(bin_9t, n_frames=n_frames, imu_quats_xyzw=imu_quats, layout=9)
    _write_synthetic_slimebin(bin_6t, n_frames=n_frames, imu_quats_xyzw=imu_quats, layout=6)

    def _base_seed(layout: int, u_hat: np.ndarray, u_ch: np.ndarray) -> dict[str, Any]:
        return {
            "f_start": 0,
            "f_end": n_frames - 1,
            "layout": layout,
            "rc_start": 0,
            "stand_hmd_y": 1.65,
            "is_upright_start": True,
            "spine_w_sm": 0.0,
            "spine_floor_gain": 1.0,
            "use_raw_mount_override": False,
            "yaw_drift_deg": yaw_drift_deg.tolist(),
            "m_ref_deg": m_ref_deg.tolist(),
            "u_hat_ref": u_hat.tolist(),
            "u_min_eig": [85.0] * 9,
            "u_ch_vec": u_ch.tolist(),
            "psi_seg_rad": [0.0] * 9,
        }

    cases: list[tuple[str, Path, dict[str, Any], list[str]]] = [
        ("9t_on", bin_9t, _base_seed(9, u_hat_ref, u_ch_vec), []),
        ("6t_on", bin_6t, _base_seed(6, u_hat_ref, u_ch_vec), []),
        ("stock_nz", bin_9t, _base_seed(9, u_hat_ref, u_ch_vec), ["--shark-off"]),
        ("stock_zero", bin_9t, _base_seed(9, np.zeros((9, 6)), np.zeros(3)), ["--shark-off"]),
    ]

    cp = os.pathsep.join([str(java_env["classes_dir"]), str(java_env["jar_path"])])

    def _run_case(idx: int) -> tuple[int, subprocess.CompletedProcess[str], Path]:
        name, bin_path, seed_obj, extra_flags = cases[idx]
        seed_path = tmp_path / f"seed_{name}.json"
        dump_path = tmp_path / f"dump_{name}.slimelv2"
        seed_path.write_text(json.dumps(seed_obj), encoding="ascii")
        cmd = [
            str(java_env["java_path"]),
            "-Xmx128m",
            "-cp",
            cp,
            "RefSeededReplayRunner",
            "--slimebin",
            str(bin_path),
            "--seed-json",
            str(seed_path),
            "--dump-live-pose",
            str(dump_path),
            *extra_flags,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return idx, proc, dump_path

    max_workers = min(len(cases), max(1, (os.cpu_count() or 2) - 2))
    results: list[tuple[subprocess.CompletedProcess[str], Path] | None] = [None] * len(cases)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for idx, proc, dump_path in pool.map(_run_case, range(len(cases))):
            results[idx] = (proc, dump_path)

    loaded: dict[str, dict[str, Any]] = {}
    for idx, (name, _, _, _) in enumerate(cases):
        item = results[idx]
        assert item is not None
        proc, dump_path = item
        assert proc.returncode == 0, f"CLI case {name} failed:\n{proc.stderr}\n{proc.stdout}"
        combined_out = proc.stdout + proc.stderr
        assert "REF_SEEDED_OK" in combined_out, f"Missing REF_SEEDED_OK in {name}:\n{combined_out}"
        data = _clvr.load_live_pose_bin(dump_path)
        assert data["n_frames"] == n_frames
        assert data["_precomputed_live_nans"] == 0
        loaded[name] = data

    # Build expected compare_live_vs_reference u_ref_common[0..7] = Ry(-m) * u_hat_ref
    u_ref_common = u_hat_ref[:8].copy()
    m_rad = np.radians(m_ref_deg)
    cos_m = np.cos(-m_rad)
    sin_m = np.sin(-m_rad)
    for ei, pe, ce in _EDGES_9[:8]:
        ux, uz = u_ref_common[ei, 0], u_ref_common[ei, 2]
        u_ref_common[ei, 0] = cos_m[pe] * ux + sin_m[pe] * uz
        u_ref_common[ei, 2] = -sin_m[pe] * ux + cos_m[pe] * uz
        ux, uz = u_ref_common[ei, 3], u_ref_common[ei, 5]
        u_ref_common[ei, 3] = cos_m[ce] * ux + sin_m[ce] * uz
        u_ref_common[ei, 5] = -sin_m[ce] * ux + cos_m[ce] * uz

    r_post_all = np.stack([r_pre_all[j] @ _ry_mat3(-float(m_rad[j])) for j in range(9)], axis=0)

    for case_name, active_dumped in (("9t_on", range(8)), ("6t_on", (2, 3, 4, 5))):
        u_live0 = np.asarray(loaded[case_name]["u_hat_live"][0], dtype=np.float64)
        for ei in active_dumped:
            _, pe, ce = _EDGES_9[ei]
            # Physical endpoint identity ||R_pre * u_live - R_post * u_ref|| < 1e-5 m (FP32 dump floor)
            err_p = float(np.linalg.norm(r_pre_all[pe] @ u_live0[ei, 0:3] - r_post_all[pe] @ u_hat_ref[ei, 0:3]))
            err_c = float(np.linalg.norm(r_pre_all[ce] @ u_live0[ei, 3:6] - r_post_all[ce] @ u_hat_ref[ei, 3:6]))
            assert err_p < 1e-5, f"{case_name} E{ei} parent endpoint err={err_p:.3e} m"
            assert err_c < 1e-5, f"{case_name} E{ei} child endpoint err={err_c:.3e} m"

            # Exact agreement with compare_live_vs_reference u_ref_common (< 1e-4 cm)
            du_cm = float(np.linalg.norm((u_live0[ei] - u_ref_common[ei]) * 100.0))
            assert du_cm < 1e-4, f"{case_name} E{ei} u_ref_common delta={du_cm:.3e} cm"

            # Prove non-trivial rotation occurred vs raw post-mount u_hat_ref (> 1.0 cm)
            raw_diff_cm = float(np.linalg.norm((u_live0[ei] - u_hat_ref[ei]) * 100.0))
            assert raw_diff_cm > 1.0, f"{case_name} E{ei} rotation unexpectedly trivial ({raw_diff_cm:.3f} cm)"

    # Verify 6T live_flags green bits: E2..E5 and E8 green, inactive E0/E1/E6/E7 not green
    flags_6t = int(loaded["6t_on"]["live_flags"][0])
    for e in (2, 3, 4, 5, 8):
        assert (flags_6t & (1 << (3 + e))) != 0, f"6T expected green bit set for E{e}"
    for e in (0, 1, 6, 7):
        assert (flags_6t & (1 << (3 + e))) == 0, f"6T inactive edge E{e} falsely green"

    # Verify --shark-off Stock overlay is bit-exact invariant to u_hat_ref and u_ch_vec
    s_nz = loaded["stock_nz"]
    s_zr = loaded["stock_zero"]
    assert s_nz["status_json"] is not None and s_nz["status_json"]["shark_enabled"] is False
    assert s_zr["status_json"] is not None and s_zr["status_json"]["shark_enabled"] is False
    assert np.array_equal(s_nz["quat_xyzw"], s_zr["quat_xyzw"])
    assert np.array_equal(s_nz["head_pos"], s_zr["head_pos"])
    assert np.array_equal(s_nz["tail_pos"], s_zr["tail_pos"])
