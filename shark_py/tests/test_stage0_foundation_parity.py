"""Stage-0 foundation differential parity, integration, lifecycle, and hygiene tests.

Covers all Stage-0 modules in ``shark_py/`` against verified Kotlin ``0b6adc1a4``
ground-truth reference vectors (embedded for standalone execution) and optional
5-second real-capture golden dumps gated via ``SHARK_PY_GOLDEN_DIR`` and
``SHARK_PY_RECORDINGS_DIR``.
"""
from __future__ import annotations

import csv
import gc
import math
import os
import pathlib
import struct
import time
from typing import Any

import numpy as np
import psutil
import pytest

import shark_py
from shark_py.io import (
    SlimebinFeeder,
    SlimeLv2Writer,
    extract_computed_leg_pos,
    extract_dump_bones,
    load_slimebin,
    read_slimelv2,
    write_slimelv2,
)
from shark_py.shark import IkMath, ik_math
from shark_py.slimevr import (
    Angle,
    ArmsResetModes,
    Bone,
    BoneType,
    Constraint,
    ConstraintType,
    EulerAngles,
    EulerOrder,
    HumanPoseManager,
    HumanSkeleton,
    IMUType,
    LegTweaks,
    LegTweaksBuffer,
    LegTweaksConfig,
    Matrix3,
    Quaternion,
    ResetsConfig,
    SkeletonConfigOffsets,
    SkeletonConfigToggles,
    StayAligned,
    StayAlignedConfig,
    Tracker,
    TrackerDataType,
    TrackerPosition,
    TrackerResetsHandler,
    TrackerStatus,
    Vector3,
    interp_r,
    lerp_r,
    math_quat,
    stepStayAlignedForSkeleton,
    twin_nearest,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _q_err_raw(q_py: Quaternion, ref_wxyz: tuple[float, ...]) -> float:
    return max(
        abs(q_py.w - ref_wxyz[0]),
        abs(q_py.x - ref_wxyz[1]),
        abs(q_py.y - ref_wxyz[2]),
        abs(q_py.z - ref_wxyz[3]),
    )


def _q_ang_deg_batch_xyzw(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    a = np.asarray(qa, dtype=np.float64)
    b = np.asarray(qb, dtype=np.float64)
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
    sgn = np.where(np.sum(a * b, axis=-1, keepdims=True) < 0.0, -1.0, 1.0)
    d = np.linalg.norm(a - sgn * b, axis=-1)
    # ||q1 - q2|| = 2*sin(theta/4) for unit quaternions => theta = 4*arcsin(0.5*||q1 - q2||)
    return np.degrees(4.0 * np.arcsin(np.clip(0.5 * d, 0.0, 1.0)))


def _v_err(v_py: Vector3, ref_xyz: tuple[float, ...]) -> float:
    return max(
        abs(v_py.x - ref_xyz[0]),
        abs(v_py.y - ref_xyz[1]),
        abs(v_py.z - ref_xyz[2]),
    )


def _m_err_colmajor_order(m_py: Matrix3, ref_9: tuple[float, ...]) -> float:
    vals = (
        m_py.xx, m_py.xy, m_py.xz,
        m_py.yx, m_py.yy, m_py.yz,
        m_py.zx, m_py.zy, m_py.zz,
    )
    return max(abs(a - b) for a, b in zip(vals, ref_9))


def _rot_x(deg: float) -> Quaternion:
    r = math.radians(deg) * 0.5
    return Quaternion(math.cos(r), math.sin(r), 0.0, 0.0)


def _rot_y(deg: float) -> Quaternion:
    r = math.radians(deg) * 0.5
    return Quaternion(math.cos(r), 0.0, math.sin(r), 0.0)


def _make_replay_tracker(
    num: int,
    name: str,
    pos_name: str,
    *,
    has_position: bool,
    allow_reset: bool,
    is_hmd: bool,
) -> Tracker:
    t = Tracker(
        id=num,
        name=name,
        displayName=name,
        trackerPosition=TrackerPosition[pos_name],
        hasPosition=has_position,
        hasRotation=True,
        hasAcceleration=(not is_hmd and not has_position),
        isInternal=False,
        isHmd=is_hmd,
        allowReset=allow_reset,
        allowMounting=allow_reset,
        trackRotDirection=False,
        status=TrackerStatus.OK,
    )
    t.setRotation(Quaternion.IDENTITY)
    return t


def _run_pure_fk_session(
    slimebin_path: pathlib.Path, n_frames: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Run one clean Stage-0 pure-FK + Constraint + LegTweaks session."""
    rec = load_slimebin(slimebin_path)
    feeder = SlimebinFeeder(rec, layout=9, stride=1, start_frame=0, end_frame=n_frames)
    skel_trackers, _, _ = feeder.create_trackers(
        _make_replay_tracker,
        status_ok=TrackerStatus.OK,
        status_disconnected=TrackerStatus.DISCONNECTED,
    )
    raw_off = feeder.get_bone_offsets()
    offsets_map = {
        o: float(raw_off[o.configKey])
        for o in SkeletonConfigOffsets
        if o.configKey in raw_off
    }
    hpm = HumanPoseManager(skel_trackers, offsets_map)
    skel = hpm.skeleton
    assert skel is not None
    raw_tog = feeder.get_skeleton_toggles()
    for tgl in SkeletonConfigToggles:
        if tgl.configKey in raw_tog:
            hpm.setToggle(tgl, bool(raw_tog[tgl.configKey]))
    skel.legTweaks.setConfig(
        LegTweaksConfig(correctionStrength=float(feeder.get_leg_tweaks_strength()))
    )
    skel.legTweaks.setEnabled(True)
    enforce = hpm.getToggle(SkeletonConfigToggles.ENFORCE_CONSTRAINTS)

    checked_bones = (
        skel.headBone,
        skel.neckBone,
        skel.upperChestBone,
        skel.chestBone,
        skel.waistBone,
        skel.hipBone,
        skel.leftUpperLegBone,
        skel.rightUpperLegBone,
        skel.leftLowerLegBone,
        skel.rightLowerLegBone,
        skel.leftUpperArmBone,
        skel.rightUpperArmBone,
    )
    exp_lens = tuple(b.length for b in checked_bones)

    out_t = np.zeros(n_frames, dtype=np.float64)
    out_rc = np.zeros(n_frames, dtype=np.int32)
    out_bones = np.zeros((n_frames, 18, 10), dtype=np.float32)
    out_legs = np.zeros((n_frames, 5, 3), dtype=np.float32)
    out_blend = np.zeros(n_frames, dtype=np.float32)
    out_stand = np.zeros(n_frames, dtype=np.int32)
    max_stretch_mm = 0.0

    for i, step in enumerate(feeder.iter_frames()):
        out_t[i] = step.t_s
        out_rc[i] = step.rc
        if step.reset_event is not None:
            if step.reset_event.reset_type == "full":
                skel.legTweaks.resetFloorLevel()
            skel.legTweaks.resetBuffer()
        if 0.0 < step.dt_s < 0.25:
            skel.legTweaks.setStepDtOverrideForTest(float(step.dt_s))
        skel.updateTransforms()
        skel.updateBones()
        if enforce:
            skel.headBone.updateWithConstraints(False)
        skel.updateComputedTrackers()
        skel.legTweaks.tweakLegs()
        out_bones[i] = extract_dump_bones(skel)
        out_legs[i] = extract_computed_leg_pos(skel)
        out_blend[i] = skel.legTweaks.getStandingBlendForTest()
        out_stand[i] = (1 << 23) if skel.legTweaks.isStandingActiveForTest() else 0
        for b, el in zip(checked_bones, exp_lens):
            hp = b.getPosition()
            tp = b.getTailPosition()
            d = math.sqrt((tp.x - hp.x) ** 2 + (tp.y - hp.y) ** 2 + (tp.z - hp.z) ** 2)
            max_stretch_mm = max(max_stretch_mm, abs(d - el) * 1000.0)

    return out_t, out_rc, out_bones, out_legs, out_blend, out_stand, max_stretch_mm


def _get_golden_and_recordings_dirs() -> tuple[pathlib.Path, pathlib.Path]:
    g_raw = os.environ.get("SHARK_PY_GOLDEN_DIR", "").strip()
    r_raw = os.environ.get("SHARK_PY_RECORDINGS_DIR", "").strip()
    if not g_raw or not r_raw:
        pytest.skip(
            "Set SHARK_PY_GOLDEN_DIR and SHARK_PY_RECORDINGS_DIR to run 5s golden parity tests"
        )
    g_dir = pathlib.Path(g_raw)
    r_dir = pathlib.Path(r_raw)
    if not g_dir.is_dir() or not r_dir.is_dir():
        pytest.skip("Golden or recordings directory does not exist")
    return g_dir, r_dir


# ---------------------------------------------------------------------------
# 0. Package Exports & Integration Wiring
# ---------------------------------------------------------------------------


def test_package_exports_and_default_wiring() -> None:
    assert hasattr(shark_py, "slimevr")
    assert hasattr(shark_py, "shark")
    assert hasattr(shark_py, "io")
    assert shark_py.shark.IkMath is IkMath

    hpm = HumanPoseManager()
    skel = hpm.skeleton
    assert isinstance(skel, HumanSkeleton)
    assert isinstance(skel.legTweaks, LegTweaks)
    # Default SkeletonConfigToggles synced into LegTweaks on construction
    assert skel.legTweaksState == (True, True, False, True)
    skel.setLegTweaksEnabled(False)
    assert skel.legTweaks.enabled is False
    skel.setLegTweaksEnabled(True)
    assert skel.legTweaks.enabled is True


# ---------------------------------------------------------------------------
# 1. math_quat (ktmath 0b6adc1a4 exact golden vectors + NumPy batch parity)
# ---------------------------------------------------------------------------


def test_math_quat_kotlin_golden_vectors() -> None:
    q1 = Quaternion(0.72564572, -0.3124308, 0.54423428, 0.28219557)
    q2 = Quaternion(-0.41300523, 0.63461781, -0.19139266, 0.6245445)
    q3 = Quaternion(0.91118532, 0.1201563, -0.35045588, 0.18023446)
    v1 = Vector3(0.41999999, -1.14999998, 0.76999998)
    v2 = Vector3(-0.88, 0.33000001, -0.44999999)
    axis_obl = Vector3(0.26726124, 0.53452247, 0.80178368)

    assert _q_err_raw(q1 * q2, (-0.17350259, 0.9834519, 0.0105584, 0.05106601)) < 1e-6
    assert _q_err_raw(q1.conj(), (0.72564572, 0.3124308, -0.54423428, -0.28219557)) < 1e-6
    assert _q_err_raw((q1 * 1.7).inv(), (0.42685038, 0.18378282, -0.3201378, -0.16599739)) < 1e-6
    assert _v_err(q1.sandwich(v1), (1.43877089, -0.12749717, -0.07404472)) < 1e-6
    assert _q_err_raw(q1.project(Vector3.POS_Y), (0.72564572, 0.0, 0.54423428, 0.0)) < 1e-6
    assert _q_err_raw(q1.project(axis_obl), (0.72564572, 0.11590176, 0.23180352, 0.34770527)) < 1e-6
    assert _q_err_raw(Quaternion.fromTo(v1, v2), (0.36947876, 0.23651643, -0.43873164, -0.78425759)) < 1e-6
    assert _q_err_raw(Quaternion.fromTo(Vector3(0, 1, 0), Vector3(0, 2.5, 0)), (1.0, 0.0, 0.0, 0.0)) < 1e-7
    assert _q_err_raw(Quaternion.fromTo(Vector3(0, 1, 0), Vector3(0, -1, 0)), (0.0, 0.0, 0.0, 0.0)) < 1e-7

    assert _m_err_colmajor_order(
        q1.toMatrix(),
        (
            0.24834943, 0.0694769, -0.96617573,
            -0.74961913, 0.64550531, -0.14626715,
            0.61350936, 0.76058912, 0.21239212,
        ),
    ) < 1e-6
    rv = q1.toRotationVector()
    assert _v_err(rv, (-0.68911731, 1.20039785, 0.6224286)) < 1e-6
    assert _v_err(q2.toRotationVector(), (-1.59579003, 0.48126996, -1.57045996)) < 1e-6
    assert _q_err_raw(Quaternion.fromRotationVector(rv), (0.72564572, -0.3124308, 0.54423428, 0.28219557)) < 1e-6
    assert _q_err_raw(Quaternion.fromRotationVector(Vector3(1e-6, -2e-6, 3e-6)), (1.0, 5e-7, -1e-6, 1.5e-6)) < 1e-9

    assert _q_err_raw(interp_r(q1, q2, 0.37), (0.70973361, -0.51071596, 0.47914693, -0.07658803)) < 1e-6
    assert _q_err_raw(lerp_r(q1, q2, 0.37), (0.60996878, -0.43164, 0.41368288, -0.05329826)) < 1e-6
    assert _q_err_raw(twin_nearest(q1, q2), (-0.72564572, 0.3124308, -0.54423428, -0.28219557)) < 1e-6
    assert _q_err_raw(twin_nearest(q1, q3), (0.72564572, -0.3124308, 0.54423428, 0.28219557)) < 1e-6

    euler_refs = {
        EulerOrder.XYZ: ((-1.29848611, 0.66049695, 1.25087607), (0.89168787, 0.06381729, -0.30229387, 0.33081484)),
        EulerOrder.YZX: ((-0.86706251, 1.31919932, 0.06953292), (0.89168787, 0.06381729, -0.16220909, 0.41774184)),
        EulerOrder.ZXY: ((-0.14679377, 1.35441041, 0.859887), (0.89168787, 0.2629495, -0.16220909, 0.33081484)),
        EulerOrder.ZYX: ((-0.60307848, 1.30996418, 0.27278116), (0.85442233, 0.2629495, -0.16220909, 0.41774184)),
        EulerOrder.YXZ: ((-0.86422008, 1.23751783, 0.10721909), (0.85442233, 0.06381729, -0.30229387, 0.41774184)),
        EulerOrder.XZY: ((-0.2228304, 1.1861577, 0.84748644), (0.85442233, 0.2629495, -0.30229387, 0.33081484)),
    }
    ex, ey, ez = 0.37, -0.51999998, 0.81
    for ord_e, (ref_e, ref_q) in euler_refs.items():
        ea = q1.toEulerAngles(ord_e)
        assert max(abs(ea.x - ref_e[0]), abs(ea.y - ref_e[1]), abs(ea.z - ref_e[2])) < 1e-6
        assert _q_err_raw(EulerAngles(ord_e, ex, ey, ez).toQuaternion(), ref_q) < 1e-6

    # Matrix3 *, inv, and all 4 Shepperd branches of toQuaternion
    # ktmath Matrix3 constructor takes (xx, yx, zx, xy, yy, zy, xz, yz, zz)
    mA = Matrix3(1.2, 0.3, -0.4, -0.2, 0.9, 0.5, 0.6, -0.1, 1.1)
    mB = Matrix3(0.8, -0.5, 0.2, 0.4, 1.3, -0.3, -0.1, 0.7, 0.95)
    assert _m_err_colmajor_order(
        mA * mB,
        (1.12, 0.14999998, 0.33000001, -0.49000001, 1.62, 0.33999997, -0.22999999, 0.16499999, 1.19499993),
    ) < 1e-5
    assert _v_err(mA * v1, (-0.14899999, -0.73399997, 1.21399999)) < 1e-5
    assert _m_err_colmajor_order(
        mA.inv(),
        (0.64516115, 0.32258064, -0.32258064, -0.17990074, 0.96774185, 0.18610419, 0.31637713, -0.32258064, 0.707196),
    ) < 1e-5

    shepperd_branches = (
        (
            (0.52974224, -0.76838195, -0.35911328, 0.52763557, 0.63005316, -0.56976628, 0.66405863, 0.11234829, 0.73919141),
            (0.85132056, 0.20031075, -0.30046612, 0.38059035),
        ),
        (
            (0.73953962, 0.53853858, -0.4038038, 0.38238236, -0.82982993, -0.40640643, -0.55395401, 0.14614619, -0.81961966),
            (0.15007506, 0.92046034, 0.25012508, -0.26013008),
        ),
        (
            (-0.87431204, -0.4691284, 0.12448714, -0.35865107, 0.79725814, 0.48553988, -0.32702893, 0.37986591, -0.86530578),
            (0.120042, -0.22007702, 0.94032913, 0.23008053),
        ),
        (
            (-0.89100432, -0.27178404, 0.36365467, 0.11101038, -0.90712202, -0.40596351, 0.44021356, -0.32134584, 0.83842051),
            (0.10036701, 0.21077073, -0.19069733, 0.95348656),
        ),
    )
    for m_vals, ref_q in shepperd_branches:
        bm = Matrix3(*m_vals)
        assert _q_err_raw(bm.toQuaternion(), ref_q) < 1e-6


def test_math_quat_vectorized_numpy_parity() -> None:
    rng = np.random.default_rng(1234)
    q1 = rng.normal(size=(32, 4))
    q1 /= np.linalg.norm(q1, axis=1, keepdims=True)
    q2 = rng.normal(size=(32, 4))
    q2 /= np.linalg.norm(q2, axis=1, keepdims=True)
    vs = rng.normal(size=(32, 3))

    mul_np = math_quat.quat_mul_np(q1, q2)
    conj_np = math_quat.quat_conj_np(q1)
    rot_np = math_quat.quat_rotate_np(q1, vs)
    mat_np = math_quat.quat_to_mat3_np(q1)
    m2q_np = math_quat.mat3_to_quat_np(mat_np)
    int_np = math_quat.quat_interp_r_np(q1, q2, 0.37)

    for i in range(32):
        a = Quaternion(*q1[i])
        b = Quaternion(*q2[i])
        v = Vector3(*vs[i])
        c = a * b
        cj = a.conj()
        rv = a.sandwich(v)
        mm = a.toMatrix()
        mm_rows = np.array(
            [[mm.xx, mm.yx, mm.zx], [mm.xy, mm.yy, mm.zy], [mm.xz, mm.yz, mm.zz]]
        )
        qm = mm.toQuaternion()
        qi = interp_r(a, b, 0.37)
        assert np.max(np.abs(mul_np[i] - np.array([c.w, c.x, c.y, c.z]))) < 1e-12
        assert np.max(np.abs(conj_np[i] - np.array([cj.w, cj.x, cj.y, cj.z]))) < 1e-12
        assert np.max(np.abs(rot_np[i] - np.array([rv.x, rv.y, rv.z]))) < 1e-12
        assert np.max(np.abs(mat_np[i] - mm_rows)) < 1e-12
        assert float(_q_ang_deg_batch_xyzw(m2q_np[i], np.array([qm.w, qm.x, qm.y, qm.z]))) < 1e-10
        assert float(_q_ang_deg_batch_xyzw(int_np[i], np.array([qi.w, qi.x, qi.y, qi.z]))) < 1e-10


# ---------------------------------------------------------------------------
# 2. ik_math (IkMath.kt 0b6adc1a4 exact golden vectors + gapResetS=0.15s)
# ---------------------------------------------------------------------------


def test_ik_math_core_kotlin_golden_vectors() -> None:
    # 1. quatToMat3, mat3ToQuat, hmdYawRad, hmdYawRadFromMat3, verticalYawRadFromMat3
    yaw_cases = (
        (
            (0.180012398781, -0.450030996952, 0.220015154066, 0.846558308712),
            -0.910563947123, -0.910563947123, -0.977214853564,
            (0.846558332443, 0.180012404919, -0.450030982494, 0.220015153289),
        ),
        (
            (0.679808321076, 0.119966174308, -0.149957717884, 0.707800428415),
            -0.627742113445, 0.385007237985, 0.335791846501,
            (0.707800447941, 0.679808318615, 0.119966171682, -0.149957716465),
        ),
        (
            (-0.329990126843, 0.519984442298, -0.409987733351, 0.672779870727),
            1.326902542446, 1.326902542446, 1.315980242307,
            (0.672779858112, -0.329990118742, 0.519984424114, -0.409987747669),
        ),
    )
    for (qx, qy, qz, qw), hy_ref, hym_ref, vy_ref, mq_ref in yaw_cases:
        r = np.zeros(9, dtype=np.float64)
        ik_math.quatToMat3(qx, qy, qz, qw, r)
        assert abs(ik_math.hmdYawRad(qx, qy, qz, qw) - hy_ref) < 1e-9
        assert abs(ik_math.hmdYawRadFromMat3(r, 0) - hym_ref) < 1e-9
        assert abs(ik_math.verticalYawRadFromMat3(r, 0) - vy_ref) < 1e-9
        assert _q_err_raw(ik_math.mat3ToQuat(r, 0), mq_ref) < 1e-6

    # 2. svd2x2ScatterInto
    svd_cases = (
        ((4.2, 1.5, 2.1), (0.886978676284, 0.461810380804, 4.98098334236, 1.31901665764)),
        ((3.0, -2.4, 3.0), (0.707106781187, -0.707106781187, 5.4, 0.6)),
        ((1.0, 0.0, 5.0), (0.0, 1.0, 5.0, 1.0)),
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    )
    out4 = np.zeros(4, dtype=np.float64)
    for (sxx, sxz, szz), ref4 in svd_cases:
        ik_math.svd2x2ScatterInto(sxx, sxz, szz, out4)
        assert np.max(np.abs(out4 - np.array(ref4))) < 1e-11

    # 3. medianInPlace
    assert ik_math.medianInPlace(np.array([3.5, -1.2, 7.8, 0.4, 2.2, 2.2, -5.0]), 7) == pytest.approx(2.2, abs=1e-15)
    assert ik_math.medianInPlace(np.array([10.0, -3.0, 4.5, 1.5, 8.0, 2.5]), 6) == pytest.approx(3.5, abs=1e-15)

    # 4. huber2dYawAlign with 3 gross outliers
    nh = 16
    vx = np.zeros(nh); vz = np.zeros(nh); wx = np.zeros(nh); wz = np.zeros(nh)
    true_psi = 0.73
    c_p, s_p = math.cos(true_psi), math.sin(true_psi)
    for i in range(nh):
        ang = 0.4 * i + 0.1
        mag = 1.0 + 0.3 * math.sin(i)
        vx[i] = mag * math.cos(ang)
        vz[i] = mag * math.sin(ang)
        wx[i] = c_p * vx[i] + s_p * vz[i]
        wz[i] = -s_p * vx[i] + c_p * vz[i]
    wx[3] += 4.5; wz[3] -= 3.2
    wx[9] -= 5.0; wz[9] += 2.1
    wx[14] += 2.8; wz[14] += 4.1
    hout = np.zeros(2, dtype=np.float64)
    psi_h = ik_math.huber2dYawAlign(vx, vz, wx, wz, nh, 0.5, 6, 0.25, hout)
    assert abs(psi_h - (-0.738305518331)) < 1e-11
    assert np.max(np.abs(hout - np.array([-0.738305518331, 29.082461607484]))) < 1e-10

    # 5. cyclicJacobiSymmetric
    sym3 = np.array([4.0, 1.2, -0.7, 1.2, 2.5, 0.9, -0.7, 0.9, 3.3], dtype=np.float64)
    eig3 = np.zeros(3); work3 = np.zeros(9); vec3 = np.zeros(9)
    assert ik_math.cyclicJacobiSymmetric(3, sym3, 0, eig3, work3, vec3, True, 60) is True
    assert np.max(np.abs(eig3 - np.array([1.221650479464, 3.88080614138, 4.697543379156]))) < 1e-11
    v_ref = np.array([
        -0.447004170016, -0.060765282914, 0.892465602912,
        0.75612222523, 0.507436378584, 0.413264445848,
        -0.477981644523, 0.859544008229, -0.180880196311,
    ]).reshape(3, 3)
    v_py = vec3.reshape(3, 3)
    for j in range(3):
        err_col = min(np.max(np.abs(v_py[:, j] - v_ref[:, j])), np.max(np.abs(v_py[:, j] + v_ref[:, j])))
        assert err_col < 1e-11

    # 6. projectToSo3 (near-rotation + det<0 reflection)
    so3_near = ik_math.projectToSo3(np.array([0.92, -0.35, 0.18, 0.39, 0.89, -0.25, -0.05, 0.31, 0.96]))
    so3_refl = ik_math.projectToSo3(np.array([-0.92, 0.35, -0.18, 0.39, 0.89, -0.25, -0.05, 0.31, 0.96]))
    assert np.max(np.abs(so3_near - np.array([
        0.919564066997, -0.353524562364, 0.171529328378,
        0.388189276364, 0.884996085735, -0.257081726206,
        -0.060918079455, 0.302988963559, 0.951045043916,
    ]))) < 1e-11
    assert np.max(np.abs(so3_refl - np.array([
        0.240476260929, 0.271366431347, -0.931950335516,
        -0.300493621062, 0.933771027739, 0.194358564146,
        0.92297061255, 0.233306510184, 0.306093646904,
    ]))) < 1e-11
    assert np.linalg.det(so3_refl.reshape(3, 3)) == pytest.approx(1.0, abs=1e-12)

    # 7. solveSpdCholeskyInPlace + invertSpdDiagFromCholesky (SPD, singular clamp, NaN guard)
    spd_a = np.array([
        5.0, 1.2, -0.5, 0.3,
        1.2, 4.0, 0.8, -0.4,
        -0.5, 0.8, 3.5, 0.6,
        0.3, -0.4, 0.6, 2.8,
    ], dtype=np.float64)
    spd_b = np.array([1.5, -2.2, 3.1, 0.7], dtype=np.float64)
    L = np.zeros(16); x_out = np.zeros(4); y_out = np.zeros(4); diag_out = np.zeros(4)
    assert ik_math.solveSpdCholeskyInPlace(4, spd_a, spd_b, x_out, L, 1e-12) is True
    ik_math.invertSpdDiagFromCholesky(4, L, diag_out, y_out)
    assert np.max(np.abs(x_out - np.array([0.6886097741480031, -1.0330865564787455, 1.26165869737512, -0.24171884759320394]))) < 1e-12
    assert np.max(np.abs(diag_out - np.array([0.229788529468883, 0.3018336368837358, 0.33145604467702056, 0.3923410821790545]))) < 1e-12

    sing_x = np.zeros(2)
    assert ik_math.solveSpdCholeskyInPlace(2, np.array([1.0, 1.0, 1.0, 1.0]), np.array([1.0, 2.0]), sing_x, np.zeros(4), 1e-12) is True
    assert np.max(np.abs(sing_x - np.array([-999999999999.0, 1000000000000.0]))) < 1e-3

    nan_x = np.array([9.0, 9.0])
    assert ik_math.solveSpdCholeskyInPlace(2, np.array([2.0, float("nan"), float("nan"), 2.0]), np.array([1.0, 2.0]), nan_x, np.zeros(4), 1e-12) is False
    assert np.all(nan_x == 0.0)
    assert ik_math.solveSpdCholeskyInPlace(4, spd_a, spd_b, x_out, np.zeros(4), 1e-12) is False


def test_ik_math_signal_processing_variable_dt_and_gap_reset() -> None:
    nt, dim = 80, 3
    t = np.zeros(nt, dtype=np.float64)
    cur_t = 0.0
    for i in range(nt):
        t[i] = cur_t
        dt = 0.008 + 0.003 * math.sin(0.35 * i)
        if i == 35:
            dt = 0.28  # > gapResetS = 0.15 s
        cur_t += dt

    x = np.zeros(nt * dim, dtype=np.float64)
    for i in range(nt):
        ti = t[i]
        x[i * dim + 0] = math.sin(2.0 * math.pi * 1.1 * ti) + 0.25 * math.cos(2.0 * math.pi * 11.0 * ti)
        x[i * dim + 1] = 0.5 * ti - 0.1 * ti * ti + 0.15 * math.sin(2.0 * math.pi * 9.0 * ti)
        x[i * dim + 2] = math.cos(2.0 * math.pi * 0.7 * ti) + (1.5 if i >= 36 else 0.0)

    o_filt = np.zeros_like(x)
    o_d1 = np.zeros_like(x)
    o_d2 = np.zeros_like(x)
    o_svf_p = np.zeros_like(x)
    o_svf_a = np.zeros_like(x)
    ik_math.zpFiltFiltExact(x, nt, dim, t, 3.5, 1.0, 0.15, o_filt)
    ik_math.centralDiff1NonUniform(x, nt, dim, t, 0.15, o_d1)
    ik_math.centralDiff2NonUniform(x, nt, dim, t, 0.15, o_d2)
    ik_math.zpSvf4AndAccel(x, nt, dim, t, 3.5, 0.15, o_svf_p, o_svf_a)

    qs = np.zeros(nt * 4, dtype=np.float64)
    ax, ay, az = 0.26726124, 0.5345225, 0.8017837
    for i in range(nt):
        ang = 0.4 * math.sin(2.0 * math.pi * 0.8 * t[i]) + 0.08 * math.sin(2.0 * math.pi * 10.0 * t[i])
        sgn = -1.0 if 20 <= i < 50 else 1.0
        sh, ch = math.sin(0.5 * ang), math.cos(0.5 * ang)
        qs[i * 4 : i * 4 + 4] = (sgn * ax * sh, sgn * ay * sh, sgn * az * sh, sgn * ch)
    o_qf = np.zeros_like(qs)
    ik_math.zpFiltFiltQuat(qs, nt, 4, 0, t, 0.03, 0.15, o_qf)

    idxs = (0, 5, 20, 34, 35, 36, 37, 55, 79)
    ref_filt = (
        (-0.636519185553, -0.105673835068, 1.665020695433),
        (-0.636515819733, -0.105673464204, 1.665018125451),
        (-0.636511606752, -0.105672992669, 1.665014962025),
        (-0.636510838463, -0.105672904101, 1.665014392338),
        (-0.63651083829, -0.10567290408, 1.66501439221),
        (-0.544587319016, 0.295867870006, 0.71945709634),
        (-0.544585205675, 0.295868633553, 0.719457386885),
        (-0.544550819072, 0.295880666853, 0.719462436114),
        (-0.544514216114, 0.295892448697, 0.719468741826),
    )
    ref_d1 = (
        (2.2515602807, 8.695120624705, -0.077369715756),
        (9.816559245276, -6.838925121853, -0.931122739943),
        (18.958016024455, -7.213115890318, -2.861289890445),
        (-4.556061540167, -7.763961231724, -4.112087686055),
        (-8.272078043791, -7.995224035836, -4.133103909821),
        (-21.622030525804, 7.639337876011, -2.685580257742),
        (-21.112822288379, 6.300604441823, -2.62262655663),
        (15.045162166084, -6.710068501125, -0.024483857939),
        (1.079238010423, 1.487456976593, 3.387322349134),
    )
    ref_d2 = (
        (-975.374957501257, -213.977945523506, -19.329141210014),
        (1097.11746137036, -180.20892713862, -18.901987024261),
        (-225.793151974617, -137.599885639744, -14.66947478669),
        (-1209.32809116295, -75.261400260599, -6.839450186979),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (125.716939385266, -330.516000388867, 15.542456003489),
        (-616.368814215994, -226.121663180046, 19.341922585561),
        (-1140.486880587523, -420.139128630355, 12.684313918267),
    )
    ref_svf_p = (
        (0.276211964109, -0.005974147501, 0.987905102442),
        (0.413312816922, 0.017487661232, 0.92881097336),
        (0.692650350691, 0.063872141398, 0.787518056069),
        (0.786022424183, 0.081468452506, 0.724877803394),
        (0.786061284013, 0.081477448976, 0.724847263615),
        (-0.750103375036, 0.301047197687, 0.638170668354),
        (-0.753026367673, 0.301366712312, 0.635637726675),
        (-0.696966406787, 0.329778637199, 0.610283984619),
        (0.135233625623, 0.50268148191, 0.843307108229),
    )
    ref_svf_a = (
        (1.449579489284, 0.060824250404, -1.40904542048),
        (-0.952775562815, -0.60144887749, -1.565340287427),
        (-16.620758556125, -2.364327716479, 6.509365480877),
        (-3.629300343173, -0.834801922767, 2.840810996089),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.382430980384, 0.983019862791, -2.084265620377),
        (26.037507943226, 3.604258320145, 9.53200804749),
        (-10.653035734197, -1.505526423412, -2.946151275711),
    )
    ref_qf = (
        (-0.000271182667, -0.000542365355, -0.000813547982, 0.99999948522),
        (0.012815277298, 0.025630555555, 0.038445830935, 0.998849719114),
        (0.038266934496, 0.076533871855, 0.114800800624, 0.989696410198),
        (0.050443086353, 0.10088617648, 0.151329255284, 0.982026950205),
        (0.050440496107, 0.100880995988, 0.151321484545, 0.982028812875),
        (0.008734411285, 0.017468823223, 0.0262032332, 0.999465827752),
        (0.008245975582, 0.01649195178, 0.024737926128, 0.999523913883),
        (-0.022202829313, -0.044405660287, -0.066608486277, 0.996543266126),
        (-0.043356539446, -0.086713082137, -0.130069615094, 0.986753741874),
    )

    for k, i in enumerate(idxs):
        assert np.max(np.abs(o_filt[i * 3 : i * 3 + 3] - np.array(ref_filt[k]))) < 1e-10
        assert np.max(np.abs(o_d1[i * 3 : i * 3 + 3] - np.array(ref_d1[k]))) < 1e-9
        assert np.max(np.abs(o_d2[i * 3 : i * 3 + 3] - np.array(ref_d2[k]))) < 1e-8
        assert np.max(np.abs(o_svf_p[i * 3 : i * 3 + 3] - np.array(ref_svf_p[k]))) < 1e-10
        assert np.max(np.abs(o_svf_a[i * 3 : i * 3 + 3] - np.array(ref_svf_a[k]))) < 1e-8
        assert np.max(np.abs(o_qf[i * 4 : i * 4 + 4] - np.array(ref_qf[k]))) < 1e-10
    # Gap boundary samples (i=35, 36) have zeroed 2nd derivative / SVF acceleration
    assert np.all(o_d2[35 * 3 : 37 * 3] == 0.0)
    assert np.all(o_svf_a[35 * 3 : 37 * 3] == 0.0)


# ---------------------------------------------------------------------------
# 3. tracker (Tracker + TrackerResetsHandler + TPOSE_DOWN + O_24 + lifecycle)
# ---------------------------------------------------------------------------


def test_tracker_resets_tpose_and_o24_kotlin_golden_vectors() -> None:
    def norm_q(w: float, x: float, y: float, z: float) -> Quaternion:
        n = math.sqrt(w * w + x * x + y * y + z * z)
        return Quaternion(w / n, x / n, y / n, z / n)

    q_raw = norm_q(0.75, 0.25, -0.45, 0.41)
    q_ref = norm_q(0.88, 0.11, 0.44, -0.14)
    q_mount_ref = norm_q(0.92, -0.15, 0.34, 0.12)
    q_raw2 = norm_q(0.65, -0.35, 0.55, -0.39)
    q_yaw_ref = norm_q(0.80, 0.05, -0.59, 0.08)
    a_sensor = Vector3(1.25, -2.5, 3.75)

    chest = _make_replay_tracker(1, "CHEST", "CHEST", has_position=False, allow_reset=True, is_hmd=False)
    chest.setRotation(q_raw)
    chest.setAcceleration(a_sensor)
    assert _q_err_raw(chest.getRawRotation(), (0.75165546, 0.25055182, -0.45099327, 0.410905)) < 1e-6
    assert _q_err_raw(chest.getPhysicsRotation(), (0.45099324, -0.410905, 0.75165546, 0.25055179)) < 1e-6
    assert _q_err_raw(chest.getRotation(), (0.45099324, -0.410905, 0.75165546, 0.25055179)) < 1e-6
    assert _q_err_raw(chest.resetsHandler.getWorldHeadingFix(), (1.0, 0.0, 0.0, 0.0)) < 1e-6

    chest.resetsHandler.resetFull(q_ref)
    chest.setRotation(q_raw2)
    assert _q_err_raw(chest.getPhysicsRotation(), (-0.30205807, 0.48449641, 0.58752936, -0.57343996)) < 1e-6
    assert _q_err_raw(chest.getRotation(), (-0.30205807, 0.48449641, 0.58752936, -0.57343996)) < 1e-6
    assert _q_err_raw(chest.resetsHandler.getWorldHeadingFix(), (0.8949576, 0.0, -0.44615099, 0.0)) < 1e-6
    assert _v_err(chest.getAcceleration(), (3.5144062, -2.14435768, 2.21938753)) < 1e-5

    chest.resetsHandler.resetMounting(q_mount_ref)
    assert _q_err_raw(chest.getPhysicsRotation(), (-0.30205804, -0.17342439, 0.58752936, -0.73040676)) < 1e-6
    assert _q_err_raw(chest.resetsHandler.getWorldHeadingFix(), (0.9999882, 0.0, 0.00486073, 0.0)) < 1e-6
    assert _v_err(chest.getAcceleration(), (3.5144062, -2.14435768, 2.21938753)) < 1e-5

    chest.resetsHandler.resetYaw(q_yaw_ref)
    assert _q_err_raw(chest.getPhysicsRotation(), (0.58010262, 0.55404288, -0.31608662, 0.50656354)) < 1e-6
    assert _q_err_raw(chest.resetsHandler.getWorldHeadingFix(), (-0.82427448, 0.0, -0.5661903, 0.0)) < 1e-6

    chest.resetsHandler.clearMounting()
    assert _q_err_raw(chest.getPhysicsRotation(), (0.58010262, -0.07831192, -0.31608659, 0.74661732)) < 1e-6

    # TPOSE_DOWN for LEFT_UPPER_ARM and RIGHT_UPPER_ARM
    rc_cfg = ResetsConfig()
    rc_cfg.mode = ArmsResetModes.TPOSE_DOWN
    tpose_refs = {
        "LEFT_UPPER_ARM": (
            (0.70710677, 0.0, 0.0, -0.70710677),
            (0.00637275, 0.06767163, 0.89856368, 0.43354726),
            (0.44401637, 0.0, -0.89601862, 0.0),
        ),
        "RIGHT_UPPER_ARM": (
            (0.70710677, 0.0, 0.0, 0.70710677),
            (0.00637275, -0.0676716, 0.89856356, -0.43354726),
            (-0.89601862, 0.0, -0.44401634, 0.0),
        ),
    }
    for pos_name, (fix_r, phys_r, whf_r) in tpose_refs.items():
        arm = _make_replay_tracker(2, pos_name, pos_name, has_position=False, allow_reset=True, is_hmd=False)
        arm.resetsHandler.readResetConfig(rc_cfg)
        arm.setRotation(q_raw)
        arm.resetsHandler.resetFull(q_ref)
        arm.setRotation(q_raw2)
        assert _q_err_raw(arm.resetsHandler.tposeDownFix, fix_r) < 1e-6
        assert _q_err_raw(arm.getPhysicsRotation(), phys_r) < 1e-6
        assert _q_err_raw(arm.getRotation(), phys_r) < 1e-6
        assert _q_err_raw(arm.resetsHandler.getWorldHeadingFix(), whf_r) < 1e-6

    # O_24 accel polarity: verify world accel across representative ops + distinct group actions
    pol_t = _make_replay_tracker(3, "HIP", "HIP", has_position=False, allow_reset=True, is_hmd=False)
    pol_t.setRotation(q_raw)
    pol_t.resetsHandler.resetFull(q_ref)
    o24_world_refs = {
        0: (0.65839714, -3.65458012, 2.84351158),
        7: (3.11520696, -2.0580554, -2.81689405),
        15: (3.46374035, 3.11068726, 0.44847339),
        23: (-2.47740078, 0.8070507, -3.88408995),
    }
    distinct_world: set[tuple[int, int, int]] = set()
    for op in range(24):
        pol_t.accelPolarityOp = op
        pol_t.setAcceleration(a_sensor)
        raw_a = pol_t.getRawAcceleration()
        w_a = pol_t.getAcceleration()
        assert _v_err(raw_a, (0.65839714, -3.65458012, 2.84351158)) < 1e-5
        distinct_world.add((round(w_a.x * 1000), round(w_a.y * 1000), round(w_a.z * 1000)))
        if op in o24_world_refs:
            assert _v_err(w_a, o24_world_refs[op]) < 1e-5
    assert len(distinct_world) == 24


def test_tracker_heartbeat_datatick_staleness_and_capabilities() -> None:
    t = Tracker(
        id=42,
        name="IMU_HIP",
        trackerPosition=TrackerPosition.HIP,
        hasRotation=True,
        hasAcceleration=True,
        imuType=IMUType.BNO085,
        usesTimeout=True,
        allowReset=True,
        allowMounting=True,
        trackRotDirection=True,
        trackerDataType=TrackerDataType.ROTATION,
        status=TrackerStatus.OK,
    )
    assert t.isImu() is True
    assert t.isPhysicalImuWithAccelFlag is True
    assert t.isHmd is False

    # dataTick updates lastDataTickNs and nominalDataIntervalMs
    t.setRotation(Quaternion.IDENTITY)
    t.dataTick(now_ns=1_000_000_000, now_ms=1000)
    t.dataTick(now_ns=1_010_000_000, now_ms=1010)
    assert t.lastDataTickNs == 1_010_000_000
    assert t.nominalDataIntervalMs == pytest.approx(10.0, abs=1e-6)

    # heartbeat keeps connection alive without mutating lastDataTickNs
    t.heartbeat(now_ms=1800)
    assert t.lastDataTickNs == 1_010_000_000
    t.tick(0.01, now_ms=1900)
    assert t.status == TrackerStatus.OK

    # StayAligned separates getAdjustedRotation/getRotation from unfiltered getPhysicsRotation
    t.stayAligned.yawCorrection = Angle.ofDeg(25.0)
    t.stayAligned.hideCorrection = False
    t.dataTick(now_ns=1_020_000_000, now_ms=1920)
    phys = t.getPhysicsRotation()
    adj = t.getAdjustedRotation()
    rot = t.getRotation()
    adj_diff_deg = float(
        _q_ang_deg_batch_xyzw(
            np.array([phys.x, phys.y, phys.z, phys.w]),
            np.array([adj.x, adj.y, adj.z, adj.w]),
        )
    )
    filt_diff_deg = float(
        _q_ang_deg_batch_xyzw(
            np.array([phys.x, phys.y, phys.z, phys.w]),
            np.array([rot.x, rot.y, rot.z, rot.w]),
        )
    )
    assert abs(adj_diff_deg - 25.0) < 1e-4
    assert abs(filt_diff_deg - 25.0) < 1e-4

    # Timeout -> TIMED_OUT -> DISCONNECTED
    t.tick(0.01, now_ms=5000)
    assert t.status == TrackerStatus.TIMED_OUT
    t.tick(0.01, now_ms=50000)
    assert t.status == TrackerStatus.DISCONNECTED


# ---------------------------------------------------------------------------
# 4. bone (Bone + Constraint TWIST_SWING & LOOSE_HINGE + zero stretch)
# ---------------------------------------------------------------------------


def test_bone_and_constraints_kotlin_golden_vectors() -> None:
    parent = Bone(BoneType.CHEST, Constraint(ConstraintType.COMPLETE))
    child = Bone(BoneType.WAIST, Constraint(ConstraintType.TWIST_SWING, 60.0, 120.0))
    grand = Bone(BoneType.HIP, Constraint(ConstraintType.TWIST_SWING, 60.0, 120.0))
    parent.length = 0.25
    child.length = 0.20
    grand.length = 0.12
    parent.attachChild(child)
    child.attachChild(grand)

    q_off = Quaternion(0.9238795, 0.0, 0.38268343, 0.0)
    q_p = Quaternion(0.96052843, 0.15008257, -0.2201211, 0.08004403)
    q_c = Quaternion(0.75135362, 0.45081216, 0.35063168, -0.33059561)
    q_g = Quaternion(0.39988008, -0.64980507, 0.54983509, 0.33989805)

    child.rotationOffset = q_off
    parent.setPosition(Vector3(0.1, 1.4, -0.2))
    parent.setRotation(q_p)
    child.setRotation(q_c)
    grand.setRotation(q_g)
    parent.update()

    assert _q_err_raw(child.getGlobalRotation(), (0.55997932, 0.54300958, 0.61147201, -0.13291216)) < 1e-6
    assert _v_err(child.getPosition(), (0.15496045, 1.1644659, -0.2632696)) < 1e-6
    assert _v_err(child.getTailPosition(), (-0.00762485, 1.08947599, -0.35239044)) < 1e-6
    assert _v_err(grand.getTailPosition(), (0.11074413, 1.09854257, -0.33488095)) < 1e-6

    # Exact 0.000000 mm bone stretch
    for b in (parent, child, grand):
        hp, tp = b.getPosition(), b.getTailPosition()
        d = math.dist((hp.x, hp.y, hp.z), (tp.x, tp.y, tp.z))
        assert abs(d - b.length) * 1000.0 < 1e-4

    # setRotationRaw bypasses rotationOffset
    child.setRotationRaw(q_c)
    parent.update()
    assert _q_err_raw(child.getGlobalRotation(), (0.75135362, 0.45081216, 0.35063168, -0.33059561)) < 1e-6

    # TWIST_SWING constraint clamping
    child.setRotation(q_c)
    grand.setRotation(q_g)
    parent.update()
    parent.updateWithConstraints(False)
    assert _q_err_raw(child.getGlobalRotation(), (0.57342702, 0.53992248, 0.59887928, -0.14494413)) < 1e-6
    assert _q_err_raw(grand.getGlobalRotation(), (0.72875345, -0.09804365, 0.35768172, 0.57564723)) < 1e-6
    assert _v_err(grand.getTailPosition(), (0.10147275, 1.05131173, -0.38465816)) < 1e-6

    # LOOSE_HINGE on LOWER_LEG and LOWER_ARM
    lh_cases = (
        (
            BoneType.LEFT_UPPER_LEG, BoneType.LEFT_LOWER_LEG, 0.42, 0.48,
            (
                ((0.86601907, 0.50001103, 0.0, 0.0), (0.96592581, -0.25881907, 0.0, 0.0), (0.0, -0.83569217, 0.24000001)),
                ((0.86601907, -0.50001103, 0.0, 0.0), (0.96592581, 0.25881907, 0.0, 0.0), (0.0, -0.83569217, -0.24000001)),
                ((0.70108753, -0.45069912, 0.40062144, 0.38059038), (0.96225017, 0.25783417, 0.08692124, -0.00638924), (-0.02741694, -0.83614147, -0.23764378)),
            ),
        ),
        (
            BoneType.LEFT_UPPER_ARM, BoneType.LEFT_LOWER_ARM, 0.28, 0.26,
            (
                ((0.86601907, 0.50001103, 0.0, 0.0), (0.96592581, -0.25881907, 0.0, 0.0), (0.0, -0.50516659, 0.13000001)),
                ((0.86601907, -0.50001103, 0.0, 0.0), (0.96592581, 0.25881907, 0.0, 0.0), (0.0, -0.50516659, -0.13000001)),
                ((0.70108753, -0.45069912, 0.40062144, 0.38059038), (0.96225017, 0.25783417, 0.08692124, -0.00638924), (-0.01485084, -0.50540996, -0.12872371)),
            ),
        ),
    )
    for bt_u, bt_l, l_u, l_l, tests in lh_cases:
        bu = Bone(bt_u, Constraint(ConstraintType.COMPLETE))
        bl = Bone(bt_l, Constraint(ConstraintType.LOOSE_HINGE, 30.0, 165.0, 10.0))
        bu.length = l_u
        bl.length = l_l
        bu.attachChild(bl)
        for in_q, ref_q, ref_tail in tests:
            bu.setRotation(Quaternion.IDENTITY)
            bl.setRotation(Quaternion(*in_q))
            bu.update()
            bu.updateWithConstraints(False)
            assert _q_err_raw(bl.getGlobalRotation(), ref_q) < 1e-6
            assert _v_err(bl.getTailPosition(), ref_tail) < 1e-6


# ---------------------------------------------------------------------------
# 5. human_skeleton (65-bone FK, HIP->WAIST dropout, waistSlot, pre-Pass-1)
# ---------------------------------------------------------------------------


def test_human_skeleton_dropout_extended_waist_slot_and_prepass1() -> None:
    head = _make_replay_tracker(0, "HEAD", "HEAD", has_position=True, allow_reset=False, is_hmd=True)
    chest = _make_replay_tracker(1, "CHEST", "CHEST", has_position=False, allow_reset=False, is_hmd=False)
    waist = _make_replay_tracker(2, "WAIST", "WAIST", has_position=False, allow_reset=False, is_hmd=False)
    hip = _make_replay_tracker(3, "HIP", "HIP", has_position=False, allow_reset=False, is_hmd=False)
    lul = _make_replay_tracker(4, "LUL", "LEFT_UPPER_LEG", has_position=False, allow_reset=False, is_hmd=False)
    rul = _make_replay_tracker(5, "RUL", "RIGHT_UPPER_LEG", has_position=False, allow_reset=False, is_hmd=False)
    lll = _make_replay_tracker(6, "LLL", "LEFT_LOWER_LEG", has_position=False, allow_reset=False, is_hmd=False)
    rll = _make_replay_tracker(7, "RLL", "RIGHT_LOWER_LEG", has_position=False, allow_reset=False, is_hmd=False)

    hpm = HumanPoseManager([head, chest, waist, hip, lul, rul, lll, rll], None)
    skel = hpm.skeleton
    assert skel is not None
    assert len(skel._bonesByType) == 65
    assert len(skel.allHumanBones) == 54

    # HIP dropout -> WAIST fallback + extendedSpine/Pelvis/Knee verified vs Kotlin 0b6adc1a4
    hip.status = TrackerStatus.DISCONNECTED
    head.setPosition(Vector3(0.0, 1.65, 0.0))
    head.setRotation(Quaternion.IDENTITY)
    chest.setRotation(_rot_y(20.0))
    waist.setRotation(_rot_y(40.0))
    lul.setRotation(_rot_y(55.0))
    rul.setRotation(_rot_y(-15.0))
    lll.setRotation(_rot_x(-30.0))
    rll.setRotation(_rot_x(-10.0))
    skel.updateTransforms()
    skel.updateBones()

    assert _q_err_raw(skel.upperChestBone.getGlobalRotation(), (0.98480773, 0.0, 0.17364818, 0.0)) < 1e-6
    assert _q_err_raw(skel.chestBone.getGlobalRotation(), (0.98480773, 0.0, 0.17364818, 0.0)) < 1e-6
    assert _q_err_raw(skel.waistBone.getGlobalRotation(), (0.93969262, 0.0, 0.34202015, 0.0)) < 1e-6
    assert _q_err_raw(skel.hipBone.getGlobalRotation(), (0.93969262, 0.0, 0.34202015, 0.0)) < 1e-6
    assert _q_err_raw(skel.leftUpperLegBone.getGlobalRotation(), (0.88701075, 0.0, 0.46174857, 0.0)) < 1e-6
    assert _q_err_raw(skel.rightUpperLegBone.getGlobalRotation(), (0.99144483, 0.0, -0.13052617, 0.0)) < 1e-6
    assert _v_err(skel.hipBone.getPosition(), (0.0, 1.02999997, 0.10000001)) < 1e-5
    assert _v_err(skel.leftFootBone.getTailPosition(), (-0.09958578, 0.13698731, 0.4335624)) < 1e-5

    # 18-bone SLIMELV2 extraction shape & finiteness
    bones18 = extract_dump_bones(skel)
    assert bones18.shape == (18, 10)
    assert np.all(np.isfinite(bones18))

    # waistSlot resolution priority across tracker layouts
    assert skel.resolveWaistSlot() == 1  # both waist & hip assigned -> slot 1
    assert HumanPoseManager([head, chest, waist], None).skeleton.resolveWaistSlot() == 0  # waist without hip -> 0
    assert HumanPoseManager([head, chest], None).skeleton.resolveWaistSlot() == 2  # chest only -> 2
    assert HumanPoseManager([head, hip], None).skeleton.resolveWaistSlot() == 0  # hip only -> 0

    # syncUpperChestDerivedArmBonesFromUpperChest syncs shoulder/arm rotations from upperChest
    l_sh_before = skel.leftShoulderBone.getTailPosition()
    skel.upperChestBone.setRotation(_rot_y(40.0))
    skel.syncUpperChestDerivedArmBonesFromUpperChest()
    skel.headBone.update()
    l_sh = skel.leftShoulderBone.getTailPosition()
    r_sh = skel.rightShoulderBone.getTailPosition()
    assert math.dist((l_sh.x, l_sh.y, l_sh.z), (r_sh.x, r_sh.y, r_sh.z)) > 0.1
    assert math.dist((l_sh.x, l_sh.y, l_sh.z), (l_sh_before.x, l_sh_before.y, l_sh_before.z)) > 0.01
    q40 = _rot_y(40.0)
    sh_unoffset = skel.leftShoulderBone.getGlobalRotation() * skel.leftShoulderBone.rotationOffset.inv()
    assert _q_err_raw(sh_unoffset, (q40.w, 0.0, q40.y, 0.0)) < 1e-6
    assert _q_err_raw(skel.leftUpperArmBone.getGlobalRotation(), (q40.w, 0.0, q40.y, 0.0)) < 1e-6

    # Pre-Pass-1 save/restore recovers exact pre-constraint local rotations
    hip.status = TrackerStatus.OK
    hip.setRotation(_rot_y(110.0))  # large twist beyond 60 deg constraint
    skel.updateTransforms()
    skel.updateBones()
    buf = np.zeros(4, dtype=np.float64)
    skel.copyPreConstraintSpineRotOrCurrent(3, skel.hipBone, buf)
    pre_hip = Quaternion(buf[0], buf[1], buf[2], buf[3])
    skel.headBone.updateWithConstraints(False)
    skel.restorePreConstraintSpineRot(3, skel.hipBone)
    assert _q_err_raw(skel.hipBone.getLocalRotation(), (pre_hip.w, pre_hip.x, pre_hip.y, pre_hip.z)) < 1e-6
    skel.restorePreConstraintLowerBodyRotations()


# ---------------------------------------------------------------------------
# 6. stay_aligned (per-slot SHARK ownership gating & 8T foot behavior)
# ---------------------------------------------------------------------------


def test_stay_aligned_shark_ownership_gating_and_8t_foot() -> None:
    head = _make_replay_tracker(0, "HEAD", "HEAD", has_position=True, allow_reset=False, is_hmd=True)
    chest = _make_replay_tracker(1, "CHEST", "CHEST", has_position=False, allow_reset=True, is_hmd=False)
    hip = _make_replay_tracker(2, "HIP", "HIP", has_position=False, allow_reset=True, is_hmd=False)
    lfoot = _make_replay_tracker(3, "LFOOT", "LEFT_FOOT", has_position=False, allow_reset=True, is_hmd=False)
    rfoot = _make_replay_tracker(4, "RFOOT", "RIGHT_FOOT", has_position=False, allow_reset=True, is_hmd=False)

    hpm = HumanPoseManager([head, chest, hip, lfoot, rfoot], None)
    skel = hpm.skeleton
    assert skel is not None

    class _MockSharkMgr:
        def shouldPauseStockStayAligned(self) -> bool:
            return True

        def isTrackerControlledBySharkOperational(self, t: Tracker) -> bool:
            return t.trackerPosition not in (TrackerPosition.LEFT_FOOT, TrackerPosition.RIGHT_FOOT)

        def isTrackerControlledByShark(self, t: Tracker) -> bool:
            return self.isTrackerControlledBySharkOperational(t)

        def getDownstreamYawRadForTracker(self, t: Tracker) -> float:
            return 0.0

    skel.ikHeadingManager = _MockSharkMgr()
    skel.stayAlignedConfig = StayAlignedConfig(enabled=True)
    chest.stayAligned.yawCorrection = Angle.ofDeg(14.0)
    chest.stayAligned.hideCorrection = False
    hip.stayAligned.yawCorrection = Angle.ofDeg(-9.0)
    hip.stayAligned.hideCorrection = False
    lfoot.stayAligned.yawCorrection = Angle.ofDeg(6.5)
    lfoot.stayAligned.hideCorrection = False

    stepStayAlignedForSkeleton(skel, skel.stayAligned, 0.01)

    # SHARK-owned slots are hidden & zeroed; 8T foot tracker remains untouched by SHARK gating
    assert chest.stayAligned.hideCorrection is True
    assert chest.stayAligned.yawCorrection == Angle.ZERO
    assert hip.stayAligned.hideCorrection is True
    assert hip.stayAligned.yawCorrection == Angle.ZERO
    assert lfoot.stayAligned.hideCorrection is False
    assert lfoot.stayAligned.yawCorrection.toDeg() == pytest.approx(6.5, abs=1e-4)


# ---------------------------------------------------------------------------
# 7. leg_tweaks (Kotlin 0b6adc1a4 seated/clip flow + floor-jump Cases A/B/C)
# ---------------------------------------------------------------------------


def test_leg_tweaks_seated_release_kotlin_golden_vectors() -> None:
    head = _make_replay_tracker(0, "HEAD", "HEAD", has_position=True, allow_reset=False, is_hmd=True)
    chest = _make_replay_tracker(1, "CHEST", "CHEST", has_position=False, allow_reset=False, is_hmd=False)
    waist = _make_replay_tracker(2, "WAIST", "WAIST", has_position=False, allow_reset=False, is_hmd=False)
    hip = _make_replay_tracker(3, "HIP", "HIP", has_position=False, allow_reset=False, is_hmd=False)
    lul = _make_replay_tracker(4, "LUL", "LEFT_UPPER_LEG", has_position=False, allow_reset=False, is_hmd=False)
    rul = _make_replay_tracker(5, "RUL", "RIGHT_UPPER_LEG", has_position=False, allow_reset=False, is_hmd=False)
    lll = _make_replay_tracker(6, "LLL", "LEFT_LOWER_LEG", has_position=False, allow_reset=False, is_hmd=False)
    rll = _make_replay_tracker(7, "RLL", "RIGHT_LOWER_LEG", has_position=False, allow_reset=False, is_hmd=False)

    hpm = HumanPoseManager([head, chest, waist, hip, lul, rul, lll, rll], None)
    skel = hpm.skeleton
    assert skel is not None
    hpm.setToggle(SkeletonConfigToggles.FLOOR_CLIP, True)
    hpm.setToggle(SkeletonConfigToggles.SKATING_CORRECTION, True)
    hpm.setToggle(SkeletonConfigToggles.FOOT_PLANT, True)
    hpm.setToggle(SkeletonConfigToggles.TOE_SNAP, True)
    skel.legTweaks.setConfig(LegTweaksConfig(correctionStrength=0.3))
    skel.legTweaks.setEnabled(True)

    refs = {
        0: (True, 1.0, (0.0, 0.90417135, 0.10000001), (-0.13000001, 0.00435779, 0.10697247)),
        19: (True, 1.0, (0.038, 0.87377137, 0.10000001), (-0.13000001, 0.00435779, 0.10697247)),
        25: (True, 0.5200001, (0.05, 0.49737448, 0.10000001), (-0.10600199, -0.02967799, -0.27233469)),
        35: (False, 0.0, (0.07, 0.49000004, 0.10000001), (-0.06000001, -0.06655011, -0.27233469)),
        55: (False, 0.47999996, (0.11000001, 0.94000006, 0.10000001), (-0.02, 0.02126088, 0.10418688)),
        79: (True, 1.0, (0.15800001, 0.94000006, 0.10000001), (-0.02, 0.02126088, 0.10418688)),
    }

    for step in range(80):
        skel.legTweaks.setStepDtOverrideForTest(0.02)
        if step < 20:
            hy, q_th, q_sh = 1.56 - 0.002 * step, _rot_x(5.0), _rot_x(-5.0)
        elif step < 50:
            hy, q_th, q_sh = 1.15, _rot_x(82.0), _rot_x(-5.0)
        else:
            hy, q_th, q_sh = 1.60, _rot_x(3.0), _rot_x(-3.0)
        head.setPosition(Vector3(0.002 * step, hy, 0.0))
        head.setRotation(Quaternion.IDENTITY)
        chest.setRotation(Quaternion.IDENTITY)
        waist.setRotation(Quaternion.IDENTITY)
        hip.setRotation(Quaternion.IDENTITY)
        lul.setRotation(q_th)
        rul.setRotation(q_th)
        lll.setRotation(q_sh)
        rll.setRotation(q_sh)
        lll.setAcceleration(Vector3(0.05, 0.0, 0.02))
        rll.setAcceleration(Vector3(0.05, 0.0, 0.02))

        skel.updateTransforms()
        skel.updateBones()
        skel.headBone.updateWithConstraints(False)
        hip_bone_pre = skel.hipBone.getPosition()
        lfoot_bone_pre = skel.leftFootBone.getPosition()
        skel.updateComputedTrackers()
        skel.legTweaks.tweakLegs()
        # Bone immutability: LegTweaks only adjusts computed trackers, never Bone tree
        assert skel.hipBone.getPosition() == hip_bone_pre
        assert skel.leftFootBone.getPosition() == lfoot_bone_pre

        if step in refs:
            exp_stand, exp_blend, exp_hip, exp_lf = refs[step]
            assert skel.legTweaks.isStandingActiveForTest() is exp_stand
            assert abs(skel.legTweaks.getStandingBlendForTest() - exp_blend) < 1e-5
            assert _v_err(skel.computedHipTracker.position, exp_hip) < 1e-5
            assert _v_err(skel.computedLeftFootTracker.position, exp_lf) < 1e-5


def test_leg_tweaks_floor_jump_cases_abc_and_hmd_table_guard() -> None:
    head = _make_replay_tracker(0, "HEAD", "HEAD", has_position=True, allow_reset=False, is_hmd=True)
    chest = _make_replay_tracker(1, "CHEST", "CHEST", has_position=False, allow_reset=False, is_hmd=False)
    waist = _make_replay_tracker(2, "WAIST", "WAIST", has_position=False, allow_reset=False, is_hmd=False)
    hip = _make_replay_tracker(3, "HIP", "HIP", has_position=False, allow_reset=False, is_hmd=False)
    lul = _make_replay_tracker(4, "LUL", "LEFT_UPPER_LEG", has_position=False, allow_reset=False, is_hmd=False)
    rul = _make_replay_tracker(5, "RUL", "RIGHT_UPPER_LEG", has_position=False, allow_reset=False, is_hmd=False)
    lll = _make_replay_tracker(6, "LLL", "LEFT_LOWER_LEG", has_position=False, allow_reset=False, is_hmd=False)
    rll = _make_replay_tracker(7, "RLL", "RIGHT_LOWER_LEG", has_position=False, allow_reset=False, is_hmd=False)

    hpm = HumanPoseManager([head, chest, waist, hip, lul, rul, lll, rll], None)
    skel = hpm.skeleton
    assert skel is not None
    hpm.setToggle(SkeletonConfigToggles.FLOOR_CLIP, True)
    hpm.setToggle(SkeletonConfigToggles.SKATING_CORRECTION, True)
    skel.legTweaks.setConfig(LegTweaksConfig(correctionStrength=0.3))
    skel.legTweaks.setEnabled(True)

    head.setPosition(Vector3(0.0, 1.65, 0.0))
    skel.updateTransforms()
    skel.updateBones()
    skel.updateComputedTrackers()
    foot_y0 = min(skel.leftFootBone.getTailPosition().y, skel.rightFootBone.getTailPosition().y)
    head_for_zero = 1.65 - foot_y0

    def step_pose(hy: float, hx: float, q_hmd: Quaternion = Quaternion.IDENTITY, q_torso: Quaternion = Quaternion.IDENTITY) -> None:
        skel.legTweaks.setStepDtOverrideForTest(0.05)
        head.setPosition(Vector3(hx, hy, 0.0))
        head.setRotation(q_hmd)
        chest.setRotation(q_torso)
        waist.setRotation(q_torso)
        hip.setRotation(q_torso)
        skel.updateTransforms()
        skel.updateBones()
        skel.updateComputedTrackers()
        skel.legTweaks.tweakLegs()

    for k in range(50):
        step_pose(head_for_zero, 0.05 * math.sin(k * 0.2))
    assert abs(skel.legTweaks.getFloorLevel()) < 0.01

    # Case A: sudden downward floor drop (-0.30 m)
    for k in range(70):
        step_pose(head_for_zero - 0.30, 0.05 * math.sin(k * 0.2))
    assert abs(skel.legTweaks.getFloorLevel() - (-0.30)) < 0.03

    # Case B: auto-refine downward (-0.42 m)
    for k in range(70):
        step_pose(head_for_zero - 0.42, 0.05 * math.sin(k * 0.2))
    assert abs(skel.legTweaks.getFloorLevel() - (-0.42)) < 0.03

    # Case C: upward jump above established baseline (-0.07 m)
    for k in range(70):
        step_pose(head_for_zero - 0.07, 0.05 * math.sin(k * 0.2))
    assert abs(skel.legTweaks.getFloorLevel() - (-0.07)) < 0.03

    # HMD-on-table guard: frozen HMD while torso rotates > 25 deg suppresses recovery
    for k in range(50):
        step_pose(head_for_zero - 0.07, 0.0, Quaternion.IDENTITY, _rot_y(3.0 * k))
    assert skel.legTweaks._hmdTableStillS >= LegTweaks.HMD_TABLE_MIN_STILL_S
    assert skel.legTweaks._bodyTurnWhileHmdFrozenDeg > LegTweaks.BODY_ROT_WHILE_HMD_FROZEN_DEG

    # quatAngDeg helper
    q45 = _rot_y(45.0)
    assert LegTweaks.quatAngDeg(Quaternion.IDENTITY, q45.x, q45.y, q45.z, q45.w) == pytest.approx(45.0, abs=1e-4)
    assert isinstance(skel.legTweaks.bufferHead, LegTweaksBuffer)


# ---------------------------------------------------------------------------
# 8. slimebin_feeder (synthetic SLIMEHR1 + SLIMELV2 byte-exact round-trip)
# ---------------------------------------------------------------------------


def _write_synthetic_slimebin(path: pathlib.Path, n_frames: int = 800, dt_s: float = 0.00625) -> None:
    hdr = struct.pack("<8sIIIIII", b"SLIMEHR1", 1, 776, 3, 9, 7, 0)
    rec_buf = bytearray(776 * n_frames)
    t0_ns = 1_000_000_000_000
    flags = (1 << 12) | sum(1 << (15 + j) for j in range(9))
    for i in range(n_frames):
        base = i * 776
        now_ns = t0_ns + int(round(i * dt_s * 1e9))
        struct.pack_into("<qqii", rec_buf, base, now_ns, int(i * dt_s * 1000.0), flags, 0)
        # HMD pose: gentle breathing sway around standing height
        hy = 1.62 + 0.01 * math.sin(0.05 * i)
        hx = 0.02 * math.sin(0.03 * i)
        ang = 0.15 * math.sin(0.04 * i)
        struct.pack_into(
            "<ffffffff", rec_buf, base + 24,
            hx, hy, 0.0,
            0.0, math.sin(0.5 * ang), 0.0, math.cos(0.5 * ang),
            2.0,
        )
        # 9 IMUs
        for j in range(9):
            o = base + 120 + j * 48
            ja = ang + 0.05 * math.sin(0.02 * i + j)
            sy, cy = math.sin(0.5 * ja), math.cos(0.5 * ja)
            struct.pack_into(
                "<ffffffffffff", rec_buf, o,
                0.0, sy, 0.0, cy,
                0.0, sy, 0.0, cy,
                0.01 * math.cos(0.1 * i), 0.0, 0.01 * math.sin(0.1 * i),
                2.0,
            )
    path.write_bytes(hdr + bytes(rec_buf))


def test_slimebin_feeder_and_slimelv2_roundtrip(tmp_path: pathlib.Path) -> None:
    sb_path = tmp_path / "synth.slimebin"
    _write_synthetic_slimebin(sb_path, n_frames=16)

    rec = load_slimebin(sb_path)
    assert rec.n_frames == 16
    assert rec.header.magic == "SLIMEHR1"
    assert rec.header.rec_bytes == 776

    lv2_path = tmp_path / "out.bin"
    lv2_rt_path = tmp_path / "out_rt.bin"
    out_t, out_rc, out_bones, out_legs, out_blend, out_stand, stretch_mm = _run_pure_fk_session(sb_path, 16)
    assert stretch_mm < 1e-4

    with SlimeLv2Writer(lv2_path, layout=9, stride=1) as w:
        for i in range(16):
            w.write_frame(
                t_s=float(out_t[i]),
                frame_idx=i,
                rc=int(out_rc[i]),
                bones=out_bones[i],
                live_flags=int(out_stand[i]),
                computed_leg_pos=out_legs[i],
                leg_tweaks_blend=float(out_blend[i]),
            )

    raw_a = lv2_path.read_bytes()
    assert len(raw_a) == 32 + 16 * 1288
    dump = read_slimelv2(lv2_path)
    assert dump.n_frames == 16
    assert np.allclose(dump.head_pos, out_bones[:, :, :3], atol=1e-7)
    assert np.allclose(dump.computed_leg_pos, out_legs, atol=1e-7)
    write_slimelv2(lv2_rt_path, dump)
    assert lv2_rt_path.read_bytes() == raw_a


# ---------------------------------------------------------------------------
# 9. Progressive 5s Real-Capture Parity (env-gated)
# ---------------------------------------------------------------------------


def _load_fk_probe_bin(path: pathlib.Path) -> np.ndarray:
    raw = path.read_bytes()
    n = struct.unpack_from("<i", raw, 0)[0]
    rec_dt = np.dtype([
        ("t_s", "<f8"),
        ("rc", "<i4"),
        ("stand_flag", "<i4"),
        ("blend", "<f4"),
        ("bones", "<f4", (18, 10)),
        ("legs", "<f4", (5, 3)),
    ])
    return np.frombuffer(raw, dtype=rec_dt, offset=4, count=n)


@pytest.mark.parametrize(
    "tag,rec_stem,n_frames",
    [
        ("023041", "rec_2026-11-30_023041", 803),
        ("065729", "rec_2026-11-27_065729", 797),
    ],
)
def test_progressive_5s_real_capture_parity(tag: str, rec_stem: str, n_frames: int) -> None:
    g_dir, r_dir = _get_golden_and_recordings_dirs()
    sb_path = r_dir / f"{rec_stem}.slimebin"
    slice_path = g_dir / f"{rec_stem}_slice_5s.npz"
    if not sb_path.is_file() or not slice_path.is_file():
        pytest.skip(f"Missing {sb_path.name} or {slice_path.name}")

    py_t, py_rc, py_bones, py_legs, py_blend, py_stand, stretch_mm = _run_pure_fk_session(
        sb_path, n_frames
    )
    assert stretch_mm < 1e-4

    # 1. Exact agreement against full EtalonReplayRunner 5s SLIMELV2 golden slice
    g = np.load(slice_path)
    assert int(g["slice_frames"]) == n_frames
    assert float(np.max(np.abs(py_t - g["t_s"]))) < 1e-12
    assert int(np.sum(py_rc != g["rc"])) == 0

    hp_mm = np.linalg.norm(py_bones[:, :, :3].astype(np.float64) - g["head_pos"].astype(np.float64), axis=2) * 1000.0
    tp_mm = np.linalg.norm(py_bones[:, :, 3:6].astype(np.float64) - g["tail_pos"].astype(np.float64), axis=2) * 1000.0
    rot_deg = _q_ang_deg_batch_xyzw(py_bones[:, :, 6:10], g["quat_xyzw"])
    leg_mm = np.linalg.norm(py_legs.astype(np.float64) - g["computed_leg_pos"].astype(np.float64), axis=2) * 1000.0
    blend_diff = np.abs(py_blend.astype(np.float64) - g["leg_tweaks_blend"].astype(np.float64))
    stand_mis = int(np.sum(py_stand != (g["live_flags"].astype(np.int64) & (1 << 23))))

    assert float(hp_mm.max()) < 0.005
    assert float(tp_mm.max()) < 0.005
    assert float(rot_deg.max()) < 0.001
    assert float(leg_mm.max()) < 0.005
    assert float(blend_diff.max()) < 1e-5
    assert stand_mis == 0

    # 2. Direct Kotlin 0b6adc1a4 pure-FK probe binary check (when present in unit_probe/)
    probe_bin = g_dir / "unit_probe" / f"fk_5s_{tag}.bin"
    if probe_bin.is_file():
        kt = _load_fk_probe_bin(probe_bin)
        assert len(kt) == n_frames
        p_hp = np.linalg.norm(py_bones[:, :, :3].astype(np.float64) - kt["bones"][:, :, :3].astype(np.float64), axis=2) * 1000.0
        p_tp = np.linalg.norm(py_bones[:, :, 3:6].astype(np.float64) - kt["bones"][:, :, 3:6].astype(np.float64), axis=2) * 1000.0
        p_rot = _q_ang_deg_batch_xyzw(py_bones[:, :, 6:10], kt["bones"][:, :, 6:10])
        p_leg = np.linalg.norm(py_legs.astype(np.float64) - kt["legs"].astype(np.float64), axis=2) * 1000.0
        p_bl = np.abs(py_blend.astype(np.float64) - kt["blend"].astype(np.float64))
        assert float(p_hp.max()) < 0.005
        assert float(p_tp.max()) < 0.005
        assert float(p_rot.max()) < 0.001
        assert float(p_leg.max()) < 0.005
        assert float(p_bl.max()) < 1e-5
        assert int(np.sum(py_stand != kt["stand_flag"])) == 0


def test_5s_trace_csv_and_slimelv2_live_roundtrip(tmp_path: pathlib.Path) -> None:
    g_dir, r_dir = _get_golden_and_recordings_dirs()
    sb_path = r_dir / "rec_2026-11-30_023041.slimebin"
    trace_csv = g_dir / "rec_2026-11-30_023041_trace_5s.csv"
    live_bin = g_dir / "rec_2026-11-30_023041_live_9t.bin"
    if not sb_path.is_file() or not trace_csv.is_file():
        pytest.skip("Missing 023041 capture or trace_5s.csv")

    rec = load_slimebin(sb_path)
    with trace_csv.open("r", encoding="ascii") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 803
    t0 = int(rec.records["nano_time"][0])
    for i, r in enumerate(rows):
        ri = rec.records[i]
        t_s = (int(ri["nano_time"]) - t0) * 1e-9
        assert abs(t_s - float(r["t_s"])) < 1e-6
        assert int(ri["reset_counter"]) == int(r["rc"])
        hpos = ri["native"][0]["pos"]
        hq = ri["native"][0]["rot"]
        assert abs(float(hpos[1]) - float(r["hmd_y_m"])) < 1e-4
        yaw_deg = math.degrees(ik_math.hmdYawRad(float(hq[0]), float(hq[1]), float(hq[2]), float(hq[3])))
        assert abs(ik_math.wrapDeg(yaw_deg - float(r["hmd_yaw_deg"]))) < 0.001

    if live_bin.is_file():
        raw_20 = live_bin.read_bytes()[: 32 + 20 * 1288]
        p_in = tmp_path / "slice20.bin"
        p_out = tmp_path / "slice20_rt.bin"
        p_in.write_bytes(raw_20)
        dump = read_slimelv2(p_in)
        write_slimelv2(p_out, dump)
        assert p_out.read_bytes() == raw_20


# ---------------------------------------------------------------------------
# 10. Clean Start & Clean Shutdown (5 repeated 5s cycles, determinism, RSS)
# ---------------------------------------------------------------------------


def test_clean_start_and_shutdown_five_cycles(tmp_path: pathlib.Path) -> None:
    r_raw = os.environ.get("SHARK_PY_RECORDINGS_DIR", "").strip()
    real_sb = (
        pathlib.Path(r_raw) / "rec_2026-11-30_023041.slimebin"
        if r_raw
        else pathlib.Path("")
    )
    if r_raw and real_sb.is_file():
        sb_path = real_sb
        n_frames = 803
    else:
        sb_path = tmp_path / "synth_5s.slimebin"
        n_frames = 800
        _write_synthetic_slimebin(sb_path, n_frames=n_frames, dt_s=0.00625)

    proc = psutil.Process()
    rss_mb: list[float] = []
    cycle1_out: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    cycle5_out: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    for cycle in range(5):
        _, _, bones, legs, blend, stand, stretch_mm = _run_pure_fk_session(sb_path, n_frames)
        assert stretch_mm < 1e-4
        if cycle == 0:
            cycle1_out = (bones.copy(), legs.copy(), blend.copy(), stand.copy())
        elif cycle == 4:
            cycle5_out = (bones.copy(), legs.copy(), blend.copy(), stand.copy())
        del bones, legs, blend, stand
        gc.collect()
        rss_mb.append(proc.memory_info().rss / (1024.0 * 1024.0))

    assert cycle1_out is not None and cycle5_out is not None
    # Bit-for-bit deterministic output across Cycle 1 vs Cycle 5 (zero lingering state)
    for a, b in zip(cycle1_out, cycle5_out):
        assert np.array_equal(a, b)

    # Steady-state RSS across cycles 2..5 must not leak
    steady_growth_mb = max(rss_mb[1:]) - rss_mb[1]
    assert steady_growth_mb < 16.0, f"Unexpected RSS growth across cycles 2..5: {rss_mb}"
    # Zero lingering child processes
    assert proc.children(recursive=True) == []


# ---------------------------------------------------------------------------
# 11. Package Hygiene (pure ASCII, zero scratch path references)
# ---------------------------------------------------------------------------


def test_stage0_hygiene_ascii_and_no_scratch_paths() -> None:
    pkg_root = pathlib.Path(shark_py.__file__).resolve().parent
    forbidden_token = "to_" + "delete"
    py_files = sorted(pkg_root.rglob("*.py"))
    assert len(py_files) >= 10
    for py_file in py_files:
        raw = py_file.read_bytes()
        non_ascii = [i for i, b in enumerate(raw) if b > 127]
        assert not non_ascii, f"Non-ASCII bytes in {py_file}: offsets={non_ascii[:5]}"
        text = raw.decode("ascii").lower()
        assert forbidden_token not in text, f"Forbidden scratch path token found in {py_file}"


# ---------------------------------------------------------------------------
# 12. PR Regression Guards (gap-reset NaN isolation, Transform identity, Inf quat)
# ---------------------------------------------------------------------------


def test_pr_regression_damp2_nan_inf_isolated_across_gap_reset() -> None:
    """Tier 1 logic: NaN/Inf before a gap reset must never leak across the gap."""
    t_pre = np.arange(8, dtype=np.float64) * 0.01
    t_post1 = 2.0 + np.arange(16, dtype=np.float64) * 0.01  # dt > gap_reset_s
    t_post2 = 1.5 + np.arange(12, dtype=np.float64) * 0.01  # dt <= 0.0 reset
    t_all = np.concatenate([t_pre, t_post1, t_post2])

    x_post1 = np.stack(
        [np.sin(2.0 * t_post1), np.cos(1.5 * t_post1), 0.25 * t_post1], axis=1
    )
    x_post2 = np.stack(
        [np.cos(3.0 * t_post2), -0.5 * np.sin(t_post2), np.ones_like(t_post2)], axis=1
    )
    x_pre_bad = np.full((len(t_pre), 3), np.nan, dtype=np.float64)
    x_pre_bad[0] = np.inf
    x_pre_bad[-1] = -np.inf
    x_all = np.concatenate([x_pre_bad, x_post1, x_post2], axis=0)

    y_all = ik_math._damp2_exact_forward_2d(x_all, t_all, tau_s=0.12, zeta=0.7, gap_reset_s=0.5)
    y_ref1 = ik_math._damp2_exact_forward_2d(x_post1, t_post1, tau_s=0.12, zeta=0.7, gap_reset_s=0.5)
    y_ref2 = ik_math._damp2_exact_forward_2d(x_post2, t_post2, tau_s=0.12, zeta=0.7, gap_reset_s=0.5)

    n0 = len(t_pre)
    n1 = n0 + len(t_post1)
    assert np.all(np.isfinite(y_all[n0:])), "Pre-gap NaN/Inf leaked across gap reset"
    assert np.max(np.abs(y_all[n0:n1] - y_ref1)) < 1e-12
    assert np.max(np.abs(y_all[n1:] - y_ref2)) < 1e-12


def test_pr_regression_bone_transform_identity_and_quat_normalize_inf() -> None:
    """Tier 1 logic: unified Transform class + finite identity fallback for Inf/NaN quats."""
    from shark_py.slimevr import bone as bone_mod

    assert bone_mod.Transform is math_quat.Transform

    q_in = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [np.inf, 0.0, 0.0, 0.0],
            [1.0, -np.inf, 0.0, 0.0],
            [np.nan, 0.0, 0.0, 1.0],
            [0.0, 3.0, 4.0, 0.0],
        ],
        dtype=np.float64,
    )
    q_out = math_quat.quat_normalize_np(q_in)
    assert np.all(np.isfinite(q_out))
    for idx in range(4):
        assert np.allclose(q_out[idx], (1.0, 0.0, 0.0, 0.0), atol=1e-15)
    assert np.allclose(q_out[4], (0.0, 0.6, 0.8, 0.0), atol=1e-12)
