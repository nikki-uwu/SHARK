"""1-to-1 Python mirror of ``dev.slimevr.tracking.processor.ik.AutoHeadingOriKotlinNet``.

Architecture:
- 12 sensors (9 IMUs + 3 native: HMD, L_CTRL, R_CTRL), 24-dim aligned orientation features
- ``d_model = 96``, stride-8 temporal conv stem (``k=7 s=4 p=3``, ``k=5 s=2 p=2``)
- 3 coarse + 1 refine ``SpatioTemporalBlock`` (DW-Sep dilated 1D conv + 4-head spatial attention + FFN)
- ``K = 2`` iterative counter-rotation passes inside the 5 Hz rolling window (``T = 100..600``)
- Exact calibrated ``zfirm`` shrinkage matching ``AutoHeadingOriKotlinNet.kt``.

Backends:
- Default CPU path: vectorized NumPy (``np.float32`` default matching Kotlin ``FloatArray``,
  or optional ``np.float64``) using ``sliding_window_view`` + BLAS GEMM ``@`` for Conv1d.
  Zero ``torch`` import at module top-level or during CPU runs.
- Optional CUDA batch path: ``device="cuda"`` / ``infer_batch(..., device="cuda", batch_size=64)``
  with strictly lazy ``import torch`` inside the CUDA helper only and TF32 explicitly disabled
  (``allow_tf32 = False``) for exact IEEE-754 FP32 parity.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import BinaryIO, Callable, Sequence
import zipfile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import ik_math


# ---------------------------------------------------------------------------
# Public result container
# ---------------------------------------------------------------------------


@dataclass
class InferenceResult:
    """Output of ``AutoHeadingOriKotlinNet.infer`` (``AutoHeadingOriKotlinNet.kt:155-162``)."""

    corObsDeg: np.ndarray
    corZfirmDeg: np.ndarray
    maskZfirm: np.ndarray
    relSigDeg: np.ndarray
    roomSigDeg: float
    activeMask: np.ndarray


@dataclass(frozen=True)
class _BlockOffsets:
    tNormW: int
    tNormB: int
    tDwW: int
    tDwB: int
    tPwW: int
    tPwB: int
    sNormW: int
    sNormB: int
    sQkvW: int
    sQkvB: int
    sOutW: int
    sOutB: int
    fNormW: int
    fNormB: int
    fFc1W: int
    fFc1B: int
    fFc2W: int
    fFc2B: int


def _block_offsets_at(base: int) -> _BlockOffsets:
    o = base
    tNormW = o; o += 96
    tNormB = o; o += 96
    tDwW = o; o += 480
    tDwB = o; o += 96
    tPwW = o; o += 9216
    tPwB = o; o += 96
    sNormW = o; o += 96
    sNormB = o; o += 96
    sQkvW = o; o += 27648
    sQkvB = o; o += 288
    sOutW = o; o += 9216
    sOutB = o; o += 96
    fNormW = o; o += 96
    fNormB = o; o += 96
    fFc1W = o; o += 18432
    fFc1B = o; o += 192
    fFc2W = o; o += 18432
    fFc2B = o
    return _BlockOffsets(
        tNormW, tNormB, tDwW, tDwB, tPwW, tPwB,
        sNormW, sNormB, sQkvW, sQkvB, sOutW, sOutB,
        fNormW, fNormB, fFc1W, fFc1B, fFc2W, fFc2B,
    )


@dataclass(frozen=True)
class _NumpyBlockWeights:
    t_norm_w: np.ndarray
    t_norm_b: np.ndarray
    t_dw_w: np.ndarray      # (96, 5)
    t_dw_b: np.ndarray      # (96,)
    t_pw_wt: np.ndarray     # (96, 96) transposed for x @ wt
    t_pw_b: np.ndarray      # (96,)
    s_norm_w: np.ndarray
    s_norm_b: np.ndarray
    s_qkv_wt: np.ndarray    # (96, 288)
    s_qkv_b: np.ndarray     # (288,)
    s_out_wt: np.ndarray    # (96, 96)
    s_out_b: np.ndarray     # (96,)
    f_norm_w: np.ndarray
    f_norm_b: np.ndarray
    f_fc1_wt: np.ndarray    # (96, 192)
    f_fc1_b: np.ndarray     # (192,)
    f_fc2_wt: np.ndarray    # (192, 96)
    f_fc2_b: np.ndarray     # (96,)


# ---------------------------------------------------------------------------
# Weights path resolution
# ---------------------------------------------------------------------------


_WEIGHTS_REL_SERVER = Path("SlimeVR-Server") / "server" / "core" / "src" / "main" / "resources" / "ik" / "auto_heading_ori_weights.bin"
_WEIGHTS_REL_RESOURCES = Path("server") / "core" / "src" / "main" / "resources" / "ik" / "auto_heading_ori_weights.bin"
_WEIGHTS_JAR_MEMBER = "ik/auto_heading_ori_weights.bin"
_JAR_REL_DIST = Path("dist") / "slimevr.jar"
_JAR_REL_SERVER_DIST = Path("SlimeVR-Server") / "dist" / "slimevr.jar"


def _is_jar_or_zip_path(path: Path) -> bool:
    return path.suffix.lower() in (".jar", ".zip")


def _jar_has_weights(jar_path: Path, member: str = _WEIGHTS_JAR_MEMBER) -> bool:
    if not jar_path.is_file():
        return False
    try:
        with zipfile.ZipFile(jar_path, "r") as zf:
            zf.getinfo(member)
            return True
    except (OSError, KeyError, zipfile.BadZipFile):
        return False


def resolve_weights_path(weights_path: str | os.PathLike[str] | None = None) -> Path:
    """Locate ``auto_heading_ori_weights.bin`` via explicit arg, env var, loose resources, or ``dist/slimevr.jar``."""
    if weights_path is not None:
        p = Path(weights_path)
        if p.is_file():
            if _is_jar_or_zip_path(p) and not _jar_has_weights(p):
                raise FileNotFoundError(
                    f"AutoHeadingOriKotlinNet weights member {_WEIGHTS_JAR_MEMBER!r} not found in archive: {p}"
                )
            return p
        raise FileNotFoundError(f"AutoHeadingOriKotlinNet weights file not found: {p}")

    env_path = os.environ.get("SHARK_TINY_ORI_WEIGHTS")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            if _is_jar_or_zip_path(p) and not _jar_has_weights(p):
                raise FileNotFoundError(
                    f"SHARK_TINY_ORI_WEIGHTS archive is missing {_WEIGHTS_JAR_MEMBER!r}: {p}"
                )
            return p
        raise FileNotFoundError(
            f"SHARK_TINY_ORI_WEIGHTS points to a missing file: {p}"
        )

    here = Path(__file__).resolve()
    cwd = Path.cwd()
    loose_candidates: list[Path] = []
    for ancestor in here.parents:
        loose_candidates.append(ancestor / _WEIGHTS_REL_SERVER)
        loose_candidates.append(ancestor / _WEIGHTS_REL_RESOURCES)
    loose_candidates.append(cwd / _WEIGHTS_REL_SERVER)
    loose_candidates.append(cwd / _WEIGHTS_REL_RESOURCES)
    loose_candidates.append(cwd / "auto_heading_ori_weights.bin")

    seen: set[Path] = set()
    for cand in loose_candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if cand.is_file():
            return cand

    # Fallback: read embedded ik/auto_heading_ori_weights.bin directly from dist/slimevr.jar
    jar_candidates: list[Path] = []
    env_jar = os.environ.get("SHARK_PY_JAR_PATH")
    if env_jar:
        jar_candidates.append(Path(env_jar))
    for ancestor in here.parents:
        jar_candidates.append(ancestor / _JAR_REL_DIST)
        jar_candidates.append(ancestor / _JAR_REL_SERVER_DIST)
    jar_candidates.append(cwd / _JAR_REL_DIST)
    jar_candidates.append(cwd / _JAR_REL_SERVER_DIST)
    jar_candidates.append(cwd / "slimevr.jar")

    for cand in jar_candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if _jar_has_weights(cand):
            return cand

    raise FileNotFoundError(
        "Could not locate auto_heading_ori_weights.bin (loose file or inside dist/slimevr.jar). "
        "Pass weights_path explicitly or set SHARK_TINY_ORI_WEIGHTS."
    )


# ---------------------------------------------------------------------------
# Vectorized NumPy helpers
# ---------------------------------------------------------------------------


def _silu_np(x: np.ndarray) -> np.ndarray:
    """Vectorized SiLU activation matching Kotlin ``silu`` (clamped to avoid overflow)."""
    # Kotlin AutoHeadingOriKotlinNet.silu -> vectorized NumPy x / (1 + exp(-x))
    neg = np.clip(-x, -80.0, 80.0).astype(x.dtype, copy=False)
    one = x.dtype.type(1.0)
    return x / (one + np.exp(neg))


def _layer_norm_np(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray,
    eps: float,
) -> np.ndarray:
    """Last-axis LayerNorm preserving ``x.dtype`` (FP32 or FP64)."""
    # Kotlin AutoHeadingOriKotlinNet.layerNormLastDim -> vectorized NumPy LayerNorm
    dt = x.dtype
    mean = x.mean(axis=-1, keepdims=True, dtype=dt)
    diff = x - mean
    var = (diff * diff).mean(axis=-1, keepdims=True, dtype=dt)
    inv_std = dt.type(1.0) / np.sqrt(var + dt.type(eps))
    return diff * inv_std * w + b


def _conv1d_strided_np(
    x: np.ndarray,
    w_flat_t: np.ndarray,
    b: np.ndarray,
    kernel_size: int,
    stride: int,
    padding: int,
) -> np.ndarray:
    """Vectorized Conv1d via ``sliding_window_view`` + BLAS GEMM ``@``.

    Args:
        x: ``[N, T, C_in]`` contiguous array.
        w_flat_t: ``[C_in * K, C_out]`` contiguous array (from ``[C_out, C_in, K]``).
        b: ``[C_out]`` bias vector.
    Returns:
        ``[N, L_out, C_out]`` array where ``L_out = (T + 2*padding - kernel_size) // stride + 1``.
    """
    # Kotlin AutoHeadingOriKotlinNet.encodeStem tconv1/tconv2 -> sliding_window_view + BLAS GEMM
    n_seq, _, c_in = x.shape
    c_out = b.shape[0]
    if padding > 0:
        x_pad = np.pad(
            x,
            ((0, 0), (padding, padding), (0, 0)),
            mode="constant",
            constant_values=x.dtype.type(0.0),
        )
    else:
        x_pad = x
    # sliding_window_view along axis=1 produces shape [N, T_win, C_in, K]
    win = sliding_window_view(x_pad, kernel_size, axis=1)[:, ::stride, :, :]
    l_out = win.shape[1]
    cols = np.ascontiguousarray(win).reshape(n_seq * l_out, c_in * kernel_size)
    out = cols @ w_flat_t
    out += b
    return out.reshape(n_seq, l_out, c_out)


def _quat_to_mat3_batch_np(q: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Convert ``[..., 4]`` (``xyzw``) quaternions to ``[..., 3, 3]`` rotation matrices."""
    # Kotlin AutoHeadingOriKotlinNet.quatToMat3 -> vectorized NumPy rotation matrix
    qf = np.asarray(q, dtype=dtype)
    qx = qf[..., 0]
    qy = qf[..., 1]
    qz = qf[..., 2]
    qw = qf[..., 3]
    # Match Kotlin sqrt((x*x + y*y + z*z + w*w).toDouble()).toFloat()
    n_sq = (
        qx.astype(np.float64) ** 2
        + qy.astype(np.float64) ** 2
        + qz.astype(np.float64) ** 2
        + qw.astype(np.float64) ** 2
    )
    n = np.sqrt(n_sq).astype(dtype)
    one = dtype.type(1.0)
    two = dtype.type(2.0)
    eps = dtype.type(1e-8)
    inv = np.where(n > eps, one / np.where(n > eps, n, one), one)
    qx = qx * inv
    qy = qy * inv
    qz = qz * inv
    qw = qw * inv
    xx = qx * qx
    yy = qy * qy
    zz = qz * qz
    xy = qx * qy
    xz = qx * qz
    yz = qy * qz
    xw = qx * qw
    yw = qy * qw
    zw = qz * qw
    out = np.empty(qf.shape[:-1] + (3, 3), dtype=dtype)
    out[..., 0, 0] = one - two * (yy + zz)
    out[..., 0, 1] = two * (xy - zw)
    out[..., 0, 2] = two * (xz + yw)
    out[..., 1, 0] = two * (xy + zw)
    out[..., 1, 1] = one - two * (xx + zz)
    out[..., 1, 2] = two * (yz - xw)
    out[..., 2, 0] = two * (xz - yw)
    out[..., 2, 1] = two * (yz + xw)
    out[..., 2, 2] = one - two * (xx + yy)
    return out


def _half_skew_delta_r_np(m_cur: np.ndarray, m_prev: np.ndarray) -> np.ndarray:
    """Half-skew vector of ``dR = m_cur @ m_prev^T`` (``AutoHeadingOriKotlinNet.kt:1326-1365``)."""
    # Kotlin AutoHeadingOriKotlinNet.computeHalfSkewDeltaR -> vectorized NumPy matmul + skew
    dr = np.matmul(m_cur, np.swapaxes(m_prev, -1, -2))
    half = m_cur.dtype.type(0.5)
    out = np.empty(m_cur.shape[:-2] + (3,), dtype=m_cur.dtype)
    out[..., 0] = half * (dr[..., 2, 1] - dr[..., 1, 2])
    out[..., 1] = half * (dr[..., 0, 2] - dr[..., 2, 0])
    out[..., 2] = half * (dr[..., 1, 0] - dr[..., 0, 1])
    return out


# ---------------------------------------------------------------------------
# AutoHeadingOriKotlinNet
# ---------------------------------------------------------------------------


class AutoHeadingOriKotlinNet:
    """Stateless 5 Hz orientation-only neural heading estimator (``AutoHeadingOriKotlinNet.kt``)."""

    RESOURCE_PATH: str = "/ik/auto_heading_ori_weights.bin"
    EXPECTED_FLOATS: int = 658_759
    IN_DIM: int = 24
    D_MODEL: int = 96
    N_HEADS: int = 4
    HEAD_DIM: int = D_MODEL // N_HEADS  # 24
    N_SENSORS: int = 12
    N_ITERS: int = 2
    LN_EPS: float = 1e-5
    RAD_TO_DEG: float = 180.0 / math.pi
    DEG_TO_RAD: float = math.pi / 180.0
    LOG_SIG_MIN: float = math.log(0.5 * math.pi / 180.0)
    LOG_SIG_MAX: float = math.log(120.0 * math.pi / 180.0)
    ROOM_IDX: tuple[int, ...] = (0, 1, 2, 7, 8, 9, 10, 11)

    # Exact manifest offsets matching auto_heading_ori_weights.bin
    OFF_SENSOR_EMB: int = 0
    OFF_PROJ_FC_W: int = 1152
    OFF_PROJ_FC_B: int = 3456
    OFF_PROJ_LN_W: int = 3552
    OFF_PROJ_LN_B: int = 3648
    OFF_TCONV1_W: int = 3744
    OFF_TCONV1_B: int = 68256
    OFF_TCONV2_W: int = 68352
    OFF_TCONV2_B: int = 114432

    COARSE_BLOCKS: tuple[_BlockOffsets, ...] = (
        _block_offsets_at(114528),
        _block_offsets_at(199392),
        _block_offsets_at(284256),
    )
    COARSE_DILATIONS: tuple[int, ...] = (1, 2, 4)

    OFF_COARSE_NORM_W: int = 369120
    OFF_COARSE_NORM_B: int = 369216
    OFF_REF_FUSE_FC_W: int = 369312
    OFF_REF_FUSE_FC_B: int = 387744
    OFF_REF_FUSE_LN_W: int = 387840
    OFF_REF_FUSE_LN_B: int = 387936
    REFINE_BLOCK: _BlockOffsets = _block_offsets_at(388032)
    OFF_REFINE_NORM_W: int = 472896
    OFF_REFINE_NORM_B: int = 472992
    OFF_POOL_SCORE_W: int = 473088
    OFF_POOL_SCORE_B: int = 473184
    OFF_POOL_PROJ_W: int = 473185
    OFF_POOL_PROJ_B: int = 491617
    OFF_REL_FC1_W: int = 491713
    OFF_REL_FC1_B: int = 510145
    OFF_REL_FC2_W: int = 510241
    OFF_REL_FC2_B: int = 510529
    OFF_ROOM_FC1_W: int = 510532
    OFF_ROOM_FC1_B: int = 657988
    OFF_ROOM_FC2_W: int = 658180
    OFF_ROOM_FC2_B: int = 658756

    def __init__(
        self,
        weights: np.ndarray,
        dtype: np.dtype | type = np.float32,
    ) -> None:
        raw = np.asarray(weights, dtype=np.float32).ravel()
        if raw.size != self.EXPECTED_FLOATS:
            raise ValueError(
                f"Invalid AutoHeadingOriKotlinNet weights count: {raw.size} "
                f"(expected {self.EXPECTED_FLOATS})"
            )
        dt = np.dtype(dtype)
        if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError(f"Unsupported dtype {dt}; expected float32 or float64")
        self.dtype: np.dtype = dt
        self._w_raw_f32: np.ndarray = np.ascontiguousarray(raw, dtype=np.float32)
        w = np.ascontiguousarray(raw, dtype=dt)
        self._w: np.ndarray = w

        # Unpack all parameter slices for vectorized NumPy execution
        D = self.D_MODEL
        self._sensor_emb = w[self.OFF_SENSOR_EMB : self.OFF_SENSOR_EMB + self.N_SENSORS * D].reshape(self.N_SENSORS, D)
        self._proj_fc_wt = np.ascontiguousarray(
            w[self.OFF_PROJ_FC_W : self.OFF_PROJ_FC_W + D * self.IN_DIM].reshape(D, self.IN_DIM).T
        )
        self._proj_fc_b = w[self.OFF_PROJ_FC_B : self.OFF_PROJ_FC_B + D]
        self._proj_ln_w = w[self.OFF_PROJ_LN_W : self.OFF_PROJ_LN_W + D]
        self._proj_ln_b = w[self.OFF_PROJ_LN_B : self.OFF_PROJ_LN_B + D]

        self._tconv1_w = w[self.OFF_TCONV1_W : self.OFF_TCONV1_W + D * D * 7].reshape(D, D, 7)
        self._tconv1_w_flat_t = np.ascontiguousarray(self._tconv1_w.reshape(D, D * 7).T)
        self._tconv1_b = w[self.OFF_TCONV1_B : self.OFF_TCONV1_B + D]

        self._tconv2_w = w[self.OFF_TCONV2_W : self.OFF_TCONV2_W + D * D * 5].reshape(D, D, 5)
        self._tconv2_w_flat_t = np.ascontiguousarray(self._tconv2_w.reshape(D, D * 5).T)
        self._tconv2_b = w[self.OFF_TCONV2_B : self.OFF_TCONV2_B + D]

        self._coarse_blocks = tuple(self._unpack_block(w, blk) for blk in self.COARSE_BLOCKS)
        self._coarse_norm_w = w[self.OFF_COARSE_NORM_W : self.OFF_COARSE_NORM_W + D]
        self._coarse_norm_b = w[self.OFF_COARSE_NORM_B : self.OFF_COARSE_NORM_B + D]

        self._ref_fuse_fc_wt = np.ascontiguousarray(
            w[self.OFF_REF_FUSE_FC_W : self.OFF_REF_FUSE_FC_W + D * (2 * D)].reshape(D, 2 * D).T
        )
        self._ref_fuse_fc_b = w[self.OFF_REF_FUSE_FC_B : self.OFF_REF_FUSE_FC_B + D]
        self._ref_fuse_ln_w = w[self.OFF_REF_FUSE_LN_W : self.OFF_REF_FUSE_LN_W + D]
        self._ref_fuse_ln_b = w[self.OFF_REF_FUSE_LN_B : self.OFF_REF_FUSE_LN_B + D]

        self._refine_block = self._unpack_block(w, self.REFINE_BLOCK)
        self._refine_norm_w = w[self.OFF_REFINE_NORM_W : self.OFF_REFINE_NORM_W + D]
        self._refine_norm_b = w[self.OFF_REFINE_NORM_B : self.OFF_REFINE_NORM_B + D]

        self._pool_score_w = w[self.OFF_POOL_SCORE_W : self.OFF_POOL_SCORE_W + D]
        self._pool_score_b = w[self.OFF_POOL_SCORE_B]
        self._pool_proj_wt = np.ascontiguousarray(
            w[self.OFF_POOL_PROJ_W : self.OFF_POOL_PROJ_W + D * (2 * D)].reshape(D, 2 * D).T
        )
        self._pool_proj_b = w[self.OFF_POOL_PROJ_B : self.OFF_POOL_PROJ_B + D]

        self._rel_fc1_wt = np.ascontiguousarray(
            w[self.OFF_REL_FC1_W : self.OFF_REL_FC1_W + D * (2 * D)].reshape(D, 2 * D).T
        )
        self._rel_fc1_b = w[self.OFF_REL_FC1_B : self.OFF_REL_FC1_B + D]
        self._rel_fc2_wt = np.ascontiguousarray(
            w[self.OFF_REL_FC2_W : self.OFF_REL_FC2_W + 3 * D].reshape(3, D).T
        )
        self._rel_fc2_b = w[self.OFF_REL_FC2_B : self.OFF_REL_FC2_B + 3]

        room_in_dim = len(self.ROOM_IDX) * D
        self._room_fc1_wt = np.ascontiguousarray(
            w[self.OFF_ROOM_FC1_W : self.OFF_ROOM_FC1_W + (2 * D) * room_in_dim].reshape(2 * D, room_in_dim).T
        )
        self._room_fc1_b = w[self.OFF_ROOM_FC1_B : self.OFF_ROOM_FC1_B + 2 * D]
        self._room_fc2_wt = np.ascontiguousarray(
            w[self.OFF_ROOM_FC2_W : self.OFF_ROOM_FC2_W + 3 * (2 * D)].reshape(3, 2 * D).T
        )
        self._room_fc2_b = w[self.OFF_ROOM_FC2_B : self.OFF_ROOM_FC2_B + 3]

        self._room_idx_arr = np.asarray(self.ROOM_IDX, dtype=np.intp)
        # Lazy CUDA weight cache keyed by (device_str, dtype_name); zero torch import until used
        self._cuda_cache: dict[tuple[str, str], dict[str, object]] = {}

    @classmethod
    def _unpack_block(cls, w: np.ndarray, blk: _BlockOffsets) -> _NumpyBlockWeights:
        D = cls.D_MODEL
        return _NumpyBlockWeights(
            t_norm_w=w[blk.tNormW : blk.tNormW + D],
            t_norm_b=w[blk.tNormB : blk.tNormB + D],
            t_dw_w=w[blk.tDwW : blk.tDwW + D * 5].reshape(D, 5),
            t_dw_b=w[blk.tDwB : blk.tDwB + D],
            t_pw_wt=np.ascontiguousarray(w[blk.tPwW : blk.tPwW + D * D].reshape(D, D).T),
            t_pw_b=w[blk.tPwB : blk.tPwB + D],
            s_norm_w=w[blk.sNormW : blk.sNormW + D],
            s_norm_b=w[blk.sNormB : blk.sNormB + D],
            s_qkv_wt=np.ascontiguousarray(w[blk.sQkvW : blk.sQkvW + (3 * D) * D].reshape(3 * D, D).T),
            s_qkv_b=w[blk.sQkvB : blk.sQkvB + 3 * D],
            s_out_wt=np.ascontiguousarray(w[blk.sOutW : blk.sOutW + D * D].reshape(D, D).T),
            s_out_b=w[blk.sOutB : blk.sOutB + D],
            f_norm_w=w[blk.fNormW : blk.fNormW + D],
            f_norm_b=w[blk.fNormB : blk.fNormB + D],
            f_fc1_wt=np.ascontiguousarray(w[blk.fFc1W : blk.fFc1W + (2 * D) * D].reshape(2 * D, D).T),
            f_fc1_b=w[blk.fFc1B : blk.fFc1B + 2 * D],
            f_fc2_wt=np.ascontiguousarray(w[blk.fFc2W : blk.fFc2W + D * (2 * D)].reshape(D, 2 * D).T),
            f_fc2_b=w[blk.fFc2B : blk.fFc2B + D],
        )

    # ------------------------------------------------------------------
    # Loaders & static angle helpers
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        weights_path: str | os.PathLike[str] | None = None,
        dtype: np.dtype | type = np.float32,
    ) -> AutoHeadingOriKotlinNet:
        """Load weights from explicit path, ``SHARK_TINY_ORI_WEIGHTS``, SlimeVR-Server resources, or ``dist/slimevr.jar``."""
        path = resolve_weights_path(weights_path)
        if _is_jar_or_zip_path(path):
            member = cls.RESOURCE_PATH.lstrip("/")
            with zipfile.ZipFile(path, "r") as zf:
                try:
                    with zf.open(member, "r") as f:
                        return cls.loadFromStream(f, dtype=dtype)
                except KeyError as exc:
                    raise FileNotFoundError(
                        f"AutoHeadingOriKotlinNet weights member {member!r} not found in archive: {path}"
                    ) from exc
        with path.open("rb") as f:
            return cls.loadFromStream(f, dtype=dtype)

    @classmethod
    def loadFromClasspath(
        cls,
        path: str = RESOURCE_PATH,
        weights_path: str | os.PathLike[str] | None = None,
        dtype: np.dtype | type = np.float32,
    ) -> AutoHeadingOriKotlinNet:
        """Mirror of ``AutoHeadingOriKotlinNet.loadFromClasspath``."""
        if weights_path is not None:
            return cls.load(weights_path=weights_path, dtype=dtype)
        if path != cls.RESOURCE_PATH and Path(path).is_file():
            return cls.load(weights_path=path, dtype=dtype)
        return cls.load(weights_path=None, dtype=dtype)

    @classmethod
    def loadFromStream(
        cls,
        stream: BinaryIO,
        dtype: np.dtype | type = np.float32,
    ) -> AutoHeadingOriKotlinNet:
        """Mirror of ``AutoHeadingOriKotlinNet.loadFromStream`` (little-endian float32)."""
        raw_bytes = stream.read()
        expected_bytes = cls.EXPECTED_FLOATS * 4
        if len(raw_bytes) != expected_bytes:
            raise ValueError(
                f"Invalid AutoHeadingOriKotlinNet weights size: {len(raw_bytes)} bytes "
                f"(expected {expected_bytes})"
            )
        arr = np.frombuffer(raw_bytes, dtype="<f4").astype(np.float32, copy=True)
        return cls(arr, dtype=dtype)

    @staticmethod
    def wrapDeg(deg: float | np.ndarray) -> float | np.ndarray:
        return ik_math.wrapDeg(deg)

    @staticmethod
    def wrapRad(rad: float | np.ndarray) -> float | np.ndarray:
        return ik_math.wrapRad(rad)

    @staticmethod
    def invalidZeroResult() -> InferenceResult:
        return InferenceResult(
            corObsDeg=np.zeros(9, dtype=np.float64),
            corZfirmDeg=np.zeros(9, dtype=np.float64),
            maskZfirm=np.zeros(9, dtype=bool),
            relSigDeg=np.full(8, 120.0, dtype=np.float64),
            roomSigDeg=120.0,
            activeMask=np.zeros(9, dtype=bool),
        )

    # ------------------------------------------------------------------
    # Public inference APIs
    # ------------------------------------------------------------------

    def infer(
        self,
        qImu: np.ndarray,
        vNat: np.ndarray,
        tLen: int | None = None,
        maskHmd: bool = False,
        paceSliceNs: int = 0,
        shouldAbort: Callable[[], bool] | None = None,
        imuDropMask: Sequence[bool] | np.ndarray | None = None,
        dropWaist: bool = False,
        device: str = "cpu",
    ) -> InferenceResult:
        """Run stateless inference on a single 5 Hz window (``AutoHeadingOriKotlinNet.kt:322-621``).

        Args:
            qImu: ``[T * 9 * 4]`` or ``[T, 9, 4]`` (``xyzw``) IMU quaternions.
            vNat: ``[T * 3 * 7]`` or ``[T, 3, 7]`` (``px, py, pz, qx, qy, qz, qw``) native poses.
            tLen: Number of 5 Hz frames ``T`` (required ``>= 16``). Inferred from ``qImu`` if ``None``.
            maskHmd: Zero out HMD orientation and angular velocity features.
            paceSliceNs: Ignored in Python reference (retained for exact Kotlin signature parity).
            shouldAbort: Optional abort predicate checked between stages.
            imuDropMask: Optional 9-element bool mask of dropped IMUs.
            dropWaist: Mirror hip into waist slot (slot 1) and mark slot 1 inactive.
            device: ``"cpu"`` (default NumPy) or ``"cuda"`` / ``"cuda:<idx>"`` (lazy PyTorch CUDA).
        """
        _ = paceSliceNs
        q_arr = np.asarray(qImu, dtype=self.dtype)
        v_arr = np.asarray(vNat, dtype=self.dtype)
        if tLen is None:
            t_len = int(q_arr.shape[0]) if q_arr.ndim == 3 else int(q_arr.size // 36)
        else:
            t_len = int(tLen)
        if t_len < 16:
            raise ValueError(f"Window too short for AutoHeadingOriKotlinNet: T={t_len}")

        if q_arr.ndim == 1:
            q_win = q_arr[: t_len * 36].reshape(1, t_len, 9, 4)
        else:
            q_win = q_arr[:t_len].reshape(1, t_len, 9, 4)

        if v_arr.ndim == 1:
            v_win = v_arr[: t_len * 21].reshape(1, t_len, 3, 7)
        else:
            v_win = v_arr[:t_len].reshape(1, t_len, 3, 7)

        if device != "cpu" and shouldAbort is None:
            return self.infer_batch(
                q_win,
                v_win,
                t_len=t_len,
                mask_hmd=maskHmd,
                imu_drop_mask=imuDropMask,
                drop_waist=dropWaist,
                device=device,
                batch_size=1,
            )[0]

        drop_mask_b = self._normalize_drop_mask(imuDropMask, 1)
        mask_hmd_b = np.array([bool(maskHmd)], dtype=bool)
        drop_waist_b = np.array([bool(dropWaist)], dtype=bool)
        return self._infer_batch_numpy(
            q_win,
            v_win,
            mask_hmd_b,
            drop_mask_b,
            drop_waist_b,
            should_abort=shouldAbort,
        )[0]

    def infer_batch(
        self,
        q_imu_batch: np.ndarray,
        v_nat_batch: np.ndarray,
        t_len: int | None = None,
        mask_hmd: bool | Sequence[bool] | np.ndarray = False,
        imu_drop_mask: Sequence[bool] | np.ndarray | None = None,
        drop_waist: bool | Sequence[bool] | np.ndarray = False,
        device: str = "cpu",
        batch_size: int = 64,
        fallback_cpu: bool = False,
    ) -> list[InferenceResult]:
        """Run batched inference over ``B`` windows of length ``T``.

        Supports both default NumPy CPU (``device="cpu"``) and optional lazy-imported
        PyTorch CUDA (``device="cuda"`` / ``"cuda:<idx>"``) with TF32 disabled.
        """
        q_raw = np.asarray(q_imu_batch, dtype=self.dtype)
        v_raw = np.asarray(v_nat_batch, dtype=self.dtype)
        if q_raw.ndim == 2:
            bsz = int(q_raw.shape[0])
            t_val = int(t_len) if t_len is not None else int(q_raw.shape[1] // 36)
            q_b = q_raw[:, : t_val * 36].reshape(bsz, t_val, 9, 4)
        elif q_raw.ndim == 4:
            bsz = int(q_raw.shape[0])
            t_val = int(t_len) if t_len is not None else int(q_raw.shape[1])
            q_b = q_raw[:, :t_val, :, :]
        else:
            raise ValueError(f"Expected q_imu_batch of shape [B, T, 9, 4] or [B, T*36], got {q_raw.shape}")

        if v_raw.ndim == 2:
            v_b = v_raw[:, : t_val * 21].reshape(bsz, t_val, 3, 7)
        elif v_raw.ndim == 4:
            v_b = v_raw[:, :t_val, :, :]
        else:
            raise ValueError(f"Expected v_nat_batch of shape [B, T, 3, 7] or [B, T*21], got {v_raw.shape}")

        if t_val < 16:
            raise ValueError(f"Window too short for AutoHeadingOriKotlinNet: T={t_val}")
        if bsz == 0:
            return []

        mask_hmd_b = self._normalize_bool_batch(mask_hmd, bsz)
        drop_waist_b = self._normalize_bool_batch(drop_waist, bsz)
        drop_mask_b = self._normalize_drop_mask(imu_drop_mask, bsz)
        chunk_sz = max(1, int(batch_size))

        use_cuda = str(device).lower().startswith("cuda")
        if use_cuda:
            try:
                return self._infer_batch_cuda_chunked(
                    q_b, v_b, mask_hmd_b, drop_mask_b, drop_waist_b, str(device), chunk_sz
                )
            except (ImportError, RuntimeError):
                if not fallback_cpu:
                    raise

        results: list[InferenceResult] = []
        for s0 in range(0, bsz, chunk_sz):
            s1 = min(bsz, s0 + chunk_sz)
            results.extend(
                self._infer_batch_numpy(
                    q_b[s0:s1],
                    v_b[s0:s1],
                    mask_hmd_b[s0:s1],
                    drop_mask_b[s0:s1],
                    drop_waist_b[s0:s1],
                    should_abort=None,
                )
            )
        return results

    # ------------------------------------------------------------------
    # Batch input normalization & post-processing
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_bool_batch(val: bool | Sequence[bool] | np.ndarray, bsz: int) -> np.ndarray:
        if isinstance(val, (bool, np.bool_)):
            return np.full(bsz, bool(val), dtype=bool)
        arr = np.asarray(val, dtype=bool).ravel()
        if arr.size != bsz:
            raise ValueError(f"Expected length {bsz} bool sequence, got {arr.size}")
        return arr

    @staticmethod
    def _normalize_drop_mask(
        mask: Sequence[bool] | np.ndarray | None,
        bsz: int,
    ) -> np.ndarray:
        if mask is None:
            return np.zeros((bsz, 9), dtype=bool)
        arr = np.asarray(mask, dtype=bool)
        if arr.ndim == 1:
            if arr.size != 9:
                raise ValueError(f"imuDropMask must have length 9, got {arr.size}")
            return np.broadcast_to(arr[None, :], (bsz, 9)).copy()
        if arr.ndim == 2 and arr.shape == (bsz, 9):
            return arr.copy()
        raise ValueError(f"imuDropMask must have shape (9,) or ({bsz}, 9), got {arr.shape}")

    def _preprocess_inputs_np(
        self,
        q_imu: np.ndarray,      # [B, T, 9, 4]
        v_nat: np.ndarray,      # [B, T, 3, 7]
        mask_hmd_b: np.ndarray, # [B]
        drop_mask_b: np.ndarray,  # [B, 9]
        drop_waist_b: np.ndarray,  # [B]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Validate finiteness and compute static rotation/velocity/relPos tensors."""
        dt = self.dtype
        bsz, t_len, _, _ = q_imu.shape

        # Copy hip -> waist for samples with dropWaist=True before validation
        q_eff = q_imu.copy()
        if np.any(drop_waist_b):
            dw_idx = np.flatnonzero(drop_waist_b)
            q_eff[dw_idx, :, 1, :] = q_eff[dw_idx, :, 0, :]

        # Validity check matching Kotlin lines 346-396 (dropped IMUs & masked HMD quats skipped)
        valid_b = np.all(np.isfinite(v_nat[:, :, :, :3]), axis=(1, 2, 3))
        imu_non_dropped = ~drop_mask_b[:, None, :, None]  # [B, 1, 9, 1]
        imu_q_ok = np.all(np.isfinite(q_eff) | (~imu_non_dropped), axis=(1, 2, 3))
        valid_b &= imu_q_ok
        nat_q_ok_hmd = np.all(np.isfinite(v_nat[:, :, 0, 3:7]), axis=(1, 2)) | mask_hmd_b
        nat_q_ok_ctrl = np.all(np.isfinite(v_nat[:, :, 1:3, 3:7]), axis=(1, 2, 3))
        valid_b &= nat_q_ok_hmd & nat_q_ok_ctrl

        # Sanitize non-finite entries on invalid samples so vectorized batch ops stay clean
        if not np.all(valid_b):
            q_eff = np.where(np.isfinite(q_eff), q_eff, dt.type(0.0))
            v_nat_clean = np.where(np.isfinite(v_nat), v_nat, dt.type(0.0))
        else:
            v_nat_clean = v_nat

        # Zero dropped IMU quats -> mat3 zeroed cleanly after quatToMat3
        m_imu_scr = _quat_to_mat3_batch_np(q_eff, dt)  # [B, T, 9, 3, 3]
        if np.any(drop_mask_b):
            m_imu_scr = np.where(drop_mask_b[:, None, :, None, None], dt.type(0.0), m_imu_scr)

        # Native positions relative to p0 (t=0, HMD)
        p0 = v_nat_clean[:, 0:1, 0:1, :3]  # [B, 1, 1, 3]
        p_nat = v_nat_clean[:, :, :, :3] - p0  # [B, T, 3, 3]

        m_nat = _quat_to_mat3_batch_np(v_nat_clean[:, :, :, 3:7], dt)  # [B, T, 3, 3, 3]
        if np.any(mask_hmd_b):
            m_nat[mask_hmd_b, :, 0, :, :] = dt.type(0.0)

        # relPosNat relative to HMD at same t, zeroed if dist > 1.15 m
        rel = p_nat - p_nat[:, :, 0:1, :]
        d2 = np.sum(rel * rel, axis=-1, keepdims=True)
        lim2 = dt.type(1.15) * dt.type(1.15)
        rel_pos_nat = np.where(d2 <= lim2, rel, dt.type(0.0))

        # velNat and wwNat
        vel_nat = np.zeros((bsz, t_len, 3, 3), dtype=dt)
        ww_nat = np.zeros((bsz, t_len, 3, 3), dtype=dt)
        if t_len > 1:
            five = dt.type(5.0)
            four = dt.type(4.0)
            vel_step = np.clip((p_nat[:, 1:, :, :] - p_nat[:, :-1, :, :]) * five, -four, four)
            vel_nat[:, 1:, :, :] = vel_step
            vel_nat[:, 0, :, :] = vel_step[:, 0, :, :]

            ww_step = _half_skew_delta_r_np(m_nat[:, 1:, :, :, :], m_nat[:, :-1, :, :, :])
            if np.any(mask_hmd_b):
                ww_step[mask_hmd_b, :, 0, :] = dt.type(0.0)
            ww_nat[:, 1:, :, :] = ww_step
            ww_nat[:, 0, :, :] = ww_step[:, 0, :, :]

        return valid_b, m_imu_scr, m_nat, ww_nat, vel_nat, rel_pos_nat

    def _build_features_np(
        self,
        m_imu_k: np.ndarray,      # [B, T, 9, 3, 3]
        m_nat: np.ndarray,        # [B, T, 3, 3, 3]
        ww_nat: np.ndarray,       # [B, T, 3, 3]
        vel_nat: np.ndarray,      # [B, T, 3, 3]
        rel_pos_nat: np.ndarray,  # [B, T, 3, 3]
        iter_idx: int,
        mask_hmd_b: np.ndarray,   # [B]
        drop_mask_b: np.ndarray,  # [B, 9]
    ) -> np.ndarray:
        """Build ``[B, T, 12, 24]`` aligned orientation features (``AutoHeadingOriKotlinNet.kt:632-756``)."""
        dt = self.dtype
        bsz, t_len, _, _, _ = m_imu_k.shape
        tok = np.empty((bsz, t_len, self.N_SENSORS, self.IN_DIM), dtype=dt)

        it_f = dt.type(float(iter_idx) / 2.0)
        hmd_ok = np.where(mask_hmd_b, dt.type(0.0), dt.type(1.0))[:, None, None]  # [B, 1, 1]

        hip_fwd_x = -m_imu_k[:, :, 0:1, 0, 2]   # [B, T, 1]
        hip_fwd_z = -m_imu_k[:, :, 0:1, 2, 2]
        hip_up_y = m_imu_k[:, :, 0:1, 1, 1]

        ch_fwd_x = -m_imu_k[:, :, 2:3, 0, 2]    # [B, T, 1]
        ch_fwd_z = -m_imu_k[:, :, 2:3, 2, 2]

        hmd_fwd_x = -m_nat[:, :, 0:1, 0, 2]
        hmd_fwd_z = -m_nat[:, :, 0:1, 2, 2]
        v_hmd_x = vel_nat[:, :, 0:1, 0]
        v_hmd_z = vel_nat[:, :, 0:1, 2]

        # IMU angular velocity ww_i with t=0 duplicating (tSrc=1, tPrev=0)
        ww_imu = np.zeros((bsz, t_len, 9, 3), dtype=dt)
        if t_len > 1:
            ww_step = _half_skew_delta_r_np(m_imu_k[:, 1:, :, :, :], m_imu_k[:, :-1, :, :, :])
            ww_imu[:, 1:, :, :] = ww_step
            ww_imu[:, 0, :, :] = ww_step[:, 0, :, :]

        # wb_i = mImuK[t]^T @ ww_i
        wb_imu = np.matmul(np.swapaxes(m_imu_k, -1, -2), ww_imu[..., None])[..., 0]

        # 9 IMUs
        tok[:, :, :9, 0] = m_imu_k[:, :, :, 0, 0]
        tok[:, :, :9, 1] = m_imu_k[:, :, :, 0, 1]
        tok[:, :, :9, 2] = m_imu_k[:, :, :, 1, 0]
        tok[:, :, :9, 3] = m_imu_k[:, :, :, 1, 1]
        tok[:, :, :9, 4] = m_imu_k[:, :, :, 2, 0]
        tok[:, :, :9, 5] = m_imu_k[:, :, :, 2, 1]
        tok[:, :, :9, 6:9] = ww_imu
        tok[:, :, :9, 9:12] = wb_imu
        tok[:, :, :9, 12:15] = m_imu_k[:, :, :, 1, :]  # row 1

        fx = -m_imu_k[:, :, :, 0, 2]
        fz = -m_imu_k[:, :, :, 2, 2]
        tok[:, :, :9, 15] = fx * hip_fwd_x + fz * hip_fwd_z
        tok[:, :, :9, 16] = hip_fwd_z * fx - hip_fwd_x * fz
        tok[:, :, :9, 17] = fx * hmd_fwd_x + fz * hmd_fwd_z
        tok[:, :, :9, 18] = hmd_fwd_z * fx - hmd_fwd_x * fz
        tok[:, :, :9, 19] = fx * v_hmd_x + fz * v_hmd_z
        tok[:, :, :9, 20] = v_hmd_z * fx - v_hmd_x * fz
        tok[:, :, :9, 21] = m_imu_k[:, :, :, 1, 1] - hip_up_y
        tok[:, :, :9, 22] = it_f
        tok[:, :, :9, 23] = hmd_ok

        # 3 native devices
        tok[:, :, 9:, 0] = m_nat[:, :, :, 0, 0]
        tok[:, :, 9:, 1] = m_nat[:, :, :, 0, 1]
        tok[:, :, 9:, 2] = m_nat[:, :, :, 1, 0]
        tok[:, :, 9:, 3] = m_nat[:, :, :, 1, 1]
        tok[:, :, 9:, 4] = m_nat[:, :, :, 2, 0]
        tok[:, :, 9:, 5] = m_nat[:, :, :, 2, 1]
        tok[:, :, 9:, 6:9] = ww_nat
        tok[:, :, 9:, 9:12] = vel_nat
        tok[:, :, 9:, 12:15] = m_nat[:, :, :, 1, :]  # row 1
        tok[:, :, 9:, 15:18] = rel_pos_nat

        rpx = rel_pos_nat[:, :, :, 0]
        rpz = rel_pos_nat[:, :, :, 2]
        vx = vel_nat[:, :, :, 0]
        vz = vel_nat[:, :, :, 2]
        tok[:, :, 9:, 18] = rpx * ch_fwd_x + rpz * ch_fwd_z
        tok[:, :, 9:, 19] = ch_fwd_z * rpx - ch_fwd_x * rpz
        tok[:, :, 9:, 20] = vx * ch_fwd_x + vz * ch_fwd_z
        tok[:, :, 9:, 21] = ch_fwd_z * vx - ch_fwd_x * vz
        tok[:, :, 9:, 22] = it_f
        tok[:, :, 9:, 23] = hmd_ok

        # Zero dropped IMU feature channels
        if np.any(drop_mask_b):
            tok[:, :, :9, :] = np.where(drop_mask_b[:, None, :, None], dt.type(0.0), tok[:, :, :9, :])

        return tok

    def _encode_stem_np(self, tok: np.ndarray) -> np.ndarray:
        """Stem: ``proj_fc -> LN -> SiLU -> tconv1(k=7,s=4,p=3) -> SiLU -> tconv2(k=5,s=2,p=2) -> SiLU + emb``."""
        bsz, t_len, n_s, _ = tok.shape
        h = tok @ self._proj_fc_wt + self._proj_fc_b
        h = _silu_np(_layer_norm_np(h, self._proj_ln_w, self._proj_ln_b, self.LN_EPS))
        # [B, T, S, D] -> [B*S, T, D]
        h_st = np.ascontiguousarray(h.transpose(0, 2, 1, 3)).reshape(bsz * n_s, t_len, self.D_MODEL)
        c1 = _silu_np(_conv1d_strided_np(h_st, self._tconv1_w_flat_t, self._tconv1_b, 7, 4, 3))
        c2 = _silu_np(_conv1d_strided_np(c1, self._tconv2_w_flat_t, self._tconv2_b, 5, 2, 2))
        l2 = c2.shape[1]
        # [B, S, L2, D] + [1, S, 1, D] -> [B, L2, S, D]
        out = c2.reshape(bsz, n_s, l2, self.D_MODEL) + self._sensor_emb[None, :, None, :]
        return np.ascontiguousarray(out.transpose(0, 2, 1, 3))

    def _run_block_np(self, x: np.ndarray, blk: _NumpyBlockWeights, dilation: int) -> np.ndarray:
        """``KotlinSpatioTemporalBlock`` in NumPy (``AutoHeadingOriKotlinNet.kt:1062-1146``)."""
        dt = self.dtype
        bsz, l_len, n_s, d_model = x.shape

        # 1. Temporal DW-Sep dilated conv + PW linear + residual
        h = _layer_norm_np(x, blk.t_norm_w, blk.t_norm_b, self.LN_EPS)
        pad = 2 * dilation
        h_pad = np.pad(
            h,
            ((0, 0), (pad, pad), (0, 0), (0, 0)),
            mode="constant",
            constant_values=dt.type(0.0),
        )
        # Vectorized 5-tap depthwise dilated convolution
        dw = np.broadcast_to(blk.t_dw_b, (bsz, l_len, n_s, d_model)).copy()
        for m in range(5):
            off = m * dilation
            dw += h_pad[:, off : off + l_len, :, :] * blk.t_dw_w[:, m]
        dw = _silu_np(dw)
        x = x + (dw @ blk.t_pw_wt + blk.t_pw_b)

        # 2. Spatial 4-head self-attention across S=12 sensors at each time step l
        h = _layer_norm_np(x, blk.s_norm_w, blk.s_norm_b, self.LN_EPS)
        qkv = (h @ blk.s_qkv_wt + blk.s_qkv_b).reshape(bsz, l_len, n_s, 3, self.N_HEADS, self.HEAD_DIM)
        q = qkv[:, :, :, 0, :, :].transpose(0, 1, 3, 2, 4)  # [B, L, H, S, Dh]
        k = qkv[:, :, :, 1, :, :].transpose(0, 1, 3, 2, 4)
        v = qkv[:, :, :, 2, :, :].transpose(0, 1, 3, 2, 4)
        scale = dt.type(1.0 / math.sqrt(float(self.HEAD_DIM)))
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale  # [B, L, H, S, S]
        scores_max = np.max(scores, axis=-1, keepdims=True)
        exp_sc = np.exp(np.clip(scores - scores_max, -80.0, 0.0).astype(dt, copy=False))
        probs = exp_sc / np.sum(exp_sc, axis=-1, keepdims=True, dtype=dt)
        att = np.matmul(probs, v).transpose(0, 1, 3, 2, 4).reshape(bsz, l_len, n_s, d_model)
        x = x + (att @ blk.s_out_wt + blk.s_out_b)

        # 3. FFN: LN -> Linear(96->192) -> SiLU -> Linear(192->96) + residual
        h = _layer_norm_np(x, blk.f_norm_w, blk.f_norm_b, self.LN_EPS)
        mid = _silu_np(h @ blk.f_fc1_wt + blk.f_fc1_b)
        x = x + (mid @ blk.f_fc2_wt + blk.f_fc2_b)
        return x

    def _pool_and_decode_np(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Attention + mean temporal pool and ``rel`` / ``room`` decoders (``kt:1148-1246``)."""
        dt = self.dtype
        bsz, l_len, _, d_model = x.shape
        scores = np.matmul(x, self._pool_score_w) + self._pool_score_b  # [B, L, S]
        scores_max = np.max(scores, axis=1, keepdims=True)
        exp_sc = np.exp(scores - scores_max).astype(dt, copy=False)
        aw = exp_sc / np.sum(exp_sc, axis=1, keepdims=True, dtype=dt)  # [B, L, S]

        att_pool = np.sum(aw[..., None] * x, axis=1, dtype=dt)         # [B, S, D]
        mean_pool = np.sum(x, axis=1, dtype=dt) * dt.type(1.0 / l_len) # [B, S, D]
        att_mean = np.concatenate((att_pool, mean_pool), axis=-1)      # [B, S, 2D]
        pooled = _silu_np(att_mean @ self._pool_proj_wt + self._pool_proj_b)  # [B, S, D]

        # rel_fc1 + SiLU + rel_fc2 for sensors 1..8 concatenated with hip(0)
        hip_rep = np.broadcast_to(pooled[:, 0:1, :], (bsz, 8, d_model))
        rel_in = np.concatenate((pooled[:, 1:9, :], hip_rep), axis=-1)  # [B, 8, 2D]
        h_rel = _silu_np(rel_in @ self._rel_fc1_wt + self._rel_fc1_b)   # [B, 8, D]
        rel_out = h_rel @ self._rel_fc2_wt + self._rel_fc2_b            # [B, 8, 3]

        # room_fc1 (768 -> 192) + SiLU + room_fc2 (192 -> 3)
        room_in = pooled[:, self._room_idx_arr, :].reshape(bsz, len(self.ROOM_IDX) * d_model)
        room_h = _silu_np(room_in @ self._room_fc1_wt + self._room_fc1_b)
        room_out = room_h @ self._room_fc2_wt + self._room_fc2_b        # [B, 3]
        return rel_out, room_out

    def _apply_ry_counter_rot_np(self, m_imu_scr: np.ndarray, delta_cur: np.ndarray) -> np.ndarray:
        """Left-multiply ``m_imu_scr`` ``[B, T, 9, 3, 3]`` by ``Ry(delta_cur)`` ``[B, 9]``."""
        dt = self.dtype
        c = np.cos(delta_cur).astype(dt)[:, None, :, None]  # [B, 1, 9, 1]
        s = np.sin(delta_cur).astype(dt)[:, None, :, None]
        out = np.empty_like(m_imu_scr)
        r0 = m_imu_scr[:, :, :, 0, :]
        r1 = m_imu_scr[:, :, :, 1, :]
        r2 = m_imu_scr[:, :, :, 2, :]
        out[:, :, :, 0, :] = c * r0 + s * r2
        out[:, :, :, 1, :] = r1
        out[:, :, :, 2, :] = -s * r0 + c * r2
        return out

    def _infer_batch_numpy(
        self,
        q_imu: np.ndarray,
        v_nat: np.ndarray,
        mask_hmd_b: np.ndarray,
        drop_mask_b: np.ndarray,
        drop_waist_b: np.ndarray,
        should_abort: Callable[[], bool] | None = None,
    ) -> list[InferenceResult]:
        bsz = q_imu.shape[0]
        valid_b, m_imu_scr, m_nat, ww_nat, vel_nat, rel_pos_nat = self._preprocess_inputs_np(
            q_imu, v_nat, mask_hmd_b, drop_mask_b, drop_waist_b
        )
        if not np.any(valid_b):
            return [self.invalidZeroResult() for _ in range(bsz)]

        delta_cur = np.zeros((bsz, 9), dtype=np.float64)
        rel_out = np.zeros((bsz, 8, 3), dtype=self.dtype)
        room_out = np.zeros((bsz, 3), dtype=self.dtype)
        ctx = None

        for it in range(self.N_ITERS):
            if it == 0:
                m_imu_use = m_imu_scr
            else:
                m_imu_use = self._apply_ry_counter_rot_np(m_imu_scr, delta_cur)

            tok = self._build_features_np(
                m_imu_use, m_nat, ww_nat, vel_nat, rel_pos_nat, it, mask_hmd_b, drop_mask_b
            )
            x = self._encode_stem_np(tok)
            if should_abort is not None and should_abort():
                break

            if it == 0:
                aborted = False
                for blk, dil in zip(self._coarse_blocks, self.COARSE_DILATIONS):
                    x = self._run_block_np(x, blk, dil)
                    if should_abort is not None and should_abort():
                        aborted = True
                        break
                if aborted:
                    break
                ctx = _layer_norm_np(x, self._coarse_norm_w, self._coarse_norm_b, self.LN_EPS)
                rel_out, room_out = self._pool_and_decode_np(ctx)
            else:
                assert ctx is not None
                fuse_in = np.concatenate((x, ctx), axis=-1)
                fuse = fuse_in @ self._ref_fuse_fc_wt + self._ref_fuse_fc_b
                x = _silu_np(_layer_norm_np(fuse, self._ref_fuse_ln_w, self._ref_fuse_ln_b, self.LN_EPS))
                if should_abort is not None and should_abort():
                    break
                x = self._run_block_np(x, self._refine_block, 2)
                if should_abort is not None and should_abort():
                    break
                h_ref = _layer_norm_np(x, self._refine_norm_w, self._refine_norm_b, self.LN_EPS)
                rel_out, room_out = self._pool_and_decode_np(h_ref)

            room_rad_k = np.arctan2(room_out[:, 1].astype(np.float64), room_out[:, 0].astype(np.float64))
            delta_cur[:, 0] = ik_math.wrapRad(delta_cur[:, 0] + room_rad_k)
            rel_rad_k = np.arctan2(rel_out[:, :, 1].astype(np.float64), rel_out[:, :, 0].astype(np.float64))
            step_k = ik_math.wrapRad(rel_rad_k + room_rad_k[:, None])
            delta_cur[:, 1:] = ik_math.wrapRad(delta_cur[:, 1:] + step_k)

        return self._postprocess_batch(
            valid_b,
            delta_cur,
            rel_out.astype(np.float64),
            room_out.astype(np.float64),
            drop_mask_b,
            drop_waist_b,
        )

    def _postprocess_batch(
        self,
        valid_b: np.ndarray,
        delta_cur: np.ndarray,
        rel_out_f64: np.ndarray,
        room_out_f64: np.ndarray,
        drop_mask_b: np.ndarray,
        drop_waist_b: np.ndarray,
    ) -> list[InferenceResult]:
        """Exact ``zfirm`` shrinkage & active-mask post-processing (``AutoHeadingOriKotlinNet.kt:554-621``)."""
        bsz = delta_cur.shape[0]
        results: list[InferenceResult] = []
        rad_to_deg = self.RAD_TO_DEG
        ls_min = self.LOG_SIG_MIN
        ls_max = self.LOG_SIG_MAX

        for b in range(bsz):
            if not valid_b[b]:
                results.append(self.invalidZeroResult())
                continue
            cor_obs = delta_cur[b] * rad_to_deg
            raw_rel_ls = rel_out_f64[b, :, 2]
            raw_room_ls = float(room_out_f64[b, 2])
            if (
                not math.isfinite(raw_room_ls)
                or not bool(np.all(np.isfinite(raw_rel_ls)))
                or not bool(np.all(np.isfinite(cor_obs)))
            ):
                results.append(self.invalidZeroResult())
                continue

            rel_sig = np.exp(np.clip(raw_rel_ls, ls_min, ls_max)) * rad_to_deg
            room_sig = math.exp(min(ls_max, max(ls_min, raw_room_ls))) * rad_to_deg

            room_obs = float(ik_math.wrapDeg(float(cor_obs[0])))
            rel_shr = np.zeros(8, dtype=np.float64)
            for j in range(8):
                rel_obs = float(ik_math.wrapDeg(float(cor_obs[j + 1] - cor_obs[0])))
                sig_j = max(float(rel_sig[j]), 2.0)
                abs_rel = abs(rel_obs)
                z_j = abs_rel / sig_j
                if abs_rel > 5.0 and z_j > 1.8:
                    g = min(1.0, (abs_rel - 5.0) / 5.0) * min(1.0, (z_j - 1.8) / 1.5)
                    rel_shr[j] = rel_obs * g

            rsig_eff = max(room_sig, 2.5)
            abs_room = abs(room_obs)
            zr = abs_room / rsig_eff
            room_shr = 0.0
            if abs_room > 6.5 and zr > 1.9:
                gr = min(1.0, (abs_room - 6.5) / 6.0) * min(1.0, (zr - 1.9) / 1.5)
                room_shr = room_obs * gr

            cor_zfirm = np.empty(9, dtype=np.float64)
            cor_zfirm[0] = float(ik_math.wrapDeg(room_shr))
            for j in range(8):
                cor_zfirm[j + 1] = float(ik_math.wrapDeg(float(rel_shr[j]) + room_shr))

            active_mask = np.ones(9, dtype=bool)
            drops = drop_mask_b[b]
            if bool(np.any(drops)):
                for i in range(9):
                    if drops[i]:
                        cor_zfirm[i] = 0.0
                        active_mask[i] = False

            cor_obs_out = cor_obs.copy()
            if drop_waist_b[b]:
                cor_zfirm[1] = cor_zfirm[0]
                cor_obs_out[1] = cor_obs_out[0]
                active_mask[1] = False

            mask_zfirm = active_mask & (np.abs(cor_zfirm) > 0.25)
            results.append(
                InferenceResult(
                    corObsDeg=cor_obs_out,
                    corZfirmDeg=cor_zfirm,
                    maskZfirm=mask_zfirm,
                    relSigDeg=rel_sig,
                    roomSigDeg=room_sig,
                    activeMask=active_mask,
                )
            )
        return results

    # ------------------------------------------------------------------
    # Optional lazy PyTorch CUDA batch backend (ZERO top-level torch import)
    # ------------------------------------------------------------------

    def _get_cuda_weights(self, device_str: str) -> tuple[object, object, dict[str, object]]:
        """Lazily import ``torch``, disable TF32, and upload/cache weights on CUDA."""
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for AutoHeadingOriKotlinNet device='cuda'. "
                "Use device='cpu' for the zero-dependency NumPy backend."
            ) from exc

        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device '{device_str}' requested, but torch.cuda.is_available() is False."
            )

        # Force exact IEEE-754 FP32 matmul/cuDNN parity (no TF32 rounding)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        t_dev = torch.device(device_str)
        t_dtype = torch.float64 if self.dtype == np.dtype(np.float64) else torch.float32
        key = (str(t_dev), str(t_dtype))
        cached = self._cuda_cache.get(key)
        if cached is not None:
            return torch, t_dev, cached

        w_t = torch.from_numpy(self._w).to(device=t_dev, dtype=t_dtype)
        D = self.D_MODEL

        def unpack_blk(blk: _BlockOffsets) -> dict[str, object]:
            return {
                "t_norm_w": w_t[blk.tNormW : blk.tNormW + D],
                "t_norm_b": w_t[blk.tNormB : blk.tNormB + D],
                "t_dw_w": w_t[blk.tDwW : blk.tDwW + D * 5].view(D, 1, 5),
                "t_dw_b": w_t[blk.tDwB : blk.tDwB + D],
                "t_pw_w": w_t[blk.tPwW : blk.tPwW + D * D].view(D, D),
                "t_pw_b": w_t[blk.tPwB : blk.tPwB + D],
                "s_norm_w": w_t[blk.sNormW : blk.sNormW + D],
                "s_norm_b": w_t[blk.sNormB : blk.sNormB + D],
                "s_qkv_w": w_t[blk.sQkvW : blk.sQkvW + (3 * D) * D].view(3 * D, D),
                "s_qkv_b": w_t[blk.sQkvB : blk.sQkvB + 3 * D],
                "s_out_w": w_t[blk.sOutW : blk.sOutW + D * D].view(D, D),
                "s_out_b": w_t[blk.sOutB : blk.sOutB + D],
                "f_norm_w": w_t[blk.fNormW : blk.fNormW + D],
                "f_norm_b": w_t[blk.fNormB : blk.fNormB + D],
                "f_fc1_w": w_t[blk.fFc1W : blk.fFc1W + (2 * D) * D].view(2 * D, D),
                "f_fc1_b": w_t[blk.fFc1B : blk.fFc1B + 2 * D],
                "f_fc2_w": w_t[blk.fFc2W : blk.fFc2W + D * (2 * D)].view(D, 2 * D),
                "f_fc2_b": w_t[blk.fFc2B : blk.fFc2B + D],
            }

        room_in_dim = len(self.ROOM_IDX) * D
        params: dict[str, object] = {
            "dtype": t_dtype,
            "sensor_emb": w_t[self.OFF_SENSOR_EMB : self.OFF_SENSOR_EMB + self.N_SENSORS * D].view(1, self.N_SENSORS, D, 1),
            "proj_fc_w": w_t[self.OFF_PROJ_FC_W : self.OFF_PROJ_FC_W + D * self.IN_DIM].view(D, self.IN_DIM),
            "proj_fc_b": w_t[self.OFF_PROJ_FC_B : self.OFF_PROJ_FC_B + D],
            "proj_ln_w": w_t[self.OFF_PROJ_LN_W : self.OFF_PROJ_LN_W + D],
            "proj_ln_b": w_t[self.OFF_PROJ_LN_B : self.OFF_PROJ_LN_B + D],
            "tconv1_w": w_t[self.OFF_TCONV1_W : self.OFF_TCONV1_W + D * D * 7].view(D, D, 7),
            "tconv1_b": w_t[self.OFF_TCONV1_B : self.OFF_TCONV1_B + D],
            "tconv2_w": w_t[self.OFF_TCONV2_W : self.OFF_TCONV2_W + D * D * 5].view(D, D, 5),
            "tconv2_b": w_t[self.OFF_TCONV2_B : self.OFF_TCONV2_B + D],
            "coarse_blocks": tuple(unpack_blk(b) for b in self.COARSE_BLOCKS),
            "coarse_norm_w": w_t[self.OFF_COARSE_NORM_W : self.OFF_COARSE_NORM_W + D],
            "coarse_norm_b": w_t[self.OFF_COARSE_NORM_B : self.OFF_COARSE_NORM_B + D],
            "ref_fuse_fc_w": w_t[self.OFF_REF_FUSE_FC_W : self.OFF_REF_FUSE_FC_W + D * (2 * D)].view(D, 2 * D),
            "ref_fuse_fc_b": w_t[self.OFF_REF_FUSE_FC_B : self.OFF_REF_FUSE_FC_B + D],
            "ref_fuse_ln_w": w_t[self.OFF_REF_FUSE_LN_W : self.OFF_REF_FUSE_LN_W + D],
            "ref_fuse_ln_b": w_t[self.OFF_REF_FUSE_LN_B : self.OFF_REF_FUSE_LN_B + D],
            "refine_block": unpack_blk(self.REFINE_BLOCK),
            "refine_norm_w": w_t[self.OFF_REFINE_NORM_W : self.OFF_REFINE_NORM_W + D],
            "refine_norm_b": w_t[self.OFF_REFINE_NORM_B : self.OFF_REFINE_NORM_B + D],
            "pool_score_w": w_t[self.OFF_POOL_SCORE_W : self.OFF_POOL_SCORE_W + D],
            "pool_score_b": w_t[self.OFF_POOL_SCORE_B],
            "pool_proj_w": w_t[self.OFF_POOL_PROJ_W : self.OFF_POOL_PROJ_W + D * (2 * D)].view(D, 2 * D),
            "pool_proj_b": w_t[self.OFF_POOL_PROJ_B : self.OFF_POOL_PROJ_B + D],
            "rel_fc1_w": w_t[self.OFF_REL_FC1_W : self.OFF_REL_FC1_W + D * (2 * D)].view(D, 2 * D),
            "rel_fc1_b": w_t[self.OFF_REL_FC1_B : self.OFF_REL_FC1_B + D],
            "rel_fc2_w": w_t[self.OFF_REL_FC2_W : self.OFF_REL_FC2_W + 3 * D].view(3, D),
            "rel_fc2_b": w_t[self.OFF_REL_FC2_B : self.OFF_REL_FC2_B + 3],
            "room_fc1_w": w_t[self.OFF_ROOM_FC1_W : self.OFF_ROOM_FC1_W + (2 * D) * room_in_dim].view(2 * D, room_in_dim),
            "room_fc1_b": w_t[self.OFF_ROOM_FC1_B : self.OFF_ROOM_FC1_B + 2 * D],
            "room_fc2_w": w_t[self.OFF_ROOM_FC2_W : self.OFF_ROOM_FC2_W + 3 * (2 * D)].view(3, 2 * D),
            "room_fc2_b": w_t[self.OFF_ROOM_FC2_B : self.OFF_ROOM_FC2_B + 3],
            "room_idx": torch.tensor(self.ROOM_IDX, device=t_dev, dtype=torch.long),
        }
        self._cuda_cache[key] = params
        return torch, t_dev, params

    def _infer_batch_cuda_chunked(
        self,
        q_imu: np.ndarray,
        v_nat: np.ndarray,
        mask_hmd_b: np.ndarray,
        drop_mask_b: np.ndarray,
        drop_waist_b: np.ndarray,
        device_str: str,
        batch_size: int,
    ) -> list[InferenceResult]:
        """Run batched ``K=2`` inference on CUDA via strictly lazy PyTorch (TF32 disabled)."""
        torch, t_dev, p = self._get_cuda_weights(device_str)
        import torch.nn.functional as F

        bsz = q_imu.shape[0]
        t_dtype = p["dtype"]
        D = self.D_MODEL
        n_s = self.N_SENSORS
        n_heads = self.N_HEADS
        head_dim = self.HEAD_DIM
        ln_eps = self.LN_EPS
        scale = 1.0 / math.sqrt(float(head_dim))

        def run_block_torch(x, blk: dict, dilation: int):
            b_cur, l_cur, s_cur, d_cur = x.shape
            h = F.layer_norm(x, (d_cur,), blk["t_norm_w"], blk["t_norm_b"], ln_eps)
            # [B, L, S, D] -> [B*S, D, L]
            h_bsdl = h.permute(0, 2, 3, 1).contiguous().view(b_cur * s_cur, d_cur, l_cur)
            dw = F.silu(
                F.conv1d(
                    h_bsdl,
                    blk["t_dw_w"],
                    blk["t_dw_b"],
                    padding=2 * dilation,
                    dilation=dilation,
                    groups=d_cur,
                )
            )
            dw = dw.view(b_cur, s_cur, d_cur, l_cur).permute(0, 3, 1, 2).contiguous()
            x = x + F.linear(dw, blk["t_pw_w"], blk["t_pw_b"])

            h = F.layer_norm(x, (d_cur,), blk["s_norm_w"], blk["s_norm_b"], ln_eps)
            qkv = F.linear(h, blk["s_qkv_w"], blk["s_qkv_b"]).view(b_cur, l_cur, s_cur, 3, n_heads, head_dim)
            q = qkv[:, :, :, 0, :, :].permute(0, 1, 3, 2, 4)
            k = qkv[:, :, :, 1, :, :].permute(0, 1, 3, 2, 4)
            v = qkv[:, :, :, 2, :, :].permute(0, 1, 3, 2, 4)
            scores = torch.matmul(q, k.transpose(-1, -2)) * scale
            probs = torch.softmax(scores, dim=-1)
            att = torch.matmul(probs, v).permute(0, 1, 3, 2, 4).contiguous().view(b_cur, l_cur, s_cur, d_cur)
            x = x + F.linear(att, blk["s_out_w"], blk["s_out_b"])

            h = F.layer_norm(x, (d_cur,), blk["f_norm_w"], blk["f_norm_b"], ln_eps)
            mid = F.silu(F.linear(h, blk["f_fc1_w"], blk["f_fc1_b"]))
            x = x + F.linear(mid, blk["f_fc2_w"], blk["f_fc2_b"])
            return x

        def encode_stem_torch(tok):
            b_cur, t_cur, s_cur, _ = tok.shape
            h = F.linear(tok, p["proj_fc_w"], p["proj_fc_b"])
            h = F.silu(F.layer_norm(h, (D,), p["proj_ln_w"], p["proj_ln_b"], ln_eps))
            # [B, T, S, D] -> [B*S, D, T]
            h_bsdt = h.permute(0, 2, 3, 1).contiguous().view(b_cur * s_cur, D, t_cur)
            c1 = F.silu(F.conv1d(h_bsdt, p["tconv1_w"], p["tconv1_b"], stride=4, padding=3))
            c2 = F.silu(F.conv1d(c1, p["tconv2_w"], p["tconv2_b"], stride=2, padding=2))
            l2 = c2.shape[-1]
            c2 = c2.view(b_cur, s_cur, D, l2) + p["sensor_emb"]
            return c2.permute(0, 3, 1, 2).contiguous()

        def pool_and_decode_torch(x):
            b_cur = x.shape[0]
            scores = torch.matmul(x, p["pool_score_w"]) + p["pool_score_b"]  # [B, L, S]
            aw = torch.softmax(scores, dim=1)
            att_pool = torch.sum(aw.unsqueeze(-1) * x, dim=1)
            mean_pool = torch.mean(x, dim=1)
            pooled = F.silu(F.linear(torch.cat((att_pool, mean_pool), dim=-1), p["pool_proj_w"], p["pool_proj_b"]))

            hip_rep = pooled[:, 0:1, :].expand(b_cur, 8, D)
            rel_in = torch.cat((pooled[:, 1:9, :], hip_rep), dim=-1)
            h_rel = F.silu(F.linear(rel_in, p["rel_fc1_w"], p["rel_fc1_b"]))
            rel_out = F.linear(h_rel, p["rel_fc2_w"], p["rel_fc2_b"])

            room_in = pooled.index_select(1, p["room_idx"]).reshape(b_cur, len(self.ROOM_IDX) * D)
            room_h = F.silu(F.linear(room_in, p["room_fc1_w"], p["room_fc1_b"]))
            room_out = F.linear(room_h, p["room_fc2_w"], p["room_fc2_b"])
            return rel_out, room_out

        results: list[InferenceResult] = []
        with torch.no_grad():
            for s0 in range(0, bsz, batch_size):
                s1 = min(bsz, s0 + batch_size)
                valid_b, m_imu_scr, m_nat, ww_nat, vel_nat, rel_pos_nat = self._preprocess_inputs_np(
                    q_imu[s0:s1], v_nat[s0:s1], mask_hmd_b[s0:s1], drop_mask_b[s0:s1], drop_waist_b[s0:s1]
                )
                c_bsz = s1 - s0
                if not np.any(valid_b):
                    results.extend(self.invalidZeroResult() for _ in range(c_bsz))
                    continue

                delta_cur = np.zeros((c_bsz, 9), dtype=np.float64)
                rel_out_np = np.zeros((c_bsz, 8, 3), dtype=np.float64)
                room_out_np = np.zeros((c_bsz, 3), dtype=np.float64)
                ctx_t = None

                for it in range(self.N_ITERS):
                    m_imu_use = m_imu_scr if it == 0 else self._apply_ry_counter_rot_np(m_imu_scr, delta_cur)
                    tok_np = self._build_features_np(
                        m_imu_use, m_nat, ww_nat, vel_nat, rel_pos_nat, it, mask_hmd_b[s0:s1], drop_mask_b[s0:s1]
                    )
                    tok_t = torch.from_numpy(tok_np).to(device=t_dev, dtype=t_dtype, non_blocking=False)
                    x_t = encode_stem_torch(tok_t)

                    if it == 0:
                        for blk_t, dil in zip(p["coarse_blocks"], self.COARSE_DILATIONS):
                            x_t = run_block_torch(x_t, blk_t, dil)
                        ctx_t = F.layer_norm(x_t, (D,), p["coarse_norm_w"], p["coarse_norm_b"], ln_eps)
                        rel_t, room_t = pool_and_decode_torch(ctx_t)
                    else:
                        fuse_t = F.linear(torch.cat((x_t, ctx_t), dim=-1), p["ref_fuse_fc_w"], p["ref_fuse_fc_b"])
                        x_t = F.silu(F.layer_norm(fuse_t, (D,), p["ref_fuse_ln_w"], p["ref_fuse_ln_b"], ln_eps))
                        x_t = run_block_torch(x_t, p["refine_block"], 2)
                        h_ref_t = F.layer_norm(x_t, (D,), p["refine_norm_w"], p["refine_norm_b"], ln_eps)
                        rel_t, room_t = pool_and_decode_torch(h_ref_t)

                    rel_out_np = rel_t.detach().to(device="cpu", dtype=torch.float64).numpy()
                    room_out_np = room_t.detach().to(device="cpu", dtype=torch.float64).numpy()

                    room_rad_k = np.arctan2(room_out_np[:, 1], room_out_np[:, 0])
                    delta_cur[:, 0] = ik_math.wrapRad(delta_cur[:, 0] + room_rad_k)
                    rel_rad_k = np.arctan2(rel_out_np[:, :, 1], rel_out_np[:, :, 0])
                    step_k = ik_math.wrapRad(rel_rad_k + room_rad_k[:, None])
                    delta_cur[:, 1:] = ik_math.wrapRad(delta_cur[:, 1:] + step_k)

                results.extend(
                    self._postprocess_batch(
                        valid_b,
                        delta_cur,
                        rel_out_np,
                        room_out_np,
                        drop_mask_b[s0:s1],
                        drop_waist_b[s0:s1],
                    )
                )
        return results


__all__ = [
    "AutoHeadingOriKotlinNet",
    "InferenceResult",
    "resolve_weights_path",
]
