"""Commercial-Safe CMU-Only `AutoHeadingOriKotlinNet` Retrainer (6/7/9 Trackers).

Self-contained trainer & float32 Kotlin weight exporter with ZERO dependencies on `to_delete/`.

Commercial-safe dataset policy:
  - ZERO LAFAN1 (`CC BY-NC-ND 4.0`) frames, clips, or teacher distillation.
  - ZERO Bandai Namco (`CC BY-NC 4.0`) frames, clips, or teacher distillation.
  - Trains ONLY on:
      * CMU MoCap (`clip_sources == "cmu_mocap"`, `clip_splits == "train"`) from
        `<data-dir>/extra_mocap_25hz_kin.npz` (`val` split held out for monitoring)
      * User's own training BVHs (`clip_splits == "train"`, strictly excluding
        `reset-walk`, `readonly_play`, `subject5`) from `<data-dir>/bvh_25hz_kin.npz`
      * Optional Session 1 physical baseline (`train_q`, `train_v`) from `--phys-npz`
        (skipped cleanly when `--no-phys1` is set)

Architecture & binary output:
  - Exact `AutoHeadingOriKotlinNet` pure-Kotlin graph (658,759 float32 parameters = 2,635,036 bytes)
  - Structured 6/7/8/9-tracker dropout (`HIP -> WAIST` copy, zeroed dropped `L/R_UA` features)
  - Exports `<out-dir>/auto_heading_ori_cmu_only.pt`, `<out-dir>/auto_heading_ori_cmu_weights.bin`,
    and `<out-dir>/cmu_train_summary.json`.

Usage:
  python tools/train_auto_heading_cmu_only.py --self-test
  python tools/train_auto_heading_cmu_only.py --data-dir <DIR_WITH_CMU_AND_BVH_NPZ> --no-phys1
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation as R

TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent
DEFAULT_DATA_DIR = PROJ_ROOT / "data"
DEFAULT_OUT_DIR = TOOLS_DIR / "output"

ROLES = [
    "HIP",
    "WAIST",
    "CHEST",
    "LEFT_UPPER_LEG",
    "RIGHT_UPPER_LEG",
    "LEFT_LOWER_LEG",
    "RIGHT_LOWER_LEG",
    "LEFT_UPPER_ARM",
    "RIGHT_UPPER_ARM",
]
MIRROR_IMU = [0, 1, 2, 4, 3, 6, 5, 8, 7]
MIRROR_NAT = [0, 2, 1]
ACTIVE_6T_SLOTS = [0, 2, 3, 4, 5, 6]
ACTIVE_9T_SLOTS = [0, 1, 2, 3, 4, 5, 6, 7, 8]
EXPECTED_PARAM_COUNT = 658759


# ---------------------------------------------------------------------------
# Math & Geometry Primitives
# ---------------------------------------------------------------------------
def wrap_deg(x: np.ndarray | float) -> np.ndarray:
    return (np.asarray(x, dtype=np.float64) + 180.0) % 360.0 - 180.0


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    return R.from_quat(q.reshape(-1, 4)).as_matrix().reshape(q.shape[:-1] + (3, 3))


def quat_xyzw_to_mat_torch(q: torch.Tensor) -> torch.Tensor:
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1e-8)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    xw, yw, zw = x * w, y * w, z * w
    r0 = torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - zw), 2.0 * (xz + yw)], dim=-1)
    r1 = torch.stack([2.0 * (xy + zw), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - xw)], dim=-1)
    r2 = torch.stack([2.0 * (xz - yw), 2.0 * (yz + xw), 1.0 - 2.0 * (xx + yy)], dim=-1)
    return torch.stack([r0, r1, r2], dim=-2)


def rot_y_torch(ang_rad: torch.Tensor) -> torch.Tensor:
    c = torch.cos(ang_rad)
    s = torch.sin(ang_rad)
    z = torch.zeros_like(c)
    o = torch.ones_like(c)
    r0 = torch.stack([c, z, s], dim=-1)
    r1 = torch.stack([z, o, z], dim=-1)
    r2 = torch.stack([-s, z, c], dim=-1)
    return torch.stack([r0, r1, r2], dim=-2)


def wrap_rad_torch(x: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(x), torch.cos(x))


def build_ori_iter_features(
    m_imu_k: torch.Tensor,
    m_nat: torch.Tensor,
    p_nat: torch.Tensor,
    delta_k: torch.Tensor,
    hmd_mask_b: torch.Tensor,
    seam: torch.Tensor | None,
    iter_idx: int,
) -> torch.Tensor:
    """Build (B, T, 12, 24) aligned orientation features with HIP & HMD-travel XZ cues."""
    del delta_k  # counter-rotation is already applied to m_imu_k
    B, T = m_imu_k.shape[:2]
    dev, dt_t = m_imu_k.device, m_imu_k.dtype

    dRw_i = torch.einsum("btnij,btnkj->btnik", m_imu_k[:, 1:], m_imu_k[:, :-1])
    ww_i = torch.stack([
        dRw_i[..., 2, 1] - dRw_i[..., 1, 2],
        dRw_i[..., 0, 2] - dRw_i[..., 2, 0],
        dRw_i[..., 1, 0] - dRw_i[..., 0, 1],
    ], dim=-1) * 0.5
    ww_i = torch.cat([ww_i[:, :1], ww_i], dim=1)
    if seam is not None and seam.any():
        ww_i = torch.where(seam[:, :, None, None], torch.zeros_like(ww_i), ww_i)
    wb_i = torch.einsum("btnji,btnj->btni", m_imu_k, ww_i)
    grav_i = m_imu_k[:, :, :, 1, :]
    rot6_i = m_imu_k[..., :, :2].reshape(B, T, 9, 6)

    mn = m_nat.clone()
    if hmd_mask_b.any():
        mn[hmd_mask_b, :, 0] = 0.0
    dRw_n = torch.einsum("btnij,btnkj->btnik", mn[:, 1:], mn[:, :-1])
    ww_n = torch.stack([
        dRw_n[..., 2, 1] - dRw_n[..., 1, 2],
        dRw_n[..., 0, 2] - dRw_n[..., 2, 0],
        dRw_n[..., 1, 0] - dRw_n[..., 0, 1],
    ], dim=-1) * 0.5
    ww_n = torch.cat([ww_n[:, :1], ww_n], dim=1)
    if hmd_mask_b.any():
        ww_n[hmd_mask_b, :, 0] = 0.0
    vel_n = (p_nat[:, 1:] - p_nat[:, :-1]) * 5.0
    vel_n = torch.cat([vel_n[:, :1], vel_n], dim=1)
    if seam is not None and seam.any():
        ww_n = torch.where(seam[:, :, None, None], torch.zeros_like(ww_n), ww_n)
        vel_n = torch.where(seam[:, :, None, None], torch.zeros_like(vel_n), vel_n)
    vel_n = torch.clamp(vel_n, -4.0, 4.0)
    grav_n = mn[:, :, :, 1, :]
    rot6_n = mn[..., :, :2].reshape(B, T, 3, 6)
    rel_pos = p_nat - p_nat[:, :, 0:1, :]
    dist = torch.linalg.norm(rel_pos, dim=-1, keepdim=True)
    rel_pos = torch.where(dist > 1.15, torch.zeros_like(rel_pos), rel_pos)

    fwd_i = -m_imu_k[:, :, :, :, 2]
    hip_fwd = fwd_i[:, :, 0:1, :]
    dot_hip = fwd_i[..., 0] * hip_fwd[..., 0] + fwd_i[..., 2] * hip_fwd[..., 2]
    crs_hip = hip_fwd[..., 2] * fwd_i[..., 0] - hip_fwd[..., 0] * fwd_i[..., 2]

    hmd_fwd = -mn[:, :, 0:1, :, 2]
    dot_hmd = fwd_i[..., 0] * hmd_fwd[..., 0] + fwd_i[..., 2] * hmd_fwd[..., 2]
    crs_hmd = hmd_fwd[..., 2] * fwd_i[..., 0] - hmd_fwd[..., 0] * fwd_i[..., 2]
    v_hmd = vel_n[:, :, 0:1, :]
    dot_vel = fwd_i[..., 0] * v_hmd[..., 0] + fwd_i[..., 2] * v_hmd[..., 2]
    crs_vel = v_hmd[..., 2] * fwd_i[..., 0] - v_hmd[..., 0] * fwd_i[..., 2]
    align_i = torch.stack([dot_hip, crs_hip, dot_hmd, crs_hmd, dot_vel, crs_vel], dim=-1)

    it_f = torch.full((B, T, 9, 1), float(iter_idx) / 2.0, device=dev, dtype=dt_t)
    hmd_ok_i = (1.0 - hmd_mask_b.float()).view(B, 1, 1, 1).expand(B, T, 9, 1)
    up_diff = (m_imu_k[:, :, :, 1, 1] - m_imu_k[:, :, 0:1, 1, 1]).unsqueeze(-1)
    tok_i = torch.cat([rot6_i, ww_i, wb_i, grav_i, align_i, up_diff, it_f, hmd_ok_i], dim=-1)

    ch_fwd = fwd_i[:, :, 2:3, :]
    dot_rp = rel_pos[..., 0] * ch_fwd[..., 0] + rel_pos[..., 2] * ch_fwd[..., 2]
    crs_rp = ch_fwd[..., 2] * rel_pos[..., 0] - ch_fwd[..., 0] * rel_pos[..., 2]
    dot_nv = vel_n[..., 0] * ch_fwd[..., 0] + vel_n[..., 2] * ch_fwd[..., 2]
    crs_nv = ch_fwd[..., 2] * vel_n[..., 0] - ch_fwd[..., 0] * vel_n[..., 2]
    align_n = torch.stack([dot_rp, crs_rp, dot_nv, crs_nv], dim=-1)
    it_n = torch.full((B, T, 3, 1), float(iter_idx) / 2.0, device=dev, dtype=dt_t)
    hmd_ok_n = (1.0 - hmd_mask_b.float()).view(B, 1, 1, 1).expand(B, T, 3, 1)
    tok_n = torch.cat([rot6_n, ww_n, vel_n, grav_n, rel_pos, align_n, it_n, hmd_ok_n], dim=-1)
    return torch.cat([tok_i, tok_n], dim=2)


# ---------------------------------------------------------------------------
# Pure-Kotlin-Compatible Architecture (658,759 float32 parameters)
# ---------------------------------------------------------------------------
class KotlinSpatioTemporalBlock(nn.Module):
    """Exact layer layout mirrored by `AutoHeadingOriKotlinNet.kt`."""

    def __init__(self, d_model: int = 96, n_heads: int = 4, dilation: int = 1, dropout: float = 0.05):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dilation = dilation

        self.t_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.t_dw = nn.Conv1d(
            d_model, d_model, kernel_size=5, padding=2 * dilation, dilation=dilation, groups=d_model
        )
        self.t_pw = nn.Linear(d_model, d_model)

        self.s_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.s_qkv = nn.Linear(d_model, d_model * 3)
        self.s_out = nn.Linear(d_model, d_model)

        self.f_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.f_fc1 = nn.Linear(d_model, d_model * 2)
        self.f_fc2 = nn.Linear(d_model * 2, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, S, D = x.shape

        xt = self.t_norm(x).permute(0, 2, 3, 1).reshape(B * S, D, L)
        xt = F.silu(self.t_dw(xt)).permute(0, 2, 1)
        xt = self.drop(self.t_pw(xt)).reshape(B, S, L, D).permute(0, 2, 1, 3)
        x = x + xt

        xs = self.s_norm(x).reshape(B * L, S, D)
        qkv = self.s_qkv(xs).reshape(B * L, S, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)
        scale = 1.0 / math.sqrt(float(self.head_dim))
        att = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
        out = torch.matmul(att, v).permute(0, 2, 1, 3).reshape(B * L, S, D)
        x = x + self.drop(self.s_out(out)).reshape(B, L, S, D)

        xf = self.f_fc2(self.drop(F.silu(self.f_fc1(self.f_norm(x)))))
        return x + xf


class AutoHeadingOriKotlinNet(nn.Module):
    """Stateless 5 Hz orientation heading recovery network (658,759 float32 parameters)."""

    def __init__(self, in_dim: int = 24, d_model: int = 96, n_heads: int = 4, n_iters: int = 2, dropout: float = 0.05):
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_iters = n_iters
        self.room_idx = [0, 1, 2, 7, 8, 9, 10, 11]

        self.sensor_emb = nn.Parameter(torch.randn(1, 1, 12, d_model) * 0.02)
        self.proj_fc = nn.Linear(in_dim, d_model)
        self.proj_ln = nn.LayerNorm(d_model, eps=1e-5)

        self.tconv1 = nn.Conv1d(d_model, d_model, kernel_size=7, stride=4, padding=3)
        self.tconv2 = nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2)

        self.coarse_blocks = nn.ModuleList([
            KotlinSpatioTemporalBlock(d_model, n_heads, dilation=1, dropout=dropout),
            KotlinSpatioTemporalBlock(d_model, n_heads, dilation=2, dropout=dropout),
            KotlinSpatioTemporalBlock(d_model, n_heads, dilation=4, dropout=dropout),
        ])
        self.coarse_norm = nn.LayerNorm(d_model, eps=1e-5)

        self.ref_fuse_fc = nn.Linear(d_model * 2, d_model)
        self.ref_fuse_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.refine_block = KotlinSpatioTemporalBlock(d_model, n_heads, dilation=2, dropout=dropout)
        self.refine_norm = nn.LayerNorm(d_model, eps=1e-5)

        self.pool_score = nn.Linear(d_model, 1)
        self.pool_proj = nn.Linear(d_model * 2, d_model)

        self.rel_fc1 = nn.Linear(d_model * 2, d_model)
        self.rel_fc2 = nn.Linear(d_model, 3)

        self.room_fc1 = nn.Linear(d_model * len(self.room_idx), d_model * 2)
        self.room_fc2 = nn.Linear(d_model * 2, 3)

    def _encode_stem(self, tok: torch.Tensor) -> torch.Tensor:
        B, T, S, _ = tok.shape
        x = F.silu(self.proj_ln(self.proj_fc(tok)))
        x = x.permute(0, 2, 3, 1).reshape(B * S, self.d_model, T)
        x = F.silu(self.tconv1(x))
        x = F.silu(self.tconv2(x))
        L = x.shape[-1]
        x = x.reshape(B, S, self.d_model, L).permute(0, 3, 1, 2)
        return x + self.sensor_emb

    def _pool_and_decode(self, x: torch.Tensor):
        B = x.shape[0]
        w = F.softmax(self.pool_score(x), dim=1)
        pooled = F.silu(self.pool_proj(torch.cat([(x * w).sum(dim=1), x.mean(dim=1)], dim=-1)))
        hip_emb = pooled[:, 0:1, :].expand(-1, 8, -1)
        rel_out = self.rel_fc2(F.silu(self.rel_fc1(torch.cat([pooled[:, 1:9, :], hip_emb], dim=-1))))
        room_out = self.room_fc2(F.silu(self.room_fc1(pooled[:, self.room_idx, :].reshape(B, -1))))
        return rel_out, room_out

    def forward(
        self,
        m_imu_scr: torch.Tensor,
        m_nat: torch.Tensor,
        p_nat: torch.Tensor,
        hmd_mask_b: torch.Tensor,
        seam: torch.Tensor | None = None,
    ):
        return forward_kotlin_net(self, m_imu_scr, m_nat, p_nat, hmd_mask_b, seam=seam, imu_drop_mask=None)


def forward_kotlin_net(
    model: AutoHeadingOriKotlinNet,
    m_imu_scr: torch.Tensor,
    m_nat: torch.Tensor,
    p_nat: torch.Tensor,
    hmd_mask_b: torch.Tensor,
    seam: torch.Tensor | None = None,
    imu_drop_mask: torch.Tensor | None = None,
):
    """Run iterative forward pass with optional `imu_drop_mask (B, 9)` for 6/7-tracker support."""
    B = m_imu_scr.shape[0]
    dev, dt_t = m_imu_scr.device, m_imu_scr.dtype
    delta_cur = torch.zeros(B, 9, device=dev, dtype=torch.float32)

    has_drop = imu_drop_mask is not None and bool(imu_drop_mask.any())
    if has_drop:
        keep_f = (~imu_drop_mask).to(dt_t)[:, None, :, None]
        keep_m = (~imu_drop_mask).to(dt_t)[:, None, :, None, None]

    iter_preds = []
    ctx = None
    for k in range(model.n_iters):
        Ry_cor = rot_y_torch(delta_cur).to(dt_t)
        m_imu_k = torch.einsum("bnij,btnjk->btnik", Ry_cor, m_imu_scr)
        if has_drop:
            m_imu_k = m_imu_k * keep_m
        tok = build_ori_iter_features(m_imu_k, m_nat, p_nat, delta_cur, hmd_mask_b, seam, k)
        if has_drop:
            tok = torch.cat([tok[:, :, :9, :] * keep_f, tok[:, :, 9:, :]], dim=2)
        x = model._encode_stem(tok)
        if k == 0:
            for blk in model.coarse_blocks:
                x = blk(x)
            ctx = model.coarse_norm(x)
            rel_d, room_d = model._pool_and_decode(ctx)
        else:
            x = F.silu(model.ref_fuse_ln(model.ref_fuse_fc(torch.cat([x, ctx], dim=-1))))
            x = model.refine_norm(model.refine_block(x))
            rel_d, room_d = model._pool_and_decode(x)

        rel_rad_k = torch.atan2(rel_d[..., 1], rel_d[..., 0])
        room_rad_k = torch.atan2(room_d[..., 1], room_d[..., 0])
        tot_rel_k = torch.cat([torch.zeros(B, 1, device=dev, dtype=rel_rad_k.dtype), rel_rad_k], dim=1)
        step_k = wrap_rad_torch(tot_rel_k + room_rad_k[:, None])
        delta_next = wrap_rad_torch(delta_cur + step_k.detach())

        iter_preds.append({
            "rel_d": rel_d,
            "room_d": room_d,
            "delta_in": delta_cur,
            "delta_out": wrap_rad_torch(delta_cur + step_k),
            "rel_sig_deg": torch.rad2deg(
                torch.exp(torch.clamp(rel_d[..., 2], math.log(math.radians(0.5)), math.log(math.radians(120.0))))
            ),
            "room_sig_deg": torch.rad2deg(
                torch.exp(torch.clamp(room_d[..., 2], math.log(math.radians(0.5)), math.log(math.radians(120.0))))
            ),
        })
        delta_cur = delta_next
    return iter_preds


def circular_nll_loss_masked(pred_out: torch.Tensor, tgt_rad: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    cs = pred_out[..., :2]
    norm = torch.linalg.norm(cs, dim=-1, keepdim=True).clamp(min=1e-6)
    cs_u = cs / norm
    pred_ang = torch.atan2(cs_u[..., 1], cs_u[..., 0])
    diff = torch.atan2(torch.sin(pred_ang - tgt_rad), torch.cos(pred_ang - tgt_rad))
    log_sig = torch.clamp(pred_out[..., 2], min=math.log(math.radians(0.5)), max=math.log(math.radians(120.0)))
    sig2 = torch.exp(2.0 * log_sig)
    nll = 0.5 * (diff * diff) / sig2 + log_sig
    cos_l = 1.0 - torch.cos(diff)
    ang_l = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=math.radians(5.0), reduction="none")
    reg = 0.05 * (norm.squeeze(-1) - 1.0) ** 2
    per_elem = 3.5 * cos_l + 2.0 * ang_l + 0.35 * nll + reg
    if mask is not None:
        m = mask.to(per_elem.dtype)
        return (per_elem * m).sum() / m.sum().clamp(min=1.0)
    return per_elem.mean()


# ---------------------------------------------------------------------------
# Commercial-Safe & Zero-Leakage 5 Hz Corpus (ZERO LAFAN1, ZERO Bandai)
# ---------------------------------------------------------------------------
def load_5hz_view(npz_path: Path, splits: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Load 5 Hz orientation-only stride (::5) from a 25 Hz *_25hz_kin.npz archive."""
    with np.load(npz_path, allow_pickle=False) as z:
        starts = z["clip_starts"]
        ends = z["clip_ends"]
        clip_splits = z["clip_splits"]
        clip_names = z["clip_names"]
        q_all = z["q"]
        v_all = z["v"]

        qs, vs = [], []
        new_starts, new_ends, kept_names = [], [], []
        cur = 0
        for i in range(len(starts)):
            sp = str(clip_splits[i])
            if splits is not None and sp not in splits:
                continue
            s, e = int(starts[i]), int(ends[i])
            qi = q_all[s:e:5].astype(np.float32)
            vi = v_all[s:e:5].astype(np.float32)
            if len(qi) == 0:
                continue
            qs.append(qi)
            vs.append(vi)
            new_starts.append(cur)
            new_ends.append(cur + len(qi))
            kept_names.append(str(clip_names[i]))
            cur += len(qi)

    return {
        "q": np.concatenate(qs, axis=0) if qs else np.zeros((0, 9, 4), dtype=np.float32),
        "v": np.concatenate(vs, axis=0) if vs else np.zeros((0, 3, 7), dtype=np.float32),
        "clip_starts": np.array(new_starts, dtype=np.int64),
        "clip_ends": np.array(new_ends, dtype=np.int64),
        "clip_names": np.array(kept_names),
    }


class CommercialSafeCorpus5Hz:
    """Strictly commercial-safe + user-owned 5 Hz corpus:
      - CMU MoCap (`cmu_mocap` train/val) from `extra_mocap_25hz_kin.npz`
      - User training BVHs (`train` split) from `bvh_25hz_kin.npz`
      - Optional Session 1 physical baseline (`train_q`, `train_v`)
    """

    def __init__(self, data_dir: Path, phys_npz: Path | None = None):
        ex_path = data_dir / "extra_mocap_25hz_kin.npz"
        bvh_path = data_dir / "bvh_25hz_kin.npz"
        if not ex_path.exists() or not bvh_path.exists():
            raise FileNotFoundError(
                f"Training dataset NPZ files not found in {data_dir}.\n"
                f"Expected:\n  - {ex_path}\n  - {bvh_path}\n"
                "Pass --data-dir <PATH> pointing to prepared 25 Hz CMU+BVH caches, or run --self-test."
            )

        with np.load(ex_path, allow_pickle=False) as z:
            all_splits = z["clip_splits"]
            all_sources = z["clip_sources"]
            all_names = z["clip_names"]
            all_subjects = z["clip_subjects"]
            all_starts = z["clip_starts"]
            all_ends = z["clip_ends"]
            q_src = z["q"]
            v_src = z["v"]

            def _extract_cmu(split_name: str) -> dict[str, Any]:
                keep = np.where((all_splits == split_name) & (all_sources == "cmu_mocap"))[0]
                assert len(keep) > 0, f"No CMU clips found for split={split_name}"
                for cid in keep:
                    nm = str(all_names[cid])
                    sb = str(all_subjects[cid])
                    assert str(all_sources[cid]) == "cmu_mocap"
                    assert sb.startswith("cmu_"), f"Non-CMU subject tag: {sb}"
                    assert "/" in nm and nm.split("/")[0].isdigit(), f"Suspicious CMU clip name: {nm}"
                    nm_l = nm.lower()
                    assert "bandai" not in nm_l and "lafan" not in nm_l and "dataset-" not in nm_l
                    assert "reset-walk" not in nm_l and "readonly" not in nm_l and "subject" not in nm_l
                qs, vs, cs, ce = [], [], [], []
                cur = 0
                for cid in keep:
                    s0, e0 = int(all_starts[cid]), int(all_ends[cid])
                    qi = q_src[s0:e0:5].astype(np.float32)
                    vi = v_src[s0:e0:5].astype(np.float32)
                    qs.append(qi)
                    vs.append(vi)
                    cs.append(cur)
                    ce.append(cur + len(qi))
                    cur += len(qi)
                return {
                    "q": np.concatenate(qs, axis=0),
                    "v": np.concatenate(vs, axis=0),
                    "clip_starts": np.array(cs, dtype=np.int64),
                    "clip_ends": np.array(ce, dtype=np.int64),
                    "clip_names": all_names[keep].copy(),
                }

            self.cmu_train = _extract_cmu("train")
            self.cmu_val = _extract_cmu("val")
            del q_src, v_src
        gc.collect()

        lens_tr = self.cmu_train["clip_ends"] - self.cmu_train["clip_starts"]
        self.cmu_all_w = np.maximum(lens_tr, 10).astype(np.float64)
        self.cmu_all_w /= self.cmu_all_w.sum()

        self.cmu_long_ids = np.where(lens_tr >= 50)[0]
        w_long = lens_tr[self.cmu_long_ids].astype(np.float64)
        self.cmu_long_w = w_long / w_long.sum()

        lens_val = self.cmu_val["clip_ends"] - self.cmu_val["clip_starts"]
        self.cmu_val_long_ids = np.where(lens_val >= 50)[0]

        bvh_d = load_5hz_view(bvh_path, splits=("train",))
        for nm in bvh_d["clip_names"]:
            nm_l = str(nm).lower()
            assert "reset-walk" not in nm_l and "readonly_play" not in nm_l and "subject5" not in nm_l
        b_lens = bvh_d["clip_ends"] - bvh_d["clip_starts"]
        b_w = np.maximum(b_lens, 20).astype(np.float64)
        bvh_d["clip_w"] = b_w / b_w.sum()
        self.bvh_train = bvh_d

        self.include_phys1 = False
        self.phys_q = np.zeros((0, 9, 4), dtype=np.float32)
        self.phys_v = np.zeros((0, 3, 7), dtype=np.float32)
        if phys_npz is not None and phys_npz.exists():
            with np.load(phys_npz, allow_pickle=False) as zp:
                self.phys_q = np.asarray(zp["train_q"], dtype=np.float32)
                self.phys_v = np.asarray(zp["train_v"], dtype=np.float32)
            self.include_phys1 = len(self.phys_q) > 0

        self.provenance: dict[str, Any] = {
            "lafan1_frames": 0,
            "bandai_frames": 0,
            "heldout_frames": 0,
            "teacher_distillation": False,
            "cmu_train_clips": int(len(lens_tr)),
            "cmu_train_frames_5hz": int(len(self.cmu_train["q"])),
            "cmu_train_hours": round(len(self.cmu_train["q"]) * 0.2 / 3600.0, 3),
            "cmu_val_clips": int(len(lens_val)),
            "bvh_train_clips": [str(x) for x in bvh_d["clip_names"]],
            "bvh_train_frames_5hz": int(len(bvh_d["q"])),
            "phys1_frames_5hz": int(len(self.phys_q)),
        }
        print(
            f"[CommercialSafeCorpus5Hz] CMU_train={len(lens_tr)} clips ({len(self.cmu_train['q'])}f, "
            f"{len(self.cmu_train['q'])*0.2/3600:.2f}h) | CMU_val={len(lens_val)} clips | "
            f"BVH={self.provenance['bvh_train_clips']} ({len(bvh_d['q'])}f) | "
            f"Phys1={len(self.phys_q)}f | ZERO LAFAN1, ZERO Bandai"
        )

    def _slice_continuous(self, q_arr: np.ndarray, v_arr: np.ndarray, s0: int, e0: int, total_len: int, rng=None):
        L = e0 - s0
        seam = np.zeros(total_len, dtype=bool)
        if L >= total_len:
            st = int(rng.integers(s0, e0 - total_len + 1)) if rng is not None else int(np.random.randint(s0, e0 - total_len + 1))
            return q_arr[st:st + total_len].copy(), v_arr[st:st + total_len].copy(), seam
        idx = np.arange(total_len) % max(1, 2 * L - 2)
        idx = np.where(idx < L, idx, 2 * L - 2 - idx)
        seam[1:] = np.abs(np.diff(idx)) > 1
        return q_arr[s0 + idx].copy(), v_arr[s0 + idx].copy(), seam

    def _sample_stitched_cmu(self, total_len: int):
        d = self.cmu_train
        q_out = np.empty((total_len, 9, 4), dtype=np.float32)
        v_out = np.empty((total_len, 3, 7), dtype=np.float32)
        seam = np.zeros(total_len, dtype=bool)
        cur = 0
        while cur < total_len:
            cid = int(np.random.choice(len(d["clip_starts"]), p=self.cmu_all_w))
            s0, e0 = int(d["clip_starts"][cid]), int(d["clip_ends"][cid])
            L = e0 - s0
            if L < 5:
                continue
            need = total_len - cur
            st = np.random.randint(s0, e0 - need + 1) if L > need else s0
            take = min(L, need)
            q_out[cur:cur + take] = d["q"][st:st + take]
            v_out[cur:cur + take] = d["v"][st:st + take]
            if cur > 0:
                seam[max(0, cur - 1):min(total_len, cur + 2)] = True
            cur += take
        return q_out, v_out, seam

    def sample_batch(self, batch_size: int, win_len: int):
        qs = np.empty((batch_size, win_len, 9, 4), dtype=np.float32)
        vs = np.empty((batch_size, win_len, 3, 7), dtype=np.float32)
        seams = np.zeros((batch_size, win_len), dtype=bool)
        is_static = np.zeros(batch_size, dtype=bool)
        is_synthetic = np.ones(batch_size, dtype=bool)

        if self.include_phys1:
            domains = ["cmu_long", "cmu_stitch", "bvh", "phys1"]
            probs = [0.45, 0.18, 0.29, 0.08]
        else:
            domains = ["cmu_long", "cmu_stitch", "bvh"]
            probs = [0.49, 0.20, 0.31]

        for b in range(batch_size):
            dom = str(np.random.choice(domains, p=probs))
            if dom == "cmu_long":
                cid = int(np.random.choice(self.cmu_long_ids, p=self.cmu_long_w))
                s0, e0 = int(self.cmu_train["clip_starts"][cid]), int(self.cmu_train["clip_ends"][cid])
                q_b, v_b, sm_b = self._slice_continuous(self.cmu_train["q"], self.cmu_train["v"], s0, e0, win_len)
            elif dom == "cmu_stitch":
                q_b, v_b, sm_b = self._sample_stitched_cmu(win_len)
            elif dom == "bvh":
                cid = int(np.random.choice(len(self.bvh_train["clip_starts"]), p=self.bvh_train["clip_w"]))
                s0, e0 = int(self.bvh_train["clip_starts"][cid]), int(self.bvh_train["clip_ends"][cid])
                q_b, v_b, sm_b = self._slice_continuous(self.bvh_train["q"], self.bvh_train["v"], s0, e0, win_len)
            else:
                q_b, v_b, sm_b = self._slice_continuous(self.phys_q, self.phys_v, 0, len(self.phys_q), win_len)
                is_synthetic[b] = False

            if np.random.rand() < 0.05:
                c0 = np.random.randint(0, win_len)
                q_b[:] = q_b[c0:c0 + 1]
                v_b[:] = v_b[c0:c0 + 1]
                sm_b[:] = False
                is_static[b] = True

            qs[b], vs[b], seams[b] = q_b, v_b, sm_b
        return qs, vs, seams, is_static, is_synthetic

    def sample_val_batches(self, n_batches: int = 8, batch_size: int = 16, win_len: int = 300, seed: int = 9911):
        rng = np.random.default_rng(seed)
        batches = []
        for _ in range(n_batches):
            qs = np.empty((batch_size, win_len, 9, 4), dtype=np.float32)
            vs = np.empty((batch_size, win_len, 3, 7), dtype=np.float32)
            seams = np.zeros((batch_size, win_len), dtype=bool)
            for b in range(batch_size):
                cid = int(rng.choice(self.cmu_val_long_ids))
                s0, e0 = int(self.cmu_val["clip_starts"][cid]), int(self.cmu_val["clip_ends"][cid])
                qs[b], vs[b], seams[b] = self._slice_continuous(
                    self.cmu_val["q"], self.cmu_val["v"], s0, e0, win_len, rng=rng
                )
            batches.append((qs, vs, seams))
        return batches


# ---------------------------------------------------------------------------
# Augmentations & Training Loop
# ---------------------------------------------------------------------------
def _sample_scramble_rad(B: int, dev: torch.device) -> torch.Tensor:
    out = np.zeros((B, 9), dtype=np.float32)
    for b in range(B):
        u = np.random.rand()
        if u < 0.14:
            pass
        elif u < 0.26:
            out[b] = np.random.uniform(-180.0, 180.0)
        elif u < 0.42:
            out[b] = np.random.uniform(-6.0, 6.0, size=9)
        elif u < 0.62:
            out[b] = np.random.uniform(-20.0, 20.0, size=9)
        elif u < 0.80:
            out[b] = np.random.uniform(-45.0, 45.0, size=9)
        else:
            out[b] = np.random.uniform(-180.0, 180.0, size=9)
            if np.random.rand() < 0.35:
                keep = np.random.choice(9, size=np.random.randint(2, 5), replace=False)
                mask = np.zeros(9, dtype=bool)
                mask[keep] = True
                out[b, ~mask] = np.random.uniform(-2.0, 2.0, size=np.sum(~mask))
    return torch.from_numpy(np.deg2rad(out)).to(dev)


def _apply_mirror_torch(m_imu: torch.Tensor, m_nat: torch.Tensor, p_nat: torch.Tensor):
    B = m_imu.shape[0]
    flip_mask = torch.rand(B, device=m_imu.device) < 0.5
    if not flip_mask.any():
        return m_imu, m_nat, p_nat
    D = torch.diag(torch.tensor([-1.0, 1.0, 1.0], device=m_imu.device, dtype=m_imu.dtype))
    mi = m_imu.clone()
    mn = m_nat.clone()
    pn = p_nat.clone()
    mi[flip_mask] = torch.einsum("ij,btnjk,kl->btnil", D, mi[flip_mask], D)[:, :, MIRROR_IMU]
    mn[flip_mask] = torch.einsum("ij,btnjk,kl->btnil", D, mn[flip_mask], D)[:, :, MIRROR_NAT]
    pn_f = pn[flip_mask][:, :, MIRROR_NAT]
    pn_f[..., 0] = -pn_f[..., 0]
    pn[flip_mask] = pn_f
    return mi, mn, pn


def _apply_mount_tilt_jitter(m_imu: torch.Tensor, apply_mask: torch.Tensor, std_deg: float = 1.1) -> torch.Tensor:
    if not apply_mask.any():
        return m_imu
    B, _, N = m_imu.shape[:3]
    dev = m_imu.device
    ang = torch.clamp(torch.randn((B, N, 2), device=dev) * math.radians(std_deg), -math.radians(6.0), math.radians(6.0))
    ang = ang * apply_mask[:, None, None].to(ang.dtype)
    rv = torch.zeros((B, N, 3), device=dev, dtype=torch.float32)
    rv[:, :, 0] = ang[:, :, 0]
    rv[:, :, 2] = ang[:, :, 1]
    theta = torch.linalg.norm(rv, dim=-1, keepdim=True).clamp(min=1e-8)
    k = rv / theta
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    z = torch.zeros_like(kx)
    K = torch.stack([
        torch.stack([z, -kz, ky], dim=-1),
        torch.stack([kz, z, -kx], dim=-1),
        torch.stack([-ky, kx, z], dim=-1),
    ], dim=-2)
    I3 = torch.eye(3, device=dev).view(1, 1, 3, 3)
    E = I3 + torch.sin(theta).unsqueeze(-1) * K + (1.0 - torch.cos(theta)).unsqueeze(-1) * (K @ K)
    return torch.einsum("btnij,bnjk->btnik", m_imu, E)


def _sample_tracker_dropout(B: int, dev: torch.device) -> tuple[np.ndarray, torch.Tensor]:
    """Structured 6/7/8/9-tracker dropout (40% 9t, 30% 6t, 15% 7t, 10% 8t, 5% single-arm)."""
    drop_waist = np.zeros(B, dtype=bool)
    drop_arms = torch.zeros((B, 9), dtype=torch.bool, device=dev)
    for b in range(B):
        u = np.random.rand()
        if u < 0.40:
            pass
        elif u < 0.70:
            drop_waist[b] = True
            drop_arms[b, 7] = True
            drop_arms[b, 8] = True
        elif u < 0.85:
            drop_arms[b, 7] = True
            drop_arms[b, 8] = True
        elif u < 0.95:
            drop_waist[b] = True
        else:
            if np.random.rand() < 0.5:
                drop_waist[b] = True
            drop_arms[b, 7 if np.random.rand() < 0.5 else 8] = True
    return drop_waist, drop_arms


def export_cmu_weights(model: AutoHeadingOriKotlinNet, weights_bin: Path) -> dict[str, Any]:
    """Serialize float32 tensors in exact Kotlin load order (`658,759` floats = `2,635,036` B)."""
    model_cpu = model.cpu().eval()
    sd = model_cpu.state_dict()
    tensors = [np.ascontiguousarray(sd[k].detach().numpy(), dtype="<f4").ravel() for k in sd.keys()]
    flat = np.concatenate(tensors, axis=0)
    assert flat.size == EXPECTED_PARAM_COUNT, f"Expected {EXPECTED_PARAM_COUNT} floats, got {flat.size}"
    weights_bin.parent.mkdir(parents=True, exist_ok=True)
    weights_bin.write_bytes(flat.tobytes())
    return {"weights_bin": str(weights_bin), "total_floats": int(flat.size), "total_bytes": int(flat.nbytes)}


def train_cmu_only(
    data_dir: Path,
    out_dir: Path,
    phys_npz: Path | None = None,
    steps: int = 6000,
    batch_size: int = 16,
    force_retrain: bool = False,
) -> dict[str, Any]:
    """Train 100% CMU-safe AutoHeadingOriKotlinNet and write `.pt` + `.bin` outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_pt = out_dir / "auto_heading_ori_cmu_only.pt"
    weights_bin = out_dir / "auto_heading_ori_cmu_weights.bin"
    summary_json = out_dir / "cmu_train_summary.json"

    if ckpt_pt.exists() and not force_retrain:
        model = AutoHeadingOriKotlinNet().cpu().eval()
        model.load_state_dict(torch.load(ckpt_pt, map_location="cpu", weights_only=True))
        exp = export_cmu_weights(model, weights_bin)
        return {"cached": True, "ckpt_pt": str(ckpt_pt), **exp}

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    np.random.seed(20261124)
    torch.manual_seed(20261124)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(20261124)

    corpus = CommercialSafeCorpus5Hz(data_dir=data_dir, phys_npz=phys_npz)
    val_batches = corpus.sample_val_batches(n_batches=8, batch_size=16, win_len=300, seed=9911)

    model = AutoHeadingOriKotlinNet(in_dim=24, d_model=96, n_heads=4, n_iters=2, dropout=0.05).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == EXPECTED_PARAM_COUNT, f"Expected {EXPECTED_PARAM_COUNT} params, got {n_params}"

    ema_sd = copy.deepcopy(model.state_dict())
    ema_decay = 0.995
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    warmup = min(200, max(10, steps // 10))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return max(0.05, float(step_idx + 1) / float(warmup))
        progress = float(step_idx - warmup) / float(max(1, steps - warmup))
        return 0.025 + 0.975 * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    @torch.no_grad()
    def _eval_val() -> dict[str, float]:
        was_tr = model.training
        orig_sd = copy.deepcopy(model.state_dict())
        model.load_state_dict(ema_sd)
        model.eval()
        rng_v = np.random.default_rng(777)
        val_losses, err_9t, err_6t = [], [], []
        for q_np, v_np, sm_np in val_batches:
            q_v = torch.from_numpy(q_np).to(dev)
            v_v = torch.from_numpy(v_np).to(dev)
            sm_v = torch.from_numpy(sm_np).to(dev)
            Bv = len(q_np)
            m_imu = quat_xyzw_to_mat_torch(q_v)
            m_nat = quat_xyzw_to_mat_torch(v_v[..., 3:7])
            p_nat = v_v[..., :3] - v_v[:, 0:1, 0:1, :3]
            inj = torch.from_numpy(np.deg2rad(rng_v.uniform(-90.0, 90.0, size=(Bv, 9)).astype(np.float32))).to(dev)
            hmask = torch.zeros(Bv, dtype=torch.bool, device=dev)

            m_scr = torch.einsum("bnij,btnjk->btnik", rot_y_torch(inj), m_imu)
            preds = forward_kotlin_net(model, m_scr, m_nat, p_nat, hmask, seam=sm_v)
            tc = wrap_rad_torch(-inj)
            rem = wrap_rad_torch(tc - preds[-1]["delta_in"])
            lv = circular_nll_loss_masked(preds[-1]["rel_d"], wrap_rad_torch(rem[:, 1:] - rem[:, 0:1])) + circular_nll_loss_masked(
                preds[-1]["room_d"], rem[:, 0]
            )
            val_losses.append(float(lv.item()))
            err_9t.append(float(torch.rad2deg(torch.abs(wrap_rad_torch(preds[-1]["delta_out"] - tc))).mean().item()))

            inj6 = inj.clone()
            inj6[:, 1] = inj6[:, 0]
            m_imu6 = m_imu.clone()
            m_imu6[:, :, 1] = m_imu6[:, :, 0]
            m_scr6 = torch.einsum("bnij,btnjk->btnik", rot_y_torch(inj6), m_imu6)
            drop6 = torch.zeros((Bv, 9), dtype=torch.bool, device=dev)
            drop6[:, 7] = True
            drop6[:, 8] = True
            preds6 = forward_kotlin_net(model, m_scr6, m_nat, p_nat, hmask, seam=sm_v, imu_drop_mask=drop6)
            tc6 = wrap_rad_torch(-inj6)
            e6 = torch.rad2deg(torch.abs(wrap_rad_torch(preds6[-1]["delta_out"][:, ACTIVE_6T_SLOTS] - tc6[:, ACTIVE_6T_SLOTS]))).mean().item()
            err_6t.append(float(e6))

        model.load_state_dict(orig_sd)
        if was_tr:
            model.train()
        return {
            "val_loss": round(float(np.mean(val_losses)), 4),
            "val_9t_mae": round(float(np.mean(err_9t)), 2),
            "val_6t_mae": round(float(np.mean(err_6t)), 2),
        }

    t0 = time.perf_counter()
    loss_ema = 0.0
    win_choices = [100, 150, 225, 300, 450, 599]
    win_probs = [0.12, 0.14, 0.14, 0.20, 0.15, 0.25]
    best_val_loss = float("inf")
    best_ema_sd = None
    best_step = 0
    val_hist = []

    model.train()
    for step in range(1, steps + 1):
        win_len = int(np.random.choice(win_choices, p=win_probs))
        qs, vs, seams, is_static, is_synth = corpus.sample_batch(batch_size=batch_size, win_len=win_len)
        q_b = torch.from_numpy(qs).to(dev, non_blocking=True)
        v_b = torch.from_numpy(vs).to(dev, non_blocking=True)
        seam_b = torch.from_numpy(seams).to(dev, non_blocking=True)
        synth_b = torch.from_numpy(is_synth).to(dev)
        stat_b = torch.from_numpy(is_static).to(dev)

        m_imu = quat_xyzw_to_mat_torch(q_b)
        m_nat = quat_xyzw_to_mat_torch(v_b[..., 3:7])
        p_nat = v_b[..., :3] - v_b[:, 0:1, 0:1, :3]
        m_imu, m_nat, p_nat = _apply_mirror_torch(m_imu, m_nat, p_nat)

        room_aug = torch.empty(batch_size, device=dev).uniform_(-math.pi, math.pi)
        Ry_aug = rot_y_torch(room_aug)
        m_imu = torch.einsum("bij,btnjk->btnik", Ry_aug, m_imu)
        m_nat = torch.einsum("bij,btnjk->btnik", Ry_aug, m_nat)
        p_nat = torch.einsum("bij,btnj->btni", Ry_aug, p_nat)

        tilt_mask = synth_b & (~stat_b) & (torch.rand(batch_size, device=dev) < 0.45)
        m_imu = _apply_mount_tilt_jitter(m_imu, tilt_mask, std_deg=1.1)

        ctrl_off = torch.rand(batch_size, device=dev) < 0.12
        if ctrl_off.any():
            I3 = torch.eye(3, device=dev, dtype=m_nat.dtype).view(1, 1, 3, 3)
            m_nat = m_nat.clone()
            p_nat = p_nat.clone()
            m_nat[ctrl_off, :, 1:] = I3
            p_nat[ctrl_off, :, 1:] = p_nat[ctrl_off, :, 0:1]

        vel_h_xz = (p_nat[:, 1:, 0, [0, 2]] - p_nat[:, :-1, 0, [0, 2]]) * 5.0
        v_hmd_xz_rms = torch.sqrt(torch.mean(torch.sum(vel_h_xz * vel_h_xz, dim=-1), dim=-1).clamp(min=1e-8))
        neck_look = (~stat_b) & (~ctrl_off) & (v_hmd_xz_rms >= 0.38) & (torch.rand(batch_size, device=dev) < 0.15)
        if neck_look.any():
            max_nl = math.radians(115.0)
            neck_ang = torch.empty(batch_size, device=dev).uniform_(-max_nl, max_nl) * neck_look.to(torch.float32)
            Ry_neck = rot_y_torch(neck_ang).to(m_nat.dtype)
            m_nat = m_nat.clone()
            m_nat[:, :, 0] = torch.einsum("bij,btjk->btik", Ry_neck, m_nat[:, :, 0])

        drop_waist_np, drop_arms_b = _sample_tracker_dropout(batch_size, dev)
        inj_rad = _sample_scramble_rad(batch_size, dev)
        for b in range(batch_size):
            if drop_waist_np[b]:
                m_imu[b, :, 1] = m_imu[b, :, 0]
                inj_rad[b, 1] = inj_rad[b, 0]

        Ry_inj = rot_y_torch(inj_rad)
        m_imu_scr = torch.einsum("bnij,btnjk->btnik", Ry_inj, m_imu)
        true_cor = wrap_rad_torch(-inj_rad)
        hmd_mask_b = torch.rand(batch_size, device=dev) < 0.08
        rel_loss_mask = ~drop_arms_b[:, 1:]

        opt.zero_grad(set_to_none=True)
        preds = forward_kotlin_net(model, m_imu_scr, m_nat, p_nat, hmd_mask_b, seam=seam_b, imu_drop_mask=drop_arms_b)
        loss = torch.tensor(0.0, device=dev)
        for k, pr in enumerate(preds):
            w_k = 0.45 if k == 0 else 1.0
            rem = wrap_rad_torch(true_cor - pr["delta_in"])
            l_rel = circular_nll_loss_masked(pr["rel_d"], wrap_rad_torch(rem[:, 1:] - rem[:, 0:1]), mask=rel_loss_mask)
            l_rm = circular_nll_loss_masked(pr["room_d"], rem[:, 0], mask=None)
            loss = loss + w_k * (l_rel + l_rm)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        with torch.no_grad():
            for k_sd, v_sd in model.state_dict().items():
                ema_sd[k_sd].mul_(ema_decay).add_(v_sd, alpha=1.0 - ema_decay)

        loss_ema = float(loss.item()) if step == 1 else (0.95 * loss_ema + 0.05 * float(loss.item()))
        if step % 500 == 0 or step == steps:
            vm = _eval_val()
            val_hist.append({"step": step, **vm, "loss_ema": round(loss_ema, 4)})
            if vm["val_loss"] < best_val_loss:
                best_val_loss = vm["val_loss"]
                best_ema_sd = copy.deepcopy(ema_sd)
                best_step = step
            print(
                f"  step {step:4d}/{steps} | tr_ema={loss_ema:.4f} | val_loss={vm['val_loss']:.4f} "
                f"(9t={vm['val_9t_mae']:.2f}d, 6t={vm['val_6t_mae']:.2f}d) | {time.perf_counter()-t0:.1f}s"
            )

    model.load_state_dict(best_ema_sd if best_ema_sd is not None else ema_sd)
    model = model.cpu().eval()
    torch.save(model.state_dict(), ckpt_pt)
    exp = export_cmu_weights(model, weights_bin)

    summary = {
        "cached": False,
        "steps": steps,
        "batch_size": batch_size,
        "best_ema_step": best_step,
        "best_val_loss": round(best_val_loss, 4),
        "val_history": val_hist,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "provenance": corpus.provenance,
        "ckpt_pt": str(ckpt_pt),
        **exp,
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {ckpt_pt.name} + {weights_bin.name} ({exp['total_bytes']:,d} B)")
    return summary


def run_self_test() -> None:
    """Verify exact parameter count (`658,759`), 6t/9t forward passes, and CPU 1T latency without datasets."""
    model = AutoHeadingOriKotlinNet(in_dim=24, d_model=96, n_heads=4, n_iters=2, dropout=0.05).cpu().eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == EXPECTED_PARAM_COUNT, f"Param mismatch: {n_params} != {EXPECTED_PARAM_COUNT}"

    m_imu = torch.eye(3).view(1, 1, 1, 3, 3).repeat(1, 599, 9, 1, 1)
    m_nat = torch.eye(3).view(1, 1, 1, 3, 3).repeat(1, 599, 3, 1, 1)
    p_nat = torch.zeros(1, 599, 3, 3)
    hmask = torch.zeros(1, dtype=torch.bool)
    drop6 = torch.zeros((1, 9), dtype=torch.bool)
    drop6[0, 7] = True
    drop6[0, 8] = True

    torch.set_num_threads(1)
    with torch.no_grad():
        p9 = forward_kotlin_net(model, m_imu, m_nat, p_nat, hmask)
        p6 = forward_kotlin_net(model, m_imu, m_nat, p_nat, hmask, imu_drop_mask=drop6)
        assert len(p9) == 2 and p9[-1]["delta_out"].shape == (1, 9)
        assert len(p6) == 2 and p6[-1]["delta_out"].shape == (1, 9)
        t0 = time.perf_counter()
        _ = forward_kotlin_net(model, m_imu, m_nat, p_nat, hmask)
        ms_1t = (time.perf_counter() - t0) * 1000.0

    print(
        f"[SELF-TEST PASS] AutoHeadingOriKotlinNet params={n_params:,d} ({n_params*4:,d} B) "
        f"| 9t/6t shapes OK | T=599 1-thread CPU={ms_1t:.2f} ms"
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Commercial-safe CMU-only AutoHeadingOriKotlinNet trainer (zero to_delete imports)."
    )
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Directory containing extra_mocap_25hz_kin.npz and bvh_25hz_kin.npz (default: {DEFAULT_DATA_DIR}).",
    )
    ap.add_argument(
        "--phys-npz",
        type=Path,
        default=None,
        help="Optional path to physical_windows.npz (for Session 1 train_q/train_v); omitted when --no-phys1.",
    )
    ap.add_argument("--no-phys1", action="store_true", help="Train strictly on CMU MoCap + train BVHs.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help=f"Output folder (default: {DEFAULT_OUT_DIR}).")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--force-retrain", action="store_true")
    ap.add_argument("--self-test", action="store_true", help="Run architecture/6t/9t/latency dry check without datasets.")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    phys = None if args.no_phys1 else args.phys_npz
    summary = train_cmu_only(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        phys_npz=phys,
        steps=args.steps,
        batch_size=args.batch_size,
        force_retrain=args.force_retrain,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
