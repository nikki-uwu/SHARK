"""1-to-1 Python mirror of dev.slimevr.tracking.processor.ik.AutoHeadingOriKotlinNet."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import hashlib, math, os, zipfile
from pathlib import Path
from typing import BinaryIO, Callable, Sequence
from numba import njit
import numpy as np

_JAR_MEMBER = "ik/auto_heading_ori_weights.bin"
_REL_RES, _REL_JAR = (Path("SlimeVR-Server/server/core/src/main/resources") / _JAR_MEMBER, Path("server/core/src/main/resources") / _JAR_MEMBER), (Path("dist/slimevr.jar"), Path("SlimeVR-Server/dist/slimevr.jar"))
_RES_ALIAS = {"cor_obs_deg": "corObsDeg", "cor_zfirm_deg": "corZfirmDeg", "mask_zfirm": "maskZfirm", "rel_sig_deg": "relSigDeg", "room_sig_deg": "roomSigDeg", "active_mask": "activeMask"}
@dataclass(slots=True)
class InferenceResult:
    corObsDeg: np.ndarray; corZfirmDeg: np.ndarray; maskZfirm: np.ndarray; relSigDeg: np.ndarray; roomSigDeg: float; activeMask: np.ndarray
    def __getattr__(self, name: str):
        if name in _RES_ALIAS: return getattr(self, _RES_ALIAS[name])
        raise AttributeError(name)
def _wrap_rad(r: float | np.ndarray) -> float | np.ndarray: return ((r + math.pi) % (2.0 * math.pi)) - math.pi
def _wrap_deg(d: float | np.ndarray) -> float | np.ndarray: return ((d + 180.0) % 360.0) - 180.0
def _jar_ok(p: Path) -> bool:
    try:
        with zipfile.ZipFile(p, "r") as zf: zf.getinfo(_JAR_MEMBER); return True
    except (OSError, KeyError, zipfile.BadZipFile): return False

def resolve_weights_path(weights_path: str | os.PathLike[str] | None = None) -> Path:
    explicit = weights_path if weights_path is not None else os.environ.get("SHARK_TINY_ORI_WEIGHTS")
    if explicit:
        p = Path(explicit)
        if not p.is_file() or (p.suffix.lower() in (".jar", ".zip") and not _jar_ok(p)): raise FileNotFoundError(f"Weights not found: {p}")
        return p
    roots, seen = (*Path(__file__).resolve().parents, Path.cwd()), set()
    for c in [*(r / rel for r in roots for rel in _REL_RES), Path.cwd() / "auto_heading_ori_weights.bin"]:
        if c not in seen and (seen.add(c) or c.is_file()): return c
    for c in ([Path(os.environ["SHARK_PY_JAR_PATH"])] if os.environ.get("SHARK_PY_JAR_PATH") else []) + [*(r / rel for r in roots for rel in _REL_JAR), Path.cwd() / "slimevr.jar"]:
        if c not in seen and (seen.add(c) or (c.is_file() and _jar_ok(c))): return c
    raise FileNotFoundError("Could not locate auto_heading_ori_weights.bin (loose or in slimevr.jar).")

@njit(nogil=True, cache=True)
def _silu_ip(x: np.ndarray) -> np.ndarray:
    f, one, lo, hi = x.ravel(), x.dtype.type(1.0), x.dtype.type(-80.0), x.dtype.type(80.0)
    for i in range(f.size): v = f[i]; nv = -v; f[i] = v / (one + np.exp(lo if nv < lo else (hi if nv > hi else nv)))
    return x
@njit(nogil=True, cache=True)
def _ln_act(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float, silu: bool) -> np.ndarray:
    d, dt = x.shape[-1], x.dtype; x2 = np.ascontiguousarray(x).reshape(x.size // d, d); o2 = np.empty_like(x2)
    one, lo, hi, inv_d, eps_t = dt.type(1.0), dt.type(-80.0), dt.type(80.0), dt.type(1.0 / d), dt.type(eps)
    for i in range(x2.shape[0]):
        s = dt.type(0.0); v = dt.type(0.0)
        for j in range(d): s += x2[i, j]
        mu = s * inv_d
        for j in range(d): df = x2[i, j] - mu; v += df * df
        inv = one / np.sqrt(v * inv_d + eps_t)
        for j in range(d):
            y = (x2[i, j] - mu) * inv * w[j] + b[j]
            o2[i, j] = (y / (one + np.exp(lo if -y < lo else (hi if -y > hi else -y)))) if silu else y
    return o2.reshape(x.shape)
@njit(nogil=True, cache=True)
def _im2col(x: np.ndarray, k: int, stride: int, pad: int) -> np.ndarray:
    n1, t_len, n2, c_in = x.shape; l_out = (t_len + 2 * pad - k) // stride + 1
    cols = np.zeros((n1 * n2 * l_out, k * c_in), dtype=x.dtype)
    for bs in range(n1 * n2):
        b, s = bs // n2, bs % n2
        for l in range(l_out):
            t0, row = l * stride - pad, bs * l_out + l
            for m in range(k):
                if 0 <= t0 + m < t_len: cols[row, m * c_in : (m + 1) * c_in] = x[b, t0 + m, s, :]
    return cols

def _q2m(q: np.ndarray, dt: np.dtype) -> np.ndarray:
    qf = np.asarray(q, dtype=dt); qx, qy, qz, qw = qf[..., 0], qf[..., 1], qf[..., 2], qf[..., 3]
    n = np.sqrt(qx.astype(np.float64)**2 + qy.astype(np.float64)**2 + qz.astype(np.float64)**2 + qw.astype(np.float64)**2).astype(dt)
    one, two = dt.type(1.0), dt.type(2.0); inv = np.where(n > dt.type(1e-8), one / np.where(n > dt.type(1e-8), n, one), one)
    qx, qy, qz, qw = qx * inv, qy * inv, qz * inv, qw * inv; xx, yy, zz, xy, xz, yz, xw, yw, zw = qx*qx, qy*qy, qz*qz, qx*qy, qx*qz, qy*qz, qx*qw, qy*qw, qz*qw
    return np.stack((one - two*(yy+zz), two*(xy-zw), two*(xz+yw), two*(xy+zw), one - two*(xx+zz), two*(yz-xw), two*(xz-yw), two*(yz+xw), one - two*(xx+yy)), -1).reshape(qf.shape[:-1] + (3, 3))
def _hskew(mc: np.ndarray, mp: np.ndarray) -> np.ndarray:
    dr, h = np.matmul(mc, np.swapaxes(mp, -1, -2)), mc.dtype.type(0.5)
    return np.stack((h * (dr[..., 2, 1] - dr[..., 1, 2]), h * (dr[..., 0, 2] - dr[..., 2, 0]), h * (dr[..., 1, 0] - dr[..., 0, 1])), -1)
def _dw5_np(h: np.ndarray, w5d: np.ndarray, b: np.ndarray, dil: int) -> np.ndarray:
    B, L, S, D = h.shape; hp = np.pad(h, ((0, 0), (2*dil, 2*dil), (0, 0), (0, 0))); dw = np.broadcast_to(b, (B, L, S, D)).copy()
    for m in range(5): dw += hp[:, m*dil : m*dil + L] * w5d[m]
    return _silu_ip(dw)
def _smax_np(x: np.ndarray, ax: int, clip: float | None, dt: np.dtype) -> np.ndarray:
    s = x - np.max(x, axis=ax, keepdims=True)
    if clip is not None: s = np.maximum(s, dt.type(clip))
    np.exp(s, out=s); s /= np.sum(s, axis=ax, keepdims=True, dtype=dt); return s
def _norm_drop(m: Sequence[bool] | np.ndarray | None, bsz: int) -> np.ndarray:
    if m is None: return np.zeros((bsz, 9), dtype=bool)
    a = np.asarray(m, dtype=bool)
    if a.ndim == 1 and a.size == 9: return np.broadcast_to(a[None, :], (bsz, 9)).copy()
    if a.ndim == 2 and a.shape == (bsz, 9): return a.copy()
    raise ValueError(f"Invalid imuDropMask shape: {a.shape}")

def _unpack(w, is_torch: bool = False) -> dict[str, object]:
    D, pos = 96, [0]
    def tk(*sh: int, tr: bool = False):
        n = math.prod(sh); a = w[pos[0] : pos[0] + n].reshape(*sh); pos[0] += n
        return a if is_torch else (np.ascontiguousarray(a.T) if tr else a)
    bk = lambda: (tk(D), tk(D), tk(D, 1, 5) if is_torch else np.ascontiguousarray(tk(D, 5).T), tk(D), tk(D, D, tr=True), tk(D), tk(D), tk(D), tk(3*D, D, tr=True), tk(3*D), tk(D, D, tr=True), tk(D), tk(D), tk(D), tk(2*D, D, tr=True), tk(2*D), tk(D, 2*D, tr=True), tk(D))
    tc = lambda k: (tk(D, D, k) if is_torch else np.ascontiguousarray(tk(D, D, k).transpose(2, 1, 0).reshape(k * D, D)), tk(D))
    p: dict[str, object] = {"emb": tk(1, 12, D, 1) if is_torch else tk(12, D)[None, :, None, :]}
    p["pf_w"], p["pf_b"], p["pl_w"], p["pl_b"] = tk(D, 24, tr=True), tk(D), tk(D), tk(D)
    p["tc1_w"], p["tc1_b"] = tc(7); p["tc2_w"], p["tc2_b"] = tc(5); p["c_blks"], p["cn_w"], p["cn_b"] = (bk(), bk(), bk()), tk(D), tk(D)
    p["rf_w"], p["rf_b"], p["rl_w"], p["rl_b"], p["r_blk"], p["rn_w"], p["rn_b"] = tk(D, 2*D, tr=True), tk(D), tk(D), tk(D), bk(), tk(D), tk(D)
    p["ps_w"], p["ps_b"], p["pp_w"], p["pp_b"] = tk(D), tk(1)[0], tk(D, 2*D, tr=True), tk(D)
    p["rel1_w"], p["rel1_b"], p["rel2_w"], p["rel2_b"], p["rm1_w"], p["rm1_b"], p["rm2_w"], p["rm2_b"] = tk(D, 2*D, tr=True), tk(D), tk(3, D, tr=True), tk(3), tk(2*D, 8*D, tr=True), tk(2*D), tk(3, 2*D, tr=True), tk(3)
    return p

class AutoHeadingOriKotlinNet:
    RESOURCE_PATH, EXPECTED_FLOATS, EXPECTED_SHA256 = "/ik/auto_heading_ori_weights.bin", 658_759, "7f73d3c10910ff61b97e266098a5ac1f5fa90e8003f12958f5c0baa0cd62e674"
    IN_DIM, D_MODEL, N_HEADS, HEAD_DIM, N_SENSORS, N_ITERS, LN_EPS = 24, 96, 4, 24, 12, 2, 1e-5
    RAD_TO_DEG, DEG_TO_RAD, LOG_SIG_MIN, LOG_SIG_MAX = 180.0 / math.pi, math.pi / 180.0, math.log(0.5 * math.pi / 180.0), math.log(120.0 * math.pi / 180.0)
    ROOM_IDX, COARSE_DILATIONS = (0, 1, 2, 7, 8, 9, 10, 11), (1, 2, 4)
    def __init__(self, weights: np.ndarray, dtype: np.dtype | type = np.float32) -> None:
        raw, dt = np.asarray(weights, dtype=np.float32).ravel(), np.dtype(dtype)
        if raw.size != self.EXPECTED_FLOATS or dt not in (np.dtype(np.float32), np.dtype(np.float64)): raise ValueError("Invalid weights/dtype")
        self.dtype, self._w_raw_f32, self._w = dt, np.ascontiguousarray(raw, dtype=np.float32), np.ascontiguousarray(raw, dtype=dt)
        self._p, self._room_idx, self._cuda_cache = _unpack(self._w), np.asarray(self.ROOM_IDX, dtype=np.intp), {}
    @classmethod
    def load(cls, weights_path: str | os.PathLike[str] | None = None, dtype: np.dtype | type = np.float32, verify_sha256: bool = True) -> AutoHeadingOriKotlinNet:
        p = resolve_weights_path(weights_path)
        if p.suffix.lower() in (".jar", ".zip"):
            with zipfile.ZipFile(p, "r") as zf, zf.open(_JAR_MEMBER, "r") as f: return cls.load_from_stream(f, dtype, verify_sha256)
        with p.open("rb") as f: return cls.load_from_stream(f, dtype, verify_sha256)
    @classmethod
    def load_from_classpath(cls, path: str = RESOURCE_PATH, weights_path: str | os.PathLike[str] | None = None, dtype: np.dtype | type = np.float32, verify_sha256: bool = True) -> AutoHeadingOriKotlinNet:
        return cls.load(weights_path if weights_path is not None else (path if path != cls.RESOURCE_PATH and Path(path).is_file() else None), dtype, verify_sha256)
    @classmethod
    def load_from_stream(cls, stream: BinaryIO, dtype: np.dtype | type = np.float32, verify_sha256: bool = True) -> AutoHeadingOriKotlinNet:
        raw = stream.read()
        if len(raw) != cls.EXPECTED_FLOATS * 4: raise ValueError(f"Invalid weights size: {len(raw)}")
        if verify_sha256 and hashlib.sha256(raw).hexdigest() != cls.EXPECTED_SHA256: raise ValueError("Weights SHA-256 mismatch")
        return cls(np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True), dtype=dtype)
    @staticmethod
    def invalid_zero_result() -> InferenceResult: return InferenceResult(np.zeros(9), np.zeros(9), np.zeros(9, dtype=bool), np.full(8, 120.0), 120.0, np.zeros(9, dtype=bool))
    loadFromClasspath, loadFromStream, invalidZeroResult = load_from_classpath, load_from_stream, invalid_zero_result
    wrapDeg, wrapRad = staticmethod(_wrap_deg), staticmethod(_wrap_rad)

    def infer(self, qImu: np.ndarray, vNat: np.ndarray, tLen: int | None = None, maskHmd: bool = False, paceSliceNs: int = 0, shouldAbort: Callable[[], bool] | None = None, imuDropMask: Sequence[bool] | np.ndarray | None = None, dropWaist: bool = False, device: str = "cpu") -> InferenceResult:
        _ = paceSliceNs; qa, va = np.asarray(qImu, dtype=self.dtype), np.asarray(vNat, dtype=self.dtype)
        t = int(tLen) if tLen is not None else (int(qa.shape[0]) if qa.ndim == 3 else int(qa.size // 36))
        if t < 16: raise ValueError(f"Window too short: T={t}")
        cdev = str(device) if (device != "cpu" and shouldAbort is None and str(device).lower().startswith("cuda")) else None
        return self._run_chunk((qa[:t*36] if qa.ndim == 1 else qa[:t]).reshape(1, t, 9, 4), (va[:t*21] if va.ndim == 1 else va[:t]).reshape(1, t, 3, 7), np.array([bool(maskHmd)]), _norm_drop(imuDropMask, 1), np.array([bool(dropWaist)]), shouldAbort, cdev)[0]
    def infer_batch(self, q_imu_batch: np.ndarray, v_nat_batch: np.ndarray, t_len: int | None = None, mask_hmd: bool | Sequence[bool] | np.ndarray = False, imu_drop_mask: Sequence[bool] | np.ndarray | None = None, drop_waist: bool | Sequence[bool] | np.ndarray = False, device: str = "cpu", batch_size: int = 64, fallback_cpu: bool = False) -> list[InferenceResult]:
        qr, vr = np.asarray(q_imu_batch, dtype=self.dtype), np.asarray(v_nat_batch, dtype=self.dtype)
        bsz, t = int(qr.shape[0]), (int(t_len) if t_len is not None else (int(qr.shape[1] // 36) if qr.ndim == 2 else int(qr.shape[1])))
        if t < 16: raise ValueError(f"Window too short: T={t}")
        if bsz == 0: return []
        qb, vb = (qr[:, :t*36] if qr.ndim == 2 else qr[:, :t]).reshape(bsz, t, 9, 4), (vr[:, :t*21] if vr.ndim == 2 else vr[:, :t]).reshape(bsz, t, 3, 7)
        nb = lambda x: np.full(bsz, bool(x), dtype=bool) if isinstance(x, (bool, np.bool_)) else np.asarray(x, dtype=bool).ravel()
        mh, dw, dm, cs, cdev = nb(mask_hmd), nb(drop_waist), _norm_drop(imu_drop_mask, bsz), max(1, int(batch_size)), (str(device) if str(device).lower().startswith("cuda") else None)
        try: return [r for s0 in range(0, bsz, cs) for r in self._run_chunk(qb[s0:s0+cs], vb[s0:s0+cs], mh[s0:s0+cs], dm[s0:s0+cs], dw[s0:s0+cs], None, cdev)]
        except (ImportError, RuntimeError):
            if not (cdev and fallback_cpu): raise
            return [r for s0 in range(0, bsz, cs) for r in self._run_chunk(qb[s0:s0+cs], vb[s0:s0+cs], mh[s0:s0+cs], dm[s0:s0+cs], dw[s0:s0+cs], None, None)]
    def _backend(self, cuda_dev: str | None):
        D, eps, dt, sc = self.D_MODEL, self.LN_EPS, self.dtype, 1.0 / math.sqrt(float(self.HEAD_DIM))
        if cuda_dev is None:
            p = self._p
            def stem(tok):
                h = _ln_act(tok @ p["pf_w"] + p["pf_b"], p["pl_w"], p["pl_b"], eps, True)
                c1 = _silu_ip((_im2col(h, 7, 4, 3) @ p["tc1_w"] + p["tc1_b"]).reshape(tok.shape[0] * 12, -1, 1, D))
                return np.ascontiguousarray((_silu_ip((_im2col(c1, 5, 2, 2) @ p["tc2_w"] + p["tc2_b"]).reshape(tok.shape[0], 12, -1, D)) + p["emb"]).transpose(0, 2, 1, 3))
            return (p, stem, lambda x, w, b: x @ w + b, lambda x, w, b, s=False: _ln_act(x, w, b, eps, s), _silu_ip, _dw5_np, lambda x, ax, cl=None: _smax_np(x, ax, cl, dt), np.matmul, lambda x: np.swapaxes(x, -1, -2), lambda x, ax: np.ascontiguousarray(x.transpose(*ax)), lambda ts: np.concatenate(ts, -1), lambda x, aw: (np.sum(aw[..., None] * x, 1, dtype=dt), np.sum(x, 1, dtype=dt) * dt.type(1.0 / x.shape[1])), lambda pl: pl[:, self._room_idx].reshape(pl.shape[0], 8 * D), lambda x: np.broadcast_to(x[:, 0:1], (x.shape[0], 8, D)), lambda a: a.astype(np.float64), dt.type(sc), nullcontext)
        import torch, torch.nn.functional as F  # Strictly lazy CUDA-only import
        if not torch.cuda.is_available(): raise RuntimeError(f"CUDA unavailable: {cuda_dev}")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        t_dev, t_dt = torch.device(cuda_dev), (torch.float64 if dt == np.dtype(np.float64) else torch.float32); key = (str(t_dev), str(t_dt))
        if key not in self._cuda_cache:
            p = _unpack(torch.from_numpy(self._w).to(t_dev, t_dt), is_torch=True); p["rm_idx"] = torch.tensor(self.ROOM_IDX, device=t_dev, dtype=torch.long); self._cuda_cache[key] = p
        p = self._cuda_cache[key]
        def stem_t(tok):
            h = F.silu(F.layer_norm(F.linear(torch.from_numpy(tok).to(t_dev, t_dt), p["pf_w"], p["pf_b"]), (D,), p["pl_w"], p["pl_b"], eps))
            c1 = F.silu(F.conv1d(h.permute(0, 2, 3, 1).contiguous().view(tok.shape[0] * 12, D, tok.shape[1]), p["tc1_w"], p["tc1_b"], stride=4, padding=3))
            return (F.silu(F.conv1d(c1, p["tc2_w"], p["tc2_b"], stride=2, padding=2)).view(tok.shape[0], 12, D, -1) + p["emb"]).permute(0, 3, 1, 2).contiguous()
        return (p, stem_t, F.linear, lambda x, w, b, s=False: F.silu(F.layer_norm(x, (D,), w, b, eps)) if s else F.layer_norm(x, (D,), w, b, eps), F.silu, lambda h, w, b, dil: F.silu(F.conv1d(h.permute(0, 2, 3, 1).contiguous().view(-1, D, h.shape[1]), w, b, padding=2*dil, dilation=dil, groups=D)).view(h.shape[0], h.shape[2], D, h.shape[1]).permute(0, 3, 1, 2).contiguous(), lambda x, ax, cl=None: torch.softmax(x, ax), torch.matmul, lambda x: x.transpose(-1, -2), lambda x, ax: x.permute(*ax).contiguous(), lambda ts: torch.cat(ts, -1), lambda x, aw: ((aw.unsqueeze(-1) * x).sum(1), x.mean(1)), lambda pl: pl.index_select(1, p["rm_idx"]).reshape(pl.shape[0], 8 * D), lambda x: x[:, 0:1].expand(x.shape[0], 8, D), lambda a: a.cpu().to(torch.float64).numpy(), sc, torch.no_grad)
    def _run_chunk(self, q_imu: np.ndarray, v_nat: np.ndarray, mh: np.ndarray, dm: np.ndarray, dw: np.ndarray, abort: Callable[[], bool] | None, cuda_dev: str | None) -> list[InferenceResult]:
        dt, D, bsz, T = self.dtype, self.D_MODEL, q_imu.shape[0], q_imu.shape[1]
        qe = q_imu
        if np.any(dw):
            qe = q_imu.copy()
            qe[dw, :, 1, :] = qe[dw, :, 0, :]
        valid = np.all(np.isfinite(v_nat[:, :, :, :3]), (1, 2, 3)) & np.all(np.isfinite(qe) | dm[:, None, :, None], (1, 2, 3)) & (np.all(np.isfinite(v_nat[:, :, 0, 3:7]), (1, 2)) | mh) & np.all(np.isfinite(v_nat[:, :, 1:3, 3:7]), (1, 2, 3))
        if not np.any(valid): return [self.invalid_zero_result() for _ in range(bsz)]
        vn, qe = (np.where(np.isfinite(v_nat), v_nat, dt.type(0.0)), np.where(np.isfinite(qe), qe, dt.type(0.0))) if not np.all(valid) else (v_nat, qe)
        mi, pn, mn = _q2m(qe, dt), vn[:, :, :, :3] - vn[:, 0:1, 0:1, :3], _q2m(vn[:, :, :, 3:7], dt)
        if np.any(dm): mi = np.where(dm[:, None, :, None, None], dt.type(0.0), mi)
        if np.any(mh): mn[mh, :, 0] = dt.type(0.0)
        rel = pn - pn[:, :, 0:1, :]; rp = np.where(np.sum(rel * rel, -1, keepdims=True) <= dt.type(1.15) * dt.type(1.15), rel, dt.type(0.0))
        vel, wn = np.zeros_like(pn), np.zeros_like(pn)
        if T > 1:
            vs, ws = np.clip((pn[:, 1:] - pn[:, :-1]) * dt.type(5.0), dt.type(-4.0), dt.type(4.0)), _hskew(mn[:, 1:], mn[:, :-1])
            if np.any(mh): ws[mh, :, 0] = dt.type(0.0)
            vel[:, 1:], vel[:, 0], wn[:, 1:], wn[:, 0] = vs, vs[:, 0], ws, ws[:, 0]
        p, stem, lin, ln, silu, dwc, smax, mm, swp, prm, cat, pool2, rm_sel, hip_ex, to_f64, sc, ng = self._backend(cuda_dev)
        def blk(x, bk, dil):
            B, L, S, _ = x.shape; x = x + lin(dwc(ln(x, bk[0], bk[1]), bk[2], bk[3], dil), bk[4], bk[5])
            qkv = lin(ln(x, bk[6], bk[7]), bk[8], bk[9]).reshape(B, L, S, 3, 4, 24); q, k, v = (prm(qkv[:, :, :, i], (0, 1, 3, 2, 4)) for i in range(3))
            x = x + lin(prm(mm(smax(mm(q, swp(k)) * sc, -1, -80.0), v), (0, 1, 3, 2, 4)).reshape(B, L, S, D), bk[10], bk[11])
            return x + lin(silu(lin(ln(x, bk[12], bk[13]), bk[14], bk[15])), bk[16], bk[17])
        def dec(x):
            pl = silu(lin(cat(pool2(x, smax(mm(x, p["ps_w"]) + p["ps_b"], 1, None))), p["pp_w"], p["pp_b"]))
            return to_f64(lin(silu(lin(cat((pl[:, 1:9], hip_ex(pl))), p["rel1_w"], p["rel1_b"])), p["rel2_w"], p["rel2_b"])), to_f64(lin(silu(lin(rm_sel(pl), p["rm1_w"], p["rm1_b"])), p["rm2_w"], p["rm2_b"]))
        delta, rel_f64, rm_f64, ctx, hok = np.zeros((bsz, 9)), np.zeros((bsz, 8, 3)), np.zeros((bsz, 3)), None, np.where(mh, dt.type(0.0), dt.type(1.0))[:, None, None]
        for it in range(self.N_ITERS):
            if it == 0: m_in = mi
            else:
                c, s = np.cos(delta).astype(dt)[:, None, :, None], np.sin(delta).astype(dt)[:, None, :, None]; m_in = np.empty_like(mi)
                m_in[:, :, :, 0, :], m_in[:, :, :, 1, :], m_in[:, :, :, 2, :] = c*mi[:, :, :, 0, :] + s*mi[:, :, :, 2, :], mi[:, :, :, 1, :], -s*mi[:, :, :, 0, :] + c*mi[:, :, :, 2, :]
            tok, itf, wi = np.empty((bsz, T, 12, 24), dtype=dt), dt.type(it * 0.5), np.zeros((bsz, T, 9, 3), dtype=dt)
            if T > 1: wsi = _hskew(m_in[:, 1:], m_in[:, :-1]); wi[:, 1:], wi[:, 0] = wsi, wsi[:, 0]
            hfx, hfz, huy, cfx, cfz = -m_in[:, :, 0:1, 0, 2], -m_in[:, :, 0:1, 2, 2], m_in[:, :, 0:1, 1, 1], -m_in[:, :, 2:3, 0, 2], -m_in[:, :, 2:3, 2, 2]
            dfx, dfz, vhx, vhz, fx, fz, rpx, rpz, vx, vz = -mn[:, :, 0:1, 0, 2], -mn[:, :, 0:1, 2, 2], vel[:, :, 0:1, 0], vel[:, :, 0:1, 2], -m_in[:, :, :, 0, 2], -m_in[:, :, :, 2, 2], rp[:, :, :, 0], rp[:, :, :, 2], vel[:, :, :, 0], vel[:, :, :, 2]
            tok[:, :, :9, :6], tok[:, :, :9, 6:9], tok[:, :, :9, 9:12], tok[:, :, :9, 12:15] = m_in[:, :, :, :, :2].reshape(bsz, T, 9, 6), wi, np.matmul(np.swapaxes(m_in, -1, -2), wi[..., None])[..., 0], m_in[:, :, :, 1, :]
            tok[:, :, :9, 15:24] = np.stack((fx*hfx+fz*hfz, hfz*fx-hfx*fz, fx*dfx+fz*dfz, dfz*fx-dfx*fz, fx*vhx+fz*vhz, vhz*fx-vhx*fz, m_in[:, :, :, 1, 1]-huy, np.broadcast_to(itf, fx.shape), np.broadcast_to(hok, fx.shape)), -1)
            tok[:, :, 9:, :6], tok[:, :, 9:, 6:9], tok[:, :, 9:, 9:12], tok[:, :, 9:, 12:15], tok[:, :, 9:, 15:18] = mn[:, :, :, :, :2].reshape(bsz, T, 3, 6), wn, vel, mn[:, :, :, 1, :], rp
            tok[:, :, 9:, 18:24] = np.stack((rpx*cfx+rpz*cfz, cfz*rpx-cfx*rpz, vx*cfx+vz*cfz, cfz*vx-cfx*vz, np.broadcast_to(itf, rpx.shape), np.broadcast_to(hok, rpx.shape)), -1)
            if np.any(dm): tok[:, :, :9, :] = np.where(dm[:, None, :, None], dt.type(0.0), tok[:, :, :9, :])
            with ng():
                x = stem(tok)
                if abort and abort(): break
                if it == 0:
                    for bk, dil in zip(p["c_blks"], self.COARSE_DILATIONS):
                        x = blk(x, bk, dil)
                        if abort and abort(): break
                    else: ctx = ln(x, p["cn_w"], p["cn_b"]); rel_f64, rm_f64 = dec(ctx)
                    if ctx is None: break
                else:
                    x = ln(lin(cat((x, ctx)), p["rf_w"], p["rf_b"]), p["rl_w"], p["rl_b"], True)
                    if abort and abort(): break
                    x = blk(x, p["r_blk"], 2)
                    if abort and abort(): break
                    rel_f64, rm_f64 = dec(ln(x, p["rn_w"], p["rn_b"]))
            rr = np.arctan2(rm_f64[:, 1], rm_f64[:, 0]); delta[:, 0], delta[:, 1:] = _wrap_rad(delta[:, 0] + rr), _wrap_rad(delta[:, 1:] + _wrap_rad(np.arctan2(rel_f64[:, :, 1], rel_f64[:, :, 0]) + rr[:, None]))
        res: list[InferenceResult] = []
        for b in range(bsz):
            cor, rls, mls = delta[b] * self.RAD_TO_DEG, rel_f64[b, :, 2], float(rm_f64[b, 2])
            if not (valid[b] and math.isfinite(mls) and np.all(np.isfinite(rls)) and np.all(np.isfinite(cor))): res.append(self.invalid_zero_result()); continue
            rsig, msig = np.exp(np.clip(rls, self.LOG_SIG_MIN, self.LOG_SIG_MAX)) * self.RAD_TO_DEG, math.exp(min(self.LOG_SIG_MAX, max(self.LOG_SIG_MIN, mls))) * self.RAD_TO_DEG
            ro = float(_wrap_deg(float(cor[0]))); ar, zr = abs(ro), abs(ro) / max(msig, 2.5)
            rshr = ro * min(1.0, (ar - 6.5) / 6.0) * min(1.0, (zr - 1.9) / 1.5) if (ar > 6.5 and zr > 1.9) else 0.0
            rj = _wrap_deg(cor[1:] - cor[0]); aj = np.abs(rj); zj = aj / np.maximum(rsig, 2.0)
            sj = np.where((aj > 5.0) & (zj > 1.8), rj * np.minimum(1.0, (aj - 5.0) / 5.0) * np.minimum(1.0, (zj - 1.8) / 1.5), 0.0)
            zf, act, co = np.empty(9, dtype=np.float64), ~dm[b], cor; zf[0], zf[1:] = _wrap_deg(rshr), _wrap_deg(sj + rshr); zf[dm[b]] = 0.0
            if dw[b]: zf[1], co[1], act[1] = zf[0], co[0], False
            res.append(InferenceResult(co, zf, act & (np.abs(zf) > 0.25), rsig, msig, act))
        return res
__all__ = ["AutoHeadingOriKotlinNet", "InferenceResult", "resolve_weights_path"]
