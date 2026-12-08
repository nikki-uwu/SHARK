"""Shared NumPy quaternion/yaw math and recording-bundle helpers for SHARK diagnostics.

Purely additive convenience library (stdlib + NumPy only; never restricts custom
research scripts). All quaternion functions use SlimeVR `xyzw` order and match
`IkMath.kt` sign conventions (`hmdYawRadFromMat3` and `verticalYawRadFromMat3`).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
PROJ_ROOT = TOOLS_DIR.parent

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from read_highrate_rec import IMU_NAMES, NATIVE_NAMES, load_slimebin  # noqa: E402

SLOT_ABBR: tuple[str, ...] = (
    "HIP",
    "WAIST",
    "CHEST",
    "L_TH",
    "R_TH",
    "L_SH",
    "R_SH",
    "L_UA",
    "R_UA",
)

SLOT_ALIASES: dict[str, int] = {}
for _idx, (_full, _abbr) in enumerate(zip(IMU_NAMES, SLOT_ABBR)):
    SLOT_ALIASES[_full.upper()] = _idx
    SLOT_ALIASES[_abbr.upper()] = _idx
    SLOT_ALIASES[str(_idx)] = _idx
SLOT_ALIASES.update({
    "L_ARM": 7,
    "R_ARM": 8,
    "L_SHIN": 5,
    "R_SHIN": 6,
    "L_THIGH": 3,
    "R_THIGH": 4,
})


def wrap_rad(angle: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) in radians to `[-pi, pi)`."""
    arr = np.asarray(angle, dtype=np.float64)
    out = (arr + np.pi) % (2.0 * np.pi) - np.pi
    return float(out) if np.ndim(angle) == 0 else out


def wrap_deg(angle: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) in degrees to `[-180, 180)`."""
    arr = np.asarray(angle, dtype=np.float64)
    out = (arr + 180.0) % 360.0 - 180.0
    return float(out) if np.ndim(angle) == 0 else out


def parse_time_s(spec: str | float | int) -> float:
    """Parse seconds (`'1140.5'`), `mm:ss(.s)`, or `hh:mm:ss(.s)` into float seconds."""
    if isinstance(spec, (int, float)):
        return float(spec)
    s = str(spec).strip()
    if ":" not in s:
        return float(s)
    parts = [float(p) for p in s.split(":")]
    if len(parts) == 2:
        return parts[0] * 60.0 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    raise ValueError(f"Invalid time spec: {spec!r}")


def fmt_mmss(t_s: float) -> str:
    """Format seconds as `mm:ss.s` (or `-mm:ss.s` if negative)."""
    sign = "-" if t_s < 0.0 else ""
    a = abs(float(t_s))
    mins = int(a // 60.0)
    secs = a - mins * 60.0
    return f"{sign}{mins:02d}:{secs:04.1f}"


def q_norm(q: np.ndarray) -> np.ndarray:
    """Normalize `xyzw` quaternion(s) `(..., 4)` to unit length in float64."""
    arr = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(n > 1e-12, n, 1.0)
    out = arr / safe
    # Zero/invalid quaternions fall back to identity (0, 0, 0, 1)
    bad = ~(np.isfinite(n[..., 0]) & (n[..., 0] > 1e-12))
    if np.any(bad):
        out = out.copy()
        out[bad] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return out


def q_conj(q: np.ndarray) -> np.ndarray:
    """Conjugate `xyzw` quaternion(s) `(..., 4)`."""
    arr = np.asarray(q, dtype=np.float64)
    out = arr.copy()
    out[..., :3] *= -1.0
    return out


def q_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product `q1 * q2` for `xyzw` quaternion(s) `(..., 4)`."""
    a = np.asarray(q1, dtype=np.float64)
    b = np.asarray(q2, dtype=np.float64)
    x1, y1, z1, w1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    x2, y2, z2, w2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        axis=-1,
    )


def q_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert `xyzw` quaternion(s) `(..., 4)` to row-major 3x3 rotation matrix `(..., 3, 3)`."""
    u = q_norm(q)
    x, y, z, w = u[..., 0], u[..., 1], u[..., 2], u[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    xw, yw, zw = x * w, y * w, z * w
    r0 = np.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - zw), 2.0 * (xz + yw)], axis=-1)
    r1 = np.stack([2.0 * (xy + zw), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - xw)], axis=-1)
    r2 = np.stack([2.0 * (xz - yw), 2.0 * (yz + xw), 1.0 - 2.0 * (xx + yy)], axis=-1)
    return np.stack([r0, r1, r2], axis=-2)


def quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> np.ndarray | float:
    """Shortest-arc geodesic angle in degrees between `xyzw` quaternions (float64 `2*atan2`)."""
    a = q_norm(q1)
    b = q_norm(q2)
    rel = q_mul(q_conj(a), b)
    vn = np.linalg.norm(rel[..., :3], axis=-1)
    ang = np.degrees(2.0 * np.arctan2(vn, np.abs(rel[..., 3])))
    return float(ang) if np.ndim(ang) == 0 else ang


def _as_mat3(q_or_r: np.ndarray) -> np.ndarray:
    arr = np.asarray(q_or_r, dtype=np.float64)
    if arr.ndim >= 2 and arr.shape[-2:] == (3, 3):
        return arr
    if arr.ndim >= 1 and arr.shape[-1] == 4:
        return q_to_mat(arr)
    raise ValueError(f"Expected (..., 4) quaternion or (..., 3, 3) matrix, got shape {arr.shape}")


def hmd_yaw_deg(q_or_r: np.ndarray) -> np.ndarray | float:
    """Pitch/roll-free horizontal yaw in degrees matching `IkMath.hmdYawRadFromMat3`."""
    r = _as_mat3(q_or_r)
    fx = -r[..., 0, 2]
    fz = -r[..., 2, 2]
    hn = np.hypot(fx, fz)
    ux = r[..., 0, 1]
    uz = r[..., 2, 1]
    yf = np.arctan2(-fx, -fz)
    yb = np.where(-r[..., 1, 2] > 0.0, np.arctan2(ux, uz), np.arctan2(-ux, -uz))
    rad = wrap_rad(np.where(hn >= 0.25, yf, yb))
    deg = np.degrees(rad)
    return float(deg) if np.ndim(deg) == 0 else deg


def vertical_yaw_deg(q_or_r: np.ndarray) -> np.ndarray | float:
    """Frobenius-guarded vertical yaw in degrees matching `IkMath.verticalYawDegFromMat3`."""
    r = _as_mat3(q_or_r)
    s = r[..., 0, 2] - r[..., 2, 0]
    c = r[..., 0, 0] + r[..., 2, 2]
    rad = np.where(s * s + c * c < 1e-12, 0.0, np.arctan2(s, c))
    deg = np.degrees(rad)
    return float(deg) if np.ndim(deg) == 0 else deg


def intervals_from_mask(
    mask: np.ndarray,
    t_s: np.ndarray,
    min_dur_s: float = 0.0,
) -> list[tuple[int, int, float, float]]:
    """Return contiguous `True` spans as `(i0, i1_excl, t0, t1)` with duration `>= min_dur_s`."""
    m = np.asarray(mask, dtype=bool)
    t = np.asarray(t_s, dtype=np.float64)
    if m.size == 0:
        return []
    padded = np.concatenate(([False], m, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    out: list[tuple[int, int, float, float]] = []
    for i0, i1 in zip(starts.tolist(), ends.tolist()):
        t0 = float(t[i0])
        t1 = float(t[i1 - 1])
        if (t1 - t0) >= min_dur_s:
            out.append((i0, i1, t0, t1))
    return out


def parse_slot_list(spec: str | None) -> list[int]:
    """Parse comma-separated slot names/abbreviations/indices into sorted unique slot indices."""
    if not spec or spec.strip().lower() == "all":
        return list(range(9))
    out: list[int] = []
    for tok in spec.split(","):
        key = tok.strip().upper()
        if not key:
            continue
        if key not in SLOT_ALIASES:
            raise ValueError(f"Unknown slot {tok!r}; expected one of {SLOT_ABBR} or 0..8")
        idx = SLOT_ALIASES[key]
        if idx not in out:
            out.append(idx)
    return out


def resolve_recording_path(rec_arg: str | Path, root: Path | None = None) -> Path:
    """Resolve a `.slimebin` from exact path, stem, or substring in `sessions_highrate/`."""
    p = Path(rec_arg)
    if p.is_file():
        return p.resolve()
    base = root or PROJ_ROOT
    cand = base / rec_arg
    if cand.is_file():
        return cand.resolve()
    sess_dir = base / "sessions_highrate"
    if sess_dir.is_dir():
        stem = str(rec_arg).strip()
        if not stem.endswith(".slimebin"):
            direct = sess_dir / f"{stem}.slimebin"
            if direct.is_file():
                return direct.resolve()
        matches = sorted(f for f in sess_dir.glob("*.slimebin") if stem.lower() in f.name.lower())
        if len(matches) == 1:
            return matches[0].resolve()
        if len(matches) > 1:
            names = ", ".join(m.name for m in matches[:6])
            raise ValueError(f"Ambiguous recording {rec_arg!r}; matches: {names}")
    raise FileNotFoundError(f"Recording not found: {rec_arg}")


def find_default_ref_npz(
    slimebin_path: str | Path,
    cache_dir: str | Path | None = None,
) -> Path | None:
    """Locate a companion `.ref.npz` without hardcoding scratch directories."""
    sb = Path(slimebin_path).resolve()
    ref_name = f"{sb.stem}.ref.npz"
    candidates: list[Path] = []
    if cache_dir is not None:
        candidates.append(Path(cache_dir) / ref_name)
    env_dir = os.environ.get("SHARK_REF_CACHE_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir) / ref_name)
    candidates.append(sb.parent / ref_name)
    candidates.append(sb.parent / "ref_cache" / ref_name)
    candidates.append(PROJ_ROOT / "ref_cache" / ref_name)
    try:
        import offline_pose_reconstructor as opr  # local dynamic lookup
        import ref_cache_lookup as rcl  # local dynamic lookup

        resolved = rcl.resolve_existing_reference_cache_path(sb, cache_dir=cache_dir)
        if resolved is not None:
            return resolved.resolve()
        candidates.append(Path(opr.DEFAULT_CACHE_DIR) / ref_name)
    except Exception:
        pass
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return None


def load_ref_subset(ref_path: str | Path, keys: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Lazily load only selected lightweight arrays from a `.ref.npz` archive."""
    default_keys = (
        "t_s",
        "rc",
        "seg_id",
        "yaw_drift_deg",
        "obs_yaw",
        "sigma_yaw_deg",
        "is_upright_obs",
        "is_sit_chair",
        "is_lying",
        "is_kneel",
        "bad_global",
        "slot_present",
        "__ref_algo_hash__",
    )
    want = keys if keys is not None else default_keys
    out: dict[str, Any] = {"path": str(Path(ref_path).resolve())}
    with np.load(ref_path, allow_pickle=False) as z:
        avail = set(z.files)
        for k in want:
            if k in avail:
                val = z[k]
                out[k] = str(val.item()) if val.ndim == 0 and val.dtype.kind in ("U", "S") else np.array(val)
    return out


def load_bundle(
    rec: str | Path,
    ref_path: str | Path | None = "auto",
    live_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    ref_keys: tuple[str, ...] | None = None,
    gate_mode: bool = False,
) -> dict[str, Any]:
    """Load `.slimebin` + companion `.meta.json`/`_resets.jsonl` + optional `.ref.npz` and `SLIMELV2`."""
    sb_path = resolve_recording_path(rec)
    slimebin = load_slimebin(sb_path)

    resolved_ref: Path | None = None
    if ref_path is not None and str(ref_path).lower() != "none":
        if str(ref_path).lower() == "auto":
            resolved_ref = find_default_ref_npz(sb_path, cache_dir=cache_dir)
        else:
            rp = Path(ref_path)
            if not rp.is_file():
                raise FileNotFoundError(f"Reference .ref.npz not found: {rp}")
            resolved_ref = rp.resolve()

    ref_data = load_ref_subset(resolved_ref, keys=ref_keys) if resolved_ref is not None else None

    live_data = None
    resolved_live: Path | None = None
    if live_path is not None:
        lp = Path(live_path)
        if not lp.is_file():
            raise FileNotFoundError(f"Live pose dump not found: {lp}")
        resolved_live = lp.resolve()
        from compare_live_vs_reference import load_live_pose_bin

        live_data = load_live_pose_bin(resolved_live, gate_mode=gate_mode)

    return {
        "slimebin": slimebin,
        "meta": slimebin["meta"],
        "resets": slimebin["resets"],
        "ref": ref_data,
        "live": live_data,
        "paths": {
            "slimebin": str(sb_path),
            "ref": str(resolved_ref) if resolved_ref is not None else None,
            "live": str(resolved_live) if resolved_live is not None else None,
        },
    }
