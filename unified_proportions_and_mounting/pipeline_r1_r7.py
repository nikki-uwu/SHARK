"""Prototype v3.1 R1-R7 Pipeline orchestrator (additive over R1-R4, stops before R8)."""
from __future__ import annotations

import time
from typing import Any

from pipeline_r1_r4 import SENSORS, list_curated_recordings, run_pipeline_r1_r4
from r5_regimes_autoid import run_r5_regimes_and_autoid
from r6_pose_balance import run_r6_pose_balance
from r7_coarse_search import run_r7_coarse_search

__all__ = ["run_pipeline_r1_r7", "run_pipeline_r1_r4", "list_curated_recordings", "SENSORS"]


def run_pipeline_r1_r7(
    slimebin_path: str,
    *,
    run_autoid: bool = True,
    shuffle_seed: int | None = None,
    alpha: float = 1.0,
    rho_floor_s: float | None = None,
    calibrated_bones_m: dict[str, float] | None = None,
    scale_source: str = "none",
    n_grid: int = 72,
    ridge: float = 0.05,
    min_avg_pow: float = 0.02,
) -> dict[str, Any]:
    """Run R1..R4 -> R5 -> R6 -> R7 additively without mutating R1..R4 keys or arrays."""
    t0 = time.perf_counter()
    out = run_pipeline_r1_r4(slimebin_path)
    t_r1_r4 = time.perf_counter() - t0

    t1 = time.perf_counter()
    r5 = run_r5_regimes_and_autoid(out, run_autoid=run_autoid, shuffle_seed=shuffle_seed)
    t_r5 = time.perf_counter() - t1

    t2 = time.perf_counter()
    r6 = run_r6_pose_balance(out, r5, alpha=alpha, rho_floor_s=rho_floor_s)
    t_r6 = time.perf_counter() - t2

    t3 = time.perf_counter()
    r7 = run_r7_coarse_search(
        out,
        r5,
        r6,
        calibrated_bones_m=calibrated_bones_m,
        scale_source=scale_source,
        n_grid=n_grid,
        ridge=ridge,
        min_avg_pow=min_avg_pow,
    )
    t_r7 = time.perf_counter() - t3

    out["accel_bias"] = dict(out.get("accel_bias", {}))
    out["r5"] = r5
    out["r6"] = r6
    out["r7"] = r7
    out["r5_r7_timings_s"] = {
        "r1_r4": float(t_r1_r4),
        "r5": float(t_r5),
        "r6": float(t_r6),
        "r7": float(t_r7),
        "total": float(time.perf_counter() - t0),
    }
    return out
