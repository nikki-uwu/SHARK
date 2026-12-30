"""Report the arm solve alongside the body estimate without changing the saved profile."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def merged_bones(
    body: dict[str, Any],
    arms: dict[str, Any],
    calibrated: dict[str, float] | None = None,
) -> dict[str, float]:
    """Mirror the arm aggregation used by CalibV34Bridge, keeping AM dimensions locked."""
    bones = dict(body["bones_m"])
    if calibrated is not None:
        bones.update({
            k: float(v)
            for k, v in calibrated.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
        })
        return bones
    # Quarantined upper arms never enter the Python arm solver.
    solved = [arms[s] for s in ("L", "R") if isinstance(arms.get(s), dict) and arms[s].get("solved")]
    good = [
        a for a in solved
        if a.get("bent_elbow_ok")
        and math.isfinite(float(a.get("arm_rms_cm", float("nan"))))
        and float(a["arm_rms_cm"]) <= 5.0
    ]
    use = good or solved
    if not use:
        return bones
    for target, key in (
        ("upperArmLength", "upper_arm_m"),
        ("shouldersWidth", "shoulders_width_m"),
        ("shouldersDistance", "shoulders_distance_m"),
    ):
        values = [a.get(key) for a in use]
        if all(v is not None and math.isfinite(float(v)) and float(v) > 0.0 for v in values):
            bones[target] = float(sum(float(v) for v in values) / len(values))
    # Distance to the controller includes the offset from wrist to tracking origin.
    # SLIMEHR2 and legacy controller frames use opposite horizontal signs.
    from r9_arms_solve import _V2_FALLBACK_HAND_Y, _V2_FALLBACK_HAND_Z
    hy = float(bones.get("handDistanceY", _V2_FALLBACK_HAND_Y))
    hz = float(bones.get("handDistanceZ", _V2_FALLBACK_HAND_Z))
    lengths = []
    for arm in use:
        g = arm.get("g_ctrl_to_el_m")
        if g is None or not arm.get("state_meta", {}).get("use_varpro_grip", False):
            continue
        gn = float(np.linalg.norm(g))
        if not (0.18 <= gn <= 0.55):
            continue
        z_offset = math.copysign(hz, float(g[2])) if abs(float(g[2])) > 1e-6 else 0.0
        length = math.hypot(float(g[0]), float(g[1]) - hy, float(g[2]) - z_offset)
        lengths.append(min(0.40, max(0.18, length)))
    if lengths:
        bones["lowerArmLength"] = float(sum(lengths) / len(lengths))
    return bones
