"""Identify isolated axial board reattachment from two flexion witnesses and raw motion.

A knee-angle plane and the relative tibia/femur angular velocity estimate
the flexion axis independently. An unsigned axis is ambiguous modulo pi.
A short corroborated raw board twist selects its branch and localizes the
transition. Missing optical or anatomical information never implies a move.
"""

import numpy as np
from scipy.spatial.transform import Rotation
from forensic_reconstruct import geodesic_deg


def _axial_difference(a, b):
    return (a - b + 90.0) % 180.0 - 90.0


def _axis_average(angles):
    value = np.mean(np.exp(2j * np.radians(angles)))
    return float(np.degrees(np.angle(value)) / 2), float(abs(value))


def _observations(t, Ra, Rb, valid):
    axis = np.cross(Ra[:, :, 1], Rb[:, :, 1])
    flex = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", Ra[:, :, 1], Rb[:, :, 1]), -1.0, 1.0)))
    valid = valid & (flex >= 20.0) & (flex <= 110.0)
    RaT = Ra.transpose(0, 2, 1)
    n = (RaT @ axis[..., None])[..., 0]
    plane = np.degrees(np.arctan2(-n[:, 2], n[:, 0]))
    C = RaT @ Rb
    dt = np.diff(t)
    vel = (
        Rotation.from_matrix(C[1:] @ C[:-1].transpose(0, 2, 1)).as_rotvec() / np.maximum(dt, 0.001)[:, None]
    )
    speed = np.linalg.norm(vel, axis=1)
    rate = np.degrees(np.arctan2(-vel[:, 2], vel[:, 0]))
    vmask = (
        valid[:-1] & valid[1:] & (dt < 0.15) & (speed > np.radians(35.0)) & (abs(vel[:, 1]) < 0.30 * speed)
    )
    bins = np.arange(t[0], t[-1] + 4.0, 4.0)
    obs = []
    for a, b in zip(bins, bins[1:]):
        lo, hi = np.searchsorted(t, [a, b])
        if hi - lo < 3:
            continue
        take = valid[lo:hi]
        mv = vmask[lo : hi - 1]
        if np.sum(dt[lo : hi - 1] * take[:-1]) < 0.35 or np.sum(dt[lo : hi - 1] * mv) < 0.14:
            continue
        ap, rp = _axis_average(plane[lo:hi][take])
        av, rv = _axis_average(rate[lo : hi - 1][mv])
        if rp < 0.85 or rv < 0.65 or abs(_axial_difference(ap, av)) > 16.0:
            continue
        obs.append(
            dict(
                t=float(0.5 * (a + b)),
                angle=ap + 0.4 * _axial_difference(av, ap),
                plane=ap,
                rate=av,
                concentration=[rp, rv],
            )
        )
    return obs


def _raw_transition(t, R, other, valid, lo, hi, delta):
    # Scan windows of 0.4, 0.8, 1.2 and 2.0 s. Subtractive gyro integration is
    # unnecessary, and reset-coordinate rotations cannot enter this raw channel.
    starts = np.flatnonzero((t >= lo - 0.4) & (t <= hi - 0.25) & valid)
    if not len(starts):
        return None
    best = None
    for dur in (0.4, 0.8, 1.2, 2.0):
        ends = np.searchsorted(t, t[starts] + dur)
        ok = ends < len(t)
        a, b = starts[ok], ends[ok]
        if not len(a):
            continue
        ok = (t[b] <= hi + 0.4) & valid[b] & (t[b] - t[a] < dur + 0.15)
        # Exclude windows containing a stale board or an actual capture gap.
        gaps = np.r_[0, np.cumsum(~valid[1:] | ~valid[:-1] | (np.diff(t) > 0.15))]
        ok &= gaps[a] == gaps[b]
        a, b = a[ok], b[ok]
        if not len(a):
            continue
        dR = R[a].transpose(0, 2, 1) @ R[b]
        q = Rotation.from_matrix(dR).as_quat()
        tw = (np.degrees(2 * np.arctan2(q[:, 1], q[:, 3])) + 180.0) % 360.0 - 180.0
        swing = np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(q[:, [0, 2]], axis=1), 0.0, 1.0)))
        adjacent = geodesic_deg(other[a], other[b])
        error = abs(tw + delta)
        ok = (
            (abs(tw) >= 30.0)
            & (np.sign(tw) == -np.sign(delta))
            & (error <= np.minimum(35.0, 0.45 * abs(delta)))
            & (swing <= 30.0)
            & (adjacent <= 30.0)
        )
        if not np.any(ok):
            continue
        score = error + 0.45 * swing + 0.45 * adjacent + 0.8 * dur
        j = np.where(ok)[0][np.argmin(score[ok])]
        row = (float(score[j]), int(a[j]), int(b[j]), float(tw[j]), float(adjacent[j]))
        if best is None or row[0] < best[0]:
            best = row
    return best


def _one_board(t, raw, other_raw, good, obs, other_obs):
    change = np.zeros(len(t))
    events = []
    neutral = [o for o in obs if abs(o["angle"]) <= 25.0]
    if len(neutral) < 2:
        return change, events
    center = _axis_average([o["angle"] for o in neutral])[0]
    runs = []
    for i, o in enumerate(obs):
        d = _axial_difference(o["angle"], center)
        if abs(d) < 35.0:
            continue
        if (
            not runs
            or i != runs[-1][-1] + 1
            or o["t"] - obs[runs[-1][-1]]["t"] > 16.0
            or abs(_axial_difference(o["angle"], obs[runs[-1][-1]]["angle"])) > 16.0
        ):
            runs.append([])
        runs[-1].append(i)
    for group in runs:
        if len(group) < 2:
            continue
        left, right = obs[group[0]]["t"], obs[group[-1]]["t"]
        before = [o for o in neutral if o["t"] < left]
        after = [o for o in neutral if o["t"] > right]
        # At least one observed end must have both witnesses and an independent
        # physical raw twist. Never treat a software reset as a handling time.
        moved = _axis_average([obs[i]["angle"] for i in group])[0]
        delta = _axial_difference(moved, center)
        op = [o for o in other_obs if left - 4 <= o["t"] <= right + 4]
        if not op or abs(_axis_average([o["angle"] for o in op])[0]) > 25.0:
            continue
        b = (
            _raw_transition(
                t, raw, other_raw, good, max(before[-1]["t"] - 2.0, left - 40.0), left + 2.0, delta
            )
            if before
            else None
        )
        a = (
            _raw_transition(
                t, raw, other_raw, good, right - 2.0, min(after[0]["t"] + 2.0, right + 40.0), -delta
            )
            if after
            else None
        )
        if (before and b is None) or (after and a is None) or (a is None and b is None):
            continue
        start = b[1] if b else 0
        stop = a[2] if a else len(t) - 1
        dwell0 = b[2] if b else start
        dwell1 = a[1] if a else stop
        if dwell0 >= dwell1:
            continue
        # Compare independent motion witnesses. Retain the flexion estimate as
        # the physical constraint; raw angular travel resolves transition timing.
        change[dwell0 : dwell1 + 1] = delta
        for match, sign in ((b, 1), (a, -1)):
            if match is None:
                continue
            _, i, j, tw, _ = match
            dq = Rotation.from_matrix(raw[i].T @ raw[i : j + 1]).as_quat()
            arc = np.degrees(np.unwrap(2 * np.arctan2(dq[:, 1], dq[:, 3])))
            f = np.clip(arc / tw, 0.0, 1.0)
            change[i : j + 1] = delta * (f if sign > 0 else 1.0 - f)
        events.append(
            dict(
                start_s=float(t[start]),
                end_s=float(t[stop]),
                correction_deg=float(delta),
                previous_axis_deg=float(center),
                moved_axis_deg=float(moved),
                witnesses=[obs[i] for i in group],
                observed_entry=None if not b else [float(t[b[1]]), float(t[b[2]]), b[3], b[4]],
                observed_exit=None if not a else [float(t[a[1]]), float(t[a[2]]), a[3], a[4]],
            )
        )
    return change, events


def infer_knee_twists(sess, aligned):
    """Output additional right-side local-Y corrections in degrees, native frames."""
    native_t = sess["t"]
    delta = np.zeros((len(native_t), 9))
    events = []
    for thigh, shin in ((3, 5), (4, 6)):
        if not np.all(sess["slot_present"][[thigh, shin]]):
            continue
        limits = [0]
        for sp in sess["rc_segments"][1:]:
            a = sp["s0"]
            local = geodesic_deg(sess["L_mount"][a - 1, [thigh, shin]], sess["L_mount"][a, [thigh, shin]])
            if sp.get("geometry_reset", False) or np.any(local > 5.0):
                limits.append(a)
        limits.append(len(native_t))
        for lo, hi in zip(limits, limits[1:]):
            if hi - lo < 20:
                continue
            stride = max(1, int(round(sess["fs_hz"] / 40.0)))
            fs = np.unique(np.r_[np.arange(lo, hi, stride), hi - 1])
            t = native_t[fs]
            R = aligned[fs][:, [thigh, shin]]
            # Raw rotations use one fixed local coordinate convention in this
            # measured gauge interval. World-yaw drift over a 2s spin is tiny.
            raw = sess["r_raw"][fs][:, [thigh, shin]] @ sess["L_mount"][lo, [thigh, shin]]
            valid = np.all(sess["fresh_raw"][fs][:, [thigh, shin]], axis=1) & ~sess["bad_global"][fs]
            obs = [_observations(t, R[:, k], R[:, 1 - k], valid) for k in (0, 1)]
            for k, slot in enumerate((thigh, shin)):
                d, ev = _one_board(t, raw[:, k], raw[:, 1 - k], valid, obs[k], obs[1 - k])
                if ev:
                    delta[lo:hi, slot] = np.interp(native_t[lo:hi], t, d)
                    events.extend([dict(tracker=int(slot), **e) for e in ev])
    return delta, events
