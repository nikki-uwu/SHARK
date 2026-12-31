"""Export Used samples and Offsets together from one unified_proportions_and_mounting fit.

Run with no arguments for the four offline clips, or pass recording IDs.
Intermediate masks and robust weights disappear as each calibration stage
finishes. We observe those returns locally during the ordinary solve. No
solver module, arguments, or return values are replaced, and no fit is rerun.
"""

import base64
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

sys.dont_write_bytecode = True
from viewer_pipeline import AM_IDS, DEFAULT_IDS, FINAL, HERE, RECORDINGS, VIEWER_CACHE_DIR, solve, solver_id

import numpy as np
import leg_evidence
import leg_mount_p8_adapter as p8
import r5_regimes_autoid as r5
import r7_coarse_search as r7
import r8_body_legs_solve as R8
import r9_arms_solve as r9
import r12_strap_offsets_obs as r12


def _fit_channels(details, robust):
    """Preserve outer sample weighting and the mean robust factor per vector."""
    result = {}
    for name, channel in details["channels"].items():
        start, stop = details["slices"][name]
        outer = channel["w_bal"]
        if len(outer):
            w = outer * robust[start:stop].reshape(len(outer), -1).mean(axis=1)
            result[name] = {"t": channel["t_s"], "w": w}
    return result


@contextmanager
def capture_evidence():
    """Observe this thread's fit, associating every R8 snapshot with its context.

    R10 and R11 can refit or discard whole solutions. The final context identity
    selects the surviving Pass 1, mounting and proportions snapshots together.
    """
    for module in (leg_evidence, p8, r5, r7, R8, r9, r12):
        if Path(module.__file__).resolve().parent != FINAL.resolve():
            raise ImportError(f"Unexpected SHARK source: {module.__file__}")
    trace = {"edges": {}, "offsets": {}, "fits": {}}

    def anchor(frame, value):
        fields = (
            "primary_cand fb_cand head_ok both_ok interior drop_035 "
            "tilt_035 yaw_r_035 body_om_035 lo hi"
        ).split()
        d = frame.f_locals
        trace["anchor"] = {k: d[k] for k in fields if k in d}

    def front(frame, value):
        d = frame.f_locals
        trace["front"] = {k: d[k] for k in ("calm_hmd", "keep", "joint", "w_calm", "primary") if k in d}

    def edge(frame, value):
        parent = frame.f_back
        if parent.f_code is r7.run_r7_coarse_search.__code__:
            d = parent.f_locals
            trace["edges"][value["edge"]] = {"idx": d["idx"][d["fin"]], "w": d["w"].copy()}

    def strap(frame, value):
        parent = frame.f_back
        if parent.f_code is r12._run_band2_strap_polish.__code__:
            d = parent.f_locals
            trace["offsets"][d["ename"]] = {
                "p": d["p"],
                "c": d["c"],
                "idx": d["idx"].copy(),
                "w": np.mean(d["w_tot"].reshape(-1, 3) ** 2, axis=1),
            }

    def knee(frame, value):
        parent = frame.f_back
        if parent.f_code is not p8.solve_leg_mounts_p8.__code__:
            return
        d = frame.f_locals
        caller = parent.f_locals
        state = trace["fits"].setdefault(id(caller["ctx"]), {})
        usable = value[1]["obs_dyn"] >= 1e-3
        zeros = np.zeros_like(d["t"])
        state.setdefault("p8", {})[caller["th"][0]] = {
            "t": d["t"],
            "vel": d["angular"] if usable else zeros,
            "plane": d["plane"] if usable else zeros,
            "valid": d["valid_clean"],
            "tilt": d["cosine"],
            "non_seated": d["non_seated"],
            "upright": (d["hip_clean"][:, 1, 1] > 0.55) & (d["th_clean"][:, 1, 1] > 0.25),
            "stand": d.get("ws", zeros),
        }

    def torso(frame, value):
        d = frame.f_locals
        if "gate_sag" not in d:
            return
        ctx = d["ctx"]
        if "PT_twist" not in (ctx.get("block_scales") or {}):
            return
        state = trace["fits"].setdefault(id(ctx), {})
        state["torso"] = {
            "t": ctx["t_L"],
            "twist": ctx["w_L_bal"],
            "sag": (d["gate_sag"] * ctx["sqrt_wL"]) ** 2,
        }

    def body(frame, value):
        d = frame.f_locals
        ctx = d["ctx"]
        blocks = ctx.get("block_scales") or {}
        if d["loss"] != "cauchy" or not ("SVF_*" in blocks or "R2_LEG_L" in blocks):
            return
        state = trace["fits"].setdefault(id(ctx), {})
        # The optimizer freezes outer weights for a whole call. A final step
        # inside xtol can be accepted without retaining its robust factors.
        robust = d["w"]
        if value[0] is not d["x"]:
            robust, _ = R8._irls_weights_and_cost(
                d["r_chk"],
                d["loss"],
                d["f_scale"],
                slices=d["slices"],
                iso_cauchy_svf=ctx["iso_cauchy_svf"],
                svf_outer_sw=d["svf_outer_sw"],
            )
        if "SVF_*" in blocks:
            state["pass1"] = ctx.get("_pass1_x_synced", value[0]).copy()
            state["dyn"] = _fit_channels(d["det"], robust)
        else:
            state["bones"] = _fit_channels(d["det"], robust)

    callbacks = {
        r5._select_stand_anchor_legacy.__code__: anchor,
        r7._estimate_psi_body0_and_yaw_travel.__code__: front,
        r7._solve_edge_s1_varpro.__code__: edge,
        R8._run_boxed_lm.__code__: body,
        R8._eval_torso_prior_block.__code__: torso,
        leg_evidence.static_fit.__code__: knee,
        r12._bartlett_lag2_inflation.__code__: strap,
    }

    def observe(frame, event, result):
        if event == "return" and result is not None:
            callback = callbacks.get(frame.f_code)
            if callback is not None:
                callback(frame, result)

    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        yield trace
    finally:
        sys.setprofile(previous)


def _snapshot(key, pipe):
    trace = pipe["_viewer_evidence"]
    ctx = pipe["r8_final"]["state_meta"]["ctx"]
    state = trace["fits"][id(ctx)]
    path = RECORDINGS[key]
    with path.open("rb") as stream:
        file_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    z = dict(
        state,
        meta=trace,
        edges=trace["edges"],
        recording=path.name,
        file_sha=file_sha,
        am=key in AM_IDS,
        masks=pipe["r10"]["segment_mask"] or {},
        ctx=ctx,
        signals=pipe["copies"],
        glides=pipe.get("ctrl_fault_mask") or {},
        arms={},
        recovery={},
        straps=pipe["r12"]["straps"],
    )
    z.update({k: pipe[k] for k in ("r5", "r6", "r7", "t_grid_s")})
    z["accel_bias"] = {
        slot: {
            "applied_y": float(v.get("applied_y", 0.0)),
            "xyz": [float(x) if x is not None and np.isfinite(x) else None for x in v["xyz"]],
            "reason": str(v.get("reason", "")),
        }
        for slot, v in (pipe.get("accel_bias") or {}).items()
    }
    for side in "LR":
        arm = pipe["r9_final"].get(side)
        if not arm or not arm.get("solved"):
            continue
        z["recovery"][side] = arm["recovery_excluded_grid"]
        out = arm["residuals"]
        robust, _ = r9._irls_weights_and_cost(out["vector"], "cauchy", 2.5, slices=out["slices"])
        z["arms"].update(_fit_channels(out, robust))
    return z


SLOT = {
    "HEAD": "Headset",
    "CHEST": "Chest",
    "WAIST": "Waist",
    "HIP": "Hip",
    "L_TH": "L upper leg",
    "R_TH": "R upper leg",
    "L_SH": "L ankle",
    "R_SH": "R ankle",
    "L_UA": "L upper arm",
    "R_UA": "R upper arm",
    "L_CTRL": "L controller",
    "R_CTRL": "R controller",
}


def pair(a, b):
    return SLOT[a] + " \u00b7 " + SLOT[b]


def packed(x, dt):
    return base64.b64encode(np.ascontiguousarray(x, dtype=dt)).decode("ascii")


def _evidence(z):
    r = z["r5"]
    m = z["r6"]["band_masks"]["masks"]
    g = z["signals"]
    t = z["t_grid_s"]
    n = len(t)
    seg = z["masks"]
    x = z["ctx"]
    sa = r["stand_anchor"]
    q = z["r7"]["yaw_stats"]
    am = z["am"]
    assert np.allclose(t, np.arange(n) / 100, rtol=0, atol=1.0e-9)
    reasons = (
        [
            "Used",
            "Between 50 Hz samples",
            "Measurement unavailable",
            "Bridged sample",
            "Filter edge or short run",
            "Derivative unsafe",
            "Optical reacquisition guard",
            "R10 rejected this fit interval",
            "R9 excluded controller recovery or a gap",
            "Controller lost tracking or gliding back",
        ]
        + [v + " unavailable" for v in SLOT.values()]
        + [
            "Hip bridged",
            "Controller bridged",
            "No observed upper arm",
            "No shared healthy leg chain",
            "Arm acceleration needs both derivatives",
            "R10 rejected a sensor in this pair",
            "R10 rejected this arm",
            "R10 rejected this leg",
            "R10 rejected this acceleration pair",
            "Headset or body reference unavailable",
        ]
    )
    assert len(reasons) == 32

    def reason(msg):
        if msg not in reasons:
            reasons.append(msg)
        return reasons.index(msg)

    def why(msg):
        return np.full(n, reason(msg) if isinstance(msg, str) else msg, dtype=np.uint8)

    def mark(a, idx, text):
        a[idx] = reason(text) if isinstance(text, str) else text

    def gate(b, ss, der=False, default="No usable weight for this pose", late=False, extra=()):
        a = why(default)
        for s in reversed(ss):
            v = m[b][s]
            o = g[b][s]
            if der:
                mark(a, ~v["deriv_ok"], 5)
            mark(a, ~v["obs_ok"], 2)
            mark(a, ~v["filt_ok"], 4)
            mark(a, o["bridged_mask"], 22 if s == "HIP" else 23 if "CTRL" in s else 3)
            mark(a, ~o["chunk_ok"], 10 + list(SLOT).index(s))
        if late:
            for s in ss:
                if s in seg:
                    mark(a, ~seg[s], 27)
            for k in extra:
                if k in seg:
                    mark(
                        a,
                        ~seg[k],
                        (
                            28
                            if k.startswith("ARM_")
                            else 30 if k.startswith("SVF_") else 29 if "LEG_" in k else 7
                        ),
                    )
        return a

    def grid(ts):
        return np.rint(ts * 100).astype(int)

    def full(ts, y, fill=0.0):
        a = np.full(n, fill, dtype=float)
        a[grid(ts)] = y
        return a

    def pick(mask):
        return mask.astype(float)

    y = dict(
        source="SHARK v4.0 - unified_proportions_and_mounting",
        source_id=solver_id(),
        recording=z["recording"],
        file_sha256=z["file_sha"],
        mode="Auto-Mount" if am else "Setup",
        t0=float(t[0]),
        dt=0.01,
        n=n,
        stand=dict(
            i0=int(sa["i0"]), t0_s=float(sa["t0_s"]), clean_t0_s=float(r["stand_anchor_clean"]["t0_s"])
        ),
        front=dict(
            source=q["forward_seed_source"],
            reason=q["forward_seed_reason"],
            n_shared=int(q["bend_shared_samples"]),
            angle_deg=float(q["psi_body0_deg"]),
            gaze_deg=float(q["gaze_seed_deg"]),
        ),
        accel_bias=z.get("accel_bias", {}),
        reasons=reasons,
        groups=[],
    )

    def group(id, title):
        rows = []
        y["groups"].append(dict(id=id, title=title, rows=rows))
        return rows

    def add(id, title, slot, purpose, w, src, kind="weight", hz=100, units="weight"):
        a = src.copy()
        v = np.asarray(w, dtype=float)
        assert len(v) == n and len(a) == n and not np.isinf(v).any() and not np.any(v < 0), (
            id,
            len(v),
            len(a),
        )
        a[v > 0] = 0
        a[np.isnan(v)] = 1
        assert np.all((v > 0) == (a == 0)) and np.all(np.isnan(v) == (a == 1)), id
        vf = v.astype("<f4")
        assert not np.any((v > 0) & (vf == 0)), id
        rows.append(
            dict(
                id=id,
                title=title,
                slot=slot,
                purpose=purpose,
                kind=kind,
                hz=hz,
                units=units,
                w=packed(vf, "<f4"),
                why=packed(a, "u1"),
                max=float(np.nanmax(vf)) if np.isfinite(vf).any() else 0.0,
                used=int(np.sum(v > 0)),
            )
        )

    rows = group("reference", "R5 \u00b7 Standing reference")
    sel = z["meta"]["anchor"]
    a = why("Outside calm standing criteria")
    for lab, mask in [
        ("Body moving", sel["body_om_035"] > 12),
        ("Head turning", sel["yaw_r_035"] > 10),
        ("Head tilted", sel["tilt_035"] > 22),
        ("Below standing height", sel["drop_035"] > 0.10),
        ("At recording boundary", ~sel["interior"]),
        (31, ~sel["both_ok"]),
    ]:
        mark(a, mask, lab)
    candidates = sel["fb_cand"] if sa["used_fallback"] else sel["primary_cand"]
    add(
        "stand_candidates",
        "Standing candidates",
        "HEAD",
        "R5 scores eligible instants. The lowest cost sets the reference.",
        np.where(candidates, sa["anchor_score_ts"], 0.0),
        a,
        "score",
        units="score",
    )
    add(
        "stand_tick",
        "Calibration reference",
        "HEAD",
        "The R5 reference instant for standing height and gaze. R8 estimates upright tilt separately.",
        pick(np.arange(n) == sa["i0"]),
        why("Outside the selected reference instant"),
        "mask",
        units="selected",
    )
    ok = sel["head_ok"] & (np.arange(n) >= sel["lo"]) & (np.arange(n) < sel["hi"])
    add(
        "stand_yaw",
        "Standing gaze",
        "HEAD",
        "Observed yaw samples enter the circular mean around the calibration reference.",
        pick(ok) / max(1, ok.sum()),
        why("Outside the standing yaw average"),
    )
    for side in "LR":
        add(
            "planted_" + side,
            side + " ankle \u00b7 planted",
            side + "_SH",
            "Original R5 input to calibration. The later pivot and floor tests use separate weights.",
            r["planted_" + side + "_w"],
            gate("strap_4_2hz", [side + "_SH"], False, "No planted support"),
            "score",
            units="score",
        )
    rows = group("pose", "R6 \u00b7 Pose balance")
    clouds = z["r6"]["subsystems"]
    active_imus = set(x["slot_idx"])
    spine = ["CHEST", "WAIST", "HIP"] if "WAIST" in active_imus else ["CHEST", "HIP"]
    for name, lab, slot, b, ss in [
        ("lower", "Lower body", "HIP", "geom", ["HEAD", "CHEST", "HIP"]),
        ("head", "Head and chest", "HEAD", "geom", ["HEAD", "CHEST"]),
        ("arm_L", "L arm", "L_CTRL", "geom", ["HEAD", "L_UA", "L_CTRL"]),
        ("arm_R", "R arm", "R_CTRL", "geom", ["HEAD", "R_UA", "R_CTRL"]),
        ("svf_body", "Body acceleration", "HIP", "body_3_5hz", ["HEAD", "CHEST", "HIP"]),
        ("strap", "Sensor offsets", "HIP", "strap_4_2hz", ["HIP"]),
    ]:
        if name not in clouds or (name.startswith("arm") and ss[1] not in active_imus):
            continue
        a = gate(
            b,
            ss,
            False,
            (
                6
                if name.startswith("arm")
                else "No quiet-body support" if name == "head" else "No eligible shared pose"
            ),
        )
        if name == "lower":
            ok = m["geom"]
            both = (ok["L_TH"]["obs_ok"] & ok["L_SH"]["obs_ok"]) | (
                ok["R_TH"]["obs_ok"] & ok["R_SH"]["obs_ok"]
            )
            mark(a, ~both, 25)
        add(
            "pose_" + name,
            lab,
            slot,
            "Pose balance before later checks. Repeated poses share influence.",
            clouds[name]["w_bal"],
            a,
        )
    rows = group("front", "R7 \u00b7 Body front")
    f = z["meta"]["front"]
    sel = f.get("keep", np.zeros(n, bool))
    assert sel.sum() == q["bend_shared_samples"]
    a = gate("geom", ["HEAD", "CHEST", "L_TH", "R_TH"], False, "Outside the shared forward bend")
    for label, bad in [
        ("Turning during the bend", r["chest_sag_guard_w"] <= 0.5),
        ("Too little bend", r["bend_exc_w"] <= 0.5),
        ("Insufficient height drop", r["diagnostics"]["drop_frac"] <= 0.10),
        ("Possibly seated", r["non_seated_w"] <= 0.5),
    ]:
        mark(a, bad & f.get("joint", np.zeros(n, bool)), label)
    bend_used = q["forward_seed_source"] == "corroborated_bend"
    if not bend_used:
        mark(a, sel, "Shared bend did not establish body front")
        sel = np.zeros(n, bool)
    add(
        "front_bend",
        "Forward bend",
        "CHEST",
        "Shared chest and upper-leg bends used to set body front.",
        pick(sel),
        a,
        "mask",
        units="selected",
    )
    gaze = np.zeros(n)
    if "w_calm" in f:
        gaze[f["calm_hmd"]] = f["w_calm"]
    add(
        "front_gaze",
        "Quiet gaze \u00b7 alternate" if bend_used else "Quiet gaze",
        "HEAD",
        "Weights for quiet gaze. Used only if the shared bend is unavailable.",
        gaze,
        gate("geom", ["HEAD", f.get("primary", "HIP")], False, "Head turning or torso tilted"),
    )
    rows = group("heading", "R7 \u00b7 Heading pairs")
    for k, o in z["r7"]["edges_by_name"].items():
        a, b = o["sa"], o["sb"]
        band = o["band"]
        j = z["edges"][k]
        wt = np.zeros(n)
        wt[j["idx"]] = j["w"]
        assert (wt > 0).sum() == o["n_samples"] and np.isclose(wt.sum(), 1)
        role = "Room alignment" if o["is_optical_anchor"] else "Relative heading"
        add(
            "yaw_" + a + "_" + b,
            pair(a, b),
            b,
            role + " from matched accelerations. Each pair fits both sensor offsets together.",
            wt,
            gate(band, [a, b], True, "No positive pair weight"),
            units="share",
        )
    rows = group("dynamics", "R8 \u00b7 Joint acceleration")
    s_pairs = [
        ("HEAD", "CHEST"),
        ("CHEST", "HIP"),
        ("CHEST", "WAIST"),
        ("WAIST", "HIP"),
        ("HIP", "L_TH"),
        ("HIP", "R_TH"),
        ("L_TH", "L_SH"),
        ("R_TH", "R_SH"),
    ]
    for a, b in s_pairs:
        k = "SVF_" + a + "_" + b
        o = z["dyn"].get(k)
        if o is None:
            continue
        add(
            "dyn_" + a + "_" + b,
            pair(a, b),
            b,
            "Joint acceleration agreement for heading and lever arms in the dynamics pass.",
            full(o["t"], o["w"]),
            gate("body_3_5hz", [a, b], True, "No active dynamic comparison", True, [k]),
        )
    rows = group("torso", "R8 \u00b7 Torso mounting")
    torso = z["torso"]
    okL = gate("geom", ["HEAD", *spine], False, "No shared lower-body pose", True)
    add(
        "torso_twist",
        "Relative twist",
        "CHEST",
        "Pose factor for the torso twist constraint, before robust loss.",
        full(torso["t"], torso["twist"]),
        okL,
    )
    a = okL.copy()
    mark(a, grid(torso["t"]), "Not enough chest tilt or bend consistency")
    add(
        "torso_sag",
        "Forward tilt",
        "CHEST",
        "Forward tilt after upright, chest tilt and turn checks, before robust loss.",
        full(torso["t"], torso["sag"]),
        a,
    )
    rows = group("knees", "R8 \u00b7 Knee mounting")
    for side, d in (z.get("p8") or {}).items():
        ix = grid(d["t"])
        th = side + "_TH"
        sh = side + "_SH"
        v = gate("geom", ["HIP", th, sh], False, "Insufficient knee movement", True)
        mark(v, ix[d["non_seated"] <= 0.5], "Possibly seated")
        mark(v, ix[d["valid"] & ~d["upright"]], "Hip or upper leg outside upright range")
        mark(
            v,
            ix[d["valid"] & d["upright"] & (d["tilt"] >= np.cos(np.radians(10)))],
            "Knee nearly straight",
        )
        mark(v, ix[d["valid"] & d["upright"] & (d["tilt"] <= 0)], "Knee beyond usable flexion")
        add(
            "knee_plane_" + side,
            side + " knee \u00b7 bend plane",
            th,
            "Input to the bend-plane fit at 50 Hz, before its orientation guard and robust loss.",
            full(d["t"], d["plane"], np.nan),
            v,
            hz=50,
        )
        va = v.copy()
        mark(va, ix[(d["plane"] > 0) & (d["vel"] == 0)], "No usable flexion velocity")
        add(
            "knee_vel_" + side,
            side + " knee \u00b7 angular axis",
            sh,
            "Relative leg rotation during knee flexion at 50 Hz, before robust loss.",
            full(d["t"], d["vel"], np.nan),
            va,
            hz=50,
        )
        ws = d["stand"]
        add(
            "knee_stand_" + side,
            side + " leg \u00b7 upright",
            th,
            "Near-upright, still legs supply a gravity reference for the mounting fit.",
            full(d["t"], ws, np.nan),
            gate(
                "geom",
                ["HIP", "CHEST", "L_TH", "L_SH", "R_TH", "R_SH"],
                False,
                "Legs moving or not upright together",
                True,
            ),
            hz=50,
        )
    rows = group("legs", "R8 \u00b7 Ankle and floor")
    for side in "LR":
        slot = side + "_SH"
        th = side + "_TH"
        for typ, tag, title, purpose in [
            (
                "R2_LEG_",
                "pivot",
                "fixed pivot",
                "Horizontal ankle motion within a planted interval. Effective planted support must exceed 0.15.",
            ),
            (
                "R3_FLOOR_",
                "floor",
                "floor",
                "Vertical sole height against the shared floor. Support falls continuously.",
            ),
        ]:
            k = typ + side
            o = z["bones"][k]
            a = gate(
                "geom",
                ["HEAD", *spine, th, slot],
                False,
                "No shared lower-body pose",
                True,
                ["LEG_" + side, k],
            )
            if tag == "pivot":
                ok = (
                    (x["planted_" + side + "_L"] <= 0.15)
                    & x["leg_" + side + "_mask"]
                    & x["pivot_" + side + "_mask"]
                )
                mark(a, x["idx_L"][ok], "Planted support at or below 0.15")
            else:
                mark(a, x["idx_L"][x["floor_" + side + "_mask"]], "No floor support")
            add(
                "fit_" + tag + "_" + side,
                side + " ankle \u00b7 " + title,
                slot,
                purpose,
                full(o["t"], o["w"]),
                a,
            )
    if not am:
        o = z["bones"]["R1_HEAD"]
        a = gate("geom", ["HEAD", "CHEST"], False, "No quiet head pose", True, ["R1_HEAD"])
        mark(a, x["idx_H"][x["head_ep"] < 0], "Outside a quiet supported episode")
        add(
            "fit_neck",
            "Stationary neck",
            "HEAD",
            "Neck position in a quiet, supported episode. Moving neck acceleration is a separate fit.",
            full(o["t"], o["w"]),
            a,
        )
        o = z["bones"]["SVF_HEAD_CHEST"]
        add(
            "fit_head",
            "Head offset",
            "HEAD",
            "Headset-to-neck offset and chest lever arm in the proportions fit.",
            full(o["t"], o["w"]),
            gate(
                "body_3_5hz",
                ["HEAD", "CHEST"],
                True,
                "No active offset comparison",
                True,
                ["SVF_HEAD_CHEST"],
            ),
        )
    rows = group("elbows", "R9 \u00b7 Elbow fit")
    for side in "LR":
        k = "ARM_" + side
        u = side + "_UA"
        ct = side + "_CTRL"
        ss = ["HEAD", "CHEST", u, ct]
        for suffix, tag, title, purpose in [
            (
                "",
                "pose",
                "position",
                "Elbow position from shoulder and controller. Estimates the grip offset jointly.",
            ),
            ("_CHA", "accel", "acceleration", "Elbow acceleration from the matched 1.5 Hz signals."),
            (
                "_CARRY",
                "axis",
                "carrying angle",
                "Angular velocity about the elbow carrying axis. Requires usable controller rotation.",
            ),
        ]:
            o = z["arms"].get(k + suffix)
            if o is None:
                continue
            a = gate("geom", ss, False, "No eligible arm pose", True, [k])
            mark(a, (clouds["arm_" + side]["w_bal"] == 0) & (a >= 32), 6)
            if suffix:
                b = "arm_1_5hz" if suffix == "_CHA" else "geom"
                aa = gate(
                    b,
                    ss if suffix == "_CHA" else [u, ct],
                    True,
                    (
                        "Elbow nearly straight or carrying axis unavailable"
                        if suffix == "_CARRY"
                        else "No eligible elbow acceleration"
                    ),
                    True,
                    [k],
                )
                mark(
                    a,
                    (a >= 32) & (aa >= 32),
                    (
                        "No eligible elbow acceleration"
                        if suffix == "_CHA"
                        else "Elbow nearly straight or carrying axis unavailable"
                    ),
                )
                mask = (a >= 32) & (aa < 32)
                a[mask] = aa[mask]
            mark(a, z["recovery"][side], 8)
            if ct in z["glides"]:
                mark(a, ~z["glides"][ct], 9)
            add(
                "arm_" + tag + "_" + side,
                side + " elbow \u00b7 " + title,
                ct,
                purpose,
                full(o["t"], o["w"]),
                a,
            )
    rows = group("offsets", "R12 \u00b7 Sensor offsets")
    for name, o in z["meta"]["offsets"].items():
        a, b = o["p"], o["c"]
        wt = np.zeros(n)
        wt[o["idx"]] = o["w"]
        assert len(o["idx"]) == z["straps"][name]["n_samples"]
        add(
            "offset_" + name,
            pair(a, b),
            b,
            "Both sensor offsets share this 4.2 Hz joint fit. Final robust precision averaged over XYZ.",
            wt,
            gate("strap_4_2hz", [a, b], True, "No usable offset weight", True, ["SVF_" + name]),
            units="precision",
        )
    assert len(reasons) < 256
    y["groups"] = [g for g in y["groups"] if g["rows"]]
    return y


def xyz(v, active, n):
    grid = np.full((n, 3), np.nan, dtype="<f4")
    grid[active] = v
    return [base64.b64encode(col.tobytes()).decode("ascii") for col in grid.T]


def plane_cloud(n, side, ix, thigh, ankle, paired, plane, angular):
    """Direct projections of the final V2 mounting at its 50 Hz instants.

    The normal of each fitted plane is the local X axis of the fixed
    segment. No second plane is fitted for display.
    """
    T = thigh.transpose(0, 2, 1) @ ankle
    # T maps ankle coordinates into thigh coordinates (+Y points up the bone).
    # With thigh fixed, watch -T[:,1]. With ankle fixed, watch T.T[:,1].
    inward = 1. if side == "L" else -1.
    valid = paired & np.isfinite(T).all(axis=(1, 2))
    weight = np.where(T[:, 2, 1] < leg_evidence.BACK_HEMISPHERE_MAX_R21, plane, 0.)

    def trace(x):
        y = np.full(n, np.nan, dtype="<f4")
        y[ix[valid]] = x[valid]
        return packed(y, "<f4")

    return dict(back=trace(-T[:, 2, 1]), up=trace(-T[:, 1, 1]),
                inward=trace(-inward * T[:, 0, 1]), reverseBack=trace(T[:, 1, 2]),
                reverseInward=trace(inward * T[:, 1, 0]),
                planeWeight=trace(weight), axisWeight=trace(angular))


def knee_analysis(pipe, side, active, upper, lower):
    """Display the radial check across 10 Hz, 20 Hz, and raw 100 Hz without refitting.

    Each tuple holds the board-to-knee vector from Pass 1 and its heading
    correction on the same ticks as Offsets. Only the sign and the angle
    chart use the later bone mounting.
    """
    from r3_filter_bank import _apply_sos_chunked, _build_band_sos, d2_uniform_chunked

    t = pipe["t_grid_s"]
    dt = float(t[1] - t[0])

    def tracker_band(slot, lever, heading, sos, cutoff_hz):
        g = pipe["copies"]["geom"][slot]
        # Linear filter and constant lever multiplication commute. Differentiate
        # the filtered vector before normalizing, exactly as for R_lin @ u.
        pair = np.column_stack((g["R_lin"] @ lever, g["lin_acc"]))
        f = pair if sos is None else _apply_sos_chunked(pair, g["chunk_ok"], sos, cutoff_hz)
        v = f[:, :3]
        length = np.linalg.norm(v, axis=1, keepdims=True)
        direction = np.divide(v, length, out=np.full_like(v, np.nan), where=length > 1e-10)
        speed = np.linalg.norm(np.gradient(direction, dt, axis=0), axis=1)
        correction = d2_uniform_chunked(v, g["chunk_ok"], dt)

        def world(a):
            return R8._rot_y_vec_batch(heading, a[active])

        return (world(f[:, 3:]), world(f[:, 3:] + correction),
                world(direction), speed[active])

    def slot_bone(slot):
        g = pipe["copies"]["geom"][slot]
        right, yaw, stand = r12._get_slot_world_transform(pipe, pipe["r8_final"], None, slot)
        return R8._rot_y_mat_batch(yaw, g["R_so3"] @ stand.T @ right), g["chunk_ok"]

    def filter_so3(R_seq, chunk_ok, sos, cutoff_hz):
        if sos is None:
            return R_seq
        flat = R_seq.reshape(len(R_seq), 9)
        Rf = _apply_sos_chunked(flat, chunk_ok, sos, cutoff_hz).reshape(len(R_seq), 3, 3)
        fin = np.all(np.isfinite(Rf), axis=(1, 2))
        out = np.full_like(Rf, np.nan)
        if np.any(fin):
            U, _, Vt = np.linalg.svd(Rf[fin])
            det = np.linalg.det(U @ Vt)
            neg = det < 0.0
            if np.any(neg):
                U[neg, :, -1] *= -1.0
            out[fin] = U @ Vt
        return out

    thigh_raw, chunk_th = slot_bone(side + "_TH")
    ankle_raw, chunk_an = slot_bone(side + "_SH")
    inward = -1. if side == "L" else 1.

    def trace(values):
        a = np.full(len(t), np.nan, dtype="<f4")
        a[active] = values
        return packed(a, "<f4")

    # Compute bend-direction sign once at 10 Hz so raw 100 Hz speed plots do not
    # flicker across zero near bend turnarounds.
    sos_10 = _build_band_sos("svf4", 10.)
    thigh_10 = filter_so3(thigh_raw, chunk_th, sos_10, 10.)
    ankle_10 = filter_so3(ankle_raw, chunk_an, sos_10, 10.)
    T_10 = thigh_10.transpose(0, 2, 1) @ ankle_10
    bend_10 = np.arctan2(-T_10[:, 2, 1], T_10[:, 1, 1])
    change = np.gradient(np.unwrap(bend_10))[active]
    sign = np.where(change < 0, -1., 1.)

    def build_band(cutoff_hz, thigh_b=None, ankle_b=None, T_b=None, bend_b=None):
        sos = None if cutoff_hz is None else _build_band_sos("svf4", cutoff_hz)
        if thigh_b is None:
            thigh_b = filter_so3(thigh_raw, chunk_th, sos, cutoff_hz)
        if ankle_b is None:
            ankle_b = filter_so3(ankle_raw, chunk_an, sos, cutoff_hz)
        if T_b is None:
            # In the thigh frame T = Rx(-bend) Rz(-out-of-plane) Ry(twist).
            # The lower leg's Y direction is invariant to the final axial rotation.
            T_b = thigh_b.transpose(0, 2, 1) @ ankle_b
        if bend_b is None:
            bend_b = np.arctan2(-T_b[:, 2, 1], T_b[:, 1, 1])
        rel_b = T_b[active]
        a_th, knee_th, n_th, speed_th = tracker_band(side + "_TH", *upper, sos, cutoff_hz)
        a_an, knee_an, n_an, speed_an = tracker_band(side + "_SH", *lower, sos, cutoff_hz)
        return {
            "ankleSpeed": trace(sign * speed_an),
            "thighSpeed": trace(sign * speed_th),
            "ankleInward": trace(np.sum((a_an - knee_th) * n_an, axis=1)),
            "thighInward": trace(np.sum((a_th - knee_an) * n_th, axis=1)),
            "bend": trace(np.degrees(bend_b[active])),
            "plane": trace(inward * np.degrees(np.arcsin(np.clip(rel_b[:, 0, 1], -1., 1.)))),
            "twist": trace(inward * np.degrees(np.arctan2(rel_b[:, 0, 2], rel_b[:, 0, 0]))),
        }

    bands = {
        "10": build_band(10., thigh_10, ankle_10, T_10, bend_10),
        "20": build_band(20.),
        "full": build_band(None),
    }
    b10 = bands["10"]

    return {
        "ankleSpeed": b10["ankleSpeed"],
        "thighSpeed": b10["thighSpeed"],
        "ankleInward": b10["ankleInward"],
        "thighInward": b10["thighInward"],
        "bend": b10["bend"],
        "plane": b10["plane"],
        "twist": b10["twist"],
        "bands": bands,
    }


def project(ctx, x, side, row, n, pipe):
    th, sh = side + "_TH", side + "_SH"
    im = ctx["idx_map"]
    start, stop = im["u_slices"][th, sh]
    right = R8._compute_r_right(ctx, x)
    use = ctx["edge_obs_S"][th, sh] & (ctx["w_S_unif"] > 0)
    active = ctx["idx_S"][use]

    def transport(slot, lever):
        # Same transforms as R8._eval_svf_edge. kt_S contains the unprojected
        # 3.5 Hz matrix second derivative times the standing rotation transpose.
        i = ctx["slot_idx"][slot]
        theta = x[im["phi_start"] + i] - R8._eval_drift(ctx, i, ctx["b_S"], x)
        v = right[slot] @ lever
        correction = ctx["kt_S"][slot][use] @ v
        knee = R8._rot_y_vec_batch(theta[use], ctx["a_S"][slot][use] + correction)
        local_lever = ctx["R_stand"][slot].T @ v
        return knee, theta[use], correction, local_lever

    upper_u = x[start : start + 3]
    lower_u = x[start + 3 : stop]
    upper, upper_yaw, _, upper_lever = transport(th, upper_u)
    lower, yaw, correction, lower_lever = transport(sh, lower_u)
    upper_ankle = R8._rot_y_vec_batch(-yaw, upper)
    lower_ankle = R8._rot_y_vec_batch(-yaw, lower)
    by_th = float(ctx.get("imu_y_bias_mps2", {}).get(th, 0.0))
    by_sh = float(ctx.get("imu_y_bias_mps2", {}).get(sh, 0.0))
    prediction = upper_ankle - correction
    # pipeline_r1_r4.py already subtracts applied_y from 100 Hz lin_acc before
    # R3 filtering, so ctx["a_S"], body_3_5hz, prediction, and both knee
    # estimates are already Y-bias-compensated and satisfy:
    # Body_3_5Hz_comp - anklePred == residual == kneeLowerAnkle - kneeUpperAnkle.
    traces = {
        "kneeUpper": upper,
        "kneeLower": lower,
        "worldResidual": upper - lower,
        "kneeUpperAnkle": upper_ankle,
        "kneeLowerAnkle": lower_ankle,
        "anklePred": prediction,
        "residual": ctx["a_S"][sh][use] - prediction,
    }
    # Keep both tabs on identical used ticks and check the measured-predicted
    # identity in the ankle frame before reducing the traces to float32.
    w = np.frombuffer(base64.b64decode(row["w"]), "<f4")
    if not np.array_equal(active, np.flatnonzero(w > 0)):
        raise ValueError(f"{side} knee Pass 1 mask disagrees with sample weights")
    if not np.allclose(lower_ankle - upper_ankle, traces["residual"], atol=1e-10):
        raise ValueError(f"Incorrect knee acceleration in {side} ankle frame")
    return {
        **{k: row[k] for k in ("w", "why", "max")},
        "analysis": knee_analysis(pipe, side, active, (upper_lever, upper_yaw), (lower_lever, yaw)),
        "upperLever_m": upper_lever.tolist(),
        "lowerLever_m": lower_lever.tolist(),
        "upperBoneLever_m": upper_u.tolist(),
        "lowerBoneLever_m": lower_u.tolist(),
        "upperYBias_mps2": by_th,
        "lowerYBias_mps2": by_sh,
        **{k: xyz(v, active, n) for k, v in traces.items()},
    }


def sensitivity(data, side, w64):
    """RMS 3D response to six separate 1 cm shifts, on accepted Pass 1 ticks.

    This preserves the expression from gpt_knee_transfer_20261228/plot.py.
    The fit weight cancels algebraically. It supplies the existing active mask.
    """
    from r3_filter_bank import d2_uniform_chunked

    body = data["copies"]["body_3_5hz"]

    def curvature(part):
        s = body[side + "_" + part]
        return d2_uniform_chunked(s["R_lin"], s["chunk_ok"], dt=0.01)

    A, B = curvature("TH"), curvature("SH")
    w = np.frombuffer(base64.b64decode(w64), "<f4")
    active = w > 0
    se = (np.linalg.norm(A, axis=(1, 2)) ** 2 + np.linalg.norm(B, axis=(1, 2)) ** 2) * w
    effect = 0.01 * np.sqrt(np.divide(se, 6 * w, out=np.zeros_like(se), where=active))
    effect[~active] = np.nan
    return base64.b64encode(effect.astype("<f4").tobytes()).decode("ascii")


def _write(path, variable, key, payload):
    js = f"window.{variable}"
    data = json.dumps(payload, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    text = f"{js}={js}||{{}};\n{js}[{json.dumps(key)}]={data};\n"
    pending = path.with_suffix(".pending")
    pending.write_text(text, encoding="ascii", newline="\n")
    pending.replace(path)


def export_for_viewer(key, pipe, out_dir):
    """Write all weights, reasons and matched Pass 1 knee traces on the same grid."""
    snapshot = _snapshot(key, pipe)
    evidence = _evidence(snapshot)
    rows = {r["id"]: r for group in evidence["groups"] for r in group["rows"]}
    offsets = {k: evidence[k] for k in ("n", "dt", "t0", "source", "source_id", "reasons")}
    cache = snapshot["ctx"].get("_p8_cache")
    ix = cache["idx50"] if cache is not None else None
    rotations = R8.compute_body_fk(pipe, pipe["r8_final"])["R_world"]
    x_p1 = snapshot["ctx"].get("_pass1_x_synced", snapshot["pass1"])
    for side in "LR":
        th, sh = side + "_TH", side + "_SH"
        row_key = f"dyn_{th}_{sh}"
        if row_key in rows:
            row = rows[row_key]
        else:
            ctx_e = snapshot["ctx"]
            use = ctx_e["edge_obs_S"][th, sh] & (ctx_e["w_S_unif"] > 0)
            w_syn = np.zeros(evidence["n"], dtype=np.float64)
            w_syn[ctx_e["idx_S"][use]] = ctx_e["w_S_unif"][use]
            row = {
                "w": packed(w_syn.astype("<f4"), "<f4"),
                "why": packed(np.where(w_syn > 0, 0, 1).astype("u1"), "u1"),
                "max": float(np.max(w_syn)) if np.any(w_syn > 0) else 0.0,
            }
        result = project(snapshot["ctx"], x_p1, side, row, evidence["n"], pipe)
        p8_map = snapshot.get("p8") or {}
        if cache is not None and side in p8_map:
            leg = p8_map[side]
            paired = (cache["clean_full"][th] & cache["clean_full"][sh])[ix]
            result["planeFit"] = plane_cloud(evidence["n"], side, ix,
                rotations[th][ix], rotations[sh][ix], paired, leg["plane"], leg["vel"])
        else:
            result["planeFit"] = None
        result["sensitivity"] = sensitivity(pipe, side, row["w"])
        offsets[side] = result
    directory = Path(out_dir) / "data"
    directory.mkdir(exist_ok=True, parents=True)
    _write(directory / f"{key}.evidence.js", "SHARK_EVIDENCE", key, evidence)
    _write(directory / f"{key}.offsets.js", "SHARK_OFFSETS", key, offsets)


def _export(args):
    key, out_dir = args
    export_for_viewer(key, solve(key, capture=True), out_dir)
    print(f"{key}: Used samples and Offsets saved -> {Path(out_dir) / 'data'}", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--export", action="store_true", help="Compatibility flag for isolated viewer export")
    ap.add_argument("--out-dir", type=str, default=str(VIEWER_CACHE_DIR))
    ns = ap.parse_args()
    ids = list(dict.fromkeys(ns.ids or DEFAULT_IDS))
    if any(key not in RECORDINGS for key in ids):
        raise SystemExit("Expected Setup or default recording IDs: " + ", ".join(RECORDINGS))
    out_dir = Path(ns.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=max(1, len(ids))) as pool:
        list(pool.map(_export, [(k, str(out_dir)) for k in ids]))
