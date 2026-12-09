"""Unified timeline label loader, artifact mask builder, and validator.

Shared stdlib + numpy-only contract for SHARK continuous regression gates,
replay comparison, and dataset curation (`etalon/timelines/*.timeline.json`).
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TIMELINES_DIR = REPO_ROOT / "etalon" / "timelines"
DEFAULT_EVAL_WINDOWS_PATH = REPO_ROOT / "etalon" / "eval_windows_dec8_and_backfill.json"

SLOT_NAMES = ("HIP", "WAIST", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH", "L_UA", "R_UA")
VALID_POLICIES = (
    "exclude_clean_curve",
    "score_recovery",
    "score_rejection",
    "score_recognition",
)

_POLICY_TO_CLASSIFICATION = (
    ("exclude_clean_curve", "labeled_artifact"),
    ("score_recovery", "recovery"),
    ("score_rejection", "rejection"),
    ("score_recognition", "recognition"),
)

_SLOT_ALIASES: dict[str, int] = {
    # 0: HIP
    "HIP": 0,
    "PELVIS": 0,
    # 1: WAIST
    "WAIST": 1,
    # 2: CHEST
    "CHEST": 2,
    "UPPER_CHEST": 2,
    # 3: L_TH
    "L_TH": 3,
    "L_THIGH": 3,
    "LEFT_THIGH": 3,
    "L_UPPER_LEG": 3,
    "LEFT_UPPER_LEG": 3,
    "LTH": 3,
    # 4: R_TH
    "R_TH": 4,
    "R_THIGH": 4,
    "RIGHT_THIGH": 4,
    "R_UPPER_LEG": 4,
    "RIGHT_UPPER_LEG": 4,
    "RTH": 4,
    # 5: L_SH
    "L_SH": 5,
    "L_SHIN": 5,
    "LEFT_SHIN": 5,
    "L_LOWER_LEG": 5,
    "LEFT_LOWER_LEG": 5,
    "L_ANKLE": 5,
    "LEFT_ANKLE": 5,
    "LSH": 5,
    # 6: R_SH
    "R_SH": 6,
    "R_SHIN": 6,
    "RIGHT_SHIN": 6,
    "R_LOWER_LEG": 6,
    "RIGHT_LOWER_LEG": 6,
    "R_ANKLE": 6,
    "RIGHT_ANKLE": 6,
    "RSH": 6,
    # 7: L_UA
    "L_UA": 7,
    "L_ARM": 7,
    "LEFT_ARM": 7,
    "L_UPPER_ARM": 7,
    "LEFT_UPPER_ARM": 7,
    "L_HAND": 7,
    "LEFT_HAND": 7,
    "LUA": 7,
    # 8: R_UA
    "R_UA": 8,
    "R_ARM": 8,
    "RIGHT_ARM": 8,
    "R_UPPER_ARM": 8,
    "RIGHT_UPPER_ARM": 8,
    "R_HAND": 8,
    "RIGHT_HAND": 8,
    "RUA": 8,
}


def _normalize_stem(recording_name_or_stem: str) -> str:
    name = Path(str(recording_name_or_stem).strip()).name
    for suffix in (".timeline.json", ".slimebin", ".meta.json"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name


def parse_slot_indices(slots_spec: Any, n_slots: int = 9) -> list[int]:
    """Parse a slot specification into sorted deduplicated integer indices.

    Accepts ``"all"``, a single slot name/alias or index, or an iterable of
    slot names/aliases/indices.
    """
    if n_slots <= 0:
        raise ValueError(f"n_slots must be positive, got {n_slots}")

    if isinstance(slots_spec, str):
        token = slots_spec.strip().upper().replace("-", "_").replace(" ", "_")
        if token == "ALL":
            return list(range(n_slots))
        if token in _SLOT_ALIASES:
            idx = _SLOT_ALIASES[token]
            if idx >= n_slots:
                raise ValueError(f"Slot {slots_spec!r} (index {idx}) out of range for n_slots={n_slots}")
            return [idx]
        raise ValueError(f"Unknown slot specifier: {slots_spec!r}")

    if isinstance(slots_spec, (int, np.integer)) and not isinstance(slots_spec, bool):
        idx = int(slots_spec)
        if idx < 0 or idx >= n_slots:
            raise ValueError(f"Slot index {idx} out of range [0, {n_slots})")
        return [idx]

    if isinstance(slots_spec, (list, tuple, set)):
        out: set[int] = set()
        for item in slots_spec:
            if isinstance(item, str) and item.strip().upper() == "ALL":
                return list(range(n_slots))
            for idx in parse_slot_indices(item, n_slots=n_slots):
                out.add(idx)
        return sorted(out)

    raise ValueError(f"Unsupported slots_spec type: {type(slots_spec).__name__}")


def _interval_union_duration(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    cleaned = sorted((a, b) for a, b in intervals if b > a)
    if not cleaned:
        return 0.0
    total = 0.0
    cur_a, cur_b = cleaned[0]
    for a, b in cleaned[1:]:
        if a <= cur_b:
            if b > cur_b:
                cur_b = b
        else:
            total += cur_b - cur_a
            cur_a, cur_b = a, b
    total += cur_b - cur_a
    return total


def _window_already_covered(
    existing_windows: list[dict[str, Any]],
    cand_id: str,
    cand_t0: float,
    cand_t1: float,
    cand_slots: Any,
) -> bool:
    cand_dur = max(cand_t1 - cand_t0, 0.0)
    try:
        cand_slot_set = set(parse_slot_indices(cand_slots, n_slots=9))
    except ValueError:
        cand_slot_set = set(range(9))

    for w in existing_windows:
        if w.get("policy") != "exclude_clean_curve":
            continue
        if cand_id and w.get("id") == cand_id:
            return True
        try:
            wt0 = float(w["t0_s"])
            wt1 = float(w["t1_s"])
            w_slot_set = set(parse_slot_indices(w.get("slots", "all"), n_slots=9))
        except (KeyError, TypeError, ValueError):
            continue
        if not cand_slot_set.issubset(w_slot_set):
            continue
        ov = max(0.0, min(cand_t1, wt1) - max(cand_t0, wt0))
        if cand_dur > 0.0 and (ov / cand_dur) >= 0.80:
            return True
        if abs(cand_t0 - wt0) <= 0.5 and abs(cand_t1 - wt1) <= 0.5:
            return True
    return False


def _infer_eval_window_kind(reason: str, win_id: str) -> str:
    txt = f"{win_id} {reason}".lower()
    if "pause_tracking" in txt or "pause" in txt:
        return "pause_tracking_gap"
    if "disconnect" in txt or "setdown" in txt:
        return "steamvr_disconnect"
    if "freeze" in txt:
        return "optical_freeze"
    if "gap" in txt:
        return "frame_gap"
    return "exclude_window"


def _doc_from_eval_windows_entry(stem: str, entry: dict[str, Any]) -> dict[str, Any]:
    summary = entry.get("recording_summary") or {}
    duration_s = float(summary.get("meta_duration_s") or summary.get("t_end_s") or 0.0)
    user = "user1" if stem.startswith("user1_") else ("user2" if stem.startswith("user2_") else "nikki")
    topology = "6T" if user in ("user1", "user2") else "9T"

    artifact_windows: list[dict[str, Any]] = []
    long_pause = False
    for ew in entry.get("exclude_pose_kpi_windows") or []:
        t0 = float(ew["t0_s"])
        t1 = float(ew["t1_s"])
        wid = str(ew.get("id") or f"exclude_{int(t0)}_{int(t1)}")
        reason = str(ew.get("reason") or "")
        kind = _infer_eval_window_kind(reason, wid)
        if kind == "pause_tracking_gap" and (t1 - t0) >= 60.0:
            long_pause = True
        artifact_windows.append(
            {
                "id": wid,
                "t0_s": t0,
                "t1_s": t1,
                "slots": ew.get("slots", "all"),
                "policy": "exclude_clean_curve",
                "kind": kind,
                "notes": str(ew.get("physical_and_ref_rationale") or reason),
            }
        )

    for rw in entry.get("expected_recognition_windows") or []:
        t0 = float(rw["t0_s"])
        t1 = float(rw["t1_s"])
        artifact_windows.append(
            {
                "id": str(rw.get("id") or f"recog_{int(t0)}_{int(t1)}"),
                "t0_s": t0,
                "t1_s": t1,
                "slots": rw.get("slots", "all"),
                "policy": "score_recognition",
                "kind": str(rw.get("detector") or "recognition"),
                "notes": str(rw.get("expected_behavior") or ""),
            }
        )

    ground_truth_windows: list[dict[str, Any]] = []
    for cw in entry.get("calibration_fixture_windows") or []:
        ground_truth_windows.append(
            {
                "id": str(cw.get("id") or "calib_fixture"),
                "t0_s": float(cw["t0_s"]),
                "t1_s": float(cw["t1_s"]),
                "kind": str(cw.get("calibrator") or "calibration_fixture"),
                "slots": "all",
                "notes": "; ".join(str(x) for x in (cw.get("regression_targets") or [])),
            }
        )

    segments: list[dict[str, Any]] = []
    for seg in entry.get("granular_segments") or []:
        segments.append(
            {
                "id": str(seg.get("id") or "seg"),
                "t0_s": float(seg["t0_s"]),
                "t1_s": float(seg["t1_s"]),
                "label": str(seg.get("role") or seg.get("label") or seg.get("id") or "segment"),
                "notes": str(seg.get("notes") or ""),
            }
        )

    doc: dict[str, Any] = {
        "schema_version": 2,
        "recording": f"{stem}.slimebin",
        "user": user,
        "topology": topology,
        "duration_s": duration_s,
        "long_pause_justified": long_pause,
        "artifact_windows": artifact_windows,
        "ground_truth_windows": ground_truth_windows,
        "segments": segments,
    }
    if "frames" in summary:
        doc["n_frames"] = int(summary["frames"])
    if "effective_hz" in summary:
        doc["effective_hz"] = float(summary["effective_hz"])
    return doc


def load_recording_timeline(
    recording_name_or_stem: str,
    timelines_dir: Path | None = None,
    eval_windows_path: Path | None = None,
) -> dict[str, Any] | None:
    """Load and normalize a recording timeline to schema_version=2.

    Resolves ``<stem>.timeline.json`` under ``timelines_dir`` (default
    ``etalon/timelines``) and merges any uncovered ``exclude_pose_kpi_windows``
    from ``eval_windows_path`` (default ``etalon/eval_windows_dec8_and_backfill.json``).
    Returns ``None`` if neither source contains an entry for the recording.
    """
    stem = _normalize_stem(recording_name_or_stem)
    tdir = Path(timelines_dir) if timelines_dir is not None else TIMELINES_DIR
    ew_path = Path(eval_windows_path) if eval_windows_path is not None else DEFAULT_EVAL_WINDOWS_PATH

    doc: dict[str, Any] | None = None
    tl_file = tdir / f"{stem}.timeline.json"
    if tl_file.is_file():
        raw = json.loads(tl_file.read_text(encoding="utf-8"))
        doc = copy.deepcopy(raw)
        doc.setdefault("schema_version", 2)
        doc.setdefault("recording", f"{stem}.slimebin")
        doc.setdefault("artifact_windows", [])
        doc.setdefault("ground_truth_windows", [])
        doc.setdefault("segments", [])

    ew_entry: dict[str, Any] | None = None
    if ew_path.is_file():
        ew_data = json.loads(ew_path.read_text(encoding="utf-8"))
        recs = ew_data.get("recordings") if isinstance(ew_data, dict) else None
        if isinstance(recs, dict):
            ew_entry = recs.get(f"{stem}.slimebin") or recs.get(stem)

    if doc is None and ew_entry is None:
        return None

    if doc is None and ew_entry is not None:
        return _doc_from_eval_windows_entry(stem, ew_entry)

    assert doc is not None
    if ew_entry is not None:
        aw_list = doc["artifact_windows"]
        for ew in ew_entry.get("exclude_pose_kpi_windows") or []:
            t0 = float(ew["t0_s"])
            t1 = float(ew["t1_s"])
            wid = str(ew.get("id") or f"exclude_{int(t0)}_{int(t1)}")
            slots = ew.get("slots", "all")
            if _window_already_covered(aw_list, wid, t0, t1, slots):
                continue
            reason = str(ew.get("reason") or "")
            kind = _infer_eval_window_kind(reason, wid)
            if kind == "pause_tracking_gap" and (t1 - t0) >= 60.0:
                doc["long_pause_justified"] = True
            aw_list.append(
                {
                    "id": wid,
                    "t0_s": t0,
                    "t1_s": t1,
                    "slots": slots,
                    "policy": "exclude_clean_curve",
                    "kind": kind,
                    "notes": str(ew.get("physical_and_ref_rationale") or reason),
                }
            )

    return doc


def build_artifact_exclude_mask(
    t_s: np.ndarray,
    timeline: dict[str, Any] | None,
    n_slots: int = 9,
) -> np.ndarray:
    """Return ``(len(t_s), n_slots)`` bool mask for ``exclude_clean_curve`` windows."""
    t_arr = np.asarray(t_s, dtype=np.float64)
    if t_arr.ndim != 1:
        raise ValueError(f"t_s must be 1D, got shape {t_arr.shape}")
    mask = np.zeros((t_arr.shape[0], n_slots), dtype=bool)
    if timeline is None or t_arr.shape[0] == 0:
        return mask

    for w in timeline.get("artifact_windows") or []:
        if w.get("policy") != "exclude_clean_curve":
            continue
        t0 = float(w["t0_s"])
        t1 = float(w["t1_s"])
        if t1 <= t0:
            continue
        slots = parse_slot_indices(w.get("slots", "all"), n_slots=n_slots)
        in_win = (t_arr >= t0) & (t_arr <= t1)
        if np.any(in_win):
            for k in slots:
                mask[in_win, k] = True
    return mask


def classify_interval(
    t0_s: float,
    t1_s: float,
    slot_idx: int,
    timeline: dict[str, Any] | None,
) -> dict[str, Any]:
    """Classify an interval ``[t0_s, t1_s]`` on ``slot_idx`` against a timeline.

    Precedence when overlapping multiple artifact policies (union overlap
    fraction >= 0.25):
      1. ``exclude_clean_curve`` -> ``"labeled_artifact"``
      2. ``score_recovery`` -> ``"recovery"``
      3. ``score_rejection`` -> ``"rejection"``
      4. ``score_recognition`` -> ``"recognition"``
      else -> ``"clean"``
    """
    a0 = float(t0_s)
    a1 = float(t1_s)
    if a1 < a0:
        a0, a1 = a1, a0
    dur = a1 - a0

    result: dict[str, Any] = {
        "classification": "clean",
        "artifact_ids": [],
        "artifact_kinds": [],
        "segment_labels": [],
        "overlap_frac": 0.0,
    }
    if timeline is None:
        return result

    policy_intervals: dict[str, list[tuple[float, float]]] = {p: [] for p in VALID_POLICIES}
    all_matched_intervals: list[tuple[float, float]] = []
    matched_ids: list[str] = []
    matched_kinds: list[str] = []
    point_hits_by_policy: set[str] = set()

    for w in timeline.get("artifact_windows") or []:
        policy = str(w.get("policy") or "")
        if policy not in policy_intervals:
            continue
        try:
            slots = parse_slot_indices(w.get("slots", "all"), n_slots=max(9, int(slot_idx) + 1))
        except ValueError:
            continue
        if int(slot_idx) not in slots:
            continue
        w0 = float(w["t0_s"])
        w1 = float(w["t1_s"])
        if dur <= 0.0:
            if w0 <= a0 <= w1:
                point_hits_by_policy.add(policy)
                wid = str(w.get("id") or "")
                wkind = str(w.get("kind") or "")
                if wid and wid not in matched_ids:
                    matched_ids.append(wid)
                if wkind and wkind not in matched_kinds:
                    matched_kinds.append(wkind)
        else:
            ov0 = max(a0, w0)
            ov1 = min(a1, w1)
            if ov1 > ov0:
                policy_intervals[policy].append((ov0, ov1))
                all_matched_intervals.append((ov0, ov1))
                wid = str(w.get("id") or "")
                wkind = str(w.get("kind") or "")
                if wid and wid not in matched_ids:
                    matched_ids.append(wid)
                if wkind and wkind not in matched_kinds:
                    matched_kinds.append(wkind)

    seg_labels: list[str] = []
    for seg in timeline.get("segments") or []:
        s0 = float(seg["t0_s"])
        s1 = float(seg["t1_s"])
        overlaps = (s0 <= a0 <= s1) if dur <= 0.0 else (min(a1, s1) > max(a0, s0))
        if overlaps:
            lbl = str(seg.get("label") or seg.get("id") or "")
            if lbl and lbl not in seg_labels:
                seg_labels.append(lbl)

    classification = "clean"
    overlap_frac = 0.0
    if dur <= 0.0:
        for policy, cls_name in _POLICY_TO_CLASSIFICATION:
            if policy in point_hits_by_policy:
                classification = cls_name
                overlap_frac = 1.0
                break
    else:
        for policy, cls_name in _POLICY_TO_CLASSIFICATION:
            ov_dur = _interval_union_duration(policy_intervals[policy])
            frac = ov_dur / dur
            if frac >= 0.25:
                classification = cls_name
                overlap_frac = min(1.0, frac)
                break
        if classification == "clean" and all_matched_intervals:
            overlap_frac = min(1.0, _interval_union_duration(all_matched_intervals) / dur)

    result["classification"] = classification
    result["artifact_ids"] = matched_ids
    result["artifact_kinds"] = matched_kinds
    result["segment_labels"] = seg_labels
    result["overlap_frac"] = round(float(overlap_frac), 6)
    return result


def compute_exclude_budget_frac(doc: dict[str, Any]) -> float:
    """Compute max per-slot union duration fraction of ``exclude_clean_curve`` windows.

    Evaluates every slot ``0..8`` independently and returns ``max(per_slot_fracs)``.
    When ``doc.get("long_pause_justified") is True``, ``pause_tracking_gap`` intervals
    for that slot are subtracted from both the excluded numerator and the active
    duration denominator: ``outside_pause_dur(k) / max(1e-6, duration_s - pause_dur(k))``.
    """
    duration_s = float(doc.get("duration_s", 0.0))
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        return 0.0

    long_pause_justified = doc.get("long_pause_justified") is True
    pause_by_slot: list[list[tuple[float, float]]] = [[] for _ in range(9)]
    other_by_slot: list[list[tuple[float, float]]] = [[] for _ in range(9)]

    for w in doc.get("artifact_windows") or []:
        if not isinstance(w, dict) or w.get("policy") != "exclude_clean_curve":
            continue
        try:
            t0 = max(0.0, min(duration_s, float(w["t0_s"])))
            t1 = max(0.0, min(duration_s, float(w["t1_s"])))
            slots = parse_slot_indices(w.get("slots", "all"), n_slots=9)
        except (KeyError, TypeError, ValueError):
            continue
        if t1 <= t0 or not slots:
            continue
        is_pause = str(w.get("kind") or "") == "pause_tracking_gap"
        for k in slots:
            if is_pause:
                pause_by_slot[k].append((t0, t1))
            else:
                other_by_slot[k].append((t0, t1))

    per_slot_fracs: list[float] = []
    for k in range(9):
        p_ivs = pause_by_slot[k]
        o_ivs = other_by_slot[k]
        if not p_ivs and not o_ivs:
            per_slot_fracs.append(0.0)
            continue
        if long_pause_justified:
            pause_dur = _interval_union_duration(p_ivs)
            all_dur = _interval_union_duration(p_ivs + o_ivs)
            outside_pause_dur = max(0.0, all_dur - pause_dur)
            active_dur = duration_s - pause_dur
            if outside_pause_dur <= 0.0:
                per_slot_fracs.append(0.0)
            elif active_dur <= 1e-6:
                per_slot_fracs.append(1.0)
            else:
                per_slot_fracs.append(outside_pause_dur / active_dur)
        else:
            per_slot_fracs.append(_interval_union_duration(p_ivs + o_ivs) / duration_s)

    return max(per_slot_fracs) if per_slot_fracs else 0.0


def validate_timeline_doc(doc: dict[str, Any], max_exclude_frac: float = 0.10) -> list[str]:
    """Validate a schema_version=2 timeline document and return error messages."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["Timeline document must be a JSON object (dict)."]

    if doc.get("schema_version") != 2:
        errors.append(f"schema_version must be 2, got {doc.get('schema_version')!r}")

    required_keys = (
        "recording",
        "user",
        "topology",
        "duration_s",
        "artifact_windows",
        "ground_truth_windows",
        "segments",
    )
    for key in required_keys:
        if key not in doc:
            errors.append(f"Missing required key: {key!r}")

    for skey in ("recording", "user", "topology"):
        if skey in doc and (not isinstance(doc[skey], str) or not doc[skey].strip()):
            errors.append(f"Key {skey!r} must be a non-empty string")

    duration_s = doc.get("duration_s")
    valid_dur = (
        isinstance(duration_s, (int, float))
        and not isinstance(duration_s, bool)
        and math.isfinite(float(duration_s))
        and float(duration_s) > 0.0
    )
    if not valid_dur:
        errors.append(f"duration_s must be a finite positive number, got {duration_s!r}")
        dur_val = 0.0
    else:
        dur_val = float(duration_s)

    # Validate artifact_windows
    aw_list = doc.get("artifact_windows")
    if not isinstance(aw_list, list):
        errors.append("artifact_windows must be a list")
    else:
        for i, w in enumerate(aw_list):
            if not isinstance(w, dict):
                errors.append(f"artifact_windows[{i}] must be a dict")
                continue
            if not isinstance(w.get("id"), str) or not w["id"].strip():
                errors.append(f"artifact_windows[{i}].id must be a non-empty string")
            if not isinstance(w.get("kind"), str) or not w["kind"].strip():
                errors.append(f"artifact_windows[{i}].kind must be a non-empty string")
            pol = w.get("policy")
            if pol not in VALID_POLICIES:
                errors.append(f"artifact_windows[{i}].policy invalid: {pol!r}")
            t0 = w.get("t0_s")
            t1 = w.get("t1_s")
            if (
                not isinstance(t0, (int, float))
                or isinstance(t0, bool)
                or not isinstance(t1, (int, float))
                or isinstance(t1, bool)
                or not math.isfinite(float(t0))
                or not math.isfinite(float(t1))
                or float(t0) < 0.0
                or float(t0) >= float(t1)
            ):
                errors.append(f"artifact_windows[{i}] invalid interval [{t0!r}, {t1!r}] (require 0 <= t0_s < t1_s)")
            elif valid_dur and float(t1) > dur_val + 0.5:
                errors.append(f"artifact_windows[{i}].t1_s={t1} exceeds duration_s={dur_val}")
            try:
                slots = parse_slot_indices(w.get("slots"))
                if not slots:
                    errors.append(f"artifact_windows[{i}].slots resolved to empty list")
            except ValueError as exc:
                errors.append(f"artifact_windows[{i}].slots invalid: {exc}")

    # Validate ground_truth_windows
    gt_list = doc.get("ground_truth_windows")
    if not isinstance(gt_list, list):
        errors.append("ground_truth_windows must be a list")
    else:
        for i, w in enumerate(gt_list):
            if not isinstance(w, dict):
                errors.append(f"ground_truth_windows[{i}] must be a dict")
                continue
            if not isinstance(w.get("id"), str) or not w["id"].strip():
                errors.append(f"ground_truth_windows[{i}].id must be a non-empty string")
            if not isinstance(w.get("kind"), str) or not w["kind"].strip():
                errors.append(f"ground_truth_windows[{i}].kind must be a non-empty string")
            t0 = w.get("t0_s")
            t1 = w.get("t1_s")
            if (
                not isinstance(t0, (int, float))
                or isinstance(t0, bool)
                or not isinstance(t1, (int, float))
                or isinstance(t1, bool)
                or not math.isfinite(float(t0))
                or not math.isfinite(float(t1))
                or float(t0) < 0.0
                or float(t0) >= float(t1)
            ):
                errors.append(
                    f"ground_truth_windows[{i}] invalid interval [{t0!r}, {t1!r}] (require 0 <= t0_s < t1_s)"
                )
            elif valid_dur and float(t1) > dur_val + 0.5:
                errors.append(f"ground_truth_windows[{i}].t1_s={t1} exceeds duration_s={dur_val}")
            if "slots" in w:
                try:
                    slots = parse_slot_indices(w["slots"])
                    if not slots:
                        errors.append(f"ground_truth_windows[{i}].slots resolved to empty list")
                except ValueError as exc:
                    errors.append(f"ground_truth_windows[{i}].slots invalid: {exc}")

    # Validate segments
    seg_list = doc.get("segments")
    if not isinstance(seg_list, list):
        errors.append("segments must be a list")
    else:
        for i, s in enumerate(seg_list):
            if not isinstance(s, dict):
                errors.append(f"segments[{i}] must be a dict")
                continue
            if not isinstance(s.get("id"), str) or not s["id"].strip():
                errors.append(f"segments[{i}].id must be a non-empty string")
            if not isinstance(s.get("label"), str) or not s["label"].strip():
                errors.append(f"segments[{i}].label must be a non-empty string")
            t0 = s.get("t0_s")
            t1 = s.get("t1_s")
            if (
                not isinstance(t0, (int, float))
                or isinstance(t0, bool)
                or not isinstance(t1, (int, float))
                or isinstance(t1, bool)
                or not math.isfinite(float(t0))
                or not math.isfinite(float(t1))
                or float(t0) < 0.0
                or float(t0) >= float(t1)
            ):
                errors.append(f"segments[{i}] invalid interval [{t0!r}, {t1!r}] (require 0 <= t0_s < t1_s)")
            elif valid_dur and float(t1) > dur_val + 0.5:
                errors.append(f"segments[{i}].t1_s={t1} exceeds duration_s={dur_val}")

    # Pure ASCII and zero scratch-directory tokens
    try:
        serialized = json.dumps(doc, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        errors.append(f"Document is not JSON-serializable: {exc}")
        serialized = ""

    if serialized:
        non_ascii = [c for c in serialized if ord(c) > 127]
        if non_ascii:
            errors.append(f"Document contains {len(non_ascii)} non-ASCII character(s)")
        forbidden_tok = "to" + "_" + "delete"
        if forbidden_tok in serialized.lower():
            errors.append("Document contains forbidden scratch-directory token")

    if "long_pause_justified" in doc and not isinstance(doc["long_pause_justified"], bool):
        errors.append("long_pause_justified must be a boolean")

    # Exclude budget check (pause_tracking_gap excluded when long_pause_justified is True)
    if valid_dur and isinstance(aw_list, list):
        budget_frac = compute_exclude_budget_frac(doc)
        if budget_frac > max_exclude_frac + 1e-12:
            errors.append(
                f"Exclude budget fraction {budget_frac:.4f} exceeds max_exclude_frac={max_exclude_frac:.4f}"
            )

    return errors
