"""Combined PR pre-check and continuous spike-gate JSON diff CLI.

Purely additive helper (stdlib only; zero external dependencies) covering two
repeated engineering chores:
  1. `--pr-check`: pure-ASCII diff scan, scratch-path hygiene check, Android API 26
     import scan (`:server:core`), JUnit XML `tests > 0` check, and optional `javap -c`
     boxing + HotSpot `> 8,000 B` method-size check.
  2. `--diff-gate`: compact KPI & per-recording delta table comparing two
     `run_ref_spike_gate.py` JSON outputs (`candidate.json` vs `baseline.json`).

Usage:
    python tools/gate_and_pr_check.py --pr-check --repo . --base HEAD
    python tools/gate_and_pr_check.py --diff-gate cand.json etalon/baseline_shark_v2.json --top-k 10
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

TEXT_EXTS = {
    ".kt", ".java", ".py", ".md", ".txt", ".json", ".yml", ".yaml",
    ".ts", ".tsx", ".js", ".mjs", ".html", ".css", ".ftl", ".kts",
    ".sh", ".cmd", ".ps1", ".pro", ".xml", ".csv",
}

API26_FORBIDDEN = (
    ("java.awt", re.compile(r"\bjava\.awt\b")),
    ("javax.swing", re.compile(r"\bjavax\.swing\b")),
    ("com.sun.jna", re.compile(r"\bcom\.sun\.jna\b")),
    ("com.sun.net.httpserver", re.compile(r"\bcom\.sun\.net\.httpserver\b")),
    ("InputStream.readAllBytes", re.compile(r"\.readAllBytes\s*\(")),
    ("java.util.stream", re.compile(r"\bjava\.util\.stream\b")),
)

BOXING_PAT = re.compile(
    r"kotlin/jvm/internal/Ref\$|"
    r"java/lang/(Float|Double|Integer|Long|Boolean)\.valueOf:"
)

SCRATCH_DIR_TOKEN = "to_" + "delete/"
SCRATCH_DIR_BS = "to_" + "delete\\"


def _git_changed_files(repo: Path, base_ref: str) -> list[Path]:
    cmds = [
        ["git", "-C", str(repo), "diff", "--name-only", base_ref],
        ["git", "-C", str(repo), "ls-files", "--others", "--exclude-standard"],
    ]
    rels: set[str] = set()
    for cmd in cmds:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            for ln in proc.stdout.splitlines():
                ln = ln.strip()
                if ln:
                    rels.add(ln)
    return sorted((repo / r).resolve() for r in rels if (repo / r).is_file())


def _check_ascii_and_hygiene(files: list[Path], repo: Path, base_ref: str | None = None) -> tuple[list[str], list[str], list[str]]:
    ascii_hits: list[str] = []
    scratch_hits: list[str] = []
    api26_hits: list[str] = []
    for p in files:
        if p.suffix.lower() not in TEXT_EXTS:
            continue
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        rel = str(p.relative_to(repo)) if repo in p.parents else str(p)
        rel_norm = rel.replace("\\", "/")
        if any(b > 127 for b in raw):
            for ln_no, ln_bytes in enumerate(raw.splitlines(), 1):
                if any(b > 127 for b in ln_bytes):
                    ascii_hits.append(f"{rel_norm}:{ln_no}")
                    if len(ascii_hits) >= 40:
                        break
        text = raw.decode("utf-8", errors="replace")
        # Check permanent docs/tools for accidental scratch-dir references on changed/new lines
        if not rel_norm.startswith("engineering_review/") and rel_norm not in ("progress.md", "LESSONS_LEARNED.md", "HANDOFF.md"):
            lines_to_scan: list[tuple[int, str]] = []
            if base_ref is not None and not rel_norm.endswith(".md"):
                diff_p = subprocess.run(
                    ["git", "-C", str(repo), "diff", "-U0", base_ref, "--", rel_norm],
                    capture_output=True, text=True,
                )
                if diff_p.returncode == 0 and diff_p.stdout.strip():
                    for dln in diff_p.stdout.splitlines():
                        if dln.startswith("+") and not dln.startswith("+++"):
                            lines_to_scan.append((0, dln[1:]))
                else:
                    lines_to_scan = list(enumerate(text.splitlines(), 1))
            else:
                lines_to_scan = list(enumerate(text.splitlines(), 1))
            for ln_no, ln in lines_to_scan:
                if SCRATCH_DIR_TOKEN in ln or SCRATCH_DIR_BS in ln:
                    tag = f"{rel_norm}:{ln_no}" if ln_no else f"{rel_norm}:+diff"
                    scratch_hits.append(tag)
        if "server/core/src/main/" in rel_norm and p.suffix.lower() in (".kt", ".java"):
            for ln_no, ln in enumerate(text.splitlines(), 1):
                for label, pat in API26_FORBIDDEN:
                    if pat.search(ln):
                        api26_hits.append(f"{rel_norm}:{ln_no} [{label}]")
    return ascii_hits, scratch_hits, api26_hits


def _check_junit_xml(junit_dir: Path) -> dict[str, Any]:
    xmls = sorted(junit_dir.rglob("TEST-*.xml"))
    total_tests = 0
    total_fail = 0
    total_err = 0
    total_skip = 0
    failing: list[str] = []
    for xp in xmls:
        root = ET.parse(xp).getroot()
        t = int(root.attrib.get("tests", "0"))
        f = int(root.attrib.get("failures", "0"))
        e = int(root.attrib.get("errors", "0"))
        s = int(root.attrib.get("skipped", "0"))
        total_tests += t
        total_fail += f
        total_err += e
        total_skip += s
        if f > 0 or e > 0:
            failing.append(f"{xp.name}(fail={f},err={e})")
    return {
        "suites": len(xmls),
        "tests": total_tests,
        "failures": total_fail,
        "errors": total_err,
        "skipped": total_skip,
        "failing_suites": failing,
        "ok": total_tests > 0 and total_fail == 0 and total_err == 0,
    }


def _find_javap(repo: Path | None = None) -> str | None:
    jh = os.environ.get("JAVA_HOME", "").strip()
    if jh:
        for name in ("javap.exe", "javap"):
            cand = Path(jh) / "bin" / name
            if cand.is_file():
                return str(cand)
    if repo is not None:
        for base in (repo, repo.parent / "SlimeVR-Server"):
            jdk_dir = base / ".tooling" / "jdk"
            if jdk_dir.is_dir():
                for d in sorted(jdk_dir.iterdir(), reverse=True):
                    for name in ("javap.exe", "javap"):
                        cand = d / "bin" / name
                        if cand.is_file():
                            return str(cand)
    return shutil.which("javap")


def _check_javap(classes_dir: Path, class_filter: str | None, max_bytes: int, repo: Path | None = None) -> dict[str, Any]:
    javap = _find_javap(repo)
    if not javap:
        return {"ok": False, "error": "javap not found (set JAVA_HOME or PATH)"}
    class_files = sorted(classes_dir.rglob("*.class"))
    if class_filter:
        pat = re.compile(class_filter, re.IGNORECASE)
        class_files = [c for c in class_files if pat.search(c.name)]
    huge: list[str] = []
    boxing: list[str] = []
    javap_errors: list[str] = []
    scanned = 0
    if not class_files:
        filt_msg = f" matching {class_filter!r}" if class_filter else ""
        javap_errors.append(f"No .class files found under {classes_dir}{filt_msg}")
    for cf in class_files:
        proc = subprocess.run(
            [javap, "-c", "-p", str(cf)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            err_lines = (proc.stderr or proc.stdout or "").strip().splitlines()
            first_err = err_lines[0] if err_lines else "no stderr"
            javap_errors.append(f"{cf.name}: javap exited rc={proc.returncode} ({first_err})")
            continue
        scanned += 1
        cur_method = "<init>"
        max_off = -1
        cur_box = 0
        in_switch = False
        for ln in proc.stdout.splitlines():
            if ln.startswith("  ") and not ln.startswith("    ") and "(" in ln and ln.rstrip().endswith(";"):
                if max_off >= max_bytes:
                    huge.append(f"{cf.stem}.{cur_method} ({max_off} B)")
                if cur_box > 0:
                    boxing.append(f"{cf.stem}.{cur_method} ({cur_box} box ops)")
                cur_method = ln.strip().split("(")[0].split()[-1]
                max_off = -1
                cur_box = 0
                in_switch = False
            elif in_switch:
                if ln.strip() == "}":
                    in_switch = False
            else:
                m_off = re.match(r"^\s+(\d+):\s+", ln)
                if m_off:
                    off = int(m_off.group(1))
                    if off > max_off:
                        max_off = off
                    if BOXING_PAT.search(ln):
                        cur_box += 1
                    if re.search(r":\s+(?:lookup|table)switch\b.*\{", ln):
                        in_switch = True
        if max_off >= max_bytes:
            huge.append(f"{cf.stem}.{cur_method} ({max_off} B)")
        if cur_box > 0:
            boxing.append(f"{cf.stem}.{cur_method} ({cur_box} box ops)")
    if class_files and scanned == 0 and not javap_errors:
        javap_errors.append(f"javap scanned 0/{len(class_files)} class files")
    return {
        "scanned_classes": scanned,
        "huge_methods": huge,
        "boxing_methods": boxing[:30],
        "javap_errors": javap_errors,
        "ok": (len(huge) == 0) and (len(javap_errors) == 0) and (scanned > 0),
    }


def run_pr_check(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    files = [Path(f).resolve() for f in args.files] if args.files else _git_changed_files(repo, args.base)
    ascii_hits, scratch_hits, api26_hits = _check_ascii_and_hygiene(files, repo, base_ref=None if args.files else args.base)

    print(f"=== PR Pre-Check ({repo.name}, base={args.base}, files={len(files)}) ===")
    print(f"  Pure ASCII      : {'PASS' if not ascii_hits else 'FAIL'} ({len(ascii_hits)} non-ASCII lines)")
    for h in ascii_hits[:10]:
        print(f"    ! {h}")
    print(f"  Scratch Hygiene : {'PASS' if not scratch_hits else 'WARN'} ({len(scratch_hits)} scratch-path hits)")
    for h in scratch_hits[:10]:
        print(f"    ! {h}")
    print(f"  Android API 26  : {'PASS' if not api26_hits else 'FAIL'} ({len(api26_hits)} forbidden hits)")
    for h in api26_hits[:10]:
        print(f"    ! {h}")

    ok = (len(ascii_hits) == 0) and (len(api26_hits) == 0)

    if args.junit_dir:
        jr = _check_junit_xml(Path(args.junit_dir))
        print(
            f"  JUnit XML       : {'PASS' if jr['ok'] else 'FAIL'} "
            f"(suites={jr['suites']}, tests={jr['tests']}, fail={jr['failures']}, err={jr['errors']}, skip={jr['skipped']})"
        )
        for fs in jr["failing_suites"][:10]:
            print(f"    ! {fs}")
        ok = ok and jr["ok"]

    if args.classes_dir:
        jp = _check_javap(Path(args.classes_dir), args.class_filter, args.max_method_bytes, repo=repo)
        if "error" in jp:
            print(f"  javap Audit     : FAIL ({jp['error']})")
            ok = False
        else:
            print(
                f"  javap Audit     : {'PASS' if jp['ok'] else 'FAIL'} "
                f"(classes={jp['scanned_classes']}, >{args.max_method_bytes}B={len(jp['huge_methods'])}, boxing_methods={len(jp['boxing_methods'])})"
            )
            for h in jp["huge_methods"][:10]:
                print(f"    ! HUGE: {h}")
            for je in (jp.get("javap_errors") or ())[:10]:
                print(f"    ! ERR : {je}")
            for b in jp["boxing_methods"][:10]:
                print(f"    ~ BOX : {b}")
            ok = ok and jp["ok"]

    print(f"Overall PR Pre-Check: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _num(v: Any) -> float | None:
    if isinstance(v, dict) and "value" in v:
        v = v["value"]
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        f = float(v)
        if f == f and abs(f) != float("inf"):
            return f
    return None


def _normalize_recordings_map(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    recs = doc.get("recordings")
    out: dict[str, dict[str, Any]] = {}
    if isinstance(recs, dict):
        for k, v in recs.items():
            if isinstance(v, dict):
                out[str(k)] = v
    elif isinstance(recs, list):
        for i, v in enumerate(recs):
            if isinstance(v, dict):
                rname = str(v.get("recording") or v.get("rec_id") or f"rec_{i}")
                out[rname] = v
    return out


def _extract_server_ver(doc: dict[str, Any]) -> str:
    sg = doc.get("slimevr_git")
    if isinstance(sg, dict) and sg.get("short"):
        return str(sg["short"])
    recs = _normalize_recordings_map(doc)
    if recs:
        first = next(iter(recs.values()))
        if isinstance(first, dict) and first.get("server_version"):
            return str(first["server_version"])
    return str(sg or "unknown")


def _extract_eq0_seed_proportions(doc: dict[str, Any]) -> str | None:
    top = doc.get("eq0_seed_proportions")
    if isinstance(top, str) and top.strip():
        return top.strip()
    recs = _normalize_recordings_map(doc)
    vals = {
        str(r.get("eq0_seed_proportions")).strip()
        for r in recs.values()
        if isinstance(r, dict)
        and isinstance(r.get("eq0_seed_proportions"), str)
        and str(r.get("eq0_seed_proportions")).strip()
    }
    if len(vals) == 1:
        return next(iter(vals))
    if len(vals) > 1:
        return "mixed"
    return None


def _is_eq0_payload(doc: dict[str, Any]) -> bool:
    mode_s = str(doc.get("mode") or "").strip().lower()
    if mode_s.endswith("_eq0") or mode_s in ("eq0", "equalize_0s"):
        return True
    if str(doc.get("replay_mode") or "").strip().lower() == "eq0":
        return True
    if _extract_eq0_seed_proportions(doc) is not None:
        return True
    for r in _normalize_recordings_map(doc).values():
        if not isinstance(r, dict):
            continue
        if str(r.get("replay_mode") or "").strip().lower() == "eq0":
            return True
        cc = r.get("continuous_curve")
        if isinstance(cc, dict) and str(cc.get("mode") or "").strip().lower() == "equalize_0s":
            return True
    return False


def _check_eq0_seed_proportions_parity(
    base: dict[str, Any],
    cand: dict[str, Any],
) -> tuple[bool, str | None, str | None]:
    base_prop = _extract_eq0_seed_proportions(base)
    cand_prop = _extract_eq0_seed_proportions(cand)
    if not (_is_eq0_payload(base) or _is_eq0_payload(cand)):
        return False, base_prop, cand_prop
    if base_prop is None and cand_prop is None:
        return False, None, None
    eff_base = base_prop if base_prop is not None else "meta_legacy"
    eff_cand = cand_prop if cand_prop is not None else "meta_legacy"
    mismatch = (eff_base != eff_cand) or (eff_base == "mixed") or (eff_cand == "mixed")
    return mismatch, eff_base, eff_cand


def _eval_single_gate_pair(
    cand: dict[str, Any],
    base: dict[str, Any],
    header_label: str,
    top_k: int,
    diff_against_baseline: Any,
    infer_kpi_spec: Any,
    metric_worsening: Any,
    diff_cc_fn: Any,
) -> bool:
    """Evaluate one candidate-vs-baseline gate payload pair; return True on FAIL."""
    cand_ref = str(cand.get("ref_algo_hash") or "").strip()
    base_ref = str(base.get("ref_algo_hash") or "").strip()
    ref_hash_mismatch = bool(cand_ref and base_ref and cand_ref != base_ref)
    seed_props_mismatch, base_seed_props, cand_seed_props = _check_eq0_seed_proportions_parity(base, cand)

    # Corpus-level KPI deltas (supports both nested {"value": x} dicts and plain numbers)
    c_corp = cand.get("corpus_kpis", {}) or {}
    b_corp = base.get("corpus_kpis", {}) or {}
    corp_deltas: list[tuple[float, str, float, float, float]] = []
    for k in sorted(set(c_corp.keys()) & set(b_corp.keys())):
        cv, bv = _num(c_corp[k]), _num(b_corp[k])
        if cv is None or bv is None:
            continue
        d = cv - bv
        if abs(d) > 1e-9:
            corp_deltas.append((abs(d), k, bv, cv, d))
    corp_deltas.sort(key=lambda x: -x[0])

    # Per-recording KPI deltas (supports both dict and list "recordings" layouts)
    c_recs = _normalize_recordings_map(cand)
    b_recs = _normalize_recordings_map(base)
    common_recs = sorted(set(c_recs.keys()) & set(b_recs.keys()))
    missing_recs = sorted(set(b_recs.keys()) - set(c_recs.keys()))
    rec_deltas: list[tuple[float, str, str, float, float, float]] = []
    rec_kpi_keys_present: set[str] = set()
    changed_cells = 0
    total_cells = 0
    for rname in common_recs:
        ck = (c_recs[rname] or {}).get("kpis", {}) or {}
        bk = (b_recs[rname] or {}).get("kpis", {}) or {}
        for k in sorted(set(ck.keys()) & set(bk.keys())):
            cv, bv = _num(ck[k]), _num(bk[k])
            if cv is None or bv is None:
                continue
            rec_kpi_keys_present.add(k)
            total_cells += 1
            d = cv - bv
            if abs(d) > 1e-9:
                changed_cells += 1
                rec_deltas.append((abs(d), rname, k, bv, cv, d))
    rec_deltas.sort(key=lambda x: -x[0])

    # Check continuous-curve regressions and embedded baseline_diff/KPI regressions
    has_regression = False
    cc_flags: list[dict[str, Any]] = []
    cc_compared = 0
    corp_reg_keys: list[tuple[str, float, float, float, float]] = []

    bdiff = cand.get("baseline_diff")
    if isinstance(bdiff, dict) and bool(bdiff.get("has_regression", False)):
        has_regression = True

    # Evaluate corpus_kpis directly when no common recordings exist OR when a corpus
    # KPI key has no matching per-recording KPI deltas.
    for _, k, bv, cv, d in corp_deltas:
        if common_recs and k in rec_kpi_keys_present:
            continue
        if infer_kpi_spec is not None and metric_worsening is not None:
            spec = infer_kpi_spec(k)
            direction = str(spec.get("direction", "lower"))
            reg_tol = float(spec.get("reg_tol", 0.0))
            rel_tol = float(spec.get("rel_tol", 0.0))
            strict_zero = bool(spec.get("strict_zero", False))
            hard_max = spec.get("hard_max")
            worsen = float(metric_worsening(bv, cv, direction))
            eff_tol = max(reg_tol, rel_tol * abs(bv))
            breach = worsen > eff_tol + 1e-12
            if strict_zero and cv > 1e-12 and cv > bv + 1e-12:
                breach = True
            if hard_max is not None and cv > float(hard_max) and cv > bv + 1e-12:
                breach = True
            if breach:
                has_regression = True
                corp_reg_keys.append((k, bv, cv, d, eff_tol))
        elif d > 1e-9:
            has_regression = True
            corp_reg_keys.append((k, bv, cv, d, 0.0))

    if diff_against_baseline is not None:
        if common_recs:
            try:
                full_diff = diff_against_baseline(base, cand)
            except Exception as exc:
                print(
                    f"ERROR: diff_against_baseline raised {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                traceback.print_exc(file=sys.stderr)
                has_regression = True
            else:
                if bool(full_diff.get("has_regression", False)):
                    has_regression = True
                cc_d = full_diff.get("continuous_curve_diff") or {}
                cc_compared = int(cc_d.get("n_recordings_compared", 0))
                cc_flags = list(cc_d.get("flags") or [])
    elif diff_cc_fn is not None:
        for rname in common_recs:
            ccc = c_recs[rname].get("continuous_curve")
            bcc = b_recs[rname].get("continuous_curve")
            if isinstance(bcc, dict) and not isinstance(ccc, dict):
                has_regression = True
                cc_flags.append({
                    "recording": rname,
                    "mode": str(bcc.get("mode") or "normal"),
                    "slot": "ALL",
                    "status": "REGRESSED",
                    "reason": "missing_continuous_curve_in_candidate",
                })
            elif isinstance(ccc, dict) and isinstance(bcc, dict):
                cc_compared += 1
                try:
                    res_cc = diff_cc_fn(ccc, bcc)
                except Exception as exc:
                    print(
                        f"ERROR: diff_continuous_curve_reports failed on {rname}: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
                    traceback.print_exc(file=sys.stderr)
                    has_regression = True
                else:
                    if res_cc.get("has_regression"):
                        has_regression = True
                    for fl in res_cc.get("flags") or []:
                        fl_c = dict(fl)
                        fl_c["recording"] = rname
                        cc_flags.append(fl_c)

    if missing_recs or seed_props_mismatch:
        has_regression = True

    print(f"=== Gate JSON Diff: {header_label} ===")
    print(
        f"Recordings: common={len(common_recs)} missing={len(missing_recs)} "
        f"| corpus_kpi_diffs={len(corp_deltas)} | rec_kpi_cells_changed={changed_cells}/{total_cells}"
    )
    print(
        f"Meta: cand(ver={_extract_server_ver(cand)}, ref={cand_ref[:12]}) "
        f"vs base(ver={_extract_server_ver(base)}, ref={base_ref[:12]})"
    )
    if ref_hash_mismatch:
        print(f"ERROR: ref_algo_hash mismatch (cand={cand_ref} vs base={base_ref})")
    if seed_props_mismatch:
        print(
            f"ERROR: eq0_seed_proportions mismatch (cand={cand_seed_props} vs base={base_seed_props})"
        )
    if missing_recs:
        print(f"Missing recordings: {', '.join(missing_recs[:10])}")

    if corp_deltas:
        print(f"\nTop {min(top_k, len(corp_deltas))} Corpus KPI Deltas:")
        for _, k, bv, cv, d in corp_deltas[:top_k]:
            print(f"  {k:52s} {bv:9.4f} -> {cv:9.4f} ({d:+9.4f})")
    else:
        print("\nCorpus KPIs: 0.000000 EXACT MATCH")

    if corp_reg_keys:
        print(f"\nRegressed Corpus KPIs ({len(corp_reg_keys)}):")
        for k, bv, cv, d, eff_tol in corp_reg_keys[:top_k]:
            print(f"  [REGRESSED] {k:42s} {bv:9.4f} -> {cv:9.4f} ({d:+9.4f}, tol={eff_tol:.4f})")

    if rec_deltas:
        print(f"\nTop {min(top_k, len(rec_deltas))} Per-Recording KPI Deltas:")
        for _, rname, k, bv, cv, d in rec_deltas[:top_k]:
            print(f"  {rname:26s} {k:34s} {bv:8.3f} -> {cv:8.3f} ({d:+8.3f})")
    else:
        print("Per-Recording KPIs: 0.000000 EXACT MATCH")

    if cc_compared > 0 or cc_flags:
        n_cc_reg = sum(1 for fl in cc_flags if fl.get("status") == "REGRESSED")
        n_cc_trd = sum(1 for fl in cc_flags if fl.get("status") == "TRADE_OFF")
        print(
            f"\nContinuous Curve Diff: recs={cc_compared} | "
            f"regressed_slots={n_cc_reg} | tradeoff_slots={n_cc_trd}"
        )
        for fl in cc_flags[:top_k]:
            print(
                f"  [{fl.get('status')}] {fl.get('recording')} ({fl.get('mode')}) "
                f"{fl.get('slot')}: {fl.get('reason')}"
            )

    return bool(ref_hash_mismatch or seed_props_mismatch or has_regression)


def run_diff_gate(cand_path: Path, base_path: Path, top_k: int) -> int:
    cand = json.loads(cand_path.read_text(encoding="utf-8"))
    base = json.loads(base_path.read_text(encoding="utf-8"))

    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)

    try:
        from run_ref_spike_gate import (
            _infer_kpi_spec,
            _metric_worsening,
            diff_against_baseline,
        )
    except ImportError:
        _infer_kpi_spec = None  # type: ignore[assignment]
        _metric_worsening = None  # type: ignore[assignment]
        diff_against_baseline = None  # type: ignore[assignment]

    try:
        from continuous_curve_eval import diff_continuous_curve_reports
    except ImportError:
        diff_continuous_curve_reports = None  # type: ignore[assignment]

    failed = _eval_single_gate_pair(
        cand,
        base,
        f"{cand_path.name} vs {base_path.name}",
        top_k,
        diff_against_baseline,
        _infer_kpi_spec,
        _metric_worsening,
        diff_continuous_curve_reports,
    )

    if isinstance(cand.get("eq0"), dict) and isinstance(base.get("eq0"), dict):
        print()
        eq0_failed = _eval_single_gate_pair(
            cand["eq0"],
            base["eq0"],
            f"{cand_path.name}[eq0] vs {base_path.name}[eq0]",
            top_k,
            diff_against_baseline,
            _infer_kpi_spec,
            _metric_worsening,
            diff_continuous_curve_reports,
        )
        failed = failed or eq0_failed

    print(f"\nDiff Gate Verdict: {'FAIL' if failed else 'PASS'}")
    return 1 if failed else 0


def main() -> None:
    ap = argparse.ArgumentParser(description="PR pre-check and spike-gate JSON diff utility.")
    ap.add_argument("--pr-check", action="store_true", help="Run PR static/XML/javap pre-checks.")
    ap.add_argument("--repo", default=".", help="Git repository path for --pr-check.")
    ap.add_argument("--base", default="HEAD", help="Git base ref for diffing changed files.")
    ap.add_argument("--files", nargs="*", default=None, help="Explicit file list instead of git diff.")
    ap.add_argument("--junit-dir", default=None, help="Directory containing JUnit TEST-*.xml files.")
    ap.add_argument("--classes-dir", default=None, help="Compiled classes directory for javap audit.")
    ap.add_argument("--class-filter", default=None, help="Regex filter on .class filenames for javap.")
    ap.add_argument("--max-method-bytes", type=int, default=8000, help="HotSpot C2 bytecode limit (default 8000).")
    ap.add_argument("--diff-gate", nargs=2, metavar=("CAND_JSON", "BASE_JSON"), default=None, help="Diff two gate JSONs.")
    ap.add_argument("--top-k", type=int, default=10, help="Top-K KPI deltas to print for --diff-gate.")
    args = ap.parse_args()

    if not args.pr_check and not args.diff_gate:
        ap.error("Specify --pr-check and/or --diff-gate CAND_JSON BASE_JSON")

    rc = 0
    if args.pr_check:
        rc |= run_pr_check(args)
    if args.diff_gate:
        rc |= run_diff_gate(Path(args.diff_gate[0]), Path(args.diff_gate[1]), args.top_k)
    sys.exit(rc)


if __name__ == "__main__":
    main()
