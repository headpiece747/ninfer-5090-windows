#!/usr/bin/env python3
"""Pre-merge and mid-merge audit for upstream/dev integration into the Windows port.

Surfaces the problems that usually take multiple fixup rounds *before* committing a merge:
1. Port-divergent files (`tools/release/port_delta_baseline.json`) touched in `base..other` even
   when Git auto-merges without conflict (`P intersect U`).
2. Recurring Windows / MSVC / WDDM / Python-gate hazards added in `base..other` (`__int128`,
   `gmtime_r`, `<dlfcn.h>`/`dlsym`, `<unistd.h>`, `_Float16`, unguarded `subprocess text=True`).
3. Structural triggers requiring release-gate updates (`test_baseline.json` for added/removed
   CMake tests, `.jscpd-baseline.json`, `include/ninfer/types.h`, `kDefaultMemoryHeadroomBytes`).
4. When run inside an active merge (`MERGE_HEAD`), reports any `PORT PATCH DROPPED` reversions
   detected by `check_port_delta.classify_stale`.

Usage:
    python tools/release/check_upstream_merge.py                  # preview upstream/dev (or MERGE_HEAD)
    python tools/release/check_upstream_merge.py --other REF      # compare against an explicit ref
    python tools/release/check_upstream_merge.py --strict         # exit 1 if hazards or dropped patches found
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_port_delta import BASELINE, DEFAULT_UPSTREAM, classify_stale, in_merge  # noqa: E402
from check_subprocess_encoding import spawned_text_calls  # noqa: E402

CPP_EXTS = (".h", ".hpp", ".hh", ".c", ".cc", ".cpp", ".cu", ".cuh", ".inl")
CMAKE_NAMES = ("CMakeLists.txt",)
CMAKE_EXTS = (".cmake",)

WINDOWS_HAZARD_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("int128", re.compile(r"\b(?:unsigned\s+)?__int128(?:_t)?\b"),
     "MSVC has no __int128; compute via ninfer::Uint128 or guard with #ifndef _MSC_VER"),
    ("float16", re.compile(r"\b_Float16\b"),
     "MSVC/CUDA host pass rejects _Float16; use __half / std::uint16_t"),
    ("builtin_unreachable", re.compile(r"\b__builtin_unreachable\s*\("),
     "MSVC rejects __builtin_unreachable(); guard or use standard fallback"),
    ("dlfcn", re.compile(r"#\s*include\s*<dlfcn\.h>|\b(?:dlopen|dlsym|RTLD_NEXT)\b"),
     "Linux dynamic interposition does not exist on Windows; guard under #ifndef _WIN32"),
    ("posix_header", re.compile(r"#\s*include\s*<(?:unistd|sys/resource|sys/mman)\.h>"),
     "POSIX header unavailable under MSVC; guard under #ifndef _WIN32"),
    ("posix_call", re.compile(r"\b(?:gmtime_r|localtime_r|preadv|setenv|getpid|sched_getcpu|STDERR_FILENO)\b"),
     "POSIX symbol needs Windows equivalent (gmtime_s/GetProcessTimes/GetCurrentProcessId) or #ifndef _WIN32"),
    ("half_clash", re.compile(r"(?<![A-Za-z0-9_:])half\s*\("),
     "Check for helper name colliding with CUDA/MSVC `half` type"),
)

PY_SUBPROCESS_CALL = re.compile(r"\bsubprocess\.(?:run|Popen|call|check_output|check_call)\(")
PY_TEXT_MODE = re.compile(r"\b(?:text|universal_newlines)\s*=\s*True\b")
CMAKE_TEST_MACRO = re.compile(
    r"\b(?:ninfer_add_test|ninfer_add_op_test)\s*\(\s*([A-Za-z0-9_.-]+)"
    r"|\badd_test\s*\(\s*(?:NAME\s+)?([A-Za-z0-9_.-]+)"
)


@dataclass(frozen=True)
class Hazard:
    path: str
    kind: str
    line_text: str
    message: str


@dataclass(frozen=True)
class Contact:
    path: str
    review: str
    upstream_added: int
    upstream_removed: int
    reason: str


def _git(*args: str, check: bool = True) -> str:
    done = subprocess.run(
        ["git", *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if check and done.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed:\n{done.stderr.strip()}")
    return done.stdout


def scan_diff_hazards(diff_text: str) -> tuple[list[Hazard], dict[str, list[str]], list[str]]:
    """Scan unified-0 diff text for Windows portability hazards, added/removed tests, and key triggers."""
    hazards: list[Hazard] = []
    test_changes: dict[str, list[str]] = {"added_tests": [], "removed_tests": []}
    triggers: list[str] = []
    seen_triggers: set[str] = set()

    current_path = ""
    for raw in diff_text.splitlines():
        if raw.startswith("+++ "):
            target = raw[4:].strip()
            if target.startswith('"') and target.endswith('"'):
                target = target[1:-1]
            current_path = "" if target == "/dev/null" else (target[2:] if target.startswith("b/") else target)
            if current_path == "include/ninfer/types.h" and "types.h" not in seen_triggers:
                seen_triggers.add("types.h")
                triggers.append("include/ninfer/types.h modified (triggers full CUDA tree rebuild)")
            continue
        if not current_path:
            continue

        is_add = raw.startswith("+") and not raw.startswith("+++ ")
        is_del = raw.startswith("-") and not raw.startswith("--- ")
        if not (is_add or is_del):
            continue
        line = raw[1:]

        if current_path.endswith(CPP_EXTS):
            if is_add:
                for kind, pat, msg in WINDOWS_HAZARD_RULES:
                    if pat.search(line):
                        hazards.append(Hazard(current_path, kind, line.strip()[:120], msg))
            if "kDefaultMemoryHeadroomBytes" in line and "headroom" not in seen_triggers:
                seen_triggers.add("headroom")
                triggers.append(f"{current_path}: touches kDefaultMemoryHeadroomBytes (verify WDDM headroom)")

        elif current_path.endswith(".py") and (
            current_path.startswith(("tools/", "tests/"))
        ):
            if is_add and PY_SUBPROCESS_CALL.search(line) and PY_TEXT_MODE.search(line) and "encoding" not in line:
                hazards.append(Hazard(
                    current_path,
                    "subprocess_encoding",
                    line.strip()[:120],
                    "Single-line subprocess text=True call without explicit encoding= (check_subprocess_encoding)",
                ))

        elif current_path.endswith(CMAKE_EXTS) or Path(current_path).name in CMAKE_NAMES:
            match = CMAKE_TEST_MACRO.search(line)
            if match:
                tname = match.group(1) or match.group(2)
                if tname and tname not in ("NAME", "COMMAND", "TARGET"):
                    bucket = "added_tests" if is_add else "removed_tests"
                    if tname not in test_changes[bucket]:
                        test_changes[bucket].append(tname)

    return hazards, test_changes, triggers


def _numstat(base: str, other: str) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for line in _git("diff", "--numstat", base, other).splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        path = parts[-1]
        try:
            out[path] = (int(parts[0]), int(parts[1]))
        except ValueError:
            out[path] = (-1, -1)
    return out


def _collect_hazards(
    diff_text: str,
    touched_paths: list[str],
    read_source: Callable[[str], str],
) -> tuple[list[Hazard], dict[str, list[str]], list[str]]:
    hazards, test_changes, triggers = scan_diff_hazards(diff_text)

    # AST scan touched Python files (catches multi-line calls missed by line regex).
    py_ast: list[Hazard] = []
    py_parsed: set[str] = set()
    for path in sorted(set(touched_paths)):
        if not (path.endswith(".py") and path.startswith(("tools/", "tests/"))):
            continue
        src = read_source(path)
        if not src:
            continue
        try:
            tree = ast.parse(src, filename=path)
        except SyntaxError:
            continue
        py_parsed.add(path)
        lines = src.splitlines()
        for lineno, text_mode, states_enc in spawned_text_calls(tree):
            if text_mode and not states_enc:
                snippet = lines[lineno - 1].strip()[:120] if 0 < lineno <= len(lines) else f"line {lineno}"
                py_ast.append(Hazard(
                    path,
                    "subprocess_encoding",
                    f"L{lineno}: {snippet}",
                    "subprocess text-mode call without encoding=/errors= (check_subprocess_encoding)",
                ))

    filtered_hazards: list[Hazard] = list(py_ast)
    guard_cache: dict[str, bool] = {}
    for h in hazards:
        if h.kind == "subprocess_encoding":
            if h.path not in py_parsed:
                filtered_hazards.append(h)
            continue
        if h.path not in guard_cache:
            guard_cache[h.path] = bool(
                re.search(r"#\s*(?:ifdef|ifndef|if)\b.*(?:_WIN32|_MSC_VER)", read_source(h.path))
            )
        if not guard_cache[h.path] or h.kind in ("int128", "float16", "dlfcn", "posix_header"):
            filtered_hazards.append(h)

    return filtered_hazards, test_changes, triggers


def analyze_merge(base: str, other: str, baseline_paths: dict[str, dict[str, Any]]) -> dict[str, Any]:
    stats = _numstat(base, other)
    contacts: list[Contact] = []
    for path, (add, rem) in sorted(stats.items()):
        entry = baseline_paths.get(path)
        if entry is None:
            continue
        contacts.append(Contact(
            path=path,
            review=str(entry.get("review") or entry.get("disposition") or "unknown"),
            upstream_added=add,
            upstream_removed=rem,
            reason=str(entry.get("reason") or ""),
        ))

    diff_text = _git("diff", "--unified=0", base, other)
    hazards, test_changes, triggers = _collect_hazards(
        diff_text,
        list(stats.keys()),
        lambda p: _git("show", f"{other}:{p}", check=False),
    )

    return {
        "base": base,
        "other": other,
        "upstream_files": len(stats),
        "contacts": contacts,
        "hazards": hazards,
        "test_changes": test_changes,
        "triggers": triggers,
    }


def _scan_worktree_hazards() -> list[Hazard]:
    """Scan resolved working-tree diff against HEAD so fixed MERGE_HEAD hazards do not fail --strict."""
    diff_text = _git("diff", "--unified=0", "HEAD")
    touched = _git("diff", "--name-only", "HEAD").splitlines()

    def _read_wt(rel: str) -> str:
        full = REPO / rel
        return full.read_text(encoding="utf-8", errors="replace") if full.is_file() else ""

    hazards, _, _ = _collect_hazards(diff_text, touched, _read_wt)
    return hazards


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--other", default=None, help="target ref to merge (default: MERGE_HEAD or upstream/dev)")
    parser.add_argument("--strict", action="store_true", help="exit 1 if hazards or dropped patches are found")
    parser.add_argument("--json", action="store_true", help="print JSON report")
    args = parser.parse_args()

    merging = in_merge()
    active_merge = merging and args.other is None
    other = args.other or ("MERGE_HEAD" if merging else DEFAULT_UPSTREAM)
    base = _git("merge-base", "HEAD", other).strip()
    baseline_paths: dict[str, dict[str, Any]] = (
        json.loads(BASELINE.read_text(encoding="utf-8")).get("paths", {})
        if BASELINE.exists()
        else {}
    )

    result = analyze_merge(base, other, baseline_paths)
    wt_hazards = _scan_worktree_hazards() if active_merge else result["hazards"]

    dropped: list[str] = []
    converged: list[str] = []
    if active_merge:
        # While MERGE_HEAD is open, check whether the current working tree lost any recorded port patch.
        from check_port_delta import collect, divergences
        has_upstream = bool(_git("rev-parse", "--verify", "--quiet", DEFAULT_UPSTREAM, check=False).strip())
        if has_upstream:
            current_paths = divergences(collect(DEFAULT_UPSTREAM))
            stale = sorted(set(baseline_paths) - set(current_paths))
            converged, dropped = classify_stale(stale, "HEAD")

    if args.json:
        payload = {
            **{k: v for k, v in result.items() if k not in ("contacts", "hazards")},
            "contacts": [c.__dict__ for c in result["contacts"]],
            "hazards": [h.__dict__ for h in result["hazards"]],
            "unresolved_hazards": [h.__dict__ for h in wt_hazards] if active_merge else [],
            "dropped": dropped,
            "converged": converged,
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"merge triage: base={base[:9]} -> {other} ({result['upstream_files']} upstream files touched)")
        contacts: list[Contact] = result["contacts"]
        print(f"\n=== port-divergent contacts ({len(contacts)}) ===")
        for group in ("product", "windows", "refactor", "deleted", "unknown"):
            rows = [c for c in contacts if c.review == group]
            if not rows:
                continue
            print(f"  [{group}: {len(rows)}]")
            for c in rows:
                why = " ".join(c.reason.split())[:100]
                print(f"    {c.path}  (up +{c.upstream_added}/-{c.upstream_removed})  {why}")

        shown_hazards = wt_hazards if active_merge else result["hazards"]
        heading = "unresolved working-tree hazards (vs HEAD)" if active_merge else "Windows / gate hazard scan"
        print(f"\n=== {heading} ({len(shown_hazards)}) ===")
        for h in shown_hazards[:40]:
            print(f"  [{h.kind}] {h.path}: {h.line_text}")
            print(f"      -> {h.message}")
        if len(shown_hazards) > 40:
            print(f"  ... and {len(shown_hazards) - 40} more")

        tc = result["test_changes"]
        if tc["added_tests"] or tc["removed_tests"]:
            print("\n=== CTest registrations changed (sync test_baseline.json / ASan / CS subsets) ===")
            if tc["added_tests"]:
                print(f"  + added  : {', '.join(tc['added_tests'])}")
            if tc["removed_tests"]:
                print(f"  - removed: {', '.join(tc['removed_tests'])}")

        if result["triggers"]:
            print("\n=== structural triggers ===")
            for t in result["triggers"]:
                print(f"  * {t}")

        if active_merge and (dropped or converged):
            print("\n=== active merge stale-baseline check vs HEAD ===")
            for path in dropped:
                print(f"  [DROPPED] {path}")
            for path in converged:
                print(f"  [CONVERGED] {path}")

    strict_hazards = wt_hazards if active_merge else result["hazards"]
    if args.strict and (strict_hazards or dropped):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
